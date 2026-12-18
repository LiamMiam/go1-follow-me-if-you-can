"""Leader simulé ("fantôme") : un humain cinématique qui marche sur le terrain.

Pas de physique, pas de collision avec le robot : seulement un état par env
(position, cap, vitesse, keypoints du corps) mis à jour à chaque pas haut niveau, et des marqueurs visuels.

Keypoints (repère monde), forme (num_envs, 4, 3), dans l'ordre KEYPOINT_NAMES :
épaule gauche, épaule droite, hanche gauche, hanche droite = les points que trouve un détecteur de pose
2D standard (COCO) sur le vrai robot (Jetson Nano). On n'utilise pas la tête ni les pieds : les pieds sont mal
détectés dans les gravats. Les deux épaules donnent aussi l'orientation du corps (utile de profil).

Ils sont tirés d'un "squelette" interne ``body_w`` (tête, bassin, pied gauche, pied droit) qui vient d'un petit
modèle de marche : une phase de pas avance avec la distance parcourue, les pieds se balancent d'avant en arrière
et se lèvent pendant leur phase d'envol, le bassin oscille un peu. Chaque pied est posé sur le sol sous lui
(raycast). Le squelette sert à placer les keypoints (accroupi, de profil...) et à l'affichage.

Il garde aussi sa VRAIE trace (miettes sans bruit tous les trail_spacing m), utilisée
par les récompenses et le critique. Ce que le robot perçoit est dans leader_perception.py.

Le leader va de waypoint en waypoint (tirés au hasard dans la dalle de l'env),
tourne avec une vitesse angulaire limitée, fait parfois des pauses,
et sa hauteur suit le sol (raycast vertical warp sur le mesh du terrain).
"""

from __future__ import annotations

import math
import numpy as np
import torch
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.markers.config import BLUE_ARROW_X_MARKER_CFG
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_from_euler_xyz, quat_rotate_inverse, wrap_to_pi, yaw_quat
from isaaclab.utils.warp import convert_to_warp_mesh, raycast_mesh

from .trail_utils import push_front, yaw_from_quat

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

__all__ = ["LeaderTrajectoryCommand", "LeaderTrajectoryCommandCfg", "KEYPOINT_NAMES", "NUM_KEYPOINTS", "HIPS"]

# Ordre des keypoints dans tous les tenseurs (num_envs, 4, 3)
KEYPOINT_NAMES = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")
NUM_KEYPOINTS = len(KEYPOINT_NAMES)
HIPS = slice(2, 4)                       # keypoints_w[:, HIPS].mean(1) = centre du bassin
# squelette interne (body_w)
_HEAD, _PELVIS, _LFOOT, _RFOOT = 0, 1, 2, 3


class LeaderTrajectoryCommand(CommandTerm):
    """Possède l'état du leader et le fait marcher.

    ``command`` = position du leader dans le repère du robot (cap seulement), forme (num_envs, 3).
    Les autres grandeurs sont lisibles directement : ``pos_w``, ``yaw``, ``vel_w``, ``keypoints_w``,
    ``dist_travelled``, ``trail_w`` / ``trail_kp_w`` / ``trail_valid`` (vraie trace, indice 0 = plus récente).
    """

    cfg: LeaderTrajectoryCommandCfg

    def __init__(self, cfg: LeaderTrajectoryCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.robot: Articulation = env.scene[cfg.asset_name]
        n, K = self.num_envs, cfg.trail_length

        # --- état du leader (repère monde)
        self.pos_w = torch.zeros(n, 3, device=self.device)        # (num_envs, 3) point au sol sous le bassin
        self.yaw = torch.zeros(n, device=self.device)             # (num_envs,) cap de marche (direction du mouvement)
        self.body_yaw = torch.zeros(n, device=self.device)        # (num_envs,) cap du corps (= yaw, sauf de profil)
        self.vel_w = torch.zeros(n, 3, device=self.device)        # (num_envs, 3) vitesse réelle
        self.speed = torch.zeros(n, device=self.device)           # (num_envs,) vitesse de marche du segment en cours
        self.goal_xy = torch.zeros(n, 2, device=self.device)      # (num_envs, 2) waypoint courant
        self.pause_left = torch.zeros(n, device=self.device)      # (num_envs,) temps de pause restant (s)
        self.dist_travelled = torch.zeros(n, device=self.device)  # (num_envs,) distance parcourue depuis le reset

        # --- corps du leader
        self.human_height = torch.full((n,), 1.75, device=self.device)                # (num_envs,) taille (m), tirée au reset
        self.gait_phase = torch.zeros(n, device=self.device)                          # (num_envs,) phase de pas (rad)
        self.keypoints_w = torch.zeros(n, NUM_KEYPOINTS, 3, device=self.device)       # (num_envs, 4, 3) épaules, hanches
        self.body_w = torch.zeros(n, 4, 3, device=self.device)                        # (num_envs, 4, 3) tête, bassin, pieds

        # --- vraie trace (sans bruit), indice 0 = plus récente
        self.trail_w = torch.zeros(n, K, 3, device=self.device)                       # (num_envs, K, 3) point au sol
        self.trail_kp_w = torch.zeros(n, K, NUM_KEYPOINTS, 3, device=self.device)     # (num_envs, K, 4, 3) keypoints
        self.trail_valid = torch.zeros(n, K, dtype=torch.bool, device=self.device)    # (num_envs, K)
        self._last_crumb_dist = torch.zeros(n, device=self.device)                    # (num_envs,)

        # --- commande exposée : leader dans le repère du robot
        self._leader_pos_b = torch.zeros(n, 3, device=self.device)  # (num_envs, 3)

        # --- mesh du terrain pour le raycast vertical
        self._terrain_mesh = self._load_terrain_mesh(cfg.terrain_prim_path)
        self._ray_dir = torch.tensor([0.0, 0.0, -1.0], device=self.device)  # (3,)

        # --- distance moyenne robot-leader sur l'épisode (curriculum, évaluation)
        self._ep_dist_sum = torch.zeros(n, device=self.device)   # (num_envs,)
        self._ep_steps = torch.zeros(n, device=self.device)      # (num_envs,)

        # --- métriques (logs)
        self.metrics["robot_leader_dist"] = torch.zeros(n, device=self.device)
        self.metrics["leader_speed"] = torch.zeros(n, device=self.device)

    def __str__(self) -> str:
        return (
            "LeaderTrajectoryCommand:\n"
            f"\tvitesse : {self.cfg.speed_range} m/s, zone : ±{self.cfg.area_half_size} m autour de l'origine de l'env\n"
            f"\tkeypoints : {KEYPOINT_NAMES}, taille humaine {self.cfg.human_height_range} m"
        )

    """
    Propriétés.
    """

    @property
    def command(self) -> torch.Tensor:
        return self._leader_pos_b  # (num_envs, 3)

    """
    Interface CommandTerm.
    """

    def _resample_command(self, env_ids: Sequence[int]):
        # appelé seulement au reset (resampling_time_range très grand) : on replace le leader
        if isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        k = len(ids)
        if k == 0:
            return
        # devant le robot, à une distance aléatoire, en regardant dans la même direction
        robot_xy = self.robot.data.root_pos_w[ids, :2]                                        # (k, 2)
        robot_yaw = self._robot_yaw()[ids]                                                     # (k,)
        d = torch.empty(k, device=self.device).uniform_(*self.cfg.init_dist_range)             # (k,)
        xy = robot_xy + d.unsqueeze(1) * torch.stack([torch.cos(robot_yaw), torch.sin(robot_yaw)], dim=1)
        xy = self._clamp_to_area(xy, ids)                                                      # (k, 2)

        self.pos_w[ids, :2] = xy
        self.pos_w[ids, 2] = self._ground_z(xy, ids)
        self.yaw[ids] = robot_yaw
        self.body_yaw[ids] = robot_yaw
        self.vel_w[ids] = 0.0
        self.dist_travelled[ids] = 0.0
        # nouvel humain : taille au hasard, pieds joints
        self.human_height[ids] = torch.empty(k, device=self.device).uniform_(*self.cfg.human_height_range)
        self.gait_phase[ids] = 0.0
        self.body_w[ids] = self._compute_keypoints(
            xy, self.yaw[ids], self.gait_phase[ids], torch.zeros(k, device=self.device), self.human_height[ids], ids
        )
        self.keypoints_w[ids] = self._body_to_keypoints(self.body_w[ids], self.body_yaw[ids], self.human_height[ids])
        # petite pause au départ pour que le robot "voie" le leader avant qu'il parte
        self.pause_left[ids] = torch.empty(k, device=self.device).uniform_(*self.cfg.init_pause_range)
        self._new_goal(ids)
        # vraie trace : on fait comme si le leader venait de la position du robot (ligne droite),
        # sinon la récompense "rester sur la trace" punirait le robot dès le départ
        self._init_trail(ids, robot_xy)
        self._last_crumb_dist[ids] = 0.0
        self._ep_dist_sum[ids] = 0.0
        self._ep_steps[ids] = 0.0
        self._update_leader_pos_b()

    def _update_command(self):
        # appelé à chaque pas haut niveau : on fait avancer le leader de dt
        dt = self._env.step_dt
        c = self.cfg
        all_ids = torch.arange(self.num_envs, device=self.device)

        paused = self.pause_left > 0.0                                                  # (num_envs,)
        self.pause_left = (self.pause_left - dt).clamp(min=0.0)

        # tourner vers le waypoint (vitesse angulaire limitée)
        to_goal = self.goal_xy - self.pos_w[:, :2]                                      # (num_envs, 2)
        dist_goal = to_goal.norm(dim=1)                                                 # (num_envs,)
        heading_err = wrap_to_pi(torch.atan2(to_goal[:, 1], to_goal[:, 0]) - self.yaw)  # (num_envs,)
        max_turn = c.max_yaw_rate * dt
        self.yaw = wrap_to_pi(self.yaw + torch.where(paused, 0.0, heading_err.clamp(-max_turn, max_turn)))

        # avancer : ralentit dans les virages serrés, s'arrête (tourne sur place) si le waypoint est derrière
        v = self.speed * torch.cos(heading_err).clamp(min=0.0) * (~paused).float()      # (num_envs,)
        step_xy = (v * dt).unsqueeze(1) * torch.stack([torch.cos(self.yaw), torch.sin(self.yaw)], dim=1)
        new_xy = self._clamp_to_area(self.pos_w[:, :2] + step_xy, all_ids)              # (num_envs, 2)
        new_xy, new_z = self._vertical_step(new_xy, all_ids, dt)                         # (num_envs, 2), (num_envs,)
        new_pos = torch.cat([new_xy, new_z.unsqueeze(1)], dim=1)                        # (num_envs, 3)

        step_len = (new_xy - self.pos_w[:, :2]).norm(dim=1)                             # (num_envs,) vrai déplacement
        self.vel_w = (new_pos - self.pos_w) / dt
        self.dist_travelled += step_len
        self.pos_w = new_pos

        # corps : la phase avance avec la distance (une foulée = 2 pas = 2*pi)
        stride = c.stride_base + c.stride_per_speed * self.speed                        # (num_envs,) longueur de foulée (m)
        self.gait_phase = torch.remainder(self.gait_phase + 2.0 * math.pi * step_len / stride, 2.0 * math.pi)
        amp = (step_len / dt / c.full_gait_speed).clamp(0.0, 1.0)                       # (num_envs,) 0 à l'arrêt : pieds joints
        self._update_body_yaw()
        self.body_w[:] = self._compute_keypoints(
            new_xy, self.yaw, self.gait_phase, amp, self.human_height, all_ids, base_z=new_z
        )
        self.keypoints_w[:] = self._body_to_keypoints(self.body_w, self.body_yaw, self.human_height)

        # vraie trace : une miette tous les trail_spacing m parcourus
        add = (self.dist_travelled - self._last_crumb_dist) >= c.trail_spacing        # (num_envs,)
        add_ids = add.nonzero().flatten()
        push_front(self.trail_w, add_ids, self.pos_w[add_ids])
        push_front(self.trail_kp_w, add_ids, self.keypoints_w[add_ids])
        push_front(self.trail_valid, add_ids, torch.ones(len(add_ids), dtype=torch.bool, device=self.device))
        self._last_crumb_dist[add_ids] = self.dist_travelled[add_ids]

        # waypoint atteint : nouveau waypoint, et parfois une pause
        reached = (dist_goal < c.goal_reached_dist) & ~paused                           # (num_envs,)
        ids = reached.nonzero().flatten()
        if len(ids) > 0:
            do_pause = torch.rand(len(ids), device=self.device) < c.pause_prob
            pause_ids = ids[do_pause]
            self.pause_left[pause_ids] = torch.empty(len(pause_ids), device=self.device).uniform_(
                *c.pause_duration_range
            )
            self._new_goal(ids)

        self._update_leader_pos_b()

    def _update_metrics(self):
        d = (self.pos_w[:, :2] - self.robot.data.root_pos_w[:, :2]).norm(dim=1)       # (num_envs,)
        self.metrics["robot_leader_dist"] = d
        self.metrics["leader_speed"] = self.vel_w[:, :2].norm(dim=1)
        self._ep_dist_sum += d
        self._ep_steps += 1.0

    def episode_mean_dist(self) -> torch.Tensor:
        """Distance moyenne robot-leader depuis le début de l'épisode. -> (num_envs,)"""
        return self._ep_dist_sum / self._ep_steps.clamp(min=1.0)

    """
    Points d'extension (redéfinis par LeaderRouteCommand pour les débris).
    """

    def _vertical_step(self, new_xy: torch.Tensor, ids: torch.Tensor, dt: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Hauteur après le pas : ici le leader colle au sol. -> (num_envs, 2), (num_envs,)"""
        return new_xy, self._ground_z(new_xy, ids)

    def _update_body_yaw(self):
        """Cap du corps : ici le même que le cap de marche."""
        self.body_yaw[:] = self.yaw

    """
    Modèle du corps.
    """

    def _compute_keypoints(
        self,
        xy: torch.Tensor,
        yaw: torch.Tensor,
        phase: torch.Tensor,
        amp: torch.Tensor,
        height: torch.Tensor,
        ids: torch.Tensor,
        base_z: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Keypoints d'un humain debout ou en marche.

        Args:
            xy: position au sol du bassin, (m, 2).
            yaw: cap, (m,).
            phase: phase de pas (rad), (m,). Pied gauche en l'air quand cos(phase) > 0.
            amp: amplitude de la marche dans [0, 1], (m,). 0 = debout pieds joints.
            height: taille de l'humain (m), (m,).
            ids: env de chaque ligne (pour le repli du raycast), (m,).
            base_z: hauteur du point de référence sous le bassin, (m,). None = sol sous le bassin (raycast).

        Returns:
            (m, 4, 3) : tête, bassin, pied gauche, pied droit (repère monde).
        """
        c = self.cfg
        m = xy.shape[0]
        fwd = torch.stack([torch.cos(yaw), torch.sin(yaw)], dim=1)                      # (m, 2) avant
        left = torch.stack([-torch.sin(yaw), torch.cos(yaw)], dim=1)                    # (m, 2) gauche
        stride = c.stride_base + c.stride_per_speed * self.speed[ids]                   # (m,) foulée (m)
        # un pied va de -stride/4 à +stride/4 autour du bassin : au sol, il reste en moyenne immobile
        swing = 0.25 * stride * amp * torch.sin(phase)                                  # (m,)
        # pieds : écart latéral fixe, avance/recul opposés
        lf_xy = xy + c.foot_lateral * left + swing.unsqueeze(1) * fwd                   # (m, 2)
        rf_xy = xy - c.foot_lateral * left - swing.unsqueeze(1) * fwd                   # (m, 2)
        # sol sous le bassin et sous chaque pied (un seul appel de raycast)
        z = self._ground_z(torch.cat([xy, lf_xy, rf_xy]), ids.repeat(3)).view(3, m)     # (3, m)
        if base_z is not None:
            z[0] = base_z                                                               # ex. en train de grimper
        lift_l = c.foot_lift * amp * torch.cos(phase).clamp(min=0.0)                    # (m,) pied gauche en l'air
        lift_r = c.foot_lift * amp * (-torch.cos(phase)).clamp(min=0.0)                 # (m,) pied droit en l'air
        bob = c.pelvis_bob * amp * torch.cos(2.0 * phase)                               # (m,) bassin plus haut pieds croisés
        pelvis_z = z[0] + c.pelvis_ratio * height + bob                                 # (m,)
        head_z = pelvis_z + (c.head_ratio - c.pelvis_ratio) * height                    # (m,)
        kp = torch.stack([
            torch.cat([xy, head_z.unsqueeze(1)], dim=1),
            torch.cat([xy, pelvis_z.unsqueeze(1)], dim=1),
            torch.cat([lf_xy, (z[1] + lift_l).unsqueeze(1)], dim=1),
            torch.cat([rf_xy, (z[2] + lift_r).unsqueeze(1)], dim=1),
        ], dim=1)                                                                       # (m, 4, 3)
        return kp

    def _body_to_keypoints(self, body: torch.Tensor, body_yaw: torch.Tensor, height: torch.Tensor) -> torch.Tensor:
        """Squelette (tête, bassin, pieds) -> keypoints COCO (épaules, hanches). (m, 4, 3), (m,), (m,) -> (m, 4, 3)

        Hauteur des épaules = entre bassin et tête (même rapport que debout) : quand l'humain se baisse
        (tête et bassin descendus), les épaules descendent avec. Écart gauche-droite selon le cap du CORPS.
        """
        c = self.cfg
        k = (c.shoulder_ratio - c.pelvis_ratio) / (c.head_ratio - c.pelvis_ratio)       # ~0.73
        head, pelvis = body[:, _HEAD], body[:, _PELVIS]                                 # (m, 3)
        left = torch.stack([-torch.sin(body_yaw), torch.cos(body_yaw), torch.zeros_like(body_yaw)], dim=1)  # (m, 3)
        shoulder_c = pelvis + k * (head - pelvis)                                       # (m, 3)
        sw = (c.shoulder_width_ratio * height / 2).unsqueeze(1) * left                  # (m, 3) demi-largeur d'épaules
        hw = (c.hip_width_ratio * height / 2).unsqueeze(1) * left                       # (m, 3) demi-largeur de hanches
        return torch.stack([shoulder_c + sw, shoulder_c - sw, pelvis + hw, pelvis - hw], dim=1)

    """
    Outils internes.
    """

    def _init_trail(self, ids: torch.Tensor, robot_xy: torch.Tensor):
        """Remplit la vraie trace avec des miettes tous les trail_spacing m, du leader (indice 0) vers le robot."""
        k, K, sp = len(ids), self.cfg.trail_length, self.cfg.trail_spacing
        start = self.pos_w[ids, :2]                                                     # (k, 2)
        back = robot_xy - start                                                         # (k, 2) leader -> robot
        length = back.norm(dim=1, keepdim=True)                                         # (k, 1)
        u = back / length.clamp(min=1e-6)                                               # (k, 2)
        s = torch.arange(K, device=self.device).float() * sp                            # (K,) distance depuis le leader
        xy = start.unsqueeze(1) + s.view(1, K, 1) * u.unsqueeze(1)                      # (k, K, 2)
        ids_rep = ids.repeat_interleave(K)                                              # (k*K,)
        z = self._ground_z(xy.reshape(-1, 2), ids_rep).view(k, K)                       # (k, K)
        self.trail_w[ids] = torch.cat([xy, z.unsqueeze(2)], dim=2)
        # keypoints de la trace inventée : humain debout, tourné comme le leader
        zeros = torch.zeros(k * K, device=self.device)
        kp = self._compute_keypoints(
            xy.reshape(-1, 2), self.yaw[ids].repeat_interleave(K), zeros, zeros,
            self.human_height[ids].repeat_interleave(K), ids_rep,
        )                                                                               # (k*K, 4, 3) squelette
        kp = self._body_to_keypoints(
            kp, self.body_yaw[ids].repeat_interleave(K), self.human_height[ids].repeat_interleave(K)
        )                                                                               # (k*K, 4, 3) épaules, hanches
        self.trail_kp_w[ids] = kp.view(k, K, NUM_KEYPOINTS, 3)
        self.trail_valid[ids] = s.view(1, K) <= length + 1e-6                           # miettes entre leader et robot

    def _update_leader_pos_b(self):
        """Commande : position du leader dans le repère du robot (rotation de cap seulement)."""
        rel_w = self.pos_w - self.robot.data.root_pos_w                                 # (num_envs, 3)
        self._leader_pos_b[:] = quat_rotate_inverse(yaw_quat(self.robot.data.root_quat_w), rel_w)

    def _new_goal(self, ids: torch.Tensor):
        """Tire un waypoint dans la zone (vectorisé) :
        à au moins min_goal_dist du leader, et à au moins min_goal_dist_robot du robot
        (le leader "mène" : il s'éloigne du robot au lieu de tourner autour de lui)."""
        k, c = len(ids), self.cfg
        n_cand = 16
        origin = self._env.scene.env_origins[ids, :2]                                   # (k, 2)
        cand = origin.unsqueeze(1) + (torch.rand(k, n_cand, 2, device=self.device) * 2.0 - 1.0) * c.area_half_size
        d_leader = (cand - self.pos_w[ids, :2].unsqueeze(1)).norm(dim=2)                # (k, n_cand)
        d_robot = (cand - self.robot.data.root_pos_w[ids, :2].unsqueeze(1)).norm(dim=2) # (k, n_cand)
        valid = (d_leader >= c.min_goal_dist) & (d_robot >= c.min_goal_dist_robot)      # (k, n_cand)
        # premier candidat valide, sinon le plus loin du robot
        pick = torch.where(valid.any(dim=1), valid.float().argmax(dim=1), d_robot.argmax(dim=1))  # (k,)
        self.goal_xy[ids] = cand[torch.arange(k, device=self.device), pick]
        self.speed[ids] = torch.empty(k, device=self.device).uniform_(*c.speed_range)

    def _clamp_to_area(self, xy: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """Garde le leader dans un carré de demi-côté area_half_size autour de l'origine de l'env."""
        origin = self._env.scene.env_origins[ids, :2]                                   # (k, 2)
        a = self.cfg.area_half_size
        return origin + (xy - origin).clamp(-a, a)

    def _ground_z(self, xy: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """Hauteur du sol sous chaque point xy : rayon vertical vers le bas contre le mesh du terrain.

        Args:
            xy: (m, 2). ids: env de chaque point, (m,). Returns: (m,).
        """
        m = xy.shape[0]
        starts = torch.cat([xy, torch.full((m, 1), self.cfg.ray_start_z, device=self.device)], dim=1)  # (m, 3)
        hits = raycast_mesh(starts, self._ray_dir.expand(m, 3), self._terrain_mesh)[0]               # (m, 3), inf si raté
        z = hits[:, 2]
        # rayon raté (ne devrait pas arriver dans la dalle) : on garde la hauteur de l'origine de l'env
        return torch.where(torch.isfinite(z), z, self._env.scene.env_origins[ids, 2])

    def _robot_yaw(self) -> torch.Tensor:
        return yaw_from_quat(self.robot.data.root_quat_w)                               # (num_envs,)

    def _load_terrain_mesh(self, prim_path: str):
        """Lit le mesh du terrain dans la scène USD et le convertit en mesh warp (comme le RayCaster)."""
        import omni.usd
        from pxr import UsdGeom

        mesh_prim = sim_utils.get_first_matching_child_prim(prim_path, lambda p: p.GetTypeName() == "Mesh")
        if mesh_prim is None or not mesh_prim.IsValid():
            raise RuntimeError(f"Aucun mesh de terrain sous '{prim_path}' (le leader a besoin d'un terrain 'generator').")
        mesh = UsdGeom.Mesh(mesh_prim)
        points = np.asarray(mesh.GetPointsAttr().Get())                                  # (V, 3) repère local
        tf = np.array(omni.usd.get_world_transform_matrix(mesh_prim)).T
        points = points @ tf[:3, :3].T + tf[:3, 3]                                       # (V, 3) repère monde
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())                      # (3F,)
        return convert_to_warp_mesh(points, indices, device=self.device)

    """
    Visualisation : torse (capsule), tête, bassin, pieds, flèche de cap, waypoint.
    """

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            if not hasattr(self, "leader_visualizer"):
                self.leader_visualizer = VisualizationMarkers(self.cfg.leader_visualizer_cfg)
            self.leader_visualizer.set_visibility(True)
        elif hasattr(self, "leader_visualizer"):
            self.leader_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        if not self.robot.is_initialized:
            return
        n = self.num_envs
        kp = self.body_w                                                                # (num_envs, 4, 3) squelette
        torso = 0.5 * (kp[:, _HEAD] + kp[:, _PELVIS])                                   # (num_envs, 3) milieu bassin-tête
        torso[:, 2] -= 0.05
        arrow = kp[:, _PELVIS] + torch.tensor([0.0, 0.0, 0.15], device=self.device)     # (num_envs, 3)
        goal = torch.cat([self.goal_xy, self.pos_w[:, 2:3] + 0.05], dim=1)             # (num_envs, 3)
        trans = torch.cat([torso, kp[:, _HEAD], kp[:, _PELVIS], kp[:, _LFOOT], kp[:, _RFOOT], arrow, goal])  # (7*num_envs, 3)
        zeros = torch.zeros_like(self.yaw)
        yaw_q = quat_from_euler_xyz(zeros, zeros, self.yaw)                             # (num_envs, 4)
        ident = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device).repeat(n, 1)     # (num_envs, 4)
        quats = torch.cat([yaw_q, ident, ident, yaw_q, yaw_q, yaw_q, ident])            # (7*num_envs, 4)
        # indices des marqueurs : torse, tête, bassin, pied, pied, flèche, waypoint
        idx = torch.tensor([0, 1, 2, 3, 3, 4, 5], device=self.device).repeat_interleave(n)  # (7*num_envs,)
        self.leader_visualizer.visualize(trans, quats, marker_indices=idx)


def _leader_markers() -> VisualizationMarkersCfg:
    """Marqueurs du leader. Ordre = indices utilisés dans _debug_vis_callback."""
    arrow = BLUE_ARROW_X_MARKER_CFG.markers["arrow"].copy()
    arrow.scale = (0.4, 0.4, 0.4)
    orange = sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.45, 0.1))
    red = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.1, 0.1))
    return VisualizationMarkersCfg(
        prim_path="/Visuals/Command/leader",
        markers={
            "torso": sim_utils.CapsuleCfg(radius=0.15, height=0.4, axis="Z", visual_material=orange),
            "head": sim_utils.SphereCfg(radius=0.11, visual_material=orange),
            "pelvis": sim_utils.SphereCfg(radius=0.07, visual_material=red),
            "foot": sim_utils.CuboidCfg(size=(0.26, 0.10, 0.05), visual_material=red),
            "heading": arrow,
            "goal": sim_utils.SphereCfg(
                radius=0.06, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.9, 0.0))
            ),
        },
    )


@configclass
class LeaderTrajectoryCommandCfg(CommandTermCfg):
    """Configuration du leader simulé."""

    class_type: type = LeaderTrajectoryCommand
    asset_name: str = MISSING                              # robot qui suit (pour placer le leader devant lui)
    resampling_time_range: tuple[float, float] = (1e9, 1e9)  # pas de rééchantillonnage : seulement au reset
    terrain_prim_path: str = "/World/ground"
    ray_start_z: float = 20.0                              # départ des rayons verticaux (m), au-dessus de tout le terrain

    # --- trajectoire
    speed_range: tuple[float, float] = (0.4, 1.0)          # m/s, tirée à chaque waypoint
    max_yaw_rate: float = 1.5                              # rad/s
    goal_reached_dist: float = 0.3                         # m
    min_goal_dist: float = 1.5                             # m, distance mini du prochain waypoint au leader
    min_goal_dist_robot: float = 2.5                       # m, distance mini du prochain waypoint au robot
    area_half_size: float = 3.0                            # m, zone autorisée autour de l'origine (dalle de 8 m, 1 m de marge)
    pause_prob: float = 0.2                                # proba de pause à chaque waypoint
    pause_duration_range: tuple[float, float] = (0.5, 2.0) # s
    init_dist_range: tuple[float, float] = (1.0, 1.5)      # m, devant le robot au reset
    init_pause_range: tuple[float, float] = (0.5, 1.5)     # s, attente au départ
    trail_spacing: float = 0.2                             # m de marche entre deux miettes
    trail_length: int = 32                                 # nombre de miettes gardées (32 x 0.2 m = 6.4 m de trace)

    # --- corps (proportions humaines moyennes)
    human_height_range: tuple[float, float] = (1.60, 1.90) # m, taille tirée au reset
    pelvis_ratio: float = 0.53                             # hauteur du bassin / taille
    head_ratio: float = 0.93                               # hauteur du centre de la tête / taille
    shoulder_ratio: float = 0.82                           # hauteur des épaules / taille
    shoulder_width_ratio: float = 0.22                     # largeur d'épaules / taille (~0.39 m pour 1.75 m)
    hip_width_ratio: float = 0.11                          # écart des articulations de hanche / taille (~0.19 m)
    stride_base: float = 0.7                               # m, foulée = stride_base + stride_per_speed * v
    stride_per_speed: float = 0.6                          # s (0.4 m/s -> 0.94 m, 1.0 m/s -> 1.3 m)
    foot_lateral: float = 0.10                             # m, écart de chaque pied à l'axe du corps
    foot_lift: float = 0.12                                # m, hauteur max d'un pied en l'air
    pelvis_bob: float = 0.02                               # m, oscillation verticale du bassin
    full_gait_speed: float = 0.3                           # m/s, au-dessus : amplitude de marche complète

    leader_visualizer_cfg: VisualizationMarkersCfg = _leader_markers()
