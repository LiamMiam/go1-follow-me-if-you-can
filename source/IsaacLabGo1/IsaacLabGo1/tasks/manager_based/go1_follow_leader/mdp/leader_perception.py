"""Ce que le robot perçoit du leader : une caméra + estimation de pose + odométrie simulées.

À chaque pas haut niveau (10 Hz) :
  1. odométrie : le robot intègre son déplacement avec du bruit -> pose estimée qui dérive ;
  2. mesure : keypoints (épaules et hanches, comme un détecteur de pose COCO), cap et vitesse du leader + bruit gaussien
     (plus fort quand il est loin), rangés tout de suite dans le repère odométrie
     avec la pose estimée de cet instant (comme une image horodatée sur le vrai robot) ;
  3. visibilité : 1 = vu, 0 = pas vu. Dropout aléatoire, et si activé (débris) : champ de vue de la caméra,
     portée max, et ligne de vue caméra -> chaque keypoint (raycast contre le terrain ET les objets en hauteur) ;
     le leader est "vu" si au moins min_visible_keypoints des 4 points le sont (un détecteur réel a besoin du corps) ;
  4. retard : la mesure n'arrive qu'après 1-2 pas (100-200 ms), tiré par env au reset ;
  5. le robot met à jour "le dernier leader vu" et pose une miette tous les crumb_spacing m
     de marche du leader. Une miette posée pendant que le leader n'était pas vu a un masque 0.

Les miettes restent dans le repère odométrie. À chaque observation, elles sont ramenées dans le
repère du robot avec la pose ESTIMÉE actuelle : une vieille miette est donc d'autant plus fausse
que l'odométrie a dérivé depuis, exactement comme sur le vrai robot.

C'est un CommandTerm (et pas une simple fonction d'observation) pour trois raisons :
mise à jour exactement une fois par pas (juste après le leader), reset par env géré
par Isaac Lab, et visualisation de debug intégrée.
"""

from __future__ import annotations

import math
import torch
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.utils import configclass
from isaaclab.utils.buffers import DelayBuffer
from isaaclab.utils.math import wrap_to_pi
from isaaclab.utils.warp import raycast_mesh

from .leader_command import HIPS, NUM_KEYPOINTS
from .trail_utils import odom_to_world, odom_to_yaw_frame, push_front, rot_xy, world_to_odom, yaw_from_quat

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from .leader_command import LeaderTrajectoryCommand

__all__ = ["LeaderPerception", "LeaderPerceptionCfg", "STATE_DIM", "CRUMB_DIM"]

# Paquet de mesure (avant retard), forme (num_envs, 18) : indices
_NKP = 3 * NUM_KEYPOINTS                                       # 12 valeurs de keypoints
_KP, _YAW, _VEL, _VIS, _DIST = slice(0, _NKP), _NKP, slice(_NKP + 1, _NKP + 4), _NKP + 4, _NKP + 5
_PACKET_DIM = _NKP + 6

# Dimensions des observations
STATE_DIM = _NKP + 6       # keypoints (12), cos/sin cap (2), vitesse xy (2), masque (1), temps depuis vu (1) = 18
CRUMB_DIM = _NKP + 1       # par miette : keypoints (12) + masque (1) = 13


class LeaderPerception(CommandTerm):
    """Perception bruitée, retardée, masquée du leader, avec une odométrie qui dérive.

    Sorties (repère de cap du robot, mises à jour à chaque pas) :
      - ``obs_state`` (num_envs, 18) : keypoints du dernier leader vu (4 x 3), cos/sin de son cap relatif (2),
        sa vitesse xy (2), masque "vu maintenant" (1), temps depuis la dernière vue normalisé (1) ;
      - ``obs_trail`` (num_envs, 13*K) : K miettes de keypoints (K x 4 x 3) puis leurs K masques ;
        miette masquée = keypoints à 0.
    """

    cfg: LeaderPerceptionCfg

    def __init__(self, cfg: LeaderPerceptionCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.robot: Articulation = env.scene[cfg.asset_name]
        # le leader est lu plus tard (env.command_manager n'existe pas encore pendant sa construction)
        self._leader: LeaderTrajectoryCommand | None = None
        n, k, P = self.num_envs, cfg.num_crumbs, NUM_KEYPOINTS

        # --- odométrie : pose estimée du robot (repère odométrie) et vraie pose au pas précédent
        self.est_pos = torch.zeros(n, 3, device=self.device)          # (num_envs, 3) seul xy dérive
        self.est_yaw = torch.zeros(n, device=self.device)             # (num_envs,)
        self._odom_scale = torch.zeros(n, device=self.device)         # (num_envs,) erreur d'échelle de l'épisode
        self._prev_pos = torch.zeros(n, 3, device=self.device)        # (num_envs, 3)
        self._prev_yaw = torch.zeros(n, device=self.device)           # (num_envs,)

        # --- retard (en pas haut niveau)
        self._delay = DelayBuffer(history_length=cfg.latency_steps_range[1], batch_size=n, device=self.device)

        # --- dernier leader vu (repère odométrie)
        self.seen_kp_o = torch.zeros(n, P, 3, device=self.device)     # (num_envs, 4, 3)
        self.seen_yaw_o = torch.zeros(n, device=self.device)          # (num_envs,)
        self.seen_vel_o = torch.zeros(n, 3, device=self.device)       # (num_envs, 3)
        self.seen_mask = torch.zeros(n, device=self.device)           # (num_envs,) 1 = vu à ce pas
        self.time_since_seen = torch.zeros(n, device=self.device)     # (num_envs,) s

        # --- miettes perçues (repère odométrie), indice 0 = plus récente
        self.crumbs_o = torch.zeros(n, k, P, 3, device=self.device)   # (num_envs, K, 4, 3)
        self.crumbs_mask = torch.zeros(n, k, device=self.device)      # (num_envs, K) 1 = vue, 0 = pas vue / vide
        self._last_crumb_dist = torch.zeros(n, device=self.device)    # (num_envs,)

        # --- sorties pour la politique (repère du robot)
        self.obs_state = torch.zeros(n, STATE_DIM, device=self.device)      # (num_envs, 18)
        self.obs_trail = torch.zeros(n, CRUMB_DIM * k, device=self.device)  # (num_envs, 13K)

        # --- visibilité détaillée de ce pas (avant retard), pour les tests et les logs
        self.in_fov = torch.ones(n, dtype=torch.bool, device=self.device)     # (num_envs,) dans le champ et la portée
        self.in_los = torch.ones(n, dtype=torch.bool, device=self.device)     # (num_envs,) pas caché par un obstacle
        # --- carte de hauteur : 1 = case vue par la caméra, 0 = cachée (si map_sensor_name est donné)
        self.map_visible: torch.Tensor | None = None                          # (num_envs, nb_rayons)
        self._cam_offset = torch.tensor(cfg.camera_offset, device=self.device)  # (3,)
        self._occluder_meshes: list | None = None

        self._pos_std = torch.tensor(cfg.pos_noise_std, device=self.device)  # (3,)
        self.metrics["seen_ratio"] = torch.zeros(n, device=self.device)
        self.metrics["odom_pos_error"] = torch.zeros(n, device=self.device)
        self.metrics["odom_yaw_error"] = torch.zeros(n, device=self.device)
        self.metrics["in_fov_ratio"] = torch.zeros(n, device=self.device)
        self.metrics["in_los_ratio"] = torch.zeros(n, device=self.device)

    def __str__(self) -> str:
        c = self.cfg
        return (
            "LeaderPerception:\n"
            f"\t{c.num_crumbs} miettes de {NUM_KEYPOINTS} keypoints tous les {c.crumb_spacing} m, dropout {c.dropout_prob}, "
            f"retard {c.latency_steps_range} pas, bruit position {c.pos_noise_std} m (+{c.pos_noise_per_m} m/m)\n"
            f"\todométrie : {c.odom_pos_noise} m/sqrt(m), échelle {c.odom_scale_error_range}, "
            f"cap {c.odom_yaw_noise_per_rad} rad/rad + {c.odom_yaw_random_walk} rad/sqrt(s)\n"
            f"\tcaméra : champ {c.fov_deg} deg, portée {c.max_range} m, occlusion {c.occlusion}, carte masquée {c.map_sensor_name}"
        )

    """
    Propriétés.
    """

    @property
    def command(self) -> torch.Tensor:
        return torch.cat([self.obs_state, self.obs_trail], dim=1)  # (num_envs, 18 + 13K)

    @property
    def leader(self) -> LeaderTrajectoryCommand:
        """Le terme du leader (vérité terrain), récupéré au premier usage."""
        if self._leader is None:
            self._leader = self._env.command_manager.get_term(self.cfg.leader_command_name)
        return self._leader

    def odom_to_world(self, points_o: torch.Tensor) -> torch.Tensor:
        """Vraie position monde de points rangés dans l'odométrie (affichage, tests). (num_envs, ..., 3) -> idem"""
        return odom_to_world(points_o, self.robot.data.root_pos_w, self._robot_yaw(), self.est_pos, self.est_yaw)

    def camera_pos_w(self) -> torch.Tensor:
        """Position monde de la caméra (avant du tronc, suit le cap et la hauteur du tronc). -> (num_envs, 3)"""
        pos, yaw = self.robot.data.root_pos_w, self._robot_yaw()
        xy = pos[:, :2] + rot_xy(self._cam_offset[:2].expand(self.num_envs, 2), yaw)       # (num_envs, 2)
        return torch.cat([xy, pos[:, 2:] + self._cam_offset[2]], dim=1)

    def line_of_sight(
        self, points_w: torch.Tensor, margin: float, max_dist: float = 20.0, xy_tol: float | None = None
    ) -> torch.Tensor:
        """True si rien ne cache le point depuis la caméra (terrain + objets en hauteur). (num_envs, P, 3) -> (num_envs, P)

        Un obstacle touché à moins de (distance - margin) cache le point. Point non fini -> False.
        xy_tol (carte) : un obstacle touché à moins de xy_tol (horizontalement) du point ne le cache pas.
        Ex. : le dessus d'un mur n'est pas visible, mais sa face avant l'est, dans la même case -> case connue.
        """
        n, P = points_w.shape[:2]
        cam = self.camera_pos_w().unsqueeze(1).expand(n, P, 3)                              # (num_envs, P, 3)
        rel = points_w - cam
        d = rel.norm(dim=2)                                                                 # (num_envs, P)
        ok = torch.isfinite(d)
        dirs = torch.where(ok.unsqueeze(2), rel / d.clamp(min=1e-3).unsqueeze(2), torch.zeros_like(rel))
        dirs[..., 2] = torch.where(ok, dirs[..., 2], torch.ones_like(d))                    # rayon factice vers le haut
        starts, dirs = cam.contiguous(), dirs.contiguous()                                  # 3D : raycast_mesh rend (n, P)
        for mesh in self._occluders():
            hits, hit_d = raycast_mesh(starts, dirs, mesh, max_dist=max_dist, return_distance=True)[:2]  # (n, P, 3), (n, P)
            blocked = hit_d < d - margin
            if xy_tol is not None:
                blocked &= (hits[..., :2] - points_w[..., :2]).norm(dim=2) > xy_tol
            ok &= ~blocked
        return ok

    def _occluders(self) -> list:
        """Meshs warp qui cachent la vue : terrain (et objets en hauteur s'il y en a). Lus une fois chez le leader."""
        if self._occluder_meshes is None:
            ld = self.leader
            meshes = [ld._terrain_mesh]
            overhead = getattr(ld, "overhead_mesh", None)
            if overhead is not None:
                meshes.append(overhead)
            self._occluder_meshes = meshes
        return self._occluder_meshes

    """
    Interface CommandTerm.
    """

    def _resample_command(self, env_ids: Sequence[int]):
        # appelé au reset (après le reset du leader, grâce à l'ordre dans CommandsCfg)
        if isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if len(ids) == 0:
            return
        c = self.cfg
        # odométrie : repère odométrie = monde au début de l'épisode
        pos, yaw = self.robot.data.root_pos_w[ids], self._robot_yaw()[ids]
        self.est_pos[ids], self.est_yaw[ids] = pos, yaw
        self._prev_pos[ids], self._prev_yaw[ids] = pos, yaw
        self._odom_scale[ids] = torch.empty(len(ids), device=self.device).uniform_(*c.odom_scale_error_range)
        # nouveau retard pour ces envs, buffer vidé
        lags = torch.randint(
            c.latency_steps_range[0], c.latency_steps_range[1] + 1, (len(ids),), device=self.device, dtype=torch.int
        )  # (k,) int32 : le DelayBuffer d'Isaac Lab stocke ses retards en int32
        self._delay.set_time_lag(lags, ids)
        self._delay.reset(ids)
        # au départ le robot voit le leader (une mesure sans retard)
        m = self._measure()[ids]                                       # (k, 18)
        self.seen_kp_o[ids] = m[:, _KP].view(-1, NUM_KEYPOINTS, 3)
        self.seen_yaw_o[ids] = m[:, _YAW]
        self.seen_vel_o[ids] = m[:, _VEL]
        self.seen_mask[ids] = 1.0
        self.time_since_seen[ids] = 0.0
        # miettes vidées, première miette = cette mesure
        self.crumbs_o[ids] = 0.0
        self.crumbs_mask[ids] = 0.0
        self.crumbs_o[ids, 0] = self.seen_kp_o[ids]
        self.crumbs_mask[ids, 0] = 1.0
        self._last_crumb_dist[ids] = m[:, _DIST]
        self._update_map_visibility()
        self._compute_obs()

    def _update_command(self):
        self._update_odometry()
        packet = self._measure()                                       # (num_envs, 18) mesure de maintenant
        delayed = self._delay.compute(packet)                          # (num_envs, 18) mesure arrivée maintenant
        self._ingest(delayed)
        self._update_map_visibility()
        self._compute_obs()

    def _update_metrics(self):
        self.metrics["seen_ratio"] = self.seen_mask.clone()
        self.metrics["odom_pos_error"] = (self.est_pos[:, :2] - self.robot.data.root_pos_w[:, :2]).norm(dim=1)
        self.metrics["odom_yaw_error"] = wrap_to_pi(self.est_yaw - self._robot_yaw()).abs()
        self.metrics["in_fov_ratio"] = self.in_fov.float()
        self.metrics["in_los_ratio"] = self.in_los.float()

    """
    Modèle de l'odométrie.
    """

    def _update_odometry(self):
        """Intègre le vrai déplacement du robot (dans son repère) avec du bruit, sur la pose estimée."""
        c, dt = self.cfg, self._env.step_dt
        pos, yaw = self.robot.data.root_pos_w, self._robot_yaw()                           # (num_envs, 3), (num_envs,)
        d_b = rot_xy(pos[:, :2] - self._prev_pos[:, :2], -self._prev_yaw)                  # (num_envs, 2) déplacement, repère robot
        d_yaw = wrap_to_pi(yaw - self._prev_yaw)                                           # (num_envs,) rotation
        # bruit : variance proportionnelle à la distance (marche aléatoire) + erreur d'échelle constante
        dist = d_b.norm(dim=1, keepdim=True)                                               # (num_envs, 1)
        d_b_est = d_b * (1.0 + self._odom_scale.unsqueeze(1)) + torch.randn_like(d_b) * c.odom_pos_noise * dist.sqrt()
        yaw_std = c.odom_yaw_noise_per_rad * d_yaw.abs() + c.odom_yaw_random_walk * math.sqrt(dt)  # (num_envs,)
        # le déplacement est ajouté dans la direction que le robot CROIT avoir
        self.est_pos[:, :2] += rot_xy(d_b_est, self.est_yaw)
        self.est_pos[:, 2] = pos[:, 2]
        self.est_yaw = wrap_to_pi(self.est_yaw + d_yaw + torch.randn_like(d_yaw) * yaw_std)
        self._prev_pos[:] = pos
        self._prev_yaw[:] = yaw

    """
    Modèle de perception.
    """

    def _measure(self) -> torch.Tensor:
        """Mesure bruitée du leader (déjà dans le repère odométrie) + visibilité + distance parcourue. -> (num_envs, 18)"""
        c, ld = self.cfg, self.leader
        robot_pos, robot_yaw = self.robot.data.root_pos_w, self._robot_yaw()
        dist = (ld.keypoints_w[:, HIPS].mean(1) - robot_pos).norm(dim=1, keepdim=True)     # (num_envs, 1) distance au bassin
        pos_std = (self._pos_std + c.pos_noise_per_m * dist).unsqueeze(1)                  # (num_envs, 1, 3)
        kp_w = ld.keypoints_w + torch.randn_like(ld.keypoints_w) * pos_std                 # (num_envs, 4, 3)
        yaw_w = ld.body_yaw + torch.randn_like(ld.body_yaw) * c.yaw_noise_std                       # (num_envs,)
        vel_w = ld.vel_w + torch.randn_like(ld.vel_w) * c.vel_noise_std                    # (num_envs, 3)
        # monde -> odométrie, avec la pose estimée de cet instant
        dyaw_odom = self.est_yaw - robot_yaw                                               # (num_envs,) erreur de cap de l'odométrie
        kp_o = world_to_odom(kp_w, robot_pos, robot_yaw, self.est_pos, self.est_yaw)       # (num_envs, 4, 3)
        yaw_o = wrap_to_pi(yaw_w + dyaw_odom)                                              # (num_envs,)
        vel_o = torch.cat([rot_xy(vel_w[:, :2], dyaw_odom), vel_w[:, 2:]], dim=1)          # (num_envs, 3)
        vis = self._visibility()                                                           # (num_envs,)
        return torch.cat(
            [kp_o.flatten(1), yaw_o.unsqueeze(1), vel_o, vis.unsqueeze(1), ld.dist_travelled.unsqueeze(1)], dim=1
        )

    def _visibility(self) -> torch.Tensor:
        """1 = leader vu, 0 = pas vu. (num_envs,)

        vu = pas de détection ratée (dropout)
             ET au moins min_visible_keypoints keypoints à la fois dans le champ horizontal, à portée
             (si fov_deg / max_range) et non cachés par un mur, un tas ou une barre (si occlusion).
        """
        c, ld = self.cfg, self.leader
        detected = torch.rand(self.num_envs, device=self.device) >= c.dropout_prob             # (num_envs,)
        targets = ld.keypoints_w                                                            # (num_envs, 4, 3) épaules, hanches
        rel = targets - self.camera_pos_w().unsqueeze(1)                                    # (num_envs, 4, 3)
        fov = torch.ones(targets.shape[:2], dtype=torch.bool, device=self.device)           # (num_envs, 4)
        if c.fov_deg is not None:
            bearing = wrap_to_pi(torch.atan2(rel[..., 1], rel[..., 0]) - self._robot_yaw().unsqueeze(1))
            fov &= bearing.abs() <= math.radians(c.fov_deg) / 2
        if c.max_range is not None:
            fov &= rel.norm(dim=2) <= c.max_range
        los = self.line_of_sight(targets, c.los_margin) if c.occlusion else torch.ones_like(fov)  # (num_envs, 4)
        need = c.min_visible_keypoints
        seen = (fov & los).sum(dim=1) >= need                                               # (num_envs,)
        self.in_fov = fov.sum(dim=1) >= need
        self.in_los = los.sum(dim=1) >= need
        return (detected & seen).float()

    def _update_map_visibility(self):
        """Cases de la carte de hauteur vues par la caméra (pas cachées par un obstacle). -> self.map_visible (num_envs, R)

        Pas de champ de vue ici : une carte d'élévation réelle (elevation_mapping) garde en mémoire ce que la
        caméra a vu avant (derrière et sur les côtés du robot). Ce qui n'a jamais été vu, c'est ce qui est
        caché derrière un mur ou un tas : c'est ce qu'on masque.
        """
        name = self.cfg.map_sensor_name
        if name is None:
            return
        hits = self._env.scene.sensors[name].data.ray_hits_w                                # (num_envs, R, 3), inf si raté
        c = self.cfg
        self.map_visible = self.line_of_sight(hits, c.map_los_margin, xy_tol=c.map_xy_tol).float()

    def _ingest(self, m: torch.Tensor):
        """Le robot reçoit la mesure (retardée) : met à jour le dernier leader vu et les miettes."""
        c = self.cfg
        vis = m[:, _VIS] > 0.5                                                             # (num_envs,)
        kp = m[:, _KP].view(-1, NUM_KEYPOINTS, 3)                                          # (num_envs, 4, 3)
        self.seen_mask = vis.float()
        self.time_since_seen = torch.where(vis, 0.0, self.time_since_seen + self._env.step_dt)
        self.seen_kp_o[vis] = kp[vis]
        self.seen_yaw_o[vis] = m[vis, _YAW]
        self.seen_vel_o[vis] = m[vis, _VEL]
        # une miette tous les crumb_spacing m de marche du leader ; keypoints inconnus si pas vu
        add = (m[:, _DIST] - self._last_crumb_dist) >= c.crumb_spacing                    # (num_envs,)
        ids = add.nonzero().flatten()
        crumb = kp * vis.float().view(-1, 1, 1)                                            # (num_envs, 4, 3), 0 si pas vu
        push_front(self.crumbs_o, ids, crumb[ids])
        push_front(self.crumbs_mask, ids, vis.float()[ids])
        self._last_crumb_dist[ids] = m[ids, _DIST]

    def _compute_obs(self):
        """Exprime tout dans le repère de cap du robot, avec la pose estimée (pas la vraie)."""
        c, n = self.cfg, self.num_envs
        robot_z = self.robot.data.root_pos_w[:, 2]                                         # (num_envs,)
        # dernier leader vu (reste affiché quand il n'est plus vu ; le masque et l'âge le disent)
        kp_b = odom_to_yaw_frame(self.seen_kp_o, self.est_pos, self.est_yaw, robot_z)      # (num_envs, 4, 3)
        dyaw = wrap_to_pi(self.seen_yaw_o - self.est_yaw)                                  # (num_envs,)
        vel_b = rot_xy(self.seen_vel_o[:, :2], -self.est_yaw)                              # (num_envs, 2)
        age = (self.time_since_seen / c.max_time_since_seen).clamp(max=1.0)                # (num_envs,)
        self.obs_state[:] = torch.cat(
            [kp_b.flatten(1), torch.cos(dyaw).unsqueeze(1), torch.sin(dyaw).unsqueeze(1), vel_b,
             self.seen_mask.unsqueeze(1), age.unsqueeze(1)], dim=1
        )
        # miettes
        crumbs_b = odom_to_yaw_frame(self.crumbs_o, self.est_pos, self.est_yaw, robot_z)   # (num_envs, K, 4, 3)
        crumbs_b = crumbs_b * self.crumbs_mask.view(n, -1, 1, 1)                           # masquées -> 0
        self.obs_trail[:] = torch.cat([crumbs_b.flatten(1), self.crumbs_mask], dim=1)

    def _robot_yaw(self) -> torch.Tensor:
        return yaw_from_quat(self.robot.data.root_quat_w)                                  # (num_envs,)

    """
    Visualisation : là où le robot CROIT que sont les miettes (bassin, vert) et le dernier leader vu
    (4 keypoints : cyan = vu maintenant, rouge = caché, le robot garde la dernière position vue).
    Avec la dérive, les vieilles miettes vertes s'écartent peu à peu de la vraie trace.
    """

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            if not hasattr(self, "perception_visualizer"):
                self.perception_visualizer = VisualizationMarkers(self.cfg.visualizer_cfg)
            self.perception_visualizer.set_visibility(True)
        elif hasattr(self, "perception_visualizer"):
            self.perception_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        if not self.robot.is_initialized:
            return
        n, K = self.num_envs, self.cfg.num_crumbs
        crumbs = self.odom_to_world(self.crumbs_o[:, :, HIPS].mean(2))                     # (num_envs, K, 3) bassins
        crumbs[self.crumbs_mask < 0.5] = torch.tensor([0.0, 0.0, -100.0], device=self.device)  # cachées sous le sol
        seen = self.odom_to_world(self.seen_kp_o)                                          # (num_envs, 4, 3)
        trans = torch.cat([crumbs.reshape(-1, 3), seen.reshape(-1, 3)])                    # (num_envs*(K+4), 3)
        # dernier leader vu : cyan s'il est vu maintenant, rouge s'il est perdu de vue (position mémorisée)
        lost = (self.seen_mask < 0.5).long().repeat_interleave(NUM_KEYPOINTS)              # (num_envs*4,)
        idx = torch.cat([torch.zeros(n * K, dtype=torch.long, device=self.device), 1 + lost])
        self.perception_visualizer.visualize(trans, marker_indices=idx)


@configclass
class LeaderPerceptionCfg(CommandTermCfg):
    """Configuration de la perception du leader."""

    class_type: type = LeaderPerception
    asset_name: str = MISSING
    leader_command_name: str = "leader"                        # nom du LeaderTrajectoryCommand dans CommandsCfg
    resampling_time_range: tuple[float, float] = (1e9, 1e9)    # seulement au reset

    # --- miettes
    num_crumbs: int = 16                                       # K miettes (16 x 0.2 m = 3.2 m de trace)
    crumb_spacing: float = 0.2                                 # m de marche du leader entre deux miettes
    # --- détection / estimation de pose
    pos_noise_std: tuple[float, float, float] = (0.05, 0.05, 0.03)  # m, bruit de base sur (x, y, z) de chaque keypoint
    pos_noise_per_m: float = 0.02                              # m de bruit en plus par m de distance
    yaw_noise_std: float = 0.1                                 # rad
    vel_noise_std: float = 0.1                                 # m/s
    dropout_prob: float = 0.03                                 # proba de détection ratée par pas
    latency_steps_range: tuple[int, int] = (1, 2)              # retard en pas haut niveau (x 0.1 s = 100-200 ms)
    max_time_since_seen: float = 5.0                           # s, pour normaliser "temps depuis la dernière vue"
    # --- odométrie (proche d'une odométrie de jambes + IMU ; à recaler sur le vrai Go1)
    odom_pos_noise: float = 0.03                               # m / sqrt(m) : bruit de marche aléatoire en xy
    odom_scale_error_range: tuple[float, float] = (-0.03, 0.03)  # erreur d'échelle des distances, tirée par épisode
    odom_yaw_noise_per_rad: float = 0.02                       # rad de bruit par rad tourné
    odom_yaw_random_walk: float = 0.01                         # rad / sqrt(s) : dérive du gyroscope
    # --- caméra (étape 7b ; désactivé au stage 1, activé dans les débris)
    camera_offset: tuple[float, float, float] = (0.28, 0.0, 0.05)  # m, caméra avant du Go1 dans le repère de cap du tronc
    fov_deg: float | None = None                               # champ horizontal (deg) ; None = voit tout autour
    max_range: float | None = None                             # m, portée de la détection ; None = illimitée
    occlusion: bool = False                                    # ligne de vue contre le terrain et les objets en hauteur
    los_margin: float = 0.15                                   # m : obstacle touché avant (distance - marge) = caché
    min_visible_keypoints: int = 2                             # sur 4 : en dessous, le détecteur ne trouve pas la personne
    map_sensor_name: str | None = None                         # RayCaster de la carte de hauteur à masquer (None = pas de masque)
    map_los_margin: float = 0.1                                # m, même chose pour les cases de la carte
    map_xy_tol: float = 0.2                                    # m, un obstacle dans la case (face avant d'un mur) ne la cache pas

    visualizer_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/Command/leader_perception",
        markers={
            "crumb": sim_utils.SphereCfg(
                radius=0.04, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.9, 0.2))
            ),
            "seen": sim_utils.SphereCfg(
                radius=0.05, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.8, 1.0))
            ),
            "lost": sim_utils.SphereCfg(
                radius=0.05, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.1, 0.1))
            ),
        },
    )
