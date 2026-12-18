"""Leader des débris : suit le parcours de sa dalle (debris/scenarios.py) au lieu de waypoints au hasard.

Différences avec LeaderTrajectoryCommand :
  - waypoints = trajet du scénario (approche, entrée, sortie, dégagement de chaque obstacle) ;
  - ralentit sur les obstacles ;
  - grimpe : si le sol devant est plus haut que max_step_human, il s'arrête et monte sur place
    (rebord, barrière, tas), puis avance ; il redescend à vitesse limitée ;
  - se baisse sous une barre : tête et bassin descendent selon la hauteur libre (raycast vers le HAUT
    contre les objets en hauteur), en regardant aussi 0.6 m devant pour se baisser à l'avance ;
  - passe de profil dans une fente : corps tourné de 90°, pieds l'un devant l'autre.
Ces réglages agissent sur le squelette (tête, bassin, pieds) ; les keypoints perçus (épaules, hanches)
en sont tirés ensuite par LeaderTrajectoryCommand._body_to_keypoints.
"""

from __future__ import annotations

import math
import numpy as np
import torch
import trimesh
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

from isaaclab.utils import configclass
from isaaclab.utils.math import wrap_to_pi
from isaaclab.utils.warp import convert_to_warp_mesh, raycast_mesh

from ..debris.scenarios import START_X, TILE_SIZE
from ..debris.terrain import overhead_boxes_world, route_table_world
from .leader_command import LeaderTrajectoryCommand, LeaderTrajectoryCommandCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

__all__ = ["LeaderRouteCommand", "LeaderRouteCommandCfg"]

_LFOOT, _RFOOT = 2, 3


class LeaderRouteCommand(LeaderTrajectoryCommand):
    cfg: LeaderRouteCommandCfg

    def __init__(self, cfg: LeaderRouteCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        n = self.num_envs
        # trajets de toutes les dalles, repère monde
        tab = route_table_world(cfg.rows, cfg.cols, cfg.layout_seed, cfg.gray_prob)                    # (R, C, M, 4)
        self._route_table = torch.tensor(tab, device=self.device)
        M = tab.shape[2]
        self.route = torch.zeros(n, M, 4, device=self.device)        # (num_envs, M, 4) x, y, lent, de profil
        self.wp_idx = torch.zeros(n, dtype=torch.long, device=self.device)  # (num_envs,) waypoint visé
        self.base_speed = torch.zeros(n, device=self.device)         # (num_envs,) vitesse de marche de l'épisode
        self.sideways = torch.zeros(n, dtype=torch.bool, device=self.device)  # (num_envs,) de profil en ce moment
        self.climbing = torch.zeros(n, dtype=torch.bool, device=self.device)  # (num_envs,) grimpe en ce moment
        self._tile_center = torch.zeros(n, 2, device=self.device)    # (num_envs, 2)
        # objets en hauteur : mesh warp pour la hauteur libre
        boxes = overhead_boxes_world(cfg.rows, cfg.cols, cfg.layout_seed, cfg.gray_prob)
        self._overhead_mesh = self._boxes_to_warp(boxes)
        self._up = torch.tensor([0.0, 0.0, 1.0], device=self.device)

    """
    Reset et waypoints.
    """

    def _resample_command(self, env_ids: Sequence[int]):
        if isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if len(ids) == 0:
            return
        terrain = self._env.scene.terrain
        r, c = terrain.terrain_levels[ids], terrain.terrain_types[ids]
        self.route[ids] = self._route_table[r, c]
        self._tile_center[ids] = self._env.scene.env_origins[ids, :2] + torch.tensor([-START_X, 0.0], device=self.device)
        self.base_speed[ids] = torch.empty(len(ids), device=self.device).uniform_(*self.cfg.speed_range)
        self.wp_idx[ids] = -1               # _new_goal (appelé par le parent) passe au waypoint 0
        self.sideways[ids] = False
        self.climbing[ids] = False
        super()._resample_command(ids)

    def _new_goal(self, ids: torch.Tensor):
        """Waypoint suivant du trajet (on reste sur le dernier), vitesse selon le segment."""
        M = self.route.shape[1]
        self.wp_idx[ids] = (self.wp_idx[ids] + 1).clamp(max=M - 1)
        wp = self.route[ids, self.wp_idx[ids]]                                          # (k, 4)
        self.goal_xy[ids] = wp[:, :2]
        slow = wp[:, 2] > 0.5
        self.speed[ids] = torch.where(slow, torch.full_like(wp[:, 0], self.cfg.obstacle_speed), self.base_speed[ids])
        self.sideways[ids] = wp[:, 3] > 0.5

    def _clamp_to_area(self, xy: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """Reste dans sa dalle (0.2 m de marge)."""
        c = self._tile_center[ids]                                                      # (k, 2)
        half = torch.tensor([TILE_SIZE[0] / 2 - 0.2, TILE_SIZE[1] / 2 - 0.2], device=self.device)
        return c + (xy - c).clamp(-half, half)

    """
    Grimper et descendre.
    """

    def _vertical_step(self, new_xy: torch.Tensor, ids: torch.Tensor, dt: float) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.cfg
        z = self.pos_w[:, 2]                                                            # (num_envs,)
        target = self._ground_z(new_xy, ids)                                            # (num_envs,) sol devant
        self.climbing = (target - z) > c.max_step_human
        # grimpe sur place tant que la marche est trop haute pour un simple pas
        xy = torch.where(self.climbing.unsqueeze(1), self.pos_w[:, :2], new_xy)         # (num_envs, 2)
        z_up = z + torch.minimum(torch.full_like(z, c.climb_rate * dt), target - z)
        z_down = torch.maximum(target, z - c.drop_rate * dt)
        new_z = torch.where(self.climbing, z_up, torch.where(target < z, z_down, target))
        return xy, new_z

    def _update_body_yaw(self):
        # de profil : le corps est tourné de 90° par rapport à la marche
        self.body_yaw[:] = wrap_to_pi(self.yaw + self.sideways.float() * (math.pi / 2))

    """
    Posture : se baisser, passer de profil.
    """

    def _compute_keypoints(self, xy, yaw, phase, amp, height, ids, base_z=None):
        kp = super()._compute_keypoints(xy, yaw, phase, amp, height, ids, base_z=base_z)   # (m, 4, 3)
        c = self.cfg
        m = xy.shape[0]
        fwd = torch.stack([torch.cos(yaw), torch.sin(yaw)], dim=1)                        # (m, 2)
        # de profil : un pied devant l'autre sur la ligne de marche
        side = self.sideways[ids]                                                         # (m,)
        if side.any():
            kp[side, _LFOOT, :2] = xy[side] + 0.15 * fwd[side]
            kp[side, _RFOOT, :2] = xy[side] - 0.15 * fwd[side]
        # se baisser : hauteur libre au-dessus du bassin et 0.6 m devant
        ground = base_z if base_z is not None else self._ground_z(xy, ids)                # (m,)
        clear = torch.minimum(
            self._clearance(xy, ground), self._clearance(xy + c.duck_lookahead * fwd, ground)
        )                                                                                 # (m,) inf si rien au-dessus
        duck = clear < height + 0.05                                                      # (m,)
        if duck.any():
            head = ground + clear - 0.13                                                  # tête sous la barre
            pelvis = ground + ((clear - 0.13) * 0.65).clamp(min=0.25)                     # genoux pliés / à quatre pattes
            kp[:, 0, 2] = torch.where(duck, torch.minimum(kp[:, 0, 2], head), kp[:, 0, 2])
            kp[:, 1, 2] = torch.where(duck, torch.minimum(kp[:, 1, 2], pelvis), kp[:, 1, 2])
        return kp

    def _clearance(self, xy: torch.Tensor, ground: torch.Tensor) -> torch.Tensor:
        """Hauteur libre au-dessus du sol en xy (rayon vers le haut contre les objets en hauteur). -> (m,), inf si rien"""
        if self._overhead_mesh is None:
            return torch.full_like(ground, float("inf"))
        m = xy.shape[0]
        starts = torch.cat([xy, (ground + 0.02).unsqueeze(1)], dim=1)                    # (m, 3)
        hits = raycast_mesh(starts, self._up.expand(m, 3), self._overhead_mesh)[0]        # (m, 3), inf si raté
        return hits[:, 2] - ground

    def _boxes_to_warp(self, boxes: list):
        """Liste de boîtes monde -> mesh warp (None si aucune)."""
        if not boxes:
            return None
        meshes = []
        for center, size in boxes:
            tf = np.eye(4)
            tf[:3, 3] = center
            meshes.append(trimesh.creation.box(extents=size, transform=tf))
        mesh = trimesh.util.concatenate(meshes)
        return convert_to_warp_mesh(np.asarray(mesh.vertices), np.asarray(mesh.faces).flatten(), device=self.device)

    @property
    def overhead_mesh(self):
        """Mesh warp des objets en hauteur (servira à l'occlusion, étape 7b)."""
        return self._overhead_mesh


@configclass
class LeaderRouteCommandCfg(LeaderTrajectoryCommandCfg):
    class_type: type = LeaderRouteCommand
    rows: int = MISSING                  # dimensions du terrain de débris (doivent être celles du générateur)
    cols: int = MISSING
    layout_seed: int = 0
    gray_prob: float = 0.0               # zone grise (point 2), voir scenarios.get_layout
    obstacle_speed: float = 0.3          # m/s sur les obstacles
    max_step_human: float = 0.25         # m, au-dessus : il grimpe au lieu de faire un pas
    climb_rate: float = 0.4              # m/s, vitesse verticale quand il grimpe
    drop_rate: float = 1.5               # m/s, vitesse verticale max en descente
    duck_lookahead: float = 0.6          # m, regarde la barre à l'avance pour se baisser
    goal_reached_dist: float = 0.25      # m (plus précis que sur terrain libre : les passages sont étroits)
