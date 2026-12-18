"""Navigation privilégiée dans les débris (professeur, récompenses, curriculum, évaluation).

À chaque pas, après le leader :
  - G_robot  : distance du plus court chemin du robot jusqu'à l'arrivée de sa dalle ;
  - G_humain : même chose depuis la position de l'humain (définie aussi quand il est SUR un obstacle) ;
  - retard   = G_robot - G_humain : de combien de mètres de chemin le robot est derrière l'humain.
    Un humain à 1 m derrière un rebord infranchissable peut être à 5 m de chemin : c'est ce que dit le retard ;
  - point de visée : ~1 m plus loin sur le plus court chemin du robot (la "boussole").

Point 2 (zone grise, cfg.gray_prob > 0) : ``risk`` (RISK_OBS_DIM), entrée privilégiée du professeur sur le
prochain franchissement : est-il en zone grise, probabilité MESURÉE de le réussir (capability_curves.py), distance,
surcoût du détour en m de chemin, et boussole du détour (chemin avec le passage gris fermé).
La boussole normale passe par le passage gris (optimiste) : c'est au professeur de décider s'il tente.

C'est un CommandTerm, comme LeaderPerception : mise à jour une fois par pas, reset par env, logs, affichage.
"""

from __future__ import annotations

import torch
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.utils import configclass

from ..debris.navigation import DebrisNavGrid
from ..debris.scenarios import get_layout
from ..debris.terrain import DEBRIS_SEED
from .trail_utils import rot_xy, yaw_from_quat

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

__all__ = ["DebrisNavCommand", "DebrisNavCommandCfg", "NAV_OBS_DIM", "RISK_OBS_DIM", "nav_risk"]

NAV_OBS_DIM = 4   # point de visée dans le repère du robot (2), retard normalisé (1), distance à l'arrivée normalisée (1)
RISK_OBS_DIM = 6  # zone grise devant (1), p de réussite (1), distance (1), surcoût du détour (1), boussole du détour (2)


def nav_risk(env: ManagerBasedRLEnv, command_name: str = "nav") -> torch.Tensor:
    """Entrée privilégiée du professeur pour le point 2 (décider près des limites). -> (num_envs, 6)"""
    return env.command_manager.get_term(command_name).risk


class DebrisNavCommand(CommandTerm):
    cfg: DebrisNavCommandCfg

    def __init__(self, cfg: DebrisNavCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.robot: Articulation = env.scene[cfg.asset_name]
        self.grid = DebrisNavGrid(cfg.rows, cfg.cols, cfg.layout_seed, self.device, gray_prob=cfg.gray_prob)
        n = self.num_envs
        # franchissements de chaque dalle : x0, fin de bande, zone grise, p de réussite -> (R, C, K, 4)
        layout = get_layout(cfg.layout_seed, cfg.rows, cfg.cols, cfg.gray_prob)
        self._crossings = torch.tensor(
            [[[[cr.x0, cr.x0 + cr.depth, float(cr.gray), cr.p_success] for cr in layout[r][c].crossings]
              for c in range(cfg.cols)] for r in range(cfg.rows)],
            dtype=torch.float32, device=self.device,
        )
        self.risk = torch.zeros(n, RISK_OBS_DIM, device=self.device)       # (num_envs, 6)
        self.g_robot = torch.zeros(n, device=self.device)        # (num_envs,) m de chemin jusqu'à l'arrivée
        self.g_human = torch.zeros(n, device=self.device)        # (num_envs,)
        self.g_start = torch.ones(n, device=self.device)         # (num_envs,) G_robot au départ (normalisation)
        self.lag = torch.zeros(n, device=self.device)            # (num_envs,) G_robot - G_humain
        self.target_w = torch.zeros(n, 2, device=self.device)    # (num_envs, 2) point de visée
        self.obs = torch.zeros(n, NAV_OBS_DIM, device=self.device)
        # stats d'épisode (curriculum, évaluation)
        self.ep_lag_sum = torch.zeros(n, device=self.device)
        self.ep_steps = torch.zeros(n, device=self.device)
        self.metrics["geodesic_lag"] = torch.zeros(n, device=self.device)
        self.metrics["path_done"] = torch.zeros(n, device=self.device)

    def __str__(self) -> str:
        return f"DebrisNavCommand : grille {self.grid.H} x {self.grid.W} cases de {self.grid.res} m, visée à {self.cfg.lookahead_steps} cases"

    @property
    def command(self) -> torch.Tensor:
        return self.obs                                          # (num_envs, 4)

    def _tile(self) -> tuple[torch.Tensor, torch.Tensor]:
        t = self._env.scene.terrain
        return t.terrain_levels, t.terrain_types                # (num_envs,), (num_envs,)

    def geodesic_robot(self) -> torch.Tensor:
        """G_robot à la position ACTUELLE du robot (les récompenses l'appellent, avant la mise à jour du pas). -> (num_envs,)"""
        r, c = self._tile()
        return self.grid.geodesic(r, c, self.robot.data.root_pos_w[:, :2])

    def episode_mean_lag(self) -> torch.Tensor:
        return self.ep_lag_sum / self.ep_steps.clamp(min=1.0)   # (num_envs,)

    def _resample_command(self, env_ids: Sequence[int]):
        if isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if len(ids) == 0:
            return
        self.ep_lag_sum[ids] = 0.0
        self.ep_steps[ids] = 0.0
        self._compute()
        self.g_start[ids] = self.g_robot[ids].clamp(min=1.0)

    def _update_command(self):
        self._compute()
        self.ep_lag_sum += self.lag
        self.ep_steps += 1.0

    def _update_metrics(self):
        self.metrics["geodesic_lag"] = self.lag.clone()
        self.metrics["path_done"] = 1.0 - self.g_robot / self.g_start

    def _compute(self):
        c = self.cfg
        r, col = self._tile()
        leader = self._env.command_manager.get_term(c.leader_command_name)
        pos = self.robot.data.root_pos_w[:, :2]                                       # (num_envs, 2)
        self.g_robot = self.grid.geodesic(r, col, pos)
        self.g_human = self.grid.geodesic(r, col, leader.pos_w[:, :2])
        self.lag = self.g_robot - self.g_human
        self.target_w = self.grid.lookahead(r, col, pos, c.lookahead_steps)            # (num_envs, 2)
        yaw = yaw_from_quat(self.robot.data.root_quat_w)
        target_b = rot_xy(self.target_w - pos, -yaw)                                   # (num_envs, 2) repère de cap
        self.obs = torch.cat([
            target_b,
            (self.lag / c.lag_scale).clamp(-2.0, 2.0).unsqueeze(1),
            (self.g_robot / self.g_start).clamp(0.0, 2.0).unsqueeze(1),
        ], dim=1)
        if c.gray_prob > 0.0:
            self.risk = self._compute_risk(r, col, pos, yaw, target_b)

    def _compute_risk(self, r, col, pos, yaw, target_b) -> torch.Tensor:
        """Prochain franchissement pas encore passé : zone grise ?, p, distance, surcoût du détour, boussole du détour."""
        c = self.cfg
        cr = self._crossings[r, col]                                                    # (num_envs, K, 4)
        x = pos[:, 0] - self.grid.tile_center[r, col, 0]                                # (num_envs,) x dans la dalle
        ahead = x.unsqueeze(1) < cr[:, :, 1] + 0.3                                      # (num_envs, K) pas encore passé
        k = torch.where(ahead.any(1), ahead.float().argmax(1), torch.full_like(x, cr.shape[1] - 1, dtype=torch.long))
        nxt = cr.gather(1, k.view(-1, 1, 1).expand(-1, 1, 4)).squeeze(1)                # (num_envs, 4)
        gray = nxt[:, 2] * ahead.any(1).float()                                         # (num_envs,) 1 si zone grise devant
        extra = (self.grid.geodesic_safe(r, col, pos) - self.g_robot).clamp(0.0, 3.0 * c.lag_scale)  # (num_envs,) m
        safe_w = self.grid.lookahead(r, col, pos, c.lookahead_steps, safe=True)         # (num_envs, 2)
        safe_b = torch.where(gray.unsqueeze(1) > 0, rot_xy(safe_w - pos, -yaw), target_b)
        return torch.cat([
            gray.unsqueeze(1),
            (nxt[:, 3] * gray).unsqueeze(1),
            (((nxt[:, 0] - x) / 5.0).clamp(-0.5, 1.0) * gray).unsqueeze(1),
            (extra / c.lag_scale * gray).unsqueeze(1),
            safe_b,
        ], dim=1)

    """
    Affichage : point de visée (jaune).
    """

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            if not hasattr(self, "target_visualizer"):
                self.target_visualizer = VisualizationMarkers(self.cfg.visualizer_cfg)
            self.target_visualizer.set_visibility(True)
        elif hasattr(self, "target_visualizer"):
            self.target_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        if not self.robot.is_initialized:
            return
        z = self.robot.data.root_pos_w[:, 2:] + 0.1
        self.target_visualizer.visualize(torch.cat([self.target_w, z], dim=1))


@configclass
class DebrisNavCommandCfg(CommandTermCfg):
    class_type: type = DebrisNavCommand
    asset_name: str = MISSING
    leader_command_name: str = "leader"
    rows: int = MISSING                       # dimensions du terrain de débris (celles du générateur)
    cols: int = MISSING
    layout_seed: int = DEBRIS_SEED
    gray_prob: float = 0.0                    # zone grise (point 2) : calcule aussi ``risk``
    lookahead_steps: int = 8                  # ~1 m devant sur le plus court chemin
    lag_scale: float = 3.0                    # m, pour normaliser le retard dans l'observation
    resampling_time_range: tuple[float, float] = (1e9, 1e9)
    visualizer_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/Command/debris_nav",
        markers={
            "target": sim_utils.SphereCfg(
                radius=0.06, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.85, 0.1))
            ),
        },
    )
