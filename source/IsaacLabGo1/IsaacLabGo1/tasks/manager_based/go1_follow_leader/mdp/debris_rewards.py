"""Récompenses, fin d'épisode et curriculum des débris (étape 8), basés sur le RETARD le long du chemin.

Pourquoi pas la distance en ligne droite du stage 1 : derrière un rebord infranchissable, l'humain est
à 1 m en ligne droite mais à 5 m de chemin. Récompenser la ligne droite pousse le robot contre le mur ;
récompenser le retard (DebrisNavCommand) le pousse à prendre le détour, et à imiter l'humain quand c'est possible
(le chemin le plus court passe alors par l'obstacle, comme l'humain).
"""

from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

from isaaclab.managers import ManagerTermBase, RewardTermCfg
from isaaclab.terrains import TerrainImporter

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from .debris_nav_command import DebrisNavCommand

__all__ = ["lag_tracking", "PathProgress", "lag_exceeded", "terrain_levels_debris"]


def _nav(env: ManagerBasedRLEnv, name: str) -> DebrisNavCommand:
    return env.command_manager.get_term(name)


def lag_tracking(
    env: ManagerBasedRLEnv,
    nav_name: str = "nav",
    lag_min: float = 1.0,
    lag_max: float = 2.5,
    std: float = 1.0,
) -> torch.Tensor:
    """1 quand le robot est entre lag_min et lag_max m de chemin derrière l'humain, diminue en dehors. -> (num_envs,)"""
    nav = _nav(env, nav_name)
    lag = nav.geodesic_robot() - nav.g_human                                      # (num_envs,) robot à jour
    err = (lag - lag_max).clamp(min=0.0) + (lag_min - lag).clamp(min=0.0)
    return torch.exp(-((err / std) ** 2))


class PathProgress(ManagerTermBase):
    """Vitesse le long du plus court chemin (m/s, bornée), comptée seulement quand le robot est en retard. -> (num_envs,)

    Donne un gradient clair même loin de l'humain (où lag_tracking est presque plat), sans pousser à doubler.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._prev = torch.zeros(env.num_envs, device=env.device)                 # (num_envs,) G_robot au pas précédent
        self._init = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids: Sequence[int] | None = None):
        if env_ids is None:
            env_ids = slice(None)
        self._init[env_ids] = False

    def __call__(
        self, env: ManagerBasedRLEnv, nav_name: str = "nav", lag_min: float = 1.0, max_speed: float = 1.0
    ) -> torch.Tensor:
        nav = _nav(env, nav_name)
        g = nav.geodesic_robot()                                                  # (num_envs,)
        prev = torch.where(self._init, self._prev, g)
        speed = ((prev - g) / env.step_dt).clamp(-max_speed, max_speed)           # > 0 : se rapproche de l'arrivée
        self._prev[:] = g
        self._init[:] = True
        behind = (g - nav.g_human) > lag_min
        # en avance (trop près) : avancer ne rapporte rien, reculer ne coûte rien
        return torch.where(behind, speed, torch.zeros_like(speed))


def lag_exceeded(env: ManagerBasedRLEnv, nav_name: str = "nav", max_lag: float = 6.0) -> torch.Tensor:
    """Fin d'épisode : plus de max_lag m de chemin de retard (perdu, coincé). -> (num_envs,) bool"""
    nav = _nav(env, nav_name)
    return (nav.geodesic_robot() - nav.g_human) > max_lag


def terrain_levels_debris(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    nav_name: str = "nav",
    up_mean_lag: float = 2.5,
    down_mean_lag: float = 4.0,
) -> torch.Tensor:
    """Monte : épisode fini sans échec ET retard moyen < up_mean_lag. Descend : échec OU retard moyen > down_mean_lag."""
    terrain: TerrainImporter = env.scene.terrain
    mean_lag = _nav(env, nav_name).episode_mean_lag()[env_ids]                     # (k,)
    timed_out = env.termination_manager.time_outs[env_ids]
    failed = env.termination_manager.terminated[env_ids]
    move_up = timed_out & (mean_lag < up_mean_lag)
    move_down = (failed | (mean_lag > down_mean_lag)) & ~move_up
    terrain.update_env_origins(env_ids, move_up, move_down)
    return torch.mean(terrain.terrain_levels.float())
