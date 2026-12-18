"""Curriculum de terrain pour le suivi."""

from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

from isaaclab.terrains import TerrainImporter

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

__all__ = ["terrain_levels_follow"]


def terrain_levels_follow(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    command_name: str = "leader",
    up_mean_dist: float = 2.0,
    down_mean_dist: float = 3.0,
) -> torch.Tensor:
    """Appelé à la fin de chaque épisode (avant le reset) pour les envs env_ids.

    - monte d'un niveau : épisode allé jusqu'au bout (ni chute, ni leader perdu) ET distance moyenne < up_mean_dist ;
    - descend d'un niveau : chute ou leader perdu, OU distance moyenne > down_mean_dist.
    La condition sur la distance empêche un robot qui reste sur place de monter.
    """
    terrain: TerrainImporter = env.scene.terrain
    leader = env.command_manager.get_term(command_name)
    mean_dist = leader.episode_mean_dist()[env_ids]                                    # (k,)
    timed_out = env.termination_manager.time_outs[env_ids]                             # (k,)
    failed = env.termination_manager.terminated[env_ids]                               # (k,) chute ou leader perdu
    move_up = timed_out & (mean_dist < up_mean_dist)
    move_down = (failed | (mean_dist > down_mean_dist)) & ~move_up
    terrain.update_env_origins(env_ids, move_up, move_down)
    return torch.mean(terrain.terrain_levels.float())
