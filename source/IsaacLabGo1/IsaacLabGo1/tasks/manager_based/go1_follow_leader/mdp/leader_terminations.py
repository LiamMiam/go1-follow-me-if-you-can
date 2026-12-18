"""Fins d'épisode propres au suivi."""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

__all__ = ["leader_lost"]


def leader_lost(
    env: ManagerBasedRLEnv,
    command_name: str = "leader",
    max_dist: float = 4.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Leader perdu : distance horizontale robot - leader > max_dist. -> (num_envs,) bool"""
    leader = env.command_manager.get_term(command_name)
    robot: Articulation = env.scene[asset_cfg.name]
    return (leader.pos_w[:, :2] - robot.data.root_pos_w[:, :2]).norm(dim=1) > max_dist
