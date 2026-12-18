"""Récompenses du haut niveau : suivre le leader (vérité terrain, pas la perception)."""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

__all__ = ["follow_distance", "too_close", "trail_following", "face_leader"]


def _robot_leader_dist(env: ManagerBasedRLEnv, command_name: str, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Distance horizontale robot - leader. -> (num_envs,)"""
    leader = env.command_manager.get_term(command_name)
    robot: Articulation = env.scene[asset_cfg.name]
    return (leader.pos_w[:, :2] - robot.data.root_pos_w[:, :2]).norm(dim=1)


def follow_distance(
    env: ManagerBasedRLEnv,
    command_name: str = "leader",
    d_min: float = 1.0,
    d_max: float = 1.5,
    std: float = 0.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """1 quand la distance est dans [d_min, d_max], diminue en dehors (noyau gaussien). -> (num_envs,)"""
    d = _robot_leader_dist(env, command_name, asset_cfg)                     # (num_envs,)
    err = (d - d_max).clamp(min=0.0) + (d_min - d).clamp(min=0.0)            # 0 dans la bande
    return torch.exp(-((err / std) ** 2))


def too_close(
    env: ManagerBasedRLEnv,
    command_name: str = "leader",
    d_safe: float = 0.6,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """De combien de mètres le robot est sous la distance de sécurité (0 sinon). Poids négatif. -> (num_envs,)"""
    return (d_safe - _robot_leader_dist(env, command_name, asset_cfg)).clamp(min=0.0)


def trail_following(
    env: ManagerBasedRLEnv,
    command_name: str = "leader",
    std: float = 0.3,
    max_path_length: float = 2.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """1 quand le robot est sur le chemin du leader, diminue avec la distance à ce chemin. -> (num_envs,)

    Le chemin = ligne brisée : leader actuel -> miette 0 -> miette 1 -> ... (vraies miettes, sans bruit),
    limitée aux max_path_length derniers mètres : rester sur un vieux bout de trace ne rapporte rien.
    """
    leader = env.command_manager.get_term(command_name)
    robot: Articulation = env.scene[asset_cfg.name]
    r = robot.data.root_pos_w[:, :2].unsqueeze(1)                                      # (num_envs, 1, 2)
    pts = torch.cat([leader.pos_w[:, None, :2], leader.trail_w[..., :2]], dim=1)      # (num_envs, K+1, 2)
    valid = torch.cat([torch.ones_like(leader.trail_valid[:, :1]), leader.trail_valid], dim=1)  # (num_envs, K+1)
    a, b = pts[:, :-1], pts[:, 1:]                                                     # (num_envs, K, 2) segments
    seg_valid = valid[:, :-1] & valid[:, 1:]                                           # (num_envs, K)
    ab = b - a
    seg_len = ab.norm(dim=-1) * seg_valid.float()                                      # (num_envs, K)
    path_before = seg_len.cumsum(dim=1) - seg_len                                      # (num_envs, K) chemin entre le leader et le début du segment
    seg_valid = seg_valid & (path_before <= max_path_length)
    t = (((r - a) * ab).sum(-1) / (ab.pow(2).sum(-1) + 1e-6)).clamp(0.0, 1.0)          # (num_envs, K)
    dist = (r - (a + t.unsqueeze(-1) * ab)).norm(dim=-1)                               # (num_envs, K)
    dist = torch.where(seg_valid, dist, torch.full_like(dist, float("inf")))
    d = dist.min(dim=1).values                                                         # (num_envs,)
    # pas encore de segment (ne devrait pas arriver) : distance au leader
    d = torch.where(torch.isfinite(d), d, (pts[:, 0] - r[:, 0]).norm(dim=1))
    return torch.exp(-((d / std) ** 2))


def face_leader(
    env: ManagerBasedRLEnv,
    command_name: str = "leader",
    std: float = 0.5,
) -> torch.Tensor:
    """1 quand le robot est tourné vers le leader, diminue avec l'erreur d'angle. -> (num_envs,)"""
    rel_b = env.command_manager.get_command(command_name)                              # (num_envs, 3) leader dans le repère du robot
    err = torch.atan2(rel_b[:, 1], rel_b[:, 0])                                        # (num_envs,) angle du leader vu du robot
    return torch.exp(-((err / std) ** 2))
