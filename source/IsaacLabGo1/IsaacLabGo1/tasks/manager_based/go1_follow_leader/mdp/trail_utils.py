"""Petits outils partagés : buffer de miettes et changements de repère.

Trois repères sont utilisés :
  - monde : la vérité de la simulation ;
  - odométrie : ce que le robot croit être le monde. Il coïncide avec le monde au reset,
    puis s'en écarte peu à peu (dérive). Le robot y stocke ses miettes ;
  - robot (repère de cap) : centré sur le tronc, tourné du cap seulement (aligné sur la gravité).
"""

from __future__ import annotations

import torch

from isaaclab.utils.math import quat_rotate_inverse, yaw_quat


def push_front(buf: torch.Tensor, ids: torch.Tensor, value: torch.Tensor) -> None:
    """Insère ``value`` en tête du buffer (indice 0 = plus récent) pour les envs ``ids``, la plus vieille sort.

    Args:
        buf: buffer, forme (num_envs, K, ...).
        ids: envs à modifier, forme (k,).
        value: nouvelles valeurs, forme (k, ...).
    """
    if len(ids) == 0:
        return
    buf[ids] = torch.cat([value.unsqueeze(1), buf[ids, :-1]], dim=1)


def yaw_from_quat(q: torch.Tensor) -> torch.Tensor:
    """Cap (yaw) d'un quaternion (w, x, y, z). (num_envs, 4) -> (num_envs,)"""
    return torch.atan2(2.0 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1.0 - 2.0 * (q[:, 2] ** 2 + q[:, 3] ** 2))


def rot_xy(xy: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """Tourne des vecteurs 2D de +yaw. xy : (..., 2), yaw : diffusable vers (...). -> (..., 2)"""
    c, s = torch.cos(yaw), torch.sin(yaw)
    return torch.stack([c * xy[..., 0] - s * xy[..., 1], s * xy[..., 0] + c * xy[..., 1]], dim=-1)


def world_to_yaw_frame(points_w: torch.Tensor, root_pos_w: torch.Tensor, root_quat_w: torch.Tensor) -> torch.Tensor:
    """Exprime des points monde dans le repère du robot aligné sur la gravité (rotation de cap seulement).

    Args:
        points_w: (num_envs, 3) ou (num_envs, M, 3).
        root_pos_w: (num_envs, 3).
        root_quat_w: (num_envs, 4).

    Returns:
        Même forme que ``points_w``.
    """
    q = yaw_quat(root_quat_w)                                                   # (num_envs, 4)
    if points_w.dim() == 2:
        return quat_rotate_inverse(q, points_w - root_pos_w)
    n, m, _ = points_w.shape
    rel = (points_w - root_pos_w.unsqueeze(1)).reshape(n * m, 3)               # (num_envs*M, 3)
    q = q.unsqueeze(1).expand(n, m, 4).reshape(n * m, 4)                       # (num_envs*M, 4)
    return quat_rotate_inverse(q, rel).view(n, m, 3)


def vec_world_to_yaw_frame(vec_w: torch.Tensor, root_quat_w: torch.Tensor) -> torch.Tensor:
    """Tourne un vecteur (vitesse...) du monde vers le repère de cap du robot. (num_envs, 3) -> (num_envs, 3)"""
    return quat_rotate_inverse(yaw_quat(root_quat_w), vec_w)


# --- odométrie (pose estimée du robot : est_pos, est_yaw)


def world_to_odom(
    points_w: torch.Tensor, robot_pos: torch.Tensor, robot_yaw: torch.Tensor, est_pos: torch.Tensor, est_yaw: torch.Tensor
) -> torch.Tensor:
    """Point vu par le robot (mesuré par rapport à lui) puis rangé dans son repère odométrie.

    monde -> robot (vraie pose) -> odométrie (pose estimée). La hauteur z n'a pas de dérive.

    Args:
        points_w: (num_envs, ..., 3).
        robot_pos: vraie position, (num_envs, 3). robot_yaw: vrai cap, (num_envs,).
        est_pos: position estimée, (num_envs, 3). est_yaw: cap estimé, (num_envs,).

    Returns:
        Même forme que ``points_w``.
    """
    n, shape = points_w.shape[0], points_w.shape
    p = points_w.reshape(n, -1, 3)                                              # (num_envs, M, 3)
    rel = p[..., :2] - robot_pos[:, None, :2]                                   # (num_envs, M, 2)
    xy = rot_xy(rel, (est_yaw - robot_yaw)[:, None]) + est_pos[:, None, :2]     # (num_envs, M, 2)
    return torch.cat([xy, p[..., 2:]], dim=-1).view(shape)


def odom_to_yaw_frame(points_o: torch.Tensor, est_pos: torch.Tensor, est_yaw: torch.Tensor, robot_z: torch.Tensor) -> torch.Tensor:
    """Point du repère odométrie -> repère de cap du robot, avec la pose ESTIMÉE (ce que le robot peut calculer).

    Args:
        points_o: (num_envs, ..., 3). est_pos: (num_envs, 3). est_yaw: (num_envs,).
        robot_z: hauteur du tronc, (num_envs,) (pas de dérive en z).

    Returns:
        Même forme que ``points_o``.
    """
    n, shape = points_o.shape[0], points_o.shape
    p = points_o.reshape(n, -1, 3)                                              # (num_envs, M, 3)
    xy = rot_xy(p[..., :2] - est_pos[:, None, :2], -est_yaw[:, None])           # (num_envs, M, 2)
    z = p[..., 2:] - robot_z[:, None, None]                                     # (num_envs, M, 1)
    return torch.cat([xy, z], dim=-1).view(shape)


def odom_to_world(
    points_o: torch.Tensor, robot_pos: torch.Tensor, robot_yaw: torch.Tensor, est_pos: torch.Tensor, est_yaw: torch.Tensor
) -> torch.Tensor:
    """Où se trouve VRAIMENT un point que le robot a rangé dans son odométrie (affichage, tests). Inverse de world_to_odom."""
    n, shape = points_o.shape[0], points_o.shape
    p = points_o.reshape(n, -1, 3)                                              # (num_envs, M, 3)
    xy = rot_xy(p[..., :2] - est_pos[:, None, :2], (robot_yaw - est_yaw)[:, None]) + robot_pos[:, None, :2]
    return torch.cat([xy, p[..., 2:]], dim=-1).view(shape)
