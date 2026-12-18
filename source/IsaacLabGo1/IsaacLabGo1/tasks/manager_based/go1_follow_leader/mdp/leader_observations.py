"""Fonctions d'observation du haut niveau.

- politique : ce que le robot perçoit (lit le terme LeaderPerception) ;
- critique (privilégié) : la vérité sans bruit (lit le terme LeaderTrajectoryCommand) + niveau de terrain ;
- les deux : une carte de hauteur locale 4 m x 4 m (capteur ``height_map``) ;
- débris (étape 7b) : la politique a la carte MASQUÉE (cases cachées à 0 + le masque) et la carte du plafond,
  la critique a les deux cartes complètes.
"""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import RayCaster
from isaaclab.utils.math import wrap_to_pi
from isaaclab.utils.warp import raycast_mesh

from IsaacLabGo1.tasks.manager_based.go1_locomotion.mdp.height_utils import ground_height_from_rays

from .trail_utils import vec_world_to_yaw_frame, world_to_yaw_frame, yaw_from_quat

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

__all__ = [
    "leader_perceived_state",
    "leader_perceived_trail",
    "leader_true_state",
    "leader_true_trail",
    "local_height_map",
    "local_height_map_masked",
    "height_map_visibility",
    "local_ceiling_map",
    "terrain_level",
]


# --- politique : perception


def leader_perceived_state(env: ManagerBasedRLEnv, command_name: str = "leader_perception") -> torch.Tensor:
    """Dernier leader vu : keypoints (12), cos/sin cap relatif (2), vitesse xy (2), masque vu (1), temps depuis vu (1). -> (num_envs, 18)"""
    return env.command_manager.get_term(command_name).obs_state


def leader_perceived_trail(env: ManagerBasedRLEnv, command_name: str = "leader_perception") -> torch.Tensor:
    """Miettes perçues : K x 4 keypoints x (x, y, z) puis K masques. -> (num_envs, 13K)"""
    return env.command_manager.get_term(command_name).obs_trail


# --- critique : vérité terrain (même ordre que la perception, sans masque ni âge)


def leader_true_state(
    env: ManagerBasedRLEnv, command_name: str = "leader", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Vrai leader dans le repère de cap du robot : keypoints (12), cos/sin cap relatif (2), vitesse xy (2). -> (num_envs, 16)"""
    leader = env.command_manager.get_term(command_name)
    robot: Articulation = env.scene[asset_cfg.name]
    root_pos, root_quat = robot.data.root_pos_w, robot.data.root_quat_w
    kp_b = world_to_yaw_frame(leader.keypoints_w, root_pos, root_quat)             # (num_envs, 4, 3)
    dyaw = wrap_to_pi(leader.body_yaw - yaw_from_quat(root_quat))                     # (num_envs,)
    vel_b = vec_world_to_yaw_frame(leader.vel_w, root_quat)[:, :2]                 # (num_envs, 2)
    return torch.cat([kp_b.flatten(1), torch.cos(dyaw).unsqueeze(1), torch.sin(dyaw).unsqueeze(1), vel_b], dim=1)


def leader_true_trail(
    env: ManagerBasedRLEnv,
    command_name: str = "leader",
    num_crumbs: int = 16,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Vraies miettes de keypoints (les num_crumbs plus récentes) dans le repère du robot, puis leurs masques.
    -> (num_envs, 13*num_crumbs)"""
    leader = env.command_manager.get_term(command_name)
    robot: Articulation = env.scene[asset_cfg.name]
    n = env.num_envs
    kp_w = leader.trail_kp_w[:, :num_crumbs].reshape(n, -1, 3)                     # (num_envs, K*4, 3)
    valid = leader.trail_valid[:, :num_crumbs].float()                             # (num_envs, K)
    kp_b = world_to_yaw_frame(kp_w, robot.data.root_pos_w, robot.data.root_quat_w)  # (num_envs, K*4, 3)
    kp_b = kp_b.view(n, num_crumbs, -1, 3) * valid.view(n, -1, 1, 1)               # (num_envs, K, 4, 3)
    return torch.cat([kp_b.flatten(1), valid], dim=1)


def terrain_level(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Niveau de terrain normalisé dans [0, 1]. -> (num_envs, 1)"""
    terrain = env.scene.terrain
    return (terrain.terrain_levels.float() / max(terrain.max_terrain_level - 1, 1)).unsqueeze(1)


# --- les deux : terrain


def local_height_map(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_map"),
    ground_sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner"),
    miss_value: float = -1.0,
    clip: tuple[float, float] = (-1.0, 1.5),
) -> torch.Tensor:
    """Carte de hauteur locale : hauteur de chaque point par rapport au sol SOUS le robot. -> (num_envs, nb_rayons)

    > 0 : plus haut que le sol sous le robot (marche, tas, mur) ; < 0 : plus bas (trou, descente).
    On mesure par rapport au sol et pas au tronc, pour que la carte ne change pas quand le robot s'accroupit.
    Rayon qui ne touche rien (bord du monde) : ``miss_value`` (vu comme un trou).
    """
    sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
    ground: RayCaster = env.scene.sensors[ground_sensor_cfg.name]
    hits_z = sensor.data.ray_hits_w[..., 2]                                        # (num_envs, R)
    ground_z = ground_height_from_rays(ground.data.ray_hits_w)                     # (num_envs,) robuste aux rayons inf
    rel = hits_z - ground_z.unsqueeze(1)                                           # (num_envs, R)
    rel = torch.where(torch.isfinite(rel), rel, torch.full_like(rel, miss_value))
    return rel.clamp(*clip)


# --- débris (étape 7b) : ce que la caméra voit vraiment, et ce qu'il y a au-dessus


def height_map_visibility(env: ManagerBasedRLEnv, perception_name: str = "leader_perception") -> torch.Tensor:
    """Masque de la carte : 1 = case vue par la caméra, 0 = cachée derrière un obstacle. -> (num_envs, nb_rayons)

    Calculé une fois par pas par LeaderPerception (cfg.map_sensor_name doit être le capteur de la carte).
    """
    perc = env.command_manager.get_term(perception_name)
    if perc.map_visible is None:
        # premier appel avant tout reset (l'ObservationManager mesure les dimensions à sa création)
        perc._update_map_visibility()
    vis = perc.map_visible
    if vis is None:
        raise RuntimeError("LeaderPerceptionCfg.map_sensor_name n'est pas réglé : pas de masque de carte.")
    return vis


def local_height_map_masked(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_map"),
    ground_sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner"),
    perception_name: str = "leader_perception",
    unknown_value: float = 0.0,
) -> torch.Tensor:
    """Carte de hauteur où les cases cachées valent unknown_value (le masque est un terme à part). -> (num_envs, nb_rayons)"""
    h = local_height_map(env, sensor_cfg, ground_sensor_cfg)                       # (num_envs, R)
    vis = height_map_visibility(env, perception_name)                              # (num_envs, R)
    return torch.where(vis > 0.5, h, torch.full_like(h, unknown_value))


def local_ceiling_map(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_map"),
    leader_name: str = "leader",
    perception_name: str | None = None,
    max_clearance: float = 1.0,
) -> torch.Tensor:
    """Hauteur libre au-dessus du sol de chaque case (barres, tables). -> (num_envs, nb_rayons), dans [0, max_clearance]

    max_clearance = rien au-dessus (ou plus haut que max_clearance). < 0.4 m : le robot doit s'accroupir.
    Rayon vertical vers le HAUT depuis le sol de la case, contre les objets en hauteur
    (ils ne sont pas dans le mesh du RayCaster, voir debris_env_cfg). Avec perception_name : case cachée = max_clearance.
    """
    sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
    hits = sensor.data.ray_hits_w                                                  # (num_envs, R, 3), inf si raté
    mesh = getattr(env.command_manager.get_term(leader_name), "overhead_mesh", None)
    n, R = hits.shape[:2]
    out = torch.full((n, R), max_clearance, device=env.device)
    if mesh is None:
        return out
    ok = torch.isfinite(hits).all(dim=2)                                           # (num_envs, R)
    starts = torch.where(ok.unsqueeze(2), hits, torch.zeros_like(hits)).clone()
    starts[..., 2] = torch.where(ok, starts[..., 2] + 0.02, torch.full_like(starts[..., 2], -1e3))  # rayon raté : très bas
    up = torch.zeros_like(starts)
    up[..., 2] = 1.0
    dist = raycast_mesh(starts.contiguous(), up, mesh, max_dist=max_clearance + 0.5, return_distance=True)[1]  # (n, R)
    clear = torch.where(ok & torch.isfinite(dist), dist + 0.02, out).clamp(0.0, max_clearance)
    if perception_name is not None:
        vis = height_map_visibility(env, perception_name)
        clear = torch.where(vis > 0.5, clear, out)
    return clear
