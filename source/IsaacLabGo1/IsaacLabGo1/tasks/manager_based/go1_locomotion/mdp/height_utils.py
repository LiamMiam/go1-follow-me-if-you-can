"""Fonctions utilitaires partagées pour la hauteur du robot au-dessus du sol."""

from __future__ import annotations

import torch


def ground_height_from_rays(ray_hits_w: torch.Tensor) -> torch.Tensor:
    """Hauteur moyenne du sol sous le robot, à partir des impacts du height_scanner.

    Un rayon qui ne touche aucun sol renvoie ``inf`` : il est ignoré dans la moyenne.
    Si aucun rayon d'un robot n'est valide, on renvoie 0 (sol supposé à z = 0).

    Args:
        ray_hits_w: points d'impact des rayons dans le repère monde, forme (num_envs, num_rayons, 3).

    Returns:
        La hauteur du sol, forme (num_envs,).
    """
    hits_z = ray_hits_w[..., 2]                                         # (num_envs, num_rayons)
    valid = torch.isfinite(hits_z)                                      # (num_envs, num_rayons), True = rayon valide
    hits_z = torch.where(valid, hits_z, torch.zeros_like(hits_z))       # rayons invalides -> 0 (ne comptent pas dans la somme)
    num_valid = valid.sum(dim=1)                                        # (num_envs,)
    mean_z = hits_z.sum(dim=1) / num_valid.clamp(min=1)                 # clamp : pas de division par zéro
    return torch.where(num_valid > 0, mean_z, torch.zeros_like(mean_z))  # (num_envs,)
