"""Test de l'étape 7b : occlusion de l'humain, carte de hauteur masquée, carte du plafond.

Le robot suit l'humain avec un contrôleur très simple (fonce vers son bassin, sans éviter les murs) :
il reste donc souvent coincé derrière les murs pendant les détours, ce qui doit cacher l'humain.
Fin d'épisode "leader perdu" désactivée pour ce test (épisodes complets de 40 s).

Vérifie :
  - dimensions : politique 1106, critique 834 ;
  - zone dégagée (robot et humain avant la 1re barrière) : humain jamais caché, carte entièrement vue ;
  - ailleurs : l'humain est parfois caché, la carte est parfois masquée ;
  - plafond : la hauteur libre minimale vue sur une dalle avec barre = hauteur de la barre.

Avec la fenêtre (sans --headless) : boules cyan = humain vu, rouges = caché (dernière position connue).

Exemples :
  python scripts/test_occlusion.py --headless
  python scripts/test_occlusion.py --num_envs 4 --kit_args="--/app/vulkan=false"
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Test de l'occlusion (étape 7b).")
parser.add_argument("--num_envs", type=int, default=40)
parser.add_argument("--steps", type=int, default=390, help="pas haut niveau (0.1 s) ; un épisode = 400, on s'arrête juste avant")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Le reste après le lancement d'Isaac Sim."""

import gymnasium as gym
import math
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg

import IsaacLabGo1.tasks  # noqa: F401
from IsaacLabGo1.tasks.manager_based.go1_follow_leader.debris.scenarios import START_X, get_layout
from IsaacLabGo1.tasks.manager_based.go1_follow_leader.debris.terrain import DEBRIS_SEED
from IsaacLabGo1.tasks.manager_based.go1_follow_leader.mdp.trail_utils import rot_xy, yaw_from_quat

TASK = "Go1-Follow-Debris-Play-v0"


def term_slices(obs_manager, group: str) -> dict[str, slice]:
    out, i = {}, 0
    for name, dims in zip(obs_manager.active_terms[group], obs_manager.group_obs_term_dim[group]):
        out[name] = slice(i, i + dims[0])
        i += dims[0]
    return out


def main():
    env_cfg = parse_env_cfg(TASK, device=args_cli.device, num_envs=args_cli.num_envs)
    env_cfg.terminations.leader_lost = None
    env = gym.make(TASK, cfg=env_cfg)
    uenv = env.unwrapped
    dev = uenv.device
    n = uenv.num_envs
    obs, _ = env.reset()
    om = uenv.observation_manager
    pol_s, cri_s = term_slices(om, "policy"), term_slices(om, "critic")
    dim_pol, dim_cri = obs["policy"].shape[1], obs["critic"].shape[1]

    terrain = uenv.scene.terrain
    gen = env_cfg.scene.terrain.terrain_generator
    layout = get_layout(DEBRIS_SEED, gen.num_rows, gen.num_cols)
    robot = uenv.scene["robot"]
    leader = uenv.command_manager.get_term("leader")
    perc = uenv.command_manager.get_term("leader_perception")

    # par env : début de la 1re barrière (repère dalle) et plus petite barre au-dessus (inf si aucune)
    def tile_info():
        x0, bar = [], []
        for r, c in zip(terrain.terrain_levels.tolist(), terrain.terrain_types.tolist()):
            crs = layout[r][c].crossings
            x0.append(crs[0].x0)
            bars = [b.center[2] - 0.05 for cr in crs for b in cr.overhead]
            bar.append(min(bars) if bars else math.inf)
        return torch.tensor(x0, device=dev), torch.tensor(bar, device=dev)

    x0, bar_h = tile_info()
    tile_x0 = terrain.env_origins[:, 0] - START_X - 9.0                 # (n,) x monde du bord arrière de chaque dalle

    stats = {k: 0.0 for k in ("steps", "seen", "fov", "los", "open_steps", "open_los", "open_map", "map_vis")}
    min_ceiling = torch.full((n,), 1.0, device=dev)
    for _ in range(args_cli.steps):
        # contrôleur simple : vers l'humain, s'arrête à 1.2 m
        yaw = yaw_from_quat(robot.data.root_quat_w)
        rel = rot_xy(leader.pos_w[:, :2] - robot.data.root_pos_w[:, :2], -yaw)            # (n, 2)
        dist = rel.norm(dim=1)
        vx = (0.8 * (dist - 1.2)).clamp(-0.3, 1.0)
        wz = (1.5 * torch.atan2(rel[:, 1], rel[:, 0])).clamp(-1.0, 1.0)
        action = torch.stack([vx, torch.zeros_like(vx), wz, torch.zeros_like(vx)], dim=1)
        with torch.inference_mode():
            obs, _, term, trunc, _ = env.step(action)
        done = term | trunc
        if done.any():
            x0, bar_h = tile_info()
        # zone dégagée : robot ET humain à plus de 0.5 m avant la 1re barrière (repère dalle centré)
        rx = robot.data.root_pos_w[:, 0] - tile_x0 - 9.0
        hx = leader.pos_w[:, 0] - tile_x0 - 9.0
        open_zone = (rx < x0 - 2.5) & (hx < x0 - 0.5) & ~done
        vis_map = obs["policy"][:, pol_s["height_map_mask"]]               # (n, 289)
        stats["steps"] += n
        stats["seen"] += float(obs["policy"][:, pol_s["leader_state"]][:, 16].sum())
        stats["fov"] += float(perc.in_fov.float().sum())
        stats["los"] += float(perc.in_los.float().sum())
        stats["map_vis"] += float(vis_map.mean(dim=1).sum())
        stats["open_steps"] += float(open_zone.sum())
        stats["open_los"] += float(perc.in_los[open_zone].float().sum())
        stats["open_map"] += float(vis_map[open_zone].mean(dim=1).sum()) if open_zone.any() else 0.0
        ceil = obs["critic"][:, cri_s["ceiling_map"]].min(dim=1).values
        min_ceiling = torch.where(done, torch.ones_like(min_ceiling), torch.minimum(min_ceiling, ceil))

    S = stats["steps"]
    o = max(stats["open_steps"], 1.0)
    res = [
        ("dimension politique = 1106", dim_pol == 1106, f"{dim_pol}"),
        ("dimension critique = 834", dim_cri == 834, f"{dim_cri}"),
        ("zone dégagée : humain jamais caché (> 99 %)", stats["open_los"] / o > 0.99, f"{100 * stats['open_los'] / o:.1f} % sur {int(o)} pas"),
        ("zone dégagée : carte vue (> 98 %)", stats["open_map"] / o > 0.98, f"{100 * stats['open_map'] / o:.1f} %"),
        ("ailleurs : humain parfois caché (< 97 %)", stats["los"] / S < 0.97, f"pas caché {100 * stats['los'] / S:.1f} % du temps"),
        ("carte parfois masquée (< 99 %)", stats["map_vis"] / S < 0.99, f"cases vues {100 * stats['map_vis'] / S:.1f} %"),
    ]
    # plafond : envs dont la carte a vu une barre
    has_bar = torch.isfinite(bar_h)
    saw = has_bar & (min_ceiling < 0.99)
    if saw.any():
        err = (min_ceiling[saw] - bar_h[saw]).abs().max().item()
        res.append(("plafond : hauteur libre min = hauteur de barre (± 5 cm)", err < 0.05, f"{int(saw.sum())} env(s), écart max {err:.3f} m"))
    else:
        res.append(("plafond : une barre vue", False, "aucun robot n'est passé près d'une barre ; relance avec plus de pas"))
    false_ceiling = (~has_bar) & (min_ceiling < 0.99)
    res.append(("plafond : rien vu sans barre", not bool(false_ceiling.any()), f"{int(false_ceiling.sum())} env(s) en défaut"))

    print("\n===== TEST OCCLUSION (étape 7b) =====")
    print(f"humain vu {100 * stats['seen'] / S:.1f} % du temps | dans le champ {100 * stats['fov'] / S:.1f} % | pas caché {100 * stats['los'] / S:.1f} %")
    for name, ok, info in res:
        print(f"[{'OK' if ok else 'ÉCHEC'}] {name} : {info}")
    print("=====================================\n")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
