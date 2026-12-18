"""Voir un type d'obstacle de débris : place un robot (immobile) sur une dalle qui le contient,
avec la caméra braquée sur l'obstacle. Le leader fait son parcours ; l'épisode recommence à la fin.

Types : step, rubble, ramp, bar, gap_wide (suivables) ; ledge, fence, gap_narrow, pile (non suivables) ;
detour_bar (détour sous une barre, il faut s'accroupir).

Exemples :
  python scripts/view_debris.py --kind bar --kit_args="--/app/vulkan=false"
  python scripts/view_debris.py --kind ledge --index 2 --kit_args="--/app/vulkan=false"
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Voir un obstacle de débris.")
parser.add_argument("--kind", type=str, default="bar")
parser.add_argument("--index", type=int, default=0, help="prendre la n-ième dalle qui contient ce type")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Le reste après le lancement d'Isaac Sim."""

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg

import IsaacLabGo1.tasks  # noqa: F401
from IsaacLabGo1.tasks.manager_based.go1_follow_leader.debris.scenarios import START_X, get_layout
from IsaacLabGo1.tasks.manager_based.go1_follow_leader.debris.terrain import DEBRIS_SEED

TASK = "Go1-Follow-Debris-Play-v0"


def find_tile(kind: str, index: int, rows: int, cols: int):
    """(rangée, colonne, franchissement) de la index-ième dalle qui contient ce type."""
    found = []
    for r, row in enumerate(get_layout(DEBRIS_SEED, rows, cols)):
        for c, scen in enumerate(row):
            for cr in scen.crossings:
                if (kind == "detour_bar" and cr.detour_bar is not None) or cr.kind == kind:
                    found.append((r, c, cr))
    if not found:
        raise SystemExit(f"Aucune dalle avec '{kind}' dans la grille Play ({rows} x {cols}).")
    return found[index % len(found)], len(found)


def _diagnostic(uenv, r: int, c: int, rows: int, cols: int):
    """Affiche où sont le robot, le leader et les barres de cette dalle (pour comprendre un décalage)."""
    import isaacsim.core.utils.prims as prim_utils
    from pxr import UsdGeom

    from IsaacLabGo1.tasks.manager_based.go1_follow_leader.debris.scenarios import tile_center_world
    from IsaacLabGo1.tasks.manager_based.go1_follow_leader.debris.terrain import overhead_boxes_world

    tx, ty = tile_center_world(r, c, rows, cols)
    leader = uenv.command_manager.get_term("leader")
    print("\n===== DIAGNOSTIC =====")
    print(f"centre de la dalle (calculé)     : ({tx:.2f}, {ty:.2f})")
    print(f"origine env 0 (point de départ)  : {uenv.scene.env_origins[0].tolist()}")
    print(f"origine dalle (terrain)          : {uenv.scene.terrain.terrain_origins[r, c].tolist()}")
    print(f"robot                            : {uenv.scene['robot'].data.root_pos_w[0].tolist()}")
    print(f"leader                           : {leader.pos_w[0].tolist()}")
    print(f"premier waypoint du leader       : {leader.route[0, 0, :2].tolist()}")
    boxes = [b for b in overhead_boxes_world(rows, cols) if abs(b[0][0] - tx) < 9 and abs(b[0][1] - ty) < 4]
    print(f"barres de cette dalle (calculées): {[(tuple(round(v, 2) for v in ctr), tuple(round(v, 2) for v in sz)) for ctr, sz in boxes]}")
    root = prim_utils.get_prim_at_path("/World/overhead")
    children = root.GetChildren() if root.IsValid() else []
    print(f"prims sous /World/overhead       : {len(children)} (attendu {len(overhead_boxes_world(rows, cols))})")
    for ch in children[:3]:
        tf = UsdGeom.Xformable(ch).ComputeLocalToWorldTransform(0)
        print(f"   {ch.GetPath()} -> position monde {tuple(round(v, 2) for v in tf.ExtractTranslation())}")
    print("======================\n")


def main():
    env_cfg = parse_env_cfg(TASK, device=args_cli.device, num_envs=1)
    gen = env_cfg.scene.terrain.terrain_generator
    (r, c, cr), n_found = find_tile(args_cli.kind, args_cli.index, gen.num_rows, gen.num_cols)
    y = cr.yd if args_cli.kind == "detour_bar" else cr.yo
    print(f"[INFO] '{args_cli.kind}' : {n_found} dalle(s). Dalle rangée {r}, colonne {c} : "
          f"{cr.kind} ({'suivable' if cr.followable else 'non suivable'}), taille {cr.value:.3f}, "
          f"détour à {abs(cr.yd - cr.yo):.1f} m sur le côté" + (f", barre de détour à {cr.detour_bar:.2f} m" if cr.detour_bar else ""))
    # caméra : repère = point de départ du robot ; l'obstacle commence à x0 - START_X devant lui
    x_obs = cr.x0 - START_X
    env_cfg.viewer.origin_type = "env"
    env_cfg.viewer.env_index = 0
    env_cfg.viewer.eye = (x_obs - 3.0, y + 4.0, 3.0)
    env_cfg.viewer.lookat = (x_obs + cr.depth / 2, y, 0.3)

    env = gym.make(TASK, cfg=env_cfg)
    uenv = env.unwrapped
    # placer l'env 0 sur cette dalle avant le premier reset
    terrain = uenv.scene.terrain
    terrain.terrain_levels[0] = r
    terrain.terrain_types[0] = c
    terrain.env_origins[0] = terrain.terrain_origins[r, c]
    if getattr(uenv, "viewport_camera_controller", None) is not None:
        uenv.viewport_camera_controller.update_view_to_env()   # la caméra suit le nouveau point de départ
    action = torch.zeros(1, 4, device=uenv.device)   # robot immobile
    with torch.inference_mode():
        env.reset()
    _diagnostic(uenv, r, c, gen.num_rows, gen.num_cols)
    while simulation_app.is_running():
        with torch.inference_mode():
            env.step(action)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
