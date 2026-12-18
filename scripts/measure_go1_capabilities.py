"""Étape 6 : mesure du profil de capacités du Go1 avec la politique bas niveau figée.

Chaque dalle du terrain de test contient un obstacle d'une taille donnée (marche, pente, barre, couloir),
avec TRIALS_PER_TILE robots dessus. Chaque robot reçoit une commande fixe (avancer tout droit,
un petit contrôleur garde le cap et le centre de la dalle) et doit atteindre la ligne d'arrivée
sans tomber en duration_s secondes. On calcule le taux de réussite par taille, puis la limite :
la plus grande (ou plus petite) taille réussie à au moins --threshold, sans trou en dessous.

Sorties :
  - un tableau dans le terminal ;
  - logs/capabilities/capabilities_<date>.csv ;
  - go1_follow_leader/go1_capabilities.py réécrit avec les limites mesurées.

Exemples :
  python scripts/measure_go1_capabilities.py --headless
  python scripts/measure_go1_capabilities.py --trials 32 --headless
  python scripts/measure_go1_capabilities.py --watch step_up --kit_args="--/app/vulkan=false"
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Mesure des capacités du Go1.")
parser.add_argument("--duration_s", type=float, default=16.0, help="temps max pour passer l'obstacle (s)")
parser.add_argument("--trials", type=int, default=8, help="robots par taille d'obstacle (plus = estimation plus stable)")
parser.add_argument("--threshold", type=float, default=0.8, help="taux de réussite minimal pour valider une taille")
parser.add_argument("--watch", type=str, default=None,
                    help="caméra sur la 1re dalle de ce test (step_up, slope_deg, crawl_clearance, gap_width)")
parser.add_argument("--no_write", action="store_true", help="ne pas réécrire go1_capabilities.py")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Le reste après le lancement d'Isaac Sim."""

import csv
import datetime
import os
from pathlib import Path

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg

import IsaacLabGo1.tasks  # noqa: F401
from IsaacLabGo1.tasks.manager_based import go1_follow_leader
from IsaacLabGo1.tasks.manager_based.go1_follow_leader.capability.terrains import (
    GOAL_X, HARDER_WHEN_SMALLER, START_X, TESTS, TILES,
)
from IsaacLabGo1.tasks.manager_based.go1_follow_leader.mdp.trail_utils import yaw_from_quat

TASK = "Go1-Capability-Test-v0"
TRIALS_PER_TILE = args_cli.trials   # remplace la valeur par défaut de capability_env_cfg.py

# commande par test : (vx en m/s, h en m). Hauteur haute pour monter, basse pour passer sous la barre.
COMMANDS = {
    "step_up": (0.5, 0.30),
    "slope_deg": (0.5, 0.28),
    "crawl_clearance": (0.4, 0.18),
    "gap_width": (0.4, 0.28),
}
UNITS = {"step_up": "m", "slope_deg": "deg", "crawl_clearance": "m", "gap_width": "m"}


def limit_from_rates(test: str, rows: list[tuple[float, float]], thr: float) -> float | None:
    """Limite = taille la plus dure réussie à >= thr, en partant de la plus facile, sans trou."""
    rows = sorted(rows, reverse=test in HARDER_WHEN_SMALLER)  # du plus facile au plus dur
    best = None
    for v, rate in rows:
        if rate < thr:
            break
        best = v
    return best


def main():
    env_cfg = parse_env_cfg(TASK, device=args_cli.device, num_envs=len(TILES) * TRIALS_PER_TILE)
    if args_cli.watch is not None:
        col = next(i for i, (t, _) in enumerate(TILES) if t == args_cli.watch)
        env_cfg.viewer.origin_type = "env"
        env_cfg.viewer.env_index = col * TRIALS_PER_TILE
        env_cfg.viewer.eye = (-2.0, 5.0, 3.0)
        env_cfg.viewer.lookat = (2.5, 0.0, 0.0)
    env = gym.make(TASK, cfg=env_cfg)
    uenv = env.unwrapped
    n, dev = uenv.num_envs, uenv.device
    robot = uenv.scene["robot"]
    act_cfg = uenv.action_manager.get_term("pre_trained_policy_action").cfg

    # dalle de chaque env (colonne du terrain = indice dans TILES)
    tile = uenv.scene.terrain.terrain_types.clone()                                   # (num_envs,)
    counts = torch.bincount(tile, minlength=len(TILES))
    assert len(TILES) * TRIALS_PER_TILE == n and bool((counts == TRIALS_PER_TILE).all()), "répartition des envs inattendue"
    test_names = list(TESTS)
    tile_test = torch.tensor([test_names.index(t) for t, _ in TILES], device=dev)[tile]  # (num_envs,)
    vx = torch.tensor([COMMANDS[t][0] for t in test_names], device=dev)[tile_test]     # (num_envs,)
    h = torch.tensor([COMMANDS[t][1] for t in test_names], device=dev)[tile_test]      # (num_envs,)

    # commande physique -> action [-1, 1] (inverse du mapping de PreTrainedPolicyHeightAction)
    r = act_cfg.ranges
    low = torch.tensor([r.lin_vel_x[0], r.lin_vel_y[0], r.ang_vel_z[0], r.height[0]], device=dev)   # (4,)
    high = torch.tensor([r.lin_vel_x[1], r.lin_vel_y[1], r.ang_vel_z[1], r.height[1]], device=dev)  # (4,)

    with torch.inference_mode():
        env.reset()
    origin = uenv.scene.env_origins.clone()                                           # (num_envs, 3) point de départ
    goal = GOAL_X - START_X                                                           # m à parcourir
    success = torch.zeros(n, dtype=torch.bool, device=dev)
    fell = torch.zeros(n, dtype=torch.bool, device=dev)
    crouch_z = torch.zeros(n, device=dev)                                             # hauteur du tronc avant l'obstacle
    steps = int(args_cli.duration_s / uenv.step_dt)

    for k in range(steps):
        with torch.inference_mode():
            rel = robot.data.root_pos_w - origin                                      # (num_envs, 3)
            yaw = yaw_from_quat(robot.data.root_quat_w)                               # (num_envs,)
            vy = (-1.0 * rel[:, 1]).clamp(-0.3, 0.3)                                  # rester au centre de la dalle
            wz = (-1.5 * yaw).clamp(-0.5, 0.5)                                        # garder le cap +x
            cmd = torch.stack([vx, vy, wz, h], dim=1)                                 # (num_envs, 4)
            action = 2.0 * (cmd - low) / (high - low) - 1.0
            _, _, terminated, _, _ = env.step(action)

            decided = success | fell
            fell |= terminated & ~decided                                             # chute avant l'arrivée
            rel = robot.data.root_pos_w - origin
            success |= (rel[:, 0] >= goal) & ~terminated & ~decided
            if k == int(3.0 / uenv.step_dt):                                          # à 3 s : encore sur le sol plat
                crouch_z = robot.data.root_pos_w[:, 2] - origin[:, 2]

    # --- résultats par dalle
    rows_by_test: dict[str, list[tuple[float, float]]] = {t: [] for t in TESTS}
    csv_rows = []
    print("\n=================== CAPACITÉS DU GO1 ===================")
    for t in TESTS:
        print(f"\n--- {t}  (vx = {COMMANDS[t][0]} m/s, h = {COMMANDS[t][1]} m) ---")
        print(f"{'taille':>8} | réussite | chute | trop lent")
        for col, (tt, v) in enumerate(TILES):
            if tt != t:
                continue
            m = tile == col
            s, f = success[m].float().mean().item(), fell[m].float().mean().item()
            slow = 1.0 - s - f
            rows_by_test[t].append((v, s))
            csv_rows.append({"test": t, "value": v, "success": s, "fall": f, "too_slow": slow})
            print(f"{v:8.3f} | {100 * s:7.0f}% | {100 * f:4.0f}% | {100 * slow:6.0f}%")
    limits = {t: limit_from_rates(t, rows_by_test[t], args_cli.threshold) for t in TESTS}

    print(f"\n--- limites (réussite >= {100 * args_cli.threshold:.0f} %) ---")
    for t, v in limits.items():
        print(f"{t:>16} : {v if v is not None else 'aucune taille réussie'} {UNITS[t] if v is not None else ''}")
    for t in ("crawl_clearance", "step_up"):
        hz = crouch_z[tile_test == test_names.index(t)].mean().item()
        print(f"hauteur du tronc sur le plat (h = {COMMANDS[t][1]} m) : {hz:.3f} m")
    print("========================================================")

    # --- CSV
    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    os.makedirs(os.path.join("logs", "capabilities"), exist_ok=True)
    csv_path = os.path.join("logs", "capabilities", f"capabilities_{stamp}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fcsv:
        w = csv.DictWriter(fcsv, fieldnames=["test", "value", "success", "fall", "too_slow"])
        w.writeheader()
        w.writerows(csv_rows)
    print(f"[INFO] tableau complet : {csv_path}")

    # --- go1_capabilities.py
    if not args_cli.no_write:
        out = Path(go1_follow_leader.__file__).parent / "go1_capabilities.py"
        out.write_text(_render_capabilities(limits, stamp), encoding="utf-8")
        print(f"[INFO] limites écrites dans : {out}")

    env.close()


def _render_capabilities(limits: dict, stamp: str) -> str:
    """Texte du fichier go1_capabilities.py."""
    def fmt(v):
        return "None" if v is None else f"{v:.3f}"

    return f'''"""Profil de capacités du Go1 (avec MA politique bas niveau rough 2026-10-26_17-21-54), mesuré en simulation.

Fichier GÉNÉRÉ par scripts/measure_go1_capabilities.py le {stamp}
({TRIALS_PER_TILE} essais par taille, réussite >= {100 * args_cli.threshold:.0f} %, {args_cli.duration_s:.0f} s max).
Ne pas modifier à la main : relancer le script. Détail des taux : logs/capabilities/capabilities_{stamp}.csv

Tout le stage 2 en dérive : un obstacle est "suivable" s'il est sous la limite avec une marge,
"non suivable" s'il la dépasse clairement. Entre les deux : zone grise, pas utilisée pour l'entraînement.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Go1Capabilities:
    max_step_up: float | None            # m, plus haute marche montée (commande h = {COMMANDS["step_up"][1]})
    max_slope_deg: float | None          # degrés, pente la plus raide montée
    min_crawl_clearance: float | None    # m, plus petite hauteur libre sous une barre (accroupi, h = {COMMANDS["crawl_clearance"][1]})
    min_gap_width: float | None          # m, couloir le plus étroit traversé sans que le tronc touche
    safety_margin: float = 0.2           # suivable : 20 % plus facile que la limite ; non suivable : 20 % plus dur


GO1_CAPABILITIES = Go1Capabilities(
    max_step_up={fmt(limits["step_up"])},
    max_slope_deg={fmt(limits["slope_deg"])},
    min_crawl_clearance={fmt(limits["crawl_clearance"])},
    min_gap_width={fmt(limits["gap_width"])},
)
'''


if __name__ == "__main__":
    main()
    simulation_app.close()
