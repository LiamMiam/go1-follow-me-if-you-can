"""Évaluer le professeur, ou l'élève avec --student : où échoue-t-il ?

Joue UN épisode par robot sur la grille complète des débris (10 difficultés x 20 scénarios), sans bruit ni curriculum,
et range les résultats :
  - par rangée de difficulté : épisodes réussis (pas de fin anticipée), parcours fait, retard moyen ;
  - par type d'obstacle : passages réussis / tentatives, et causes des échecs AU NIVEAU de cet obstacle.
C'est la base du tableau d'évaluation de l'étape 9.

Exemples :
  python scripts/eval_teacher.py --headless                                   (dernier run, dernier modèle)
  python scripts/eval_teacher.py --run 2026-11-14_14-47-39 --checkpoint model_1000.pt --num_envs 800 --headless
  python scripts/eval_teacher.py --student --headless                         (dernier élève, étape 8b)
  python scripts/eval_teacher.py --baseline replay --headless                 (baseline : rejouer le chemin humain)
  python scripts/eval_teacher.py --baseline planner --headless                (baseline : planificateur à seuils fixes)

Point 2 (--risk) : scénarios avec zone grise, et tableau des DÉCISIONS sur les obstacles gris, par probabilité
mesurée de réussite p : tenté et réussi / tenté puis détour / détour direct / échec.
  python scripts/eval_teacher.py --risk --headless                            (professeur du point 2)
  python scripts/eval_teacher.py --risk --student --headless                  (élève du point 2)
  python scripts/eval_teacher.py --risk --student --experiment go1_follow_debris_student --run 2026-11-19_15-57-34 --checkpoint model_450.pt --headless
                                                                               (ancien élève, sans décision apprise)
  python scripts/eval_teacher.py --risk --baseline planner --headless          (seuils fixes)
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Évaluer le professeur par type d'obstacle.")
parser.add_argument("--task", type=str, default=None, help="défaut : Teacher-Play, ou Student-Play avec --student")
parser.add_argument("--student", action="store_true", help="évaluer l'élève LSTM (scripts/distill_student.py)")
parser.add_argument("--baseline", type=str, default=None, choices=["replay", "planner"],
                    help="évaluer une baseline scriptée (étape 9), avec la perception de l'élève")
parser.add_argument("--risk", action="store_true", help="point 2 : scénarios avec zone grise")
parser.add_argument("--experiment", type=str, default=None, help="dossier logs/rsl_rl/<experiment> (défaut : celui de la tâche)")
parser.add_argument("--num_envs", type=int, default=400, help="robots (2 par dalle pour 400)")
parser.add_argument("--run", type=str, default=".*", help="dossier du run (défaut : le plus récent)")
parser.add_argument("--checkpoint", type=str, default="model_.*.pt", help="modèle (défaut : le plus récent)")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if args_cli.task is None:
    who_ = "Student" if (args_cli.student or args_cli.baseline) else "Teacher"
    args_cli.task = f"Go1-Follow-Debris-{'Risk-' if args_cli.risk else ''}{who_}-Play-v0"
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Le reste après le lancement d'Isaac Sim."""

import collections
import gymnasium as gym
import os
import torch

from rsl_rl.runners import OnPolicyRunner

import isaaclab_tasks  # noqa: F401
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path, load_cfg_from_registry, parse_env_cfg

import IsaacLabGo1.tasks  # noqa: F401
from IsaacLabGo1.tasks.manager_based.go1_follow_leader.agents.student_policy import StudentPolicy
from IsaacLabGo1.tasks.manager_based.go1_follow_leader.baselines import make_baseline
from IsaacLabGo1.tasks.manager_based.go1_follow_leader.debris.debris_env_cfg import DEBRIS_COLS, DEBRIS_ROWS
from IsaacLabGo1.tasks.manager_based.go1_follow_leader.debris.scenarios import START_X, get_layout
from IsaacLabGo1.tasks.manager_based.go1_follow_leader.debris.terrain import DEBRIS_SEED


def label(cr) -> str:
    """Nom de l'obstacle pour le tableau (le détour sous barre est compté à part)."""
    base = cr.kind + (" (zone grise)" if cr.gray else ("" if cr.followable else " (détour)"))
    return base + (" + barre" if cr.detour_bar is not None else "")


def main():
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env_cfg._setup_debris(DEBRIS_ROWS, DEBRIS_COLS)          # grille complète de l'entraînement
    env_cfg.scene.terrain.max_init_terrain_level = None      # robots sur toutes les rangées
    env_cfg.curriculum.terrain_levels = None
    if args_cli.baseline is None:
        entry = "student_cfg_entry_point" if args_cli.student else "rsl_rl_cfg_entry_point"
        agent_cfg = load_cfg_from_registry(args_cli.task, entry)
        if args_cli.experiment is not None:
            agent_cfg.experiment_name = args_cli.experiment
        log_root = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
        path = get_checkpoint_path(log_root, args_cli.run, args_cli.checkpoint)
        print(f"[INFO] modèle : {path}")

    baseline = None
    if args_cli.baseline is not None:
        env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg))
        baseline = make_baseline(args_cli.baseline, env.unwrapped)
        print(f"[INFO] baseline : {args_cli.baseline}")
        policy = baseline
        reset_memory = baseline.reset                         # (n,) dones -> carte / état effacés
    elif args_cli.student:
        env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg))
        student = StudentPolicy.from_checkpoint(path, env.unwrapped.device)
        student.reset_all(env.unwrapped.num_envs, env.unwrapped.device)
        policy = student.act_inference
        reset_memory = student.reset                          # (n,) dones -> mémoire effacée
    else:
        env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        runner.load(path)
        policy = runner.get_inference_policy(device=env.unwrapped.device)
        reset_memory = None

    uenv = env.unwrapped
    n, dev = uenv.num_envs, uenv.device
    robot = uenv.scene["robot"]
    nav = uenv.command_manager.get_term("nav")
    tm = uenv.termination_manager
    terrain = uenv.scene.terrain
    layout = get_layout(DEBRIS_SEED, DEBRIS_ROWS, DEBRIS_COLS, env_cfg.gray_prob)
    causes = [t for t in tm.active_terms if t != "time_out"]

    with torch.inference_mode():
        obs, _ = env.reset()
        if baseline is not None:
            baseline.reset(torch.ones(n, dtype=torch.bool, device=dev))   # départ de chaque env = origine de sa carte
    rows = terrain.terrain_levels.clone()
    cols = terrain.terrain_types.clone()
    tile_cx = terrain.env_origins[:, 0] - START_X           # (n,) x monde du centre de chaque dalle
    tile_cy = terrain.env_origins[:, 1]                     # (n,) y monde du centre de chaque dalle
    # par franchissement : x0, fin de bande, centre et demi-largeur du passage de l'obstacle -> (n, K, 4)
    cr_tab = torch.tensor(
        [[[c.x0, c.x0 + c.depth, c.yo, c.seg_w / 2] for c in layout[int(r)][int(c_)].crossings] for r, c_ in zip(rows, cols)],
        device=dev,
    )
    K = cr_tab.shape[1]
    touched = torch.zeros(n, K, dtype=torch.bool, device=dev)   # le robot est allé au pied de l'obstacle
    via_obstacle = torch.zeros(n, K, dtype=torch.bool, device=dev)  # il a passé la bande PAR l'obstacle
    crossed = torch.zeros(n, K, dtype=torch.bool, device=dev)
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    max_x = torch.full((n,), -1e9, device=dev)               # x local le plus loin atteint
    end_x = torch.zeros(n, device=dev)                       # x local à la fin
    cause = ["time_out"] * n
    lag_sum = torch.zeros(n, device=dev)
    steps = torch.zeros(n, device=dev)
    done_frac = torch.zeros(n, device=dev)

    for _ in range(int(uenv.max_episode_length) - 1):
        with torch.inference_mode():
            obs, _, dones, _ = env.step(policy(obs))
            if reset_memory is not None:
                reset_memory(dones)
        x = robot.data.root_pos_w[:, 0] - tile_cx
        y = robot.data.root_pos_w[:, 1] - tile_cy
        live = alive & ~dones.bool()
        on_obs = (y.unsqueeze(1) - cr_tab[:, :, 2]).abs() < cr_tab[:, :, 3] + 0.15            # (n, K)
        near = (x.unsqueeze(1) > cr_tab[:, :, 0] - 0.35) & (x.unsqueeze(1) < cr_tab[:, :, 1])
        touched |= live.unsqueeze(1) & near & on_obs
        new = live.unsqueeze(1) & ~crossed & (x.unsqueeze(1) > cr_tab[:, :, 1])
        via_obstacle |= new & on_obs
        crossed |= new
        max_x = torch.where(live, torch.maximum(max_x, x), max_x)
        end_x = torch.where(live, x, end_x)
        lag_sum += nav.lag * live.float()
        steps += live.float()
        done_frac = torch.where(live, nav.metrics["path_done"], done_frac)
        ended = alive & dones.bool() & tm.terminated
        for i in ended.nonzero().flatten().tolist():
            cause[i] = next((t for t in causes if bool(tm.get_term(t)[i])), "?")
        alive &= ~dones.bool()
        if not alive.any():
            break

    # --- par rangée
    who = f"DE LA BASELINE {args_cli.baseline.upper()}" if args_cli.baseline else ("DE L'ÉLÈVE" if args_cli.student else "DU PROFESSEUR")
    print("\n===== ÉVALUATION " + who + " =====")
    print("rangée | robots | réussis | parcours fait | retard moyen")
    for r in range(DEBRIS_ROWS):
        m = rows == r
        if not m.any():
            continue
        ok = sum(1 for i in m.nonzero().flatten().tolist() if cause[i] == "time_out")
        print(f"  {r:4d} | {int(m.sum()):6d} | {100 * ok / int(m.sum()):6.0f} % | {100 * done_frac[m].mean():11.0f} % | "
              f"{(lag_sum[m] / steps[m].clamp(min=1)).mean():.2f} m")

    # --- par type d'obstacle
    tries, passes = collections.Counter(), collections.Counter()
    fails = collections.defaultdict(collections.Counter)
    for i in range(n):
        for cr in layout[int(rows[i])][int(cols[i])].crossings:
            if max_x[i] < cr.x0 - 1.0:
                continue                                      # jamais arrivé jusque-là
            k = label(cr)
            tries[k] += 1
            if max_x[i] > cr.x0 + cr.depth + 0.3:
                passes[k] += 1
            elif cause[i] != "time_out" and end_x[i] < cr.x0 + cr.depth + 0.5:
                fails[k][cause[i]] += 1
            else:
                fails[k]["bloqué (fin du temps)"] += 1
    print("\nobstacle                    | passés / tentés | échecs à cet endroit")
    for k in sorted(tries, key=lambda k: passes[k] / tries[k]):
        f = ", ".join(f"{c} {v}" for c, v in fails[k].most_common())
        print(f"  {k:26s}| {passes[k]:4d} / {tries[k]:4d} ({100 * passes[k] / tries[k]:3.0f} %) | {f}")

    # --- point 2 : décisions sur les obstacles en zone grise, par probabilité mesurée de réussite
    if env_cfg.gray_prob > 0.0:
        pb = [(0.8, 1.01, "p >= 0.8"), (0.3, 0.8, "p 0.3-0.8"), (0.0, 0.3, "p < 0.3")]
        bins = [(lo, hi, f"{name}, détour {dn}") for lo, hi, name in pb for dn in ("court", "long")]
        cols_ = ["tenté, réussi", "tenté puis détour", "détour direct", "échec"]
        dec = collections.defaultdict(collections.Counter)
        for i in range(n):
            for k, cr in enumerate(layout[int(rows[i])][int(cols[i])].crossings):
                if not cr.gray or max_x[i] < cr.x0 - 1.0:
                    continue
                dn = "long" if abs(cr.yd - cr.yo) >= 2.5 else "court"            # écart latéral du détour
                b = next(name for lo, hi, name in bins if lo <= cr.p_success < hi and name.endswith(dn))
                if not bool(crossed[i, k]):
                    d = "échec"
                elif bool(via_obstacle[i, k]):
                    d = "tenté, réussi"
                elif bool(touched[i, k]):
                    d = "tenté puis détour"
                else:
                    d = "détour direct"
                dec[b][d] += 1
                dec[b]["total"] += 1
        print("\nZONE GRISE : décisions par probabilité mesurée de réussite p")
        print("  (détour long : ouverture à 2.5 m ou plus de côté, ~4 m de chemin en plus ou davantage)")
        print("  p, détour               | " + " | ".join(f"{c:17s}" for c in cols_) + " | total")
        for _, _, b in bins:
            t = dec[b]["total"]
            if t:
                print(f"  {b:23s} | " + " | ".join(f"{dec[b][c]:4d} ({100 * dec[b][c] / t:3.0f} %)   " for c in cols_) + f" | {t}")
        alls = sum(dec[b]["total"] for _, _, b in bins)
        ok = sum(dec[b][c] for _, _, b in bins for c in cols_[:3])
        if alls:
            print(f"  franchissements gris réussis : {ok} / {alls} ({100 * ok / alls:.0f} %)")
    total = collections.Counter(cause)
    print("\nfins d'épisode : " + ", ".join(f"{c} {v}" for c, v in total.most_common()))
    print("====================================\n")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
