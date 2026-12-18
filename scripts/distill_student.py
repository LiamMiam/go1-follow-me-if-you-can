"""Étape 8b : distiller le professeur dans un élève LSTM (DAgger + tête auxiliaire).

Chaque itération :
  1. rollout de 24 pas : l'élève conduit (au début, une part beta des robots est conduite par le professeur) ;
     on garde ses observations (1106), l'action du professeur (838 -> 4) et le vrai état du leader (16) ;
  2. apprentissage : on rejoue les 24 pas dans le LSTM depuis sa mémoire de début de rollout (BPTT) et on minimise
       MSE(actions élève, actions professeur) + aux_coef * MSE(aux prédit, vrai état du leader normalisé).
Les récompenses de l'env ne servent qu'à suivre l'entraînement (TensorBoard), pas au gradient.

Exemples :
  python scripts/distill_student.py --headless
  python scripts/distill_student.py --headless --max_iterations 3 --num_envs 64          (essai rapide)
  python scripts/distill_student.py --headless --resume_run 2026-11-15_10-00-00          (reprise, dernier modèle)
Journal : logs/rsl_rl/go1_follow_debris_student/<date>/ (model_*.pt + TensorBoard)
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Distiller le professeur dans un élève LSTM.")
parser.add_argument("--task", type=str, default="Go1-Follow-Debris-Student-v0")
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--max_iterations", type=int, default=None)
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--teacher_run", type=str, default=None, help="défaut : celui de student_cfg.py")
parser.add_argument("--teacher_checkpoint", type=str, default=None)
parser.add_argument("--resume_run", type=str, default=None, help="reprendre ce run de l'élève")
parser.add_argument("--resume_checkpoint", type=str, default="model_.*.pt")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Le reste après le lancement d'Isaac Sim."""

import collections
import gymnasium as gym
import os
import time
import torch
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter

import isaaclab_tasks  # noqa: F401
from isaaclab.utils.io import dump_yaml
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path, load_cfg_from_registry, parse_env_cfg

import IsaacLabGo1.tasks  # noqa: F401
from IsaacLabGo1.tasks.manager_based.go1_follow_leader.agents.student_policy import StudentPolicy, TeacherPolicy


def main():
    cfg = load_cfg_from_registry(args_cli.task, "student_cfg_entry_point")
    for k in ("max_iterations", "seed", "teacher_run", "teacher_checkpoint"):
        if getattr(args_cli, k) is not None:
            setattr(cfg, k, getattr(args_cli, k))

    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env_cfg.seed = cfg.seed
    env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg))
    uenv = env.unwrapped
    n, dev, T = uenv.num_envs, uenv.device, cfg.num_steps_per_env

    # --- professeur
    teacher_path = get_checkpoint_path(
        os.path.abspath(os.path.join("logs", "rsl_rl", cfg.teacher_experiment)), cfg.teacher_run, cfg.teacher_checkpoint
    )
    teacher = TeacherPolicy(teacher_path, dev)
    print(f"[INFO] professeur : {teacher_path}")

    obs, extras = env.get_observations()
    tobs, aux = extras["observations"]["teacher"], extras["observations"]["aux"]
    if tobs.shape[1] != teacher.num_obs:
        raise RuntimeError(f"le groupe 'teacher' a {tobs.shape[1]} entrées, le professeur en attend {teacher.num_obs}")
    print(f"[INFO] entrées : élève {obs.shape[1]}, professeur {tobs.shape[1]}, cible aux {aux.shape[1]}")

    # --- élève
    student = StudentPolicy(obs.shape[1], teacher.num_actions, aux.shape[1], cfg.rnn_hidden,
                            cfg.actor_hidden, cfg.aux_hidden).to(dev)
    opt = torch.optim.Adam(student.parameters(), lr=cfg.learning_rate)
    start_it = 0
    log_root = os.path.abspath(os.path.join("logs", "rsl_rl", cfg.experiment_name))
    if args_cli.resume_run is not None:
        path = get_checkpoint_path(log_root, args_cli.resume_run, args_cli.resume_checkpoint)
        d = torch.load(path, map_location=dev, weights_only=False)
        student.load_state_dict(d["student"])
        opt.load_state_dict(d["optimizer"])
        start_it = d["iter"]
        print(f"[INFO] reprise : {path} (itération {start_it})")
    print(student)

    log_dir = os.path.join(log_root, datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    os.makedirs(os.path.join(log_dir, "params"), exist_ok=True)
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "student.yaml"), cfg)
    writer = SummaryWriter(log_dir)
    print(f"[INFO] journal : {log_dir}")

    def save(it: int):
        torch.save({"student": student.state_dict(), "optimizer": opt.state_dict(), "iter": it,
                    "arch": student.arch(), "teacher": teacher_path}, os.path.join(log_dir, f"model_{it}.pt"))

    # --- tampons du rollout (créés hors inference_mode : ils servent au gradient)
    obs_buf = torch.zeros(T, n, obs.shape[1], device=dev)           # (T, n, 1106)
    tact_buf = torch.zeros(T, n, teacher.num_actions, device=dev)   # (T, n, 4)
    aux_buf = torch.zeros(T, n, aux.shape[1], device=dev)           # (T, n, 16)
    done_buf = torch.zeros(T, n, device=dev)                        # (T, n)

    student.reset_all(n, dev)
    ep_rew = torch.zeros(n, device=dev)
    ep_len = torch.zeros(n, device=dev)
    rew_hist, len_hist = collections.deque(maxlen=200), collections.deque(maxlen=200)
    end_it = start_it + cfg.max_iterations

    for it in range(start_it, end_it):
        t0 = time.time()
        beta = cfg.beta_start * max(0.0, 1.0 - it / max(cfg.beta_decay_iters, 1))
        by_teacher = (torch.rand(n, device=dev) < beta).unsqueeze(1)   # (n, 1) qui conduit ce rollout
        h0 = (student.hidden[0].clone(), student.hidden[1].clone())   # mémoire au début du rollout
        logs = collections.defaultdict(list)
        gap = 0.0

        # 1. rollout
        with torch.inference_mode():
            for t in range(T):
                student.obs_norm.update(obs)
                student.aux_norm.update(aux)
                a_s, _ = student.step(obs)
                a_t = teacher(tobs)
                gap += ((a_s - a_t) ** 2).mean().item() / T
                obs_buf[t].copy_(obs)
                tact_buf[t].copy_(a_t)
                aux_buf[t].copy_(aux)
                obs, rew, dones, extras = env.step(torch.where(by_teacher, a_t, a_s))
                student.reset(dones)
                done_buf[t].copy_(dones.float())
                tobs, aux = extras["observations"]["teacher"], extras["observations"]["aux"]
                ep_rew += rew
                ep_len += 1
                ended = dones.bool()
                if ended.any():
                    rew_hist.extend(ep_rew[ended].tolist())
                    len_hist.extend(ep_len[ended].tolist())
                    ep_rew[ended] = 0.0
                    ep_len[ended] = 0.0
                for k, v in extras.get("log", {}).items():
                    logs[k].append(float(v))
        t_roll = time.time() - t0

        # 2. apprentissage (BPTT sur les 24 pas, mini-lots de robots)
        h0 = (h0[0].clone(), h0[1].clone())
        aux_target = student.normalize_aux(aux_buf)                     # (T, n, 16)
        la_sum = lx_sum = 0.0
        k_sum = 0
        for _ in range(cfg.num_learning_epochs):
            for mb in torch.randperm(n, device=dev).chunk(cfg.num_mini_batches):
                a_pred, x_pred = student.unroll(obs_buf[:, mb], done_buf[:, mb], (h0[0][:, mb], h0[1][:, mb]))
                la = torch.nn.functional.mse_loss(a_pred, tact_buf[:, mb])
                lx = torch.nn.functional.mse_loss(x_pred, aux_target[:, mb])
                opt.zero_grad()
                (la + cfg.aux_coef * lx).backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), cfg.max_grad_norm)
                opt.step()
                la_sum += la.item()
                lx_sum += lx.item()
                k_sum += 1
        # la mémoire du rollout suivant repart de la mémoire actuelle (calculée avec l'ancien réseau, comme rsl_rl)
        student.hidden = (student.hidden[0].clone(), student.hidden[1].clone())
        t_all = time.time() - t0

        # 3. journal
        it1 = it + 1
        writer.add_scalar("Loss/action", la_sum / k_sum, it1)
        writer.add_scalar("Loss/aux", lx_sum / k_sum, it1)
        writer.add_scalar("Loss/rollout_gap", gap, it1)
        writer.add_scalar("DAgger/beta", beta, it1)
        writer.add_scalar("Perf/fps", n * T / t_all, it1)
        if rew_hist:
            writer.add_scalar("Train/mean_reward", sum(rew_hist) / len(rew_hist), it1)
            writer.add_scalar("Train/mean_episode_length", sum(len_hist) / len(len_hist), it1)
        for k, v in logs.items():
            writer.add_scalar(k, sum(v) / len(v), it1)
        lvl = logs.get("Curriculum/terrain_levels")
        print(f"it {it1:4d}/{end_it} | beta {beta:.2f} | action {la_sum / k_sum:.4f} | aux {lx_sum / k_sum:.3f} | "
              f"écart rollout {gap:.4f} | récompense {sum(rew_hist) / max(len(rew_hist), 1):6.1f} | "
              f"niveau {sum(lvl) / len(lvl) if lvl else float('nan'):.2f} | "
              f"{t_roll:.1f} s + {t_all - t_roll:.1f} s")
        if it1 % cfg.save_interval == 0 or it1 == end_it:
            save(it1)

    writer.close()
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
