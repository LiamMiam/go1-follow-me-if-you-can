"""Test rapide de l'étape 8b (avant de lancer la distillation).

Vérifie :
  1. tailles : élève 1106, professeur 838, cible aux 16 ; retard de perception 1-3 pas ;
  2. le groupe 'teacher' est dans le bon ordre : le professeur conduit seul et doit suivre aussi bien qu'à l'évaluation
     (retard moyen < 2.5 m, peu de fins anticipées) ;
  3. la cible aux = vrai état du leader (= critique 'leader_state') ;
  4. l'élève apprend : sur un même rollout, la perte d'imitation baisse beaucoup en 50 pas de gradient ;
  5. la mémoire de l'élève s'efface bien pour les robots qui recommencent.

  python scripts/test_student.py --headless
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Test de l'élève (étape 8b).")
parser.add_argument("--task", type=str, default="Go1-Follow-Debris-Student-Play-v0")
parser.add_argument("--num_envs", type=int, default=40)
parser.add_argument("--steps", type=int, default=300, help="pas conduits par le professeur (30 s)")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import os
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path, load_cfg_from_registry, parse_env_cfg

import IsaacLabGo1.tasks  # noqa: F401
from IsaacLabGo1.tasks.manager_based.go1_follow_leader.agents.student_policy import StudentPolicy, TeacherPolicy

results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(f"  [{'OK ' if ok else 'FAIL'}] {name} {detail}")


def main():
    cfg = load_cfg_from_registry(args_cli.task, "student_cfg_entry_point")
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg))
    uenv = env.unwrapped
    n, dev = uenv.num_envs, uenv.device
    tpath = get_checkpoint_path(os.path.abspath(os.path.join("logs", "rsl_rl", cfg.teacher_experiment)),
                                cfg.teacher_run, cfg.teacher_checkpoint)
    teacher = TeacherPolicy(tpath, dev)
    nav = uenv.command_manager.get_term("nav")
    tm = uenv.termination_manager

    print("\n===== TEST ÉLÈVE (étape 8b) =====")
    with torch.inference_mode():
        obs, ex = env.reset()
    o = ex["observations"]
    check("taille élève = 1106", obs.shape[1] == 1106, f"({obs.shape[1]})")
    check("taille professeur = 838 = entrées du réseau", o["teacher"].shape[1] == 838 == teacher.num_obs,
          f"({o['teacher'].shape[1]}, réseau {teacher.num_obs})")
    check("taille aux = 16", o["aux"].shape[1] == 16, f"({o['aux'].shape[1]})")
    check("aux = critique leader_state", torch.allclose(o["aux"], o["critic"][:, 13:29], atol=1e-5))
    lat = uenv.command_manager.get_term("leader_perception").cfg.latency_steps_range
    check("retard perception 1-3 pas", tuple(lat) == (1, 3), f"({lat})")
    print("  termes du groupe teacher :", uenv.observation_manager.active_terms["teacher"])

    # 2. le professeur conduit
    T = 24
    obs_buf = torch.zeros(T, n, obs.shape[1], device=dev)
    tact_buf = torch.zeros(T, n, 4, device=dev)
    aux_buf = torch.zeros(T, n, 16, device=dev)
    done_buf = torch.zeros(T, n, device=dev)
    lag_sum, steps, early = 0.0, 0, 0
    student = StudentPolicy(obs.shape[1], 4, 16).to(dev)
    with torch.inference_mode():
        for t in range(args_cli.steps):
            student.obs_norm.update(obs)
            student.aux_norm.update(ex["observations"]["aux"])
            a_t = teacher(ex["observations"]["teacher"])
            if t >= args_cli.steps - T:
                k = t - (args_cli.steps - T)
                obs_buf[k].copy_(obs)
                tact_buf[k].copy_(a_t)
                aux_buf[k].copy_(ex["observations"]["aux"])
            obs, _, dones, ex = env.step(a_t)
            if t >= args_cli.steps - T:
                done_buf[t - (args_cli.steps - T)].copy_(dones.float())
            early += int((dones.bool() & tm.terminated).sum())
            lag_sum += float(nav.lag.mean())
            steps += 1
    mean_lag = lag_sum / steps
    check("professeur : retard moyen < 2.5 m", mean_lag < 2.5, f"({mean_lag:.2f} m)")
    check("professeur : fins anticipées < 25 % des robots", early < 0.25 * n, f"({early} sur {n})")

    # 4. l'élève apprend sur ce rollout
    opt = torch.optim.Adam(student.parameters(), lr=1e-3)
    h0 = (torch.zeros(1, n, 256, device=dev), torch.zeros(1, n, 256, device=dev))
    obs_buf, tact_buf, aux_buf, done_buf = (x.clone() for x in (obs_buf, tact_buf, aux_buf, done_buf))
    target = student.normalize_aux(aux_buf)
    first = last = None
    for i in range(50):
        a, x = student.unroll(obs_buf, done_buf, h0)
        la = torch.nn.functional.mse_loss(a, tact_buf)
        loss = la + 0.2 * torch.nn.functional.mse_loss(x, target)
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = la.item() if first is None else first
        last = la.item()
    check("perte d'imitation divisée par 3 en 50 pas", last < first / 3, f"({first:.4f} -> {last:.4f})")

    # 5. mémoire effacée
    with torch.inference_mode():
        student.reset_all(n, dev)
        student.step(obs)
        d = torch.zeros(n, dtype=torch.bool, device=dev)
        d[0] = True
        student.reset(d)
        ok = student.hidden[0][0, 0].abs().sum() == 0 and student.hidden[0][0, 1].abs().sum() > 0
    check("mémoire effacée au reset (et seulement là)", bool(ok))

    print(f"\n{sum(results)}/{len(results)} OK")
    print("=================================\n")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
