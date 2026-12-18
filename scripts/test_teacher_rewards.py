"""Test de l'étape 8a : les récompenses du professeur préfèrent-elles le bon comportement ?

Trois robots scriptés jouent chacun un épisode complet sur les mêmes dalles (Go1-Follow-Debris-Teacher-Play-v0) :
  - immobile : ne bouge pas ;
  - imiter   : fonce vers l'humain en ligne droite (bute contre les obstacles non suivables) ;
  - boussole : suit le point de visée du plus court chemin, ralentit quand il est assez près.
Attendu : boussole > imiter > immobile en récompense totale, et boussole a le plus petit retard moyen.
Avec la fenêtre : boule jaune = point de visée du plus court chemin.

Exemples :
  python scripts/test_teacher_rewards.py --headless
  python scripts/test_teacher_rewards.py --num_envs 4 --only boussole --kit_args="--/app/vulkan=false"
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Test des récompenses du professeur (étape 8a).")
parser.add_argument("--num_envs", type=int, default=40)
parser.add_argument("--steps", type=int, default=390, help="pas haut niveau (0.1 s) ; un épisode = 400")
parser.add_argument("--only", type=str, default=None, choices=["immobile", "imiter", "boussole"])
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
from IsaacLabGo1.tasks.manager_based.go1_follow_leader.mdp.trail_utils import rot_xy, yaw_from_quat

TASK = "Go1-Follow-Debris-Teacher-Play-v0"


def steer(robot, target_xy, vx):
    """Action (n, 4) : avancer à vx, tourner vers target_xy."""
    yaw = yaw_from_quat(robot.data.root_quat_w)
    rel = rot_xy(target_xy - robot.data.root_pos_w[:, :2], -yaw)
    ang = torch.atan2(rel[:, 1], rel[:, 0])
    vx = vx * torch.cos(ang).clamp(min=0.0)                               # ralentit en tournant, sur place si derrière
    wz = (1.5 * ang).clamp(-1.0, 1.0)
    z = torch.zeros_like(vx)
    return torch.stack([vx, z, wz, z], dim=1)


def controller(name, uenv):
    robot = uenv.scene["robot"]
    leader = uenv.command_manager.get_term("leader")
    nav = uenv.command_manager.get_term("nav")
    if name == "immobile":
        return torch.zeros(uenv.num_envs, 4, device=uenv.device)
    if name == "imiter":
        d = (leader.pos_w[:, :2] - robot.data.root_pos_w[:, :2]).norm(dim=1)
        return steer(robot, leader.pos_w[:, :2], (0.8 * (d - 1.2)).clamp(0.0, 1.0))
    # boussole : vite si en retard, doucement entre 1 et 1.5 m de chemin, stop en dessous
    vx = torch.where(nav.lag > 1.5, 1.0, torch.where(nav.lag > 1.0, 0.4, 0.0))
    return steer(robot, nav.target_w, vx)


def run(name, env, uenv):
    # reset DANS inference_mode : après des pas en inference_mode, les buffers du robot sont des "inference tensors"
    with torch.inference_mode():
        env.reset()
    rm = uenv.reward_manager
    n = uenv.num_envs
    nav = uenv.command_manager.get_term("nav")
    total = torch.zeros(n, device=uenv.device)
    per_term = torch.zeros(n, len(rm.active_terms), device=uenv.device)
    lag_sum = torch.zeros(n, device=uenv.device)
    ended = torch.zeros(n, dtype=torch.bool, device=uenv.device)         # fin avant le temps (chute, trop de retard)
    alive = torch.ones(n, dtype=torch.bool, device=uenv.device)
    steps = torch.zeros(n, device=uenv.device)
    tm = uenv.termination_manager
    robot, leader = uenv.scene["robot"], uenv.command_manager.get_term("leader")
    r0, h0 = robot.data.root_pos_w[:, :2].clone(), leader.pos_w[:, :2].clone()   # départs (diagnostic)
    r_move = torch.zeros(n, device=uenv.device)
    h_move = torch.zeros(n, device=uenv.device)
    act_abs = 0.0
    why = {name: 0 for name in tm.active_terms if name != "time_out"}      # cause des fins anticipées
    for _ in range(args_cli.steps):
        with torch.inference_mode():
            action = controller(name, uenv)
            act_abs += float(action.abs().mean())
            _, rew, term, trunc, _ = env.step(action)
        a = alive.float()
        total += rew * a
        per_term += rm._step_reward * uenv.step_dt * a.unsqueeze(1)
        lag_sum += nav.lag * a
        steps += a
        # chemin parcouru (avant un éventuel reset de ce pas)
        r_move = torch.where(alive & ~(term | trunc), (robot.data.root_pos_w[:, :2] - r0).norm(dim=1), r_move)
        h_move = torch.where(alive & ~(term | trunc), (leader.pos_w[:, :2] - h0).norm(dim=1), h_move)
        first_end = term & alive
        for cause in why:                                                 # (pas "name" : c'est le contrôleur !)
            why[cause] += int((tm.get_term(cause) & first_end).sum())
        ended |= first_end
        alive &= ~(term | trunc)                                          # on ne compte que le 1er épisode de chaque env
    return {
        "total": total.mean().item(),
        "terms": dict(zip(rm.active_terms, per_term.mean(dim=0).tolist())),
        "lag": (lag_sum / steps.clamp(min=1)).mean().item(),
        "ended": ended.float().mean().item(),
        "done": nav.metrics["path_done"].mean().item(),
        "why": why,
        "r_move": r_move.mean().item(),
        "h_move": h_move.mean().item(),
        "act": act_abs / args_cli.steps,
        "steps": steps.mean().item(),
    }


def main():
    env_cfg = parse_env_cfg(TASK, device=args_cli.device, num_envs=args_cli.num_envs)
    env = gym.make(TASK, cfg=env_cfg)
    uenv = env.unwrapped
    dims = (uenv.observation_manager.group_obs_dim["policy"][0], uenv.observation_manager.group_obs_dim["critic"][0])
    names = [args_cli.only] if args_cli.only else ["immobile", "imiter", "boussole"]
    out = {name: run(name, env, uenv) for name in names}

    print("\n===== TEST PROFESSEUR (étape 8a) =====")
    print(f"dimensions : politique {dims[0]}, critique {dims[1]} (attendu 838, 838)")
    terms = list(next(iter(out.values()))["terms"].keys())
    print(f"{'':16s}" + "".join(f"{n:>12s}" for n in names))
    for t in terms:
        print(f"{t:16s}" + "".join(f"{out[n]['terms'][t]:12.2f}" for n in names))
    print(f"{'TOTAL':16s}" + "".join(f"{out[n]['total']:12.2f}" for n in names))
    print(f"{'retard moyen m':16s}" + "".join(f"{out[n]['lag']:12.2f}" for n in names))
    print(f"{'fin anticipée %':16s}" + "".join(f"{100 * out[n]['ended']:12.0f}" for n in names))
    print(f"{'robot bougé m':16s}" + "".join(f"{out[n]['r_move']:12.2f}" for n in names))
    print(f"{'humain bougé m':16s}" + "".join(f"{out[n]['h_move']:12.2f}" for n in names))
    print(f"{'|action| moy':16s}" + "".join(f"{out[n]['act']:12.3f}" for n in names))
    print(f"{'pas comptés':16s}" + "".join(f"{out[n]['steps']:12.0f}" for n in names))
    for cause in next(iter(out.values()))["why"]:
        print(f"{'  dont ' + cause:16s}" + "".join(f"{out[n]['why'][cause]:12d}" for n in names))
    if len(names) == 3:
        checks = [
            ("dimensions 838 / 838", dims == (838, 838)),
            ("boussole > imiter", out["boussole"]["total"] > out["imiter"]["total"]),
            ("imiter > immobile", out["imiter"]["total"] > out["immobile"]["total"]),
            ("boussole a le plus petit retard", out["boussole"]["lag"] < min(out["imiter"]["lag"], out["immobile"]["lag"])),
        ]
        for name, ok in checks:
            print(f"[{'OK' if ok else 'ÉCHEC'}] {name}")
    print("======================================\n")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
