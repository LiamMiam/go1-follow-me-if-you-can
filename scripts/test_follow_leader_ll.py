"""Test de l'étape 2 : le bas niveau figé marche-t-il bien à travers la hiérarchie ?

Aucune politique haut niveau n'est chargée : le script envoie lui-même les commandes
(vx, vy, wz, h), soit fixes, soit aléatoires, et affiche le suivi toutes les 2 s.

Exemples :
  python scripts/test_follow_leader_ll.py --num_envs 16 --kit_args="--/app/vulkan=false"
  python scripts/test_follow_leader_ll.py --num_envs 16 --mode fixed --cmd 0.5 0 0 0.28 --kit_args="--/app/vulkan=false"
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Test du bas niveau dans l'env follow-leader.")
parser.add_argument("--task", type=str, default="Go1-Follow-Leader-Play-v0")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--mode", choices=["random", "fixed"], default="random")
parser.add_argument("--cmd", type=float, nargs=4, default=[0.5, 0.0, 0.0, 0.28], metavar=("VX", "VY", "WZ", "H"),
                    help="commande en unités physiques (m/s, m/s, rad/s, m) pour --mode fixed")
parser.add_argument("--resample_s", type=float, default=3.0, help="période de tirage des commandes aléatoires (s)")
parser.add_argument("--duration_s", type=float, default=0.0, help="durée du test en s (0 = jusqu'à fermeture)")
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
from IsaacLabGo1.tasks.manager_based.go1_locomotion.mdp.height_utils import ground_height_from_rays


def main():
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env = gym.make(args_cli.task, cfg=env_cfg)
    uenv = env.unwrapped
    term = uenv.action_manager.get_term("pre_trained_policy_action")
    robot = uenv.scene["robot"]
    scanner = uenv.scene["height_scanner"]
    n, dev = uenv.num_envs, uenv.device
    low, high = term._cmd_low, term._cmd_high  # (4,) bornes physiques de la commande

    def to_action(cmd: torch.Tensor) -> torch.Tensor:
        """Commande physique (n, 4) -> action normalisée [-1, 1] (inverse de process_actions)."""
        return 2.0 * (cmd - low) / (high - low) - 1.0

    def sample_cmd(ids: torch.Tensor) -> None:
        """Tire une commande aléatoire pour les envs ids ; 10 % restent à l'arrêt."""
        u = torch.rand(len(ids), 4, device=dev)
        cmd[ids] = low + u * (high - low)
        standing = torch.rand(len(ids), device=dev) < 0.1
        cmd[ids[standing], :3] = 0.0

    cmd = torch.zeros(n, 4, device=dev)  # (num_envs, 4) commande physique (vx, vy, wz, h)
    if args_cli.mode == "fixed":
        cmd[:] = torch.tensor(args_cli.cmd, device=dev)
    else:
        sample_cmd(torch.arange(n, device=dev))

    steps_resample = max(1, int(args_cli.resample_s / uenv.step_dt))  # pas haut niveau entre deux tirages
    steps_print = int(2.0 / uenv.step_dt)
    max_steps = int(args_cli.duration_s / uenv.step_dt) if args_cli.duration_s > 0 else None
    print(f"[INFO] step_dt haut niveau = {uenv.step_dt:.3f} s, action space = {env.action_space.shape}")

    env.reset()
    step, falls, timeouts = 0, 0, 0
    err_v, err_w, err_h = [], [], []
    while simulation_app.is_running():
        with torch.inference_mode():
            if args_cli.mode == "random" and step > 0 and step % steps_resample == 0:
                sample_cmd(torch.arange(n, device=dev))
            _, _, terminated, truncated, _ = env.step(to_action(cmd))

            # suivi : vitesses dans le repère base, hauteur au-dessus du sol
            sent = term.processed_actions                                          # (num_envs, 4) ce que reçoit le bas niveau
            vel_b = robot.data.root_lin_vel_b[:, :2]                              # (num_envs, 2)
            wz_b = robot.data.root_ang_vel_b[:, 2]                                # (num_envs,)
            h = robot.data.root_pos_w[:, 2] - ground_height_from_rays(scanner.data.ray_hits_w)  # (num_envs,)
            ok = ~(terminated | truncated)                                        # on ignore les envs qui viennent de reset
            err_v.append((sent[ok, :2] - vel_b[ok]).norm(dim=1).mean().item())
            err_w.append((sent[ok, 2] - wz_b[ok]).abs().mean().item())
            err_h.append((sent[ok, 3] - h[ok]).abs().mean().item())
            falls += int(terminated.sum())
            timeouts += int(truncated.sum())

        step += 1
        if step % steps_print == 0:
            k = steps_print
            print(
                f"[t={step * uenv.step_dt:6.1f}s] err |v_xy|={sum(err_v[-k:]) / k:.3f} m/s  "
                f"err wz={sum(err_w[-k:]) / k:.3f} rad/s  err h={sum(err_h[-k:]) / k:.3f} m  "
                f"chutes={falls}  timeouts={timeouts}"
            )
        if max_steps is not None and step >= max_steps:
            break

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
