"""Test de l'étape 3 : le leader fantôme marche-t-il correctement sur le terrain ?

Le robot reste immobile (commande nulle). On regarde le leader (torse orange, tête,
bassin et pieds rouges, flèche bleue = cap, petite sphère jaune = waypoint). Les boules cyan
sont les keypoints perçus : épaules et hanches.
et on affiche des stats toutes les 2 s, puis un bilan des keypoints à la fin.

Exemples :
  python scripts/test_leader.py --num_envs 8 --kit_args="--/app/vulkan=false"
  python scripts/test_leader.py --num_envs 64 --duration_s 30 --headless
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Test du leader simulé.")
parser.add_argument("--task", type=str, default="Go1-Follow-Leader-Play-v0")
parser.add_argument("--num_envs", type=int, default=8)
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


def main():
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    # caméra centrée sur l'env 0
    env_cfg.viewer.origin_type = "env"
    env_cfg.viewer.env_index = 0
    env_cfg.viewer.eye = (6.0, 6.0, 5.0)
    env_cfg.viewer.lookat = (0.0, 0.0, 0.0)
    env = gym.make(args_cli.task, cfg=env_cfg)
    uenv = env.unwrapped
    leader = uenv.command_manager.get_term("leader")
    c = leader.cfg
    origins = uenv.scene.env_origins  # (num_envs, 3)
    n, dev = uenv.num_envs, uenv.device
    print(leader)

    steps_print = int(2.0 / uenv.step_dt)
    max_steps = int(args_cli.duration_s / uenv.step_dt) if args_cli.duration_s > 0 else None
    action = torch.zeros(n, 4, device=dev)  # action nulle = vitesse nulle, hauteur au milieu : le robot reste sur place

    env.reset()
    step = 0
    speeds, paused, max_off, max_dz = [], [], 0.0, 0.0
    prev_z = leader.pos_w[:, 2].clone()
    # stats keypoints
    head_minus_pelvis, foot_lift_walk, foot_lift_pause, foot_gap = [], [], [], []
    shoulder_w, hip_w, shoulder_above, hips_center_err = [], [], [], []
    while simulation_app.is_running():
        with torch.inference_mode():
            _, _, terminated, truncated, _ = env.step(action)
            reset = terminated | truncated
            moving = leader.pause_left <= 0.0                                         # (num_envs,)
            speeds.append(leader.vel_w[moving & ~reset, :2].norm(dim=1).mean().item() if (moving & ~reset).any() else 0.0)
            paused.append((~moving).float().mean().item())
            off = (leader.pos_w[:, :2] - origins[:, :2]).abs().max().item()           # écart max à l'origine (m)
            dz = (leader.pos_w[~reset, 2] - prev_z[~reset]).abs().max().item() if (~reset).any() else 0.0
            max_off, max_dz = max(max_off, off), max(max_dz, dz)
            prev_z = leader.pos_w[:, 2].clone()

            # keypoints COCO : épaule g, épaule d, hanche g, hanche d
            coco = leader.keypoints_w                                                 # (num_envs, 4, 3)
            assert coco.shape == (n, 4, 3), f"keypoints_w : forme {tuple(coco.shape)}"
            shoulder_w.append((coco[:, 0] - coco[:, 1]).norm(dim=1) / leader.human_height)
            hip_w.append((coco[:, 2] - coco[:, 3]).norm(dim=1) / leader.human_height)
            shoulder_above.append((coco[:, :2, 2].min(dim=1).values - coco[:, 2:, 2].max(dim=1).values) / leader.human_height)
            hips_center_err.append((coco[:, 2:].mean(dim=1) - leader.body_w[:, 1]).norm(dim=1))
            kp = leader.body_w                                                        # (num_envs, 4, 3) squelette : tête, bassin, pieds
            head_minus_pelvis.append((kp[:, 0, 2] - kp[:, 1, 2]) / leader.human_height)
            # hauteur de chaque pied au-dessus du sol sous lui
            feet_xy = kp[:, 2:, :2].reshape(-1, 2)                                    # (2*num_envs, 2)
            ids2 = torch.arange(n, device=dev).repeat_interleave(2)
            lift = kp[:, 2:, 2].reshape(-1) - leader._ground_z(feet_xy, ids2)         # (2*num_envs,)
            walking = (leader.vel_w[:, :2].norm(dim=1) > 0.3).repeat_interleave(2)     # (2*num_envs,)
            stopped = (~moving).repeat_interleave(2)
            if walking.any():
                foot_lift_walk.append(lift[walking])
            if stopped.any():
                foot_lift_pause.append(lift[stopped])
            foot_gap.append((kp[:, 2, :2] - kp[:, 3, :2]).norm(dim=1)[moving])
        step += 1
        if step % steps_print == 0:
            k = steps_print
            p = leader.pos_w[0]
            print(
                f"[t={step * uenv.step_dt:6.1f}s] vitesse moy (en marche)={sum(speeds[-k:]) / k:.2f} m/s  "
                f"en pause={100 * sum(paused[-k:]) / k:.0f}%  écart max origine={max_off:.2f} m  "
                f"saut z max/pas={max_dz:.3f} m  dist robot-leader moy={leader.metrics['robot_leader_dist'].mean():.2f} m  "
                f"| env0 tête={kp[0, 0, 2] - p[2]:.2f} m  bassin={kp[0, 1, 2] - p[2]:.2f} m au-dessus du sol"
            )
        if max_steps is not None and step >= max_steps:
            break

    # --- bilan des keypoints
    hp = torch.cat(head_minus_pelvis)
    print("\n===== KEYPOINTS =====")
    print(f"(tête - bassin) / taille : moy {hp.mean():.3f} (attendu {c.head_ratio - c.pelvis_ratio:.3f})")
    if foot_lift_walk:
        fw = torch.cat(foot_lift_walk)
        print(f"pied au-dessus du sol en marche : min {fw.min():+.3f} m, max {fw.max():.3f} m (attendu 0 à {c.foot_lift})")
    if foot_lift_pause:
        fp = torch.cat(foot_lift_pause)
        print(f"pied au-dessus du sol à l'arrêt : max {fp.abs().max():.3f} m (attendu ~0)")
    if foot_gap:
        fg = torch.cat(foot_gap)
        print(f"distance entre les pieds en marche : moy {fg.mean():.2f} m, max {fg.max():.2f} m (attendu < ~0.7 m)")
    sw, hw, sa, hc = torch.cat(shoulder_w), torch.cat(hip_w), torch.cat(shoulder_above), torch.cat(hips_center_err)
    print(f"largeur d'épaules / taille : moy {sw.mean():.3f} (attendu {c.shoulder_width_ratio:.3f})")
    print(f"largeur de hanches / taille : moy {hw.mean():.3f} (attendu {c.hip_width_ratio:.3f})")
    print(f"(épaules - hanches) / taille : min {sa.min():.3f} (attendu {c.shoulder_ratio - c.pelvis_ratio:.3f} debout, > 0 toujours)")
    print(f"centre des hanches - bassin : max {hc.max():.4f} m (attendu 0)")
    print(f"trace : trail_kp_w {tuple(leader.trail_kp_w.shape)} (attendu ({n}, {c.trail_length}, 4, 3))")
    print("=====================")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
