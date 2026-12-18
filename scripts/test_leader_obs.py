"""Test de l'étape 4 : formes et repères des observations du leader (sans affichage).

Deux modes :
  --exact : bruit, trous, retard ET dérive d'odométrie à zéro. La perception doit être EXACTEMENT la vérité,
            et la position du bassin dans le repère du robot est recalculée à la main pour vérifier le repère.
  défaut  : perception réaliste. On mesure le taux de trous, le bruit, l'effet du retard et la dérive.
Option --move : le robot marche en rond (vx = 0.5 m/s, wz = 0.3 rad/s) au lieu de rester immobile,
pour tester les repères pendant que le robot bouge et voir la dérive de l'odométrie grandir.

Exemples :
  python scripts/test_leader_obs.py --exact --headless
  python scripts/test_leader_obs.py --exact --move --headless
  python scripts/test_leader_obs.py --move --headless
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Test des observations du leader.")
parser.add_argument("--task", type=str, default="Go1-Follow-Leader-Play-v0")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=300, help="pas haut niveau (0.1 s chacun)")
parser.add_argument("--exact", action="store_true", help="perception sans bruit, sans trous, sans retard, sans dérive")
parser.add_argument("--move", action="store_true", help="le robot marche en rond au lieu de rester immobile")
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

results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, info: str = ""):
    results.append((name, ok, info))


def term_slices(obs_manager, group: str) -> dict[str, slice]:
    """Position de chaque terme dans le vecteur concaténé du groupe."""
    out, i = {}, 0
    for name, dims in zip(obs_manager.active_terms[group], obs_manager.group_obs_term_dim[group]):
        out[name] = slice(i, i + dims[0])
        i += dims[0]
    return out


def main():
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    perc_cfg = env_cfg.commands.leader_perception
    if args_cli.exact:
        perc_cfg.pos_noise_std = (0.0, 0.0, 0.0)
        perc_cfg.pos_noise_per_m = 0.0
        perc_cfg.yaw_noise_std = 0.0
        perc_cfg.vel_noise_std = 0.0
        perc_cfg.dropout_prob = 0.0
        perc_cfg.latency_steps_range = (0, 0)
        perc_cfg.odom_pos_noise = 0.0
        perc_cfg.odom_scale_error_range = (0.0, 0.0)
        perc_cfg.odom_yaw_noise_per_rad = 0.0
        perc_cfg.odom_yaw_random_walk = 0.0
        env_cfg.observations.policy.enable_corruption = False
    env = gym.make(args_cli.task, cfg=env_cfg)
    uenv = env.unwrapped
    om = uenv.observation_manager
    leader = uenv.command_manager.get_term("leader")
    perc = uenv.command_manager.get_term("leader_perception")
    robot = uenv.scene["robot"]
    n, dev, K = uenv.num_envs, uenv.device, perc_cfg.num_crumbs
    print(perc)

    # --- formes
    pol_dim, cri_dim = om.group_obs_dim["policy"][0], om.group_obs_dim["critic"][0]
    print("[INFO] politique :", list(zip(om.active_terms["policy"], om.group_obs_term_dim["policy"])))
    print("[INFO] critique  :", list(zip(om.active_terms["critic"], om.group_obs_term_dim["critic"])))
    check("dimension politique = 528", pol_dim == 528, f"{pol_dim}")
    check("dimension critique = 545", cri_dim == 545, f"{cri_dim}")
    sp, sc = term_slices(om, "policy"), term_slices(om, "critic")
    check("leader_state = 18", sp["leader_state"].stop - sp["leader_state"].start == 18)
    check("leader_trail = 13*K", sp["leader_trail"].stop - sp["leader_trail"].start == 13 * K)
    check("height_map = 17*17", sp["height_map"].stop - sp["height_map"].start == 289)
    check("keypoints_w (num_envs, 4, 3)", tuple(leader.keypoints_w.shape) == (n, 4, 3), f"{tuple(leader.keypoints_w.shape)}")
    check("crumbs_o (num_envs, K, 4, 3)", tuple(perc.crumbs_o.shape) == (n, K, 4, 3), f"{tuple(perc.crumbs_o.shape)}")

    obs, _ = env.reset()
    check("obs['policy'] forme", tuple(obs["policy"].shape) == (n, pol_dim), f"{tuple(obs['policy'].shape)}")
    check("obs['critic'] forme", tuple(obs["critic"].shape) == (n, cri_dim), f"{tuple(obs['critic'].shape)}")

    action = torch.zeros(n, 4, device=dev)  # [-1, 1] -> vitesse nulle, hauteur au milieu
    if args_cli.move:
        action[:, 0] = 0.5   # vx = 0.5 m/s
        action[:, 2] = 0.3   # wz = 0.3 rad/s
    hist = [leader.keypoints_w[:, 1].clone()] * 4   # vraies positions passées du keypoint 1 (épaule droite), hist[0] = maintenant
    max_err_state = max_err_trail = max_err_frame = 0.0
    masked_nonzero, hmap_min, hmap_max = 0.0, 1e9, -1e9
    spacings, seen, err_lag, err_now, odom_err, yaw_err = [], [], [], [], [], []

    for _ in range(args_cli.steps):
        with torch.inference_mode():
            obs, _, term, trunc, _ = env.step(action)
            reset = term | trunc
            hist = [leader.keypoints_w[:, 1].clone()] + hist[:-1]
            p, c = obs["policy"], obs["critic"]

            # miettes masquées : keypoints exactement nuls
            trail = p[:, sp["leader_trail"]]
            kp, mask = trail[:, : 12 * K].view(n, K, 4, 3), trail[:, 12 * K :]
            masked_nonzero = max(masked_nonzero, (kp * (1 - mask).view(n, K, 1, 1)).abs().max().item())

            # carte de hauteur dans ses bornes
            hm = c[:, sc["height_map"]]
            hmap_min, hmap_max = min(hmap_min, hm.min().item()), max(hmap_max, hm.max().item())

            # écart entre miettes successives de la vraie trace
            tw, tv = leader.trail_w, leader.trail_valid
            both = tv[:, :-1] & tv[:, 1:]
            if both.any():
                spacings.append((tw[:, :-1] - tw[:, 1:])[..., :2].norm(dim=2)[both])

            if args_cli.exact:
                # perception = vérité (16 premières valeurs : keypoints, cap, vitesse)
                max_err_state = max(max_err_state, (p[:, sp["leader_state"]][:, :16] - c[:, sc["leader_state"]]).abs().max().item())
                # miettes : on compare seulement celles que le robot a vues (la vraie trace a en plus
                # une ligne robot -> leader inventée au reset, que le robot n'a jamais vue)
                tc = c[:, sc["leader_trail"]]
                kp_true, mask_true = tc[:, : 12 * K].view(n, K, 4, 3), tc[:, 12 * K :]
                seen_c = mask > 0.5                                                 # (num_envs, K)
                if seen_c.any():
                    err = (kp[seen_c] - kp_true[seen_c]).abs().max().item()
                    err = max(err, (1.0 - mask_true[seen_c]).abs().max().item())    # vue => vraie miette valide
                    max_err_trail = max(max_err_trail, err)
                # repère recalculé à la main pour le keypoint 1 (épaule droite) : rotation de -yaw autour de z
                q = robot.data.root_quat_w
                yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
                d = leader.keypoints_w[:, 1] - robot.data.root_pos_w
                xb = torch.cos(yaw) * d[:, 0] + torch.sin(yaw) * d[:, 1]
                yb = -torch.sin(yaw) * d[:, 0] + torch.cos(yaw) * d[:, 1]
                manual = torch.stack([xb, yb, d[:, 2]], dim=1)
                max_err_frame = max(max_err_frame, (p[:, sp["leader_state"]][:, 3:6] - manual).abs().max().item())
            else:
                seen.append(perc.seen_mask.mean().item())
                vis = (perc.seen_mask > 0.5) & ~reset
                lags = perc._delay.time_lags.long()
                lagged = torch.stack(hist)[lags, torch.arange(n, device=dev)]   # vrai bassin il y a "lag" pas
                seen_pelvis_w = perc.odom_to_world(perc.seen_kp_o[:, 1])        # (num_envs, 3) où le robot le croit
                if vis.any():
                    err_lag.append((seen_pelvis_w[vis] - lagged[vis])[:, :2].norm(dim=1).mean().item())
                    err_now.append((seen_pelvis_w[vis] - hist[0][vis])[:, :2].norm(dim=1).mean().item())
                odom_err.append(perc.metrics["odom_pos_error"].mean().item())
                yaw_err.append(perc.metrics["odom_yaw_error"].mean().item())

    check("miettes masquées = 0", masked_nonzero == 0.0, f"max |kp| masqué = {masked_nonzero:.2e}")
    check("carte de hauteur dans [-1, 1.5]", -1.0 - 1e-6 <= hmap_min and hmap_max <= 1.5 + 1e-6,
          f"min {hmap_min:.2f}, max {hmap_max:.2f}")
    if spacings:
        s = torch.cat(spacings)
        check("écart entre vraies miettes ~0.2-0.3 m", 0.15 < s.mean().item() < 0.3 and s.max().item() < 0.35,
              f"moy {s.mean():.3f} m, max {s.max():.3f} m")
    if args_cli.exact:
        # 1e-3 : l'odométrie "parfaite" accumule quand même des erreurs d'arrondi float32
        check("perçu = vrai (état)", max_err_state < 1e-3, f"erreur max {max_err_state:.2e}")
        check("perçu = vrai (miettes)", max_err_trail < 1e-3, f"erreur max {max_err_trail:.2e}")
        check("repère robot (calcul à la main)", max_err_frame < 1e-3, f"erreur max {max_err_frame:.2e}")
    else:
        r = sum(seen) / len(seen)
        check("taux de vue ~ 1 - dropout", abs(r - (1 - perc_cfg.dropout_prob)) < 0.02, f"{r:.3f}")
        el, en = sum(err_lag) / len(err_lag), sum(err_now) / len(err_now)
        check("retard visible (erreur vs passé < erreur vs maintenant)", el < en,
              f"vs position retardée {el:.3f} m, vs position actuelle {en:.3f} m")
        check("bruit de position raisonnable (< 0.2 m)", el < 0.2, f"{el:.3f} m")
        oe, ye = max(odom_err), max(yaw_err)
        if args_cli.move:
            check("dérive d'odométrie présente mais raisonnable (1 cm - 1 m)", 0.01 < oe < 1.0, f"max moy {oe:.3f} m")
        else:
            # le robot "immobile" bouge quand même de quelques mm (équilibre) : un peu de dérive est normale
            check("robot immobile : presque pas de dérive en position", oe < 0.05, f"max moy {oe:.3f} m")
        check("dérive de cap < 0.2 rad", ye < 0.2, f"max moy {ye:.3f} rad")

    print("\n===== RÉSULTATS =====")
    for name, ok, info in results:
        print(f"[{'OK ' if ok else 'ÉCHEC'}] {name}  {info}")
    print("=====================")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
