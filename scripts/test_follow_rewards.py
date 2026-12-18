"""Test rapide de l'étape 5, AVANT l'entraînement : récompenses, fins d'épisode, curriculum.

Trois "pilotes" codés à la main remplacent la politique haut niveau :
  - immobile : reste sur place -> doit perdre le leader souvent, récompense de suivi faible ;
  - suiveur  : petit contrôleur proportionnel vers le leader (vérité) -> doit être bien meilleur ;
  - aléatoire : commandes au hasard -> mauvais.
Si "suiveur" n'a pas nettement plus de récompense que les deux autres, les récompenses sont mal réglées.

Exemple :
  python scripts/test_follow_rewards.py --headless
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Test des récompenses du suivi.")
parser.add_argument("--task", type=str, default="Go1-Follow-Leader-v0")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=400, help="pas haut niveau par pilote (0.1 s chacun)")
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
    env = gym.make(args_cli.task, cfg=env_cfg)
    uenv = env.unwrapped
    leader = uenv.command_manager.get_term("leader")
    rm, tm = uenv.reward_manager, uenv.termination_manager
    n, dev = uenv.num_envs, uenv.device
    print("[INFO] récompenses :", rm.active_terms)
    print("[INFO] fins d'épisode :", tm.active_terms)

    def follower() -> torch.Tensor:
        """Contrôleur P sur la vraie position du leader (repère du robot) -> action normalisée [-1, 1]."""
        rel = leader.command                                                   # (num_envs, 3)
        d = rel[:, :2].norm(dim=1)
        ang = torch.atan2(rel[:, 1], rel[:, 0])
        vx = (1.2 * (d - 1.25)).clamp(-0.5, 1.0) * torch.cos(ang).clamp(min=0.0)
        wz = (2.0 * ang).clamp(-1.0, 1.0)
        # plages du bas niveau : vx, vy, wz dans [-1, 1] -> action = commande ; h au milieu -> action 0
        return torch.stack([vx, torch.zeros_like(vx), wz, torch.zeros_like(vx)], dim=1)

    pilots = {
        "immobile": lambda: torch.zeros(n, 4, device=dev),
        "suiveur": follower,
        "aléatoire": lambda: torch.rand(n, 4, device=dev) * 2.0 - 1.0,
    }
    summary = {}
    for name, pilot in pilots.items():
        # reset aussi en inference_mode : les buffers créés pendant les pas (inference_mode)
        # ne peuvent pas être modifiés en dehors (comme RSL-RL, on reste toujours dans ce mode)
        with torch.inference_mode():
            env.reset()
        total = torch.zeros(n, device=dev)
        per_term = {t: 0.0 for t in rm.active_terms}
        ends = {t: 0 for t in tm.active_terms}
        dists = []
        for _ in range(args_cli.steps):
            with torch.inference_mode():
                _, rew, _, _, _ = env.step(pilot())
                total += rew
                for t in rm.active_terms:
                    # valeur pondérée de chaque terme à ce pas (poids x fonction, avant la multiplication par dt)
                    per_term[t] += rm._step_reward[:, rm.active_terms.index(t)].mean().item()
                for t in tm.active_terms:
                    ends[t] += int(tm.get_term(t).sum())
                dists.append(leader.metrics["robot_leader_dist"].mean().item())
        summary[name] = total.mean().item() / args_cli.steps
        print(f"\n=== pilote {name} ===")
        print(f"récompense moyenne par pas : {summary[name]:+.4f}   distance moyenne : {sum(dists) / len(dists):.2f} m")
        print("par terme (poids x fonction, moyenne par pas) :", {t: round(v / args_cli.steps, 4) for t, v in per_term.items()})
        print("fins d'épisode :", ends)
        print(f"niveau de terrain moyen : {uenv.scene.terrain.terrain_levels.float().mean():.2f}")

    ok = summary["suiveur"] > summary["immobile"] and summary["suiveur"] > summary["aléatoire"]
    print("\n===== RÉSULTAT =====")
    print(f"[{'OK ' if ok else 'ÉCHEC'}] le suiveur gagne : " + ", ".join(f"{k}={v:+.4f}" for k, v in summary.items()))
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
