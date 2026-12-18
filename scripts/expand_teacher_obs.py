"""Point 2 : élargir un professeur de 838 à 844 entrées pour le reprendre sur Go1-Follow-Debris-Risk-Teacher-v0.

Les 6 entrées ``risk`` sont ajoutées À LA FIN des groupes policy et critic. On ajoute donc 6 colonnes :
  - premières couches de l'acteur et de la critique : poids nuls (le réseau se comporte d'abord comme avant) ;
  - normalisation des observations : moyenne 0, variance / écart-type 1 ;
  - état d'Adam (exp_avg, exp_avg_sq) : zéros.
Tout tenseur dont la dernière dimension vaut --old_dim est élargi : rien d'autre n'a cette taille ici.

Exemple (pas besoin de lancer Isaac Sim) :
  python scripts/expand_teacher_obs.py
  -> logs/rsl_rl/go1_follow_debris_risk_teacher/2026-12-03_00-00-00_from_teacher_v2/model_1299.pt
"""

import argparse
import os

import torch

parser = argparse.ArgumentParser()
parser.add_argument("--src", default="logs/rsl_rl/go1_follow_debris_teacher/2026-11-19_12-08-14/model_1299.pt")
parser.add_argument("--dst_run", default="logs/rsl_rl/go1_follow_debris_risk_teacher/2026-12-03_00-00-00_from_teacher_v2")
parser.add_argument("--old_dim", type=int, default=838)
parser.add_argument("--extra", type=int, default=6)
args = parser.parse_args()

counts = {"poids": 0, "normalisation": 0, "adam": 0}


def expand(x, key: str, path: str):
    if isinstance(x, dict):
        return {k: expand(v, str(k), f"{path}/{k}") for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(expand(v, key, f"{path}/{i}") for i, v in enumerate(x))
    if not torch.is_tensor(x) or x.dim() == 0 or x.shape[-1] != args.old_dim:
        return x
    k = key.lower()
    fill = 1.0 if ("var" in k or "std" in k) and "exp_avg" not in k else 0.0
    pad = torch.full((*x.shape[:-1], args.extra), fill, dtype=x.dtype, device=x.device)
    kind = "adam" if "exp_avg" in k else ("normalisation" if x.dim() == 1 or x.shape[0] == 1 else "poids")
    counts[kind] += 1
    print(f"  {path}: {tuple(x.shape)} -> +{args.extra} (remplissage {fill:g})")
    return torch.cat([x, pad], dim=-1)


ckpt = torch.load(args.src, map_location="cpu", weights_only=False)
print(f"[INFO] source : {args.src}")
new = expand(ckpt, "", "")
if counts["poids"] < 2:
    raise RuntimeError(f"attendu au moins 2 premières couches de {args.old_dim} entrées (acteur, critique), trouvé {counts}")
os.makedirs(args.dst_run, exist_ok=True)
dst = os.path.join(args.dst_run, os.path.basename(args.src))
torch.save(new, dst)
print(f"[INFO] {counts} -> {dst}")
