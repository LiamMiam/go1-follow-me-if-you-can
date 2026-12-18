"""Réseaux de l'étape 8b : l'élève LSTM et le professeur figé.

Élève :
  observations du robot (n, 1106) -> normalisation -> LSTM 256 -> actions (n, 4)  (vx, vy, wz, h)
                                                               -> aux (n, 16)     vrai état du leader, normalisé
  La tête auxiliaire oblige la mémoire à garder où est l'humain quand la caméra ne le voit plus.
  En déploiement, seule la tête d'actions sert (l'aux peut s'afficher pour déboguer).
Professeur : MLP du PPO (838 -> 4) + son normaliseur, rechargés depuis un model_*.pt de rsl_rl.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from rsl_rl.modules.normalizer import EmpiricalNormalization

__all__ = ["StudentPolicy", "TeacherPolicy"]


def _mlp(inp: int, hidden: list[int], out: int) -> nn.Sequential:
    layers, d = [], inp
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ELU()]
        d = h
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


def _normalize(norm: EmpiricalNormalization, x: torch.Tensor) -> torch.Tensor:
    """Normalise sans mettre à jour les statistiques (mise à jour explicite avec norm.update)."""
    return (x - norm._mean) / (norm._std + norm.eps)


class StudentPolicy(nn.Module):
    def __init__(self, num_obs: int, num_actions: int, num_aux: int, rnn_hidden: int = 256,
                 actor_hidden: list[int] = (256, 128), aux_hidden: list[int] = (128,)):
        super().__init__()
        self.num_obs, self.num_actions, self.num_aux, self.rnn_hidden = num_obs, num_actions, num_aux, rnn_hidden
        self.obs_norm = EmpiricalNormalization([num_obs], until=int(1e8))
        self.aux_norm = EmpiricalNormalization([num_aux], until=int(1e8))
        self.rnn = nn.LSTM(num_obs, rnn_hidden)
        self.actor = _mlp(rnn_hidden, list(actor_hidden), num_actions)
        self.aux_head = _mlp(rnn_hidden, list(aux_hidden), num_aux)
        self.hidden: tuple[torch.Tensor, torch.Tensor] | None = None   # (h, c), chacun (1, n, H)

    # --- mémoire

    def reset_all(self, num_envs: int, device):
        z = torch.zeros(1, num_envs, self.rnn_hidden, device=device)
        self.hidden = (z, z.clone())

    def reset(self, dones: torch.Tensor):
        """Efface la mémoire des robots qui recommencent un épisode. dones (n,)"""
        keep = (~dones.bool()).float().view(1, -1, 1)
        self.hidden = (self.hidden[0] * keep, self.hidden[1] * keep)

    # --- un pas (rollout, déploiement)

    def step(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(n, O) -> actions (n, A), aux normalisé (n, X). Met à jour la mémoire interne."""
        out, self.hidden = self.rnn(_normalize(self.obs_norm, obs).unsqueeze(0), self.hidden)
        z = out.squeeze(0)                                                    # (n, H)
        return self.actor(z), self.aux_head(z)

    def act_inference(self, obs: torch.Tensor) -> torch.Tensor:
        return self.step(obs)[0]

    # --- une séquence (apprentissage, BPTT)

    def unroll(self, obs_seq: torch.Tensor, dones_seq: torch.Tensor,
               hidden0: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """obs (T, n, O), dones (T, n), mémoire au début (1, n, H) x 2 -> actions (T, n, A), aux (T, n, X)."""
        h, c = hidden0
        zs = []
        for t in range(obs_seq.shape[0]):
            out, (h, c) = self.rnn(_normalize(self.obs_norm, obs_seq[t]).unsqueeze(0), (h, c))
            zs.append(out.squeeze(0))
            keep = (1.0 - dones_seq[t]).view(1, -1, 1)                        # mémoire effacée après un reset
            h, c = h * keep, c * keep
        z = torch.stack(zs)                                                   # (T, n, H)
        return self.actor(z), self.aux_head(z)

    def normalize_aux(self, aux: torch.Tensor) -> torch.Tensor:
        return _normalize(self.aux_norm, aux)

    def decode_aux(self, aux_n: torch.Tensor) -> torch.Tensor:
        """Aux normalisé -> vrai état estimé du leader (n, 16), en mètres dans le repère du robot."""
        return aux_n * (self.aux_norm._std + self.aux_norm.eps) + self.aux_norm._mean

    def arch(self) -> dict:
        return {"num_obs": self.num_obs, "num_actions": self.num_actions, "num_aux": self.num_aux,
                "rnn_hidden": self.rnn_hidden,
                "actor_hidden": [m.out_features for m in self.actor if isinstance(m, nn.Linear)][:-1],
                "aux_hidden": [m.out_features for m in self.aux_head if isinstance(m, nn.Linear)][:-1]}

    @staticmethod
    def from_checkpoint(path: str, device) -> "StudentPolicy":
        d = torch.load(path, map_location=device, weights_only=False)
        pol = StudentPolicy(**d["arch"]).to(device)
        pol.load_state_dict(d["student"])
        pol.eval()
        return pol


class TeacherPolicy(nn.Module):
    """Acteur du PPO (moyenne, sans bruit) + normaliseur d'observations, figés. (n, 838) -> (n, 4)"""

    def __init__(self, path: str, device):
        super().__init__()
        d = torch.load(path, map_location=device, weights_only=False)
        sd = {k[len("actor."):]: v for k, v in d["model_state_dict"].items() if k.startswith("actor.")}
        idx = sorted({int(k.split(".")[0]) for k in sd})                      # indices des Linear : 0, 2, 4, 6
        layers = []
        for j, i in enumerate(idx):
            w = sd[f"{i}.weight"]
            layers.append(nn.Linear(w.shape[1], w.shape[0]))
            if j < len(idx) - 1:
                layers.append(nn.ELU())
        self.actor = nn.Sequential(*layers)
        self.actor.load_state_dict(sd)
        self.num_obs = sd[f"{idx[0]}.weight"].shape[1]
        self.num_actions = sd[f"{idx[-1]}.weight"].shape[0]
        self.obs_norm = None
        if "obs_norm_state_dict" in d:
            self.obs_norm = EmpiricalNormalization([self.num_obs])
            self.obs_norm.load_state_dict(d["obs_norm_state_dict"])
        self.to(device)
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if self.obs_norm is not None:
            obs = _normalize(self.obs_norm, obs)
        return self.actor(obs)
