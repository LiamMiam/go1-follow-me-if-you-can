"""Baselines de l'étape 9 : deux suiveurs SCRIPTÉS, avec le même bas niveau et la même perception que l'élève.

Les deux reçoivent exactement ce que perçoit l'élève (Go1-Follow-Debris-Student-Play-v0) : keypoints bruités,
retardés et occultés, miettes dans l'odométrie qui dérive, carte de hauteur masquée là où la caméra ne voit pas,
carte du plafond. Aucune info privilégiée (pas de boussole, pas de vraie position de l'humain, pas de carte complète).
Ils partagent aussi le même réflexe : s'accroupir quand il y a un plafond bas juste devant.

  - ReplayFollower ("rejouer le chemin de l'humain", comme Humans as Path-Finders) : poursuite des miettes perçues.
    Il suppose que le chemin de l'humain est franchissable : il bute sur les rebords, clôtures, fentes et tas.
  - GridPlanner ("planificateur modulaire à seuils fixes", proche de Follow Everything mais en 3D) :
    carte d'élévation accumulée dans l'odométrie, cases bloquées par les seuils mesurés du Go1 (go1_capabilities.py,
    SANS marge), plus court chemin (front d'onde) vers l'humain perçu (position prédite à vitesse constante quand il
    est caché), suivi de ce chemin.

Action : (vx, vy, wz, h) normalisés dans [-1, 1], comme la politique (voir PreTrainedPolicyHeightAction).
"""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F

from .go1_capabilities import GO1_CAPABILITIES as CAP
from .mdp.leader_command import HIPS
from .mdp.leader_observations import local_ceiling_map
from .mdp.trail_utils import odom_to_yaw_frame, rot_xy, world_to_odom, yaw_from_quat

__all__ = ["ReplayFollower", "GridPlanner", "make_baseline", "BASELINES"]

H_STAND = 0.7          # hauteur normalisée -> 0.18 + 0.85 * 0.14 = 0.30 m (marche, comme la mesure des capacités)
H_CROUCH = -1.0        # -> 0.18 m (accroupi, comme la mesure de la barre)
CROUCH_BELOW = 0.45    # m : plafond plus bas que ça juste devant -> s'accroupir
FOLLOW_DIST = 1.2      # m : distance à l'humain où l'on s'arrête
_SQ2 = math.sqrt(2.0)
_NB = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0), (-1, -1, _SQ2), (-1, 1, _SQ2), (1, -1, _SQ2), (1, 1, _SQ2)]


def _steer(target_b: torch.Tensor, vx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Tourner vers target_b (repère de cap du robot), ralentir en tournant. -> vx, wz (num_envs,)"""
    ang = torch.atan2(target_b[:, 1], target_b[:, 0])
    return vx * torch.cos(ang).clamp(min=0.0), (1.5 * ang).clamp(-1.0, 1.0)


class _Base:
    def __init__(self, uenv):
        self.env = uenv
        self.robot = uenv.scene["robot"]
        self.perc = uenv.command_manager.get_term("leader_perception")
        self.sensor = uenv.scene.sensors["height_map"]
        self.n, self.dev = uenv.num_envs, uenv.device
        self.ar = torch.arange(self.n, device=self.dev)

    def reset(self, dones: torch.Tensor):
        """Appelé APRÈS env.step avec les dones de ce pas (les envs finis ont déjà été remis à zéro)."""

    def _yaw(self) -> torch.Tensor:
        return yaw_from_quat(self.robot.data.root_quat_w)

    def _leader_o(self) -> torch.Tensor:
        """Bassin du dernier humain vu, repère odométrie. -> (num_envs, 2)"""
        return self.perc.seen_kp_o[:, HIPS].mean(1)[:, :2]

    def _to_b(self, xy_o: torch.Tensor) -> torch.Tensor:
        """Odométrie -> repère de cap du robot, avec la pose ESTIMÉE. (num_envs, 2) -> (num_envs, 2)"""
        return rot_xy(xy_o - self.perc.est_pos[:, :2], -self.perc.est_yaw)

    def _crouch(self) -> torch.Tensor:
        """Plafond bas (vu) dans la bande devant le robot ? -> (num_envs,) bool"""
        clear = local_ceiling_map(self.env, perception_name="leader_perception")                 # (n, R)
        hits = self.sensor.data.ray_hits_w                                                       # (n, R, 3)
        rel = rot_xy(hits[..., :2] - self.robot.data.root_pos_w[:, None, :2], -self._yaw()[:, None])  # (n, R, 2)
        ahead = torch.isfinite(rel).all(-1) & (rel[..., 0] > -0.3) & (rel[..., 0] < 0.7) & (rel[..., 1].abs() < 0.3)
        return ((clear < CROUCH_BELOW) & ahead).any(dim=1)

    def _action(self, vx: torch.Tensor, wz: torch.Tensor, crouch: torch.Tensor) -> torch.Tensor:
        h = torch.where(crouch, torch.full_like(vx, H_CROUCH), torch.full_like(vx, H_STAND))
        return torch.stack([vx, torch.zeros_like(vx), wz, h], dim=1)                            # (n, 4)


class ReplayFollower(_Base):
    """Poursuite des miettes perçues : vise la miette visible ~0.4 m plus récente que la plus proche."""

    def __call__(self, obs=None) -> torch.Tensor:
        p = self.perc
        z = self.robot.data.root_pos_w[:, 2]
        crumbs = odom_to_yaw_frame(p.crumbs_o, p.est_pos, p.est_yaw, z)[:, :, HIPS].mean(2)[..., :2]  # (n, K, 2)
        m = p.crumbs_mask > 0.5                                                                  # (n, K), 0 = récente
        d = torch.where(m, crumbs.norm(dim=2), torch.full_like(crumbs[..., 0], float("inf")))     # (n, K)
        j = d.argmin(dim=1)                                                                      # (n,) la plus proche
        idx = torch.arange(m.shape[1], device=self.dev).expand_as(m)                             # (n, K)
        t2 = torch.where(m & (idx <= (j - 2).unsqueeze(1)), idx, -1).max(dim=1).values           # 2 miettes plus loin
        t1 = torch.where(m & (idx < j.unsqueeze(1)), idx, -1).max(dim=1).values                  # 1 miette plus loin
        t = torch.where(t2 >= 0, t2, t1)                                                         # (n,)
        leader_b = self._to_b(self._leader_o())                                                  # (n, 2)
        target = crumbs[self.ar, t.clamp(min=0)]                                                 # (n, 2)
        use_leader = (t < 0) | ~m.any(dim=1)
        target = torch.where(use_leader.unsqueeze(1), leader_b, target)
        vx = (0.8 * (leader_b.norm(dim=1) - FOLLOW_DIST)).clamp(0.0, 1.0)
        vx, wz = _steer(target, vx)
        return self._action(vx, wz, self._crouch())


class GridPlanner(_Base):
    """Carte d'élévation perçue + seuils fixes du Go1 + plus court chemin vers l'humain perçu."""

    RES = 0.25                       # m par case (= résolution de la carte de hauteur)
    X0, X1, Y0, Y1 = -2.0, 22.0, -6.0, 6.0   # m, autour du point de départ (le parcours fait ~15 m en +x)

    def __init__(self, uenv, replan_every: int = 5, iters: int = 220, blocked_cost: float = 200.0,
                 near_cost: float = 3.0, lookahead: int = 4, max_predict_s: float = 3.0):
        super().__init__(uenv)
        self.H = int(round((self.X1 - self.X0) / self.RES))
        self.W = int(round((self.Y1 - self.Y0) / self.RES))
        self.replan_every, self.iters, self.lookahead, self.max_predict_s = replan_every, iters, lookahead, max_predict_s
        self.blocked_cost, self.near_cost = blocked_cost, near_cost
        self.step_lim = CAP.max_step_up                                  # 0.20 m
        self.slope_lim = math.tan(math.radians(CAP.max_slope_deg))       # tan 25°
        self.clear_lim = CAP.min_crawl_clearance                         # 0.325 m
        shape = (self.n, self.H, self.W)
        self.zmax = torch.full(shape, -float("inf"), device=self.dev)    # hauteur max vue par case (repère monde, z)
        self.clear = torch.ones(shape, device=self.dev)                  # hauteur libre min vue par case
        self.dist = torch.full(shape, float("inf"), device=self.dev)     # distance (pondérée) jusqu'au but
        self.origin = self.perc.est_pos[:, :2].clone()                   # (n, 2) départ, repère odométrie
        self._count = 0

    def reset(self, dones: torch.Tensor):
        ids = dones.bool().nonzero().flatten()
        if len(ids) == 0:
            return
        self.zmax[ids] = -float("inf")
        self.clear[ids] = 1.0
        self.dist[ids] = float("inf")
        self.origin[ids] = self.perc.est_pos[ids, :2]

    def _cells(self, xy_o: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Odométrie -> indices de case (non bornés). (..., 2) avec origin diffusable -> (...), (...)"""
        return ((xy_o[..., 0] - self.X0) / self.RES).floor().long(), ((xy_o[..., 1] - self.Y0) / self.RES).floor().long()

    def _update_map(self):
        p = self.perc
        hits = self.sensor.data.ray_hits_w                                                       # (n, R, 3)
        ok = torch.isfinite(hits).all(dim=2)
        if p.map_visible is not None:
            ok &= p.map_visible > 0.5                                                            # seulement ce qui est vu
        safe = torch.where(ok.unsqueeze(2), hits, self.robot.data.root_pos_w[:, None, :].expand_as(hits))
        hits_o = world_to_odom(safe, self.robot.data.root_pos_w, self._yaw(), p.est_pos, p.est_yaw)  # (n, R, 3)
        clear = local_ceiling_map(self.env)                                                      # (n, R)
        gi, gj = self._cells(hits_o[..., :2] - self.origin[:, None, :])                          # (n, R)
        ok &= (gi >= 0) & (gi < self.H) & (gj >= 0) & (gj < self.W)
        lin = (self.ar[:, None] * (self.H * self.W) + gi * self.W + gj)[ok]
        self.zmax.view(-1).scatter_reduce_(0, lin, hits_o[..., 2][ok], reduce="amax")
        self.clear.view(-1).scatter_reduce_(0, lin, clear[ok], reduce="amin")

    def _cost(self) -> torch.Tensor:
        """Coût par case : 1 libre ou inconnue, near_cost à côté d'un obstacle, blocked_cost si au-delà des seuils."""
        z = self.zmax
        known = torch.isfinite(z)
        lo = torch.where(known, z, torch.full_like(z, float("inf")))
        min3 = -F.max_pool2d((-lo).unsqueeze(1), 3, 1, 1).squeeze(1)                             # (n, H, W)
        step = known & ((z - min3) > self.step_lim)                                              # marche trop haute
        zn = torch.where(known, z, torch.full_like(z, float("nan")))
        pad = F.pad(zn.unsqueeze(1), (1, 1, 1, 1), value=float("nan")).squeeze(1)
        gx = (pad[:, 2:, 1:-1] - pad[:, :-2, 1:-1]) / (2 * self.RES)
        gy = (pad[:, 1:-1, 2:] - pad[:, 1:-1, :-2]) / (2 * self.RES)
        slope = torch.sqrt(gx ** 2 + gy ** 2) > self.slope_lim                                   # NaN -> False
        blocked = step | (slope & ~step) | (self.clear < self.clear_lim)
        near = F.max_pool2d(blocked.float().unsqueeze(1), 3, 1, 1).squeeze(1) > 0.5
        cost = torch.ones_like(z)
        cost = torch.where(near, torch.full_like(z, self.near_cost), cost)
        return torch.where(blocked, torch.full_like(z, self.blocked_cost), cost)

    def _goal_o(self) -> torch.Tensor:
        """Humain perçu, prédit à vitesse constante quand il est caché (au plus max_predict_s). -> (n, 2)"""
        p = self.perc
        dt = p.time_since_seen.clamp(max=self.max_predict_s).unsqueeze(1)
        return self._leader_o() + p.seen_vel_o[:, :2] * dt

    def _plan(self):
        cost = self._cost()                                                                      # (n, H, W)
        gi, gj = self._cells(self._goal_o() - self.origin)
        gi, gj = gi.clamp(0, self.H - 1), gj.clamp(0, self.W - 1)
        dist = torch.full_like(cost, float("inf"))
        dist[self.ar, gi, gj] = 0.0
        H, W = self.H, self.W
        cpad = F.pad(cost.unsqueeze(1), (1, 1, 1, 1), value=float("inf")).squeeze(1)
        for _ in range(self.iters):
            dpad = F.pad(dist.unsqueeze(1), (1, 1, 1, 1), value=float("inf")).squeeze(1)
            new = dist
            for di, dj, s in _NB:
                nd = dpad[:, 1 + di:1 + di + H, 1 + dj:1 + dj + W]
                nc = cpad[:, 1 + di:1 + di + H, 1 + dj:1 + dj + W]
                new = torch.minimum(new, nd + s * self.RES * 0.5 * (cost + nc))
            dist = new
        self.dist = dist

    def __call__(self, obs=None) -> torch.Tensor:
        self._update_map()
        if self._count % self.replan_every == 0:
            self._plan()
        self._count += 1
        p = self.perc
        ri, rj = self._cells(p.est_pos[:, :2] - self.origin)
        i, j = ri.clamp(0, self.H - 1), rj.clamp(0, self.W - 1)
        here = self.dist[self.ar, i, j]                                                          # (n,) m pondérés
        for _ in range(self.lookahead):                                                          # descente du gradient
            best, bi, bj = self.dist[self.ar, i, j], i, j
            for di, dj, _s in _NB:
                ni, nj = (i + di).clamp(0, self.H - 1), (j + dj).clamp(0, self.W - 1)
                v = self.dist[self.ar, ni, nj]
                better = v < best
                best, bi, bj = torch.where(better, v, best), torch.where(better, ni, bi), torch.where(better, nj, bj)
            i, j = bi, bj
        cell_o = self.origin + torch.stack([self.X0 + (i.float() + 0.5) * self.RES, self.Y0 + (j.float() + 0.5) * self.RES], 1)
        goal_o = self._goal_o()
        no_path = ~torch.isfinite(here) | ((i == ri.clamp(0, self.H - 1)) & (j == rj.clamp(0, self.W - 1)))
        target = self._to_b(torch.where(no_path.unsqueeze(1), goal_o, cell_o))                  # (n, 2)
        path_len = torch.where(torch.isfinite(here), here, self._to_b(goal_o).norm(dim=1))
        vx = (0.8 * (path_len - FOLLOW_DIST)).clamp(0.0, 1.0)
        vx, wz = _steer(target, vx)
        return self._action(vx, wz, self._crouch())


BASELINES = {"replay": ReplayFollower, "planner": GridPlanner}


def make_baseline(name: str, uenv):
    return BASELINES[name](uenv)
