"""Grille de passage du ROBOT dans chaque dalle de débris, et distance du plus court chemin jusqu'à l'arrivée.

Sert à (étapes 8-9) :
  - la boussole du professeur (direction du plus court chemin, info privilégiée) ;
  - une récompense de progrès (la distance géodésique diminue) ;
  - la baseline modulaire A* et le rapport de chemin (chemin du robot / plus court chemin).

Règles, lues dans la même table de scénarios que le terrain (get_layout) :
  - hors des barrières : libre ;
  - dans la bande d'une barrière : bloqué, sauf l'ouverture de détour (toujours passable, la barre éventuelle
    au-dessus est plus haute que la limite d'accroupissement) et le passage de l'obstacle s'il est SUIVABLE ;
  - bords de la dalle bloqués (le leader y reste à 0.2 m) ;
  - obstacles gonflés de ``inflate`` m (demi-largeur du robot, pour ne pas raser les murs).

Distance = longueur du chemin, avec un surcoût près des murs (voir wall_cost) : le chemin passe au milieu des
ouvertures. Ce n'est donc plus exactement des mètres près des murs (au plus x 2.5), mais c'est la même mesure
pour le robot et pour l'humain, donc le retard reste cohérent.

Deux distances jusqu'à l'arrivée :
  - ``dist`` : pour le robot, inf dans les cases bloquées ;
  - ``dist_fill`` : pareil, mais les cases bloquées reçoivent (distance à la case libre la plus "avancée" + sa valeur).
    Sert pour l'HUMAIN quand il est sur un obstacle (rebord, tas) : dès qu'il grimpe, il est compté comme
    déjà de l'autre côté, donc le robot se retrouve "en retard" de toute la longueur du détour.

Zone grise (point 2) : son passage est compté LIBRE dans ``dist`` (optimiste : le robot peut tenter, et le retard
est mesuré comme pour l'humain). ``dist_safe`` / ``dist_safe_fill`` sont les mêmes distances avec le passage gris
FERMÉ (détour obligatoire) : la différence des deux dit au professeur combien coûte le détour.
Sans zone grise, dist_safe = dist.

Tout en numpy, mis en cache sur le disque (~/.cache/isaaclabgo1/debris_nav) : ~25 s la première fois,
instantané ensuite. La clé du cache contient les grilles elles-mêmes : changer les scénarios recalcule tout seul.
"""

from __future__ import annotations

import hashlib
import numpy as np
import os
import torch
from functools import lru_cache
from pathlib import Path

from .scenarios import END_X, START_X, TILE_SIZE, get_layout, tile_center_world

RES = 0.1                    # m par case
WALL_CLEAR = 0.4             # m : en dessous de cette distance à un mur, le chemin coûte plus cher
WALL_WEIGHT = 1.5            # surcoût max contre un mur (x 2.5)
_SQ2 = float(np.sqrt(2.0))
# 8 voisins (di, dj, coût en cases)
_NEIGHBORS = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
              (-1, -1, _SQ2), (-1, 1, _SQ2), (1, -1, _SQ2), (1, 1, _SQ2)]


def grid_shape(res: float = RES) -> tuple[int, int]:
    return int(round(TILE_SIZE[0] / res)), int(round(TILE_SIZE[1] / res))


def cell_centers(res: float = RES) -> tuple[np.ndarray, np.ndarray]:
    """Centres des cases, repère de la dalle centré. -> xs (H,), ys (W,)"""
    H, W = grid_shape(res)
    return -TILE_SIZE[0] / 2 + res * (np.arange(H) + 0.5), -TILE_SIZE[1] / 2 + res * (np.arange(W) + 0.5)


def free_grid(scen, res: float = RES, inflate: float = 0.1, border: float = 0.2, gray_open: bool = True) -> np.ndarray:
    """Cases où le robot peut passer pour un scénario. gray_open=False : passages en zone grise fermés. -> (H, W) bool"""
    xs, ys = cell_centers(res)
    X, Y = np.meshgrid(xs, ys, indexing="ij")                                     # (H, W)
    blocked = np.zeros(X.shape, dtype=bool)
    for c in scen.crossings:
        band = (X >= c.x0) & (X <= c.x0 + c.depth)
        opening = np.abs(Y - c.yd) < c.wd / 2
        if c.followable and (gray_open or not c.gray):
            opening |= np.abs(Y - c.yo) < c.seg_w / 2
        blocked |= band & ~opening
        if c.ret_wall is not None:                                    # chicane du détour (zone grise)
            xa, xb, ya, yb = c.ret_wall
            blocked |= (X >= xa) & (X <= xb) & (Y >= ya) & (Y <= yb)
    blocked |= np.abs(Y) > TILE_SIZE[1] / 2 - border
    blocked |= np.abs(X) > TILE_SIZE[0] / 2 - border
    # gonfler les obstacles (carré de côté 2*inflate)
    k = int(round(inflate / res))
    grown = blocked.copy()
    for di in range(-k, k + 1):
        for dj in range(-k, k + 1):
            grown |= _shift(blocked, di, dj, fill=False)
    return ~grown


def _shift(a: np.ndarray, di: int, dj: int, fill) -> np.ndarray:
    """out[i, j] = a[i + di, j + dj] (fill hors de la grille). Marche aussi sur un lot (..., H, W)."""
    out = np.full_like(a, fill)
    H, W = a.shape[-2:]
    si = slice(max(-di, 0), H - max(di, 0))
    sj = slice(max(-dj, 0), W - max(dj, 0))
    ti = slice(max(di, 0), H - max(-di, 0))
    tj = slice(max(dj, 0), W - max(-dj, 0))
    out[..., si, sj] = a[..., ti, tj]
    return out


def wall_distance(free: np.ndarray, res: float = RES, max_iter: int = 200) -> np.ndarray:
    """Distance (m, 8-connexe) de chaque case à la case bloquée la plus proche. (T, H, W) -> (T, H, W)"""
    d = np.where(free, np.inf, 0.0).astype(np.float32)
    for _ in range(max_iter):
        new = d.copy()
        for di, dj, cost in _NEIGHBORS:
            np.minimum(new, _shift(d, di, dj, np.inf) + cost * res, out=new)
        if np.array_equal(new, d):
            break
        d = new
    return d


def wall_cost(free: np.ndarray, res: float = RES, clear_dist: float = 0.4, weight: float = 1.5) -> np.ndarray:
    """Coût par mètre de chaque case : 1 loin des murs, jusqu'à 1 + weight contre un mur. (T, H, W)

    Le plus court chemin reste ainsi au milieu des ouvertures et ne coupe pas les coins des murs
    (le Go1 fait ~0.65 x 0.3 m : un chemin qui rase un coin fait toucher le tronc).
    """
    d = wall_distance(free, res)
    return (1.0 + weight * np.clip((clear_dist - d) / clear_dist, 0.0, 1.0)).astype(np.float32)


def geodesic_to(
    free: np.ndarray, goal_ij: np.ndarray, res: float = RES, max_iter: int = 2000, cell_cost: np.ndarray | None = None
) -> np.ndarray:
    """Distance du plus court chemin 8-connexe jusqu'au but, pour un lot de grilles.

    free: (T, H, W) bool ; goal_ij: (T, 2) int ; cell_cost: (T, H, W) coût par m (None = 1, distance en m).
    Returns: (T, H, W) float, inf = inatteignable.
    Relaxation en parallèle (Bellman-Ford sur la grille) jusqu'à ce que rien ne change.
    """
    T = free.shape[0]
    w = np.ones(free.shape, dtype=np.float32) if cell_cost is None else cell_cost
    dist = np.full(free.shape, np.inf, dtype=np.float32)
    dist[np.arange(T), goal_ij[:, 0], goal_ij[:, 1]] = 0.0
    for _ in range(max_iter):
        new = dist.copy()
        for di, dj, cost in _NEIGHBORS:
            # pas de raccourci en diagonale entre deux cases bloquées
            if di != 0 and dj != 0:
                corner = _shift(free, di, 0, False) & _shift(free, 0, dj, False)
                cand = np.where(corner, _shift(dist, di, dj, np.inf) + cost * res * 0.5 * (w + _shift(w, di, dj, 1.0)), np.inf)
            else:
                cand = _shift(dist, di, dj, np.inf) + cost * res * 0.5 * (w + _shift(w, di, dj, 1.0))
            np.minimum(new, cand, out=new)
        new[~free] = np.inf
        new[np.arange(T), goal_ij[:, 0], goal_ij[:, 1]] = 0.0
        if np.array_equal(new, dist):
            break
        dist = new
    return dist


def fill_blocked(dist: np.ndarray, free: np.ndarray, res: float = RES, max_iter: int = 2000) -> np.ndarray:
    """Donne une valeur aux cases bloquées : min sur les voisins (valeur + pas). Les cases libres ne bougent pas.

    dist, free: (T, H, W). Returns: (T, H, W) float32 (inf seulement si la dalle n'a aucune case atteignable).
    """
    out = dist.copy()
    for _ in range(max_iter):
        new = out.copy()
        for di, dj, cost in _NEIGHBORS:
            np.minimum(new, _shift(out, di, dj, np.inf) + cost * res, out=new)
        new = np.where(free, dist, new)
        if np.array_equal(new, out):
            break
        out = new
    return out


def to_cell(xy_local: np.ndarray, res: float = RES) -> np.ndarray:
    """xy repère dalle centré -> indices de case (bornés). (..., 2) -> (..., 2) int"""
    H, W = grid_shape(res)
    i = np.clip(np.floor((xy_local[..., 0] + TILE_SIZE[0] / 2) / res), 0, H - 1)
    j = np.clip(np.floor((xy_local[..., 1] + TILE_SIZE[1] / 2) / res), 0, W - 1)
    return np.stack([i, j], axis=-1).astype(np.int64)


CACHE_DIR = Path(os.environ.get("ISAACLABGO1_CACHE", Path.home() / ".cache" / "isaaclabgo1")) / "debris_nav"


def _distances(free: np.ndarray, goal: np.ndarray, res: float) -> tuple[np.ndarray, np.ndarray]:
    """dist et dist_fill pour un lot de grilles. (T, H, W), (T, 2) -> (T, H, W), (T, H, W)"""
    cost = wall_cost(free, res, WALL_CLEAR, WALL_WEIGHT)                          # (T, H, W)
    dist = geodesic_to(free, to_cell(goal, res), res, cell_cost=cost)             # (T, H, W)
    return dist, fill_blocked(dist, free, res)


@lru_cache(maxsize=4)
def build_nav_tables(rows: int, cols: int, seed: int, res: float = RES, inflate: float = 0.1, gray_prob: float = 0.0):
    """Grilles et distances de toutes les dalles.

    Returns: free (R, C, H, W) bool, dist (R, C, H, W) float32, dist_fill (R, C, H, W) float32, goal (R, C, 2) m,
             dist_safe (R, C, H, W) float32, dist_safe_fill (R, C, H, W) float32 (passages gris fermés)
    """
    layout = get_layout(seed, rows, cols, gray_prob)
    scens = [layout[r][c] for r in range(rows) for c in range(cols)]
    free = np.stack([free_grid(s, res, inflate) for s in scens])                  # (T, H, W)
    free_safe = np.stack([free_grid(s, res, inflate, gray_open=False) for s in scens])  # (T, H, W)
    goal = np.array([[END_X, s.end_y] for s in scens], dtype=np.float32)          # (T, 2) repère dalle
    H, W = free.shape[1:]
    key = hashlib.sha1(
        free.tobytes() + free_safe.tobytes() + goal.tobytes() + np.float32([res, WALL_CLEAR, WALL_WEIGHT]).tobytes() + b"v3"
    ).hexdigest()[:16]
    path = CACHE_DIR / f"nav_{rows}x{cols}_s{seed}_{key}.npz"
    dist = dist_fill = None
    try:
        with np.load(path) as f:
            dist, dist_fill, dist_safe, dist_safe_fill = f["dist"], f["dist_fill"], f["dist_safe"], f["dist_safe_fill"]
    except (OSError, KeyError, ValueError):
        pass
    if dist is None:
        dist, dist_fill = _distances(free, goal, res)
        # passages gris fermés : on ne recalcule que les dalles qui en ont
        dist_safe, dist_safe_fill = dist.copy(), dist_fill.copy()
        g = np.flatnonzero((free != free_safe).any(axis=(1, 2)))
        if len(g):
            dist_safe[g], dist_safe_fill[g] = _distances(free_safe[g], goal[g], res)
        try:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, dist=dist, dist_fill=dist_fill, dist_safe=dist_safe, dist_safe_fill=dist_safe_fill)
        except OSError:
            pass                                                                  # pas de cache : on recalculera
    shape = (rows, cols, H, W)
    return (free.reshape(shape), dist.reshape(shape), dist_fill.reshape(shape), goal.reshape(rows, cols, 2),
            dist_safe.reshape(shape), dist_safe_fill.reshape(shape))


def shortest_path(dist: np.ndarray, start_ij: tuple[int, int], max_len: int = 5000) -> np.ndarray:
    """Descend la distance depuis start jusqu'au but. dist: (H, W). -> (L, 2) indices de cases"""
    i, j = start_ij
    path = [(i, j)]
    H, W = dist.shape
    for _ in range(max_len):
        if dist[i, j] == 0.0 or not np.isfinite(dist[i, j]):
            break
        best = (dist[i, j], i, j)
        for di, dj, _ in _NEIGHBORS:
            a, b = i + di, j + dj
            if 0 <= a < H and 0 <= b < W and dist[a, b] < best[0]:
                best = (dist[a, b], a, b)
        if best[1:] == (i, j):
            break
        i, j = best[1], best[2]
        path.append((i, j))
    return np.array(path)


class DebrisNavGrid:
    """Lectures sur GPU de la grille de passage et de la distance géodésique, par env.

    Exemple (étape 8) :
        nav = DebrisNavGrid(rows, cols, seed, device)
        d = nav.geodesic(r, c, robot_xy_w)          # (n,) m jusqu'à l'arrivée par le plus court chemin
        u = nav.direction(r, c, robot_xy_w)         # (n, 2) direction monde du plus court chemin (boussole)
    """

    def __init__(
        self, rows: int, cols: int, seed: int, device: str, res: float = RES, inflate: float = 0.1, gray_prob: float = 0.0
    ):
        free, dist, dist_fill, goal, dist_safe, dist_safe_fill = build_nav_tables(rows, cols, seed, res, inflate, gray_prob)
        self.res = res
        self.H, self.W = free.shape[2:]
        self.free = torch.tensor(free, device=device)                                         # (R, C, H, W)
        # inatteignable -> grande valeur finie (gradients et moyennes restent finis)
        self.dist = torch.tensor(np.where(np.isfinite(dist), dist, 1e3), device=device)        # (R, C, H, W)
        self.dist_fill = torch.tensor(np.where(np.isfinite(dist_fill), dist_fill, 1e3), device=device)  # (R, C, H, W)
        # passages gris fermés (point 2) : coût du détour, boussole "sûre"
        self.dist_safe_fill = torch.tensor(np.where(np.isfinite(dist_safe_fill), dist_safe_fill, 1e3), device=device)
        centers = np.array([[tile_center_world(r, c, rows, cols) for c in range(cols)] for r in range(rows)])
        self.tile_center = torch.tensor(centers, dtype=torch.float32, device=device)           # (R, C, 2)
        self.goal_w = torch.tensor(goal, device=device) + self.tile_center                     # (R, C, 2)
        nb = torch.tensor([(di, dj) for di, dj, _ in _NEIGHBORS], device=device)               # (8, 2)
        self._nb = nb
        self._nb_dir = nb.float() / nb.float().norm(dim=1, keepdim=True)                      # (8, 2)

    def _cell(self, r: torch.Tensor, c: torch.Tensor, xy_w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """xy monde -> indices de case dans la dalle (r, c). (n,), (n,), (n, 2) -> (n,), (n,)"""
        local = xy_w - self.tile_center[r, c]
        i = ((local[:, 0] + TILE_SIZE[0] / 2) / self.res).floor().long().clamp(0, self.H - 1)
        j = ((local[:, 1] + TILE_SIZE[1] / 2) / self.res).floor().long().clamp(0, self.W - 1)
        return i, j

    def geodesic_safe(self, r: torch.Tensor, c: torch.Tensor, xy_w: torch.Tensor) -> torch.Tensor:
        """Comme geodesic, mais passages gris fermés (détour obligatoire). -> (n,)"""
        i, j = self._cell(r, c, xy_w)
        return self.dist_safe_fill[r, c, i, j]

    def geodesic(self, r: torch.Tensor, c: torch.Tensor, xy_w: torch.Tensor, filled: bool = True) -> torch.Tensor:
        """Distance du plus court chemin jusqu'à l'arrivée (m). -> (n,)

        filled=True : définie aussi dans les cases bloquées (humain sur un obstacle, robot qui frotte un mur).
        filled=False : 1e3 dans les cases bloquées.
        """
        i, j = self._cell(r, c, xy_w)
        return (self.dist_fill if filled else self.dist)[r, c, i, j]

    def is_free(self, r: torch.Tensor, c: torch.Tensor, xy_w: torch.Tensor) -> torch.Tensor:
        """Le robot peut-il être là ? -> (n,) bool"""
        i, j = self._cell(r, c, xy_w)
        return self.free[r, c, i, j]

    def _descend(self, r, c, i, j, table=None):
        """Un pas vers l'arrivée : voisin de plus petite distance (on reste sur place à l'arrivée). -> i, j, best (n,)"""
        table = self.dist_fill if table is None else table                                     # (R, C, H, W)
        ni = (i.unsqueeze(1) + self._nb[:, 0]).clamp(0, self.H - 1)                           # (n, 8)
        nj = (j.unsqueeze(1) + self._nb[:, 1]).clamp(0, self.W - 1)
        d_nb = table[r.unsqueeze(1), c.unsqueeze(1), ni, nj]                                   # (n, 8)
        best = d_nb.argmin(dim=1)                                                              # (n,)
        better = d_nb.gather(1, best.unsqueeze(1)).squeeze(1) < table[r, c, i, j]
        i = torch.where(better, ni.gather(1, best.unsqueeze(1)).squeeze(1), i)
        j = torch.where(better, nj.gather(1, best.unsqueeze(1)).squeeze(1), j)
        return i, j, best, better

    def direction(self, r: torch.Tensor, c: torch.Tensor, xy_w: torch.Tensor) -> torch.Tensor:
        """Direction monde (unitaire) vers le voisin le plus proche de l'arrivée. -> (n, 2), 0 à l'arrivée"""
        i, j = self._cell(r, c, xy_w)
        _, _, best, better = self._descend(r, c, i, j)
        return self._nb_dir[best] * better.float().unsqueeze(1)

    def lookahead(self, r: torch.Tensor, c: torch.Tensor, xy_w: torch.Tensor, steps: int = 10, safe: bool = False) -> torch.Tensor:
        """Point monde atteint en descendant ``steps`` cases du plus court chemin (~steps x 0.1-0.14 m). -> (n, 2)

        safe=True : chemin avec les passages gris fermés (boussole du détour, point 2).
        """
        table = self.dist_safe_fill if safe else self.dist_fill
        i, j = self._cell(r, c, xy_w)
        for _ in range(steps):
            i, j, _, _ = self._descend(r, c, i, j, table)
        local = torch.stack([(i.float() + 0.5) * self.res - TILE_SIZE[0] / 2, (j.float() + 0.5) * self.res - TILE_SIZE[1] / 2], 1)
        return local + self.tile_center[r, c]
