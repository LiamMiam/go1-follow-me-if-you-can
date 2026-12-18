"""Scénarios de "débris" : tirage des parcours, géométrie et trajet du leader.

Une dalle (18 m x 8 m, repère centré, x vers l'avant) = un parcours avec 2 franchissements.
Chaque franchissement est une "barrière" en travers de la dalle (bande x dans [x0, x0 + depth]) avec :
  - le passage de l'obstacle (largeur seg_w, centré en yo) : c'est là que passe l'humain ;
  - une ouverture de détour (largeur wd, centrée en yd), parfois sous une barre basse (accroupi) ;
  - des murs (1.2-1.8 m) partout ailleurs : ils bloquent le passage ET la vue.

Les tailles viennent de go1_capabilities.py, avec la marge de sécurité (20 %) :
  suivable     : nettement plus facile que la limite du robot -> il peut imiter l'humain ;
  non suivable : nettement plus dur -> détour obligatoire.

Point 2 (décider près des limites), seulement si gray_prob > 0 : une partie des franchissements est en ZONE GRISE,
taille entre "réussit presque toujours" et "échoue presque toujours" (courbes mesurées, capability_curves.py).
L'humain passe par l'obstacle ; le robot peut tenter (et peut-être échouer) ou prendre le détour.
Avec gray_prob = 0 (défaut), les scénarios sont exactement ceux de l'étape 8.

Tout est tiré une fois, de façon déterministe (graine), par get_layout(seed, rows, cols) :
le terrain, les objets en hauteur et le trajet du leader lisent la même table.
"""

from __future__ import annotations

import math
import numpy as np
from dataclasses import dataclass, field
from functools import lru_cache

from ..capability_curves import success_prob
from ..go1_capabilities import GO1_CAPABILITIES as CAP

# --- géométrie de la dalle (repère centré)
TILE_SIZE = (18.0, 8.0)       # m (x, y)
START_X = -7.5                # départ du robot (le leader part 1.2 m devant)
END_X = 7.5                   # dernier waypoint du leader
CROSSING_X0 = (-4.5, 1.5)     # début (x0) des deux barrières
MAX_DEPTH = 2.5               # profondeur max d'une barrière (m)
Y_LIMIT = 3.7                 # |y| max utilisable (0.3 m de marge au bord de la dalle)
SEG_W = 1.2                   # largeur du passage de l'obstacle (m), sauf fentes

FOLLOWABLE_KINDS = ("step", "rubble", "ramp", "bar", "gap_wide")
NON_FOLLOWABLE_KINDS = ("ledge", "fence", "gap_narrow", "pile")

# --- plages tirées des capacités (m = marge)
_M = CAP.safety_margin
RANGES = {
    # suivables : (facile, près de la limite)
    "step": (0.05, CAP.max_step_up * (1 - _M)),                    # hauteur (m)
    "rubble": (0.03, min(0.12, CAP.max_step_up * (1 - _M))),       # hauteur max des gravats (m)
    "ramp": (8.0, CAP.max_slope_deg * (1 - _M)),                   # angle (deg)
    "bar": (0.90, CAP.min_crawl_clearance * (1 + _M)),             # hauteur libre (m)
    "gap_wide": (0.90, CAP.min_gap_width * (1 + _M)),              # largeur (m)
    # non suivables : (clairement impossible, près de la limite)
    "ledge": (0.80, CAP.max_step_up * (1 + _M)),                   # hauteur (m), l'humain grimpe
    "fence": (0.70, max(0.30, CAP.max_step_up * (1 + _M))),        # hauteur (m), l'humain enjambe
    "gap_narrow": (0.20, CAP.min_gap_width * (1 - _M)),            # largeur (m), l'humain passe de profil
    "pile": (45.0, CAP.max_slope_deg * (1 + _M)),                  # angle (deg), l'humain escalade
}
DETOUR_BAR_RANGE = (CAP.min_crawl_clearance * (1 + _M), 0.50)      # barre au-dessus du détour (accroupi)
DETOUR_BAR_DEPTH = 1.0                                             # m, longueur max de la barre du détour (étape 9)

# zone grise (point 2) : tailles autour de la limite, de ~95 % à ~0 % de réussite (voir capability_curves.py)
GRAY_RANGES = {
    "step": (0.195, 0.23),          # hauteur (m) : 94 % à 0.2, 3 % à 0.225
    "bar": (0.33, 0.27),            # hauteur libre (m) : 100 % à 0.325, 19 % à 0.275
    "gap_wide": (0.41, 0.31),       # largeur (m) : 100 % à 0.4, 22 % à 0.325
}
GRAY_KINDS = tuple(GRAY_RANGES)
# Géométrie de la zone grise = celle de la MESURE (capability/terrains.py), sinon p ne veut plus rien dire
# (essai du 3 déc : barres de 0.6-1.2 m -> 7 % de réussite à p ~ 1). Pas de pente : la mesure est une rampe de 2 m
# suivie d'un plateau, les bosses des scénarios (montée + descente courtes) sont bien plus faciles.
GRAY_BAR_DEPTH = 0.5        # = BAR_DEPTH de la mesure
GRAY_GAP_LENGTH = 1.0       # = GAP_LENGTH de la mesure
# Chicane du détour (zone grise) : un mur de retour derrière la bande, côté détour, oblige le robot qui a pris le
# détour à revenir vers le passage de l'humain dans un couloir de RET_CHANNEL m. Sans elle le détour coûte ~1 m
# (préparé dès le départ) et contourner est toujours le meilleur choix.
RET_CHANNEL = 1.2           # m, largeur (en x) du couloir de retour
RET_THICK = 0.2             # m, épaisseur du mur de retour


@dataclass
class Box:
    """Boîte alignée sur les axes, repère de la dalle centré."""

    center: tuple[float, float, float]
    size: tuple[float, float, float]


@dataclass
class Crossing:
    kind: str
    followable: bool
    value: float          # taille principale (m ou deg, voir RANGES)
    x0: float             # début de la bande
    depth: float          # profondeur de la bande (m)
    yo: float             # centre du passage de l'obstacle
    seg_w: float          # largeur du passage de l'obstacle
    yd: float             # centre de l'ouverture de détour
    wd: float             # largeur de l'ouverture de détour
    detour_bar: float | None  # hauteur libre de la barre au-dessus du détour (None = pas de barre)
    wall_h: float         # hauteur des murs
    ground: list[Box] = field(default_factory=list)       # boîtes du mesh du terrain (raycast)
    ramps: list[np.ndarray] = field(default_factory=list)  # nuages de points convexes (rampes, tas)
    overhead: list[Box] = field(default_factory=list)     # boîtes en hauteur (hors raycast)
    gray: bool = False        # zone grise (point 2) : l'humain passe, le robot réussit avec la probabilité p_success
    p_success: float = 1.0    # probabilité mesurée de franchir l'obstacle (1 si suivable, 0 si non suivable)
    ret_wall: tuple[float, float, float, float] | None = None  # mur de retour (x_min, x_max, y_min, y_max), zone grise


@dataclass
class Scenario:
    crossings: list[Crossing]
    waypoints: np.ndarray   # (M, 4) : x, y, lent (0/1), de profil (0/1) ; propriétés du segment qui MÈNE au waypoint
    end_y: float


def _lerp(a: float, b: float, u: float) -> float:
    return a + (b - a) * u


def _hump(x0: float, y0: float, y1: float, h: float, ramp_len: float, top: float) -> np.ndarray:
    """Points d'une bosse (montée, plat, descente) entre y0 et y1 : enveloppe convexe. -> (12, 3)"""
    xs = [(x0, 0.0), (x0 + ramp_len, h), (x0 + ramp_len + top, h), (x0 + 2 * ramp_len + top, 0.0)]
    pts = [(x, y, z) for x, z in xs for y in (y0, y1)] + [(x, y, -0.01) for x, _ in xs for y in (y0, y1)]
    return np.array(pts)


def _sample_crossing(rng: np.random.Generator, x0: float, d: float, gray_prob: float = 0.0) -> Crossing:
    """Un franchissement. d = difficulté dans [0, 1] (rangée du curriculum). gray_prob : part de zone grise (point 2)."""
    # tirage supplémentaire seulement si gray_prob > 0 : sinon les scénarios de l'étape 8 ne changent pas
    gray = gray_prob > 0.0 and rng.uniform() < gray_prob * (0.3 + 0.7 * d)
    if gray:
        followable = True                                    # l'humain passe par l'obstacle
        kind = rng.choice(GRAY_KINDS)
        value = float(rng.uniform(*sorted(GRAY_RANGES[kind])))
    else:
        followable = rng.uniform() >= 0.3 + 0.4 * d
        kind = rng.choice(FOLLOWABLE_KINDS if followable else NON_FOLLOWABLE_KINDS)
        # taille : à faible difficulté on reste loin de la limite, à haute difficulté on s'en approche
        easy, near = RANGES[kind]
        value = _lerp(easy, near, rng.uniform(0.0, 0.3 + 0.7 * d))
    yo = rng.uniform(-1.5, 1.5)
    seg_w = value if kind in ("gap_wide", "gap_narrow") else SEG_W
    wall_h = rng.uniform(1.2, 1.8)
    ground, ramps, overhead = [], [], []
    y0, y1 = yo - seg_w / 2, yo + seg_w / 2

    if kind == "step":
        depth = rng.uniform(0.8, 1.2)
        ground.append(Box((x0 + depth / 2, yo, value / 2), (depth, seg_w, value)))
    elif kind == "rubble":
        depth = 1.0
        for _ in range(rng.integers(6, 11)):
            s = rng.uniform(0.2, 0.4, size=2)
            h = rng.uniform(0.02, value)
            cx = rng.uniform(x0 - 0.3 + s[0] / 2, x0 + depth + 0.3 - s[0] / 2)
            cy = rng.uniform(y0 + s[1] / 2, y1 - s[1] / 2)
            ground.append(Box((cx, cy, h / 2), (s[0], s[1], h)))
    elif kind == "ramp":
        a = math.radians(value)
        h_max = min(0.4, math.tan(a) * 0.8)              # bosse de 2 m max
        h = rng.uniform(0.5 * h_max, h_max)
        L = h / math.tan(a)
        depth = 2 * L + 0.4
        ramps.append(_hump(x0, y0, y1, h, L, 0.4))
    elif kind == "bar":
        depth = GRAY_BAR_DEPTH if gray else rng.uniform(0.6, 1.2)
        overhead.append(Box((x0 + depth / 2, yo, value + 0.05), (depth, seg_w, 0.1)))
    elif kind in ("gap_wide", "gap_narrow"):
        depth = GRAY_GAP_LENGTH if gray else rng.uniform(0.4, 0.8)     # le passage est libre : les murs autour font la fente
    elif kind == "ledge":
        depth = rng.uniform(0.6, 1.0)
        ground.append(Box((x0 + depth / 2, yo, value / 2), (depth, seg_w, value)))
    elif kind == "fence":
        depth = 0.3
        ground.append(Box((x0 + depth / 2, yo, value / 2), (0.1, seg_w, value)))
    elif kind == "pile":
        a = math.radians(value)
        h = rng.uniform(0.5, max(0.5, min(0.9, math.tan(a) * 1.1)))
        L = h / math.tan(a)
        depth = 2 * L + 0.3
        ramps.append(_hump(x0, y0, y1, h, L, 0.3))
    else:
        raise ValueError(kind)
    depth = min(depth, MAX_DEPTH)

    # ouverture de détour : 1.6 à 3.5 m à côté du passage (plus loin quand c'est difficile)
    wd = rng.uniform(0.9, 1.4)
    off = rng.uniform(_lerp(1.6, 2.6, d), _lerp(2.4, 3.5, d))
    min_off = seg_w / 2 + wd / 2 + 0.3                            # au moins 0.3 m de mur entre les deux
    # côtés possibles : l'ouverture doit rester dans la dalle (|yd| + wd/2 <= Y_LIMIT)
    sides = [(s, Y_LIMIT - wd / 2 - s * yo) for s in (1.0, -1.0)]  # (signe, décalage max de ce côté)
    sides = [(s, m) for s, m in sides if m >= min_off]
    s, max_off = sides[rng.integers(len(sides))]
    if gray:
        # zone grise : détour du côté le plus large, à une distance tirée sur TOUTE la plage (~1 à 7.5 m de chemin en
        # plus). Sinon le détour est presque gratuit et "toujours contourner" est la meilleure politique
        # (essai du 3 déc : 93 % de détours directs quel que soit p).
        s, max_off = max(sides, key=lambda t: t[1])
        off = rng.uniform(min_off, max_off)
    yd = yo + s * float(np.clip(off, min_off, max_off))
    detour_bar = rng.uniform(*DETOUR_BAR_RANGE) if rng.uniform() < 0.3 * d else None
    if detour_bar is not None:
        # barre courte (au plus DETOUR_BAR_DEPTH, centrée) : comme la barre de la mesure des capacités (0.5 m), pas un tunnel
        overhead.append(Box((x0 + depth / 2, yd, detour_bar + 0.05), (min(depth, DETOUR_BAR_DEPTH), wd, 0.1)))

    # murs : tout le reste de la bande, entre -4 et 4 m
    holes = sorted([(y0, y1), (yd - wd / 2, yd + wd / 2)])
    edges = [-TILE_SIZE[1] / 2] + [e for h in holes for e in h] + [TILE_SIZE[1] / 2]
    for a, b in zip(edges[0::2], edges[1::2]):
        if b - a > 0.02:
            ground.append(Box((x0 + depth / 2, (a + b) / 2, wall_h / 2), (depth, b - a, wall_h)))

    ret_wall = None
    if gray:
        # mur de retour : du bord de la dalle côté détour jusqu'à 0.3 m du passage de l'humain (qui reste libre)
        sd = 1.0 if yd > yo else -1.0
        xa = x0 + depth + RET_CHANNEL
        ya, yb = sorted((yo + sd * (seg_w / 2 + 0.3), sd * TILE_SIZE[1] / 2))
        ret_wall = (xa, xa + RET_THICK, ya, yb)
        ground.append(Box((xa + RET_THICK / 2, (ya + yb) / 2, wall_h / 2), (RET_THICK, yb - ya, wall_h)))

    p = success_prob(str(kind), value) if gray else (1.0 if followable else 0.0)
    return Crossing(str(kind), bool(followable), float(value), x0, depth, yo, seg_w, yd, wd, detour_bar, wall_h,
                    ground, ramps, overhead, bool(gray), float(p), ret_wall)


def _waypoints(crossings: list[Crossing], end_y: float) -> np.ndarray:
    """Trajet du leader : approche, entrée (lent), sortie (lent, de profil dans une fente), dégagement. -> (9, 4)"""
    wps = []
    for c in crossings:
        side = 1.0 if c.kind == "gap_narrow" or (c.gray and c.kind == "gap_wide") else 0.0
        # zone grise : l'humain ne ralentit pas (obstacle facile pour lui) -> un long détour peut faire perdre l'humain
        slow = 0.0 if c.gray else 1.0
        wps += [
            (c.x0 - 1.0, c.yo, 0.0, 0.0),
            (c.x0 - 0.3, c.yo, slow, 0.0),
            (c.x0 + c.depth + 0.3, c.yo, slow, side),
            # zone grise : dégagement au-delà du mur de retour
            (c.x0 + c.depth + (RET_CHANNEL + RET_THICK + 0.5 if c.gray else 1.0), c.yo, 0.0, 0.0),
        ]
    wps.append((END_X, end_y, 0.0, 0.0))
    return np.array(wps, dtype=np.float32)


@lru_cache(maxsize=8)
def get_layout(seed: int, rows: int, cols: int, gray_prob: float = 0.0) -> tuple[tuple[Scenario, ...], ...]:
    """Table [rangée][colonne] des scénarios. La rangée fixe la difficulté (curriculum).

    gray_prob : part des franchissements en zone grise à la difficulté max (point 2) ; 0 = scénarios de l'étape 8.
    """
    out = []
    for r in range(rows):
        d = r / max(rows - 1, 1)
        row = []
        for c in range(cols):
            rng = np.random.default_rng([seed, r, c])
            crossings = [_sample_crossing(rng, x0, d, gray_prob) for x0 in CROSSING_X0]
            end_y = float(rng.uniform(-2.0, 2.0))
            row.append(Scenario(crossings, _waypoints(crossings, end_y), end_y))
        out.append(tuple(row))
    return tuple(out)


def tile_center_world(row: int, col: int, rows: int, cols: int) -> tuple[float, float]:
    """Centre monde d'une dalle (même calcul que TerrainGenerator)."""
    sx, sy = TILE_SIZE
    return (row + 0.5) * sx - sx * rows / 2.0, (col + 0.5) * sy - sy * cols / 2.0
