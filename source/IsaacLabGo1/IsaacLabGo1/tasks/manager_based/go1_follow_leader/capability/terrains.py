"""Terrain de test des capacités du Go1 : une dalle = UN obstacle d'UNE taille donnée.

Chaque dalle fait 8 m (x) x 3 m (y). Le robot part à x = -2.5 m (centre de la dalle = 0),
l'obstacle commence à x = 0, et le test est réussi si le robot atteint x = +2.5 m sans tomber.

Quatre tests :
  - step_up         : marche à monter de hauteur H (dans le mesh du terrain : le height scan la voit) ;
  - slope_deg       : rampe de 2 m d'angle a, puis plateau (dans le mesh du terrain) ;
  - crawl_clearance : barre (dalle de 0.5 m de profondeur) dont le DESSOUS est à C du sol ;
  - gap_width       : couloir de 1 m de long et de largeur W entre deux murs.
Barres et murs sont des objets à part (pas dans le mesh) : le RayCaster d'Isaac Lab 2.1 ne lit
qu'un mesh, et une barre au-dessus du robot fausserait le height scan (rayons tirés d'en haut).

Le générateur d'Isaac Lab place la dalle i dans la colonne i (proportions égales, curriculum=True,
une seule rangée) : on connaît donc la position monde de chaque dalle et de ses objets.
"""

from __future__ import annotations

import numpy as np
import trimesh
from collections.abc import Callable
from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.terrains import SubTerrainBaseCfg, TerrainGeneratorCfg
from isaaclab.utils import configclass

# --- géométrie commune (repère de la dalle, centré)
TILE_SIZE = (8.0, 3.0)    # m (x, y)
START_X = -2.5            # m, départ du robot
GOAL_X = 2.5              # m, ligne d'arrivée
RAMP_LENGTH = 2.0         # m
BAR_DEPTH = 0.5           # m, profondeur de la barre (le long de x)
BAR_THICKNESS = 0.10      # m
GAP_LENGTH = 1.0          # m, longueur du couloir
WALL_HEIGHT = 1.0         # m

# --- valeurs testées (une dalle par valeur)
TESTS: dict[str, np.ndarray] = {
    "step_up": np.arange(0.05, 0.401, 0.025),          # m
    "slope_deg": np.arange(0.0, 35.01, 2.5),           # degrés
    "crawl_clearance": np.arange(0.15, 0.401, 0.025),  # m
    "gap_width": np.arange(0.20, 0.601, 0.025),        # m
}
# pour ces tests, c'est une PETITE valeur qui est difficile
HARDER_WHEN_SMALLER = ("crawl_clearance", "gap_width")

# liste ordonnée des dalles : (test, valeur) ; l'indice = la colonne du terrain
TILES: list[tuple[str, float]] = [(t, round(float(v), 4)) for t, vals in TESTS.items() for v in vals]


def _box(center: tuple[float, float, float], size: tuple[float, float, float]) -> trimesh.Trimesh:
    """Boîte trimesh centrée en ``center`` (repère de la dalle centré)."""
    tf = np.eye(4)
    tf[:3, 3] = center
    return trimesh.creation.box(extents=size, transform=tf)


def capability_tile(difficulty: float, cfg: CapabilityTileCfg) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """Mesh du SOL d'une dalle de test (la difficulté est ignorée : la taille vient de cfg.value).

    Returns:
        meshes (repère [0, sx] x [0, sy] attendu par Isaac Lab), origine = point de départ du robot.
    """
    sx, sy = cfg.size
    half = sx / 2.0
    meshes = []
    # sol avant l'obstacle (dessus à z = 0, épaisseur 1 m)
    meshes.append(_box(((-half + 0.0) / 2.0, 0.0, -0.5), (half, sy, 1.0)))
    if cfg.test == "step_up":
        h = cfg.value
        meshes.append(_box((half / 2.0, 0.0, (h - 1.0) / 2.0), (half, sy, 1.0 + h)))           # plateau à h
    elif cfg.test == "slope_deg":
        h = RAMP_LENGTH * np.tan(np.deg2rad(cfg.value))
        L, y = RAMP_LENGTH, sy / 2.0
        pts = np.array([[0, -y, -1], [0, y, -1], [L, -y, -1], [L, y, -1], [0, -y, 0], [0, y, 0], [L, -y, h], [L, y, h]])
        meshes.append(trimesh.convex.convex_hull(pts))                                          # rampe
        meshes.append(_box(((L + half) / 2.0, 0.0, (h - 1.0) / 2.0), (half - L, sy, 1.0 + h)))  # plateau
    else:
        # barre et couloir : sol plat, les obstacles sont des objets à part (voir obstacle_boxes)
        meshes.append(_box((half / 2.0, 0.0, -0.5), (half, sy, 1.0)))
    # repère centré -> repère [0, sx] x [0, sy]
    shift = np.eye(4)
    shift[:2, 3] = sx / 2.0, sy / 2.0
    for m in meshes:
        m.apply_transform(shift)
    origin = np.array([sx / 2.0 + START_X, sy / 2.0, 0.0])
    return meshes, origin


@configclass
class CapabilityTileCfg(SubTerrainBaseCfg):
    """Une dalle de test."""

    function = capability_tile
    test: str = MISSING      # clé de TESTS
    value: float = MISSING   # taille de l'obstacle (m ou degrés)


def make_capability_terrain_cfg() -> TerrainGeneratorCfg:
    """Générateur : 1 rangée, une colonne par dalle de TILES, dans l'ordre."""
    sub = {f"{i:03d}_{t}_{v:.3f}": CapabilityTileCfg(proportion=1.0, test=t, value=v) for i, (t, v) in enumerate(TILES)}
    return TerrainGeneratorCfg(
        seed=0,
        size=TILE_SIZE,
        border_width=3.0,
        num_rows=1,
        num_cols=len(TILES),
        horizontal_scale=0.1,
        vertical_scale=0.005,
        slope_threshold=0.75,
        use_cache=False,
        curriculum=True,          # dalle i -> colonne i (pas de tirage aléatoire)
        sub_terrains=sub,
    )


def tile_center_world(col: int) -> tuple[float, float]:
    """Centre monde de la dalle de la colonne ``col`` (même calcul que TerrainGenerator, 1 rangée)."""
    sx, sy = TILE_SIZE
    return 0.0, (col + 0.5) * sy - sy * len(TILES) / 2.0


def obstacle_boxes() -> list[tuple[tuple[float, float, float], tuple[float, float, float]]]:
    """Barres et murs, en repère MONDE : liste de (centre, taille)."""
    boxes = []
    sy = TILE_SIZE[1]
    for col, (test, v) in enumerate(TILES):
        cx, cy = tile_center_world(col)
        if test == "crawl_clearance":
            boxes.append(((cx + BAR_DEPTH / 2.0, cy, v + BAR_THICKNESS / 2.0), (BAR_DEPTH, sy, BAR_THICKNESS)))
        elif test == "gap_width":
            w = sy / 2.0 - v / 2.0                          # largeur de chaque mur
            for side in (-1.0, 1.0):
                y = cy + side * (v / 2.0 + w / 2.0)
                boxes.append(((cx + GAP_LENGTH / 2.0, y, WALL_HEIGHT / 2.0), (GAP_LENGTH, w, WALL_HEIGHT)))
    return boxes


# --- spawner : des boîtes statiques (collision, pas de corps rigide = immobiles)


def spawn_static_boxes(prim_path: str, cfg: StaticBoxesCfg, translation=None, orientation=None):
    """Crée un Xform ``prim_path`` avec une boîte statique par entrée de ``cfg.boxes``."""
    import isaacsim.core.utils.prims as prim_utils

    prim_utils.create_prim(prim_path, "Xform")
    for i, (center, size) in enumerate(cfg.boxes):
        box_cfg = sim_utils.CuboidCfg(
            size=size,
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=cfg.color),
        )
        box_cfg.func(f"{prim_path}/box_{i:03d}", box_cfg, translation=center)
    return prim_utils.get_prim_at_path(prim_path)


@configclass
class StaticBoxesCfg(sim_utils.SpawnerCfg):
    """Boîtes statiques placées en repère monde."""

    func: Callable = spawn_static_boxes
    boxes: list = []                                    # [((cx, cy, cz), (sx, sy, sz)), ...]
    color: tuple[float, float, float] = (0.55, 0.55, 0.6)
