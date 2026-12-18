"""Terrain de débris : mesh du sol (murs, marches, rebords, tas...) + objets en hauteur séparés.

Le générateur d'Isaac Lab (curriculum=True) donne à la colonne c la sous-config c, et à la rangée r
une difficulté dans [r/R, (r+1)/R[ : on retrouve donc (r, c) et on lit le scénario dans get_layout.
"""

from __future__ import annotations

import numpy as np
import trimesh
from dataclasses import MISSING

from isaaclab.terrains import SubTerrainBaseCfg, TerrainGeneratorCfg
from isaaclab.utils import configclass

from .scenarios import TILE_SIZE, START_X, get_layout, tile_center_world

DEBRIS_SEED = 0


def _box_mesh(center, size) -> trimesh.Trimesh:
    tf = np.eye(4)
    tf[:3, 3] = center
    return trimesh.creation.box(extents=size, transform=tf)


def debris_tile(difficulty: float, cfg: DebrisTileCfg) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """Mesh du sol d'une dalle de débris. Returns: meshes (repère [0, sx] x [0, sy]), origine = départ du robot."""
    row = min(int(difficulty * cfg.rows), cfg.rows - 1)
    scen = get_layout(cfg.layout_seed, cfg.rows, cfg.cols, cfg.gray_prob)[row][cfg.col]
    sx, sy = cfg.size
    meshes = [_box_mesh((0.0, 0.0, -0.5), (sx, sy, 1.0))]               # sol, dessus à z = 0
    for c in scen.crossings:
        meshes += [_box_mesh(b.center, b.size) for b in c.ground]
        meshes += [trimesh.convex.convex_hull(p) for p in c.ramps]
    shift = np.eye(4)
    shift[:2, 3] = sx / 2.0, sy / 2.0
    for m in meshes:
        m.apply_transform(shift)
    return meshes, np.array([sx / 2.0 + START_X, sy / 2.0, 0.0])


@configclass
class DebrisTileCfg(SubTerrainBaseCfg):
    function = debris_tile
    col: int = MISSING
    rows: int = MISSING
    cols: int = MISSING
    layout_seed: int = DEBRIS_SEED
    gray_prob: float = 0.0          # zone grise (point 2), voir scenarios.get_layout


def make_debris_terrain_cfg(rows: int, cols: int, seed: int = DEBRIS_SEED, gray_prob: float = 0.0) -> TerrainGeneratorCfg:
    """rows rangées (difficulté croissante) x cols colonnes (scénarios différents)."""
    sub = {
        f"debris_{c:03d}": DebrisTileCfg(proportion=1.0, col=c, rows=rows, cols=cols, layout_seed=seed, gray_prob=gray_prob)
        for c in range(cols)
    }
    return TerrainGeneratorCfg(
        seed=seed,
        size=TILE_SIZE,
        border_width=3.0,
        num_rows=rows,
        num_cols=cols,
        horizontal_scale=0.1,
        vertical_scale=0.005,
        slope_threshold=0.75,
        difficulty_range=(0.0, 1.0),
        use_cache=False,
        curriculum=True,
        sub_terrains=sub,
    )


def overhead_boxes_world(rows: int, cols: int, seed: int = DEBRIS_SEED, gray_prob: float = 0.0) -> list:
    """Barres / tables en hauteur de toutes les dalles, repère MONDE : [((cx, cy, cz), (sx, sy, sz)), ...]"""
    out = []
    layout = get_layout(seed, rows, cols, gray_prob)
    for r in range(rows):
        for c in range(cols):
            tx, ty = tile_center_world(r, c, rows, cols)
            for cr in layout[r][c].crossings:
                for b in cr.overhead:
                    out.append(((tx + b.center[0], ty + b.center[1], b.center[2]), tuple(b.size)))
    return out


def route_table_world(rows: int, cols: int, seed: int = DEBRIS_SEED, gray_prob: float = 0.0) -> np.ndarray:
    """Waypoints du leader de chaque dalle, repère MONDE (x, y) + drapeaux. -> (rows, cols, M, 4)"""
    layout = get_layout(seed, rows, cols, gray_prob)
    tab = np.stack([np.stack([layout[r][c].waypoints for c in range(cols)]) for r in range(rows)])  # (R, C, M, 4)
    for r in range(rows):
        for c in range(cols):
            tx, ty = tile_center_world(r, c, rows, cols)
            tab[r, c, :, 0] += tx
            tab[r, c, :, 1] += ty
    return tab
