"""Test de la grille de passage des débris (étape 7b) : chaque dalle a-t-elle un chemin pour le robot ?

Affiche, par rangée de difficulté : dalles sans chemin (doit être 0), longueur moyenne du plus court chemin
du robot, et le rapport chemin du robot / trajet de l'humain (1.0 = même chemin, > 1 = détours).
Dessine aussi une dalle en texte ('#' bloqué, '.' libre, '*' plus court chemin, x vers la droite)
et l'enregistre en image dans logs/debris_nav/ si matplotlib est là.

Exemples :
  python scripts/test_debris_nav.py --headless
  python scripts/test_debris_nav.py --row 9 --col 3 --headless
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Test de la grille de passage des débris.")
parser.add_argument("--rows", type=int, default=10)
parser.add_argument("--cols", type=int, default=20)
parser.add_argument("--row", type=int, default=9, help="dalle à dessiner")
parser.add_argument("--col", type=int, default=3)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Le reste après le lancement d'Isaac Sim (le paquet de la tâche importe isaaclab)."""

import os
import time

import numpy as np
import torch

from IsaacLabGo1.tasks.manager_based.go1_follow_leader.debris import navigation as nav
from IsaacLabGo1.tasks.manager_based.go1_follow_leader.debris.scenarios import START_X, get_layout, tile_center_world
from IsaacLabGo1.tasks.manager_based.go1_follow_leader.debris.terrain import DEBRIS_SEED


def human_length(scen) -> float:
    """Longueur du trajet de l'humain (départ 1.2 m devant le robot, puis ses waypoints)."""
    pts = np.vstack([[START_X + 1.2, 0.0], scen.waypoints[:, :2]])
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()) + 1.2


def main():
    R, C = args_cli.rows, args_cli.cols
    t0 = time.time()
    free, dist, dist_fill, *_ = nav.build_nav_tables(R, C, DEBRIS_SEED)
    print(f"\n[INFO] grilles {R} x {C} dalles de {free.shape[2]} x {free.shape[3]} cases, calculées en {time.time() - t0:.1f} s")
    layout = get_layout(DEBRIS_SEED, R, C)
    si, sj = nav.to_cell(np.array([START_X, 0.0]))
    total_bad = 0
    print("rangée | sans chemin | plus court chemin robot | robot / humain (moy, max)")
    for r in range(R):
        d = dist[r, :, si, sj]                                                     # (C,)
        ok = np.isfinite(d)
        total_bad += int((~ok).sum())
        ratio = np.array([d[c] / human_length(layout[r][c]) for c in range(C) if ok[c]])
        print(f"  {r:4d} | {int((~ok).sum()):11d} | {d[ok].mean():20.1f} m | {ratio.mean():.2f}, {ratio.max():.2f}")

    # mêmes valeurs lues sur le GPU (ce que liront les récompenses et la boussole)
    grid = nav.DebrisNavGrid(R, C, DEBRIS_SEED, args_cli.device)
    rr = torch.arange(R, device=args_cli.device).repeat_interleave(C)
    cc = torch.arange(C, device=args_cli.device).repeat(R)
    start_w = grid.tile_center[rr, cc] + torch.tensor([START_X, 0.0], device=args_cli.device)
    g = grid.geodesic(rr, cc, start_w).cpu().numpy()
    u = grid.direction(rr, cc, start_w)
    same = np.allclose(np.minimum(g, 1e3), np.minimum(dist[:, :, si, sj].reshape(-1), 1e3), atol=1e-4)
    print(f"\n[{'OK' if total_bad == 0 else 'ÉCHEC'}] dalles sans chemin pour le robot : {total_bad}")
    print(f"[{'OK' if same else 'ÉCHEC'}] distances GPU = distances numpy")
    print(f"[{'OK' if bool((u.norm(dim=1) > 0.99).all()) else 'ÉCHEC'}] boussole définie au départ de chaque dalle")
    fill_ok = bool(np.isfinite(dist_fill).all()) and np.array_equal(dist_fill[free], dist[free])
    print(f"[{'OK' if fill_ok else 'ÉCHEC'}] distance définie partout (cases bloquées remplies, cases libres inchangées)")
    print(f"[INFO] cache : {nav.CACHE_DIR} (relance : la grille doit se charger en < 2 s)")

    # dessin d'une dalle
    r, c = args_cli.row % R, args_cli.col % C
    path = nav.shortest_path(dist[r, c], (int(si), int(sj)))
    img = np.where(free[r, c], ".", "#").astype("<U1")
    img[path[:, 0], path[:, 1]] = "*"
    kinds = [(cr.kind, "suivable" if cr.followable else "détour") for cr in layout[r][c].crossings]
    print(f"\nDalle rangée {r}, colonne {c} : {kinds}  (1 caractère = 0.2 m en x, 0.4 m en y)")
    T = img.T[::-1]                                                                # y vers le haut, x vers la droite
    print("\n".join("".join(T[j, ::2]) for j in range(0, T.shape[0], 4)))
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        tx, ty = tile_center_world(r, c, R, C)
        os.makedirs("logs/debris_nav", exist_ok=True)
        out = f"logs/debris_nav/tile_r{r}_c{c}.png"
        fig, ax = plt.subplots(figsize=(10, 4.8))
        d = np.where(np.isfinite(dist[r, c]), dist[r, c], np.nan)
        ax.imshow(d.T, origin="lower", extent=(-9, 9, -4, 4), cmap="viridis")
        ax.contourf(np.linspace(-9, 9, free.shape[2]), np.linspace(-4, 4, free.shape[3]), (~free[r, c]).T.astype(float),
                    levels=[0.5, 1.5], colors="k")
        xs, ys = nav.cell_centers()
        ax.plot(xs[path[:, 0]], ys[path[:, 1]], "r-", lw=2, label="plus court chemin robot")
        wp = layout[r][c].waypoints
        ax.plot(np.r_[START_X + 1.2, wp[:, 0]], np.r_[0.0, wp[:, 1]], "w--", lw=1.5, label="trajet de l'humain")
        ax.set_title(f"dalle ({r}, {c}) centre monde ({tx:.0f}, {ty:.0f}) : {kinds}")
        ax.legend(loc="lower right")
        fig.savefig(out, dpi=120, bbox_inches="tight")
        print(f"\n[INFO] image : {out}")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
    simulation_app.close()
