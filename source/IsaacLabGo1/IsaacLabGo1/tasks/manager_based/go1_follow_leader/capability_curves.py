"""Courbes de réussite MESURÉES du Go1 (point 2 : décider près des limites).

Recopiées de logs/capabilities/capabilities_2026-11-12_16-48-42.csv (scripts/measure_go1_capabilities.py,
32 essais par taille, en simulation, avec la politique bas niveau rough 2026-10-26_17-21-54).
Si on remesure, relancer ce bloc de copie (ou mettre à jour à la main) : go1_capabilities.py n'en garde que les seuils.

success_prob(kind, value) : probabilité de franchir un obstacle de cette taille, interpolée linéairement.
"""

from __future__ import annotations

import numpy as np

# test -> ((taille, taux de réussite), ...), tailles croissantes
SUCCESS_CURVES = {
    "step_up": ((0.05, 1), (0.075, 1), (0.1, 1), (0.125, 1), (0.15, 1), (0.175, 0.9375), (0.2, 0.9375), (0.225, 0.03125), (0.25, 0), (0.275, 0), (0.3, 0), (0.325, 0), (0.35, 0), (0.375, 0), (0.4, 0)),
    "slope_deg": ((0, 1), (2.5, 1), (5, 1), (7.5, 1), (10, 1), (12.5, 1), (15, 1), (17.5, 1), (20, 1), (22.5, 1), (25, 0.8125), (27.5, 0.03125), (30, 0), (32.5, 0), (35, 0)),
    "crawl_clearance": ((0.15, 0), (0.175, 0), (0.2, 0), (0.225, 0), (0.25, 0), (0.275, 0.1875), (0.3, 0.4688), (0.325, 1), (0.35, 1), (0.375, 1), (0.4, 1)),
    "gap_width": ((0.2, 0), (0.225, 0), (0.25, 0), (0.275, 0), (0.3, 0), (0.325, 0.2188), (0.35, 0.7188), (0.375, 0.7812), (0.4, 1), (0.425, 1), (0.45, 1), (0.475, 1), (0.5, 1), (0.525, 1), (0.55, 1), (0.575, 0.9688), (0.6, 1)),
}

# type d'obstacle des scénarios -> test de la mesure des capacités
KIND_TO_TEST = {"step": "step_up", "ramp": "slope_deg", "bar": "crawl_clearance", "gap_wide": "gap_width"}


def success_prob(kind: str, value: float) -> float:
    """Probabilité mesurée de franchir l'obstacle ``kind`` de taille ``value`` (m ou degrés). -> [0, 1]"""
    pts = np.array(SUCCESS_CURVES[KIND_TO_TEST[kind]])
    return float(np.interp(value, pts[:, 0], pts[:, 1]))
