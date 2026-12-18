"""Profil de capacités du Go1 (avec MA politique bas niveau rough 2026-10-26_17-21-54), mesuré en simulation.

Fichier GÉNÉRÉ par scripts/measure_go1_capabilities.py le 2026-11-12_16-48-42
(32 essais par taille, réussite >= 80 %, 16 s max).
Ne pas modifier à la main : relancer le script. Détail des taux : logs/capabilities/capabilities_2026-11-12_16-48-42.csv

Tout le stage 2 en dérive : un obstacle est "suivable" s'il est sous la limite avec une marge,
"non suivable" s'il la dépasse clairement. Entre les deux : zone grise, pas utilisée pour l'entraînement.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Go1Capabilities:
    max_step_up: float | None            # m, plus haute marche montée (commande h = 0.3)
    max_slope_deg: float | None          # degrés, pente la plus raide montée
    min_crawl_clearance: float | None    # m, plus petite hauteur libre sous une barre (accroupi, h = 0.18)
    min_gap_width: float | None          # m, couloir le plus étroit traversé sans que le tronc touche
    safety_margin: float = 0.2           # suivable : 20 % plus facile que la limite ; non suivable : 20 % plus dur


GO1_CAPABILITIES = Go1Capabilities(
    max_step_up=0.200,
    max_slope_deg=25.000,
    min_crawl_clearance=0.325,
    min_gap_width=0.400,
)
