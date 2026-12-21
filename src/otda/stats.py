"""src/otda/stats.py — intervalles de confiance sur les graines.

Chaque graine donne une mesure indépendante ; on suppose leur moyenne approximativement
gaussienne, d'où l'intervalle de Student à n - 1 degrés de liberté.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def mean_ci(values, level: float = 0.95) -> tuple[float, float]:
    """Moyenne et demi-largeur de l'IC de Student : mean ± half_width.

    half_width = t_{(1+level)/2, n-1} · s / √n, avec s l'écart-type corrigé (ddof=1).
    """
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or len(x) < 2:
        raise ValueError("il faut au moins deux valeurs")
    t = stats.t.ppf((1 + level) / 2, df=len(x) - 1)
    return float(x.mean()), float(t * x.std(ddof=1) / np.sqrt(len(x)))


def paired_ci(a, b, level: float = 0.95) -> tuple[float, float]:
    """IC de la différence moyenne a - b, graine par graine.

    Les méthodes voient les mêmes tirages : la variabilité due au tirage s'annule dans la
    différence, et l'intervalle est bien plus étroit que celui de deux moyennes séparées.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("a et b doivent être appariés (même forme)")
    return mean_ci(a - b, level)
