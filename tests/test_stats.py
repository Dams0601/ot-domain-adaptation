"""Tests de src/otda/stats.py."""
import numpy as np
import pytest

from otda.stats import mean_ci, paired_ci


def test_mean_ci_valeur_connue():
    # n = 10, s = 1 : demi-largeur = t_{0.975, 9} / √10 = 2.2622 / 3.1623.
    x = np.array([-1.0, 1.0] * 5)
    x = x / x.std(ddof=1)
    mean, half = mean_ci(x)
    assert mean == pytest.approx(0.0, abs=1e-12)
    assert half == pytest.approx(2.2621571627 / np.sqrt(10), rel=1e-8)


def test_mean_ci_valeurs_constantes():
    assert mean_ci([0.7] * 5) == (pytest.approx(0.7), pytest.approx(0.0))


def test_mean_ci_couverture():
    # Sur des gaussiennes simulées, l'IC à 95 % contient la vraie moyenne ~95 % du temps.
    rng = np.random.default_rng(0)
    essais = 4000
    couvre = 0
    for _ in range(essais):
        mean, half = mean_ci(rng.normal(3.0, 2.0, size=10))
        couvre += abs(mean - 3.0) <= half
    # Erreur Monte Carlo : écart-type √(0.95·0.05/4000) ≈ 0.0034.
    assert abs(couvre / essais - 0.95) < 0.015


def test_paired_ci_plus_etroit_que_les_ic_separes():
    # Un effet commun aux deux méthodes (la difficulté du tirage) s'annule dans la différence.
    rng = np.random.default_rng(0)
    difficulte = rng.normal(0, 0.1, size=10)
    a = 0.8 + difficulte + rng.normal(0, 0.01, size=10)
    b = 0.7 + difficulte + rng.normal(0, 0.01, size=10)
    diff, half = paired_ci(a, b)
    assert diff == pytest.approx(0.1, abs=0.02)
    assert half < mean_ci(a)[1] / 3


def test_erreurs():
    with pytest.raises(ValueError):
        mean_ci([1.0])
    with pytest.raises(ValueError):
        paired_ci([1.0, 2.0], [1.0, 2.0, 3.0])
