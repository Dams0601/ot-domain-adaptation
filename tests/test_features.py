"""Tests de src/otda/features.py."""
from dataclasses import replace

import numpy as np
import pytest

from otda.data import DomainSplit
from otda.features import reduce_pca


@pytest.fixture
def split():
    """Deux domaines gaussiens décalés, en dimension 8."""
    rng = np.random.default_rng(0)
    echelles = np.arange(1, 9)
    return DomainSplit(
        Xs=rng.normal(size=(40, 8)) * echelles,
        ys=rng.integers(3, size=40),
        Xt_adapt=rng.normal(size=(30, 8)) * echelles + 5,
        Xt_test=rng.normal(size=(20, 8)) * echelles + 5,
        yt_test=rng.integers(3, size=20),
    )


def test_pca_formes_et_etiquettes(split):
    reduit = reduce_pca(split, n_components=3)
    assert reduit.Xs.shape == (40, 3)
    assert reduit.Xt_adapt.shape == (30, 3)
    assert reduit.Xt_test.shape == (20, 3)
    np.testing.assert_array_equal(reduit.ys, split.ys)
    np.testing.assert_array_equal(reduit.yt_test, split.yt_test)


def test_pca_ne_voit_pas_la_cible_de_test(split):
    # Changer Xt_test ne doit rien changer aux autres projections.
    a = reduce_pca(split, n_components=3)
    b = reduce_pca(replace(split, Xt_test=split.Xt_test * 100), n_components=3)
    np.testing.assert_array_equal(a.Xs, b.Xs)
    np.testing.assert_array_equal(a.Xt_adapt, b.Xt_adapt)


def test_pca_ajustee_sur_source_et_adapt(split):
    # L'ACP centre ses données d'ajustement : la moyenne des deux réunis vaut 0.
    reduit = reduce_pca(split, n_components=3)
    reunis = np.concatenate([reduit.Xs, reduit.Xt_adapt])
    np.testing.assert_allclose(reunis.mean(axis=0), 0, atol=1e-10)


def test_pca_meme_projection_pour_tous(split):
    # Sans perte de dimension, l'ACP est une isométrie : les distances ENTRE domaines
    # sont conservées, ce qui est faux si chaque domaine a sa propre projection.
    reduit = reduce_pca(split, n_components=8)
    for cible in ("Xt_adapt", "Xt_test"):
        avant = np.linalg.norm(split.Xs[:20] - getattr(split, cible)[:20], axis=1)
        apres = np.linalg.norm(reduit.Xs[:20] - getattr(reduit, cible)[:20], axis=1)
        np.testing.assert_allclose(apres, avant)
