"""Tests de src/otda/adapt.py et src/otda/evaluate.py."""
from dataclasses import replace

import numpy as np
import pytest

from otda.adapt import METHODS, reverse_validation_score, select_params, transport_source
from otda.data import make_rotated_moons
from otda.evaluate import evaluate_method

PARAMS = {
    "none": {},
    "emd": {},
    "sinkhorn": {"reg_e": 0.1},
    "sinkhorn_lpl1": {"reg_e": 0.1, "reg_cl": 0.1},
}


@pytest.fixture
def split():
    return make_rotated_moons(
        40, np.random.default_rng(0), n_source=100, n_target_adapt=120, n_target_test=500
    )


def test_none_ne_deplace_rien(split):
    np.testing.assert_array_equal(
        transport_source(split.Xs, split.ys, split.Xt_adapt, "none"), split.Xs
    )


def test_emd_retrouve_une_translation():
    # Pour un coût quadratique, le transport optimal d'un nuage vers sa copie translatée
    # est la translation elle-même : le résultat exact est connu d'avance.
    rng = np.random.default_rng(0)
    Xs = rng.normal(size=(50, 3))
    decalage = np.array([4.0, -2.0, 1.0])
    Xt = rng.permutation(Xs + decalage)
    deplaces = transport_source(Xs, np.zeros(50, dtype=int), Xt, "emd")
    np.testing.assert_allclose(deplaces, Xs + decalage, atol=1e-10)


@pytest.mark.parametrize("method", ["emd", "sinkhorn", "sinkhorn_lpl1"])
def test_source_transportee_sur_la_cible(split, method):
    X = transport_source(split.Xs, split.ys, split.Xt_adapt, method, **PARAMS[method])
    assert X.shape == split.Xs.shape
    # Une moyenne pondérée de points cibles reste dans leur boîte englobante...
    assert np.all(X >= split.Xt_adapt.min(axis=0) - 1e-9)
    assert np.all(X <= split.Xt_adapt.max(axis=0) + 1e-9)
    # ... et les marges uniformes du plan imposent la même moyenne que la cible.
    np.testing.assert_allclose(X.mean(axis=0), split.Xt_adapt.mean(axis=0), atol=1e-2)


def test_seule_lpl1_utilise_les_etiquettes_source(split):
    melangees = np.random.default_rng(1).permutation(split.ys)
    for method, utilise in [("emd", False), ("sinkhorn", False), ("sinkhorn_lpl1", True)]:
        a = transport_source(split.Xs, split.ys, split.Xt_adapt, method, **PARAMS[method])
        b = transport_source(split.Xs, melangees, split.Xt_adapt, method, **PARAMS[method])
        assert np.allclose(a, b) != utilise, method


def test_methode_inconnue(split):
    with pytest.raises(ValueError, match="inconnue"):
        transport_source(split.Xs, split.ys, split.Xt_adapt, "magie")


@pytest.mark.filterwarnings("ignore")  # avertissements numériques de POT, attendus ici
def test_plan_invalide_signale(split):
    # Régularisation si petite que exp(-coût / reg_e) vaut 0 : POT échoue numériquement.
    with pytest.raises(FloatingPointError):
        transport_source(
            split.Xs, split.ys, split.Xt_adapt, "sinkhorn_lpl1", reg_e=1e-4, reg_cl=1.0
        )


def test_validation_inverse_rejette_une_regularisation_enorme(split):
    # reg_e = 100 envoie tous les points source sur la moyenne de la cible.
    bon, mauvais = {"reg_e": 0.03}, {"reg_e": 100.0}
    args = split.Xs, split.ys, split.Xt_adapt, "sinkhorn"
    assert reverse_validation_score(*args, bon) > reverse_validation_score(*args, mauvais) + 0.1
    assert select_params(*args, [mauvais, bon]) == bon


@pytest.mark.parametrize("method", METHODS)
def test_evaluation_reproductible(split, method):
    grid = {nom: [valeur] for nom, valeur in PARAMS[method].items()}
    assert evaluate_method(split, method, grid) == evaluate_method(split, method, grid)


def test_etiquettes_de_test_sans_effet_sur_le_choix(split):
    grid = {"reg_e": [0.03, 0.1, 1.0]}
    a = evaluate_method(split, "sinkhorn", grid)
    b = evaluate_method(replace(split, yt_test=1 - split.yt_test), "sinkhorn", grid)
    assert a["params"] == b["params"]
    assert a["accuracy"] == pytest.approx(1 - b["accuracy"])


def test_ot_ameliore_les_lunes_tournees():
    # À 60°, le gain mesuré sur 10 tirages valait au moins 15 points. Aux petits
    # angles (< 45°), il est trop faible pour être testé sur un seul tirage.
    split = make_rotated_moons(60, np.random.default_rng(0))
    sans = evaluate_method(split, "none")["accuracy"]
    avec = evaluate_method(split, "emd")["accuracy"]
    assert avec > sans + 0.1
