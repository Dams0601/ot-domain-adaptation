"""Tests de src/otda/data.py : chaque test vérifie une promesse des docstrings."""
from dataclasses import fields

import numpy as np
import pytest

from otda.data import DomainSplit, make_mnist_usps, make_rotated_moons, rotate


def assert_meme_split(a, b):
    for champ in fields(DomainSplit):
        np.testing.assert_array_equal(getattr(a, champ.name), getattr(b, champ.name))


# --- DomainSplit ------------------------------------------------------------

def test_aucune_etiquette_cible_d_adaptation():
    # Principe central : ajouter un champ (ex. yt_adapt) doit faire échouer ce test.
    noms = {champ.name for champ in fields(DomainSplit)}
    assert noms == {"Xs", "ys", "Xt_adapt", "Xt_test", "yt_test"}


# --- rotate -----------------------------------------------------------------


def test_rotate_90_degres_sens_trigo():
    X = np.array([[1.0, 0.0]])
    resultat = rotate(X, 90, center=np.zeros(2))
    np.testing.assert_allclose(resultat, [[0.0, 1.0]], atol=1e-12)


def test_rotate_angle_nul_ne_change_rien():
    X = np.random.default_rng(0).normal(size=(10, 2))
    np.testing.assert_allclose(rotate(X, 0, center=np.array([0.5, 0.25])), X)


@pytest.mark.parametrize("angle", [30, 90, 180, -45])
def test_rotate_laisse_le_centre_fixe(angle):
    center = np.array([0.5, 0.25])
    np.testing.assert_allclose(rotate(center[None, :], angle, center), center[None, :])


def test_rotate_aller_retour():
    X = np.random.default_rng(0).normal(size=(10, 2))
    center = np.array([0.5, 0.25])
    np.testing.assert_allclose(rotate(rotate(X, 37, center), -37, center), X)


# --- make_rotated_moons -----------------------------------------------------

def test_moons_tailles():
    split = make_rotated_moons(
        30, np.random.default_rng(0), n_source=50, n_target_adapt=60, n_target_test=70
    )
    assert split.Xs.shape == (50, 2)
    assert split.ys.shape == (50,)
    assert split.Xt_adapt.shape == (60, 2)
    assert split.Xt_test.shape == (70, 2)
    assert split.yt_test.shape == (70,)


def test_moons_reproductible():
    a = make_rotated_moons(30, np.random.default_rng(0))
    b = make_rotated_moons(30, np.random.default_rng(0))
    c = make_rotated_moons(30, np.random.default_rng(1))
    assert_meme_split(a, b)
    assert not np.array_equal(a.Xs, c.Xs)


@pytest.mark.parametrize("angle", [0, 45, 90, 180])
def test_moons_rotation_sans_translation(angle):
    # Beaucoup de points : la moyenne empirique fluctue peu autour de (0.5, 0.25).
    split = make_rotated_moons(
        angle, np.random.default_rng(0), n_target_adapt=20_000, n_target_test=20_000
    )
    np.testing.assert_allclose(split.Xt_adapt.mean(axis=0), [0.5, 0.25], atol=0.02)
    np.testing.assert_allclose(split.Xt_test.mean(axis=0), [0.5, 0.25], atol=0.02)


def test_moons_angle_effectivement_applique():
    # Même graine, donc mêmes points : seule la rotation diffère.
    droit = make_rotated_moons(0, np.random.default_rng(0))
    tourne = make_rotated_moons(30, np.random.default_rng(0))
    center = np.array([0.5, 0.25])
    np.testing.assert_array_equal(tourne.Xs, droit.Xs)
    np.testing.assert_allclose(tourne.Xt_adapt, rotate(droit.Xt_adapt, 30, center))
    np.testing.assert_allclose(tourne.Xt_test, rotate(droit.Xt_test, 30, center))


def test_moons_cible_est_un_nouveau_tirage():
    split = make_rotated_moons(
        0, np.random.default_rng(0), n_source=300, n_target_adapt=300, n_target_test=300
    )
    assert not np.allclose(split.Xs, split.Xt_adapt)
    assert not np.allclose(split.Xs, split.Xt_test)
    assert not np.allclose(split.Xt_adapt, split.Xt_test)


def test_moons_equilibrees_par_defaut():
    split = make_rotated_moons(0, np.random.default_rng(0))
    np.testing.assert_array_equal(np.bincount(split.ys), [150, 150])
    np.testing.assert_array_equal(np.bincount(split.yt_test), [500, 500])


def test_moons_desequilibre_de_classes():
    split = make_rotated_moons(
        0, np.random.default_rng(0), noise=0.0, target_class_counts=(270, 30)
    )
    np.testing.assert_array_equal(np.bincount(split.ys), [150, 150])  # source inchangée
    np.testing.assert_array_equal(np.bincount(split.yt_test), [900, 100])

    # Les étiquettes d'adapt ne sont pas renvoyées. Sans bruit ni rotation, on reconnaît
    # la classe 0 à sa géométrie : le demi-cercle unité y >= 0.
    x, y = split.Xt_adapt.T
    sur_lune_0 = np.isclose(x**2 + y**2, 1) & (y >= -1e-9)
    assert len(split.Xt_adapt) == 300
    assert sur_lune_0.sum() == 270


def test_moons_effectifs_incoherents():
    with pytest.raises(ValueError, match="n_target_adapt"):
        make_rotated_moons(
            0, np.random.default_rng(0), n_target_adapt=300, target_class_counts=(10, 10)
        )


# --- make_mnist_usps --------------------------------------------------------

@pytest.fixture
def faux_chiffres(tmp_path):
    """Faux cache 16x16, pour tester sans téléchargement.

    Chaque image est constante et son niveau de gris l'identifie : 0-99 pour USPS,
    100-149 pour MNIST. Son étiquette vaut ce niveau modulo 10.
    """
    def images(niveaux):
        return np.repeat(niveaux, 16 * 16).reshape(-1, 16, 16).astype(np.uint8)

    usps, mnist = np.arange(100), np.arange(100, 150)
    np.savez(
        tmp_path / "mnist_usps_16x16.npz",
        X_mnist=images(mnist), y_mnist=mnist % 10,
        X_usps=images(usps), y_usps=usps % 10,
    )
    return tmp_path


def tirer_chiffres(root, graine=0):
    return make_mnist_usps(
        np.random.default_rng(graine),
        n_source=30, n_target_adapt=40, n_target_test=60, root=root,
    )


def niveaux(X):
    """Retrouve l'identifiant de chaque image à partir de son premier pixel."""
    return np.rint(X[:, 0] * 255).astype(int)


def test_chiffres_formes_et_pixels(faux_chiffres):
    split = tirer_chiffres(faux_chiffres)
    assert split.Xs.shape == (30, 256)
    assert split.ys.shape == (30,)
    assert split.Xt_adapt.shape == (40, 256)
    assert split.Xt_test.shape == (60, 256)
    assert split.yt_test.shape == (60,)
    for X in (split.Xs, split.Xt_adapt, split.Xt_test):
        assert X.min() >= 0
        assert X.max() <= 1


def test_chiffres_adapt_et_test_disjoints(faux_chiffres):
    split = tirer_chiffres(faux_chiffres)
    # 40 + 60 = les 100 images USPS : chacune doit apparaître exactement une fois.
    tirees = np.concatenate([niveaux(split.Xt_adapt), niveaux(split.Xt_test)])
    np.testing.assert_array_equal(np.sort(tirees), np.arange(100))


def test_chiffres_source_mnist_sans_remise(faux_chiffres):
    tirees = niveaux(tirer_chiffres(faux_chiffres).Xs)
    assert len(set(tirees)) == 30
    assert tirees.min() >= 100  # uniquement des images MNIST


def test_chiffres_etiquettes_alignees(faux_chiffres):
    split = tirer_chiffres(faux_chiffres)
    np.testing.assert_array_equal(split.ys, niveaux(split.Xs) % 10)
    np.testing.assert_array_equal(split.yt_test, niveaux(split.Xt_test) % 10)


def test_chiffres_reproductible(faux_chiffres):
    a = tirer_chiffres(faux_chiffres, graine=0)
    assert_meme_split(a, tirer_chiffres(faux_chiffres, graine=0))
    assert not np.array_equal(a.Xs, tirer_chiffres(faux_chiffres, graine=1).Xs)
