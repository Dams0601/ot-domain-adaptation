"""Propriétés mathématiques du plan de transport (src/otda/adapt.py, make_transport)."""
import numpy as np
import pytest

from otda.adapt import make_transport
from otda.data import make_rotated_moons

# max_iter élevé : on teste le problème mathématique, pas un Sinkhorn arrêté trop tôt.
PARAMS = {
    "emd": {},
    "sinkhorn": {"reg_e": 0.1, "max_iter": 20_000, "tol": 1e-12},
    "sinkhorn_lpl1": {"reg_e": 0.1, "reg_cl": 0.1},
}


@pytest.fixture
def split():
    # n_s != n_t : les marges ne sont pas des permutations, le test est plus exigeant.
    return make_rotated_moons(
        40, np.random.default_rng(0), n_source=80, n_target_adapt=120, n_target_test=10
    )


def fit(split, method, **params):
    return make_transport(method, **params).fit(Xs=split.Xs, ys=split.ys, Xt=split.Xt_adapt)


@pytest.mark.parametrize("method", ["emd", "sinkhorn"])
def test_marges_du_plan(split, method):
    # P ∈ U(a, b) : sommes des lignes = 1/n_s, sommes des colonnes = 1/n_t, P >= 0.
    P = fit(split, method, **PARAMS[method]).coupling_
    n_s, n_t = P.shape
    assert np.all(P >= 0)
    np.testing.assert_allclose(P.sum(axis=1), np.full(n_s, 1 / n_s), rtol=1e-6)
    np.testing.assert_allclose(P.sum(axis=0), np.full(n_t, 1 / n_t), rtol=1e-6)


@pytest.mark.filterwarnings("ignore:Sinkhorn did not converge")
def test_marges_du_plan_lpl1(split):
    # Lpl1 est résolu par gradient conditionnel, à précision moindre : tolérance relâchée.
    P = fit(split, "sinkhorn_lpl1", **PARAMS["sinkhorn_lpl1"]).coupling_
    n_s, n_t = P.shape
    np.testing.assert_allclose(P.sum(axis=1), np.full(n_s, 1 / n_s), rtol=1e-3)
    np.testing.assert_allclose(P.sum(axis=0), np.full(n_t, 1 / n_t), rtol=1e-3)


def test_emd_creux(split):
    # Un sommet du polytope de transport a au plus n_s + n_t - 1 entrées non nulles.
    P = fit(split, "emd").coupling_
    assert np.count_nonzero(P > 1e-12) <= sum(P.shape) - 1


def test_cout_sinkhorn_au_dessus_de_emd_et_decroissant(split):
    # ⟨C, P_ε⟩ >= OT(a, b) car P_ε ∈ U(a, b), et ε ↦ ⟨C, P_ε⟩ est croissante :
    # le coût linéaire décroît vers celui de l'EMD quand ε diminue.
    emd = fit(split, "emd")
    cout_emd = float(np.sum(emd.cost_ * emd.coupling_))
    couts = []
    for reg_e in [1.0, 0.3, 0.1, 0.03]:
        params = {**PARAMS["sinkhorn"], "reg_e": reg_e}
        model = fit(split, "sinkhorn", **params)
        np.testing.assert_allclose(model.cost_, emd.cost_)  # même coût normalisé
        couts.append(float(np.sum(model.cost_ * model.coupling_)))
    tol = 1e-8  # marges respectées à la tolérance de Sinkhorn près, pas exactement
    assert all(c >= cout_emd - tol for c in couts)
    assert all(a >= b - tol for a, b in zip(couts, couts[1:]))
    assert couts[-1] - cout_emd < 0.1 * (couts[0] - cout_emd)
