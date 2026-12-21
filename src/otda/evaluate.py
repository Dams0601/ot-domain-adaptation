"""src/otda/evaluate.py — seul endroit où les étiquettes cibles de test sont lues."""
from __future__ import annotations

from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import ParameterGrid

from otda.adapt import make_classifier, select_params, transport_source
from otda.data import DomainSplit


def evaluate_method(
    split: DomainSplit, method: str, grid: dict | None = None, seed: int = 0
) -> dict:
    """Choisit les hyperparamètres, adapte, puis mesure une seule fois sur la cible de test.

    `grid` : {nom: [valeurs]}, toutes les combinaisons sont essayées. None -> aucun réglage.
    `balanced_accuracy` = moyenne des rappels par classe ; à regarder quand la cible est
    déséquilibrée, car prédire la classe majoritaire suffit alors à une bonne accuracy.
    """
    candidates = list(ParameterGrid(grid or {}))
    params = select_params(split.Xs, split.ys, split.Xt_adapt, method, candidates, seed)
    Xs_moved = transport_source(split.Xs, split.ys, split.Xt_adapt, method, **params)
    y_pred = make_classifier().fit(Xs_moved, split.ys).predict(split.Xt_test)
    return {
        "method": method,
        "params": params,
        "accuracy": accuracy_score(split.yt_test, y_pred),
        "balanced_accuracy": balanced_accuracy_score(split.yt_test, y_pred),
    }
