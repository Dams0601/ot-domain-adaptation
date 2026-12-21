"""src/otda/adapt.py — transport optimal de la source vers la cible, sans étiquettes cibles.

Principe : on déplace les points source sur la cible, puis on entraîne un classifieur
sur la source transportée. Aucune fonction ici ne reçoit Xt_test ni yt_test.
"""
from __future__ import annotations

import warnings

import numpy as np
import ot
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

METHODS = ("none", "emd", "sinkhorn", "sinkhorn_lpl1")


def make_classifier() -> KNeighborsClassifier:
    """1-NN : aucun hyperparamètre, donc les écarts viennent bien de l'adaptation."""
    return KNeighborsClassifier(n_neighbors=1)


def make_transport(method: str, **params: float):
    """Objet ot.da non ajusté pour `method` (hors "none"), avec les réglages du projet.

    Le coût est divisé par sa médiane : `reg_e` a le même sens d'un jeu de données à l'autre.
    Exposé séparément pour que les tests puissent inspecter le plan (`coupling_`, `cost_`).
    """
    if method == "emd":
        model = ot.da.EMDTransport(norm="median", max_iter=1_000_000, **params)
    elif method == "sinkhorn":
        # Le défaut de POT, out_of_sample_map="continuous", impose "sinkhorn_log" : même
        # plan ici, mais environ 15 fois plus lent.
        model = ot.da.SinkhornTransport(
            norm="median", method="sinkhorn", out_of_sample_map="ferradans", **params
        )
    elif method == "sinkhorn_lpl1":
        model = ot.da.SinkhornLpl1Transport(norm="median", **params)
    else:
        raise ValueError(f"méthode inconnue : {method!r} (choix : {METHODS})")
    return model


def transport_source(
    Xs: np.ndarray, ys: np.ndarray, Xt: np.ndarray, method: str, **params: float
) -> np.ndarray:
    """Déplace Xs vers Xt par projection barycentrique du plan de transport.

    - none          : Xs inchangé (référence sans adaptation).
    - emd           : OT exact.
    - sinkhorn      : OT entropique ; `reg_e`.
    - sinkhorn_lpl1 : idem, avec une pénalité qui évite d'envoyer deux classes source
                      sur le même point cible ; `reg_e`, `reg_cl`. Seule méthode à lire ys.

    Le coût est divisé par sa médiane : `reg_e` a le même sens d'un jeu de données à l'autre.
    """
    if method == "none":
        return Xs
    model = make_transport(method, **params)

    with warnings.catch_warnings():
        # Aux petites régularisations, Sinkhorn atteint son nombre maximal d'itérations :
        # la marge cible n'est alors respectée qu'approximativement. C'est acceptable, car
        # la projection barycentrique renormalise chaque ligne du plan.
        warnings.filterwarnings("ignore", message="Sinkhorn did not converge")
        model.fit(Xs=Xs, ys=ys, Xt=Xt)

    # POT remplace les NaN par 0 dans transform() : sans ce contrôle, un échec numérique
    # enverrait des points à l'origine sans prévenir.
    masses = model.coupling_.sum(axis=1)
    if not np.all(np.isfinite(masses)) or np.any(masses <= 0):
        raise FloatingPointError(f"plan de transport invalide : {method}, {params}")
    return model.transform(Xs=Xs)


def reverse_validation_score(
    Xs: np.ndarray,
    ys: np.ndarray,
    Xt: np.ndarray,
    method: str,
    params: dict,
    seed: int = 0,
    n_folds: int = 2,
) -> float:
    """Note des hyperparamètres par validation inverse, sans étiquette cible.

    Pour chaque pli de la source (train / val) :
    1. aller   : adapter train -> cible, puis pseudo-étiqueter la cible ;
    2. retour  : adapter la cible pseudo-étiquetée -> train ;
    3. mesurer l'accuracy sur val, dont on connaît les vraies étiquettes.

    Limite : si l'aller échange deux classes et que le retour les échange à nouveau, le
    score est bon alors que l'adaptation est fausse (ex. lunes tournées d'un grand angle).
    """
    folds = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    scores = []
    for train, val in folds.split(Xs, ys):
        try:
            aller = transport_source(Xs[train], ys[train], Xt, method, **params)
            pseudo = make_classifier().fit(aller, ys[train]).predict(Xt)
            retour = transport_source(Xt, pseudo, Xs[train], method, **params)
        except FloatingPointError:
            return -np.inf
        scores.append(make_classifier().fit(retour, pseudo).score(Xs[val], ys[val]))
    return float(np.mean(scores))


def select_params(
    Xs: np.ndarray,
    ys: np.ndarray,
    Xt: np.ndarray,
    method: str,
    grid: list[dict],
    seed: int = 0,
) -> dict:
    """Renvoie l'élément de `grid` au meilleur score de validation inverse.

    À égalité, le premier de la grille gagne.
    """
    if len(grid) == 1:
        return grid[0]
    scores = [reverse_validation_score(Xs, ys, Xt, method, p, seed) for p in grid]
    if not np.isfinite(max(scores)):
        raise FloatingPointError(f"aucun hyperparamètre valide pour {method}")
    return grid[int(np.argmax(scores))]
