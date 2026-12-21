"""src/otda/features.py — réduction de dimension avant le transport optimal.

Même principe que data.py : rien n'est ajusté sur la cible de test.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from sklearn.decomposition import PCA

from otda.data import DomainSplit


def reduce_pca(split: DomainSplit, n_components: int = 50) -> DomainSplit:
    """Projette les deux domaines sur une même ACP ; les étiquettes sont inchangées.

    Contrats :
    - ACP ajustée sur Xs et Xt_adapt réunis (sans étiquettes), JAMAIS sur Xt_test : ce
      serait une fuite de la cible de test.
    - Une seule ACP pour les deux domaines : le coût ||x_s - x_t||² de l'OT n'a de sens
      que si source et cible vivent dans le même espace.
    - Centrage commun, sans réduction : centrer chaque domaine à part corrigerait déjà
      une partie du décalage, et diviser par l'écart-type amplifierait les pixels de
      bord, presque constants.
    """
    # svd_solver="full" : déterministe, et peu coûteux en dimension 256.
    pca = PCA(n_components=n_components, svd_solver="full")
    pca.fit(np.concatenate([split.Xs, split.Xt_adapt]))
    return replace(
        split,
        Xs=pca.transform(split.Xs),
        Xt_adapt=pca.transform(split.Xt_adapt),
        Xt_test=pca.transform(split.Xt_test),
    )
