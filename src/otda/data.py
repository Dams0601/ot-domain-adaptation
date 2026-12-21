"""src/otda/data.py — génération et chargement des domaines source / cible.

Principe central : la cible d'adaptation n'a PAS d'étiquettes dans la structure renvoyée.
Une fuite d'étiquettes cibles devient impossible par construction, pas par discipline.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.datasets import make_moons

# Moyenne théorique de make_moons, classes équilibrées.
MOONS_CENTER = np.array([0.5, 0.25])


@dataclass(frozen=True)
class DomainSplit:
    """Un problème d'adaptation de domaine non supervisée.

    Xs, ys         : source étiquetée            (n_s, d), (n_s,)
    Xt_adapt       : cible SANS étiquettes        (n_t, d)  -> seule chose passée à ot.da .fit
    Xt_test, yt_test : cible de test, jamais vue par l'adaptation ni par le choix d'hyperparamètres
    """
    Xs: np.ndarray
    ys: np.ndarray
    Xt_adapt: np.ndarray
    Xt_test: np.ndarray
    yt_test: np.ndarray


# ---------------------------------------------------------------------------
# Deux lunes tournées
# ---------------------------------------------------------------------------

def rotate(X: np.ndarray, angle_deg: float, center: np.ndarray) -> np.ndarray:
    """Rotation de X d'un angle `angle_deg` (degrés, sens trigo) autour de `center`.

    X' = (X - c) R(θ)^T + c,   R(θ) = [[cos θ, -sin θ], [sin θ, cos θ]].

    Piège : tourner autour de l'origine au lieu du centre des données ajoute une
    translation parasite (make_moons est centré vers (0.5, 0.25), pas en 0). Tu
    mesurerais alors « rotation + translation » sans le savoir.
    """
    angle_rad = np.deg2rad(angle_deg)
    cos_theta = np.cos(angle_rad)
    sin_theta = np.sin(angle_rad)
    R = np.array([[cos_theta, -sin_theta], [sin_theta, cos_theta]])
    return (X - center) @ R.T + center


def make_rotated_moons(
    angle_deg: float,
    rng: np.random.Generator,
    n_source: int = 300,
    n_target_adapt: int = 300,
    n_target_test: int = 1000,
    noise: float = 0.1,
    target_class_counts: tuple[int, int] | None = None,
) -> DomainSplit:
    """Source = deux lunes ; cible = NOUVEAU tirage, tourné de `angle_deg`.

    Contrats :
    - La cible est un tirage indépendant de la source (pas les mêmes points tournés),
      sinon EMD retrouve une rotation exacte et l'expérience est trop facile.
    - Centre de rotation = MOONS_CENTER (moyenne théorique), le même pour adapt et test.
    - `target_class_counts=(n0, n1)` permet l'expérience « déséquilibre de classes »
      (make_moons accepte n_samples sous forme de tuple (n_moon0, n_moon1)).
      Ce sont les effectifs de Xt_adapt (n0 + n1 == n_target_adapt) ; Xt_test garde la
      taille n_target_test avec les mêmes proportions. None -> classes équilibrées.
    - angle_deg = 0 -> cible et source ont la même loi (cas de contrôle : l'OT ne doit
      pas dégrader).

    Piège : make_moons prend un `random_state` int ou RandomState, pas un Generator.
    Dérive des entiers : `rng.integers(2**31 - 1)`, un par appel à make_moons.
    """
    if target_class_counts is None:
        adapt_samples, test_samples = n_target_adapt, n_target_test
    else:
        n0, n1 = target_class_counts
        if n0 + n1 != n_target_adapt:
            raise ValueError(
                f"target_class_counts={target_class_counts} doit sommer à "
                f"n_target_adapt={n_target_adapt}"
            )
        n0_test = round(n_target_test * n0 / (n0 + n1))
        adapt_samples = (n0, n1)
        test_samples = (n0_test, n_target_test - n0_test)

    def draw(n_samples):
        seed = int(rng.integers(2**31 - 1))
        return make_moons(n_samples=n_samples, noise=noise, random_state=seed)

    Xs, ys = draw(n_source)
    Xt_adapt, _ = draw(adapt_samples)  # étiquettes jetées : voir le principe en tête de fichier
    Xt_test, yt_test = draw(test_samples)

    return DomainSplit(
        Xs=Xs,
        ys=ys,
        Xt_adapt=rotate(Xt_adapt, angle_deg, MOONS_CENTER),
        Xt_test=rotate(Xt_test, angle_deg, MOONS_CENTER),
        yt_test=yt_test,
    )


# ---------------------------------------------------------------------------
# MNIST -> USPS
# ---------------------------------------------------------------------------

def load_digits_raw(root: str = "data/") -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Charge MNIST (train) et USPS (train + test) via torchvision, renvoie des tableaux numpy.

    Retourne X_mnist (N, 16, 16), y_mnist, X_usps (M, 16, 16), y_usps, pixels float dans [0, 1].

    - torchvision.datasets.USPS est déjà en 16x16, pixels uint8 [0, 255].
    - MNIST est en 28x28 : redimensionné en 16x16 (PIL, bilinéaire avec antialiasing).
      Fait UNE fois puis mis en cache dans `root/mnist_usps_16x16.npz` : c'est la partie
      lente. Supprimer ce fichier pour forcer le recalcul.
    - À noter dans le rapport : les chiffres MNIST occupent ~20x20 au centre de 28x28 (marge),
      ceux d'USPS remplissent le cadre. Après resize, MNIST reste « plus petit ». Ça fait
      partie du décalage de domaine : ne le corrige pas en douce, mentionne-le.
    """
    cache = Path(root) / "mnist_usps_16x16.npz"
    if not cache.exists():
        # Imports locaux : les deux lunes restent utilisables sans torch.
        from PIL import Image
        from torchvision.datasets import MNIST, USPS

        cache.parent.mkdir(parents=True, exist_ok=True)
        mnist = MNIST(root=root, train=True, download=True)
        usps = [USPS(root=root, train=train, download=True) for train in (True, False)]

        X_mnist = np.stack([
            np.asarray(Image.fromarray(img).resize((16, 16), Image.BILINEAR))
            for img in mnist.data.numpy()
        ])
        # Écriture puis renommage : une interruption ne laisse pas de cache corrompu.
        tmp = cache.with_name("mnist_usps_16x16.tmp.npz")
        np.savez_compressed(
            tmp,
            X_mnist=X_mnist,
            y_mnist=mnist.targets.numpy(),
            X_usps=np.concatenate([d.data for d in usps]),
            y_usps=np.concatenate([d.targets for d in usps]),
        )
        tmp.replace(cache)

    with np.load(cache) as f:
        # Le cache est en uint8 (compact) ; conversion en [0, 1] à la lecture.
        X_mnist = f["X_mnist"].astype(np.float32) / 255
        X_usps = f["X_usps"].astype(np.float32) / 255
        return X_mnist, f["y_mnist"], X_usps, f["y_usps"]


def make_mnist_usps(
    rng: np.random.Generator,
    n_source: int = 2000,
    n_target_adapt: int = 1800,
    n_target_test: int = 1800,
    root: str = "data/",
) -> DomainSplit:
    """Sous-échantillonne MNIST (source) et USPS (cible), aplatit en (n, 256).

    Contrats :
    - Tirage sans remise ; Xt_adapt et Xt_test disjoints (indices USPS différents).
    - Échantillonnage NON stratifié : proportions naturelles de chaque jeu, donc un léger
      décalage de classes entre source et cible. À écrire dans le rapport.
    - Pas de standardisation ici : les features (ACP) se font dans features.py, pour
      que data.py reste testable sans dépendre de choix de modélisation.
    """
    X_mnist, y_mnist, X_usps, y_usps = load_digits_raw(root)

    idx_s = rng.choice(len(X_mnist), size=n_source, replace=False)
    # Un seul tirage sans remise, coupé en deux : adapt et test sont disjoints.
    idx_t = rng.choice(len(X_usps), size=n_target_adapt + n_target_test, replace=False)
    idx_adapt, idx_test = idx_t[:n_target_adapt], idx_t[n_target_adapt:]

    def flatten(X):
        return X.reshape(len(X), -1).astype(np.float64)

    return DomainSplit(
        Xs=flatten(X_mnist[idx_s]),
        ys=y_mnist[idx_s],
        Xt_adapt=flatten(X_usps[idx_adapt]),
        Xt_test=flatten(X_usps[idx_test]),
        yt_test=y_usps[idx_test],
    )
