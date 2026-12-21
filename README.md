# Adaptation de domaine par transport optimal

On dispose d'une **source** étiquetée et d'une **cible** sans étiquettes, dont la loi est
différente. On déplace la source sur la cible par transport optimal (OT), puis on entraîne
un classifieur 1-NN sur la source transportée. La question : quand cela aide-t-il ?

## Installation et utilisation

Python 3.8, sous Linux :

```bash
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt

.venv/bin/python -m pytest

.venv/bin/python scripts/run_experiment.py configs/moons_rotation.json
.venv/bin/python scripts/run_experiment.py configs/moons_imbalance.json
.venv/bin/python scripts/run_experiment.py configs/digits.json   # télécharge MNIST et USPS
.venv/bin/python scripts/make_figures.py
```

Compter jusqu’à 10 minutes par expérience sur un processeur de portable. `--jobs N` règle
le nombre de processus. Chaque expérience écrit un CSV dans `results/`.

## Méthodes

| Nom | Description | Hyperparamètres |
|---|---|---|
| `none` | Sans adaptation (référence) | |
| `emd` | OT exact | |
| `sinkhorn` | OT avec régularisation entropique | `reg_e` |
| `sinkhorn_lpl1` | Sinkhorn, avec une pénalité qui utilise les classes source | `reg_e`, `reg_cl` |

## Protocole

- **Aucune étiquette cible n'est utilisée avant la mesure finale.** `DomainSplit` ne contient
  pas les étiquettes de la cible d'adaptation, et celles de test ne sont lues que dans
  `evaluate.py`.
- Les hyperparamètres sont choisis par **validation inverse** : adapter source → cible,
  pseudo-étiqueter la cible, adapter dans l'autre sens, puis mesurer l'accuracy sur une partie
  de la source mise de côté.
- L'ACP des chiffres (50 composantes) est ajustée sur la source et la cible d'adaptation,
  jamais sur la cible de test.
- 10 graines par condition ; toutes les méthodes voient les mêmes tirages. Les résultats sont
  donnés en moyenne ± écart-type.

## Résultats

### Deux lunes tournées

![Accuracy selon l'angle](results/moons_rotation.png)

- **L'OT aide à partir de 45°** : à 60°, l'accuracy passe de 45 % sans adaptation à 71 %
  (EMD) et 75 % (Sinkhorn).
- **Aux petits angles, il n'apporte rien ou dégrade** : à 30°, 94 % sans adaptation contre
  89 % pour EMD.
- **Il ne retrouve pas les grandes rotations** : à 90°, toutes les méthodes OT sont vers 50 %,
  soit le hasard. Le coût quadratique favorise les petits déplacements, pas la rotation.

### Déséquilibre de classes

![Effet du déséquilibre](results/moons_imbalance.png)

L'OT transporte toute la masse. Si la source est à 50/50 et la cible à 90/10, une partie de la
classe 1 est forcément envoyée sur la classe 0. La balanced accuracy de Sinkhorn passe ainsi de
90 % à 79 %, alors que la référence reste à 93-94 %.

### MNIST → USPS

![Accuracy MNIST vers USPS](results/digits.png)

| Méthode | Accuracy | Balanced accuracy |
|---|---|---|
| `none` | 66,8 ± 0,8 % | 63,0 ± 0,9 % |
| `emd` | 47,9 ± 1,9 % | 46,3 ± 1,4 % |
| `sinkhorn` | 56,9 ± 1,8 % | 55,4 ± 1,8 % |
| `sinkhorn_lpl1` | 67,5 ± 2,7 % | 66,4 ± 2,6 % |

- **EMD et Sinkhorn dégradent le score sur les 10 graines.**
- **`sinkhorn_lpl1` fait jeu égal en accuracy** : moins de 1 point de gain moyen, mieux sur 6 graines
  sur 10. Le gain est plus visible en balanced accuracy (+3,4 points).
- Sur un tirage de diagnostic, EMD n'associe des chiffres identiques que pour 47 % de la masse.
  Les proportions de classes permettraient jusqu'à 91 % : le déséquilibre n'explique donc
  qu'une petite partie de l'échec. La distance entre pixels après ACP rapproche mal les mêmes
  chiffres d'un domaine à l'autre.

## Limites

- La validation inverse choisit toujours `reg_e = 0.03` pour Sinkhorn sur les chiffres, la plus
  petite valeur de la grille. Sur un tirage de mise au point, `0.1` donnait un meilleur score
  de test (64 % contre 58 %), toujours sous la référence de ce tirage (66 %).
- Les chiffres MNIST restent plus petits que ceux d'USPS après la réduction en 16×16 (marge
  autour du chiffre). Cette différence fait partie du décalage et n'est pas corrigée.
- Un seul classifieur (1-NN) et une seule représentation (ACP des pixels) sont testés.

## Organisation

```
configs/                  une expérience par fichier JSON
scripts/run_experiment.py lance une expérience -> results/*.csv
scripts/make_figures.py   figures -> results/*.png
src/otda/data.py          lunes tournées, MNIST/USPS
src/otda/features.py      ACP commune
src/otda/adapt.py         transport et choix des hyperparamètres
src/otda/evaluate.py      mesure sur la cible de test
tests/                    tests pytest
```
