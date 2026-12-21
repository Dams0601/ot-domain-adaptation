# Optimal transport for unsupervised domain adaptation

**Question.** Does aligning a labelled source onto an unlabelled, shifted target with optimal transport (OT) improve a classifier, and how should the entropic regularisation ε be chosen without target labels?
**Answer.** On rotated two-moons, OT gains up to **+30.1 ± 3.5 pts** at 60° but hurts below 45° and under target class imbalance; on MNIST → USPS only class-regularised OT helps (**+3.3 ± 2.0 pts balanced accuracy**), and reverse validation systematically picks too small an ε (10 seeds, 95% CIs).

Report: [`report/report.pdf`](report/report.pdf) (title page + 3 pages).

## Setup

Python 3.12, Linux, with [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt

pytest                                                   # 53 tests, ~5 s

python scripts/run_experiment.py configs/moons_rotation.json    # ~1 min on 4 cores
python scripts/run_experiment.py configs/moons_imbalance.json   # ~1 min
python scripts/run_experiment.py configs/digits.json            # ~7 min, downloads MNIST and USPS
python scripts/sensitivity.py       # oracle ε sweep on digits (diagnostic only)
python scripts/summarize.py         # Markdown tables: mean ± 95% CI, paired gains
python scripts/make_figures.py      # results/*.png
python report/make_figures.py       # report/figures/*.pdf
cd report && latexmk -pdf report.tex   # report/report.pdf (needs TeX Live)
```

`--jobs N` sets the number of worker processes. Each experiment writes one CSV in `results/`, one row per (condition, seed, method). Figures and tables are regenerated from these CSVs without recomputing anything.

## Methods

Same 1-NN classifier for every method, trained on the transported source (barycentric mapping). The cost is the squared Euclidean distance divided by its median, so that ε has the same meaning across datasets.

| Name | Method (POT, `ot.da`) | Hyperparameters |
|---|---|---|
| `none` | No adaptation (baseline) | |
| `emd` | Exact OT, `EMDTransport` | |
| `sinkhorn` | Entropic OT, `SinkhornTransport` | `reg_e` (ε) |
| `sinkhorn_lpl1` | Entropic OT + class-based group-lasso, `SinkhornLpl1Transport` (Courty et al., 2017) | `reg_e`, `reg_cl` |

## Protocol

- **No target label is used before the final measurement.** `DomainSplit` has no field for the labels of the adaptation target; test labels are read only in `evaluate.py`. A test checks that flipping the test labels does not change the selected hyperparameters.
- **Hyperparameters are chosen by reverse validation** (Zhong et al., 2010), fixed before running: adapt source → target, pseudo-label the target, adapt back, score on held-out source folds.
- Digits: MNIST resized to 16×16; 2,000 source images, 1,800 USPS images for adaptation and 1,800 other USPS images for testing; PCA (50 components) fitted on source + adaptation target, never on the test target.
- **10 seeds** per condition; all methods see the same draws. Every number is a mean with a **Student 95% confidence interval**; gains over the baseline are **paired** confidence intervals (seed by seed).

## Results

### Rotated two moons

![Accuracy vs rotation](results/moons_rotation.png)

| Rotation | none | emd | sinkhorn | sinkhorn_lpl1 |
|---|---|---|---|---|
| 15° | 99.1 ± 0.3 | 96.2 ± 0.5 (−2.9 ± 0.7) | 99.0 ± 0.6 (−0.1 ± 0.6) | 98.6 ± 1.0 (−0.5 ± 1.0) |
| 30° | 93.8 ± 0.9 | 89.1 ± 0.8 (−4.7 ± 0.8) | 90.5 ± 1.4 (−3.4 ± 1.4) | 92.1 ± 2.1 (−1.7 ± 2.2) |
| 45° | 74.2 ± 2.9 | 80.8 ± 1.1 (+6.6 ± 3.4) | 83.6 ± 1.5 (+9.4 ± 2.3) | 82.7 ± 1.6 (+8.4 ± 2.0) |
| 60° | 45.1 ± 3.1 | 71.4 ± 0.8 (+26.3 ± 3.7) | **75.2 ± 1.7 (+30.1 ± 3.5)** | 74.9 ± 1.3 (+29.8 ± 3.5) |
| 90° | 18.0 ± 0.9 | 50.3 ± 1.0 (+32.4 ± 1.5) | 51.6 ± 2.3 (+33.6 ± 2.1) | 52.2 ± 1.6 (+34.2 ± 1.6) |

Target test accuracy (%), paired gain over `none` in brackets. Full table (0° to 90°): `python scripts/summarize.py moons_rotation`.

- **Small shifts (≤ 30°): OT hurts.** EMD loses on every seed at 15° and 30°: matching two independent noisy samples moves points more than the shift itself.
- **Medium shifts (45°–75°): OT helps a lot**, up to +39 pts at 75°. Sinkhorn is slightly better than EMD, which overfits the sample.
- **Large shifts (90°): OT is at chance level** (~50%). The quadratic cost favours small displacements, not rotations: half of each moon is sent to the wrong class. (Without adaptation the classes are swapped, hence 18%.)

### Target class imbalance (30° rotation)

![Effect of imbalance](results/moons_imbalance.png)

OT must transport all the mass. With a 50/50 source and a 90/10 target, part of class 1 is necessarily sent onto class 0. Balanced accuracy drops from 90.5 ± 1.4 to 79.2 ± 1.1 for Sinkhorn (−14.2 ± 1.5 pts vs baseline), while the baseline stays at 93–94%.

### MNIST → USPS

![MNIST to USPS accuracy](results/digits.png)

| Method | Accuracy | Δ vs none | Balanced accuracy | Δ vs none | ε chosen |
|---|---|---|---|---|---|
| `none` | 66.8 ± 0.6 | | 63.0 ± 0.6 | | |
| `emd` | 47.9 ± 1.3 | −18.8 ± 1.4 | 46.3 ± 1.0 | −16.7 ± 1.3 | |
| `sinkhorn` | 50.7 ± 1.1 | −16.1 ± 0.9 | 49.3 ± 0.9 | −13.7 ± 0.8 | 0.01 (10/10) |
| `sinkhorn_lpl1` | 67.5 ± 2.0 | +0.8 ± 1.9 | 66.4 ± 1.9 | **+3.3 ± 2.0** | 0.1, `reg_cl` 0.1 (10/10) |

- **Only class-regularised OT helps**, and only in balanced accuracy (+3.3 ± 2.0, better on 8 seeds out of 10); its accuracy gain is not significant.
- **EMD and Sinkhorn hurt on every seed.** On a diagnostic draw, EMD matches identical digits for only 47% of the mass, while class proportions would allow up to 91%: Euclidean distance between PCA pixel features does not bring the same digit together across domains.

**Reverse validation picks the smallest ε, whatever the grid.** It chose 0.03 when the grid stopped at 0.03; adding 0.01 to the grid, it chose 0.01 on all 10 seeds and Sinkhorn dropped from 56.9 to 50.7%. An oracle sweep (`scripts/sensitivity.py`, which reads test labels and is used for diagnosis only) shows that the reverse-validation score and test accuracy move in opposite directions:

| ε | Reverse-validation score | Test accuracy (oracle) |
|---|---|---|
| 0.01 | 76.0 ± 0.8 | 50.7 ± 1.1 |
| 0.03 | 72.9 ± 0.7 | 56.9 ± 1.3 |
| 0.1 | 64.6 ± 0.9 | **65.0 ± 1.4** |
| 0.3 | 47.2 ± 2.0 | 61.6 ± 2.3 |
| 1.0 | 34.2 ± 1.8 | 49.4 ± 1.7 |

A sharp plan (small ε) is nearly a permutation, so the round trip source → target → source is easy to invert and scores well, even when the matching is wrong. And even the oracle ε stays below the baseline (65.0 vs 66.8).

## Limitations

- Reverse validation is biased towards small ε on digits (above) and can be fooled by a class swap that the return trip swaps back (large rotations). On moons, `reg_cl` is also chosen at the lowest value of its grid (0.01) in most seeds.
- MNIST digits stay smaller than USPS digits after resizing to 16×16 (MNIST has a margin around the digit). This is part of the shift and is not corrected.
- One classifier (1-NN) and one representation (PCA of pixels). Features from a CNN trained on MNIST would likely make OT more useful.

## Layout

```
configs/                    one JSON file per experiment (grids written before running)
scripts/run_experiment.py   runs an experiment -> results/*.csv
scripts/summarize.py        Markdown tables with 95% CIs and paired gains
scripts/sensitivity.py      oracle ε sweep on digits (diagnostic only)
scripts/make_figures.py     figures -> results/*.png
src/otda/data.py            rotated two moons, MNIST/USPS
src/otda/features.py        shared PCA
src/otda/adapt.py           transport and hyperparameter selection
src/otda/evaluate.py        measurement on the target test set
src/otda/stats.py           Student and paired confidence intervals
tests/                      pytest
report/                     report: LaTeX source, figure script, PDF
```

## References

- N. Courty, R. Flamary, D. Tuia, A. Rakotomamonjy. *Optimal Transport for Domain Adaptation.* IEEE TPAMI, 2017.
- R. Flamary et al. *POT: Python Optimal Transport.* JMLR, 2021.
- G. Peyré, M. Cuturi. *Computational Optimal Transport.* Foundations and Trends in ML, 2019.
- E. Zhong et al. *Cross Validation Framework to Choose amongst Models and Datasets for Transfer Learning.* ECML PKDD, 2010.
