"""Trace les figures de results/ à partir des CSV de run_experiment.py.

    python scripts/make_figures.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from otda.adapt import transport_source  # noqa: E402
from otda.data import make_rotated_moons  # noqa: E402

RESULTS = ROOT / "results"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# Une couleur et un marqueur fixes par méthode, dans toutes les figures.
STYLES = {
    "none": ("Sans adaptation", MUTED, "o"),
    "emd": ("EMD", "#257de0", "s"),
    "sinkhorn": ("Sinkhorn", "#f47230", "^"),
    "sinkhorn_lpl1": ("Sinkhorn + classes", "#00b894", "D"),
}

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": AXIS,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlelocation": "left", "axes.titlesize": 11, "legend.frameon": False,
    "savefig.dpi": 160, "savefig.bbox": "tight",
})


def read(name: str) -> list[dict]:
    with (RESULTS / f"{name}.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["condition"] = json.loads(row["condition"])
    return rows


def save(fig, name: str) -> None:
    fig.savefig(RESULTS / name)
    plt.close(fig)
    print(f"results/{name}")


def plot_lines(rows, x_of, metric, title, xlabel, ylabel, name) -> None:
    """Moyenne sur les graines ; barres verticales = écart-type."""
    fig, ax = plt.subplots(figsize=(7, 4.2))
    xs = sorted({x_of(r["condition"]) for r in rows})
    pas = xs[1] - xs[0]
    for i, (method, (label, color, marker)) in enumerate(STYLES.items()):
        values = [
            [float(r[metric]) for r in rows if r["method"] == method and x_of(r["condition"]) == x]
            for x in xs
        ]
        ax.errorbar(
            np.array(xs) + (i - 1.5) * 0.05 * pas,  # léger décalage : barres lisibles
            np.mean(values, axis=1), yerr=np.std(values, axis=1, ddof=1),
            label=label, color=color, marker=marker, markersize=7, linewidth=2,
            elinewidth=1, markeredgecolor="white",
        )
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel, xticks=xs)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="best")
    save(fig, name)


def plot_digits(rows) -> None:
    """Un point par graine, trait = moyenne."""
    fig, ax = plt.subplots(figsize=(7, 3))
    for i, (method, (label, color, marker)) in enumerate(STYLES.items()):
        acc = np.array([float(r["accuracy"]) for r in rows if r["method"] == method])
        ax.scatter(acc, np.full(len(acc), i), s=50, color=color, marker=marker,
                   edgecolor="white", zorder=3)
        ax.plot([acc.mean()] * 2, [i - 0.28, i + 0.28], color=INK, linewidth=2, zorder=4)
        ax.text(acc.mean(), i - 0.34, f"{acc.mean():.1%}".replace(".", ","),
                ha="center", va="bottom", fontsize=9)
    ax.set_yticks(range(len(STYLES)), [label for label, _, _ in STYLES.values()], color=INK)
    ax.set_ylim(len(STYLES) - 0.5, -0.75)
    ax.set(title="MNIST → USPS : accuracy sur la cible de test (un point par graine)",
           xlabel="Accuracy")
    ax.grid(axis="y", visible=False)
    save(fig, "digits.png")


def plot_moons_example(angle: float = 40) -> None:
    """Un tirage : la source avant et après transport, sur la cible non étiquetée."""
    split = make_rotated_moons(angle, np.random.default_rng(0))
    panels = {
        "none": {}, "emd": {}, "sinkhorn": {"reg_e": 0.03},
        "sinkhorn_lpl1": {"reg_e": 0.03, "reg_cl": 0.1},
    }
    fig, axes = plt.subplots(1, 4, figsize=(13, 3), sharex=True, sharey=True)
    for ax, (method, params) in zip(axes, panels.items()):
        X = transport_source(split.Xs, split.ys, split.Xt_adapt, method, **params)
        ax.scatter(*split.Xt_adapt.T, s=14, color="#c2c2c2", label="Cible (sans étiquettes)")
        for classe, color, marker in [(0, "#257de0", "o"), (1, "#f47230", "^")]:
            ax.scatter(*X[split.ys == classe].T, s=22, color=color, marker=marker,
                       edgecolor="white", linewidth=0.5, label=f"Source, classe {classe}")
        ax.set_title(STYLES[method][0])
        ax.set_aspect("equal")
        ax.grid(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.1))
    fig.suptitle(f"Source transportée sur la cible tournée de {angle:.0f}°", x=0.125, y=1.02, ha="left")
    save(fig, "moons_example.png")


def part_classe_0(condition: dict) -> float:
    n0, n1 = condition["target_class_counts"]
    return round(100 * n0 / (n0 + n1))


def main() -> None:
    plot_moons_example()
    plot_lines(
        read("moons_rotation"), lambda c: c["angle_deg"], "accuracy",
        "Deux lunes : accuracy selon l'angle (moyenne ± écart-type)",
        "Rotation de la cible (degrés)", "Accuracy", "moons_rotation.png",
    )
    plot_lines(
        read("moons_imbalance"), part_classe_0, "balanced_accuracy",
        "Deux lunes à 30° : effet du déséquilibre de la cible (moyenne ± écart-type)",
        "Part de la classe 0 dans la cible (%), source à 50 %", "Balanced accuracy",
        "moons_imbalance.png",
    )
    plot_digits(read("digits"))


if __name__ == "__main__":
    main()
