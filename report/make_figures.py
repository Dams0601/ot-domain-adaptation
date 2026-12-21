"""Figures du rapport (PDF vectoriel, largeur du texte LaTeX) -> report/figures/.

    python report/make_figures.py

Lit uniquement les CSV de results/ : rien n'est recalculé.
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
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from otda.stats import mean_ci  # noqa: E402

OUT = ROOT / "report" / "figures"
TEXTW = 6.69  # largeur du texte en pouces : A4, marges de 2 cm
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
STYLES = {
    "none": ("no adaptation", MUTED, "o"),
    "emd": ("EMD", "#2a78d6", "s"),
    "sinkhorn": ("Sinkhorn", "#eb6834", "^"),
    "sinkhorn_lpl1": ("Sinkhorn + class reg.", "#137a55", "D"),
}

# Latin Modern, comme le texte LaTeX, si la police est installée (paquet lmodern).
for path in Path("/usr/share/texmf/fonts/opentype/public/lm").glob("lmroman10-*.otf"):
    font_manager.fontManager.addfont(str(path))
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Latin Modern Roman", "CMU Serif", "DejaVu Serif"],
    "mathtext.fontset": "cm", "pdf.fonttype": 42,
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True, "axes.titlelocation": "left",
    "lines.linewidth": 1.2, "lines.markersize": 4.5, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def read(name: str) -> list[dict]:
    with (ROOT / "results" / f"{name}.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def curves(ax, rows, x_of, metric) -> None:
    xs = sorted({x_of(json.loads(r["condition"])) for r in rows})
    step = xs[1] - xs[0]
    for i, (method, (label, color, marker)) in enumerate(STYLES.items()):
        stats = np.array([
            mean_ci([100 * float(r[metric]) for r in rows
                     if r["method"] == method and x_of(json.loads(r["condition"])) == x])
            for x in xs
        ])
        ax.errorbar(np.array(xs) + (i - 1.5) * 0.04 * step, stats[:, 0], yerr=stats[:, 1],
                    label=label, color=color, marker=marker, markeredgecolor="white",
                    markeredgewidth=0.5, elinewidth=0.8, capsize=1.5)
    ax.set_xticks(xs)
    ax.grid(axis="x", visible=False)


def fig_moons() -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(TEXTW, 2.1), gridspec_kw={"wspace": 0.25})
    curves(a, read("moons_rotation"), lambda c: c["angle_deg"], "accuracy")
    a.set(title="(a) Target rotation", xlabel="rotation angle (degrees)", ylabel="target accuracy (%)")
    a.legend(loc="lower left")

    def share(c):
        n0, n1 = c["target_class_counts"]
        return round(100 * n0 / (n0 + n1))

    curves(b, read("moons_imbalance"), share, "balanced_accuracy")
    b.set(title="(b) Target class imbalance, 30° rotation",
          xlabel="share of class 0 in the target (%), source at 50%",
          ylabel="balanced accuracy (%)")
    fig.savefig(OUT / "moons.pdf")
    plt.close(fig)


def fig_digits() -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(TEXTW, 1.9),
                               gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.45})
    rows = read("digits")
    for i, (method, (label, color, marker)) in enumerate(STYLES.items()):
        acc = 100 * np.array([float(r["accuracy"]) for r in rows if r["method"] == method])
        mean, half = mean_ci(acc)
        a.scatter(acc, np.full(len(acc), i), s=12, color=color, marker=marker,
                  edgecolor="white", linewidth=0.4, zorder=3)
        a.errorbar(mean, i + 0.32, xerr=half, color=INK, capsize=2, elinewidth=0.8, linewidth=0)
        a.plot([mean] * 2, [i - 0.25, i + 0.25], color=INK, linewidth=1.2, zorder=4)
    a.set_yticks(range(len(STYLES)), [s[0] for s in STYLES.values()], color=INK)
    a.set_ylim(len(STYLES) - 0.45, -0.6)
    a.grid(axis="y", visible=False)
    a.set(title="(a) Target test accuracy, one dot per seed", xlabel="accuracy (%)")

    sens = read("digits_sinkhorn_sensitivity")
    eps = sorted({float(r["reg_e"]) for r in sens})
    for key, label, color, marker in [
        ("reverse_validation", "reverse-validation score", MUTED, "o"),
        ("accuracy", "target test accuracy (oracle)", STYLES["sinkhorn"][1], "^"),
    ]:
        stats = np.array([mean_ci([100 * float(r[key]) for r in sens if float(r["reg_e"]) == e])
                          for e in eps])
        b.errorbar(eps, stats[:, 0], yerr=stats[:, 1], label=label, color=color, marker=marker,
                   markeredgecolor="white", markeredgewidth=0.5, elinewidth=0.8, capsize=1.5)
    base = mean_ci([100 * float(r["accuracy"]) for r in rows if r["method"] == "none"])[0]
    b.axhline(base, color=MUTED, linewidth=0.8, linestyle="--")
    b.text(1.0, base + 1, "no adaptation", color=MUTED, fontsize=7, ha="right", va="bottom")
    b.set_xscale("log")
    b.set_xticks(eps, [f"{e:g}" for e in eps])
    b.minorticks_off()
    b.set(title=r"(b) Sinkhorn: choice of $\varepsilon$", xlabel=r"$\varepsilon$ (cost / median)",
          ylabel="%")
    b.legend(loc="lower left")
    fig.savefig(OUT / "digits.pdf")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_moons()
    fig_digits()
    print("report/figures/moons.pdf, report/figures/digits.pdf")
