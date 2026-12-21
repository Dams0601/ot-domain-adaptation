"""Tableaux Markdown des résultats : moyenne ± IC 95 %, et gain apparié sur la référence.

    python scripts/summarize.py            # tous les CSV de results/
    python scripts/summarize.py digits     # un seul
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from otda.stats import mean_ci, paired_ci  # noqa: E402

METHODS = ("none", "emd", "sinkhorn", "sinkhorn_lpl1")
METRICS = ("accuracy", "balanced_accuracy")


def pct(mean: float, half: float, signed: bool = False) -> str:
    return f"{100 * mean:{'+' if signed else ''}.1f} ± {100 * half:.1f}"


def summarize(name: str) -> None:
    with (ROOT / "results" / f"{name}.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    print(f"### {name}\n")
    print("| condition | method | accuracy | Δ vs none | balanced acc. | Δ vs none | wins | params chosen |")
    print("|---|---|---|---|---|---|---|---|")
    for condition in dict.fromkeys(r["condition"] for r in rows):
        by_method = {
            m: sorted((r for r in rows if r["condition"] == condition and r["method"] == m),
                      key=lambda r: int(r["seed"]))
            for m in METHODS
        }
        base = {k: [float(r[k]) for r in by_method["none"]] for k in METRICS}
        for m, rs in by_method.items():
            vals = {k: [float(r[k]) for r in rs] for k in METRICS}
            cells = []
            for k in METRICS:
                cells.append(pct(*mean_ci(vals[k])))
                cells.append("" if m == "none" else pct(*paired_ci(vals[k], base[k]), signed=True))
            wins = "" if m == "none" else f"{sum(a > b for a, b in zip(vals['accuracy'], base['accuracy']))}/{len(rs)}"
            params = ", ".join(f"{p} ×{n}" for p, n in Counter(r["params"] for r in rs).items())
            cond = ", ".join(f"{k}={v}" for k, v in json.loads(condition).items()) or "—"
            print(f"| {cond} | {m} | {' | '.join(cells[:2])} | {' | '.join(cells[2:])} | {wins} | {params} |")
    print()


if __name__ == "__main__":
    names = sys.argv[1:] or ["moons_rotation", "moons_imbalance", "digits"]
    for name in names:
        summarize(name)
