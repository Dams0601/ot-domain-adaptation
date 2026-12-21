"""Sensibilité de Sinkhorn à reg_e sur MNIST -> USPS, mesurée sur la cible de test.

ORACLE : ce script lit les étiquettes de test pour CHAQUE valeur de reg_e. Il ne sert qu'à
diagnostiquer la règle de choix (validation inverse) ; aucun chiffre principal n'en vient.

    python scripts/sensitivity.py   ->  results/digits_sinkhorn_sensitivity.csv
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

from joblib import Parallel, delayed, parallel_config

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from otda.adapt import reverse_validation_score  # noqa: E402
from otda.evaluate import evaluate_method  # noqa: E402
from otda.stats import mean_ci  # noqa: E402
from run_experiment import make_split  # noqa: E402

REG_E = [0.01, 0.03, 0.1, 0.3, 1.0]


def run_seed(config: dict, seed: int) -> list[dict]:
    split = make_split(config, {}, seed)
    rows = []
    for reg_e in REG_E:
        params = {"reg_e": reg_e}
        result = evaluate_method(split, "sinkhorn", {"reg_e": [reg_e]}, seed)
        rows.append({
            "seed": seed, "reg_e": reg_e,
            "reverse_validation": reverse_validation_score(
                split.Xs, split.ys, split.Xt_adapt, "sinkhorn", params, seed),
            "accuracy": result["accuracy"],
            "balanced_accuracy": result["balanced_accuracy"],
        })
    return rows


def main() -> None:
    config = json.loads((ROOT / "configs" / "digits.json").read_text(encoding="utf-8"))
    with parallel_config(backend="loky", n_jobs=4, inner_max_num_threads=1):
        blocks = Parallel()(delayed(run_seed)(config, s) for s in config["seeds"])
    rows = [r for b in blocks for r in b]
    out = ROOT / "results" / "digits_sinkhorn_sensitivity.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("| reg_e | reverse validation score | target test accuracy (oracle) |")
    print("|---|---|---|")
    for reg_e in REG_E:
        sel = [r for r in rows if r["reg_e"] == reg_e]
        rv = mean_ci([r["reverse_validation"] for r in sel])
        acc = mean_ci([r["accuracy"] for r in sel])
        print(f"| {reg_e} | {100 * rv[0]:.1f} ± {100 * rv[1]:.1f} | {100 * acc[0]:.1f} ± {100 * acc[1]:.1f} |")


if __name__ == "__main__":
    main()
