"""Lance une expérience décrite par un fichier JSON et écrit results/<nom>.csv.

    python scripts/run_experiment.py configs/moons_rotation.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed, parallel_config

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from otda.data import load_digits_raw, make_mnist_usps, make_rotated_moons  # noqa: E402
from otda.evaluate import evaluate_method  # noqa: E402
from otda.features import reduce_pca  # noqa: E402
from otda.stats import mean_ci  # noqa: E402

DATA_DIR = str(ROOT / "data")


def make_split(config: dict, condition: dict, seed: int):
    rng = np.random.default_rng(seed)
    if config["dataset"] == "moons":
        return make_rotated_moons(rng=rng, **condition)
    if config["dataset"] == "digits":
        split = make_mnist_usps(rng, root=DATA_DIR, **condition)
        return reduce_pca(split, config["n_components"])
    raise ValueError(f"dataset inconnu : {config['dataset']!r}")


def run_one(config: dict, condition: dict, seed: int) -> list[dict]:
    """Toutes les méthodes sur le même tirage : les comparaisons sont appariées."""
    split = make_split(config, condition, seed)
    rows = []
    for method, grid in config["grids"].items():
        result = evaluate_method(split, method, grid, seed)
        result["params"] = json.dumps(result["params"])
        rows.append({"condition": json.dumps(condition), "seed": seed, **result})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))

    if config["dataset"] == "digits":
        load_digits_raw(DATA_DIR)  # crée le cache avant de lancer les processus

    debut = time.time()
    # Un thread de calcul par processus, pour ne pas saturer la machine.
    with parallel_config(backend="loky", n_jobs=args.jobs, inner_max_num_threads=1):
        blocks = Parallel(verbose=1)(
            delayed(run_one)(config, condition, seed)
            for condition in config["conditions"]
            for seed in config["seeds"]
        )
    rows = [row for block in blocks for row in block]

    out = ROOT / "results" / f"{args.config.stem}.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    groups = defaultdict(list)
    for row in rows:
        groups[row["condition"], row["method"]].append(
            (row["accuracy"], row["balanced_accuracy"])
        )
    print(f"{'condition':<56}{'méthode':<15}{'accuracy (IC 95 %)':<20}balanced accuracy")
    for (condition, method), values in groups.items():
        values = np.array(values)
        acc, h_acc = mean_ci(values[:, 0])
        bal, h_bal = mean_ci(values[:, 1])
        print(f"{condition:<56}{method:<15}{acc:.3f} ± {h_acc:.3f}       {bal:.3f} ± {h_bal:.3f}")
    print(f"{len(rows)} lignes -> {out.relative_to(ROOT)} ({time.time() - debut:.0f} s)")


if __name__ == "__main__":
    main()
