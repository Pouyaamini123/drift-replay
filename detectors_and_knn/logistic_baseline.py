"""Memoryless logistic baseline on the same stream and seeds as the SAM-kNN runs (task K3).

Uses core.LogisticSGD with the shared configs/default.json (lr, alpha): one
gradient evaluation per step. See the open design question in the README.

Run from the repository root:  python -m detectors_and_knn.logistic_baseline
Writes results/results_logistic_sweep.csv.
"""
from pathlib import Path

import pandas as pd

from core import LogisticSGD, array_stream, load_config, run_prequential
from detectors_and_knn.synth import make_stream

REPO = Path(__file__).resolve().parents[1]


def run(seed, n_per_block=2000, noise=0.05):
    cfg = load_config(str(REPO / "configs" / "default.json"))
    X, y, t_change = make_stream(n_per_block=n_per_block, noise=noise, seed=seed)
    model = LogisticSGD(n_features=X.shape[1], lr=cfg.lr, alpha=cfg.alpha)
    res = run_prequential(model, array_stream(X, y))
    errors = (res["y_true"] != res["y_pred"]).astype(int)
    return {
        "seed": seed,
        "accuracy": float(round(1.0 - errors.mean(), 4)),
        "acc_before": float(round(1.0 - errors[:t_change].mean(), 4)),
        "acc_after": float(round(1.0 - errors[t_change:].mean(), 4)),
        "t_change": t_change,
    }


def main():
    rows = [run(seed) for seed in range(10)]
    df = pd.DataFrame(rows)
    (REPO / "results").mkdir(exist_ok=True)
    df.to_csv(REPO / "results" / "results_logistic_sweep.csv", index=False)
    print(df.to_string(index=False))
    print("\nmean and std:")
    print(df[["accuracy", "acc_before", "acc_after"]].agg(["mean", "std"]).round(4))


if __name__ == "__main__":
    main()