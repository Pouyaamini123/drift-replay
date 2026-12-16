"""STM size sensitivity of the approximate SAM-kNN (task K3): STM in {50, 200, 500}, 10 seeds.

Run from the repository root:  python -m detectors_and_knn.sweep_stm
Writes results/results_stm_sweep.csv.
"""
from pathlib import Path

import pandas as pd

from detectors_and_knn.run_samknn import run

RESULTS = Path(__file__).resolve().parents[1] / "results"


def main():
    rows = []
    for stm_size in [50, 200, 500]:
        for seed in range(10):
            r = run(seed=seed, stm_size=stm_size)
            rows.append({"stm_size": stm_size, "seed": seed,
                         "accuracy": r["accuracy"], "acc_before": r["acc_before"],
                         "acc_after": r["acc_after"]})
    df = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "results_stm_sweep.csv", index=False)
    print(df.groupby("stm_size")[["accuracy", "acc_before", "acc_after"]]
            .agg(["mean", "std"]).round(4).to_string())


if __name__ == "__main__":
    main()