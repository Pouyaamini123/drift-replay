"""Ten seeds for the approximate SAM-kNN with STM=50 (task K3).

Run from the repository root:  python -m detectors_and_knn.sweep_samknn
Writes results/results_samknn_sweep.csv.
"""
from pathlib import Path

import pandas as pd

from detectors_and_knn.run_samknn import run

RESULTS = Path(__file__).resolve().parents[1] / "results"


def main():
    rows = [{k: v for k, v in run(seed=s).items() if k != "errors"} for s in range(10)]
    df = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "results_samknn_sweep.csv", index=False)
    print(df.to_string(index=False))
    print("\nmean and std:")
    print(df[["accuracy", "acc_before", "acc_after"]].agg(["mean", "std"]).round(4))


if __name__ == "__main__":
    main()