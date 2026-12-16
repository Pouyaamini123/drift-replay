"""Delta sweep (task K2): 4 values of delta x 10 seeds, clock=32.

Run from the repository root:  python -m detectors_and_knn.sweep_delta
Writes results/results_delta_sweep.csv.
"""
from pathlib import Path

import pandas as pd

from detectors_and_knn.run_adwin import run

RESULTS = Path(__file__).resolve().parents[1] / "results"


def main():
    rows = []
    for delta in [0.0001, 0.002, 0.01, 0.05]:
        for seed in range(10):
            r = run(delta=delta, seed=seed)
            rows.append({k: r[k] for k in
                         ("delta", "seed", "n_alarms", "false_alarms", "detection_delay")})
    df = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "results_delta_sweep.csv", index=False)
    print(df.groupby("delta").agg(
        alarms_mean=("n_alarms", "mean"),
        fa_mean=("false_alarms", "mean"),
        delay_mean=("detection_delay", "mean"),
        delay_std=("detection_delay", "std"),
    ))


if __name__ == "__main__":
    main()