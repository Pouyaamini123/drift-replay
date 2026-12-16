"""Clock comparison (task K2): clock in {1, 32}, delta=0.002, 10 seeds.

Run from the repository root:  python -m detectors_and_knn.sweep_clock
Writes results/results_clock_sweep.csv.
"""
from pathlib import Path

import pandas as pd

from detectors_and_knn.run_adwin import run

RESULTS = Path(__file__).resolve().parents[1] / "results"


def main():
    rows = []
    for clock in [1, 32]:
        for seed in range(10):
            r = run(delta=0.002, clock=clock, seed=seed)
            rows.append({k: r[k] for k in
                         ("delta", "clock", "seed", "n_alarms", "false_alarms",
                          "detection_delay", "second_alarm_offset")})
    df = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "results_clock_sweep.csv", index=False)
    print(df.groupby("clock").agg(
        alarms_mean=("n_alarms", "mean"),
        fa_mean=("false_alarms", "mean"),
        delay_mean=("detection_delay", "mean"),
        delay_std=("detection_delay", "std"),
        delay_count=("detection_delay", "count"),
    ))
    for c in [1, 32]:
        vals = sorted(df.loc[df.clock == c, "detection_delay"].dropna().unique().tolist())
        print(f"clock={c}: {vals}")


if __name__ == "__main__":
    main()