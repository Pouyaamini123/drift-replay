"""Delta sensitivity sweep for ADWIN (task K2).

Runs four delta values over ten seeds with clock=32.
Writes results/results_delta_sweep_review.csv.
"""
from pathlib import Path

import pandas as pd

from detectors_and_knn.run_adwin import run

RESULTS = Path(__file__).resolve().parents[1] / "results"


def main():
    rows = []

    for delta in [0.0001, 0.002, 0.01, 0.05]:
        for seed in range(10):
            result = run(delta=delta, clock=32, seed=seed)
            rows.append({
                "delta": delta,
                "clock": 32,
                "seed": seed,
                "n_alarms": result["n_alarms"],
                "false_alarms": result["false_alarms"],
                "detection_delay": result["detection_delay"],
            })

    df = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)

    output = RESULTS / "results_delta_sweep_review.csv"
    df.to_csv(output, index=False)

    print(f"Saved: {output}")
    print(
        df.groupby("delta").agg(
            alarms_mean=("n_alarms", "mean"),
            fa_mean=("false_alarms", "mean"),
            delay_mean=("detection_delay", "mean"),
            delay_std=("detection_delay", "std"),
            delay_count=("detection_delay", "count"),
        ).round(3)
    )


if __name__ == "__main__":
    main()
