"""Budget-equal STM sensitivity sweep for approximate SAM-kNN.

Run from the repository root:
    python -m detectors_and_knn.sweep_stm

Writes results/results_stm_sweep_budget1000.csv.
"""
from pathlib import Path

import pandas as pd

from core import load_config
from detectors_and_knn.run_samknn import run

RESULTS = Path(__file__).resolve().parents[1] / "results"


def main():
    cfg = load_config()
    rows = []

    for stm_size in [50, 200, 500]:
        ltm_size = cfg.B - stm_size

        for seed in range(10):
            result = run(
                seed=seed,
                stm_size=stm_size,
                ltm_size=ltm_size,
            )
            rows.append({
                "stm_size": stm_size,
                "ltm_size": ltm_size,
                "seed": seed,
                "memory_budget": cfg.B,
                "max_stored_samples": result["max_stored_samples"],
                "accuracy": result["accuracy"],
                "acc_before": result["acc_before"],
                "acc_after": result["acc_after"],
            })

    df = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    output = RESULTS / "results_stm_sweep_budget1000.csv"
    df.to_csv(output, index=False)

    print(f"Saved: {output}")
    print("\nResults by STM size:")
    print(
        df.groupby(["stm_size", "ltm_size"])[
            ["accuracy", "acc_before", "acc_after", "max_stored_samples"]
        ].agg(["mean", "std"]).round(4).to_string()
    )


if __name__ == "__main__":
    main()
