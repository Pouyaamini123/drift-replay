"""Ten-seed sweep for budget-constrained approximate SAM-kNN."""

from pathlib import Path

import pandas as pd

from core import load_config
from detectors_and_knn.run_samknn import run

RESULTS = Path(__file__).resolve().parents[1] / "results"


def main():
    cfg = load_config()
    rows = []

    for seed in range(10):
        result = run(
            seed=seed,
            stm_size=200,
            ltm_size=cfg.B - 200,
        )

        rows.append({
            key: value
            for key, value in result.items()
            if key != "errors"
        })

    df = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)

    output = RESULTS / "results_samknn_sweep_budget1000.csv"
    df.to_csv(output, index=False)

    print(f"Saved: {output}")
    print("\nSAM-kNN results (10 seeds):")
    print(
        df[["accuracy", "acc_before", "acc_after", "max_stored_samples"]]
        .agg(["mean", "std"])
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    main()
