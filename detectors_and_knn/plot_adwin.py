"""Plot the rolling error rate with ADWIN alarms (seed 42, delta 0.002, clock 32).

Run from the repository root:  python -m detectors_and_knn.plot_adwin
Saves report/figures/adwin_alarms.png.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from detectors_and_knn.run_adwin import simulate

OUT = Path(__file__).resolve().parents[1] / "report" / "figures"


def main(window=100):
    errors, alarms, t_change = simulate(delta=0.002, clock=32, seed=42)
    roll = np.convolve(errors, np.ones(window) / window, mode="valid")

    plt.figure(figsize=(10, 4))
    plt.plot(np.arange(window - 1, len(errors)), roll,
             label=f"error rate (window {window})")
    plt.axvline(t_change, color="k", linestyle="--", label="change point")
    for a in alarms:
        plt.axvline(a, color="r", alpha=0.4)
    plt.xlabel("step")
    plt.ylabel("error rate")
    plt.legend()
    plt.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT / "adwin_alarms.png", dpi=150)
    print("saved", OUT / "adwin_alarms.png")


if __name__ == "__main__":
    main()