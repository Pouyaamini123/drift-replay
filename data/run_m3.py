"""M3: audit the Victoria prefix and the one-step persistence baseline on dev."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from data.electricity import DEFAULT_PATH, FEATURE_NAMES, load_electricity

BOUNDARY = 17_424  # Number of rows, inclusive through row 17,424 in one-based notation.
VICTORIA = ("vicprice", "vicdemand", "transfer")
OUT = Path("results/electricity")


def feature_stats(values, boundary):
    """Check each feature independently, including its first observed departure."""
    rows = []
    for name in VICTORIA:
        column = values[name].to_numpy()
        changed = np.flatnonzero(column != column[0])
        first_change = int(changed[0] + 1) if changed.size else None
        for segment, x in (("prefix", column[:boundary]), ("suffix", column[boundary:])):
            unique = len(np.unique(x))
            rows.append({
                "feature": name, "segment": segment, "rows": len(x), "unique": unique,
                "mean": float(x[0] if unique == 1 else x.mean()),
                "population_std": 0.0 if unique == 1 else float(x.std()),
                "min": float(x.min()), "max": float(x.max()),
                "first_change_row_full_dev": first_change,
            })
    return pd.DataFrame(rows)


def persistence(y, segment, start, stop):
    """Evaluate pairs entirely within zero-based rows [start, stop)."""
    pred, target = y[start:stop - 1], y[start + 1:stop]
    dd, du, ud, uu = np.bincount(2 * pred + target, minlength=4).tolist()
    return {
        "segment": segment, "first_row": start + 1, "last_row": stop,
        "pairs": len(target), "correct": dd + uu, "switches": du + ud,
        "down_down": dd, "down_up": du, "up_down": ud, "up_up": uu,
        "accuracy": float(np.mean(target == pred)),
        "macro_f1": float(f1_score(target, pred, labels=[0, 1], average="macro", zero_division=0)),
    }


def analyze(values, y, boundary):
    if len(values) != len(y) or not 2 <= boundary <= len(y) - 2:
        raise ValueError("Need aligned data and at least two rows per segment")
    features = feature_stats(values, boundary)
    metrics = pd.DataFrame([
        persistence(y, "all_dev", 0, len(y)),
        persistence(y, "prefix", 0, boundary),
        persistence(y, "suffix", boundary, len(y)),
    ])
    scores = metrics.set_index("segment")
    verified = bool((features.first_change_row_full_dev == boundary + 1).all())
    summary = {
        "dev_rows": len(y), "prefix_rows": boundary, "suffix_rows": len(y) - boundary,
        "all_three_first_change_at_boundary_plus_one": verified,
        "boundary_pair_only_in_all_dev": {
            "input_row": boundary, "target_row": boundary + 1,
            "correct": bool(y[boundary - 1] == y[boundary]),
        },
        "suffix_minus_prefix_accuracy_pp": float(
            100 * (scores.loc["suffix", "accuracy"] - scores.loc["prefix", "accuracy"])
        ),
        "persistence": metrics.to_dict(orient="records"),
    }
    return features, metrics, summary


def full_windows(x, size):
    """Use complete blocks for the figure only, to compare equal sample sizes."""
    ends = np.arange(size, len(x) + 1, size)
    means = x[:len(ends) * size].reshape(-1, size).mean(axis=1)
    return ends, means


def plot_features(values, y, boundary, path):
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter, StrMethodFormatter

    fig = Figure(figsize=(11, 8), facecolor="white")
    axes = fig.subplots(4, 1, sharex=True)
    fig.subplots_adjust(left=0.105, right=0.96, top=0.813, bottom=0.11, hspace=0.52)
    navy, teal, amber = "#172F46", "#007D79", "#B6501E"
    fig.text(0.105, 0.934, "Electricity   /   Victoria features and persistence",
             fontsize=18, color=navy, weight="bold")
    fig.text(0.105, 0.887, "Dev   •   Complete windows only   •   48-row feature means   •   "
             "336-pair persistence accuracy", fontsize=11, color="#476176")
    for ax, name in zip(axes, ["VICprice", "VICdemand", "Transfer", "Persistence"]):
        ax.axvspan(1, boundary + 0.5, color="#EDF3F7")
        ax.axvline(boundary + 0.5, lw=1.3, ls="--", color=amber)
        ax.set_title(name, loc="left", fontsize=11, color=navy, weight="bold", pad=6)
        ax.grid(axis="y", color="#D8E2EA", lw=0.7)
        ax.tick_params(length=0, pad=6, labelsize=9, colors=navy)
        ax.spines[:].set_visible(False)
    axes[0].text(boundary + 0.5, 1.07, f"After row {boundary:,}", ha="center",
                 transform=axes[0].get_xaxis_transform(), color=amber, fontsize=10)
    for start, stop, color in [(0, boundary, navy), (boundary, len(y), teal)]:
        for ax, name in zip(axes, VICTORIA):
            x = values[name].to_numpy()[start:stop]
            ends, means = full_windows(x, 48)
            ax.plot(start + ends, means, lw=1.25, color=color)
        hits = y[start + 1:stop] == y[start:stop - 1]
        ends, accuracy = full_windows(hits, 336)
        axes[3].plot(start + 1 + ends, accuracy, color=color, lw=1.45)
    axes[3].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[3].xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axes[3].set_xlim(1, len(y))
    axes[3].set_xlabel("Last source row in each window", color=navy, labelpad=10)
    fig.savefig(path, dpi=150)


def run(path=DEFAULT_PATH, out=OUT):
    X, y = load_electricity(path)
    values = pd.DataFrame(X, columns=FEATURE_NAMES)
    features, metrics, summary = analyze(values, y, BOUNDARY)
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    features.to_csv(out / "victoria_analysis.csv", index=False, float_format="%.10f")
    metrics.to_csv(out / "persistence_results.csv", index=False, float_format="%.8f")
    (out / "m3_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8")
    plot_features(values, y, BOUNDARY, out / "victoria_features.png")
    print(features[["feature", "segment", "rows", "unique", "first_change_row_full_dev"]]
          .to_string(index=False))
    print(metrics[["segment", "pairs", "switches", "accuracy", "macro_f1"]].to_string(index=False))
    if not summary["all_three_first_change_at_boundary_plus_one"]:
        print("Warning: observed changes differ from the proposed boundary. Check the source.")
    print(f"Saved to {out}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    run(args.path, args.out)
