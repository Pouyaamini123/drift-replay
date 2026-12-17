"""M4 Electricity. Run the integrated baselines on development data only."""
import argparse
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import river

from core import load_config, pairs_from_labeled_rows, run_prequential
from data.electricity import DEFAULT_DEV_FRACTION, DEFAULT_PATH, load_electricity
from data.run_m3 import BOUNDARY
from eval.metrics import classification_metrics
from eval.run_experiments import _Persistence, _make_model

METHODS = ("persistence", "sgd", "sliding_window", "reservoir_replay", "samknn")
OUT = Path("results/electricity/m4")


def expected_gradients(method, n, cfg):
    if method == "sgd":
        return n
    if method in ("sliding_window", "reservoir_replay"):
        b = min(cfg.b, cfg.B, n)
        return b * (b + 1) // 2 + b * (n - b)
    return 0


def evaluate(method, X, y, cfg):
    """Use the team model factory, including the runner's 50/950 SAM split."""
    model = (_Persistence(y[0]) if method == "persistence"
             else _make_model(method, X.shape[1], cfg))
    result = run_prequential(model, pairs_from_labeled_rows(X, y))
    if not np.array_equal(result["y_true"], y[1:]):
        raise ValueError("Incorrect one-step alignment")
    if result["max_stored_samples"] > cfg.B:
        raise ValueError(f"{method} exceeded the sample budget")
    if result["grad_evals"] != expected_gradients(method, len(y) - 1, cfg):
        raise ValueError(f"Unexpected gradient count for {method}")
    if method == "persistence" and not np.array_equal(result["y_pred"], y[:-1]):
        raise ValueError("Persistence must predict the current label")
    return result


def score(method, segment, y, pred):
    actual = y[1:]
    changed = actual != y[:-1]
    correct = actual == pred
    return {
        "method": method, "segment": segment, "pairs": len(actual),
        **classification_metrics(actual, pred),
        "switches": int(changed.sum()), "correct_on_switch": int(correct[changed].sum()),
        "errors_on_repeat": int((~correct[~changed]).sum()),
        "switch_accuracy": float(correct[changed].mean()) if changed.any() else None,
        "repeat_accuracy": float(correct[~changed].mean()) if (~changed).any() else None,
    }


def experiment(X, y, cfg, boundary=BOUNDARY):
    """Score continuous and fresh runs. No extra updates to score a substream."""
    if len(X) != len(y) or not 2 <= boundary <= len(y) - 2:
        raise ValueError("Expected aligned inputs and at least two rows per segment")
    scores, costs = [], []
    for method in METHODS:
        for name, start in (("all_dev", 0), ("suffix_reset", boundary)):
            print(f"Running {method} / {name} ...", flush=True)
            result = evaluate(method, X[start:], y[start:], cfg)
            pred = result["y_pred"]
            scores.append(score(method, name, y[start:], pred))
            costs.append({
                "method": method, "run": name,
                **{k: result[k] for k in ("n_samples", "max_stored_samples", "grad_evals",
                                           "mean_step_time_us")},
            })
            if start == 0:
                # The team runner selects target rows, M3 requires both rows after the cut.
                for segment, offset in (("after_victoria", boundary - 1),
                                        ("suffix_continuous", boundary)):
                    scores.append(score(method, segment, y[offset:], pred[offset:]))
    return scores, costs


def verify_previous(scores, directory=Path("results/electricity")):
    """Compare only like-for-like predictions, allowing for CSV rounding."""
    table = pd.read_csv(directory / "table3_results.csv").set_index("model")
    previous = pd.read_csv(directory / "persistence_results.csv").set_index("segment")
    current = {(r["method"], r["segment"]): r for r in scores}
    checks = {}
    for key in ("accuracy", "macro_f1"):
        for method, name in (("persistence", "Persistence"), ("sgd", "Logistic SGD")):
            reference = table.loc[name, "dev_cyclic_" + key]
            value = current[method, "all_dev"][key]
            checks[f"m2_{method}_{key}"] = abs(value - reference) < 1e-7
        for segment in ("all_dev", "suffix_continuous", "suffix_reset"):
            reference = previous.loc["all_dev" if segment == "all_dev" else "suffix", key]
            value = current["persistence", segment][key]
            checks[f"m3_{segment}_{key}"] = abs(value - reference) < 1e-7
    return {name: bool(ok) for name, ok in checks.items()}


def plot_scores(frame, path):
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    fig = Figure(figsize=(12, 6), facecolor="white")
    axes = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=0.185, right=0.98, top=0.735, bottom=0.17, wspace=0.12)
    ink, gray = "#172F46", "#466073"
    fig.text(0.055, 0.914, "Electricity   /   One-step prediction on development data",
             fontsize=18, color=ink, weight="bold")
    fig.text(0.055, 0.85, "Each model predicts before learning. The second score uses the same run "
             "and keeps all earlier learning.", color=gray, fontsize=11)
    names = ["Persistence", "Logistic SGD", "Sliding window", "Reservoir replay", "Approx. SAM-kNN"]
    y = np.arange(len(names))
    for ax, metric, title in zip(axes, ["accuracy", "macro_f1"], ["Accuracy", "Macro F1"]):
        ax.set_title(title, fontsize=12, color=ink, weight="bold", loc="left")
        for segment, offset, color in [("all_dev", -0.18, "#315B91"),
                                       ("after_victoria", 0.18, "#008277")]:
            rows = frame[frame.segment == segment].set_index("method").loc[list(METHODS)]
            bars = ax.barh(y + offset, rows[metric], 0.31, color=color)
            ax.bar_label(bars, labels=[f"{v:.2%}" for v in rows[metric]],
                         fontsize=9, padding=4, color=ink)
        ax.set_xlim(0, 1.07)
        ax.set_xticks(np.arange(0, 1.01, 0.25))
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_yticks(y, names)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E2E9EF")
        ax.tick_params(length=0, pad=6, colors=ink)
        ax.spines[:].set_visible(False)
    axes[0].invert_yaxis()
    counts = frame.groupby("segment").pairs.first()
    fig.text(0.185, 0.055, f"Full dev  •  {counts['all_dev']:,} pairs", color="#315B91", weight="bold")
    fig.text(0.52, 0.055, f"Target after row {BOUNDARY:,}  •  {counts['after_victoria']:,} pairs",
             color="#008277", weight="bold")
    fig.savefig(path, dpi=150)


def save(scores, costs, cfg, out):
    checks = verify_previous(scores)
    sam = _make_model("samknn", 9, cfg)
    metadata = {
        "dataset": "OpenML 151 Electricity", "dev_fraction": DEFAULT_DEV_FRACTION,
        "boundary_rows": BOUNDARY, "features": "M1 cyclic", "seed": cfg.seed,
        "lr": cfg.lr, "alpha": cfg.alpha, "memory_capacity": cfg.B, "batch_size": cfg.b,
        "samknn": {"approximate": True, "stm": sam.stm_size, "ltm": sam.ltm_size},
        "versions": {"python": platform.python_version(), "river": river.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__},
        "segments": {
            "all_dev": "All within-dev pairs",
            "after_victoria": "Continuous, target row > 17424 (team definition)",
            "suffix_continuous": "Continuous, both rows > 17424 (M3 definition)",
            "suffix_reset": "Fresh model, both rows > 17424",
        },
    }
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(scores)
    frame.to_csv(out / "scores.csv", index=False, float_format="%.8f")
    pd.DataFrame(costs).to_csv(out / "costs.csv", index=False, float_format="%.4f")
    report = {"metadata": metadata, "checks": checks, "scores": scores, "costs": costs}
    (out / "m4_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8")
    plot_scores(frame, out / "comparison.png")
    print(frame[["method", "segment", "pairs", "accuracy", "macro_f1"]].to_string(index=False))
    print(f"Reference checks: {sum(checks.values())}/{len(checks)}. Saved to {out}")
    if not all(checks.values()):
        raise ValueError(f"Investigate mismatched M2/M3 metrics: {[k for k in checks if not checks[k]]}")


def run(path=DEFAULT_PATH, out=OUT):
    cfg = load_config()
    X, y = load_electricity(path)
    scores, costs = experiment(X, y, cfg)
    save(scores, costs, cfg, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    run(args.path, args.out)
