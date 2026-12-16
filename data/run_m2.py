"""Re-run Table 3 on development data and compare frozen vs online logistic SGD."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import river
from river import naive_bayes, tree
from sklearn.metrics import f1_score

from core import LogisticSGD, load_config, pairs_from_labeled_rows, run_prequential
from data.electricity import DEFAULT_DEV_FRACTION, DEFAULT_PATH, load_electricity

# Full-stream numbers transcribed from the phase 1 proposal, Table 3.
PHASE1 = {
    "Always DOWN": 0.5755,
    "Gaussian NB": 0.7312,
    "Hoeffding Tree": 0.7633,
    "Logistic SGD": 0.8223,
    "Persistence": 0.8533,
}


def scores(truth, pred):
    return {
        "accuracy": float(np.mean(truth == pred)),
        "predicted_up": int(np.count_nonzero(pred == 1)),
        "macro_f1": float(f1_score(truth, pred, labels=[0, 1], average="macro", zero_division=0)),
    }


def river_predictions(model, X, y):
    """Use DOWN if the untrained model abstains. Record before learning."""
    pred = np.empty(len(y) - 1, dtype=int)
    for i, (x, target) in enumerate(pairs_from_labeled_rows(X, y)):
        features = dict(enumerate(x.tolist()))
        guess = model.predict_one(features)
        pred[i] = 0 if guess is None else int(guess)
        model.learn_one(features, target)
    return pred


def table_scores(X, y, cfg):
    model = LogisticSGD(X.shape[1], lr=cfg.lr, alpha=cfg.alpha)
    result = run_prequential(model, pairs_from_labeled_rows(X, y))
    truth = result["y_true"]
    predictions = {
        "Always DOWN": np.zeros_like(truth),
        "Gaussian NB": river_predictions(naive_bayes.GaussianNB(), X, y),
        "Hoeffding Tree": river_predictions(tree.HoeffdingTreeClassifier(), X, y),
        "Logistic SGD": result["y_pred"],
        "Persistence": y[:-1],
    }
    return {name: scores(truth, pred) for name, pred in predictions.items()}


def table3(raw, cyclic, y, cfg):
    by_input = {"raw": table_scores(raw, y, cfg), "cyclic": table_scores(cyclic, y, cfg)}
    rows = []
    for model, original in PHASE1.items():
        row = {"model": model, "phase1_full_accuracy": original, "dev_pairs": len(y) - 1}
        for encoding, results in by_input.items():
            for metric in ("accuracy", "macro_f1"):
                row[f"dev_{encoding}_{metric}"] = results[model][metric]
        row["accuracy_change_pp"] = 100 * (row["dev_cyclic_accuracy"] - row["dev_raw_accuracy"])
        rows.append(row)
    return pd.DataFrame(rows)


def frozen_online(X, y, cfg, warmup, window):
    """Train once, then score both branches on exactly the same subsequent pairs."""
    if not 0 < warmup < len(y) - 1:
        raise ValueError("warmup must leave at least one pair for evaluation")
    if window < 1:
        raise ValueError("window must be positive")

    online = LogisticSGD(X.shape[1], lr=cfg.lr, alpha=cfg.alpha)
    # N pairs use rows 0..N. Row N is also the first evaluation input.
    run_prequential(online, pairs_from_labeled_rows(X[:warmup + 1], y[:warmup + 1]))
    frozen = LogisticSGD(X.shape[1], lr=cfg.lr, alpha=cfg.alpha)
    frozen.set_params(online.get_params())
    fixed = []

    def record_frozen(t, x, target, prediction, model):
        fixed.append(frozen.predict(x))

    stream = pairs_from_labeled_rows(X[warmup:], y[warmup:])
    result = run_prequential(online, stream, on_step=record_frozen)
    truth, adaptive = result["y_true"], result["y_pred"]
    fixed = np.asarray(fixed)
    stats = {
        "warmup_pairs": warmup,
        "evaluated_pairs": len(truth),
        "window_pairs": window,
        "frozen": scores(truth, fixed),
        "online": scores(truth, adaptive),
        "persistence": scores(truth, y[warmup:-1]),
        "actual_up": int(truth.sum()),
        "post_warmup_updates": {"frozen": frozen.grad_evals, "online": online.grad_evals - warmup},
    }
    stats["online_minus_frozen_pp"] = 100 * (stats["online"]["accuracy"] - stats["frozen"]["accuracy"])
    rows = []
    for start in range(0, len(truth), window):
        stop = min(start + window, len(truth))
        sl = slice(start, stop)
        rows.append({
            "first_pair": warmup + start + 1, "last_pair": warmup + stop, "n_pairs": stop - start,
            "frozen_accuracy": np.mean(fixed[sl] == truth[sl]),
            "online_accuracy": np.mean(adaptive[sl] == truth[sl]),
        })
    return stats, pd.DataFrame(rows)


def run(path, out, *, warmup=5000, window=500):
    cfg = load_config()
    raw, raw_y = load_electricity(path, encoding="raw")
    cyclic, y = load_electricity(path)
    if not np.array_equal(raw_y, y) or not np.array_equal(raw[:, 2:], cyclic[:, 4:]):
        raise ValueError("Raw and cyclic views must refer to identical dev rows")
    stats, windows = frozen_online(cyclic, y, cfg, warmup, window)
    table = table3(raw, cyclic, y, cfg)
    summary = {
        "source": "OpenML 151", "dev_fraction": DEFAULT_DEV_FRACTION, "dev_rows": len(y),
        "dev_pairs": len(y) - 1, "lr": cfg.lr, "alpha": cfg.alpha, "river": river.__version__,
        "table3": table.to_dict(orient="records"), "cyclic_logistic": stats,
    }
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "table3_results.csv", index=False, float_format="%.8f")
    windows.to_csv(out / "frozen_vs_online.csv", index=False, float_format="%.8f")
    (out / "m2_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8")
    plot_comparison(windows, stats, out / "frozen_vs_online.png")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print(f"After {warmup:,} warm-up pairs: Frozen {stats['frozen']['accuracy']:.2%}, "
          f"Online {stats['online']['accuracy']:.2%} ({stats['evaluated_pairs']:,} pairs)")
    print(f"Saved to {out}")
    return summary


def plot_comparison(windows, stats, path):
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter, StrMethodFormatter

    navy, teal, amber = "#172F46", "#007D79", "#B6501E"
    fig = Figure(figsize=(11, 5.8), facecolor="white")
    ax = fig.add_axes([0.08, 0.17, 0.89, 0.57])
    fig.text(0.08, 0.92, "Electricity   /   Frozen and online logistic regression",
             fontsize=18, weight="bold", color=navy)
    fig.text(0.08, 0.855, f"Development stream   •   {stats['warmup_pairs']:,} shared training pairs"
             f"   •   {stats['evaluated_pairs']:,} evaluation pairs   •   Cyclic features",
             fontsize=11, color="#476176")
    for x, name, color in [(0.08, "online", teal), (0.32, "frozen", amber)]:
        fig.text(x, 0.78, f"{name.title()}   {stats[name]['accuracy']:.2%}",
                 fontsize=13, weight="bold", color=color)
        ax.plot(windows.last_pair, windows[f"{name}_accuracy"], lw=2, marker="o",
                markersize=3, color=color)
    fig.text(0.62, 0.78, f"Online minus frozen   {stats['online_minus_frozen_pp']:+.2f} pp",
             fontsize=12, color=navy)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_ylim(max(0, ax.get_ylim()[0] - 0.02), min(1, ax.get_ylim()[1] + 0.02))
    ax.set_xlim(stats["warmup_pairs"], windows.last_pair.iloc[-1])
    ax.grid(axis="y", color="#DAE3E9")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7, colors=navy)
    fig.text(0.08, 0.044, f"Accuracy per non-overlapping window of {stats['window_pairs']:,} pairs."
             f"  Horizontal axis shows the last pair in each window."
             f"  Final window: {int(windows.n_pairs.iloc[-1]):,} pairs.",
             color="#476176", fontsize=9)
    fig.savefig(path, dpi=160)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--out", type=Path, default=Path("results/electricity"))
    parser.add_argument("--warmup", type=int, default=5000, help="Initial training pairs")
    parser.add_argument("--window", type=int, default=500, help="Pairs per disjoint window")
    args = parser.parse_args()
    run(args.path, args.out, warmup=args.warmup, window=args.window)
