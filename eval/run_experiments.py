"""Run baseline comparisons with the shared test-then-train loop."""

import argparse
import csv
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np

from core import (
    LogisticSGD,
    OnlineClassifier,
    array_stream,
    load_config,
    pairs_from_labeled_rows,
    run_prequential,
)

from .metrics import classification_metrics, detection_delay, forgetting, recovery_time
from .synthetic import CONCEPTS, generate_a_probe, generate_synthetic_stream


_METHODS = ("sgd", "sliding_window", "reservoir_replay", "samknn", "adwin")
_COUNTERS = ("n_samples", "grad_evals", "max_stored_samples", "mean_step_time_us")


class _Persistence(OnlineClassifier):
    """Predict the next label from the most recent observed label."""

    def __init__(self, initial_label):
        super().__init__()
        self.label = int(initial_label)

    def predict_proba(self, x):
        return float(self.label)

    def update(self, x, y):
        self.label = int(y)


def _make_model(method, n_features, cfg):
    optimizer = {"n_features": n_features, "lr": cfg.lr, "alpha": cfg.alpha}
    if method in ("sgd", "adwin"):
        return LogisticSGD(**optimizer)
    if method == "samknn":
        from detectors_and_knn.samknn_approx import SAMKNNApprox

        stm = min(50, cfg.B // 2)
        if stm < 1:
            raise ValueError("SAM-kNN needs a memory budget of at least two samples")
        return SAMKNNApprox(stm_size=stm, ltm_size=cfg.B - stm, memory_budget=cfg.B)

    from core.baselines import ReservoirReplaySGD, SlidingWindowSGD

    cls = {"sliding_window": SlidingWindowSGD, "reservoir_replay": ReservoirReplaySGD}[method]
    return cls(**optimizer, memory_size=cfg.B, batch_size=cfg.b, seed=cfg.seed)


def _probe_at_boundaries(stream, model, probe, boundaries, scores):
    X, y = probe
    for t, pair in enumerate(stream, start=1):
        yield pair
        if t in boundaries:
            snapshot = deepcopy(model)
            prediction = np.fromiter((snapshot.predict(x) for x in X), dtype=int, count=len(y))
            scores[t] = float((prediction == y).mean())


def _synthetic_metrics(result, changes, scores, alarms):
    actual, predicted = result["y_true"], result["y_pred"]
    correct = actual == predicted
    starts = (0, *changes, len(actual))
    report_start = starts[2]
    metrics = {
        **classification_metrics(actual[report_start:], predicted[report_start:]),
        **{f"stream_{key}": value for key, value in classification_metrics(actual, predicted).items()},
    }
    for block, concept in enumerate(CONCEPTS):
        start, stop = starts[block:block + 2]
        for key, value in classification_metrics(actual[start:stop], predicted[start:stop]).items():
            metrics[f"block_{block + 1}_{concept.lower()}_{key}"] = value
        if block >= 2:
            prior_start, prior_stop = starts[block - 2:block]
            metrics[f"recovery_{concept.lower()}"] = recovery_time(
                correct[prior_start:prior_stop], correct[start:stop],
            )
        if block and alarms is not None:
            metrics[f"detection_delay_{block}"] = detection_delay(alarms, start, stop)
    metrics["forgetting_a"] = forgetting(scores[starts[2]], scores[starts[3]])
    metrics["a_probe_before_b"] = scores[starts[2]]
    metrics["a_probe_after_b"] = scores[starts[3]]
    return metrics


def run_synthetic(cfg, methods=_METHODS[:3], n_seeds=10, n_per_block=5000):
    """Run each method from scratch on the same stream and probe for each seed."""
    if n_seeds <= 0:
        raise ValueError("Number of seeds must be positive")
    runs = []
    for seed in range(cfg.seed, cfg.seed + n_seeds):
        X, y, changes = generate_synthetic_stream(seed, n_per_block)
        probe = generate_a_probe(seed)
        for method in methods:
            model = _make_model(method, X.shape[1], replace(cfg, seed=seed))
            scores = {}
            stream = _probe_at_boundaries(array_stream(X, y), model, probe, changes[1:], scores)
            monitor = None
            on_step = None
            if method == "adwin":
                from detectors_and_knn.adwin_wrapper import ADWINMonitor

                monitor = ADWINMonitor()

                def on_step(t, x, y, y_hat, model):
                    monitor.update(t, int(y_hat != y))

            result = run_prequential(model, stream, on_step)
            alarms = None if monitor is None else monitor.alarms
            row = _result_row(method, seed, result)
            row.update(_synthetic_metrics(result, changes, scores, alarms))
            if alarms is not None:
                row["alarm_count"] = len(alarms)
                row["alarms"] = alarms
            runs.append(row)
    return runs


def _result_row(method, seed, result):
    return {
        "method": method,
        "seed": seed,
        **{key: result[key] for key in _COUNTERS},
    }


def _electricity_metrics(actual, predicted):
    metrics = classification_metrics(actual, predicted)
    # Pair i predicts source row i+1. The first 17,424 rows are the Victoria prefix.
    start = 17_424 - 1
    if len(actual) > start:
        for key, value in classification_metrics(actual[start:], predicted[start:]).items():
            metrics[f"after_victoria_{key}"] = value
    return metrics


def run_electricity(cfg, methods=_METHODS[:3], *, path=None, dev_fraction=0.8):
    """Evaluate once on the existing Electricity development prefix."""
    from data.electricity import load_electricity

    options = {} if path is None else {"path": path}
    X, y = load_electricity(dev_fraction=dev_fraction, **options)
    runs = []
    for method in methods:
        if method == "adwin":
            raise ValueError("Select ADWIN for synthetic streams with known drift boundaries")
        model = _make_model(method, X.shape[1], cfg)
        result = run_prequential(model, pairs_from_labeled_rows(X, y))
        runs.append({
            **_result_row(method, cfg.seed, result),
            **_electricity_metrics(result["y_true"], result["y_pred"]),
        })
    result = run_prequential(_Persistence(y[0]), pairs_from_labeled_rows(X, y))
    runs.append({
        **_result_row("persistence", cfg.seed, result),
        **_electricity_metrics(result["y_true"], result["y_pred"]),
    })
    return runs


def summarize(runs):
    """Report mean, population standard deviation and observed count by method."""
    summary = {}
    for method in dict.fromkeys(run["method"] for run in runs):
        rows = [run for run in runs if run["method"] == method]
        keys = dict.fromkeys(key for row in rows for key in row)
        metrics = {}
        for key in keys:
            if key in ("method", "seed", "alarms"):
                continue
            values = [row[key] for row in rows if row.get(key) is not None]
            metrics[key] = {
                "count": len(values),
                "mean": float(np.mean(values)) if values else None,
                "std": float(np.std(values)) if values else None,
            }
        summary[method] = metrics
    return summary


def save_results(output, runs, metadata):
    """Write per-run CSV and JSON with per-run records and method summaries."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in runs for key in row))
    with (output / "runs.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(runs)
    with (output / "results.json").open("w", encoding="utf-8") as file:
        json.dump({"metadata": metadata, "runs": runs, "summary": summarize(runs)},
                  file, indent=2, allow_nan=False)
        file.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("synthetic", "electricity"), default="synthetic")
    parser.add_argument("--methods", nargs="+", choices=_METHODS, default=_METHODS[:3])
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--n-seeds", type=int, default=10)
    parser.add_argument("--n-per-block", type=int, default=5000)
    parser.add_argument("--electricity-path", type=Path)
    parser.add_argument("--dev-fraction", type=float, default=0.8)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.seed is not None:
        cfg = replace(cfg, seed=args.seed)
    if cfg.seed < 0:
        parser.error("Seed must be nonnegative")
    if len(set(args.methods)) != len(args.methods):
        parser.error("Each method can be selected once")
    if args.dataset == "electricity" and "adwin" in args.methods:
        parser.error("Select ADWIN for synthetic streams with known drift boundaries")
    metadata = {"dataset": args.dataset, "config": cfg.to_dict(), "methods": args.methods}
    if args.dataset == "synthetic":
        runs = run_synthetic(cfg, args.methods, args.n_seeds, args.n_per_block)
        metadata.update(n_seeds=args.n_seeds, n_per_block=args.n_per_block,
                        concepts=CONCEPTS, label_noise=0.05, probe_size=2000)
    else:
        runs = run_electricity(cfg, args.methods, path=args.electricity_path,
                               dev_fraction=args.dev_fraction)
        metadata.update(dev_fraction=args.dev_fraction)
    output = args.output or Path("results") / "tmp" / args.dataset
    save_results(output, runs, metadata)
    print(f"Saved {len(runs)} runs to {output}")


if __name__ == "__main__":
    main()
