"""Prequential (test-then-train) evaluation loop with budget counters."""
import time

import numpy as np


def run_prequential(model, stream, on_step=None):
    """Run one model over one stream.

    Order at every step: predict -> record -> (optional on_step hook) -> update.
    `on_step(t, x, y, y_hat, model)` is called after the prediction is recorded and
    before the label is used for learning (e.g. to feed an error to a detector).

    Returns a dict with raw per-step arrays and budget counters; the metrics module
    (eval/) turns these arrays into accuracy, macro-F1, recovery time, etc.
    """
    y_true, y_pred, step_times = [], [], []
    max_stored = 0
    for t, (x, y) in enumerate(stream):
        t0 = time.perf_counter()
        y_hat = model.predict(x)
        y_true.append(int(y))
        y_pred.append(int(y_hat))
        if on_step is not None:
            on_step(t, x, y, y_hat, model)
        model.update(x, y)
        max_stored = max(max_stored, model.stored_samples())
        step_times.append(time.perf_counter() - t0)

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    return {
        "model": getattr(model, "name", type(model).__name__),
        "n_samples": n,
        "y_true": y_true,
        "y_pred": y_pred,
        "accuracy": float((y_true == y_pred).mean()) if n else float("nan"),
        "grad_evals": int(model.grad_evals),
        "max_stored_samples": int(max_stored),
        "mean_step_time_us": float(np.mean(step_times) * 1e6) if n else float("nan"),
    }
