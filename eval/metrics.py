"""Metrics for binary prequential predictions and known drift events."""

import numpy as np


def classification_metrics(y_true, y_pred):
    """Compute accuracy and unweighted F1 for the fixed classes 0 and 1."""
    actual, predicted = np.asarray(y_true), np.asarray(y_pred)
    if actual.ndim != 1 or actual.shape != predicted.shape or not actual.size:
        raise ValueError("Expected two nonempty, aligned vectors of labels")
    if not (np.isin(actual, (0, 1)).all() and np.isin(predicted, (0, 1)).all()):
        raise ValueError("Expected binary labels (0 and 1)")
    correct = actual == predicted
    f1 = []
    for label in (0, 1):
        support = np.count_nonzero(actual == label) + np.count_nonzero(predicted == label)
        hits = np.count_nonzero(correct & (actual == label))
        f1.append(2 * hits / support if support else 0.0)
    return {"accuracy": float(correct.mean()), "macro_f1": sum(f1) / 2}


def recovery_time(previous_correct, returning_correct, *, window=200, tail=1000, fraction=0.95):
    """Count return samples through the first qualifying full accuracy window.

    The target is a fraction of the prior same-concept block's tail accuracy.
    Return None if the concept never recovers within the returning block.
    """
    if window <= 0 or tail <= 0 or not 0 < fraction <= 1:
        raise ValueError("Expected positive window/tail sizes and a fraction in (0, 1]")
    previous = np.asarray(previous_correct, dtype=bool)[-tail:]
    current = np.asarray(returning_correct, dtype=bool)
    if not previous.size or current.size < window:
        return None
    cumulative = np.cumsum(current, dtype=int)
    counts = cumulative[window - 1:] - np.r_[0, cumulative[:-window]]
    matches = np.flatnonzero(counts / window >= fraction * previous.mean())
    return int(matches[0]) + window if matches.size else None


def forgetting(reference_accuracy, later_accuracy):
    """Return the signed accuracy drop on the same fixed probe."""
    return float(reference_accuracy - later_accuracy)


def detection_delay(alarms, start, stop):
    """Return delay to the first alarm in [start, stop), or None for a miss."""
    return min((int(alarm) - start for alarm in alarms if start <= alarm < stop), default=None)
