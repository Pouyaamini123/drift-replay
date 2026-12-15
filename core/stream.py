"""Stream helpers. A stream is any iterable of (x, y) pairs, where y is the label
that x is meant to predict (for real data: X_t paired with y_{t+1})."""


def pairs_from_labeled_rows(X, y):
    """One-step-ahead pairs from a time-ordered table: yields (X[t], y[t+1])."""
    for t in range(len(X) - 1):
        yield X[t], int(y[t + 1])


def array_stream(X, y):
    """Stream from arrays that are already aligned: yields (X[i], y[i])."""
    for i in range(len(X)):
        yield X[i], int(y[i])
