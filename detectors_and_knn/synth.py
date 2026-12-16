import numpy as np


def make_stream(n_per_block=2000, noise=0.05, seed=42):
    """
    Generate a synthetic A -> B concept-drift stream.

    Features:
        X ~ Uniform([-1, 1]^5)

    Concept A:
        y = 1 if X @ w_a > 0 else 0

    Concept B:
        y = 1 if X @ w_b > 0 else 0

    Label noise:
        A fraction of labels is randomly flipped.

    Args:
        n_per_block: Number of samples in each concept block.
        noise: Probability of flipping each label.
        seed: Random seed for reproducibility.

    Returns:
        X: Feature matrix.
        y: Binary labels.
        t_change: Index where concept B begins.
    """
    if not isinstance(n_per_block, int) or isinstance(n_per_block, bool) or n_per_block < 1:
        raise ValueError("n_per_block must be a positive integer")

    if not 0 <= noise <= 1:
        raise ValueError("noise must be between 0 and 1")

    rng = np.random.default_rng(seed)
    d = 5

    w_a = np.array([1.0, 1.0, 0.0, 0.0, 0.0])
    w_b = np.array([-1.0, 1.0, 0.0, 0.0, 0.0])

    n = 2 * n_per_block
    X = rng.uniform(-1, 1, size=(n, d))
    y = np.empty(n, dtype=int)

    y[:n_per_block] = (X[:n_per_block] @ w_a > 0).astype(int)
    y[n_per_block:] = (X[n_per_block:] @ w_b > 0).astype(int)

    flip = rng.random(n) < noise
    y[flip] = 1 - y[flip]

    t_change = n_per_block
    return X, y, t_change


if __name__ == "__main__":
    X, y, t_change = make_stream()
    print("shape:", X.shape, "t_change:", t_change, "mean(y):", y.mean().round(3))
