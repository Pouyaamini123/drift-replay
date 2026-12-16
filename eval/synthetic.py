"""Reproducible binary streams with abrupt recurring concept drift."""

import numpy as np


CONCEPTS = ("B", "A", "B", "A")
_WEIGHTS = {
    "A": np.array([1., 1., 0., 0., 0.]),
    "B": np.array([0., 0., 1., 1., 0.]),
}


def _sample(rng, concept, size, noise):
    weights = _WEIGHTS[concept]
    X = rng.uniform(0, 1, size=(size, weights.size))
    y = X @ weights > 0.5 * np.abs(weights).sum()
    y ^= rng.random(size) < noise
    return X, y.astype(int)


def generate_synthetic_stream(seed=0, n_per_block=5000, label_noise=0.05):
    """Return aligned X, y and the zero-based start indices of new blocks."""
    if n_per_block <= 0 or not 0 <= label_noise <= 1:
        raise ValueError("Block size must be positive and label noise must be in [0, 1]")
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(0,)))
    blocks = [_sample(rng, concept, n_per_block, label_noise) for concept in CONCEPTS]
    X, y = (np.concatenate(parts) for parts in zip(*blocks))
    return X, y, tuple(i * n_per_block for i in range(1, len(CONCEPTS)))


def generate_a_probe(seed=0, size=2000, label_noise=0.05):
    """Create the independent concept-A probe shared across checkpoints and models."""
    if size <= 0 or not 0 <= label_noise <= 1:
        raise ValueError("Probe size must be positive and label noise must be in [0, 1]")
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1,)))
    return _sample(rng, "A", size, label_noise)
