"""Memory-based logistic-SGD baselines for online concept-drift experiments.

Both methods use the same LogisticSGD objective and count every per-example
training gradient through ``compute_gradient``. Their memory is bounded by
``memory_size`` and their replay batch is bounded by ``batch_size``.
"""
from collections import deque

import numpy as np

from .logreg import LogisticSGD


class SlidingWindowSGD(LogisticSGD):
    """Train on a random mini-batch from the most recent ``memory_size`` rows."""

    name = "logreg_sgd_sliding_window"

    def __init__(
        self,
        n_features: int,
        lr: float = 0.05,
        alpha: float = 1e-4,
        memory_size: int = 1000,
        batch_size: int = 32,
        seed: int = 0,
    ):
        super().__init__(n_features=n_features, lr=lr, alpha=alpha)
        self._validate_sizes(memory_size, batch_size)
        self.memory_size = int(memory_size)
        self.batch_size = int(batch_size)
        self._memory = deque(maxlen=self.memory_size)
        self._rng = np.random.default_rng(seed)

    @staticmethod
    def _validate_sizes(memory_size, batch_size):
        if int(memory_size) <= 0:
            raise ValueError("memory_size must be a positive integer")
        if int(batch_size) <= 0:
            raise ValueError("batch_size must be a positive integer")

    def update(self, x, y) -> None:
        self._memory.append((np.asarray(x, dtype=float).copy(), int(y)))
        self._train_from_memory()

    def _train_from_memory(self):
        n = min(self.batch_size, len(self._memory))
        indices = self._rng.choice(len(self._memory), size=n, replace=False)
        rows = list(self._memory)
        Xb = np.stack([rows[i][0] for i in indices])
        yb = np.asarray([rows[i][1] for i in indices], dtype=float)
        gw, gb = self.compute_gradient(Xb, yb)
        self.apply_gradient(gw, gb)

    def stored_samples(self) -> int:
        return len(self._memory)


class ReservoirReplaySGD(SlidingWindowSGD):
    """Train on uniform replay samples from a reservoir of the stream history."""

    name = "logreg_sgd_reservoir_replay"

    def __init__(
        self,
        n_features: int,
        lr: float = 0.05,
        alpha: float = 1e-4,
        memory_size: int = 1000,
        batch_size: int = 32,
        seed: int = 0,
    ):
        # Initialize the shared optimizer and RNG, then replace FIFO storage
        # with a list implementing Algorithm R reservoir sampling.
        super().__init__(n_features, lr, alpha, memory_size, batch_size, seed)
        self._memory = []
        self._seen = 0

    def update(self, x, y) -> None:
        item = (np.asarray(x, dtype=float).copy(), int(y))
        self._seen += 1
        if len(self._memory) < self.memory_size:
            self._memory.append(item)
        else:
            j = int(self._rng.integers(0, self._seen))
            if j < self.memory_size:
                self._memory[j] = item
        self._train_from_memory()
