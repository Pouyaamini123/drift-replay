"""Binary logistic regression trained with online SGD (NumPy only).

Loss per sample: cross-entropy + (alpha / 2) * ||w||^2, as in section 4.4.1.
The gradient step is split into compute_gradient / apply_gradient so that
memory-based variants (sliding window, replay, DSAR) can combine several
batches before one parameter update while every gradient evaluation is counted.
"""
import numpy as np

from .base import OnlineClassifier


def _sigmoid(z):
    z = np.clip(z, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-z))


class LogisticSGD(OnlineClassifier):
    name = "logreg_sgd_no_memory"

    def __init__(self, n_features: int, lr: float = 0.05, alpha: float = 1e-4):
        super().__init__()
        self.w = np.zeros(n_features, dtype=float)
        self.b = 0.0
        self.lr = lr
        self.alpha = alpha

    # ---- prediction -------------------------------------------------------
    def predict_proba(self, x) -> float:
        return float(_sigmoid(np.dot(self.w, x) + self.b))

    def loss(self, X, y) -> float:
        """Mean cross-entropy (without the L2 term) on a batch; not counted as training."""
        p = np.clip(_sigmoid(X @ self.w + self.b), 1e-12, 1 - 1e-12)
        return float(np.mean(-y * np.log(p) - (1 - y) * np.log(1 - p)))

    # ---- learning ---------------------------------------------------------
    def compute_gradient(self, Xb, yb):
        """Mean gradient over a batch. Increments grad_evals by the batch size."""
        Xb = np.atleast_2d(np.asarray(Xb, dtype=float))
        yb = np.atleast_1d(np.asarray(yb, dtype=float))
        err = _sigmoid(Xb @ self.w + self.b) - yb
        gw = (err[:, None] * Xb).mean(axis=0) + self.alpha * self.w
        gb = float(err.mean())
        self.grad_evals += len(yb)
        return gw, gb

    def apply_gradient(self, gw, gb) -> None:
        self.w -= self.lr * gw
        self.b -= self.lr * gb

    def update(self, x, y) -> None:
        """Memoryless baseline: one SGD step on the single newly arrived sample."""
        gw, gb = self.compute_gradient(np.asarray(x)[None, :], [y])
        self.apply_gradient(gw, gb)

    # ---- helpers for the DSAR validation gate (later phases) --------------
    def get_params(self):
        return self.w.copy(), float(self.b)

    def set_params(self, params) -> None:
        self.w, self.b = params[0].copy(), float(params[1])
