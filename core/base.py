"""Common interface for every online classifier in this project.

Contract (matches section 1.3 of the proposal):
  1. predict_proba(x) / predict(x) is called with the features X_t only.
  2. After the prediction is recorded, the label is revealed and update(x, y)
     is called once. A model must never see y before predicting.
Every model counts its gradient evaluations in `grad_evals` and reports how many
samples it stores via `stored_samples()`, so that budgets can be verified.
"""
from abc import ABC, abstractmethod


class OnlineClassifier(ABC):
    name = "base"

    def __init__(self):
        self.grad_evals = 0  # total number of per-sample gradient evaluations

    @abstractmethod
    def predict_proba(self, x) -> float:
        """Return P(y = 1 | x) for a single feature vector x."""

    def predict(self, x) -> int:
        return int(self.predict_proba(x) >= 0.5)

    @abstractmethod
    def update(self, x, y) -> None:
        """Learn from the sample whose label has just been revealed."""

    def stored_samples(self) -> int:
        """Number of samples currently held in memory (0 for memoryless models)."""
        return 0
