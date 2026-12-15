import numpy as np
import pytest

from core import Config, LogisticSGD, array_stream, pairs_from_labeled_rows, run_prequential


def test_budget_check_default_ok():
    Config().check_budget()


def test_budget_check_detects_mismatch():
    with pytest.raises(ValueError):
        Config(B=999).check_budget()


def test_pairs_are_one_step_ahead():
    X = np.arange(10).reshape(5, 2)
    y = np.array([0, 1, 0, 1, 1])
    pairs = list(pairs_from_labeled_rows(X, y))
    assert len(pairs) == 4
    assert pairs[0][1] == y[1] and pairs[-1][1] == y[4]


def test_predict_before_update_and_counters():
    seen = []

    class Spy(LogisticSGD):
        def predict_proba(self, x):
            seen.append("predict")
            return super().predict_proba(x)

        def update(self, x, y):
            seen.append("update")
            super().update(x, y)

    X = np.random.default_rng(0).uniform(size=(20, 3))
    y = (X[:, 0] > 0.5).astype(int)
    res = run_prequential(Spy(3), array_stream(X, y))
    assert seen[:4] == ["predict", "update", "predict", "update"]
    assert res["grad_evals"] == 20 and res["max_stored_samples"] == 0
