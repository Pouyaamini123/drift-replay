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


def test_compute_gradient_matches_finite_difference():
    """The analytical batch gradient must match the regularized objective."""
    model = LogisticSGD(n_features=2, lr=0.1, alpha=0.03)
    model.w = np.array([0.2, -0.4], dtype=float)
    model.b = 0.1
    X = np.array([[1.0, 2.0], [-1.0, 0.5], [0.3, -0.2]])
    y = np.array([1.0, 0.0, 1.0])

    gw, gb = model.compute_gradient(X, y)
    assert model.grad_evals == len(y)

    def objective(w, b):
        z = X @ w + b
        p = 1.0 / (1.0 + np.exp(-z))
        p = np.clip(p, 1e-12, 1.0 - 1e-12)
        ce = np.mean(-y * np.log(p) - (1.0 - y) * np.log(1.0 - p))
        return ce + 0.5 * model.alpha * np.dot(w, w)

    eps = 1e-6
    numeric_gw = np.empty_like(model.w)
    for j in range(len(model.w)):
        w_plus, w_minus = model.w.copy(), model.w.copy()
        w_plus[j] += eps
        w_minus[j] -= eps
        numeric_gw[j] = (objective(w_plus, model.b) - objective(w_minus, model.b)) / (2 * eps)
    numeric_gb = (objective(model.w, model.b + eps) - objective(model.w, model.b - eps)) / (2 * eps)

    np.testing.assert_allclose(gw, numeric_gw, rtol=1e-5, atol=1e-7)
    assert gb == pytest.approx(numeric_gb, rel=1e-5, abs=1e-7)


def test_batch_gradient_counter_counts_examples_not_calls():
    model = LogisticSGD(n_features=2)
    X = np.ones((5, 2))
    y = np.array([0, 1, 0, 1, 1])
    model.compute_gradient(X, y)
    model.compute_gradient(X[:2], y[:2])
    assert model.grad_evals == 7


def test_prequential_hook_runs_after_prediction_before_update():
    events = []

    class Spy(LogisticSGD):
        def predict(self, x):
            events.append("predict")
            return super().predict(x)

        def update(self, x, y):
            events.append("update")
            super().update(x, y)

    def hook(t, x, y, y_hat, model):
        events.append("hook")

    X = np.array([[0.0], [1.0]])
    y = np.array([0, 1])
    run_prequential(Spy(1), array_stream(X, y), on_step=hook)
    assert events == ["predict", "hook", "update", "predict", "hook", "update"]


def test_prequential_empty_stream_returns_nan_metrics_without_crashing():
    model = LogisticSGD(n_features=2)
    result = run_prequential(model, [])
    assert result["n_samples"] == 0
    assert result["grad_evals"] == 0
    assert np.isnan(result["accuracy"])
    assert np.isnan(result["mean_step_time_us"])


def test_sliding_window_respects_memory_and_gradient_budgets():
    from core import SlidingWindowSGD

    model = SlidingWindowSGD(2, memory_size=5, batch_size=3, seed=7)
    for i in range(12):
        model.update(np.array([float(i), 1.0]), i % 2)
    assert model.stored_samples() == 5
    assert model.grad_evals == sum(min(3, i + 1) for i in range(12))


def test_reservoir_replay_respects_memory_and_gradient_budgets():
    from core import ReservoirReplaySGD

    model = ReservoirReplaySGD(2, memory_size=4, batch_size=2, seed=11)
    for i in range(20):
        model.update(np.array([float(i), 1.0]), i % 2)
    assert model.stored_samples() == 4
    assert model.grad_evals == sum(min(2, i + 1) for i in range(20))
    assert model._seen == 20


def test_memory_baselines_use_partial_batch_during_warmup():
    from core import ReservoirReplaySGD, SlidingWindowSGD

    for model_type in (SlidingWindowSGD, ReservoirReplaySGD):
        model = model_type(1, memory_size=10, batch_size=4, seed=0)
        model.update(np.array([1.0]), 1)
        assert model.grad_evals == 1
        model.update(np.array([2.0]), 0)
        assert model.grad_evals == 3


def test_memory_baselines_reject_nonpositive_sizes():
    from core import ReservoirReplaySGD, SlidingWindowSGD

    for model_type in (SlidingWindowSGD, ReservoirReplaySGD):
        with pytest.raises(ValueError):
            model_type(2, memory_size=0)
        with pytest.raises(ValueError):
            model_type(2, batch_size=0)
