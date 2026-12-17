"""Small offline fixtures for the integrated Electricity comparison."""
import json

import numpy as np
import pandas as pd
import pytest

from core import Config
from data import run_m4 as m4
from eval import run_experiments as team


@pytest.fixture
def stream():
    rng = np.random.default_rng(16)
    return rng.normal(size=(64, 9)), rng.integers(0, 2, 64)


def test_same_predictions_as_team_runner(stream, monkeypatch):
    from data import electricity
    X, y = stream
    monkeypatch.setattr(electricity, "load_electricity", lambda **kw: stream)
    reference = team.run_electricity(Config(), methods=m4.METHODS[1:])
    scores, costs = m4.experiment(X, y, Config(), boundary=11)
    assert len(scores) == 20 and len(costs) == 10
    for row in reference:
        full = next(r for r in scores if r["method"] == row["method"] and r["segment"] == "all_dev")
        for key in ("accuracy", "macro_f1"):
            assert full[key] == row[key]


def test_two_boundary_conventions(stream, monkeypatch):
    X, y = stream
    monkeypatch.setattr(m4, "METHODS", ("persistence",))
    y[10:12] = [1, 0]
    scores, _ = m4.experiment(X, y, Config(), boundary=11)
    rows = {r["segment"]: r for r in scores}
    assert rows["after_victoria"]["pairs"] == 53
    assert rows["suffix_continuous"]["pairs"] == 52
    assert rows["after_victoria"]["switches"] == rows["suffix_continuous"]["switches"] + 1
    assert rows["suffix_reset"]["accuracy"] == rows["suffix_continuous"]["accuracy"]
    assert rows["all_dev"]["repeat_accuracy"] == 1
    assert rows["all_dev"]["switch_accuracy"] == 0


def test_team_cutoff_at_actual_row():
    y = np.arange(m4.BOUNDARY + 7) % 2
    pred = y[:-1].copy()
    pred[m4.BOUNDARY - 1] = y[m4.BOUNDARY]
    reference = team._electricity_metrics(y[1:], pred)
    offset = m4.BOUNDARY - 1
    ours = m4.score("dummy", "after_victoria", y[offset:], pred[offset:])
    assert ours["accuracy"] == reference["after_victoria_accuracy"] == 1 / 7
    assert ours["macro_f1"] == reference["after_victoria_macro_f1"]


def test_cold_restart_matches_fresh_run(stream, monkeypatch):
    X, y = stream
    monkeypatch.setattr(m4, "METHODS", ("sgd",))
    scores, costs = m4.experiment(X, y, Config(), boundary=19)
    fresh = m4.evaluate("sgd", X[19:], y[19:], Config())
    assert scores[-1] == m4.score("sgd", "suffix_reset", y[19:], fresh["y_pred"])
    assert [r["grad_evals"] for r in costs] == [63, 44]


@pytest.mark.parametrize("method", ["sliding_window", "reservoir_replay"])
def test_batch_ramp_and_memory(stream, method):
    X, y = stream
    result = m4.evaluate(method, X, y, Config(B=12, b=5))
    assert result["grad_evals"] == sum(min(t, 5) for t in range(1, 64))
    assert result["max_stored_samples"] == 12


def test_approximation_and_memory_budget(stream):
    X, y = stream
    model = team._make_model("samknn", X.shape[1], Config())
    assert (model.stm_size, model.ltm_size) == (50, 950)
    result = m4.evaluate("samknn", X, y, Config())
    assert result["max_stored_samples"] == 50 + 63
    assert result["grad_evals"] == 0


def test_empty_condition_is_not_zero():
    y = np.ones(6, dtype=int)
    row = m4.score("persistence", "all_dev", y, y[:-1])
    assert row["switch_accuracy"] is None and row["repeat_accuracy"] == 1
    y = np.arange(6) % 2
    assert m4.score("persistence", "all_dev", y, y[:-1])["repeat_accuracy"] is None


def test_invalid_cutoff(stream):
    with pytest.raises(ValueError):
        m4.experiment(*stream, Config(), boundary=63)


def test_output_files(stream, tmp_path, monkeypatch):
    X, y = stream
    scores, costs = m4.experiment(X, y, Config(), boundary=11)
    monkeypatch.setattr(m4, "verify_previous", lambda rows: {"fixture": True})
    m4.save(scores, costs, Config(), tmp_path)
    assert json.loads((tmp_path / "m4_summary.json").read_text())["scores"] == scores
    assert len(pd.read_csv(tmp_path / "scores.csv")) == 20
    assert len(pd.read_csv(tmp_path / "costs.csv")) == 10
    assert (tmp_path / "comparison.png").read_bytes().startswith(b"\x89PNG")
