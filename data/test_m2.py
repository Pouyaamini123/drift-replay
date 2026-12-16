"""Offline M2 checks. Run with python -m pytest -q tests data."""
import json

import numpy as np
import pandas as pd
import pytest

from core import Config, LogisticSGD
from data import electricity as el
from data import run_m2 as m2


@pytest.fixture
def source(tmp_path, monkeypatch):
    # Nine dev rows followed by deliberately invalid held-out rows.
    monkeypatch.setattr(el, "N_ROWS", 12)
    header = "date,day,period,nswprice,nswdemand,vicprice,vicdemand,transfer,class"
    labels = ["DOWN", "UP", "DOWN", "DOWN", "DOWN", "UP", "DOWN", "UP", "UP"]
    rows = [f"0,2,{i / 47:.6f},{i / 10},0.1,0.2,0.3,0.4,{label}"
            for i, label in enumerate(labels)]
    path = tmp_path / "source.csv"
    path.write_text("\n".join([header, *rows, "held-out sentinel", "?", "?"]), encoding="utf-8")
    return path


def test_raw_and_cyclic_alignment(source):
    raw, a = el.load_electricity(source, encoding="raw")
    cyclic, b = el.load_electricity(source)
    assert raw.shape == (9, 7) and cyclic.shape == (9, 9)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(raw[:, 2:], cyclic[:, 4:])
    np.testing.assert_allclose(raw[1, :2], [2, 0.021277])
    with pytest.raises(ValueError, match="encoding"):
        el.load_electricity(source, encoding="wrong")


def test_river_records_before_learning():
    class Spy:
        last = None

        def predict_one(self, x):
            return self.last

        def learn_one(self, x, target):
            self.last = target

    y = np.array([0, 1, 0, 1, 1])
    guesses = m2.river_predictions(Spy(), np.ones((5, 2)), y)
    np.testing.assert_array_equal(guesses, [0, 1, 0, 1])


def test_table3_baselines_and_alignment(source):
    X, y = el.load_electricity(source)
    raw, _ = el.load_electricity(source, encoding="raw")
    table = m2.table3(raw, X, y, Config()).set_index("model")
    assert len(table) == 5 and (table.dev_pairs == 8).all()
    for name in ("raw", "cyclic"):
        assert table.loc["Always DOWN", f"dev_{name}_accuracy"] == 4 / 8
        assert table.loc["Persistence", f"dev_{name}_accuracy"] == 3 / 8
    assert table.loc["Persistence", "accuracy_change_pp"] == 0


def test_frozen_and_online_match_independent_loop():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(38, 9))
    y = rng.integers(0, 2, size=len(X))
    cfg = Config(lr=0.1, alpha=0.01)
    stats, windows = m2.frozen_online(X, y, cfg, warmup=10, window=8)
    model = LogisticSGD(9, cfg.lr, cfg.alpha)
    for t in range(10):
        model.update(X[t], y[t + 1])
    w, b = model.get_params()
    fixed = (X[10:-1] @ w + b >= 0).astype(int)
    online = []
    for t in range(10, len(X) - 1):
        online.append(model.predict(X[t]))
        model.update(X[t], y[t + 1])
    assert stats["frozen"]["accuracy"] == np.mean(fixed == y[11:])
    assert stats["online"]["accuracy"] == np.mean(np.array(online) == y[11:])
    assert stats["persistence"]["accuracy"] == np.mean(y[10:-1] == y[11:])
    assert stats["post_warmup_updates"] == {"online": 27, "frozen": 0}
    assert windows.first_pair.tolist() == [11, 19, 27, 35]
    assert windows.last_pair.tolist() == [18, 26, 34, 37]
    assert windows.n_pairs.tolist() == [8, 8, 8, 3]
    for name in ("frozen", "online"):
        acc = np.average(windows[f"{name}_accuracy"], weights=windows.n_pairs)
        assert acc == pytest.approx(stats[name]["accuracy"])


@pytest.mark.parametrize("warmup,window", [(0, 1), (8, 1), (2, 0)])
def test_bad_parameters(source, warmup, window):
    X, y = el.load_electricity(source)
    with pytest.raises(ValueError):
        m2.frozen_online(X, y, Config(), warmup, window)


def test_outputs(source, tmp_path):
    out = tmp_path / "results"
    summary = m2.run(source, out, warmup=3, window=2)
    assert json.loads((out / "m2_summary.json").read_text()) == summary
    assert len(pd.read_csv(out / "table3_results.csv")) == 5
    assert pd.read_csv(out / "frozen_vs_online.csv").n_pairs.sum() == 5
    assert (out / "frozen_vs_online.png").read_bytes().startswith(b"\x89PNG")
