"""Small offline fixtures. No download or held-out data needed."""
import numpy as np
import pytest

from core import LogisticSGD, pairs_from_labeled_rows, run_prequential
from data import electricity as el

COLUMNS = "Date,Day,Period,NSWprice,NSWdemand,VICprice,VICdemand,Transfer,Class"
ROWS = [
    "0.5,7,0.978723,0.1,0.2,0.3,0.4,0.5,DOWN",
    "0.5,7,1,0.2,0.2,0.3,0.4,0.5,UP",
    "0.4,1,0,0.3,0.2,0.3,0.4,0.5,UP",
    "0.4,1,0.021277,0.4,0.2,0.3,0.4,0.5,DOWN",
    "held-out sentinel that must never be parsed",
]


@pytest.fixture
def source(tmp_path, monkeypatch):
    monkeypatch.setattr(el, "N_ROWS", len(ROWS))
    path = tmp_path / "electricity.csv"
    path.write_text("\n".join([COLUMNS, *ROWS]), encoding="utf-8")
    return path


def test_split():
    assert el.split_index(45_312) == 36_249
    assert el.split_index(100, 0.75) == 75
    for fraction in (0, 1, -0.5, 1.2, 0.01):
        with pytest.raises(ValueError):
            el.split_index(10, fraction)


def test_features_and_week_rollover(source):
    X, y = el.load_electricity(source)
    assert X.shape == (4, len(el.FEATURE_NAMES)) == (4, 9)
    np.testing.assert_array_equal(y, [0, 1, 1, 0])
    np.testing.assert_allclose(X[:, 4], [0.1, 0.2, 0.3, 0.4])
    np.testing.assert_allclose(X[0, 4:], [0.1, 0.2, 0.3, 0.4, 0.5])
    np.testing.assert_allclose(X[1, :4], [0, 1, 0, 1], atol=1e-12)
    d, p = 2 * np.pi / 7, 2 * np.pi / 48
    np.testing.assert_allclose(X[2, :4], [np.sin(d), np.cos(d), np.sin(p), np.cos(p)])


def test_single_shift_and_no_pair_across_boundary(source):
    X, y = el.load_electricity(source)
    result = run_prequential(LogisticSGD(9), pairs_from_labeled_rows(X, y))
    assert result["n_samples"] == result["grad_evals"] == 3
    np.testing.assert_array_equal(result["y_true"], [1, 1, 0])
    X_short, y_short = el.load_electricity(source, dev_fraction=0.6)
    np.testing.assert_array_equal(X_short, X[:3])
    np.testing.assert_array_equal(y_short, y[:3])


def test_arff_matches_csv(source):
    arff = source.with_suffix(".arff")
    attrs = [f"@attribute {name.lower()} numeric" for name in COLUMNS.split(",")[:-1]]
    header = ["% test", "@relation electricity", *attrs, "@attribute class {UP,DOWN}", "@DATA"]
    arff.write_text("\n".join([*header, *ROWS]), encoding="utf-8")
    for a, b in zip(el.load_electricity(arff), el.load_electricity(source)):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("old,new", [
    ("NSWprice", "missing"), ("DOWN", "UNKNOWN"), (",7,", ",8,"),
    ("0.978723", "0.93"), ("0.978723", "1"), ("0.3", "NaN"),
])
def test_bad_input(source, old, new):
    source.write_text(source.read_text().replace(old, new, 1))
    with pytest.raises(ValueError):
        el.load_electricity(source)
