"""M3 checks with synthetic data. No external files required."""
import json

import numpy as np
import pandas as pd
import pytest

from data import electricity, run_m3 as m3


def sample():
    values = pd.DataFrame({name: [1., 1., 1., 2., 2., 3.] for name in m3.VICTORIA})
    return values, np.array([0, 0, 1, 0, 1, 1])


def test_exact_first_change_and_statistics():
    features, _, summary = m3.analyze(*sample(), boundary=3)
    assert summary["all_three_first_change_at_boundary_plus_one"]
    assert features.first_change_row_full_dev.tolist() == [4] * 6
    pre = features.query("segment == 'prefix'")
    after = features.query("segment == 'suffix'")
    assert (pre.unique == 1).all() and (pre.population_std == 0).all()
    assert (after.unique == 2).all()
    np.testing.assert_allclose(after.population_std, np.std([2, 2, 3]))


@pytest.mark.parametrize("column,expected", [([1, 2, 1, 2, 2, 3], 2), ([1] * 6, None)])
def test_first_change_is_measured(column, expected):
    frame, y = sample()
    frame["transfer"] = column
    features, _, summary = m3.analyze(frame, y, 3)
    assert not summary["all_three_first_change_at_boundary_plus_one"]
    result = features.query("feature == 'transfer'").first_change_row_full_dev.iloc[0]
    assert pd.isna(result) if expected is None else result == expected


def test_persistence_alignment_and_transition_direction():
    _, table, summary = m3.analyze(*sample(), boundary=3)
    assert table.pairs.tolist() == [5, 2, 2]
    assert table.switches.tolist() == [3, 1, 1]
    assert table.up_down.tolist() == [1, 0, 0]
    assert table.down_up.tolist() == [2, 1, 1]
    np.testing.assert_allclose(table.accuracy, [0.4, 0.5, 0.5])
    assert table.macro_f1.iloc[0] == pytest.approx(0.4)
    assert not summary["boundary_pair_only_in_all_dev"]["correct"]


def test_equal_labels_across_boundary():
    frame, y = sample()
    y[3] = 1
    _, table, summary = m3.analyze(frame, y, 3)
    assert table.correct.iloc[0] == table.correct.iloc[1:].sum() + 1
    assert summary["boundary_pair_only_in_all_dev"]["correct"]
    assert summary["suffix_minus_prefix_accuracy_pp"] == pytest.approx(50)
    assert table.macro_f1.iloc[2] == pytest.approx(0.5)


@pytest.mark.parametrize("boundary", [1, 5])
def test_invalid_split(boundary):
    with pytest.raises(ValueError):
        m3.analyze(*sample(), boundary=boundary)


def test_plot_blocks_exclude_partial_windows():
    ends, means = m3.full_windows(np.array([1, 3, 2, 6, 9]), 2)
    np.testing.assert_array_equal(ends, [2, 4])
    np.testing.assert_array_equal(means, [2, 4])


def test_outputs_and_heldout_guard(tmp_path, monkeypatch):
    monkeypatch.setattr(electricity, "N_ROWS", 1000)
    monkeypatch.setattr(m3, "BOUNDARY", 384)
    source = tmp_path / "sample.csv"
    header = "date,day,period,nswprice,nswdemand,vicprice,vicdemand,transfer,class"
    rows = []
    for i in range(800):
        v = int(i >= 384)
        label = "UP" if i % 3 else "DOWN"
        rows.append(f"0,{i // 48 % 7 + 1},{i % 48 / 47:.6f},0,0,{v},{v},{v},{label}")
    source.write_text("\n".join([header, *rows, "invalid held-out sentinel"]), encoding="utf-8")
    out = tmp_path / "results"
    summary = m3.run(source, out)
    assert summary["dev_rows"] == 800
    assert summary["all_three_first_change_at_boundary_plus_one"]
    assert json.loads((out / "m3_summary.json").read_text()) == summary
    assert pd.read_csv(out / "persistence_results.csv").pairs.tolist() == [799, 383, 415]
    assert len(pd.read_csv(out / "victoria_analysis.csv")) == 6
    assert (out / "victoria_features.png").read_bytes().startswith(b"\x89PNG")
