"""Phase 2 Electricity loader. Return same-row arrays for core.pairs_from_labeled_rows."""
import csv
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd

# OpenML 151 has a known size. Stop at the split without parsing the held-out tail.
N_ROWS = 45_312
DEFAULT_DEV_FRACTION = 0.8
DEFAULT_PATH = Path(__file__).parent / "raw" / "electricity-normalized.arff"
MARKET = ("nswprice", "nswdemand", "vicprice", "vicdemand", "transfer")
FEATURE_NAMES = ("day_sin", "day_cos", "period_sin", "period_cos", *MARKET)


def split_index(n_rows, dev_fraction=DEFAULT_DEV_FRACTION):
    """Exclusive end of dev. Reserve at least one future row and one dev pair."""
    if not 0 < dev_fraction < 1:
        raise ValueError("dev_fraction must be between 0 and 1 (exclusive)")
    stop = int(n_rows * dev_fraction)
    if stop < 2 or stop >= n_rows:
        raise ValueError("Need at least two dev rows and one held-out row")
    return stop


def _read_prefix(path, stop):
    """Read only the first stop rows of the dense OpenML ARFF or its CSV export."""
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as file:
        lines = (s.strip() for s in file if s.strip() and not s.lstrip().startswith("%"))
        if path.suffix.lower() == ".arff":
            names = []
            for line in lines:
                if line.lower() == "@data":
                    break
                if line.lower().startswith("@attribute "):
                    names.append(line.split()[1].strip("'\""))
            else:
                raise ValueError("Missing @data in ARFF file")
        elif path.suffix.lower() == ".csv":
            names = next(csv.reader(lines), [])
        else:
            raise ValueError("Expected a .csv or .arff file")

        names = [name.strip().lower() for name in names]
        required = {"date", "day", "period", *MARKET, "class"}
        if len(set(names)) != len(names) or not required.issubset(names):
            raise ValueError(f"Check duplicate or missing Electricity columns: {required - set(names)}")
        rows = list(islice(csv.reader(lines, skipinitialspace=True), stop))
    if len(rows) != stop or any(len(row) != len(names) for row in rows):
        raise ValueError(f"Expected {stop} complete dev rows from the full OpenML 151 file")
    return pd.DataFrame(rows, columns=names)


def load_electricity(path=DEFAULT_PATH, *, dev_fraction=DEFAULT_DEV_FRACTION, encoding="cyclic"):
    """Return dev rows and unshifted labels. Use 'raw' for the 7-column M2 control."""
    if encoding not in ("raw", "cyclic"):
        raise ValueError("encoding must be 'raw' or 'cyclic'")
    frame = _read_prefix(path, split_index(N_ROWS, dev_fraction))
    values = frame[["day", "period", *MARKET]].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Missing or non-finite numeric data")
    day, period = values[:, :2].T
    if not np.isin(day, np.arange(1, 8)).all():
        raise ValueError("Day must be an integer in 1..7")

    # OpenML stores the 48 slots as 0/47, 1/47, ..., 47/47 rounded to 6 decimals.
    # Convert to the proposal's 1..48 convention before taking sin and cos.
    slots = np.rint(period * 47)
    if (np.any((period < 0) | (period > 1))
            or not np.allclose(period, slots / 47, rtol=0, atol=1e-6)):
        raise ValueError("Expected normalized Period on the OpenML 48-slot grid")
    # Date is non-monotonic in OpenML 151. Check the weekly clock, never sort.
    clock = (day - 1) * 48 + slots
    if np.any(np.diff(clock) % (7 * 48) != 1):
        raise ValueError("Expected consecutive half-hour rows in source order")
    X = values
    if encoding == "cyclic":
        d = 2 * np.pi * day / 7
        p = 2 * np.pi * (slots + 1) / 48
        X = np.column_stack((np.sin(d), np.cos(d), np.sin(p), np.cos(p), values[:, 2:]))
    labels = frame["class"].str.strip().str.upper().map({"UP": 1, "DOWN": 0})
    if labels.isna().any():
        raise ValueError("Class must be UP or DOWN")
    return X, labels.to_numpy(dtype=int)


if __name__ == "__main__":
    import argparse
    from core import pairs_from_labeled_rows

    parser = argparse.ArgumentParser(description="Check Electricity dev data without training")
    parser.add_argument("path", nargs="?", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--dev-fraction", type=float, default=DEFAULT_DEV_FRACTION)
    args = parser.parse_args()
    X, y = load_electricity(args.path, dev_fraction=args.dev_fraction)
    pairs = sum(1 for _ in pairs_from_labeled_rows(X, y))
    print(f"Dev X={X.shape}, y={y.shape}, pairs={pairs}, reserved={N_ROWS - len(y)}")
