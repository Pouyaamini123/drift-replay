# Electricity — phase 2

Use the full, unshuffled [OpenML 151](https://www.openml.org/d/151) source.
Save [electricity-normalized.arff](https://www.openml.org/data/download/2419/electricity-normalized.arff)
locally in `data/raw/`. This directory is ignored by Git. Never commit raw rows
or held-out data. The phase 1 CSV export with original column names and UP/DOWN
labels also works. Pass its path explicitly.

Run from the repository root with the project dependencies and pytest installed.

```bash
python -m data.electricity
python -m pytest -q tests data/test_electricity.py
```

The loader reads only the first `floor(45312 * dev_fraction)` rows.
The provisional default of 0.8 gives 36,249 development rows and reserves the
last 9,063. Agree on a common cutoff before comparing methods. The source size
comes from OpenML metadata, so this loader expects the original full file.
It doesn't check the contents or length of the reserved suffix.

```python
from core import LogisticSGD, pairs_from_labeled_rows, run_prequential
from data.electricity import load_electricity

X, y = load_electricity(dev_fraction=0.8)
stream = pairs_from_labeled_rows(X, y)
result = run_prequential(LogisticSGD(n_features=X.shape[1]), stream)
```

The arrays preserve source order and same-row labels (UP = 1, DOWN = 0).
Only the core helper shifts the target to the next half hour, producing 36,248
pairs with the default split. Create a fresh stream per model. The last dev
row never predicts a held-out label.

The nine features are day sine/cosine, period sine/cosine, NSW price and demand,
VIC price and demand, and transfer. Period is stored as a normalized value
between 0 and 1. Recover its 1–48 slot with `round(47 * period) + 1`.
Date is excluded. It sometimes decreases in the source, so continuity is
checked with Day and Period without sorting.
