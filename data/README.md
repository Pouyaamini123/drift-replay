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

## M2 • Table 3 and frozen versus online SGD

Run in the repository root with the M1 source file in place. The reference
run used Python 3.12 and River 0.23.0. Install the project requirements and
pytest first. The version of River used for each run is saved in the JSON.

```bash
python -m pytest -q tests data
python -m data.run_m2
```

To use a CSV, pass `--path data/raw/electricity.csv`. To investigate a
different training cutoff without overwriting the standard results, run
`python -m data.run_m2 --warmup 4000 --window 500 --out results/tmp/m2_4000`.

### Table 3

Each model starts fresh on the same 36,248 development pairs for each feature
set. Raw uses Day (1–7), Period (normalized), and five market features.
Cyclic uses the nine M1 features. Both exclude Date. The model predicts
before seeing the target. River's GaussianNB and HoeffdingTreeClassifier use
their defaults and predict DOWN on abstention. LogisticSGD uses the project
configuration. Always DOWN is the fixed phase 1 baseline. Persistence copies
the current label to predict the next label.

The full-stream column contains published phase 1 values for context only.
Use the two dev columns to compare encodings. Accuracy and binary macro F1
are fractions. Changes in accuracy are in percentage points (cyclic minus raw).
No model is selected using the reserved tail.

### Equal starting weights

Train cyclic LogisticSGD on the first 5,000 pairs and copy its parameters into
a second instance. From pair 5,001, both predict before only the online model
updates. Pair numbers start at 1. Both models and persistence are evaluated
on the same remaining 31,248 pairs. The shared input row at the cutoff carries
only information already available at prediction time. The 500-pair windows
are disjoint. The last window contains 248 pairs. Overall scores use all
individual predictions, so each pair has equal weight.

The comparison depends on the warm-up cutoff. Inspect the predicted UP counts
against the observed count to catch models predicting almost a single class.
A difference in accuracy alone cannot establish concept drift or recurrence.

### Outputs in results/electricity/

- `table3_results.csv` contains both input variants and the phase 1 reference.
- `frozen_vs_online.csv` contains window boundaries, counts and accuracies.
- `frozen_vs_online.png` plots those windows.
- `m2_summary.json` includes the configuration, scores, UP counts and updates.

Only aggregate results should be committed. Keep the source in the ignored
`data/raw/` directory.

## M3 • Victoria features and persistence

Run from the root with the same M1 input and the default development split.

```bash
python -m pytest -q data/test_m3.py
python -m data.run_m3
```

For CSV, add `--path data/raw/electricity.csv`. To place all four M3 outputs
elsewhere, add `--out results/tmp/m3`. The analysis loads only the dev prefix,
preserves file order and keeps the original row numbers (starting at 1).

- `victoria_analysis.csv` reports distinct counts, means, population standard
  deviations, minima and maxima on either side of row 17,424. First change
  is measured independently for each feature against its first recorded value.
- `persistence_results.csv` reports accuracy, binary macro F1 and transition
  counts. Each prediction copies the current label to predict the next.
  A DOWN to UP transition is an error. Both F1 classes are included even
  if one is absent, with undefined scores set to zero.
- `m3_summary.json` records the boundary check, the accuracy difference in
  percentage points, and the same aggregate persistence scores.
- `victoria_features.png` shows disjoint 48-row means and 336-pair accuracies.
  Windows restart in each segment. Only the plot omits incomplete windows.

The prefix includes rows 1–17,424. The suffix starts at row 17,425. Segment
scores require both rows in the same segment. The transition from row 17,424
to row 17,425 contributes once to the full dev score and to neither segment.
Use the same suffix convention for a direct M4 comparison. A simultaneous
change in these inputs does not establish a change in the conditional label
distribution. Persistence uses only the last label, so its accuracy measures
how frequently labels repeat.
