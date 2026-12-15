# DSAR / recurring concept drift - ML final project (Phase 2)

Base model: online logistic regression with SGD. Data: Electricity (OpenML version)
plus a controlled synthetic stream B -> A -> B -> A.

## Layout and owners
| Folder | Content | Owner |
|---|---|---|
| `core/` | interface, config, logistic SGD, prequential loop, sliding window, replay | Pouya |
| `data/` | split, encoding, loaders (no raw data in git) | Mahdi |
| `eval/` | synthetic generator, metrics, experiment runners | Saman |
| `detectors_and_knn/` | ADWIN wrapper, kNN-SAM | Sepehr |
| `report/` | one file per report subsection, written by its author | everyone |
| `results/` | saved CSV/JSON results (tracked in git) | everyone |

## Interface contract (read this first)
* A **stream** is an iterable of `(x, y)` where `y` is the label that `x` must predict.
  For the Electricity table use `pairs_from_labeled_rows(X, y)` -> `(X[t], y[t+1])`.
* A **model** subclasses `core.OnlineClassifier`: `predict_proba(x)`, `predict(x)`,
  `update(x, y)`, `stored_samples()` and the counter `grad_evals`.
* The loop `core.run_prequential(model, stream, on_step=None)` does
  predict -> record -> `on_step(t, x, y, y_hat, model)` -> update, and returns raw arrays
  (`y_true`, `y_pred`) plus `grad_evals`, `max_stored_samples`, `mean_step_time_us`.
  Metrics (macro-F1, recovery time, forgetting) are computed in `eval/` from these arrays.
* Budgets live in `configs/default.json` (`B=1000`, `b=32`); `Config.check_budget()`
  verifies `Kv + Kr + C*m == B`. Every gradient evaluation must go through
  `compute_gradient`, so `grad_evals` is comparable across methods.

## Setup and checks
```
pip install -r requirements.txt
python -m scripts.smoke_test
python -m pytest -q tests
```

## Git workflow
* One branch per person (`pouya/...`, `mahdi/...`, `saman/...`, `sepehr/...`), merge to `main` by pull request.
* Touch only your own folder. Changes to `core/`, `configs/` or this README: announce in the group first.
* Never commit raw data or the held-out tail of Electricity.

## Open design question
The memoryless baseline updates on one sample per step (1 gradient evaluation) while the
memory-based methods use a batch of `b = 32`. Decide as a team whether the memoryless
baseline should also use `b` evaluations per step (budget-equal) or stay at 1.
