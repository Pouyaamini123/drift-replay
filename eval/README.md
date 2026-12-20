# Phase 2 evaluation

Run these commands from the repository root with the project requirements installed.

```bash
python -m eval.run_experiments --methods sgd --n-seeds 1 --n-per-block 250
python -m eval.run_experiments
```

The first command is a quick check. The default comparison uses the no-memory
logistic SGD, Sliding Window and Reservoir Replay. For the complete Phase 2
synthetic comparison, include SAM-kNN and the ADWIN error monitor:

```bash
python -m eval.run_experiments --methods sgd sliding_window reservoir_replay samknn adwin --output results/tmp/synthetic-complete
```

ADWIN monitors the errors of the unmodified SGD model. It reports alarms and
delay without adapting the classifier. The approximate SAM-kNN divides the
configured memory budget between its short- and long-term stores and uses no
gradients. The runner records observed memory, gradient counts and mean
processing time. The existing SGD baselines control their batch sizes,
including the shorter memory batches during startup.

The synthetic default uses 10 consecutive seeds starting at the config seed,
four blocks of 5,000 samples in order B → A → B → A, uniform five-dimensional
features, orthogonal decision boundaries and a 5% independent label-flip
probability. Every method sees the same stream and probe for each seed.
Use `--seed`, `--n-seeds`, `--n-per-block` and `--config` to reproduce a run.
Supply fixed hyperparameters in the config. If tuning them, use only the first
B and A blocks.

- `accuracy` and `macro_f1` pool prequential predictions over the two recurring
  blocks. `stream_*` covers the full stream. Per-block scores are also saved.
- Recovery counts samples since recurrence, ending at the first full
  200-sample window that reaches 95% of the accuracy on the last 1,000 samples
  of the previous occurrence. Short reference blocks use their available tail.
- Forgetting is the signed drop on the same independent 2,000-sample A probe
  between the end of the first A block and the end of the second B block.
  Probe predictions use snapshots and sit outside timed steps.
- Detection delay matches the first alarm in each post-change block. The alarm
  indices are zero-based. A missing recovery or detection is null in JSON
  and blank in CSV. Summary counts show how many seeds contributed to each
  mean and population standard deviation.

Run the Electricity development comparison with the integrated loader:

```bash
python -m eval.run_experiments --dataset electricity --electricity-path data/raw/electricity-normalized.arff
```

The development fraction defaults to 0.8. The core shifts labels by one row
within that prefix. Whole-prefix accuracy and macro-F1 include the Persistence
baseline. `after_victoria_*` scores targets beyond the first 17,424 rows.
Recovery, forgetting and detection delay are defined here for synthetic runs.

Each command writes `runs.csv` and `results.json` under
`results/tmp/<dataset>/` by default. Choose a separate directory with
`--output` to keep multiple runs.

The [complete synthetic results](../results/synthetic-complete/) contain 50
runs across all five methods and ten seeds (0 through 9). They were generated
with Python 3.14, NumPy 2.5.5 and River 0.27.0. The earlier three-method results
remain in [synthetic-baselines](../results/synthetic-baselines/).
The protocol, results and error analysis are in
[`report/5.1-5.3-synthetic.md`](../report/5.1-5.3-synthetic.md).
