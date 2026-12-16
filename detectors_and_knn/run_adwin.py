"""ADWIN on the prediction-error stream of the memoryless logistic baseline (task K2).

Run from the repository root:  python -m detectors_and_knn.run_adwin
"""
from pathlib import Path

from core import LogisticSGD, array_stream, load_config, run_prequential
from detectors_and_knn.adwin_wrapper import ADWINMonitor
from detectors_and_knn.synth import make_stream

REPO = Path(__file__).resolve().parents[1]


def simulate(delta=0.002, clock=32, seed=42, n_per_block=2000, noise=0.05):
    """Prequential logistic regression + ADWIN on its errors.

    Returns (errors, alarms, t_change): errors is a 0/1 array over the stream,
    alarms is the list of steps where ADWIN fired.
    """
    cfg = load_config(str(REPO / "configs" / "default.json"))
    X, y, t_change = make_stream(n_per_block=n_per_block, noise=noise, seed=seed)
    model = LogisticSGD(n_features=X.shape[1], lr=cfg.lr, alpha=cfg.alpha)
    monitor = ADWINMonitor(delta=delta, clock=clock)

    def on_step(t, x, y_t, y_hat, _model):
        # on_step runs after the prediction and before the update: no label leakage.
        monitor.update(t, int(y_hat != int(y_t)))

    res = run_prequential(model, array_stream(X, y), on_step=on_step)
    errors = (res["y_true"] != res["y_pred"]).astype(int)
    return errors, monitor.alarms, t_change


def run(delta=0.002, clock=32, seed=42, n_per_block=2000, noise=0.05):
    """Summary of one run: false alarms, detection delay and the second alarm."""
    _, alarms, t_change = simulate(delta, clock, seed, n_per_block, noise)
    false_alarms = [a for a in alarms if a < t_change]
    after = [a for a in alarms if a >= t_change]
    return {
        "delta": delta,
        "clock": clock,
        "seed": seed,
        "n_alarms": len(alarms),
        "false_alarms": len(false_alarms),
        "detection_delay": (after[0] - t_change) if after else None,
        "second_alarm_offset": (after[1] - t_change) if len(after) > 1 else None,
        "alarms": alarms,
        "t_change": t_change,
    }


if __name__ == "__main__":
    print(run())