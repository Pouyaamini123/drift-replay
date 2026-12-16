"""Prequential run of the approximate SAM-kNN (task K3).

Run from the repository root:  python -m detectors_and_knn.run_samknn
"""
from core import array_stream, run_prequential
from detectors_and_knn.samknn_approx import SAMKNNApprox
from detectors_and_knn.synth import make_stream


def run(seed=42, n_per_block=2000, noise=0.05, k=5, stm_size=50, ltm_size=5000, recent_m=100):
    X, y, t_change = make_stream(n_per_block=n_per_block, noise=noise, seed=seed)
    model = SAMKNNApprox(k=k, stm_size=stm_size, ltm_size=ltm_size, recent_m=recent_m)
    res = run_prequential(model, array_stream(X, y))
    errors = (res["y_true"] != res["y_pred"]).astype(int)
    return {
        "seed": seed,
        "stm_size": stm_size,
        "accuracy": float(round(1.0 - errors.mean(), 4)),
        "acc_before": float(round(1.0 - errors[:t_change].mean(), 4)),
        "acc_after": float(round(1.0 - errors[t_change:].mean(), 4)),
        "t_change": t_change,
        "errors": errors,
    }


if __name__ == "__main__":
    r = run(seed=42)
    print({k: v for k, v in r.items() if k != "errors"})