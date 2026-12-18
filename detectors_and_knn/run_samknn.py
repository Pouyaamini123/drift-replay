"""Prequential run of the budget-constrained approximate SAM-kNN (task K3).

Run from the repository root:
    python -m detectors_and_knn.run_samknn
"""
from core import array_stream, load_config, run_prequential
from detectors_and_knn.samknn_approx import SAMKNNApprox
from detectors_and_knn.synth import make_stream


def run(
    seed=42,
    n_per_block=2000,
    noise=0.05,
    k=5,
    stm_size=200,
    ltm_size=800,
    recent_m=100,
):
    cfg = load_config()

    X, y, t_change = make_stream(
        n_per_block=n_per_block,
        noise=noise,
        seed=seed,
    )

    model = SAMKNNApprox(
        k=k,
        stm_size=stm_size,
        ltm_size=ltm_size,
        recent_m=recent_m,
        memory_budget=cfg.B,
    )

    res = run_prequential(model, array_stream(X, y))
    errors = (res["y_true"] != res["y_pred"]).astype(int)

    return {
        "seed": seed,
        "stm_size": stm_size,
        "ltm_size": ltm_size,
        "memory_budget": cfg.B,
        "max_stored_samples": res["max_stored_samples"],
        "accuracy": float(round(1.0 - errors.mean(), 4)),
        "acc_before": float(round(1.0 - errors[:t_change].mean(), 4)),
        "acc_after": float(round(1.0 - errors[t_change:].mean(), 4)),
        "t_change": t_change,
        "errors": errors,
    }


if __name__ == "__main__":
    result = run(seed=42)
    print({key: value for key, value in result.items() if key != "errors"})
