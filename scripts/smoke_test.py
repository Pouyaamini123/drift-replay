"""Sanity check for the shared interface (NOT the final synthetic generator,
which belongs to eval/). Run from the repo root: python -m scripts.smoke_test"""
import numpy as np

from core import LogisticSGD, array_stream, load_config, run_prequential


def toy_stream(n_per_block=3000, d=9, seed=0):
    rng = np.random.default_rng(seed)
    wA, wB = rng.normal(size=d), rng.normal(size=d)
    X_blocks, y_blocks = [], []
    for w in (wA, wB, wA):  # A -> B -> A, abrupt changes
        X = rng.uniform(0, 1, size=(n_per_block, d))
        y = (X @ w > 0.5 * w.sum()).astype(int)  # hyperplane through the feature mean
        X_blocks.append(X)
        y_blocks.append(y)
    return np.vstack(X_blocks), np.concatenate(y_blocks)


if __name__ == "__main__":
    cfg = load_config("configs/default.json")
    X, y = toy_stream(d=9, seed=cfg.seed)
    model = LogisticSGD(n_features=9, lr=cfg.lr, alpha=cfg.alpha)
    res = run_prequential(model, array_stream(X, y))
    print("model:", res["model"])
    print("samples:", res["n_samples"])
    print("prequential accuracy: %.4f" % res["accuracy"])
    print("gradient evaluations:", res["grad_evals"])
    print("max stored samples:", res["max_stored_samples"])
    print("mean step time (us): %.1f" % res["mean_step_time_us"])
    block = 3000
    for i in range(3):
        sl = slice(i * block, (i + 1) * block)
        acc = (res["y_true"][sl] == res["y_pred"][sl]).mean()
        print("block %d accuracy: %.4f" % (i, acc))
