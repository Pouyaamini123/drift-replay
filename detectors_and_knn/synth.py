import numpy as np

def make_stream(n_per_block=2000, noise=0.05, seed=42):
    """
    جریان A -> B با زمان تغییر معلوم.
    x ~ U[-1, 1]^5 ، برچسب با تابع خطی، و ۵٪ نویز برچسب.
    """
    rng = np.random.default_rng(seed)
    d = 5
    w_a = np.array([1.0, 1.0, 0.0, 0.0, 0.0])
    w_b = np.array([-1.0, 1.0, 0.0, 0.0, 0.0])   # حدوداً ۹۰ درجه نسبت به A

    n = 2 * n_per_block
    X = rng.uniform(-1, 1, size=(n, d))
    y = np.empty(n, dtype=int)
    y[:n_per_block] = (X[:n_per_block] @ w_a > 0).astype(int)
    y[n_per_block:] = (X[n_per_block:] @ w_b > 0).astype(int)

    flip = rng.random(n) < noise
    y[flip] = 1 - y[flip]

    t_change = n_per_block
    return X, y, t_change

if __name__ == "__main__":
    X, y, t_change = make_stream()
    print("shape:", X.shape, "t_change:", t_change, "mean(y):", y.mean().round(3))