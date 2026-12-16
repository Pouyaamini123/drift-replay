"""Approximate SAM-kNN (task K3) as a core.OnlineClassifier.

This is a simplified approximation, not the full SAM-kNN algorithm of
Losing, Hammer and Wersing (IJCAI 2017).

The combined STM and LTM capacity is constrained by the project's
configured memory budget B.
"""
from collections import deque

from river import neighbors

from core import OnlineClassifier, load_config


class SAMKNNApprox(OnlineClassifier):
    name = "samknn_approx"

    def __init__(self, k=5, stm_size=200, ltm_size=800, recent_m=100,
                 memory_budget=None):
        super().__init__()

        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            raise ValueError("k must be a positive integer")
        if not isinstance(recent_m, int) or isinstance(recent_m, bool) or recent_m < 1:
            raise ValueError("recent_m must be a positive integer")
        for name, value in (("stm_size", stm_size), ("ltm_size", ltm_size)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")

        if memory_budget is None:
            memory_budget = load_config().B
        if not isinstance(memory_budget, int) or isinstance(memory_budget, bool) or memory_budget < 1:
            raise ValueError("memory_budget must be a positive integer")

        if stm_size + ltm_size > memory_budget:
            raise ValueError(
                f"STM + LTM capacity ({stm_size + ltm_size}) exceeds "
                f"memory budget ({memory_budget})"
            )

        self.stm_size = stm_size
        self.ltm_size = ltm_size
        self.memory_budget = memory_budget

        self.stm = self._make_knn(k, stm_size)
        self.ltm = self._make_knn(k, ltm_size)
        self.hits_stm = deque(maxlen=recent_m)
        self.hits_ltm = deque(maxlen=recent_m)
        self.n_seen = 0
        self._cache = None

    @staticmethod
    def _make_knn(k, window_size):
        engine = neighbors.LazySearch(window_size=window_size)
        return neighbors.KNNClassifier(n_neighbors=k, engine=engine)

    @staticmethod
    def _as_dict(x):
        return {i: float(v) for i, v in enumerate(x)}

    @staticmethod
    def _p1(model, xd):
        return float(model.predict_proba_one(xd).get(1, 0.0))

    @staticmethod
    def _weight(hits):
        return sum(hits) / len(hits) if hits else 0.5

    def _use_stm(self):
        return self._weight(self.hits_stm) >= self._weight(self.hits_ltm)

    def predict_proba(self, x):
        xd = self._as_dict(x)
        p_stm = self._p1(self.stm, xd)
        p_ltm = self._p1(self.ltm, xd)
        self._cache = (x, p_stm, p_ltm)
        return p_stm if self._use_stm() else p_ltm

    def update(self, x, y):
        # Score both memories before either one learns the current sample.
        if self._cache is not None and self._cache[0] is x:
            _, p_stm, p_ltm = self._cache
        else:
            xd = self._as_dict(x)
            p_stm = self._p1(self.stm, xd)
            p_ltm = self._p1(self.ltm, xd)

        yi = int(y)
        self.hits_stm.append(int((p_stm >= 0.5) == yi))
        self.hits_ltm.append(int((p_ltm >= 0.5) == yi))

        xd = self._as_dict(x)
        self.stm.learn_one(xd, yi)
        self.ltm.learn_one(xd, yi)

        self.n_seen += 1
        self._cache = None

    def stored_samples(self):
        return min(self.n_seen, self.stm_size) + min(self.n_seen, self.ltm_size)
