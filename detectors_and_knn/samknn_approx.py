"""Approximate SAM-kNN (task K3) as a core.OnlineClassifier.

Two river KNN memories: a short one (STM) and a long one (LTM). Each prediction
comes from the memory with the higher accuracy over the last `recent_m` steps.
This is NOT the full algorithm of Losing, Hammer and Wersing (IJCAI 2017): there is
no LTM cleaning, no k-means++ compression and no automatic STM size.

Budget note: the LTM is `ltm_size` = 5000 and the STM `stm_size` = 50..500, so the
stored count exceeds the project budget B = 1000. grad_evals stays 0 because kNN
has no gradient step; the report must state both points.
"""
from collections import deque

from river import neighbors

from core import OnlineClassifier


def _as_dict(x):
    return {i: float(v) for i, v in enumerate(x)}


def _p1(model, xd) -> float:
    # predict_proba_one returns {} before the first sample; treat that as P(y=1)=0.
    return float(model.predict_proba_one(xd).get(1, 0.0))


def _knn(k: int, window_size: int):
    engine = neighbors.LazySearch(window_size=window_size)
    return neighbors.KNNClassifier(n_neighbors=k, engine=engine)


class SAMKNNApprox(OnlineClassifier):
    name = "samknn_approx"

    def __init__(self, k=5, stm_size=50, ltm_size=5000, recent_m=100):
        super().__init__()
        self.stm_size = stm_size
        self.ltm_size = ltm_size
        self.stm = _knn(k, stm_size)
        self.ltm = _knn(k, ltm_size)
        self.hits_stm = deque(maxlen=recent_m)
        self.hits_ltm = deque(maxlen=recent_m)
        self.n_seen = 0
        self._cache = None  # (x object, p_stm, p_ltm) computed by predict_proba

    @staticmethod
    def _weight(hits) -> float:
        return sum(hits) / len(hits) if hits else 0.5

    def _use_stm(self) -> bool:
        return self._weight(self.hits_stm) >= self._weight(self.hits_ltm)

    def predict_proba(self, x) -> float:
        xd = _as_dict(x)
        p_stm, p_ltm = _p1(self.stm, xd), _p1(self.ltm, xd)
        self._cache = (x, p_stm, p_ltm)
        return p_stm if self._use_stm() else p_ltm

    def update(self, x, y) -> None:
        # Both memories are scored on x BEFORE they learn y (test-then-train).
        if self._cache is not None and self._cache[0] is x:
            _, p_stm, p_ltm = self._cache
        else:
            xd = _as_dict(x)
            p_stm, p_ltm = _p1(self.stm, xd), _p1(self.ltm, xd)
        yi = int(y)
        self.hits_stm.append(int((p_stm >= 0.5) == yi))
        self.hits_ltm.append(int((p_ltm >= 0.5) == yi))
        xd = _as_dict(x)
        self.stm.learn_one(xd, yi)
        self.ltm.learn_one(xd, yi)
        self.n_seen += 1
        self._cache = None

    def stored_samples(self) -> int:
        # Each sample is stored in both memories until its window slides out.
        return min(self.n_seen, self.stm_size) + min(self.n_seen, self.ltm_size)