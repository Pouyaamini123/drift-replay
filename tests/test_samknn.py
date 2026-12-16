import pytest

from detectors_and_knn.samknn_approx import SAMKNNApprox


def test_default_configuration_respects_memory_budget():
    model = SAMKNNApprox()

    assert model.stm_size == 200
    assert model.ltm_size == 800
    assert model.memory_budget == 1000
    assert model.stored_samples() == 0


def test_rejects_capacity_above_memory_budget():
    with pytest.raises(ValueError, match="exceeds memory budget"):
        SAMKNNApprox(stm_size=500, ltm_size=501, memory_budget=1000)


def test_rejects_invalid_capacity():
    with pytest.raises(ValueError, match="stm_size"):
        SAMKNNApprox(stm_size=0, ltm_size=3, memory_budget=3)


def test_stored_samples_respects_memory_capacity():
    model = SAMKNNApprox(
        k=1,
        stm_size=1,
        ltm_size=2,
        recent_m=5,
        memory_budget=3,
    )

    samples = [
        ([0.0, 0.0], 0),
        ([1.0, 1.0], 1),
        ([2.0, 2.0], 1),
        ([3.0, 3.0], 0),
    ]

    for x, y in samples:
        model.update(x, y)

    assert model.n_seen == 4
    assert model.stored_samples() == 3
    assert model.stored_samples() <= model.memory_budget


def test_predict_update_clears_cache_and_records_hits():
    model = SAMKNNApprox(
        k=1,
        stm_size=2,
        ltm_size=3,
        recent_m=5,
        memory_budget=5,
    )

    x = [0.0, 1.0]

    prediction = model.predict(x)
    assert prediction in (0, 1)
    assert model._cache is not None

    model.update(x, 1)

    assert model._cache is None
    assert len(model.hits_stm) == 1
    assert len(model.hits_ltm) == 1
    assert model.n_seen == 1
