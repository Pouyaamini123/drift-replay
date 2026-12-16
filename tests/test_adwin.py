import pytest

from detectors_and_knn.adwin_wrapper import ADWINMonitor


def test_monitor_starts_without_alarms():
    monitor = ADWINMonitor()

    assert monitor.alarms == []


def test_accepts_binary_errors():
    monitor = ADWINMonitor()

    assert monitor.update(0, 0) is False or monitor.alarms == []
    monitor.update(1, 1)

    assert all(isinstance(t, int) for t in monitor.alarms)


@pytest.mark.parametrize("error", [-1, 2, 0.5, True, "1"])
def test_rejects_invalid_errors(error):
    monitor = ADWINMonitor()

    with pytest.raises(ValueError, match="error must be 0 or 1"):
        monitor.update(0, error)


@pytest.mark.parametrize("step", [-1, 1.5, True, "1"])
def test_rejects_invalid_steps(step):
    monitor = ADWINMonitor()

    with pytest.raises(ValueError, match="t must be a non-negative integer"):
        monitor.update(step, 0)


def test_alarm_is_recorded_at_detection_step():
    monitor = ADWINMonitor()

    for t in range(500):
        monitor.update(t, 0)

    for t in range(500, 1500):
        monitor.update(t, 1)

    assert monitor.alarms
    assert all(500 <= t < 1500 for t in monitor.alarms)
    assert monitor.alarms == sorted(monitor.alarms)
