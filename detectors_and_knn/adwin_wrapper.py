"""Thin wrapper around river's ADWIN, fed with the 0/1 error of the prediction.

ADWIN is an active detector: it sees only the error stream, never the features.
"""
from river import drift


class ADWINMonitor:
    """Feeds 0/1 errors to river's ADWIN and records the step of every alarm."""

    def __init__(self, delta: float = 0.002, clock: int = 32):
        self.detector = drift.ADWIN(delta=delta, clock=clock)
        self.alarms: list[int] = []

    def update(self, t: int, error: int) -> bool:
        """Add the error of step t. Returns True if ADWIN signalled a change at t."""
        self.detector.update(int(error))
        fired = bool(self.detector.drift_detected)
        if fired:
            self.alarms.append(t)
        return fired