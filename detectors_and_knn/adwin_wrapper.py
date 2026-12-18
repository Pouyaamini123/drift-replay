"""Thin wrapper around river's ADWIN, fed with the 0/1 prediction error.

ADWIN receives only prediction errors, never the input features.
"""
from river import drift


class ADWINMonitor:
    """Feed binary prediction errors to ADWIN and record detected changes."""

    def __init__(self, delta: float = 0.002, clock: int = 32):
        self.detector = drift.ADWIN(delta=delta, clock=clock)
        self.alarms: list[int] = []

    def update(self, t: int, error: int) -> bool:
        """Add one prediction error and return whether ADWIN detected drift."""
        if not isinstance(t, int) or isinstance(t, bool) or t < 0:
            raise ValueError("t must be a non-negative integer")

        if error not in (0, 1) or isinstance(error, bool):
            raise ValueError("error must be 0 or 1")

        self.detector.update(error)
        fired = bool(self.detector.drift_detected)

        if fired:
            self.alarms.append(t)

        return fired
