"""Compatibility entry point for the clock comparison (task K2).

The implementation lives in run_adwin.py; this module only re-exports run().
Run from the repository root:  python -m detectors_and_knn.run_clock
"""
from detectors_and_knn.run_adwin import run  # noqa: F401

if __name__ == "__main__":
    print("clock=32:", run(clock=32, seed=42))
    print("clock=1: ", run(clock=1, seed=42))