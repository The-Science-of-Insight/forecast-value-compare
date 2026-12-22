"""Benchmark case for decision_value_audit: make(n, rng) returns a zero-argument call to time."""
import numpy as np

import forecast_value_compare as tool

SIZES = {"small": 200, "large": 5000}


def make(n, rng):
    p = rng.random(n)
    y = (rng.random(n) < p).astype(int)
    fc = {"a": np.clip(p + rng.normal(0, 0.1, n), 0, 1), "b": np.clip(p + rng.normal(0, 0.2, n), 0, 1)}
    return lambda: tool.audit(y, fc, 0.3)
