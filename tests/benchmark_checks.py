"""Regression tests for reporting exact equality separately from tolerances."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from public import differences, trial, verify_adapter  # noqa: E402
from verify_bridge import validate  # noqa: E402

zero = np.float64(0)
negative = np.float64(-0.0)
one = np.float64(1)
neighbor = np.nextafter(one, np.inf)
assert differences(zero, negative)["different"] == 1
assert differences([zero, one], [negative, neighbor])["different"] == 2
assert differences(one, one)["different"] == 0
for a, b in ((one, np.int64(1)), (one, [one])):
    try:
        differences(a, b)
    except AssertionError:
        pass
    else:
        raise AssertionError("Missed dtype or shape mismatch")

for x, y in ((negative, zero), (one, neighbor)):
    row = trial(
        {"blood": lambda: x, "numpy": lambda: y, "before": lambda: y}, y, rounds=1
    )
    assert row["bit_comparison"]["blood"]["different"] == 1
    assert not row["exact_win"]
    try:
        verify_adapter(dict(sha256="same", before_sha256="same"), row)
    except AssertionError:
        pass
    else:
        raise AssertionError("Missed arithmetic change in adapter")
# A different result from a fast algebraic shortcut disqualifies a timing win.
row = trial({"blood": lambda: one, "numpy": lambda: neighbor}, one, rounds=1)
assert not row["exact_win"]
# Only a deliberate kernel comparison may change the old result. The new
# kernel must match the named reference bitwise, even inside the tolerance.
changed = trial(
    {"blood": lambda: one, "numpy": lambda: one, "before": lambda: neighbor},
    one,
    rounds=1,
    inputs=(np.array([one]),),
)
assert validate(changed, 1, kernel_change=True)["matches_numpy"]
with np.testing.assert_raises(ValueError):
    validate(changed, 1)
miss = trial(
    {"blood": lambda: neighbor, "numpy": lambda: one, "before": lambda: one},
    one,
    rounds=1,
    inputs=(np.array([one]),),
)
with np.testing.assert_raises(ValueError):
    validate(miss, 1, kernel_change=True)
print("Benchmark bit, shape, dtype, adapter, reduction and shortcut checks passed")
