"""Distinguish the two pinned NumPy exp profiles from other CPU dispatch paths."""

import os
from pathlib import Path
import subprocess
import sys

import numpy as np

# Test-only metadata from the pinned NumPy 2.4.6 wheel. Unknown dispatch
# paths must still match the local NumPy result exactly.
targets = getattr(np._core._multiarray_umath, "__cpu_targets_info__", {})
dispatch = targets.get("exp", {}).get("dd", {}).get("current")
vector_linux = sys.platform == "linux" and dispatch == "X86_V4"
reference_name = "NumPy X86_V3" if vector_linux else f"NumPy {dispatch}"


def exp_reference(x):
    """Use the recorded glibc profile on V4 hosts and check live V4 separately."""
    default = np.exp(x)
    if not vector_linux:
        return default
    # Select the benchmark machine's NumPy dispatch only in the oracle
    # subprocess. The main tests and all timings use the unmodified host.
    raw = subprocess.check_output(
        [sys.executable, Path(__file__).resolve()],
        input=x.tobytes(),
        env={**os.environ, "NPY_DISABLE_CPU_FEATURES": "X86_V4"},
    )
    reference = np.frombuffer(raw, dtype=np.float64).reshape(x.shape)
    differences = np.count_nonzero(default.view(np.uint64) != reference.view(np.uint64))
    print(f"NumPy exp X86_V4 vs X86_V3: {differences}/{x.size} different bit patterns")
    np.testing.assert_array_max_ulp(default, reference, maxulp=1)
    return reference


if __name__ == "__main__":
    if dispatch != "X86_V3":
        raise RuntimeError(f"Expected NumPy X86_V3 double exp, got {dispatch}")
    data = np.frombuffer(sys.stdin.buffer.read(), dtype=np.float64)
    sys.stdout.buffer.write(np.exp(data).tobytes())
