"""Shape conversion only. Mathematical operations run in the native library."""

from functools import lru_cache
import math
import os
from operator import index
from pathlib import Path
import sys

import numpy as np

from ._bridge.dense import Dense

__all__ = ["Dense", "library_path", "array", "matrix", "apply"]


_package = Path(__file__).resolve().parent
_name = "bmath.dylib" if sys.platform == "darwin" else "bmath.so"
_default = _package / _name
if not _default.is_file():
    _default = _package.parent / "build" / _name


def library_path():
    """Return the packaged library, an in-tree build or an explicit override."""
    override = os.environ.get("BLOOD_MATH_LIBRARY")
    return Path(override).resolve() if override else _default


@lru_cache(maxsize=2)
def _bridge(path):
    return Dense(
        path,
        accelerated=False if os.environ.get("BLOOD_MATH_DISABLE_FAST") == "1" else None,
    )


def array(x):
    a = np.asarray(x)
    if a.ndim > 2:
        raise ValueError("Expected a scalar, vector or matrix")
    return real_array(a)


def real_array(x):
    a = np.asarray(x)
    if not a.size or a.dtype.kind not in "fiu":
        raise ValueError("Expected nonempty real data")
    if a.dtype == np.float64 and a.flags.c_contiguous and a.flags.aligned:
        return a
    return np.require(a, dtype=np.float64, requirements=["C", "A"])


def normalize_axes(ndim, axis):
    if axis is None:
        return tuple(range(ndim))
    axes = axis if isinstance(axis, tuple) else (axis,)
    normalized = []
    for item in axes:
        i = index(item)
        if not -ndim <= i < ndim:
            raise ValueError("Axis out of bounds")
        i %= ndim
        if i in normalized:
            raise ValueError("Repeated axis")
        normalized.append(i)
    return tuple(normalized)


def matrix(x, *, square=False):
    a = array(x)
    if a.ndim != 2 or (square and a.shape[0] != a.shape[1]):
        raise ValueError("Expected a square matrix" if square else "Expected a matrix")
    return a


def check_status(name, status):
    if status == -3 and name == "nan_reduce":
        raise ValueError("All-NaN slice encountered or invalid reduction parameters")
    if status == -4:
        raise np.linalg.LinAlgError(f"{name} failed to converge")
    if status == -3 and name in ("cholesky", "solve", "solve_spd", "eigh"):
        raise np.linalg.LinAlgError(f"Invalid or singular matrix for {name}")
    if status != 1:
        detail = {
            -1: "shape or capacity",
            -2: "nonfinite input or result",
            -3: "domain",
        }.get(status, "unexpected status")
        raise ValueError(f"{name}: {detail} ({status})")


def apply(name, shape, *args):
    n = math.prod(shape)
    if not 0 < n < 2**28:
        raise ValueError("Result size outside Blood Bridge limits")
    values = (v.ravel() if isinstance(v, np.ndarray) else v for v in args)
    result = getattr(_bridge(library_path()), name)(
        *values, {"length": n, "capacity": n}
    )
    status = result["status"]
    check_status(name, status)
    out = result["values"].reshape(shape)
    return out if shape else out[()]


def _load_fast():
    if os.environ.get("BLOOD_MATH_DISABLE_FAST") == "1":
        return None
    path = library_path()
    override = os.environ.get("BLOOD_MATH_LIBRARY")
    if (override and not Path(override).is_absolute()) or not path.is_file():
        return None
    return _bridge(path)._array_views(check_status, environment="BLOOD_MATH_LIBRARY")


_fast = _load_fast()
