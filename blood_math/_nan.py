"""Shape, options and warning handling for the NaN-aware Blood kernels."""

from math import prod
from operator import index
import warnings

import numpy as np

from ._core import apply, normalize_axes, real_array

_WARNINGS = {
    1: "Mean of empty slice",
    2: "Degrees of freedom <= 0 for slice.",
    3: "Degrees of freedom <= 0 for slice.",
    4: "All-NaN slice encountered",
    5: "All-NaN slice encountered",
}


def _dtype(dtype):
    if dtype is not None and np.dtype(dtype) != np.float64:
        raise TypeError("Only float64 accumulation is supported")


def _finish(result, op, out):
    if op in _WARNINGS:
        missing = result != result if np.isscalar(result) else np.isnan(result).any()
        if missing:
            warnings.warn(_WARNINGS[op], RuntimeWarning, stacklevel=4)
    if out is None:
        return result
    if (
        type(out) is not np.ndarray
        or out.shape != result.shape
        or out.dtype != result.dtype
        or not out.flags.carray
    ):
        raise ValueError(
            "Expected an aligned, writable C output with the result shape and dtype"
        )
    np.copyto(out, result, casting="no")
    return out


def _layout(shape, axes):
    # Combine the reduced dimensions without moving an original slow axis
    # onto the fast pairwise path. A gap in a tuple ends a pairwise block.
    kept = tuple(i for i in range(len(shape)) if i not in axes)
    if not kept:
        return 2, 1, 0, axes
    block = 1
    for i in reversed(range(len(shape))):
        if i not in axes and shape[i] != 1:
            break
        block *= shape[i]
    size = prod(shape[i] for i in axes)
    if block == 1 and size != 1:
        return 0, prod(shape[i] for i in kept), 0, axes + kept
    return 1, size, block if block != size else 0, kept + axes


def reduce(
    a,
    axis,
    op,
    out,
    keepdims,
    fast,
    dtype=None,
    ddof=0.0,
    *,
    where=True,
    initial=None,
    mean=None,
    correction=None,
):
    _dtype(dtype)
    if correction is not None:
        if ddof != 0:
            raise ValueError("ddof and correction cannot both be provided")
        ddof = correction
    if op in (2, 3):
        if not isinstance(ddof, (float, int, np.integer, np.floating)):
            raise TypeError("Expected a real scalar ddof")
        ddof = float(ddof)
    if op in (6, 7) and isinstance(axis, tuple):
        raise TypeError("Index reductions require a single axis")
    if (
        fast
        and axis is None
        and not keepdims
        and where is True
        and mean is None
        and initial is None
    ):
        value = fast.nan_reduce(a, op, ddof)
        if value is not NotImplemented:
            if out is None and value == value:
                return value
            return _finish(value, op, out)
    x = real_array(a)
    if (
        x.ndim == 0
        and axis is not None
        and not isinstance(axis, tuple)
        and index(axis) in (0, -1)
    ):
        axis = None
    axes = tuple(sorted(normalize_axes(x.ndim, axis)))
    kept_shape = tuple(1 if i in axes else d for i, d in enumerate(x.shape))
    shape = (
        kept_shape
        if keepdims
        else tuple(d for i, d in enumerate(x.shape) if i not in axes)
    )
    dim, cols, block, order = _layout(x.shape, axes)
    data = x.transpose(order)
    flags = 0
    mask = means = (0.0,)
    if where is not True:
        selected = np.asarray(where)
        if selected.dtype.kind != "b":
            raise TypeError("Expected a boolean where mask")
        mask = np.broadcast_to(selected, x.shape).transpose(order).astype(np.float64)
        flags |= 4
    if mean is not None:
        means = np.broadcast_to(real_array(mean), kept_shape)
        flags |= 2
    if initial is not None:
        if np.ndim(initial):
            raise ValueError("Expected a scalar initial value")
        initial = float(initial)
        flags |= 1
    if flags or block:
        value = apply(
            "nan_reduce_ex",
            shape,
            data,
            mask,
            means,
            cols,
            dim,
            op,
            ddof,
            block,
            0.0 if initial is None else initial,
            flags,
        )
    else:
        value = apply("nan_reduce", shape, data, cols, dim, op, ddof)
    if op in (6, 7):
        value = value.astype(np.intp)
    return _finish(value, op, out)


def scan(a, axis, dtype, out, op):
    _dtype(dtype)
    x = real_array(a)
    if axis is None:
        x = x.ravel()
        axis = 0
    elif not x.ndim:
        x = x.reshape(1)
    axis = index(axis)
    moved = np.moveaxis(x, axis, -1)
    result = apply("scan", moved.shape, moved, moved.shape[-1], op)
    return _finish(np.moveaxis(result, -1, axis), op, out)
