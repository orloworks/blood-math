"""Translate NumPy axes and probability shapes to the Blood order-statistic ABI."""

from math import prod
from operator import index
import warnings

import numpy as np

from ._core import apply, real_array

METHODS = (
    "linear",
    "lower",
    "higher",
    "nearest",
    "midpoint",
    "inverted_cdf",
    "averaged_inverted_cdf",
    "closest_observation",
    "interpolated_inverted_cdf",
    "hazen",
    "weibull",
    "median_unbiased",
    "normal_unbiased",
)


def _axes(ndim, axis):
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


def _warn_nan():
    warnings.warn("All-NaN slice encountered", RuntimeWarning, stacklevel=4)


def evaluate(a, q, axis, method, keepdims, weights, flags, fast):
    if weights is not None and method != 5:
        raise ValueError("Only method='inverted_cdf' supports weights")
    # NumPy directly indexes integer quantile endpoints. Interpolating
    # float endpoints can change the sign of an exact zero.
    if method == 0 and not flags & 1 and type(q) is int:
        method = 1
    if fast is not None and axis is None and not keepdims and weights is None:
        result = fast.quantile(a, q, method, flags)
        if result is not NotImplemented:
            if flags & 2 and result != result:
                _warn_nan()
            return result
    x, probs = real_array(a), real_array(q)
    if method == 0 and not flags & 1 and np.asarray(q).dtype.kind in "iu":
        method = 1
    axes = _axes(x.ndim, axis)
    # Fold in storage order, even when the caller specifies reversed axes.
    # Shared weights arrive in the caller's axis order, full weights do not.
    reduced = tuple(sorted(axes))
    remaining = tuple(i for i in range(x.ndim) if i not in axes)
    shape = tuple(x.shape[i] for i in remaining)
    if keepdims:
        shape = tuple(1 if i in axes else n for i, n in enumerate(x.shape))
    shape = probs.shape + shape
    # Native column and row reductions avoid a transpose. Fold higher ranks
    # and tuple axes into rows, keeping the order of unselected dimensions.
    if len(axes) == x.ndim:
        dim, cols = 2, 1
    elif x.ndim == 2 and len(axes) == 1:
        dim, cols = axes[0], x.shape[1]
    else:
        dim, cols = 1, prod(x.shape[i] for i in axes)
        x = x.transpose(remaining + reduced)
    if weights is None:
        result = apply("quantiles", shape, x, probs, cols, dim, method, flags)
    else:
        w = real_array(weights)
        original_shape = np.shape(a)
        if w.shape == original_shape:
            if dim == 1 and (x.ndim != 2 or len(axes) != 1):
                w = w.transpose(remaining + reduced)
        elif axis is None or w.shape != tuple(original_shape[i] for i in axes):
            raise ValueError("Weights must match the data or the reduced dimensions")
        elif axes != reduced:
            w = w.transpose(tuple(axes.index(i) for i in reduced))
        result = apply("weighted_quantiles", shape, x, probs, w, cols, dim, flags)
    if flags & 2 and np.isnan(result).any():
        _warn_nan()
    return result
