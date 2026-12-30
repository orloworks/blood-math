"""Dense float64 math with native Blood kernels."""

import builtins
from dataclasses import dataclass
from operator import index
import numpy as np
from ._core import (
    Dense,
    _fast,
    library_path,
    apply as _apply,
    array as _array,
    real_array as _real_array,
    matrix as _matrix,
)
from . import linalg, _quantiles, _nan

__all__ = [
    "Dense",
    "library_path",
    "linalg",
    "gather",
    "sort",
    "cumsum",
    "cumprod",
    "cumulative_sum",
    "cumulative_prod",
    "moveaxis",
    "swapaxes",
    "sample",
    "csr_matvec",
    "csr_cg",
    "linear_fit",
    "linear_predict",
    "transpose",
    "matmul",
    "dot",
    "gram",
    "clip",
    "distances",
    "covariance",
    "softmax",
    "fit_scaler",
    "standardize",
    "fit_ridge",
    "RidgeModel",
    "var",
    "std",
    "sum",
    "mean",
    "min",
    "max",
    "argmin",
    "argmax",
    "logsumexp",
    "prod",
    "any",
    "all",
    "ptp",
    "count_nonzero",
    "polyval",
    "quantile",
    "percentile",
    "median",
    "nanquantile",
    "nanpercentile",
    "nanmedian",
    "nansum",
    "nanprod",
    "nanmean",
    "nanvar",
    "nanstd",
    "nanmin",
    "nanmax",
    "nanargmin",
    "nanargmax",
    "nancumsum",
    "nancumprod",
    "abs",
    "sqrt",
    "exp",
    "log",
    "log1p",
    "expm1",
    "sin",
    "cos",
    "tanh",
    "square",
    "negative",
    "sigmoid",
    "tan",
    "arcsin",
    "arccos",
    "arctan",
    "sinh",
    "cosh",
    "exp2",
    "log2",
    "log10",
    "cbrt",
    "floor",
    "ceil",
    "trunc",
    "rint",
    "reciprocal",
    "sign",
    "positive",
    "degrees",
    "radians",
    "logical_not",
    "arcsinh",
    "arccosh",
    "arctanh",
    "add",
    "subtract",
    "multiply",
    "divide",
    "minimum",
    "maximum",
    "power",
    "hypot",
    "arctan2",
    "copysign",
    "logaddexp",
    "logaddexp2",
    "equal",
    "not_equal",
    "less",
    "less_equal",
    "greater",
    "greater_equal",
    "logical_and",
    "logical_or",
    "logical_xor",
]


def _cols(a):
    return a.shape[-1] if a.ndim else 1


def _unary(name, code):
    def call(x):
        result = _fast.unary(x, code) if _fast else NotImplemented
        if result is NotImplemented:
            x = _array(x)
            result = _apply("unary", x.shape, x, code)
        return result.astype(bool) if name == "logical_not" else result

    call.__name__ = call.__qualname__ = name
    return call


def _binary(name, code):
    def call(a, b):
        result = _fast.binary(a, b, code) if _fast else NotImplemented
        if result is NotImplemented:
            a, b = _array(a), _array(b)
            shape = np.broadcast_shapes(a.shape, b.shape)
            result = _apply("binary", shape, a, b, _cols(a), _cols(b), code)
        return result.astype(bool) if code >= 12 else result

    call.__name__ = call.__qualname__ = name
    return call


for _code, _name in enumerate(
    (
        "abs",
        "sqrt",
        "exp",
        "log",
        "log1p",
        "expm1",
        "sin",
        "cos",
        "tanh",
        "square",
        "negative",
        "sigmoid",
        "tan",
        "arcsin",
        "arccos",
        "arctan",
        "sinh",
        "cosh",
        "exp2",
        "log2",
        "log10",
        "cbrt",
        "floor",
        "ceil",
        "trunc",
        "rint",
        "reciprocal",
        "sign",
        "positive",
        "degrees",
        "radians",
        "logical_not",
        "arcsinh",
        "arccosh",
        "arctanh",
    )
):
    if _name != "exp":
        globals()[_name] = _unary(_name, _code)


_EXP_CODES = {"auto": 2, "apple-arm64": 35, "glibc-x86_64": 36, "portable": 37}


def _store(result, out):
    if out is None:
        return result
    if (
        type(out) is not np.ndarray
        or out.dtype != np.float64
        or out.shape != result.shape
        or not out.flags.carray
    ):
        raise ValueError(
            "Expected a writable aligned C-contiguous float64 output of the result shape"
        )
    np.copyto(out, result, casting="no")
    return out


def exp(x, out=None, *, profile="auto"):
    """Compute float64 exp using the native target or a specific rounding profile."""
    try:
        code = _EXP_CODES[profile]
    except (KeyError, TypeError):
        raise ValueError(f"Unknown exp profile: {profile!r}") from None
    if _fast:
        result = _fast.unary(x, code)
        if result is not NotImplemented:
            return _store(result, out)
    x = _array(x)
    return _store(_apply("unary", x.shape, x, code), out)


for _code, _name in enumerate(
    (
        "add",
        "subtract",
        "multiply",
        "divide",
        "minimum",
        "maximum",
        "power",
        "hypot",
        "arctan2",
        "copysign",
        "logaddexp",
        "logaddexp2",
        "equal",
        "not_equal",
        "less",
        "less_equal",
        "greater",
        "greater_equal",
        "logical_and",
        "logical_or",
        "logical_xor",
    )
):
    if _name != "add":
        globals()[_name] = _binary(_name, _code)


_add = _binary("add", 0)


def add(a, b, out=None):
    """Add two inputs with broadcasting and an optional float64 output."""
    return _store(_add(a, b), out)


def polyval(coeffs, x):
    """Evaluate a nonempty vector of coefficients, highest degree first."""
    if _fast:
        result = _fast.polyval(coeffs, x)
        if result is not NotImplemented:
            return result
    coeffs, x = _array(coeffs), _array(x)
    if coeffs.ndim != 1:
        raise ValueError("Expected a coefficient vector")
    return _apply("polyval", x.shape, coeffs, x)


def clip(x, low, high):
    x = _array(x)
    return _apply("clip", x.shape, x, low, high)


def _quantile_api(name, flags):
    def call(
        a,
        q,
        axis=None,
        out=None,
        overwrite_input=False,
        method="linear",
        keepdims=False,
        *,
        weights=None,
    ):
        # overwrite_input grants permission to reuse the input. We preserve it.
        code = _quantiles.METHODS.index(method)
        return _store(
            _quantiles.evaluate(a, q, axis, code, keepdims, weights, flags, _fast), out
        )

    call.__name__ = call.__qualname__ = name
    call.__doc__ = f"Compute {name} over selected axes in float64. Probability dimensions come first."
    return call


quantile = _quantile_api("quantile", 0)
percentile = _quantile_api("percentile", 1)
nanquantile = _quantile_api("nanquantile", 2)
nanpercentile = _quantile_api("nanpercentile", 3)


def median(a, axis=None, out=None, overwrite_input=False, keepdims=False):
    """Middle value or arithmetic mean of the two middle values."""
    return _store(_quantiles.evaluate(a, 0.5, axis, 13, keepdims, None, 0, _fast), out)


def nanmedian(a, axis=None, out=None, overwrite_input=False, keepdims=False):
    """Compute the median after omitting NaNs in each slice."""
    return _store(_quantiles.evaluate(a, 0.5, axis, 13, keepdims, None, 2, _fast), out)


def nansum(
    a, axis=None, dtype=None, out=None, keepdims=False, initial=None, where=True
):
    return _nan.reduce(
        a, axis, 0, out, keepdims, _fast, dtype, initial=initial, where=where
    )


def nanprod(
    a, axis=None, dtype=None, out=None, keepdims=False, initial=None, where=True
):
    return _nan.reduce(
        a, axis, 8, out, keepdims, _fast, dtype, initial=initial, where=where
    )


def nanmean(a, axis=None, dtype=None, out=None, keepdims=False, *, where=True):
    return _nan.reduce(a, axis, 1, out, keepdims, _fast, dtype, where=where)


def nanvar(
    a,
    axis=None,
    dtype=None,
    out=None,
    ddof=0,
    keepdims=False,
    *,
    where=True,
    mean=None,
    correction=None,
):
    return _nan.reduce(
        a,
        axis,
        2,
        out,
        keepdims,
        _fast,
        dtype,
        ddof,
        where=where,
        mean=mean,
        correction=correction,
    )


def nanstd(
    a,
    axis=None,
    dtype=None,
    out=None,
    ddof=0,
    keepdims=False,
    *,
    where=True,
    mean=None,
    correction=None,
):
    return _nan.reduce(
        a,
        axis,
        3,
        out,
        keepdims,
        _fast,
        dtype,
        ddof,
        where=where,
        mean=mean,
        correction=correction,
    )


def nanmin(a, axis=None, out=None, keepdims=False, initial=None, where=True):
    return _nan.reduce(a, axis, 4, out, keepdims, _fast, initial=initial, where=where)


def nanmax(a, axis=None, out=None, keepdims=False, initial=None, where=True):
    return _nan.reduce(a, axis, 5, out, keepdims, _fast, initial=initial, where=where)


def nanargmin(a, axis=None, out=None, *, keepdims=False):
    return _nan.reduce(a, axis, 6, out, keepdims, _fast)


def nanargmax(a, axis=None, out=None, *, keepdims=False):
    return _nan.reduce(a, axis, 7, out, keepdims, _fast)


def nancumsum(a, axis=None, dtype=None, out=None):
    return _nan.scan(a, axis, dtype, out, 6)


def nancumprod(a, axis=None, dtype=None, out=None):
    return _nan.scan(a, axis, dtype, out, 7)


def _axis(a, axis):
    if axis is None:
        return 2
    axis = index(axis)
    if not -a.ndim <= axis < a.ndim:
        raise ValueError("Axis out of bounds")
    return axis % a.ndim if a.ndim == 2 else 2


def _reduce(x, axis, op, ddof, keepdims):
    if _fast and axis is None and keepdims is False and type(ddof) is int and ddof == 0:
        result = _fast.reduce(x, op)
        if result is not NotImplemented:
            return result
    x = _array(x)
    dim = _axis(x, axis)
    shape = () if dim == 2 else (x.shape[1 - dim],)
    if keepdims:
        shape = tuple(1 if dim in (2, i) else n for i, n in enumerate(x.shape))
    result = _apply("reduce_axis", shape, x, _cols(x), dim, op, ddof)
    if op in (6, 7, 14):
        result = result.astype(np.intp)
    elif op in (11, 12):
        result = result.astype(bool)
    return result


def _reduction(name, code):
    def call(x, axis=None, *, keepdims=False):
        return _reduce(x, axis, code, 0, keepdims)

    call.__name__ = call.__qualname__ = name
    return call


for _code, _name in (
    (4, "min"),
    (5, "max"),
    (6, "argmin"),
    (7, "argmax"),
    (9, "logsumexp"),
    (10, "prod"),
    (11, "any"),
    (12, "all"),
    (13, "ptp"),
):
    globals()[_name] = _reduction(_name, _code)


count_nonzero = _reduction("count_nonzero", 14)


def _stable_code(method, code):
    if method != "stable":
        raise ValueError("Expected method='numpy' or method='stable'")
    return code


def sum(x, axis=None, *, keepdims=False, method="numpy"):
    """Sum in NumPy float64 order, or use compensated addition with method='stable'."""
    return _reduce(
        x, axis, 15 if method == "numpy" else _stable_code(method, 0), 0, keepdims
    )


def mean(x, axis=None, *, keepdims=False, method="numpy"):
    """Mean in NumPy float64 order, or use compensated addition with method='stable'."""
    return _reduce(
        x, axis, 16 if method == "numpy" else _stable_code(method, 1), 0, keepdims
    )


def var(x, axis=None, *, ddof=0, keepdims=False, method="numpy"):
    """Variance in NumPy float64 order. Use method='stable' for large offsets."""
    return _reduce(
        x, axis, 17 if method == "numpy" else _stable_code(method, 2), ddof, keepdims
    )


def std(x, axis=None, *, ddof=0, keepdims=False, method="numpy"):
    """Standard deviation with the same reduction choices as var."""
    return _reduce(
        x, axis, 18 if method == "numpy" else _stable_code(method, 3), ddof, keepdims
    )


def softmax(x, axis=-1):
    x = _array(x)
    return _apply("softmax", x.shape, x, _cols(x), _axis(x, axis))


def _copy_permutation(x, view):
    # NumPy resolves axis numbers on a metadata-only view. Blood gathers the data.
    strides = tuple(s // x.itemsize for s in view.strides)
    return gather(x.ravel(), view.shape, strides)


def transpose(x, axes=None):
    x = _real_array(x)
    if axes is None and x.ndim <= 2:
        return _apply("transpose", x.shape[::-1], x, _cols(x))
    return _copy_permutation(x, x.transpose(axes))


def moveaxis(a, source, destination):
    x = _real_array(a)
    return _copy_permutation(x, np.moveaxis(x, source, destination))


def swapaxes(a, axis1, axis2):
    x = _real_array(a)
    return _copy_permutation(x, x.swapaxes(axis1, axis2))


def matmul(a, b):
    a, b = _array(a), _array(b)
    if not a.ndim or not b.ndim or a.shape[-1] != b.shape[0]:
        raise ValueError("Incompatible matrix dimensions")
    return _apply("matmul", a.shape[:-1] + b.shape[1:], a, b, a.shape[-1])


def dot(a, b):
    a, b = _array(a), _array(b)
    if not a.ndim or not b.ndim:
        return _apply(
            "binary", np.broadcast_shapes(a.shape, b.shape), a, b, _cols(a), _cols(b), 2
        )
    return matmul(a, b)


def gram(x):
    x = _matrix(x)
    p = x.shape[1]
    return _apply("gram", (p, p), x, p)


def covariance(x, *, ddof=1):
    """Rows are observations. Columns are features."""
    x = _matrix(x)
    p = x.shape[1]
    return _apply("covariance", (p, p), x, p, ddof)


def distances(a, b, *, squared=False):
    a, b = _matrix(a), _matrix(b)
    if a.shape[1] != b.shape[1]:
        raise ValueError("Different feature counts")
    return _apply("distances", (len(a), len(b)), a, b, a.shape[1], int(squared))


def fit_scaler(x):
    """Return column means and effective scales, with unit scale for constants."""
    x = _matrix(x)
    p = x.shape[1]
    result = _apply("scale_fit", (2, p), x, p)
    return result[0], result[1]


def standardize(x):
    center, scale = fit_scaler(x)
    values = _array(x)
    shifted = _apply(
        "binary", values.shape, values, center, _cols(values), len(center), 1
    )
    return _apply("binary", values.shape, shifted, scale, _cols(values), len(scale), 3)


_FORMAT = "blood-math/ridge/1"


@dataclass(frozen=True)
class RidgeModel:
    """Portable parameters for a fitted StandardScaler + Ridge pipeline."""

    columns: int
    values: tuple[float, ...]

    def __post_init__(self):
        p = self.columns
        if type(p) is not int or not 1 <= p <= 1024:
            raise ValueError("Invalid feature count")
        vals = _array(self.values)
        if (
            vals.shape != (3 * p + 1,)
            or not np.isfinite(vals).all()
            or (vals[p : 2 * p] <= 0).any()
        ):
            raise ValueError("Invalid model state")
        object.__setattr__(self, "values", tuple(vals.tolist()))

    def predict(self, x):
        x = _matrix(x)
        if x.shape[1] != self.columns:
            raise ValueError("Incompatible feature count")
        return _apply("predict", (len(x),), x, self.values)

    def to_dict(self):
        return {"format": _FORMAT, "columns": self.columns, "values": list(self.values)}

    @classmethod
    def from_dict(cls, state):
        if (
            not isinstance(state, dict)
            or state.get("format") != _FORMAT
            or not {"columns", "values"} <= state.keys()
        ):
            raise ValueError("Unknown Ridge model version")
        return cls(state["columns"], state["values"])


def fit_ridge(x, y, *, alpha=1.0):
    x, y = _matrix(x), _array(y)
    if y.shape != (len(x),):
        raise ValueError("Expected one response per row")
    p = x.shape[1]
    state = _apply("train", (3 * p + 1,), x, y, p, alpha)
    return RidgeModel(p, state)


def gather(x, shape, strides, offset=0, *, dtype=np.float64):
    """Copy a view from flat storage. Offset and signed strides count elements."""
    x = _array(x)
    dims = tuple(map(index, shape))
    strides = tuple(map(index, strides))
    dt = np.dtype(dtype)
    types = [np.dtype(k) for k in (np.float64, np.float32, np.int32, np.bool_)]
    if (
        x.ndim != 1
        or len(dims) != len(strides)
        or len(dims) > 64
        or builtins.any(n <= 0 for n in dims)
        or dt not in types
    ):
        raise ValueError("Invalid view or dtype")
    return _apply(
        "gather", dims, x, dims, strides, index(offset), types.index(dt)
    ).astype(dt, copy=False)


def _rows(x, axis, op):
    if _fast:
        if axis is None and op is not None:
            result = _fast.scan(x, op)
            if result is not NotImplemented:
                return result
        elif op is None and type(axis) is int and axis == -1:
            result = _fast.sort(x)
            if result is not NotImplemented:
                return result
    x = _array(x)
    if axis is None:
        x = x.ravel()
    else:
        x = np.moveaxis(x, axis, -1)
    width = x.shape[-1]
    result = (
        _apply("sort_rows", x.shape, x, width)
        if op is None
        else _apply("scan", x.shape, x, width, op)
    )
    return result if axis is None else np.moveaxis(result, -1, axis)


def sort(x, axis=-1):
    return _rows(x, axis, None)


def cumsum(x, axis=None):
    return _rows(x, axis, 0)


def cumprod(x, axis=None):
    return _rows(x, axis, 1)


def _cumulative(x, axis, dtype, out, include_initial, op):
    if dtype is not None and np.dtype(dtype) != np.float64:
        raise TypeError("Only float64 accumulation is supported")
    a = _real_array(x)
    if axis is None and a.ndim > 1:
        raise ValueError("An axis is required for multidimensional inputs")
    axis = 0 if axis is None else index(axis)
    if not a.ndim:
        a = a.reshape(1)
    if a.ndim == 1 and axis in (0, -1) and not include_initial:
        return _store(_rows(a, None, op), out)
    moved = np.moveaxis(a, axis, -1)
    width = moved.shape[-1]
    shape = (*moved.shape[:-1], width + int(bool(include_initial)))
    value = _apply("scan", shape, moved, width, op + (4 if include_initial else 0))
    return _store(np.moveaxis(value, -1, axis), out)


def cumulative_sum(x, /, *, axis=None, dtype=None, out=None, include_initial=False):
    return _cumulative(x, axis, dtype, out, include_initial, 0)


def cumulative_prod(x, /, *, axis=None, dtype=None, out=None, include_initial=False):
    return _cumulative(x, axis, dtype, out, include_initial, 1)


# The compiled views handle positional defaults and selected out buffers.
# Python still handles axis selection, conversions and broadcasting.
if _fast:
    exp = _fast._wrap(exp)
    add = _fast._wrap(add)
    nancumsum = _fast._wrap(nancumsum)
    nancumprod = _fast._wrap(nancumprod)
    cumsum = _fast._wrap(cumsum)
    cumprod = _fast._wrap(cumprod)
    count_nonzero = _fast._wrap(count_nonzero)


def sample(seed, distribution, size, first=0.0, second=1.0):
    """One fresh RandomState-compatible batch. Exponential uses first as its scale."""
    code = ("uniform", "normal", "exponential", "randint").index(distribution)
    values = _apply("sample", (index(size),), seed, code, first, second)
    return values.astype(np.int64) if distribution == "randint" else values


def csr_matvec(data, indices, indptr, x):
    return _apply("csr_matvec", (len(indptr) - 1,), data, indices, indptr, x)


def csr_cg(data, indices, indptr, rhs, *, rtol=1e-10, max_iter=500):
    """Zero initial guess. The caller supplies a symmetric positive definite matrix."""
    return _apply("csr_cg", (len(rhs),), data, indices, indptr, rhs, rtol, max_iter)


def linear_fit(
    x, y, *, alpha=0.0, l1_ratio=0.0, fit_intercept=True, tol=1e-10, max_iter=10000
):
    """Return coefficients followed by intercept. See API.md for penalty scaling."""
    x, y = _matrix(x), _array(y)
    p = x.shape[1]
    if y.shape != (len(x),):
        raise ValueError("Expected one response per row")
    return _apply(
        "linear_fit",
        (p + 1,),
        x,
        y,
        p,
        alpha,
        l1_ratio,
        int(fit_intercept),
        tol,
        max_iter,
    )


def linear_predict(x, model):
    x, model = _matrix(x), _array(model)
    if model.shape != (x.shape[1] + 1,):
        raise ValueError("Incompatible model")
    return _apply("linear_predict", (len(x),), x, model)


_ALIASES = {
    "absolute": "abs",
    "acos": "arccos",
    "acosh": "arccosh",
    "asin": "arcsin",
    "asinh": "arcsinh",
    "atan": "arctan",
    "atanh": "arctanh",
    "deg2rad": "radians",
    "rad2deg": "degrees",
    "pow": "power",
    "true_divide": "divide",
    "atan2": "arctan2",
    "amin": "min",
    "amax": "max",
    "permute_dims": "transpose",
}
for _alias, _target in _ALIASES.items():
    globals()[_alias] = globals()[_target]
__all__.extend(_ALIASES)
