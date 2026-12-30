"""Dense float64 math with native Blood kernels."""

from dataclasses import dataclass
from operator import index
import numpy as np
from ._core import (
    Dense,
    library_path,
    apply as _apply,
    array as _array,
    matrix as _matrix,
)
from . import linalg

__all__ = [
    "Dense",
    "library_path",
    "linalg",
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
    "add",
    "subtract",
    "multiply",
    "divide",
    "minimum",
    "maximum",
    "power",
]


def _cols(a):
    return a.shape[-1] if a.ndim else 1


def _unary(name, code):
    def call(x):
        x = _array(x)
        return _apply("unary", x.shape, x, code)

    call.__name__ = call.__qualname__ = name
    return call


def _binary(name, code):
    def call(a, b):
        a, b = _array(a), _array(b)
        shape = np.broadcast_shapes(a.shape, b.shape)
        return _apply("binary", shape, a, b, _cols(a), _cols(b), code)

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
    )
):
    globals()[_name] = _unary(_name, _code)
for _code, _name in enumerate(
    ("add", "subtract", "multiply", "divide", "minimum", "maximum", "power")
):
    globals()[_name] = _binary(_name, _code)


def clip(x, low, high):
    x = _array(x)
    return _apply("clip", x.shape, x, low, high)


def _axis(a, axis):
    if axis is None:
        return 2
    axis = index(axis)
    if not -a.ndim <= axis < a.ndim:
        raise ValueError("Axis out of bounds")
    return axis % a.ndim if a.ndim == 2 else 2


def _reduce(x, axis, op, ddof, keepdims):
    x = _array(x)
    dim = _axis(x, axis)
    shape = () if dim == 2 else (x.shape[1 - dim],)
    if keepdims:
        shape = tuple(1 if dim in (2, i) else n for i, n in enumerate(x.shape))
    result = _apply("reduce_axis", shape, x, _cols(x), dim, op, ddof)
    if op in (6, 7):
        result = result.astype(np.intp)
    return result


def _reduction(name, code):
    def call(x, axis=None, *, keepdims=False):
        return _reduce(x, axis, code, 0, keepdims)

    call.__name__ = call.__qualname__ = name
    return call


for _code, _name in (
    (0, "sum"),
    (1, "mean"),
    (4, "min"),
    (5, "max"),
    (6, "argmin"),
    (7, "argmax"),
    (9, "logsumexp"),
):
    globals()[_name] = _reduction(_name, _code)


def var(x, axis=None, *, ddof=0, keepdims=False):
    return _reduce(x, axis, 2, ddof, keepdims)


def std(x, axis=None, *, ddof=0, keepdims=False):
    return _reduce(x, axis, 3, ddof, keepdims)


def softmax(x, axis=-1):
    x = _array(x)
    return _apply("softmax", x.shape, x, _cols(x), _axis(x, axis))


def transpose(x):
    x = _array(x)
    return _apply("transpose", x.shape[::-1], x, _cols(x))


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
