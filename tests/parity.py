"""Check high-level native and Wasm interfaces directly against NumPy and SciPy."""

import base64
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
from scipy import special, sparse
from sklearn.linear_model import Ridge, LinearRegression, ElasticNet, Lasso
from scipy.spatial.distance import cdist
import blood_math as bm
from exp_reference import exp_reference, reference_name
import quantiles
import nan_reductions

rng = np.random.default_rng(8301)
cases = []
checks = []
names = set()
installed = "--installed" in sys.argv
path = bm.library_path()
if installed:
    assert path.resolve().is_relative_to(Path.cwd() / "site")
raw = bm.Dense(path)
contract = bm.Dense._contract
symbols = {op["symbol"] for op in contract["methods"].values()} | {"bm_abi"}
header = path.with_suffix(".h").read_text()
assert set(re.findall(r"^extern int32_t (bm_\w+)\(", header, re.M)) == symbols


def close(actual, expected, *, atol=2e-11, rtol=3e-11):
    a = np.ravel(actual)
    e = np.ravel(expected)
    assert a.shape == e.shape, (a.shape, e.shape)
    assert np.isfinite(a).all()
    np.testing.assert_allclose(a, e, rtol=rtol, atol=atol)


def record(name, args, actual, expected=None, *, verify=None):
    def encode(x):
        if isinstance(x, np.ndarray):
            return x.ravel().tolist()
        return x

    if verify is None:
        assert expected is not None
        assert np.shape(actual) == np.shape(expected), (
            name,
            np.shape(actual),
            np.shape(expected),
        )

        def verify(z):
            close(z, expected)

    if isinstance(actual, tuple):
        actual = np.concatenate([np.ravel(x) for x in actual])
    verify(np.ravel(actual))
    cases.append([name, *map(encode, args)])
    checks.append(verify)
    low_level = {
        "cumulativeSum": "scan",
        "cumulativeProd": "scan",
        "fitRidge": "train",
        "dot": "matmul",
        "fitScaler": "scale_fit",
        "reduce": "reduce_axis",
    }.get(name, name)
    names.add(re.sub(r"[A-Z]", lambda match: "_" + match[0].lower(), low_level))


def check_svd(x):
    m, n = x.shape
    k = min(m, n)
    scale = np.max(np.abs(x)) or 1.0
    singular = np.linalg.svd(x, compute_uv=False)

    def verify_svd(z):
        u, s, vh = (
            z[: m * k].reshape(m, k),
            z[m * k : m * k + k],
            z[m * k + k :].reshape(k, n),
        )
        close(u.T @ u, np.eye(k))
        close(vh @ vh.T, np.eye(k))
        close((u * (s / scale)) @ vh, x / scale)
        close(s / scale, singular / scale)
        assert (s >= 0).all() and (np.diff(s) <= 0).all()

    record("svd", [x, n], bm.linalg.svd(x), verify=verify_svd)


def decompositions(x):
    m, n = x.shape
    k = min(m, n)
    scale = max(1.0, np.max(np.abs(x)))

    def verify_qr(z):
        q, r = z[: m * k].reshape(m, k), z[m * k :].reshape(k, n)
        close(q.T @ q, np.eye(k))
        close(np.tril(r, -1), np.zeros_like(r))
        close((q @ r) / scale, x / scale)

    record("qr", [x, n], bm.linalg.qr(x), verify=verify_qr)
    check_svd(x)
    y = rng.normal(size=m)
    beta, _, rank, _ = np.linalg.lstsq(x, y, rcond=1e-10)

    def verify_solution(z):
        assert z[-1] == rank
        close(z[:-1], beta, rtol=2e-9, atol=1e-9)

    record(
        "leastSquares",
        [x, y, n, 1e-10],
        bm.linalg.least_squares(x, y, 1e-10),
        verify=verify_solution,
    )


def square(a):
    n = len(a)

    def verify_eigh(z):
        w, v = z[:n], z[n:].reshape(n, n)
        close(w, np.linalg.eigvalsh(a))
        close(v.T @ v, np.eye(n))
        close((v * w) @ v.T, a)

    record("eigh", [a], bm.linalg.eigh(a), verify=verify_eigh)
    spd = a @ a.T + 1.5 * np.eye(n)
    spd = (spd + spd.T) * 0.5
    b = rng.normal(size=n)
    mat = rng.normal(size=(n, 3))
    record("cholesky", [spd], bm.linalg.cholesky(spd), np.linalg.cholesky(spd))
    record("solveSpd", [spd, b], bm.linalg.solve_spd(spd, b), np.linalg.solve(spd, b))
    record("solve", [spd, mat], bm.linalg.solve(spd, mat), np.linalg.solve(spd, mat))
    close(bm.linalg.inv(spd), np.linalg.inv(spd))


# Exercise orthogonality and reconstruction even when the whole matrix is tiny.
stress = np.random.default_rng(171)
for m, n in [
    (8, 8),
    (3, 17),
    (17, 3),
    (34, 25),
    (25, 34),
    (100, 10),
    (24, 24),
    (83, 82),
]:
    for mode in range(6):
        x = stress.normal(size=(m, n))
        if mode == 1:
            x = x[:, :1] @ stress.normal(size=(1, n))
        elif mode == 2:
            x[:, -1] = x[:, 0] + x[:, 1]
        elif mode == 3:
            x *= np.geomspace(1e-10, 1e3, n)
        elif mode == 4:
            x *= 1e-150
        elif mode == 5:
            x *= 1e150
        check_svd(x)

for n in (1, 2, 3, 4, 5, 8, 11, 16, 31):
    x = rng.normal(size=(n, n))
    square(x + x.T)
    decompositions(x)
square(np.eye(7))
square(np.zeros((4, 4)))
for m, n in ((1, 7), (6, 1), (5, 11), (11, 5), (9, 19), (25, 8), (16, 64), (64, 16)):
    x = rng.normal(size=(m, n))
    decompositions(x)
    if n > 1:
        x = x.copy()
        x[:, -1] = x[:, 0]
        decompositions(x)
    decompositions(np.zeros((m, n)))
record(
    "solve", [[0, 1, 1, 0], [3, 5]], bm.linalg.solve([[0, 1], [1, 0]], [3, 5]), [5, 3]
)
for rows, p in [
    (1, 1),
    (2, 3),
    (13, 4),
    (37, 8),
    (127, 9),
    (128, 6),
    (129, 11),
    (252, 5),
    (511, 12),
]:
    a = rng.normal(size=(rows, p))
    b = rng.normal(size=(p, 7))
    for op in (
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
    ):
        x = abs(a) + 0.01 if op in ("sqrt", "log", "log1p") else a
        ref = special.expit if op == "sigmoid" else getattr(np, op)
        record("unary", [op, x], getattr(bm, op)(x), ref(x))
    for op in ("add", "subtract", "multiply", "divide", "minimum", "maximum", "power"):
        x = abs(a) + 0.1 if op == "power" else a
        for y in (
            rng.uniform(0.5, 1.5, size=p),
            rng.uniform(0.5, 1.5, size=(rows, 1)),
            np.asarray(0.5),
        ):
            record(
                "binary",
                [op, x, y, p, y.shape[-1] if y.ndim else 1],
                getattr(bm, op)(x, y),
                getattr(np, op)(x, y),
            )
    for axis in (None, 0, 1):
        ax = 2 if axis is None else axis
        for op in (
            "sum",
            "mean",
            "var",
            "std",
            "min",
            "max",
            "argmin",
            "argmax",
            "norm",
            "logsumexp",
        ):
            fn = bm.linalg.norm if op == "norm" else getattr(bm, op)
            ref = {"norm": np.linalg.norm, "logsumexp": special.logsumexp}.get(
                op, getattr(np, op, None)
            )
            record("reduce", [op, a, p, ax], fn(a, axis=axis), ref(a, axis=axis))
        record(
            "softmax",
            [a, p, ax],
            bm.softmax(a, axis=axis),
            special.softmax(a, axis=axis),
        )
    record("clip", [a, -0.7, 0.6], bm.clip(a, -0.7, 0.6), np.clip(a, -0.7, 0.6))
    record("transpose", [a, p], bm.transpose(a), a.T)
    record("matmul", [a, b, p], bm.matmul(a, b), a @ b)
    record("dot", [a[0], a[-1]], bm.dot(a[0], a[-1]), a[0] @ a[-1])
    record("gram", [a, p], bm.gram(a), a.T @ a)
    record("distances", [a, b.T, p], bm.distances(a, b.T), cdist(a, b.T))
    record(
        "distances",
        [a, b.T, p, True],
        bm.distances(a, b.T, squared=True),
        cdist(a, b.T, "sqeuclidean"),
    )
    record(
        "covariance",
        [a, p, 0],
        bm.covariance(a, ddof=0),
        np.atleast_2d(np.cov(a.T, ddof=0)),
    )
    if rows > 1:
        record("covariance", [a, p], bm.covariance(a), np.atleast_2d(np.cov(a.T)))
        record(
            "reduce",
            ["var", a, p, 0, 1],
            bm.var(a, axis=0, ddof=1),
            a.var(axis=0, ddof=1),
        )
        close(bm.standardize(a), (a - a.mean(0)) / a.std(0))
    sigma = a.std(axis=0)
    record(
        "fitScaler",
        [a, p],
        np.stack(bm.fit_scaler(a)),
        np.stack([a.mean(0), np.where(sigma == 0, 1, sigma)]),
    )
    close(bm.mean(a, axis=-1, keepdims=True), a.mean(-1, keepdims=True))
    close(bm.sum(a[:, ::-1]), a.sum())
    close(bm.matmul(a, b[:, 0]), a @ b[:, 0])
x = np.array([[1.0, 2.0], [3.0, 2.0], [5.0, 2.0]])
y = np.array([2.0, 6.0, 10.0])
unseen = np.array([[0.0, 2.0], [6.0, 2.0]])
model = bm.fit_ridge(x, y)
record(
    "fitRidge",
    [x, y, 2],
    np.asarray(model.values),
    np.array([3, 2, np.sqrt(8 / 3), 1, 3 * np.sqrt(8 / 3) / 2, 0, 6]),
)
ref = raw.train_reference(x.ravel(), y, 2, 1.0, dict(length=7, capacity=7))
assert ref["status"] == 1
record("trainReference", [x, y, 2, 1.0], ref["values"], np.array(model.values))
record("predict", [unseen, model.to_dict()], model.predict(unseen), [1.5, 10.5])
for op in ("sigmoid", "tanh"):
    x = np.array([-1000.0, -1.0, 0.0, 1.0, 1000.0])
    record(
        "unary",
        [op, x],
        getattr(bm, op)(x),
        special.expit(x) if op == "sigmoid" else np.tanh(x),
    )
cancel = np.array([1e16, 1.0, -1e16])
record("reduce", ["sum", cancel], bm.sum(cancel), np.sum(cancel))
record(
    "reduce", ["sum", cancel, 3, 2, 0, "stable"], bm.sum(cancel, method="stable"), 1.0
)
record("reduce", ["norm", [3e200, 4e200]], bm.linalg.norm([3e200, 4e200]), 5e200)
record(
    "softmax",
    [[1000.0, 1001.0]],
    bm.softmax([1000.0, 1001.0]),
    special.softmax([1000.0, 1001.0]),
)
# Check SIMD tails, small rows, ddof, strided inputs and finite validation.
for width in (1, 7, 8, 15, 16, 17, 127, 128, 129, 255, 256, 257, 1025):
    points = np.linspace(-1.0, 1.0, width * 2).reshape(2, width)[:, ::-1]
    for coeffs in ([2.5], [0.5, -3.0, 2.0], [1.0, 2.0, 0.0, -1.0, 0.0, 4.0]):
        record(
            "polyval",
            [coeffs, points],
            bm.polyval(coeffs, points),
            np.polyval(coeffs, points),
        )
    for op in ("var", "std"):
        for axis in (None, 1):
            correction = int(width > 1)
            record(
                "reduce",
                [op, points, width, 2 if axis is None else axis, correction],
                getattr(bm, op)(points, axis=axis, ddof=correction),
                getattr(np, op)(points, axis=axis, ddof=correction),
            )
    mask = np.where(points > 0, points, -0.0)
    close(
        bm.count_nonzero(mask, axis=-1, keepdims=True),
        np.count_nonzero(mask, axis=-1, keepdims=True),
    )
    assert bm.count_nonzero(mask, axis=1, keepdims=True).shape == (2, 1)
    record(
        "reduce",
        ["count_nonzero", mask],
        bm.count_nonzero(mask),
        np.count_nonzero(mask),
    )

# Center the reference first so a large common shift cannot round away the mean.
for offsets in (np.arange(259) % 7, np.zeros(259), np.r_[259.0, np.zeros(258)]):
    shifted = 1e15 + offsets
    for ddof in (0, 1, 258):
        record(
            "reduce",
            ["var", shifted, 259, 2, ddof, "stable"],
            bm.var(shifted, ddof=ddof, method="stable"),
            np.var(offsets, ddof=ddof),
        )
record("polyval", [[2, 1], [3]], bm.polyval([2, 1], 3), 7.0)
for at in (0, 4, 128, 256):
    invalid = np.ones(257)
    invalid[at] = np.nan
    for func in (bm.var, bm.ptp, bm.count_nonzero, bm.cumsum, bm.cumprod):
        with np.testing.assert_raises(ValueError):
            func(invalid)

# Exercise every extended opcode and ABI method through both public clients.
for width in (1, 3, 4, 7, 8, 17, 129):
    a = rng.uniform(-0.95, 0.95, size=(5, width))
    a[0, 0] = 0.0
    b = rng.uniform(0.25, 1.1, size=(5, width))
    for op in (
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
    ):
        v = 1.0 + abs(a) if op in ("log2", "log10", "reciprocal", "arccosh") else a
        z = getattr(bm, op)(v)
        e = getattr(np, op)(v)
        assert z.dtype == e.dtype
        record("unary", [op, v], z, e)
    for op in (
        "add",
        "subtract",
        "multiply",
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
    ):
        for v in (b, b[:1, :]):
            z = getattr(bm, op)(a, v)
            e = getattr(np, op)(a, v)
            assert z.dtype == e.dtype
            record("binary", [op, a, v, width, width], z, e)
    for axis in (0, 1, None):
        for op in ("all", "any", "prod", "ptp", "count_nonzero"):
            z = getattr(bm, op)(a, axis=axis)
            e = getattr(np, op)(a, axis=axis)
            assert z.dtype == np.asarray(e).dtype
            record("reduce", [op, a, width, 2 if axis is None else axis], z, e)
    record("scan", [a, width, 0], bm.cumsum(a, axis=1), a.cumsum(axis=1))
    record("scan", [a, width, 1], bm.cumprod(a, axis=1), a.cumprod(axis=1))
    for code, func in ((2, np.minimum), (3, np.maximum)):
        result = raw.scan(a.ravel(), width, code, dict(length=a.size, capacity=a.size))
        assert result["status"] == 1
        record(
            "scan",
            [a, width, code],
            result["values"].reshape(a.shape),
            func.accumulate(a, axis=1),
        )
    record("sortRows", [a, width], bm.sort(a), np.sort(a))
    close(bm.cumsum(a, axis=0), a.cumsum(axis=0))
    close(bm.sort(a, axis=0), np.sort(a, axis=0))
    record("matmul", [a, b.T, width], bm.matmul(a, b.T), a @ b.T)

for seed in (0, 1, 17, 2**32 - 1):
    for size in (1, 2, 31, 312, 313, 4097):
        for dist, lo, hi in [
            ("uniform", -3.0, 7.0),
            ("normal", -0.2, 2.0),
            ("exponential", 0.6, 1.0),
            ("randint", -50, 73),
        ]:
            gen = np.random.RandomState(seed)
            e = (
                gen.exponential(lo, size)
                if dist == "exponential"
                else getattr(gen, dist)(lo, hi, size)
            )
            z = bm.sample(seed, dist, size, lo, hi)
            assert z.dtype == e.dtype
            record("sample", [seed, dist, size, lo, hi], z, e)

a = np.arange(24.0) / 3 - 4
for v in (
    a[::-1],
    a[2::3],
    a.reshape(2, 3, 4).transpose(2, 0, 1)[:, ::-1],
    np.broadcast_to(a[:4], (4, 3, 2, 4)),
):
    shape = list(v.shape)
    strides = [k // 8 for k in v.strides]
    offset = (v.ctypes.data - a.ctypes.data) // 8
    for code, dt in enumerate([np.float64, np.float32, np.int32, np.bool_]):
        z = bm.gather(a, shape, strides, offset, dtype=dt)
        assert z.dtype == np.dtype(dt)
        record("gather", [a, shape, strides, offset, code], z, v.astype(dt))

for n in (1, 2, 3, 8, 19, 129):
    x = rng.normal(size=(n, n))
    x[abs(x) < 1.3] = 0.0
    mat = sparse.csr_matrix(x.T @ x + 5 * np.eye(n))
    rhs = rng.normal(size=n)
    args = [mat.data, mat.indices, mat.indptr, rhs]
    record("csrMatvec", args, bm.csr_matvec(*args), mat @ rhs)
    e, status = sparse.linalg.cg(mat, rhs, rtol=1e-13, maxiter=500)
    assert status == 0
    record("csrCg", args + [1e-13], bm.csr_cg(*args, rtol=1e-13), e)
for args in (
    ([1.0, -1.0, 3.0], [0, 0, 1], [0, 2, 2, 3], [4.0, 5.0]),
    ([], [], [0, 0, 0], [2.0]),
):
    mat = sparse.csr_matrix(args[:3], shape=(len(args[2]) - 1, len(args[3])))
    record("csrMatvec", list(args), bm.csr_matvec(*args), mat @ args[3])

for rows, p in [(6, 2), (12, 7), (51, 4), (252, 8), (1024, 12)]:
    x = rng.normal(size=(rows, p))
    y = rng.normal(size=rows)
    linear_test = rng.normal(size=(17, p))
    for intercept in (False, True):
        for alpha, ratio, model_ref in [
            (0.0, 0.0, LinearRegression()),
            (0.2, 0.0, Ridge(alpha=0.2, solver="cholesky")),
            (0.05, 1.0, Lasso(alpha=0.05, tol=1e-13, max_iter=10000)),
            (
                0.05,
                0.4,
                ElasticNet(alpha=0.05, l1_ratio=0.4, tol=1e-13, max_iter=10000),
            ),
        ]:
            model_ref.set_params(fit_intercept=intercept).fit(x, y)
            z = bm.linear_fit(
                x, y, alpha=alpha, l1_ratio=ratio, fit_intercept=intercept, tol=1e-13
            )
            record(
                "linearFit",
                [x, y, p, alpha, ratio, intercept, 1e-13],
                z,
                np.append(model_ref.coef_, model_ref.intercept_),
            )
            record(
                "linearPredict",
                [linear_test, z],
                bm.linear_predict(linear_test, z),
                model_ref.predict(linear_test),
            )

for bad in [
    lambda: bm.gather([1, 2], (3,), (-1,), 1),
    lambda: bm.sample(12, "normal", 3, 0, -1),
    lambda: bm.csr_matvec([1], [0.5], [0, 1], [1]),
    lambda: bm.csr_cg([1.0, 3.0], [0, 1], [0, 1, 2], [1.0, 1.0], max_iter=1),
    lambda: bm.linear_fit([[1.0, 2.0]], [1.0], l1_ratio=-1),
    lambda: bm.add([1, np.inf], [2, 3]),
    lambda: bm.multiply([1, 2, 3], [1, 2, np.nan]),
    lambda: bm.exp([-np.inf]),
    lambda: bm.var([1, np.inf]),
    lambda: bm.mean([1], method="unknown"),
    lambda: bm.polyval([], [1]),
    lambda: bm.polyval([[1, 2]], [1]),
    lambda: bm.polyval([1], [np.nan]),
    lambda: bm.polyval([1e308, 0], np.full(16, 2.0)),
    lambda: bm.cumsum([[1e308, 1e308], [1, 2]], axis=1),
    lambda: bm.cumprod([1e308, 2.0, 0.0]),
    lambda: bm.log(-1),
    lambda: bm.sqrt(-1),
    lambda: bm.divide(3, 0),
    lambda: bm.mean([]),
    lambda: bm.add([1, 2], [1, 2, 3]),
    lambda: bm.std([1], ddof=1),
    lambda: bm.exp(1000),
    lambda: bm.sum([np.nan]),
    lambda: bm.add([1j], [2]),
    lambda: bm.var([[1]], axis=2),
    lambda: bm.gram([1, 2]),
    lambda: bm.clip([1], 2, 1),
    lambda: bm.linalg.solve([[1, 2], [2, 4]], [1, 2]),
    lambda: bm.linalg.eigh([[1, 2], [0, 1]]),
    lambda: bm.linalg.cholesky([[1, 2], [2, 1]]),
    lambda: bm.RidgeModel.from_dict({"format": "wrong"}),
    lambda: bm.fit_ridge([[1], [2]], [1, 2], alpha=0.0),
    lambda: model.predict([[1]]),
]:
    with np.testing.assert_raises((ValueError, np.linalg.LinAlgError)):
        bad()


# The usual tolerance checks cannot catch a change in reduction order.
# Send each array once and compare the raw little-endian doubles in Node too.
def packed(values):
    return base64.b64encode(np.asarray(values, dtype="<f8").tobytes()).decode()


def reduction_inputs():
    gen = np.random.default_rng(750)
    yield np.array([1e16, 1.0, -1e16])
    yield np.full(9, -0.0)
    yield 1e15 + np.arange(259) % 7
    for n in (
        1,
        2,
        7,
        8,
        9,
        15,
        16,
        17,
        120,
        127,
        128,
        129,
        135,
        136,
        137,
        255,
        256,
        257,
        4097,
        8192,
        8193,
        16387,
        1048579,
    ):
        yield gen.normal(size=n)
    for shape in ((129, 1), (1, 129), (7, 129), (257, 3), (8, 16)):
        yield gen.normal(size=shape)


reductions = []
exact_count = 0
for x in reduction_inputs():
    requests = []
    for axis in (None, 0, 1) if x.ndim == 2 else (None,):
        length = x.size if axis is None else x.shape[axis]
        for op in ("sum", "mean", "var", "std"):
            spread = op in ("var", "std")
            for ddof in sorted({0, 1, length - 1}) if spread and length > 1 else [0]:
                kw = {"ddof": ddof} if spread else {}
                expected = getattr(np, op)(x, axis=axis, **kw)
                actual = getattr(bm, op)(x, axis=axis, **kw)
                assert actual.shape == expected.shape and actual.dtype == expected.dtype
                assert actual.tobytes() == expected.tobytes(), (x.shape, op, axis, ddof)
                requests.append(
                    [op, 2 if axis is None else axis, ddof, packed(expected)]
                )
                exact_count += 1
    reductions.append([packed(x), x.shape[-1], requests])

# Captured from separate NumPy 2.4.6 runs on Apple arm64 and glibc x86-64.
# Hash the whole grid, not just those values where the two platforms differ.
exp_grid = np.arange(-65536, 65537, dtype=np.float64) / 65536.0
exp_hashes = {
    "apple-arm64": "e67b341fe99123889dc20a593d0f164e2d226427352ecbab046109fda7f6f0c9",
    "glibc-x86_64": "2774404e4a814462ce7f9022ec061c1d043fc23919cc744c7523e1f41fe0102f",
}
for profile, expected_hash in exp_hashes.items():
    result = bm.exp(exp_grid, profile=profile)
    assert hashlib.sha256(result).hexdigest() == expected_hash, profile
    for invalid in (float("nan"), float("inf"), -float("inf"), 709.7827128933841):
        with np.testing.assert_raises(ValueError):
            bm.exp([invalid], profile=profile)
with np.testing.assert_raises(ValueError):
    bm.exp([1.0], profile="unknown")

# Include a Linux half-step, the smallest output, and the last finite input.
exp_edges = np.array(
    [
        -1e300,
        -745.1332191019412,
        -745.1332191019411,
        -708.696962817585,
        -512.0,
        -0.9942169189453125,
        -0.0,
        0.0,
        1e-300,
        1.0,
        709.782712893384,
    ]
)
exp_checks = []
for x in (exp_grid, exp_edges):
    reference = exp_reference(x)
    actual = bm.exp(x)
    assert actual.shape == x.shape and actual.dtype == x.dtype
    assert actual.tobytes() == reference.tobytes()
    exp_checks.append([packed(x), hashlib.sha256(reference).hexdigest()])

if installed:
    script, target = "parity.mjs", "--installed"
else:
    script, target = "tests/parity.mjs", str(path.with_suffix(".wasm"))
for alias in (
    "absolute",
    "acos",
    "acosh",
    "asin",
    "asinh",
    "atan",
    "atanh",
    "deg2rad",
    "rad2deg",
):
    values = (
        np.array([1.0, 1.5, 2.0]) if alias == "acosh" else np.array([-0.25, 0.125, 0.5])
    )
    record(
        "unary", [alias, values], getattr(bm, alias)(values), getattr(np, alias)(values)
    )
for alias in ("pow", "atan2", "true_divide"):
    left, right = np.array([1.0, 2.0, 4.0]), np.array([0.5, 1.5, -2.0])
    record(
        "binary",
        [alias, left, right],
        getattr(bm, alias)(left, right),
        getattr(np, alias)(left, right),
    )
for alias in ("amin", "amax"):
    record(
        "reduce",
        [alias, values],
        getattr(bm, alias)(values),
        getattr(np, alias)(values),
    )

cube = np.linspace(-0.91, 1.05, 24).reshape(2, 3, 4)
for name, args in [
    ("permute_dims", ((2, 0, 1),)),
    ("transpose", ()),
    ("moveaxis", ([0, 2], [2, 0])),
    ("swapaxes", (1, -1)),
]:
    ref = getattr(np, name)(cube, *args)
    record(
        "gather",
        [cube, ref.shape, [k // 8 for k in ref.strides]],
        getattr(bm, name)(cube, *args),
        ref,
    )
    quantiles.same(
        getattr(bm, name)(cube[:, :, ::-1], *args),
        getattr(np, name)(cube[:, :, ::-1], *args),
    )

for name, js_name in (
    ("cumulative_sum", "cumulativeSum"),
    ("cumulative_prod", "cumulativeProd"),
):
    func, ref = getattr(bm, name), getattr(np, name)
    for initial in (False, True):
        for source, axis in (
            (cube, 0),
            (cube[:, ::-1], 1),
            (cube, -1),
            (cube.ravel(), None),
            (np.array(-0.0), None),
        ):
            expected = ref(source, axis=axis, include_initial=initial)
            out = np.empty(expected.shape)
            assert (
                func(
                    source, axis=axis, dtype="float64", include_initial=initial, out=out
                )
                is out
            )
            quantiles.same(out, expected)
        record(
            js_name,
            [cube, 4, initial],
            func(cube, axis=-1, include_initial=initial),
            ref(cube, axis=-1, include_initial=initial),
        )
        quantiles.same(
            func([-0.0, 1.0], include_initial=initial),
            ref([-0.0, 1.0], include_initial=initial),
        )
    for bad in (
        lambda: func(cube),
        lambda: func(cube, axis=3),
        lambda: func([1.0], dtype=np.float32),
        lambda: func([1.0], out=np.zeros(2)),
        lambda: func([1e308, 1e308], include_initial=True),
    ):
        with np.testing.assert_raises((ValueError, TypeError)):
            bad()

nan_reductions.check_api(raw)
nan_checks = nan_reductions.fixtures(packed)
names.update(("nan_reduce", "nan_reduce_ex"))
quantiles.check_api(raw)
order_checks = quantiles.fixtures(packed)
names.update(("quantile", "quantiles", "weighted_quantiles"))
query = dict(
    orderChecks=order_checks,
    nanChecks=nan_checks,
    expChecks=exp_checks,
    expHashes=exp_hashes,
    reductions=reductions,
    cases=cases,
    symbols=sorted(symbols),
    model=model.to_dict(),
    unseen=unseen.ravel().tolist(),
)
response = json.loads(
    subprocess.check_output(
        ["node", script, target], input=json.dumps(query, allow_nan=False), text=True
    )
)
for i, (verify, result) in enumerate(zip(checks, response["results"], strict=True)):
    try:
        verify(np.asarray(result))
    except AssertionError as exc:
        raise AssertionError(f"Wasm check {i}, operation {cases[i][0]}") from exc
assert response["nanCount"] == sum(len(row[2]) for row in nan_checks)
print(f"{response['nanCount']} NaN-aware NumPy checks passed on native and Wasm")
assert response["orderCount"] == sum(len(row[2]) for row in order_checks)
print(
    f"{response['orderCount']} NumPy quantile, percentile and median comparisons passed on native and Wasm"
)
assert response["expCount"] == exp_grid.size + exp_edges.size
print(
    f"{response['expCount']} exp values matched {reference_name} on native and Wasm, both explicit profiles passed"
)
assert response["exactCount"] == exact_count
print(
    f"{exact_count} bitwise reduction checks passed on native and Wasm with NumPy {np.__version__}"
)
close(response["predictions"], [1.5, 10.5])
close(bm.RidgeModel.from_dict(response["model"]).predict(unseen), [1.5, 10.5])
assert names == set(contract["methods"]), names ^ set(contract["methods"])
print(
    len(cases),
    "reference cases passed on native and Wasm across",
    len(names),
    "numerical entry points",
)
