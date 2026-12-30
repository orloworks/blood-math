"""Check high-level native and Wasm interfaces directly against NumPy and SciPy."""

import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
from scipy import special
from scipy.spatial.distance import cdist
import blood_math as bm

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
record("reduce", ["sum", [1e16, 1, -1e16]], bm.sum([1e16, 1, -1e16]), 1.0)
record("reduce", ["norm", [3e200, 4e200]], bm.linalg.norm([3e200, 4e200]), 5e200)
record(
    "softmax",
    [[1000.0, 1001.0]],
    bm.softmax([1000.0, 1001.0]),
    special.softmax([1000.0, 1001.0]),
)
for bad in [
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

if installed:
    script, target = "parity.mjs", "--installed"
else:
    script, target = "tests/parity.mjs", str(path.with_suffix(".wasm"))
query = dict(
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
close(response["predictions"], [1.5, 10.5])
close(bm.RidgeModel.from_dict(response["model"]).predict(unseen), [1.5, 10.5])
assert names == set(contract["methods"]), names ^ set(contract["methods"])
print(
    len(cases),
    "reference cases passed on native and Wasm across",
    len(names),
    "numerical entry points",
)
