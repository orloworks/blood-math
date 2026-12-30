"""Compare release adapters to the last published revision and independent references."""

import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np
import scipy
from scipy import sparse
import sklearn
from sklearn.linear_model import Ridge, Lasso, ElasticNet, LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_info
import blood_math as bm

BASE = Path("build/baseline")
LIB = "bmath.dylib" if sys.platform == "darwin" else "bmath.so"
spec = importlib.util.spec_from_file_location("prior", BASE / "blood_math/__init__.py")
old = importlib.util.module_from_spec(spec)
sys.modules["prior"] = old
spec.loader.exec_module(old)
current = bm.Dense(Path("build") / LIB)
previous = old.Dense(BASE / "build" / LIB)
THREADS = [
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
]


def layout(n):
    return {"length": n, "capacity": n}


def checked(result):
    if result["status"] != 1:
        raise RuntimeError(f"Native status {result['status']}")
    return result["values"]


def runner(api, method, args, n):
    if method == "pipeline":
        x, y, z, p = args

        def pipeline():
            model = checked(api.train(x, y, p, 1.0, layout(3 * p + 1)))
            return checked(api.predict(z, model, layout(n)))

        return pipeline
    f = getattr(api, method)
    return lambda: checked(f(*args, layout(n)))


def direct(api, args, n):
    # Reuse caller-owned input and output. Include ctypes crossing and trap check.
    a, b, k = args
    out = np.empty(n)
    params = (a.ctypes.data, a.size, b.ctypes.data, b.size, k, out.ctypes.data, n)
    f = api.library.bm_matmul
    trap = api.library.blood_last_trap_code

    def call():
        if f(*params) != 1 or trap():
            raise RuntimeError("C matmul failed")
        return out

    return call


def cases():
    rng = np.random.default_rng(61031)
    for n in [1, 8, 32, 128, 252, 1024, 2520, 4096, 16384, 65536, 262144, 1048576]:
        a, b = rng.normal(size=(2, n))
        yield "add", [n], "binary", [a, b, n, n, 0], lambda: np.add(a, b), True
        yield "exp", [n], "unary", [a, 2], lambda: np.exp(a), True
        yield "sum", [n], "reduce_axis", [a, n, 2, 0, 0], lambda: np.sum(a), True
        yield "variance", [n], "reduce_axis", [a, n, 2, 2, 0], lambda: np.var(a), True
        yield "cumsum", [n], "scan", [a, n, 0], lambda: np.cumsum(a), False
        yield "sort", [n], "sort_rows", [a, n], lambda: np.sort(a), False
        yield (
            "normal",
            [n],
            "sample",
            [123, 1, 0.0, 1.0],
            lambda: np.random.RandomState(123).normal(size=n),
            False,
        )
    for m, k, n in [
        (d, d, d)
        for d in [1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 63, 64, 96, 128, 192, 256, 384, 512]
    ] + [
        (252, 8, 1),
        (252, 8, 4),
        (252, 8, 8),
        (2520, 8, 8),
        (2520, 32, 8),
        (2520, 32, 32),
        (10000, 8, 16),
        (10000, 64, 8),
        (100000, 8, 4),
        (4, 8192, 4),
        (1, 128, 4096),
        (127, 65, 17),
    ]:
        a = rng.normal(size=(m, k))
        b = rng.normal(size=(k, n))
        yield "matmul", [m, k, n], "matmul", [a, b, k], lambda: a @ b, True
    for n in [8, 64, 252, 1024, 4096, 16384, 65536, 262144]:
        mat = sparse.diags([-1.0, 4.0, -1.0], [-1, 0, 1], shape=(n, n), format="csr")
        b = rng.normal(size=n)
        args = [mat.data, mat.indices.astype(float), mat.indptr.astype(float), b]
        yield "csr_matvec", [n], "csr_matvec", args, lambda: mat @ b, False

        def solve():
            z, info = sparse.linalg.cg(mat, b, rtol=1e-10, maxiter=500)
            if info:
                raise RuntimeError("SciPy cg failed")
            return z

        yield "csr_cg", [n], "csr_cg", [*args, 1e-10, 500], solve, False
    for n, p in [
        (16, 4),
        (64, 8),
        (252, 8),
        (512, 8),
        (1024, 16),
        (2520, 8),
        (2520, 32),
        (2520, 64),
        (10000, 8),
        (10000, 32),
        (65536, 8),
        (100000, 8),
    ]:
        a = rng.normal(size=(n, p))
        y = rng.normal(size=n)
        z = rng.normal(size=(32, p))
        pipe = make_pipeline(StandardScaler(), Ridge(alpha=1.0, solver="cholesky"))
        yield (
            "scaled_ridge_predict",
            [n, p],
            "pipeline",
            [a, y, z, p],
            lambda: pipe.fit(a, y).predict(z),
            True,
        )
        yield "gram", [n, p], "gram", [a, p], lambda: a.T @ a, True
        for name, est, alpha, ratio in [
            ("ols", LinearRegression(), 0.0, 0.0),
            ("ridge", Ridge(alpha=1.0, solver="cholesky"), 1.0, 0.0),
            ("lasso", Lasso(alpha=0.001, tol=1e-10, max_iter=10000), 0.001, 1.0),
            (
                "elastic_net",
                ElasticNet(alpha=0.001, tol=1e-10, max_iter=10000, l1_ratio=0.4),
                0.001,
                0.4,
            ),
        ]:

            def fit():
                model = est.fit(a, y)
                return np.append(model.coef_, model.intercept_)

            yield (
                name,
                [n, p],
                "linear_fit",
                [a, y, p, alpha, ratio, 1, 1e-10, 10000],
                fit,
                False,
            )


@contextmanager
def host():
    with (
        TemporaryDirectory() as stage,
        subprocess.Popen(
            ["node", "benchmarks/sweep.mjs"],
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        ) as proc,
    ):

        def ask(**job):
            print(json.dumps(job), file=proc.stdin, flush=True)
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError(f"Node failed for {job}")
            return json.loads(line)

        try:
            yield Path(stage), ask
        finally:
            proc.stdin.close()
    if proc.returncode:
        raise RuntimeError("Node worker failed")


def measure(case, stage, ask, rounds):
    name, shape, method, params, oracle, baseline = case
    args = [
        np.ascontiguousarray(v).ravel() if isinstance(v, np.ndarray) else v
        for v in params
    ]
    expected = np.ravel(oracle()).astype(float)
    if not np.isfinite(expected).all():
        raise ValueError("Nonfinite reference")
    tol = [1e-10, 1e-9] if method != "linear_fit" else [2e-9, 1e-8]
    if name in ("add", "sort", "cumsum"):
        tol = [0.0, 0.0]

    def dump(i, v):
        if not isinstance(v, np.ndarray):
            return v
        path = stage / str(i)
        v.tofile(path)
        return str(path)

    prepared = method in ("matmul", "binary", "reduce_axis", "pipeline", "csr_matvec")
    node = ask(
        method=method,
        args=[dump(i, v) for i, v in enumerate(args)],
        expected=dump("expected", expected),
        tolerance=tol,
        baseline=baseline,
        prepared=prepared,
    )
    n = len(expected)
    runs = {
        "reference": oracle,
        "native": runner(current, method, args, n),
        "wasm": None,
    }
    if baseline:
        runs.update(old_native=runner(previous, method, args, n), old_wasm=None)
    if prepared:
        runs["prepared"] = None
    if method == "matmul":
        runs.update(c=direct(current, args, n), old_c=direct(previous, args, n))
    times = {key: [] for key in runs}
    errors = dict.fromkeys(runs, 0.0)

    def run(key, reps):
        fn = runs[key]
        if fn is None:
            result = ask(side=key, reps=reps)
            elapsed = result["us"]
            err = result["error"]
        else:
            start = perf_counter_ns()
            for _ in range(reps):
                result = fn()
            elapsed = (perf_counter_ns() - start) / 1000 / reps
            actual = np.ravel(result)
            if actual.shape != expected.shape or not np.isfinite(actual).all():
                raise AssertionError((key, actual.shape, expected.shape))
            diff = abs(actual - expected)
            if (diff > tol[0] + tol[1] * abs(expected)).any():
                raise AssertionError((name, shape, key, diff.max()))
            err = float(diff.max())
        errors[key] = max(errors[key], err)
        return elapsed

    reps = {}
    for side in runs:
        run(side, 1)
        pilot = run(side, 3)
        reps[side] = max(1, min(4096, round(1300 / max(pilot, 0.01))))
    sides = list(runs)
    for i in range(rounds + 2):
        j = i % len(sides)
        for side in sides[j:] + sides[:j]:
            us = run(side, reps[side])
            if i >= 2:
                times[side].append(us)
    return dict(
        name=name,
        shape=shape,
        method=method,
        reference=(
            "sklearn"
            if method in ("pipeline", "linear_fit")
            else "scipy"
            if method.startswith("csr")
            else "numpy"
        ),
        node=node["version"],
        tolerance=tol,
        baseline=baseline,
        reps=reps,
        output_elements=n,
        max_abs_error=errors,
        median_us={k: median(v) for k, v in times.items()},
        samples_us=times,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rounds", type=int, default=11)
    p.add_argument("--only", nargs="+")
    p.add_argument("--out", type=Path, default=Path("build/sweep.json"))
    args = p.parse_args()
    if args.rounds < 5:
        p.error("At least five measured batches required")
    if any(os.environ.get(k) != "1" for k in THREADS):
        p.error("Run benchmarks/sweep.sh to set single-thread limits")
    compiler = Path("build/version.txt").read_text().strip()
    if (BASE / "build/version.txt").read_text().strip() != compiler:
        raise RuntimeError("Compiler mismatch")
    meta = dict(
        compiler=compiler,
        previous=(BASE / "revision").read_text().strip(),
        platform=platform.platform(),
        cpu_count=os.cpu_count(),
        load_start=os.getloadavg(),
        python=platform.python_version(),
        numpy=np.__version__,
        numpy_commit=np.version.git_revision,
        scipy=scipy.__version__,
        scipy_commit=scipy.version.git_revision,
        sklearn=sklearn.__version__,
        rounds=args.rounds,
        threads={k: os.environ[k] for k in THREADS},
        libraries=[
            {k: v for k, v in pool.items() if k != "filepath"}
            for pool in threadpool_info()
        ],
        sha256={
            str(f): hashlib.sha256(f.read_bytes()).hexdigest()
            for root in [BASE / "build", Path("build")]
            for f in [root / LIB, root / "bmath.wasm"]
        },
    )
    data = dict(metadata=meta, results=[], failures=[], complete=False)

    def save():
        args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")

    save()
    with host() as (stage, ask):
        for case in cases():
            if args.only and case[0] not in args.only:
                continue
            try:
                row = measure(case, stage, ask, args.rounds)
            except Exception as error:
                data["failures"].append([case[0], case[1], str(error)])
                save()
                raise
            print(
                row["name"],
                row["shape"],
                {k: round(v, 2) for k, v in row["median_us"].items()},
                flush=True,
            )
            data["results"].append(row)
    if not data["results"]:
        raise ValueError("No workloads selected")
    meta["load_end"] = os.getloadavg()
    data["complete"] = True
    save()


if __name__ == "__main__":
    main()
