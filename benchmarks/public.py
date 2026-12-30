"""Public API comparison. Run in a fresh process for each NumPy wheel."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
from statistics import median
import sys
from time import perf_counter_ns
import numpy as np
import blood_math as bm


def previous(root):
    # Two independently generated contracts, each bound to its own library.
    if os.environ.get("BLOOD_MATH_LIBRARY"):
        raise ValueError("Unset BLOOD_MATH_LIBRARY for a two-build comparison")
    path = root.resolve() / "blood_math" / "__init__.py"
    spec = importlib.util.spec_from_file_location("before_math", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    if module.library_path().samefile(bm.library_path()):
        raise ValueError("Expected a separate baseline build")
    return module


def differences(actual, reference):
    """Count different bit patterns, including signed zeros, in checked arrays."""
    a, b = np.asarray(actual), np.asarray(reference)
    if a.shape != b.shape or a.dtype != b.dtype or a.itemsize != 8:
        raise AssertionError((a.shape, b.shape, a.dtype, b.dtype))
    mask = a.view(np.uint64) != b.view(np.uint64)
    count = int(np.count_nonzero(mask))
    if not count:
        return {"different": 0}
    i = int(mask.argmax())
    x, y = a.flat[i], b.flat[i]
    return {
        "different": count,
        "first_index": i,
        "actual": x.item(),
        "reference": y.item(),
        "actual_bits": f"{x.view(np.uint64):016x}",
        "reference_bits": f"{y.view(np.uint64):016x}",
    }


def trial(functions, expected, exact=False, rounds=15, *, inputs=()):
    samples = {k: [] for k in functions}
    errors = dict.fromkeys(samples, 0.0)

    comparisons = {}
    varying_zero_signs = set()
    expected = np.asarray(expected).copy()
    if not np.isfinite(expected).all():
        raise ValueError("Nonfinite reference")
    adapter_check = {}
    previous = None
    if "before" in functions:
        previous = np.asarray(functions["before"]()).copy()

    def run(k, reps):
        fn = functions[k]
        t = perf_counter_ns()
        for _ in range(reps):
            result = fn()
        usec = (perf_counter_ns() - t) * 1e-3 / reps
        a, b = np.asarray(result), np.asarray(expected)
        if a.shape != b.shape or a.dtype != b.dtype or not np.isfinite(a).all():
            raise RuntimeError((k, a.shape, b.shape, a.dtype, b.dtype))
        if k == "blood" and previous is not None:
            delta = differences(a, previous)
            if delta != adapter_check.setdefault("blood", delta):
                raise AssertionError("Unstable adapter comparison")
        comparison = differences(a, b)
        prior = comparisons.setdefault(k, comparison)
        if comparison != prior:
            # NumPy's unstable sort may permute tied +0 and -0 differently
            # between calls. Retain the worst sample and disqualify the case.
            if k != "numpy" or errors[k] or not np.array_equal(a, b):
                raise AssertionError(f"{k} changed its result across batches")
            varying_zero_signs.add(k)
            if comparison["different"] > prior["different"]:
                comparisons[k] = comparison
        diff = np.abs(a - b)
        if (diff > (0 if exact else 1e-10 + 1e-9 * np.abs(b))).any():
            raise AssertionError((k, diff.max()))
        errors[k] = max(errors[k], float(diff.max()))
        return usec

    reps = {}
    for k in functions:
        run(k, 1)
        reps[k] = max(1, min(10000, round(1200 / max(0.01, run(k, 3)))))
    sides = list(functions)
    for i in range(rounds + 3):
        pos = i % len(sides)
        for k in sides[pos:] + sides[:pos]:
            us = run(k, reps[k])
            if i >= 3:
                samples[k].append(us)
    med = {k: median(v) for k, v in samples.items()}
    best = min((k for k in functions if k.startswith("numpy")), key=med.get)
    # Some faster formulas round differently from the named NumPy API.
    # A win requires identical bits against both, even for signed zeros.
    matches = all(comparisons[k]["different"] == 0 for k in ("blood", "numpy", best))
    return dict(
        bit_comparison=comparisons,
        varying_zero_signs=sorted(varying_zero_signs),
        inputs=[hashlib.sha256(x).hexdigest() for x in inputs],
        exact_win=matches and med["blood"] < med[best],
        before_comparison=adapter_check.get("blood"),
        median_us=med,
        samples_us=samples,
        max_abs_error=errors,
        reps=reps,
        fastest_reference=best,
        ratio=med[best] / med["blood"],
        exact=exact,
    )


def verify_adapter(data, row):
    if data["sha256"] == data["before_sha256"]:
        if row["before_comparison"] != {"different": 0}:
            raise AssertionError("Adapter changed Blood output bits")


VECTOR_SIZES = [8, 32, 128, 252, 1024, 2520, 4096, 16384, 65536, 262144, 1048576]
MATRIX_SIZES = [2, 4, 8, 16, 32, 64, 128, 256, 512]
RIDGE_SHAPES = [
    (252, 8),
    (2520, 8),
    (2520, 32),
    (2520, 64),
    (10000, 8),
    (10000, 32),
    (100000, 8),
]


def fixtures():
    # Generate once for cross-platform replay. Identical seeds alone can
    # produce a few differing low bits in normally distributed tails.
    rng = np.random.default_rng(81958)
    for n in VECTOR_SIZES:
        yield f"vector_{n}", rng.normal(size=(2, n))
    for n in MATRIX_SIZES:
        yield f"matrix_{n}", rng.normal(size=(2, n, n))
    for n, p in RIDGE_SHAPES:
        yield f"x_{n}_{p}", rng.normal(size=(n, p))
        yield f"y_{n}_{p}", rng.normal(size=n)
        yield f"q_{n}_{p}", rng.normal(size=(32, p))


def public(old=None, inputs=None):
    if inputs is None:
        inputs = dict(fixtures())
    for n in VECTOR_SIZES:
        x, y = inputs[f"vector_{n}"]
        out = np.empty_like(x)
        for name in ("add", "exp", "sum", "var", "cumsum", "sort"):
            ref = getattr(np, name)
            fn = getattr(bm, name)
            args = (x, y) if name == "add" else (x,)
            funcs = {"numpy": lambda: ref(*args), "blood": lambda: fn(*args)}
            if old is not None:
                previous = getattr(old, name)
                funcs["before"] = lambda: previous(*args)
            if name in ("add", "exp", "cumsum"):
                funcs["numpy_out"] = lambda: ref(*args, out=out)
            if name == "cumsum":
                funcs["numpy_method"] = x.cumsum
                funcs["numpy_accumulate_new"] = lambda: np.add.accumulate(x)
                funcs["numpy_accumulate"] = lambda: np.add.accumulate(x, out=out)
            if name == "sort":
                funcs["numpy_stable"] = lambda: np.sort(x, kind="stable")
            if name == "sum":
                funcs["numpy_method"] = x.sum
                funcs["numpy_reduce"] = lambda: np.add.reduce(x)
            if name == "var":
                funcs["numpy_method"] = lambda: x.var()
            yield (
                name,
                [n],
                trial(
                    funcs, ref(*args), name in ("add", "sort", "cumsum"), inputs=args
                ),
            )
        if n in (4096, 65536, 1048576):
            ascending = np.sort(x)
            for label, a in [
                ("sorted", ascending),
                ("reversed", ascending[::-1].copy()),
                ("ties", np.rint(x)),
            ]:
                yield (
                    "sort_" + label,
                    [n],
                    trial(
                        {
                            "numpy": lambda: np.sort(a),
                            "numpy_stable": lambda: np.sort(a, kind="stable"),
                            "blood": lambda: bm.sort(a),
                            **({"before": lambda: old.sort(a)} if old else {}),
                        },
                        np.sort(a),
                        True,
                        inputs=(a,),
                    ),
                )
            small = x * 0.01
            yield (
                "exp_returns",
                [n],
                trial(
                    {
                        "numpy": lambda: np.exp(small),
                        "numpy_out": lambda: np.exp(small, out=out),
                        "blood": lambda: bm.exp(small),
                        **({"before": lambda: old.exp(small)} if old else {}),
                    },
                    np.exp(small),
                    inputs=(small,),
                ),
            )
    for n in MATRIX_SIZES:
        a, b = inputs[f"matrix_{n}"]
        out = np.empty_like(a)
        yield (
            "matmul",
            [n, n],
            trial(
                {
                    "numpy": lambda: a @ b,
                    "numpy_out": lambda: np.matmul(a, b, out=out),
                    "blood": lambda: bm.matmul(a, b),
                    **({"before": lambda: old.matmul(a, b)} if old else {}),
                },
                a @ b,
                inputs=(a, b),
            ),
        )
    for n, p in RIDGE_SHAPES:
        x = inputs[f"x_{n}_{p}"]
        y = inputs[f"y_{n}_{p}"]
        q = inputs[f"q_{n}_{p}"]

        # Same scaler and unpenalized intercept, including re-centering after scaling.
        # These synthetic matrices have no constant or near-constant features.
        def numpy_pipeline():
            mean = x.mean(axis=0)
            z = x - mean
            scale = np.sqrt(np.einsum("ij,ij->j", z, z) / n)
            z /= scale
            shift = z.mean(axis=0)
            z -= shift
            gram = z.T @ z
            gram.flat[:: p + 1] += 1.0
            intercept = y.mean()
            weights = np.linalg.solve(gram, z.T @ (y - intercept))
            return ((q - mean) / scale - shift) @ weights + intercept

        yield (
            "scaled_ridge_predict",
            [n, p],
            trial(
                {
                    "numpy": numpy_pipeline,
                    "blood": lambda: bm.fit_ridge(x, y).predict(q),
                    **(
                        {"before": lambda: old.fit_ridge(x, y).predict(q)}
                        if old
                        else {}
                    ),
                },
                numpy_pipeline(),
                inputs=(x, y, q),
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--before", type=Path)
    parser.add_argument("--fixtures", type=Path, help="Replay shared NumPy .npz inputs")
    options = parser.parse_args()
    inputs = None
    if options.fixtures:
        with np.load(options.fixtures, allow_pickle=False) as archive:
            inputs = dict(archive)
    old = previous(options.before) if options.before else None
    data = dict(
        before_sha256=hashlib.sha256(old.library_path().read_bytes()).hexdigest()
        if old
        else None,
        accelerated=bm._core._fast is not None,
        adapter_sha256=hashlib.sha256(
            Path(bm._core._fast.__file__).read_bytes()
        ).hexdigest()
        if bm._core._fast
        else None,
        seed=81958,
        numpy=np.__version__,
        revision=np.version.git_revision,
        platform=platform.platform(),
        python=platform.python_version(),
        load=os.getloadavg(),
        blas=np.show_config(mode="dicts")["Build Dependencies"]["blas"]["name"],
        sha256=hashlib.sha256(bm.library_path().read_bytes()).hexdigest(),
        results=[],
    )
    for name, shape, row in public(old, inputs):
        verify_adapter(data, row)
        print(name, shape, round(row["ratio"], 3), flush=True)
        data["results"].append(dict(name=name, shape=shape, **row))
    data["end_load"] = os.getloadavg()
    options.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
