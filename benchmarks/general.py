"""Dense array workloads. Time full Python calls, including the generated bridge."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform

import numpy as np

import blood_math as bm
from public import previous, trial, verify_adapter


def digest(x):
    return hashlib.sha256(x).hexdigest()


def dataset(n, seed):
    # Exact binary fractions with explicit zeros, identical on both CPUs.
    rng = np.random.default_rng([seed, n])
    x, y = rng.integers(-65536, 65537, size=(2, n), dtype=np.int64) / 65536.0
    x[5::8] = 0
    return x, y


def operands(n, seed, *, normal=False):
    if normal:
        x, y = np.random.default_rng([seed, n]).normal(size=(2, n))
        x[5::8] = 0.0
    else:
        x, y = dataset(n, seed)
    product = 1.0 + x / 65536.0
    coeffs = np.array([0.13, -0.71, 0.91, 0.23, -0.53, 0.27, 0.59, -0.41])

    return x, y, product, coeffs


def arguments(name, x, y, product, coeffs):
    return {"add": (x, y), "cumprod": (product,), "polyval": (coeffs, x)}.get(
        name, (x,)
    )


def cases(n, seed, old, *, normal=False):
    x, y, product, coeffs = operands(n, seed, normal=normal)
    out = np.empty_like(x)
    mask = np.empty(n, dtype=bool)

    def horner():
        np.multiply(x, coeffs[0], out=out)
        np.add(out, coeffs[1], out=out)
        for c in coeffs[2:]:
            np.multiply(out, x, out=out)
            np.add(out, c, out=out)
        return out

    def centered():
        np.subtract(x, x.mean(), out=out)
        return (out @ out) / n

    # A strong additional control on these well-conditioned, near-zero
    # mean inputs only. The uncentered identity is unsafe at large offsets.
    def raw_moment():
        m = x.mean()
        return (x @ x) / n - m * m

    for name in (
        "add",
        "sum",
        "exp",
        "var",
        "std",
        "ptp",
        "count_nonzero",
        "cumsum",
        "cumprod",
        "polyval",
    ):
        args = arguments(name, x, y, product, coeffs)
        numpy = getattr(np, name)
        blood = getattr(bm, name)
        funcs = {"numpy": lambda: numpy(*args), "blood": lambda: blood(*args)}
        if old is not None and hasattr(old, name):
            before = getattr(old, name)
            funcs["before"] = lambda: before(*args)
        if name in ("add", "exp", "cumsum", "cumprod"):
            funcs["numpy_out"] = lambda: numpy(*args, out=out)
        if name in ("cumsum", "cumprod"):
            op = np.add if name == "cumsum" else np.multiply
            funcs["numpy_method"] = getattr(args[0], name)
            funcs["numpy_accumulate_new"] = lambda: op.accumulate(*args)
            funcs["numpy_accumulate"] = lambda: op.accumulate(*args, out=out)
        if name == "sum":
            funcs["numpy_method"] = x.sum
            funcs["numpy_reduce"] = lambda: np.add.reduce(x)
        if name in ("var", "std"):
            method = getattr(x, name)
            funcs["numpy_method"] = method
            funcs["numpy_centered"] = (
                centered if name == "var" else lambda: np.sqrt(centered())
            )
            funcs["numpy_raw_moment"] = (
                raw_moment if name == "var" else lambda: np.sqrt(raw_moment())
            )
        if name == "ptp":
            funcs["numpy_range"] = lambda: np.maximum.reduce(x) - np.minimum.reduce(x)
        if name == "count_nonzero":
            funcs["numpy_mask"] = lambda: np.count_nonzero(np.not_equal(x, 0, out=mask))
        if name == "polyval":
            funcs["numpy_horner"] = horner
        exact = name in ("add", "cumsum", "cumprod", "ptp", "count_nonzero")
        yield name, args, trial(funcs, numpy(*args), exact, rounds=11, inputs=args)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--before",
        type=Path,
        help="Built pre-change checkout, including its Python adapter",
    )
    parser.add_argument("--seed", type=int, default=8127)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument(
        "--small",
        action="store_true",
        help="Use normally distributed inputs and a dense sweep through 4,096 elements",
    )
    options = parser.parse_args()
    old = previous(options.before) if options.before else None
    sizes = [8, 128, 1024, 4096, 16384, 65536, 262144, 1048576, 1048579]
    if options.small:
        sizes = [1, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096]
    if options.reverse:
        sizes.reverse()
    data = dict(
        seed=options.seed,
        dataset="normal" if options.small else "binary fractions",
        accelerated=bm._core._fast is not None,
        adapter_sha256=digest(Path(bm._core._fast.__file__).read_bytes())
        if bm._core._fast
        else None,
        python=platform.python_version(),
        platform=platform.platform(),
        numpy=np.__version__,
        revision=np.version.git_revision,
        blas=np.show_config(mode="dicts")["Build Dependencies"]["blas"]["name"],
        affinity=sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        thread_settings={
            k: os.environ.get(k)
            for k in (
                "OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
            )
        },
        sha256=digest(bm.library_path().read_bytes()),
        before_sha256=digest(old.library_path().read_bytes()) if old else None,
        load=os.getloadavg(),
        results=[],
    )
    for n in sizes:
        for name, args, row in cases(n, options.seed, old, normal=options.small):
            verify_adapter(data, row)
            print(name, n, row["fastest_reference"], round(row["ratio"], 3), flush=True)
            data["results"].append(dict(name=name, shape=[n], **row))
    data["end_load"] = os.getloadavg()
    options.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
