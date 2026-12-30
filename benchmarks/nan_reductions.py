"""Compare the 11 public missing-value operations on identical float64 inputs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess

import numpy as np
import blood_math as bm
from public import trial

OPS = (
    "nansum",
    "nanmean",
    "nanvar",
    "nanstd",
    "nanmin",
    "nanmax",
    "nanargmin",
    "nanargmax",
    "nanprod",
    "nancumsum",
    "nancumprod",
)
SIZES = (8, 15, 16, 17, 64, 127, 128, 129, 1024, 4097, 16384, 65536, 262144, 1048579)
PROFILES = ("complete", "periodic", "random")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def inputs(seed, n, profile):
    # Uniform fractions and powers of two give reproducible float64 inputs
    # across libm versions. Keep long products away from underflow.
    rng = np.random.default_rng([seed, n])
    x = rng.random(n) * 2.0 - 1.0
    if profile == "periodic":
        x[3::7] = np.nan
    elif profile == "random":
        x[rng.random(n) < 0.5] = np.nan
        if np.isnan(x).all():
            x[0] = 0.25
    return x, 1.0 + x * (2.0**-12)


def measure(name, x, profile, reverse):
    before = digest(x)
    blood, ref = getattr(bm, name), getattr(np, name)
    expected = np.asarray(ref(x))
    funcs = {"blood": lambda: blood(x), "numpy": lambda: ref(x)}
    if reverse:
        funcs = dict(reversed(tuple(funcs.items())))
    row = trial(funcs, expected, exact=True, rounds=11, inputs=(x,))
    actual = np.asarray(blood(x))
    if (
        row["inputs"] != [before]
        or digest(x) != before
        or digest(actual) != digest(expected)
    ):
        raise AssertionError((name, x.size, profile))
    return dict(
        name=name,
        size=x.size,
        profile=profile,
        missing=int(np.isnan(x).sum()),
        numpy_sha256=digest(expected),
        native_sha256=digest(actual),
        **row,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--js", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=8127)
    parser.add_argument("--reverse", action="store_true")
    opts = parser.parse_args()
    if not bm._fast or np.dtype(np.intp).itemsize != 8:
        raise RuntimeError("Use a 64-bit interpreter with the compiled wheel")
    data = dict(
        seed=opts.seed,
        reverse=opts.reverse,
        python=platform.python_version(),
        numpy=np.__version__,
        revision=np.version.git_revision,
        machine=platform.machine(),
        platform=platform.system(),
        load=os.getloadavg(),
        library=digest(bm.library_path().read_bytes()),
        adapter=digest(Path(bm._fast.__file__).read_bytes()),
        wasm=digest((opts.js / "bmath.wasm").read_bytes()),
        threads={
            k: os.environ.get(k)
            for k in (
                "VECLIB_MAXIMUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OMP_NUM_THREADS",
            )
        },
        results=[],
    )
    groups = [(n, p) for n in SIZES for p in PROFILES]
    for n, profile in reversed(groups) if opts.reverse else groups:
        x, factors = inputs(opts.seed, n, profile)
        ops = OPS[::-1] if opts.reverse else OPS
        rows = [
            measure(name, factors if "prod" in name else x, profile, opts.reverse)
            for name in ops
        ]
        command = [
            "node",
            Path(__file__).with_suffix(".mjs"),
            opts.js.resolve(),
            json.dumps(ops),
        ]
        hashes = json.loads(
            subprocess.check_output(command, input=x.tobytes() + factors.tobytes())
        )
        for row, h in zip(rows, hashes, strict=True):
            if row["numpy_sha256"] != h:
                raise AssertionError((row["name"], n, profile, "Wasm"))
            row["wasm_sha256"] = h
        data["results"].extend(rows)
        print(
            n,
            profile,
            "exact",
            len(rows),
            "wins",
            sum(row["exact_win"] for row in rows),
            flush=True,
        )
    data["end_load"] = os.getloadavg()
    opts.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
