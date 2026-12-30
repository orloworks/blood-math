"""Time the six public Python order-statistic calls and replay their inputs in Wasm."""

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


SIZES = (
    1,
    8,
    64,
    256,
    1024,
    2047,
    2048,
    2049,
    4095,
    4096,
    4097,
    16384,
    65536,
    262144,
    1048576,
    1048579,
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def buffers(directory, n, seed, generate=False):
    path = directory / f"{seed}-{n}.bin"
    if generate:
        rng = np.random.default_rng([seed, n])
        with path.open("wb") as f:
            rng.normal(size=n).astype("<f8", copy=False).tofile(f)
            rng.uniform(0.1, 2.0, n).astype("<f8", copy=False).tofile(f)
    x, w = np.fromfile(path, dtype="<f8").reshape(2, n)
    return x, w


def cases(x, w):
    missing = x.copy()
    missing[3::7] = np.nan
    yield "median", x, None, None
    yield "quantile", x, 0.95, None
    yield "percentile", x, 10.0, None
    yield "quantile", x, [0.05, 0.5, 0.95], None
    yield "nanmedian", missing, None, None
    yield "nanquantile", missing, 0.95, None
    yield "nanpercentile", missing, 10.0, None
    yield "quantile", x, 0.75, w


def measure(name, x, q, weights, reverse):
    args = (x,) if q is None else (x, q)
    inputs = (x,) if weights is None else (x, weights)
    kwargs = {} if weights is None else dict(weights=weights, method="inverted_cdf")
    before = [digest(a) for a in inputs]
    blood, ref = getattr(bm, name), getattr(np, name)
    expected = np.asarray(ref(*args, **kwargs))
    if weights is None:
        funcs = {"blood": lambda: blood(*args), "numpy": lambda: ref(*args)}
    else:
        funcs = {
            "blood": lambda: blood(*args, **kwargs),
            "numpy": lambda: ref(*args, **kwargs),
        }
    if reverse:
        funcs = dict(reversed(tuple(funcs.items())))
    row = trial(funcs, expected, exact=True, rounds=11, inputs=inputs)
    if row["inputs"] != before or any(
        v["different"] for v in row["bit_comparison"].values()
    ):
        raise AssertionError((name, x.size, q, row["bit_comparison"]))
    return dict(
        name=name,
        size=x.size,
        q=q,
        weighted=weights is not None,
        numpy_sha256=digest(expected),
        native_sha256=digest(np.asarray(blood(*args, **kwargs))),
        **row,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument(
        "--corpus",
        required=True,
        type=Path,
        help="Shared directory of little-endian input pairs",
    )
    parser.add_argument(
        "--generate",
        action="store_true",
        help="Create both seeds once, then copy this directory to the other host",
    )
    parser.add_argument("--js", type=Path, help="Extracted npm package directory")
    parser.add_argument("--seed", type=int, default=8127)
    parser.add_argument("--reverse", action="store_true")
    opts = parser.parse_args()
    if opts.generate:
        opts.corpus.mkdir(parents=True, exist_ok=False)
        for seed in (8127, 2944):
            for size in SIZES:
                buffers(opts.corpus, size, seed, True)
        return
    if opts.output is None or opts.js is None:
        parser.error("output and --js are required to run timings")
    if not bm._fast:
        raise RuntimeError("Use the compiled wheel")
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
    for n in reversed(SIZES) if opts.reverse else SIZES:
        inputs = list(cases(*buffers(opts.corpus, n, opts.seed)))
        if opts.reverse:
            inputs.reverse()
        rows = [measure(*item, opts.reverse) for item in inputs]
        # Pass each distinct buffer once, including the exact NaN payloads.
        payload = bytearray()
        locations = {}
        requests = []
        for (name, x, q, weights), row in zip(inputs, rows, strict=True):
            for buf in (x, weights):
                if buf is not None and id(buf) not in locations:
                    locations[id(buf)] = len(payload) // 8
                    payload.extend(buf.tobytes())
            requests.append([name, locations[id(x)], q, locations.get(id(weights))])
        command = [
            "node",
            Path(__file__).with_suffix(".mjs"),
            opts.js.resolve(),
            str(n),
            json.dumps(requests),
        ]
        hashes = json.loads(subprocess.check_output(command, input=payload))
        for row, h in zip(rows, hashes, strict=True):
            if not row["numpy_sha256"] == row["native_sha256"] == h:
                raise AssertionError((n, row["name"], h))
            row["wasm_sha256"] = h
        data["results"].extend(rows)
        print(
            n,
            "exact",
            len(rows),
            "speed ratios",
            *(round(r["ratio"], 2) for r in rows),
            flush=True,
        )
    data["end_load"] = os.getloadavg()
    opts.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
