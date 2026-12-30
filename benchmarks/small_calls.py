"""Time ordinary direct calls on tiny arrays and verify every batch with NumPy."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
from random import Random
from time import perf_counter_ns

import numpy as np

import blood_math as bm
from general import operands
from public import previous

SIZES = (1, 4, 8, 16, 32, 64, 128)
ROUNDS = 15
REPS = 1200


def digest(data):
    return hashlib.sha256(data).hexdigest()


def measure(op, x, y, old, shuffle):
    out = np.empty_like(x)
    buffers = x.tobytes(), y.tobytes()
    pipeline = op == "exp_add"
    if pipeline:
        expected = np.exp(np.add(x, y))
    elif op == "add":
        expected = np.add(x, y)
    else:
        expected = getattr(np, op)(x)

    def batch(key, lib, mode):
        if mode:
            out.fill(np.nan)
        fn = getattr(lib, "exp" if pipeline else op)
        other = lib.add
        repetitions = range(REPS)
        # Keep one result live, including its eventual replacement in the
        # timed loop. Avoid an extra Python function or *args per call.
        start = perf_counter_ns()
        if pipeline:
            if mode:
                for _ in repetitions:
                    result = fn(other(x, y, out), out)
            else:
                for _ in repetitions:
                    result = fn(other(x, y))
        elif op == "add":
            if mode:
                for _ in repetitions:
                    result = fn(x, y, out)
            else:
                for _ in repetitions:
                    result = fn(x, y)
        elif mode == "positional":
            for _ in repetitions:
                result = fn(x, out)
        elif mode == "keyword":
            for _ in repetitions:
                result = fn(x, out=out)
        else:
            for _ in repetitions:
                result = fn(x)
        elapsed = perf_counter_ns() - start
        if mode and result is not out:
            raise AssertionError("Missing reused output")
        if result.shape != expected.shape or result.dtype != expected.dtype:
            raise AssertionError((lib, op, "wrong output layout"))
        if (
            result.tobytes() != expected.tobytes()
            or (x.tobytes(), y.tobytes()) != buffers
        ):
            raise AssertionError((lib, op, len(x), "output or input mismatch"))
        hashes[key] = digest(result)
        return elapsed

    methods = dict(before=(old, None), blood=(bm, None), numpy=(np, None))
    methods["blood_out"] = (bm, "positional")
    methods["numpy_out"] = (np, "positional")
    if op == "exp":
        methods["blood_kw"] = (bm, "keyword")
        methods["numpy_kw"] = (np, "keyword")
    samples = {key: [] for key in methods}
    hashes = {}
    keys = list(methods)
    for i in range(ROUNDS + 3):
        shuffle.shuffle(keys)
        for key in keys:
            ns = batch(key, *methods[key])
            if i >= 3:
                samples[key].append(ns)
    return dict(
        operation=op,
        size=len(x),
        inputs=[digest(x), digest(y)],
        reference=digest(expected),
        samples_ns=samples,
        outputs=hashes,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    old = previous(args.before)
    if bm.library_path().read_bytes() != old.library_path().read_bytes():
        raise ValueError("Use the same Blood kernel for both adapters")
    adapters = [digest(Path(lib._fast.__file__).read_bytes()) for lib in (old, bm)]
    if adapters[0] == adapters[1]:
        raise ValueError("Use distinct compiled adapters")
    data = dict(
        platform=platform.platform(),
        python=platform.python_version(),
        numpy=np.__version__,
        revision=np.version.git_revision,
        kernel=digest(bm.library_path().read_bytes()),
        adapters=adapters,
        start_load=os.getloadavg(),
        seed=args.seed,
        reps=REPS,
        warmups=3,
        rounds=ROUNDS,
        results=[],
    )
    shuffle = Random(args.seed)
    cases = [("exp", n) for n in range(1, 129)]
    cases.extend((name, n) for name in ("add", "exp_add") for n in SIZES)
    shuffle.shuffle(cases)
    for name, n in cases:
        x, y, _, _ = operands(n, args.seed, normal=True)
        data["results"].append(measure(name, x, y, old, shuffle))
    data["end_load"] = os.getloadavg()
    args.output.write_text(json.dumps(data, indent=2) + "\n")
    print(args.output.name, len(cases), "cases, every batch bitwise exact", flush=True)


if __name__ == "__main__":
    main()
