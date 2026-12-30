"""Retest the named calls that missed the previous four-run speed gate."""

import argparse
import csv
import json
from pathlib import Path
from random import Random

import numpy as np

import blood_math as bm
from general import arguments, digest, operands
from public import previous, trial


def compare(old, suite, name, n, seed):
    args = arguments(name, *operands(n, seed, normal=suite == "small"))
    current = getattr(bm, name)
    reference = getattr(np, name)
    before = getattr(old, name)
    expected = reference(*args)
    calls = {
        "numpy": lambda: reference(*args),
        "blood": lambda: current(*args),
        "before": lambda: before(*args),
    }
    if seed % 2 == 0:
        calls = dict(reversed(list(calls.items())))
    row = trial(calls, expected, exact=True, rounds=15, inputs=args)
    if any(v["different"] for v in row["bit_comparison"].values()):
        raise ValueError(f"Bitwise difference for {name} at {n}")
    return dict(
        suite=suite, name=name, size=n, reference=digest(np.asarray(expected)), **row
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path, help="The previous verified cases.csv")
    parser.add_argument("output", type=Path)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    old = previous(args.before)
    with args.prior.open() as f:
        cases = [
            (r["suite"], r["operation"], int(r["size"]))
            for r in csv.DictReader(f)
            if r["beats_named_numpy"] == "False"
        ]
    if (
        not cases
        or len(set(cases)) != len(cases)
        or any(s not in ("small", "general") for s, _, _ in cases)
    ):
        raise ValueError(
            "Expected unique named misses from the small and general suites"
        )
    Random(args.seed).shuffle(cases)
    data = dict(
        seed=args.seed,
        numpy=np.__version__,
        revision=np.version.git_revision,
        sha256=digest(bm.library_path().read_bytes()),
        adapter=digest(Path(bm._fast.__file__).read_bytes()),
        before=digest(old.library_path().read_bytes()),
        prior=digest(args.prior.read_bytes()),
        results=[compare(old, *case, args.seed) for case in cases],
    )
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(args.output.name, len(cases), "exact comparisons", flush=True)


if __name__ == "__main__":
    main()
