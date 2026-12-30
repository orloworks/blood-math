"""Stress weighted ranks around CDF boundaries, including tied observations."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import blood_math as bm

SIZES = (63, 64, 65, 1023, 1024, 1025, 2048, 4097, 16384, 65539)
SHAPES = ("random", "sorted", "tied", "reverse", "constant", "misleading")
WEIGHTS = ("ones", "uniform", "wide exponents", "discrete", "subnormal")


def generate(directory):
    directory.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(19217)
    for n in SIZES:
        for kind in SHAPES:
            x = rng.normal(size=n)
            if kind == "tied":
                x = rng.integers(-8, 9, n).astype(float)
            elif kind == "constant":
                x.fill(1.5)
            elif kind == "sorted":
                x.sort()
            elif kind == "reverse":
                x = np.sort(x)[::-1]
            elif kind == "misleading":
                x[np.arange(257) * (n - 1) // 256] = -1e17
            batch = np.stack(
                (
                    x,
                    np.ones(n),
                    rng.uniform(0, 2, n),
                    np.exp2(rng.uniform(-900, 900, n)),
                    rng.integers(0, 3, n).astype(float),
                    rng.uniform(1e-321, 1e-320, n),
                )
            )
            np.save(directory / f"{n}-{kind}.npy", batch)


def exact(x, w, order, p):
    # Express every binary64 weight as integer multiples of a shared unit.
    pairs = [float(y).as_integer_ratio() for y in w[order]]
    factor = max(d for _, d in pairs)
    units = [k * (factor // d) for k, d in pairs]
    num, den = float(p).as_integer_ratio()
    target = num * sum(units)
    prefix = 0
    for i, v in zip(order, units, strict=True):
        prefix += v
        if prefix and prefix * den >= target:
            return x[i]
    raise AssertionError("No exact rank")


def reference(x, w, order, q):
    cdf = np.cumsum(w[order])
    cdf /= cdf[-1]
    cdf[cdf == 0] = -1
    return x[order[np.searchsorted(cdf, q, side="left")]]


def replay(corpus, js, writer):
    counts = Counter()
    inputs = hashlib.sha256()
    outputs = hashlib.sha256()
    for n in SIZES:
        for kind in SHAPES:
            batch = np.load(corpus / f"{n}-{kind}.npy", allow_pickle=False)
            payload = batch.tobytes()
            inputs.update(payload)
            x = batch[0]
            ordered = np.argsort(x, kind="stable")
            requests = []
            hashes = []
            for i, weight_kind in enumerate(WEIGHTS, 1):
                w = batch[i]
                sums = np.cumsum(w[ordered])
                cut = sums[n // 2] / sums[-1]
                q = np.unique(
                    [
                        0.0,
                        0.001,
                        0.1,
                        0.4,
                        0.5,
                        0.75,
                        0.99,
                        1.0,
                        cut,
                        np.nextafter(cut, 0.0),
                        np.nextafter(cut, 1.0),
                    ]
                )
                kw = dict(weights=w, method="inverted_cdf")
                expected = np.quantile(x, q, **kw)
                full = bm.quantile(x, q, **kw)
                assert full.tobytes() == reference(x, w, ordered, q).tobytes(), (
                    n,
                    kind,
                    "stable",
                )
                assert (
                    expected.tobytes() == reference(x, w, np.argsort(x), q).tobytes()
                ), (n, kind, "default")
                counts["vectors"] += 1
                counts["vector_matches"] += int(full.tobytes() == expected.tobytes())
                requests.append(["quantile", 0, q.tolist(), i * n])
                hashes.append(hashlib.sha256(full).hexdigest())
                outputs.update(full)
                for p, ref, val in zip(q, expected, full, strict=True):
                    assert np.quantile(x, float(p), **kw).tobytes() == ref.tobytes()
                    actual = bm.quantile(x, float(p), **kw)
                    assert actual.tobytes() == val.tobytes(), (n, kind, p, actual, val)
                    requests.append(["quantile", 0, float(p), i * n])
                    hashes.append(hashlib.sha256(actual.tobytes()).hexdigest())
                    counts["calls"] += 1
                    if actual.tobytes() == ref.tobytes():
                        counts["scalar_matches"] += 1
                        continue
                    assert np.any(np.diff(x[ordered]) == 0)
                    truth = exact(x, w, ordered, p)
                    winner = (
                        "blood"
                        if actual == truth
                        else "numpy"
                        if ref == truth
                        else "neither"
                    )
                    counts[winner] += 1
                    writer.writerow(
                        [n, kind, weight_kind, p, p.hex(), actual, ref, truth, winner]
                    )
            assert batch.tobytes() == payload
            command = [
                "node",
                Path(__file__).with_name("order_stats.mjs"),
                js.resolve(),
                str(n),
                json.dumps(requests),
            ]
            assert (
                json.loads(subprocess.check_output(command, input=payload)) == hashes
            ), (n, kind, "Wasm")
    print(
        json.dumps(
            dict(
                **counts,
                inputs_sha256=inputs.hexdigest(),
                blood_sha256=outputs.hexdigest(),
            )
        ),
        file=sys.stderr,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--js", type=Path)
    args = parser.parse_args()
    if args.generate:
        generate(args.corpus)
    elif args.js:
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(
            [
                "size",
                "data",
                "weights",
                "q",
                "q_hex",
                "blood",
                "numpy",
                "exact",
                "correct",
            ]
        )
        replay(args.corpus, args.js, writer)
    else:
        parser.error("Supply --js or --generate")
