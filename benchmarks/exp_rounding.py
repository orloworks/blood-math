"""Compare both exp profiles to correctly rounded binary64 via optional gmpy2."""

import argparse
import json
from pathlib import Path

import gmpy2 as g
import numpy as np

import blood_math as bm
from exp_parity import LIMIT, digest, stress


def reference(x):
    with g.ieee(64) as ctx:
        assert ctx.round == g.RoundToNearest and ctx.subnormalize
        return np.fromiter((float(g.exp(float(v))) for v in x), float, len(x))


def check_bounds(x, expected):
    # Independent outward rounding at 192 bits. Convert back to doubles
    # under round-to-nearest, outside the directed-rounding context.
    for mode in (g.RoundDown, g.RoundUp):
        with g.context(precision=192, round=mode):
            bound = [g.exp(float(v)) for v in x]
        if np.array([float(v) for v in bound]).tobytes() != expected.tobytes():
            raise AssertionError("Unresolved rounding boundary")


def distributions():
    yield "grid", np.arange(-65536, 65537, dtype=float) / 65536.0
    yield from stress()


def compare(name, x):
    x = x[np.isfinite(x) & (x <= LIMIT)]
    ref = reference(x)
    row = dict(name=name, size=len(x), input_sha256=digest(x), mpfr_sha256=digest(ref))
    results = {}
    for key in ("apple-arm64", "glibc-x86_64"):
        y = results[key] = bm.exp(x, profile=key)
        # All values are nonnegative. Consecutive integer encodings are
        # consecutive representable doubles, also in the subnormal range.
        error = np.abs(y.view(np.int64) - ref.view(np.int64))
        row[key] = dict(
            sha256=digest(y),
            misses=int(np.count_nonzero(error)),
            max_ulp=int(error.max()),
        )
    a, b = results.values()
    disagree = a != b
    wrong = (a != ref) | (b != ref)
    check_bounds(x[wrong], ref[wrong])
    row["disagree"] = int(disagree.sum())
    row["both_wrong"] = int(np.count_nonzero((a != ref) & (b != ref)))
    row["examples"] = {}
    for key, y in results.items():
        indices = np.flatnonzero(disagree & (y == ref))
        if indices.size:
            i = indices[0]
            row["examples"][key] = dict(
                x=float(x[i]),
                apple=float(a[i]),
                glibc=float(b[i]),
                nearest=float(ref[i]),
            )
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = []
    with np.errstate(all="ignore"):
        for name, x in distributions():
            row = compare(name, x)
            print(
                name,
                row["size"],
                row["disagree"],
                row["apple-arm64"]["misses"],
                row["glibc-x86_64"]["misses"],
                row["both_wrong"],
                flush=True,
            )
            rows.append(row)
    args.output.write_text(
        json.dumps(
            dict(gmpy2=g.version(), mpfr=g.mpfr_version(), results=rows), indent=2
        )
        + "\n"
    )
