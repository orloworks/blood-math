"""Check the small sweep's three floating reductions using exact integer arithmetic."""

import argparse
import csv
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

import numpy as np

import blood_math as bm
from public import differences


def nearest_sqrt(value):
    if not value:
        return 0.0
    # The candidate may be one rounding step off after rounding the variance.
    # Compare the exact variance against the squares of the rounding boundaries.
    root = math.sqrt(float(value))
    lower = math.nextafter(root, -math.inf)
    upper = math.nextafter(root, math.inf)
    halfway_low = (Fraction(lower) + Fraction(root)) / 2
    halfway_high = (Fraction(root) + Fraction(upper)) / 2
    if value < halfway_low**2:
        return lower
    if value > halfway_high**2:
        return upper
    if value == halfway_low**2:
        return float(halfway_low)  # ties to even
    if value == halfway_high**2:
        return float(halfway_high)
    return root


def exact_reductions(x):
    # Each binary64 value is an integer divided by a power of two. Scale
    # to a common denominator before summing or squaring, without float ops.
    pairs = [float(v).as_integer_ratio() for v in x]
    scale = max(q for _, q in pairs)
    integers = [p * (scale // q) for p, q in pairs]
    n = len(integers)
    total = sum(integers)
    var = Fraction(n * sum(v * v for v in integers) - total**2, (n * scale) ** 2)
    return dict(
        sum=float(Fraction(total, scale)), var=float(var), std=nearest_sqrt(var)
    )


def replay(path):
    data = json.loads(path.read_text())
    if data["dataset"] != "normal" or data["numpy"] != np.__version__:
        raise ValueError("Use the small sweep and its NumPy version")
    if data["sha256"] != hashlib.sha256(bm.library_path().read_bytes()).hexdigest():
        raise ValueError("Different Blood build")
    for row in data["results"]:
        name = row["name"]
        if name not in ("sum", "var", "std"):
            continue
        (n,) = row["shape"]
        x = np.random.default_rng([data["seed"], n]).normal(size=(2, n))[0]
        x[5::8] = 0
        if row["inputs"] != [hashlib.sha256(x).hexdigest()]:
            raise ValueError("Cannot reproduce input")
        blood = getattr(bm, name)(x)
        numpy = getattr(np, name)(x)
        stable = getattr(bm, name)(x, method="stable")
        if differences(blood, numpy) != row["bit_comparison"]["blood"]:
            raise ValueError("Cannot reproduce rounding difference")
        correct = exact_reductions(x)[name]
        yield dict(
            seed=data["seed"],
            name=name,
            size=n,
            blood=float(blood),
            numpy=float(numpy),
            stable=float(stable),
            nearest=correct,
            blood_nearest=blood.tobytes() == np.float64(correct).tobytes(),
            numpy_nearest=numpy.tobytes() == np.float64(correct).tobytes(),
            stable_nearest=stable.tobytes() == np.float64(correct).tobytes(),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--csv", required=True, type=Path)
    options = parser.parse_args()
    results = [row for run in options.runs for row in replay(run)]
    with options.csv.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    for name in ("sum", "var", "std"):
        rows = [row for row in results if row["name"] == name]
        print(
            name,
            len(rows),
            "cases, rounded to nearest",
            {
                k: sum(r[k + "_nearest"] for r in rows)
                for k in ("blood", "numpy", "stable")
            },
        )
