"""Inventory public NumPy callables and smoke-test each matching Python name."""

import argparse
import csv
from pathlib import Path

import numpy as np
import blood_math as bm


def example(name, ref):
    x = np.array([0.25, 0.75, 0.5])
    a = np.array([[4.0, 1.0], [1.0, 2.0]])
    if name == "linalg.solve":
        return a, np.array([2.0, -1.0])
    if name.startswith("linalg."):
        return (a,)
    if name in {"moveaxis", "swapaxes"}:
        return a, 1, 0
    if name in {"quantile", "nanquantile"}:
        return x, 0.75
    if name in {"percentile", "nanpercentile"}:
        return x, 75.0
    if name in {"acosh", "arccosh"}:
        return (1 + x,)
    if name == "clip":
        return x, 0.375, 0.625
    if name in {"dot", "polyval"} or getattr(ref, "nin", 1) == 2:
        return x, x[::-1]
    return (x,)


def compare(name, actual, expected):
    def close(result, reference):
        np.testing.assert_allclose(
            result, reference, rtol=3e-11, atol=2e-11, strict=True, err_msg=name
        )

    # Signs of eigenvectors and singular vectors are arbitrary.
    if name == "linalg.svd":
        u, s, vh = actual
        q, t, v = expected
        close(s, t)
        close((u * s) @ vh, (q * t) @ v)
        return "spectrum + reconstruction"
    if name == "linalg.eigh":
        s, u = actual
        t, q = expected
        close(s, t)
        close((u * s) @ u.T, (q * t) @ q.T)
        return "spectrum + reconstruction"
    if name == "linalg.qr":
        q, r = actual
        close(q @ r, expected[0] @ expected[1])
        close(q.T @ q, np.eye(q.shape[1]))
        return "orthogonality + reconstruction"
    close(np.asarray(actual), np.asarray(expected))
    return (
        "exact"
        if np.asarray(actual).tobytes() == np.asarray(expected).tobytes()
        else "tolerance"
    )


def inventory():
    for prefix, source, target in [("", np, bm), ("linalg.", np.linalg, bm.linalg)]:
        public = set(getattr(target, "__all__", vars(target)))
        for key in sorted(set(source.__all__)):
            ref = getattr(source, key)
            if isinstance(ref, type) or not callable(ref):
                continue
            name = prefix + key
            func = getattr(target, key, None)
            if key not in public or not callable(func):
                yield name, "missing", "", ""
                continue
            args = example(name, ref)
            result = compare(name, func(*args), ref(*args))
            yield name, "one example passed", bm._ALIASES.get(name, ""), result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = list(inventory())
    with args.output.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ("numpy_version", "name", "python_status", "alias_target", "comparison")
        )
        writer.writerows((np.__version__, *row) for row in rows)
    for sub in [False, True]:
        selected = [
            status for name, status, _, _ in rows if name.startswith("linalg.") == sub
        ]
        print(
            "numpy.linalg" if sub else "numpy",
            np.__version__,
            len(selected) - selected.count("missing"),
            "of",
            len(selected),
            "names passed one example",
        )


if __name__ == "__main__":
    main()
