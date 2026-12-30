"""Recompute both-host speedups, checking archived packages and exact outputs."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import tarfile
import zipfile

HOSTS = {"mac": ("Darwin", "arm64"), "linux": ("Linux", "x86_64")}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(buf):
    return hashlib.sha256(buf).hexdigest()


def package_hashes(directory):
    (wheel,) = directory.glob("*.whl")
    (npm,) = directory.glob("*.tgz")
    with zipfile.ZipFile(wheel) as z:
        (lib,) = [
            n
            for n in z.namelist()
            if n in ("blood_math/bmath.so", "blood_math/bmath.dylib")
        ]
        (adapter,) = [
            n
            for n in z.namelist()
            if n.startswith("blood_math/_bridge/_accelerated.") and n.endswith(".so")
        ]
        hashes = dict(library=digest(z.read(lib)), adapter=digest(z.read(adapter)))
    with tarfile.open(npm) as archive:
        hashes["wasm"] = digest(archive.extractfile("package/bmath.wasm").read())
    return hashes


def verify_timings(row, input_count):
    require(row["exact"] and not row["varying_zero_signs"], "Inexact comparison")
    require(len(row["inputs"]) == input_count, "Missing input")
    h = row["numpy_sha256"]
    require(h == row["wasm_sha256"] == row["native_sha256"], "Output digest mismatch")
    for s in [h, *row["inputs"]]:
        require(len(s) == 64 and len(bytes.fromhex(s)) == 32, "Invalid digest")
    for side in ("blood", "numpy"):
        require(
            row["max_abs_error"][side] == row["bit_comparison"][side]["different"] == 0,
            "Numerical mismatch",
        )
        values = row["samples_us"][side]
        require(
            len(values) == 11
            and all(math.isfinite(x) and x > 0 for x in values)
            and row["reps"][side] > 0,
            "Invalid timing series",
        )
        require(median(values) == row["median_us"][side], "Invalid median")
    ratio = row["median_us"]["numpy"] / row["median_us"]["blood"]
    require(
        row["ratio"] == ratio and row["exact_win"] == (ratio > 1),
        "Incorrect win or speed ratio",
    )
    return ratio


def verify_grid(root, suite, grid, expected, validate, *, repeat, records_only):
    refs = {}
    versions = set()
    builds = (
        {}
        if records_only
        else {h: package_hashes(root / h / "packages") for h in HOSTS}
    )
    sweeps = [("", root)]
    if repeat:
        sweeps.append(("repeat_", root / "repeat"))
    for prefix, directory in sweeps:
        for host, machine in HOSTS.items():
            for i, seed in enumerate((8127, 2944), 1):
                data = json.loads((directory / host / f"{suite}-{i}.json").read_text())
                require(
                    (data["platform"], data["machine"]) == machine,
                    "Unexpected platform",
                )
                require(
                    data["seed"] == seed and data["reverse"] == (i == 2),
                    "Wrong seed or order",
                )
                current = {k: data[k] for k in ("library", "adapter", "wasm")}
                require(
                    all(len(bytes.fromhex(v)) == 32 for v in current.values()),
                    "Invalid package hashes",
                )
                require(current == builds.setdefault(host, current), "Wrong package")
                versions.add((data["numpy"], data["revision"]))
                require(
                    set(data["threads"])
                    == {
                        "VECLIB_MAXIMUM_THREADS",
                        "OPENBLAS_NUM_THREADS",
                        "MKL_NUM_THREADS",
                        "OMP_NUM_THREADS",
                    }
                    and set(data["threads"].values()) == {"1"},
                    "Thread settings differ",
                )
                seen = []
                for row in data["results"]:
                    key, ratio = validate(row)
                    seen.append(key)
                    pairing = (row["inputs"], row["numpy_sha256"], row.get("missing"))
                    require(
                        refs.setdefault((seed, key), pairing) == pairing,
                        "Host mismatch",
                    )
                    grid[key][f"{prefix}{host}_{i}"] = ratio
                require(
                    seen == (expected if i == 1 else expected[::-1]),
                    "Missing, reordered or duplicate case",
                )
    require(len(versions) == 1, "NumPy revisions differ")
    for row in grid.values():
        row["minimum"] = min(
            row[f"{prefix}{host}_{i}"]
            for prefix, _ in sweeps
            for host in HOSTS
            for i in (1, 2)
        )
        row["won_all"] = row["minimum"] > 1
    return list(grid.values())


def report(verify, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("root", type=Path)
    parser.add_argument("--csv", type=Path)
    parser.add_argument(
        "--repeat",
        action="store_true",
        help="Require another complete sweep under root/repeat",
    )
    parser.add_argument(
        "--records-only",
        action="store_true",
        help="Check archived hashes for consistency without the original packages",
    )
    args = parser.parse_args()
    rows = verify(args.root, repeat=args.repeat, records_only=args.records_only)
    if args.csv:
        with args.csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(
        len(rows) * (8 if args.repeat else 4),
        "exact results across Python, NumPy and Wasm",
    )
    print(
        sum(row["won_all"] for row in rows),
        "of",
        len(rows),
        "cases faster in every run",
    )
    print("Median of minimum speedups", round(median(r["minimum"] for r in rows), 3))
    print("Smallest ratio", min(rows, key=lambda row: row["minimum"]))
