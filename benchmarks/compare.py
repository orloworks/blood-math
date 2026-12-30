"""Recompute per-size medians and ranges. Check the same candidate on all runs."""

import argparse
import csv
import json
import math
from statistics import median
from pathlib import Path


def compare(paths, output):
    datasets = [json.loads(p.read_text()) for p in paths]
    if len({d["sha256"] for d in datasets}) != 1:
        raise ValueError("Runs use different native libraries")
    if len({d["numpy"] for d in datasets}) < 2:
        raise ValueError("Compare at least two NumPy versions")
    seen = set()
    wins = []
    losses = []
    verified = []
    with output.open("w", newline="") as f:
        report = csv.writer(f)
        report.writerow(
            [
                "operation",
                "shape",
                "run",
                "numpy",
                "reference",
                "numpy_min_us",
                "numpy_median_us",
                "numpy_max_us",
                "blood_min_us",
                "blood_median_us",
                "blood_max_us",
                "numpy_time_over_blood",
                "max_abs_error",
                "different_bits_count",
                "exact_win",
            ]
        )
        for batch in zip(*(d["results"] for d in datasets), strict=True):
            name = batch[0]["name"]
            shape = batch[0]["shape"]
            key = (name, tuple(shape))
            if key in seen:
                raise ValueError("Duplicate case")
            seen.add(key)
            ratios = []
            for run, (d, row) in enumerate(zip(datasets, batch, strict=True), 1):
                if row["name"] != name or row["shape"] != shape:
                    raise ValueError("Case order differs")
                samples = row["samples_us"]
                if "numpy" not in samples or "blood" not in samples:
                    raise ValueError("Missing timing")
                for series in samples.values():
                    if len(series) != 15 or not all(
                        math.isfinite(x) and x > 0 for x in series
                    ):
                        raise ValueError("Incomplete samples")
                best = min(
                    (k for k in samples if k.startswith("numpy")),
                    key=lambda k: median(samples[k]),
                )
                a, b = samples[best], samples["blood"]
                ratio = median(a) / median(b)
                if ratio != row["ratio"]:
                    raise ValueError("Inconsistent timing")
                ratios.append(ratio)
                report.writerow(
                    [
                        name,
                        "x".join(map(str, shape)),
                        run,
                        d["numpy"],
                        best,
                        min(a),
                        median(a),
                        max(a),
                        min(b),
                        median(b),
                        max(b),
                        ratio,
                        row["max_abs_error"]["blood"],
                        row.get("bit_comparison", {}).get("blood", {}).get("different"),
                        row.get("exact_win"),
                    ]
                )
            if all(row.get("exact_win") for row in batch):
                verified.append(key)
            if min(ratios) > 1:
                wins.append(key)
            elif max(ratios) < 1:
                losses.append(key)
    if len(seen) != 94:
        raise ValueError("Incomplete public sweep")
    print(
        f"Of {len(seen)} distinct cases, Blood had the lower median every run in {len(wins)}, NumPy in {len(losses)}, and {len(seen) - len(wins) - len(losses)} changed leader."
    )
    print(f"{len(verified)} cases have verified bitwise wins in every run.")
    return verified


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--csv", type=Path, required=True)
    options = parser.parse_args()
    compare(options.runs, options.csv)
