"""Recompute repeatable bitwise wins from two hosts and two runs per host."""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
from statistics import median

SUITES = {"small": 110, "general": 90, "public": 94}
HOSTS = ("mac", "linux")
SEEDS = (8127, 2944)


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def validate(row, rounds, *, kernel_change=False):
    timings = row["samples_us"]
    require({"before", "blood", "numpy"} <= timings.keys(), "Missing implementation")
    for name, series in timings.items():
        require(
            len(series) == rounds and all(math.isfinite(v) and v > 0 for v in series),
            "Invalid timings",
        )
        require(median(series) == row["median_us"][name], "Median mismatch")
    times = row["median_us"]
    best = min((k for k in timings if k.startswith("numpy")), key=times.get)
    ratio = times[best] / times["blood"]
    require(
        best == row["fastest_reference"] and ratio == row["ratio"], "Bad speed ratio"
    )
    bits = row["bit_comparison"]
    if kernel_change:
        require(
            not bits["blood"]["different"] and not bits["numpy"]["different"],
            "Kernel differs from the named NumPy call",
        )
        require(
            row["before_comparison"]["different"] == bits["before"]["different"],
            "Inconsistent kernel control",
        )
    else:
        require(row["before_comparison"] == {"different": 0}, "Adapter changed result")
        require(bits["before"] == bits["blood"], "Disagreeing adapters")
    identical = not bits["blood"]["different"] and not bits["numpy"]["different"]
    exact = identical and not bits[best]["different"]
    require((exact and ratio > 1) == row["exact_win"], "Incorrect win classification")
    require(row["inputs"] and all(len(h) == 64 for h in row["inputs"]), "Input digest")
    return dict(
        before_us=times["before"],
        blood_us=times["blood"],
        named_numpy_us=times["numpy"],
        named_speedup=times["numpy"] / times["blood"],
        before_matches_numpy=not bits["before"]["different"]
        and not bits["numpy"]["different"],
        numpy_us=times[best],
        reference=best,
        speedup=ratio,
        bridge_speedup=times["before"] / times["blood"],
        different=bits["blood"]["different"],
        reference_different=bits[best]["different"],
        max_abs_error=row["max_abs_error"]["blood"],
        matches_numpy=identical,
        matches_both=exact,
        exact_win=row["exact_win"],
    )


def verify(root, *, changed_ops=(), exact_kernel=False):
    builds = {}
    inputs = {}
    results = {}
    versions = set()
    suites = {
        k: v
        for k, v in SUITES.items()
        if not (changed_ops or exact_kernel) or k != "public"
    }
    for suite, size in suites.items():
        for host in HOSTS:
            for run in (1, 2):
                path = root / host / f"{suite}-{run}.json"
                data = json.loads(path.read_text())
                versions.add((data["numpy"], data["revision"]))
                require(
                    data["accelerated"] and data["adapter_sha256"], "Missing adapter"
                )
                build = data["sha256"], data["adapter_sha256"], data["before_sha256"]
                require(build == builds.setdefault(host, build), "Build changed")
                if changed_ops or exact_kernel:
                    require(data["numpy"] == "2.4.6", "Expected NumPy 2.4.6")
                    require(
                        build[2] and build[0] != build[2],
                        "Supply the pre-change kernel",
                    )
                else:
                    require(
                        build[0] == data["before_sha256"], "Different Blood binaries"
                    )
                seed = 81958 if suite == "public" else SEEDS[run - 1]
                require(data["seed"] == seed, "Unexpected seed")
                require(len(data["results"]) == size, f"Incomplete {path}")
                for row in data["results"]:
                    key = suite, row["name"], tuple(row["shape"])
                    hashes = inputs.setdefault((key, seed), row["inputs"])
                    require(hashes == row["inputs"], f"Different inputs for {key}")
                    group = results.setdefault(key, {})
                    require((host, run) not in group, "Duplicate case")
                    changed = row["name"] in changed_ops
                    group[host, run] = validate(
                        row, 15 if suite == "public" else 11, kernel_change=changed
                    )
    require(len(versions) == 1, "Changed NumPy version")
    require(len(results) == sum(suites.values()), "Inconsistent case inventory")
    for key, group in results.items():
        require(len(group) == 4, f"Missing runs for {key}")
    if changed_ops:
        for suite, size in suites.items():
            for name in changed_ops:
                require(
                    sum(k[:2] == (suite, name) for k in results) == size // 10,
                    f"Missing {name} cases",
                )
    if changed_ops == ("exp",) or exact_kernel:
        require(
            all(r["matches_numpy"] for g in results.values() for r in g.values()),
            "A named NumPy reference differs",
        )
        verify_exp(root, builds, inputs)
    return results


def verify_replay(rows, inputs):
    """Every timed operand must also pass through native and Wasm out of band."""
    expected = {}
    for ((suite, name, (size,)), seed), hashes in inputs.items():
        run = SEEDS.index(seed) + 1
        expected[f"{suite}-{run}", name, size] = hashes
    require(
        len(expected) == (SUITES["small"] + SUITES["general"]) * len(SEEDS),
        "Incomplete sweep",
    )
    for row in rows:
        key = row["tag"], row["name"], row["size"]
        require(
            key in expected and expected.pop(key) == row["inputs"],
            f"Unexpected inputs for {key}",
        )
        require(
            len(row["numpy_sha256"]) == 64
            and row["native_sha256"] == row["wasm_sha256"] == row["numpy_sha256"],
            f"Output mismatch for {key}",
        )
    require(not expected, "Missing native or Wasm replay")


def verify_exp(root, builds, inputs):
    """Check both profiles on both machines against independent NumPy outputs."""
    profiles = {"mac": "apple-arm64", "linux": "glibc-x86_64"}
    expected = {
        "intervals-0.0",
        "intervals-0.5",
        "bits",
        "underflow",
        "upper",
        "wide",
        "normal",
        "near-zero",
        "limits",
        "small-1",
        "small-2",
        "general-1",
        "general-2",
    }
    groups = {}
    for host, profile in profiles.items():
        data = json.loads((root / host / "exp.json").read_text())
        require(
            data["profile"] == profile and data["numpy"] == "2.4.6", "Bad exp profile"
        )
        require(data["native_sha256"] == builds[host][0], "Different exp binary")
        require(len(data["results"]) == len(expected), "Incomplete exp replay")
        verify_replay(data["replay"], inputs)
        for row in data["results"]:
            name = row["name"]
            require(name in expected and row["size"] > 0, "Unexpected exp input")
            require(
                len(row["numpy_sha256"]) == len(row["input_sha256"]) == 64,
                "Bad exp hash",
            )
            require(
                row["different"] == 0 and row["native"]["auto"] == row["numpy_sha256"],
                f"{host} {name} default exp differs",
            )
            require(row["native"] == row["wasm"], f"{host} {name} Wasm differs")
            groups.setdefault(name, {})[host] = row
    require(set(groups) == expected, "Missing exp vectors")
    total = 0
    for name, group in groups.items():
        require(set(group) == set(profiles), f"Missing exp host for {name}")
        require(
            len({(r["input_sha256"], r["size"]) for r in group.values()}) == 1,
            f"Different exp inputs for {name}",
        )
        total += group["mac"]["size"]
        for row in group.values():
            for host, profile in profiles.items():
                require(
                    row["native"][profile] == group[host]["numpy_sha256"],
                    f"{profile} mismatch for {name}",
                )
    print(f"{total:,} exp values per host, both profiles match on native and Wasm")


def summarize(results, output, *, changed_ops=()):
    flat = []
    summary = []
    for (suite, name, shape), group in results.items():
        base = dict(suite=suite, operation=name, size="x".join(map(str, shape)))
        for (host, run), record in group.items():
            entry = dict(**base, host=host, run=run, **record)
            if changed_ops:
                entry["kernel_speedup"] = entry.pop("bridge_speedup")
            flat.append(entry)
        rows = list(group.values())
        summary.append(
            dict(
                **base,
                before_matches_numpy=all(r["before_matches_numpy"] for r in rows),
                matches_numpy=all(r["matches_numpy"] for r in rows),
                beats_named_numpy=all(
                    r["matches_numpy"] and r["named_speedup"] > 1 for r in rows
                ),
                matches_both=all(r["matches_both"] for r in rows),
                exact_win=all(r["exact_win"] for r in rows),
                min_ratio=min(r["speedup"] for r in rows),
                max_abs_error=max(r["max_abs_error"] for r in rows),
                **{
                    f"{host}_min_ratio": min(
                        group[host, run]["speedup"] for run in (1, 2)
                    )
                    for host in HOSTS
                },
            )
        )
    for filename, records in (("cases.csv", summary), ("measurements.csv", flat)):
        with (output / filename).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    if changed_ops:
        checked = [r for r in flat if r["operation"] in changed_ops]
        print(
            len(checked), "timed", "/".join(changed_ops), "outputs match NumPy exactly"
        )
    else:
        print(f"{len(flat)} measurements with identical Blood output before and after")
    for suite in dict.fromkeys(r["suite"] for r in summary):
        rows = [r for r in summary if r["suite"] == suite]
        wins = [r for r in rows if r["exact_win"]]
        print(
            suite,
            len(rows),
            "cases",
            sum(r["before_matches_numpy"] for r in rows),
            "matched before",
            sum(r["beats_named_numpy"] for r in rows),
            "faster and exact vs named call",
            sum(r["matches_numpy"] for r in rows),
            "match NumPy",
            sum(r["min_ratio"] > 1 for r in rows),
            "faster",
            len(wins),
            "exact wins, including",
            sum(r["min_ratio"] >= 1.1 for r in wins),
            "at least 1.10x",
        )
        print(dict(Counter(r["operation"] for r in wins)))
    if changed_ops:
        return
    for host in HOSTS:
        tiny = [
            r
            for r in flat
            if r["suite"] == "small" and r["host"] == host and int(r["size"]) <= 128
        ]
        print(
            host,
            "1 to 128 elements, median adapter speedup",
            round(median(r["bridge_speedup"] for r in tiny), 2),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "results", type=Path, help="Directory containing mac/ and linux/"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--reductions",
        dest="changed_ops",
        action="store_const",
        const=("sum", "var", "std"),
        help="Only sum, var and std may change and they must match NumPy exactly.",
    )
    mode.add_argument(
        "--exp",
        dest="changed_ops",
        action="store_const",
        const=("exp",),
        help="Only exp may change. Verify both profiles and require exact named results in the complete small and general sweeps.",
    )
    mode.add_argument(
        "--exact-kernel",
        action="store_true",
        help="Require different kernels with unchanged bits, exact NumPy parity and native/Wasm replays.",
    )
    args = parser.parse_args()
    ops = args.changed_ops or ()
    results = verify(args.results, changed_ops=ops, exact_kernel=args.exact_kernel)
    report_ops = (
        tuple(sorted({key[1] for key in results})) if args.exact_kernel else ops
    )
    summarize(results, args.results, changed_ops=report_ops)
