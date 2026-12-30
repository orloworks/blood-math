"""Recompute the two-host array comparison from recorded samples using the standard library."""

import csv
import io
import json
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from verify_bridge import HOSTS, require, verify  # noqa: E402


def records():
    identities = {}
    with TemporaryDirectory() as temp, tarfile.open(HERE / "runs.tar.gz") as archive:
        for run in ("first", "repeat"):
            root = Path(temp) / run
            for host in HOSTS:
                (root / host).mkdir(parents=True)
                for tag in ("small-1", "small-2", "general-1", "general-2", "exp"):
                    path = root / host / f"{tag}.json"
                    data = archive.extractfile(f"{run}/{host}/{path.name}").read()
                    path.write_bytes(data)
                    doc = json.loads(data)
                    if tag == "exp":
                        identity = doc["wasm_sha256"]
                    else:
                        identity = (
                            doc["sha256"],
                            doc["before_sha256"],
                            doc["adapter_sha256"],
                            doc["revision"],
                            [r["inputs"] for r in doc["results"]],
                        )
                    require(
                        identity == identities.setdefault((host, tag), identity),
                        f"Changed inputs or build in {host}/{tag}",
                    )
            yield verify(root, exact_kernel=True)


def summary():
    first, repeat = records()
    require(first.keys() == repeat.keys(), "Different case inventory")
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(
        [
            "suite",
            "operation",
            "size",
            "mac_first",
            "linux_first",
            "mac_repeat",
            "linux_repeat",
            "named_win",
            "fastest_exact_win",
        ]
    )
    for key in first:
        suite, operation, (n,) = key
        groups = [first[key], repeat[key]]
        ratios = [
            min(group[host, i]["named_speedup"] for i in (1, 2))
            for group in groups
            for host in HOSTS
        ]
        strict = all(r["exact_win"] for group in groups for r in group.values())
        writer.writerow(
            [
                suite,
                operation,
                n,
                *(f"{v:.6f}" for v in ratios),
                min(ratios) > 1,
                strict,
            ]
        )
    return out.getvalue()


if __name__ == "__main__":
    data = summary()
    require(
        data == (HERE / "results.csv").read_text(), "Results differ from recorded CSV"
    )
    rows = list(csv.DictReader(io.StringIO(data)))
    for name in ("named_win", "fastest_exact_win"):
        print(name, sum(row[name] == "True" for row in rows), "of", len(rows))
