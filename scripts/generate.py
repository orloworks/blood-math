"""Discover the Dense ABI from Blood and verify the tracked API snapshot."""

from argparse import ArgumentParser
from contextlib import contextmanager
import hashlib
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

import exp_tables

root = Path(__file__).resolve().parents[1]


@contextmanager
def bridge_source(override):
    if override:
        yield Path(override).resolve()
        return
    archive = root / "vendor/blood-bridge.tar.gz"
    digest = (root / "vendor/blood-bridge.sha256").read_text().split()[0]
    if hashlib.sha256(archive.read_bytes()).hexdigest() != digest:
        raise SystemExit("Blood Bridge archive checksum mismatch")
    with TemporaryDirectory() as tmp:
        with tarfile.open(archive) as bundle:
            bundle.extractall(tmp, filter="data")
        yield Path(tmp)


def generate(src, headers, write):
    snapshot = root / "dense.json"
    if headers:
        py, js = headers / "python", headers / "js"
        subprocess.run(
            [
                sys.executable,
                src / "scripts/embed.py",
                "Dense",
                py,
                "--discover",
                ".",
                "--package",
                "bridge",
                "--module",
                "dense",
                "--js-out",
                js,
                "--views",
                "array_views.json",
                "--compile",
                "--header",
                headers / "bmath.h",
                "--wasm-header",
                headers / "bmath.wasm.h",
            ],
            cwd=root,
            check=True,
        )
        discovered = json.loads((py / "dense.json").read_text())
        if not snapshot.exists() or json.loads(snapshot.read_text()) != discovered:
            raise SystemExit(
                "Stale dense.json. Run python3 scripts/generate.py --write"
            )
        shutil.copytree(py, root / "blood_math/_bridge", dirs_exist_ok=True)
        shutil.copytree(js, root / "js/_bridge", dirs_exist_ok=True)
    else:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "blood_bridge",
                "discover",
                "--package",
                "bridge",
                "--name",
                "Dense",
                "--offline",
                "--out",
                snapshot,
                *([] if write else ["--check"]),
            ],
            cwd=root,
            check=True,
            env={**os.environ, "PYTHONPATH": str(src)},
        )


if __name__ == "__main__":
    parser = ArgumentParser()
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--write",
        action="store_true",
        help="Refresh dense.json and exponential constants",
    )
    action.add_argument(
        "--headers", type=Path, help="Build embedded adapters against these headers"
    )
    parser.add_argument(
        "--bridge", type=Path, default=os.environ.get("BLOOD_BRIDGE_SRC")
    )
    args = parser.parse_args()
    tables = exp_tables.render()
    if args.write:
        exp_tables.TARGET.write_text(tables)
    elif exp_tables.TARGET.read_text() != tables:
        raise SystemExit(
            "Stale exponential tables. Run python3 scripts/generate.py --write"
        )
    with bridge_source(args.bridge) as bridge:
        generate(bridge, args.headers, args.write)
