"""Replay exp against NumPy and compare both native and import-free Wasm profiles."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess

import numpy as np

import blood_math as bm
from general import arguments, operands

PROFILES = {"Darwin": "apple-arm64", "Linux": "glibc-x86_64"}
LIMIT = 709.782712893384


def neighbors(x):
    return np.concatenate((x, np.nextafter(x, -np.inf), np.nextafter(x, np.inf)))


def stress():
    gen = np.random.default_rng(9124)
    for offset in (0.0, 0.5):
        steps = np.arange(-137600, 131073) + offset
        yield f"intervals-{offset}", neighbors(steps * (np.log(2.0) / 128))
    yield "bits", gen.bit_generator.random_raw(1600000).view(np.float64)
    # Separate ufunc calls force rounding between multiply and add on both CPUs.
    for name, low, high, size in (
        ("underflow", -746, -707, 1200000),
        ("upper", 707, 709.783, 400000),
        ("wide", -707, 707, 1200000),
    ):
        x = gen.random(size)
        x *= high - low
        x += low
        yield name, x
    yield "normal", gen.normal(size=1200000)
    yield "near-zero", np.linspace(-1e-14, 1e-14, 750000)
    yield (
        "limits",
        neighbors(
            np.array(
                [
                    -512.0,
                    0.0,
                    -746.0,
                    LIMIT,
                    -745.1332191019411,
                    -708.3964185322641,
                    -0.0,
                    -np.finfo(float).max,
                ]
            )
        ),
    )


def measured(root, wasm, checks):
    # Replay the exact timed operands against all three public APIs. NumPy
    # counts are integral, JS returns those exact integer values as binary64.
    for suite in ("small", "general"):
        for run in (1, 2):
            tag = f"{suite}-{run}"
            data = json.loads((root / f"{tag}.json").read_text())
            assert data["numpy"] == np.__version__
            assert data["sha256"] == digest(bm.library_path().read_bytes())
            inputs = []
            rows = data["results"]
            for n in dict.fromkeys(row["shape"][0] for row in rows):
                values = operands(n, data["seed"], normal=suite == "small")
                inputs.append(values[0])
                command = ["node", Path(__file__).with_suffix(".mjs"), wasm, str(n)]
                js = json.loads(
                    subprocess.check_output(
                        command, input=b"".join(v.tobytes() for v in values)
                    )
                )
                selected = [row for row in rows if row["shape"] == [n]]
                assert len(selected) == 10 and {r["name"] for r in selected} == set(js)
                for row in selected:
                    name = row["name"]
                    args = arguments(name, *values)
                    assert row["inputs"] == [digest(x) for x in args]
                    expected = np.asarray(getattr(np, name)(*args))
                    actual = np.asarray(getattr(bm, name)(*args))
                    assert (
                        actual.shape == expected.shape
                        and actual.dtype == expected.dtype
                    )
                    assert actual.tobytes() == expected.tobytes(), (tag, name, n)
                    reference = digest(expected.astype(np.float64, copy=False))
                    assert js[name] == reference, (tag, name, n, "Wasm")
                    checks.append(
                        dict(
                            tag=tag,
                            name=name,
                            size=n,
                            inputs=row["inputs"],
                            numpy_sha256=reference,
                            wasm_sha256=js[name],
                            native_sha256=digest(actual.astype(np.float64, copy=False)),
                        )
                    )
            assert len(inputs) == (11 if suite == "small" else 9)
            yield tag, np.concatenate(inputs)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check(name, x, profile, wasm):
    # The public API rejects nonfinite inputs and overflowing outputs.
    x = x[np.isfinite(x) & (x <= LIMIT)]
    expected = np.exp(x)
    actual = bm.exp(x)
    assert expected.shape == actual.shape and actual.dtype == expected.dtype
    different = np.flatnonzero(actual.view(np.uint64) != expected.view(np.uint64))
    if different.size:
        i = different[0]
        raise ValueError((name, different.size, x[i], expected[i], actual[i]))
    native = {key: digest(bm.exp(x, profile=key)) for key in PROFILES.values()}
    native["auto"] = digest(actual)
    assert digest(expected) == native[profile] == native["auto"]
    command = ["node", Path(__file__).with_suffix(".mjs"), wasm]
    js = json.loads(subprocess.check_output(command, input=x.tobytes()))
    if js != native:
        raise ValueError(
            (name, "Wasm mismatch", [key for key in native if js[key] != native[key]])
        )
    portable = bm.exp(x, profile="portable")
    print(name, len(x), "exact", flush=True)
    return dict(
        name=name,
        size=len(x),
        input_sha256=digest(x),
        numpy_sha256=digest(expected),
        native=native,
        wasm=js,
        different=int(different.size),
        portable_different=int(np.count_nonzero(expected != portable)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--measurements", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Enable Python assertions for validation")
    profile = PROFILES[platform.system()]
    wasm = bm.library_path().with_suffix(".wasm")
    result = dict(
        profile=profile,
        numpy=np.__version__,
        numpy_dispatch=np.lib.introspect.opt_func_info(
            func_name="^exp$", signature="float64"
        ),
        native_sha256=digest(bm.library_path().read_bytes()),
        wasm_sha256=digest(wasm.read_bytes()),
        results=[],
        replay=[],
    )
    with np.errstate(all="ignore"):
        for name, x in stress():
            result["results"].append(check(name, x, profile, wasm))
        if args.measurements:
            for name, x in measured(args.measurements, wasm, result["replay"]):
                result["results"].append(check(name, x, profile, wasm))
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
