"""Run in the pinned NanuQuant checkout environment. No network or price refresh."""

import hashlib
import math
import json
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
from time import perf_counter_ns

import numpy as np
import polars as pl

root = Path(sys.argv[1]).resolve()
sys.path[:0] = [str(root / ".work/py"), str(root / "dist")]
import nanuquant as ref  # noqa: E402
import nanuquant_blood as native  # noqa: E402


def revision(repo):
    subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=repo, check=True)
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repo, text=True
    ).strip()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def numpy_batch(x, work):
    # Three reusable buffers. The same input is used for every trial.
    # The reference fixtures have no gaps or returns below -100%.
    tmp, peak, out = work
    scale = np.sqrt(252.0)
    mean = x.mean(axis=1)
    np.subtract(x, mean[:, None], out=tmp)
    sd = np.sqrt(np.einsum("ij,ij->i", tmp, tmp) / (x.shape[1] - 1))
    np.minimum(x, 0.0, out=tmp)
    down = np.sqrt(np.einsum("ij,ij->i", tmp, tmp) / x.shape[1])
    np.add(x, 1.0, out=tmp)
    np.multiply.accumulate(tmp, axis=1, out=tmp)
    np.maximum.accumulate(tmp, axis=1, out=peak)
    np.maximum(peak, 1.0, out=peak)
    np.divide(tmp, peak, out=tmp)
    out[:, 0] = sd * scale
    out[:, 1] = down * scale
    out[:, 2] = tmp.min(axis=1) - 1.0
    out[:, 3] = mean / sd * scale
    out[:, 4] = mean / down * scale
    return out.ravel()


def numpy_fast(x, work):
    # All inputs are finite. fmax permits cheaper NaN semantics. A single
    # window can use BLAS dots and scalar math without any axis bookkeeping.
    tmp, peak, out = work
    scale = math.sqrt(252.0)
    if len(x) == 1:
        v = x[0]
        w = tmp[0]
        high = peak[0]
        mean = v.sum() / len(v)
        np.subtract(v, mean, out=w)
        sd = math.sqrt((w @ w) / (len(v) - 1))
        np.minimum(v, 0.0, out=w)
        down = math.sqrt((w @ w) / len(v))
        np.add(v, 1.0, out=w)
        np.multiply.accumulate(w, out=w)
        np.fmax(w, 1.0, out=high)
        np.fmax.accumulate(high, out=high)
        np.divide(w, high, out=w)
        return [
            sd * scale,
            down * scale,
            w.min() - 1.0,
            mean / sd * scale,
            mean / down * scale,
        ]
    mean = np.add.reduce(x, axis=1) / x.shape[1]
    np.subtract(x, mean[:, None], out=tmp)
    sd = np.sqrt(np.einsum("ij,ij->i", tmp, tmp) / (x.shape[1] - 1))
    np.minimum(x, 0.0, out=tmp)
    down = np.sqrt(np.einsum("ij,ij->i", tmp, tmp) / x.shape[1])
    np.add(x, 1.0, out=tmp)
    np.multiply.accumulate(tmp, axis=1, out=tmp)
    np.fmax(tmp, 1.0, out=peak)
    np.fmax.accumulate(peak, axis=1, out=peak)
    np.divide(tmp, peak, out=tmp)
    out[:, 0] = sd * scale
    out[:, 1] = down * scale
    out[:, 2] = tmp.min(axis=1) - 1.0
    out[:, 3] = mean / sd * scale
    out[:, 4] = mean / down * scale
    return out.ravel()


def check(a, b):
    a, b = np.ravel(a), np.ravel(b)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise AssertionError((a.shape, b.shape))
    if (abs(a - b) > 1e-12 + 1e-9 * abs(b)).any():
        raise AssertionError((a, b))
    return float(np.max(abs(a - b)))


def timed(x, expected):
    workspace = np.empty_like(x), np.empty_like(x), np.empty((len(x), 5))
    a = x.ravel()
    sides = {
        "numpy": lambda: numpy_batch(x, workspace),
        "numpy_fast": lambda: numpy_fast(x, workspace),
        "blood": lambda: native.batch_metrics(a, x.shape[1]),
    }
    times = {k: [] for k in sides}

    def batch(k, n):
        f = sides[k]
        start = perf_counter_ns()
        for _ in range(n):
            result = f()
        elapsed = (perf_counter_ns() - start) * 1e-3 / n
        check(result, expected)
        return elapsed

    reps = {k: max(1, min(4096, round(2000 / batch(k, 5)))) for k in sides}
    for i in range(18):
        order = list(sides)
        j = i % len(order)
        for k in order[j:] + order[:j]:
            t = batch(k, reps[k])
            if i >= 3:
                times[k].append(t)
    med = {k: median(v) for k, v in times.items()}
    return dict(
        rows=len(x),
        days=x.shape[1],
        reps=reps,
        samples_us=times,
        median_us=med,
        ratio=min(med["numpy"], med["numpy_fast"]) / med["blood"],
    )


def main():
    revisions = {k: revision(root / k) for k in [".", ".work/py", ".work/ts"]}
    if (
        revisions[".work/py"] != "dfafe08484468897f10c1bc613d7686d67aed42e"
        or revisions[".work/ts"] != "e840385a48a212bd727a957432acede842069764"
    ):
        raise ValueError("Unexpected reference checkout")
    data = dict(
        revisions=revisions,
        platform=platform.platform(),
        numpy=np.__version__,
        polars=pl.__version__,
        inputs={},
        series=[],
        timings=[],
        binaries={
            k: digest(root / "dist" / k) for k in ["libnanuquant.so", "nanuquant.wasm"]
        },
    )
    methods = [
        ref.volatility,
        ref.downside_deviation,
        ref.max_drawdown,
        ref.sharpe,
        ref.sortino,
    ]
    data["metrics"] = [f.__name__ for f in methods]
    windows = []
    for symbol in ("SPY", "QQQ", "BND"):
        path = root / f".work/py/tests/.data_cache/{symbol}_max.parquet"
        data["inputs"][symbol] = digest(path)
        frame = pl.read_parquet(path).sort("Date").tail(503)
        returns = frame["returns"].to_numpy()
        if len(returns) != 503 or not np.isfinite(returns).all() or returns.min() <= -1:
            raise ValueError(symbol)
        for i in range(252):
            x = returns[i : i + 252]
            day = frame["Date"][i + 251].date().isoformat()
            obs = pl.Series("returns", x)
            expected = [f(obs) for f in methods]
            values = native.batch_metrics(x)
            check(values, expected)
            data["series"].append(
                dict(symbol=symbol, date=day, python=expected, native=values)
            )
            windows.append(x)
    node = json.loads(
        subprocess.check_output(
            ["node", str(Path(__file__).with_suffix(".mjs")), str(root)],
            input=json.dumps([x.tolist() for x in windows]),
            text=True,
        )
    )
    results = node["results"]
    data["node"] = node["version"]
    x = np.stack(windows)
    values = numpy_batch(
        x, (np.empty_like(x), np.empty_like(x), np.empty((len(x), 5)))
    ).reshape(-1, 5)
    for row, js, ans in zip(data["series"], results, values, strict=True):
        row.update(js, numpy=ans.tolist())
        for key in ("wasm", "typescript", "numpy"):
            check(row[key], row["python"])
    for n in [1, 2, 4, 8, 16, 32, 64, 128, 252, 504, 756]:
        row = timed(x[:n], np.array([r["python"] for r in data["series"][:n]]))
        ts = node["timings"][str(n)]
        row["median_us"]["wasm"] = median(ts["samples"])
        row["samples_us"]["wasm"] = ts["samples"]
        row["reps"]["wasm"] = ts["reps"]
        print(n, row["median_us"], row["ratio"], flush=True)
        data["timings"].append(row)
    Path(sys.argv[2]).write_text(json.dumps(data, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
