"""Wall time for one dense fit and a fresh 32-row prediction, including bridge calls."""

import json
import platform
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter_ns

import numpy as np
import sklearn
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from blood_math import Dense


def layout(n):
    return {"length": n, "capacity": n}


def values(output):
    assert output["status"] == 1
    return output["values"]


root = Path(sys.argv[1])
api = Dense(root / ("bmath.dylib" if sys.platform == "darwin" else "bmath.so"))
rng = np.random.default_rng(381)
output = []
for n, p, reps in [(252, 8, 45), (2520, 8, 12), (2520, 32, 3), (2520, 64, 1)]:
    x = rng.normal(size=(n, p))
    y = rng.normal(size=n)
    z = rng.normal(size=(32, p))
    a, c = x.ravel(), z.ravel()
    pipe = make_pipeline(StandardScaler(), Ridge(solver="cholesky", alpha=1.0))

    def original():
        return pipe.fit(x, y).predict(z)

    def native(train=api.train):
        model = values(train(a, y, p, 1.0, layout(3 * p + 1)))
        return values(api.predict(c, model, layout(len(z))))

    expected = original()
    timings = {"sklearn": [], "native": [], "native_reference": []}
    runs = [
        ("sklearn", original),
        ("native", native),
        ("native_reference", lambda: native(api.train_reference)),
    ]
    for i in range(21):
        for key, func in runs[i % 3 :] + runs[: i % 3]:
            t = perf_counter_ns()
            for _ in range(reps):
                pred = func()
            elapsed = (perf_counter_ns() - t) / 1000 / reps
            np.testing.assert_allclose(pred, expected, atol=1e-10, rtol=1e-9)
            if i >= 6:
                timings[key].append(elapsed)
    inputs = json.dumps(dict(x=a.tolist(), y=y.tolist(), z=c.tolist(), p=p, reps=reps))
    res = json.loads(
        subprocess.check_output(
            ["node", "benchmarks/bench.mjs", str(root / "bmath.wasm")],
            input=inputs,
            text=True,
        )
    )
    np.testing.assert_allclose(res["predictions"], expected, atol=1e-10, rtol=1e-9)
    timings.update(res["times"])
    med = {k: median(v) for k, v in timings.items()}
    print(n, p, med, flush=True)
    output.append(
        dict(rows=n, features=p, reps=reps, median_us=med, samples_us=timings)
    )
data = dict(
    platform=platform.platform(),
    node=res["node"],
    numpy=np.__version__,
    sklearn=sklearn.__version__,
    compiler=(root / "version.txt").read_text().strip(),
    test_rows=32,
    results=output,
)
(root / "bench.json").write_text(json.dumps(data, indent=2) + "\n")
