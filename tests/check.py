"""Compare real native and import-free Wasm training with a pinned sklearn oracle."""

from pathlib import Path
import json
import subprocess
import sys
import numpy as np
import sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from blood_math import Dense


def layout(n):
    return dict(capacity=n, length=n)


def values(result):
    assert result["status"] == 1, result["status"]
    return result["values"]


def fixtures():
    rng = np.random.default_rng(5591)
    for n, p in [
        (1, 1),
        (2, 3),
        (7, 17),
        (23, 2),
        (64, 8),
        (252, 6),
        (504, 12),
        (2520, 8),
        (120, 32),
        (252, 64),
    ]:
        for case in ["random", "constant", "collinear", "factors", "rescaled"]:
            x = rng.normal(size=(n + 11, p))
            if case == "constant":
                x[:, 0] = 4.5
            elif case == "collinear":
                x[:, -1] = x[:, 0] * 2
            elif case == "factors":
                x = x * 0.013 + 0.001
            elif case == "rescaled":
                x *= np.geomspace(1e-4, 1e3, p)
            y = (
                rng.normal(size=n)
                if case != "factors"
                else x[:n] @ rng.normal(size=p) + rng.normal(0, 0.002, size=n)
            )
            # Exercise an independent, well-conditioned SPD system as well.
            r = rng.normal(size=(p, p))
            a = r.T @ r + 1.0 * np.eye(p)
            a = (a + a.T) * 0.5
            b = rng.normal(size=p)
            for penalty in (0.1, 1.0, 25.0):
                yield f"{case}/{n}x{p}/{penalty}", x[:n], y, x[n:], penalty, a, b


def check(root):
    assert sklearn.__version__ == "1.8.0"
    wasm = root / "bmath.wasm"
    api = Dense(root / ("bmath.dylib" if sys.platform == "darwin" else "bmath.so"))
    for result, code in [
        (api.solve_spd([1, 2, 2, 1], [1, 1], layout(2)), -3),
        (api.solve_spd([1, 2, 1, 1], [1, 1], layout(2)), -3),
        (api.train([1, 2], [3], 1, 1, layout(4)), -1),
        (api.train([1], [3], 1, 0, layout(4)), -3),
        (api.train([1], [np.nan], 1, 1, layout(4)), -2),
        (api.predict([1], [0, 0, 1, 1], layout(1)), -3),
        (api.scale_fit([1, np.nan], 1, layout(2)), -2),
    ]:
        assert result["status"] == code and result["values"].size == 0
    requests, refs = [], []
    max_err = {}

    def compare(name, path, actual, expected):
        np.testing.assert_allclose(
            actual, expected, rtol=1e-9, atol=1e-10, err_msg=f"{name} {path}"
        )
        max_err[path] = max(
            max_err.get(path, 0), float(np.max(np.abs(actual - expected)))
        )

    for name, x, y, unseen, penalty, a, b in fixtures():
        p = x.shape[1]
        # Pass only raw arrays and user options into the training ABI.
        model = values(api.train(x.ravel(), y, p, penalty, layout(3 * p + 1)))
        actual = values(api.predict(unseen.ravel(), model, layout(len(unseen))))
        pipe = make_pipeline(
            StandardScaler(), Ridge(alpha=penalty, solver="cholesky")
        ).fit(x, y)
        state = np.r_[pipe[0].mean_, pipe[0].scale_, pipe[1].coef_, pipe[1].intercept_]
        expected = pipe.predict(unseen)
        gram = (x.T @ x).ravel()
        solve = np.linalg.solve(a, b)
        compare(name, "native.state", model, state)
        compare(name, "native.predictions", actual, expected)
        compare(
            name, "native.gram", values(api.gram(x.ravel(), p, layout(p * p))), gram
        )
        compare(
            name,
            "native.scaler",
            values(api.scale_fit(x.ravel(), p, layout(p * 2))),
            state[: 2 * p],
        )
        compare(
            name, "native.solve", values(api.solve_spd(a.ravel(), b, layout(p))), solve
        )
        refs.append((name, state, expected, gram, solve))
        requests.append(
            dict(
                x=x.ravel().tolist(),
                y=y.tolist(),
                p=p,
                penalty=penalty,
                native=model.tolist(),
                unseen=unseen.ravel().tolist(),
                a=a.ravel().tolist(),
                b=b.tolist(),
            )
        )
    results = json.loads(
        subprocess.check_output(
            ["node", "tests/check.mjs", str(wasm)],
            input=json.dumps(requests),
            text=True,
        )
    )
    for req, res, (name, state, expected, gram, solve) in zip(
        requests, results, refs, strict=True
    ):
        compare(name, "wasm.state", res["model"], state)
        compare(name, "wasm.predictions", res["predictions"], expected)
        compare(name, "wasm.gram", res["gram"], gram)
        compare(name, "wasm.solve", res["solve"], solve)
        compare(name, "wasm.scaler", res["scaler"], state[: 2 * req["p"]])
        compare(name, "native-to-wasm.predictions", res["fromNative"], expected)
        compare(
            name,
            "wasm-to-native.predictions",
            values(api.predict(req["unseen"], res["model"], layout(len(expected)))),
            expected,
        )
    summary = dict(
        compiler=(root / "version.txt").read_text().strip(),
        numpy=np.__version__,
        sklearn=sklearn.__version__,
        scenarios=len(refs),
        predictions_per_scenario=len(expected),
        bad_inputs_per_target=7,
        wasm_bytes=wasm.stat().st_size,
        wasm_imports=0,
        rtol=1e-9,
        atol=1e-10,
        max_absolute_errors=max_err,
    )
    print(json.dumps(summary, indent=2))
    (root / "results.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    for root in sys.argv[1:] or ["build"]:
        check(Path(root))
