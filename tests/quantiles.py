"""NumPy order-statistic fixtures for native code and Wasm, including installed wheels."""

from unittest.mock import patch
import warnings

import numpy as np
import blood_math as bm


def same(actual, reference):
    a, b = np.asarray(actual), np.asarray(reference)
    assert a.shape == b.shape and a.dtype == b.dtype, (a.shape, b.shape)
    # NaN payload/sign are not part of the public contract.
    assert np.array_equal(np.isnan(a), np.isnan(b))
    valid = ~np.isnan(b)
    np.testing.assert_array_equal(a[valid].view(np.uint64), b[valid].view(np.uint64))


def fixtures(packed):
    rng = np.random.default_rng(9127)
    groups = []
    for n in (2, 3, 7, 12, 13, 16, 127, 130, 4095, 4096, 4097, 65539):
        x = np.random.default_rng([8127, n]).normal(size=n)
        groups.append(x)
        if n == 4097:
            # Every observation used to propose the search interval is an
            # outlier. The answer must come from the full selection path.
            misleading = x.copy()
            misleading[::16] = 1e9
            groups.extend((misleading, np.sort(x), np.sort(x)[::-1], np.full(n, 3.0)))
    # Exercise the insertion/radix crossover, stable ties and missing samples.
    for n in (64, 65, 250):
        groups.append(rng.integers(-4, 5, n).astype(float))
    for n in (2047, 2048, 2049, 4099):
        sample = rng.normal(size=n)
        sample[3::7] = np.nan
        groups.append(sample)
    data = rng.normal(size=(4, 17))
    missing = data.copy()
    missing[:, ::4] = np.nan
    missing[2] = np.nan
    groups += [data, missing, np.array([-0.0, -0.0]), np.array([-1.0, -0.0])]
    replay = []
    methods = (
        "linear",
        "nearest",
        "midpoint",
        "lower",
        "higher",
        "inverted_cdf",
        "averaged_inverted_cdf",
        "closest_observation",
        "interpolated_inverted_cdf",
        "hazen",
        "weibull",
        "median_unbiased",
        "normal_unbiased",
    )
    assert set(methods) == set(bm._quantiles.METHODS)
    for x in groups:
        cases = []
        original = x.tobytes()
        axes = (None, 0, 1) if x.ndim == 2 else (None,)
        for axis in axes:

            def check(name, q=None, method="linear", weights=None):
                args = () if q is None else (q,)
                kw = {} if q is None else dict(method=method, weights=weights)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    # NumPy 2.4.6 can index past a shared 1-D weight vector
                    # in nanquantile. Give the oracle the equivalent full matrix.
                    reference_kw = kw.copy()
                    if (
                        name == "nanquantile"
                        and weights is not None
                        and axis is not None
                    ):
                        view = weights[:, None] if axis == 0 else weights[None, :]
                        reference_kw["weights"] = np.broadcast_to(view, x.shape)
                    ref = getattr(np, name)(x, *args, axis=axis, **reference_kw)
                    val = getattr(bm, name)(x, *args, axis=axis, **kw)
                same(val, ref)
                cases.append(
                    [
                        name,
                        q,
                        2 if axis is None else axis,
                        method,
                        None if weights is None else weights.ravel().tolist(),
                        packed(ref),
                    ]
                )

            check("median")
            check("nanmedian")
            check("quantile", 0.95)
            check("percentile", [95.0, 5.0, 50.0, 95.0])
            check("nanpercentile", 87.5)
            check("nanquantile", [0.05, 0.5, 0.95])
            if x.size <= 256 and not np.signbit(x[x == 0]).any():
                for method in methods:
                    q = [
                        0.0,
                        0.01,
                        0.05,
                        0.125,
                        0.25,
                        0.4,
                        0.5,
                        0.6,
                        0.75,
                        0.9,
                        0.95,
                        0.99,
                        1.0,
                    ]
                    check("quantile", q, method)
                    check("nanquantile", q, method)
                    check("percentile", [5.0, 10.0, 45.0, 90.0], method)
                    check("nanpercentile", [10.0, 50.0, 90.0], method)
                check("quantile", np.linspace(0.0, 1.0, 33).tolist())
                if not np.isnan(x).any():
                    weights = rng.uniform(0.01, 2.0, size=x.shape)
                    weights.flat[0] = 0
                    check(
                        "quantile", [0.0, 0.4, 0.5, 0.9, 1.0], "inverted_cdf", weights
                    )
                    check("percentile", 25.0, "inverted_cdf", weights)
                if axis is not None:
                    w = np.arange(1.0, x.shape[axis] + 1)
                    check("nanquantile", [0.0, 0.5, 1.0], "inverted_cdf", w)
            if x.ndim == 1 and x.size >= 1024 and not np.isnan(x).any():
                weights = rng.uniform(0.01, 2.0, x.size)
                check("quantile", 0.75, "inverted_cdf", weights)
                check("nanpercentile", 12.5, "inverted_cdf", weights)
                if x.size == 4096:
                    # Adjacent CDF boundaries and skew force the stable fallback.
                    weights = np.ones(x.size)
                    for prob in (0.5, np.nextafter(0.5, 1.0), np.nextafter(0.5, 0.0)):
                        check("quantile", prob, "inverted_cdf", weights)
                    weights[np.argmin(x)] = 1e100
                    check("quantile", 0.99, "inverted_cdf", weights)
            if x.size in (4096, 4097):
                for method in methods:
                    check("quantile", [0.05, 0.5, 0.95], method)
        assert x.tobytes() == original
        replay.append([packed(x), x.shape[-1], cases])
    return replay


def check_api(raw):
    rng = np.random.default_rng(2149)
    x = rng.normal(size=(2, 3, 5, 7))[:, ::-1]
    q = np.array([[0.1, 0.5], [0.0, 1.0]])
    for axis in (None, 0, -1, (0, 2), (3, 1), ()):
        for keep in (True, False):
            for op in ("median", "quantile", "percentile"):
                args = () if op == "median" else (q,)
                kw = dict(axis=axis, keepdims=keep)
                reference = getattr(np, op)(x, *args, **kw)
                out = np.empty(np.shape(reference))
                assert getattr(bm, op)(x, *args, out=out, **kw) is out
                same(out, reference)
    for weights in (np.ones_like(x), rng.uniform(size=(3, 7))):
        kw = dict(axis=(1, 3), method="inverted_cdf", weights=weights)
        same(bm.quantile(x, q, **kw), np.quantile(x, q, **kw))
    for axes in ((3, 1), (3, 2, 1, 0), (1, 2, 0, 3)):
        for shape in (x.shape, tuple(x.shape[i] for i in axes)):
            kw = dict(axis=axes, method="inverted_cdf", weights=rng.uniform(size=shape))
            same(bm.quantile(x, q, **kw), np.quantile(x, q, **kw))
    for fast in (bm._fast, None):
        with patch.object(bm, "_fast", fast):
            a = np.array([3.0, 1.0, 4.0, 1.0])
            ref = np.quantile(a, [0.25, 0.75])
            assert bm.quantile(a, [0.25, 0.75], out=a[:2]) is not None
            same(a[:2], ref)
            for v in (np.float64(3), np.array([4.0]), np.arange(13.0)[::-1], a):
                same(bm.quantile(v, 0.6), np.quantile(v, 0.6))
            with np.testing.assert_warns(RuntimeWarning):
                assert np.isnan(bm.nanmedian(np.array([np.nan])))
    large = np.arange(8192, dtype=float)
    large[8111] = np.inf
    with np.testing.assert_raises(ValueError):
        bm.nanquantile(large, 0.05)
    assert bm.quantile([-1e308, 1e308], 0.5) == 0.0
    out = np.array([4.0, 5.0])
    for bad in (
        lambda: bm.quantile([1.0, 2.0], [0.1, 1.1], out=out),
        lambda: bm.percentile(x, -1),
        lambda: bm.quantile([1.0], np.nan),
        lambda: bm.nanmedian([1.0, np.inf]),
        lambda: bm.quantile([], 0.1),
        lambda: bm.quantile(x, []),
        lambda: bm.quantile(x, 0.5, method="bad"),
        lambda: bm.quantile([1.0], 0.5, weights=[1.0]),
        lambda: bm.quantile([1.0, 2.0], 0.5, weights=[1.0], method="inverted_cdf"),
        lambda: bm.quantile(
            [1.0, 2.0], 0.5, weights=[-1.0, 2.0], method="inverted_cdf"
        ),
        lambda: bm.quantile([1.0, 2.0], 0.5, weights=[0.0, 0.0], method="inverted_cdf"),
        lambda: bm.quantile(x, 0.5, axis=(1, -3)),
        lambda: bm.quantile(x, 0.5, axis=4),
        lambda: bm.median(x, out=out),
    ):
        with np.testing.assert_raises(ValueError):
            bad()
        same(out, [4.0, 5.0])
    assert (
        raw.quantiles([1.0, 2.0], [0.5], 2, 1, 0, 0, dict(length=2, capacity=2))[
            "status"
        ]
        == -1
    )
