"""NumPy fixtures for native and Wasm missing-value reductions and scans."""

import warnings
import numpy as np
import blood_math as bm
from quantiles import same

REDUCTIONS = (
    "nansum",
    "nanmean",
    "nanvar",
    "nanstd",
    "nanmin",
    "nanmax",
    "nanargmin",
    "nanargmax",
    "nanprod",
)
SCANS = ("nancumsum", "nancumprod")


def inputs():
    rng = np.random.default_rng(908)
    yield np.array([np.nan])
    yield np.array([np.nan, np.nan, -0.0, np.nan, -0.0])
    yield np.array([np.nan, 1e16, 1.0, -1e16, np.nan, 2.0, 1.0, -2.0, 3.0])
    yield np.array([[np.nan, 3.0, 3.0, 8.0], [np.nan] * 4, [np.nan, 1.0, -3.0, -3.0]])
    yield np.array(
        [[np.nan, 1.0, 5.0, 1.0], [3.0, 3.0, 1.0, np.nan], [3.0, 5.0, np.nan, 1.0]]
    )
    for n in (
        1,
        2,
        7,
        8,
        9,
        15,
        16,
        17,
        31,
        32,
        63,
        127,
        128,
        129,
        255,
        256,
        257,
        4097,
        8193,
        65539,
    ):
        a = rng.uniform(-1.05, 1.05, n)
        a[3::7] = np.nan
        yield a
    for shape in ((1, 129), (33, 1), (257, 3), (8, 16), (4, 259)):
        a = rng.normal(size=shape)
        a.ravel()[::5] = np.nan
        yield a
    # Exercise the zero sign and first-index policy across SIMD groups.
    for value in (-0.0, 0.0):
        x = np.full(37, np.nan)
        x[[1, 9, 28, 36]] = value
        yield x


def extrema_inputs():
    # Include block edges, an all-missing prefix, scalar tails and a sequence
    # that repeatedly moves both bounds until screening stops.
    for n in (2047, 2048, 2049, 4097):
        x = np.arange(n, dtype=float)
        x[::2] *= -1
        yield x
    x = np.full(4097, np.nan)
    x[[512, 639, 640, 4096]] = [2.0, -2.0, -3.0, 3.0]
    yield x
    yield np.full(2048, np.nan)
    for scale in (1.0, 1e-200, 1e200):
        # Distinct values can have identical squares after rounding.
        x = np.full(4096, np.nan)
        x[[0, 1, 512, 639]] = [-scale, scale, -2 * scale, 2 * scale]
        yield x
    yield np.full(4097, -0.0)
    yield np.full(4097, 3.5)


def fixtures(packed):
    replay = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for x in inputs():
            before = x.tobytes()
            requests = []
            cols = x.shape[-1]

            def check(name, axis=None, **kwargs):
                op = getattr(bm, name)
                ref = getattr(np, name)
                options = {}
                for k, v in kwargs.items():
                    if isinstance(v, np.ndarray):
                        options[k] = v.astype(float).ravel().tolist()
                    else:
                        options[k] = v
                try:
                    expected = ref(x, axis=axis, **kwargs)
                except ValueError:
                    assert name in ("nanargmin", "nanargmax")
                    with np.testing.assert_raises(ValueError):
                        op(x, axis=axis, **kwargs)
                    result = None
                else:
                    actual = op(x, axis=axis, **kwargs)
                    try:
                        same(actual, expected)
                    except AssertionError as exc:
                        raise AssertionError(
                            (name, x.shape, axis, kwargs.keys())
                        ) from exc
                    result = packed(expected)
                requests.append([name, 2 if axis is None else axis, options, result])

            for axis in (None, 0, 1) if x.ndim == 2 else (None,):
                for name in REDUCTIONS:
                    check(name, axis)
                for name in ("nanstd", "nanvar"):
                    for ddof in (1, 0.5, -1, x.size):
                        check(name, axis, ddof=ddof)
                if x.size < 2000:
                    where = np.arange(x.size).reshape(x.shape) % 4 != 1
                    for name in ("nansum", "nanprod", "nanmin", "nanmax"):
                        check(name, axis, where=where, initial=0.5)
                    check("nanmean", axis, where=where)
                    for name in ("nanvar", "nanstd"):
                        check(name, axis, where=where, ddof=1)
                        check(
                            name,
                            axis,
                            mean=np.zeros_like(np.nanmean(x, axis=axis, keepdims=True)),
                        )
            for name in SCANS:
                check(name)
                if x.ndim == 2:
                    check(name, 1)
                    same(getattr(bm, name)(x, axis=0), getattr(np, name)(x, axis=0))
            assert before == x.tobytes()
            replay.append([packed(x), cols, requests])
        for x in extrema_inputs():
            before = x.tobytes()
            requests = []
            for name in ("nanmin", "nanmax"):
                for options in ({}, {"initial": 0.25}):
                    ref = getattr(np, name)(x, **options)
                    same(getattr(bm, name)(x, **options), ref)
                    requests.append([name, 2, options, packed(ref)])
            assert x.tobytes() == before
            replay.append([packed(x), x.size, requests])
    return replay


def check_api(raw):
    rng = np.random.default_rng(78)
    a = rng.normal(size=(5, 3, 19, 7))
    a.ravel()[1::4] = np.nan
    x = a[:, :, ::-1]
    before = x.tobytes()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for name in REDUCTIONS + SCANS:
            op, ref = getattr(bm, name), getattr(np, name)
            simple = name in SCANS or name in ("nanargmin", "nanargmax")
            for axis in (
                (None, 0, 1, -1)
                if simple
                else (None, 0, 1, -1, (), (0, 1), (0, 3), (2, 0), (0, 2, 3))
            ):
                for keep in (False, True):
                    kw = dict(axis=axis)
                    if name not in SCANS:
                        kw["keepdims"] = keep
                    if keep and not simple:
                        kw["where"] = np.array(
                            [True, False, True, True, False, True, True]
                        )
                        if name in ("nanmin", "nanmax", "nanprod", "nansum"):
                            kw["initial"] = 1.25
                    try:
                        expected = ref(np.ascontiguousarray(x), **kw)
                    except ValueError:
                        with np.testing.assert_raises(ValueError):
                            op(x, **kw)
                        continue
                    out = np.empty(expected.shape, expected.dtype)
                    assert op(x, out=out, **kw) is out
                    same(out, expected)
            same(op(np.array(3.0)), ref(np.array(3.0)))
        for axis in (-1, (1, 3)):
            avg = np.nanmean(a, axis=axis, keepdims=True)
            for name in ("nanstd", "nanvar"):
                kw = dict(axis=axis, mean=avg, correction=0.5)
                same(getattr(bm, name)(a, **kw), getattr(np, name)(a, **kw))
    assert before == x.tobytes()
    for name in ("nanmean", "nanmin", "nanmax", "nanvar", "nanstd"):
        with np.testing.assert_warns(RuntimeWarning):
            assert np.isnan(getattr(bm, name)(np.array([np.nan])))
    with np.testing.assert_warns(RuntimeWarning):
        assert np.isnan(bm.nanvar([1.0, np.nan], ddof=1))
    out = np.array([1.0, np.nan, 3.0, 2.0])
    assert bm.nancumsum(out, out=out) is out
    same(out, [1.0, 1.0, 4.0, 6.0])
    assert bm.nanvar([1e308, 1e308], mean=1e308) == 0.0
    guard = np.array([3, 7], dtype=np.intp)
    for bad in (
        lambda: bm.nanargmin([[np.nan, 1.0], [np.nan, np.nan]], axis=1, out=guard),
        lambda: bm.nanargmax([1.0, 2.0], out=np.empty((), dtype=float)),
        lambda: bm.nanargmin(a, axis=(1, 2)),
        lambda: bm.nanstd(a, ddof=1, correction=1),
        lambda: bm.nanmean(a, where=np.ones(2)),
        lambda: bm.nanmin(a, where=False),
        lambda: bm.nanvar(a, axis=(1, -3)),
        lambda: bm.nansum([], axis=0),
        lambda: bm.nanprod([2.0], dtype=np.float32),
        lambda: bm.nanvar([1.0, 2.0], mean=np.inf),
        lambda: bm.nanvar([1.0, np.inf], mean=1.0, ddof=3),
        lambda: bm.nanvar([1.0, 2.0], mean=[1.0, 2.0]),
        lambda: bm.nancumsum([1e308, 1e308]),
        lambda: bm.nancumprod([1e308, 2.0]),
    ):
        with np.testing.assert_raises((ValueError, TypeError)):
            bad()
    np.testing.assert_array_equal(guard, [3, 7])
    for name in REDUCTIONS + SCANS:
        for v in (np.inf, -np.inf):
            x = np.ones(65)
            x[3] = np.nan
            x[22] = v
            with np.testing.assert_raises(ValueError):
                getattr(bm, name)(x)
    # A signaling NaN beside a valid value must never hide it. A fused
    # hardware min/max can otherwise turn that pair into another NaN.
    x = np.full(4097, 0x7FF0000000000001, dtype=np.uint64).view(np.float64)
    x[:2] = [-1.0, 1.0]
    for name, sign in (("nanmin", -1.0), ("nanmax", 1.0)):
        op = getattr(bm, name)
        for i in (15, 511, 512, 639, 640, 4095, 4096):
            y = x.copy()
            y[i] = 2 * sign
            assert op(y) == 2 * sign
            y[i] = -sign * np.inf
            with np.testing.assert_raises(ValueError):
                op(y)
        for sign_zero in (-0.0, 0.0):
            y = np.full(2049, sign_zero)
            y[-1] = -sign_zero
            assert np.signbit(op(y)) == (sign < 0)
    assert (
        raw.nan_reduce([1.0, 2.0], 1, 2, 0, 0.0, dict(length=2, capacity=2))["status"]
        == -1
    )
    assert (
        raw.nan_reduce_ex(
            [1.0, 2.0],
            [1.0, 3.0],
            [0.0],
            1,
            2,
            0,
            0.0,
            0,
            0.0,
            4,
            dict(length=1, capacity=1),
        )["status"]
        == -3
    )
