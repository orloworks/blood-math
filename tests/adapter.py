"""Require exact agreement between the compact and generated Blood adapters."""

from concurrent.futures import ThreadPoolExecutor
import inspect
import os
import pickle
from pathlib import Path
from unittest.mock import patch

import numpy as np
import blood_math as bm
from exp_reference import exp_reference

fast = bm._fast
assert fast is not None, "Compiled adapter missing"
assert Path(fast.__file__).parent == Path(bm.__file__).parent / "_bridge"
bridge = bm._core._bridge(bm.library_path())
assert len(bridge._fast) == len(bridge._ops)


def outcome(fn, *args, **kwargs):
    try:
        value = fn(*args, **kwargs)
    except (ValueError, TypeError) as error:
        return type(error), str(error)
    result = np.asarray(value)
    for arg in args:
        if isinstance(arg, np.ndarray):
            assert not np.shares_memory(arg, result)
    return type(value), result.dtype, result.shape, result.tobytes()


checks = 0


def compare(fn, *args, **kwargs):
    global checks
    with patch.object(bm, "_fast", None), patch.object(bridge, "_fast", {}):
        expected = outcome(inspect.unwrap(fn), *args, **kwargs)
    actual = outcome(fn, *args, **kwargs)
    assert actual == expected, (fn.__name__, np.shape(args[0]), kwargs)
    checks += 1


rng = np.random.default_rng(651)
coeffs = np.array([0.2, -1.3, 0.0, 1.0])
for shape in [(), (1,), (7,), (128,), (1, 8), (5, 3), (4097,)]:
    x = rng.normal(size=shape)
    x.flat[0] = -0.0
    x.flags.writeable = False
    snapshot = x.tobytes()
    for name in (
        "negative",
        "logical_not",
        "exp",
        "sum",
        "var",
        "std",
        "ptp",
        "min",
        "max",
        "argmin",
        "argmax",
        "any",
        "all",
        "count_nonzero",
        "nansum",
        "nanmean",
        "nanvar",
        "nanstd",
        "nanmin",
        "nanmax",
        "nanargmin",
        "nanargmax",
        "nanprod",
        "nancumsum",
        "nancumprod",
        "sort",
        "cumsum",
        "cumprod",
    ):
        compare(getattr(bm, name), x)
    for name in ("add", "less_equal", "multiply", "logical_and"):
        compare(getattr(bm, name), x, x)
    for profile in ("apple-arm64", "glibc-x86_64", "portable"):
        compare(bm.exp, x, profile=profile)
    compare(bm.polyval, coeffs, x)
    for fn in (bm.sum, bm.mean, bm.var, bm.std):
        compare(fn, x, method="stable")
        compare(fn, x, keepdims=True)
    compare(bm.sum, x, method="unknown")
    compare(bm.std, x, ddof=1)
    if x.ndim:
        compare(bm.sum, x, axis=0)
        compare(bm.cumsum, x, axis=-1)
    assert x.tobytes() == snapshot

# Unsupported layouts, subclasses and invalid values keep existing semantics.
x = np.arange(12.0)
unaligned = np.ndarray((4,), dtype=float, buffer=bytearray(33), offset=1)
unaligned[:] = x[:4]
for other in (
    x[::2],
    x[::-1],
    x.astype(">f8"),
    x.astype(np.float32),
    x.astype(int),
    x.tolist(),
    x.view(np.recarray),
    x.reshape(2, 2, 3),
    x[:0],
    unaligned,
    np.array([True]),
):
    assert fast.unary(other, 0) is NotImplemented
    compare(bm.negative, other)
    compare(bm.exp, other)
    compare(bm.sum, other)
compare(bm.add, x, x[:1])
compare(bm.add, x, x[:2])
compare(bm.add, x, x.reshape(3, 4))
compare(bm.polyval, x.reshape(3, 4), x)
compare(bm.var, x, ddof=False)
missing = np.array([np.nan, 42.0, np.nan, -1.0, 42.0])
for fn in (
    bm.nanargmin,
    bm.nanargmax,
    bm.nanmin,
    bm.nanmax,
    bm.nansum,
    bm.nanmean,
    bm.nanvar,
    bm.nanstd,
    bm.nanprod,
    bm.nancumsum,
    bm.nancumprod,
):
    compare(fn, missing)
    compare(fn, missing[::-1])
    compare(fn, missing.astype(np.float32))
    compare(fn, missing, axis=0)
    compare(fn, a=missing)

for v in (np.nan, np.inf, -np.inf):
    bad = np.array([v, 0.0, 1.0])
    for f in (bm.sum, bm.std, bm.exp, bm.sort, bm.cumsum, bm.count_nonzero):
        compare(f, bad)
    compare(bm.add, bad, bad)
    compare(bm.polyval, coeffs, bad)
compare(bm.sqrt, -x)
compare(bm.divide, x, x * 0.0)

# A compiled positional shortcut must retain the original public API.
for name in ("exp", "add", "cumsum", "cumprod", "count_nonzero"):
    fn = getattr(bm, name)
    original = inspect.unwrap(fn)
    assert original is not fn and fn.__name__ == name
    assert inspect.signature(fn) == inspect.signature(original)
    assert pickle.loads(pickle.dumps(fn)) is fn
    compare(fn)
    compare(fn, x, invalid=True)
    if name == "add":
        compare(fn, a=x, b=x)
        compare(fn, x, b=x[:1])
    else:
        compare(fn, x=x)
        compare(fn, x, 0)
        if name != "exp":
            compare(fn, x.reshape(3, 4), axis=1)
compare(bm.exp, x, profile="invalid")
compare(bm.count_nonzero, x, keepdims=True)
compare(bm.exp, x, profile=["auto"])
compare(bm.exp, x, x=x)

# Exercise SIMD groups, missed blocks and scalar tails in installed wheels.
for n in (15, 16, 17, 31, 32, 33, 2047, 2048, 2049, 4096, 4099, 65539):
    a = rng.normal(size=n)
    b = rng.normal(size=n)
    a[::7] = b[::7] = -0.0
    np.testing.assert_array_equal(
        bm.add(a, b).view(np.uint64), np.add(a, b).view(np.uint64)
    )
    for row in (a, np.abs(a), -np.abs(a), np.sort(a), np.zeros(n), a + 1e10):
        assert bm.ptp(row).tobytes() == np.ptp(row).tobytes()
    dst = np.full(n, -3.0)
    for at in (0, n // 2, n - 1):
        for v in (np.nan, -np.inf, np.inf, 1e308):
            a[at] = v
            b[at] = 1e308
            with np.testing.assert_raises(ValueError):
                bm.add(a, b, out=dst)
            assert np.all(dst == -3.0)
            if not np.isfinite(v):
                with np.testing.assert_raises(ValueError):
                    bm.ptp(a)
        a[at] = b[at] = 0.0
rows = rng.normal(size=(5, 8195))
rows[:, :2] = [-1.0, 1.0]
rows[:, -1] = np.arange(5) + 10.0
assert bm.ptp(rows, axis=1).tobytes() == np.ptp(rows, axis=1).tobytes()
print("Addition and range passed bitwise, failure and block boundary checks")

# A caller-provided output is written only after a successful operation.
# Exercise both sides of the stack limit and partial or exact input overlap.
for n in (1, 8, 255, 256, 257, 4097):
    for portable in (False, True):
        with patch.object(bm, "_fast", None if portable else fast):
            exp = inspect.unwrap(bm.exp) if portable else bm.exp
            add = inspect.unwrap(bm.add) if portable else bm.add
            src = np.linspace(-0.25, 0.25, n + 1)
            target = src[1:]
            expected = exp_reference(src[:-1])
            assert exp(src[:-1]).tobytes() == expected.tobytes()
            assert exp(src[:-1], out=target) is target
            assert expected.tobytes() == target.tobytes()
            expected = np.add(target, target)
            assert add(target, target, target) is target
            assert target.tobytes() == expected.tobytes()
            assert add(target, [1], out=target) is target
            assert target.tobytes() == (expected + 1).tobytes()
            bad = np.ones(n)
            bad[-1] = np.nan
            for fn, args in [(exp, (bad,)), (add, (target, bad))]:
                snapshot = target.tobytes()
                with np.testing.assert_raises(ValueError):
                    fn(*args, out=target)
                assert target.tobytes() == snapshot

readonly = np.empty_like(x)
readonly.flags.writeable = False
for invalid in (
    readonly,
    x[:-1],
    x[::-1],
    x.astype(">f8"),
    x.astype("f4"),
    x.view(np.recarray),
    x.reshape(3, 4),
    unaligned,
    True,
):
    with np.testing.assert_raises(ValueError):
        bm.exp(x, out=invalid)
    with np.testing.assert_raises(ValueError):
        bm.add(x, x, out=invalid)
for shape in ((), (2, 3)):
    src = np.ones(shape)
    dest = np.empty(shape)
    assert bm.exp(src, dest) is dest and dest.tobytes() == exp_reference(src).tobytes()
    assert bm.add(src, src, out=dest) is dest and np.all(dest == 2)
dest = np.empty_like(x)
assert bm.exp(x, out=dest, profile="glibc-x86_64") is dest
assert dest.tobytes() == bm.exp(x, profile="glibc-x86_64").tobytes()
assert fast.exp(x, dest) is dest and fast.add(x, x, out=dest) is dest
assert fast.exp(x, readonly) is NotImplemented
assert fast.exp(np.ones(257), np.empty(257)) is NotImplemented
with np.testing.assert_raises(TypeError):
    bm.exp(x, dest, out=dest)
with np.testing.assert_raises(TypeError):
    bm.add(x, out=dest)
print("Reusable outputs passed shape, ownership, overlap, error and fallback checks")

# A different library selection must not silently reuse the old image.
with patch.dict(os.environ, BLOOD_MATH_LIBRARY=str(bm.library_path()) + ".missing"):
    assert fast.reduce(x, 0) is NotImplemented
    assert fast.exp(x) is NotImplemented
    try:
        bm.exp(x)
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("Wrapped call ignored a library change")
    try:
        bm.sum(x)
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("Dynamic library override ignored")
assert fast.reduce(x, 0) == 66
assert bm.exp(x).tobytes() == exp_reference(x).tobytes()

# Exercise calls that release the GIL, simultaneous calls and ownership.
large = rng.normal(size=64000)
with ThreadPoolExecutor(max_workers=4) as pool:
    outputs = list(pool.map(bm.cumsum, [large] * 24))
expected = np.cumsum(large).tobytes()
assert all(y.tobytes() == expected and y.flags.owndata for y in outputs)
outputs[0][0] = 0
assert outputs[1].tobytes() == expected
print(f"{checks} adapter comparisons passed, plus 24 concurrent independent outputs")
