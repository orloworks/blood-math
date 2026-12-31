# Blood Math 0.1 alpha

Numerical inputs must be nonempty and finite, except that the order statistics
and NaN-aware operations below accept NaNs in the data. Native slices and Wasm
arrays hold float64 numbers in row-major order. Pass lengths in elements.
Python accepts real integer and floating arrays and converts them to
contiguous float64. Integer conversion may round values above 2^53.
The JS adapter accepts number arrays, Float64Array and live handles from
`math.raw.prepare(x)`. Dispose of a handle with `handle.dispose()`.

## High-level operations

Use `import blood_math as bm` in Python. In JS use the object returned by
`createMath(module)`. JS methods return flat Float64Array values unless
otherwise indicated. See [the declarations](js/index.d.mts) for all signatures.

| Python | JavaScript | Meaning |
| --- | --- | --- |
| `bm.exp(x)`, etc. | `math.unary("exp", x)` | Apply a unary function to each value |
| `bm.add(x, y)`, etc. | `math.binary("add", x, y, xcols, ycols)` | Broadcast either singleton dimension |
| `bm.polyval(coeffs, x)` | `math.polyval(coeffs, x)` | Evaluate a polynomial at every element, highest degree first |
| `bm.count_nonzero(x, axis=1)` | `math.reduce("count_nonzero", x, cols, 1)` | Count nonzero values in each row |
| `bm.clip(x, lo, hi)` | `math.clip(x, lo, hi)` | Clamp to ordered finite endpoints |
| `bm.quantile(x, [0.1, 0.9], axis=1)` | `math.quantile(x, [0.1, 0.9], cols, 1)` | Row-wise quantiles in probability order |
| `bm.nanmedian(x, axis=0)` | `math.nanmedian(x, cols, 0)` | Median of each column after dropping NaNs |
| `bm.mean(x, axis=0)`, etc. | `math.reduce("mean", x, cols, 0)` | Reduce down each column |
| `bm.softmax(x, axis=-1)` | `math.softmax(x, cols, 1)` | Max-shifted softmax along each row |
| `bm.transpose(x)` | `math.transpose(x, cols)` | Swap rows and columns |
| `bm.dot(a, b)` | `math.dot(a, b)` | Vector inner product, returns a scalar |
| `bm.matmul(a, b)` | `math.matmul(a, b, inner)` | Multiply m × inner by inner × n |
| `bm.gram(x)` | `math.gram(x, cols)` | XᵀX |
| `bm.covariance(x, ddof=1)` | `math.covariance(x, cols, 1)` | Feature covariance with observations in rows |
| `bm.distances(a, b, squared=False)` | `math.distances(a, b, cols, false)` | Pairwise Euclidean distances between rows |
| `bm.fit_scaler(x)` | `math.fitScaler(x, cols)` | Means and effective scales, tuple in Python, named fields in JS |
| `bm.fit_ridge(x, y, alpha=1)` | `math.fitRidge(x, y, cols, 1)` | Fit a standardized Ridge model |
| `model.predict(x)` | `math.predict(x, model)` | One prediction per row |

The first twelve unary operation codes in order from 0 are `abs`, `sqrt`, `exp`, `log`,
`log1p`, `expm1`, `sin`, `cos`, `tanh`, `square`, `negative` and `sigmoid`.
The first seven binary codes are `add`, `subtract`, `multiply`, `divide`, `minimum`,
`maximum` and `power`. JS defaults to treating each operand as a row.
Represent a scalar by a one-element array and a column by specifying one column.

The first ten reduction codes are `sum`, `mean`, `var`, `std`, `min`, `max`, `argmin`,
`argmax`, `norm` and `logsumexp`. In Python use `bm.linalg.norm` for the
Euclidean or Frobenius norm. Python reductions accept `axis=None` for all
values, negative axes and `keepdims=True`. Python returns the first index of
a tied extremum as an integer. JS and the ABI return indices as doubles.
Use axis 0 for columns, 1 for rows, 2 for the full input. JS reductions
default to axis 2. For variance and standard deviation pass an integer
`ddof` from zero to one less than the number of observations. The default
is zero. In JS this is argument five of `reduce`.

For `polyval`, pass a nonempty vector of coefficients. For example,
`bm.polyval([2, -3, 1], x)` computes 2x² − 3x + 1. A one-element vector
gives a constant. Python preserves the shape of x. The native symbol
`bm_polyval` takes the coefficient slice before the input and output slices.
All coefficients, inputs and results must be finite.

## NaN-aware reductions and scans

These functions accept nonempty real arrays, including NaNs. They compute
in float64. The default axis reduces the entire input. Cumulative calls
flatten first when the axis is omitted. Other operations, including the
ordinary reductions, retain their existing finite-input checks.

```python
x = np.array([[np.nan, 2., 4.], [7., np.nan, 7.]])
bm.nanmean(x, axis=1)                   # [3., 7.]
bm.nanvar(x, axis=1, ddof=1)            # [2., 0.]
bm.nanargmax(x, axis=1)                 # [2, 0]
bm.nancumsum(x, axis=1)                 # [[0., 2., 6.], [7., 7., 14.]]
bm.nansum(x, where=[[True, True, False]])  # 9.
```

| Python name and raw code | Result for an all-NaN slice without an initial value |
| --- | --- |
| `nansum` (0), `nanprod` (8) | 0 and 1, respectively |
| `nanmean` (1) | NaN and a Python RuntimeWarning |
| `nanvar` (2), `nanstd` (3) | NaN and a Python RuntimeWarning when the number of valid observations minus ddof is nonpositive |
| `nanmin` (4), `nanmax` (5) | NaN and a Python RuntimeWarning |
| `nanargmin` (6), `nanargmax` (7) | ValueError in Python, RangeError in JS and status −3 in Blood |
| `nancumsum`, `nancumprod` (scan codes 6 and 7) | One output per input with each NaN replaced by 0 or 1, respectively |

Python accepts negative axes, `out` and n-dimensional inputs. Reductions
accept `keepdims`. Index operations and scans take a single axis. Other
reductions accept tuples of distinct axes and a broadcastable boolean
`where` mask. Sum, product, min and max accept a finite scalar `initial`.
Min and max require it when filtering by a mask. The optional `dtype` on
sum, product, mean, variance, standard deviation and scans is float64 only.
Index results use `np.intp` and refer to the first matching position in the
original slice. Supply a writable, aligned C-contiguous output of the exact
result shape and dtype. The adapter computes the result before copying it.

Variance and standard deviation use the count of selected, non-NaN values
in each group. They accept finite real `ddof`, including fractional values,
or `correction` with the default ddof. Supply an optional `mean` broadcastable
to the result shape with reduced dimensions retained. An all-missing slice
with negative ddof gives zero. Infinities in selected data and arithmetic
overflow are outside the supported range. Min and max prefer negative and
positive zero, respectively, when both signs tie. NumPy builds can disagree
on the sign of such a zero. NaN payloads and warning counts are unspecified.

In JS, use `math.reduce("nanmean", x, cols, axis)` or
`math.nanReduce("nanstd", x, cols, axis, { ddof: 1, mean })`.
The latter also accepts `where` and `initial`. Pass a flattened 0/1 mask
matching the input and one mean per group. Use `math.nancumsum(x, width)`
and `math.nancumprod(x, width)` for scans. Omitting width scans the entire
array. All JS results, including indices, are Float64Arrays.

`bm_nan_reduce` takes data, columns, axis, operation and float64 ddof.
Use axis 0 for columns, 1 for rows, 2 for all data. Output capacity is the
number of groups. `bm_nan_reduce_ex` takes additional mask, mean, block
width, initial and flag arguments in [contract order](dense.json). Set
bits 0, 1 and 2 to enable the initial value, supplied means and mask,
respectively. The adapters use a one-element placeholder for disabled
buffers. Use width zero for normal reductions. For folded, disjoint Python
axes, a nonzero width sets how many contiguous observations enter each
pairwise sum. It must divide the group length.

## Quantiles, percentiles and medians

All six functions run in Blood on native and Wasm. Python accepts nonempty
real arrays of any rank, reduces all dimensions by default and supports a
single axis, a tuple of distinct axes, negative axes and `keepdims=True`.
Pass a scalar or a nonempty array of probabilities. The output starts with
the probability dimensions, followed by the unreduced dimensions. Percentiles
use percentages from 0 to 100. Quantiles use probabilities from 0 to 1.

```python
x = np.array([[1., 9., 5.], [4., 6., np.nan]])
bm.nanquantile(x, [0.25, 0.75], axis=1)  # [[3., 4.5], [7., 5.5]]
bm.median(x, axis=1)                      # [5., nan]
bm.quantile(x[0], 0.5, method="inverted_cdf", weights=[1., 4., 1.])  # 9.
```

`quantile`, `percentile` and `median` propagate a NaN within the affected
slice. `nanquantile`, `nanpercentile` and `nanmedian` skip it and its weight.
An all-NaN slice produces NaN and the Python nan-prefixed calls issue a
RuntimeWarning. Infinities are rejected. Python converts inputs to float64
and accepts a writable, aligned C-contiguous float64 `out` with the exact
shape. Results are computed before writing to it. The default preserves
inputs even if `overwrite_input=True` grants permission to change them.

In JS use `math.quantile(x, q, cols, axis, method, weights)`, with the same
signature for the three other probability-based functions. The two median
functions take `(x, cols, axis)`. A scalar probability still returns a
Float64Array. The default column count is the input length. Axes 0, 1 and
2 reduce each column, each row or the whole input, respectively. Axis 2
is the default. Results are contiguous by probability, then by group.

The low-level `bm_quantile` accepts one scalar probability over all inputs.
`bm_quantiles` and `bm_weighted_quantiles` accept a probability vector and
produce one value per probability per group. Use flag bit 0 for percent
units and bit 1 to omit NaNs. For the unweighted calls the method codes
from 0 to 12 are `linear` (default), `lower`, `higher`, `nearest`, `midpoint`,
`inverted_cdf`, `averaged_inverted_cdf`, `closest_observation`,
`interpolated_inverted_cdf`, `hazen`, `weibull`, `median_unbiased` and
`normal_unbiased`. Code 13 implements median with a single probability 0.5.

Weights require `method="inverted_cdf"`. Use finite nonnegative weights with
a positive finite sum for each retained group. Give the entire data shape or
the dimensions in the requested axis order. Single-rank selection can sort
just the values in a candidate interval. The implementation counts all
observations. It falls back to full selection if a required rank lies outside
the interval. For weights, the cutoff must be separated from both adjacent
cumulative probabilities by more than the rounding error bound. Otherwise it
uses the full stable sort.

**Numerical limits.** The reference is NumPy 2.4.6 with float64 inputs and
probabilities. Blood preserves input order among equal weighted values. NumPy
uses its default argsort, which can reorder ties differently across machines.
At a cumulative-weight boundary this can change the returned observation.
Mixed signed zeros in unweighted ties can also differ. NaN payloads are
unspecified. When subtracting two finite endpoints would overflow, linear
interpolation uses a convex combination. An overflowing even median raises
a range error. Empty inputs, other output dtypes and the old `interpolation`
keyword are outside this interface.

## Reusing a Python output

`bm.exp(x, out=None, *, profile="auto")` and `bm.add(a, b, out=None)`
accept a positional or keyword destination. Supply a writable, aligned,
C-contiguous, native-endian float64 NumPy array of the exact result shape.
The returned object is that array. Omitting it still allocates a fresh result.

```python
out = np.empty_like(x, dtype=np.float64, order="C")
bm.add(x, y, out=out)
bm.exp(out, out=out)
```

The computation finishes before writing to the destination. In-place use
and overlapping slices are supported. A failed kernel leaves the destination
unchanged. The default compiled views use bounded temporary storage for up
to 256 values. Larger arrays, other argument forms and ctypes use an owned
intermediate result. This interface does not accept NumPy ufunc tuples,
dtype conversion of the destination or `where` masks.

## Exponential profiles

`bm.exp(x)` and `math.unary("exp", x)` compute the elementwise exponential
in Blood. The inputs are converted to float64. The native and Wasm kernels
use the same tables and explicit fused operations. NumPy is only needed as
a reference for testing and for Python array storage.

| Python `profile` or JS `expProfile` | Raw unary code | Rounding behavior |
| --- | ---: | --- |
| `auto` | 2 | Select the target's profile as described below |
| `apple-arm64` | 35 | Apple Silicon, tested against NumPy 2.4.6 on M1 Pro |
| `glibc-x86_64` | 36 | Linux x86-64 with glibc 2.41 and FMA, tested against NumPy 2.4.6 on i9-13900HK |
| `portable` | 37 | Original `std.f64.exp` implementation |

The native library uses the macOS or Linux profile for those respective
build targets. Raw Wasm code 2 selects the portable algorithm. The JS adapter
selects Apple on Node darwin/arm64, glibc on Node linux/x64 and portable in
other environments, including browsers. For reproducible results across
systems, pass the profile explicitly when constructing the JS client
and as a keyword on Python calls.

```python
values = bm.exp(x, profile="glibc-x86_64")
```

```js
const math = createMath(module, { expProfile: "glibc-x86_64" });
const values = math.unary("exp", x);
math.dispose();
```

These profiles describe two specific reference implementations. Other
NumPy wheels, CPU dispatch paths, operating systems and math libraries
can differ. For instance, the two tested systems return adjacent values
for `exp(-0.9942169189453125)`. This only changes the standalone exponential.
The implementations of sigmoid, softmax, expm1 and logsumexp are unchanged.

The Linux reference wheel on the benchmark machine used NumPy's X86_V3
double exponential. On X86_V4 runners, the tests compare native and Wasm
byte for byte with X86_V3 NumPy in an isolated process. They separately
report differences against the host's default NumPy and require at most
one ULP on the test inputs. This bound applies only to the tested
inputs. Benchmarks always time the host default and count any different
bits as a mismatch.

Finite inputs below the representable output range round to zero. Nonfinite
inputs and finite inputs whose exponentials overflow return status -2.

The tables are generated from powers of two and logarithms at 90 and 120
decimal digits of precision. Run `python3 scripts/generate.py --write` to
refresh them. A normal build checks for drift. See
[the cross-platform replay procedure](benchmarks/MEASURE.md#checking-exponential-parity)
for the numerical and timing checks.

## Reduction order

The Python and JavaScript defaults for sum, mean, variance and standard
deviation use raw reduction codes 15, 16, 17 and 18 respectively.
They target the float64 [pairwise sum](https://github.com/numpy/numpy/blob/v2.4.6/numpy/_core/src/umath/loops_utils.h.src)
and [centered second pass](https://github.com/numpy/numpy/blob/v2.4.6/numpy/_core/_methods.py)
in NumPy 2.4.6. Contiguous inputs use groups of eight, a fixed addition tree
through 128 elements, then recursive splits on eight-element boundaries.
Columns with a stride greater than one accumulate in row order. Variance
sums squared deviations directly without allocating a full temporary array.

The reference is NumPy applied to the same nonempty C-contiguous float64
data. Blood Math converts inputs before reduction. Other NumPy versions,
float32 arithmetic, Fortran memory order or different iterator buffering
can change the low bits. Nonfinite inputs and results still raise errors.
Matching NumPy does not guarantee correct rounding of an exact real sum.

The original Blood and C codes 0–3 still select the earlier algorithms.
Request them with `bm.sum(x, method="stable")` or
`bm.var(x, axis=1, ddof=1, method="stable")`. In JavaScript use
`math.reduce("var", x, cols, 1, 1, "stable")`. A stable sum compensates
for lost low bits. Use this when cancellation matters, for example when
adding 1 between 1e16 and -1e16. The default returns 0 and the compensated
sum returns 1. The stable method can also help when the variance is tiny
compared to the magnitude of each observation.

In stable mode, variance and standard deviation use a shifted sum of squares
for whole arrays and contiguous rows of at least 128 elements. The shift is the median
of the first, middle and last values. The kernel uses compensated sums of
128-element blocks. When the correction would remove more than 15/16 of
the squared total or the intermediate result is nonfinite, it repeats the
calculation with the two-pass compensated algorithm. Rounding and speed
can depend on input order. Column reductions retain the strided algorithm.

## Additional experimental operations

Unary codes 12–34 are tan, arcsin, arccos, arctan, sinh, cosh, exp2,
log2, log10, cbrt, floor, ceil, trunc, rint, reciprocal, sign, positive,
degrees, radians, logical_not, arcsinh, arccosh and arctanh. Binary codes
7–20 are hypot, arctan2, copysign, logaddexp, logaddexp2, equal, not_equal,
less, less_equal, greater, greater_equal, logical_and, logical_or and
logical_xor. Reduction codes 10–14 are prod, any, all, ptp and count_nonzero.
Count results use NumPy's index-sized integer type in Python and float64
on the wire. Both signs of zero count as zero. Logical
and comparison results are boolean in Python and 0 or 1 on the wire.

- `gather(x, shape, strides, offset)` copies a view from flat storage.
  Up to 64 positive dimensions are supported. Strides count elements,
  including zero and negative strides. Python accepts a keyword dtype.
  JS accepts a fifth numeric argument. Codes 0–3 select float64, float32,
  int32 with truncation in range, or bool. Transport remains float64.
- `sort` defaults to the last axis in Python. `cumsum` and `cumprod`
  default to flattening. JS uses `sortRows(x, width)` and `scan(x, width, op)`.
  Codes 0–3 select cumulative sum, product, minimum and maximum.
- Python `cumulative_sum` and `cumulative_prod` support n-dimensional data,
  float64 accumulation, `out` and `include_initial=True`. Specify an axis for
  multidimensional data. JS `cumulativeSum` and `cumulativeProd` take
  `(x, width, includeInitial)`. In the raw scan ABI, codes 4 and 5 prepend
  a zero or one to each row. Allocate an extra element for every row.
- Python `transpose` and `permute_dims` accept an axes permutation.
  `moveaxis` and `swapaxes` resolve axes on a metadata view and copy the
  resulting layout through Blood gather. These operations return independent data.
  In JS, use `gather` with the shape and strides for a higher-rank permutation.
- Python and the corresponding JS operation selectors accept `absolute`,
  `acos`, `acosh`, `asin`, `asinh`, `atan`, `atanh`, `deg2rad`, `rad2deg`,
  `pow`, `true_divide`, `atan2`, `amin` and `amax` as aliases.
- `sample(seed, distribution, size, first, second)` starts a fresh scalar-seeded
  MT19937 sequence per call. It targets legacy NumPy RandomState. Uniform and
  randint take ordered lower and upper bounds. The integer interval is half
  open and must fit int32. Normal takes location and scale. Exponential takes
  scale as the first parameter. Pass the scale explicitly.
- `csr_matvec` and `csr_cg` (JS `csrMatvec`, `csrCg`) take data, integer column
  indices, row pointers and a vector. Supply a symmetric positive definite
  matrix for CG. It starts at zero, uses a relative residual tolerance and
  returns an error when the limit is reached.
- `linear_fit` and `linear_predict` (JS `linearFit`, `linearPredict`) use a
  coefficient vector followed by an intercept. These models do no scaling.
  Alpha zero uses SVD least squares. For positive alpha, ratio zero uses
  Ridge with an unnormalized sum of squared errors. Positive ratios through
  one use the scikit-learn ElasticNet objective with cyclic coordinate
  updates. Convergence uses maximum coefficient change relative to the
  largest coefficient. No dual-gap guarantee is provided. The fit supports
  up to 1,024 columns and 4,194,304 entries subject to SVD limits.

## Linear algebra

For input A with m rows and n columns, let k = min(m, n).

| Python in `bm.linalg` | JavaScript | Result |
| --- | --- | --- |
| `cholesky(a)` | `cholesky(a)` | Lower triangular L with LLᵀ = A |
| `solve(a, b)` | `solve(a, b)` | Square system with one or more RHS columns |
| `solve_spd(a, b)` | `solveSpd(a, b)` | Positive definite system with a vector RHS |
| `qr(a)` | `qr(a, n)` | Reduced Q (m × k), R (k × n) |
| `eigh(a)` | `eigh(a)` | Ascending eigenvalues and eigenvector columns |
| `svd(a)` | `svd(a, n)` | U (m × k), decreasing s (k), Vh (k × n) |
| `least_squares(a, y, rcond)` | `leastSquares(a, y, n, rcond)` | Minimum-norm coefficients for one response and numerical rank |

Python returns tuples for multiple results. JS returns objects with fields
`q,r`, `values,vectors`, `u,s,vh` or `solution,rank`. Python also offers
`bm.linalg.inv` by solving against an identity matrix and `bm.standardize`
by composing column fitting, subtraction and division.

Cholesky, solve_spd and eigh require exact symmetry. General solve uses
partial pivoting and detects zero pivots. Near-singularity can still produce
large forward error. Householder QR is unpivoted. The Jacobi routines use
at most 64 sweeps. Thin SVD truncates singular values at machine epsilon
times the largest. Least squares additionally discards values at or below
`rcond * s[0]`. Its default rcond is machine epsilon times max(m, n).

The smaller dimension for SVD and least squares is capped at 256 and the
design matrix at 4,194,304 values. Eigh allows order 256. QR allows k up
to 1,024 and 8,388,608 values. Square solves and Cholesky allow order 1,024.
These are algorithm bounds. Check available memory before passing large
arrays, especially in Wasm. Allocations and intermediate products may
exceed host limits. No uniform error bound is promised for extreme scales.

## Portable Ridge state

`fit_ridge` centers and scales columns using population standard deviations,
with unit scale for numerically constant columns. It fits one unweighted
target with an unpenalized intercept using Cholesky on the regularized normal
equations. Use positive finite alpha, at most 1,024 features and at most
8,388,608 design entries. Very small penalties on poorly conditioned inputs
can lose accuracy or fail to factor. Use least_squares for an unregularized
minimum-norm solve.

Python `model.to_dict()` and JavaScript `fitRidge` produce the same JSON
object. Its `format` is `blood-math/ridge/1`, `columns` is p, and `values`
packs p means, p positive scales, p coefficients and one intercept. Supply
features in their original order. Only the host object carries the version.

## Native and Wasm ABI 1

[Blood exports](bridge/exports.blood) define parameter order, types and symbols.
The generated [API snapshot](dense.json) records the discovered contract. Each
`vector` is a read-only double pointer and element count. Every numerical
entry point takes an additional writable double pointer and exact capacity.
Use the generated header for the platform. Output may not alias any input.
Check `bm_abi()` first. A return value of 1 indicates success. Discard output
on −1 (shape or capacity), −2 (numerical range), −3 (domain or failed
factorization) or −4 (nonconvergence). Check `blood_last_trap_code()`
after native calls. A Wasm trap requires a fresh instance.

Raw Wasm consumers call `__wasm_call_ctors()` once after instantiation.
The JS factory handles initialization for a compiled module. Callers who
pass an instance must initialize it themselves. The low-level adapters
`bm.Dense(bm.library_path())` and `math.raw` take an extra layout argument
with `capacity` and `length` set to the result size. Check `status` before
reading `values`. One-shot outputs are owned copies.

For multiple outputs, concatenate the results in the order in the tables.
The least squares rank occupies the last slot. `bm_train_reference` uses
general BLAS for the Gram product as a benchmark control. `bm_train` and
`bm_gram` use a symmetric blocked product when the width is divisible by four.
