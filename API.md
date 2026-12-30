# Blood Math 0.1 alpha

All numerical inputs are nonempty and finite. Native slices and Wasm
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
| `bm.clip(x, lo, hi)` | `math.clip(x, lo, hi)` | Clamp to ordered finite endpoints |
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

Unary operation codes in order from 0 are `abs`, `sqrt`, `exp`, `log`,
`log1p`, `expm1`, `sin`, `cos`, `tanh`, `square`, `negative` and `sigmoid`.
Binary codes are `add`, `subtract`, `multiply`, `divide`, `minimum`,
`maximum` and `power`. JS defaults to treating each operand as a row.
Represent a scalar by a one-element array and a column by specifying one column.

Reduction codes are `sum`, `mean`, `var`, `std`, `min`, `max`, `argmin`,
`argmax`, `norm` and `logsumexp`. In Python use `bm.linalg.norm` for the
Euclidean or Frobenius norm. Python reductions accept `axis=None` for all
values, negative axes and `keepdims=True`. Python returns the first index of
a tied extremum as an integer. JS and the ABI return indices as doubles.
Use axis 0 for columns, 1 for rows, 2 for the full input. JS reductions
default to axis 2. For variance and standard deviation pass an integer
`ddof` from zero to one less than the number of observations. The default
is zero. In JS this is argument five of `reduce`.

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

[dense.json](dense.json) defines parameter order, types and symbols. Each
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
