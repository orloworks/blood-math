# Blood Math

[![Check](https://github.com/orloworks/blood-math/actions/workflows/check.yml/badge.svg)](https://github.com/orloworks/blood-math/actions/workflows/check.yml)

Dense float64 arrays and linear algebra in [Blood](https://github.com/anomalyco/blood).
Use the same kernels in a Blood package, a C program, Python or an import-free
WebAssembly module. The included Ridge example trains on either target and
exchanges fitted parameters as JSON.

**Experimental, 0.1.0 alpha.** This release covers nonempty real scalars,
vectors and matrices. Quantiles, NaN-aware reductions, axis permutations and
the new cumulative functions also accept higher-rank arrays in Python. The library follows a
subset of NumPy conventions. It also
includes strided gathers, CSR products, conjugate gradients, seeded
sampling and single-output linear models. General N-dimensional
array operations, complex dtypes and Python fallback remain unsupported.
See the [API and numerical limits](API.md) before using it with real data.

In [two 200-case comparisons with NumPy 2.4.6](benchmarks/arrays), all
outputs matched their named NumPy calls bit for bit. In 196 cases the
Python API was faster on both machines in every run. Against the
fastest tested NumPy alternatives, 163 cases were consistently faster
with identical results. The four direct misses were Mac additions.

In a separate [quantile benchmark](benchmarks/quantiles), all 128 cases
ran faster on both machines across two sweeps. Each timed output matched
NumPy bit for bit. Stress tests found differences at weighted cutoffs with
ties. The benchmark reports these separately.

For [eleven NaN-aware operations](benchmarks/nan), Blood Math won 459 of
462 cases in every run. All 3,696 native and Wasm comparisons matched
NumPy bit for bit. The three remaining cases were nanmin and nanmax at
1,048,579 elements, where either library can win.

Run the [NumPy inventory and order-statistic checks](benchmarks/MEASURE.md#quantiles-and-numpy-inventory)
to see which public names have a tested example. See the [numerical limits](API.md#quantiles-percentiles-and-medians).

For kernel development, see [Writing fast numerical kernels in Blood](PERFORMANCE.md)
and its [pre-merge checklist](PERFORMANCE.md#before-merging-a-kernel).

## What works

| Area | Operations |
| --- | --- |
| Arrays | Scalar, row and column broadcasting, arithmetic, comparisons by minimum and maximum, powers, polynomial evaluation, transpose, clipping |
| Transforms | Exponential, logarithm, log1p, expm1, sine, cosine, tanh, sigmoid, softmax |
| Reductions | Sum, mean, variance and standard deviation in NumPy or stable order, norm, extrema, first extremum indices, nonzero counts, peak-to-peak range, log-sum-exp |
| [NaN-aware operations](API.md#nan-aware-reductions-and-scans) | Sum, product, mean, variance, standard deviation, min, max, first extremum indices and cumulative sum and product |
| [Order statistics](API.md#quantiles-percentiles-and-medians) | Quantile, percentile, median and their NaN-skipping forms, all 13 quantile methods, weights for inverted CDF |
| Scans and layout | Cumulative sum and product with optional initial identity, axis permutations and strided gathers |
| Matrix operations | Dot product, matrix multiplication, Gram matrix, covariance, pairwise Euclidean distances |
| Linear algebra | Pivoted solve, Cholesky, reduced QR, symmetric eigenpairs, thin SVD, minimum-norm least squares |
| Example model | Column standardization and single-output Ridge regression with a positive penalty |

The [Blood library](bmath) has no FFI or capability requirements. It uses
the [portable BLAS provider](blas) from upstream Blood. A separate [bridge](bridge)
exports 35 numerical functions plus a version probe. [Blood Bridge](https://github.com/orloworks/blood-bridge)
discovers the input types and output layouts in [the exported functions](bridge/exports.blood).
The build compares them with the [API snapshot](dense.json) and checks
both target headers before installing the generated adapters.

## Use from Blood

Run this in the consuming package to install the tested revision.
Blood resolves the BLAS dependency from the same commit.

```sh
blood pkg add github:orloworks/blood-math@75568a7899f66b22c0f8fb1e57fb6e6647bfc4e1 --path=bmath --name=bmath
```

After switching between compiler versions, run `blood pkg fetch` if the
compiler reports a missing provenance receipt for a locked dependency.

For example, solve a rank-deficient system with two identical columns.
Use your package's namespace in place of `demo`.

```blood
namespace demo

test "minimum norm coefficients from a rank deficient design" {
    let design: [f64;4] = [1.0,1.0,2.0,2.0]
    let y: [f64;2] = [2.0,4.0]
    let result: [f64;3] = [0.0;3]
    assert bmath.least_squares(design,y,2,1e-12,mut result) == 1
    assert result[2] == 1.0
    assert std.f64.abs(result[0]-1.0) < 1e-12
    assert std.f64.abs(result[1]-1.0) < 1e-12
}
```

For local development, the [consumer script](scripts/consumer.sh) shows
how to use the pure Blood packages in a workspace without the C bridge.

## Install from a build

Download a matching artifact from [Check](https://github.com/orloworks/blood-math/actions/workflows/check.yml)
or build locally. A build produces a platform wheel, a native archive with
a C header, a portable npm tarball and SHA256SUMS. Install the platform wheel
for its CPython version, OS and architecture. No registry installation is required.

From the directory containing those packages, run whichever commands apply.

```sh
shasum -a 256 -c SHA256SUMS
python3 -m pip install ./blood_math-*.whl
npm install ./orloworks-blood-math-*.tgz
```

### Python

The wheel needs NumPy for array storage and conversion. All numerical
kernels run in the included native library. The Python wheel includes a
CPython adapter generated by Blood Bridge for aligned, C-contiguous,
native-endian float64 arrays. [Array views](array_views.json) specify shapes
and derived arguments for the shortcuts.
It calls the same checked Blood exports for unary operations, equal-shape
binary operations, default whole-array reductions, flat scans, last-axis
sorting, scalar quantiles, medians and polynomial evaluation. Other layouts and argument forms use
the ordinary generated methods. Set `BLOOD_BRIDGE_DISABLE_FAST=1` before
import to use ctypes across packages, or `BLOOD_MATH_DISABLE_FAST=1`
to disable acceleration in Blood Math alone.

For repeated calls on small arrays, `bm.exp(x, out=dest)` and
`bm.add(x, y, out=dest)` can [reuse a float64 destination](API.md#reusing-a-python-output).
The default compiled path avoids allocating a result array through 256 elements.

**Exponential rounding.** The source build targets the NumPy 2.4.6
float64 results measured on Apple Silicon and glibc x86-64. Some results
differ by one bit between these systems. Use the same
[exp profile](API.md#exponential-profiles) on both sides when exchanging
results with Wasm. For example, `bm.exp(x, profile="apple-arm64")` matches
`createMath(module, { expProfile: "apple-arm64" }).unary("exp", x)`.

**Reduction order changed in the source build.** Python and JavaScript
`sum`, `mean`, `var` and `std` now target NumPy 2.4.6 on C-contiguous
float64 data. For severe cancellation or a large common offset, use
`method="stable"` to retain the previous algorithms. For example,
`bm.sum([1e16, 1, -1e16])` returns 0, matching NumPy, while
`bm.sum([1e16, 1, -1e16], method="stable")` returns 1.
[Reduction semantics and raw operation codes](API.md#reduction-order)
describe the tradeoff for both targets.

```python
import json
from pathlib import Path
import blood_math as bm

X = [[1., 2.], [3., 2.], [5., 2.]]
y = [2., 6., 10.]
print(bm.mean(X, axis=0))                # [3. 2.]
print(bm.linalg.least_squares(X, y))     # coefficients and rank

model = bm.fit_ridge(X, y, alpha=1.)
print(model.predict([[0., 2.], [6., 2.]]))  # [1.5, 10.5] within rounding
Path("model.json").write_text(json.dumps(model.to_dict()))
```

### JavaScript and TypeScript

Run as an ES module in Node. Use a precompiled WebAssembly.Module directly
in other hosts. JavaScript matrices are flat row-major vectors.

```js
import { readFileSync } from "node:fs";
import { createMath } from "@orloworks/blood-math";

const bytes = readFileSync(new URL(import.meta.resolve("@orloworks/blood-math/wasm")));
const math = createMath(new WebAssembly.Module(bytes));
const X = [1, 2, 3, 2, 5, 2];
const model = math.fitRidge(X, [2, 6, 10], 2, 1);
console.log(math.predict([0, 2, 6, 2], model));  // approximately [1.5, 10.5]
console.log(math.svd(X, 2).s);
math.dispose();
```

To reuse the Python fit, replace the call to `fitRidge` with
`JSON.parse(readFileSync("model.json", "utf8"))`. In the other direction,
load the parsed JSON with `bm.RidgeModel.from_dict(state)`.

### C

The [standalone C example](examples/example.c) links directly to the native
library. Keep the matching header, check `bm_abi() == 1`, supply separate
buffers, and check the return code and trap record before using a result.

## Build and test

Use macOS arm64 or Linux x86-64, Python 3.13, Node 24+, TypeScript 5.9
(`tsc` on PATH), a C compiler, and Clang/LLD 19 with wasm32 support.
Set `BLOOD_WASM_LD` to an absolute wasm-ld path if needed. Run from the
checkout root.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export BLOOD="$(scripts/compiler.sh 0.0.26)"
scripts/build.sh
scripts/consumer.sh
scripts/check.sh
```

The compiler helper verifies a pinned release and leaves your system
default alone. The build verifies the Blood Bridge source archive in
`vendor/`. Set `BLOOD_BRIDGE_SRC` to test a local Bridge checkout.
The output directory defaults to `build/`. Use the same `OUT` when building
and testing alternate compiler versions. Source checkouts need the build
step to generate both adapters and compile the CPython extension. A C
compiler and matching Python development headers are required.

The suite exercises 1,754 cases on each target, including decomposition
reconstruction and orthogonality, plus 150 scaler and Ridge scenarios against
scikit-learn. It repeats the numerical checks after installing the wheel and
npm package in a temporary directory. CI targets Blood 0.0.25 and 0.0.26.
The [benchmark](benchmarks) includes timings where scikit-learn wins as
well as workloads where Blood wins.

See the [performance methodology](benchmarks/MEASURE.md) for the general
array benchmarks, the broader NumPy comparison and separate application
tests.

## Contributing

Add numerical code and a focused Blood test in `bmath/`. For a new exported
kernel, add a wrapper in `bridge/exports.blood` and describe its output
with a `/// @bridge` hint. Run `python3 scripts/generate.py --write` to
refresh `dense.json`, then add Python and typed JS coverage. Include independent reference values or an
invariant, bad-input behavior and both target results. For accuracy issues,
include a small input, compiler version, platform and expected tolerance.

Licensed under MIT. See [NOTICE](NOTICE) for upstream components.
