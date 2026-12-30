# Blood Math

[![Check](https://github.com/orloworks/blood-math/actions/workflows/check.yml/badge.svg)](https://github.com/orloworks/blood-math/actions/workflows/check.yml)

Dense float64 arrays and linear algebra in [Blood](https://github.com/anomalyco/blood).
Use the same kernels in a Blood package, a C program, Python or an import-free
WebAssembly module. The included Ridge example trains on either target and
exchanges fitted parameters as JSON.

**Experimental, 0.1.0 alpha.** This release covers nonempty real scalars,
vectors and matrices. It uses a subset of NumPy conventions. It has no sparse
arrays, complex dtypes, general N-dimensional strides or Python fallback.
See the [API and numerical limits](API.md) before using it with real data.

## What works

| Area | Operations |
| --- | --- |
| Arrays | Scalar, row and column broadcasting, arithmetic, comparisons by minimum and maximum, powers, transpose, clipping |
| Transforms | Exponential, logarithm, log1p, expm1, sine, cosine, tanh, sigmoid, softmax |
| Reductions | Compensated sum, mean, variance, standard deviation, norm, extrema, first extremum indices, log-sum-exp |
| Matrix operations | Dot product, matrix multiplication, Gram matrix, covariance, pairwise Euclidean distances |
| Linear algebra | Pivoted solve, Cholesky, reduced QR, symmetric eigenpairs, thin SVD, minimum-norm least squares |
| Example model | Column standardization and single-output Ridge regression with a positive penalty |

The [Blood library](bmath) has no FFI or capability requirements. It uses
the [portable BLAS provider](blas) from upstream Blood. A separate [bridge](bridge)
exports 21 numerical functions plus a version probe. [Blood Bridge](https://github.com/orloworks/blood-bridge)
generates checked adapters from [one contract](dense.json).

## Use from Blood

Run this in the consuming package to install the tested revision.
Blood resolves the BLAS dependency from the same commit.

```sh
blood pkg add github:orloworks/blood-math@57f5f746126f94b477f5ca0ef1753a1945c70364 --path=bmath --name=bmath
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
on the OS and architecture it targets. No registry installation is required.

From the directory containing those packages, run whichever commands apply.

```sh
shasum -a 256 -c SHA256SUMS
python3 -m pip install ./blood_math-*.whl
npm install ./orloworks-blood-math-*.tgz
```

### Python

The wheel needs NumPy for array storage and conversion. All numerical
kernels run in the included native library.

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
default alone. The build downloads a checksum-pinned Blood Bridge archive
once. Set `BLOOD_BRIDGE_SRC` to a trusted local checkout to build offline.
The output directory defaults to `build/`. Use the same `OUT` when building
and testing alternate compiler versions. Source checkouts need the build
step to generate the two adapters.

The suite exercises 888 cases on each target, including decomposition
reconstruction and orthogonality, plus 150 scaler and Ridge scenarios against
scikit-learn. It repeats the numerical checks after installing the wheel and
npm package in a temporary directory. CI targets Blood 0.0.25 and 0.0.26.
The [benchmark](benchmarks) includes timings where scikit-learn wins as
well as workloads where Blood wins.

## Contributing

Add numerical code and a focused Blood test in `bmath/`. For a new exported
kernel, update `dense.json`, run `python3 scripts/generate.py --write`, and add
Python and typed JS coverage. Include independent reference values or an
invariant, bad-input behavior and both target results. For accuracy issues,
include a small input, compiler version, platform and expected tolerance.

Licensed under MIT. See [NOTICE](NOTICE) for upstream components.
