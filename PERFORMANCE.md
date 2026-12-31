# Writing fast numerical kernels in Blood

Start with the output a caller actually needs. Then decide which numerical
properties must survive optimization. Use the [checklist](#before-merging-a-kernel)
when adding a kernel. The examples below come from Blood Math, Blood Bridge,
Blood Stats and the NanuQuant experiments. The measurements use Blood 0.0.26
and NumPy 2.4.6. Recheck the assumptions when the compiler or libraries change.

## Pick the computation before tuning a loop

In the portfolio experiment the dense input had 2,520 days, 100 assets and
10,000 proposed portfolios. Materializing every daily portfolio return takes
about 202 MB of float64 storage before intermediate arrays. If callers need
daily paths, calculate one panel of portfolios with BLAS, consume it and reuse
the buffer. If they only need Sharpe ratios, compute asset means and the
covariance matrix once, then form each portfolio's mean and quadratic form.
The second formulation changes the rounding order and cannot answer questions
about drawdowns. Treat it as a different algorithm and test it independently.

For a new feature, write down the input shapes, result shape and intermediates
in bytes. Mark the arrays that callers keep. Reuse storage for the others.
When a standard library can run the same algorithm efficiently, include that
implementation as a control. Compare equivalent work with equivalent outputs.

## Separate the costs

| Symptom | First experiment | Likely next change |
| --- | --- | --- |
| Similar time for 1 and 128 values | Compare public calls with the compiled adapter enabled and disabled | Add a generated array view for the common signature |
| A prepared input wins only on repeated Wasm calls | Time preparing, calling, copying and disposing separately | Offer a handle with explicit ownership |
| Time rises with bytes moved | Count reads, writes and allocations per element | Fuse a pass or shrink an intermediate |
| Column reductions differ in their last bits | Compare a contiguous row with a strided column using identical values | Preserve the reference's reduction order in each layout |
| A win vanishes on another CPU | Run the same input bytes, compiler versions and thread limits on each host | Inspect the slow path and keep the portable baseline |

The shared [Blood Bridge generator](https://github.com/orloworks/blood-bridge)
can borrow aligned, C-contiguous native float64 arrays and write directly into
a checked destination. Describe the common call in [array_views.json](array_views.json).
Keep the general shape and dtype logic in Python. In this project a view
can return `NotImplemented` to request the ordinary generated method. That
method still calls Blood. Never reinterpret a kernel error as a request to
try a reference implementation.

For a fair comparison, time the same public expression in fresh processes.
Set `BLOOD_MATH_DISABLE_FAST=1` before importing to exercise the ordinary
adapter. Also measure a direct native call with preallocated storage if the
question is how much time the kernel takes. Include allocation and return
conversion in published public-call timings. Label prepared inputs and
reused outputs separately.

## Decide what equality means

- **Exact results.** Verify shape, dtype and every output bit, including
  signed zeros. For an index, compare the first position in the original
  input. For missing results, check the NaN mask separately before comparing
  finite bits. Keep warnings and exceptions in the tests.
- **Numerically stable variants.** Give a different arithmetic order an
  explicit name. For `[1e16, 1., -1e16]`, NumPy-order sum returns zero and
  the compensated variant returns one. Both are useful. The caller chooses.
- **Platform profiles.** Record the actual NumPy version and dispatch path.
  Our two reference builds disagreed on 264 of 131,073 exponential inputs
  between −1 and 1. Check [both explicit profiles](tests/exp_reference.py)
  before attributing a difference to the compiler.
- **Nonunique answers.** For a decomposition, compare reconstruction,
  orthogonality and singular or eigenvalues. Arbitrary vector signs do
  not define accuracy.
- **Disputed answers.** Save the input, requested probability and both
  results. For a weighted rank, scale the exact binary64 weights to
  integers and use integer comparison against the probability's exact
  fraction. [The boundary test](benchmarks/weighted_boundaries.py)
  does this only for disputed observations.

## Choose an iteration order

### Match NumPy reductions

[Pairwise addition](bmath/pairwise.blood) uses eight independent accumulators,
a fixed final tree and a scalar tail. Above 128 values it splits near the
middle on an eight-element boundary. Noncontiguous columns accumulate in
row order. Work out which axis is contiguous before flattening an input.

For a missing-data reduction, dropping NaNs moves later numbers to different
lanes. Replace missing terms with the operation's identity in place in the
arithmetic. Count valid observations separately. The following excerpt from
[the NaN kernel](bmath/nan.blood) shows one four-lane group.

```blood
let zero = std.simd.f64x4.splat(0.0)
let u = std.simd.f64x4.load_slice(x,i)
a += std.simd.f64x4.select(u == u,u,zero)
```

For variance, subtract the center and square before masking missing terms.
Replacing a missing observation by zero before centering would add the square
of the mean. For `where`, reduce each consecutive selected run separately.
A gap between reduced axes also ends a contiguous block. Test those two
cases on inputs long enough to exercise the pairwise path.

### Vectorize without hiding failures

Check shape, output capacity, operation code and domain before writing.
Use independent SIMD groups where the operation permits reordering. Keep
a scalar tail for irregular sizes. Use a combined validity mask when a
later min or max could hide an infinity. Avoid early exit if the public
contract requires inspecting the remaining inputs for invalid values.

For [NaN-aware extrema](bmath/nan.blood), keep both bounds. Initialize the
minimum with positive infinity and the maximum with negative infinity.
Pass each **new value first** to SIMD min and max. Blood returns the second
operand on an unordered comparison, so the accumulated finite value survives
a NaN. A final minimum of negative infinity or maximum of positive infinity
rejects invalid input, even if only the opposite bound was requested. The
two untouched sentinels mean all values were missing. Resolve signed-zero
ties explicitly. For index operations, locate the first matching value in
the original array after the reduction.

### Screen blocks with a conservative bound

On the M1 Pro, start a large contiguous nanmin or nanmax with 512 checked
values. Once a minimum is negative or a maximum positive, every improvement
has greater magnitude. For each subsequent block of 128, ask whether any
squared value is greater than or equal to the squared bound. Skip a block
only when the answer is no. Rescan candidates with the checked kernel and
return an original value. Both signs of infinity trigger a rescan. Equality
is essential because distinct values can square to the same float, zero or
infinity. If the prefix gives no useful bound or too many blocks qualify,
switch to the direct scan. The Linux and Wasm builds use the direct scan.

An earlier absolute-value screen failed when a signaling NaN shared a SIMD
group with a real extremum. The Mac compiler folded a tree of comparisons
into floating-point maximum instructions that could lose the finite lane.
Squaring quiets signaling NaNs before the tree. Keep the [regression
cases](tests/nan_reductions.py) for signaling NaNs, opposite infinities,
underflow, overflow and block boundaries when retuning this loop.

The [paired measurements](benchmarks/nan#how-repeatable-is-the-lead)
show why the previous wheel and NumPy are both useful controls. The
new kernels beat the old wheel on every tested input, but the lead over
NumPy at a million elements was small and varied with the input and host.

### Narrow a search only when the answer is verifiable

[Quantile selection](bmath/quantiles.blood) uses a sample to propose an
interval. It counts every observation below that interval and retains every
observation inside it. Accept the interval only when it contains both
required ranks. For a weighted cutoff, verify the distance from both
cumulative probabilities against a rounding bound. On an ambiguous cutoff,
fall back to the complete stable sort. Keep the original data available for
that retry. Include a fixture where every sampled observation is an outlier.

## Before merging a kernel

1. **Pin the reference.** Specify the public call, dtype, axis, missing-value
   behavior, output ownership, errors and numerical acceptance criterion.
   Add cancellation, ties, all-missing rows, infinities, extrema and invalid
   layouts to the fixtures before tuning.
2. **Expose the kernel consistently.** Declare the [Blood export](bridge/exports.blood) and output layout,
   run `python3 scripts/generate.py --write`, add the Python and JS interfaces,
   update TypeScript and exercise both generated bindings. Keep mathematical
   work in Blood. Test an overlapping `out` and confirm failures leave it intact.
3. **Build and test the product.** Run the commands below from the project
   root in an environment with the [build prerequisites](README.md). Check
   a second compiler revision in a separate build directory or checkout.
4. **Measure the public API.** Include small and large arrays, vector and
   block boundaries on both sides, unusual lengths, typical and adversarial
   distributions. Use identical input bytes on both hosts. Same-seed random
   generation can produce different bytes. Rotate implementation order
   and repeat in fresh processes. Report losses as well as wins.
5. **Save evidence.** Include the raw batches, compiler and package identity,
   input and output hashes and a verifier that recomputes the score. The
   [measurement protocol](benchmarks/MEASURE.md) includes commands. Keep
   correctness checks outside timed regions and Wasm replay separate from
   Wasm timing. Review the [array results](benchmarks/arrays) for why a
   named NumPy call and its fastest equivalent deserve separate columns.

```sh
scripts/build.sh
scripts/consumer.sh
scripts/check.sh
BLOOD_MATH_DISABLE_FAST=1 PYTHONPATH=. python3 tests/parity.py
```

## Where these kernels pay off next

A useful next workload is standardizing a matrix with missing observations,
scoring a linear model and reporting a regression metric. First check each
stage against NumPy and scikit-learn. Then benchmark the full pipeline,
including conversion and model-state transfer. Verify the same inputs and
fitted state on native and Wasm. Keep the components separately callable.

Prioritize SciPy-compatible statistics and linear algebra by which calls
that pipeline needs. Standardization needs per-feature counts, means and
variances. Least squares needs a rank decision and a solution. Existing
Blood Math already has QR, SVD and least squares kernels. Add a reference
case for each missing behavior before expanding the wrapper. For
scikit-learn, record fitting and prediction coverage separately. Resolving
a Python import alone establishes neither.

### Suggested next reference cases

| Increment | Reference case to start with | Acceptance checks |
| --- | --- | --- |
| Missing-data standardization | `scipy.stats.zscore` on columns using `nan_policy="omit"` | Constant columns, all-missing features, one valid observation, preserved NaN mask, ddof |
| Ranks and correlations | `scipy.stats.rankdata` with ties, then `spearmanr` | Tied ranks, pairwise missing observations, constant inputs, coefficient and p-value checked separately |
| Least squares | `scipy.linalg.lstsq` with tall, wide and rank-deficient inputs | Residuals, numerical rank, singular values and minimum-norm solution |
| Estimator training | `StandardScaler` followed by `Ridge` on suitable finite inputs | Fit, incremental scaler updates, predictions, serialization, native-to-Wasm state transfer |
| Held-out application | A NanuQuant batch with unseen data | Matching dates, intermediate returns, full outputs and elapsed time against a tuned reference |

Use finite data for the initial Ridge pipeline. Introduce a fitted imputation
step before passing a matrix with missing values to an estimator that requires
finite inputs. Keep the training and evaluation datasets separate throughout.
