# Comparing Blood with reference libraries

Run from the repository root after the regular release build. Use the same
compiler for the baseline and candidate, and keep other CPU work low.

```sh
benchmarks/baseline.sh
benchmarks/sweep.sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 POLARS_MAX_THREADS=1
PYTHONPATH=. python3 benchmarks/public.py build/public226.json
python3 -m pip install --target build/np246 numpy==2.4.6
PYTHONPATH=.:build/np246 python3 benchmarks/public.py build/public246.json
PYTHONPATH=.:build/np246 python3 benchmarks/public.py build/public246-repeat.json
python3 benchmarks/compare.py build/public226.json build/public246.json build/public246-repeat.json --csv build/public.csv
```

- The baseline script builds commit 90b6dda from a clean Git archive. The
  202-case sweep rotates the order of the previous and current strict
  adapters, reference calls and controls. It measures each batch inside
  its own runtime. It checks statuses, then verifies every element of
  the last result of each batch against the reference outside the timer.
  Python and Node have independent clocks. IPC, input generation,
  instantiation and compilation are excluded. The primary measurements
  include bridge input handling and output copies. The prepared Wasm
  control keeps inputs resident. The C control reuses output and includes
  ctypes and a trap check. Most kernels receive 11 measured batches
  after calibration and two warm-up batches. Every kernel uses the same
  number of measured batches unless the caller overrides it for a pilot.
- The public sweep times the Python API on 94 distinct float64 inputs.
  Each function runs in 15 interleaved batches after calibration and
  three warm-ups. Where available it measures NumPy alternatives such as
  reusable output, direct accumulation, ufunc reduction and stable sort.
  The comparison uses the lowest median of the alternatives at each size.
  Ratios above 1 favor Blood. The CSV includes ranges. Small or overlapping
  differences warrant a repeat. Counts describe this workload mix only.
- The scaled Ridge test fits and predicts 32 new rows. The broad sweep
  compares against a complete scikit-learn pipeline. The public sweep
  compares against a specialized NumPy implementation using the same
  regularization, intercept and scaling on well-conditioned features.
  This separates the cost of general estimator validation from math.
- Random timings include construction of a new legacy RandomState per call.
  They do not represent a long-lived generator. Sparse inputs are tridiagonal
  SPD systems. Prepared inputs already have the required index representation.
  Default comparisons use finite values with absolute tolerance 1e-10 and
  relative tolerance 1e-9. The JSON gives per-case tolerances for the broad
  sweep. Addition, cumulative sum and sorting require exact equality.

## General array workloads

After the release build, run the following in two fresh processes. Set the
thread limits from the first example. On Linux, prefix each invocation with
`taskset -c N` to use a particular allowed logical CPU.

```sh
PYTHONPATH=. python3 benchmarks/general.py build/general-1.json
PYTHONPATH=. python3 benchmarks/general.py build/general-2.json --seed 2944 --reverse
```

Use `--before /path/to/previous-build` to include a separately built source
tree with its own generated Python adapter, header and library under build/.
Leave BLOOD_MATH_LIBRARY unset in that mode. Both Blood versions are timed
through their public APIs. The previous version is excluded from the fastest
NumPy reference. Each JSON file includes per-input hashes, the library
hashes, timings, errors, reference names and thread settings.

The suite covers ten operations at nine vector lengths from 8 to 1,048,579.
The last size includes an incomplete SIMD block. Each input uses binary
fractions with explicit zeros. Products accumulate factors near one to avoid
overflow or underflow. The polynomial has degree seven. The sweep runs 11
measured batches after three warm-ups, alternating call order, and checks
all elements of each batch's last result. Addition, scans, counts and ranges
require exact agreement. Other comparisons use the public sweep tolerances.

Compare the fastest NumPy median in each run with Blood at the same shape.
Controls include reusable outputs, ufunc scans, a preallocated comparison
mask for nonzero counts, and in-place Horner evaluation. The variance and
standard deviation controls include a centered dot product and the raw
second-moment identity. The raw identity is included only on these
well-conditioned inputs. It can lose precision on data with a large offset.
Use the separate 94-case public benchmark for continuity with older runs.
The two workloads overlap, so their win counts are reported separately.

## Checking the Python adapter

The small sweep uses normal draws with every eighth entry set to zero
starting at index five. It tests 1, 4, 8, 16, 32, 64, 128, 256, 512, 1,024
and 4,096 elements. Run the three suites twice on each machine. Use a
single NumPy wheel version for all runs, the thread limits above, and a
shared public input file. Generate that file on one host and copy it to the
other. The exact input digests are checked across hosts. Small and general
use two different seeds. Public repeats the same inputs.

```sh
# On one machine, from the repository root
PYTHONPATH=.:benchmarks python3 -c 'import numpy as np, public; np.savez("build/inputs.npz", **dict(public.fixtures()))'

# On each machine, use the real pre-change source tree if available.
# This portable comparison copies the package and same Blood build without
# the CPython extension. Run in a fresh directory for the baseline.
export PYTHONPATH=.
unset BLOOD_MATH_LIBRARY BLOOD_MATH_DISABLE_FAST BLOOD_BRIDGE_DISABLE_FAST
base=$(mktemp -d)
mkdir -p "$base/build"
cp -R blood_math "$base/"
find "$base/blood_math/_bridge" -name '_accelerated*.so' -delete
cp build/bmath.h "$(python3 -c 'import blood_math;print(blood_math.library_path())')" "$base/build/"
host=mac  # use linux on the second machine
dir=build/results/$host
mkdir -p "$dir"
for run in 1 2; do
  set --
  if [ "$run" = 2 ]; then set -- --seed 2944 --reverse; fi
  python3 benchmarks/general.py "$dir/small-$run.json" --small --before "$base" "$@"
  python3 benchmarks/general.py "$dir/general-$run.json" --before "$base" "$@"
  python3 benchmarks/public.py "$dir/public-$run.json" --fixtures build/inputs.npz --before "$base"
done
python3 benchmarks/accuracy.py "$dir"/small-*.json --csv "$dir/accuracy.csv"

# After collecting both result folders on one host
python3 benchmarks/verify_bridge.py build/results
```

Every warm-up and timed batch checks its final result outside the timer.
With identical Blood libraries the run fails on any changed output bit
between adapters. Each result records shape and dtype checks, the number
of differing elements, the first unequal pair and its binary representation
when present, and maximum absolute error. Numeric tolerances guard the run.
A case counts as an exact win only if every run beats the fastest measured
NumPy median and the Blood result, the default NumPy API and the fastest
NumPy alternative all agree bit for bit. This includes the signs of zeros.
Sorting may permute tied positive and negative zeros. These discrepancies
remain visible and disqualify the case. `verify_bridge.py` independently
checks sample counts, medians, classification, input digests and builds.
The three suites overlap. Report their counts separately.

`accuracy.py` independently converts the binary64 inputs to integers with a
common denominator. It computes exact sums and population variances and
checks standard-deviation rounding against squared midpoints. Agreement
with NumPy and nearest rounding of the mathematical result are separate
questions. The accuracy audit never promotes a timing to an exact win.

## Comparing the reduction kernels

Use the real pre-change build with a compiled adapter as `base` in the
instructions above. Run the small and general suites twice per host with
NumPy 2.4.6. Use `python3 benchmarks/verify_bridge.py build/results --reductions`
to check the measurements. This mode requires a different kernel binary
for the baseline and permits changes only in sum, variance and standard
deviation. Each must match the named NumPy result bit for bit. The standard
adapter check still requires the same binary and the same outputs throughout.

The CSV distinguishes a faster exact result against the named NumPy call
from the stricter comparison with the fastest tested formula. Some alternate
variance formulas round differently from `np.var`. An exact win against the
fastest implementation requires agreement with both. The accuracy audit
also evaluates the stable method against independently rounded values.

## Checking exponential parity

Start with the pre-exp build that already has NumPy-order reductions. Use
it as `base` for the small and general runs described above. Keep its native
binary and adapters in a separate directory. Use the same compiler, release
flags and NumPy 2.4.6 on the new build. On each machine, run the following
after both seeds have finished. Here `dir` is the host's results directory.

```sh
PYTHONPATH=. python3 benchmarks/exp_parity.py "$dir/exp.json" --measurements "$dir"
```

The replay reconstructs each operand and checks its hash against the timed
input. Native values must match each named NumPy result in dtype, shape
and bytes. Node hashes the actual buffers returned by the import-free Wasm
module. The JS wire format uses flat float64 values, including integer counts
that are exactly representable at these sizes. These replays are untimed.

The exponential checks also cover binary64 bit patterns, both sides of
range-reduction boundaries, overflow thresholds, gradual underflow and
values near zero. They record independent NumPy output hashes for each
platform and evaluate both explicit profiles on both targets. The default
profile must match the local reference. Inputs that the finite-only API
rejects are tested separately in the package suite.

Collect both host directories and run
`python3 benchmarks/verify_bridge.py build/results --exp`. This mode only
permits exp to change relative to the old kernel. It requires exact
agreement with every named NumPy call and verifies each explicit profile
against the corresponding machine's output hashes on both hosts. The
fastest-formula timing gate still requires that formula to match as well.

## Small Python calls

Use two independently installed wheels with the same Blood library and
different adapters. `OLD` contains the baseline's `blood_math` directory.
Run from a shell with the candidate package on `PYTHONPATH`.

```sh
for seed in 8127 2944 5161 9053 4567 9124 7228; do
  python3 benchmarks/small_calls.py "calls-$seed.json" --seed "$seed" --before "$OLD"
done
```

Each process shuffles all lengths from 1 through 128 for exp. It also runs
add and exp(add(x, y)) at seven lengths. Every batch times 1,200 direct
calls on prepared inputs. Three warmups precede 15 measured batches per
method, with shuffled order each round. Distinguish fresh results from
positional and keyword reuse. Check the destination identity, all bytes of
the last result and both inputs outside each timer. Report the median of
the seven per-run median ratios, plus the range and individual win count.
Do not treat a small median difference as a reliable win in every process.

For an optional independent accuracy check, install `gmpy2==2.3.2` and run
`python3 benchmarks/exp_rounding.py rounding.json`. This computes the
nearest binary64 exponential with MPFR for the full stress suite and the
grid in the parity tests. For every miss, both directed 192-bit bounds must
also round to the same reference value. The sample includes boundary cases
and repeated inputs. Its error rates depend on that distribution.

## Retesting slower array calls

Keep a copy of the previous verified `cases.csv` as `prior.csv`. On each
host, point `OLD` at the unpacked previous wheel and put the unpacked new
wheel on `PYTHONPATH`. Put the matching `bmath.wasm` next to its library.
Repeat both small and general runs above, with seeds 8127 and 2944 and
the second order reversed. Use `DIR` for that host's results directory
under `ROOT` (`mac` or `linux`). Then run

```sh
for seed in 8127 2944 5161 9053 4567 9124 7228; do
  python3 benchmarks/retest.py prior.csv "$DIR/target-$seed.json" --before "$OLD" --seed "$seed"
done
python3 benchmarks/exp_parity.py "$DIR/exp.json" --measurements "$DIR"
```

Each retest shuffles the previous misses and times fresh results for the
named NumPy call and both Blood builds, with 15 batches per method. It
requires bitwise agreement. Keep these repeated measurements separate
from the full comparison. Report the win count and median of the seven
per-process NumPy/Blood time ratios for each case on each host.

After collecting both hosts, run
`python3 benchmarks/verify_bridge.py "$ROOT" --exact-kernel`. This checks
the full sweeps and native/Wasm replays, requires a changed kernel binary
and preserves bitwise equality to both the old kernel and named NumPy
call. It excludes the optional focused retests from the four-run score.
The `beats_named_numpy` column compares equivalent calls. The stricter
`exact_win` column includes the fastest timed NumPy alternative and
requires matching its result as well.

## Daily financial series

Use a built sibling NanuQuant Blood checkout at 2849c0380ae954c7908793de9f35b56e883e40d7
with the Python and TypeScript reference checkouts from its setup script.
The Python environment must have access to the pinned Polars wheel. This
command reads existing fixtures and binaries without changing that checkout.

```sh
root=../nanuquant-blood
"$root/.work/py/.venv/bin/python" benchmarks/daily.py "$root" build/daily-fast.json
"$root/.work/py/.venv/bin/python" benchmarks/daily.py "$root" build/daily-repeat.json
```

For SPY, QQQ and BND the runner takes 503 consecutive rows and compares each
of the 252 trailing 252-session windows against the Python and TypeScript
implementations. It checks volatility, downside deviation, maximum drawdown,
Sharpe and Sortino using 1e-12 absolute and 1e-9 relative tolerance. Only
finite returns above −100% are in scope. The runner rejects gaps and ruin.
The JSON retains dates, all five values per implementation, input hashes,
source revisions and binary hashes. Each batch contains preassembled windows.
This measures a call to compute five metrics on each window, excluding window
construction, retrieval and parsing. This is the existing NanuQuant port.
It has no dependency on the Blood Math candidate.

Native and both NumPy implementations run in rotating order. Both NumPy paths
reuse scratch and output. The second uses fmax for finite inputs and a
specialized vector dot path for one window. Node runs its own separate timing
session. Each client verifies full output after every batch. Timing reports
use the median of 15 batches. Compare Python with Python for adoption decisions.

## Quantiles and NumPy inventory

Use Python 3.13, the versions in `requirements.txt` and the thread limits
above. The following command runs one example for each matching callable in
the public NumPy and NumPy linalg export lists, excluding classes. The CSV
distinguishes aliases, exact outputs, tolerance checks and matrix factorizations.
A passing example says nothing about untested dtypes, signatures or layouts.

```sh
PYTHONPATH=. python3 benchmarks/numpy_coverage.py build/numpy-coverage.csv
```

Run `scripts/check.sh` after the release build, and save each machine's
`build/packages` under `$results/mac/packages` or `$results/linux/packages`.
Set `host` to `mac` or `linux`. Use an absolute path for `results` and
run these commands from the repository root. Use a fresh directory per host.

```sh
mkdir -p "$results/$host"
cp -R build/packages "$results/$host/"
unzip -q build/packages/*.whl -d "$results/$host/wheel"
tar -xzf build/packages/*.tgz -C "$results/$host"
export PYTHONPATH="$results/$host/wheel"
unset BLOOD_MATH_LIBRARY BLOOD_MATH_DISABLE_FAST BLOOD_BRIDGE_DISABLE_FAST

# Generate once. Transfer both directories unchanged to the other host.
python3 benchmarks/order_stats.py --corpus "$results/corpus" --generate
python3 benchmarks/weighted_boundaries.py --corpus "$results/boundaries" --generate

# Run on both machines using the shared bytes.
dir="$results/$host"
python3 benchmarks/order_stats.py "$dir/order-1.json" --js "$dir/package" --corpus "$results/corpus"
python3 benchmarks/order_stats.py "$dir/order-2.json" --js "$dir/package" --corpus "$results/corpus" --seed 2944 --reverse
python3 benchmarks/weighted_boundaries.py --js "$dir/package" --corpus "$results/boundaries" > "$dir/boundaries.csv" 2> "$dir/stress.log"

# Collect both hosts' packages and JSON files under one results directory.
python3 benchmarks/verify_order_stats.py "$results" --csv "$results/ratios.csv"
```

Each timed workload compares public Python calls, including their output
allocations. Each size uses the same normal input and uniform positive
weights for both libraries. Missing-data cases replace every seventh value
starting at index three. Three warmups precede eleven alternating batches.
Checks outside the timer compare shape, dtype and the final output of each
batch, then replay the input in the packaged Wasm module. Only Python calls
are timed. A speed ratio above one favors Blood. A case wins only if both
seeds on both hosts have a lower median and exact results. The verifier
recomputes medians, checks package and input digests, and rejects an incomplete
grid. These measurements cover eight workloads and sixteen sizes, with
scalar or three-element probabilities on flat arrays.

The separate boundary test uses six distributions and five weight patterns.
It checks the same observations in scalar and vector calls on native and
Wasm. It reconstructs both tie orders and computes an exact integer-weight
answer at any disputed threshold. The CSV records every disagreement with
NumPy, including the hexadecimal probability and which result is exact.

## NaN-aware reductions

Use the same versions and thread limits as the quantile benchmark. Run
`scripts/check.sh` to produce the native wheel and npm package. Set
`results` to an absolute directory and `host` to `mac` or `linux`. Start
from the repository root with a fresh results directory on each host.
On Linux run the timings on a single available CPU with taskset.

```sh
dir="$results/$host"
mkdir -p "$dir" "$results/repeat/$host"
cp -R build/packages "$dir/"
unzip -q "$dir"/packages/*.whl -d "$dir/wheel"
tar -xzf "$dir"/packages/*.tgz -C "$dir"
export PYTHONPATH="$dir/wheel"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
unset BLOOD_MATH_LIBRARY BLOOD_MATH_DISABLE_FAST BLOOD_BRIDGE_DISABLE_FAST
for dest in "$dir" "$results/repeat/$host"; do
  python3 benchmarks/nan_reductions.py "$dest/nan-1.json" --js "$dir/package"
  python3 benchmarks/nan_reductions.py "$dest/nan-2.json" --js "$dir/package" --seed 2944 --reverse
done

# After collecting the two hosts under one results directory
python3 benchmarks/verify_nan.py "$results" --repeat --csv "$results/results.csv"
```

The generator uses uniform fractions and binary scaling. The verifier
requires the same input and output hashes across both hosts and repeats.
It checks the timing medians, operation order, complete grid and actual
wheel and Wasm hashes. See [the checked-in results](nan) for the precise
scoring rule and limits.
