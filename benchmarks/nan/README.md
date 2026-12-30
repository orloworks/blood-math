# NaN-aware reductions against NumPy 2.4.6

Blood Math's Python calls were faster in **459 of 462 cases** across
two sweeps. All 3,696 comparisons matched NumPy exactly. The same inputs
also passed the packaged Wasm replay. Wasm speed was outside this test.

Each case combines one public function, one array length and one pattern
of missing values. It must win with two seeds on two hosts and in a fresh
repeat of all four runs. The [results](results.csv) give all eight ratios
of NumPy median time to Blood median time. A ratio greater than one favors
Blood. Taking the minimum ratio per case, the median across 462 cases was
7.29×. This median gives equal weight to every case, regardless of duration.

| Operation | Faster in all eight | Median of minimum ratios | Lowest ratio |
| --- | ---: | ---: | ---: |
| nansum | 42/42 | 7.17× | 4.03× |
| nanmean | 42/42 | 16.12× | 3.09× |
| nanvar | 42/42 | 25.37× | 4.16× |
| nanstd | 42/42 | 26.16× | 4.29× |
| nanmin | 40/42 | 5.95× | 0.90× |
| nanmax | 41/42 | 5.95× | 0.96× |
| nanargmin | 42/42 | 11.45× | 3.27× |
| nanargmax | 42/42 | 11.47× | 3.08× |
| nanprod | 42/42 | 5.49× | 1.23× |
| nancumsum | 42/42 | 8.21× | 2.75× |
| nancumprod | 42/42 | 7.38× | 1.53× |

## Where NumPy won

Blood won 3,692 of the 3,696 individual timings. Five of the eight runs
won all 462 cases. Four losses left three cases short of a clean sweep.
All four were at 1,048,579 elements. The times below include Python dispatch.

| Operation | Input | Host | Seed | Sweep | Blood µs | NumPy µs |
| --- | --- | --- | ---: | --- | ---: | ---: |
| nanmax | complete | Mac | 2944 | first | 113.30 | 110.89 |
| nanmax | complete | Mac | 8127 | repeat | 118.51 | 113.62 |
| nanmin | periodic | Linux | 2944 | repeat | 259.71 | 233.82 |
| nanmin | random | Linux | 2944 | repeat | 302.34 | 282.90 |

The earlier implementation won 436 cases with the same inputs, NumPy
revision and scoring rule. All 24 large extrema cases lost then. The new
kernel won 21 of those 24. The two previous misses at 4,097 elements also
passed. Different workloads were running on the machines during the two
experiments. In this sweep the one-minute system load averages sampled at
the start and end of each run ranged from 3.8 to 4.4 on the Mac and from
13.4 to 16.3 on Linux. Use the paired comparison below to estimate the
effect of the code changes.

## How repeatable is the lead?

Two additional experiments are separate from the score. Both used the
same wheels, eleven alternating timed batches and the public Python API.

- **New inputs at the largest size.** Seeds 37001 through 37016 each
  supplied three patterns to both extrema. All 192 results matched NumPy
  on native and Wasm. On Mac the new wheel won 86/96 timings with a median
  NumPy-to-Blood ratio of 1.031×. On Linux it won 63/96 with a median of
  1.022×. Either implementation can win at this size.
- **Old and new wheels in the same process.** Seed 138019 supplied four
  lengths from 16,384 to 1,048,579 for each operation. The three usual
  patterns were joined by sorted, positive and constant inputs. The new
  wheel beat the old wheel in 48/48 timings on each host. The median
  old-to-new ratio was 3.13× on Mac and 2.10× on Linux. All three
  implementations agreed bit for bit. Against NumPy, Blood won 36/48
  on Mac and 46/48 on Linux. On Mac all twelve misses were on the three
  added patterns. See the [kernel design notes](../../PERFORMANCE.md#screen-blocks-with-a-conservative-bound).

## Scope

The Blood 0.0.26 release builds of the wheel and npm package ran on an Apple M1 Pro
with CPython 3.13.3 and a Linux Intel Core i9-13900HK with CPython 3.13.18.
Linux was pinned to CPU 4. Math library thread limits were one. Each run
used three warmup batches and eleven alternating timed batches. The repeat
used the same packages and input bytes. Each batch included Python dispatch,
the Blood Bridge crossing for Blood calls and fresh output allocation.
The final output of each batch was checked outside its timer.

Fourteen flat, contiguous float64 lengths span 8 to 1,048,579. The
`complete` case has no missing data, `periodic` replaces every seventh
element starting at index 3 and `random` masks with probability 0.5.
Inputs use uniform samples from [−1, 1). Products use 1 plus the same
sample times 2⁻¹² to keep long products away from overflow and underflow.
The reference calls use their default options. Axes, masks, invalid data,
all-missing slices, signed zeros and warnings have separate correctness tests.
In particular, some NumPy builds return a different sign when equal positive
and negative zeros tie. See the [API limits](../../API.md#nan-aware-reductions-and-scans).

## Check the recorded results

Run from the project root. Only the Python standard library is needed.

```sh
mkdir -p build/nan-records
tar -xzf benchmarks/nan/runs.tar.gz -C build/nan-records
python3 benchmarks/verify_nan.py build/nan-records --records-only --repeat --csv build/nan-recomputed.csv
cmp build/nan-recomputed.csv benchmarks/nan/results.csv
```

The verifier above checks the eight scored files. The archive also includes
each host's `extra.json` with the 96 fresh-input comparisons and `paired.json`
with the 48 same-process comparisons. Each file's `rows` array contains the
individual timings. For paired results, divide `median_us.before` by
`median_us.blood` to measure the improvement over the old wheel.

The [raw records](runs.tar.gz) include per-batch times, repetition counts,
platform and NumPy revision, load, input and output digests, build identities
and per-implementation differences. Follow the [measurement procedure](../MEASURE.md#nan-aware-reductions)
to repeat the experiment with installed packages.
