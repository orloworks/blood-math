# Float64 arrays against NumPy 2.4.6

The public Python calls returned the same bits as their named NumPy
counterparts in all 1,600 comparisons. Blood Math was faster in **196 of
200 cases across both sweeps**. With the fastest tested NumPy alternative
as the reference, 163 cases still won on speed and matched both outputs.

| Criterion | First sweep | Repeat | Both |
| --- | ---: | ---: | ---: |
| Same bits as the named call | 200 | 200 | 200 |
| Faster than the named call with identical bits | 197 | 196 | 196 |
| Faster than the fastest tested alternative with identical bits | 163 | 163 | 163 |

A case is one operation, length and input distribution. Each sweep ran
two seeds on each machine. A win requires all four comparisons to pass.
The repeat used the same inputs and builds in fresh processes. The two
sweeps together require eight wins per case. This sample covers ten
operations and two data distributions, with lengths from 1 to 1,048,579.
It does not estimate coverage of the NumPy API.

[Per-case results](results.csv) report the lower of the two NumPy/Blood
median time ratios per machine per sweep. Above 1 favors Blood. The
fastest alternative includes controls such as reused outputs, ufunc
scans and variance expressed with a dot product. Some alternatives round
differently. The strict score requires matching both the named function
and the fastest alternative, including signed zeros.

## Where the lead changes

All four misses against named calls were additions on the Apple M1 Pro.
These are the slower observations for Blood in the repeat. The other
Mac run in that sweep won all 200. Linux won all 200 in every run.

| Elements | Blood µs | NumPy µs |
| ---: | ---: | ---: |
| 16,384 | 3.758 | 3.750 |
| 65,536 | 13.109 | 13.062 |
| 1,048,576 | 417.594 | 382.000 |
| 1,048,579 | 343.194 | 338.750 |

In [seven retests](addition.csv) of the original misses, the Mac won 6/7,
1/7 and 4/7 respectively in ascending length order. Those measurements
are separate from the full sweeps. The Mac had competing work during
both sweeps. The small margins changed sign between runs. We would
treat large additions as competitive, with no consistent Mac lead.

## Reproduce the score

Run from the repository root with Python 3.13. The script reads the
[recorded samples and replay hashes](runs.tar.gz), recomputes medians,
checks identities and compares the resulting rows with the CSV. It uses
the standard library and does not execute the measured binaries.

```sh
python3 benchmarks/arrays/check.py
```

To inspect one sweep in full, extract the JSON and run the same verifier
used for new measurements.

```sh
dir=$(mktemp -d)
tar -xzf benchmarks/arrays/runs.tar.gz -C "$dir"
python3 benchmarks/verify_bridge.py "$dir/repeat" --exact-kernel
```

The [measurement protocol](../MEASURE.md) describes new runs. The
[candidate](https://github.com/orloworks/blood-math/commit/75568a7899f66b22c0f8fb1e57fb6e6647bfc4e1)
and [previous build](https://github.com/orloworks/blood-math/commit/41b9d9340e90d19d570ae976bf56045baa2f88bd)
used Blood 0.0.26 and the same
[Bridge source](https://github.com/orloworks/blood-bridge/commit/6a9e7b7da3346ba23fef788d85be1420e0682781).
We used CPython 3.13.3 on Apple M1 Pro with Accelerate and CPython
3.13.18 on Linux Intel Core i9-13900HK with OpenBLAS and CPU 4 affinity.
Thread limits were one. The Python calls include output allocation and
the bridge. After three warmups we timed 11 batches per implementation,
rotating order and checking each batch's last output outside the timer.
Separate native and Wasm replays checked the same inputs against each
host's NumPy bits. Wasm execution speed is outside these measurements.
