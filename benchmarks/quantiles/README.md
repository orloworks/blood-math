# Float64 quantiles against NumPy 2.4.6

Blood Math's public Python calls were faster in **128 of 128 cases** on
both machines in both sweeps. All 1,024 timed comparisons produced the same
bits as NumPy, and the packaged Wasm replay returned the same bits for each.
Wasm timing was outside this comparison. The separate [weighted boundary
checks](#weighted-boundaries) found differences on tied observations.

Each case combines one workload with one of 16 lengths from 1 to 1,048,579.
Each length includes two seeds, two hosts and a repeat in fresh processes.
The [raw timings](runs.tar.gz) contain eleven batches per implementation
after three warmups. Each [result row](results.csv) gives all eight ratios of
median NumPy time to median Blood time. A ratio above one favors Blood.
Taking the lowest ratio for each case, the median across cases was **3.24×**.
The narrowest lead was **1.20×** for the median of 4,097 values on Linux.

| Public call | Lowest ratio | Median across sizes | At 1,048,576 |
| --- | ---: | ---: | ---: |
| median | 1.20× | 3.13× | 5.13× |
| quantile, 0.95 | 2.36× | 3.25× | 3.99× |
| percentile, 10 | 2.23× | 3.56× | 2.23× |
| quantile, [0.05, 0.50, 0.95] | 1.38× | 1.94× | 2.29× |
| nanmedian | 1.74× | 3.66× | 3.68× |
| nanquantile, 0.95 | 2.40× | 3.42× | 3.00× |
| nanpercentile, 10 | 2.53× | 3.72× | 3.26× |
| quantile, weighted 0.75 | 2.15× | 3.05× | 4.08× |

All columns use the lowest of eight ratios per size. The test used Blood
0.0.26, an Apple M1 Pro running macOS with Python 3.13.3 and an Intel
i9-13900HK running Linux with Python 3.13.18 pinned to CPU 4. The same
saved input bytes went to both hosts. The flat arrays were normally
distributed, with every seventh observation removed by a NaN mask for
the missing-data calls. The weighted call used uniform positive weights
and inverted CDF. The other quantile and percentile calls used linear
interpolation. The results apply to these named calls, sizes and inputs.
They do not measure alternative implementations, axis reductions, all
interpolation methods or the rest of NumPy.

## Weighted boundaries

In a separate test, each machine processed 3,288 scalar cutoffs and the
same cutoffs in 300 vector calls. Blood returned identical results on native
and Wasm across hosts. The [Mac](mac-boundaries.csv) differed from NumPy
at four cutoffs and the [Linux machine](linux-boundaries.csv) at five.
The discrepancies include different selected observations. For example,
the 63-element test returns 1 in Blood and 0 in NumPy, and the exact answer
is 0.

Blood keeps equal values in input order. NumPy 2.4.6 uses its default
argsort. Replaying those two orders in NumPy reproduced every difference.
Reordering weights attached to equal values can change the final bit of the
cumulative distribution. A probability at that boundary can then select the
next distinct value. Integer arithmetic on the exact float64 weights and
probabilities favored Blood twice and NumPy twice on Mac. On Linux it
favored Blood four times and NumPy once. These deliberately difficult cases
do not estimate how often a user would encounter a disagreement.

## Verification

From the repository root, use the Python standard library and the archived
records to verify the output hashes, medians, order of experiments and scores.

```sh
mkdir -p build/order-records
tar -xzf benchmarks/quantiles/runs.tar.gz -C build/order-records
python3 benchmarks/verify_order_stats.py build/order-records --records-only --repeat --csv build/recomputed.csv
cmp build/recomputed.csv benchmarks/quantiles/results.csv
```

For a new run, follow the [measurement procedure](../MEASURE.md#quantiles-and-numpy-inventory).
Run each seed again in a new process, keeping each host's repeated JSON
files in `repeat/mac` or `repeat/linux` with the same names. Use `--repeat`
and omit `--records-only` to check the actual packages against the hashes.
