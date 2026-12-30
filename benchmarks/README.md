# StandardScaler and Ridge

Each request fits one dense model with alpha 1 and predicts 32 fresh rows.
The raw [measurements](macos-arm64.json) include the compiler and library
versions, all samples, and the BLAS control where only the Gram product
changes. This run used an Apple M1 Pro and Blood 0.0.26.

| Training matrix | sklearn pipeline | Blood via Python | Blood via Node and Wasm |
| --- | ---: | ---: | ---: |
| 252 × 8 | 639 µs | 44 µs | 36 µs |
| 2,520 × 8 | 901 µs | 314 µs | 314 µs |
| 2,520 × 32 | 1.35 ms | 1.26 ms | 2.31 ms |
| 2,520 × 64 | 3.04 ms | 3.70 ms | 4.83 ms |

These are medians across 15 batches after six warm-ups. Inputs, imports
and Wasm instantiation are outside the timers. The Python and Node
benchmark clients call the low-level generated adapters. They include
bridge transfer and model output. The sklearn pipeline performs more
general validation and uses its Cholesky solver. It leads on the widest
matrix in this run. These timings describe one machine and one workload.

Reproduce from the repository root after the normal build and test setup.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
PYTHONPATH=. python3 benchmarks/bench.py build
```

The runner checks predictions against sklearn and writes `build/bench.json`.
