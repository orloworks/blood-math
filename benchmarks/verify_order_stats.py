"""Recompute both-host order-statistic speedups and exact output checks."""

from verify_sweeps import report, verify_grid, verify_timings

SIZES = (
    1,
    8,
    64,
    256,
    1024,
    2047,
    2048,
    2049,
    4095,
    4096,
    4097,
    16384,
    65536,
    262144,
    1048576,
    1048579,
)
CASES = {
    ("median", None, False): "median",
    ("quantile", 0.95, False): "quantile p95",
    ("percentile", 10.0, False): "percentile p10",
    ("quantile", (0.05, 0.5, 0.95), False): "quantile p05/p50/p95",
    ("nanmedian", None, False): "nanmedian",
    ("nanquantile", 0.95, False): "nanquantile p95",
    ("nanpercentile", 10.0, False): "nanpercentile p10",
    ("quantile", 0.75, True): "weighted p75",
}


def validate(row):
    key = (
        row["name"],
        tuple(row["q"]) if isinstance(row["q"], list) else row["q"],
        row["weighted"],
    )
    name = CASES[key]
    return (name, row["size"]), verify_timings(row, 1 + int(row["weighted"]))


def verify(root, *, repeat=False, records_only=False):
    grid = {
        (name, n): dict(workload=name, size=n) for name in CASES.values() for n in SIZES
    }
    expected = [(name, n) for n in SIZES for name in CASES.values()]
    return verify_grid(
        root,
        "order",
        grid,
        expected,
        validate,
        repeat=repeat,
        records_only=records_only,
    )


if __name__ == "__main__":
    report(verify, __doc__)
