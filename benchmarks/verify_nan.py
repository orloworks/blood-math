"""Recompute the matched NaN-aware reduction grid from the original samples."""

from verify_sweeps import report, require, verify_grid, verify_timings

# Specify the accepted experiment independently from the timing driver.
OPS = (
    "nansum",
    "nanmean",
    "nanvar",
    "nanstd",
    "nanmin",
    "nanmax",
    "nanargmin",
    "nanargmax",
    "nanprod",
    "nancumsum",
    "nancumprod",
)
SIZES = (8, 15, 16, 17, 64, 127, 128, 129, 1024, 4097, 16384, 65536, 262144, 1048579)
PROFILES = ("complete", "periodic", "random")


def validate(row):
    n, count, profile = row["size"], row["missing"], row["profile"]
    require(
        n in SIZES and profile in PROFILES and row["name"] in OPS, "Unexpected case"
    )
    require(type(count) is int and 0 <= count < n, "Invalid missing count")
    if profile == "complete":
        require(count == 0, "Missing values in complete input")
    if profile == "periodic":
        require(count == len(range(3, n, 7)), "Wrong missing-value period")
    return (row["name"], n, profile), verify_timings(row, 1)


def verify(root, *, repeat=False, records_only=False):
    grid = {
        (name, n, profile): dict(workload=name, size=n, profile=profile)
        for name in OPS
        for n in SIZES
        for profile in PROFILES
    }
    expected = [
        (name, n, profile) for n in SIZES for profile in PROFILES for name in OPS
    ]
    return verify_grid(
        root, "nan", grid, expected, validate, repeat=repeat, records_only=records_only
    )


if __name__ == "__main__":
    report(verify, __doc__)
