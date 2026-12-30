#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=${OUT:-build}
case $(uname -s) in
  Darwin) ext=dylib ;;
  Linux) ext=so ;;
  *) echo 'Unsupported native platform' >&2; exit 1 ;;
esac
export PYTHONPATH="$PWD" BLOOD_MATH_LIBRARY="$out/bmath.$ext"
scripts/smoke.sh "$out"
python3 tests/parity.py
python3 tests/check.py "$out"
scripts/package.sh
