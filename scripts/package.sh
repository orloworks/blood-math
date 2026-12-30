#!/usr/bin/env bash
# Verify installed packages in isolation before copying them into the output.
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
out=$(cd "${OUT:-build}" && pwd)
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
py=$stage/python/blood_math
js=$stage/js
native=$stage/native
mkdir -p "$py/_bridge" "$js/_bridge" "$stage/packages" "$stage/check" "$native"
case $(uname -s) in
  Darwin) ext=dylib ;;
  Linux) ext=so ;;
  *) echo 'Unsupported native platform' >&2; exit 1 ;;
esac
cp packaging/{pyproject.toml,setup.py} "$stage/python/"
cp blood_math/*.py "$out"/{bmath.h,bmath."$ext",version.txt} "$py/"
cp blood_math/_bridge/{*.py,_accelerated.c,LICENSE} "$py/_bridge/"
cp packaging/package.json js/index.{mjs,d.mts} "$out"/{bmath.wasm,version.txt} "$js/"
cp js/_bridge/{*.mjs,*.d.mts,LICENSE} "$js/_bridge/"
cp examples/example.c "$out"/{bmath.h,bmath."$ext",version.txt} "$native/"
for dest in "$stage/python" "$js" "$native"; do
  mkdir -p "$dest/blas"
  cp blas/LICENSE "$dest/blas/"
  cp LICENSE NOTICE "$dest/"
done
platform="$(uname -s)-$(uname -m)"
COPYFILE_DISABLE=1 tar -czf "$stage/packages/blood-math-$platform.tar.gz" -C "$native" .
python3 -m pip wheel --disable-pip-version-check --no-deps -q -w "$stage/packages" "$stage/python"
(cd "$js" && npm pack --silent --pack-destination "$stage/packages")
cd "$stage/check"
unset BLOOD_MATH_LIBRARY
export PYTHONPATH="$stage/check/site"
python3 -m pip install --no-index --no-deps -q --target site "$stage"/packages/*.whl
npm install --prefix "$PWD" --ignore-scripts --no-audit --offline --no-fund "$stage"/packages/*.tgz
cp "$root"/tests/{parity.mjs,parity.py,consumer.mts,adapter.py,exp_reference.py,quantiles.py,nan_reductions.py} .
tsc --strict --noEmit --target es2022 --module nodenext consumer.mts
python3 adapter.py
python3 parity.py --installed
mkdir -p "$out/packages"
cp "$stage"/packages/* "$out/packages/"
(cd "$out/packages" && shasum -a 256 ./*.whl ./*.tar.gz ./*.tgz > SHA256SUMS)
