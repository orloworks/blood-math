#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export BLOOD_TOOLCHAIN=local
compiler=${BLOOD:-blood}
out=${OUT:-build}
mkdir -p "$out"
case $(uname -s) in
  Darwin) ext=dylib ;;
  Linux) ext=so ;;
  *) echo 'Native builds currently support macOS and Linux.' >&2; exit 1 ;;
esac
"$compiler" --version | tee "$out/version.txt"
"$compiler" check
"$compiler" lint
"$compiler" test --release
stage=$(mktemp -d "$out/bindings.XXXXXX")
trap 'rm -rf "$stage"' EXIT
"$compiler" build bridge --release --emit cdylib --emit-header "$stage/bmath.h" -o "$stage/bmath.$ext"
"$compiler" build bridge --release --emit cdylib --target wasm32-unknown-unknown --emit-header "$stage/bmath.wasm.h" -o "$stage/bmath.wasm"
BLOOD="$compiler" python3 scripts/generate.py --headers "$stage"
mv "$stage"/{bmath.h,bmath."$ext",bmath.wasm} "$out/"
