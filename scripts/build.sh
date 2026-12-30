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
python3 scripts/generate.py
"$compiler" check
"$compiler" lint
"$compiler" test --release
"$compiler" build bridge --release --emit cdylib --emit-header "$out/bmath.h" -o "$out/bmath.$ext"
"$compiler" build bridge --release --emit cdylib --target wasm32-unknown-unknown -o "$out/bmath.wasm"
stage=$(mktemp -d "$out/bindings.XXXXXX")
trap 'rm -rf "$stage"' EXIT
# The pinned generator is source-only and works without a network connection.
bridge=${BLOOD_BRIDGE_SRC:-}
if [[ -z "$bridge" ]]; then
  shasum -a 256 -c vendor/blood-bridge.sha256
  bridge="$stage/bridge"
  mkdir -p "$bridge"
  tar -xzf vendor/blood-bridge.tar.gz -C "$bridge"
fi
python3 scripts/generate.py --bridge "$bridge"
