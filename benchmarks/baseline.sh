#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
rev=90b6dda03896a30bf6709f35e1cfc691dcd70d42
base="$PWD/build/baseline"
mkdir -p build
stage=$(mktemp -d "$PWD/build/baseline.XXXXXX")
trap 'rm -rf "$stage"' EXIT
git archive "$rev" | tar -x -C "$stage"
(cd "$stage" && OUT=build scripts/build.sh)
mkdir -p "$base"
cp -R "$stage"/{blood_math,js,build} "$base/"
echo "$rev" > "$base/revision"
