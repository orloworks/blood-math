#!/usr/bin/env bash
# Test the pure library as a workspace dependency without the FFI package.
set -euo pipefail
cd "$(dirname "$0")/.."
export BLOOD_TOOLCHAIN=local
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
cp -R bmath blas "$stage/"
mkdir "$stage/demo"
cp examples/consumer.blood "$stage/demo/"
echo 'Workspace { members: ["blas", "bmath", "demo"] }' > "$stage/workspace.blood"
echo 'Package { name: "demo", caps: [], deps: [Dep { name: "bmath", caps: [] }] }' > "$stage/demo/package.blood"
cd "$stage"
"${BLOOD:-blood}" test --release
