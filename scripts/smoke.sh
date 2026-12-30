#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
dir=${1:-build}
case $(uname -s) in
  Darwin) ext=dylib; link="-Wl,-rpath,@loader_path" ;;
  Linux) ext=so; link="-Wl,-rpath,\$ORIGIN" ;;
  *) exit 2 ;;
esac
cc -I"$dir" -O2 -Wall -Wextra -Werror examples/example.c "$link" "$dir/bmath.$ext" -lm -o "$dir/example"
"$dir/example"
node examples/example.mjs "$dir/bmath.wasm"
