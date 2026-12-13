#!/usr/bin/env bash
set -euo pipefail
cd /home/ian/Documents/amage/amage-kodra
for f in benchmarks/*.js; do
  echo "=== $f ==="
  printf "  node (V8):      "
  node "$f"
  printf "  kodra (JIT):    "
  ./target/release/kodra run "$f"
  printf "  kodra (interp): "
  ./target/release/kodra run --no-jit "$f"
done
