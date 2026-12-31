#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."
for f in benchmarks/*.js; do
  echo "=== $f ==="
  printf "  node (V8):      "
  node "$f"
  printf "  kodra (JIT):    "
  ./target/release/kodra run "$f"
  printf "  kodra (interp): "
  ./target/release/kodra run --no-jit "$f"
done
