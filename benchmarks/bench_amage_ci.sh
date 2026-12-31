#!/usr/bin/env bash
set -euo pipefail

# Syncs amage-kodra to a remote Linux SSH benchmark host, builds the native release binary,
# and runs benchmarks/bench_report.sh against the remote host's Node (V8) and Bun (JSC).
#
# Usage:
#   BENCH_REMOTE_HOST=my-bench-host ./benchmarks/bench_amage_ci.sh [bench_report.sh args...]
# Optional env overrides (also supports legacy AMAGE_CI_HOST / AMAGE_CI_BENCH_DIR):
#   BENCH_REMOTE_DIR, BENCH_REMOTE_RUST_BIN, BENCH_REMOTE_NODE_BIN, BENCH_REMOTE_BUN_BIN

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
REMOTE_HOST="${BENCH_REMOTE_HOST:-${AMAGE_CI_HOST:?Set BENCH_REMOTE_HOST (or AMAGE_CI_HOST) to your SSH benchmark target}}"
REMOTE_DIR="${BENCH_REMOTE_DIR:-${AMAGE_CI_BENCH_DIR:-/tmp/kodra-bench}}"
REMOTE_RUST_BIN="${BENCH_REMOTE_RUST_BIN:-}"
REMOTE_NODE_BIN="${BENCH_REMOTE_NODE_BIN:-node}"
REMOTE_BUN_BIN="${BENCH_REMOTE_BUN_BIN:-bun}"
EXTRA_ARGS=("$@")

echo "[bench_remote] Checking remote host '$REMOTE_HOST' loadavg..." >&2
ssh -o BatchMode=yes -o ConnectTimeout=10 "$REMOTE_HOST" '
  echo "  host=$(hostname) kernel=$(uname -r) nproc=$(nproc) loadavg=$(cat /proc/loadavg)" >&2
'

echo "[bench_remote] Syncing source tree to $REMOTE_HOST:$REMOTE_DIR (excluding target/.git)..." >&2
ssh -o BatchMode=yes "$REMOTE_HOST" "mkdir -p $(printf '%q' "$REMOTE_DIR")"
rsync -az --delete \
  --exclude '/target' \
  --exclude '/.git' \
  --exclude '*.profraw' \
  "$REPO_ROOT/" "$REMOTE_HOST:$REMOTE_DIR/"

echo "[bench_remote] Building kodra release binary natively on $REMOTE_HOST..." >&2
ssh -o BatchMode=yes "$REMOTE_HOST" \
  "bash -s -- $(printf '%q' "$REMOTE_DIR") $(printf '%q' "$REMOTE_RUST_BIN")" <<'REMOTE_BUILD'
set -euo pipefail
REMOTE_DIR="${1:?missing REMOTE_DIR}"
REMOTE_RUST_BIN="${2:-}"
if [[ -n "$REMOTE_RUST_BIN" ]]; then
  export PATH="$REMOTE_RUST_BIN:$HOME/.cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
else
  export PATH="$HOME/.cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
fi
export CARGO_HOME="${CARGO_HOME:-/tmp/kodra-bench-cargo}"
export CARGO_TARGET_DIR="$REMOTE_DIR/target"
mkdir -p "$CARGO_HOME"
cd "$REMOTE_DIR"
nice -n 5 cargo build --release -p kodra-cli --bin kodra 1>&2
REMOTE_BUILD

echo "[bench_remote] Running bench_report.sh on $REMOTE_HOST..." >&2
Q_ARGS=""
for a in "${EXTRA_ARGS[@]}"; do
  Q_ARGS+=" $(printf '%q' "$a")"
done

ssh -o BatchMode=yes "$REMOTE_HOST" "
  set -euo pipefail
  cd $(printf '%q' "$REMOTE_DIR")
  chmod +x benchmarks/bench_report.sh
  NODE_BIN=$(printf '%q' "$REMOTE_NODE_BIN") \
  BUN_BIN=$(printf '%q' "$REMOTE_BUN_BIN") \
  KODRA_BIN=$(printf '%q' "$REMOTE_DIR/target/release/kodra") \
  ./benchmarks/bench_report.sh $Q_ARGS
"
