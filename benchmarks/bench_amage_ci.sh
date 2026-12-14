#!/usr/bin/env bash
set -euo pipefail

# Syncs amage-kodra to /tmp/kodra-bench on amage-ci (isolated from /srv/ci and all CI slots),
# builds the native Ubuntu 24.04 AMD EPYC release binary, and runs benchmarks/bench_report.sh
# against the host's Node v24 (V8) and Bun (JSC).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
REMOTE_HOST="${AMAGE_CI_HOST:-amage-ci}"
REMOTE_DIR="${AMAGE_CI_BENCH_DIR:-/tmp/kodra-bench}"
EXTRA_ARGS=("$@")

echo "[bench_amage_ci] Checking remote host '$REMOTE_HOST' loadavg..." >&2
ssh -o BatchMode=yes -o ConnectTimeout=10 "$REMOTE_HOST" '
  echo "  host=$(hostname) kernel=$(uname -r) nproc=$(nproc) loadavg=$(cat /proc/loadavg)" >&2
'

echo "[bench_amage_ci] Syncing source tree to $REMOTE_HOST:$REMOTE_DIR (excluding target/.git)..." >&2
ssh -o BatchMode=yes "$REMOTE_HOST" "mkdir -p '$REMOTE_DIR'"
rsync -az --delete \
  --exclude '/target' \
  --exclude '/.git' \
  --exclude '*.profraw' \
  "$REPO_ROOT/" "$REMOTE_HOST:$REMOTE_DIR/"

echo "[bench_amage_ci] Building kodra release binary natively on $REMOTE_HOST (AMD EPYC, Ubuntu 24.04)..." >&2
ssh -o BatchMode=yes "$REMOTE_HOST" bash -s -- "$REMOTE_DIR" <<'REMOTE_BUILD'
set -euo pipefail
REMOTE_DIR="$1"
RUST_BIN="/srv/mago-build/rustup/toolchains/1.99.1-x86_64-unknown-linux-gnu/bin"
export PATH="$RUST_BIN:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export CARGO_HOME="/tmp/kodra-bench-cargo"
export CARGO_TARGET_DIR="$REMOTE_DIR/target"
mkdir -p "$CARGO_HOME"
cd "$REMOTE_DIR"
nice -n 5 cargo build --release -p kodra-cli --bin kodra 1>&2
REMOTE_BUILD

echo "[bench_amage_ci] Running bench_report.sh on $REMOTE_HOST..." >&2
# Forward optional arguments safely
Q_ARGS=""
for a in "${EXTRA_ARGS[@]}"; do
  Q_ARGS+=" $(printf '%q' "$a")"
done

ssh -o BatchMode=yes "$REMOTE_HOST" "
  set -euo pipefail
  cd '$REMOTE_DIR'
  chmod +x benchmarks/bench_report.sh
  NODE_BIN=/srv/ci/toolcache/node/24.22.3/x64/bin/node \
  BUN_BIN=/srv/mago-build/bin/bun \
  KODRA_BIN='$REMOTE_DIR/target/release/kodra' \
  ./benchmarks/bench_report.sh $Q_ARGS
"
