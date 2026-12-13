#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
KODRA_BIN="${KODRA_BIN:-$REPO_ROOT/target/release/kodra}"
BENCH_RUNS="${BENCH_RUNS:-5}"
STARTUP_RUNS="${STARTUP_RUNS:-15}"

if ! command -v node >/dev/null 2>&1; then
  echo "error: 'node' not found in PATH" >&2
  exit 1
fi

if [[ ! -x "$KODRA_BIN" ]]; then
  echo "error: kodra release binary not found or not executable at: $KODRA_BIN" >&2
  echo "hint: build it first with: cargo build --release --bin kodra" >&2
  exit 1
fi

NODE_VER="$(node --version)"

# Compute median of whitespace/newline-separated numbers (formatted to 2 decimals).
median_ms() {
  printf '%s\n' "$@" | sort -g | awk '
    { vals[NR] = $1 }
    END {
      if (NR == 0) { printf "0.00"; exit }
      if (NR % 2 == 1) {
        med = vals[(NR + 1) / 2]
      } else {
        med = (vals[NR / 2] + vals[NR / 2 + 1]) / 2.0
      }
      printf "%.2f", med
    }
  '
}

# Compute ratio a / b formatted as X.XXx (guards against division by zero).
ratio_x() {
  awk -v a="$1" -v b="$2" 'BEGIN {
    if (b <= 0.000001) {
      printf "inf"
    } else {
      printf "%.2fx", a / b
    }
  }'
}

# Run a benchmark command, capturing both reported in-script ms (fallback: wall ms)
# and the deterministic result prefix (everything before the trailing "<ms>ms").
# Sets globals: LAST_MS, LAST_KEY.
run_bench_once() {
  local t0 t1 out wall_ms parsed_ms key
  t0="$(date +%s%N)"
  out="$("$@" 2>&1)"
  t1="$(date +%s%N)"
  wall_ms="$(awk -v d="$((t1 - t0))" 'BEGIN { printf "%.3f", d / 1000000.0 }')"

  # Extract trailing "<number>ms" from the last non-empty line, if present.
  local last_line
  last_line="$(printf '%s\n' "$out" | awk 'NF { line = $0 } END { print line }')"
  if [[ "$last_line" =~ ^(.*)[[:space:]]+([0-9]+(\.[0-9]+)?)ms$ ]]; then
    key="${BASH_REMATCH[1]}"
    parsed_ms="${BASH_REMATCH[2]}"
  else
    key="$last_line"
    parsed_ms="$wall_ms"
  fi
  LAST_MS="$parsed_ms"
  LAST_KEY="$key"
}

# Time a cold process invocation in milliseconds (wall clock via date +%s%N).
time_cmd_ms() {
  local t0 t1
  t0="$(date +%s%N)"
  "$@" >/dev/null 2>&1
  t1="$(date +%s%N)"
  awk -v d="$((t1 - t0))" 'BEGIN { printf "%.3f", d / 1000000.0 }'
}

cd "$REPO_ROOT"

shopt -s nullglob
BENCH_FILES=(benchmarks/*.js)
shopt -u nullglob

if [[ ${#BENCH_FILES[@]} -eq 0 ]]; then
  echo "error: no benchmarks/*.js files found in $REPO_ROOT" >&2
  exit 1
fi

echo "# Kodra vs V8 (Node $NODE_VER) Benchmark Report"
echo
echo "- **Benchmarks**: median of $BENCH_RUNS alternating runs (in-script \`performance.now()\`, excluding warmup & startup)"
echo "- **Cold startup**: median of $STARTUP_RUNS alternating cold process spawns (wall clock)"
echo '- **Speedup (`V8 / Kodra JIT`)**: values `> 1.00x` mean Kodra JIT is faster than V8'
echo
echo "## Execution Benchmarks"
echo
echo "| Benchmark | Node $NODE_VER (ms) | Kodra JIT (ms) | Kodra Interp (ms) | V8 / Kodra JIT | Interp / JIT | Parity |"
echo "|---|---:|---:|---:|---:|---:|:---:|"

for f in "${BENCH_FILES[@]}"; do
  name="$(basename "$f" .js)"
  v8_times=()
  jit_times=()
  int_times=()
  v8_key=""
  jit_key=""
  int_key=""
  parity="OK"

  for ((r = 1; r <= BENCH_RUNS; r++)); do
    run_bench_once node "$f"
    v8_times+=("$LAST_MS")
    if [[ -z "$v8_key" ]]; then v8_key="$LAST_KEY"; elif [[ "$v8_key" != "$LAST_KEY" ]]; then parity="DIFF"; fi

    run_bench_once "$KODRA_BIN" run "$f"
    jit_times+=("$LAST_MS")
    if [[ -z "$jit_key" ]]; then jit_key="$LAST_KEY"; elif [[ "$jit_key" != "$LAST_KEY" ]]; then parity="DIFF"; fi

    run_bench_once "$KODRA_BIN" run --no-jit "$f"
    int_times+=("$LAST_MS")
    if [[ -z "$int_key" ]]; then int_key="$LAST_KEY"; elif [[ "$int_key" != "$LAST_KEY" ]]; then parity="DIFF"; fi
  done

  if [[ "$v8_key" != "$jit_key" || "$v8_key" != "$int_key" ]]; then
    parity="DIFF"
  fi

  v8_med="$(median_ms "${v8_times[@]}")"
  jit_med="$(median_ms "${jit_times[@]}")"
  int_med="$(median_ms "${int_times[@]}")"
  v8_vs_jit="$(ratio_x "$v8_med" "$jit_med")"
  int_vs_jit="$(ratio_x "$int_med" "$jit_med")"

  printf '| `%s` | %s | %s | %s | **%s** | %s | %s |\n' \
    "$name" "$v8_med" "$jit_med" "$int_med" "$v8_vs_jit" "$int_vs_jit" "$parity"
done

echo
echo "## Cold Process Startup (median of $STARTUP_RUNS runs)"
echo
echo "| Workload | Node $NODE_VER (ms) | Kodra JIT (ms) | Kodra Interp (ms) | V8 / Kodra JIT |"
echo "|---|---:|---:|---:|---:|"

startup_v8=()
startup_jit=()
startup_int=()

for ((r = 1; r <= STARTUP_RUNS; r++)); do
  startup_v8+=("$(time_cmd_ms node -e "1+1")")
  startup_jit+=("$(time_cmd_ms "$KODRA_BIN" eval "1+1")")
  startup_int+=("$(time_cmd_ms "$KODRA_BIN" eval --no-jit "1+1")")
done

sv8_med="$(median_ms "${startup_v8[@]}")"
sjit_med="$(median_ms "${startup_jit[@]}")"
sint_med="$(median_ms "${startup_int[@]}")"
sratio="$(ratio_x "$sv8_med" "$sjit_med")"

printf '| `eval "1+1"` | %s | %s | %s | **%s** |\n' \
  "$sv8_med" "$sjit_med" "$sint_med" "$sratio"
