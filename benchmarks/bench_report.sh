#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
KODRA_BIN="${KODRA_BIN:-$REPO_ROOT/target/release/kodra}"
NODE_BIN="${NODE_BIN:-node}"
BUN_BIN="${BUN_BIN:-bun}"
BENCH_RUNS="${BENCH_RUNS:-5}"
STARTUP_RUNS="${STARTUP_RUNS:-15}"
SUITE="all"
INCLUDE_INTERP=1
BENCH_FILTER=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --suite)
      SUITE="${2:-all}"
      shift 2
      ;;
    --core)
      SUITE="core"
      shift
      ;;
    --no-interp)
      INCLUDE_INTERP=0
      shift
      ;;
    --runs)
      BENCH_RUNS="${2:-5}"
      shift 2
      ;;
    --startup-runs)
      STARTUP_RUNS="${2:-15}"
      shift 2
      ;;
    --filter)
      BENCH_FILTER="${2:-}"
      shift 2
      ;;
    -h|--help)
      cat <<'USAGE'
Usage: ./benchmarks/bench_report.sh [options]
  --suite <all|core|real>   Benchmark set (default: all = 01..20; core = 01..06; real = 07..20)
  --core                    Alias for --suite core
  --filter <substr>         Only run benchmarks whose basename contains <substr>
  --runs <N>                Alternating runs per benchmark (default: 5)
  --startup-runs <N>        Cold startup spawns (default: 15)
  --no-interp               Skip Kodra Interpreter runs (faster)
Env overrides: KODRA_BIN, NODE_BIN, BUN_BIN
USAGE
      exit 0
      ;;
    *)
      echo "error: unknown option '$1'" >&2
      exit 2
      ;;
  esac
done

if ! command -v "$NODE_BIN" >/dev/null 2>&1; then
  echo "error: '$NODE_BIN' not found in PATH" >&2
  exit 1
fi

if [[ ! -x "$KODRA_BIN" ]]; then
  echo "error: kodra release binary not found or not executable at: $KODRA_BIN" >&2
  echo "hint: build it first with: cargo build --release --bin kodra" >&2
  exit 1
fi

HAS_BUN=0
BUN_VER=""
if command -v "$BUN_BIN" >/dev/null 2>&1; then
  HAS_BUN=1
  BUN_VER="$("$BUN_BIN" --version 2>/dev/null | head -n 1)"
fi

NODE_VER="$("$NODE_BIN" --version)"
KODRA_VER="$("$KODRA_BIN" --version 2>/dev/null | head -n 1 || echo "kodra")"
CPU_MODEL="$(lscpu 2>/dev/null | awk -F: '/Model name/ { gsub(/^[ \t]+/, "", $2); print $2; exit }' || uname -m)"
CPU_CORES="$(nproc 2>/dev/null || echo "?")"
KERNEL_STR="$(uname -sr)"
HOST_STR="$(hostname 2>/dev/null || echo "unknown")"
LOAD_BEFORE="$(awk '{print $1, $2, $3}' /proc/loadavg 2>/dev/null || echo "n/a")"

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

ratio_x() {
  awk -v a="$1" -v b="$2" 'BEGIN {
    if (b <= 0.000001) {
      printf "inf"
    } else {
      printf "%.2fx", a / b
    }
  }'
}

run_bench_once() {
  local t0 t1 out wall_ms parsed_ms key rc=0
  t0="$(date +%s%N)"
  out="$("$@" 2>&1)" || rc=$?
  t1="$(date +%s%N)"
  wall_ms="$(awk -v d="$((t1 - t0))" 'BEGIN { printf "%.3f", d / 1000000.0 }')"

  if [[ $rc -ne 0 ]]; then
    LAST_MS="ERR"
    LAST_KEY="ERR(rc=$rc): ${out//$'\n'/ }"
    return
  fi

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

time_cmd_ms() {
  local t0 t1
  t0="$(date +%s%N)"
  "$@" >/dev/null 2>&1
  t1="$(date +%s%N)"
  awk -v d="$((t1 - t0))" 'BEGIN { printf "%.3f", d / 1000000.0 }'
}

cd "$REPO_ROOT"

shopt -s nullglob
ALL_FILES=(benchmarks/[0-9][0-9]_*.js benchmarks/[0-9][0-9]_*.ts)
shopt -u nullglob

# Sort lexicographically so 01..20 stay ordered across .js and .ts
IFS=$'\n' ALL_FILES=($(printf '%s\n' "${ALL_FILES[@]}" | sort))
unset IFS

BENCH_FILES=()
for f in "${ALL_FILES[@]}"; do
  base="$(basename "$f")"
  num="${base%%_*}"
  if [[ "$SUITE" == "core" && $((10#$num)) -gt 6 ]]; then
    continue
  fi
  if [[ "$SUITE" == "real" && $((10#$num)) -le 6 ]]; then
    continue
  fi
  if [[ -n "$BENCH_FILTER" && "$base" != *"$BENCH_FILTER"* ]]; then
    continue
  fi
  BENCH_FILES+=("$f")
done

if [[ ${#BENCH_FILES[@]} -eq 0 ]]; then
  echo "error: no benchmark files matched in $REPO_ROOT/benchmarks" >&2
  exit 1
fi

TITLE_RUNTIMES="V8 (Node $NODE_VER)"
if [[ $HAS_BUN -eq 1 ]]; then
  TITLE_RUNTIMES="$TITLE_RUNTIMES & JSC (Bun $BUN_VER)"
fi

echo "# Kodra vs $TITLE_RUNTIMES — Real-World Benchmark Report"
echo
echo "- **Host / Hardware**: \`$HOST_STR\` — $CPU_MODEL ($CPU_CORES vCPU), \`$KERNEL_STR\`, loadavg before: \`$LOAD_BEFORE\`"
echo "- **Runtimes**: \`$KODRA_VER\` | Node \`$NODE_VER\`$(if [[ $HAS_BUN -eq 1 ]]; then printf ' | Bun `%s`' "$BUN_VER"; fi)"
echo "- **Methodology**: median of $BENCH_RUNS alternating runs (in-script \`performance.now()\`, excluding warmup & startup); cold startup = median of $STARTUP_RUNS alternating process spawns"
echo '- **Speedup (`Ref / Kodra JIT`)**: values `> 1.00x` mean Kodra JIT is faster than the reference runtime'
echo
echo "## Execution Benchmarks (${#BENCH_FILES[@]} workloads)"
echo

if [[ $HAS_BUN -eq 1 && $INCLUDE_INTERP -eq 1 ]]; then
  echo "| Benchmark | Node $NODE_VER (ms) | Bun $BUN_VER (ms) | Kodra JIT (ms) | Kodra Interp (ms) | V8 / Kodra | Bun / Kodra | Parity |"
  echo "|---|---:|---:|---:|---:|---:|---:|:---:|"
elif [[ $HAS_BUN -eq 1 && $INCLUDE_INTERP -eq 0 ]]; then
  echo "| Benchmark | Node $NODE_VER (ms) | Bun $BUN_VER (ms) | Kodra JIT (ms) | V8 / Kodra | Bun / Kodra | Parity |"
  echo "|---|---:|---:|---:|---:|---:|:---:|"
elif [[ $INCLUDE_INTERP -eq 1 ]]; then
  echo "| Benchmark | Node $NODE_VER (ms) | Kodra JIT (ms) | Kodra Interp (ms) | V8 / Kodra | Interp / JIT | Parity |"
  echo "|---|---:|---:|---:|---:|---:|:---:|"
else
  echo "| Benchmark | Node $NODE_VER (ms) | Kodra JIT (ms) | V8 / Kodra | Parity |"
  echo "|---|---:|---:|---:|:---:|"
fi

SUMMARY_DATA=""

for f in "${BENCH_FILES[@]}"; do
  base="$(basename "$f")"
  name="${base%.*}"
  ext="${base##*.}"
  num="${base%%_*}"

  v8_times=()
  bun_times=()
  jit_times=()
  int_times=()
  v8_key=""
  bun_key=""
  jit_key=""
  int_key=""
  parity="OK"

  for ((r = 1; r <= BENCH_RUNS; r++)); do
    run_bench_once "$NODE_BIN" "$f"
    v8_times+=("$LAST_MS")
    if [[ -z "$v8_key" ]]; then v8_key="$LAST_KEY"; elif [[ "$v8_key" != "$LAST_KEY" ]]; then parity="DIFF"; fi

    if [[ $HAS_BUN -eq 1 ]]; then
      run_bench_once "$BUN_BIN" run "$f"
      bun_times+=("$LAST_MS")
      if [[ -z "$bun_key" ]]; then bun_key="$LAST_KEY"; elif [[ "$bun_key" != "$LAST_KEY" ]]; then parity="DIFF"; fi
    fi

    run_bench_once "$KODRA_BIN" run "$f"
    jit_times+=("$LAST_MS")
    if [[ -z "$jit_key" ]]; then jit_key="$LAST_KEY"; elif [[ "$jit_key" != "$LAST_KEY" ]]; then parity="DIFF"; fi

    if [[ $INCLUDE_INTERP -eq 1 ]]; then
      run_bench_once "$KODRA_BIN" run --no-jit "$f"
      int_times+=("$LAST_MS")
      if [[ -z "$int_key" ]]; then int_key="$LAST_KEY"; elif [[ "$int_key" != "$LAST_KEY" ]]; then parity="DIFF"; fi
    fi
  done

  if [[ "$v8_key" != "$jit_key" ]]; then
    parity="DIFF"
  fi
  if [[ $HAS_BUN -eq 1 && "$v8_key" != "$bun_key" ]]; then
    parity="DIFF"
  fi
  if [[ $INCLUDE_INTERP -eq 1 && "$v8_key" != "$int_key" ]]; then
    parity="DIFF"
  fi

  if [[ "$parity" != "OK" ]]; then
    echo "WARN parity mismatch on $base: node=[$v8_key] bun=[$bun_key] jit=[$jit_key] interp=[$int_key]" >&2
  fi

  v8_med="$(median_ms "${v8_times[@]}")"
  jit_med="$(median_ms "${jit_times[@]}")"
  v8_vs_jit="$(ratio_x "$v8_med" "$jit_med")"

  bun_med="-"
  bun_vs_jit="-"
  if [[ $HAS_BUN -eq 1 ]]; then
    bun_med="$(median_ms "${bun_times[@]}")"
    bun_vs_jit="$(ratio_x "$bun_med" "$jit_med")"
  fi

  int_med="-"
  int_vs_jit="-"
  if [[ $INCLUDE_INTERP -eq 1 ]]; then
    int_med="$(median_ms "${int_times[@]}")"
    int_vs_jit="$(ratio_x "$int_med" "$jit_med")"
  fi

  label="$name"
  if [[ "$ext" == "ts" ]]; then
    label="$name.ts"
  fi

  if [[ $HAS_BUN -eq 1 && $INCLUDE_INTERP -eq 1 ]]; then
    printf '| `%s` | %s | %s | %s | %s | **%s** | **%s** | %s |\n' \
      "$label" "$v8_med" "$bun_med" "$jit_med" "$int_med" "$v8_vs_jit" "$bun_vs_jit" "$parity"
  elif [[ $HAS_BUN -eq 1 && $INCLUDE_INTERP -eq 0 ]]; then
    printf '| `%s` | %s | %s | %s | **%s** | **%s** | %s |\n' \
      "$label" "$v8_med" "$bun_med" "$jit_med" "$v8_vs_jit" "$bun_vs_jit" "$parity"
  elif [[ $INCLUDE_INTERP -eq 1 ]]; then
    printf '| `%s` | %s | %s | %s | **%s** | %s | %s |\n' \
      "$label" "$v8_med" "$jit_med" "$int_med" "$v8_vs_jit" "$int_vs_jit" "$parity"
  else
    printf '| `%s` | %s | %s | **%s** | %s |\n' \
      "$label" "$v8_med" "$jit_med" "$v8_vs_jit" "$parity"
  fi

  SUMMARY_DATA+="${num}|${label}|${v8_med}|${bun_med}|${jit_med}"$'\n'
done

echo
echo "## Cold Process Startup (median of $STARTUP_RUNS runs)"
echo

if [[ $HAS_BUN -eq 1 ]]; then
  echo "| Workload | Node $NODE_VER (ms) | Bun $BUN_VER (ms) | Kodra JIT (ms) | Kodra Interp (ms) | V8 / Kodra | Bun / Kodra |"
  echo "|---|---:|---:|---:|---:|---:|---:|"
else
  echo "| Workload | Node $NODE_VER (ms) | Kodra JIT (ms) | Kodra Interp (ms) | V8 / Kodra |"
  echo "|---|---:|---:|---:|---:|"
fi

# Startup 1: JS minimal eval
s_v8=(); s_bun=(); s_jit=(); s_int=()
for ((r = 1; r <= STARTUP_RUNS; r++)); do
  s_v8+=("$(time_cmd_ms "$NODE_BIN" -e "1+1")")
  if [[ $HAS_BUN -eq 1 ]]; then s_bun+=("$(time_cmd_ms "$BUN_BIN" -e "1+1")"); fi
  s_jit+=("$(time_cmd_ms "$KODRA_BIN" eval "1+1")")
  s_int+=("$(time_cmd_ms "$KODRA_BIN" eval --no-jit "1+1")")
done
sv8="$(median_ms "${s_v8[@]}")"
sjit="$(median_ms "${s_jit[@]}")"
sint="$(median_ms "${s_int[@]}")"
if [[ $HAS_BUN -eq 1 ]]; then
  sbun="$(median_ms "${s_bun[@]}")"
  printf '| `eval "1+1"` (JS) | %s | %s | %s | %s | **%s** | **%s** |\n' \
    "$sv8" "$sbun" "$sjit" "$sint" "$(ratio_x "$sv8" "$sjit")" "$(ratio_x "$sbun" "$sjit")"
else
  printf '| `eval "1+1"` (JS) | %s | %s | %s | **%s** |\n' \
    "$sv8" "$sjit" "$sint" "$(ratio_x "$sv8" "$sjit")"
fi

# Startup 2: Native TypeScript file cold spawn
TS_TMP="$(mktemp /tmp/kodra_bench_ts_XXXXXX.ts)"
trap 'rm -f "$TS_TMP"' EXIT
cat <<'TSEOF' > "$TS_TMP"
interface Pair { a: number; b: number; }
const add = (p: Pair): number => p.a + p.b;
const out: number = add({ a: 20, b: 22 });
if (out !== 42) throw new Error("bad");
TSEOF

t_v8=(); t_bun=(); t_jit=(); t_int=()
for ((r = 1; r <= STARTUP_RUNS; r++)); do
  t_v8+=("$(time_cmd_ms "$NODE_BIN" "$TS_TMP")")
  if [[ $HAS_BUN -eq 1 ]]; then t_bun+=("$(time_cmd_ms "$BUN_BIN" run "$TS_TMP")"); fi
  t_jit+=("$(time_cmd_ms "$KODRA_BIN" run "$TS_TMP")")
  t_int+=("$(time_cmd_ms "$KODRA_BIN" run --no-jit "$TS_TMP")")
done
tv8="$(median_ms "${t_v8[@]}")"
tjit="$(median_ms "${t_jit[@]}")"
tint="$(median_ms "${t_int[@]}")"
if [[ $HAS_BUN -eq 1 ]]; then
  tbun="$(median_ms "${t_bun[@]}")"
  printf '| `run small.ts` (Native TS) | %s | %s | %s | %s | **%s** | **%s** |\n' \
    "$tv8" "$tbun" "$tjit" "$tint" "$(ratio_x "$tv8" "$tjit")" "$(ratio_x "$tbun" "$tjit")"
else
  printf '| `run small.ts` (Native TS) | %s | %s | %s | **%s** |\n' \
    "$tv8" "$tjit" "$tint" "$(ratio_x "$tv8" "$tjit")"
fi

echo
echo "## Summary & Bottleneck Map"
echo
printf '%s' "$SUMMARY_DATA" | awk -F'|' -v has_bun="$HAS_BUN" '
NF >= 5 {
  num = $1 + 0
  name = $2
  v8 = $3 + 0
  bun = ($4 == "-" ? 0 : $4 + 0)
  jit = $5 + 0
  if (jit <= 0 || v8 <= 0) next

  rv8 = v8 / jit
  n_all++
  log_v8_all += log(rv8)
  if (rv8 >= 1.0) wins_v8_all++

  if (num <= 6) {
    n_core++
    log_v8_core += log(rv8)
    if (rv8 >= 1.0) wins_v8_core++
  } else {
    n_real++
    log_v8_real += log(rv8)
    if (rv8 >= 1.0) wins_v8_real++
  }

  if (has_bun == 1 && bun > 0) {
    rbun = bun / jit
    log_bun_all += log(rbun)
    if (rbun >= 1.0) wins_bun_all++
    if (num <= 6) {
      log_bun_core += log(rbun)
      if (rbun >= 1.0) wins_bun_core++
    } else {
      log_bun_real += log(rbun)
      if (rbun >= 1.0) wins_bun_real++
    }
  }

  names[n_all] = name
  ratios_v8[n_all] = rv8
  v8_arr[n_all] = v8
  jit_arr[n_all] = jit
}
END {
  if (n_all == 0) exit
  printf "- **Overall vs V8 (Node)**: **%d / %d wins**, geomean = **%.2fx**\n", wins_v8_all, n_all, exp(log_v8_all / n_all)
  if (n_core > 0 && n_real > 0) {
    printf "  - Core (01..06): **%d / %d wins**, geomean = **%.2fx**\n", wins_v8_core, n_core, exp(log_v8_core / n_core)
    printf "  - Real-World (07..20): **%d / %d wins**, geomean = **%.2fx**\n", wins_v8_real, n_real, exp(log_v8_real / n_real)
  }
  if (has_bun == 1) {
    printf "- **Overall vs JSC (Bun)**: **%d / %d wins**, geomean = **%.2fx**\n", wins_bun_all, n_all, exp(log_bun_all / n_all)
    if (n_core > 0 && n_real > 0) {
      printf "  - Core (01..06): **%d / %d wins**, geomean = **%.2fx**\n", wins_bun_core, n_core, exp(log_bun_core / n_core)
      printf "  - Real-World (07..20): **%d / %d wins**, geomean = **%.2fx**\n", wins_bun_real, n_real, exp(log_bun_real / n_real)
    }
  }

  # Simple insertion sort by ratios_v8 ascending (worst bottlenecks first)
  for (i = 1; i <= n_all; i++) idx[i] = i
  for (i = 2; i <= n_all; i++) {
    key = idx[i]
    j = i - 1
    while (j >= 1 && ratios_v8[idx[j]] > ratios_v8[key]) {
      idx[j + 1] = idx[j]
      j--
    }
    idx[j + 1] = key
  }

  print ""
  print "### Slowest Workloads vs V8 (Priority Optimization Targets)"
  limit = (n_all < 6 ? n_all : 6)
  for (i = 1; i <= limit; i++) {
    k = idx[i]
    if (ratios_v8[k] < 1.0) {
      printf "%d. `%s`: Kodra **%.2f ms** vs V8 **%.2f ms** (**%.2fx slower**, ratio %.2fx)\n", i, names[k], jit_arr[k], v8_arr[k], 1.0 / ratios_v8[k], ratios_v8[k]
    } else {
      printf "%d. `%s`: Kodra **%.2f ms** vs V8 **%.2f ms** (**%.2fx faster**)\n", i, names[k], jit_arr[k], v8_arr[k], ratios_v8[k]
    }
  }
}
'

LOAD_AFTER="$(awk '{print $1, $2, $3}' /proc/loadavg 2>/dev/null || echo "n/a")"
echo
echo "- **Loadavg after**: \`$LOAD_AFTER\`"
