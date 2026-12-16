#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

DEFAULT_NODE="/home/ian/.local/opt/bench-runtimes/node-v26.15.0-linux-x64/bin/node"
DEFAULT_BUN="/home/ian/.local/opt/bench-runtimes/bun-linux-x64/bun"

KODRA_BIN="${KODRA_BIN:-$REPO_ROOT/target/release/kodra}"
if [[ -z "${NODE_BIN:-}" ]]; then
  if [[ -x "$DEFAULT_NODE" ]]; then NODE_BIN="$DEFAULT_NODE"; else NODE_BIN="node"; fi
fi
if [[ -z "${BUN_BIN:-}" ]]; then
  if [[ -x "$DEFAULT_BUN" ]]; then BUN_BIN="$DEFAULT_BUN"; else BUN_BIN="bun"; fi
fi

SUITE="all"
RW_RUNS="${RW_RUNS:-5}"
LONG_RUNS="${LONG_RUNS:-3}"
TIMEOUT_SEC="${TIMEOUT_SEC:-120}"
BENCH_FILTER=""
STRICT_PARITY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --suite)
      SUITE="${2:-all}"
      shift 2
      ;;
    --realworld-runs)
      RW_RUNS="${2:-5}"
      shift 2
      ;;
    --long-runs)
      LONG_RUNS="${2:-3}"
      shift 2
      ;;
    --runs)
      RW_RUNS="${2:-5}"
      LONG_RUNS="${2:-3}"
      shift 2
      ;;
    --timeout)
      TIMEOUT_SEC="${2:-120}"
      shift 2
      ;;
    --filter)
      BENCH_FILTER="${2:-}"
      shift 2
      ;;
    --strict-parity)
      STRICT_PARITY=1
      shift
      ;;
    -h|--help)
      cat <<'USAGE'
Usage: ./benchmarks/bench_realworld.sh [options]
  --suite <all|realworld|long>  Suite to run (default: all)
  --realworld-runs <N>          Alternating runs for R1..R6 (default: 5)
  --long-runs <N>               Alternating runs for L1..L6 (default: 3)
  --runs <N>                    Override both run counts
  --timeout <sec>               Per-invocation timeout in seconds (default: 120)
  --filter <substr>             Only run benchmarks whose basename contains <substr>
  --strict-parity               Exit non-zero if any benchmark fails or mismatches parity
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
  echo "error: '$NODE_BIN' not found" >&2
  exit 1
fi
if [[ ! -x "$KODRA_BIN" ]]; then
  echo "error: kodra binary not executable at '$KODRA_BIN'" >&2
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
      if (NR == 0) { printf "ERR"; exit }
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
    if (a == "ERR" || b == "ERR" || a == "TIMEOUT" || b == "TIMEOUT" || a == "-" || b == "-") {
      printf "-"
    } else if ((b + 0) <= 0.000001) {
      printf "inf"
    } else {
      printf "%.2fx", (a + 0) / (b + 0)
    }
  }'
}

run_once() {
  local t0 t1 out wall_ms parsed_ms key rc=0
  t0="$(date +%s%N)"
  if command -v timeout >/dev/null 2>&1; then
    out="$(timeout "$TIMEOUT_SEC" "$@" 2>&1)" || rc=$?
  else
    out="$("$@" 2>&1)" || rc=$?
  fi
  t1="$(date +%s%N)"
  wall_ms="$(awk -v d="$((t1 - t0))" 'BEGIN { printf "%.3f", d / 1000000.0 }')"

  if [[ $rc -eq 124 ]]; then
    LAST_MS="TIMEOUT"
    LAST_KEY="TIMEOUT(>${TIMEOUT_SEC}s)"
    LAST_ERR="Timed out after ${TIMEOUT_SEC}s"
    return
  fi
  if [[ $rc -ne 0 ]]; then
    local first_err
    first_err="$(printf '%s\n' "$out" | awk 'NF { print; exit }' | cut -c1-180)"
    LAST_MS="ERR"
    LAST_KEY="ERR(rc=$rc)"
    LAST_ERR="$first_err"
    return
  fi

  local last_line
  last_line="$(printf '%s\n' "$out" | awk 'NF { line = $0 } END { print line }')"
  if [[ "$last_line" =~ ^(.*)[[:space:]]+([0-9]+(\.[0-9]+)?)ms$ ]]; then
    key="${BASH_REMATCH[1]}"
    parsed_ms="${BASH_REMATCH[2]}"
    LAST_MS="$parsed_ms"
    LAST_KEY="$key"
    LAST_ERR=""
  else
    local first_err
    first_err="$(printf '%s\n' "$out" | awk 'NF { print; exit }' | cut -c1-180)"
    LAST_MS="ERR"
    LAST_KEY="ERR(rc=$rc,no-timing)"
    LAST_ERR="${first_err:-missing benchmark output line} (rc=$rc)"
  fi
}

lib_label_for() {
  case "$1" in
    R1_*) echo '`zod@4.6.7`' ;;
    R2_*) echo '`marked@18.4.2`' ;;
    R3_*) echo '`acorn@8.19.2`' ;;
    R4_*) echo '`superjson@2.2.7`' ;;
    R5_*) echo '`jose@6.3.1`' ;;
    R6_*) echo '`yaml@2.9.1`' ;;
    *) echo '-' ;;
  esac
}

cd "$REPO_ROOT"

TITLE_RUNTIMES="V8 (Node $NODE_VER)"
if [[ $HAS_BUN -eq 1 ]]; then
  TITLE_RUNTIMES="$TITLE_RUNTIMES & JSC (Bun $BUN_VER)"
fi

echo "# Kodra vs $TITLE_RUNTIMES — Real-World Libraries & Steady-State Report"
echo
echo "- **Host / Hardware**: \`$HOST_STR\` — $CPU_MODEL ($CPU_CORES vCPU), \`$KERNEL_STR\`, loadavg before: \`$LOAD_BEFORE\`"
echo "- **Runtimes**: \`$KODRA_VER\` | Node \`$NODE_VER\`$(if [[ $HAS_BUN -eq 1 ]]; then printf ' | Bun `%s`' "$BUN_VER"; fi)"
echo "- **Methodology**: median of alternating runs (R1..R6 = $RW_RUNS runs, L1..L6 = $LONG_RUNS runs; in-script \`performance.now()\` after warmup, per-run timeout ${TIMEOUT_SEC}s)"
echo '- **Speedup (`Ref / Kodra JIT`)**: values `> 1.00x` mean Kodra JIT is faster than the reference runtime'
echo

SUMMARY_DATA=""
FAILURE_NOTES=""
ANY_FAIL=0

run_suite_group() {
  local group_id="$1"
  local group_title="$2"
  local runs="$3"
  local show_lib="$4"
  shift 4
  local files=("$@")

  if [[ ${#files[@]} -eq 0 ]]; then
    return
  fi

  echo "## $group_title (${#files[@]} workloads, median of $runs runs)"
  echo
  if [[ "$show_lib" == "1" ]]; then
    if [[ $HAS_BUN -eq 1 ]]; then
      echo "| Benchmark | Library | Node $NODE_VER (ms) | Bun $BUN_VER (ms) | Kodra JIT (ms) | V8 / Kodra | Bun / Kodra | Parity |"
      echo "|---|---|---:|---:|---:|---:|---:|:---:|"
    else
      echo "| Benchmark | Library | Node $NODE_VER (ms) | Kodra JIT (ms) | V8 / Kodra | Parity |"
      echo "|---|---|---:|---:|---:|:---:|"
    fi
  else
    if [[ $HAS_BUN -eq 1 ]]; then
      echo "| Benchmark | Node $NODE_VER (ms) | Bun $BUN_VER (ms) | Kodra JIT (ms) | V8 / Kodra | Bun / Kodra | Parity |"
      echo "|---|---:|---:|---:|---:|---:|:---:|"
    else
      echo "| Benchmark | Node $NODE_VER (ms) | Kodra JIT (ms) | V8 / Kodra | Parity |"
      echo "|---|---:|---:|---:|:---:|"
    fi
  fi

  for f in "${files[@]}"; do
    local base name lib_col
    base="$(basename "$f")"
    name="${base%.*}"
    lib_col="$(lib_label_for "$base")"

    local v8_times=() bun_times=() jit_times=()
    local v8_key="" bun_key="" jit_key=""
    local v8_err="" bun_err="" jit_err=""
    local kodra_failed=0

    for ((r = 1; r <= runs; r++)); do
      run_once "$NODE_BIN" "$f"
      if [[ "$LAST_MS" == "ERR" || "$LAST_MS" == "TIMEOUT" ]]; then
        v8_err="$LAST_ERR"
        v8_key="$LAST_KEY"
      else
        v8_times+=("$LAST_MS")
        if [[ -z "$v8_key" ]]; then v8_key="$LAST_KEY"; elif [[ "$v8_key" != "$LAST_KEY" ]]; then v8_err="non-deterministic"; fi
      fi

      if [[ $HAS_BUN -eq 1 ]]; then
        run_once "$BUN_BIN" run "$f"
        if [[ "$LAST_MS" == "ERR" || "$LAST_MS" == "TIMEOUT" ]]; then
          bun_err="$LAST_ERR"
          bun_key="$LAST_KEY"
        else
          bun_times+=("$LAST_MS")
          if [[ -z "$bun_key" ]]; then bun_key="$LAST_KEY"; elif [[ "$bun_key" != "$LAST_KEY" ]]; then bun_err="non-deterministic"; fi
        fi
      fi

      # If Kodra errored or timed out on run 1, don't waste N repeated timeouts
      if [[ $kodra_failed -eq 0 ]]; then
        run_once "$KODRA_BIN" run "$f"
        if [[ "$LAST_MS" == "ERR" || "$LAST_MS" == "TIMEOUT" ]]; then
          jit_err="$LAST_ERR"
          jit_key="$LAST_KEY"
          kodra_failed=1
        else
          jit_times+=("$LAST_MS")
          if [[ -z "$jit_key" ]]; then jit_key="$LAST_KEY"; elif [[ "$jit_key" != "$LAST_KEY" ]]; then jit_err="non-deterministic"; fi
        fi
      fi
    done

    local v8_med="ERR" bun_med="-" jit_med="ERR"
    if [[ ${#v8_times[@]} -gt 0 && -z "$v8_err" ]]; then v8_med="$(median_ms "${v8_times[@]}")"; fi
    if [[ $HAS_BUN -eq 1 ]]; then
      if [[ ${#bun_times[@]} -gt 0 && -z "$bun_err" ]]; then bun_med="$(median_ms "${bun_times[@]}")"; else bun_med="ERR"; fi
    fi
    if [[ ${#jit_times[@]} -gt 0 && -z "$jit_err" ]]; then
      jit_med="$(median_ms "${jit_times[@]}")"
    elif [[ "$jit_key" == TIMEOUT* ]]; then
      jit_med="TIMEOUT"
    fi

    local parity="OK"
    if [[ -n "$v8_err" ]]; then
      parity="NODE_ERR"
      ANY_FAIL=1
      FAILURE_NOTES+="- \`$name\` (Node): $v8_err"$'\n'
    elif [[ $HAS_BUN -eq 1 && -n "$bun_err" ]]; then
      parity="BUN_ERR"
      ANY_FAIL=1
      FAILURE_NOTES+="- \`$name\` (Bun): $bun_err"$'\n'
    elif [[ $HAS_BUN -eq 1 && "$v8_key" != "$bun_key" ]]; then
      parity="BUN_DIFF"
      ANY_FAIL=1
      FAILURE_NOTES+="- \`$name\` (Bun mismatch): node=[$v8_key] bun=[$bun_key]"$'\n'
    elif [[ -n "$jit_err" ]]; then
      if [[ "$jit_med" == "TIMEOUT" ]]; then parity="TIMEOUT"; else parity="FAIL (ERR)"; fi
      ANY_FAIL=1
      FAILURE_NOTES+="- \`$name\` (Kodra): \`$jit_err\`"$'\n'
    elif [[ "$v8_key" != "$jit_key" ]]; then
      parity="DIFF"
      ANY_FAIL=1
      FAILURE_NOTES+="- \`$name\` (Kodra mismatch): node=[$v8_key] kodra=[$jit_key]"$'\n'
    fi

    local v8_vs_jit bun_vs_jit
    v8_vs_jit="$(ratio_x "$v8_med" "$jit_med")"
    bun_vs_jit="-"
    if [[ $HAS_BUN -eq 1 ]]; then
      bun_vs_jit="$(ratio_x "$bun_med" "$jit_med")"
    fi

    local v8_fmt="$v8_med" bun_fmt="$bun_med" jit_fmt="$jit_med"
    local rv8_fmt="$v8_vs_jit" rbun_fmt="$bun_vs_jit"
    if [[ "$v8_vs_jit" != "-" ]]; then rv8_fmt="**$v8_vs_jit**"; fi
    if [[ "$bun_vs_jit" != "-" ]]; then rbun_fmt="**$bun_vs_jit**"; fi

    if [[ "$show_lib" == "1" ]]; then
      if [[ $HAS_BUN -eq 1 ]]; then
        printf '| `%s` | %s | %s | %s | %s | %s | %s | %s |\n' \
          "$name" "$lib_col" "$v8_fmt" "$bun_fmt" "$jit_fmt" "$rv8_fmt" "$rbun_fmt" "$parity"
      else
        printf '| `%s` | %s | %s | %s | %s | %s |\n' \
          "$name" "$lib_col" "$v8_fmt" "$jit_fmt" "$rv8_fmt" "$parity"
      fi
    else
      if [[ $HAS_BUN -eq 1 ]]; then
        printf '| `%s` | %s | %s | %s | %s | %s | %s |\n' \
          "$name" "$v8_fmt" "$bun_fmt" "$jit_fmt" "$rv8_fmt" "$rbun_fmt" "$parity"
      else
        printf '| `%s` | %s | %s | %s | %s |\n' \
          "$name" "$v8_fmt" "$jit_fmt" "$rv8_fmt" "$parity"
      fi
    fi

    SUMMARY_DATA+="${group_id}|${name}|${v8_med}|${bun_med}|${jit_med}|${parity}"$'\n'
  done
  echo
}

shopt -s nullglob
RW_ALL=(benchmarks/realworld/R[0-9]_*.mjs benchmarks/realworld/R[0-9]_*.js)
LONG_ALL=(benchmarks/long_running/L[0-9]_*.js benchmarks/long_running/L[0-9]_*.mjs)
shopt -u nullglob

IFS=$'\n'
RW_ALL=($(printf '%s\n' "${RW_ALL[@]}" | sort))
LONG_ALL=($(printf '%s\n' "${LONG_ALL[@]}" | sort))
unset IFS

RW_FILES=()
for f in "${RW_ALL[@]}"; do
  base="$(basename "$f")"
  if [[ -n "$BENCH_FILTER" && "$base" != *"$BENCH_FILTER"* ]]; then continue; fi
  RW_FILES+=("$f")
done

LONG_FILES=()
for f in "${LONG_ALL[@]}"; do
  base="$(basename "$f")"
  if [[ -n "$BENCH_FILTER" && "$base" != *"$BENCH_FILTER"* ]]; then continue; fi
  LONG_FILES+=("$f")
done

if [[ "$SUITE" == "all" || "$SUITE" == "realworld" ]]; then
  run_suite_group "rw" "Real-World External Libraries Parity Suite" "$RW_RUNS" "1" "${RW_FILES[@]}"
fi

if [[ "$SUITE" == "all" || "$SUITE" == "long" ]]; then
  run_suite_group "long" "Long-Running Steady-State Benchmarks (1s-4s)" "$LONG_RUNS" "0" "${LONG_FILES[@]}"
fi

echo "## Summary & Parity Scorecard"
echo
printf '%s' "$SUMMARY_DATA" | awk -F'|' -v has_bun="$HAS_BUN" '
NF >= 6 {
  grp = $1; name = $2; v8 = $3; bun = $4; jit = $5; par = $6
  tot[grp]++
  tot_all++
  if (par == "OK") {
    ok[grp]++
    ok_all++
    rv8 = (v8 + 0) / (jit + 0)
    log_v8[grp] += log(rv8)
    log_v8_all += log(rv8)
    if (rv8 >= 1.0) { wins_v8[grp]++; wins_v8_all++ }
    if (has_bun == 1 && bun != "-" && bun != "ERR") {
      rbun = (bun + 0) / (jit + 0)
      log_bun[grp] += log(rbun)
      log_bun_all += log(rbun)
      if (rbun >= 1.0) { wins_bun[grp]++; wins_bun_all++ }
    }
  }
}
END {
  printf "- **Overall Parity**: **%d / %d OK**\n", ok_all + 0, tot_all + 0
  if (tot["rw"] > 0) {
    printf "  - Real-World Libraries (R1..R6): **%d / %d parity OK**", ok["rw"] + 0, tot["rw"] + 0
    if (ok["rw"] > 0) {
      printf " (passing geomean vs V8: **%.2fx** [%d/%d wins]", exp(log_v8["rw"] / ok["rw"]), wins_v8["rw"] + 0, ok["rw"]
      if (has_bun == 1) printf ", vs Bun: **%.2fx** [%d/%d wins]", exp(log_bun["rw"] / ok["rw"]), wins_bun["rw"] + 0, ok["rw"]
      printf ")"
    }
    print ""
  }
  if (tot["long"] > 0) {
    printf "  - Long-Running Steady-State (L1..L6): **%d / %d parity OK**", ok["long"] + 0, tot["long"] + 0
    if (ok["long"] > 0) {
      printf " (passing geomean vs V8: **%.2fx** [%d/%d wins]", exp(log_v8["long"] / ok["long"]), wins_v8["long"] + 0, ok["long"]
      if (has_bun == 1) printf ", vs Bun: **%.2fx** [%d/%d wins]", exp(log_bun["long"] / ok["long"]), wins_bun["long"] + 0, ok["long"]
      printf ")"
    }
    print ""
  }
  if (ok_all > 0) {
    printf "- **Passing Workloads Combined**: vs V8 **%d / %d wins** (geomean **%.2fx**)", wins_v8_all + 0, ok_all, exp(log_v8_all / ok_all)
    if (has_bun == 1) printf " | vs Bun **%d / %d wins** (geomean **%.2fx**)", wins_bun_all + 0, ok_all, exp(log_bun_all / ok_all)
    print ""
  }
}
'

if [[ -n "$FAILURE_NOTES" ]]; then
  echo
  echo "## Failures & Parity Diagnostics"
  echo
  printf '%s' "$FAILURE_NOTES"
fi

LOAD_AFTER="$(awk '{print $1, $2, $3}' /proc/loadavg 2>/dev/null || echo "n/a")"
echo
echo "- **Loadavg after**: \`$LOAD_AFTER\`"

if [[ $STRICT_PARITY -eq 1 && $ANY_FAIL -ne 0 ]]; then
  exit 1
fi
