#!/usr/bin/env bash
# Stage 2 (run on the GB10): compile every emitted program with clang and read
# the Cortex-X925 L1D PMU events over REPEATS runs pinned to one X925 core.
# The emitted programs are stackless and freestanding, so every counted access
# is one of the kernel's own (plus the exit stub).
# Output: results/gb10.csv  (suite,kernel,run,l1d_cache,l1d_cache_refill,seconds)
set -euo pipefail
HW_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PERF="${PERF:-/usr/lib/linux-tools-6.8.0-137/perf}"   # the Ubuntu wrapper has no perf for kernel 7.0; the 6.8 build works
CORE="${CORE:-5}"            # an X925 core (3.9 GHz) on the GB10
REPEATS="${REPEATS:-3}"
# The GB10 exposes one PMU per cluster; armv8_pmuv3_1 is the Cortex-X925 cluster.
PMU="${PMU:-armv8_pmuv3_1}"
# User-mode only (:u): the programs are static and freestanding, so nothing
# but the kernel's own accesses (and the exit stub) is counted.
EVENTS="${EVENTS:-$PMU/l1d_cache/u,$PMU/l1d_cache_refill/u}"
mkdir -p "$HW_DIR/results" "$HW_DIR/build"
csv="$HW_DIR/results/gb10.csv"
echo "suite,kernel,run,l1d_cache,l1d_cache_refill,seconds" > "$csv"
for src in "$HW_DIR"/programs/*.cxx; do
  name="$(basename "$src" .cxx)"; suite="${name%%-*}"; kernel="${name#*-}"
  exe="$HW_DIR/build/$name"
  clang++ -O2 -static -nostdlib -fno-stack-protector -fno-pic -ffreestanding "$src" -o "$exe"
  for run in $(seq 1 "$REPEATS"); do
    # taskset outside perf: perf counts only the exec'd program, not taskset.
    out="$(taskset -c "$CORE" "$PERF" stat -x, -e "$EVENTS" "$exe" 2>&1 >/dev/null)"
    l1="$(echo "$out" | awk -F, '$3 ~ /l1d_cache\/u$/{print $1}')"
    rf="$(echo "$out" | awk -F, '$3 ~ /l1d_cache_refill\/u$/{print $1}')"
    secs="$( { /usr/bin/time -f %e taskset -c "$CORE" "$exe" ; } 2>&1 | tail -1 )"
    [[ -n "$l1" && -n "$rf" ]] || { echo "no counters for $name: $out" >&2; exit 1; }
    echo "$suite,$kernel,$run,$l1,$rf,$secs" >> "$csv"
  done
  echo "[gb10] $name: refills $rf / $l1"
done
echo "[gb10] wrote $csv"
