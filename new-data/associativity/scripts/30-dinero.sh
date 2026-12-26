#!/usr/bin/env bash
# Stage 3: hashed Dinero IV at every associativity: the trace generator records
# permuted block addresses (`--hash --emit-trace-program`), so Dinero's modulo
# set index is uniform exactly as Cachegrind's. The set count is passed through
# D4_NUMSETS (see nix/dineroIV-numsets.patch); -l1-dsize only has to be a
# power of two at least as large as the capacity. Dinero is exact (it replays
# the access sequence), whereas the hashed Cachegrind program carries register
# spills that are counted as references, so Dinero is the primary simulator of
# this data set and Cachegrind the cross-check.
# Output: dinero/<suite>-a<A>.csv
source "$(dirname "${BASH_SOURCE[0]}")/00-env.sh"
mkdir -p "$A_DINERO_DIR/build"
dinero_one() {
  local suite="$1" kernel="$2" assoc="$3" sets="$4" exe="$5" out="$6"
  local size=$(( assoc * BLOCK_BYTES * sets )) start end stats pow2=1
  while (( pow2 < size )); do pow2=$(( pow2 * 2 )); done
  start=$(date +%s%N)
  set -o pipefail
  stats="$("$exe" | D4_NUMSETS="$sets" "$DINERO" -l1-dsize "$pow2" -l1-dbsize "$BLOCK_BYTES" -l1-dassoc "$assoc" \
      -l1-drepl l -l1-dfetch d -l1-dwalloc a -l1-dwback a -informat b \
      | awk '/^ Demand Fetches/ {f=$3} /^ Demand Misses/ {m=$3} END {print f, m}')" \
    || { echo "[dinero] FAILED $suite/$kernel ${assoc}-way S=$sets" >&2; exit 1; }
  end=$(date +%s%N)
  [[ -n "$stats" && "${stats% *}" != "0" ]] || { echo "[dinero] FAILED $suite/$kernel ${assoc}-way S=$sets: no fetches" >&2; exit 1; }
  printf '%s,%s,%d,%d,%d,%s,%s,%s\n' "$suite" "$kernel" "$assoc" "$sets" "$size" "${stats#* }" "${stats% *}" \
    "$(awk -v a="$start" -v b="$end" 'BEGIN{printf "%.3f", (b-a)/1e9}')" > "$out"
}
export -f dinero_one; export DINERO BLOCK_BYTES
for suite in "${SUITES[@]}"; do
  jobs_file="$A_DINERO_DIR/build/$suite.jobs"; : > "$jobs_file"
  while read -r kernel; do
    exe="$A_DINERO_DIR/build/$suite-$kernel-hashed"
    echo "[dinero] building hashed trace generator $suite/$kernel"
    "$RUNNER" -i "$(kernel_path "$suite" "$kernel")" -B "$BLOCK_BYTES" -C "$MAX_CACHE_BYTES" -b "$BLOCK_BYTES" \
      -c "$LL_BYTES" -a "$LL_ASSOC" --row-align "$ROW_ALIGN" --hash --emit-trace-program "$exe" \
      --dump-program "$exe.cxx" > /dev/null
    for a in "${DINERO_ASSOCS[@]}"; do
      while read -r sets; do
        echo "$suite $kernel $a $sets $exe $A_DINERO_DIR/build/$suite-$kernel-a$a-s$sets.row" >> "$jobs_file"
      done < <(set_counts)
    done
  done < <(suite_kernels "$suite")
  echo "[dinero] simulating $(wc -l < "$jobs_file") points for $suite on $JOBS cores"
  sort -k4,4nr "$jobs_file" | xargs -r -P "$JOBS" -L 1 bash -c 'dinero_one "$@"' _
  for a in "${DINERO_ASSOCS[@]}"; do
    csv="$A_DINERO_DIR/$suite-a$a.csv"
    echo "suite,kernel,assoc,sets,cache_bytes,misses,total_access,wall_seconds" > "$csv"
    while read -r kernel; do
      while read -r sets; do
        row="$A_DINERO_DIR/build/$suite-$kernel-a$a-s$sets.row"; [[ -f "$row" ]] && cat "$row"
      done < <(set_counts)
    done < <(KERNELS_ONLY= suite_kernels "$suite") >> "$csv"
    echo "[dinero] wrote $csv"
  done
done
