#!/usr/bin/env bash
# Stage 3: Dinero IV. The runner emits, from the same MLIR loop tree, a native
# generator that streams the access sequence as Dinero binary records (logical
# byte offsets over a block-aligned concatenation of the arrays; see
# `cachegrind-runner --help`). Each (kernel, size) pipes the generator into
# dineroIV, fully associative LRU with write-allocate, so nothing but the
# source-level access order enters the simulation.
# Output: dinero/<suite>.csv
source "$(dirname "${BASH_SOURCE[0]}")/00-env.sh"

mkdir -p "$DINERO_DIR/build"
[[ -x "$DINERO" ]] || command -v "$DINERO" >/dev/null || { echo "dineroIV not found (DINERO=$DINERO)" >&2; exit 1; }

dinero_one() {
  local suite="$1" kernel="$2" size="$3" exe="$4" out="$5"
  local assoc=$(( size / BLOCK_BYTES )) start end stats
  start=$(date +%s%N)
  set -o pipefail
  stats="$("$exe" | "$DINERO" -l1-dsize "$size" -l1-dbsize "$BLOCK_BYTES" -l1-dassoc "$assoc" \
      -l1-drepl l -l1-dfetch d -l1-dwalloc a -l1-dwback a -informat b \
      | awk '/^ Demand Fetches/ {f=$3} /^ Demand Misses/ {m=$3} END {print f, m}')" \
    || { echo "[dinero] FAILED $suite/$kernel @ $size bytes: generator or dineroIV exited non-zero" >&2; exit 1; }
  end=$(date +%s%N)
  if [[ -z "$stats" || "${stats% *}" == "0" ]]; then
    echo "[dinero] FAILED $suite/$kernel @ $size bytes (no fetches reported)" >&2; exit 1
  fi
  printf '%s,%s,%d,%s,%s,%s\n' "$suite" "$kernel" "$size" "${stats#* }" "${stats% *}" \
    "$(awk -v a="$start" -v b="$end" 'BEGIN{printf "%.3f", (b-a)/1e9}')" > "$out"
}
export -f dinero_one
export DINERO BLOCK_BYTES

for suite in "${SUITES[@]}"; do
  csv="$DINERO_DIR/$suite.csv"
  jobs_file="$DINERO_DIR/build/$suite.jobs"; : > "$jobs_file"
  while read -r kernel; do
    input="$(kernel_path "$suite" "$kernel")"
    exe="$DINERO_DIR/build/$suite-$kernel"
    echo "[dinero] building trace generator $suite/$kernel"
    "$RUNNER" -i "$input" -B "$BLOCK_BYTES" -C "$MAX_CACHE_BYTES" -b "$BLOCK_BYTES" \
      -c "$LL_BYTES" -a "$LL_ASSOC" --row-align "$ROW_ALIGN" --emit-trace-program "$exe" \
      --dump-program "$exe.cxx" > /dev/null
    while read -r size; do
      echo "$suite $kernel $size $exe $DINERO_DIR/build/$suite-$kernel-$size.row" >> "$jobs_file"
    done < <(dinero_sizes)
  done < <(suite_kernels "$suite")
  echo "[dinero] simulating $(wc -l < "$jobs_file") (kernel, size) points for $suite on $JOBS cores"
  # Largest caches first: their linear LRU walks dominate the wall clock.
  sort -k3,3nr "$jobs_file" | xargs -r -P "$JOBS" -L 1 bash -c 'dinero_one "$@"' _
  # Assemble from every kernel that has rows (not only the KERNELS_ONLY
  # subset), so a partial re-run refreshes the CSV without dropping others.
  echo "suite,kernel,cache_bytes,misses,total_access,wall_seconds" > "$csv"
  while read -r kernel; do
    while read -r size; do
      row="$DINERO_DIR/build/$suite-$kernel-$size.row"; [[ -f "$row" ]] && cat "$row"
    done < <(dinero_sizes)
  done < <(KERNELS_ONLY= suite_kernels "$suite") >> "$csv"
  echo "[dinero] wrote $csv"
done
