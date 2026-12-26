#!/usr/bin/env bash
# Stage 1: derive the fully associative miss-ratio curve of every kernel with
# the analyzer (PREDICT_JOBS-way parallel; see 00-env.sh for why that is 1
# without a Symbolica key).
# Output: predictions/<suite>/<kernel>.json and predictions/timing.csv
source "$(dirname "${BASH_SOURCE[0]}")/00-env.sh"

mkdir -p "$PRED_DIR"
predict_one() {
  local suite="$1" kernel="$2"
  local input out start end rc
  input="$(kernel_path "$suite" "$kernel")"
  mkdir -p "$PRED_DIR/$suite"
  out="$PRED_DIR/$suite/$kernel.json"
  echo "[predict] $suite/$kernel"
  start=$(date +%s%N)
  set +e
  "$ANALYZER" -i "$input" --json -o "$out" "${ANALYZER_FLAGS[@]}" > /dev/null 2> "$out.log"
  rc=$?
  set -e
  end=$(date +%s%N)
  printf '%s,%s,%s,%d\n' "$suite" "$kernel" \
    "$(awk -v a="$start" -v b="$end" 'BEGIN{printf "%.3f", (b-a)/1e9}')" "$rc" > "$out.timing"
  if (( rc != 0 )); then echo "  FAILED $suite/$kernel (rc=$rc), see $out.log"; rm -f "$out"; else rm -f "$out.log"; fi
}
export -f predict_one kernel_path
export ANALYZER PRED_DIR EINSUM_DIR POLYBENCH_DIR
export ANALYZER_FLAGS_STR="${ANALYZER_FLAGS[*]}"
# bash arrays do not survive export; rebuild inside the child.
predict_entry() { ANALYZER_FLAGS=($ANALYZER_FLAGS_STR); predict_one "$@"; }
export -f predict_entry

for suite in "${SUITES[@]}"; do suite_kernels "$suite" | sed "s/^/$suite /"; done \
  | xargs -r -P "$PREDICT_JOBS" -L 1 bash -c 'predict_entry "$@"' _

timing="$PRED_DIR/timing.csv"
echo "suite,kernel,wall_seconds,exit_code" > "$timing"
for suite in "${SUITES[@]}"; do
  while read -r kernel; do
    f="$PRED_DIR/$suite/$kernel.json.timing"
    [[ -f "$f" ]] && cat "$f" >> "$timing" && rm -f "$f"
  done < <(suite_kernels "$suite")
done
echo "[predict] done: $timing"
