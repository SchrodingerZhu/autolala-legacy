#!/usr/bin/env bash
# Stage 1: transform every fully associative prediction to each associativity
# with `assoc-conv` (Smith's conversion in incomplete-beta form, uniform set
# mapping). Output: predictions/<suite>/<kernel>-a<A>.json (curve over cache
# sizes in lines, from A to footprint + A).
source "$(dirname "${BASH_SOURCE[0]}")/00-env.sh"
mkdir -p "$A_PRED_DIR"
jobs_file="$(mktemp)"; trap 'rm -f "$jobs_file"' EXIT
# assoc-conv evaluates every capacity from A lines to the footprint and is
# O(n^2) in the number of turning points; curves above MAX_POINTS (tensor
# regression: 524k, lu: 186k) are left to the targeted evaluation in
# smith.py, which 40-summarize.py uses for every kernel anyway (the converted
# curves serve as its cross-check).
MAX_POINTS="${MAX_POINTS:-200000}"
for suite in "${SUITES[@]}"; do
  mkdir -p "$A_PRED_DIR/$suite"
  while read -r kernel; do
    points="$(python3 -c "import json;print(len(json.load(open('$FA_PRED_DIR/$suite/$kernel.json'))['miss_ratio_curve']['turning_points']))")"
    if (( points > MAX_POINTS )); then echo "[convert] skipping $suite/$kernel ($points turning points)"; continue; fi
    for a in "${ASSOCS[@]}"; do
      echo "$FA_PRED_DIR/$suite/$kernel.json $A_PRED_DIR/$suite/$kernel-a$a.json $a" >> "$jobs_file"
    done
  done < <(suite_kernels "$suite")
done
# assoc-conv parallelizes internally with Rayon; one thread per process and
# JOBS processes keeps the machine at JOBS threads, not JOBS x cores.
export RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-1}"
echo "[convert] $(wc -l < "$jobs_file") conversions on $JOBS cores"
# Written to a temporary name and renamed, so an interrupted run never leaves
# a partial curve that a later run would take for a finished one.
xargs -r -P "$JOBS" -L 1 bash -c '[[ -f "$2" ]] || { '"$ASSOC_CONV"' -i "$1" -o "$2.tmp" -a "$3" > /dev/null 2>&1 && mv "$2.tmp" "$2"; } || { echo "FAILED $2" >&2; rm -f "$2.tmp"; exit 1; }' _ < "$jobs_file"
echo "[convert] done"
