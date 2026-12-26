#!/usr/bin/env bash
# Stage 2: hashed (uniform set mapping) Cachegrind at every associativity and
# set count. HASH=0 CG_TAG=-modulo simulates the plain modulo mapping instead.
# Output: cachegrind/<suite>-a<A>$CG_TAG.{db,csv}
source "$(dirname "${BASH_SOURCE[0]}")/00-env.sh"
HASH="${HASH:-1}"; CG_TAG="${CG_TAG:-}"
mkdir -p "$A_CG_DIR"
for suite in "${SUITES[@]}"; do
  for a in "${ASSOCS[@]}"; do
    sizes="$(set_counts | awk -v a="$a" -v b="$BLOCK_BYTES" '{print a*b*$1}' | paste -sd,)"
    db="$A_CG_DIR/$suite-a$a$CG_TAG.db"
    while read -r kernel; do
      echo "[cachegrind] $suite/$kernel ${a}-way${CG_TAG}"
      RAYON_NUM_THREADS="$JOBS" "$RUNNER" -i "$(kernel_path "$suite" "$kernel")" \
        -B "$BLOCK_BYTES" -A "$a" -C "$((a * BLOCK_BYTES * 512))" \
        -b "$BLOCK_BYTES" -c "$LL_BYTES" -a "$LL_ASSOC" --row-align "$ROW_ALIGN" \
        $([[ "$HASH" == 1 ]] && echo --hash) --cache-sizes "$sizes" --no-cooldown -d "$db" > /dev/null
    done < <(suite_kernels "$suite")
    python3 - "$db" "$A_CG_DIR/$suite-a$a$CG_TAG.csv" "$suite" "$a" <<'PY'
import csv, sqlite3, sys
db, out, suite, assoc = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
rows = sqlite3.connect(db).execute(
    "SELECT program, d1_cache_size, d1_miss_count, total_access, process_time FROM records "
    "WHERE d1_associativity = ? ORDER BY program, d1_cache_size", (assoc,)).fetchall()
with open(out, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["suite", "kernel", "assoc", "sets", "cache_bytes", "misses", "total_access", "wall_seconds"])
    for program, size, misses, total, ns in rows:
        name = program.removesuffix(".mlir").removeprefix("const_")
        w.writerow([suite, name, assoc, size // (assoc * 64), size, misses, total, f"{ns/1e9:.3f}"])
PY
    echo "[cachegrind] wrote $A_CG_DIR/$suite-a$a$CG_TAG.csv"
  done
done
