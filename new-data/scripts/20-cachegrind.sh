#!/usr/bin/env bash
# Stage 2: Cachegrind. For every kernel the runner transpiles the MLIR loop
# nest to a stackless C++ program (one volatile store per access, arrays
# block-aligned) and runs valgrind --tool=cachegrind once per D1 size in
# cachegrind_sizes, fully associative LRU (associativity = size / line).
# Output: cachegrind/<suite>$CG_TAG.db (sqlite, the runner's schema) and
#         cachegrind/<suite>$CG_TAG.csv (flat export used by the summary/plots).
# CG_TAG (default empty) names a layout variant; stage 25 uses "-packed".
source "$(dirname "${BASH_SOURCE[0]}")/00-env.sh"
CG_TAG="${CG_TAG:-}"

mkdir -p "$CG_DIR"
sizes="$(cachegrind_sizes | paste -sd,)"
for suite in "${SUITES[@]}"; do
  db="$CG_DIR/$suite$CG_TAG.db"
  while read -r kernel; do
    input="$(kernel_path "$suite" "$kernel")"
    echo "[cachegrind] $suite/$kernel"
    RAYON_NUM_THREADS="$JOBS" "$RUNNER" -i "$input" \
      -B "$BLOCK_BYTES" -C "$MAX_CACHE_BYTES" \
      -b "$BLOCK_BYTES" -c "$LL_BYTES" -a "$LL_ASSOC" \
      --row-align "$ROW_ALIGN" --cache-sizes "$sizes" --no-cooldown -d "$db" > /dev/null
  done < <(suite_kernels "$suite")
  python3 - "$db" "$CG_DIR/$suite$CG_TAG.csv" "$suite" <<'PY'
import csv, sqlite3, sys
db, out, suite = sys.argv[1], sys.argv[2], sys.argv[3]
rows = sqlite3.connect(db).execute(
    "SELECT program, d1_cache_size, d1_miss_count, total_access, process_time "
    "FROM records WHERE hashed = 0 ORDER BY program, d1_cache_size").fetchall()
with open(out, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["suite", "kernel", "cache_bytes", "misses", "total_access", "wall_seconds"])
    for program, size, misses, total, ns in rows:
        name = program.removesuffix(".mlir").removeprefix("const_")
        w.writerow([suite, name, size, misses, total, f"{ns/1e9:.3f}"])
PY
  echo "[cachegrind] wrote $CG_DIR/$suite$CG_TAG.csv"
done
