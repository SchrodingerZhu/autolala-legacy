#!/usr/bin/env bash
# Cost against problem size: for gemm and jacobi-2d at N in SIZES, the time to
#   (a) derive the model for the constant-size kernel (analyzer),
#   (b) simulate one 32 KiB fully associative point with Cachegrind,
#   (c) generate the access trace and simulate the same point with Dinero IV,
# plus, once per kernel, (d) the symbolic derivation (analyzer on the
# symbolic-size kernel), which covers every N.
# Output: results/size-scaling.csv
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/00-env.sh"
COST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COST_OUT="${COST_OUT:-$COST_DIR}"
# gemm: N^3 work; jacobi-2d: N^2 work, so larger N to reach the same range.
GEMM_SIZES="${GEMM_SIZES:-64 128 256 512 1024}"
JACOBI_SIZES="${JACOBI_SIZES:-256 512 1024 2048 4096}"
CACHE=32768
mkdir -p "$COST_OUT/results" "$COST_OUT/kernels" "$COST_OUT/build"
csv="$COST_OUT/results/size-scaling.csv"
echo "kernel,n,accesses,analyzer_seconds,cachegrind_seconds,trace_seconds,dinero_seconds" > "$csv"
now() { date +%s%N; }
elapsed() { awk -v a="$1" -v b="$2" 'BEGIN{printf "%.3f", (b-a)/1e9}'; }

make_gemm() { # N -> kernel file (square gemm from const_gemm.mlir)
  local n="$1" f="$COST_OUT/kernels/gemm_$n.mlir"
  sed -e "s/200x220/${n}x${n}/g; s/200x240/${n}x${n}/g; s/240x220/${n}x${n}/g" \
      -e "s/0 to 200/0 to $n/g; s/0 to 220/0 to $n/g; s/0 to 240/0 to $n/g" \
      "$REPO_DIR/analyzer/misc/polybench/const/const_gemm.mlir" > "$f"; echo "$f"
}
make_jacobi() { # N -> kernel file (from the parallel data set's 512^2 stencil)
  local n="$1" f="$COST_OUT/kernels/jacobi_2d_$n.mlir"
  sed -e "s/1 to 511/1 to $((n - 1))/g; s/512x512/${n}x${n}/g" "$NEWDATA_DIR/parallel-hw/kernels/jacobi_2d_512.mlir" \
    | sed -e "s|module {|module attributes { \"simulation.dims\" = \"ARRAY_0:${n}x${n};ARRAY_1:${n}x${n}\" } {|" > "$f"; echo "$f"
}

for kernel in gemm jacobi_2d; do
  case "$kernel" in gemm) SIZES="$GEMM_SIZES";; jacobi_2d) SIZES="$JACOBI_SIZES";; esac
  for n in $SIZES; do
    case "$kernel" in gemm) f="$(make_gemm "$n")";; jacobi_2d) f="$(make_jacobi "$n")";; esac
    python3 "$NEWDATA_DIR/kernels/check-dims.py" "$f" > /dev/null || { echo "dims check failed for $f" >&2; exit 1; }
    # (a) analyzer
    t0=$(now); "$ANALYZER" -i "$f" --json -o "$COST_OUT/build/$kernel-$n.json" "${ANALYZER_FLAGS[@]}" > /dev/null 2>&1; t1=$(now)
    a_s="$(elapsed "$t0" "$t1")"
    accesses="$(python3 -c "import json;print(str(json.load(open('$COST_OUT/build/$kernel-$n.json'))['total_count']).split()[0])")"
    # (b) cachegrind, one point
    rm -f "$COST_OUT/build/$kernel-$n.db"
    t0=$(now); "$RUNNER" -i "$f" -B "$BLOCK_BYTES" -C "$CACHE" -b "$BLOCK_BYTES" -c "$LL_BYTES" -a "$LL_ASSOC" \
      --row-align "$ROW_ALIGN" --cache-sizes "$CACHE" --no-cooldown -d "$COST_OUT/build/$kernel-$n.db" > /dev/null 2>&1; t1=$(now)
    cg_s="$(elapsed "$t0" "$t1")"
    # (c) trace generation + dinero, one point
    exe="$COST_OUT/build/$kernel-$n-trace"
    "$RUNNER" -i "$f" -B "$BLOCK_BYTES" -C "$CACHE" -b "$BLOCK_BYTES" -c "$LL_BYTES" -a "$LL_ASSOC" \
      --row-align "$ROW_ALIGN" --emit-trace-program "$exe" > /dev/null 2>&1
    t0=$(now); "$exe" > /dev/null; t1=$(now); tr_s="$(elapsed "$t0" "$t1")"
    t0=$(now); "$exe" | "$DINERO" -l1-dsize "$CACHE" -l1-dbsize "$BLOCK_BYTES" -l1-dassoc "$((CACHE / BLOCK_BYTES))" \
      -l1-drepl l -l1-dfetch d -l1-dwalloc a -l1-dwback a -informat b > /dev/null; t1=$(now); d4_s="$(elapsed "$t0" "$t1")"
    echo "$kernel,$n,$accesses,$a_s,$cg_s,$tr_s,$d4_s" | tee -a "$csv"
  done
done
# (d) symbolic derivations, once per kernel
sym="$COST_OUT/results/symbolic-time.csv"; echo "kernel,symbolic_seconds" > "$sym"
# Symbol lower bounds as in the paper's symbolic driver (command.txt).
for kernel in gemm; do   # sym_jacobi-2d is the time-stepped stencil, not the single sweep measured above
  bounds=()
  for v in $(grep "^$kernel " "$REPO_DIR/analyzer/misc/polybench/symbolic/command.txt" | cut -d' ' -f2-); do
    bounds+=("--symbol-lowerbound=$v")
  done
  t0=$(now); "$ANALYZER" -i "$REPO_DIR/analyzer/misc/polybench/symbolic/sym_$kernel.mlir" --json \
    -o "$COST_OUT/build/sym_$kernel.json" barvinok --block-size="$ELEMENTS_PER_BLOCK" "${bounds[@]}" \
    --barvinok-arg=--approximation-method=scale --infinite-repeat > /dev/null 2>&1; t1=$(now)
  echo "$kernel,$(elapsed "$t0" "$t1")" | tee -a "$sym"
done
echo "[size-scaling] wrote $csv"
