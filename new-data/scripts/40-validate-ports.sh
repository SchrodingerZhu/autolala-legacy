#!/usr/bin/env bash
# Stage 4: validate the hand-ported Einsum MLIR kernels against the original C
# sources (analyzer/misc/einsum/constant_global/*.c). The C kernel is compiled
# as-is (clang -O3, volatile globals, register accumulators) behind the same
# stackless `_start` wrapper the runner uses, and run under cachegrind at a few
# fully associative sizes; the MLIR-derived program is run at the same sizes.
# Matching reference and miss counts (up to the handful of wrapper stack
# references) show the port reproduces the source's access sequence.
# Output: validation/einsum-ports.csv
source "$(dirname "${BASH_SOURCE[0]}")/00-env.sh"

C_DIR="$REPO_DIR/analyzer/misc/einsum/constant_global"
SIZES=(256 4096 65536 1048576)
mkdir -p "$VALID_DIR"
work="$(mktemp -d)"; trap 'rm -rf "$work"' EXIT
csv="$VALID_DIR/einsum-ports.csv"
echo "kernel,cache_bytes,c_total_access,c_misses,mlir_total_access,mlir_misses" > "$csv"

cg_run() { # <exe> <size>  -> "<refs> <misses>"
  valgrind --tool=cachegrind --cache-sim=yes --cachegrind-out-file=/dev/null \
    --D1="$2,$(( $2 / BLOCK_BYTES )),$BLOCK_BYTES" --LL="$LL_BYTES,$LL_ASSOC,$BLOCK_BYTES" "$1" 2>&1 \
    | awk '/ D +refs:/ {for (i=1;i<=NF;i++) if ($i=="refs:") {gsub(",","",$(i+1)); r=$(i+1)}}
           / D1 +misses:/ {for (i=1;i<=NF;i++) if ($i=="misses:") {gsub(",","",$(i+1)); m=$(i+1)}}
           END {print r, m}'
}

while read -r kernel; do
  src="$C_DIR/$kernel.c"
  fn="$(grep -oE '^void kernel_[A-Za-z0-9_]+\(' "$src" | head -1 | sed 's/^void //; s/($//')"
  # Same layout assumptions as the modeled program: definitions (not externs)
  # and block-aligned arrays.
  sed -E 's/^extern //; s/^volatile DATA_TYPE/_Alignas(64) volatile DATA_TYPE/' "$src" > "$work/$kernel.c"
  cat > "$work/$kernel-start.c" <<EOC
void $fn(void);
void _start(void) { $fn(); __asm__ volatile("xor %edi, %edi\n\tmov \$60, %eax\n\tsyscall"); }
EOC
  clang -O3 -static -nostdlib -fno-stack-protector -fno-pic -ffreestanding -fno-builtin \
    "$work/$kernel.c" "$work/$kernel-start.c" -o "$work/$kernel-c.exe"
  # MLIR side: the runner's own program, dumped and compiled the same way it
  # is for the sweep.
  "$RUNNER" -i "$(kernel_path einsum "$kernel")" -B "$BLOCK_BYTES" -C 128 -b "$BLOCK_BYTES" \
    -c "$LL_BYTES" -a "$LL_ASSOC" --row-align "$ROW_ALIGN" --cache-sizes 128 --no-cooldown -d "$work/scratch.db" \
    --dump-program "$work/$kernel-mlir.cxx" > /dev/null 2>&1
  clang++ -O2 -static -nostdlib -fno-stack-protector -fno-pic -ffreestanding \
    "$work/$kernel-mlir.cxx" -o "$work/$kernel-mlir.exe"
  for size in "${SIZES[@]}"; do
    c_stats="$(cg_run "$work/$kernel-c.exe" "$size")"
    m_stats="$(cg_run "$work/$kernel-mlir.exe" "$size")"
    echo "$kernel,$size,${c_stats% *},${c_stats#* },${m_stats% *},${m_stats#* }" | tee -a "$csv"
  done
done < <(suite_kernels einsum)
echo "[validate] wrote $csv"
