#!/usr/bin/env bash
# Stage 1 (run on the x86 host): emit, for every kernel of this study,
# the same stackless program the Cachegrind runs simulate (one volatile store
# per access, rows padded to lines), and swap its x86-64 exit stub for the
# AArch64 one so it can be compiled on the GB10. Output: programs/<suite>-<kernel>.cxx
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/00-env.sh"
HW_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$HW_DIR/programs"
# This study uses all Einsum kernels and these PolyBench kernels.
POLYBENCH_KERNELS=(
  3mm atax bicg cholesky convolution correlation covariance doitgen
  floyd_warshall gemm gemver gesummv gramschmidt lu mvt seidel-2d symm
  syr2k syrk trisolve trmm
)
for suite in "${SUITES[@]}"; do
  while read -r kernel; do
    out="$HW_DIR/programs/$suite-$kernel.cxx"
    "$RUNNER" -i "$(kernel_path "$suite" "$kernel")" -B "$BLOCK_BYTES" -C 128 -b "$BLOCK_BYTES" \
      -c "$LL_BYTES" -a "$LL_ASSOC" --row-align "$ROW_ALIGN" --cache-sizes 128 --no-cooldown \
      -d "$(mktemp -u).db" --dump-program "$out" > /dev/null 2>&1
    # x86-64 `exit(0)` syscall -> AArch64 `exit(0)` (x8 = 93, x0 = 0, svc #0)
    sed -i 's|asm volatile("xor %edi, %edi\\n\\tmov $60, %eax\\n\\tsyscall");|asm volatile("mov x0, #0\\n\\tmov x8, #93\\n\\tsvc #0");|' "$out"
    grep -q 'svc #0' "$out" || { echo "no exit stub in $out" >&2; exit 1; }
    echo "[emit] $suite/$kernel"
  done < <(suite_kernels "$suite")
done
