#!/usr/bin/env bash
# Shared configuration for the new-data pipeline. Sourced by every stage.
# Everything below is a pure function of the repository checkout, so that a
# re-run reproduces the data set exactly.

set -euo pipefail

NEWDATA_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_DIR="$(cd "$NEWDATA_DIR/.." && pwd)"
ANALYZER="${ANALYZER:-$REPO_DIR/target/release/analyzer}"
RUNNER="${RUNNER:-$REPO_DIR/target/release/cachegrind-runner}"
# dineroIV comes from the flake dev shell (nix develop); fall back to a
# `nix build .#dineroIV` result next to the repo if it is not on PATH.
if [[ -z "${DINERO:-}" ]]; then
  if command -v dineroIV >/dev/null 2>&1; then DINERO="$(command -v dineroIV)"
  elif [[ -x "$REPO_DIR/result/bin/dineroIV" ]]; then DINERO="$REPO_DIR/result/bin/dineroIV"
  else DINERO="dineroIV"; fi
fi

# --- Kernels -----------------------------------------------------------------
# Einsum: the 11 non-trivial kernels of Blacher et al.'s suite, hand-ported to
# affine MLIR from analyzer/misc/einsum/constant_global/*.c (see kernels/README.md).
EINSUM_DIR="$NEWDATA_DIR/kernels/einsum"
EINSUM_KERNELS=(
  batch_matmul
  bilinear_transformation_pattern
  mahalanobis_distance_pattern
  vector_outer_product
  matrix_chain_5
  maxcut_quantum_circuit_pattern
  tensor_network_2x3_pattern
  tensor_regression_network_pattern
  triplestore_query_pattern
  tucker_decomposition_pattern
  weighted_model_counting_pattern
)
# PolyBench: the maintained constant-size suite (21 kernels). fdtd-apml is
# present in the directory but excluded by the suite driver, as in the paper.
POLYBENCH_DIR="$REPO_DIR/analyzer/misc/polybench/const"
POLYBENCH_KERNELS=(
  3mm atax bicg cholesky convolution correlation covariance doitgen
  floyd_warshall gemm gemver gesummv gramschmidt lu mvt seidel-2d symm
  syr2k syrk trisolve trmm
)

# kernel_path <suite> <kernel>
kernel_path() {
  case "$1" in
    einsum)    echo "$EINSUM_DIR/$2.mlir" ;;
    polybench) echo "$POLYBENCH_DIR/const_$2.mlir" ;;
    *) echo "unknown suite $1" >&2; return 1 ;;
  esac
}
# KERNELS_ONLY=<egrep regex> restricts a stage to matching kernels (debugging /
# partial re-runs); SUITES_ONLY="einsum" likewise restricts the suites.
suite_kernels() {
  case "$1" in
    einsum)    printf '%s\n' "${EINSUM_KERNELS[@]}" ;;
    polybench) printf '%s\n' "${POLYBENCH_KERNELS[@]}" ;;
    *) echo "unknown suite $1" >&2; return 1 ;;
  esac | grep -E "${KERNELS_ONLY:-.}"
}
SUITES=(einsum polybench)
if [[ -n "${SUITES_ONLY:-}" ]]; then read -r -a SUITES <<< "$SUITES_ONLY"; fi

# --- Cache geometry ----------------------------------------------------------
BLOCK_BYTES=64            # 8 doubles per line
ELEMENTS_PER_BLOCK=8
# Fully associative LRU, simulated from one line up to MAX_CACHE_BYTES.
# Both simulators walk a fully associative set linearly, so the cost of a
# miss grows with the number of lines; 1 MiB (16384 lines) keeps the sweep
# tractable while covering every kernel's working-set transitions of interest.
MAX_DENSE_BYTES=$((1 << 20))
# Beyond the dense range, powers of two only, up to MAX_CACHE_BYTES.
MAX_CACHE_BYTES=$((4 << 20))
# Cachegrind grid: 4 points per octave (every power of two plus 3 evenly
# spaced sizes in between, all multiples of the block size) up to
# MAX_DENSE_BYTES, then powers of two. Valgrind rejects a cache no larger than
# one line, so the grid starts at two lines.
MIN_CACHEGRIND_BYTES=$((2 * BLOCK_BYTES))
cachegrind_sizes() {
  local s="$MIN_CACHEGRIND_BYTES" out=()
  while (( s < MAX_DENSE_BYTES )); do
    out+=("$s" "$((s + s/4))" "$((s + s/2))" "$((s + 3*s/4))")
    s=$((s * 2))
  done
  while (( s <= MAX_CACHE_BYTES )); do out+=("$s"); s=$((s * 2)); done
  # drop the non-block-multiple sizes of the first octaves (128+32, ...)
  local x; for x in "${out[@]}"; do (( x % BLOCK_BYTES == 0 )) && echo "$x"; done | sort -n -u
}
# Simulated layout: every array row is padded to a whole number of lines
# (trailing dimension rounded up to a multiple of 8 doubles), which is how the
# analytical model treats rows (its curve does not depend on memref shapes).
# The Einsum arrays are multiples of 8 already; PolyBench has 190/210/220/60.
# ROW_ALIGN=1 simulates the packed layout instead (stage 25).
ROW_ALIGN="${ROW_ALIGN:-8}"
# Second-level cache handed to cachegrind (irrelevant to the D1 numbers we
# use, but valgrind needs a valid one): 8 MiB, 16-way, 64-byte lines.
LL_BYTES=$((8 << 20)); LL_ASSOC=16
# Dinero grid: powers of two only (Dinero IV requires power-of-two sizes).
dinero_sizes() {
  local s="$BLOCK_BYTES"
  while (( s <= MAX_CACHE_BYTES )); do echo "$s"; s=$((s * 2)); done
}

# --- Analyzer flags (identical to the paper's fully associative derivation) --
ANALYZER_FLAGS=(barvinok --block-size="$ELEMENTS_PER_BLOCK"
                --barvinok-arg=--approximation-method=scale --infinite-repeat)
# The method `scale` depends on how the analyzer splits the sets. The data of the paper comes from
# the serial path, so the parallel path would give slightly different curves.
export ANALYZER_SERIAL_RELATION=1

# --- Output layout -----------------------------------------------------------
# NEWDATA_OUT redirects every output directory (used for test runs).
NEWDATA_OUT="${NEWDATA_OUT:-$NEWDATA_DIR}"
PRED_DIR="$NEWDATA_OUT/predictions"
CG_DIR="$NEWDATA_OUT/cachegrind"
DINERO_DIR="$NEWDATA_OUT/dinero"
VALID_DIR="$NEWDATA_OUT/validation"
TABLE_DIR="$NEWDATA_OUT/tables"
FIG_DIR="$NEWDATA_OUT/figures"

# Parallelism. Simulators always fan out over JOBS cores. The analyzer links
# Symbolica, whose unlicensed mode aborts a second concurrent instance on the
# same machine, so predictions run one at a time unless SYMBOLICA_LICENSE is
# set (a free hobbyist key lifts the limit).
JOBS="${JOBS:-$(nproc)}"
if [[ -n "${SYMBOLICA_LICENSE:-}" ]]; then PREDICT_JOBS="${PREDICT_JOBS:-$JOBS}"; else PREDICT_JOBS=1; fi
export SYMBOLICA_HIDE_BANNER=1
