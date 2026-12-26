#!/usr/bin/env bash
# Configuration of the set-associativity data set. Reuses the kernel lists,
# tool paths and layout settings of the fully associative data set.
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/00-env.sh"
ASSOC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ASSOC_OUT="${ASSOC_OUT:-$ASSOC_DIR}"
ASSOC_CONV="${ASSOC_CONV:-$REPO_DIR/target/release/assoc-conv}"
# Fully associative predictions the conversion starts from (stage 10 of ../..).
FA_PRED_DIR="$NEWDATA_DIR/predictions"

# Associativities (12-way is the Zen 5 / Golden Cove L1D geometry). Dinero IV
# is patched (nix/dineroIV-numsets.patch) so that D4_NUMSETS sets the set
# count directly; its set index is a modulo, so 12-way needs no power-of-two
# capacity.
ASSOCS=(2 4 8 12 16)
if [[ -n "${ASSOCS_ONLY:-}" ]]; then read -r -a ASSOCS <<< "$ASSOCS_ONLY"; fi
DINERO_ASSOCS=("${ASSOCS[@]}")
# Set counts S = 2^k, k = 0..9: capacity = A * 64 B * S.
set_counts() { local k; for k in $(seq 0 9); do echo $((1 << k)); done; }

A_PRED_DIR="$ASSOC_OUT/predictions"
A_CG_DIR="$ASSOC_OUT/cachegrind"
A_DINERO_DIR="$ASSOC_OUT/dinero"
A_TABLE_DIR="$ASSOC_OUT/tables"
A_FIG_DIR="$ASSOC_OUT/figures"
