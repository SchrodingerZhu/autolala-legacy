#!/usr/bin/env bash
# Stage 2b: the PolyBench Cachegrind sweep again with the packed layout
# (ROW_ALIGN=1: rows are not padded to whole lines, so a 220-double row
# straddles 27.5 lines). Quantifies how much of the error against the
# real, unpadded program is the model's row-alignment assumption.
# Output: cachegrind/polybench-packed.{db,csv}
cd "$(dirname "${BASH_SOURCE[0]}")"
SUITES_ONLY=polybench ROW_ALIGN=1 CG_TAG=-packed exec bash 20-cachegrind.sh
