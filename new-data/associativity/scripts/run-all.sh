#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
bash 10-convert.sh
bash 20-cachegrind.sh
ASSOCS_ONLY="4 12" HASH=0 CG_TAG=-modulo bash 20-cachegrind.sh   # plain modulo mapping: 12-way for reference, 4-way for the GB10 (64 KiB 4-way L1D) comparison
bash 30-dinero.sh   # every associativity (patched Dinero)
python3 40-summarize.py
python3 50-plot.py
