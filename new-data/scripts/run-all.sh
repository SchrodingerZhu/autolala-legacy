#!/usr/bin/env bash
# Regenerate the whole data set: predictions, both simulations, port
# validation, tables, README.md and figures. Idempotent; every stage can also
# be run on its own. See 00-env.sh for the configuration.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
python3 ../kernels/check-dims.py ../kernels/einsum/*.mlir ../../analyzer/misc/polybench/const/const_*.mlir
bash 10-predict.sh
bash 15-check-bounds.sh
bash 20-cachegrind.sh
bash 25-cachegrind-packed.sh
bash 30-dinero.sh
bash 40-validate-ports.sh
python3 50-summarize.py
python3 60-plot.py
