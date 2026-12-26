#!/usr/bin/env bash
# Run on a quiet machine: timings are single-process wall times.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
python3 10-prediction-time.py
bash 20-size-scaling.sh
python3 30-summarize.py
