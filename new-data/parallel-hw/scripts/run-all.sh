#!/usr/bin/env bash
# Regenerate the hardware-thread parallel data set from scratch (or resume).
set -euo pipefail
cd "$(dirname "$0")"
python3 10-model.py
python3 20-trace.py
python3 30-replay.py
python3 40-summarize.py
python3 50-plot.py
