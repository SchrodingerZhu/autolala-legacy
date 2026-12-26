#!/usr/bin/env bash
# 10-emit.sh runs on the x86 host, 20-measure-on-gb10.sh on the GB10 (rsync the
# directory there and back); 30/40 need ../associativity to be complete.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
python3 30-summarize.py
python3 40-plot.py
