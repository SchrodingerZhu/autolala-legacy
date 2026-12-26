#!/usr/bin/env bash
# Stage 1b: run every kernel's trace generator once (natively, output
# discarded). The generator traps on any access past an array's declared
# `simulation.dims` extent, naming the array and offset; the Cachegrind build
# of the same nest would either fault or, worse, silently alias the next
# array. Fails if any kernel traps.
source "$(dirname "${BASH_SOURCE[0]}")/00-env.sh"
work="$(mktemp -d)"; trap 'rm -rf "$work"' EXIT
bad=0
for suite in "${SUITES[@]}"; do
  while read -r kernel; do
    exe="$work/$suite-$kernel"
    "$RUNNER" -i "$(kernel_path "$suite" "$kernel")" -B "$BLOCK_BYTES" -C "$MAX_CACHE_BYTES" \
      -b "$BLOCK_BYTES" -c "$LL_BYTES" -a "$LL_ASSOC" --row-align "$ROW_ALIGN" \
      --emit-trace-program "$exe" > /dev/null
    if msg="$("$exe" 2>&1 > /dev/null)"; then
      echo "[bounds] $suite/$kernel ok"
    else
      echo "[bounds] $suite/$kernel FAILED: $msg"; bad=$((bad + 1))
    fi
  done < <(suite_kernels "$suite")
done
(( bad == 0 )) || { echo "[bounds] $bad kernel(s) access past their simulation.dims" >&2; exit 1; }
