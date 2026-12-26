#!/usr/bin/env python3
"""Stage 1: derive the parallel model for every (kernel, T), one analyzer at a
time (Symbolica allows a single unlicensed instance per machine)."""
import json, subprocess, sys, time
from config import *


def main():
    if not ANALYZER.exists():
        sys.exit(f"missing {ANALYZER}; cargo build --release first")
    for kernel in KERNEL_NAMES:
        for threads in THREADS:
            out = model_file(kernel, threads)
            if out.exists():
                print(f"model {kernel} T={threads}: cached"); continue
            cmd = [str(ANALYZER), "--input", str(kernel_path(kernel)), "--json", "barvinok",
                   "--parallel-loop-depth", str(PARALLEL_DEPTH), "--threads", str(threads),
                   "--block-size", str(BLOCK), "--dilation", DILATION]
            t0 = time.perf_counter()
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                sys.exit(f"{' '.join(cmd)}\n{r.stderr[-1500:]}")
            wall = time.perf_counter() - t0
            doc = json.loads(r.stdout.strip().splitlines()[-1])
            doc["wall_seconds"] = wall
            doc["command"] = cmd
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(doc))
            print(f"model {kernel} T={threads}: {wall:.1f} s (analysis {doc['elapsed_seconds']:.2f} s)", flush=True)


if __name__ == "__main__":
    main()
