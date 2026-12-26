#!/usr/bin/env python3
"""Stage 3: merge each recorded trace by cycle counter and measure reuse
statistics with the sampler (same JSON report as `psample`). The lowest-T
run's `.seq` file is the sequential trace for the shared-data pass of every T."""
import json, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from config import *


def replay(kernel, threads):
    out = replay_file(kernel, threads)
    if out.exists():
        return f"replay {kernel} T={threads}: cached"
    seq = trace_prefix(kernel, THREADS[0]).with_name(f"{kernel}-T{THREADS[0]}.seq")
    cmd = [str(REPLAY), "-i", str(kernel_path(kernel)), "--trace", str(trace_prefix(kernel, threads)),
           "--sequential-trace", str(seq), "-o", str(out)]
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)}\n{r.stderr[-2000:]}")
    wall = time.perf_counter() - t0
    doc = json.loads(out.read_text())
    doc["replay_wall_seconds"] = wall
    meta = trace_prefix(kernel, threads).with_name(f"{kernel}-T{threads}.meta")
    doc["trace_meta"] = meta.read_text()
    out.write_text(json.dumps(doc))
    return f"replay {kernel} T={threads}: {wall:.1f} s"


def main():
    if not REPLAY.exists():
        sys.exit(f"missing {REPLAY}; cargo build --release first")
    jobs = [(k, t) for k in KERNEL_NAMES for t in THREADS
            if trace_prefix(k, t).with_name(f"{k}-T{t}.meta").exists()]
    with ThreadPoolExecutor(JOBS) as pool:
        for line in pool.map(lambda j: replay(*j), jobs):
            print(line, flush=True)


if __name__ == "__main__":
    main()
