#!/usr/bin/env python3
"""Stage 2: emit the threaded trace program for every (kernel, T) and run it.

The programs run one at a time on an otherwise idle machine: thread t is
pinned to core t, every access is performed and recorded as
(cycle counter, reference, 64-byte block) in a preallocated thread-local
buffer, and the program writes one file per thread. The lowest-T run also
writes the whole nest's sequential order to `<prefix>.seq`, which the replay
stage uses as the sequential trace for every T (it does not depend on T)."""
import subprocess, sys, time
from config import *


def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        sys.exit(f"{' '.join(map(str, cmd))}\n{r.stderr[-2000:]}")
    return r


def main():
    if not RUNNER.exists():
        sys.exit(f"missing {RUNNER}; cargo build --release first")
    for kernel in KERNEL_NAMES:
        for threads in THREADS:
            prefix, exe = trace_prefix(kernel, threads), program_path(kernel, threads)
            meta = prefix.with_name(prefix.name + ".meta")
            if meta.exists():
                print(f"trace {kernel} T={threads}: cached"); continue
            exe.parent.mkdir(parents=True, exist_ok=True)
            if not exe.exists():
                run([RUNNER, "-i", kernel_path(kernel), "-B", "64", "-C", "128", "-b", str(LINE_BYTES),
                     "-c", "8388608", "-a", "16", "--row-align", str(BLOCK), "--threads", str(threads),
                     "--chunk", str(CHUNK), "--emit-parallel-trace-program", exe,
                     "--dump-program", exe.with_suffix(".cxx")])
            t0 = time.perf_counter()
            # the lowest-T run also writes the sequential trace <prefix>.seq
            run([exe, prefix] + ([] if threads == THREADS[0] else ["--no-seq"]))
            wall = time.perf_counter() - t0
            records = sum(int(l.split()[3]) for l in meta.read_text().splitlines() if l.startswith("thread "))
            print(f"trace {kernel} T={threads}: {records/1e6:.1f} M records in {wall:.2f} s (incl. counting pass)", flush=True)


if __name__ == "__main__":
    main()
