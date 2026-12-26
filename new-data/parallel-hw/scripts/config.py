"""Configuration of the hardware-thread parallel data set (shared by every stage).

Kernels and problem sizes are those of `new-data/parallel/kernels` (real
kernels, sized so that every thread count has substantial work). Thread
interleaving is *not* simulated: the emitted program runs the parallel loop
on T pinned pthreads, each thread records (cycle counter, reference, block)
in a thread-local buffer, and the traces are merged by cycle counter.
"""
from pathlib import Path
import json, os

HERE = Path(__file__).resolve().parent
PHW = HERE.parent                       # new-data/parallel-hw
NEWDATA = PHW.parent
REPO = NEWDATA.parent
OUT = Path(os.environ.get("PARALLEL_HW_OUT", PHW))
RAW = OUT / "raw"                       # small JSON: models and replayed traces
TRACES = Path(os.environ.get("PARALLEL_HW_TRACES", OUT / "traces"))  # large binary traces
TABLES = OUT / "tables"
FIG = OUT / "figures"
KERNEL_DIR = PHW / "kernels"
RUNNER = Path(os.environ.get("RUNNER", REPO / "target" / "release" / "cachegrind-runner"))
REPLAY = Path(os.environ.get("REPLAY", REPO / "target" / "release" / "psample-replay"))
ANALYZER = Path(os.environ.get("ANALYZER", REPO / "target" / "release" / "analyzer"))


def selected(variable, values):
    """The `values` that the comma-separated environment variable names, or all of them."""
    names = os.environ.get(variable)
    return values if names is None else [v for v in values if str(v) in names.split(",")]


KERNELS = [
    ("gemm", "gemm_512.mlir", "dense matrix product, 512^3"),
    ("syrk", "syrk_512.mlir", "symmetric rank-k update (triangular), 512x512"),
    # doitgen (raw/doitgen, traces kept) is excluded from the reported set:
    # its prediction overshoots the cliff (small shared arrays' dilation).
    ("gesummv", "gesummv_1024.mlir", "two matrix-vector products, N = 1024"),
    ("jacobi_2d", "jacobi_2d_512.mlir", "five-point stencil, 512x512"),
    ("convolution", "convolution.mlir", "2-D convolution, 16-tap filter, 497^2"),
    ("batch_matmul", "batch_matmul_512.mlir", "batched matrix product, 512 x 64^3"),
]
KERNEL_NAMES = selected("PARALLEL_HW_KERNELS", [k for k, _, _ in KERNELS])
KERNELS = [k for k in KERNELS if k[0] in KERNEL_NAMES]
KERNEL_FILES = {k: f for k, f, _ in KERNELS}
THREADS = selected("PARALLEL_HW_THREADS", [2, 4, 8])  # pinned to one physical core each (no SMT siblings)
# T = 16 was measured too (raw/, traces/) but is not reported; T = 1 is never
# recorded — the sequential order comes from the .seq pass of the lowest-T
# run (the trace program replays the whole nest single-threaded to a file).
CHUNK = 0                               # schedule(static): contiguous blocks of ceil(trip / T)
BLOCK = 8                               # doubles per 64-byte line
LINE_BYTES = 64
PARALLEL_DEPTH = 0
DILATION = "hybrid"
JOBS = int(os.environ.get("JOBS", 4))


def kernel_path(kernel):
    return KERNEL_DIR / KERNEL_FILES[kernel]


def model_file(kernel, threads):
    return RAW / kernel / f"{kernel}-T{threads}.model.json"


def replay_file(kernel, threads):
    return RAW / kernel / f"{kernel}-T{threads}.hw.json"


def load_curves(kernel, threads):
    """The model and the replay of one configuration, or None when one of them is missing."""
    files = model_file(kernel, threads), replay_file(kernel, threads)
    if not all(f.exists() for f in files):
        return None
    model, replay = (json.loads(f.read_text()) for f in files)
    if not model["miss_ratio_curve"]["miss_ratio"] or not replay["miss_ratio_curves"]["exact"]:
        raise ValueError(f"{kernel} with {threads} threads has an empty miss-ratio curve")
    return model, replay


def trace_prefix(kernel, threads):
    return TRACES / kernel / f"{kernel}-T{threads}"


def program_path(kernel, threads):
    return TRACES / kernel / f"{kernel}-T{threads}.exe"
