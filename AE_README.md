# AutoLALA Artifact Guide (ASPLOS '27)

This document explains how to build, run, and check the AutoLALA artifact.
The artifact provides `autolala-ae`, an interactive terminal interface and CLI tool.
It reproduces all six plotted datasets from the paper and includes a step-by-step symbolic derivation walkthrough.

## 1. Quickstart

You can run the artifact with Nix or with an OCI container runtime (Podman or Docker).

### Nix Flake (Recommended)

Nix builds the complete toolchain reproducibly on `x86_64-linux` and `aarch64-linux`.
The toolchain includes Rust, LLVM/MLIR 22, Barvinok/ISL, Valgrind/Cachegrind, Dinero IV, and Python plotting packages.

Start the interactive TUI wizard directly:

```bash
nix run .#autolala-ae
```

Open a development shell with all tools on `PATH`:

```bash
nix develop
cargo build --release
```

### OCI Container (Podman or Docker)

Build and load the OCI image with Nix:

```bash
nix build .#container
podman load < result
# Or with Docker:
# docker load < result
```

Or build the OCI image from the Containerfile:

```bash
podman build -f container/Containerfile.ae -t autolala-ae:latest .
# Or with Docker:
# docker build -f container/Containerfile.ae -t autolala-ae:latest .
```

Start the interactive TUI in the container:

```bash
podman run --rm -it -e TERM="$TERM" -v "$PWD/ae-work:/work" autolala-ae:latest
```

Mount a host directory at `/work` to keep checkpoints and figures on disk between container runs.
Pass CLI subcommands directly to the container entrypoint:

```bash
podman run --rm -v "$PWD/ae-work:/work" autolala-ae:latest env
podman run --rm -v "$PWD/ae-work:/work" autolala-ae:latest --mode quick run fa-accuracy
```

## 2. Kick-the-Tires Smoke Test

The Kick-the-Tires check tests the toolchain, analysis pipeline, simulators, and figure scripts in 2 to 5 minutes.

### Interactive TUI

1. Start `autolala-ae` (or `nix run .#autolala-ae`).
2. Make sure the run mode shows **Quick (Kick-the-Tires)**.
3. Select dataset `1. Fully Associative Accuracy`.
4. Start the run.
5. Open the **Derivation Demo** tab to step through symbolic reuse analysis on an MLIR kernel.

### Non-Interactive CLI

Run the quick fully associative check and the derivation demo from a shell:

```bash
autolala-ae env
autolala-ae --mode quick run fa-accuracy
autolala-ae compare fa-accuracy
autolala-ae demo
```

Use `autolala-ae status` to inspect checkpoint progress across all five datasets.

## 3. Plotted Datasets and Expected Runtimes

The artifact groups all paper figures and tables into five reproducible datasets.
Quick mode runs a small subset to check functionality.
Full mode reproduces the complete dataset and makes all paper figures.

| Dataset ID | Description | Key Figures | Quick Runtime | Full Runtime |
| :--- | :--- | :--- | :--- | :--- |
| `fa-accuracy` | Fully associative miss-ratio curves and error heatmaps (11 Einsum + 21 PolyBench kernels vs Cachegrind and Dinero IV) | `mrc-main`, `mrc-appendix`, `polybench-heatmap`, `einsum-heatmap`, `error-cdf` | ~30-60 s | ~10-20 m |
| `associativity` | Set-associativity scaling (2/4/8/12/16-way, 1..512 sets) with Smith conversion vs hashed Dinero IV | `assoc-error`, `assoc-mrc`, `assoc-scatter` | ~20-45 s | ~15-30 m |
| `cost` | Symbolic derivation wall time, sub-millisecond `mrc` prediction latency, and problem-size scaling (`gemm`, `jacobi_2d`) | `derive-vs-predict`, `size-scaling` | ~20-40 s | ~5-10 m |
| `parallel-hw` | Pinned POSIX-thread trace replay (`T=2,4,8`) vs symbolic concurrent reuse-interval predictions | `parallel-hw-mrc` and per-kernel panels | ~30-90 s | ~10-25 m |
| `hwcounters` | ARM Cortex-X925 (64 KiB, 4-way L1D) PMU refills vs simulation and 4-way predictions | `hw-vs-sim` | ~10-30 s | ~2-5 m |

Run any dataset in full mode:

```bash
autolala-ae --mode full run <dataset-id>
```

The tool compares reproduced outputs against compiled-in paper reference metrics and simulator ground truth.
It computes paired Two One-Sided Tests (TOST) equivalence p-values, 95% bootstrap confidence intervals, two-sample Kolmogorov-Smirnov statistics, Lin's concordance correlation coefficient, and OLS log-log scaling exponents for complexity claims.

## 4. Checkpointing and Crash Recovery

`autolala-ae` saves run state in a local SQLite database (`ae-work/state.sqlite`, or `/work/state.sqlite` in the container).
For each completed stage item, the database records:

- Status and exit code
- Wall-clock time
- Output file path and SHA-256 digest

If an interrupt, timeout, or crash stops a run, run the same command again.
On startup, `autolala-ae` resets interrupted `running` items to `pending`.
It then skips items marked `completed`.
If a cached output file is missing on disk, `autolala-ae` invalidates that checkpoint and recomputes the item.
To clear checkpoints for one dataset or all datasets, run `autolala-ae reset <dataset-id|all>`.

## 5. Parallelism Defaults and Overrides

On startup, `autolala-ae` checks physical cores, logical cores, container CPU quotas, and free memory.
It sets safe worker counts automatically:

- `sim_jobs`: Concurrent simulator jobs (Cachegrind and Dinero IV).
- `analyzer_jobs`: Concurrent symbolic `analyzer` processes.
- `rayon_threads`: Thread pool count for each worker.
- `parallel_hw_threads`: Thread counts (`T`) for `parallel-hw`, limited to available cores.

### `SYMBOLICA_LICENSE` Behavior

Symbolica needs a license key to run multiple `analyzer` processes at the same time.
When you do not set `SYMBOLICA_LICENSE`:

- `analyzer_jobs` defaults to `1` to prevent license errors during unlicensed runs.
- If you force `analyzer_jobs > 1` without a license, `autolala-ae` shows a warning.

If you want parallel analytical derivation, you can request a free hobbyist or 30-day trial Symbolica key directly from inside `autolala-ae` using the Rust Symbolica API.
The wizard asks for your approval first and never makes network requests automatically:

```bash
# Interactive menu backed by symbolica::LicenseManager
autolala-ae license

# Or request / apply directly via CLI flags
autolala-ae license --request-hobbyist --name "Your Name" --email "you@university.edu"
autolala-ae license --set "<your-license-key>"
```

In the TUI, select `Symbolica ▾` in the header, open `☰ Menu`, or open the `Settings` tab to request or apply a key and change worker counts.
You can also override worker counts with `--jobs <N>` and `--analyzer-jobs <N>`.

## 6. Terminal Graphics and Terminfo Dispatch

`autolala-ae` draws figures and live miss-ratio curves in the terminal.
Select a graphics backend with `--graphics` (or pass `--ascii` as a shortcut for `--graphics ascii`):

```bash
autolala-ae --graphics <mode>
```

Supported modes:

- `auto` (default): Checks terminal capabilities and the terminfo database to select the best renderer.
- `kitty`: Kitty graphics protocol for high-resolution images.
- `sixel`: Sixel bitmap graphics.
- `iterm2`: iTerm2 image protocol.
- `halfblocks`: Truecolor output with Unicode half-blocks.
- `braille`: Dot-matrix output with Unicode Braille.
- `ascii`: Pure 7-bit ASCII output for plain terminals, SSH sessions, or `TERM=dumb`.

The tool also saves each generated figure on disk as PNG and PDF files.

## 7. Hardware-Specific Note: ARM Cortex-X925 PMU

Dataset `hwcounters` compares predictions and simulations against L1D cache counters on an ARM Cortex-X925 core (64 KiB, 4-way set-associative L1D, 64-byte cache lines).
Native PMU measurement needs:

1. An `aarch64` host with ARM Cortex-X925 cores and an exposed PMU device (such as `armv8_pmuv3_1` with `l1d_cache` and `l1d_cache_refill` events).
2. The Linux `perf` binary on `PATH`.
3. Kernel permission for user-mode PMU counting (`kernel.perf_event_paranoid <= 2`, `CAP_PERFMON`, or root privileges).

On hosts without Cortex-X925 PMU access (such as `x86_64` servers, other ARM64 CPUs, or unprivileged containers), `autolala-ae` detects the host difference automatically.
In that environment, `hwcounters` reproduces the 64 KiB 4-way modulo vs uniform-hashed simulation conflict gap and 4-way analytical prediction on the local CPU, and marks live PMU capture as hardware-specific.
