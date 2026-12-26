# AutoLALA

AUTOmatic Loop Asymptotic Locality Analysis

To evaluate the artifact of the ASPLOS '27 paper, read [AE_README.md](AE_README.md).

## How to Compile

Nix supplies all tools:

```bash
nix --extra-experimental-features 'nix-command flakes' develop
cargo build --release
```

Without Nix, on Ubuntu 24.04:

```bash
# install LLVM and MLIR 22
wget https://apt.llvm.org/llvm.sh
chmod +x llvm.sh
sudo ./llvm.sh 22
sudo apt install libmlir-22-dev mlir-22-tools libpolly-22-dev libclang-22-dev lld-22 lld

# install build tools and libraries
sudo apt install build-essential cmake ninja-build pkg-config autoconf automake libtool \
  libgmp-dev libmpfr-dev libmpc-dev libntl-dev \
  libzstd-dev zlib1g-dev libfreetype-dev libfontconfig-dev

# set environment variables
export MLIR_SYS_220_PREFIX=/usr/lib/llvm-22
export TABLEGEN_220_PREFIX=/usr/lib/llvm-22
export LIBCLANG_PATH=/usr/lib/llvm-22/lib

# build and test
cargo build --release -p analyzer
cargo test --release -p raffine -p analyzer
```

## Recommended development setup (for VSCode)

- Install DirEnv 
  - [Installation](https://direnv.net/docs/installation.html)
  - [Setup](https://direnv.net/docs/hook.html)

- Create `.envrc` file at the root of this project
  ```bash
  # .envrc
  export MLIR_SYS_220_PREFIX=/usr/lib/llvm-22
  export TABLEGEN_220_PREFIX=/usr/lib/llvm-22
  ```

- Install `rust-analyzer` extension for VSCode
  - [rust-analyzer](https://marketplace.visualstudio.com/items?itemName=matklad.rust-analyzer)

  Add the following settings to `.vscode/settings` under the root of this project
  ```json
  {
    "rust-analyzer.cargo.extraEnv": {
        "MLIR_SYS_220_PREFIX" : "/usr/lib/llvm-22",
        "TABLEGEN_220_PREFIX" : "/usr/lib/llvm-22",
    },
    "rust-analyzer.check.extraEnv": {
        "MLIR_SYS_220_PREFIX" : "/usr/lib/llvm-22",
        "TABLEGEN_220_PREFIX" : "/usr/lib/llvm-22",
    },
    "rust-analyzer.server.extraEnv": {
        "MLIR_SYS_220_PREFIX" : "/usr/lib/llvm-22",
        "TABLEGEN_220_PREFIX" : "/usr/lib/llvm-22",
    },
    "rust-analyzer.runnables.extraEnv": {
        "MLIR_SYS_220_PREFIX" : "/usr/lib/llvm-22",
        "TABLEGEN_220_PREFIX" : "/usr/lib/llvm-22",
    },
    "editor.formatOnSave": true,
    "files.insertFinalNewline": true,
  }
  ```

## Parallel Loop Locality

Two pieces, meant to be used together: a sampler that measures ground truth, and
an analytical model checked against it.

### `parallel-sampler` (`psample`) — reproducible ground truth

Measures reuse for a loop nest parallelized by `schedule(static, chunk)`, from
the same affine MLIR the analyzer consumes. Thread interleaving is *simulated*
by a seeded PRNG rather than run on real threads, so a run is a pure function of
its configuration and repeats byte-for-byte across machines. Every report
carries a manifest and a digest for exactly that reason.

```bash
cargo run --release -p parallel-sampler -- \
  --input parallel-sampler/misc/matmul_128.mlir \
  --parallel-loop-depth 0 --threads 8 --chunk 1 --seed 1
```

It reports reuse-interval and reuse-distance histograms, two miss-ratio curves,
and — the part that makes it a diagnostic rather than just a measurement — the
joint law of private versus concurrent reuse interval, split by whether the
reuse crossed a thread boundary and attributed to the access site and array it
came from.

`--scheduler` selects the interleaving model. `uniform` is the analytical
model's own assumption, so a disagreement under it is a fault in the model's
algebra rather than in its premises; `round-robin`, `burst:<n>` and
`skewed:<rates>` exist to probe what happens when the assumption fails.

### `analyzer --parallel-loop-depth` — the model

Adds the PACT'24 concurrent-reuse-interval model (DOI 10.1145/3656019.3676948)
to the Barvinok path. The thread that owns each iteration is materialized as an
extra polyhedral dimension, which lets the same timestamp space yield both the
sequential reuse interval and the thread-private one, and makes data sharing an
exact set operation rather than a syntactic guess about array subscripts.

```bash
cargo run --release -p analyzer -- --input parallel-sampler/misc/matmul_128.mlir \
  barvinok --parallel-loop-depth 0 --threads 8 --chunk 1
```

### Parametric in the thread count

`T` cannot be symbolic inside the polyhedral model: `tid = (k / chunk) mod T`
needs `chunk*T` as an integer coefficient, and promoting `T` to a parameter makes
that a product of two unknowns. It does not need to be. At a fixed chunk the
extracted reuse-interval distribution is *bit-identical* across thread counts
(verified over four kernels at `T` = 2, 4, 8, 16, L1 difference exactly zero), so
one derivation serves every `T` and only the closed-form laws consume it:

```bash
# derive once
cargo run --release -p analyzer -- --input parallel-sampler/misc/matmul_128.mlir \
  --json barvinok --parallel-loop-depth 0 --threads 4 --chunk 1 > base.json

# then any thread count, with no polyhedral work (~5 ms instead of ~350 ms)
cargo run --release -p analyzer -- --json barvinok --threads 64 --chunk 1 \
  --scale-from base.json
```

The one quantity that genuinely depends on `T` is the sharing degree — how many
threads touch each datum. `--scale-from` assumes it is `T`, which is what PLUSS
assumes; running without the flag measures it instead. The two agree exactly
where every thread really does sweep the shared data, and diverge on a stencil,
where the degree saturates at the halo width however large `T` grows.

### Two laws for the dilated window

A reuse window that no other thread intercepts simply stretches, and there are
two ways to say by how much. `NB(r, 1/T)` is exact but its support grows with
`r`, so beyond the Theorem 3.1 bound the analysis abandons it for a point mass at
`T*r` and loses the spread; worse, its first term `(1/T)^r` underflows to zero
past a window of about 170 accesses at 64 threads, so it cannot be expanded there
at all. `Gamma(shape = r*(1 - 1/T), scale = T)`, shifted by `r`, is the same law
in continuous form -- both moments match, and it costs a fixed number of buckets
whatever `r` is.

Neither wins everywhere, so `--dilation hybrid` (the default) takes each where it
is better: the negative binomial below the bound, where discreteness still
matters, and the Gamma above it. Pass `nbd` or `gamma` to use one throughout.

### Validating one against the other

```bash
scripts/validate-parallel.py            # writes results/parallel/validation.json
scripts/plot-parallel-validation.py     # writes the multi-panel comparison figure
```

Errors are reported in three parts — the CRI model, the reuse-interval-to-
reuse-distance conversion, and the two combined — because a prediction can go
wrong in either place independently, and a fourth number guards the reuse
extraction that feeds them.

### Build note

`mlir-sys` links `-lMLIR-C`. Distributions that ship a shared LLVM but only
static MLIR C-API archives (Arch's `mlir` package, for one) have no such
library, and *every* binary in this workspace fails to link. Build one from the
archives and put it on the search path:

```bash
mkdir -p ~/.local/lib/mlir-c-shim && cd ~/.local/lib/mlir-c-shim
{ echo "create libMLIR-C.a"; for a in /usr/lib/libMLIRCAPI*.a; do echo "addlib $a"; done; \
  echo save; echo end; } | ar -M
export RUSTFLAGS="$RUSTFLAGS -L native=$HOME/.local/lib/mlir-c-shim"
```
