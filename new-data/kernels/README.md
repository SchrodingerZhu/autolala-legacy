# Kernels

Two suites, both consumed as affine MLIR by the analyzer (prediction), by
`cachegrind-runner` (Cachegrind simulation) and by the runner's trace mode
(Dinero IV simulation). Every file carries a `simulation.dims` module attribute
naming the shape of each array the simulators declare; `check-dims.py`
verifies that attribute against the memref types and the runner's `ARRAY_<k>`
numbering (first-access order), and `--fix` rewrites it.

Run this command in the top directory of the repository:

```
python3 new-data/kernels/check-dims.py new-data/kernels/einsum/*.mlir analyzer/misc/polybench/const/const_*.mlir
```

## einsum/ — 11 tensor-contraction kernels (hand-ported)

Ported from `analyzer/misc/einsum/constant_global/*.c` (Blacher et al.'s
suite with the intermediates cached as in Gray & Kourtis' loop splitting). The
C files were previously lowered with Polygeist; that toolchain is not part of
the flake, so the loop nests were transcribed by hand with these rules:

| C construct | MLIR |
|---|---|
| `volatile DATA_TYPE A[..]` global | `memref<..xf64>` function argument, accessed with `affine.load`/`affine.store` |
| `volatile DATA_TYPE result;` scalar | `memref<1xf64>`, loaded and stored on every update, as the volatile C does |
| `DATA_TYPE s = 0; for (...) s += ...;` register accumulator | `affine.for ... iter_args(%acc)` reduction — no memory traffic, as `-O3` keeps `s` in a register |
| several top-level loop nests | wrapped in `affine.for %loop_once = 0 to 1`, the convention of `const_3mm.mlir` |
| padded trailing dimension (`[72]` for 64, `[24]` for 16) | natural size (`64`, `16`). Padding only matters for set mapping; every array starts on a block boundary, so the fully associative access sequence is identical |

The order of loads within one statement follows the C expression left to
right; the access order across statements follows the source.

`scripts/40-validate-ports.sh` checks each port against the *original C
file*: both are compiled behind the same stackless `_start` and run under
Cachegrind at four fully associative sizes; reference counts differ by the
four stack references of the C call/return and miss counts by the two lines
those touch (`validation/einsum-ports.csv`).

The 5 kernels the paper omits for having only cache-block reuse
(`hadamard_product_2d/4d`, `matrix_diagonal`, `matrix_trace`,
`marginalization_pattern`) are not ported.

## PolyBench — 21 constant-size kernels (used in place)

`analyzer/misc/polybench/const/const_*.mlir`, untouched: the suite of the
paper's set-associativity section (`fdtd-apml` excluded as there). Their
`simulation.dims` attributes pass `check-dims.py`, whose rules are:

* entries are numbered in first-access order (the runner's `ARRAY_<k>` ids);
* a static memref shape must be *covered* by the attribute, not equal to it.
  The analyzer never reads memref shapes — its curve is bit-identical for
  `memref<50x40x60>` and `memref<64x64x64>` — and several files understate
  the accessed range in the type (`covariance` indexes `memref<62560>` up to
  65535, `doitgen` loops `memref<50x40x60>` to 64), so the attribute, which
  the simulators use, is the one that has to be right. An access past the
  declaration is caught at run time: the Cachegrind build faults and the
  trace generator traps with the array name and offset.

## PolyBench — 10 additional constant-size kernels

`const_2mm`, `const_adi`, `const_deriche`, `const_durbin`, `const_fdtd-2d`,
`const_heat-3d`, `const_jacobi-1d`, `const_jacobi-2d`, `const_ludcmp` and
`const_nussinov` in the same directory. They are the kernels of the author
response. The tables and figures of the paper do not contain them.

## Layout: rows padded to whole lines

The model treats every array row as starting on a cache line (rows of 220
doubles occupy 28 lines, never shared with the next row). The simulators
reproduce that with `cachegrind-runner --row-align 8`, which rounds the
trailing dimension of every declared array up to a multiple of 8 doubles —
the Einsum sources do the same thing by hand with their `[72]`/`[24]`
trailing dimensions. Stage 25 additionally simulates PolyBench with the
packed layout (`--row-align 1`) so the effect of that assumption on the
real, unpadded program is measured rather than assumed.
