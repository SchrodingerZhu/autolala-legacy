# Parallel-scaling kernels

Seven real kernels, one per access pattern, each parallelized on its
outermost loop with an OpenMP-style static schedule. The problem size is the
same for every thread count, and every outer loop has at least 497 iterations,
so that all T threads receive work for every (T, chunk) in the matrix
(⌈trip/chunk⌉ ≥ 32 for chunk ≤ 16). Kernels whose original outer trip count
was 64 or ~200 (doitgen, batch_matmul, gemm, syrk) are scaled up on that loop.

| kernel | source | outer loop | private data | shared data |
|---|---|---|---|---|
| gemm | `const_gemm.mlir` scaled to 512×512×512 | i = 0..512 | rows of C and A | all of B |
| syrk | `const_syrk.mlir` scaled to 512×512 | i = 0..512 (triangular body) | rows of C | rows of A read by later threads |
| doitgen | `const_doitgen.mlir`, r scaled 64 → 512 | r = 0..512 | A[r] slab | C4, sum (a global temporary in this MLIR) |
| gesummv | `const_gesummv.mlir` with N = 256 → 1024 | i = 0..1024 | rows of A, B; tmp, y | x |
| jacobi_2d | `parallel-sampler/misc/jacobi_2d.mlir` with 128 → 512 | i = 1..511 | interior rows | halo rows at chunk boundaries |
| convolution | `const_convolution.mlir` | i = 0..497 | output rows | filter, input halo |
| batch_matmul | `new-data/kernels/einsum/batch_matmul.mlir`, b scaled 64 → 512 | b = 0..512 | everything (one batch per iteration) | none |

The scaled copies (`*_512.mlir`, `gesummv_1024.mlir`) change only loop
bounds, memref shapes and `simulation.dims`.

The reported set does not contain doitgen; `../README.md` gives the reason.

