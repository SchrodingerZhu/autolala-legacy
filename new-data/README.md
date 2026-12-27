# Miss-ratio accuracy, fully associative LRU

Everything in this directory is produced by `scripts/run-all.sh` from the
kernels in `kernels/` (repository state `b128e04-dirty`); this file is rendered by
`scripts/50-summarize.py` from `templates/summary.md.j2`, so the numbers below
are the numbers in `tables/`. Nothing is hand-edited. The repository contains the
scripts and the kernels; the scripts write `tables/`, `figures/` and the raw data.
To evaluate the artifact, use `AE_README.md` in the top directory.

## What was measured

* **Kernels.** 11 Einsum tensor-contraction kernels
  (batch_matmul, bilinear_transformation_pattern, mahalanobis_distance_pattern, vector_outer_product, matrix_chain_5, maxcut_quantum_circuit_pattern, tensor_network_2x3_pattern, tensor_regression_network_pattern, triplestore_query_pattern, tucker_decomposition_pattern, weighted_model_counting_pattern) and 31 PolyBench
  kernels (2mm, 3mm, adi, atax, bicg, cholesky, convolution, correlation, covariance, deriche, doitgen, durbin, fdtd-2d, floyd_warshall, gemm, gemver, gesummv, gramschmidt, heat-3d, jacobi-1d, jacobi-2d, lu, ludcmp, mvt, nussinov, seidel-2d, symm, syr2k, syrk, trisolve, trmm); see `kernels/README.md` for the
  provenance of every file. Two sources of run-to-run noise, both far below
  the errors reported: the analyzer's curves differ by up to ~1e-5 in miss
  ratio between derivations (floating-point summation order), and Cachegrind
  counts differ by ±1 miss (the wrapper's single stack reference hits or
  misses depending on the run's stack address). A clean end-to-end re-run
  reproduced every simulated miss count of PolyBench and every Dinero count
  exactly, and the Einsum Cachegrind counts to ±1.
* **Cache.** Fully associative LRU, 64-byte lines (8 doubles), write-allocate.
  The associativity study lives in its own section of the paper and is not
  repeated here.
* **Prediction.** `analyzer barvinok --block-size=8 --barvinok-arg=--approximation-method=scale --infinite-repeat` per kernel, giving a
  miss-ratio curve as a step function of the cache size in lines. It is
  evaluated at a size C as the value of the step containing C.
* **Layout.** Every array starts on a line and every row is padded to a
  whole number of lines (`--row-align 8`), which is the layout the model
  assumes (its curve does not depend on memref shapes); the Einsum sources
  pad their trailing dimensions to 72/24 for the same reason. The packed
  PolyBench layout is simulated separately (table below).
* **Cachegrind** (valgrind-3.27.1). `cachegrind-runner` transpiles each loop
  nest to a stackless C++ program (one volatile store per access, `clang version 22.1.8`
  at `-O2`) and runs it once per size on the grid
  128 B … 1 MiB at four points per
  octave, then powers of two to 4 MiB
  (53 sizes per kernel).
* **Dinero IV** (d4-7). The same loop tree is emitted as a native generator
  of the access sequence (logical byte offsets, Dinero binary records) and
  piped into `dineroIV` once per power-of-two size
  64 B … 4 MiB
  (17 sizes per kernel). Dinero only accepts
  power-of-two sizes.
* **Single-run floor.** The derivation uses `--infinite-repeat`: the first
  touch of every line is an imaginary reuse of the previous repetition, so
  the raw curve falls to 0 once the cache holds the footprint. A real run
  pays those touches as cold misses, so the curve is clamped at
  footprint / accesses ("cold floor" below) before comparison; that is the
  only post-processing applied.
* **Error.** |predicted − simulated miss ratio| in percentage points (pp) at
  every simulated size; identical to |predicted − simulated misses| / accesses.
  Data-movement prediction accuracy is 100 − error. Two ranges are reported:
  every simulated size, and sizes ≥ 1 KiB (16 lines); below that the
  continuous turning points of the model can misplace a cliff by a line.

## Summary

| suite | simulator | sizes | points | mean error (pp) | median (pp) | 90th pct (pp) | max (pp) | ≤ 1 pp | ≤ 0.1 pp |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| einsum | cachegrind | all sizes | 583 | 0.932 | 0.000 | 0.893 | 58.789 | 91% | 88% |
| einsum | cachegrind | >= 1 KiB | 473 | 0.700 | 0.000 | 0.266 | 46.950 | 94% | 90% |
| einsum | dinero | all sizes | 187 | 2.432 | 0.000 | 2.083 | 62.315 | 87% | 84% |
| einsum | dinero | >= 1 KiB | 143 | 1.328 | 0.000 | 1.420 | 46.950 | 90% | 87% |
| polybench | cachegrind | all sizes | 1643 | 0.791 | 0.001 | 0.749 | 50.086 | 91% | 79% |
| polybench | cachegrind | >= 1 KiB | 1333 | 0.657 | 0.003 | 0.650 | 50.086 | 92% | 79% |
| polybench | dinero | all sizes | 527 | 1.045 | 0.001 | 0.755 | 45.348 | 92% | 79% |
| polybench | dinero | >= 1 KiB | 403 | 0.614 | 0.001 | 0.480 | 44.353 | 94% | 82% |

The two simulators see the same access sequence: at their common sizes the
miss counts differ by at most
2 lines
(Cachegrind additionally counts the 1–6
stack references of its `_start` wrapper), so the error against Dinero is
reported only as a cross-check of the Cachegrind numbers.

## Figures

| file | content |
|---|---|
| `figures/mrc-main.pdf` | miss-ratio curves, 2 × 8 panels at text width: the 11 Einsum kernels and the 5 triangular PolyBench kernels (cholesky, lu, gramschmidt, symm, trmm); prediction (line + fill), Cachegrind (dots), Dinero IV (diamonds) |
| `figures/mrc-appendix.pdf` | the same for the other 26 PolyBench kernels, 4 × 7 panels (appendix) |
| `figures/polybench-heatmap.pdf` | PolyBench (full text width): simulated and predicted miss ratio at 512 B, 8 KiB, 48 KiB, 128 KiB and averaged over all 53 sizes; cells tinted by the error. At the four representative sizes, no kernel of either suite sits on a moving cliff, except `deriche` at 48 KiB (`tables/size-errors.csv`); the moving-cliff errors are stated explicitly in the per-kernel tables below (max error and where it occurs) and in the paper's cliff section, not in the main figure |
| `figures/einsum-heatmap.pdf` | the same table for the Einsum kernels, single-column width (appendix) |
| `figures/error-cdf.pdf` | distribution of the pointwise error over all Cachegrind points, per suite |

## Per-kernel error against Cachegrind

Mean over the 53 sizes; "max at" is the size of the
worst point with the simulated → predicted miss ratio there.

### einsum

| kernel | accesses | footprint | cold floor | mean miss ratio | mean error (pp) | median (pp) | max (pp) | max at | ≤ 1 pp | ≥ 1 KiB: points | ≥ 1 KiB: mean (pp) | ≥ 1 KiB: max (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| batch_matmul | 67,371,011 | 6.0 MiB | 0.15% | 11.73% | 0.000 | 0.000 | 0.00 | 4 MiB (0.1% → 0.1%) | 100% | 43 | 0.000 | 0.00 |
| bilinear_transformation_pattern | 83,894,274 | 2.1 MiB | 0.04% | 19.75% | 0.377 | 0.000 | 17.50 | 256 KiB (20.0% → 2.5%) | 96% | 43 | 0.464 | 17.50 |
| mahalanobis_distance_pattern | 20,482 | 33.1 KiB | 2.58% | 5.93% | 0.006 | 0.006 | 0.01 | 1 KiB (5.0% → 5.0%) | 100% | 43 | 0.006 | 0.01 |
| vector_outer_product | 12,289 | 33.0 KiB | 4.29% | 6.88% | 1.120 | 0.011 | 58.79 | 128 B (100.0% → 41.2%) | 98% | 43 | 0.011 | 0.01 |
| matrix_chain_5 | 4,210,689 | 287.9 KiB | 0.11% | 11.72% | 0.001 | 0.000 | 0.03 | 128 KiB (0.1% → 0.1%) | 100% | 43 | 0.001 | 0.03 |
| maxcut_quantum_circuit_pattern | 234,918,083 | 384.2 MiB | 2.68% | 7.69% | 1.758 | 0.000 | 41.05 | 320 B (47.4% → 6.4%) | 92% | 43 | 0.170 | 1.79 |
| tensor_network_2x3_pattern | 102,510,595 | 10.2 MiB | 0.16% | 23.46% | 0.946 | 0.000 | 44.05 | 4 KiB (56.6% → 12.5%) | 96% | 43 | 1.166 | 44.05 |
| tensor_regression_network_pattern | 206,569,990 | 56.0 MiB | 0.44% | 27.16% | 3.956 | 0.063 | 46.95 | 2 KiB (61.7% → 14.7%) | 62% | 43 | 4.627 | 46.95 |
| triplestore_query_pattern | 1,310,849 | 65.0 KiB | 0.08% | 10.87% | 0.005 | 0.000 | 0.27 | 40 KiB (0.3% → 0.1%) | 100% | 43 | 0.006 | 0.27 |
| tucker_decomposition_pattern | 8,650,755 | 2.5 MiB | 0.47% | 11.52% | 1.810 | 0.006 | 33.81 | 1 KiB (40.4% → 6.6%) | 68% | 43 | 1.147 | 33.81 |
| weighted_model_counting_pattern | 1,110,018 | 2.2 MiB | 3.28% | 6.05% | 0.269 | 0.000 | 3.69 | 128 B (13.8% → 10.1%) | 92% | 43 | 0.100 | 3.60 |
### polybench

| kernel | accesses | footprint | cold floor | mean miss ratio | mean error (pp) | median (pp) | max (pp) | max at | ≤ 1 pp | ≥ 1 KiB: points | ≥ 1 KiB: mean (pp) | ≥ 1 KiB: max (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 2mm | 58,937,401 | 1.5 MiB | 0.04% | 15.51% | 0.465 | 0.000 | 12.21 | 14 KiB (15.4% → 3.2%) | 94% | 43 | 0.573 | 12.21 |
| 3mm | 91,311,901 | 2.1 MiB | 0.04% | 15.61% | 0.452 | 0.000 | 16.14 | 14 KiB (19.4% → 3.2%) | 96% | 43 | 0.556 | 16.14 |
| adi | 31,363,201 | 621.8 KiB | 0.03% | 15.43% | 1.739 | 0.001 | 43.69 | 192 B (67.1% → 23.4%) | 81% | 43 | 0.935 | 12.44 |
| atax | 1,279,591 | 1.2 MiB | 1.60% | 5.03% | 0.052 | 0.000 | 1.55 | 192 B (7.9% → 6.3%) | 96% | 43 | 0.028 | 1.01 |
| bicg | 1,119,711 | 1.2 MiB | 1.81% | 6.67% | 0.307 | 0.000 | 14.28 | 256 B (44.6% → 58.9%) | 96% | 43 | 0.000 | 0.00 |
| cholesky | 42,826,801 | 3.1 MiB | 0.12% | 4.83% | 0.137 | 0.036 | 1.22 | 448 KiB (1.3% → 0.1%) | 98% | 43 | 0.139 | 1.22 |
| convolution | 126,715,618 | 3.9 MiB | 0.05% | 5.84% | 0.180 | 0.000 | 9.51 | 5 KiB (9.9% → 0.4%) | 98% | 43 | 0.222 | 9.51 |
| correlation | 30,601,321 | 2.3 MiB | 0.12% | 29.57% | 1.497 | 0.444 | 44.19 | 32 KiB (47.4% → 3.2%) | 92% | 43 | 1.708 | 44.19 |
| covariance | 34,211,073 | 2.5 MiB | 0.12% | 29.63% | 1.555 | 0.481 | 44.35 | 32 KiB (47.5% → 3.2%) | 92% | 43 | 1.745 | 44.35 |
| deriche | 6,912,001 | 10.5 MiB | 2.50% | 21.12% | 2.312 | 0.000 | 26.25 | 128 B (52.5% → 26.3%) | 87% | 43 | 2.240 | 17.50 |
| doitgen | 67,895,297 | 2.0 MiB | 0.05% | 11.63% | 0.005 | 0.000 | 0.03 | 2 KiB (27.9% → 27.9%) | 100% | 43 | 0.006 | 0.03 |
| durbin | 559,402 | 23.4 KiB | 0.07% | 4.83% | 0.887 | 0.040 | 36.48 | 128 B (49.3% → 12.8%) | 92% | 43 | 0.229 | 1.75 |
| fdtd-2d | 66,808,601 | 1.1 MiB | 0.03% | 8.16% | 0.784 | 0.000 | 26.66 | 192 B (35.6% → 8.9%) | 94% | 43 | 0.079 | 0.96 |
| floyd_warshall | 500,000,001 | 1.9 MiB | 0.01% | 5.72% | 0.086 | 0.001 | 2.99 | 192 B (9.3% → 6.3%) | 98% | 43 | 0.035 | 0.89 |
| gemm | 42,328,001 | 1.1 MiB | 0.04% | 5.16% | 0.113 | 0.000 | 3.16 | 192 B (9.5% → 6.4%) | 96% | 43 | 0.065 | 2.81 |
| gemver | 2,241,201 | 1.2 MiB | 0.91% | 10.30% | 1.484 | 0.002 | 33.91 | 256 B (46.4% → 12.5%) | 83% | 43 | 1.000 | 7.14 |
| gesummv | 525,569 | 1.0 MiB | 3.14% | 7.28% | 0.677 | 0.000 | 24.94 | 256 B (26.5% → 51.4%) | 96% | 43 | 0.000 | 0.00 |
| gramschmidt | 34,571,641 | 3.2 MiB | 0.15% | 38.04% | 1.671 | 0.009 | 50.09 | 24 KiB (66.7% → 16.6%) | 92% | 43 | 1.672 | 50.09 |
| heat-3d | 120,718,401 | 997.5 KiB | 0.01% | 7.92% | 0.903 | 0.000 | 32.30 | 320 B (47.6% → 15.3%) | 94% | 43 | 0.022 | 0.93 |
| jacobi-1d | 318,401 | 6.2 KiB | 0.03% | 2.68% | 0.175 | 0.001 | 9.23 | 128 B (15.5% → 6.3%) | 98% | 43 | 0.000 | 0.00 |
| jacobi-2d | 73,804,801 | 1000.0 KiB | 0.02% | 8.36% | 0.472 | 0.000 | 16.60 | 192 B (70.8% → 54.2%) | 96% | 43 | 0.002 | 0.07 |
| lu | 85,413,402 | 5.9 MiB | 0.11% | 5.38% | 0.163 | 0.041 | 2.98 | 192 B (9.3% → 6.3%) | 94% | 43 | 0.128 | 1.18 |
| ludcmp | 85,894,201 | 7.9 MiB | 0.15% | 15.20% | 1.072 | 0.148 | 11.55 | 14 KiB (15.6% → 4.0%) | 81% | 43 | 1.242 | 11.55 |
| mvt | 1,280,001 | 1.2 MiB | 1.58% | 11.79% | 1.100 | 0.002 | 12.50 | 24 KiB (15.6% → 3.1%) | 83% | 43 | 1.356 | 12.50 |
| nussinov | 84,205,258 | 3.0 MiB | 0.06% | 15.93% | 0.976 | 0.068 | 9.83 | 20 KiB (13.1% → 3.3%) | 79% | 43 | 1.117 | 9.83 |
| seidel-2d | 158,404,001 | 1.2 MiB | 0.01% | 3.31% | 0.488 | 0.000 | 8.62 | 256 B (12.4% → 3.8%) | 92% | 43 | 0.000 | 0.00 |
| symm | 24,072,001 | 2.1 MiB | 0.14% | 25.42% | 1.482 | 0.092 | 17.45 | 256 B (79.8% → 62.3%) | 81% | 43 | 1.417 | 16.18 |
| syr2k | 34,761,841 | 2.1 MiB | 0.10% | 22.49% | 1.152 | 0.072 | 18.50 | 20 KiB (23.0% → 4.5%) | 81% | 43 | 1.312 | 18.50 |
| syrk | 23,193,841 | 1.8 MiB | 0.13% | 14.58% | 0.855 | 0.091 | 12.15 | 12 KiB (15.4% → 3.2%) | 85% | 43 | 0.983 | 12.15 |
| trisolve | 321,201 | 647.6 KiB | 3.23% | 5.55% | 0.054 | 0.019 | 0.66 | 5 KiB (4.4% → 3.8%) | 100% | 43 | 0.055 | 0.66 |
| trmm | 19,200,002 | 541.3 KiB | 0.05% | 25.81% | 1.228 | 0.020 | 22.86 | 16 KiB (30.7% → 7.9%) | 83% | 43 | 1.514 | 22.86 |

## Layout: rows padded to lines vs packed (21 PolyBench kernels, Cachegrind)

The model treats rows as line-aligned; the main sweep simulates that layout
(`--row-align 8`). The packed layout is the unpadded program (rows of 220
doubles straddle lines). Mean error in pp over all sizes and over sizes ≥ 1 KiB.

| kernel | aligned: mean | aligned: ≥ 1 KiB | packed: mean | packed: ≥ 1 KiB | packed: max |
|---|---:|---:|---:|---:|---:|
| 3mm | 0.452 | 0.556 | 0.466 | 0.571 | 16.11 |
| atax | 0.052 | 0.028 | 0.095 | 0.050 | 2.70 |
| bicg | 0.307 | 0.000 | 0.340 | 0.009 | 14.28 |
| cholesky | 0.137 | 0.139 | 0.137 | 0.139 | 1.22 |
| convolution | 0.180 | 0.222 | 0.180 | 0.221 | 9.49 |
| correlation | 1.497 | 1.708 | 1.497 | 1.708 | 44.19 |
| covariance | 1.555 | 1.745 | 1.555 | 1.745 | 44.35 |
| doitgen | 0.005 | 0.006 | 0.005 | 0.006 | 0.03 |
| floyd_warshall | 0.086 | 0.035 | 0.127 | 0.046 | 4.47 |
| gemm | 0.113 | 0.065 | 0.187 | 0.110 | 4.69 |
| gemver | 1.484 | 1.000 | 1.484 | 1.000 | 33.91 |
| gesummv | 0.677 | 0.000 | 0.677 | 0.000 | 24.94 |
| gramschmidt | 1.671 | 1.672 | 1.671 | 1.672 | 50.09 |
| lu | 0.163 | 0.128 | 0.163 | 0.128 | 2.98 |
| mvt | 1.100 | 1.356 | 1.100 | 1.356 | 12.50 |
| seidel-2d | 0.488 | 0.000 | 0.488 | 0.000 | 8.62 |
| symm | 1.482 | 1.417 | 1.482 | 1.417 | 17.45 |
| syr2k | 1.152 | 1.312 | 1.152 | 1.312 | 18.50 |
| syrk | 0.855 | 0.983 | 0.855 | 0.983 | 12.15 |
| trisolve | 0.054 | 0.055 | 0.054 | 0.055 | 0.66 |
| trmm | 1.228 | 1.514 | 1.228 | 1.514 | 22.86 |

## Per-kernel error against Dinero IV (powers of two only)

| suite | kernel | points | mean error (pp) | max (pp) | max at |
|---|---|---:|---:|---:|---|
| einsum | batch_matmul | 17 | 0.000 | 0.00 | 4 MiB |
| einsum | bilinear_transformation_pattern | 17 | 1.174 | 17.50 | 256 KiB |
| einsum | mahalanobis_distance_pattern | 17 | 1.178 | 20.00 | 64 B |
| einsum | vector_outer_product | 17 | 3.461 | 58.79 | 128 B |
| einsum | matrix_chain_5 | 17 | 0.002 | 0.03 | 128 KiB |
| einsum | maxcut_quantum_circuit_pattern | 17 | 2.801 | 25.09 | 128 B |
| einsum | tensor_network_2x3_pattern | 17 | 5.412 | 44.05 | 4 KiB |
| einsum | tensor_regression_network_pattern | 17 | 6.206 | 46.95 | 2 KiB |
| einsum | triplestore_query_pattern | 17 | 0.000 | 0.00 | 512 B |
| einsum | tucker_decomposition_pattern | 17 | 2.415 | 33.81 | 1 KiB |
| einsum | weighted_model_counting_pattern | 17 | 4.105 | 62.32 | 64 B |
| polybench | 2mm | 17 | 0.000 | 0.00 | 1 MiB |
| polybench | 3mm | 17 | 0.000 | 0.00 | 1 MiB |
| polybench | adi | 17 | 0.999 | 8.27 | 128 B |
| polybench | atax | 17 | 0.002 | 0.03 | 64 B |
| polybench | bicg | 17 | 0.840 | 14.28 | 256 B |
| polybench | cholesky | 17 | 0.169 | 0.83 | 128 B |
| polybench | convolution | 17 | 0.001 | 0.02 | 4 KiB |
| polybench | correlation | 17 | 2.897 | 44.19 | 32 KiB |
| polybench | covariance | 17 | 2.980 | 44.35 | 32 KiB |
| polybench | deriche | 17 | 3.605 | 26.25 | 128 B |
| polybench | doitgen | 17 | 0.044 | 0.68 | 64 B |
| polybench | durbin | 17 | 4.956 | 45.35 | 64 B |
| polybench | fdtd-2d | 17 | 0.682 | 6.29 | 128 B |
| polybench | floyd_warshall | 17 | 0.025 | 0.13 | 8 KiB |
| polybench | gemm | 17 | 0.000 | 0.00 | 2 KiB |
| polybench | gemver | 17 | 2.471 | 33.91 | 256 B |
| polybench | gesummv | 17 | 1.470 | 24.94 | 256 B |
| polybench | gramschmidt | 17 | 0.142 | 1.57 | 16 KiB |
| polybench | heat-3d | 17 | 0.844 | 6.94 | 128 B |
| polybench | jacobi-1d | 17 | 1.829 | 21.86 | 64 B |
| polybench | jacobi-2d | 17 | 0.494 | 8.33 | 256 B |
| polybench | lu | 17 | 0.090 | 0.76 | 1 MiB |
| polybench | ludcmp | 17 | 0.890 | 9.64 | 16 KiB |
| polybench | mvt | 17 | 0.877 | 12.50 | 16 KiB |
| polybench | nussinov | 17 | 0.771 | 9.29 | 16 KiB |
| polybench | seidel-2d | 17 | 0.724 | 8.62 | 256 B |
| polybench | symm | 17 | 2.145 | 17.45 | 256 B |
| polybench | syr2k | 17 | 0.490 | 5.12 | 16 KiB |
| polybench | syrk | 17 | 0.431 | 3.02 | 8 KiB |
| polybench | trisolve | 17 | 0.047 | 0.23 | 4 KiB |
| polybench | trmm | 17 | 1.488 | 22.86 | 16 KiB |

## Simulator agreement (Cachegrind vs Dinero, common sizes)

| suite | kernel | sizes | Cachegrind refs | Dinero refs | max miss-count difference | max ratio difference (pp) |
|---|---|---:|---:|---:|---:|---:|
| einsum | batch_matmul | 16 | 67,371,011 | 67,371,008 | 2 | 0.0000 |
| einsum | bilinear_transformation_pattern | 16 | 83,894,274 | 83,894,272 | 1 | 0.0000 |
| einsum | mahalanobis_distance_pattern | 16 | 20,482 | 20,481 | 1 | 0.0048 |
| einsum | vector_outer_product | 16 | 12,289 | 12,288 | 1 | 0.0078 |
| einsum | matrix_chain_5 | 16 | 4,210,689 | 4,210,688 | 1 | 0.0000 |
| einsum | maxcut_quantum_circuit_pattern | 16 | 234,918,083 | 234,918,081 | 1 | 0.0000 |
| einsum | tensor_network_2x3_pattern | 16 | 102,510,595 | 102,510,593 | 1 | 0.0000 |
| einsum | tensor_regression_network_pattern | 16 | 206,569,990 | 206,569,984 | 2 | 0.0000 |
| einsum | triplestore_query_pattern | 16 | 1,310,849 | 1,310,848 | 1 | 0.0001 |
| einsum | tucker_decomposition_pattern | 16 | 8,650,755 | 8,650,752 | 2 | 0.0000 |
| einsum | weighted_model_counting_pattern | 16 | 1,110,018 | 1,110,017 | 1 | 0.0001 |
| polybench | 2mm | 16 | 58,937,401 | 58,937,400 | 1 | 0.0000 |
| polybench | 3mm | 16 | 91,311,901 | 91,311,900 | 1 | 0.0000 |
| polybench | adi | 16 | 31,363,201 | 31,363,200 | 1 | 0.0000 |
| polybench | atax | 16 | 1,279,591 | 1,279,590 | 1 | 0.0001 |
| polybench | bicg | 16 | 1,119,711 | 1,119,710 | 1 | 0.0001 |
| polybench | cholesky | 16 | 42,826,801 | 42,826,800 | 1 | 0.0000 |
| polybench | convolution | 16 | 126,715,618 | 126,715,617 | 1 | 0.0000 |
| polybench | correlation | 16 | 30,601,321 | 30,601,320 | 1 | 0.0000 |
| polybench | covariance | 16 | 34,211,073 | 34,211,072 | 1 | 0.0000 |
| polybench | deriche | 16 | 6,912,001 | 6,912,000 | 1 | 0.0000 |
| polybench | doitgen | 16 | 67,895,297 | 67,895,296 | 1 | 0.0000 |
| polybench | durbin | 16 | 559,402 | 559,401 | 1 | 0.0002 |
| polybench | fdtd-2d | 16 | 66,808,601 | 66,808,600 | 1 | 0.0000 |
| polybench | floyd_warshall | 16 | 500,000,001 | 500,000,000 | 1 | 0.0000 |
| polybench | gemm | 16 | 42,328,001 | 42,328,000 | 1 | 0.0000 |
| polybench | gemver | 16 | 2,241,201 | 2,241,200 | 1 | 0.0000 |
| polybench | gesummv | 16 | 525,569 | 525,568 | 1 | 0.0002 |
| polybench | gramschmidt | 16 | 34,571,641 | 34,571,640 | 1 | 0.0000 |
| polybench | heat-3d | 16 | 120,718,401 | 120,718,400 | 1 | 0.0000 |
| polybench | jacobi-1d | 16 | 318,401 | 318,400 | 1 | 0.0003 |
| polybench | jacobi-2d | 16 | 73,804,801 | 73,804,800 | 1 | 0.0000 |
| polybench | lu | 16 | 85,413,402 | 85,413,400 | 1 | 0.0000 |
| polybench | ludcmp | 16 | 85,894,201 | 85,894,200 | 1 | 0.0000 |
| polybench | mvt | 16 | 1,280,001 | 1,280,000 | 1 | 0.0001 |
| polybench | nussinov | 16 | 84,205,258 | 84,205,252 | 1 | 0.0000 |
| polybench | seidel-2d | 16 | 158,404,001 | 158,404,000 | 1 | 0.0000 |
| polybench | symm | 16 | 24,072,001 | 24,072,000 | 1 | 0.0000 |
| polybench | syr2k | 16 | 34,761,841 | 34,761,840 | 1 | 0.0000 |
| polybench | syrk | 16 | 23,193,841 | 23,193,840 | 1 | 0.0000 |
| polybench | trisolve | 16 | 321,201 | 321,200 | 1 | 0.0003 |
| polybench | trmm | 16 | 19,200,002 | 19,200,000 | 1 | 0.0000 |

## Einsum port validation (original C vs MLIR port, Cachegrind)

`scripts/40-validate-ports.sh`: the C kernel from
`analyzer/misc/einsum/constant_global/` compiled with `clang -O3` behind the
same `_start` wrapper, versus the MLIR-derived program. The C build makes one
call, whose return address and frame add four stack references.

| kernel | cache | C refs | C misses | MLIR refs | MLIR misses | Δ refs | Δ misses |
|---|---:|---:|---:|---:|---:|---:|---:|
| batch_matmul | 256 B | 67,371,017 | 18,907,140 | 67,371,011 | 18,907,138 | 6 | 2 |
| batch_matmul | 4 KiB | 67,371,017 | 18,907,140 | 67,371,011 | 18,907,138 | 6 | 2 |
| batch_matmul | 64 KiB | 67,371,017 | 98,308 | 67,371,011 | 98,306 | 6 | 2 |
| batch_matmul | 1 MiB | 67,371,017 | 98,308 | 67,371,011 | 98,306 | 6 | 2 |
| bilinear_transformation_pattern | 256 B | 83,894,279 | 18,908,163 | 83,894,274 | 18,908,161 | 5 | 2 |
| bilinear_transformation_pattern | 4 KiB | 83,894,279 | 18,908,163 | 83,894,274 | 18,908,161 | 5 | 2 |
| bilinear_transformation_pattern | 64 KiB | 83,894,279 | 16,811,521 | 83,894,274 | 16,811,520 | 5 | 1 |
| bilinear_transformation_pattern | 1 MiB | 83,894,279 | 2,099,198 | 83,894,274 | 2,099,197 | 5 | 1 |
| mahalanobis_distance_pattern | 256 B | 20,486 | 1,035 | 20,482 | 1,034 | 4 | 1 |
| mahalanobis_distance_pattern | 4 KiB | 20,486 | 531 | 20,482 | 530 | 4 | 1 |
| mahalanobis_distance_pattern | 64 KiB | 20,486 | 530 | 20,482 | 530 | 4 | 0 |
| mahalanobis_distance_pattern | 1 MiB | 20,486 | 530 | 20,482 | 530 | 4 | 0 |
| vector_outer_product | 256 B | 12,293 | 1,034 | 12,289 | 1,033 | 4 | 1 |
| vector_outer_product | 4 KiB | 12,293 | 530 | 12,289 | 529 | 4 | 1 |
| vector_outer_product | 64 KiB | 12,293 | 529 | 12,289 | 529 | 4 | 0 |
| vector_outer_product | 1 MiB | 12,293 | 529 | 12,289 | 529 | 4 | 0 |
| matrix_chain_5 | 256 B | 4,210,693 | 1,181,700 | 4,210,689 | 1,181,697 | 4 | 3 |
| matrix_chain_5 | 4 KiB | 4,210,693 | 1,181,700 | 4,210,689 | 1,181,697 | 4 | 3 |
| matrix_chain_5 | 64 KiB | 4,210,693 | 6,148 | 4,210,689 | 6,145 | 4 | 3 |
| matrix_chain_5 | 1 MiB | 4,210,693 | 4,610 | 4,210,689 | 4,609 | 4 | 1 |
| maxcut_quantum_circuit_pattern | 256 B | 234,918,088 | 111,459,523 | 234,918,083 | 111,459,522 | 5 | 1 |
| maxcut_quantum_circuit_pattern | 4 KiB | 234,918,088 | 8,730,707 | 234,918,083 | 8,730,706 | 5 | 1 |
| maxcut_quantum_circuit_pattern | 64 KiB | 234,918,088 | 6,328,410 | 234,918,083 | 6,328,409 | 5 | 1 |
| maxcut_quantum_circuit_pattern | 1 MiB | 234,918,088 | 6,328,399 | 234,918,083 | 6,328,398 | 5 | 1 |
| tensor_network_2x3_pattern | 256 B | 102,510,600 | 58,008,067 | 102,510,595 | 58,008,066 | 5 | 1 |
| tensor_network_2x3_pattern | 4 KiB | 102,510,600 | 57,972,227 | 102,510,595 | 57,972,226 | 5 | 1 |
| tensor_network_2x3_pattern | 64 KiB | 102,510,600 | 4,394,875 | 102,510,595 | 4,394,874 | 5 | 1 |
| tensor_network_2x3_pattern | 1 MiB | 102,510,600 | 4,392,406 | 102,510,595 | 4,392,405 | 5 | 1 |
| tensor_regression_network_pattern | 256 B | 206,569,999 | 147,849,509 | 206,569,990 | 147,849,506 | 9 | 3 |
| tensor_regression_network_pattern | 4 KiB | 206,569,999 | 24,269,668 | 206,569,990 | 24,269,666 | 9 | 2 |
| tensor_regression_network_pattern | 64 KiB | 206,569,999 | 22,152,100 | 206,569,990 | 22,152,098 | 9 | 2 |
| tensor_regression_network_pattern | 1 MiB | 206,569,999 | 20,185,540 | 206,569,990 | 20,185,538 | 9 | 2 |
| triplestore_query_pattern | 256 B | 1,310,853 | 295,442 | 1,310,849 | 295,441 | 4 | 1 |
| triplestore_query_pattern | 4 KiB | 1,310,853 | 295,441 | 1,310,849 | 295,440 | 4 | 1 |
| triplestore_query_pattern | 64 KiB | 1,310,853 | 1,042 | 1,310,849 | 1,041 | 4 | 1 |
| triplestore_query_pattern | 1 MiB | 1,310,853 | 1,041 | 1,310,849 | 1,041 | 4 | 0 |
| tucker_decomposition_pattern | 256 B | 8,650,761 | 4,063,234 | 8,650,755 | 4,063,233 | 6 | 1 |
| tucker_decomposition_pattern | 4 KiB | 8,650,761 | 320,066 | 8,650,755 | 320,065 | 6 | 1 |
| tucker_decomposition_pattern | 64 KiB | 8,650,761 | 189,026 | 8,650,755 | 189,025 | 6 | 1 |
| tucker_decomposition_pattern | 1 MiB | 8,650,761 | 65,315 | 8,650,755 | 65,314 | 6 | 1 |
| weighted_model_counting_pattern | 256 B | 1,110,022 | 112,157 | 1,110,018 | 112,154 | 4 | 3 |
| weighted_model_counting_pattern | 4 KiB | 1,110,022 | 71,213 | 1,110,018 | 71,210 | 4 | 3 |
| weighted_model_counting_pattern | 64 KiB | 1,110,022 | 38,445 | 1,110,018 | 38,442 | 4 | 3 |
| weighted_model_counting_pattern | 1 MiB | 1,110,022 | 37,203 | 1,110,018 | 37,202 | 4 | 1 |

## Cost

| suite | kernel | analyzer wall (s) | turning points |
|---|---|---:|---:|
| einsum | batch_matmul | 1.6 | 14 |
| einsum | bilinear_transformation_pattern | 5.2 | 532 |
| einsum | mahalanobis_distance_pattern | 0.5 | 12 |
| einsum | vector_outer_product | 0.1 | 9 |
| einsum | matrix_chain_5 | 39.3 | 30 |
| einsum | maxcut_quantum_circuit_pattern | 193.1 | 2393 |
| einsum | tensor_network_2x3_pattern | 33.7 | 1683 |
| einsum | tensor_regression_network_pattern | 153.7 | 524518 |
| einsum | triplestore_query_pattern | 2.2 | 25 |
| einsum | tucker_decomposition_pattern | 26.1 | 155 |
| einsum | weighted_model_counting_pattern | 34.3 | 3710 |
| polybench | 2mm | 0.0 | 8672 |
| polybench | 3mm | 21.8 | 18940 |
| polybench | adi | 0.0 | 1554 |
| polybench | atax | 2.2 | 19 |
| polybench | bicg | 1.7 | 21 |
| polybench | cholesky | 20.1 | 27596 |
| polybench | convolution | 1.8 | 85 |
| polybench | correlation | 98.3 | 69968 |
| polybench | covariance | 30.6 | 66545 |
| polybench | deriche | 0.0 | 396791 |
| polybench | doitgen | 5.0 | 33 |
| polybench | durbin | 0.0 | 1963 |
| polybench | fdtd-2d | 0.0 | 34411 |
| polybench | floyd_warshall | 8.6 | 5972 |
| polybench | gemm | 1.0 | 66 |
| polybench | gemver | 10.7 | 41305 |
| polybench | gesummv | 4.5 | 14 |
| polybench | gramschmidt | 7.1 | 102153 |
| polybench | heat-3d | 0.0 | 41 |
| polybench | jacobi-1d | 0.0 | 12 |
| polybench | jacobi-2d | 0.0 | 26 |
| polybench | lu | 10.7 | 185731 |
| polybench | ludcmp | 0.0 | 213804 |
| polybench | mvt | 1.2 | 2370 |
| polybench | nussinov | 0.0 | 181305 |
| polybench | seidel-2d | 14.6 | 19 |
| polybench | symm | 6.8 | 30884 |
| polybench | syr2k | 4.0 | 28381 |
| polybench | syrk | 1.1 | 16204 |
| polybench | trisolve | 2.1 | 1100 |
| polybench | trmm | 1.6 | 18235 |

Simulation CPU time (sum over all points):
einsum/cachegrind 4951 s,
einsum/dinero 1694 s,
polybench/cachegrind 8473 s,
polybench/dinero 3655 s.

## Reproducing

```
nix develop                     # analyzer/cachegrind-runner toolchain, valgrind, dineroIV, python
cargo build --release -p analyzer -p cachegrind-runner
new-data/scripts/run-all.sh     # ≈ 15 min on 32 cores; set SYMBOLICA_LICENSE to parallelize the analyzer
```

Stages can be run individually (`10-predict.sh`, `20-cachegrind.sh`,
`25-cachegrind-packed.sh`, `30-dinero.sh`, `40-validate-ports.sh`,
`50-summarize.py`, `60-plot.py`);
`KERNELS_ONLY=<regex>` and `SUITES_ONLY=<suite>` restrict a stage, and
`NEWDATA_OUT=<dir>` redirects all outputs.
