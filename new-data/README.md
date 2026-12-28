# Miss-ratio accuracy, fully associative LRU

Everything in this directory is produced by `scripts/run-all.sh` from the
kernels in `kernels/` (repository state `d6f156b-dirty`); this file is rendered by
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
* **Prediction.** `analyzer barvinok --block-size=8 --infinite-repeat` per kernel, giving a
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
| einsum | cachegrind | all sizes | 583 | 0.578 | 0.000 | 0.451 | 46.950 | 93% | 90% |
| einsum | cachegrind | >= 1 KiB | 473 | 0.560 | 0.000 | 0.094 | 46.950 | 94% | 91% |
| einsum | dinero | all sizes | 187 | 0.682 | 0.000 | 0.094 | 46.950 | 93% | 91% |
| einsum | dinero | >= 1 KiB | 143 | 0.868 | 0.000 | 0.444 | 46.950 | 92% | 90% |
| polybench | cachegrind | all sizes | 1643 | 0.727 | 0.000 | 0.429 | 44.356 | 93% | 86% |
| polybench | cachegrind | >= 1 KiB | 1333 | 0.468 | 0.000 | 0.405 | 44.356 | 93% | 87% |
| polybench | dinero | all sizes | 527 | 0.634 | 0.000 | 0.264 | 44.356 | 94% | 87% |
| polybench | dinero | >= 1 KiB | 403 | 0.448 | 0.000 | 0.161 | 44.356 | 95% | 89% |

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
| bilinear_transformation_pattern | 83,894,274 | 2.1 MiB | 0.04% | 19.75% | 0.000 | 0.000 | 0.00 | 2 MiB (2.5% → 2.5%) | 100% | 43 | 0.000 | 0.00 |
| mahalanobis_distance_pattern | 20,482 | 33.1 KiB | 2.58% | 5.93% | 0.006 | 0.005 | 0.01 | 1 KiB (5.0% → 5.0%) | 100% | 43 | 0.005 | 0.01 |
| vector_outer_product | 12,289 | 33.0 KiB | 4.30% | 6.88% | 0.008 | 0.008 | 0.01 | 4 MiB (4.3% → 4.3%) | 100% | 43 | 0.008 | 0.01 |
| matrix_chain_5 | 4,210,689 | 288.0 KiB | 0.11% | 11.72% | 0.001 | 0.000 | 0.03 | 128 KiB (0.1% → 0.1%) | 100% | 43 | 0.001 | 0.03 |
| maxcut_quantum_circuit_pattern | 234,918,083 | 384.2 MiB | 2.68% | 7.69% | 0.910 | 0.000 | 41.05 | 320 B (47.4% → 6.4%) | 96% | 43 | 0.167 | 1.79 |
| tensor_network_2x3_pattern | 102,510,595 | 10.2 MiB | 0.16% | 23.46% | 0.116 | 0.000 | 4.03 | 2 MiB (4.3% → 0.2%) | 98% | 43 | 0.143 | 4.03 |
| tensor_regression_network_pattern | 206,569,990 | 56.0 MiB | 0.44% | 27.16% | 3.956 | 0.063 | 46.95 | 2 KiB (61.7% → 14.7%) | 62% | 43 | 4.604 | 46.95 |
| triplestore_query_pattern | 1,310,849 | 65.0 KiB | 0.08% | 10.87% | 0.005 | 0.000 | 0.27 | 40 KiB (0.3% → 0.1%) | 100% | 43 | 0.006 | 0.27 |
| tucker_decomposition_pattern | 8,650,755 | 2.5 MiB | 0.47% | 11.52% | 1.171 | 0.006 | 33.81 | 1 KiB (40.4% → 6.6%) | 70% | 43 | 1.131 | 33.81 |
| weighted_model_counting_pattern | 1,110,018 | 2.2 MiB | 3.28% | 6.05% | 0.187 | 0.000 | 3.60 | 1 KiB (10.1% → 6.5%) | 94% | 43 | 0.100 | 3.60 |
### polybench

| kernel | accesses | footprint | cold floor | mean miss ratio | mean error (pp) | median (pp) | max (pp) | max at | ≤ 1 pp | ≥ 1 KiB: points | ≥ 1 KiB: mean (pp) | ≥ 1 KiB: max (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 2mm | 58,937,401 | 1.5 MiB | 0.04% | 15.51% | 0.030 | 0.000 | 1.50 | 14 KiB (15.4% → 13.9%) | 98% | 43 | 0.036 | 1.50 |
| 3mm | 91,311,901 | 2.1 MiB | 0.04% | 15.61% | 0.142 | 0.000 | 6.54 | 14 KiB (19.4% → 12.8%) | 98% | 43 | 0.175 | 6.54 |
| adi | 31,363,201 | 621.9 KiB | 0.03% | 15.43% | 1.178 | 0.001 | 13.95 | 12 KiB (20.3% → 6.3%) | 81% | 43 | 1.005 | 13.95 |
| atax | 1,279,591 | 1.2 MiB | 1.60% | 5.03% | 0.847 | 0.000 | 43.65 | 192 B (7.9% → 51.5%) | 96% | 43 | 0.028 | 1.01 |
| bicg | 1,119,711 | 1.2 MiB | 1.81% | 6.67% | 1.212 | 0.000 | 37.46 | 320 B (7.2% → 44.6%) | 94% | 43 | 0.000 | 0.00 |
| cholesky | 42,826,801 | 637.5 KiB | 0.02% | 4.83% | 0.128 | 0.007 | 1.36 | 384 KiB (1.7% → 0.4%) | 96% | 43 | 0.138 | 1.36 |
| convolution | 126,715,618 | 3.9 MiB | 0.05% | 5.84% | 0.180 | 0.000 | 9.51 | 5 KiB (9.9% → 0.4%) | 98% | 43 | 0.222 | 9.51 |
| correlation | 30,601,321 | 941.2 KiB | 0.05% | 29.57% | 0.967 | 0.001 | 44.19 | 32 KiB (47.4% → 3.2%) | 94% | 43 | 1.175 | 44.19 |
| covariance | 34,211,073 | 1.0 MiB | 0.05% | 29.63% | 0.977 | 0.002 | 44.36 | 32 KiB (47.5% → 3.1%) | 94% | 43 | 1.180 | 44.36 |
| deriche | 6,912,001 | 10.5 MiB | 2.50% | 21.12% | 1.569 | 0.000 | 17.50 | 80 KiB (26.2% → 8.7%) | 89% | 43 | 1.833 | 17.50 |
| doitgen | 67,895,297 | 2.0 MiB | 0.05% | 11.63% | 0.005 | 0.000 | 0.03 | 2 KiB (27.9% → 27.9%) | 100% | 43 | 0.006 | 0.03 |
| durbin | 559,402 | 9.4 KiB | 0.03% | 4.83% | 0.193 | 0.000 | 1.75 | 5 KiB (4.7% → 3.0%) | 92% | 43 | 0.211 | 1.75 |
| fdtd-2d | 66,808,601 | 1.1 MiB | 0.03% | 8.16% | 0.399 | 0.000 | 11.68 | 128 B (57.0% → 68.7%) | 96% | 43 | 0.079 | 0.96 |
| floyd_warshall | 500,000,001 | 1.9 MiB | 0.01% | 5.72% | 0.825 | 0.000 | 43.31 | 192 B (9.3% → 52.6%) | 98% | 43 | 0.000 | 0.01 |
| gemm | 42,328,001 | 1.1 MiB | 0.04% | 5.16% | 0.875 | 0.000 | 43.55 | 192 B (9.5% → 53.1%) | 96% | 43 | 0.065 | 2.81 |
| gemver | 2,241,201 | 1.2 MiB | 0.91% | 10.30% | 1.283 | 0.003 | 18.74 | 192 B (46.4% → 65.2%) | 81% | 43 | 0.937 | 7.14 |
| gesummv | 525,569 | 1.0 MiB | 3.14% | 7.28% | 0.883 | 0.000 | 24.94 | 256 B (26.5% → 51.4%) | 96% | 43 | 0.000 | 0.00 |
| gramschmidt | 34,571,641 | 982.5 KiB | 0.05% | 38.04% | 1.071 | 0.000 | 40.34 | 24 KiB (66.7% → 26.4%) | 96% | 43 | 1.320 | 40.34 |
| heat-3d | 120,718,401 | 997.5 KiB | 0.01% | 7.92% | 0.654 | 0.000 | 33.73 | 384 B (12.9% → 46.7%) | 98% | 43 | 0.022 | 0.93 |
| jacobi-1d | 318,401 | 6.2 KiB | 0.03% | 2.68% | 0.239 | 0.000 | 12.63 | 128 B (15.5% → 28.1%) | 98% | 43 | 0.000 | 0.00 |
| jacobi-2d | 73,804,801 | 1000.0 KiB | 0.02% | 8.36% | 0.708 | 0.000 | 37.30 | 256 B (16.9% → 54.2%) | 98% | 43 | 0.005 | 0.20 |
| lu | 85,413,402 | 1.2 MiB | 0.02% | 5.38% | 0.929 | 0.002 | 43.22 | 192 B (9.3% → 52.5%) | 94% | 43 | 0.133 | 1.65 |
| ludcmp | 85,894,201 | 1.2 MiB | 0.02% | 15.20% | 0.587 | 0.009 | 9.82 | 16 KiB (13.0% → 3.2%) | 87% | 43 | 0.722 | 9.82 |
| mvt | 1,280,001 | 1.2 MiB | 1.58% | 11.79% | 1.513 | 0.002 | 32.81 | 192 B (17.2% → 50.0%) | 81% | 43 | 1.102 | 12.50 |
| nussinov | 84,205,258 | 1015.6 KiB | 0.02% | 15.93% | 0.613 | 0.014 | 9.87 | 20 KiB (13.1% → 3.3%) | 85% | 43 | 0.749 | 9.87 |
| seidel-2d | 158,404,001 | 1.2 MiB | 0.01% | 3.31% | 0.823 | 0.000 | 15.05 | 128 B (32.3% → 47.4%) | 92% | 43 | 0.000 | 0.00 |
| symm | 24,072,001 | 912.5 KiB | 0.06% | 25.42% | 0.705 | 0.015 | 16.26 | 20 KiB (21.3% → 5.0%) | 89% | 43 | 0.868 | 16.26 |
| syr2k | 34,761,841 | 982.5 KiB | 0.05% | 22.49% | 1.183 | 0.022 | 28.90 | 320 B (39.3% → 68.2%) | 87% | 43 | 0.770 | 13.47 |
| syrk | 23,193,841 | 607.5 KiB | 0.04% | 14.58% | 0.988 | 0.017 | 21.73 | 192 B (31.0% → 52.7%) | 89% | 43 | 0.705 | 12.24 |
| trisolve | 321,201 | 643.8 KiB | 3.21% | 5.55% | 0.035 | 0.000 | 0.61 | 5 KiB (4.4% → 3.8%) | 100% | 43 | 0.033 | 0.61 |
| trmm | 19,200,002 | 535.9 KiB | 0.04% | 25.81% | 0.793 | 0.004 | 16.82 | 20 KiB (20.0% → 3.2%) | 87% | 43 | 0.977 | 16.82 |

## Layout: rows padded to lines vs packed (31 PolyBench kernels, Cachegrind)

The model treats rows as line-aligned; the main sweep simulates that layout
(`--row-align 8`). The packed layout is the unpadded program (rows of 220
doubles straddle lines). Mean error in pp over all sizes and over sizes ≥ 1 KiB.

| kernel | aligned: mean | aligned: ≥ 1 KiB | packed: mean | packed: ≥ 1 KiB | packed: max |
|---|---:|---:|---:|---:|---:|
| 2mm | 0.030 | 0.036 | 0.059 | 0.066 | 1.47 |
| 3mm | 0.142 | 0.175 | 0.157 | 0.189 | 6.52 |
| adi | 1.178 | 1.005 | 1.178 | 1.005 | 13.95 |
| atax | 0.847 | 0.028 | 0.846 | 0.050 | 42.50 |
| bicg | 1.212 | 0.000 | 1.195 | 0.009 | 36.12 |
| cholesky | 0.128 | 0.138 | 0.128 | 0.138 | 1.36 |
| convolution | 0.180 | 0.222 | 0.180 | 0.221 | 9.49 |
| correlation | 0.967 | 1.175 | 0.967 | 1.175 | 44.19 |
| covariance | 0.977 | 1.180 | 0.977 | 1.180 | 44.36 |
| deriche | 1.569 | 1.833 | 1.569 | 1.833 | 17.50 |
| doitgen | 0.005 | 0.006 | 0.005 | 0.006 | 0.03 |
| durbin | 0.193 | 0.211 | 0.193 | 0.211 | 1.75 |
| fdtd-2d | 0.399 | 0.079 | 0.399 | 0.079 | 11.68 |
| floyd_warshall | 0.825 | 0.000 | 0.820 | 0.024 | 41.84 |
| gemm | 0.875 | 0.065 | 0.891 | 0.110 | 42.01 |
| gemver | 1.283 | 0.937 | 1.283 | 0.937 | 18.74 |
| gesummv | 0.883 | 0.000 | 0.883 | 0.000 | 24.94 |
| gramschmidt | 1.071 | 1.320 | 1.071 | 1.320 | 40.34 |
| heat-3d | 0.654 | 0.022 | 0.654 | 0.022 | 33.73 |
| jacobi-1d | 0.239 | 0.000 | 0.239 | 0.000 | 12.63 |
| jacobi-2d | 0.708 | 0.005 | 0.760 | 0.128 | 33.35 |
| lu | 0.929 | 0.133 | 0.929 | 0.133 | 43.22 |
| ludcmp | 0.587 | 0.722 | 0.587 | 0.722 | 9.82 |
| mvt | 1.513 | 1.102 | 1.513 | 1.102 | 32.81 |
| nussinov | 0.613 | 0.749 | 0.614 | 0.749 | 9.87 |
| seidel-2d | 0.823 | 0.000 | 0.823 | 0.000 | 15.05 |
| symm | 0.705 | 0.868 | 0.705 | 0.868 | 16.26 |
| syr2k | 1.183 | 0.770 | 1.183 | 0.770 | 28.90 |
| syrk | 0.988 | 0.705 | 0.988 | 0.705 | 21.73 |
| trisolve | 0.035 | 0.033 | 0.035 | 0.033 | 0.61 |
| trmm | 0.793 | 0.977 | 0.793 | 0.977 | 16.82 |

## Per-kernel error against Dinero IV (powers of two only)

| suite | kernel | points | mean error (pp) | max (pp) | max at |
|---|---|---:|---:|---:|---|
| einsum | batch_matmul | 17 | 0.000 | 0.00 | 32 KiB |
| einsum | bilinear_transformation_pattern | 17 | 0.000 | 0.00 | 2 MiB |
| einsum | mahalanobis_distance_pattern | 17 | 0.001 | 0.00 | 1 KiB |
| einsum | vector_outer_product | 17 | 0.000 | 0.00 | 1 KiB |
| einsum | matrix_chain_5 | 17 | 0.002 | 0.03 | 128 KiB |
| einsum | maxcut_quantum_circuit_pattern | 17 | 0.163 | 1.79 | 1 KiB |
| einsum | tensor_network_2x3_pattern | 17 | 0.269 | 4.03 | 2 MiB |
| einsum | tensor_regression_network_pattern | 17 | 4.476 | 46.95 | 2 KiB |
| einsum | triplestore_query_pattern | 17 | 0.000 | 0.00 | 32 KiB |
| einsum | tucker_decomposition_pattern | 17 | 2.374 | 33.81 | 1 KiB |
| einsum | weighted_model_counting_pattern | 17 | 0.222 | 3.60 | 1 KiB |
| polybench | 2mm | 17 | 0.000 | 0.00 | 1 MiB |
| polybench | 3mm | 17 | 0.000 | 0.00 | 1 MiB |
| polybench | adi | 17 | 0.999 | 8.27 | 128 B |
| polybench | atax | 17 | 0.000 | 0.00 | 4 KiB |
| polybench | bicg | 17 | 0.840 | 14.28 | 256 B |
| polybench | cholesky | 17 | 0.142 | 0.90 | 512 KiB |
| polybench | convolution | 17 | 0.001 | 0.02 | 4 KiB |
| polybench | correlation | 17 | 2.655 | 44.19 | 32 KiB |
| polybench | covariance | 17 | 2.702 | 44.36 | 32 KiB |
| polybench | deriche | 17 | 1.289 | 17.50 | 64 KiB |
| polybench | doitgen | 17 | 0.005 | 0.03 | 2 KiB |
| polybench | durbin | 17 | 0.140 | 1.02 | 8 KiB |
| polybench | fdtd-2d | 17 | 0.997 | 11.68 | 128 B |
| polybench | floyd_warshall | 17 | 0.023 | 0.39 | 128 B |
| polybench | gemm | 17 | 0.000 | 0.00 | 2 KiB |
| polybench | gemver | 17 | 0.897 | 7.14 | 256 B |
| polybench | gesummv | 17 | 1.470 | 24.94 | 256 B |
| polybench | gramschmidt | 17 | 0.031 | 0.46 | 256 KiB |
| polybench | heat-3d | 17 | 0.000 | 0.00 | 512 KiB |
| polybench | jacobi-1d | 17 | 0.743 | 12.63 | 128 B |
| polybench | jacobi-2d | 17 | 2.206 | 37.30 | 256 B |
| polybench | lu | 17 | 0.086 | 0.84 | 1 MiB |
| polybench | ludcmp | 17 | 0.701 | 9.82 | 16 KiB |
| polybench | mvt | 17 | 0.233 | 1.56 | 16 KiB |
| polybench | nussinov | 17 | 0.332 | 4.23 | 16 KiB |
| polybench | seidel-2d | 17 | 1.392 | 15.05 | 128 B |
| polybench | symm | 17 | 0.449 | 4.76 | 16 KiB |
| polybench | syr2k | 17 | 0.257 | 2.23 | 512 KiB |
| polybench | syrk | 17 | 0.316 | 2.44 | 16 KiB |
| polybench | trisolve | 17 | 0.038 | 0.44 | 128 B |
| polybench | trmm | 17 | 0.716 | 10.76 | 16 KiB |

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
| einsum | batch_matmul | 1.4 | 11 |
| einsum | bilinear_transformation_pattern | 4.8 | 525 |
| einsum | mahalanobis_distance_pattern | 0.4 | 9 |
| einsum | vector_outer_product | 0.1 | 6 |
| einsum | matrix_chain_5 | 36.8 | 27 |
| einsum | maxcut_quantum_circuit_pattern | 171.0 | 2251 |
| einsum | tensor_network_2x3_pattern | 29.8 | 1357 |
| einsum | tensor_regression_network_pattern | 129.3 | 524438 |
| einsum | triplestore_query_pattern | 1.9 | 20 |
| einsum | tucker_decomposition_pattern | 22.1 | 80 |
| einsum | weighted_model_counting_pattern | 30.1 | 3636 |
| polybench | 2mm | 8.0 | 8663 |
| polybench | 3mm | 19.3 | 18928 |
| polybench | adi | 6.6 | 1363 |
| polybench | atax | 2.0 | 16 |
| polybench | bicg | 1.5 | 19 |
| polybench | cholesky | 18.2 | 24274 |
| polybench | convolution | 1.7 | 64 |
| polybench | correlation | 84.7 | 30874 |
| polybench | covariance | 27.0 | 25123 |
| polybench | deriche | 11.5 | 432177 |
| polybench | doitgen | 4.4 | 40 |
| polybench | durbin | 13.2 | 1878 |
| polybench | fdtd-2d | 41.4 | 28025 |
| polybench | floyd_warshall | 10.3 | 3238 |
| polybench | gemm | 0.9 | 64 |
| polybench | gemver | 9.8 | 40958 |
| polybench | gesummv | 4.1 | 12 |
| polybench | gramschmidt | 60.7 | 57871 |
| polybench | heat-3d | 633.6 | 39 |
| polybench | jacobi-1d | 1.8 | 11 |
| polybench | jacobi-2d | 27.5 | 26 |
| polybench | lu | 14.3 | 189620 |
| polybench | ludcmp | 372.3 | 106968 |
| polybench | mvt | 1.1 | 801 |
| polybench | nussinov | 227.3 | 156140 |
| polybench | seidel-2d | 12.9 | 17 |
| polybench | symm | 6.1 | 30408 |
| polybench | syr2k | 3.5 | 28507 |
| polybench | syrk | 0.9 | 16336 |
| polybench | trisolve | 1.9 | 512 |
| polybench | trmm | 1.4 | 18282 |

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
