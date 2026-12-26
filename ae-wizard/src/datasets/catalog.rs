use std::path::{Path, PathBuf};

use crate::types::{DatasetId, EnvInfo, ParallelConfig, PlotArtifact, RunMode, StageSpec};

pub const BLOCK_BYTES: u64 = 64;
pub const ELEMENTS_PER_BLOCK: usize = 8;
pub const MAX_DENSE_BYTES: u64 = 1 << 20; // 1 MiB
pub const MAX_CACHE_BYTES: u64 = 4 << 20; // 4 MiB
pub const MIN_CACHEGRIND_BYTES: u64 = 2 * BLOCK_BYTES; // 128 B
pub const LL_BYTES: u64 = 8 << 20; // 8 MiB
pub const LL_ASSOC: usize = 16;
pub const ROW_ALIGN: usize = 8;
pub const ASSOC_CONV_MAX_POINTS: usize = 200_000;

/// 11 Einsum tensor-contraction kernels (exact order from `new-data/scripts/00-env.sh`).
pub const EINSUM_KERNELS: &[&str] = &[
    "batch_matmul",
    "bilinear_transformation_pattern",
    "mahalanobis_distance_pattern",
    "vector_outer_product",
    "matrix_chain_5",
    "maxcut_quantum_circuit_pattern",
    "tensor_network_2x3_pattern",
    "tensor_regression_network_pattern",
    "triplestore_query_pattern",
    "tucker_decomposition_pattern",
    "weighted_model_counting_pattern",
];

/// 21 PolyBench constant-size kernels (exact order from `new-data/scripts/00-env.sh`).
pub const POLYBENCH_KERNELS: &[&str] = &[
    "3mm",
    "atax",
    "bicg",
    "cholesky",
    "convolution",
    "correlation",
    "covariance",
    "doitgen",
    "floyd_warshall",
    "gemm",
    "gemver",
    "gesummv",
    "gramschmidt",
    "lu",
    "mvt",
    "seidel-2d",
    "symm",
    "syr2k",
    "syrk",
    "trisolve",
    "trmm",
];

/// The ten further PolyBench kernels of the author response. They complete the 31 kernels, but
/// they are kept apart because the tables and figures of the paper cover the 21 kernels above.
pub const ADDITIONAL_POLYBENCH_KERNELS: &[&str] = &[
    "jacobi-1d",
    "adi",
    "2mm",
    "durbin",
    "deriche",
    "jacobi-2d",
    "fdtd-2d",
    "nussinov",
    "ludcmp",
    "heat-3d",
];

/// Suite name of [`ADDITIONAL_POLYBENCH_KERNELS`] in item keys and output files.
pub const ADDITIONAL_SUITE: &str = "polybench-additional";

pub const QUICK_ADDITIONAL_KERNELS: &[&str] = &["jacobi-1d"];

/// Symbolic PolyBench kernels whose derivation is timed in quick mode.
pub const QUICK_SYMBOLIC_KERNELS: &[&str] = &["atax", "gemm"];

/// 4 fast, representative kernels for Kick-the-Tires (Quick) mode across FA / Assoc / Cost.
pub const QUICK_KERNELS: &[(&str, &str)] = &[
    ("einsum", "vector_outer_product"),
    ("einsum", "mahalanobis_distance_pattern"),
    ("polybench", "gemm"),
    ("polybench", "atax"),
];

/// 4 fast kernels with >= 600k L1D refills on Cortex-X925 so `hw-vs-sim.png` renders cleanly in Quick mode.
pub const QUICK_HW_KERNELS: &[(&str, &str)] = &[
    ("einsum", "tucker_decomposition_pattern"),
    ("polybench", "gemm"),
    ("polybench", "syrk"),
    ("polybench", "trmm"),
];

/// 6 parallel-hw kernels (exact order from `new-data/parallel-hw/scripts/config.py`).
pub const PARALLEL_HW_KERNELS_FULL: &[(&str, &str)] = &[
    ("gemm", "gemm_512.mlir"),
    ("syrk", "syrk_512.mlir"),
    ("gesummv", "gesummv_1024.mlir"),
    ("jacobi_2d", "jacobi_2d_512.mlir"),
    ("convolution", "convolution.mlir"),
    ("batch_matmul", "batch_matmul_512.mlir"),
];

/// 2 fast parallel-hw kernels for Quick mode.
pub const PARALLEL_HW_KERNELS_QUICK: &[(&str, &str)] = &[
    ("gesummv", "gesummv_1024.mlir"),
    ("jacobi_2d", "jacobi_2d_512.mlir"),
];

pub const ASSOCS_FULL: &[usize] = &[2, 4, 8, 12, 16];
pub const ASSOCS_QUICK: &[usize] = &[4, 12];

pub const SET_COUNTS_FULL: &[usize] = &[1, 2, 4, 8, 16, 32, 64, 128, 256, 512];
pub const SET_COUNTS_QUICK: &[usize] = &[1, 2, 4, 8, 16, 32, 64, 128, 256, 512];

pub const COST_GEMM_SIZES_FULL: &[usize] = &[64, 128, 256, 512, 1024];
pub const COST_GEMM_SIZES_QUICK: &[usize] = &[64, 128, 256];

pub const COST_JACOBI_SIZES_FULL: &[usize] = &[256, 512, 1024, 2048, 4096];
pub const COST_JACOBI_SIZES_QUICK: &[usize] = &[256, 512, 1024];

pub const COST_MRC_REPEATS_FULL: usize = 20;
pub const COST_MRC_REPEATS_QUICK: usize = 5;

pub const PARALLEL_THREADS_FULL: &[usize] = &[2, 4, 8];
pub const PARALLEL_THREADS_QUICK: &[usize] = &[2, 4];

/// Per-dataset isolated output workspace under `env.work_dir`.
/// Never touches the repository's reference `new-data/` directory.
pub fn dataset_work_dir(env: &EnvInfo, mode: RunMode, dataset: DatasetId) -> PathBuf {
    env.work_dir.join(mode.as_str()).join(dataset.as_str())
}

/// Cachegrind D1 capacity grid (bytes):
/// - `Full`: 53 sizes matching `new-data/scripts/00-env.sh` (4 points/octave up to 1 MiB, then 2 MiB, 4 MiB).
/// - `Quick`: 16 representative sizes covering all 4 heatmap slices (`512 B`, `8 KiB`, `48 KiB`, `128 KiB`),
///   `32 KiB`, `64 KiB` (X925 L1D), and `4 MiB` (cold-floor tail).
pub fn cachegrind_sizes(mode: RunMode) -> Vec<u64> {
    match mode {
        RunMode::Full => {
            let mut out = Vec::with_capacity(64);
            let mut s = MIN_CACHEGRIND_BYTES;
            while s < MAX_DENSE_BYTES {
                for cand in [s, s + s / 4, s + s / 2, s + 3 * s / 4] {
                    if cand.is_multiple_of(BLOCK_BYTES) {
                        out.push(cand);
                    }
                }
                s *= 2;
            }
            while s <= MAX_CACHE_BYTES {
                out.push(s);
                s *= 2;
            }
            out.sort_unstable();
            out.dedup();
            out
        }
        RunMode::Quick => vec![
            128,
            256,
            512,
            1024,
            2048,
            4096,
            8192,
            16_384,
            32_768,
            49_152, // 48 KiB (heatmap slice)
            65_536, // 64 KiB (X925 L1D)
            131_072,
            262_144,
            524_288,
            1_048_576,
            4_194_304,
        ],
    }
}

/// Dinero IV power-of-two capacity grid (bytes):
/// - `Full`: 17 sizes (64 B ..= 4 MiB) matching `new-data/scripts/00-env.sh`.
/// - `Quick`: 15 sizes (64 B ..= 1 MiB).
pub fn dinero_sizes(mode: RunMode) -> Vec<u64> {
    let max_bytes = match mode {
        RunMode::Full => MAX_CACHE_BYTES,
        RunMode::Quick => MAX_DENSE_BYTES,
    };
    let mut out = Vec::new();
    let mut s = BLOCK_BYTES;
    while s <= max_bytes {
        out.push(s);
        s *= 2;
    }
    out
}

/// Selected `(suite, kernel)` pairs for a dataset and mode.
pub fn kernels_for(dataset: DatasetId, mode: RunMode) -> Vec<(String, String)> {
    match dataset {
        DatasetId::FaAccuracy | DatasetId::Associativity | DatasetId::Cost => match mode {
            RunMode::Quick => QUICK_KERNELS
                .iter()
                .map(|(s, k)| ((*s).to_string(), (*k).to_string()))
                .collect(),
            RunMode::Full => all_accuracy_kernels(),
        },
        DatasetId::HwCounters => match mode {
            RunMode::Quick => QUICK_HW_KERNELS
                .iter()
                .map(|(s, k)| ((*s).to_string(), (*k).to_string()))
                .collect(),
            RunMode::Full => all_accuracy_kernels(),
        },
        DatasetId::ParallelHw => parallel_kernels_for(mode)
            .iter()
            .map(|(k, _)| ("parallel-hw".to_string(), k.to_string()))
            .collect(),
    }
}

/// The author-response kernels that `fa-accuracy` and `cost` cover in `mode`.
pub fn additional_kernels_for(mode: RunMode) -> &'static [&'static str] {
    match mode {
        RunMode::Quick => QUICK_ADDITIONAL_KERNELS,
        RunMode::Full => ADDITIONAL_POLYBENCH_KERNELS,
    }
}

/// The symbolic-size PolyBench kernels whose derivation `cost` times in `mode`.
pub fn symbolic_kernels_for(mode: RunMode) -> &'static [&'static str] {
    match mode {
        RunMode::Quick => QUICK_SYMBOLIC_KERNELS,
        RunMode::Full => POLYBENCH_KERNELS,
    }
}

pub fn all_accuracy_kernels() -> Vec<(String, String)> {
    let mut out = Vec::with_capacity(EINSUM_KERNELS.len() + POLYBENCH_KERNELS.len());
    for k in EINSUM_KERNELS {
        out.push(("einsum".to_string(), (*k).to_string()));
    }
    for k in POLYBENCH_KERNELS {
        out.push(("polybench".to_string(), (*k).to_string()));
    }
    out
}

pub fn parallel_kernels_for(mode: RunMode) -> &'static [(&'static str, &'static str)] {
    match mode {
        RunMode::Quick => PARALLEL_HW_KERNELS_QUICK,
        RunMode::Full => PARALLEL_HW_KERNELS_FULL,
    }
}

pub fn parallel_threads_for(mode: RunMode) -> &'static [usize] {
    match mode {
        RunMode::Quick => PARALLEL_THREADS_QUICK,
        RunMode::Full => PARALLEL_THREADS_FULL,
    }
}

pub fn assocs_for(mode: RunMode) -> &'static [usize] {
    match mode {
        RunMode::Quick => ASSOCS_QUICK,
        RunMode::Full => ASSOCS_FULL,
    }
}

pub fn set_counts_for(mode: RunMode) -> &'static [usize] {
    match mode {
        RunMode::Quick => SET_COUNTS_QUICK,
        RunMode::Full => SET_COUNTS_FULL,
    }
}

pub fn cost_gemm_sizes(mode: RunMode) -> &'static [usize] {
    match mode {
        RunMode::Quick => COST_GEMM_SIZES_QUICK,
        RunMode::Full => COST_GEMM_SIZES_FULL,
    }
}

pub fn cost_jacobi_sizes(mode: RunMode) -> &'static [usize] {
    match mode {
        RunMode::Quick => COST_JACOBI_SIZES_QUICK,
        RunMode::Full => COST_JACOBI_SIZES_FULL,
    }
}

pub fn cost_mrc_repeats(mode: RunMode) -> usize {
    match mode {
        RunMode::Quick => COST_MRC_REPEATS_QUICK,
        RunMode::Full => COST_MRC_REPEATS_FULL,
    }
}

/// How many items of a stage run at the same time.
pub fn stage_workers(dataset: DatasetId, stage_id: &str, cfg: &ParallelConfig) -> usize {
    match (dataset, stage_id) {
        // A sweep is parallel inside. A few sweeps at once keep the cores busy while the longest
        // cache size of one kernel finishes.
        (DatasetId::FaAccuracy, "cachegrind" | "dinero") => (cfg.sim_jobs / 8).clamp(1, 4),
        (_, "predict" | "model") => cfg.analyzer_jobs.max(1),
        (_, "convert" | "dinero" | "simulate") => cfg.sim_jobs.max(1),
        _ => 1,
    }
}

/// Resolve the MLIR input path for an Einsum or PolyBench accuracy kernel.
pub fn kernel_mlir_path(repo_root: &Path, suite: &str, kernel: &str) -> PathBuf {
    match suite {
        "einsum" => repo_root
            .join("new-data")
            .join("kernels")
            .join("einsum")
            .join(format!("{kernel}.mlir")),
        "polybench" | ADDITIONAL_SUITE => repo_root
            .join("analyzer")
            .join("misc")
            .join("polybench")
            .join("const")
            .join(format!("const_{kernel}.mlir")),
        _ => repo_root
            .join("new-data")
            .join("kernels")
            .join(suite)
            .join(format!("{kernel}.mlir")),
    }
}

/// Resolve the MLIR input path for a parallel-hw kernel.
pub fn parallel_kernel_mlir_path(repo_root: &Path, kernel: &str) -> Option<PathBuf> {
    let filename = PARALLEL_HW_KERNELS_FULL
        .iter()
        .find(|(k, _)| *k == kernel)
        .map(|(_, f)| *f)?;
    Some(
        repo_root
            .join("new-data")
            .join("parallel-hw")
            .join("kernels")
            .join(filename),
    )
}

/// Canonical ordered stage specifications (with granular per-item keys for SQLite checkpointing).
pub fn stages_for(dataset: DatasetId, mode: RunMode) -> Vec<StageSpec> {
    match dataset {
        DatasetId::FaAccuracy => {
            let kernels: Vec<String> = kernels_for(dataset, mode)
                .into_iter()
                .map(|(s, k)| format!("{s}/{k}"))
                .collect();
            let additional = additional_kernels_for(mode)
                .iter()
                .map(|k| format!("{ADDITIONAL_SUITE}/{k}"));
            let with_additional: Vec<String> = kernels.iter().cloned().chain(additional).collect();
            let cg_n = cachegrind_sizes(mode).len();
            let d4_n = dinero_sizes(mode).len();
            vec![
                StageSpec {
                    id: "predict".to_string(),
                    label: "Derive the miss-ratio curves".to_string(),
                    description: "Derive fully associative MRCs with `analyzer barvinok --infinite-repeat`."
                        .to_string(),
                    items: with_additional.clone(),
                },
                StageSpec {
                    id: "cachegrind".to_string(),
                    label: "Simulate with Cachegrind".to_string(),
                    description: format!(
                        "Simulate fully associative LRU across {cg_n} cache sizes per kernel via `cachegrind-runner`."
                    ),
                    items: with_additional,
                },
                StageSpec {
                    id: "dinero".to_string(),
                    label: "Simulate with Dinero IV".to_string(),
                    description: format!(
                        "Replay logical access trace across {d4_n} power-of-two cache sizes via `dineroIV`."
                    ),
                    items: kernels,
                },
                StageSpec {
                    id: "summarize_plot".to_string(),
                    label: "Make the tables and figures".to_string(),
                    description: "Compute error tables (`tables/*.csv`) and render MRC/heatmap/CDF figures."
                        .to_string(),
                    items: vec!["summarize".to_string(), "plot".to_string()],
                },
            ]
        }
        DatasetId::Associativity => {
            let kernels = kernels_for(dataset, mode);
            let assocs = assocs_for(mode);
            let mut ka_items = Vec::with_capacity(kernels.len() * assocs.len());
            for (s, k) in &kernels {
                for &a in assocs {
                    ka_items.push(format!("{s}/{k}@a{a}"));
                }
            }
            let mut cg_items = ka_items.clone();
            if mode == RunMode::Full {
                for (s, k) in &kernels {
                    for a in [4usize, 12usize] {
                        cg_items.push(format!("{s}/{k}@a{a}-modulo"));
                    }
                }
            }
            vec![
                StageSpec {
                    id: "convert".to_string(),
                    label: "Calculate the set-associative curves".to_string(),
                    description: "Convert fully associative curves via Smith incomplete-beta (`assoc-conv`)."
                        .to_string(),
                    items: ka_items.clone(),
                },
                StageSpec {
                    id: "dinero".to_string(),
                    label: "Simulate with Dinero IV".to_string(),
                    description: "Simulate uniform-hashed set-associative caches across S = 1..512 sets."
                        .to_string(),
                    items: ka_items,
                },
                StageSpec {
                    id: "cachegrind".to_string(),
                    label: "Check with Cachegrind".to_string(),
                    description: "Cross-check uniform-hashed (and modulo in Full mode) set-associative runs."
                        .to_string(),
                    items: cg_items,
                },
                StageSpec {
                    id: "summarize_plot".to_string(),
                    label: "Make the tables and figures".to_string(),
                    description: "Evaluate Smith conversion errors (`tables/by-assoc.csv`) and render figures."
                        .to_string(),
                    items: vec!["summarize".to_string(), "plot".to_string()],
                },
            ]
        }
        DatasetId::Cost => {
            let kernels: Vec<String> = kernels_for(dataset, mode)
                .into_iter()
                .map(|(s, k)| format!("{s}/{k}"))
                .collect();
            let mut scaling_items = Vec::new();
            for &n in cost_gemm_sizes(mode) {
                scaling_items.push(format!("gemm@{n}"));
            }
            for &n in cost_jacobi_sizes(mode) {
                scaling_items.push(format!("jacobi_2d@{n}"));
            }
            vec![
                StageSpec {
                    id: "predict_time".to_string(),
                    label: "Time one evaluation of a curve".to_string(),
                    description: format!(
                        "Benchmark `mrc` single-point evaluation latency ({} repeats/kernel).",
                        cost_mrc_repeats(mode)
                    ),
                    items: kernels,
                },
                StageSpec {
                    id: "size_scaling".to_string(),
                    label: "Increase the problem size".to_string(),
                    description: "Compare analyzer O(1) vs Cachegrind & Dinero IV O(N^k) runtime across N."
                        .to_string(),
                    items: scaling_items,
                },
                StageSpec {
                    id: "symbolic".to_string(),
                    label: "Derive with symbolic sizes".to_string(),
                    description: "Time parametric symbolic derivation of `sym_gemm.mlir` covering all N."
                        .to_string(),
                    items: vec!["sym_gemm".to_string()],
                },
                StageSpec {
                    id: "symbolic_polybench".to_string(),
                    label: "Time the symbolic PolyBench kernels".to_string(),
                    description: "Time the symbolic derivation and the curve instantiation of each PolyBench kernel on all threads."
                        .to_string(),
                    items: symbolic_kernels_for(mode).iter().map(ToString::to_string).collect(),
                },
                StageSpec {
                    id: "additional_derivation".to_string(),
                    label: "Time the other ten PolyBench kernels".to_string(),
                    description: "Time the derivation of the additional PolyBench kernels on all threads."
                        .to_string(),
                    items: additional_kernels_for(mode).iter().map(ToString::to_string).collect(),
                },
                StageSpec {
                    id: "summarize_plot".to_string(),
                    label: "Make the tables and figures".to_string(),
                    description: "Generate cost summary and `derive-vs-predict` / `size-scaling` figures."
                        .to_string(),
                    items: vec!["summarize_plot".to_string()],
                },
            ]
        }
        DatasetId::ParallelHw => {
            let kernels = parallel_kernels_for(mode);
            let threads = parallel_threads_for(mode);
            let mut items = Vec::with_capacity(kernels.len() * threads.len());
            for (k, _) in kernels {
                for &t in threads {
                    items.push(format!("{k}@T{t}"));
                }
            }
            vec![
                StageSpec {
                    id: "model".to_string(),
                    label: "Derive the curves for each number of threads".to_string(),
                    description: "Derive symbolic concurrent reuse-interval model (`--dilation hybrid`)."
                        .to_string(),
                    items: items.clone(),
                },
                StageSpec {
                    id: "measure".to_string(),
                    label: "Record and replay the memory accesses".to_string(),
                    description: "Run each kernel on pinned threads, record every access, and calculate the exact curve. One configuration at a time."
                        .to_string(),
                    items,
                },
                StageSpec {
                    id: "summarize_plot".to_string(),
                    label: "Make the tables and figures".to_string(),
                    description: "Compute thread-scaling MAE/MAPE tables and render MRC grid plots."
                        .to_string(),
                    items: vec!["summarize".to_string(), "plot".to_string()],
                },
            ]
        }
        DatasetId::HwCounters => {
            let kernels: Vec<String> = kernels_for(dataset, mode)
                .into_iter()
                .map(|(s, k)| format!("{s}/{k}"))
                .collect();
            vec![
                StageSpec {
                    id: "emit".to_string(),
                    label: "Write the programs".to_string(),
                    description: "Write the kernels as C++ programs for the Cortex-X925 (only on that CPU)."
                        .to_string(),
                    items: kernels.clone(),
                },
                StageSpec {
                    id: "measure_pmu".to_string(),
                    label: "Read the hardware counters".to_string(),
                    description: "Count L1D accesses and refills with `perf stat` (only on a Cortex-X925; otherwise the figure shows the authors' measurements)."
                        .to_string(),
                    items: kernels.clone(),
                },
                StageSpec {
                    id: "simulate".to_string(),
                    label: "Simulate and predict the miss ratios".to_string(),
                    description: "Simulate a 64 KiB 4-way cache with Cachegrind and predict its miss ratio."
                        .to_string(),
                    items: kernels,
                },
                StageSpec {
                    id: "summarize_plot".to_string(),
                    label: "Make the tables and figures".to_string(),
                    description: "Compare the hardware counters with the simulations and the prediction."
                        .to_string(),
                    items: vec!["summarize".to_string(), "plot".to_string()],
                },
            ]
        }
    }
}

fn existing(path: PathBuf) -> Option<PathBuf> {
    path.exists().then_some(path)
}

fn make_plot(
    dataset: DatasetId,
    id: &str,
    title: &str,
    caption: &str,
    ref_fig_dir: &Path,
    rep_fig_dir: &Path,
) -> PlotArtifact {
    PlotArtifact {
        dataset,
        id: id.to_string(),
        title: title.to_string(),
        caption: caption.to_string(),
        reference_png: existing(ref_fig_dir.join(format!("{id}.png"))),
        reproduced_png: existing(rep_fig_dir.join(format!("{id}.png"))),
        reference_pdf: existing(ref_fig_dir.join(format!("{id}.pdf"))),
        reproduced_pdf: existing(rep_fig_dir.join(format!("{id}.pdf"))),
    }
}

/// Default list of paper figure artifacts for a dataset (both reference and reproduced paths).
pub fn default_plots_for(dataset: DatasetId, mode: RunMode, env: &EnvInfo) -> Vec<PlotArtifact> {
    let new_data = env.repo_root.join("new-data");
    let work_dir = dataset_work_dir(env, mode, dataset);
    let rep_fig = work_dir.join("figures");

    match dataset {
        DatasetId::FaAccuracy => {
            let ref_fig = new_data.join("figures");
            vec![
                make_plot(
                    dataset,
                    "mrc-main",
                    "Miss-Ratio Curves (Main)",
                    "11 Einsum + 5 triangular PolyBench kernels: analytical curve vs Cachegrind & Dinero IV.",
                    &ref_fig,
                    &rep_fig,
                ),
                make_plot(
                    dataset,
                    "mrc-appendix",
                    "Miss-Ratio Curves (Appendix)",
                    "Remaining 16 PolyBench kernels: analytical curve vs Cachegrind & Dinero IV.",
                    &ref_fig,
                    &rep_fig,
                ),
                make_plot(
                    dataset,
                    "polybench-heatmap",
                    "PolyBench Accuracy Heatmap",
                    "Simulated vs predicted miss ratios at 512 B, 8 KiB, 48 KiB, 128 KiB and mean over all sizes.",
                    &ref_fig,
                    &rep_fig,
                ),
                make_plot(
                    dataset,
                    "einsum-heatmap",
                    "Einsum Accuracy Heatmap",
                    "Simulated vs predicted miss ratios for Einsum kernels tinted by |predicted - simulated|.",
                    &ref_fig,
                    &rep_fig,
                ),
                make_plot(
                    dataset,
                    "error-cdf",
                    "Pointwise Error CDF",
                    "Cumulative distribution of |predicted - simulated| error (pp) against Cachegrind.",
                    &ref_fig,
                    &rep_fig,
                ),
            ]
        }
        DatasetId::Associativity => {
            let ref_fig = new_data.join("associativity").join("figures");
            vec![
                make_plot(
                    dataset,
                    "assoc-error",
                    "Set-Associativity Error vs Capacity",
                    "Mean |Smith transformed - hashed Dinero IV| error across 2/4/8/12/16-way and S = 1..512 sets.",
                    &ref_fig,
                    &rep_fig,
                ),
                make_plot(
                    dataset,
                    "assoc-mrc",
                    "12-Way Transformed Miss-Ratio Curves",
                    "12-way Smith-transformed curves vs hashed Dinero IV with fully associative baseline.",
                    &ref_fig,
                    &rep_fig,
                ),
                make_plot(
                    dataset,
                    "assoc-scatter",
                    "Set-Associative Prediction Scatter",
                    "Transformed prediction vs hashed Dinero IV across all (kernel, A, S) configurations.",
                    &ref_fig,
                    &rep_fig,
                ),
            ]
        }
        DatasetId::Cost => {
            let ref_fig = new_data.join("cost").join("figures");
            vec![
                make_plot(
                    dataset,
                    "derive-vs-predict",
                    "Derivation vs Prediction Latency",
                    "One-time symbolic derivation time (seconds) vs per-capacity evaluation latency (sub-millisecond).",
                    &ref_fig,
                    &rep_fig,
                ),
                make_plot(
                    dataset,
                    "size-scaling",
                    "Problem-Size Scaling (O(1) vs O(N^k))",
                    "Flat O(1) analytical derivation time vs growing Cachegrind, Dinero IV, and trace generation time.",
                    &ref_fig,
                    &rep_fig,
                ),
            ]
        }
        DatasetId::ParallelHw => {
            let ref_fig = new_data.join("parallel-hw").join("figures");
            let mut plots = vec![make_plot(
                dataset,
                "parallel-hw-mrc",
                "Parallel Thread Scaling MRC Grid",
                "Hardware-thread exact LRU curves (solid) vs parallel analytical predictions (dashed) for T=2,4,8.",
                &ref_fig,
                &rep_fig,
            )];
            for (k, _) in parallel_kernels_for(mode) {
                let id = format!("parallel-hw-{k}");
                let title = format!("Parallel MRC: {}", k.replace('_', " "));
                let caption = format!(
                    "Pinned POSIX thread exact LRU vs symbolic parallel model for `{k}`."
                );
                plots.push(make_plot(dataset, &id, &title, &caption, &ref_fig, &rep_fig));
            }
            plots
        }
        DatasetId::HwCounters => {
            let ref_fig = new_data.join("hwcounters").join("figures");
            vec![make_plot(
                dataset,
                "hw-vs-sim",
                "Cortex-X925 PMU vs 4-Way Simulations",
                "GB10 Cortex-X925 L1D refill ratio vs 4-way modulo/uniform Cachegrind and 4-way Smith prediction.",
                &ref_fig,
                &rep_fig,
            )]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_env(root: PathBuf) -> EnvInfo {
        EnvInfo {
            hostname: "test-host".to_string(),
            arch: "x86_64".to_string(),
            os_name: "Linux".to_string(),
            cpu_model: "Test CPU".to_string(),
            physical_cores: 8,
            logical_cores: 16,
            effective_cpu_quota: None,
            total_ram_mb: 32768,
            avail_ram_mb: 16384,
            avail_disk_gb: 100.0,
            in_container: false,
            symbolica_licensed: false,
            has_cortex_x925_pmu: false,
            pmu_device: None,
            perf_available: false,
            term_name: "xterm-256color".to_string(),
            colorterm: None,
            term_program: None,
            tools: Vec::new(),
            repo_root: root.clone(),
            work_dir: root.join("ae-work"),
        }
    }

    #[test]
    fn full_cachegrind_and_dinero_grids_match_paper() {
        let cg = cachegrind_sizes(RunMode::Full);
        assert_eq!(cg.len(), 53);
        assert_eq!(cg.first().copied(), Some(128));
        assert_eq!(cg.last().copied(), Some(4 * 1024 * 1024));
        assert!(cg.iter().all(|s| s % BLOCK_BYTES == 0));

        let d4 = dinero_sizes(RunMode::Full);
        assert_eq!(d4.len(), 17);
        assert_eq!(d4.first().copied(), Some(64));
        assert_eq!(d4.last().copied(), Some(4 * 1024 * 1024));
        assert!(d4.iter().all(|s| s.is_power_of_two()));
    }

    #[test]
    fn quick_cachegrind_grid_covers_heatmap_and_l1d_sizes() {
        let cg = cachegrind_sizes(RunMode::Quick);
        for required in [512, 8192, 32_768, 49_152, 65_536, 131_072, 4_194_304] {
            assert!(cg.contains(&required), "missing quick size {required}");
        }
    }

    #[test]
    fn all_datasets_have_stages_and_plots_in_both_modes() {
        let env = dummy_env(PathBuf::from("/tmp/nonexistent"));
        for dataset in DatasetId::ALL {
            for mode in [RunMode::Quick, RunMode::Full] {
                let stages = stages_for(dataset, mode);
                assert!(!stages.is_empty(), "{dataset} {mode} has no stages");
                assert!(stages.iter().all(|s| !s.items.is_empty()));
                let plots = default_plots_for(dataset, mode, &env);
                assert!(!plots.is_empty(), "{dataset} {mode} has no plots");
            }
        }
        assert_eq!(kernels_for(DatasetId::FaAccuracy, RunMode::Full).len(), 32);
        assert_eq!(kernels_for(DatasetId::FaAccuracy, RunMode::Quick).len(), 4);
        assert_eq!(kernels_for(DatasetId::ParallelHw, RunMode::Full).len(), 6);
        assert_eq!(kernels_for(DatasetId::ParallelHw, RunMode::Quick).len(), 2);
    }

    #[test]
    fn kernel_paths_resolve_expected_locations() {
        let repo = Path::new("/repo");
        assert_eq!(
            kernel_mlir_path(repo, "einsum", "batch_matmul"),
            PathBuf::from("/repo/new-data/kernels/einsum/batch_matmul.mlir")
        );
        assert_eq!(
            kernel_mlir_path(repo, "polybench", "gemm"),
            PathBuf::from("/repo/analyzer/misc/polybench/const/const_gemm.mlir")
        );
        assert_eq!(
            parallel_kernel_mlir_path(repo, "jacobi_2d"),
            Some(PathBuf::from(
                "/repo/new-data/parallel-hw/kernels/jacobi_2d_512.mlir"
            ))
        );
    }
}
