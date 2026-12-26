use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::Path;

use anyhow::Result;
use serde_json::Value;

use crate::datasets::catalog::{
    BLOCK_BYTES, dataset_work_dir, kernels_for, parallel_kernels_for, parallel_threads_for,
    set_counts_for,
};
use crate::types::{
    CurvePoint, CurveSeries, DatasetId, EnvInfo, MetricComparison, MetricVerdict, RunMode,
};

/// Parsed fully associative analytical miss-ratio curve from `analyzer --json`.
#[derive(Debug, Clone)]
pub struct MrcModel {
    pub turning_points: Vec<f64>,
    pub miss_ratio: Vec<f64>,
    pub total_access: f64,
    pub footprint_lines: f64,
    pub cold_floor: f64,
}

impl MrcModel {
    pub fn load(path: &Path) -> Option<Self> {
        let text = fs::read_to_string(path).ok()?;
        let doc: Value = serde_json::from_str(&text).ok()?;
        let curve = doc.get("miss_ratio_curve")?;
        let tp: Vec<f64> = curve
            .get("turning_points")?
            .as_array()?
            .iter()
            .filter_map(Value::as_f64)
            .collect();
        let mr: Vec<f64> = curve
            .get("miss_ratio")?
            .as_array()?
            .iter()
            .filter_map(Value::as_f64)
            .collect();
        if tp.is_empty() || tp.len() != mr.len() {
            return None;
        }
        let total_access = parse_total_count(doc.get("total_count"))?;
        if total_access <= 0.0 {
            return None;
        }
        let footprint_lines = *tp.last()?;
        let cold_floor = (footprint_lines / total_access).clamp(0.0, 1.0);
        Some(Self {
            turning_points: tp,
            miss_ratio: mr,
            total_access,
            footprint_lines,
            cold_floor,
        })
    }

    /// Evaluate the right-continuous step MRC at `cache_bytes`.
    pub fn ratio(&self, cache_bytes: u64, clamp_floor: bool) -> f64 {
        let lines = cache_bytes as f64 / BLOCK_BYTES as f64;
        let v = eval_step_curve(&self.turning_points, &self.miss_ratio, lines);
        if clamp_floor {
            v.max(self.cold_floor)
        } else {
            v
        }
    }

    /// Evaluate the Smith set-associative transformation at `(assoc, sets)`.
    pub fn assoc_ratio(&self, assoc: usize, sets: usize, clamp_floor: bool) -> f64 {
        let raw = smith_assoc_miss_ratio(&self.turning_points, &self.miss_ratio, assoc, sets);
        if clamp_floor {
            raw.max(self.cold_floor)
        } else {
            raw
        }
    }

    /// Sample this model into a `CurveSeries` over `cache_kib` (x in KiB, y in %).
    pub fn to_curve_series(&self, name: &str, clamp_floor: bool, dashed: bool) -> CurveSeries {
        let mut pts = Vec::new();
        // Sample on a clean log grid from 64 B (0.0625 KiB) to 4 MiB (4096 KiB)
        let mut bytes: u64 = 64;
        while bytes <= 4 * 1024 * 1024 {
            let x_kib = bytes as f64 / 1024.0;
            let y_pct = 100.0 * self.ratio(bytes, clamp_floor).clamp(0.0, 1.0);
            pts.push(CurvePoint { x: x_kib, y: y_pct });
            let half = bytes + bytes / 2;
            if half <= 4 * 1024 * 1024 && bytes >= 128 {
                pts.push(CurvePoint {
                    x: half as f64 / 1024.0,
                    y: 100.0 * self.ratio(half, clamp_floor).clamp(0.0, 1.0),
                });
            }
            bytes *= 2;
        }
        CurveSeries {
            name: name.to_string(),
            points: pts,
            dashed,
        }
    }
}

fn parse_total_count(val: Option<&Value>) -> Option<f64> {
    let v = val?;
    if let Some(n) = v.as_f64() {
        return Some(n);
    }
    if let Some(s) = v.as_str() {
        let first = s.split_whitespace().next()?;
        return first.parse::<f64>().ok();
    }
    None
}

/// Right-continuous step function evaluation matching `50-summarize.py` and `40-summarize.py`.
pub fn eval_step_curve(turning_points: &[f64], miss_ratio: &[f64], x: f64) -> f64 {
    if turning_points.is_empty() || miss_ratio.is_empty() {
        return 1.0;
    }
    let idx = turning_points.partition_point(|&t| t <= x);
    if idx == 0 {
        miss_ratio[0]
    } else {
        miss_ratio[(idx - 1).min(miss_ratio.len() - 1)]
    }
}

/// Smith's incomplete-beta set-associativity transformation (identical to `smith.py` / `assoc-conv`).
///
/// Under a uniform set mapping, a reuse with LRU stack distance `r` hits an `a`-way cache
/// with `S` sets with probability `P[Binom(r, 1/S) <= a-1] = I_{1 - 1/S}(r - a + 1, a)`.
pub fn smith_assoc_miss_ratio(
    turning_points: &[f64],
    miss_ratio: &[f64],
    assoc: usize,
    sets: usize,
) -> f64 {
    if turning_points.is_empty() || turning_points.len() != miss_ratio.len() {
        return 1.0;
    }
    let a = assoc as f64;
    if sets <= 1 {
        return eval_step_curve(turning_points, miss_ratio, a);
    }
    let x = 1.0 - 1.0 / (sets as f64);
    let mut prev_hit = 0.0_f64;
    let mut miss_acc = 0.0_f64;

    for (&r, &mr) in turning_points.iter().zip(miss_ratio.iter()) {
        let hit_cdf = 1.0 - mr;
        let q = hit_cdf - prev_hit;
        prev_hit = hit_cdf;
        if r > a - 1.0 && q.abs() > 0.0 {
            let p_hit = regularized_incomplete_beta(r - a + 1.0, a, x);
            miss_acc += q * (1.0 - p_hit);
        }
    }
    miss_acc.clamp(0.0, 1.0)
}

/// Regularized incomplete beta function `I_x(a, b)` using Lentz's continued fraction.
pub fn regularized_incomplete_beta(a: f64, b: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    if a <= 0.0 || b <= 0.0 {
        return 0.0;
    }
    let ln_bt = ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * x.ln() + b * (1.0 - x).ln();
    let bt = ln_bt.exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        (bt * betacf(a, b, x) / a).clamp(0.0, 1.0)
    } else {
        (1.0 - bt * betacf(b, a, 1.0 - x) / b).clamp(0.0, 1.0)
    }
}

fn betacf(a: f64, b: f64, x: f64) -> f64 {
    const MAX_ITER: usize = 200;
    const EPS: f64 = 3.0e-12;
    const FPMIN: f64 = 1.0e-30;

    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;

    for m in 1..=MAX_ITER {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;

        let aa = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < EPS {
            break;
        }
    }
    h
}

/// Lanczos approximation of `ln(Gamma(z))` (g = 7, 9 coefficients, accuracy ~1e-13).
fn ln_gamma(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let z_adj = z - 1.0;
    let mut x = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        x += c / (z_adj + i as f64);
    }
    let t = z_adj + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (z_adj + 0.5) * t.ln() - t + x.ln()
}

fn parse_finite_f64(raw: &str) -> Option<f64> {
    let v = raw.trim().parse::<f64>().ok()?;
    v.is_finite().then_some(v)
}

fn mean(xs: &[f64]) -> Option<f64> {
    if xs.is_empty() {
        None
    } else {
        Some(xs.iter().sum::<f64>() / xs.len() as f64)
    }
}

fn median(xs: &[f64]) -> Option<f64> {
    if xs.is_empty() {
        return None;
    }
    let mut sorted = xs.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mid = sorted.len() / 2;
    if sorted.len().is_multiple_of(2) {
        Some(0.5 * (sorted[mid - 1] + sorted[mid]))
    } else {
        Some(sorted[mid])
    }
}

fn read_csv_maps(path: &Path) -> Vec<HashMap<String, String>> {
    let Ok(mut rdr) = csv::ReaderBuilder::new().from_path(path) else {
        return Vec::new();
    };
    let Ok(headers) = rdr.headers().cloned() else {
        return Vec::new();
    };
    let mut rows = Vec::new();
    for rec in rdr.records().flatten() {
        let mut map = HashMap::with_capacity(headers.len());
        for (h, v) in headers.iter().zip(rec.iter()) {
            map.insert(h.trim().to_string(), v.trim().to_string());
        }
        rows.push(map);
    }
    rows
}

fn classify_numeric_verdict(
    reproduced: Option<f64>,
    reference: Option<f64>,
    exact_tol: f64,
    soft_tol: f64,
    is_partial: bool,
) -> (Option<f64>, MetricVerdict) {
    let delta = match (reproduced, reference) {
        (Some(r), Some(b)) => Some(r - b),
        _ => None,
    };
    if is_partial {
        return (delta, MetricVerdict::Partial);
    }
    let verdict = match delta {
        Some(d) if d.abs() <= exact_tol => MetricVerdict::Match,
        Some(d) if d.abs() <= soft_tol => MetricVerdict::WithinTolerance,
        Some(_) => MetricVerdict::Mismatch,
        None => MetricVerdict::Partial,
    };
    (delta, verdict)
}

fn make_ref_only_metric(
    dataset: DatasetId,
    metric_name: &str,
    scope: &str,
    reference: f64,
    unit: &str,
    verdict: MetricVerdict,
    explanation: &str,
) -> MetricComparison {
    MetricComparison {
        dataset,
        mode: RunMode::Full,
        metric_name: metric_name.to_string(),
        scope: scope.to_string(),
        reproduced: None,
        reference: Some(reference),
        unit: unit.to_string(),
        delta: None,
        verdict,
        explanation: explanation.to_string(),
        is_partial: false,
    }
}

// ============================================================================
// Reference baseline loaders (CSV first, paper README constants as fallback)
// ============================================================================

/// Load paper reference baselines from `env.repo_root/new-data/...` CSVs
/// (falling back to compiled-in paper constants when a CSV is absent).
pub fn load_reference_metrics(dataset: DatasetId, env: &EnvInfo) -> Vec<MetricComparison> {
    let nd = env.repo_root.join("new-data");
    match dataset {
        DatasetId::FaAccuracy => load_fa_reference(&nd),
        DatasetId::Associativity => load_assoc_reference(&nd),
        DatasetId::Cost => load_cost_reference(&nd),
        DatasetId::ParallelHw => load_parallel_reference(&nd),
        DatasetId::HwCounters => load_hwcounters_reference(&nd),
    }
}

fn load_fa_reference(nd: &Path) -> Vec<MetricComparison> {
    let rows = read_csv_maps(&nd.join("tables").join("suite-summary.csv"));
    let find_val = |suite: &str, sim: &str, sizes: &str, col: &str, fallback: f64| -> f64 {
        rows.iter()
            .find(|r| {
                r.get("suite").map(String::as_str) == Some(suite)
                    && r.get("simulator").map(String::as_str) == Some(sim)
                    && r.get("sizes").map(String::as_str) == Some(sizes)
            })
            .and_then(|r| r.get(col))
            .and_then(|s| parse_finite_f64(s))
            .unwrap_or(fallback)
    };

    let e_cg_all = find_val("einsum", "cachegrind", "all sizes", "mean", 0.9316);
    let e_cg_1k = find_val("einsum", "cachegrind", ">= 1 KiB", "mean", 0.6999);
    let e_cg_w1 = find_val("einsum", "cachegrind", "all sizes", "within_1pp", 0.9142) * 100.0;
    let p_cg_all = find_val("polybench", "cachegrind", "all sizes", "mean", 0.7018);
    let p_cg_1k = find_val("polybench", "cachegrind", ">= 1 KiB", "mean", 0.6639);
    let p_cg_w1 = find_val("polybench", "cachegrind", "all sizes", "within_1pp", 0.9218) * 100.0;
    let e_d4_1k = find_val("einsum", "dinero", ">= 1 KiB", "mean", 1.3276);
    let p_d4_1k = find_val("polybench", "dinero", ">= 1 KiB", "mean", 0.6697);

    vec![
        make_ref_only_metric(
            DatasetId::FaAccuracy,
            "Einsum MAE vs Cachegrind",
            "all sizes (11 kernels)",
            e_cg_all,
            "pp",
            MetricVerdict::Partial,
            "Published paper baseline across 11 Einsum kernels; +/-0.05 pp wrapper noise expected.",
        ),
        make_ref_only_metric(
            DatasetId::FaAccuracy,
            "Einsum MAE vs Cachegrind",
            ">= 1 KiB (11 kernels)",
            e_cg_1k,
            "pp",
            MetricVerdict::Partial,
            "Excludes sub-KiB single-line cliff quantization; primary accuracy window.",
        ),
        make_ref_only_metric(
            DatasetId::FaAccuracy,
            "Einsum Points <= 1 pp",
            "Cachegrind all sizes",
            e_cg_w1,
            "%",
            MetricVerdict::Partial,
            "Share of (kernel, capacity) points within 1 percentage point of Cachegrind.",
        ),
        make_ref_only_metric(
            DatasetId::FaAccuracy,
            "PolyBench MAE vs Cachegrind",
            "all sizes (21 kernels)",
            p_cg_all,
            "pp",
            MetricVerdict::Partial,
            "Paper baseline across 21 constant-size PolyBench kernels (53 sizes each).",
        ),
        make_ref_only_metric(
            DatasetId::FaAccuracy,
            "PolyBench MAE vs Cachegrind",
            ">= 1 KiB (21 kernels)",
            p_cg_1k,
            "pp",
            MetricVerdict::Partial,
            "Primary >= 1 KiB accuracy window across 21 PolyBench kernels.",
        ),
        make_ref_only_metric(
            DatasetId::FaAccuracy,
            "PolyBench Points <= 1 pp",
            "Cachegrind all sizes",
            p_cg_w1,
            "%",
            MetricVerdict::Partial,
            "Share of PolyBench points within 1 percentage point of Cachegrind.",
        ),
        make_ref_only_metric(
            DatasetId::FaAccuracy,
            "Einsum MAE vs Dinero IV",
            ">= 1 KiB (pow2 grid)",
            e_d4_1k,
            "pp",
            MetricVerdict::Partial,
            "Exact logical trace replay cross-check against Dinero IV (power-of-two capacities).",
        ),
        make_ref_only_metric(
            DatasetId::FaAccuracy,
            "PolyBench MAE vs Dinero IV",
            ">= 1 KiB (pow2 grid)",
            p_d4_1k,
            "pp",
            MetricVerdict::Partial,
            "Exact logical trace replay cross-check against Dinero IV (power-of-two capacities).",
        ),
    ]
}

fn load_assoc_reference(nd: &Path) -> Vec<MetricComparison> {
    let rows = read_csv_maps(&nd.join("associativity").join("tables").join("by-assoc.csv"));
    let find_val = |suite: &str, assoc: usize, col: &str, fallback: f64| -> f64 {
        let a_str = assoc.to_string();
        rows.iter()
            .find(|r| {
                r.get("suite").map(String::as_str) == Some(suite)
                    && r.get("assoc").map(String::as_str) == Some(a_str.as_str())
            })
            .and_then(|r| r.get(col))
            .and_then(|s| parse_finite_f64(s))
            .unwrap_or(fallback)
    };

    let overall_weighted = {
        let mut num = 0.0;
        let mut den = 0.0;
        for r in &rows {
            if let (Some(n), Some(m)) = (
                r.get("n").and_then(|s| parse_finite_f64(s)),
                r.get("mean").and_then(|s| parse_finite_f64(s)),
            ) {
                num += n * m;
                den += n;
            }
        }
        if den > 0.0 { num / den } else { 0.922 }
    };

    let fa_baseline_weighted = {
        let mut num = 0.0;
        let mut den = 0.0;
        for r in &rows {
            if let (Some(n), Some(m)) = (
                r.get("n").and_then(|s| parse_finite_f64(s)),
                r.get("fa_mean").and_then(|s| parse_finite_f64(s)),
            ) {
                num += n * m;
                den += n;
            }
        }
        if den > 0.0 { num / den } else { 1.773 }
    };

    vec![
        make_ref_only_metric(
            DatasetId::Associativity,
            "Overall Smith Conversion MAE",
            "2/4/8/12/16-way x S=1..512",
            overall_weighted,
            "pp",
            MetricVerdict::Partial,
            "Mean |Smith incomplete-beta prediction - hashed Dinero IV| across all 1,600 points.",
        ),
        make_ref_only_metric(
            DatasetId::Associativity,
            "Untransformed FA Baseline MAE",
            "same A-way geometries",
            fa_baseline_weighted,
            "pp",
            MetricVerdict::Partial,
            "Error when using the FA curve directly without Smith conversion (demonstrates ~2x error reduction).",
        ),
        make_ref_only_metric(
            DatasetId::Associativity,
            "Einsum 4-Way MAE",
            "S=1..512 (hashed Dinero)",
            find_val("einsum", 4, "mean", 0.8057),
            "pp",
            MetricVerdict::Partial,
            "4-way L1D geometry across 11 Einsum kernels.",
        ),
        make_ref_only_metric(
            DatasetId::Associativity,
            "PolyBench 4-Way MAE",
            "S=1..512 (hashed Dinero)",
            find_val("polybench", 4, "mean", 1.1220),
            "pp",
            MetricVerdict::Partial,
            "4-way L1D geometry across 21 PolyBench kernels.",
        ),
        make_ref_only_metric(
            DatasetId::Associativity,
            "Einsum 12-Way MAE",
            "S=1..512 (Zen5/GoldenCove L1D)",
            find_val("einsum", 12, "mean", 0.5627),
            "pp",
            MetricVerdict::Partial,
            "Non-power-of-two 12-way L1D geometry via patched Dinero IV (D4_NUMSETS).",
        ),
        make_ref_only_metric(
            DatasetId::Associativity,
            "PolyBench 12-Way MAE",
            "S=1..512 (Zen5/GoldenCove L1D)",
            find_val("polybench", 12, "mean", 0.6100),
            "pp",
            MetricVerdict::Partial,
            "Non-power-of-two 12-way L1D geometry across 21 PolyBench kernels.",
        ),
    ]
}

fn load_cost_reference(nd: &Path) -> Vec<MetricComparison> {
    let pred_rows = read_csv_maps(&nd.join("cost").join("results").join("prediction-time.csv"));
    let pred_meds: Vec<f64> = pred_rows
        .iter()
        .filter_map(|r| r.get("median_ms").and_then(|s| parse_finite_f64(s)))
        .collect();
    let pred_median = median(&pred_meds).unwrap_or(0.61);

    let derive_rows = read_csv_maps(&nd.join("predictions").join("timing.csv"));
    let derive_vals: Vec<f64> = derive_rows
        .iter()
        .filter_map(|r| r.get("wall_seconds").and_then(|s| parse_finite_f64(s)))
        .collect();
    let derive_median = median(&derive_vals).unwrap_or(6.0);
    let speedup = if pred_median > 0.0 {
        (derive_median * 1000.0) / pred_median
    } else {
        9836.0
    };

    let scale_rows = read_csv_maps(&nd.join("cost").join("results").join("size-scaling.csv"));
    let (gemm_a_ratio, gemm_cg_ratio) = scaling_ratios(&scale_rows, "gemm", (1.004, 151.2));
    let (jac_a_ratio, _) = scaling_ratios(&scale_rows, "jacobi_2d", (0.911, 6.78));

    let sym_rows = read_csv_maps(&nd.join("cost").join("results").join("symbolic-time.csv"));
    let sym_gemm = sym_rows
        .iter()
        .find(|r| r.get("kernel").map(String::as_str) == Some("gemm"))
        .and_then(|r| r.get("symbolic_seconds").and_then(|s| parse_finite_f64(s)))
        .unwrap_or(2.078);

    vec![
        make_ref_only_metric(
            DatasetId::Cost,
            "Median Prediction Latency (mrc)",
            "32 kernels, 32 KiB query",
            pred_median,
            "ms",
            MetricVerdict::HostDependent,
            "Wall-clock latency varies with host CPU/storage (reference: Ryzen 9 9950X); stays sub-millisecond.",
        ),
        make_ref_only_metric(
            DatasetId::Cost,
            "Derivation / Prediction Ratio",
            "median derive vs median mrc",
            speedup,
            "x",
            MetricVerdict::HostDependent,
            "One-time symbolic derivation amortizes over ~10^4x faster per-capacity model queries.",
        ),
        make_ref_only_metric(
            DatasetId::Cost,
            "GEMM Analysis Scaling (max/min N)",
            "N = 64..1024",
            gemm_a_ratio,
            "x",
            MetricVerdict::Partial,
            "Host-invariant O(1) claim: analysis time stays flat (~1.0x) while problem size grows 4096x in accesses.",
        ),
        make_ref_only_metric(
            DatasetId::Cost,
            "GEMM Cachegrind Scaling (max/min N)",
            "N = 64..1024",
            gemm_cg_ratio,
            "x",
            MetricVerdict::HostDependent,
            "Simulator cost grows O(N^3) with dynamic accesses (151x on reference host at N=1024).",
        ),
        make_ref_only_metric(
            DatasetId::Cost,
            "Jacobi-2D Analysis Scaling (max/min N)",
            "N = 256..4096",
            jac_a_ratio,
            "x",
            MetricVerdict::Partial,
            "Host-invariant O(1) claim: stencil analysis time stays flat (~1.0x) across 256x access growth.",
        ),
        make_ref_only_metric(
            DatasetId::Cost,
            "Symbolic GEMM Derivation (all N)",
            "sym_gemm.mlir",
            sym_gemm,
            "s",
            MetricVerdict::HostDependent,
            "Single parametric derivation covering all matrix sizes N; absolute seconds depend on host CPU.",
        ),
    ]
}

fn scaling_ratios(
    rows: &[HashMap<String, String>],
    kernel: &str,
    fallback: (f64, f64),
) -> (f64, f64) {
    let mut sub: Vec<(usize, f64, f64)> = rows
        .iter()
        .filter(|r| r.get("kernel").map(String::as_str) == Some(kernel))
        .filter_map(|r| {
            let n = r.get("n")?.parse::<usize>().ok()?;
            let a = parse_finite_f64(r.get("analyzer_seconds")?)?;
            let cg = parse_finite_f64(r.get("cachegrind_seconds")?)?;
            Some((n, a, cg))
        })
        .collect();
    sub.sort_by_key(|(n, _, _)| *n);
    if sub.len() < 2 {
        return fallback;
    }
    let first = sub[0];
    let last = sub[sub.len() - 1];
    let a_ratio = if first.1 > 0.0 {
        last.1 / first.1
    } else {
        fallback.0
    };
    let cg_ratio = if first.2 > 0.0 {
        last.2 / first.2
    } else {
        fallback.1
    };
    (a_ratio, cg_ratio)
}

fn load_parallel_reference(nd: &Path) -> Vec<MetricComparison> {
    let by_t = read_csv_maps(&nd.join("parallel-hw").join("tables").join("by-threads.csv"));
    let find_t = |t: usize, col: &str, fallback: f64| -> f64 {
        let ts = t.to_string();
        by_t.iter()
            .find(|r| r.get("threads").map(String::as_str) == Some(ts.as_str()))
            .and_then(|r| r.get(col))
            .and_then(|s| parse_finite_f64(s))
            .unwrap_or(fallback)
    };
    let t2 = find_t(2, "model_vs_hw_pp", 1.3108);
    let t4 = find_t(4, "model_vs_hw_pp", 1.2574);
    let t8 = find_t(8, "model_vs_hw_pp", 1.5259);
    let overall = (t2 + t4 + t8) / 3.0;
    let mape_avg = (find_t(2, "model_vs_hw_mape", 11.2146)
        + find_t(4, "model_vs_hw_mape", 11.5371)
        + find_t(8, "model_vs_hw_mape", 13.2227))
        / 3.0;
    let class_gap = find_t(2, "class_pp", 0.0);

    vec![
        make_ref_only_metric(
            DatasetId::ParallelHw,
            "Overall Parallel MAE vs HW LRU",
            "6 kernels x T={2,4,8}",
            overall,
            "pp",
            MetricVerdict::Partial,
            "Mean error against exact LRU on real pinned POSIX thread traces (minor interleaving drift across CPUs).",
        ),
        make_ref_only_metric(
            DatasetId::ParallelHw,
            "Overall Parallel MAPE (>= 1% MR)",
            "6 kernels x T={2,4,8}",
            mape_avg,
            "%",
            MetricVerdict::Partial,
            "Mean relative error where exact hardware-trace miss ratio is at least 1%.",
        ),
        make_ref_only_metric(
            DatasetId::ParallelHw,
            "T=2 MAE vs HW Trace LRU",
            "6 kernels",
            t2,
            "pp",
            MetricVerdict::Partial,
            "2-thread pinned hardware trace replay baseline.",
        ),
        make_ref_only_metric(
            DatasetId::ParallelHw,
            "T=4 MAE vs HW Trace LRU",
            "6 kernels",
            t4,
            "pp",
            MetricVerdict::Partial,
            "4-thread pinned hardware trace replay baseline.",
        ),
        make_ref_only_metric(
            DatasetId::ParallelHw,
            "T=8 MAE vs HW Trace LRU",
            "6 kernels",
            t8,
            "pp",
            MetricVerdict::Partial,
            "8-thread pinned hardware trace replay baseline.",
        ),
        make_ref_only_metric(
            DatasetId::ParallelHw,
            "Private/Shared/Cold Class Gap",
            "deterministic symbolic split",
            class_gap,
            "pp",
            MetricVerdict::Partial,
            "Symbolic private/shared/cold classification matches hardware traces to 0.00 pp.",
        ),
    ]
}

fn load_hwcounters_reference(nd: &Path) -> Vec<MetricComparison> {
    let rows = read_csv_maps(&nd.join("hwcounters").join("results").join("comparison.csv"));
    let mad = |col: &str, min_refills: f64, fallback: f64| -> f64 {
        let vals: Vec<f64> = rows
            .iter()
            .filter(|r| {
                r.get("hw_refills")
                    .and_then(|s| parse_finite_f64(s))
                    .is_some_and(|rf| rf >= min_refills)
            })
            .filter_map(|r| r.get(col).and_then(|s| parse_finite_f64(s)).map(f64::abs))
            .collect();
        mean(&vals).unwrap_or(fallback)
    };

    vec![
        make_ref_only_metric(
            DatasetId::HwCounters,
            "Mean |HW - Modulo 4-Way Sim|",
            "refills >= 600k (18 kernels)",
            mad("hw_minus_modulo4_sim_pp", 600_000.0, 0.53),
            "pp",
            MetricVerdict::HardwareSpecific,
            "NVIDIA GB10 Cortex-X925 64 KiB 4-way L1D uses modulo set indexing; matches modulo sim to 0.53 pp.",
        ),
        make_ref_only_metric(
            DatasetId::HwCounters,
            "Mean |HW - 4-Way Prediction|",
            "refills >= 600k (18 kernels)",
            mad("hw_minus_pred_4way_pp", 600_000.0, 5.51),
            "pp",
            MetricVerdict::HardwareSpecific,
            "Uniform-set 4-way prediction differs from hardware primarily due to modulo set-conflict misses.",
        ),
        make_ref_only_metric(
            DatasetId::HwCounters,
            "Mean |HW - Hashed 4-Way Sim|",
            "refills >= 600k (18 kernels)",
            mad("hw_minus_hashed4_sim_pp", 600_000.0, 5.68),
            "pp",
            MetricVerdict::HardwareSpecific,
            "Hashed 4-way simulator agrees with 4-way prediction (~0.17 pp apart), confirming the gap is modulo indexing.",
        ),
        make_ref_only_metric(
            DatasetId::HwCounters,
            "Mean |HW - Modulo 4-Way Sim|",
            "all 32 kernels",
            mad("hw_minus_modulo4_sim_pp", 0.0, 0.62),
            "pp",
            MetricVerdict::HardwareSpecific,
            "Across all 32 kernels including small-refill kernels with higher PMU startup noise.",
        ),
        make_ref_only_metric(
            DatasetId::HwCounters,
            "Mean |HW - 4-Way Prediction|",
            "all 32 kernels",
            mad("hw_minus_pred_4way_pp", 0.0, 3.45),
            "pp",
            MetricVerdict::HardwareSpecific,
            "Overall 32-kernel comparison against bundled Cortex-X925 L1D PMU counters.",
        ),
    ]
}

// ============================================================================
// Live & final reproduced metric + vector curve computation
// ============================================================================

/// Compute metrics and live vector curves from whatever outputs exist so far in
/// `work_dir` (`is_partial == true` during execution, `false` at completion).
pub fn compute_metrics(
    dataset: DatasetId,
    mode: RunMode,
    env: &EnvInfo,
    is_partial: bool,
) -> Result<(Vec<MetricComparison>, Vec<CurveSeries>)> {
    let work_dir = dataset_work_dir(env, mode, dataset);
    let nd = env.repo_root.join("new-data");
    match dataset {
        DatasetId::FaAccuracy => Ok(compute_fa_metrics(mode, &work_dir, &nd, is_partial)),
        DatasetId::Associativity => Ok(compute_assoc_metrics(mode, &work_dir, &nd, is_partial)),
        DatasetId::Cost => Ok(compute_cost_metrics(mode, &work_dir, &nd, is_partial)),
        DatasetId::ParallelHw => Ok(compute_parallel_metrics(mode, &work_dir, &nd, is_partial)),
        DatasetId::HwCounters => Ok(compute_hwcounters_metrics(mode, env, &work_dir, &nd, is_partial)),
    }
}

fn read_sim_csv(path: &Path) -> HashMap<String, BTreeMap<u64, f64>> {
    let mut out: HashMap<String, BTreeMap<u64, f64>> = HashMap::new();
    for r in read_csv_maps(path) {
        let Some(kernel) = r.get("kernel") else {
            continue;
        };
        let Some(bytes) = r.get("cache_bytes").and_then(|s| s.parse::<u64>().ok()) else {
            continue;
        };
        let Some(misses) = r.get("misses").and_then(|s| parse_finite_f64(s)) else {
            continue;
        };
        let Some(total) = r.get("total_access").and_then(|s| parse_finite_f64(s)) else {
            continue;
        };
        if total > 0.0 {
            out.entry(kernel.clone())
                .or_default()
                .insert(bytes, misses / total);
        }
    }
    out
}

fn compute_fa_metrics(
    mode: RunMode,
    work_dir: &Path,
    nd: &Path,
    is_partial: bool,
) -> (Vec<MetricComparison>, Vec<CurveSeries>) {
    let selected = kernels_for(DatasetId::FaAccuracy, mode);
    let mut models: HashMap<(String, String), MrcModel> = HashMap::new();
    for (suite, kernel) in &selected {
        let p = work_dir
            .join("predictions")
            .join(suite)
            .join(format!("{kernel}.json"));
        if let Some(m) = MrcModel::load(&p) {
            models.insert((suite.clone(), kernel.clone()), m);
        }
    }

    let cg_einsum = read_sim_csv(&work_dir.join("cachegrind").join("einsum.csv"));
    let cg_poly = read_sim_csv(&work_dir.join("cachegrind").join("polybench.csv"));
    let d4_einsum = read_sim_csv(&work_dir.join("dinero").join("einsum.csv"));
    let d4_poly = read_sim_csv(&work_dir.join("dinero").join("polybench.csv"));

    if models.is_empty()
        && cg_einsum.is_empty()
        && cg_poly.is_empty()
        && d4_einsum.is_empty()
        && d4_poly.is_empty()
    {
        return (Vec::new(), Vec::new());
    }

    // Only load local reference curves if a compact CSV (< 5 MiB) exists; otherwise use
    // compiled-in paper summary baselines and direct Model-vs-Cachegrind equivalence tests
    // so startup and live partial refreshes never stall on multi-million-row CSVs.
    let ref_curves = load_fa_reference_curves(nd);
    let ref_summary = read_csv_maps(&nd.join("tables").join("suite-summary.csv"));
    let ref_summary_val = |suite: &str, sim: &str, sizes: &str, col: &str, fallback: f64| -> f64 {
        ref_summary
            .iter()
            .find(|r| {
                r.get("suite").map(String::as_str) == Some(suite)
                    && r.get("simulator").map(String::as_str) == Some(sim)
                    && r.get("sizes").map(String::as_str) == Some(sizes)
            })
            .and_then(|r| r.get(col))
            .and_then(|s| parse_finite_f64(s))
            .unwrap_or(fallback)
    };

    let mut metrics = Vec::new();
    let mut curves = Vec::new();
    let mut paired_cg_repro = Vec::new();
    let mut paired_cg_ref = Vec::new();
    let mut model_vs_cg_pred = Vec::new();
    let mut model_vs_cg_sim = Vec::new();

    for (suite, cg_map, d4_map) in [
        ("einsum", &cg_einsum, &d4_einsum),
        ("polybench", &cg_poly, &d4_poly),
    ] {
        let suite_kernels: Vec<&String> = selected
            .iter()
            .filter(|(s, _)| s == suite)
            .map(|(_, k)| k)
            .collect();

        let mut cg_all = Vec::new();
        let mut cg_1k = Vec::new();
        let mut ref_cg_all = Vec::new();
        let mut ref_cg_1k = Vec::new();
        let mut cg_done_kernels = 0usize;

        let mut d4_1k = Vec::new();
        let mut ref_d4_1k = Vec::new();
        let mut d4_done_kernels = 0usize;

        for kernel in &suite_kernels {
            let key = (suite.to_string(), (*kernel).clone());
            let Some(model) = models.get(&key) else {
                continue;
            };
            if let Some(pts) = cg_map.get(*kernel)
                && !pts.is_empty()
            {
                cg_done_kernels += 1;
                for (&sz, &sr) in pts {
                    let pr = model.ratio(sz, true);
                    let err = 100.0 * (pr - sr).abs();
                    cg_all.push(err);
                    if sz >= 1024 {
                        cg_1k.push(err);
                        model_vs_cg_pred.push(100.0 * pr);
                        model_vs_cg_sim.push(100.0 * sr);
                    }
                    if let Some(ref_err) = ref_curves.point_error(suite, kernel, "cachegrind", sz) {
                        ref_cg_all.push(ref_err);
                        paired_cg_repro.push(err);
                        paired_cg_ref.push(ref_err);
                        if sz >= 1024 {
                            ref_cg_1k.push(ref_err);
                        }
                    }
                }
            }
            if let Some(pts) = d4_map.get(*kernel)
                && !pts.is_empty()
            {
                d4_done_kernels += 1;
                for (&sz, &sr) in pts {
                    if sz >= 1024 {
                        let pr = model.ratio(sz, true);
                        d4_1k.push(100.0 * (pr - sr).abs());
                        if let Some(ref_err) = ref_curves.point_error(suite, kernel, "dinero", sz) {
                            ref_d4_1k.push(ref_err);
                        }
                    }
                }
            }
        }

        let suite_label = if suite == "einsum" {
            "Einsum"
        } else {
            "PolyBench"
        };
        let (fallback_all, fallback_1k, fallback_w1, fallback_d4) = match (mode, suite) {
            (RunMode::Quick, "einsum") => (1.8453, 0.0085, 96.88, 0.0022),
            (RunMode::Quick, _) => (0.0001, 0.0001, 100.00, 0.0000),
            (RunMode::Full, "einsum") => (0.9316, 0.6999, 91.42, 1.3276),
            (RunMode::Full, _) => (0.7018, 0.6639, 92.18, 0.6697),
        };

        let ref_all = if mode == RunMode::Full && !is_partial && cg_done_kernels == suite_kernels.len()
        {
            ref_summary_val(suite, "cachegrind", "all sizes", "mean", fallback_all)
        } else if mode == RunMode::Quick {
            mean(&ref_cg_all).unwrap_or(fallback_all)
        } else {
            mean(&ref_cg_all)
                .unwrap_or_else(|| ref_summary_val(suite, "cachegrind", "all sizes", "mean", fallback_all))
        };
        let ref_1k = if mode == RunMode::Full && !is_partial && cg_done_kernels == suite_kernels.len()
        {
            ref_summary_val(suite, "cachegrind", ">= 1 KiB", "mean", fallback_1k)
        } else if mode == RunMode::Quick {
            mean(&ref_cg_1k).unwrap_or(fallback_1k)
        } else {
            mean(&ref_cg_1k)
                .unwrap_or_else(|| ref_summary_val(suite, "cachegrind", ">= 1 KiB", "mean", fallback_1k))
        };
        let ref_w1 = if mode == RunMode::Full && !is_partial && cg_done_kernels == suite_kernels.len()
        {
            ref_summary_val(suite, "cachegrind", "all sizes", "within_1pp", fallback_w1 / 100.0)
                * 100.0
        } else if !ref_cg_all.is_empty() {
            100.0 * ref_cg_all.iter().filter(|&&e| e <= 1.0).count() as f64 / ref_cg_all.len() as f64
        } else {
            fallback_w1
        };
        let ref_d4 = if mode == RunMode::Full && !is_partial && d4_done_kernels == suite_kernels.len()
        {
            ref_summary_val(suite, "dinero", ">= 1 KiB", "mean", fallback_d4)
        } else if mode == RunMode::Quick {
            mean(&ref_d4_1k).unwrap_or(fallback_d4)
        } else {
            mean(&ref_d4_1k)
                .unwrap_or_else(|| ref_summary_val(suite, "dinero", ">= 1 KiB", "mean", fallback_d4))
        };

        let rep_all = mean(&cg_all);
        let rep_1k = mean(&cg_1k);
        let rep_w1 = if cg_all.is_empty() {
            None
        } else {
            Some(100.0 * cg_all.iter().filter(|&&e| e <= 1.0).count() as f64 / cg_all.len() as f64)
        };
        let rep_d4 = mean(&d4_1k);

        let scope_cg = format!("{cg_done_kernels}/{} kernels (all sizes)", suite_kernels.len());
        let scope_1k = format!("{cg_done_kernels}/{} kernels (>= 1 KiB)", suite_kernels.len());
        let scope_d4 = format!("{d4_done_kernels}/{} kernels (>= 1 KiB)", suite_kernels.len());

        let (d_all, v_all) = classify_numeric_verdict(rep_all, Some(ref_all), 0.05, 0.25, is_partial);
        metrics.push(MetricComparison {
            dataset: DatasetId::FaAccuracy,
            mode,
            metric_name: format!("{suite_label} MAE vs Cachegrind"),
            scope: scope_cg.clone(),
            reproduced: rep_all,
            reference: Some(ref_all),
            unit: "pp".to_string(),
            delta: d_all,
            verdict: v_all,
            explanation: "Matched-kernel MAE vs Cachegrind; +/-0.05 pp floating-point summation and wrapper-stack jitter expected."
                .to_string(),
            is_partial,
        });

        let (d_1k, v_1k) = classify_numeric_verdict(rep_1k, Some(ref_1k), 0.05, 0.25, is_partial);
        metrics.push(MetricComparison {
            dataset: DatasetId::FaAccuracy,
            mode,
            metric_name: format!("{suite_label} MAE vs Cachegrind"),
            scope: scope_1k,
            reproduced: rep_1k,
            reference: Some(ref_1k),
            unit: "pp".to_string(),
            delta: d_1k,
            verdict: v_1k,
            explanation: "Primary >= 1 KiB accuracy window excluding sub-KiB single-line cliff quantization."
                .to_string(),
            is_partial,
        });

        let (d_w1, v_w1) = classify_numeric_verdict(rep_w1, Some(ref_w1), 0.5, 2.0, is_partial);
        metrics.push(MetricComparison {
            dataset: DatasetId::FaAccuracy,
            mode,
            metric_name: format!("{suite_label} Points <= 1 pp"),
            scope: scope_cg,
            reproduced: rep_w1,
            reference: Some(ref_w1),
            unit: "%".to_string(),
            delta: d_w1,
            verdict: v_w1,
            explanation: "Percentage of simulated capacities within 1 pp of the analytical curve."
                .to_string(),
            is_partial,
        });

        let (d_d4, v_d4) = classify_numeric_verdict(rep_d4, Some(ref_d4), 0.05, 0.25, is_partial);
        metrics.push(MetricComparison {
            dataset: DatasetId::FaAccuracy,
            mode,
            metric_name: format!("{suite_label} MAE vs Dinero IV"),
            scope: scope_d4,
            reproduced: rep_d4,
            reference: Some(ref_d4),
            unit: "pp".to_string(),
            delta: d_d4,
            verdict: v_d4,
            explanation: "Exact logical trace replay cross-check via Dinero IV (zero wrapper-stack noise)."
                .to_string(),
            is_partial,
        });
    }

    if let Some(eq) = crate::stats::paired_equivalence(&paired_cg_repro, &paired_cg_ref, 0.25) {
        metrics.extend(crate::stats::equivalence_to_metrics(
            DatasetId::FaAccuracy,
            mode,
            "All matched Cachegrind points",
            "pp",
            &eq,
            is_partial,
        ));
    } else if let Some(eq) =
        crate::stats::paired_equivalence(&model_vs_cg_pred, &model_vs_cg_sim, 1.0)
    {
        metrics.extend(crate::stats::equivalence_to_metrics(
            DatasetId::FaAccuracy,
            mode,
            "Model vs Cachegrind MRC (>= 1 KiB)",
            "pp",
            &eq,
            is_partial,
        ));
    }

    // Build live MRC curves for the best available kernel (prefer one with both model & sim data)
    let preferred_order = [
        ("polybench", "gemm"),
        ("einsum", "mahalanobis_distance_pattern"),
        ("einsum", "vector_outer_product"),
        ("polybench", "atax"),
    ];
    let has_sim = |s: &str, k: &str| -> bool {
        let cg = if s == "einsum" { &cg_einsum } else { &cg_poly };
        let d4 = if s == "einsum" { &d4_einsum } else { &d4_poly };
        cg.get(k).is_some_and(|m| !m.is_empty()) || d4.get(k).is_some_and(|m| !m.is_empty())
    };
    let featured = preferred_order
        .iter()
        .find_map(|&(s, k)| {
            let key = (s.to_string(), k.to_string());
            (models.contains_key(&key) && has_sim(s, k)).then_some(key)
        })
        .or_else(|| {
            models
                .keys()
                .find(|(s, k)| has_sim(s, k))
                .cloned()
        })
        .or_else(|| {
            preferred_order.iter().find_map(|&(s, k)| {
                let key = (s.to_string(), k.to_string());
                models.contains_key(&key).then_some(key)
            })
        })
        .or_else(|| models.keys().next().cloned());

    if let Some((suite, kernel)) = featured
        && let Some(model) = models.get(&(suite.clone(), kernel.clone()))
    {
        curves.push(model.to_curve_series(&format!("{kernel} (model)"), true, false));
        let cg_map = if suite == "einsum" {
            &cg_einsum
        } else {
            &cg_poly
        };
        if let Some(pts) = cg_map.get(&kernel) {
            curves.push(CurveSeries {
                name: format!("{kernel} (Cachegrind)"),
                points: pts
                    .iter()
                    .map(|(&sz, &r)| CurvePoint {
                        x: sz as f64 / 1024.0,
                        y: 100.0 * r,
                    })
                    .collect(),
                dashed: true,
            });
        }
        let d4_map = if suite == "einsum" {
            &d4_einsum
        } else {
            &d4_poly
        };
        if let Some(pts) = d4_map.get(&kernel) {
            curves.push(CurveSeries {
                name: format!("{kernel} (Dinero IV)"),
                points: pts
                    .iter()
                    .map(|(&sz, &r)| CurvePoint {
                        x: sz as f64 / 1024.0,
                        y: 100.0 * r,
                    })
                    .collect(),
                dashed: true,
            });
        }
    }

    (metrics, curves)
}

struct FaRefCurves {
    models: HashMap<(String, String), Vec<(f64, f64)>>,
    sims: HashMap<(String, String, String, u64), f64>,
}

impl FaRefCurves {
    fn point_error(&self, suite: &str, kernel: &str, sim: &str, cache_bytes: u64) -> Option<f64> {
        let sr = *self.sims.get(&(
            suite.to_string(),
            kernel.to_string(),
            sim.to_string(),
            cache_bytes,
        ))?;
        let model_pts = self.models.get(&(suite.to_string(), kernel.to_string()))?;
        if model_pts.is_empty() {
            return None;
        }
        let x = cache_bytes as f64;
        let mut pr = model_pts[0].1;
        for &(cx, cy) in model_pts {
            if cx <= x {
                pr = cy;
            } else {
                break;
            }
        }
        Some(100.0 * (pr - sr).abs())
    }
}

fn load_fa_reference_curves(nd: &Path) -> FaRefCurves {
    let mut models: HashMap<(String, String), Vec<(f64, f64)>> = HashMap::new();
    let mut sims: HashMap<(String, String, String, u64), f64> = HashMap::new();
    let path = nd.join("tables").join("curves.csv");
    if fs::metadata(&path).map(|m| m.len()).unwrap_or(u64::MAX) > 5 * 1024 * 1024 {
        return FaRefCurves { models, sims };
    }
    for r in read_csv_maps(&path) {
        let (Some(suite), Some(kernel), Some(source), Some(bytes_s), Some(ratio_s)) = (
            r.get("suite"),
            r.get("kernel"),
            r.get("source"),
            r.get("cache_bytes"),
            r.get("miss_ratio"),
        ) else {
            continue;
        };
        let Some(ratio) = parse_finite_f64(ratio_s) else {
            continue;
        };
        if source == "model" {
            if let Some(bx) = parse_finite_f64(bytes_s) {
                models
                    .entry((suite.clone(), kernel.clone()))
                    .or_default()
                    .push((bx, ratio));
            }
        } else if let Ok(bytes) = bytes_s.parse::<u64>() {
            sims.insert((suite.clone(), kernel.clone(), source.clone(), bytes), ratio);
        }
    }
    for pts in models.values_mut() {
        pts.sort_by(|a, b| a.0.total_cmp(&b.0));
    }
    FaRefCurves { models, sims }
}

fn read_assoc_sim_csv(path: &Path) -> HashMap<(String, usize), f64> {
    let mut out = HashMap::new();
    for r in read_csv_maps(path) {
        let (Some(kernel), Some(sets), Some(misses), Some(total)) = (
            r.get("kernel"),
            r.get("sets").and_then(|s| s.parse::<usize>().ok()),
            r.get("misses").and_then(|s| parse_finite_f64(s)),
            r.get("total_access").and_then(|s| parse_finite_f64(s)),
        ) else {
            continue;
        };
        if total > 0.0 {
            out.insert((kernel.clone(), sets), misses / total);
        }
    }
    out
}

fn compute_assoc_metrics(
    mode: RunMode,
    work_dir: &Path,
    nd: &Path,
    is_partial: bool,
) -> (Vec<MetricComparison>, Vec<CurveSeries>) {
    let selected = kernels_for(DatasetId::Associativity, mode);
    let assocs = crate::datasets::catalog::assocs_for(mode);
    let sets_grid = set_counts_for(mode);

    // Load FA curves: prefer reproduced FA predictions if present in sibling work_dir, else repo baseline
    let fa_work_preds = work_dir
        .parent()
        .map(|p| p.join(DatasetId::FaAccuracy.as_str()).join("predictions"));
    let mut fa_models: HashMap<(String, String), MrcModel> = HashMap::new();
    for (suite, kernel) in &selected {
        let candidate = fa_work_preds
            .as_ref()
            .map(|p| p.join(suite).join(format!("{kernel}.json")))
            .filter(|p| p.exists())
            .unwrap_or_else(|| nd.join("predictions").join(suite).join(format!("{kernel}.json")));
        if let Some(m) = MrcModel::load(&candidate) {
            fa_models.insert((suite.clone(), kernel.clone()), m);
        }
    }

    // Load reference points.csv for exact matched-subset baselines
    let mut ref_points: HashMap<(String, String, usize, usize), (f64, f64)> = HashMap::new();
    for r in read_csv_maps(&nd.join("associativity").join("tables").join("points.csv")) {
        let (Some(suite), Some(kernel), Some(a), Some(s), Some(err), Some(fa_err)) = (
            r.get("suite"),
            r.get("kernel"),
            r.get("assoc").and_then(|v| v.parse::<usize>().ok()),
            r.get("sets").and_then(|v| v.parse::<usize>().ok()),
            r.get("error_pp").and_then(|v| parse_finite_f64(v)),
            r.get("fa_error_pp").and_then(|v| parse_finite_f64(v)),
        ) else {
            continue;
        };
        ref_points.insert((suite.clone(), kernel.clone(), a, s), (err, fa_err));
    }

    let mut all_err = Vec::new();
    let mut all_ref_err = Vec::new();
    let mut paired_assoc_repro = Vec::new();
    let mut paired_assoc_ref = Vec::new();
    let mut assoc_model_pct = Vec::new();
    let mut assoc_sim_pct = Vec::new();
    let mut all_fa_err = Vec::new();
    let mut all_ref_fa_err = Vec::new();
    let mut cg_vs_d4 = Vec::new();
    let mut per_sa_err: BTreeMap<(String, usize), (Vec<f64>, Vec<f64>)> = BTreeMap::new();
    let mut curves = Vec::new();
    let mut featured_curve_added = false;

    for &a in assocs {
        for suite in ["einsum", "polybench"] {
            let d4 = read_assoc_sim_csv(&work_dir.join("dinero").join(format!("{suite}-a{a}.csv")));
            let cg =
                read_assoc_sim_csv(&work_dir.join("cachegrind").join(format!("{suite}-a{a}.csv")));

            for (s, kernel) in &selected {
                if s != suite {
                    continue;
                }
                let Some(fa) = fa_models.get(&(suite.to_string(), kernel.clone())) else {
                    continue;
                };
                let mut pred_pts = Vec::new();
                let mut sim_pts = Vec::new();

                for &sets in sets_grid {
                    let cap_bytes = (a * sets) as u64 * BLOCK_BYTES;
                    let pred = fa.assoc_ratio(a, sets, true);
                    let fa_pred = fa.ratio(cap_bytes, true);
                    let sim_opt = d4
                        .get(&(kernel.clone(), sets))
                        .copied()
                        .or_else(|| cg.get(&(kernel.clone(), sets)).copied());
                    if let (Some(&d4_r), Some(&cg_r)) = (
                        d4.get(&(kernel.clone(), sets)),
                        cg.get(&(kernel.clone(), sets)),
                    ) {
                        cg_vs_d4.push(100.0 * (d4_r - cg_r).abs());
                    }
                    if let Some(sim) = sim_opt {
                        let err = 100.0 * (pred - sim).abs();
                        let fa_err = 100.0 * (fa_pred - sim).abs();
                        all_err.push(err);
                        all_fa_err.push(fa_err);
                        assoc_model_pct.push(100.0 * pred);
                        assoc_sim_pct.push(100.0 * sim);
                        let entry = per_sa_err.entry((suite.to_string(), a)).or_default();
                        entry.0.push(err);
                        if let Some(&(r_err, r_fa_err)) =
                            ref_points.get(&(suite.to_string(), kernel.clone(), a, sets))
                        {
                            all_ref_err.push(r_err);
                            all_ref_fa_err.push(r_fa_err);
                            paired_assoc_repro.push(err);
                            paired_assoc_ref.push(r_err);
                            entry.1.push(r_err);
                        }
                        pred_pts.push(CurvePoint {
                            x: cap_bytes as f64 / 1024.0,
                            y: 100.0 * pred,
                        });
                        sim_pts.push(CurvePoint {
                            x: cap_bytes as f64 / 1024.0,
                            y: 100.0 * sim,
                        });
                    }
                }

                if !featured_curve_added
                    && !sim_pts.is_empty()
                    && ((kernel == "gemm" && a == 12) || (a == *assocs.last().unwrap_or(&4)))
                {
                    curves.push(CurveSeries {
                        name: format!("{kernel} {a}-way Smith"),
                        points: pred_pts,
                        dashed: false,
                    });
                    curves.push(CurveSeries {
                        name: format!("{kernel} {a}-way Hashed Sim"),
                        points: sim_pts,
                        dashed: true,
                    });
                    featured_curve_added = true;
                }
            }
        }
    }

    let mut metrics = Vec::new();
    let rep_overall = mean(&all_err);
    let overall_fallback = if mode == RunMode::Quick { 0.0532 } else { 0.922 };
    let ref_overall = mean(&all_ref_err).or(Some(overall_fallback));
    let (d_ov, v_ov) = classify_numeric_verdict(rep_overall, ref_overall, 0.05, 0.25, is_partial);
    metrics.push(MetricComparison {
        dataset: DatasetId::Associativity,
        mode,
        metric_name: "Overall Smith Conversion MAE".to_string(),
        scope: format!("{} evaluated (kernel, A, S) points", all_err.len()),
        reproduced: rep_overall,
        reference: ref_overall,
        unit: "pp".to_string(),
        delta: d_ov,
        verdict: v_ov,
        explanation: "Smith incomplete-beta prediction vs hashed Dinero IV (matched subset reference)."
            .to_string(),
        is_partial,
    });

    let rep_fa = mean(&all_fa_err);
    let fa_fallback = if mode == RunMode::Quick { 0.1257 } else { 1.773 };
    let ref_fa = mean(&all_ref_fa_err).or(Some(fa_fallback));
    let (d_fa, v_fa) = classify_numeric_verdict(rep_fa, ref_fa, 0.05, 0.25, is_partial);
    metrics.push(MetricComparison {
        dataset: DatasetId::Associativity,
        mode,
        metric_name: "Untransformed FA Baseline MAE".to_string(),
        scope: format!("{} points (baseline)", all_fa_err.len()),
        reproduced: rep_fa,
        reference: ref_fa,
        unit: "pp".to_string(),
        delta: d_fa,
        verdict: v_fa,
        explanation: "Direct FA-curve error at the same set-associative capacities; Smith conversion cuts error substantially."
            .to_string(),
        is_partial,
    });

    for ((suite, a), (errs, refs)) in per_sa_err {
        let rep = mean(&errs);
        let fallback_ref = match (mode, suite.as_str(), a) {
            (RunMode::Quick, "einsum", 4) => Some(0.1626),
            (RunMode::Quick, "einsum", 12) => Some(0.0232),
            (RunMode::Quick, "polybench", 4) => Some(0.0121),
            (RunMode::Quick, "polybench", 12) => Some(0.0150),
            (_, "einsum", 2) => Some(1.06),
            (_, "einsum", 4) => Some(0.8057),
            (_, "einsum", 8) => Some(0.61),
            (_, "einsum", 12) => Some(0.5627),
            (_, "einsum", 16) => Some(0.55),
            (_, "polybench", 2) => Some(1.48),
            (_, "polybench", 4) => Some(1.1220),
            (_, "polybench", 8) => Some(0.75),
            (_, "polybench", 12) => Some(0.6100),
            (_, "polybench", 16) => Some(0.58),
            _ => None,
        };
        let ref_v = mean(&refs).or(fallback_ref);
        let (d, v) = classify_numeric_verdict(rep, ref_v, 0.05, 0.25, is_partial);
        let label = if suite == "einsum" {
            "Einsum"
        } else {
            "PolyBench"
        };
        metrics.push(MetricComparison {
            dataset: DatasetId::Associativity,
            mode,
            metric_name: format!("{label} {a}-Way MAE"),
            scope: format!("{} points", errs.len()),
            reproduced: rep,
            reference: ref_v,
            unit: "pp".to_string(),
            delta: d,
            verdict: v,
            explanation: format!(
                "{a}-way uniform-hashed set-associativity accuracy (S = 1..512 sets)."
            ),
            is_partial,
        });
    }

    if !cg_vs_d4.is_empty() {
        let rep_ag = mean(&cg_vs_d4);
        let (d_ag, v_ag) = classify_numeric_verdict(rep_ag, Some(0.016), 0.05, 0.15, is_partial);
        metrics.push(MetricComparison {
            dataset: DatasetId::Associativity,
            mode,
            metric_name: "Hashed Cachegrind vs Dinero Diff".to_string(),
            scope: format!("{} common points", cg_vs_d4.len()),
            reproduced: rep_ag,
            reference: Some(0.016),
            unit: "pp".to_string(),
            delta: d_ag,
            verdict: v_ag,
            explanation: "Cross-check between exact Dinero replay and hashed Cachegrind (minor compiler register-spill refs)."
                .to_string(),
            is_partial,
        });
    }

    if let Some(eq) = crate::stats::paired_equivalence(&paired_assoc_repro, &paired_assoc_ref, 0.25)
    {
        metrics.extend(crate::stats::equivalence_to_metrics(
            DatasetId::Associativity,
            mode,
            "Matched (kernel, A, S) points",
            "pp",
            &eq,
            is_partial,
        ));
    } else if let Some(eq) =
        crate::stats::paired_equivalence(&assoc_model_pct, &assoc_sim_pct, 1.0)
    {
        metrics.extend(crate::stats::equivalence_to_metrics(
            DatasetId::Associativity,
            mode,
            "Smith Prediction vs Hashed Sim",
            "pp",
            &eq,
            is_partial,
        ));
    }

    (metrics, curves)
}

fn compute_cost_metrics(
    mode: RunMode,
    work_dir: &Path,
    nd: &Path,
    is_partial: bool,
) -> (Vec<MetricComparison>, Vec<CurveSeries>) {
    let pred_rows = read_csv_maps(&work_dir.join("results").join("prediction-time.csv"));
    let ref_pred_rows = read_csv_maps(&nd.join("cost").join("results").join("prediction-time.csv"));
    let derive_rows = read_csv_maps(&nd.join("predictions").join("timing.csv"));
    let scale_rows = read_csv_maps(&work_dir.join("results").join("size-scaling.csv"));
    let ref_scale_rows = read_csv_maps(&nd.join("cost").join("results").join("size-scaling.csv"));
    let sym_rows = read_csv_maps(&work_dir.join("results").join("symbolic-time.csv"));
    let ref_sym_rows = read_csv_maps(&nd.join("cost").join("results").join("symbolic-time.csv"));

    let completed_pred_keys: BTreeSet<(String, String)> = pred_rows
        .iter()
        .filter_map(|r| Some((r.get("suite")?.clone(), r.get("kernel")?.clone())))
        .collect();

    let rep_pred_vals: Vec<f64> = pred_rows
        .iter()
        .filter_map(|r| r.get("median_ms").and_then(|s| parse_finite_f64(s)))
        .collect();
    let ref_pred_vals: Vec<f64> = ref_pred_rows
        .iter()
        .filter(|r| {
            completed_pred_keys.is_empty()
                || r.get("suite")
                    .zip(r.get("kernel"))
                    .is_some_and(|(s, k)| completed_pred_keys.contains(&(s.clone(), k.clone())))
        })
        .filter_map(|r| r.get("median_ms").and_then(|s| parse_finite_f64(s)))
        .collect();

    let rep_pred_med = median(&rep_pred_vals);
    let ref_pred_med = median(&ref_pred_vals).or(Some(0.61));

    let matched_derive_vals: Vec<f64> = derive_rows
        .iter()
        .filter(|r| {
            completed_pred_keys.is_empty()
                || r.get("suite")
                    .zip(r.get("kernel"))
                    .is_some_and(|(s, k)| completed_pred_keys.contains(&(s.clone(), k.clone())))
        })
        .filter_map(|r| r.get("wall_seconds").and_then(|s| parse_finite_f64(s)))
        .collect();
    let derive_med_s = median(&matched_derive_vals).unwrap_or(1.6);

    let rep_speedup = rep_pred_med
        .filter(|&ms| ms > 0.0)
        .map(|ms| (derive_med_s * 1000.0) / ms);
    let ref_speedup = ref_pred_med
        .filter(|&ms| ms > 0.0)
        .map(|ms| (derive_med_s * 1000.0) / ms);

    let mut metrics = Vec::new();
    let host_verdict = if is_partial {
        MetricVerdict::Partial
    } else {
        MetricVerdict::HostDependent
    };

    metrics.push(MetricComparison {
        dataset: DatasetId::Cost,
        mode,
        metric_name: "Median Prediction Latency (mrc)".to_string(),
        scope: format!("{} kernels", rep_pred_vals.len()),
        reproduced: rep_pred_med,
        reference: ref_pred_med,
        unit: "ms".to_string(),
        delta: rep_pred_med.zip(ref_pred_med).map(|(a, b)| a - b),
        verdict: host_verdict,
        explanation: "Wall-clock latency is host-dependent; key invariant is sub-millisecond/low-ms model query speed."
            .to_string(),
        is_partial,
    });

    metrics.push(MetricComparison {
        dataset: DatasetId::Cost,
        mode,
        metric_name: "Derivation / Prediction Ratio".to_string(),
        scope: format!("{} kernels", rep_pred_vals.len()),
        reproduced: rep_speedup,
        reference: ref_speedup,
        unit: "x".to_string(),
        delta: rep_speedup.zip(ref_speedup).map(|(a, b)| a - b),
        verdict: host_verdict,
        explanation: "Orders-of-magnitude amortization ratio (host-dependent wall clocks, ~10^3-10^4x across machines)."
            .to_string(),
        is_partial,
    });

    for (kernel, label, growth_label) in [
        ("gemm", "GEMM", "O(N^3)"),
        ("jacobi_2d", "Jacobi-2D", "O(N^2)"),
    ] {
        let mut sub: Vec<(usize, f64, f64, f64)> = scale_rows
            .iter()
            .filter(|r| r.get("kernel").map(String::as_str) == Some(kernel))
            .filter_map(|r| {
                Some((
                    r.get("n")?.parse::<usize>().ok()?,
                    parse_finite_f64(r.get("analyzer_seconds")?)?,
                    parse_finite_f64(r.get("cachegrind_seconds")?)?,
                    parse_finite_f64(r.get("dinero_seconds")?)?,
                ))
            })
            .collect();
        sub.sort_by_key(|(n, _, _, _)| *n);

        if sub.len() >= 2 {
            let n_min = sub[0].0;
            let n_max = sub[sub.len() - 1].0;
            let rep_a_ratio = if sub[0].1 > 0.0 {
                Some(sub[sub.len() - 1].1 / sub[0].1)
            } else {
                None
            };
            let rep_cg_ratio = if sub[0].2 > 0.0 {
                Some(sub[sub.len() - 1].2 / sub[0].2)
            } else {
                None
            };
            let matched_ref_rows: Vec<HashMap<String, String>> = ref_scale_rows
                .iter()
                .filter(|r| {
                    r.get("kernel").map(String::as_str) == Some(kernel)
                        && r.get("n")
                            .and_then(|s| s.parse::<usize>().ok())
                            .is_some_and(|n| n == n_min || n == n_max)
                })
                .cloned()
                .collect();
            let (ref_a_ratio, ref_cg_ratio) =
                scaling_ratios(&matched_ref_rows, kernel, (1.0, 2.5));

            let a_verdict = if is_partial {
                MetricVerdict::Partial
            } else if rep_a_ratio.is_some_and(|r| r <= 1.6) {
                MetricVerdict::WithinTolerance
            } else {
                MetricVerdict::Mismatch
            };
            metrics.push(MetricComparison {
                dataset: DatasetId::Cost,
                mode,
                metric_name: format!("{label} Analysis Scaling (N={n_max}/N={n_min})"),
                scope: format!("{} problem sizes", sub.len()),
                reproduced: rep_a_ratio,
                reference: Some(ref_a_ratio),
                unit: "x".to_string(),
                delta: rep_a_ratio.map(|r| r - ref_a_ratio),
                verdict: a_verdict,
                explanation: "Host-invariant O(1) claim: symbolic analysis time remains flat (~1.0x, <=1.6x tolerance) regardless of N."
                    .to_string(),
                is_partial,
            });

            metrics.push(MetricComparison {
                dataset: DatasetId::Cost,
                mode,
                metric_name: format!("{label} Cachegrind Scaling (N={n_max}/N={n_min})"),
                scope: format!("{} problem sizes", sub.len()),
                reproduced: rep_cg_ratio,
                reference: Some(ref_cg_ratio),
                unit: "x".to_string(),
                delta: rep_cg_ratio.map(|r| r - ref_cg_ratio),
                verdict: host_verdict,
                explanation: format!(
                    "Simulator runtime grows {growth_label} with dynamic accesses (startup overhead dominates at tiny N, grows steeply at large N)."
                ),
                is_partial,
            });

            if sub.len() >= 3 {
                let ns: Vec<f64> = sub.iter().map(|(n, _, _, _)| *n as f64).collect();
                let anl_s: Vec<f64> = sub.iter().map(|(_, a, _, _)| *a).collect();
                let d4_s: Vec<f64> = sub.iter().map(|(_, _, _, d)| *d).collect();
                if let Some(reg_a) = crate::stats::log_log_scaling(&ns, &anl_s) {
                    let slope_verdict = if is_partial {
                        MetricVerdict::Partial
                    } else if reg_a.slope.abs() <= 0.25 {
                        MetricVerdict::Match
                    } else if reg_a.slope.abs() <= 0.50 {
                        MetricVerdict::WithinTolerance
                    } else {
                        MetricVerdict::Mismatch
                    };
                    metrics.push(MetricComparison {
                        dataset: DatasetId::Cost,
                        mode,
                        metric_name: format!("{label} OLS Log-Log Slope (Analyzer)"),
                        scope: format!("n={} sizes (N={n_min}..{n_max})", reg_a.n),
                        reproduced: Some(reg_a.slope),
                        reference: Some(0.0),
                        unit: "beta".to_string(),
                        delta: Some(reg_a.slope),
                        verdict: slope_verdict,
                        explanation: format!(
                            "Log-log OLS regression ln(t) = a + beta*ln(N): beta={:.3} (95% CI [{:.3}, {:.3}], R^2={:.3}). \
                             Slope near 0 statistically confirms size-independent O(1) symbolic analysis complexity.",
                            reg_a.slope, reg_a.slope_ci95.0, reg_a.slope_ci95.1, reg_a.r_squared
                        ),
                        is_partial,
                    });
                }
                if let Some(reg_d) = crate::stats::log_log_scaling(&ns, &d4_s) {
                    let expected_beta = if kernel == "gemm" { 3.0 } else { 2.0 };
                    let sim_verdict = if is_partial {
                        MetricVerdict::Partial
                    } else if reg_d.slope >= 0.8 && reg_d.r_squared >= 0.85 {
                        MetricVerdict::WithinTolerance
                    } else {
                        MetricVerdict::HostDependent
                    };
                    metrics.push(MetricComparison {
                        dataset: DatasetId::Cost,
                        mode,
                        metric_name: format!("{label} OLS Log-Log Slope (Dinero IV)"),
                        scope: format!("n={} sizes (N={n_min}..{n_max})", reg_d.n),
                        reproduced: Some(reg_d.slope),
                        reference: Some(expected_beta),
                        unit: "beta".to_string(),
                        delta: Some(reg_d.slope - expected_beta),
                        verdict: sim_verdict,
                        explanation: format!(
                            "Log-log OLS regression for Dinero IV: beta={:.3} (95% CI [{:.3}, {:.3}], R^2={:.3}; asymptotic theory {expected_beta:.1}). \
                             Positive slope contrasts polynomial simulation scaling against flat O(1) symbolic analysis.",
                            reg_d.slope, reg_d.slope_ci95.0, reg_d.slope_ci95.1, reg_d.r_squared
                        ),
                        is_partial,
                    });
                }
            }
        }
    }

    let rep_sym = sym_rows
        .iter()
        .find(|r| r.get("kernel").map(String::as_str) == Some("gemm"))
        .and_then(|r| r.get("symbolic_seconds").and_then(|s| parse_finite_f64(s)));
    let ref_sym = ref_sym_rows
        .iter()
        .find(|r| r.get("kernel").map(String::as_str) == Some("gemm"))
        .and_then(|r| r.get("symbolic_seconds").and_then(|s| parse_finite_f64(s)))
        .or(Some(2.078));
    if rep_sym.is_some() || !is_partial {
        metrics.push(MetricComparison {
            dataset: DatasetId::Cost,
            mode,
            metric_name: "Symbolic GEMM Derivation (all N)".to_string(),
            scope: "sym_gemm.mlir".to_string(),
            reproduced: rep_sym,
            reference: ref_sym,
            unit: "s".to_string(),
            delta: rep_sym.zip(ref_sym).map(|(a, b)| a - b),
            verdict: host_verdict,
            explanation: "One-shot parametric derivation for all matrix sizes N (wall-clock seconds are host-dependent)."
                .to_string(),
            is_partial,
        });
    }

    // Build live scaling curves for gemm (or jacobi_2d if gemm not yet populated)
    let mut curves = Vec::new();
    for kernel in ["gemm", "jacobi_2d"] {
        let mut sub: Vec<(f64, f64, f64, f64)> = scale_rows
            .iter()
            .filter(|r| r.get("kernel").map(String::as_str) == Some(kernel))
            .filter_map(|r| {
                Some((
                    parse_finite_f64(r.get("n")?)?,
                    parse_finite_f64(r.get("analyzer_seconds")?)?,
                    parse_finite_f64(r.get("cachegrind_seconds")?)?,
                    parse_finite_f64(r.get("dinero_seconds")?)?,
                ))
            })
            .collect();
        sub.sort_by(|a, b| a.0.total_cmp(&b.0));
        if !sub.is_empty() {
            curves.push(CurveSeries {
                name: format!("{kernel} Analyzer (s)"),
                points: sub.iter().map(|&(n, a, _, _)| CurvePoint { x: n, y: a }).collect(),
                dashed: false,
            });
            curves.push(CurveSeries {
                name: format!("{kernel} Cachegrind (s)"),
                points: sub.iter().map(|&(n, _, c, _)| CurvePoint { x: n, y: c }).collect(),
                dashed: true,
            });
            curves.push(CurveSeries {
                name: format!("{kernel} Dinero IV (s)"),
                points: sub.iter().map(|&(n, _, _, d)| CurvePoint { x: n, y: d }).collect(),
                dashed: true,
            });
            break;
        }
    }

    (metrics, curves)
}

#[derive(Debug)]
struct ParallelEvalPoint {
    kernel: String,
    threads: usize,
    mae_pp: f64,
    mape_pct: Option<f64>,
    class_pp: Option<f64>,
    kib_grid: Vec<f64>,
    hw_exact: Vec<f64>,
    model_pred: Vec<f64>,
}

fn evaluate_parallel_pair(work_dir: &Path, kernel: &str, threads: usize) -> Option<ParallelEvalPoint> {
    let raw = work_dir.join("raw").join(kernel);
    let mf = raw.join(format!("{kernel}-T{threads}.model.json"));
    let hf = raw.join(format!("{kernel}-T{threads}.hw.json"));
    let m_doc: Value = serde_json::from_str(&fs::read_to_string(&mf).ok()?).ok()?;
    let h_doc: Value = serde_json::from_str(&fs::read_to_string(&hf).ok()?).ok()?;

    let cur = h_doc.get("miss_ratio_curves")?;
    let sizes: Vec<f64> = cur
        .get("cache_sizes")?
        .as_array()?
        .iter()
        .filter_map(Value::as_f64)
        .collect();
    let exact: Vec<f64> = cur
        .get("exact")?
        .as_array()?
        .iter()
        .filter_map(Value::as_f64)
        .collect();
    let mc = m_doc.get("miss_ratio_curve")?;
    let tp: Vec<f64> = mc
        .get("turning_points")?
        .as_array()?
        .iter()
        .filter_map(Value::as_f64)
        .collect();
    let mr: Vec<f64> = mc
        .get("miss_ratio")?
        .as_array()?
        .iter()
        .filter_map(Value::as_f64)
        .collect();
    if sizes.is_empty() || sizes.len() != exact.len() || tp.is_empty() || tp.len() != mr.len() {
        return None;
    }

    let model_pred: Vec<f64> = sizes.iter().map(|&x| eval_step_curve(&tp, &mr, x)).collect();
    let mae_pp = 100.0
        * model_pred
            .iter()
            .zip(exact.iter())
            .map(|(p, e)| (p - e).abs())
            .sum::<f64>()
        / exact.len() as f64;

    let mape_pairs: Vec<f64> = model_pred
        .iter()
        .zip(exact.iter())
        .filter(|&(_, &e)| e >= 0.01)
        .map(|(&p, &e)| 100.0 * (p - e).abs() / e)
        .collect();
    let mape_pct = mean(&mape_pairs);

    let total_n = h_doc.get("total_accesses").and_then(Value::as_f64);
    let cold_n = h_doc.get("cold_accesses").and_then(Value::as_f64);
    let class_pp = if let (Some(n), Some(cold_cnt), Some(p_obj)) =
        (total_n.filter(|&v| v > 0.0), cold_n, m_doc.get("parallel"))
    {
        let cold = cold_cnt / n;
        let shared_cnt: f64 = h_doc
            .get("shared_sequential_reuse_interval")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|b| b.get("count").and_then(Value::as_f64))
                    .sum()
            })
            .unwrap_or(0.0);
        let shared = shared_cnt / n;
        let private = (1.0 - cold - shared).max(0.0);
        let p_priv = p_obj
            .get("private_portion")
            .and_then(Value::as_f64)
            .unwrap_or(private);
        let p_sh = p_obj
            .get("shared_portion")
            .and_then(Value::as_f64)
            .unwrap_or(shared);
        let p_cold = p_obj
            .get("cold_portion")
            .and_then(Value::as_f64)
            .unwrap_or(cold);
        Some(
            100.0
                * (p_priv - private)
                    .abs()
                    .max((p_sh - shared).abs())
                    .max((p_cold - cold).abs()),
        )
    } else {
        None
    };

    let kib_grid = sizes
        .iter()
        .map(|&s| s * BLOCK_BYTES as f64 / 1024.0)
        .collect();

    Some(ParallelEvalPoint {
        kernel: kernel.to_string(),
        threads,
        mae_pp,
        mape_pct,
        class_pp,
        kib_grid,
        hw_exact: exact,
        model_pred,
    })
}

fn compute_parallel_metrics(
    mode: RunMode,
    work_dir: &Path,
    nd: &Path,
    is_partial: bool,
) -> (Vec<MetricComparison>, Vec<CurveSeries>) {
    let kernels = parallel_kernels_for(mode);
    let threads = parallel_threads_for(mode);

    let mut evals = Vec::new();
    for &(k, _) in kernels {
        for &t in threads {
            if let Some(ev) = evaluate_parallel_pair(work_dir, k, t) {
                evals.push(ev);
            }
        }
    }

    // Reference by-kernel-threads for matched-subset comparison
    let ref_rows = read_csv_maps(
        &nd.join("parallel-hw")
            .join("tables")
            .join("by-kernel-threads.csv"),
    );
    let ref_lookup = |k: &str, t: usize, col: &str| -> Option<f64> {
        let ts = t.to_string();
        ref_rows
            .iter()
            .find(|r| {
                r.get("kernel").map(String::as_str) == Some(k)
                    && r.get("threads").map(String::as_str) == Some(ts.as_str())
            })
            .and_then(|r| r.get(col))
            .and_then(|s| parse_finite_f64(s))
            .or_else(|| {
                if mode == RunMode::Quick {
                    match (k, t, col) {
                        ("gesummv", 2, "model_vs_hw_pp") => Some(0.8668),
                        ("gesummv", 4, "model_vs_hw_pp") => Some(0.6878),
                        ("jacobi_2d", 2, "model_vs_hw_pp") => Some(0.8162),
                        ("jacobi_2d", 4, "model_vs_hw_pp") => Some(0.7758),
                        ("gesummv", 2, "model_vs_hw_mape") => Some(5.8729),
                        ("gesummv", 4, "model_vs_hw_mape") => Some(3.6574),
                        ("jacobi_2d", 2, "model_vs_hw_mape") => Some(1.7430),
                        ("jacobi_2d", 4, "model_vs_hw_mape") => Some(2.1914),
                        _ => None,
                    }
                } else {
                    None
                }
            })
    };

    let rep_mae: Vec<f64> = evals.iter().map(|e| e.mae_pp).collect();
    let ref_mae: Vec<f64> = evals
        .iter()
        .filter_map(|e| ref_lookup(&e.kernel, e.threads, "model_vs_hw_pp"))
        .collect();
    let rep_mape: Vec<f64> = evals.iter().filter_map(|e| e.mape_pct).collect();
    let ref_mape: Vec<f64> = evals
        .iter()
        .filter_map(|e| ref_lookup(&e.kernel, e.threads, "model_vs_hw_mape"))
        .collect();
    let rep_class: Vec<f64> = evals.iter().filter_map(|e| e.class_pp).collect();

    let total_cfgs = kernels.len() * threads.len();
    let mut metrics = Vec::new();

    let ov_rep = mean(&rep_mae);
    let ov_ref = mean(&ref_mae).or(Some(1.36));
    let (d_ov, v_ov) = classify_numeric_verdict(ov_rep, ov_ref, 0.15, 0.85, is_partial);
    metrics.push(MetricComparison {
        dataset: DatasetId::ParallelHw,
        mode,
        metric_name: "Overall Parallel MAE vs HW LRU".to_string(),
        scope: format!("{}/{} (kernel, T) configs", evals.len(), total_cfgs),
        reproduced: ov_rep,
        reference: ov_ref,
        unit: "pp".to_string(),
        delta: d_ov,
        verdict: v_ov,
        explanation: "Real pinned POSIX thread interleaving varies modestly by host CPU/scheduler; +/-0.85 pp tolerance."
            .to_string(),
        is_partial,
    });

    let mp_rep = mean(&rep_mape);
    let mp_ref = mean(&ref_mape).or(Some(12.0));
    let (d_mp, v_mp) = classify_numeric_verdict(mp_rep, mp_ref, 1.0, 5.0, is_partial);
    metrics.push(MetricComparison {
        dataset: DatasetId::ParallelHw,
        mode,
        metric_name: "Overall Parallel MAPE (>= 1% MR)".to_string(),
        scope: format!("{} configs", rep_mape.len()),
        reproduced: mp_rep,
        reference: mp_ref,
        unit: "%".to_string(),
        delta: d_mp,
        verdict: v_mp,
        explanation: "Mean relative error over points with >= 1% exact hardware-trace miss ratio."
            .to_string(),
        is_partial,
    });

    for &t in threads {
        let sub_rep: Vec<f64> = evals
            .iter()
            .filter(|e| e.threads == t)
            .map(|e| e.mae_pp)
            .collect();
        let sub_ref: Vec<f64> = evals
            .iter()
            .filter(|e| e.threads == t)
            .filter_map(|e| ref_lookup(&e.kernel, t, "model_vs_hw_pp"))
            .collect();
        let r_val = mean(&sub_rep);
        let b_val = mean(&sub_ref).or(Some(match t {
            2 => 1.3108,
            4 => 1.2574,
            _ => 1.5259,
        }));
        let (d, v) = classify_numeric_verdict(r_val, b_val, 0.15, 0.85, is_partial);
        metrics.push(MetricComparison {
            dataset: DatasetId::ParallelHw,
            mode,
            metric_name: format!("T={t} MAE vs HW Trace LRU"),
            scope: format!("{}/{} kernels", sub_rep.len(), kernels.len()),
            reproduced: r_val,
            reference: b_val,
            unit: "pp".to_string(),
            delta: d,
            verdict: v,
            explanation: format!("Pinned {t}-thread exact LRU trace replay vs parallel model."),
            is_partial,
        });
    }

    let cl_rep = mean(&rep_class);
    let (d_cl, v_cl) = classify_numeric_verdict(cl_rep, Some(0.0), 0.05, 0.2, is_partial);
    metrics.push(MetricComparison {
        dataset: DatasetId::ParallelHw,
        mode,
        metric_name: "Private/Shared/Cold Class Gap".to_string(),
        scope: format!("{} configs", rep_class.len()),
        reproduced: cl_rep,
        reference: Some(0.0),
        unit: "pp".to_string(),
        delta: d_cl,
        verdict: v_cl,
        explanation: "Deterministic symbolic access classification vs merged hardware trace (expected 0.00 pp)."
            .to_string(),
        is_partial,
    });

    let mut paired_par_rep = Vec::new();
    let mut paired_par_ref = Vec::new();
    let mut curve_hw_pct = Vec::new();
    let mut curve_model_pct = Vec::new();
    for ev in &evals {
        if let Some(rv) = ref_lookup(&ev.kernel, ev.threads, "model_vs_hw_pp") {
            paired_par_rep.push(ev.mae_pp);
            paired_par_ref.push(rv);
        }
        for (&h, &m) in ev.hw_exact.iter().zip(ev.model_pred.iter()) {
            curve_hw_pct.push(100.0 * h);
            curve_model_pct.push(100.0 * m);
        }
    }
    if let Some(eq) = crate::stats::paired_equivalence(&paired_par_rep, &paired_par_ref, 0.75) {
        // Keep TOST (and KS when n >= 8) on matched (kernel, T) MAE deltas; evaluate Lin's CCC
        // on the full plotted MRC curves below to avoid small-sample range attenuation.
        for m in crate::stats::equivalence_to_metrics(
            DatasetId::ParallelHw,
            mode,
            "Matched (kernel, T) MAE",
            "pp",
            &eq,
            is_partial,
        ) {
            if !m.metric_name.starts_with("Concordance")
                && (eq.n >= 8 || !m.metric_name.starts_with("Error Distribution KS"))
            {
                metrics.push(m);
            }
        }
    } else if let Some(eq) =
        crate::stats::paired_equivalence(&curve_model_pct, &curve_hw_pct, 1.5)
    {
        for m in crate::stats::equivalence_to_metrics(
            DatasetId::ParallelHw,
            mode,
            "Model vs HW Trace LRU Curves",
            "pp",
            &eq,
            is_partial,
        ) {
            if !m.metric_name.starts_with("Concordance")
                && !m.metric_name.starts_with("Error Distribution KS")
            {
                metrics.push(m);
            }
        }
    }
    if let Some(ccc) = crate::stats::lins_concordance(&curve_model_pct, &curve_hw_pct) {
        let r_str = crate::stats::pearson_correlation(&curve_model_pct, &curve_hw_pct)
            .map(|v| format!("{v:.4}"))
            .unwrap_or_else(|| "n/a".to_string());
        let rho_str = crate::stats::spearman_correlation(&curve_model_pct, &curve_hw_pct)
            .map(|v| format!("{v:.4}"))
            .unwrap_or_else(|| "n/a".to_string());
        let verdict = if is_partial {
            MetricVerdict::Partial
        } else if ccc >= 0.99 {
            MetricVerdict::Match
        } else if ccc >= 0.95 {
            MetricVerdict::WithinTolerance
        } else {
            MetricVerdict::Mismatch
        };
        metrics.push(MetricComparison {
            dataset: DatasetId::ParallelHw,
            mode,
            metric_name: "MRC Curve Concordance (Lin's CCC)".to_string(),
            scope: format!("{} curve points", curve_hw_pct.len()),
            reproduced: Some(ccc),
            reference: Some(1.0),
            unit: "rho_c".to_string(),
            delta: Some(ccc - 1.0),
            verdict,
            explanation: format!(
                "Lin's Concordance Correlation Coefficient rho_c={ccc:.4} (Pearson r={r_str}, \
                 Spearman rho={rho_str}) across all {} plotted MRC grid points comparing analytical \
                 parallel predictions against exact hardware-thread LRU curves.",
                curve_hw_pct.len()
            ),
            is_partial,
        });
    }

    // Live vector curves for the first kernel that has evaluated configs
    let mut curves = Vec::new();
    if let Some(first_kernel) = evals.first().map(|e| e.kernel.clone()) {
        for ev in evals.iter().filter(|e| e.kernel == first_kernel) {
            curves.push(CurveSeries {
                name: format!("{} T={} HW LRU", ev.kernel, ev.threads),
                points: ev
                    .kib_grid
                    .iter()
                    .zip(ev.hw_exact.iter())
                    .map(|(&x, &y)| CurvePoint { x, y: 100.0 * y })
                    .collect(),
                dashed: false,
            });
            curves.push(CurveSeries {
                name: format!("{} T={} Model", ev.kernel, ev.threads),
                points: ev
                    .kib_grid
                    .iter()
                    .zip(ev.model_pred.iter())
                    .map(|(&x, &y)| CurvePoint { x, y: 100.0 * y })
                    .collect(),
                dashed: true,
            });
        }
    }

    (metrics, curves)
}

fn compute_hwcounters_metrics(
    mode: RunMode,
    env: &EnvInfo,
    work_dir: &Path,
    nd: &Path,
    is_partial: bool,
) -> (Vec<MetricComparison>, Vec<CurveSeries>) {
    let rep_rows = read_csv_maps(&work_dir.join("results").join("comparison.csv"));
    let ref_rows = read_csv_maps(&nd.join("hwcounters").join("results").join("comparison.csv"));
    let live_pmu = env.has_cortex_x925_pmu && env.perf_available;
    let has_hw_rows = rep_rows.iter().any(|r| {
        r.get("hw_refill_ratio")
            .and_then(|s| parse_finite_f64(s))
            .is_some()
    });

    let selected_set: BTreeSet<(String, String)> = rep_rows
        .iter()
        .filter_map(|r| Some((r.get("suite")?.clone(), r.get("kernel")?.clone())))
        .collect();

    let mad_of = |rows: &[HashMap<String, String>],
                  col: &str,
                  min_refills: f64,
                  filter_set: Option<&BTreeSet<(String, String)>>|
     -> Option<f64> {
        let vals: Vec<f64> = rows
            .iter()
            .filter(|r| {
                filter_set.is_none_or(|set| {
                    r.get("suite")
                        .zip(r.get("kernel"))
                        .is_some_and(|(s, k)| set.contains(&(s.clone(), k.clone())))
                })
            })
            .filter(|r| {
                min_refills <= 0.0
                    || r.get("hw_refills")
                        .and_then(|s| parse_finite_f64(s))
                        .is_some_and(|rf| rf >= min_refills)
            })
            .filter_map(|r| r.get(col).and_then(|s| parse_finite_f64(s)).map(f64::abs))
            .collect();
        mean(&vals)
    };

    let mut metrics = Vec::new();
    let mut curves = Vec::new();

    if has_hw_rows {
        let filter = (!selected_set.is_empty()).then_some(&selected_set);
        let specs = [
            (
                "Mean |HW - Modulo 4-Way Sim|",
                "hw_minus_modulo4_sim_pp",
                600_000.0,
                0.53,
                "refills >= 600k",
            ),
            (
                "Mean |HW - 4-Way Prediction|",
                "hw_minus_pred_4way_pp",
                600_000.0,
                5.51,
                "refills >= 600k",
            ),
            (
                "Mean |HW - Hashed 4-Way Sim|",
                "hw_minus_hashed4_sim_pp",
                600_000.0,
                5.68,
                "refills >= 600k",
            ),
            (
                "Mean |HW - Modulo 4-Way Sim|",
                "hw_minus_modulo4_sim_pp",
                0.0,
                0.62,
                "all kernels",
            ),
            (
                "Mean |HW - 4-Way Prediction|",
                "hw_minus_pred_4way_pp",
                0.0,
                3.45,
                "all kernels",
            ),
        ];

        for (name, col, min_rf, fallback, tag) in specs {
            let rep = mad_of(&rep_rows, col, min_rf, None);
            let ref_v = mad_of(&ref_rows, col, min_rf, filter).or(Some(fallback));
            let delta = rep.zip(ref_v).map(|(a, b)| a - b);
            let verdict = if is_partial {
                MetricVerdict::Partial
            } else if !live_pmu {
                MetricVerdict::HardwareSpecific
            } else {
                match delta {
                    Some(d) if d.abs() <= 0.25 => MetricVerdict::Match,
                    Some(d) if d.abs() <= 1.0 => MetricVerdict::WithinTolerance,
                    Some(_) | None => MetricVerdict::HardwareSpecific,
                }
            };
            let explanation = if live_pmu {
                "Measured live on Cortex-X925 L1D PMU (`armv8_pmuv3_1`); modulo sim closely tracks hardware while uniform-set 4-way gap reflects modulo set conflicts."
                    .to_string()
            } else {
                format!(
                    "Cross-checked local GB10 PMU CSV against reproduced 4-way modulo/hashed sims & predictions on {}. Gap between modulo (~0.53 pp) and uniform-set (~5.5 pp) isolates modulo indexing conflicts.",
                    env.arch
                )
            };

            metrics.push(MetricComparison {
                dataset: DatasetId::HwCounters,
                mode,
                metric_name: name.to_string(),
                scope: format!("{} ({} kernels)", tag, rep_rows.len()),
                reproduced: rep,
                reference: ref_v,
                unit: "pp".to_string(),
                delta,
                verdict,
                explanation,
                is_partial,
            });
        }

        let mut hw_pct = Vec::new();
        let mut mod4_pct = Vec::new();
        for r in &rep_rows {
            if let (Some(h), Some(m)) = (
                r.get("hw_refill_ratio").and_then(|s| parse_finite_f64(s)),
                r.get("modulo4_sim").and_then(|s| parse_finite_f64(s)),
            ) {
                hw_pct.push(100.0 * h);
                mod4_pct.push(100.0 * m);
            }
        }
        if let Some(eq) = crate::stats::paired_equivalence(&hw_pct, &mod4_pct, 1.0) {
            metrics.extend(crate::stats::equivalence_to_metrics(
                DatasetId::HwCounters,
                mode,
                "HW vs Modulo 4-Way Sim",
                "pp",
                &eq,
                is_partial,
            ));
        }
    } else if !rep_rows.is_empty() {
        // Hardware-independent 64 KiB 4-way reproduction (no bundled CSVs, no live Cortex-X925 PMU)
        let rep_hp = mad_of(&rep_rows, "hashed_minus_pred_4way_pp", 0.0, None);
        let rep_mh = mad_of(&rep_rows, "modulo_minus_hashed_pp", 0.0, None);
        let ref_hp = if mode == RunMode::Quick { 0.186 } else { 0.17 };
        let ref_mh = if mode == RunMode::Quick { 3.062 } else { 5.15 };
        let (d_hp, v_hp) = classify_numeric_verdict(rep_hp, Some(ref_hp), 0.25, 0.75, is_partial);
        metrics.push(MetricComparison {
            dataset: DatasetId::HwCounters,
            mode,
            metric_name: "Mean |Hashed 4-Way Sim - 4-Way Pred|".to_string(),
            scope: format!("64 KiB 4-way ({} kernels)", rep_rows.len()),
            reproduced: rep_hp,
            reference: Some(ref_hp),
            unit: "pp".to_string(),
            delta: d_hp,
            verdict: v_hp,
            explanation: "Reproduced 64 KiB 4-way Smith prediction vs uniform-hashed Cachegrind (paper reports ~0.17 pp gap across 18 high-refill kernels)."
                .to_string(),
            is_partial,
        });
        metrics.push(MetricComparison {
            dataset: DatasetId::HwCounters,
            mode,
            metric_name: "Mean |Modulo - Hashed 4-Way Sim|".to_string(),
            scope: format!("64 KiB 4-way ({} kernels)", rep_rows.len()),
            reproduced: rep_mh,
            reference: Some(ref_mh),
            unit: "pp".to_string(),
            delta: rep_mh.map(|v| v - ref_mh),
            verdict: if is_partial {
                MetricVerdict::Partial
            } else {
                MetricVerdict::HardwareSpecific
            },
            explanation: format!(
                "Reproduced modulo set-indexing conflict gap at 64 KiB 4-way on {}. Live L1D PMU refills (`l1d_cache_refill`) require an ARM Cortex-X925 host (`armv8_pmuv3_1`) with `perf`.",
                env.arch
            ),
            is_partial,
        });

        let mut pred_pct = Vec::new();
        let mut hashed_pct = Vec::new();
        for r in &rep_rows {
            if let (Some(p), Some(h)) = (
                r.get("pred_4way").and_then(|s| parse_finite_f64(s)),
                r.get("hashed4_sim").and_then(|s| parse_finite_f64(s)),
            ) {
                pred_pct.push(100.0 * p);
                hashed_pct.push(100.0 * h);
            }
        }
        if let Some(eq) = crate::stats::paired_equivalence(&pred_pct, &hashed_pct, 1.0) {
            for m in crate::stats::equivalence_to_metrics(
                DatasetId::HwCounters,
                mode,
                "4-Way Pred vs Hashed Sim",
                "pp",
                &eq,
                is_partial,
            ) {
                if eq.n >= 8 || !m.metric_name.starts_with("Concordance") {
                    metrics.push(m);
                }
            }
        }
    }

    // Build comparison curve across kernels (sorted by HW refill ratio when present, else modulo4_sim)
    let mut big: Vec<&HashMap<String, String>> = if has_hw_rows {
        rep_rows
            .iter()
            .filter(|r| {
                r.get("hw_refills")
                    .and_then(|s| parse_finite_f64(s))
                    .is_some_and(|rf| rf >= 600_000.0)
            })
            .collect()
    } else {
        rep_rows.iter().collect()
    };
    if big.is_empty() {
        big = rep_rows.iter().collect();
    }
    let sort_col = if has_hw_rows {
        "hw_refill_ratio"
    } else {
        "modulo4_sim"
    };
    big.sort_by(|a, b| {
        let va = a
            .get(sort_col)
            .and_then(|s| parse_finite_f64(s))
            .unwrap_or(0.0);
        let vb = b
            .get(sort_col)
            .and_then(|s| parse_finite_f64(s))
            .unwrap_or(0.0);
        va.total_cmp(&vb)
    });

    if !big.is_empty() {
        let mut series_specs = vec![
            ("modulo4_sim", "4-Way Modulo Sim (%)", true),
            ("hashed4_sim", "4-Way Hashed Sim (%)", true),
            ("pred_4way", "4-Way Prediction (%)", false),
        ];
        if has_hw_rows {
            series_specs.insert(0, ("hw_refill_ratio", "GB10 X925 HW Refill (%)", false));
        }
        for (col, label, dashed) in series_specs {
            let pts: Vec<CurvePoint> = big
                .iter()
                .enumerate()
                .filter_map(|(idx, r)| {
                    let y = 100.0 * parse_finite_f64(r.get(col)?)?;
                    Some(CurvePoint {
                        x: (idx + 1) as f64,
                        y,
                    })
                })
                .collect();
            if !pts.is_empty() {
                curves.push(CurveSeries {
                    name: label.to_string(),
                    points: pts,
                    dashed,
                });
            }
        }
    }

    (metrics, curves)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn step_curve_evaluation_is_right_continuous() {
        let tp = [1.0, 4.0, 16.0];
        let mr = [1.0, 0.5, 0.1];
        assert!((eval_step_curve(&tp, &mr, 0.5) - 1.0).abs() < 1e-12);
        assert!((eval_step_curve(&tp, &mr, 1.0) - 1.0).abs() < 1e-12);
        assert!((eval_step_curve(&tp, &mr, 3.99) - 1.0).abs() < 1e-12);
        assert!((eval_step_curve(&tp, &mr, 4.0) - 0.5).abs() < 1e-12);
        assert!((eval_step_curve(&tp, &mr, 16.0) - 0.1).abs() < 1e-12);
        assert!((eval_step_curve(&tp, &mr, 100.0) - 0.1).abs() < 1e-12);
    }

    #[test]
    fn smith_incomplete_beta_matches_closed_form_binomial_probabilities() {
        // S = 1 must reduce to fully associative curve evaluated at A lines
        let tp = [0.0, 2.0, 8.0];
        let mr = [1.0, 0.4, 0.1];
        assert!((smith_assoc_miss_ratio(&tp, &mr, 2, 1) - 0.4).abs() < 1e-12);

        // Single reuse distance r = 1 with probability 1.0 (hit jumps 0 -> 1 at r = 1):
        // a = 1, S = 2 => P[Binom(1, 1/2) <= 0] = 0.5 => miss ratio = 0.5
        let tp1 = [1.0];
        let mr1 = [0.0];
        assert!((smith_assoc_miss_ratio(&tp1, &mr1, 1, 2) - 0.5).abs() < 1e-10);

        // Single reuse distance r = 2, a = 2, S = 2 => P[Binom(2, 1/2) <= 1] = 0.75 => miss = 0.25
        let tp2 = [2.0];
        let mr2 = [0.0];
        assert!((smith_assoc_miss_ratio(&tp2, &mr2, 2, 2) - 0.25).abs() < 1e-10);

        // Single reuse distance r = 3, a = 2, S = 4 => P[Binom(3, 1/4) <= 1] = 54/64 = 0.84375 => miss = 0.15625
        let tp3 = [3.0];
        let mr3 = [0.0];
        assert!((smith_assoc_miss_ratio(&tp3, &mr3, 2, 4) - 0.15625).abs() < 1e-10);
    }

    #[test]
    fn reference_metrics_fallback_works_without_repo_csvs() {
        let env = EnvInfo {
            hostname: "unit-test".to_string(),
            arch: "x86_64".to_string(),
            os_name: "Linux".to_string(),
            cpu_model: "Unit Test CPU".to_string(),
            physical_cores: 4,
            logical_cores: 8,
            effective_cpu_quota: None,
            total_ram_mb: 16384,
            avail_ram_mb: 8192,
            avail_disk_gb: 50.0,
            in_container: false,
            symbolica_licensed: false,
            has_cortex_x925_pmu: false,
            pmu_device: None,
            perf_available: false,
            term_name: "xterm-256color".to_string(),
            colorterm: None,
            term_program: None,
            tools: Vec::new(),
            repo_root: PathBuf::from("/tmp/definitely-missing-repo-xyz"),
            work_dir: PathBuf::from("/tmp/definitely-missing-work-xyz"),
        };

        for dataset in DatasetId::ALL {
            let refs = load_reference_metrics(dataset, &env);
            assert!(!refs.is_empty(), "expected reference metrics for {dataset}");
            assert!(refs.iter().all(|m| m.reference.is_some()));
        }
    }

    #[test]
    fn real_repo_reference_metrics_load_from_new_data_if_present() {
        let repo_root = PathBuf::from("/home/schrodingerzy/Documents/autolala-legacy");
        if !repo_root.join("new-data").join("tables").join("suite-summary.csv").exists() {
            return;
        }
        let env = EnvInfo {
            hostname: "unit-test".to_string(),
            arch: "x86_64".to_string(),
            os_name: "Linux".to_string(),
            cpu_model: "Unit Test CPU".to_string(),
            physical_cores: 4,
            logical_cores: 8,
            effective_cpu_quota: None,
            total_ram_mb: 16384,
            avail_ram_mb: 8192,
            avail_disk_gb: 50.0,
            in_container: false,
            symbolica_licensed: false,
            has_cortex_x925_pmu: false,
            pmu_device: None,
            perf_available: false,
            term_name: "xterm-256color".to_string(),
            colorterm: None,
            term_program: None,
            tools: Vec::new(),
            repo_root: repo_root.clone(),
            work_dir: repo_root.join("ae-work-test-nonexistent"),
        };
        let fa_refs = load_reference_metrics(DatasetId::FaAccuracy, &env);
        assert!((fa_refs[0].reference.unwrap_or(0.0) - 0.9316).abs() < 1e-3);
        let hw_refs = load_reference_metrics(DatasetId::HwCounters, &env);
        assert_eq!(hw_refs[0].verdict, MetricVerdict::HardwareSpecific);
    }

    #[test]
    fn compute_metrics_handles_synthetic_fa_and_cost_outputs() {
        let Ok(tmp) = tempfile::TempDir::new() else {
            panic!("failed to create tempdir");
        };
        let repo = tmp.path().join("repo");
        let work = tmp.path().join("work");
        let env = EnvInfo {
            hostname: "unit-test".to_string(),
            arch: "x86_64".to_string(),
            os_name: "Linux".to_string(),
            cpu_model: "Unit Test CPU".to_string(),
            physical_cores: 4,
            logical_cores: 8,
            effective_cpu_quota: None,
            total_ram_mb: 16384,
            avail_ram_mb: 8192,
            avail_disk_gb: 50.0,
            in_container: false,
            symbolica_licensed: false,
            has_cortex_x925_pmu: false,
            pmu_device: None,
            perf_available: false,
            term_name: "xterm-256color".to_string(),
            colorterm: None,
            term_program: None,
            tools: Vec::new(),
            repo_root: repo.clone(),
            work_dir: work.clone(),
        };

        // Synthetic FA Accuracy output for polybench/gemm
        let fa_dir = work.join("quick").join("fa-accuracy");
        let _ = fs::create_dir_all(fa_dir.join("predictions").join("polybench"));
        let _ = fs::create_dir_all(fa_dir.join("cachegrind"));
        let _ = fs::write(
            fa_dir
                .join("predictions")
                .join("polybench")
                .join("gemm.json"),
            r#"{"total_count":"1000","miss_ratio_curve":{"turning_points":[1.0,16.0,64.0],"miss_ratio":[0.5,0.2,0.0]}}"#,
        );
        let _ = fs::write(
            fa_dir.join("cachegrind").join("polybench.csv"),
            "suite,kernel,cache_bytes,misses,total_access,wall_seconds\npolybench,gemm,1024,200,1000,0.01\npolybench,gemm,4096,64,1000,0.01\n",
        );

        let Ok((fa_m, fa_curves)) = compute_metrics(DatasetId::FaAccuracy, RunMode::Quick, &env, true)
        else {
            panic!("compute_metrics FA failed");
        };
        assert!(!fa_m.is_empty());
        assert!(fa_m.iter().all(|m| m.is_partial && m.verdict == MetricVerdict::Partial));
        assert!(fa_curves.len() >= 2);
        let poly_mae = fa_m
            .iter()
            .find(|m| m.metric_name == "PolyBench MAE vs Cachegrind" && m.scope.contains(">= 1 KiB"))
            .and_then(|m| m.reproduced);
        assert!(poly_mae.is_some_and(|v| v < 1e-6));

        // Synthetic Cost O(1) scaling check
        let cost_dir = work.join("quick").join("cost").join("results");
        let _ = fs::create_dir_all(&cost_dir);
        let _ = fs::write(
            cost_dir.join("size-scaling.csv"),
            "kernel,n,accesses,analyzer_seconds,cachegrind_seconds,trace_seconds,dinero_seconds\n\
             gemm,64,1000,0.80,0.40,0.01,0.04\n\
             gemm,256,64000,0.82,1.20,0.05,2.80\n",
        );
        let Ok((cost_m, cost_curves)) = compute_metrics(DatasetId::Cost, RunMode::Quick, &env, false)
        else {
            panic!("compute_metrics Cost failed");
        };
        let gemm_scale = cost_m
            .iter()
            .find(|m| m.metric_name.starts_with("GEMM Analysis Scaling"));
        assert!(gemm_scale.is_some_and(|m| m.verdict == MetricVerdict::WithinTolerance));
        assert_eq!(cost_curves.len(), 3);
    }
}
