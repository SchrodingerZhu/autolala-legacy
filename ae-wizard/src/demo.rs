use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context as _, Result, anyhow, bail};
use serde::{Deserialize, Serialize};

use crate::cancel::CancelHandle;
use crate::types::{CurvePoint, CurveSeries, DerivationStage, DerivationWalkthrough, EnvInfo};

/// Representative cache capacities queried in Stage 5 (in KiB).
const QUERY_CAPACITIES_KIB: &[u64] = &[4, 16, 32, 64, 256];

/// Maximum number of turning-point rows printed in Stage 4's table.
const MAX_TURNING_POINT_ROWS: usize = 20;

/// Maximum number of curve points emitted per series for terminal plotting.
const MAX_PLOT_POINTS: usize = 200;

/// Metadata for a built-in demonstration kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DemoKernel {
    pub id: &'static str,
    pub label: &'static str,
    pub suite: &'static str,
    pub description: &'static str,
    pub rel_path: &'static str,
}

const DEMO_KERNELS: &[DemoKernel] = &[
    DemoKernel {
        id: "vector_outer_product",
        label: "Vector Outer Product (i,j->ij)",
        suite: "einsum",
        description: "Tiny 64x64 Einsum outer-product nest (~0.1s) — ideal first walkthrough showing 528-block footprint & cyclic wraparound RIs.",
        rel_path: "new-data/kernels/einsum/vector_outer_product.mlir",
    },
    DemoKernel {
        id: "mahalanobis_distance_pattern",
        label: "Mahalanobis Distance (i,ij,j->)",
        suite: "einsum",
        description: "64x64 bilinear form with scalar accumulation (~0.5s) — contrasts hot scalar reuse against streaming matrix rows.",
        rel_path: "new-data/kernels/einsum/mahalanobis_distance_pattern.mlir",
    },
    DemoKernel {
        id: "gemm",
        label: "GEMM (200x220x240)",
        suite: "polybench",
        description: "Classic PolyBench matrix multiplication (~1.0s) — rich multi-cliff MRC & parametric Barvinok pieces.",
        rel_path: "analyzer/misc/polybench/const/const_gemm.mlir",
    },
    DemoKernel {
        id: "atax",
        label: "ATAX (390x410)",
        suite: "polybench",
        description: "Matrix transpose & vector multiplication (~2.2s) — sharp capacity cliff between 4 KiB and 16 KiB.",
        rel_path: "analyzer/misc/polybench/const/const_atax.mlir",
    },
    DemoKernel {
        id: "bicg",
        label: "BiCG (410x390)",
        suite: "polybench",
        description: "BiCG sub-kernel (~1.7s) — dual matrix-vector reuse patterns with a crisp 4 KiB -> 16 KiB miss-ratio drop.",
        rel_path: "analyzer/misc/polybench/const/const_bicg.mlir",
    },
];

/// Returns the 5 curated fast, pedagogically illustrative kernels shipped in the repo.
pub fn available_demo_kernels() -> &'static [DemoKernel] {
    DEMO_KERNELS
}

/// Mirror of `analyzer`'s `--dump-steps` JSON schema.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RiEntry {
    pub value: String,
    pub count: String,
    pub probability: Option<f64>,
    pub numeric_ri: Option<f64>,
}

/// Optional symbolic quasi-polynomial piece captured from Barvinok before instantiation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SymbolicRiPiece {
    pub value: String,
    pub count: String,
    pub symbol_range: String,
    pub portion: String,
}

/// RI-sum invariance diagnostic produced by `analyzer --dump-steps`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RiSumCheck {
    pub weighted_ri_sum: Option<f64>,
    pub total_accesses: Option<f64>,
    pub note: String,
}

/// Complete intermediate derivation dump produced by `analyzer --dump-steps <PATH>`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DerivationDump {
    pub input_mlir: String,
    pub extracted_tree: String,
    pub timestamp_space_raw: String,
    pub timestamp_space_final: String,
    pub access_map: String,
    pub infinite_repeat: bool,
    pub block_size: usize,
    pub associativity: usize,
    pub total_count: String,
    pub ri_entries: Vec<RiEntry>,
    #[serde(default)]
    pub total_ri_entries: usize,
    #[serde(default)]
    pub symbolic_ri_pieces: Vec<SymbolicRiPiece>,
    pub ri_sum_invariance: RiSumCheck,
    pub mrc_points: Vec<(f64, f64)>,
    pub assoc_mrc_points: Vec<(f64, f64)>,
    pub phase_timings_ms: Vec<(String, f64)>,
}

/// Query result at one representative cache capacity in Stage 5.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MrcQueryResult {
    pub cache_kib: u64,
    pub cache_bytes: u64,
    pub fa_miss_ratio: f64,
    pub fa_misses: Option<f64>,
    pub assoc_miss_ratio: Option<f64>,
    pub query_latency_ms: f64,
    pub used_mrc_binary: bool,
    pub cachegrind_ref_mr: Option<f64>,
}

/// Parses a `DerivationDump` JSON string produced by `analyzer --dump-steps`.
pub fn parse_derivation_dump(json_str: &str) -> Result<DerivationDump> {
    let mut dump: DerivationDump =
        serde_json::from_str(json_str).context("failed to parse analyzer --dump-steps JSON")?;
    if dump.total_ri_entries == 0 {
        dump.total_ri_entries = dump.ri_entries.len();
    }
    Ok(dump)
}

/// RAII temp directory cleaned up automatically when the demo run exits.
struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn create(base: &Path) -> Result<Self> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir = base.join(format!("autolala-demo-{}-{nanos}", std::process::id()));
        std::fs::create_dir_all(&dir)
            .with_context(|| format!("failed to create demo temp dir {}", dir.display()))?;
        Ok(Self { path: dir })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// Resolves a workspace tool binary (`analyzer`, `mrc`, ...) from `EnvInfo`, repo `target/`, or `PATH`.
fn resolve_binary(env: &EnvInfo, name: &str) -> Option<PathBuf> {
    if let Some(tool) = env.find_tool(name)
        && tool.available
        && let Some(p) = &tool.path
        && p.exists()
    {
        return Some(p.clone());
    }
    for rel in [
        format!("target/release/{name}"),
        format!("target/debug/{name}"),
    ] {
        let candidate = env.repo_root.join(rel);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

/// Resolves a built-in kernel id (or direct file path) into `(name, abs_path, optional_suite)`.
fn resolve_kernel(env: &EnvInfo, kernel_id: &str) -> Result<(String, PathBuf, Option<&'static str>)> {
    let trimmed = kernel_id.trim();
    let lower = trimmed.to_ascii_lowercase();
    let stripped = lower.strip_prefix("const_").unwrap_or(&lower);

    for k in DEMO_KERNELS {
        if k.id.eq_ignore_ascii_case(trimmed) || k.id.eq_ignore_ascii_case(stripped) {
            let path = env.repo_root.join(k.rel_path);
            if !path.is_file() {
                bail!(
                    "demo kernel `{}` expected at {} but file was not found",
                    k.id,
                    path.display()
                );
            }
            return Ok((k.id.to_string(), path, Some(k.suite)));
        }
    }

    let direct = PathBuf::from(trimmed);
    let candidate = if direct.is_file() {
        Some(direct)
    } else {
        let joined = env.repo_root.join(trimmed);
        if joined.is_file() { Some(joined) } else { None }
    };

    if let Some(path) = candidate {
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("custom_kernel")
            .trim_start_matches("const_")
            .to_string();
        return Ok((stem, path, None));
    }

    let ids: Vec<&str> = DEMO_KERNELS.iter().map(|k| k.id).collect();
    bail!(
        "unknown demo kernel `{kernel_id}`; choose one of [{}] or pass an existing .mlir file path",
        ids.join(", ")
    );
}

/// Right-continuous step lookup matching `denning::MissRatioCurve::miss_ratio_at`.
pub fn step_lookup(points: &[(f64, f64)], cache_lines: f64) -> f64 {
    if points.is_empty() {
        return 1.0;
    }
    let idx = points.partition_point(|&(tp, _)| tp <= cache_lines);
    match idx.checked_sub(1) {
        Some(i) => points[i].1.clamp(0.0, 1.0),
        None => 1.0,
    }
}

/// Parses a single stdout CSV line from `mrc`: `<file>,<misses>,<total>,<miss_ratio>,<cache_bytes>`.
pub fn parse_mrc_stdout(stdout: &str) -> Option<(f64, f64, f64)> {
    let line = stdout.lines().find(|l| !l.trim().is_empty())?;
    let parts: Vec<&str> = line.trim().split(',').collect();
    if parts.len() < 5 {
        return None;
    }
    let misses: f64 = parts[1].trim().parse().ok()?;
    let total: f64 = parts[2].trim().parse().ok()?;
    let ratio: f64 = parts[3].trim().parse().ok()?;
    if !ratio.is_finite() || !total.is_finite() || total <= 0.0 {
        return None;
    }
    Some((misses.max(0.0), total, ratio.clamp(0.0, 1.0)))
}

/// Runs `mrc` on a JSON MRC file at one `(cache_bytes, block_bytes)` query point.
fn query_mrc_binary(
    mrc_bin: &Path,
    json_path: &Path,
    cache_bytes: u64,
    block_bytes: u64,
    cancel: &CancelHandle,
) -> Option<(f64, f64, f64, f64)> {
    let started = Instant::now();
    let mut cmd = Command::new(mrc_bin);
    cmd.arg("-i")
        .arg(json_path)
        .arg("-c")
        .arg(cache_bytes.to_string())
        .arg("-b")
        .arg(block_bytes.to_string());
    let output = cancel.run_output(&mut cmd, "demo mrc").ok()?;
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8(output.stdout).ok()?;
    let (misses, total, ratio) = parse_mrc_stdout(&stdout)?;
    Some((misses, total, ratio, elapsed_ms))
}

/// Cachegrind reference rows loaded from `new-data/cachegrind/*.csv`.
#[derive(Debug, Default)]
struct CachegrindRef {
    by_bytes: HashMap<u64, f64>,
    curve_kib: Vec<(f64, f64)>,
}

fn load_cachegrind_csv(path: &Path, kernel_name: &str, suite: Option<&str>) -> Option<CachegrindRef> {
    if !path.is_file() {
        return None;
    }
    let mut reader = csv::Reader::from_path(path).ok()?;
    let mut result = CachegrindRef::default();

    for record in reader.records().flatten() {
        if record.len() < 5 {
            continue;
        }
        let row_suite = record[0].trim();
        let row_kernel = record[1].trim();
        if row_kernel != kernel_name {
            continue;
        }
        if let Some(s) = suite
            && row_suite != s
        {
            continue;
        }
        let Ok(cache_bytes) = record[2].trim().parse::<u64>() else {
            continue;
        };
        let Ok(misses) = record[3].trim().parse::<f64>() else {
            continue;
        };
        let Ok(total) = record[4].trim().parse::<f64>() else {
            continue;
        };
        if total > 0.0 {
            let mr = (misses / total).clamp(0.0, 1.0);
            result.by_bytes.insert(cache_bytes, mr);
            result.curve_kib.push((cache_bytes as f64 / 1024.0, mr));
        }
    }

    if result.by_bytes.is_empty() {
        None
    } else {
        result
            .curve_kib
            .sort_by(|a, b| a.0.total_cmp(&b.0));
        Some(result)
    }
}

fn load_cachegrind_reference(
    repo_root: &Path,
    kernel_name: &str,
    suite: Option<&str>,
) -> CachegrindRef {
    let cg_dir = repo_root.join("new-data/cachegrind");
    let candidates: Vec<PathBuf> = match suite {
        Some(s) => vec![cg_dir.join(format!("{s}.csv"))],
        None => vec![cg_dir.join("einsum.csv"), cg_dir.join("polybench.csv")],
    };
    for path in candidates {
        if let Some(found) = load_cachegrind_csv(&path, kernel_name, suite) {
            return found;
        }
    }
    CachegrindRef::default()
}

/// Runs the live AutoLALA derivation pipeline on `kernel_id`, collects intermediate artifacts
/// via `analyzer --dump-steps`, queries `mrc` at 4/16/32/64/256 KiB, and constructs a 5-stage
/// `DerivationWalkthrough`.
pub fn run_derivation_demo(
    env: &EnvInfo,
    kernel_id: &str,
    infinite_repeat: bool,
    associativity: usize,
    block_size: usize,
) -> Result<DerivationWalkthrough> {
    let cancel = CancelHandle::new();
    run_derivation_demo_cancellable(env, kernel_id, infinite_repeat, associativity, block_size, &cancel)
}

/// Cancellable variant of [`run_derivation_demo`] that kills child process groups immediately
/// when `cancel` is triggered from the TUI.
pub fn run_derivation_demo_cancellable(
    env: &EnvInfo,
    kernel_id: &str,
    infinite_repeat: bool,
    associativity: usize,
    block_size: usize,
    cancel: &CancelHandle,
) -> Result<DerivationWalkthrough> {
    let assoc = associativity.max(1);
    let block_size = block_size.max(1);
    let block_bytes = (block_size as u64) * 8;

    let (kernel_name, kernel_path, suite) = resolve_kernel(env, kernel_id)?;
    let analyzer_bin = resolve_binary(env, "analyzer").ok_or_else(|| {
        anyhow!(
            "`analyzer` binary not found in EnvInfo, target/{{release,debug}}, or PATH; build it with `cargo build --release --bin analyzer --bin mrc`"
        )
    })?;
    let mrc_bin = resolve_binary(env, "mrc");

    let tmp_root = if env.work_dir.as_os_str().is_empty() {
        std::env::temp_dir()
    } else {
        env.work_dir.clone()
    };
    let tmp = TempDirGuard::create(&tmp_root)?;
    let json_out = tmp.path().join("mrc.json");
    let dump_out = tmp.path().join("steps.json");

    let mut cmd = Command::new(&analyzer_bin);
    cmd.env("SYMBOLICA_HIDE_BANNER", "1")
        .env("ANALYZER_SERIAL_RELATION", "1")
        .arg("-i")
        .arg(&kernel_path)
        .arg("--json")
        .arg("-o")
        .arg(&json_out)
        .arg("--dump-steps")
        .arg(&dump_out);
    if assoc > 1 {
        cmd.arg("-A").arg(assoc.to_string());
    }
    cmd.arg("barvinok")
        .arg("--block-size")
        .arg(block_size.to_string())
        .arg("--barvinok-arg=--approximation-method=scale");
    if infinite_repeat {
        cmd.arg("--infinite-repeat");
    }

    let output = cancel.run_output(&mut cmd, &format!("demo analyzer {kernel_name}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        bail!(
            "analyzer failed ({}) on {}:\nstderr: {}\nstdout: {}",
            output.status,
            kernel_path.display(),
            stderr.trim(),
            stdout.trim()
        );
    }

    let dump_text = std::fs::read_to_string(&dump_out)
        .with_context(|| format!("failed to read derivation dump {}", dump_out.display()))?;
    let dump = parse_derivation_dump(&dump_text)?;

    // If associativity > 1 and `mrc` is available, write a lightweight JSON with the
    // Smith-converted curve so `mrc` can query it directly too.
    let assoc_json_path = if assoc > 1 && !dump.assoc_mrc_points.is_empty() && mrc_bin.is_some() {
        let assoc_path = tmp.path().join("assoc.json");
        let tp: Vec<f64> = dump.assoc_mrc_points.iter().map(|&(x, _)| x).collect();
        let mr: Vec<f64> = dump.assoc_mrc_points.iter().map(|&(_, y)| y).collect();
        let payload = serde_json::json!({
            "total_count": dump.total_count,
            "miss_ratio_curve": {
                "turning_points": tp,
                "miss_ratio": mr,
            }
        });
        if std::fs::write(&assoc_path, payload.to_string()).is_ok() {
            Some(assoc_path)
        } else {
            None
        }
    } else {
        None
    };

    let cg_ref = load_cachegrind_reference(&env.repo_root, &kernel_name, suite);
    let total_accesses = dump.ri_sum_invariance.total_accesses;

    let mut queries = Vec::with_capacity(QUERY_CAPACITIES_KIB.len());
    for &cap_kib in QUERY_CAPACITIES_KIB {
        if cancel.is_canceled() {
            return Err(crate::cancel::CanceledError(format!("demo {kernel_name}")).into());
        }
        let cache_bytes = cap_kib * 1024;
        let cache_lines = cache_bytes as f64 / block_bytes as f64;

        // Right-continuous step lookup is exact for the Denning step MRC; we also run the
        // standalone `mrc` binary to measure genuine CLI query latency.
        let step_fa = step_lookup(&dump.mrc_points, cache_lines);
        let (fa_mr, fa_misses, query_latency_ms, used_mrc_binary) = match mrc_bin.as_deref() {
            Some(bin) if json_out.is_file() => {
                if let Some((_misses, total, _ratio, ms)) =
                    query_mrc_binary(bin, &json_out, cache_bytes, block_bytes, cancel)
                {
                    (step_fa, Some((step_fa * total).round()), ms, true)
                } else {
                    let t0 = Instant::now();
                    let val = step_lookup(&dump.mrc_points, cache_lines);
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    (val, total_accesses.map(|n| (val * n).round()), ms, false)
                }
            }
            _ => {
                let t0 = Instant::now();
                let val = step_lookup(&dump.mrc_points, cache_lines);
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                (val, total_accesses.map(|n| (val * n).round()), ms, false)
            }
        };

        let assoc_mr = if assoc > 1 && !dump.assoc_mrc_points.is_empty() {
            let queried = match (mrc_bin.as_deref(), assoc_json_path.as_deref()) {
                (Some(bin), Some(path)) => {
                    query_mrc_binary(bin, path, cache_bytes, block_bytes, cancel)
                        .map(|(_, _, r, _)| r)
                }
                _ => None,
            };
            Some(queried.unwrap_or_else(|| step_lookup(&dump.assoc_mrc_points, cache_lines)))
        } else {
            None
        };

        queries.push(MrcQueryResult {
            cache_kib: cap_kib,
            cache_bytes,
            fa_miss_ratio: fa_mr,
            fa_misses,
            assoc_miss_ratio: assoc_mr,
            query_latency_ms,
            used_mrc_binary,
            cachegrind_ref_mr: cg_ref.by_bytes.get(&cache_bytes).copied(),
        });
    }

    Ok(build_walkthrough(
        &dump,
        &kernel_name,
        kernel_path,
        suite,
        &queries,
        &cg_ref.curve_kib,
    ))
}

fn find_phase_ms(timings: &[(String, f64)], needle: &str) -> Option<f64> {
    timings
        .iter()
        .find(|(name, _)| name.to_ascii_lowercase().contains(needle))
        .map(|(_, ms)| *ms)
}

fn downsample_points(points: Vec<CurvePoint>, max_pts: usize) -> Vec<CurvePoint> {
    if points.len() <= max_pts || max_pts < 2 {
        return points;
    }
    let last = points.len() - 1;
    let mut out = Vec::with_capacity(max_pts);
    for i in 0..max_pts {
        let idx = (i * last) / (max_pts - 1);
        out.push(points[idx]);
    }
    out
}

/// Expands `(turning_point_lines, miss_ratio)` pairs into a right-continuous step curve in KiB.
fn build_fa_curve_series(mrc_points: &[(f64, f64)], block_bytes: u64) -> Option<CurveSeries> {
    if mrc_points.is_empty() {
        return None;
    }
    let lines_to_kib = |lines: f64| lines * (block_bytes as f64) / 1024.0;
    let mut pts = Vec::with_capacity(mrc_points.len() * 2 + 1);
    for (idx, &(lines, mr)) in mrc_points.iter().enumerate() {
        let x = lines_to_kib(lines);
        let y = mr.clamp(0.0, 1.0);
        if idx > 0 {
            let prev_y = mrc_points[idx - 1].1.clamp(0.0, 1.0);
            if x > pts.last().map_or(-1.0, |p: &CurvePoint| p.x) {
                pts.push(CurvePoint { x, y: prev_y });
            }
        }
        pts.push(CurvePoint { x, y });
    }
    if let Some(last) = pts.last().copied() {
        let tail_x = (last.x * 1.15).max(last.x + 1.0);
        pts.push(CurvePoint {
            x: tail_x,
            y: last.y,
        });
    }
    Some(CurveSeries {
        name: "AutoLALA FA MRC".to_string(),
        points: downsample_points(pts, MAX_PLOT_POINTS),
        dashed: false,
    })
}

fn build_assoc_curve_series(
    assoc_points: &[(f64, f64)],
    associativity: usize,
    block_bytes: u64,
) -> Option<CurveSeries> {
    if associativity <= 1 || assoc_points.is_empty() {
        return None;
    }
    let pts: Vec<CurvePoint> = assoc_points
        .iter()
        .map(|&(lines, mr)| CurvePoint {
            x: lines * (block_bytes as f64) / 1024.0,
            y: mr.clamp(0.0, 1.0),
        })
        .collect();
    Some(CurveSeries {
        name: format!("AutoLALA {associativity}-way MRC"),
        points: downsample_points(pts, MAX_PLOT_POINTS),
        dashed: false,
    })
}

fn build_cg_curve_series(cg_curve: &[(f64, f64)], max_kib_hint: f64) -> Option<CurveSeries> {
    if cg_curve.is_empty() {
        return None;
    }
    let cap = (max_kib_hint * 1.25).max(256.0);
    let pts: Vec<CurvePoint> = cg_curve
        .iter()
        .copied()
        .filter(|&(kib, _)| kib <= cap)
        .map(|(x, y)| CurvePoint {
            x,
            y: y.clamp(0.0, 1.0),
        })
        .collect();
    if pts.is_empty() {
        return None;
    }
    Some(CurveSeries {
        name: "Cachegrind Ref (FA)".to_string(),
        points: downsample_points(pts, MAX_PLOT_POINTS),
        dashed: true,
    })
}

fn format_pct(ratio: f64) -> String {
    format!("{:.2}%", ratio * 100.0)
}

fn format_latency(ms: f64) -> String {
    if ms < 0.01 {
        format!("{:.1} us", ms * 1000.0)
    } else if ms < 1.0 {
        format!("{:.3} ms", ms)
    } else {
        format!("{:.2} ms", ms)
    }
}

/// Constructs the 5-stage `DerivationWalkthrough` from a parsed `DerivationDump`,
/// query measurements, and optional Cachegrind reference points.
pub fn build_walkthrough(
    dump: &DerivationDump,
    kernel_name: &str,
    kernel_path: PathBuf,
    suite: Option<&str>,
    queries: &[MrcQueryResult],
    cg_curve: &[(f64, f64)],
) -> DerivationWalkthrough {
    let block_bytes = (dump.block_size.max(1) as u64) * 8;
    let total_ri_entries = dump.total_ri_entries.max(dump.ri_entries.len());

    // --- Stage 1: Affine MLIR Input & Loop Tree ---
    let mlir_lines = dump.input_mlir.lines().count();
    let loop_count = dump.input_mlir.matches("affine.for").count();
    let load_count = dump.input_mlir.matches("affine.load").count();
    let store_count = dump.input_mlir.matches("affine.store").count();
    let mode_desc = if dump.infinite_repeat {
        "Steady-state (--infinite-repeat: S x [0, 2))"
    } else {
        "Single-run (no --infinite-repeat: cold misses have RI = inf)"
    };
    let assoc_desc = if dump.associativity <= 1 {
        "Fully associative (FA)".to_string()
    } else {
        format!("{}-way set-associative (Smith incomplete-beta)", dump.associativity)
    };
    let stage1_detail = format!(
        "Kernel: {} [{}] | {} lines ({} loops, {} loads, {} stores)\n\
         Config: block_size={} elems ({} B/line f64) | {} | {}\n\n\
         === Input Affine MLIR ({}) ===\n{}\n\n\
         === Extracted Raffine Loop Tree ===\n{}",
        kernel_name,
        suite.unwrap_or("custom"),
        mlir_lines,
        loop_count,
        load_count,
        store_count,
        dump.block_size,
        block_bytes,
        mode_desc,
        assoc_desc,
        kernel_path.display(),
        dump.input_mlir.trim_end(),
        dump.extracted_tree.trim_end(),
    );
    let stage1 = DerivationStage {
        step_number: 1,
        title: "Affine MLIR Input & Loop Tree".to_string(),
        summary: format!(
            "Raffine parses the affine MLIR loop nest ({loop_count} affine.for loops, {load_count} loads, {store_count} stores) into a structured loop tree ready for polyhedral lowering."
        ),
        detail_text: stage1_detail,
        table_headers: Vec::new(),
        table_rows: Vec::new(),
        curve_series: Vec::new(),
        elapsed_ms: find_phase_ms(&dump.phase_timings_ms, "mlir"),
    };

    // --- Stage 2: Polyhedral Timestamp Space & Access Map (ISL) ---
    let mut stage2_detail = String::new();
    let _ = writeln!(
        stage2_detail,
        "Immediate predecessor relation: pred(t) = lexmax {{ t' in S : A(t') = A(t) and t' <_lex t }}\n"
    );
    let _ = writeln!(stage2_detail, "=== Raw Timestamp Space S ===");
    let _ = writeln!(stage2_detail, "{}\n", dump.timestamp_space_raw.trim());
    if dump.infinite_repeat {
        let _ = writeln!(
            stage2_detail,
            "=== Infinite-Repeat Timestamp Space S x [0, 2) ==="
        );
        let _ = writeln!(
            stage2_detail,
            "(Prepending leading dim i0 in {{0, 1}} materializes two periods; copy 0 warms the cache and copy 1 observes steady-state cyclic reuses.)"
        );
        let _ = writeln!(stage2_detail, "{}\n", dump.timestamp_space_final.trim());
    } else {
        let _ = writeln!(
            stage2_detail,
            "=== Final Named Timestamp Space S (Single-Run) ==="
        );
        let _ = writeln!(
            stage2_detail,
            "(Single-run mode: no period doubling; first touch of each block has RI = inf.)"
        );
        let _ = writeln!(stage2_detail, "{}\n", dump.timestamp_space_final.trim());
    }
    let _ = writeln!(
        stage2_detail,
        "=== Block-Aligned Access Map A (block_size = {} elems, floor(idx / {})) ===",
        dump.block_size, dump.block_size
    );
    let _ = write!(stage2_detail, "{}", dump.access_map.trim());

    let stage2 = DerivationStage {
        step_number: 2,
        title: "Polyhedral Timestamp Space & Access Map (ISL)".to_string(),
        summary: if dump.infinite_repeat {
            "ISL encodes program order as polyhedron S, doubles it to S x [0, 2) for steady-state wraparound reuses, and maps timestamps to block-aligned addresses floor(idx / B).".to_string()
        } else {
            "ISL encodes program order as integer polyhedron S and maps each timestamp to its block-aligned address floor(idx / B).".to_string()
        },
        detail_text: stage2_detail,
        table_headers: Vec::new(),
        table_rows: Vec::new(),
        curve_series: Vec::new(),
        elapsed_ms: find_phase_ms(&dump.phase_timings_ms, "isl"),
    };

    // --- Stage 3: Symbolic Reuse Intervals (Two-Pass Barvinok) ---
    let mut stage3_detail = String::new();
    let _ = writeln!(stage3_detail, "Total Accesses (N): {}", dump.total_count);
    let _ = writeln!(
        stage3_detail,
        "RI-Sum Invariance:  {}",
        dump.ri_sum_invariance.note
    );
    if total_ri_entries > dump.ri_entries.len() {
        let _ = writeln!(
            stage3_detail,
            "Showing {} of {} distinct RI values (largest-mass entries + footprint boundary, sorted by RI).",
            dump.ri_entries.len(),
            total_ri_entries
        );
    }
    if !dump.symbolic_ri_pieces.is_empty() {
        let _ = writeln!(
            stage3_detail,
            "\n=== Raw Symbolic Barvinok Pieces ({} pieces before instantiation) ===",
            dump.symbolic_ri_pieces.len()
        );
        for (idx, piece) in dump.symbolic_ri_pieces.iter().take(12).enumerate() {
            if piece.symbol_range.is_empty() {
                let _ = writeln!(
                    stage3_detail,
                    "  [{:2}] RI = {:24}  count = {:10}  portion = {}",
                    idx + 1,
                    piece.value,
                    piece.count,
                    piece.portion
                );
            } else {
                let _ = writeln!(
                    stage3_detail,
                    "  [{:2}] RI = {:24}  count = {:10}  portion = {}  [where {}]",
                    idx + 1,
                    piece.value,
                    piece.count,
                    piece.portion,
                    piece.symbol_range
                );
            }
        }
        if dump.symbolic_ri_pieces.len() > 12 {
            let _ = writeln!(
                stage3_detail,
                "  ... ({} more symbolic pieces omitted)",
                dump.symbolic_ri_pieces.len() - 12
            );
        }
    }

    let mut ri_rows = Vec::with_capacity(dump.ri_entries.len() + 1);
    let mut cum_prob = 0.0_f64;
    for entry in &dump.ri_entries {
        let prob_str = match entry.probability {
            Some(p) => {
                cum_prob += p;
                format!("{:.6} ({})", p, format_pct(p))
            }
            None => "symbolic".to_string(),
        };
        let cum_str = if entry.probability.is_some() {
            format_pct(cum_prob.clamp(0.0, 1.0))
        } else {
            "-".to_string()
        };
        ri_rows.push(vec![
            entry.value.clone(),
            entry.count.clone(),
            prob_str,
            cum_str,
        ]);
    }
    if !dump.infinite_repeat && dump.ri_entries.len() == total_ri_entries {
        let cold_prob = (1.0 - cum_prob).max(0.0);
        if cold_prob > 1e-9 {
            let cold_cnt = match dump.ri_sum_invariance.total_accesses {
                Some(n) => format!("{}", (cold_prob * n).round() as u64),
                None => "-".to_string(),
            };
            ri_rows.push(vec![
                "inf (compulsory)".to_string(),
                cold_cnt,
                format!("{:.6} ({})", cold_prob, format_pct(cold_prob)),
                "100.00%".to_string(),
            ]);
        }
    }

    let stage3 = DerivationStage {
        step_number: 3,
        title: "Symbolic Reuse Intervals (Two-Pass Barvinok)".to_string(),
        summary: format!(
            "Pass 1 counts each reuse window |{{t' : pred(t) < t' <= t}}| via Barvinok Ehrhart quasi-polynomials; Pass 2 slices identical RI expressions and counts each piece's cardinality ({total_ri_entries} distinct RIs over N = {} accesses).",
            dump.total_count
        ),
        detail_text: stage3_detail.trim_end().to_string(),
        table_headers: vec![
            "RI (accesses)".to_string(),
            "Count".to_string(),
            "P(RI=r)".to_string(),
            "Cumul. P".to_string(),
        ],
        table_rows: ri_rows,
        curve_series: Vec::new(),
        elapsed_ms: find_phase_ms(&dump.phase_timings_ms, "barvinok"),
    };

    // --- Stage 4: Denning Recursion (RI -> Working Set & MRC) ---
    let footprint_lines = dump.mrc_points.last().map(|&(tp, _)| tp).unwrap_or(0.0);
    let footprint_kib = footprint_lines * (block_bytes as f64) / 1024.0;
    let compulsory_floor = dump
        .ri_sum_invariance
        .total_accesses
        .filter(|&n| n > 0.0)
        .map(|n| footprint_lines / n);

    let mut stage4_detail = String::new();
    let _ = writeln!(stage4_detail, "Denning / Footprint Recursion Equations:");
    let _ = writeln!(stage4_detail, "  m(x) = P(RI > x) = 1 - sum_{{r <= x}} P(RI = r)    [miss ratio at window x]");
    let _ = writeln!(stage4_detail, "  s(x) = sum_{{k = 0}}^{{x - 1}} m(k)                  [working-set size in cache lines]");
    let _ = writeln!(
        stage4_detail,
        "\nTurning points derived: {}   |   Working-set footprint: {:.2} lines ({:.2} KiB at {block_bytes} B/line)",
        dump.mrc_points.len(),
        footprint_lines,
        footprint_kib
    );
    if let Some(floor) = compulsory_floor {
        let _ = writeln!(
            stage4_detail,
            "Single-run compulsory floor (footprint / N): {:.6} ({})",
            floor,
            format_pct(floor)
        );
    }

    let tp_indices: Vec<usize> = if dump.mrc_points.len() <= MAX_TURNING_POINT_ROWS {
        (0..dump.mrc_points.len()).collect()
    } else {
        let last = dump.mrc_points.len() - 1;
        let mut idxs: Vec<usize> = (0..MAX_TURNING_POINT_ROWS)
            .map(|i| (i * last) / (MAX_TURNING_POINT_ROWS - 1))
            .collect();
        idxs.dedup();
        idxs
    };
    let tp_rows: Vec<Vec<String>> = tp_indices
        .into_iter()
        .map(|idx| {
            let (lines, mr) = dump.mrc_points[idx];
            let kib = lines * (block_bytes as f64) / 1024.0;
            vec![
                format!("#{}", idx + 1),
                format!("{lines:.2}"),
                format!("{kib:.3} KiB"),
                format_pct(mr),
            ]
        })
        .collect();

    let mut curves = Vec::new();
    if let Some(fa_series) = build_fa_curve_series(&dump.mrc_points, block_bytes) {
        curves.push(fa_series);
    }
    if let Some(assoc_series) =
        build_assoc_curve_series(&dump.assoc_mrc_points, dump.associativity, block_bytes)
    {
        curves.push(assoc_series);
    }
    if let Some(cg_series) = build_cg_curve_series(cg_curve, footprint_kib) {
        curves.push(cg_series);
    }

    let stage4 = DerivationStage {
        step_number: 4,
        title: "Denning Recursion (RI -> Working Set & MRC)".to_string(),
        summary: format!(
            "Denning recursion integrates tail miss probability m(x) = P(RI > x) into working-set size s(x) = sum m(k), producing {} exact MRC turning points up to {:.2} KiB.",
            dump.mrc_points.len(),
            footprint_kib
        ),
        detail_text: stage4_detail.trim_end().to_string(),
        table_headers: vec![
            "#".to_string(),
            "Lines".to_string(),
            "Size (KiB)".to_string(),
            "FA MR".to_string(),
        ],
        table_rows: tp_rows,
        curve_series: curves.clone(),
        elapsed_ms: find_phase_ms(&dump.phase_timings_ms, "denning"),
    };

    // --- Stage 5: Associativity & Instant `mrc` Queries ---
    let total_derivation_ms: f64 = dump.phase_timings_ms.iter().map(|(_, ms)| *ms).sum();
    let avg_query_ms = if queries.is_empty() {
        0.0
    } else {
        queries.iter().map(|q| q.query_latency_ms).sum::<f64>() / queries.len() as f64
    };
    let used_mrc = queries.iter().any(|q| q.used_mrc_binary);

    let mut stage5_detail = String::new();
    if dump.associativity > 1 {
        let _ = writeln!(
            stage5_detail,
            "Smith Set-Associativity Conversion (A = {}-way):",
            dump.associativity
        );
        let _ = writeln!(
            stage5_detail,
            "  P[hit | r, S = C/A] = P[Binom(r, 1/S) <= A - 1] = I_{{1 - 1/S}}(r - A + 1, A)"
        );
        let _ = writeln!(
            stage5_detail,
            "  Converted {} FA turning points -> {} geometric-grid {}-way points.",
            dump.mrc_points.len(),
            dump.assoc_mrc_points.len(),
            dump.associativity
        );
    } else {
        let _ = writeln!(
            stage5_detail,
            "Fully-associative baseline (A = 1). Re-run with `--assoc 12` to apply Smith's regularized incomplete-beta transform and compare FA vs 12-way conflict misses."
        );
    }
    let _ = writeln!(
        stage5_detail,
        "\nQuery Engine: {} (avg latency {} per capacity vs {:.2} ms one-time derivation)",
        if used_mrc {
            "`mrc` CLI binary (O(log K) spline lookup)"
        } else {
            "in-memory Denning step lookup (`mrc` binary not found)"
        },
        format_latency(avg_query_ms),
        total_derivation_ms
    );
    if dump.infinite_repeat {
        let _ = writeln!(
            stage5_detail,
            "Note on Cachegrind reference: Cachegrind simulates a single cold-start execution (retaining the compulsory floor M/N past the footprint), whereas `--infinite-repeat` models steady-state repeated execution (dropping toward 0% past {:.2} KiB).",
            footprint_kib
        );
    }
    if !dump.phase_timings_ms.is_empty() {
        let _ = writeln!(stage5_detail, "\n=== Measured Phase Timings ===");
        for (phase, ms) in &dump.phase_timings_ms {
            let _ = writeln!(stage5_detail, "  {phase:<36} {:>9.3} ms", ms);
        }
        let _ = writeln!(
            stage5_detail,
            "  {:<36} {:>9.3} ms",
            "Total derivation", total_derivation_ms
        );
    }

    let (stage5_headers, stage5_rows) = if dump.associativity > 1 {
        let headers = vec![
            "Size".to_string(),
            "FA MR".to_string(),
            format!("{}w MR", dump.associativity),
            "Query".to_string(),
            "CG Ref".to_string(),
            "Diff".to_string(),
        ];
        let rows = queries
            .iter()
            .map(|q| {
                let assoc_str = q
                    .assoc_miss_ratio
                    .map(format_pct)
                    .unwrap_or_else(|| "-".to_string());
                let (cg_str, delta_str) = match q.cachegrind_ref_mr {
                    Some(cg) => (
                        format_pct(cg),
                        format!("{:+.2}pp", (q.fa_miss_ratio - cg) * 100.0),
                    ),
                    None => ("n/a".to_string(), "-".to_string()),
                };
                vec![
                    format!("{} KiB", q.cache_kib),
                    format_pct(q.fa_miss_ratio),
                    assoc_str,
                    format_latency(q.query_latency_ms),
                    cg_str,
                    delta_str,
                ]
            })
            .collect();
        (headers, rows)
    } else {
        let headers = vec![
            "Size".to_string(),
            "Pred MR".to_string(),
            "Misses".to_string(),
            "Query".to_string(),
            "CG Ref".to_string(),
            "Diff".to_string(),
        ];
        let rows = queries
            .iter()
            .map(|q| {
                let misses_str = q
                    .fa_misses
                    .map(|m| format!("{:.0}", m))
                    .unwrap_or_else(|| "-".to_string());
                let (cg_str, delta_str) = match q.cachegrind_ref_mr {
                    Some(cg) => (
                        format_pct(cg),
                        format!("{:+.2}pp", (q.fa_miss_ratio - cg) * 100.0),
                    ),
                    None => ("n/a".to_string(), "-".to_string()),
                };
                vec![
                    format!("{} KiB", q.cache_kib),
                    format_pct(q.fa_miss_ratio),
                    misses_str,
                    format_latency(q.query_latency_ms),
                    cg_str,
                    delta_str,
                ]
            })
            .collect();
        (headers, rows)
    };

    let stage5_elapsed = if dump.associativity > 1 {
        find_phase_ms(&dump.phase_timings_ms, "associativity")
    } else if !queries.is_empty() {
        Some(avg_query_ms)
    } else {
        Some(0.0)
    };

    let stage5 = DerivationStage {
        step_number: 5,
        title: "Associativity & Instant `mrc` Queries".to_string(),
        summary: if dump.associativity > 1 {
            format!(
                "Applies Smith's {}-way incomplete-beta transform and queries 4/16/32/64/256 KiB in {} avg per capacity alongside Cachegrind reference data.",
                dump.associativity,
                format_latency(avg_query_ms)
            )
        } else {
            format!(
                "Queries the derived MRC across 4/16/32/64/256 KiB in {} avg per capacity and compares directly against Cachegrind simulation.",
                format_latency(avg_query_ms)
            )
        },
        detail_text: stage5_detail.trim_end().to_string(),
        table_headers: stage5_headers,
        table_rows: stage5_rows,
        curve_series: curves,
        elapsed_ms: stage5_elapsed,
    };

    let compact_ri_sum = match dump.ri_sum_invariance.weighted_ri_sum {
        Some(w) if dump.infinite_repeat => {
            let psum: f64 = dump
                .ri_entries
                .iter()
                .filter_map(|e| e.probability)
                .sum();
            let tag = if dump.ri_entries.len() == total_ri_entries && (psum - 1.0).abs() < 1e-4 {
                "PASS"
            } else {
                "OK"
            };
            format!("{tag} (E[RI]={w:.1} blk)")
        }
        Some(w) => format!("single-run (E[RI]={w:.1} blk)"),
        None => "symbolic".to_string(),
    };

    DerivationWalkthrough {
        kernel_name: kernel_name.to_string(),
        kernel_path,
        infinite_repeat: dump.infinite_repeat,
        associativity: dump.associativity,
        block_size: dump.block_size,
        total_accesses: dump.total_count.clone(),
        ri_sum_check: compact_ri_sum,
        stages: vec![stage1, stage2, stage3, stage4, stage5],
    }
}

/// Renders an aligned ASCII table for CLI walkthrough output.
fn format_ascii_table(headers: &[String], rows: &[Vec<String>]) -> String {
    if headers.is_empty() {
        return String::new();
    }
    let cols = headers.len();
    let mut widths: Vec<usize> = headers.iter().map(|h| h.chars().count()).collect();
    for row in rows {
        for (i, cell) in row.iter().take(cols).enumerate() {
            widths[i] = widths[i].max(cell.chars().count());
        }
    }

    let mut out = String::new();
    let sep = |out: &mut String| {
        out.push('+');
        for w in &widths {
            for _ in 0..(w + 2) {
                out.push('-');
            }
            out.push('+');
        }
        out.push('\n');
    };

    sep(&mut out);
    out.push('|');
    for (i, h) in headers.iter().enumerate() {
        let _ = write!(out, " {:<width$} |", h, width = widths[i]);
    }
    out.push('\n');
    sep(&mut out);
    for row in rows {
        out.push('|');
        for (i, width) in widths.iter().enumerate().take(cols) {
            let cell = row.get(i).map(String::as_str).unwrap_or("");
            let _ = write!(out, " {:<width$} |", cell, width = *width);
        }
        out.push('\n');
    }
    sep(&mut out);
    out
}

/// Formats a `DerivationWalkthrough` into crisp, terminal-friendly text for `autolala-ae demo`.
pub fn format_walkthrough_text(walkthrough: &DerivationWalkthrough) -> String {
    let mut out = String::new();
    let rule = "=".repeat(78);
    let subrule = "-".repeat(78);

    let _ = writeln!(out, "{rule}");
    let _ = writeln!(
        out,
        "AutoLALA Symbolic Derivation Walkthrough: {}",
        walkthrough.kernel_name
    );
    let _ = writeln!(out, "{rule}");
    let _ = writeln!(out, "Kernel path     : {}", walkthrough.kernel_path.display());
    let _ = writeln!(
        out,
        "Configuration   : block_size={} ({} B/line) | infinite_repeat={} | assoc={}",
        walkthrough.block_size,
        walkthrough.block_size * 8,
        walkthrough.infinite_repeat,
        if walkthrough.associativity <= 1 {
            "FA".to_string()
        } else {
            format!("{}-way", walkthrough.associativity)
        }
    );
    let _ = writeln!(out, "Total accesses  : {}", walkthrough.total_accesses);
    let _ = writeln!(out, "RI-sum check    : {}", walkthrough.ri_sum_check);

    for stage in &walkthrough.stages {
        let _ = writeln!(out, "\n{subrule}");
        match stage.elapsed_ms {
            Some(ms) => {
                let _ = writeln!(
                    out,
                    "Step {}: {}  [{}]",
                    stage.step_number,
                    stage.title,
                    format_latency(ms)
                );
            }
            None => {
                let _ = writeln!(out, "Step {}: {}", stage.step_number, stage.title);
            }
        }
        let _ = writeln!(out, "{subrule}");
        let _ = writeln!(out, "{}\n", stage.summary);

        if !stage.detail_text.is_empty() {
            for line in stage.detail_text.lines() {
                let _ = writeln!(out, "  {line}");
            }
            out.push('\n');
        }

        if !stage.table_headers.is_empty() && !stage.table_rows.is_empty() {
            out.push_str(&format_ascii_table(&stage.table_headers, &stage.table_rows));
        }

        if !stage.curve_series.is_empty() {
            let _ = writeln!(out, "Live MRC Series:");
            for series in &stage.curve_series {
                if let (Some(first), Some(last)) = (series.points.first(), series.points.last()) {
                    let _ = writeln!(
                        out,
                        "  - {} ({} pts): {:.2} KiB ({}) -> {:.2} KiB ({})",
                        series.name,
                        series.points.len(),
                        first.x,
                        format_pct(first.y),
                        last.x,
                        format_pct(last.y),
                    );
                }
            }
        }
    }

    let _ = writeln!(out, "\n{rule}");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_dump(associativity: usize, infinite_repeat: bool) -> DerivationDump {
        let json = serde_json::json!({
            "input_mlir": "module {\n  func.func @kernel_vector_outer_product() {\n    affine.for %i = 0 to 64 {\n      affine.for %j = 0 to 64 {\n        %0 = affine.load %a[%i] : memref<64xf64>\n        %1 = affine.load %b[%j] : memref<64xf64>\n        affine.store %0, %C[%i, %j] : memref<64x64xf64>\n      }\n    }\n    func.return\n  }\n}\n",
            "extracted_tree": "For(i1 in 0..64) { For(i2 in 0..64) { Access(a[i1]); Access(b[i2]); Access(C[i1, i2]) } }",
            "timestamp_space_raw": "{ [i1, i2, t0] : 0 <= i1 <= 63 and 0 <= i2 <= 63 and 0 <= t0 <= 2 }",
            "timestamp_space_final": "{ [i0, i1, i2, t0] : 0 <= i0 <= 1 and 0 <= i1 <= 63 and 0 <= i2 <= 63 and 0 <= t0 <= 2 }",
            "access_map": "{ [i0, i1, i2, 0] -> [0, 0, floor(i1/8)]; [i0, i1, i2, 1] -> [1, 0, floor(i2/8)]; [i0, i1, i2, 2] -> [2, i1, floor(i2/8)] }",
            "infinite_repeat": infinite_repeat,
            "block_size": 8,
            "associativity": associativity,
            "total_count": "12288",
            "ri_entries": [
                {"value": "2", "count": "7224", "probability": 7224.0 / 12288.0, "numeric_ri": 2.0},
                {"value": "3", "count": "4032", "probability": 4032.0 / 12288.0, "numeric_ri": 3.0},
                {"value": "171", "count": "64", "probability": 64.0 / 12288.0, "numeric_ri": 171.0},
                {"value": "173", "count": "448", "probability": 448.0 / 12288.0, "numeric_ri": 173.0},
                {"value": "12269", "count": "520", "probability": 520.0 / 12288.0, "numeric_ri": 12269.0}
            ],
            "total_ri_entries": 5,
            "symbolic_ri_pieces": [
                {"value": "21/8", "count": "7224", "symbol_range": "", "portion": "301/512"},
                {"value": "3", "count": "4032", "symbol_range": "", "portion": "21/64"}
            ],
            "ri_sum_invariance": {
                "weighted_ri_sum": 527.56,
                "total_accesses": 12288.0,
                "note": "[PASS] Steady-state (--infinite-repeat): sum P(RI=r) = 1.000000 (12288/12288 accesses); E[RI] = 527.56 blocks"
            },
            "mrc_points": [
                [0.0, 1.0],
                [2.0, 0.412109375],
                [2.412109375, 0.083984375],
                [16.6790364583333, 0.0423177083333],
                [527.55908203125, 0.0]
            ],
            "assoc_mrc_points": if associativity > 1 {
                vec![[12.0, 0.084], [64.0, 0.045], [512.0, 0.012], [1024.0, 0.001]]
            } else {
                Vec::<[f64; 2]>::new()
            },
            "phase_timings_ms": [
                ["MLIR parse & loop tree", 1.2],
                ["ISL timestamp space & access map", 0.8],
                ["Two-pass Barvinok RI counting", 85.4],
                ["Denning recursion (RI -> MRC)", 0.04],
                ["Smith associativity transform", if associativity > 1 { 4.2 } else { 0.0 }]
            ]
        });
        parse_derivation_dump(&json.to_string()).expect("sample dump should parse")
    }

    #[test]
    fn available_kernels_has_five_unique_entries() {
        let kernels = available_demo_kernels();
        assert_eq!(kernels.len(), 5);
        let ids: Vec<&str> = kernels.iter().map(|k| k.id).collect();
        assert_eq!(
            ids,
            vec![
                "vector_outer_product",
                "mahalanobis_distance_pattern",
                "gemm",
                "atax",
                "bicg",
            ]
        );
        for k in kernels {
            assert!(!k.label.is_empty());
            assert!(!k.description.is_empty());
            assert!(k.rel_path.ends_with(".mlir"));
        }
    }

    #[test]
    fn parse_dump_handles_minimal_schema_without_optional_fields() {
        let minimal = r#"{
            "input_mlir": "module {}",
            "extracted_tree": "Block()",
            "timestamp_space_raw": "{ [i] : 0 <= i < 8 }",
            "timestamp_space_final": "{ [i] : 0 <= i < 8 }",
            "access_map": "{ [i] -> [0, 0] }",
            "infinite_repeat": false,
            "block_size": 8,
            "associativity": 1,
            "total_count": "8",
            "ri_entries": [{"value": "1", "count": "7", "probability": 0.875, "numeric_ri": 1.0}],
            "ri_sum_invariance": {"weighted_ri_sum": 0.875, "total_accesses": 8.0, "note": "single-run"},
            "mrc_points": [[0.0, 1.0], [1.0, 0.125]],
            "assoc_mrc_points": [],
            "phase_timings_ms": [["MLIR parse & loop tree", 0.5]]
        }"#;
        let dump = parse_derivation_dump(minimal).expect("minimal JSON should parse");
        assert_eq!(dump.total_ri_entries, 1);
        assert!(dump.symbolic_ri_pieces.is_empty());
        assert_eq!(dump.ri_entries[0].value, "1");
    }

    #[test]
    fn step_lookup_is_right_continuous() {
        let pts = vec![(0.0, 1.0), (2.0, 0.4), (16.0, 0.05), (528.0, 0.0)];
        assert_eq!(step_lookup(&pts, -1.0), 1.0);
        assert_eq!(step_lookup(&pts, 0.0), 1.0);
        assert_eq!(step_lookup(&pts, 1.99), 1.0);
        assert_eq!(step_lookup(&pts, 2.0), 0.4);
        assert_eq!(step_lookup(&pts, 15.9), 0.4);
        assert_eq!(step_lookup(&pts, 16.0), 0.05);
        assert_eq!(step_lookup(&pts, 1024.0), 0.0);
        assert_eq!(step_lookup(&[], 64.0), 1.0);
    }

    #[test]
    fn parse_mrc_stdout_extracts_fields_and_rejects_nan() {
        let ok = "mrc.json,520,12288,0.042317708333333336,4096\n";
        let (misses, total, ratio) = parse_mrc_stdout(ok).expect("valid mrc line");
        assert_eq!(misses, 520.0);
        assert_eq!(total, 12288.0);
        assert!((ratio - 520.0 / 12288.0).abs() < 1e-12);

        assert!(parse_mrc_stdout("mrc.json,NaN,12288,NaN,4096\n").is_none());
        assert!(parse_mrc_stdout("").is_none());
    }

    #[test]
    fn build_walkthrough_produces_five_stages_and_curves() {
        let dump = sample_dump(12, true);
        let queries = vec![
            MrcQueryResult {
                cache_kib: 4,
                cache_bytes: 4096,
                fa_miss_ratio: 0.0423177,
                fa_misses: Some(520.0),
                assoc_miss_ratio: Some(0.045),
                query_latency_ms: 0.42,
                used_mrc_binary: true,
                cachegrind_ref_mr: Some(529.0 / 12289.0),
            },
            MrcQueryResult {
                cache_kib: 64,
                cache_bytes: 65536,
                fa_miss_ratio: 0.0,
                fa_misses: Some(0.0),
                assoc_miss_ratio: Some(0.001),
                query_latency_ms: 0.38,
                used_mrc_binary: true,
                cachegrind_ref_mr: Some(529.0 / 12289.0),
            },
        ];
        let cg_curve = vec![(4.0, 529.0 / 12289.0), (64.0, 529.0 / 12289.0)];

        let wt = build_walkthrough(
            &dump,
            "vector_outer_product",
            PathBuf::from("new-data/kernels/einsum/vector_outer_product.mlir"),
            Some("einsum"),
            &queries,
            &cg_curve,
        );

        assert_eq!(wt.stages.len(), 5);
        for (i, stage) in wt.stages.iter().enumerate() {
            assert_eq!(stage.step_number, i + 1);
            assert!(!stage.title.is_empty());
            assert!(!stage.summary.is_empty());
            assert!(!stage.detail_text.is_empty());
        }
        // Stages 3, 4, and 5 carry structured tables.
        assert!(!wt.stages[2].table_headers.is_empty());
        assert!(!wt.stages[2].table_rows.is_empty());
        assert!(!wt.stages[3].table_headers.is_empty());
        assert!(!wt.stages[3].table_rows.is_empty());
        assert!(!wt.stages[4].table_headers.is_empty());
        assert!(!wt.stages[4].table_rows.is_empty());
        // Stage 4 & 5 should carry FA + 12-way + Cachegrind curves.
        assert_eq!(wt.stages[3].curve_series.len(), 3);
        assert_eq!(wt.stages[4].curve_series.len(), 3);
        assert!(wt.stages[4].table_headers.iter().any(|h| h.contains("12w")));

        let rendered = format_walkthrough_text(&wt);
        assert!(rendered.contains("AutoLALA Symbolic Derivation Walkthrough: vector_outer_product"));
        assert!(rendered.contains("Step 1: Affine MLIR Input & Loop Tree"));
        assert!(rendered.contains("Step 3: Symbolic Reuse Intervals (Two-Pass Barvinok)"));
        assert!(rendered.contains("Step 5: Associativity & Instant `mrc` Queries"));
        assert!(rendered.contains("12w MR"));
        assert!(rendered.contains("4 KiB"));
    }

    #[test]
    fn load_cachegrind_csv_parses_sample_rows() {
        let tmp = TempDirGuard::create(&std::env::temp_dir()).unwrap();
        let csv_path = tmp.path().join("einsum.csv");
        std::fs::write(
            &csv_path,
            "suite,kernel,cache_bytes,misses,total_access,wall_seconds\n\
             einsum,vector_outer_product,4096,529,12289,0.011\n\
             einsum,vector_outer_product,65536,529,12289,0.027\n\
             einsum,other_kernel,4096,100,1000,0.01\n",
        )
        .unwrap();

        let cg = load_cachegrind_csv(&csv_path, "vector_outer_product", Some("einsum"))
            .expect("should load rows");
        assert_eq!(cg.by_bytes.len(), 2);
        assert!((cg.by_bytes[&4096] - 529.0 / 12289.0).abs() < 1e-12);
        assert_eq!(cg.curve_kib.len(), 2);
        assert_eq!(cg.curve_kib[0].0, 4.0);
        assert_eq!(cg.curve_kib[1].0, 64.0);
    }
}
