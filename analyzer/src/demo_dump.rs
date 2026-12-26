use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context as _, Result};
use barvinok::polynomial::PiecewiseQuasiPolynomial;
use serde::Serialize;

use crate::isl::{self, DistItem};

const MAX_RI_DISPLAY_ENTRIES: usize = 64;
const MAX_SYMBOLIC_DISPLAY_PIECES: usize = 64;

#[derive(Debug, Clone, Serialize)]
pub struct RiEntry {
    pub value: String,
    pub count: String,
    pub probability: Option<f64>,
    pub numeric_ri: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SymbolicRiPiece {
    pub value: String,
    pub count: String,
    pub symbol_range: String,
    pub portion: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct RiSumCheck {
    pub weighted_ri_sum: Option<f64>,
    pub total_accesses: Option<f64>,
    pub note: String,
}

#[derive(Debug, Clone, Serialize)]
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
    pub total_ri_entries: usize,
    pub symbolic_ri_pieces: Vec<SymbolicRiPiece>,
    pub ri_sum_invariance: RiSumCheck,
    pub mrc_points: Vec<(f64, f64)>,
    pub assoc_mrc_points: Vec<(f64, f64)>,
    pub phase_timings_ms: Vec<(String, f64)>,
}

pub struct DumpInputs {
    pub input_mlir: String,
    pub extracted_tree: String,
    pub timestamp_space_raw: String,
    pub timestamp_space_final: String,
    pub access_map: String,
    pub infinite_repeat: bool,
    pub block_size: usize,
    pub associativity: usize,
    pub mlir_parse_ms: f64,
    pub isl_spaces_ms: f64,
    pub barvinok_ms: f64,
}

fn parse_simple_rational(expr: &str) -> Option<f64> {
    let trimmed = expr.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(v) = trimmed.parse::<f64>() {
        return Some(v);
    }
    let (num, den) = trimmed.split_once('/')?;
    let n: f64 = num.trim().parse().ok()?;
    let d: f64 = den.trim().parse().ok()?;
    if d == 0.0 {
        None
    } else {
        Some(n / d)
    }
}

fn extract_symbolic_pieces<'a>(
    raw_distro: &[DistItem<'a>],
    space_count: &PiecewiseQuasiPolynomial<'a>,
) -> Vec<SymbolicRiPiece> {
    let Ok(table) = isl::create_table(raw_distro, space_count.clone()) else {
        return Vec::new();
    };
    let mut pieces = Vec::new();
    for row in table.row_iter() {
        let cells: Vec<String> = row.cell_iter().map(|c| c.content()).collect();
        if cells.len() >= 4 {
            pieces.push(SymbolicRiPiece {
                value: cells[0].clone(),
                count: cells[1].clone(),
                symbol_range: cells[2].clone(),
                portion: cells[3].clone(),
            });
        }
    }
    pieces
}

fn select_display_entries(entries: &[(isize, f64)], total_accesses: Option<f64>) -> Vec<RiEntry> {
    let selected: Vec<(isize, f64)> = if entries.len() <= MAX_RI_DISPLAY_ENTRIES {
        entries.to_vec()
    } else {
        // Always retain the largest RI (which marks the footprint boundary) plus
        // the highest-probability entries, then sort ascending by RI value.
        let mut indexed: Vec<(usize, isize, f64)> = entries
            .iter()
            .enumerate()
            .map(|(i, &(ri, p))| (i, ri, p))
            .collect();
        let last_idx = indexed.len() - 1;
        let last_item = indexed.remove(last_idx);
        indexed.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.1.cmp(&b.1)));
        indexed.truncate(MAX_RI_DISPLAY_ENTRIES - 1);
        indexed.push(last_item);
        indexed.sort_by_key(|&(_, ri, _)| ri);
        indexed.into_iter().map(|(_, ri, p)| (ri, p)).collect()
    };

    selected
        .into_iter()
        .map(|(ri, prob)| {
            let count = match total_accesses {
                Some(n) => format!("{}", (prob * n).round() as u64),
                None => format!("{prob:.6}*N"),
            };
            RiEntry {
                value: ri.to_string(),
                count,
                probability: Some(prob),
                numeric_ri: Some(ri as f64),
            }
        })
        .collect()
}

pub fn write_derivation_dump<'a>(
    path: &Path,
    inputs: DumpInputs,
    raw_distro: &[DistItem<'a>],
    space_count: &PiecewiseQuasiPolynomial<'a>,
) -> Result<()> {
    let total_count = isl::total_count_string(space_count)
        .unwrap_or_else(|_| format!("{space_count:?}"));
    let total_accesses = total_count.trim().parse::<f64>().ok();

    let all_symbolic_pieces = extract_symbolic_pieces(raw_distro, space_count);
    let symbolic_ri_pieces: Vec<SymbolicRiPiece> = all_symbolic_pieces
        .iter()
        .take(MAX_SYMBOLIC_DISPLAY_PIECES)
        .cloned()
        .collect();

    let (
        ri_entries,
        total_ri_entries,
        ri_sum_invariance,
        mrc_points,
        assoc_mrc_points,
        denning_ms,
        assoc_ms,
    ) = match isl::get_distro(raw_distro, space_count.clone()) {
        Ok(dist) => {
            // Deduplicate & strip the synthetic (0, 0.0) sentinel inserted by `isl::get_distro`,
            // while preserving genuine RI=0 mass (e.g., sub-1 rational RIs like 7/8 in gemm).
            let mut aggregated: BTreeMap<isize, f64> = BTreeMap::new();
            for &(ri, prob) in dist.iter() {
                if prob > 0.0 {
                    *aggregated.entry(ri).or_insert(0.0) += prob;
                }
            }
            let sorted_entries: Vec<(isize, f64)> = aggregated.into_iter().collect();
            let total_ri_entries = sorted_entries.len();

            let prob_sum: f64 = sorted_entries.iter().map(|&(_, p)| p).sum();
            let weighted_ri_sum: f64 = sorted_entries
                .iter()
                .map(|&(ri, p)| (ri as f64) * p)
                .sum();
            let cold_prob = (1.0 - prob_sum).max(0.0);

            let note = if inputs.infinite_repeat {
                let mass_tag = if (prob_sum - 1.0).abs() < 1e-4 {
                    "PASS"
                } else {
                    "APPROX"
                };
                match total_accesses {
                    Some(n) => {
                        let paired = (prob_sum * n).round() as u64;
                        let weighted_total = weighted_ri_sum * n;
                        format!(
                            "[{mass_tag}] Steady-state (--infinite-repeat): sum P(RI=r) = {prob_sum:.6} ({paired}/{:.0} accesses); E[RI] = sum r*P(RI=r) = {weighted_ri_sum:.2} blocks (working-set footprint M; cyclic RI-sum M*N = {weighted_total:.0})",
                            n
                        )
                    }
                    None => format!(
                        "[{mass_tag}] Steady-state (--infinite-repeat): sum P(RI=r) = {prob_sum:.6}; E[RI] = sum r*P(RI=r) = {weighted_ri_sum:.2} blocks (working-set footprint M)"
                    ),
                }
            } else {
                match total_accesses {
                    Some(n) => {
                        let warm = (prob_sum * n).round() as u64;
                        let cold = (cold_prob * n).round() as u64;
                        format!(
                            "Single-run (no --infinite-repeat): sum P(RI<inf) = {prob_sum:.6} ({warm}/{:.0} warm) + {cold_prob:.6} ({cold} cold misses); finite E[RI] = {weighted_ri_sum:.2} blocks (excludes wraparound intervals)",
                            n
                        )
                    }
                    None => format!(
                        "Single-run (no --infinite-repeat): sum P(RI<inf) = {prob_sum:.6} warm + {cold_prob:.6} cold; finite E[RI] = {weighted_ri_sum:.2} blocks"
                    ),
                }
            };

            let ri_entries = select_display_entries(&sorted_entries, total_accesses);
            let ri_sum_invariance = RiSumCheck {
                weighted_ri_sum: Some(weighted_ri_sum),
                total_accesses,
                note,
            };

            let denning_started = Instant::now();
            let fa_curve = denning::MissRatioCurve::new(&dist);
            let denning_ms = denning_started.elapsed().as_secs_f64() * 1000.0;
            let mrc_points: Vec<(f64, f64)> = fa_curve
                .turning_points()
                .iter()
                .copied()
                .zip(
                    fa_curve
                        .miss_ratio()
                        .iter()
                        .copied()
                        .map(|r| r.clamp(0.0, 1.0)),
                )
                .collect();

            let (assoc_mrc_points, assoc_ms) = if inputs.associativity > 1 {
                let assoc_started = Instant::now();
                let assoc_curve = fa_curve.compute_assoc(inputs.associativity);
                let ms = assoc_started.elapsed().as_secs_f64() * 1000.0;
                let pts = assoc_curve
                    .turning_points()
                    .iter()
                    .copied()
                    .zip(
                        assoc_curve
                            .miss_ratio()
                            .iter()
                            .copied()
                            .map(|r| r.clamp(0.0, 1.0)),
                    )
                    .collect();
                (pts, ms)
            } else {
                (Vec::new(), 0.0)
            };

            (
                ri_entries,
                total_ri_entries,
                ri_sum_invariance,
                mrc_points,
                assoc_mrc_points,
                denning_ms,
                assoc_ms,
            )
        }
        Err(err) => {
            let mut entries: Vec<RiEntry> = all_symbolic_pieces
                .iter()
                .map(|p| RiEntry {
                    value: p.value.clone(),
                    count: p.count.clone(),
                    probability: parse_simple_rational(&p.portion),
                    numeric_ri: parse_simple_rational(&p.value),
                })
                .collect();
            entries.sort_by(|a, b| match (a.numeric_ri, b.numeric_ri) {
                (Some(x), Some(y)) => x.total_cmp(&y),
                (Some(_), None) => std::cmp::Ordering::Less,
                (None, Some(_)) => std::cmp::Ordering::Greater,
                (None, None) => a.value.cmp(&b.value),
            });
            let total_ri_entries = entries.len();
            entries.truncate(MAX_RI_DISPLAY_ENTRIES);
            let ri_sum_invariance = RiSumCheck {
                weighted_ri_sum: None,
                total_accesses,
                note: format!(
                    "Symbolic distribution ({total_ri_entries} pieces; instantiate parameters via `mrc --symbol` for numeric verification): {err}"
                ),
            };
            (
                entries,
                total_ri_entries,
                ri_sum_invariance,
                Vec::new(),
                Vec::new(),
                0.0,
                0.0,
            )
        }
    };

    let phase_timings_ms = vec![
        ("MLIR parse & loop tree".to_string(), inputs.mlir_parse_ms),
        (
            "ISL timestamp space & access map".to_string(),
            inputs.isl_spaces_ms,
        ),
        (
            "Two-pass Barvinok RI counting".to_string(),
            inputs.barvinok_ms,
        ),
        ("Denning recursion (RI -> MRC)".to_string(), denning_ms),
        ("Smith associativity transform".to_string(), assoc_ms),
    ];

    let dump = DerivationDump {
        input_mlir: inputs.input_mlir,
        extracted_tree: inputs.extracted_tree,
        timestamp_space_raw: inputs.timestamp_space_raw,
        timestamp_space_final: inputs.timestamp_space_final,
        access_map: inputs.access_map,
        infinite_repeat: inputs.infinite_repeat,
        block_size: inputs.block_size,
        associativity: inputs.associativity,
        total_count,
        ri_entries,
        total_ri_entries,
        symbolic_ri_pieces,
        ri_sum_invariance,
        mrc_points,
        assoc_mrc_points,
        phase_timings_ms,
    };

    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).with_context(|| {
            format!(
                "failed to create parent directory for dump path {}",
                path.display()
            )
        })?;
    }
    let file = std::fs::File::create(path)
        .with_context(|| format!("failed to create derivation dump {}", path.display()))?;
    serde_json::to_writer_pretty(std::io::BufWriter::new(file), &dump)
        .with_context(|| format!("failed to write derivation dump JSON to {}", path.display()))?;
    Ok(())
}
