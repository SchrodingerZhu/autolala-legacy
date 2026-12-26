//! Miss-ratio curves of the analyzer and their set-associative conversion.

use std::fs;
use std::path::Path;

use serde_json::Value;

use crate::datasets::catalog::BLOCK_BYTES;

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

#[cfg(test)]
mod tests {
    use super::*;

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
}
