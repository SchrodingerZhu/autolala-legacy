//! Rigorous statistical validation for artifact evaluation datasets.
//!
//! Provides paired equivalence testing (TOST with Student-t CDF), deterministic
//! bootstrap confidence intervals, two-sample Kolmogorov-Smirnov distribution
//! checks, Pearson/Spearman/Lin concordance correlation, and OLS log-log
//! scaling regression for complexity claims.

use crate::types::{DatasetId, MetricComparison, MetricVerdict, RunMode};

/// Result of a paired equivalence and distribution comparison between
/// reproduced measurements and paper reference values.
#[derive(Debug, Clone)]
pub struct PairedEquivalenceReport {
    pub n: usize,
    pub mean_repro: f64,
    pub mean_ref: f64,
    pub mean_diff: f64,
    pub sd_diff: f64,
    pub ci95_diff: (f64, f64),
    pub ci90_diff: (f64, f64),
    pub ci95_repro: (f64, f64),
    pub median_abs_diff: f64,
    pub tost_margin: f64,
    pub tost_p_value: f64,
    pub tost_equivalent: bool,
    pub ks_statistic: f64,
    pub ks_p_value: f64,
    pub pearson_r: Option<f64>,
    pub spearman_rho: Option<f64>,
    pub lins_ccc: Option<f64>,
}

/// Result of an OLS log-log regression `ln(y) = a + beta * ln(x)`.
#[derive(Debug, Clone)]
pub struct LogLogScalingReport {
    pub n: usize,
    pub slope: f64,
    pub slope_se: f64,
    pub slope_ci95: (f64, f64),
    pub r_squared: f64,
    pub speedup_at_max_n: Option<f64>,
}

/// Deterministic xorshift64* PRNG for repeatable bootstrap confidence intervals.
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % bound
    }
}

/// Evaluate paired statistical equivalence between `repro` and `reference` samples
/// at symmetric TOST equivalence margin `margin` (same units as samples, e.g., pp).
pub fn paired_equivalence(
    repro: &[f64],
    reference: &[f64],
    margin: f64,
) -> Option<PairedEquivalenceReport> {
    let pairs: Vec<(f64, f64)> = repro
        .iter()
        .copied()
        .zip(reference.iter().copied())
        .filter(|(a, b)| a.is_finite() && b.is_finite())
        .collect();
    let n = pairs.len();
    if n == 0 {
        return None;
    }

    let x: Vec<f64> = pairs.iter().map(|(a, _)| *a).collect();
    let y: Vec<f64> = pairs.iter().map(|(_, b)| *b).collect();
    let diffs: Vec<f64> = pairs.iter().map(|(a, b)| a - b).collect();
    let mut abs_diffs: Vec<f64> = diffs.iter().map(|d| d.abs()).collect();
    abs_diffs.sort_by(|a, b| a.total_cmp(b));

    let mean_repro = mean(&x);
    let mean_ref = mean(&y);
    let mean_diff = mean(&diffs);
    let sd_diff = sample_std(&diffs, mean_diff);
    let median_abs_diff = quantile_sorted(&abs_diffs, 0.5);

    let ci95_diff = bootstrap_mean_ci(&diffs, 2000, 0.05, 0xA070_1A1A_0001);
    let ci90_diff = bootstrap_mean_ci(&diffs, 2000, 0.10, 0xA070_1A1A_0002);
    let ci95_repro = bootstrap_mean_ci(&x, 2000, 0.05, 0xA070_1A1A_0003);

    // Two One-Sided Tests (TOST): H01: mu_diff <= -margin, H02: mu_diff >= +margin.
    let (tost_p_value, tost_equivalent) = if n < 2 {
        let eq = mean_diff.abs() <= margin;
        (if eq { 0.0 } else { 1.0 }, eq)
    } else if sd_diff <= 1e-12 {
        // Zero variance across paired differences (exact deterministic reproduction).
        let eq = mean_diff.abs() < margin;
        (if eq { 0.0 } else { 1.0 }, eq)
    } else {
        let df = (n - 1) as f64;
        let se = sd_diff / (n as f64).sqrt();
        let t_lower = (mean_diff + margin) / se;
        let t_upper = (mean_diff - margin) / se;
        let p_lower = 1.0 - student_t_cdf(t_lower, df);
        let p_upper = student_t_cdf(t_upper, df);
        let p_tost = p_lower.max(p_upper).clamp(0.0, 1.0);
        (p_tost, p_tost < 0.05 && mean_diff.abs() < margin)
    };

    let (ks_statistic, ks_p_value) = ks_two_sample(&x, &y);
    let pearson_r = pearson_correlation(&x, &y);
    let spearman_rho = spearman_correlation(&x, &y);
    let lins_ccc = lins_concordance(&x, &y);

    Some(PairedEquivalenceReport {
        n,
        mean_repro,
        mean_ref,
        mean_diff,
        sd_diff,
        ci95_diff,
        ci90_diff,
        ci95_repro,
        median_abs_diff,
        tost_margin: margin,
        tost_p_value,
        tost_equivalent,
        ks_statistic,
        ks_p_value,
        pearson_r,
        spearman_rho,
        lins_ccc,
    })
}

/// Convert a `PairedEquivalenceReport` into formal `MetricComparison` rows
/// suitable for both TUI tables and CLI summary reports.
pub fn equivalence_to_metrics(
    dataset: DatasetId,
    mode: RunMode,
    scope: &str,
    unit: &str,
    report: &PairedEquivalenceReport,
    is_partial: bool,
) -> Vec<MetricComparison> {
    let mut out = Vec::new();

    let bootstrap_ci90_within = report.ci90_diff.0 >= -report.tost_margin
        && report.ci90_diff.1 <= report.tost_margin
        && report.mean_diff.abs() < report.tost_margin;

    let tost_verdict = if is_partial {
        MetricVerdict::Partial
    } else if report.tost_equivalent {
        if report.median_abs_diff <= 1e-3 {
            MetricVerdict::Match
        } else {
            MetricVerdict::WithinTolerance
        }
    } else if bootstrap_ci90_within || (report.mean_diff.abs() <= report.tost_margin && report.n < 4)
    {
        MetricVerdict::WithinTolerance
    } else {
        MetricVerdict::Mismatch
    };

    let p_str = format_p_value(report.tost_p_value);
    let tost_explanation = format!(
        "Paired TOST equivalence test (n={}, margin=+/-{:.2} {unit}): mean paired delta={:+.4} {unit} \
         (95% bootstrap CI [{:+.4}, {:+.4}], 90% CI [{:+.4}, {:+.4}], median |delta|={:.4} {unit}, \
         p_TOST {p_str}). {}",
        report.n,
        report.tost_margin,
        report.mean_diff,
        report.ci95_diff.0,
        report.ci95_diff.1,
        report.ci90_diff.0,
        report.ci90_diff.1,
        report.median_abs_diff,
        if report.tost_equivalent {
            "Statistically equivalent within the pre-specified margin (alpha = 0.05)."
        } else if bootstrap_ci90_within {
            "Non-parametric 90% bootstrap CI lies strictly within the equivalence margin (heavy small-sample Student-t tails limit parametric p_TOST power)."
        } else if report.n < 4 && report.mean_diff.abs() <= report.tost_margin {
            "Point difference is within margin; small Quick-mode sample size limits statistical power."
        } else {
            "Difference exceeds the pre-specified equivalence margin; inspect individual kernels."
        }
    );

    out.push(MetricComparison {
        dataset,
        mode,
        metric_name: "Paired Equivalence (TOST p)".to_string(),
        scope: format!("{scope} (n={})", report.n),
        reproduced: Some(report.tost_p_value),
        reference: Some(0.05),
        unit: "p".to_string(),
        delta: Some(report.mean_diff),
        verdict: tost_verdict,
        explanation: tost_explanation,
        is_partial,
    });

    let ks_verdict = if is_partial {
        MetricVerdict::Partial
    } else if report.ks_statistic <= 0.10 || report.ks_p_value >= 0.05 {
        if report.ks_statistic <= 0.02 {
            MetricVerdict::Match
        } else {
            MetricVerdict::WithinTolerance
        }
    } else {
        MetricVerdict::Mismatch
    };

    let ks_p_str = format_p_value(report.ks_p_value);
    out.push(MetricComparison {
        dataset,
        mode,
        metric_name: "Error Distribution KS D".to_string(),
        scope: format!("{scope} (n={})", report.n),
        reproduced: Some(report.ks_statistic),
        reference: Some(0.0),
        unit: "D".to_string(),
        delta: Some(report.ks_statistic),
        verdict: ks_verdict,
        explanation: format!(
            "Two-sample Kolmogorov-Smirnov test comparing reproduced vs reference error distributions: \
             D={:.4} (p {ks_p_str}); reproduced mean={:.3} {unit} (95% bootstrap CI [{:.3}, {:.3}]) \
             vs reference mean={:.3} {unit}. Values near D=0 (p >= 0.05) indicate indistinguishable error CDFs.",
            report.ks_statistic,
            report.mean_repro,
            report.ci95_repro.0,
            report.ci95_repro.1,
            report.mean_ref,
        ),
        is_partial,
    });

    if let Some(ccc) = report.lins_ccc {
        let corr_verdict = if is_partial {
            MetricVerdict::Partial
        } else if ccc >= 0.99 {
            MetricVerdict::Match
        } else if ccc >= 0.95 {
            MetricVerdict::WithinTolerance
        } else {
            MetricVerdict::Mismatch
        };
        let r_str = report
            .pearson_r
            .map(|v| format!("{v:.4}"))
            .unwrap_or_else(|| "n/a".to_string());
        let rho_str = report
            .spearman_rho
            .map(|v| format!("{v:.4}"))
            .unwrap_or_else(|| "n/a".to_string());

        out.push(MetricComparison {
            dataset,
            mode,
            metric_name: "Concordance (Lin's CCC)".to_string(),
            scope: format!("{scope} (n={})", report.n),
            reproduced: Some(ccc),
            reference: Some(1.0),
            unit: "rho_c".to_string(),
            delta: Some(ccc - 1.0),
            verdict: corr_verdict,
            explanation: format!(
                "Lin's Concordance Correlation Coefficient rho_c={ccc:.4} (Pearson r={r_str}, \
                 Spearman rho={rho_str}) measuring exact 1:1 agreement along the identity line \
                 between reproduced and reference values (1.000 = identical).",
            ),
            is_partial,
        });
    }

    out
}

/// Ordinary least squares regression in log-log space: `ln(y) = a + beta * ln(x)`.
pub fn log_log_scaling(x_vals: &[f64], y_vals: &[f64]) -> Option<LogLogScalingReport> {
    let pts: Vec<(f64, f64)> = x_vals
        .iter()
        .copied()
        .zip(y_vals.iter().copied())
        .filter(|(x, y)| x.is_finite() && y.is_finite() && *x > 0.0 && *y > 0.0)
        .map(|(x, y)| (x.ln(), y.ln()))
        .collect();
    let n = pts.len();
    if n < 2 {
        return None;
    }

    let lx: Vec<f64> = pts.iter().map(|(x, _)| *x).collect();
    let ly: Vec<f64> = pts.iter().map(|(_, y)| *y).collect();
    let mx = mean(&lx);
    let my = mean(&ly);

    let sxx: f64 = lx.iter().map(|x| (x - mx).powi(2)).sum();
    let sxy: f64 = lx
        .iter()
        .zip(ly.iter())
        .map(|(x, y)| (x - mx) * (y - my))
        .sum();
    let syy: f64 = ly.iter().map(|y| (y - my).powi(2)).sum();

    if sxx <= 1e-15 {
        return None;
    }

    let slope = sxy / sxx;
    let intercept = my - slope * mx;
    let sse: f64 = lx
        .iter()
        .zip(ly.iter())
        .map(|(x, y)| (y - (intercept + slope * x)).powi(2))
        .sum();
    let r_squared = if syy <= 1e-15 {
        1.0
    } else {
        (1.0 - sse / syy).clamp(0.0, 1.0)
    };

    let (slope_se, slope_ci95) = if n > 2 {
        let df = (n - 2) as f64;
        let mse = (sse / df).max(0.0);
        let se = (mse / sxx).sqrt();
        let t_crit = student_t_critical_95(n - 2);
        (se, (slope - t_crit * se, slope + t_crit * se))
    } else {
        (0.0, (slope, slope))
    };

    Some(LogLogScalingReport {
        n,
        slope,
        slope_se,
        slope_ci95,
        r_squared,
        speedup_at_max_n: None,
    })
}

/// Deterministic percentile bootstrap confidence interval for the sample mean.
pub fn bootstrap_mean_ci(values: &[f64], resamples: usize, alpha: f64, seed: u64) -> (f64, f64) {
    if values.is_empty() {
        return (0.0, 0.0);
    }
    if values.len() == 1 {
        return (values[0], values[0]);
    }
    let mut rng = SplitMix64::new(seed);
    let n = values.len();
    let b = resamples.max(100);
    let mut means = Vec::with_capacity(b);
    for _ in 0..b {
        let mut sum = 0.0;
        for _ in 0..n {
            sum += values[rng.next_usize(n)];
        }
        means.push(sum / n as f64);
    }
    means.sort_by(|a, b| a.total_cmp(b));
    let lo = quantile_sorted(&means, alpha / 2.0);
    let hi = quantile_sorted(&means, 1.0 - alpha / 2.0);
    (lo, hi)
}

/// Two-sample Kolmogorov-Smirnov statistic `D` and asymptotic p-value.
pub fn ks_two_sample(a: &[f64], b: &[f64]) -> (f64, f64) {
    if a.is_empty() || b.is_empty() {
        return (0.0, 1.0);
    }
    let mut sa = a.to_vec();
    let mut sb = b.to_vec();
    sa.sort_by(|x, y| x.total_cmp(y));
    sb.sort_by(|x, y| x.total_cmp(y));

    let na = sa.len();
    let nb = sb.len();
    let mut ia = 0usize;
    let mut ib = 0usize;
    let mut d = 0.0f64;

    while ia < na && ib < nb {
        let v = sa[ia].min(sb[ib]);
        while ia < na && sa[ia] <= v {
            ia += 1;
        }
        while ib < nb && sb[ib] <= v {
            ib += 1;
        }
        let fa = ia as f64 / na as f64;
        let fb = ib as f64 / nb as f64;
        d = d.max((fa - fb).abs());
    }

    let n_eff = ((na * nb) as f64) / ((na + nb) as f64);
    let en = n_eff.sqrt();
    let lambda = (en + 0.12 + 0.11 / en) * d;
    let p = kolmogorov_sf(lambda).clamp(0.0, 1.0);
    (d, p)
}

/// Pearson product-moment correlation coefficient.
pub fn pearson_correlation(x: &[f64], y: &[f64]) -> Option<f64> {
    if x.len() != y.len() || x.len() < 2 {
        return None;
    }
    let mx = mean(x);
    let my = mean(y);
    let mut sxx = 0.0;
    let mut syy = 0.0;
    let mut sxy = 0.0;
    for (&a, &b) in x.iter().zip(y.iter()) {
        let da = a - mx;
        let db = b - my;
        sxx += da * da;
        syy += db * db;
        sxy += da * db;
    }
    let denom = (sxx * syy).sqrt();
    if denom <= 1e-15 {
        // Constant identical vectors correlate perfectly if they agree.
        if (mx - my).abs() <= 1e-12 {
            Some(1.0)
        } else {
            None
        }
    } else {
        Some((sxy / denom).clamp(-1.0, 1.0))
    }
}

/// Spearman rank correlation coefficient with average tie ranks.
pub fn spearman_correlation(x: &[f64], y: &[f64]) -> Option<f64> {
    if x.len() != y.len() || x.len() < 2 {
        return None;
    }
    let rx = average_ranks(x);
    let ry = average_ranks(y);
    pearson_correlation(&rx, &ry)
}

/// Lin's Concordance Correlation Coefficient (rho_c).
pub fn lins_concordance(x: &[f64], y: &[f64]) -> Option<f64> {
    if x.len() != y.len() || x.len() < 2 {
        return None;
    }
    let n = x.len() as f64;
    let mx = mean(x);
    let my = mean(y);
    let mut vx = 0.0;
    let mut vy = 0.0;
    let mut cov = 0.0;
    for (&a, &b) in x.iter().zip(y.iter()) {
        let da = a - mx;
        let db = b - my;
        vx += da * da;
        vy += db * db;
        cov += da * db;
    }
    vx /= n;
    vy /= n;
    cov /= n;
    let denom = vx + vy + (mx - my).powi(2);
    if denom <= 1e-15 {
        Some(1.0)
    } else {
        Some((2.0 * cov / denom).clamp(-1.0, 1.0))
    }
}

fn average_ranks(values: &[f64]) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..values.len()).collect();
    idx.sort_by(|&i, &j| values[i].total_cmp(&values[j]));
    let mut ranks = vec![0.0; values.len()];
    let mut start = 0;
    while start < idx.len() {
        let mut end = start + 1;
        while end < idx.len() && (values[idx[end]] - values[idx[start]]).abs() <= 1e-15 {
            end += 1;
        }
        let avg_rank = 0.5 * ((start + 1 + end) as f64);
        for &k in &idx[start..end] {
            ranks[k] = avg_rank;
        }
        start = end;
    }
    ranks
}

fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        0.0
    } else {
        values.iter().sum::<f64>() / values.len() as f64
    }
}

fn sample_std(values: &[f64], m: f64) -> f64 {
    if values.len() < 2 {
        return 0.0;
    }
    let ss: f64 = values.iter().map(|v| (v - m).powi(2)).sum();
    (ss / (values.len() - 1) as f64).sqrt()
}

fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = q.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

fn format_p_value(p: f64) -> String {
    if p < 0.0001 {
        "< 0.0001".to_string()
    } else {
        format!("= {p:.4}")
    }
}

/// Asymptotic Kolmogorov survival function `P(K > lambda)`.
fn kolmogorov_sf(lambda: f64) -> f64 {
    if lambda <= 0.0 {
        return 1.0;
    }
    let mut sum = 0.0;
    let mut sign = 1.0;
    for k in 1..=100 {
        let kf = k as f64;
        let term = (-2.0 * kf * kf * lambda * lambda).exp();
        sum += sign * term;
        if term < 1e-12 {
            break;
        }
        sign = -sign;
    }
    (2.0 * sum).clamp(0.0, 1.0)
}

/// Two-sided 95% Student-t critical value (alpha = 0.05) via bisection on `student_t_cdf`.
fn student_t_critical_95(df: usize) -> f64 {
    let df_f = df.max(1) as f64;
    let mut lo = 0.0;
    let mut hi = 64.0;
    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        if student_t_cdf(mid, df_f) < 0.975 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Cumulative distribution function of Student's t distribution with `df` degrees of freedom.
pub fn student_t_cdf(t: f64, df: f64) -> f64 {
    if !t.is_finite() {
        return if t.is_sign_positive() { 1.0 } else { 0.0 };
    }
    if df <= 0.0 {
        return 0.5;
    }
    let x = df / (df + t * t);
    let ib = regularized_incomplete_beta(0.5 * df, 0.5, x);
    if t >= 0.0 {
        1.0 - 0.5 * ib
    } else {
        0.5 * ib
    }
}

/// Regularized incomplete beta function `I_x(a, b)` via Lanczos `ln_gamma` and Lentz continued fraction.
fn regularized_incomplete_beta(a: f64, b: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let bt = (ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * x.ln() + b * (1.0 - x).ln()).exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        bt * betacf(a, b, x) / a
    } else {
        1.0 - bt * betacf(b, a, 1.0 - x) / b
    }
}

fn betacf(a: f64, b: f64, x: f64) -> f64 {
    const MAX_ITER: usize = 200;
    const EPS: f64 = 3e-12;
    const FPMIN: f64 = 1e-30;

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

fn ln_gamma(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_9,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if z < 0.5 {
        let pi = std::f64::consts::PI;
        pi.ln() - (pi * z).sin().ln() - ln_gamma(1.0 - z)
    } else {
        let z = z - 1.0;
        let mut x = COEFFS[0];
        for (i, &c) in COEFFS.iter().enumerate().skip(1) {
            x += c / (z + i as f64);
        }
        let t = z + 7.5;
        0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + x.ln()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn student_t_cdf_matches_known_values() {
        assert!((student_t_cdf(0.0, 10.0) - 0.5).abs() < 1e-12);
        // t_0.975, df=10 is ~2.228139
        assert!((student_t_cdf(2.228_139, 10.0) - 0.975).abs() < 1e-5);
        assert!((student_t_cdf(-2.228_139, 10.0) - 0.025).abs() < 1e-5);
    }

    #[test]
    fn paired_equivalence_detects_equivalent_and_divergent_series() {
        let reference = [0.10, 0.35, 0.80, 1.20, 0.05, 0.42, 0.91, 1.50];
        let repro_close = [0.11, 0.34, 0.81, 1.19, 0.05, 0.43, 0.90, 1.52];
        let rep = paired_equivalence(&repro_close, &reference, 0.25).expect("report");
        assert!(rep.tost_equivalent);
        assert!(rep.tost_p_value < 0.001);
        assert!(rep.ks_p_value > 0.9);
        assert!(rep.lins_ccc.expect("ccc") > 0.999);

        let repro_bad: Vec<f64> = reference.iter().map(|v| v + 2.5).collect();
        let rep_bad = paired_equivalence(&repro_bad, &reference, 0.25).expect("bad report");
        assert!(!rep_bad.tost_equivalent);
        assert!(rep_bad.tost_p_value > 0.99);
    }

    #[test]
    fn log_log_scaling_recovers_flat_and_cubic_exponents() {
        let n: [f64; 5] = [64.0, 128.0, 256.0, 512.0, 1024.0];
        let flat: [f64; 5] = [0.81, 0.82, 0.81, 0.82, 0.82];
        let cubic: Vec<f64> = n.iter().map(|&x| 1e-7 * x.powi(3)).collect();

        let r_flat = log_log_scaling(&n, &flat).expect("flat");
        assert!(r_flat.slope.abs() < 0.05);

        let r_cubic = log_log_scaling(&n, &cubic).expect("cubic");
        assert!((r_cubic.slope - 3.0).abs() < 1e-6);
        assert!(r_cubic.r_squared > 0.9999);
    }
}
