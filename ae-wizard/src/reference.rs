//! Values from the paper that a run is compared with.
//!
//! The files in `ae-wizard/reference` are embedded at build time. A run never writes to them, so
//! a comparison always uses the authors' data, also from a clean clone or a container.

use std::collections::HashMap;
use std::sync::OnceLock;

use serde::Deserialize;
use serde::de::DeserializeOwned;

use crate::types::{DatasetId, RunMode};

/// One capacity of one fully associative miss-ratio curve. Ratios are in `[0, 1]`.
#[derive(Debug, Clone, Deserialize)]
pub struct AccuracyPoint {
    pub suite: String,
    pub kernel: String,
    pub simulator: String,
    pub cache_bytes: u64,
    pub simulated: f64,
    pub predicted: f64,
}

impl AccuracyPoint {
    pub fn error_pp(&self) -> f64 {
        100.0 * (self.predicted - self.simulated).abs()
    }
}

/// One set-associative configuration. `cachegrind` is the hashed cross-check.
#[derive(Debug, Clone, Deserialize)]
pub struct AssocPoint {
    pub suite: String,
    pub kernel: String,
    pub assoc: usize,
    pub sets: usize,
    pub simulated: f64,
    pub predicted: f64,
    pub fa_predicted: f64,
    pub cachegrind: Option<f64>,
}

impl AssocPoint {
    pub fn error_pp(&self) -> f64 {
        100.0 * (self.predicted - self.simulated).abs()
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ParallelRow {
    pub kernel: String,
    pub threads: usize,
    pub model_vs_hw_pp: f64,
    pub model_vs_hw_max_pp: f64,
    pub class_pp: f64,
    pub shared_ri_ks: f64,
    pub private_ri_ks: f64,
}

/// One capacity of the curves of one multithreaded kernel. Ratios are in `[0, 1]`.
#[derive(Debug, Clone, Deserialize)]
pub struct ParallelCurvePoint {
    pub kernel: String,
    pub threads: usize,
    pub cache_kib: f64,
    pub hardware: f64,
    pub model: f64,
}

/// L1D refill ratio on a Cortex-X925 and the 64 KiB simulations and predictions next to it.
#[derive(Debug, Clone, Deserialize)]
pub struct HardwareRow {
    pub suite: String,
    pub kernel: String,
    pub hw_refill_ratio: Option<f64>,
    pub hw_refills: Option<f64>,
    pub modulo4_sim: f64,
    pub hashed4_sim: f64,
    pub pred_4way: f64,
    pub pred_fa: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ScalingRow {
    pub kernel: String,
    pub n: usize,
    pub accesses: f64,
    pub analyzer_seconds: f64,
    pub cachegrind_seconds: f64,
    pub trace_seconds: f64,
    pub dinero_seconds: f64,
}

/// Wall time of one checkpointed item on the machine that calibrates the time estimate.
#[derive(Debug, Clone, Deserialize)]
pub struct ItemSeconds {
    pub mode: String,
    pub dataset: String,
    pub stage: String,
    pub item: String,
    pub seconds: f64,
}

pub(crate) fn parse_rows<T: DeserializeOwned>(text: &str) -> Result<Vec<T>, csv::Error> {
    csv::Reader::from_reader(text.as_bytes()).deserialize().collect()
}

macro_rules! embedded {
    ($(#[$doc:meta])* $name:ident, $row:ty, $file:literal) => {
        $(#[$doc])*
        pub fn $name() -> &'static [$row] {
            static ROWS: OnceLock<Vec<$row>> = OnceLock::new();
            ROWS.get_or_init(|| {
                parse_rows(include_str!(concat!("../reference/", $file)))
                    .expect(concat!("embedded reference file ", $file))
            })
        }
    };
}

embedded!(accuracy_points, AccuracyPoint, "accuracy-points.csv");
embedded!(assoc_points, AssocPoint, "associativity-points.csv");
embedded!(parallel_rows, ParallelRow, "parallel-scaling.csv");
embedded!(parallel_curves, ParallelCurvePoint, "parallel-curves.csv");
embedded!(hardware_rows, HardwareRow, "hardware-counters.csv");
embedded!(size_scaling, ScalingRow, "size-scaling.csv");
embedded!(item_seconds, ItemSeconds, "item-seconds.csv");

macro_rules! value_files {
    ($($file:literal),+ $(,)?) => {
        /// The authors' values as `(file name, content)`, for a reader who compares them directly.
        pub const VALUE_FILES: &[(&str, &str)] =
            &[$(($file, include_str!(concat!("../reference/", $file)))),+];
    };
}

value_files!(
    "accuracy-points.csv",
    "associativity-points.csv",
    "parallel-scaling.csv",
    "parallel-curves.csv",
    "hardware-counters.csv",
    "gb10-counters.csv",
);

/// Raw `perf` counts from the authors' NVIDIA GB10 (`suite,kernel,run,l1d_cache,...`).
pub const GB10_COUNTERS_CSV: &str = include_str!("../reference/gb10-counters.csv");

type AccuracyKey = (&'static str, &'static str, &'static str, u64);
type AssocKey = (&'static str, &'static str, usize, usize);

/// Reference accuracy points by `(suite, kernel, simulator, cache_bytes)`.
pub fn accuracy_index() -> &'static HashMap<AccuracyKey, &'static AccuracyPoint> {
    static INDEX: OnceLock<HashMap<AccuracyKey, &AccuracyPoint>> = OnceLock::new();
    INDEX.get_or_init(|| {
        accuracy_points()
            .iter()
            .map(|p| ((p.suite.as_str(), p.kernel.as_str(), p.simulator.as_str(), p.cache_bytes), p))
            .collect()
    })
}

/// Reference set-associative points by `(suite, kernel, assoc, sets)`.
pub fn assoc_index() -> &'static HashMap<AssocKey, &'static AssocPoint> {
    static INDEX: OnceLock<HashMap<AssocKey, &AssocPoint>> = OnceLock::new();
    INDEX.get_or_init(|| {
        assoc_points()
            .iter()
            .map(|p| ((p.suite.as_str(), p.kernel.as_str(), p.assoc, p.sets), p))
            .collect()
    })
}

/// Wall time of an item in the calibration run, if the run contains it.
pub fn expected_item_seconds(mode: RunMode, dataset: DatasetId, stage: &str, item: &str) -> Option<f64> {
    type Key = (&'static str, &'static str, &'static str, &'static str);
    static INDEX: OnceLock<HashMap<Key, f64>> = OnceLock::new();
    let index = INDEX.get_or_init(|| {
        item_seconds()
            .iter()
            .map(|r| {
                let key = (r.mode.as_str(), r.dataset.as_str(), r.stage.as_str(), r.item.as_str());
                (key, r.seconds)
            })
            .collect()
    });
    index.get(&(mode.as_str(), dataset.as_str(), stage, item)).copied()
}

macro_rules! figures {
    ($($id:literal),+ $(,)?) => {
        /// PNG of a figure of the paper, or of a figure made from the authors' data, by plot id.
        pub fn figure_png(id: &str) -> Option<&'static [u8]> {
            match id {
                $($id => Some(include_bytes!(concat!("../reference/figures/", $id, ".png"))),)+
                _ => None,
            }
        }
    };
}

figures!(
    "mrc-main",
    "mrc-appendix",
    "polybench-heatmap",
    "einsum-heatmap",
    "assoc-mrc",
    "assoc-scatter",
    "size-scaling",
    "parallel-hw-mrc",
    "hw-vs-sim",
    "stage-times",
    "hw-counters-paper",
);

/// Published PolyCache analysis times over its PolyBench tests (Bao et al., POPL 2018), in
/// seconds on a 2.67 GHz Intel Xeon E5640. PolyCache itself is not run.
pub mod polycache {
    pub const MEAN_SECONDS: f64 = 76.2;
    pub const MEDIAN_SECONDS: f64 = 37.0;
    pub const MIN_SECONDS: f64 = 1.0;
    pub const MAX_SECONDS: f64 = 323.0;
}

/// Times that the paper reports in Table 3 and in the text next to Figure 10, in seconds.
pub mod paper_times {
    /// Mean symbolic derivation, one thread and all 128 threads.
    pub const DERIVATION_MEAN: (f64, f64) = (43.2, 7.58);
    /// Mean miss-ratio curve instantiation, one thread and all 128 threads.
    pub const INSTANTIATION_MEAN: (f64, f64) = (0.589, 0.0405);
    /// Warm query of one cache size: mean and largest over the kernels.
    pub const QUERY: (f64, f64) = (22.7e-9, 37.9e-9);
    /// Medians over all kernel families, sequential and parallel.
    pub const DERIVATION_MEDIAN: (f64, f64) = (19.5, 3.79);
    pub const INSTANTIATION_MEDIAN: (f64, f64) = (0.028, 0.014);
    pub const ASSOC_MEDIAN: (f64, f64) = (0.102, 0.024);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mean(values: impl Iterator<Item = f64>) -> f64 {
        let v: Vec<f64> = values.collect();
        v.iter().sum::<f64>() / v.len() as f64
    }

    #[test]
    fn embedded_accuracy_points_give_the_published_table() {
        for (suite, simulator, min_bytes, points, expected) in [
            ("einsum", "cachegrind", 0, 583, 0.578),
            ("einsum", "cachegrind", 1024, 473, 0.560),
            ("einsum", "dinero", 0, 187, 0.682),
            ("einsum", "dinero", 1024, 143, 0.868),
            ("polybench", "cachegrind", 0, 1643, 0.727),
            ("polybench", "cachegrind", 1024, 1333, 0.468),
            ("polybench", "dinero", 0, 527, 0.634),
            ("polybench", "dinero", 1024, 403, 0.448),
        ] {
            let selected: Vec<_> = accuracy_points()
                .iter()
                .filter(|p| p.suite == suite && p.simulator == simulator && p.cache_bytes >= min_bytes)
                .collect();
            assert_eq!(selected.len(), points, "{suite} {simulator} {min_bytes}");
            let got = mean(selected.iter().map(|p| p.error_pp()));
            assert!((got - expected).abs() < 6e-4, "{suite} {simulator}: {got}");
        }
    }

    #[test]
    fn embedded_associativity_and_parallel_rows_give_the_published_means() {
        assert_eq!(assoc_points().len(), 2100);
        let overall = mean(assoc_points().iter().map(AssocPoint::error_pp));
        assert!((overall - 0.792).abs() < 6e-4, "{overall}");
        for (threads, expected) in [(2, 1.31), (4, 1.26), (8, 1.53)] {
            let got = mean(
                parallel_rows()
                    .iter()
                    .filter(|r| r.threads == threads)
                    .map(|r| r.model_vs_hw_pp),
            );
            assert!((got - expected).abs() < 6e-3, "T={threads}: {got}");
        }
    }

    #[test]
    fn embedded_parallel_curves_give_the_published_errors() {
        for row in parallel_rows() {
            // The file has no point at size 0, where both curves are 1.
            let errors: Vec<f64> = parallel_curves()
                .iter()
                .filter(|p| p.kernel == row.kernel && p.threads == row.threads)
                .map(|p| 100.0 * (p.model - p.hardware).abs())
                .collect();
            let got = errors.iter().sum::<f64>() / (errors.len() + 1) as f64;
            assert!((got - row.model_vs_hw_pp).abs() < 0.01, "{} {}: {got}", row.kernel, row.threads);
        }
    }

    #[test]
    fn remaining_reference_files_are_complete() {
        assert_eq!(hardware_rows().len(), 42);
        assert_eq!(size_scaling().len(), 10);
        assert!(!item_seconds().is_empty());
    }
}
