//! Run all datasets in one pass, with a time estimate and a report.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Sender};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::Result;

use crate::cancel::CancelHandle;
use crate::datasets;
use crate::datasets::catalog::stage_workers;
use crate::db::StateDb;
use crate::reference;
use crate::report::Report;
use crate::types::{DatasetId, EnvInfo, ParallelConfig, RunMode, StageStatus, WorkerEvent};

/// Hardware threads of the AMD Ryzen 9 9950X that `item-seconds.csv` was measured on.
const CALIBRATION_THREADS: f64 = 32.0;
/// Seconds for an item that the calibration run does not contain.
const UNKNOWN_ITEM_SECONDS: f64 = 10.0;
/// The weight of the assumed speed against the measured items, so that the first short items do not
/// change the estimate of the complete run too much.
const ASSUMED_SECONDS: f64 = 30.0;

/// Least time between two reports while a step runs.
const LIVE_REPORT_INTERVAL: Duration = Duration::from_secs(10);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Scope {
    /// The quick check first, for early results, and then the complete data of the paper.
    #[default]
    Everything,
    Quick,
    Full,
}

impl Scope {
    pub const ALL: [Self; 3] = [Self::Everything, Self::Quick, Self::Full];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Everything => "Quick check, then full",
            Self::Quick => "Quick check only",
            Self::Full => "Full only",
        }
    }

    pub const fn next(self) -> Self {
        match self {
            Self::Everything => Self::Quick,
            Self::Quick => Self::Full,
            Self::Full => Self::Everything,
        }
    }

    pub const fn modes(self) -> &'static [RunMode] {
        match self {
            Self::Everything => &[RunMode::Quick, RunMode::Full],
            Self::Quick => &[RunMode::Quick],
            Self::Full => &[RunMode::Full],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Step {
    pub mode: RunMode,
    pub dataset: DatasetId,
}

/// Steps for `datasets` in the order of `scope`.
pub fn plan(scope: Scope, datasets: &[DatasetId]) -> Vec<Step> {
    scope
        .modes()
        .iter()
        .flat_map(|&mode| datasets.iter().map(move |&dataset| Step { mode, dataset }))
        .collect()
}

#[derive(Debug, Clone)]
pub struct StepEstimate {
    pub step: Step,
    /// Time for the whole step.
    pub total_seconds: f64,
    /// Time for the items that are not completed yet.
    pub remaining_seconds: f64,
    pub done_items: usize,
    pub total_items: usize,
}

#[derive(Debug, Clone, Default)]
pub struct Estimate {
    pub steps: Vec<StepEstimate>,
}

impl Estimate {
    pub fn remaining_seconds(&self) -> f64 {
        self.steps.iter().map(|s| s.remaining_seconds).sum()
    }

    /// The part for `steps`.
    pub fn only(&self, steps: &[Step]) -> Self {
        Self { steps: self.steps.iter().filter(|s| steps.contains(&s.step)).cloned().collect() }
    }

    pub fn done_items(&self) -> usize {
        self.steps.iter().map(|s| s.done_items).sum()
    }

    pub fn total_items(&self) -> usize {
        self.steps.iter().map(|s| s.total_items).sum()
    }

    pub fn total_seconds(&self) -> f64 {
        self.steps.iter().map(|s| s.total_seconds).sum()
    }

    /// Time until the first complete report, which is the end of the quick steps.
    pub fn first_results_seconds(&self) -> f64 {
        let first = self.steps.first().map(|s| s.step.mode);
        self.steps
            .iter()
            .filter(|s| Some(s.step.mode) == first)
            .map(|s| s.remaining_seconds)
            .sum()
    }

    /// Fraction of the expected time that is done.
    pub fn progress(&self) -> f64 {
        let total = self.total_seconds();
        if total <= 0.0 { 1.0 } else { (1.0 - self.remaining_seconds() / total).clamp(0.0, 1.0) }
    }
}

fn calibrated_seconds(step: Step, stage: &str, item: &str) -> f64 {
    reference::expected_item_seconds(step.mode, step.dataset, stage, item)
        .unwrap_or(UNKNOWN_ITEM_SECONDS)
}

/// Predicts the remaining time from the wall times of a calibration run. When items finish, it
/// scales them by the speed of this machine.
#[derive(Debug, Clone, Default)]
pub struct Estimator {
    expected: f64,
    observed: f64,
}

impl Estimator {
    /// Record a finished item. Items from a checkpoint take no time and must not be recorded.
    pub fn observe(&mut self, step: Step, stage: &str, item: &str, wall_seconds: f64) {
        self.expected += calibrated_seconds(step, stage, item);
        self.observed += wall_seconds;
    }

    fn slowdown(&self, env: &EnvInfo) -> f64 {
        let threads = env.effective_cpu_quota.unwrap_or(env.logical_cores).max(1) as f64;
        // Most items use one thread; only the sweeps gain from more threads.
        let assumed = (CALIBRATION_THREADS / threads).max(1.0).sqrt();
        (self.observed + assumed * ASSUMED_SECONDS) / (self.expected + ASSUMED_SECONDS)
    }

    pub fn estimate(
        &self,
        steps: &[Step],
        env: &EnvInfo,
        cfg: &ParallelConfig,
        db: &StateDb,
    ) -> Result<Estimate> {
        let slowdown = self.slowdown(env);
        let steps = steps
            .iter()
            .map(|&step| {
                let (mut total, mut remaining) = (HashMap::new(), HashMap::new());
                let (mut done_items, mut total_items) = (0, 0);
                for stage in datasets::stages_for(step.dataset, step.mode) {
                    let workers = stage_workers(step.dataset, &stage.id, cfg);
                    let (mut all, mut open) = (Vec::new(), Vec::new());
                    let finished: Vec<String> = db
                        .load_stage_checkpoints(step.dataset, step.mode, &stage.id)?
                        .into_iter()
                        .filter(|c| {
                            matches!(c.status, StageStatus::Completed | StageStatus::Skipped)
                        })
                        .map(|c| c.item_key)
                        .collect();
                    for item in &stage.items {
                        let seconds = slowdown * calibrated_seconds(step, &stage.id, item);
                        all.push(seconds);
                        if finished.contains(item) {
                            done_items += 1;
                        } else {
                            open.push(seconds);
                        }
                    }
                    total_items += stage.items.len();
                    total.insert(stage.id.clone(), stage_seconds(&all, workers));
                    remaining.insert(stage.id, stage_seconds(&open, workers));
                }
                Ok(StepEstimate {
                    step,
                    total_seconds: step_seconds(step.dataset, &total),
                    remaining_seconds: step_seconds(step.dataset, &remaining),
                    done_items,
                    total_items,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Estimate { steps })
    }
}

fn stage_seconds(items: &[f64], workers: usize) -> f64 {
    let longest = items.iter().copied().fold(0.0, f64::max);
    longest.max(items.iter().sum::<f64>() / workers as f64)
}

fn step_seconds(dataset: DatasetId, stages: &HashMap<String, f64>) -> f64 {
    let sum: f64 = stages.values().sum();
    if dataset != DatasetId::FaAccuracy {
        return sum;
    }
    // The derivations run next to the simulations.
    let predict = stages.get("predict").copied().unwrap_or(0.0);
    let simulate = ["cachegrind", "dinero"].iter().filter_map(|s| stages.get(*s)).sum::<f64>();
    sum - predict.min(simulate)
}

#[derive(Debug)]
pub enum SessionEvent {
    StepStarted { index: usize, step: Step },
    Worker { step: Step, event: WorkerEvent },
    /// `error` is set when the step failed. The session continues with the next step.
    StepFinished { index: usize, step: Step, error: Option<String> },
    /// Results so far, while a step runs.
    PartialReport { report: Box<Report> },
    /// Results after a step. `html` is the written page.
    ReportUpdated { report: Box<Report>, html: PathBuf },
    Finished { failed: Vec<Step>, canceled: bool },
}

pub fn report_dir(env: &EnvInfo) -> PathBuf {
    env.work_dir.join("report")
}

/// Run `steps` in order and update the report after each one. A failed step does not stop the
/// others: the report shows what is missing, and a second run repeats only the failed items.
pub fn run(
    steps: &[Step],
    env: &EnvInfo,
    cfg: &ParallelConfig,
    db_path: &Path,
    events: &Sender<SessionEvent>,
    cancel: &CancelHandle,
) -> Vec<Step> {
    let mut failed = Vec::new();
    for (index, &step) in steps.iter().enumerate() {
        if cancel.is_canceled() {
            break;
        }
        let _ = events.send(SessionEvent::StepStarted { index, step });
        let cfg = ParallelConfig { run_mode: step.mode, ..cfg.clone() };
        let (tx, rx) = mpsc::channel();
        let result = thread::scope(|scope| {
            scope.spawn(|| {
                let mut updated = Instant::now();
                for event in rx {
                    let finished = matches!(event, WorkerEvent::ItemFinished { .. });
                    let _ = events.send(SessionEvent::Worker { step, event });
                    if finished && updated.elapsed() >= LIVE_REPORT_INTERVAL {
                        let report = Box::new(Report::build(env));
                        let _ = events.send(SessionEvent::PartialReport { report });
                        updated = Instant::now();
                    }
                }
            });
            datasets::run_dataset(step.dataset, env, &cfg, db_path, tx, cancel.clone())
        });
        if cancel.is_canceled() {
            break;
        }
        let error = result.err().map(|e| format!("{e:#}"));
        if error.is_some() {
            failed.push(step);
        }
        let _ = events.send(SessionEvent::StepFinished { index, step, error });
        let report = Report::build(env);
        match report.write(&report_dir(env)) {
            Ok(html) => {
                let _ = events.send(SessionEvent::ReportUpdated { report: Box::new(report), html });
            }
            Err(err) => tracing::error!("failed to write the report: {err:#}"),
        }
    }
    let _ = events.send(SessionEvent::Finished {
        failed: failed.clone(),
        canceled: cancel.is_canceled(),
    });
    failed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::default_parallel_config;

    #[test]
    fn everything_starts_with_the_quick_steps() {
        let steps = plan(Scope::Everything, &DatasetId::ALL);
        assert_eq!(steps.len(), 2 * DatasetId::ALL.len());
        assert!(steps[..DatasetId::ALL.len()].iter().all(|s| s.mode == RunMode::Quick));
        assert!(steps[DatasetId::ALL.len()..].iter().all(|s| s.mode == RunMode::Full));
    }

    #[test]
    fn a_slow_machine_increases_the_estimate() {
        let env = EnvInfo::for_tests();
        let cfg = default_parallel_config(&env);
        let db = StateDb::open_in_memory().unwrap();
        let steps = plan(Scope::Everything, &DatasetId::ALL);
        let mut estimator = Estimator::default();
        let first = estimator.estimate(&steps, &env, &cfg, &db).unwrap();
        assert!(first.first_results_seconds() < first.remaining_seconds());
        assert!(first.progress().abs() < 1e-9);

        let step = Step { mode: RunMode::Full, dataset: DatasetId::FaAccuracy };
        let expected = calibrated_seconds(step, "predict", "polybench/covariance");
        let mut slowdown_after = |items: usize| {
            for _ in 0..items {
                estimator.observe(step, "predict", "polybench/covariance", 2.0 * expected);
            }
            let now = estimator.estimate(&steps, &env, &cfg, &db).unwrap();
            now.remaining_seconds() / first.remaining_seconds()
        };
        assert!((1.0..1.95).contains(&slowdown_after(1)));
        assert!((slowdown_after(1000) - 2.0).abs() < 0.01);
    }

    #[test]
    fn a_stage_is_not_faster_than_its_longest_item() {
        assert_eq!(stage_seconds(&[10.0, 1.0, 1.0], 8), 10.0);
        assert_eq!(stage_seconds(&[4.0, 4.0, 4.0], 2), 6.0);
        assert_eq!(stage_seconds(&[], 4), 0.0);
    }
}
