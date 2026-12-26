pub mod catalog;
pub mod metrics;
pub mod runner;

use std::path::Path;
use std::sync::mpsc::Sender;

use anyhow::Result;

use crate::cancel::CancelHandle;
use crate::db::StateDb;
use crate::types::{
    CurveSeries, DatasetId, DatasetOverview, EnvInfo, MetricComparison, ParallelConfig,
    PlotArtifact, RunMode, StageSpec, WorkerEvent,
};

pub fn stages_for(dataset: DatasetId, mode: RunMode) -> Vec<StageSpec> {
    catalog::stages_for(dataset, mode)
}

pub fn default_plots_for(dataset: DatasetId, mode: RunMode, env: &EnvInfo) -> Vec<PlotArtifact> {
    catalog::default_plots_for(dataset, mode, env)
}

pub fn build_overview(
    dataset: DatasetId,
    mode: RunMode,
    env: &EnvInfo,
    db: &StateDb,
) -> Result<DatasetOverview> {
    runner::build_overview(dataset, mode, env, db)
}

pub fn run_dataset(
    dataset: DatasetId,
    env: &EnvInfo,
    cfg: &ParallelConfig,
    db_path: &Path,
    tx: Sender<WorkerEvent>,
    cancel: CancelHandle,
) -> Result<()> {
    runner::run_dataset(dataset, env, cfg, db_path, tx, cancel)
}

pub fn compute_metrics(
    dataset: DatasetId,
    mode: RunMode,
    env: &EnvInfo,
    is_partial: bool,
) -> Result<(Vec<MetricComparison>, Vec<CurveSeries>)> {
    metrics::compute_metrics(dataset, mode, env, is_partial)
}

pub fn load_reference_metrics(dataset: DatasetId, env: &EnvInfo) -> Vec<MetricComparison> {
    metrics::load_reference_metrics(dataset, env)
}
