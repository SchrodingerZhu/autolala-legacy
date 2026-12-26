pub mod catalog;
mod cpus;
pub mod curve;
pub mod runner;

use std::path::Path;
use std::sync::mpsc::Sender;

use anyhow::Result;

use crate::cancel::CancelHandle;
use crate::db::StateDb;
use crate::types::{
    DatasetId, DatasetOverview, EnvInfo, ParallelConfig, PlotArtifact, RunMode, StageSpec,
    WorkerEvent,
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
