use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc::Sender};
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use chrono::Utc;
use rusqlite::{Connection, OpenFlags};
use serde_json::Value;

use crate::cancel::{CancelHandle, CanceledError, is_canceled_error};

use crate::datasets::catalog::{
    ASSOC_CONV_MAX_POINTS, BLOCK_BYTES, ELEMENTS_PER_BLOCK, LL_ASSOC, LL_BYTES, MAX_CACHE_BYTES,
    ROW_ALIGN, assocs_for, cachegrind_sizes, cost_mrc_repeats, dataset_work_dir, dinero_sizes,
    kernel_mlir_path, kernels_for, parallel_kernel_mlir_path, parallel_threads_for, set_counts_for,
    stages_for,
};
use crate::datasets::metrics::{compute_metrics, smith_assoc_miss_ratio};
use crate::db::{StateDb, sha256_file};
use crate::types::{
    CheckpointRecord, DatasetId, EnvInfo, LogLevel, ParallelConfig, PlotArtifact, RunMode,
    StageProgress, StageSpec, StageStatus, WorkerEvent,
};

const MAX_SHA256_BYTES: u64 = 64 * 1024 * 1024; // 64 MiB cap so huge binaries/traces aren't hashed

/// Run a complete dataset pipeline (Quick or Full) with per-item SQLite checkpointing,
/// bounded worker pools, cancellation checks, live ETA, and live partial metrics.
pub fn run_dataset(
    dataset: DatasetId,
    env: &EnvInfo,
    cfg: &ParallelConfig,
    db_path: &Path,
    tx: Sender<WorkerEvent>,
    cancel: CancelHandle,
) -> Result<()> {
    let mode = cfg.run_mode;
    let db = StateDb::open(db_path)
        .with_context(|| format!("failed to open state DB at {}", db_path.display()))?;
    let _ = db.recover_interrupted_items();
    let run_id = db.start_run(dataset, mode, env, cfg)?;

    let work_dir = dataset_work_dir(env, mode, dataset);
    fs::create_dir_all(&work_dir)
        .with_context(|| format!("failed to create work dir {}", work_dir.display()))?;

    let specs = stages_for(dataset, mode);
    let initial_stages = build_initial_stage_progress(dataset, mode, &specs, &db);
    let _ = tx.send(WorkerEvent::RunStarted {
        dataset,
        mode,
        stages: initial_stages,
    });

    let symbolica_license = std::env::var("SYMBOLICA_LICENSE")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .or_else(|| {
            db.load_setting("symbolica_license")
                .ok()
                .flatten()
                .filter(|v| !v.trim().is_empty())
        });

    let ctx = RunContext {
        dataset,
        mode,
        env,
        cfg,
        work_dir: &work_dir,
        db: Mutex::new(db),
        tx: Mutex::new(tx),
        cancel,
        build_locks: Mutex::new(HashMap::new()),
        symbolica_license,
    };

    ctx.log(
        LogLevel::Info,
        format!(
            "Starting {} [{}] into {}",
            dataset.display_name(),
            mode.label(),
            work_dir.display()
        ),
    );

    let outcome = match dataset {
        DatasetId::FaAccuracy => run_fa_accuracy(&ctx, &specs),
        DatasetId::Associativity => run_associativity(&ctx, &specs),
        DatasetId::Cost => run_cost(&ctx, &specs),
        DatasetId::ParallelHw => run_parallel_hw(&ctx, &specs),
        DatasetId::HwCounters => run_hw_counters(&ctx, &specs),
    };

    // Always compute & persist final (or partial on failure/cancel) metrics
    let canceled = ctx.is_canceled();
    let run_ok = outcome.is_ok() && !canceled;
    let final_is_partial = !run_ok;
    if !canceled
        && let Ok((metrics, curves)) = compute_metrics(dataset, mode, env, final_is_partial)
        && !metrics.is_empty()
    {
        if let Ok(db_guard) = ctx.db.lock() {
            let _ = db_guard.save_metrics(dataset, mode, &metrics);
        }
        let summary = format!(
            "{} metrics updated ({})",
            dataset.short_name(),
            if final_is_partial { "partial" } else { "final" }
        );
        ctx.emit(WorkerEvent::PartialMetrics {
            dataset,
            metrics,
            partial_curves: curves,
            summary,
        });
    }

    // Refresh plot artifacts and persist them (skip unnecessary work on cancel)
    if !canceled {
        ctx.sync_plots();
    }

    let (final_status, summary) = match (&outcome, canceled) {
        (_, true) => (
            StageStatus::Pending,
            "Stopped by user; completed items are safely checkpointed for resume.".to_string(),
        ),
        (Ok(msg), false) => (StageStatus::Completed, msg.clone()),
        (Err(err), false) => (StageStatus::Failed, format!("{err:#}")),
    };

    if let Ok(db_guard) = ctx.db.lock() {
        let _ = db_guard.finish_run(run_id, final_status, Some(&summary));
    }

    ctx.emit(WorkerEvent::DatasetFinished {
        dataset,
        ok: run_ok,
        summary: summary.clone(),
    });

    if canceled {
        // Already emitted a clean stopped `DatasetFinished` event; avoid triggering a duplicate
        // error banner in callers.
        return Ok(());
    }
    outcome.map(|_| ())
}

struct RunContext<'a> {
    dataset: DatasetId,
    mode: RunMode,
    env: &'a EnvInfo,
    cfg: &'a ParallelConfig,
    work_dir: &'a Path,
    db: Mutex<StateDb>,
    tx: Mutex<Sender<WorkerEvent>>,
    cancel: CancelHandle,
    build_locks: Mutex<HashMap<String, Arc<Mutex<()>>>>,
    symbolica_license: Option<String>,
}

impl<'a> RunContext<'a> {
    fn apply_symbolica_env(&self, cmd: &mut Command) {
        cmd.env("SYMBOLICA_HIDE_BANNER", "1");
        if let Some(key) = &self.symbolica_license {
            cmd.env("SYMBOLICA_LICENSE", key);
        }
    }
}

struct ItemOutput {
    output_path: Option<PathBuf>,
    note: Option<String>,
    exit_code: Option<i32>,
}

impl ItemOutput {
    fn ok(path: Option<PathBuf>) -> Self {
        Self {
            output_path: path,
            note: None,
            exit_code: Some(0),
        }
    }

    fn with_note(path: Option<PathBuf>, note: impl Into<String>) -> Self {
        Self {
            output_path: path,
            note: Some(note.into()),
            exit_code: Some(0),
        }
    }
}

impl<'a> RunContext<'a> {
    fn is_canceled(&self) -> bool {
        self.cancel.is_canceled()
    }

    fn run_checked(&self, cmd: &mut Command, label: &str) -> Result<String> {
        self.cancel.run_checked(cmd, label)
    }

    fn emit(&self, ev: WorkerEvent) {
        if let Ok(tx) = self.tx.lock() {
            let _ = tx.send(ev);
        }
    }

    fn log(&self, level: LogLevel, text: impl Into<String>) {
        self.emit(WorkerEvent::LogLine {
            dataset: Some(self.dataset),
            level,
            text: text.into(),
        });
    }

    fn build_lock(&self, key: &str) -> Arc<Mutex<()>> {
        if let Ok(mut map) = self.build_locks.lock() {
            return Arc::clone(
                map.entry(key.to_string())
                    .or_insert_with(|| Arc::new(Mutex::new(()))),
            );
        }
        Arc::new(Mutex::new(()))
    }

    fn emit_live_partial(&self, label: &str) {
        if let Ok((metrics, curves)) = compute_metrics(self.dataset, self.mode, self.env, true)
            && !metrics.is_empty()
        {
            if let Ok(db_guard) = self.db.lock() {
                let _ = db_guard.save_metrics(self.dataset, self.mode, &metrics);
            }
            self.emit(WorkerEvent::PartialMetrics {
                dataset: self.dataset,
                metrics,
                partial_curves: curves,
                summary: label.to_string(),
            });
        }
    }

    fn sync_plots(&self) {
        let plots = crate::datasets::catalog::default_plots_for(self.dataset, self.mode, self.env);
        for plot in plots {
            if let Ok(db_guard) = self.db.lock() {
                let _ = db_guard.save_plot_artifact(&plot);
            }
            if plot.reproduced_png.is_some() || plot.reproduced_pdf.is_some() {
                self.emit(WorkerEvent::PlotUpdated {
                    dataset: self.dataset,
                    artifact: plot,
                });
            }
        }
    }

    /// Resolve an executable path using `EnvInfo.tools`, then `<repo_root>/target/release/`,
    /// then `PATH`.
    fn tool(&self, names: &[&str], target_rel: Option<&str>) -> PathBuf {
        for &name in names {
            if let Some(p) = self.env.tool_path(name)
                && p.exists()
            {
                return p.clone();
            }
        }
        if let Some(rel) = target_rel {
            let cand = self.env.repo_root.join("target").join("release").join(rel);
            if cand.exists() {
                return cand;
            }
        }
        if names.contains(&"dineroIV") {
            let nix_cand = self.env.repo_root.join("result").join("bin").join("dineroIV");
            if nix_cand.exists() {
                return nix_cand;
            }
        }
        PathBuf::from(names.first().copied().unwrap_or(""))
    }

    fn ensure_fa_prediction(&self, suite: &str, kernel: &str) -> Result<PathBuf> {
        let existing = self.fa_prediction_path(suite, kernel);
        if existing.exists() {
            return Ok(existing);
        }
        let lock_key = if self.symbolica_license.is_some() {
            format!("fa-pred:{suite}/{kernel}")
        } else {
            // Serialize unlicensed Symbolica analyzer calls across worker threads.
            "fa-pred:symbolica-serial".to_string()
        };
        let lock = self.build_lock(&lock_key);
        let _guard = lock
            .lock()
            .map_err(|_| anyhow!("FA prediction lock poisoned"))?;
        let existing = self.fa_prediction_path(suite, kernel);
        if existing.exists() {
            return Ok(existing);
        }
        let target_dir = self
            .env
            .work_dir
            .join(self.mode.as_str())
            .join(DatasetId::FaAccuracy.as_str())
            .join("predictions")
            .join(suite);
        fs::create_dir_all(&target_dir)?;
        let out = target_dir.join(format!("{kernel}.json"));
        let tmp = target_dir.join(format!("{kernel}.json.tmp"));
        let analyzer = self.tool(&["analyzer"], Some("analyzer"));
        let input = kernel_mlir_path(&self.env.repo_root, suite, kernel);
        let mut cmd = Command::new(&analyzer);
        self.apply_symbolica_env(&mut cmd);
        cmd.args(["-i"])
            .arg(&input)
            .args(["--json", "-o"])
            .arg(&tmp)
            .args([
                "barvinok",
                &format!("--block-size={ELEMENTS_PER_BLOCK}"),
                "--barvinok-arg=--approximation-method=scale",
                "--infinite-repeat",
            ]);
        self.run_checked(&mut cmd, &format!("auto-derive FA prediction {suite}/{kernel}"))?;
        fs::rename(&tmp, &out)?;
        Ok(out)
    }

    fn fa_predictions_root(&self) -> PathBuf {
        let repro = self
            .env
            .work_dir
            .join(self.mode.as_str())
            .join(DatasetId::FaAccuracy.as_str())
            .join("predictions");
        if repro.exists() {
            repro
        } else {
            self.env.repo_root.join("new-data").join("predictions")
        }
    }

    fn fa_prediction_path(&self, suite: &str, kernel: &str) -> PathBuf {
        let repro = self
            .env
            .work_dir
            .join(self.mode.as_str())
            .join(DatasetId::FaAccuracy.as_str())
            .join("predictions")
            .join(suite)
            .join(format!("{kernel}.json"));
        if repro.exists() {
            repro
        } else {
            self.env
                .repo_root
                .join("new-data")
                .join("predictions")
                .join(suite)
                .join(format!("{kernel}.json"))
        }
    }

    /// Execute a stage's items across a bounded worker pool with SQLite checkpoint recovery,
    /// cancellation support, live ETA calculation, and optional post-item callback.
    fn run_stage<F, P>(
        &self,
        spec: &StageSpec,
        max_workers: usize,
        work_fn: F,
        post_item_fn: P,
    ) -> Result<()>
    where
        F: Fn(&str) -> Result<ItemOutput> + Sync,
        P: Fn(&str, usize, usize) + Sync,
    {
        let total = spec.items.len();
        let stage_start = Instant::now();
        self.emit(WorkerEvent::StageStarted {
            dataset: self.dataset,
            stage_id: spec.id.clone(),
            total_items: total,
        });

        let workers = max_workers.clamp(1, total.max(1));
        let next_idx = AtomicUsize::new(0);
        let completed_cnt = AtomicUsize::new(0);
        let failed_cnt = AtomicUsize::new(0);
        let timing_state = Mutex::new((0usize, 0.0_f64)); // (executed_non_cached, total_wall_secs)
        let first_error: Mutex<Option<String>> = Mutex::new(None);

        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| loop {
                    if self.is_canceled() {
                        break;
                    }
                    let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                    if idx >= total {
                        break;
                    }
                    let item_key = &spec.items[idx];

                    // Checkpoint recovery: skip items already completed whose output exists on disk
                    let cached = self
                        .db
                        .lock()
                        .ok()
                        .and_then(|db| {
                            db.is_item_completed(self.dataset, self.mode, &spec.id, item_key)
                                .ok()
                        })
                        .unwrap_or(false);
                    if cached {
                        let done = completed_cnt.fetch_add(1, Ordering::Relaxed) + 1;
                        let eta = compute_eta(&timing_state, done, failed_cnt.load(Ordering::Relaxed), total, workers);
                        self.emit(WorkerEvent::ItemFinished {
                            dataset: self.dataset,
                            stage_id: spec.id.clone(),
                            item_key: item_key.clone(),
                            ok: true,
                            wall_secs: 0.0,
                            completed: done,
                            total,
                            eta_secs: eta,
                            note: Some("cached/checkpointed".to_string()),
                        });
                        post_item_fn(item_key, done, total);
                        continue;
                    }

                    let started_at = Utc::now();
                    if let Ok(db) = self.db.lock() {
                        let _ = db.mark_item_started(self.dataset, self.mode, &spec.id, item_key);
                    }
                    self.emit(WorkerEvent::ItemStarted {
                        dataset: self.dataset,
                        stage_id: spec.id.clone(),
                        item_key: item_key.clone(),
                        completed: completed_cnt.load(Ordering::Relaxed),
                        total,
                    });

                    let item_t0 = Instant::now();
                    let res = work_fn(item_key);
                    let wall_secs = item_t0.elapsed().as_secs_f64();

                    if let Ok(mut st) = timing_state.lock() {
                        st.0 += 1;
                        st.1 += wall_secs;
                    }

                    match res {
                        Ok(out) => {
                            let sha256 = out.output_path.as_deref().and_then(maybe_sha256);
                            let rec = CheckpointRecord {
                                dataset: self.dataset,
                                mode: self.mode,
                                stage_id: spec.id.clone(),
                                item_key: item_key.clone(),
                                status: StageStatus::Completed,
                                started_at: Some(started_at),
                                finished_at: Some(Utc::now()),
                                wall_seconds: Some(wall_secs),
                                exit_code: out.exit_code,
                                output_path: out
                                    .output_path
                                    .as_ref()
                                    .map(|p| p.to_string_lossy().into_owned()),
                                sha256,
                                error_msg: None,
                            };
                            if let Ok(db) = self.db.lock() {
                                let _ = db.mark_item_finished(&rec);
                            }
                            let done = completed_cnt.fetch_add(1, Ordering::Relaxed) + 1;
                            let eta = compute_eta(
                                &timing_state,
                                done,
                                failed_cnt.load(Ordering::Relaxed),
                                total,
                                workers,
                            );
                            self.emit(WorkerEvent::ItemFinished {
                                dataset: self.dataset,
                                stage_id: spec.id.clone(),
                                item_key: item_key.clone(),
                                ok: true,
                                wall_secs,
                                completed: done,
                                total,
                                eta_secs: eta,
                                note: out.note,
                            });
                            post_item_fn(item_key, done, total);
                        }
                        Err(err) if self.is_canceled() || is_canceled_error(&err) => {
                            // User stopped the run: revert this interrupted item to Pending
                            // rather than recording a permanent failure.
                            if let Ok(db) = self.db.lock() {
                                let _ = db.reset_running_item(
                                    self.dataset,
                                    self.mode,
                                    &spec.id,
                                    item_key,
                                );
                            }
                            break;
                        }
                        Err(err) => {
                            let err_text = format!("{err:#}");
                            let rec = CheckpointRecord {
                                dataset: self.dataset,
                                mode: self.mode,
                                stage_id: spec.id.clone(),
                                item_key: item_key.clone(),
                                status: StageStatus::Failed,
                                started_at: Some(started_at),
                                finished_at: Some(Utc::now()),
                                wall_seconds: Some(wall_secs),
                                exit_code: Some(1),
                                output_path: None,
                                sha256: None,
                                error_msg: Some(err_text.clone()),
                            };
                            if let Ok(db) = self.db.lock() {
                                let _ = db.mark_item_finished(&rec);
                            }
                            let fails = failed_cnt.fetch_add(1, Ordering::Relaxed) + 1;
                            let done = completed_cnt.load(Ordering::Relaxed);
                            let eta = compute_eta(&timing_state, done, fails, total, workers);
                            self.emit(WorkerEvent::ItemFinished {
                                dataset: self.dataset,
                                stage_id: spec.id.clone(),
                                item_key: item_key.clone(),
                                ok: false,
                                wall_secs,
                                completed: done,
                                total,
                                eta_secs: eta,
                                note: Some(err_text.clone()),
                            });
                            self.log(
                                LogLevel::Error,
                                format!("Stage `{}` item `{item_key}` failed: {err_text}", spec.id),
                            );
                            if let Ok(mut first) = first_error.lock()
                                && first.is_none()
                            {
                                *first = Some(format!("{}/{}: {}", spec.id, item_key, err_text));
                            }
                        }
                    }
                });
            }
        });

        let elapsed = stage_start.elapsed().as_secs_f64();
        let fails = failed_cnt.load(Ordering::Relaxed);
        let stage_status = if self.is_canceled() {
            StageStatus::Pending
        } else if fails > 0 {
            StageStatus::Failed
        } else {
            StageStatus::Completed
        };
        self.emit(WorkerEvent::StageFinished {
            dataset: self.dataset,
            stage_id: spec.id.clone(),
            status: stage_status,
            elapsed_secs: elapsed,
        });

        if self.is_canceled() {
            return Err(CanceledError(format!("stage `{}`", spec.id)).into());
        }
        if fails > 0 {
            let sample = first_error
                .lock()
                .ok()
                .and_then(|g| g.clone())
                .unwrap_or_else(|| "unknown error".to_string());
            bail!(
                "stage `{}` had {fails}/{total} failed items (first error: {sample})",
                spec.id
            );
        }
        Ok(())
    }

    fn skip_stage(&self, spec: &StageSpec, reason: &str) {
        let total = spec.items.len();
        self.emit(WorkerEvent::StageStarted {
            dataset: self.dataset,
            stage_id: spec.id.clone(),
            total_items: total,
        });
        for (idx, item_key) in spec.items.iter().enumerate() {
            let rec = CheckpointRecord {
                dataset: self.dataset,
                mode: self.mode,
                stage_id: spec.id.clone(),
                item_key: item_key.clone(),
                status: StageStatus::Skipped,
                started_at: Some(Utc::now()),
                finished_at: Some(Utc::now()),
                wall_seconds: Some(0.0),
                exit_code: Some(0),
                output_path: None,
                sha256: None,
                error_msg: Some(reason.to_string()),
            };
            if let Ok(db) = self.db.lock() {
                let _ = db.mark_item_finished(&rec);
            }
            self.emit(WorkerEvent::ItemFinished {
                dataset: self.dataset,
                stage_id: spec.id.clone(),
                item_key: item_key.clone(),
                ok: true,
                wall_secs: 0.0,
                completed: idx + 1,
                total,
                eta_secs: Some(0.0),
                note: Some(reason.to_string()),
            });
        }
        self.emit(WorkerEvent::StageFinished {
            dataset: self.dataset,
            stage_id: spec.id.clone(),
            status: StageStatus::Skipped,
            elapsed_secs: 0.0,
        });
    }
}

fn compute_eta(
    timing_state: &Mutex<(usize, f64)>,
    completed: usize,
    failed: usize,
    total: usize,
    workers: usize,
) -> Option<f64> {
    let remaining = total.saturating_sub(completed + failed);
    if remaining == 0 {
        return Some(0.0);
    }
    let (executed, total_wall) = timing_state.lock().ok().map(|g| *g)?;
    if executed == 0 {
        return None;
    }
    let avg_wall = total_wall / executed as f64;
    Some((avg_wall * remaining as f64) / workers.max(1) as f64)
}

fn maybe_sha256(path: &Path) -> Option<String> {
    let meta = fs::metadata(path).ok()?;
    if !meta.is_file() || meta.len() > MAX_SHA256_BYTES {
        return None;
    }
    sha256_file(path).ok()
}

fn build_initial_stage_progress(
    dataset: DatasetId,
    mode: RunMode,
    specs: &[StageSpec],
    db: &StateDb,
) -> Vec<StageProgress> {
    specs
        .iter()
        .map(|spec| {
            let cps = db
                .load_stage_checkpoints(dataset, mode, &spec.id)
                .unwrap_or_default();
            let item_set: HashSet<&str> = spec.items.iter().map(String::as_str).collect();
            let mut completed = 0usize;
            let mut failed = 0usize;
            let mut skipped = 0usize;
            let mut elapsed = 0.0_f64;

            for cp in cps {
                if !item_set.contains(cp.item_key.as_str()) {
                    continue;
                }
                elapsed += cp.wall_seconds.unwrap_or(0.0);
                match cp.status {
                    StageStatus::Completed => {
                        let exists = cp
                            .output_path
                            .as_deref()
                            .is_none_or(|p| Path::new(p).exists());
                        if exists {
                            completed += 1;
                        }
                    }
                    StageStatus::Skipped => skipped += 1,
                    StageStatus::Failed => failed += 1,
                    _ => {}
                }
            }
            let total = spec.items.len();
            let status = if total > 0 && skipped == total {
                StageStatus::Skipped
            } else if total > 0 && completed + skipped == total {
                StageStatus::Completed
            } else if failed > 0 {
                StageStatus::Failed
            } else {
                StageStatus::Pending
            };
            StageProgress {
                dataset,
                stage_id: spec.id.clone(),
                label: spec.label.clone(),
                status,
                completed_items: completed + skipped,
                failed_items: failed,
                total_items: total,
                current_item: None,
                elapsed_secs: elapsed,
                eta_secs: None,
                partial_note: None,
            }
        })
        .collect()
}

fn split_suite_kernel(item: &str) -> Result<(&str, &str)> {
    item.split_once('/')
        .ok_or_else(|| anyhow!("invalid suite/kernel item key `{item}`"))
}

fn tail_lines(text: &str, max_lines: usize) -> String {
    let lines: Vec<&str> = text.lines().collect();
    let start = lines.len().saturating_sub(max_lines);
    lines[start..].join(" | ")
}

/// Pipe a trace generator binary directly into `dineroIV` and parse `(fetches, misses)`.
fn run_dinero_pipe(
    exe: &Path,
    dinero: &Path,
    dsize: u64,
    assoc: usize,
    numsets_env: Option<usize>,
    cancel: &CancelHandle,
) -> Result<(u64, u64, f64)> {
    let t0 = Instant::now();
    let mut gen_cmd = Command::new(exe);
    let mut d4_cmd = Command::new(dinero);
    d4_cmd.args([
        "-l1-dsize",
        &dsize.to_string(),
        "-l1-dbsize",
        &BLOCK_BYTES.to_string(),
        "-l1-dassoc",
        &assoc.to_string(),
        "-l1-drepl",
        "l",
        "-l1-dfetch",
        "d",
        "-l1-dwalloc",
        "a",
        "-l1-dwback",
        "a",
        "-informat",
        "b",
    ]);
    if let Some(sets) = numsets_env {
        d4_cmd.env("D4_NUMSETS", sets.to_string());
    }

    let (gen_out, d4_out) = cancel.run_piped(
        &mut gen_cmd,
        &mut d4_cmd,
        &format!("dineroIV pipe {}", exe.display()),
    )?;
    let wall = t0.elapsed().as_secs_f64();

    if !gen_out.status.success() {
        bail!(
            "trace generator {} failed ({}): {}",
            exe.display(),
            gen_out.status.code().unwrap_or(-1),
            tail_lines(&String::from_utf8_lossy(&gen_out.stderr), 6)
        );
    }
    if !d4_out.status.success() {
        bail!(
            "dineroIV failed ({}): {}",
            d4_out.status.code().unwrap_or(-1),
            tail_lines(&String::from_utf8_lossy(&d4_out.stderr), 6)
        );
    }

    let stdout = String::from_utf8_lossy(&d4_out.stdout);
    let mut fetches = 0u64;
    let mut misses = 0u64;
    for line in stdout.lines() {
        if line.starts_with(" Demand Fetches") {
            if let Some(tok) = line.split_whitespace().nth(2) {
                fetches = tok.parse::<u64>().unwrap_or(0);
            }
        } else if line.starts_with(" Demand Misses")
            && let Some(tok) = line.split_whitespace().nth(2)
        {
            misses = tok.parse::<u64>().unwrap_or(0);
        }
    }
    if fetches == 0 {
        bail!("dineroIV reported 0 demand fetches for {}", exe.display());
    }
    Ok((fetches, misses, wall))
}

fn atomic_write_string(path: &Path, content: &str) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension(format!(
        "{}.tmp.{}",
        path.extension().and_then(|s| s.to_str()).unwrap_or("tmp"),
        std::process::id()
    ));
    fs::write(&tmp, content)?;
    fs::rename(&tmp, path)?;
    Ok(())
}

// ============================================================================
// Dataset 1: Fully Associative Accuracy
// ============================================================================

fn run_fa_accuracy(ctx: &RunContext<'_>, specs: &[StageSpec]) -> Result<String> {
    let analyzer = ctx.tool(&["analyzer"], Some("analyzer"));
    let runner = ctx.tool(&["cachegrind-runner"], Some("cachegrind-runner"));
    let dinero = ctx.tool(&["dineroIV"], None);
    let python = ctx.tool(&["python3"], None);

    let pred_dir = ctx.work_dir.join("predictions");
    let cg_dir = ctx.work_dir.join("cachegrind");
    let d4_dir = ctx.work_dir.join("dinero");
    fs::create_dir_all(pred_dir.join("einsum"))?;
    fs::create_dir_all(pred_dir.join("polybench"))?;
    fs::create_dir_all(cg_dir.join("items"))?;
    fs::create_dir_all(d4_dir.join("build"))?;

    let csv_lock = Mutex::new(());

    // Stage 1: predict
    let predict_spec = &specs[0];
    ctx.run_stage(
        predict_spec,
        ctx.cfg.analyzer_jobs.max(1),
        |item_key| {
            let (suite, kernel) = split_suite_kernel(item_key)?;
            let input = kernel_mlir_path(&ctx.env.repo_root, suite, kernel);
            let out = pred_dir.join(suite).join(format!("{kernel}.json"));
            let tmp = pred_dir.join(suite).join(format!("{kernel}.json.tmp"));
            let t0 = Instant::now();
            let mut cmd = Command::new(&analyzer);
            ctx.apply_symbolica_env(&mut cmd);
            cmd.args(["-i"])
                .arg(&input)
                .args(["--json", "-o"])
                .arg(&tmp)
                .args([
                    "barvinok",
                    &format!("--block-size={ELEMENTS_PER_BLOCK}"),
                    "--barvinok-arg=--approximation-method=scale",
                    "--infinite-repeat",
                ]);
            ctx.run_checked(&mut cmd, &format!("analyzer {item_key}"))?;
            fs::rename(&tmp, &out)?;
            let wall = t0.elapsed().as_secs_f64();
            let timing_item = pred_dir.join(suite).join(format!("{kernel}.timing"));
            fs::write(&timing_item, format!("{suite},{kernel},{wall:.3},0\n"))?;
            Ok(ItemOutput::ok(Some(out)))
        },
        |_item, done, total| {
            if let Ok(_g) = csv_lock.lock() {
                let _ = assemble_fa_timing(&pred_dir, ctx.mode);
            }
            ctx.emit_live_partial(&format!("FA predictions: {done}/{total} kernels derived"));
        },
    )?;

    // Stage 2: cachegrind
    let cg_spec = &specs[1];
    let cg_sizes_csv: String = cachegrind_sizes(ctx.mode)
        .iter()
        .map(u64::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let cg_rayon = ctx.cfg.rayon_threads.max(ctx.cfg.sim_jobs).max(1);

    ctx.run_stage(
        cg_spec,
        1, // Saturate cores via RAYON_NUM_THREADS so individual kernels finish quickly for live partial metrics
        |item_key| {
            let (suite, kernel) = split_suite_kernel(item_key)?;
            let input = kernel_mlir_path(&ctx.env.repo_root, suite, kernel);
            let item_db = cg_dir.join("items").join(format!("{suite}-{kernel}.db"));
            let item_csv = cg_dir.join("items").join(format!("{suite}-{kernel}.csv"));
            let _ = fs::remove_file(&item_db);

            let mut cmd = Command::new(&runner);
            cmd.env("RAYON_NUM_THREADS", cg_rayon.to_string())
                .args(["-i"])
                .arg(&input)
                .args([
                    "-B",
                    &BLOCK_BYTES.to_string(),
                    "-C",
                    &MAX_CACHE_BYTES.to_string(),
                    "-b",
                    &BLOCK_BYTES.to_string(),
                    "-c",
                    &LL_BYTES.to_string(),
                    "-a",
                    &LL_ASSOC.to_string(),
                    "--row-align",
                    &ROW_ALIGN.to_string(),
                    "--cache-sizes",
                    &cg_sizes_csv,
                    "--no-cooldown",
                    "-d",
                ])
                .arg(&item_db);
            ctx.run_checked(&mut cmd, &format!("cachegrind {item_key}"))?;
            export_fa_cachegrind_db(&item_db, &item_csv, suite)?;
            Ok(ItemOutput::ok(Some(item_csv)))
        },
        |item, done, total| {
            if let Ok((suite, _)) = split_suite_kernel(item)
                && let Ok(_g) = csv_lock.lock()
            {
                let _ = assemble_suite_csv(
                    &cg_dir.join("items"),
                    &cg_dir.join(format!("{suite}.csv")),
                    suite,
                    "suite,kernel,cache_bytes,misses,total_access,wall_seconds",
                    ctx.mode,
                    DatasetId::FaAccuracy,
                );
            }
            ctx.emit_live_partial(&format!(
                "FA Cachegrind: {done}/{total} kernels simulated"
            ));
        },
    )?;

    // Stage 3: dinero
    let d4_spec = &specs[2];
    let mut d4_sizes = dinero_sizes(ctx.mode);
    d4_sizes.reverse(); // Largest FA capacities first

    ctx.run_stage(
        d4_spec,
        ctx.cfg.sim_jobs.max(1),
        |item_key| {
            let (suite, kernel) = split_suite_kernel(item_key)?;
            let input = kernel_mlir_path(&ctx.env.repo_root, suite, kernel);
            let exe = d4_dir.join("build").join(format!("{suite}-{kernel}"));
            let cxx = d4_dir.join("build").join(format!("{suite}-{kernel}.cxx"));
            let item_csv = d4_dir.join("build").join(format!("{suite}-{kernel}.csv"));

            if !exe.exists() {
                let mut cmd = Command::new(&runner);
                cmd.args(["-i"])
                    .arg(&input)
                    .args([
                        "-B",
                        &BLOCK_BYTES.to_string(),
                        "-C",
                        &MAX_CACHE_BYTES.to_string(),
                        "-b",
                        &BLOCK_BYTES.to_string(),
                        "-c",
                        &LL_BYTES.to_string(),
                        "-a",
                        &LL_ASSOC.to_string(),
                        "--row-align",
                        &ROW_ALIGN.to_string(),
                        "--emit-trace-program",
                    ])
                    .arg(&exe)
                    .args(["--dump-program"])
                    .arg(&cxx);
                ctx.run_checked(&mut cmd, &format!("emit dinero generator {item_key}"))?;
            }

            let mut rows = BTreeMap::<u64, String>::new();
            for &size in &d4_sizes {
                if ctx.is_canceled() {
                    return Err(CanceledError("dineroIV sweep".to_string()).into());
                }
                let assoc = (size / BLOCK_BYTES) as usize;
                let (fetches, misses, wall) =
                    run_dinero_pipe(&exe, &dinero, size, assoc, None, &ctx.cancel)?;
                rows.insert(
                    size,
                    format!("{suite},{kernel},{size},{misses},{fetches},{wall:.3}\n"),
                );
            }
            let mut content = String::new();
            for line in rows.values() {
                content.push_str(line);
            }
            atomic_write_string(&item_csv, &content)?;
            Ok(ItemOutput::ok(Some(item_csv)))
        },
        |item, done, total| {
            if let Ok((suite, _)) = split_suite_kernel(item)
                && let Ok(_g) = csv_lock.lock()
            {
                let _ = assemble_suite_csv(
                    &d4_dir.join("build"),
                    &d4_dir.join(format!("{suite}.csv")),
                    suite,
                    "suite,kernel,cache_bytes,misses,total_access,wall_seconds",
                    ctx.mode,
                    DatasetId::FaAccuracy,
                );
            }
            ctx.emit_live_partial(&format!("FA Dinero IV: {done}/{total} kernels simulated"));
        },
    )?;

    // Ensure suite CSVs are assembled even if every item was cached
    for suite in ["einsum", "polybench"] {
        let _ = assemble_suite_csv(
            &cg_dir.join("items"),
            &cg_dir.join(format!("{suite}.csv")),
            suite,
            "suite,kernel,cache_bytes,misses,total_access,wall_seconds",
            ctx.mode,
            DatasetId::FaAccuracy,
        );
        let _ = assemble_suite_csv(
            &d4_dir.join("build"),
            &d4_dir.join(format!("{suite}.csv")),
            suite,
            "suite,kernel,cache_bytes,misses,total_access,wall_seconds",
            ctx.mode,
            DatasetId::FaAccuracy,
        );
    }

    // Stage 4: summarize & plot
    let sum_spec = &specs[3];
    let scripts_dir = ctx.env.repo_root.join("new-data").join("scripts");
    ctx.run_stage(
        sum_spec,
        1,
        |item_key| match item_key {
            "summarize" => {
                let mut cmd = Command::new(&python);
                cmd.arg(scripts_dir.join("50-summarize.py"))
                    .env("NEWDATA_OUT", ctx.work_dir)
                    .env("ANALYZER", &analyzer)
                    .env("RUNNER", &runner)
                    .env("DINERO", &dinero);
                if let Err(err) = ctx.run_checked(&mut cmd, "50-summarize.py") {
                    if is_canceled_error(&err) {
                        return Err(err);
                    }
                    ctx.log(
                        LogLevel::Warn,
                        format!("50-summarize.py fallback triggered: {err:#}"),
                    );
                    write_fa_fallback_tables(ctx.work_dir, ctx.mode)?;
                }
                Ok(ItemOutput::ok(Some(
                    ctx.work_dir.join("tables").join("curves.csv"),
                )))
            }
            "plot" => {
                let fig_dir = ctx.work_dir.join("figures");
                fs::create_dir_all(&fig_dir)?;
                let plotted_ok = if ctx.mode == RunMode::Full {
                    let mut cmd = Command::new(&python);
                    cmd.arg(scripts_dir.join("60-plot.py"))
                        .env("NEWDATA_OUT", ctx.work_dir);
                    match ctx.run_checked(&mut cmd, "60-plot.py") {
                        Ok(_) => true,
                        Err(err) if is_canceled_error(&err) => return Err(err),
                        Err(_) => false,
                    }
                } else {
                    false
                };
                if !plotted_ok {
                    // Quick mode subset (or fallback): render only the completed kernels cleanly
                    if let Err(err) = render_fa_subset_plots(&python, ctx.work_dir, &ctx.cancel) {
                        if is_canceled_error(&err) {
                            return Err(err);
                        }
                        ctx.log(
                            LogLevel::Warn,
                            format!("FA subset matplotlib plot skipped ({err:#}); live TUI curves remain available."),
                        );
                    }
                }
                ctx.sync_plots();
                Ok(ItemOutput::ok(Some(fig_dir)))
            }
            other => bail!("unknown FA summarize_plot item `{other}`"),
        },
        |_item, _done, _total| {},
    )?;

    Ok(format!(
        "FA Accuracy [{}] completed ({} kernels)",
        ctx.mode.as_str(),
        kernels_for(DatasetId::FaAccuracy, ctx.mode).len()
    ))
}

fn assemble_fa_timing(pred_dir: &Path, mode: RunMode) -> Result<()> {
    let mut out = String::from("suite,kernel,wall_seconds,exit_code\n");
    for (suite, kernel) in kernels_for(DatasetId::FaAccuracy, mode) {
        let p = pred_dir.join(&suite).join(format!("{kernel}.timing"));
        if let Ok(line) = fs::read_to_string(&p) {
            out.push_str(&line);
        }
    }
    atomic_write_string(&pred_dir.join("timing.csv"), &out)
}

fn export_fa_cachegrind_db(db_path: &Path, csv_path: &Path, suite: &str) -> Result<()> {
    let conn = Connection::open_with_flags(db_path, OpenFlags::SQLITE_OPEN_READ_ONLY)
        .with_context(|| format!("failed to open cachegrind db {}", db_path.display()))?;
    let mut stmt = conn.prepare(
        "SELECT program, d1_cache_size, d1_miss_count, total_access, process_time \
         FROM records WHERE hashed = 0 ORDER BY program, d1_cache_size",
    )?;
    let mut rows = stmt.query([])?;
    let mut buf = String::new();
    while let Some(row) = rows.next()? {
        let program: String = row.get(0)?;
        let size: i64 = row.get(1)?;
        let misses: i64 = row.get(2)?;
        let total: i64 = row.get(3)?;
        let ns: i64 = row.get(4)?;
        let name = normalize_program_name(&program);
        buf.push_str(&format!(
            "{suite},{name},{size},{misses},{total},{:.3}\n",
            ns as f64 / 1e9
        ));
    }
    atomic_write_string(csv_path, &buf)
}

fn assemble_suite_csv(
    items_dir: &Path,
    dest: &Path,
    suite: &str,
    header: &str,
    mode: RunMode,
    dataset: DatasetId,
) -> Result<()> {
    let mut buf = format!("{header}\n");
    for (s, kernel) in kernels_for(dataset, mode) {
        if s != suite {
            continue;
        }
        let item_path = items_dir.join(format!("{suite}-{kernel}.csv"));
        if let Ok(text) = fs::read_to_string(&item_path) {
            buf.push_str(&text);
        }
    }
    atomic_write_string(dest, &buf)
}

fn write_fa_fallback_tables(work_dir: &Path, mode: RunMode) -> Result<()> {
    use crate::datasets::metrics::MrcModel;
    let tables = work_dir.join("tables");
    fs::create_dir_all(&tables)?;
    let mut curves_buf =
        String::from("suite,kernel,source,cache_bytes,miss_ratio,misses,total_access\n");
    for (suite, kernel) in kernels_for(DatasetId::FaAccuracy, mode) {
        let mpath = work_dir
            .join("predictions")
            .join(&suite)
            .join(format!("{kernel}.json"));
        if let Some(m) = MrcModel::load(&mpath) {
            for (&t, &r) in m.turning_points.iter().zip(m.miss_ratio.iter()) {
                curves_buf.push_str(&format!(
                    "{suite},{kernel},model,{:.6},{:.8},,{:.0}\n",
                    t * BLOCK_BYTES as f64,
                    r.max(m.cold_floor),
                    m.total_access
                ));
            }
        }
        for sim in ["cachegrind", "dinero"] {
            let spath = work_dir.join(sim).join(format!("{suite}.csv"));
            if let Ok(mut rdr) = csv::Reader::from_path(&spath) {
                for rec in rdr.records().flatten() {
                    if rec.get(1) == Some(kernel.as_str())
                        && let (Some(sz), Some(m), Some(t)) = (
                            rec.get(2),
                            rec.get(3).and_then(|v| v.parse::<f64>().ok()),
                            rec.get(4).and_then(|v| v.parse::<f64>().ok()),
                        )
                        && t > 0.0
                    {
                        curves_buf.push_str(&format!(
                            "{suite},{kernel},{sim},{sz},{:.8},{:.0},{:.0}\n",
                            m / t,
                            m,
                            t
                        ));
                    }
                }
            }
        }
    }
    atomic_write_string(&tables.join("curves.csv"), &curves_buf)
}

fn render_fa_subset_plots(python: &Path, work_dir: &Path, cancel: &CancelHandle) -> Result<()> {
    let script = r##"
import csv, os
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(os.environ["NEWDATA_OUT"])
fig_dir = root / "figures"
fig_dir.mkdir(parents=True, exist_ok=True)
data = defaultdict(lambda: defaultdict(list))
with open(root / "tables" / "curves.csv") as f:
    for r in csv.DictReader(f):
        data[(r["suite"], r["kernel"])][r["source"]].append((float(r["cache_bytes"]), float(r["miss_ratio"])))

items = sorted(data.keys())
if not items:
    raise SystemExit(0)

ncols = min(4, len(items))
nrows = (len(items) + ncols - 1) // ncols
fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 2.0 * nrows), squeeze=False, sharex=True, sharey=True)
for ax, (suite, kernel) in zip(axes.flat, items):
    d = data[(suite, kernel)]
    ax.set_xscale("log", base=2)
    if d["model"]:
        pts = sorted(d["model"])
        xs = [p[0] for p in pts]
        ys = [100 * p[1] for p in pts]
        ax.step(xs, ys, where="post", color="#2a78d6", lw=1.4, label="model")
    if d["cachegrind"]:
        pts = sorted(d["cachegrind"])
        ax.plot([p[0] for p in pts], [100 * p[1] for p in pts], "o", ms=2.5, color="#3d3d3a", label="Cachegrind")
    if d["dinero"]:
        pts = sorted(d["dinero"])
        ax.plot([p[0] for p in pts], [100 * p[1] for p in pts], "D", ms=3.2, mfc="none", mec="#eb6834", label="Dinero IV")
    ax.set_title(kernel.replace("_pattern", "").replace("_", " "), fontsize=7)
    ax.set_ylim(0, 104)
    ax.grid(True, alpha=0.3)
for ax in axes.flat[len(items):]:
    ax.axis("off")
axes.flat[0].legend(fontsize=6, frameon=False)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(fig_dir / f"mrc-main.{ext}", dpi=180, bbox_inches="tight")
plt.close(fig)

# Error CDF for present Cachegrind points
errs = defaultdict(list)
for (suite, kernel), d in data.items():
    model = sorted(d["model"])
    if not model:
        continue
    for sz, sr in d["cachegrind"]:
        pr = model[0][1]
        for x, y in model:
            if x <= sz:
                pr = y
            else:
                break
        errs[suite].append(abs(pr - sr) * 100)
if errs:
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    colors = {"einsum": "#2a78d6", "polybench": "#eb6834"}
    for suite, xs in sorted(errs.items()):
        xs = np.sort(xs)
        ax.step(np.concatenate([[1e-4], xs]), np.concatenate([[0], np.arange(1, len(xs)+1)/len(xs)])*100,
                where="post", color=colors.get(suite, "#1baf7a"), lw=1.4, label=f"{suite} ({len(xs)} pts)")
    ax.set_xscale("log")
    ax.set_xlim(1e-3, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel("|predicted - simulated| (pp)")
    ax.set_ylabel("share (%)")
    ax.legend(frameon=False, fontsize=7)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(fig_dir / f"error-cdf.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)
"##;
    let mut cmd = Command::new(python);
    cmd.args(["-c", script]).env("NEWDATA_OUT", work_dir);
    cancel.run_checked(&mut cmd, "FA subset matplotlib plots")?;
    Ok(())
}

// ============================================================================
// Dataset 2: Set-Associativity Scaling
// ============================================================================

fn parse_assoc_item(item: &str) -> Result<(&str, &str, usize, bool)> {
    let (sk, spec) = item
        .split_once('@')
        .ok_or_else(|| anyhow!("invalid assoc item `{item}`"))?;
    let (suite, kernel) = split_suite_kernel(sk)?;
    let modulo = spec.ends_with("-modulo");
    let stripped = spec.strip_prefix('a').unwrap_or(spec);
    let stripped = stripped.strip_suffix("-modulo").unwrap_or(stripped);
    let assoc = stripped
        .parse::<usize>()
        .with_context(|| format!("invalid associativity in `{item}`"))?;
    Ok((suite, kernel, assoc, modulo))
}

fn run_associativity(ctx: &RunContext<'_>, specs: &[StageSpec]) -> Result<String> {
    let assoc_conv = ctx.tool(&["assoc-conv"], Some("assoc-conv"));
    let runner = ctx.tool(&["cachegrind-runner"], Some("cachegrind-runner"));
    let dinero = ctx.tool(&["dineroIV"], None);
    let python = ctx.tool(&["python3"], None);

    let pred_dir = ctx.work_dir.join("predictions");
    let d4_dir = ctx.work_dir.join("dinero");
    let cg_dir = ctx.work_dir.join("cachegrind");
    fs::create_dir_all(pred_dir.join("einsum"))?;
    fs::create_dir_all(pred_dir.join("polybench"))?;
    fs::create_dir_all(d4_dir.join("build"))?;
    fs::create_dir_all(cg_dir.join("items"))?;

    let csv_lock = Mutex::new(());
    let sets_grid = set_counts_for(ctx.mode);

    // Stage 1: Smith conversion via assoc-conv
    ctx.run_stage(
        &specs[0],
        ctx.cfg.sim_jobs.max(1),
        |item_key| {
            let (suite, kernel, assoc, _) = parse_assoc_item(item_key)?;
            let fa_path = ctx.ensure_fa_prediction(suite, kernel)?;
            let out = pred_dir.join(suite).join(format!("{kernel}-a{assoc}.json"));

            // Skip O(n^2) full-curve conversion for >200k turning points (matching 10-convert.sh)
            if let Ok(text) = fs::read_to_string(&fa_path)
                && let Ok(doc) = serde_json::from_str::<Value>(&text)
                && let Some(n) = doc
                    .get("miss_ratio_curve")
                    .and_then(|c| c.get("turning_points"))
                    .and_then(Value::as_array)
                    .map(Vec::len)
                && n > ASSOC_CONV_MAX_POINTS
            {
                return Ok(ItemOutput::with_note(
                    None,
                    format!("skipped O(n^2) assoc-conv ({n} pts > {ASSOC_CONV_MAX_POINTS}); evaluated via Smith formula"),
                ));
            }

            let tmp = pred_dir
                .join(suite)
                .join(format!("{kernel}-a{assoc}.json.tmp"));
            let mut cmd = Command::new(&assoc_conv);
            cmd.env("RAYON_NUM_THREADS", "1")
                .args(["-i"])
                .arg(&fa_path)
                .args(["-o"])
                .arg(&tmp)
                .args(["-a", &assoc.to_string()]);
            ctx.run_checked(&mut cmd, &format!("assoc-conv {item_key}"))?;
            fs::rename(&tmp, &out)?;
            Ok(ItemOutput::ok(Some(out)))
        },
        |_item, _done, _total| {},
    )?;

    // Stage 2: hashed Dinero IV
    let mut rev_sets: Vec<usize> = sets_grid.to_vec();
    rev_sets.reverse();

    ctx.run_stage(
        &specs[1],
        ctx.cfg.sim_jobs.max(1),
        |item_key| {
            let (suite, kernel, assoc, _) = parse_assoc_item(item_key)?;
            let input = kernel_mlir_path(&ctx.env.repo_root, suite, kernel);
            let exe = d4_dir.join("build").join(format!("{suite}-{kernel}-hashed"));
            let cxx = d4_dir
                .join("build")
                .join(format!("{suite}-{kernel}-hashed.cxx"));

            {
                let lock = ctx.build_lock(&format!("assoc-d4-{suite}-{kernel}"));
                let _guard = lock
                    .lock()
                    .map_err(|_| anyhow!("build mutex poisoned for {suite}/{kernel}"))?;
                if !exe.exists() {
                    let mut cmd = Command::new(&runner);
                    cmd.args(["-i"])
                        .arg(&input)
                        .args([
                            "-B",
                            &BLOCK_BYTES.to_string(),
                            "-C",
                            &MAX_CACHE_BYTES.to_string(),
                            "-b",
                            &BLOCK_BYTES.to_string(),
                            "-c",
                            &LL_BYTES.to_string(),
                            "-a",
                            &LL_ASSOC.to_string(),
                            "--row-align",
                            &ROW_ALIGN.to_string(),
                            "--hash",
                            "--emit-trace-program",
                        ])
                        .arg(&exe)
                        .args(["--dump-program"])
                        .arg(&cxx);
                    ctx.run_checked(&mut cmd, &format!("emit hashed generator {suite}/{kernel}"))?;
                }
            }

            let mut rows = BTreeMap::<usize, String>::new();
            for &sets in &rev_sets {
                if ctx.is_canceled() {
                    return Err(CanceledError("associativity dineroIV".to_string()).into());
                }
                let size = (assoc * sets) as u64 * BLOCK_BYTES;
                let pow2 = size.next_power_of_two();
                let (fetches, misses, wall) =
                    run_dinero_pipe(&exe, &dinero, pow2, assoc, Some(sets), &ctx.cancel)?;
                rows.insert(
                    sets,
                    format!("{suite},{kernel},{assoc},{sets},{size},{misses},{fetches},{wall:.3}\n"),
                );
            }
            let item_csv = d4_dir
                .join("build")
                .join(format!("{suite}-{kernel}-a{assoc}.csv"));
            let mut content = String::new();
            for line in rows.values() {
                content.push_str(line);
            }
            atomic_write_string(&item_csv, &content)?;
            Ok(ItemOutput::ok(Some(item_csv)))
        },
        |item, done, total| {
            if let Ok((suite, _, assoc, _)) = parse_assoc_item(item)
                && let Ok(_g) = csv_lock.lock()
            {
                let _ = assemble_assoc_csv(&d4_dir.join("build"), &d4_dir, suite, assoc, "", ctx.mode);
            }
            ctx.emit_live_partial(&format!(
                "Associativity Dinero IV: {done}/{total} (kernel, A) done"
            ));
        },
    )?;

    // Stage 3: Cachegrind cross-check
    let cg_rayon = ctx.cfg.rayon_threads.max(ctx.cfg.sim_jobs).max(1);
    ctx.run_stage(
        &specs[2],
        1,
        |item_key| {
            let (suite, kernel, assoc, modulo) = parse_assoc_item(item_key)?;
            let tag = if modulo { "-modulo" } else { "" };
            let input = kernel_mlir_path(&ctx.env.repo_root, suite, kernel);
            let sizes: String = sets_grid
                .iter()
                .map(|&s| ((assoc * s) as u64 * BLOCK_BYTES).to_string())
                .collect::<Vec<_>>()
                .join(",");
            let max_c = (assoc * 512) as u64 * BLOCK_BYTES;
            let item_db = cg_dir
                .join("items")
                .join(format!("{suite}-{kernel}-a{assoc}{tag}.db"));
            let item_csv = cg_dir
                .join("items")
                .join(format!("{suite}-{kernel}-a{assoc}{tag}.csv"));
            let _ = fs::remove_file(&item_db);

            let mut cmd = Command::new(&runner);
            cmd.env("RAYON_NUM_THREADS", cg_rayon.to_string())
                .args(["-i"])
                .arg(&input)
                .args([
                    "-B",
                    &BLOCK_BYTES.to_string(),
                    "-A",
                    &assoc.to_string(),
                    "-C",
                    &max_c.to_string(),
                    "-b",
                    &BLOCK_BYTES.to_string(),
                    "-c",
                    &LL_BYTES.to_string(),
                    "-a",
                    &LL_ASSOC.to_string(),
                    "--row-align",
                    &ROW_ALIGN.to_string(),
                ]);
            if !modulo {
                cmd.arg("--hash");
            }
            cmd.args(["--cache-sizes", &sizes, "--no-cooldown", "-d"])
                .arg(&item_db);
            ctx.run_checked(&mut cmd, &format!("assoc cachegrind {item_key}"))?;
            export_assoc_cachegrind_db(&item_db, &item_csv, suite, assoc)?;
            Ok(ItemOutput::ok(Some(item_csv)))
        },
        |item, done, total| {
            if let Ok((suite, _, assoc, modulo)) = parse_assoc_item(item)
                && let Ok(_g) = csv_lock.lock()
            {
                let tag = if modulo { "-modulo" } else { "" };
                let _ = assemble_assoc_csv(&cg_dir.join("items"), &cg_dir, suite, assoc, tag, ctx.mode);
            }
            ctx.emit_live_partial(&format!(
                "Associativity Cachegrind: {done}/{total} cross-checks done"
            ));
        },
    )?;

    // Ensure all suite-assoc CSVs exist even on cached recovery
    for suite in ["einsum", "polybench"] {
        for &a in assocs_for(ctx.mode) {
            let _ = assemble_assoc_csv(&d4_dir.join("build"), &d4_dir, suite, a, "", ctx.mode);
            let _ = assemble_assoc_csv(&cg_dir.join("items"), &cg_dir, suite, a, "", ctx.mode);
        }
        if ctx.mode == RunMode::Full {
            for a in [4usize, 12usize] {
                let _ = assemble_assoc_csv(
                    &cg_dir.join("items"),
                    &cg_dir,
                    suite,
                    a,
                    "-modulo",
                    ctx.mode,
                );
            }
        }
    }

    // Stage 4: summarize & plot
    let scripts_dir = ctx
        .env
        .repo_root
        .join("new-data")
        .join("associativity")
        .join("scripts");
    ctx.run_stage(
        &specs[3],
        1,
        |item_key| match item_key {
            "summarize" => {
                let mut cmd = Command::new(&python);
                cmd.arg(scripts_dir.join("40-summarize.py"))
                    .env("ASSOC_OUT", ctx.work_dir)
                    .env("FA_PREDS_DIR", ctx.fa_predictions_root());
                if let Err(err) = ctx.run_checked(&mut cmd, "assoc 40-summarize.py") {
                    if is_canceled_error(&err) {
                        return Err(err);
                    }
                    ctx.log(
                        LogLevel::Warn,
                        format!("assoc 40-summarize.py fallback triggered: {err:#}"),
                    );
                    write_assoc_fallback_points(ctx)?;
                }
                Ok(ItemOutput::ok(Some(
                    ctx.work_dir.join("tables").join("points.csv"),
                )))
            }
            "plot" => {
                let fig_dir = ctx.work_dir.join("figures");
                fs::create_dir_all(&fig_dir)?;
                let mut cmd = Command::new(&python);
                cmd.arg(scripts_dir.join("50-plot.py"))
                    .env("ASSOC_OUT", ctx.work_dir);
                if let Err(err) = ctx.run_checked(&mut cmd, "assoc 50-plot.py") {
                    if is_canceled_error(&err) {
                        return Err(err);
                    }
                    ctx.log(
                        LogLevel::Warn,
                        format!("assoc 50-plot.py skipped ({err:#}); live TUI curves remain available."),
                    );
                }
                ctx.sync_plots();
                Ok(ItemOutput::ok(Some(fig_dir)))
            }
            other => bail!("unknown assoc summarize_plot item `{other}`"),
        },
        |_item, _done, _total| {},
    )?;

    Ok(format!(
        "Associativity [{}] completed",
        ctx.mode.as_str()
    ))
}

fn export_assoc_cachegrind_db(
    db_path: &Path,
    csv_path: &Path,
    suite: &str,
    assoc: usize,
) -> Result<()> {
    let conn = Connection::open_with_flags(db_path, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
    let mut stmt = conn.prepare(
        "SELECT program, d1_cache_size, d1_miss_count, total_access, process_time \
         FROM records WHERE d1_associativity = ?1 ORDER BY program, d1_cache_size",
    )?;
    let mut rows = stmt.query([assoc as i64])?;
    let mut buf = String::new();
    while let Some(row) = rows.next()? {
        let program: String = row.get(0)?;
        let size: i64 = row.get(1)?;
        let misses: i64 = row.get(2)?;
        let total: i64 = row.get(3)?;
        let ns: i64 = row.get(4)?;
        let name = normalize_program_name(&program);
        let sets = size / (assoc as i64 * BLOCK_BYTES as i64);
        buf.push_str(&format!(
            "{suite},{name},{assoc},{sets},{size},{misses},{total},{:.3}\n",
            ns as f64 / 1e9
        ));
    }
    atomic_write_string(csv_path, &buf)
}

fn assemble_assoc_csv(
    items_dir: &Path,
    out_dir: &Path,
    suite: &str,
    assoc: usize,
    tag: &str,
    mode: RunMode,
) -> Result<()> {
    let mut buf =
        String::from("suite,kernel,assoc,sets,cache_bytes,misses,total_access,wall_seconds\n");
    for (s, kernel) in kernels_for(DatasetId::Associativity, mode) {
        if s != suite {
            continue;
        }
        let p = items_dir.join(format!("{suite}-{kernel}-a{assoc}{tag}.csv"));
        if let Ok(text) = fs::read_to_string(&p) {
            buf.push_str(&text);
        }
    }
    atomic_write_string(&out_dir.join(format!("{suite}-a{assoc}{tag}.csv")), &buf)
}

fn write_assoc_fallback_points(ctx: &RunContext<'_>) -> Result<()> {
    use crate::datasets::metrics::MrcModel;
    let tables = ctx.work_dir.join("tables");
    fs::create_dir_all(&tables)?;
    let mut buf = String::from(
        "suite,kernel,assoc,sets,cache_bytes,predicted,fa_predicted,dinero,error_pp,fa_error_pp\n",
    );
    for (suite, kernel) in kernels_for(DatasetId::Associativity, ctx.mode) {
        let fa_path = ctx.fa_prediction_path(&suite, &kernel);
        let Some(fa) = MrcModel::load(&fa_path) else {
            continue;
        };
        for &a in assocs_for(ctx.mode) {
            let d4_path = ctx.work_dir.join("dinero").join(format!("{suite}-a{a}.csv"));
            let mut d4_map = HashMap::<usize, f64>::new();
            if let Ok(mut rdr) = csv::Reader::from_path(&d4_path) {
                for rec in rdr.records().flatten() {
                    if rec.get(1) == Some(kernel.as_str())
                        && let (Some(s), Some(m), Some(t)) = (
                            rec.get(3).and_then(|v| v.parse::<usize>().ok()),
                            rec.get(5).and_then(|v| v.parse::<f64>().ok()),
                            rec.get(6).and_then(|v| v.parse::<f64>().ok()),
                        )
                        && t > 0.0
                    {
                        d4_map.insert(s, m / t);
                    }
                }
            }
            for &sets in set_counts_for(ctx.mode) {
                let cap = (a * sets) as u64 * BLOCK_BYTES;
                let pred = smith_assoc_miss_ratio(&fa.turning_points, &fa.miss_ratio, a, sets)
                    .max(fa.cold_floor);
                let fa_pred = fa.ratio(cap, true);
                if let Some(&sim) = d4_map.get(&sets) {
                    buf.push_str(&format!(
                        "{suite},{kernel},{a},{sets},{cap},{pred:.6},{fa_pred:.6},{sim:.6},{:.6},{:.6}\n",
                        100.0 * (pred - sim).abs(),
                        100.0 * (fa_pred - sim).abs()
                    ));
                }
            }
        }
    }
    atomic_write_string(&tables.join("points.csv"), &buf)
}

// ============================================================================
// Dataset 3: Analysis & Prediction Cost
// ============================================================================

fn run_cost(ctx: &RunContext<'_>, specs: &[StageSpec]) -> Result<String> {
    let analyzer = ctx.tool(&["analyzer"], Some("analyzer"));
    let runner = ctx.tool(&["cachegrind-runner"], Some("cachegrind-runner"));
    let mrc_bin = ctx.tool(&["mrc"], Some("mrc"));
    let dinero = ctx.tool(&["dineroIV"], None);
    let python = ctx.tool(&["python3"], None);

    let results_dir = ctx.work_dir.join("results");
    let items_dir = results_dir.join("items");
    let kernels_dir = ctx.work_dir.join("kernels");
    let build_dir = ctx.work_dir.join("build");
    fs::create_dir_all(&items_dir)?;
    fs::create_dir_all(&kernels_dir)?;
    fs::create_dir_all(&build_dir)?;
    let _ = atomic_write_string(
        &results_dir.join("machine.txt"),
        &format!("{}\n", ctx.env.cpu_model),
    );

    let repeats = cost_mrc_repeats(ctx.mode);

    // Stage 1: prediction latency (single-threaded for uncontended timing)
    ctx.run_stage(
        &specs[0],
        1,
        |item_key| {
            let (suite, kernel) = split_suite_kernel(item_key)?;
            let pred_json = ctx.ensure_fa_prediction(suite, kernel)?;
            let json_bytes = fs::metadata(&pred_json)
                .with_context(|| format!("missing FA prediction {}", pred_json.display()))?
                .len();
            let doc: Value = serde_json::from_str(&fs::read_to_string(&pred_json)?)?;
            let n_pts = doc
                .get("miss_ratio_curve")
                .and_then(|c| c.get("turning_points"))
                .and_then(Value::as_array)
                .map(Vec::len)
                .unwrap_or(0);

            let mut times_ms = Vec::with_capacity(repeats);
            for _ in 0..repeats {
                if ctx.is_canceled() {
                    return Err(CanceledError("mrc latency benchmark".to_string()).into());
                }
                let t0 = Instant::now();
                let mut cmd = Command::new(&mrc_bin);
                cmd.args(["-i"])
                    .arg(&pred_json)
                    .args(["-c", "32768", "-b", &BLOCK_BYTES.to_string()]);
                ctx.run_checked(&mut cmd, &format!("mrc {item_key}"))?;
                times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            times_ms.sort_by(|a, b| a.total_cmp(b));
            let min_ms = times_ms.first().copied().unwrap_or(0.0);
            let max_ms = times_ms.last().copied().unwrap_or(0.0);
            let median_ms = times_ms[times_ms.len() / 2];

            let item_csv = items_dir.join(format!("pred-{suite}-{kernel}.csv"));
            atomic_write_string(
                &item_csv,
                &format!(
                    "{suite},{kernel},{n_pts},{json_bytes},{median_ms:.4},{min_ms:.4},{max_ms:.4},{repeats}\n"
                ),
            )?;
            Ok(ItemOutput::ok(Some(item_csv)))
        },
        |_item, done, total| {
            let _ = assemble_cost_pred_csv(&items_dir, &results_dir, ctx.mode);
            ctx.emit_live_partial(&format!(
                "Cost prediction latency: {done}/{total} kernels benchmarked"
            ));
        },
    )?;
    let _ = assemble_cost_pred_csv(&items_dir, &results_dir, ctx.mode);

    // Stage 2: problem-size scaling (single-threaded for uncontended timing)
    const SCALE_CACHE: u64 = 32_768;
    ctx.run_stage(
        &specs[1],
        1,
        |item_key| {
            let (kernel, n_str) = item_key
                .split_once('@')
                .ok_or_else(|| anyhow!("invalid scaling item `{item_key}`"))?;
            let n: usize = n_str
                .parse()
                .with_context(|| format!("invalid N in `{item_key}`"))?;
            let mlir_path = generate_scaling_mlir(&ctx.env.repo_root, &kernels_dir, kernel, n)?;

            // (a) analyzer
            let out_json = build_dir.join(format!("{kernel}-{n}.json"));
            let t0 = Instant::now();
            let mut a_cmd = Command::new(&analyzer);
            ctx.apply_symbolica_env(&mut a_cmd);
            a_cmd
                .args(["-i"])
                .arg(&mlir_path)
                .args(["--json", "-o"])
                .arg(&out_json)
                .args([
                    "barvinok",
                    &format!("--block-size={ELEMENTS_PER_BLOCK}"),
                    "--barvinok-arg=--approximation-method=scale",
                    "--infinite-repeat",
                ]);
            ctx.run_checked(&mut a_cmd, &format!("cost analyzer {item_key}"))?;
            let a_secs = t0.elapsed().as_secs_f64();

            let doc: Value = serde_json::from_str(&fs::read_to_string(&out_json)?)?;
            let accesses = doc
                .get("total_count")
                .and_then(|v| {
                    v.as_u64().or_else(|| {
                        v.as_str()
                            .and_then(|s| s.split_whitespace().next()?.parse::<u64>().ok())
                    })
                })
                .unwrap_or(0);

            // (b) cachegrind (1 point at 32 KiB)
            let cg_db = build_dir.join(format!("{kernel}-{n}.db"));
            let _ = fs::remove_file(&cg_db);
            let t0 = Instant::now();
            let mut cg_cmd = Command::new(&runner);
            cg_cmd
                .env("RAYON_NUM_THREADS", "1")
                .args(["-i"])
                .arg(&mlir_path)
                .args([
                    "-B",
                    &BLOCK_BYTES.to_string(),
                    "-C",
                    &SCALE_CACHE.to_string(),
                    "-b",
                    &BLOCK_BYTES.to_string(),
                    "-c",
                    &LL_BYTES.to_string(),
                    "-a",
                    &LL_ASSOC.to_string(),
                    "--row-align",
                    &ROW_ALIGN.to_string(),
                    "--cache-sizes",
                    &SCALE_CACHE.to_string(),
                    "--no-cooldown",
                    "-d",
                ])
                .arg(&cg_db);
            ctx.run_checked(&mut cg_cmd, &format!("cost cachegrind {item_key}"))?;
            let cg_secs = t0.elapsed().as_secs_f64();

            // (c) trace generation + dinero (1 point at 32 KiB)
            let trace_exe = build_dir.join(format!("{kernel}-{n}-trace"));
            let mut emit_cmd = Command::new(&runner);
            emit_cmd
                .args(["-i"])
                .arg(&mlir_path)
                .args([
                    "-B",
                    &BLOCK_BYTES.to_string(),
                    "-C",
                    &SCALE_CACHE.to_string(),
                    "-b",
                    &BLOCK_BYTES.to_string(),
                    "-c",
                    &LL_BYTES.to_string(),
                    "-a",
                    &LL_ASSOC.to_string(),
                    "--row-align",
                    &ROW_ALIGN.to_string(),
                    "--emit-trace-program",
                ])
                .arg(&trace_exe);
            ctx.run_checked(&mut emit_cmd, &format!("cost emit trace {item_key}"))?;

            let t0 = Instant::now();
            let mut tr_cmd = Command::new(&trace_exe);
            let tr_out = ctx
                .cancel
                .run_output(&mut tr_cmd, &format!("cost trace {item_key}"))?;
            if !tr_out.status.success() {
                bail!(
                    "trace binary {} exited with {:?}",
                    trace_exe.display(),
                    tr_out.status.code()
                );
            }
            let tr_secs = t0.elapsed().as_secs_f64();

            let (_, _, d4_secs) = run_dinero_pipe(
                &trace_exe,
                &dinero,
                SCALE_CACHE,
                (SCALE_CACHE / BLOCK_BYTES) as usize,
                None,
                &ctx.cancel,
            )?;

            let item_csv = items_dir.join(format!("scale-{kernel}-{n}.csv"));
            atomic_write_string(
                &item_csv,
                &format!("{kernel},{n},{accesses},{a_secs:.3},{cg_secs:.3},{tr_secs:.3},{d4_secs:.3}\n"),
            )?;
            Ok(ItemOutput::ok(Some(item_csv)))
        },
        |_item, done, total| {
            let _ = assemble_cost_scaling_csv(&items_dir, &results_dir, ctx.mode);
            ctx.emit_live_partial(&format!(
                "Cost size-scaling: {done}/{total} problem sizes measured"
            ));
        },
    )?;
    let _ = assemble_cost_scaling_csv(&items_dir, &results_dir, ctx.mode);

    // Stage 3: symbolic gemm derivation
    ctx.run_stage(
        &specs[2],
        1,
        |_item_key| {
            let sym_dir = ctx
                .env
                .repo_root
                .join("analyzer")
                .join("misc")
                .join("polybench")
                .join("symbolic");
            let sym_mlir = sym_dir.join("sym_gemm.mlir");
            let bounds = read_symbolic_lowerbounds(&sym_dir.join("command.txt"), "gemm");
            let out_json = build_dir.join("sym_gemm.json");
            let t0 = Instant::now();
            let mut cmd = Command::new(&analyzer);
            ctx.apply_symbolica_env(&mut cmd);
            cmd.args(["-i"])
                .arg(&sym_mlir)
                .args(["--json", "-o"])
                .arg(&out_json)
                .args(["barvinok", &format!("--block-size={ELEMENTS_PER_BLOCK}")]);
            for b in bounds {
                cmd.arg(format!("--symbol-lowerbound={b}"));
            }
            cmd.args([
                "--barvinok-arg=--approximation-method=scale",
                "--infinite-repeat",
            ]);
            ctx.run_checked(&mut cmd, "symbolic gemm derivation")?;
            let wall = t0.elapsed().as_secs_f64();
            let sym_csv = results_dir.join("symbolic-time.csv");
            atomic_write_string(&sym_csv, &format!("kernel,symbolic_seconds\ngemm,{wall:.3}\n"))?;
            Ok(ItemOutput::ok(Some(sym_csv)))
        },
        |_item, _done, _total| {
            ctx.emit_live_partial("Cost symbolic derivation finished");
        },
    )?;

    // Stage 4: summarize & plot
    let cost_script = ctx
        .env
        .repo_root
        .join("new-data")
        .join("cost")
        .join("scripts")
        .join("30-summarize.py");
    ctx.run_stage(
        &specs[3],
        1,
        |_item_key| {
            let fa_timing = ctx
                .env
                .work_dir
                .join(ctx.mode.as_str())
                .join(DatasetId::FaAccuracy.as_str())
                .join("predictions")
                .join("timing.csv");
            let mut cmd = Command::new(&python);
            cmd.arg(&cost_script).env("COST_OUT", ctx.work_dir);
            if fa_timing.exists() {
                cmd.env("FA_TIMING_CSV", &fa_timing);
            }
            if let Err(err) = ctx.run_checked(&mut cmd, "cost 30-summarize.py") {
                if is_canceled_error(&err) {
                    return Err(err);
                }
                ctx.log(
                    LogLevel::Warn,
                    format!("cost 30-summarize.py skipped ({err:#}); CSV tables & live TUI curves remain available."),
                );
            }
            ctx.sync_plots();
            Ok(ItemOutput::ok(Some(ctx.work_dir.join("figures"))))
        },
        |_item, _done, _total| {},
    )?;

    Ok(format!("Cost & Scaling [{}] completed", ctx.mode.as_str()))
}

fn generate_scaling_mlir(
    repo_root: &Path,
    out_dir: &Path,
    kernel: &str,
    n: usize,
) -> Result<PathBuf> {
    let out_path = out_dir.join(format!("{kernel}_{n}.mlir"));
    let content = match kernel {
        "gemm" => {
            let src = repo_root
                .join("analyzer")
                .join("misc")
                .join("polybench")
                .join("const")
                .join("const_gemm.mlir");
            let text = fs::read_to_string(&src)
                .with_context(|| format!("failed to read {}", src.display()))?;
            let dim = format!("{n}x{n}");
            text.replace("200x220", &dim)
                .replace("200x240", &dim)
                .replace("240x220", &dim)
                .replace("0 to 200", &format!("0 to {n}"))
                .replace("0 to 220", &format!("0 to {n}"))
                .replace("0 to 240", &format!("0 to {n}"))
        }
        "jacobi_2d" => {
            let src = repo_root
                .join("new-data")
                .join("parallel-hw")
                .join("kernels")
                .join("jacobi_2d_512.mlir");
            let text = fs::read_to_string(&src)
                .with_context(|| format!("failed to read {}", src.display()))?;
            let dim = format!("{n}x{n}");
            let mut replaced = text
                .replace("1 to 511", &format!("1 to {}", n.saturating_sub(1)))
                .replace("512x512", &dim);
            if !replaced.contains("simulation.dims") {
                replaced = replaced.replacen(
                    "module {",
                    &format!(
                        "module attributes {{ \"simulation.dims\" = \"ARRAY_0:{dim};ARRAY_1:{dim}\" }} {{"
                    ),
                    1,
                );
            }
            replaced
        }
        other => bail!("unsupported size-scaling kernel `{other}`"),
    };
    atomic_write_string(&out_path, &content)?;
    Ok(out_path)
}

fn read_symbolic_lowerbounds(command_txt: &Path, kernel: &str) -> Vec<String> {
    if let Ok(text) = fs::read_to_string(command_txt) {
        for line in text.lines() {
            let mut parts = line.split_whitespace();
            if parts.next() == Some(kernel) {
                let vals: Vec<String> = parts.map(ToString::to_string).collect();
                if !vals.is_empty() {
                    return vals;
                }
            }
        }
    }
    vec!["256".to_string(), "256".to_string(), "256".to_string()]
}

fn assemble_cost_pred_csv(items_dir: &Path, results_dir: &Path, mode: RunMode) -> Result<()> {
    let mut buf = String::from(
        "suite,kernel,turning_points,json_bytes,median_ms,min_ms,max_ms,repeats\n",
    );
    for (suite, kernel) in kernels_for(DatasetId::Cost, mode) {
        let p = items_dir.join(format!("pred-{suite}-{kernel}.csv"));
        if let Ok(line) = fs::read_to_string(&p) {
            buf.push_str(&line);
        }
    }
    atomic_write_string(&results_dir.join("prediction-time.csv"), &buf)
}

fn assemble_cost_scaling_csv(items_dir: &Path, results_dir: &Path, mode: RunMode) -> Result<()> {
    let mut buf = String::from(
        "kernel,n,accesses,analyzer_seconds,cachegrind_seconds,trace_seconds,dinero_seconds\n",
    );
    for &n in crate::datasets::catalog::cost_gemm_sizes(mode) {
        if let Ok(line) = fs::read_to_string(items_dir.join(format!("scale-gemm-{n}.csv"))) {
            buf.push_str(&line);
        }
    }
    for &n in crate::datasets::catalog::cost_jacobi_sizes(mode) {
        if let Ok(line) = fs::read_to_string(items_dir.join(format!("scale-jacobi_2d-{n}.csv"))) {
            buf.push_str(&line);
        }
    }
    atomic_write_string(&results_dir.join("size-scaling.csv"), &buf)
}

// ============================================================================
// Dataset 4: Parallel Thread Scaling (Real Hardware Threads)
// ============================================================================

fn parse_parallel_item(item: &str) -> Result<(&str, usize)> {
    let (kernel, t_spec) = item
        .split_once("@T")
        .ok_or_else(|| anyhow!("invalid parallel-hw item `{item}`"))?;
    let threads = t_spec
        .parse::<usize>()
        .with_context(|| format!("invalid thread count in `{item}`"))?;
    Ok((kernel, threads))
}

fn run_parallel_hw(ctx: &RunContext<'_>, specs: &[StageSpec]) -> Result<String> {
    let analyzer = ctx.tool(&["analyzer"], Some("analyzer"));
    let runner = ctx.tool(&["cachegrind-runner"], Some("cachegrind-runner"));
    let replay_bin = ctx.tool(&["psample-replay"], Some("psample-replay"));
    let python = ctx.tool(&["python3"], None);

    let raw_dir = ctx.work_dir.join("raw");
    let traces_dir = ctx.work_dir.join("traces");
    fs::create_dir_all(&raw_dir)?;
    fs::create_dir_all(&traces_dir)?;

    let threads_grid = parallel_threads_for(ctx.mode);
    let lowest_t = threads_grid.first().copied().unwrap_or(2);

    // Stage 1: parallel symbolic model derivation
    ctx.run_stage(
        &specs[0],
        ctx.cfg.analyzer_jobs.max(1),
        |item_key| {
            let (kernel, threads) = parse_parallel_item(item_key)?;
            if !ctx.cfg.parallel_hw_threads.is_empty()
                && !ctx.cfg.parallel_hw_threads.contains(&threads)
            {
                return Ok(ItemOutput::with_note(
                    None,
                    format!("skipped T={threads} (excluded by parallel_hw_threads config)"),
                ));
            }
            let mlir = parallel_kernel_mlir_path(&ctx.env.repo_root, kernel)
                .ok_or_else(|| anyhow!("unknown parallel-hw kernel `{kernel}`"))?;
            let out_dir = raw_dir.join(kernel);
            fs::create_dir_all(&out_dir)?;
            let out = out_dir.join(format!("{kernel}-T{threads}.model.json"));

            let t0 = Instant::now();
            let mut cmd = Command::new(&analyzer);
            ctx.apply_symbolica_env(&mut cmd);
            cmd.args(["--input"])
                .arg(&mlir)
                .args([
                    "--json",
                    "barvinok",
                    "--parallel-loop-depth",
                    "0",
                    "--threads",
                    &threads.to_string(),
                    "--block-size",
                    &ELEMENTS_PER_BLOCK.to_string(),
                    "--dilation",
                    "hybrid",
                ]);
            let stdout = ctx.run_checked(&mut cmd, &format!("parallel model {item_key}"))?;
            let wall = t0.elapsed().as_secs_f64();

            let last_line = stdout
                .lines()
                .rev()
                .find(|l| !l.trim().is_empty())
                .ok_or_else(|| anyhow!("analyzer produced empty stdout for {item_key}"))?;
            let mut doc: Value = serde_json::from_str(last_line)
                .with_context(|| format!("failed to parse parallel model JSON for {item_key}"))?;
            if let Some(obj) = doc.as_object_mut() {
                obj.insert("wall_seconds".to_string(), Value::from(wall));
            }
            atomic_write_string(&out, &serde_json::to_string(&doc)?)?;
            Ok(ItemOutput::ok(Some(out)))
        },
        |_item, _done, _total| {},
    )?;

    // Stage 2: pinned pthread trace capture (strictly sequential for clean cycle timestamps)
    ctx.run_stage(
        &specs[1],
        1,
        |item_key| {
            let (kernel, threads) = parse_parallel_item(item_key)?;
            if !ctx.cfg.parallel_hw_threads.is_empty()
                && !ctx.cfg.parallel_hw_threads.contains(&threads)
            {
                return Ok(ItemOutput::with_note(
                    None,
                    format!("skipped T={threads} (excluded by parallel_hw_threads config)"),
                ));
            }
            // If replay already completed for this item (and traces were pruned to save disk), skip cleanly!
            let replay_done = ctx
                .db
                .lock()
                .ok()
                .and_then(|db| db.is_item_completed(ctx.dataset, ctx.mode, "replay", item_key).ok())
                .unwrap_or(false);
            if replay_done {
                return Ok(ItemOutput::with_note(
                    None,
                    "already replayed & pruned",
                ));
            }

            let mlir = parallel_kernel_mlir_path(&ctx.env.repo_root, kernel)
                .ok_or_else(|| anyhow!("unknown parallel-hw kernel `{kernel}`"))?;
            let k_trace_dir = traces_dir.join(kernel);
            fs::create_dir_all(&k_trace_dir)?;
            let prefix = k_trace_dir.join(format!("{kernel}-T{threads}"));
            let meta = k_trace_dir.join(format!("{kernel}-T{threads}.meta"));
            let exe = k_trace_dir.join(format!("{kernel}-T{threads}.exe"));
            let cxx = k_trace_dir.join(format!("{kernel}-T{threads}.cxx"));

            if !exe.exists() {
                let mut emit = Command::new(&runner);
                emit.args(["-i"])
                    .arg(&mlir)
                    .args([
                        "-B",
                        &BLOCK_BYTES.to_string(),
                        "-C",
                        "128",
                        "-b",
                        &BLOCK_BYTES.to_string(),
                        "-c",
                        &LL_BYTES.to_string(),
                        "-a",
                        &LL_ASSOC.to_string(),
                        "--row-align",
                        &ROW_ALIGN.to_string(),
                        "--threads",
                        &threads.to_string(),
                        "--chunk",
                        "0",
                        "--emit-parallel-trace-program",
                    ])
                    .arg(&exe)
                    .args(["--dump-program"])
                    .arg(&cxx);
                ctx.run_checked(&mut emit, &format!("emit parallel trace program {item_key}"))?;
            }

            let seq_path = k_trace_dir.join(format!("{kernel}-T{lowest_t}.seq"));
            let mut run_cmd = Command::new(&exe);
            run_cmd.arg(&prefix);
            if threads != lowest_t && seq_path.exists() {
                run_cmd.arg("--no-seq");
            }
            ctx.run_checked(&mut run_cmd, &format!("capture hardware trace {item_key}"))?;
            Ok(ItemOutput::ok(Some(meta)))
        },
        |_item, _done, _total| {},
    )?;

    // Stage 3: cycle-merged trace replay & large trace cleanup
    let cleanup_lock = Mutex::new(());
    ctx.run_stage(
        &specs[2],
        ctx.cfg.sim_jobs.max(1),
        |item_key| {
            let (kernel, threads) = parse_parallel_item(item_key)?;
            if !ctx.cfg.parallel_hw_threads.is_empty()
                && !ctx.cfg.parallel_hw_threads.contains(&threads)
            {
                return Ok(ItemOutput::with_note(
                    None,
                    format!("skipped T={threads} (excluded by parallel_hw_threads config)"),
                ));
            }
            let mlir = parallel_kernel_mlir_path(&ctx.env.repo_root, kernel)
                .ok_or_else(|| anyhow!("unknown parallel-hw kernel `{kernel}`"))?;
            let k_trace_dir = traces_dir.join(kernel);
            let prefix = k_trace_dir.join(format!("{kernel}-T{threads}"));
            let meta = k_trace_dir.join(format!("{kernel}-T{threads}.meta"));
            let seq = k_trace_dir.join(format!("{kernel}-T{lowest_t}.seq"));
            let out_dir = raw_dir.join(kernel);
            fs::create_dir_all(&out_dir)?;
            let out = out_dir.join(format!("{kernel}-T{threads}.hw.json"));
            let tmp = out_dir.join(format!("{kernel}-T{threads}.hw.json.tmp"));

            let t0 = Instant::now();
            let mut cmd = Command::new(&replay_bin);
            cmd.args(["-i"])
                .arg(&mlir)
                .args(["--trace"])
                .arg(&prefix)
                .args(["--sequential-trace"])
                .arg(&seq)
                .args(["-o"])
                .arg(&tmp);
            ctx.run_checked(&mut cmd, &format!("psample-replay {item_key}"))?;
            let wall = t0.elapsed().as_secs_f64();

            let mut doc: Value = serde_json::from_str(&fs::read_to_string(&tmp)?)?;
            if let Some(obj) = doc.as_object_mut() {
                obj.insert("replay_wall_seconds".to_string(), Value::from(wall));
                if let Ok(meta_text) = fs::read_to_string(&meta) {
                    obj.insert("trace_meta".to_string(), Value::String(meta_text));
                }
            }
            atomic_write_string(&out, &serde_json::to_string(&doc)?)?;
            let _ = fs::remove_file(&tmp);

            let mut note = None;
            if !ctx.cfg.keep_large_traces {
                let removed = prune_parallel_traces(
                    &k_trace_dir,
                    &raw_dir.join(kernel),
                    kernel,
                    threads,
                    lowest_t,
                    threads_grid,
                    &cleanup_lock,
                );
                if removed > 0 {
                    note = Some(format!("pruned {removed} trace files to save disk"));
                }
            }
            Ok(ItemOutput {
                output_path: Some(out),
                note,
                exit_code: Some(0),
            })
        },
        |_item, done, total| {
            ctx.emit_live_partial(&format!(
                "Parallel HW replay: {done}/{total} (kernel, T) evaluated"
            ));
        },
    )?;

    // Stage 4: summarize & plot
    let scripts_dir = ctx
        .env
        .repo_root
        .join("new-data")
        .join("parallel-hw")
        .join("scripts");
    ctx.run_stage(
        &specs[3],
        1,
        |item_key| match item_key {
            "summarize" => {
                let mut cmd = Command::new(&python);
                cmd.arg(scripts_dir.join("40-summarize.py"))
                    .env("PARALLEL_HW_OUT", ctx.work_dir)
                    .env("PARALLEL_HW_TRACES", &traces_dir);
                if let Err(err) = ctx.run_checked(&mut cmd, "parallel-hw 40-summarize.py") {
                    if is_canceled_error(&err) {
                        return Err(err);
                    }
                    ctx.log(
                        LogLevel::Warn,
                        format!("parallel-hw 40-summarize.py skipped ({err:#}); Rust metrics remain available."),
                    );
                }
                Ok(ItemOutput::ok(Some(ctx.work_dir.join("tables"))))
            }
            "plot" => {
                let fig_dir = ctx.work_dir.join("figures");
                fs::create_dir_all(&fig_dir)?;
                let mut cmd = Command::new(&python);
                cmd.arg(scripts_dir.join("50-plot.py"))
                    .env("PARALLEL_HW_OUT", ctx.work_dir)
                    .env("PARALLEL_HW_TRACES", &traces_dir);
                if let Err(err) = ctx.run_checked(&mut cmd, "parallel-hw 50-plot.py") {
                    if is_canceled_error(&err) {
                        return Err(err);
                    }
                    ctx.log(
                        LogLevel::Warn,
                        format!("parallel-hw 50-plot.py skipped ({err:#}); live TUI curves remain available."),
                    );
                }
                ctx.sync_plots();
                Ok(ItemOutput::ok(Some(fig_dir)))
            }
            other => bail!("unknown parallel-hw summarize_plot item `{other}`"),
        },
        |_item, _done, _total| {},
    )?;

    Ok(format!("Parallel HW [{}] completed", ctx.mode.as_str()))
}

fn prune_parallel_traces(
    k_trace_dir: &Path,
    k_raw_dir: &Path,
    kernel: &str,
    threads: usize,
    lowest_t: usize,
    all_threads: &[usize],
    lock: &Mutex<()>,
) -> usize {
    let Ok(_guard) = lock.lock() else {
        return 0;
    };
    let mut removed = 0usize;
    let prefix = format!("{kernel}-T{threads}.");
    if let Ok(entries) = fs::read_dir(k_trace_dir) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let name_s = name.to_string_lossy();
            if name_s.starts_with(&prefix)
                && name_s.ends_with(".trace")
                && fs::remove_file(entry.path()).is_ok()
            {
                removed += 1;
            }
        }
    }
    // Remove shared `.seq` once every configured T for this kernel has its `.hw.json`
    let all_done = all_threads
        .iter()
        .all(|&t| k_raw_dir.join(format!("{kernel}-T{t}.hw.json")).exists());
    if all_done {
        let seq_path = k_trace_dir.join(format!("{kernel}-T{lowest_t}.seq"));
        if seq_path.exists() && fs::remove_file(&seq_path).is_ok() {
            removed += 1;
        }
    }
    removed
}

// ============================================================================
// Dataset 5: Hardware PMU Counters (ARM Cortex-X925 / GB10)
// ============================================================================

fn run_hw_counters(ctx: &RunContext<'_>, specs: &[StageSpec]) -> Result<String> {
    let runner = ctx.tool(&["cachegrind-runner"], Some("cachegrind-runner"));
    let clang = ctx.tool(&["clang++"], None);
    let perf = ctx.tool(&["perf"], None);
    let python = ctx.tool(&["python3"], None);

    let results_dir = ctx.work_dir.join("results");
    fs::create_dir_all(&results_dir)?;
    let gb10_csv = results_dir.join("gb10.csv");

    let live_pmu = ctx.env.has_cortex_x925_pmu && ctx.env.perf_available;
    let has_bundled_gb10 = ctx
        .env
        .repo_root
        .join("new-data")
        .join("hwcounters")
        .join("results")
        .join("gb10.csv")
        .is_file();
    if !live_pmu {
        let reason = if has_bundled_gb10 {
            format!(
                "Live Cortex-X925 PMU unavailable on {} host; reusing local GB10 PMU CSV for cross-check",
                ctx.env.arch
            )
        } else {
            format!(
                "Live Cortex-X925 PMU unavailable on {} host; reproducing 64 KiB 4-way modulo vs uniform-set simulations & prediction",
                ctx.env.arch
            )
        };
        ctx.log(LogLevel::Warn, &reason);
        ctx.skip_stage(&specs[0], &reason);
        if has_bundled_gb10 {
            copy_filtered_gb10_reference(ctx, &gb10_csv)?;
        }
        ctx.skip_stage(&specs[1], &reason);
    } else {
        let programs_dir = ctx.work_dir.join("programs");
        let build_dir = ctx.work_dir.join("build");
        let items_dir = results_dir.join("items");
        fs::create_dir_all(&programs_dir)?;
        fs::create_dir_all(&build_dir)?;
        fs::create_dir_all(&items_dir)?;

        // Stage 1: emit freestanding AArch64 kernels
        ctx.run_stage(
            &specs[0],
            ctx.cfg.sim_jobs.max(1),
            |item_key| {
                let (suite, kernel) = split_suite_kernel(item_key)?;
                let input = kernel_mlir_path(&ctx.env.repo_root, suite, kernel);
                let out_cxx = programs_dir.join(format!("{suite}-{kernel}.cxx"));
                let tmp_db = build_dir.join(format!("emit-{suite}-{kernel}.db"));
                let _ = fs::remove_file(&tmp_db);

                let mut cmd = Command::new(&runner);
                cmd.args(["-i"])
                    .arg(&input)
                    .args([
                        "-B",
                        &BLOCK_BYTES.to_string(),
                        "-C",
                        "128",
                        "-b",
                        &BLOCK_BYTES.to_string(),
                        "-c",
                        &LL_BYTES.to_string(),
                        "-a",
                        &LL_ASSOC.to_string(),
                        "--row-align",
                        &ROW_ALIGN.to_string(),
                        "--cache-sizes",
                        "128",
                        "--no-cooldown",
                        "-d",
                    ])
                    .arg(&tmp_db)
                    .args(["--dump-program"])
                    .arg(&out_cxx);
                ctx.run_checked(&mut cmd, &format!("hwcounters emit {item_key}"))?;
                let _ = fs::remove_file(&tmp_db);

                let src = fs::read_to_string(&out_cxx)?;
                let patched = src.replace(
                    r#"asm volatile("xor %edi, %edi\n\tmov $60, %eax\n\tsyscall");"#,
                    r#"asm volatile("mov x0, #0\n\tmov x8, #93\n\tsvc #0");"#,
                );
                if !patched.contains("svc #0") {
                    bail!("failed to patch AArch64 exit stub in {}", out_cxx.display());
                }
                atomic_write_string(&out_cxx, &patched)?;
                Ok(ItemOutput::ok(Some(out_cxx)))
            },
            |_item, _done, _total| {},
        )?;

        // Stage 2: compile & measure live Cortex-X925 L1D PMU events sequentially
        let pmu_dev = ctx
            .env
            .pmu_device
            .as_deref()
            .unwrap_or("armv8_pmuv3_1")
            .to_string();
        let events = format!("{pmu_dev}/l1d_cache/u,{pmu_dev}/l1d_cache_refill/u");

        ctx.run_stage(
            &specs[1],
            1,
            |item_key| {
                let (suite, kernel) = split_suite_kernel(item_key)?;
                let src = programs_dir.join(format!("{suite}-{kernel}.cxx"));
                let exe = build_dir.join(format!("{suite}-{kernel}"));
                let mut cc = Command::new(&clang);
                cc.args([
                    "-O2",
                    "-static",
                    "-nostdlib",
                    "-fno-stack-protector",
                    "-fno-pic",
                    "-ffreestanding",
                ])
                .arg(&src)
                .args(["-o"])
                .arg(&exe);
                ctx.run_checked(&mut cc, &format!("clang++ {item_key}"))?;

                let mut rows = String::new();
                for run in 1..=3 {
                    if ctx.is_canceled() {
                        return Err(CanceledError("hwcounters perf stat".to_string()).into());
                    }
                    let t0 = Instant::now();
                    let mut pcmd = Command::new(&perf);
                    pcmd.args(["stat", "-x,", "-e", &events]).arg(&exe);
                    let out = ctx
                        .cancel
                        .run_output(&mut pcmd, &format!("perf stat {item_key}"))?;
                    let secs = t0.elapsed().as_secs_f64();
                    let stderr = String::from_utf8_lossy(&out.stderr);
                    let mut l1 = None;
                    let mut rf = None;
                    for line in stderr.lines() {
                        let cols: Vec<&str> = line.split(',').collect();
                        if cols.len() >= 3 {
                            if cols[2].ends_with("l1d_cache/u") {
                                l1 = cols[0].trim().parse::<u64>().ok();
                            } else if cols[2].ends_with("l1d_cache_refill/u") {
                                rf = cols[0].trim().parse::<u64>().ok();
                            }
                        }
                    }
                    let (Some(l1_val), Some(rf_val)) = (l1, rf) else {
                        bail!("perf stat returned no L1D counters for {item_key}: {stderr}");
                    };
                    rows.push_str(&format!("{suite},{kernel},{run},{l1_val},{rf_val},{secs:.2}\n"));
                }
                let item_csv = items_dir.join(format!("{suite}-{kernel}.csv"));
                atomic_write_string(&item_csv, &rows)?;
                Ok(ItemOutput::ok(Some(item_csv)))
            },
            |_item, done, total| {
                let _ = assemble_gb10_csv(&items_dir, &gb10_csv, ctx.mode);
                ctx.emit_live_partial(&format!(
                    "Cortex-X925 PMU: {done}/{total} kernels measured"
                ));
            },
        )?;
        let _ = assemble_gb10_csv(&items_dir, &gb10_csv, ctx.mode);
    }

    // Stage 3: cross-check & plot
    let scripts_dir = ctx
        .env
        .repo_root
        .join("new-data")
        .join("hwcounters")
        .join("scripts");
    ctx.run_stage(
        &specs[2],
        1,
        |item_key| match item_key {
            "summarize" => {
                // Compute self-contained 64 KiB 4-way modulo/hashed Cachegrind + Smith 4-way
                // prediction and merge live/local GB10 PMU measurements when present.
                build_hw_64k_comparison(ctx, &gb10_csv, &results_dir.join("comparison.csv"))?;
                ctx.emit_live_partial("HW counters 64 KiB 4-way comparison table updated");
                Ok(ItemOutput::ok(Some(results_dir.join("comparison.csv"))))
            }
            "plot" => {
                let fig_dir = ctx.work_dir.join("figures");
                fs::create_dir_all(&fig_dir)?;
                let mut cmd = Command::new(&python);
                cmd.arg(scripts_dir.join("40-plot.py"))
                    .env("HW_OUT", ctx.work_dir);
                if let Err(err) = ctx.run_checked(&mut cmd, "hwcounters 40-plot.py") {
                    if is_canceled_error(&err) {
                        return Err(err);
                    }
                    ctx.log(
                        LogLevel::Warn,
                        format!("hwcounters 40-plot.py skipped ({err:#}); live TUI comparison remains available."),
                    );
                }
                ctx.sync_plots();
                Ok(ItemOutput::ok(Some(fig_dir)))
            }
            other => bail!("unknown hwcounters summarize_plot item `{other}`"),
        },
        |_item, _done, _total| {},
    )?;

    Ok(if live_pmu {
        format!("HW Counters [{}] completed (live Cortex-X925 PMU)", ctx.mode.as_str())
    } else if gb10_csv.is_file() {
        format!(
            "HW Counters [{}] completed (GB10 PMU cross-check)",
            ctx.mode.as_str()
        )
    } else {
        format!(
            "HW Counters [{}] completed (64 KiB 4-way modulo vs uniform-set reproduction; live PMU requires Cortex-X925 + perf)",
            ctx.mode.as_str()
        )
    })
}

fn build_hw_64k_comparison(ctx: &RunContext<'_>, gb10_csv: &Path, dest: &Path) -> Result<()> {
    const HW_ASSOC: usize = 4;
    const HW_SETS: usize = 256;
    const HW_CAP_BYTES: u64 = (HW_ASSOC * HW_SETS) as u64 * BLOCK_BYTES;

    let runner = ctx.tool(&["cachegrind-runner"], Some("cachegrind-runner"));
    let scratch = ctx.work_dir.join("sim64k");
    fs::create_dir_all(&scratch)?;

    // Optional live or local GB10 PMU measurements keyed by (suite, kernel) -> Vec<(l1d_cache, refill)>
    let mut hw_runs: HashMap<(String, String), Vec<(f64, f64)>> = HashMap::new();
    if let Ok(text) = fs::read_to_string(gb10_csv) {
        let mut lines = text.lines();
        if lines.next().is_some() {
            for line in lines {
                let cols: Vec<&str> = line.split(',').collect();
                if cols.len() >= 5
                    && let (Ok(acc), Ok(rf)) = (cols[3].trim().parse::<f64>(), cols[4].trim().parse::<f64>())
                    && acc > 0.0
                {
                    hw_runs
                        .entry((cols[0].trim().to_string(), cols[1].trim().to_string()))
                        .or_default()
                        .push((acc, rf));
                }
            }
        }
    }

    let selected = kernels_for(DatasetId::HwCounters, ctx.mode);
    let mut out = String::from(
        "suite,kernel,hw_accesses,hw_refills,hw_refill_ratio,modulo4_sim,hashed4_sim,pred_4way,pred_fa,hw_minus_modulo4_sim_pp,hw_minus_hashed4_sim_pp,hw_minus_pred_4way_pp,hashed_minus_pred_4way_pp,modulo_minus_hashed_pp\n",
    );

    let run_64k_cg = |suite: &str, kernel: &str, hashed: bool| -> Result<f64> {
        let tag = if hashed { "hashed" } else { "modulo" };
        let db_path = scratch.join(format!("{suite}-{kernel}-{tag}.db"));
        let _ = fs::remove_file(&db_path);
        let input = kernel_mlir_path(&ctx.env.repo_root, suite, kernel);
        let mut cmd = Command::new(&runner);
        cmd.args(["-i"])
            .arg(&input)
            .args([
                "-B",
                &BLOCK_BYTES.to_string(),
                "-C",
                &HW_CAP_BYTES.to_string(),
                "-b",
                &BLOCK_BYTES.to_string(),
                "-c",
                &LL_BYTES.to_string(),
                "-a",
                &LL_ASSOC.to_string(),
                "--row-align",
                &ROW_ALIGN.to_string(),
                "--cache-sizes",
                &HW_CAP_BYTES.to_string(),
                "-A",
                &HW_ASSOC.to_string(),
                "--no-cooldown",
                "-d",
            ])
            .arg(&db_path);
        if hashed {
            cmd.arg("--hash");
        }
        ctx.run_checked(&mut cmd, &format!("hwcounters 64k 4-way {tag} {suite}/{kernel}"))?;
        let conn = Connection::open_with_flags(&db_path, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
        let (misses, total): (i64, i64) = conn.query_row(
            "SELECT d1_miss_count, total_access FROM records WHERE d1_associativity = ?1 LIMIT 1",
            [HW_ASSOC as i64],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )?;
        let _ = fs::remove_file(&db_path);
        if total <= 0 {
            bail!("zero total_access for {suite}/{kernel}");
        }
        Ok(misses as f64 / total as f64)
    };

    for (suite, kernel) in selected {
        if ctx.is_canceled() {
            return Err(CanceledError("hwcounters 64k comparison".to_string()).into());
        }
        let fa_path = ctx.ensure_fa_prediction(&suite, &kernel)?;
        let model = crate::datasets::metrics::MrcModel::load(&fa_path)
            .with_context(|| format!("failed to load FA model {}", fa_path.display()))?;
        let pred_4way = model.assoc_ratio(HW_ASSOC, HW_SETS, true);
        let pred_fa = model.ratio(HW_CAP_BYTES, true);
        let modulo4 = run_64k_cg(&suite, &kernel, false)?;
        let hashed4 = run_64k_cg(&suite, &kernel, true)?;

        let hashed_minus_pred = 100.0 * (hashed4 - pred_4way);
        let modulo_minus_hashed = 100.0 * (modulo4 - hashed4);

        if let Some(runs) = hw_runs.get(&(suite.clone(), kernel.clone()))
            && !runs.is_empty()
        {
            let mut accs: Vec<f64> = runs.iter().map(|r| r.0).collect();
            let mut rfs: Vec<f64> = runs.iter().map(|r| r.1).collect();
            accs.sort_by(f64::total_cmp);
            rfs.sort_by(f64::total_cmp);
            let acc = accs[accs.len() / 2];
            let rf = rfs[rfs.len() / 2];
            let ratio = rf / acc;
            let hm = 100.0 * (ratio - modulo4);
            let hh = 100.0 * (ratio - hashed4);
            let hp = 100.0 * (ratio - pred_4way);
            out.push_str(&format!(
                "{suite},{kernel},{acc:.0},{rf:.0},{ratio:.6},{modulo4:.6},{hashed4:.6},{pred_4way:.6},{pred_fa:.6},{hm:.6},{hh:.6},{hp:.6},{hashed_minus_pred:.6},{modulo_minus_hashed:.6}\n"
            ));
        } else {
            out.push_str(&format!(
                "{suite},{kernel},,,,{modulo4:.6},{hashed4:.6},{pred_4way:.6},{pred_fa:.6},,,,{hashed_minus_pred:.6},{modulo_minus_hashed:.6}\n"
            ));
        }
    }

    atomic_write_string(dest, &out)
}

fn copy_filtered_gb10_reference(ctx: &RunContext<'_>, dest: &Path) -> Result<()> {
    let ref_csv = ctx
        .env
        .repo_root
        .join("new-data")
        .join("hwcounters")
        .join("results")
        .join("gb10.csv");
    let text = fs::read_to_string(&ref_csv)
        .with_context(|| format!("missing bundled GB10 reference CSV {}", ref_csv.display()))?;
    if ctx.mode == RunMode::Full {
        return atomic_write_string(dest, &text);
    }
    let keep: HashSet<(String, String)> = kernels_for(DatasetId::HwCounters, ctx.mode)
        .into_iter()
        .collect();
    let mut out = String::new();
    for (idx, line) in text.lines().enumerate() {
        if idx == 0 {
            out.push_str(line);
            out.push('\n');
            continue;
        }
        let mut parts = line.split(',');
        if let (Some(s), Some(k)) = (parts.next(), parts.next())
            && keep.contains(&(s.to_string(), k.to_string()))
        {
            out.push_str(line);
            out.push('\n');
        }
    }
    atomic_write_string(dest, &out)
}

fn assemble_gb10_csv(items_dir: &Path, dest: &Path, mode: RunMode) -> Result<()> {
    let mut buf = String::from("suite,kernel,run,l1d_cache,l1d_cache_refill,seconds\n");
    for (suite, kernel) in kernels_for(DatasetId::HwCounters, mode) {
        if let Ok(text) = fs::read_to_string(items_dir.join(format!("{suite}-{kernel}.csv"))) {
            buf.push_str(&text);
        }
    }
    atomic_write_string(dest, &buf)
}

/// Build an up-to-date `DatasetOverview` by combining stage specs, SQLite checkpoint records,
/// persisted/computed metrics, and plot artifacts.
pub fn build_overview(
    dataset: DatasetId,
    mode: RunMode,
    env: &EnvInfo,
    db: &StateDb,
) -> Result<crate::types::DatasetOverview> {
    let specs = stages_for(dataset, mode);
    let stages = build_initial_stage_progress(dataset, mode, &specs, db);

    let has_any_progress = stages.iter().any(|s| s.completed_items > 0);
    let all_done = !stages.is_empty()
        && stages
            .iter()
            .all(|s| matches!(s.status, StageStatus::Completed | StageStatus::Skipped));

    let mut metrics = db.load_metrics(dataset, mode).unwrap_or_default();
    if metrics.is_empty()
        && has_any_progress
        && let Ok((computed, _)) = compute_metrics(dataset, mode, env, !all_done)
        && !computed.is_empty()
    {
        metrics = computed;
    }
    if metrics.is_empty() {
        metrics = crate::datasets::metrics::load_reference_metrics(dataset, env);
    }

    let mut plots = crate::datasets::catalog::default_plots_for(dataset, mode, env);
    if let Ok(saved) = db.load_plot_artifacts(dataset) {
        let saved_map: HashMap<String, PlotArtifact> =
            saved.into_iter().map(|p| (p.id.clone(), p)).collect();
        for plot in &mut plots {
            if let Some(sp) = saved_map.get(&plot.id) {
                if plot.reproduced_png.is_none()
                    && let Some(p) = &sp.reproduced_png
                    && p.exists()
                {
                    plot.reproduced_png = Some(p.clone());
                }
                if plot.reproduced_pdf.is_none()
                    && let Some(p) = &sp.reproduced_pdf
                    && p.exists()
                {
                    plot.reproduced_pdf = Some(p.clone());
                }
            }
        }
    }

    Ok(crate::types::DatasetOverview {
        dataset,
        mode,
        stages,
        metrics,
        plots,
    })
}

fn normalize_program_name(program: &str) -> &str {
    let no_ext = program.strip_suffix(".mlir").unwrap_or(program);
    no_ext.strip_prefix("const_").unwrap_or(no_ext)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::MetricVerdict;
    use tempfile::TempDir;

    fn test_env(root: PathBuf) -> EnvInfo {
        EnvInfo {
            hostname: "unit-host".to_string(),
            arch: "x86_64".to_string(),
            os_name: "Linux".to_string(),
            cpu_model: "Test CPU".to_string(),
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
            repo_root: root.clone(),
            work_dir: root.join("ae-work"),
        }
    }

    #[test]
    fn normalize_program_name_handles_polybench_and_einsum() {
        assert_eq!(normalize_program_name("const_gemm.mlir"), "gemm");
        assert_eq!(
            normalize_program_name("vector_outer_product.mlir"),
            "vector_outer_product"
        );
        assert_eq!(normalize_program_name("const_seidel-2d"), "seidel-2d");
        assert_eq!(normalize_program_name("atax"), "atax");
    }

    #[test]
    fn parse_item_helpers_handle_all_formats() {
        let a = parse_assoc_item("polybench/gemm@a12").ok();
        assert_eq!(a, Some(("polybench", "gemm", 12, false)));
        let m = parse_assoc_item("einsum/batch_matmul@a4-modulo").ok();
        assert_eq!(m, Some(("einsum", "batch_matmul", 4, true)));
        let p = parse_parallel_item("jacobi_2d@T4").ok();
        assert_eq!(p, Some(("jacobi_2d", 4)));
    }

    #[test]
    fn prune_parallel_traces_removes_traces_early_and_seq_only_when_all_done() {
        let tmp = TempDir::new().ok();
        assert!(tmp.is_some());
        if let Some(dir) = tmp {
            let trace_dir = dir.path().join("traces");
            let raw_dir = dir.path().join("raw");
            let _ = fs::create_dir_all(&trace_dir);
            let _ = fs::create_dir_all(&raw_dir);

            let t2_0 = trace_dir.join("gesummv-T2.t0.trace");
            let t2_1 = trace_dir.join("gesummv-T2.t1.trace");
            let t4_0 = trace_dir.join("gesummv-T4.t0.trace");
            let seq = trace_dir.join("gesummv-T2.seq");
            let _ = fs::write(&t2_0, "a");
            let _ = fs::write(&t2_1, "b");
            let _ = fs::write(&t4_0, "c");
            let _ = fs::write(&seq, "seq");
            let _ = fs::write(raw_dir.join("gesummv-T2.hw.json"), "{}");

            let lock = Mutex::new(());
            let removed1 = prune_parallel_traces(
                &trace_dir,
                &raw_dir,
                "gesummv",
                2,
                2,
                &[2, 4],
                &lock,
            );
            assert_eq!(removed1, 2);
            assert!(!t2_0.exists());
            assert!(!t2_1.exists());
            assert!(t4_0.exists());
            assert!(seq.exists()); // Must keep .seq until T=4 finishes!

            let _ = fs::write(raw_dir.join("gesummv-T4.hw.json"), "{}");
            let removed2 = prune_parallel_traces(
                &trace_dir,
                &raw_dir,
                "gesummv",
                4,
                2,
                &[2, 4],
                &lock,
            );
            assert_eq!(removed2, 2); // t4_0 + seq
            assert!(!t4_0.exists());
            assert!(!seq.exists());
        }
    }

    #[test]
    fn build_overview_aggregates_checkpoints_and_falls_back_to_reference_metrics() {
        let tmp = TempDir::new().ok();
        assert!(tmp.is_some());
        if let Some(dir) = tmp {
            let env = test_env(dir.path().to_path_buf());
            let db = StateDb::open_in_memory().ok();
            assert!(db.is_some());
            if let Some(db) = db {
                let out_file = dir.path().join("ok.json");
                let _ = fs::write(&out_file, "{}");
                let rec = CheckpointRecord {
                    dataset: DatasetId::FaAccuracy,
                    mode: RunMode::Quick,
                    stage_id: "predict".to_string(),
                    item_key: "einsum/vector_outer_product".to_string(),
                    status: StageStatus::Completed,
                    started_at: Some(Utc::now()),
                    finished_at: Some(Utc::now()),
                    wall_seconds: Some(0.42),
                    exit_code: Some(0),
                    output_path: Some(out_file.to_string_lossy().into_owned()),
                    sha256: None,
                    error_msg: None,
                };
                assert!(db.mark_item_finished(&rec).is_ok());
                let ov = build_overview(DatasetId::FaAccuracy, RunMode::Quick, &env, &db).ok();
                assert!(ov.is_some());
                if let Some(ov) = ov {
                    assert_eq!(ov.stages[0].completed_items, 1);
                    assert_eq!(ov.stages[0].total_items, 4);
                    assert!(!ov.metrics.is_empty());
                    assert_eq!(ov.metrics[0].verdict, MetricVerdict::Partial);
                }
            }
        }
    }
}
