use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::OsStr;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, mpsc::Sender};
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use rusqlite::{Connection, OpenFlags};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::cancel::{
    CancelHandle, CanceledError, check_success, is_canceled_error, useful_messages,
};

use crate::datasets::catalog::{
    ASSOC_CONV_MAX_POINTS, BLOCK_BYTES, COMMANDS_FILE, ELEMENTS_PER_BLOCK,
    LL_ASSOC, LL_BYTES, MAX_CACHE_BYTES, ROW_ALIGN, assocs_for, cachegrind_sizes,
    cost_gemm_sizes, cost_jacobi_sizes, cost_mrc_repeats, dataset_work_dir, default_plots_for,
    dinero_sizes, kernel_mlir_path, kernels_for, parallel_kernel_mlir_path, parallel_kernels_for,
    parallel_threads_for, set_counts_for, stage_workers, stages_for,
};
use crate::datasets::cpus::{Placement, allowed_cpus, place_threads};
use crate::datasets::curve::MrcModel;
use crate::db::{RunLock, StateDb, sha256_file};
use crate::env::{parse_cpu_list, read_perf_event_paranoid};
use crate::license;
use crate::reference::{GB10_COUNTERS_CSV, expected_item_seconds, parse_rows};
use crate::types::{
    CheckpointRecord, DatasetId, EnvInfo, LogLevel, ParallelConfig, RunMode,
    StageProgress, StageSpec, StageStatus, WorkerEvent,
};

const MAX_SHA256_BYTES: u64 = 64 * 1024 * 1024; // 64 MiB cap so huge binaries/traces aren't hashed

/// The last stage of each dataset. It makes the tables, and the figures from the tables.
const SUMMARY_STAGE: &str = "summarize_plot";

/// Delete the checkpoints and all output files of `dataset` in `mode`.
pub fn reset_dataset(env: &EnvInfo, db: &StateDb, dataset: DatasetId, mode: RunMode) -> Result<()> {
    let _lock = RunLock::acquire(&env.work_dir)?;
    db.reset_dataset(dataset, mode)?;
    remove_dir(&dataset_work_dir(env, mode, dataset))
}

/// Run a complete dataset pipeline (Quick or Full) with per-item SQLite checkpointing,
/// bounded worker pools, cancellation checks, and live ETA.
pub fn run_dataset(
    dataset: DatasetId,
    env: &EnvInfo,
    cfg: &ParallelConfig,
    db_path: &Path,
    tx: Sender<WorkerEvent>,
    cancel: CancelHandle,
) -> Result<()> {
    let mode = cfg.run_mode;
    let _lock = RunLock::acquire(&env.work_dir)?;
    let db = StateDb::open(db_path)
        .with_context(|| format!("failed to open state DB at {}", db_path.display()))?;
    db.recover_interrupted_items()?;
    if !missing_figures(dataset, mode, env).is_empty() {
        db.reset_stage(dataset, mode, SUMMARY_STAGE)?;
    }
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

    // A key that Symbolica refuses must not start several derivations at the same time.
    let symbolica_license =
        env.symbolica_licensed.then(|| license::configured_key(&db)).flatten();

    let ctx = RunContext {
        dataset,
        mode,
        env,
        cfg,
        work_dir: &work_dir,
        db: Mutex::new(db),
        tx: Mutex::new(tx),
        cancel,
        finished: Mutex::default(),
        symbolica: Mutex::default(),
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

    let canceled = ctx.is_canceled();
    let run_ok = outcome.is_ok() && !canceled;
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

    let saved = ctx.checkpoints(|db| db.finish_run(run_id, final_status, Some(&summary)));

    ctx.emit(WorkerEvent::DatasetFinished {
        dataset,
        ok: run_ok,
        summary,
    });

    if canceled {
        // Already emitted a clean stopped `DatasetFinished` event; avoid triggering a duplicate
        // error banner in callers.
        return Ok(());
    }
    outcome.and(saved)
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
    /// Work that [`RunContext::once`] did in this run.
    finished: Mutex<HashMap<String, Arc<Mutex<bool>>>>,
    /// Held while a program that uses Symbolica runs without a license.
    symbolica: Mutex<()>,
    symbolica_license: Option<String>,
}

impl<'a> RunContext<'a> {
    fn apply_symbolica_env(&self, cmd: &mut Command) {
        cmd.env("SYMBOLICA_HIDE_BANNER", "1");
        if let Some(key) = &self.symbolica_license {
            cmd.env(license::KEY_VARIABLE, key);
        }
    }

    /// Run a program that uses Symbolica, and return its wall time. Without a license, Symbolica
    /// allows one process per machine, so the programs wait for each other.
    fn run_symbolica(&self, cmd: &mut Command, label: &str) -> Result<f64> {
        self.apply_symbolica_env(cmd);
        let _guard = self.symbolica_license.is_none().then(|| lock(&self.symbolica));
        let start = Instant::now();
        self.run_checked(cmd, label)?;
        Ok(start.elapsed().as_secs_f64())
    }
}

/// How the analyzer counts the reuse windows. `--approximation-method=scale` depends on how a set
/// is split, so the two paths can give slightly different curves.
#[derive(Debug, Clone, Copy)]
enum DerivationPath {
    /// The path behind the accuracy results of the paper.
    Serial,
    /// All hardware threads, for derivation times.
    Parallel,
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

/// One stage while its items run.
struct StageRun<'a> {
    spec: &'a StageSpec,
    workers: usize,
    counts: Mutex<StageCounts>,
}

#[derive(Default)]
struct StageCounts {
    completed: usize,
    failed: usize,
    /// Items that did not come from a checkpoint, and their total time.
    executed: usize,
    seconds: f64,
    first_error: Option<String>,
}

impl<'a> RunContext<'a> {
    fn is_canceled(&self) -> bool {
        self.cancel.is_canceled()
    }

    fn run_checked(&self, cmd: &mut Command, label: &str) -> Result<String> {
        // The home directory can be read-only, and its Matplotlib settings change the figures.
        cmd.env("MPLCONFIGDIR", self.env.work_dir.join("matplotlib"));
        self.record_command(label, &command_line(cmd));
        self.cancel.run_checked(cmd, label)
    }

    /// Add a command to the list that the report shows, so that a reader can run it again.
    fn record_command(&self, label: &str, line: &str) {
        let path = self.work_dir.join(COMMANDS_FILE);
        let written = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .and_then(|mut file| file.write_all(format!("# {label}\n{line}\n\n").as_bytes()));
        if let Err(err) = written {
            tracing::warn!("failed to write {}: {err}", path.display());
        }
    }

    /// Read or change the checkpoints. A run that cannot save its progress must stop.
    fn checkpoints<T>(&self, access: impl FnOnce(&StateDb) -> Result<T>) -> Result<T> {
        access(&lock(&self.db)).with_context(|| {
            format!(
                "cannot save the progress in {}. Check the free disk space, and run the same command again",
                self.env.work_dir.display()
            )
        })
    }

    /// Do `work` for `key` one time in this run. Other callers wait until it is done.
    fn once(&self, key: &str, work: impl FnOnce() -> Result<()>) -> Result<()> {
        let done = Arc::clone(lock(&self.finished).entry(key.to_string()).or_default());
        let mut done = lock(&done);
        if !*done {
            work()?;
            *done = true;
        }
        Ok(())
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

    fn sync_plots(&self) {
        for plot in default_plots_for(self.dataset, self.mode, self.env) {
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

    /// Derive the miss-ratio curve of `input` into `out` and return the wall time.
    fn derive(
        &self,
        input: &Path,
        out: &Path,
        path: DerivationPath,
        lower_bounds: &[u64],
        label: &str,
    ) -> Result<f64> {
        let tmp = out.with_extension("json.tmp");
        let mut cmd = Command::new(self.tool(&["analyzer"], Some("analyzer")));
        if let DerivationPath::Serial = path {
            cmd.env("ANALYZER_SERIAL_RELATION", "1");
        }
        cmd.arg("-i")
            .arg(input)
            .args(["--json", "-o"])
            .arg(&tmp)
            .args(["barvinok", &format!("--block-size={ELEMENTS_PER_BLOCK}")])
            .args(lower_bounds.iter().map(|b| format!("--symbol-lowerbound={b}")))
            .args(["--barvinok-arg=--approximation-method=scale", "--infinite-repeat"]);
        let seconds = self.run_symbolica(&mut cmd, label)?;
        fs::rename(&tmp, out).with_context(|| format!("failed to write {}", out.display()))?;
        Ok(seconds)
    }

    /// Derive the fully associative curve of a kernel, and write the time next to it.
    fn derive_fa_prediction(&self, suite: &str, kernel: &str) -> Result<PathBuf> {
        let out = self.fa_prediction_path(suite, kernel);
        fs::create_dir_all(self.fa_predictions_root().join(suite))?;
        let input = kernel_mlir_path(&self.env.repo_root, suite, kernel);
        let label = format!("analyzer {suite}/{kernel}");
        let seconds = self.derive(&input, &out, DerivationPath::Serial, &[], &label)?;
        atomic_write_string(
            &out.with_extension("timing"),
            &format!("{suite},{kernel},{seconds:.3},0\n"),
        )?;
        Ok(out)
    }

    /// The fully associative curve that `fa-accuracy` derives. A dataset that needs it before
    /// `fa-accuracy` has run derives it here, and `fa-accuracy` then uses the same checkpoint.
    fn ensure_fa_prediction(&self, suite: &str, kernel: &str) -> Result<PathBuf> {
        let (dataset, mode, stage) = (DatasetId::FaAccuracy, self.mode, "predict");
        let item = format!("{suite}/{kernel}");
        self.once(&format!("{stage} {item}"), || {
            if self.checkpoints(|db| db.is_item_completed(dataset, mode, stage, &item))? {
                return Ok(());
            }
            // `hw-counters` also needs curves of kernels that are not part of `fa-accuracy`.
            if kernels_for(dataset, mode).iter().any(|(s, k)| s == suite && k == kernel) {
                self.checkpoints(|db| db.reset_stage(dataset, mode, SUMMARY_STAGE))?;
            }
            let start = Instant::now();
            let out = self.derive_fa_prediction(suite, kernel)?;
            let record = CheckpointRecord {
                dataset,
                wall_seconds: Some(start.elapsed().as_secs_f64()),
                exit_code: Some(0),
                ..self.record(stage, &item, StageStatus::Completed, Some(&out))
            };
            self.checkpoints(|db| db.mark_item_finished(&record))
        })?;
        Ok(self.fa_prediction_path(suite, kernel))
    }

    /// Collect the derivation times of the fully associative curves in one table.
    fn assemble_fa_timing(&self) -> Result<PathBuf> {
        let dest = self.fa_predictions_root().join("timing.csv");
        let parts = kernels_for(DatasetId::FaAccuracy, self.mode)
            .into_iter()
            .map(|(suite, kernel)| {
                self.fa_prediction_path(&suite, &kernel).with_extension("timing")
            });
        join_rows(&dest, "suite,kernel,wall_seconds,exit_code", parts)?;
        Ok(dest)
    }

    fn fa_predictions_root(&self) -> PathBuf {
        dataset_work_dir(self.env, self.mode, DatasetId::FaAccuracy).join("predictions")
    }

    fn fa_prediction_path(&self, suite: &str, kernel: &str) -> PathBuf {
        self.fa_predictions_root()
            .join(suite)
            .join(format!("{kernel}.json"))
    }

    /// Compile the program that writes the access trace of `input` to its standard output. The
    /// program appears at `exe` only when it is complete.
    fn build_trace_program(&self, input: &Path, exe: &Path, options: &[&str]) -> Result<()> {
        let mut cmd = self.simulator(input, MAX_CACHE_BYTES);
        cmd.args(options);
        self.compile_program(cmd, "--emit-trace-program", exe)
    }

    /// Let the simulator `cmd` compile the program of the option `emit` to `exe`.
    fn compile_program(&self, mut cmd: Command, emit: &str, exe: &Path) -> Result<()> {
        let partial = exe.with_extension("partial");
        cmd.arg(emit)
            .arg(&partial)
            .arg("--dump-program")
            .arg(exe.with_extension("cxx"));
        let built = self
            .run_checked(&mut cmd, &format!("compile {}", trace_label(exe)))
            .and_then(|_| fs::rename(&partial, exe).context("failed to rename the trace program"));
        if built.is_err() {
            let _ = fs::remove_file(&partial);
        }
        built
    }

    /// `cachegrind-runner` for `input`, with the block, cache and array-layout options that every
    /// call needs.
    fn simulator(&self, input: &Path, cache_bytes: u64) -> Command {
        let mut cmd = Command::new(self.tool(&["cachegrind-runner"], Some("cachegrind-runner")));
        cmd.arg("-i").arg(input);
        for (option, value) in [
            ("-B", BLOCK_BYTES),
            ("-C", cache_bytes),
            ("-b", BLOCK_BYTES),
            ("-c", LL_BYTES),
            ("-a", LL_ASSOC as u64),
            ("--row-align", ROW_ALIGN as u64),
        ] {
            cmd.arg(option).arg(value.to_string());
        }
        cmd
    }

    /// Run a script of `new-data` that fills `output`. The directory is empty at the start, so
    /// that no file of an earlier run stays when the script fails.
    fn run_script(&self, script: &str, output: &Path, variables: &[(&str, &OsStr)]) -> Result<()> {
        remove_dir(output)?;
        fs::create_dir_all(output)?;
        let mut cmd = Command::new(self.tool(&["python3"], None));
        cmd.arg(self.env.repo_root.join("new-data").join(script))
            .envs(variables.iter().copied());
        self.run_checked(&mut cmd, script).map(|_| ())
    }

    /// Pipe a trace generator binary directly into `dineroIV` and parse `(fetches, misses)`.
    fn run_dinero_pipe(
        &self,
        exe: &Path,
        dinero: &Path,
        dsize: u64,
        assoc: usize,
        numsets_env: Option<usize>,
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

        let label = format!("dineroIV for {}", trace_label(exe));
        self.record_command(&label, &format!("{} | {}", command_line(&gen_cmd), command_line(&d4_cmd)));
        let (gen_out, d4_out) = self.cancel.run_piped(&mut gen_cmd, &mut d4_cmd, &label)?;
        let wall = t0.elapsed().as_secs_f64();

        // Check the simulator first: when it stops early, the generator fails too.
        check_success(&d4_out, &label)?;
        check_success(&gen_out, &trace_label(exe))?;

        let stdout = String::from_utf8_lossy(&d4_out.stdout);
        let counter = |name: &str| {
            stdout
                .lines()
                .find(|line| line.starts_with(name))
                .and_then(|line| line.split_whitespace().nth(2)?.parse::<u64>().ok())
                .ok_or_else(|| anyhow!("dineroIV printed no `{}` for {}", name.trim(), exe.display()))
        };
        let fetches = counter(" Demand Fetches")?;
        let misses = counter(" Demand Misses")?;
        if fetches == 0 {
            bail!("dineroIV reported 0 demand fetches for {}", exe.display());
        }
        Ok((fetches, misses, wall))
    }

    /// The first figure of the dataset, after a check that all of them exist.
    fn first_figure(&self) -> Result<PathBuf> {
        let missing = missing_figures(self.dataset, self.mode, self.env);
        if !missing.is_empty() {
            bail!("the plot script did not write {}", missing.join(", "));
        }
        default_plots_for(self.dataset, self.mode, self.env)
            .into_iter()
            .find_map(|plot| plot.reproduced_png)
            .ok_or_else(|| anyhow!("{} has no figures", self.dataset))
    }

    /// Run the items of a stage on up to `max_workers` threads. An item with a valid checkpoint
    /// does not run again. A failed item does not stop the others.
    ///
    /// `post_item_fn` updates files for the live report, one call at a time. The caller writes the
    /// same files after the stage, and reports the errors there.
    fn run_stage<F, P>(
        &self,
        spec: &StageSpec,
        max_workers: usize,
        work_fn: F,
        post_item_fn: P,
    ) -> Result<()>
    where
        F: Fn(&str) -> Result<ItemOutput> + Sync,
        P: Fn(&str) + Sync,
    {
        let total = spec.items.len();
        let stage_start = Instant::now();
        self.emit(WorkerEvent::StageStarted {
            dataset: self.dataset,
            stage_id: spec.id.clone(),
            total_items: total,
        });

        let workers = max_workers.clamp(1, total.max(1));
        let mut items: Vec<&str> = spec.items.iter().map(String::as_str).collect();
        if workers > 1 {
            // A long item that starts last would keep one worker busy while the others wait.
            let expected = |item: &str| {
                expected_item_seconds(self.mode, self.dataset, &spec.id, item).unwrap_or(0.0)
            };
            items.sort_by(|a, b| expected(b).total_cmp(&expected(a)));
        }
        let stage = StageRun { spec, workers, counts: Mutex::default() };
        let live_files = Mutex::new(());
        let outcome = parallel_map(&items, workers, |item| {
            if self.run_item(&stage, item, &work_fn)? {
                let _guard = lock(&live_files);
                post_item_fn(item);
            }
            Ok(())
        });

        let StageCounts { failed, first_error, .. } = std::mem::take(&mut *lock(&stage.counts));
        self.emit(WorkerEvent::StageFinished {
            dataset: self.dataset,
            stage_id: spec.id.clone(),
            status: if self.is_canceled() {
                StageStatus::Pending
            } else if outcome.is_err() || failed > 0 {
                StageStatus::Failed
            } else {
                StageStatus::Completed
            },
            elapsed_secs: stage_start.elapsed().as_secs_f64(),
        });
        outcome?;
        match first_error {
            Some(error) => bail!("{failed} of {total} items failed. First error: {error}"),
            None => Ok(()),
        }
    }

    /// Run one item, unless it has a valid checkpoint. Return `true` when it made new output. An
    /// error stops the stage: the run was canceled, or the checkpoints are not accessible.
    fn run_item(
        &self,
        run: &StageRun<'_>,
        item: &str,
        work_fn: impl Fn(&str) -> Result<ItemOutput>,
    ) -> Result<bool> {
        let (dataset, mode, stage) = (self.dataset, self.mode, run.spec.id.as_str());
        let canceled = || CanceledError(format!("{stage}/{item}"));
        if self.is_canceled() {
            return Err(canceled().into());
        }
        if self.checkpoints(|db| db.is_item_completed(dataset, mode, stage, item))? {
            lock(&run.counts).completed += 1;
            let note = Some("cached/checkpointed".to_string());
            self.emit_item_finished(run, item, true, 0.0, note);
            return Ok(false);
        }

        self.checkpoints(|db| {
            // The tables use the output of each earlier item, and the figures use the tables.
            if stage != SUMMARY_STAGE || item == run.spec.items[0] {
                db.reset_stage(dataset, mode, SUMMARY_STAGE)?;
            }
            db.mark_item_started(dataset, mode, stage, item)
        })?;
        self.emit(WorkerEvent::ItemStarted {
            dataset,
            stage_id: stage.to_string(),
            item_key: item.to_string(),
            completed: lock(&run.counts).completed,
            total: run.spec.items.len(),
        });

        let start = Instant::now();
        let outcome = work_fn(item).and_then(|out| match &out.output_path {
            Some(path) if !path.exists() => bail!("{} was not written", path.display()),
            _ => Ok(out),
        });
        let wall_secs = start.elapsed().as_secs_f64();
        if let Err(err) = &outcome
            && (self.is_canceled() || is_canceled_error(err))
        {
            self.checkpoints(|db| db.reset_running_item(dataset, mode, stage, item))?;
            return Err(canceled().into());
        }

        let mut record = match &outcome {
            Ok(out) => CheckpointRecord {
                exit_code: out.exit_code,
                ..self.record(stage, item, StageStatus::Completed, out.output_path.as_deref())
            },
            Err(err) => CheckpointRecord {
                exit_code: Some(1),
                error_msg: Some(format!("{err:#}")),
                ..self.record(stage, item, StageStatus::Failed, None)
            },
        };
        record.wall_seconds = Some(wall_secs);
        self.checkpoints(|db| db.mark_item_finished(&record))?;

        let (ok, note) = match outcome {
            Ok(out) => (true, out.note),
            Err(_) => (false, record.error_msg),
        };
        {
            let mut counts = lock(&run.counts);
            counts.executed += 1;
            counts.seconds += wall_secs;
            if ok {
                counts.completed += 1;
            } else {
                counts.failed += 1;
                let error = format!("{stage}/{item}: {}", note.as_deref().unwrap_or_default());
                self.log(LogLevel::Error, &error);
                counts.first_error.get_or_insert(error);
            }
        }
        self.emit_item_finished(run, item, ok, wall_secs, note);
        Ok(ok)
    }

    fn emit_item_finished(
        &self,
        run: &StageRun<'_>,
        item: &str,
        ok: bool,
        wall_secs: f64,
        note: Option<String>,
    ) {
        let total = run.spec.items.len();
        let (completed, eta_secs) = {
            let counts = lock(&run.counts);
            (counts.completed, counts.remaining_seconds(total, run.workers))
        };
        self.emit(WorkerEvent::ItemFinished {
            dataset: self.dataset,
            stage_id: run.spec.id.clone(),
            item_key: item.to_string(),
            ok,
            wall_secs,
            completed,
            total,
            eta_secs,
            note,
        });
    }

    /// A checkpoint of an item of this dataset, with the digest of its output.
    fn record(
        &self,
        stage: &str,
        item: &str,
        status: StageStatus,
        output: Option<&Path>,
    ) -> CheckpointRecord {
        CheckpointRecord {
            dataset: self.dataset,
            mode: self.mode,
            stage_id: stage.to_string(),
            item_key: item.to_string(),
            status,
            started_at: None,
            finished_at: None,
            wall_seconds: None,
            exit_code: None,
            output_path: output.map(|path| path.to_string_lossy().into_owned()),
            sha256: output.and_then(maybe_sha256),
            error_msg: None,
        }
    }

    fn skip_stage(&self, spec: &StageSpec, reason: &str) {
        let total = spec.items.len();
        self.emit(WorkerEvent::StageStarted {
            dataset: self.dataset,
            stage_id: spec.id.clone(),
            total_items: total,
        });
        for (idx, item_key) in spec.items.iter().enumerate() {
            let record = CheckpointRecord {
                wall_seconds: Some(0.0),
                error_msg: Some(reason.to_string()),
                ..self.record(&spec.id, item_key, StageStatus::Skipped, None)
            };
            // The next run skips an item again when this record is not saved.
            let _ = lock(&self.db).mark_item_finished(&record);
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

impl StageCounts {
    /// Expected time for the items that are left, from the mean time of those that ran.
    fn remaining_seconds(&self, total: usize, workers: usize) -> Option<f64> {
        let left = total - self.completed - self.failed;
        if left == 0 {
            return Some(0.0);
        }
        (self.executed > 0)
            .then(|| self.seconds / self.executed as f64 * left as f64 / workers as f64)
    }
}

/// Lock `mutex`. A thread that panics stops the run, so a poisoned lock needs no other handling.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn remove_dir(path: &Path) -> Result<()> {
    match fs::remove_dir_all(path) {
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        result => result.with_context(|| format!("failed to delete {}", path.display())),
    }
}

/// Ids of the figures that `dataset` makes in `mode` and that do not exist.
fn missing_figures(dataset: DatasetId, mode: RunMode, env: &EnvInfo) -> Vec<String> {
    default_plots_for(dataset, mode, env)
        .into_iter()
        .filter(|plot| plot.reproduced_png.is_none())
        .map(|plot| plot.id)
        .collect()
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
                    StageStatus::Completed => completed += 1,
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

/// Name of a trace program in messages.
fn trace_label(exe: &Path) -> String {
    format!("trace program {}", exe.file_name().unwrap_or(exe.as_os_str()).to_string_lossy())
}

/// Load a curve that the analyzer wrote.
fn load_model(path: &Path) -> Result<MrcModel> {
    MrcModel::load(path).ok_or_else(|| anyhow!("{} has no miss-ratio curve", path.display()))
}

/// `cmd` as text for a shell. The license key is a secret and is left out.
fn command_line(cmd: &Command) -> String {
    let quote = |text: &OsStr| {
        let text = text.to_string_lossy();
        let plain = |c: char| c.is_ascii_alphanumeric() || "_-./=:,+@%".contains(c);
        if !text.is_empty() && text.chars().all(plain) {
            text.into_owned()
        } else {
            format!("'{}'", text.replace('\'', r"'\''"))
        }
    };
    let variables = cmd
        .get_envs()
        .filter(|(name, _)| *name != license::KEY_VARIABLE)
        .filter_map(|(name, value)| Some(format!("{}={}", name.to_string_lossy(), quote(value?))));
    let words = std::iter::once(cmd.get_program()).chain(cmd.get_args()).map(quote);
    variables.chain(words).collect::<Vec<_>>().join(" ")
}

fn atomic_write_string(path: &Path, content: &str) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut partial = path.as_os_str().to_owned();
    partial.push(".partial");
    fs::write(&partial, content)
        .and_then(|()| fs::rename(&partial, path))
        .with_context(|| format!("failed to write {}", path.display()))
}

/// Write `header` and the rows of the finished items to `dest`.
fn join_rows(dest: &Path, header: &str, parts: impl IntoIterator<Item = PathBuf>) -> Result<()> {
    let mut text = format!("{header}\n");
    for part in parts {
        match fs::read_to_string(&part) {
            Ok(rows) => text.push_str(&rows),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(err).with_context(|| format!("failed to read {}", part.display())),
        }
    }
    atomic_write_string(dest, &text)
}

/// Update a file for the live report. The end of the stage writes it again and reports the error.
fn update_live(result: Result<()>) {
    if let Err(err) = result {
        tracing::debug!("live file not updated: {err:#}");
    }
}

fn find_stage<'a>(specs: &'a [StageSpec], id: &str) -> Result<&'a StageSpec> {
    specs
        .iter()
        .find(|s| s.id == id)
        .ok_or_else(|| anyhow!("the dataset has no stage `{id}`"))
}

/// Apply `f` to every item on `threads` threads. The results keep the order of `items`. After an
/// error, no new item starts.
fn parallel_map<T: Sync, R: Send>(
    items: &[T],
    threads: usize,
    f: impl Fn(&T) -> Result<R> + Sync,
) -> Result<Vec<R>> {
    let next = AtomicUsize::new(0);
    let mut results: Vec<(usize, Result<R>)> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads.clamp(1, items.len().max(1)))
            .map(|_| {
                scope.spawn(|| {
                    let mut done = Vec::new();
                    loop {
                        let index = next.fetch_add(1, Ordering::Relaxed);
                        let Some(item) = items.get(index) else { break };
                        let result = f(item);
                        let failed = result.is_err();
                        done.push((index, result));
                        if failed {
                            next.store(items.len(), Ordering::Relaxed);
                        }
                    }
                    done
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|w| w.join().expect("worker thread panicked"))
            .collect()
    });
    results.sort_by_key(|(index, _)| *index);
    results.into_iter().map(|(_, result)| result).collect()
}

// ============================================================================
// Dataset 1: Fully Associative Accuracy
// ============================================================================

fn run_fa_accuracy(ctx: &RunContext<'_>, specs: &[StageSpec]) -> Result<String> {
    let dinero = ctx.tool(&["dineroIV"], None);
    let cg_dir = ctx.work_dir.join("cachegrind");
    let d4_dir = ctx.work_dir.join("dinero");
    fs::create_dir_all(cg_dir.join("items"))?;
    fs::create_dir_all(d4_dir.join("build"))?;

    const HEADER: &str = "suite,kernel,cache_bytes,misses,total_access,wall_seconds";
    let assemble = |items: &Path, dest: &Path, suite: &str| {
        assemble_suite_csv(items, &dest.join(format!("{suite}.csv")), suite, HEADER, ctx.mode)
    };

    let predict = || {
        let spec = find_stage(specs, "predict")?;
        ctx.run_stage(
            spec,
            stage_workers(DatasetId::FaAccuracy, &spec.id, ctx.cfg),
            |item_key| {
                let (suite, kernel) = split_suite_kernel(item_key)?;
                Ok(ItemOutput::ok(Some(ctx.derive_fa_prediction(suite, kernel)?)))
            },
            |_item| update_live(ctx.assemble_fa_timing().map(|_| ())),
        )
    };

    let cachegrind = || {
        let spec = find_stage(specs, "cachegrind")?;
        let sizes = cachegrind_sizes(ctx.mode)
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join(",");
        let workers = stage_workers(DatasetId::FaAccuracy, &spec.id, ctx.cfg);
        let threads = ctx.cfg.sim_jobs.div_ceil(workers).max(1);
        ctx.run_stage(
            spec,
            workers,
            |item_key| {
                let (suite, kernel) = split_suite_kernel(item_key)?;
                let input = kernel_mlir_path(&ctx.env.repo_root, suite, kernel);
                let item_db = cg_dir.join("items").join(format!("{suite}-{kernel}.db"));
                let item_csv = cg_dir.join("items").join(format!("{suite}-{kernel}.csv"));
                let _ = fs::remove_file(&item_db);
                let mut cmd = ctx.simulator(&input, MAX_CACHE_BYTES);
                cmd.env("RAYON_NUM_THREADS", threads.to_string())
                    .args(["--cache-sizes", &sizes, "--no-cooldown", "-d"])
                    .arg(&item_db);
                ctx.run_checked(&mut cmd, &format!("cachegrind {item_key}"))?;
                export_fa_cachegrind_db(&item_db, &item_csv, suite)?;
                Ok(ItemOutput::ok(Some(item_csv)))
            },
            |item| {
                if let Ok((suite, _)) = split_suite_kernel(item) {
                    update_live(assemble(&cg_dir.join("items"), &cg_dir, suite));
                }
            },
        )
    };

    let dinero_sweep = || {
        let spec = find_stage(specs, "dinero")?;
        // The largest capacities are the slowest.
        let mut sizes = dinero_sizes(ctx.mode);
        sizes.reverse();
        let workers = stage_workers(DatasetId::FaAccuracy, &spec.id, ctx.cfg);
        let threads = ctx.cfg.sim_jobs.div_ceil(workers).max(1);
        ctx.run_stage(
            spec,
            workers,
            |item_key| {
                let (suite, kernel) = split_suite_kernel(item_key)?;
                let input = kernel_mlir_path(&ctx.env.repo_root, suite, kernel);
                let build = d4_dir.join("build");
                let exe = build.join(format!("{suite}-{kernel}"));
                let item_csv = build.join(format!("{suite}-{kernel}.csv"));
                ctx.build_trace_program(&input, &exe, &[])?;
                let rows = parallel_map(&sizes, threads, |&size| {
                    if ctx.is_canceled() {
                        return Err(CanceledError("dineroIV sweep".to_string()).into());
                    }
                    let assoc = (size / BLOCK_BYTES) as usize;
                    let (fetches, misses, wall) =
                        ctx.run_dinero_pipe(&exe, &dinero, size, assoc, None)?;
                    Ok(format!("{suite},{kernel},{size},{misses},{fetches},{wall:.3}\n"))
                })?;
                let content: String = rows.into_iter().rev().collect();
                atomic_write_string(&item_csv, &content)?;
                Ok(ItemOutput::ok(Some(item_csv)))
            },
            |item| {
                if let Ok((suite, _)) = split_suite_kernel(item) {
                    update_live(assemble(&d4_dir.join("build"), &d4_dir, suite));
                }
            },
        )
    };

    // A derivation uses one thread, so it runs next to the simulations.
    std::thread::scope(|scope| {
        let derivations = scope.spawn(predict);
        let simulations = cachegrind().and_then(|()| dinero_sweep());
        let derivations = derivations
            .join()
            .unwrap_or_else(|_| Err(anyhow!("the derivation thread panicked")));
        simulations.and(derivations)
    })?;

    // Assemble the suite files also when every item came from a checkpoint.
    for suite in ["einsum", "polybench"] {
        assemble(&cg_dir.join("items"), &cg_dir, suite)?;
        assemble(&d4_dir.join("build"), &d4_dir, suite)?;
    }
    ctx.assemble_fa_timing()?;

    // Stage 4: summarize & plot
    ctx.run_stage(
        find_stage(specs, SUMMARY_STAGE)?,
        1,
        |item_key| {
            let variables = [("NEWDATA_OUT", ctx.work_dir.as_os_str())];
            match item_key {
                "summarize" => {
                    let tables = ctx.work_dir.join("tables");
                    ctx.run_script("scripts/50-summarize.py", &tables, &variables)?;
                    Ok(ItemOutput::ok(Some(tables.join("curves.csv"))))
                }
                "plot" => {
                    let figures = ctx.work_dir.join("figures");
                    ctx.run_script("scripts/60-plot.py", &figures, &variables)?;
                    ctx.sync_plots();
                    Ok(ItemOutput::ok(Some(ctx.first_figure()?)))
                }
                other => bail!("unknown FA summarize_plot item `{other}`"),
            }
        },
        |_item| {},
    )?;

    Ok(format!(
        "FA Accuracy [{}] completed ({} kernels)",
        ctx.mode.as_str(),
        kernels_for(DatasetId::FaAccuracy, ctx.mode).len()
    ))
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
) -> Result<()> {
    let parts = kernels_for(DatasetId::FaAccuracy, mode)
        .into_iter()
        .filter(|(s, _)| s == suite)
        .map(|(_, kernel)| items_dir.join(format!("{suite}-{kernel}.csv")));
    join_rows(dest, header, parts)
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
    let dinero = ctx.tool(&["dineroIV"], None);

    let pred_dir = ctx.work_dir.join("predictions");
    let d4_dir = ctx.work_dir.join("dinero");
    let cg_dir = ctx.work_dir.join("cachegrind");
    fs::create_dir_all(pred_dir.join("einsum"))?;
    fs::create_dir_all(pred_dir.join("polybench"))?;
    fs::create_dir_all(d4_dir.join("build"))?;
    fs::create_dir_all(cg_dir.join("items"))?;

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
            let n = load_model(&fa_path)?.turning_points.len();
            if n > ASSOC_CONV_MAX_POINTS {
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
        |_item| {},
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
            let program = format!("{suite}-{kernel}-hashed");
            let exe = d4_dir.join("build").join(&program);
            ctx.once(&program, || ctx.build_trace_program(&input, &exe, &["--hash"]))?;

            let mut rows = BTreeMap::<usize, String>::new();
            for &sets in &rev_sets {
                if ctx.is_canceled() {
                    return Err(CanceledError("associativity dineroIV".to_string()).into());
                }
                let size = (assoc * sets) as u64 * BLOCK_BYTES;
                let pow2 = size.next_power_of_two();
                let (fetches, misses, wall) =
                    ctx.run_dinero_pipe(&exe, &dinero, pow2, assoc, Some(sets))?;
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
        |item| {
            if let Ok((suite, _, assoc, _)) = parse_assoc_item(item) {
                let items = d4_dir.join("build");
                update_live(assemble_assoc_csv(&items, &d4_dir, suite, assoc, "", ctx.mode));
            }
        },
    )?;

    // Stage 3: Cachegrind cross-check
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

            let mut cmd = ctx.simulator(&input, max_c);
            cmd.env("RAYON_NUM_THREADS", ctx.cfg.sim_jobs.max(1).to_string())
                .args(["-A", &assoc.to_string()]);
            if !modulo {
                cmd.arg("--hash");
            }
            cmd.args(["--cache-sizes", &sizes, "--no-cooldown", "-d"])
                .arg(&item_db);
            ctx.run_checked(&mut cmd, &format!("assoc cachegrind {item_key}"))?;
            export_assoc_cachegrind_db(&item_db, &item_csv, suite, assoc)?;
            Ok(ItemOutput::ok(Some(item_csv)))
        },
        |item| {
            if let Ok((suite, _, assoc, modulo)) = parse_assoc_item(item) {
                let tag = if modulo { "-modulo" } else { "" };
                let items = cg_dir.join("items");
                update_live(assemble_assoc_csv(&items, &cg_dir, suite, assoc, tag, ctx.mode));
            }
        },
    )?;

    // Assemble the files also when every item came from a checkpoint.
    for suite in ["einsum", "polybench"] {
        for &assoc in assocs_for(ctx.mode) {
            assemble_assoc_csv(&d4_dir.join("build"), &d4_dir, suite, assoc, "", ctx.mode)?;
            assemble_assoc_csv(&cg_dir.join("items"), &cg_dir, suite, assoc, "", ctx.mode)?;
        }
        if ctx.mode == RunMode::Full {
            for assoc in [4, 12] {
                let items = cg_dir.join("items");
                assemble_assoc_csv(&items, &cg_dir, suite, assoc, "-modulo", ctx.mode)?;
            }
        }
    }

    // Stage 4: summarize & plot
    ctx.run_stage(
        find_stage(specs, SUMMARY_STAGE)?,
        1,
        |item_key| {
            let predictions = ctx.fa_predictions_root();
            let variables = [
                ("ASSOC_OUT", ctx.work_dir.as_os_str()),
                ("FA_PREDS_DIR", predictions.as_os_str()),
            ];
            match item_key {
                "summarize" => {
                    for (suite, kernel) in kernels_for(DatasetId::Associativity, ctx.mode) {
                        ctx.ensure_fa_prediction(&suite, &kernel)?;
                    }
                    let tables = ctx.work_dir.join("tables");
                    ctx.run_script("associativity/scripts/40-summarize.py", &tables, &variables)?;
                    Ok(ItemOutput::ok(Some(tables.join("points.csv"))))
                }
                "plot" => {
                    let figures = ctx.work_dir.join("figures");
                    ctx.run_script("associativity/scripts/50-plot.py", &figures, &variables)?;
                    ctx.sync_plots();
                    Ok(ItemOutput::ok(Some(ctx.first_figure()?)))
                }
                other => bail!("unknown associativity summarize_plot item `{other}`"),
            }
        },
        |_item| {},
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
    let parts = kernels_for(DatasetId::Associativity, mode)
        .into_iter()
        .filter(|(s, _)| s == suite)
        .map(|(_, kernel)| items_dir.join(format!("{suite}-{kernel}-a{assoc}{tag}.csv")));
    join_rows(
        &out_dir.join(format!("{suite}-a{assoc}{tag}.csv")),
        "suite,kernel,assoc,sets,cache_bytes,misses,total_access,wall_seconds",
        parts,
    )
}

// ============================================================================
// Dataset 3: Analysis & Prediction Cost
// ============================================================================

fn run_cost(ctx: &RunContext<'_>, specs: &[StageSpec]) -> Result<String> {
    let mrc_bin = ctx.tool(&["mrc"], Some("mrc"));
    let dinero = ctx.tool(&["dineroIV"], None);

    let results_dir = ctx.work_dir.join("results");
    let items_dir = results_dir.join("items");
    let kernels_dir = ctx.work_dir.join("kernels");
    let build_dir = ctx.work_dir.join("build");
    fs::create_dir_all(&items_dir)?;
    fs::create_dir_all(&kernels_dir)?;
    fs::create_dir_all(&build_dir)?;
    atomic_write_string(
        &results_dir.join("machine.txt"),
        &format!("{}\n", ctx.env.cpu_model),
    )?;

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
            let model = load_model(&pred_json)?;
            let n_pts = model.turning_points.len();

            let mut times_ms = Vec::with_capacity(repeats);
            for _ in 0..repeats {
                let mut cmd = Command::new(&mrc_bin);
                cmd.args(["-i"])
                    .arg(&pred_json)
                    .args(["-c", "32768", "-b", &BLOCK_BYTES.to_string()]);
                times_ms.push(1000.0 * ctx.run_symbolica(&mut cmd, &format!("mrc {item_key}"))?);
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
            let nanoseconds = query_nanoseconds(&model, &cachegrind_sizes(ctx.mode));
            atomic_write_string(
                &items_dir.join(format!("query-{suite}-{kernel}.csv")),
                &format!("{suite},{kernel},{nanoseconds:.2}\n"),
            )?;
            Ok(ItemOutput::ok(Some(item_csv)))
        },
        |_item| update_live(assemble_cost_pred_csv(&items_dir, &results_dir, ctx.mode)),
    )?;
    assemble_cost_pred_csv(&items_dir, &results_dir, ctx.mode)?;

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
            let label = format!("cost analyzer {item_key}");
            let a_secs = ctx.derive(&mlir_path, &out_json, DerivationPath::Serial, &[], &label)?;

            let accesses = load_model(&out_json)?.total_access;

            // (b) cachegrind (1 point at 32 KiB)
            let cg_db = build_dir.join(format!("{kernel}-{n}.db"));
            let _ = fs::remove_file(&cg_db);
            let t0 = Instant::now();
            let mut cg_cmd = ctx.simulator(&mlir_path, SCALE_CACHE);
            cg_cmd
                .env("RAYON_NUM_THREADS", "1")
                .args(["--cache-sizes", &SCALE_CACHE.to_string(), "--no-cooldown", "-d"])
                .arg(&cg_db);
            ctx.run_checked(&mut cg_cmd, &format!("cost cachegrind {item_key}"))?;
            let cg_secs = t0.elapsed().as_secs_f64();

            // (c) trace generation + dinero (1 point at 32 KiB)
            let trace_exe = build_dir.join(format!("{kernel}-{n}-trace"));
            ctx.build_trace_program(&mlir_path, &trace_exe, &[])?;

            let t0 = Instant::now();
            let mut tr_cmd = Command::new(&trace_exe);
            let label = format!("cost trace {item_key}");
            ctx.record_command(&label, &format!("{} > /dev/null", command_line(&tr_cmd)));
            // The largest trace is about 34 GB, so it must not be collected in memory.
            let tr_out = ctx
                .cancel
                .run_discarding_stdout(&mut tr_cmd, &label)?;
            check_success(&tr_out, &trace_label(&trace_exe))?;
            let tr_secs = t0.elapsed().as_secs_f64();

            let (_, _, d4_secs) = ctx.run_dinero_pipe(
                &trace_exe,
                &dinero,
                SCALE_CACHE,
                (SCALE_CACHE / BLOCK_BYTES) as usize,
                None,
            )?;

            let item_csv = items_dir.join(format!("scale-{kernel}-{n}.csv"));
            atomic_write_string(
                &item_csv,
                &format!("{kernel},{n},{accesses},{a_secs:.3},{cg_secs:.3},{tr_secs:.3},{d4_secs:.3}\n"),
            )?;
            Ok(ItemOutput::ok(Some(item_csv)))
        },
        |_item| update_live(assemble_cost_scaling_csv(&items_dir, &results_dir, ctx.mode)),
    )?;
    assemble_cost_scaling_csv(&items_dir, &results_dir, ctx.mode)?;

    // Stage 3: symbolic gemm derivation
    let sym_dir = ctx.env.repo_root.join("analyzer/misc/polybench/symbolic");
    ctx.run_stage(
        &specs[2],
        1,
        |_item_key| {
            let bounds = read_symbolic_lowerbounds(&sym_dir.join("command.txt"), "gemm")?;
            let wall = ctx.derive(
                &sym_dir.join("sym_gemm.mlir"),
                &build_dir.join("sym_gemm.json"),
                DerivationPath::Serial,
                &bounds,
                "symbolic gemm derivation",
            )?;
            let sym_csv = results_dir.join("symbolic-time.csv");
            atomic_write_string(&sym_csv, &format!("kernel,symbolic_seconds\ngemm,{wall:.3}\n"))?;
            Ok(ItemOutput::ok(Some(sym_csv)))
        },
        |_item| {},
    )?;

    // Stage 4: symbolic derivation and instantiation of each PolyBench kernel on all threads
    let symbolic_spec = find_stage(specs, "symbolic_polybench")?;
    let assemble_symbolic = || {
        assemble_item_rows(
            &symbolic_spec.items,
            &items_dir,
            "symbolic",
            "kernel,derivation_seconds,instantiation_seconds,assoc_seconds",
            &results_dir.join("symbolic-polybench.csv"),
        )
    };
    ctx.run_stage(
        symbolic_spec,
        1,
        |kernel| {
            let bounds = read_symbolic_lowerbounds(&sym_dir.join("command.txt"), kernel)?;
            let model = build_dir.join(format!("symbolic-{kernel}.json"));
            let derivation = ctx.derive(
                &sym_dir.join(format!("sym_{kernel}.mlir")),
                &model,
                DerivationPath::Parallel,
                &bounds,
                &format!("symbolic derivation {kernel}"),
            )?;
            let symbols = symbol_bindings(&model, &bounds)?;
            let instantiate = |assoc: &str| {
                let mut cmd = Command::new(&mrc_bin);
                cmd.arg("-i")
                    .arg(&model)
                    .args(&symbols)
                    .args(["-c", "262144", "-b", &BLOCK_BYTES.to_string(), "-a", assoc]);
                ctx.run_symbolica(&mut cmd, &format!("mrc {kernel}, {assoc}-way"))
            };
            let (full, assoc) = (instantiate("1")?, instantiate("12")?);
            let item_csv = items_dir.join(format!("symbolic-{kernel}.csv"));
            atomic_write_string(
                &item_csv,
                &format!("{kernel},{derivation:.3},{full:.5},{assoc:.5}\n"),
            )?;
            Ok(ItemOutput::ok(Some(item_csv)))
        },
        |_item| update_live(assemble_symbolic()),
    )?;
    assemble_symbolic()?;

    // Stage 5: summarize & plot
    ctx.run_stage(
        find_stage(specs, SUMMARY_STAGE)?,
        1,
        |_item_key| {
            for (suite, kernel) in kernels_for(DatasetId::Cost, ctx.mode) {
                ctx.ensure_fa_prediction(&suite, &kernel)?;
            }
            let fa_timing = ctx.assemble_fa_timing()?;
            ctx.run_script(
                "cost/scripts/30-summarize.py",
                &ctx.work_dir.join("figures"),
                &[
                    ("COST_OUT", ctx.work_dir.as_os_str()),
                    ("FA_TIMING_CSV", fa_timing.as_os_str()),
                ],
            )?;
            ctx.sync_plots();
            Ok(ItemOutput::ok(Some(ctx.first_figure()?)))
        },
        |_item| {},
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

/// Lower bounds of the size parameters of `kernel`, from the list that the paper uses.
fn read_symbolic_lowerbounds(command_txt: &Path, kernel: &str) -> Result<Vec<u64>> {
    let text = fs::read_to_string(command_txt)
        .with_context(|| format!("failed to read {}", command_txt.display()))?;
    let line = text
        .lines()
        .find(|line| line.split_whitespace().next() == Some(kernel))
        .ok_or_else(|| anyhow!("{} has no entry for {kernel}", command_txt.display()))?;
    line.split_whitespace()
        .skip(1)
        .map(|v| v.parse().with_context(|| format!("invalid lower bound `{v}` for {kernel}")))
        .collect()
}

/// `--symbol` options that instantiate a symbolic model at its lower bounds. A zero bound is a
/// filter width, which must stay below the image size, and becomes 16. A parameter without a
/// bound becomes 256.
fn symbol_bindings(model: &Path, bounds: &[u64]) -> Result<Vec<String>> {
    let doc: Value = serde_json::from_str(&fs::read_to_string(model)?)?;
    let params = doc["symbolic"]["params"]
        .as_array()
        .ok_or_else(|| anyhow!("{} has no symbolic model", model.display()))?;
    Ok(params
        .iter()
        .filter_map(Value::as_str)
        .enumerate()
        .map(|(i, name)| {
            let value = match bounds.get(i) {
                Some(0) => 16,
                Some(&bound) => bound,
                None => 256,
            };
            format!("--symbol={name}={value}")
        })
        .collect())
}

/// Join the one-line files `<prefix>-<item>.csv` of the finished items.
fn assemble_item_rows(
    items: &[String],
    items_dir: &Path,
    prefix: &str,
    header: &str,
    dest: &Path,
) -> Result<()> {
    let parts = items.iter().map(|item| items_dir.join(format!("{prefix}-{item}.csv")));
    join_rows(dest, header, parts)
}

/// Mean time of one warm query of a loaded curve.
fn query_nanoseconds(model: &MrcModel, capacities: &[u64]) -> f64 {
    const ROUNDS: usize = 20_000;
    let evaluate = |rounds: usize| {
        for _ in 0..rounds {
            for &bytes in capacities {
                std::hint::black_box(model.ratio(std::hint::black_box(bytes), true));
            }
        }
    };
    evaluate(ROUNDS / 10);
    let start = Instant::now();
    evaluate(ROUNDS);
    start.elapsed().as_nanos() as f64 / (ROUNDS * capacities.len()) as f64
}

fn assemble_cost_pred_csv(items_dir: &Path, results_dir: &Path, mode: RunMode) -> Result<()> {
    let kernels: Vec<String> = kernels_for(DatasetId::Cost, mode)
        .into_iter()
        .map(|(suite, kernel)| format!("{suite}-{kernel}"))
        .collect();
    assemble_item_rows(
        &kernels,
        items_dir,
        "pred",
        "suite,kernel,turning_points,json_bytes,median_ms,min_ms,max_ms,repeats",
        &results_dir.join("prediction-time.csv"),
    )?;
    assemble_item_rows(
        &kernels,
        items_dir,
        "query",
        "suite,kernel,nanoseconds",
        &results_dir.join("query-latency.csv"),
    )
}

fn assemble_cost_scaling_csv(items_dir: &Path, results_dir: &Path, mode: RunMode) -> Result<()> {
    let sizes = |kernel: &'static str, sizes: &'static [usize]| {
        sizes.iter().map(move |n| format!("{kernel}-{n}"))
    };
    let items: Vec<String> = sizes("gemm", cost_gemm_sizes(mode))
        .chain(sizes("jacobi_2d", cost_jacobi_sizes(mode)))
        .collect();
    assemble_item_rows(
        &items,
        items_dir,
        "scale",
        "kernel,n,accesses,analyzer_seconds,cachegrind_seconds,trace_seconds,dinero_seconds",
        &results_dir.join("size-scaling.csv"),
    )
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
    let replay_bin = ctx.tool(&["psample-replay"], Some("psample-replay"));

    let raw_dir = ctx.work_dir.join("raw");
    let traces_dir = ctx.work_dir.join("traces");
    let output = |item: &str, kind: &str| -> Result<PathBuf> {
        let (kernel, threads) = parse_parallel_item(item)?;
        Ok(raw_dir.join(kernel).join(format!("{kernel}-T{threads}.{kind}.json")))
    };

    let usable_cpus = allowed_cpus()?.len();
    let (threads, skipped): (Vec<usize>, Vec<usize>) = parallel_threads_for(ctx.mode)
        .iter()
        .partition(|t| **t <= usable_cpus && ctx.cfg.parallel_hw_threads.contains(t));
    let runs = |item: &str| parse_parallel_item(item).is_ok_and(|(_, t)| threads.contains(&t));
    let list = |numbers: &[usize]| {
        numbers.iter().map(usize::to_string).collect::<Vec<_>>().join(",")
    };
    let skip_reason = format!(
        "Not run with these numbers of threads: {}. This process may use {usable_cpus} CPUs, and the settings select these numbers of threads: {}.",
        list(&skipped),
        list(&ctx.cfg.parallel_hw_threads)
    );
    if threads.is_empty() {
        ctx.log(LogLevel::Warn, &skip_reason);
        for spec in specs {
            ctx.skip_stage(spec, &skip_reason);
        }
        return Ok(format!("Parallel HW [{}] skipped", ctx.mode.as_str()));
    }

    // Stage 1: the predicted curve of each configuration
    let model = skip_items(ctx, find_stage(specs, "model")?, runs, &skip_reason);
    ctx.run_stage(
        &model,
        stage_workers(ctx.dataset, &model.id, ctx.cfg),
        |item_key| {
            let (kernel, threads) = parse_parallel_item(item_key)?;
            let mlir = parallel_kernel_mlir_path(&ctx.env.repo_root, kernel)
                .ok_or_else(|| anyhow!("unknown parallel-hw kernel `{kernel}`"))?;
            let out = output(item_key, "model")?;
            let tmp = out.with_extension("json.tmp");
            fs::create_dir_all(raw_dir.join(kernel))?;

            let mut cmd = Command::new(&analyzer);
            // The same derivation path as `DerivationPath::Serial`.
            cmd.env("ANALYZER_SERIAL_RELATION", "1")
                .arg("--input")
                .arg(&mlir)
                .args(["--json", "-o"])
                .arg(&tmp)
                .args([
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
            ctx.run_symbolica(&mut cmd, &format!("analyzer {item_key}"))?;
            check_curve(&tmp)?;
            fs::rename(&tmp, &out)?;
            Ok(ItemOutput::ok(Some(out)))
        },
        |_item| {},
    )?;

    // Stage 2: the exact curve of each configuration, one at a time. Another program next to the
    // capture would change the order of the accesses, and the traces of one configuration can
    // take 16 GiB.
    let measure = skip_items(ctx, find_stage(specs, "measure")?, runs, &skip_reason);
    ctx.run_stage(
        &measure,
        1,
        |item_key| {
            let (kernel, threads) = parse_parallel_item(item_key)?;
            let mlir = parallel_kernel_mlir_path(&ctx.env.repo_root, kernel)
                .ok_or_else(|| anyhow!("unknown parallel-hw kernel `{kernel}`"))?;
            let out = output(item_key, "hw")?;
            let tmp = out.with_extension("json.tmp");
            let dir = traces_dir.join(kernel);
            fs::create_dir_all(raw_dir.join(kernel))?;
            fs::create_dir_all(&dir)?;

            let name = format!("{kernel}-T{threads}");
            let prefix = dir.join(&name);
            let exe = dir.join(format!("{name}.exe"));
            let mut emit = ctx.simulator(&mlir, MAX_CACHE_BYTES);
            emit.args(["--threads", &threads.to_string(), "--chunk", "0"]);
            ctx.compile_program(emit, "--emit-parallel-trace-program", &exe)?;

            let traces = TraceFiles { dir: &dir, name: &name, keep: ctx.cfg.keep_large_traces };
            traces.delete();
            let Placement { cpus, equal_speed } = place_threads(threads)?;
            if !equal_speed {
                ctx.log(
                    LogLevel::Warn,
                    format!(
                        "This computer has too few cores of the same speed for {item_key}. The prediction assumes that all threads progress at the same speed, so its error can be too large."
                    ),
                );
            }
            let mut capture = Command::new("taskset");
            capture.args(["-c", &list(&cpus)]).arg(&exe).arg(&prefix);
            ctx.run_checked(&mut capture, &format!("capture hardware trace {item_key}"))?;
            let meta = fs::read_to_string(dir.join(format!("{name}.meta")))?;
            let waited = capture_delay(&meta)?;
            if waited > MAX_CAPTURE_DELAY {
                ctx.log(
                    LogLevel::Warn,
                    format!(
                        "Another program delayed a thread of {item_key} for {:.0} % of the run. This changes the order of the accesses, and the error of the prediction can be too large. For better results, stop the other programs and run `autolala-ae run parallel-hw --mode {} --reset`.",
                        100.0 * waited,
                        ctx.mode.as_str()
                    ),
                );
            }

            let start = Instant::now();
            let mut replay = Command::new(&replay_bin);
            replay.arg("-i").arg(&mlir).arg("--trace").arg(&prefix).arg("-o").arg(&tmp);
            ctx.run_checked(&mut replay, &format!("psample-replay {item_key}"))?;
            let seconds = start.elapsed().as_secs_f64();
            check_curve(&tmp)?;

            let mut doc: serde_json::Map<String, Value> = serde_json::from_slice(&fs::read(&tmp)?)?;
            doc.insert("replay_wall_seconds".to_string(), seconds.into());
            doc.insert("trace_meta".to_string(), meta.into());
            doc.insert("cpus".to_string(), cpus.into());
            atomic_write_string(&out, &serde_json::to_string(&doc)?)?;
            fs::remove_file(&tmp)?;
            Ok(ItemOutput::ok(Some(out)))
        },
        |_item| {},
    )?;

    // Stage 3: tables and figures of the configurations above
    let table = ctx.work_dir.join("tables").join("by-kernel-threads.csv");
    let curves = ctx.work_dir.join("tables").join("curves.csv");
    if !table_covers(&table, &measure.items) || !curves.is_file() {
        ctx.checkpoints(|db| db.reset_stage(ctx.dataset, ctx.mode, SUMMARY_STAGE))?;
    }
    let kernels: Vec<&str> = parallel_kernels_for(ctx.mode).iter().map(|(k, _)| *k).collect();
    let (kernels, threads) = (kernels.join(","), list(&threads));
    let variables = [
        ("PARALLEL_HW_OUT", ctx.work_dir.as_os_str()),
        ("PARALLEL_HW_KERNELS", OsStr::new(&kernels)),
        ("PARALLEL_HW_THREADS", OsStr::new(&threads)),
    ];
    ctx.run_stage(
        find_stage(specs, SUMMARY_STAGE)?,
        1,
        |item_key| match item_key {
            "summarize" => {
                let tables = ctx.work_dir.join("tables");
                ctx.run_script("parallel-hw/scripts/40-summarize.py", &tables, &variables)?;
                Ok(ItemOutput::ok(Some(table.clone())))
            }
            "plot" => {
                let figures = ctx.work_dir.join("figures");
                ctx.run_script("parallel-hw/scripts/50-plot.py", &figures, &variables)?;
                ctx.sync_plots();
                Ok(ItemOutput::ok(Some(ctx.first_figure()?)))
            }
            other => bail!("unknown parallel-hw summarize_plot item `{other}`"),
        },
        |_item| {},
    )?;

    Ok(format!("Parallel HW [{}] completed", ctx.mode.as_str()))
}

/// Part of a capture that a thread may wait for its CPU. In quick runs on a busy machine, the error
/// stayed within 0.4 percentage points of the published one below this value and rarely above it.
const MAX_CAPTURE_DELAY: f64 = 0.1;

/// The longest time that a thread waited for its CPU, as a part of the capture.
fn capture_delay(meta: &str) -> Result<f64> {
    meta.lines()
        .find_map(|line| line.strip_prefix("waited "))
        .and_then(|value| value.parse().ok())
        .ok_or_else(|| anyhow!("the capture did not report the delay of its threads"))
}

/// Record the items that `runs` rejects as skipped and return the stage with the other items.
fn skip_items(
    ctx: &RunContext<'_>,
    spec: &StageSpec,
    runs: impl Fn(&str) -> bool,
    reason: &str,
) -> StageSpec {
    let (items, skipped) = spec.items.iter().cloned().partition(|item| runs(item));
    let with_items = |items: Vec<String>| StageSpec { items, ..spec.clone() };
    let skipped = with_items(skipped);
    if !skipped.items.is_empty() {
        ctx.skip_stage(&skipped, reason);
    }
    with_items(items)
}

/// The miss-ratio curve in an output of `analyzer` or `psample-replay`.
#[derive(Deserialize)]
struct CurveFile {
    #[serde(alias = "miss_ratio_curve", alias = "miss_ratio_curves")]
    curve: CurvePoints,
}

#[derive(Deserialize)]
struct CurvePoints {
    #[serde(alias = "turning_points", alias = "cache_sizes")]
    sizes: Vec<f64>,
    #[serde(alias = "miss_ratio", alias = "exact")]
    ratios: Vec<f64>,
}

fn check_curve(path: &Path) -> Result<()> {
    let bytes = fs::read(path).with_context(|| format!("cannot read {}", path.display()))?;
    let CurveFile { curve } = serde_json::from_slice(&bytes)
        .with_context(|| format!("{} is damaged", path.display()))?;
    if curve.sizes.is_empty() || curve.sizes.len() != curve.ratios.len() {
        bail!("{} has no miss-ratio curve", path.display());
    }
    Ok(())
}

/// Whether the rows of `table` (`kernel,threads,...`) are exactly the configurations `items`.
fn table_covers(table: &Path, items: &[String]) -> bool {
    let text = fs::read_to_string(table).unwrap_or_default();
    let rows: HashSet<String> = text
        .lines()
        .skip(1)
        .filter_map(|line| {
            let mut fields = line.split(',');
            Some(format!("{}@T{}", fields.next()?, fields.next()?))
        })
        .collect();
    rows.len() == items.len() && items.iter().all(|item| rows.contains(item))
}

/// The traces of one configuration: `<name>.<thread>` and `<name>.seq`. They are deleted when
/// the value goes out of scope, also after an error or a stop.
struct TraceFiles<'a> {
    dir: &'a Path,
    name: &'a str,
    keep: bool,
}

impl TraceFiles<'_> {
    fn delete(&self) {
        for entry in fs::read_dir(self.dir).into_iter().flatten().flatten() {
            let file = entry.file_name();
            let suffix = file
                .to_str()
                .and_then(|f| f.strip_prefix(self.name))
                .and_then(|f| f.strip_prefix('.'));
            if suffix.is_some_and(|s| s == "seq" || s.parse::<usize>().is_ok()) {
                let _ = fs::remove_file(entry.path());
            }
        }
    }
}

impl Drop for TraceFiles<'_> {
    fn drop(&mut self) {
        if !self.keep {
            self.delete();
        }
    }
}

// ============================================================================
// Dataset 5: Hardware PMU Counters (ARM Cortex-X925 / GB10)
// ============================================================================

/// `perf` on one Cortex-X925 core.
struct L1dCounters {
    perf: PathBuf,
    pmu: String,
    cpu: usize,
}

impl L1dCounters {
    /// The error says why this machine cannot measure.
    fn detect(ctx: &RunContext<'_>) -> Result<Self> {
        let pmu = match &ctx.env.pmu_device {
            Some(pmu) if ctx.env.has_cortex_x925_pmu => pmu.clone(),
            _ => bail!("this machine has no Cortex-X925"),
        };
        // A GB10 also has Cortex-A725 cores, which have a PMU of their own.
        let list = Path::new("/sys/bus/event_source/devices").join(&pmu).join("cpus");
        let cores = fs::read_to_string(&list)
            .with_context(|| format!("cannot read {}", list.display()))?;
        let allowed = allowed_cpus()?;
        let cpu = parse_cpu_list(&cores)
            .into_iter()
            .find(|cpu| allowed.contains(cpu))
            .ok_or_else(|| anyhow!("this process may not use a Cortex-X925 core"))?;
        let counters = Self { perf: ctx.tool(&["perf"], None), pmu, cpu };
        counters.count(ctx, Path::new("true"), "test of the L1D counters").map_err(|err| {
            match read_perf_event_paranoid() {
                Some(level @ 3..) => anyhow!(
                    "Linux does not permit this program to read the hardware counters, because kernel.perf_event_paranoid is {level}. To permit it until the next restart, run `sudo sysctl kernel.perf_event_paranoid=2`"
                ),
                _ => err.context("`perf` cannot read the L1D counters of the Cortex-X925"),
            }
        })?;
        Ok(counters)
    }

    /// L1D accesses and refills of `program` in user mode.
    fn count(&self, ctx: &RunContext<'_>, program: &Path, label: &str) -> Result<(u64, u64)> {
        // `taskset` starts `perf` and not the reverse, so that only `program` is counted.
        let mut cmd = Command::new("taskset");
        cmd.env("LC_ALL", "C")
            .args(["-c", &self.cpu.to_string()])
            .arg(&self.perf)
            .args(["stat", "-x,", "-e"])
            .arg(format!("{0}/l1d_cache/u,{0}/l1d_cache_refill/u", self.pmu))
            .arg("--")
            .arg(program);
        ctx.record_command(label, &command_line(&cmd));
        let out = ctx.cancel.run_output(&mut cmd, label)?;
        let stderr = String::from_utf8_lossy(&out.stderr);
        if !out.status.success() {
            bail!("{label} failed ({}): {}", out.status, useful_messages(&stderr));
        }
        parse_l1d_counters(&stderr)
    }
}

/// Read the output of `perf stat -x,`: `count,unit,event,running time,percentage counted,...`.
fn parse_l1d_counters(text: &str) -> Result<(u64, u64)> {
    let count = |event: &str| -> Result<u64> {
        let fields = text
            .lines()
            .map(|line| line.split(',').map(str::trim).collect::<Vec<_>>())
            .find(|fields| fields.get(2).is_some_and(|name| name.ends_with(&format!("/{event}/u"))))
            .ok_or_else(|| anyhow!("no value for {event}: {}", useful_messages(text)))?;
        let value: u64 = fields[0]
            .parse()
            .map_err(|_| anyhow!("{event} was not counted: {}", fields[0]))?;
        // `perf` extrapolates the count when it shares the counter with another program.
        let counted: f64 = fields.get(4).and_then(|p| p.parse().ok()).unwrap_or(0.0);
        if value == 0 || counted < 100.0 {
            bail!("{event} is not reliable: count {value}, counted for {counted} % of the time");
        }
        Ok(value)
    };
    Ok((count("l1d_cache")?, count("l1d_cache_refill")?))
}

/// Runs of each kernel. The comparison uses the median.
const COUNTER_RUNS: usize = 3;

/// One line of a counter file.
#[derive(Deserialize)]
struct CounterRun {
    suite: String,
    kernel: String,
    l1d_cache: f64,
    l1d_cache_refill: f64,
}

/// Median accesses and refills of a kernel.
fn median_counters(runs: &[CounterRun], suite: &str, kernel: &str) -> Option<(f64, f64)> {
    let median = |value: fn(&CounterRun) -> f64| {
        let mut values: Vec<f64> = runs
            .iter()
            .filter(|r| r.suite == suite && r.kernel == kernel)
            .map(value)
            .collect();
        values.sort_by(f64::total_cmp);
        values.get(values.len() / 2).copied()
    };
    Some((median(|r| r.l1d_cache)?, median(|r| r.l1d_cache_refill)?))
}

/// The authors' measurements on an NVIDIA GB10.
fn author_counters(repo_root: &Path) -> Result<Vec<CounterRun>> {
    let path = repo_root.join("new-data/hwcounters/results/gb10.csv");
    let runs = if path.is_file() {
        let text = fs::read_to_string(&path)?;
        parse_rows(&text).with_context(|| format!("cannot read {}", path.display()))?
    } else {
        parse_rows(GB10_COUNTERS_CSV)?
    };
    Ok(runs)
}

/// Miss ratios of a 64 KiB, 4-way cache, the L1D of the Cortex-X925.
#[derive(Serialize, Deserialize)]
struct L1dRatios {
    modulo4_sim: f64,
    hashed4_sim: f64,
    pred_4way: f64,
    pred_fa: f64,
}

fn run_hw_counters(ctx: &RunContext<'_>, specs: &[StageSpec]) -> Result<String> {
    let results_dir = ctx.work_dir.join("results");
    let sim_dir = ctx.work_dir.join("sim64k");
    fs::create_dir_all(&results_dir)?;
    fs::create_dir_all(&sim_dir)?;

    let counters = L1dCounters::detect(ctx);
    let measured = match &counters {
        Ok(counters) => measure_l1d_counters(ctx, specs, counters, &results_dir)?,
        Err(_) if ctx.is_canceled() => return Err(CanceledError("hwcounters".to_string()).into()),
        Err(err) => {
            let cause = format!("{err:#}");
            let reason = format!(
                "Not measured: {}. The hardware counters in the figure are the authors' measurements on an NVIDIA GB10. This machine computes the simulations and the predictions.",
                cause.trim_end_matches('.')
            );
            ctx.log(LogLevel::Warn, &reason);
            for stage in ["emit", "measure_pmu"] {
                ctx.skip_stage(find_stage(specs, stage)?, &reason);
            }
            Vec::new()
        }
    };

    // Stage 3: simulations and predictions with the geometry of the hardware
    let simulate = find_stage(specs, "simulate")?;
    let ratios_path = |item: &str| sim_dir.join(format!("{}.json", item.replace('/', "-")));
    ctx.run_stage(
        simulate,
        stage_workers(ctx.dataset, &simulate.id, ctx.cfg),
        |item_key| {
            let (suite, kernel) = split_suite_kernel(item_key)?;
            let ratios = l1d_ratios(ctx, &sim_dir, suite, kernel)?;
            let out = ratios_path(item_key);
            atomic_write_string(&out, &serde_json::to_string(&ratios)?)?;
            Ok(ItemOutput::ok(Some(out)))
        },
        |_item| {},
    )?;

    // Stage 4: table and figure
    let authors = author_counters(&ctx.env.repo_root)?;
    let mut table = String::from(
        "suite,kernel,hw_accesses,hw_refills,hw_refill_ratio,author_hw_refills,author_hw_refill_ratio,modulo4_sim,hashed4_sim,pred_4way,pred_fa,hw_source\n",
    );
    for item in &simulate.items {
        let (suite, kernel) = split_suite_kernel(item)?;
        let sim: L1dRatios = serde_json::from_slice(&fs::read(ratios_path(item))?)?;
        // Values that this machine did not measure stay empty.
        let (here, source) = match median_counters(&measured, suite, kernel) {
            Some((a, r)) => (format!("{a:.0},{r:.0},{:.6}", r / a), "measured"),
            None => (",,".to_string(), "authors"),
        };
        let author = median_counters(&authors, suite, kernel)
            .map_or_else(|| ",".to_string(), |(a, r)| format!("{r:.0},{:.6}", r / a));
        table.push_str(&format!(
            "{suite},{kernel},{here},{author},{:.6},{:.6},{:.6},{:.6},{source}\n",
            sim.modulo4_sim, sim.hashed4_sim, sim.pred_4way, sim.pred_fa
        ));
    }
    let comparison = results_dir.join("comparison.csv");
    if fs::read_to_string(&comparison).ok().as_deref() != Some(table.as_str()) {
        ctx.checkpoints(|db| db.reset_stage(ctx.dataset, ctx.mode, SUMMARY_STAGE))?;
    }
    ctx.run_stage(
        find_stage(specs, SUMMARY_STAGE)?,
        1,
        |item_key| match item_key {
            "summarize" => {
                atomic_write_string(&comparison, &table)?;
                Ok(ItemOutput::ok(Some(comparison.clone())))
            }
            "plot" => {
                let figures = ctx.work_dir.join("figures");
                let variables = [("HW_OUT", ctx.work_dir.as_os_str())];
                ctx.run_script("hwcounters/scripts/40-plot.py", &figures, &variables)?;
                ctx.sync_plots();
                Ok(ItemOutput::ok(Some(ctx.first_figure()?)))
            }
            other => bail!("unknown hwcounters summarize_plot item `{other}`"),
        },
        |_item| {},
    )?;

    Ok(format!(
        "HW Counters [{}] completed (hardware counters: {})",
        ctx.mode.as_str(),
        if counters.is_ok() { "measured on this machine" } else { "measured by the authors" }
    ))
}

/// Compile the kernels for the Cortex-X925 and count their L1D accesses and refills.
fn measure_l1d_counters(
    ctx: &RunContext<'_>,
    specs: &[StageSpec],
    counters: &L1dCounters,
    results_dir: &Path,
) -> Result<Vec<CounterRun>> {
    let clang = ctx.tool(&["clang++"], None);
    let programs_dir = ctx.work_dir.join("programs");
    let build_dir = ctx.work_dir.join("build");
    let items_dir = results_dir.join("measured");
    for dir in [&programs_dir, &build_dir, &items_dir] {
        fs::create_dir_all(dir)?;
    }

    // Stage 1: the C++ programs that the simulations run
    ctx.run_stage(
        find_stage(specs, "emit")?,
        ctx.cfg.sim_jobs.max(1),
        |item_key| {
            let (suite, kernel) = split_suite_kernel(item_key)?;
            let input = kernel_mlir_path(&ctx.env.repo_root, suite, kernel);
            let out_cxx = programs_dir.join(format!("{suite}-{kernel}.cxx"));
            let tmp_db = build_dir.join(format!("emit-{suite}-{kernel}.db"));
            let _ = fs::remove_file(&tmp_db);

            let mut cmd = ctx.simulator(&input, 128);
            cmd.args(["--cache-sizes", "128", "--no-cooldown", "-d"])
                .arg(&tmp_db)
                .arg("--dump-program")
                .arg(&out_cxx);
            ctx.run_checked(&mut cmd, &format!("hwcounters emit {item_key}"))?;
            let _ = fs::remove_file(&tmp_db);
            Ok(ItemOutput::ok(Some(out_cxx)))
        },
        |_item| {},
    )?;

    // Stage 2: three runs of each program, one program at a time
    let measure = find_stage(specs, "measure_pmu")?;
    let rows_path = |item: &str| items_dir.join(format!("{}.csv", item.replace('/', "-")));
    ctx.run_stage(
        measure,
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

            let mut rows = String::from("suite,kernel,run,l1d_cache,l1d_cache_refill,seconds\n");
            for run in 1..=COUNTER_RUNS {
                let start = Instant::now();
                let (accesses, refills) =
                    counters.count(ctx, &exe, &format!("perf stat {item_key}"))?;
                let seconds = start.elapsed().as_secs_f64();
                rows.push_str(&format!("{suite},{kernel},{run},{accesses},{refills},{seconds:.2}\n"));
            }
            let out = rows_path(item_key);
            atomic_write_string(&out, &rows)?;
            Ok(ItemOutput::ok(Some(out)))
        },
        |_item| {},
    )?;

    let mut runs: Vec<CounterRun> = Vec::new();
    for item in &measure.items {
        runs.extend(parse_rows::<CounterRun>(&fs::read_to_string(rows_path(item))?)?);
    }
    Ok(runs)
}

/// Simulate and predict the L1D miss ratios of a kernel.
fn l1d_ratios(
    ctx: &RunContext<'_>,
    scratch: &Path,
    suite: &str,
    kernel: &str,
) -> Result<L1dRatios> {
    const HW_ASSOC: usize = 4;
    const HW_SETS: usize = 256;
    const HW_CAP_BYTES: u64 = (HW_ASSOC * HW_SETS) as u64 * BLOCK_BYTES;

    let simulate = |hashed: bool| -> Result<f64> {
        let tag = if hashed { "hashed" } else { "modulo" };
        let db_path = scratch.join(format!("{suite}-{kernel}-{tag}.db"));
        let _ = fs::remove_file(&db_path);
        let input = kernel_mlir_path(&ctx.env.repo_root, suite, kernel);
        let mut cmd = ctx.simulator(&input, HW_CAP_BYTES);
        cmd.args(["--cache-sizes", &HW_CAP_BYTES.to_string()])
            .args(["-A", &HW_ASSOC.to_string(), "--no-cooldown", "-d"])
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

    let fa_path = ctx.ensure_fa_prediction(suite, kernel)?;
    let model = MrcModel::load(&fa_path)
        .with_context(|| format!("failed to load FA model {}", fa_path.display()))?;
    Ok(L1dRatios {
        modulo4_sim: simulate(false)?,
        hashed4_sim: simulate(true)?,
        pred_4way: model.assoc_ratio(HW_ASSOC, HW_SETS, true),
        pred_fa: model.ratio(HW_CAP_BYTES, true),
    })
}

/// Build an up-to-date `DatasetOverview` by combining stage specs, SQLite checkpoint records,
/// and plot artifacts.
pub fn build_overview(
    dataset: DatasetId,
    mode: RunMode,
    env: &EnvInfo,
    db: &StateDb,
) -> Result<crate::types::DatasetOverview> {
    let specs = stages_for(dataset, mode);
    let stages = build_initial_stage_progress(dataset, mode, &specs, db);

    let plots = crate::datasets::catalog::default_plots_for(dataset, mode, env);

    Ok(crate::types::DatasetOverview {
        dataset,
        mode,
        stages,
        plots,
    })
}

fn normalize_program_name(program: &str) -> &str {
    let no_ext = program.strip_suffix(".mlir").unwrap_or(program);
    no_ext.strip_prefix("const_").unwrap_or(no_ext)
}

#[cfg(test)]
mod tests {
    use chrono::Utc;

    use super::*;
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
    fn a_recorded_command_runs_again_and_has_no_license_key() {
        let mut cmd = Command::new("tool");
        cmd.env("D4_NUMSETS", "8").env(license::KEY_VARIABLE, "secret").args(["-o", "it's a file"]);
        assert_eq!(command_line(&cmd), r"D4_NUMSETS=8 tool -o 'it'\''s a file'");
    }

    #[test]
    fn traces_of_one_configuration_are_deleted() {
        let dir = TempDir::new().unwrap();
        let traces = ["gesummv-T2.0", "gesummv-T2.1", "gesummv-T2.seq"];
        let others = ["gesummv-T2.meta", "gesummv-T2.cxx", "gesummv-T4.0", "gesummv-T4.seq"];
        for file in traces.iter().chain(&others) {
            fs::write(dir.path().join(file), "x").unwrap();
        }
        drop(TraceFiles { dir: dir.path(), name: "gesummv-T2", keep: true });
        assert!(traces.iter().all(|f| dir.path().join(f).exists()));
        drop(TraceFiles { dir: dir.path(), name: "gesummv-T2", keep: false });
        assert!(!traces.iter().any(|f| dir.path().join(f).exists()));
        assert!(others.iter().all(|f| dir.path().join(f).exists()));
    }

    #[test]
    fn a_curve_file_must_have_a_curve() {
        let dir = TempDir::new().unwrap();
        let file = dir.path().join("curve.json");
        let accepts = |text: &str| {
            fs::write(&file, text).unwrap();
            check_curve(&file).is_ok()
        };
        let measured = r#"{"miss_ratio_curves":{"cache_sizes":[0,1],"exact":[1,0.5]},"x":0}"#;
        assert!(accepts(measured));
        assert!(accepts(r#"{"miss_ratio_curve":{"turning_points":[0],"miss_ratio":[1]}}"#));
        assert!(!accepts(&measured[..measured.len() - 8]));
        assert!(!accepts(r#"{"miss_ratio_curves":{"cache_sizes":[],"exact":[]}}"#));
        assert!(!accepts(r#"{"miss_ratio_curves":{"cache_sizes":[0,1],"exact":null}}"#));
    }

    #[test]
    fn unreliable_hardware_counters_are_rejected() {
        let output = |accesses: &str, share: &str| {
            format!(
                "{accesses},,armv8_pmuv3_1/l1d_cache/u,2001,100.00,,\n70,,armv8_pmuv3_1/l1d_cache_refill/u,2001,{share},,\n"
            )
        };
        assert_eq!(parse_l1d_counters(&output("9000", "100.00")).unwrap(), (9000, 70));
        assert!(parse_l1d_counters(&output("9000", "4.00")).is_err());
        assert!(parse_l1d_counters(&output("0", "100.00")).is_err());
        assert!(parse_l1d_counters(&output("<not counted>", "100.00")).is_err());
        assert!(parse_l1d_counters("perf: command not found").is_err());
    }

    #[test]
    fn build_overview_aggregates_checkpoints() {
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
                }
            }
        }
    }

    #[test]
    fn reset_deletes_only_the_selected_dataset() -> Result<()> {
        let dir = TempDir::new()?;
        let env = test_env(dir.path().to_path_buf());
        let db = StateDb::open(&env.work_dir.join("state.db"))?;
        let table = |mode, dataset| dataset_work_dir(&env, mode, dataset).join("tables/t.csv");
        let kept = [
            table(RunMode::Full, DatasetId::Cost),
            table(RunMode::Quick, DatasetId::FaAccuracy),
        ];
        let deleted = table(RunMode::Quick, DatasetId::Cost);
        for path in kept.iter().chain([&deleted]) {
            fs::create_dir_all(path.parent().expect("a directory"))?;
            fs::write(path, "x")?;
        }
        reset_dataset(&env, &db, DatasetId::Cost, RunMode::Quick)?;
        assert!(!dataset_work_dir(&env, RunMode::Quick, DatasetId::Cost).exists());
        assert!(kept.iter().all(|path| path.exists()));
        Ok(())
    }
}
