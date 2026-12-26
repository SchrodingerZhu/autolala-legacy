use std::collections::HashMap;
use std::path::Path;
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use indicatif::{MultiProgress, ProgressBar, ProgressStyle};

use crate::cancel::CancelHandle;
use crate::datasets;
use crate::db::StateDb;
use crate::demo;
use crate::env;
use crate::graphics::GraphicsEngine;
use crate::types::{
    DatasetId, EnvInfo, GraphicsMode, LogLevel, MetricComparison, MetricVerdict, ParallelConfig,
    RunMode, StageStatus, WorkerEvent,
};

/// Interactive Artifact Evaluation wizard, checkpointed pipeline runner,
/// and symbolic derivation demo for AutoLALA (ASPLOS '27).
#[derive(Debug, Parser)]
#[command(
    name = "autolala-ae",
    version,
    about = "AutoLALA ASPLOS '27 Artifact Evaluation Wizard & CLI",
    long_about = "Interactive Ratatui TUI wizard and scriptable CLI for reproducing all 6 plotted ASPLOS '27 AutoLALA datasets, comparing metrics against paper references, inspecting figures in-terminal, and walking through symbolic cache derivations."
)]
pub struct Cli {
    /// Override the AutoLALA repository root directory.
    #[arg(long, global = true, value_name = "PATH")]
    pub repo_root: Option<PathBuf>,

    /// Override the AE wizard working/state directory (SQLite checkpoints, logs, outputs).
    #[arg(long, global = true, value_name = "PATH")]
    pub work_dir: Option<PathBuf>,

    /// Execution mode preset: quick (Kick-the-Tires) or full (complete paper dataset).
    #[arg(long, global = true, value_name = "quick|full")]
    pub mode: Option<RunMode>,

    /// Override parallel simulator/worker job count (Cachegrind / Dinero IV / traces).
    #[arg(long, global = true, value_name = "N")]
    pub jobs: Option<usize>,

    /// Override parallel AutoLALA symbolic analyzer job count.
    #[arg(long, global = true, value_name = "N")]
    pub analyzer_jobs: Option<usize>,

    /// Terminal graphics backend for in-terminal plot viewing.
    #[arg(
        long,
        global = true,
        value_name = "auto|kitty|sixel|iterm2|halfblocks|braille|ascii",
        default_value = "auto"
    )]
    pub graphics: GraphicsMode,

    /// Shortcut for `--graphics ascii` (pure ASCII mode for minimal terminals).
    #[arg(long, global = true, default_value_t = false)]
    pub ascii: bool,

    /// Subcommand to execute (defaults to interactive `tui` when omitted).
    #[command(subcommand)]
    pub command: Option<Command>,
}

#[derive(Debug, Subcommand)]
pub enum Command {
    /// Launch the interactive Ratatui artifact evaluation wizard (default).
    Tui,

    /// Run (or resume) a reproducible dataset pipeline with live progress and partial metrics.
    Run {
        /// Dataset to run (fa-accuracy, associativity, cost, parallel-hw, hwcounters).
        dataset: DatasetId,

        /// Clear existing SQLite checkpoints for this dataset & mode before running.
        #[arg(long, default_value_t = false)]
        reset: bool,
    },

    /// Print SQLite checkpoint status and progress across all 5 datasets.
    Status,

    /// Print detected hardware, software toolchain, terminfo, and default parallelism settings.
    Env,

    /// Print metric comparison table (Reproduced vs. Paper Reference + verdicts + explanations).
    Compare {
        /// Dataset to compare (fa-accuracy, associativity, cost, parallel-hw, hwcounters).
        dataset: DatasetId,
    },

    /// Run and print the step-by-step symbolic cache derivation walkthrough on a kernel.
    Demo {
        /// Kernel id or path (default: vector_outer_product).
        #[arg(default_value = "vector_outer_product")]
        kernel: String,

        /// Disable `--infinite-repeat` (single-run cold-start mode instead of steady-state).
        #[arg(long, default_value_t = false)]
        no_infinite_repeat: bool,

        /// Target cache set-associativity (e.g., 1 for FA, 4, 8, 12, 16).
        #[arg(long, default_value_t = 1)]
        assoc: usize,

        /// Cache line block size in array elements (default: 8 elements = 64 B for f64).
        #[arg(long, default_value_t = 8)]
        block_size: usize,
    },

    /// Clear SQLite checkpoints for the active run mode (`all` or a specific dataset id).
    Reset {
        /// Target dataset id or `all`.
        #[arg(default_value = "all")]
        target: String,
    },

    /// Request or apply an optional Symbolica license key via the Rust Symbolica API.
    License {
        /// Request a free non-commercial hobbyist license key via Symbolica's API.
        #[arg(long, default_value_t = false)]
        request_hobbyist: bool,

        /// Request a free 30-day trial license key via Symbolica's API.
        #[arg(long, default_value_t = false)]
        request_trial: bool,

        /// Resend an existing license key to your registered email via Symbolica's API.
        #[arg(long, default_value_t = false)]
        resend: bool,

        /// Full name (used with `--request-hobbyist` or `--request-trial`).
        #[arg(long, value_name = "NAME")]
        name: Option<String>,

        /// Email address (used with `--request-hobbyist`, `--request-trial`, or `--resend`).
        #[arg(long, value_name = "EMAIL")]
        email: Option<String>,

        /// Organization or university (used with `--request-trial`).
        #[arg(long, value_name = "ORG")]
        company: Option<String>,

        /// Store an existing Symbolica license key in local SQLite settings.
        #[arg(long, value_name = "KEY")]
        set: Option<String>,

        /// Remove a stored Symbolica license key and restore analyzer_jobs=1.
        #[arg(long, default_value_t = false)]
        clear: bool,
    },
}

impl Cli {
    pub fn effective_graphics_mode(&self) -> GraphicsMode {
        if self.ascii {
            GraphicsMode::Ascii
        } else {
            self.graphics
        }
    }

    pub fn is_tui(&self) -> bool {
        matches!(self.command, None | Some(Command::Tui))
    }
}

/// Format a duration in seconds into a compact human-readable string.
pub fn format_duration(secs: f64) -> String {
    if !secs.is_finite() || secs < 0.0 {
        return "--".to_string();
    }
    if secs < 60.0 {
        format!("{secs:.1}s")
    } else if secs < 3600.0 {
        let total = secs.round() as u64;
        format!("{}m {:02}s", total / 60, total % 60)
    } else {
        let total = secs.round() as u64;
        format!("{}h {:02}m", total / 3600, (total % 3600) / 60)
    }
}

/// Format an optional metric numeric value alongside its unit.
pub fn format_metric_value(val: Option<f64>, unit: &str, ascii: bool) -> String {
    let Some(v) = val else {
        return if ascii { "--" } else { "—" }.to_string();
    };
    if !v.is_finite() {
        return "n/a".to_string();
    }
    let num = if unit == "%" {
        format!("{v:.2}")
    } else if v.abs() >= 1000.0 {
        format!("{v:.1}")
    } else if v.abs() < 0.01 && v != 0.0 {
        format!("{v:.4}")
    } else if (v - v.round()).abs() < 1e-6 && v.abs() < 1e6 {
        format!("{v:.0}")
    } else {
        format!("{v:.3}")
    };
    match unit {
        "" => num,
        "%" | "x" | "×" => format!("{num}{unit}"),
        _ => format!("{num} {unit}"),
    }
}

/// Format an optional signed delta alongside its unit.
pub fn format_delta(delta: Option<f64>, unit: &str, ascii: bool) -> String {
    let Some(d) = delta else {
        return if ascii { "--" } else { "—" }.to_string();
    };
    if !d.is_finite() {
        return "n/a".to_string();
    }
    let sign = if d > 0.0 { "+" } else { "" };
    let formatted = format_metric_value(Some(d), unit, ascii);
    format!("{sign}{formatted}")
}

/// Print SQLite checkpoint status & progress across all 5 datasets.
pub fn run_status(env_info: &EnvInfo, cfg: &ParallelConfig, db: &StateDb, ascii: bool) -> Result<()> {
    println!(
        "AutoLALA ASPLOS '27 AE Status  [mode: {} | sim_jobs={} | analyzer_jobs={}]",
        cfg.run_mode.label(),
        cfg.sim_jobs,
        cfg.analyzer_jobs
    );
    println!("Repo root : {}", env_info.repo_root.display());
    println!("Work dir  : {}", env_info.work_dir.display());
    println!();

    let sep = if ascii {
        "----------------------------------------------------------------------------------------"
    } else {
        "────────────────────────────────────────────────────────────────────────────────────────"
    };
    println!(
        "{:<15} {:<30} {:<14} {:<10} {:<12} Est. Duration",
        "Dataset", "Title", "Progress", "Items", "Status"
    );
    println!("{sep}");

    for dataset in DatasetId::ALL {
        let overview = datasets::build_overview(dataset, cfg.run_mode, env_info, db)
            .with_context(|| format!("failed to build overview for {}", dataset.as_str()))?;
        let ratio = overview.overall_ratio();
        let pct = (ratio * 100.0).round() as u32;
        let bar = render_cli_bar(ratio, 8, ascii);
        let completed = overview.completed_items();
        let total = overview.total_items();

        let status = summarize_dataset_status(&overview.stages);
        println!(
            "{:<15} {:<30} {} {:>3}% {:>4}/{:<5} {:<12} {}",
            dataset.as_str(),
            truncate_str(dataset.display_name(), 29),
            bar,
            pct,
            completed,
            total,
            status,
            dataset.estimated_duration_hint(cfg.run_mode)
        );
    }

    println!("{sep}");
    println!("Tip: Run `autolala-ae run <dataset>` to execute/resume, or `autolala-ae` for the interactive wizard.");
    Ok(())
}

/// Print detected hardware, software toolchain, terminfo/graphics capabilities, and parallelism config.
pub fn run_env(env_info: &EnvInfo, cfg: &ParallelConfig, graphics_mode: GraphicsMode) -> Result<()> {
    let report = env::format_env_report(env_info, cfg);
    print!("{report}");
    if !report.ends_with('\n') {
        println!();
    }

    let gfx = GraphicsEngine::detect(graphics_mode, false);
    let caps = gfx.capabilities();
    println!();
    println!("Terminal & Graphics Capabilities:");
    println!("  TERM           : {}", caps.term);
    if let Some(ti) = &caps.terminfo_name {
        println!("  Terminfo entry : {ti}");
    }
    println!(
        "  Colors / UTF-8 : {} colors (truecolor: {}), unicode: {}",
        caps.max_colors, caps.truecolor, caps.supports_unicode
    );
    println!(
        "  Graphics mode  : active={} (detected={}, requested={})",
        caps.active_mode, caps.detected_mode, graphics_mode
    );
    println!("  Cell font size : {}x{} px", caps.font_size.0, caps.font_size.1);
    if !caps.notes.is_empty() {
        println!("  Notes          : {}", caps.notes);
    }
    Ok(())
}

/// Print metric comparison table (Reproduced vs. Paper Reference) and plain-English explanations.
pub fn run_compare(
    dataset: DatasetId,
    env_info: &EnvInfo,
    cfg: &ParallelConfig,
    db: &StateDb,
    ascii: bool,
) -> Result<()> {
    let mut metrics = db.load_metrics(dataset, cfg.run_mode).unwrap_or_default();
    if metrics.is_empty()
        && let Ok((computed, _)) = datasets::compute_metrics(dataset, cfg.run_mode, env_info, false)
        && !computed.is_empty()
    {
        metrics = computed;
    }
    if metrics.is_empty() {
        metrics = datasets::load_reference_metrics(dataset, env_info);
        println!(
            "Note: No reproduced metrics stored yet for `{}` ({}). Showing paper reference targets:",
            dataset.as_str(),
            cfg.run_mode
        );
        println!();
    }

    println!(
        "=== {} ({}) — Metric Comparison ===",
        dataset.display_name(),
        cfg.run_mode.label()
    );
    print_metrics_table(&metrics, ascii);
    Ok(())
}

/// Run and print the step-by-step symbolic cache derivation walkthrough.
pub fn run_demo(
    env_info: &EnvInfo,
    kernel: &str,
    no_infinite_repeat: bool,
    assoc: usize,
    block_size: usize,
) -> Result<()> {
    let infinite_repeat = !no_infinite_repeat;
    println!(
        "Running symbolic derivation walkthrough: kernel=`{kernel}` infinite_repeat={infinite_repeat} assoc={assoc}-way block_size={block_size}..."
    );
    let walkthrough =
        demo::run_derivation_demo(env_info, kernel, infinite_repeat, assoc, block_size)
            .with_context(|| format!("derivation demo failed for kernel `{kernel}`"))?;
    let formatted = demo::format_walkthrough_text(&walkthrough);
    print!("{formatted}");
    if !formatted.ends_with('\n') {
        println!();
    }
    Ok(())
}

/// Clear SQLite checkpoints for `all` or a single dataset in the active run mode.
pub fn run_reset(target: &str, cfg: &ParallelConfig, db: &StateDb) -> Result<()> {
    let trimmed = target.trim();
    if trimmed.eq_ignore_ascii_case("all") {
        for dataset in DatasetId::ALL {
            let _ = db
                .reset_dataset(dataset, cfg.run_mode)
                .with_context(|| format!("failed to reset checkpoints for {}", dataset.as_str()))?;
        }
        println!(
            "Cleared checkpoints for ALL 5 datasets in `{}` mode.",
            cfg.run_mode
        );
    } else {
        let dataset = DatasetId::from_str(trimmed).map_err(|e| anyhow::anyhow!(e))?;
        let _ = db
            .reset_dataset(dataset, cfg.run_mode)
            .with_context(|| format!("failed to reset checkpoints for {}", dataset.as_str()))?;
        println!(
            "Cleared checkpoints for `{}` in `{}` mode.",
            dataset.as_str(),
            cfg.run_mode
        );
    }
    Ok(())
}

/// Execute a dataset pipeline non-interactively with indicatif live progress bars,
/// live partial metric summaries, and a final metric comparison table.
pub fn run_dataset_cli(
    dataset: DatasetId,
    reset: bool,
    env_info: &EnvInfo,
    cfg: &ParallelConfig,
    db_path: &Path,
    db: &StateDb,
    ascii: bool,
) -> Result<()> {
    if reset {
        let _ = db
            .reset_dataset(dataset, cfg.run_mode)
            .with_context(|| format!("failed to reset checkpoints for {}", dataset.as_str()))?;
        println!(
            "Reset existing SQLite checkpoints for `{}` ({}).",
            dataset.as_str(),
            cfg.run_mode
        );
    }

    println!(
        "Running {} [{}] (sim_jobs={}, analyzer_jobs={}, rayon_threads={})",
        dataset.display_name(),
        cfg.run_mode.label(),
        cfg.sim_jobs,
        cfg.analyzer_jobs,
        cfg.rayon_threads
    );
    println!("Estimated duration: {}", dataset.estimated_duration_hint(cfg.run_mode));

    let (tx, rx) = mpsc::channel::<WorkerEvent>();
    let cancel = CancelHandle::new();
    let cancel_worker = cancel.clone();
    let env_clone = env_info.clone();
    let cfg_clone = cfg.clone();
    let db_path_clone = db_path.to_path_buf();

    let worker = thread::spawn(move || {
        datasets::run_dataset(dataset, &env_clone, &cfg_clone, &db_path_clone, tx, cancel_worker)
    });

    let multi = MultiProgress::new();
    let bar_chars = if ascii { "#>-" } else { "█▓░" };
    let tick_chars = if ascii { "|/-\\" } else { "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏" };

    let overall_style = ProgressStyle::with_template(
        "{spinner:.cyan} [{elapsed_precise}] {prefix:.bold} [{bar:30.cyan/blue}] {pos}/{len} ({percent}%) {msg}",
    )
    .unwrap_or_else(|_| ProgressStyle::default_bar())
    .progress_chars(bar_chars)
    .tick_chars(tick_chars);

    let stage_style = ProgressStyle::with_template(
        "  {spinner:.green} {prefix:<24.bold} [{bar:24.green/dark_gray}] {pos:>3}/{len:<3} {msg}",
    )
    .unwrap_or_else(|_| ProgressStyle::default_bar())
    .progress_chars(bar_chars)
    .tick_chars(tick_chars);

    let overall_bar = multi.add(ProgressBar::new(1));
    overall_bar.set_style(overall_style);
    overall_bar.set_prefix(dataset.short_name().to_string());
    overall_bar.set_message("initializing...");
    overall_bar.enable_steady_tick(Duration::from_millis(120));

    let mut stage_bars: HashMap<String, ProgressBar> = HashMap::new();
    let mut stage_completed: HashMap<String, usize> = HashMap::new();
    let mut stage_totals: HashMap<String, usize> = HashMap::new();
    let mut last_partial_metrics: Vec<MetricComparison> = Vec::new();
    let mut finished_ok: Option<bool> = None;
    let mut finished_summary = String::new();

    while let Ok(event) = rx.recv() {
        match event {
            WorkerEvent::RunStarted { stages, .. } => {
                let mut total_all = 0usize;
                let mut done_all = 0usize;
                for st in stages {
                    let len = st.total_items.max(1) as u64;
                    let pb = multi.add(ProgressBar::new(len));
                    pb.set_style(stage_style.clone());
                    pb.set_prefix(truncate_str(&st.label, 24));
                    pb.set_position(st.completed_items as u64);
                    pb.set_message(st.status.as_str().to_string());
                    stage_totals.insert(st.stage_id.clone(), st.total_items);
                    stage_completed.insert(st.stage_id.clone(), st.completed_items);
                    total_all += st.total_items;
                    done_all += st.completed_items;
                    stage_bars.insert(st.stage_id, pb);
                }
                overall_bar.set_length(total_all.max(1) as u64);
                overall_bar.set_position(done_all as u64);
                overall_bar.set_message("running stages...");
            }
            WorkerEvent::StageStarted {
                stage_id,
                total_items,
                ..
            } => {
                let pb = stage_bars.entry(stage_id.clone()).or_insert_with(|| {
                    let pb = multi.add(ProgressBar::new(total_items.max(1) as u64));
                    pb.set_style(stage_style.clone());
                    pb.set_prefix(truncate_str(&stage_id, 24));
                    pb
                });
                pb.set_length(total_items.max(1) as u64);
                pb.enable_steady_tick(Duration::from_millis(120));
                pb.set_message("running...");
                stage_totals.insert(stage_id, total_items);
                let total_all: usize = stage_totals.values().sum();
                overall_bar.set_length(total_all.max(1) as u64);
            }
            WorkerEvent::ItemStarted {
                stage_id,
                item_key,
                completed,
                total,
                ..
            } => {
                if let Some(pb) = stage_bars.get(&stage_id) {
                    pb.set_length(total.max(1) as u64);
                    pb.set_position(completed as u64);
                    pb.set_message(format!("active: {item_key}"));
                }
                overall_bar.set_message(format!("{stage_id}: {item_key}"));
            }
            WorkerEvent::ItemFinished {
                stage_id,
                item_key,
                ok,
                wall_secs,
                completed,
                total,
                eta_secs,
                note,
                ..
            } => {
                stage_completed.insert(stage_id.clone(), completed);
                stage_totals.insert(stage_id.clone(), total);
                let done_all: usize = stage_completed.values().sum();
                let total_all: usize = stage_totals.values().sum();
                overall_bar.set_length(total_all.max(1) as u64);
                overall_bar.set_position(done_all as u64);

                let eta_str = eta_secs
                    .map(|e| format!(" | ETA {}", format_duration(e)))
                    .unwrap_or_default();
                if let Some(pb) = stage_bars.get(&stage_id) {
                    pb.set_length(total.max(1) as u64);
                    pb.set_position(completed as u64);
                    let tag = if ok { "ok" } else { "FAIL" };
                    pb.set_message(format!(
                        "{item_key} ({tag}, {}){eta_str}",
                        format_duration(wall_secs)
                    ));
                }
                if !ok {
                    let detail = note.as_deref().unwrap_or("item failed");
                    let _ = multi.println(format!(
                        "  [WARN] {stage_id}/{item_key} failed ({:.1}s): {detail}",
                        wall_secs
                    ));
                }
            }
            WorkerEvent::StageFinished {
                stage_id,
                status,
                elapsed_secs,
                ..
            } => {
                if let Some(pb) = stage_bars.get(&stage_id) {
                    if status == StageStatus::Completed || status == StageStatus::Skipped {
                        let len = pb.length().unwrap_or(1);
                        pb.set_position(len);
                    }
                    pb.finish_with_message(format!(
                        "{} ({})",
                        status.as_str(),
                        format_duration(elapsed_secs)
                    ));
                }
            }
            WorkerEvent::PartialMetrics {
                metrics, summary, ..
            } => {
                if !summary.is_empty() {
                    let _ = multi.println(format!("  [PARTIAL] {summary}"));
                }
                for m in metrics.iter().take(4) {
                    let _ = multi.println(format!(
                        "    - {} ({}): repro={} vs ref={} [{}]",
                        m.metric_name,
                        m.scope,
                        format_metric_value(m.reproduced, &m.unit, ascii),
                        format_metric_value(m.reference, &m.unit, ascii),
                        m.verdict.badge()
                    ));
                }
                last_partial_metrics = metrics;
            }
            WorkerEvent::PlotUpdated { artifact, .. } => {
                if let Some(png) = &artifact.reproduced_png {
                    let _ = multi.println(format!(
                        "  [PLOT] {} -> {}",
                        artifact.title,
                        png.display()
                    ));
                }
            }
            WorkerEvent::LogLine { level, text, .. } => match level {
                LogLevel::Warn => {
                    let _ = multi.println(format!("  [WARN] {text}"));
                }
                LogLevel::Error => {
                    let _ = multi.println(format!("  [ERROR] {text}"));
                }
                LogLevel::Info => {
                    tracing::info!("{text}");
                }
            },
            WorkerEvent::DatasetFinished { ok, summary, .. } => {
                finished_ok = Some(ok);
                finished_summary = summary;
            }
        }
    }

    let worker_res = match worker.join() {
        Ok(res) => res,
        Err(_) => Err(anyhow::anyhow!("dataset worker thread panicked")),
    };

    let run_ok = finished_ok.unwrap_or(worker_res.is_ok()) && worker_res.is_ok();
    if run_ok {
        let len = overall_bar.length().unwrap_or(1);
        overall_bar.set_position(len);
        overall_bar.finish_with_message(if finished_summary.is_empty() {
            "completed".to_string()
        } else {
            finished_summary.clone()
        });
    } else {
        overall_bar.abandon_with_message(if finished_summary.is_empty() {
            "failed".to_string()
        } else {
            finished_summary.clone()
        });
    }

    println!();
    let mut final_metrics = db.load_metrics(dataset, cfg.run_mode).unwrap_or_default();
    if final_metrics.is_empty()
        && let Ok((computed, _)) = datasets::compute_metrics(dataset, cfg.run_mode, env_info, !run_ok)
        && !computed.is_empty()
    {
        final_metrics = computed;
    }
    if final_metrics.is_empty() {
        final_metrics = last_partial_metrics;
    }
    if final_metrics.is_empty() {
        final_metrics = datasets::load_reference_metrics(dataset, env_info);
    }

    println!(
        "=== Final Metric Summary: {} ({}) ===",
        dataset.display_name(),
        cfg.run_mode.label()
    );
    print_metrics_table(&final_metrics, ascii);

    if let Err(err) = worker_res {
        bail!("dataset `{}` run failed: {err:#}", dataset.as_str());
    }
    if finished_ok == Some(false) {
        bail!(
            "dataset `{}` finished with errors: {}",
            dataset.as_str(),
            finished_summary
        );
    }
    Ok(())
}

/// Print a formatted metric comparison table plus plain-English explanations.
pub fn print_metrics_table(metrics: &[MetricComparison], ascii: bool) {
    if metrics.is_empty() {
        println!("(No metrics available for this dataset yet.)");
        return;
    }

    let sep = if ascii {
        "------------------------------------------------------------------------------------------------------"
    } else {
        "──────────────────────────────────────────────────────────────────────────────────────────────────────"
    };
    println!(
        "{:<28} {:<20} {:>13} {:>13} {:>12}  {:<12}",
        "Metric", "Scope", "Reproduced", "Paper Ref", "Delta", "Verdict"
    );
    println!("{sep}");

    for m in metrics {
        let repro = format_metric_value(m.reproduced, &m.unit, ascii);
        let ref_val = format_metric_value(m.reference, &m.unit, ascii);
        let delta = format_delta(m.delta, &m.unit, ascii);
        let verdict = if m.is_partial {
            format!("{}*", m.verdict.badge())
        } else {
            m.verdict.badge().to_string()
        };
        println!(
            "{:<28} {:<20} {:>13} {:>13} {:>12}  {:<12}",
            truncate_str(&m.metric_name, 28),
            truncate_str(&m.scope, 20),
            truncate_str(&repro, 13),
            truncate_str(&ref_val, 13),
            truncate_str(&delta, 12),
            verdict
        );
    }
    println!("{sep}");
    if metrics.iter().any(|m| m.is_partial) {
        println!("* Indicates partial data computed before all dataset items finished.");
    }

    println!();
    println!("Metric Explanations:");
    for (idx, m) in metrics.iter().enumerate() {
        let tag = match m.verdict {
            MetricVerdict::Match | MetricVerdict::WithinTolerance => "PASS",
            MetricVerdict::HostDependent => "HOST",
            MetricVerdict::HardwareSpecific => "HW",
            MetricVerdict::Partial => "PARTIAL",
            MetricVerdict::Mismatch => "DIFF",
        };
        println!(
            "  {}. [{}] {} ({}): {}",
            idx + 1,
            tag,
            m.metric_name,
            m.scope,
            m.explanation
        );
    }
}

#[derive(Debug, Default)]
pub struct LicenseCliArgs {
    pub request_hobbyist: bool,
    pub request_trial: bool,
    pub resend: bool,
    pub name: Option<String>,
    pub email: Option<String>,
    pub company: Option<String>,
    pub set: Option<String>,
    pub clear: bool,
}

/// Interactive menu or scriptable CLI backed directly by `symbolica::LicenseManager`.
pub fn run_license(
    args: LicenseCliArgs,
    env_info: &mut EnvInfo,
    cfg: &mut ParallelConfig,
    db: &StateDb,
) -> Result<()> {
    use crate::license::{
        LicenseRequest, LicenseRequestKind, apply_license_key, clear_license_key,
        submit_license_request,
    };

    if args.clear {
        let jobs = clear_license_key(env_info, cfg, db)?;
        println!("Cleared stored Symbolica license key (analyzer_jobs={jobs}).");
        return Ok(());
    }

    if let Some(key) = args.set {
        let jobs = apply_license_key(&key, env_info, cfg, db)?;
        println!(
            "Saved Symbolica license key in local SQLite settings (analyzer_jobs={jobs})."
        );
        return Ok(());
    }

    let requested_kind = if args.request_hobbyist {
        Some(LicenseRequestKind::Hobbyist)
    } else if args.request_trial {
        Some(LicenseRequestKind::Trial)
    } else if args.resend {
        Some(LicenseRequestKind::Resend)
    } else {
        None
    };

    if let Some(kind) = requested_kind {
        let req = LicenseRequest {
            kind,
            name: args.name.unwrap_or_default(),
            email: args.email.unwrap_or_default(),
            company: args.company.unwrap_or_default(),
        };
        match submit_license_request(&req) {
            Ok(msg) => {
                println!("{msg}");
                return Ok(());
            }
            Err(err) => bail!("Symbolica API request failed: {err}"),
        }
    }

    println!("Symbolica Parallelism License");
    println!("-----------------------------");
    println!(
        "Status: {}",
        if env_info.symbolica_licensed {
            format!("ACTIVE (analyzer_jobs={})", cfg.analyzer_jobs)
        } else {
            format!(
                "Offline default (analyzer_jobs=1; licensed unlocks up to {} parallel analyzer jobs)",
                env_info.physical_cores.clamp(1, 8)
            )
        }
    );

    if !std::io::IsTerminal::is_terminal(&std::io::stdin()) {
        return Ok(());
    }

    let prompt_line = |label: &str| -> Result<String> {
        print!("{label}");
        std::io::Write::flush(&mut std::io::stdout())?;
        let mut buf = String::new();
        std::io::stdin().read_line(&mut buf)?;
        Ok(buf.trim().to_string())
    };

    println!();
    println!("  1) Request free Hobbyist license (non-commercial)  [Symbolica API]");
    println!("  2) Request free 30-day Trial license               [Symbolica API]");
    println!("  3) Resend existing key to my email                 [Symbolica API]");
    println!("  4) Enter an existing license key");
    if env_info.symbolica_licensed {
        println!("  5) Clear stored license key (restore offline mode)");
        println!("  6) Keep current settings");
    } else {
        println!("  5) Continue offline (analyzer_jobs=1)");
    }

    let choice = prompt_line("\nSelect option [1-5, default=5]: ")?;
    match choice.as_str() {
        "1" | "2" | "3" => {
            let kind = match choice.as_str() {
                "1" => LicenseRequestKind::Hobbyist,
                "2" => LicenseRequestKind::Trial,
                _ => LicenseRequestKind::Resend,
            };
            let name = if kind.needs_name() {
                prompt_line("Full name: ")?
            } else {
                String::new()
            };
            let email = prompt_line("Email address: ")?;
            let company = if kind.needs_company() {
                prompt_line("Organization / university: ")?
            } else {
                String::new()
            };
            let confirm = prompt_line(&format!(
                "Send `{}` request to symbolica.io for `{email}`? [y/N]: ",
                kind.title()
            ))?;
            if !matches!(confirm.to_ascii_lowercase().as_str(), "y" | "yes") {
                println!("Canceled; no request sent.");
                return Ok(());
            }
            let req = LicenseRequest {
                kind,
                name,
                email,
                company,
            };
            match submit_license_request(&req) {
                Ok(msg) => {
                    println!("\n{msg}");
                    let key = prompt_line(
                        "Paste the emailed key now to apply (or press Enter to finish later): ",
                    )?;
                    if !key.is_empty() {
                        let jobs = apply_license_key(&key, env_info, cfg, db)?;
                        println!("Applied Symbolica license key (analyzer_jobs={jobs}).");
                    }
                }
                Err(err) => bail!("Symbolica API request failed: {err}"),
            }
        }
        "4" => {
            let key = prompt_line("License key (blank to cancel): ")?;
            if key.is_empty() {
                println!("Canceled.");
            } else {
                let jobs = apply_license_key(&key, env_info, cfg, db)?;
                println!("Applied Symbolica license key (analyzer_jobs={jobs}).");
            }
        }
        "5" if env_info.symbolica_licensed => {
            let jobs = clear_license_key(env_info, cfg, db)?;
            println!("Cleared stored Symbolica license key (analyzer_jobs={jobs}).");
        }
        _ => {
            db.save_setting("symbolica_prompt_seen", "1")?;
            println!("Continuing with analyzer_jobs={}.", cfg.analyzer_jobs);
        }
    }

    Ok(())
}

fn summarize_dataset_status(stages: &[crate::types::StageProgress]) -> &'static str {
    if stages.is_empty() {
        return "pending";
    }
    if stages.iter().any(|s| s.status == StageStatus::Running) {
        return "running";
    }
    if stages.iter().any(|s| s.status == StageStatus::Failed) {
        return "failed";
    }
    if stages
        .iter()
        .all(|s| matches!(s.status, StageStatus::Completed | StageStatus::Skipped))
    {
        return "completed";
    }
    if stages
        .iter()
        .any(|s| s.completed_items > 0 || s.status == StageStatus::Completed)
    {
        return "in-progress";
    }
    "pending"
}

fn render_cli_bar(ratio: f64, width: usize, ascii: bool) -> String {
    let clamped = ratio.clamp(0.0, 1.0);
    let filled = (clamped * width as f64).round() as usize;
    let filled = filled.min(width);
    let empty = width.saturating_sub(filled);
    let (fill_ch, empty_ch) = if ascii { ('#', '-') } else { ('█', '░') };
    let mut s = String::with_capacity(width + 2);
    s.push('[');
    for _ in 0..filled {
        s.push(fill_ch);
    }
    for _ in 0..empty {
        s.push(empty_ch);
    }
    s.push(']');
    s
}

fn truncate_str(s: &str, max_chars: usize) -> String {
    let count = s.chars().count();
    if count <= max_chars {
        return s.to_string();
    }
    if max_chars <= 3 {
        return s.chars().take(max_chars).collect();
    }
    let mut out: String = s.chars().take(max_chars - 1).collect();
    out.push('~');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_defaults_to_tui_and_auto_graphics() {
        let cli = Cli::try_parse_from(["autolala-ae"]).expect("default parse");
        assert!(cli.is_tui());
        assert_eq!(cli.effective_graphics_mode(), GraphicsMode::Auto);
        assert!(cli.mode.is_none());
    }

    #[test]
    fn cli_ascii_flag_overrides_graphics() {
        let cli = Cli::try_parse_from(["autolala-ae", "--graphics", "kitty", "--ascii", "status"])
            .expect("ascii parse");
        assert!(!cli.is_tui());
        assert_eq!(cli.effective_graphics_mode(), GraphicsMode::Ascii);
        assert!(matches!(cli.command, Some(Command::Status)));
    }

    #[test]
    fn cli_parses_all_subcommands() {
        let run = Cli::try_parse_from([
            "autolala-ae",
            "--mode",
            "full",
            "--jobs",
            "8",
            "--analyzer-jobs",
            "4",
            "run",
            "fa-accuracy",
            "--reset",
        ])
        .expect("run parse");
        assert_eq!(run.mode, Some(RunMode::Full));
        assert_eq!(run.jobs, Some(8));
        assert_eq!(run.analyzer_jobs, Some(4));
        assert!(matches!(
            run.command,
            Some(Command::Run {
                dataset: DatasetId::FaAccuracy,
                reset: true
            })
        ));

        let demo = Cli::try_parse_from([
            "autolala-ae",
            "demo",
            "gemm",
            "--no-infinite-repeat",
            "--assoc",
            "4",
            "--block-size",
            "16",
        ])
        .expect("demo parse");
        match demo.command {
            Some(Command::Demo {
                kernel,
                no_infinite_repeat,
                assoc,
                block_size,
            }) => {
                assert_eq!(kernel, "gemm");
                assert!(no_infinite_repeat);
                assert_eq!(assoc, 4);
                assert_eq!(block_size, 16);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let cmp = Cli::try_parse_from(["autolala-ae", "compare", "hwcounters"]).expect("compare");
        assert!(matches!(
            cmp.command,
            Some(Command::Compare {
                dataset: DatasetId::HwCounters
            })
        ));

        let rst = Cli::try_parse_from(["autolala-ae", "reset", "all"]).expect("reset");
        assert!(matches!(rst.command, Some(Command::Reset { ref target }) if target == "all"));
    }

    #[test]
    fn formatting_helpers_handle_units_and_durations() {
        assert_eq!(format_duration(12.34), "12.3s");
        assert_eq!(format_duration(125.0), "2m 05s");
        assert_eq!(format_metric_value(Some(0.65), "%", false), "0.65%");
        assert_eq!(format_metric_value(None, "%", true), "--");
        assert_eq!(format_delta(Some(0.12), "%", true), "+0.12%");
        assert_eq!(format_delta(Some(-0.05), "%", true), "-0.05%");
    }
}

