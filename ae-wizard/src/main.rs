use std::fs::{self, OpenOptions};
use std::path::Path;
use std::sync::Mutex;

use anyhow::{Context, Result};
use clap::Parser;
use tracing_subscriber::EnvFilter;

use ae_wizard::cli::{self, Cli, Command};
use ae_wizard::config;
use ae_wizard::db::StateDb;
use ae_wizard::env;
use ae_wizard::ui;

fn main() -> Result<()> {
    let cli = Cli::parse();
    let is_tui = cli.is_tui();
    let graphics_mode = cli.effective_graphics_mode();
    let ascii = graphics_mode == ae_wizard::types::GraphicsMode::Ascii
        || (!is_tui
            && ae_wizard::graphics::GraphicsEngine::detect(graphics_mode, false)
                .capabilities()
                .active_mode
                == ae_wizard::types::GraphicsMode::Ascii);

    let mut env_info = env::detect_environment(cli.repo_root.clone(), cli.work_dir.clone());
    fs::create_dir_all(&env_info.work_dir).with_context(|| {
        format!(
            "failed to create AE working directory `{}`",
            env_info.work_dir.display()
        )
    })?;

    init_logging(is_tui, &env_info.work_dir)?;

    let db_path = env_info.work_dir.join("state.sqlite");
    let db = StateDb::open(&db_path)
        .with_context(|| format!("failed to open SQLite checkpoint DB at `{}`", db_path.display()))?;

    if !env_info.symbolica_licensed
        && db
            .load_setting("symbolica_license")
            .ok()
            .flatten()
            .is_some_and(|v| !v.trim().is_empty())
    {
        env_info.symbolica_licensed = true;
    }

    if let Err(err) = db.recover_interrupted_items() {
        tracing::warn!("failed to recover interrupted checkpoint items: {err:#}");
    }

    let mut parallel_cfg = match db.load_parallel_config() {
        Ok(Some(saved)) => saved,
        Ok(None) => config::default_parallel_config(&env_info),
        Err(err) => {
            tracing::warn!("failed to load saved parallel config, using detected defaults: {err:#}");
            config::default_parallel_config(&env_info)
        }
    };

    if let Some(mode) = cli.mode {
        parallel_cfg.run_mode = mode;
    }
    if let Some(jobs) = cli.jobs {
        parallel_cfg.sim_jobs = jobs;
    }
    if let Some(analyzer_jobs) = cli.analyzer_jobs {
        parallel_cfg.analyzer_jobs = analyzer_jobs;
    }

    let warnings = config::validate_and_clamp(&mut parallel_cfg, &env_info);
    if !is_tui {
        for warning in &warnings {
            eprintln!("[config warning] {warning}");
        }
    } else {
        for warning in &warnings {
            tracing::warn!("config warning: {warning}");
        }
    }

    match cli.command {
        None | Some(Command::Tui) => {
            ui::run_tui(env_info, parallel_cfg, db, db_path, graphics_mode, warnings)
        }
        Some(Command::Run { dataset, reset }) => {
            cli::run_dataset_cli(dataset, reset, &env_info, &parallel_cfg, &db_path, &db, ascii)
        }
        Some(Command::Status) => cli::run_status(&env_info, &parallel_cfg, &db, ascii),
        Some(Command::Env) => cli::run_env(&env_info, &parallel_cfg, graphics_mode),
        Some(Command::Compare { dataset }) => {
            cli::run_compare(dataset, &env_info, &parallel_cfg, &db, ascii)
        }
        Some(Command::Demo {
            kernel,
            no_infinite_repeat,
            assoc,
            block_size,
        }) => cli::run_demo(&env_info, &kernel, no_infinite_repeat, assoc, block_size),
        Some(Command::Reset { target }) => cli::run_reset(&target, &parallel_cfg, &db),
        Some(Command::License {
            request_hobbyist,
            request_trial,
            resend,
            name,
            email,
            company,
            set,
            clear,
        }) => cli::run_license(
            cli::LicenseCliArgs {
                request_hobbyist,
                request_trial,
                resend,
                name,
                email,
                company,
                set,
                clear,
            },
            &mut env_info,
            &mut parallel_cfg,
            &db,
        ),
    }
}

/// Initialize tracing cleanly without ever polluting stdout/stderr in TUI mode.
fn init_logging(is_tui: bool, work_dir: &Path) -> Result<()> {
    if is_tui {
        let log_path = work_dir.join("ae-wizard.log");
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log_path)
            .with_context(|| format!("failed to open TUI log file `{}`", log_path.display()))?;
        let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
        let _ = tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_ansi(false)
            .with_writer(Mutex::new(file))
            .try_init();
    } else {
        let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn"));
        let _ = tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_writer(std::io::stderr)
            .try_init();
    }
    Ok(())
}
