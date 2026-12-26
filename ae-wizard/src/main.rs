use std::fs::OpenOptions;
use std::io::{self, IsTerminal};
use std::path::Path;
use std::process::ExitCode;
use std::sync::Mutex;

use anyhow::{Context, Result};
use clap::Parser;
use tracing_subscriber::EnvFilter;

use ae_wizard::cli::{self, Cli, Command, STATE_FILE, Selection};
use ae_wizard::config;
use ae_wizard::db::{RunLock, StateDb};
use ae_wizard::env;
use ae_wizard::headless;
use ae_wizard::license;
use ae_wizard::session;
use ae_wizard::types::{DatasetId, EnvInfo, ParallelConfig};
use ae_wizard::ui;

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(code) => code,
        Err(err) => {
            for (i, line) in format!("{err:#}").lines().enumerate() {
                cli::print_error(&cli::wrap(line, if i == 0 { "Error: " } else { "  " }, "  "));
            }
            ExitCode::FAILURE
        }
    }
}

fn run(mut cli: Cli) -> Result<ExitCode> {
    let command = cli.command.take().unwrap_or(Command::Tui);
    if let Command::CheckLicense = command {
        return Ok(license::check_in_this_process());
    }
    let mut env_info = env::detect_environment(cli.repo_root.clone(), cli.work_dir.clone());
    let mut messages: Vec<String> =
        env::work_dir_note(&env_info, cli.work_dir.as_deref()).into_iter().collect();
    if let Command::Env = command {
        return show_environment(&cli, env_info, messages);
    }
    env::check_repository(&env_info.repo_root)?;

    // These commands only read the work directory.
    match command {
        Command::Status => {
            show_messages(&messages);
            let db = cli::open_existing_state(&env_info.work_dir)?;
            let (cfg, _) = settings(&cli, &env_info, &db);
            cli::run_status(&env_info, &cfg, &db)?;
            return Ok(ExitCode::SUCCESS);
        }
        Command::Report { dataset, details } => {
            show_messages(&messages);
            init_logging()?;
            let datasets = match dataset {
                Some(Selection(datasets)) => datasets,
                None if details => DatasetId::ALL.to_vec(),
                None => Vec::new(),
            };
            return headless::report(&env_info, &datasets);
        }
        Command::Reset { .. } if !env_info.work_dir.exists() => {
            cli::print(cli::NOTHING_TO_DELETE)?;
            return Ok(ExitCode::SUCCESS);
        }
        _ => {}
    }

    env::prepare_work_dir(&env_info)?;
    let db = cli::open_state(&env_info.work_dir)?;
    let db_path = env_info.work_dir.join(STATE_FILE);

    match command {
        Command::Reset { dataset: Selection(datasets), yes } => {
            show_messages(&messages);
            let _lock = RunLock::acquire(&env_info.work_dir)?;
            cli::run_reset(&env_info, &db, &session::plan(cli.scope(), &datasets), yes)?;
            Ok(ExitCode::SUCCESS)
        }
        Command::License(args) => {
            show_messages(&messages);
            let refused = license::activate(&mut env_info, &db);
            let (mut cfg, _) = settings(&cli, &env_info, &db);
            cli::run_license(args, &mut env_info, &mut cfg, &db, refused.as_deref())?;
            Ok(ExitCode::SUCCESS)
        }
        Command::Demo { kernel, no_infinite_repeat, assoc, block_size } => {
            messages.extend(license::activate(&mut env_info, &db));
            show_messages(&messages);
            init_logging()?;
            // The demo runs without a license, and Symbolica then allows one process on a machine.
            let _lock = RunLock::acquire(&env_info.work_dir)?;
            cli::run_demo(&env_info, &kernel, !no_infinite_repeat, assoc, block_size)
        }
        Command::Run { dataset: Selection(datasets), reset } => {
            let _lock = RunLock::acquire(&env_info.work_dir)?;
            messages.extend(license::activate(&mut env_info, &db));
            let (cfg, corrections) = settings(&cli, &env_info, &db);
            messages.extend(corrections);
            show_messages(&messages);
            init_logging()?;
            headless::run(&env_info, &cfg, &db_path, cli.scope(), &datasets, reset)
        }
        Command::Tui => {
            let _lock = RunLock::acquire(&env_info.work_dir)?;
            messages.extend(license::activate(&mut env_info, &db));
            let (cfg, corrections) = settings(&cli, &env_info, &db);
            messages.extend(corrections);
            init_file_logging(&env_info.work_dir)?;
            let graphics = cli.effective_graphics_mode();
            let scope = cli.mode.map(|_| cli.scope());
            ui::run_tui(env_info, cfg, db, db_path, graphics, messages, scope)?;
            Ok(ExitCode::SUCCESS)
        }
        Command::Status | Command::Report { .. } | Command::Env | Command::CheckLicense => {
            unreachable!("handled above")
        }
    }
}

/// `env` must also work when the work directory or its database does not.
fn show_environment(
    cli: &Cli,
    mut env_info: EnvInfo,
    mut messages: Vec<String>,
) -> Result<ExitCode> {
    let (db, state) = match cli::open_existing_state(&env_info.work_dir) {
        Ok(db) => (db, Ok(())),
        Err(err) => (StateDb::open_in_memory()?, Err(err)),
    };
    messages.extend(license::activate(&mut env_info, &db));
    let (cfg, corrections) = settings(cli, &env_info, &db);
    messages.extend(corrections);
    cli::run_env(&env_info, &cfg, cli.scope(), cli.effective_graphics_mode(), state, messages)
}

/// The saved or default settings with the options of this command. The messages tell the user what
/// this machine changes.
fn settings(cli: &Cli, env_info: &EnvInfo, db: &StateDb) -> (ParallelConfig, Vec<String>) {
    let (mut cfg, message) = config::load(db, env_info);
    if let Some(mode) = cli.mode {
        cfg.run_mode = mode;
    }
    if let Some(jobs) = cli.jobs {
        cfg.sim_jobs = jobs;
    }
    if let Some(jobs) = cli.analyzer_jobs {
        cfg.analyzer_jobs = jobs;
    }
    let mut messages: Vec<String> = message.into_iter().collect();
    messages.extend(config::validate_and_clamp(&mut cfg, env_info));
    (cfg, messages)
}

fn show_messages(messages: &[String]) {
    for message in messages {
        cli::print_error(&cli::wrap(message, "Note: ", "  "));
    }
}

fn init_logging() -> Result<()> {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_ansi(io::stderr().is_terminal())
        .with_writer(io::stderr)
        .try_init();
    Ok(())
}

/// The screens own the terminal, so their messages go to a file.
fn init_file_logging(work_dir: &Path) -> Result<()> {
    let path = work_dir.join("ae-wizard.log");
    let file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .with_context(|| format!("cannot open the log file {}", path.display()))?;
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_ansi(false)
        .with_writer(Mutex::new(file))
        .try_init();
    Ok(())
}
