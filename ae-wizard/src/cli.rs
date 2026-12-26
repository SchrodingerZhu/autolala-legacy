//! The command line, and the commands that print a text and end.

use std::fmt::Write as _;
use std::io::{self, ErrorKind, IsTerminal, Write as _};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::str::FromStr;

use anyhow::{Context, Result, anyhow, bail};
use clap::builder::{PossibleValue, PossibleValuesParser, TypedValueParser};
use clap::{Args, Parser, Subcommand};
use crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
use crossterm::terminal::{disable_raw_mode, enable_raw_mode};
use unicode_width::UnicodeWidthStr;

use crate::cancel::{CancelHandle, cancel_on_signals};
use crate::datasets::{catalog::dataset_work_dir, runner};
use crate::db::{RunLock, StateDb};
use crate::demo;
use crate::env;
use crate::graphics::GraphicsEngine;
use crate::headless::approximate_duration;
use crate::license::{self, LicenseRequest, LicenseRequestKind};
use crate::session::{self, Estimate, Estimator, Scope, Step};
use crate::types::{
    CheckpointRecord, DatasetId, EnvInfo, GraphicsMode, ParallelConfig, RunMode, StageStatus,
};

/// Name of the checkpoint database in the work directory.
pub const STATE_FILE: &str = "state.sqlite";
const OUTPUT_WIDTH: usize = 80;

/// Reproduce the measured tables and figures of the AutoLALA paper
///
/// `autolala-ae run` does everything: it runs the experiments, compares the
/// results with the paper, and writes a report. `autolala-ae` without a command
/// does the same on interactive screens.
#[derive(Debug, Parser)]
#[command(name = "autolala-ae", version, after_help = EXAMPLES, verbatim_doc_comment)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Option<Command>,

    /// Quick check or full data only [default: both]
    #[arg(
        long, global = true, ignore_case = true, hide_possible_values = true,
        value_name = "quick|full", help_heading = GENERAL,
        value_parser = named(&["quick", "full"], RunMode::from_str)
    )]
    pub mode: Option<RunMode>,

    /// Results and saved progress [default: ae-work]
    #[arg(long, global = true, value_name = "DIR", help_heading = GENERAL)]
    pub work_dir: Option<PathBuf>,

    /// AutoLALA repository [default: found automatically]
    #[arg(long, global = true, value_name = "DIR", help_heading = GENERAL)]
    pub repo_root: Option<PathBuf>,

    /// Simulations at the same time [default: automatic]
    #[arg(long, global = true, value_name = "N", help_heading = GENERAL)]
    pub jobs: Option<usize>,

    /// Derivations at the same time (needs a license)
    #[arg(long, global = true, value_name = "N", help_heading = GENERAL)]
    pub analyzer_jobs: Option<usize>,

    /// How the screens draw figures [default: auto]
    ///
    /// auto, kitty, sixel, iterm2, halfblocks, braille or ascii
    #[arg(
        long, global = true, ignore_case = true, hide_possible_values = true,
        hide_default_value = true, value_name = "MODE", default_value = "auto",
        help_heading = GENERAL, value_parser = named(
            &["auto", "kitty", "sixel", "iterm2", "halfblocks", "braille", "ascii"],
            GraphicsMode::from_str,
        )
    )]
    pub graphics: GraphicsMode,

    /// Same as `--graphics ascii`
    #[arg(long, global = true, help_heading = GENERAL)]
    pub ascii: bool,
}

const GENERAL: &str = "Options for all commands";

const EXAMPLES: &str = "Examples:
  autolala-ae run                 Run everything, then show the results
  autolala-ae --mode quick run    Run only the quick check
  autolala-ae run cost            Run one dataset
  autolala-ae status              Show what is complete and the time left
  autolala-ae report cost         Show the values of one dataset";

#[derive(Debug, Subcommand)]
pub enum Command {
    /// Run everything, compare it with the paper, and write a report
    ///
    /// The quick check comes first and gives results after some minutes. The full
    /// data of the paper follow. Ctrl+C stops the run, and the same command
    /// continues it.
    ///
    /// Exit status:
    ///   0    All steps ran. This includes values that differ from the paper.
    ///   1    A step failed, or the run did not start.
    ///   130  The run was stopped.
    #[command(verbatim_doc_comment)]
    Run {
        /// Dataset to run
        #[arg(default_value = "all", ignore_case = true, value_parser = selection())]
        dataset: Selection,

        /// Delete the earlier results of these datasets first
        #[arg(long)]
        reset: bool,
    },

    /// Compare the results on disk with the paper, without a run
    #[command(alias = "compare")]
    Report {
        /// Print all compared values of this dataset
        #[arg(ignore_case = true, value_parser = selection())]
        dataset: Option<Selection>,

        /// Print all compared values
        #[arg(long)]
        details: bool,
    },

    /// Show what is complete, what failed, and the time left
    Status,

    /// Show the machine, the settings, and which datasets can run
    ///
    /// These variables select other programs: ANALYZER, RUNNER (cachegrind-runner),
    /// ASSOC_CONV, MRC, REPLAY (psample-replay), DINERO, PYTHON3 and PERF.
    ///
    /// The exit status is 1 when a dataset cannot run on this machine.
    #[command(verbatim_doc_comment)]
    Env,

    /// Derive the miss-ratio curve of one kernel and explain each step
    Demo {
        /// Name of a kernel, or path of an .mlir file
        #[arg(default_value = "vector_outer_product")]
        kernel: String,

        /// Run the kernel once and count its cold misses
        #[arg(long)]
        no_infinite_repeat: bool,

        /// Ways of the cache; 1 is fully associative
        #[arg(long, value_name = "N", default_value_t = 1, value_parser = positive)]
        assoc: usize,

        /// Array elements (8 bytes each) in a cache line
        #[arg(long, value_name = "N", default_value_t = 8, value_parser = positive)]
        block_size: usize,
    },

    /// Delete results and saved progress
    ///
    /// Without `--mode`, this deletes the quick and the full results.
    Reset {
        /// Dataset to delete
        #[arg(default_value = "all", ignore_case = true, value_parser = selection())]
        dataset: Selection,

        /// Do not ask for confirmation
        #[arg(long, short)]
        yes: bool,
    },

    /// Show, request, save or delete the optional Symbolica license
    ///
    /// You do not need a license: a run without it gives the same results. With a
    /// license, several derivations can run at the same time.
    #[command(verbatim_doc_comment)]
    License(LicenseArgs),

    /// Open the interactive screens (the default)
    Tui,

    #[command(name = license::CHECK_COMMAND, hide = true)]
    CheckLicense,
}

#[derive(Debug, Default, Args)]
pub struct LicenseArgs {
    /// Save a key. Without KEY, ask for it or read standard input
    ///
    /// Do not write the key on the command line. Other users and the
    /// history of your shell can show it.
    #[arg(
        long, group = "action", value_name = "KEY", num_args = 0..=1,
        default_missing_value = "-", verbatim_doc_comment
    )]
    pub set: Option<String>,

    /// Delete the saved key
    #[arg(long, group = "action")]
    pub clear: bool,

    /// Request a free key for non-commercial use
    #[arg(long, group = "action", requires_all = ["name", "email"])]
    pub request_hobbyist: bool,

    /// Request a free 30-day trial key
    #[arg(long, group = "action", requires_all = ["name", "email", "company"])]
    pub request_trial: bool,

    /// Request your existing key again
    #[arg(long, group = "action", requires = "email")]
    pub resend: bool,

    /// Your full name, sent to symbolica.io
    #[arg(long, requires = "action")]
    pub name: Option<String>,

    /// Your email address, sent to symbolica.io
    #[arg(long, requires = "action")]
    pub email: Option<String>,

    /// Your organization, sent to symbolica.io
    #[arg(long, requires = "action")]
    pub company: Option<String>,
}

/// The datasets that a command works on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Selection(pub Vec<DatasetId>);

fn selection() -> impl TypedValueParser<Value = Selection> {
    let all = PossibleValue::new("all").help("All five datasets");
    let datasets = DatasetId::ALL
        .map(|d| PossibleValue::new(d.as_str()).aliases(d.aliases()).help(d.display_name()));
    PossibleValuesParser::new(std::iter::once(all).chain(datasets)).try_map(|name| {
        if name.eq_ignore_ascii_case("all") {
            return Ok(Selection(DatasetId::ALL.to_vec()));
        }
        name.parse().map(|dataset| Selection(vec![dataset]))
    })
}

/// Accept `names`, and suggest one of them for a typing error.
fn named<T: Clone + Send + Sync + 'static>(
    names: &'static [&'static str],
    parse: fn(&str) -> Result<T, String>,
) -> impl TypedValueParser<Value = T> {
    PossibleValuesParser::new(names).try_map(move |name| parse(&name))
}

fn positive(value: &str) -> Result<usize, String> {
    match value.parse() {
        Ok(0) => Err("the value must be 1 or more".to_string()),
        Ok(number) => Ok(number),
        Err(err) => Err(err.to_string()),
    }
}

impl Cli {
    pub fn effective_graphics_mode(&self) -> GraphicsMode {
        if self.ascii { GraphicsMode::Ascii } else { self.graphics }
    }

    pub fn scope(&self) -> Scope {
        match self.mode {
            None => Scope::Everything,
            Some(RunMode::Quick) => Scope::Quick,
            Some(RunMode::Full) => Scope::Full,
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Text output
// ---------------------------------------------------------------------------------------------

/// Write `text` to standard output. A reader that stops early, such as `head`, is not an error.
pub fn print(text: &str) -> Result<()> {
    let mut stdout = io::stdout().lock();
    match stdout.write_all(text.as_bytes()).and_then(|()| stdout.flush()) {
        Err(err) if err.kind() != ErrorKind::BrokenPipe => {
            Err(err).context("cannot write to standard output")
        }
        _ => Ok(()),
    }
}

/// Write a message to standard error. Nothing can be done when that fails.
pub fn print_error(text: &str) {
    let _ = writeln!(io::stderr(), "{text}");
}

/// Break `text` at spaces into lines of 80 columns. The first line starts with `first`, the others
/// with `rest`.
pub fn wrap(text: &str, first: &str, rest: &str) -> String {
    let mut out = first.to_string();
    let mut width = first.width();
    let mut line_is_empty = true;
    for word in text.split_whitespace() {
        let space = usize::from(!line_is_empty);
        if !line_is_empty && width + space + word.width() > OUTPUT_WIDTH {
            let _ = write!(out, "\n{rest}{word}");
            width = rest.width() + word.width();
        } else {
            let _ = write!(out, "{}{word}", " ".repeat(space));
            width += space + word.width();
        }
        line_is_empty = false;
    }
    out
}

/// Program output as one line of plain text: without color codes and control characters.
pub fn plain(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        if c == '\u{1b}' {
            // `ESC [`, parameters, and one final letter.
            if chars.next() == Some('[') {
                chars.by_ref().find(char::is_ascii_alphabetic);
            }
        } else if c.is_control() {
            out.push(' ');
        } else {
            out.push(c);
        }
    }
    out
}

/// The start of a long message.
pub fn shorten(text: &str, max_chars: usize) -> String {
    match text.char_indices().nth(max_chars) {
        Some((end, _)) => format!("{} ...", text[..end].trim_end()),
        None => text.to_string(),
    }
}

/// Ask a question on the terminal and return the answer.
fn ask(question: &str) -> Result<String> {
    print(question)?;
    let mut answer = String::new();
    io::stdin().read_line(&mut answer)?;
    Ok(answer.trim().to_string())
}

// ---------------------------------------------------------------------------------------------
// Commands
// ---------------------------------------------------------------------------------------------

/// Open the saved progress, or say why this is not possible and what to do.
pub fn open_state(work_dir: &Path) -> Result<StateDb> {
    use rusqlite::ErrorCode;

    let path = work_dir.join(STATE_FILE);
    StateDb::open(&path).map_err(|err| {
        let code = err
            .chain()
            .find_map(|cause| cause.downcast_ref::<rusqlite::Error>())
            .and_then(rusqlite::Error::sqlite_error_code);
        let advice = match code {
            Some(ErrorCode::DatabaseBusy | ErrorCode::DatabaseLocked) => {
                "Another program uses the file. Close that program and try again."
            }
            Some(ErrorCode::NotADatabase | ErrorCode::DatabaseCorrupt) => {
                "The file is damaged. Move it to another place and run the command again. The next run then starts from the beginning."
            }
            Some(ErrorCode::CannotOpen | ErrorCode::ReadOnly | ErrorCode::PermissionDenied) => {
                "You have no write permission. Change the permissions, or select another directory with --work-dir."
            }
            Some(ErrorCode::DiskFull) => "The disk is full. Free some space and try again.",
            _ => return err.context(format!("cannot open {}", path.display())),
        };
        anyhow!("cannot open {}. {advice}", path.display())
    })
}

/// The saved progress without a change on disk: a work directory that does not exist yet has none.
pub fn open_existing_state(work_dir: &Path) -> Result<StateDb> {
    if work_dir.join(STATE_FILE).exists() { open_state(work_dir) } else { StateDb::open_in_memory() }
}

struct ModeState {
    estimate: Estimate,
    failed: Vec<(DatasetId, Vec<CheckpointRecord>)>,
}

pub fn run_status(env_info: &EnvInfo, cfg: &ParallelConfig, db: &StateDb) -> Result<()> {
    let mut out = format!("Results directory: {}\n\n", env_info.work_dir.display());
    let _ = writeln!(out, "{:<15}{:<32}Full data", "", "Quick check");
    let _ = writeln!(out, "{:<15}{:<11}{:<21}{:<11}Time left", "Dataset", "Steps", "Time left", "Steps");

    let states = [Scope::Quick, Scope::Full].map(|scope| -> Result<ModeState> {
        let steps = session::plan(scope, &DatasetId::ALL);
        let estimate = Estimator::default().estimate(&steps, env_info, cfg, db)?;
        let failed = steps
            .iter()
            .map(|step| {
                let mut records = db.load_dataset_checkpoints(step.dataset, step.mode)?;
                records.retain(|r| r.status == StageStatus::Failed);
                Ok((step.dataset, records))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(ModeState { estimate, failed })
    });
    let [quick, full] = states;
    let states = [quick?, full?];

    for (index, dataset) in DatasetId::ALL.into_iter().enumerate() {
        let _ = write!(out, "{:<15}", dataset.as_str());
        let mut line = String::new();
        for state in &states {
            let step = &state.estimate.steps[index];
            let failed = state.failed[index].1.len();
            let time = if step.done_items == step.total_items {
                "complete".to_string()
            } else if failed > 0 {
                format!("{}, {failed} failed", approximate_duration(step.remaining_seconds))
            } else {
                approximate_duration(step.remaining_seconds)
            };
            let steps = format!("{}/{}", step.done_items, step.total_items);
            let _ = write!(line, "{steps:<11}{time:<21}");
        }
        let _ = writeln!(out, "{}", line.trim_end());
    }
    let totals = states.each_ref().map(|s| match s.estimate.remaining_seconds() {
        0.0 => "complete".to_string(),
        seconds => approximate_duration(seconds),
    });
    let _ = writeln!(out, "{:<26}{:<32}{}\n", "Total", totals[0], totals[1]);

    let left: f64 = states.iter().map(|s| s.estimate.remaining_seconds()).sum();
    let active = RunLock::holder(&env_info.work_dir);
    if let Some(process) = &active {
        let _ = writeln!(out, "A run is active (process {process}).{}", running_items(db)?);
    }
    for (state, mode) in states.iter().zip(["quick", "full"]) {
        for (dataset, records) in state.failed.iter().filter(|(_, r)| !r.is_empty()) {
            let first = &records[0];
            let reason = plain(first.error_msg.as_deref().unwrap_or("no reason was saved"));
            let text = format!(
                "{} of {dataset} ({mode}) failed. {} {}: {}",
                count(records.len(), "step"),
                first.stage_id,
                first.item_key,
                shorten(&reason, 300)
            );
            let _ = writeln!(out, "{}", wrap(&text, "", "  "));
        }
    }
    let next = if active.is_some() {
        format!("All remaining steps need about {}.", approximate_duration(left))
    } else if left > 0.0 {
        let any_failed = states.iter().flat_map(|s| &s.failed).any(|(_, r)| !r.is_empty());
        let steps = if any_failed { "failed and the remaining steps" } else { "remaining steps" };
        format!("`autolala-ae run` does the {steps} in about {}.", approximate_duration(left))
    } else {
        "All steps are complete. `autolala-ae report` shows the results.".to_string()
    };
    let _ = writeln!(out, "{}", wrap(&next, "", ""));
    print(&out)
}

/// The steps that the active run does now.
fn running_items(db: &StateDb) -> Result<String> {
    let mut items = Vec::new();
    for step in session::plan(Scope::Everything, &DatasetId::ALL) {
        items.extend(
            db.load_dataset_checkpoints(step.dataset, step.mode)?
                .into_iter()
                .filter(|r| r.status == StageStatus::Running)
                .map(|r| format!("  {} {}: {} {}", r.mode, r.dataset, r.stage_id, r.item_key)),
        );
    }
    Ok(items.into_iter().map(|item| format!("\n{item}")).collect())
}

/// `1 step`, `2 steps`.
pub fn count(n: usize, noun: &str) -> String {
    format!("{n} {noun}{}", if n == 1 { "" } else { "s" })
}

/// Print what `autolala-ae` knows about the machine. The exit status is 1 when a run is not
/// possible.
pub fn run_env(
    env_info: &EnvInfo,
    cfg: &ParallelConfig,
    scope: Scope,
    graphics_mode: GraphicsMode,
    state: Result<()>,
    notes: Vec<String>,
) -> Result<ExitCode> {
    let mut out = env::format_env_report(env_info, cfg);
    let graphics = GraphicsEngine::detect(graphics_mode, false).capabilities().active_mode;
    let _ = writeln!(out, "\nTerminal\n  {:<19}{}", "Type", env_info.term_name);
    let _ = writeln!(out, "  {:<19}{graphics}", "Figures");

    let steps = session::plan(scope, &DatasetId::ALL);
    let checks = [
        env::check_repository(&env_info.repo_root),
        env::check_work_dir(env_info),
        state,
        env::check_tools(env_info, &DatasetId::ALL),
    ];
    let mut problems: Vec<String> =
        checks.into_iter().filter_map(Result::err).map(|err| format!("{err:#}")).collect();
    let can_run = problems.is_empty();
    problems.extend(notes);
    problems.extend(env::run_warnings(env_info, cfg, &steps));
    if problems.is_empty() {
        out.push_str("\nNo problems found. `autolala-ae run` starts the experiments.\n");
    } else {
        out.push_str("\nProblems\n");
        for problem in &problems {
            for (i, line) in problem.lines().enumerate() {
                let first = if i == 0 { "- " } else { "  " };
                let _ = writeln!(out, "{}", wrap(line, first, "  "));
            }
        }
    }
    print(&out)?;
    Ok(if can_run { ExitCode::SUCCESS } else { ExitCode::FAILURE })
}

pub fn run_demo(
    env_info: &EnvInfo,
    kernel: &str,
    infinite_repeat: bool,
    assoc: usize,
    block_size: usize,
) -> Result<ExitCode> {
    if io::stderr().is_terminal() {
        print_error(&format!("Deriving the miss-ratio curve of {kernel} ..."));
    }
    let cancel = CancelHandle::new();
    cancel_on_signals(&cancel)?;
    let walkthrough = demo::run_derivation_demo_cancellable(
        env_info, kernel, infinite_repeat, assoc, block_size, &cancel,
    );
    if cancel.is_canceled() {
        return Ok(ExitCode::from(EXIT_STOPPED));
    }
    let mut text = demo::format_walkthrough_text(&walkthrough?);
    if !text.ends_with('\n') {
        text.push('\n');
    }
    print(&text)?;
    Ok(ExitCode::SUCCESS)
}

/// Exit status after Ctrl+C, as for a program that SIGINT ends.
pub const EXIT_STOPPED: u8 = 130;

/// Delete the results of `steps`.
pub fn delete_results(env_info: &EnvInfo, db: &StateDb, steps: &[Step]) -> Result<()> {
    for step in steps {
        runner::reset_dataset(env_info, db, step.dataset, step.mode)?;
    }
    Ok(())
}

pub const NOTHING_TO_DELETE: &str = "There are no results to delete.\n";

pub fn run_reset(env_info: &EnvInfo, db: &StateDb, steps: &[Step], yes: bool) -> Result<()> {
    let mut found = Vec::new();
    let mut out = String::new();
    for &step in steps {
        let records = db.load_dataset_checkpoints(step.dataset, step.mode)?.len();
        let dir = dataset_work_dir(env_info, step.mode, step.dataset);
        if records > 0 || dir.exists() {
            let _ = writeln!(out, "  {} (progress of {})", dir.display(), count(records, "step"));
            found.push(step);
        }
    }
    if found.is_empty() {
        return print(NOTHING_TO_DELETE);
    }
    print(&format!("This deletes these results and their saved progress:\n{out}"))?;
    if !yes {
        if !io::stdin().is_terminal() {
            bail!("nothing was deleted. Add --yes to delete without a question.");
        }
        let answer = ask("Delete? [y/N] ")?;
        if !matches!(answer.to_ascii_lowercase().as_str(), "y" | "yes") {
            return print("Nothing was deleted.\n");
        }
    }
    delete_results(env_info, db, &found)?;
    print("Deleted. The next run computes these results again.\n")
}

// ---------------------------------------------------------------------------------------------
// License
// ---------------------------------------------------------------------------------------------

/// `refused` is the message about a configured key that Symbolica did not accept.
pub fn run_license(
    args: LicenseArgs,
    env_info: &mut EnvInfo,
    cfg: &mut ParallelConfig,
    db: &StateDb,
    refused: Option<&str>,
) -> Result<()> {
    if args.clear {
        return clear_key(env_info, cfg, db);
    }
    if let Some(key) = args.set {
        let key = if key == "-" {
            read_key()?
        } else {
            print_error(&wrap(
                "The key is now in the history of your shell. `autolala-ae license --set` without a key asks for it.",
                "",
                "",
            ));
            key
        };
        return save_key(&key, env_info, cfg, db);
    }
    let kind = if args.request_hobbyist {
        Some(LicenseRequestKind::Hobbyist)
    } else if args.request_trial {
        Some(LicenseRequestKind::Trial)
    } else if args.resend {
        Some(LicenseRequestKind::Resend)
    } else {
        None
    };
    if let Some(kind) = kind {
        return request_key(&LicenseRequest {
            kind,
            name: args.name.unwrap_or_default(),
            email: args.email.unwrap_or_default(),
            company: args.company.unwrap_or_default(),
        });
    }

    print(&license_status(env_info, cfg, refused)?)?;
    if io::stdin().is_terminal() && io::stdout().is_terminal() {
        license_menu(env_info, cfg, db)?;
    }
    Ok(())
}

fn license_status(
    env_info: &EnvInfo,
    cfg: &ParallelConfig,
    refused: Option<&str>,
) -> Result<String> {
    let steps = session::plan(Scope::Everything, &DatasetId::ALL);
    let nothing_done = StateDb::open_in_memory()?;
    let licensed = EnvInfo { symbolica_licensed: true, ..env_info.clone() };
    let jobs = crate::config::default_parallel_config(&licensed).analyzer_jobs;
    let time = |analyzer_jobs| -> Result<String> {
        let cfg = ParallelConfig { analyzer_jobs, ..cfg.clone() };
        let estimate = Estimator::default().estimate(&steps, env_info, &cfg, &nothing_done)?;
        Ok(approximate_duration(estimate.total_seconds()))
    };
    let mut out = String::from("Symbolica license (optional)\n\n");
    let text = format!(
        "You do not need a license: a run without it gives the same results. A license lets {jobs} derivations run at the same time instead of 1. On this machine, a complete run needs about {} without a license and about {} with a license.",
        time(1)?,
        time(jobs)?
    );
    let _ = writeln!(out, "{}\n", wrap(&text, "", ""));
    let state = match refused {
        Some(message) => message.to_string(),
        None if env_info.symbolica_licensed => {
            format!("Symbolica accepted your key. {} at the same time.", count(cfg.analyzer_jobs, "derivation"))
        }
        None => "You have no license.".to_string(),
    };
    let _ = writeln!(out, "{}", wrap(&state, "", ""));
    Ok(out)
}

fn license_menu(env_info: &mut EnvInfo, cfg: &mut ParallelConfig, db: &StateDb) -> Result<()> {
    print(
        "
  1  Request a free key for non-commercial use
  2  Request a free 30-day trial key
  3  Request your existing key again
  4  Enter a key
  5  Delete the saved key
",
    )?;
    loop {
        let kind = match ask("\nSelect 1 to 5, or press Enter to change nothing: ")?.as_str() {
            "" => return Ok(()),
            "1" => LicenseRequestKind::Hobbyist,
            "2" => LicenseRequestKind::Trial,
            "3" => LicenseRequestKind::Resend,
            "4" => return save_key(&read_key()?, env_info, cfg, db),
            "5" => return clear_key(env_info, cfg, db),
            _ => continue,
        };
        let field = |wanted: bool, question: &str| {
            if wanted { ask(question) } else { Ok(String::new()) }
        };
        let request = LicenseRequest {
            kind,
            name: field(kind.needs_name(), "Full name: ")?,
            email: ask("Email address: ")?,
            company: field(kind.needs_company(), "Organization: ")?,
        };
        let answer = ask("Send this information to symbolica.io? [y/N] ")?;
        if !matches!(answer.to_ascii_lowercase().as_str(), "y" | "yes") {
            return print("Nothing was sent.\n");
        }
        return request_key(&request);
    }
}

fn request_key(request: &LicenseRequest) -> Result<()> {
    license::validate_request(request).map_err(|reason| anyhow!("nothing was sent. {reason}"))?;
    license::submit_license_request(request)
        .map_err(|reason| anyhow!("symbolica.io did not accept the request: {reason}"))?;
    print(&format!(
        "symbolica.io sends the key to {}. Save it with `autolala-ae license --set`.\n",
        request.email.trim()
    ))
}

fn save_key(
    key: &str,
    env_info: &mut EnvInfo,
    cfg: &mut ParallelConfig,
    db: &StateDb,
) -> Result<()> {
    if key.trim().is_empty() {
        return print("No key was entered. Nothing changed.\n");
    }
    let jobs = license::apply_license_key(key, env_info, cfg, db)?;
    let path = env_info.work_dir.join(STATE_FILE);
    print(&format!(
        "Symbolica accepted the key. {} at the same time.\nThe key is in {}.\nDelete the key before you give this file to other persons.\n",
        count(jobs, "derivation"),
        path.display()
    ))
}

fn clear_key(env_info: &mut EnvInfo, cfg: &mut ParallelConfig, db: &StateDb) -> Result<()> {
    license::clear_license_key(env_info, cfg, db)?;
    print("The work directory has no saved key now.\n")?;
    if license::key_from_environment().is_some() {
        print("The variable SYMBOLICA_LICENSE still supplies a key.\n")?;
    }
    Ok(())
}

/// Read a key from standard input. On a terminal, the key does not show.
fn read_key() -> Result<String> {
    if !io::stdin().is_terminal() {
        let mut key = String::new();
        io::stdin().read_line(&mut key)?;
        return Ok(key);
    }
    print("License key (the input does not show): ")?;
    enable_raw_mode()?;
    let key = read_hidden_line();
    disable_raw_mode()?;
    print("\n")?;
    key
}

fn read_hidden_line() -> Result<String> {
    let mut line = String::new();
    loop {
        let Event::Key(key) = event::read()? else { continue };
        if key.kind != KeyEventKind::Press {
            continue;
        }
        match key.code {
            KeyCode::Enter => return Ok(line),
            KeyCode::Esc => return Ok(String::new()),
            KeyCode::Char(c) if key.modifiers.contains(KeyModifiers::CONTROL) => match c {
                // A pasted line can end with a line feed, which is Ctrl+J in this mode.
                'j' => return Ok(line),
                'c' | 'd' => return Ok(String::new()),
                _ => {}
            },
            KeyCode::Backspace => {
                line.pop();
            }
            KeyCode::Char(c) => line.push(c),
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use clap::CommandFactory;
    use clap::error::ErrorKind as ClapError;

    use super::*;

    fn parse(line: &str) -> Result<Cli, clap::Error> {
        Cli::try_parse_from(line.split(' '))
    }

    #[test]
    fn help_texts_fit_in_80_columns() {
        let mut cli = Cli::command();
        cli.build();
        for command in std::iter::once(&mut cli.clone()).chain(cli.get_subcommands_mut()) {
            let help = command.render_long_help().to_string();
            for line in help.lines() {
                assert!(line.width() <= OUTPUT_WIDTH, "{}: {line}", command.get_name());
            }
        }
    }

    #[test]
    fn datasets_have_short_names_and_suggestions() {
        let dataset = |line| match parse(line).unwrap().command {
            Some(Command::Run { dataset: Selection(datasets), .. }) => datasets,
            _ => panic!("{line}"),
        };
        assert_eq!(dataset("autolala-ae run"), DatasetId::ALL);
        assert_eq!(dataset("autolala-ae run all"), DatasetId::ALL);
        assert_eq!(dataset("autolala-ae run assoc"), [DatasetId::Associativity]);
        assert_eq!(dataset("autolala-ae run HwCounters"), [DatasetId::HwCounters]);

        let error = parse("autolala-ae run cots").unwrap_err();
        assert_eq!((error.kind(), error.exit_code()), (ClapError::InvalidValue, 2));
        assert!(error.to_string().contains("'cost'"));
    }

    #[test]
    fn global_options_work_before_and_after_the_command() {
        for line in ["autolala-ae --mode quick run", "autolala-ae run --mode QUICK"] {
            assert_eq!(parse(line).unwrap().scope(), Scope::Quick, "{line}");
        }
        assert_eq!(parse("autolala-ae run").unwrap().scope(), Scope::Everything);
    }

    #[test]
    fn a_license_command_has_one_action() {
        assert!(parse("autolala-ae license --set --clear").is_err());
        assert!(parse("autolala-ae license --request-hobbyist --name x").is_err());
        assert!(parse("autolala-ae license --email a@b.c").is_err());
        match parse("autolala-ae license --set").unwrap().command {
            Some(Command::License(args)) => assert_eq!(args.set.as_deref(), Some("-")),
            _ => panic!(),
        }
    }

    #[test]
    fn long_texts_wrap_and_long_words_stay_whole() {
        let text = wrap(&"word ".repeat(40), "Note: ", "  ");
        assert!(text.lines().all(|line| line.width() <= OUTPUT_WIDTH));
        assert!(text.lines().skip(1).all(|line| line.starts_with("  word")));
        let path = "/x".repeat(60);
        assert!(wrap(&format!("in {path}"), "", "").lines().any(|line| line == path));
    }

    #[test]
    fn program_output_becomes_plain_text() {
        assert_eq!(plain("\u{1b}[1;31merror\u{1b}[0m:\tbad\r\n"), "error: bad  ");
    }
}
