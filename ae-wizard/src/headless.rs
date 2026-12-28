//! `autolala-ae run` and `autolala-ae report`: the one-command run without the interactive screens.

use std::fmt::Write as _;
use std::io::{self, IsTerminal, Write as _};
use std::path::Path;
use std::process::ExitCode;
use std::sync::mpsc::{self, RecvTimeoutError};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::Result;
use indicatif::{ProgressBar, ProgressDrawTarget, ProgressStyle};
use unicode_width::UnicodeWidthStr;

use crate::cancel::{CancelHandle, cancel_on_signals};
use crate::cli::{EXIT_STOPPED, count, delete_results, plain, print, print_error, shorten, wrap};
use crate::config::with_license;
use crate::db::StateDb;
use crate::env::{check_tools, run_warnings};
use crate::report::{Report, Status, Table, cell_text};
use crate::session::{self, Estimate, Estimator, Scope, SessionEvent, Step};
use crate::types::{DatasetId, EnvInfo, LogLevel, ParallelConfig, RunMode, WorkerEvent};

/// Longest silence in a log file.
const LOG_INTERVAL: Duration = Duration::from_secs(60);
const SCREEN_INTERVAL: Duration = Duration::from_secs(1);
/// Failures of one dataset that are shown in full. The others usually have the same reason.
const SHOWN_FAILURES: usize = 3;
const INDENT: &str = "        ";

/// `45 s`, `12 min` or `1 h 50 min`.
pub fn approximate_duration(seconds: f64) -> String {
    let minutes = (seconds / 60.0).round() as u64;
    match minutes {
        _ if seconds < 90.0 => format!("{:.0} s", seconds.max(1.0)),
        0..60 => format!("{minutes} min"),
        _ => format!("{} h {:02} min", minutes / 60, minutes % 60),
    }
}

fn plan_text(
    env: &EnvInfo,
    cfg: &ParallelConfig,
    estimate: &Estimate,
    licensed: Option<&Estimate>,
    scope: Scope,
) -> String {
    let mut out = String::from("AutoLALA artifact: run the experiments and compare them with the paper\n\n");
    let machine = format!("{} ({} hardware threads)", env.cpu_model, env.logical_cores);
    let _ = writeln!(out, "Machine  {machine}");
    let _ = writeln!(out, "Results  {}", env.work_dir.display());
    let all = approximate_duration(estimate.remaining_seconds());
    let time = if estimate.remaining_seconds() == 0.0 {
        "all steps are complete".to_string()
    } else if scope == Scope::Everything {
        let first = approximate_duration(estimate.first_results_seconds());
        format!("first results in about {first}, all results in about {all}")
    } else {
        format!("about {all}")
    };
    let _ = writeln!(out, "Time     {time}\n");
    for (i, s) in estimate.steps.iter().enumerate() {
        let time = if s.done_items == s.total_items {
            "complete".to_string()
        } else {
            format!("about {}", approximate_duration(s.remaining_seconds))
        };
        let _ = writeln!(
            out,
            "  {:>2}  {:<6} {:<14} {:<27} {time}",
            i + 1,
            s.step.mode.as_str(),
            s.step.dataset.as_str(),
            s.step.dataset.display_name()
        );
    }
    out.push('\n');
    if let Some(licensed) = licensed.filter(|e| e.remaining_seconds() > 0.0) {
        let time = approximate_duration(licensed.remaining_seconds());
        let text = format!(
            "With a free Symbolica license (optional), the run needs about {time}. To request or enter a key, stop the run and use `autolala-ae license`."
        );
        let _ = writeln!(out, "{}\n", wrap(&text, "", ""));
    }
    let open: Vec<Step> =
        estimate.steps.iter().filter(|s| s.done_items < s.total_items).map(|s| s.step).collect();
    for warning in run_warnings(env, cfg, &open) {
        let _ = writeln!(out, "{}\n", wrap(&warning, "Warning: ", "  "));
    }
    out.push_str("Ctrl+C stops the run. The same command continues it.\n\n");
    out
}

/// Where the progress goes: a line that changes on a terminal, plain lines everywhere else.
struct Console<'a> {
    bar: Option<ProgressBar>,
    cancel: &'a CancelHandle,
    last_line: Instant,
}

impl<'a> Console<'a> {
    fn new(cancel: &'a CancelHandle) -> Self {
        let can_move_cursor = std::env::var("TERM").is_ok_and(|t| !t.is_empty() && t != "dumb");
        let bar = (io::stdout().is_terminal() && can_move_cursor).then(|| {
            let style = ProgressStyle::with_template("[{bar:20}] {percent:>3}%  {wide_msg}")
                .expect("valid progress template")
                .progress_chars("#>-");
            ProgressBar::with_draw_target(Some(1000), ProgressDrawTarget::stdout()).with_style(style)
        });
        Self { bar, cancel, last_line: Instant::now() }
    }

    fn say(&mut self, line: &str) {
        match &self.bar {
            Some(bar) => bar.println(line),
            None => {
                self.last_line = Instant::now();
                if writeln!(io::stdout(), "{line}").is_err() && !self.cancel.is_canceled() {
                    // The reader is gone, as with `| head`.
                    self.cancel.cancel();
                    print_error("The run stops, because its output is closed.");
                }
            }
        }
    }

    fn progress(&mut self, fraction: f64, message: &str) {
        match &self.bar {
            Some(bar) => {
                bar.set_position((1000.0 * fraction) as u64);
                bar.set_message(message.to_string());
            }
            None if self.last_line.elapsed() >= LOG_INTERVAL => {
                self.say(&format!("{INDENT}{:.0}%  {message}", (100.0 * fraction).floor()));
            }
            None => {}
        }
    }
}

struct Failure {
    step: Step,
    /// Stage and item, or empty when the dataset failed as a whole.
    item: String,
    reason: String,
}

/// Turns the events of a session into text.
struct Progress<'a> {
    console: Console<'a>,
    steps: &'a [Step],
    estimator: Estimator,
    estimate: Estimate,
    index: usize,
    started: Instant,
    /// Items of the current dataset that ran, in contrast to those from a checkpoint.
    executed: usize,
    running: Vec<(String, Instant)>,
    failures: Vec<Failure>,
}

impl Progress<'_> {
    fn step(&self) -> Step {
        self.steps[self.index]
    }

    fn failed_items(&self) -> usize {
        self.failures.iter().filter(|f| f.step == self.step()).count()
    }

    fn say(&mut self, text: &str, first: &str) {
        self.console.say(&wrap(&plain(text), &format!("{INDENT}{first}"), &format!("{INDENT}  ")));
    }

    fn handle(&mut self, event: SessionEvent, estimate: impl Fn(&Estimator) -> Result<Estimate>) {
        match event {
            SessionEvent::StepStarted { index, step } => {
                self.index = index;
                self.started = Instant::now();
                self.executed = 0;
                self.running.clear();
                self.console.say(&format!(
                    "[{:>2}/{}] {} {}: {}",
                    index + 1,
                    self.steps.len(),
                    step.mode,
                    step.dataset,
                    step.dataset.display_name()
                ));
            }
            SessionEvent::Worker { event, .. } => self.handle_worker(event, estimate),
            SessionEvent::StepFinished { step, error, .. } => {
                let time = approximate_duration(self.started.elapsed().as_secs_f64());
                let failed = self.failed_items();
                match error {
                    None if self.executed == 0 => self.say("complete, nothing to do", ""),
                    None => self.say(&format!("done in {time}"), ""),
                    Some(_) if failed > 0 => {
                        self.say(&format!("{} failed in {time}", count(failed, "step")), "");
                    }
                    Some(reason) => {
                        self.say(&reason, "FAILED: ");
                        self.failures.push(Failure { step, item: String::new(), reason });
                    }
                }
            }
            SessionEvent::ReportUpdated { report, .. } => {
                let dataset = self.step().dataset;
                for line in results_by_status(&report, dataset) {
                    self.say(&line, "");
                }
            }
            SessionEvent::PartialReport { .. } | SessionEvent::Finished { .. } => {}
        }
    }

    fn handle_worker(
        &mut self,
        event: WorkerEvent,
        estimate: impl Fn(&Estimator) -> Result<Estimate>,
    ) {
        match event {
            WorkerEvent::ItemStarted { stage_id, item_key, .. } => {
                self.running.push((format!("{stage_id} {item_key}"), Instant::now()));
            }
            WorkerEvent::ItemFinished { stage_id, item_key, ok, wall_secs, note, .. } => {
                let item = format!("{stage_id} {item_key}");
                self.running.retain(|(running, _)| *running != item);
                if wall_secs > 0.0 {
                    self.executed += 1;
                    self.estimator.observe(self.step(), &stage_id, &item_key, wall_secs);
                }
                if !ok {
                    let reason = note.unwrap_or_default();
                    if self.failed_items() < SHOWN_FAILURES {
                        self.say(&format!("{item}: {}", shorten(&reason, 800)), "FAILED: ");
                    }
                    self.failures.push(Failure { step: self.step(), item, reason });
                }
                if let Ok(new) = estimate(&self.estimator) {
                    self.estimate = new;
                }
            }
            WorkerEvent::LogLine { level: LogLevel::Warn, text, .. } => {
                self.say(&text, "Warning: ");
            }
            // The runner logs an error only for a failed item, which `ItemFinished` reports.
            _ => {}
        }
    }

    fn refresh(&mut self) {
        let left = self.estimate.remaining_seconds();
        let mut message = if left > 0.0 {
            format!("about {} left", approximate_duration(left))
        } else {
            "almost complete".to_string()
        };
        if let Some((oldest, started)) = self.running.first() {
            let seconds = started.elapsed().as_secs();
            let _ = write!(message, ", {oldest} ({}:{:02}", seconds / 60, seconds % 60);
            if self.running.len() > 1 {
                let _ = write!(message, ", {} more", self.running.len() - 1);
            }
            message.push(')');
        }
        self.console.progress(self.estimate.progress(), &message);
    }
}

/// Run `datasets` in `scope`, print the progress, and write the report.
pub fn run(
    env: &EnvInfo,
    cfg: &ParallelConfig,
    db_path: &Path,
    scope: Scope,
    datasets: &[DatasetId],
    reset: bool,
) -> Result<ExitCode> {
    check_tools(env, datasets)?;
    let steps = session::plan(scope, datasets);
    let db = StateDb::open(db_path)?;
    if reset {
        delete_results(env, &db, &steps)?;
    }
    let estimate = |estimator: &Estimator| estimator.estimate(&steps, env, cfg, &db);
    let estimator = Estimator::default();
    let first_estimate = estimate(&estimator)?;
    let licensed = (!env.symbolica_licensed)
        .then(|| with_license(env, cfg))
        .map(|(env, cfg)| estimator.estimate(&steps, &env, &cfg, &db))
        .transpose()?;
    print(&plan_text(env, cfg, &first_estimate, licensed.as_ref(), scope))?;

    let cancel = CancelHandle::new();
    cancel_on_signals(&cancel)?;
    let mut progress = Progress {
        console: Console::new(&cancel),
        steps: &steps,
        estimator,
        estimate: first_estimate,
        index: 0,
        started: Instant::now(),
        executed: 0,
        running: Vec::new(),
        failures: Vec::new(),
    };
    let (tx, rx) = mpsc::channel();
    let failed = thread::scope(|scope| {
        let (steps, cancel) = (&steps, &cancel);
        // The channel closes when the worker drops its sender.
        let worker = scope.spawn(move || session::run(steps, env, cfg, db_path, &tx, cancel));
        loop {
            match rx.recv_timeout(SCREEN_INTERVAL) {
                Ok(event) => progress.handle(event, estimate),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => break,
            }
            progress.refresh();
        }
        worker.join().expect("session thread panicked")
    });
    if let Some(bar) = &progress.console.bar {
        bar.finish_and_clear();
    }

    if cancel.is_canceled() {
        let estimate = estimate(&progress.estimator)?;
        let done: usize = estimate.steps.iter().map(|s| s.done_items).sum();
        let total: usize = estimate.steps.iter().map(|s| s.total_items).sum();
        let how = if reset { "The same command without --reset" } else { "The same command" };
        print(&format!(
            "\nStopped. {done} of {total} steps are complete and saved.\n{how} continues the run.\n"
        ))?;
        return Ok(ExitCode::from(EXIT_STOPPED));
    }

    let report = Report::build(env);
    let html = report.write(&session::report_dir(env))?;
    print(&format!("\n{}{}", summary_text(&report), report_path_text(env, &html)))?;
    if failed.is_empty() {
        return Ok(ExitCode::SUCCESS);
    }
    print(&failures_text(&failed, &progress.failures))?;
    Ok(ExitCode::FAILURE)
}

fn failures_text(failed: &[Step], failures: &[Failure]) -> String {
    let mut out = String::from("\nNot everything ran:\n");
    for step in failed {
        let items: Vec<&Failure> = failures.iter().filter(|f| f.step == *step).collect();
        let _ = writeln!(out, "  {} {}", step.mode, step.dataset);
        if let Some(first) = items.first() {
            let name = if first.item.is_empty() { String::new() } else { format!("{}: ", first.item) };
            let text = format!("{name}{}", shorten(&plain(&first.reason), 240));
            let _ = writeln!(out, "{}", wrap(&text, "    ", "    "));
        }
        if items.len() > 1 {
            let _ = writeln!(out, "    {} more failed.", items.len() - 1);
        }
    }
    let advice = "Run the same command again. It repeats only the steps that failed. If they fail again, `autolala-ae env` shows missing tools, free memory and free disk space.";
    let _ = writeln!(out, "\n{}", wrap(advice, "", ""));
    out
}

/// Print the comparison of the outputs on disk with the paper. The values of `details` are printed
/// in full. The exit status is 1 when there are no outputs.
pub fn report(env: &EnvInfo, details: &[DatasetId]) -> Result<ExitCode> {
    let report = Report::build(env);
    if report.items.iter().all(|item| item.mode.is_none()) {
        let text = format!(
            "{} has no results yet. Start with `autolala-ae run`.",
            env.work_dir.display()
        );
        print_error(&wrap(&text, "", ""));
        return Ok(ExitCode::FAILURE);
    }
    let html = report.write(&session::report_dir(env))?;
    let mut out = summary_text(&report);
    for item in report.items.iter().filter(|i| details.contains(&i.dataset)) {
        let _ = writeln!(out, "\n{}: {}", item.name, item.title);
        let result = format!("{}. {}", item.status.label(), item.coverage);
        let _ = writeln!(out, "{}", wrap(&result, "  ", "  "));
        let _ = writeln!(out, "{}", wrap(&item.explanation, "  ", "  "));
        for table in &item.tables {
            out.push_str(&table_text(table));
        }
    }
    out.push_str(&report_path_text(env, &html));
    print(&out)?;
    Ok(ExitCode::SUCCESS)
}

/// The path is on a line of its own, so that it can be copied.
fn report_path_text(env: &EnvInfo, html: &Path) -> String {
    let place = if env.in_container {
        " (in the container; on the host, look in the directory\nthat you mounted)"
    } else {
        ""
    };
    format!(
        "\nThe report shows the figures of the paper next to the figures of this run. Open it\nin a browser and make your own decision{place}:\n{}\n",
        html.display()
    )
}

/// The rows of `table`. When the columns do not fit next to each other, they follow in groups.
fn table_text(table: &Table) -> String {
    let title = format!("{}{} (this run / paper)", table.title, table.unit.suffix());
    let mut out = format!("\n{}\n", wrap(&title, "  ", "  "));
    let rows: Vec<Vec<String>> = table
        .rows
        .iter()
        .map(|row| row.cells.iter().map(|cell| cell_text(cell, table.unit)).collect())
        .collect();
    let label_width = table.rows.iter().map(|row| row.label.width()).max().unwrap_or(0) + 4;
    let widths: Vec<usize> = table
        .columns
        .iter()
        .enumerate()
        .map(|(i, name)| {
            let cells = rows.iter().filter_map(|row| row.get(i)).map(|cell| cell.width());
            cells.chain([name.width()]).max().unwrap_or(0) + 2
        })
        .collect();
    let mut start = 0;
    while start < widths.len() {
        let mut width = label_width + widths[start];
        let mut end = start + 1;
        while end < widths.len() && width + widths[end] <= 80 {
            width += widths[end];
            end += 1;
        }
        let line = |label: &str, cells: &[String]| {
            let mut line = format!("{:<label_width$}", format!("    {label}"));
            for (cell, width) in cells[start..end].iter().zip(&widths[start..end]) {
                let _ = write!(line, "{cell:>width$}");
            }
            line
        };
        let _ = writeln!(out, "{}", line("", &table.columns));
        for (row, cells) in table.rows.iter().zip(&rows) {
            let _ = writeln!(out, "{}", line(&row.label, cells));
        }
        start = end;
        if start < widths.len() {
            out.push('\n');
        }
    }
    out
}

/// One line for each table and figure, and the meaning of each result that is not a match.
fn summary_text(report: &Report) -> String {
    let mut out = String::new();
    for item in &report.items {
        let _ = writeln!(out, "{:<17}{:<13}{}", item.name, item.status.label(), item.title);
    }
    let _ = writeln!(out, "\n{}", wrap(&report.headline(), "", ""));
    for status in [
        Status::Differs,
        Status::Incomplete,
        Status::NotRun,
        Status::OtherProcessor,
        Status::Timing,
        Status::AuthorData,
    ] {
        if report.count(status) > 0 {
            let first = format!("{:<13}", status.label());
            let _ = writeln!(out, "{}", wrap(status.meaning(), &first, &" ".repeat(13)));
        }
    }
    if report.count(Status::Differs) > 0 {
        let text = "`autolala-ae report --details` prints all values. A * marks each value that differs.";
        let _ = writeln!(out, "{}", wrap(text, &" ".repeat(13), &" ".repeat(13)));
    }
    if report.items.iter().any(|item| item.mode == Some(RunMode::Quick)) {
        let text = "Some of these results come from the quick check, which covers a part of the paper's data. `autolala-ae --mode full run` computes all of them.";
        let _ = writeln!(out, "\n{}", wrap(text, "", ""));
    }
    out
}

/// The items of `dataset`, such as `AGREES: Figure 8, Table 5`.
fn results_by_status(report: &Report, dataset: DatasetId) -> Vec<String> {
    let mut groups: Vec<(Status, Vec<&str>)> = Vec::new();
    for item in report.items.iter().filter(|item| item.dataset == dataset) {
        match groups.iter_mut().find(|(status, _)| *status == item.status) {
            Some((_, names)) => names.push(item.name),
            None => groups.push((item.status, vec![item.name])),
        }
    }
    groups
        .into_iter()
        .map(|(status, names)| format!("{}: {}", status.label(), names.join(", ")))
        .collect()
}
