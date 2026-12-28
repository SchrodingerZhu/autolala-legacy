//! State of the screens, and the run that they control.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use std::{env, mem};

use anyhow::Result;
use crossterm::event::{
    Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers, MouseButton, MouseEvent, MouseEventKind,
};
use ratatui::Frame;
use ratatui::layout::{Constraint, Layout, Position};
use ratatui::text::Line;
use ratatui::widgets::Paragraph;

use super::Children;
use super::demo::{self, Demo};
use super::detail::{self, Detail};
use super::home::{self, Home};
use super::license::{self, License};
use super::options::{self, Options};
use super::widgets::{self, Click, Hint, Hits, hint, step_name};
use crate::cancel::CancelHandle;
use crate::cli;
use crate::config;
use crate::db::StateDb;
use crate::graphics::GraphicsEngine;
use crate::headless::approximate_duration;
use crate::report::{Item, Report};
use crate::session::{self, Estimate, Estimator, Scope, SessionEvent, Step};
use crate::types::{DatasetId, EnvInfo, GraphicsMode, LogLevel, ParallelConfig, WorkerEvent};

const SCOPE_KEY: &str = "scope";
const PICTURES_KEY: &str = "graphics_mode";
/// Least time between two estimates while a run is active.
const ESTIMATE_INTERVAL: Duration = Duration::from_secs(1);
/// Longest wait for the children when the program ends.
const SHUTDOWN_TIME: Duration = Duration::from_secs(3);
const MIN_WIDTH: u16 = 40;
const MIN_HEIGHT: u16 = 12;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Screen {
    Home,
    Detail,
    Options,
    License,
    Demo,
    Help,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Question {
    Stop,
    Quit,
    RunAgain,
    Delete(DatasetId),
}

impl Question {
    fn text(&self, app: &App) -> String {
        match self {
            Self::Stop => "Stop the run? The finished items are saved. You can continue later.".into(),
            Self::Quit => {
                "A run is active. Stop it and quit? The finished items are saved. The next start of the program can continue the run.".into()
            }
            Self::RunAgain => format!(
                "All results are complete. Delete them and run again? This takes about {}.",
                approximate_duration(app.selected_estimate().total_seconds())
            ),
            Self::Delete(dataset) => format!(
                "Delete all results of \"{}\", from the quick check and from the full run?",
                dataset.display_name()
            ),
        }
    }

    const fn answers(&self) -> [&'static str; 2] {
        match self {
            Self::Stop => ["Keep running", "Stop"],
            Self::Quit => ["Keep running", "Stop and quit"],
            Self::RunAgain => ["Keep the results", "Delete and run again"],
            Self::Delete(_) => ["Keep the results", "Delete"],
        }
    }
}

/// An active run.
pub struct Run {
    pub steps: Vec<Step>,
    pub current: usize,
    /// Stage and item that started last.
    pub activity: String,
    pub stopping: bool,
    /// Number of failures before the current step.
    failed_before_step: usize,
    stage_labels: HashMap<String, String>,
    /// The database changed after the last estimate.
    changed: bool,
    estimated: Instant,
    events: Receiver<SessionEvent>,
    cancel: CancelHandle,
    thread: JoinHandle<Vec<Step>>,
}

/// A new report and its page, if the page was written.
type ReportUpdate = (Box<Report>, Option<PathBuf>);

pub struct App {
    pub env: EnvInfo,
    /// Settings for the next run. They include the options of the command line.
    pub cfg: ParallelConfig,
    /// Settings that the user saved.
    saved: ParallelConfig,
    pub scope: Scope,
    pub pictures: GraphicsMode,
    pub graphics: GraphicsEngine,
    pub db: StateDb,
    pub db_path: PathBuf,
    pub report: Option<Report>,
    /// Page of the last written report.
    pub html: Option<PathBuf>,
    /// All steps in both modes.
    pub estimate: Estimate,
    /// The same with a Symbolica license, if there is none.
    pub licensed_estimate: Option<Estimate>,
    estimator: Estimator,
    pub run: Option<Run>,
    pub children: Children,
    /// Errors of the last run, newest first.
    pub failures: Vec<String>,
    /// Warnings of the program start or of the last run, newest first.
    pub warnings: Vec<String>,
    reports: (Sender<ReportUpdate>, Receiver<ReportUpdate>),
    pub screen: Screen,
    help_from: Screen,
    question: Option<(Question, usize)>,
    message: Option<String>,
    pub home: Home,
    pub detail: Detail,
    pub options: Options,
    pub license: License,
    pub demo: Demo,
    help: widgets::Scroll,
    hits: Hits,
    pub quit: bool,
    /// The terminal must be cleared, because an image can remain on it.
    pub clear: bool,
}

impl App {
    /// `scope` and `pictures` come from the command line. Without them, the saved choice counts.
    pub fn new(
        env: EnvInfo,
        cfg: ParallelConfig,
        db: StateDb,
        db_path: PathBuf,
        scope: Option<Scope>,
        pictures: GraphicsMode,
        warnings: Vec<String>,
    ) -> Self {
        let setting = |key| db.load_setting(key).ok().flatten();
        let scope = scope
            .or_else(|| setting(SCOPE_KEY).and_then(|v| scope_from_key(&v)))
            .unwrap_or_default();
        let pictures = match pictures {
            GraphicsMode::Auto => {
                setting(PICTURES_KEY).and_then(|v| v.parse().ok()).unwrap_or(GraphicsMode::Auto)
            }
            explicit => explicit,
        };
        // The caller already showed the message about unusable settings.
        let (saved, _) = config::load(&db, &env);
        let html = Some(session::report_dir(&env).join("index.html")).filter(|p| p.is_file());
        let mut app = Self {
            cfg,
            saved,
            scope,
            pictures,
            graphics: GraphicsEngine::detect(pictures, true),
            db,
            db_path,
            report: None,
            html,
            estimate: Estimate::default(),
            licensed_estimate: None,
            estimator: Estimator::default(),
            run: None,
            children: Children::default(),
            failures: Vec::new(),
            warnings,
            reports: mpsc::channel(),
            screen: Screen::Home,
            help_from: Screen::Home,
            question: None,
            message: None,
            home: Home::default(),
            detail: Detail::default(),
            options: Options::default(),
            license: License::default(),
            demo: Demo::default(),
            help: widgets::Scroll::default(),
            hits: Hits::new(),
            quit: false,
            clear: false,
            env,
        };
        app.refresh_estimate();
        app
    }

    pub fn say(&mut self, message: impl Into<String>) {
        self.message = Some(message.into());
    }

    pub fn open(&mut self, screen: Screen) {
        if screen == Screen::Help && self.screen != Screen::Help {
            self.help_from = self.screen;
        }
        self.screen = screen;
        self.clear = true;
    }

    pub fn ask(&mut self, question: Question) {
        self.question = Some((question, 0));
        self.clear = true;
    }

    /// Remove the images that the terminal shows, because the next ones can have a different size.
    pub fn clear_images(&mut self) {
        self.clear |= self.graphics.sends_images();
    }

    /// Open the report in the browser of this computer.
    fn open_report(&mut self) {
        let Some(html) = self.html.clone() else {
            self.say("There is no report yet. Start the run first.");
            return;
        };
        let path = html.display();
        let message = if self.env.in_container {
            format!("Open this file in a browser. On the host, it is in the directory that you mounted: {path}")
        } else if open_in_browser(&html) {
            format!("The browser opens the report. If it does not, open this file: {path}")
        } else {
            format!("This terminal has no browser. Copy the directory of this file to a computer with a browser: {path}")
        };
        self.say(message);
    }

    /// The item of the report that is selected on the first screen.
    pub fn selected_item(&self) -> Option<&Item> {
        self.report.as_ref()?.items.get(self.home.row.checked_sub(1)?)
    }

    // ------------------------------------------------------------------------------------------
    // Settings
    // ------------------------------------------------------------------------------------------

    fn save(&mut self, result: Result<()>) {
        if let Err(err) = result {
            self.say(format!("The setting is not saved: {err:#}"));
        } else if self.run.is_some() {
            self.say("The active run keeps its settings. The change applies to the next run.");
        }
    }

    /// Change a setting of the next run and save it, without the options of the command line.
    pub fn change(&mut self, change: impl Fn(&mut ParallelConfig)) {
        change(&mut self.cfg);
        change(&mut self.saved);
        let result = config::save(&self.db, &self.saved, &self.env);
        self.save(result);
        self.refresh_estimate();
    }

    pub fn set_scope(&mut self, scope: Scope) {
        self.scope = scope;
        let result = self.db.save_setting(SCOPE_KEY, scope_key(scope));
        self.save(result);
    }

    pub fn set_pictures(&mut self, mode: GraphicsMode) {
        self.pictures = mode;
        self.graphics.set_mode(mode);
        self.clear = true;
        if let Err(err) = self.db.save_setting(PICTURES_KEY, mode.as_str()) {
            self.say(format!("The setting is not saved: {err:#}"));
        }
    }

    /// Take over the settings of a license change. They are already saved.
    pub fn set_license(&mut self, env: EnvInfo, saved: ParallelConfig) {
        self.env = env;
        self.cfg.analyzer_jobs = saved.analyzer_jobs;
        self.saved = saved;
        self.refresh_estimate();
    }

    pub fn saved_settings(&self) -> &ParallelConfig {
        &self.saved
    }

    // ------------------------------------------------------------------------------------------
    // Run
    // ------------------------------------------------------------------------------------------

    /// Steps that the button on the first screen runs.
    pub fn selected_steps(&self) -> Vec<Step> {
        session::plan(self.scope, &DatasetId::ALL)
    }

    /// Estimate for the active run, or for the steps that the button runs.
    pub fn selected_estimate(&self) -> Estimate {
        match &self.run {
            Some(run) => self.estimate.only(&run.steps),
            None => self.estimate.only(&self.selected_steps()),
        }
    }

    pub fn refresh_estimate(&mut self) {
        let steps = session::plan(Scope::Everything, &DatasetId::ALL);
        match self.estimator.estimate(&steps, &self.env, &self.cfg, &self.db) {
            Ok(estimate) => self.estimate = estimate,
            Err(err) => self.say(format!("The state of the earlier runs is not readable: {err:#}")),
        }
        self.licensed_estimate = (!self.env.symbolica_licensed)
            .then(|| config::with_license(&self.env, &self.cfg))
            .and_then(|(env, cfg)| self.estimator.estimate(&steps, &env, &cfg, &self.db).ok());
    }

    /// Expected seconds until the active run ends. They decrease between two finished items, but
    /// an item that takes longer than expected does not use up the time of the later steps.
    pub fn seconds_left(&self) -> f64 {
        let estimate = self.selected_estimate();
        let Some(run) = &self.run else {
            return estimate.remaining_seconds();
        };
        let step = estimate.steps.get(run.current).map_or(0.0, |s| s.remaining_seconds);
        estimate.remaining_seconds() - run.estimated.elapsed().as_secs_f64().min(step)
    }

    pub fn start(&mut self, steps: Vec<Step>) {
        if self.run.is_some() {
            self.say("A run is active. It must end before another run can start.");
            return;
        }
        if self.demo.is_running() && !self.env.symbolica_licensed {
            self.say("The derivation example is active. Without a license, only one derivation can run. Stop the example first: press d, then Esc.");
            return;
        }
        let (tx, events) = mpsc::channel();
        let cancel = self.children.new_handle();
        let thread = thread::spawn({
            let (steps, env, cfg) = (steps.clone(), self.env.clone(), self.cfg.clone());
            let (db_path, cancel) = (self.db_path.clone(), cancel.clone());
            move || session::run(&steps, &env, &cfg, &db_path, &tx, &cancel)
        });
        self.failures.clear();
        self.warnings.clear();
        self.run = Some(Run {
            steps,
            current: 0,
            activity: String::new(),
            stopping: false,
            failed_before_step: 0,
            stage_labels: HashMap::new(),
            changed: false,
            estimated: Instant::now(),
            events,
            cancel,
            thread,
        });
        self.home = Home::default();
        self.open(Screen::Home);
    }

    fn stop(&mut self) {
        if let Some(run) = &mut self.run {
            run.stopping = true;
            run.cancel.cancel();
        }
    }

    /// Build the report in the background. `write` also updates its files.
    pub fn refresh_report(&self, write: bool) {
        let (env, tx) = (self.env.clone(), self.reports.0.clone());
        thread::spawn(move || {
            let report = Report::build(&env);
            let html = write.then(|| report.write(&session::report_dir(&env)));
            if let Some(Err(err)) = &html {
                tracing::error!("failed to write the report: {err:#}");
            }
            let _ = tx.send((Box::new(report), html.and_then(Result::ok)));
        });
    }

    fn show_report(&mut self, report: Report, html: Option<PathBuf>) {
        let first = self.report.replace(report).is_none();
        self.html = html.or(self.html.take());
        if first {
            home::show_results(self);
        }
    }

    /// Take over the results of the background threads.
    pub fn update(&mut self) {
        while let Ok((report, html)) = self.reports.1.try_recv() {
            self.show_report(*report, html);
        }
        license::update(self);
        self.demo.update();

        // The state is read before the events, so that no event of a finished thread is lost.
        let Some(finished) = self.run.as_ref().map(|r| r.thread.is_finished()) else {
            return;
        };
        while let Some(event) = self.run.as_ref().and_then(|r| r.events.try_recv().ok()) {
            self.on_session_event(event);
        }
        if finished {
            self.finish_run();
        } else if let Some(run) = &mut self.run
            && run.changed
            && run.estimated.elapsed() >= ESTIMATE_INTERVAL
        {
            run.changed = false;
            run.estimated = Instant::now();
            self.refresh_estimate();
        }
    }

    fn on_session_event(&mut self, event: SessionEvent) {
        let Some(run) = &mut self.run else { return };
        match event {
            SessionEvent::StepStarted { index, .. } => {
                run.current = index;
                run.activity.clear();
                run.failed_before_step = self.failures.len();
                run.changed = true;
            }
            SessionEvent::Worker { step, event } => match event {
                WorkerEvent::RunStarted { stages, .. } => {
                    run.stage_labels = stages.into_iter().map(|s| (s.stage_id, s.label)).collect();
                }
                WorkerEvent::ItemStarted { stage_id, item_key, completed, total, .. } => {
                    let label = run.stage_labels.get(&stage_id).unwrap_or(&stage_id);
                    run.activity = format!("{label}: {item_key} ({} of {total})", completed + 1);
                }
                WorkerEvent::ItemFinished { stage_id, item_key, ok, wall_secs, note, .. } => {
                    run.changed = true;
                    if !ok {
                        let reason = note.unwrap_or_else(|| "unknown error".to_string());
                        let stage = run.stage_labels.get(&stage_id).unwrap_or(&stage_id);
                        let failure = format!("{stage}: {item_key}: {reason}");
                        self.add_failure(failure);
                    } else if wall_secs > 0.0 {
                        self.estimator.observe(step, &stage_id, &item_key, wall_secs);
                    }
                }
                WorkerEvent::LogLine { level: LogLevel::Warn, text, .. } => {
                    self.warnings.insert(0, text);
                }
                _ => {}
            },
            SessionEvent::StepFinished { step, error, .. } => {
                if let Some(error) = error
                    && self.failures.len() == run.failed_before_step
                {
                    self.add_failure(format!("{}: {error}", step_name(step)));
                }
            }
            SessionEvent::PartialReport { report } => self.show_report(*report, None),
            SessionEvent::ReportUpdated { report, html } => self.show_report(*report, Some(html)),
            SessionEvent::Finished { .. } => {}
        }
    }

    fn add_failure(&mut self, failure: String) {
        tracing::error!("{failure}");
        self.failures.insert(0, failure);
    }

    fn finish_run(&mut self) {
        let Some(run) = self.run.take() else { return };
        if run.thread.join().is_err() {
            self.add_failure("The run ended with an internal error".to_string());
        }
        if run.stopping {
            self.say("The run is stopped. The finished items are saved.");
            self.refresh_report(true);
        } else if !self.failures.is_empty() {
            self.say("The run is finished, but some items failed. \"Continue\" repeats only these items.");
        } else {
            self.say("The run is finished.");
        }
        self.refresh_estimate();
        home::show_results(self);
    }

    /// Stop all children. Called after the terminal is restored.
    pub fn shutdown(&mut self) {
        self.stop();
        self.demo.stop();
        let deadline = Instant::now() + SHUTDOWN_TIME;
        let active = |app: &Self| {
            app.demo.is_running() || app.run.as_ref().is_some_and(|r| !r.thread.is_finished())
        };
        while active(self) && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(10));
            self.demo.update();
        }
        if let Some(run) = &self.run {
            run.cancel.force_kill_all();
        }
    }

    // ------------------------------------------------------------------------------------------
    // Input
    // ------------------------------------------------------------------------------------------

    pub fn on_event(&mut self, event: Event) {
        match event {
            Event::Key(key) if key.kind != KeyEventKind::Release => self.on_key(key),
            Event::Mouse(mouse) => self.on_mouse(mouse),
            Event::Resize(..) => self.clear = true,
            _ => {}
        }
    }

    fn on_mouse(&mut self, mouse: MouseEvent) {
        let position = Position::new(mouse.column, mouse.row);
        match mouse.kind {
            MouseEventKind::Down(MouseButton::Left) => {
                let hit = self.hits.iter().rev().find(|(area, _)| area.contains(position));
                match hit.map(|(_, click)| *click) {
                    Some(Click::Key(key)) => self.on_key(key),
                    Some(Click::Row(row)) => self.on_row(row),
                    None => {}
                }
            }
            MouseEventKind::ScrollUp if self.question.is_none() => self.scroll(-3),
            MouseEventKind::ScrollDown if self.question.is_none() => self.scroll(3),
            _ => {}
        }
    }

    /// The first click on a row selects it, and the second one opens it.
    fn on_row(&mut self, row: usize) {
        let selected = match self.screen {
            Screen::Home => {
                let open = row == 0 || self.home.row == row;
                home::select(self, row);
                if open {
                    self.on_key(KeyCode::Enter.into());
                }
                return;
            }
            Screen::Options => &mut self.options.row,
            Screen::License => self.license.focus(),
            Screen::Demo => &mut self.demo.row,
            Screen::Detail | Screen::Help => return,
        };
        if mem::replace(selected, row) == row {
            self.on_key(KeyCode::Enter.into());
        }
    }

    fn scroll(&mut self, lines: isize) {
        match self.screen {
            Screen::Home if self.home.row == 0 => self.home.scroll.by(lines),
            Screen::Home => self.detail.scroll.by(lines),
            Screen::Detail => self.detail.scroll.by(lines),
            Screen::Options => self.options.scroll.by(lines),
            Screen::Demo => self.demo.scroll.by(lines),
            Screen::Help => self.help.by(lines),
            Screen::License => {}
        }
    }

    fn request_quit(&mut self) {
        if self.run.is_none() || matches!(self.question, Some((Question::Quit, _))) {
            self.quit = true;
        } else {
            self.ask(Question::Quit);
        }
    }

    pub fn on_key(&mut self, key: KeyEvent) {
        if key.modifiers.contains(KeyModifiers::CONTROL) {
            if key.code == KeyCode::Char('c') {
                self.request_quit();
            }
            return;
        }
        self.message = None;
        if self.question.is_some() {
            self.answer(key.code);
            return;
        }
        if self.screen == Screen::License && license::on_key(self, key.code) {
            return;
        }
        match key.code {
            KeyCode::Char('q') => self.request_quit(),
            KeyCode::Char('?') => self.open(Screen::Help),
            KeyCode::Char('o') => self.open(Screen::Options),
            KeyCode::Char('d') => self.open(Screen::Demo),
            KeyCode::Char('l') if self.screen != Screen::License => license::open(self),
            KeyCode::Char('b') => self.open_report(),
            code => match self.screen {
                Screen::Home => home::on_key(self, code),
                Screen::Detail => detail::on_key(self, code),
                Screen::Options => options::on_key(self, code),
                Screen::Demo => demo::on_key(self, code),
                Screen::Help if code == KeyCode::Esc => self.open(self.help_from),
                Screen::Help => scroll_key(&mut self.help, code),
                Screen::License => {}
            },
        }
    }

    fn answer(&mut self, code: KeyCode) {
        let Some((question, selected)) = &mut self.question else { return };
        let yes = match code {
            KeyCode::Left | KeyCode::Right | KeyCode::Up | KeyCode::Down | KeyCode::Tab => {
                *selected = 1 - *selected;
                return;
            }
            KeyCode::Enter => *selected == 1,
            KeyCode::Char('y') => true,
            KeyCode::Char('n') | KeyCode::Esc => false,
            _ => return,
        };
        let question = question.clone();
        self.question = None;
        self.clear = true;
        if !yes {
            return;
        }
        match question {
            Question::Stop => self.stop(),
            Question::Quit => self.quit = true,
            Question::RunAgain => {
                let steps = self.selected_steps();
                match cli::delete_results(&self.env, &self.db, &steps) {
                    Ok(()) => self.start(steps),
                    Err(err) => self.say(format!("{err:#}")),
                }
                self.refresh_estimate();
            }
            Question::Delete(dataset) => {
                match cli::delete_results(&self.env, &self.db, &session::plan(Scope::Everything, &[dataset])) {
                    Ok(()) => self
                        .say(format!("The results of \"{}\" are deleted.", dataset.display_name())),
                    Err(err) => self.say(format!("{err:#}")),
                }
                self.refresh_estimate();
                self.refresh_report(true);
            }
        }
    }

    // ------------------------------------------------------------------------------------------
    // Drawing
    // ------------------------------------------------------------------------------------------

    pub fn draw(&mut self, frame: &mut Frame) {
        self.hits.clear();
        let area = frame.area();
        if area.width < MIN_WIDTH || area.height < MIN_HEIGHT {
            let text =
                "Make the window larger. The best size is 80 columns and 24 rows or more. q: quit";
            frame.render_widget(Paragraph::new(widgets::paragraph(text, area.width.into())), area);
            self.graphics.adapt(frame.buffer_mut());
            return;
        }
        let message: Vec<Line> = self
            .message
            .iter()
            .flat_map(|m| widgets::wrap(m, area.width.into()))
            .map(|l| Line::from(l).style(ratatui::style::Modifier::BOLD))
            .collect();
        let [body, message_area, foot] = Layout::vertical([
            Constraint::Fill(1),
            Constraint::Length(message.len().min(4) as u16),
            Constraint::Length(1),
        ])
        .areas(area);

        let mut hits = Hits::new();
        let hints = match self.screen {
            Screen::Home => home::draw(self, frame, body, &mut hits),
            Screen::Detail => detail::draw_screen(self, frame, body),
            Screen::Options => options::draw(self, frame, body, &mut hits),
            Screen::License => license::draw(self, frame, body, &mut hits),
            Screen::Demo => demo::draw(self, frame, body, &mut hits),
            Screen::Help => {
                let mut lines = widgets::paragraph(HELP, body.width.into());
                lines.push(Line::default());
                lines.extend(home::legend(body.width.into()));
                widgets::panel(frame, body, "Help".into(), &lines, &mut self.help);
                vec![hint("Esc", "Back", KeyCode::Esc)]
            }
        };
        frame.render_widget(Paragraph::new(message), message_area);

        if let Some((question, selected)) = &self.question {
            // Only the answers react to the mouse.
            hits.clear();
            let [no, yes] = question.answers();
            let answers = [(no, KeyCode::Char('n')), (yes, KeyCode::Char('y'))];
            widgets::popup(frame, &question.text(self), answers, *selected, &mut hits);
            const ANSWER: [Hint; 3] = [
                hint("Left/Right", "Select", KeyCode::Right),
                hint("Enter", "Confirm", KeyCode::Enter),
                hint("Esc", "Cancel", KeyCode::Esc),
            ];
            widgets::footer(frame, foot, &ANSWER, &[], &mut hits);
        } else {
            const FIXED: [Hint; 2] =
                [hint("?", "Help", KeyCode::Char('?')), hint("q", "Quit", KeyCode::Char('q'))];
            const QUIT: [Hint; 1] = [Hint {
                key: "Ctrl+C",
                action: "Quit",
                event: KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL),
            }];
            let typing = self.screen == Screen::License && self.license.is_typing();
            let fixed: &[Hint] = if typing { &QUIT } else { &FIXED };
            widgets::footer(frame, foot, &hints, fixed, &mut hits);
        }
        self.hits = hits;
        self.graphics.adapt(frame.buffer_mut());
    }
}

/// Start the program that opens files on this desktop. It returns false when there is no desktop.
fn open_in_browser(html: &Path) -> bool {
    let program = if cfg!(target_os = "macos") {
        "open"
    } else if ["DISPLAY", "WAYLAND_DISPLAY"].iter().any(|name| env::var_os(name).is_some()) {
        "xdg-open"
    } else {
        return false;
    };
    let child = Command::new(program)
        .arg(html)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();
    match child {
        Ok(mut child) => {
            thread::spawn(move || child.wait());
            true
        }
        Err(_) => false,
    }
}

/// Up, Down and the page keys for a screen that contains only text.
pub fn scroll_key(scroll: &mut widgets::Scroll, code: KeyCode) {
    match code {
        KeyCode::Up => scroll.by(-1),
        KeyCode::Down => scroll.by(1),
        _ => scroll.on_key(code),
    }
}

const fn scope_key(scope: Scope) -> &'static str {
    match scope {
        Scope::Everything => "everything",
        Scope::Quick => "quick",
        Scope::Full => "full",
    }
}

fn scope_from_key(key: &str) -> Option<Scope> {
    Scope::ALL.into_iter().find(|s| scope_key(*s) == key)
}

const HELP: &str = "\
Press Enter on the first screen. The program runs all experiments and compares the results with \
the paper. You do not need the other screens for this.

First screen
  Enter          Start, stop or continue the run
  Up, Down       Select a table or figure of the paper. The figure of the paper and the figure \
of this run appear next to the list.
  Left, Right    Change between the figures and the numbers
  PgUp, PgDn     Scroll the text
  Enter          On a table or figure: use the full screen. Esc goes back.

All screens
  b              Open the report with all figures in the browser
  o              Options. A normal run does not need them.
  d              Derivation example: the analysis of one small program, step by step
  l              Symbolica license (optional): request a key or enter a key
  Esc            Go back
  ?              This help
  q, Ctrl+C      Quit. A run is saved, and the next start can continue it.

The mouse works for the button, the lists and the keys in the last line. To select text with the \
mouse, hold Shift.

Without this screen: `autolala-ae run` runs everything, and `autolala-ae report` shows the results.";
