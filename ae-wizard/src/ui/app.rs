use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime};

use chrono::Local;
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers, MouseButton, MouseEvent, MouseEventKind};
use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::symbols;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Paragraph};

use crate::cancel::{CancelHandle, is_canceled_error};
use crate::cli::format_duration;
use crate::config;
use crate::datasets;
use crate::db::StateDb;
use crate::demo;
use crate::graphics::{GraphicsEngine, LoadedPlot};
use crate::types::{
    CurveSeries, DatasetId, DatasetOverview, DerivationWalkthrough, EnvInfo, GraphicsMode,
    LogLevel, MetricComparison, MetricVerdict, ParallelConfig, PlotArtifact, RunMode, StageStatus,
    WorkerEvent,
};
use crate::ui::env_view::ENV_MENU_ITEMS;
use crate::ui::menu::{ActiveMenu, HitTarget, LicenseJob, ScrollZone, SymbolicaMenu};
use crate::ui::{dashboard, demo_view, env_view, metrics, plots};

const ASCII_BORDER_SET: symbols::border::Set = symbols::border::Set {
    top_left: "+",
    top_right: "+",
    bottom_left: "+",
    bottom_right: "+",
    vertical_left: "|",
    vertical_right: "|",
    horizontal_top: "-",
    horizontal_bottom: "-",
};

pub(crate) const ASSOC_CHOICES: [usize; 5] = [1, 4, 8, 12, 16];
pub(crate) const BLOCK_SIZE_CHOICES: [usize; 3] = [4, 8, 16];
const MAX_LOG_LINES: usize = 500;
const TOAST_DURATION: Duration = Duration::from_secs(4);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tab {
    Dashboard,
    Metrics,
    Plots,
    Demo,
    Env,
}

impl Tab {
    pub const ALL: [Tab; 5] = [
        Self::Dashboard,
        Self::Metrics,
        Self::Plots,
        Self::Demo,
        Self::Env,
    ];

    pub const fn title(self) -> &'static str {
        match self {
            Self::Dashboard => "Wizard",
            Self::Metrics => "Metrics",
            Self::Plots => "Plots",
            Self::Demo => "Derivation Demo",
            Self::Env => "Settings",
        }
    }

    pub const fn next(self) -> Self {
        match self {
            Self::Dashboard => Self::Metrics,
            Self::Metrics => Self::Plots,
            Self::Plots => Self::Demo,
            Self::Demo => Self::Env,
            Self::Env => Self::Dashboard,
        }
    }

    pub const fn prev(self) -> Self {
        match self {
            Self::Dashboard => Self::Env,
            Self::Metrics => Self::Dashboard,
            Self::Plots => Self::Metrics,
            Self::Demo => Self::Plots,
            Self::Env => Self::Demo,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlotViewMode {
    ReproducedPng,
    ReferencePng,
    LiveCurves,
}

impl PlotViewMode {
    pub const fn next(self) -> Self {
        match self {
            Self::ReproducedPng => Self::LiveCurves,
            Self::LiveCurves => Self::ReferencePng,
            Self::ReferencePng => Self::ReproducedPng,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::ReproducedPng => "Reproduced PNG",
            Self::ReferencePng => "Paper Reference PNG",
            Self::LiveCurves => "Live Vector Curves",
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct LogEntry {
    pub timestamp: String,
    pub dataset: Option<DatasetId>,
    pub level: LogLevel,
    pub text: String,
}

pub(crate) struct ActiveRun {
    pub dataset: DatasetId,
    pub cancel: CancelHandle,
    pub cancelling: bool,
    pub rx: Receiver<WorkerEvent>,
    pub handle: Option<JoinHandle<()>>,
    pub started_at: Instant,
}

pub(crate) struct DemoJob {
    pub kernel: String,
    pub cancel: CancelHandle,
    pub rx: Receiver<Result<DerivationWalkthrough, String>>,
    pub started_at: Instant,
}

pub(crate) struct CachedPlot {
    pub path: PathBuf,
    pub mode: GraphicsMode,
    pub mtime: Option<SystemTime>,
    pub loaded: LoadedPlot,
}

pub struct App {
    pub(crate) env_info: EnvInfo,
    pub(crate) parallel_cfg: ParallelConfig,
    pub(crate) db: StateDb,
    pub(crate) db_path: PathBuf,
    pub(crate) graphics: GraphicsEngine,
    pub(crate) active_tab: Tab,
    pub(crate) selected_dataset_idx: usize,
    pub(crate) dashboard_action_idx: usize,
    pub(crate) overviews: BTreeMap<DatasetId, DatasetOverview>,
    pub(crate) reference_metrics_cache: BTreeMap<DatasetId, Vec<MetricComparison>>,
    pub(crate) live_curves: BTreeMap<DatasetId, Vec<CurveSeries>>,
    pub(crate) live_partial_summary: BTreeMap<DatasetId, String>,
    pub(crate) logs: VecDeque<LogEntry>,
    pub(crate) log_scroll_offset: usize,
    pub(crate) active_run: Option<ActiveRun>,

    // Tab 2: Metrics
    pub(crate) metrics_selected_row: usize,
    pub(crate) metrics_detail_scroll: u16,

    // Tab 3: Plots
    pub(crate) plot_selected_idx: usize,
    pub(crate) plot_toolbar_idx: usize,
    pub(crate) plot_view_mode: PlotViewMode,
    pub(crate) plot_cache: HashMap<String, CachedPlot>,
    pub(crate) plot_error: Option<String>,

    // Tab 4: Derivation Demo
    pub(crate) demo_menu_idx: usize,
    pub(crate) demo_kernel_idx: usize,
    pub(crate) demo_infinite_repeat: bool,
    pub(crate) demo_assoc_idx: usize,
    pub(crate) demo_block_size_idx: usize,
    pub(crate) demo_step_idx: usize,
    pub(crate) demo_detail_scroll: u16,
    pub(crate) demo_walkthrough: Option<DerivationWalkthrough>,
    pub(crate) demo_error: Option<String>,
    pub(crate) demo_job: Option<DemoJob>,

    // Tab 5: Env & Parallelism
    pub(crate) env_selected_knob: usize,
    pub(crate) env_warnings: Vec<String>,
    pub(crate) env_scroll: u16,

    // Unified menus, Symbolica API job, mouse hit-testing & lifecycle
    pub(crate) active_menu: Option<ActiveMenu>,
    pub(crate) license_job: Option<LicenseJob>,
    pub(crate) hit_targets: Vec<(Rect, HitTarget)>,
    pub(crate) scroll_zones: Vec<(Rect, ScrollZone)>,
    pub(crate) tick: usize,
    pub(crate) toast: Option<(String, Instant)>,
    pub should_quit: bool,
}

impl App {
    pub fn new(
        env_info: EnvInfo,
        parallel_cfg: ParallelConfig,
        db: StateDb,
        db_path: PathBuf,
        graphics: GraphicsEngine,
        startup_warnings: Vec<String>,
    ) -> Self {
        let prompt_seen = db
            .load_setting("symbolica_prompt_seen")
            .ok()
            .flatten()
            .is_some_and(|v| v == "1");
        let show_license_menu = !env_info.symbolica_licensed
            && !prompt_seen
            && db_path != std::path::Path::new(":memory:");

        let mut app = Self {
            env_info,
            parallel_cfg,
            db,
            db_path,
            graphics,
            active_tab: Tab::Dashboard,
            selected_dataset_idx: 0,
            dashboard_action_idx: 0,
            overviews: BTreeMap::new(),
            reference_metrics_cache: BTreeMap::new(),
            live_curves: BTreeMap::new(),
            live_partial_summary: BTreeMap::new(),
            logs: VecDeque::with_capacity(MAX_LOG_LINES),
            log_scroll_offset: 0,
            active_run: None,
            metrics_selected_row: 0,
            metrics_detail_scroll: 0,
            plot_selected_idx: 0,
            plot_toolbar_idx: 0,
            plot_view_mode: PlotViewMode::ReproducedPng,
            plot_cache: HashMap::new(),
            plot_error: None,
            demo_menu_idx: 0,
            demo_kernel_idx: 0,
            demo_infinite_repeat: true,
            demo_assoc_idx: 0,
            demo_block_size_idx: 1, // 8 elements (64 B for f64)
            demo_step_idx: 0,
            demo_detail_scroll: 0,
            demo_walkthrough: None,
            demo_error: None,
            demo_job: None,
            env_selected_knob: 0,
            env_warnings: startup_warnings.clone(),
            env_scroll: 0,
            active_menu: show_license_menu.then_some(ActiveMenu::Symbolica(
                SymbolicaMenu::Choices {
                    selected: 0,
                    notice: None,
                },
            )),
            license_job: None,
            hit_targets: Vec::with_capacity(64),
            scroll_zones: Vec::with_capacity(8),
            tick: 0,
            toast: None,
            should_quit: false,
        };

        app.push_log(
            None,
            LogLevel::Info,
            format!(
                "Initialized AutoLALA AE Wizard ({}, Gfx={}, sim_jobs={}, analyzer_jobs={}).",
                app.parallel_cfg.run_mode.label(),
                app.graphics.capabilities().active_mode,
                app.parallel_cfg.sim_jobs,
                app.parallel_cfg.analyzer_jobs
            ),
        );
        for warning in startup_warnings {
            app.push_log(None, LogLevel::Warn, warning);
        }

        app.refresh_all_overviews();
        app.refresh_curves_for(app.selected_dataset());
        app
    }

    pub fn shutdown(&mut self) {
        if let Some(demo) = self.demo_job.take() {
            demo.cancel.force_kill_all();
        }
        if let Some(mut run) = self.active_run.take() {
            run.cancel.cancel();
            drop(run.rx);
            if let Some(handle) = run.handle.take() {
                // Bounded non-blocking wait so quitting NEVER hangs on stubborn subprocesses.
                let deadline = Instant::now() + Duration::from_millis(300);
                while !handle.is_finished() && Instant::now() < deadline {
                    thread::sleep(Duration::from_millis(15));
                }
                if !handle.is_finished() {
                    run.cancel.force_kill_all();
                    let kill_deadline = Instant::now() + Duration::from_millis(150);
                    while !handle.is_finished() && Instant::now() < kill_deadline {
                        thread::sleep(Duration::from_millis(15));
                    }
                }
                if handle.is_finished() {
                    let _ = handle.join();
                }
            }
        }
    }

    pub fn on_tick(&mut self) {
        self.tick = self.tick.wrapping_add(1);
        if let Some((_, created)) = &self.toast
            && created.elapsed() > TOAST_DURATION
        {
            self.toast = None;
        }
    }

    pub(crate) fn register_hit(&mut self, rect: Rect, target: HitTarget) {
        if rect.width > 0 && rect.height > 0 {
            self.hit_targets.push((rect, target));
        }
    }

    pub(crate) fn register_scroll(&mut self, rect: Rect, zone: ScrollZone) {
        if rect.width > 0 && rect.height > 0 {
            self.scroll_zones.push((rect, zone));
        }
    }

    pub(crate) fn set_toast(&mut self, msg: impl Into<String>) {
        self.toast = Some((msg.into(), Instant::now()));
    }

    pub(crate) fn is_ascii(&self) -> bool {
        self.graphics.capabilities().active_mode == GraphicsMode::Ascii
            || !self.graphics.capabilities().supports_unicode
    }

    pub(crate) fn border_set(&self) -> symbols::border::Set<'static> {
        if self.is_ascii() {
            ASCII_BORDER_SET
        } else {
            symbols::border::ROUNDED
        }
    }

    pub(crate) fn spinner_frame(&self) -> &'static str {
        if self.is_ascii() {
            const FRAMES: [&str; 4] = ["|", "/", "-", "\\"];
            FRAMES[(self.tick / 2) % FRAMES.len()]
        } else {
            const FRAMES: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
            FRAMES[self.tick % FRAMES.len()]
        }
    }

    pub(crate) fn styled_block<'a>(&self, title: impl Into<Line<'a>>, focused: bool) -> Block<'a> {
        let border_style = if focused {
            Style::default().fg(Color::Cyan)
        } else {
            Style::default().fg(Color::DarkGray)
        };
        Block::default()
            .title(title)
            .borders(Borders::ALL)
            .border_set(self.border_set())
            .border_style(border_style)
    }

    pub(crate) fn selected_dataset(&self) -> DatasetId {
        DatasetId::ALL[self.selected_dataset_idx % DatasetId::ALL.len()]
    }

    pub(crate) fn dataset_is_running(&self, dataset: DatasetId) -> bool {
        self.active_run
            .as_ref()
            .is_some_and(|run| run.dataset == dataset)
    }

    pub(crate) fn is_cancelling(&self) -> bool {
        self.active_run.as_ref().is_some_and(|run| run.cancelling)
    }

    pub(crate) fn current_overview(&self) -> Option<&DatasetOverview> {
        self.overviews.get(&self.selected_dataset())
    }

    pub(crate) fn current_metrics(&self) -> Vec<MetricComparison> {
        let ds = self.selected_dataset();
        if let Some(ov) = self.overviews.get(&ds)
            && !ov.metrics.is_empty()
        {
            return ov.metrics.clone();
        }
        self.reference_metrics_cache
            .get(&ds)
            .cloned()
            .unwrap_or_default()
    }

    pub(crate) fn current_plots(&self) -> Vec<PlotArtifact> {
        let ds = self.selected_dataset();
        let mut merged: Vec<PlotArtifact> = Vec::new();
        let mut index_by_id: HashMap<String, usize> = HashMap::new();

        for art in datasets::default_plots_for(ds, self.parallel_cfg.run_mode, &self.env_info) {
            let idx = merged.len();
            index_by_id.insert(art.id.clone(), idx);
            merged.push(art);
        }

        if let Some(ov) = self.overviews.get(&ds) {
            for art in &ov.plots {
                if let Some(&idx) = index_by_id.get(&art.id) {
                    let slot = &mut merged[idx];
                    if art.reproduced_png.is_some() {
                        slot.reproduced_png = art.reproduced_png.clone();
                    }
                    if art.reference_png.is_some() {
                        slot.reference_png = art.reference_png.clone();
                    }
                    if art.reproduced_pdf.is_some() {
                        slot.reproduced_pdf = art.reproduced_pdf.clone();
                    }
                    if art.reference_pdf.is_some() {
                        slot.reference_pdf = art.reference_pdf.clone();
                    }
                    if !art.title.is_empty() {
                        slot.title = art.title.clone();
                    }
                    if !art.caption.is_empty() {
                        slot.caption = art.caption.clone();
                    }
                } else {
                    let idx = merged.len();
                    index_by_id.insert(art.id.clone(), idx);
                    merged.push(art.clone());
                }
            }
        }
        merged
    }

    pub(crate) fn current_curves(&self) -> &[CurveSeries] {
        self.live_curves
            .get(&self.selected_dataset())
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    pub(crate) fn curve_axis_labels(dataset: DatasetId) -> (&'static str, &'static str) {
        match dataset {
            DatasetId::FaAccuracy => ("Cache Size (KiB)", "Miss Ratio"),
            DatasetId::Associativity => ("Sets (S)", "Miss Ratio"),
            DatasetId::Cost => ("Problem Size (N)", "Time (s)"),
            DatasetId::ParallelHw => ("Cache Size (KiB)", "Miss Ratio"),
            DatasetId::HwCounters => ("Kernel Index", "Miss Ratio"),
        }
    }

    /// Buttons displayed on the Dashboard action strip (navigable with ←/→ + Enter or click).
    pub(crate) fn dashboard_buttons(&self) -> Vec<(&'static str, String, Color)> {
        let ascii = self.is_ascii();
        if let Some(run) = &self.active_run {
            let stop_lbl = if run.cancelling {
                if ascii { "Stopping..." } else { "■ Stopping..." }
            } else if ascii {
                "X Stop"
            } else {
                "■ Stop"
            };
            vec![
                ("cancel", stop_lbl.to_string(), Color::Red),
                ("metrics", "Metrics".to_string(), Color::Cyan),
                ("plots", "Plots".to_string(), Color::Cyan),
                ("menu", if ascii { "Menu" } else { "☰ Menu" }.to_string(), Color::Yellow),
            ]
        } else {
            let has_progress = self
                .current_overview()
                .is_some_and(|o| o.completed_items() > 0 && o.overall_ratio() < 1.0);
            let run_lbl = if has_progress {
                if ascii { "> Resume" } else { "▶ Resume" }
            } else if ascii {
                "> Run"
            } else {
                "▶ Run"
            };
            vec![
                ("run", run_lbl.to_string(), Color::Green),
                ("metrics", "Metrics".to_string(), Color::Cyan),
                ("plots", "Plots".to_string(), Color::Cyan),
                ("reset", "Reset".to_string(), Color::Yellow),
                (
                    "mode",
                    format!("Mode: {} ▾", self.parallel_cfg.run_mode),
                    Color::Magenta,
                ),
            ]
        }
    }

    pub(crate) fn push_log(
        &mut self,
        dataset: Option<DatasetId>,
        level: LogLevel,
        text: impl Into<String>,
    ) {
        let entry = LogEntry {
            timestamp: Local::now().format("%H:%M:%S").to_string(),
            dataset,
            level,
            text: text.into(),
        };
        if self.logs.len() >= MAX_LOG_LINES {
            self.logs.pop_front();
        }
        self.logs.push_back(entry);
        if self.log_scroll_offset > 0 {
            self.log_scroll_offset = (self.log_scroll_offset + 1).min(self.logs.len());
        }
    }

    pub(crate) fn refresh_all_overviews(&mut self) {
        for ds in DatasetId::ALL {
            self.refresh_overview(ds);
        }
    }

    pub(crate) fn refresh_overview(&mut self, ds: DatasetId) {
        let ref_metrics = datasets::load_reference_metrics(ds, &self.env_info);
        self.reference_metrics_cache.insert(ds, ref_metrics);

        match datasets::build_overview(ds, self.parallel_cfg.run_mode, &self.env_info, &self.db) {
            Ok(mut ov) => {
                if let Ok(db_plots) = self.db.load_plot_artifacts(ds)
                    && !db_plots.is_empty()
                {
                    for p in db_plots {
                        if let Some(existing) = ov.plots.iter_mut().find(|e| e.id == p.id) {
                            *existing = p;
                        } else {
                            ov.plots.push(p);
                        }
                    }
                }
                if ov.metrics.is_empty()
                    && let Ok(db_metrics) = self.db.load_metrics(ds, self.parallel_cfg.run_mode)
                    && !db_metrics.is_empty()
                {
                    ov.metrics = db_metrics;
                }
                self.overviews.insert(ds, ov);
            }
            Err(err) => {
                self.push_log(
                    Some(ds),
                    LogLevel::Warn,
                    format!("Could not refresh overview for {}: {err:#}", ds.as_str()),
                );
            }
        }
    }

    pub(crate) fn refresh_curves_for(&mut self, ds: DatasetId) {
        let is_partial = self.dataset_is_running(ds);
        if let Ok((computed_metrics, curves)) =
            datasets::compute_metrics(ds, self.parallel_cfg.run_mode, &self.env_info, is_partial)
        {
            if !curves.is_empty() {
                self.live_curves.insert(ds, curves);
            }
            if !computed_metrics.is_empty()
                && let Some(ov) = self.overviews.get_mut(&ds)
                && ov.metrics.is_empty()
            {
                ov.metrics = computed_metrics;
            }
        }
    }

    pub(crate) fn select_dataset_index(&mut self, next: usize) {
        let clamped = next % DatasetId::ALL.len();
        if clamped != self.selected_dataset_idx {
            self.selected_dataset_idx = clamped;
            self.metrics_selected_row = 0;
            self.metrics_detail_scroll = 0;
            self.plot_selected_idx = 0;
            self.plot_error = None;
            let ds = self.selected_dataset();
            if !self.live_curves.contains_key(&ds) {
                self.refresh_curves_for(ds);
            }
        }
    }

    pub(crate) fn select_dataset_delta(&mut self, delta: isize) {
        let len = DatasetId::ALL.len() as isize;
        let next = (self.selected_dataset_idx as isize + delta).rem_euclid(len) as usize;
        self.select_dataset_index(next);
    }

    pub(crate) fn start_selected_dataset(&mut self) {
        if let Some(run) = &self.active_run {
            self.set_toast(format!(
                "Already running `{}` — select Cancel Run first.",
                run.dataset.short_name()
            ));
            return;
        }

        let dataset = self.selected_dataset();
        let mode = self.parallel_cfg.run_mode;
        let (tx, rx) = mpsc::channel::<WorkerEvent>();
        let cancel = CancelHandle::new();
        let cancel_worker = cancel.clone();
        let cancel_check = cancel.clone();
        let env_clone = self.env_info.clone();
        let cfg_clone = self.parallel_cfg.clone();
        let db_path_clone = self.db_path.clone();

        let tx_err = tx.clone();
        let handle = thread::spawn(move || {
            if let Err(err) = datasets::run_dataset(
                dataset,
                &env_clone,
                &cfg_clone,
                &db_path_clone,
                tx,
                cancel_worker,
            ) && !cancel_check.is_canceled()
                && !is_canceled_error(&err)
            {
                let _ = tx_err.send(WorkerEvent::LogLine {
                    dataset: Some(dataset),
                    level: LogLevel::Error,
                    text: format!("Pipeline error: {err:#}"),
                });
                let _ = tx_err.send(WorkerEvent::DatasetFinished {
                    dataset,
                    ok: false,
                    summary: format!("Failed: {err}"),
                });
            }
        });

        self.active_run = Some(ActiveRun {
            dataset,
            cancel,
            cancelling: false,
            rx,
            handle: Some(handle),
            started_at: Instant::now(),
        });
        self.dashboard_action_idx = 0;
        self.push_log(
            Some(dataset),
            LogLevel::Info,
            format!("Started {} ({})...", dataset.display_name(), mode.label()),
        );
        self.set_toast(format!("Running {} ({})...", dataset.short_name(), mode));
    }

    pub(crate) fn cancel_active_run(&mut self) {
        if let Some(run) = &mut self.active_run {
            let ds = run.dataset;
            if run.cancelling {
                run.cancel.force_kill_all();
                self.set_toast(format!("Force-stopping {}...", ds.short_name()));
            } else {
                run.cancelling = true;
                run.cancel.cancel();
                self.push_log(
                    Some(ds),
                    LogLevel::Warn,
                    "Stop requested — terminating active subprocesses and preserving SQLite checkpoints...",
                );
                self.set_toast(format!("Stopping {}...", ds.short_name()));
            }
        } else if self.demo_job.is_some() {
            self.stop_demo_derivation();
        } else {
            self.set_toast("No active job to stop.");
        }
    }

    pub(crate) fn reset_selected_dataset(&mut self) {
        if self.active_run.is_some() {
            self.set_toast("Cancel the active run before resetting checkpoints.");
            return;
        }
        let ds = self.selected_dataset();
        let mode = self.parallel_cfg.run_mode;
        match self.db.reset_dataset(ds, mode) {
            Ok(_) => {
                self.live_curves.remove(&ds);
                self.live_partial_summary.remove(&ds);
                self.plot_cache.clear();
                self.refresh_overview(ds);
                self.push_log(
                    Some(ds),
                    LogLevel::Warn,
                    format!("Cleared SQLite checkpoints for `{}` ({mode}).", ds.as_str()),
                );
                self.set_toast(format!("Reset checkpoints for {} ({mode}).", ds.short_name()));
            }
            Err(err) => {
                self.push_log(
                    Some(ds),
                    LogLevel::Error,
                    format!("Failed to reset checkpoints: {err:#}"),
                );
                self.set_toast(format!("Reset failed: {err}"));
            }
        }
    }

    pub(crate) fn toggle_run_mode(&mut self) {
        if self.active_run.is_some() {
            self.set_toast("Cancel the active run before switching Quick/Full mode.");
            return;
        }
        self.parallel_cfg.run_mode = match self.parallel_cfg.run_mode {
            RunMode::Quick => RunMode::Full,
            RunMode::Full => RunMode::Quick,
        };
        self.apply_and_persist_parallel_cfg("Switched run mode");
        self.live_curves.clear();
        self.live_partial_summary.clear();
        self.plot_cache.clear();
        self.refresh_all_overviews();
        self.refresh_curves_for(self.selected_dataset());
    }

    pub(crate) fn start_demo_derivation(&mut self) {
        if self.demo_job.is_some() {
            self.set_toast("Derivation demo is already running...");
            return;
        }
        let kernels = demo::available_demo_kernels();
        let kernel_id = kernels
            .get(self.demo_kernel_idx)
            .map(|k| k.id.to_string())
            .unwrap_or_else(|| "vector_outer_product".to_string());
        let infinite_repeat = self.demo_infinite_repeat;
        let assoc = ASSOC_CHOICES[self.demo_assoc_idx % ASSOC_CHOICES.len()];
        let block_size = BLOCK_SIZE_CHOICES[self.demo_block_size_idx % BLOCK_SIZE_CHOICES.len()];
        let env_clone = self.env_info.clone();

        let (tx, rx) = mpsc::channel();
        let cancel = CancelHandle::new();
        let cancel_worker = cancel.clone();
        let kernel_for_thread = kernel_id.clone();
        thread::spawn(move || {
            let res = demo::run_derivation_demo_cancellable(
                &env_clone,
                &kernel_for_thread,
                infinite_repeat,
                assoc,
                block_size,
                &cancel_worker,
            )
            .map_err(|e| format!("{e:#}"));
            let _ = tx.send(res);
        });

        self.demo_error = None;
        self.demo_job = Some(DemoJob {
            kernel: kernel_id.clone(),
            cancel,
            rx,
            started_at: Instant::now(),
        });
        self.push_log(
            None,
            LogLevel::Info,
            format!(
                "Running symbolic derivation demo: `{kernel_id}` (infinite_repeat={infinite_repeat}, assoc={assoc}-way, block={block_size})..."
            ),
        );
        self.set_toast(format!("Deriving `{kernel_id}`..."));
    }

    pub(crate) fn stop_demo_derivation(&mut self) {
        if let Some(job) = self.demo_job.take() {
            job.cancel.cancel();
            self.push_log(
                None,
                LogLevel::Warn,
                format!("Stopped symbolic derivation demo for `{}`.", job.kernel),
            );
            self.set_toast(format!("Stopped derivation for `{}`.", job.kernel));
        }
    }

    pub(crate) fn apply_and_persist_parallel_cfg(&mut self, action_note: &str) {
        self.env_warnings = config::validate_and_clamp(&mut self.parallel_cfg, &self.env_info);
        match self.db.save_parallel_config(&self.parallel_cfg) {
            Ok(()) => {
                self.set_toast(format!(
                    "{action_note} -> mode={}, sim={}, analyzer={}, rayon={}",
                    self.parallel_cfg.run_mode,
                    self.parallel_cfg.sim_jobs,
                    self.parallel_cfg.analyzer_jobs,
                    self.parallel_cfg.rayon_threads
                ));
            }
            Err(err) => {
                self.push_log(
                    None,
                    LogLevel::Error,
                    format!("Failed to persist parallel config to SQLite: {err:#}"),
                );
                self.set_toast(format!("Failed to save config: {err}"));
            }
        }
    }

    pub(crate) fn adjust_env_knob(&mut self, knob_idx: usize, delta: isize) {
        match knob_idx {
            0 => {
                let next = (self.parallel_cfg.sim_jobs as isize + delta).max(1) as usize;
                self.parallel_cfg.sim_jobs = next;
                self.apply_and_persist_parallel_cfg("Updated sim_jobs");
            }
            1 => {
                if !self.env_info.symbolica_licensed && delta > 0 {
                    self.set_toast(
                        "analyzer_jobs stays 1 offline — select Symbolica License Setup to unlock parallelism.",
                    );
                    return;
                }
                let next = (self.parallel_cfg.analyzer_jobs as isize + delta).max(1) as usize;
                self.parallel_cfg.analyzer_jobs = next;
                self.apply_and_persist_parallel_cfg("Updated analyzer_jobs");
            }
            2 => {
                let next = (self.parallel_cfg.rayon_threads as isize + delta).max(1) as usize;
                self.parallel_cfg.rayon_threads = next;
                self.apply_and_persist_parallel_cfg("Updated rayon_threads");
            }
            3 => {
                if delta != 0 {
                    self.toggle_run_mode();
                }
            }
            4 => {
                if delta != 0 {
                    self.parallel_cfg.keep_large_traces = !self.parallel_cfg.keep_large_traces;
                    self.apply_and_persist_parallel_cfg("Toggled keep_large_traces");
                }
            }
            _ => {}
        }
    }

    pub(crate) fn activate_env_item(&mut self, idx: usize) {
        self.env_selected_knob = idx.min(ENV_MENU_ITEMS - 1);
        match idx {
            0 => self.set_toast("Use ←/→ or click ◀/▶ to adjust sim_jobs."),
            1 => {
                if self.env_info.symbolica_licensed {
                    self.set_toast("Use ←/→ or click ◀/▶ to adjust analyzer_jobs.");
                } else {
                    self.open_symbolica_menu();
                }
            }
            2 => self.set_toast("Use ←/→ or click ◀/▶ to adjust rayon_threads."),
            3 => self.open_run_mode_menu(),
            4 => self.adjust_env_knob(4, 1),
            5 => self.open_symbolica_menu(),
            6 => self.open_renderer_menu(),
            7 => self.reset_parallel_defaults(),
            _ => {}
        }
    }

    pub(crate) fn reset_parallel_defaults(&mut self) {
        if self.active_run.is_some() {
            self.set_toast("Cancel the active run before resetting defaults.");
            return;
        }
        let current_mode = self.parallel_cfg.run_mode;
        self.parallel_cfg = config::default_parallel_config(&self.env_info);
        self.parallel_cfg.run_mode = current_mode;
        self.apply_and_persist_parallel_cfg("Restored detected safe defaults");
        self.push_log(
            None,
            LogLevel::Info,
            "Restored parallelism settings to safe host-detected defaults.",
        );
    }

    pub(crate) fn activate_dashboard_button(&mut self, idx: usize) {
        let buttons = self.dashboard_buttons();
        let Some((id, _, _)) = buttons.get(idx) else {
            return;
        };
        self.dashboard_action_idx = idx;
        match *id {
            "run" => self.start_selected_dataset(),
            "cancel" => self.cancel_active_run(),
            "metrics" => self.active_tab = Tab::Metrics,
            "plots" => {
                self.active_tab = Tab::Plots;
                self.ensure_sensible_plot_view();
            }
            "reset" => self.open_confirm_reset(),
            "mode" => self.open_run_mode_menu(),
            "menu" => self.open_main_menu(),
            _ => {}
        }
    }

    pub(crate) fn activate_plot_button(&mut self, idx: usize) {
        self.plot_toolbar_idx = idx.min(4);
        match idx {
            0 => {
                self.plot_view_mode = PlotViewMode::ReproducedPng;
                self.plot_error = None;
            }
            1 => {
                self.plot_view_mode = PlotViewMode::LiveCurves;
                self.plot_error = None;
                self.refresh_curves_for(self.selected_dataset());
            }
            2 => {
                self.plot_view_mode = PlotViewMode::ReferencePng;
                self.plot_error = None;
            }
            3 => self.open_renderer_menu(),
            4 => self.open_dataset_picker_menu(),
            _ => {}
        }
    }

    fn ensure_sensible_plot_view(&mut self) {
        let plots = self.current_plots();
        let has_repro = plots
            .get(self.plot_selected_idx)
            .and_then(|p| p.reproduced_png.as_deref())
            .is_some_and(std::path::Path::is_file);
        if has_repro {
            self.plot_view_mode = PlotViewMode::ReproducedPng;
            return;
        }
        if !self.current_curves().is_empty() {
            self.plot_view_mode = PlotViewMode::LiveCurves;
            return;
        }
        let has_ref = plots
            .get(self.plot_selected_idx)
            .and_then(|p| p.reference_png.as_deref())
            .is_some_and(std::path::Path::is_file);
        if has_ref {
            self.plot_view_mode = PlotViewMode::ReferencePng;
        } else {
            self.plot_view_mode = PlotViewMode::ReproducedPng;
        }
    }

    pub(crate) fn activate_demo_menu_item(&mut self, idx: usize) {
        let kernels = demo::available_demo_kernels();
        let max_idx = 4 + kernels.len().saturating_sub(1);
        self.demo_menu_idx = idx.min(max_idx);
        match idx {
            0 => {
                if self.demo_job.is_some() {
                    self.stop_demo_derivation();
                } else {
                    self.start_demo_derivation();
                }
            }
            1 => {
                self.demo_infinite_repeat = !self.demo_infinite_repeat;
                self.set_toast(format!(
                    "Infinite Repeat -> {}",
                    if self.demo_infinite_repeat { "ON" } else { "OFF" }
                ));
            }
            2 => {
                self.active_menu = Some(ActiveMenu::DemoAssoc {
                    selected: self.demo_assoc_idx,
                });
            }
            3 => {
                self.active_menu = Some(ActiveMenu::DemoBlock {
                    selected: self.demo_block_size_idx,
                });
            }
            k => {
                let k_idx = k - 4;
                if k_idx < kernels.len() {
                    let already_selected = self.demo_kernel_idx == k_idx;
                    self.demo_kernel_idx = k_idx;
                    if already_selected {
                        self.start_demo_derivation();
                    } else {
                        self.set_toast(format!(
                            "Selected kernel `{}` — press Enter again or select Run Live Derivation.",
                            kernels[k_idx].label
                        ));
                    }
                }
            }
        }
    }

    /// Drain all queued worker, demo, and Symbolica API events without blocking the UI thread.
    pub fn poll_background_events(&mut self) {
        let mut drained = Vec::new();
        let mut disconnected = false;
        let mut active_ds = None;

        if let Some(run) = &self.active_run {
            active_ds = Some(run.dataset);
            loop {
                match run.rx.try_recv() {
                    Ok(ev) => drained.push(ev),
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        disconnected = true;
                        break;
                    }
                }
            }
        }

        let mut finished_ds: Option<DatasetId> = None;
        for event in drained {
            if let WorkerEvent::DatasetFinished { dataset, .. } = &event {
                finished_ds = Some(*dataset);
            }
            self.handle_worker_event(event);
        }

        if finished_ds.is_some() || disconnected {
            if let Some(mut run) = self.active_run.take()
                && let Some(handle) = run.handle.take()
                && handle.is_finished()
            {
                let _ = handle.join();
            }
            self.dashboard_action_idx = 0;
            if let Some(ds) = finished_ds.or(active_ds) {
                self.refresh_overview(ds);
                self.refresh_curves_for(ds);
            }
        }

        // Poll derivation demo background worker.
        let demo_result = if let Some(job) = &self.demo_job {
            match job.rx.try_recv() {
                Ok(res) => Some((job.kernel.clone(), res)),
                Err(TryRecvError::Empty) => None,
                Err(TryRecvError::Disconnected) => Some((
                    job.kernel.clone(),
                    Err("derivation demo worker exited unexpectedly".to_string()),
                )),
            }
        } else {
            None
        };

        if let Some((kernel, result)) = demo_result {
            self.demo_job = None;
            match result {
                Ok(walkthrough) => {
                    let n_steps = walkthrough.stages.len();
                    self.demo_walkthrough = Some(walkthrough);
                    self.demo_step_idx = 0;
                    self.demo_detail_scroll = 0;
                    self.demo_error = None;
                    self.push_log(
                        None,
                        LogLevel::Info,
                        format!("Completed symbolic derivation for `{kernel}` ({n_steps} steps)."),
                    );
                    self.set_toast(format!("Derived `{kernel}` ({n_steps} steps ready)"));
                }
                Err(err) => {
                    self.demo_error = Some(err.clone());
                    self.push_log(
                        None,
                        LogLevel::Error,
                        format!("Derivation demo `{kernel}` failed: {err}"),
                    );
                    self.set_toast(format!("Derivation failed for `{kernel}`"));
                }
            }
        }

        // Poll Symbolica LicenseManager API background request.
        let lic_result = if let Some(job) = &self.license_job {
            match job.rx.try_recv() {
                Ok(res) => Some((job.kind, job.email.clone(), res)),
                Err(TryRecvError::Empty) => None,
                Err(TryRecvError::Disconnected) => Some((
                    job.kind,
                    job.email.clone(),
                    Err("Symbolica license request thread exited unexpectedly.".to_string()),
                )),
            }
        } else {
            None
        };

        if let Some((kind, email, result)) = lic_result {
            self.license_job = None;
            match result {
                Ok(msg) => {
                    self.push_log(None, LogLevel::Info, msg.clone());
                    self.active_menu = Some(ActiveMenu::Symbolica(SymbolicaMenu::EnterKey {
                        key: String::new(),
                        focus: 0,
                        notice: Some(msg),
                        error: None,
                    }));
                }
                Err(err) => {
                    self.push_log(
                        None,
                        LogLevel::Warn,
                        format!("Symbolica API ({}, {email}) error: {err}", kind.title()),
                    );
                    self.active_menu = Some(ActiveMenu::Symbolica(SymbolicaMenu::Choices {
                        selected: 0,
                        notice: Some((false, err)),
                    }));
                }
            }
        }
    }

    fn handle_worker_event(&mut self, event: WorkerEvent) {
        match event {
            WorkerEvent::RunStarted {
                dataset,
                mode,
                stages,
            } => {
                let ov = self.overviews.entry(dataset).or_insert_with(|| DatasetOverview {
                    dataset,
                    mode,
                    stages: Vec::new(),
                    metrics: Vec::new(),
                    plots: datasets::default_plots_for(dataset, mode, &self.env_info),
                });
                ov.mode = mode;
                ov.stages = stages;
            }
            WorkerEvent::StageStarted {
                dataset,
                stage_id,
                total_items,
            } => {
                if let Some(ov) = self.overviews.get_mut(&dataset)
                    && let Some(st) = ov.stages.iter_mut().find(|s| s.stage_id == stage_id)
                {
                    st.status = StageStatus::Running;
                    st.total_items = total_items;
                }
            }
            WorkerEvent::ItemStarted {
                dataset,
                stage_id,
                item_key,
                completed,
                total,
            } => {
                if let Some(ov) = self.overviews.get_mut(&dataset)
                    && let Some(st) = ov.stages.iter_mut().find(|s| s.stage_id == stage_id)
                {
                    st.status = StageStatus::Running;
                    st.completed_items = completed;
                    st.total_items = total;
                    st.current_item = Some(item_key);
                }
            }
            WorkerEvent::ItemFinished {
                dataset,
                stage_id,
                item_key,
                ok,
                wall_secs,
                completed,
                total,
                eta_secs,
                note,
            } => {
                if let Some(ov) = self.overviews.get_mut(&dataset)
                    && let Some(st) = ov.stages.iter_mut().find(|s| s.stage_id == stage_id)
                {
                    st.completed_items = completed;
                    st.total_items = total;
                    if !ok {
                        st.failed_items += 1;
                    }
                    st.elapsed_secs += wall_secs;
                    st.eta_secs = eta_secs;
                    if let Some(n) = &note {
                        st.partial_note = Some(n.clone());
                    }
                }
                if !ok {
                    self.push_log(
                        Some(dataset),
                        LogLevel::Warn,
                        format!(
                            "[{stage_id}] {item_key} failed ({}): {}",
                            format_duration(wall_secs),
                            note.unwrap_or_else(|| "check log".to_string())
                        ),
                    );
                }
            }
            WorkerEvent::StageFinished {
                dataset,
                stage_id,
                status,
                elapsed_secs,
            } => {
                if let Some(ov) = self.overviews.get_mut(&dataset)
                    && let Some(st) = ov.stages.iter_mut().find(|s| s.stage_id == stage_id)
                {
                    st.status = status;
                    st.elapsed_secs = elapsed_secs;
                    st.current_item = None;
                    st.eta_secs = None;
                }
                self.push_log(
                    Some(dataset),
                    if status == StageStatus::Failed {
                        LogLevel::Error
                    } else {
                        LogLevel::Info
                    },
                    format!(
                        "Stage `{stage_id}` -> {} ({})",
                        status.as_str(),
                        format_duration(elapsed_secs)
                    ),
                );
            }
            WorkerEvent::PartialMetrics {
                dataset,
                metrics,
                partial_curves,
                summary,
            } => {
                if let Some(ov) = self.overviews.get_mut(&dataset)
                    && !metrics.is_empty()
                {
                    ov.metrics = metrics;
                }
                if !partial_curves.is_empty() {
                    self.live_curves.insert(dataset, partial_curves);
                }
                if !summary.is_empty() {
                    self.live_partial_summary.insert(dataset, summary.clone());
                }
            }
            WorkerEvent::PlotUpdated { dataset, artifact } => {
                if let Some(ov) = self.overviews.get_mut(&dataset) {
                    if let Some(existing) = ov.plots.iter_mut().find(|p| p.id == artifact.id) {
                        *existing = artifact.clone();
                    } else {
                        ov.plots.push(artifact.clone());
                    }
                }
                let prefix = format!("{}::", artifact.id);
                self.plot_cache.retain(|k, _| !k.starts_with(&prefix));
                self.push_log(
                    Some(dataset),
                    LogLevel::Info,
                    format!("Updated figure: {}", artifact.title),
                );
            }
            WorkerEvent::LogLine {
                dataset,
                level,
                text,
            } => {
                self.push_log(dataset, level, text);
            }
            WorkerEvent::DatasetFinished {
                dataset,
                ok,
                summary,
            } => {
                let stopped = !ok && summary.starts_with("Stopped by user");
                let level = if ok {
                    LogLevel::Info
                } else if stopped {
                    LogLevel::Warn
                } else {
                    LogLevel::Error
                };
                let tag = if ok {
                    "OK"
                } else if stopped {
                    "STOPPED"
                } else {
                    "FAILED"
                };
                self.push_log(
                    Some(dataset),
                    level,
                    format!("{} finished ({tag}): {summary}", dataset.short_name()),
                );
                self.set_toast(format!(
                    "{}: {}",
                    dataset.short_name(),
                    if ok {
                        "Completed"
                    } else if stopped {
                        "Stopped (checkpoints saved)"
                    } else {
                        "Finished with errors"
                    }
                ));
            }
        }
    }

    pub fn handle_key(&mut self, key: KeyEvent) {
        if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('c') {
            self.should_quit = true;
            return;
        }

        if self.active_menu.is_some() {
            self.handle_menu_key(key);
            return;
        }

        // Ergonomic global controls + optional power-user accelerators
        match key.code {
            KeyCode::Char(' ') | KeyCode::F(2) | KeyCode::F(10) => {
                self.open_main_menu();
                return;
            }
            KeyCode::Char('q') => {
                self.request_quit();
                return;
            }
            KeyCode::Tab => {
                self.active_tab = self.active_tab.next();
                if self.active_tab == Tab::Plots {
                    self.ensure_sensible_plot_view();
                }
                return;
            }
            KeyCode::BackTab => {
                self.active_tab = self.active_tab.prev();
                if self.active_tab == Tab::Plots {
                    self.ensure_sensible_plot_view();
                }
                return;
            }
            KeyCode::Char('1') => {
                self.active_tab = Tab::Dashboard;
                return;
            }
            KeyCode::Char('2') => {
                self.active_tab = Tab::Metrics;
                return;
            }
            KeyCode::Char('3') => {
                self.active_tab = Tab::Plots;
                self.ensure_sensible_plot_view();
                return;
            }
            KeyCode::Char('4') => {
                self.active_tab = Tab::Demo;
                return;
            }
            KeyCode::Char('5') => {
                self.active_tab = Tab::Env;
                return;
            }
            KeyCode::Char('g') => {
                self.open_renderer_menu();
                return;
            }
            KeyCode::Char('L') => {
                self.open_symbolica_menu();
                return;
            }
            _ => {}
        }

        match self.active_tab {
            Tab::Dashboard => self.handle_dashboard_key(key),
            Tab::Metrics => self.handle_metrics_key(key),
            Tab::Plots => self.handle_plots_key(key),
            Tab::Demo => self.handle_demo_key(key),
            Tab::Env => self.handle_env_key(key),
        }
    }

    pub fn handle_mouse(&mut self, mouse: MouseEvent) {
        let col = mouse.column;
        let row = mouse.row;

        match mouse.kind {
            MouseEventKind::Down(MouseButton::Left) => {
                let matched = self
                    .hit_targets
                    .iter()
                    .rev()
                    .find(|(rect, _)| rect_contains(*rect, col, row))
                    .map(|(_, target)| *target);

                if self.active_menu.is_some() {
                    match matched {
                        Some(HitTarget::ModalBackdrop) => {
                            // Clicking inside a popup's padding/title keeps it open cleanly.
                        }
                        Some(HitTarget::ModalItem(idx)) => self.activate_modal_item(idx),
                        Some(HitTarget::FormField(idx)) => self.focus_active_form_field(idx),
                        Some(HitTarget::FormSubmit) => self.submit_active_form(),
                        Some(HitTarget::FormBack) => {
                            self.active_menu =
                                Some(ActiveMenu::Symbolica(SymbolicaMenu::Choices {
                                    selected: 0,
                                    notice: None,
                                }));
                        }
                        _ => {
                            // Clicking outside a non-pending popup closes it cleanly.
                            if !matches!(
                                self.active_menu,
                                Some(ActiveMenu::Symbolica(SymbolicaMenu::Pending { .. }))
                            ) {
                                if matches!(self.active_menu, Some(ActiveMenu::Symbolica(_))) {
                                    let _ = self.db.save_setting("symbolica_prompt_seen", "1");
                                }
                                self.active_menu = None;
                            }
                        }
                    }
                    return;
                }

                if let Some(target) = matched {
                    match target {
                        HitTarget::Tab(tab) => {
                            self.active_tab = tab;
                            if tab == Tab::Plots {
                                self.ensure_sensible_plot_view();
                            }
                        }
                        HitTarget::OpenMainMenu => self.open_main_menu(),
                        HitTarget::OpenRunModeMenu => self.open_run_mode_menu(),
                        HitTarget::OpenSymbolicaMenu => self.open_symbolica_menu(),
                        HitTarget::OpenRendererMenu => self.open_renderer_menu(),
                        HitTarget::StopActiveRun => self.cancel_active_run(),
                        HitTarget::SelectDataset(idx) => self.select_dataset_index(idx),
                        HitTarget::DashboardButton(idx) => self.activate_dashboard_button(idx),
                        HitTarget::SelectMetricRow(idx) => {
                            self.metrics_selected_row = idx;
                            self.metrics_detail_scroll = 0;
                        }
                        HitTarget::SelectPlot(idx) => {
                            self.plot_selected_idx = idx;
                            self.plot_error = None;
                        }
                        HitTarget::PlotButton(idx) => self.activate_plot_button(idx),
                        HitTarget::RunDatasetNow => {
                            self.active_tab = Tab::Dashboard;
                            self.start_selected_dataset();
                        }
                        HitTarget::DemoMenuItem(idx) => self.activate_demo_menu_item(idx),
                        HitTarget::DemoStep(idx) => {
                            self.demo_step_idx = idx;
                            self.demo_detail_scroll = 0;
                        }
                        HitTarget::EnvItem(idx) => self.activate_env_item(idx),
                        HitTarget::EnvDelta(idx, delta) => {
                            self.env_selected_knob = idx;
                            self.adjust_env_knob(idx, delta);
                        }
                        HitTarget::ModalBackdrop
                        | HitTarget::ModalItem(_)
                        | HitTarget::FormField(_)
                        | HitTarget::FormSubmit
                        | HitTarget::FormBack => {}
                    }
                }
            }
            MouseEventKind::ScrollUp => {
                if self.active_menu.is_some() {
                    self.handle_menu_key(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE));
                    return;
                }
                self.handle_scroll(col, row, -1);
            }
            MouseEventKind::ScrollDown => {
                if self.active_menu.is_some() {
                    self.handle_menu_key(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE));
                    return;
                }
                self.handle_scroll(col, row, 1);
            }
            _ => {}
        }
    }

    fn focus_active_form_field(&mut self, field_idx: usize) {
        match &mut self.active_menu {
            Some(ActiveMenu::Symbolica(SymbolicaMenu::Form { focus, .. })) => {
                *focus = field_idx;
            }
            Some(ActiveMenu::Symbolica(SymbolicaMenu::EnterKey { focus, .. })) => {
                *focus = field_idx;
            }
            _ => {}
        }
    }

    fn handle_scroll(&mut self, col: u16, row: u16, dir: isize) {
        let zone = self
            .scroll_zones
            .iter()
            .rev()
            .find(|(rect, _)| rect_contains(*rect, col, row))
            .map(|(_, z)| *z);

        match zone {
            Some(ScrollZone::DashboardLog) => {
                if dir < 0 {
                    self.log_scroll_offset =
                        (self.log_scroll_offset + 3).min(self.logs.len().saturating_sub(1));
                } else {
                    self.log_scroll_offset = self.log_scroll_offset.saturating_sub(3);
                }
            }
            Some(ScrollZone::MetricsTable) => {
                let count = self.current_metrics().len();
                if count > 0 {
                    if dir < 0 {
                        self.metrics_selected_row = self.metrics_selected_row.saturating_sub(1);
                    } else {
                        self.metrics_selected_row = (self.metrics_selected_row + 1).min(count - 1);
                    }
                    self.metrics_detail_scroll = 0;
                }
            }
            Some(ScrollZone::MetricsDetail) => {
                if dir < 0 {
                    self.metrics_detail_scroll = self.metrics_detail_scroll.saturating_sub(2);
                } else {
                    self.metrics_detail_scroll = self.metrics_detail_scroll.saturating_add(2);
                }
            }
            Some(ScrollZone::PlotsList) => {
                let count = self.current_plots().len();
                if count > 0 {
                    if dir < 0 {
                        self.plot_selected_idx = self.plot_selected_idx.saturating_sub(1);
                    } else {
                        self.plot_selected_idx = (self.plot_selected_idx + 1).min(count - 1);
                    }
                    self.plot_error = None;
                }
            }
            Some(ScrollZone::DemoDetail) => {
                if dir < 0 {
                    self.demo_detail_scroll = self.demo_detail_scroll.saturating_sub(3);
                } else {
                    self.demo_detail_scroll = self.demo_detail_scroll.saturating_add(3);
                }
            }
            Some(ScrollZone::EnvDetails) => {
                if dir < 0 {
                    self.env_scroll = self.env_scroll.saturating_sub(3);
                } else {
                    self.env_scroll = self.env_scroll.saturating_add(3);
                }
            }
            None => {}
        }
    }

    fn handle_dashboard_key(&mut self, key: KeyEvent) {
        let n_btns = self.dashboard_buttons().len().max(1);
        match key.code {
            KeyCode::Up | KeyCode::Char('k') => self.select_dataset_delta(-1),
            KeyCode::Down | KeyCode::Char('j') => self.select_dataset_delta(1),
            KeyCode::Left | KeyCode::Char('h') => {
                self.dashboard_action_idx = self
                    .dashboard_action_idx
                    .checked_sub(1)
                    .unwrap_or(n_btns - 1);
            }
            KeyCode::Right | KeyCode::Char('l') => {
                self.dashboard_action_idx = (self.dashboard_action_idx + 1) % n_btns;
            }
            KeyCode::Enter => self.activate_dashboard_button(self.dashboard_action_idx),
            KeyCode::Char('c') => self.cancel_active_run(),
            KeyCode::Char('r') => self.open_confirm_reset(),
            KeyCode::Char('m') => self.open_run_mode_menu(),
            KeyCode::PageUp => {
                self.log_scroll_offset =
                    (self.log_scroll_offset + 5).min(self.logs.len().saturating_sub(1));
            }
            KeyCode::PageDown => {
                self.log_scroll_offset = self.log_scroll_offset.saturating_sub(5);
            }
            KeyCode::End => self.log_scroll_offset = 0,
            _ => {}
        }
    }

    fn handle_metrics_key(&mut self, key: KeyEvent) {
        let count = self.current_metrics().len();
        match key.code {
            KeyCode::Left | KeyCode::Char('h') => self.select_dataset_delta(-1),
            KeyCode::Right | KeyCode::Char('l') => self.select_dataset_delta(1),
            KeyCode::Up | KeyCode::Char('k') => {
                if count > 0 {
                    self.metrics_selected_row = self.metrics_selected_row.saturating_sub(1);
                    self.metrics_detail_scroll = 0;
                }
            }
            KeyCode::Down | KeyCode::Char('j') => {
                if count > 0 {
                    self.metrics_selected_row = (self.metrics_selected_row + 1).min(count - 1);
                    self.metrics_detail_scroll = 0;
                }
            }
            KeyCode::Enter => self.open_dataset_picker_menu(),
            KeyCode::PageUp => {
                self.metrics_detail_scroll = self.metrics_detail_scroll.saturating_sub(3);
            }
            KeyCode::PageDown => {
                self.metrics_detail_scroll = self.metrics_detail_scroll.saturating_add(3);
            }
            _ => {}
        }
    }

    fn handle_plots_key(&mut self, key: KeyEvent) {
        let count = self.current_plots().len();
        match key.code {
            KeyCode::Up | KeyCode::Char('k') => {
                if count > 0 {
                    self.plot_selected_idx = self.plot_selected_idx.saturating_sub(1);
                    self.plot_error = None;
                }
            }
            KeyCode::Down | KeyCode::Char('j') => {
                if count > 0 {
                    self.plot_selected_idx = (self.plot_selected_idx + 1).min(count - 1);
                    self.plot_error = None;
                }
            }
            KeyCode::Left | KeyCode::Char('h') => {
                self.plot_toolbar_idx = self.plot_toolbar_idx.checked_sub(1).unwrap_or(4);
            }
            KeyCode::Right | KeyCode::Char('l') => {
                self.plot_toolbar_idx = (self.plot_toolbar_idx + 1) % 5;
            }
            KeyCode::Enter => self.activate_plot_button(self.plot_toolbar_idx),
            KeyCode::Char('v') => {
                self.plot_view_mode = self.plot_view_mode.next();
                self.plot_error = None;
                if self.plot_view_mode == PlotViewMode::LiveCurves {
                    self.refresh_curves_for(self.selected_dataset());
                }
            }
            _ => {}
        }
    }

    fn handle_demo_key(&mut self, key: KeyEvent) {
        let kernels = demo::available_demo_kernels();
        let total_menu = 4 + kernels.len();
        let n_steps = self
            .demo_walkthrough
            .as_ref()
            .map(|w| w.stages.len())
            .unwrap_or(0);

        match key.code {
            KeyCode::Up | KeyCode::Char('k') => {
                self.demo_menu_idx = self
                    .demo_menu_idx
                    .checked_sub(1)
                    .unwrap_or(total_menu.saturating_sub(1));
                if self.demo_menu_idx >= 4 {
                    self.demo_kernel_idx = self.demo_menu_idx - 4;
                }
            }
            KeyCode::Down | KeyCode::Char('j') => {
                self.demo_menu_idx = (self.demo_menu_idx + 1) % total_menu.max(1);
                if self.demo_menu_idx >= 4 {
                    self.demo_kernel_idx = self.demo_menu_idx - 4;
                }
            }
            KeyCode::Left | KeyCode::Char('h') => {
                if n_steps > 0 {
                    self.demo_step_idx = self.demo_step_idx.saturating_sub(1);
                    self.demo_detail_scroll = 0;
                }
            }
            KeyCode::Right | KeyCode::Char('l') => {
                if n_steps > 0 {
                    self.demo_step_idx = (self.demo_step_idx + 1).min(n_steps - 1);
                    self.demo_detail_scroll = 0;
                }
            }
            KeyCode::Enter => self.activate_demo_menu_item(self.demo_menu_idx),
            KeyCode::PageUp => {
                self.demo_detail_scroll = self.demo_detail_scroll.saturating_sub(4);
            }
            KeyCode::PageDown => {
                self.demo_detail_scroll = self.demo_detail_scroll.saturating_add(4);
            }
            _ => {}
        }
    }

    fn handle_env_key(&mut self, key: KeyEvent) {
        match key.code {
            KeyCode::Up | KeyCode::Char('k') => {
                self.env_selected_knob = self
                    .env_selected_knob
                    .checked_sub(1)
                    .unwrap_or(ENV_MENU_ITEMS - 1);
            }
            KeyCode::Down | KeyCode::Char('j') => {
                self.env_selected_knob = (self.env_selected_knob + 1) % ENV_MENU_ITEMS;
            }
            KeyCode::Right | KeyCode::Char('+') | KeyCode::Char('=') | KeyCode::Char('l') => {
                self.adjust_env_knob(self.env_selected_knob, 1);
            }
            KeyCode::Left | KeyCode::Char('-') | KeyCode::Char('h') => {
                self.adjust_env_knob(self.env_selected_knob, -1);
            }
            KeyCode::Enter => self.activate_env_item(self.env_selected_knob),
            KeyCode::PageUp => {
                self.env_scroll = self.env_scroll.saturating_sub(4);
            }
            KeyCode::PageDown => {
                self.env_scroll = self.env_scroll.saturating_add(4);
            }
            _ => {}
        }
    }

    pub fn render(&mut self, frame: &mut Frame) {
        self.hit_targets.clear();
        self.scroll_zones.clear();

        let area = frame.area();
        let outer = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(3), // Top header + clickable tabs
                Constraint::Min(8),    // Active tab body
                Constraint::Length(2), // Clean status & ergonomic guide bar
            ])
            .split(area);

        self.render_header(frame, outer[0]);

        match self.active_tab {
            Tab::Dashboard => dashboard::render(frame, outer[1], self),
            Tab::Metrics => metrics::render(frame, outer[1], self),
            Tab::Plots => plots::render(frame, outer[1], self),
            Tab::Demo => demo_view::render(frame, outer[1], self),
            Tab::Env => env_view::render(frame, outer[1], self),
        }

        self.render_footer(frame, outer[2]);

        if self.active_menu.is_some() {
            self.render_active_menu(frame, area);
        }
    }

    fn render_header(&mut self, frame: &mut Frame, area: Rect) {
        let rows = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Length(1), Constraint::Length(2)])
            .split(area);

        let ascii = self.is_ascii();
        let top = rows[0];

        // Right-aligned interactive buttons: [ Symbolica ▾ ]  [ Menu ]
        let menu_text = if ascii { " Menu " } else { " ☰ Menu " };
        let sym_text = if self.env_info.symbolica_licensed {
            if ascii {
                " Symbolica: ON "
            } else {
                " ✓ Symbolica "
            }
        } else {
            " Symbolica ▾ "
        };
        let menu_w = (unicode_width::UnicodeWidthStr::width(menu_text) as u16).min(top.width);
        let sym_w = (unicode_width::UnicodeWidthStr::width(sym_text) as u16)
            .min(top.width.saturating_sub(menu_w + 1));

        let menu_x = (top.x + top.width).saturating_sub(menu_w);
        let sym_x = menu_x.saturating_sub(sym_w + 1);

        // Left side: Brand + Mode button + Activity badge
        let left_limit = sym_x.saturating_sub(1);
        let mut x = top.x;

        let brand = " AutoLALA AE ";
        let brand_w = (brand.chars().count() as u16).min(left_limit.saturating_sub(x));
        if brand_w > 0 {
            frame.render_widget(
                Paragraph::new(Line::from(Span::styled(
                    brand,
                    Style::default()
                        .fg(Color::White)
                        .bg(Color::Blue)
                        .add_modifier(Modifier::BOLD),
                ))),
                Rect { x, y: top.y, width: brand_w, height: 1 },
            );
            x = x.saturating_add(brand_w + 1);
        }

        let (mode_txt, mode_bg) = match self.parallel_cfg.run_mode {
            RunMode::Quick => (" Quick ▾ ", Color::Cyan),
            RunMode::Full => (" Full ▾ ", Color::Magenta),
        };
        let mode_w = (mode_txt.chars().count() as u16).min(left_limit.saturating_sub(x));
        if mode_w > 0 {
            let mode_rect = Rect { x, y: top.y, width: mode_w, height: 1 };
            frame.render_widget(
                Paragraph::new(Line::from(Span::styled(
                    mode_txt,
                    Style::default()
                        .fg(Color::Black)
                        .bg(mode_bg)
                        .add_modifier(Modifier::BOLD),
                ))),
                mode_rect,
            );
            self.register_hit(mode_rect, HitTarget::OpenRunModeMenu);
            x = x.saturating_add(mode_w + 1);
        }

        let status_w = left_limit.saturating_sub(x);
        if status_w > 4 {
            let active_snapshot = self.active_run.as_ref().map(|run| {
                (
                    run.cancelling,
                    run.dataset,
                    format_duration(run.started_at.elapsed().as_secs_f64()),
                )
            });
            let demo_snapshot = self.demo_job.as_ref().map(|job| {
                (
                    job.kernel.clone(),
                    format_duration(job.started_at.elapsed().as_secs_f64()),
                )
            });

            if let Some((cancelling, run_ds, elapsed)) = active_snapshot {
                let stop_txt = if cancelling {
                    if ascii { " Stopping " } else { " ■ Stopping " }
                } else if ascii {
                    " X Stop "
                } else {
                    " ■ Stop "
                };
                let stop_w =
                    (unicode_width::UnicodeWidthStr::width(stop_txt) as u16).min(status_w);
                if stop_w > 0 {
                    let stop_rect = Rect { x, y: top.y, width: stop_w, height: 1 };
                    frame.render_widget(
                        Paragraph::new(Line::from(Span::styled(
                            stop_txt,
                            Style::default()
                                .fg(Color::White)
                                .bg(Color::Red)
                                .add_modifier(Modifier::BOLD),
                        ))),
                        stop_rect,
                    );
                    self.register_hit(stop_rect, HitTarget::StopActiveRun);
                    x = x.saturating_add(stop_w + 1);
                }
                let rem_w = left_limit.saturating_sub(x);
                if rem_w > 4 {
                    let (done, total) = self
                        .overviews
                        .get(&run_ds)
                        .map(|o| (o.completed_items(), o.total_items()))
                        .unwrap_or((0, 0));
                    let span = Span::styled(
                        format!(
                            " {} {} ({done}/{total}, {elapsed}) ",
                            self.spinner_frame(),
                            run_ds.short_name(),
                        ),
                        Style::default()
                            .fg(Color::Black)
                            .bg(Color::Yellow)
                            .add_modifier(Modifier::BOLD),
                    );
                    frame.render_widget(
                        Paragraph::new(Line::from(span)),
                        Rect { x, y: top.y, width: rem_w, height: 1 },
                    );
                }
            } else if let Some((kernel, elapsed)) = demo_snapshot {
                let stop_txt = if ascii { " X Stop " } else { " ■ Stop " };
                let stop_w =
                    (unicode_width::UnicodeWidthStr::width(stop_txt) as u16).min(status_w);
                if stop_w > 0 {
                    let stop_rect = Rect { x, y: top.y, width: stop_w, height: 1 };
                    frame.render_widget(
                        Paragraph::new(Line::from(Span::styled(
                            stop_txt,
                            Style::default()
                                .fg(Color::White)
                                .bg(Color::Red)
                                .add_modifier(Modifier::BOLD),
                        ))),
                        stop_rect,
                    );
                    self.register_hit(stop_rect, HitTarget::StopActiveRun);
                    x = x.saturating_add(stop_w + 1);
                }
                let rem_w = left_limit.saturating_sub(x);
                if rem_w > 4 {
                    let span = Span::styled(
                        format!(" {} Demo: {kernel} ({elapsed}) ", self.spinner_frame()),
                        Style::default()
                            .fg(Color::Black)
                            .bg(Color::LightCyan)
                            .add_modifier(Modifier::BOLD),
                    );
                    frame.render_widget(
                        Paragraph::new(Line::from(span)),
                        Rect { x, y: top.y, width: rem_w, height: 1 },
                    );
                }
            } else {
                let dot = if ascii { "*" } else { "●" };
                let span =
                    Span::styled(format!(" {dot} Ready "), Style::default().fg(Color::Green));
                frame.render_widget(
                    Paragraph::new(Line::from(span)),
                    Rect { x, y: top.y, width: status_w, height: 1 },
                );
            }
        }

        if sym_w > 0 && sym_x >= top.x {
            let sym_rect = Rect { x: sym_x, y: top.y, width: sym_w, height: 1 };
            let sym_style = if self.env_info.symbolica_licensed {
                Style::default()
                    .fg(Color::Black)
                    .bg(Color::Green)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default()
                    .fg(Color::Yellow)
                    .bg(Color::DarkGray)
                    .add_modifier(Modifier::BOLD)
            };
            frame.render_widget(
                Paragraph::new(Line::from(Span::styled(sym_text, sym_style))),
                sym_rect,
            );
            self.register_hit(sym_rect, HitTarget::OpenSymbolicaMenu);
        }

        if menu_w > 0 {
            let menu_rect = Rect { x: menu_x, y: top.y, width: menu_w, height: 1 };
            frame.render_widget(
                Paragraph::new(Line::from(Span::styled(
                    menu_text,
                    Style::default()
                        .fg(Color::Black)
                        .bg(Color::Cyan)
                        .add_modifier(Modifier::BOLD),
                ))),
                menu_rect,
            );
            self.register_hit(menu_rect, HitTarget::OpenMainMenu);
        }

        // Row 1-2: Clean clickable navigation tab bar with bottom rule
        let tab_block = Block::default()
            .borders(Borders::BOTTOM)
            .border_set(self.border_set())
            .border_style(Style::default().fg(Color::DarkGray));
        let tab_inner = tab_block.inner(rows[1]);
        frame.render_widget(tab_block, rows[1]);

        let divider = if ascii { " | " } else { " │ " };
        let mut tx = tab_inner.x.saturating_add(1);
        let t_right = tab_inner.x + tab_inner.width;
        for (i, &tab) in Tab::ALL.iter().enumerate() {
            if i > 0 {
                let dw = (divider.chars().count() as u16).min(t_right.saturating_sub(tx));
                if dw > 0 {
                    frame.render_widget(
                        Paragraph::new(Line::from(Span::styled(
                            divider,
                            Style::default().fg(Color::DarkGray),
                        ))),
                        Rect { x: tx, y: tab_inner.y, width: dw, height: 1 },
                    );
                    tx = tx.saturating_add(dw);
                }
            }
            let label = format!(" {} ", tab.title());
            let lw = (label.chars().count() as u16).min(t_right.saturating_sub(tx));
            if lw == 0 {
                break;
            }
            let is_active = tab == self.active_tab;
            let style = if is_active {
                Style::default()
                    .fg(Color::Black)
                    .bg(Color::Cyan)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(Color::Gray)
            };
            let rect = Rect { x: tx, y: tab_inner.y, width: lw, height: 1 };
            frame.render_widget(Paragraph::new(Line::from(Span::styled(label, style))), rect);
            self.register_hit(rect, HitTarget::Tab(tab));
            tx = tx.saturating_add(lw);
        }
    }

    fn render_footer(&mut self, frame: &mut Frame, area: Rect) {
        let rows = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Length(1), Constraint::Length(1)])
            .split(area);

        let caps = self.graphics.capabilities();
        let db_name = self
            .db_path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| "state.sqlite".to_string());
        let sep = if self.is_ascii() { " | " } else { " │ " };

        let mut status_spans = vec![
            Span::styled(" Renderer: ", Style::default().fg(Color::DarkGray)),
            Span::styled(
                format_graphics_label(caps.active_mode),
                Style::default()
                    .fg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(sep, Style::default().fg(Color::DarkGray)),
            Span::styled(
                format!(
                    "sim={}, analyzer={}",
                    self.parallel_cfg.sim_jobs, self.parallel_cfg.analyzer_jobs
                ),
                Style::default().fg(Color::Green),
            ),
            Span::styled(sep, Style::default().fg(Color::DarkGray)),
            Span::styled(format!("SQLite: {db_name}"), Style::default().fg(Color::LightBlue)),
        ];

        if let Some((msg, _)) = &self.toast {
            status_spans.push(Span::styled(sep, Style::default().fg(Color::DarkGray)));
            status_spans.push(Span::styled(
                msg.clone(),
                Style::default()
                    .fg(Color::Yellow)
                    .add_modifier(Modifier::BOLD),
            ));
        }

        frame.render_widget(Paragraph::new(Line::from(status_spans)), rows[0]);

        let guide = if self.is_ascii() {
            if area.width < 94 {
                " Up/Dn Select | Left/Right Action | Enter Confirm | Space Menu | Tab View "
            } else {
                " Up/Dn Select | Left/Right Action | Enter Confirm | Space Menu | Tab View | Mouse Click/Scroll "
            }
        } else if area.width < 94 {
            " ↑↓ Select • ←→ Action • Enter Confirm • Space Menu • Tab View • Mouse "
        } else {
            " ↑↓ Select  •  ←→ Action  •  Enter Confirm  •  Space Menu  •  Tab View  •  Mouse Click/Scroll "
        };
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(
                guide,
                Style::default().fg(Color::DarkGray),
            ))),
            rows[1],
        );
    }
}

fn rect_contains(rect: Rect, col: u16, row: u16) -> bool {
    col >= rect.x
        && col < rect.x.saturating_add(rect.width)
        && row >= rect.y
        && row < rect.y.saturating_add(rect.height)
}

pub(crate) fn render_mini_bar(ratio: f64, width: usize, ascii: bool) -> String {
    let clamped = ratio.clamp(0.0, 1.0);
    let filled = ((clamped * width as f64).round() as usize).min(width);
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

pub(crate) fn verdict_style(verdict: MetricVerdict) -> Style {
    match verdict {
        MetricVerdict::Match => Style::default()
            .fg(Color::Green)
            .add_modifier(Modifier::BOLD),
        MetricVerdict::WithinTolerance => Style::default()
            .fg(Color::LightGreen)
            .add_modifier(Modifier::BOLD),
        MetricVerdict::HostDependent => Style::default().fg(Color::Cyan),
        MetricVerdict::HardwareSpecific => Style::default().fg(Color::Magenta),
        MetricVerdict::Partial => Style::default()
            .fg(Color::Yellow)
            .add_modifier(Modifier::BOLD),
        MetricVerdict::Mismatch => Style::default()
            .fg(Color::Red)
            .add_modifier(Modifier::BOLD),
    }
}

pub(crate) fn stage_status_style(status: StageStatus) -> Style {
    match status {
        StageStatus::Completed => Style::default().fg(Color::Green),
        StageStatus::Running => Style::default()
            .fg(Color::Yellow)
            .add_modifier(Modifier::BOLD),
        StageStatus::Failed => Style::default()
            .fg(Color::Red)
            .add_modifier(Modifier::BOLD),
        StageStatus::Skipped => Style::default().fg(Color::Cyan),
        StageStatus::Pending => Style::default().fg(Color::DarkGray),
    }
}

pub(crate) fn stage_status_icon(
    status: StageStatus,
    ascii: bool,
    spinner: &'static str,
) -> &'static str {
    match status {
        StageStatus::Completed => {
            if ascii { "[OK]" } else { "✓" }
        }
        StageStatus::Running => spinner,
        StageStatus::Failed => {
            if ascii { "[!!]" } else { "✗" }
        }
        StageStatus::Skipped => {
            if ascii { "[--]" } else { "↷" }
        }
        StageStatus::Pending => {
            if ascii { "[  ]" } else { "○" }
        }
    }
}

pub(crate) fn format_graphics_label(mode: GraphicsMode) -> &'static str {
    match mode {
        GraphicsMode::Auto => "Auto",
        GraphicsMode::Kitty => "Kitty",
        GraphicsMode::Sixel => "Sixel",
        GraphicsMode::Iterm2 => "iTerm2",
        GraphicsMode::Halfblocks => "Halfblocks",
        GraphicsMode::Braille => "Braille",
        GraphicsMode::Ascii => "ASCII",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::license::LicenseRequestKind;
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;

    fn make_test_app(mode: GraphicsMode) -> App {
        let env_info = crate::env::detect_environment(None, None);
        let cfg = config::default_parallel_config(&env_info);
        let db = StateDb::open_in_memory().expect("in-memory sqlite");
        let gfx = GraphicsEngine::detect(mode, false);
        App::new(
            env_info,
            cfg,
            db,
            PathBuf::from(":memory:"),
            gfx,
            vec!["test warning".to_string()],
        )
    }

    fn buffer_text(terminal: &Terminal<TestBackend>) -> String {
        let buf = terminal.backend().buffer();
        let mut out = String::new();
        for y in 0..buf.area.height {
            for x in 0..buf.area.width {
                out.push_str(buf[(x, y)].symbol());
            }
            out.push('\n');
        }
        out
    }

    #[test]
    fn renders_all_five_tabs_at_80x24_and_120x36_unicode_and_ascii() {
        for mode in [GraphicsMode::Halfblocks, GraphicsMode::Ascii] {
            for (w, h) in [(80, 24), (120, 36)] {
                let mut app = make_test_app(mode);
                let backend = TestBackend::new(w, h);
                let mut terminal = Terminal::new(backend).expect("test terminal");

                for &tab in &Tab::ALL {
                    app.active_tab = tab;
                    terminal.draw(|frame| app.render(frame)).expect("draw tab");
                    let txt = buffer_text(&terminal);
                    assert!(txt.contains("AutoLALA AE"), "header missing at {w}x{h}");
                    assert!(txt.contains("Menu"), "menu button missing at {w}x{h}");
                }
            }
        }
    }

    #[test]
    fn renders_all_menus_and_symbolica_api_forms_at_80x24_without_clipping() {
        let mut app = make_test_app(GraphicsMode::Halfblocks);
        let backend = TestBackend::new(80, 24);
        let mut terminal = Terminal::new(backend).expect("test terminal");

        // 1. Main menu
        app.open_main_menu();
        terminal.draw(|f| app.render(f)).expect("draw main menu");
        let txt = buffer_text(&terminal);
        assert!(txt.contains("Symbolica License Setup"));
        assert!(txt.contains("Graphics Renderer"));

        // 2. Symbolica API menu (zero static instruction walls!)
        app.open_symbolica_menu();
        terminal.draw(|f| app.render(f)).expect("draw symbolica menu");
        let txt = buffer_text(&terminal);
        assert!(txt.contains("Request Free Hobbyist Key"));
        assert!(txt.contains("Request Free 30-Day Trial Key"));
        assert!(txt.contains("Continue Offline"));
        assert!(!txt.contains("https://symbolica.io/docs"));

        // 3. Symbolica API Hobbyist form
        app.active_menu = Some(ActiveMenu::Symbolica(SymbolicaMenu::Form {
            kind: LicenseRequestKind::Hobbyist,
            focus: 0,
            name: "Ada".to_string(),
            email: "ada@example.edu".to_string(),
            company: String::new(),
            error: None,
        }));
        terminal.draw(|f| app.render(f)).expect("draw hobbyist form");
        let txt = buffer_text(&terminal);
        assert!(txt.contains("Full Name"));
        assert!(txt.contains("Email Address"));
        assert!(txt.contains("Request Hobbyist Key"));

        // 4. Renderer menu
        app.open_renderer_menu();
        terminal.draw(|f| app.render(f)).expect("draw renderer menu");
        let txt = buffer_text(&terminal);
        assert!(txt.contains("Kitty Graphics Protocol"));
        assert!(txt.contains("7-bit ASCII Art"));
    }

    #[test]
    fn menu_navigation_and_mouse_clicks_work_ergonomically() {
        let mut app = make_test_app(GraphicsMode::Halfblocks);
        let backend = TestBackend::new(120, 36);
        let mut terminal = Terminal::new(backend).expect("test terminal");
        terminal.draw(|f| app.render(f)).expect("initial draw");

        // Clicking Settings tab switches to Tab::Env
        let settings_rect = app
            .hit_targets
            .iter()
            .find(|(_, t)| *t == HitTarget::Tab(Tab::Env))
            .map(|(r, _)| *r)
            .expect("Settings tab hit target");
        app.handle_mouse(MouseEvent {
            kind: MouseEventKind::Down(MouseButton::Left),
            column: settings_rect.x + 1,
            row: settings_rect.y,
            modifiers: KeyModifiers::NONE,
        });
        assert_eq!(app.active_tab, Tab::Env);

        // Adjust sim_jobs via Left/Right arrows on Settings menu
        let before = app.parallel_cfg.sim_jobs;
        app.handle_key(KeyEvent::new(KeyCode::Right, KeyModifiers::NONE));
        assert!(app.parallel_cfg.sim_jobs >= before);

        // Open main menu via Space, navigate down, Esc closes cleanly
        app.handle_key(KeyEvent::new(KeyCode::Char(' '), KeyModifiers::NONE));
        assert!(matches!(app.active_menu, Some(ActiveMenu::Main { selected: 0 })));
        app.handle_key(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE));
        assert!(matches!(app.active_menu, Some(ActiveMenu::Main { selected: 1 })));
        app.handle_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
        assert!(app.active_menu.is_none());
    }

    #[test]
    fn settings_click_arrows_modal_backdrop_and_utf8_key_are_safe() {
        let mut app = make_test_app(GraphicsMode::Halfblocks);
        let backend = TestBackend::new(100, 30);
        let mut terminal = Terminal::new(backend).expect("test terminal");

        // 1. Settings tab: clicking ▶ and ◀ must hit EnvDelta (not EnvItem!)
        app.active_tab = Tab::Env;
        terminal.draw(|f| app.render(f)).expect("draw env");
        let inc_rect = app
            .hit_targets
            .iter()
            .rev()
            .find(|(_, t)| *t == HitTarget::EnvDelta(0, 1))
            .map(|(r, _)| *r)
            .expect("sim_jobs increment hit target");
        let before = app.parallel_cfg.sim_jobs;
        app.handle_mouse(MouseEvent {
            kind: MouseEventKind::Down(MouseButton::Left),
            column: inc_rect.x,
            row: inc_rect.y,
            modifiers: KeyModifiers::NONE,
        });
        assert!(app.parallel_cfg.sim_jobs >= before);

        let dec_rect = app
            .hit_targets
            .iter()
            .rev()
            .find(|(_, t)| *t == HitTarget::EnvDelta(0, -1))
            .map(|(r, _)| *r)
            .expect("sim_jobs decrement hit target");
        let after_inc = app.parallel_cfg.sim_jobs;
        app.handle_mouse(MouseEvent {
            kind: MouseEventKind::Down(MouseButton::Left),
            column: dec_rect.x,
            row: dec_rect.y,
            modifiers: KeyModifiers::NONE,
        });
        assert!(app.parallel_cfg.sim_jobs <= after_inc);

        // 2. Modal backdrop click stays open; outside click closes cleanly; UTF-8 keys never panic
        app.active_menu = Some(ActiveMenu::Symbolica(SymbolicaMenu::EnterKey {
            key: "🔑密钥-long-unicode-license-key-123456".to_string(),
            focus: 0,
            notice: None,
            error: None,
        }));
        terminal.draw(|f| app.render(f)).expect("draw enter key with utf8");
        let backdrop = app
            .hit_targets
            .iter()
            .find(|(_, t)| *t == HitTarget::ModalBackdrop)
            .map(|(r, _)| *r)
            .expect("modal backdrop hit target");
        // Click top border inside popup -> must NOT close!
        app.handle_mouse(MouseEvent {
            kind: MouseEventKind::Down(MouseButton::Left),
            column: backdrop.x,
            row: backdrop.y,
            modifiers: KeyModifiers::NONE,
        });
        assert!(app.active_menu.is_some(), "clicking popup border must keep form open");
        // Click top-left corner outside popup -> closes cleanly
        app.handle_mouse(MouseEvent {
            kind: MouseEventKind::Down(MouseButton::Left),
            column: 0,
            row: 0,
            modifiers: KeyModifiers::NONE,
        });
        assert!(app.active_menu.is_none());
    }

    #[test]
    fn fuzz_all_tabs_menus_clicks_and_tiny_resizes_never_panic() {
        let mut app = make_test_app(GraphicsMode::Halfblocks);
        let sizes = [(40u16, 12u16), (60, 16), (80, 24), (100, 30), (140, 42)];

        // Render every tab and every popup menu across extreme sizes
        for (w, h) in sizes {
            let mut terminal = Terminal::new(TestBackend::new(w, h)).expect("test term");
            for &tab in &Tab::ALL {
                app.active_tab = tab;
                app.active_menu = None;
                terminal.draw(|f| app.render(f)).expect("draw tab");
            }
            for menu in [
                ActiveMenu::Main { selected: 0 },
                ActiveMenu::RunMode { selected: 0 },
                ActiveMenu::Renderer { selected: 0 },
                ActiveMenu::DatasetPicker { selected: 0 },
                ActiveMenu::DemoAssoc { selected: 0 },
                ActiveMenu::DemoBlock { selected: 0 },
                ActiveMenu::ConfirmReset {
                    dataset: DatasetId::FaAccuracy,
                    selected: 1,
                },
                ActiveMenu::ConfirmQuit { selected: 1 },
                ActiveMenu::Symbolica(SymbolicaMenu::Choices {
                    selected: 0,
                    notice: None,
                }),
                ActiveMenu::Symbolica(SymbolicaMenu::Form {
                    kind: LicenseRequestKind::Trial,
                    focus: 0,
                    name: "Test".to_string(),
                    email: "t@e.edu".to_string(),
                    company: "Uni".to_string(),
                    error: None,
                }),
                ActiveMenu::Symbolica(SymbolicaMenu::Pending {
                    kind: LicenseRequestKind::Hobbyist,
                    email: "t@e.edu".to_string(),
                }),
                ActiveMenu::Symbolica(SymbolicaMenu::EnterKey {
                    key: "abc-def-1234567890".to_string(),
                    focus: 0,
                    notice: None,
                    error: None,
                }),
            ] {
                app.active_menu = Some(menu);
                terminal.draw(|f| app.render(f)).expect("draw menu");
            }
            app.active_menu = None;
        }

        // Deterministic 400-step randomized fuzzing of keys, clicks, scrolls, and resizes
        let mut rng: u64 = 0x5EED_CAFE_BABE_1234;
        let mut next_u64 = || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            rng
        };

        let keys = [
            KeyCode::Up,
            KeyCode::Down,
            KeyCode::Left,
            KeyCode::Right,
            KeyCode::Tab,
            KeyCode::BackTab,
            KeyCode::Esc,
            KeyCode::Char(' '),
            KeyCode::Char('1'),
            KeyCode::Char('2'),
            KeyCode::Char('3'),
            KeyCode::Char('4'),
            KeyCode::Char('5'),
            KeyCode::Char('g'),
            KeyCode::Char('L'),
            KeyCode::Char('m'),
            KeyCode::Char('r'),
            KeyCode::Char('c'),
            KeyCode::PageUp,
            KeyCode::PageDown,
            KeyCode::Backspace,
            KeyCode::Char('a'),
        ];

        for step in 0..400 {
            let (w, h) = sizes[(next_u64() as usize) % sizes.len()];
            let mut terminal = Terminal::new(TestBackend::new(w, h)).expect("fuzz term");
            terminal.draw(|f| app.render(f)).expect("fuzz draw");
            match step % 4 {
                0 => {
                    let k = keys[(next_u64() as usize) % keys.len()];
                    app.handle_key(KeyEvent::new(k, KeyModifiers::NONE));
                }
                1 => {
                    let col = (next_u64() as u16) % w;
                    let row = (next_u64() as u16) % h;
                    app.handle_mouse(MouseEvent {
                        kind: MouseEventKind::Down(MouseButton::Left),
                        column: col,
                        row,
                        modifiers: KeyModifiers::NONE,
                    });
                }
                2 => {
                    let kind = if next_u64() & 1 == 0 {
                        MouseEventKind::ScrollUp
                    } else {
                        MouseEventKind::ScrollDown
                    };
                    app.handle_mouse(MouseEvent {
                        kind,
                        column: (next_u64() as u16) % w,
                        row: (next_u64() as u16) % h,
                        modifiers: KeyModifiers::NONE,
                    });
                }
                _ => {
                    app.on_tick();
                    app.poll_background_events();
                }
            }
            // Don't accidentally launch heavy subprocesses or exit during the fuzz loop
            if app.active_run.is_some() {
                app.cancel_active_run();
                app.shutdown();
            }
            if app.demo_job.is_some() {
                app.stop_demo_derivation();
            }
            app.should_quit = false;
        }
    }
}
