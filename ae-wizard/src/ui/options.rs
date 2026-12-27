//! Settings, runs of one dataset, and the machine. A normal run needs none of them.

use crossterm::event::KeyCode;
use ratatui::Frame;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::text::Line;

use super::app::{App, Question, Screen};
use super::widgets::{Hint, Hits, Scroll, cut, hint, list, mode_name, panel, paragraph};
use crate::env::format_env_report;
use crate::session::{self, Scope};
use crate::types::{DatasetId, GraphicsMode};

const SIDE_BY_SIDE: u16 = 110;
const LABEL_WIDTH: usize = 29;
/// Choices for the threads of the multithreaded kernels. The paper uses 2, 4 and 8.
const THREADS: [&[usize]; 3] = [&[2], &[2, 4], &[2, 4, 8]];

#[derive(Debug, Default)]
pub struct Options {
    pub row: usize,
    pub scroll: Scroll,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Row {
    Scope,
    Dataset(DatasetId),
    SimJobs,
    AnalyzerJobs,
    Threads,
    KeepTraces,
    Pictures,
    License,
    Machine,
}

const ROWS: [Row; 13] = [
    Row::Scope,
    Row::Dataset(DatasetId::ALL[0]),
    Row::Dataset(DatasetId::ALL[1]),
    Row::Dataset(DatasetId::ALL[2]),
    Row::Dataset(DatasetId::ALL[3]),
    Row::Dataset(DatasetId::ALL[4]),
    Row::SimJobs,
    Row::AnalyzerJobs,
    Row::Threads,
    Row::KeepTraces,
    Row::Pictures,
    Row::License,
    Row::Machine,
];

impl Row {
    const fn label(self) -> &'static str {
        match self {
            Self::Scope => "What to run",
            Self::Dataset(dataset) => dataset.display_name(),
            Self::SimJobs => "Simulations at the same time",
            Self::AnalyzerJobs => "Derivations at the same time",
            Self::Threads => "Threads of Figure 9",
            Self::KeepTraces => "Keep the memory traces",
            Self::Pictures => "Picture style",
            Self::License => "Symbolica license",
            Self::Machine => "This machine",
        }
    }

    fn value(self, app: &App) -> String {
        match self {
            Self::Scope => app.scope.label().to_string(),
            Self::Dataset(dataset) => {
                let steps = app.estimate.steps.iter().filter(|s| s.step.dataset == dataset);
                let state = |done, total| match done {
                    0 => "not run".to_string(),
                    _ if done == total => "done".to_string(),
                    _ => format!("{done} of {total}"),
                };
                steps
                    .map(|s| {
                        format!(
                            "{}: {}",
                            mode_name(s.step.mode),
                            state(s.done_items, s.total_items)
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(", ")
            }
            Self::SimJobs => app.cfg.sim_jobs.to_string(),
            Self::AnalyzerJobs => app.cfg.analyzer_jobs.to_string(),
            Self::Threads => {
                let threads: Vec<String> =
                    app.cfg.parallel_hw_threads.iter().map(usize::to_string).collect();
                threads.join(", ")
            }
            Self::KeepTraces => if app.cfg.keep_large_traces { "yes" } else { "no" }.to_string(),
            Self::Pictures if app.pictures == GraphicsMode::Auto => {
                format!("auto ({})", app.graphics.capabilities().active_mode)
            }
            Self::Pictures => app.pictures.to_string(),
            Self::License if app.env.symbolica_licensed => "active".to_string(),
            Self::License => "none (not necessary)".to_string(),
            Self::Machine => cut(&app.env.cpu_model, 40),
        }
    }

    fn help(self, app: &App) -> String {
        match self {
            Self::Scope => "The quick check uses some kernels and gives first results in minutes. The full run uses all kernels of the paper. The default does both.".to_string(),
            Self::Dataset(dataset) => {
                let items = app.report.iter().flat_map(|r| &r.items).filter(|i| i.dataset == dataset);
                let names: Vec<&str> = items.map(|i| i.name).collect();
                format!(
                    "Data for: {}.\nEnter runs only this dataset, with the selection of \"What to run\". Finished items do not run again. x deletes the results of this dataset.",
                    names.join(", ")
                )
            }
            Self::SimJobs => "Number of simulators that run at the same time. Each one needs up to 2 GiB of memory.".to_string(),
            Self::AnalyzerJobs => "Number of derivations that run at the same time. Without a Symbolica license, only one can run.".to_string(),
            Self::Threads => "Thread counts of the multithreaded kernels. The paper uses 2, 4 and 8. Use only counts up to the number of processor cores.".to_string(),
            Self::KeepTraces => "The full run writes about 95 GB of memory traces for Figure 9, and at most 17 GB at the same time. The program deletes them after use, unless you keep them.".to_string(),
            Self::Pictures => "How the terminal shows the figures: as images (\"kitty\", \"sixel\" or \"iterm2\") or as charts of characters (\"halfblocks\", \"braille\" or \"ascii\"). If a figure is not visible, select \"braille\". \"ascii\" also limits all screens to 7-bit characters.".to_string(),
            Self::License => "You do not need a license. A license only allows several derivations at the same time. Press Enter to enter a key, to request one, or to remove it.".to_string(),
            Self::Machine => format_env_report(&app.env, &app.cfg),
        }
    }

    const fn is_choice(self) -> bool {
        !matches!(self, Self::Dataset(_) | Self::License | Self::Machine)
    }
}

/// The next element after `current` in the direction of `forward`, without wrapping around.
fn neighbor<T: PartialEq + Copy>(choices: &[T], current: T, forward: bool) -> T {
    let i = choices.iter().position(|c| *c == current).unwrap_or(0);
    let i = if forward { (i + 1).min(choices.len() - 1) } else { i.saturating_sub(1) };
    choices[i]
}

fn change(app: &mut App, row: Row, forward: bool) {
    let step = |value: usize, max: usize| {
        if forward { (value + 1).min(max.max(1)) } else { value.saturating_sub(1).max(1) }
    };
    match row {
        Row::Scope => app.set_scope(neighbor(&Scope::ALL, app.scope, forward)),
        Row::SimJobs => {
            let jobs = step(app.cfg.sim_jobs, app.env.logical_cores);
            app.change(|cfg| cfg.sim_jobs = jobs);
        }
        Row::AnalyzerJobs if !app.env.symbolica_licensed => {
            app.say("Without a Symbolica license, only one derivation can run at a time.");
        }
        Row::AnalyzerJobs => {
            let jobs = step(app.cfg.analyzer_jobs, app.env.physical_cores);
            app.change(|cfg| cfg.analyzer_jobs = jobs);
        }
        Row::Threads => {
            let threads =
                neighbor(&THREADS, app.cfg.parallel_hw_threads.as_slice(), forward).to_vec();
            app.change(|cfg| cfg.parallel_hw_threads.clone_from(&threads));
        }
        Row::KeepTraces => {
            let keep = !app.cfg.keep_large_traces;
            app.change(|cfg| cfg.keep_large_traces = keep);
        }
        Row::Pictures => {
            const STYLES: [GraphicsMode; 7] = [
                GraphicsMode::Auto,
                GraphicsMode::Kitty,
                GraphicsMode::Sixel,
                GraphicsMode::Iterm2,
                GraphicsMode::Halfblocks,
                GraphicsMode::Braille,
                GraphicsMode::Ascii,
            ];
            app.set_pictures(neighbor(&STYLES, app.pictures, forward));
        }
        Row::Dataset(_) | Row::License | Row::Machine => {}
    }
}

pub fn on_key(app: &mut App, code: KeyCode) {
    let row = ROWS[app.options.row];
    match (code, row) {
        (KeyCode::Esc, _) => app.open(Screen::Home),
        (KeyCode::Up, _) => {
            app.options.row = app.options.row.saturating_sub(1);
            app.options.scroll.reset();
        }
        (KeyCode::Down, _) => {
            app.options.row = (app.options.row + 1).min(ROWS.len() - 1);
            app.options.scroll.reset();
        }
        (KeyCode::Enter, Row::Dataset(dataset)) => app.start(session::plan(app.scope, &[dataset])),
        (KeyCode::Char('x') | KeyCode::Delete, Row::Dataset(dataset)) => {
            if app.run.is_some() {
                app.say("A run is active. It must end before you can delete results.");
            } else {
                app.ask(Question::Delete(dataset));
            }
        }
        (KeyCode::Enter, Row::License) => {
            if app.run.is_some() || app.demo.is_running() {
                app.say(
                    "A derivation can be active. It must end before you can change the license.",
                );
            } else {
                app.license.reset();
                app.open(Screen::License);
            }
        }
        (KeyCode::Left, _) => change(app, row, false),
        (KeyCode::Right, _) => change(app, row, true),
        _ => app.options.scroll.on_key(code),
    }
}

pub fn draw(app: &mut App, frame: &mut Frame, area: Rect, hits: &mut Hits) -> Vec<Hint> {
    let row = ROWS[app.options.row];
    let [list_area, panel_area] = if area.width >= SIDE_BY_SIDE {
        Layout::horizontal([Constraint::Percentage(50), Constraint::Fill(1)]).areas(area)
    } else {
        let height = (ROWS.len() as u16 + 1).min(area.height.saturating_sub(5));
        Layout::vertical([Constraint::Length(height), Constraint::Fill(1)]).areas(area)
    };
    let width = usize::from(list_area.width).saturating_sub(2);
    let [title, rows_area] =
        Layout::vertical([Constraint::Length(1), Constraint::Fill(1)]).areas(list_area);
    frame.render_widget(cut("Options (not necessary for a normal run)", width), title);
    let rows = ROWS
        .iter()
        .map(|r| {
            let (value, arrows) = (r.value(app), *r == row && r.is_choice());
            let value = if arrows { format!("< {value} >") } else { value };
            Line::from(cut(&format!("{:<LABEL_WIDTH$} {value}", r.label()), width))
        })
        .collect();
    list(frame, rows_area, rows, Some(app.options.row), 0, hits);
    let lines = paragraph(&row.help(app), panel_area.width.into());
    panel(frame, panel_area, row.label().into(), &lines, &mut app.options.scroll);

    let mut hints = vec![hint("Esc", "Back", KeyCode::Esc)];
    match row {
        Row::Dataset(_) => {
            hints.push(hint("Enter", "Run", KeyCode::Enter));
            hints.push(hint("x", "Delete results", KeyCode::Char('x')));
        }
        Row::License => hints.push(hint("Enter", "Open", KeyCode::Enter)),
        Row::Machine => hints.push(hint("PgDn", "Scroll", KeyCode::PageDown)),
        _ => hints.push(hint("Left/Right", "Change", KeyCode::Right)),
    }
    hints.push(hint("Up/Down", "Select", KeyCode::Down));
    hints
}
