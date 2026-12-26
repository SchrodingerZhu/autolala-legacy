//! First screen: the button that runs everything, and the tables and figures of the paper.

use crossterm::event::KeyCode;
use ratatui::Frame;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::Stylize;
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use unicode_width::UnicodeWidthStr;

use super::app::{App, Question, Screen};
use super::widgets::{
    ALERT, Click, Hint, Hits, Scroll, button, cut, hint, list, mode_name, panel, paragraph,
    progress_bar, result_table, status_style, step_name,
};
use crate::headless::approximate_duration;
use crate::report::{Item, Report, Status};
use crate::session::Scope;

/// From this width, the text is next to the list and not below it.
const SIDE_BY_SIDE: u16 = 150;
/// Smallest width of the text next to the list.
const MIN_PANEL_WIDTH: u16 = 70;
/// From this height, there is room for the longer texts above the list.
const TALL: u16 = 32;
const MIN_PANEL: u16 = 4;

#[derive(Debug, Default)]
pub struct Home {
    /// 0 is the button. The items of the report follow.
    pub row: usize,
    pub scroll: Scroll,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Action {
    Start,
    Continue,
    RunAgain,
    Stop,
    Wait,
}

fn action(app: &App) -> Action {
    if let Some(run) = &app.run {
        return if run.stopping { Action::Wait } else { Action::Stop };
    }
    let estimate = app.selected_estimate();
    match estimate.done_items() {
        0 => Action::Start,
        done if done < estimate.total_items() => Action::Continue,
        _ => Action::RunAgain,
    }
}

fn button_label(app: &App) -> &'static str {
    match (action(app), app.scope) {
        (Action::Start, Scope::Everything) => "Run everything",
        (Action::Start, Scope::Quick) => "Run the quick check",
        (Action::Start, Scope::Full) => "Run the full data",
        (Action::Continue, _) => "Continue",
        (Action::RunAgain, _) => "Run again",
        (Action::Stop, _) => "Stop",
        (Action::Wait, _) => "Stopping...",
    }
}

pub fn on_key(app: &mut App, code: KeyCode) {
    let last = app.report.as_ref().map_or(0, |r| r.items.len());
    let row = app.home.row;
    match code {
        KeyCode::Up | KeyCode::Down => {
            app.home.row =
                if code == KeyCode::Up { row.saturating_sub(1) } else { (row + 1).min(last) };
            app.home.scroll.reset();
        }
        KeyCode::Enter if row > 0 => {
            app.detail.reset();
            app.open(Screen::Detail);
        }
        KeyCode::Enter => match action(app) {
            Action::Start | Action::Continue => app.start(app.selected_steps()),
            Action::RunAgain => app.ask(Question::RunAgain),
            Action::Stop => app.ask(Question::Stop),
            Action::Wait => {}
        },
        _ => app.home.scroll.on_key(code),
    }
}

/// `first results in about 2 min, all results in about 1 h 50 min`.
fn time_text(app: &App) -> String {
    let estimate = app.selected_estimate();
    let all = app.seconds_left();
    let elapsed = estimate.remaining_seconds() - all;
    let first = estimate.first_results_seconds() - elapsed;
    if first >= 1.0 && all > first + 1.0 {
        format!(
            "first results in about {}, all results in about {}",
            approximate_duration(first),
            approximate_duration(all)
        )
    } else {
        format!("about {}", approximate_duration(all))
    }
}

/// Lines above the button and the text next to it.
struct Summary {
    above: Vec<Line<'static>>,
    beside: String,
}

/// Number of failures and the last one, in one line.
fn failure_summary(app: &App, width: usize) -> Option<Line<'static>> {
    let last = app.failures.first()?;
    let count = app.failures.len();
    let noun = if count == 1 { "item" } else { "items" };
    Some(Line::from(cut(&format!("{count} {noun} FAILED. Last: {last}"), width)).style(ALERT))
}

fn run_summary(app: &App, width: usize) -> Option<Summary> {
    let run = app.run.as_ref()?;
    let name = run.steps.get(run.current).map(|s| step_name(*s)).unwrap_or_default();
    let step = format!("Step {} of {}: {name}", run.current + 1, run.steps.len());
    let mut above = vec![Line::from(cut(&step, width)), Line::from(cut(&run.activity, width))];
    above.extend(paragraph(&format!("Time left: {}.", time_text(app)), width));

    let total = app.selected_estimate().total_seconds();
    let ratio = if total > 0.0 { 1.0 - app.seconds_left() / total } else { 1.0 };
    let percent = format!(" {:.0} %", (100.0 * ratio).clamp(0.0, 99.0));
    let room = width.saturating_sub(button_label(app).len() + 6 + percent.len());

    Some(Summary { above, beside: format!("{}{percent}", progress_bar(ratio, room.min(60))) })
}

fn idle_summary(app: &App, width: usize, tall: bool) -> Summary {
    let mut above = Vec::new();
    let machine =
        format!("Machine: {} ({} hardware threads)", app.env.cpu_model, app.env.logical_cores);
    let report = app.report.as_ref().filter(|r| r.items.iter().any(|i| i.status != Status::NotRun));
    if let Some(report) = report {
        above.extend(paragraph(&report.headline(), width).into_iter().map(|l| l.bold()));
        if tall && let Some(note) = report.note() {
            above.extend(paragraph(note, width));
        }
        if let Some(html) = &app.html {
            above.extend(paragraph(&format!("Full report: {}", html.display()), width));
        }
    } else {
        above.extend(paragraph(
            "This program runs the experiments of the paper and compares the results with the paper.",
            width,
        ));
    }
    if report.is_none() || tall {
        above.push(Line::from(cut(&machine, width)));
    }
    let estimate = app.selected_estimate();
    let beside = match action(app) {
        Action::Start => {
            above.extend(paragraph(&format!("Time: {}.", time_text(app)), width));
            "Press Enter to start.".to_string()
        }
        Action::Continue => format!(
            "{} of {} items done, about {} left.",
            estimate.done_items(),
            estimate.total_items(),
            approximate_duration(estimate.remaining_seconds())
        ),
        _ if app.scope == Scope::Quick => {
            "The quick check is complete. The options (o) offer the full run.".to_string()
        }
        _ => "All results are complete.".to_string(),
    };
    Summary { above, beside }
}

pub fn draw(app: &mut App, frame: &mut Frame, area: Rect, hits: &mut Hits) -> Vec<Hint> {
    let width = usize::from(area.width);
    let tall = area.height >= TALL;
    let Summary { mut above, beside } =
        run_summary(app, width).unwrap_or_else(|| idle_summary(app, width, tall));
    let mut below = Vec::from_iter(failure_summary(app, width));
    above.insert(0, Line::from("AutoLALA artifact".bold()));
    if tall {
        above.insert(1, Line::default());
        above.push(Line::default());
        below.push(Line::default());
    }
    let [above_area, button_area, below_area, main] = Layout::vertical([
        Constraint::Length(above.len() as u16),
        Constraint::Length(1),
        Constraint::Length(below.len() as u16),
        Constraint::Fill(1),
    ])
    .areas(area);
    frame.render_widget(Paragraph::new(above), above_area);
    frame.render_widget(Paragraph::new(below), below_area);
    let button = button(button_label(app), app.home.row == 0);
    hits.push((Rect { width: button.width() as u16, ..button_area }, Click::Row(0)));
    let beside = cut(&beside, width.saturating_sub(button.width() + 2));
    frame.render_widget(Line::from(vec![button, "  ".into(), beside.into()]), button_area);

    let items = app.report.as_ref().map_or(&[][..], |r| &r.items);
    let [list_area, panel_area] = if area.width >= SIDE_BY_SIDE {
        let columns = items.iter().map(|i| i.title.width() + i.coverage.width()).max().unwrap_or(0);
        let list = (ITEM_COLUMNS + columns + 3) as u16;
        Layout::horizontal([
            Constraint::Length(list.min(area.width - MIN_PANEL_WIDTH)),
            Constraint::Fill(1),
        ])
        .spacing(2)
        .areas(main)
    } else {
        let rows = (items.len().max(1) as u16).min(main.height.saturating_sub(MIN_PANEL));
        Layout::vertical([Constraint::Length(rows), Constraint::Fill(1)]).areas(main)
    };
    let list_width = usize::from(list_area.width).saturating_sub(2);
    let lines: Vec<Line> = items.iter().map(|i| item_row(i, list_width)).collect();
    if lines.is_empty() {
        frame.render_widget("Reading the earlier results...", list_area);
    }
    list(frame, list_area, lines, app.home.row.checked_sub(1), 1, hits);

    let panel_width = usize::from(panel_area.width);
    let (title, lines) = match app.selected_item() {
        Some(item) => {
            let mut lines = item_text(item, panel_width);
            if !item.figures.is_empty() {
                lines.extend(paragraph("Press Enter for the figures.", panel_width));
            }
            (item_title(item), lines)
        }
        None => ("Overview".into(), overview(app, panel_width, tall)),
    };
    panel(frame, panel_area, title, &lines, &mut app.home.scroll);

    let enter = match action(app) {
        _ if app.home.row > 0 => "Open",
        Action::Start => "Start",
        _ => button_label(app),
    };
    vec![
        hint("Enter", enter, KeyCode::Enter),
        hint("Up/Down", "Select", KeyCode::Down),
        hint("o", "Options", KeyCode::Char('o')),
        hint("d", "Example", KeyCode::Char('d')),
    ]
}

/// Width of the status and the name of an item in the list.
const ITEM_COLUMNS: usize = 28;

fn item_row(item: &Item, width: usize) -> Line<'static> {
    let status = Span::styled(format!("{:<11} ", item.status.label()), status_style(item.status));
    let name = format!("{:<15} ", item.name);
    let mut left = width.saturating_sub(ITEM_COLUMNS);
    let title = cut(item.title, left);
    left -= title.width();
    let coverage = if left > item.coverage.width() {
        format!("{:>left$}", item.coverage.trim_end_matches('.'))
    } else {
        String::new()
    };
    Line::from(vec![status, name.into(), title.into(), coverage.into()])
}

pub fn item_title(item: &Item) -> Span<'static> {
    Span::raw(format!("{}: {}", item.name, item.title))
}

/// Result, explanation and tables of an item.
pub fn item_text(item: &Item, width: usize) -> Vec<Line<'static>> {
    let mut lines =
        paragraph(&format!("{}: {}", item.status.label(), item.status.meaning()), width);
    lines[0].style = status_style(item.status);
    if let Some(mode) = item.mode {
        lines.extend(paragraph(&format!("Data: {}, {}", mode_name(mode), item.coverage), width));
    }
    lines.extend(paragraph(&item.explanation, width));
    for table in &item.tables {
        lines.push(Line::default());
        lines.extend(result_table(table, width));
    }
    lines.push(Line::default());
    lines
}

/// The first lines of a message that can be very long.
fn start_of(message: &str, width: usize) -> impl Iterator<Item = Line<'static>> {
    const MAX_LINES: usize = 3;
    paragraph(&cut(message, MAX_LINES * width.saturating_sub(8)), width).into_iter()
}

/// Text next to the list while the button is selected.
fn overview(app: &App, width: usize, tall: bool) -> Vec<Line<'static>> {
    let mut lines = Vec::new();
    let running = app.run.is_some();
    let report = app.report.as_ref();
    if let Some(report) = report.filter(|_| running) {
        lines.extend(paragraph(&format!("Results so far: {}", report.headline()), width));
    }
    for failure in &app.failures {
        lines.extend(start_of(&format!("FAILED: {failure}"), width).map(|l| l.style(ALERT)));
    }
    for warning in &app.warnings {
        lines.extend(start_of(&format!("Warning: {warning}"), width));
    }
    if !app.failures.is_empty() {
        let log = app.env.work_dir.join("ae-wizard.log");
        lines.extend(paragraph(&format!("Complete messages: {}", log.display()), width));
    }
    if let Some(note) = report.and_then(Report::note).filter(|_| running || !tall) {
        lines.extend(paragraph(note, width));
    }
    if action(app) == Action::Start {
        lines.extend(paragraph(
            "Nothing else is necessary. You can stop at any time and continue later. The list shows the tables and figures of the paper. Select a row to see its comparison.",
            width,
        ));
    }
    if !lines.is_empty() {
        lines.push(Line::default());
    }
    lines.push(Line::from("Steps".bold()));
    let current = app.run.as_ref().map(|r| r.current);
    for (i, s) in app.selected_estimate().steps.iter().enumerate() {
        let state = if s.done_items == s.total_items {
            "done".to_string()
        } else if current == Some(i) {
            format!("running, {} of {} items", s.done_items, s.total_items)
        } else if s.done_items > 0 {
            format!("{} of {} items done", s.done_items, s.total_items)
        } else {
            format!("about {}", approximate_duration(s.remaining_seconds))
        };
        let name = step_name(s.step);
        lines.push(Line::from(cut(&format!("{:>3}. {name:<40} {state}", i + 1), width)));
    }
    lines.push(Line::default());
    lines.extend(legend(width));
    lines
}

/// Meaning of each result.
pub fn legend(width: usize) -> Vec<Line<'static>> {
    const INDENT: usize = 13;
    let mut lines = vec![Line::from("Results".bold())];
    for status in [
        Status::Reproduced,
        Status::Differs,
        Status::OtherProcessor,
        Status::Timing,
        Status::AuthorData,
        Status::Incomplete,
        Status::NotRun,
    ] {
        let meaning = paragraph(status.meaning(), width.saturating_sub(INDENT));
        for (i, mut line) in meaning.into_iter().enumerate() {
            let label = if i == 0 { status.label() } else { "" };
            line.spans.insert(0, Span::styled(format!("{label:<INDENT$}"), status_style(status)));
            lines.push(line);
        }
    }
    lines
}
