//! First screen: the button that runs everything, and the tables and figures of the paper.

use crossterm::event::KeyCode;
use ratatui::Frame;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::Stylize;
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use unicode_width::UnicodeWidthStr;

use super::app::{App, Question, Screen};
use super::detail;
use super::widgets::{
    ALERT, Click, Hint, Hits, Scroll, button, cut, hint, list, mode_name, panel, paragraph,
    progress_bar, result_table, status_style, step_name,
};
use crate::headless::approximate_duration;
use crate::report::{Item, Report, Status};
use crate::session::Scope;

/// From this width, the overview is next to the list and not below it.
const SIDE_BY_SIDE: u16 = 150;
/// From this width, the figures of the selected row are next to the list and not below it.
const FIGURES_BESIDE: u16 = 72;
/// The list next to the figures has no titles when this leaves fewer columns for the figures.
const MIN_FIGURE_WIDTH: u16 = 100;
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

pub fn select(app: &mut App, row: usize) {
    if app.home.row != row {
        app.home.row = row;
        app.home.scroll.reset();
        app.detail.reset();
        app.clear_images();
    }
}

/// Select the first figure if all results are complete, so that the reader sees it immediately.
pub fn show_results(app: &mut App) {
    if app.home.row == 0 && matches!(action(app), Action::RunAgain) {
        select(app, 1);
    }
}

pub fn on_key(app: &mut App, code: KeyCode) {
    let last = app.report.as_ref().map_or(0, |r| r.items.len());
    let row = app.home.row;
    match code {
        KeyCode::Up => select(app, row.saturating_sub(1)),
        KeyCode::Down => select(app, (row + 1).min(last)),
        KeyCode::Left | KeyCode::Right if row > 0 => detail::turn(app, code),
        KeyCode::Enter if row > 0 => app.open(Screen::Detail),
        KeyCode::Enter => match action(app) {
            Action::Start | Action::Continue => app.start(app.selected_steps()),
            Action::RunAgain => app.ask(Question::RunAgain),
            Action::Stop => app.ask(Question::Stop),
            Action::Wait => {}
        },
        _ if row > 0 => app.detail.scroll.on_key(code),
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

fn has_results(app: &App) -> bool {
    app.report.as_ref().is_some_and(|r| r.items.iter().any(|i| i.status != Status::NotRun))
}

fn machine_text(app: &App) -> String {
    format!("Machine: {} ({} hardware threads)", app.env.cpu_model, app.env.logical_cores)
}

/// What a Symbolica license changes, if there is none.
fn license_text(app: &App) -> Option<String> {
    let licensed = app.licensed_estimate.as_ref()?.only(&app.selected_steps());
    let time = approximate_duration(licensed.remaining_seconds());
    Some(format!("With a free Symbolica license (optional): about {time}. Press l."))
}

fn idle_summary(app: &App, width: usize) -> Summary {
    let mut above = Vec::new();
    if let Some(report) = app.report.as_ref().filter(|_| has_results(app)) {
        let text = "Select a row to compare the figure of the paper with the figure of this run.";
        above.extend(paragraph(text, width).into_iter().map(|l| l.bold()));
        above.extend(paragraph(&report.headline(), width));
        if let Some(html) = &app.html {
            let text = format!("Report with all figures (key b): {}", html.display());
            above.extend(paragraph(&text, width));
        }
    } else {
        above.extend(paragraph(
            "This program runs the experiments of the paper and puts the results next to the paper.",
            width,
        ));
        above.push(Line::from(cut(&machine_text(app), width)));
    }
    let estimate = app.selected_estimate();
    let beside = match action(app) {
        Action::Start => {
            above.extend(paragraph(&format!("Time: {}.", time_text(app)), width));
            above.extend(license_text(app).iter().flat_map(|text| paragraph(text, width)));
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
        run_summary(app, width).unwrap_or_else(|| idle_summary(app, width));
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
    let selected = app.home.row > 0;
    let beside = |list: usize| {
        Layout::horizontal([Constraint::Length(list as u16), Constraint::Fill(1)]).spacing(2).areas(main)
    };
    let titles = LIST_MARK + ITEM_COLUMNS + items.iter().map(|i| i.title.width()).max().unwrap_or(0);
    let [list_area, panel_area] = if selected && area.width >= FIGURES_BESIDE {
        let room = usize::from(area.width - MIN_FIGURE_WIDTH.min(area.width));
        beside(if titles + 2 <= room { titles } else { LIST_MARK + ITEM_COLUMNS })
    } else if area.width >= SIDE_BY_SIDE {
        let coverage = items.iter().map(|i| i.title.width() + i.coverage.width()).max().unwrap_or(0);
        beside((ITEM_COLUMNS + coverage + 3).min(usize::from(area.width - MIN_PANEL_WIDTH)))
    } else {
        let rows = (items.len().max(1) as u16).min(main.height.saturating_sub(MIN_PANEL));
        Layout::vertical([Constraint::Length(rows), Constraint::Fill(1)]).areas(main)
    };
    let list_width = usize::from(list_area.width).saturating_sub(LIST_MARK);
    let lines: Vec<Line> = items.iter().map(|i| item_row(i, list_width)).collect();
    if lines.is_empty() {
        frame.render_widget("Reading the earlier results...", list_area);
    }
    list(frame, list_area, lines, app.home.row.checked_sub(1), 1, hits);

    let enter = match action(app) {
        _ if selected => "Full screen",
        Action::Start => "Start",
        _ => button_label(app),
    };
    let mut hints =
        vec![hint("Enter", enter, KeyCode::Enter), hint("Up/Down", "Select", KeyCode::Down)];
    if selected {
        hints.extend(detail::draw(app, frame, panel_area));
    } else {
        let lines = overview(app, panel_area.width.into());
        panel(frame, panel_area, "Overview".into(), &lines, &mut app.home.scroll);
    }
    if app.html.is_some() {
        hints.push(hint("b", "Browser", KeyCode::Char('b')));
    }
    hints.extend([
        hint("o", "Options", KeyCode::Char('o')),
        hint("l", "License", KeyCode::Char('l')),
        hint("d", "Example", KeyCode::Char('d')),
    ]);
    hints
}

/// Width of the mark that [`list`] puts before each row.
const LIST_MARK: usize = 2;
/// Width of the status and the name of an item in the list.
const ITEM_COLUMNS: usize = 28;

fn item_row(item: &Item, width: usize) -> Line<'static> {
    let status = Span::styled(format!("{:<11} ", item.status.label()), status_style(item.status));
    let name = format!("{:<15} ", item.name);
    let mut left = width.saturating_sub(ITEM_COLUMNS);
    let title = if left > 3 { cut(item.title, left) } else { String::new() };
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

/// Explanation, automatic check, tables and files of an item.
pub fn item_text(app: &App, item: &Item, width: usize) -> Vec<Line<'static>> {
    let mut lines = paragraph(&item.explanation, width);
    lines.push(Line::default());
    let check = format!("{}: {}", item.status.label(), item.status.meaning());
    let check = paragraph(&check, width).into_iter();
    lines.extend(check.map(|l| l.style(status_style(item.status))));
    if let Some(mode) = item.mode {
        lines.extend(paragraph(&format!("Data: {}, {}", mode_name(mode), item.coverage), width));
    }
    for table in &item.tables {
        lines.push(Line::default());
        lines.extend(result_table(table, width));
    }
    let sources = app.report.as_ref().map(|r| r.sources(item)).unwrap_or_default();
    if !sources.is_empty() {
        lines.push(Line::default());
        lines.push(Line::from("Files".bold()));
        for source in sources {
            lines.extend(paragraph(&format!("{}: {}", source.content, source.path), width));
        }
    }
    lines
}

/// The first lines of a message that can be very long.
fn start_of(message: &str, width: usize) -> impl Iterator<Item = Line<'static>> {
    const MAX_LINES: usize = 3;
    paragraph(&cut(message, MAX_LINES * width.saturating_sub(8)), width).into_iter()
}

/// Text next to the list while the button is selected.
fn overview(app: &App, width: usize) -> Vec<Line<'static>> {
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
    if let Some(note) = report.and_then(Report::note) {
        lines.extend(paragraph(note, width));
    }
    if has_results(app) {
        lines.extend(paragraph(&machine_text(app), width));
    }
    if action(app) == Action::Start {
        lines.extend(paragraph(
            "Nothing else is necessary. You can stop at any time and continue later. The list shows the tables and figures of the paper. Select a row to see its figure.",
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
    let mut lines = vec![Line::from("Automatic check of the numbers".bold())];
    for status in [
        Status::Agrees,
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
