//! One table or figure of the paper: the figures next to the figures of this run, and the values.
//!
//! The first screen shows it next to the list. [`Screen::Detail`] shows it without the list.

use std::collections::HashMap;
use std::fs;
use std::time::SystemTime;

use crossterm::event::KeyCode;
use ratatui::Frame;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::Stylize;
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;

use super::app::{App, Screen};
use super::home::{self, item_text, item_title};
use super::widgets::{Hint, Scroll, cut, heading, hint, panel, paragraph, result_table, status_style};
use crate::graphics::Picture;
use crate::reference;
use crate::report::{Figure, Item, Plot, RunFigure, TextForm};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Side {
    Paper,
    Run,
}

/// A decoded figure, or the reason why there is none.
struct Loaded {
    /// Time of the file of this run. A run can draw the figure again.
    changed: Option<SystemTime>,
    picture: Result<Picture, String>,
}

#[derive(Default)]
pub struct Detail {
    /// The figures come first. The values follow after the last figure.
    view: usize,
    pub scroll: Scroll,
    pictures: HashMap<(&'static str, Side), Loaded>,
}

impl Detail {
    pub fn reset(&mut self) {
        self.view = 0;
        self.scroll.reset();
    }

    fn picture(&mut self, figure: &Figure, side: Side) -> &mut Result<Picture, String> {
        let changed = match (side, &figure.run) {
            (Side::Run, RunFigure::Drawn { png, .. }) => {
                fs::metadata(png).and_then(|m| m.modified()).ok()
            }
            _ => None,
        };
        let load = || Loaded { changed, picture: load(figure, side) };
        let loaded = self.pictures.entry((figure.id, side)).or_insert_with(load);
        if loaded.changed != changed {
            *loaded = load();
        }
        &mut loaded.picture
    }
}

fn load(figure: &Figure, side: Side) -> Result<Picture, String> {
    let png = match (side, &figure.run) {
        (Side::Paper, _) => reference::figure_png(figure.id).unwrap_or_default().to_vec(),
        (Side::Run, RunFigure::Drawn { png, .. }) => {
            fs::read(png).map_err(|err| format!("The figure is not readable: {err}"))?
        }
        (Side::Run, _) => {
            return Err("There is no figure yet. It appears here when the run has made it.".into());
        }
    };
    Picture::decode(&png).map_err(|err| format!("The figure is not readable: {err:#}"))
}

/// Show the next or the previous view of the item.
pub fn turn(app: &mut App, code: KeyCode) {
    let view = app.detail.view;
    // `draw` limits the value, because the number of views depends on the item.
    app.detail.view = if code == KeyCode::Left { view.saturating_sub(1) } else { view + 1 };
    app.detail.scroll.reset();
    app.clear_images();
}

pub fn on_key(app: &mut App, code: KeyCode) {
    match code {
        KeyCode::Esc | KeyCode::Enter => app.open(Screen::Home),
        KeyCode::Up if app.home.row == 1 => {}
        _ => home::on_key(app, code),
    }
}

pub fn draw_screen(app: &mut App, frame: &mut Frame, area: Rect) -> Vec<Hint> {
    let mut hints = vec![
        hint("Esc", "Back", KeyCode::Esc),
        hint("Up/Down", "Next item", KeyCode::Down),
    ];
    hints.extend(draw(app, frame, area));
    hints
}

/// Draw the selected item, and return the keys for its views.
pub fn draw(app: &mut App, frame: &mut Frame, area: Rect) -> Vec<Hint> {
    let Some(item) = app.selected_item().cloned() else { return Vec::new() };
    let figures = item.figures.len();
    app.detail.view = app.detail.view.min(figures);
    let view = app.detail.view;
    match item.figures.get(view) {
        Some(figure) => draw_figure(app, frame, area, &item, figure),
        None => {
            let lines = item_text(app, &item, area.width.into());
            panel(frame, area, item_title(&item), &lines, &mut app.detail.scroll);
        }
    }

    let name = |view: usize| match view {
        _ if view == figures => "Numbers",
        0 => "Figures",
        _ => "More figures",
    };
    let mut hints = Vec::new();
    if view > 0 {
        hints.push(hint("Left", name(view - 1), KeyCode::Left));
    }
    if view < figures {
        hints.push(hint("Right", name(view + 1), KeyCode::Right));
    }
    let charts = |figure: &Figure| matches!(figure.text_form, TextForm::Plots(_));
    if !app.graphics.sends_images() && item.figures.get(view).is_some_and(charts) && !app.detail.scroll.is_complete() {
        hints.push(hint("PgDn", "More charts", KeyCode::PageDown));
    }
    hints
}

/// The figure of the paper, the figure of this run, and the question for the reader.
fn draw_figure(app: &mut App, frame: &mut Frame, area: Rect, item: &Item, figure: &Figure) {
    let images = app.graphics.sends_images();
    match &figure.text_form {
        TextForm::Plots(plots) if !images => {
            let note = "Drawn from the values. Press b for the pictures.";
            let [title, body] = frame_figure(frame, area, item, figure.guide, note);
            draw_plots(app, frame, title, body, item, figure, plots);
        }
        TextForm::Table(question) if !images && !item.tables.is_empty() => {
            let note = "The values of the figure. Press b for the pictures.";
            let [title, body] = frame_figure(frame, area, item, question, note);
            let width = body.width.into();
            let sides = format!("{} / {}", figure.run.caption(), figure.origin);
            let mut lines = vec![Line::from(cut(&sides, width).bold())];
            lines.extend(result_table(&item.tables[0], width));
            panel(frame, title.union(body), item_title(item), &lines, &mut app.detail.scroll);
        }
        _ => {
            let note = if images { "" } else { "Rough shape only. Press b for clear figures." };
            let [title, body] = frame_figure(frame, area, item, figure.guide, note);
            panel(frame, title, item_title(item), &[], &mut app.detail.scroll);
            draw_pictures(app, frame, body, figure);
        }
    }
}

/// Write the question and the automatic check at the end of `area`, and return the areas of the
/// title and of the figure.
fn frame_figure(frame: &mut Frame, area: Rect, item: &Item, question: &str, note: &str) -> [Rect; 2] {
    let width = usize::from(area.width);
    let mut text: Vec<Line> =
        paragraph(question, width).into_iter().map(|line| line.bold()).collect();
    let check = format!(". {}", item.coverage);
    text.push(Line::from(vec![
        "Automatic check: ".into(),
        Span::styled(item.status.label(), status_style(item.status)),
        cut(&check, width.saturating_sub(30)).into(),
    ]));
    if !note.is_empty() {
        text.extend(paragraph(note, width));
    }
    text.truncate(usize::from(area.height / 3));

    let [title, body, foot] = Layout::vertical([
        Constraint::Length(1),
        Constraint::Fill(1),
        Constraint::Length(text.len() as u16),
    ])
    .areas(area);
    frame.render_widget(Paragraph::new(text), foot);
    [title, body]
}

/// Smallest size of a chart of the paper with the same chart of this run at its side.
const PLOT_WIDTH: u16 = 66;
const PLOT_HEIGHT: u16 = 11;

/// Each chart of the paper is on the left of the same chart of this run.
fn draw_plots(
    app: &mut App,
    frame: &mut Frame,
    title: Rect,
    area: Rect,
    item: &Item,
    figure: &Figure,
    plots: &[Plot],
) {
    let legend = app.graphics.legend(&plots[0].axes, &plots[0].paper);
    let legend = flow(legend, area.width.into());
    let [names, area] =
        Layout::vertical([Constraint::Length(legend.len() as u16), Constraint::Fill(1)]).areas(area);
    frame.render_widget(Paragraph::new(legend), names);

    let columns = usize::from(area.width / PLOT_WIDTH).clamp(1, plots.len());
    let rows = plots.len().div_ceil(columns);
    let visible = usize::from(area.height / PLOT_HEIGHT).clamp(1, rows);
    let shown = app.detail.scroll.fit(rows, visible, visible);
    let shown = shown.start * columns..(shown.end * columns).min(plots.len());
    heading(frame, title, item_title(item), shown.clone(), plots.len(), "charts");

    let lines = Layout::vertical(vec![Constraint::Fill(1); visible]).split(area);
    for (line, plots) in lines.iter().zip(plots[shown].chunks(columns)) {
        let cells = Layout::horizontal(vec![Constraint::Fill(1); columns]).spacing(3).split(*line);
        for (cell, plot) in cells.iter().zip(plots) {
            let sides = Layout::horizontal([Constraint::Fill(1); 2]).spacing(2).areas::<2>(*cell);
            let origins = [(&*figure.origin, &plot.paper), (figure.run.caption(), &plot.run)];
            for (side, (origin, series)) in sides.into_iter().zip(origins) {
                let [caption, name, chart] = Layout::vertical([
                    Constraint::Length(1),
                    Constraint::Length(1),
                    Constraint::Fill(1),
                ])
                .areas(side);
                let width = usize::from(side.width);
                frame.render_widget(Line::from(cut(origin, width).bold()), caption);
                frame.render_widget(Line::from(cut(&plot.title, width)), name);
                if series.is_empty() {
                    frame.render_widget(Paragraph::new(paragraph("No data yet.", width)), chart);
                } else {
                    app.graphics.render_curves(frame.buffer_mut(), chart, &plot.axes, series, false);
                }
            }
        }
    }
}

/// `parts` with a space between them, on as many lines as necessary.
fn flow(parts: Vec<Span<'static>>, width: usize) -> Vec<Line<'static>> {
    let mut lines = vec![Line::default()];
    for part in parts {
        let line = &lines[lines.len() - 1];
        if line.width() > 0 && line.width() + 3 + part.width() > width {
            lines.push(Line::default());
        }
        let line = lines.last_mut().expect("there is always a line");
        if line.width() > 0 {
            line.push_span("   ");
        }
        line.push_span(part);
    }
    lines
}

fn draw_pictures(app: &mut App, frame: &mut Frame, body: Rect, figure: &Figure) {
    let sides: &[Side] = match figure.run {
        RunFigure::NotMade => &[Side::Paper],
        _ => &[Side::Paper, Side::Run],
    };
    let parts = vec![Constraint::Fill(1); sides.len()];
    let columns = Layout::horizontal(&parts).spacing(2).split(body);
    let rows = Layout::vertical(&parts).split(body);
    // The arrangement with the larger pictures. The first line of each part is its caption.
    let size = |app: &mut App, part: Rect| match app.detail.picture(figure, Side::Paper) {
        Ok(picture) => app.graphics.fitted_width(picture, part.width, part.height.saturating_sub(1)),
        Err(_) => 0,
    };
    let parts = if size(app, rows[0]) > size(app, columns[0]) { rows } else { columns };
    for (&side, part) in sides.iter().zip(parts.iter()) {
        let [caption, area] =
            Layout::vertical([Constraint::Length(1), Constraint::Fill(1)]).areas(*part);
        let name = match side {
            Side::Paper => &figure.origin,
            Side::Run => figure.run.caption(),
        };
        frame.render_widget(Line::from(cut(name, caption.width.into()).bold()), caption);
        match app.detail.picture(figure, side) {
            Ok(picture) => app.graphics.render_picture(frame, area, picture),
            Err(reason) => {
                frame.render_widget(Paragraph::new(paragraph(reason, area.width.into())), area);
            }
        }
    }
}
