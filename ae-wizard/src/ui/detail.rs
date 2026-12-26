//! One table or figure of the paper: the compared values, then its figures.

use std::collections::HashMap;
use std::fs;

use crossterm::event::KeyCode;
use ratatui::Frame;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::Stylize;
use ratatui::text::Line;
use ratatui::widgets::Paragraph;

use super::app::{App, Screen, scroll_key};
use super::home::{item_text, item_title};
use super::widgets::{Hint, Scroll, cut, hint, panel, paragraph};
use crate::graphics::Picture;
use crate::reference;
use crate::report::{Figure, Item};
use crate::types::RunMode;

/// From this width, the figure of the paper is next to the figure of this run.
const SIDE_BY_SIDE: u16 = 110;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Side {
    Paper,
    Run,
}

/// Content of a page after the first one: figures that are visible at the same time.
type Page<'a> = (&'a Figure, &'static [Side]);

#[derive(Default)]
pub struct Detail {
    page: usize,
    pub scroll: Scroll,
    /// Decoded figures, or the reason why there is none.
    pictures: HashMap<(&'static str, Side), Result<Picture, String>>,
}

impl Detail {
    pub fn reset(&mut self) {
        self.page = 0;
        self.scroll.reset();
        self.forget_pictures();
    }

    /// Read the figures again, because a run can change them.
    pub fn forget_pictures(&mut self) {
        self.pictures.clear();
    }
}

fn pages(item: &Item, wide: bool) -> Vec<Page<'_>> {
    let sides: &[&'static [Side]] =
        if wide { &[&[Side::Paper, Side::Run]] } else { &[&[Side::Paper], &[Side::Run]] };
    item.figures.iter().flat_map(|f| sides.iter().map(move |s| (f, *s))).collect()
}

pub fn on_key(app: &mut App, code: KeyCode) {
    match code {
        KeyCode::Esc => app.open(Screen::Home),
        KeyCode::Left => {
            app.detail.page = app.detail.page.saturating_sub(1);
            app.clear = true;
        }
        // The number of pages depends on the width. `draw` limits the value.
        KeyCode::Right => {
            app.detail.page += 1;
            app.clear = true;
        }
        _ => scroll_key(&mut app.detail.scroll, code),
    }
}

pub fn draw(app: &mut App, frame: &mut Frame, area: Rect) -> Vec<Hint> {
    let Some(item) = app.selected_item().cloned() else {
        return vec![hint("Esc", "Back", KeyCode::Esc)];
    };
    let pages = pages(&item, area.width >= SIDE_BY_SIDE);
    app.detail.page = app.detail.page.min(pages.len());
    let page = app.detail.page;
    let mut hints = vec![hint("Esc", "Back", KeyCode::Esc)];
    if page > 0 {
        hints.push(hint("Left", page_name(&pages, page - 1), KeyCode::Left));
    }
    if page < pages.len() {
        hints.push(hint("Right", page_name(&pages, page + 1), KeyCode::Right));
    }

    let Some((figure, sides)) = page.checked_sub(1).and_then(|p| pages.get(p)) else {
        let width = usize::from(area.width);
        let mut lines = item_text(&item, width);
        if !pages.is_empty() {
            lines.extend(paragraph("Press Right for the figures.", width));
        }
        panel(frame, area, item_title(&item), &lines, &mut app.detail.scroll);
        hints.push(hint("Up/Down", "Scroll", KeyCode::Down));
        return hints;
    };

    let mut footnote = if app.graphics.sends_images() {
        "No figure here? Select another picture style in the options (key o). "
    } else {
        "This terminal shows only the rough shape of the figure. "
    }
    .to_string();
    if let Some(html) = &app.html {
        footnote += &format!("Full size: {}", html.display());
    }
    let footnote = paragraph(&footnote, area.width.into());
    let [title, body, foot] = Layout::vertical([
        Constraint::Length(1),
        Constraint::Fill(1),
        Constraint::Length(footnote.len() as u16),
    ])
    .areas(area);
    let heading = cut(&format!("{}: {}", item.name, figure.title), area.width.into());
    frame.render_widget(Line::from(heading.bold()), title);
    frame.render_widget(Paragraph::new(footnote), foot);
    let columns = Layout::horizontal(vec![Constraint::Fill(1); sides.len()]).spacing(2).split(body);
    for (side, column) in sides.iter().zip(columns.iter()) {
        let [caption, picture_area] =
            Layout::vertical([Constraint::Length(1), Constraint::Fill(1)]).areas(*column);
        let name = match side {
            Side::Paper => "Paper",
            Side::Run => "This run",
        };
        frame.render_widget(Line::from(name.bold()), caption);
        let picture = app
            .detail
            .pictures
            .entry((figure.id, *side))
            .or_insert_with(|| load(figure, *side, item.mode));
        match picture {
            Ok(picture) => app.graphics.render_picture(frame, picture_area, picture),
            Err(reason) => {
                let lines = paragraph(reason, picture_area.width.into());
                frame.render_widget(Paragraph::new(lines), picture_area);
            }
        }
    }
    hints
}

fn page_name(pages: &[Page], page: usize) -> &'static str {
    match page.checked_sub(1).map(|p| pages[p].1) {
        None => "Tables",
        Some([Side::Paper]) => "Paper figure",
        Some([Side::Run]) => "Figure of this run",
        Some(_) => "Figures",
    }
}

fn load(figure: &Figure, side: Side, mode: Option<RunMode>) -> Result<Picture, String> {
    let png = match (side, &figure.measured_png) {
        (Side::Paper, _) => reference::figure_png(figure.id).map(|png| Ok(png.to_vec())),
        (Side::Run, path) => path.as_ref().map(fs::read),
    };
    let Some(png) = png else {
        let reason = match (side, mode) {
            (Side::Paper, _) => "The paper has no figure for this item.",
            (Side::Run, Some(RunMode::Quick)) => {
                "The quick check does not make this figure. The full run makes it."
            }
            (Side::Run, Some(RunMode::Full)) => {
                "This figure is missing. Continue the run to make it."
            }
            (Side::Run, None) => "There is no figure yet. Start the run on the first screen.",
        };
        return Err(reason.to_string());
    };
    png.map_err(anyhow::Error::from)
        .and_then(|png| Picture::decode(&png))
        .map_err(|err| format!("The figure is not readable: {err:#}"))
}
