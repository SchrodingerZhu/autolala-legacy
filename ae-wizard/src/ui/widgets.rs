//! Parts that the screens share.

use std::ops::Range;

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::Frame;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style, Stylize};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Clear, Paragraph};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

use crate::report::{CellCheck, Status, Table, cell_text};
use crate::session::Step;
use crate::types::RunMode;

/// What a mouse click does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Click {
    Key(KeyEvent),
    Row(usize),
}

pub type Hits = Vec<(Rect, Click)>;

/// A key in the footer.
#[derive(Debug, Clone, Copy)]
pub struct Hint {
    pub key: &'static str,
    pub action: &'static str,
    pub event: KeyEvent,
}

pub const fn hint(key: &'static str, action: &'static str, code: KeyCode) -> Hint {
    Hint { key, action, event: KeyEvent::new(code, KeyModifiers::NONE) }
}

/// Draw `hints` and, always, the `fixed` ones. Hints that do not fit are left out.
pub fn footer(frame: &mut Frame, area: Rect, hints: &[Hint], fixed: &[Hint], hits: &mut Hits) {
    let width = |h: &Hint| (h.key.len() + 1 + h.action.len() + 3) as u16;
    let mut left = area.width.saturating_sub(fixed.iter().map(width).sum());
    let fitting = hints.iter().take_while(|h| {
        let fits = width(h) <= left;
        left = left.saturating_sub(width(h));
        fits
    });
    let mut x = area.x;
    for h in fitting.chain(fixed) {
        let cell = Rect::new(x, area.y, width(h), 1).intersection(area);
        frame.render_widget(Line::from(vec![h.key.bold(), " ".into(), h.action.into()]), cell);
        hits.push((cell, Click::Key(h.event)));
        x += width(h);
    }
}

pub fn cut(text: &str, width: usize) -> String {
    if text.width() <= width {
        return text.to_string();
    }
    let mut out = String::new();
    for c in text.chars() {
        if out.width() + c.width().unwrap_or(0) + 3 > width {
            break;
        }
        out.push(c);
    }
    out + "..."
}

/// Break `text` into lines of at most `width` columns. Lines that fit stay as they are. The
/// others keep their indentation, and the second column of a line such as `  Up    Scroll` stays
/// a column.
pub fn wrap(text: &str, width: usize) -> Vec<String> {
    let width = width.max(8);
    let mut lines = Vec::new();
    for paragraph in text.lines() {
        if paragraph.width() <= width {
            lines.push(paragraph.to_string());
            continue;
        }
        let start = paragraph.len() - paragraph.trim_start().len();
        let column = paragraph[start..].find("  ").map(|gap| {
            let gap = start + gap;
            gap + paragraph[gap..].len() - paragraph[gap..].trim_start().len()
        });
        let (first, text) = paragraph
            .split_at(column.filter(|c| paragraph[..*c].width() <= width / 2).unwrap_or(start));
        let indent = first.width().min(width / 2);
        let mut line = if first.trim().is_empty() { " ".repeat(indent) } else { first.to_string() };
        let mut empty = true;
        for word in text.split_whitespace() {
            let gap = usize::from(!empty);
            empty = false;
            if line.width() + gap + word.width() <= width {
                line.push_str(&" ".repeat(gap));
                line.push_str(word);
                continue;
            }
            if gap == 1 {
                lines.push(std::mem::replace(&mut line, " ".repeat(indent)));
            }
            for c in word.chars() {
                if line.width() + c.width().unwrap_or(0) > width {
                    lines.push(std::mem::replace(&mut line, " ".repeat(indent)));
                }
                line.push(c);
            }
        }
        lines.push(line);
    }
    lines
}

pub fn paragraph(text: &str, width: usize) -> Vec<Line<'static>> {
    wrap(text, width).into_iter().map(Line::from).collect()
}

/// A table whose first column contains the row names. Columns that do not fit into `width`
/// continue in a second part below.
pub fn grid(header: &[String], rows: &[Vec<Span<'static>>], width: usize) -> Vec<Line<'static>> {
    let column = |i: usize| {
        let cells = rows.iter().filter_map(|r| r.get(i)).map(|c| c.width());
        cells.chain([header[i].width()]).max().unwrap_or(0)
    };
    let names = column(0).min(width / 2);
    let widths: Vec<usize> =
        (1..header.len()).map(|i| column(i).min(width.saturating_sub(names + 2))).collect();

    let mut lines = Vec::new();
    let mut first = 0;
    while first < widths.len() || lines.is_empty() {
        let mut used = names;
        let mut last = first;
        while last < widths.len() && used + 2 + widths[last] <= width {
            used += 2 + widths[last];
            last += 1;
        }
        if first > 0 {
            lines.push(Line::default());
        }
        let row = |cells: &[Span<'static>]| {
            let name = cells.first().cloned().unwrap_or_default();
            let mut line =
                vec![Span::styled(format!("{:<names$}", cut(&name.content, names)), name.style)];
            for (i, &column) in widths.iter().enumerate().take(last).skip(first) {
                let cell = cells.get(i + 1).cloned().unwrap_or_default();
                let text = cut(&cell.content, column);
                let space = 2 + column - text.width();
                line.push(Span::raw(" ".repeat(space)));
                line.push(Span::styled(text, cell.style));
            }
            Line::from(line)
        };
        let titles: Vec<Span> = header.iter().map(|h| h.clone().bold()).collect();
        lines.push(row(&titles));
        lines.extend(rows.iter().map(|r| row(r)));
        first = last.max(first + 1);
    }
    lines
}

pub fn result_table(table: &Table, width: usize) -> Vec<Line<'static>> {
    let mut lines: Vec<Line> = wrap(&format!("{}{}", table.title, table.unit.suffix()), width)
        .into_iter()
        .map(|l| Line::from(l.bold()))
        .collect();
    lines.extend(paragraph("Each cell: this run / paper. * = outside the tolerance.", width));
    let header: Vec<String> =
        std::iter::once(String::new()).chain(table.columns.iter().cloned()).collect();
    let rows: Vec<Vec<Span>> = table
        .rows
        .iter()
        .map(|row| {
            let cells = row.cells.iter().map(|c| {
                let text = Span::raw(cell_text(c, table.unit));
                if c.check == CellCheck::Differs { text.style(ALERT) } else { text }
            });
            std::iter::once(Span::raw(row.label.clone())).chain(cells).collect()
        })
        .collect();
    lines.extend(grid(&header, &rows, width));
    lines
}

pub const ALERT: Style = Style::new().fg(Color::Red).add_modifier(Modifier::BOLD);
const FOCUS: Style = Style::new().add_modifier(Modifier::REVERSED);

pub fn status_style(status: Status) -> Style {
    match status {
        Status::Agrees => Style::new().fg(Color::Green).bold(),
        Status::Differs => ALERT,
        Status::Incomplete => Style::new().fg(Color::Magenta).bold(),
        Status::OtherProcessor | Status::Timing | Status::AuthorData => Style::new().bold(),
        Status::NotRun => Style::new(),
    }
}

pub fn mode_name(mode: RunMode) -> &'static str {
    match mode {
        RunMode::Quick => "quick check",
        RunMode::Full => "full run",
    }
}

pub fn step_name(step: Step) -> String {
    format!("{} ({})", step.dataset.display_name(), mode_name(step.mode))
}

pub fn button(label: &str, focused: bool) -> Span<'static> {
    let text = format!("[ {label} ]");
    if focused { text.bold().reversed() } else { text.bold() }
}

pub fn progress_bar(ratio: f64, width: usize) -> String {
    let done = (ratio.clamp(0.0, 1.0) * width as f64) as usize;
    format!("{}{}", "█".repeat(done), "░".repeat(width - done))
}

/// Draw `rows` from the one that keeps `selected` visible. `first` is the click number of the
/// first row.
pub fn list(
    frame: &mut Frame,
    area: Rect,
    rows: Vec<Line<'static>>,
    selected: Option<usize>,
    first: usize,
    hits: &mut Hits,
) {
    let height = usize::from(area.height);
    let offset = selected.map_or(0, |s| (s + 1).saturating_sub(height));
    for (y, (i, row)) in rows.into_iter().enumerate().skip(offset).take(height).enumerate() {
        let cell = Rect { y: area.y + y as u16, height: 1, ..area };
        let focused = selected == Some(i);
        let mut line = row;
        line.spans.insert(0, Span::raw(if focused { "> " } else { "  " }));
        frame.render_widget(if focused { line.style(FOCUS) } else { line }, cell);
        hits.push((cell, Click::Row(first + i)));
    }
}

/// Position in a text or a list of charts that can be longer than its area.
#[derive(Debug, Default)]
pub struct Scroll {
    offset: usize,
    end: usize,
    /// The largest move of one key.
    step: usize,
}

impl Scroll {
    /// Set the number of rows and the rows that are visible at the same time, and return the
    /// visible rows. One key moves by at most `step` rows.
    pub fn fit(&mut self, rows: usize, visible: usize, step: usize) -> Range<usize> {
        self.step = step.max(1);
        self.end = rows.saturating_sub(visible);
        self.offset = self.offset.min(self.end);
        self.offset..(self.offset + visible).min(rows)
    }

    /// All rows are visible at the same time.
    pub fn is_complete(&self) -> bool {
        self.end == 0
    }

    pub fn by(&mut self, rows: isize) {
        let step = self.step as isize;
        self.offset = self.offset.saturating_add_signed(rows.clamp(-step, step)).min(self.end);
    }

    /// Handle the keys that move by pages.
    pub fn on_key(&mut self, code: KeyCode) {
        let step = self.step as isize;
        match code {
            KeyCode::PageUp => self.by(-step),
            KeyCode::PageDown => self.by(step),
            KeyCode::Home => self.offset = 0,
            KeyCode::End => self.offset = self.end,
            _ => {}
        }
    }

    pub fn reset(&mut self) {
        self.offset = 0;
    }
}

/// A title line, and `lines` below. The title shows the position when the text is longer than the
/// area.
pub fn panel(
    frame: &mut Frame,
    area: Rect,
    title: Span<'static>,
    lines: &[Line<'static>],
    scroll: &mut Scroll,
) {
    let [head, body] = Layout::vertical([Constraint::Length(1), Constraint::Fill(1)]).areas(area);
    let page = usize::from(body.height);
    let visible = scroll.fit(lines.len(), page, page.saturating_sub(1));
    heading(frame, head, title, visible.clone(), lines.len(), "lines");
    frame.render_widget(Paragraph::new(lines[visible].to_vec()), body);
}

/// A title line. It shows which of the `total` parts are visible when these are not all parts.
pub fn heading(
    frame: &mut Frame,
    area: Rect,
    title: Span<'static>,
    visible: Range<usize>,
    total: usize,
    parts: &str,
) {
    let width = usize::from(area.width);
    let range = match visible.len() {
        1 => format!("{} of {total}", visible.end),
        _ => format!("{}-{} of {total}", visible.start + 1, visible.end),
    };
    let long = format!(" {parts} {range} (PgUp/PgDn) ");
    let position = match visible.len() {
        n if n == total => String::new(),
        _ if title.width() + long.width() + 6 > width => format!(" {range} "),
        _ => long,
    };
    let title_width = width.saturating_sub(position.width() + 6);
    let title = Span::styled(cut(&title.content, title_width), title.style.bold());
    let fill = width.saturating_sub(title.width() + position.width() + 5);
    let rule = Line::from(vec![
        "── ".into(),
        title,
        " ".into(),
        "─".repeat(fill).into(),
        position.into(),
        "─".into(),
    ]);
    frame.render_widget(rule, area);
}

/// A question with two answers in the center of the screen.
pub fn popup(
    frame: &mut Frame,
    question: &str,
    answers: [(&str, KeyCode); 2],
    selected: usize,
    hits: &mut Hits,
) {
    let area = frame.area();
    let width = area.width.min(64);
    let text = wrap(question, usize::from(width) - 4);
    let height = (text.len() as u16 + 4).min(area.height);
    let outer = area.centered(Constraint::Length(width), Constraint::Length(height));
    let block = Block::bordered();
    let inner = block.inner(outer).inner(ratatui::layout::Margin::new(1, 0));
    frame.render_widget(Clear, outer);
    frame.render_widget(block, outer);
    let [text_area, _, answer_area] =
        Layout::vertical([Constraint::Fill(1), Constraint::Length(1), Constraint::Length(1)])
            .areas(inner);
    frame.render_widget(Paragraph::new(text.join("\n")), text_area);
    let mut x = answer_area.x;
    for (i, (label, code)) in answers.into_iter().enumerate() {
        let button = button(label, i == selected);
        let cell =
            Rect { x, width: button.width() as u16, ..answer_area }.intersection(answer_area);
        x += cell.width + 2;
        frame.render_widget(button, cell);
        hits.push((cell, Click::Key(code.into())));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrapped_lines_fit_and_keep_all_words() {
        let text = "  The miss ratio of averyveryverylongidentifier is small.\nShort.";
        for width in [10, 20, 60] {
            let lines = wrap(text, width);
            assert!(lines.iter().all(|l| l.width() <= width), "{lines:?}");
            let letters = |s: &str| s.chars().filter(|c| !c.is_whitespace()).collect::<String>();
            assert_eq!(letters(&lines.concat()), letters(text));
        }
        assert!(wrap(text, 20)[1].starts_with("  "));
        assert_eq!(wrap("  Up   Move to the row", 16), ["  Up   Move to", "       the row"]);
    }

    #[test]
    fn a_wide_table_continues_below() {
        let header: Vec<String> = ["", "one", "two", "three"].map(String::from).to_vec();
        let rows = vec![["row", "11111111", "22222222", "33333333"].map(Span::raw).to_vec()];
        let text =
            |width| grid(&header, &rows, width).iter().map(Line::to_string).collect::<Vec<_>>();
        assert_eq!(text(80).len(), 2);
        let narrow = text(24);
        assert_eq!(narrow.len(), 5);
        assert!(narrow.iter().all(|l| l.width() <= 24));
        assert!(narrow[4].starts_with("row") && narrow[4].ends_with("33333333"));
    }
}
