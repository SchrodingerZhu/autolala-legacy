//! Derivation example: one small program, step by step.

use std::sync::mpsc::{self, Receiver};
use std::thread;
use std::time::Instant;

use crossterm::event::KeyCode;
use ratatui::Frame;
use ratatui::buffer::Buffer;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::Stylize;
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;

use super::app::{App, Screen, scroll_key};
use super::widgets::{Hint, Hits, Scroll, cut, grid, hint, list, panel, paragraph};
use crate::cancel::CancelHandle;
use crate::demo::{available_demo_kernels, run_derivation_demo_cancellable};
use crate::graphics::{Axes, GraphicsEngine};
use crate::types::{DerivationStage, DerivationWalkthrough};

/// Associativity of the last step. 1 is a fully associative cache.
const WAYS: [usize; 5] = [1, 4, 8, 12, 16];
const DEFAULT_WAYS: usize = 12;
/// Array elements of 8 bytes in a cache line of 64 bytes.
const BLOCK_ELEMENTS: usize = 8;
const CHART_HEIGHT: u16 = 14;
const CHART_WIDTH: u16 = 100;
/// From this width, the curves are next to the text and always visible.
const SIDE_BY_SIDE: u16 = 140;

struct Job {
    kernel: &'static str,
    started: Instant,
    stopping: bool,
    cancel: CancelHandle,
    result: Receiver<anyhow::Result<DerivationWalkthrough>>,
}

pub struct Demo {
    /// Kernels, then the associativity.
    pub row: usize,
    ways: usize,
    job: Option<Job>,
    walkthrough: Option<DerivationWalkthrough>,
    error: Option<String>,
    step: usize,
    pub scroll: Scroll,
}

impl Default for Demo {
    fn default() -> Self {
        Self {
            row: 0,
            ways: DEFAULT_WAYS,
            job: None,
            walkthrough: None,
            error: None,
            step: 0,
            scroll: Scroll::default(),
        }
    }
}

impl Demo {
    pub fn is_running(&self) -> bool {
        self.job.is_some()
    }

    pub fn stop(&mut self) {
        if let Some(job) = &mut self.job {
            job.stopping = true;
            job.cancel.cancel();
        }
    }

    pub fn update(&mut self) {
        let Some(job) = &self.job else { return };
        let result = match job.result.try_recv() {
            Ok(result) => result,
            Err(mpsc::TryRecvError::Empty) => return,
            Err(mpsc::TryRecvError::Disconnected) => {
                Err(anyhow::anyhow!("the derivation ended with an internal error"))
            }
        };
        if !job.stopping {
            match result {
                Ok(walkthrough) => self.show(walkthrough),
                Err(err) => self.error = Some(format!("{err:#}")),
            }
        }
        self.job = None;
    }

    fn show(&mut self, walkthrough: DerivationWalkthrough) {
        self.walkthrough = Some(walkthrough);
        self.step = 0;
        self.scroll.reset();
    }
}

fn start(app: &mut App, kernel: &'static str) {
    if app.run.is_some() && !app.env.symbolica_licensed {
        app.say("A run is active. Without a license, only one derivation can run. Start the example after the run.");
        return;
    }
    let (tx, result) = mpsc::channel();
    let cancel = app.children.new_handle();
    let (env, ways, stop) = (app.env.clone(), app.demo.ways, cancel.clone());
    thread::spawn(move || {
        tx.send(run_derivation_demo_cancellable(&env, kernel, true, ways, BLOCK_ELEMENTS, &stop))
    });
    app.demo.error = None;
    app.demo.job = Some(Job { kernel, started: Instant::now(), stopping: false, cancel, result });
}

pub fn on_key(app: &mut App, code: KeyCode) {
    let kernels = available_demo_kernels();
    let demo = &mut app.demo;
    if demo.job.is_some() {
        if code == KeyCode::Esc {
            demo.stop();
        }
        return;
    }
    if let Some(walkthrough) = &demo.walkthrough {
        let last = walkthrough.stages.len().saturating_sub(1);
        let step = match code {
            KeyCode::Esc => {
                demo.walkthrough = None;
                return;
            }
            KeyCode::Left => demo.step.saturating_sub(1),
            KeyCode::Right => (demo.step + 1).min(last),
            _ => return scroll_key(&mut demo.scroll, code),
        };
        demo.step = step;
        demo.scroll.reset();
        return;
    }
    match code {
        KeyCode::Esc => app.open(Screen::Home),
        KeyCode::Up => demo.row = demo.row.saturating_sub(1),
        KeyCode::Down => demo.row = (demo.row + 1).min(kernels.len()),
        KeyCode::Enter if demo.row < kernels.len() => {
            let kernel = kernels[demo.row].id;
            start(app, kernel);
        }
        KeyCode::Left | KeyCode::Right | KeyCode::Enter if demo.row == kernels.len() => {
            let i = WAYS.iter().position(|w| *w == demo.ways).unwrap_or(0);
            let next = if code == KeyCode::Left { i + WAYS.len() - 1 } else { i + 1 };
            demo.ways = WAYS[next % WAYS.len()];
        }
        _ => demo.scroll.on_key(code),
    }
}

fn ways_name(ways: usize) -> String {
    if ways <= 1 { "fully associative".to_string() } else { format!("{ways}-way") }
}

pub fn draw(app: &mut App, frame: &mut Frame, area: Rect, hits: &mut Hits) -> Vec<Hint> {
    let width = usize::from(area.width);
    if let Some(job) = &app.demo.job {
        let elapsed = job.started.elapsed();
        let spinner = ['|', '/', '-', '\\'][(elapsed.as_millis() / 250 % 4) as usize];
        let text = if job.stopping {
            "Stopping...".to_string()
        } else {
            format!("{spinner} The analysis of {} is active ({} s).", job.kernel, elapsed.as_secs())
        };
        frame.render_widget(Paragraph::new(paragraph(&text, width)), area);
        return vec![hint("Esc", "Stop", KeyCode::Esc)];
    }
    if app.demo.walkthrough.is_some() {
        return draw_step(app, frame, area);
    }

    let kernels = available_demo_kernels();
    let mut head = vec![Line::from("Derivation example".bold())];
    head.extend(paragraph(
        "The program derives the miss-ratio curve of one small kernel and explains each step. Select a kernel and press Enter.",
        width,
    ));
    head.push(Line::default());
    let ways_row = app.demo.row == kernels.len();
    let ways = ways_name(app.demo.ways);
    let mut rows: Vec<Line> = kernels.iter().map(|k| Line::from(cut(k.label, width - 2))).collect();
    let ways = if ways_row { format!("< {ways} >") } else { ways };
    rows.push(Line::from(format!("Cache in the last step: {ways}")));
    let [head_area, rows_area, text_area] = Layout::vertical([
        Constraint::Length(head.len() as u16),
        Constraint::Length(rows.len() as u16),
        Constraint::Fill(1),
    ])
    .areas(area);
    frame.render_widget(Paragraph::new(head), head_area);
    list(frame, rows_area, rows, Some(app.demo.row), 0, hits);

    let mut text = Vec::new();
    if let Some(error) = &app.demo.error {
        text.push(Line::from("The derivation failed.".bold()));
        text.extend(paragraph(error, width));
        text.push(Line::default());
    }
    text.extend(paragraph(kernels.get(app.demo.row).map_or(
        "The first steps are for a fully associative cache. The last step converts the result to this associativity.",
        |k| k.description,
    ), width));
    panel(frame, text_area, "About".into(), &text, &mut app.demo.scroll);

    let enter = if ways_row {
        hint("Left/Right", "Change", KeyCode::Right)
    } else {
        hint("Enter", "Start", KeyCode::Enter)
    };
    vec![hint("Esc", "Back", KeyCode::Esc), enter, hint("Up/Down", "Select", KeyCode::Down)]
}

fn draw_step(app: &mut App, frame: &mut Frame, area: Rect) -> Vec<Hint> {
    let Some(walkthrough) = &app.demo.walkthrough else { return Vec::new() };
    let hints = vec![
        hint("Esc", "Back", KeyCode::Esc),
        hint("Left/Right", "Step", KeyCode::Right),
        hint("Up/Down", "Scroll", KeyCode::Down),
    ];
    let steps = walkthrough.stages.len();
    let Some(stage) = walkthrough.stages.get(app.demo.step) else {
        frame.render_widget("The derivation has no steps.", area);
        return hints;
    };
    let head = paragraph(
        &format!(
            "{}: {} accesses, lines of {} bytes, {} cache in the last step",
            walkthrough.kernel_name,
            walkthrough.total_accesses,
            walkthrough.block_size * 8,
            ways_name(walkthrough.associativity),
        ),
        area.width.into(),
    );
    let [head_area, body] =
        Layout::vertical([Constraint::Length(head.len() as u16), Constraint::Fill(1)]).areas(area);
    frame.render_widget(Paragraph::new(head), head_area);

    let has_curves = !stage.curve_series.is_empty();
    let beside = has_curves && area.width >= SIDE_BY_SIDE;
    let text_area = if beside {
        let [text, chart] =
            Layout::horizontal([Constraint::Fill(1), Constraint::Fill(1)]).spacing(2).areas(body);
        draw_chart(&app.graphics, frame.buffer_mut(), chart, stage);
        text
    } else {
        body
    };
    let inline = (has_curves && !beside).then_some(&app.graphics);
    let lines = stage_lines(stage, text_area.width, inline);
    let title = Span::raw(format!("Step {} of {steps}: {}", app.demo.step + 1, stage.title));
    panel(frame, text_area, title, &lines, &mut app.demo.scroll);
    hints
}

/// Explanation, curves, values and details of a step. `graphics` is set when the curves are part
/// of the text.
fn stage_lines(
    stage: &DerivationStage,
    width: u16,
    graphics: Option<&GraphicsEngine>,
) -> Vec<Line<'static>> {
    let columns = usize::from(width);
    let mut lines = paragraph(&stage.summary, columns);
    if let Some(graphics) = graphics {
        let area = Rect::new(0, 0, width.min(CHART_WIDTH), CHART_HEIGHT);
        let mut buf = Buffer::empty(area);
        draw_chart(graphics, &mut buf, area, stage);
        lines.push(Line::default());
        lines.extend(buf.content().chunks(area.width.into()).map(|row| {
            Line::from_iter(row.iter().map(|c| Span::styled(c.symbol().to_string(), c.style())))
        }));
    }
    if !stage.table_rows.is_empty() {
        let rows: Vec<Vec<Span>> = stage
            .table_rows
            .iter()
            .map(|r| r.iter().map(|c| Span::raw(c.clone())).collect())
            .collect();
        lines.push(Line::default());
        lines.extend(grid(&stage.table_headers, &rows, columns));
    }
    if !stage.detail_text.trim().is_empty() {
        lines.push(Line::default());
        lines.extend(paragraph(&stage.detail_text, columns));
    }
    lines
}

fn draw_chart(graphics: &GraphicsEngine, buf: &mut Buffer, area: Rect, stage: &DerivationStage) {
    let axes = Axes::fit("Cache size (KiB)", "Miss ratio", &stage.curve_series);
    graphics.render_curves(buf, area, &axes, &stage.curve_series, true);
}

#[cfg(test)]
pub fn example(steps: Vec<DerivationStage>) -> Demo {
    let walkthrough = DerivationWalkthrough {
        kernel_name: "example".to_string(),
        kernel_path: "example.mlir".into(),
        infinite_repeat: true,
        associativity: DEFAULT_WAYS,
        block_size: BLOCK_ELEMENTS,
        total_accesses: "12288".to_string(),
        ri_sum_check: String::new(),
        stages: steps,
    };
    Demo { walkthrough: Some(walkthrough), ..Demo::default() }
}
