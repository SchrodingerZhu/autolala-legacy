use std::fs;
use std::path::Path;

use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{List, ListItem, ListState, Paragraph, Wrap};

use crate::types::PlotArtifact;
use crate::ui::app::{App, CachedPlot, PlotViewMode, format_graphics_label};
use crate::ui::menu::{HitTarget, ScrollZone};
use crate::ui::metrics::render_dataset_strip;

pub fn render(frame: &mut Frame, area: Rect, app: &mut App) {
    let layout = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Min(10)])
        .split(area);

    render_dataset_strip(frame, layout[0], app);

    let left_w = ((u32::from(area.width) * 30 / 100) as u16)
        .clamp(22, 34)
        .min(area.width / 2);
    let columns = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Length(left_w), Constraint::Min(1)])
        .split(layout[1]);

    let plots = app.current_plots();
    render_plot_sidebar(frame, columns[0], app, &plots);
    render_plot_main(frame, columns[1], app, &plots);
}

fn render_plot_sidebar(frame: &mut Frame, area: Rect, app: &mut App, plots: &[PlotArtifact]) {
    app.register_scroll(area, ScrollZone::PlotsList);
    let ascii = app.is_ascii();
    let title = format!(" Figures ({}) ", plots.len());

    if plots.is_empty() {
        let empty = Paragraph::new("No figures registered for this dataset.")
            .style(Style::default().fg(Color::DarkGray))
            .block(app.styled_block(title, true))
            .wrap(Wrap { trim: true });
        frame.render_widget(empty, area);
        return;
    }

    let compact = area.height < 18;
    let items: Vec<ListItem> = plots
        .iter()
        .map(|art| {
            let has_repro = art.reproduced_png.as_deref().is_some_and(Path::is_file);
            let badge = if has_repro {
                Span::styled(
                    if ascii { "[OK]" } else { "✓" },
                    Style::default()
                        .fg(Color::Green)
                        .add_modifier(Modifier::BOLD),
                )
            } else {
                Span::styled(
                    if ascii { "[  ]" } else { "○" },
                    Style::default().fg(Color::DarkGray),
                )
            };

            let line1 = Line::from(vec![
                badge,
                Span::raw(" "),
                Span::styled(
                    art.title.as_str(),
                    Style::default()
                        .fg(Color::White)
                        .add_modifier(Modifier::BOLD),
                ),
            ]);
            if compact {
                ListItem::new(line1)
            } else {
                let line2 = Line::from(Span::styled(
                    format!("  {}", art.id),
                    Style::default().fg(Color::DarkGray),
                ));
                ListItem::new(vec![line1, line2])
            }
        })
        .collect();

    let selected_idx = app.plot_selected_idx.min(plots.len().saturating_sub(1));
    let mut state = ListState::default();
    state.select(Some(selected_idx));

    let block = app.styled_block(title, true);
    let inner = block.inner(area);
    let list = List::new(items)
        .block(block)
        .highlight_style(
            Style::default()
                .bg(Color::DarkGray)
                .add_modifier(Modifier::BOLD),
        )
        .highlight_symbol(if ascii { "> " } else { "▸ " });

    frame.render_stateful_widget(list, area, &mut state);

    let item_h: u16 = if compact { 1 } else { 2 };
    let offset = state.offset();
    for (vis_idx, idx) in (offset..plots.len()).enumerate() {
        let y = inner.y.saturating_add(vis_idx as u16 * item_h);
        if y >= inner.y + inner.height {
            break;
        }
        let h = item_h.min((inner.y + inner.height).saturating_sub(y));
        app.register_hit(
            Rect {
                x: inner.x,
                y,
                width: inner.width,
                height: h,
            },
            HitTarget::SelectPlot(idx),
        );
    }
}

fn render_plot_main(frame: &mut Frame, area: Rect, app: &mut App, plots: &[PlotArtifact]) {
    let sections = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3), // Interactive button toolbar
            Constraint::Min(6),    // Plot canvas
            Constraint::Length(4), // Caption & file path
        ])
        .split(area);

    render_view_toolbar(frame, sections[0], app);

    let Some(artifact) = plots.get(app.plot_selected_idx.min(plots.len().saturating_sub(1))) else {
        let placeholder = Paragraph::new("Select a figure from the sidebar.")
            .style(Style::default().fg(Color::DarkGray))
            .block(app.styled_block(" Plot Canvas ", false));
        frame.render_widget(placeholder, sections[1]);
        return;
    };

    render_canvas(frame, sections[1], app, artifact);
    render_caption(frame, sections[2], app, artifact);
}

fn render_view_toolbar(frame: &mut Frame, area: Rect, app: &mut App) {
    let block = app.styled_block(" Viewer Controls (←/→ + Enter or click) ", false);
    let inner = block.inner(area);
    frame.render_widget(block, area);

    let caps = app.graphics.capabilities();
    let compact = inner.width < 76;
    let renderer_btn = if compact {
        format!("Gfx: {} ▾", format_graphics_label(caps.active_mode))
    } else {
        format!("Renderer: {} ▾", format_graphics_label(caps.active_mode))
    };
    let buttons: Vec<(String, bool, Color)> = vec![
        (
            if compact { "Repro" } else { "Reproduced PNG" }.to_string(),
            app.plot_view_mode == PlotViewMode::ReproducedPng,
            Color::Cyan,
        ),
        (
            if compact { "Curves" } else { "Live Curves" }.to_string(),
            app.plot_view_mode == PlotViewMode::LiveCurves,
            Color::Cyan,
        ),
        (
            if compact { "Ref" } else { "Paper Ref" }.to_string(),
            app.plot_view_mode == PlotViewMode::ReferencePng,
            Color::Cyan,
        ),
        (renderer_btn, false, Color::Green),
        (
            if compact { "Data ▾" } else { "Dataset ▾" }.to_string(),
            false,
            Color::Yellow,
        ),
    ];

    let focused = app.plot_toolbar_idx.min(buttons.len().saturating_sub(1));
    let mut x = inner.x;
    let right = inner.x + inner.width;
    for (idx, (label, is_active, accent)) in buttons.into_iter().enumerate() {
        let text = format!(" {label} ");
        let w = (unicode_width::UnicodeWidthStr::width(text.as_str()) as u16)
            .min(right.saturating_sub(x));
        if w == 0 {
            break;
        }
        let style = if idx == focused {
            Style::default()
                .fg(Color::Black)
                .bg(accent)
                .add_modifier(Modifier::BOLD)
        } else if is_active {
            Style::default()
                .fg(accent)
                .bg(Color::DarkGray)
                .add_modifier(Modifier::BOLD | Modifier::UNDERLINED)
        } else {
            Style::default().fg(Color::Gray).bg(Color::DarkGray)
        };
        let rect = Rect {
            x,
            y: inner.y,
            width: w,
            height: 1,
        };
        frame.render_widget(Paragraph::new(Line::from(Span::styled(text, style))), rect);
        app.register_hit(rect, HitTarget::PlotButton(idx));
        x = x.saturating_add(w).saturating_add(1);
    }
}

fn render_canvas(frame: &mut Frame, area: Rect, app: &mut App, artifact: &PlotArtifact) {
    let ds = app.selected_dataset();
    match app.plot_view_mode {
        PlotViewMode::LiveCurves => {
            let curves = app.current_curves().to_vec();
            if curves.is_empty() {
                render_missing_plot_cta(
                    frame,
                    area,
                    app,
                    &format!(" {} — Live Vector Curves ", artifact.title),
                    "No live curve data computed yet for this dataset.",
                );
            } else {
                let (x_label, y_label) = App::curve_axis_labels(ds);
                let title = format!("{} (Live Vector Curves)", artifact.title);
                app.graphics
                    .render_curves(frame, area, &title, x_label, y_label, &curves);
            }
        }
        PlotViewMode::ReproducedPng | PlotViewMode::ReferencePng => {
            let (kind_label, path_opt) = match app.plot_view_mode {
                PlotViewMode::ReproducedPng => ("Reproduced PNG", artifact.reproduced_png.as_ref()),
                PlotViewMode::ReferencePng => ("Paper Reference PNG", artifact.reference_png.as_ref()),
                PlotViewMode::LiveCurves => unreachable!(),
            };

            let title = format!(
                " {} — {} ({}) ",
                artifact.title,
                kind_label,
                format_graphics_label(app.graphics.capabilities().active_mode)
            );

            let Some(path) = path_opt.filter(|p| p.is_file()) else {
                let message = if app.plot_view_mode == PlotViewMode::ReproducedPng {
                    "Reproduced figure has not been generated yet."
                } else {
                    "Paper reference PNG is not bundled in git (run the dataset to generate plots locally)."
                };
                render_missing_plot_cta(frame, area, app, &title, message);
                return;
            };

            let block = app.styled_block(title, true);
            let inner = block.inner(area);
            frame.render_widget(block, area);

            let active_mode = app.graphics.capabilities().active_mode;
            let mtime = fs::metadata(path).ok().and_then(|m| m.modified().ok());
            let cache_key = format!("{}::{:?}", artifact.id, app.plot_view_mode);

            let needs_load = match app.plot_cache.get(&cache_key) {
                Some(cached) => {
                    cached.path != *path || cached.mode != active_mode || cached.mtime != mtime
                }
                None => true,
            };

            if needs_load {
                match app.graphics.load_plot(path, artifact.title.clone()) {
                    Ok(loaded) => {
                        app.plot_cache.insert(
                            cache_key.clone(),
                            CachedPlot {
                                path: path.clone(),
                                mode: active_mode,
                                mtime,
                                loaded,
                            },
                        );
                        app.plot_error = None;
                    }
                    Err(err) => {
                        app.plot_error = Some(format!(
                            "Failed to decode `{}`: {err:#}",
                            path.display()
                        ));
                    }
                }
            }

            if let Some(cached) = app.plot_cache.get_mut(&cache_key) {
                app.graphics.render_plot(frame, inner, &mut cached.loaded);
            } else if let Some(err) = &app.plot_error {
                let err_para = Paragraph::new(vec![
                    Line::from(Span::styled(
                        "Unable to render figure image:",
                        Style::default()
                            .fg(Color::Red)
                            .add_modifier(Modifier::BOLD),
                    )),
                    Line::from(Span::styled(err.as_str(), Style::default().fg(Color::LightRed))),
                    Line::from(""),
                    Line::from(Span::styled(
                        "Select Renderer ▾ above to choose another backend, or switch to Live Curves.",
                        Style::default().fg(Color::Yellow),
                    )),
                ])
                .wrap(Wrap { trim: true });
                frame.render_widget(err_para, inner);
            }
        }
    }
}

fn render_missing_plot_cta(
    frame: &mut Frame,
    area: Rect,
    app: &mut App,
    title: &str,
    message: &str,
) {
    let ascii = app.is_ascii();
    let block = app.styled_block(title, true);
    let inner = block.inner(area);
    frame.render_widget(block, area);

    let msg = Paragraph::new(vec![
        Line::from(""),
        Line::from(Span::styled(
            format!(" {message}"),
            Style::default().fg(Color::Yellow),
        )),
    ])
    .wrap(Wrap { trim: true });
    frame.render_widget(msg, inner);

    if inner.height >= 4 {
        let btn_text = if ascii {
            " > Run Dataset to Generate Plots "
        } else {
            " ▶ Run Dataset to Generate Plots "
        };
        let btn_rect = Rect {
            x: inner.x + 1,
            y: inner.y + 3,
            width: (btn_text.chars().count() as u16).min(inner.width.saturating_sub(2)),
            height: 1,
        };
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(
                btn_text,
                Style::default()
                    .fg(Color::Black)
                    .bg(Color::Green)
                    .add_modifier(Modifier::BOLD),
            ))),
            btn_rect,
        );
        app.register_hit(btn_rect, HitTarget::RunDatasetNow);
    }
}

fn render_caption(frame: &mut Frame, area: Rect, app: &App, artifact: &PlotArtifact) {
    let active_file = match app.plot_view_mode {
        PlotViewMode::ReproducedPng => artifact
            .reproduced_png
            .as_ref()
            .filter(|p| p.is_file())
            .map(|p| format!("PNG: {}", p.display()))
            .unwrap_or_else(|| "PNG: (not generated yet)".to_string()),
        PlotViewMode::ReferencePng => artifact
            .reference_png
            .as_ref()
            .filter(|p| p.is_file())
            .map(|p| format!("Ref PNG: {}", p.display()))
            .unwrap_or_else(|| "Ref PNG: (not bundled in git)".to_string()),
        PlotViewMode::LiveCurves => "Source: live vector data from reproduced outputs".to_string(),
    };

    let pdf_note = match app.plot_view_mode {
        PlotViewMode::ReproducedPng => artifact
            .reproduced_pdf
            .as_ref()
            .filter(|p| p.is_file())
            .map(|p| format!("  |  PDF: {}", p.display()))
            .unwrap_or_default(),
        PlotViewMode::ReferencePng => artifact
            .reference_pdf
            .as_ref()
            .filter(|p| p.is_file())
            .map(|p| format!("  |  Ref PDF: {}", p.display()))
            .unwrap_or_default(),
        PlotViewMode::LiveCurves => String::new(),
    };

    let lines = vec![
        Line::from(Span::styled(
            artifact.caption.as_str(),
            Style::default().fg(Color::White),
        )),
        Line::from(Span::styled(
            format!("{active_file}{pdf_note}"),
            Style::default().fg(Color::DarkGray),
        )),
    ];

    let para = Paragraph::new(lines)
        .block(app.styled_block(" Caption & Path ", false))
        .wrap(Wrap { trim: true });
    frame.render_widget(para, area);
}
