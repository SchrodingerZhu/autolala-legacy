use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Cell, List, ListItem, ListState, Paragraph, Row, Table, Wrap};

use crate::cli::format_duration;
use crate::demo;
use crate::types::DerivationStage;
use crate::ui::app::{ASSOC_CHOICES, App, BLOCK_SIZE_CHOICES};
use crate::ui::menu::{HitTarget, ScrollZone};

pub fn render(frame: &mut Frame, area: Rect, app: &mut App) {
    let left_w = ((u32::from(area.width) * 34 / 100) as u16)
        .clamp(26, 38)
        .min(area.width / 2);
    let columns = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Length(left_w), Constraint::Min(1)])
        .split(area);

    render_left_menu(frame, columns[0], app);
    render_walkthrough_pane(frame, columns[1], app);
}

/// Unified navigable menu on the left: Actions & Settings (0..4) + Kernels (4..4+K).
/// Users can operate every single setting & kernel with just ↑/↓ + Enter or mouse click.
fn render_left_menu(frame: &mut Frame, area: Rect, app: &mut App) {
    let ascii = app.is_ascii();
    let kernels = demo::available_demo_kernels();
    let assoc = ASSOC_CHOICES[app.demo_assoc_idx % ASSOC_CHOICES.len()];
    let assoc_label = if assoc == 1 {
        "1-way (FA)".to_string()
    } else {
        format!("{assoc}-way")
    };
    let block_size = BLOCK_SIZE_CHOICES[app.demo_block_size_idx % BLOCK_SIZE_CHOICES.len()];

    let (run_label, run_color) = if let Some(job) = &app.demo_job {
        let elapsed = format_duration(job.started_at.elapsed().as_secs_f64());
        let icon = if ascii { "X" } else { "■" };
        (
            format!("{icon} Stop Derivation ({elapsed})"),
            Color::Red,
        )
    } else if ascii {
        ("> Run Live Derivation".to_string(), Color::Green)
    } else {
        ("▶ Run Live Derivation".to_string(), Color::Green)
    };

    let mut items: Vec<ListItem> = vec![
        ListItem::new(Line::from(Span::styled(
            run_label,
            Style::default()
                .fg(run_color)
                .add_modifier(Modifier::BOLD),
        ))),
        ListItem::new(Line::from(vec![
            Span::styled("Infinite Repeat : ", Style::default().fg(Color::Gray)),
            Span::styled(
                if app.demo_infinite_repeat { "ON" } else { "OFF" },
                Style::default()
                    .fg(if app.demo_infinite_repeat {
                        Color::Green
                    } else {
                        Color::Yellow
                    })
                    .add_modifier(Modifier::BOLD),
            ),
        ])),
        ListItem::new(Line::from(vec![
            Span::styled("Associativity   : ", Style::default().fg(Color::Gray)),
            Span::styled(
                format!("{assoc_label} ▾"),
                Style::default()
                    .fg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
            ),
        ])),
        ListItem::new(Line::from(vec![
            Span::styled("Block Size      : ", Style::default().fg(Color::Gray)),
            Span::styled(
                format!("{block_size} elems ({} B) ▾", block_size * 8),
                Style::default().fg(Color::White),
            ),
        ])),
    ];

    for (k_idx, k) in kernels.iter().enumerate() {
        let active_mark = if k_idx == app.demo_kernel_idx {
            if ascii { "* " } else { "● " }
        } else {
            "  "
        };
        items.push(ListItem::new(Line::from(vec![
            Span::styled(active_mark, Style::default().fg(Color::Cyan)),
            Span::styled(
                k.label,
                Style::default()
                    .fg(Color::White)
                    .add_modifier(if k_idx == app.demo_kernel_idx {
                        Modifier::BOLD
                    } else {
                        Modifier::empty()
                    }),
            ),
            Span::styled(format!(" [{}]", k.suite), Style::default().fg(Color::DarkGray)),
        ])));
    }

    let total_items = items.len();
    let sel = app.demo_menu_idx.min(total_items.saturating_sub(1));
    let mut state = ListState::default();
    state.select(Some(sel));

    let block = app.styled_block(" Demo Menu (↑/↓ + Enter) ", true);
    let inner = block.inner(area);
    let list = List::new(items)
        .block(block)
        .highlight_style(
            Style::default()
                .fg(Color::Black)
                .bg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        )
        .highlight_symbol(if ascii { "> " } else { "▸ " });

    frame.render_stateful_widget(list, area, &mut state);

    let offset = state.offset();
    for (vis_idx, idx) in (offset..total_items).enumerate() {
        if vis_idx as u16 >= inner.height {
            break;
        }
        app.register_hit(
            Rect {
                x: inner.x,
                y: inner.y + vis_idx as u16,
                width: inner.width,
                height: 1,
            },
            HitTarget::DemoMenuItem(idx),
        );
    }
}

fn render_walkthrough_pane(frame: &mut Frame, area: Rect, app: &mut App) {
    if let Some(job) = &app.demo_job {
        let elapsed = format_duration(job.started_at.elapsed().as_secs_f64());
        let lines = vec![
            Line::from(""),
            Line::from(Span::styled(
                format!(
                    "  {} Running live symbolic derivation on `{}` ({elapsed})...",
                    app.spinner_frame(),
                    job.kernel
                ),
                Style::default()
                    .fg(Color::Yellow)
                    .add_modifier(Modifier::BOLD),
            )),
            Line::from(""),
            Line::from("  Executing AutoLALA pipeline stages:"),
            Line::from("    1. Parse MLIR affine loop nest & memory references"),
            Line::from("    2. Construct polyhedral ISL access & reuse relations"),
            Line::from("    3. Count symbolic Reuse Intervals (RI) via Barvinok / Symbolica"),
            Line::from("    4. Evaluate Fully Associative Miss Ratio Curve (Denning recursion)"),
            Line::from("    5. Apply Smith incomplete-beta set-associative conversion"),
        ];
        let para = Paragraph::new(lines)
            .block(app.styled_block(" Step-by-Step Symbolic Derivation ", true))
            .wrap(Wrap { trim: true });
        frame.render_widget(para, area);
        return;
    }

    if let Some(err) = &app.demo_error {
        let lines = vec![
            Line::from(Span::styled(
                "Derivation demo encountered an error:",
                Style::default()
                    .fg(Color::Red)
                    .add_modifier(Modifier::BOLD),
            )),
            Line::from(""),
            Line::from(Span::styled(err.as_str(), Style::default().fg(Color::LightRed))),
            Line::from(""),
            Line::from(Span::styled(
                "Select Run Live Derivation on the left to retry, or open Settings to check binaries.",
                Style::default().fg(Color::Yellow),
            )),
        ];
        let para = Paragraph::new(lines)
            .block(app.styled_block(" Derivation Error ", true))
            .wrap(Wrap { trim: true });
        frame.render_widget(para, area);
        return;
    }

    let Some(wt) = app.demo_walkthrough.clone() else {
        let kernels = demo::available_demo_kernels();
        let selected = kernels.get(app.demo_kernel_idx);
        let kernel_header = selected
            .map(|k| format!("{} ({}) — {}", k.label, k.suite, k.description))
            .unwrap_or_else(|| "Select a kernel on the left".to_string());

        let lines = vec![
            Line::from(Span::styled(
                "Interactive AutoLALA Symbolic Cache Derivation Walkthrough",
                Style::default()
                    .fg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
            )),
            Line::from(""),
            Line::from(vec![
                Span::styled("Selected kernel: ", Style::default().fg(Color::DarkGray)),
                Span::styled(kernel_header, Style::default().fg(Color::White)),
            ]),
            Line::from(""),
            Line::from("Select Run Live Derivation on the left to step through all 5 stages:"),
            Line::from("  1. MLIR Affine Loop Nest & Memory Access Structure"),
            Line::from("  2. ISL Polyhedral Access & Reuse Distance Relations"),
            Line::from("  3. Closed-Form Symbolic Reuse Interval (RI) Table & Sum Check"),
            Line::from("  4. Fully Associative Miss Ratio Curve (sub-ms evaluation)"),
            Line::from("  5. Set-Associative Cache Conversion (Smith Incomplete-Beta)"),
        ];
        let para = Paragraph::new(lines)
            .block(app.styled_block(" Ready to Derive ", true))
            .wrap(Wrap { trim: true });
        frame.render_widget(para, area);
        return;
    };

    if wt.stages.is_empty() {
        let para = Paragraph::new("Walkthrough returned no stages.")
            .block(app.styled_block(" Derivation Walkthrough ", true));
        frame.render_widget(para, area);
        return;
    }

    let step_idx = app.demo_step_idx.min(wt.stages.len() - 1);
    let stage = &wt.stages[step_idx];

    let sections = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(4), // Clickable stepper pills + metadata line
            Constraint::Length(4), // Stage summary
            Constraint::Min(6),    // Table / detail text / live MRC curve
        ])
        .split(area);

    render_stepper_bar(frame, sections[0], app, &wt, step_idx, stage);

    let summary_para = Paragraph::new(vec![
        Line::from(Span::styled(
            format!("Step {}/{}: {}", stage.step_number, wt.stages.len(), stage.title),
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        )),
        Line::from(Span::styled(
            stage.summary.as_str(),
            Style::default().fg(Color::White),
        )),
    ])
    .block(app.styled_block(" Stage Summary ", false))
    .wrap(Wrap { trim: true });
    frame.render_widget(summary_para, sections[1]);

    render_stage_body(frame, sections[2], app, stage);
}

fn render_stepper_bar(
    frame: &mut Frame,
    area: Rect,
    app: &mut App,
    wt: &crate::types::DerivationWalkthrough,
    active_idx: usize,
    stage: &DerivationStage,
) {
    let total = wt.stages.len();
    let stepper_title = if app.is_ascii() {
        " Derivation Steps (Left/Right or click) "
    } else {
        " Derivation Steps (←/→ or click) "
    };
    let block = app.styled_block(stepper_title, true);
    let inner = block.inner(area);
    frame.render_widget(block, area);

    if inner.height < 2 {
        return;
    }

    let sep = if app.is_ascii() { " -> " } else { " → " };
    let mut x = inner.x;
    let right = inner.x + inner.width;
    for (idx, st) in wt.stages.iter().enumerate() {
        if idx > 0 {
            let sw = (sep.chars().count() as u16).min(right.saturating_sub(x));
            if sw > 0 {
                frame.render_widget(
                    Paragraph::new(Line::from(Span::styled(
                        sep,
                        Style::default().fg(Color::DarkGray),
                    ))),
                    Rect {
                        x,
                        y: inner.y,
                        width: sw,
                        height: 1,
                    },
                );
                x = x.saturating_add(sw);
            }
        }
        let pill = format!(" Step {}/{} ", st.step_number, total);
        let pw = (pill.chars().count() as u16).min(right.saturating_sub(x));
        if pw == 0 {
            break;
        }
        let style = if idx == active_idx {
            Style::default()
                .fg(Color::Black)
                .bg(Color::Cyan)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(Color::Gray).bg(Color::DarkGray)
        };
        let pill_rect = Rect {
            x,
            y: inner.y,
            width: pw,
            height: 1,
        };
        frame.render_widget(Paragraph::new(Line::from(Span::styled(pill, style))), pill_rect);
        app.register_hit(pill_rect, HitTarget::DemoStep(idx));
        x = x.saturating_add(pw);
    }

    let timing = stage
        .elapsed_ms
        .map(|ms| format!(" | step={ms:.2} ms"))
        .unwrap_or_default();
    let meta_line = Line::from(vec![
        Span::styled("Kernel: ", Style::default().fg(Color::DarkGray)),
        Span::styled(
            wt.kernel_name.as_str(),
            Style::default()
                .fg(Color::White)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(" | Accesses: ", Style::default().fg(Color::DarkGray)),
        Span::styled(wt.total_accesses.as_str(), Style::default().fg(Color::Cyan)),
        Span::styled(" | RI sum: ", Style::default().fg(Color::DarkGray)),
        Span::styled(wt.ri_sum_check.as_str(), Style::default().fg(Color::Green)),
        Span::styled(timing, Style::default().fg(Color::Yellow)),
    ]);
    frame.render_widget(
        Paragraph::new(meta_line),
        Rect {
            x: inner.x,
            y: inner.y + 1,
            width: inner.width,
            height: 1,
        },
    );
}

fn render_stage_body(frame: &mut Frame, area: Rect, app: &mut App, stage: &DerivationStage) {
    app.register_scroll(area, ScrollZone::DemoDetail);
    let has_curves = !stage.curve_series.is_empty();
    let has_table = !stage.table_headers.is_empty() && !stage.table_rows.is_empty();

    if has_curves {
        let split = if area.width >= 76 {
            Layout::default()
                .direction(Direction::Horizontal)
                .constraints([Constraint::Percentage(48), Constraint::Percentage(52)])
                .split(area)
        } else {
            Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Percentage(45), Constraint::Percentage(55)])
                .split(area)
        };

        render_table_or_detail(frame, split[0], app, stage, has_table);

        let chart_title = format!("Step {} — {}", stage.step_number, stage.title);
        app.graphics.render_curves(
            frame,
            split[1],
            &chart_title,
            "Cache Size (KiB)",
            "Miss Ratio",
            &stage.curve_series,
        );
    } else if has_table && !stage.detail_text.trim().is_empty() {
        let split = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Percentage(55), Constraint::Percentage(45)])
            .split(area);
        render_stage_table(frame, split[0], app, stage);
        render_stage_detail(frame, split[1], app, stage);
    } else {
        render_table_or_detail(frame, area, app, stage, has_table);
    }
}

fn render_table_or_detail(
    frame: &mut Frame,
    area: Rect,
    app: &App,
    stage: &DerivationStage,
    has_table: bool,
) {
    if has_table {
        render_stage_table(frame, area, app, stage);
    } else {
        render_stage_detail(frame, area, app, stage);
    }
}

fn render_stage_table(frame: &mut Frame, area: Rect, app: &App, stage: &DerivationStage) {
    let ncols = stage.table_headers.len().max(1);
    let pct = (100 / ncols as u16).max(8);
    let widths: Vec<Constraint> = (0..ncols).map(|_| Constraint::Percentage(pct)).collect();

    let header = Row::new(
        stage
            .table_headers
            .iter()
            .map(|h| Cell::from(h.as_str())),
    )
    .style(
        Style::default()
            .fg(Color::Cyan)
            .add_modifier(Modifier::BOLD),
    )
    .bottom_margin(1);

    let scroll = app.demo_detail_scroll as usize;
    let rows: Vec<Row> = stage
        .table_rows
        .iter()
        .skip(scroll)
        .map(|r| {
            Row::new(r.iter().map(|c| Cell::from(c.as_str())))
                .style(Style::default().fg(Color::White))
        })
        .collect();

    let title = format!(" Symbolic Table ({} rows) ", stage.table_rows.len());
    let table = Table::new(rows, widths)
        .header(header)
        .block(app.styled_block(title, false));
    frame.render_widget(table, area);
}

fn render_stage_detail(frame: &mut Frame, area: Rect, app: &App, stage: &DerivationStage) {
    let text = if stage.detail_text.trim().is_empty() {
        "(No additional detail text for this stage.)"
    } else {
        stage.detail_text.as_str()
    };
    let para = Paragraph::new(text)
        .style(Style::default().fg(Color::White))
        .block(app.styled_block(" Stage Output / IR / Equations ", false))
        .wrap(Wrap { trim: false })
        .scroll((app.demo_detail_scroll, 0));
    frame.render_widget(para, area);
}
