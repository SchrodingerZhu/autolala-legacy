use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Gauge, List, ListItem, ListState, Paragraph, Wrap};

use crate::cli::{format_duration, format_metric_value};
use crate::types::{DatasetId, LogLevel, StageStatus};
use crate::ui::app::{
    App, render_mini_bar, stage_status_icon, stage_status_style, verdict_style,
};
use crate::ui::menu::{HitTarget, ScrollZone};

pub fn render(frame: &mut Frame, area: Rect, app: &mut App) {
    let left_w = ((u32::from(area.width) * 34 / 100) as u16)
        .clamp(24, 40)
        .min(area.width / 2);
    let columns = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Length(left_w), Constraint::Min(1)])
        .split(area);

    render_dataset_list(frame, columns[0], app);
    render_right_workspace(frame, columns[1], app);
}

fn render_dataset_list(frame: &mut Frame, area: Rect, app: &mut App) {
    let compact = area.height < 21;
    let info_h = if compact { 4 } else { 6 };
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(8), Constraint::Length(info_h)])
        .split(area);

    let ascii = app.is_ascii();
    let spinner = app.spinner_frame();

    let items: Vec<ListItem> = DatasetId::ALL
        .iter()
        .map(|&ds| {
            let overview = app.overviews.get(&ds);
            let ratio = overview.map(|o| o.overall_ratio()).unwrap_or(0.0);
            let pct = (ratio * 100.0).round() as u32;
            let done = overview.map(|o| o.completed_items()).unwrap_or(0);
            let total = overview.map(|o| o.total_items()).unwrap_or(0);

            let (badge_txt, badge_style) = if app.dataset_is_running(ds) {
                (
                    format!("{spinner} RUN"),
                    Style::default()
                        .fg(Color::Yellow)
                        .add_modifier(Modifier::BOLD),
                )
            } else if let Some(ov) = overview {
                if !ov.stages.is_empty()
                    && ov
                        .stages
                        .iter()
                        .all(|s| matches!(s.status, StageStatus::Completed | StageStatus::Skipped))
                {
                    (
                        if ascii { "[OK]" } else { "✓ DONE" }.to_string(),
                        Style::default()
                            .fg(Color::Green)
                            .add_modifier(Modifier::BOLD),
                    )
                } else if ov.stages.iter().any(|s| s.status == StageStatus::Failed) {
                    (
                        if ascii { "[!!]" } else { "✗ FAIL" }.to_string(),
                        Style::default()
                            .fg(Color::Red)
                            .add_modifier(Modifier::BOLD),
                    )
                } else if done > 0 {
                    (
                        if ascii { "[..]" } else { "◐ PART" }.to_string(),
                        Style::default().fg(Color::Cyan),
                    )
                } else {
                    (
                        if ascii { "[  ]" } else { "○ TODO" }.to_string(),
                        Style::default().fg(Color::DarkGray),
                    )
                }
            } else {
                (
                    if ascii { "[  ]" } else { "○ TODO" }.to_string(),
                    Style::default().fg(Color::DarkGray),
                )
            };

            if compact {
                let line = Line::from(vec![
                    Span::styled(format!("{badge_txt:<6} "), badge_style),
                    Span::styled(
                        ds.short_name(),
                        Style::default()
                            .fg(Color::White)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(format!(" {pct:>3}%"), Style::default().fg(Color::Cyan)),
                ]);
                ListItem::new(line)
            } else {
                let mini_bar = render_mini_bar(ratio, 6, ascii);
                let line1 = Line::from(vec![
                    Span::styled(format!("{badge_txt:<6} "), badge_style),
                    Span::styled(
                        ds.display_name(),
                        Style::default()
                            .fg(Color::White)
                            .add_modifier(Modifier::BOLD),
                    ),
                ]);
                let line2 = Line::from(vec![
                    Span::raw("       "),
                    Span::styled(mini_bar, Style::default().fg(Color::Cyan)),
                    Span::styled(
                        format!(" {pct:>3}% ({done}/{total})"),
                        Style::default().fg(Color::Gray),
                    ),
                ]);
                ListItem::new(vec![line1, line2])
            }
        })
        .collect();

    let mut state = ListState::default();
    state.select(Some(app.selected_dataset_idx));

    let block = app.styled_block(format!(" Datasets ({}) ", DatasetId::ALL.len()), true);
    let list_inner = block.inner(chunks[0]);
    let list = List::new(items)
        .block(block)
        .highlight_style(
            Style::default()
                .bg(Color::DarkGray)
                .add_modifier(Modifier::BOLD),
        )
        .highlight_symbol(if ascii { "> " } else { "▸ " });

    frame.render_stateful_widget(list, chunks[0], &mut state);

    let item_h: u16 = if compact { 1 } else { 2 };
    let offset = state.offset();
    for (vis_idx, ds_idx) in (offset..DatasetId::ALL.len()).enumerate() {
        let y = list_inner.y.saturating_add(vis_idx as u16 * item_h);
        if y >= list_inner.y + list_inner.height {
            break;
        }
        let h = item_h.min((list_inner.y + list_inner.height).saturating_sub(y));
        app.register_hit(
            Rect {
                x: list_inner.x,
                y,
                width: list_inner.width,
                height: h,
            },
            HitTarget::SelectDataset(ds_idx),
        );
    }

    // Bottom info card for selected dataset
    let ds = app.selected_dataset();
    let duration_hint = ds.estimated_duration_hint(app.parallel_cfg.run_mode);
    let summary_lines = vec![
        Line::from(Span::styled(ds.summary(), Style::default().fg(Color::White))),
        Line::from(vec![
            Span::styled("Est. time: ", Style::default().fg(Color::DarkGray)),
            Span::styled(duration_hint, Style::default().fg(Color::Cyan)),
        ]),
    ];
    let info_para = Paragraph::new(summary_lines)
        .block(app.styled_block(" About ", false))
        .wrap(Wrap { trim: true });
    frame.render_widget(info_para, chunks[1]);
}

fn render_right_workspace(frame: &mut Frame, area: Rect, app: &mut App) {
    let sections = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Percentage(42), // Top: Interactive action buttons + Overall & Per-stage gauges
            Constraint::Percentage(34), // Middle: Live partial data preview (metrics + curves)
            Constraint::Percentage(24), // Bottom: Scrollable live log tail
        ])
        .split(area);

    render_controls_and_stages(frame, sections[0], app);
    render_live_preview(frame, sections[1], app);
    render_live_log(frame, sections[2], app);
}

fn render_controls_and_stages(frame: &mut Frame, area: Rect, app: &mut App) {
    let ds = app.selected_dataset();
    let ascii = app.is_ascii();
    let is_this_running = app.dataset_is_running(ds);

    let title = format!(
        " {} — {} ",
        ds.display_name(),
        app.parallel_cfg.run_mode.label()
    );
    let block = app.styled_block(title, true);
    let inner = block.inner(area);
    frame.render_widget(block, area);

    if inner.height < 3 || inner.width < 10 {
        return;
    }

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1), // Interactive button strip (←/→ + Enter or mouse click)
            Constraint::Length(2), // Overall progress gauge
            Constraint::Min(1),    // Per-stage progress gauges
        ])
        .split(inner);

    // 1. Ergonomic selectable & clickable action button strip
    let buttons = app.dashboard_buttons();
    let selected_btn = app.dashboard_action_idx.min(buttons.len().saturating_sub(1));
    let mut x = chunks[0].x;
    let right_edge = chunks[0].x + chunks[0].width;
    for (idx, (_, label, accent)) in buttons.iter().enumerate() {
        let is_sel = idx == selected_btn;
        let text = format!(" {label} ");
        let w = (unicode_width::UnicodeWidthStr::width(text.as_str()) as u16)
            .min(right_edge.saturating_sub(x));
        if w == 0 {
            break;
        }
        let style = if is_sel {
            Style::default()
                .fg(Color::Black)
                .bg(*accent)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(*accent).bg(Color::DarkGray)
        };
        let btn_rect = Rect {
            x,
            y: chunks[0].y,
            width: w,
            height: 1,
        };
        frame.render_widget(Paragraph::new(Line::from(Span::styled(text, style))), btn_rect);
        app.register_hit(btn_rect, HitTarget::DashboardButton(idx));
        x = x.saturating_add(w).saturating_add(1);
    }

    // 2. Overall gauge
    let overview = app.current_overview();
    let overall_ratio = overview.map(|o| o.overall_ratio()).unwrap_or(0.0);
    let done_all = overview.map(|o| o.completed_items()).unwrap_or(0);
    let total_all = overview.map(|o| o.total_items()).unwrap_or(0);
    let overall_pct = (overall_ratio * 100.0).round() as u32;
    let overall_label = if is_this_running {
        let elapsed = app
            .active_run
            .as_ref()
            .map(|r| format_duration(r.started_at.elapsed().as_secs_f64()))
            .unwrap_or_else(|| "0.0s".to_string());
        if app.is_cancelling() {
            format!(
                "{} Stopping {overall_pct}% ({done_all}/{total_all} saved, {elapsed})...",
                app.spinner_frame()
            )
        } else {
            format!(
                "{} Running {overall_pct}% ({done_all}/{total_all} items, {elapsed})",
                app.spinner_frame()
            )
        }
    } else {
        format!("Overall: {overall_pct}% ({done_all}/{total_all} items)")
    };

    let overall_color = if is_this_running {
        Color::Yellow
    } else if overall_ratio >= 1.0 && total_all > 0 {
        Color::Green
    } else {
        Color::Cyan
    };

    let overall_gauge = Gauge::default()
        .ratio(overall_ratio)
        .label(Span::styled(
            overall_label,
            Style::default()
                .fg(Color::White)
                .add_modifier(Modifier::BOLD),
        ))
        .gauge_style(Style::default().fg(overall_color).bg(Color::DarkGray))
        .use_unicode(!ascii);

    let overall_rect = Rect {
        x: chunks[1].x,
        y: chunks[1].y,
        width: chunks[1].width,
        height: 1,
    };
    frame.render_widget(overall_gauge, overall_rect);

    // 3. Per-stage gauges
    let Some(ov) = overview else {
        frame.render_widget(
            Paragraph::new("No stage metadata available.")
                .style(Style::default().fg(Color::DarkGray)),
            chunks[2],
        );
        return;
    };

    if ov.stages.is_empty() {
        frame.render_widget(
            Paragraph::new("No stages configured for this dataset.")
                .style(Style::default().fg(Color::DarkGray)),
            chunks[2],
        );
        return;
    }

    let max_rows = chunks[2].height as usize;
    let stages_to_show: Vec<_> = if ov.stages.len() <= max_rows {
        ov.stages.iter().collect()
    } else {
        let focus_idx = ov
            .stages
            .iter()
            .position(|s| s.status == StageStatus::Running)
            .or_else(|| {
                ov.stages
                    .iter()
                    .position(|s| s.status == StageStatus::Pending)
            })
            .unwrap_or(0);
        let start = focus_idx
            .saturating_sub(1)
            .min(ov.stages.len().saturating_sub(max_rows));
        ov.stages.iter().skip(start).take(max_rows).collect()
    };

    let row_constraints: Vec<Constraint> = stages_to_show
        .iter()
        .map(|_| Constraint::Length(1))
        .collect();
    let stage_rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints(row_constraints)
        .split(chunks[2]);

    let spinner = app.spinner_frame();
    for (stage, row_area) in stages_to_show.iter().zip(stage_rows.iter()) {
        let cols = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([
                Constraint::Length(24.min(row_area.width / 3)),
                Constraint::Min(12),
                Constraint::Length(24.min(row_area.width / 3)),
            ])
            .split(*row_area);

        let icon = stage_status_icon(stage.status, ascii, spinner);
        let name_line = Line::from(vec![
            Span::styled(format!("{icon} "), stage_status_style(stage.status)),
            Span::styled(
                stage.label.as_str(),
                if stage.status == StageStatus::Running {
                    Style::default()
                        .fg(Color::White)
                        .add_modifier(Modifier::BOLD)
                } else {
                    Style::default().fg(Color::Gray)
                },
            ),
        ]);
        frame.render_widget(Paragraph::new(name_line), cols[0]);

        let gauge_color = match stage.status {
            StageStatus::Completed => Color::Green,
            StageStatus::Running => Color::Yellow,
            StageStatus::Failed => Color::Red,
            StageStatus::Skipped => Color::Cyan,
            StageStatus::Pending => Color::Blue,
        };
        let ratio = stage.ratio();
        let gauge_label = format!("{}/{}", stage.completed_items, stage.total_items);
        let stage_gauge = Gauge::default()
            .ratio(ratio)
            .label(gauge_label)
            .gauge_style(Style::default().fg(gauge_color).bg(Color::DarkGray))
            .use_unicode(!ascii);
        frame.render_widget(stage_gauge, cols[1]);

        let meta_text = if let Some(item) = &stage.current_item {
            if let Some(eta) = stage.eta_secs {
                format!(" {item} | ETA {}", format_duration(eta))
            } else {
                format!(" {item} | {}", format_duration(stage.elapsed_secs))
            }
        } else if stage.elapsed_secs > 0.0 {
            if let Some(note) = &stage.partial_note {
                format!(" {} ({note})", format_duration(stage.elapsed_secs))
            } else {
                format!(" {}", format_duration(stage.elapsed_secs))
            }
        } else {
            format!(" {}", stage.status.as_str())
        };
        frame.render_widget(
            Paragraph::new(meta_text).style(Style::default().fg(Color::DarkGray)),
            cols[2],
        );
    }
}

fn render_live_preview(frame: &mut Frame, area: Rect, app: &App) {
    let ds = app.selected_dataset();
    let ascii = app.is_ascii();
    let is_running = app.dataset_is_running(ds);

    let split = if area.width >= 58 {
        Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Percentage(52), Constraint::Percentage(48)])
            .split(area)
    } else {
        Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Percentage(55), Constraint::Percentage(45)])
            .split(area)
    };

    let metrics = app.current_metrics();
    let any_partial = is_running || metrics.iter().any(|m| m.is_partial);
    let metrics_title = if any_partial {
        Line::from(vec![
            Span::raw(" Live Metrics "),
            Span::styled(
                "[PARTIAL] ",
                Style::default()
                    .fg(Color::Yellow)
                    .add_modifier(Modifier::BOLD),
            ),
        ])
    } else {
        Line::from(" Metrics Snapshot ")
    };

    let mut lines: Vec<Line> = Vec::new();
    if let Some(summary) = app.live_partial_summary.get(&ds) {
        lines.push(Line::from(Span::styled(
            summary.as_str(),
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        )));
    }

    if metrics.is_empty() {
        lines.push(Line::from(Span::styled(
            "Select Run / Resume above to stream accuracy & statistical equivalence metrics here.",
            Style::default().fg(Color::DarkGray),
        )));
    } else {
        for m in metrics.iter().take(6) {
            let repro = format_metric_value(m.reproduced, &m.unit, ascii);
            let ref_v = format_metric_value(m.reference, &m.unit, ascii);
            let badge = m.verdict.badge();
            lines.push(Line::from(vec![
                Span::styled(format!("[{badge:<10}] "), verdict_style(m.verdict)),
                Span::styled(format!("{}: ", m.metric_name), Style::default().fg(Color::White)),
                Span::styled(repro, Style::default().fg(Color::Cyan)),
                Span::styled(" vs ", Style::default().fg(Color::DarkGray)),
                Span::styled(ref_v, Style::default().fg(Color::Gray)),
            ]));
        }
    }

    let metrics_para = Paragraph::new(lines)
        .block(app.styled_block(metrics_title, false))
        .wrap(Wrap { trim: true });
    frame.render_widget(metrics_para, split[0]);

    let curves = app.current_curves();
    if curves.is_empty() {
        let placeholder = Paragraph::new(vec![
            Line::from(Span::styled(
                "Live curve preview updates automatically as stages finish.",
                Style::default().fg(Color::DarkGray),
            )),
            Line::from(Span::styled(
                "Open the Plots tab to view generated PNGs and vector curves.",
                Style::default().fg(Color::Cyan),
            )),
        ])
        .block(app.styled_block(" Live Curves ", false))
        .wrap(Wrap { trim: true });
        frame.render_widget(placeholder, split[1]);
    } else {
        let (x_label, y_label) = App::curve_axis_labels(ds);
        let chart_title = if any_partial {
            format!("{} (Live Partial)", ds.short_name())
        } else {
            format!("{} Curves", ds.short_name())
        };
        app.graphics
            .render_curves(frame, split[1], &chart_title, x_label, y_label, curves);
    }
}

fn render_live_log(frame: &mut Frame, area: Rect, app: &mut App) {
    app.register_scroll(area, ScrollZone::DashboardLog);
    let mode_tag = if app.log_scroll_offset == 0 {
        "AUTO"
    } else {
        "SCROLL"
    };
    let title = format!(" Pipeline Log ({mode_tag}, {} lines) ", app.logs.len());
    let block = app.styled_block(title, false);
    let inner_height = block.inner(area).height as usize;

    let total = app.logs.len();
    let end = total.saturating_sub(app.log_scroll_offset);
    let start = end.saturating_sub(inner_height.max(1));

    let lines: Vec<Line> = app
        .logs
        .iter()
        .skip(start)
        .take(end.saturating_sub(start))
        .map(|entry| {
            let (lvl_str, lvl_style) = match entry.level {
                LogLevel::Info => ("INFO", Style::default().fg(Color::Gray)),
                LogLevel::Warn => (
                    "WARN",
                    Style::default()
                        .fg(Color::Yellow)
                        .add_modifier(Modifier::BOLD),
                ),
                LogLevel::Error => (
                    "ERR ",
                    Style::default()
                        .fg(Color::Red)
                        .add_modifier(Modifier::BOLD),
                ),
            };
            let ds_tag = entry
                .dataset
                .map(|d| format!("[{}] ", d.as_str()))
                .unwrap_or_default();
            Line::from(vec![
                Span::styled(
                    format!("{} ", entry.timestamp),
                    Style::default().fg(Color::DarkGray),
                ),
                Span::styled(format!("{lvl_str} "), lvl_style),
                Span::styled(ds_tag, Style::default().fg(Color::Cyan)),
                Span::styled(
                    entry.text.as_str(),
                    match entry.level {
                        LogLevel::Info => Style::default().fg(Color::White),
                        LogLevel::Warn => Style::default().fg(Color::Yellow),
                        LogLevel::Error => Style::default().fg(Color::LightRed),
                    },
                ),
            ])
        })
        .collect();

    let para = Paragraph::new(lines).block(block).wrap(Wrap { trim: false });
    frame.render_widget(para, area);
}
