use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Cell, Paragraph, Row, Table, TableState, Wrap};

use crate::cli::{format_delta, format_metric_value};
use crate::types::{DatasetId, MetricVerdict};
use crate::ui::app::{App, verdict_style};
use crate::ui::menu::{HitTarget, ScrollZone};

pub fn render(frame: &mut Frame, area: Rect, app: &mut App) {
    let layout = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),      // Clickable dataset switcher pill bar
            Constraint::Percentage(60), // Comparison table
            Constraint::Min(6),         // Plain-English & statistical explanation
        ])
        .split(area);

    render_dataset_strip(frame, layout[0], app);
    render_metrics_table(frame, layout[1], app);
    render_metric_detail(frame, layout[2], app);
}

pub fn render_dataset_strip(frame: &mut Frame, area: Rect, app: &mut App) {
    let selected = app.selected_dataset();
    let label = " Dataset: ";
    let mut x = area.x;
    let right = area.x + area.width;

    let label_w = (label.chars().count() as u16).min(right.saturating_sub(x));
    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(
            label,
            Style::default().fg(Color::DarkGray),
        ))),
        Rect {
            x,
            y: area.y,
            width: label_w,
            height: 1,
        },
    );
    x = x.saturating_add(label_w);

    let compact = area.width < 88;
    for (idx, ds) in DatasetId::ALL.iter().enumerate() {
        let is_sel = *ds == selected;
        let name = if compact {
            match ds {
                DatasetId::FaAccuracy => "FA",
                DatasetId::Associativity => "Assoc",
                DatasetId::Cost => "Cost",
                DatasetId::ParallelHw => "Parallel",
                DatasetId::HwCounters => "HW PMU",
            }
        } else {
            ds.short_name()
        };
        let text = format!(" {name} ");
        let w = (unicode_width::UnicodeWidthStr::width(text.as_str()) as u16)
            .min(right.saturating_sub(x));
        if w == 0 {
            break;
        }
        let style = if is_sel {
            Style::default()
                .fg(Color::Black)
                .bg(Color::Cyan)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(Color::Gray).bg(Color::Reset)
        };
        let pill_rect = Rect {
            x,
            y: area.y,
            width: w,
            height: 1,
        };
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(text, style))),
            pill_rect,
        );
        app.register_hit(pill_rect, HitTarget::SelectDataset(idx));
        x = x.saturating_add(w).saturating_add(1);
    }
}

fn render_metrics_table(frame: &mut Frame, area: Rect, app: &mut App) {
    app.register_scroll(area, ScrollZone::MetricsTable);
    let ds = app.selected_dataset();
    let ascii = app.is_ascii();
    let metrics = app.current_metrics();
    let is_partial = app.dataset_is_running(ds) || metrics.iter().any(|m| m.is_partial);

    let mut title_spans = vec![Span::raw(format!(
        " Metrics & Statistical Validation — {} ({}) ",
        ds.display_name(),
        app.parallel_cfg.run_mode.label()
    ))];
    if is_partial {
        title_spans.push(Span::styled(
            " PARTIAL ",
            Style::default()
                .fg(Color::Black)
                .bg(Color::Yellow)
                .add_modifier(Modifier::BOLD),
        ));
        title_spans.push(Span::raw(" "));
    }

    if metrics.is_empty() {
        let block = app.styled_block(Line::from(title_spans), true);
        let inner = block.inner(area);
        frame.render_widget(block, area);
        let empty = Paragraph::new(vec![
            Line::from(""),
            Line::from(Span::styled(
                "No metric comparisons available for this dataset yet.",
                Style::default().fg(Color::DarkGray),
            )),
        ]);
        frame.render_widget(empty, inner);
        if inner.height >= 4 {
            let btn_text = if ascii {
                " > Run Dataset Now "
            } else {
                " ▶ Run Dataset Now "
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
        return;
    }

    let header = Row::new(vec![
        Cell::from("Metric"),
        Cell::from("Scope"),
        Cell::from("Reproduced"),
        Cell::from("Paper Ref"),
        Cell::from("Delta"),
        Cell::from("Verdict"),
    ])
    .style(
        Style::default()
            .fg(Color::Cyan)
            .add_modifier(Modifier::BOLD),
    )
    .bottom_margin(1);

    let rows: Vec<Row> = metrics
        .iter()
        .map(|m| {
            let repro = format_metric_value(m.reproduced, &m.unit, ascii);
            let ref_val = format_metric_value(m.reference, &m.unit, ascii);
            let delta = format_delta(m.delta, &m.unit, ascii);
            let verdict_label = if m.is_partial {
                format!("{}*", m.verdict.badge())
            } else {
                m.verdict.badge().to_string()
            };

            let repro_style = if m.reproduced.is_some() {
                Style::default().fg(Color::White)
            } else {
                Style::default().fg(Color::DarkGray)
            };

            Row::new(vec![
                Cell::from(m.metric_name.as_str()).style(Style::default().fg(Color::White)),
                Cell::from(m.scope.as_str()).style(Style::default().fg(Color::Gray)),
                Cell::from(repro).style(repro_style),
                Cell::from(ref_val).style(Style::default().fg(Color::LightBlue)),
                Cell::from(delta).style(delta_style(m.verdict)),
                Cell::from(verdict_label).style(verdict_style(m.verdict)),
            ])
        })
        .collect();

    let widths = [
        Constraint::Percentage(28),
        Constraint::Percentage(18),
        Constraint::Percentage(14),
        Constraint::Percentage(14),
        Constraint::Percentage(13),
        Constraint::Percentage(13),
    ];

    let selected_idx = app.metrics_selected_row.min(metrics.len().saturating_sub(1));
    let mut table_state = TableState::default();
    table_state.select(Some(selected_idx));

    let block = app.styled_block(Line::from(title_spans), true);
    let inner = block.inner(area);
    let table = Table::new(rows, widths)
        .header(header)
        .block(block)
        .row_highlight_style(
            Style::default()
                .bg(Color::DarkGray)
                .add_modifier(Modifier::BOLD),
        )
        .highlight_symbol(if ascii { "> " } else { "▸ " });

    frame.render_stateful_widget(table, area, &mut table_state);

    // Header + bottom_margin(1) occupy the first 2 lines inside `inner`.
    let offset = table_state.offset();
    for (vis_idx, row_idx) in (offset..metrics.len()).enumerate() {
        let y = inner.y.saturating_add(2).saturating_add(vis_idx as u16);
        if y >= inner.y + inner.height {
            break;
        }
        app.register_hit(
            Rect {
                x: inner.x,
                y,
                width: inner.width,
                height: 1,
            },
            HitTarget::SelectMetricRow(row_idx),
        );
    }
}

fn render_metric_detail(frame: &mut Frame, area: Rect, app: &mut App) {
    app.register_scroll(area, ScrollZone::MetricsDetail);
    let ascii = app.is_ascii();
    let metrics = app.current_metrics();
    let selected = metrics
        .get(app.metrics_selected_row.min(metrics.len().saturating_sub(1)))
        .cloned();

    let Some(m) = selected else {
        let para = Paragraph::new("Select a metric row above to read its explanation.")
            .style(Style::default().fg(Color::DarkGray))
            .block(app.styled_block(" Explanation ", false));
        frame.render_widget(para, area);
        return;
    };

    let repro = format_metric_value(m.reproduced, &m.unit, ascii);
    let ref_val = format_metric_value(m.reference, &m.unit, ascii);
    let delta = format_delta(m.delta, &m.unit, ascii);

    let verdict_note = match m.verdict {
        MetricVerdict::Match => "Tight agreement with published paper result.",
        MetricVerdict::WithinTolerance => "Within expected experimental or statistical tolerance.",
        MetricVerdict::HostDependent => {
            "Wall-clock timing varies with host CPU; asymptotic scaling/ratio is the invariant."
        }
        MetricVerdict::HardwareSpecific => {
            "Live PMU refills require ARM Cortex-X925 hardware; simulator conflict gap is reproduced on all CPUs."
        }
        MetricVerdict::Partial if m.reproduced.is_none() => {
            "Paper reference baseline — run this dataset from the Wizard tab to reproduce and verify."
        }
        MetricVerdict::Partial => "Computed from partial data while stages are executing.",
        MetricVerdict::Mismatch => {
            "Outside nominal tolerance — inspect kernel scope, Quick/Full mode, or pipeline logs."
        }
    };

    let lines = vec![
        Line::from(vec![
            Span::styled(
                m.metric_name.as_str(),
                Style::default()
                    .fg(Color::White)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(format!("  [{}]", m.scope), Style::default().fg(Color::Gray)),
            Span::raw("   "),
            Span::styled(format!(" {} ", m.verdict.badge()), verdict_style(m.verdict)),
        ]),
        Line::from(vec![
            Span::styled("Reproduced: ", Style::default().fg(Color::DarkGray)),
            Span::styled(repro, Style::default().fg(Color::Cyan)),
            Span::styled("   Paper Ref: ", Style::default().fg(Color::DarkGray)),
            Span::styled(ref_val, Style::default().fg(Color::LightBlue)),
            Span::styled("   Delta: ", Style::default().fg(Color::DarkGray)),
            Span::styled(delta, delta_style(m.verdict)),
        ]),
        Line::from(Span::styled(
            verdict_note,
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::ITALIC),
        )),
        Line::from(""),
        Line::from(Span::styled(
            m.explanation.as_str(),
            Style::default().fg(Color::White),
        )),
    ];

    let para = Paragraph::new(lines)
        .block(app.styled_block(" Explanation ", false))
        .wrap(Wrap { trim: true })
        .scroll((app.metrics_detail_scroll, 0));
    frame.render_widget(para, area);
}

fn delta_style(verdict: MetricVerdict) -> Style {
    match verdict {
        MetricVerdict::Match | MetricVerdict::WithinTolerance => Style::default().fg(Color::Green),
        MetricVerdict::Mismatch => Style::default().fg(Color::Red),
        MetricVerdict::Partial => Style::default().fg(Color::Yellow),
        MetricVerdict::HostDependent | MetricVerdict::HardwareSpecific => {
            Style::default().fg(Color::Cyan)
        }
    }
}
