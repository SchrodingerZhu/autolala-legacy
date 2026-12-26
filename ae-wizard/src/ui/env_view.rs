use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{List, ListItem, ListState, Paragraph, Wrap};

use crate::ui::app::{App, format_graphics_label};
use crate::ui::menu::{HitTarget, ScrollZone};

pub const ENV_MENU_ITEMS: usize = 8;

pub fn render(frame: &mut Frame, area: Rect, app: &mut App) {
    let columns = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(52), Constraint::Percentage(48)])
        .split(area);

    render_env_details(frame, columns[0], app);
    render_parallelism_menu(frame, columns[1], app);
}

fn render_env_details(frame: &mut Frame, area: Rect, app: &mut App) {
    app.register_scroll(area, ScrollZone::EnvDetails);
    let env = &app.env_info;
    let caps = app.graphics.capabilities();
    let ascii = app.is_ascii();
    let ok_mark = if ascii { "[OK]" } else { "✓" };
    let no_mark = if ascii { "[NO]" } else { "✗" };
    let info_mark = if ascii { "[--]" } else { "○" };

    let quota_str = env
        .effective_cpu_quota
        .map(|q| format!("{q} vCPUs (cgroup)"))
        .unwrap_or_else(|| "none".to_string());

    let mut lines: Vec<Line> = vec![
        section_header("Host Hardware & OS", ascii),
        kv_line("Hostname", &env.hostname, Color::White),
        kv_line("OS / Arch", &format!("{} ({})", env.os_name, env.arch), Color::White),
        kv_line("CPU Model", &env.cpu_model, Color::Cyan),
        kv_line(
            "CPU Cores",
            &format!(
                "{} physical / {} logical | quota: {quota_str}",
                env.physical_cores, env.logical_cores
            ),
            Color::White,
        ),
        kv_line(
            "Memory (RAM)",
            &format!(
                "{:.1} GiB free / {:.1} GiB total",
                env.avail_ram_mb as f64 / 1024.0,
                env.total_ram_mb as f64 / 1024.0
            ),
            Color::White,
        ),
        kv_line(
            "Free Disk",
            &format!("{:.1} GiB available", env.avail_disk_gb),
            if env.avail_disk_gb < 10.0 {
                Color::Yellow
            } else {
                Color::Green
            },
        ),
        kv_line(
            "Container",
            if env.in_container { "Yes (OCI/cgroup)" } else { "No (native)" },
            Color::Cyan,
        ),
        Line::from(""),
        section_header("Capabilities", ascii),
        Line::from(vec![
            Span::styled("  Symbolica License : ", Style::default().fg(Color::DarkGray)),
            if env.symbolica_licensed {
                Span::styled(
                    format!("{ok_mark} Active (parallel analyzer enabled)"),
                    Style::default()
                        .fg(Color::Green)
                        .add_modifier(Modifier::BOLD),
                )
            } else {
                Span::styled(
                    format!("{info_mark} Offline default (analyzer_jobs=1)"),
                    Style::default().fg(Color::Yellow),
                )
            },
        ]),
        Line::from(vec![
            Span::styled("  Cortex-X925 PMU   : ", Style::default().fg(Color::DarkGray)),
            if env.has_cortex_x925_pmu {
                Span::styled(
                    format!(
                        "{ok_mark} Detected ({})",
                        env.pmu_device.as_deref().unwrap_or("armv8_pmuv3_1")
                    ),
                    Style::default()
                        .fg(Color::Green)
                        .add_modifier(Modifier::BOLD),
                )
            } else {
                Span::styled(
                    format!("{info_mark} Not present (simulates 64 KiB 4-way gap)"),
                    Style::default().fg(Color::Cyan),
                )
            },
        ]),
        Line::from(vec![
            Span::styled("  Linux perf        : ", Style::default().fg(Color::DarkGray)),
            if env.perf_available {
                Span::styled(format!("{ok_mark} Available"), Style::default().fg(Color::Green))
            } else {
                Span::styled(
                    format!("{info_mark} Unavailable / restricted"),
                    Style::default().fg(Color::DarkGray),
                )
            },
        ]),
        Line::from(""),
        section_header("Terminal & Graphics", ascii),
        kv_line(
            "TERM / Terminfo",
            &format!(
                "{} ({})",
                caps.term,
                caps.terminfo_name.as_deref().unwrap_or("none")
            ),
            Color::White,
        ),
        kv_line(
            "Colors / Unicode",
            &format!(
                "{} colors (truecolor={}) | Unicode={}",
                caps.max_colors, caps.truecolor, caps.supports_unicode
            ),
            Color::White,
        ),
        kv_line(
            "Graphics Backend",
            &format!(
                "{} (auto: {})",
                format_graphics_label(caps.active_mode),
                format_graphics_label(caps.detected_mode)
            ),
            Color::Cyan,
        ),
        Line::from(""),
        section_header("Workspace Paths", ascii),
        kv_line("Repo Root", &env.repo_root.display().to_string(), Color::Gray),
        kv_line("Work Dir", &env.work_dir.display().to_string(), Color::Gray),
        kv_line("SQLite DB", &app.db_path.display().to_string(), Color::LightBlue),
        Line::from(""),
        section_header(&format!("Detected Toolchain ({} tools)", env.tools.len()), ascii),
    ];

    for tool in &env.tools {
        let (mark, style) = if tool.available {
            (ok_mark, Style::default().fg(Color::Green))
        } else {
            (no_mark, Style::default().fg(Color::Red))
        };
        let ver = tool
            .version
            .as_deref()
            .map(|v| format!(" ({v})"))
            .unwrap_or_default();
        lines.push(Line::from(vec![
            Span::styled(format!("  {mark} "), style),
            Span::styled(
                format!("{:<16}", tool.name),
                Style::default()
                    .fg(Color::White)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(ver, Style::default().fg(Color::Cyan)),
        ]));
    }

    let para = Paragraph::new(lines)
        .block(app.styled_block(" Detected Environment ", false))
        .wrap(Wrap { trim: false })
        .scroll((app.env_scroll, 0));
    frame.render_widget(para, area);
}

fn render_parallelism_menu(frame: &mut Frame, area: Rect, app: &mut App) {
    let warn_h = if area.height < 20 { 5 } else { 7 };
    let sections = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(10), Constraint::Length(warn_h)])
        .split(area);

    let cfg = &app.parallel_cfg;
    let ascii = app.is_ascii();
    let (dec_s, inc_s) = if ascii { ("[-]", "[+]") } else { ("◀", "▶") };

    let rows_meta: Vec<(String, Option<String>, &'static str)> = vec![
        (
            "sim_jobs".to_string(),
            Some(format!("{dec_s} {:>2} {inc_s}", cfg.sim_jobs)),
            "Parallel simulator workers (Cachegrind, Dinero IV, trace replay). Adjust with ←/→ or click ◀/▶.",
        ),
        (
            "analyzer_jobs".to_string(),
            Some(format!("{dec_s} {:>2} {inc_s}", cfg.analyzer_jobs)),
            "Concurrent AutoLALA symbolic analyzer processes (1 offline; higher with Symbolica license).",
        ),
        (
            "rayon_threads".to_string(),
            Some(format!("{dec_s} {:>2} {inc_s}", cfg.rayon_threads)),
            "Internal Rayon thread pool size per worker process.",
        ),
        (
            "run_mode".to_string(),
            Some(format!("{} ▾", cfg.run_mode)),
            "Quick (Kick-the-Tires, ~20-60s/dataset) vs Full complete paper evaluation.",
        ),
        (
            "keep_large_traces".to_string(),
            Some(if cfg.keep_large_traces {
                "ON".to_string()
            } else {
                "OFF (auto-clean)".to_string()
            }),
            "Keep multi-GB parallel hardware traces after replay (OFF saves disk space automatically).",
        ),
        (
            if app.env_info.symbolica_licensed {
                "Symbolica License (Active)...".to_string()
            } else {
                "Symbolica License Setup (Rust API)...".to_string()
            },
            None,
            "Request a free Hobbyist or 30-day Trial key directly via Symbolica's Rust API, or apply a key.",
        ),
        (
            format!(
                "Graphics Renderer ({})...",
                format_graphics_label(app.graphics.capabilities().active_mode)
            ),
            None,
            "Select terminal image/ASCII backend (Auto, Kitty, Sixel, iTerm2, Halfblocks, Braille, ASCII).",
        ),
        (
            "Restore Safe Host Defaults".to_string(),
            None,
            "Reset all parallelism settings to safe host-detected defaults.",
        ),
    ];

    let items: Vec<ListItem> = rows_meta
        .iter()
        .map(|(label, value, _)| {
            let line = if let Some(val) = value {
                Line::from(vec![
                    Span::styled(
                        format!("{label:<18}"),
                        Style::default()
                            .fg(Color::White)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::raw("  "),
                    Span::styled(
                        val.as_str(),
                        Style::default()
                            .fg(Color::Cyan)
                            .add_modifier(Modifier::BOLD),
                    ),
                ])
            } else {
                Line::from(Span::styled(
                    label.as_str(),
                    Style::default()
                        .fg(Color::Yellow)
                        .add_modifier(Modifier::BOLD),
                ))
            };
            ListItem::new(line)
        })
        .collect();

    let selected = app.env_selected_knob.min(ENV_MENU_ITEMS - 1);
    let mut state = ListState::default();
    state.select(Some(selected));

    let block = app.styled_block(" Settings & Actions (↑/↓, ←/→, Enter) ", true);
    let list_inner = block.inner(sections[0]);
    let list = List::new(items)
        .block(block)
        .highlight_style(
            Style::default()
                .bg(Color::DarkGray)
                .add_modifier(Modifier::BOLD),
        )
        .highlight_symbol(if ascii { "> " } else { "▸ " });

    frame.render_stateful_widget(list, sections[0], &mut state);

    let dec_w = unicode_width::UnicodeWidthStr::width(dec_s) as u16;
    let inc_w = unicode_width::UnicodeWidthStr::width(inc_s) as u16;
    // Highlight symbol ("▸ " / "> ", width 2) + label (width 18) + gap ("  ", width 2) = 22.
    // Value layout: "{dec_s} {:>2} {inc_s}" -> dec at +22..+22+dec_w, inc at +22+dec_w+4..
    let offset = state.offset();
    for (vis_idx, idx) in (offset..ENV_MENU_ITEMS).enumerate() {
        let y = list_inner.y.saturating_add(vis_idx as u16);
        if y >= list_inner.y + list_inner.height {
            break;
        }
        // Register the full row fallback FIRST so reverse hit-testing matches ◀/▶ before the row.
        app.register_hit(
            Rect {
                x: list_inner.x,
                y,
                width: list_inner.width,
                height: 1,
            },
            HitTarget::EnvItem(idx),
        );
        if idx < 3 && list_inner.width > 24 {
            let right_edge = list_inner.x + list_inner.width;
            let dec_x = list_inner.x.saturating_add(22);
            let inc_x = dec_x.saturating_add(dec_w).saturating_add(4);
            let dec_hit_w = dec_w.max(2).min(right_edge.saturating_sub(dec_x));
            if dec_hit_w > 0 {
                app.register_hit(
                    Rect {
                        x: dec_x,
                        y,
                        width: dec_hit_w,
                        height: 1,
                    },
                    HitTarget::EnvDelta(idx, -1),
                );
            }
            let inc_hit_w = inc_w.max(2).min(right_edge.saturating_sub(inc_x));
            if inc_hit_w > 0 {
                app.register_hit(
                    Rect {
                        x: inc_x,
                        y,
                        width: inc_hit_w,
                        height: 1,
                    },
                    HitTarget::EnvDelta(idx, 1),
                );
            }
        }
    }

    // Lower description & validation card for the currently highlighted setting
    let ok_mark = if ascii { "[OK]" } else { "✓" };
    let warn_mark = if ascii { "[!]" } else { "⚠" };
    let active_desc = rows_meta[selected].2;

    let mut note_lines = vec![
        Line::from(Span::styled(active_desc, Style::default().fg(Color::White))),
        Line::from(vec![
            Span::styled("SQLite state: ", Style::default().fg(Color::DarkGray)),
            Span::styled(
                format!("{ok_mark} Saved automatically"),
                Style::default().fg(Color::Green),
            ),
        ]),
    ];

    if app.env_warnings.is_empty() {
        note_lines.push(Line::from(Span::styled(
            format!("{ok_mark} Within safe host CPU & RAM limits."),
            Style::default().fg(Color::Green),
        )));
    } else {
        for w in &app.env_warnings {
            note_lines.push(Line::from(Span::styled(
                format!("{warn_mark} {w}"),
                Style::default().fg(Color::Yellow),
            )));
        }
    }

    let warn_para = Paragraph::new(note_lines)
        .block(app.styled_block(" Details & Validation ", false))
        .wrap(Wrap { trim: true });
    frame.render_widget(warn_para, sections[1]);
}

fn section_header(title: &str, ascii: bool) -> Line<'static> {
    let prefix = if ascii { "--" } else { "──" };
    Line::from(Span::styled(
        format!("{prefix} {title} "),
        Style::default()
            .fg(Color::Cyan)
            .add_modifier(Modifier::BOLD),
    ))
}

fn kv_line(key: &str, value: &str, val_color: Color) -> Line<'static> {
    Line::from(vec![
        Span::styled(format!("  {key:<18}: "), Style::default().fg(Color::DarkGray)),
        Span::styled(value.to_string(), Style::default().fg(val_color)),
    ])
}
