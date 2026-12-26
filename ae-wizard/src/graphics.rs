//! Terminal capability detection (terminfo + environment + stdio protocol probing)
//! and multi-tier graphics rendering engine for the ASPLOS '27 AutoLALA AE wizard.
//!
//! Tier hierarchy for [`GraphicsMode::Auto`]:
//! 1. [`GraphicsMode::Kitty`] — Kitty Graphics Protocol (`ratatui-image`)
//! 2. [`GraphicsMode::Sixel`] — Sixel Graphics Protocol (`ratatui-image`)
//! 3. [`GraphicsMode::Iterm2`] — iTerm2 Inline Images Protocol (`ratatui-image`)
//! 4. [`GraphicsMode::Halfblocks`] — 24-bit RGB Unicode halfblocks (`▀`/`▄`)
//! 5. [`GraphicsMode::Braille`] — 2×4 Unicode Braille luminance-dithered rendering
//! 6. [`GraphicsMode::Ascii`] — Strictly 7-bit shaded ASCII art (` .:-=+*#%@`)

use std::env;
use std::fmt;
use std::io::{self, IsTerminal};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use image::imageops::FilterType;
use image::{DynamicImage, ImageReader, RgbImage};
use ratatui::Frame;
use ratatui::layout::{Alignment, Constraint, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::symbols::{self, Marker};
use ratatui::text::Span;
use ratatui::widgets::{Axis, Block, Chart, Dataset, GraphType, LegendPosition, Paragraph};
use ratatui_image::picker::{Picker, ProtocolType};
use ratatui_image::protocol::StatefulProtocol;
use ratatui_image::{Resize, StatefulImage};
use terminfo::capability as ti_cap;

use crate::types::{CurveSeries, GraphicsMode, TerminalCapabilities};

/// Strictly 7-bit ASCII luminance ramp (darkest to brightest / lightest ink to darkest ink).
const ASCII_RAMP: &[u8] = b" .:-=+*#%@";

/// 16 Unicode Block Elements representing all 2x2 subpixel combinations:
/// bit 0 = top-left, bit 1 = top-right, bit 2 = bottom-left, bit 3 = bottom-right.
const QUADRANT_BLOCKS: [char; 16] = [
    ' ', '▘', '▝', '▀', '▖', '▌', '▞', '▛', '▗', '▚', '▐', '▜', '▄', '▙', '▟', '█',
];

/// 4x4 Bayer ordered-dithering threshold matrix normalized to `[0.0, 1.0)`.
const BAYER_4X4: [[f32; 4]; 4] = [
    [0.5 / 16.0, 8.5 / 16.0, 2.5 / 16.0, 10.5 / 16.0],
    [12.5 / 16.0, 4.5 / 16.0, 14.5 / 16.0, 6.5 / 16.0],
    [3.5 / 16.0, 11.5 / 16.0, 1.5 / 16.0, 9.5 / 16.0],
    [15.5 / 16.0, 7.5 / 16.0, 13.5 / 16.0, 5.5 / 16.0],
];

/// Distinct high-contrast color palette for live XY curve charts.
const CHART_PALETTE: [Color; 5] = [
    Color::Cyan,
    Color::Yellow,
    Color::Green,
    Color::Magenta,
    Color::Red,
];

/// Strictly 7-bit ASCII border set for charts when rendering in `GraphicsMode::Ascii`
/// or non-Unicode terminals.
const ASCII_BORDER_SET: symbols::border::Set<'static> = symbols::border::Set {
    top_left: "+",
    top_right: "+",
    bottom_left: "+",
    bottom_right: "+",
    vertical_left: "|",
    vertical_right: "|",
    horizontal_top: "-",
    horizontal_bottom: "-",
};

/// Default assumed font cell size `(width_px, height_px)` when stdio query is skipped or unsupported.
const DEFAULT_FONT_SIZE: (u16, u16) = (10, 20);

/// Snapshot of environment variables relevant to terminal capability detection.
/// Captured into a plain struct so detection logic is 100% pure and unit-testable
/// without mutating global process environment variables.
#[derive(Debug, Clone, Default)]
struct TerminalEnvSnapshot {
    term: String,
    colorterm: Option<String>,
    term_program: Option<String>,
    lc_terminal: Option<String>,
    kitty_window_id: Option<String>,
    wezterm_executable: Option<String>,
    ghostty_resources_dir: Option<String>,
    iterm_session_id: Option<String>,
    tmux: Option<String>,
    lc_all: Option<String>,
    lc_ctype: Option<String>,
    lang: Option<String>,
    stdout_is_tty: bool,
}

impl TerminalEnvSnapshot {
    fn from_env() -> Self {
        let non_empty = |key: &str| env::var(key).ok().filter(|v| !v.trim().is_empty());
        Self {
            term: env::var("TERM").unwrap_or_default(),
            colorterm: non_empty("COLORTERM"),
            term_program: non_empty("TERM_PROGRAM"),
            lc_terminal: non_empty("LC_TERMINAL"),
            kitty_window_id: non_empty("KITTY_WINDOW_ID"),
            wezterm_executable: non_empty("WEZTERM_EXECUTABLE"),
            ghostty_resources_dir: non_empty("GHOSTTY_RESOURCES_DIR"),
            iterm_session_id: non_empty("ITERM_SESSION_ID"),
            tmux: non_empty("TMUX"),
            lc_all: non_empty("LC_ALL"),
            lc_ctype: non_empty("LC_CTYPE"),
            lang: non_empty("LANG"),
            stdout_is_tty: io::stdout().is_terminal(),
        }
    }
}

/// Snapshot of capabilities read from `terminfo::Database`.
#[derive(Debug, Clone, Default)]
struct TerminfoSnapshot {
    name: Option<String>,
    max_colors: Option<u32>,
    has_set_a_foreground: bool,
    has_set_a_background: bool,
    has_truecolor_cap: bool,
}

impl TerminfoSnapshot {
    fn from_env() -> Self {
        match terminfo::Database::from_env() {
            Ok(db) => Self::from_database(&db),
            Err(_) => Self::default(),
        }
    }

    fn from_database(db: &terminfo::Database) -> Self {
        let max_colors = db
            .get::<ti_cap::MaxColors>()
            .and_then(|c| (c.0 >= 0).then_some(c.0 as u32));
        let has_set_a_foreground = db.get::<ti_cap::SetAForeground>().is_some();
        let has_set_a_background = db.get::<ti_cap::SetABackground>().is_some();
        let has_truecolor_cap =
            db.raw("Tc").is_some() || db.raw("RGB").is_some() || db.raw("setrgbf").is_some();
        Self {
            name: Some(db.name().to_string()),
            max_colors,
            has_set_a_foreground,
            has_set_a_background,
            has_truecolor_cap,
        }
    }
}

/// Loaded plot image together with its lazily-initialized `ratatui-image` stateful protocol.
pub struct LoadedPlot {
    pub path: PathBuf,
    pub title: String,
    pub dimensions: (u32, u32),
    image: DynamicImage,
    protocol: Option<StatefulProtocol>,
    protocol_mode: Option<GraphicsMode>,
}

impl LoadedPlot {
    /// Wrap an already-decoded [`DynamicImage`] as a [`LoadedPlot`].
    pub fn from_image(path: PathBuf, title: impl Into<String>, image: DynamicImage) -> Self {
        let dimensions = (image.width(), image.height());
        Self {
            path,
            title: title.into(),
            dimensions,
            image,
            protocol: None,
            protocol_mode: None,
        }
    }

    /// Borrow the underlying decoded image.
    pub fn image(&self) -> &DynamicImage {
        &self.image
    }
}

impl fmt::Debug for LoadedPlot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoadedPlot")
            .field("path", &self.path)
            .field("title", &self.title)
            .field("dimensions", &self.dimensions)
            .field("protocol_mode", &self.protocol_mode)
            .field("has_protocol", &self.protocol.is_some())
            .finish()
    }
}

/// Multi-backend terminal graphics engine supporting Kitty, Sixel, iTerm2,
/// 24-bit RGB Halfblocks, 2×4 Unicode Braille dithering, and pure 7-bit ASCII art.
#[derive(Debug)]
pub struct GraphicsEngine {
    caps: TerminalCapabilities,
    picker: Picker,
}

/// Detect terminal capabilities via `terminfo`, environment variables, and (optionally)
/// live stdio protocol probing, resolving `requested` into [`TerminalCapabilities`].
pub fn detect_terminal_capabilities(
    requested: GraphicsMode,
    query_stdio: bool,
) -> TerminalCapabilities {
    detect_with_picker(requested, query_stdio).0
}

/// Render an image to lines of text for CLI preview or headless tests.
///
/// - When `unicode_blocks == false`, outputs strictly 7-bit ASCII characters (` .:-=+*#%@`).
/// - When `unicode_blocks == true`, outputs crisp 2×2 Unicode Quadrant Block characters
///   (`U+2580..U+259F`) with 4×4 Bayer ordered dithering.
pub fn render_image_to_ascii(
    img: &DynamicImage,
    cols: u16,
    rows: u16,
    unicode_blocks: bool,
) -> Vec<String> {
    if cols == 0 || rows == 0 || img.width() == 0 || img.height() == 0 {
        return Vec::new();
    }

    let (target_cols, target_rows) = fit_cell_grid(
        img.width(),
        img.height(),
        cols,
        rows,
        DEFAULT_FONT_SIZE,
    );
    if target_cols == 0 || target_rows == 0 {
        return Vec::new();
    }

    if unicode_blocks {
        let sub_w = u32::from(target_cols) * 2;
        let sub_h = u32::from(target_rows) * 2;
        let rgb = img
            .resize_exact(sub_w, sub_h, FilterType::Triangle)
            .to_rgb8();
        let stats = analyze_image_tone(&rgb);

        let mut lines = Vec::with_capacity(usize::from(target_rows));
        for cy in 0..u32::from(target_rows) {
            let mut line = String::with_capacity(usize::from(target_cols) * 3);
            for cx in 0..u32::from(target_cols) {
                let mut bits = 0usize;
                let base_x = cx * 2;
                let base_y = cy * 2;
                let coords = [
                    (base_x, base_y, 0usize),
                    (base_x + 1, base_y, 1usize),
                    (base_x, base_y + 1, 2usize),
                    (base_x + 1, base_y + 1, 3usize),
                ];
                for (px, py, bit) in coords {
                    let p = rgb.get_pixel(px, py).0;
                    let intensity = pixel_display_intensity(p, &stats);
                    let threshold = BAYER_4X4[(py as usize) & 3][(px as usize) & 3];
                    if intensity > threshold {
                        bits |= 1 << bit;
                    }
                }
                line.push(QUADRANT_BLOCKS[bits]);
            }
            lines.push(line);
        }
        lines
    } else {
        let rgb = img
            .resize_exact(
                u32::from(target_cols),
                u32::from(target_rows),
                FilterType::Triangle,
            )
            .to_rgb8();
        let stats = analyze_image_tone(&rgb);

        let mut lines = Vec::with_capacity(usize::from(target_rows));
        for y in 0..u32::from(target_rows) {
            let mut line = String::with_capacity(usize::from(target_cols));
            for x in 0..u32::from(target_cols) {
                let p = rgb.get_pixel(x, y).0;
                let intensity = pixel_display_intensity(p, &stats);
                line.push(intensity_to_ascii_char(intensity));
            }
            lines.push(line);
        }
        lines
    }
}

impl GraphicsEngine {
    /// Detect terminal capabilities and initialize the graphics engine.
    ///
    /// Set `query_stdio = true` only when running interactively on a TTY (before entering
    /// raw event reading); set `query_stdio = false` for non-interactive CLI commands and tests.
    pub fn detect(requested: GraphicsMode, query_stdio: bool) -> Self {
        let (caps, picker) = detect_with_picker(requested, query_stdio);
        Self { caps, picker }
    }

    /// Inspect detected and active terminal graphics capabilities.
    pub fn capabilities(&self) -> &TerminalCapabilities {
        &self.caps
    }

    /// Switch the active graphics backend.
    ///
    /// Passing [`GraphicsMode::Auto`] restores the auto-detected best mode.
    /// Switching among `Kitty`, `Sixel`, `Iterm2`, and `Halfblocks` updates the underlying
    /// `ratatui-image` [`Picker`] protocol type immediately.
    pub fn set_mode(&mut self, mode: GraphicsMode) {
        let effective = match mode {
            GraphicsMode::Auto => self.caps.detected_mode,
            other => other,
        };
        self.caps.active_mode = effective;
        if let Some(proto) = graphics_mode_to_protocol_type(effective) {
            self.picker.set_protocol_type(proto);
        }
    }

    /// Cycle to the next concrete graphics backend in order:
    /// `Kitty -> Sixel -> Iterm2 -> Halfblocks -> Braille -> Ascii -> Kitty`.
    pub fn cycle_mode(&mut self) -> GraphicsMode {
        let next = match self.caps.active_mode.next_cycle() {
            GraphicsMode::Auto => GraphicsMode::Kitty,
            other => other,
        };
        self.set_mode(next);
        next
    }

    /// Load a PNG or JPEG plot from disk into a [`LoadedPlot`] ready for rendering.
    pub fn load_plot(&mut self, path: &Path, title: impl Into<String>) -> Result<LoadedPlot> {
        let reader = ImageReader::open(path)
            .with_context(|| format!("failed to open plot image `{}`", path.display()))?
            .with_guessed_format()
            .with_context(|| format!("failed to detect image format for `{}`", path.display()))?;
        let image = reader
            .decode()
            .with_context(|| format!("failed to decode plot image `{}`", path.display()))?;

        if image.width() == 0 || image.height() == 0 {
            bail!("plot image `{}` has zero dimensions", path.display());
        }

        Ok(LoadedPlot::from_image(path.to_path_buf(), title, image))
    }

    /// Render a [`LoadedPlot`] into `area` using the currently active graphics backend.
    pub fn render_plot(&mut self, frame: &mut Frame, area: Rect, plot: &mut LoadedPlot) {
        if area.width == 0 || area.height == 0 {
            return;
        }

        let mode = match self.caps.active_mode {
            GraphicsMode::Auto => self.caps.detected_mode,
            explicit => explicit,
        };

        match mode {
            GraphicsMode::Kitty
            | GraphicsMode::Sixel
            | GraphicsMode::Iterm2
            | GraphicsMode::Halfblocks => {
                if let Some(proto) = graphics_mode_to_protocol_type(mode)
                    && self.picker.protocol_type() != proto
                {
                    self.picker.set_protocol_type(proto);
                }
                if plot.protocol.is_none() || plot.protocol_mode != Some(mode) {
                    plot.protocol = Some(self.picker.new_resize_protocol(plot.image.clone()));
                    plot.protocol_mode = Some(mode);
                }

                clear_rect(frame, area);

                if let Some(protocol) = plot.protocol.as_mut() {
                    let resize = Resize::Fit(Some(FilterType::Triangle));
                    let fitted = protocol.size_for(resize.clone(), area.into());
                    let render_area = center_rect(
                        area,
                        fitted.width.min(area.width),
                        fitted.height.min(area.height),
                    );
                    if render_area.width > 0 && render_area.height > 0 {
                        let widget = StatefulImage::default().resize(resize);
                        frame.render_stateful_widget(widget, render_area, protocol);
                    }
                }
            }
            GraphicsMode::Braille => {
                clear_rect(frame, area);
                self.render_plot_braille(frame, area, &plot.image);
            }
            GraphicsMode::Ascii | GraphicsMode::Auto => {
                clear_rect(frame, area);
                self.render_plot_ascii(frame, area, &plot.image);
            }
        }
    }

    /// Render live interactive XY curves (partial reproduced results, miss-ratio curves,
    /// problem-size scaling, or derivation walkthrough curves) using [`ratatui::widgets::Chart`].
    pub fn render_curves(
        &self,
        frame: &mut Frame,
        area: Rect,
        title: &str,
        x_label: &str,
        y_label: &str,
        series: &[CurveSeries],
    ) {
        if area.width < 2 || area.height < 2 {
            return;
        }

        let active = match self.caps.active_mode {
            GraphicsMode::Auto => self.caps.detected_mode,
            explicit => explicit,
        };
        let use_unicode = self.caps.supports_unicode && active != GraphicsMode::Ascii;
        let use_color = self.caps.truecolor || self.caps.max_colors >= 16;

        let border_style = if use_color {
            Style::default().fg(Color::DarkGray)
        } else {
            Style::default()
        };
        let title_style = if use_color {
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().add_modifier(Modifier::BOLD)
        };

        let mut block = Block::bordered()
            .border_set(if use_unicode {
                symbols::border::ROUNDED
            } else {
                ASCII_BORDER_SET
            })
            .border_style(border_style);
        if !title.is_empty() {
            block = block.title(Span::styled(format!(" {title} "), title_style));
        }

        // Convert points to finite `(f64, f64)` slices owned for the lifetime of this draw call.
        let cleaned_series: Vec<CleanedCurveSeries> = series
            .iter()
            .map(|s| {
                let pts: Vec<(f64, f64)> = s
                    .points
                    .iter()
                    .filter(|p| p.x.is_finite() && p.y.is_finite())
                    .map(|p| (p.x, p.y))
                    .collect();
                (s.name.clone(), pts, s.dashed)
            })
            .filter(|(_, pts, _)| !pts.is_empty())
            .collect();

        if cleaned_series.is_empty() || area.width < 8 || area.height < 5 {
            let msg = if cleaned_series.is_empty() {
                "Waiting for curve data..."
            } else {
                "Area too small for chart"
            };
            let placeholder = Paragraph::new(msg)
                .alignment(Alignment::Center)
                .style(if use_color {
                    Style::default().fg(Color::DarkGray)
                } else {
                    Style::default()
                })
                .block(block);
            frame.render_widget(placeholder, area);
            return;
        }

        let (x_bounds, y_bounds) = compute_curve_bounds(&cleaned_series);
        let marker = if use_unicode {
            Marker::Braille
        } else {
            Marker::Dot
        };

        let datasets: Vec<Dataset<'_>> = cleaned_series
            .iter()
            .enumerate()
            .map(|(idx, (name, pts, dashed))| {
                let mut style = if use_color {
                    Style::default().fg(CHART_PALETTE[idx % CHART_PALETTE.len()])
                } else {
                    Style::default()
                };
                if *dashed {
                    style = style.add_modifier(Modifier::DIM);
                } else {
                    style = style.add_modifier(Modifier::BOLD);
                }

                let graph_type = if pts.len() <= 1 {
                    GraphType::Scatter
                } else {
                    GraphType::Line
                };

                Dataset::default()
                    .name(name.as_str())
                    .marker(marker)
                    .graph_type(graph_type)
                    .style(style)
                    .data(pts.as_slice())
            })
            .collect();

        let axis_style = if use_color {
            Style::default().fg(Color::Gray)
        } else {
            Style::default()
        };
        let label_style = if use_color {
            Style::default().fg(Color::White)
        } else {
            Style::default()
        };

        let x_mid = 0.5 * (x_bounds[0] + x_bounds[1]);
        let y_mid = 0.5 * (y_bounds[0] + y_bounds[1]);

        let mut x_axis = Axis::default()
            .style(axis_style)
            .bounds(x_bounds)
            .labels([
                Span::styled(format_axis_value(x_bounds[0]), label_style),
                Span::styled(format_axis_value(x_mid), label_style),
                Span::styled(format_axis_value(x_bounds[1]), label_style),
            ]);
        if !x_label.is_empty() {
            x_axis = x_axis.title(Span::styled(x_label, label_style));
        }

        let mut y_axis = Axis::default()
            .style(axis_style)
            .bounds(y_bounds)
            .labels([
                Span::styled(format_axis_value(y_bounds[0]), label_style),
                Span::styled(format_axis_value(y_mid), label_style),
                Span::styled(format_axis_value(y_bounds[1]), label_style),
            ]);
        if !y_label.is_empty() {
            y_axis = y_axis.title(Span::styled(y_label, label_style));
        }

        let chart = Chart::new(datasets)
            .block(block)
            .x_axis(x_axis)
            .y_axis(y_axis)
            .legend_position(Some(LegendPosition::TopRight))
            .hidden_legend_constraints((Constraint::Ratio(1, 2), Constraint::Ratio(1, 2)));

        frame.render_widget(chart, area);
    }

    /// Associated-function wrapper around [`render_image_to_ascii`] for CLI previews and tests.
    pub fn render_image_to_ascii(
        img: &DynamicImage,
        cols: u16,
        rows: u16,
        unicode_blocks: bool,
    ) -> Vec<String> {
        render_image_to_ascii(img, cols, rows, unicode_blocks)
    }

    /// Render a high-resolution 2×4 Unicode Braille luminance-dithered image into `area`,
    /// tinting each cell by the average color of its lit dots.
    fn render_plot_braille(&self, frame: &mut Frame, area: Rect, img: &DynamicImage) {
        if area.width == 0 || area.height == 0 || img.width() == 0 || img.height() == 0 {
            return;
        }

        let (grid_cols, grid_rows) = fit_cell_grid(
            img.width(),
            img.height(),
            area.width,
            area.height,
            self.caps.font_size,
        );
        if grid_cols == 0 || grid_rows == 0 {
            return;
        }

        let target = center_rect(area, grid_cols, grid_rows);
        let sub_w = u32::from(target.width) * 2;
        let sub_h = u32::from(target.height) * 4;
        let rgb = img
            .resize_exact(sub_w, sub_h, FilterType::Triangle)
            .to_rgb8();
        let stats = analyze_image_tone(&rgb);

        let buf = frame.buffer_mut();
        for cy in 0..target.height {
            for cx in 0..target.width {
                let mut dots = [[false; 2]; 4];
                let mut on_r = 0u32;
                let mut on_g = 0u32;
                let mut on_b = 0u32;
                let mut on_count = 0u32;
                let mut all_r = 0u32;
                let mut all_g = 0u32;
                let mut all_b = 0u32;

                let base_x = u32::from(cx) * 2;
                let base_y = u32::from(cy) * 4;
                for dy in 0..4u32 {
                    for dx in 0..2u32 {
                        let px = base_x + dx;
                        let py = base_y + dy;
                        let p = rgb.get_pixel(px, py).0;
                        all_r += u32::from(p[0]);
                        all_g += u32::from(p[1]);
                        all_b += u32::from(p[2]);

                        let intensity = pixel_display_intensity(p, &stats);
                        let threshold = BAYER_4X4[(py as usize) & 3][(px as usize) & 3];
                        if intensity > threshold {
                            dots[dy as usize][dx as usize] = true;
                            on_r += u32::from(p[0]);
                            on_g += u32::from(p[1]);
                            on_b += u32::from(p[2]);
                            on_count += 1;
                        }
                    }
                }

                let ch = encode_braille_cell(dots);
                let style = if on_count > 0 {
                    let avg = [
                        (on_r / on_count) as u8,
                        (on_g / on_count) as u8,
                        (on_b / on_count) as u8,
                    ];
                    let display_rgb = adjust_rgb_for_dark_terminal(avg, stats.is_light_bg_plot);
                    self.foreground_style_for_rgb(display_rgb)
                } else {
                    let avg = [(all_r / 8) as u8, (all_g / 8) as u8, (all_b / 8) as u8];
                    let display_rgb = adjust_rgb_for_dark_terminal(avg, stats.is_light_bg_plot);
                    self.foreground_style_for_rgb(display_rgb)
                };

                let cell = &mut buf[(target.x + cx, target.y + cy)];
                let mut ch_buf = [0u8; 4];
                cell.set_symbol(ch.encode_utf8(&mut ch_buf));
                cell.set_style(style);
            }
        }
    }

    /// Render a clean, high-contrast, strictly 7-bit ASCII shaded image into `area`,
    /// applying ANSI colors only when the terminal supports at least 16 colors.
    fn render_plot_ascii(&self, frame: &mut Frame, area: Rect, img: &DynamicImage) {
        if area.width == 0 || area.height == 0 || img.width() == 0 || img.height() == 0 {
            return;
        }

        let (grid_cols, grid_rows) = fit_cell_grid(
            img.width(),
            img.height(),
            area.width,
            area.height,
            self.caps.font_size,
        );
        if grid_cols == 0 || grid_rows == 0 {
            return;
        }

        let target = center_rect(area, grid_cols, grid_rows);
        let rgb = img
            .resize_exact(
                u32::from(target.width),
                u32::from(target.height),
                FilterType::Triangle,
            )
            .to_rgb8();
        let stats = analyze_image_tone(&rgb);

        let buf = frame.buffer_mut();
        for cy in 0..target.height {
            for cx in 0..target.width {
                let p = rgb.get_pixel(u32::from(cx), u32::from(cy)).0;
                let intensity = pixel_display_intensity(p, &stats);
                let ch = intensity_to_ascii_char(intensity);
                let style = if ch == ' ' {
                    Style::default()
                } else {
                    let display_rgb = adjust_rgb_for_dark_terminal(p, stats.is_light_bg_plot);
                    self.foreground_style_for_rgb(display_rgb)
                };

                let cell = &mut buf[(target.x + cx, target.y + cy)];
                let mut ch_buf = [0u8; 4];
                cell.set_symbol(ch.encode_utf8(&mut ch_buf));
                cell.set_style(style);
            }
        }
    }

    /// Map an RGB triple to the best [`Style`] supported by the current terminal capabilities.
    fn foreground_style_for_rgb(&self, rgb: [u8; 3]) -> Style {
        if self.caps.truecolor {
            Style::default().fg(Color::Rgb(rgb[0], rgb[1], rgb[2]))
        } else if self.caps.max_colors >= 256 {
            Style::default().fg(Color::Indexed(rgb_to_ansi256(rgb[0], rgb[1], rgb[2])))
        } else if self.caps.max_colors >= 16 {
            Style::default().fg(rgb_to_ansi16(rgb[0], rgb[1], rgb[2]))
        } else {
            Style::default()
        }
    }
}

/// Core detection routine returning both [`TerminalCapabilities`] and a synchronized [`Picker`].
fn detect_with_picker(
    requested: GraphicsMode,
    query_stdio: bool,
) -> (TerminalCapabilities, Picker) {
    let env_snap = TerminalEnvSnapshot::from_env();
    let ti_snap = TerminfoSnapshot::from_env();

    // Query cell pixel dimensions via non-blocking TIOCGWINSZ ioctl (never writes
    // blocking escape sequences or spawns leaking stdin-reading threads).
    let font_size = if query_stdio && env_snap.stdout_is_tty {
        crossterm::terminal::window_size()
            .ok()
            .filter(|ws| ws.columns > 0 && ws.rows > 0 && ws.width > 0 && ws.height > 0)
            .map(|ws| (ws.width / ws.columns, ws.height / ws.rows))
            .filter(|&(w, h)| w > 0 && h > 0)
            .unwrap_or(DEFAULT_FONT_SIZE)
    } else {
        DEFAULT_FONT_SIZE
    };

    #[allow(deprecated)]
    let mut picker = Picker::from_fontsize(font_size.into());

    let caps = classify_capabilities(
        &env_snap,
        &ti_snap,
        None,
        false,
        font_size,
        requested,
    );

    let proto = graphics_mode_to_protocol_type(caps.active_mode).unwrap_or(ProtocolType::Halfblocks);
    picker.set_protocol_type(proto);

    (caps, picker)
}

/// Pure, deterministic capability classifier combining `terminfo`, environment variables,
/// and optional `Picker` stdio-query results.
fn classify_capabilities(
    env: &TerminalEnvSnapshot,
    ti: &TerminfoSnapshot,
    picker_proto: Option<ProtocolType>,
    stdio_queried: bool,
    font_size: (u16, u16),
    requested: GraphicsMode,
) -> TerminalCapabilities {
    let term_display = if env.term.trim().is_empty() {
        "unknown".to_string()
    } else {
        env.term.trim().to_string()
    };
    let term_lower = term_display.to_ascii_lowercase();
    let term_program_lower = env
        .term_program
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase())
        .unwrap_or_default();
    let lc_terminal_lower = env
        .lc_terminal
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase())
        .unwrap_or_default();
    let colorterm_lower = env
        .colorterm
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase())
        .unwrap_or_default();

    let is_dumb = is_dumb_or_minimal_term(&term_lower);
    let is_linux_console = term_lower == "linux";

    let supports_unicode = if is_dumb {
        false
    } else {
        detect_utf8_support(env, &term_lower)
    };

    let truecolor = if is_dumb || is_linux_console {
        false
    } else {
        colorterm_lower.contains("truecolor")
            || colorterm_lower.contains("24bit")
            || ti.has_truecolor_cap
            || term_lower.contains("direct")
            || term_lower.contains("truecolor")
            || term_lower.contains("24bit")
            || env.kitty_window_id.is_some()
            || env.ghostty_resources_dir.is_some()
            || env.wezterm_executable.is_some()
            || term_lower.contains("kitty")
            || term_lower.contains("ghostty")
            || term_lower.contains("alacritty")
            || term_lower.contains("wezterm")
            || term_lower.starts_with("foot")
            || term_lower.contains("contour")
            || matches_known_truecolor_program(&term_program_lower)
    };

    let max_colors = if is_dumb {
        0
    } else if let Some(c) = ti.max_colors {
        c
    } else if truecolor {
        16_777_216
    } else {
        infer_colors_from_term(&term_lower, ti.has_set_a_foreground)
    };

    let (detected_mode, detection_reason) = if is_dumb {
        (
            GraphicsMode::Ascii,
            format!("minimal terminal TERM={term_display} -> ASCII fallback"),
        )
    } else if picker_proto == Some(ProtocolType::Kitty) {
        (
            GraphicsMode::Kitty,
            "Kitty graphics protocol confirmed via stdio query".to_string(),
        )
    } else if let Some(hint) = kitty_env_hint(env, &term_lower, &term_program_lower) {
        (GraphicsMode::Kitty, format!("Kitty protocol via {hint}"))
    } else if picker_proto == Some(ProtocolType::Sixel) {
        (
            GraphicsMode::Sixel,
            "Sixel graphics protocol confirmed via stdio query".to_string(),
        )
    } else if let Some(hint) = sixel_env_hint(&term_lower, &term_program_lower) {
        (GraphicsMode::Sixel, format!("Sixel protocol via {hint}"))
    } else if picker_proto == Some(ProtocolType::Iterm2) {
        (
            GraphicsMode::Iterm2,
            "iTerm2 inline images confirmed via stdio query".to_string(),
        )
    } else if let Some(hint) =
        iterm2_env_hint(env, &term_program_lower, &lc_terminal_lower)
    {
        (GraphicsMode::Iterm2, format!("iTerm2 protocol via {hint}"))
    } else if supports_unicode && (truecolor || max_colors >= 256) {
        (
            GraphicsMode::Halfblocks,
            "Unicode + 256/truecolor halfblocks (24-bit RGB)".to_string(),
        )
    } else if supports_unicode && max_colors >= 16 {
        (
            GraphicsMode::Braille,
            format!("Unicode + {max_colors}-color Braille fallback"),
        )
    } else if !supports_unicode {
        (
            GraphicsMode::Ascii,
            "non-UTF-8 locale -> 7-bit ASCII art fallback".to_string(),
        )
    } else {
        (
            GraphicsMode::Ascii,
            format!("low color capability ({max_colors} colors) -> 7-bit ASCII art fallback"),
        )
    };

    let active_mode = match requested {
        GraphicsMode::Auto => detected_mode,
        explicit => explicit,
    };

    let mut note_parts = Vec::new();
    match &ti.name {
        Some(name) => {
            let fg_tag = if ti.has_set_a_foreground && ti.has_set_a_background {
                ", setaf/setab"
            } else if ti.has_set_a_foreground {
                ", setaf"
            } else {
                ""
            };
            note_parts.push(format!("terminfo={name} ({max_colors} colors{fg_tag})"));
        }
        None => {
            note_parts.push(format!("terminfo=unavailable (env heuristic: {max_colors} colors)"));
        }
    }
    if env.tmux.is_some() || term_lower.starts_with("tmux") {
        note_parts.push("tmux".to_string());
    }
    if stdio_queried {
        note_parts.push("stdio-probed".to_string());
    }
    note_parts.push(detection_reason);
    if requested != GraphicsMode::Auto && requested != detected_mode {
        note_parts.push(format!(
            "override={requested} (detected={detected_mode})"
        ));
    }

    TerminalCapabilities {
        term: term_display,
        terminfo_name: ti.name.clone(),
        max_colors,
        truecolor,
        supports_unicode,
        detected_mode,
        active_mode,
        font_size,
        notes: note_parts.join("; "),
    }
}

fn is_dumb_or_minimal_term(term_lower: &str) -> bool {
    matches!(
        term_lower,
        "" | "dumb" | "unknown" | "vt100" | "vt102" | "vt52" | "cons25"
    ) || term_lower.starts_with("vt10")
}

fn detect_utf8_support(env: &TerminalEnvSnapshot, term_lower: &str) -> bool {
    let locale = env
        .lc_all
        .as_deref()
        .or(env.lc_ctype.as_deref())
        .or(env.lang.as_deref());

    if let Some(loc) = locale {
        let lower = loc.to_ascii_lowercase();
        return lower.contains("utf-8") || lower.contains("utf8");
    }

    // No explicit locale env var set: assume UTF-8 on known modern terminal emulators,
    // conservative ASCII-only otherwise.
    env.colorterm.is_some()
        || env.term_program.is_some()
        || env.kitty_window_id.is_some()
        || env.wezterm_executable.is_some()
        || env.ghostty_resources_dir.is_some()
        || term_lower.contains("256color")
        || term_lower.contains("direct")
        || term_lower.contains("kitty")
        || term_lower.contains("ghostty")
        || term_lower.contains("alacritty")
        || term_lower.contains("wezterm")
        || term_lower.starts_with("foot")
        || term_lower.contains("tmux")
        || term_lower.contains("xterm")
}

fn matches_known_truecolor_program(term_program_lower: &str) -> bool {
    term_program_lower.contains("iterm")
        || term_program_lower.contains("wezterm")
        || term_program_lower.contains("warp")
        || term_program_lower.contains("ghostty")
        || term_program_lower.contains("vscode")
        || term_program_lower.contains("tabby")
        || term_program_lower.contains("hyper")
        || term_program_lower.contains("alacritty")
        || term_program_lower == "rio"
}

fn infer_colors_from_term(term_lower: &str, has_setaf: bool) -> u32 {
    if term_lower.contains("direct")
        || term_lower.contains("truecolor")
        || term_lower.contains("24bit")
    {
        16_777_216
    } else if term_lower.contains("256color")
        || term_lower.contains("kitty")
        || term_lower.contains("ghostty")
        || term_lower.contains("alacritty")
        || term_lower.contains("wezterm")
        || term_lower.starts_with("foot")
        || term_lower.contains("contour")
    {
        256
    } else if term_lower.contains("16color") {
        16
    } else if has_setaf
        || term_lower.contains("color")
        || term_lower.contains("xterm")
        || term_lower.contains("screen")
        || term_lower.contains("tmux")
        || term_lower.contains("rxvt")
        || term_lower == "linux"
        || term_lower == "ansi"
    {
        8
    } else {
        0
    }
}

fn kitty_env_hint(
    env: &TerminalEnvSnapshot,
    term_lower: &str,
    term_program_lower: &str,
) -> Option<&'static str> {
    if env.kitty_window_id.is_some() {
        Some("KITTY_WINDOW_ID")
    } else if env.ghostty_resources_dir.is_some() {
        Some("GHOSTTY_RESOURCES_DIR")
    } else if term_lower == "xterm-kitty" || term_lower.contains("kitty") {
        Some("TERM=xterm-kitty")
    } else if term_lower == "xterm-ghostty" || term_program_lower == "ghostty" {
        Some("Ghostty")
    } else {
        None
    }
}

fn sixel_env_hint(term_lower: &str, term_program_lower: &str) -> Option<&'static str> {
    if term_lower.contains("sixel") {
        Some("TERM=*sixel*")
    } else if term_lower.starts_with("foot") || term_program_lower == "foot" {
        Some("foot")
    } else if term_lower.contains("mlterm") || term_program_lower == "mlterm" {
        Some("mlterm")
    } else if term_lower.contains("contour") || term_program_lower == "contour" {
        Some("contour")
    } else if term_lower.starts_with("yaft") {
        Some("yaft")
    } else {
        None
    }
}

fn iterm2_env_hint(
    env: &TerminalEnvSnapshot,
    term_program_lower: &str,
    lc_terminal_lower: &str,
) -> Option<&'static str> {
    if term_program_lower.contains("iterm") || lc_terminal_lower.contains("iterm") {
        Some("TERM_PROGRAM=iTerm.app")
    } else if term_program_lower.contains("wezterm") || env.wezterm_executable.is_some() {
        Some("WezTerm")
    } else if term_program_lower.contains("warpterminal") || term_program_lower == "warp" {
        Some("TERM_PROGRAM=WarpTerminal")
    } else if env.iterm_session_id.is_some() {
        Some("ITERM_SESSION_ID")
    } else {
        None
    }
}

fn graphics_mode_to_protocol_type(mode: GraphicsMode) -> Option<ProtocolType> {
    match mode {
        GraphicsMode::Kitty => Some(ProtocolType::Kitty),
        GraphicsMode::Sixel => Some(ProtocolType::Sixel),
        GraphicsMode::Iterm2 => Some(ProtocolType::Iterm2),
        GraphicsMode::Halfblocks => Some(ProtocolType::Halfblocks),
        GraphicsMode::Auto | GraphicsMode::Braille | GraphicsMode::Ascii => None,
    }
}

/// Encode a 2-column × 4-row subpixel dot matrix (`dots[row][col]`) into a Unicode
/// Braille Patterns character in `U+2800..=U+28FF`.
pub(crate) fn encode_braille_cell(dots: [[bool; 2]; 4]) -> char {
    const BIT_MAP: [[u8; 2]; 4] = [
        [0x01, 0x08], // row 0: dot 1 (left), dot 4 (right)
        [0x02, 0x10], // row 1: dot 2 (left), dot 5 (right)
        [0x04, 0x20], // row 2: dot 3 (left), dot 6 (right)
        [0x40, 0x80], // row 3: dot 7 (left), dot 8 (right)
    ];

    let mut mask = 0u8;
    for (row_idx, row) in dots.iter().enumerate() {
        for (col_idx, &lit) in row.iter().enumerate() {
            if lit {
                mask |= BIT_MAP[row_idx][col_idx];
            }
        }
    }
    char::from_u32(0x2800 + u32::from(mask)).unwrap_or(' ')
}

/// Summary tone statistics used to distinguish light-background scientific plots
/// (e.g., white-canvas matplotlib PNGs) from dark-background images or photos.
#[derive(Debug, Clone, Copy)]
struct ImageToneStats {
    is_light_bg_plot: bool,
    min_lum: f32,
    max_lum: f32,
}

fn analyze_image_tone(rgb: &RgbImage) -> ImageToneStats {
    let (w, h) = rgb.dimensions();
    if w == 0 || h == 0 {
        return ImageToneStats {
            is_light_bg_plot: false,
            min_lum: 0.0,
            max_lum: 1.0,
        };
    }

    let mut lum_sum = 0.0f64;
    let mut min_lum = 1.0f32;
    let mut max_lum = 0.0f32;
    let mut border_total = 0u64;
    let mut border_bright = 0u64;

    for (x, y, px) in rgb.enumerate_pixels() {
        let lum = rgb_luminance(px.0);
        lum_sum += f64::from(lum);
        if lum < min_lum {
            min_lum = lum;
        }
        if lum > max_lum {
            max_lum = lum;
        }
        if x == 0 || y == 0 || x + 1 == w || y + 1 == h {
            border_total += 1;
            if lum > 0.85 {
                border_bright += 1;
            }
        }
    }

    let total_pixels = f64::from(w) * f64::from(h);
    let mean_lum = lum_sum / total_pixels;
    let border_bright_frac = if border_total > 0 {
        border_bright as f64 / border_total as f64
    } else {
        0.0
    };

    // Scientific matplotlib figures typically have a clean white canvas (>75% bright border
    // and high overall luminance) with dark axes and colored curves.
    let is_light_bg_plot =
        mean_lum > 0.76 && border_bright_frac >= 0.75 && (max_lum - min_lum) > 0.08;

    ImageToneStats {
        is_light_bg_plot,
        min_lum,
        max_lum,
    }
}

#[inline]
fn rgb_luminance(rgb: [u8; 3]) -> f32 {
    (0.2126 * f32::from(rgb[0]) + 0.7152 * f32::from(rgb[1]) + 0.0722 * f32::from(rgb[2])) / 255.0
}

/// Compute normalized display intensity in `[0.0, 1.0]` for Braille dithering / ASCII shading.
///
/// For white-canvas scientific plots, converts to ink density (`1 - luminance`, boosted by
/// chromatic saturation so bright yellow/cyan curves stand out crisply against white).
/// For dark-background images or general photographs, preserves direct luminance with gentle
/// contrast normalization.
#[inline]
fn pixel_display_intensity(rgb: [u8; 3], stats: &ImageToneStats) -> f32 {
    let lum = rgb_luminance(rgb);
    if stats.is_light_bg_plot {
        let max_c = rgb[0].max(rgb[1]).max(rgb[2]);
        let min_c = rgb[0].min(rgb[1]).min(rgb[2]);
        let chroma = f32::from(max_c - min_c) / 255.0;
        let darkness = (1.0 - lum).clamp(0.0, 1.0);
        // Combine darkness and chromatic ink so both black axes and vivid colored lines pop.
        let ink = darkness.max(chroma * 0.88);
        // Suppress tiny JPEG/antialiasing near-white background noise cleanly to zero.
        if ink < 0.06 {
            0.0
        } else {
            ((ink - 0.06) / 0.94).powf(0.85).clamp(0.0, 1.0)
        }
    } else {
        let range = stats.max_lum - stats.min_lum;
        if range > 0.12 {
            ((lum - stats.min_lum) / range).clamp(0.0, 1.0)
        } else {
            lum.clamp(0.0, 1.0)
        }
    }
}

/// Adjust RGB color for legibility on dark terminal backgrounds when rendering
/// white-background plots in Braille/ASCII mode (e.g., turning black axes into crisp light gray
/// while keeping colored curves vivid).
#[inline]
fn adjust_rgb_for_dark_terminal(rgb: [u8; 3], is_light_bg_plot: bool) -> [u8; 3] {
    if !is_light_bg_plot {
        return rgb;
    }
    let max_c = rgb[0].max(rgb[1]).max(rgb[2]);
    let min_c = rgb[0].min(rgb[1]).min(rgb[2]);
    let chroma = max_c - min_c;

    if chroma < 28 {
        // Near-grayscale ink (axes, gridlines, labels): invert lightness for dark terminal.
        let lum = (rgb_luminance(rgb) * 255.0).round() as u8;
        let v = (255u8.saturating_sub(lum)).max(150);
        [v, v, v]
    } else if max_c < 140 {
        // Dark saturated curve (e.g., navy blue or forest green): lift proportionally so it pops.
        let scale = 175.0 / f32::from(max_c.max(1));
        [
            (f32::from(rgb[0]) * scale).min(255.0) as u8,
            (f32::from(rgb[1]) * scale).min(255.0) as u8,
            (f32::from(rgb[2]) * scale).min(255.0) as u8,
        ]
    } else {
        rgb
    }
}

#[inline]
fn intensity_to_ascii_char(intensity: f32) -> char {
    let clamped = intensity.clamp(0.0, 1.0);
    let max_idx = ASCII_RAMP.len() - 1;
    let idx = (clamped * max_idx as f32).round() as usize;
    ASCII_RAMP[idx.min(max_idx)] as char
}

/// Compute aspect-ratio-preserving terminal grid dimensions `(cols, rows)` inside
/// `(max_cols, max_rows)`, accounting for the terminal cell pixel aspect ratio.
fn fit_cell_grid(
    img_w: u32,
    img_h: u32,
    max_cols: u16,
    max_rows: u16,
    font_size: (u16, u16),
) -> (u16, u16) {
    if img_w == 0 || img_h == 0 || max_cols == 0 || max_rows == 0 {
        return (0, 0);
    }

    let cell_aspect = if font_size.0 > 0 && font_size.1 > 0 {
        (f64::from(font_size.1) / f64::from(font_size.0)).clamp(1.25, 2.75)
    } else {
        2.0
    };

    // Visual bounding box in cell-width units:
    // width = max_cols, height = max_rows * cell_aspect.
    let img_aspect = f64::from(img_w) / f64::from(img_h);
    let box_w = f64::from(max_cols);
    let box_h = f64::from(max_rows) * cell_aspect;

    let (cols_f, rows_f) = if img_aspect >= box_w / box_h {
        let cols = box_w;
        let rows = (cols / img_aspect) / cell_aspect;
        (cols, rows)
    } else {
        let rows = f64::from(max_rows);
        let cols = rows * cell_aspect * img_aspect;
        (cols, rows)
    };

    let cols = (cols_f.round() as u16).clamp(1, max_cols);
    let rows = (rows_f.round() as u16).clamp(1, max_rows);
    (cols, rows)
}

fn center_rect(area: Rect, width: u16, height: u16) -> Rect {
    let w = width.min(area.width);
    let h = height.min(area.height);
    let x = area.x + (area.width.saturating_sub(w)) / 2;
    let y = area.y + (area.height.saturating_sub(h)) / 2;
    Rect::new(x, y, w, h)
}

fn clear_rect(frame: &mut Frame, area: Rect) {
    let buf = frame.buffer_mut();
    for y in area.y..area.y.saturating_add(area.height) {
        for x in area.x..area.x.saturating_add(area.width) {
            let cell = &mut buf[(x, y)];
            cell.set_symbol(" ");
            cell.set_style(Style::default());
        }
    }
}

/// Convert 24-bit RGB to the nearest xterm 256-color palette index (cube + grayscale ramp).
fn rgb_to_ansi256(r: u8, g: u8, b: u8) -> u8 {
    const CUBE_LEVELS: [u8; 6] = [0, 95, 135, 175, 215, 255];

    let nearest_level = |v: u8| -> usize {
        let mut best_i = 0usize;
        let mut best_d = i32::MAX;
        for (i, &lvl) in CUBE_LEVELS.iter().enumerate() {
            let d = (i32::from(v) - i32::from(lvl)).abs();
            if d < best_d {
                best_d = d;
                best_i = i;
            }
        }
        best_i
    };

    let ri = nearest_level(r);
    let gi = nearest_level(g);
    let bi = nearest_level(b);
    let cube_idx = 16u8 + (36 * ri + 6 * gi + bi) as u8;
    let cube_err = color_dist_sq(
        [r, g, b],
        [CUBE_LEVELS[ri], CUBE_LEVELS[gi], CUBE_LEVELS[bi]],
    );

    let gray_avg = ((u16::from(r) + u16::from(g) + u16::from(b)) / 3) as i32;
    let gray_step = ((gray_avg - 8).max(0) / 10).clamp(0, 23);
    let gray_val = (8 + 10 * gray_step) as u8;
    let gray_idx = 232u8 + gray_step as u8;
    let gray_err = color_dist_sq([r, g, b], [gray_val, gray_val, gray_val]);

    if gray_err < cube_err {
        gray_idx
    } else {
        cube_idx
    }
}

/// Convert 24-bit RGB to the closest standard 16-color ANSI [`Color`].
fn rgb_to_ansi16(r: u8, g: u8, b: u8) -> Color {
    const PALETTE: [(Color, [u8; 3]); 16] = [
        (Color::Black, [0, 0, 0]),
        (Color::Red, [170, 0, 0]),
        (Color::Green, [0, 170, 0]),
        (Color::Yellow, [170, 85, 0]),
        (Color::Blue, [0, 0, 170]),
        (Color::Magenta, [170, 0, 170]),
        (Color::Cyan, [0, 170, 170]),
        (Color::Gray, [170, 170, 170]),
        (Color::DarkGray, [85, 85, 85]),
        (Color::LightRed, [255, 85, 85]),
        (Color::LightGreen, [85, 255, 85]),
        (Color::LightYellow, [255, 255, 85]),
        (Color::LightBlue, [85, 85, 255]),
        (Color::LightMagenta, [255, 85, 255]),
        (Color::LightCyan, [85, 255, 255]),
        (Color::White, [255, 255, 255]),
    ];

    let mut best_color = Color::White;
    let mut best_dist = i32::MAX;
    for (color, sample) in PALETTE {
        let d = color_dist_sq([r, g, b], sample);
        if d < best_dist {
            best_dist = d;
            best_color = color;
        }
    }
    best_color
}

#[inline]
fn color_dist_sq(a: [u8; 3], b: [u8; 3]) -> i32 {
    let dr = i32::from(a[0]) - i32::from(b[0]);
    let dg = i32::from(a[1]) - i32::from(b[1]);
    let db = i32::from(a[2]) - i32::from(b[2]);
    dr * dr + dg * dg + db * db
}

type CleanedCurveSeries = (String, Vec<(f64, f64)>, bool);

/// Compute clean automatic `[min, max]` X and Y bounds for a set of curve series.
fn compute_curve_bounds(series: &[CleanedCurveSeries]) -> ([f64; 2], [f64; 2]) {
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;

    for (_, pts, _) in series {
        for &(x, y) in pts {
            if x < min_x {
                min_x = x;
            }
            if x > max_x {
                max_x = x;
            }
            if y < min_y {
                min_y = y;
            }
            if y > max_y {
                max_y = y;
            }
        }
    }

    let x_bounds = if !min_x.is_finite() || !max_x.is_finite() {
        [0.0, 1.0]
    } else if (max_x - min_x).abs() < 1e-12 {
        let pad = (min_x.abs() * 0.1).max(1.0);
        [min_x - pad, max_x + pad]
    } else {
        [min_x, max_x]
    };

    let y_bounds = if !min_y.is_finite() || !max_y.is_finite() {
        [0.0, 1.0]
    } else if (max_y - min_y).abs() < 1e-12 {
        let pad = (min_y.abs() * 0.1).max(0.5);
        let lo = if min_y >= 0.0 {
            (min_y - pad).max(0.0)
        } else {
            min_y - pad
        };
        [lo, max_y + pad]
    } else {
        let span = max_y - min_y;
        let lo = if min_y >= 0.0 && min_y <= max_y * 0.15 {
            0.0
        } else {
            min_y - span * 0.05
        };
        let mut hi = max_y + span * 0.05;
        // Snap miss-ratio style [0, 1] curves neatly when max_y <= 1.0.
        if min_y >= 0.0 && max_y <= 1.0 && hi > 1.0 {
            hi = 1.0;
        }
        [lo, hi]
    };

    (x_bounds, y_bounds)
}

/// Format numeric axis tick values concisely and cleanly.
fn format_axis_value(v: f64) -> String {
    if !v.is_finite() || v.abs() < 1e-12 {
        return "0".to_string();
    }
    let abs = v.abs();
    if abs >= 1_000_000.0 {
        format!("{:.1}M", v / 1_000_000.0)
    } else if abs >= 10_000.0 {
        format!("{:.1}k", v / 1_000.0)
    } else if abs >= 100.0 {
        format!("{v:.0}")
    } else if abs >= 10.0 {
        trim_trailing_zeros(&format!("{v:.1}"))
    } else if abs >= 0.01 {
        trim_trailing_zeros(&format!("{v:.2}"))
    } else {
        format!("{v:.1e}")
    }
}

fn trim_trailing_zeros(s: &str) -> String {
    if !s.contains('.') {
        return s.to_string();
    }
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    if trimmed.is_empty() || trimmed == "-0" {
        "0".to_string()
    } else {
        trimmed.to_string()
    }
}

#[cfg(test)]
mod tests {
    use image::{ImageBuffer, Rgb};
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;

    use super::*;
    use crate::types::CurvePoint;

    fn make_engine_with_caps(caps: TerminalCapabilities) -> GraphicsEngine {
        let mut picker = Picker::halfblocks();
        if let Some(proto) = graphics_mode_to_protocol_type(caps.active_mode) {
            picker.set_protocol_type(proto);
        }
        GraphicsEngine { caps, picker }
    }

    #[test]
    fn classify_dumb_terminal_forces_ascii() {
        let env = TerminalEnvSnapshot {
            term: "dumb".to_string(),
            colorterm: Some("truecolor".to_string()),
            kitty_window_id: Some("1".to_string()),
            lang: Some("en_US.UTF-8".to_string()),
            ..Default::default()
        };
        let ti = TerminfoSnapshot {
            name: Some("dumb".to_string()),
            max_colors: None,
            has_set_a_foreground: false,
            has_set_a_background: false,
            has_truecolor_cap: false,
        };

        let caps = classify_capabilities(&env, &ti, None, false, (10, 20), GraphicsMode::Auto);
        assert_eq!(caps.term, "dumb");
        assert_eq!(caps.terminfo_name.as_deref(), Some("dumb"));
        assert_eq!(caps.max_colors, 0);
        assert!(!caps.truecolor);
        assert!(!caps.supports_unicode);
        assert_eq!(caps.detected_mode, GraphicsMode::Ascii);
        assert_eq!(caps.active_mode, GraphicsMode::Ascii);
    }

    #[test]
    fn classify_xterm_256color_truecolor_selects_halfblocks() {
        let env = TerminalEnvSnapshot {
            term: "xterm-256color".to_string(),
            colorterm: Some("truecolor".to_string()),
            lang: Some("en_US.UTF-8".to_string()),
            ..Default::default()
        };
        let ti = TerminfoSnapshot {
            name: Some("xterm-256color".to_string()),
            max_colors: Some(256),
            has_set_a_foreground: true,
            has_set_a_background: true,
            has_truecolor_cap: false,
        };

        let caps = classify_capabilities(&env, &ti, None, false, (10, 20), GraphicsMode::Auto);
        assert_eq!(caps.max_colors, 256);
        assert!(caps.truecolor);
        assert!(caps.supports_unicode);
        assert_eq!(caps.detected_mode, GraphicsMode::Halfblocks);
        assert_eq!(caps.active_mode, GraphicsMode::Halfblocks);
    }

    #[test]
    fn classify_kitty_env_hint_selects_kitty() {
        let env = TerminalEnvSnapshot {
            term: "xterm-kitty".to_string(),
            kitty_window_id: Some("42".to_string()),
            lang: Some("en_US.UTF-8".to_string()),
            ..Default::default()
        };
        let ti = TerminfoSnapshot {
            name: Some("xterm-kitty".to_string()),
            max_colors: Some(256),
            has_set_a_foreground: true,
            has_set_a_background: true,
            has_truecolor_cap: true,
        };

        let caps = classify_capabilities(&env, &ti, None, false, (9, 18), GraphicsMode::Auto);
        assert_eq!(caps.detected_mode, GraphicsMode::Kitty);
        assert_eq!(caps.active_mode, GraphicsMode::Kitty);
        assert_eq!(caps.font_size, (9, 18));
    }

    #[test]
    fn classify_sixel_iterm2_braille_and_non_utf8_hierarchy() {
        // Sixel via foot
        let foot_env = TerminalEnvSnapshot {
            term: "foot".to_string(),
            lang: Some("C.UTF-8".to_string()),
            ..Default::default()
        };
        let foot_caps = classify_capabilities(
            &foot_env,
            &TerminfoSnapshot::default(),
            None,
            false,
            (10, 20),
            GraphicsMode::Auto,
        );
        assert_eq!(foot_caps.detected_mode, GraphicsMode::Sixel);

        // iTerm2 via WezTerm
        let wez_env = TerminalEnvSnapshot {
            term: "xterm-256color".to_string(),
            term_program: Some("WezTerm".to_string()),
            lang: Some("en_US.UTF-8".to_string()),
            ..Default::default()
        };
        let wez_caps = classify_capabilities(
            &wez_env,
            &TerminfoSnapshot::default(),
            None,
            false,
            (10, 20),
            GraphicsMode::Auto,
        );
        assert_eq!(wez_caps.detected_mode, GraphicsMode::Iterm2);

        // 16-color UTF-8 -> Braille
        let braille_env = TerminalEnvSnapshot {
            term: "xterm-16color".to_string(),
            lang: Some("en_US.UTF-8".to_string()),
            ..Default::default()
        };
        let braille_ti = TerminfoSnapshot {
            name: Some("xterm-16color".to_string()),
            max_colors: Some(16),
            has_set_a_foreground: true,
            has_set_a_background: true,
            has_truecolor_cap: false,
        };
        let braille_caps = classify_capabilities(
            &braille_env,
            &braille_ti,
            None,
            false,
            (10, 20),
            GraphicsMode::Auto,
        );
        assert_eq!(braille_caps.detected_mode, GraphicsMode::Braille);

        // Non-UTF-8 C locale -> Ascii
        let c_locale_env = TerminalEnvSnapshot {
            term: "xterm-256color".to_string(),
            lc_all: Some("C".to_string()),
            ..Default::default()
        };
        let c_caps = classify_capabilities(
            &c_locale_env,
            &TerminfoSnapshot {
                name: Some("xterm-256color".to_string()),
                max_colors: Some(256),
                has_set_a_foreground: true,
                has_set_a_background: true,
                has_truecolor_cap: false,
            },
            None,
            false,
            (10, 20),
            GraphicsMode::Auto,
        );
        assert!(!c_caps.supports_unicode);
        assert_eq!(c_caps.detected_mode, GraphicsMode::Ascii);
    }

    #[test]
    fn mode_cycling_visits_all_backends_and_syncs_picker() {
        let env = TerminalEnvSnapshot {
            term: "xterm-256color".to_string(),
            colorterm: Some("truecolor".to_string()),
            lang: Some("en_US.UTF-8".to_string()),
            ..Default::default()
        };
        let caps = classify_capabilities(
            &env,
            &TerminfoSnapshot::default(),
            None,
            false,
            (10, 20),
            GraphicsMode::Kitty,
        );
        let mut engine = make_engine_with_caps(caps);
        assert_eq!(engine.capabilities().active_mode, GraphicsMode::Kitty);
        assert_eq!(engine.picker.protocol_type(), ProtocolType::Kitty);

        let expected = [
            GraphicsMode::Sixel,
            GraphicsMode::Iterm2,
            GraphicsMode::Halfblocks,
            GraphicsMode::Braille,
            GraphicsMode::Ascii,
            GraphicsMode::Kitty,
        ];
        for want in expected {
            let got = engine.cycle_mode();
            assert_eq!(got, want);
            assert_eq!(engine.capabilities().active_mode, want);
            if let Some(proto) = graphics_mode_to_protocol_type(want) {
                assert_eq!(engine.picker.protocol_type(), proto);
            }
        }

        // Setting Auto restores detected_mode (Halfblocks).
        engine.set_mode(GraphicsMode::Auto);
        assert_eq!(engine.capabilities().active_mode, GraphicsMode::Halfblocks);
        assert_eq!(engine.picker.protocol_type(), ProtocolType::Halfblocks);
    }

    #[test]
    fn braille_2x4_bitmap_encoding_matches_unicode_spec() {
        // Empty cell -> U+2800 (⠀)
        assert_eq!(encode_braille_cell([[false; 2]; 4]), '\u{2800}');

        // Full cell -> U+28FF (⣿)
        assert_eq!(encode_braille_cell([[true; 2]; 4]), '\u{28FF}');

        // Individual dots:
        // (row 0, col 0) = dot 1 = 0x01
        let mut d = [[false; 2]; 4];
        d[0][0] = true;
        assert_eq!(encode_braille_cell(d), '\u{2801}');

        // (row 3, col 0) = dot 7 = 0x40; (row 3, col 1) = dot 8 = 0x80
        let bottom_row = [[false, false], [false, false], [false, false], [true, true]];
        assert_eq!(encode_braille_cell(bottom_row), '\u{28C0}');

        // Left column only: 0x01 | 0x02 | 0x04 | 0x40 = 0x47
        let left_col = [[true, false], [true, false], [true, false], [true, false]];
        assert_eq!(encode_braille_cell(left_col), '\u{2847}');

        // Right column only: 0x08 | 0x10 | 0x20 | 0x80 = 0xB8
        let right_col = [[false, true], [false, true], [false, true], [false, true]];
        assert_eq!(encode_braille_cell(right_col), '\u{28B8}');
    }

    #[test]
    fn ascii_art_dimensions_and_7bit_charset() {
        // 80x40 horizontal gradient image (2:1 aspect ratio).
        let img_buf: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::from_fn(80, 40, |x, _y| {
            let v = ((x * 255) / 79) as u8;
            Rgb([v, v, v])
        });
        let dyn_img = DynamicImage::ImageRgb8(img_buf);

        let ascii_lines = GraphicsEngine::render_image_to_ascii(&dyn_img, 40, 20, false);
        assert!(!ascii_lines.is_empty());
        assert!(ascii_lines.len() <= 20);
        // 2:1 image in 40x20 (with 2:1 terminal cell aspect) fits cleanly into 40 cols x 10 rows.
        assert_eq!(ascii_lines.len(), 10);
        for line in &ascii_lines {
            assert_eq!(line.len(), 40);
            assert!(line.is_ascii(), "ASCII preview must be strictly 7-bit ASCII");
            // Leftmost pixel is darkest (' '), rightmost pixel is brightest ('@').
            assert_eq!(line.chars().next(), Some(' '));
            assert_eq!(line.chars().last(), Some('@'));
        }

        let block_lines = GraphicsEngine::render_image_to_ascii(&dyn_img, 40, 20, true);
        assert_eq!(block_lines.len(), 10);
        for line in &block_lines {
            assert_eq!(line.chars().count(), 40);
        }

        // Zero dimensions return empty cleanly.
        assert!(GraphicsEngine::render_image_to_ascii(&dyn_img, 0, 10, false).is_empty());
        assert!(GraphicsEngine::render_image_to_ascii(&dyn_img, 10, 0, true).is_empty());
    }

    #[test]
    fn render_plot_across_halfblocks_braille_and_ascii_on_test_backend() {
        let img_buf: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::from_fn(64, 64, |x, y| {
            let r = (x * 4).min(255) as u8;
            let g = (y * 4).min(255) as u8;
            let b = 128;
            Rgb([r, g, b])
        });
        let dyn_img = DynamicImage::ImageRgb8(img_buf);
        let mut plot = LoadedPlot::from_image(PathBuf::from("synthetic.png"), "Synthetic", dyn_img);

        let env = TerminalEnvSnapshot {
            term: "xterm-256color".to_string(),
            colorterm: Some("truecolor".to_string()),
            lang: Some("en_US.UTF-8".to_string()),
            ..Default::default()
        };
        let caps = classify_capabilities(
            &env,
            &TerminfoSnapshot::default(),
            None,
            false,
            (10, 20),
            GraphicsMode::Halfblocks,
        );
        let mut engine = make_engine_with_caps(caps);

        // 1. Halfblocks via ratatui-image
        let mut term = Terminal::new(TestBackend::new(40, 20)).unwrap();
        term.draw(|f| engine.render_plot(f, f.area(), &mut plot))
            .unwrap();
        assert_eq!(plot.protocol_mode, Some(GraphicsMode::Halfblocks));

        // 2. Braille 2x4 rendering
        engine.set_mode(GraphicsMode::Braille);
        term.draw(|f| engine.render_plot(f, f.area(), &mut plot))
            .unwrap();
        let has_braille = term
            .backend()
            .buffer()
            .content()
            .iter()
            .any(|c| c.symbol().chars().any(|ch| ('\u{2800}'..='\u{28FF}').contains(&ch)));
        assert!(has_braille, "Braille mode should render Unicode Braille cells");

        // 3. Strictly 7-bit ASCII rendering
        engine.set_mode(GraphicsMode::Ascii);
        term.draw(|f| engine.render_plot(f, f.area(), &mut plot))
            .unwrap();
        for cell in term.backend().buffer().content() {
            assert!(
                cell.symbol().is_ascii(),
                "Ascii mode emitted non-ASCII symbol: {:?}",
                cell.symbol()
            );
        }
    }

    #[test]
    fn render_curves_draws_chart_in_unicode_and_ascii_modes() {
        let series = vec![
            CurveSeries {
                name: "AutoLALA".to_string(),
                points: vec![
                    CurvePoint { x: 1.0, y: 0.95 },
                    CurvePoint { x: 4.0, y: 0.62 },
                    CurvePoint { x: 16.0, y: 0.24 },
                    CurvePoint { x: 64.0, y: 0.08 },
                ],
                dashed: false,
            },
            CurveSeries {
                name: "Cachegrind".to_string(),
                points: vec![
                    CurvePoint { x: 1.0, y: 0.94 },
                    CurvePoint { x: 4.0, y: 0.60 },
                    CurvePoint { x: 16.0, y: 0.25 },
                    CurvePoint { x: 64.0, y: 0.09 },
                ],
                dashed: true,
            },
        ];

        // Unicode / Halfblocks mode -> Braille markers + rounded border
        let unicode_caps = TerminalCapabilities {
            term: "xterm-256color".to_string(),
            terminfo_name: Some("xterm-256color".to_string()),
            max_colors: 256,
            truecolor: true,
            supports_unicode: true,
            detected_mode: GraphicsMode::Halfblocks,
            active_mode: GraphicsMode::Halfblocks,
            font_size: (10, 20),
            notes: String::new(),
        };
        let unicode_engine = make_engine_with_caps(unicode_caps);

        let mut terminal = Terminal::new(TestBackend::new(80, 24)).unwrap();
        terminal
            .draw(|f| {
                unicode_engine.render_curves(
                    f,
                    f.area(),
                    "GEMM Miss-Ratio Curve",
                    "Cache (KiB)",
                    "Miss Ratio",
                    &series,
                );
            })
            .unwrap();

        let rendered: String = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|c| c.symbol())
            .collect();
        assert!(rendered.contains("GEMM Miss-Ratio Curve"));
        assert!(rendered.contains("AutoLALA"));
        assert!(rendered.contains("Cachegrind"));
        assert!(
            rendered
                .chars()
                .any(|ch| ('\u{2801}'..='\u{28FF}').contains(&ch)),
            "Unicode chart should render Braille curve points"
        );

        // Ascii mode -> ASCII border + Dot markers + no panic on empty data
        let ascii_caps = TerminalCapabilities {
            term: "dumb".to_string(),
            terminfo_name: Some("dumb".to_string()),
            max_colors: 0,
            truecolor: false,
            supports_unicode: false,
            detected_mode: GraphicsMode::Ascii,
            active_mode: GraphicsMode::Ascii,
            font_size: (10, 20),
            notes: String::new(),
        };
        let ascii_engine = make_engine_with_caps(ascii_caps);

        let mut ascii_term = Terminal::new(TestBackend::new(70, 20)).unwrap();
        ascii_term
            .draw(|f| {
                ascii_engine.render_curves(f, f.area(), "MRC ASCII", "Cache", "MR", &series);
            })
            .unwrap();
        let ascii_text: String = ascii_term
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|c| c.symbol())
            .collect();
        assert!(ascii_text.contains("MRC ASCII"));
        assert!(ascii_text.contains('+'));

        // Empty series renders placeholder cleanly without panicking.
        ascii_term
            .draw(|f| {
                ascii_engine.render_curves(f, f.area(), "Empty", "X", "Y", &[]);
            })
            .unwrap();
        let empty_text: String = ascii_term
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|c| c.symbol())
            .collect();
        assert!(empty_text.contains("Waiting for curve data"));
    }

    #[test]
    fn load_plot_from_png_and_light_bg_plot_rendering() {
        let dir = tempfile::tempdir().unwrap();
        let png_path = dir.path().join("mrc_plot.png");

        // Synthesize a white-background scientific plot with a black L-axis and a cyan/red curve.
        let img_buf: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::from_fn(120, 60, |x, y| {
            if x == 10 || y == 50 {
                Rgb([0, 0, 0]) // dark axes
            } else if x > 10 && x < 110 && (y as i32 - (10 + (x as i32 - 10) / 3)).abs() <= 1 {
                Rgb([31, 119, 180]) // matplotlib tab:blue curve
            } else {
                Rgb([255, 255, 255]) // white canvas
            }
        });
        img_buf.save(&png_path).unwrap();

        let mut engine = GraphicsEngine::detect(GraphicsMode::Braille, false);
        assert_eq!(engine.capabilities().active_mode, GraphicsMode::Braille);

        let mut plot = engine.load_plot(&png_path, "Synthetic MRC").unwrap();
        assert_eq!(plot.path, png_path);
        assert_eq!(plot.title, "Synthetic MRC");
        assert_eq!(plot.dimensions, (120, 60));

        // Verify light-background plot produces clean blank background and visible curve/axes.
        let ascii_lines = GraphicsEngine::render_image_to_ascii(plot.image(), 40, 20, false);
        assert!(!ascii_lines.is_empty());
        let has_blank = ascii_lines.iter().any(|l| l.contains(' '));
        let has_ink = ascii_lines
            .iter()
            .any(|l| l.chars().any(|ch| ch != ' '));
        assert!(has_blank && has_ink, "plot should separate white background from ink");

        // Render into a TestBackend in Braille mode.
        let mut term = Terminal::new(TestBackend::new(40, 15)).unwrap();
        term.draw(|f| engine.render_plot(f, f.area(), &mut plot))
            .unwrap();

        // Missing path returns a descriptive error.
        let err = engine.load_plot(&dir.path().join("missing.png"), "Missing");
        assert!(err.is_err());

        // Live capability detection without stdio query succeeds and produces non-empty metadata.
        let live_caps = detect_terminal_capabilities(GraphicsMode::Auto, false);
        assert!(!live_caps.term.is_empty());
        assert_ne!(live_caps.active_mode, GraphicsMode::Auto);
        assert_ne!(live_caps.detected_mode, GraphicsMode::Auto);
        assert!(live_caps.font_size.0 > 0 && live_caps.font_size.1 > 0);
        assert!(!live_caps.notes.is_empty());
    }
}
