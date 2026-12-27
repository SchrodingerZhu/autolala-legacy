//! Terminal capabilities, and drawing of figures and curves in the terminal.
//!
//! [`GraphicsMode::Auto`] selects the first of these that the terminal supports: Kitty, Sixel or
//! iTerm2 images, colored half blocks, Braille dots, 7-bit ASCII art.

use std::env;
use std::io::{self, IsTerminal};

use anyhow::{Context, Result};
use image::DynamicImage;
use image::imageops::FilterType;
use ratatui::Frame;
use ratatui::buffer::{Buffer, CellDiffOption};
use ratatui::layout::{Constraint, Rect};
use ratatui::style::{Color, Style};
use ratatui::symbols::Marker;
use ratatui::text::Span;
use ratatui::widgets::{Axis, Chart, Dataset, GraphType, LegendPosition, Widget};
use ratatui_image::picker::{Picker, ProtocolType};
use ratatui_image::protocol::StatefulProtocol;
use ratatui_image::{Resize, StatefulImage};
use terminfo::capability as ti_cap;

use crate::types::{CurveSeries, GraphicsMode, TerminalCapabilities};

/// 7-bit characters from no ink to full ink.
const ASCII_RAMP: &[u8] = b" .:-=+*#%@";

/// 4x4 Bayer ordered-dithering threshold matrix normalized to `[0.0, 1.0)`.
const BAYER_4X4: [[f32; 4]; 4] = [
    [0.5 / 16.0, 8.5 / 16.0, 2.5 / 16.0, 10.5 / 16.0],
    [12.5 / 16.0, 4.5 / 16.0, 14.5 / 16.0, 6.5 / 16.0],
    [3.5 / 16.0, 11.5 / 16.0, 1.5 / 16.0, 9.5 / 16.0],
    [15.5 / 16.0, 7.5 / 16.0, 13.5 / 16.0, 5.5 / 16.0],
];


/// Colors that are readable on dark and on light backgrounds, with the marker for each curve
/// when the terminal has no color.
const CURVE_STYLES: [(Color, char); 4] =
    [(Color::Cyan, '*'), (Color::Magenta, '+'), (Color::Green, 'o'), (Color::Red, 'x')];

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
    no_color: bool,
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
            no_color: non_empty("NO_COLOR").is_some(),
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

/// A decoded figure and its last conversion for the terminal.
pub struct Picture {
    image: DynamicImage,
    protocol: Option<(GraphicsMode, StatefulProtocol)>,
    ink: Option<InkGrid>,
}

impl Picture {
    pub fn decode(png: &[u8]) -> Result<Self> {
        let image = image::load_from_memory(png).context("failed to decode the figure")?;
        Ok(Self { image, protocol: None, ink: None })
    }
}

/// A figure as one character per cell. Gray ink has no color of its own, so that it uses the
/// text color of the terminal.
struct InkGrid {
    braille: bool,
    cols: u16,
    rows: u16,
    cells: Vec<(char, Option<[u8; 3]>)>,
}

impl InkGrid {
    fn new(image: &DynamicImage, cols: u16, rows: u16, braille: bool) -> Self {
        let (sub_x, sub_y) = if braille { (2, 4) } else { (1, 1) };
        let rgb = image
            .resize_exact(u32::from(cols) * sub_x, u32::from(rows) * sub_y, FilterType::Triangle)
            .to_rgb8();
        let mut cells = Vec::with_capacity(usize::from(cols) * usize::from(rows));
        for cy in 0..u32::from(rows) {
            for cx in 0..u32::from(cols) {
                if !braille {
                    let pixel = rgb.get_pixel(cx, cy).0;
                    cells.push((ascii_shade(ink(pixel)), ink_color(pixel)));
                    continue;
                }
                let mut dots = [[false; 2]; 4];
                let (mut sum, mut lit) = ([0u32; 3], 0);
                for dy in 0..sub_y {
                    for dx in 0..sub_x {
                        let (x, y) = (cx * sub_x + dx, cy * sub_y + dy);
                        let pixel = rgb.get_pixel(x, y).0;
                        if ink(pixel) > BAYER_4X4[(y & 3) as usize][(x & 3) as usize] {
                            dots[dy as usize][dx as usize] = true;
                            lit += 1;
                            for (total, channel) in sum.iter_mut().zip(pixel) {
                                *total += u32::from(channel);
                            }
                        }
                    }
                }
                let color = (lit > 0).then(|| ink_color(sum.map(|v| (v / lit) as u8))).flatten();
                cells.push((encode_braille_cell(dots), color));
            }
        }
        Self { braille, cols, rows, cells }
    }
}

/// Draws figures and curves with the method that the terminal supports.
#[derive(Debug)]
pub struct GraphicsEngine {
    caps: TerminalCapabilities,
    picker: Picker,
}

impl GraphicsEngine {
    /// `query_stdio` reads the size of a character cell from the terminal on stdout.
    pub fn detect(requested: GraphicsMode, query_stdio: bool) -> Self {
        let (caps, picker) = detect_with_picker(requested, query_stdio);
        Self { caps, picker }
    }

    pub fn capabilities(&self) -> &TerminalCapabilities {
        &self.caps
    }

    /// Select how figures are drawn. [`GraphicsMode::Auto`] restores the detected method.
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

    /// Only 7-bit characters may reach the terminal.
    pub fn is_ascii(&self) -> bool {
        self.caps.active_mode == GraphicsMode::Ascii || !self.caps.supports_unicode
    }

    /// The terminal receives images, and not characters.
    pub fn sends_images(&self) -> bool {
        matches!(
            self.caps.active_mode,
            GraphicsMode::Kitty | GraphicsMode::Sixel | GraphicsMode::Iterm2
        )
    }

    /// Columns that `picture` covers in an area of `width` x `height` cells.
    pub fn fitted_width(&self, picture: &Picture, width: u16, height: u16) -> u16 {
        let image = &picture.image;
        fit_cell_grid(image.width(), image.height(), width, height, self.caps.font_size).0
    }

    /// Fit `picture` into `area` and keep its proportions.
    pub fn render_picture(&self, frame: &mut Frame, area: Rect, picture: &mut Picture) {
        if area.is_empty() {
            return;
        }
        let mode = self.caps.active_mode;
        if graphics_mode_to_protocol_type(mode).is_some() {
            if picture.protocol.as_ref().is_none_or(|(used, _)| *used != mode) {
                let protocol = self.picker.new_resize_protocol(picture.image.clone());
                picture.protocol = Some((mode, protocol));
            }
            if let Some((_, protocol)) = &mut picture.protocol {
                let resize = Resize::Scale(Some(FilterType::Triangle));
                let size = protocol.size_for(resize.clone(), area.into());
                let target = top_center(area, size.width, size.height);
                frame.render_stateful_widget(
                    StatefulImage::default().resize(resize),
                    target,
                    protocol,
                );
            }
            return;
        }

        let braille = mode == GraphicsMode::Braille;
        let (cols, rows) = fit_cell_grid(
            picture.image.width(),
            picture.image.height(),
            area.width,
            area.height,
            self.caps.font_size,
        );
        let current = |g: &InkGrid| (g.braille, g.cols, g.rows) == (braille, cols, rows);
        if !picture.ink.as_ref().is_some_and(current) {
            picture.ink = Some(InkGrid::new(&picture.image, cols, rows, braille));
        }
        let target = top_center(area, cols, rows);
        let cells = picture.ink.iter().flat_map(|g| &g.cells);
        for (position, &(symbol, color)) in target.positions().zip(cells) {
            let color = color.map_or(Color::Reset, |[r, g, b]| Color::Rgb(r, g, b));
            frame.buffer_mut()[position].set_char(symbol).set_fg(color);
        }
    }

    /// Draw `series` in `axes`. Dashed series are drawn as points. `named` writes the names of the
    /// axes and the curves into the chart. A small chart has no space for them: use [`Self::legend`].
    pub fn render_curves(
        &self,
        buf: &mut Buffer,
        area: Rect,
        axes: &Axes,
        series: &[CurveSeries],
        named: bool,
    ) {
        let curves: Vec<CurvePoints> = series.iter().map(|s| axes.positions(s)).collect();
        let plain = self.is_plain();
        let datasets = series
            .iter()
            .zip(&curves)
            .zip(CURVE_STYLES.iter().cycle())
            .map(|((s, points), &(color, marker))| {
                let name = if plain { format!("{marker} {}", s.name) } else { s.name.clone() };
                let marker = match (plain, s.dashed) {
                    (true, _) => Marker::Custom(marker),
                    (false, true) => Marker::Dot,
                    (false, false) => Marker::Braille,
                };
                let graph = if s.dashed { GraphType::Scatter } else { GraphType::Line };
                let dataset = Dataset::default()
                    .marker(marker)
                    .graph_type(graph)
                    .style(Style::new().fg(color))
                    .data(points);
                if named { dataset.name(name) } else { dataset }
            })
            .collect();

        let axis = |label: &'static str, scale: &Scale| {
            let axis = Axis::default().bounds(scale.range).labels(scale.labels());
            if named { axis.title(label) } else { axis }
        };
        Chart::new(datasets)
            .x_axis(axis(axes.x_label, &axes.x))
            .y_axis(axis(axes.y_label, &axes.y))
            .legend_position(Some(LegendPosition::TopRight))
            .hidden_legend_constraints((Constraint::Ratio(3, 4), Constraint::Ratio(1, 2)))
            .render(area, buf);
    }

    /// The names of the curves and of the axes, for charts that do not contain them.
    pub fn legend(&self, axes: &Axes, series: &[CurveSeries]) -> Vec<Span<'static>> {
        let mut parts: Vec<Span> = series
            .iter()
            .zip(CURVE_STYLES.iter().cycle())
            .map(|(s, &(color, marker))| {
                let marker = match (self.is_plain(), s.dashed) {
                    (true, _) => marker,
                    (false, true) => '•',
                    (false, false) => '─',
                };
                Span::styled(format!("{marker} {}", s.name), Style::new().fg(color))
            })
            .collect();
        parts.push(format!("x: {}", axes.x_label).into());
        parts.push(format!("y: {}", axes.y_label).into());
        parts
    }

    /// Curves need different characters, because the terminal has no colors or no Braille dots.
    fn is_plain(&self) -> bool {
        self.is_ascii() || self.caps.max_colors < 8
    }

    /// Change a finished screen to what the terminal can show: 7-bit characters in ASCII mode, and
    /// only colors that it has.
    pub fn adapt(&self, buf: &mut Buffer) {
        let ascii = self.is_ascii();
        for cell in &mut buf.content {
            // The cells of a terminal image carry its data.
            if cell.diff_option != CellDiffOption::None {
                continue;
            }
            if ascii && !cell.symbol().is_ascii() {
                let symbol = cell.symbol().chars().next().map_or(' ', ascii_symbol);
                cell.set_char(symbol);
            }
            cell.fg = self.supported_color(cell.fg);
            cell.bg = self.supported_color(cell.bg);
        }
    }

    fn supported_color(&self, color: Color) -> Color {
        match color {
            _ if self.caps.max_colors < 8 => Color::Reset,
            Color::Rgb(..) if self.caps.truecolor => color,
            Color::Rgb(r, g, b) if self.caps.max_colors >= 256 => {
                Color::Indexed(rgb_to_ansi256(r, g, b))
            }
            Color::Rgb(r, g, b) => rgb_to_ansi16(r, g, b),
            other => other,
        }
    }
}

/// The 7-bit character that looks most like `symbol`.
fn ascii_symbol(symbol: char) -> char {
    match symbol {
        '─' | '━' | '–' | '—' | '−' | '░' => '-',
        '│' | '┃' => '|',
        '█' | '▓' | '▒' => '#',
        '•' | '·' | '×' => '*',
        '←' | '◀' => '<',
        '→' | '▶' => '>',
        '↑' | '▲' => '^',
        '↓' | '▼' => 'v',
        '“' | '”' => '"',
        '‘' | '’' => '\'',
        '\u{a0}' => ' ',
        '\u{2500}'..='\u{257f}' => '+',
        _ => '?',
    }
}

fn detect_with_picker(
    requested: GraphicsMode,
    query_stdio: bool,
) -> (TerminalCapabilities, Picker) {
    let env_snap = TerminalEnvSnapshot::from_env();
    let ti_snap = TerminfoSnapshot::from_env();

    // The size comes from an ioctl. An escape sequence would need a thread that reads the answer
    // from the keyboard input.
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

    let caps = classify_capabilities(&env_snap, &ti_snap, font_size, requested);
    let proto = graphics_mode_to_protocol_type(caps.active_mode).unwrap_or(ProtocolType::Halfblocks);
    picker.set_protocol_type(proto);

    (caps, picker)
}

/// Capabilities from `terminfo` and the environment.
fn classify_capabilities(
    env: &TerminalEnvSnapshot,
    ti: &TerminfoSnapshot,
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

    let truecolor = if is_dumb || is_linux_console || env.no_color {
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

    let max_colors = if is_dumb || env.no_color {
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
    } else if let Some(hint) = kitty_env_hint(env, &term_lower, &term_program_lower) {
        (GraphicsMode::Kitty, format!("Kitty protocol via {hint}"))
    } else if let Some(hint) = sixel_env_hint(&term_lower, &term_program_lower) {
        (GraphicsMode::Sixel, format!("Sixel protocol via {hint}"))
    } else if let Some(hint) =
        iterm2_env_hint(env, &term_program_lower, &lc_terminal_lower)
    {
        (GraphicsMode::Iterm2, format!("iTerm2 protocol via {hint}"))
    } else if supports_unicode && (truecolor || max_colors >= 256) {
        (
            GraphicsMode::Halfblocks,
            "Unicode + 256/truecolor halfblocks (24-bit RGB)".to_string(),
        )
    } else if supports_unicode && !is_linux_console {
        (
            GraphicsMode::Braille,
            format!("Unicode with {max_colors} colors -> Braille"),
        )
    } else if !supports_unicode {
        (
            GraphicsMode::Ascii,
            "non-UTF-8 locale -> 7-bit ASCII art fallback".to_string(),
        )
    } else {
        (
            GraphicsMode::Ascii,
            "Linux console without Braille characters -> 7-bit ASCII art fallback".to_string(),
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

/// Programs that a terminal starts inherit its variables, also when they are another terminal or
/// `tmux`. A variable names the terminal only when nothing else does.
fn is_own_variable(env: &TerminalEnvSnapshot, term_program_lower: &str, program: &str) -> bool {
    let multiplexer = env.tmux.is_some() || env.term.starts_with("tmux") || env.term.starts_with("screen");
    !multiplexer && (term_program_lower.is_empty() || term_program_lower.contains(program))
}

fn kitty_env_hint(
    env: &TerminalEnvSnapshot,
    term_lower: &str,
    term_program_lower: &str,
) -> Option<&'static str> {
    if term_lower.contains("kitty") {
        Some("TERM=xterm-kitty")
    } else if term_lower.contains("ghostty") || term_program_lower == "ghostty" {
        Some("Ghostty")
    } else if env.kitty_window_id.is_some() && is_own_variable(env, term_program_lower, "kitty") {
        Some("KITTY_WINDOW_ID")
    } else if env.ghostty_resources_dir.is_some()
        && is_own_variable(env, term_program_lower, "ghostty")
    {
        Some("GHOSTTY_RESOURCES_DIR")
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
    if term_program_lower.contains("iterm") {
        Some("TERM_PROGRAM=iTerm.app")
    } else if term_program_lower.contains("wezterm") {
        Some("WezTerm")
    } else if term_program_lower.contains("warpterminal") || term_program_lower == "warp" {
        Some("TERM_PROGRAM=WarpTerminal")
    } else if lc_terminal_lower.contains("iterm") && is_own_variable(env, term_program_lower, "iterm")
    {
        Some("LC_TERMINAL")
    } else if env.wezterm_executable.is_some() && is_own_variable(env, term_program_lower, "wezterm")
    {
        Some("WEZTERM_EXECUTABLE")
    } else if env.iterm_session_id.is_some() && is_own_variable(env, term_program_lower, "iterm") {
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
fn encode_braille_cell(dots: [[bool; 2]; 4]) -> char {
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

fn rgb_luminance(rgb: [u8; 3]) -> f32 {
    (0.2126 * f32::from(rgb[0]) + 0.7152 * f32::from(rgb[1]) + 0.0722 * f32::from(rgb[2])) / 255.0
}

fn chroma(rgb: [u8; 3]) -> u8 {
    rgb.iter().max().unwrap_or(&0) - rgb.iter().min().unwrap_or(&0)
}

/// Amount of ink in `[0, 1]` for a pixel of a figure on a white canvas. Bright colors count as
/// ink, so that light curves stay visible.
fn ink(rgb: [u8; 3]) -> f32 {
    let ink = (1.0 - rgb_luminance(rgb)).max(f32::from(chroma(rgb)) / 255.0 * 0.88);
    // Smoothed edges next to the canvas are not ink.
    if ink < 0.06 { 0.0 } else { ((ink - 0.06) / 0.94).powf(0.85).clamp(0.0, 1.0) }
}

/// Color for ink, readable on dark and light backgrounds. `None` for gray.
fn ink_color(rgb: [u8; 3]) -> Option<[u8; 3]> {
    const BRIGHTNESS: f32 = 175.0;
    let brightest = f32::from(*rgb.iter().max().unwrap_or(&0));
    match chroma(rgb) {
        0..28 => None,
        _ if brightest < 140.0 => {
            Some(rgb.map(|v| (f32::from(v) * BRIGHTNESS / brightest).min(255.0) as u8))
        }
        _ => Some(rgb),
    }
}

fn ascii_shade(ink: f32) -> char {
    let last = ASCII_RAMP.len() - 1;
    ASCII_RAMP[((ink.clamp(0.0, 1.0) * last as f32).round() as usize).min(last)] as char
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

fn top_center(area: Rect, width: u16, height: u16) -> Rect {
    let width = width.min(area.width);
    Rect::new(area.x + (area.width - width) / 2, area.y, width, height.min(area.height))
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

type CurvePoints = Vec<(f64, f64)>;

/// The values that one axis covers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Scale {
    log: bool,
    /// Positions of the first and the last value: logarithms on a logarithmic axis.
    range: [f64; 2],
}

impl Scale {
    pub const fn linear(first: f64, last: f64) -> Self {
        Self { log: false, range: [first, last] }
    }

    pub fn log(first: f64, last: f64) -> Self {
        Self { log: true, range: [first.log2(), last.log2()] }
    }

    fn position(&self, value: f64) -> f64 {
        if self.log { value.log2() } else { value }
    }

    fn labels(&self) -> [Span<'static>; 3] {
        let [first, last] = self.range;
        [first, 0.5 * (first + last), last]
            .map(|v| Span::raw(format_axis_value(if self.log { v.exp2() } else { v })))
    }
}

/// Names and scales of the two axes of a chart.
#[derive(Debug, Clone)]
pub struct Axes {
    pub x_label: &'static str,
    pub y_label: &'static str,
    pub x: Scale,
    pub y: Scale,
}

impl Axes {
    /// Axes that show all points of `series`. The horizontal axis is logarithmic when its values
    /// differ by a large factor.
    pub fn fit(x_label: &'static str, y_label: &'static str, series: &[CurveSeries]) -> Self {
        let values = || series.iter().flat_map(|s| &s.points).map(|p| p.x).filter(|x| *x > 0.0);
        let smallest = values().fold(f64::INFINITY, f64::min);
        let largest = values().fold(0.0, f64::max);
        let log = largest > 32.0 * smallest;
        let mut axes =
            Self { x_label, y_label, x: Scale { log, range: [0.0, 1.0] }, y: Scale::linear(0.0, 1.0) };
        let curves: Vec<CurvePoints> = series.iter().map(|s| axes.positions(s)).collect();
        (axes.x.range, axes.y.range) = compute_curve_bounds(&curves);
        axes
    }

    /// Positions of the points that the axes can show.
    fn positions(&self, series: &CurveSeries) -> CurvePoints {
        series
            .points
            .iter()
            .map(|p| (self.x.position(p.x), self.y.position(p.y)))
            .filter(|(x, y)| x.is_finite() && y.is_finite())
            .collect()
    }
}

/// Bounds of both axes for `curves`.
fn compute_curve_bounds(curves: &[CurvePoints]) -> ([f64; 2], [f64; 2]) {
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;

    for pts in curves {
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
    use image::{Rgb, RgbImage};
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;

    use super::*;
    use crate::types::CurvePoint;

    fn terminal(term: &str) -> TerminalEnvSnapshot {
        TerminalEnvSnapshot {
            term: term.to_string(),
            lang: Some("en_US.UTF-8".to_string()),
            ..Default::default()
        }
    }

    fn classify(env: &TerminalEnvSnapshot, max_colors: u32) -> TerminalCapabilities {
        let ti = TerminfoSnapshot { max_colors: Some(max_colors), ..Default::default() };
        classify_capabilities(env, &ti, (10, 20), GraphicsMode::Auto)
    }

    fn engine(env: &TerminalEnvSnapshot, max_colors: u32) -> GraphicsEngine {
        GraphicsEngine { caps: classify(env, max_colors), picker: Picker::halfblocks() }
    }

    #[test]
    fn each_terminal_gets_the_best_method_that_it_supports() {
        let some = |v: &str| Some(v.to_string());
        for (env, colors, expected) in [
            (TerminalEnvSnapshot { kitty_window_id: some("1"), ..terminal("dumb") }, 0, GraphicsMode::Ascii),
            (terminal("xterm-kitty"), 256, GraphicsMode::Kitty),
            (terminal("foot"), 256, GraphicsMode::Sixel),
            (TerminalEnvSnapshot { term_program: some("WezTerm"), ..terminal("xterm-256color") }, 256, GraphicsMode::Iterm2),
            (terminal("xterm-256color"), 256, GraphicsMode::Halfblocks),
            (terminal("xterm"), 8, GraphicsMode::Braille),
            (terminal("linux"), 8, GraphicsMode::Ascii),
            (TerminalEnvSnapshot { lc_all: some("C"), ..terminal("xterm-256color") }, 256, GraphicsMode::Ascii),
            (TerminalEnvSnapshot { no_color: true, ..terminal("xterm-256color") }, 256, GraphicsMode::Braille),
            // Variables that another terminal set.
            (TerminalEnvSnapshot { kitty_window_id: some("1"), term_program: some("vscode"), ..terminal("xterm-256color") }, 256, GraphicsMode::Halfblocks),
            (TerminalEnvSnapshot { ghostty_resources_dir: some("/g"), tmux: some("/t"), ..terminal("tmux-256color") }, 256, GraphicsMode::Halfblocks),
        ] {
            assert_eq!(classify(&env, colors).active_mode, expected, "{env:?}");
        }
    }

    #[test]
    fn a_figure_keeps_its_ink_in_braille_and_ascii() {
        let image = RgbImage::from_fn(120, 60, |x, y| match (x, y) {
            (10, _) | (_, 50) => Rgb([0, 0, 0]),
            (60..64, _) => Rgb([31, 119, 180]),
            _ => Rgb([255, 255, 255]),
        });
        let mut picture =
            Picture { image: DynamicImage::ImageRgb8(image), protocol: None, ink: None };
        let mut engine = engine(&terminal("xterm-256color"), 256);
        for mode in [GraphicsMode::Braille, GraphicsMode::Ascii] {
            engine.set_mode(mode);
            let mut terminal = Terminal::new(TestBackend::new(60, 15)).unwrap();
            terminal.draw(|f| engine.render_picture(f, f.area(), &mut picture)).unwrap();
            let cells = terminal.backend().buffer().content();
            let blank = |c: &ratatui::buffer::Cell| matches!(c.symbol(), " " | "\u{2800}");
            assert!(cells.iter().any(|c| !blank(c) && c.fg == Color::Reset), "{mode}: axes");
            assert!(cells.iter().any(|c| !blank(c) && c.fg != Color::Reset), "{mode}: curve");
            assert!(cells.iter().filter(|c| blank(c)).count() > cells.len() / 2, "{mode}: canvas");
        }
    }

    #[test]
    fn a_screen_uses_only_the_characters_and_colors_of_the_terminal() {
        let area = Rect::new(0, 0, 6, 1);
        let screen = || {
            let mut buf = Buffer::empty(area);
            buf.set_string(0, 0, "─█—é•a", Style::new().fg(Color::Rgb(200, 10, 10)));
            buf
        };
        let mut buf = screen();
        engine(&terminal("dumb"), 0).adapt(&mut buf);
        assert_eq!(buf, Buffer::with_lines(["-#-?*a"]));

        let mut buf = screen();
        engine(&terminal("xterm-256color"), 256).adapt(&mut buf);
        assert_eq!(buf[(0, 0)].symbol(), "─");
        assert_eq!(buf[(0, 0)].fg, Color::Indexed(160));
    }

    #[test]
    fn curves_are_different_without_color() {
        let curve = |name: &str, dashed, y: f64| CurveSeries {
            name: name.to_string(),
            points: [0.5, 8.0, 256.0].map(|x| CurvePoint { x, y: y / x.max(1.0) }).to_vec(),
            dashed,
        };
        let series = [curve("Prediction", false, 0.9), curve("Simulation", true, 0.5)];
        let area = Rect::new(0, 0, 60, 14);
        let mut buf = Buffer::empty(area);
        let engine = engine(&terminal("dumb"), 0);
        let axes = Axes::fit("Cache size (KiB)", "Miss ratio", &series);
        engine.render_curves(&mut buf, area, &axes, &series, true);
        engine.adapt(&mut buf);
        let text: String = buf.content().iter().map(|c| c.symbol()).collect();
        assert!(text.is_ascii());
        for part in ["* Prediction", "+ Simulation", "Cache size (KiB)", "0.5", "256"] {
            assert!(text.contains(part), "{part}");
        }
    }
}
