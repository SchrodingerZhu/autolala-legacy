pub mod app;
pub mod dashboard;
pub mod demo_view;
pub mod env_view;
pub mod menu;
pub mod metrics;
pub mod plots;

use std::io::{self, Stdout, Write};
use std::panic;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use crossterm::cursor::{Hide, MoveTo, Show};
use crossterm::event::{self, DisableMouseCapture, EnableMouseCapture, Event, KeyEventKind};
use crossterm::execute;
use crossterm::terminal::{
    Clear, ClearType, EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode,
    enable_raw_mode,
};
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;

use crate::db::StateDb;
use crate::graphics::GraphicsEngine;
use crate::types::{EnvInfo, GraphicsMode, ParallelConfig};
use crate::ui::app::App;

static TERMINAL_ACTIVE: AtomicBool = AtomicBool::new(false);

/// Restore raw mode, mouse capture, alternate screen, and cursor visibility unconditionally.
fn restore_terminal_raw() {
    if TERMINAL_ACTIVE.swap(false, Ordering::SeqCst) {
        let _ = disable_raw_mode();
        let mut stdout = io::stdout();
        let _ = execute!(stdout, DisableMouseCapture, LeaveAlternateScreen, Show);
        let _ = stdout.flush();
    }
}

/// RAII terminal guard that enters raw mode + alternate screen + mouse capture on construction
/// and guarantees terminal restoration on Drop and on panic.
pub struct TerminalGuard {
    terminal: Terminal<CrosstermBackend<Stdout>>,
}

impl TerminalGuard {
    pub fn enter() -> Result<Self> {
        install_panic_hook();

        enable_raw_mode().context("failed to enable terminal raw mode")?;
        TERMINAL_ACTIVE.store(true, Ordering::SeqCst);

        let mut stdout = io::stdout();
        if let Err(err) = execute!(
            stdout,
            EnterAlternateScreen,
            Clear(ClearType::All),
            MoveTo(0, 0),
            Hide
        ) {
            restore_terminal_raw();
            return Err(err).context("failed to enter alternate screen");
        }

        let backend = CrosstermBackend::new(stdout);
        let terminal = match Terminal::new(backend) {
            Ok(t) => t,
            Err(err) => {
                restore_terminal_raw();
                return Err(err).context("failed to initialize Ratatui terminal");
            }
        };

        Ok(Self { terminal })
    }

    pub fn terminal_mut(&mut self) -> &mut Terminal<CrosstermBackend<Stdout>> {
        &mut self.terminal
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let _ = self.terminal.show_cursor();
        restore_terminal_raw();
    }
}

fn install_panic_hook() {
    static HOOK_INSTALLED: AtomicBool = AtomicBool::new(false);
    if HOOK_INSTALLED
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_ok()
    {
        let prev = panic::take_hook();
        panic::set_hook(Box::new(move |info| {
            restore_terminal_raw();
            prev(info);
        }));
    }
}

/// Launch the interactive Ratatui artifact evaluation wizard.
pub fn run_tui(
    env_info: EnvInfo,
    parallel_cfg: ParallelConfig,
    db: StateDb,
    db_path: PathBuf,
    graphics_mode: GraphicsMode,
    startup_warnings: Vec<String>,
) -> Result<()> {
    let graphics = GraphicsEngine::detect(graphics_mode, true);
    let mut guard = TerminalGuard::enter()?;
    let _ = execute!(io::stdout(), EnableMouseCapture);

    let mut app = App::new(
        env_info,
        parallel_cfg,
        db,
        db_path,
        graphics,
        startup_warnings,
    );

    let tick_rate = Duration::from_millis(80);
    let mut last_tick = Instant::now();
    while !app.should_quit {
        app.poll_background_events();

        guard
            .terminal_mut()
            .draw(|frame| app.render(frame))
            .context("failed to draw TUI frame")?;

        let timeout = tick_rate.saturating_sub(last_tick.elapsed());
        if event::poll(timeout).context("failed to poll terminal events")? {
            // Drain all queued input events (e.g., mouse-move/scroll bursts) before redrawing
            // so rapid wheel scrolls or clicks never fall behind on heavy plot frames.
            let mut processed = 0usize;
            loop {
                match event::read().context("failed to read terminal event")? {
                    Event::Key(key)
                        if matches!(key.kind, KeyEventKind::Press | KeyEventKind::Repeat) =>
                    {
                        app.handle_key(key);
                    }
                    Event::Mouse(mouse) => {
                        app.handle_mouse(mouse);
                    }
                    Event::Resize(_, _) => {}
                    _ => {}
                }
                processed += 1;
                if app.should_quit
                    || processed >= 64
                    || !event::poll(Duration::ZERO).context("failed to drain terminal events")?
                {
                    break;
                }
            }
        }

        if last_tick.elapsed() >= tick_rate {
            app.on_tick();
            last_tick = Instant::now();
        }
    }

    // Restore raw mode, mouse capture, and alternate screen FIRST so the terminal never
    // appears frozen while child process groups finish terminating.
    drop(guard);
    app.shutdown();
    Ok(())
}
