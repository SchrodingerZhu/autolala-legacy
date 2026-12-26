//! Terminal screens.

mod app;
mod demo;
mod detail;
mod home;
mod license;
mod options;
#[cfg(test)]
mod tests;
mod widgets;

use std::fs::File;
use std::io::{self, IsTerminal, Stdout};
use std::mem;
use std::panic;
use std::path::PathBuf;
use std::process;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Once, PoisonError};
use std::thread;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use crossterm::cursor::{Hide, Show};
use crossterm::event::{self, DisableMouseCapture, EnableMouseCapture};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use ratatui::layout::Rect;
use signal_hook::consts::{SIGCONT, SIGHUP, SIGINT, SIGTERM};
use signal_hook::iterator::Signals;

use self::app::App;
use crate::cancel::CancelHandle;
use crate::db::StateDb;
use crate::session::Scope;
use crate::types::{EnvInfo, GraphicsMode, ParallelConfig};

/// Longest time between two frames. The clock and the progress bar move at this rate.
const TICK: Duration = Duration::from_millis(100);
/// Input events that are handled before the next frame.
const EVENTS_PER_FRAME: usize = 64;

fn enter_screen() -> io::Result<()> {
    enable_raw_mode()?;
    execute!(io::stdout(), EnterAlternateScreen, EnableMouseCapture, Hide)
}

fn leave_screen() {
    let _ = execute!(io::stdout(), DisableMouseCapture, LeaveAlternateScreen, Show);
    let _ = disable_raw_mode();
}

/// Restores the terminal when it goes out of scope.
struct TerminalGuard;

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        leave_screen();
    }
}

/// A panic of the calling thread restores the terminal first. A panic of another thread goes to
/// the log, because the screens continue.
fn install_panic_hook() {
    static INSTALLED: Once = Once::new();
    let screen_thread = thread::current().id();
    INSTALLED.call_once(|| {
        let previous = panic::take_hook();
        panic::set_hook(Box::new(move |info| {
            if thread::current().id() == screen_thread {
                leave_screen();
                previous(info);
            } else {
                tracing::error!("{info}");
            }
        }));
    });
}

/// Handles of everything that starts child processes.
#[derive(Clone, Default)]
struct Children(Arc<Mutex<Vec<CancelHandle>>>);

impl Children {
    fn new_handle(&self) -> CancelHandle {
        let handle = CancelHandle::new();
        self.0.lock().unwrap_or_else(PoisonError::into_inner).push(handle.clone());
        handle
    }

    fn for_each(&self, action: impl Fn(&CancelHandle)) {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).iter().for_each(action);
    }
}

/// Flags between the signal thread and the screens.
#[derive(Clone, Default)]
struct Shutdown {
    requested: Arc<AtomicBool>,
    screens_ended: Arc<AtomicBool>,
}

/// On the first signal, stop the children and ask the screens to end.
///
/// Reading or writing does not return when the terminal is closed or paused. Then this thread
/// ends the process.
fn handle_signals(shutdown: Shutdown, children: Children) -> Result<()> {
    let mut signals = Signals::new([SIGINT, SIGTERM, SIGHUP])
        .context("failed to install the signal handler")?;
    thread::spawn(move || {
        let Some(signal) = signals.forever().next() else { return };
        shutdown.requested.store(true, Ordering::Relaxed);
        children.for_each(CancelHandle::cancel);
        thread::sleep(10 * TICK);
        if shutdown.screens_ended.load(Ordering::Relaxed) {
            return;
        }
        children.for_each(CancelHandle::force_kill_all);
        thread::spawn(leave_screen);
        thread::sleep(TICK);
        process::exit(128 + signal);
    });
    Ok(())
}

fn check_terminal() -> Result<()> {
    let has_input = || io::stdin().is_terminal() || File::open("/dev/tty").is_ok();
    if io::stdout().is_terminal() && has_input() {
        return Ok(());
    }
    bail!(
        "the screens need a terminal. In a container, start it with `-it`. Without a terminal, use `autolala-ae run`"
    )
}

/// Show the screens until the user quits. `scope` is the choice of the command line. Without it,
/// the saved choice counts.
pub fn run_tui(
    env_info: EnvInfo,
    parallel_cfg: ParallelConfig,
    db: StateDb,
    db_path: PathBuf,
    graphics_mode: GraphicsMode,
    startup_warnings: Vec<String>,
    scope: Option<Scope>,
) -> Result<()> {
    check_terminal()?;
    let resumed = Arc::new(AtomicBool::new(false));
    signal_hook::flag::register(SIGCONT, Arc::clone(&resumed))
        .context("failed to install the signal handler")?;

    let mut app =
        App::new(env_info, parallel_cfg, db, db_path, scope, graphics_mode, startup_warnings);
    app.refresh_report(false);
    let shutdown = Shutdown::default();
    handle_signals(shutdown.clone(), app.children.clone())?;

    install_panic_hook();
    let guard = TerminalGuard;
    let result = enter_screen()
        .and_then(|()| Terminal::new(CrosstermBackend::new(io::stdout())))
        .context("failed to prepare the terminal")
        .and_then(|mut terminal| show(&mut terminal, &mut app, &shutdown.requested, &resumed));
    // The children can need some time to end. The user gets the terminal back before that.
    drop(guard);
    shutdown.screens_ended.store(true, Ordering::Relaxed);
    app.shutdown();
    result
}

fn show(
    terminal: &mut Terminal<CrosstermBackend<Stdout>>,
    app: &mut App,
    stop: &AtomicBool,
    resumed: &AtomicBool,
) -> Result<()> {
    while !app.quit && !stop.load(Ordering::Relaxed) {
        if resumed.swap(false, Ordering::Relaxed) {
            // The shell changed the terminal while the program was stopped.
            leave_screen();
            enter_screen().context("failed to prepare the terminal")?;
            app.clear = true;
        }
        app.update();
        if mem::take(&mut app.clear) {
            // `Terminal::clear` asks for the cursor position, and not all terminals answer.
            let size = terminal.size().context("failed to read the size of the terminal")?;
            terminal.resize(Rect::from(size)).context("failed to clear the terminal")?;
        }
        terminal.draw(|frame| app.draw(frame)).context("failed to draw the screen")?;

        let mut wait = TICK;
        for _ in 0..EVENTS_PER_FRAME {
            if app.quit || !event::poll(wait).context("failed to read the terminal")? {
                break;
            }
            app.on_event(event::read().context("failed to read the terminal")?);
            wait = Duration::ZERO;
        }
    }
    Ok(())
}
