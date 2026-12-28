//! Cooperative + POSIX process-group cancellation for subprocess pipelines.
//!
//! Spawns every child binary in its own Unix process group (`process_group(0)`),
//! tracks active PGIDs, drains stdout/stderr concurrently (preventing 64 KiB
//! pipe-buffer deadlocks), and terminates entire child process trees
//! (`SIGTERM` followed by rapid `SIGKILL` escalation) when canceled.

use std::collections::HashSet;
use std::ffi::{OsStr, OsString};
use std::io::Read;
use std::path::Path;
use std::process::{Child, Command, ExitStatus, Output, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};

#[cfg(unix)]
use std::os::unix::process::{CommandExt, ExitStatusExt};

const SIGTERM_GRACE: Duration = Duration::from_millis(150);

#[cfg(unix)]
const SIGTERM: i32 = 15;
#[cfg(unix)]
const SIGKILL: i32 = 9;

/// Variables of the caller that change results or stop the tools. Shell profiles, Conda, Jupyter
/// and module systems set them.
const HOST_VARIABLES: &[&str] = &[
    "ANALYZER_SERIAL_RELATION",
    "D4_NUMSETS",
    "LD_LIBRARY_PATH",
    "LD_PRELOAD",
    "MATPLOTLIBRC",
    "MPLBACKEND",
    "MRC_ISL_POINTS",
    "PYTHONHOME",
    "PYTHONPATH",
    "RAYON_NUM_THREADS",
    "RUST_BACKTRACE",
    "RUST_LOG",
    "VALGRIND_LIB",
    "VALGRIND_OPTS",
];

/// Structured marker error returned whenever a command is aborted due to user cancellation.
#[derive(Debug, Clone, thiserror::Error)]
#[error("canceled by user ({0})")]
pub struct CanceledError(pub String);

/// Check whether an `anyhow::Error` chain originated from user cancellation.
pub fn is_canceled_error(err: &anyhow::Error) -> bool {
    err.chain().any(|cause| cause.is::<CanceledError>())
}

/// Thread-safe cancellation token that also tracks live subprocess process-group IDs
/// so clicking Stop or Quitting terminates running `analyzer`/`valgrind`/`dineroIV`
/// trees immediately without hanging the TUI.
#[derive(Debug, Clone)]
pub struct CancelHandle {
    flag: Arc<AtomicBool>,
    pgids: Arc<Mutex<HashSet<u32>>>,
}

/// Cancel `handle` on SIGINT, SIGTERM or SIGHUP, so that no simulator outlives the wizard. A second
/// signal ends the process at once. Under `nohup`, SIGHUP stays ignored.
pub fn cancel_on_signals(handle: &CancelHandle) -> Result<()> {
    use signal_hook::consts::{SIGHUP, SIGINT, SIGTERM};
    use signal_hook::iterator::Signals;

    let mut watched = vec![SIGINT, SIGTERM];
    if !is_ignored(SIGHUP) {
        watched.push(SIGHUP);
    }
    let mut signals =
        Signals::new(watched).context("failed to install the signal handler")?;
    let handle = handle.clone();
    thread::spawn(move || {
        for signal in signals.forever() {
            if handle.is_canceled() {
                handle.force_kill_all();
                std::process::exit(128 + signal);
            }
            handle.cancel();
        }
    });
    Ok(())
}

fn is_ignored(signal: i32) -> bool {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|status| {
            let mask = status.lines().find_map(|line| line.strip_prefix("SigIgn:"))?;
            u64::from_str_radix(mask.trim(), 16).ok()
        })
        .is_some_and(|mask| mask & (1 << (signal - 1)) != 0)
}

impl Default for CancelHandle {
    fn default() -> Self {
        Self::new()
    }
}

impl CancelHandle {
    pub fn new() -> Self {
        Self {
            flag: Arc::new(AtomicBool::new(false)),
            pgids: Arc::new(Mutex::new(HashSet::new())),
        }
    }

    pub fn is_canceled(&self) -> bool {
        self.flag.load(Ordering::SeqCst)
    }

    /// Trigger cancellation immediately: sets the atomic flag, sends `SIGTERM` to all
    /// active child process groups, and schedules a non-blocking `SIGKILL` escalation
    /// after `SIGTERM_GRACE` for any process group still registered.
    pub fn cancel(&self) {
        self.flag.store(true, Ordering::SeqCst);
        let snapshot = self.snapshot_pgids();
        if snapshot.is_empty() {
            return;
        }
        for &pgid in &snapshot {
            signal_process_group(pgid, SIGTERM);
        }
        let pgids_ref = Arc::clone(&self.pgids);
        let _ = thread::Builder::new()
            .name("ae-cancel-escalator".to_string())
            .spawn(move || {
                thread::sleep(SIGTERM_GRACE);
                let still_alive: Vec<u32> = pgids_ref
                    .lock()
                    .map(|g| g.iter().copied().collect())
                    .unwrap_or_default();
                for pgid in still_alive {
                    signal_process_group(pgid, SIGKILL);
                }
            });
    }

    /// Force-kill every currently registered process group synchronously (`SIGKILL`).
    /// Used on final TUI shutdown so zero orphan processes survive exit.
    pub fn force_kill_all(&self) {
        self.flag.store(true, Ordering::SeqCst);
        for pgid in self.snapshot_pgids() {
            signal_process_group(pgid, SIGKILL);
        }
    }

    fn snapshot_pgids(&self) -> Vec<u32> {
        self.pgids
            .lock()
            .map(|g| g.iter().copied().collect())
            .unwrap_or_default()
    }

    fn register_pgid(&self, pgid: u32) -> PgidGuard {
        if pgid > 0
            && let Ok(mut g) = self.pgids.lock()
        {
            g.insert(pgid);
        }
        PgidGuard {
            pgid,
            pgids: Arc::clone(&self.pgids),
        }
    }

    /// Spawn `cmd` in its own process group, drain stdout/stderr concurrently, and wait
    /// for it to exit. The wait blocks, so callers can time the command accurately;
    /// [`CancelHandle::cancel`] ends it by terminating the process group.
    pub fn run_output(&self, cmd: &mut Command, label: &str) -> Result<Output> {
        self.run_with_stdout(cmd, Stdio::piped(), label)
    }

    /// Like [`CancelHandle::run_output`], but sends stdout to the null device. Use this
    /// for commands whose output is large and not needed, such as trace generators.
    pub fn run_discarding_stdout(&self, cmd: &mut Command, label: &str) -> Result<Output> {
        self.run_with_stdout(cmd, Stdio::null(), label)
    }

    fn run_with_stdout(&self, cmd: &mut Command, stdout: Stdio, label: &str) -> Result<Output> {
        self.check_canceled(label)?;

        cmd.stdin(Stdio::null()).stdout(stdout).stderr(Stdio::piped());
        clean_environment(cmd);
        configure_process_group(cmd);

        let mut child = cmd
            .spawn()
            .with_context(|| format!("failed to start `{}` for {label}", program_name(cmd)))?;
        let pid = child.id();
        // Registered until the pipes are drained, so that `cancel` also reaches any
        // grandchild that still holds them open.
        let _guard = self.register_pgid(pid);

        // `cancel` signals only registered groups: catch a request that came earlier.
        if self.is_canceled() {
            terminate_and_reap(&mut child, pid);
            return Err(CanceledError(label.to_string()).into());
        }

        let stdout_reader = spawn_pipe_reader(child.stdout.take());
        let stderr_reader = spawn_pipe_reader(child.stderr.take());
        let status = child
            .wait()
            .with_context(|| format!("failed waiting on {label}"))?;
        let stdout = join_reader(stdout_reader);
        let stderr = join_reader(stderr_reader);

        self.check_canceled(label)?;
        Ok(Output {
            status,
            stdout,
            stderr,
        })
    }

    fn check_canceled(&self, label: &str) -> Result<()> {
        if self.is_canceled() {
            return Err(CanceledError(label.to_string()).into());
        }
        Ok(())
    }

    /// Run `cmd` cancellably, checking for a zero exit status and returning UTF-8 stdout.
    pub fn run_checked(&self, cmd: &mut Command, label: &str) -> Result<String> {
        let out = self.run_output(cmd, label)?;
        check_success(&out, label)?;
        Ok(String::from_utf8_lossy(&out.stdout).into_owned())
    }

    /// Run two piped commands (`gen_cmd | sink_cmd`), isolating BOTH in dedicated process
    /// groups so cancellation cleanly terminates both sides without pipe hangs.
    pub fn run_piped(
        &self,
        gen_cmd: &mut Command,
        sink_cmd: &mut Command,
        label: &str,
    ) -> Result<(Output, Output)> {
        self.check_canceled(label)?;

        gen_cmd
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        clean_environment(gen_cmd);
        configure_process_group(gen_cmd);

        let mut gen_child = gen_cmd
            .spawn()
            .with_context(|| format!("failed to start `{}` for {label}", program_name(gen_cmd)))?;
        let gen_pid = gen_child.id();
        let _gen_guard = self.register_pgid(gen_pid);

        let gen_stdout = gen_child
            .stdout
            .take()
            .ok_or_else(|| anyhow!("failed to capture upstream stdout for {label}"))?;
        let gen_stderr_reader = spawn_pipe_reader(gen_child.stderr.take());

        sink_cmd
            .stdin(Stdio::from(gen_stdout))
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        clean_environment(sink_cmd);
        configure_process_group(sink_cmd);

        let spawned = sink_cmd.spawn();
        // `sink_cmd` keeps its copy of the pipe until its stdin is replaced. Close it, so
        // that the upstream process gets a broken pipe when the downstream one exits.
        sink_cmd.stdin(Stdio::null());
        let mut sink_child = match spawned {
            Ok(child) => child,
            Err(err) => {
                terminate_and_reap(&mut gen_child, gen_pid);
                let _ = join_reader(gen_stderr_reader);
                return Err(err).with_context(|| {
                    format!("failed to start `{}` for {label}", program_name(sink_cmd))
                });
            }
        };
        let sink_pid = sink_child.id();
        let _sink_guard = self.register_pgid(sink_pid);

        if self.is_canceled() {
            terminate_and_reap(&mut sink_child, sink_pid);
            terminate_and_reap(&mut gen_child, gen_pid);
            let _ = join_reader(gen_stderr_reader);
            return Err(CanceledError(label.to_string()).into());
        }

        let sink_stdout_reader = spawn_pipe_reader(sink_child.stdout.take());
        let sink_stderr_reader = spawn_pipe_reader(sink_child.stderr.take());

        let sink_status = sink_child
            .wait()
            .with_context(|| format!("failed waiting on downstream process for {label}"))?;
        if !sink_status.success() {
            signal_process_group(gen_pid, SIGTERM);
        }
        let gen_status = gen_child
            .wait()
            .with_context(|| format!("failed waiting on upstream process for {label}"))?;

        let gen_stderr = join_reader(gen_stderr_reader);
        let sink_stdout = join_reader(sink_stdout_reader);
        let sink_stderr = join_reader(sink_stderr_reader);

        self.check_canceled(label)?;
        Ok((
            Output {
                status: gen_status,
                stdout: Vec::new(),
                stderr: gen_stderr,
            },
            Output {
                status: sink_status,
                stdout: sink_stdout,
                stderr: sink_stderr,
            },
        ))
    }
}

struct PgidGuard {
    pgid: u32,
    pgids: Arc<Mutex<HashSet<u32>>>,
}

impl Drop for PgidGuard {
    fn drop(&mut self) {
        if self.pgid > 0
            && let Ok(mut g) = self.pgids.lock()
        {
            g.remove(&self.pgid);
        }
    }
}

/// Give `cmd` the same environment on every host. Variables that the caller set on `cmd` stay.
pub(crate) fn clean_environment(cmd: &mut Command) {
    let kept: HashSet<OsString> = cmd.get_envs().map(|(name, _)| name.to_owned()).collect();
    for name in HOST_VARIABLES {
        if !kept.contains(OsStr::new(name)) {
            cmd.env_remove(name);
        }
    }
    // A batch system can name a directory that does not exist on this node. The simulators also
    // change their working directory, so a relative path does not work.
    let temporary = std::env::temp_dir();
    if !(temporary.is_absolute() && temporary.is_dir()) {
        cmd.env_remove("TMPDIR");
    }
}

/// Return an error with the reason and the useful messages of a command that failed.
pub(crate) fn check_success(out: &Output, label: &str) -> Result<()> {
    if out.status.success() {
        return Ok(());
    }
    let streams = [&out.stderr, &out.stdout].map(|stream| String::from_utf8_lossy(stream));
    if streams.iter().any(|text| text.contains("Cannot start another restricted Symbolica thread")) {
        bail!(
            "{label}: another program that uses Symbolica is running on this machine. Without a \
             license, only one can run at a time. Close it and start the run again"
        );
    }
    let messages = streams
        .iter()
        .map(|text| useful_messages(text))
        .find(|text| !text.is_empty())
        .unwrap_or_else(|| "it printed no message".to_string());
    bail!("{label} failed ({}): {messages}", describe_status(out.status));
}

fn describe_status(status: ExitStatus) -> String {
    #[cfg(unix)]
    if status.signal() == Some(SIGKILL) {
        return format!("{status}, the machine was probably out of memory");
    }
    status.to_string()
}

#[cfg(unix)]
fn configure_process_group(cmd: &mut Command) {
    cmd.process_group(0);
}

#[cfg(not(unix))]
fn configure_process_group(_cmd: &mut Command) {}

#[cfg(unix)]
fn signal_process_group(pgid: u32, sig: i32) {
    unsafe extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
    }
    if let Ok(pid) = i32::try_from(pgid)
        && pid > 0
    {
        // SAFETY: POSIX `kill(-pgid, sig)` delivers `sig` to the dedicated process
        // group created with `CommandExt::process_group(0)`.
        unsafe {
            let _ = kill(-pid, sig);
        }
    }
}

#[cfg(not(unix))]
fn signal_process_group(_pgid: u32, _sig: i32) {}

fn terminate_and_reap(child: &mut Child, pid: u32) {
    signal_process_group(pid, SIGTERM);
    let deadline = Instant::now() + SIGTERM_GRACE;
    while Instant::now() < deadline {
        if let Ok(Some(_)) = child.try_wait() {
            return;
        }
        thread::sleep(Duration::from_millis(15));
    }
    signal_process_group(pid, SIGKILL);
    let _ = child.kill();
    let _ = child.wait();
}

fn spawn_pipe_reader<R: Read + Send + 'static>(pipe: Option<R>) -> Option<thread::JoinHandle<Vec<u8>>> {
    let mut reader = pipe?;
    Some(thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = reader.read_to_end(&mut buf);
        buf
    }))
}

fn join_reader(handle: Option<thread::JoinHandle<Vec<u8>>>) -> Vec<u8> {
    handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default()
}

fn program_name(cmd: &Command) -> std::path::Display<'_> {
    Path::new(cmd.get_program()).display()
}

/// The first line of `text` that reports an error, and the last two lines. Banners, source markers
/// and advice for developers are left out.
pub(crate) fn useful_messages(text: &str) -> String {
    const LAST_LINES: usize = 2;
    let is_decoration = |line: &str| {
        line.starts_with(|c: char| ('\u{2500}'..='\u{257f}').contains(&c))
            || line.chars().all(|c| matches!(c, '^' | '~' | '|' | ' '))
            || line.starts_with("note: run with `RUST_BACKTRACE")
            || (line.starts_with("thread '") && line.contains(" panicked at "))
    };
    let lines: Vec<&str> =
        text.lines().map(str::trim).filter(|line| !is_decoration(line)).collect();
    let (earlier, last) = lines.split_at(lines.len().saturating_sub(LAST_LINES));
    let first_error = earlier.iter().find(|line| {
        let line = line.to_ascii_lowercase();
        line.contains("error") || line.contains("cannot")
    });
    first_error.into_iter().chain(last).copied().collect::<Vec<_>>().join(" | ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn run_checked_handles_large_stdout_without_pipe_deadlock() {
        let cancel = CancelHandle::new();
        let mut cmd = Command::new("sh");
        // Emit ~160 KiB (> 64 KiB Linux pipe buffer) to confirm concurrent pipe draining.
        cmd.args(["-c", "head -c 163840 /dev/zero | tr '\\0' 'x'"]);
        let out = cancel.run_checked(&mut cmd, "large-stdout").expect("should succeed");
        assert_eq!(out.len(), 163_840);
    }

    #[test]
    fn cancel_kills_entire_process_group_promptly() {
        let cancel = CancelHandle::new();
        let cancel_trigger = cancel.clone();
        let t0 = Instant::now();

        let stopper = thread::spawn(move || {
            thread::sleep(Duration::from_millis(80));
            cancel_trigger.cancel();
        });

        // Parent shell spawns a background child sleep; both must die on cancel.
        let mut cmd = Command::new("sh");
        cmd.args(["-c", "sleep 30 & wait"]);
        let res = cancel.run_checked(&mut cmd, "sleep-tree");
        let _ = stopper.join();

        let elapsed = t0.elapsed();
        assert!(res.is_err(), "expected cancellation error");
        if let Err(err) = res {
            assert!(is_canceled_error(&err), "expected CanceledError, got {err:#}");
        }
        assert!(
            elapsed < Duration::from_secs(2),
            "cancel took too long: {elapsed:?}"
        );
        assert!(cancel.snapshot_pgids().is_empty(), "PGID must be unregistered");
    }

    #[test]
    fn cancel_kills_piped_processes_promptly() {
        let cancel = CancelHandle::new();
        let cancel_trigger = cancel.clone();
        let t0 = Instant::now();

        let stopper = thread::spawn(move || {
            thread::sleep(Duration::from_millis(80));
            cancel_trigger.cancel();
        });

        let mut upstream = Command::new("sh");
        upstream.args(["-c", "while true; do echo tick; sleep 1; done"]);
        let mut sink = Command::new("sh");
        sink.args(["-c", "sleep 30"]);

        let res = cancel.run_piped(&mut upstream, &mut sink, "piped-cancel");
        let _ = stopper.join();

        let elapsed = t0.elapsed();
        assert!(res.is_err(), "expected cancellation error");
        if let Err(err) = res {
            assert!(is_canceled_error(&err), "expected CanceledError, got {err:#}");
        }
        assert!(
            elapsed < Duration::from_secs(2),
            "piped cancel took too long: {elapsed:?}"
        );
        assert!(cancel.snapshot_pgids().is_empty());
    }

    #[test]
    fn waiting_does_not_round_up_short_commands() {
        let cancel = CancelHandle::new();
        let fastest = (0..10)
            .map(|_| {
                let t0 = Instant::now();
                cancel.run_output(&mut Command::new("true"), "true").expect("runs");
                t0.elapsed()
            })
            .min()
            .expect("ten runs");
        assert!(fastest < Duration::from_millis(15), "fastest run took {fastest:?}");
    }

    #[test]
    fn upstream_stops_when_downstream_exits_early() {
        let cancel = CancelHandle::new();
        let mut upstream = Command::new("sh");
        upstream.args(["-c", "while echo tick; do :; done 2>/dev/null"]);
        let (_, sink) = cancel
            .run_piped(&mut upstream, &mut Command::new("true"), "early-exit")
            .expect("both processes end");
        assert!(sink.status.success());
    }

    #[test]
    fn a_failure_gives_the_signal_and_the_useful_messages() {
        let failure = |script: &str| {
            let mut cmd = Command::new("sh");
            cmd.args(["-c", script]);
            let err = CancelHandle::new().run_checked(&mut cmd, "step").expect_err("fails");
            err.to_string()
        };
        assert_eq!(
            failure("kill -TERM $$"),
            "step failed (signal: 15 (SIGTERM)): it printed no message"
        );
        assert_eq!(
            failure("printf 'start\na.c:1: error: bad\n  ^~~\nnote: see a.c\nstop\n' >&2; exit 3"),
            "step failed (exit status: 3): a.c:1: error: bad | note: see a.c | stop"
        );
        assert!(
            failure("echo '│ Cannot start another restricted Symbolica thread │'; exit 1")
                .contains("only one can run at a time")
        );
    }
}
