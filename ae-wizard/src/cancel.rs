//! Cooperative + POSIX process-group cancellation for subprocess pipelines.
//!
//! Spawns every child binary in its own Unix process group (`process_group(0)`),
//! tracks active PGIDs, drains stdout/stderr concurrently (preventing 64 KiB
//! pipe-buffer deadlocks), and terminates entire child process trees
//! (`SIGTERM` followed by rapid `SIGKILL` escalation) when canceled.

use std::collections::HashSet;
use std::io::Read;
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};

#[cfg(unix)]
use std::os::unix::process::CommandExt;

const POLL_INTERVAL: Duration = Duration::from_millis(20);
const SIGTERM_GRACE: Duration = Duration::from_millis(150);

#[cfg(unix)]
const SIGTERM: i32 = 15;
#[cfg(unix)]
const SIGKILL: i32 = 9;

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

    /// Spawn `cmd` in its own process group, concurrently drain stdout/stderr, and wait
    /// cooperatively for exit or cancellation.
    pub fn run_output(&self, cmd: &mut Command, label: &str) -> Result<Output> {
        if self.is_canceled() {
            return Err(CanceledError(label.to_string()).into());
        }

        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        configure_process_group(cmd);

        let mut child = cmd
            .spawn()
            .with_context(|| format!("failed to spawn command for {label}"))?;
        let pid = child.id();
        let _guard = self.register_pgid(pid);

        // Close the spawn-vs-cancel race window immediately.
        if self.is_canceled() {
            terminate_and_reap(&mut child, pid);
            return Err(CanceledError(label.to_string()).into());
        }

        let stdout_reader = spawn_pipe_reader(child.stdout.take());
        let stderr_reader = spawn_pipe_reader(child.stderr.take());

        let status = loop {
            if self.is_canceled() {
                terminate_and_reap(&mut child, pid);
                // Entire process group is dead; pipes hit EOF immediately.
                let _ = join_reader(stdout_reader);
                let _ = join_reader(stderr_reader);
                return Err(CanceledError(label.to_string()).into());
            }
            match child
                .try_wait()
                .with_context(|| format!("failed waiting on {label}"))?
            {
                Some(status) => break status,
                None => thread::sleep(POLL_INTERVAL),
            }
        };

        let stdout = join_reader(stdout_reader);
        let stderr = join_reader(stderr_reader);

        if self.is_canceled() {
            return Err(CanceledError(label.to_string()).into());
        }

        Ok(Output {
            status,
            stdout,
            stderr,
        })
    }

    /// Run `cmd` cancellably, checking for a zero exit status and returning UTF-8 stdout.
    pub fn run_checked(&self, cmd: &mut Command, label: &str) -> Result<String> {
        let out = self.run_output(cmd, label)?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            let stdout = String::from_utf8_lossy(&out.stdout);
            let tail = if !stderr.trim().is_empty() {
                tail_lines(&stderr, 12)
            } else {
                tail_lines(&stdout, 12)
            };
            bail!(
                "{label} exited with {}: {}",
                out.status.code().unwrap_or(-1),
                tail
            );
        }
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
        if self.is_canceled() {
            return Err(CanceledError(label.to_string()).into());
        }

        gen_cmd
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        configure_process_group(gen_cmd);

        let mut gen_child = gen_cmd
            .spawn()
            .with_context(|| format!("failed to spawn upstream process for {label}"))?;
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
        configure_process_group(sink_cmd);

        let mut sink_child = match sink_cmd.spawn() {
            Ok(c) => c,
            Err(err) => {
                terminate_and_reap(&mut gen_child, gen_pid);
                let _ = join_reader(gen_stderr_reader);
                return Err(err).with_context(|| format!("failed to spawn downstream process for {label}"));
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

        let mut gen_status = None;
        let mut sink_status = None;

        while gen_status.is_none() || sink_status.is_none() {
            if self.is_canceled() {
                if sink_status.is_none() {
                    terminate_and_reap(&mut sink_child, sink_pid);
                }
                if gen_status.is_none() {
                    terminate_and_reap(&mut gen_child, gen_pid);
                }
                let _ = join_reader(sink_stdout_reader);
                let _ = join_reader(sink_stderr_reader);
                let _ = join_reader(gen_stderr_reader);
                return Err(CanceledError(label.to_string()).into());
            }

            if sink_status.is_none() {
                sink_status = sink_child
                    .try_wait()
                    .with_context(|| format!("failed waiting on downstream process for {label}"))?;
                // If downstream exited early (e.g. error), stop upstream if it's stuck on SIGPIPE
                if let Some(st) = sink_status
                    && !st.success()
                    && gen_status.is_none()
                {
                    terminate_and_reap(&mut gen_child, gen_pid);
                    gen_status = gen_child.try_wait().ok().flatten();
                }
            }
            if gen_status.is_none() {
                gen_status = gen_child
                    .try_wait()
                    .with_context(|| format!("failed waiting on upstream process for {label}"))?;
            }
            if gen_status.is_none() || sink_status.is_none() {
                thread::sleep(POLL_INTERVAL);
            }
        }

        let gen_stderr = join_reader(gen_stderr_reader);
        let sink_stdout = join_reader(sink_stdout_reader);
        let sink_stderr = join_reader(sink_stderr_reader);

        if self.is_canceled() {
            return Err(CanceledError(label.to_string()).into());
        }

        let gen_out = Output {
            status: gen_status.ok_or_else(|| anyhow!("missing upstream exit status for {label}"))?,
            stdout: Vec::new(),
            stderr: gen_stderr,
        };
        let sink_out = Output {
            status: sink_status
                .ok_or_else(|| anyhow!("missing downstream exit status for {label}"))?,
            stdout: sink_stdout,
            stderr: sink_stderr,
        };
        Ok((gen_out, sink_out))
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

fn tail_lines(text: &str, max_lines: usize) -> String {
    let lines: Vec<&str> = text.lines().collect();
    let start = lines.len().saturating_sub(max_lines);
    lines[start..].join(" | ")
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
}
