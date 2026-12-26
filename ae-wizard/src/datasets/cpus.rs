//! CPUs for pinned threads.

use std::collections::HashMap;
use std::fs;
use std::thread;
use std::time::Duration;

use anyhow::{Context, Result, ensure};

use crate::env::parse_cpu_list;

/// `/proc/stat` counts in steps of 10 ms. A much shorter sample does not show the load.
const LOAD_SAMPLE: Duration = Duration::from_millis(300);
/// Load from which a core counts as busy.
const BUSY_LOAD: f64 = 0.1;

/// The CPUs that this process may use. A container or `taskset` can restrict them.
pub fn allowed_cpus() -> Result<Vec<usize>> {
    let status = fs::read_to_string("/proc/self/status").context("cannot read /proc/self/status")?;
    let list = status
        .lines()
        .find_map(|line| line.strip_prefix("Cpus_allowed_list:"))
        .context("/proc/self/status has no list of allowed CPUs")?;
    Ok(parse_cpu_list(list))
}

/// Select a CPU for each of `threads` threads, in ascending order. Each thread gets its own
/// physical core when there are enough cores, and idle cores come before busy ones.
pub fn place_threads(threads: usize) -> Result<Vec<usize>> {
    let allowed = allowed_cpus()?;
    let before = cpu_times()?;
    thread::sleep(LOAD_SAMPLE);
    let after = cpu_times()?;
    let load = |cpu: usize| {
        let (Some(b), Some(a)) = (before.get(&cpu), after.get(&cpu)) else {
            return 0.0;
        };
        let total = a.total.saturating_sub(b.total);
        let idle = a.idle.saturating_sub(b.idle);
        if total == 0 { 0.0 } else { 1.0 - idle.min(total) as f64 / total as f64 }
    };
    let hardware_threads = |cpu: usize| {
        fs::read_to_string(format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"))
            .map_or_else(|_| vec![cpu], |list| parse_cpu_list(&list))
    };
    select_cpus(threads, &allowed, hardware_threads, load)
}

fn select_cpus(
    threads: usize,
    allowed: &[usize],
    hardware_threads: impl Fn(usize) -> Vec<usize>,
    load: impl Fn(usize) -> f64,
) -> Result<Vec<usize>> {
    ensure!(
        allowed.len() >= threads,
        "{threads} threads need {threads} CPUs, but this process may use only {}",
        allowed.len()
    );
    let mut candidates: Vec<(usize, f64, usize)> = allowed
        .iter()
        .map(|&cpu| {
            let core = hardware_threads(cpu);
            let position = core.iter().filter(|&&c| c < cpu && allowed.contains(&c)).count();
            let core_load = core.iter().map(|&c| load(c)).fold(0.0, f64::max);
            (position, core_load, cpu)
        })
        .collect();
    // Idle cores keep their order, so that the threads run on neighboring cores.
    let busy = |load: f64| if load > BUSY_LOAD { load } else { 0.0 };
    candidates.sort_by(|a, b| {
        a.0.cmp(&b.0).then(busy(a.1).total_cmp(&busy(b.1))).then(a.2.cmp(&b.2))
    });
    let mut cpus: Vec<usize> = candidates.iter().take(threads).map(|c| c.2).collect();
    cpus.sort_unstable();
    Ok(cpus)
}

struct CpuTimes {
    total: u64,
    idle: u64,
}

fn cpu_times() -> Result<HashMap<usize, CpuTimes>> {
    let stat = fs::read_to_string("/proc/stat").context("cannot read /proc/stat")?;
    Ok(stat
        .lines()
        .filter_map(|line| {
            // The first line, `cpu` without a number, is the sum of all CPUs.
            let (name, ticks) = line.split_once(' ')?;
            let cpu = name.strip_prefix("cpu")?.parse().ok()?;
            // user nice system idle iowait irq softirq steal
            let ticks: Vec<u64> = ticks.split_whitespace().take(8).filter_map(|f| f.parse().ok()).collect();
            let idle = ticks.get(3)? + ticks.get(4)?;
            Some((cpu, CpuTimes { total: ticks.iter().sum(), idle }))
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Four cores with two hardware threads each: 0 and 4, 1 and 5, 2 and 6, 3 and 7.
    fn core(cpu: usize) -> Vec<usize> {
        vec![cpu % 4, cpu % 4 + 4]
    }

    #[test]
    fn threads_get_idle_cores_of_their_own() {
        let load = |cpu| if cpu == 4 { 1.0 } else { 0.02 };
        let all: Vec<usize> = (0..8).collect();
        assert_eq!(select_cpus(2, &all, core, load).unwrap(), [1, 2]);
        // The fourth thread must use the core with the busy hardware thread.
        assert_eq!(select_cpus(4, &all, core, load).unwrap(), [0, 1, 2, 3]);
    }

    #[test]
    fn a_restricted_process_uses_only_its_own_cpus() {
        let restricted = [1, 5, 6];
        let quiet = |_| 0.0;
        assert_eq!(select_cpus(2, &restricted, core, quiet).unwrap(), [1, 6]);
        assert_eq!(select_cpus(3, &restricted, core, quiet).unwrap(), [1, 5, 6]);
        assert!(select_cpus(4, &restricted, core, quiet).is_err());
    }
}
