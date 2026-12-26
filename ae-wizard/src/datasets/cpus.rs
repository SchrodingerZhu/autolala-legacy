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
/// Cores of one type can differ a little, because the firmware rates each core.
const SPEED_TOLERANCE: f64 = 0.1;

/// The CPUs of the threads, in ascending order.
#[derive(Debug, PartialEq)]
pub struct Placement {
    pub cpus: Vec<usize>,
    /// Whether all threads can progress at the same speed.
    pub equal_speed: bool,
}

/// How fast Linux rates a CPU. A value that Linux does not give is 0.
#[derive(Clone, Copy)]
struct Speed {
    capacity: f64,
    max_frequency: f64,
}

impl Speed {
    fn of(cpu: usize) -> Self {
        let read = |file: &str| {
            fs::read_to_string(format!("/sys/devices/system/cpu/cpu{cpu}/{file}"))
                .ok()
                .and_then(|value| value.trim().parse().ok())
                .unwrap_or(0.0)
        };
        Self { capacity: read("cpu_capacity"), max_frequency: read("cpufreq/cpuinfo_max_freq") }
    }

    fn is_close_to(self, other: Self) -> bool {
        let close = |a: f64, b: f64| a.min(b) >= (1.0 - SPEED_TOLERANCE) * a.max(b);
        close(self.capacity, other.capacity) && close(self.max_frequency, other.max_frequency)
    }
}

/// The CPUs that this process may use. A container or `taskset` can restrict them.
pub fn allowed_cpus() -> Result<Vec<usize>> {
    let status = fs::read_to_string("/proc/self/status").context("cannot read /proc/self/status")?;
    let list = status
        .lines()
        .find_map(|line| line.strip_prefix("Cpus_allowed_list:"))
        .context("/proc/self/status has no list of allowed CPUs")?;
    Ok(parse_cpu_list(list))
}

/// Select a CPU for each of `threads` threads. The CPUs have the same speed and each thread gets
/// its own physical core when there are enough such cores. Idle cores come before busy ones.
pub fn place_threads(threads: usize) -> Result<Placement> {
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
    select_cpus(threads, &allowed, Speed::of, hardware_threads, load)
}

/// Group the CPUs by speed, the fastest group first.
fn group_by_speed(cpus: &[usize], speed: impl Fn(usize) -> Speed) -> Vec<Vec<usize>> {
    let mut rest: Vec<(usize, Speed)> = cpus.iter().map(|&cpu| (cpu, speed(cpu))).collect();
    let mut groups = Vec::new();
    while let Some(&(_, fastest)) = rest.iter().max_by(|(_, a), (_, b)| {
        a.capacity.total_cmp(&b.capacity).then(a.max_frequency.total_cmp(&b.max_frequency))
    }) {
        let (group, others): (Vec<_>, Vec<_>) =
            rest.into_iter().partition(|(_, s)| s.is_close_to(fastest));
        groups.push(group.into_iter().map(|(cpu, _)| cpu).collect());
        rest = others;
    }
    groups
}

fn select_cpus(
    threads: usize,
    allowed: &[usize],
    speed: impl Fn(usize) -> Speed,
    hardware_threads: impl Fn(usize) -> Vec<usize>,
    load: impl Fn(usize) -> f64,
) -> Result<Placement> {
    ensure!(
        allowed.len() >= threads,
        "{threads} threads need {threads} CPUs, but this process may use only {}",
        allowed.len()
    );
    // 0 for the first usable CPU of a physical core, 1 for the second
    let position = |cpu: usize| {
        hardware_threads(cpu).iter().filter(|&&c| c < cpu && allowed.contains(&c)).count()
    };
    let groups = group_by_speed(allowed, speed);
    let cores = |group: &[usize]| group.iter().filter(|&&cpu| position(cpu) == 0).count();
    let group = groups
        .iter()
        .find(|group| cores(group) >= threads)
        .or_else(|| groups.iter().find(|group| group.len() >= threads));
    let mut candidates: Vec<(usize, f64, usize)> = group
        .map_or(allowed, Vec::as_slice)
        .iter()
        .map(|&cpu| {
            let core = hardware_threads(cpu);
            let core_load = core.iter().map(|&c| load(c)).fold(0.0, f64::max);
            (position(cpu), core_load, cpu)
        })
        .collect();
    // Idle cores keep their order, so that the threads run on neighboring cores.
    let busy = |load: f64| if load > BUSY_LOAD { load } else { 0.0 };
    candidates.sort_by(|a, b| {
        a.0.cmp(&b.0).then(busy(a.1).total_cmp(&busy(b.1))).then(a.2.cmp(&b.2))
    });
    let mut cpus: Vec<usize> = candidates.iter().take(threads).map(|c| c.2).collect();
    cpus.sort_unstable();
    Ok(Placement { cpus, equal_speed: group.is_some() })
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

    fn equal(_: usize) -> Speed {
        Speed { capacity: 1024.0, max_frequency: 5_000_000.0 }
    }

    #[test]
    fn threads_get_idle_cores_of_their_own() {
        let load = |cpu| if cpu == 4 { 1.0 } else { 0.02 };
        let all: Vec<usize> = (0..8).collect();
        assert_eq!(select_cpus(2, &all, equal, core, load).unwrap().cpus, [1, 2]);
        // The fourth thread must use the core with the busy hardware thread.
        assert_eq!(select_cpus(4, &all, equal, core, load).unwrap().cpus, [0, 1, 2, 3]);
    }

    #[test]
    fn threads_get_cores_of_the_same_speed() {
        // An NVIDIA GB10: Cortex-A725 at 0-4 and 10-14, Cortex-X925 at 5-9 and 15-19.
        let speed = |cpu| match cpu {
            0..=4 => Speed { capacity: 718.0, max_frequency: 2_808_000.0 },
            5..=9 => Speed { capacity: 997.0, max_frequency: 3_900_000.0 },
            10..=14 => Speed { capacity: 731.0, max_frequency: 2_808_000.0 },
            19 => Speed { capacity: 1024.0, max_frequency: 3_900_000.0 },
            _ => Speed { capacity: 1017.0, max_frequency: 3_900_000.0 },
        };
        let all: Vec<usize> = (0..20).collect();
        let place = |threads| select_cpus(threads, &all, speed, |cpu| vec![cpu], |_| 0.0).unwrap();
        assert_eq!(place(8), Placement { cpus: vec![5, 6, 7, 8, 9, 15, 16, 17], equal_speed: true });
        assert!(!place(16).equal_speed);
    }

    #[test]
    fn a_restricted_process_uses_only_its_own_cpus() {
        let restricted = [1, 5, 6];
        let quiet = |_| 0.0;
        assert_eq!(select_cpus(2, &restricted, equal, core, quiet).unwrap().cpus, [1, 6]);
        assert_eq!(select_cpus(3, &restricted, equal, core, quiet).unwrap().cpus, [1, 5, 6]);
        assert!(select_cpus(4, &restricted, equal, core, quiet).is_err());
    }
}
