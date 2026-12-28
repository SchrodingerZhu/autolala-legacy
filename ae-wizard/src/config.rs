//! How many processes a run starts. The defaults follow the machine; the settings that the user
//! saves apply only to the machine where they were saved.

use anyhow::Result;

use crate::db::StateDb;
use crate::types::{EnvInfo, ParallelConfig, RunMode};

const MACHINE_KEY: &str = "parallel_config_machine";
const MAX_SIM_JOBS: usize = 32;
const MAX_ANALYZER_JOBS: usize = 8;
/// Memory that the defaults plan for each simulation.
const MB_PER_SIMULATION: u64 = 2048;
const TRACE_THREADS: [usize; 3] = [2, 4, 8];

/// Hardware threads that this process can use.
fn usable_threads(env: &EnvInfo) -> usize {
    env.effective_cpu_quota.unwrap_or(env.logical_cores).max(1)
}

/// Cores that this process can use. The threads of a `parallel-hw` program need one core each.
fn usable_cores(env: &EnvInfo) -> usize {
    env.physical_cores.min(usable_threads(env)).max(1)
}

/// `env` and `cfg` as a Symbolica license would change them.
pub fn with_license(env: &EnvInfo, cfg: &ParallelConfig) -> (EnvInfo, ParallelConfig) {
    let env = EnvInfo { symbolica_licensed: true, ..env.clone() };
    let analyzer_jobs = default_parallel_config(&env).analyzer_jobs;
    (env, ParallelConfig { analyzer_jobs, ..cfg.clone() })
}

pub fn default_parallel_config(env: &EnvInfo) -> ParallelConfig {
    let by_memory = usize::try_from(env.total_ram_mb / MB_PER_SIMULATION).unwrap_or(usize::MAX);
    let sim_jobs = usable_threads(env).min(by_memory).clamp(1, MAX_SIM_JOBS);
    // Without a license, Symbolica stops a second process on the same machine.
    let analyzer_jobs =
        if env.symbolica_licensed { usable_cores(env).min(MAX_ANALYZER_JOBS) } else { 1 };
    let cores = usable_cores(env).max(TRACE_THREADS[0]);
    ParallelConfig {
        sim_jobs,
        analyzer_jobs,
        rayon_threads: sim_jobs,
        parallel_hw_threads: TRACE_THREADS.into_iter().filter(|&t| t <= cores).collect(),
        run_mode: RunMode::Quick,
        keep_large_traces: false,
    }
}

/// Correct the values that this machine cannot use, and return one message for each correction or
/// limit that changes what a run does.
pub fn validate_and_clamp(cfg: &mut ParallelConfig, env: &EnvInfo) -> Vec<String> {
    let mut messages = Vec::new();

    let threads = usable_threads(env);
    let sim_jobs = cfg.sim_jobs.clamp(1, threads);
    if sim_jobs != cfg.sim_jobs {
        messages.push(format!(
            "The number of simulations at the same time can be 1 to {threads} on this machine, not {}. The run uses {sim_jobs}.",
            cfg.sim_jobs
        ));
        cfg.sim_jobs = sim_jobs;
    }
    // One limit for all simulators.
    cfg.rayon_threads = sim_jobs;

    if cfg.analyzer_jobs > 1 && !env.symbolica_licensed {
        messages.push(format!(
            "{} derivations at the same time need a Symbolica license (SYMBOLICA_LICENSE). The run uses 1.",
            cfg.analyzer_jobs
        ));
        cfg.analyzer_jobs = 1;
    }
    let analyzer_jobs = cfg.analyzer_jobs.clamp(1, threads);
    if analyzer_jobs != cfg.analyzer_jobs {
        messages.push(format!(
            "The number of derivations at the same time can be 1 to {threads} on this machine, not {}. The run uses {analyzer_jobs}.",
            cfg.analyzer_jobs
        ));
        cfg.analyzer_jobs = analyzer_jobs;
    }

    let possible = default_parallel_config(env).parallel_hw_threads;
    cfg.parallel_hw_threads.retain(|t| possible.contains(t));
    if cfg.parallel_hw_threads.is_empty() {
        cfg.parallel_hw_threads.clone_from(&possible);
    }
    let left_out: Vec<String> =
        TRACE_THREADS.iter().filter(|t| !possible.contains(t)).map(usize::to_string).collect();
    if !left_out.is_empty() {
        messages.push(format!(
            "parallel-hw does not run programs with {} threads, because the number of cores that it can use is {}. Their results stay empty.",
            left_out.join(" or "),
            usable_cores(env)
        ));
    }
    messages
}

/// The part of the machine that the settings depend on. A container has a new host name in each
/// run, so the name is not a part of it.
fn machine(env: &EnvInfo) -> String {
    format!(
        "{}, {} threads, {} GiB",
        env.cpu_model,
        usable_threads(env),
        env.total_ram_mb.div_ceil(1024)
    )
}

/// The saved settings, or the defaults when there are none or when they belong to another machine.
/// The message is for the second case.
pub fn load(db: &StateDb, env: &EnvInfo) -> (ParallelConfig, Option<String>) {
    let defaults = default_parallel_config(env);
    let saved = match db.load_parallel_config() {
        Ok(Some(saved)) => saved,
        Ok(None) => return (defaults, None),
        Err(_) => {
            let text = "The saved settings are damaged. The run uses the defaults for this machine.";
            return (defaults, Some(text.to_string()));
        }
    };
    match db.load_setting(MACHINE_KEY).ok().flatten() {
        Some(other) if other != machine(env) => {
            let text = format!(
                "The saved settings are for another machine ({other}). The run uses the defaults for this machine."
            );
            (defaults, Some(text))
        }
        _ => (saved, None),
    }
}

pub fn save(db: &StateDb, cfg: &ParallelConfig, env: &EnvInfo) -> Result<()> {
    db.save_parallel_config(cfg)?;
    db.save_setting(MACHINE_KEY, &machine(env))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn licensed() -> EnvInfo {
        EnvInfo { symbolica_licensed: true, ..EnvInfo::for_tests() }
    }

    #[test]
    fn defaults_follow_the_machine() {
        let cfg = default_parallel_config(&EnvInfo::for_tests());
        assert_eq!((cfg.sim_jobs, cfg.analyzer_jobs), (32, 1));
        assert_eq!(cfg.parallel_hw_threads, [2, 4, 8]);
        assert_eq!(default_parallel_config(&licensed()).analyzer_jobs, 8);

        let small = EnvInfo { effective_cpu_quota: Some(6), total_ram_mb: 8192, ..licensed() };
        let cfg = default_parallel_config(&small);
        assert_eq!((cfg.sim_jobs, cfg.analyzer_jobs), (4, 6));
        assert_eq!(cfg.parallel_hw_threads, [2, 4]);

        let single = EnvInfo { effective_cpu_quota: Some(1), total_ram_mb: 1024, ..licensed() };
        let cfg = default_parallel_config(&single);
        assert_eq!((cfg.sim_jobs, cfg.analyzer_jobs), (1, 1));
        assert_eq!(cfg.parallel_hw_threads, [2]);
    }

    #[test]
    fn defaults_need_no_correction() {
        let env = EnvInfo::for_tests();
        assert!(validate_and_clamp(&mut default_parallel_config(&env), &env).is_empty());
    }

    #[test]
    fn impossible_values_are_corrected_with_a_message() {
        let env = EnvInfo::for_tests();
        for (requested, used) in [(0, 1), (1_000_000, 32)] {
            let mut cfg = ParallelConfig { sim_jobs: requested, ..default_parallel_config(&env) };
            assert_eq!(validate_and_clamp(&mut cfg, &env).len(), 1);
            assert_eq!((cfg.sim_jobs, cfg.rayon_threads), (used, used));
        }
        let mut cfg = ParallelConfig { analyzer_jobs: 4, ..default_parallel_config(&env) };
        assert!(validate_and_clamp(&mut cfg, &env)[0].contains("license"));
        assert_eq!(cfg.analyzer_jobs, 1);
    }

    #[test]
    fn settings_of_another_machine_are_not_used() {
        let db = StateDb::open_in_memory().unwrap();
        let env = EnvInfo::for_tests();
        let cfg = ParallelConfig { sim_jobs: 3, ..default_parallel_config(&env) };
        save(&db, &cfg, &env).unwrap();
        assert_eq!(load(&db, &env).0.sim_jobs, 3);

        let other = EnvInfo { logical_cores: 8, ..env };
        let (cfg, message) = load(&db, &other);
        assert_eq!(cfg.sim_jobs, 8);
        assert!(message.is_some());
    }
}
