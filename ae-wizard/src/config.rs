use crate::types::{EnvInfo, ParallelConfig, RunMode};

/// Compute safe, environment-aware default parallelism and execution settings.
///
/// Key invariants:
/// - Respects container cgroup CPU quotas (`effective_cpu_quota`) when present.
/// - Caps simulation workers at ~2 GiB of RAM per worker and within `[1, 32]`.
/// - Serializes `analyzer` (`analyzer_jobs = 1`) unless `SYMBOLICA_LICENSE` is
///   set, because unlicensed Symbolica aborts on concurrent processes.
/// - Defaults to [`RunMode::Quick`] (Kick-the-Tires) and `keep_large_traces = false`
///   to avoid retaining ~24 GiB of temporary `parallel-hw` trace binaries.
pub fn default_parallel_config(env: &EnvInfo) -> ParallelConfig {
    let effective_cores = env
        .effective_cpu_quota
        .unwrap_or(env.logical_cores)
        .max(1);

    // 2 GiB per simulator / compiler worker heuristic.
    let ram_cap = usize::try_from((env.total_ram_mb / 2048).max(1)).unwrap_or(usize::MAX);
    let sim_jobs = effective_cores.min(ram_cap).clamp(1, 32);

    // CRITICAL: unlicensed Symbolica aborts on concurrent analyzer processes.
    let analyzer_jobs = if env.symbolica_licensed {
        env.physical_cores.min(effective_cores).clamp(1, 8)
    } else {
        1
    };

    let rayon_threads = effective_cores.clamp(1, 16);

    let max_hw_threads = env.physical_cores.max(2);
    let parallel_hw_threads: Vec<usize> = [2_usize, 4, 8]
        .into_iter()
        .filter(|&t| t <= max_hw_threads)
        .collect();

    ParallelConfig {
        sim_jobs,
        analyzer_jobs,
        rayon_threads,
        parallel_hw_threads,
        run_mode: RunMode::Quick,
        keep_large_traces: false,
    }
}

/// Clamp invalid fields in `cfg` and return clear, non-fatal warnings for risky
/// or oversubscribed settings relative to the detected `env`.
pub fn validate_and_clamp(cfg: &mut ParallelConfig, env: &EnvInfo) -> Vec<String> {
    let mut warnings = Vec::new();

    if cfg.sim_jobs == 0 {
        cfg.sim_jobs = 1;
        warnings.push("sim_jobs was 0; clamped to 1.".to_string());
    }

    if cfg.analyzer_jobs == 0 {
        cfg.analyzer_jobs = 1;
        warnings.push("analyzer_jobs was 0; clamped to 1.".to_string());
    }

    if cfg.rayon_threads == 0 {
        cfg.rayon_threads = 1;
        warnings.push("rayon_threads was 0; clamped to 1.".to_string());
    }

    let original_len = cfg.parallel_hw_threads.len();
    cfg.parallel_hw_threads.retain(|&t| t > 0);
    let dropped_zero = cfg.parallel_hw_threads.len() < original_len;
    cfg.parallel_hw_threads.sort_unstable();
    cfg.parallel_hw_threads.dedup();
    if cfg.parallel_hw_threads.is_empty() {
        cfg.parallel_hw_threads = vec![2];
        warnings.push("parallel_hw_threads was empty; defaulted to [2].".to_string());
    } else if dropped_zero {
        warnings.push("Removed invalid 0-thread entry from parallel_hw_threads.".to_string());
    }

    if !env.symbolica_licensed && cfg.analyzer_jobs > 1 {
        warnings.push(format!(
            "analyzer_jobs is {} without SYMBOLICA_LICENSE: unlicensed Symbolica aborts on concurrent analyzer processes (set analyzer_jobs=1 or export SYMBOLICA_LICENSE).",
            cfg.analyzer_jobs
        ));
    }

    if env.logical_cores > 0 && cfg.sim_jobs > env.logical_cores {
        warnings.push(format!(
            "sim_jobs ({}) exceeds logical core count ({}); simulation workloads may oversubscribe CPUs.",
            cfg.sim_jobs, env.logical_cores
        ));
    } else if let Some(quota) = env.effective_cpu_quota
        && quota > 0
        && cfg.sim_jobs > quota
    {
        warnings.push(format!(
            "sim_jobs ({}) exceeds container CPU quota ({}); simulation workloads may be throttled.",
            cfg.sim_jobs, quota
        ));
    }

    if let Some(&max_t) = cfg.parallel_hw_threads.iter().max()
        && env.physical_cores > 0
        && max_t > env.physical_cores
    {
        warnings.push(format!(
            "parallel_hw_threads includes T={} exceeding physical core count ({}); pinned threads will share SMT siblings or oversubscribe cores.",
            max_t, env.physical_cores
        ));
    }

    if cfg.keep_large_traces && env.avail_disk_gb < 30.0 {
        warnings.push(format!(
            "Low disk space ({:.1} GiB available at {}): keep_large_traces retains ~24+ GiB of parallel-hw trace files (recommend >= 30 GiB or set keep_large_traces=false).",
            env.avail_disk_gb,
            env.work_dir.display()
        ));
    } else if !cfg.keep_large_traces && env.avail_disk_gb < 10.0 {
        warnings.push(format!(
            "Low disk space ({:.1} GiB available at {}): recommend at least 10 GiB free for outputs and temporary traces.",
            env.avail_disk_gb,
            env.work_dir.display()
        ));
    }

    warnings
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    fn sample_env() -> EnvInfo {
        EnvInfo {
            hostname: "ae-host".to_string(),
            arch: "x86_64".to_string(),
            os_name: "Linux".to_string(),
            cpu_model: "Test CPU".to_string(),
            physical_cores: 16,
            logical_cores: 32,
            effective_cpu_quota: None,
            total_ram_mb: 65536,
            avail_ram_mb: 49152,
            avail_disk_gb: 120.0,
            in_container: false,
            symbolica_licensed: false,
            has_cortex_x925_pmu: false,
            pmu_device: None,
            perf_available: false,
            term_name: "xterm-256color".to_string(),
            colorterm: Some("truecolor".to_string()),
            term_program: None,
            tools: Vec::new(),
            repo_root: PathBuf::from("/opt/autolala"),
            work_dir: PathBuf::from("/opt/autolala/ae-work"),
        }
    }

    #[test]
    fn default_config_without_symbolica_license_serializes_analyzer() {
        let mut env = sample_env();
        env.symbolica_licensed = false;

        let cfg = default_parallel_config(&env);
        assert_eq!(cfg.analyzer_jobs, 1);
        assert_eq!(cfg.sim_jobs, 32);
        assert_eq!(cfg.rayon_threads, 16);
        assert_eq!(cfg.parallel_hw_threads, vec![2, 4, 8]);
        assert_eq!(cfg.run_mode, RunMode::Quick);
        assert!(!cfg.keep_large_traces);
    }

    #[test]
    fn default_config_with_symbolica_license_enables_parallel_analyzer() {
        let mut env = sample_env();
        env.symbolica_licensed = true;
        env.physical_cores = 12;
        env.logical_cores = 24;

        let cfg = default_parallel_config(&env);
        assert_eq!(cfg.analyzer_jobs, 8); // clamped to 8
        assert_eq!(cfg.sim_jobs, 24);
        assert_eq!(cfg.rayon_threads, 16);
        assert_eq!(cfg.parallel_hw_threads, vec![2, 4, 8]);
    }

    #[test]
    fn default_config_respects_cgroup_quota_and_ram_cap() {
        let mut env = sample_env();
        env.symbolica_licensed = true;
        env.physical_cores = 16;
        env.logical_cores = 32;
        env.effective_cpu_quota = Some(6);
        env.total_ram_mb = 8192; // 8 GiB -> ram_cap = 4

        let cfg = default_parallel_config(&env);
        assert_eq!(cfg.sim_jobs, 4);
        assert_eq!(cfg.analyzer_jobs, 6);
        assert_eq!(cfg.rayon_threads, 6);
    }

    #[test]
    fn default_config_filters_parallel_hw_threads_on_small_hosts() {
        let mut env = sample_env();
        env.physical_cores = 1;
        env.logical_cores = 1;
        env.total_ram_mb = 1024;
        let cfg = default_parallel_config(&env);
        assert_eq!(cfg.parallel_hw_threads, vec![2]);
        assert_eq!(cfg.sim_jobs, 1);
        assert_eq!(cfg.rayon_threads, 1);

        env.physical_cores = 4;
        let cfg4 = default_parallel_config(&env);
        assert_eq!(cfg4.parallel_hw_threads, vec![2, 4]);
    }

    #[test]
    fn validate_and_clamp_fixes_zeros_and_sorts_dedups_threads() {
        let env = sample_env();
        let mut cfg = ParallelConfig {
            sim_jobs: 0,
            analyzer_jobs: 0,
            rayon_threads: 0,
            parallel_hw_threads: vec![8, 0, 4, 4, 2],
            run_mode: RunMode::Quick,
            keep_large_traces: false,
        };

        let warnings = validate_and_clamp(&mut cfg, &env);
        assert_eq!(cfg.sim_jobs, 1);
        assert_eq!(cfg.analyzer_jobs, 1);
        assert_eq!(cfg.rayon_threads, 1);
        assert_eq!(cfg.parallel_hw_threads, vec![2, 4, 8]);
        assert!(warnings.iter().any(|w| w.contains("sim_jobs")));
        assert!(warnings.iter().any(|w| w.contains("analyzer_jobs")));
        assert!(warnings.iter().any(|w| w.contains("rayon_threads")));
        assert!(warnings.iter().any(|w| w.contains("0-thread")));
    }

    #[test]
    fn validate_and_clamp_empty_hw_threads_defaults_to_two() {
        let env = sample_env();
        let mut cfg = default_parallel_config(&env);
        cfg.parallel_hw_threads.clear();

        let warnings = validate_and_clamp(&mut cfg, &env);
        assert_eq!(cfg.parallel_hw_threads, vec![2]);
        assert!(warnings.iter().any(|w| w.contains("empty")));
    }

    #[test]
    fn validate_and_clamp_warns_on_risky_settings() {
        let mut env = sample_env();
        env.symbolica_licensed = false;
        env.physical_cores = 4;
        env.logical_cores = 8;
        env.avail_disk_gb = 20.0;

        let mut cfg = ParallelConfig {
            sim_jobs: 16,
            analyzer_jobs: 4,
            rayon_threads: 8,
            parallel_hw_threads: vec![2, 4, 8],
            run_mode: RunMode::Full,
            keep_large_traces: true,
        };

        let warnings = validate_and_clamp(&mut cfg, &env);
        assert!(warnings.iter().any(|w| w.contains("SYMBOLICA_LICENSE")));
        assert!(warnings.iter().any(|w| w.contains("logical core count")));
        assert!(warnings.iter().any(|w| w.contains("physical core count")));
        assert!(warnings.iter().any(|w| w.contains("keep_large_traces")));
    }

    #[test]
    fn validate_and_clamp_warns_on_low_disk_without_keep_traces() {
        let mut env = sample_env();
        env.avail_disk_gb = 6.5;
        let mut cfg = default_parallel_config(&env);
        cfg.keep_large_traces = false;

        let warnings = validate_and_clamp(&mut cfg, &env);
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains("10 GiB"));
    }

    #[test]
    fn validate_and_clamp_clean_defaults_have_no_warnings() {
        let env = sample_env();
        let mut cfg = default_parallel_config(&env);
        let warnings = validate_and_clamp(&mut cfg, &env);
        assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
    }
}
