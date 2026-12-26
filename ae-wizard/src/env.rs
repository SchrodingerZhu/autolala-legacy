use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result, bail};
use sysinfo::{CpuRefreshKind, MemoryRefreshKind, RefreshKind, System};

use crate::cli::wrap;
use crate::session::Step;
use crate::types::{DatasetId, EnvInfo, ParallelConfig, RunMode, ToolStatus};

const DEFAULT_OPT_ROOT: &str = "/opt/autolala";
const DEFAULT_TMP_WORK_DIR: &str = "/tmp/autolala-ae";
/// Only the AutoLALA repository contains this file.
const REPO_ENV_SCRIPT_REL: &str = "new-data/scripts/00-env.sh";

/// Largest set of `parallel-hw` traces that is on disk at one time in a full run.
const PARALLEL_TRACES_GIB: f64 = 25.0;
/// All `parallel-hw` traces of a full run, when the settings keep them.
const ALL_PARALLEL_TRACES_GIB: f64 = 90.0;
/// The largest `parallel-hw` kernel keeps its complete trace in memory.
const PARALLEL_TRACE_MEMORY_GIB: f64 = 9.0;
/// Enough for every other step.
const MIN_DISK_GIB: f64 = 1.0;

static WRITE_PROBE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Resolve the AutoLALA repository root directory.
///
/// Precedence:
/// 1. Explicit `override_path`
/// 2. `AUTOLALA_AE_ROOT` environment variable
/// 3. Current working directory, or an ancestor that is an AutoLALA repository
/// 4. The same for the directory of this program
/// 5. `/opt/autolala`
/// 6. Current working directory
///
/// The result can be a directory without the repository; see [`check_repository`].
pub fn resolve_repo_root(override_path: Option<PathBuf>) -> PathBuf {
    let env_override = env_path_non_empty("AUTOLALA_AE_ROOT");
    let cwd = env::current_dir().ok();
    let exe = env::current_exe().ok();
    resolve_repo_root_from(
        override_path,
        env_override,
        cwd.as_deref(),
        exe.as_deref(),
        Path::new(DEFAULT_OPT_ROOT),
    )
}

fn resolve_repo_root_from(
    override_path: Option<PathBuf>,
    env_override: Option<PathBuf>,
    cwd: Option<&Path>,
    exe: Option<&Path>,
    opt_fallback: &Path,
) -> PathBuf {
    if let Some(path) = override_path.filter(|p| !p.as_os_str().is_empty()) {
        return path;
    }

    if let Some(path) = env_override.filter(|p| !p.as_os_str().is_empty()) {
        return path;
    }

    if let Some(dir) = cwd.and_then(find_repo_in_ancestors) {
        return dir;
    }

    if let Some(exe_dir) = exe.and_then(Path::parent)
        && let Some(dir) = find_repo_in_ancestors(exe_dir)
    {
        return dir;
    }

    if is_repository(opt_fallback) {
        return opt_fallback.to_path_buf();
    }

    cwd.map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."))
}

fn is_repository(dir: &Path) -> bool {
    dir.join(REPO_ENV_SCRIPT_REL).is_file()
}

fn find_repo_in_ancestors(start: &Path) -> Option<PathBuf> {
    start.ancestors().find(|dir| is_repository(dir)).map(Path::to_path_buf)
}

/// Fail when `repo_root` does not hold the kernels and scripts that a run reads.
pub fn check_repository(repo_root: &Path) -> Result<()> {
    if !is_repository(repo_root) {
        bail!(
            "{} is not an AutoLALA repository. Run this command in the repository, or add --repo-root <DIRECTORY>.",
            repo_root.display()
        );
    }
    Ok(())
}

/// Resolve the writable working directory for checkpoint databases, reproduced
/// datasets, and temporary traces.
///
/// Precedence:
/// 1. Explicit `override_path`
/// 2. `AUTOLALA_AE_WORK_DIR` environment variable
/// 3. `<repo_root>/ae-work` (if writable)
/// 4. `$XDG_DATA_HOME/autolala-ae`
/// 5. `$HOME/.local/share/autolala-ae`
/// 6. `/tmp/autolala-ae`
pub fn resolve_work_dir(repo_root: &Path, override_path: Option<PathBuf>) -> PathBuf {
    let env_override = env_path_non_empty("AUTOLALA_AE_WORK_DIR");
    let xdg_data_home = env_path_non_empty("XDG_DATA_HOME");
    let home_dir = env_path_non_empty("HOME");
    resolve_work_dir_from(
        repo_root,
        override_path,
        env_override,
        xdg_data_home,
        home_dir,
        PathBuf::from(DEFAULT_TMP_WORK_DIR),
    )
}

fn resolve_work_dir_from(
    repo_root: &Path,
    override_path: Option<PathBuf>,
    env_override: Option<PathBuf>,
    xdg_data_home: Option<PathBuf>,
    home_dir: Option<PathBuf>,
    tmp_fallback: PathBuf,
) -> PathBuf {
    if let Some(path) = override_path.filter(|p| !p.as_os_str().is_empty()) {
        return path;
    }

    if let Some(path) = env_override.filter(|p| !p.as_os_str().is_empty()) {
        return path;
    }

    let repo_work = repo_root.join("ae-work");
    let repo_writable = if repo_work.is_dir() {
        can_write_in_dir(&repo_work)
    } else if repo_root.is_dir() {
        can_write_in_dir(repo_root)
    } else {
        false
    };
    if repo_writable {
        return repo_work;
    }

    if let Some(xdg) = xdg_data_home.filter(|p| !p.as_os_str().is_empty()) {
        let candidate = xdg.join("autolala-ae");
        if is_path_writable_or_creatable(&candidate) {
            return candidate;
        }
    }

    if let Some(home) = home_dir.filter(|p| !p.as_os_str().is_empty()) {
        let candidate = home.join(".local").join("share").join("autolala-ae");
        if is_path_writable_or_creatable(&candidate) {
            return candidate;
        }
    }

    tmp_fallback
}

fn is_path_writable_or_creatable(path: &Path) -> bool {
    for ancestor in path.ancestors() {
        if ancestor.exists() {
            return can_write_in_dir(ancestor);
        }
    }
    false
}

fn can_write_in_dir(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    let pid = std::process::id();
    for _ in 0..3 {
        let seq = WRITE_PROBE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let probe = dir.join(format!(".autolala-ae-write-probe-{pid}-{seq}"));
        match OpenOptions::new().write(true).create_new(true).open(&probe) {
            Ok(_) => {
                let _ = fs::remove_file(&probe);
                return true;
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(_) => return false,
        }
    }
    false
}

/// Tell the user when the default work directory is not `ae-work` in the repository.
pub fn work_dir_note(env: &EnvInfo, override_path: Option<&Path>) -> Option<String> {
    let default = env.repo_root.join("ae-work");
    let selected = override_path.is_some() || env_path_non_empty("AUTOLALA_AE_WORK_DIR").is_some();
    if selected || !is_repository(&env.repo_root) || env.work_dir == default {
        return None;
    }
    Some(format!(
        "{} is not writable. The results go to {} instead. Use --work-dir to select another directory.",
        default.display(),
        env.work_dir.display()
    ))
}

/// Fail when the work directory cannot hold the results.
pub fn check_work_dir(env: &EnvInfo) -> Result<()> {
    if is_path_writable_or_creatable(&env.work_dir) {
        return Ok(());
    }
    let advice = if env.in_container {
        "Mount a writable directory, for example with -v \"$PWD/ae-work:/work\"."
    } else {
        "Change its permissions, or select another directory with --work-dir."
    };
    bail!("cannot write to the work directory {}. {advice}", env.work_dir.display())
}

pub fn prepare_work_dir(env: &EnvInfo) -> Result<()> {
    check_work_dir(env)?;
    fs::create_dir_all(&env.work_dir)
        .with_context(|| format!("cannot create the work directory {}", env.work_dir.display()))
}

/// Probe hardware, OS, container cgroup quotas, ARM Cortex-X925 PMU support,
/// terminal environment, and all required AutoLALA / external toolchain binaries.
pub fn detect_environment(
    repo_root_override: Option<PathBuf>,
    work_dir_override: Option<PathBuf>,
) -> EnvInfo {
    // Children run in other directories, and the checkpoints store paths.
    let absolute = |path: PathBuf| std::path::absolute(&path).unwrap_or(path);
    let repo_root = absolute(resolve_repo_root(repo_root_override));
    let work_dir = absolute(resolve_work_dir(&repo_root, work_dir_override));

    let sys = System::new_with_specifics(
        RefreshKind::nothing()
            .with_cpu(CpuRefreshKind::everything())
            .with_memory(MemoryRefreshKind::everything()),
    );

    let hostname = System::host_name()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_string());

    let arch = env::consts::ARCH.to_string();

    let os_name = detect_os_name();

    let logical_cores = if !sys.cpus().is_empty() {
        sys.cpus().len()
    } else {
        std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
    }
    .max(1);

    let physical_cores = System::physical_core_count()
        .filter(|&n| n > 0)
        .unwrap_or(logical_cores);

    let lscpu_output = run_capture("lscpu", &[]);

    let cpu_model = lscpu_output
        .as_deref()
        .and_then(parse_lscpu_model_names)
        .or_else(|| {
            sys.cpus()
                .first()
                .map(|c| c.brand().trim().to_string())
                .filter(|s| !s.is_empty())
        })
        .or_else(detect_cpu_model_from_proc)
        .unwrap_or_else(|| format!("{arch} CPU"));

    // Includes the CPU affinity and the CPU quota of a container.
    let effective_cpu_quota = std::thread::available_parallelism()
        .ok()
        .map(usize::from)
        .filter(|&cpus| cpus < logical_cores);

    let (total_ram_bytes, avail_ram_bytes) = detect_memory_bytes(&sys);
    let total_ram_mb = total_ram_bytes / (1024 * 1024);
    let avail_ram_mb = avail_ram_bytes / (1024 * 1024);

    let avail_disk_gb = detect_available_disk_gb(&work_dir);

    let in_container = detect_in_container();

    let (has_cortex_x925_pmu, pmu_device) = detect_arm_pmu(&arch, lscpu_output.as_deref());

    let mut tools = detect_all_tools(&repo_root);
    let paranoid = read_perf_event_paranoid();
    let is_root = fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("Uid:"))
                .and_then(|l| l.split_whitespace().nth(2))
                .and_then(|euid| euid.parse::<u32>().ok())
        })
        .is_some_and(|euid| euid == 0);
    let perf_permitted = is_root || paranoid.is_none_or(|level| level <= 2);
    if !perf_permitted
        && let Some(perf_tool) = tools.iter_mut().find(|t| t.name == "perf")
        && perf_tool.available
        && let Some(level) = paranoid
    {
        let base = perf_tool.version.take().unwrap_or_else(|| "perf".to_string());
        perf_tool.version = Some(format!(
            "{base} (unprivileged PMU blocked: perf_event_paranoid={level})"
        ));
    }
    let perf_available = perf_permitted
        && tools
            .iter()
            .find(|t| t.name == "perf")
            .is_some_and(|t| t.available);

    let term_name = env_string_non_empty("TERM").unwrap_or_else(|| "unknown".to_string());
    let colorterm = env_string_non_empty("COLORTERM");
    let term_program = env_string_non_empty("TERM_PROGRAM");

    EnvInfo {
        hostname,
        arch,
        os_name,
        cpu_model,
        physical_cores,
        logical_cores,
        effective_cpu_quota,
        total_ram_mb,
        avail_ram_mb,
        avail_disk_gb,
        in_container,
        symbolica_licensed: false,
        has_cortex_x925_pmu,
        pmu_device,
        perf_available,
        term_name,
        colorterm,
        term_program,
        tools,
        repo_root,
        work_dir,
    }
}

pub fn read_perf_event_paranoid() -> Option<i32> {
    fs::read_to_string("/proc/sys/kernel/perf_event_paranoid")
        .ok()?
        .trim()
        .parse::<i32>()
        .ok()
}

fn detect_os_name() -> String {
    if let Some(long_ver) = System::long_os_version()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
    {
        return long_ver;
    }

    match (System::name(), System::os_version()) {
        (Some(name), Some(ver)) if !name.trim().is_empty() && !ver.trim().is_empty() => {
            format!("{} {}", name.trim(), ver.trim())
        }
        (Some(name), _) if !name.trim().is_empty() => name.trim().to_string(),
        _ => env::consts::OS.to_string(),
    }
}

fn detect_memory_bytes(sys: &System) -> (u64, u64) {
    let limits = [sys.cgroup_limits().map(|l| l.total_memory), cgroup_memory_limit()];
    let limit = limits.into_iter().flatten().filter(|&bytes| bytes > 0).min().unwrap_or(u64::MAX);
    (sys.total_memory().min(limit), sys.available_memory().min(limit))
}

/// The lowest `memory.max` between the cgroup of this process and the root.
fn cgroup_memory_limit() -> Option<u64> {
    let root = Path::new("/sys/fs/cgroup");
    let groups = fs::read_to_string("/proc/self/cgroup").ok()?;
    let own = groups.lines().find_map(|line| line.strip_prefix("0::/"))?;
    root.join(own)
        .ancestors()
        .take_while(|dir| dir.starts_with(root))
        .filter_map(|dir| fs::read_to_string(dir.join("memory.max")).ok()?.trim().parse().ok())
        .min()
}

fn existing_ancestor(dir: &Path) -> Option<&Path> {
    dir.ancestors().find(|p| p.exists())
}

fn detect_available_disk_gb(work_dir: &Path) -> f64 {
    existing_ancestor(work_dir)
        .and_then(|dir| rustix::fs::statvfs(dir).ok())
        .map(|fs| (fs.f_bavail as f64 * fs.f_frsize as f64) / f64::from(1 << 30))
        .unwrap_or(0.0)
}

/// Whether the files in `work_dir` use memory instead of a disk.
fn is_in_memory(work_dir: &Path) -> bool {
    const TMPFS_MAGIC: rustix::fs::FsWord = 0x0102_1994;
    const RAMFS_MAGIC: rustix::fs::FsWord = 0x8584_58f6;
    existing_ancestor(work_dir)
        .and_then(|dir| rustix::fs::statfs(dir).ok())
        .is_some_and(|fs| matches!(fs.f_type, TMPFS_MAGIC | RAMFS_MAGIC))
}

fn detect_in_container() -> bool {
    if Path::new("/.dockerenv").exists() || Path::new("/run/.containerenv").exists() {
        return true;
    }

    if env::var_os("container").is_some_and(|v| !v.is_empty()) {
        return true;
    }

    fs::read_to_string("/proc/1/cgroup").is_ok_and(|content| is_container_cgroup(&content))
}

pub(crate) fn is_container_cgroup(content: &str) -> bool {
    let lower = content.to_ascii_lowercase();
    const MARKERS: [&str; 9] = [
        "docker",
        "kubepods",
        "containerd",
        "podman",
        "libpod",
        "lxc",
        "crio",
        "buildah",
        "garden",
    ];
    MARKERS.iter().any(|marker| lower.contains(marker))
}

/// Extract unique `Model name:` entries from `lscpu` output (handles big.LITTLE
/// ARM SoCs like NVIDIA GB10 with both Cortex-X925 and Cortex-A725 clusters).
pub(crate) fn parse_lscpu_model_names(lscpu_output: &str) -> Option<String> {
    let mut models = Vec::new();
    for line in lscpu_output.lines() {
        if let Some((key, val)) = line.split_once(':')
            && key.trim().eq_ignore_ascii_case("Model name")
        {
            let name = val.trim();
            if !name.is_empty() && name != "-" && !models.iter().any(|m: &String| m == name) {
                models.push(name.to_string());
            }
        }
    }
    if models.is_empty() {
        None
    } else {
        Some(models.join(" / "))
    }
}

fn detect_cpu_model_from_proc() -> Option<String> {
    let cpuinfo = fs::read_to_string("/proc/cpuinfo").ok()?;
    for line in cpuinfo.lines() {
        if let Some((key, val)) = line.split_once(':') {
            let k = key.trim();
            if k.eq_ignore_ascii_case("model name") || k.eq_ignore_ascii_case("Hardware") {
                let v = val.trim();
                if !v.is_empty() {
                    return Some(v.to_string());
                }
            }
        }
    }
    if !parse_arm_cpuinfo_x925_cpus(&cpuinfo).is_empty() {
        return Some("ARM Cortex-X925".to_string());
    }
    None
}

/// Parse `/proc/cpuinfo` and return processor IDs belonging to ARM Cortex-X925
/// cores (ARM implementer `0x41`, part `0xd85`, or explicit `Cortex-X925` model
/// name).
pub(crate) fn parse_arm_cpuinfo_x925_cpus(cpuinfo: &str) -> Vec<usize> {
    let mut x925_cpus = BTreeSet::new();
    let mut cur_proc: Option<usize> = None;
    let mut cur_impl: Option<String> = None;
    let mut cur_part: Option<String> = None;
    let mut cur_model_x925 = false;

    let flush = |proc_id: Option<usize>,
                 imp: Option<&str>,
                 part: Option<&str>,
                 model_x925: bool,
                 out: &mut BTreeSet<usize>| {
        let is_midr_x925 = imp.is_some_and(|i| i.eq_ignore_ascii_case("0x41"))
            && part.is_some_and(|p| p.eq_ignore_ascii_case("0xd85"));
        if (is_midr_x925 || model_x925)
            && let Some(id) = proc_id
        {
            out.insert(id);
        }
    };

    for line in cpuinfo.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            flush(
                cur_proc,
                cur_impl.as_deref(),
                cur_part.as_deref(),
                cur_model_x925,
                &mut x925_cpus,
            );
            cur_proc = None;
            cur_impl = None;
            cur_part = None;
            cur_model_x925 = false;
            continue;
        }

        if let Some((raw_key, raw_val)) = trimmed.split_once(':') {
            let key = raw_key.trim();
            let val = raw_val.trim();
            if key.eq_ignore_ascii_case("processor") {
                if cur_proc.is_some() {
                    flush(
                        cur_proc,
                        cur_impl.as_deref(),
                        cur_part.as_deref(),
                        cur_model_x925,
                        &mut x925_cpus,
                    );
                    cur_impl = None;
                    cur_part = None;
                    cur_model_x925 = false;
                }
                cur_proc = val.parse().ok();
            } else if key.eq_ignore_ascii_case("CPU implementer") {
                cur_impl = Some(val.to_string());
            } else if key.eq_ignore_ascii_case("CPU part") {
                cur_part = Some(val.to_string());
            } else if (key.eq_ignore_ascii_case("model name")
                || key.eq_ignore_ascii_case("Hardware"))
                && val.to_ascii_lowercase().contains("cortex-x925")
            {
                cur_model_x925 = true;
            }
        }
    }

    flush(
        cur_proc,
        cur_impl.as_deref(),
        cur_part.as_deref(),
        cur_model_x925,
        &mut x925_cpus,
    );

    x925_cpus.into_iter().collect()
}

/// Parse a Linux sysfs CPU list such as `"5-9,15-19"` into sorted CPU indices.
pub(crate) fn parse_cpu_list(spec: &str) -> Vec<usize> {
    let mut cpus = BTreeSet::new();
    for token in spec.trim().split(',') {
        let token = token.trim();
        if token.is_empty() {
            continue;
        }
        if let Some((start_s, end_s)) = token.split_once('-') {
            if let (Ok(start), Ok(end)) = (
                start_s.trim().parse::<usize>(),
                end_s.trim().parse::<usize>(),
            ) && start <= end
                && end.saturating_sub(start) <= 4096
            {
                for id in start..=end {
                    cpus.insert(id);
                }
            }
        } else if let Ok(id) = token.parse::<usize>() {
            cpus.insert(id);
        }
    }
    cpus.into_iter().collect()
}

fn detect_arm_pmu(arch: &str, lscpu_output: Option<&str>) -> (bool, Option<String>) {
    if arch != "aarch64" {
        return (false, None);
    }

    let cpuinfo = fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let x925_cpus = parse_arm_cpuinfo_x925_cpus(&cpuinfo);
    let is_x925 = !x925_cpus.is_empty()
        || cpuinfo.to_ascii_lowercase().contains("cortex-x925")
        || lscpu_output.is_some_and(|out| out.to_ascii_lowercase().contains("cortex-x925"));

    let devices_dir = Path::new("/sys/bus/event_source/devices");
    let mut pmu_candidates = Vec::new();
    if let Ok(entries) = fs::read_dir(devices_dir) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.starts_with("armv8_pmuv3") {
                pmu_candidates.push(name);
            }
        }
    }
    pmu_candidates.sort();

    // On heterogeneous ARM systems like NVIDIA GB10, match the PMU
    // whose sysfs `cpus` list maps to the Cortex-X925 cores (e.g. `armv8_pmuv3_1`
    // owns CPUs 5-9,15-19 while `armv8_pmuv3_0` owns the Cortex-A725 cluster).
    let matched_x925_pmu = if is_x925 && !x925_cpus.is_empty() {
        pmu_candidates.iter().find(|dev| {
            let cpus_path = devices_dir.join(dev).join("cpus");
            fs::read_to_string(cpus_path).is_ok_and(|spec| {
                let dev_cpus = parse_cpu_list(&spec);
                dev_cpus.iter().any(|c| x925_cpus.contains(c))
            })
        })
    } else {
        None
    };

    let pmu_device = matched_x925_pmu
        .cloned()
        .or_else(|| {
            if is_x925 {
                pmu_candidates
                    .iter()
                    .find(|d| d.as_str() == "armv8_pmuv3_1")
                    .cloned()
            } else {
                None
            }
        })
        .or_else(|| pmu_candidates.into_iter().next());

    let has_cortex_x925_pmu = is_x925 && pmu_device.is_some();
    (has_cortex_x925_pmu, pmu_device)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum VersionProbe {
    /// A program of this repository. It has no version of its own.
    Artifact,
    Dinero,
    Flag(&'static str),
    PythonStack,
}

struct ToolSpec {
    name: &'static str,
    /// What a run uses the tool for.
    purpose: &'static str,
    /// Variable that selects another program. `cachegrind-runner` always takes `valgrind` and
    /// `clang++` from `PATH`, so they have none.
    env_var: Option<&'static str>,
    probe: VersionProbe,
}

const TOOL_SPECS: &[ToolSpec] = &[
    ToolSpec {
        name: "analyzer",
        purpose: "derives the miss-ratio curves",
        env_var: Some("ANALYZER"),
        probe: VersionProbe::Artifact,
    },
    ToolSpec {
        name: "cachegrind-runner",
        purpose: "builds and simulates the kernels",
        env_var: Some("RUNNER"),
        probe: VersionProbe::Artifact,
    },
    ToolSpec {
        name: "assoc-conv",
        purpose: "computes the set-associative curves",
        env_var: Some("ASSOC_CONV"),
        probe: VersionProbe::Artifact,
    },
    ToolSpec {
        name: "mrc",
        purpose: "evaluates a curve at a cache size",
        env_var: Some("MRC"),
        probe: VersionProbe::Artifact,
    },
    ToolSpec {
        name: "psample-replay",
        purpose: "replays the traces of the threads",
        env_var: Some("REPLAY"),
        probe: VersionProbe::Artifact,
    },
    ToolSpec {
        name: "dineroIV",
        purpose: "simulates the caches a second time",
        env_var: Some("DINERO"),
        probe: VersionProbe::Dinero,
    },
    ToolSpec {
        name: "valgrind",
        purpose: "simulates the caches",
        env_var: None,
        probe: VersionProbe::Flag("--version"),
    },
    ToolSpec {
        name: "clang++",
        purpose: "compiles the kernels",
        env_var: None,
        probe: VersionProbe::Flag("--version"),
    },
    ToolSpec {
        name: "python3",
        purpose: "draws the figures",
        env_var: Some("PYTHON3"),
        probe: VersionProbe::PythonStack,
    },
    ToolSpec {
        name: "perf",
        purpose: "reads the hardware counters",
        env_var: Some("PERF"),
        probe: VersionProbe::Flag("--version"),
    },
];

/// The tools that a run of `dataset` starts. `perf` is not in the list: without it, or without a
/// Cortex-X925, `hwcounters` uses the measurements of the authors.
pub const fn required_tools(dataset: DatasetId) -> &'static [&'static str] {
    match dataset {
        DatasetId::FaAccuracy => {
            &["analyzer", "cachegrind-runner", "valgrind", "dineroIV", "clang++", "python3"]
        }
        DatasetId::Associativity => &[
            "analyzer",
            "assoc-conv",
            "cachegrind-runner",
            "valgrind",
            "dineroIV",
            "clang++",
            "python3",
        ],
        DatasetId::Cost => {
            &["analyzer", "mrc", "cachegrind-runner", "valgrind", "dineroIV", "clang++", "python3"]
        }
        DatasetId::ParallelHw => {
            &["analyzer", "cachegrind-runner", "psample-replay", "clang++", "python3"]
        }
        DatasetId::HwCounters => {
            &["analyzer", "cachegrind-runner", "valgrind", "clang++", "python3"]
        }
    }
}

/// Why `tool` cannot be used, or `None` when it can.
fn tool_problem(tool: &ToolStatus) -> Option<String> {
    if tool.available {
        return None;
    }
    Some(match (&tool.path, &tool.version) {
        (Some(path), Some(reason)) => format!("{}: {} {reason}", tool.name, path.display()),
        _ => format!("{}: not found", tool.name),
    })
}

/// The variable that selected the program of `tool`.
fn tool_variable(tool: &ToolStatus) -> Option<&'static str> {
    tool.path.as_ref()?;
    let variable = TOOL_SPECS.iter().find(|spec| spec.name == tool.name)?.env_var?;
    env_string_non_empty(variable).map(|_| variable)
}

/// One line for each tool that prevents a run of `datasets`.
fn tool_problems(env: &EnvInfo, datasets: &[DatasetId]) -> Vec<String> {
    env.tools
        .iter()
        .filter_map(|tool| {
            let problem = tool_problem(tool)?;
            let needed_by: Vec<&str> = datasets
                .iter()
                .filter(|d| required_tools(**d).contains(&tool.name.as_str()))
                .map(|d| d.as_str())
                .collect();
            match (tool_variable(tool), needed_by.as_slice()) {
                (Some(variable), _) => {
                    Some(format!("{problem}. Correct or delete the variable {variable}."))
                }
                (None, []) => None,
                (None, names) => Some(format!("{problem}. Needed by {}.", names.join(", "))),
            }
        })
        .collect()
}

/// Fail with a list of all tools that prevent a run of `datasets`.
pub fn check_tools(env: &EnvInfo, datasets: &[DatasetId]) -> Result<()> {
    let problems = tool_problems(env, datasets);
    if !problems.is_empty() {
        bail!("some necessary tools cannot be used.\n  {}\n{TOOLS_ADVICE}", problems.join("\n  "));
    }
    Ok(())
}

const TOOLS_ADVICE: &str =
    "`nix run .#autolala-ae` and the container supply all tools. `autolala-ae env` shows the details.";

/// Conditions of this machine that can make some of `steps` fail.
pub fn run_warnings(env: &EnvInfo, cfg: &ParallelConfig, steps: &[Step]) -> Vec<String> {
    let mut warnings = Vec::new();
    let large_traces = steps.contains(&Step { mode: RunMode::Full, dataset: DatasetId::ParallelHw });
    let need = match (large_traces, cfg.keep_large_traces) {
        (true, true) => ALL_PARALLEL_TRACES_GIB,
        (true, false) => PARALLEL_TRACES_GIB,
        (false, _) => MIN_DISK_GIB,
    };
    if env.avail_disk_gb < need {
        let what = if large_traces { "parallel-hw (full)" } else { "This run" };
        warnings.push(format!(
            "{what} needs about {need:.0} GiB of free disk space, and {} has {:.1} GiB. Free some space, or select another directory with --work-dir.",
            env.work_dir.display(),
            env.avail_disk_gb
        ));
    }
    if is_in_memory(&env.work_dir) {
        warnings.push(format!(
            "{} is in memory (tmpfs). Its files use RAM, and a restart of the machine deletes them. Select a directory on a disk with --work-dir.",
            env.work_dir.display()
        ));
    }
    let memory = env.avail_ram_mb as f64 / 1024.0;
    if large_traces && memory < PARALLEL_TRACE_MEMORY_GIB {
        warnings.push(format!(
            "parallel-hw (full) needs about {PARALLEL_TRACE_MEMORY_GIB:.0} GiB of free memory, and this machine has {memory:.1} GiB. Its largest kernels can fail."
        ));
    }
    warnings
}

fn detect_all_tools(repo_root: &Path) -> Vec<ToolStatus> {
    let exe_dir = env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    let path_env = env::var_os("PATH");

    TOOL_SPECS
        .iter()
        .map(|spec| detect_tool(spec, repo_root, exe_dir.as_deref(), path_env.as_deref()))
        .collect()
}

fn detect_tool(
    spec: &ToolSpec,
    repo_root: &Path,
    exe_dir: Option<&Path>,
    path_env: Option<&std::ffi::OsStr>,
) -> ToolStatus {
    let status = |path: Option<PathBuf>, version: Option<String>, available: bool| ToolStatus {
        name: spec.name.to_string(),
        path,
        version,
        available,
    };

    let selected = spec.env_var.and_then(|var| Some((var, env_string_non_empty(var)?)));
    let path = if let Some((var, value)) = selected {
        let found = if value.contains('/') {
            std::path::absolute(&value).ok().filter(|p| is_executable_file(p))
        } else {
            find_on_path(&value, path_env)
        };
        if found.is_none() {
            let reason = format!("(from the variable {var}) is not a program");
            return status(Some(value.into()), Some(reason), false);
        }
        found
    } else {
        locate_tool(spec, repo_root, exe_dir, path_env)
    };
    let Some(path) = path else {
        return status(None, None, false);
    };

    let version = match spec.probe {
        VersionProbe::Artifact => return status(Some(path), None, true),
        VersionProbe::Dinero => {
            probe_tool_version(&path, "-copyright").map(|_| "Dinero IV".to_string())
        }
        VersionProbe::Flag(flag) => probe_tool_version(&path, flag),
        VersionProbe::PythonStack => match probe_python_packages(&path) {
            Some(missing) if !missing.is_empty() => {
                let reason = format!("does not have the packages {missing}");
                return status(Some(path), Some(reason), false);
            }
            Some(_) => probe_tool_version(&path, "--version"),
            None => None,
        },
    };
    match version {
        Some(version) => status(Some(path), Some(version), true),
        None => status(Some(path), Some("does not start".to_string()), false),
    }
}

fn locate_tool(
    spec: &ToolSpec,
    repo_root: &Path,
    exe_dir: Option<&Path>,
    path_env: Option<&std::ffi::OsStr>,
) -> Option<PathBuf> {
    let in_dir = |dir: PathBuf| Some(dir.join(spec.name)).filter(|p| is_executable_file(p));
    if spec.env_var.is_none() {
        return find_on_path(spec.name, path_env);
    }
    // An installed wizard must not pick up older binaries that a previous `cargo build` left in
    // the repository, so its own directory comes first.
    exe_dir
        .and_then(|dir| in_dir(dir.to_path_buf()))
        .or_else(|| in_dir(repo_root.join("target/release")))
        .or_else(|| find_on_path(spec.name, path_env))
        .or_else(|| match spec.name {
            "dineroIV" => in_dir(repo_root.join("result/bin")),
            "perf" => find_linux_tools_perf(),
            _ => None,
        })
}

fn find_on_path(binary_name: &str, path_env: Option<&std::ffi::OsStr>) -> Option<PathBuf> {
    let path_var = path_env?;
    for dir in env::split_paths(path_var) {
        if dir.as_os_str().is_empty() {
            continue;
        }
        let candidate = dir.join(binary_name);
        if is_executable_file(&candidate) {
            return Some(candidate);
        }
    }
    None
}

fn find_linux_tools_perf() -> Option<PathBuf> {
    let usr_lib = Path::new("/usr/lib");
    let entries = fs::read_dir(usr_lib).ok()?;
    let mut matches: Vec<PathBuf> = entries
        .flatten()
        .filter_map(|entry| {
            let name = entry.file_name();
            let name_str = name.to_string_lossy();
            if name_str.starts_with("linux-tools-") {
                let candidate = entry.path().join("perf");
                if is_executable_file(&candidate) {
                    return Some(candidate);
                }
            }
            None
        })
        .collect();
    matches.sort();
    matches.pop()
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

fn run_capture(program: &str, args: &[&str]) -> Option<String> {
    let output = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    if stdout.trim().is_empty() {
        None
    } else {
        Some(stdout)
    }
}

fn probe_tool_version(path: &Path, flag: &str) -> Option<String> {
    let output = Command::new(path)
        .arg(flag)
        .stdin(Stdio::null())
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let first_line = stdout
        .lines()
        .chain(stderr.lines())
        .map(str::trim)
        .find(|line| !line.is_empty())?;
    Some(first_line.to_string())
}

/// The Python packages that the figures need and that `path` cannot find. `None` when `path` does
/// not start.
fn probe_python_packages(path: &Path) -> Option<String> {
    const CHECK_SCRIPT: &str = r#"import importlib.util
packages = ("matplotlib", "numpy", "pandas", "scipy", "jinja2")
print(", ".join(p for p in packages if importlib.util.find_spec(p) is None))
"#;
    let output = Command::new(path)
        .args(["-c", CHECK_SCRIPT])
        .stdin(Stdio::null())
        .output()
        .ok()
        .filter(|output| output.status.success())?;
    Some(String::from_utf8_lossy(&output.stdout).trim().to_string())
}

fn env_path_non_empty(key: &str) -> Option<PathBuf> {
    env::var_os(key)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

fn env_string_non_empty(key: &str) -> Option<String> {
    env::var(key)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn section(out: &mut String, title: &str, rows: &[(&str, String)]) {
    let _ = writeln!(out, "{title}");
    for (name, value) in rows {
        let _ = writeln!(out, "{}", wrap(value, &format!("  {name:<19}"), &" ".repeat(21)));
    }
    out.push('\n');
}

/// The machine, the settings, and for each dataset whether it can run here.
pub fn format_env_report(env: &EnvInfo, cfg: &ParallelConfig) -> String {
    let mut out = String::new();
    let quota = env.effective_cpu_quota.map_or(String::new(), |cpus| {
        format!("; this process can use {cpus}")
    });
    section(
        &mut out,
        "Machine",
        &[
            ("Processor", env.cpu_model.clone()),
            (
                "Cores",
                format!("{} ({} hardware threads{quota})", env.physical_cores, env.logical_cores),
            ),
            (
                "Memory",
                format!(
                    "{:.1} GiB, {:.1} GiB free",
                    env.total_ram_mb as f64 / 1024.0,
                    env.avail_ram_mb as f64 / 1024.0
                ),
            ),
            (
                "System",
                format!(
                    "{} {}{}",
                    env.os_name,
                    env.arch,
                    if env.in_container { ", in a container" } else { "" }
                ),
            ),
            ("Hardware counters", counters_text(env)),
        ],
    );
    section(
        &mut out,
        "Directories",
        &[
            ("Repository", env.repo_root.display().to_string()),
            (
                "Results",
                format!("{} ({:.1} GiB free)", env.work_dir.display(), env.avail_disk_gb),
            ),
        ],
    );
    let threads: Vec<String> = cfg.parallel_hw_threads.iter().map(usize::to_string).collect();
    section(
        &mut out,
        "Settings",
        &[
            ("Simulations", format!("{} at the same time (--jobs)", cfg.sim_jobs)),
            ("Derivations", format!("{} at the same time (--analyzer-jobs)", cfg.analyzer_jobs)),
            ("Symbolica license", license_text(env).to_string()),
            ("Program threads", format!("{} (parallel-hw)", threads.join(", "))),
        ],
    );

    let tools: Vec<(&str, String)> = env
        .tools
        .iter()
        .map(|tool| {
            let purpose = TOOL_SPECS
                .iter()
                .find(|spec| spec.name == tool.name)
                .map_or("", |spec| spec.purpose);
            let state = match (&tool.path, &tool.version) {
                (Some(_), Some(version)) if tool.available => format!("ok, {version}"),
                (Some(_), None) if tool.available => "ok".to_string(),
                (Some(path), Some(reason)) => format!("NOT USABLE: {} {reason}", path.display()),
                _ if tool.name == "perf" && !env.has_cortex_x925_pmu => {
                    "not found, and not needed on this machine".to_string()
                }
                _ => "NOT FOUND".to_string(),
            };
            (tool.name.as_str(), format!("{state}: {purpose}"))
        })
        .collect();
    section(&mut out, "Tools", &tools);

    let _ = writeln!(out, "Directories of the tools");
    for (dir, names) in tool_directories(env) {
        let _ = writeln!(out, "  {}\n{}", dir.display(), wrap(&names.join(", "), "    ", "    "));
    }
    out.push('\n');

    let datasets = DatasetId::ALL.map(|dataset| {
        let tools = required_tools(dataset);
        let missing: Vec<&str> = env
            .tools
            .iter()
            .filter(|t| !t.available && tools.contains(&t.name.as_str()))
            .map(|t| t.name.as_str())
            .collect();
        let state = if !missing.is_empty() {
            format!("CANNOT RUN without {}.", missing.join(", "))
        } else if dataset == DatasetId::HwCounters && !uses_counters(env) {
            "ready, with the authors' hardware measurements.".to_string()
        } else {
            "ready.".to_string()
        };
        (dataset.as_str(), format!("{state} Needs {}.", tools.join(", ")))
    });
    section(&mut out, "Datasets", &datasets);
    out.truncate(out.trim_end().len());
    out.push('\n');
    out
}

fn tool_directories(env: &EnvInfo) -> BTreeMap<&Path, Vec<&str>> {
    let mut directories: BTreeMap<&Path, Vec<&str>> = BTreeMap::new();
    for tool in env.tools.iter().filter(|tool| tool.available) {
        if let Some(dir) = tool.path.as_deref().and_then(Path::parent) {
            directories.entry(dir).or_default().push(&tool.name);
        }
    }
    directories
}

fn uses_counters(env: &EnvInfo) -> bool {
    env.has_cortex_x925_pmu && env.perf_available
}

fn counters_text(env: &EnvInfo) -> String {
    let device = env.pmu_device.as_deref().unwrap_or("armv8_pmuv3");
    if uses_counters(env) {
        format!("Cortex-X925 ({device}), measured in this run")
    } else if env.has_cortex_x925_pmu {
        format!(
            "Cortex-X925 ({device}), but `perf` is missing or has no permission. Install `perf` and set kernel.perf_event_paranoid to 2 or less to measure them."
        )
    } else {
        "no Cortex-X925. The report uses the measurements of the authors.".to_string()
    }
}

const fn license_text(env: &EnvInfo) -> &'static str {
    if env.symbolica_licensed {
        "accepted. Derivations can run at the same time."
    } else {
        "none. It is optional: a run gives the same results without it."
    }
}

#[cfg(test)]
mod tests {
    use tempfile::tempdir;

    use super::*;
    use crate::config::default_parallel_config;

    #[test]
    fn container_cgroups_are_recognized() {
        assert!(is_container_cgroup("0::/system.slice/docker-abc123.scope\n"));
        assert!(is_container_cgroup("6:cpu,cpuacct:/kubepods/burstable/pod123\n1:name=systemd:/\n"));
        assert!(!is_container_cgroup("0::/user.slice/user-1000.slice/session-1.scope\n"));
    }

    #[test]
    fn parses_gb10_x925_cpuinfo_and_cpulist() {
        // Real structure observed on NVIDIA DGX Spark (GB10):
        // CPUs 0-4,10-14 are Cortex-A725 (0xd87); CPUs 5-9,15-19 are Cortex-X925 (0xd85).
        let sample = "\
processor\t: 0
CPU implementer\t: 0x41
CPU part\t: 0xd87

processor\t: 5
CPU implementer\t: 0x41
CPU part\t: 0xd85

processor\t: 15
CPU implementer\t: 0x41
CPU part\t: 0xd85
";
        assert_eq!(parse_arm_cpuinfo_x925_cpus(sample), vec![5, 15]);
        assert_eq!(
            parse_cpu_list("5-9,15-19\n"),
            vec![5, 6, 7, 8, 9, 15, 16, 17, 18, 19]
        );
        assert_eq!(parse_cpu_list("0-4,10-14"), vec![0, 1, 2, 3, 4, 10, 11, 12, 13, 14]);
    }

    #[test]
    fn parses_lscpu_heterogeneous_model_names() {
        let lscpu = "\
Architecture:        aarch64
Vendor ID:           ARM
Model name:          Cortex-X925
Model name:          Cortex-A725
";
        assert_eq!(
            parse_lscpu_model_names(lscpu).as_deref(),
            Some("Cortex-X925 / Cortex-A725")
        );
    }

    #[test]
    fn resolve_repo_root_prefers_workspace_over_nested_crate() {
        let Ok(tmp) = tempdir() else {
            panic!("failed to create tempdir");
        };
        let repo = tmp.path().join("autolala");
        let wizard = repo.join("ae-wizard");
        let env_sh = repo.join("new-data").join("scripts").join("00-env.sh");
        assert!(fs::create_dir_all(env_sh.parent().unwrap_or(repo.as_path())).is_ok());
        assert!(fs::create_dir_all(&wizard).is_ok());
        assert!(fs::write(&env_sh, "#!/usr/bin/env bash\n").is_ok());
        assert!(fs::write(repo.join("Cargo.toml"), "[workspace]\n").is_ok());
        assert!(fs::write(wizard.join("Cargo.toml"), "[package]\nname = \"ae-wizard\"\n").is_ok());

        let resolved = resolve_repo_root_from(
            None,
            None,
            Some(&wizard),
            None,
            &tmp.path().join("nonexistent-opt"),
        );
        assert_eq!(resolved, repo);

        let override_dir = tmp.path().join("custom-root");
        let overridden = resolve_repo_root_from(
            Some(override_dir.clone()),
            Some(tmp.path().join("env-root")),
            Some(&wizard),
            None,
            &tmp.path().join("nonexistent-opt"),
        );
        assert_eq!(overridden, override_dir);
    }

    #[test]
    fn resolve_work_dir_uses_writable_repo_or_falls_back() {
        let Ok(tmp) = tempdir() else {
            panic!("failed to create tempdir");
        };
        let writable_repo = tmp.path().join("repo");
        assert!(fs::create_dir_all(&writable_repo).is_ok());

        let work = resolve_work_dir_from(
            &writable_repo,
            None,
            None,
            Some(tmp.path().join("xdg")),
            Some(tmp.path().join("home")),
            tmp.path().join("tmp-fallback"),
        );
        assert_eq!(work, writable_repo.join("ae-work"));

        // Non-existent repo falls back to XDG_DATA_HOME/autolala-ae.
        let xdg = tmp.path().join("xdg");
        assert!(fs::create_dir_all(&xdg).is_ok());
        let fallback_work = resolve_work_dir_from(
            &tmp.path().join("missing-readonly-repo"),
            None,
            None,
            Some(xdg.clone()),
            Some(tmp.path().join("home")),
            tmp.path().join("tmp-fallback"),
        );
        assert_eq!(fallback_work, xdg.join("autolala-ae"));
    }

    #[test]
    fn detect_environment_finds_this_machine() {
        let tmp = tempdir().unwrap();
        let env = detect_environment(None, Some(tmp.path().join("new")));
        assert!(env.logical_cores >= 1 && env.physical_cores >= 1);
        assert!(env.total_ram_mb > 0 && env.avail_ram_mb <= env.total_ram_mb);
        assert!(env.avail_disk_gb > 0.0, "the parent directory gives the free space");
        assert_eq!(env.work_dir, tmp.path().join("new"));
        assert!(!env.work_dir.exists());
    }

    fn tool(name: &str, available: bool) -> ToolStatus {
        ToolStatus { name: name.to_string(), path: None, version: None, available }
    }

    #[test]
    fn a_missing_tool_blocks_only_the_datasets_that_need_it() {
        let mut env = EnvInfo::for_tests();
        env.tools = TOOL_SPECS.iter().map(|s| tool(s.name, s.name != "mrc" && s.name != "perf")).collect();
        assert!(check_tools(&env, &[DatasetId::FaAccuracy, DatasetId::HwCounters]).is_ok());
        let error = check_tools(&env, &DatasetId::ALL).unwrap_err().to_string();
        assert!(error.contains("mrc: not found. Needed by cost."), "{error}");
        assert!(!error.contains("perf"));

        let report = format_env_report(&env, &default_parallel_config(&env));
        assert!(report.contains("CANNOT RUN without mrc."));
        assert!(report.lines().all(|line| line.len() <= 80), "{report}");
    }

    #[test]
    fn every_required_tool_is_detected() {
        for tool in DatasetId::ALL.into_iter().flat_map(required_tools) {
            assert!(TOOL_SPECS.iter().any(|spec| spec.name == *tool), "{tool}");
        }
    }

    #[test]
    fn a_full_parallel_run_needs_a_large_disk() {
        let mut env = EnvInfo::for_tests();
        env.avail_disk_gb = 10.0;
        let cfg = default_parallel_config(&env);
        let step = |mode| Step { mode, dataset: DatasetId::ParallelHw };
        let disk_warning = |mode| {
            run_warnings(&env, &cfg, &[step(mode)]).iter().any(|w| w.contains("free disk space"))
        };
        assert!(!disk_warning(RunMode::Quick));
        assert!(disk_warning(RunMode::Full));
    }
}
