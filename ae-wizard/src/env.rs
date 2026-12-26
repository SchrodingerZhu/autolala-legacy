use std::collections::BTreeSet;
use std::env;
use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use sysinfo::{CpuRefreshKind, Disks, MemoryRefreshKind, RefreshKind, System};

use crate::config::validate_and_clamp;
use crate::types::{EnvInfo, ParallelConfig, ToolStatus};

const DEFAULT_OPT_ROOT: &str = "/opt/autolala";
const DEFAULT_TMP_WORK_DIR: &str = "/tmp/autolala-ae";
const REPO_ENV_SCRIPT_REL: &str = "new-data/scripts/00-env.sh";

static WRITE_PROBE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Resolve the AutoLALA repository root directory.
///
/// Precedence:
/// 1. Explicit `override_path`
/// 2. `AUTOLALA_AE_ROOT` environment variable
/// 3. Current working directory (or an ancestor containing `new-data/scripts/00-env.sh` or `Cargo.toml`)
/// 4. `current_exe()` ancestors (same markers)
/// 5. `/opt/autolala` (if it exists as a directory)
/// 6. Current working directory fallback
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

    if opt_fallback.is_dir() {
        return opt_fallback.to_path_buf();
    }

    cwd.map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."))
}

fn find_repo_in_ancestors(start: &Path) -> Option<PathBuf> {
    // First pass: prefer an ancestor containing the AutoLALA dataset pipeline marker
    // so running from inside `ae-wizard/` resolves to the workspace root rather than
    // stopping at `ae-wizard/Cargo.toml`.
    for ancestor in start.ancestors() {
        if ancestor.join(REPO_ENV_SCRIPT_REL).is_file() {
            return Some(ancestor.to_path_buf());
        }
    }

    // Second pass: prefer a Cargo workspace root, otherwise the nearest Cargo.toml.
    let mut nearest_cargo: Option<PathBuf> = None;
    for ancestor in start.ancestors() {
        let cargo_toml = ancestor.join("Cargo.toml");
        if cargo_toml.is_file() {
            if fs::read_to_string(&cargo_toml)
                .is_ok_and(|content| content.contains("[workspace]"))
            {
                return Some(ancestor.to_path_buf());
            }
            if nearest_cargo.is_none() {
                nearest_cargo = Some(ancestor.to_path_buf());
            }
        }
    }

    nearest_cargo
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

/// Probe hardware, OS, container cgroup quotas, ARM Cortex-X925 PMU support,
/// terminal environment, and all required AutoLALA / external toolchain binaries.
pub fn detect_environment(
    repo_root_override: Option<PathBuf>,
    work_dir_override: Option<PathBuf>,
) -> EnvInfo {
    let repo_root = resolve_repo_root(repo_root_override);
    let work_dir = resolve_work_dir(&repo_root, work_dir_override);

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

    let effective_cpu_quota = detect_cgroup_cpu_quota(logical_cores);

    let (total_ram_bytes, avail_ram_bytes) = detect_memory_bytes(&sys);
    let total_ram_mb = total_ram_bytes / (1024 * 1024);
    let avail_ram_mb = avail_ram_bytes / (1024 * 1024);

    let avail_disk_gb = detect_available_disk_gb(&work_dir);

    let in_container = detect_in_container();
    let symbolica_licensed = env::var("SYMBOLICA_LICENSE").is_ok_and(|v| !v.trim().is_empty());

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
        symbolica_licensed,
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

fn read_perf_event_paranoid() -> Option<i32> {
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
    let host_total = sys.total_memory();
    let host_avail = sys.available_memory();

    if let Some(limits) = sys.cgroup_limits()
        && limits.total_memory > 0
        && limits.total_memory < host_total
    {
        let avail = if limits.free_memory > 0 {
            limits.free_memory.min(host_avail)
        } else {
            host_avail.min(limits.total_memory)
        };
        return (limits.total_memory, avail);
    }

    (host_total, host_avail)
}

fn detect_available_disk_gb(work_dir: &Path) -> f64 {
    let existing = work_dir
        .ancestors()
        .find(|p| p.exists())
        .map(|p| fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf()));

    let Some(anchor) = existing else {
        return 0.0;
    };

    let disks = Disks::new_with_refreshed_list();
    let best_match = disks
        .list()
        .iter()
        .filter(|disk| anchor.starts_with(disk.mount_point()))
        .max_by_key(|disk| disk.mount_point().as_os_str().len());

    best_match
        .map(|disk| disk.available_space() as f64 / (1024.0 * 1024.0 * 1024.0))
        .unwrap_or(0.0)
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

/// Parse cgroup v2 `cpu.max` content (`"<quota> <period>"` or `"max <period>"`).
pub(crate) fn parse_cgroup_v2_cpu_max(content: &str) -> Option<usize> {
    let mut parts = content.split_whitespace();
    let quota_str = parts.next()?;
    let period_str = parts.next()?;

    if quota_str.eq_ignore_ascii_case("max") {
        return None;
    }

    let quota: u64 = quota_str.parse().ok()?;
    let period: u64 = period_str.parse().ok()?;
    if quota == 0 || period == 0 {
        return None;
    }

    usize::try_from((quota / period).max(1)).ok()
}

/// Parse cgroup v1 `cpu.cfs_quota_us` and `cpu.cfs_period_us` contents.
pub(crate) fn parse_cgroup_v1_cpu_quota(quota_str: &str, period_str: &str) -> Option<usize> {
    let quota: i64 = quota_str.trim().parse().ok()?;
    let period: i64 = period_str.trim().parse().ok()?;
    if quota <= 0 || period <= 0 {
        return None;
    }

    let cpus = ((quota as u64) / (period as u64)).max(1);
    usize::try_from(cpus).ok()
}

pub(crate) fn parse_proc_cgroup_v2_path(content: &str) -> Option<String> {
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("0::") {
            let trimmed = rest.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

pub(crate) fn parse_proc_cgroup_v1_cpu_path(content: &str) -> Option<String> {
    for line in content.lines() {
        let mut cols = line.splitn(3, ':');
        let _id = cols.next()?;
        let controllers = cols.next()?;
        let path = cols.next()?.trim();
        if controllers.split(',').any(|c| c == "cpu") && !path.is_empty() {
            return Some(path.to_string());
        }
    }
    None
}

fn detect_cgroup_cpu_quota(logical_cores: usize) -> Option<usize> {
    let proc_cgroup = fs::read_to_string("/proc/self/cgroup").ok();
    let mut effective: Option<usize> = None;

    // 1. Cgroup v2: walk from process's own cgroup up to /sys/fs/cgroup.
    let v2_root = Path::new("/sys/fs/cgroup");
    if let Some(rel) = proc_cgroup.as_deref().and_then(parse_proc_cgroup_v2_path) {
        let trimmed = rel.trim_start_matches('/');
        let mut dir = if trimmed.is_empty() {
            v2_root.to_path_buf()
        } else {
            v2_root.join(trimmed)
        };
        loop {
            if let Ok(content) = fs::read_to_string(dir.join("cpu.max"))
                && let Some(q) = parse_cgroup_v2_cpu_max(&content)
            {
                effective = Some(effective.map_or(q, |cur| cur.min(q)));
            }
            if dir == v2_root {
                break;
            }
            match dir.parent() {
                Some(parent) if parent.starts_with(v2_root) => dir = parent.to_path_buf(),
                _ => break,
            }
        }
    }

    if let Ok(content) = fs::read_to_string(v2_root.join("cpu.max"))
        && let Some(q) = parse_cgroup_v2_cpu_max(&content)
    {
        effective = Some(effective.map_or(q, |cur| cur.min(q)));
    }

    if let Some(q) = effective {
        return Some(q.min(logical_cores.max(1)).max(1));
    }

    // 2. Cgroup v1 fallback.
    let v1_rel = proc_cgroup
        .as_deref()
        .and_then(parse_proc_cgroup_v1_cpu_path);
    for base in [
        Path::new("/sys/fs/cgroup/cpu"),
        Path::new("/sys/fs/cgroup/cpu,cpuacct"),
    ] {
        if !base.is_dir() {
            continue;
        }
        if let Some(rel) = v1_rel.as_deref() {
            let trimmed = rel.trim_start_matches('/');
            let mut dir = if trimmed.is_empty() {
                base.to_path_buf()
            } else {
                base.join(trimmed)
            };
            loop {
                if let (Ok(qs), Ok(ps)) = (
                    fs::read_to_string(dir.join("cpu.cfs_quota_us")),
                    fs::read_to_string(dir.join("cpu.cfs_period_us")),
                ) && let Some(q) = parse_cgroup_v1_cpu_quota(&qs, &ps)
                {
                    effective = Some(effective.map_or(q, |cur| cur.min(q)));
                }
                if dir == base {
                    break;
                }
                match dir.parent() {
                    Some(parent) if parent.starts_with(base) => dir = parent.to_path_buf(),
                    _ => break,
                }
            }
        }
        if let (Ok(qs), Ok(ps)) = (
            fs::read_to_string(base.join("cpu.cfs_quota_us")),
            fs::read_to_string(base.join("cpu.cfs_period_us")),
        ) && let Some(q) = parse_cgroup_v1_cpu_quota(&qs, &ps)
        {
            effective = Some(effective.map_or(q, |cur| cur.min(q)));
        }
    }

    effective.map(|q| q.min(logical_cores.max(1)).max(1))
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

    // On heterogeneous ARM systems like NVIDIA GB10 (`spark`), match the PMU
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

#[derive(Clone, Copy)]
enum VersionProbe {
    WorkspaceBinary,
    Dinero,
    Flag(&'static str),
    PythonStack,
}

struct ToolSpec {
    name: &'static str,
    env_var: Option<&'static str>,
    probe: VersionProbe,
    check_dinero_nix_result: bool,
    check_linux_tools_perf: bool,
}

const TOOL_SPECS: &[ToolSpec] = &[
    ToolSpec {
        name: "analyzer",
        env_var: Some("ANALYZER"),
        probe: VersionProbe::WorkspaceBinary,
        check_dinero_nix_result: false,
        check_linux_tools_perf: false,
    },
    ToolSpec {
        name: "cachegrind-runner",
        env_var: Some("RUNNER"),
        probe: VersionProbe::WorkspaceBinary,
        check_dinero_nix_result: false,
        check_linux_tools_perf: false,
    },
    ToolSpec {
        name: "assoc-conv",
        env_var: Some("ASSOC_CONV"),
        probe: VersionProbe::WorkspaceBinary,
        check_dinero_nix_result: false,
        check_linux_tools_perf: false,
    },
    ToolSpec {
        name: "mrc",
        env_var: Some("MRC"),
        probe: VersionProbe::WorkspaceBinary,
        check_dinero_nix_result: false,
        check_linux_tools_perf: false,
    },
    ToolSpec {
        name: "psample",
        env_var: Some("PSAMPLE"),
        probe: VersionProbe::WorkspaceBinary,
        check_dinero_nix_result: false,
        check_linux_tools_perf: false,
    },
    ToolSpec {
        name: "psample-replay",
        env_var: Some("REPLAY"),
        probe: VersionProbe::WorkspaceBinary,
        check_dinero_nix_result: false,
        check_linux_tools_perf: false,
    },
    ToolSpec {
        name: "dineroIV",
        env_var: Some("DINERO"),
        probe: VersionProbe::Dinero,
        check_dinero_nix_result: true,
        check_linux_tools_perf: false,
    },
    ToolSpec {
        name: "valgrind",
        env_var: Some("VALGRIND"),
        probe: VersionProbe::Flag("--version"),
        check_dinero_nix_result: false,
        check_linux_tools_perf: false,
    },
    ToolSpec {
        name: "clang++",
        env_var: Some("CLANGXX"),
        probe: VersionProbe::Flag("--version"),
        check_dinero_nix_result: false,
        check_linux_tools_perf: false,
    },
    ToolSpec {
        name: "python3",
        env_var: Some("PYTHON3"),
        probe: VersionProbe::PythonStack,
        check_dinero_nix_result: false,
        check_linux_tools_perf: false,
    },
    ToolSpec {
        name: "perf",
        env_var: Some("PERF"),
        probe: VersionProbe::Flag("--version"),
        check_dinero_nix_result: false,
        check_linux_tools_perf: true,
    },
];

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
    let path = locate_tool(spec, repo_root, exe_dir, path_env);
    let Some(found_path) = path else {
        return ToolStatus {
            name: spec.name.to_string(),
            path: None,
            version: None,
            available: false,
        };
    };

    let version = match spec.probe {
        VersionProbe::WorkspaceBinary => {
            if found_path.starts_with(repo_root) {
                Some("workspace binary".to_string())
            } else {
                Some("installed".to_string())
            }
        }
        VersionProbe::Dinero => probe_tool_version(&found_path, "-copyright").map(|line| {
            if line.starts_with("Dinero IV") {
                "Dinero IV".to_string()
            } else {
                line
            }
        }),
        VersionProbe::Flag(flag) => probe_tool_version(&found_path, flag),
        VersionProbe::PythonStack => probe_python_stack(&found_path),
    };

    ToolStatus {
        name: spec.name.to_string(),
        path: Some(found_path),
        version,
        available: true,
    }
}

fn locate_tool(
    spec: &ToolSpec,
    repo_root: &Path,
    exe_dir: Option<&Path>,
    path_env: Option<&std::ffi::OsStr>,
) -> Option<PathBuf> {
    // 1. Explicit environment variable override (ANALYZER, RUNNER, DINERO, etc.).
    if let Some(var_name) = spec.env_var
        && let Some(raw_val) = env_string_non_empty(var_name)
    {
        let candidate = PathBuf::from(&raw_val);
        if raw_val.contains('/') || raw_val.contains(std::path::MAIN_SEPARATOR) {
            if is_executable_file(&candidate) {
                return Some(candidate);
            }
        } else if let Some(found) = find_on_path(&raw_val, path_env) {
            return Some(found);
        }
    }

    // 2. Repo release build (`<repo_root>/target/release/<bin>`).
    let release_candidate = repo_root.join("target").join("release").join(spec.name);
    if is_executable_file(&release_candidate) {
        return Some(release_candidate);
    }

    // 3. Sibling directory of `current_exe()`.
    if let Some(dir) = exe_dir {
        let sibling = dir.join(spec.name);
        if is_executable_file(&sibling) {
            return Some(sibling);
        }
    }

    // 4. Standard `PATH` search.
    if let Some(found) = find_on_path(spec.name, path_env) {
        return Some(found);
    }

    // 5. Special tool-specific locations grounded in the repo scripts.
    if spec.check_dinero_nix_result {
        let nix_result = repo_root.join("result").join("bin").join("dineroIV");
        if is_executable_file(&nix_result) {
            return Some(nix_result);
        }
    }

    if spec.check_linux_tools_perf
        && let Some(perf_path) = find_linux_tools_perf()
    {
        return Some(perf_path);
    }

    None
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

fn probe_python_stack(path: &Path) -> Option<String> {
    const CHECK_SCRIPT: &str = r#"import importlib.util, sys
pkgs = ("matplotlib", "numpy", "pandas", "scipy", "jinja2")
missing = [p for p in pkgs if importlib.util.find_spec(p) is None]
ver = f"Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
if not missing:
    print(f"{ver} (plotting stack ok)")
else:
    print(f"{ver} (missing: {', '.join(missing)})")
"#;

    let output = Command::new(path)
        .args(["-c", CHECK_SCRIPT])
        .stdin(Stdio::null())
        .output()
        .ok()?;
    if output.status.success() {
        let line = String::from_utf8_lossy(&output.stdout)
            .lines()
            .map(str::trim)
            .find(|l| !l.is_empty())
            .map(str::to_string);
        if line.is_some() {
            return line;
        }
    }

    probe_tool_version(path, "--version")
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

/// Format a clean, human-readable summary of the detected environment and active
/// parallelism configuration for the CLI `env` subcommand and TUI panels.
pub fn format_env_report(env: &EnvInfo, cfg: &ParallelConfig) -> String {
    let mut out = String::with_capacity(1536);

    let _ = writeln!(out, "AutoLALA AE Environment Summary");
    let _ = writeln!(out, "===============================");

    let container_tag = if env.in_container {
        "container"
    } else {
        "native"
    };
    let _ = writeln!(
        out,
        "Host            : {} ({}, {}, {})",
        env.hostname, env.os_name, env.arch, container_tag
    );
    let _ = writeln!(out, "CPU             : {}", env.cpu_model);

    match env.effective_cpu_quota {
        Some(quota) => {
            let _ = writeln!(
                out,
                "Cores           : {} physical / {} logical (cgroup quota: {} CPU)",
                env.physical_cores, env.logical_cores, quota
            );
        }
        None => {
            let _ = writeln!(
                out,
                "Cores           : {} physical / {} logical",
                env.physical_cores, env.logical_cores
            );
        }
    }

    let total_gib = env.total_ram_mb as f64 / 1024.0;
    let avail_gib = env.avail_ram_mb as f64 / 1024.0;
    let _ = writeln!(
        out,
        "Memory          : {:.1} GiB total ({:.1} GiB available)",
        total_gib, avail_gib
    );
    let _ = writeln!(
        out,
        "Disk            : {:.1} GiB available at {}",
        env.avail_disk_gb,
        env.work_dir.display()
    );
    let _ = writeln!(out, "Repo root       : {}", env.repo_root.display());
    let _ = writeln!(out, "Work dir        : {}", env.work_dir.display());

    let mut term_parts = vec![format!("TERM={}", env.term_name)];
    if let Some(ref ct) = env.colorterm {
        term_parts.push(format!("COLORTERM={ct}"));
    }
    if let Some(ref tp) = env.term_program {
        term_parts.push(format!("TERM_PROGRAM={tp}"));
    }
    let _ = writeln!(out, "Terminal        : {}", term_parts.join(", "));

    let symbolica_str = if env.symbolica_licensed {
        "licensed (parallel analyzer enabled)"
    } else {
        "unlicensed (analyzer serialized to 1 job; set SYMBOLICA_LICENSE to lift)"
    };
    let _ = writeln!(out, "Symbolica       : {symbolica_str}");

    let pmu_str = if env.has_cortex_x925_pmu {
        let dev = env.pmu_device.as_deref().unwrap_or("armv8_pmuv3");
        let perf_note = if env.perf_available {
            "perf available"
        } else {
            "perf missing"
        };
        format!("detected ({dev}, {perf_note})")
    } else if let Some(ref dev) = env.pmu_device {
        format!("not Cortex-X925 (found PMU {dev}; hwcounters will use reference cross-check)")
    } else {
        "not present (hwcounters will use reference cross-check)".to_string()
    };
    let _ = writeln!(out, "Cortex-X925 PMU : {pmu_str}");

    let _ = writeln!(out);
    let _ = writeln!(out, "Parallelism & Run Configuration");
    let _ = writeln!(out, "-------------------------------");
    let _ = writeln!(out, "Run mode        : {}", cfg.run_mode.label());
    let _ = writeln!(out, "Sim jobs        : {}", cfg.sim_jobs);
    let _ = writeln!(out, "Analyzer jobs   : {}", cfg.analyzer_jobs);
    let _ = writeln!(out, "Rayon threads   : {}", cfg.rayon_threads);
    let hw_threads: Vec<String> = cfg
        .parallel_hw_threads
        .iter()
        .map(usize::to_string)
        .collect();
    let _ = writeln!(out, "Parallel HW T   : [{}]", hw_threads.join(", "));
    let _ = writeln!(
        out,
        "Keep traces     : {}",
        if cfg.keep_large_traces {
            "yes (retains ~24+ GiB parallel-hw traces)"
        } else {
            "no (cleans large traces after replay)"
        }
    );

    let mut cfg_check = cfg.clone();
    let warnings = validate_and_clamp(&mut cfg_check, env);
    if !warnings.is_empty() {
        let _ = writeln!(out);
        let _ = writeln!(out, "Warnings");
        let _ = writeln!(out, "--------");
        for w in warnings {
            let _ = writeln!(out, "  ! {w}");
        }
    }

    let _ = writeln!(out);
    let _ = writeln!(out, "Toolchain");
    let _ = writeln!(out, "---------");
    for tool in &env.tools {
        let badge = if tool.available { "[OK]  " } else { "[MISS]" };
        match (&tool.path, &tool.version) {
            (Some(path), Some(ver)) => {
                let _ = writeln!(
                    out,
                    "  {badge} {:<18} {}  ({})",
                    tool.name,
                    path.display(),
                    ver
                );
            }
            (Some(path), None) => {
                let _ = writeln!(out, "  {badge} {:<18} {}", tool.name, path.display());
            }
            (None, _) => {
                let _ = writeln!(out, "  {badge} {:<18} not found", tool.name);
            }
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use tempfile::tempdir;

    use super::*;
    use crate::config::default_parallel_config;

    #[test]
    fn parses_cgroup_v2_cpu_max_variants() {
        assert_eq!(parse_cgroup_v2_cpu_max("max 100000\n"), None);
        assert_eq!(parse_cgroup_v2_cpu_max("200000 100000\n"), Some(2));
        assert_eq!(parse_cgroup_v2_cpu_max("450000 100000"), Some(4));
        assert_eq!(parse_cgroup_v2_cpu_max("50000 100000"), Some(1));
        assert_eq!(parse_cgroup_v2_cpu_max("0 100000"), None);
        assert_eq!(parse_cgroup_v2_cpu_max("200000 0"), None);
        assert_eq!(parse_cgroup_v2_cpu_max("invalid"), None);
    }

    #[test]
    fn parses_cgroup_v1_cpu_quota_variants() {
        assert_eq!(parse_cgroup_v1_cpu_quota("-1\n", "100000\n"), None);
        assert_eq!(parse_cgroup_v1_cpu_quota("400000\n", "100000\n"), Some(4));
        assert_eq!(parse_cgroup_v1_cpu_quota("50000", "100000"), Some(1));
        assert_eq!(parse_cgroup_v1_cpu_quota("100000", "0"), None);
        assert_eq!(parse_cgroup_v1_cpu_quota("bad", "100000"), None);
    }

    #[test]
    fn parses_proc_cgroup_paths_and_container_markers() {
        let v2 = "0::/system.slice/docker-abc123.scope\n";
        assert_eq!(
            parse_proc_cgroup_v2_path(v2).as_deref(),
            Some("/system.slice/docker-abc123.scope")
        );
        assert!(is_container_cgroup(v2));

        let v1 = "6:cpu,cpuacct:/kubepods/burstable/pod123\n1:name=systemd:/\n";
        assert_eq!(
            parse_proc_cgroup_v1_cpu_path(v1).as_deref(),
            Some("/kubepods/burstable/pod123")
        );
        assert!(is_container_cgroup(v1));

        let host = "0::/user.slice/user-1000.slice/session-1.scope\n";
        assert!(!is_container_cgroup(host));
    }

    #[test]
    fn parses_spark_gb10_x925_cpuinfo_and_cpulist() {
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
    fn detect_environment_smoke_test_and_report_formatting() {
        let Ok(tmp) = tempdir() else {
            panic!("failed to create tempdir");
        };
        let env = detect_environment(None, Some(tmp.path().to_path_buf()));
        assert!(!env.hostname.is_empty());
        assert!(!env.arch.is_empty());
        assert!(!env.os_name.is_empty());
        assert!(!env.cpu_model.is_empty());
        assert!(env.logical_cores >= 1);
        assert!(env.physical_cores >= 1);
        assert!(env.total_ram_mb > 0);
        assert_eq!(env.work_dir, tmp.path());
        assert_eq!(env.tools.len(), 11);
        assert!(env.find_tool("analyzer").is_some());
        assert!(env.find_tool("python3").is_some());
        assert!(env.find_tool("perf").is_some());

        let cfg = default_parallel_config(&env);
        let report = format_env_report(&env, &cfg);
        assert!(report.contains("AutoLALA AE Environment Summary"));
        assert!(report.contains("Parallelism & Run Configuration"));
        assert!(report.contains("Toolchain"));
        assert!(report.contains("analyzer"));
        assert!(report.contains("python3"));
    }
}
