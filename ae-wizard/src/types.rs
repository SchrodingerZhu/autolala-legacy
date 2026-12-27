use std::fmt;
use std::path::PathBuf;
use std::str::FromStr;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

/// Reproducible plotted datasets for the ASPLOS '27 AutoLALA artifact evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DatasetId {
    FaAccuracy,
    Associativity,
    Cost,
    ParallelHw,
    HwCounters,
}

impl DatasetId {
    pub const ALL: [DatasetId; 5] = [
        Self::FaAccuracy,
        Self::Associativity,
        Self::Cost,
        Self::ParallelHw,
        Self::HwCounters,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FaAccuracy => "fa-accuracy",
            Self::Associativity => "associativity",
            Self::Cost => "cost",
            Self::ParallelHw => "parallel-hw",
            Self::HwCounters => "hwcounters",
        }
    }

    pub const fn display_name(self) -> &'static str {
        match self {
            Self::FaAccuracy => "Fully associative accuracy",
            Self::Associativity => "Set associativity",
            Self::Cost => "Analysis time",
            Self::ParallelHw => "Multithreaded kernels",
            Self::HwCounters => "Hardware counters",
        }
    }

    pub const fn short_name(self) -> &'static str {
        match self {
            Self::FaAccuracy => "FA Accuracy",
            Self::Associativity => "Associativity",
            Self::Cost => "Cost & Scaling",
            Self::ParallelHw => "Parallel HW",
            Self::HwCounters => "HW Counters",
        }
    }

    pub const fn summary(self) -> &'static str {
        match self {
            Self::FaAccuracy => {
                "Miss-ratio curves & heatmaps across 11 Einsum + 31 PolyBench kernels vs Cachegrind & Dinero IV."
            }
            Self::Associativity => {
                "Smith incomplete-beta conversion for 2/4/8/12/16-way caches across S=1..512 sets vs hashed Dinero IV."
            }
            Self::Cost => {
                "Derivation vs sub-millisecond prediction latency and O(1) vs O(N^k) problem-size scaling."
            }
            Self::ParallelHw => {
                "Real pinned POSIX threads (T=2,4,8) trace replay vs symbolic concurrent reuse-interval predictions."
            }
            Self::HwCounters => {
                "ARM Cortex-X925 64 KiB 4-way L1D PMU refills vs modulo/uniform simulation and 4-way predictions."
            }
        }
    }

    /// Other accepted spellings.
    pub const fn aliases(self) -> &'static [&'static str] {
        match self {
            Self::FaAccuracy => &["fa", "accuracy", "main"],
            Self::Associativity => &["assoc"],
            Self::Cost => &["scaling"],
            Self::ParallelHw => &["parallel"],
            Self::HwCounters => &["hw-counters", "pmu"],
        }
    }
}

impl fmt::Display for DatasetId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for DatasetId {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let name = s.trim().to_ascii_lowercase();
        Self::ALL
            .into_iter()
            .find(|d| d.as_str() == name || d.aliases().contains(&name.as_str()))
            .ok_or_else(|| {
                format!(
                    "unknown dataset `{name}` (expected one of: {})",
                    Self::ALL.map(Self::as_str).join(", ")
                )
            })
    }
}

/// Execution preset: Quick (Kick-the-Tires smoke test) vs Full paper dataset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum RunMode {
    #[default]
    Quick,
    Full,
}

impl RunMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Quick => "quick",
            Self::Full => "full",
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Quick => "Quick (Kick-the-Tires)",
            Self::Full => "Full (Complete Paper Dataset)",
        }
    }
}

impl fmt::Display for RunMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for RunMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "quick" | "kick" | "smoke" | "fast" => Ok(Self::Quick),
            "full" | "all" | "complete" => Ok(Self::Full),
            other => Err(format!("unknown run mode `{other}` (expected `quick` or `full`)")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StageStatus {
    Pending,
    Running,
    Completed,
    Failed,
    Skipped,
}

impl StageStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Running => "running",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Skipped => "skipped",
        }
    }
}

impl FromStr for StageStatus {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "pending" => Ok(Self::Pending),
            "running" => Ok(Self::Running),
            "completed" => Ok(Self::Completed),
            "failed" => Ok(Self::Failed),
            "skipped" => Ok(Self::Skipped),
            other => Err(format!("unknown stage status `{other}`")),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StageSpec {
    pub id: String,
    pub label: String,
    pub description: String,
    pub items: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StageProgress {
    pub dataset: DatasetId,
    pub stage_id: String,
    pub label: String,
    pub status: StageStatus,
    pub completed_items: usize,
    pub failed_items: usize,
    pub total_items: usize,
    pub current_item: Option<String>,
    pub elapsed_secs: f64,
    pub eta_secs: Option<f64>,
    pub partial_note: Option<String>,
}

impl StageProgress {
    pub fn ratio(&self) -> f64 {
        if self.total_items == 0 {
            match self.status {
                StageStatus::Completed | StageStatus::Skipped => 1.0,
                _ => 0.0,
            }
        } else {
            (self.completed_items as f64 / self.total_items as f64).clamp(0.0, 1.0)
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointRecord {
    pub dataset: DatasetId,
    pub mode: RunMode,
    pub stage_id: String,
    pub item_key: String,
    pub status: StageStatus,
    pub started_at: Option<DateTime<Utc>>,
    pub finished_at: Option<DateTime<Utc>>,
    pub wall_seconds: Option<f64>,
    pub exit_code: Option<i32>,
    pub output_path: Option<String>,
    pub sha256: Option<String>,
    pub error_msg: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlotArtifact {
    pub dataset: DatasetId,
    pub id: String,
    pub title: String,
    pub caption: String,
    pub reference_png: Option<PathBuf>,
    pub reproduced_png: Option<PathBuf>,
    pub reference_pdf: Option<PathBuf>,
    pub reproduced_pdf: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolStatus {
    pub name: String,
    pub path: Option<PathBuf>,
    pub version: Option<String>,
    pub available: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnvInfo {
    pub hostname: String,
    pub arch: String,
    pub os_name: String,
    pub cpu_model: String,
    pub physical_cores: usize,
    pub logical_cores: usize,
    pub effective_cpu_quota: Option<usize>,
    pub total_ram_mb: u64,
    pub avail_ram_mb: u64,
    pub avail_disk_gb: f64,
    pub in_container: bool,
    pub symbolica_licensed: bool,
    pub has_cortex_x925_pmu: bool,
    pub pmu_device: Option<String>,
    pub perf_available: bool,
    pub term_name: String,
    pub colorterm: Option<String>,
    pub term_program: Option<String>,
    pub tools: Vec<ToolStatus>,
    pub repo_root: PathBuf,
    pub work_dir: PathBuf,
}

impl EnvInfo {
    pub fn find_tool(&self, name: &str) -> Option<&ToolStatus> {
        self.tools.iter().find(|t| t.name == name)
    }

    pub fn tool_path(&self, name: &str) -> Option<&PathBuf> {
        self.find_tool(name).and_then(|t| t.path.as_ref())
    }

    /// A 16-core x86-64 machine without a license, tools or counters.
    #[cfg(test)]
    pub fn for_tests() -> Self {
        Self {
            hostname: "test-host".to_string(),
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
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParallelConfig {
    pub sim_jobs: usize,
    pub analyzer_jobs: usize,
    pub rayon_threads: usize,
    pub parallel_hw_threads: Vec<usize>,
    pub run_mode: RunMode,
    pub keep_large_traces: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum GraphicsMode {
    #[default]
    Auto,
    Kitty,
    Sixel,
    Iterm2,
    Halfblocks,
    Braille,
    Ascii,
}

impl GraphicsMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Kitty => "kitty",
            Self::Sixel => "sixel",
            Self::Iterm2 => "iterm2",
            Self::Halfblocks => "halfblocks",
            Self::Braille => "braille",
            Self::Ascii => "ascii",
        }
    }

    pub const fn next_cycle(self) -> Self {
        match self {
            Self::Auto => Self::Kitty,
            Self::Kitty => Self::Sixel,
            Self::Sixel => Self::Iterm2,
            Self::Iterm2 => Self::Halfblocks,
            Self::Halfblocks => Self::Braille,
            Self::Braille => Self::Ascii,
            Self::Ascii => Self::Auto,
        }
    }
}

impl fmt::Display for GraphicsMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for GraphicsMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "kitty" => Ok(Self::Kitty),
            "sixel" => Ok(Self::Sixel),
            "iterm2" => Ok(Self::Iterm2),
            "halfblocks" | "halfblock" | "unicode" => Ok(Self::Halfblocks),
            "braille" => Ok(Self::Braille),
            "ascii" | "dumb" => Ok(Self::Ascii),
            other => Err(format!("unknown graphics mode `{other}`")),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TerminalCapabilities {
    pub term: String,
    pub terminfo_name: Option<String>,
    pub max_colors: u32,
    pub truecolor: bool,
    pub supports_unicode: bool,
    pub detected_mode: GraphicsMode,
    pub active_mode: GraphicsMode,
    pub font_size: (u16, u16),
    pub notes: String,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct CurvePoint {
    pub x: f64,
    pub y: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CurveSeries {
    pub name: String,
    pub points: Vec<CurvePoint>,
    pub dashed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DerivationStage {
    pub step_number: usize,
    pub title: String,
    pub summary: String,
    pub detail_text: String,
    pub table_headers: Vec<String>,
    pub table_rows: Vec<Vec<String>>,
    pub curve_series: Vec<CurveSeries>,
    pub elapsed_ms: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DerivationWalkthrough {
    pub kernel_name: String,
    pub kernel_path: PathBuf,
    pub infinite_repeat: bool,
    pub associativity: usize,
    pub block_size: usize,
    pub total_accesses: String,
    pub ri_sum_check: String,
    pub stages: Vec<DerivationStage>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LogLevel {
    Info,
    Warn,
    Error,
}

#[derive(Debug, Clone)]
pub enum WorkerEvent {
    RunStarted {
        dataset: DatasetId,
        mode: RunMode,
        stages: Vec<StageProgress>,
    },
    StageStarted {
        dataset: DatasetId,
        stage_id: String,
        total_items: usize,
    },
    ItemStarted {
        dataset: DatasetId,
        stage_id: String,
        item_key: String,
        completed: usize,
        total: usize,
    },
    ItemFinished {
        dataset: DatasetId,
        stage_id: String,
        item_key: String,
        ok: bool,
        wall_secs: f64,
        completed: usize,
        total: usize,
        eta_secs: Option<f64>,
        note: Option<String>,
    },
    StageFinished {
        dataset: DatasetId,
        stage_id: String,
        status: StageStatus,
        elapsed_secs: f64,
    },
    PlotUpdated {
        dataset: DatasetId,
        artifact: PlotArtifact,
    },
    LogLine {
        dataset: Option<DatasetId>,
        level: LogLevel,
        text: String,
    },
    DatasetFinished {
        dataset: DatasetId,
        ok: bool,
        summary: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatasetOverview {
    pub dataset: DatasetId,
    pub mode: RunMode,
    pub stages: Vec<StageProgress>,
    pub plots: Vec<PlotArtifact>,
}

impl DatasetOverview {
    pub fn overall_ratio(&self) -> f64 {
        if self.stages.is_empty() {
            return 0.0;
        }
        let sum: f64 = self.stages.iter().map(StageProgress::ratio).sum();
        (sum / self.stages.len() as f64).clamp(0.0, 1.0)
    }

    pub fn completed_items(&self) -> usize {
        self.stages.iter().map(|s| s.completed_items).sum()
    }

    pub fn total_items(&self) -> usize {
        self.stages.iter().map(|s| s.total_items).sum()
    }
}
