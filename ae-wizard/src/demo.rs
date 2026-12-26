//! Step-by-step explanation of one prediction, from the program text to the miss ratio.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context as _, Result, anyhow, bail, ensure};
use serde::Deserialize;

use crate::cancel::CancelHandle;
use crate::datasets::catalog::{self, BLOCK_BYTES};
use crate::datasets::curve::{
    eval_step_curve, regularized_incomplete_beta, smith_assoc_miss_ratio,
};
use crate::reference;
use crate::types::{CurvePoint, CurveSeries, DerivationStage, DerivationWalkthrough, EnvInfo};

/// Every array element counts as a double, as in the simulated C programs.
const ELEMENT_BYTES: usize = 8;

const MAX_BLOCK_ELEMENTS: usize = 4096;
const MAX_WAYS: usize = 1024;

/// Cache sizes in the table of the fully associative cache.
const CACHE_SIZES_KIB: &[usize] = &[4, 16, 32, 64, 256];

/// Numbers of sets in the table of the set-associative cache.
const SET_COUNTS: &[usize] = &[4, 8, 16, 32, 64, 128];

/// Ways of the set-associative example when the requested cache is fully associative.
const EXAMPLE_WAYS: usize = 4;

/// The tables of steps 2 and 3 combine reuse intervals with a smaller share of the accesses.
const MIN_INTERVAL_SHARE: f64 = 0.0001;
const MAX_INTERVAL_ROWS: usize = 12;
const MAX_PROGRAM_LINES: usize = 60;
const MAX_PLOT_POINTS: usize = 200;

/// Longest line of the command-line output.
const TEXT_WIDTH: usize = 80;

/// Metadata for a built-in demonstration kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DemoKernel {
    pub id: &'static str,
    pub label: &'static str,
    pub suite: &'static str,
    pub description: &'static str,
    pub rel_path: &'static str,
    /// Number of accesses in one run, as a product of the loop counts.
    pub access_count: &'static str,
    /// First accesses of a run, as array names and subscripts.
    pub first_accesses: &'static [(&'static str, &'static [usize])],
}

const DEMO_KERNELS: &[DemoKernel] = &[
    DemoKernel {
        id: "vector_outer_product",
        label: "Vector Outer Product (i,j->ij)",
        suite: "einsum",
        description: "C[i][j] = a[i] * b[j] for 64 x 64 elements. The smallest example, with four different reuse intervals. Start here.",
        rel_path: "new-data/kernels/einsum/vector_outer_product.mlir",
        access_count: "64 x 64 x 3",
        first_accesses: &[
            ("a", &[0]),
            ("b", &[0]),
            ("C", &[0, 0]),
            ("a", &[0]),
            ("b", &[1]),
            ("C", &[0, 1]),
            ("a", &[0]),
            ("b", &[2]),
            ("C", &[0, 2]),
        ],
    },
    DemoKernel {
        id: "mahalanobis_distance_pattern",
        label: "Mahalanobis Distance (i,ij,j->)",
        suite: "einsum",
        description: "Sum of x[i] * S[i][j] * y[j] for 64 x 64 elements. Every iteration uses the same scalar, but each matrix element only once.",
        rel_path: "new-data/kernels/einsum/mahalanobis_distance_pattern.mlir",
        access_count: "1 + 64 x 64 x 5",
        first_accesses: &[
            ("result", &[0]),
            ("x", &[0]),
            ("S_inv", &[0, 0]),
            ("y", &[0]),
            ("result", &[0]),
            ("result", &[0]),
            ("x", &[0]),
            ("S_inv", &[0, 1]),
            ("y", &[1]),
        ],
    },
    DemoKernel {
        id: "gemm",
        label: "GEMM (200x220x240)",
        suite: "polybench",
        description: "Matrix multiplication with 42 million accesses. The miss ratio falls in several steps when the cache grows.",
        rel_path: "analyzer/misc/polybench/const/const_gemm.mlir",
        access_count: "200 x (220 x 2 + 240 x 220 x 4)",
        first_accesses: &[
            ("C", &[0, 0]),
            ("C", &[0, 0]),
            ("C", &[0, 1]),
            ("C", &[0, 1]),
            ("C", &[0, 2]),
            ("C", &[0, 2]),
        ],
    },
    DemoKernel {
        id: "atax",
        label: "ATAX (390x410)",
        suite: "polybench",
        description: "Product of a transposed matrix, the matrix and a vector. The miss ratio falls from 6.3% to 1.6% between 4 KiB and 16 KiB.",
        rel_path: "analyzer/misc/polybench/const/const_atax.mlir",
        access_count: "390 x (1 + 410 x 4 + 410 x 4)",
        first_accesses: &[
            ("tmp", &[0]),
            ("tmp", &[0]),
            ("A", &[0, 0]),
            ("x", &[0]),
            ("tmp", &[0]),
            ("tmp", &[0]),
            ("A", &[0, 1]),
            ("x", &[1]),
            ("tmp", &[0]),
        ],
    },
    DemoKernel {
        id: "bicg",
        label: "BiCG (410x390)",
        suite: "polybench",
        description: "Two matrix-vector products in one loop. The miss ratio falls from 5.4% to 1.8% between 4 KiB and 16 KiB.",
        rel_path: "analyzer/misc/polybench/const/const_bicg.mlir",
        access_count: "410 x (1 + 390 x 7)",
        first_accesses: &[
            ("argQ", &[0]),
            ("argS", &[0]),
            ("argR", &[0]),
            ("argA", &[0, 0]),
            ("argS", &[0]),
            ("argQ", &[0]),
            ("argP", &[0]),
            ("argQ", &[0]),
            ("argS", &[1]),
        ],
    },
];

/// Returns the small kernels that the demo offers by name.
pub fn available_demo_kernels() -> &'static [DemoKernel] {
    DEMO_KERNELS
}

/// The part of the `analyzer --dump-steps` output that the explanation uses.
#[derive(Debug, Deserialize)]
struct StepDump {
    total_count: String,
    /// Working-set size in blocks and miss ratio, one pair for each reuse interval.
    mrc_points: Vec<(f64, f64)>,
    phase_timings_ms: Vec<(String, f64)>,
}

impl StepDump {
    /// Total time of the phases whose name contains one of `names`.
    fn elapsed_ms(&self, names: &[&str]) -> f64 {
        self.phase_timings_ms
            .iter()
            .filter(|(phase, _)| names.iter().any(|name| phase.contains(name)))
            .map(|(_, ms)| ms)
            .sum()
    }
}

/// RAII temp directory cleaned up automatically when the demo run exits.
struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn create(base: &Path) -> Result<Self> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir = base.join(format!("autolala-demo-{}-{nanos}", std::process::id()));
        std::fs::create_dir_all(&dir)
            .with_context(|| format!("failed to create demo temp dir {}", dir.display()))?;
        Ok(Self { path: dir })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// Resolves the `analyzer` binary from `EnvInfo`, repo `target/`, or `PATH`.
fn resolve_analyzer(env: &EnvInfo) -> Option<PathBuf> {
    let detected = env
        .find_tool("analyzer")
        .filter(|tool| tool.available)
        .and_then(|tool| tool.path.clone());
    let built = ["target/release/analyzer", "target/debug/analyzer"].map(|p| env.repo_root.join(p));
    let path_var = std::env::var_os("PATH").unwrap_or_default();
    let on_path = std::env::split_paths(&path_var).map(|dir| dir.join("analyzer"));
    detected.into_iter().chain(built).chain(on_path).find(|p| p.is_file())
}

/// A kernel file and what the repository knows about it.
struct Kernel {
    name: String,
    file: PathBuf,
    /// Location for messages, relative to the repository if the file is part of it.
    path: PathBuf,
    text: String,
    demo: Option<&'static DemoKernel>,
    /// `(suite, kernel)` of the authors' simulation data.
    reference: Option<(String, String)>,
}

impl Kernel {
    fn resolve(env: &EnvInfo, id: &str) -> Result<Self> {
        let id = id.trim();
        let short = id.to_ascii_lowercase();
        let short = short.strip_prefix("const_").unwrap_or(&short);
        let file = match DEMO_KERNELS.iter().find(|k| k.id == short) {
            Some(kernel) => {
                let file = env.repo_root.join(kernel.rel_path);
                ensure!(
                    file.is_file(),
                    "the file of kernel `{short}` is missing: {}\nStart autolala-ae in the \
                     repository, or give its location with --repo-root.",
                    file.display()
                );
                file
            }
            None => [PathBuf::from(id), env.repo_root.join(id)]
                .into_iter()
                .find(|file| file.is_file())
                .ok_or_else(|| {
                    let ids: Vec<&str> = DEMO_KERNELS.iter().map(|k| k.id).collect();
                    anyhow!(
                        "there is no kernel or file `{id}`\nUse one of these names, or the path \
                         of an MLIR file:\n  {}",
                        ids.join("\n  ")
                    )
                })?,
        };

        let path = file.strip_prefix(&env.repo_root).unwrap_or(&file).to_path_buf();
        let bytes =
            std::fs::read(&file).with_context(|| format!("cannot read {}", path.display()))?;
        let text = String::from_utf8(bytes).map_err(|_| {
            anyhow!("not a text file: {}\nThe demo needs an MLIR file.", path.display())
        })?;

        let same_file = |other: PathBuf| match (file.canonicalize(), other.canonicalize()) {
            (Ok(a), Ok(b)) => a == b,
            _ => false,
        };
        let demo = DEMO_KERNELS.iter().find(|k| same_file(env.repo_root.join(k.rel_path)));
        let reference = catalog::all_accuracy_kernels().into_iter().find(|(suite, kernel)| {
            same_file(catalog::kernel_mlir_path(&env.repo_root, suite, kernel))
        });
        let name = match &reference {
            Some((_, kernel)) => kernel.clone(),
            None => file.file_stem().unwrap_or_default().to_string_lossy().into_owned(),
        };
        Ok(Self { name, file, path, text, demo, reference })
    }
}

/// Names of the operations in an MLIR text that have operands. Attributes have dotted names too,
/// but a separator follows them.
fn operations(text: &str) -> Vec<&str> {
    let is_name = |c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '$' | '-');
    let mut names = Vec::new();
    let mut rest = text;
    while let Some(first) = rest.chars().next() {
        let (token, tail) = if rest.starts_with("//") {
            rest.split_at(rest.find('\n').unwrap_or(rest.len()))
        } else if first == '"' {
            let end = rest[1..].find('"').map_or(rest.len(), |i| i + 2);
            rest.split_at(end)
        } else if matches!(first, '%' | '@' | '#' | '!') || is_name(first) {
            let end = rest[1..].find(|c| !is_name(c)).map_or(rest.len(), |i| i + 1);
            rest.split_at(end)
        } else {
            rest.split_at(first.len_utf8())
        };
        rest = tail;
        let next = tail.trim_start().chars().next();
        // The generic form of an operation is a quoted name in front of its operand list.
        let quoted = token.strip_prefix('"').and_then(|t| t.strip_suffix('"'));
        match quoted {
            Some(name) if next == Some('(') => names.push(name),
            Some(_) => {}
            None if token == "call" && next == Some('@') => names.push("func.call"),
            None => {
                let named = first.is_ascii_alphabetic() && token.contains('.');
                if named && next.is_some_and(|c| !"},=>)]:".contains(c)) {
                    names.push(token);
                }
            }
        }
    }
    names
}

/// Rejects programs that the analyzer accepts but does not model completely: it skips each
/// operation that is not an affine loop, condition, load or store.
fn check_program(text: &str) -> Result<()> {
    ensure!(!text.trim().is_empty(), "the file is empty");
    let operations = operations(text);

    let mut unsupported: Vec<&str> = operations
        .iter()
        .copied()
        .filter(|name| {
            !matches!(
                name.split_once('.'),
                Some(("arith" | "math", _))
                    | Some(("affine", "for" | "if" | "load" | "store" | "yield"))
                    | Some(("func", "func" | "return"))
                    | Some(("memref", "alloc" | "alloca" | "dealloc" | "dim" | "global" | "get_global"))
                    | Some(("builtin", "module"))
            )
        })
        .collect();
    unsupported.sort_unstable();
    unsupported.dedup();
    ensure!(
        unsupported.is_empty(),
        "the analysis cannot follow these operations of the program:\n  {}\nIt covers \
         affine.for, affine.if, affine.load and affine.store. It would\nskip the other \
         operations, and the result would be wrong.",
        unsupported.join("\n  ")
    );

    let functions = operations.iter().filter(|name| **name == "func.func").count();
    ensure!(functions > 0, "the file has no func.func. The demo needs an MLIR file.");
    ensure!(
        functions == 1,
        "the file has {functions} functions, but the demo analyzes only one.\nPut the kernel in \
         a file of its own."
    );
    ensure!(
        operations.iter().any(|name| matches!(*name, "affine.load" | "affine.store")),
        "the program has no affine.load and no affine.store"
    );
    Ok(())
}

/// The message in the output of a failed analyzer, without time stamps, frames and backtrace hints.
fn analyzer_message(output: &str) -> String {
    let is_frame = |c: char| c.is_whitespace() || ('\u{2500}'..='\u{257f}').contains(&c);
    let message = output
        .lines()
        .filter(|line| !line.contains("Backtrace is disabled"))
        .map(|line| line.split_once("ERROR analyzer:").map_or(line, |(_, message)| message))
        .map(|line| line.trim_matches(is_frame))
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>()
        .join("\n");
    // The error report of the command line indents each line.
    wrap(&message, TEXT_WIDTH - 8).trim_end().to_string()
}

/// All accesses with one reuse interval, and the model at a window of the same length.
#[derive(Debug, Clone, PartialEq)]
struct Interval {
    length: u64,
    accesses: u64,
    /// Share of the accesses with a longer reuse interval: `m(length)`.
    longer: f64,
    /// Average working-set size of a window of this length: `s(length)`.
    blocks: f64,
}

/// The numbers of one derivation.
#[derive(Debug)]
struct Derivation {
    repeated: bool,
    block_elements: usize,
    accesses: f64,
    /// Sorted by length. The first entry is the empty window.
    intervals: Vec<Interval>,
    /// Number of different blocks that the program uses.
    footprint: f64,
}

impl Derivation {
    fn new(dump: &StepDump, repeated: bool, block_elements: usize) -> Result<Self> {
        let accesses: f64 = match dump.total_count.trim().parse() {
            Ok(accesses) if !dump.mrc_points.is_empty() => accesses,
            _ => bail!(
                "a loop bound or a subscript depends on a value that is not a loop\nvariable, for \
                 example on a function argument. The demo needs a number for\neach loop bound."
            ),
        };

        // Between two points of the curve the working set grows by the miss ratio per access.
        // This gives the distance of the points in accesses.
        let mut intervals = vec![Interval { length: 0, accesses: 0, longer: 1.0, blocks: 0.0 }];
        for &(blocks, longer) in &dump.mrc_points {
            let last = &intervals[intervals.len() - 1];
            let count = ((last.longer - longer) * accesses).round();
            if count > 0.0 {
                let growth = (blocks - last.blocks) / last.longer;
                let is_longest = (longer * accesses).round() == 0.0;
                intervals.push(Interval {
                    length: last.length + growth.round() as u64,
                    accesses: count as u64,
                    longer: if is_longest { 0.0 } else { longer },
                    blocks,
                });
            }
        }

        let last = &intervals[intervals.len() - 1];
        let footprint = if repeated { last.blocks } else { (last.longer * accesses).round() };
        Ok(Self { repeated, block_elements, accesses, intervals, footprint })
    }

    fn block_bytes(&self) -> usize {
        self.block_elements * ELEMENT_BYTES
    }

    fn kib(&self, blocks: f64) -> f64 {
        blocks * self.block_bytes() as f64 / 1024.0
    }

    /// Miss ratio of one run in a cache that holds the complete footprint.
    fn floor(&self) -> f64 {
        self.footprint / self.accesses
    }

    /// A run that starts with an empty cache misses at least once for each block.
    fn one_run(&self, miss_ratio: f64) -> f64 {
        miss_ratio.max(self.floor())
    }

    /// The longest window whose working set fits in a cache of `blocks` blocks.
    fn window_in(&self, blocks: f64) -> usize {
        self.intervals.partition_point(|i| i.blocks <= blocks) - 1
    }

    fn curve(&self) -> (Vec<f64>, Vec<f64>) {
        self.intervals.iter().map(|i| (i.blocks, i.longer)).unzip()
    }

    fn fully_associative(&self, blocks: f64) -> f64 {
        let (sizes, ratios) = self.curve();
        eval_step_curve(&sizes, &ratios, blocks)
    }

    fn set_associative(&self, ways: usize, sets: usize) -> f64 {
        let (sizes, ratios) = self.curve();
        // Smith's formula covers the reuses. A first use without a reuse interval always misses.
        let never_reused = if sets > 1 { ratios[ratios.len() - 1] } else { 0.0 };
        smith_assoc_miss_ratio(&sizes, &ratios, ways, sets) + never_reused
    }

    /// Counting errors normally show up as a footprint with a fraction.
    fn footprint_is_whole(&self) -> bool {
        (self.footprint - self.footprint.round()).abs() < 1e-3
    }

    /// Probability that a reuse with `blocks` different blocks in between misses in a cache with
    /// sets: at least `ways` of these blocks are in the set of the reused block.
    fn conflict_probability(blocks: f64, ways: usize, sets: usize) -> f64 {
        let ways = ways as f64;
        if blocks <= ways - 1.0 {
            return 0.0;
        }
        1.0 - regularized_incomplete_beta(blocks - ways + 1.0, ways, 1.0 - 1.0 / sets as f64)
    }

    /// The most frequent intervals and the longest one, sorted by length.
    fn frequent_intervals(&self) -> Vec<&Interval> {
        let Some((longest, others)) = self.intervals[1..].split_last() else {
            return Vec::new();
        };
        let mut rows: Vec<&Interval> = others
            .iter()
            .filter(|i| i.accesses as f64 >= MIN_INTERVAL_SHARE * self.accesses)
            .collect();
        rows.sort_by_key(|i| (std::cmp::Reverse(i.accesses), i.length));
        rows.truncate(MAX_INTERVAL_ROWS - 1);
        rows.push(longest);
        rows.sort_by_key(|i| i.length);
        rows
    }
}

/// Runs the analyzer on `kernel_id` and explains the result in five steps.
pub fn run_derivation_demo(
    env: &EnvInfo,
    kernel_id: &str,
    infinite_repeat: bool,
    associativity: usize,
    block_size: usize,
) -> Result<DerivationWalkthrough> {
    let cancel = CancelHandle::new();
    run_derivation_demo_cancellable(env, kernel_id, infinite_repeat, associativity, block_size, &cancel)
}

/// Variant of [`run_derivation_demo`] that stops the analyzer when `cancel` is triggered.
pub fn run_derivation_demo_cancellable(
    env: &EnvInfo,
    kernel_id: &str,
    infinite_repeat: bool,
    associativity: usize,
    block_size: usize,
    cancel: &CancelHandle,
) -> Result<DerivationWalkthrough> {
    ensure!(
        (1..=MAX_BLOCK_ELEMENTS).contains(&block_size),
        "the block size must be between 1 and {MAX_BLOCK_ELEMENTS} elements, not {block_size}"
    );
    ensure!(
        (1..=MAX_WAYS).contains(&associativity),
        "the associativity must be between 1 (fully associative) and {MAX_WAYS},\nnot \
         {associativity}"
    );
    let kernel = Kernel::resolve(env, kernel_id)?;
    check_program(&kernel.text)
        .with_context(|| format!("cannot analyze {}", kernel.path.display()))?;
    let dump = run_analyzer(env, &kernel, infinite_repeat, block_size, cancel)?;
    let derivation = Derivation::new(&dump, infinite_repeat, block_size)
        .with_context(|| format!("cannot analyze {}", kernel.path.display()))?;
    Ok(build_walkthrough(&kernel, &dump, &derivation, associativity))
}

fn run_analyzer(
    env: &EnvInfo,
    kernel: &Kernel,
    infinite_repeat: bool,
    block_size: usize,
    cancel: &CancelHandle,
) -> Result<StepDump> {
    let analyzer = resolve_analyzer(env).ok_or_else(|| {
        anyhow!(
            "the program `analyzer` is missing\nBuild it with `cargo build --release -p analyzer`."
        )
    })?;
    let tmp_root = if env.work_dir.as_os_str().is_empty() {
        std::env::temp_dir()
    } else {
        env.work_dir.clone()
    };
    let tmp = TempDirGuard::create(&tmp_root)?;
    let steps = tmp.path().join("steps.json");

    let mut cmd = Command::new(&analyzer);
    cmd.env("SYMBOLICA_HIDE_BANNER", "1")
        .env("NO_COLOR", "1")
        .arg("-i")
        .arg(&kernel.file)
        .arg("--dump-steps")
        .arg(&steps)
        .arg("barvinok")
        .arg("--block-size")
        .arg(block_size.to_string());
    if infinite_repeat {
        cmd.arg("--infinite-repeat");
    }

    let output = cancel.run_output(&mut cmd, &format!("demo analyzer {}", kernel.name))?;
    if !output.status.success() {
        bail!(
            "the analyzer failed on {}\n{}",
            kernel.path.display(),
            analyzer_message(&format!(
                "{}\n{}",
                String::from_utf8_lossy(&output.stderr),
                String::from_utf8_lossy(&output.stdout)
            ))
        );
    }
    let json = std::fs::read_to_string(&steps)
        .with_context(|| format!("the analyzer did not write {}", steps.display()))?;
    serde_json::from_str(&json).context("cannot read the output of `analyzer --dump-steps`")
}

/// `12288` as `12,288`.
fn grouped(value: f64) -> String {
    let digits = format!("{value:.0}");
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, digit) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(digit);
    }
    out
}

/// Two decimals, with grouped thousands.
fn decimal(value: f64) -> String {
    let text = format!("{value:.2}");
    let (whole, fraction) = text.split_at(text.len() - 3);
    format!("{}{fraction}", grouped(whole.parse().unwrap_or(value.trunc())))
}

fn percent(ratio: f64) -> String {
    if ratio > 0.0 && ratio < 0.00005 {
        "<0.01%".to_string()
    } else {
        format!("{:.2}%", ratio * 100.0)
    }
}

/// Difference of two ratios in percentage points.
fn points(difference: f64) -> String {
    let text = format!("{:+.2}", difference * 100.0);
    let text = if text == "-0.00" { "+0.00" } else { &text };
    format!("{text} pp")
}

fn plural(count: usize, noun: &str) -> String {
    format!("{} {noun}{}", grouped(count as f64), if count == 1 { "" } else { "s" })
}

fn milliseconds(ms: f64) -> String {
    if ms < 0.01 { "<0.01 ms".to_string() } else { format!("{ms:.2} ms") }
}

fn strings<const N: usize>(cells: [&str; N]) -> Vec<String> {
    cells.map(str::to_string).to_vec()
}

fn downsample_points(points: Vec<CurvePoint>, max_pts: usize) -> Vec<CurvePoint> {
    if points.len() <= max_pts || max_pts < 2 {
        return points;
    }
    let last = points.len() - 1;
    (0..max_pts).map(|i| points[(i * last) / (max_pts - 1)]).collect()
}

/// Predicted miss ratio of one run as a step curve over the cache size in KiB.
fn fully_associative_series(d: &Derivation) -> CurveSeries {
    let mut points: Vec<CurvePoint> = Vec::with_capacity(d.intervals.len() * 2 + 1);
    for interval in &d.intervals {
        let x = d.kib(interval.blocks);
        if let Some(previous) = points.last().copied() {
            points.push(CurvePoint { x, y: previous.y });
        }
        points.push(CurvePoint { x, y: d.one_run(interval.longer) });
    }
    let end = d.kib(d.footprint) * 1.15;
    points.push(CurvePoint { x: end, y: d.floor() });
    CurveSeries {
        name: "Predicted, fully associative".to_string(),
        points: downsample_points(points, MAX_PLOT_POINTS),
        dashed: false,
    }
}

/// Predicted miss ratio of one run for caches with 1, 2, 4, ... sets.
fn set_associative_series(d: &Derivation, ways: usize) -> CurveSeries {
    let points = std::iter::successors(Some(1_usize), |sets| sets.checked_mul(2))
        .take_while(|sets| (sets * ways) as f64 <= 4.0 * d.footprint.max(ways as f64))
        .map(|sets| CurvePoint {
            x: d.kib((sets * ways) as f64),
            y: d.one_run(d.set_associative(ways, sets)),
        })
        .collect();
    CurveSeries { name: format!("Predicted, {ways}-way"), points, dashed: false }
}

fn cachegrind_series(reference: (&str, &str), max_kib: f64) -> CurveSeries {
    let points = reference::accuracy_points()
        .iter()
        .filter(|p| (p.suite.as_str(), p.kernel.as_str()) == reference && p.simulator == "cachegrind")
        .map(|p| CurvePoint { x: p.cache_bytes as f64 / 1024.0, y: p.simulated })
        .filter(|point| point.x <= max_kib)
        .collect();
    CurveSeries { name: "Simulated with Cachegrind".to_string(), points, dashed: true }
}

fn build_walkthrough(
    kernel: &Kernel,
    dump: &StepDump,
    d: &Derivation,
    associativity: usize,
) -> DerivationWalkthrough {
    // The simulations use 64-byte blocks.
    let reference = kernel
        .reference
        .as_ref()
        .filter(|_| d.block_bytes() as u64 == BLOCK_BYTES)
        .map(|(suite, name)| (suite.as_str(), name.as_str()));
    let ri_sum_check = match (d.repeated, d.footprint_is_whole()) {
        (true, true) => format!("passed (footprint of {} blocks)", grouped(d.footprint)),
        (true, false) => format!("failed (footprint of {} blocks)", decimal(d.footprint)),
        (false, _) => "only for repeated runs".to_string(),
    };
    DerivationWalkthrough {
        kernel_name: kernel.name.clone(),
        kernel_path: kernel.path.clone(),
        infinite_repeat: d.repeated,
        associativity,
        block_size: d.block_elements,
        total_accesses: grouped(d.accesses),
        ri_sum_check,
        stages: vec![
            trace_stage(kernel, dump, d),
            reuse_stage(kernel, dump, d),
            working_set_stage(dump, d),
            fully_associative_stage(d, reference),
            set_associative_stage(d, associativity, reference),
        ],
    }
}

fn trace_stage(kernel: &Kernel, dump: &StepDump, d: &Derivation) -> DerivationStage {
    let accesses = grouped(d.accesses);
    let mut program = String::new();
    let lines = kernel.text.trim_end().lines().count();
    for line in kernel.text.lines().take(lines.min(MAX_PROGRAM_LINES)) {
        let _ = writeln!(program, "{}", line.trim_end().replace('\t', "  "));
    }
    if lines > MAX_PROGRAM_LINES {
        let _ = writeln!(program, "... ({} more lines)", lines - MAX_PROGRAM_LINES);
    }
    let count = match kernel.demo {
        Some(demo) => format!("{} = {accesses}", demo.access_count),
        None => accesses.clone(),
    };

    let detail_text = [
        "A cache keeps recently used data near the processor. If an access finds its data in the \
         cache, it is a hit. If not, it is a miss, and the data comes from slower memory. The \
         miss ratio is the number of misses divided by the number of accesses. This demo \
         calculates the miss ratio from the text of a program. It does not run the program."
            .to_string(),
        format!("This is the program:\n\n{}", program.trim_end()),
        format!(
            "Each affine.load reads one array element, and each affine.store writes one. The \
             list of these accesses, in the order of execution, is the memory access trace. One \
             run of this program makes {count} accesses."
        ),
        format!(
            "A cache does not load single elements. It loads blocks of neighboring elements. \
             Here a block has {} = {}. The demo counts {ELEMENT_BYTES} bytes for each element, \
             and each row of an array starts a new block. If two accesses go to the same block, \
             the second one can be a hit, even if it reads a different element.",
            plural(d.block_elements, "element"),
            plural(d.block_bytes(), "byte"),
        ),
        "When is it a hit? That depends on what the program did since the first of the two \
         accesses. The next step measures this time."
            .to_string(),
    ]
    .join("\n\n");

    DerivationStage {
        step_number: 1,
        title: "The program and its memory accesses".to_string(),
        summary: format!(
            "One run of the program makes {accesses} memory accesses. Their order decides how \
             many of them miss the cache."
        ),
        detail_text,
        table_headers: Vec::new(),
        table_rows: Vec::new(),
        curve_series: Vec::new(),
        elapsed_ms: Some(dump.elapsed_ms(&["MLIR"])),
    }
}

/// The first accesses of a built-in kernel with their reuse intervals, and an explanation of the
/// first reuse.
fn first_accesses(demo: &DemoKernel, block_elements: usize) -> String {
    let element = |(array, index): (&str, &[usize])| {
        index.iter().fold(array.to_string(), |name, i| format!("{name}[{i}]"))
    };
    let block = |(array, index): (&str, &[usize])| {
        let Some((column, rows)) = index.split_last() else {
            return array.to_string();
        };
        let first = column / block_elements * block_elements;
        let row = element((array, rows));
        match block_elements {
            1 => format!("{row}[{first}]"),
            _ => format!("{row}[{first}..{}]", first + block_elements - 1),
        }
    };

    let mut text = String::from("  time  element       block              reuse interval");
    let mut reuses = Vec::new();
    for (i, &access) in demo.first_accesses.iter().enumerate() {
        let previous = (0..i).rfind(|&j| block(demo.first_accesses[j]) == block(access));
        let interval = match previous {
            Some(j) => format!("{} - {} = {}", i + 1, j + 1, i - j),
            None => "first use of the block".to_string(),
        };
        let _ = write!(
            text,
            "\n  {:>4}  {:<12}  {:<17}  {interval}",
            i + 1,
            element(access),
            block(access)
        );
        reuses.extend(previous.map(|j| (j, i)));
    }

    if let Some(&(j, i)) = reuses.first() {
        let _ = write!(
            text,
            "\n\nAccess {} uses the same block as access {}. Its reuse interval is {}.",
            i + 1,
            j + 1,
            i - j
        );
    }
    let neighbor = reuses.iter().find(|&&(j, i)| demo.first_accesses[j] != demo.first_accesses[i]);
    if let Some(&(j, i)) = neighbor {
        let _ = write!(
            text,
            " Access {} goes to {}, which no earlier access used. But this element is in the \
             same block as {}, so the access is a reuse too.",
            i + 1,
            element(demo.first_accesses[i]),
            element(demo.first_accesses[j])
        );
    }
    text
}

fn reuse_stage(kernel: &Kernel, dump: &StepDump, d: &Derivation) -> DerivationStage {
    let rows = d.frequent_intervals();
    let all = d.intervals.len() - 1;
    let mut table_rows: Vec<Vec<String>> = rows
        .iter()
        .map(|i| {
            let accesses = i.accesses as f64;
            vec![grouped(i.length as f64), grouped(accesses), percent(accesses / d.accesses)]
        })
        .collect();
    let mut add_row = |name: String, accesses: f64| {
        table_rows.push(vec![name, grouped(accesses), percent(accesses / d.accesses)]);
    };
    if all > rows.len() {
        let total: u64 = d.intervals.iter().map(|i| i.accesses).sum();
        let shown: u64 = rows.iter().map(|i| i.accesses).sum();
        add_row(plural(all - rows.len(), "other"), (total - shown) as f64);
    }
    if !d.repeated {
        add_row("first use".to_string(), d.footprint);
    }
    add_row("all".to_string(), d.accesses);

    let mut paragraphs = vec![
        "The time is counted in accesses. Example: in the trace x y x, the second access to x \
         comes 2 accesses after the first one. Its reuse interval is 2."
            .to_string(),
    ];
    if let Some(demo) = kernel.demo {
        paragraphs.push(format!(
            "The trace of this program starts as follows:\n\n{}",
            first_accesses(demo, d.block_elements)
        ));
    }
    paragraphs.push(if d.repeated {
        "In a single run, the first use of a block has no previous access. For these accesses \
         the analysis assumes that the program runs again and again. Then the previous access is \
         in the run before, and every access has a reuse interval. Step 4 corrects the result \
         for a single run."
            .to_string()
    } else {
        "The first use of a block has no previous access, so it has no reuse interval. The table \
         has a separate row for these accesses."
            .to_string()
    });
    paragraphs.push(
        "An access is a hit only if its block stays in the cache during the complete reuse \
         interval. A short interval is good: the program does not use much other data in that \
         time. Step 3 calculates how much."
            .to_string(),
    );
    paragraphs.push(
        "The table below counts the accesses of one run by their reuse interval. The analyzer \
         does not make the trace to get these numbers. It describes the loops with inequalities, \
         derives formulas for the reuse intervals, and counts with these formulas how many \
         accesses have each interval."
            .to_string(),
    );
    if all > rows.len() {
        paragraphs.push(format!(
            "The program has {all} different reuse intervals. The tables of steps 2 and 3 show \
             the longest one and the {} that occur most often.",
            rows.len() - 1
        ));
    }

    DerivationStage {
        step_number: 2,
        title: "Reuse intervals".to_string(),
        summary: "The reuse interval of an access is the time since the previous access to the \
                  same block."
            .to_string(),
        detail_text: paragraphs.join("\n\n"),
        table_headers: strings(["Reuse interval", "Accesses", "Share"]),
        table_rows,
        curve_series: Vec::new(),
        elapsed_ms: Some(dump.elapsed_ms(&["ISL", "Barvinok"])),
    }
}

fn working_set_stage(dump: &StepDump, d: &Derivation) -> DerivationStage {
    let footprint = format!(
        "{} = {} KiB",
        plural(d.footprint.round() as usize, "block"),
        decimal(d.kib(d.footprint))
    );
    let mut paragraphs = vec![
        "Take a window: x accesses that follow one another in the trace. The number of different \
         blocks in the window is its working-set size. s(x) is the average working-set size of \
         all windows with x accesses."
            .to_string(),
        "The reuse intervals of step 2 are sufficient to calculate s(x). An empty window has no \
         blocks, so s(0) = 0. Now add the next access to a window of x accesses. If the reuse \
         interval of this access is x or less, its block is already in the window. If the \
         interval is longer than x, the access adds a new block. Let m(x) be the share of the \
         accesses with an interval longer than x. Then the window gets m(x) new blocks on \
         average:"
            .to_string(),
        "    s(x + 1) = s(x) + m(x)".to_string(),
        "This makes m(x) the slope of s(x): the number of new blocks for each additional access."
            .to_string(),
    ];

    if let [_, first, second, ..] = d.intervals.as_slice() {
        let start = match first.length {
            1 => "A window with one access always has one block: s(1) = 1.".to_string(),
            n => format!(
                "In this program no interval is shorter than {}. Thus the first {} accesses of a \
                 window always use different blocks: s({}) = {}.",
                grouped(n as f64),
                grouped(n as f64),
                grouped(n as f64),
                grouped(first.blocks)
            ),
        };
        paragraphs.push(format!(
            "{start} The share of the accesses with an interval longer than {} is {}. No access \
             has an interval between {} and {}, so the slope stays the same there: s({}) = {} + \
             ({} - {}) x {:.6} = {}. The other rows of the table follow in the same way.",
            grouped(first.length as f64),
            percent(first.longer),
            grouped(first.length as f64),
            grouped(second.length as f64),
            grouped(second.length as f64),
            grouped(first.blocks),
            grouped(second.length as f64),
            grouped(first.length as f64),
            first.longer,
            decimal(second.blocks),
        ));
    }

    let longest = grouped(d.intervals[d.intervals.len() - 1].length as f64);
    if d.repeated {
        paragraphs.push(format!(
            "No interval is longer than {longest}, so the slope is 0 there and s(x) stops \
             growing. The window now has all the blocks of the program: {footprint}. This is the \
             footprint of the program."
        ));
        paragraphs.push(if d.footprint_is_whole() {
            format!(
                "Check: the footprint must be a whole number. A wrong count in step 2 would \
                 normally give a fraction here. The result is {}.",
                decimal(d.footprint)
            )
        } else {
            format!(
                "Warning: the footprint must be a whole number, but the result is {}. The counts \
                 of step 2 are not exact for this program.",
                decimal(d.footprint)
            )
        });
    } else {
        paragraphs.push(format!(
            "After x = {longest} the slope does not become 0. It stays at {}, the share of the \
             first uses, because a first use always adds a new block. There is one first use for \
             each block, so the program has {footprint}. This is the footprint of the program.",
            percent(d.floor())
        ));
    }

    let table_rows = std::iter::once(&d.intervals[0])
        .chain(d.frequent_intervals())
        .map(|i| {
            vec![
                grouped(i.length as f64),
                percent(i.longer),
                decimal(i.blocks),
                decimal(d.kib(i.blocks)),
            ]
        })
        .collect();

    DerivationStage {
        step_number: 3,
        title: "The working-set size".to_string(),
        summary: "The working-set size s(x) tells how many different blocks the program uses in \
                  x accesses, on average."
            .to_string(),
        detail_text: paragraphs.join("\n\n"),
        table_headers: strings(["x (accesses)", "m(x)", "s(x) in blocks", "s(x) in KiB"]),
        table_rows,
        curve_series: Vec::new(),
        elapsed_ms: Some(dump.elapsed_ms(&["Denning"])),
    }
}

/// Explains with the numbers of step 3 how a cache of `kib` KiB gets its miss ratio.
fn cache_size_example(d: &Derivation, kib: usize) -> String {
    let capacity = (kib * 1024 / d.block_bytes()) as f64;
    let window = d.window_in(capacity);
    let inside = &d.intervals[window];
    let room = format!("Example: a cache of {kib} KiB has room for {} blocks.", grouped(capacity));
    match d.intervals.get(window + 1) {
        Some(outside) => format!(
            "{room} The working set has {} blocks at x = {} and {} blocks at x = {}. It reaches \
             {} blocks between these two points, where m(x) is {}. This is the predicted miss \
             ratio.",
            decimal(inside.blocks),
            grouped(inside.length as f64),
            decimal(outside.blocks),
            grouped(outside.length as f64),
            grouped(capacity),
            percent(inside.longer),
        ),
        None => format!(
            "{room} This is more than the working set at the longest reuse interval, {} blocks. \
             After that point m(x) is {}. This is the predicted miss ratio.",
            decimal(inside.blocks),
            percent(inside.longer),
        ),
    }
}

fn fully_associative_stage(d: &Derivation, reference: Option<(&str, &str)>) -> DerivationStage {
    let sizes: Vec<usize> =
        CACHE_SIZES_KIB.iter().copied().filter(|kib| kib * 1024 >= d.block_bytes()).collect();
    let floor = format!(
        "{} / {} = {}",
        grouped(d.footprint),
        grouped(d.accesses),
        percent(d.floor())
    );

    let mut paragraphs = vec![
        "This step looks at a fully associative cache, where a block can be at any place. When \
         the cache is full, it removes the block that was not used for the longest time (LRU, \
         least recently used). Such a cache always holds the blocks that the program used last."
            .to_string(),
        "How long does a block stay in the cache? A window of x accesses uses s(x) different \
         blocks on average. Thus a cache with room for s(x) blocks keeps a block for about x \
         accesses after its last use. An access with a reuse interval of x or less is a hit. An \
         access with a longer interval is a miss. The share of these accesses is m(x), the slope \
         of step 3:"
            .to_string(),
        "    miss ratio of a cache with s(x) blocks = m(x)".to_string(),
        "So the table of step 3 already contains the answer: s(x) is the cache size, and m(x) is \
         the miss ratio."
            .to_string(),
        cache_size_example(d, sizes[0]),
    ];
    if d.repeated {
        paragraphs.push(format!(
            "This is the value for a program that runs again and again (column \"Repeated\"). A \
             single run starts with an empty cache. The first use of each block is then a miss \
             for every cache size (a cold miss). This gives a miss ratio of at least {floor}. \
             The column \"One run\" is the larger one of the two values. It can be slightly too \
             low, because some of these first uses are hits in the repeated program."
        ));
    } else {
        paragraphs.push(format!(
            "The first use of each block is a miss for every cache size (a cold miss). Thus the \
             miss ratio is never below {floor}."
        ));
    }
    paragraphs.push(
        "This prediction is an approximation: s(x) is an average, and a real window can have \
         more or fewer blocks. The error is largest for cache sizes near a step of the curve, \
         and for programs with several loops that use different amounts of data."
            .to_string(),
    );
    paragraphs.push(if reference.is_some() {
        "The column \"Cachegrind\" shows a simulation by the authors. The simulator Cachegrind \
         follows each access of one run. The last column is the prediction for one run minus the \
         simulation, in percentage points (pp)."
            .to_string()
    } else {
        "There is no simulation to compare with. The authors simulated the kernels of the paper \
         with blocks of 64 bytes."
            .to_string()
    });

    let mut table_headers = strings(["Cache", "Blocks"]);
    if d.repeated {
        table_headers.push("Repeated".to_string());
    }
    table_headers.push("One run".to_string());
    if reference.is_some() {
        table_headers.extend(strings(["Cachegrind", "Difference"]));
    }
    let table_rows = sizes
        .iter()
        .map(|kib| {
            let bytes = kib * 1024;
            let capacity = (bytes / d.block_bytes()) as f64;
            let ratio = d.fully_associative(capacity);
            let mut row = vec![format!("{kib} KiB"), grouped(capacity)];
            if d.repeated {
                row.push(percent(ratio));
            }
            row.push(percent(d.one_run(ratio)));
            if let Some((suite, name)) = reference {
                let key = (suite, name, "cachegrind", bytes as u64);
                let simulated = reference::accuracy_index().get(&key).map(|p| p.simulated);
                row.extend(comparison(d.one_run(ratio), simulated));
            }
            row
        })
        .collect();

    let mut curve_series = vec![fully_associative_series(d)];
    if let Some(reference) = reference {
        curve_series.push(cachegrind_series(reference, (d.kib(d.footprint) * 1.25).max(256.0)));
    }
    DerivationStage {
        step_number: 4,
        title: "The miss ratio of a fully associative cache".to_string(),
        summary: "A cache with room for s(x) blocks keeps a block for about x accesses. Accesses \
                  with a longer reuse interval are misses."
            .to_string(),
        detail_text: paragraphs.join("\n\n"),
        table_headers,
        table_rows,
        curve_series,
        elapsed_ms: None,
    }
}

/// Table cells for a simulated value and its distance from the prediction.
fn comparison(predicted: f64, simulated: Option<f64>) -> [String; 2] {
    match simulated {
        Some(simulated) => [percent(simulated), points(predicted - simulated)],
        None => ["-".to_string(), "-".to_string()],
    }
}

/// Explains the hit probability with the reuse interval that gets the most additional misses.
fn set_example(d: &Derivation, ways: usize) -> Option<String> {
    let (sets, interval, probability) = SET_COUNTS
        .iter()
        .flat_map(|&sets| {
            let fitting = d.window_in((sets * ways) as f64);
            d.intervals[..=fitting].iter().map(move |interval| {
                (sets, interval, Derivation::conflict_probability(interval.blocks, ways, sets))
            })
        })
        .max_by(|(_, a, p), (_, b, q)| {
            (a.accesses as f64 * p).total_cmp(&(b.accesses as f64 * q))
        })?;
    if probability < 0.0001 {
        return None;
    }
    let capacity = (sets * ways) as f64;
    Some(format!(
        "Example: a {ways}-way cache with {sets} sets has room for {} blocks ({} KiB). For the \
         reuse interval {}, d is {}. On average, {} / {sets} = {} of these blocks go to the same \
         set. With a probability of {}, {ways} or more do so, and the access is a miss. In a \
         fully associative cache of the same size it is a hit.",
        grouped(capacity),
        decimal(d.kib(capacity)),
        grouped(interval.length as f64),
        decimal(interval.blocks),
        decimal(interval.blocks),
        decimal(interval.blocks / sets as f64),
        percent(probability),
    ))
}

fn set_associative_stage(
    d: &Derivation,
    associativity: usize,
    reference: Option<(&str, &str)>,
) -> DerivationStage {
    let ways = if associativity > 1 { associativity } else { EXAMPLE_WAYS };
    // The simulations do not cover all associativities.
    let simulated = |sets: usize| {
        let (suite, name) = reference?;
        reference::assoc_index().get(&(suite, name, ways, sets)).map(|p| p.simulated)
    };
    let has_reference = SET_COUNTS.iter().any(|&sets| simulated(sets).is_some());
    // `(sets, fully associative, set-associative)` for caches of the same size.
    let predictions: Vec<(usize, f64, f64)> = SET_COUNTS
        .iter()
        .map(|&sets| {
            let full = d.one_run(d.fully_associative((sets * ways) as f64));
            (sets, full, d.one_run(d.set_associative(ways, sets)))
        })
        .collect();

    let mut paragraphs = vec![
        "Most real caches are not fully associative. They are divided into S sets, and each set \
         works like a small fully associative cache with room for A blocks (A ways). The address \
         of a block selects its set. The block cannot use a different set, even if that set has \
         free room."
            .to_string(),
        "Take an access with the reuse interval x. During this interval the program used about d \
         = s(x) different blocks. The access is a hit if fewer than A of these blocks went to \
         the set of its own block. Assume that a block goes to each of the S sets with the same \
         probability, 1/S. Then the number of blocks in one set has a binomial distribution:"
            .to_string(),
        "    probability of a hit = P(Binomial(d, 1/S) < A)".to_string(),
        "The miss ratio is the average of the miss probability over all accesses, with the \
         shares of step 2. This needs no new analysis of the program: a different cache only \
         changes A and S."
            .to_string(),
    ];
    paragraphs.extend(set_example(d, ways));
    if associativity <= 1 {
        paragraphs.push(format!(
            "You selected a fully associative cache, so the result is the table of step 4. The \
             table below shows {ways}-way caches as an example. All values are for one run."
        ));
    } else {
        paragraphs.push("All values in the table are for one run.".to_string());
    }
    if predictions.iter().any(|&(_, full, predicted)| full - predicted > 0.0001) {
        paragraphs.push(format!(
            "The {ways}-way value can be lower than the fully associative value. If a loop uses \
             slightly more data than the cache can hold, a fully associative LRU cache removes \
             each block shortly before its next use. With sets, some of these blocks stay."
        ));
    }
    paragraphs.push(
        "This step adds two approximations. A real cache does not select the set at random: it \
         uses some bits of the address, and a regular program can use some sets more than \
         others. And the formula counts the reused block itself as one of the d blocks. This \
         increases the predicted miss ratio, most of all for caches with few sets and few ways."
            .to_string(),
    );
    if has_reference {
        paragraphs.push(
            "The column \"Dinero IV\" shows a simulation by the authors with the simulator \
             Dinero IV. There, a hash function distributes the blocks over the sets. The last \
             column is the prediction minus the simulation, in percentage points (pp)."
                .to_string(),
        );
    }

    let mut table_headers = strings(["Sets", "Cache", "Fully associative"]);
    table_headers.push(format!("{ways}-way"));
    if has_reference {
        table_headers.extend(strings(["Dinero IV", "Difference"]));
    }
    let table_rows = predictions
        .iter()
        .map(|&(sets, full, predicted)| {
            let mut row = vec![
                sets.to_string(),
                format!("{} KiB", decimal(d.kib((sets * ways) as f64))),
                percent(full),
                percent(predicted),
            ];
            if has_reference {
                row.extend(comparison(predicted, simulated(sets)));
            }
            row
        })
        .collect();

    DerivationStage {
        step_number: 5,
        title: "The miss ratio of a set-associative cache".to_string(),
        summary: "In a cache with sets, blocks compete for the places of one set. The working-set \
                  size of step 3 also gives the probability of these additional misses."
            .to_string(),
        detail_text: paragraphs.join("\n\n"),
        table_headers,
        table_rows,
        curve_series: vec![fully_associative_series(d), set_associative_series(d, ways)],
        elapsed_ms: None,
    }
}

/// Breaks long lines at spaces, or inside a word that is longer than a line. The continuation of
/// an indented line, such as program text, is indented further.
fn wrap(text: &str, width: usize) -> String {
    let mut out = String::new();
    for line in text.lines() {
        let indent = line.chars().take_while(|c| *c == ' ').count().min(width / 2);
        let continuation = if indent > 0 { indent + 4 } else { 0 };
        let mut rest: Vec<char> = line.chars().collect();
        while rest.len() > width {
            let space = rest[..=width].iter().rposition(|c| *c == ' ').filter(|&i| i > continuation);
            let tail = rest.split_off(space.unwrap_or(width));
            out.extend(rest);
            out.push('\n');
            rest = vec![' '; continuation];
            rest.extend(tail.into_iter().skip_while(|c| *c == ' '));
        }
        out.extend(rest);
        out.push('\n');
    }
    out
}

/// Renders a table with right-aligned columns.
fn format_ascii_table(headers: &[String], rows: &[Vec<String>]) -> String {
    let widths: Vec<usize> = headers
        .iter()
        .enumerate()
        .map(|(column, header)| {
            let cells = rows.iter().filter_map(|row| row.get(column));
            cells.chain([header]).map(|cell| cell.chars().count()).max().unwrap_or(0)
        })
        .collect();
    let line = |cells: &[String]| {
        let cells: Vec<String> =
            cells.iter().zip(&widths).map(|(cell, &width)| format!("{cell:>width$}")).collect();
        format!("| {} |\n", cells.join(" | "))
    };
    let dashes: Vec<String> = widths.iter().map(|width| "-".repeat(width + 2)).collect();
    let separator = format!("+{}+\n", dashes.join("+"));
    let body: String = rows.iter().map(|row| line(row)).collect();
    format!("{separator}{}{separator}{body}{separator}", line(headers))
}

/// Formats a `DerivationWalkthrough` for `autolala-ae demo`, with lines of at most 80 characters.
pub fn format_walkthrough_text(walkthrough: &DerivationWalkthrough) -> String {
    let rule = "=".repeat(TEXT_WIDTH);
    let block = walkthrough.block_size;
    let cache = match walkthrough.associativity {
        0 | 1 => "fully associative".to_string(),
        ways => format!("{ways}-way set-associative"),
    };
    let runs = if walkthrough.infinite_repeat {
        "the program runs again and again"
    } else {
        "one run, starting with an empty cache"
    };
    let header = format!(
        "How AutoLALA predicts the miss ratio of {}\n{rule}\n\
         Program   {}\n\
         Block     {} = {}\n\
         Cache     {cache}\n\
         Analysis  {runs}",
        walkthrough.kernel_name,
        walkthrough.kernel_path.display(),
        plural(block, "element"),
        plural(block * ELEMENT_BYTES, "byte"),
    );
    let mut out = format!("{rule}\n{}", wrap(&header, TEXT_WIDTH));

    for stage in &walkthrough.stages {
        let time = stage
            .elapsed_ms
            .map(|ms| format!(" (calculated in {})", milliseconds(ms)))
            .unwrap_or_default();
        let title = format!("Step {}: {}", stage.step_number, stage.title);
        let _ = write!(
            out,
            "\n{rule}\n{}{rule}\n{}\n{}",
            wrap(&format!("{title}{time}"), TEXT_WIDTH),
            wrap(&stage.summary, TEXT_WIDTH),
            wrap(&stage.detail_text, TEXT_WIDTH)
        );
        if !stage.table_rows.is_empty() {
            out.push('\n');
            out.push_str(&format_ascii_table(&stage.table_headers, &stage.table_rows));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `vector_outer_product` with blocks of 8 elements. A trace simulation gives the same counts.
    const OUTER_PRODUCT: [(u64, u64); 4] = [(3, 11256), (171, 512), (10755, 8), (12267, 512)];

    /// The analyzer output for a histogram of reuse intervals.
    fn dump(histogram: &[(u64, u64)], accesses: u64) -> StepDump {
        let n = accesses as f64;
        let (mut mrc_points, mut previous, mut longer, mut blocks) = (vec![(0.0, 1.0)], 0, 1.0, 0.0);
        for &(length, count) in histogram {
            blocks += longer * (length - previous) as f64;
            longer -= count as f64 / n;
            previous = length;
            mrc_points.push((blocks, longer.max(0.0)));
        }
        StepDump { total_count: accesses.to_string(), mrc_points, phase_timings_ms: Vec::new() }
    }

    fn outer_product(repeated: bool) -> Derivation {
        let histogram: &[(u64, u64)] =
            if repeated { &OUTER_PRODUCT } else { &[(3, 11256), (171, 504)] };
        Derivation::new(&dump(histogram, 12288), repeated, 8).unwrap()
    }

    #[test]
    fn intervals_are_recovered_from_the_curve() {
        let d = outer_product(true);
        let intervals: Vec<_> = d.intervals[1..].iter().map(|i| (i.length, i.accesses)).collect();
        assert_eq!(intervals, OUTER_PRODUCT);
    }

    #[test]
    fn footprint_and_floor_count_every_block_once() {
        for repeated in [true, false] {
            let d = outer_product(repeated);
            assert_eq!(d.footprint.round(), 528.0);
            assert!(d.footprint_is_whole());
            assert!((d.floor() - 528.0 / 12288.0).abs() < 1e-12);
            // Larger than the footprint: only the cold misses remain.
            assert!((d.one_run(d.fully_associative(1e6)) - d.floor()).abs() < 1e-12);
            // 4 KiB. The 8 blocks of `b` and the 512 blocks of `C` come from memory in each run.
            assert!((d.one_run(d.fully_associative(64.0)) - 528.0 / 12288.0).abs() < 1e-12);
        }
        assert!((outer_product(true).fully_associative(64.0) - 520.0 / 12288.0).abs() < 1e-12);
    }

    #[test]
    fn set_associative_misses_vanish_beyond_the_footprint() {
        let d = outer_product(true);
        assert_eq!(d.set_associative(12, 1), d.fully_associative(12.0));
        let near = d.set_associative(12, 64);
        let far = d.set_associative(12, 4096);
        assert!(near > far && far < 1e-6, "near {near}, far {far}");
        let one_run = outer_product(false).set_associative(12, 4096);
        assert!((one_run - d.floor()).abs() < 1e-6, "cold misses are lost: {one_run}");
    }

    #[test]
    fn symbolic_result_is_an_error() {
        let symbolic = StepDump {
            total_count: r"\left[p0 > 0\right] \Rightarrow 2 p0".to_string(),
            mrc_points: Vec::new(),
            phase_timings_ms: Vec::new(),
        };
        assert!(Derivation::new(&symbolic, true, 8).is_err());
    }

    #[test]
    fn programs_outside_the_model_are_rejected() {
        let program = |body: &str| {
            format!(
                "module attributes {{ \"simulation.dims\" = \"A:8\" }} {{\n\
                 func.func @f(%a: memref<8xf64> {{llvm.noalias}}) {{\n\
                 affine.for %i = 0 to 8 {{ // memref.load in a comment\n\
                 %v = affine.load %a[%i] : memref<8xf64>\n{body}\n}}\n\
                 {{ slap.extract }}\nfunc.return\n}}\n}}"
            )
        };
        check_program(&program("%w = arith.addf %v, %v : f64")).unwrap();

        for (body, operation) in [
            ("%w = memref.load %a[%i] : memref<8xf64>", "memref.load"),
            ("%w = \"memref.load\"(%a, %i) : (memref<8xf64>, index) -> f64", "memref.load"),
            ("%k = affine.apply affine_map<(d0) -> (d0 + 1)>(%i)", "affine.apply"),
            ("scf.for %j = %c0 to %c8 step %c1 {}", "scf.for"),
            ("call @g(%v) : (f64) -> ()", "func.call"),
        ] {
            let message = check_program(&program(body)).unwrap_err().to_string();
            assert!(message.contains(operation), "{message}");
        }
        assert!(check_program(" \n").is_err());
        assert!(check_program("func.func @f() { func.return }").is_err());
        let twice = [program(""), program("")].join("\n");
        assert!(check_program(&twice).unwrap_err().to_string().contains("2 functions"));
    }

    #[test]
    fn output_fits_a_terminal() {
        let text = "module {\n  affine.store %value, %array[%i, %j] : memref<64x64xf64> // a comment that is long\n}";
        for (repeated, ways) in [(true, 1), (true, 12), (false, 4)] {
            let kernel = Kernel {
                name: "vector_outer_product".to_string(),
                file: PathBuf::new(),
                path: PathBuf::from("directory/".repeat(12)),
                text: text.to_string(),
                demo: Some(&DEMO_KERNELS[0]),
                reference: Some(("einsum".to_string(), "vector_outer_product".to_string())),
            };
            let d = outer_product(repeated);
            let walkthrough = build_walkthrough(&kernel, &dump(&[], 1), &d, ways);
            assert_eq!(walkthrough.stages.len(), 5);
            let output = format_walkthrough_text(&walkthrough);
            for line in output.lines() {
                assert!(line.chars().count() <= 80, "{line}");
            }
        }
    }
}
