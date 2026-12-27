//! Side-by-side comparison of a run with every measured table and figure of the paper.
//!
//! The report reads the raw outputs in the work directory, so it shows what is on disk and not a
//! cached verdict. For each item it uses the full run when one exists and the quick run otherwise.
//! A quick run covers fewer kernels; the paper column then uses the paper's data for the same
//! points.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result};
use chrono::Local;
use image::{ImageFormat, ImageReader};
use serde::Deserialize;
use serde::de::DeserializeOwned;

use crate::datasets::catalog::{
    COMMANDS_FILE, EINSUM_KERNELS, POLYBENCH_KERNELS, all_accuracy_kernels, assocs_for,
    cachegrind_sizes, dataset_work_dir, dinero_sizes, kernels_for, parallel_kernels_for,
    parallel_threads_for, set_counts_for, symbolic_kernels_for,
};
use crate::datasets::curve::MrcModel;
use crate::graphics::{Axes, Scale};
use crate::reference::{self, AccuracyPoint, ParallelCurvePoint, paper_times, polycache};
use crate::types::{CurvePoint, CurveSeries, DatasetId, EnvInfo, RunMode};

/// Miss ratios are deterministic; a different compiler can move a mean by a few hundredths.
const RATIO_TOLERANCE_PP: f64 = 0.05;
/// Thread interleavings differ between runs on the same processor.
const PARALLEL_TOLERANCE_PP: f64 = 0.4;
/// The processor that recorded the paper's Figure 9.
const PARALLEL_PROCESSOR: &str = "Ryzen AI MAX+ 395";
/// Counters differ between two GB10 machines.
const HARDWARE_TOLERANCE_PP: f64 = 1.0;

const TRIANGULAR: &[&str] = &["cholesky", "lu", "gramschmidt", "symm", "trmm"];
const HEATMAP_BYTES: &[(u64, &str)] =
    &[(512, "512 B"), (8 << 10, "8 KiB"), (48 << 10, "48 KiB"), (128 << 10, "128 KiB")];

/// Result of the automatic check of the numbers. The reader makes the decision about the figures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    /// Every compared value agrees with the paper.
    Agrees,
    /// At least one compared value does not agree.
    Differs,
    /// Only values that depend on the processor differ, and this is not the processor of the paper.
    OtherProcessor,
    /// Times. They depend on the machine and have no pass or fail limit.
    Timing,
    /// The hardware half is the authors' measurement.
    AuthorData,
    /// Some of the outputs for this item are missing.
    Incomplete,
    NotRun,
}

impl Status {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Agrees => "AGREES",
            Self::Differs => "DIFFERS",
            Self::OtherProcessor => "OTHER CPU",
            Self::Timing => "TIMING",
            Self::AuthorData => "AUTHOR DATA",
            Self::Incomplete => "INCOMPLETE",
            Self::NotRun => "NOT RUN",
        }
    }

    pub const fn meaning(self) -> &'static str {
        match self {
            Self::Agrees => "The numbers of this run agree with the paper.",
            Self::Differs => "At least one value is outside the tolerance. The table marks it with *.",
            Self::OtherProcessor => {
                "This is not a failure. The threads run on a different processor than in the paper, so the order of their accesses and the error are different. All values that do not depend on the processor agree with the paper."
            }
            Self::Timing => "Times depend on the machine. Compare the order of magnitude.",
            Self::AuthorData => {
                "The counters were not read on this machine, so the hardware values are the authors' measurements. The simulations and predictions are from this run and agree with the paper."
            }
            Self::Incomplete => "Some outputs are missing. Run the dataset again to complete them.",
            Self::NotRun => "No output yet.",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CellCheck {
    Agrees,
    Differs,
    /// Shown for information and not checked.
    Info,
}

#[derive(Debug, Clone)]
pub struct Cell {
    pub paper: Option<f64>,
    pub measured: Option<f64>,
    pub check: CellCheck,
}

impl Cell {
    fn checked(paper: Option<f64>, measured: Option<f64>, tolerance: f64) -> Self {
        let check = match (paper, measured) {
            (Some(p), Some(m)) if (p - m).abs() <= tolerance => CellCheck::Agrees,
            (Some(_), Some(_)) => CellCheck::Differs,
            _ => CellCheck::Info,
        };
        Self { paper, measured, check }
    }

    fn info(paper: Option<f64>, measured: Option<f64>) -> Self {
        Self { paper, measured, check: CellCheck::Info }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unit {
    Percent,
    Seconds,
    Count,
}

impl Unit {
    pub fn format(self, value: Option<f64>) -> String {
        let Some(v) = value.filter(|v| v.is_finite()) else {
            return "-".to_string();
        };
        match self {
            Self::Percent => format!("{v:.3}"),
            Self::Count => format!("{v:.0}"),
            Self::Seconds => format_seconds(v),
        }
    }

    pub const fn suffix(self) -> &'static str {
        match self {
            Self::Percent => " (%)",
            Self::Seconds | Self::Count => "",
        }
    }
}

fn format_seconds(v: f64) -> String {
    match v {
        v if v >= 100.0 => format!("{v:.0} s"),
        v if v >= 1.0 => format!("{v:.2} s"),
        v if v >= 1e-3 => format!("{:.1} ms", v * 1e3),
        v if v >= 1e-6 => format!("{:.1} us", v * 1e6),
        v => format!("{:.1} ns", v * 1e9),
    }
}

#[derive(Debug, Clone)]
pub struct Row {
    pub label: String,
    pub cells: Vec<Cell>,
}

/// Each cell holds the value of the paper and the value of this run.
#[derive(Debug, Clone)]
pub struct Table {
    pub title: String,
    pub unit: Unit,
    pub columns: Vec<String>,
    pub rows: Vec<Row>,
}

/// A figure of the paper and the same figure from this run.
#[derive(Debug, Clone)]
pub struct Figure {
    /// Plot id, for [`reference::figure_png`].
    pub id: &'static str,
    /// Where the reference picture comes from, such as `Figure 6 in the paper`.
    pub origin: String,
    /// What a reader compares to make a decision.
    pub guide: &'static str,
    pub run: RunFigure,
    pub text_form: TextForm,
}

/// How a terminal that cannot show images presents a figure.
#[derive(Debug, Clone)]
pub enum TextForm {
    /// Charts that are drawn from the values behind the figure.
    Plots(Arc<[Plot]>),
    /// The first table of the item has the values of the figure. The text is the question for the
    /// reader.
    Table(&'static str),
    /// The values are not available. The picture is drawn with characters.
    Picture,
}

/// One panel of a figure. The curves of the paper and of this run have the same axes.
#[derive(Debug, Clone)]
pub struct Plot {
    pub title: String,
    pub axes: Axes,
    pub paper: Vec<CurveSeries>,
    /// Empty when this run does not have the panel.
    pub run: Vec<CurveSeries>,
}

impl Plot {
    /// A panel over the cache size, which is on a logarithmic axis.
    fn over_cache_size(
        title: String,
        (y_label, y): (&'static str, Scale),
        paper: Vec<CurveSeries>,
        run: Vec<CurveSeries>,
    ) -> Self {
        let sizes = || paper.iter().chain(&run).flat_map(|s| &s.points).map(|p| p.x);
        let x = Scale::log(sizes().fold(f64::INFINITY, f64::min), sizes().fold(0.0, f64::max));
        Self { title, axes: Axes { x_label: "cache size (KiB)", y_label, x, y }, paper, run }
    }
}

fn series(name: &str, dashed: bool, points: impl Iterator<Item = (f64, f64)>) -> CurveSeries {
    CurveSeries { name: name.to_string(), dashed, points: points.map(|(x, y)| CurvePoint { x, y }).collect() }
}

/// The quick check has only some panels. They come first.
fn plots(mut plots: Vec<Plot>) -> TextForm {
    plots.sort_by_key(|p| p.run.is_empty());
    TextForm::Plots(plots.into())
}

#[derive(Debug, Clone)]
pub enum RunFigure {
    /// The figure of the quick check stays until the full run has drawn the figure again.
    Drawn { mode: RunMode, png: PathBuf },
    Pending,
    /// The artifact does not make this figure.
    NotMade,
}

impl RunFigure {
    pub fn caption(&self) -> &'static str {
        match self {
            Self::Drawn { mode: RunMode::Full, .. } => "This run, full data",
            Self::Drawn { mode: RunMode::Quick, .. } => "This run, quick check (a part of the data)",
            Self::Pending | Self::NotMade => "This run",
        }
    }
}

/// A file behind an item.
pub struct Source {
    pub content: &'static str,
    pub path: String,
    /// Path from the directory of the report.
    link: Option<String>,
}

#[derive(Debug, Clone)]
pub struct Item {
    /// Name in the paper, such as `Table 4`.
    pub name: &'static str,
    pub title: &'static str,
    pub dataset: DatasetId,
    pub status: Status,
    /// `None` until the item has output.
    pub mode: Option<RunMode>,
    /// What was compared, such as `42 of 42 kernels`.
    pub coverage: String,
    /// What the item shows and how to read the comparison.
    pub explanation: String,
    pub tables: Vec<Table>,
    pub figures: Vec<Figure>,
}

#[derive(Debug, Clone)]
pub struct Report {
    pub items: Vec<Item>,
    work_dir: PathBuf,
    pub machine: String,
    pub created: String,
}

/// How to use the report.
pub const DECISION: &str = "Compare the figures and values of the paper with the results of this run, and make your own decision. The label of each item is only an automatic check of its numbers.";

/// Figures and tables of the paper that show definitions, examples or derivations.
pub const NOT_MEASURED: &str = "Figures 1-5 and 14 and Tables 1 and 2 show definitions, examples and derivations. This artifact does not measure them.";

impl Report {
    pub fn build(env: &EnvInfo) -> Self {
        let accuracy = first_with_output([RunMode::Full, RunMode::Quick], |mode| {
            Accuracy::load(env, mode)
        });
        let items = vec![
            figure_6(env, accuracy.as_ref()),
            figure_7(env, accuracy.as_ref()),
            figure_8(env),
            figure_9(env),
            figure_10(env),
            figure_11(env),
            table_3(env),
            figure_12(env, accuracy.as_ref()),
            figure_13(env, accuracy.as_ref()),
            table_4(accuracy.as_ref()),
            table_5(env),
        ];
        Self {
            items,
            work_dir: env.work_dir.clone(),
            machine: format!("{} ({} hardware threads)", env.cpu_model, env.logical_cores),
            created: Local::now().format("%Y-%m-%d %H:%M").to_string(),
        }
    }

    pub fn count(&self, status: Status) -> usize {
        self.items.iter().filter(|i| i.status == status).count()
    }

    /// The automatic check in one sentence.
    pub fn headline(&self) -> String {
        let counts: Vec<String> = [
            Status::Agrees,
            Status::Differs,
            Status::OtherProcessor,
            Status::Timing,
            Status::AuthorData,
            Status::Incomplete,
            Status::NotRun,
        ]
        .into_iter()
        .map(|status| (self.count(status), status.label()))
        .filter(|(count, _)| *count > 0)
        .map(|(count, label)| format!("{count} {label}"))
        .collect();
        format!(
            "Automatic check of {} tables and figures: {}.",
            self.items.len(),
            counts.join(", ")
        )
    }

    /// The files behind `item`: values, output of the programs, commands and plot script.
    pub fn sources(&self, item: &Item) -> Vec<Source> {
        let Some(mode) = item.mode else { return Vec::new() };
        let files = data_files(item.dataset);
        let source = |content, link: String, file: &str| {
            Source { content, path: self.work_dir.join(file).display().to_string(), link: Some(link) }
        };
        let mut sources: Vec<Source> = files
            .run
            .iter()
            .chain(&[("Commands of this run, to run them again", COMMANDS_FILE)])
            .map(|(content, file)| (*content, format!("{mode}/{}/{file}", item.dataset)))
            .filter(|(_, file)| self.work_dir.join(file).exists())
            .map(|(content, file)| source(content, format!("../{file}"), &file))
            .collect();
        sources.extend(files.paper.iter().map(|(content, name)| {
            let link = format!("{PAPER_DATA}/{name}");
            source(content, link.clone(), &format!("report/{link}"))
        }));
        sources.push(Source {
            content: "Script that draws the figures, in the repository",
            path: files.script.to_string(),
            link: None,
        });
        sources
    }

    /// How to read the paper's values when only the quick data exists.
    pub fn note(&self) -> Option<&'static str> {
        self.items
            .iter()
            .any(|i| i.mode == Some(RunMode::Quick))
            .then_some("Items from the quick check cover only some kernels. Their paper values are calculated from the paper's data for the same kernels, so they are not the numbers that the paper prints.")
    }

    /// Write `index.html`, `report.md`, the figures and the values of the paper, and return the
    /// path of the HTML page.
    pub fn write(&self, dir: &Path) -> Result<PathBuf> {
        let figures = dir.join("figures");
        let values = dir.join(PAPER_DATA);
        for part in [&figures, &values] {
            fs::create_dir_all(part)
                .with_context(|| format!("failed to create {}", part.display()))?;
        }
        for (name, text) in reference::VALUE_FILES {
            fs::write(values.join(name), text)?;
        }
        for figure in self.items.iter().flat_map(|i| &i.figures) {
            if let Some(png) = reference::figure_png(figure.id) {
                fs::write(figures.join(format!("paper-{}.png", figure.id)), png)?;
            }
            let copy = figures.join(format!("run-{}.png", figure.id));
            match &figure.run {
                RunFigure::Drawn { png, .. } => {
                    fs::copy(png, &copy)
                        .with_context(|| format!("failed to copy {}", png.display()))?;
                }
                _ if copy.exists() => fs::remove_file(&copy)?,
                _ => {}
            }
        }
        fs::write(dir.join("report.md"), self.to_markdown())?;
        let html = dir.join("index.html");
        fs::write(&html, self.to_html())?;
        Ok(html)
    }

    pub fn to_markdown(&self) -> String {
        let mut out = format!(
            "# AutoLALA results\n\n{DECISION}\n\n{}\n\nMachine: {}. Created: {}.\n\nEach cell shows `this run / paper`. `*` marks a value outside the tolerance. {}\n",
            self.headline(),
            self.machine,
            self.created,
            tolerances()
        );
        if let Some(note) = self.note() {
            let _ = writeln!(out, "\n{note}");
        }
        let _ = writeln!(out, "\n| Item | Automatic check | Coverage |\n|---|---|---|");
        for item in &self.items {
            let _ = writeln!(
                out,
                "| {}: {} | {} | {} |",
                item.name,
                item.title,
                item.status.label(),
                item.coverage
            );
        }
        for item in &self.items {
            let _ = writeln!(out, "\n## {}: {}", item.name, item.title);
            for figure in &item.figures {
                let _ = writeln!(out, "\n{}\n\n![{0}](figures/paper-{}.png)", figure.origin, figure.id);
                if let RunFigure::Drawn { .. } = figure.run {
                    let caption = figure.run.caption();
                    let _ = writeln!(out, "\n{caption}\n\n![{caption}](figures/run-{}.png)", figure.id);
                }
                let _ = writeln!(out, "\n**{}**", figure.guide);
            }
            let _ = writeln!(
                out,
                "\n{}\n\nAutomatic check: **{}**. {} {}",
                item.explanation,
                item.status.label(),
                item.status.meaning(),
                item.coverage
            );
            for table in &item.tables {
                let _ = writeln!(out, "\n{}{}\n", table.title, table.unit.suffix());
                let _ = writeln!(out, "| | {} |", table.columns.join(" | "));
                let _ = writeln!(out, "|---|{}", "---:|".repeat(table.columns.len()));
                for row in &table.rows {
                    let cells: Vec<String> =
                        row.cells.iter().map(|c| cell_text(c, table.unit)).collect();
                    let _ = writeln!(out, "| {} | {} |", row.label, cells.join(" | "));
                }
            }
            for (i, source) in self.sources(item).iter().enumerate() {
                let start = if i == 0 { "\n" } else { "" };
                let path = match &source.link {
                    Some(link) => format!("[{}]({link})", source.path),
                    None => format!("`{}`", source.path),
                };
                let _ = writeln!(out, "{start}- {}: {path}", source.content);
            }
        }
        let _ = writeln!(out, "\n{NOT_MEASURED}");
        out
    }

    pub fn to_html(&self) -> String {
        let mut out = String::from(HTML_HEAD);
        let _ = write!(
            out,
            "<h1>AutoLALA results</h1><p class=lead>{DECISION}</p><p>{}</p><p>Machine: {}. Created: {}.</p>\
             <table class=summary><tr><th>Item</th><th>Automatic check</th><th>Coverage</th></tr>",
            escape(&self.headline()),
            escape(&self.machine),
            escape(&self.created)
        );
        for (i, item) in self.items.iter().enumerate() {
            let _ = write!(
                out,
                "<tr><td><a href=\"#item{i}\">{}: {}</a></td><td>{}</td><td>{}</td></tr>",
                item.name,
                escape(item.title),
                badge(item.status),
                escape(&item.coverage)
            );
        }
        let _ = write!(
            out,
            "</table><p>In the tables, each cell shows the value of <b>this run</b> above the value of the paper. A red cell is outside the tolerance. {} {}</p>",
            tolerances(),
            escape(self.note().unwrap_or_default())
        );
        for (i, item) in self.items.iter().enumerate() {
            let _ = write!(out, "<section id=item{i}><h2>{}: {}</h2>", item.name, escape(item.title));
            for figure in &item.figures {
                figure.write_html(&mut out);
            }
            let _ = write!(
                out,
                "<p>{}</p><p>Automatic check: {} {} {}</p>",
                escape(&item.explanation),
                badge(item.status),
                escape(item.status.meaning()),
                escape(&item.coverage)
            );
            for table in &item.tables {
                table.write_html(&mut out);
            }
            let sources = self.sources(item);
            if !sources.is_empty() {
                out.push_str("<h3>Data</h3><ul>");
                for source in sources {
                    let path = escape(&source.path);
                    let path = match source.link {
                        Some(link) => format!("<a href=\"{link}\">{path}</a>"),
                        None => format!("<code>{path}</code>"),
                    };
                    let _ = write!(out, "<li>{}: {path}</li>", source.content);
                }
                out.push_str("</ul>");
            }
            out.push_str("</section>");
        }
        let _ = writeln!(out, "<p>{NOT_MEASURED}</p></body></html>");
        out
    }
}

/// Directory in the report with the values of the paper.
const PAPER_DATA: &str = "paper-data";

struct DataFiles {
    /// Content and path in the directory of the dataset.
    run: &'static [(&'static str, &'static str)],
    /// Content and name in [`reference::VALUE_FILES`].
    paper: &'static [(&'static str, &'static str)],
    script: &'static str,
}

fn data_files(dataset: DatasetId) -> DataFiles {
    match dataset {
        DatasetId::FaAccuracy => DataFiles {
            run: &[
                ("Values of this run", "tables/curves.csv"),
                ("Predictions", "predictions"),
                ("Cachegrind results", "cachegrind"),
                ("Dinero IV results", "dinero"),
            ],
            paper: &[("Values of the paper", "accuracy-points.csv")],
            script: "new-data/scripts/60-plot.py",
        },
        DatasetId::Associativity => DataFiles {
            run: &[
                ("Values of this run", "tables/points.csv"),
                ("Predictions", "predictions"),
                ("Cachegrind results", "cachegrind"),
                ("Dinero IV results", "dinero"),
            ],
            paper: &[("Values of the paper", "associativity-points.csv")],
            script: "new-data/associativity/scripts/50-plot.py",
        },
        DatasetId::Cost => DataFiles {
            run: &[
                ("Time of each stage in this run", "results/symbolic-polybench.csv"),
                ("Time of one query in this run", "results/query-latency.csv"),
                ("Predictions", "build"),
            ],
            paper: &[],
            script: "new-data/cost/scripts/30-summarize.py",
        },
        DatasetId::ParallelHw => DataFiles {
            run: &[
                ("Values of this run", "tables/by-kernel-threads.csv"),
                ("Points of the curves in this run", "tables/curves.csv"),
                ("Recorded curves (hw) and predictions (model)", "raw"),
            ],
            paper: &[
                ("Values of the paper", "parallel-scaling.csv"),
                ("Points of the curves in the paper", "parallel-curves.csv"),
            ],
            script: "new-data/parallel-hw/scripts/50-plot.py",
        },
        DatasetId::HwCounters => DataFiles {
            run: &[
                ("Values of this run", "results/comparison.csv"),
                ("Cachegrind results", "sim64k"),
            ],
            paper: &[
                ("Authors' values", "hardware-counters.csv"),
                ("Authors' hardware counters", "gb10-counters.csv"),
            ],
            script: "new-data/hwcounters/scripts/40-plot.py",
        },
    }
}

fn tolerances() -> String {
    format!(
        "The tolerance is {RATIO_TOLERANCE_PP} percentage points for miss ratios and errors, {PARALLEL_TOLERANCE_PP} for the errors in Figure 9, and {HARDWARE_TOLERANCE_PP} for hardware counters."
    )
}

impl Figure {
    /// The two pictures and the question for the reader. Wide pictures are below each other, so
    /// that both are large.
    fn write_html(&self, out: &mut String) {
        let class = if self.is_wide() { "pair wide" } else { "pair" };
        let picture = |caption: &str, file: String| {
            format!(
                "<figure><figcaption>{0}</figcaption><a href=\"figures/{file}\"><img src=\"figures/{file}\" alt=\"{0}\"></a></figure>",
                escape(caption)
            )
        };
        let paper = picture(&self.origin, format!("paper-{}.png", self.id));
        let run = match self.run {
            RunFigure::Drawn { .. } => picture(self.run.caption(), format!("run-{}.png", self.id)),
            RunFigure::Pending => {
                format!("<figure><figcaption>{}</figcaption><p>There is no figure yet.</p></figure>", self.run.caption())
            }
            RunFigure::NotMade => String::new(),
        };
        let _ = write!(out, "<div class=\"{class}\">{paper}{run}</div><p class=guide>{}</p>", self.guide);
    }

    fn is_wide(&self) -> bool {
        reference::figure_png(self.id)
            .and_then(|png| ImageReader::with_format(Cursor::new(png), ImageFormat::Png).into_dimensions().ok())
            .is_some_and(|(width, height)| 2 * width > 3 * height)
    }
}

impl Table {
    fn write_html(&self, out: &mut String) {
        let _ = write!(
            out,
            "<h3>{}{}</h3><div class=scroll><table><tr><th></th>",
            escape(&self.title),
            self.unit.suffix()
        );
        for column in &self.columns {
            let _ = write!(out, "<th>{}</th>", escape(column));
        }
        out.push_str("</tr>");
        for row in &self.rows {
            let _ = write!(out, "<tr><th>{}</th>", escape(&row.label));
            for cell in &row.cells {
                let class = if cell.check == CellCheck::Differs { " class=bad" } else { "" };
                let _ = write!(
                    out,
                    "<td{class}><b>{}</b><br>{}</td>",
                    self.unit.format(cell.measured),
                    self.unit.format(cell.paper)
                );
            }
            out.push_str("</tr>");
        }
        out.push_str("</table></div>");
    }
}

/// `this run / paper`, with `*` for a value outside the tolerance.
pub fn cell_text(cell: &Cell, unit: Unit) -> String {
    let mark = if cell.check == CellCheck::Differs { " *" } else { "" };
    format!("{} / {}{mark}", unit.format(cell.measured), unit.format(cell.paper))
}

const HTML_HEAD: &str = "<!DOCTYPE html><html lang=en><head><meta charset=utf-8>\
<meta name=viewport content=\"width=device-width,initial-scale=1\"><title>AutoLALA results</title><style>\
body{font:15px/1.5 system-ui,sans-serif;max-width:1200px;margin:2rem auto;padding:0 1rem;color:#1b1f24;background:#fff}\
.lead{font-size:1.2rem}section{border-top:1px solid #d0d7de;margin-top:2rem}\
table{border-collapse:collapse}th,td{padding:.25rem .6rem;border-bottom:1px solid #d8dee4;text-align:right}\
th:first-child,.summary td,.summary th{text-align:left}.scroll{overflow-x:auto}\
td.bad{background:#ffebe9}.badge{border-radius:4px;padding:.1rem .45rem;font-size:.8rem;font-weight:600;color:#fff}\
.pair{display:flex;flex-wrap:wrap;gap:1rem}figure{margin:1rem 0;flex:1 1 420px;min-width:0}\
.wide figure{flex-basis:100%;margin:.5rem 0}img{max-width:100%}\
figcaption,.guide{font-weight:600}.guide{border-left:4px solid #0969da;padding:.3rem .8rem;background:#f6f8fa}</style></head><body>";

fn badge(status: Status) -> String {
    let color = match status {
        Status::Agrees => "#1a7f37",
        Status::Differs => "#cf222e",
        Status::OtherProcessor | Status::Timing | Status::AuthorData => "#0969da",
        Status::Incomplete => "#9a6700",
        Status::NotRun => "#6e7781",
    };
    format!("<span class=badge style=\"background:{color}\">{}</span>", status.label())
}

fn escape(text: &str) -> String {
    text.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}

// ----------------------------------------------------------------------------------------------
// Shared helpers
// ----------------------------------------------------------------------------------------------

fn first_with_output<T>(modes: [RunMode; 2], load: impl Fn(RunMode) -> Option<T>) -> Option<T> {
    modes.into_iter().find_map(load)
}

fn read_rows<T: DeserializeOwned>(path: &Path) -> Vec<T> {
    fs::read_to_string(path)
        .ok()
        .map(|text| {
            csv::Reader::from_reader(text.as_bytes())
                .deserialize()
                .filter_map(Result::ok)
                .collect()
        })
        .unwrap_or_default()
}

fn mean(values: &[f64]) -> Option<f64> {
    (!values.is_empty()).then(|| values.iter().sum::<f64>() / values.len() as f64)
}

fn largest(values: &[f64]) -> Option<f64> {
    values.iter().copied().reduce(f64::max)
}

fn sorted(values: &[f64]) -> Vec<f64> {
    let mut v = values.to_vec();
    v.sort_by(f64::total_cmp);
    v
}

fn median(values: &[f64]) -> Option<f64> {
    let v = sorted(values);
    let upper = *v.get(v.len() / 2)?;
    Some(if v.len() % 2 == 1 { upper } else { 0.5 * (v[v.len() / 2 - 1] + upper) })
}

/// 90th percentile by rank, as in the scripts that made the tables of the paper.
fn percentile_90(values: &[f64]) -> Option<f64> {
    sorted(values).get((0.9 * values.len() as f64) as usize).copied()
}

fn share_within(values: &[f64], limit: f64) -> Option<f64> {
    (!values.is_empty())
        .then(|| 100.0 * values.iter().filter(|v| **v <= limit).count() as f64 / values.len() as f64)
}

fn pretty(kernel: &str) -> String {
    kernel.trim_end_matches("_pattern").replace('_', " ")
}

fn plural(n: usize, noun: &str) -> String {
    format!("{n} {noun}{}", if n == 1 { "" } else { "s" })
}

/// The figure `id`, with the picture from the full run or, before that exists, the quick check.
fn figure(env: &EnvInfo, dataset: DatasetId, id: &'static str, origin: &str, guide: &'static str) -> Figure {
    let run = [RunMode::Full, RunMode::Quick]
        .into_iter()
        .map(|mode| {
            let png = dataset_work_dir(env, mode, dataset).join("figures").join(format!("{id}.png"));
            RunFigure::Drawn { mode, png }
        })
        .find(|figure| matches!(figure, RunFigure::Drawn { png, .. } if png.is_file()))
        .unwrap_or(RunFigure::Pending);
    Figure { id, origin: origin.to_string(), guide, run, text_form: TextForm::Picture }
}

/// Status from the checked cells. `complete` is false when expected outputs are missing.
fn checked_status(tables: &[Table], complete: bool) -> Status {
    let checks = || tables.iter().flat_map(|t| &t.rows).flat_map(|r| &r.cells).map(|c| c.check);
    if checks().any(|c| c == CellCheck::Differs) {
        Status::Differs
    } else if !complete {
        Status::Incomplete
    } else if checks().any(|c| c == CellCheck::Agrees) {
        Status::Agrees
    } else {
        Status::NotRun
    }
}

fn not_run(name: &'static str, title: &'static str, dataset: DatasetId, explanation: &str, figures: Vec<Figure>) -> Item {
    Item {
        name,
        title,
        dataset,
        status: Status::NotRun,
        mode: None,
        coverage: String::new(),
        explanation: explanation.to_string(),
        tables: Vec::new(),
        figures,
    }
}

// ----------------------------------------------------------------------------------------------
// Fully associative accuracy: Figures 6, 7, 12 and 13, and Table 4
// ----------------------------------------------------------------------------------------------

struct Accuracy {
    mode: RunMode,
    /// By `(suite, kernel, simulator)`, ordered by capacity.
    curves: BTreeMap<(String, String, String), Vec<AccuracyPoint>>,
}

#[derive(Deserialize)]
struct SimulatedMisses {
    kernel: String,
    cache_bytes: u64,
    misses: f64,
    total_access: f64,
}

impl Accuracy {
    fn load(env: &EnvInfo, mode: RunMode) -> Option<Self> {
        let work = dataset_work_dir(env, mode, DatasetId::FaAccuracy);
        let mut models: HashMap<(String, String), Option<MrcModel>> = HashMap::new();
        let mut curves: BTreeMap<_, Vec<AccuracyPoint>> = BTreeMap::new();
        for suite in ["einsum", "polybench"] {
            for simulator in ["cachegrind", "dinero"] {
                let path = work.join(simulator).join(format!("{suite}.csv"));
                for row in read_rows::<SimulatedMisses>(&path) {
                    let model = models
                        .entry((suite.to_string(), row.kernel.clone()))
                        .or_insert_with(|| {
                            let file = format!("{}.json", row.kernel);
                            MrcModel::load(&work.join("predictions").join(suite).join(file))
                        });
                    let Some(model) = model else { continue };
                    if row.total_access <= 0.0 {
                        continue;
                    }
                    let key = (suite.to_string(), row.kernel.clone(), simulator.to_string());
                    curves.entry(key).or_default().push(AccuracyPoint {
                        suite: suite.to_string(),
                        simulator: simulator.to_string(),
                        cache_bytes: row.cache_bytes,
                        simulated: row.misses / row.total_access,
                        predicted: model.ratio(row.cache_bytes, true),
                        kernel: row.kernel,
                    });
                }
            }
        }
        for points in curves.values_mut() {
            points.sort_by_key(|p| p.cache_bytes);
        }
        (!curves.is_empty()).then_some(Self { mode, curves })
    }

    fn curve(&self, suite: &str, kernel: &str, simulator: &str) -> &[AccuracyPoint] {
        self.curves
            .get(&(suite.to_string(), kernel.to_string(), simulator.to_string()))
            .map_or(&[], Vec::as_slice)
    }

    /// Points of this run next to the same points of the paper.
    fn pairs(&self, suite: &str, kernel: &str, simulator: &str) -> Vec<(&AccuracyPoint, &'static AccuracyPoint)> {
        let index = reference::accuracy_index();
        self.curve(suite, kernel, simulator)
            .iter()
            .filter_map(|p| {
                index
                    .get(&(p.suite.as_str(), p.kernel.as_str(), p.simulator.as_str(), p.cache_bytes))
                    .map(|r| (p, *r))
            })
            .collect()
    }

    /// Expected and available `(kernel, simulator)` curves with every capacity.
    fn completeness(&self, suite: &str, kernels: &[&str]) -> (usize, usize) {
        let sizes = [
            ("cachegrind", cachegrind_sizes(self.mode).len()),
            ("dinero", dinero_sizes(self.mode).len()),
        ];
        let done = kernels
            .iter()
            .filter(|k| sizes.iter().all(|(sim, n)| self.curve(suite, k, sim).len() == *n))
            .count();
        (done, kernels.len())
    }
}

/// `kernels` that `mode` covers.
fn covered<'a>(dataset: DatasetId, mode: RunMode, suite: &str, kernels: &[&'a str]) -> Vec<&'a str> {
    let selected = kernels_for(dataset, mode);
    kernels
        .iter()
        .copied()
        .filter(|k| selected.iter().any(|(s, name)| s == suite && name == k))
        .collect()
}

const CURVE_GUIDE: &str = "Are the steps of each curve and the marks of the simulators in the same places as in the paper?";
const CELL_GUIDE: &str = "Do the cells of each kernel have the same numbers and colors as in the paper?";

/// The prediction and the two simulators, as in Figures 6 and 12.
fn accuracy_curves<'a>(points: impl Fn(&str) -> Vec<&'a AccuracyPoint>) -> Vec<CurveSeries> {
    let (cachegrind, dinero) = (points("cachegrind"), points("dinero"));
    if cachegrind.is_empty() {
        return Vec::new();
    }
    let curve = |name, dashed, points: &[&AccuracyPoint], ratio: fn(&AccuracyPoint) -> f64| {
        series(name, dashed, points.iter().map(|p| (p.cache_bytes as f64 / 1024.0, 100.0 * ratio(p))))
    };
    vec![
        curve("Prediction", false, &cachegrind, |p| p.predicted),
        curve("Cachegrind", true, &cachegrind, |p| p.simulated),
        curve("Dinero IV", true, &dinero, |p| p.simulated),
    ]
}

fn accuracy_plots(accuracy: Option<&Accuracy>, groups: &[(&str, &[&str])]) -> TextForm {
    let panel = |suite: &str, kernel: &str| {
        let paper = accuracy_curves(|simulator| {
            let of_curve = |p: &&AccuracyPoint| p.suite == suite && p.kernel == kernel && p.simulator == simulator;
            reference::accuracy_points().iter().filter(of_curve).collect()
        });
        let run = accuracy.map(|a| accuracy_curves(|simulator| a.curve(suite, kernel, simulator).iter().collect()));
        let y = ("miss ratio (%)", Scale::linear(0.0, 100.0));
        Plot::over_cache_size(pretty(kernel), y, paper, run.unwrap_or_default())
    };
    plots(groups.iter().flat_map(|(suite, kernels)| kernels.iter().map(|k| panel(suite, k))).collect())
}

fn curve_figure(
    env: &EnvInfo,
    accuracy: Option<&Accuracy>,
    name: &'static str,
    title: &'static str,
    plot: &'static str,
    groups: &[(&str, &[&str])],
) -> Item {
    let explanation = "Each panel compares the analytical miss-ratio curve (blue line) with Cachegrind (points) and Dinero IV (diamonds). The columns give the mean difference between prediction and simulation, and the largest distance between a point of this run and the same point in the paper.";
    let mode = accuracy.map(|a| a.mode);
    let origin = format!("{name} in the paper");
    let figures = vec![Figure {
        text_form: accuracy_plots(accuracy, groups),
        ..figure(env, DatasetId::FaAccuracy, plot, &origin, CURVE_GUIDE)
    }];
    let Some(accuracy) = accuracy else {
        return not_run(name, title, DatasetId::FaAccuracy, explanation, figures);
    };
    let (mut rows, mut done, mut expected, mut total) = (Vec::new(), 0, 0, 0);
    for (suite, kernels) in groups {
        total += kernels.len();
        let kernels = covered(DatasetId::FaAccuracy, accuracy.mode, suite, kernels);
        let (d, e) = accuracy.completeness(suite, &kernels);
        done += d;
        expected += e;
        for kernel in kernels {
            let mut cells = Vec::new();
            let mut distance: Vec<f64> = Vec::new();
            for simulator in ["cachegrind", "dinero"] {
                let pairs = accuracy.pairs(suite, kernel, simulator);
                let run: Vec<f64> = pairs.iter().map(|(p, _)| p.error_pp()).collect();
                let paper: Vec<f64> = pairs.iter().map(|(_, r)| r.error_pp()).collect();
                cells.push(Cell::checked(mean(&paper), mean(&run), RATIO_TOLERANCE_PP));
                distance.extend(pairs.iter().flat_map(|(p, r)| {
                    [(p.predicted - r.predicted).abs(), (p.simulated - r.simulated).abs()]
                        .map(|d| 100.0 * d)
                }));
            }
            let farthest = largest(&distance);
            cells.push(Cell::checked(farthest.map(|_| 0.0), farthest, RATIO_TOLERANCE_PP));
            rows.push(Row { label: pretty(kernel), cells });
        }
    }
    let tables = vec![Table {
        title: "Mean error of the prediction, and largest distance from the paper's curves".to_string(),
        unit: Unit::Percent,
        columns: vec![
            "vs. Cachegrind".to_string(),
            "vs. Dinero IV".to_string(),
            "Distance from paper".to_string(),
        ],
        rows,
    }];
    let complete = done == expected && expected > 0;
    Item {
        name,
        title,
        dataset: DatasetId::FaAccuracy,
        status: if expected == 0 { Status::NotRun } else { checked_status(&tables, complete) },
        mode,
        coverage: format!("{done} of {}.", plural(total, "kernel")),
        explanation: explanation.to_string(),
        tables,
        figures,
    }
}

fn figure_6(env: &EnvInfo, accuracy: Option<&Accuracy>) -> Item {
    curve_figure(
        env,
        accuracy,
        "Figure 6",
        "Fully associative miss-ratio curves",
        "mrc-main",
        &[("einsum", EINSUM_KERNELS), ("polybench", TRIANGULAR)],
    )
}

fn figure_12(env: &EnvInfo, accuracy: Option<&Accuracy>) -> Item {
    let others: Vec<&str> =
        POLYBENCH_KERNELS.iter().copied().filter(|k| !TRIANGULAR.contains(k)).collect();
    curve_figure(
        env,
        accuracy,
        "Figure 12",
        "Miss-ratio curves of the other PolyBench kernels",
        "mrc-appendix",
        &[("polybench", &others)],
    )
}

fn heatmap(
    env: &EnvInfo,
    accuracy: Option<&Accuracy>,
    name: &'static str,
    title: &'static str,
    plot: &'static str,
    suite: &str,
    kernels: &[&str],
) -> Item {
    let explanation = "Simulated and predicted miss ratios at four capacities, and their means over all tested capacities. The color of a cell shows the difference between simulation and prediction.";
    let mode = accuracy.map(|a| a.mode);
    let origin = format!("{name} in the paper");
    let figures = vec![Figure {
        text_form: TextForm::Table("Do the cells of each kernel have the same numbers as in the paper?"),
        ..figure(env, DatasetId::FaAccuracy, plot, &origin, CELL_GUIDE)
    }];
    let Some(accuracy) = accuracy else {
        return not_run(name, title, DatasetId::FaAccuracy, explanation, figures);
    };
    let selected = covered(DatasetId::FaAccuracy, accuracy.mode, suite, kernels);
    let (done, expected) = accuracy.completeness(suite, &selected);
    let mut columns: Vec<String> = HEATMAP_BYTES
        .iter()
        .flat_map(|(_, label)| [format!("{label} sim."), format!("{label} pred.")])
        .collect();
    columns.extend(["Mean sim.".to_string(), "Mean pred.".to_string()]);
    let rows = selected
        .iter()
        .map(|kernel| {
            let pairs = accuracy.pairs(suite, kernel, "cachegrind");
            let mut cells = Vec::new();
            for (bytes, _) in HEATMAP_BYTES {
                let pair = pairs.iter().find(|(p, _)| p.cache_bytes == *bytes);
                for select in [|p: &AccuracyPoint| p.simulated, |p: &AccuracyPoint| p.predicted] {
                    cells.push(Cell::checked(
                        pair.map(|(_, r)| 100.0 * select(r)),
                        pair.map(|(p, _)| 100.0 * select(p)),
                        RATIO_TOLERANCE_PP,
                    ));
                }
            }
            for select in [|p: &AccuracyPoint| p.simulated, |p: &AccuracyPoint| p.predicted] {
                let paper: Vec<f64> = pairs.iter().map(|(_, r)| 100.0 * select(r)).collect();
                let run: Vec<f64> = pairs.iter().map(|(p, _)| 100.0 * select(p)).collect();
                cells.push(Cell::checked(mean(&paper), mean(&run), RATIO_TOLERANCE_PP));
            }
            Row { label: pretty(kernel), cells }
        })
        .collect();
    let tables =
        vec![Table { title: "Miss ratio".to_string(), unit: Unit::Percent, columns, rows }];
    Item {
        name,
        title,
        dataset: DatasetId::FaAccuracy,
        status: checked_status(&tables, done == expected && expected > 0),
        mode,
        coverage: format!("{done} of {}.", plural(kernels.len(), "kernel")),
        explanation: explanation.to_string(),
        tables,
        figures,
    }
}

fn figure_7(env: &EnvInfo, accuracy: Option<&Accuracy>) -> Item {
    heatmap(
        env,
        accuracy,
        "Figure 7",
        "PolyBench miss ratios at four capacities",
        "polybench-heatmap",
        "polybench",
        POLYBENCH_KERNELS,
    )
}

fn figure_13(env: &EnvInfo, accuracy: Option<&Accuracy>) -> Item {
    heatmap(
        env,
        accuracy,
        "Figure 13",
        "Einsum miss ratios at four capacities",
        "einsum-heatmap",
        "einsum",
        EINSUM_KERNELS,
    )
}

fn table_4(accuracy: Option<&Accuracy>) -> Item {
    let (name, title) = ("Table 4", "Fully associative error over all simulated points");
    let explanation = "The error is the absolute difference between the predicted and the simulated miss ratio at one capacity. The mean is the main accuracy result of the paper. The largest errors occur where a curve drops sharply.";
    let Some(accuracy) = accuracy else {
        return not_run(name, title, DatasetId::FaAccuracy, explanation, Vec::new());
    };
    let (mut rows, mut done, mut expected) = (Vec::new(), 0, 0);
    let mut points = 0;
    for (suite, label, kernels) in
        [("einsum", "Einsum", EINSUM_KERNELS), ("polybench", "PolyBench", POLYBENCH_KERNELS)]
    {
        let kernels = covered(DatasetId::FaAccuracy, accuracy.mode, suite, kernels);
        let (d, e) = accuracy.completeness(suite, &kernels);
        done += d;
        expected += e;
        for (simulator, simulator_label) in [("cachegrind", "Cachegrind"), ("dinero", "Dinero IV")] {
            for (min_bytes, sizes) in [(0, "all sizes"), (1024, ">= 1 KiB")] {
                let pairs: Vec<_> = kernels
                    .iter()
                    .flat_map(|k| accuracy.pairs(suite, k, simulator))
                    .filter(|(p, _)| p.cache_bytes >= min_bytes)
                    .collect();
                let run: Vec<f64> = pairs.iter().map(|(p, _)| p.error_pp()).collect();
                let paper: Vec<f64> = pairs.iter().map(|(_, r)| r.error_pp()).collect();
                if min_bytes == 0 {
                    points += run.len();
                }
                let stat = |f: &dyn Fn(&[f64]) -> Option<f64>, tolerance: f64| {
                    Cell::checked(f(&paper), f(&run), tolerance)
                };
                rows.push(Row {
                    label: format!("{label}, {simulator_label}, {sizes}"),
                    cells: vec![
                        stat(&mean, RATIO_TOLERANCE_PP),
                        stat(&median, RATIO_TOLERANCE_PP),
                        stat(&percentile_90, RATIO_TOLERANCE_PP),
                        stat(&largest, RATIO_TOLERANCE_PP),
                        stat(&|v| share_within(v, 1.0), 0.5),
                        stat(&|v| share_within(v, 0.1), 0.5),
                    ],
                });
            }
        }
    }
    let tables = vec![Table {
        title: "Error".to_string(),
        unit: Unit::Percent,
        columns: ["Mean", "Median", "90th pct.", "Largest", "Points <= 1%", "Points <= 0.1%"]
            .map(str::to_string)
            .to_vec(),
        rows,
    }];
    Item {
        name,
        title,
        dataset: DatasetId::FaAccuracy,
        status: checked_status(&tables, done == expected && expected > 0),
        mode: Some(accuracy.mode),
        coverage: format!(
            "{done} of {} kernels, {points} of {} points.",
            all_accuracy_kernels().len(),
            reference::accuracy_points().len()
        ),
        explanation: explanation.to_string(),
        tables,
        figures: Vec::new(),
    }
}

// ----------------------------------------------------------------------------------------------
// Set associativity: Figure 8 and Table 5
// ----------------------------------------------------------------------------------------------

#[derive(Deserialize)]
struct MeasuredAssocPoint {
    suite: String,
    kernel: String,
    assoc: usize,
    sets: usize,
    predicted: Option<f64>,
    dinero: Option<f64>,
}

/// Simulated and predicted miss ratio of one configuration, in percent.
#[derive(Clone, Copy)]
struct AssocRatios {
    simulated: f64,
    predicted: f64,
}

impl AssocRatios {
    fn error_pp(&self) -> f64 {
        (self.predicted - self.simulated).abs()
    }
}

struct AssocPair {
    suite: String,
    kernel: String,
    assoc: usize,
    run: AssocRatios,
    paper: AssocRatios,
}

struct Assoc {
    mode: RunMode,
    pairs: Vec<AssocPair>,
}

impl Assoc {
    fn load(env: &EnvInfo) -> Option<Self> {
        first_with_output([RunMode::Full, RunMode::Quick], |mode| {
            let path = dataset_work_dir(env, mode, DatasetId::Associativity)
                .join("tables")
                .join("points.csv");
            let index = reference::assoc_index();
            let pairs: Vec<_> = read_rows::<MeasuredAssocPoint>(&path)
                .into_iter()
                .filter_map(|p| {
                    let run = AssocRatios { simulated: 100.0 * p.dinero?, predicted: 100.0 * p.predicted? };
                    let paper = index.get(&(p.suite.as_str(), p.kernel.as_str(), p.assoc, p.sets))?;
                    let paper = AssocRatios { simulated: 100.0 * paper.simulated, predicted: 100.0 * paper.predicted };
                    Some(AssocPair { suite: p.suite, kernel: p.kernel, assoc: p.assoc, run, paper })
                })
                .collect();
            (!pairs.is_empty()).then_some(Self { mode, pairs })
        })
    }

    fn cell(&self, stat: impl Fn(&[f64]) -> Option<f64>, keep: impl Fn(&str, &str, usize) -> bool) -> Cell {
        let selected = || self.pairs.iter().filter(|p| keep(&p.suite, &p.kernel, p.assoc));
        let run: Vec<f64> = selected().map(|p| p.run.error_pp()).collect();
        let paper: Vec<f64> = selected().map(|p| p.paper.error_pp()).collect();
        Cell::checked(stat(&paper), stat(&run), RATIO_TOLERANCE_PP)
    }

    fn expected(&self) -> usize {
        kernels_for(DatasetId::Associativity, self.mode).len()
            * assocs_for(self.mode).len()
            * set_counts_for(self.mode).len()
    }

    fn coverage(&self) -> String {
        format!("{} of {} configurations.", self.pairs.len(), reference::assoc_points().len())
    }
}

/// Prediction over simulation, with the line on which both are equal.
fn assoc_plot(assoc: Option<&Assoc>) -> TextForm {
    const AXIS: (f64, f64) = (0.02, 100.0);
    let panel = |points: Vec<(&str, AssocRatios)>| {
        let of_suite = |name, suite: &str| {
            let points = points.iter().filter(|(s, _)| *s == suite);
            series(name, true, points.map(|(_, r)| (r.simulated, r.predicted)))
        };
        let equal = series("equal", false, [(AXIS.0, AXIS.0), (AXIS.1, AXIS.1)].into_iter());
        vec![equal, of_suite("Einsum", "einsum"), of_suite("PolyBench", "polybench")]
    };
    let paper = reference::assoc_points().iter().map(|p| {
        (p.suite.as_str(), AssocRatios { simulated: 100.0 * p.simulated, predicted: 100.0 * p.predicted })
    });
    let run = assoc.map(|a| panel(a.pairs.iter().map(|p| (p.suite.as_str(), p.run)).collect()));
    let scale = Scale::log(AXIS.0, AXIS.1);
    plots(vec![Plot {
        title: "2 to 16 ways, 1 to 512 sets".to_string(),
        axes: Axes { x_label: "simulated miss ratio (%)", y_label: "prediction (%)", x: scale, y: scale },
        paper: panel(paper.collect()),
        run: run.unwrap_or_default(),
    }])
}

fn figure_8(env: &EnvInfo) -> Item {
    let (name, title) = ("Figure 8", "Set-associative prediction against simulation");
    let explanation = "The fully associative curve is converted to 2 to 16 ways and 1 to 512 sets, and compared with Dinero IV with a hashed set index. Points on the diagonal of the figure agree exactly.";
    let assoc = Assoc::load(env);
    let mode = assoc.as_ref().map(|a| a.mode);
    let guide = "Do the points have the same pattern as in the paper, with most of them near the diagonal?";
    let figures = vec![Figure {
        text_form: assoc_plot(assoc.as_ref()),
        ..figure(env, DatasetId::Associativity, "assoc-scatter", "Figure 8 in the paper", guide)
    }];
    let Some(assoc) = assoc else {
        return not_run(name, title, DatasetId::Associativity, explanation, figures);
    };
    let stats = |label: String, keep: &dyn Fn(&str, &str, usize) -> bool| Row {
        label,
        cells: vec![
            assoc.cell(mean, keep),
            assoc.cell(median, keep),
            assoc.cell(percentile_90, keep),
        ],
    };
    let mut rows = vec![stats("All configurations".to_string(), &|_, _, _| true)];
    for (suite, label) in [("einsum", "Einsum"), ("polybench", "PolyBench")] {
        for &ways in assocs_for(assoc.mode) {
            rows.push(stats(format!("{label}, {ways}-way"), &move |s, _, a| s == suite && a == ways));
        }
    }
    let tables = vec![Table {
        title: "Error of the prediction".to_string(),
        unit: Unit::Percent,
        columns: ["Mean", "Median", "90th pct."].map(str::to_string).to_vec(),
        rows,
    }];
    Item {
        name,
        title,
        dataset: DatasetId::Associativity,
        status: checked_status(&tables, assoc.pairs.len() == assoc.expected()),
        mode,
        coverage: assoc.coverage(),
        explanation: explanation.to_string(),
        tables,
        figures,
    }
}

fn table_5(env: &EnvInfo) -> Item {
    let (name, title) = ("Table 5", "Set-associativity error by kernel");
    let explanation = "Mean error over 1 to 512 sets, for each kernel and number of ways.";
    let Some(assoc) = Assoc::load(env) else {
        return not_run(name, title, DatasetId::Associativity, explanation, Vec::new());
    };
    let ways = assocs_for(assoc.mode);
    let rows = kernels_for(DatasetId::Associativity, assoc.mode)
        .iter()
        .map(|(suite, kernel)| Row {
            label: pretty(kernel),
            cells: ways
                .iter()
                .map(|&w| assoc.cell(mean, |s, k, a| s == suite && k == kernel && a == w))
                .collect(),
        })
        .collect();
    let tables = vec![Table {
        title: "Mean error".to_string(),
        unit: Unit::Percent,
        columns: ways.iter().map(|w| format!("{w}-way")).collect(),
        rows,
    }];
    Item {
        name,
        title,
        dataset: DatasetId::Associativity,
        status: checked_status(&tables, assoc.pairs.len() == assoc.expected()),
        mode: Some(assoc.mode),
        coverage: assoc.coverage(),
        explanation: explanation.to_string(),
        tables,
        figures: Vec::new(),
    }
}

// ----------------------------------------------------------------------------------------------
// Threads: Figure 9
// ----------------------------------------------------------------------------------------------

#[derive(Deserialize)]
struct MeasuredParallelRow {
    kernel: String,
    threads: usize,
    model_vs_hw_pp: Option<f64>,
    class_pp: Option<f64>,
    shared_ri_ks: Option<f64>,
    private_ri_ks: Option<f64>,
}

impl MeasuredParallelRow {
    /// Largest difference between an input of the prediction and the recorded accesses.
    fn input_error_pp(&self) -> Option<f64> {
        largest_input_error(self.class_pp?, self.shared_ri_ks?, self.private_ri_ks?)
    }
}

fn largest_input_error(class_pp: f64, shared_ri_ks: f64, private_ri_ks: f64) -> Option<f64> {
    largest(&[class_pp, 100.0 * shared_ri_ks, 100.0 * private_ri_ks])
}

/// One panel for each kernel and number of threads. The horizontal axis ends as in the paper: two
/// octaves after the last size at which a curve is above 0.5 %.
fn parallel_plots(run: &[ParallelCurvePoint]) -> TextForm {
    let panel = |kernel: &str, threads: usize| {
        let select = |points: &[ParallelCurvePoint]| -> Vec<ParallelCurvePoint> {
            points.iter().filter(|p| p.kernel == kernel && p.threads == threads).cloned().collect()
        };
        let (paper, run) = (select(reference::parallel_curves()), select(run));
        let above = paper.iter().chain(&run).filter(|p| p.hardware.max(p.model) > 0.005);
        let last = 4.0 * above.map(|p| p.cache_kib).fold(0.0, f64::max);
        let curves = |points: &[ParallelCurvePoint]| {
            let points = || points.iter().filter(|p| p.cache_kib <= last);
            if points().next().is_none() {
                return Vec::new();
            }
            vec![
                series("Real threads", false, points().map(|p| (p.cache_kib, p.hardware))),
                series("Prediction", true, points().map(|p| (p.cache_kib, p.model))),
            ]
        };
        let title = format!("{}, {threads} threads", pretty(kernel));
        Plot::over_cache_size(title, ("miss ratio", Scale::linear(0.0, 1.0)), curves(&paper), curves(&run))
    };
    plots(reference::parallel_rows().iter().map(|r| panel(&r.kernel, r.threads)).collect())
}

fn figure_9(env: &EnvInfo) -> Item {
    let (name, title) = ("Figure 9", "Miss-ratio curves of multithreaded kernels");
    let explanation = "Each kernel runs on pinned threads that record each access. The solid curve is the miss ratio of this record, the dashed curve is the prediction, and the first table gives the mean error between them. The sequence of the accesses from different threads changes a little between runs, and it is different on each processor. The paper used an AMD Ryzen AI MAX+ 395. The prediction assumes that all threads progress at the same speed, so other processors and other programs can increase the error. On each computer, the inputs of the prediction (private and shared accesses and their reuse intervals) must agree with the record, as the second table shows.";
    let loaded = first_with_output([RunMode::Full, RunMode::Quick], |mode| {
        let tables = dataset_work_dir(env, mode, DatasetId::ParallelHw).join("tables");
        let rows: Vec<MeasuredParallelRow> = read_rows(&tables.join("by-kernel-threads.csv"));
        let curves: Vec<ParallelCurvePoint> = read_rows(&tables.join("curves.csv"));
        (!rows.is_empty()).then_some((mode, rows, curves))
    });
    let guide = "Does each curve drop at the same cache sizes as in the paper? Is the prediction near the curve of the real threads?";
    let mut figures = vec![figure(env, DatasetId::ParallelHw, "parallel-hw-mrc", "Figure 9 in the paper", guide)];
    let curves = loaded.as_ref().map_or(&[][..], |(_, _, curves)| curves);
    if matches!(figures[0].run, RunFigure::Pending) || !curves.is_empty() {
        figures[0].text_form = parallel_plots(curves);
    }
    let Some((mode, measured, _)) = loaded else {
        return not_run(name, title, DatasetId::ParallelHw, explanation, figures);
    };
    let threads = parallel_threads_for(mode);
    let kernels = parallel_kernels_for(mode);
    let run_row = |kernel: &str, t: usize| measured.iter().find(|r| r.kernel == kernel && r.threads == t);
    let paper_row = |kernel: &str, t: usize| {
        reference::parallel_rows().iter().find(|r| r.kernel == kernel && r.threads == t)
    };
    let errors = |kernel: &str, t: usize| {
        (paper_row(kernel, t).map(|r| r.model_vs_hw_pp), run_row(kernel, t).and_then(|r| r.model_vs_hw_pp))
    };
    let table = |title: &str, cell: &dyn Fn(&str, usize) -> Cell| Table {
        title: title.to_string(),
        unit: Unit::Percent,
        columns: threads.iter().map(|t| format!("{t} threads")).collect(),
        rows: kernels
            .iter()
            .map(|(kernel, _)| Row {
                label: pretty(kernel),
                cells: threads.iter().map(|&t| cell(kernel, t)).collect(),
            })
            .collect(),
    };

    let mut error_table = table("Mean error of the prediction", &|kernel, t| {
        let (paper, run) = errors(kernel, t);
        Cell::checked(paper, run, PARALLEL_TOLERANCE_PP)
    });
    error_table.rows.push(Row {
        label: "Mean".to_string(),
        cells: threads
            .iter()
            .map(|&t| {
                let (paper, run): (Vec<f64>, Vec<f64>) = kernels
                    .iter()
                    .filter_map(|(kernel, _)| {
                        let (paper, run) = errors(kernel, t);
                        paper.zip(run)
                    })
                    .unzip();
                Cell::checked(mean(&paper), mean(&run), PARALLEL_TOLERANCE_PP)
            })
            .collect(),
    });
    let input_table = table("Largest difference between the inputs of the prediction and the record", &|kernel, t| {
        let paper = paper_row(kernel, t)
            .and_then(|r| largest_input_error(r.class_pp, r.shared_ri_ks, r.private_ri_ks));
        Cell::checked(paper, run_row(kernel, t).and_then(MeasuredParallelRow::input_error_pp), RATIO_TOLERANCE_PP)
    });

    let paper_processor =
        env.cpu_model.to_ascii_lowercase().contains(&PARALLEL_PROCESSOR.to_ascii_lowercase());
    let mut processor_differences = false;
    if !paper_processor {
        for cell in error_table.rows.iter_mut().flat_map(|r| &mut r.cells) {
            if cell.check == CellCheck::Differs {
                cell.check = CellCheck::Info;
                processor_differences = true;
            }
        }
    }
    let done = kernels
        .iter()
        .flat_map(|(kernel, _)| threads.iter().map(move |&t| (kernel, t)))
        .filter(|(kernel, t)| errors(kernel, *t).1.is_some())
        .count();
    let tables = vec![error_table, input_table];
    let status = match checked_status(&tables, done == kernels.len() * threads.len()) {
        Status::Agrees if processor_differences => Status::OtherProcessor,
        other => other,
    };
    Item {
        name,
        title,
        dataset: DatasetId::ParallelHw,
        status,
        mode: Some(mode),
        coverage: format!("{done} of 18 configurations."),
        explanation: explanation.to_string(),
        tables,
        figures,
    }
}

// ----------------------------------------------------------------------------------------------
// Times: Figure 10 and Table 3
// ----------------------------------------------------------------------------------------------

#[derive(Deserialize)]
struct SymbolicSeconds {
    derivation_seconds: f64,
    instantiation_seconds: f64,
    assoc_seconds: f64,
}

#[derive(Deserialize)]
struct QueryLatency {
    suite: String,
    kernel: String,
    nanoseconds: f64,
}

struct Times {
    mode: RunMode,
    derivation: Vec<f64>,
    instantiation: Vec<f64>,
    assoc: Vec<f64>,
    /// Seconds of one warm query, for each PolyBench kernel of the derivation times.
    query: Vec<f64>,
}

impl Times {
    fn load(env: &EnvInfo) -> Option<Self> {
        first_with_output([RunMode::Full, RunMode::Quick], |mode| {
            let results = dataset_work_dir(env, mode, DatasetId::Cost).join("results");
            let rows: Vec<SymbolicSeconds> = read_rows(&results.join("symbolic-polybench.csv"));
            let query: Vec<QueryLatency> = read_rows(&results.join("query-latency.csv"));
            (!rows.is_empty()).then(|| Self {
                mode,
                derivation: rows.iter().map(|r| r.derivation_seconds).collect(),
                instantiation: rows.iter().map(|r| r.instantiation_seconds).collect(),
                assoc: rows.iter().map(|r| r.assoc_seconds).collect(),
                query: query
                    .iter()
                    .filter(|q| q.suite == "polybench" && symbolic_kernels_for(mode).contains(&q.kernel.as_str()))
                    .map(|q| q.nanoseconds * 1e-9)
                    .collect(),
            })
        })
    }

    fn status(&self) -> Status {
        if self.derivation.len() == symbolic_kernels_for(self.mode).len() {
            Status::Timing
        } else {
            Status::Incomplete
        }
    }

    fn coverage(&self) -> String {
        format!(
            "{} of {} PolyBench kernels with symbolic loop bounds, all threads.",
            self.derivation.len(),
            symbolic_kernels_for(RunMode::Full).len()
        )
    }
}

fn figure_10(env: &EnvInfo) -> Item {
    let (name, title) = ("Figure 10", "Time of each workflow stage");
    let explanation = "The paper gives medians over PolyBench, Einsum, fusion and unroll-and-jam kernels on an AMD EPYC 7773X with 128 hardware threads. This run times the PolyBench kernels with symbolic loop bounds on all threads of this machine, so the medians are not over the same kernels. In the figures, each point is a kernel and the black bar is the median. The other kernel families, the sequential runs and the thread-scaling stage are not repeated.";
    let guide = "Compare with the orange PolyBench row of the paper. Do the times have the same order of magnitude?";
    let figures = vec![Figure {
        text_form: TextForm::Table("Do the times have the same order of magnitude as in the paper?"),
        ..figure(env, DatasetId::Cost, "stage-times", "Figure 10 in the paper", guide)
    }];
    let Some(times) = Times::load(env) else {
        return not_run(name, title, DatasetId::Cost, explanation, figures);
    };
    let row = |label: &str, paper: (f64, f64), run: &[f64]| Row {
        label: label.to_string(),
        cells: vec![Cell::info(Some(paper.1), median(run))],
    };
    Item {
        name,
        title,
        dataset: DatasetId::Cost,
        status: times.status(),
        mode: Some(times.mode),
        coverage: times.coverage(),
        explanation: explanation.to_string(),
        tables: vec![Table {
            title: "Median time".to_string(),
            unit: Unit::Seconds,
            columns: vec!["All threads".to_string()],
            rows: vec![
                row("Derivation", paper_times::DERIVATION_MEDIAN, &times.derivation),
                row("Instantiation", paper_times::INSTANTIATION_MEDIAN, &times.instantiation),
                row("12-way associativity", paper_times::ASSOC_MEDIAN, &times.assoc),
            ],
        }],
        figures,
    }
}

fn table_3(env: &EnvInfo) -> Item {
    let (name, title) = ("Table 3", "Comparison with PolyCache and simulation");
    let explanation = format!(
        "This artifact does not run PolyCache. The paper uses the times that the PolyCache authors published (Bao et al., POPL 2018): {} s mean, {} s median, {} to {} s, on a 2.67 GHz Intel Xeon E5640. PolyCache analyzes one cache configuration of a program with constant loop bounds. AutoLALA derives one symbolic model, and then evaluates it for each configuration. The single-thread times of the paper are not repeated.",
        polycache::MEAN_SECONDS,
        polycache::MEDIAN_SECONDS,
        polycache::MIN_SECONDS,
        polycache::MAX_SECONDS
    );
    let Some(times) = Times::load(env) else {
        return not_run(name, title, DatasetId::Cost, &explanation, Vec::new());
    };
    let row = |label: &str, paper: f64, run: Option<f64>| Row {
        label: label.to_string(),
        cells: vec![Cell::info(Some(paper), run)],
    };
    let mut explanation = explanation;
    if let (Some(derive), Some(query)) = (mean(&times.derivation), mean(&times.query)) {
        let _ = write!(
            explanation,
            " On this machine, the mean derivation takes {} once for all configurations, and each further cache size takes {}. The published PolyCache mean for one configuration is {:.1} times the derivation time. The machines are different.",
            format_seconds(derive),
            format_seconds(query),
            polycache::MEAN_SECONDS / derive
        );
    }
    Item {
        name,
        title,
        dataset: DatasetId::Cost,
        status: times.status(),
        mode: Some(times.mode),
        coverage: times.coverage(),
        explanation,
        tables: vec![
            Table {
                title: "AutoLALA".to_string(),
                unit: Unit::Seconds,
                columns: vec!["All threads".to_string()],
                rows: vec![
                    row("Symbolic derivation, mean", paper_times::DERIVATION_MEAN.1, mean(&times.derivation)),
                    row("Miss-ratio curve, mean", paper_times::INSTANTIATION_MEAN.1, mean(&times.instantiation)),
                    row("One cache size, mean", paper_times::QUERY.0, mean(&times.query)),
                    row("One cache size, largest", paper_times::QUERY.1, largest(&times.query)),
                ],
            },
            Table {
                title: "PolyCache, published values".to_string(),
                unit: Unit::Seconds,
                columns: vec!["One configuration".to_string()],
                rows: vec![
                    row("Mean", polycache::MEAN_SECONDS, None),
                    row("Median", polycache::MEDIAN_SECONDS, None),
                ],
            },
        ],
        figures: Vec::new(),
    }
}

// ----------------------------------------------------------------------------------------------
// Hardware counters: Figure 11
// ----------------------------------------------------------------------------------------------

#[derive(Deserialize)]
struct MeasuredHardwareRow {
    suite: String,
    kernel: String,
    hw_refill_ratio: Option<f64>,
    hw_refills: Option<f64>,
    modulo4_sim: Option<f64>,
    pred_4way: Option<f64>,
    /// `measured` on the machine of this run, or taken from the `authors`.
    #[serde(default)]
    hw_source: String,
}

/// The paper keeps programs with at least this many L1D refills.
const MIN_REFILLS: f64 = 600_000.0;

fn figure_11(env: &EnvInfo) -> Item {
    let (name, title) = ("Figure 11", "Hardware counters, simulation and prediction");
    let explanation = "L1D refill ratio of a Cortex-X925 core (64 KiB, 4 ways) next to a 4-way simulation with the set index of the hardware and the 4-way prediction. The figure in the paper shows 18 programs that were compiled from the PolyBench C sources. This artifact measures 32 kernels and keeps those with at least 600,000 refills, so the two figures do not contain the same programs. The first figure and the table compare this run with the authors' data for the same kernels. On a computer without a Cortex-X925, the hardware values in the figure of this run are also from the authors.";
    let loaded = first_with_output([RunMode::Full, RunMode::Quick], |mode| {
        let path = dataset_work_dir(env, mode, DatasetId::HwCounters)
            .join("results")
            .join("comparison.csv");
        let rows: Vec<MeasuredHardwareRow> = read_rows(&path);
        (!rows.is_empty()).then_some((mode, rows))
    });
    let figures = vec![
        Figure {
            text_form: TextForm::Table("Does each kernel have the same values in this run and in the authors' data?"),
            ..figure(
                env,
                DatasetId::HwCounters,
                "hw-vs-sim",
                "Authors' data",
                "Do the marks of each kernel have the same positions in both figures?",
            )
        },
        Figure {
            id: "hw-counters-paper",
            origin: "Figure 11 in the paper".to_string(),
            guide: "This artifact does not run the programs of this figure. Is the hardware as near to the simulation as in the other figure?",
            run: RunFigure::NotMade,
            text_form: TextForm::Picture,
        },
    ];
    let Some((mode, measured)) = loaded else {
        return not_run(name, title, DatasetId::HwCounters, explanation, figures);
    };
    // The authors' counters are a copy of the reference and prove nothing.
    let measured_here = measured.iter().all(|r| r.hw_source == "measured");
    let hardware_cell = |paper: Option<f64>, run: Option<f64>| {
        if measured_here {
            Cell::checked(paper, run, HARDWARE_TOLERANCE_PP)
        } else {
            Cell::info(paper, None)
        }
    };
    let percent = |v: Option<f64>| v.map(|v| 100.0 * v);
    let mut rows = Vec::new();
    let mut complete = 0;
    let expected = kernels_for(DatasetId::HwCounters, mode);
    for (suite, kernel) in &expected {
        let Some(run) = measured.iter().find(|r| &r.suite == suite && &r.kernel == kernel) else {
            continue;
        };
        complete += usize::from(run.modulo4_sim.is_some() && run.pred_4way.is_some());
        let paper = reference::hardware_rows()
            .iter()
            .find(|r| &r.suite == suite && &r.kernel == kernel);
        let refills = run.hw_refills.or(paper.and_then(|p| p.hw_refills));
        if refills.is_none_or(|n| n < MIN_REFILLS) {
            continue;
        }
        rows.push(Row {
            label: pretty(kernel),
            cells: vec![
                hardware_cell(percent(paper.and_then(|p| p.hw_refill_ratio)), percent(run.hw_refill_ratio)),
                Cell::checked(percent(paper.map(|p| p.modulo4_sim)), percent(run.modulo4_sim), RATIO_TOLERANCE_PP),
                Cell::checked(percent(paper.map(|p| p.pred_4way)), percent(run.pred_4way), RATIO_TOLERANCE_PP),
            ],
        });
    }
    let shown = rows.len();
    let tables = vec![Table {
        title: "Miss ratio".to_string(),
        unit: Unit::Percent,
        columns: ["Hardware", "4-way simulation", "4-way prediction"].map(str::to_string).to_vec(),
        rows,
    }];
    let status = match checked_status(&tables, complete == expected.len()) {
        Status::Agrees if !measured_here => Status::AuthorData,
        other => other,
    };
    Item {
        name,
        title,
        dataset: DatasetId::HwCounters,
        status,
        mode: Some(mode),
        coverage: format!("{complete} of {} kernels, {shown} with enough refills.", kernels_for(DatasetId::HwCounters, RunMode::Full).len()),
        explanation: explanation.to_string(),
        tables,
        figures,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env(work_dir: &Path) -> EnvInfo {
        EnvInfo { work_dir: work_dir.to_path_buf(), ..EnvInfo::for_tests() }
    }

    fn write(path: &Path, text: &str) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, text).unwrap();
    }

    #[test]
    fn an_empty_work_directory_reports_every_item_as_not_run() {
        let dir = tempfile::tempdir().unwrap();
        let report = Report::build(&env(dir.path()));
        assert_eq!(report.count(Status::NotRun), report.items.len());
        let html = report.write(&dir.path().join("report")).unwrap();
        assert!(fs::read_to_string(html).unwrap().contains("Table 4"));
    }

    #[test]
    fn the_figure_of_the_quick_check_stays_until_the_full_run_has_one() {
        let dir = tempfile::tempdir().unwrap();
        let env = env(dir.path());
        let caption = || figure_8(&env).figures[0].run.caption();
        assert_eq!(caption(), "This run");
        for (mode, expected) in [(RunMode::Quick, "This run, quick"), (RunMode::Full, "This run, full")] {
            write(&dataset_work_dir(&env, mode, DatasetId::Associativity).join("figures/assoc-scatter.png"), "");
            assert!(caption().starts_with(expected), "{}", caption());
        }
        let html = Report::build(&env).to_html();
        let section = &html[html.find("<h2>Figure 8").unwrap()..];
        assert!(section.find("run-assoc-scatter.png").unwrap() < section.find("Automatic check").unwrap());
    }

    fn assoc_csv(shift: f64) -> String {
        let mut csv = "suite,kernel,assoc,sets,predicted,dinero\n".to_string();
        for p in reference::assoc_points() {
            let _ = writeln!(csv, "{},{},{},{},{},{}", p.suite, p.kernel, p.assoc, p.sets, p.predicted + shift, p.simulated);
        }
        csv
    }

    #[test]
    fn associativity_agrees_with_its_own_reference_and_a_shift_is_reported() {
        let dir = tempfile::tempdir().unwrap();
        let env = env(dir.path());
        let points = dataset_work_dir(&env, RunMode::Full, DatasetId::Associativity).join("tables/points.csv");
        write(&points, &assoc_csv(0.0));
        assert_eq!(table_5(&env).status, Status::Agrees);
        assert_eq!(figure_8(&env).status, Status::Agrees);

        write(&points, &assoc_csv(0.01));
        assert_eq!(table_5(&env).status, Status::Differs);

        let half: String = assoc_csv(0.0).lines().take(801).map(|l| format!("{l}\n")).collect();
        write(&points, &half);
        assert_eq!(table_5(&env).status, Status::Incomplete);
    }

    #[test]
    fn a_different_processor_can_change_the_thread_error_but_not_the_inputs() {
        let dir = tempfile::tempdir().unwrap();
        let other = env(dir.path());
        let paper = EnvInfo { cpu_model: "AMD RYZEN AI MAX+ 395 w/ Radeon 8060S".to_string(), ..other.clone() };
        let table = dataset_work_dir(&other, RunMode::Full, DatasetId::ParallelHw).join("tables/by-kernel-threads.csv");
        let results = |error_shift: f64, class_pp: f64| {
            let mut csv = "kernel,threads,model_vs_hw_pp,class_pp,shared_ri_ks,private_ri_ks\n".to_string();
            for r in reference::parallel_rows() {
                let _ = writeln!(csv, "{},{},{},{class_pp},0,0", r.kernel, r.threads, r.model_vs_hw_pp + error_shift);
            }
            write(&table, &csv);
            (figure_9(&paper).status, figure_9(&other).status)
        };
        assert_eq!(results(0.1, 0.0), (Status::Agrees, Status::Agrees));
        assert_eq!(results(1.0, 0.0), (Status::Differs, Status::OtherProcessor));
        assert_eq!(results(1.0, 1.0), (Status::Differs, Status::Differs));
    }

    #[test]
    fn hardware_values_are_not_claimed_without_the_counters() {
        let dir = tempfile::tempdir().unwrap();
        let env = env(dir.path());
        let mut csv = "suite,kernel,hw_refill_ratio,hw_refills,modulo4_sim,pred_4way\n".to_string();
        for r in reference::hardware_rows() {
            let _ = writeln!(csv, "{},{},{},{},{},{}", r.suite, r.kernel, r.hw_refill_ratio.unwrap(), r.hw_refills.unwrap(), r.modulo4_sim, r.pred_4way);
        }
        write(
            &dataset_work_dir(&env, RunMode::Full, DatasetId::HwCounters).join("results/comparison.csv"),
            &csv,
        );
        let item = figure_11(&env);
        assert_eq!(item.status, Status::AuthorData);
        assert_eq!(item.tables[0].rows.len(), 18);
        assert!(item.tables[0].rows.iter().all(|r| r.cells[0].measured.is_none()));
    }

    #[test]
    fn percentiles_match_the_published_table() {
        let errors: Vec<f64> = reference::accuracy_points()
            .iter()
            .filter(|p| p.suite == "einsum" && p.simulator == "cachegrind" && p.cache_bytes >= 1024)
            .map(AccuracyPoint::error_pp)
            .collect();
        assert!((percentile_90(&errors).unwrap() - 0.2665).abs() < 1e-4);
        assert!((median(&errors).unwrap() - 0.0002).abs() < 1e-4);
    }
}
