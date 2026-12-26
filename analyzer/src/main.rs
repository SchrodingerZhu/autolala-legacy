use anyhow::anyhow;
use barvinok::ContextRef as BContext;
use barvinok::constraint::Constraint;
use barvinok::local_space::LocalSpace;
use melior::Context as MContext;
use melior::ir::{BlockLike, Module, OperationRef, RegionLike, operation::OperationLike};
use palc::{Parser, Subcommand};
use plotters::prelude::IntoDrawingArea;
use raffine::Context as RContext;
use raffine::{DominanceInfo, tree::Tree};
use std::num::NonZero;
use std::{collections::HashMap, io::Read, path::PathBuf};
use tracing::{debug, error, info};
mod demo_dump;
mod isl;
mod parallel;
mod polygeist;
mod salt;
mod utils;

use utils::create_table;
struct AnalysisContext<'a> {
    rcontext: RContext,
    bcontext: BContext<'a>,
}

impl<'a> AnalysisContext<'a>
where
    Self: 'a,
{
    fn start<F, R>(f: F) -> R
    where
        F: for<'x> FnOnce(AnalysisContext<'x>) -> R,
    {
        let rcontext = RContext::new();
        barvinok::Context::new().scope(move |bcontext| {
            let context = AnalysisContext { rcontext, bcontext };
            f(context)
        })
    }
    fn start_with_args<S: AsRef<str>, F, R>(args: &[S], f: F) -> anyhow::Result<R>
    where
        F: for<'x> FnOnce(AnalysisContext<'x>) -> anyhow::Result<R>,
    {
        let rcontext = RContext::new();
        unsafe { barvinok::Context::from_args(args.iter().map(|x| x.as_ref()))? }.scope(
            move |bcontext| {
                let context = AnalysisContext { rcontext, bcontext };
                f(context)
            },
        )
    }
    fn rcontext(&self) -> &RContext {
        &self.rcontext
    }
    fn bcontext(&self) -> BContext<'a> {
        self.bcontext
    }
    fn mcontext(&self) -> &MContext {
        self.rcontext.mlir_context()
    }
}

#[derive(Debug, Subcommand)]
enum Method {
    /// Use the Barvinok library to compute the polyhedral model
    Barvinok {
        #[arg(short = 'B', long)]
        /// barvinok options
        barvinok_arg: Vec<String>,
        #[arg(short = 'b', long, default_value = "1")]
        block_size: usize,
        #[arg(short = 'l', long)]
        symbol_lowerbound: Vec<i32>,
        #[arg(long)]
        infinite_repeat: bool,
        #[arg(short = 's', long, default_value = "1")]
        num_sets: NonZero<usize>,
        /// Abort isl computations after this many operations (0 = unlimited).
        /// The default keeps the historical unlimited behavior.
        #[arg(long, default_value = "0")]
        max_operations: usize,
        #[arg(long)]
        /// path to save the raw distribution bincode
        save_distro: Option<PathBuf>,
        /// Nesting level of the loop to model as `omp parallel for`
        /// (outermost is 0). Without this the analysis is sequential.
        #[arg(short = 'P', long)]
        parallel_loop_depth: Option<usize>,
        /// Thread count for the parallel model.
        #[arg(short = 'T', long, default_value = "1")]
        threads: NonZero<u32>,
        /// `schedule(static, chunk)` chunk size. Defaults to
        /// `ceil(trip / threads)`, OpenMP's own `schedule(static)`, when the
        /// parallel loop's bounds are compile-time constants.
        #[arg(short = 'C', long)]
        chunk: Option<NonZero<i64>>,
        /// Equal-probability buckets used to discretize the racetrack law.
        #[arg(long, default_value = "512")]
        racetrack_bins: NonZero<usize>,
        /// Tail mass below which a negative-binomial expansion stops.
        #[arg(long, default_value = "1e-12")]
        nbd_epsilon: f64,
        /// Reuse intervals at or below this use the negative binomial; longer
        /// ones use the concentrated law. Defaults to Theorem 3.1's bound.
        #[arg(long)]
        short_ri_bound: Option<f64>,
        /// Reuse the reuse-interval distribution from a previous `--json`
        /// report instead of re-deriving it, and apply the CRI laws at
        /// `--threads`. No polyhedral work is done.
        ///
        /// This is the parametric-in-`T` path: at a fixed chunk the extracted
        /// distribution does not depend on the thread count, so one derivation
        /// serves every `T`. It assumes each shared datum is touched by all `T`
        /// threads, which is what PLUSS assumes; run without this flag to get
        /// the measured sharing degree instead.
        #[arg(long)]
        scale_from: Option<PathBuf>,
        /// How a non-intercepted reuse window's dilation is distributed:
        /// `hybrid` (the default) uses the negative binomial below the
        /// Theorem 3.1 bound and the shifted Gamma above it; `nbd` collapses to
        /// a point mass above the bound instead; `gamma` uses the continuous
        /// law at every reuse length.
        #[arg(long, default_value = "hybrid")]
        dilation: String,
    },
    /// Use the PerfectTiling algorithm to compute the polyhedral model
    Salt {
        #[arg(short = 'b', long)]
        /// block size, if not specified, it will be represented symbolically
        block_size: Option<usize>,
    },
    /// Internal worker of the barvinok method: builds and counts the reuse
    /// windows of one disjunct of the immediate-predecessor map (files hold
    /// isl text). The analyzer spawns one per disjunct, because barvinok's
    /// counting (PolyLib) keeps global state and cannot run on two threads
    /// of one process.
    CountWindow {
        #[arg(long)]
        part: PathBuf,
        #[arg(long)]
        lt: PathBuf,
        #[arg(long)]
        ge: PathBuf,
        #[arg(long)]
        restrict: Option<PathBuf>,
        #[arg(short = 'B', long)]
        barvinok_arg: Vec<String>,
        #[arg(long, default_value = "0")]
        max_operations: usize,
    },
}

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[derive(Debug, Parser)]
struct Options {
    /// The input file to process
    /// If not specified, the input will be read from stdin
    #[arg(short, long)]
    input: Option<PathBuf>,

    /// The output file to write
    /// If not specified, the output will be written to stdout
    #[arg(short, long)]
    output: Option<PathBuf>,

    /// name of the target function to extract
    /// if not specified, the program will try to find first function
    #[arg(short = 'f', long)]
    target_function: Option<String>,

    /// target affine loop attribute
    /// if not specified, the program will try to find first affine loop in the function
    #[arg(short = 'l', long)]
    target_affine_loop: Option<String>,

    /// Miss ratio curve output path
    #[arg(short = 'm', long)]
    miss_ratio_curve: Option<PathBuf>,

    /// Miss ratio curve width
    /// if not specified, the default value is 800
    #[arg(short = 'W', long, default_value = "800")]
    miss_ratio_curve_width: u32,

    /// Miss ratio curve height
    /// if not specified, the default value is 600
    #[arg(short = 'H', long, default_value = "600")]
    miss_ratio_curve_height: u32,

    /// Use bincode encoded output
    /// Requires output file to be specified
    #[arg(long)]
    json: bool,

    #[arg(short = 'A', long, default_value = "1")]
    associativity: NonZero<usize>,

    /// method to use for polyhedral model computation
    #[command(subcommand)]
    method: Method,

    #[arg(long)]
    start_from_loop: bool,

    /// Treat the input as C source: lower it with Polygeist's `cgeist`
    /// (resolved from PATH) before analysis. Implied when --input ends in
    /// .c/.cc/.cpp/.cxx. Requires --input (cgeist reads a file).
    #[arg(long)]
    c_input: bool,

    /// Dump live intermediate derivation artifacts as JSON for step-by-step inspection.
    #[arg(long)]
    dump_steps: Option<PathBuf>,
}

impl Options {
    fn wants_c_input(&self) -> bool {
        self.c_input
            || self
                .input
                .as_ref()
                .and_then(|p| p.extension())
                .and_then(|e| e.to_str())
                .is_some_and(|e| matches!(e, "c" | "cc" | "cpp" | "cxx"))
    }
}

/// Reads the analysis input as MLIR text; for C input, runs the Polygeist
/// bridge first. Returns the text and whether it came from Polygeist (in
/// which case the parsed module still carries foreign attributes to strip).
fn obtain_mlir_source(options: &Options, reader: &mut dyn Read) -> anyhow::Result<(String, bool)> {
    if options.wants_c_input() {
        let path = options
            .input
            .as_ref()
            .ok_or_else(|| anyhow!("--c-input requires --input: cgeist reads a file, not stdin"))?;
        let text = polygeist::run_polygeist(path, options.target_function.as_deref())
            .map_err(|e| anyhow!("polygeist bridge failed: {e}"))?;
        debug!("Polygeist produced {} bytes of MLIR", text.len());
        Ok((text, true))
    } else {
        let mut source = String::new();
        let bytes = reader.read_to_string(&mut source)?;
        debug!("Read {} bytes", bytes);
        Ok((source, false))
    }
}

fn extract_target<'bctx, 'ctx, 'dom>(
    module: &'ctx Module<'ctx>,
    options: &Options,
    context: &'ctx AnalysisContext<'bctx>,
    dom: &'ctx DominanceInfo<'ctx>,
) -> anyhow::Result<&'ctx Tree<'ctx>>
where
    'bctx: 'ctx,
{
    let body = module.body();
    fn locate_function<'a, 'b, F>(
        cursor: Option<OperationRef<'a, 'b>>,
        options: &'_ Options,
        conti: F,
    ) -> anyhow::Result<&'a Tree<'a>>
    where
        F: for<'c> FnOnce(OperationRef<'a, 'c>) -> anyhow::Result<&'a Tree<'a>>,
    {
        let Some(op) = cursor else {
            return Err(anyhow!("No operation found"));
        };
        if op.name().as_string_ref().as_str()? == "func.func" {
            if let Some(name) = options.target_function.as_deref() {
                let sym_name = op.attribute("sym_name")?;
                debug!("Checking function: {}", sym_name);
                if sym_name.to_string().trim_matches('"') == name {
                    debug!("Found target function: {}", name);
                    return conti(op);
                }
            } else {
                return conti(op);
            }
        }
        locate_function(op.next_in_block(), options, conti)
    }
    fn locate_loop<'a, 'b, F>(
        cursor: Option<OperationRef<'a, 'b>>,
        options: &'_ Options,
        conti: F,
    ) -> anyhow::Result<&'a Tree<'a>>
    where
        F: for<'c> FnOnce(OperationRef<'a, 'c>) -> anyhow::Result<&'a Tree<'a>>,
    {
        let Some(op) = cursor else {
            return Err(anyhow!("No operation found"));
        };
        if op.name().as_string_ref().as_str()? == "affine.for" {
            if let Some(name) = options.target_affine_loop.as_deref() {
                if op.has_attribute(name) {
                    debug!("Found target affine loop: {}", name);
                    return conti(op);
                }
            } else {
                return conti(op);
            }
        }
        locate_loop(op.next_in_block(), options, conti)
    }

    let cursor = body.first_operation();
    locate_function(cursor, options, move |func| {
        let cursor = func
            .region(0)?
            .first_block()
            .ok_or_else(|| anyhow!("function does not have block"))?
            .first_operation();
        if options.start_from_loop || options.target_affine_loop.is_some() {
            return locate_loop(cursor, options, move |for_loop| {
                Ok(context.rcontext().build_tree(for_loop, dom, true)?)
            });
        } else {
            Ok(context.rcontext().build_func_tree(func, dom, true)?)
        }
    })
}

fn parse_dilation(text: &str) -> anyhow::Result<parallel::DilationLaw> {
    match text.trim() {
        "nbd" | "negative-binomial" => Ok(parallel::DilationLaw::NegativeBinomial),
        "gamma" => Ok(parallel::DilationLaw::Gamma),
        "hybrid" => Ok(parallel::DilationLaw::Hybrid),
        "beta" => Ok(parallel::DilationLaw::Beta),
        other => Err(anyhow!(
            "unknown dilation law `{other}`; expected nbd, gamma, hybrid or beta"
        )),
    }
}

fn main_entry() -> anyhow::Result<()> {
    let options = Options::parse();

    let mut reader = match options.input.as_ref() {
        Some(path) => {
            debug!("Opening input file: {}", path.display());
            Box::new(std::fs::File::open(path)?) as Box<dyn Read>
        }
        None => {
            debug!("Reading from stdin");
            Box::new(std::io::stdin()) as Box<dyn Read>
        }
    };

    // Buffered: serde_json issues one write per token, and the parallel
    // report can run to hundreds of megabytes -- unbuffered onto a disk that
    // took minutes, more than the analysis itself.
    let mut writer = match options.output.as_ref() {
        Some(path) => {
            debug!("Opening output file: {}", path.display());
            Box::new(std::io::BufWriter::new(std::fs::File::create(path)?)) as Box<dyn std::io::Write>
        }
        None => {
            debug!("Writing to stdout");
            Box::new(std::io::BufWriter::new(std::io::stdout())) as Box<dyn std::io::Write>
        }
    };

    let start_time = std::time::Instant::now();

    let outcome = match &options.method {
        Method::CountWindow {
            part,
            lt,
            ge,
            restrict,
            barvinok_arg,
            max_operations,
        } => {
            let read = |path: &PathBuf| std::fs::read_to_string(path);
            let restrict = restrict.as_ref().map(read).transpose()?;
            let (support, values) = isl::count_reuse_window_part(
                &read(part)?,
                &read(lt)?,
                &read(ge)?,
                restrict.as_deref(),
                barvinok_arg,
                *max_operations,
            )?;
            writeln!(writer, "{support}")?;
            writeln!(writer, "{values}")?;
            Ok(())
        }
        Method::Barvinok {
            barvinok_arg,
            block_size,
            symbol_lowerbound,
            infinite_repeat,
            num_sets,
            max_operations,
            save_distro,
            parallel_loop_depth,
            threads,
            chunk,
            racetrack_bins,
            nbd_epsilon,
            short_ri_bound,
            scale_from,
            dilation,
        } => AnalysisContext::start_with_args(barvinok_arg.as_slice(), |context| {
            let context = &context;
            // The parametric path: no MLIR, no barvinok, just the closed-form
            // laws over a distribution derived once at some other thread count.
            if let Some(path) = scale_from {
                let short_bound = match short_ri_bound {
                    Some(bound) => *bound,
                    None => parallel::ShortBound::default().value()?,
                };
                let report = parallel::rescale(
                    path,
                    threads.get(),
                    &parallel::CriKnobs {
                        short_bound,
                        racetrack_bins: racetrack_bins.get(),
                        nbd_epsilon: *nbd_epsilon,
                        dilation: parse_dilation(dilation)?,
                    },
                )?;
                let mut curve = denning::MissRatioCurve::new(&report.support);
                if options.associativity.get() > 1 {
                    curve = curve.compute_assoc(options.associativity.get());
                }
                if options.json {
                    let output = serde_json::json!({
                        "parallel": &report,
                        "miss_ratio_curve": &curve,
                        "total_count": &report.total_count,
                        "elapsed_seconds": start_time.elapsed().as_secs_f64(),
                    });
                    writeln!(writer, "{output}")?;
                } else {
                    writeln!(
                        writer,
                        "rescaled to {} thread(s) from {} without re-deriving the distribution",
                        report.threads,
                        path.display()
                    )?;
                }
                return Ok(());
            }
            context.bcontext().set_max_operations(*max_operations);
            isl::configure_counting(barvinok_arg, *max_operations);
            let mlir_parse_started = std::time::Instant::now();
            let (source, from_c) = obtain_mlir_source(&options, &mut reader)?;
            if from_c {
                context.mcontext().set_allow_unregistered_dialects(true);
            }
            let module = Module::parse(context.mcontext(), &source)
                .ok_or_else(|| anyhow!("Failed to parse module"))?;
            if from_c {
                polygeist::strip_module(&module);
            }
            debug!("Parsed module: {}", module.as_operation());
            let dom = DominanceInfo::new(&module);
            let tree = extract_target(&module, &options, context, &dom)?;
            debug!("Extracted tree: {}", tree);
            let mlir_parse_ms = mlir_parse_started.elapsed().as_secs_f64() * 1000.0;
            let dump_input_mlir = options.dump_steps.as_ref().map(|_| source.clone());
            let dump_extracted_tree = options.dump_steps.as_ref().map(|_| format!("{tree}"));
            let (max_param, _) = utils::get_max_param_ivar(tree)?;
            // Everything from here to the reuse counts is the symbolic
            // derivation; it is timed as one phase, split across this
            // lowering and `parallel::analyze`.
            let lowering_started = std::time::Instant::now();
            let mut space = isl::get_timestamp_space((max_param + 1).try_into()?, context, tree)?;
            let local_space: LocalSpace = space.get_space()?.try_into()?;
            for (idx, bound) in symbol_lowerbound.iter().enumerate() {
                let bound = *bound;
                debug!("Setting lower bound for symbol {idx} >= {bound}");
                let constraint = Constraint::new_inequality(local_space.clone())?
                    .set_coefficient_si(barvinok::DimType::Param, idx as i32, 1)?
                    .set_constant_si(-bound)?;
                space = space.add_constraint(constraint)?;
            }
            let dump_ts_raw = options.dump_steps.as_ref().map(|_| format!("{space:?}"));
            if *infinite_repeat {
                // Run-twice method: instead of a symbolic repeat count R
                // (whose portions needed L'Hôpital limits), materialize one
                // extra period by prepending a timestamp dim bounded to
                // [0, 2). The second copy (leading dim == 1) observes a full
                // prior period, so its reuse intervals are the steady-state
                // ones, including period-boundary wraparound reuses.
                space = space.insert_dims(barvinok::DimType::Out, 0, 1)?;
                let local_space: LocalSpace = space.get_space()?.try_into()?;
                let lb = Constraint::new_inequality(local_space.clone())?.set_coefficient_si(
                    barvinok::DimType::Out,
                    0,
                    1,
                )?;
                let ub = Constraint::new_inequality(local_space.clone())?
                    .set_coefficient_si(barvinok::DimType::Out, 0, -1)?
                    .set_constant_si(1)?;
                space = space.add_constraint(lb)?.add_constraint(ub)?;
                debug!("space with infinite repeat: {space:?}");
            }
            // Model one loop as `omp parallel for` by materializing the
            // owning thread as timestamp dimension 0. Done here, before
            // `ensure_set_name`, so it follows the same insert-then-name order
            // the run-twice path above uses.
            let parallel_spec = match parallel_loop_depth {
                None => None,
                Some(loop_level) => {
                    if *infinite_repeat {
                        return Err(anyhow!(
                            "--parallel-loop-depth and --infinite-repeat both prepend a timestamp \
                             dimension and have not been validated together"
                        ));
                    }
                    let threads = threads.get();
                    let chunk = match chunk {
                        Some(chunk) => chunk.get(),
                        None => {
                            let trip = parallel::constant_trip_count(tree, *loop_level)
                                .ok_or_else(|| anyhow!(
                                    "the loop at nesting level {loop_level} has symbolic bounds, \
                                     so the default chunk `ceil(trip / threads)` cannot be \
                                     resolved; pass --chunk explicitly"
                                ))?;
                            (trip + i64::from(threads) - 1)
                                .div_euclid(i64::from(threads))
                                .max(1)
                        }
                    };
                    let spec = parallel::ParallelSpec {
                        loop_level: *loop_level,
                        threads,
                        chunk,
                    };
                    let ts_dim = parallel::timestamp_dim_of_loop(tree, spec.loop_level)?;
                    info!(
                        "modeling loop level {} (timestamp dim {ts_dim}) as parallel over {} \
                         thread(s), schedule(static, {})",
                        spec.loop_level, spec.threads, spec.chunk
                    );
                    let (extended, thread_dim) =
                        parallel::add_thread_dim(space, ts_dim, &spec)?;
                    space = extended;
                    Some((spec, thread_dim))
                }
            };
            space = isl::ensure_set_name(space)?;
            let mut access_map = isl::get_access_map(
                (max_param + 1).try_into()?,
                context,
                tree,
                *block_size,
                *num_sets,
            )?;
            if *infinite_repeat {
                // The repeat dim carries no constraints here; intersecting
                // with the timestamp space below bounds it to [0, 2).
                access_map = access_map.insert_dims(barvinok::DimType::In, 0, 1)?;
            }
            if parallel_spec.is_some() {
                // Same story for the thread dim: unconstrained here, pinned by
                // the intersection with the timestamp space below. Appended
                // last, matching where `add_thread_dim` put it.
                let in_dims = access_map.get_space()?.dim(barvinok::DimType::In)?;
                access_map = access_map
                    .insert_dims(barvinok::DimType::In, in_dims, 1)?
                    .set_dim_name(
                        barvinok::DimType::In,
                        in_dims,
                        parallel::THREAD_DIM_NAME,
                    )?;
            }
            let access_map = isl::ensure_map_domain_name(access_map)?;
            let access_map = access_map.intersect_domain(space.clone())?;
            let isl_spaces_ms = lowering_started.elapsed().as_secs_f64() * 1000.0;
            let dump_ts_final = options.dump_steps.as_ref().map(|_| format!("{space:?}"));
            let dump_access_map = options.dump_steps.as_ref().map(|_| format!("{access_map:?}"));

            if let Some((spec, thread_dim)) = &parallel_spec {
                let short_bound = match short_ri_bound {
                    Some(bound) => *bound,
                    None => parallel::ShortBound::default().value()?,
                };
                let knobs = parallel::CriKnobs {
                    short_bound,
                    racetrack_bins: racetrack_bins.get(),
                    nbd_epsilon: *nbd_epsilon,
                    dilation: parse_dilation(dilation)?,
                };
                let lowering_seconds = lowering_started.elapsed().as_secs_f64();
                let report = parallel::analyze(
                    space.clone(),
                    access_map.clone(),
                    *thread_dim,
                    spec,
                    &knobs,
                )?;
                // The lowering above ran before `analyze` started its own
                // clock, so the derivation phase is the two added together.
                let derivation_seconds = lowering_seconds + report.derivation_seconds;

                let mrc_started = std::time::Instant::now();
                let mut curve = denning::MissRatioCurve::new(&report.support);
                let mrc_seconds = mrc_started.elapsed().as_secs_f64();

                let assoc_started = std::time::Instant::now();
                if options.associativity.get() > 1 {
                    curve = curve.compute_assoc(options.associativity.get());
                }
                let associativity_seconds = assoc_started.elapsed().as_secs_f64();

                if options.json {
                    let output = serde_json::json!({
                        "parallel": &report,
                        "miss_ratio_curve": &curve,
                        "total_count": &report.total_count,
                        "elapsed_seconds": start_time.elapsed().as_secs_f64(),
                        "timings": {
                            "derivation": derivation_seconds,
                            "parallel_scaling": report.scaling_seconds,
                            "mrc": mrc_seconds,
                            "associativity": associativity_seconds,
                            "associativity_ways": options.associativity.get(),
                        },
                    });
                    writeln!(writer, "{output}")?;
                } else {
                    writeln!(
                        writer,
                        "parallel model: {} thread(s), schedule(static, {}), short-RI bound {:.1}",
                        report.threads, report.chunk, report.short_ri_bound
                    )?;
                    writeln!(
                        writer,
                        "access mass: {:.4} private reuse, {:.4} shared reuse, {:.4} compulsory",
                        report.private_portion, report.shared_portion, report.cold_portion
                    )?;
                    writeln!(
                        writer,
                        "mean sharing degree: {:.2} of {} thread(s)",
                        report.mean_sharing_degree, report.threads
                    )?;
                    writeln!(writer, "CRI support points: {}", report.support.len())?;
                }
                if let Some(path) = &options.miss_ratio_curve {
                    let svgbackend = plotters::backend::SVGBackend::new(
                        path,
                        (
                            options.miss_ratio_curve_width,
                            options.miss_ratio_curve_height,
                        ),
                    );
                    let area = svgbackend.into_drawing_area();
                    curve.plot_miss_ratio_curve(&area)?;
                    info!("Miss ratio curve saved to {}", path.display());
                }
                return Ok(());
            }

            let barvinok_started = std::time::Instant::now();
            let phase = std::time::Instant::now();
            let step = std::time::Instant::now();
            let (gt, lt, ge) = isl::spun("orders", || -> anyhow::Result<_> {
                let gt = space.clone().lex_gt_set(space.clone())?;
                let lt = gt.clone().reverse()?;
                let ge = space.clone().lex_ge_set(space.clone())?;
                Ok((gt, lt, ge))
            })?;
            info!("  relation: lexicographic orders in {:.3}s", step.elapsed().as_secs_f64());
            let step = std::time::Instant::now();
            let same_element = isl::spun("same-element", || -> anyhow::Result<_> {
                let access_rev = access_map.clone().reverse()?;
                Ok(access_map.clone().apply_range(access_rev)?)
            })?;
            info!("  relation: same-element map in {:.3}s", step.elapsed().as_secs_f64());
            let step = std::time::Instant::now();
            let candidates = isl::spun("candidates", || same_element.intersect(gt.clone()))?;
            info!("  relation: earlier same-element pairs in {:.3}s", step.elapsed().as_secs_f64());
            let step = std::time::Instant::now();
            let immediate_pred = isl::spun("lexmax", || candidates.lexmax())?;
            info!("  relation: lexmax in {:.3}s", step.elapsed().as_secs_f64());
            // Under --infinite-repeat keep only reuse intervals whose
            // consuming access (the domain of `ri`) lies in the second copy
            // (leading dim == 1): that copy has a full period of history, so
            // its RIs are the steady-state ones. The reported access total is
            // likewise the cardinality of the second copy only.
            let (restrict, total_space) = if *infinite_repeat {
                let local_space: LocalSpace = space.get_space()?.try_into()?;
                let second_copy_eq = Constraint::new_equality(local_space)?
                    .set_coefficient_si(barvinok::DimType::Out, 0, 1)?
                    .set_constant_si(-1)?;
                let second_copy = space.clone().add_constraint(second_copy_eq)?;
                (Some(second_copy.clone()), second_copy)
            } else {
                (None, space.clone())
            };
            // Building each access's reuse window and counting it are the
            // expensive steps, and both are per access: they run in parallel
            // over the disjuncts of the predecessor map, each in its own
            // context. With a single rayon thread (RAYON_NUM_THREADS=1, the
            // pinned timing mode) the workers would only add spawn and
            // re-parse cost, so the single-context chain is used; setting
            // `ANALYZER_SERIAL_RELATION=1` forces it.
            let serial = options.dump_steps.is_some()
                || std::env::var_os("ANALYZER_SERIAL_RELATION").is_some()
                || std::env::var("RAYON_NUM_THREADS")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    == Some(1);
            let (ri_support, ri_values) = if serial {
                let step = std::time::Instant::now();
                let (ri, ri_support) = isl::spun("windows", || -> anyhow::Result<_> {
                    let after = immediate_pred.apply_range(lt)?;
                    let mut ri = after.intersect(ge)?;
                    if let Some(second_copy) = &restrict {
                        ri = ri.intersect_domain(second_copy.clone())?;
                    }
                    let support = ri.clone().domain()?;
                    Ok((ri, support))
                })?;
                info!("  relation: reuse window in {:.3}s", step.elapsed().as_secs_f64());
                let step = std::time::Instant::now();
                let ri_values = isl::spun("counting", || ri.cardinality())?;
                info!("  relation: reuse window counted in {:.3}s", step.elapsed().as_secs_f64());
                (ri_support, ri_values)
            } else {
                isl::count_reuse_windows(context.bcontext(), immediate_pred, &lt, &ge, restrict.as_ref())?
            };
            info!("derivation: reuse relation built and counted in {:.3}s", phase.elapsed().as_secs_f64());
            debug!("Timestamp space: {:?}", space);
            debug!("Access map: {:?}", access_map);
            debug!("RI values: {:?}", ri_values);
            let processor = isl::RIProcessor::new(ri_values, ri_support);
            let phase = std::time::Instant::now();
            let space_count = isl::spun("total", || total_space.cardinality())?;
            info!("derivation: access total counted in {:.3}s", phase.elapsed().as_secs_f64());
            let phase = std::time::Instant::now();
            let raw_distro = processor.get_distribution()?;
            info!("derivation: distribution sliced in {:.3}s", phase.elapsed().as_secs_f64());
            let barvinok_ms = barvinok_started.elapsed().as_secs_f64() * 1000.0;
            if let Some(dump_path) = &options.dump_steps {
                demo_dump::write_derivation_dump(
                    dump_path,
                    demo_dump::DumpInputs {
                        input_mlir: dump_input_mlir.unwrap_or_default(),
                        extracted_tree: dump_extracted_tree.unwrap_or_default(),
                        timestamp_space_raw: dump_ts_raw.unwrap_or_default(),
                        timestamp_space_final: dump_ts_final.unwrap_or_default(),
                        access_map: dump_access_map.unwrap_or_default(),
                        infinite_repeat: *infinite_repeat,
                        block_size: *block_size,
                        associativity: options.associativity.get(),
                        mlir_parse_ms,
                        isl_spaces_ms,
                        barvinok_ms,
                    },
                    &raw_distro,
                    &space_count,
                )?;
                info!("Derivation step dump saved to {}", dump_path.display());
            }
            if let Some(path) = save_distro {
                isl::save_all_dist_items(&raw_distro, space_count.clone(), path)?;
                info!("Raw distribution saved to {}", path.display());
            }
            if options.json {
                let output = isl::create_json_output(&raw_distro, space_count, start_time)?;
                writeln!(writer, "{output}")?;
            } else {
                let table = isl::create_table(&raw_distro, space_count.clone())?;
                writeln!(writer, "{table}")?;
                writeln!(writer, "Total: {space_count:?}")?;
                match isl::get_distro(&raw_distro, space_count) {
                    Ok(dist) => {
                        let mut curve = denning::MissRatioCurve::new(&dist);
                        // apply associativity only when it's greater than 1
                        if options.associativity.get() > 1 {
                            curve = curve.compute_assoc(options.associativity.get());
                        }

                        if let Some(path) = &options.miss_ratio_curve {
                            let svgbackend = plotters::backend::SVGBackend::new(
                                path,
                                (
                                    options.miss_ratio_curve_width,
                                    options.miss_ratio_curve_height,
                                ),
                            );
                            let area = svgbackend.into_drawing_area();
                            curve.plot_miss_ratio_curve(&area)?;
                            info!("Miss ratio curve saved to {}", path.display());
                        }
                    }
                    Err(e) => {
                        error!("Failed to get distribution: {}\n{}", e, e.backtrace());
                    }
                }
            }
            Ok(())
        }),
        Method::Salt { block_size } => AnalysisContext::start(|context| {
            let context = &context;
            let (source, from_c) = obtain_mlir_source(&options, &mut reader)?;
            if from_c {
                context.mcontext().set_allow_unregistered_dialects(true);
            }

            let module = Module::parse(context.mcontext(), &source)
                .ok_or_else(|| anyhow!("Failed to parse module"))?;
            if from_c {
                polygeist::strip_module(&module);
            }

            debug!("Parsed module: {}", module.as_operation());

            let dom = DominanceInfo::new(&module);

            let tree = extract_target(&module, &options, context, &dom)?;

            debug!("Extracted tree: {}", tree);

            // if !is_perfectly_nested(tree) {
            //     return Err(anyhow!("The loop nest is not perfectly nested"));
            // }

            // if !has_reuses(tree) {
            //     return Err(anyhow!(
            //         "The loop nest does not have non-imaginary non-block-wise reuses"
            //     ));
            // }

            // if !no_coefficient_for_block(tree) {
            //     return Err(anyhow!(
            //         "The loop nest has non-one coefficient for block induction variable"
            //     ));
            // }

            let access_cnt = salt::number_of_accesses(tree);

            //  utils::walk_tree_print_converted_affine_map(tree, 0)?;
            let mut rf = HashMap::new();
            let mut tc = HashMap::new();
            let ri_dist = salt::get_reuse_interval_distribution(tree, &mut rf, &mut tc, 1, context);
            // hashmap to vector tuple
            let ri_dist_vec = ri_dist.iter().map(|(k, v)| (k.clone(), v.clone()));

            let ri_dist_vec = match block_size {
                Some(block_size) => ri_dist_vec
                    .map(|(x, y)| {
                        let x = salt::subsitute_block_size(&x, *block_size);
                        let y = salt::subsitute_block_size(&y, *block_size);
                        (x, y)
                    })
                    .collect::<Vec<_>>(),
                None => ri_dist_vec.collect::<Vec<_>>(),
            };
            if options.json {
                let output =
                    salt::create_json_output(&ri_dist_vec, access_cnt, tc.values(), start_time)?;
                writeln!(writer, "{output}")?;
            } else {
                let table = create_table(&ri_dist_vec);
                writeln!(writer, "{table}")?;
                let total_count = salt::get_total_count(access_cnt, tc.values())?;
                writeln!(writer, "Total: {total_count}")?;
                match salt::get_ri_distro(&ri_dist_vec) {
                    Ok(dist) => {
                        let mut curve = denning::MissRatioCurve::new(&dist);
                        // apply associativity only when it's greater than 1
                        if options.associativity.get() > 1 {
                            curve = curve.compute_assoc(options.associativity.get());
                        }

                        if let Some(path) = &options.miss_ratio_curve {
                            let svgbackend = plotters::backend::SVGBackend::new(
                                path,
                                (
                                    options.miss_ratio_curve_width,
                                    options.miss_ratio_curve_height,
                                ),
                            );
                            let area = svgbackend.into_drawing_area();
                            curve.plot_miss_ratio_curve(&area)?;
                            info!("Miss ratio curve saved to {}", path.display());
                        }
                    }
                    Err(e) => {
                        error!("Failed to get distribution: {}\n{}", e, e.backtrace());
                    }
                }
            }
            Ok(())
        }),
    };
    writer.flush()?;
    outcome
}

fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .init();
    let res = main_entry();
    if let Err(e) = res {
        let bt = e.backtrace();
        error!("\n{:#}", e);
        match bt.status() {
            std::backtrace::BacktraceStatus::Disabled => {
                error!("Backtrace is disabled -- rerun with RUST_BACKTRACE=1 to get a backtrace")
            }
            std::backtrace::BacktraceStatus::Captured => error!("Stack backtrace:\n{bt}"),
            _ => panic!("unsupported backtrace"),
        }
        std::process::exit(1);
    }
}
