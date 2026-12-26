//! Instantiation of a fully symbolic reuse-interval distribution.
//!
//! The analyzer's `--json` report carries a `symbolic` section: every piece
//! of the distribution as a reuse-interval expression, a count expression and
//! an isl domain over the program parameters and the piece's free iterators.
//! Given concrete parameter values this fixes them in each domain, enumerates
//! the remaining integer points with isl, evaluates the two expressions at
//! each point and accumulates the histogram -- the same procedure the
//! analyzer runs internally for constant-size programs, now on the saved
//! symbolic result instead of a re-derivation.

use std::collections::HashMap;
use std::time::Instant;

use anyhow::{Context as _, Result, anyhow, bail};
use barvinok::{DimType, aff::Affine, set::{BasicSet, Set}};
use denning::MissRatioCurve;
use serde::Deserialize;
use indicatif::{ParallelProgressIterator, ProgressBar, ProgressStyle};
use rayon::prelude::*;
use symbolica::atom::{Atom, AtomView};
use symbolica::parser::ParseSettings;

#[derive(Deserialize)]
pub struct SymbolicDistribution {
    pub params: Vec<String>,
    pub total: SymbolicTotal,
    pub items: Vec<SymbolicItem>,
}

/// Piecewise access total. Reports written before totals were piecewise
/// carry a single `{expr, domain}`; both shapes are read.
#[derive(Deserialize)]
#[serde(from = "TotalShape")]
pub struct SymbolicTotal {
    pub pieces: Vec<SymbolicTotalPiece>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum TotalShape {
    Pieces { pieces: Vec<SymbolicTotalPiece> },
    Single(SymbolicTotalPiece),
}

impl From<TotalShape> for SymbolicTotal {
    fn from(shape: TotalShape) -> Self {
        match shape {
            TotalShape::Pieces { pieces } => SymbolicTotal { pieces },
            TotalShape::Single(piece) => SymbolicTotal { pieces: vec![piece] },
        }
    }
}

#[derive(Deserialize)]
pub struct SymbolicTotalPiece {
    pub expr: String,
    pub domain: String,
}

#[derive(Deserialize)]
pub struct SymbolicItem {
    pub value: String,
    pub pieces: Vec<SymbolicPiece>,
}

#[derive(Deserialize)]
pub struct SymbolicPiece {
    pub count: String,
    pub domain: String,
}

/// The distribution at one parameter point.
pub struct Instantiated {
    pub curve: MissRatioCurve,
    /// Access total at the parameter point.
    pub total: f64,
    /// Distinct reuse-interval values in the histogram.
    pub support: usize,
    /// Integer points enumerated over all pieces.
    pub points: usize,
    /// Seconds spent enumerating and evaluating the pieces.
    pub histogram_seconds: f64,
    /// Seconds spent in the Denning recursion and associativity conversion.
    pub curve_seconds: f64,
}

/// Variables of an expression bound to slots of a value vector, so a point
/// is evaluated without any name lookup.
struct Slots(HashMap<String, usize>);

impl Slots {
    fn new() -> Self {
        Slots(HashMap::new())
    }
    fn slot(&mut self, name: &str) -> usize {
        let next = self.0.len();
        *self.0.entry(name.to_string()).or_insert(next)
    }
    /// The slot of the variable called `name`, if the expressions use it.
    fn by_name(&self, name: &str) -> Option<usize> {
        self.0.get(name).copied()
    }
}

pub fn parse_symbol_binding(text: &str) -> Result<(String, i64)> {
    let (name, value) = text
        .split_once('=')
        .ok_or_else(|| anyhow!("expected NAME=VALUE, got `{text}`"))?;
    let value = value
        .trim()
        .parse::<i64>()
        .with_context(|| format!("value of `{name}` is not an integer: `{value}`"))?;
    Ok((name.trim().to_string(), value))
}

pub fn instantiate(
    dist: &SymbolicDistribution,
    values: &HashMap<String, i64>,
    associativity: usize,
) -> Result<Instantiated> {
    for param in &dist.params {
        if !values.contains_key(param) {
            bail!("parameter `{param}` has no value; pass `--symbol {param}=<int>`");
        }
    }
    let total = barvinok::Context::new().scope(|ctx| -> Result<f64> {
        // The piece whose domain contains the parameter point; outside every
        // piece the derivation made no claim, so refuse rather than guess.
        for piece in &dist.total.pieces {
            let domain = Set::from_str(ctx, &piece.domain)
                .map_err(|e| anyhow!("total domain `{}`: {e:?}", piece.domain))?;
            if fix_params(domain, values)?.is_empty()? {
                continue;
            }
            let atom = parse_expr(&piece.expr)?;
            let mut slots = Slots::new();
            let expr = compile(atom.as_view(), &mut slots);
            let mut env = vec![0.0; slots.0.len()];
            bind_params(&slots, values, &mut env);
            return evaluate(&expr, &env);
        }
        bail!(
            "the parameter point lies outside the derivation's domain(s): {}",
            dist.total
                .pieces
                .iter()
                .map(|p| p.domain.as_str())
                .collect::<Vec<_>>()
                .join(" | ")
        )
    })?;
    if total <= 0.0 {
        bail!("access total evaluates to {total} at this parameter point");
    }

    // `MRC_ISL_POINTS=1` forces isl's own point enumeration; the fast path
    // is checked against it in the tests.
    let use_isl_points = std::env::var_os("MRC_ISL_POINTS").is_some();
    let started = Instant::now();
    // Without a license, symbolica runs on one thread only: compile every
    // expression here, so that the workers below see plain data.
    let jobs = dist
        .items
        .iter()
        .flat_map(|item| item.pieces.iter().map(move |piece| (item, piece)))
        .map(|(item, piece)| PieceJob::compile(&item.value, piece))
        .collect::<Result<Vec<_>>>()?;
    let bar = ProgressBar::new(jobs.len() as u64).with_style(
        ProgressStyle::with_template("{msg} {bar:40} {pos}/{len} pieces ({elapsed})")
            .expect("valid template"),
    );
    bar.set_message("instantiating");
    // Every piece is independent: an isl context is not thread-safe, so
    // each task opens its own, and everything after extraction is plain
    // data. Results are collected in piece order and merged sequentially,
    // so the histogram does not depend on the thread count.
    // The pool is private because symbolica configures the global one.
    let pool = rayon::ThreadPoolBuilder::new().build()?;
    let counted: Vec<Result<PieceHistogram>> = pool.install(|| {
        jobs.par_iter()
            .progress_with(bar.clone())
            .map(|job| count_piece(job, values, use_isl_points))
            .collect()
    });
    bar.finish_and_clear();
    let mut histogram: HashMap<isize, f64> = HashMap::new();
    let mut points = 0usize;
    for piece in counted {
        let piece = piece?;
        points += piece.points;
        for (ri, count) in piece.counts {
            *histogram.entry(ri).or_insert(0.0) += count;
        }
    }
    let histogram_seconds = started.elapsed().as_secs_f64();
    let started = Instant::now();

    let mut distribution: Vec<(isize, f64)> = vec![(0, 0.0)];
    distribution.extend(histogram.iter().map(|(ri, count)| (*ri, *count / total)));
    distribution.sort_unstable_by_key(|(ri, _)| *ri);
    let mut curve = MissRatioCurve::new(&distribution);
    if associativity > 1 {
        curve = curve.compute_assoc(associativity);
    }
    Ok(Instantiated {
        curve,
        total,
        support: histogram.len(),
        points,
        histogram_seconds,
        curve_seconds: started.elapsed().as_secs_f64(),
    })
}

struct PieceJob<'a> {
    value: Expr,
    count: Expr,
    slots: Slots,
    domain: &'a str,
}

impl<'a> PieceJob<'a> {
    fn compile(value: &str, piece: &'a SymbolicPiece) -> Result<Self> {
        let mut slots = Slots::new();
        Ok(PieceJob {
            value: compile(parse_expr(value)?.as_view(), &mut slots),
            count: compile(parse_expr(&piece.count)?.as_view(), &mut slots),
            slots,
            domain: &piece.domain,
        })
    }
}

struct PieceHistogram {
    /// (reuse interval, count) in a deterministic order.
    counts: Vec<(isize, f64)>,
    points: usize,
}

/// Chunks of the outermost dimension a large piece is split into, so one
/// piece with millions of points is shared among threads too.
const SCAN_CHUNKS: usize = 64;

fn count_piece(
    job: &PieceJob<'_>,
    values: &HashMap<String, i64>,
    use_isl_points: bool,
) -> Result<PieceHistogram> {
    // Everything isl-related happens inside this context, which lives on
    // this thread only; what comes out is plain data.
    enum Extracted {
        Empty,
        Polytope(Polytope, Vec<(i32, usize)>),
        Points(Vec<Vec<i64>>, Vec<(i32, usize)>),
    }
    let extracted = barvinok::Context::new().scope(|ctx| -> Result<Extracted> {
        let domain = Set::from_str(ctx, job.domain)
            .map_err(|e| anyhow!("piece domain `{}`: {e:?}", job.domain))?;
        let domain = fix_params(domain, values)?;
        if domain.is_empty()? {
            return Ok(Extracted::Empty);
        }
        // The free iterators are isl parameters of the piece; make them set
        // dimensions so they can be enumerated.
        let n_param = domain.n_param()?;
        let domain = domain.move_dims(DimType::Out, 0, DimType::Param, 0, n_param)?;
        if !domain.is_bounded()? {
            bail!("piece domain is unbounded after fixing the parameters: {domain:?}");
        }
        let space = domain.get_space()?;
        let dims = space.dim(DimType::Out)?;
        // Which set dimension feeds which slot; dims the expressions never
        // mention are enumerated but not read.
        let mut bound_dims = Vec::new();
        for i in 0..dims {
            if let Some(name) = space.get_dim_name(DimType::Out, i)?
                && let Some(slot) = job.slots.by_name(name)
            {
                bound_dims.push((i as i32, slot));
            }
        }
        if !use_isl_points && let Some(polytope) = Polytope::extract(&domain)? {
            return Ok(Extracted::Polytope(polytope, bound_dims));
        }
        // Fallback: let isl enumerate (slower, always correct).
        let mut enumerated = Vec::new();
        domain.foreach_point(|point| {
            enumerated.push(point);
            Ok(())
        })?;
        let mut points = Vec::with_capacity(enumerated.len());
        for point in enumerated {
            let mut coordinates = vec![0i64; dims as usize];
            for (i, c) in coordinates.iter_mut().enumerate() {
                let v = point.get_coordinate_val(DimType::Out, i as i32)?;
                *c = v.numerator() / v.denominator();
            }
            points.push(coordinates);
        }
        Ok(Extracted::Points(points, bound_dims))
    })?;

    let mut env_template = vec![0.0; job.slots.0.len()];
    bind_params(&job.slots, values, &mut env_template);
    let scan = |coordinates: &[i64], env: &mut [f64], acc: &mut HashMap<isize, f64>, points: &mut usize, bound_dims: &[(i32, usize)]| -> Result<()> {
        for (dim, slot) in bound_dims {
            env[*slot] = coordinates[*dim as usize] as f64;
        }
        let value = evaluate(&job.value, env)?;
        let count = evaluate(&job.count, env)?;
        if count != 0.0 {
            *acc.entry(value.round() as isize).or_insert(0.0) += count;
            *points += 1;
        }
        Ok(())
    };
    let ordered = |acc: HashMap<isize, f64>| {
        let mut counts: Vec<(isize, f64)> = acc.into_iter().collect();
        counts.sort_unstable_by_key(|(ri, _)| *ri);
        counts
    };
    match extracted {
        Extracted::Empty => Ok(PieceHistogram {
            counts: Vec::new(),
            points: 0,
        }),
        Extracted::Points(points_list, bound_dims) => {
            let mut env = env_template;
            let mut acc = HashMap::new();
            let mut points = 0;
            for coordinates in &points_list {
                scan(coordinates, &mut env, &mut acc, &mut points, &bound_dims)?;
            }
            Ok(PieceHistogram {
                counts: ordered(acc),
                points,
            })
        }
        Extracted::Polytope(polytope, bound_dims) => {
            let ranges = polytope.outer_ranges(SCAN_CHUNKS);
            let partial: Vec<Result<(HashMap<isize, f64>, usize)>> = ranges
                .par_iter()
                .map(|(low, high)| {
                    let mut env = env_template.clone();
                    let mut acc = HashMap::new();
                    let mut points = 0;
                    polytope.for_each_point_in(*low, *high, &mut |coordinates| {
                        scan(coordinates, &mut env, &mut acc, &mut points, &bound_dims)
                    })?;
                    Ok((acc, points))
                })
                .collect();
            let mut acc = HashMap::new();
            let mut points = 0;
            for part in partial {
                let (part, n) = part?;
                points += n;
                for (ri, count) in part {
                    *acc.entry(ri).or_insert(0.0) += count;
                }
            }
            Ok(PieceHistogram {
                counts: ordered(acc),
                points,
            })
        }
    }
}

fn bind_params(slots: &Slots, values: &HashMap<String, i64>, env: &mut [f64]) {
    for (name, value) in values {
        if let Some(slot) = slots.by_name(name) {
            env[slot] = *value as f64;
        }
    }
}

/// Fixes every parameter of `set` that has a binding in `values`.
fn fix_params<'a>(mut set: Set<'a>, values: &HashMap<String, i64>) -> Result<Set<'a>> {
    for i in (0..set.n_param()?).rev() {
        let Some(name) = set.get_dim_name(DimType::Param, i)? else {
            continue;
        };
        if let Some(value) = values.get(name) {
            let value = i32::try_from(*value)
                .with_context(|| format!("parameter `{name}` does not fit isl's i32"))?;
            set = set.fix_si(DimType::Param, i, value)?;
        }
    }
    Ok(set)
}

fn parse_expr(text: &str) -> Result<Atom> {
    Atom::parse(text, "mrc", ParseSettings::default())
        .map_err(|e| anyhow!("cannot parse expression `{text}`: {e}"))
}

/// An expression compiled to a tree over slots, evaluated with no lookups.
enum Expr {
    Num(f64),
    Var(usize),
    Floor(Box<Expr>),
    Pow(Box<Expr>, Box<Expr>),
    /// A small integer power, the common case (`p0^2`), without `powf`.
    Powi(Box<Expr>, i32),
    Mul(Vec<Expr>),
    Add(Vec<Expr>),
    /// A function symbolica knows but this evaluator does not.
    Unsupported(String),
}

/// Symbolica's own `evaluate` needs the `floor` symbol registered with an
/// evaluation hook in *this* process under the namespace the analyzer used;
/// matching on the stripped name instead keeps the JSON independent of
/// which crate wrote it.
fn compile(view: AtomView<'_>, slots: &mut Slots) -> Expr {
    match view {
        AtomView::Num(_) => match number(view) {
            Ok(value) => Expr::Num(value),
            Err(e) => Expr::Unsupported(e.to_string()),
        },
        AtomView::Var(var) => Expr::Var(slots.slot(var.get_symbol().get_stripped_name())),
        AtomView::Fun(fun) => {
            let symbol = fun.get_symbol();
            if symbol.get_stripped_name() == "floor" && fun.get_nargs() == 1 {
                let arg = fun.iter().next().expect("one argument");
                Expr::Floor(Box::new(compile(arg, slots)))
            } else {
                Expr::Unsupported(format!(
                    "function `{}` with {} argument(s)",
                    symbol.get_stripped_name(),
                    fun.get_nargs()
                ))
            }
        }
        AtomView::Pow(pow) => {
            let (base, exp) = pow.get_base_exp();
            let base = Box::new(compile(base, slots));
            match number(exp) {
                Ok(e) if e.fract() == 0.0 && e.abs() <= 64.0 => Expr::Powi(base, e as i32),
                _ => Expr::Pow(base, Box::new(compile(exp, slots))),
            }
        }
        AtomView::Mul(mul) => Expr::Mul(mul.iter().map(|f| compile(f, slots)).collect()),
        AtomView::Add(add) => Expr::Add(add.iter().map(|t| compile(t, slots)).collect()),
    }
}

fn evaluate(expr: &Expr, env: &[f64]) -> Result<f64> {
    Ok(match expr {
        Expr::Num(value) => *value,
        Expr::Var(slot) => env[*slot],
        Expr::Floor(arg) => evaluate(arg, env)?.floor(),
        Expr::Pow(base, exp) => evaluate(base, env)?.powf(evaluate(exp, env)?),
        Expr::Powi(base, exp) => evaluate(base, env)?.powi(*exp),
        Expr::Mul(factors) => {
            let mut product = 1.0;
            for factor in factors {
                product *= evaluate(factor, env)?;
            }
            product
        }
        Expr::Add(terms) => {
            let mut sum = 0.0;
            for term in terms {
                sum += evaluate(term, env)?;
            }
            sum
        }
        Expr::Unsupported(what) => bail!("unsupported expression: {what}"),
    })
}

/// A rational number atom as f64. Rendered and re-read rather than matched on
/// symbolica's coefficient variants, so big integers and fractions take the
/// same path.
fn number(view: AtomView<'_>) -> Result<f64> {
    let text = format!("{view}");
    let parse = |s: &str| {
        s.trim()
            .parse::<f64>()
            .map_err(|_| anyhow!("cannot read number `{text}`"))
    };
    match text.split_once('/') {
        Some((num, den)) => Ok(parse(num)? / parse(den)?),
        None => parse(&text),
    }
}

/// One basic set as integer constraints, scanned over its bounding box
/// with integer arithmetic. isl's `foreach_point` costs microseconds per
/// point (a callback, a point object, a value per coordinate); pieces with
/// two free iterators reach millions of points, so this matters.
struct BasicPolytope {
    /// Existentially quantified dims, each `floor((c0 + Σ c·x + Σ c·div) / den)`
    /// in terms of the set dims and the earlier divs.
    divs: Vec<Div>,
    constraints: Vec<LinearConstraint>,
}

struct Div {
    dim_coefficients: Vec<i64>,
    div_coefficients: Vec<i64>,
    constant: i64,
    denominator: i64,
}

struct LinearConstraint {
    dim_coefficients: Vec<i64>,
    div_coefficients: Vec<i64>,
    constant: i64,
    equality: bool,
}

struct Polytope {
    dims: usize,
    lower: Vec<i64>,
    upper: Vec<i64>,
    pieces: Vec<BasicPolytope>,
}

impl Polytope {
    /// `None` when the set has a shape this extraction does not handle;
    /// the caller then falls back to isl.
    fn extract(set: &Set<'_>) -> Result<Option<Self>> {
        if set.n_param()? != 0 {
            return Ok(None);
        }
        let dims = set.dim(DimType::Out)? as usize;
        let mut lower = Vec::with_capacity(dims);
        let mut upper = Vec::with_capacity(dims);
        for i in 0..dims {
            let Some(low) = constant_bound(set.clone().dim_min(i as i32)?)? else {
                return Ok(None);
            };
            let Some(high) = constant_bound(set.clone().dim_max(i as i32)?)? else {
                return Ok(None);
            };
            lower.push(low.ceil() as i64);
            upper.push(high.floor() as i64);
        }
        let mut pieces = Vec::new();
        for basic in set.clone().get_basic_set_list()?.iter() {
            let Some(piece) = BasicPolytope::extract(&basic, dims)? else {
                return Ok(None);
            };
            pieces.push(piece);
        }
        Ok(Some(Polytope {
            dims,
            lower,
            upper,
            pieces,
        }))
    }

    /// The dimension a parallel scan is split on: the outermost one whose
    /// range has more than one value. The leading dims are the fixed program
    /// parameters (range 1) and must be skipped or the split is a no-op.
    fn split_dim(&self) -> Option<usize> {
        (0..self.dims).find(|&k| self.upper[k] > self.lower[k])
    }

    /// Splits the split dimension's range into at most `chunks` ranges
    /// (inclusive bounds) for parallel scanning. A set with no spanning
    /// dimension is one degenerate range.
    fn outer_ranges(&self, chunks: usize) -> Vec<(i64, i64)> {
        let Some(k) = self.split_dim() else {
            return vec![(0, 0)];
        };
        let (low, high) = (self.lower[k], self.upper[k]);
        if low > high {
            return Vec::new();
        }
        let span = (high - low + 1) as usize;
        let chunks = chunks.clamp(1, span);
        let step = span.div_ceil(chunks) as i64;
        let mut ranges = Vec::with_capacity(chunks);
        let mut start = low;
        while start <= high {
            let end = (start + step - 1).min(high);
            ranges.push((start, end));
            start = end + 1;
        }
        ranges
    }

    /// Visits the points whose split-dimension coordinate lies in
    /// `low..=high` (every point when there is no spanning dimension).
    fn for_each_point_in(
        &self,
        low: i64,
        high: i64,
        visit: &mut impl FnMut(&[i64]) -> Result<()>,
    ) -> Result<()> {
        let mut coordinates = self.lower.clone();
        if self.lower.iter().zip(&self.upper).any(|(l, u)| l > u) {
            return Ok(());
        }
        let Some(k) = self.split_dim() else {
            if self.pieces.iter().any(|p| p.contains(&coordinates)) {
                visit(&coordinates)?;
            }
            return Ok(());
        };
        if low > high {
            return Ok(());
        }
        let mut lower = self.lower.clone();
        let mut upper = self.upper.clone();
        lower[k] = low.max(lower[k]);
        upper[k] = high.min(upper[k]);
        coordinates[k] = lower[k];
        if lower[k] > upper[k] {
            return Ok(());
        }
        loop {
            // A point in several basic sets is one point of the set.
            if self.pieces.iter().any(|p| p.contains(&coordinates)) {
                visit(&coordinates)?;
            }
            // Odometer increment, last dim fastest.
            let mut k = self.dims;
            loop {
                if k == 0 {
                    return Ok(());
                }
                k -= 1;
                if coordinates[k] < upper[k] {
                    coordinates[k] += 1;
                    break;
                }
                coordinates[k] = lower[k];
            }
        }
    }
}

impl BasicPolytope {
    fn extract(basic: &BasicSet<'_>, dims: usize) -> Result<Option<Self>> {
        let n_div = basic.dim(DimType::Div)? as usize;
        let mut divs = Vec::with_capacity(n_div);
        for i in 0..n_div {
            let Some(aff) = basic.clone().get_div(i as i32) else {
                return Ok(None);
            };
            let Some(div) = Div::extract(&aff, dims, n_div)? else {
                return Ok(None);
            };
            divs.push(div);
        }
        let mut constraints = Vec::new();
        for constraint in basic.clone().get_constraint_list()?.iter() {
            let mut dim_coefficients = Vec::with_capacity(dims);
            for i in 0..dims {
                dim_coefficients.push(integer(constraint.clone().get_coefficient(DimType::Out, i as i32)?)?);
            }
            let mut div_coefficients = Vec::with_capacity(n_div);
            for i in 0..n_div {
                div_coefficients.push(integer(constraint.clone().get_coefficient(DimType::Div, i as i32)?)?);
            }
            constraints.push(LinearConstraint {
                dim_coefficients,
                div_coefficients,
                constant: integer(constraint.clone().get_constant()?)?,
                equality: constraint.is_equality()?,
            });
        }
        Ok(Some(BasicPolytope { divs, constraints }))
    }

    fn contains(&self, x: &[i64]) -> bool {
        let mut div_values = [0i64; 8];
        let mut heap;
        let div_values: &mut [i64] = if self.divs.len() <= 8 {
            &mut div_values[..self.divs.len()]
        } else {
            heap = vec![0i64; self.divs.len()];
            &mut heap
        };
        for (i, div) in self.divs.iter().enumerate() {
            let mut numerator = div.constant;
            for (c, v) in div.dim_coefficients.iter().zip(x) {
                numerator += c * v;
            }
            for (c, v) in div.div_coefficients.iter().zip(div_values.iter()).take(i) {
                numerator += c * v;
            }
            div_values[i] = numerator.div_euclid(div.denominator);
        }
        self.constraints.iter().all(|constraint| {
            let mut value = constraint.constant;
            for (c, v) in constraint.dim_coefficients.iter().zip(x) {
                value += c * v;
            }
            for (c, v) in constraint.div_coefficients.iter().zip(div_values.iter()) {
                value += c * v;
            }
            if constraint.equality { value == 0 } else { value >= 0 }
        })
    }
}

impl Div {
    /// isl's affine getters return coefficients already divided by the
    /// affine's denominator; put them back over one common denominator so
    /// the floor is exact integer arithmetic.
    fn extract(aff: &Affine<'_>, dims: usize, n_div: usize) -> Result<Option<Self>> {
        let mut rationals = Vec::with_capacity(dims + n_div + 1);
        for i in 0..dims {
            let v = aff.clone().get_coefficient_val(DimType::In, i as i32)?;
            rationals.push((v.numerator(), v.denominator()));
        }
        for i in 0..n_div {
            let v = aff.clone().get_coefficient_val(DimType::Div, i as i32)?;
            rationals.push((v.numerator(), v.denominator()));
        }
        let constant = aff.clone().get_constant_val()?;
        rationals.push((constant.numerator(), constant.denominator()));
        let denominator = rationals.iter().fold(1i64, |acc, (_, d)| lcm(acc, *d));
        let scaled: Vec<i64> = rationals
            .iter()
            .map(|(n, d)| n * (denominator / d))
            .collect();
        Ok(Some(Div {
            dim_coefficients: scaled[..dims].to_vec(),
            div_coefficients: scaled[dims..dims + n_div].to_vec(),
            constant: scaled[dims + n_div],
            denominator,
        }))
    }
}

fn constant_bound(bound: barvinok::pw_aff::PiecewiseAffine<'_>) -> Result<Option<f64>> {
    if !bound.is_cst()? {
        return Ok(None);
    }
    let aff = bound.as_aff()?;
    Ok(Some(aff.get_constant_val()?.to_f64()))
}

fn integer(value: barvinok::value::Value<'_>) -> Result<i64> {
    if value.denominator() != 1 {
        bail!("constraint coefficient {}/{} is not an integer", value.numerator(), value.denominator());
    }
    Ok(value.numerator())
}

fn gcd(a: i64, b: i64) -> i64 {
    if b == 0 { a.abs() } else { gcd(b, a % b) }
}

fn lcm(a: i64, b: i64) -> i64 {
    (a / gcd(a, b) * b).abs()
}
