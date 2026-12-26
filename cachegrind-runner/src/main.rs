use anyhow::{Context as _, Result, anyhow, bail, ensure};
use indicatif::ParallelProgressIterator;
use melior::ir::attribute::{StringAttribute, TypeAttribute};
use melior::ir::r#type::{DimSize, MemRefType};
use melior::ir::{
    BlockLike, Module, OperationRef, RegionLike, ShapedTypeLike, ValueLike,
    operation::OperationLike,
};
use palc::Parser;
use r2d2::Pool;
use r2d2_sqlite::SqliteConnectionManager;
use raffine::affine::{AffineExpr, AffineMap};
use raffine::tree::{Tree, ValID};
use raffine::{Context, DominanceInfo};
use rayon::iter::{IntoParallelIterator, ParallelIterator};
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::time::Duration;
use sysinfo::Components;

use tracing::{debug, info, trace, warn};

/// How long a write waits for another process that has the database locked.
const DATABASE_BUSY_TIMEOUT: Duration = Duration::from_secs(60);

struct CoolDown {
    flag: AtomicBool,
    finished: AtomicBool,
    components: Mutex<Components>,
}

impl CoolDown {
    fn wait(&self) {
        while !self.flag.load(std::sync::atomic::Ordering::SeqCst) {
            std::thread::sleep(std::time::Duration::from_secs(1));
        }
    }
    fn finish(&self) {
        self.finished
            .store(true, std::sync::atomic::Ordering::SeqCst);
    }
    fn monitor_loop(&self) {
        let mut components = self.components.lock().unwrap();
        'waiting: loop {
            if self.finished.load(std::sync::atomic::Ordering::SeqCst) {
                break;
            }
            components.iter_mut().for_each(|c| c.refresh());
            let average = components
                .iter()
                .filter(|c| c.label().contains("Tccd") || c.label().contains("Tctl"))
                .filter_map(|c| c.temperature())
                .collect::<Vec<_>>();
            let average = average.iter().copied().sum::<f32>() / average.len() as f32;
            if average >= 70.0 {
                warn!(
                    "High temperature detected: {:.2}°C, cooling down...",
                    average
                );
                self.flag.store(false, std::sync::atomic::Ordering::SeqCst);
                std::thread::sleep(std::time::Duration::from_secs(1));
                continue 'waiting;
            }
            self.flag.store(true, std::sync::atomic::Ordering::SeqCst);
            std::thread::sleep(std::time::Duration::from_secs(1));
        }
    }
}

/// How each access of the loop tree is materialized in the emitted program.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum AccessMode {
    /// A volatile store to the real global array; cachegrind observes the
    /// linker's addresses (modulo set mapping).
    Store,
    /// `--hash`: the store is routed through a bijective block permutation
    /// into one arena so the set mapping is uniform.
    Hashed,
    /// `--emit-trace-program`: no memory is touched; the logical byte offset
    /// of the element (block-aligned concatenation of all arrays) is appended
    /// to a Dinero IV binary trace on stdout.
    Trace,
    /// `--emit-parallel-trace-program`: the nest runs on real threads with a
    /// static chunked schedule; every access is performed (volatile store)
    /// and recorded as `(cycle counter, reference, block)` in a per-thread
    /// preallocated buffer, written to one file per thread at the end.
    Threaded,
}

struct CProgramEmitter<W: Write> {
    writer: BufWriter<W>,
    indent: usize,
    mode: AccessMode,
    /// Trace mode with `--hash`: record the permuted block address, so
    /// Dinero IV sees the same uniform set mapping as cachegrind does.
    hashed_trace: bool,
    /// Threaded mode: access sites numbered in tree order (the sampler's
    /// reference numbering), and the loop depth being emitted.
    reference: u32,
    depth: usize,
    /// Threaded mode: the array each reference touches, written to the
    /// program as a table so the post-processor can check its numbering.
    ref_arrays: Vec<String>,
}

impl<W: Write> CProgramEmitter<W> {
    fn new(writer: W, mode: AccessMode, hashed_trace: bool) -> Self {
        CProgramEmitter {
            writer: BufWriter::new(writer),
            indent: 1,
            mode,
            hashed_trace,
            reference: 0,
            ref_arrays: Vec::new(),
            depth: 0,
        }
    }

    fn emit_indent(&mut self) -> Result<()> {
        for _ in 0..self.indent {
            write!(self.writer, "\t")?;
        }
        Ok(())
    }

    fn emit(mut self, tree: &Tree) -> Result<()> {
        if self.mode == AccessMode::Threaded {
            // One function runs the whole nest; the outermost loop skips the
            // iterations another thread owns. `__count` selects the sizing
            // pass (count accesses per thread) or the recording pass.
            writeln!(self.writer, "static void __kernel(unsigned __tid, int __count) {{")?;
            self.emit_tree(tree)?;
            writeln!(self.writer, "}}")?;
            writeln!(self.writer, "static const unsigned __NREF = {}u;", self.ref_arrays.len())?;
            write!(self.writer, "static const char *const __REF_ARRAY[] = {{")?;
            for name in &self.ref_arrays {
                write!(self.writer, "\"{name}\", ")?;
            }
            return Ok(writeln!(self.writer, "0}};")?);
        }
        if self.mode == AccessMode::Trace {
            // Hosted program: the trace is streamed to stdout through a
            // buffer, so the generator can be piped straight into dineroIV.
            writeln!(self.writer, "int main() {{")?;
            self.emit_tree(tree)?;
            self.emit_indent()?;
            writeln!(self.writer, "__trace_flush();")?;
            self.emit_indent()?;
            writeln!(self.writer, "return 0;")?;
            return Ok(writeln!(self.writer, "}}")?);
        }
        writeln!(self.writer, "extern \"C\" void _start() {{")?;
        self.emit_tree(tree)?;
        self.emit_indent()?;

        // x86_64: exit(0) => eax=60 (sys_exit), edi=0, syscall
        #[cfg(target_arch = "x86_64")]
        {
            writeln!(
                self.writer,
                r#"asm volatile("xor %edi, %edi\n\tmov $60, %eax\n\tsyscall");"#
            )?;
        }

        // aarch64 (Linux): exit(0) => x8=93 (sys_exit), x0=0, svc #0
        #[cfg(target_arch = "aarch64")]
        {
            writeln!(
                self.writer,
                r#"asm volatile("mov x0, #0\n\tmov x8, #93\n\tsvc #0");"#
            )?;
        }

        Ok(writeln!(self.writer, "}}")?)
    }

    fn emit_tree(&mut self, tree: &Tree) -> Result<()> {
        match tree {
            Tree::For {
                lower_bound,
                upper_bound,
                lower_bound_operands,
                upper_bound_operands,
                step,
                ivar,
                body,
            } => {
                let ValID::IVar(ivar) = *ivar else {
                    return Err(anyhow!("expected ivar in for loop, found: {ivar}"));
                };
                self.emit_indent()?;
                write!(self.writer, "for (int ivar_{ivar} = ")?;
                self.emit_affine_map(lower_bound, lower_bound_operands)?;
                write!(self.writer, "; ivar_{ivar} < ")?;
                self.emit_affine_map(upper_bound, upper_bound_operands)?;
                write!(self.writer, "; ivar_{ivar} += {step}",)?;
                writeln!(self.writer, ") {{")?;
                self.indent += 1;
                if self.mode == AccessMode::Threaded && self.depth == 0 {
                    // schedule(static, chunk): iteration k belongs to thread
                    // (k / chunk) mod T, k counted from the lower bound;
                    // chunk 0 means OpenMP's default ceil(trip / T).
                    self.emit_indent()?;
                    write!(self.writer, "long __k = (ivar_{ivar} - (")?;
                    self.emit_affine_map(lower_bound, lower_bound_operands)?;
                    writeln!(self.writer, ")) / {step};")?;
                    self.emit_indent()?;
                    write!(self.writer, "long __trip = ((")?;
                    self.emit_affine_map(upper_bound, upper_bound_operands)?;
                    write!(self.writer, ") - (")?;
                    self.emit_affine_map(lower_bound, lower_bound_operands)?;
                    writeln!(self.writer, ") + {step} - 1) / {step};")?;
                    self.emit_indent()?;
                    writeln!(
                        self.writer,
                        "long __chunk_l = __chunk ? __chunk : (__trip + __T - 1) / __T;"
                    )?;
                    self.emit_indent()?;
                    writeln!(
                        self.writer,
                        "if (!__seq && (unsigned)((__k / __chunk_l) % __T) != __tid) continue;"
                    )?;
                }
                self.depth += 1;
                self.emit_tree(body)?;
                self.depth -= 1;
                self.indent -= 1;
                self.emit_indent()?;
                writeln!(self.writer, "}}")?;
            }
            Tree::Block(trees) => {
                self.emit_indent()?;
                writeln!(self.writer, "{{")?;
                self.indent += 1;
                for tree in trees.iter() {
                    self.emit_tree(tree)?;
                    writeln!(self.writer)?;
                }
                self.indent -= 1;
                self.emit_indent()?;
                writeln!(self.writer, "}}")?;
            }
            Tree::Access {
                memref,
                map,
                operands,
                ..
            } => {
                self.emit_indent()?;
                self.emit_access(*memref, operands, *map)?;
            }
            Tree::If {
                condition,
                operands,
                then,
                r#else,
            } => {
                self.emit_indent()?;
                write!(self.writer, "if ")?;
                self.emit_integer_set(condition, operands)?;
                writeln!(self.writer, " {{")?;
                self.indent += 1;
                self.emit_tree(then)?;
                self.indent -= 1;
                self.emit_indent()?;
                writeln!(self.writer, "}}")?;
                if let Some(else_block) = r#else {
                    self.emit_indent()?;
                    writeln!(self.writer, "else {{")?;
                    self.indent += 1;
                    self.emit_tree(else_block)?;
                    self.indent -= 1;
                    self.emit_indent()?;
                    writeln!(self.writer, "}}")?;
                }
            }
        }
        Ok(())
    }

    fn emit_integer_set(
        &mut self,
        set: &raffine::affine::IntegerSet,
        operands: &[ValID],
    ) -> Result<()> {
        write!(self.writer, "(")?;
        for i in 0..set.num_constraints() {
            if i > 0 {
                write!(self.writer, " && ")?;
            }
            let expr = set.get_constraint(i as isize);
            write!(self.writer, "((")?;
            let operands = operands
                .iter()
                .map(|&operand| match operand {
                    ValID::IVar(x) | ValID::Symbol(x) => x,
                    ValID::Global(_) | ValID::Memref(_) => {
                        unreachable!("global/memref cannot be used as operand")
                    }
                })
                .collect::<Vec<_>>();
            self.emit_affine_expr(expr, &operands)?;
            if set.is_constraint_equal(i as isize) {
                write!(self.writer, ") == 0)")?;
            } else {
                write!(self.writer, ") >= 0)")?; // need to confirm this
            }
        }
        write!(self.writer, ")")?;
        Ok(())
    }

    fn emit_affine_map(
        &mut self,
        map: &raffine::affine::AffineMap,
        operands: &[ValID],
    ) -> Result<()> {
        let operands = operands
            .iter()
            .map(|&operand| match operand {
                ValID::IVar(x) | ValID::Symbol(x) => x,
                ValID::Global(_) | ValID::Memref(_) => {
                    unreachable!("global/memref cannot be used as operand")
                }
            })
            .collect::<Vec<_>>();
        for i in 0..map.num_results() {
            let expr = map
                .get_result_expr(i as isize)
                .ok_or_else(|| anyhow!("invalid affine map: result {i} does not exist in map"))?;
            if i > 0 {
                write!(self.writer, "][")?;
            }
            self.emit_affine_expr(expr, &operands)?;
        }
        Ok(())
    }

    fn emit_access(&mut self, array: ValID, operands: &[ValID], map: AffineMap) -> Result<()> {
        let name = array_c_name(array)
            .ok_or_else(|| anyhow!("expected memref/global in access, found: {array}"))?;
        if self.mode == AccessMode::Threaded {
            // Perform the access and record (cycle counter, reference, block);
            // in the sizing pass only count it.
            let reference = self.reference;
            self.reference += 1;
            self.ref_arrays.push(name.clone());
            write!(self.writer, "{{ if (__count) {{ __n++; }} else {{ ")?;
            write!(self.writer, "{name}[")?;
            self.emit_affine_map(&map, operands)?;
            write!(self.writer, "] = 0; ")?;
            write!(
                self.writer,
                "__rec({reference}u, __OFF_{name} + (unsigned long)((const volatile char *)&{name}["
            )?;
            self.emit_affine_map(&map, operands)?;
            writeln!(self.writer, "] - (const volatile char *)&{name})); }} }}")?;
            return Ok(());
        }
        if self.mode != AccessMode::Store {
            // Route the access through the logical (block-aligned) offset of
            // the element: `__OFF_name + byte offset within the array`. The
            // array itself is only used as a constant-folded address
            // calculator. `--hash` then permutes and stores; the trace mode
            // records the offset instead of touching memory.
            let sink = match self.mode {
                AccessMode::Hashed => "__access",
                AccessMode::Trace if self.hashed_trace => "__trace_hashed",
                AccessMode::Trace => "__trace",
                AccessMode::Store | AccessMode::Threaded => unreachable!(),
            };
            write!(
                self.writer,
                "{{ unsigned long __o = (unsigned long)((const volatile char *)&{name}["
            )?;
            self.emit_affine_map(&map, operands)?;
            write!(self.writer, "] - (const volatile char *)&{name});")?;
            if self.mode == AccessMode::Trace {
                // An access past the array would silently land in the next
                // array's logical range; abort instead (the cachegrind build
                // faults on the same access).
                write!(
                    self.writer,
                    " if (__builtin_expect(__o >= __SIZE_{name}, 0)) __trace_oob(\"{name}\", __o, __SIZE_{name});"
                )?;
            }
            write!(
                self.writer,
                r#" {sink}(__OFF_{name} + __o); __asm__ __volatile__ ("" ::: "memory"); }}"#
            )?;
            return Ok(());
        }
        write!(self.writer, "{{ {name}[")?;
        self.emit_affine_map(&map, operands)?;
        write!(
            self.writer,
            r#"] = 0; __asm__ __volatile__ ("" ::: "memory"); }}"#
        )?;
        Ok(())
    }

    fn emit_affine_expr(&mut self, expr: AffineExpr, operands: &[usize]) -> Result<()> {
        match expr.get_kind() {
            raffine::affine::AffineExprKind::Add
            | raffine::affine::AffineExprKind::FloorDiv
            | raffine::affine::AffineExprKind::Mul
            | raffine::affine::AffineExprKind::Mod => {
                let operator = match expr.get_kind() {
                    raffine::affine::AffineExprKind::Add => "+",
                    raffine::affine::AffineExprKind::FloorDiv => "/",
                    raffine::affine::AffineExprKind::Mul => "*",
                    raffine::affine::AffineExprKind::Mod => "%",
                    _ => unreachable!(),
                };
                let lhs = expr
                    .get_lhs()
                    .ok_or_else(|| anyhow!("addition should have lhs"))?;
                let rhs = expr
                    .get_rhs()
                    .ok_or_else(|| anyhow!("addition should have rhs"))?;
                write!(self.writer, "(")?;
                self.emit_affine_expr(lhs, operands)?;
                write!(self.writer, " {operator}")?;
                self.emit_affine_expr(rhs, operands)?;
                write!(self.writer, ")")?;
            }

            raffine::affine::AffineExprKind::Dim | raffine::affine::AffineExprKind::Symbol => {
                let operand = expr
                    .get_position()
                    .ok_or_else(|| anyhow!("dimension expression should have position"))?
                    as usize;
                let target = *operands
                    .get(operand)
                    .ok_or_else(|| anyhow!("invalid operand index"))?;
                let prefix = if matches!(expr.get_kind(), raffine::affine::AffineExprKind::Symbol) {
                    "SYM"
                } else {
                    "ivar"
                };
                write!(self.writer, "{prefix}_{target}",)?;
            }
            raffine::affine::AffineExprKind::CeilDiv => {
                let lhs = expr
                    .get_lhs()
                    .ok_or_else(|| anyhow!("ceil division should have lhs"))?;
                let rhs = expr
                    .get_rhs()
                    .ok_or_else(|| anyhow!("ceil division should have rhs"))?;
                let decomposed = (lhs + lhs % rhs) / rhs;
                self.emit_affine_expr(decomposed, operands)?;
            }
            raffine::affine::AffineExprKind::Constant => {
                let value = expr
                    .get_value()
                    .ok_or_else(|| anyhow!("constant expression should have value"))?;
                if value < 0 {
                    write!(self.writer, "(")?;
                }
                write!(self.writer, "{value}")?;
                if value < 0 {
                    write!(self.writer, ")")?;
                }
            }
        }
        Ok(())
    }
}

#[derive(Parser)]
struct Cli {
    #[arg(long, short)]
    input: PathBuf,

    /// name of the target function to extract
    /// if not specified, the program will try to find first function
    #[arg(short = 'f', long)]
    target_function: Option<String>,

    // /// target affine loop attribute
    // /// if not specified, the program will try to find first affine loop in the function
    // #[arg(short = 'l', long)]
    // target_affine_loop: Option<String>,
    /// valgrind path
    #[arg(long, default_value = "valgrind")]
    valgrind_path: String,

    /// block size (D1)
    #[arg(long, default_value = "64", short = 'B')]
    d1_block_size: usize,

    /// associativity of the cache
    /// if not specified, the program will assume fully associative
    #[arg(long, short = 'A')]
    d1_associativity: Option<usize>,

    /// number of blocks upper bound
    #[arg(long, short = 'C')]
    d1_cache_size: usize,

    /// block size (LL)
    #[arg(long, default_value = "64", short = 'b')]
    ll_block_size: usize,

    /// associativity of the second level cache
    #[arg(long, short = 'a')]
    ll_associativity: usize,

    /// cache size of the second level cache
    #[arg(long, short = 'c')]
    ll_cache_size: usize,

    /// Do batched run from block size to cache size, stepping by block size
    #[arg(long)]
    batched: bool,

    /// Permute block addresses in the emitted program so cachegrind observes
    /// a uniform (hashed) set mapping instead of the biased modulo mapping
    #[arg(long)]
    hash: bool,

    /// Explicit comma-separated list of D1 cache sizes (bytes) to simulate.
    /// Overrides the `--batched` range.
    #[arg(long, value_delimiter = ',')]
    cache_sizes: Option<Vec<usize>>,

    /// Write a copy of the emitted C++ program to this path (for inspection).
    #[arg(long)]
    dump_program: Option<PathBuf>,

    /// Instead of running cachegrind, compile a native trace generator to this
    /// path and exit. The generator writes the kernel's access sequence to
    /// stdout as Dinero IV binary records (`-informat b`): 32-bit little-endian
    /// logical byte offset, 16-bit size 8, one write-type byte, one pad byte.
    /// Arrays are laid out back-to-back, each padded to the D1 block size, so
    /// the trace is a pure function of the loop nest and the array shapes.
    #[arg(long)]
    emit_trace_program: Option<PathBuf>,

    /// Round the trailing dimension of every declared array up to a multiple
    /// of this many elements, so each row starts on a cache line (with 8
    /// doubles per 64-byte line). The analytical model treats rows that way
    /// implicitly; 1 keeps the declared (packed) layout.
    #[arg(long, default_value = "1")]
    row_align: usize,

    /// Disable the thermal cool-down monitor (which pauses simulation while
    /// the CPU's Tctl/Tccd sensors read >= 70 C). Use on batch machines.
    #[arg(long)]
    no_cooldown: bool,

    /// Instead of running cachegrind, compile a program that runs the loop
    /// nest on `--threads` real threads (outermost loop, static chunks of
    /// `--chunk` iterations, 0 = OpenMP's default) and records every access
    /// as (cycle counter, reference, block) per thread; the program takes an
    /// output prefix and writes `<prefix>.<tid>` and `<prefix>.meta`.
    #[arg(long)]
    emit_parallel_trace_program: Option<PathBuf>,

    /// Thread count for --emit-parallel-trace-program.
    #[arg(long, default_value = "1")]
    threads: usize,

    /// Static chunk size for --emit-parallel-trace-program (0 = ceil(trip / threads)).
    #[arg(long, default_value = "0")]
    chunk: usize,

    /// Database file to store the results
    #[arg(long, short = 'd', default_value = "/tmp/cachegrind.db")]
    database: PathBuf,
}

#[derive(Debug, Clone)]
struct Record {
    program: String,
    d1_cache_size: usize,
    d1_associativity: usize,
    d1_block_size: usize,
    ll_associativity: usize,
    ll_cache_size: usize,
    ll_block_size: usize,
    d1_miss_count: usize,
    ll_miss_count: usize,
    total_access: usize,
    process_time: usize,
    hashed: bool,
}

fn extract_target<'ctx>(
    module: &'ctx Module<'ctx>,
    options: &Cli,
    context: &'ctx Context,
    dom: &'ctx DominanceInfo<'ctx>,
) -> anyhow::Result<&'ctx Tree<'ctx>> {
    let body = module.body();
    fn locate_function<'a, 'b, F>(
        cursor: Option<OperationRef<'a, 'b>>,
        options: &'_ Cli,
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
    // fn locate_loop<'a, 'b, F>(
    //     cursor: Option<OperationRef<'a, 'b>>,
    //     options: &'_ Cli,
    //     conti: F,
    // ) -> anyhow::Result<&'a Tree<'a>>
    // where
    //     F: for<'c> FnOnce(OperationRef<'a, 'c>) -> anyhow::Result<&'a Tree<'a>>,
    // {
    //     let Some(op) = cursor else {
    //         return Err(anyhow!("No operation found"));
    //     };
    //     if op.name().as_string_ref().as_str()? == "affine.for" {
    //         if let Some(name) = options.target_affine_loop.as_deref() {
    //             if op.has_attribute(name) {
    //                 debug!("Found target affine loop: {}", name);
    //                 return conti(op);
    //             }
    //         } else {
    //             return conti(op);
    //         }
    //     }
    //     locate_loop(op.next_in_block(), options, conti)
    // }

    let cursor = body.first_operation();
    locate_function(cursor, options, move |func| {
        Ok(context.build_func_tree(func, dom, false)?)
    })
}

impl Record {
    fn insert(&self, database: &Pool<SqliteConnectionManager>) -> Result<()> {
        database
            .get()?
            .execute(
                r#"INSERT INTO records (
                    program,
                    d1_block_size,
                    d1_associativity,
                    d1_cache_size,
                    ll_block_size,
                    ll_associativity,
                    ll_cache_size,
                    d1_miss_count,
                    ll_miss_count,
                    total_access,
                    process_time,
                    hashed
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(program, d1_block_size, d1_associativity, d1_cache_size, ll_block_size, ll_associativity, ll_cache_size, hashed) DO UPDATE SET
                    d1_miss_count = excluded.d1_miss_count,
                    ll_miss_count = excluded.ll_miss_count,
                    total_access = excluded.total_access,
                    process_time = excluded.process_time"#,
                rusqlite::params![
                    self.program,
                    self.d1_block_size,
                    self.d1_associativity,
                    self.d1_cache_size,
                    self.ll_block_size,
                    self.ll_associativity,
                    self.ll_cache_size,
                    self.d1_miss_count,
                    self.ll_miss_count,
                    self.total_access,
                    self.process_time,
                    self.hashed,
                ],
            )
            .with_context(|| format!("cannot store the result for {} bytes", self.d1_cache_size))?;
        Ok(())
    }
}

struct GlobalArrayDeclaration {
    name: String,
    size: Box<[usize]>,
}

fn array_c_name(array: ValID) -> Option<String> {
    match array {
        ValID::Memref(id) => Some(format!("ARRAY_{id}")),
        ValID::Global(name) => Some(name.to_string()),
        _ => None,
    }
}

fn collect_accessed_arrays(tree: &Tree, out: &mut Vec<String>) {
    match tree {
        Tree::For { body, .. } => collect_accessed_arrays(body, out),
        Tree::Block(children) => {
            for child in children.iter() {
                collect_accessed_arrays(child, out);
            }
        }
        Tree::If { then, r#else, .. } => {
            collect_accessed_arrays(then, out);
            if let Some(r#else) = r#else {
                collect_accessed_arrays(r#else, out);
            }
        }
        Tree::Access { memref, .. } => {
            if let Some(name) = array_c_name(*memref)
                && !out.contains(&name)
            {
                out.push(name);
            }
        }
    }
}

/// `simulation.dims` names arrays by their `ARRAY_<k>` id, which raffine
/// assigns in order of first access. A mis-ordered attribute would silently
/// simulate the wrong footprint, so refuse any access whose rank differs
/// from the declared shape.
fn check_access_ranks(tree: &Tree, declared: &[GlobalArrayDeclaration]) -> Result<()> {
    match tree {
        Tree::For { body, .. } => check_access_ranks(body, declared),
        Tree::Block(children) => children
            .iter()
            .try_for_each(|c| check_access_ranks(c, declared)),
        Tree::If { then, r#else, .. } => {
            check_access_ranks(then, declared)?;
            r#else
                .as_ref()
                .map_or(Ok(()), |e| check_access_ranks(e, declared))
        }
        Tree::Access { memref, map, .. } => {
            let Some(name) = array_c_name(*memref) else {
                return Ok(());
            };
            let Some(decl) = declared.iter().find(|d| d.name == name) else {
                return Ok(());
            };
            let rank = map.num_results();
            if rank != decl.size.len() {
                return Err(anyhow!(
                    "{name} is accessed with {rank} subscripts but declared with {} dimensions; \
                     `simulation.dims` entries must follow the order in which arrays are first \
                     accessed (that is how ARRAY_<k> ids are assigned)",
                    decl.size.len()
                ));
            }
            Ok(())
        }
    }
}

/// Parse the module's `simulation.dims` attribute:
/// `"ARRAY_0:200x220;ARRAY_1:200x240"` — a `;`-separated list of
/// `NAME:D0xD1x...` entries describing arrays of `double`.
fn parse_simulation_dims(raw: &str) -> Result<Vec<GlobalArrayDeclaration>> {
    let mut out = Vec::new();
    for entry in raw.split(';').map(str::trim).filter(|s| !s.is_empty()) {
        let (name, dims) = entry.split_once(':').ok_or_else(|| {
            anyhow!("simulation.dims entry `{entry}` is not of the form NAME:D0xD1x...")
        })?;
        let size = dims
            .split('x')
            .map(|d| d.trim().parse::<usize>())
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| anyhow!("simulation.dims entry `{entry}` has a non-numeric dimension"))?;
        if size.is_empty() || size.iter().any(|&d| d == 0) {
            return Err(anyhow!(
                "simulation.dims entry `{entry}` has an empty dimension"
            ));
        }
        out.push(GlobalArrayDeclaration {
            name: name.trim().to_string(),
            size: size.into_boxed_slice(),
        });
    }
    Ok(out)
}

/// Emit the `--hash` support code: per-array logical byte offsets, one
/// block-aligned arena, and a bijective permutation of block numbers so
/// every power-of-two set count sees a uniform set mapping. Block identity
/// is preserved exactly (distinct logical blocks map to distinct arena
/// blocks), so fully-associative behavior is unchanged.
/// Logical layout shared by `--hash` and the trace generator: arrays of
/// `double` laid out back-to-back in declaration order, each padded to a
/// block boundary. Returns `(name, byte offset)` per array and the total size.
fn logical_layout<'a>(
    flag: &str,
    declared: &'a [GlobalArrayDeclaration],
    accessed: &[String],
    block_size: usize,
) -> Result<(Vec<(&'a str, u64)>, u64)> {
    for name in accessed {
        if !declared.iter().any(|a| a.name == *name) {
            return Err(anyhow!(
                "{flag} needs the size of every accessed array, but `{name}` is not declared \
                 via memref.global, memref.alloc, or the module's `simulation.dims` attribute"
            ));
        }
    }
    let block = block_size as u64;
    let mut offsets = Vec::new();
    let mut next = 0u64;
    for array in declared {
        let bytes = array.size.iter().product::<usize>() as u64 * 8;
        offsets.push((array.name.as_str(), next));
        next += bytes.div_ceil(block) * block;
    }
    Ok((offsets, next))
}

/// Emit the `--emit-trace-program` support code: per-array logical byte
/// offsets and a buffered writer of Dinero IV binary records to stdout.
fn emit_trace_preamble<W: Write>(
    w: &mut W,
    declared: &[GlobalArrayDeclaration],
    accessed: &[String],
    block_size: usize,
    hashed: bool,
) -> Result<()> {
    let (offsets, total) = logical_layout("--emit-trace-program", declared, accessed, block_size)?;
    if total > u64::from(u32::MAX) {
        return Err(anyhow!(
            "--emit-trace-program: logical footprint {total} bytes exceeds Dinero IV's 32-bit addresses"
        ));
    }
    writeln!(
        w,
        "\n// --emit-trace-program: Dinero IV binary trace of logical offsets"
    )?;
    writeln!(w, "#include <stdio.h>")?;
    for (name, off) in &offsets {
        writeln!(w, "static const unsigned long __OFF_{name} = {off}UL;")?;
    }
    for array in declared {
        let bytes = array.size.iter().product::<usize>() as u64 * 8;
        writeln!(w, "static const unsigned long __SIZE_{} = {bytes}UL;", array.name)?;
    }
    writeln!(w, "static void __trace_oob(const char *name, unsigned long off, unsigned long size) {{")?;
    writeln!(w, "\tfprintf(stderr, \"trace: %s accessed at byte %lu beyond its %lu bytes\\n\", name, off, size); __builtin_trap();")?;
    writeln!(w, "}}")?;
    writeln!(w, "static unsigned char __TRACE_BUF[1UL << 20];")?;
    writeln!(w, "static unsigned long __TRACE_N = 0;")?;
    writeln!(
        w,
        "static void __trace_flush(void) {{ if (__TRACE_N) fwrite(__TRACE_BUF, 1, __TRACE_N, stdout); __TRACE_N = 0; }}"
    )?;
    // Record layout is what binaryfmt.c in d4-7 reads: little-endian 4-byte
    // address, little-endian 2-byte size, 1-byte access type (D4XWRITE = 1,
    // matching the volatile stores cachegrind sees), 1 pad byte.
    writeln!(
        w,
        "static inline __attribute__((always_inline)) void __trace(unsigned long a) {{"
    )?;
    writeln!(w, "\tunsigned char *r = __TRACE_BUF + __TRACE_N;")?;
    writeln!(
        w,
        "\tr[0] = (unsigned char)a; r[1] = (unsigned char)(a >> 8); r[2] = (unsigned char)(a >> 16); r[3] = (unsigned char)(a >> 24);"
    )?;
    writeln!(w, "\tr[4] = 8; r[5] = 0; r[6] = 1; r[7] = 0;")?;
    writeln!(
        w,
        "\t__TRACE_N += 8; if (__TRACE_N == sizeof __TRACE_BUF) __trace_flush();"
    )?;
    writeln!(w, "}}")?;
    if hashed {
        let block = block_size as u64;
        let log2b = block.trailing_zeros();
        let total_blocks = (total >> log2b).max(1);
        emit_perm(w, total_blocks)?;
        writeln!(
            w,
            "static inline __attribute__((always_inline)) void __trace_hashed(unsigned long a) {{"
        )?;
        writeln!(
            w,
            "\t__trace((__perm(a >> {log2b}) << {log2b}) | (a & {offmask}UL));",
            offmask = block - 1
        )?;
        writeln!(w, "}}")?;
    }
    Ok(())
}

/// Emit `__perm`, the bijective xorshift-multiply permutation of block numbers
/// over the `k`-bit domain covering `total_blocks` (see `--hash`). Returns
/// `(k, mask)`.
fn emit_perm<W: Write>(w: &mut W, total_blocks: u64) -> Result<(u32, u64)> {
    let k = total_blocks.next_power_of_two().trailing_zeros();
    let mask = (1u64 << k) - 1;
    // `x ^= x >> 0` is the zero map, not a bijection — clamp shifts to >= 1.
    let s1 = (k / 2).max(1);
    let s2 = (k / 3).max(1);
    writeln!(
        w,
        "static inline __attribute__((always_inline)) unsigned long __perm(unsigned long x) {{"
    )?;
    writeln!(w, "\tx ^= x >> {s1}; x = (x * 0x9E3779B97F4A7C15UL) & {mask}UL;")?;
    writeln!(w, "\tx ^= x >> {s2}; x = (x * 0xBF58476D1CE4E5B9UL) & {mask}UL;")?;
    writeln!(w, "\tx ^= x >> {s1}; return x;")?;
    writeln!(w, "}}")?;
    Ok((k, mask))
}

/// Emit the `--emit-parallel-trace-program` support code: logical offsets,
/// a per-thread preallocated record buffer, the cycle-counter read, and a
/// `main` that sizes the buffers in a counting pass, runs the recording pass
/// on `threads` pinned threads, and writes `<prefix>.<tid>` plus
/// `<prefix>.meta`, whose `waited` line tells how long a thread had to wait for
/// its CPU, as a part of the run. Thread `t` is pinned to the `t`-th CPU that the process
/// may use, so the caller selects the CPUs with the affinity mask (`taskset`).
fn emit_threaded_preamble<W: Write>(
    w: &mut W,
    declared: &[GlobalArrayDeclaration],
    accessed: &[String],
    block_size: usize,
    threads: usize,
    chunk: usize,
) -> Result<()> {
    let (offsets, total) =
        logical_layout("--emit-parallel-trace-program", declared, accessed, block_size)?;
    if total > u64::from(u32::MAX) * block_size as u64 {
        return Err(anyhow!("logical footprint too large for 32-bit block ids"));
    }
    let log2b = (block_size as u64).trailing_zeros();
    writeln!(w, "\n// --emit-parallel-trace-program: {threads} threads, static chunk {chunk} (0 = ceil(trip/T))")?;
    writeln!(w, "#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n#include <pthread.h>\n#include <sched.h>\n#include <time.h>\n#include <sys/statvfs.h>")?;
    for (name, off) in &offsets {
        writeln!(w, "static const unsigned long __OFF_{name} = {off}UL;")?;
    }
    // Array table for the .meta file: name, logical byte offset, byte size.
    writeln!(w, "static const unsigned __NARR = {}u;", offsets.len())?;
    write!(w, "static const char *const __ARR_NAME[] = {{")?;
    for (name, _) in &offsets {
        write!(w, "\"{name}\", ")?;
    }
    writeln!(w, "0}};")?;
    write!(w, "static const unsigned long __ARR_OFF[] = {{")?;
    for (_, off) in &offsets {
        write!(w, "{off}UL, ")?;
    }
    writeln!(w, "0}};")?;
    write!(w, "static const unsigned long __ARR_BYTES[] = {{")?;
    for array in declared {
        let bytes = array.size.iter().product::<usize>() as u64 * 8;
        write!(w, "{bytes}UL, ")?;
    }
    writeln!(w, "0}};")?;
    writeln!(w, "static const unsigned __T = {threads}u;")?;
    writeln!(w, "static const long __chunk = {chunk}L;")?;
    writeln!(w, "static const unsigned long __BLOCK = {block_size}UL;")?;
    writeln!(w, "struct __Rec {{ unsigned long long tsc; unsigned int ref; unsigned int block; }};")?;
    // Per-thread record buffer. The parallel pass preallocates exactly
    // (count + 1) records so the flush branch never fires there; the
    // sequential pass streams a bounded buffer to a file instead.
    writeln!(w, "static __thread struct __Rec *__buf; static __thread unsigned long __n, __cap; static __thread FILE *__seqf;")?;
    writeln!(w, "static int __seq = 0;")?;
    writeln!(w, "#if defined(__x86_64__)")?;
    writeln!(w, "static inline unsigned long long __now(void) {{ return __builtin_ia32_rdtsc(); }}")?;
    writeln!(w, "#elif defined(__aarch64__)")?;
    writeln!(w, "static inline unsigned long long __now(void) {{ unsigned long long v; __asm__ volatile(\"mrs %0, cntvct_el0\" : \"=r\"(v)); return v; }}")?;
    writeln!(w, "#else\n#error \"no cycle counter for this architecture\"\n#endif")?;
    writeln!(w, "static void __save(const struct __Rec *buf, unsigned long n, FILE *f) {{")?;
    writeln!(w, "\tif (fwrite(buf, sizeof(struct __Rec), n, f) != n) {{ perror(\"cannot write the trace\"); exit(1); }}")?;
    writeln!(w, "}}")?;
    writeln!(w, "static void __close(FILE *f) {{ if (fclose(f)) {{ perror(\"cannot write the trace\"); exit(1); }} }}")?;
    writeln!(w, "static void __flush(void) {{")?;
    writeln!(w, "\tif (!__seqf) {{ fprintf(stderr, \"record buffer overflow\\n\"); abort(); }}")?;
    writeln!(w, "\t__save(__buf, __n, __seqf); __n = 0;")?;
    writeln!(w, "}}")?;
    writeln!(w, "static inline __attribute__((always_inline)) void __rec(unsigned ref, unsigned long a) {{")?;
    writeln!(w, "\tif (__builtin_expect(__n == __cap, 0)) __flush();")?;
    writeln!(w, "\tstruct __Rec *r = __buf + __n++; r->tsc = __now(); r->ref = ref; r->block = (unsigned)(a >> {log2b});")?;
    writeln!(w, "}}")?;
    Ok(())
}

fn emit_threaded_main<W: Write>(w: &mut W, threads: usize) -> Result<()> {
    writeln!(w, r#"
struct __Arg {{ unsigned tid; int cpu; int pin_error; int count; unsigned long n; struct __Rec *buf; double start, end, busy; }};
static double __seconds(clockid_t clock) {{ struct timespec t; clock_gettime(clock, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }}
static void *__run(void *p) {{
	struct __Arg *a = (struct __Arg *)p;
	cpu_set_t set; CPU_ZERO(&set); CPU_SET(a->cpu, &set);
	a->pin_error = pthread_setaffinity_np(pthread_self(), sizeof set, &set);
	if (a->pin_error) return 0;
	__buf = a->buf; __n = 0; __cap = a->n + 1; __seqf = 0;
	a->start = __seconds(CLOCK_MONOTONIC); a->busy = __seconds(CLOCK_THREAD_CPUTIME_ID);
	__kernel(a->tid, a->count);
	a->busy = __seconds(CLOCK_THREAD_CPUTIME_ID) - a->busy; a->end = __seconds(CLOCK_MONOTONIC);
	a->n = __n;
	return 0;
}}
static void __run_threads(struct __Arg *args) {{
	pthread_t th[{threads}];
	for (unsigned t = 0; t < {threads}u; t++) {{
		int err = pthread_create(&th[t], 0, __run, &args[t]);
		if (err) {{ fprintf(stderr, "cannot start thread %u: %s\n", t, strerror(err)); exit(1); }}
	}}
	for (unsigned t = 0; t < {threads}u; t++) pthread_join(th[t], 0);
	for (unsigned t = 0; t < {threads}u; t++) if (args[t].pin_error) {{
		fprintf(stderr, "cannot pin thread %u to CPU %d: %s\n", t, args[t].cpu, strerror(args[t].pin_error)); exit(1);
	}}
}}
int main(int argc, char **argv) {{
	if (argc < 2) {{ fprintf(stderr, "usage: %s <output prefix> [--no-seq]\n", argv[0]); return 2; }}
	int want_seq = !(argc > 2 && strcmp(argv[2], "--no-seq") == 0);
	struct __Arg args[{threads}];
	cpu_set_t allowed; unsigned cpus = 0;
	if (sched_getaffinity(0, sizeof allowed, &allowed)) {{ perror("cannot read the CPU affinity"); return 1; }}
	for (int c = 0; c < CPU_SETSIZE && cpus < {threads}u; c++) if (CPU_ISSET(c, &allowed)) args[cpus++].cpu = c;
	if (cpus < {threads}u) {{ fprintf(stderr, "{threads} threads need {threads} CPUs, but this program may use only %u\n", cpus); return 1; }}
	// pass 1: count accesses per thread, so pass 2 never reallocates
	for (unsigned t = 0; t < {threads}u; t++) {{ args[t].tid = t; args[t].count = 1; args[t].n = 0; args[t].buf = 0; }}
	__run_threads(args);
	unsigned long total = 0;
	for (unsigned t = 0; t < {threads}u; t++) total += args[t].n;
	char path[4096];
	snprintf(path, sizeof path, "%s.meta", argv[1]);
	FILE *meta = fopen(path, "w"); if (!meta) {{ perror(path); return 1; }}
	struct statvfs disk;
	double need = (double)total * sizeof(struct __Rec) * (want_seq ? 2 : 1);
	if (fstatvfs(fileno(meta), &disk) == 0 && (double)disk.f_bavail * disk.f_frsize < need) {{
		fprintf(stderr, "the trace needs %.1f GiB, but only %.1f GiB are free at %s\n",
		        need / (1ul << 30), (double)disk.f_bavail * disk.f_frsize / (1ul << 30), argv[1]);
		return 1;
	}}
	for (unsigned t = 0; t < {threads}u; t++) {{
		args[t].buf = (struct __Rec *)malloc((args[t].n + 1) * sizeof(struct __Rec));
		if (!args[t].buf) {{ fprintf(stderr, "cannot allocate %lu records for thread %u\n", args[t].n, t); return 1; }}
		memset(args[t].buf, 0, (args[t].n + 1) * sizeof(struct __Rec)); // touch pages before timing
		args[t].count = 0;
	}}
	// pass 2: run and record
	unsigned long long t0 = __now();
	__run_threads(args);
	unsigned long long t1 = __now();
	fprintf(meta, "threads %u\nchunk %ld\nblock %lu\nticks %llu\n", {threads}u, __chunk, __BLOCK, t1 - t0);
	double first = args[0].start, last = args[0].end, waited = 0;
	for (unsigned t = 1; t < {threads}u; t++) {{
		if (args[t].start < first) first = args[t].start;
		if (args[t].end > last) last = args[t].end;
	}}
	for (unsigned t = 0; t < {threads}u; t++) {{
		double w = args[t].end - first - args[t].busy;
		if (w > waited) waited = w;
	}}
	fprintf(meta, "waited %.3f\n", waited / (last - first));
	for (unsigned k = 0; k < __NARR; k++) fprintf(meta, "array %s %lu %lu\n", __ARR_NAME[k], __ARR_OFF[k], __ARR_BYTES[k]);
	for (unsigned r = 0; r < __NREF; r++) fprintf(meta, "ref %u %s\n", r, __REF_ARRAY[r]);
	for (unsigned t = 0; t < {threads}u; t++) {{
		snprintf(path, sizeof path, "%s.%u", argv[1], t);
		FILE *f = fopen(path, "wb"); if (!f) {{ perror(path); return 1; }}
		__save(args[t].buf, args[t].n, f); __close(f);
		fprintf(meta, "thread %u records %lu\n", t, args[t].n);
		free(args[t].buf);
	}}
	// pass 3 (optional): the same nest sequentially, streamed to <prefix>.seq,
	// for the sequential reuse interval of the data the parallel run shared.
	if (want_seq) {{
		snprintf(path, sizeof path, "%s.seq", argv[1]);
		FILE *f = fopen(path, "wb"); if (!f) {{ perror(path); return 1; }}
		__seq = 1; __seqf = f; __cap = 1ul << 20; __n = 0;
		__buf = (struct __Rec *)malloc(__cap * sizeof(struct __Rec));
		if (!__buf) {{ fprintf(stderr, "cannot allocate the sequential buffer\n"); return 1; }}
		__kernel(0, 0);
		__flush(); __close(f); free(__buf);
		fprintf(meta, "sequential 1\n");
	}}
	__close(meta);
	return 0;
}}"#)?;
    Ok(())
}

fn emit_hash_preamble<W: Write>(
    w: &mut W,
    declared: &[GlobalArrayDeclaration],
    accessed: &[String],
    block_size: usize,
) -> Result<()> {
    let (offsets, next) = logical_layout("--hash", declared, accessed, block_size)?;
    let block = block_size as u64;
    let log2b = block.trailing_zeros();
    let total_blocks = (next >> log2b).max(1);
    writeln!(
        w,
        "\n// --hash: uniform set-index permutation over {total_blocks} logical blocks"
    )?;
    for (name, off) in &offsets {
        writeln!(w, "static const unsigned long __OFF_{name} = {off}UL;")?;
    }
    // k-bit domain of the permutation; low bits are the (hashed) set index.
    // Force-inlined pure register arithmetic: a call would push a return
    // address and any spill would touch the stack, and cachegrind counts
    // both as data references. The chain keeps <= 3 values live.
    let (_, mask) = emit_perm(w, total_blocks)?;
    let arena = (mask + 1) << log2b;
    writeln!(
        w,
        "alignas(4096) static volatile unsigned char __ARENA[{arena}UL];"
    )?;
    writeln!(
        w,
        "static inline __attribute__((always_inline)) void __access(unsigned long a) {{"
    )?;
    writeln!(
        w,
        "\t__ARENA[(__perm(a >> {log2b}) << {log2b}) | (a & {offmask}UL)] = 0;",
        offmask = block - 1
    )?;
    writeln!(w, "}}")?;
    Ok(())
}

fn extract_global_arrays(module: &Module) -> anyhow::Result<Vec<GlobalArrayDeclaration>> {
    let mut arrays = vec![];
    let body = module.body();
    let op = body.first_operation();
    fn collect_arrays(
        operation: OperationRef,
        arrays: &mut Vec<GlobalArrayDeclaration>,
    ) -> anyhow::Result<()> {
        if operation.name().as_string_ref().as_str()? == "memref.global" {
            let sym_name = operation.attribute("sym_name")?;
            let sym_name = StringAttribute::try_from(sym_name)?
                .to_string()
                .trim_matches('"')
                .to_string();
            let type_attr = operation.attribute("type")?;
            let type_attr = TypeAttribute::try_from(type_attr)?;
            let memref_type = type_attr.value();
            let memref_type = MemRefType::try_from(memref_type)?;
            let rank = memref_type.rank();
            let mut shape = Vec::with_capacity(rank);
            for dim in 0..rank {
                let DimSize::Static(size) = memref_type.dim_size(dim)? else {
                    return Err(anyhow!("dynamic dimension size is not supported"));
                };
                shape.push(size as usize);
            }
            arrays.push(GlobalArrayDeclaration {
                name: sym_name,
                size: shape.into_boxed_slice(),
            });
        }
        if let Some(next_op) = operation.next_in_block() {
            collect_arrays(next_op, arrays)?;
        }
        Ok(())
    }
    if let Some(op) = op {
        collect_arrays(op, &mut arrays)?;
    }
    Ok(arrays)
}
fn extract_func_alloc_arrays(module: &Module) -> anyhow::Result<Vec<GlobalArrayDeclaration>> {
    let body = module.body();
    fn extract_func_op(operation: OperationRef) -> anyhow::Result<Vec<GlobalArrayDeclaration>> {
        if operation.name().as_string_ref().as_str()? == "func.func" {
            return collect_allocs(operation);
        }
        if let Some(next_op) = operation.next_in_block() {
            extract_func_op(next_op)
        } else {
            Err(anyhow!("No function found"))
        }
    }
    extract_func_op(
        body.first_operation()
            .ok_or_else(|| anyhow!("No operation found"))?,
    )
}
fn collect_allocs(func: OperationRef) -> anyhow::Result<Vec<GlobalArrayDeclaration>> {
    let mut arrays = vec![];
    let body = func
        .region(0)?
        .first_block()
        .ok_or_else(|| anyhow::anyhow!("No block found"))?;
    let op = body.first_operation();
    fn collect_arrays(
        operation: OperationRef,
        arrays: &mut Vec<GlobalArrayDeclaration>,
        mut allocated: usize,
    ) -> anyhow::Result<()> {
        if operation.name().as_string_ref().as_str()? == "memref.alloc" {
            let type_attr = operation.result(0)?.r#type();
            let memref_type = MemRefType::try_from(type_attr)?;
            let rank = memref_type.rank();
            let mut shape = Vec::with_capacity(rank);
            for dim in 0..rank {
                let DimSize::Static(size) = memref_type.dim_size(dim)? else {
                    return Err(anyhow!("dynamic dimension size is not supported"));
                };
                shape.push(size as usize);
            }
            arrays.push(GlobalArrayDeclaration {
                name: format!("ARRAY_{}", allocated),
                size: shape.into_boxed_slice(),
            });
            allocated += 1;
        }
        if let Some(next_op) = operation.next_in_block() {
            collect_arrays(next_op, arrays, allocated)?;
        }
        Ok(())
    }
    if let Some(op) = op {
        collect_arrays(op, &mut arrays, 0)?;
    }
    Ok(arrays)
}

/// cachegrind requires each cache's set count (size / (associativity *
/// block_size)) to be a power of two. Fails with a message naming the
/// offending cache and parameters if it is not — a non-power-of-two config
/// makes valgrind refuse to run, and a silently-recorded zero row is worse
/// than a loud failure.
fn check_cache_geometry(name: &str, size: usize, assoc: usize, block: usize) -> Result<()> {
    ensure!(
        assoc > 0 && block > 0,
        "{name} cache: assoc and block must be > 0"
    );
    let denom = assoc * block;
    ensure!(
        size % denom == 0,
        "{name} cache size {size} is not a multiple of assoc*block ({assoc}*{block}={denom})"
    );
    let sets = size / denom;
    ensure!(
        sets.is_power_of_two(),
        "{name} cache set count {sets} = {size}/({assoc}*{block}) is not a power of two;          cachegrind will refuse this config. Pick a size/assoc/block whose set count is a          power of two, or run a valid config and derive this associativity with assoc-conv."
    );
    Ok(())
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .init();
    let rcontext = Context::new();
    let args = Cli::parse();
    let source = std::fs::read_to_string(&args.input).unwrap();
    let module = Module::parse(rcontext.mlir_context(), &source).unwrap();
    let dom = DominanceInfo::new(&module);
    let target_tree = extract_target(&module, &args, &rcontext, &dom).unwrap();
    trace!("Extracted target tree: {:#}", target_tree);
    let workdir = tempfile::tempdir().unwrap();
    let program_path = workdir.path().join("program.cxx");
    let mut program_file = std::fs::File::create(&program_path).unwrap();
    if let Ok(attr) = module.as_operation().attribute("simulation.prologue") {
        let string = attr.to_string();
        let unescaped = unescaper::unescape(string.trim_matches('"')).unwrap();
        write!(program_file, "// Simulation Prologue:\n{unescaped}\n\n").unwrap();
    } else {
        trace!("No simulation prologue found");
    }
    let mut global_arrays = extract_global_arrays(&module).unwrap();
    global_arrays.extend(extract_func_alloc_arrays(&module).unwrap());
    let row_align = |arrays: &mut Vec<GlobalArrayDeclaration>| {
        assert!(args.row_align >= 1, "--row-align must be >= 1");
        for array in arrays.iter_mut() {
            if let Some(last) = array.size.last_mut() {
                *last = last.div_ceil(args.row_align) * args.row_align;
            }
        }
    };
    row_align(&mut global_arrays);
    // Every array starts on a D1 block boundary. The analytical model tiles
    // each array into blocks from its own base, and the logical layout used
    // by --hash and the trace generator does the same; without this, clang
    // would only 16-byte-align the globals and a row could straddle one
    // extra line.
    let align = args.d1_block_size.max(args.ll_block_size);
    for array in &global_arrays {
        write!(program_file, "alignas({align}) double {}[", array.name).unwrap();
        for (i, dim) in array.size.iter().enumerate() {
            if i > 0 {
                write!(program_file, "][").unwrap();
            }
            write!(program_file, "{dim}").unwrap();
        }
        writeln!(program_file, "];").unwrap();
    }
    if let Ok(attr) = module.as_operation().attribute("simulation.dims") {
        let string = attr.to_string();
        let mut dims_arrays = parse_simulation_dims(string.trim().trim_matches('"')).unwrap();
        row_align(&mut dims_arrays);
        for array in &dims_arrays {
            // volatile, matching the declarations legacy prologues carried
            write!(
                program_file,
                "alignas({align}) volatile double {}[",
                array.name
            )
            .unwrap();
            for (i, dim) in array.size.iter().enumerate() {
                if i > 0 {
                    write!(program_file, "][").unwrap();
                }
                write!(program_file, "{dim}").unwrap();
            }
            writeln!(program_file, "];").unwrap();
        }
        global_arrays.extend(dims_arrays);
    } else {
        trace!("No simulation.dims found");
    }
    check_access_ranks(target_tree, &global_arrays).unwrap();
    // `--hash` with `--emit-trace-program` records permuted block addresses,
    // giving Dinero IV the same uniform set mapping cachegrind gets.
    let mode = match (args.hash, args.emit_trace_program.is_some(), args.emit_parallel_trace_program.is_some()) {
        (_, _, true) => AccessMode::Threaded,
        (_, true, _) => AccessMode::Trace,
        (true, false, _) => AccessMode::Hashed,
        (false, false, _) => AccessMode::Store,
    };
    if mode != AccessMode::Store {
        assert!(
            args.d1_block_size == args.ll_block_size,
            "--hash/--emit-trace-program require equal D1/LL block sizes (got {} and {})",
            args.d1_block_size,
            args.ll_block_size
        );
        assert!(
            args.d1_block_size.is_power_of_two() && args.d1_block_size <= 4096,
            "--hash/--emit-trace-program require a power-of-two block size <= 4096"
        );
        let mut accessed = Vec::new();
        collect_accessed_arrays(target_tree, &mut accessed);
        if mode == AccessMode::Hashed {
            emit_hash_preamble(&mut program_file, &global_arrays, &accessed, args.d1_block_size)
                .unwrap();
        } else if mode == AccessMode::Threaded {
            emit_threaded_preamble(
                &mut program_file,
                &global_arrays,
                &accessed,
                args.d1_block_size,
                args.threads,
                args.chunk,
            )
            .unwrap();
        } else {
            emit_trace_preamble(
                &mut program_file,
                &global_arrays,
                &accessed,
                args.d1_block_size,
                args.hash,
            )
            .unwrap();
        }
    }
    let emitter = CProgramEmitter::new(program_file, mode, args.hash);
    emitter.emit(target_tree).unwrap();
    if mode == AccessMode::Threaded {
        let mut f = std::fs::OpenOptions::new().append(true).open(&program_path).unwrap();
        emit_threaded_main(&mut f, args.threads).unwrap();
    }
    info!("C program emitted:{}", {
        std::fs::read_to_string(&program_path).unwrap()
    });
    if let Some(dump) = &args.dump_program {
        std::fs::copy(&program_path, dump).expect("Failed to write --dump-program");
    }
    if let Some(exe) = &args.emit_parallel_trace_program {
        let status = std::process::Command::new("clang++")
            .arg(&program_path)
            .arg("-o")
            .arg(exe)
            .args(["-O2", "-pthread"])
            .current_dir(workdir.path())
            .status()
            .expect("Failed to compile threaded trace program");
        assert!(status.success(), "clang++ failed to build the threaded trace program");
        info!("threaded trace program written to {}", exe.display());
        return Ok(());
    }
    if let Some(trace_exe) = &args.emit_trace_program {
        // Hosted build: the generator only does address arithmetic and
        // buffered stdout writes, so no stackless/freestanding tricks apply.
        let status = std::process::Command::new("clang++")
            .arg(&program_path)
            .arg("-o")
            .arg(trace_exe)
            .args(["-O2"])
            .current_dir(workdir.path())
            .status()
            .expect("Failed to compile trace generator");
        assert!(
            status.success(),
            "clang++ failed to build the trace generator"
        );
        info!("trace generator written to {}", trace_exe.display());
        return Ok(());
    }
    let output_path = workdir.path().join("test.exe");
    let status = std::process::Command::new("clang++")
        .arg(&program_path)
        .arg("-o")
        .arg(&output_path)
        .args([
            "-static",
            "-nostdlib",
            "-fno-stack-protector",
            "-fno-pic",
            // -Os starves the register allocator (with --hash's permutation
            // arithmetic, and on plain nests deeper than ~5 loops), spilling
            // to the stack — and cachegrind counts every spill as a data
            // reference. -O2 keeps the access path stackless: the emitted
            // program then has exactly the loop nest's references plus the
            // handful of stack references of `_start` itself.
            "-O2",
            "-ffreestanding",
        ])
        .current_dir(workdir.path())
        .status()
        .expect("Failed to compile C program");
    assert!(
        status.success(),
        "clang++ failed to build the simulated program"
    );
    // Not from the pool, which repeats a failed open for 30 seconds.
    let conn = rusqlite::Connection::open(&args.database)
        .with_context(|| format!("cannot open database {}", args.database.display()))?;
    conn.busy_timeout(DATABASE_BUSY_TIMEOUT)?;
    conn.execute(
        r#"CREATE TABLE IF NOT EXISTS records (
            program TEXT NOT NULL,
            d1_block_size INTEGER NOT NULL,
            d1_associativity INTEGER NOT NULL,
            d1_cache_size INTEGER NOT NULL,
            ll_block_size INTEGER NOT NULL,
            ll_associativity INTEGER NOT NULL,
            ll_cache_size INTEGER NOT NULL,
            d1_miss_count INTEGER NOT NULL,
            ll_miss_count INTEGER NOT NULL,
            total_access INTEGER NOT NULL,
            process_time INTEGER NOT NULL,
            hashed INTEGER NOT NULL,
            PRIMARY KEY (program, d1_block_size, d1_associativity, d1_cache_size, ll_block_size, ll_associativity, ll_cache_size, hashed)
        )"#,
        (),
    )
    .with_context(|| format!("cannot write to database {}", args.database.display()))?;
    // CREATE TABLE IF NOT EXISTS silently keeps an old schema. Reject a database
    // without the `hashed` column here, before the simulations start.
    ensure!(
        conn.column_exists(None, "records", "hashed")?,
        "the table `records` in {} has no column `hashed`; use a new file for --database",
        args.database.display()
    );
    drop(conn);
    let manager = SqliteConnectionManager::file(&args.database)
        .with_init(|conn| conn.busy_timeout(DATABASE_BUSY_TIMEOUT));
    let pool = r2d2::Pool::new(manager)?;

    let program = args
        .input
        .file_name()
        .unwrap()
        .to_string_lossy()
        .to_string();
    let range = if let Some(sizes) = &args.cache_sizes {
        sizes.clone()
    } else if args.batched {
        if let Some(associativity) = args.d1_associativity {
            let factor = args.d1_block_size * associativity;
            let mut cache_sizes = vec![];
            let mut exp = 1;
            while factor * exp <= args.d1_cache_size {
                cache_sizes.push(factor * exp);
                exp *= 2;
            }
            cache_sizes
        } else {
            let block_size = args.d1_block_size;
            let cache_size = args.d1_cache_size;
            (block_size..=cache_size)
                .step_by(block_size)
                .collect::<Vec<_>>()
        }
    } else {
        vec![args.d1_cache_size]
    };
    let cool_down = CoolDown {
        flag: AtomicBool::new(args.no_cooldown),
        finished: AtomicBool::new(false),
        components: Mutex::new(Components::new_with_refreshed_list()),
    };
    std::thread::scope(|s| {
        if !args.no_cooldown {
            s.spawn(|| cool_down.monitor_loop());
        }
        let sweep = range.into_par_iter().progress().try_for_each(|cache_size| {
            cool_down.wait();
            let associativity = args
                .d1_associativity
                .unwrap_or_else(|| cache_size / args.d1_block_size);
            // cachegrind requires each cache's set count — size/(assoc*block) —
            // to be a power of two, and refuses to run otherwise. Catch that
            // here with a message naming the parameter, rather than letting
            // valgrind fail and recording a row of zeros that reads as a real
            // (all-hit) measurement downstream.
            check_cache_geometry("D1", cache_size, associativity, args.d1_block_size)?;
            check_cache_geometry(
                "LL",
                args.ll_cache_size,
                args.ll_associativity,
                args.ll_block_size,
            )?;
            let d1_string = format!(
                "--D1={},{},{}",
                cache_size, associativity, args.d1_block_size,
            );
            let ll_string = format!(
                "--LL={},{},{}",
                args.ll_cache_size, args.ll_associativity, args.ll_block_size,
            );
            let start = std::time::Instant::now();
            let raw = std::process::Command::new(&args.valgrind_path)
                // Without the options in ~/.valgrindrc and VALGRIND_OPTS.
                .arg("--command-line-only=yes")
                .arg("--tool=cachegrind")
                .arg("--cache-sim=yes")
                .arg("-v")
                .arg(d1_string)
                .arg(ll_string)
                .arg(&output_path)
                .current_dir(workdir.path())
                .output()
                .with_context(|| format!("cannot start {}", args.valgrind_path))?;
            let process_time = start.elapsed().as_nanos() as usize;
            let output = String::from_utf8_lossy(&raw.stderr);
            info!("Valgrind output:\n{output}");
            // Fail closed: a non-zero valgrind exit, or output that never
            // yields the summary lines, must abort — never persist a
            // zero-filled row that is indistinguishable from a real all-hit
            // result. "did not measure" and "measured zero" are different facts.
            if !raw.status.success() {
                bail!(
                    "valgrind failed for {program} (exit {:?}); not recording. \
                     stderr:\n{output}",
                    raw.status.code()
                );
            }
            let mut total_access = None;
            let mut d1_miss_count = None;
            let mut ll_miss_count = None;
            for line in output.lines() {
                if line.contains("D refs:") {
                    if let Some(value) = line.split(':').nth(1).and_then(|s| s.split('(').next()) {
                        total_access = value.trim().replace(",", "").parse().ok();
                    }
                } else if line.contains("D1  misses:") {
                    if let Some(value) = line.split(':').nth(1).and_then(|s| s.split('(').next()) {
                        d1_miss_count = value.trim().replace(",", "").parse().ok();
                    }
                } else if line.contains("LLd misses:")
                    && let Some(value) = line.split(':').nth(1).and_then(|s| s.split('(').next())
                {
                    ll_miss_count = value.trim().replace(",", "").parse().ok();
                }
            }
            let (total_access, d1_miss_count, ll_miss_count) =
                match (total_access, d1_miss_count, ll_miss_count) {
                    (Some(t), Some(d), Some(l)) => (t, d, l),
                    _ => bail!(
                        "valgrind produced no parseable cache summary for {program}; \
                         not recording. stderr:\n{output}"
                    ),
                };

            let record = Record {
                program: program.clone(),
                d1_cache_size: cache_size,
                d1_associativity: associativity,
                d1_block_size: args.d1_block_size,
                ll_associativity: args.ll_associativity,
                ll_cache_size: args.ll_cache_size,
                ll_block_size: args.ll_block_size,
                d1_miss_count,
                ll_miss_count,
                total_access,
                process_time,
                hashed: args.hash,
            };
            record.insert(&pool)
        });
        cool_down.finish();
        sweep
    })
}
