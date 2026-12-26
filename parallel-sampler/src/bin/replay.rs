//! `psample-replay` — the same reuse statistics as `psample`, measured from
//! a trace recorded by real threads instead of a simulated interleaving.
//!
//! The trace comes from `cachegrind-runner --emit-parallel-trace-program`:
//! every thread appends `(cycle counter, reference, block)` records to a
//! preallocated buffer while running its share of the parallel loop; the
//! program writes one file per thread, an optional sequential trace of the
//! whole nest, and a `.meta` file describing the layout. This tool merges
//! the per-thread files by cycle counter (the global order the hardware
//! actually executed, up to counter resolution) and feeds that order to the
//! sampler, so the report has the same shape as `psample`'s.

use std::collections::BinaryHeap;
use std::cmp::Reverse;
use std::fs::File;
use std::io::{BufReader, Read};
use std::num::NonZero;
use std::path::{Path, PathBuf};

use anyhow::{Context as _, Result, bail};
use melior::ir::Module;
use palc::Parser;
use parallel_sampler::address::{DataId, MAX_ARRAY_DIMS, MemrefKey};
use parallel_sampler::frontend::{self, parse_symbol_binding};
use parallel_sampler::interleave::Scheduler;
use parallel_sampler::interp::{ChunkSize, Emitted, ReferenceTable};
use parallel_sampler::measure::{Binner, Sampler};
use parallel_sampler::report::{Manifest, Report, digest_bytes};
use parallel_sampler::RunConfig;
use raffine::{Context, DominanceInfo};
use rustc_hash::{FxHashMap, FxHashSet};

#[derive(Debug, Parser)]
struct Options {
    /// The affine MLIR the trace program was emitted from. Only its
    /// reference/memref structure is used, to attribute records.
    #[arg(short, long)]
    input: PathBuf,

    /// Trace prefix: `<prefix>.meta`, `<prefix>.<tid>`, `<prefix>.seq`.
    #[arg(long)]
    trace: PathBuf,

    /// Write the JSON report here instead of stdout.
    #[arg(short, long)]
    output: Option<PathBuf>,

    /// Function the trace program was emitted from.
    #[arg(short = 'f', long)]
    target_function: Option<String>,

    /// Symbol bindings, recorded in the manifest only.
    #[arg(long = "symbol")]
    symbols: Vec<String>,

    /// Number of cache sets, recorded in the manifest only.
    #[arg(short = 's', long, default_value = "1")]
    num_sets: NonZero<usize>,

    /// Reuse intervals below this are binned exactly.
    #[arg(long, default_value = "256")]
    exact_below: u64,

    /// Logarithmic bins per octave above `--exact-below`.
    #[arg(long, default_value = "32")]
    bins_per_octave: NonZero<u32>,

    /// Skip the reuse-distance stack (saves memory on large traces).
    #[arg(long)]
    no_reuse_distance: bool,

    /// Skip the sequential-shared and private-replay passes.
    #[arg(long)]
    no_shared_sequential_ri: bool,

    /// Sequential trace to use instead of `<prefix>.seq`. The sequential
    /// order does not depend on the thread count, so one file serves every T.
    #[arg(long)]
    sequential_trace: Option<PathBuf>,
}

#[derive(Debug, Default)]
struct Meta {
    threads: u32,
    chunk: i64,
    block_bytes: u64,
    ticks: u64,
    /// `(name, byte offset, byte size)` in layout order.
    arrays: Vec<(String, u64, u64)>,
    /// Array name of each reference, in emission order.
    refs: Vec<String>,
    records: Vec<u64>,
    sequential: bool,
}

fn read_meta(path: &Path) -> Result<Meta> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut meta = Meta::default();
    for line in text.lines() {
        let fields: Vec<&str> = line.split_whitespace().collect();
        match fields.as_slice() {
            ["threads", t] => meta.threads = t.parse()?,
            ["chunk", c] => meta.chunk = c.parse()?,
            ["block", b] => meta.block_bytes = b.parse()?,
            ["ticks", t] => meta.ticks = t.parse()?,
            // For the program that started the capture.
            ["waited", _] => {}
            ["array", name, off, bytes] => {
                meta.arrays.push((name.to_string(), off.parse()?, bytes.parse()?))
            }
            ["ref", r, name] => {
                let r: usize = r.parse()?;
                if r != meta.refs.len() {
                    bail!("{}: reference lines out of order at ref {r}", path.display());
                }
                meta.refs.push(name.to_string());
            }
            ["thread", t, "records", n] => {
                let t: usize = t.parse()?;
                if t != meta.records.len() {
                    bail!("{}: thread lines out of order at thread {t}", path.display());
                }
                meta.records.push(n.parse()?);
            }
            ["sequential", "1"] => meta.sequential = true,
            [] => {}
            other => bail!("{}: unrecognised line {other:?}", path.display()),
        }
    }
    if meta.threads == 0 || meta.records.len() != meta.threads as usize {
        bail!("{}: thread count and record lines disagree", path.display());
    }
    Ok(meta)
}

/// One record as written by the trace program (little-endian, 16 bytes).
#[derive(Clone, Copy, Debug)]
struct Rec {
    tsc: u64,
    reference: u32,
    block: u32,
}

const REC_BYTES: usize = 16;

struct RecordFile {
    reader: BufReader<File>,
    remaining: u64,
    buf: [u8; REC_BYTES],
}

impl RecordFile {
    fn open(path: &Path, expected: Option<u64>) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let len = file.metadata()?.len();
        if len % REC_BYTES as u64 != 0 {
            bail!("{}: size {len} is not a multiple of {REC_BYTES}", path.display());
        }
        let count = len / REC_BYTES as u64;
        if let Some(expected) = expected
            && expected != count
        {
            bail!("{}: holds {count} records, meta says {expected}", path.display());
        }
        Ok(Self {
            reader: BufReader::with_capacity(1 << 20, file),
            remaining: count,
            buf: [0; REC_BYTES],
        })
    }

    fn next(&mut self) -> Result<Option<Rec>> {
        if self.remaining == 0 {
            return Ok(None);
        }
        self.reader.read_exact(&mut self.buf)?;
        self.remaining -= 1;
        Ok(Some(Rec {
            tsc: u64::from_le_bytes(self.buf[0..8].try_into().unwrap()),
            reference: u32::from_le_bytes(self.buf[8..12].try_into().unwrap()),
            block: u32::from_le_bytes(self.buf[12..16].try_into().unwrap()),
        }))
    }
}

/// Reference number → memref key, validated against the trace program's own
/// reference → array table: both number references in tree order, and the
/// check makes sure the two trees agree (same sites, same array partition).
fn reference_memrefs(table: &ReferenceTable, meta: &Meta) -> Result<Vec<MemrefKey>> {
    if table.reference_count() != meta.refs.len() {
        bail!(
            "the MLIR has {} access sites but the trace program recorded {}",
            table.reference_count(),
            meta.refs.len()
        );
    }
    let mut by_array: FxHashMap<&str, MemrefKey> = FxHashMap::default();
    let mut by_key: FxHashMap<MemrefKey, &str> = FxHashMap::default();
    let mut keys = Vec::with_capacity(meta.refs.len());
    for (reference, array) in meta.refs.iter().enumerate() {
        let key = table
            .reference_memref(reference as u32)
            .with_context(|| format!("reference {reference} has no memref"))?;
        if *by_array.entry(array.as_str()).or_insert(key) != key
            || *by_key.entry(key).or_insert(array.as_str()) != array.as_str()
        {
            bail!(
                "reference {reference}: the trace program touches `{array}` but the sampler's \
                 tree assigns a different memref; the two reference numberings disagree"
            );
        }
        keys.push(key);
    }
    Ok(keys)
}

fn datum(memref: MemrefKey, block: u32) -> DataId {
    let mut coords = [0i64; MAX_ARRAY_DIMS];
    coords[MAX_ARRAY_DIMS - 1] = i64::from(block);
    DataId { memref, coords }
}

/// Feed the per-thread files to `sampler` in cycle-counter order.
fn replay_parallel(
    prefix: &Path,
    meta: &Meta,
    keys: &[MemrefKey],
    sampler: &mut Sampler,
) -> Result<u64> {
    let mut files = Vec::with_capacity(meta.threads as usize);
    for tid in 0..meta.threads {
        let path = prefix.with_extension(format!(
            "{}{}",
            prefix.extension().map(|e| format!("{}.", e.to_string_lossy())).unwrap_or_default(),
            tid
        ));
        files.push(RecordFile::open(&path, Some(meta.records[tid as usize]))?);
    }
    // Min-heap on (tsc, tid): the global order is the counter value, and
    // records that share a value (the counter's resolution is coarser than
    // one access on some CPUs) are ordered by thread id.
    let mut heap: BinaryHeap<Reverse<(u64, u32)>> = BinaryHeap::new();
    let mut heads: Vec<Option<Rec>> = vec![None; meta.threads as usize];
    for (tid, file) in files.iter_mut().enumerate() {
        if let Some(rec) = file.next()? {
            heap.push(Reverse((rec.tsc, tid as u32)));
            heads[tid] = Some(rec);
        }
    }
    let mut ties = 0u64;
    let mut last_tsc = 0u64;
    while let Some(Reverse((tsc, tid))) = heap.pop() {
        let rec = heads[tid as usize].take().expect("head present for heap entry");
        if tsc == last_tsc {
            ties += 1;
        }
        last_tsc = tsc;
        let memref = keys
            .get(rec.reference as usize)
            .copied()
            .with_context(|| format!("thread {tid}: reference {} out of range", rec.reference))?;
        sampler.observe(
            tid,
            Emitted {
                reference: rec.reference,
                data: datum(memref, rec.block),
                is_write: true,
            },
        );
        if let Some(next) = files[tid as usize].next()? {
            heap.push(Reverse((next.tsc, tid)));
            heads[tid as usize] = Some(next);
        }
    }
    Ok(ties)
}

fn replay_sequential(path: &Path, keys: &[MemrefKey], sampler: &mut Sampler) -> Result<()> {
    let mut file = RecordFile::open(path, None)?;
    while let Some(rec) = file.next()? {
        let memref = keys
            .get(rec.reference as usize)
            .copied()
            .with_context(|| format!("sequential trace: reference {} out of range", rec.reference))?;
        sampler.observe(
            0,
            Emitted {
                reference: rec.reference,
                data: datum(memref, rec.block),
                is_write: true,
            },
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .init();
    let options = Options::parse();

    let source = std::fs::read_to_string(&options.input)
        .with_context(|| format!("reading {}", options.input.display()))?;
    let input_digest = digest_bytes(source.as_bytes());
    let context = Context::new();
    let module = Module::parse(context.mlir_context(), &source)
        .ok_or_else(|| anyhow::anyhow!("{} is not valid MLIR", options.input.display()))?;
    let dom = DominanceInfo::new(&module);
    let tree = frontend::extract_target(&module, options.target_function.as_deref(), &context, &dom)?;
    let facts = frontend::facts(tree);
    let mut symbols = vec![0i64; facts.symbols];
    for binding in &options.symbols {
        let (index, value) = parse_symbol_binding(binding)?;
        if index >= facts.symbols {
            bail!("symbol s{index} does not exist; the program reads {} symbol(s)", facts.symbols);
        }
        symbols[index] = value;
    }

    let meta_path = options.trace.with_extension(format!(
        "{}meta",
        options.trace.extension().map(|e| format!("{}.", e.to_string_lossy())).unwrap_or_default()
    ));
    let meta = read_meta(&meta_path)?;
    let table = ReferenceTable::build(tree)?;
    let keys = reference_memrefs(&table, &meta)?;
    let block_elems = NonZero::new((meta.block_bytes / 8).max(1) as usize).unwrap();
    let binner = Binner::new(options.exact_below, options.bins_per_octave);
    let threads = NonZero::new(meta.threads).unwrap();

    let config = RunConfig {
        symbols,
        block_size: block_elems,
        threads,
        parallel_depth: Some(0),
        chunk: match NonZero::new(meta.chunk) {
            Some(chunk) => ChunkSize::Fixed(chunk),
            None => ChunkSize::Auto,
        },
        scheduler: Scheduler::Hardware,
        seed: 0,
        binner,
        track_distance: !options.no_reuse_distance,
        data_filter: None,
    };

    let mut sampler = Sampler::new(
        meta.threads as usize,
        table.reference_count(),
        binner,
        config.track_distance,
    );
    let ties = replay_parallel(&options.trace, &meta, &keys, &mut sampler)?;
    let total: u64 = meta.records.iter().sum();
    if total == 0 {
        bail!("{} contains no accesses", options.trace.display());
    }
    tracing::info!(
        "merged {total} records from {} threads ({ties} equal-counter ties, {} ticks)",
        meta.threads,
        meta.ticks
    );
    if sampler.overflowed() {
        tracing::warn!("the reuse-distance index overflowed; the distance histogram is incomplete");
    }

    let (sequential_shared, private_replay) = if options.no_shared_sequential_ri {
        (None, None)
    } else {
        let seq_path = options.sequential_trace.clone().or_else(|| {
            meta.sequential.then(|| {
                options.trace.with_extension(format!(
                    "{}seq",
                    options.trace.extension().map(|e| format!("{}.", e.to_string_lossy())).unwrap_or_default()
                ))
            })
        });
        let sequential = if let Some(path) = seq_path {
            let shared: FxHashSet<DataId> = sampler.shared_data();
            let mut s = Sampler::new(1, table.reference_count(), binner, false).with_data_filter(shared);
            replay_sequential(&path, &keys, &mut s)?;
            Some(s)
        } else {
            tracing::warn!("no sequential trace; the shared sequential reuse interval is not measured");
            None
        };
        let private: FxHashSet<DataId> = sampler.private_data();
        let mut p = Sampler::new(meta.threads as usize, table.reference_count(), binner, false)
            .with_data_filter(private);
        replay_parallel(&options.trace, &meta, &keys, &mut p)?;
        (sequential, Some(p))
    };

    let manifest = Manifest::new(
        options.input.display().to_string(),
        input_digest,
        options.target_function.clone(),
        options.num_sets,
        &config,
    );
    let report = Report::build(
        manifest,
        &sampler,
        table.memref_names().to_vec(),
        sequential_shared.as_ref(),
        private_replay.as_ref(),
    );
    let json = serde_json::to_string_pretty(&report)?;
    match &options.output {
        Some(path) => std::fs::write(path, json).with_context(|| format!("writing {}", path.display()))?,
        None => println!("{json}"),
    }
    Ok(())
}
