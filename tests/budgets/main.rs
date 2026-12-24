//! The instruction budgets of `docs/design.md`'s Budgets: each row's
//! operation on real fonts from `target/data/`, counted in retired
//! user-space instructions of this thread ([`counter`]), its samples'
//! nearest-rank P99 checked against the design's ceiling for the CPU level
//! the build targets ([`level`]) and against the measured value in
//! `tests/data/budgets.txt`. A build measures its own CPU level, its
//! resolve kernel chosen before any row, and prints the other CPU level of
//! its architecture as not run.
//!
//! A row fails when its P99 passes its budget-file value by more than
//! [`TOLERANCE`] or [`FLOOR`] instructions of its unit, whichever is more,
//! or passes its ceiling, unless the budget file marks it
//! `over` at the CPU level, or at another where that one has no row: a known
//! excess awaiting work, which is reported on every run. A P99 more than
//! [`IMPROVEMENT`] below its budget-file value is reported, for the file to
//! be lowered. Budget-file values bind only the CPU level and the features
//! they were measured with.
//!
//! Each sample runs after runs of the same input that warm what the
//! operation keeps between calls (what shaping learns of a face, fitting
//! metrics), unless the operation is cold by definition (a face's first two
//! runs, the cold scan). Debug builds, builds for a CPU level the Budgets
//! table does not bind, a counter the kernel refuses or multiplexes, and
//! absent data print "not run" and pass. The counts hold only for the
//! release profile's single codegen unit (`Cargo.toml`) and for the Rust
//! toolchain and C library that measured them.

#[path = "../common/mod.rs"]
mod common;
#[path = "../common/counter.rs"]
mod counter;
#[cfg(target_os = "linux")]
mod discovery;
mod outlines;
mod raster;
mod samples;
#[cfg(target_os = "linux")]
mod shared;
mod text;

use std::borrow::Cow;
use std::fs;
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;

use faetype::face::Face;
use faetype::simd::Kernel;

use common::number;
use counter::Counter;
use samples::Measured;

/// How far a P99 may pass its budget-file value, the highest of several
/// runs, or [`FLOOR`] where that is more. Of the rows of a thousand
/// instructions or more, in 14 runs of one build at `x86-64-v2` and 15 at
/// `x86-64-v3`, the label in a generic family varied by 2,2 %; shaping by
/// 1,6 %, all of it from the random seeds of the tables a face learns in; and
/// every other row by 0,8 % at most. Across builds of master from e066213 to
/// fbdd9b3 where its commits changed little or none of the measured code, a row
/// varied by at most 0,44 %, with the allocator's state, which earlier work in
/// the process sets.
const TOLERANCE: f64 = 0.02;

/// The least a P99 may pass its budget-file value by, in instructions of
/// its row's unit, which binds the rows under 250 instructions, whose 2 %
/// is less: over the most a row under a thousand instructions moved
/// between runs and across builds that left its code alone. In 18 to 20
/// runs at each CPU level of each of fourteen distinct builds, of the commits
/// from 8c96822 on that change the compiled code, all with 8.192 atlas
/// caches, and of five edits elsewhere (a longer message in this suite,
/// comment lines in `src/layout/`, a function nothing calls, and
/// `raster::Path` hashing lazily, inline or out of line), each row gave
/// one value per build. Across them, rebreak moved from 143 to 144 at
/// `x86-64-v2` and from 142 to 144 at `x86-64-v3`, by up to 2 with the
/// checkout's path alone; math-lookup from 194 to 196 and from 185 to
/// 186; and atlas-hit from 101 to 103 with the lazy hash. In builds of
/// master from d831a34 to a43d75b, rebreak moved from 141 to 144.
const FLOOR: f64 = 5.0;

/// How far below its budget-file value a P99 is reported.
const IMPROVEMENT: f64 = 0.05;

const BUDGET_FILE: &str = "tests/data/budgets.txt";

type Measure = fn(&Path, &Counter) -> Result<Measured, String>;

/// A row of the design's Budgets table, or one script of it.
struct Row {
    /// The row's name in the budget file.
    key: &'static str,
    operation: &'static str,
    unit: &'static str,
    /// The ceiling of `x86-64-v3` and `armv8.2-a`; `None` for a row bound
    /// by its budget file only.
    ceiling: Option<f64>,
    /// The ceiling of `x86-64-v2` and `armv8-a`, where it differs.
    fallback: Option<f64>,
    measure: Result<Measure, &'static str>,
}

#[cfg(target_os = "linux")]
const COLD_SCAN: Result<Measure, &str> = Ok(discovery::cold_scan);
#[cfg(target_os = "linux")]
const START: Result<Measure, &str> = Ok(discovery::start);
#[cfg(target_os = "linux")]
const START_ANEW: Result<Measure, &str> = Ok(discovery::start_anew);
#[cfg(target_os = "linux")]
const FULL_LOOK: Result<Measure, &str> = Ok(discovery::full_look);
#[cfg(target_os = "linux")]
const LABEL: Result<Measure, &str> = Ok(discovery::label);
#[cfg(target_os = "linux")]
const SHARED_CACHE_HIT: Result<Measure, &str> = Ok(shared::shared_cache_hit);
#[cfg(not(target_os = "linux"))]
const SHARED_CACHE_HIT: Result<Measure, &str> = Err("the shared cache is built for Linux only");
#[cfg(not(target_os = "linux"))]
const COLD_SCAN: Result<Measure, &str> = Err("discovery is built for Linux only");
#[cfg(not(target_os = "linux"))]
const START: Result<Measure, &str> = Err("discovery is built for Linux only");
#[cfg(not(target_os = "linux"))]
const START_ANEW: Result<Measure, &str> = Err("discovery is built for Linux only");
#[cfg(not(target_os = "linux"))]
const FULL_LOOK: Result<Measure, &str> = Err("discovery is built for Linux only");
#[cfg(not(target_os = "linux"))]
const LABEL: Result<Measure, &str> = Err("discovery is built for Linux only");

const ROWS: [Row; 30] = [
    Row {
        key: "shape-latin",
        operation: "Shape, Latin with kerning and ligatures",
        unit: "per glyph",
        ceiling: Some(1_500.0),
        fallback: None,
        measure: Ok(text::shape_latin),
    },
    Row {
        key: "shape-devanagari",
        operation: "Shape, Devanagari or Arabic: Devanagari",
        unit: "per glyph",
        ceiling: Some(6_000.0),
        fallback: None,
        measure: Ok(text::shape_devanagari),
    },
    Row {
        key: "shape-arabic",
        operation: "Shape, Devanagari or Arabic: Arabic",
        unit: "per glyph",
        ceiling: Some(6_000.0),
        fallback: None,
        measure: Ok(text::shape_arabic),
    },
    Row {
        key: "first-runs-latin",
        operation: "Shape, a face's first two runs: Latin",
        unit: "per sentence",
        ceiling: Some(680_000.0),
        fallback: None,
        measure: Ok(text::first_runs_latin),
    },
    Row {
        key: "first-runs-devanagari",
        operation: "Shape, a face's first two runs: Devanagari",
        unit: "per sentence",
        ceiling: Some(1_330_000.0),
        fallback: None,
        measure: Ok(text::first_runs_devanagari),
    },
    Row {
        key: "first-runs-arabic",
        operation: "Shape, a face's first two runs: Arabic",
        unit: "per sentence",
        ceiling: Some(370_000.0),
        fallback: None,
        measure: Ok(text::first_runs_arabic),
    },
    Row {
        key: "shape-cache-hit",
        operation: "Shaping cache hit",
        unit: "per run beyond 1 per 8 bytes of text compared",
        ceiling: Some(300.0),
        fallback: None,
        measure: Ok(text::shape_cache_hit),
    },
    Row {
        key: "outline-glyf",
        operation: "Outline load, glyf, 40 points",
        unit: "",
        ceiling: Some(3_000.0),
        fallback: None,
        measure: Ok(outlines::outline_glyf),
    },
    Row {
        key: "outline-cff2",
        operation: "Outline load, CFF2 with variations",
        unit: "",
        ceiling: Some(47_000.0),
        fallback: None,
        measure: Ok(outlines::outline_cff2),
    },
    Row {
        key: "fit-light",
        operation: "Light grid fitting, 16 ppem",
        unit: "per glyph",
        ceiling: Some(20_000.0),
        fallback: None,
        measure: Ok(outlines::fit_light),
    },
    Row {
        key: "rebreak",
        operation: "Paragraph re-break, cached runs",
        unit: "per cluster",
        ceiling: Some(200.0),
        fallback: None,
        measure: Ok(text::rebreak),
    },
    Row {
        key: "keystroke",
        operation: "Typing a letter into a long Latin text",
        unit: "per cluster of its paragraph",
        ceiling: Some(2_500.0),
        fallback: None,
        measure: Ok(text::keystroke),
    },
    Row {
        key: "atlas-hit",
        operation: "Atlas hit (GlyphCache::find)",
        unit: "per glyph",
        ceiling: Some(120.0),
        fallback: None,
        measure: Ok(outlines::atlas_hit),
    },
    Row {
        key: "atlas-kept",
        operation: "Line drawn again under its lease (GlyphCache::renew)",
        unit: "per line",
        ceiling: Some(60.0),
        fallback: None,
        measure: Ok(outlines::atlas_kept),
    },
    Row {
        key: "shared-cache-hit",
        operation: "Shared-cache hit, lookup and copy out of the mapping, 16 px glyph",
        unit: "",
        ceiling: Some(900.0),
        fallback: None,
        measure: SHARED_CACHE_HIT,
    },
    Row {
        key: "raster-latin",
        operation: "CPU rasterisation, 16 px Latin glyph, greyscale",
        unit: "",
        ceiling: Some(48_000.0),
        fallback: Some(55_000.0),
        measure: Ok(raster::raster_latin),
    },
    Row {
        key: "raster-flagged",
        operation: "CPU rasterisation, 16 px glyph of contours that may overlap, greyscale",
        unit: "",
        ceiling: Some(110_000.0),
        fallback: Some(140_000.0),
        measure: Ok(raster::raster_flagged),
    },
    Row {
        key: "raster-cjk",
        operation: "CPU rasterisation, 16 px glyph of a variable CJK font, greyscale",
        unit: "",
        ceiling: None,
        fallback: None,
        measure: Ok(raster::raster_cjk),
    },
    Row {
        key: "union",
        operation: "Union of contours, 16 px glyph, 120 segments, 3 contours",
        unit: "",
        ceiling: Some(84_000.0),
        fallback: None,
        measure: Ok(raster::union),
    },
    Row {
        key: "stroke-icon",
        operation: "Stroke and rasterise a 24 px centre-line icon",
        unit: "",
        ceiling: Some(190_000.0),
        fallback: Some(200_000.0),
        measure: Ok(raster::stroke_icon),
    },
    Row {
        key: "strips",
        operation: "Sparse strips of a 512 px glyph: tiling and batching",
        unit: "",
        ceiling: Some(200_000.0),
        fallback: None,
        measure: Ok(raster::strips),
    },
    Row {
        key: "gpu-cpu-side",
        operation: "GPU rasterisation, CPU-side work: flattening and batching",
        unit: "per glyph",
        ceiling: Some(4_000.0),
        fallback: None,
        measure: Ok(raster::gpu_cpu_side),
    },
    Row {
        key: "paint-emoji",
        operation: "Paint pipeline picture, 20 px COLRv1 emoji",
        unit: "",
        ceiling: None,
        fallback: None,
        measure: Ok(raster::paint_emoji),
    },
    Row {
        key: "math-lookup",
        operation: "MATH constant or kern lookup",
        unit: "",
        ceiling: Some(200.0),
        fallback: None,
        measure: Ok(text::math_lookup),
    },
    Row {
        key: "math-stretch",
        operation: "stretch to a 10-repetition assembly",
        unit: "",
        ceiling: Some(3_000.0),
        fallback: None,
        measure: Ok(text::math_stretch),
    },
    Row {
        key: "discovery-cold",
        operation: "Cold discovery scan",
        unit: "per face",
        ceiling: Some(120_000.0),
        fallback: None,
        measure: COLD_SCAN,
    },
    Row {
        key: "discovery-warm",
        operation: "Start that asks what an earlier one asked",
        unit: "",
        ceiling: Some(750_000.0),
        fallback: None,
        measure: START,
    },
    Row {
        key: "discovery-new",
        operation: "Start that asks something new",
        unit: "",
        ceiling: Some(3e6),
        fallback: None,
        measure: START_ANEW,
    },
    Row {
        key: "discovery-full",
        operation: "Start that looks at everything (index valid)",
        unit: "",
        ceiling: Some(3e6),
        fallback: None,
        measure: FULL_LOOK,
    },
    Row {
        key: "label-generic",
        operation: "Label in a generic family, 9 characters, laid out again",
        unit: "",
        ceiling: None,
        fallback: None,
        measure: LABEL,
    },
];

/// The face at `path` under `target/data/`, an error when it is absent or
/// does not open. O(file bytes + as for `Face::parse`).
pub fn face(data: &Path, path: &str) -> Result<Arc<Face>, String> {
    let bytes = fs::read(data.join(path)).map_err(|_| format!("target/data/{path} is absent"))?;
    Face::parse(Cow::Owned(bytes), 0)
        .map(Arc::new)
        .map_err(|error| format!("target/data/{path}: {error}"))
}

/// A new directory in `/tmp`, whatever `$TMPDIR` names, readable by this
/// user alone and removed with what it holds when dropped: named `prefix`
/// and 16 hexadecimal digits of a hash of the process, the time, and a
/// count, so its path has the same length in every run on every system,
/// as discovery spends instructions per byte of its paths, and created
/// new, never an entry another process placed first.
#[cfg(target_os = "linux")]
pub struct TempDir(pub std::path::PathBuf);

#[cfg(target_os = "linux")]
impl TempDir {
    pub fn new(prefix: &str) -> Result<TempDir, String> {
        use std::os::unix::fs::DirBuilderExt;
        use std::sync::atomic::{AtomicU64, Ordering};
        use std::time::{SystemTime, UNIX_EPOCH};
        static MADE: AtomicU64 = AtomicU64::new(0);
        let since = SystemTime::now().duration_since(UNIX_EPOCH);
        let nanos = since.map_or(0, |since| since.as_nanos() as u64);
        let made = MADE.fetch_add(1, Ordering::Relaxed);
        // FNV-1a of the process, the time, and the count.
        let unique = [u64::from(std::process::id()), nanos, made]
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| {
                (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
            });
        let path = Path::new("/tmp").join(format!("{prefix}{unique:016x}"));
        fs::DirBuilder::new()
            .mode(0o700)
            .create(&path)
            .map_err(|error| format!("making {}: {error}", path.display()))?;
        Ok(TempDir(path))
    }
}

#[cfg(target_os = "linux")]
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// The CPU level of `docs/design.md`'s Budgets this build targets, from the
/// target features it was compiled with: `x86-64-v2` as
/// `.cargo/config.toml` sets it, or `x86-64-v3` under [`V3_COMMAND`]'s
/// flags. With it, the SIMD kernels a CPU of that level runs, which the
/// suite chooses before any row, and the features outside that level that
/// this CPU has by which glibc picks its string and memory code
/// (`sysdeps/x86_64/multiarch/ifunc-*.h`, `sysdeps/aarch64/multiarch/`),
/// which changes the instructions every row retires. O(1).
#[cfg(target_arch = "x86_64")]
fn level() -> (&'static str, &'static str, Vec<&'static str>) {
    use std::arch::is_x86_feature_detected as has;
    let v2 = cfg!(all(
        target_feature = "sse3",
        target_feature = "ssse3",
        target_feature = "sse4.1",
        target_feature = "sse4.2",
        target_feature = "popcnt",
        target_feature = "cmpxchg16b"
    ));
    let v3 = v2
        && cfg!(all(
            target_feature = "avx",
            target_feature = "avx2",
            target_feature = "bmi1",
            target_feature = "bmi2",
            target_feature = "f16c",
            target_feature = "fma",
            target_feature = "lzcnt",
            target_feature = "movbe"
        ));
    let groups = [
        ("avx512bw", has!("avx512bw")),
        ("avx512f", has!("avx512f")),
        ("avx512vl", has!("avx512vl")),
        ("ermsb", has!("ermsb")),
    ];
    // A build with AVX-512, as `-C target-cpu=native` makes on such a CPU,
    // passes every check of x86-64-v3 but runs x86-64-v4 code.
    let v4 = cfg!(target_feature = "avx512f");
    let (level, kernel) = match (v4, v3, v2) {
        (true, _, _) => ("x86-64-v4", "avx2"),
        (false, true, _) => ("x86-64-v3", "avx2"),
        (false, false, true) => ("x86-64-v2", "sse4.2"),
        (false, false, false) => ("x86-64", "scalar"),
    };
    (level, kernel, present(&groups))
}

#[cfg(target_arch = "aarch64")]
fn level() -> (&'static str, &'static str, Vec<&'static str>) {
    use std::arch::is_aarch64_feature_detected as has;
    let level = if cfg!(all(target_feature = "dotprod", target_feature = "fp16")) {
        "armv8.2-a"
    } else {
        "armv8-a"
    };
    let groups = [("sve", has!("sve"))];
    (level, "neon", present(&groups))
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
fn level() -> (&'static str, &'static str, Vec<&'static str>) {
    (std::env::consts::ARCH, "scalar", Vec::new())
}

/// The command that measures the `x86-64-v3` rows, in a target directory
/// of its own so that it leaves the `x86-64-v2` build alone.
const V3_COMMAND: &str = "RUSTFLAGS=\"-C target-cpu=x86-64-v3\" cargo test --release --test \
                          budgets --target-dir target/x86-64-v3";

/// The command that measures the `armv8.2-a` rows: a build with the two
/// features that set them apart from `armv8-a`, in a target directory of
/// its own.
const ARMV8_2_COMMAND: &str = "RUSTFLAGS=\"-C target-feature=+dotprod,+fp16\" cargo test --release \
                               --test budgets --target-dir target/armv8.2-a";

/// The other CPU level of this build's architecture, which a build for it
/// measures, and how; `None` where there is none. O(1).
fn other_level(level: &str) -> Option<(&'static str, &'static str)> {
    match level {
        "x86-64-v2" => Some(("x86-64-v3", V3_COMMAND)),
        "x86-64-v3" => Some(("x86-64-v2", "cargo test --release --test budgets")),
        "armv8-a" => Some(("armv8.2-a", ARMV8_2_COMMAND)),
        "armv8.2-a" => Some(("armv8-a", "cargo test --release --test budgets")),
        _ => None,
    }
}

/// The names of `groups` that are present. O(g) for g groups.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn present(groups: &[(&'static str, bool)]) -> Vec<&'static str> {
    groups
        .iter()
        .filter(|(_, has)| *has)
        .map(|(name, _)| *name)
        .collect()
}

/// The ceiling of `row` on the CPU level `level`: its own on the budget
/// baselines, its fallback, else its own, on the fallback levels, and none
/// on others.
fn ceiling(row: &Row, level: &str) -> Option<f64> {
    match level {
        "x86-64-v3" | "armv8.2-a" => row.ceiling,
        "x86-64-v2" | "armv8-a" => row.fallback.or(row.ceiling),
        _ => None,
    }
}

/// The budget file: each CPU level's optional groups, and each row's P99 at
/// a CPU level with whether it is marked over its ceiling.
#[derive(Default)]
struct Budgets {
    groups: Vec<(String, Vec<String>)>,
    rows: Vec<(String, String, f64, bool)>,
}

/// Reads the budget file's lines: `#` comments, `groups <level>
/// <group>…`, and `<row> <level> <p99> [over]` for a row of [`ROWS`] at a
/// CPU level the Budgets table binds, once per row and level. O(b × r) for b
/// bytes and r rows.
fn budgets(text: &str) -> Result<Budgets, String> {
    let mut out = Budgets::default();
    for (number, line) in text.lines().enumerate() {
        let words: Vec<&str> = line.split_whitespace().collect();
        let bad = || format!("{BUDGET_FILE}:{}: malformed: {line}", number + 1);
        match words.as_slice() {
            [] => {}
            [first, ..] if first.starts_with('#') => {}
            ["groups", level, groups @ ..] => out.groups.push((
                level.to_string(),
                groups.iter().map(|group| group.to_string()).collect(),
            )),
            [key, level, p99, rest @ ..] => {
                if !ROWS.iter().any(|row| row.key == *key) {
                    return Err(format!("{}, a row that is not measured", bad()));
                }
                if other_level(level).is_none() {
                    return Err(format!(
                        "{}, a level the Budgets table does not bind",
                        bad()
                    ));
                }
                if out.rows.iter().any(|(k, l, _, _)| k == key && l == level) {
                    return Err(format!("{}, the row's second line for its level", bad()));
                }
                let over = match rest {
                    [] => false,
                    ["over"] => true,
                    _ => return Err(bad()),
                };
                let p99 = p99.parse().map_err(|_| bad())?;
                out.rows
                    .push((key.to_string(), level.to_string(), p99, over));
            }
            _ => return Err(bad()),
        }
    }
    Ok(out)
}

/// What is wrong with a row's `p99` on the CPU level `level`, and what is
/// worth noting: against its `ceiling`, unless the budget file marks the
/// row over at some level, `marked`, and against its budget-file value at
/// this level, `budget`, with whether that row is marked, when
/// `comparable`, measured with this run's features. O(1).
fn judge(
    p99: f64,
    ceiling: Option<f64>,
    marked: bool,
    budget: Option<(f64, bool)>,
    comparable: bool,
    level: &str,
) -> (Vec<String>, Vec<String>) {
    let (mut problems, mut notes) = (Vec::new(), Vec::new());
    match ceiling {
        Some(ceiling) if p99 > ceiling && !marked => {
            problems.push(format!("passes its ceiling of {}", number(ceiling)));
        }
        Some(ceiling) if p99 > ceiling => notes.push(format!(
            "over its ceiling of {}, marked in {BUDGET_FILE}",
            number(ceiling)
        )),
        Some(_) if budget.is_some_and(|(_, over)| over) => notes.push(format!(
            "within its ceiling, so {BUDGET_FILE} should not mark it over"
        )),
        _ => {}
    }
    match budget {
        Some((value, _)) if p99 > value + (value * TOLERANCE).max(FLOOR) => problems.push(format!(
            "passes its budget of {} by {} %",
            number(value),
            number(format_args!("{:.1}", (p99 / value - 1.0) * 100.0))
        )),
        Some((value, _)) if p99 < value * (1.0 - IMPROVEMENT) => notes.push(format!(
            "{} % below its budget of {}, which should be lowered",
            number(format_args!("{:.1}", (1.0 - p99 / value) * 100.0)),
            number(value)
        )),
        Some(_) => {}
        None if comparable => notes.push(format!("no {level} value in {BUDGET_FILE}")),
        None => {}
    }
    (problems, notes)
}

/// Checks [`judge`] at the edges of a budget-file value's tolerance: 2 %
/// of a row of 10⁶ instructions, and [`FLOOR`] of one of 100. O(1).
fn check_tolerance() -> Result<(), String> {
    let cases = [
        (105.0, 100.0, true),
        (106.0, 100.0, false),
        (1_019_999.0, 1e6, true),
        (1_020_001.0, 1e6, false),
    ];
    for (p99, value, passes) in cases {
        let (problems, _) = judge(p99, None, false, Some((value, false)), true, "x86-64-v3");
        if problems.is_empty() != passes {
            return Err(format!(
                "the tolerance takes a P99 of {} against {} wrongly",
                number(p99),
                number(value)
            ));
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    if let Err(error) = check_tolerance() {
        println!("budgets: {error}");
        return ExitCode::FAILURE;
    }
    if cfg!(debug_assertions) {
        println!("budgets: not run: instruction budgets are measured in release builds");
        return ExitCode::SUCCESS;
    }
    let counter = match Counter::open() {
        Ok(counter) => counter,
        Err(error) => {
            println!("budgets: not run: {error}");
            return ExitCode::SUCCESS;
        }
    };
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    // The data's own path, the same through any checkout's link to it, as
    // discovery's walk spends instructions per byte of its paths.
    let data = root.join("target/data");
    let data = fs::canonicalize(&data).unwrap_or(data);
    let file = match fs::read_to_string(root.join(BUDGET_FILE)).map(|text| budgets(&text)) {
        Ok(Ok(file)) => file,
        Ok(Err(error)) => {
            println!("budgets: {error}");
            return ExitCode::FAILURE;
        }
        Err(_) => Budgets::default(),
    };
    let (level, kernel, groups) = level();
    let Some((other, command)) = other_level(level) else {
        println!(
            "budgets: not run: this build targets {level}, which the Budgets table does not \
             bind; .cargo/config.toml builds x86-64-v2"
        );
        return ExitCode::SUCCESS;
    };
    // A CPU of the build's CPU level runs this kernel, whichever wider one
    // this CPU could run.
    match Kernel::supported().into_iter().find(|k| k.name() == kernel) {
        Some(chosen) if chosen.choose() => {}
        Some(_) => {
            println!("budgets: a kernel level was chosen before the suite chose {kernel}");
            return ExitCode::FAILURE;
        }
        None => {
            println!("budgets: not run: this CPU lacks {level}'s {kernel} kernels");
            return ExitCode::SUCCESS;
        }
    }
    let file_groups = file
        .groups
        .iter()
        .find(|(of, _)| of == level)
        .map(|(_, groups)| groups.clone());
    let same_groups = file_groups.as_ref().is_none_or(|file| {
        file.len() == groups.len() && file.iter().zip(&groups).all(|(a, b)| a == b)
    });
    println!(
        "budgets: measuring at {level}, the build's target CPU, with the {kernel} kernels \
         and [{}], P99 of retired user-space instructions",
        groups.join(", ")
    );
    println!("budgets: {other}: not run: measured from a build for it: {command}");
    if !same_groups {
        println!(
            "budgets: {BUDGET_FILE}'s {level} values were measured with [{}], so only ceilings \
             are checked",
            file_groups.unwrap_or_default().join(", ")
        );
    }
    let (mut passed, mut failed, mut not_run, mut known) = (0, 0, 0, 0);
    let mut measured_rows = Vec::new();
    for row in &ROWS {
        let unit = if row.unit.is_empty() {
            String::new()
        } else {
            format!(" {}", row.unit)
        };
        let measure = match row.measure {
            Ok(measure) => measure,
            Err(reason) => {
                println!("budgets: {}: not run: {reason}", row.key);
                not_run += 1;
                continue;
            }
        };
        let measured = match measure(&data, &counter) {
            Ok(measured) => measured,
            Err(reason) => {
                println!("budgets: {}: not run: {reason}", row.key);
                not_run += 1;
                continue;
            }
        };
        if let Err(reason) = counter.trouble() {
            println!("budgets: not run: {reason}");
            return ExitCode::SUCCESS;
        }
        if measured.values.is_empty() {
            println!(
                "budgets: {}: not run: its data holds no input of its kind",
                row.key
            );
            not_run += 1;
            continue;
        }
        let p99 = measured.p99().ceil();
        let ceiling = ceiling(row, level);
        // Marked over at this CPU level, or at another where this one has
        // no row.
        let at_level = file
            .rows
            .iter()
            .find(|(key, of, _, _)| key == row.key && of == level);
        let marked = match at_level {
            Some(&(_, _, _, over)) => over,
            None => file
                .rows
                .iter()
                .any(|(key, _, _, over)| key == row.key && *over),
        };
        let budget = file
            .rows
            .iter()
            .find(|(key, of, _, _)| key == row.key && of == level && same_groups)
            .map(|&(_, _, value, over)| (value, over));
        let (problems, notes) = judge(p99, ceiling, marked, budget, same_groups, level);
        let over = ceiling.is_some_and(|ceiling| p99 > ceiling);
        known += usize::from(over && marked);
        let limits = match ceiling {
            Some(ceiling) => format!("ceiling {}", number(ceiling)),
            None if row.ceiling.is_none() => "budget file only".into(),
            None => format!("no ceiling binds {level}"),
        };
        let verdict = if problems.is_empty() {
            "pass"
        } else {
            "FAILED"
        };
        println!(
            "budgets: {}: {}{unit} ({limits}): {verdict}{}",
            row.key,
            number(p99),
            problems
                .iter()
                .chain(&notes)
                .map(|text| format!("; {text}"))
                .collect::<String>()
        );
        let parts: Vec<String> = measured
            .parts
            .iter()
            .map(|(name, mean)| format!("{name} {}", number(mean.ceil())))
            .collect();
        println!(
            "    {}: {}, {} samples; mean{unit}: {}",
            row.operation,
            measured.what,
            number(measured.values.len()),
            parts.join(", ")
        );
        if problems.is_empty() {
            passed += 1;
        } else {
            failed += 1;
        }
        measured_rows.push(format!(
            "{} {level} {p99}{}",
            row.key,
            if over { " over" } else { "" }
        ));
    }
    println!("budgets: this run's {level} rows for {BUDGET_FILE}:");
    for line in &measured_rows {
        println!("    {line}");
    }
    println!(
        "budgets: {} passed, {} failed, {} not run; {} over their ceilings as \
         {BUDGET_FILE} marks",
        number(passed),
        number(failed),
        number(not_run),
        number(known)
    );
    if failed > 0 {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}
