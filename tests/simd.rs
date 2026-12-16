//! The SIMD kernels against the scalar reference on real rasters, from the
//! data `tools/fetch-data.sh` writes into `target/data/`.
//!
//! Every glyph of every face of the HarfBuzz, KaTeX, color-fonts, and Noto
//! Color Emoji font files and of `tests/fonts/`, at the default location,
//! with its pen a fraction of a pixel off the grid, is flattened and
//! accumulated single-sampled and supersampled: at each of
//! [`ENTRY_SIZES`] px per em as one job of its whole raster, as an atlas
//! entry is filled, and at [`STRIP_SIZE`] as the jobs of its sparse strips,
//! each from its gap's winding. Each job resolves under nonzero and
//! even-odd, an entry's also from winding −1, through every kernel the CPU
//! runs ([`Kernel::supported`]), which must give the reference's coverage
//! byte for byte, into padded rows and into rows without gaps, whose
//! padding and surroundings stay untouched; into rows without gaps, each
//! kernel's clearing resolve, which the CPU executor takes
//! ([`Kernel::resolve_clearing`]), of a copy of the cells must give the
//! same bytes and leave the copy 0.
//! Each kernel's lines of each glyph's flattening, single-sampled and
//! supersampled, within no limit and within the fill's, must be the
//! reference's too ([`Kernel::lines`]).
//! A glyph whose flattening repeats an earlier glyph's of its face, as all
//! but 257 of the 65.535 of `FDArrayTest65535.otf` do, and a job past the
//! path renderer's scratch, which the renderer never makes, are counted and
//! skipped.
//!
//! A suite whose data is absent prints "not run".

mod common;

use std::collections::HashSet;
use std::fs;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use faetype::face::{Face, FaceInstance, Scratch};
use faetype::flatten::Polygons;
use faetype::raster::{self, FillRule, Job, Line, RasterBatch, SCRATCH, UNIT, Walk, accumulate};
use faetype::simd::Kernel;
use faetype::strips::{TILE, Tiling};

use common::number;

/// The sets whose font files the suite reads, within `target/data/`.
const SETS: [&str; 4] = [
    "harfbuzz/test",
    "katex/fonts",
    "color-fonts/fonts",
    "noto-emoji/fonts",
];

/// The sizes, in pixels per em, at which each glyph fills one job.
const ENTRY_SIZES: [f32; 5] = [8.0, 13.0, 32.0, 64.0, 160.0];

/// The size at which each glyph fills its sparse strips.
const STRIP_SIZE: f32 = 600.0;

/// The pen's offset from a whole pixel, right and down.
const PHASE: [f32; 2] = [0.25, 0.5];

#[derive(Default)]
struct Report {
    passed: usize,
    failed: Vec<String>,
    /// Jobs past the scratch.
    skipped: usize,
    /// Glyphs whose flattening repeats an earlier glyph's of their face.
    repeats: usize,
}

/// A job's lines: lines moved by −an origin in raster units, or a strip's
/// walks.
enum Lines<'a> {
    Moved(&'a [Line], [i32; 2]),
    Walks(&'a [Walk]),
}

/// Makes lines, fills jobs, and resolves them through every kernel.
struct Checker {
    kernels: Vec<Kernel>,
    batch: RasterBatch,
    cells: Vec<i32>,
    /// A copy of the cells for a clearing resolve.
    cleared: Vec<i32>,
    expected: Vec<u8>,
    out: Vec<u8>,
    expected_lines: Vec<Line>,
    lines: Vec<Line>,
}

impl Checker {
    /// Every kernel's lines of `polygons` from `origin`, scaled by
    /// `factor`, against the scalar reference's, within no limit and within
    /// the fill's at `size`: the same lines and the same work, or `None`
    /// with the same lines. O(k × (p + n)) for k kernels, p points, and n
    /// lines.
    fn check_lines(
        &mut self,
        polygons: &Polygons,
        (origin, factor, size): ([i32; 2], i32, f32),
        report: &mut Report,
        what: &dyn Fn() -> String,
    ) {
        let (points, ends) = (&polygons.points, &polygons.ends);
        for limit in [u64::MAX, raster::max_work(size)] {
            let Some((reference, kernels)) = self.kernels.split_first() else {
                return;
            };
            self.expected_lines.clear();
            let expected = reference.lines(
                points,
                ends,
                origin,
                factor,
                &mut self.expected_lines,
                limit,
            );
            let differs = kernels.iter().find(|kernel| {
                self.lines.clear();
                let work = kernel.lines(points, ends, origin, factor, &mut self.lines, limit);
                work != expected || self.lines != self.expected_lines
            });
            match differs {
                None => report.passed += 1,
                Some(kernel) => report.failed.push(format!(
                    "{}: the {} kernel's lines differ from the reference's times {factor} within \
                     {}",
                    what(),
                    kernel.name(),
                    number(limit)
                )),
            }
        }
    }

    /// Accumulates the walks of `lines` ([`Lines`]) into the `width` ×
    /// `height` raster of `job`, supersampled when its `supersample`, and
    /// resolves it under both rules from each of `windings` through every
    /// kernel, into padded rows and into rows without gaps, a case each,
    /// the latter by each kernel's clearing resolve too.
    /// O(c + k × w × p) for c cells crossed, k kernels, w windings, and p
    /// raster pixels.
    fn check(
        &mut self,
        lines: Lines,
        (width, height, supersample): (u32, u32, bool),
        windings: &[i32],
        report: &mut Report,
        what: &dyn Fn() -> String,
    ) {
        let factor = if supersample { raster::SUPERSAMPLE } else { 1 };
        let words = u64::from(width * factor) * u64::from(height * factor)
            + u64::from(width.div_ceil(4)) * u64::from(height);
        if words * 4 > SCRATCH {
            report.skipped += 1;
            return;
        }
        self.batch.clear();
        let rule = FillRule::NonZero;
        let index = match lines {
            Lines::Moved(lines, origin) => {
                (self.batch).push(width, height, rule, supersample, 0, lines, origin)
            }
            Lines::Walks(walks) => {
                (self.batch).push_walks(width, height, rule, supersample, 0, walks)
            }
        };
        let job = self.batch.jobs[index].clone();
        self.cells.clear();
        self.cells
            .resize(job.stride() as usize * job.rows() as usize, 0);
        for line in &self.batch.lines {
            accumulate(&Walk::whole(line), job.stride() as i32, &mut self.cells);
        }
        for walk in &self.batch.walks {
            accumulate(walk, job.stride() as i32, &mut self.cells);
        }
        // Rows padded by 3 bytes and rows without gaps, both from byte 1, so
        // they start unaligned: the SIMD kernels run a single-sampled job
        // whose rows fill `out` without gaps in whole steps of 16 cells, as
        // every strip's do, through loops of their own.
        for stride in [width as usize + 3, width as usize] {
            let len = 1 + (height as usize - 1) * stride + width as usize + 7;
            for rule in [FillRule::NonZero, FillRule::EvenOdd] {
                for &winding in windings {
                    let job = Job {
                        rule,
                        winding,
                        ..job.clone()
                    };
                    self.expected.clear();
                    self.expected.resize(len, 0xa5);
                    raster::resolve(&job, &self.cells, &mut self.expected[1..], stride);
                    let differs = self.kernels.iter().find_map(|kernel| {
                        self.out.clear();
                        self.out.resize(len, 0xa5);
                        kernel.resolve(&job, &self.cells, &mut self.out[1..], stride);
                        if self.out != self.expected {
                            return Some((kernel, "resolve differs from the reference"));
                        }
                        if stride == width as usize {
                            self.cleared.clone_from(&self.cells);
                            self.out.fill(0xa5);
                            let out = &mut self.out[1..];
                            kernel.resolve_clearing(&job, &mut self.cleared, out, stride);
                            let left = self.cleared.iter().any(|&cell| cell != 0);
                            if self.out != self.expected || left {
                                return Some((
                                    kernel,
                                    "clearing resolve differs from the reference or leaves cells",
                                ));
                            }
                        }
                        None
                    });
                    match differs {
                        None => report.passed += 1,
                        Some((kernel, failure)) => report.failed.push(format!(
                            "{}: the {} kernel's {failure} under {rule:?} from winding \
                             {winding}, {} × {} px in rows {} bytes apart, supersampled \
                             {supersample}",
                            what(),
                            kernel.name(),
                            number(width),
                            number(height),
                            number(stride)
                        )),
                    }
                }
            }
        }
    }
}

/// The font files under `dir`, sorted, WOFF and WOFF2 builds left out as
/// the TTFs' copies. O(f log f) for f files.
fn font_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.map(|entry| entry.unwrap().path()).collect();
    paths.sort();
    for path in paths {
        if path.is_dir() {
            font_files(&path, out);
        } else if path.extension().is_some_and(|extension| {
            ["ttf", "otf", "ttc", "otc"].contains(&extension.to_string_lossy().as_ref())
        }) {
            out.push(path);
        }
    }
}

/// Every glyph of every face of the file at `path`, named `name`, at
/// `size` px per em, through `checker`: as one job at one of
/// [`ENTRY_SIZES`], else as the jobs of its strips; a glyph whose
/// flattening repeats an earlier glyph's of its face counts as a repeat
/// instead. O(g × (n + c + k × p)) for g glyphs, n points sampled, c cells
/// crossed, k kernels, and p raster pixels.
fn check_file(path: &Path, name: &str, size: f32, checker: &mut Checker, report: &mut Report) {
    let data = fs::read(path).unwrap();
    let faces = faetype::container::faces(&data).unwrap_or(1);
    let bytes: Arc<dyn AsRef<[u8]> + Send + Sync> = Arc::new(data);
    let mut scratch = Scratch::default();
    let (mut polygons, mut lines, mut tiling) =
        (Polygons::default(), Vec::new(), Tiling::default());
    for index in 0..faces {
        let Ok(face) = Face::parse_shared(bytes.clone(), index) else {
            continue;
        };
        let face = Arc::new(face);
        let instance = FaceInstance::new(face.clone(), &[]);
        let scale = size / f32::from(face.units_per_em());
        let transform = [scale, 0.0, 0.0, -scale, PHASE[0], PHASE[1]];
        let mut seen = HashSet::new();
        for glyph in 0..face.glyph_count {
            polygons.clear();
            if instance
                .polygons(glyph, transform, &mut scratch, &mut polygons)
                .is_err()
            {
                continue;
            }
            let Some([x0, y0, x1, y1]) = polygons.bounds() else {
                continue;
            };
            let mut hasher = DefaultHasher::new();
            (&polygons.points, &polygons.ends).hash(&mut hasher);
            if !seen.insert(hasher.finish()) {
                report.repeats += 1;
                continue;
            }
            let (left, top) = (x0.div_euclid(UNIT), y0.div_euclid(UNIT));
            let width = (-(-x1).div_euclid(UNIT) - left) as u32;
            let height = (-(-y1).div_euclid(UNIT) - top) as u32;
            if width == 0 || height == 0 {
                continue;
            }
            let what = || format!("{name} face {index} glyph {glyph} at {} px", number(size));
            for supersample in [false, true] {
                let factor = if supersample {
                    raster::SUPERSAMPLE as i32
                } else {
                    1
                };
                let origin = [left * UNIT, top * UNIT];
                checker.check_lines(&polygons, (origin, factor, size), report, &what);
                lines.clear();
                if polygons
                    .lines_within(origin, factor, &mut lines, u64::MAX)
                    .is_none()
                {
                    continue;
                }
                if size != STRIP_SIZE {
                    let job = (width, height, supersample);
                    let lines = Lines::Moved(&lines, [0, 0]);
                    checker.check(lines, job, &[0, -1], report, &what);
                    continue;
                }
                tiling.build(&lines, width, height, supersample, FillRule::NonZero);
                for strip in &tiling.strips {
                    let walks = &tiling.walks[strip.walks.start as usize..strip.walks.end as usize];
                    let job = (strip.tiles * TILE, TILE, supersample);
                    checker.check(Lines::Walks(walks), job, &[strip.winding], report, &what);
                }
            }
        }
    }
}

/// O(as for [`check_file`] over every file at every size).
fn main() -> ExitCode {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let data = root.join("target/data");
    let mut files = Vec::new();
    let mut not_run = Vec::new();
    for set in SETS {
        let dir = data.join(set);
        if !dir.is_dir() {
            not_run.push(format!("{} is absent", dir.display()));
        }
        font_files(&dir, &mut files);
    }
    font_files(&root.join("tests/fonts"), &mut files);
    let name = |path: &Path| {
        let relative = path
            .strip_prefix(&data)
            .or_else(|_| path.strip_prefix(root));
        relative.unwrap_or(path).display().to_string()
    };
    let kernels = Kernel::supported();
    // Each file at each size is a unit of work, so a file of many glyphs
    // spreads over the CPUs.
    let sizes = ENTRY_SIZES.into_iter().chain([STRIP_SIZE]);
    let units: Vec<(&PathBuf, f32)> = files
        .iter()
        .flat_map(|path| sizes.clone().map(move |size| (path, size)))
        .collect();
    let next = AtomicUsize::new(0);
    let merged = Mutex::new(Report::default());
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get());
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                let mut checker = Checker {
                    kernels: kernels.clone(),
                    batch: RasterBatch::default(),
                    cells: Vec::new(),
                    cleared: Vec::new(),
                    expected: Vec::new(),
                    out: Vec::new(),
                    expected_lines: Vec::new(),
                    lines: Vec::new(),
                };
                let mut own = Report::default();
                while let Some(&(path, size)) = units.get(next.fetch_add(1, Ordering::Relaxed)) {
                    check_file(path, &name(path), size, &mut checker, &mut own);
                }
                let mut merged = merged.lock().unwrap();
                merged.passed += own.passed;
                merged.skipped += own.skipped;
                merged.repeats += own.repeats;
                merged.failed.extend(own.failed);
            });
        }
    });
    let report = merged.into_inner().unwrap();
    for reason in &not_run {
        println!("simd: not run: {reason}");
    }
    for failure in report.failed.iter().take(60) {
        println!("FAILED: {failure}");
    }
    let names: Vec<&str> = kernels.iter().map(|kernel| kernel.name()).collect();
    println!(
        "simd: {} passed, {} failed, {} not run; kernels {}; {} jobs past the scratch and {} \
         repeated glyphs skipped",
        number(report.passed),
        number(report.failed.len()),
        number(not_run.len()),
        names.join(", "),
        number(report.skipped),
        number(report.repeats)
    );
    if report.failed.is_empty() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
