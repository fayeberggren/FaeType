//! The cells at each of the CPU's levels against the path renderer's
//! arithmetic in plain steps (`src/raster/reference.rs`) on real rasters, from
//! the data `tools/fetch-data.sh` writes into `target/data/`.
//!
//! Every glyph of every face of the HarfBuzz, KaTeX, color-fonts, and Noto
//! Color Emoji font files and of `tests/fonts/`, at the default location,
//! with its pen a fraction of a pixel off the grid, is flattened at each of
//! [`SIZES`]; and what its contours fill under nonzero and under even-odd
//! must be drawn at every level the CPU runs ([`Kernel::supported`]) as the
//! reference draws it, byte for byte.
//! A glyph whose flattening repeats an earlier glyph's of its face, as all
//! but 257 of the 65.535 of `FDArrayTest65535.otf` do, is counted and
//! skipped.
//!
//! A suite whose data is absent prints "not run".

mod common;
#[path = "common/corpus.rs"]
mod corpus;

use std::collections::HashSet;
use std::fs;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use faetype::face::{Face, FaceInstance, Scratch};
use faetype::flatten::Polygons;
use faetype::raster::cells::Rasterizer;
use faetype::raster::{FULL, FillRule, Raster, Shape, UNIT, Walk};
use faetype::simd::Kernel;

use common::number;

#[path = "../src/raster/reference.rs"]
mod reference;

/// The sets whose font files the suite reads, within `target/data/`.
const SETS: [&str; 4] = [
    "harfbuzz/test",
    "katex/fonts",
    "color-fonts/fonts",
    "noto-emoji/fonts",
];

/// The sizes, in pixels per em, that each glyph is drawn at.
const SIZES: [f32; 6] = [8.0, 13.0, 32.0, 64.0, 160.0, 600.0];

/// The pen's offset from a whole pixel, right and down.
const PHASE: [f32; 2] = [0.25, 0.5];

#[derive(Default)]
struct Report {
    passed: usize,
    failed: Vec<String>,
    /// Glyphs whose flattening repeats an earlier glyph's of their face.
    repeats: usize,
}

/// Draws `polygons` in `area`, which holds them, at each of `kernels`' levels
/// under both rules, against the reference. O(k (l + c + p)) for k kernels,
/// l lines, c cells crossed, and p pixels.
fn check(
    kernels: &[Kernel],
    rasterizer: &mut Rasterizer,
    polygons: &Polygons,
    area: &Raster,
    report: &mut Report,
    what: impl Fn() -> String,
) {
    let Raster { width, height, .. } = *area;
    for rule in [FillRule::NonZero, FillRule::EvenOdd] {
        let shape = Shape::new(polygons, rule, usize::MAX);
        let pairs = shape
            .polylines()
            .contours()
            .flat_map(|line| line.windows(2));
        let moved = |[x, y]: [i32; 2]| [x - area.x * UNIT, y - area.y * UNIT];
        let lines: Vec<reference::Line> = pairs.map(|pair| [pair[0], pair[1]].map(moved)).collect();
        let expected = reference::rasterize(width, height, rule, &lines);
        let differs = kernels.iter().find(|&&kernel| {
            let mut out = vec![0; expected.len()];
            rasterizer.fill(kernel, &shape, area, &mut out, width as usize);
            out != expected
        });
        match differs {
            None => report.passed += 1,
            Some(kernel) => report.failed.push(format!(
                "{}: the cells at {} differ from the reference under {rule:?}",
                what(),
                kernel.name()
            )),
        }
    }
}

/// Every glyph of every face of the file at `path`, named `name`, at
/// `size` px per em, through [`check`]; a glyph whose flattening repeats an
/// earlier glyph's of its face counts as a repeat instead. O(g (n + k (l + c +
/// p))) for g glyphs, n points sampled, and k, l, c, and p as there.
fn check_file(path: &Path, name: &str, size: f32, kernels: &[Kernel], report: &mut Report) {
    let data = fs::read(path).unwrap();
    let faces = faetype::container::faces(&data).unwrap_or(1);
    let bytes: Arc<dyn AsRef<[u8]> + Send + Sync> = Arc::new(data);
    let (mut scratch, mut polygons) = (Scratch::default(), Polygons::default());
    let mut rasterizer = Rasterizer::default();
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
            let (x, y) = (x0.div_euclid(UNIT), y0.div_euclid(UNIT));
            let area = Raster {
                x,
                y,
                width: (-(-x1).div_euclid(UNIT) - x) as u32,
                height: (-(-y1).div_euclid(UNIT) - y) as u32,
            };
            if area.width == 0 || area.height == 0 {
                continue;
            }
            let what = || format!("{name} face {index} glyph {glyph} at {} px", number(size));
            check(kernels, &mut rasterizer, &polygons, &area, report, what);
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
        corpus::font_files(&dir, &mut files);
    }
    corpus::font_files(&root.join("tests/fonts"), &mut files);
    let name = |path: &Path| {
        let relative = path
            .strip_prefix(&data)
            .or_else(|_| path.strip_prefix(root));
        relative.unwrap_or(path).display().to_string()
    };
    let kernels = Kernel::supported();
    // Each file at each size is a unit of work, so a file of many glyphs
    // spreads over the CPUs.
    let units: Vec<(&PathBuf, f32)> = files
        .iter()
        .flat_map(|path| SIZES.map(|size| (path, size)))
        .collect();
    let mut report = Report::default();
    for own in corpus::share(&units, |&(path, size)| {
        let mut own = Report::default();
        check_file(path, &name(path), size, &kernels, &mut own);
        own
    }) {
        report.passed += own.passed;
        report.repeats += own.repeats;
        report.failed.extend(own.failed);
    }
    for reason in &not_run {
        println!("simd: not run: {reason}");
    }
    for failure in report.failed.iter().take(60) {
        println!("FAILED: {failure}");
    }
    let names: Vec<&str> = kernels.iter().map(|kernel| kernel.name()).collect();
    println!(
        "simd: {} passed, {} failed, {} not run; levels {}; {} repeated glyphs skipped",
        number(report.passed),
        number(report.failed.len()),
        number(not_run.len()),
        names.join(", "),
        number(report.repeats)
    );
    if report.failed.is_empty() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
