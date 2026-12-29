//! What each of the CPU's levels draws of real glyphs, from the data
//! `tools/fetch-data.sh` writes into `target/data/`.
//!
//! Every glyph of every face of the HarfBuzz, KaTeX, color-fonts, and Noto
//! Color Emoji font files and of `tests/fonts/`, at the default location,
//! with its pen a fraction of a pixel off the grid, at each of [`SIZES`],
//! must be drawn at every level the CPU runs ([`Kernel::supported`]) as
//! without any of them, byte for byte, under nonzero and under even-odd.
//! A glyph whose outline repeats an earlier glyph's of its face, as all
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
use faetype::outline::IDENTITY;
use faetype::raster::edges::{Shape, trace::Trace};
use faetype::raster::{Drawer, FillRule};
use faetype::simd::Kernel;

use common::number;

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
    /// Glyphs whose outline repeats an earlier glyph's of their face.
    repeats: usize,
}

/// Every glyph of every face of the file at `path`, named `name`, at
/// `size` px per em, drawn at each of `kernels`' levels; a glyph whose outline
/// repeats an earlier glyph's of its face counts as a repeat instead. O(g (n +
/// k d)) for g glyphs of n commands, k kernels, and d as for [`Drawer::fill`].
fn check_file(path: &Path, name: &str, size: f32, kernels: &[Kernel], report: &mut Report) {
    let data = fs::read(path).unwrap();
    let faces = faetype::container::faces(&data).unwrap_or(1);
    let bytes: Arc<dyn AsRef<[u8]> + Send + Sync> = Arc::new(data);
    let (mut scratch, mut commands) = (Scratch::default(), Vec::new());
    let (mut trace, mut shape, mut drawer) =
        (Trace::default(), Shape::default(), Drawer::default());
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
            commands.clear();
            let loaded = instance.outline(glyph, transform, &mut scratch, &mut commands);
            if loaded.is_err() || commands.is_empty() {
                continue;
            }
            let mut hasher = DefaultHasher::new();
            format!("{commands:?}").hash(&mut hasher);
            if !seen.insert(hasher.finish()) {
                report.repeats += 1;
                continue;
            }
            for rule in [FillRule::NonZero, FillRule::EvenOdd] {
                trace.set(commands.iter().copied());
                let whole = shape.set(&mut trace, &IDENTITY, rule, usize::MAX);
                let (area, mut plain) = (shape.pixels(), None);
                let mut draw = |kernel| {
                    let mut out = vec![0; area.width as usize * area.height as usize];
                    drawer.fill(kernel, &shape, &area, &mut out, area.width as usize);
                    out
                };
                let differs = kernels.iter().find(|&&kernel| {
                    let own = draw(kernel);
                    *plain.get_or_insert_with(|| own.clone()) != own
                });
                let what = format!("{name} face {index} glyph {glyph} at {} px", number(size));
                match differs {
                    None if whole => report.passed += 1,
                    None => report.failed.push(format!("{what}: reaches too far")),
                    Some(kernel) => report.failed.push(format!(
                        "{what}: {} draws otherwise than {} under {rule:?}",
                        kernel.name(),
                        kernels[0].name()
                    )),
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
