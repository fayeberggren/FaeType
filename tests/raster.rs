//! Every pixel of drawn figures against the exact area that their curves fill of it
//! ([`area::filled`]).
//!
//! **Shapes.** [`SHAPES`] random sets of one to three contours, most of them
//! overlapping pairs, of straight lines and curves, on and off the pixel
//! grid, wide and degenerate, in either direction, under both fill rules, a part of
//! them in a view of their pixels. None may be off by more than [`SHAPE`] of 255.
//!
//! **Glyphs.** Every glyph of the font files of [`SETS`] and `tests/fonts/`,
//! at the default location, and at each axis's extremes, each named instance,
//! and [`places::INSIDE`] places inside the design space, against its outline;
//! and at the default location grid-fitted, against the fitted outline. None may
//! be off by more than [`GLYPH`] of 255, so no overlap may be missed. One whose
//! outline repeats an earlier glyph's or location's of its face is counted and not
//! compared.
//!
//! A set that is absent prints "not run".

#[path = "common/area.rs"]
mod area;
mod common;
#[path = "common/corpus.rs"]
mod corpus;
#[path = "common/curves.rs"]
mod curves;
#[path = "common/places.rs"]
mod places;

use std::collections::HashSet;
use std::fs;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use faetype::face::{Face, FaceInstance, Scratch};
use faetype::fit::{Mode, Reference};
use faetype::outline::{Command, IDENTITY};
use faetype::raster::edges::{Shape, trace::Trace};
use faetype::raster::{self, Drawer, FillRule, Raster};
use faetype::simd::Kernel;

use common::number;
use curves::{Point, contours, sides};

/// The random sets of contours, and how far a pixel of them may be off, and one of a
/// glyph, in levels of 255.
const SHAPES: u64 = 100_000;
const SHAPE: f64 = 28.0;
const GLYPH: f64 = 28.0;

/// The sets whose font files the suite reads, within `target/data/`.
const SETS: [&str; 6] = [
    "harfbuzz/test",
    "katex/fonts",
    "color-fonts/fonts",
    "noto-emoji/fonts",
    "noto/fonts",
    "noto-cjk/Sans",
];

/// The size of the glyphs, in pixels per em, and their pen's offset from a
/// whole pixel.
const SIZE: f32 = 16.0;
const PHASE: [f32; 2] = [0.25, 0.0];

/// A xorshift generator.
struct Random(u64);

impl Random {
    /// O(1).
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// A value below `bound`, at least 1. O(1).
    fn below(&mut self, bound: u64) -> u64 {
        self.next() % bound
    }

    /// A value from `low` to `high`, a whole one in 1 of 4. O(1).
    fn within(&mut self, low: f32, high: f32) -> f32 {
        let value = low + (high - low) * (self.below(1 << 20) as f32 / (1 << 20) as f32);
        if self.below(4) == 0 {
            value.round()
        } else {
            value
        }
    }
}

/// Appends a random contour to `commands`, within a few pixels of a square
/// of `side` px at the origin: an ellipse of straight lines, a rectangle, or
/// an open or closed path of lines and curves that may cross itself. O(n)
/// for n points.
fn contour(random: &mut Random, side: f32, commands: &mut Vec<Command>) {
    let start = commands.len();
    let point = |random: &mut Random| [random.within(0.0, side), random.within(0.0, side)];
    match random.below(4) {
        0 => {
            let (n, turn) = (3 + random.below(60), random.within(0.0, 1.0));
            let ([x, y], [rx, ry]) = (point(random), point(random).map(|r| r / 2.0));
            commands.extend((0..n).map(|i| {
                let angle = std::f32::consts::TAU * (i as f32 / n as f32 + turn);
                Command::Line([x + rx * angle.cos(), y + ry * angle.sin()])
            }));
        }
        1 => {
            let ([x0, y0], [x1, y1]) = (point(random), point(random));
            commands.extend([[x0, y0], [x1, y0], [x1, y1], [x0, y1]].map(Command::Line));
        }
        _ => {
            commands.push(Command::Line(point(random)));
            for _ in 0..2 + random.below(6) {
                commands.push(match random.below(4) {
                    0 => Command::Quad(point(random), point(random)),
                    1 => Command::Cubic(point(random), point(random), point(random)),
                    _ => Command::Line(point(random)),
                });
            }
        }
    }
    let points = &mut commands[start..];
    if let Command::Line(p) = points[0] {
        points[0] = Command::Move(p);
    }
    commands.push(Command::Close);
}

/// How far each pixel of `raster` in `coverage` is off at most from what `lines`, closed
/// contours in pixels, fill under `rule`, and what pixel of it that is. O(as for
/// [`area::filled`]).
fn off(lines: &[[Point; 2]], rule: FillRule, raster: &Raster, coverage: &[u8]) -> (f64, [u32; 2]) {
    let corner = [raster.x, raster.y].map(f64::from);
    let moved = lines
        .iter()
        .map(|line| line.map(|[x, y]| [x - corner[0], y - corner[1]]));
    let exact = area::filled(moved, raster.width, raster.height, rule);
    let mut most = (0.0, [0; 2]);
    for (at, (&drawn, area)) in (0..).zip(coverage.iter().zip(exact)) {
        let error = (f64::from(drawn) - 255.0 * area).abs();
        if error > most.0 {
            most = (error, [at % raster.width, at / raster.width]);
        }
    }
    most
}

/// The most that a pixel is off in the random set of contours of `seed`, under either
/// rule. O(as for [`off`]).
fn shape(seed: u64) -> (f64, String) {
    let mut random = Random(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
    let side = random.within(1.0, 40.0);
    let mut commands = Vec::new();
    for _ in 0..[1, 2, 2, 2, 3][random.below(5) as usize] {
        contour(&mut random, side, &mut commands);
    }
    let lines = sides(&contours(&commands, [1.0; 2], [0.0; 2]));
    let (mut trace, mut shape, mut drawer) =
        (Trace::default(), Shape::default(), Drawer::default());
    let part = (random.below(3) == 0).then(|| [0; 4].map(|_| random.below(8) as i32 - 2));
    let mut most = (0.0, String::new());
    for rule in [FillRule::NonZero, FillRule::EvenOdd] {
        trace.set(commands.iter().copied());
        assert!(shape.set(&mut trace, &IDENTITY, rule, usize::MAX));
        let mut area = shape.pixels();
        if let Some([left, top, right, bottom]) = part {
            // A part, whose curves run past its sides.
            area = Raster {
                x: area.x + left,
                y: area.y + top,
                width: (area.width as i32 - left - right).max(0) as u32,
                height: (area.height as i32 - top - bottom).max(0) as u32,
            };
        }
        let mut coverage = vec![0; area.width as usize * area.height as usize];
        drawer.fill(
            Kernel::chosen(),
            &shape,
            &area,
            &mut coverage,
            area.width as usize,
        );
        let (error, at) = off(&lines, rule, &area, &coverage);
        if error > most.0 {
            most = (
                error,
                format!("shape {seed}, {rule:?}, pixel {at:?} of {area:?}"),
            );
        }
    }
    most
}

/// The glyphs of a font file, and how far each is off at most.
#[derive(Default)]
struct Glyphs {
    repeated: usize,
    off: Vec<(f64, String)>,
}

/// Every glyph of the font file at `path`, named `name`. O(f × l × g ×
/// (as for [`off`])) for f faces, l locations, and g glyphs.
fn glyphs(path: &Path, name: &str) -> Glyphs {
    let mut out = Glyphs::default();
    let data = fs::read(path).unwrap();
    let faces = faetype::container::faces(&data).unwrap_or(1);
    let data: Arc<dyn AsRef<[u8]> + Send + Sync> = Arc::new(data);
    let (mut scratch, mut commands, mut coverage) = (Scratch::default(), Vec::new(), Vec::new());
    for index in 0..faces {
        let Ok(face) = Face::parse_shared(data.clone(), index) else {
            continue;
        };
        let face = Arc::new(face);
        let scale = f64::from(SIZE) / f64::from(face.units_per_em());
        let mut seen = HashSet::new();
        let mut settings = vec![
            (Vec::new(), Mode::None),
            (Vec::new(), Mode::Light(Reference::LATIN)),
        ];
        let varied = places::extremes(&face).into_iter();
        let varied = varied.chain(places::inside(face.axes()));
        settings.extend(varied.map(|location| (location, Mode::None)));
        for (location, mode) in settings {
            let instance = FaceInstance::new(face.clone(), &location);
            for glyph in 0..face.glyph_count {
                commands.clear();
                // Another glyph is drawn in the place of one that does not load.
                if instance
                    .fitted_outline(glyph, SIZE, mode, &mut scratch, &mut commands)
                    .is_err()
                {
                    continue;
                }
                let mut hasher = DefaultHasher::new();
                format!("{commands:?}").hash(&mut hasher);
                if !seen.insert(hasher.finish()) {
                    out.repeated += 1;
                    continue;
                }
                let Some(raster) = instance.raster(glyph, SIZE, PHASE, mode, &mut scratch) else {
                    continue;
                };
                coverage.clear();
                coverage.resize(raster.width as usize * raster.height as usize, 0);
                scratch.fill(&mut coverage, raster.width as usize);
                let lines = contours(&commands, [scale, -scale], PHASE.map(f64::from));
                let (error, at) = off(&sides(&lines), FillRule::NonZero, &raster, &coverage);
                out.off.push((
                    error,
                    format!(
                        "{name} face {index} glyph {glyph} at {location:?}, {mode:?}, pixel {at:?} \
                         of {raster:?}"
                    ),
                ));
            }
        }
    }
    out
}

/// Says how far off `all` are, `most` at most, the worst of them if any is farther; and
/// how many are. O(n log n) for n of them.
fn judge(what: &str, mut all: Vec<(f64, String)>, most: f64) -> usize {
    all.sort_by(|a, b| b.0.total_cmp(&a.0));
    let failed = all.iter().take_while(|one| one.0 > most).count();
    for (error, at) in all.iter().take(failed.min(20)) {
        println!("FAILED: {error:.1} off: {at}");
    }
    let at = |share: usize| all.get(all.len() / share).map_or(0.0, |one| one.0);
    println!(
        "raster: {} {what} compared, the worst pixel of one in 100 more than {:.1} off, in \
         10.000 {:.1}, of all {:.1}; {} failed",
        number(all.len()),
        at(100),
        at(10_000),
        all.first().map_or(0.0, |one| one.0),
        number(failed)
    );
    failed
}

/// O(the shapes' and the glyphs').
fn main() -> ExitCode {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let data = root.join("target/data");
    let mut files: Vec<PathBuf> = Vec::new();
    corpus::font_files(&root.join("tests/fonts"), &mut files);
    for set in SETS {
        let dir = data.join(set);
        if !dir.is_dir() {
            println!("raster: not run: {} is absent", dir.display());
        }
        corpus::font_files(&dir, &mut files);
    }
    let seeds: Vec<u64> = (0..SHAPES).collect();
    let shapes = corpus::share(&seeds, |&seed| shape(seed));
    let mut failed = judge("shapes", shapes, SHAPE);
    let mut all = Glyphs::default();
    for own in corpus::share(&files, |path| {
        let name = path.strip_prefix(&data).or(path.strip_prefix(root));
        glyphs(path, &name.unwrap().display().to_string())
    }) {
        all.repeated += own.repeated;
        all.off.extend(own.off);
    }
    failed += judge("glyphs", all.off, GLYPH);
    println!("raster: {} glyphs repeat another", number(all.repeated));
    if failed == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
