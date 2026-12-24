//! Rasters against the exact area that their contours fill of each pixel
//! ([`area::exact`]): within 1 of 255 a pixel, and as much more as the
//! union of contours that overlap may move their lines, or as drawing them
//! four times as large may count twice ([`area::compare`]).
//!
//! **Shapes.** [`SHAPES`] random sets of one to three contours, most of them
//! overlapping pairs, of straight lines and curves, on and off the pixel
//! grid, wide and degenerate, in either direction, fill a raster of their
//! bounds or of a part of them under both fill rules, as their union and
//! four times as large.
//!
//! **Glyphs.** Every glyph of the font files of [`SETS`] and `tests/fonts/`,
//! at the default location, and at each axis's extremes, each named instance,
//! and [`places::INSIDE`] places inside the design space, against its own
//! contours; and at the default location grid-fitted, against the lines that
//! draw it. A glyph whose contours are drawn as they are must match without
//! an allowance, so no overlap may be missed. One whose lines repeat an
//! earlier glyph's or location's of its face is counted and not compared.
//!
//! A set that is absent prints "not run".

#[path = "common/area.rs"]
mod area;
mod common;
#[path = "common/corpus.rs"]
mod corpus;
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
use faetype::flatten::{Polygons, flatten};
use faetype::outline::Command;
use faetype::overlap::Union;
use faetype::raster::cells::Rasterizer;
use faetype::raster::{self, FillRule, Raster, Shape, UNIT};
use faetype::simd::Kernel;

use area::Drawn;
use common::number;

/// The random sets of contours.
const SHAPES: u64 = 100_000;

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

/// The lines of `polylines` moved by −`corner`. O(n) for n points.
fn lines(polylines: &Polygons, corner: [i32; 2]) -> Vec<[[i32; 2]; 2]> {
    let moved = |p: [i32; 2]| [p[0] - corner[0], p[1] - corner[1]];
    let pairs = polylines.contours().flat_map(|points| points.windows(2));
    pairs.map(|ends| [moved(ends[0]), moved(ends[1])]).collect()
}

/// The random set of contours of `seed`, filled each way; the rasters
/// compared. O(as for [`area::compare`]).
fn shape(seed: u64) -> Result<usize, String> {
    let mut random = Random(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
    let side = random.within(1.0, 40.0);
    let mut commands = Vec::new();
    for _ in 0..[1, 2, 2, 2, 3][random.below(5) as usize] {
        contour(&mut random, side, &mut commands);
    }
    let mut polygons = Polygons::default();
    flatten(&commands, &mut polygons);
    let Some(bounds) = polygons.bounds() else {
        return Ok(0);
    };
    let [mut x0, mut y0] = [bounds[0], bounds[1]].map(|v| v.div_euclid(UNIT));
    let [mut x1, mut y1] = [bounds[2], bounds[3]].map(|v| -(-v).div_euclid(UNIT));
    if random.below(3) == 0 {
        // A part, whose lines run past its sides.
        [x0, y0] = [x0, y0].map(|v| v + random.below(8) as i32 - 2);
        [x1, y1] = [x1, y1].map(|v| v - random.below(8) as i32 + 2);
    }
    if x1 <= x0 || y1 <= y0 {
        return Ok(0);
    }
    let area = Raster {
        x: x0,
        y: y0,
        width: (x1 - x0) as u32,
        height: (y1 - y0) as u32,
    };
    let mut compared = 0;
    for rule in [FillRule::NonZero, FillRule::EvenOdd] {
        let whole = Shape::new(&polygons, rule, usize::MAX);
        let (mut united, mut large) = (whole.clone(), whole.clone());
        united.unite(&mut Union::default(), u64::MAX, usize::MAX);
        large.enlarge(usize::MAX);
        let own = if united.polylines() == whole.polylines() {
            Drawn::Whole
        } else {
            Drawn::United
        };
        for (shape, own, drawn) in [(united, &whole, own), (large.clone(), &large, Drawn::Large)] {
            let scale = if shape.is_large() { 4 * UNIT } else { UNIT };
            let own = lines(own.polylines(), [x0 * scale, y0 * scale]);
            let mut coverage = vec![0; area.width as usize * area.height as usize];
            let stride = area.width as usize;
            Rasterizer::default().fill(Kernel::chosen(), &shape, &area, &mut coverage, stride);
            area::compare(&own, [area.width, area.height], rule, drawn, &coverage)
                .map_err(|failure| format!("shape {seed}, {rule:?}: {failure}"))?;
            compared += 1;
        }
    }
    Ok(compared)
}

/// The glyphs of a font file, by what became of them.
#[derive(Default)]
struct Glyphs {
    whole: usize,
    united: usize,
    large: usize,
    repeated: usize,
    failed: Vec<String>,
}

/// Every glyph of the font file at `path`, named `name`. O(f × l × g ×
/// (as for [`area::compare`])) for f faces, l locations, and g glyphs.
fn glyphs(path: &Path, name: &str) -> Glyphs {
    let mut out = Glyphs::default();
    let data = fs::read(path).unwrap();
    let faces = faetype::container::faces(&data).unwrap_or(1);
    let data: Arc<dyn AsRef<[u8]> + Send + Sync> = Arc::new(data);
    let (mut scratch, mut polygons) = (Scratch::default(), Polygons::default());
    let mut coverage = Vec::new();
    for index in 0..faces {
        let Ok(face) = Face::parse_shared(data.clone(), index) else {
            continue;
        };
        let face = Arc::new(face);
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
                let Some(raster) = instance.raster(glyph, SIZE, PHASE, mode, &mut scratch) else {
                    continue;
                };
                let shape = scratch.figure().shape();
                let mut hasher = DefaultHasher::new();
                (&shape.polylines().points, shape.is_large()).hash(&mut hasher);
                if !seen.insert(hasher.finish()) {
                    out.repeated += 1;
                    continue;
                }
                let mut own = shape.clone();
                if mode == Mode::None {
                    // Its contours, but .notdef's where the glyph is refused.
                    polygons.clear();
                    let scale = SIZE / f32::from(face.units_per_em());
                    let transform = [scale, 0.0, 0.0, -scale, PHASE[0], PHASE[1]];
                    let loaded = instance.polygons(glyph, transform, &mut scratch, &mut polygons);
                    if loaded.is_ok() {
                        polygons.points.iter_mut().for_each(|p| {
                            *p = [p[0] - raster.x * UNIT, p[1] - raster.y * UNIT];
                        });
                        let large = own.is_large();
                        own = Shape::new(&polygons, FillRule::NonZero, usize::MAX);
                        if large {
                            own.enlarge(usize::MAX);
                        }
                    }
                }
                let shape = scratch.figure().shape();
                let (drawn, count) = if shape.is_large() {
                    (Drawn::Large, &mut out.large)
                } else if shape.polylines() == own.polylines() {
                    (Drawn::Whole, &mut out.whole)
                } else {
                    (Drawn::United, &mut out.united)
                };
                *count += 1;
                let size = [raster.width, raster.height];
                coverage.clear();
                coverage.resize(size[0] as usize * size[1] as usize, 0);
                scratch.fill(&mut coverage, size[0] as usize);
                let own = lines(own.polylines(), [0; 2]);
                let compared = area::compare(&own, size, FillRule::NonZero, drawn, &coverage);
                if let Err(failure) = compared {
                    out.failed.push(format!(
                        "{name} face {index} glyph {glyph} at {location:?}, {mode:?}: {failure}"
                    ));
                }
            }
        }
    }
    out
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
    let mut failed = Vec::new();
    let mut shapes = 0;
    for result in corpus::share(&seeds, |&seed| shape(seed)) {
        match result {
            Ok(compared) => shapes += compared,
            Err(failure) => failed.push(failure),
        }
    }
    let mut all = Glyphs::default();
    for own in corpus::share(&files, |path| {
        let name = path.strip_prefix(&data).or(path.strip_prefix(root));
        glyphs(path, &name.unwrap().display().to_string())
    }) {
        all.whole += own.whole;
        all.united += own.united;
        all.large += own.large;
        all.repeated += own.repeated;
        failed.extend(own.failed);
    }
    for failure in failed.iter().take(40) {
        println!("FAILED: {failure}");
    }
    println!(
        "raster: {} rasters of shapes, and {} glyphs drawn as they are, {} as their union, and {} \
         four times as large compared, {} failed; {} glyphs repeat another",
        number(shapes),
        number(all.whole),
        number(all.united),
        number(all.large),
        number(failed.len()),
        number(all.repeated)
    );
    if failed.is_empty() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
