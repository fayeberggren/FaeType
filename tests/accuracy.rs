//! How near drawn letters and icons come to their shapes: every pixel against
//! the exact area that the curves themselves fill of it, in levels of 255.
//! The other raster suites take the flattened lines as given; this one also
//! sees what flattening, rounding, and supersampling cost.
//!
//! **Letters.** [`GLYPHS`] glyphs of each of [`FACES`] at each of [`SIZES`],
//! at the [`PHASES`] in turn, unfitted against the outline and grid-fitted
//! against the fitted outline.
//!
//! **Icons.** [`ICONS`] of Lucide's as SVG documents at the same sizes, the
//! curves of each as one path, filled, and stroked with a round pen.
//!
//! **Exact.** Curves are cut in `f64` so that no line leaves its curve by more
//! than [`CUT`], and overlapping contours count as their union
//! ([`area::filled`]).
//!
//! For each face, kind, and size, `tests/data/accuracy.txt` records three
//! figures over the pixels that an edge crosses: the mean error, the error
//! that one in a hundred of them passes, and the largest. The nearest byte
//! would give 0,25, 0,5, and 0,5. A figure above the recorded one by more than
//! [`ROUNDING`] fails, and one as far below it is reported, for the file to be
//! recorded anew: `cargo test --release --test accuracy -- record`.
//!
//! A set that is absent prints "not run", and its lines of the file are left
//! out of the comparison.

#[path = "common/area.rs"]
#[allow(dead_code)]
mod area;
mod common;
#[path = "common/corpus.rs"]
#[allow(dead_code)]
mod corpus;
#[path = "common/references.rs"]
mod references;

use std::collections::BTreeMap;
use std::f64::consts::{FRAC_PI_2, PI, TAU};
use std::fmt::Write;
use std::fs;
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;

use faetype::face::{Face, FaceInstance, Scratch};
use faetype::fit::{Mode, Reference};
use faetype::outline::Command;
use faetype::raster::{self, FillRule, Raster, cells::Rasterizer};
use faetype::svg::{Limits, SvgDocument};

use common::number;

/// The faces whose glyphs are drawn, within `target/data/` or `tests/`:
/// quadratic and cubic outlines, simple and dense scripts, a variable face in
/// both kinds of outlines with overlapping contours, and the shapes that
/// emoji pictures consist of. A variable face is drawn at the greatest value
/// of all its axes too.
const FACES: [&str; 17] = [
    "fonts/ComicNeue-Regular.ttf",
    "katex/fonts/KaTeX_Main-Regular.ttf",
    "katex/fonts/KaTeX_Math-Italic.ttf",
    "katex/fonts/KaTeX_Fraktur-Regular.ttf",
    "lm-math/latinmodern-math-1959/otf/latinmodern-math.otf",
    "stix-two/fonts/static_otf/STIXTwoMath-Regular.otf",
    "source-sans/VF/SourceSans3VF-Upright.ttf",
    "source-sans/VF/SourceSans3VF-Upright.otf",
    "noto/fonts/NotoSans/hinted/ttf/NotoSans-Regular.ttf",
    "noto/fonts/NotoSerif/hinted/ttf/NotoSerif-Regular.ttf",
    "noto/fonts/NotoNaskhArabic/hinted/ttf/NotoNaskhArabic-Regular.ttf",
    "noto/fonts/NotoSansDevanagari/hinted/ttf/NotoSansDevanagari-Regular.ttf",
    "noto/fonts/NotoSerifTibetan/hinted/ttf/NotoSerifTibetan-Regular.ttf",
    "noto/fonts/NotoSansEgyptianHieroglyphs/hinted/ttf/NotoSansEgyptianHieroglyphs-Regular.ttf",
    "noto-cjk/Sans/SubsetOTF/KR/NotoSansKR-Regular.otf",
    "noto-emoji/fonts/Noto-COLRv1.ttf",
    "color-fonts/fonts/twemoji-cff2_colr_1.otf",
];

/// The glyphs of a face, spread evenly over it, and the icons of Lucide.
const GLYPHS: usize = 64;
const ICONS: usize = 64;

/// The sizes, in pixels per em or an icon's side.
const SIZES: [f32; 7] = [8.0, 12.0, 16.0, 24.0, 48.0, 96.0, 288.0];

/// Where in its pixel the pen stands, which each drawing takes in turn.
const PHASES: [[f32; 2]; 4] = [[0.0, 0.0], [0.25, 0.0], [0.5, 0.5], [0.75, 0.25]];

/// The furthest that a line of an exact shape lies from its curve, in pixels:
/// under a tenth of a level in a pixel for each curve through it.
const CUT: f64 = 1.0 / 4096.0;

/// How far a figure may pass its recorded value, whose last digit it is.
const ROUNDING: f64 = 0.001;

/// The side of the square that Lucide draws an icon in, and its pen's width.
const GRID: f64 = 24.0;
const PEN: f64 = 2.0;

type Point = [f64; 2];

/// A contour as its points in pixels, and whether it is closed.
type Contour = (Vec<Point>, bool);

/// The contours of `commands`, scaled by `scale` and moved by `offset`. A
/// curve becomes as many lines, even in its parameter, as keep each within
/// [`CUT`] of it. O(c + l) for c commands cut to l lines.
fn contours(commands: &[Command], scale: [f64; 2], offset: Point) -> Vec<Contour> {
    let place = |p: [f32; 2]| [0, 1].map(|axis| f64::from(p[axis]) * scale[axis] + offset[axis]);
    let mut out: Vec<Contour> = Vec::new();
    // How far a curve bends at each of three points in a row.
    let bend =
        |a: Point, b: Point, c: Point| (a[0] - 2.0 * b[0] + c[0]).hypot(a[1] - 2.0 * b[1] + c[1]);
    for &command in commands {
        if let Command::Move(p) = command {
            out.push((vec![place(p)], false));
            continue;
        }
        let (points, closed) = out.last_mut().expect("a contour starts with a move");
        let from = *points.last().unwrap();
        // The steps of a curve whose second derivative is at most `second`.
        let steps = |second: f64| (second / (8.0 * CUT)).sqrt().ceil().max(1.0) as usize;
        match command {
            Command::Move(_) => {}
            Command::Line(p) => points.push(place(p)),
            Command::Quad(a, p) => {
                let (a, p) = (place(a), place(p));
                let steps = steps(2.0 * bend(from, a, p));
                points.extend((1..=steps).map(|step| {
                    let t = step as f64 / steps as f64;
                    let u = 1.0 - t;
                    [0, 1].map(|i| u * u * from[i] + 2.0 * u * t * a[i] + t * t * p[i])
                }));
            }
            Command::Cubic(a, b, p) => {
                let (a, b, p) = (place(a), place(b), place(p));
                let steps = steps(6.0 * bend(from, a, b).max(bend(a, b, p)));
                points.extend((1..=steps).map(|step| {
                    let t = step as f64 / steps as f64;
                    let u = 1.0 - t;
                    let weights = [u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t];
                    [0, 1].map(|i| {
                        weights[0] * from[i]
                            + weights[1] * a[i]
                            + weights[2] * b[i]
                            + weights[3] * p[i]
                    })
                }));
            }
            Command::Close => *closed = true,
        }
    }
    out
}

/// Appends the sides of the polygon `points` to `out`. O(p) for p points.
fn polygon(points: &[Point], out: &mut Vec<[Point; 2]>) {
    let next = points.iter().cycle().skip(1);
    out.extend(points.iter().zip(next).map(|(&a, &b)| [a, b]));
}

/// The sides of `contours`, each closed, as a fill takes them. O(l) for l
/// lines.
fn sides(contours: &[Contour]) -> Vec<[Point; 2]> {
    let mut out = Vec::new();
    for (points, _) in contours {
        polygon(points, &mut out);
    }
    out
}

/// The area that a round pen `width` px wide sweeps over along `contours`: a
/// rectangle about each line, and the pen's sector on the outer side where one
/// meets the next, or half the pen at an end, all wound alike so that they
/// add up to their union. O(l + a) for l lines and a lines of the sectors.
fn swept(contours: &[Contour], width: f64) -> Vec<[Point; 2]> {
    let (r, mut out) = (width / 2.0, Vec::new());
    let around = |[x, y]: Point, angle: f64| [x + r * angle.cos(), y + r * angle.sin()];
    let widest = 2.0 * (1.0 - CUT / r).acos();
    for (points, closed) in contours {
        let mut points = points.clone();
        points.dedup();
        if *closed && points.first() != points.last() {
            points.push(points[0]);
        }
        let lines: Vec<(Point, Point, f64)> = points
            .windows(2)
            .map(|ends| {
                let ([x0, y0], [x1, y1]) = (ends[0], ends[1]);
                (ends[0], ends[1], (y1 - y0).atan2(x1 - x0))
            })
            .collect();
        let mut sector = |centre: Point, from: f64, turn: f64| {
            let steps = (turn / widest).ceil().max(1.0) as usize;
            let arc = (0..=steps).map(|step| from + turn * step as f64 / steps as f64);
            let arc = arc.map(|angle| around(centre, angle));
            polygon(
                &std::iter::once(centre).chain(arc).collect::<Vec<_>>(),
                &mut out,
            );
        };
        for (index, &(at, _, angle)) in lines.iter().enumerate() {
            let before = match index {
                0 if *closed => lines.last(),
                0 => None,
                _ => lines.get(index - 1),
            };
            let Some(&(_, _, before)) = before else {
                sector(at, angle + FRAC_PI_2, PI);
                continue;
            };
            let turn = (angle - before + PI).rem_euclid(TAU) - PI;
            if turn > 0.0 {
                sector(at, before - FRAC_PI_2, turn);
            } else {
                sector(at, angle + FRAC_PI_2, -turn);
            }
        }
        if let Some(&(_, at, angle)) = lines.last().filter(|_| !closed) {
            sector(at, angle - FRAC_PI_2, PI);
        }
        for (from, to, angle) in lines {
            let (left, right) = (angle - FRAC_PI_2, angle + FRAC_PI_2);
            let corners = [(from, left), (to, left), (to, right), (from, right)];
            polygon(&corners.map(|(at, side)| around(at, side)), &mut out);
        }
    }
    out
}

/// The coverage of `glyph` as a letter is drawn, `None` where it covers no
/// pixel. O(as for [`FaceInstance::raster`] and [`raster::Figure::draw`]).
fn letter(
    instance: &FaceInstance,
    glyph: u16,
    size: f32,
    phase: [f32; 2],
    mode: Mode,
    scratch: &mut Scratch,
) -> Option<(Raster, Vec<u8>)> {
    let area = instance.raster(glyph, size, phase, mode, scratch)?;
    let mut coverage = vec![0; area.width as usize * area.height as usize];
    let mut cells = Rasterizer::default();
    let stride = area.width as usize;
    scratch.figure().draw(&mut cells, &mut coverage, stride);
    Some((area, coverage))
}

/// The errors of some drawings.
#[derive(Clone, Default)]
struct Errors {
    /// The pixels that an edge crosses.
    edges: usize,
    /// How far each pixel that is off is off, in levels.
    levels: Vec<f64>,
}

impl Errors {
    /// Adds those of `drawn`, coverage in the box it lies in, against the
    /// area that the closed contours of `lines` fill. O(as for
    /// [`area::filled`]).
    fn add(&mut self, lines: &[[Point; 2]], drawn: Option<(Raster, Vec<u8>)>) {
        let nothing = Raster {
            x: 0,
            y: 0,
            width: 0,
            height: 0,
        };
        let (raster, coverage) = drawn.unwrap_or((nothing, Vec::new()));
        // The box about both.
        let [mut left, mut top] = [raster.x, raster.y];
        let mut right = left + raster.width as i32;
        let mut bottom = top + raster.height as i32;
        for &[x, y] in lines.iter().flatten() {
            (left, right) = (left.min(x.floor() as i32), right.max(x.ceil() as i32));
            (top, bottom) = (top.min(y.floor() as i32), bottom.max(y.ceil() as i32));
        }
        let [width, height] = [right - left, bottom - top].map(|side| side as u32);
        let moved = lines
            .iter()
            .map(|line| line.map(|[x, y]| [x - f64::from(left), y - f64::from(top)]));
        let exact = area::filled(moved, width, height, FillRule::NonZero);
        for (index, area) in exact.into_iter().enumerate() {
            let x = left + (index as u32 % width) as i32 - raster.x;
            let y = top + (index as u32 / width) as i32 - raster.y;
            let inside =
                (0..raster.width as i32).contains(&x) && (0..raster.height as i32).contains(&y);
            let drawn = if inside {
                coverage[y as usize * raster.width as usize + x as usize]
            } else {
                0
            };
            // Sums of `f64` are off by far less.
            if area > 1e-9 && area < 1.0 - 1e-9 {
                self.edges += 1;
            }
            let error = (f64::from(drawn) - 255.0 * area).abs();
            if error > 1e-6 {
                self.levels.push(error);
            }
        }
    }

    /// The mean of a pixel that an edge crosses, what one in a hundred of
    /// them passes, and the largest. O(e log e) for e errors.
    fn figures(&mut self) -> Figures {
        self.levels.sort_by(|a, b| b.total_cmp(a));
        let at = |index: usize| self.levels.get(index).copied().unwrap_or(0.0);
        let mean = self.levels.iter().sum::<f64>() / self.edges.max(1) as f64;
        [mean, at(self.edges / 100), at(0)]
    }
}

/// A face at a location with the name of its rows.
struct Drawn {
    name: String,
    instance: FaceInstance,
    /// What fits each of its glyphs.
    references: Vec<Reference>,
}

impl Drawn {
    /// The errors of its glyphs at `size`, `fitted` or not. O(as for
    /// [`FaceInstance::raster`] and [`Errors::add`]) a glyph.
    fn errors(&self, size: f32, fitted: bool) -> Errors {
        let (mut errors, mut scratch, mut commands) =
            (Errors::default(), Scratch::default(), Vec::new());
        let face = self.instance.face();
        let count = usize::from(face.glyph_count);
        let scale = f64::from(size) / f64::from(face.units_per_em());
        for index in 0..GLYPHS.min(count) {
            let glyph = (index * count / GLYPHS.min(count)) as u16;
            let phase = PHASES[index % PHASES.len()];
            let mode = match fitted {
                true => Mode::Light(self.references[usize::from(glyph)]),
                false => Mode::None,
            };
            commands.clear();
            let outline =
                self.instance
                    .fitted_outline(glyph, size, mode, &mut scratch, &mut commands);
            // Another glyph is drawn in the place of one that does not load.
            if outline.is_err() {
                continue;
            }
            let shape = contours(&commands, [scale, -scale], phase.map(f64::from));
            let drawn = letter(&self.instance, glyph, size, phase, mode, &mut scratch);
            errors.add(&sides(&shape), drawn);
        }
        errors
    }
}

/// The curves of the icon that `document` draws, as one path. O(as for
/// [`SvgDocument::shapes`]).
fn icon(document: &[u8]) -> Vec<Command> {
    let document = SvgDocument::parse(document, &Limits::default()).unwrap();
    let shapes = document.shapes(&[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]).unwrap();
    shapes
        .list
        .into_iter()
        .flat_map(|shape| shape.path)
        .collect()
}

/// A document that draws `commands` as a path with `attributes`. O(c) for c
/// commands.
fn document(commands: &[Command], attributes: &str) -> SvgDocument {
    let mut path = String::new();
    for &command in commands {
        let (letter, points) = match command {
            Command::Move(p) => ('M', vec![p]),
            Command::Line(p) => ('L', vec![p]),
            Command::Quad(a, p) => ('Q', vec![a, p]),
            Command::Cubic(a, b, p) => ('C', vec![a, b, p]),
            Command::Close => ('Z', Vec::new()),
        };
        path.push(letter);
        for [x, y] in points {
            write!(path, "{x} {y} ").unwrap();
        }
    }
    let text = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{GRID}\" height=\"{GRID}\">\
         <path d=\"{path}\" {attributes}/></svg>"
    );
    SvgDocument::parse(text.as_bytes(), &Limits::default()).unwrap()
}

/// The errors of `icons` drawn `size` px wide, filled or `stroked`. O(as for
/// [`SvgDocument::render`] and [`Errors::add`]) an icon.
fn icons(icons: &[Vec<Command>], size: f32, stroked: bool) -> Errors {
    let mut errors = Errors::default();
    let scale = f64::from(size) / GRID;
    let attributes = if stroked {
        format!(
            "fill=\"none\" stroke=\"#000\" stroke-width=\"{PEN}\" stroke-linecap=\"round\" \
             stroke-linejoin=\"round\""
        )
    } else {
        String::new()
    };
    // The pen may reach over the sides.
    let margin = (PEN * scale).ceil() as i32 + 1;
    let side = (size as i32 + 2 * margin) as u32;
    let area = Raster {
        x: -margin,
        y: -margin,
        width: side,
        height: side,
    };
    for (index, icon) in icons.iter().enumerate() {
        let offset = PHASES[index % PHASES.len()].map(f64::from);
        let shape = contours(icon, [scale; 2], offset);
        let transform = [scale, 0.0, 0.0, scale, offset[0], offset[1]];
        let picture = document(icon, &attributes)
            .render(&transform, area)
            .unwrap();
        let coverage = picture.pixels.chunks_exact(4).map(|pixel| pixel[3]);
        let lines = if stroked {
            swept(&shape, PEN * scale)
        } else {
            sides(&shape)
        };
        errors.add(&lines, Some((area, coverage.collect())));
    }
    errors
}

/// The mean, the 99th percentile, and the largest error, in levels.
type Figures = [f64; 3];

/// The figures of `text` by row, as [`write`] writes them. O(b log r) for b
/// bytes and r rows.
fn read(text: &str) -> BTreeMap<String, Figures> {
    let rows = text.lines().filter(|line| !line.starts_with('#'));
    rows.map(|line| {
        let words: Vec<&str> = line.split_whitespace().collect();
        let (name, figures) = words.split_at(words.len() - 3);
        let figures = [0, 1, 2].map(|index| figures[index].parse().unwrap());
        (name.join(" "), figures)
    })
    .collect()
}

/// The text of `rows`. O(r) for r rows.
fn write(rows: &[(String, Figures)]) -> String {
    let mut text = String::from(
        "# The accuracy of tests/accuracy.rs: for each face or set of icons, kind of\n\
         # drawing, and size in pixels, the errors of the pixels that an edge crosses, in\n\
         # levels of 255: the mean, the one that a hundredth of them pass, and the\n\
         # largest. Written by `cargo test --release --test accuracy -- record`.\n",
    );
    for (name, [mean, most, largest]) in rows {
        writeln!(text, "{name} {mean:.3} {most:.3} {largest:.3}").unwrap();
    }
    text
}

/// Three figures as the suite prints them. O(1).
fn printed(figures: Figures) -> String {
    figures
        .map(|figure| number(format_args!("{figure:.3}")))
        .join(" · ")
}

/// O(as for [`Drawn::errors`] and [`icons`]).
fn main() -> ExitCode {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let data = root.join("target/data");
    let (mut faces, mut absent) = (Vec::new(), Vec::new());
    for path in FACES {
        let name = path.rsplit_once('/').unwrap().1;
        let files = [data.join(path), root.join("tests").join(path)];
        let Some(bytes) = files.iter().find_map(|file| fs::read(file).ok()) else {
            println!("accuracy: not run: {} is absent", files[0].display());
            absent.push(name);
            continue;
        };
        let face = Arc::new(Face::parse(bytes.into(), 0).unwrap());
        let references = references::of_glyphs(&face);
        let axes = face.axes();
        let greatest: Vec<_> = axes.iter().map(|axis| (axis.tag, axis.max)).collect();
        if !greatest.is_empty() {
            faces.push(Drawn {
                name: format!("{name} greatest"),
                instance: FaceInstance::new(face.clone(), &greatest),
                references: references.clone(),
            });
        }
        faces.push(Drawn {
            name: name.to_string(),
            instance: FaceInstance::new(face, &[]),
            references,
        });
    }
    let lucide = data.join("lucide/icons");
    let mut files: Vec<_> = fs::read_dir(&lucide)
        .map(|entries| entries.map(|entry| entry.unwrap().path()).collect())
        .unwrap_or_default();
    files.retain(|path: &std::path::PathBuf| path.extension().is_some_and(|kind| kind == "svg"));
    files.sort();
    if files.is_empty() {
        println!("accuracy: not run: {} is absent", lucide.display());
        absent.push("lucide");
    }
    let chosen: Vec<Vec<Command>> = (0..ICONS.min(files.len()))
        .map(|index| icon(&fs::read(&files[index * files.len() / ICONS]).unwrap()))
        .collect();

    // Each row's name, kind, and size, with what draws it.
    type Draw<'a> = Box<dyn Fn() -> Errors + Sync + 'a>;
    let mut rows: Vec<(&str, &str, f32, Draw)> = Vec::new();
    for face in &faces {
        for (kind, fitted) in [("unfitted", false), ("fitted", true)] {
            for size in SIZES {
                rows.push((
                    &face.name,
                    kind,
                    size,
                    Box::new(move || face.errors(size, fitted)),
                ));
            }
        }
    }
    for (kind, stroked) in [("filled", false), ("stroked", true)] {
        for size in SIZES.into_iter().filter(|_| !chosen.is_empty()) {
            let chosen = &chosen;
            rows.push((
                "lucide",
                kind,
                size,
                Box::new(move || icons(chosen, size, stroked)),
            ));
        }
    }
    let drawn = corpus::share(&rows, |(.., draw)| {
        let mut errors = draw();
        let figures = errors.figures();
        (errors, figures)
    });

    println!("accuracy: mean · 99th percentile · largest error, in levels of 255");
    for kind in ["unfitted", "fitted", "filled", "stroked"] {
        for size in SIZES {
            let mut all = Errors::default();
            for ((_, of, at, _), (errors, _)) in rows.iter().zip(&drawn) {
                if (*of, *at) == (kind, size) {
                    all.edges += errors.edges;
                    all.levels.extend(&errors.levels);
                }
            }
            println!("    {kind} at {size} px: {}", printed(all.figures()));
        }
    }
    let names = rows
        .iter()
        .map(|(name, kind, size, _)| format!("{name} {kind} {size}"));
    let drawn: Vec<_> = names
        .zip(drawn.into_iter().map(|(_, figures)| figures))
        .collect();

    let path = root.join("tests/data/accuracy.txt");
    if std::env::args().nth(1).as_deref() == Some("record") {
        if !absent.is_empty() {
            println!("accuracy: not recorded: a set is absent");
            return ExitCode::FAILURE;
        }
        fs::write(&path, write(&drawn)).unwrap();
        println!("accuracy: {} rows recorded", number(drawn.len()));
        return ExitCode::SUCCESS;
    }
    let mut recorded = read(&fs::read_to_string(&path).unwrap());
    let (mut failed, mut better) = (0, 0);
    for (name, figures) in &drawn {
        let Some(before) = recorded.remove(name) else {
            println!("FAILED: {name} is not recorded");
            failed += 1;
            continue;
        };
        let past = |index: usize| figures[index] - before[index];
        let change = || {
            format!(
                "{name}: {}, recorded {}",
                printed(*figures),
                printed(before)
            )
        };
        if (0..3).any(|index| past(index) > ROUNDING) {
            println!("FAILED: {}", change());
            failed += 1;
        } else if (0..3).any(|index| past(index) < -ROUNDING) {
            println!("better: {}", change());
            better += 1;
        }
    }
    recorded.retain(|name, _| !absent.iter().any(|set| name.starts_with(set)));
    for name in recorded.keys() {
        println!("FAILED: {name} is recorded, and not drawn");
        failed += 1;
    }
    if better > 0 {
        println!("accuracy: record the better figures with `-- record`");
    }
    println!(
        "accuracy: {} rows compared, {} worse than recorded, {} better",
        number(drawn.len()),
        number(failed),
        number(better)
    );
    if failed == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
