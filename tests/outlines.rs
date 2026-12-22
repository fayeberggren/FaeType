//! FæType's outlines against references, from the data `tools/fetch-data.sh`
//! writes into `target/data/`.
//!
//! **Outlines and variations.** The system HarfBuzz library draws every
//! glyph of the HarfBuzz API test fonts and of the test fonts at the
//! default location, each named instance, and each axis's extremes
//! (`tools/outline-reference.lua`, into `target/data/outlines/`). Each face
//! of which HarfBuzz draws a glyph must open here, and each glyph it draws
//! must decode to the same contours, compared segment by segment in any
//! order within 1/64 of a font unit at the default location and within
//! 1/32 elsewhere, where HarfBuzz's single-precision sums of interpolated
//! deltas part from FæType's by up to 0,02, and with the same advance and
//! vertical origin, which both round to whole units, and none where
//! HarfBuzz makes an origin up. The glyphs in `EXCEPTIONS`, and the
//! faces whose list is empty, are skipped, and the advances of the glyphs
//! in `ADVANCE_EXCEPTIONS`, each for its reason: where FæType departs from
//! HarfBuzz 15.2.0.
//!
//! **Overlap test.** Every glyph of the variable faces, at each of those
//! locations, flattened at 64 px per em, takes the overlap test, which must
//! agree with a brute-force O(s²) test of every pair of edges and, without
//! a crossing, with the winding numbers sampled just left and right of
//! every edge's midpoint, which reach every region the contours bound.
//!
//! **Containers.** KaTeX's fonts come in TTF, WOFF, and WOFF2 builds of
//! the same tables: each WOFF and WOFF2 face must decode to the TTF's
//! glyphs, advances, and character mapping exactly.
//!
//! **Limits.** Every glyph of every face of the HarfBuzz, KaTeX,
//! color-fonts, and Noto Color Emoji font files and of `tests/fonts/`, at
//! the default location, each axis's extremes, each named instance, and
//! [`places::INSIDE`] places spread over the inside of the design space,
//! must load within [`MAX_WORK`] / [`WORK_MARGIN`] of decoder work, and at
//! the default location and those inside flatten at [`FLATTEN_SIZE`] px
//! per em within [`MAX_FLATTENED`] / [`FLATTEN_MARGIN`] points; and at each
//! of [`FILL_SIZES`] px per em fill within [`raster::max_work`] /
//! [`FILL_MARGIN`], drawing itself and not `.notdef`, and stroked, as a
//! path drawn at that size, within [`raster::PATH_WORK`] ×
//! [`raster::max_work`] / [`STROKE_MARGIN`], so each limit keeps that
//! margin over real fonts. Each raster's flattening there keeps within
//! [`RasterWork::max_flattened`] / [`RASTER_MARGIN`] points, and its
//! weighted work, its fill, overlap test, points flattened, decoder
//! work, and grid fitting as [`RasterWork::weighted`] weighs them, within
//! [`RasterWork::drain`] / [`DRAIN_MARGIN`], and no face's strains move
//! from 0 ([`Face::strain`]). The reference glyphs of each location's
//! fitting metrics load within [`MAX_REFERENCE_WORK`] /
//! [`REFERENCE_MARGIN`] of decoder work together. It prints its own count,
//! the heaviest glyphs, and the least margin at each size.
//!
//! A suite whose data is absent prints "not run".

mod common;
#[path = "common/places.rs"]
mod places;

use std::borrow::Cow;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use faetype::face::{
    Face, FaceInstance, GlyphRaster, MAX_FLATTENED, MAX_REFERENCE_WORK, Meter, RasterWork, Scratch,
};
use faetype::fit::{Globals, Mode};
use faetype::flatten::{self, Polygons};
use faetype::outline::{Command, IDENTITY, MAX_WORK};
use faetype::overlap::Sweep;
use faetype::raster::{self, FillRule};
use faetype::strips::{self, Tiling};
use faetype::stroke::{Cap, Join, StrokeStyle, stroke};
use faetype::tables::Tag;

use common::number;

/// Glyphs the comparison skips, by set and file name, every glyph and the
/// face's opening for an empty list, each with its reason. Faces with a
/// `VARC` table, whose variable composites FæType does not read, are
/// skipped too.
const EXCEPTIONS: &[(&str, &[u16], &str)] = &[
    ("harfbuzz/CFF2.vardata-budget.otf", &[], NO_METRICS),
    ("harfbuzz/cff1_subr_loop.otf", &[], NO_METRICS),
    ("harfbuzz/cff1_encoding_supplement.otf", &[], NO_METRICS),
    (
        "harfbuzz/cff1_encoding_supplement.42,43.otf",
        &[],
        NO_METRICS,
    ),
];

/// A face without tables OpenType requires.
const NO_METRICS: &str = "no hhea or hmtx, and in the cff1_encoding_supplement fonts no head \
                          either, without which FæType rejects the face and HarfBuzz draws it";

/// Glyphs whose advances the comparison skips, their outlines still
/// compared, by set and file name, each with its reason.
const ADVANCE_EXCEPTIONS: &[(&str, &[u16], &str)] = &[(
    "harfbuzz/hvar-long-deltas.ttf",
    &[0, 1],
    "HVAR makes a 6 × 10⁹-unit advance, which FæType clamps to 65.535 units and HarfBuzz \
         gives as -1",
)];

/// Whether glyph `glyph` of `name` is skipped. O(e).
fn skipped(name: &str, glyph: u16) -> bool {
    EXCEPTIONS
        .iter()
        .any(|(file, glyphs, _)| *file == name && (glyphs.is_empty() || glyphs.contains(&glyph)))
}

/// Whether every glyph of `name` is skipped, and with them its opening.
/// O(e).
fn skipped_face(name: &str) -> bool {
    EXCEPTIONS
        .iter()
        .any(|(file, glyphs, _)| *file == name && glyphs.is_empty())
}

/// Whether the advance of glyph `glyph` of `name` is skipped. O(e).
fn advance_skipped(name: &str, glyph: u16) -> bool {
    ADVANCE_EXCEPTIONS
        .iter()
        .any(|(file, glyphs, _)| *file == name && glyphs.contains(&glyph))
}

#[derive(Default)]
struct Report {
    passed: usize,
    failed: Vec<String>,
    /// The glyphs the overlap test flagged.
    flagged: usize,
}

impl Report {
    fn check(&mut self, result: Result<(), String>) {
        match result {
            Ok(()) => self.passed += 1,
            Err(failure) => self.failed.push(failure),
        }
    }
}

/// A segment of a contour, in font units.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Segment {
    Line([f64; 2], [f64; 2]),
    Quad([f64; 2], [f64; 2], [f64; 2]),
    Cubic([f64; 2], [f64; 2], [f64; 2], [f64; 2]),
}

impl Segment {
    fn points(&self) -> Vec<[f64; 2]> {
        match *self {
            Segment::Line(a, b) => vec![a, b],
            Segment::Quad(a, b, c) => vec![a, b, c],
            Segment::Cubic(a, b, c, d) => vec![a, b, c, d],
        }
    }

    /// Whether `other` is the same kind with every point within
    /// `tolerance`.
    fn near(&self, other: &Segment, tolerance: f64) -> bool {
        std::mem::discriminant(self) == std::mem::discriminant(other)
            && self
                .points()
                .iter()
                .zip(other.points())
                .all(|(a, b)| (a[0] - b[0]).abs() <= tolerance && (a[1] - b[1]).abs() <= tolerance)
    }
}

/// The shortest line compared, in font units: shorter ones, such as a
/// closing line float sums leave 10⁻¹⁴ units long, are dropped.
const MIN_LINE: f64 = 1.0 / 1024.0;

/// The segments of `commands`: each contour closed by a line back to its
/// start, and lines shorter than [`MIN_LINE`] dropped. O(c) for c
/// commands.
fn segments(commands: &[Command]) -> Vec<Segment> {
    let f = |[x, y]: [f32; 2]| [f64::from(x), f64::from(y)];
    let mut out = Vec::new();
    let (mut start, mut current) = ([0.0, 0.0], [0.0, 0.0]);
    let line = |out: &mut Vec<Segment>, a: [f64; 2], b: [f64; 2]| {
        if (a[0] - b[0]).hypot(a[1] - b[1]) > MIN_LINE {
            out.push(Segment::Line(a, b));
        }
    };
    for &command in commands {
        match command {
            Command::Move(p) => {
                start = f(p);
                current = start;
            }
            Command::Line(p) => {
                line(&mut out, current, f(p));
                current = f(p);
            }
            Command::Quad(c, p) => {
                out.push(Segment::Quad(current, f(c), f(p)));
                current = f(p);
            }
            Command::Cubic(c0, c1, p) => {
                out.push(Segment::Cubic(current, f(c0), f(c1), f(p)));
                current = f(p);
            }
            Command::Close => {
                line(&mut out, current, start);
                current = start;
            }
        }
    }
    out
}

/// Whether `ours` and `reference` hold the same segments within
/// `tolerance`, in any order; else the first unmatched one. O(s²).
fn same_segments(ours: &[Segment], reference: &[Segment], tolerance: f64) -> Result<(), String> {
    if ours.len() != reference.len() {
        return Err(format!(
            "{} segments against {}",
            number(ours.len()),
            number(reference.len())
        ));
    }
    let mut used = vec![false; reference.len()];
    for segment in ours {
        let found = reference
            .iter()
            .enumerate()
            .position(|(index, other)| !used[index] && segment.near(other, tolerance));
        match found {
            Some(index) => used[index] = true,
            None => return Err(format!("{segment:?} has no match")),
        }
    }
    Ok(())
}

/// One glyph of a reference: its advance, its vertical origin when its
/// face has them, and its commands or that HarfBuzz has no outline for it.
struct Glyph {
    id: u16,
    advance: f64,
    origin: Option<f64>,
    commands: Vec<Command>,
    error: bool,
}

/// One location of a reference face: its user coordinates and glyphs.
struct Location {
    settings: Vec<(Tag, f32)>,
    glyphs: Vec<Glyph>,
}

/// A reference face: its index, whether HarfBuzz draws none of its
/// glyphs, and its locations.
struct ReferenceFace {
    index: u32,
    error: bool,
    locations: Vec<Location>,
}

/// Parses a reference file. O(n) for n lines.
fn parse_reference(text: &str) -> Vec<ReferenceFace> {
    let mut faces: Vec<ReferenceFace> = Vec::new();
    for line in text.lines() {
        let mut words = line.split(' ');
        let head = words.next().unwrap_or("");
        match head {
            "face" => faces.push(ReferenceFace {
                index: words.next().unwrap().parse().unwrap(),
                error: false,
                locations: Vec::new(),
            }),
            "location" => {
                let settings = words
                    .filter(|word| !word.is_empty())
                    .map(|word| {
                        let (tag, value) = word.split_once('=').unwrap();
                        let tag = u32::from_str_radix(tag, 16).unwrap();
                        (Tag(tag.to_be_bytes()), value.parse().unwrap())
                    })
                    .collect();
                faces.last_mut().unwrap().locations.push(Location {
                    settings,
                    glyphs: Vec::new(),
                });
            }
            "glyph" => {
                let id = words.next().unwrap().parse().unwrap();
                let advance = words.next().unwrap().parse().unwrap();
                let location = faces.last_mut().unwrap().locations.last_mut().unwrap();
                location.glyphs.push(Glyph {
                    id,
                    advance,
                    origin: None,
                    commands: Vec::new(),
                    error: false,
                });
            }
            "origin" => {
                let location = faces.last_mut().unwrap().locations.last_mut().unwrap();
                location.glyphs.last_mut().unwrap().origin =
                    Some(words.next().unwrap().parse().unwrap());
            }
            "error" => {
                let face = faces.last_mut().unwrap();
                match face.locations.last_mut().and_then(|l| l.glyphs.last_mut()) {
                    Some(glyph) => glyph.error = true,
                    None => face.error = true,
                }
            }
            "M" | "L" | "Q" | "C" | "Z" => {
                let values: Vec<f32> = words.map(|word| word.parse().unwrap()).collect();
                let command = match head {
                    "M" => Command::Move([values[0], values[1]]),
                    "L" => Command::Line([values[0], values[1]]),
                    "Q" => Command::Quad([values[0], values[1]], [values[2], values[3]]),
                    "C" => Command::Cubic(
                        [values[0], values[1]],
                        [values[2], values[3]],
                        [values[4], values[5]],
                    ),
                    _ => Command::Close,
                };
                let location = faces.last_mut().unwrap().locations.last_mut().unwrap();
                location.glyphs.last_mut().unwrap().commands.push(command);
            }
            _ => {}
        }
    }
    faces
}

/// Compares the faces of `font` with their reference. O(g × s²) for g
/// glyphs of s segments per location.
fn compare_font(name: &str, font: &[u8], reference: &[ReferenceFace], report: &mut Report) {
    for reference_face in reference {
        let what = format!("{name} face {}", reference_face.index);
        let face = Face::parse(Cow::Owned(font.to_vec()), reference_face.index);
        let face = match (face, reference_face.error) {
            (Ok(face), _) if face.font().table(Tag::new(b"VARC")).is_some() => continue,
            (Ok(face), _) => Arc::new(face),
            (Err(_), true) => continue,
            (Err(_), false) if skipped_face(name) => continue,
            (Err(error), false) => {
                report.check(Err(format!(
                    "{what}: HarfBuzz draws its glyphs, FæType does not open it: {error}"
                )));
                continue;
            }
        };
        let mut scratch = Scratch::default();
        let mut commands = Vec::new();
        for location in &reference_face.locations {
            let instance = FaceInstance::new(face.clone(), &location.settings);
            if !face.axes().is_empty() {
                check_overlaps(
                    &format!("{what} at {:?}", location.settings),
                    &instance,
                    report,
                );
            }
            let tolerance = if location.settings.is_empty() {
                1.0 / 64.0
            } else {
                1.0 / 32.0
            };
            let compared = location
                .glyphs
                .iter()
                .filter(|glyph| !glyph.error && !skipped(name, glyph.id));
            for glyph in compared {
                let what = format!("{what} at {:?} glyph {}", location.settings, glyph.id);
                commands.clear();
                let result = instance
                    .outline(glyph.id, IDENTITY, &mut scratch, &mut commands)
                    .map_err(|error| format!("{what}: {error}"))
                    .and_then(|_| {
                        same_segments(&segments(&commands), &segments(&glyph.commands), tolerance)
                            .map_err(|failure| format!("{what}: {failure}"))
                    })
                    .and_then(|()| {
                        let advance = f64::from(instance.advance(glyph.id, &mut scratch));
                        if advance == glyph.advance || advance_skipped(name, glyph.id) {
                            Ok(())
                        } else {
                            Err(format!(
                                "{what}: advance {} against {}",
                                number(advance),
                                number(glyph.advance)
                            ))
                        }
                    })
                    .and_then(|()| {
                        let origin = instance.vertical_origin(glyph.id, &mut scratch);
                        if origin.map(f64::from) == glyph.origin {
                            Ok(())
                        } else {
                            Err(format!(
                                "{what}: vertical origin {origin:?} against {:?}",
                                glyph.origin
                            ))
                        }
                    });
                report.check(result);
            }
        }
    }
}

/// An edge in 24.8 units: its ends, its contour, its place there, and the
/// contour's edge count.
type Edge = ([i64; 2], [i64; 2], usize, usize, usize);

/// The edges of `polygons`, edges of no length left out. O(s).
fn edges(polygons: &Polygons) -> Vec<Edge> {
    let mut out = Vec::new();
    for (contour, points) in polygons.contours().enumerate() {
        let n = points.len();
        let first = out.len();
        for index in 0..n {
            let a = points[index].map(i64::from);
            let b = points[(index + 1) % n].map(i64::from);
            if a != b {
                out.push((a, b, contour, out.len() - first, 0));
            }
        }
        let count = out.len() - first;
        for edge in &mut out[first..] {
            edge.4 = count;
        }
    }
    out
}

/// Whether any two edges of `polygons` cross or touch, other than
/// consecutive edges of a contour at their shared point, by testing every
/// pair. O(s²) for s edges.
fn brute_force_crossing(polygons: &Polygons) -> bool {
    let cross = |a: [i64; 2], b: [i64; 2], c: [i64; 2]| {
        (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    };
    let on = |a: [i64; 2], b: [i64; 2], p: [i64; 2]| {
        cross(a, b, p) == 0
            && a[0].min(b[0]) <= p[0]
            && p[0] <= a[0].max(b[0])
            && a[1].min(b[1]) <= p[1]
            && p[1] <= a[1].max(b[1])
    };
    let edges = edges(polygons);
    for (i, &(a, b, contour, index, count)) in edges.iter().enumerate() {
        for &(c, d, other, other_index, _) in &edges[i + 1..] {
            let next = contour == other && (index + 1) % count == other_index;
            let previous = contour == other && (other_index + 1) % count == index;
            if count == 2 && contour == other {
                return true;
            }
            if next || previous {
                // Sharing one end: they meet elsewhere only folding back.
                let (shared, u, v) = if next { (b, a, d) } else { (a, b, c) };
                let along = (u[0] - shared[0]) * (v[0] - shared[0])
                    + (u[1] - shared[1]) * (v[1] - shared[1]);
                if cross(shared, u, v) == 0 && along > 0 {
                    return true;
                }
                continue;
            }
            let (d1, d2, d3, d4) = (
                cross(c, d, a),
                cross(c, d, b),
                cross(a, b, c),
                cross(a, b, d),
            );
            if (d1.signum() * d2.signum() < 0 && d3.signum() * d4.signum() < 0)
                || on(c, d, a)
                || on(c, d, b)
                || on(a, b, c)
                || on(a, b, d)
            {
                return true;
            }
        }
    }
    false
}

/// The winding number of `polygons` at `p` by the signed crossings of a
/// ray to +x. O(s).
fn winding(polygons: &Polygons, p: [f64; 2]) -> i64 {
    let mut total = 0;
    for points in polygons.contours() {
        let n = points.len();
        for index in 0..n {
            let [x0, y0] = points[index].map(f64::from);
            let [x1, y1] = points[(index + 1) % n].map(f64::from);
            if (y0 > p[1]) != (y1 > p[1]) && x0 + (p[1] - y0) * (x1 - x0) / (y1 - y0) > p[0] {
                total += if y1 > y0 { 1 } else { -1 };
            }
        }
    }
    total
}

/// Whether `polygons` overlap by brute force: a crossing, or windings
/// beside the edges other than 0 and one sign. O(s²).
fn brute_force_overlap(polygons: &Polygons) -> bool {
    if brute_force_crossing(polygons) {
        return true;
    }
    let mut seen = std::collections::BTreeSet::new();
    for (a, b, ..) in edges(polygons) {
        let (ax, ay, bx, by) = (a[0] as f64, a[1] as f64, b[0] as f64, b[1] as f64);
        let length = (bx - ax).hypot(by - ay);
        let middle = [(ax + bx) / 2.0, (ay + by) / 2.0];
        let normal = [-(by - ay) / length * 1e-6, (bx - ax) / length * 1e-6];
        for side in [1.0, -1.0] {
            let w = winding(
                polygons,
                [middle[0] + side * normal[0], middle[1] + side * normal[1]],
            );
            if w != 0 {
                seen.insert(w);
            }
        }
    }
    seen.len() > 1 || seen.iter().any(|w| w.abs() > 1)
}

/// The overlap test against brute force on every glyph of `instance`,
/// flattened at 64 px per em. O(g × s²) for g glyphs of s edges.
fn check_overlaps(what: &str, instance: &FaceInstance, report: &mut Report) {
    let face = instance.face();
    let scale = 64.0 / f32::from(face.units_per_em());
    let (mut scratch, mut sweep) = (Scratch::default(), Sweep::default());
    let (mut commands, mut polygons) = (Vec::new(), Polygons::default());
    for glyph in 0..face.glyph_count {
        commands.clear();
        let transform = [scale, 0.0, 0.0, -scale, 0.0, 0.0];
        if instance
            .outline(glyph, transform, &mut scratch, &mut commands)
            .is_err()
        {
            continue;
        }
        polygons.clear();
        flatten::flatten(&commands, &mut polygons);
        let (fast, slow) = (
            sweep.overlaps(&polygons, u64::MAX).0,
            brute_force_overlap(&polygons),
        );
        report.flagged += usize::from(fast);
        report.check(if fast == slow {
            Ok(())
        } else {
            Err(format!(
                "{what} glyph {glyph}: the overlap test says {fast}, brute force {slow}"
            ))
        });
    }
}

/// The reference outline suites. O(fonts × glyphs × s²).
fn references(data: &Path, root: &Path, report: &mut Report) -> Vec<String> {
    let mut not_run = Vec::new();
    let sets = [
        ("harfbuzz", data.join("harfbuzz/test/api/fonts")),
        ("bundled", root.join("tests/fonts")),
    ];
    for (set, fonts) in sets {
        let references = data.join("outlines").join(set);
        let Ok(entries) = fs::read_dir(&references) else {
            not_run.push(format!(
                "outlines/{set}: {} is absent",
                references.display()
            ));
            continue;
        };
        let mut entries: Vec<PathBuf> = entries.map(|entry| entry.unwrap().path()).collect();
        entries.sort();
        for path in entries {
            let name = path
                .file_name()
                .unwrap()
                .to_str()
                .unwrap()
                .trim_end_matches(".txt")
                .to_owned();
            let font = fs::read(fonts.join(&name)).unwrap();
            let reference = parse_reference(&fs::read_to_string(&path).unwrap());
            compare_font(&format!("{set}/{name}"), &font, &reference, report);
        }
    }
    not_run
}

/// Each WOFF and WOFF2 KaTeX font against its TTF build. O(g × c) for g
/// glyphs and c commands each.
fn containers(data: &Path, report: &mut Report) -> Vec<String> {
    let fonts = data.join("katex/fonts");
    let Ok(entries) = fs::read_dir(&fonts) else {
        return vec![format!("containers: {} is absent", fonts.display())];
    };
    let mut ttfs: Vec<PathBuf> = entries
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|e| e == "ttf"))
        .collect();
    ttfs.sort();
    for ttf in ttfs {
        let open = |path: &Path| -> Result<FaceInstance, String> {
            let data = fs::read(path).map_err(|error| error.to_string())?;
            let face = Face::parse(Cow::Owned(data), 0)
                .map_err(|error| format!("{}: {error}", path.display()))?;
            Ok(FaceInstance::new(Arc::new(face), &[]))
        };
        let Ok(reference) = open(&ttf) else {
            report.check(Err(format!("{} does not open", ttf.display())));
            continue;
        };
        for extension in ["woff", "woff2"] {
            let path = ttf.with_extension(extension);
            let what = path.file_name().unwrap().to_string_lossy().into_owned();
            let result = open(&path).and_then(|decoded| {
                let count = reference.face().glyph_count;
                if decoded.face().glyph_count != count {
                    return Err(format!(
                        "{what}: {} glyphs against {}",
                        number(decoded.face().glyph_count),
                        number(count)
                    ));
                }
                let mut scratch = Scratch::default();
                let (mut a, mut b) = (Vec::new(), Vec::new());
                for glyph in 0..count {
                    a.clear();
                    b.clear();
                    let ours = decoded.outline(glyph, IDENTITY, &mut scratch, &mut a);
                    let theirs = reference.outline(glyph, IDENTITY, &mut scratch, &mut b);
                    if ours.is_ok() != theirs.is_ok() || a != b {
                        return Err(format!("{what}: glyph {glyph} differs"));
                    }
                    if decoded.advance(glyph, &mut scratch)
                        != reference.advance(glyph, &mut scratch)
                    {
                        return Err(format!("{what}: glyph {glyph}'s advance differs"));
                    }
                }
                for c in (0..=0xffffu32).filter_map(char::from_u32) {
                    if decoded.glyph(c) != reference.glyph(c) {
                        return Err(format!("{what}: U+{:04X} maps differently", c as u32));
                    }
                }
                Ok(())
            });
            report.check(result);
        }
    }
    Vec::new()
}

/// The font sets the limits suite reads, under `target/data/`.
const LIMIT_SETS: [&str; 4] = [
    "harfbuzz/test",
    "katex/fonts",
    "color-fonts/fonts",
    "noto-emoji/fonts",
];

/// The margin every real glyph keeps under [`MAX_WORK`]: the heaviest,
/// glyph 1 of HarfBuzz's BitcountInk.H.ttf inside its design space, spends
/// 342.484.
const WORK_MARGIN: u64 = 16;

/// The size at which every glyph flattens, in pixels per em, and the
/// margin it keeps there under [`MAX_FLATTENED`]: the heaviest, glyph
/// 1042 of color-fonts' noto_flags CFF build, samples 65.101 points.
const FLATTEN_SIZE: f32 = 4096.0;
const FLATTEN_MARGIN: usize = 32;

/// The sizes every glyph fills at and every glyph's outline is stroked
/// at, in pixels per em; the margin each glyph's fill keeps under
/// [`raster::max_work`] there, and each stroke's under
/// [`raster::PATH_WORK`] times that, at least 8,0 and 7,3 now; and
/// the strokes' width in ems.
const FILL_SIZES: [f32; 7] = [8.0, 16.0, 32.0, 64.0, 256.0, 1024.0, 4096.0];
const FILL_MARGIN: u64 = 4;
const STROKE_MARGIN: u64 = 2;

/// The margin each glyph's raster's flattening keeps under
/// [`RasterWork::max_flattened`] at each of [`FILL_SIZES`], at least 14,6
/// now.
const RASTER_MARGIN: u64 = 4;

/// The margin each glyph's raster keeps under [`RasterWork::drain`] at
/// each of [`FILL_SIZES`], at least 3,9 now.
const DRAIN_MARGIN: u64 = 2;
const STROKE_WIDTH: f32 = 1.0 / 25.0;

/// The margin each face's reference glyphs keep under
/// [`MAX_REFERENCE_WORK`] at each location, at least 205 now.
const REFERENCE_MARGIN: u64 = 32;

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

/// The greatest value seen, and where.
#[derive(Default)]
struct Peak {
    value: u64,
    what: String,
}

impl Peak {
    /// Keeps `value` if it is greater, or equal and named later, so the
    /// peak does not depend on the order the CPUs take the files in.
    fn take(&mut self, value: u64, what: impl FnOnce() -> String) {
        if value > self.value || (value == self.value && value > 0) {
            self.merge(Peak {
                value,
                what: what(),
            });
        }
    }

    fn merge(&mut self, other: Peak) {
        if other.value > self.value || (other.value == self.value && other.what > self.what) {
            *self = other;
        }
    }
}

/// The heaviest glyphs seen: the most decoder work, the most an
/// instance's reference glyphs take together, and the most points sampled
/// flattening at [`FLATTEN_SIZE`]; and at each of [`FILL_SIZES`] the
/// greatest share of its limit a fill, a stroke, a raster's flattening, and
/// its weighted work take, in 2⁻²⁰.
#[derive(Default)]
struct Peaks {
    work: Peak,
    references: Peak,
    points: Peak,
    fills: [Peak; FILL_SIZES.len()],
    strokes: [Peak; FILL_SIZES.len()],
    flattenings: [Peak; FILL_SIZES.len()],
    rasters: [Peak; FILL_SIZES.len()],
}

/// The default location and, for a variable face, [`places::INSIDE`]
/// places inside its design space; then each axis's extremes and each named
/// instance; and how many come before those. O(a × n) for a axes and n
/// named instances.
fn locations(face: &Face) -> (Vec<Vec<(Tag, f32)>>, usize) {
    let axes = face.axes();
    let mut locations = vec![Vec::new()];
    locations.extend(places::inside(axes));
    let inside = locations.len();
    for axis in axes {
        locations.push(vec![(axis.tag, axis.min)]);
        locations.push(vec![(axis.tag, axis.max)]);
    }
    for instance in face.named_instances() {
        let settings = axes.iter().map(|axis| axis.tag);
        locations.push(settings.zip(instance.coordinates.iter().copied()).collect());
    }
    (locations, inside)
}

/// The decoder work the reference glyphs of `instance` take together, for
/// a face of the character mapping `mapped`. O(as for [`Globals::new`]).
fn reference_work(instance: &FaceInstance, mapped: &[(char, u16)], scratch: &mut Scratch) -> u64 {
    let face = instance.face();
    let mut work = 0;
    Globals::new(
        face.units_per_em(),
        face.glyph_count,
        |visit| {
            for &(c, glyph) in mapped {
                visit(u32::from(c), glyph);
            }
        },
        &|c| instance.glyph(c),
        &mut |glyph, commands| {
            let loaded = instance.outline(glyph, IDENTITY, scratch, commands);
            work += scratch.work();
            loaded.is_ok()
        },
        Vec::new(),
    );
    work
}

/// Every glyph of `path`'s faces, named `name`, at each location within
/// the decoder-work limit, the reference glyphs there within theirs, and at
/// the default location and those inside flattened at [`FLATTEN_SIZE`], and
/// filled and stroked at each of [`FILL_SIZES`] ([`check_fill`],
/// [`check_stroke`]). O(f × l × g × (w + n + z × r)) for f faces, l
/// locations, g glyphs, w work units each, n points sampled, z sizes, and
/// r, a fill's and a stroke's cost.
fn check_limits(path: &Path, name: &str, report: &mut Report, peaks: &mut Peaks) {
    let data = fs::read(path).unwrap();
    let faces = faetype::container::faces(&data).unwrap_or(1);
    let bytes: Arc<dyn AsRef<[u8]> + Send + Sync> = Arc::new(data);
    let mut scratch = Scratch::default();
    let (mut commands, mut polygons) = (Vec::new(), Polygons::default());
    for index in 0..faces {
        let Ok(face) = Face::parse_shared(bytes.clone(), index) else {
            continue;
        };
        let face = Arc::new(face);
        let scale = FLATTEN_SIZE / f32::from(face.units_per_em());
        let (locations, inside) = locations(&face);
        let mapped: Vec<(char, u16)> = ('\0'..=char::MAX)
            .filter_map(|c| Some((c, face.glyph(c)?)))
            .collect();
        for (place, location) in locations.iter().enumerate() {
            let instance = FaceInstance::new(face.clone(), location);
            let references = reference_work(&instance, &mapped, &mut scratch);
            let at = || format!("{name} face {index} at {location:?}");
            peaks.references.take(references, at);
            report.check(if references <= MAX_REFERENCE_WORK / REFERENCE_MARGIN {
                Ok(())
            } else {
                Err(format!(
                    "{}: {} units of reference glyphs, within {} times the limit",
                    at(),
                    number(references),
                    number(REFERENCE_MARGIN)
                ))
            });
            for glyph in 0..face.glyph_count {
                commands.clear();
                let loaded = instance.outline(glyph, IDENTITY, &mut scratch, &mut commands);
                let work = scratch.work();
                let what = || format!("{name} face {index} at {location:?} glyph {glyph}");
                peaks.work.take(work, what);
                report.check(match loaded {
                    Err(faetype::tables::Error::Limit(limit)) => {
                        Err(format!("{}: over the {limit} limit", what()))
                    }
                    _ if work > MAX_WORK / WORK_MARGIN => Err(format!(
                        "{}: {} units of work, within {} times the limit",
                        what(),
                        number(work),
                        number(WORK_MARGIN)
                    )),
                    _ => Ok(()),
                });
                if loaded.is_err() || place >= inside {
                    continue;
                }
                commands.clear();
                let transform = [scale, 0.0, 0.0, -scale, 0.0, 0.0];
                if instance
                    .outline(glyph, transform, &mut scratch, &mut commands)
                    .is_err()
                {
                    continue;
                }
                polygons.clear();
                let room = MAX_FLATTENED / FLATTEN_MARGIN;
                let sampled = flatten::flatten_within(&commands, &mut polygons, room);
                peaks
                    .points
                    .take(sampled.map_or(u64::MAX, |n| n as u64), what);
                report.check(match sampled {
                    Some(_) => Ok(()),
                    None => Err(format!(
                        "{}: more than {} points at {} px per em",
                        what(),
                        number(room),
                        number(FLATTEN_SIZE)
                    )),
                });
                commands.clear();
                if instance
                    .outline(glyph, IDENTITY, &mut scratch, &mut commands)
                    .is_err()
                {
                    continue;
                }
                for (k, &size) in FILL_SIZES.iter().enumerate() {
                    let at = || format!("{} at {} px", what(), number(size));
                    report.check(check_fill(
                        &instance,
                        glyph,
                        size,
                        &mut scratch,
                        [
                            &mut peaks.fills[k],
                            &mut peaks.flattenings[k],
                            &mut peaks.rasters[k],
                        ],
                        &at,
                    ));
                    report.check(check_stroke(
                        &instance,
                        &commands,
                        size,
                        &mut peaks.strokes[k],
                        &at,
                    ));
                }
            }
        }
        for meter in Meter::ALL {
            report.check(match face.strain(meter) {
                0 => Ok(()),
                strain => Err(format!(
                    "{name} face {index}: strained by {} ({meter:?})",
                    number(strain)
                )),
            });
        }
    }
}

/// The fill work of `glyph`, whose outline loads, drawn at `size` px per
/// em, counted as `FaceInstance::raster` counts it, within
/// [`raster::max_work`] / [`FILL_MARGIN`], and its raster as
/// `FaceInstance::raster` gives it, so it draws itself and not `.notdef`;
/// its flattening within [`RasterWork::max_flattened`] /
/// [`RASTER_MARGIN`] points, and its weighted work ([`RasterWork`]), its
/// grid fitting's with it, within [`RasterWork::drain`] / [`DRAIN_MARGIN`];
/// their shares of their limits into `peaks`; and, fitted, it draws itself
/// too, each side of its raster within a pixel and a 64th of an em across
/// of its unfitted one, or nothing where fitting closes a speck.
/// O(p log p + n log n + f) for p outline points, n points sampled, and the
/// fill's f units of work.
fn check_fill(
    instance: &FaceInstance,
    glyph: u16,
    size: f32,
    scratch: &mut Scratch,
    [peak, flattening_peak, raster_peak]: [&mut Peak; 3],
    what: &impl Fn() -> String,
) -> Result<(), String> {
    let scale = size / f32::from(instance.face().units_per_em());
    let transform = [scale, 0.0, 0.0, -scale, 0.0, 0.0];
    let failed = |error: &dyn std::fmt::Display| {
        format!("{}: {error} at {} px per em", what(), number(size))
    };
    let mut commands = Vec::new();
    let info = instance
        .outline(glyph, transform, scratch, &mut commands)
        .map_err(|error| failed(&error))?;
    let decode = scratch.work();
    let mut fitted = Vec::new();
    instance
        .fitted_outline(glyph, size, Mode::Light, scratch, &mut fitted)
        .map_err(|error| failed(&error))?;
    let fitted = scratch.fitted();
    let mut polygons = Polygons::default();
    let sampled = flatten::flatten_within(&commands, &mut polygons, MAX_FLATTENED)
        .ok_or_else(|| failed(&"more points than the flattening limit"))?;
    let flattened = RasterWork::max_flattened(size);
    take_share(flattening_peak, sampled as u64, flattened as u64, what);
    if sampled > flattened / RASTER_MARGIN as usize {
        return Err(format!(
            "{}: {} points flattened at {} px per em, against {}",
            what(),
            number(sampled),
            number(size),
            number(flattened)
        ));
    }
    let Some([x0, y0, x1, y1]) = polygons.bounds() else {
        return Ok(());
    };
    let unit = raster::UNIT;
    let (left, top) = (x0.div_euclid(unit), y0.div_euclid(unit));
    let (width, height) = (
        (-(-x1).div_euclid(unit) - left) as u32,
        (-(-y1).div_euclid(unit) - top) as u32,
    );
    if width == 0 || height == 0 {
        return Ok(());
    }
    let (overlap, tested) = instance.overlap_within(info, &polygons, u64::MAX, scratch);
    let factor = if overlap {
        raster::SUPERSAMPLE as i32
    } else {
        1
    };
    let mut lines = Vec::new();
    let walked = polygons
        .lines_within([left * unit, top * unit], factor, &mut lines, u64::MAX)
        .unwrap();
    let mut tiling = Tiling::default();
    let filled = strips::fill_work(
        &lines,
        width,
        height,
        overlap,
        FillRule::NonZero,
        &mut tiling,
    );
    let (work, limit) = (walked + filled, raster::max_work(size));
    take_share(peak, work, limit, what);
    let weighted = RasterWork {
        decode,
        points: sampled as u64,
        overlap: tested,
        fitted,
        fill: work,
    }
    .weighted();
    let drain = RasterWork::drain(size);
    take_share(raster_peak, weighted, drain, what);
    if weighted > drain / DRAIN_MARGIN {
        return Err(format!(
            "{}: {} units of weighted raster work at {} px per em, against {}",
            what(),
            number(weighted),
            number(size),
            number(drain)
        ));
    }
    if work > limit / FILL_MARGIN {
        return Err(format!(
            "{}: {} units of fill work at {} px per em, against {}",
            what(),
            number(work),
            number(size),
            number(limit)
        ));
    }
    lines.clear();
    let drawn = instance.raster(glyph, size, [0.0, 0.0], Mode::None, scratch, &mut lines);
    let raster = drawn.map(|drawn| drawn.raster);
    let expected = raster::Raster {
        x: left,
        y: top,
        width,
        height,
    };
    if raster != Some(expected) {
        return Err(format!(
            "{}: rastered as {raster:?} at {} px",
            what(),
            number(size)
        ));
    }
    lines.clear();
    let slack = 1 + size as u32 / 64;
    match instance.raster(glyph, size, [0.0, 0.0], Mode::Light, scratch, &mut lines) {
        Some(GlyphRaster {
            raster, hostile, ..
        }) if hostile
            || raster.x.abs_diff(left) > slack
            || (raster.x + raster.width as i32).abs_diff(left + width as i32) > slack =>
        {
            Err(failed(&format!("fitted, rastered as {raster:?}")))
        }
        _ => Ok(()),
    }
}

/// The fill work of `glyph`'s outline `commands`, in font units, stroked
/// [`STROKE_WIDTH`] em wide with round caps and joins at `size` px per
/// em, as `Path::lines` counts it drawn at that size, within
/// [`raster::PATH_WORK`] × [`raster::max_work`] / [`STROKE_MARGIN`], a
/// stroke of an outline that has a segment covering pixels; its share of
/// that limit into `peak`. O(c + s + f) for c commands, s stroke
/// segments, and the fill's f.
fn check_stroke(
    instance: &FaceInstance,
    commands: &[Command],
    size: f32,
    peak: &mut Peak,
    what: &impl Fn() -> String,
) -> Result<(), String> {
    let upem = f32::from(instance.face().units_per_em());
    let scale = size / upem;
    let style = StrokeStyle {
        width: upem * STROKE_WIDTH,
        cap: Cap::Round,
        join: Join::Round,
        ..StrokeStyle::default()
    };
    let (path, _) = stroke(
        commands,
        &style,
        &[scale, 0.0, 0.0, -scale, 0.0, 0.0],
        1.0 / 16.0,
    );
    let shape = path.raster(1.0);
    if shape.width == 0 || shape.height == 0 {
        let drawn = |command: &Command| !matches!(command, Command::Move(_) | Command::Close);
        if commands.iter().any(drawn) {
            return Err(format!(
                "{}: its stroke at {} px is empty",
                what(),
                number(size)
            ));
        }
        return Ok(());
    }
    let (mut lines, mut tiling) = (Vec::new(), Tiling::default());
    if !path.lines(1.0, size, true, &mut lines, &mut tiling) {
        return Err(format!("{}: stroke at {} px refused", what(), number(size)));
    }
    let walked: u64 = lines.iter().map(raster::line_work).sum();
    let filled = strips::fill_work(
        &lines,
        shape.width,
        shape.height,
        true,
        FillRule::NonZero,
        &mut tiling,
    );
    let side = shape.width.max(shape.height);
    let (work, limit) = (walked + filled, raster::PATH_WORK * raster::max_work(size));
    take_share(peak, work, limit, &|| {
        format!("{}, its raster {} px", what(), number(side))
    });
    if work > limit / STROKE_MARGIN {
        return Err(format!(
            "{}: stroke at {} px takes {}, against {}",
            what(),
            number(size),
            number(work),
            number(limit)
        ));
    }
    Ok(())
}

/// Takes into `peak` the share of `limit` that `work` is, in 2⁻²⁰.
fn take_share(peak: &mut Peak, work: u64, limit: u64, what: &impl Fn() -> String) {
    let share = ((u128::from(work) << 20) / u128::from(limit)) as u64;
    peak.take(share, || {
        format!("{}: {} of {}", what(), number(work), number(limit))
    });
}

/// The limits suite, its files shared among the CPUs. O(as for
/// [`check_limits`] over every file).
fn limits(data: &Path, root: &Path, report: &mut Report) -> (Vec<String>, Peaks) {
    let mut files = Vec::new();
    let mut not_run = Vec::new();
    for set in LIMIT_SETS {
        let dir = data.join(set);
        if !dir.is_dir() {
            not_run.push(format!("limits: {} is absent", dir.display()));
        }
        font_files(&dir, &mut files);
    }
    font_files(&root.join("tests/fonts"), &mut files);
    let name = |path: &Path| {
        let relative = path.strip_prefix(data).or_else(|_| path.strip_prefix(root));
        relative.unwrap_or(path).display().to_string()
    };
    let next = AtomicUsize::new(0);
    let merged = Mutex::new((Report::default(), Peaks::default()));
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get());
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                let (mut own, mut peaks) = (Report::default(), Peaks::default());
                while let Some(path) = files.get(next.fetch_add(1, Ordering::Relaxed)) {
                    check_limits(path, &name(path), &mut own, &mut peaks);
                }
                let mut merged = merged.lock().unwrap();
                merged.0.passed += own.passed;
                merged.0.failed.extend(own.failed);
                merged.1.work.merge(peaks.work);
                merged.1.references.merge(peaks.references);
                merged.1.points.merge(peaks.points);
                for (all, one) in merged.1.fills.iter_mut().zip(peaks.fills) {
                    all.merge(one);
                }
                for (all, one) in merged.1.strokes.iter_mut().zip(peaks.strokes) {
                    all.merge(one);
                }
                for (all, one) in merged.1.flattenings.iter_mut().zip(peaks.flattenings) {
                    all.merge(one);
                }
                for (all, one) in merged.1.rasters.iter_mut().zip(peaks.rasters) {
                    all.merge(one);
                }
            });
        }
    });
    let (own, peaks) = merged.into_inner().unwrap();
    report.passed += own.passed;
    report.failed.extend(own.failed);
    (not_run, peaks)
}

/// O(the suites').
fn main() -> ExitCode {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let data = root.join("target/data");
    let mut report = Report::default();
    let mut not_run = references(&data, root, &mut report);
    not_run.extend(containers(&data, &mut report));
    let mut bounded = Report::default();
    let (limits_not_run, peaks) = limits(&data, root, &mut bounded);
    for reason in not_run.iter().chain(&limits_not_run) {
        println!("outlines: not run: {reason}");
    }
    for failure in report.failed.iter().chain(&bounded.failed).take(60) {
        println!("FAILED: {failure}");
    }
    println!(
        "outlines: {} passed, {} failed, {} not run; the overlap test flagged {} glyphs",
        number(report.passed),
        number(report.failed.len()),
        number(not_run.len()),
        number(report.flagged)
    );
    println!(
        "outlines: limits: {} passed, {} failed, {} not run",
        number(bounded.passed),
        number(bounded.failed.len()),
        number(limits_not_run.len()),
    );
    println!(
        "outlines: limits: the heaviest load spends {} ({}); the heaviest reference glyphs spend {} \
         ({}); the heaviest flattening samples {} points ({})",
        number(peaks.work.value),
        peaks.work.what,
        number(peaks.references.value),
        peaks.references.what,
        number(peaks.points.value),
        peaks.points.what
    );
    let kinds = [
        ("fill", &peaks.fills),
        ("stroke", &peaks.strokes),
        ("raster's flattening", &peaks.flattenings),
        ("raster", &peaks.rasters),
    ];
    for (kind, peaks) in kinds {
        for peak in peaks {
            let margin = f64::from(1 << 20) / peak.value.max(1) as f64;
            println!(
                "outlines: limits: the heaviest {kind} keeps a margin of {} ({})",
                number(format_args!("{margin:.1}")),
                peak.what
            );
        }
    }
    if report.failed.is_empty() && bounded.failed.is_empty() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
