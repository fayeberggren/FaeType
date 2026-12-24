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
//! vertical origin's height, which both round to whole units, where the
//! face's tables give an origin. The glyphs in `EXCEPTIONS`, and the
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
//! **CFF tables alone.** The `CFF ` table of each OTF of the test data must
//! open by itself, as a PDF file embeds it, with the whole font's glyphs,
//! names, codes, and CIDs, and, but for the fonts in `OTHER_METRICS`, its
//! advances and units per em.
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
//! [`max_flattened`] / [`RASTER_MARGIN`] points. The reference characters
//! that grid fitting measures a script by load within
//! [`MAX_REFERENCE_WORK`] / [`REFERENCE_MARGIN`] of decoder work together
//! at each location. It prints its own count, the heaviest glyphs,
//! and the least margin at each size.
//!
//! A suite whose data is absent prints "not run".

mod common;
#[path = "common/corpus.rs"]
mod corpus;
#[path = "common/places.rs"]
mod places;

use std::borrow::Cow;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use faetype::face::{
    Face, FaceInstance, GlyphRaster, MAX_FLATTENED, MAX_REFERENCE_WORK, Scratch, max_flattened,
};
use faetype::fit::{self, Mode};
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
const EXCEPTIONS: &[(&str, &[u16], &str)] = &[(
    "harfbuzz/CFF2.vardata-budget.otf",
    &[],
    "no hhea or hmtx, without which FæType rejects a face of CFF2 outlines and HarfBuzz \
         draws it",
)];

/// Glyphs whose advances the comparison skips, their outlines still
/// compared, by set and file name, each with its reason.
const ADVANCE_EXCEPTIONS: &[(&str, &[u16], &str)] = &[
    (
        "harfbuzz/hvar-long-deltas.ttf",
        &[0, 1],
        "HVAR makes a 6 × 10⁹-unit advance, which FæType clamps to 65.535 units and HarfBuzz \
         gives as -1",
    ),
    ("harfbuzz/cff1_subr_loop.otf", &[0, 1, 2], NO_HMTX),
    (
        "harfbuzz/cff1_encoding_supplement.otf",
        &[0, 1, 2, 3],
        NO_HMTX,
    ),
    (
        "harfbuzz/cff1_encoding_supplement.42,43.otf",
        &[0, 1, 2],
        NO_HMTX,
    ),
];

/// A CFF font without `hmtx`.
const NO_HMTX: &str = "no hmtx, for which FæType takes the charstrings' widths, all 0, and \
                       HarfBuzz half an em";

/// Fonts made for tests whose `hmtx` or `head` says otherwise than their
/// charstrings and their FontMatrix, by a part of their path: their `CFF `
/// table alone is compared without its advances and units per em.
const OTHER_METRICS: &[&str] = &[
    "/aots/",
    "/3113f846b81ea15c",
    "/341421e629668b1a",
    "/55c88ebbe938680b",
    "/573d3a3177c9a864",
    "/663aef6b019dbf45",
    "/8116e5d8fedfbec7",
    "/a014549f766436cf",
    "/SourceHanSans-Regular.41,4C2E.retaingids",
    "/cff1-truncated-charstrings",
    "/cff1_caller_subr",
    "/cff1_cid_seac",
    "/cff1_encoding0_",
    "/cff1_encoding1_",
    "/cff1_expert",
    "/cff1_flex",
    "/repacker_expected",
];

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

/// One glyph of a reference: its advance, its vertical origin's height when
/// its face has them, and its commands or that HarfBuzz has no outline for it.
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
                        let [_, origin] = instance.vertical_origin(glyph.id, &mut scratch);
                        let origin = f64::from(origin);
                        if glyph.origin.is_none_or(|expected| expected == origin) {
                            Ok(())
                        } else {
                            Err(format!(
                                "{what}: vertical origin {origin} against {:?}",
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

/// Whether `decoded` has the glyph count, outlines, and, for `advances`,
/// advances of `reference`, the same glyphs in another file. O(g × c) for g
/// glyphs of c commands each.
fn same_glyphs(
    decoded: &FaceInstance,
    reference: &FaceInstance,
    advances: bool,
) -> Result<(), String> {
    let count = reference.face().glyph_count;
    if decoded.face().glyph_count != count {
        return Err(format!(
            "{} glyphs against {}",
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
            return Err(format!("glyph {glyph} differs"));
        }
        let [ours, theirs] = [decoded, reference].map(|face| face.advance(glyph, &mut scratch));
        if advances && ours != theirs {
            return Err(format!("glyph {glyph} advances {ours} for {theirs}"));
        }
    }
    Ok(())
}

/// The `CFF ` table of each OTF of the test data, opened alone as a PDF file
/// embeds it, against the whole font: the same glyphs, with the same names,
/// codes, and CIDs, and but for [`OTHER_METRICS`] the same advances and units
/// per em. O(b + g × c) for b bytes of files and g glyphs of c commands each.
fn bare_fonts(data: &Path, report: &mut Report) -> Vec<String> {
    let mut paths = Vec::new();
    for set in ["harfbuzz/test", "color-fonts/fonts", "stix-two", "lm-math"] {
        corpus::font_files(&data.join(set), &mut paths);
    }
    if paths.is_empty() {
        return vec!["bare CFF fonts: no OTF is there".into()];
    }
    for path in paths {
        let what = path.strip_prefix(data).unwrap().display();
        let Ok(whole) = Face::parse(Cow::Owned(fs::read(&path).unwrap()), 0) else {
            continue;
        };
        // Only a face that draws from its `CFF ` has the one or the other.
        if whole.encoding().is_none() && whole.cids().is_none() {
            continue;
        }
        let table = whole.font().table(Tag::new(b"CFF ")).unwrap().to_vec();
        let metrics = !OTHER_METRICS
            .iter()
            .any(|part| path.to_string_lossy().contains(part));
        let result = Face::parse(Cow::Owned(table), 0)
            .map_err(|error| error.to_string())
            .and_then(|bare| same_font(bare, whole, metrics));
        report.check(result.map_err(|error| format!("{what}: its CFF table alone: {error}")));
    }
    Vec::new()
}

/// Whether the CFF face `bare` has the glyphs of `whole`, with their names,
/// codes, and CIDs, and for `metrics` their advances and units per em. O(g ×
/// c) for g glyphs of c commands each.
fn same_font(bare: Face, whole: Face, metrics: bool) -> Result<(), String> {
    let names = |face: &Face| -> Vec<Option<Vec<u8>>> {
        let names = face.glyph_names();
        let name = |glyph| Some(names.as_ref()?.name(glyph)?.to_vec());
        (0..face.glyph_count).map(name).collect()
    };
    if names(&bare) != names(&whole)
        || bare.encoding() != whole.encoding()
        || bare.cids() != whole.cids()
    {
        return Err("names, codes, or CIDs differ".into());
    }
    let units = [&bare, &whole].map(|face| face.units_per_em());
    if metrics && units[0] != units[1] {
        return Err(format!("{} units per em for {}", units[0], units[1]));
    }
    let [bare, whole] = [bare, whole].map(|face| FaceInstance::new(Arc::new(face), &[]));
    same_glyphs(&bare, &whole, metrics)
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
                same_glyphs(&decoded, &reference, true)
                    .map_err(|error| format!("{what}: {error}"))?;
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

/// The margin every real glyph keeps under [`MAX_WORK`], as each margin here
/// the least measured, rounded down: the heaviest, glyph 1 of HarfBuzz's
/// BitcountInk.H.ttf inside its design space, spends 342.484.
const WORK_MARGIN: u64 = 18;

/// The size at which every glyph flattens, in pixels per em, and the
/// margin it keeps there under [`MAX_FLATTENED`]: the heaviest, glyph
/// 1042 of color-fonts' noto_flags CFF build, samples 65.101 points.
const FLATTEN_SIZE: f32 = 4096.0;
const FLATTEN_MARGIN: usize = 32;

/// The sizes every glyph fills at and every glyph's outline is stroked
/// at, in pixels per em; the margin each glyph's fill keeps under
/// [`raster::max_work`] there, and each stroke's under
/// [`raster::PATH_WORK`] times that; and the strokes' width in ems.
const FILL_SIZES: [f32; 7] = [8.0, 16.0, 32.0, 64.0, 256.0, 1024.0, 4096.0];
const FILL_MARGIN: u64 = 8;
const STROKE_MARGIN: u64 = 7;

/// The margin each glyph's raster's flattening keeps under
/// [`max_flattened`] at each of [`FILL_SIZES`].
const RASTER_MARGIN: u64 = 14;
const STROKE_WIDTH: f32 = 1.0 / 25.0;

/// The margin each script's reference characters keep under
/// [`MAX_REFERENCE_WORK`] at each location.
const REFERENCE_MARGIN: u64 = 195;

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
/// greatest share of its limit a fill, a stroke, and a raster's flattening
/// take, in 2⁻²⁰.
#[derive(Default)]
struct Peaks {
    work: Peak,
    references: Peak,
    points: Peak,
    fills: [Peak; FILL_SIZES.len()],
    strokes: [Peak; FILL_SIZES.len()],
    flattenings: [Peak; FILL_SIZES.len()],
}

impl Peaks {
    /// Keeps the heavier of each of its peaks and `other`'s. O(1).
    fn merge(&mut self, other: Peaks) {
        self.work.merge(other.work);
        self.references.merge(other.references);
        self.points.merge(other.points);
        for (all, one) in [
            (&mut self.fills, other.fills),
            (&mut self.strokes, other.strokes),
            (&mut self.flattenings, other.flattenings),
        ] {
            for (peak, one) in all.iter_mut().zip(one) {
                peak.merge(one);
            }
        }
    }
}

/// The default location and, for a variable face, [`places::INSIDE`]
/// places inside its design space; then each axis's extremes and each named
/// instance; and how many come before those. O(a × n) for a axes and n
/// named instances.
fn locations(face: &Face) -> (Vec<Vec<(Tag, f32)>>, usize) {
    let mut locations = vec![Vec::new()];
    locations.extend(places::inside(face.axes()));
    let inside = locations.len();
    locations.extend(places::extremes(face));
    (locations, inside)
}

/// The most decoder work the reference characters of one of `instance`'s
/// scripts take. O(g) for g glyphs, and those characters' loads.
fn reference_work(instance: &FaceInstance, scratch: &mut Scratch) -> u64 {
    let (globals, scripts) = (instance.fit_globals(), instance.face().fit_scripts());
    let mut most = 0;
    for glyph in 0..instance.face().glyph_count {
        let mut work = 0;
        let fit = &mut fit::Scratch::default();
        globals.style(scripts, scripts.of(glyph), fit, &mut |c, points| {
            let Some(glyph) = instance.glyph(c) else {
                return false;
            };
            let mut commands = Vec::new();
            let loaded = instance.outline(glyph, IDENTITY, scratch, &mut commands);
            work += scratch.work();
            points.load(&commands);
            loaded.is_ok()
        });
        most = most.max(work);
    }
    most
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
        for (place, location) in locations.iter().enumerate() {
            let instance = FaceInstance::new(face.clone(), location);
            let references = reference_work(&instance, &mut scratch);
            let at = || format!("{name} face {index} at {location:?}");
            peaks.references.take(references, at);
            report.check(if references <= MAX_REFERENCE_WORK / REFERENCE_MARGIN {
                Ok(())
            } else {
                Err(format!(
                    "{}: {} units for a script's reference characters, within {} times the limit",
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
                        [&mut peaks.fills[k], &mut peaks.flattenings[k]],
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
    }
}

/// The fill work of `glyph`, whose outline loads, drawn at `size` px per
/// em, counted as `FaceInstance::raster` counts it, within
/// [`raster::max_work`] / [`FILL_MARGIN`], and its raster as
/// `FaceInstance::raster` gives it, so it draws itself and not `.notdef`;
/// its flattening within [`max_flattened`] / [`RASTER_MARGIN`] points;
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
    [peak, flattening_peak]: [&mut Peak; 2],
    what: &impl Fn() -> String,
) -> Result<(), String> {
    let scale = size / f32::from(instance.face().units_per_em());
    let transform = [scale, 0.0, 0.0, -scale, 0.0, 0.0];
    let failed = |error: &dyn std::fmt::Display| {
        format!("{}: {error} at {} px per em", what(), number(size))
    };
    let mut commands = Vec::new();
    instance
        .outline(glyph, transform, scratch, &mut commands)
        .map_err(|error| failed(&error))?;
    let mut polygons = Polygons::default();
    let sampled = flatten::flatten_within(&commands, &mut polygons, MAX_FLATTENED)
        .ok_or_else(|| failed(&"more points than the flattening limit"))?;
    let flattened = max_flattened(size);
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
    let (overlap, _) = Sweep::default().overlaps(&polygons, u64::MAX);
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
        Some(GlyphRaster { raster, .. })
            if raster.x.abs_diff(left) > slack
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
        corpus::font_files(&dir, &mut files);
    }
    corpus::font_files(&root.join("tests/fonts"), &mut files);
    let name = |path: &Path| {
        let relative = path.strip_prefix(data).or_else(|_| path.strip_prefix(root));
        relative.unwrap_or(path).display().to_string()
    };
    let mut peaks = Peaks::default();
    for (own, heaviest) in corpus::share(&files, |path| {
        let (mut own, mut peaks) = (Report::default(), Peaks::default());
        check_limits(path, &name(path), &mut own, &mut peaks);
        (own, peaks)
    }) {
        report.passed += own.passed;
        report.failed.extend(own.failed);
        peaks.merge(heaviest);
    }
    (not_run, peaks)
}

/// O(the suites').
fn main() -> ExitCode {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let data = root.join("target/data");
    let mut report = Report::default();
    let mut not_run = references(&data, root, &mut report);
    not_run.extend(containers(&data, &mut report));
    not_run.extend(bare_fonts(&data, &mut report));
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
        "outlines: limits: the heaviest load spends {} ({}); the heaviest script's reference \
         characters spend {} ({}); the heaviest flattening samples {} points ({})",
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
