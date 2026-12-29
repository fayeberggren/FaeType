//! Every icon of Lucide, stroked, against the area that a round pen of the
//! stroke's width sweeps over along its paths ([`swept`]).
//!
//! **Strokes.** Each icon is stroked as one path by [`stroke::stroke`] at
//! each of [`SIZES`] and [`SCALES`], with each of [`WIDTHS`], once scaling
//! with the size and once at its absolute width. The area that the outline
//! fills of a pixel may differ from the pen's by [`OUTLINE`], and the raster
//! from the outline's by [`RASTER`].
//!
//! **Pictures.** Each document, as Lucide ships it, is drawn by
//! [`SvgDocument::render`] at each size, its elements one over another. A
//! pixel's alpha may differ from theirs by [`PICTURE`].
//!
//! The suite reads the documents itself, so it checks FæType's reading of
//! them too. It prints "not run" without `target/data/lucide/`.

#[path = "common/area.rs"]
#[allow(dead_code)]
mod area;
mod common;
#[path = "common/corpus.rs"]
#[allow(dead_code)]
mod corpus;

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use faetype::outline::Command;
use faetype::raster::edges::trace::Trace;
use faetype::raster::edges::{Drawer, Shape};
use faetype::raster::{self, FillRule, Raster};
use faetype::simd::Kernel;
use faetype::stroke::{self, Cap, Join, Room, StrokeStyle};
use faetype::svg::{Limits, SvgDocument};

use common::number;

/// The sizes of icons in logical pixels, and the device pixels of each.
const SIZES: [f64; 6] = [16.0, 20.0, 24.0, 32.0, 40.0, 48.0];
const SCALES: [f64; 3] = [1.0, 1.5, 2.0];

/// The widths of their strokes at [`GRID`] px.
const WIDTHS: [f64; 4] = [1.0, 2.0, 2.5, 3.0];

/// The side of the square that Lucide draws an icon in.
const GRID: f64 = 24.0;

/// The most of a pixel that the outline of a stroke may cover beside the
/// pen's area: along a line of √2 px, the longest in a pixel, the 1/64 px
/// that an outline may lie off, and the 1/128 px that [`swept`] may be off by.
const OUTLINE: f64 = std::f64::consts::SQRT_2 / 64.0 + 1.0 / 128.0;

/// The most of a pixel that a stroke's raster may cover beside its outline.
/// Where parts of an outline cross, a pixel is cut into 16 rows of 31 cells.
const RASTER: f64 = 1.0 / 8.0;

/// The most that a pixel of a document's picture may differ by, in which
/// strokes also cross in subcells that count twice.
const PICTURE: f64 = 1.0 / 8.0;

/// The heights in a pixel's row at which [`Swept`] measures the area.
const HEIGHTS: usize = 64;

/// The pixels around an icon's square that its strokes may reach.
const MARGIN: i32 = 8;

type Point = [f64; 2];

/// O(1).
fn along([x0, y0]: Point, [x1, y1]: Point, t: f64) -> Point {
    [x0 + (x1 - x0) * t, y0 + (y1 - y0) * t]
}

/// Path data being read.
struct Data<'a>(&'a str);

impl Data<'_> {
    /// The next number. O(d) for d bytes.
    fn number(&mut self) -> f64 {
        self.0 = self
            .0
            .trim_start_matches(|c: char| c == ',' || c.is_whitespace());
        let mut dot = false;
        let end = self.0.char_indices().find(|&(at, c)| match c {
            '-' => at > 0,
            '.' => std::mem::replace(&mut dot, true),
            _ => !c.is_ascii_digit(),
        });
        let (number, rest) = self.0.split_at(end.map_or(self.0.len(), |(at, _)| at));
        self.0 = rest;
        number.parse().unwrap()
    }

    /// An arc's flag, one digit that the next number may follow. O(1).
    fn flag(&mut self) -> bool {
        self.0 = self
            .0
            .trim_start_matches(|c: char| c == ',' || c.is_whitespace());
        let (flag, rest) = self.0.split_at(1);
        self.0 = rest;
        flag == "1"
    }

    /// A point, relative to `from`. O(d) for d bytes.
    fn point(&mut self, from: Point) -> Point {
        [from[0] + self.number(), from[1] + self.number()]
    }
}

/// Appends the arc from `from` to `to` of an ellipse of radii `r`, turned by
/// `turn` degrees, as cubics of at most an eighth of it (SVG 2, B.2.4). O(1).
fn arc(
    from: Point,
    r: Point,
    turn: f64,
    [large, sweep]: [bool; 2],
    to: Point,
    out: &mut Vec<Command>,
) {
    let (sin, cos) = turn.to_radians().sin_cos();
    let half = [(from[0] - to[0]) / 2.0, (from[1] - to[1]) / 2.0];
    let [x, y] = [cos * half[0] + sin * half[1], cos * half[1] - sin * half[0]];
    let grown = ((x / r[0]).powi(2) + (y / r[1]).powi(2)).sqrt().max(1.0);
    let [rx, ry] = r.map(|r| r * grown);
    let [u, v] = [x / rx, y / ry];
    let away = ((1.0 / (u * u + v * v) - 1.0).max(0.0)).sqrt();
    let away = if large == sweep { -away } else { away };
    // The centre and the ends on the unit circle.
    let centre = [away * v, -away * u];
    let angle = |[u, v]: Point| (v - centre[1]).atan2(u - centre[0]);
    let start = angle([u, v]);
    let mut swept = (angle([-u, -v]) - start).rem_euclid(std::f64::consts::TAU);
    if !sweep {
        swept -= std::f64::consts::TAU;
    }
    let middle = along(from, to, 0.5);
    let place = |[u, v]: Point| {
        let [x, y] = [rx * (centre[0] + u), ry * (centre[1] + v)];
        [middle[0] + cos * x - sin * y, middle[1] + sin * x + cos * y].map(|v| v as f32)
    };
    let pieces = (swept.abs() / std::f64::consts::FRAC_PI_4).ceil();
    let step = swept / pieces;
    let handle = 4.0 / 3.0 * (step / 4.0).tan();
    for piece in 0..pieces as usize {
        let [(s0, c0), (s1, c1)] =
            [piece, piece + 1].map(|at| (start + step * at as f64).sin_cos());
        out.push(Command::Cubic(
            place([c0 - handle * s0, s0 + handle * c0]),
            place([c1 + handle * s1, s1 - handle * c1]),
            place([c1, s1]),
        ));
    }
}

/// The commands of path data `d`. O(b) for b bytes.
fn path(d: &str) -> Vec<Command> {
    let (mut data, mut out) = (Data(d), Vec::new());
    let (mut verb, mut at, mut start) = ('M', [0.0; 2], [0.0; 2]);
    // The last curve's second handle, which a smooth one mirrors.
    let (mut cubic, mut quad) = (None, None);
    loop {
        data.0 = data
            .0
            .trim_start_matches(|c: char| c == ',' || c.is_whitespace());
        let Some(next) = data.0.chars().next() else {
            return out;
        };
        if next.is_ascii_alphabetic() {
            verb = next;
            data.0 = &data.0[1..];
        }
        let from = if verb.is_ascii_lowercase() {
            at
        } else {
            [0.0; 2]
        };
        let mirrored = |handle: Option<Point>| handle.map_or(at, |handle| along(handle, at, 2.0));
        let single = |p: Point| p.map(|v| v as f32);
        let (last_cubic, last_quad) = (cubic.take(), quad.take());
        match verb.to_ascii_lowercase() {
            'm' => {
                at = data.point(from);
                start = at;
                out.push(Command::Move(single(at)));
                verb = if verb == 'm' { 'l' } else { 'L' };
            }
            'z' => {
                at = start;
                out.push(Command::Close);
            }
            'a' => {
                let r = [data.number(), data.number()];
                let turn = data.number();
                let flags = [data.flag(), data.flag()];
                let to = data.point(from);
                arc(at, r, turn, flags, to, &mut out);
                at = to;
            }
            kind @ ('c' | 's') => {
                let first = if kind == 'c' {
                    data.point(from)
                } else {
                    mirrored(last_cubic)
                };
                let second = data.point(from);
                at = data.point(from);
                cubic = Some(second);
                out.push(Command::Cubic(single(first), single(second), single(at)));
            }
            kind @ ('q' | 't') => {
                let handle = if kind == 'q' {
                    data.point(from)
                } else {
                    mirrored(last_quad)
                };
                at = data.point(from);
                quad = Some(handle);
                out.push(Command::Quad(single(handle), single(at)));
            }
            kind => {
                at = match kind {
                    'h' => [from[0] + data.number(), at[1]],
                    'v' => [at[0], from[1] + data.number()],
                    'l' => data.point(from),
                    _ => panic!("the command {verb}"),
                };
                out.push(Command::Line(single(at)));
            }
        }
    }
}

/// The path of each element of the icon `document`. O(b) for b bytes.
fn elements(document: &str) -> Vec<Vec<Command>> {
    let mut out = Vec::new();
    let (_, body) = document.split_once("<svg").unwrap();
    for element in body.split('<').skip(1).filter(|e| !e.starts_with('/')) {
        let attribute = |name: &str| {
            let (_, value) = element.split_once(&format!(" {name}=\""))?;
            Some(value.split_once('"').unwrap().0)
        };
        let value = |name| attribute(name).map_or(0.0, |value| value.parse::<f64>().unwrap());
        let ellipse = |x: f64, y: f64, rx: f64, ry: f64| {
            let (left, right) = (x - rx, x + rx);
            format!("M{right} {y}A{rx} {ry} 0 0 1 {left} {y}A{rx} {ry} 0 0 1 {right} {y}Z")
        };
        let data = match element.split_whitespace().next().unwrap() {
            "path" => attribute("d").unwrap().to_string(),
            "circle" => ellipse(value("cx"), value("cy"), value("r"), value("r")),
            "ellipse" => ellipse(value("cx"), value("cy"), value("rx"), value("ry")),
            "line" => ["x1", "y1", "x2", "y2"]
                .map(|name| format!("{} ", value(name)))
                .concat(),
            "polyline" => attribute("points").unwrap().to_string(),
            "rect" => {
                let [x, y, w, h] = ["x", "y", "width", "height"].map(value);
                // Either radius stands for an absent one.
                let radius = |name, other| {
                    let own = attribute(name).or(attribute(other));
                    own.map_or(0.0, |value| value.parse::<f64>().unwrap())
                };
                let rx = radius("rx", "ry").min(w / 2.0);
                let ry = radius("ry", "rx").min(h / 2.0);
                let corner = |x, y| {
                    if rx > 0.0 && ry > 0.0 {
                        format!("a{rx} {ry} 0 0 1 {x} {y}")
                    } else {
                        String::new()
                    }
                };
                format!(
                    "M{} {y}h{}{}v{}{}h{}{}v{}{}z",
                    x + rx,
                    w - 2.0 * rx,
                    corner(rx, ry),
                    h - 2.0 * ry,
                    corner(-rx, ry),
                    2.0 * rx - w,
                    corner(-rx, -ry),
                    2.0 * ry - h,
                    corner(rx, -ry)
                )
            }
            other => panic!("the element {other}"),
        };
        out.push(path(&data));
    }
    out
}

/// The lines of `commands` scaled by `scale`, each curve cut finely enough
/// to stay within 1/100 px of it. O(c × √l) for c commands of up to l px.
fn lines(commands: &[Command], scale: f64) -> Vec<[Point; 2]> {
    let mut out = Vec::new();
    let place = |p: [f32; 2]| p.map(|v| f64::from(v) * scale);
    let (mut at, mut start) = ([0.0; 2], [0.0; 2]);
    let mut curve = |from: Point, handles: &[Point]| {
        let hull = [&[from], handles].concat();
        let sides = hull
            .windows(2)
            .map(|p| (p[0][0] - p[1][0]).hypot(p[0][1] - p[1][1]));
        // A straight line needs no cut.
        let cuts = if handles.len() > 1 { 5.0 } else { 0.0 };
        let steps = (cuts * sides.sum::<f64>().sqrt()).ceil().max(1.0);
        let mut last = from;
        for step in 1..=steps as usize {
            let t = step as f64 / steps;
            let mut points = hull.clone();
            while points.len() > 1 {
                points = points.windows(2).map(|p| along(p[0], p[1], t)).collect();
            }
            out.push([last, points[0]]);
            last = points[0];
        }
        last
    };
    for &command in commands {
        at = match command {
            Command::Move(p) => {
                start = place(p);
                start
            }
            Command::Line(p) => curve(at, &[place(p)]),
            Command::Quad(a, p) => curve(at, &[place(a), place(p)]),
            Command::Cubic(a, b, p) => curve(at, &[place(a), place(b), place(p)]),
            Command::Close => curve(at, &[start]),
        };
    }
    out
}

/// The least and greatest x at height `y` within `r` of the line `from` to
/// `to`: the span of the discs about its ends and of the band between them.
/// O(1).
fn span([from, to]: [Point; 2], r: f64, y: f64) -> Option<[f64; 2]> {
    let mut span: Option<[f64; 2]> = None;
    let mut cover = |x0: f64, x1: f64| {
        if x0 <= x1 {
            let [low, high] = span.unwrap_or([x0, x1]);
            span = Some([low.min(x0), high.max(x1)]);
        }
    };
    for [x, centre] in [from, to] {
        let half = r * r - (y - centre) * (y - centre);
        if half >= 0.0 {
            cover(x - half.sqrt(), x + half.sqrt());
        }
    }
    let [dx, dy] = [to[0] - from[0], to[1] - from[1]];
    let length = dx.hypot(dy);
    if length > 0.0 {
        // Where low ≤ slope × (x − from) + rest ≤ high.
        let within = |slope: f64, rest: f64, low: f64, high: f64| {
            if slope == 0.0 {
                let all = low <= rest && rest <= high;
                return if all {
                    [f64::MIN, f64::MAX]
                } else {
                    [1.0, 0.0]
                };
            }
            let ends = [(low - rest) / slope, (high - rest) / slope];
            [ends[0].min(ends[1]), ends[0].max(ends[1])]
        };
        let (dx, dy, up) = (dx / length, dy / length, y - from[1]);
        let across = within(-dy, dx * up, -r, r);
        let beside = within(dx, dy * up, 0.0, length);
        let [low, high] = [across[0].max(beside[0]), across[1].min(beside[1])];
        cover(from[0] + low, from[0] + high);
    }
    span
}

/// The part of each pixel that a round pen `width` px wide covers along
/// `lines`, in a square of `side` px from (−[`MARGIN`], −[`MARGIN`]): exact
/// along each of [`HEIGHTS`] heights in a row. O(h × (l log l + s)) for l
/// lines, h heights that each crosses, and s pixels a row.
fn swept(lines: &[[Point; 2]], width: f64, side: usize) -> Vec<f64> {
    let r = width / 2.0;
    let offset = f64::from(MARGIN);
    let height = |index: usize| (index as f64 + 0.5) / HEIGHTS as f64 - offset;
    let mut spans: Vec<Vec<[f64; 2]>> = vec![Vec::new(); side * HEIGHTS];
    for line in lines {
        let ends = [line[0][1], line[1][1]];
        let at = |y: f64| ((y + offset) * HEIGHTS as f64).max(0.0) as usize;
        let last = at(ends[0].max(ends[1]) + r).min(spans.len() - 1);
        let first = at(ends[0].min(ends[1]) - r);
        for (index, spans) in (first..).zip(&mut spans[first..=last]) {
            spans.extend(span(*line, r, height(index)));
        }
    }
    let mut area = vec![0.0; side * side];
    for (index, spans) in spans.iter_mut().enumerate() {
        spans.sort_by(|a, b| a[0].total_cmp(&b[0]));
        let row = &mut area[index / HEIGHTS * side..][..side];
        let mut reached = 0.0f64;
        for [x0, x1] in spans.iter().map(|span| span.map(|x| x + offset)) {
            let (x0, x1) = (x0.max(reached), x1.min(side as f64));
            if x0 >= x1 {
                continue;
            }
            for (pixel, area) in (x0 as usize..).zip(&mut row[x0 as usize..x1.ceil() as usize]) {
                let covered = x1.min(pixel as f64 + 1.0) - x0.max(pixel as f64);
                *area += covered / HEIGHTS as f64;
            }
            reached = x1;
        }
    }
    area
}

/// The greatest difference between `area`, of each pixel of a square of
/// `side` px as [`swept`] gives it, and `drawn`, of each pixel of `raster`,
/// and its place. O(s²) for s px a side.
fn differ(area: &[f64], side: usize, raster: Raster, drawn: &[f64]) -> (f64, [i32; 2]) {
    let mut worst = (0.0, [0; 2]);
    for (index, area) in area.iter().enumerate() {
        let at = [index % side, index / side].map(|v| v as i32 - MARGIN);
        let (x, y) = (at[0] - raster.x, at[1] - raster.y);
        let inside =
            (0..raster.width as i32).contains(&x) && (0..raster.height as i32).contains(&y);
        let drawn = if inside {
            drawn[y as usize * raster.width as usize + x as usize]
        } else {
            0.0
        };
        let difference = (area - drawn).abs();
        if difference > worst.0 {
            worst = (difference, at);
        }
    }
    worst
}

/// The lines of an outline's curves, nearer than a 1.024th of a pixel to them. O(c + l)
/// for c curves and l lines.
fn outline(trace: &Trace) -> Vec<[[f64; 2]; 2]> {
    let mut lines = Vec::new();
    for eight in trace.eights() {
        for lane in 0..8 {
            let points = eight.cubic(lane).map(|p| p.map(f64::from));
            let bend = |[a, b, c]: [[f64; 2]; 3]| {
                (a[0] - 2.0 * b[0] + c[0]).hypot(a[1] - 2.0 * b[1] + c[1])
            };
            let [a, b, c, e] = points;
            let bend = bend([a, b, c]).max(bend([b, c, e]));
            let count = (768.0 * bend).sqrt().ceil().max(1.0);
            let at = |i: f64| {
                let (t, s) = (i / count, 1.0 - i / count);
                let shares = [s * s * s, 3.0 * s * s * t, 3.0 * s * t * t, t * t * t];
                [0, 1].map(|axis| (0..4).map(|k| shares[k] * points[k][axis]).sum())
            };
            let mut from = a;
            for i in 1..=count as usize {
                let to = if i as f64 == count { e } else { at(i as f64) };
                lines.push([from, to]);
                from = to;
            }
        }
    }
    lines
}

/// What the drawings of an icon came to.
#[derive(Default)]
struct Drawn {
    strokes: usize,
    pictures: usize,
    worst: [f64; 3],
    failed: Vec<String>,
}

/// Every drawing of the icon at `path`. O(s × w × (as for [`stroke::stroke`]
/// and [`swept`])) for s sizes and w widths.
fn icon(path: &Path) -> Drawn {
    let mut out = Drawn::default();
    let name = path.file_stem().unwrap().to_string_lossy();
    let document = fs::read_to_string(path).unwrap();
    let elements = elements(&document);
    let whole = elements.concat();
    // Each size and width in 1/48 px, with whether the width is absolute.
    let mut strokes = BTreeSet::new();
    for size in SIZES {
        for scale in SCALES {
            for width in WIDTHS {
                let device = size * scale;
                strokes.insert([device, width * device / GRID, 0.0].map(|v| (v * 48.0) as u32));
                strokes.insert([device, width * scale, 1.0].map(|v| (v * 48.0) as u32));
            }
        }
    }
    let (mut trace, mut shape) = (Trace::default(), Shape::default());
    let mut drawer = Drawer::default();
    for [device, width, absolute] in strokes {
        let [device, width] = [device, width].map(|v| f64::from(v) / 48.0);
        let (scale, absolute) = (device / GRID, absolute != 0);
        let style = StrokeStyle {
            width: if absolute { width } else { width / scale } as f32,
            cap: Cap::Round,
            join: Join::Round,
            non_scaling: absolute,
            ..StrokeStyle::default()
        };

        let (transform, room) = ([scale, 0.0, 0.0, scale, 0.0, 0.0], Room::ALL);
        stroke::stroke(&whole, &style, &transform, [1.0; 2], &room, &mut trace).unwrap();
        let covered = outline(&trace);
        assert!(shape.set_pixels(&mut trace, FillRule::NonZero, room.bytes));
        let raster = shape.pixels();
        let Raster {
            width: columns,
            height: rows,
            ..
        } = raster;
        let mut coverage = vec![0; columns as usize * rows as usize];
        drawer.fill(
            Kernel::chosen(),
            &shape,
            &raster,
            &mut coverage,
            columns as usize,
        );
        let corner = [raster.x, raster.y].map(f64::from);
        let moved = |end: [f64; 2]| [end[0] - corner[0], end[1] - corner[1]];
        let covered = covered.into_iter().map(|line| line.map(moved));
        let filled = area::filled(covered, columns, rows, FillRule::NonZero);
        let off = filled.iter().zip(&coverage);
        let off = off.map(|(area, &light)| (area - f64::from(light) / 255.0).abs());
        let off = off.fold(0.0, f64::max);
        let side = device as usize + 2 * MARGIN as usize;
        let area = swept(&lines(&whole, scale), width, side);
        let (worst, at) = differ(&area, side, raster, &filled);
        out.worst[0] = out.worst[0].max(worst);
        out.worst[2] = out.worst[2].max(off);
        let mut failures = Vec::new();
        if worst > OUTLINE {
            failures.push(format!("the outline is off by {worst:.3} of pixel {at:?}"));
        }
        if off > RASTER {
            failures.push(format!("a pixel is off by {off:.3} from its outline"));
        }
        out.strokes += 1;
        for failure in failures {
            out.failed.push(format!(
                "{name} at {device} px, its stroke {width:.2} px wide, absolute {absolute}: \
                 {failure}"
            ));
        }
    }
    let document = SvgDocument::parse(document.as_bytes(), &Limits::default()).unwrap();
    for size in SIZES {
        let (scale, side) = (size / GRID, size as usize + 2 * MARGIN as usize);
        let area = Raster {
            x: -MARGIN,
            y: -MARGIN,
            width: side as u32,
            height: side as u32,
        };
        let picture = document
            .render(&[scale, 0.0, 0.0, scale, 0.0, 0.0], area)
            .unwrap();
        let pixels = picture.pixels.chunks_exact(4);
        let alpha: Vec<f64> = pixels.map(|pixel| f64::from(pixel[3]) / 255.0).collect();
        // The part that each element leaves uncovered.
        let mut left = vec![1.0; side * side];
        for element in &elements {
            for (left, covered) in
                left.iter_mut()
                    .zip(swept(&lines(element, scale), 2.0 * scale, side))
            {
                *left *= 1.0 - covered;
            }
        }
        let expected: Vec<f64> = left.iter().map(|left| 1.0 - left).collect();
        let (worst, at) = differ(&expected, side, area, &alpha);
        out.pictures += 1;
        out.worst[1] = out.worst[1].max(worst);
        if worst > PICTURE {
            out.failed.push(format!(
                "{name}'s document at {size} px: pixel {at:?} is off by {worst:.3}"
            ));
        }
    }
    out
}

/// O(the icons').
fn main() -> ExitCode {
    let icons = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/data/lucide/icons");
    let Ok(entries) = fs::read_dir(&icons) else {
        println!("icons: not run: {} is absent", icons.display());
        return ExitCode::SUCCESS;
    };
    let mut files: Vec<PathBuf> = entries.map(|entry| entry.unwrap().path()).collect();
    files.retain(|path| path.extension().is_some_and(|extension| extension == "svg"));
    files.sort();
    let mut all = Drawn::default();
    for own in corpus::share(&files, |path| icon(path)) {
        all.strokes += own.strokes;
        all.pictures += own.pictures;
        all.worst = [0, 1, 2].map(|index| all.worst[index].max(own.worst[index]));
        all.failed.extend(own.failed);
    }
    for failure in all.failed.iter().take(40) {
        println!("FAILED: {failure}");
    }
    println!(
        "icons: {} strokes and {} pictures of {} icons compared, {} failed; the outlines are off \
         by {} of a pixel at most, their rasters by {} from them, and the pictures by {}",
        number(all.strokes),
        number(all.pictures),
        number(files.len()),
        number(all.failed.len()),
        number(format_args!("{:.3}", all.worst[0])),
        number(format_args!("{:.3}", all.worst[2])),
        number(format_args!("{:.3}", all.worst[1]))
    );
    if all.failed.is_empty() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
