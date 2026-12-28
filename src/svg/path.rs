//! Path data and basic shapes as outline commands in user space (SVG 2,
//! "Paths" and "Basic Shapes").
//!
//! [`parse`] reads every path command, relative and absolute, implicit
//! repetitions included; smooth curves reflect the previous segment's last
//! control point; arcs become cubics of at most a quarter of a turn each,
//! after the implementation notes' corrections: an arc to its own start is
//! dropped, one with a zero radius is a line, radii are made positive and
//! scaled up uniformly until the ellipse reaches. The ellipses and rounded
//! corners of basic shapes become such cubics too, and [`Shape::geometry`]
//! halves them where the scale needs it ([`Outline`]). On an error the path
//! keeps the segments before the command that holds it, and a command's
//! parameter sets before an incomplete one, as SVG 2's error handling
//! requires; path data that does not start with a move is empty. A
//! drawing command after a close starts its subpath at the closed one's
//! start, written as an explicit move.

use std::borrow::Cow;
use std::f64::consts::{FRAC_PI_2, PI, SQRT_2};

use super::element::Sides;
use super::render::Room;
use super::units::{Axis, Cursor, Length};
use super::{Error, MAX_COMPILED};
use crate::flatten;
use crate::geometry::{Affine, largest_stretch};
use crate::outline::Command;

/// A shape's geometry as its attributes give it.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Shape {
    /// A `path`, `polyline`, or `polygon`.
    Path(Box<Outline>),
    /// A `rect`: its sides, and `rx` and `ry`.
    Rect(Box<(Sides, [Option<Length>; 2])>),
    /// A `circle`: `cx`, `cy`, and `r`.
    Circle(Box<[Length; 3]>),
    /// An `ellipse`: `cx` and `cy`, and `rx` and `ry`.
    Ellipse(Box<([Length; 2], [Option<Length>; 2])>),
    /// A `line`: `x1`, `y1`, `x2`, and `y2`.
    Line(Box<[Length; 4]>),
}

impl Shape {
    /// The path segments its outline has with its arcs in the fewest cubics,
    /// at most for a basic shape. O(1).
    pub fn segments(&self) -> u64 {
        match self {
            Shape::Path(outline) => outline.segments(0),
            // A move, four lines, four corners, a close.
            Shape::Rect(_) => 10,
            // A move, four quarters, a close.
            Shape::Circle(_) | Shape::Ellipse(_) => 6,
            Shape::Line(_) => 2,
        }
    }

    /// The bytes it keeps outside itself. O(1).
    pub fn bytes(&self) -> usize {
        match self {
            Shape::Path(outline) => size_of_val(&**outline) + outline.bytes(),
            Shape::Rect(values) => size_of_val(&**values),
            Shape::Circle(values) => size_of_val(&**values),
            Shape::Ellipse(values) => size_of_val(&**values),
            Shape::Line(values) => size_of_val(&**values),
        }
    }

    /// Its outline in user space under a viewport of size `viewport`, empty
    /// when it draws nothing. O(1).
    fn outline(&self, viewport: [f64; 2]) -> Cow<'_, Outline> {
        let point =
            |[x, y]: [Length; 2]| [x.resolve(Axis::X, viewport), y.resolve(Axis::Y, viewport)];
        // A radius that is absent or negative is `auto`, the other one's.
        let radii = |[rx, ry]: [Option<Length>; 2]| {
            let rx = rx
                .map(|r| r.resolve(Axis::X, viewport))
                .filter(|&r| r >= 0.0);
            let ry = ry
                .map(|r| r.resolve(Axis::Y, viewport))
                .filter(|&r| r >= 0.0);
            [rx.or(ry).unwrap_or(0.0), ry.or(rx).unwrap_or(0.0)]
        };
        match self {
            Shape::Path(outline) => Cow::Borrowed(&**outline),
            Shape::Rect(rect) => {
                let (sides, corner) = &**rect;
                let [x, y, width, height] = sides.map(|side| side.unwrap_or(Length::ZERO));
                let ([x, y], [w, h]) = (point([x, y]), point([width, height]));
                if !(w > 0.0 && h > 0.0) {
                    return Cow::default();
                }
                let [rx, ry] = radii(*corner);
                Cow::Owned(self::rect(x, y, w, h, rx.min(w / 2.0), ry.min(h / 2.0)))
            }
            Shape::Circle(circle) => {
                let [cx, cy, r] = **circle;
                let ([cx, cy], r) = (point([cx, cy]), r.resolve(Axis::Other, viewport));
                Cow::Owned(ellipse(cx, cy, r, r))
            }
            Shape::Ellipse(shape) => {
                let ([cx, cy], [rx, ry]) = (point(shape.0), radii(shape.1));
                Cow::Owned(ellipse(cx, cy, rx, ry))
            }
            Shape::Line(line) => {
                let [x1, y1, x2, y2] = **line;
                Cow::Owned(polyline([point([x1, y1]), point([x2, y2])], false))
            }
        }
    }

    /// The commands of its outline in user space under a viewport of size
    /// `viewport`, empty when it draws nothing, its arcs' cubics as close to
    /// them as [`ARC_TOLERANCE`] asks under `transform`. `room` counts its
    /// segments first, with its arcs in the fewest cubics. O(s) for s segments
    /// when it halves such cubics, else O(1).
    pub fn geometry(
        &self,
        viewport: [f64; 2],
        transform: &Affine,
        room: &mut Room,
    ) -> Result<Cow<'_, [Command]>, Error> {
        let outline = self.outline(viewport);
        let halvings = outline.halvings(transform);
        room.segments(outline.segments(0))?;
        Ok(match outline {
            _ if halvings > 0 => Cow::Owned(outline.cut(halvings)),
            Cow::Borrowed(outline) => Cow::Borrowed(&outline.commands),
            Cow::Owned(outline) => Cow::Owned(outline.commands),
        })
    }

    /// The box of its outline in user space under a viewport of size
    /// `viewport`, `None` when it draws nothing. `room` counts its segments
    /// first, with its arcs in the fewest cubics. O(c) for its c commands.
    pub fn bounds(&self, viewport: [f64; 2], room: &mut Room) -> Result<Option<[f64; 4]>, Error> {
        let outline = self.outline(viewport);
        room.segments(outline.segments(0))?;
        // The quarters of a basic shape end at its extremes. An arc of a path
        // may have one inside a cubic, which at a sixteenth of a turn strays
        // from the arc by about as little as `f32` points round.
        let cut = outline.finest().min(2);
        let commands = match self {
            Shape::Path(_) if !outline.arcs.is_empty() && cut > 0 => &outline.cut(cut),
            _ => &outline.commands,
        };
        Ok(bounds(commands, |p| p))
    }
}

/// How much longer than a shape's arcs their cubics may run in all, in
/// pixels, which moves a dash along them. None then lies farther than half of
/// that from its arc.
const ARC_TOLERANCE: f64 = flatten::TOLERANCE / 2.0;

/// An outline whose elliptical arcs are cubics of at most a quarter of a turn
/// each, which halve where a scale needs them closer to the arcs.
///
/// A cubic of an arc that spans the angle θ has its control points
/// 4/3 × tan(θ/4) of the radius along the arc's directions at its ends. With
/// t = tan²(θ/4) it lies within 2/27 × t³ / (1 + t)² of the ellipse's larger
/// radius of the arc, 2,7 × 10⁻⁴ for a quarter of a turn, outside it. It runs
/// longer by at most twice that, reached about the tip of the thinnest
/// ellipse. Halves of it lie closer, and run longer together, by a 64th.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Outline {
    pub commands: Vec<Command>,
    /// The cubics of arcs: the index of each, and its t.
    arcs: Vec<(u32, f32)>,
    /// How much longer than the arcs they run in all, at most.
    excess: f64,
}

impl Outline {
    /// The bytes it keeps outside itself. O(1).
    pub fn bytes(&self) -> usize {
        size_of_val(&*self.commands) + size_of_val(&*self.arcs)
    }

    /// Gives back the room it does not use. O(c) for its c commands.
    pub fn shrink(&mut self) {
        self.commands.shrink_to_fit();
        self.arcs.shrink_to_fit();
    }

    /// The segments it has with each cubic of an arc halved `halvings` times.
    /// O(1).
    fn segments(&self, halvings: u32) -> u64 {
        (self.commands.len() + self.arcs.len() * ((1 << halvings) - 1)) as u64
    }

    /// The most often that the cubics of its arcs may halve: three times, to a
    /// thirty-second of a turn each, where they are as close as `f32` points
    /// come, or as often as its commands then take at most [`MAX_COMPILED`]
    /// bytes. O(1).
    fn finest(&self) -> u32 {
        let fits = |&h: &u32| self.segments(h) <= (MAX_COMPILED / size_of::<Command>()) as u64;
        (1..=3).rev().find(fits).unwrap_or(0)
    }

    /// How often the cubics of its arcs halve to run at most
    /// [`ARC_TOLERANCE`] longer under `transform`, at most [`Self::finest`].
    /// O(1).
    fn halvings(&self, transform: &Affine) -> u32 {
        if self.arcs.is_empty() {
            return 0;
        }
        let (mut excess, mut halvings, finest) =
            (self.excess * largest_stretch(transform), 0, self.finest());
        while excess > ARC_TOLERANCE && halvings < finest {
            excess /= 64.0;
            halvings += 1;
        }
        halvings
    }

    /// Its commands, each cubic of an arc halved `halvings` times. O(s) for
    /// the s segments that makes.
    fn cut(&self, halvings: u32) -> Vec<Command> {
        let mut out = Vec::with_capacity(self.segments(halvings) as usize);
        let mut rest = 0;
        for &(at, t) in &self.arcs {
            let at = at as usize;
            out.extend_from_slice(&self.commands[rest..at]);
            rest = at + 1;
            if let Some(
                Command::Move(p) | Command::Line(p) | Command::Quad(_, p) | Command::Cubic(_, _, p),
            ) = out.last().copied()
                && let Command::Cubic(c0, c1, q) = self.commands[at]
            {
                let cubic = [p, c0, c1, q].map(|p| p.map(f64::from));
                halve(&mut out, cubic, t.into(), halvings);
            }
        }
        out.extend_from_slice(&self.commands[rest..]);
        out
    }
}

/// Appends the cubic of an arc of t = tan²(θ/4), for the angle θ it spans,
/// halved `halvings` times: the cubic's middle lies on the arc, whose
/// direction there is the chord's. O(2ʰ) for h halvings.
fn halve(out: &mut Vec<Command>, [p, c0, c1, q]: [[f64; 2]; 4], t: f64, halvings: u32) {
    if halvings == 0 {
        out.push(Command::Cubic(point(c0), point(c1), point(q)));
        return;
    }
    // tan(θ/8) / tan(θ/4), which the controls at the ends shorten by, and
    // the length of those at the middle in chords.
    let near = 1.0 / (1.0 + (1.0 + t).sqrt());
    let along = near * (1.0 + t) / 3.0;
    let middle = [0, 1].map(|i| (p[i] + 3.0 * (c0[i] + c1[i]) + q[i]) / 8.0);
    let first = [0, 1].map(|i| p[i] + near * (c0[i] - p[i]));
    let before = [0, 1].map(|i| middle[i] - along * (q[i] - p[i]));
    let after = [0, 1].map(|i| middle[i] + along * (q[i] - p[i]));
    let last = [0, 1].map(|i| q[i] + near * (c1[i] - q[i]));
    let t = t * near * near;
    halve(out, [p, first, before, middle], t, halvings - 1);
    halve(out, [middle, after, last, q], t, halvings - 1);
}

/// An outline as it is written, from points in `f64`.
#[derive(Default)]
struct Writer {
    out: Outline,
    /// Whether the last command closed a subpath.
    closed: bool,
}

/// `v` as the nearest finite `f32`: 0 × ∞, which a transform may come to,
/// is no number. O(1).
pub(super) fn finite(v: f64) -> f32 {
    v.clamp(f32::MIN.into(), f32::MAX.into()) as f32
}

fn point(p: [f64; 2]) -> [f32; 2] {
    p.map(finite)
}

impl Writer {
    fn move_to(&mut self, p: [f64; 2]) {
        self.out.commands.push(Command::Move(point(p)));
        self.closed = false;
    }

    /// Reopens the subpath at `start` when the last command closed it.
    fn reopen(&mut self, start: [f64; 2]) {
        if self.closed {
            self.move_to(start);
        }
    }

    fn line(&mut self, p: [f64; 2]) {
        self.out.commands.push(Command::Line(point(p)));
    }

    fn quad(&mut self, c: [f64; 2], p: [f64; 2]) {
        self.out.commands.push(Command::Quad(point(c), point(p)));
    }

    fn cubic(&mut self, c0: [f64; 2], c1: [f64; 2], p: [f64; 2]) {
        self.out
            .commands
            .push(Command::Cubic(point(c0), point(c1), point(p)));
    }

    fn close(&mut self) {
        self.out.commands.push(Command::Close);
        self.closed = true;
    }

    /// The elliptical arc from `from` to `to`, as cubics, after SVG 2's
    /// out-of-range corrections and the endpoint-to-centre conversion of
    /// its implementation notes. O(1): at most four cubics.
    #[allow(clippy::too_many_arguments)]
    fn arc(
        &mut self,
        from: [f64; 2],
        rx: f64,
        ry: f64,
        angle: f64,
        large: bool,
        sweep: bool,
        to: [f64; 2],
    ) {
        if from == to {
            return;
        }
        let (mut rx, mut ry) = (rx.abs(), ry.abs());
        if rx == 0.0 || ry == 0.0 {
            self.line(to);
            return;
        }
        let (sin, cos) = angle.to_radians().sin_cos();
        let (dx, dy) = ((from[0] - to[0]) / 2.0, (from[1] - to[1]) / 2.0);
        let x1 = cos * dx + sin * dy;
        let y1 = -sin * dx + cos * dy;
        let lambda = (x1 * x1) / (rx * rx) + (y1 * y1) / (ry * ry);
        if lambda > 1.0 {
            let s = lambda.sqrt();
            rx *= s;
            ry *= s;
        }
        let (rx2, ry2) = (rx * rx, ry * ry);
        let numerator = rx2 * ry2 - rx2 * y1 * y1 - ry2 * x1 * x1;
        let denominator = rx2 * y1 * y1 + ry2 * x1 * x1;
        let mut coefficient = if denominator > 0.0 {
            (numerator / denominator).max(0.0).sqrt()
        } else {
            0.0
        };
        if large == sweep {
            coefficient = -coefficient;
        }
        let cx1 = coefficient * rx * y1 / ry;
        let cy1 = -coefficient * ry * x1 / rx;
        let cx = cos * cx1 - sin * cy1 + (from[0] + to[0]) / 2.0;
        let cy = sin * cx1 + cos * cy1 + (from[1] + to[1]) / 2.0;
        let (ux, uy) = ((x1 - cx1) / rx, (y1 - cy1) / ry);
        let (vx, vy) = ((-x1 - cx1) / rx, (-y1 - cy1) / ry);
        let start = [ux, uy].map(|u| u / ux.hypot(uy));
        let mut delta = (ux * vy - uy * vx).atan2(ux * vx + uy * vy);
        if !sweep && delta > 0.0 {
            delta -= 2.0 * PI;
        } else if sweep && delta < 0.0 {
            delta += 2.0 * PI;
        }
        if ![start[0], start[1], delta, cx, cy]
            .iter()
            .all(|v| v.is_finite())
        {
            self.line(to);
            return;
        }
        // A quarter of a turn a cubic, past which rounding may take it.
        let pieces = (delta.abs() / FRAC_PI_2 - 1e-9).ceil().max(1.0);
        let map = |x: f64, y: f64| {
            [
                cx + rx * cos * x - ry * sin * y,
                cy + rx * sin * x + ry * cos * y,
            ]
        };
        // The tangent of a quarter of a piece's angle, and the angle itself,
        // from its half.
        let (s, c) = (delta / pieces / 2.0).sin_cos();
        let tan = s / (1.0 + c);
        let k = 4.0 / 3.0 * tan;
        let (s, c) = (2.0 * s * c, 1.0 - 2.0 * s * s);
        let [mut x, mut y] = start;
        for left in (0..pieces as u32).rev() {
            let control0 = map(x - k * y, y + k * x);
            (x, y) = (c * x - s * y, c * y + s * x);
            let control1 = map(x + k * y, y - k * x);
            let end = if left == 0 { to } else { map(x, y) };
            self.arc_cubic([control0, control1, end], tan * tan, rx.max(ry));
        }
    }

    /// The cubic of an arc of an ellipse of larger radius `radius` through
    /// `points`, with t = tan²(θ/4) for the angle θ it spans. O(1).
    fn arc_cubic(&mut self, [c0, c1, p]: [[f64; 2]; 3], t: f64, radius: f64) {
        self.out
            .arcs
            .push((self.out.commands.len() as u32, t as f32));
        self.out.excess += 4.0 / 27.0 * t.powi(3) / (1.0 + t).powi(2) * radius;
        self.cubic(c0, c1, p);
    }

    /// The quarter of an axis-aligned ellipse from `from` to `to`, whose
    /// tangents there meet at `corner`. O(1).
    fn quarter(&mut self, from: [f64; 2], corner: [f64; 2], to: [f64; 2]) {
        let tan = SQRT_2 - 1.0;
        let control = |p: [f64; 2]| [0, 1].map(|i| p[i] + 4.0 / 3.0 * tan * (corner[i] - p[i]));
        let radius = (to[0] - from[0]).abs().max((to[1] - from[1]).abs());
        self.arc_cubic([control(from), control(to), to], tan * tan, radius);
    }
}

/// Reads one arc flag: `0` or `1`, which needs no separator after it.
/// O(1).
fn flag(cursor: &mut Cursor) -> Option<bool> {
    let value = match cursor.peek()? {
        b'0' => false,
        b'1' => true,
        _ => return None,
    };
    cursor.pos += 1;
    cursor.skip_comma();
    Some(value)
}

/// Reads two numbers. O(l).
fn pair(cursor: &mut Cursor) -> Option<[f64; 2]> {
    let x = cursor.number()?;
    cursor.skip_comma();
    let y = cursor.number()?;
    cursor.skip_comma();
    Some([x, y])
}

/// The commands of path data `d`, up to its first error or until they are
/// more than `most`. O(l) for l bytes read.
pub(super) fn parse(d: &str, most: usize) -> Outline {
    let mut cursor = Cursor::new(d);
    let mut writer = Writer::default();
    let mut current = [0.0, 0.0];
    let mut start = [0.0, 0.0];
    // The last control point of the previous segment if it was a cubic or
    // a quadratic, for smooth curves.
    let mut last_cubic: Option<[f64; 2]> = None;
    let mut last_quad: Option<[f64; 2]> = None;
    let mut command: Option<u8> = None;
    while writer.out.commands.len() <= most {
        cursor.skip_space();
        let Some(byte) = cursor.peek() else {
            break;
        };
        if byte.is_ascii_alphabetic() {
            cursor.pos += 1;
            cursor.skip_space();
            command = Some(byte);
        } else if command.is_none() || matches!(command, Some(b'Z' | b'z')) {
            break;
        }
        let Some(c) = command else {
            break;
        };
        if writer.out.commands.is_empty() && !matches!(c, b'M' | b'm') {
            break;
        }
        let relative = c.is_ascii_lowercase();
        let base = if relative { current } else { [0.0, 0.0] };
        let pair = |cursor: &mut Cursor| pair(cursor).map(|[x, y]| [base[0] + x, base[1] + y]);
        let single = |cursor: &mut Cursor| -> Option<f64> {
            let v = cursor.number()?;
            cursor.skip_comma();
            Some(v)
        };
        let ok = match c.to_ascii_uppercase() {
            b'M' => match pair(&mut cursor) {
                Some(p) => {
                    writer.move_to(p);
                    current = p;
                    start = p;
                    // Later pairs are lines.
                    command = Some(if relative { b'l' } else { b'L' });
                    last_cubic = None;
                    last_quad = None;
                    true
                }
                None => false,
            },
            b'Z' => {
                if !writer.closed {
                    writer.close();
                }
                current = start;
                last_cubic = None;
                last_quad = None;
                true
            }
            b'L' => match pair(&mut cursor) {
                Some(p) => {
                    writer.reopen(start);
                    writer.line(p);
                    current = p;
                    last_cubic = None;
                    last_quad = None;
                    true
                }
                None => false,
            },
            b'H' => match single(&mut cursor) {
                Some(x) => {
                    let p = [x + if relative { current[0] } else { 0.0 }, current[1]];
                    writer.reopen(start);
                    writer.line(p);
                    current = p;
                    last_cubic = None;
                    last_quad = None;
                    true
                }
                None => false,
            },
            b'V' => match single(&mut cursor) {
                Some(y) => {
                    let p = [current[0], y + if relative { current[1] } else { 0.0 }];
                    writer.reopen(start);
                    writer.line(p);
                    current = p;
                    last_cubic = None;
                    last_quad = None;
                    true
                }
                None => false,
            },
            b'C' => match (pair(&mut cursor), pair(&mut cursor), pair(&mut cursor)) {
                (Some(c0), Some(c1), Some(p)) => {
                    writer.reopen(start);
                    writer.cubic(c0, c1, p);
                    current = p;
                    last_cubic = Some(c1);
                    last_quad = None;
                    true
                }
                _ => false,
            },
            b'S' => match (pair(&mut cursor), pair(&mut cursor)) {
                (Some(c1), Some(p)) => {
                    let c0 = match last_cubic {
                        Some(c) => [2.0 * current[0] - c[0], 2.0 * current[1] - c[1]],
                        None => current,
                    };
                    writer.reopen(start);
                    writer.cubic(c0, c1, p);
                    current = p;
                    last_cubic = Some(c1);
                    last_quad = None;
                    true
                }
                _ => false,
            },
            b'Q' => match (pair(&mut cursor), pair(&mut cursor)) {
                (Some(q), Some(p)) => {
                    writer.reopen(start);
                    writer.quad(q, p);
                    current = p;
                    last_quad = Some(q);
                    last_cubic = None;
                    true
                }
                _ => false,
            },
            b'T' => match pair(&mut cursor) {
                Some(p) => {
                    let q = match last_quad {
                        Some(q) => [2.0 * current[0] - q[0], 2.0 * current[1] - q[1]],
                        None => current,
                    };
                    writer.reopen(start);
                    writer.quad(q, p);
                    current = p;
                    last_quad = Some(q);
                    last_cubic = None;
                    true
                }
                None => false,
            },
            b'A' => {
                let arc = (|| {
                    let rx = single(&mut cursor)?;
                    let ry = single(&mut cursor)?;
                    let angle = single(&mut cursor)?;
                    let large = flag(&mut cursor)?;
                    let sweep = flag(&mut cursor)?;
                    let p = pair(&mut cursor)?;
                    Some((rx, ry, angle, large, sweep, p))
                })();
                match arc {
                    Some((rx, ry, angle, large, sweep, p)) => {
                        writer.reopen(start);
                        writer.arc(current, rx, ry, angle, large, sweep, p);
                        current = p;
                        last_cubic = None;
                        last_quad = None;
                        true
                    }
                    None => false,
                }
            }
            _ => false,
        };
        if !ok {
            break;
        }
        if matches!(c, b'Z' | b'z') {
            cursor.skip_space();
        }
    }
    writer.out
}

/// A rectangle with corner radii `rx` and `ry`, already clamped to half
/// its sides, as SVG 2's equivalent path: clockwise from (x + rx, y).
/// O(1).
pub(super) fn rect(x: f64, y: f64, w: f64, h: f64, rx: f64, ry: f64) -> Outline {
    let mut writer = Writer::default();
    let (right, bottom) = (x + w, y + h);
    if rx <= 0.0 || ry <= 0.0 {
        writer.move_to([x, y]);
        writer.line([right, y]);
        writer.line([right, bottom]);
        writer.line([x, bottom]);
        writer.close();
        return writer.out;
    }
    let (x0, x1, y0, y1) = (x + rx, right - rx, y + ry, bottom - ry);
    writer.move_to([x0, y]);
    if x1 > x0 {
        writer.line([x1, y]);
    }
    writer.quarter([x1, y], [right, y], [right, y0]);
    if y1 > y0 {
        writer.line([right, y1]);
    }
    writer.quarter([right, y1], [right, bottom], [x1, bottom]);
    if x1 > x0 {
        writer.line([x0, bottom]);
    }
    writer.quarter([x0, bottom], [x, bottom], [x, y1]);
    if y1 > y0 {
        writer.line([x, y0]);
    }
    writer.quarter([x, y0], [x, y], [x0, y]);
    writer.close();
    writer.out
}

/// An ellipse as SVG 2's equivalent path: from (cx + rx, cy) through
/// (cx, cy + ry), four quarter arcs; nothing without both radii. O(1).
pub(super) fn ellipse(cx: f64, cy: f64, rx: f64, ry: f64) -> Outline {
    let mut writer = Writer::default();
    if !(rx > 0.0 && ry > 0.0) {
        return writer.out;
    }
    let (left, right, top, bottom) = (cx - rx, cx + rx, cy - ry, cy + ry);
    writer.move_to([right, cy]);
    writer.quarter([right, cy], [right, bottom], [cx, bottom]);
    writer.quarter([cx, bottom], [left, bottom], [left, cy]);
    writer.quarter([left, cy], [left, top], [cx, top]);
    writer.quarter([cx, top], [right, top], [right, cy]);
    writer.close();
    writer.out
}

/// Lines through `points`, closed for a polygon; fewer than two points draw
/// nothing. O(n) for n points.
pub(super) fn polyline(points: impl IntoIterator<Item = [f64; 2]>, closed: bool) -> Outline {
    let mut writer = Writer::default();
    for p in points {
        if writer.out.commands.is_empty() {
            writer.move_to(p);
        } else {
            writer.line(p);
        }
    }
    if writer.out.commands.len() < 2 {
        return Outline::default();
    }
    if closed {
        writer.close();
    }
    writer.out
}

/// The points of a `points` attribute up to its first error, an odd last
/// number dropped. O(l) for all.
pub(super) fn points(text: &str) -> impl Iterator<Item = [f64; 2]> {
    let mut cursor = Cursor::new(text);
    cursor.skip_space();
    std::iter::from_fn(move || pair(&mut cursor))
}

/// The tight bounding box `[x0, y0, x1, y1]` of `commands` mapped by
/// `map`, curves by their extremes, `None` without points. A transform
/// that is affine maps curves to curves, so the box is exact. O(c) for c
/// commands.
pub(super) fn bounds(commands: &[Command], map: impl Fn([f64; 2]) -> [f64; 2]) -> Option<[f64; 4]> {
    fn hold(b: &mut [f64; 4], p: [f64; 2]) {
        for axis in 0..2 {
            b[axis] = b[axis].min(p[axis]);
            b[axis + 2] = b[axis + 2].max(p[axis]);
        }
    }
    // A curve lies among its points, so along an axis on which the box holds
    // them all it has no extreme outside.
    let outside = |b: &[f64; 4], axis, c: [f64; 2]| c[axis] < b[axis] || c[axis] > b[axis + 2];
    let f = |p: [f32; 2]| map([f64::from(p[0]), f64::from(p[1])]);
    let mut b = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
    let mut current = [0.0, 0.0];
    let mut start = [0.0, 0.0];
    for command in commands {
        let from = current;
        match *command {
            Command::Move(p) => {
                current = f(p);
                start = current;
                hold(&mut b, current);
            }
            Command::Line(p) => {
                current = f(p);
                hold(&mut b, current);
            }
            Command::Quad(c, p) => {
                let c = f(c);
                current = f(p);
                hold(&mut b, current);
                for axis in 0..2 {
                    if outside(&b, axis, c) {
                        // B'(t) = 0 at t = (p0 − c) / (p0 − 2c + p1).
                        let d = from[axis] - 2.0 * c[axis] + current[axis];
                        let t = (from[axis] - c[axis]) / d;
                        if t > 0.0 && t < 1.0 {
                            hold(&mut b, quad_at(from, c, current, t));
                        }
                    }
                }
            }
            Command::Cubic(c0, c1, p) => {
                let (c0, c1) = (f(c0), f(c1));
                current = f(p);
                hold(&mut b, current);
                for axis in 0..2 {
                    if outside(&b, axis, c0) || outside(&b, axis, c1) {
                        for t in cubic_extremes(from[axis], c0[axis], c1[axis], current[axis]) {
                            hold(&mut b, cubic_at(from, c0, c1, current, t));
                        }
                    }
                }
            }
            Command::Close => current = start,
        }
    }
    (!commands.is_empty()).then_some(b)
}

fn quad_at(p0: [f64; 2], c: [f64; 2], p1: [f64; 2], t: f64) -> [f64; 2] {
    let u = 1.0 - t;
    std::array::from_fn(|i| u * u * p0[i] + 2.0 * u * t * c[i] + t * t * p1[i])
}

fn cubic_at(p0: [f64; 2], c0: [f64; 2], c1: [f64; 2], p1: [f64; 2], t: f64) -> [f64; 2] {
    let u = 1.0 - t;
    std::array::from_fn(|i| {
        u * u * u * p0[i] + 3.0 * u * u * t * c0[i] + 3.0 * u * t * t * c1[i] + t * t * t * p1[i]
    })
}

/// The parameters in (0, 1) where a cubic's coordinate has a zero
/// derivative. O(1).
fn cubic_extremes(p0: f64, c0: f64, c1: f64, p1: f64) -> impl Iterator<Item = f64> {
    // B'(t) / 3 = a t² + b t + c.
    let a = -p0 + 3.0 * c0 - 3.0 * c1 + p1;
    let b = 2.0 * (p0 - 2.0 * c0 + c1);
    let c = c0 - p0;
    let scale = a.abs().max(b.abs()).max(c.abs());
    // Where there is no root, no number or an infinite one.
    let roots = if a.abs() <= 1e-12 * scale {
        [-c / b, f64::NAN]
    } else {
        let root = (b * b - 4.0 * a * c).sqrt();
        [(-b + root) / (2.0 * a), (-b - root) / (2.0 * a)]
    };
    roots.into_iter().filter(|&t| t > 0.0 && t < 1.0)
}
