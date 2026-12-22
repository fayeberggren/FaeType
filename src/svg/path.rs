//! Path data and basic shapes as outline commands in user space (SVG 2,
//! "Paths" and "Basic Shapes").
//!
//! [`parse`] reads every path command, relative and absolute, implicit
//! repetitions included; smooth curves reflect the previous segment's last
//! control point; arcs become cubics, at most a thirty-second of a turn
//! each ([`ARC_STEP`]), after the implementation notes' corrections: an
//! arc to its own start is dropped, one with a zero radius is a line,
//! radii are made positive and scaled up uniformly until the ellipse
//! reaches. Basic shapes' ellipses and rounded corners become cubics of
//! at most a sixteenth of a turn ([`SHAPE_STEP`]). On an error the path
//! keeps the segments before the command that holds it, and a command's
//! parameter sets before an incomplete one, as SVG 2's error handling
//! requires; path data that does not start with a move is empty. A
//! drawing command after a close starts its subpath at the closed one's
//! start, written as an explicit move.

use std::borrow::Cow;

use super::element::Sides;
use super::units::{Axis, Cursor, Length};
use crate::outline::Command;

/// A shape's geometry as its attributes give it.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Shape {
    /// A `path`, `polyline`, or `polygon`.
    Path(Box<[Command]>),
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
    /// The path segments its outline makes, at most for a basic shape. O(1).
    pub fn segments(&self) -> u64 {
        match self {
            Shape::Path(commands) => commands.len() as u64,
            // A move, four lines, four corners of four cubics, a close.
            Shape::Rect(_) => 22,
            // A move, four quarters of four cubics, a close.
            Shape::Circle(_) | Shape::Ellipse(_) => 18,
            Shape::Line(_) => 2,
        }
    }

    /// The bytes it keeps outside itself. O(1).
    pub fn bytes(&self) -> usize {
        match self {
            Shape::Path(commands) => size_of_val(&**commands),
            Shape::Rect(values) => size_of_val(&**values),
            Shape::Circle(values) => size_of_val(&**values),
            Shape::Ellipse(values) => size_of_val(&**values),
            Shape::Line(values) => size_of_val(&**values),
        }
    }

    /// Its outline in user space under a viewport of size `viewport`, empty
    /// when it draws nothing. O(1).
    pub fn geometry(&self, viewport: [f64; 2]) -> Cow<'_, [Command]> {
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
        let commands = match self {
            Shape::Path(commands) => return Cow::Borrowed(commands),
            Shape::Rect(rect) => {
                let (sides, corner) = &**rect;
                let [x, y, width, height] = sides.map(|side| side.unwrap_or(Length::ZERO));
                let ([x, y], [w, h]) = (point([x, y]), point([width, height]));
                if !(w > 0.0 && h > 0.0) {
                    return Cow::default();
                }
                let [rx, ry] = radii(*corner);
                self::rect(x, y, w, h, rx.min(w / 2.0), ry.min(h / 2.0))
            }
            Shape::Circle(circle) => {
                let [cx, cy, r] = **circle;
                let ([cx, cy], r) = (point([cx, cy]), r.resolve(Axis::Other, viewport));
                ellipse(cx, cy, r, r)
            }
            Shape::Ellipse(shape) => {
                let ([cx, cy], [rx, ry]) = (point(shape.0), radii(shape.1));
                ellipse(cx, cy, rx, ry)
            }
            Shape::Line(line) => {
                let [x1, y1, x2, y2] = **line;
                polyline([point([x1, y1]), point([x2, y2])], false)
            }
        };
        Cow::Owned(commands)
    }
}

/// The most of a turn one cubic of a path's arc spans: a thirty-second.
/// A cubic of an arc has its control points 4/3 × tan(θ/4) of the radius
/// along the arc's directions at its ends, for θ the angle it spans, and
/// lies outside the ellipse; both its distance from it and how much
/// longer it runs fall with θ⁶. At a thirty-second each lies within
/// 1,1 × 10⁻⁹ of the ellipse's larger radius, and the cubics run at most
/// 4,2 × 10⁻⁹ of it longer a turn (a circle's 5,3 × 10⁻¹⁰ of its length),
/// before their points round to f32. So the cubics, and a dash end along
/// an arc placed by their length, stay within the stroker's least
/// tolerance, 2⁻²² of the path's extent, of SVG 2's at every scale:
/// within 0,91 of it for one short arc about the tip of the thinnest
/// ellipse, the worst case, and less for any other; and within 1/16 px
/// for radii up to 1,4 × 10⁷ px, past the 10⁶ px from the origin where f32
/// points round by more than that themselves. The excess lengths add up
/// along a path that winds round many times.
const ARC_STEP: f64 = std::f64::consts::PI / 16.0;

/// The most of a turn one cubic of a basic shape's ellipse or rounded
/// corner spans: a sixteenth. Built as for [`ARC_STEP`], each cubic lies
/// within 6,7 × 10⁻⁸ of the larger radius, and they run at most
/// 2,7 × 10⁻⁷ of it longer a turn, in any space a transform maps them to.
/// A shape spans its ellipse's axes, so its extent there is at least √2
/// times the larger radius: a dash end on it lies within 0,85 of the
/// stroker's least tolerance of SVG 2's at every scale, and within 1/16 px
/// for radii up to 2,2 × 10⁵ px.
const SHAPE_STEP: f64 = std::f64::consts::PI / 8.0;

/// Commands in `f64` before they are written as `f32`.
#[derive(Default)]
struct Writer {
    out: Vec<Command>,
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
        self.out.push(Command::Move(point(p)));
        self.closed = false;
    }

    /// Reopens the subpath at `start` when the last command closed it.
    fn reopen(&mut self, start: [f64; 2]) {
        if self.closed {
            self.move_to(start);
        }
    }

    fn line(&mut self, p: [f64; 2]) {
        self.out.push(Command::Line(point(p)));
    }

    fn quad(&mut self, c: [f64; 2], p: [f64; 2]) {
        self.out.push(Command::Quad(point(c), point(p)));
    }

    fn cubic(&mut self, c0: [f64; 2], c1: [f64; 2], p: [f64; 2]) {
        self.out
            .push(Command::Cubic(point(c0), point(c1), point(p)));
    }

    fn close(&mut self) {
        self.out.push(Command::Close);
        self.closed = true;
    }

    /// The elliptical arc from `from` to `to`, as cubics, after SVG 2's
    /// out-of-range corrections and the endpoint-to-centre conversion of
    /// its implementation notes. O(1): at most 32 cubics.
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
            delta -= 2.0 * std::f64::consts::PI;
        } else if sweep && delta < 0.0 {
            delta += 2.0 * std::f64::consts::PI;
        }
        if ![start[0], start[1], delta, cx, cy]
            .iter()
            .all(|v| v.is_finite())
        {
            self.line(to);
            return;
        }
        self.turn([cx, cy], [rx, ry], (sin, cos), start, delta, ARC_STEP, to);
    }

    /// The arc of the ellipse about `centre` of radii `radii`, its x axis
    /// turned by the angle of sine and cosine `rotation`, from the parameter
    /// of cosine and sine `start` through `delta` radians, at most a turn, to
    /// `to`, as equal cubics of at most `most` radians each. O(1): at most a
    /// turn over `most` cubics.
    #[allow(clippy::too_many_arguments)]
    fn turn(
        &mut self,
        centre: [f64; 2],
        [rx, ry]: [f64; 2],
        (sin, cos): (f64, f64),
        start: [f64; 2],
        delta: f64,
        most: f64,
        to: [f64; 2],
    ) {
        let turn = std::f64::consts::TAU / most;
        let pieces = (delta.abs() / most - 1e-9).ceil().clamp(1.0, turn) as usize;
        let map = |x: f64, y: f64| {
            [
                centre[0] + rx * cos * x - ry * sin * y,
                centre[1] + rx * sin * x + ry * cos * y,
            ]
        };
        // The tangent of a quarter of a piece's angle, and the angle itself,
        // from its half.
        let (s, c) = (delta / pieces as f64 / 2.0).sin_cos();
        let k = 4.0 / 3.0 * s / (1.0 + c);
        let (s, c) = (2.0 * s * c, 1.0 - 2.0 * s * s);
        let [mut x, mut y] = start;
        for index in 0..pieces {
            let control0 = map(x - k * y, y + k * x);
            (x, y) = (c * x - s * y, c * y + s * x);
            let control1 = map(x + k * y, y - k * x);
            let end = if index + 1 == pieces { to } else { map(x, y) };
            self.cubic(control0, control1, end);
        }
    }

    /// The quarter of the axis-aligned ellipse about `centre` of radii
    /// `radii` from the parameter of cosine and sine `start` on, ending at
    /// `to`. O(1).
    fn quarter(&mut self, centre: [f64; 2], radii: [f64; 2], start: [f64; 2], to: [f64; 2]) {
        let quarter = std::f64::consts::FRAC_PI_2;
        self.turn(centre, radii, (0.0, 1.0), start, quarter, SHAPE_STEP, to);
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
pub(super) fn parse(d: &str, most: usize) -> Vec<Command> {
    let mut cursor = Cursor::new(d);
    let mut writer = Writer::default();
    let mut current = [0.0, 0.0];
    let mut start = [0.0, 0.0];
    // The last control point of the previous segment if it was a cubic or
    // a quadratic, for smooth curves.
    let mut last_cubic: Option<[f64; 2]> = None;
    let mut last_quad: Option<[f64; 2]> = None;
    let mut command: Option<u8> = None;
    while writer.out.len() <= most {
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
        if writer.out.is_empty() && !matches!(c, b'M' | b'm') {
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
pub(super) fn rect(x: f64, y: f64, w: f64, h: f64, rx: f64, ry: f64) -> Vec<Command> {
    let mut writer = Writer::default();
    if rx <= 0.0 || ry <= 0.0 {
        writer.move_to([x, y]);
        writer.line([x + w, y]);
        writer.line([x + w, y + h]);
        writer.line([x, y + h]);
        writer.close();
        return writer.out;
    }
    let (right, bottom) = (x + w, y + h);
    let radii = [rx, ry];
    writer.move_to([x + rx, y]);
    if right - rx > x + rx {
        writer.line([right - rx, y]);
    }
    writer.quarter([right - rx, y + ry], radii, [0.0, -1.0], [right, y + ry]);
    if bottom - ry > y + ry {
        writer.line([right, bottom - ry]);
    }
    writer.quarter(
        [right - rx, bottom - ry],
        radii,
        [1.0, 0.0],
        [right - rx, bottom],
    );
    if right - rx > x + rx {
        writer.line([x + rx, bottom]);
    }
    writer.quarter([x + rx, bottom - ry], radii, [0.0, 1.0], [x, bottom - ry]);
    if bottom - ry > y + ry {
        writer.line([x, y + ry]);
    }
    writer.quarter([x + rx, y + ry], radii, [-1.0, 0.0], [x + rx, y]);
    writer.close();
    writer.out
}

/// An ellipse as SVG 2's equivalent path: from (cx + rx, cy) through
/// (cx, cy + ry), four quarter arcs; nothing without both radii. O(1).
pub(super) fn ellipse(cx: f64, cy: f64, rx: f64, ry: f64) -> Vec<Command> {
    if !(rx > 0.0 && ry > 0.0) {
        return Vec::new();
    }
    let mut writer = Writer::default();
    let (centre, radii) = ([cx, cy], [rx, ry]);
    writer.move_to([cx + rx, cy]);
    writer.quarter(centre, radii, [1.0, 0.0], [cx, cy + ry]);
    writer.quarter(centre, radii, [0.0, 1.0], [cx - rx, cy]);
    writer.quarter(centre, radii, [-1.0, 0.0], [cx, cy - ry]);
    writer.quarter(centre, radii, [0.0, -1.0], [cx + rx, cy]);
    writer.close();
    writer.out
}

/// Lines through `points`, closed for a polygon; fewer than two points draw
/// nothing. O(n) for n points.
pub(super) fn polyline(points: impl IntoIterator<Item = [f64; 2]>, closed: bool) -> Vec<Command> {
    let mut writer = Writer::default();
    for p in points {
        if writer.out.is_empty() {
            writer.move_to(p);
        } else {
            writer.line(p);
        }
    }
    if writer.out.len() < 2 {
        return Vec::new();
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
