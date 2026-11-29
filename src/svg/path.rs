//! Path data and basic shapes as outline commands in user space (SVG 2,
//! "Paths" and "Basic Shapes").
//!
//! [`parse`] reads every path command, relative and absolute, implicit
//! repetitions included; smooth curves reflect the previous segment's last
//! control point; arcs become cubics, at most a quarter turn each, after
//! the implementation notes' corrections: an arc to its own start is
//! dropped, one with a zero radius is a line, radii are made positive and
//! scaled up uniformly until the ellipse reaches. On an error the path
//! keeps the segments before the command that holds it, and a command's
//! parameter sets before an incomplete one, as SVG 2's error handling
//! requires; path data that does not start with a move is empty. A
//! drawing command after a close starts its subpath at the closed one's
//! start, written as an explicit move.

use super::units::Cursor;
use crate::outline::Command;

/// The control-point distance of a cubic quarter circle of radius 1:
/// 4/3 × tan(π/8).
const KAPPA: f64 = 0.552_284_749_830_793_4;

/// Commands in `f64` before they are written as `f32`.
struct Writer {
    out: Vec<Command>,
    /// The commands written, kept in `out` unless only counting.
    count: usize,
    counting: bool,
    /// Whether the last command closed a subpath.
    closed: bool,
}

fn point([x, y]: [f64; 2]) -> [f32; 2] {
    [x as f32, y as f32]
}

impl Writer {
    fn new() -> Writer {
        Writer {
            out: Vec::new(),
            count: 0,
            counting: false,
            closed: false,
        }
    }

    fn push(&mut self, command: Command) {
        self.count += 1;
        if !self.counting {
            self.out.push(command);
        }
    }

    fn move_to(&mut self, p: [f64; 2]) {
        self.push(Command::Move(point(p)));
        self.closed = false;
    }

    /// Reopens the subpath at `start` when the last command closed it.
    fn reopen(&mut self, start: [f64; 2]) {
        if self.closed {
            self.move_to(start);
        }
    }

    fn line(&mut self, p: [f64; 2]) {
        self.push(Command::Line(point(p)));
    }

    fn quad(&mut self, c: [f64; 2], p: [f64; 2]) {
        self.push(Command::Quad(point(c), point(p)));
    }

    fn cubic(&mut self, c0: [f64; 2], c1: [f64; 2], p: [f64; 2]) {
        self.out
            .push(Command::Cubic(point(c0), point(c1), point(p)));
    }

    fn close(&mut self) {
        self.push(Command::Close);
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
        let vector_angle =
            |ux: f64, uy: f64, vx: f64, vy: f64| (ux * vy - uy * vx).atan2(ux * vx + uy * vy);
        let (ux, uy) = ((x1 - cx1) / rx, (y1 - cy1) / ry);
        let (vx, vy) = ((-x1 - cx1) / rx, (-y1 - cy1) / ry);
        let start = vector_angle(1.0, 0.0, ux, uy);
        let mut delta = vector_angle(ux, uy, vx, vy);
        if !sweep && delta > 0.0 {
            delta -= 2.0 * std::f64::consts::PI;
        } else if sweep && delta < 0.0 {
            delta += 2.0 * std::f64::consts::PI;
        }
        if !delta.is_finite() || !cx.is_finite() || !cy.is_finite() {
            self.line(to);
            return;
        }
        let pieces = (delta.abs() / std::f64::consts::FRAC_PI_2 - 1e-9)
            .ceil()
            .clamp(1.0, 4.0);
        let step = delta / pieces;
        let k = 4.0 / 3.0 * (step / 4.0).tan();
        let map = |x: f64, y: f64| {
            [
                cx + rx * cos * x - ry * sin * y,
                cy + rx * sin * x + ry * cos * y,
            ]
        };
        let mut theta = start;
        for index in 0..pieces as usize {
            let next = theta + step;
            let (s0, c0) = theta.sin_cos();
            let (s1, c1) = next.sin_cos();
            let control0 = map(c0 - k * s0, s0 + k * c0);
            let control1 = map(c1 + k * s1, s1 - k * c1);
            let end = if index + 1 == pieces as usize {
                to
            } else {
                map(c1, s1)
            };
            self.cubic(control0, control1, end);
            theta = next;
        }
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

/// The commands of path data `d`, up to its first error. O(l) for l
/// bytes.
pub(super) fn parse(d: &str) -> Vec<Command> {
    read(d, false).out
}

/// The number of commands [`parse`] makes of `d`, without keeping them.
/// O(l).
pub(super) fn count(d: &str) -> usize {
    read(d, true).count
}

/// Reads path data `d` into a writer that keeps its commands unless
/// `counting`. O(l).
fn read(d: &str, counting: bool) -> Writer {
    let mut cursor = Cursor::new(d);
    let mut writer = Writer::new();
    writer.counting = counting;
    let mut current = [0.0, 0.0];
    let mut start = [0.0, 0.0];
    // The last control point of the previous segment if it was a cubic or
    // a quadratic, for smooth curves.
    let mut last_cubic: Option<[f64; 2]> = None;
    let mut last_quad: Option<[f64; 2]> = None;
    let mut command: Option<u8> = None;
    cursor.skip_space();
    loop {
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
        if writer.count == 0 && !matches!(c, b'M' | b'm') {
            break;
        }
        let relative = c.is_ascii_lowercase();
        let base = if relative { current } else { [0.0, 0.0] };
        let pair = |cursor: &mut Cursor| -> Option<[f64; 2]> {
            let x = cursor.number()?;
            cursor.skip_comma();
            let y = cursor.number()?;
            cursor.skip_comma();
            Some([base[0] + x, base[1] + y])
        };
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
    writer
}

/// A rectangle with corner radii `rx` and `ry`, already clamped to half
/// its sides, as SVG 2's equivalent path: clockwise from (x + rx, y).
/// O(1).
pub(super) fn rect(x: f64, y: f64, w: f64, h: f64, rx: f64, ry: f64) -> Vec<Command> {
    let mut writer = Writer::new();
    if rx <= 0.0 || ry <= 0.0 {
        writer.move_to([x, y]);
        writer.line([x + w, y]);
        writer.line([x + w, y + h]);
        writer.line([x, y + h]);
        writer.close();
        return writer.out;
    }
    let (kx, ky) = (rx * KAPPA, ry * KAPPA);
    let (right, bottom) = (x + w, y + h);
    writer.move_to([x + rx, y]);
    if right - rx > x + rx {
        writer.line([right - rx, y]);
    }
    writer.cubic([right - rx + kx, y], [right, y + ry - ky], [right, y + ry]);
    if bottom - ry > y + ry {
        writer.line([right, bottom - ry]);
    }
    writer.cubic(
        [right, bottom - ry + ky],
        [right - rx + kx, bottom],
        [right - rx, bottom],
    );
    if right - rx > x + rx {
        writer.line([x + rx, bottom]);
    }
    writer.cubic(
        [x + rx - kx, bottom],
        [x, bottom - ry + ky],
        [x, bottom - ry],
    );
    if bottom - ry > y + ry {
        writer.line([x, y + ry]);
    }
    writer.cubic([x, y + ry - ky], [x + rx - kx, y], [x + rx, y]);
    writer.close();
    writer.out
}

/// An ellipse as SVG 2's equivalent path: from (cx + rx, cy) through
/// (cx, cy + ry), four quarter arcs. O(1).
pub(super) fn ellipse(cx: f64, cy: f64, rx: f64, ry: f64) -> Vec<Command> {
    let mut writer = Writer::new();
    let (kx, ky) = (rx * KAPPA, ry * KAPPA);
    writer.move_to([cx + rx, cy]);
    writer.cubic([cx + rx, cy + ky], [cx + kx, cy + ry], [cx, cy + ry]);
    writer.cubic([cx - kx, cy + ry], [cx - rx, cy + ky], [cx - rx, cy]);
    writer.cubic([cx - rx, cy - ky], [cx - kx, cy - ry], [cx, cy - ry]);
    writer.cubic([cx + kx, cy - ry], [cx + rx, cy - ky], [cx + rx, cy]);
    writer.close();
    writer.out
}

/// A polyline through `points`, closed for a polygon; an odd last number
/// is dropped, and fewer than two points draw nothing. O(n).
pub(super) fn polyline(points: &[f64], closed: bool) -> Vec<Command> {
    let mut writer = Writer::new();
    let pairs: Vec<[f64; 2]> = points.chunks_exact(2).map(|p| [p[0], p[1]]).collect();
    if pairs.len() < 2 {
        return Vec::new();
    }
    writer.move_to(pairs[0]);
    for &p in &pairs[1..] {
        writer.line(p);
    }
    if closed {
        writer.close();
    }
    writer.out
}

/// The numbers of a `points` attribute up to its first error. O(l).
pub(super) fn points(text: &str) -> Vec<f64> {
    let mut cursor = Cursor::new(text);
    let mut out = Vec::new();
    cursor.skip_space();
    while let Some(v) = cursor.number() {
        out.push(v);
        cursor.skip_comma();
    }
    out
}

/// The tight bounding box `[x0, y0, x1, y1]` of `commands` mapped by
/// `map`, curves by their extremes, `None` without points. A transform
/// that is affine maps curves to curves, so the box is exact. O(c) for c
/// commands.
pub(super) fn bounds(commands: &[Command], map: impl Fn([f64; 2]) -> [f64; 2]) -> Option<[f64; 4]> {
    let mut b = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
    let mut any = false;
    let mut add = |p: [f64; 2]| {
        b = [
            b[0].min(p[0]),
            b[1].min(p[1]),
            b[2].max(p[0]),
            b[3].max(p[1]),
        ];
        any = true;
    };
    let f = |p: [f32; 2]| map([f64::from(p[0]), f64::from(p[1])]);
    let mut current = [0.0, 0.0];
    let mut start = [0.0, 0.0];
    for command in commands {
        match *command {
            Command::Move(p) => {
                current = f(p);
                start = current;
                add(current);
            }
            Command::Line(p) => {
                current = f(p);
                add(current);
            }
            Command::Quad(c, p) => {
                let (c, p) = (f(c), f(p));
                for axis in 0..2 {
                    // B'(t) = 0 at t = (p0 − c) / (p0 − 2c + p1).
                    let d = current[axis] - 2.0 * c[axis] + p[axis];
                    if d != 0.0 {
                        let t = (current[axis] - c[axis]) / d;
                        if t > 0.0 && t < 1.0 {
                            add(quad_at(current, c, p, t));
                        }
                    }
                }
                current = p;
                add(current);
            }
            Command::Cubic(c0, c1, p) => {
                let (c0, c1, p) = (f(c0), f(c1), f(p));
                for axis in 0..2 {
                    for t in cubic_extremes(current[axis], c0[axis], c1[axis], p[axis]) {
                        add(cubic_at(current, c0, c1, p, t));
                    }
                }
                current = p;
                add(current);
            }
            Command::Close => current = start,
        }
    }
    any.then_some(b)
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
fn cubic_extremes(p0: f64, c0: f64, c1: f64, p1: f64) -> Vec<f64> {
    // B'(t) / 3 = a t² + b t + c.
    let a = -p0 + 3.0 * c0 - 3.0 * c1 + p1;
    let b = 2.0 * (p0 - 2.0 * c0 + c1);
    let c = c0 - p0;
    let mut out = Vec::new();
    let scale = a.abs().max(b.abs()).max(c.abs());
    if scale == 0.0 {
        return out;
    }
    if a.abs() <= 1e-12 * scale {
        if b != 0.0 {
            out.push(-c / b);
        }
    } else {
        let discriminant = b * b - 4.0 * a * c;
        if discriminant >= 0.0 {
            let root = discriminant.sqrt();
            out.push((-b + root) / (2.0 * a));
            out.push((-b - root) / (2.0 * a));
        }
    }
    out.retain(|&t| t > 0.0 && t < 1.0);
    out
}
