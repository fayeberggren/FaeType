//! An outline's points as fitting reads and moves them: coordinates,
//! whether each lies on the curve, the command each comes from, and the
//! contours they form.

use std::ops::Range;

use super::super::outline::Command;

#[derive(Debug, Default)]
pub struct Points {
    pub x: Vec<f32>,
    pub y: Vec<f32>,
    /// Whether each point lies on the curve, not a control point.
    pub on: Vec<bool>,
    /// The index of the command each point comes from.
    pub command: Vec<u32>,
    /// Each contour's points, in drawing order.
    pub contours: Vec<Range<usize>>,
}

impl Points {
    /// Reads the points of `commands`: a contour starts at each `Move`, or
    /// at a drawing command outside a contour, and ends at `Close` or the
    /// next start. O(n) for n commands.
    pub fn load(&mut self, commands: &[Command]) {
        // The points counted first, so each is written into its place.
        let count = commands
            .iter()
            .map(|command| match command {
                Command::Move(_) | Command::Line(_) => 1,
                Command::Quad(..) => 2,
                Command::Cubic(..) => 3,
                Command::Close => 0,
            })
            .sum();
        self.x.clear();
        self.x.resize(count, 0.0);
        self.y.clear();
        self.y.resize(count, 0.0);
        self.on.clear();
        self.on.resize(count, false);
        self.command.clear();
        self.command.resize(count, 0);
        self.contours.clear();
        let Points {
            x,
            y,
            on,
            command,
            contours,
        } = self;
        // Each point's places in the four arrays, in order.
        let mut places = x
            .iter_mut()
            .zip(y.iter_mut())
            .zip(on.iter_mut())
            .zip(command.iter_mut());
        let mut put = |[px, py]: [f32; 2], curve: bool, index: usize| {
            if let Some((((x, y), on), command)) = places.next() {
                (*x, *y, *on, *command) = (px, py, curve, index as u32);
            }
        };
        // The open contour's first point, and the next point.
        let (mut start, mut at) = (None, 0);
        for (index, command) in commands.iter().enumerate() {
            match *command {
                Command::Move(p) => {
                    finish(contours, &mut start, at);
                    start = Some(at);
                    put(p, true, index);
                    at += 1;
                }
                Command::Line(p) => {
                    start.get_or_insert(at);
                    put(p, true, index);
                    at += 1;
                }
                Command::Quad(c, p) => {
                    start.get_or_insert(at);
                    put(c, false, index);
                    put(p, true, index);
                    at += 2;
                }
                Command::Cubic(c0, c1, p) => {
                    start.get_or_insert(at);
                    put(c0, false, index);
                    put(c1, false, index);
                    put(p, true, index);
                    at += 3;
                }
                Command::Close => finish(contours, &mut start, at),
            }
        }
        finish(contours, &mut start, at);
    }

    /// Writes the points' y coordinates back into the `commands` they were
    /// read from. O(n).
    pub fn store(&self, commands: &mut [Command]) {
        let mut ys = self.y.iter();
        let mut y = |point: &mut [f32; 2]| {
            if let Some(&y) = ys.next() {
                point[1] = y;
            }
        };
        for command in commands {
            match command {
                Command::Move(p) | Command::Line(p) => y(p),
                Command::Quad(c, p) => {
                    y(c);
                    y(p);
                }
                Command::Cubic(c0, c1, p) => {
                    y(c0);
                    y(c1);
                    y(p);
                }
                Command::Close => {}
            }
        }
    }

    pub fn len(&self) -> usize {
        self.x.len()
    }

    pub fn is_empty(&self) -> bool {
        self.x.is_empty()
    }

    /// The lowest and highest y of the outline the points draw: of its
    /// on-curve points and its curves' extrema. O(n).
    pub fn y_bounds(&self) -> Option<(f32, f32)> {
        let mut bounds: Option<(f32, f32)> = None;
        let mut grow = |y: f32| {
            let (low, high) = bounds.get_or_insert((y, y));
            *low = low.min(y);
            *high = high.max(y);
        };
        for contour in &self.contours {
            let (ys, on) = (&self.y[contour.clone()], &self.on[contour.clone()]);
            for (&y, _) in ys.iter().zip(on).filter(|&(_, &on)| on) {
                grow(y);
            }
            curve_extrema(self, contour, |y, _, _, _, _| grow(y));
        }
        bounds
    }
}

/// Ends the contour from `start`, if any, at point `end`. O(1).
fn finish(contours: &mut Vec<Range<usize>>, start: &mut Option<usize>, end: usize) {
    if let Some(start) = start.take() {
        if end > start {
            contours.push(start..end);
        }
    }
}

/// How far in font units a curve's extremum must lie past its ends to
/// count, beyond the rounding of points that lie level.
pub const DEPTH: f32 = 1.0 / 64.0;

/// Calls `each` with every y extremum strictly inside a curve of
/// `contour`, a quadratic or cubic between two on-curve points, that lies
/// beyond both its ends by more than [`DEPTH`]: its y, the sign of the
/// curve's x velocity there, how far it lies beyond the farther end, and
/// the curve's first and last points. O(n) for its n points.
pub fn curve_extrema(
    points: &Points,
    contour: &Range<usize>,
    mut each: impl FnMut(f32, f32, f32, usize, usize),
) {
    // The contour's own points, by their place in it.
    let (xs, ys) = (&points.x[contour.clone()], &points.y[contour.clone()]);
    let on = &points.on[contour.clone()];
    let n = on.len();
    let Some(start) = on.iter().position(|&on| on) else {
        return;
    };
    // Most contours have none: quadratic ones with on-curve points at
    // their extrema, which are checked for all their curves at once.
    if n >= 3 && !possible_extremum(ys, on) {
        return;
    }
    // The curve's first point, and the first two of its control points so
    // far.
    let mut from = start;
    let (mut controls, mut count) = ([0; 2], 0);
    // Each point after `start`, cyclically, through `start` again.
    for k in start + 1..start + n + 1 {
        let to = if k < n { k } else { k - n };
        if !on[to] {
            if count < 2 {
                controls[count] = to;
            }
            count += 1;
            continue;
        }
        if count == 1 || count == 2 {
            // Where the curve's y velocity is zero: the roots of its
            // derivative, NaN where there are none.
            let mut roots = [f32::NAN; 2];
            if count == 1 {
                let (y0, y1, y2) = (ys[from], ys[controls[0]], ys[to]);
                let denominator = y0 - 2.0 * y1 + y2;
                if denominator != 0.0 {
                    roots[0] = (y0 - y1) / denominator;
                }
            } else {
                let (y0, y1, y2, y3) = (ys[from], ys[controls[0]], ys[controls[1]], ys[to]);
                // The roots of the derivative a t² + b t + c, over 3.
                let a = -y0 + 3.0 * y1 - 3.0 * y2 + y3;
                let b = 2.0 * (y0 - 2.0 * y1 + y2);
                let c = y1 - y0;
                if a.abs() <= f32::EPSILON * (b.abs() + c.abs()) {
                    if b != 0.0 {
                        roots[0] = -c / b;
                    }
                } else {
                    let discriminant = b * b - 4.0 * a * c;
                    if discriminant >= 0.0 {
                        let root = discriminant.sqrt();
                        roots = [(-b - root) / (2.0 * a), (-b + root) / (2.0 * a)];
                    }
                }
            }
            for t in roots {
                if t > 0.0 && t < 1.0 {
                    let curve = (from, controls, count, to);
                    if let Some((y, way, depth)) = extremum(xs, ys, curve, t) {
                        each(y, way, depth, contour.start + from, contour.start + to);
                    }
                }
            }
        }
        (from, count) = (to, 0);
    }
}

/// Whether [`curve_extrema`] may find an extremum in a contour of `ys`
/// and `on` of three points or more: `false` only when no two control
/// points follow each other, so that each curve is a line or a quadratic
/// between the on-curve points around its control point, and no such
/// quadratic's root, computed as `curve_extrema` computes it, lies
/// strictly between 0 and 1. Where `curve_extrema` finds no root, a zero
/// denominator, the quotient is infinite or NaN and lies outside too. The
/// roots are computed for every point at once, an on-curve point's passed
/// over, which the compiler vectorises. O(n) for its n points.
fn possible_extremum(ys: &[f32], on: &[bool]) -> bool {
    let n = on.len();
    let mut paired = !on[n - 1] & !on[0];
    for (&a, &b) in on.iter().zip(&on[1..]) {
        paired |= !a & !b;
    }
    if paired {
        return true;
    }
    // Whether the root of the quadratic from `y0` through control `y1` to
    // `y2` lies inside it.
    let inside = |y0: f32, y1: f32, y2: f32| {
        let t = (y0 - y1) / (y0 - 2.0 * y1 + y2);
        (t > 0.0) & (t < 1.0)
    };
    let mut any = !on[0] & inside(ys[n - 1], ys[0], ys[1]);
    any |= !on[n - 1] & inside(ys[n - 2], ys[n - 1], ys[0]);
    let between = ys.iter().zip(&ys[1..]).zip(&ys[2..]);
    for (((&y0, &y1), &y2), &on) in between.zip(&on[1..]) {
        any |= !on & inside(y0, y1, y2);
    }
    any
}

/// The y, the sign of the x velocity, and how far beyond the farther end
/// of the point at `t` of a contour's quadratic (one control point) or
/// cubic (two) `curve` of `xs` and `ys`, its first point, control points,
/// their count, and its last point, when its y is finite, its x velocity
/// is not zero, and it lies beyond both ends by more than [`DEPTH`]. O(1).
#[cold]
fn extremum(
    xs: &[f32],
    ys: &[f32],
    (from, controls, count, to): (usize, [usize; 2], usize, usize),
    t: f32,
) -> Option<(f32, f32, f32)> {
    let (x, y) = (|p: usize| xs[p], |p: usize| ys[p]);
    let u = 1.0 - t;
    let (value, velocity) = if count == 1 {
        let c = controls[0];
        let value = u * u * y(from) + 2.0 * u * t * y(c) + t * t * y(to);
        let velocity = 2.0 * u * (x(c) - x(from)) + 2.0 * t * (x(to) - x(c));
        (value, velocity)
    } else {
        let [c0, c1] = controls;
        let value = u * u * u * y(from)
            + 3.0 * u * u * t * y(c0)
            + 3.0 * u * t * t * y(c1)
            + t * t * t * y(to);
        let velocity = 3.0 * u * u * (x(c0) - x(from))
            + 6.0 * u * t * (x(c1) - x(c0))
            + 3.0 * t * t * (x(to) - x(c1));
        (value, velocity)
    };
    let (a, b) = (value - y(from), value - y(to));
    let beyond = a.abs().min(b.abs()) > DEPTH && (a > 0.0) == (b > 0.0);
    (value.is_finite() && velocity != 0.0 && beyond)
        .then(|| (value, velocity.signum(), a.abs().max(b.abs())))
}

/// The point after `point` in `contour`, cyclically. O(1).
pub fn next(point: usize, contour: &Range<usize>) -> usize {
    if point + 1 == contour.end {
        contour.start
    } else {
        point + 1
    }
}

/// The point before `point` in `contour`, cyclically. O(1).
pub fn previous(point: usize, contour: &Range<usize>) -> usize {
    if point == contour.start {
        contour.end - 1
    } else {
        point - 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One closed contour through `points`, each `(x, y, on)`.
    fn contour(points: &[(f32, f32, bool)]) -> Points {
        let all = 0..points.len();
        Points {
            x: points.iter().map(|p| p.0).collect(),
            y: points.iter().map(|p| p.1).collect(),
            on: points.iter().map(|p| p.2).collect(),
            command: vec![0; points.len()],
            contours: vec![all],
        }
    }

    /// The y of each extremum `curve_extrema` finds.
    fn extrema(points: &Points) -> Vec<f32> {
        let mut found = Vec::new();
        curve_extrema(points, &points.contours[0], |y, _, _, _, _| found.push(y));
        found
    }

    #[test]
    fn passes_over_only_quadratic_contours_without_an_extremum() {
        // A control point in line with its curve's ends, whose root's
        // denominator is zero, and one between its curve's ends.
        let flat = contour(&[
            (0.0, 0.0, true),
            (50.0, 50.0, false),
            (100.0, 100.0, true),
            (50.0, 120.0, false),
            (0.0, 200.0, true),
        ]);
        assert!(!possible_extremum(&flat.y, &flat.on));
        assert!(extrema(&flat).is_empty());
        // A control point past both ends of its curve.
        let round = contour(&[
            (0.0, 0.0, true),
            (50.0, 100.0, false),
            (100.0, 0.0, true),
            (50.0, -100.0, false),
        ]);
        assert!(possible_extremum(&round.y, &round.on));
        assert_eq!(extrema(&round), [50.0, -50.0]);
        // Two control points in a row: a cubic, walked whatever its roots.
        let cubic = contour(&[
            (0.0, 0.0, true),
            (0.0, 10.0, false),
            (100.0, 20.0, false),
            (100.0, 30.0, true),
        ]);
        assert!(possible_extremum(&cubic.y, &cubic.on));
        assert!(extrema(&cubic).is_empty());
    }
}
