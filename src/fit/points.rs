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
        self.x.clear();
        self.y.clear();
        self.on.clear();
        self.command.clear();
        self.contours.clear();
        let mut start = None;
        for (index, command) in commands.iter().enumerate() {
            let index = index as u32;
            let push = |points: &mut Points, [x, y]: [f32; 2], on: bool| {
                points.x.push(x);
                points.y.push(y);
                points.on.push(on);
                points.command.push(index);
            };
            match *command {
                Command::Move(p) => {
                    self.finish(&mut start);
                    start = Some(self.x.len());
                    push(self, p, true);
                }
                Command::Line(p) => {
                    start.get_or_insert(self.x.len());
                    push(self, p, true);
                }
                Command::Quad(c, p) => {
                    start.get_or_insert(self.x.len());
                    push(self, c, false);
                    push(self, p, true);
                }
                Command::Cubic(c0, c1, p) => {
                    start.get_or_insert(self.x.len());
                    push(self, c0, false);
                    push(self, c1, false);
                    push(self, p, true);
                }
                Command::Close => self.finish(&mut start),
            }
        }
        self.finish(&mut start);
    }

    fn finish(&mut self, start: &mut Option<usize>) {
        if let Some(start) = start.take() {
            if self.x.len() > start {
                self.contours.push(start..self.x.len());
            }
        }
    }

    /// Writes the points' y coordinates back into the `commands` they were
    /// read from. O(n).
    pub fn store(&self, commands: &mut [Command]) {
        let mut at = 0;
        let mut y = |point: &mut [f32; 2]| {
            point[1] = self.y[at];
            at += 1;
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
            for point in contour.clone() {
                if self.on[point] {
                    grow(self.y[point]);
                }
            }
            curve_extrema(self, contour, |y, _, _, _, _| grow(y));
        }
        bounds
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
    let Some(start) = contour.clone().find(|&p| points.on[p]) else {
        return;
    };
    let mut from = start;
    loop {
        let mut controls = [0; 2];
        let mut count = 0;
        let mut to = next(from, contour);
        while !points.on[to] && to != from {
            if count < 2 {
                controls[count] = to;
            }
            count += 1;
            to = next(to, contour);
        }
        let x = |p: usize| points.x[p];
        let y = |p: usize| points.y[p];
        // The curve's y and x velocity at t of a quadratic (n = 1) or
        // cubic (n = 2) with control points `c`.
        let at = |t: f32, n: usize| -> (f32, f32) {
            let u = 1.0 - t;
            if n == 1 {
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
            }
        };
        let mut roots = [f32::NAN; 2];
        match count {
            1 => {
                let (y0, y1, y2) = (y(from), y(controls[0]), y(to));
                let denominator = y0 - 2.0 * y1 + y2;
                if denominator != 0.0 {
                    roots[0] = (y0 - y1) / denominator;
                }
            }
            2 => {
                let (y0, y1, y2, y3) = (y(from), y(controls[0]), y(controls[1]), y(to));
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
            _ => {}
        }
        for t in roots {
            if t > 0.0 && t < 1.0 {
                let (value, velocity) = at(t, count);
                let (a, b) = (value - y(from), value - y(to));
                let beyond = a.abs().min(b.abs()) > DEPTH && (a > 0.0) == (b > 0.0);
                if value.is_finite() && velocity != 0.0 && beyond {
                    each(value, velocity.signum(), a.abs().max(b.abs()), from, to);
                }
            }
        }
        if to == start || to == from {
            break;
        }
        from = to;
    }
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
