//! An outline's points as fitting reads and moves them, and what one
//! reading of its commands tells of them.

use std::ops::Range;

use super::super::outline::Command;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Point {
    pub x: f32,
    pub y: f32,
    /// Its y after fitting.
    pub fitted: f32,
    /// Whether it lies on the curve, not a control point.
    pub on: bool,
    /// Whether it moved with a segment that holds it.
    pub moved: bool,
}

#[derive(Debug, Default)]
pub struct Points {
    pub all: Vec<Point>,
    /// Each contour's points, in drawing order.
    pub contours: Vec<Range<usize>>,
    /// Explicit duplicate closing vertices removed on `Command::Close`, as
    /// `(closing_draw_command_index, contour_start_point_index)`.
    closed_at: Vec<(u32, u32)>,
    /// The lowest and highest y of the on-curve points, the lowest above
    /// the highest without any.
    on: [f32; 2],
    /// The curves with a control point above or below both ends, as the
    /// index of their contour and of their last point (`contour.start` when
    /// a closing curve wraps back to the contour's start point).
    turning: Vec<(u32, u32)>,
}

/// A y extremum inside a curve, beyond both its ends by more than
/// [`DEPTH`].
#[derive(Clone, Copy, Debug)]
pub struct Extremum {
    /// The index of the curve's contour.
    pub contour: u32,
    /// Indices of the curve's control/end points (`pts[..count]`).
    pub pts: [u32; 4],
    /// Number of points: 3 for quadratic, 4 for cubic.
    pub count: u8,
    /// Parameter `t` in `(0, 1)` where the extremum lies.
    pub t: f32,
    pub x: f32,
    pub y: f32,
    /// Whether the curve runs rightward there.
    pub right: bool,
    /// How far it lies beyond the curve's farther end.
    pub depth: f32,
}

impl Points {
    /// Reads the points of `commands`: a contour starts at each `Move`, or
    /// at a drawing command outside a contour, and ends at `Close` or the
    /// next start. When `Close` follows an explicit on-curve vertex equal to
    /// the contour's starting vertex, the duplicate vertex is merged into
    /// `contour.start` and recorded in `closed_at` so contours stay closed
    /// without tears. O(n) for n commands.
    pub fn load(&mut self, commands: &[Command]) {
        let Points {
            all,
            contours,
            closed_at,
            on: bounds,
            turning,
        } = self;
        all.clear();
        contours.clear();
        closed_at.clear();
        turning.clear();
        let point = |[x, y]: [f32; 2], on: bool| Point {
            x,
            y,
            on,
            ..Point::default()
        };
        let (mut start, mut from) = (0, 0.0);
        let (mut low, mut high) = (f32::INFINITY, f32::NEG_INFINITY);
        for (cmd_idx, command) in commands.iter().enumerate() {
            // Where the command ends, and whether it is a curve that may turn
            // back along y: one with a control point above or below both ends.
            let past = |c: [f32; 2], end: [f32; 2]| (c[1] - from) * (end[1] - c[1]) < 0.0;
            let (end, turns) = match *command {
                Command::Line(p) => (p, false),
                Command::Quad(c, p) => {
                    all.push(point(c, false));
                    (p, past(c, p))
                }
                Command::Cubic(c0, c1, p) => {
                    all.extend_from_slice(&[point(c0, false), point(c1, false)]);
                    (p, past(c0, p) || past(c1, p))
                }
                Command::Close => {
                    if all.len() > start {
                        if all.len() > start + 1 {
                            let last = all[all.len() - 1];
                            let first = all[start];
                            if last.on && last.x == first.x && last.y == first.y {
                                let popped = (all.len() - 1) as u32;
                                all.pop();
                                closed_at.push(((cmd_idx - 1) as u32, start as u32));
                                if let Some((_, t_last)) = turning.last_mut()
                                    && *t_last == popped
                                {
                                    *t_last = start as u32;
                                }
                            }
                        }
                        contours.push(start..all.len());
                    }
                    start = all.len();
                    continue;
                }
                Command::Move(p) => {
                    if all.len() > start {
                        contours.push(start..all.len());
                    }
                    start = all.len();
                    (p, false)
                }
            };
            all.push(point(end, true));
            from = end[1];
            low = if from < low { from } else { low };
            high = if from > high { from } else { high };
            if turns {
                turning.push((contours.len() as u32, all.len() as u32 - 1));
            }
        }
        if all.len() > start {
            contours.push(start..all.len());
        }
        *bounds = [low, high];
    }

    /// Writes the points' fitted y coordinates into the `commands` they
    /// were read from, writing each merged closing command's endpoint from
    /// its contour's starting point. O(n).
    #[inline(never)]
    pub fn store(&self, commands: &mut [Command]) {
        #[inline(always)]
        fn write_slice<'a>(commands: &mut [Command], mut points: &'a [Point]) -> &'a [Point] {
            for command in commands {
                points = match (command, points) {
                    (Command::Move(p) | Command::Line(p), [a, rest @ ..]) => {
                        p[1] = a.fitted;
                        rest
                    }
                    (Command::Quad(c, p), [a, b, rest @ ..]) => {
                        (c[1], p[1]) = (a.fitted, b.fitted);
                        rest
                    }
                    (Command::Cubic(c0, c1, p), [a, b, c, rest @ ..]) => {
                        (c0[1], c1[1], p[1]) = (a.fitted, b.fitted, c.fitted);
                        rest
                    }
                    (_, points) => points,
                };
            }
            points
        }
        let mut points = self.all.as_slice();
        if self.closed_at.is_empty() {
            write_slice(commands, points);
            return;
        }
        let mut pos = 0;
        for &(close_draw, start_pt) in &self.closed_at {
            let at = close_draw as usize;
            points = write_slice(&mut commands[pos..at], points);
            let sy = self.all[start_pt as usize].fitted;
            points = match (&mut commands[at], points) {
                (Command::Line(p), rest) => {
                    p[1] = sy;
                    rest
                }
                (Command::Quad(c, p), [a, rest @ ..]) => {
                    c[1] = a.fitted;
                    p[1] = sy;
                    rest
                }
                (Command::Cubic(c0, c1, p), [a, b, rest @ ..]) => {
                    c0[1] = a.fitted;
                    c1[1] = b.fitted;
                    p[1] = sy;
                    rest
                }
                (_, rest) => rest,
            };
            pos = at + 1;
        }
        write_slice(&mut commands[pos..], points);
    }

    /// The lowest and highest y of the outline the points draw: of its
    /// on-curve points and its curves' `extrema`. O(e) for e extrema.
    pub fn y_bounds(&self, extrema: &[Extremum]) -> Option<(f32, f32)> {
        let [low, high] = self.on;
        let (low, high) = extrema.iter().fold((low, high), |(low, high), extremum| {
            (low.min(extremum.y), high.max(extremum.y))
        });
        (low <= high).then_some((low, high))
    }

    /// Calls `each` with every y extremum strictly inside a curve that lies
    /// beyond both its ends by more than `DEPTH`, in drawing order,
    /// including closing curves wrapped back to `contour.start`. O(c) for c
    /// curves whose points' y do not run one way.
    pub fn extrema(&self, mut each: impl FnMut(Extremum)) {
        for &(contour, last) in &self.turning {
            let c = &self.contours[contour as usize];
            let (pts, count) = if last == c.start as u32 {
                let end = c.end as u32;
                if end < c.start as u32 + 2 {
                    continue;
                }
                if self.all[c.end - 2].on {
                    ([end - 2, end - 1, last, 0], 3u8)
                } else if end >= c.start as u32 + 3 && self.all[c.end - 3].on {
                    ([end - 3, end - 2, end - 1, last], 4u8)
                } else {
                    continue;
                }
            } else {
                let start = c.start as u32;
                let quadratic = last >= start + 2 && self.all[last as usize - 2].on;
                let first = last.wrapping_sub(if quadratic { 2 } else { 3 });
                if !(start..last).contains(&first) {
                    // A curve drawn outside a contour starts nowhere.
                    continue;
                }
                if quadratic {
                    ([first, first + 1, last, 0], 3u8)
                } else {
                    ([first, first + 1, first + 2, last], 4u8)
                }
            };
            let quadratic = count == 3;
            // Where the curve's y velocity is zero: the roots of its
            // derivative, NaN where there are none.
            let mut roots = [f32::NAN; 2];
            if quadratic {
                let [y0, y1, y2] = [0, 1, 2].map(|at| self.all[pts[at] as usize].y);
                roots[0] = (y0 - y1) / (y0 - 2.0 * y1 + y2);
            } else {
                let [y0, y1, y2, y3] = [0, 1, 2, 3].map(|at| self.all[pts[at] as usize].y);
                // The roots of the derivative a t² + b t + c, over 3.
                let a = -y0 + 3.0 * y1 - 3.0 * y2 + y3;
                let b = 2.0 * (y0 - 2.0 * y1 + y2);
                let c = y1 - y0;
                if a.abs() <= f32::EPSILON * (b.abs() + c.abs()) {
                    roots[0] = -c / b;
                } else {
                    let root = (b * b - 4.0 * a * c).sqrt();
                    roots = [(-b - root) / (2.0 * a), (-b + root) / (2.0 * a)];
                }
            }
            for t in roots.into_iter().filter(|&t| t > 0.0 && t < 1.0) {
                let u = 1.0 - t;
                let (x, y, velocity) = if quadratic {
                    let [a, c, b] = [0, 1, 2].map(|at| self.all[pts[at] as usize]);
                    let x = u * u * a.x + 2.0 * u * t * c.x + t * t * b.x;
                    let y = u * u * a.y + 2.0 * u * t * c.y + t * t * b.y;
                    (x, y, 2.0 * u * (c.x - a.x) + 2.0 * t * (b.x - c.x))
                } else {
                    let [a, c0, c1, b] = [0, 1, 2, 3].map(|at| self.all[pts[at] as usize]);
                    let x = u * u * u * a.x
                        + 3.0 * u * u * t * c0.x
                        + 3.0 * u * t * t * c1.x
                        + t * t * t * b.x;
                    let y = u * u * u * a.y
                        + 3.0 * u * u * t * c0.y
                        + 3.0 * u * t * t * c1.y
                        + t * t * t * b.y;
                    let velocity = 3.0 * u * u * (c0.x - a.x)
                        + 6.0 * u * t * (c1.x - c0.x)
                        + 3.0 * t * t * (b.x - c1.x);
                    (x, y, velocity)
                };
                let (from, to) = (
                    y - self.all[pts[0] as usize].y,
                    y - self.all[pts[usize::from(count) - 1] as usize].y,
                );
                let beyond = from.abs().min(to.abs()) > DEPTH && (from > 0.0) == (to > 0.0);
                if beyond && velocity != 0.0 {
                    each(Extremum {
                        contour,
                        pts,
                        count,
                        t,
                        x,
                        y,
                        right: velocity > 0.0,
                        depth: from.abs().max(to.abs()),
                    });
                }
            }
        }
    }
}

/// How far in font units a curve's extremum must lie past its ends to
/// count, beyond the rounding of points that lie level.
pub const DEPTH: f32 = 1.0 / 64.0;

/// Calls `each` with the y coordinate of each of `command`'s points, in
/// drawing order. O(1).
#[inline(always)]
pub fn ys(command: &mut Command, mut each: impl FnMut(&mut f32)) {
    match command {
        Command::Move(p) | Command::Line(p) => each(&mut p[1]),
        Command::Quad(c, p) => {
            each(&mut c[1]);
            each(&mut p[1]);
        }
        Command::Cubic(c0, c1, p) => {
            each(&mut c0[1]);
            each(&mut c1[1]);
            each(&mut p[1]);
        }
        Command::Close => {}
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

#[cfg(test)]
mod tests {
    use super::*;

    /// The y, direction, and depth of each extremum inside `curve`, drawn
    /// from (0, 0).
    fn extrema(curve: Command) -> Vec<(f32, bool, f32)> {
        let mut points = Points::default();
        points.load(&[Command::Move([0.0; 2]), curve, Command::Close]);
        let mut extrema = Vec::new();
        points.extrema(|extremum| extrema.push((extremum.y, extremum.right, extremum.depth)));
        extrema
    }

    #[test]
    fn finds_the_extrema_that_lie_past_both_ends_of_a_curve() {
        use Command::{Cubic, Quad};
        // A curve whose points climb has none, nor one whose control point
        // lies level with an end.
        assert_eq!(extrema(Quad([10.0, 30.0], [50.0, 100.0])), []);
        assert_eq!(extrema(Quad([10.0, 0.0], [50.0, 100.0])), []);
        assert_eq!(extrema(Cubic([0.0, 10.0], [0.0, 90.0], [50.0, 100.0])), []);
        // An arch, and a bowl drawn leftward.
        assert_eq!(
            extrema(Quad([50.0, 100.0], [100.0, 0.0])),
            [(50.0, true, 50.0)]
        );
        assert_eq!(
            extrema(Quad([-50.0, -100.0], [-100.0, 0.0])),
            [(-50.0, false, 50.0)]
        );
        // Level control points: the derivative has two roots, one inside.
        assert_eq!(
            extrema(Cubic([0.0, 100.0], [100.0, 100.0], [100.0, 0.0])),
            [(75.0, true, 75.0)]
        );
        // A wave past both its ends, and one so shallow that it counts as
        // level.
        let wave = |height: f32| extrema(Cubic([0.0, height], [100.0, -height], [100.0, 0.0]));
        assert_eq!(wave(100.0).len(), 2);
        assert_eq!(wave(0.01), []);
    }
}
