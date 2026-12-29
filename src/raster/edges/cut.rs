//! Takes a figure to the pixels of a picture, of which it may reach far past, and
//! leaves of it what the picture needs.

use super::form::{Form, MAX_RAW, extent};
use super::lanes::Lanes;
use super::parts::ALL;
use super::trace::{Pen, Point, Trace};
use super::{FillRule, Shape, at_level};
use crate::outline::{Command, IDENTITY, Sink};
use crate::simd::Kernel;

/// How far off an area curves are left as they are, in pixels.
const NEAR: f64 = 256.0;

/// How often one that reaches farther is halved at most, which brings any near whose
/// points lie no farther from the origin than [`FARTHEST`].
pub(crate) const HALVINGS: u32 = 160;

/// Where a point is taken to lie that is farther off, or no number.
const FARTHEST: f64 = (1_u128 << 127) as f64 * (1_u64 << 23) as f64;

/// How large the terms of a point's place may be, in pixels, for numbers of 32 bits
/// to tell it to 1/1.024.
const EXACT: f64 = 4096.0;

/// A point in pixels, wherever it lies.
type Far = [f64; 2];

impl Shape {
    /// Makes it what `commands` fill under `rule`, taken to pixels by `to`, right in the
    /// pixels of `area` alone, `[x0, y0, x1, y1]`, and tells whether it is whole:
    /// once it has so many `bytes` it takes no more. It uses the memory of `trace`.
    /// O(c + n² + p) for c commands, n contours as in [`Trace::set`], and p pieces;
    /// and O(`HALVINGS`) for each time that one passes the area from far off.
    pub fn fill_within(
        &mut self,
        trace: &mut Trace,
        commands: &[Command],
        to: &[f64; 6],
        rule: FillRule,
        area: [f64; 4],
        bytes: usize,
    ) -> bool {
        self.fill_within_checked(trace, commands, to, rule, area, bytes, true)
    }

    /// Like [`Shape::fill_within`], for a simple convex polygon (such as a
    /// transformed rectangle) whose edges cannot overlap or self-intersect,
    /// skipping overlap numbering. O(c + p) for c commands and p pieces.
    pub fn fill_convex_within(
        &mut self,
        trace: &mut Trace,
        commands: &[Command],
        to: &[f64; 6],
        rule: FillRule,
        area: [f64; 4],
        bytes: usize,
    ) -> bool {
        self.fill_within_checked(trace, commands, to, rule, area, bytes, false)
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn fill_within_checked(
        &mut self,
        trace: &mut Trace,
        commands: &[Command],
        to: &[f64; 6],
        rule: FillRule,
        area: [f64; 4],
        bytes: usize,
        find: bool,
    ) -> bool {
        let around = Around { area };
        let Some(from) = command_bounds(commands) else {
            trace.begin();
            return self.set_pixels(trace, rule, bytes);
        };
        // Between what x and y it lies, and how large what adds up to them is.
        let [x, y] = [0, 1].map(|axis| {
            let ways = [to[axis], to[2 + axis]];
            let moved = to[4 + axis];
            (0..2).fold([moved, moved, moved.abs()], |[low, high, terms], i| {
                let [a, b] = [from[i] * ways[i], from[2 + i] * ways[i]];
                [
                    low + a.min(b),
                    high + a.max(b),
                    terms + a.abs().max(b.abs()),
                ]
            })
        });
        let spans = [[x[0], x[1]], [y[0], y[1]]];
        // What is no number is neither near nor beside it.
        if from.iter().all(|v| v.abs() <= f64::from(MAX_RAW))
            && x[2] <= EXACT
            && y[2] <= EXACT
            && around.holds(spans)
        {
            if find {
                trace.set(commands.iter().copied());
            } else {
                trace.contours(commands.iter().copied());
            }
            return self.set(trace, &to.map(|v| v as f32), rule, bytes / Form::EIGHT);
        }
        if around.sides(spans) != 0 {
            trace.begin();
        } else {
            around.draw(commands, to, trace);
        }
        self.set_pixels(trace, rule, bytes)
    }

    /// The same of what `trace` has, which are pixels, and empties that. O(c + p) for c
    /// curves and p pieces.
    pub fn set_pixels(&mut self, trace: &mut Trace, rule: FillRule, bytes: usize) -> bool {
        self.set(trace, &IDENTITY, rule, bytes / Form::EIGHT)
    }
}

/// Least x and y and greatest x and y of `commands`'s points (or [`ALL`] if any
/// coordinate is non-finite), `None` if there are no segments. O(c) for c
/// commands.
#[inline(always)]
fn command_bounds(commands: &[Command]) -> Option<[f64; 4]> {
    let mut has_segment = false;
    let mut sum = 0.0f32;
    let [mut x0, mut y0, mut x1, mut y1] = [
        f32::INFINITY,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
    ];
    let mut add = |[x, y]: Point| {
        x0 = x0.min(x);
        y0 = y0.min(y);
        x1 = x1.max(x);
        y1 = y1.max(y);
        sum += x + y;
    };
    if !matches!(commands.first(), Some(Command::Move(_)) | None) {
        add([0.0, 0.0]);
    }
    for &cmd in commands {
        match cmd {
            Command::Move(p) => add(p),
            Command::Line(p) => {
                has_segment = true;
                add(p);
            }
            Command::Quad(b, p) => {
                has_segment = true;
                add(b);
                add(p);
            }
            Command::Cubic(b, c, p) => {
                has_segment = true;
                add(b);
                add(c);
                add(p);
            }
            Command::Close => {}
        }
    }
    if !has_segment {
        return None;
    }
    if (sum * 0.0) == 0.0 {
        Some([x0, y0, x1, y1].map(f64::from))
    } else {
        Some(ALL.map(f64::from))
    }
}

/// Whether a figure with finite control-point bounds `from` transformed by `to`
/// stays within [`EXACT`] and inside `area`, so it can be formed directly
/// without 64-bit far-curve cutting. O(1).
#[inline(always)]
pub(crate) fn fits_direct(from: [f64; 4], to: &[f64; 6], area: [f64; 4]) -> bool {
    let around = Around { area };
    let span = |axis: usize| {
        let (w0, w1, m) = (to[axis], to[2 + axis], to[4 + axis]);
        let (a0, b0) = (from[0] * w0, from[2] * w0);
        let (a1, b1) = (from[1] * w1, from[3] * w1);
        [
            m + a0.min(b0) + a1.min(b1),
            m + a0.max(b0) + a1.max(b1),
            m.abs() + a0.abs().max(b0.abs()) + a1.abs().max(b1.abs()),
        ]
    };
    let (x, y) = (span(0), span(1));
    let spans = [[x[0], x[1]], [y[0], y[1]]];
    from.iter().all(|v| v.abs() <= f64::from(MAX_RAW))
        && x[2] <= EXACT
        && y[2] <= EXACT
        && around.holds(spans)
}

/// Between what x and what y something lies.
type Spans = [[f64; 2]; 2];

/// An area of pixels, `[x0, y0, x1, y1]`, outside which nothing matters.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Around {
    pub area: [f64; 4],
}

impl Around {
    /// Whether what lies between `spans` is near it. O(1).
    pub fn holds(&self, [x, y]: Spans) -> bool {
        let [left, top, right, bottom] = self.area;
        x[0] >= left - NEAR && x[1] <= right + NEAR && y[0] >= top - NEAR && y[1] <= bottom + NEAR
    }

    /// On which sides of it lies all that is between `spans`, a bit each: above,
    /// below, on its left, and on its right. O(1).
    #[inline(always)]
    pub fn sides(&self, [x, y]: Spans) -> u8 {
        let [left, top, right, bottom] = self.area;
        let beside = [y[1] <= top, y[0] >= bottom, x[1] <= left, x[0] >= right];
        (0..4).fold(0, |bits, i| bits | u8::from(beside[i]) << i)
    }

    /// The point itself, or if it isn't near, the nearest that is. O(1).
    fn point(&self, [x, y]: Far) -> Point {
        let [left, top, right, bottom] = self.area;
        let x = x.max(left - NEAR).min(right + NEAR);
        let y = y.max(top - NEAR).min(bottom + NEAR);
        [x as f32, y as f32]
    }

    /// Gives what the area needs of a cubic, in pieces that each start where the last
    /// one ends, and with them the [sides](Around::sides) that they lie on: a curve,
    /// which lies on none, or a line in place of what does. Returns how often it
    /// halved, at most `rounds` times twice for each time that the cubic passes the
    /// area, and is O(that).
    pub fn pieces(
        &self,
        cubic: &[Far; 4],
        rounds: u32,
        give: &mut impl FnMut([Point; 4], u8),
    ) -> u32 {
        let spans = [0, 1].map(|axis| {
            let [a, b, c, e] = cubic.map(|point| point[axis]);
            [a.min(b).min(c).min(e), a.max(b).max(c).max(e)]
        });
        let sides = self.sides(spans);
        if sides != 0 {
            let [a, e] = [cubic[0], cubic[3]].map(|p| self.point(p));
            give([a, a, e, e], sides);
            return 0;
        }
        if rounds == 0 || self.holds(spans) {
            give(cubic.map(|p| self.point(p)), 0);
            return 0;
        }
        let [a, b, c, e] = cubic.map(|p| p.map(hold));
        let middle = |a: Far, b: Far| [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5];
        let [ab, bc, ce] = [middle(a, b), middle(b, c), middle(c, e)];
        let [p, q] = [middle(ab, bc), middle(bc, ce)];
        let m = middle(p, q);
        1 + self.pieces(&[a, ab, p, m], rounds - 1, give)
            + self.pieces(&[m, q, ce, e], rounds - 1, give)
    }

    /// Makes `trace` what the area needs of the contours of `commands`, taken to
    /// pixels by `to`. O(as [`Trace::set`]), and what it halves.
    fn draw(self, commands: &[Command], to: &[f64; 6], trace: &mut Trace) {
        let at = |[x, y]: Point| {
            let [x, y] = [x, y].map(f64::from);
            [0, 1].map(|i| hold(to[i] * x + to[2 + i] * y + to[4 + i]))
        };
        let origin = at([0.0; 2]);
        let mut cut = Cut {
            around: self,
            pen: trace.pen(),
            start: origin,
            at: origin,
            sides: 0,
            to: [0.0; 2],
            halvings: 0,
        };
        cut.start(origin);
        for command in commands {
            match *command {
                Command::Move(p) => {
                    cut.close();
                    cut.start(at(p));
                }
                Command::Line(p) => cut.line(at(p)),
                Command::Quad(b, p) => {
                    let (a, b, e) = (cut.at, at(b), at(p));
                    let toward = |a: Far| [0, 1].map(|i| a[i] + (b[i] - a[i]) * (2.0 / 3.0));
                    cut.curve([a, toward(a), toward(e), e], false);
                }
                Command::Cubic(b, c, p) => cut.curve([cut.at, at(b), at(c), at(p)], false),
                Command::Close => cut.close(),
            }
        }
        cut.close();
        let halvings = cut.halvings;
        cut.pen.finish();
        // Two take about as long as a unit of that.
        trace.parts.work = trace.parts.work.saturating_add(halvings / 2);
    }
}

/// A coordinate within ±[`FARTHEST`].
fn hold(v: f64) -> f64 {
    if v.abs() < FARTHEST {
        v
    } else {
        FARTHEST.copysign(v)
    }
}

/// Draws contours as an area needs them: all that goes along one side of it, however
/// far off, is one line.
struct Cut<'a> {
    around: Around,
    pen: Pen<'a>,
    /// Where the contour started, and where it is.
    start: Far,
    at: Far,
    /// The sides that the line which is still to be drawn lies on, none without one,
    /// and where it goes so far.
    sides: u8,
    to: Point,
    halvings: u32,
}

impl Cut<'_> {
    fn start(&mut self, at: Far) {
        (self.start, self.at) = (at, at);
        let [x, y] = self.around.point(at);
        self.pen.move_to(x, y);
    }

    fn line(&mut self, e: Far) {
        self.curve([self.at, self.at, e, e], true);
    }

    fn curve(&mut self, cubic: [Far; 4], straight: bool) {
        self.at = cubic[3];
        let around = self.around;
        self.halvings += around.pieces(&cubic, HALVINGS, &mut |[_, b, c, e], sides| {
            if self.sides & sides != 0 {
                (self.sides, self.to) = (self.sides & sides, e);
                return;
            }
            self.flush();
            if sides != 0 {
                (self.sides, self.to) = (sides, e);
            } else if straight {
                self.pen.line_to(e[0], e[1]);
            } else {
                self.pen.cubic_to(b[0], b[1], c[0], c[1], e[0], e[1]);
            }
        });
    }

    /// Draws the line that waits.
    fn flush(&mut self) {
        if self.sides != 0 {
            self.pen.line_to(self.to[0], self.to[1]);
            self.sides = 0;
        }
    }

    fn close(&mut self) {
        if self.at != self.start {
            self.line(self.start);
        }
        self.flush();
        self.pen.close();
    }
}

impl Trace {
    /// The least x and y and the greatest x and y of its control points, outside
    /// which nothing lies: those of the plane if one isn't finite. O(c) for c curves the
    /// first time.
    pub(super) fn bounds(&mut self) -> [f64; 4] {
        let eights = &self.eights;
        let extent = *self.extent.get_or_insert_with(
            || at_level!(Kernel::chosen(), l => extent(l, eights, [1.0, 0.0, 0.0, 1.0])),
        );
        if extent.whole { extent.all() } else { ALL }.map(f64::from)
    }
}

#[cfg(test)]
mod tests {
    use super::super::Drawer;
    use super::*;
    use crate::raster::Raster;
    use crate::shader::interpret::Random;

    const SIDE: u32 = 48;
    const AREA: [f64; 4] = [0.0, 0.0, SIDE as f64, SIDE as f64];
    const AS_IT_IS: [f64; 6] = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];

    /// The pixels from 0 to `SIDE` that `commands` fill, taken there by `to` for just
    /// these or, without that, as they are; and the least x and y and greatest x and y
    /// that the shape reaches.
    fn drawn(commands: &[Command], to: Option<&[f64; 6]>) -> (Vec<u8>, [f32; 4]) {
        let (mut trace, mut shape) = (Trace::default(), Shape::default());
        assert!(match to {
            Some(to) => {
                shape.fill_within(
                    &mut trace,
                    commands,
                    to,
                    FillRule::NonZero,
                    AREA,
                    usize::MAX,
                )
            }
            None => {
                trace.set(commands.iter().copied());
                shape.set(&mut trace, &IDENTITY, FillRule::NonZero, usize::MAX)
            }
        });
        let [width, height] = [SIDE; 2];
        let area = Raster {
            x: 0,
            y: 0,
            width,
            height,
        };
        let mut out = vec![0; (SIDE * SIDE) as usize];
        Drawer::default().fill(Kernel::chosen(), &shape, &area, &mut out, SIDE as usize);
        (out, shape.reach())
    }

    #[test]
    fn leaves_the_pixels_of_an_area_as_they_are() {
        let mut random = Random(0x2545_f491_4f6c_dd1d);
        let mut some = 0;
        for round in 0..1000 {
            // One that reaches up to 10.000 pixels, through points near the area.
            let mut point =
                |far: f32| [0, 1].map(|_| (random.below(4096) as f32 / 2048.0 - 1.0) * far + 24.0);
            let curve = |to, [a, b]: [Point; 2]| Command::Cubic(a, b, to);
            let commands = [
                Command::Move(point(24.0)),
                curve(point(10_000.0), [point(10_000.0), point(3000.0)]),
                curve(point(24.0), [point(300.0), point(10_000.0)]),
                Command::Line(point(2000.0)),
                Command::Close,
            ];
            let (whole, _) = drawn(&commands, None);
            let (cut, reach) = drawn(&commands, Some(&AS_IT_IS));
            for (i, (&whole, &cut)) in whole.iter().zip(&cut).enumerate() {
                assert!(
                    whole.abs_diff(cut) <= 6,
                    "{round}, pixel {i}: {whole} {cut}"
                );
            }
            some += usize::from(whole.iter().any(|&light| light != whole[0]));
            // Each half that reaches farther passes the area.
            let far = SIDE as f32 + 2.0 * NEAR as f32;
            assert!(reach.iter().all(|v| v.abs() <= far), "{round}: {reach:?}");
        }
        assert!(some > 300, "{some}");
    }

    #[test]
    fn takes_far_places_to_the_pixel_that_they_name() {
        let figure = |by: f32| {
            let corners = [[3.25, 2.0], [40.5, 11.75], [22.0, 44.125]].map(|p| p.map(|v| v + by));
            [
                Command::Move(corners[0]),
                Command::Line(corners[1]),
                Command::Line(corners[2]),
            ]
        };
        let (near, _) = drawn(&figure(0.0), Some(&AS_IT_IS));
        assert!(near.contains(&255));
        for by in [4000.0, 60_000.0, 1_000_000.0] {
            let back = [1.0, 0.0, 0.0, 1.0, -by, -by];
            assert!(drawn(&figure(by as f32), Some(&back)).0 == near, "{by}");
        }
    }

    #[test]
    fn takes_points_that_are_nowhere() {
        for far in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX, 1e12] {
            let commands = [
                Command::Move([4.0, 4.0]),
                Command::Cubic([far, 9.0], [20.0, far], [40.0, 30.0]),
                Command::Line([far, far]),
                Command::Close,
            ];
            for scale in [1.0, 1e-30, 1e30, f64::MAX] {
                drawn(&commands, Some(&[scale, 0.0, scale, scale, 0.0, 9.0]));
            }
            let mut trace = Trace::default();
            Around { area: AREA }.draw(&commands, &AS_IT_IS, &mut trace);
            assert!(trace.eights().len() < 64, "{far}: {}", trace.eights().len());
        }
    }

    #[test]
    fn huge_raw_coordinates_with_tiny_scale_do_not_panic() {
        let commands = [
            Command::Move([-1.8e38, 0.0]),
            Command::Cubic([0.0, 0.0], [0.0, 0.0], [1.8e38, 0.0]),
            Command::Close,
        ];
        drawn(&commands, Some(&[1e-35, 0.0, 0.0, 1e-35, 0.0, 0.0]));
        let (mut trace, mut form) = (Trace::default(), Form::default());
        trace.set(commands.iter().copied());
        assert!(!form.make(&mut trace, &[1e-35, 0.0, 0.0, 1e-35, 0.0, 0.0], usize::MAX));
    }
}
