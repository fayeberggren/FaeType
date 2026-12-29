//! Outlines as they come: every line and curve as a cubic, and which of them
//! may lie over one another.

use super::at_level;
use super::form::{Extent, Halves, Pack};
use super::lanes::{Floats, Lanes};
use super::parts::Parts;
use crate::outline::{CffSink, Command, Sink};
use crate::simd::Kernel;
use std::ops::Range;

pub type Point = [f32; 2];

/// Makes room in a list for `more`, and for no more than a quarter over what is in
/// use. O(1) for each that is added.
#[inline(always)]
pub(super) fn room_for<T>(list: &mut Vec<T>, more: usize) {
    if list.capacity() - list.len() < more {
        list.reserve_exact(more.max(list.len() / 4));
    }
}

/// Empties a list and gives it room for `count`, and no more.
pub(super) fn empty_for<T>(list: &mut Vec<T>, count: usize) {
    list.clear();
    list.reserve_exact(count);
}

/// Eight numbers of each of eight curves, or of eight pieces, which take the
/// memory of the curves that they are made of ([`super::form::Form`]). Those of a
/// curve, a cubic, are the x and the y of its start, its two control points, and
/// its end.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Eight(pub [[f32; 8]; 8]);

/// The curves that wait to be turned into columns together.
const WAITING: usize = 32;

/// The curves of a figure, contour after contour, in the units they came in.
#[derive(Debug, Default)]
pub struct Trace {
    pub(super) eights: Vec<Eight>,
    /// Which curves are a contour's, where they came as contours: some of each.
    contours: Vec<Range<usize>>,
    pub(super) parts: Parts,
    /// How far they reach, if that is known.
    pub(super) extent: Option<Extent>,
    /// The last curves, up to 32 that aren't in `eights` yet:
    /// `[ax, ay, bx, by, cx, cy, ex, ey]` with a share s, for control points
    /// a + s (b − a) and e − s (e − c).
    rows: [[f32; 8]; WAITING],
    shares: [f32; WAITING],
    /// How many came in all.
    count: usize,
    /// Whether any curve added to the current trace is a cubic (not a line or
    /// quadratic).
    has_cubic: bool,
    /// What making a form of it reuses.
    pub(super) halves: Halves,
}

impl Eight {
    #[inline(always)]
    fn of<L: Lanes>(l: L, rows: &[[f32; 8]; 8], shares: &[f32; 8]) -> Eight {
        let [ax, ay, bx, by, cx, cy, ex, ey] = l.columns(rows.each_ref());
        let share = l.load(shares);
        let b = [ax + share * (bx - ax), ay + share * (by - ay)];
        let c = [ex - share * (ex - cx), ey - share * (ey - cy)];
        Eight([ax, ay, b[0], b[1], c[0], c[1], ex, ey].map(|v| v.array()))
    }

    /// The points of its curves.
    #[inline(always)]
    pub fn load<L: Lanes>(&self, l: L) -> [[L::F; 2]; 4] {
        let [ax, ay, bx, by, cx, cy, ex, ey] = self.0.each_ref().map(|v| l.load(v));
        [[ax, ay], [bx, by], [cx, cy], [ex, ey]]
    }

    /// One of its curves.
    #[inline(always)]
    pub fn cubic(&self, lane: usize) -> [Point; 4] {
        let [ax, ay, bx, by, cx, cy, ex, ey] = self.0.each_ref().map(|v| v[lane]);
        [[ax, ay], [bx, by], [cx, cy], [ex, ey]]
    }
}

impl Trace {
    /// Makes it the contours of `commands`, each closed, without finding which
    /// may lie over one another. O(c) for c commands.
    pub(super) fn contours(&mut self, commands: impl IntoIterator<Item = Command>) {
        let mut pen = self.pen();
        for command in commands {
            match command {
                Command::Move([x, y]) => pen.move_to(x, y),
                Command::Line([x, y]) => pen.line_to(x, y),
                Command::Quad([bx, by], [x, y]) => pen.quad_to(bx, by, x, y),
                Command::Cubic([bx, by], [cx, cy], [x, y]) => pen.cubic_to(bx, by, cx, cy, x, y),
                Command::Close => pen.close(),
            }
        }
        pen.end();
    }

    /// Finds how far its contours' curves reach and which may lie over one another.
    /// O(c + n²) for c curves and n contours, at most [`COMPARED`] of them.
    pub(super) fn find(&mut self) {
        let cubics = self.has_cubic;
        at_level!(Kernel::chosen(), l => self.number(l, cubics));
    }

    /// Makes it the contours of `commands`, each closed. O(c + n²) for c
    /// commands and n contours, up to 64 of them.
    pub fn set(&mut self, commands: impl IntoIterator<Item = Command>) {
        self.contours(commands);
        self.find();
    }

    /// Makes it the closed contours of points, each of which ends before a number in
    /// `ends`. A point whose flag has its lowest bit is on its contour; any other is the
    /// control point of a quadratic curve between its neighbours, or midway to those that
    /// aren't on it either. O(p + n²) for p points and n contours, at most [`COMPARED`]
    /// of them.
    ///
    /// # Panics
    ///
    /// When there aren't eight more points and flags after the last.
    pub(crate) fn quads(&mut self, points: &mut [Point], flags: &mut [u8], ends: &[usize]) {
        self.begin();
        at_level!(Kernel::chosen(), l => {
            self.count = self.add_quads(l, points, flags, ends);
            self.number(l, false);
        });
    }

    /// Adds the curves of [`Trace::quads`] eight points at a time, and gives how many
    /// they are. O(p) for p points.
    #[inline(always)]
    fn add_quads<L: Lanes>(
        &mut self,
        l: L,
        points: &mut [Point],
        flags: &mut [u8],
        ends: &[usize],
    ) -> usize {
        let Trace {
            eights, contours, ..
        } = self;
        let mut pack = Pack::none(l);
        let (half, third) = (l.all(0.5), l.all(1.0 / 3.0));
        let middle = |a: L::F, b: L::F| (a + b) * half;
        // A bit for each of eight points from one on that is on its contour.
        let bits = |flags: &[u8], from: usize| {
            let flags = u64::from_le_bytes(flags[from..from + 8].try_into().expect("8 flags"));
            ((flags & 0x0101_0101_0101_0101).wrapping_mul(0x0102_0408_1020_4080) >> 56) as u8
        };
        // The x and the y of as many.
        let (even, upper) = (
            l.load_wholes(&[0, 2, 4, 6, 0, 2, 4, 6]),
            l.same(l.lanes(0xf0)),
        );
        let load = |points: &[Point], from: usize| {
            let (halves, _) = points[from..from + 8].as_flattened().as_chunks();
            let [p, q] = [0, 1].map(|half| l.load(&halves[half]));
            [even, even + l.wholes(1)].map(|lanes| p.pick(lanes).or(q.pick(lanes), upper))
        };
        let (back, lowest) = (l.load_wholes(&[7, 0, 1, 2, 3, 4, 5, 6]), l.same(l.lanes(1)));
        let (mut first, mut start) = (0, 0);
        for &end in ends {
            // The first point comes again after the last one.
            let next = (points[end], flags[end]);
            (points[end], flags[end]) = (points[first], flags[first]);
            // Where the curve of each point ends, the next one after that starts.
            let last = [points[end - 1], points[end]];
            let mut before = [0, 1].map(|axis| {
                l.all(match [flags[end - 1] & 1, flags[end] & 1] {
                    [1, _] => last[0][axis],
                    [_, 1] => last[1][axis],
                    _ => (last[0][axis] + last[1][axis]) * 0.5,
                })
            });
            for at in (first..end).step_by(8) {
                let (own, after) = (load(points, at), load(points, at + 1));
                let (on, then) = (bits(flags, at), bits(flags, at + 1));
                let some = 0xff >> 8_usize.saturating_sub(end - at);
                let [on_own, on_after] = [on, then].map(|some| l.same(l.lanes(some)));
                let share = (third + third).or(third, on_own);
                let axis = |axis: usize| {
                    let (own, after) = (own[axis], after[axis]);
                    let e = middle(own, after).or(after, on_after);
                    let joint = e.or(own, on_own).pick(back);
                    let a = joint.or(before[axis], lowest).or(own, on_own);
                    let (p, q) = (own.or(e, on_own), own.or(a, on_own));
                    ([a, a + share * (p - a), e - share * (e - q), e], joint)
                };
                let ([ax, bx, cx, ex], joint_x) = axis(0);
                let ([ay, by, cy, ey], joint_y) = axis(1);
                before = [joint_x, joint_y];
                // Between two points on it lies a line, unless they are one.
                let one = (ax.equal(ex) & ay.equal(ey)).signs() as u8;
                let some = some & (!on | then & !one);
                pack.add(l, [ax, ay, bx, by, cx, cy, ex, ey], some.into(), eights);
            }
            (points[end], flags[end]) = next;
            let count = 8 * eights.len() + pack.count;
            if count > start {
                contours.push(start..count);
            }
            (first, start) = (end, count);
        }
        // The last eight is filled with curves of no extent.
        pack.rest_at_start(l, eights);
        start
    }

    /// Finds how far its contours' curves reach and which may lie over one another.
    #[inline(always)]
    pub(super) fn number<L: Lanes>(&mut self, l: L, cubics: bool) {
        if let Some(extent) = self.extent {
            self.parts
                .number(l, &self.eights, &self.contours, extent.all(), cubics);
        } else {
            let extent = self
                .parts
                .number_with_extent(l, &self.eights, &self.contours, cubics);
            self.extent = Some(extent);
        }
    }

    /// Empties it, for the contours that a pen draws. O(1).
    #[inline(always)]
    pub(crate) fn pen(&mut self) -> Pen<'_> {
        self.begin();
        self.contours.push(0..0);
        Pen {
            trace: self,
            start: [0.0; 2],
            at: [0.0; 2],
            offset: [0.0; 2],
            commands: 0,
            open: false,
        }
    }

    /// Adds a curve by its points and share; see `rows`. O(1).
    #[inline(always)]
    fn put(&mut self, [a, b, c, e]: [Point; 4], share: f32) {
        let place = self.count % WAITING;
        self.rows[place] = [a[0], a[1], b[0], b[1], c[0], c[1], e[0], e[1]];
        self.shares[place] = share;
        self.count += 1;
        if place == WAITING - 1 {
            self.turn(WAITING);
        }
    }

    /// Adds the first `count` curves that wait, eights of them. O(1).
    #[inline(never)]
    fn turn(&mut self, count: usize) {
        if count == 0 {
            return;
        }
        room_for(&mut self.eights, count / 8);
        let rows = self.rows[..count].as_chunks().0.iter();
        let waiting = rows.zip(self.shares[..count].as_chunks().0);
        at_level!(Kernel::chosen(), l => {
            self.eights.extend(waiting.map(|(rows, shares)| Eight::of(l, rows, shares)));
        });
    }

    /// Heap bytes currently held by its reusable buffers. O(1).
    pub(crate) fn bytes_kept(&self) -> usize {
        self.eights.capacity() * std::mem::size_of::<Eight>()
            + self.contours.capacity() * std::mem::size_of::<Range<usize>>()
            + self.parts.bytes_kept()
    }

    /// Empties it, for curves that come one by one.
    pub fn begin(&mut self) {
        self.eights.clear();
        self.contours.clear();
        self.parts.clear();
        self.extent = None;
        self.count = 0;
        self.has_cubic = false;
    }

    /// Adds a straight line; see [`Trace::cubic`]. O(1).
    pub fn line(&mut self, a: Point, e: Point, part: u32) {
        let third = [0, 1].map(|axis| (e[axis] - a[axis]) * (1.0 / 3.0));
        let [b, c] = [
            [a[0] + third[0], a[1] + third[1]],
            [e[0] - third[0], e[1] - third[1]],
        ];
        self.cubic([a, b, c, e], part);
    }

    /// Adds a cubic of a part, whose number is 1 or more. What is added has to
    /// close: as many curves have to end at a point as begin there. Curves of
    /// one part never lie over one another, nor do those of two parts whose
    /// numbers are one apart. O(1).
    pub fn cubic(&mut self, points: [Point; 4], part: u32) {
        let lane = self.parts.numbers.len() % 8;
        self.extent = None;
        self.parts
            .numbers
            .push(part.min(super::mixed::MOST as u32) as u16);
        if lane == 0 {
            // Those that it lacks have no extent.
            let [x, y] = points[0].map(|v| [v; 8]);
            room_for(&mut self.eights, 1);
            self.eights.push(Eight([x, y, x, y, x, y, x, y]));
        }
        if let Some(Eight(rows)) = self.eights.last_mut() {
            for (row, v) in rows.iter_mut().zip(points.as_flattened()) {
                row[lane] = *v;
            }
        }
    }

    /// The curves in eights, the last one filled with curves of no extent.
    pub fn eights(&self) -> &[Eight] {
        &self.eights
    }

    /// What finding which curves may lie over one another took, about 100 instructions
    /// each. O(1).
    pub fn work(&self) -> u32 {
        self.parts.work
    }

    /// Whether its curves' parts have numbers.
    pub fn numbered(&self) -> bool {
        !self.parts.numbers.is_empty()
    }

    /// The numbers of the parts of its `at`th eight curves, 0 where there are none.
    pub fn parts(&self, at: usize) -> [i32; 8] {
        self.parts.of(at)
    }
}

/// Draws contours into a [`Trace`], each closed.
pub(crate) struct Pen<'a> {
    trace: &'a mut Trace,
    /// Where the contour started, and where the pen is.
    start: Point,
    at: Point,
    /// What is added to every point.
    offset: Point,
    /// How many commands came, as a [`crate::outline::Pen`] counts them, and whether
    /// a contour waits for its end.
    commands: usize,
    open: bool,
}

impl<'a> Pen<'a> {
    /// Fills the last eight with curves of no extent, without finding which may
    /// lie over one another. O(1).
    pub(super) fn end(mut self) -> &'a mut Trace {
        self.close();
        let trace = self.trace;
        trace.contours.pop_if(|last| last.start == last.end);
        let n = trace.count;
        if !n.is_multiple_of(8) {
            let pad = [trace.rows[0][0], trace.rows[0][1]];
            while !trace.count.is_multiple_of(8) {
                trace.put([pad; 4], 0.0);
            }
        }
        trace.turn(trace.count % WAITING);
        trace.count = n;
        trace
    }

    /// Fills the last eight with curves of no extent, and finds which curves may
    /// lie over one another. O(c + n²) for c curves and n contours, at most
    /// [`COMPARED`] of them.
    pub(crate) fn finish(self) {
        self.end().find();
    }

    #[inline(always)]
    fn moved(&self, x: f32, y: f32) -> Point {
        [x + self.offset[0], y + self.offset[1]]
    }
}

impl Sink for Pen<'_> {
    #[inline(always)]
    fn move_to(&mut self, x: f32, y: f32) {
        self.close();
        let count = self.trace.count;
        if self
            .trace
            .contours
            .last()
            .is_none_or(|last| !last.is_empty())
        {
            self.trace.contours.push(count..count);
        }
        self.start = self.moved(x, y);
        self.at = self.start;
        self.commands += 1;
        self.open = true;
    }

    #[inline(always)]
    fn line_to(&mut self, x: f32, y: f32) {
        let to = self.moved(x, y);
        if to != self.at {
            self.trace.put([self.at, to, self.at, to], 1.0 / 3.0);
            self.at = to;
        }
        self.commands += 1;
    }

    #[inline(always)]
    fn quad_to(&mut self, bx: f32, by: f32, x: f32, y: f32) {
        let (b, to) = (self.moved(bx, by), self.moved(x, y));
        self.trace.put([self.at, b, b, to], 2.0 / 3.0);
        self.at = to;
        self.commands += 1;
    }

    #[inline(always)]
    fn cubic_to(&mut self, bx: f32, by: f32, cx: f32, cy: f32, x: f32, y: f32) {
        let (b, c, to) = (self.moved(bx, by), self.moved(cx, cy), self.moved(x, y));
        self.trace.has_cubic = true;
        self.trace.put([self.at, b, c, to], 1.0);
        self.at = to;
        self.commands += 1;
    }

    #[inline(always)]
    fn close(&mut self) {
        if self.at != self.start {
            let line = [self.at, self.start, self.at, self.start];
            self.trace.put(line, 1.0 / 3.0);
            self.at = self.start;
        }
        if let Some(last) = self.trace.contours.last_mut() {
            last.end = self.trace.count;
        }
        self.commands += usize::from(self.open);
        self.open = false;
    }
}

impl CffSink for Pen<'_> {
    #[inline(always)]
    fn set_offset(&mut self, offset: Point) {
        self.offset = offset;
    }

    #[inline(always)]
    fn len(&self) -> usize {
        self.commands
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shader::interpret::Random;

    /// The curves of contours of points as a pen draws them, one by one.
    fn drawn(points: &[Point], flags: &[u8], ends: &[usize]) -> Trace {
        let (mut trace, mut from) = (Trace::default(), 0);
        let mut pen = trace.pen();
        for &end in ends {
            let (points, flags) = (&points[from..end], &flags[from..end]);
            let count = end - from;
            from = end;
            let on = |i: usize| flags[i % count] & 1 != 0;
            let middle = |i: usize, j: usize| {
                let [a, b] = [i, j].map(|i| points[i % count]);
                [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5]
            };
            for i in 0..count {
                let (before, point) = (i + count - 1, points[i]);
                let start = match (on(i), on(before)) {
                    (true, _) => point,
                    (_, true) => points[before % count],
                    _ => middle(before, i),
                };
                if i == 0 {
                    pen.move_to(start[0], start[1]);
                }
                let end = if on(i + 1) {
                    points[(i + 1) % count]
                } else {
                    middle(i, i + 1)
                };
                if !on(i) {
                    pen.quad_to(point[0], point[1], end[0], end[1]);
                } else if on(i + 1) && end != point {
                    pen.line_to(end[0], end[1]);
                }
            }
        }
        pen.finish();
        trace
    }

    #[test]
    fn takes_the_points_of_quadratic_contours_as_a_pen_draws_them() {
        let mut random = Random(11);
        for _ in 0..2_000 {
            let mut below = |bound: u64| random.below(bound);
            let mut ends = vec![0; 1 + below(4) as usize];
            let mut count = 0;
            for end in &mut ends {
                let most = if below(4) == 0 { 40 } else { 9 };
                count += 1 + below(most) as usize;
                *end = count;
            }
            // So few places that points often are the same.
            let mut points: Vec<Point> = (0..count + 8)
                .map(|_| [below(9) as f32, below(9) as f32])
                .collect();
            let mut flags: Vec<u8> = (0..count + 8).map(|_| below(256) as u8).collect();
            let (own_points, own_flags) = (points.clone(), flags.clone());
            let mut trace = Trace::default();
            trace.quads(&mut points, &mut flags, &ends);
            assert_eq!((&points, &flags), (&own_points, &own_flags));
            let one_by_one = drawn(&points, &flags, &ends);
            assert_eq!(trace.contours, one_by_one.contours);
            for i in 0..trace.contours.last().map_or(0, |last| last.end) {
                let [own, other] = [&trace, &one_by_one].map(|t| t.eights[i / 8].cubic(i % 8));
                assert_eq!(own, other, "curve {i}");
            }
            assert_eq!(trace.parts.numbers, one_by_one.parts.numbers);
        }
    }
}
