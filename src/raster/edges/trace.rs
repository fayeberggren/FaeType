//! Outlines as they come: every line and curve as a cubic, and which of them
//! may lie over one another.

use super::at_level;
use super::form::{Extent, Halves, Pack};
use super::lanes::{self, Floats, Lanes, VertFloats};
use super::parts::{Boxes, Parts};
use crate::outline::{Command, Sink};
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
#[repr(align(32))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Eight(pub [[f32; 8]; 8]);

/// The curves that wait to be turned into columns together.
const WAITING: usize = 64;

/// Elevation shares matching [`Eight::of`] for lines and quadratics.
pub(super) const THIRD: f32 = 1.0 / 3.0;
pub(super) const TWO_THIRDS: f32 = 2.0 / 3.0;

/// The curves of a figure, contour after contour, in the units they came in.
#[derive(Debug)]
pub struct Trace {
    pub(super) eights: Vec<Eight>,
    /// Which curves are a contour's, where they came as contours: some of each.
    contours: Vec<Range<usize>>,
    pub(super) parts: Parts,
    /// How far they reach, if that is known.
    pub(super) extent: Option<Extent>,
    /// Largest magnitude of any raw point before quadratic elevation.
    raw_max: f32,
    /// The last curves, up to 32 that aren't in `eights` yet:
    /// `[ax, ay, bx, by, cx, cy, ex, ey]` with a share s, for control points
    /// a + s (b − a) and e − s (e − c).
    rows: [[f32; 8]; WAITING],
    shares: [f32; WAITING],
    /// How many came in all.
    count: usize,
    /// How many [`Command`]s an outline emission produces for this trace.
    commands: usize,
    /// Whether any curve added to the current trace is a cubic (not a line or
    /// quadratic).
    has_cubic: bool,
    /// What making a form of it reuses.
    pub(super) halves: Halves,
}

impl Default for Trace {
    fn default() -> Self {
        Trace {
            eights: Vec::new(),
            contours: Vec::new(),
            parts: Parts::default(),
            extent: None,
            raw_max: 0.0,
            rows: [[0.0; 8]; WAITING],
            shares: [0.0; WAITING],
            count: 0,
            commands: 0,
            has_cubic: false,
            halves: Halves::default(),
        }
    }
}

impl Eight {
    #[inline(always)]
    fn of<L: Lanes>(
        l: L,
        rows: &[[f32; 8]; 8],
        shares: &[f32; 8],
        abs_mask: L::F,
    ) -> (Eight, L::F) {
        let [ax, ay, bx, by, cx, cy, ex, ey] = l.columns(lanes::make(|i| &rows[i]));
        let share = l.load(shares);
        let b = [ax + share * (bx - ax), ay + share * (by - ay)];
        let c = [ex - share * (ex - cx), ey - share * (ey - cy)];
        let mag = (bx & abs_mask).max(by & abs_mask);
        (
            Eight([
                ax.array(),
                ay.array(),
                b[0].array(),
                b[1].array(),
                c[0].array(),
                c[1].array(),
                ex.array(),
                ey.array(),
            ]),
            mag,
        )
    }

    /// The points of its curves.
    #[inline(always)]
    pub fn load<L: Lanes>(&self, l: L) -> [[L::F; 2]; 4] {
        [
            [l.load(&self.0[0]), l.load(&self.0[1])],
            [l.load(&self.0[2]), l.load(&self.0[3])],
            [l.load(&self.0[4]), l.load(&self.0[5])],
            [l.load(&self.0[6]), l.load(&self.0[7])],
        ]
    }

    /// One of its curves.
    #[inline(always)]
    pub fn cubic(&self, lane: usize) -> [Point; 4] {
        let r = &self.0;
        [
            [r[0][lane], r[1][lane]],
            [r[2][lane], r[3][lane]],
            [r[4][lane], r[5][lane]],
            [r[6][lane], r[7][lane]],
        ]
    }
}

impl Trace {
    /// Makes it the contours of `commands`, each closed, without finding which
    /// may lie over one another. O(c) for c commands.
    pub fn contours(&mut self, commands: impl IntoIterator<Item = Command>) {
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

    /// Makes it the contours of `commands`, each closed. O(c + n²) for c
    /// commands and n contours, up to 64 of them.
    pub fn set(&mut self, commands: impl IntoIterator<Item = Command>) {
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
        pen.finish();
    }

    /// Makes it the closed contours of points, each of which ends before a number in
    /// `ends`. A point whose flag has its lowest bit is on its contour; any other is the
    /// control point of a quadratic curve between its neighbours, or midway to those that
    /// aren't on it either. O(p + n²) for p points and n contours, up to 64
    /// of them.
    ///
    /// # Panics
    ///
    /// When there aren't eight more points and flags after the last.
    #[cfg(test)]
    pub(crate) fn quads(&mut self, points: &mut [Point], flags: &mut [u8], ends: &[usize]) {
        self.quads_with(points, flags, ends, true);
    }

    /// Makes it the closed contours of points, each of which ends before a
    /// number in `ends`, skipping overlap numbering when `number` is false
    /// because the caller holds a clean-contour certificate for this outline.
    /// O(p + n²) when numbering, else O(p), for p points and n contours.
    pub(crate) fn quads_with(
        &mut self,
        points: &mut [Point],
        flags: &mut [u8],
        ends: &[usize],
        number: bool,
    ) {
        self.begin();
        at_level!(Kernel::chosen(), l => {
            let (count, commands) = self.add_quads(l, points, flags, ends);
            self.count = count;
            self.commands = commands;
            if number {
                self.number(l, false);
            }
        });
    }

    /// Adds the curves of [`Trace::quads_with`] eight points at a time, and gives how many
    /// curves they are and how many [`Command`]s [`crate::outline::glyf::outline`]
    /// emits for them. O(p) for p points.
    #[inline(always)]
    fn add_quads<L: Lanes>(
        &mut self,
        l: L,
        points: &mut [Point],
        flags: &mut [u8],
        ends: &[usize],
    ) -> (usize, usize) {
        let Trace {
            eights,
            contours,
            halves,
            ..
        } = self;
        let mut pack = Pack::new(&mut halves.pack);
        let (half, third) = (l.all(0.5), l.all(1.0 / 3.0));
        let abs_mask = l.all(f32::from_bits(0x7fff_ffff));
        let mut max_raw = l.all(0.0);
        let (mut first, mut start, mut commands) = (0, 0, 0);
        for &end in ends {
            if end > first {
                commands += 2;
            }
            // The first point comes again after the last one.
            let next = (points[end], flags[end]);
            (points[end], flags[end]) = (points[first], flags[first]);
            // Where the curve of each point ends, the next one after that starts.
            let last = [points[end - 1], points[end]];
            let mut before = [
                l.all(match [flags[end - 1] & 1, flags[end] & 1] {
                    [1, _] => last[0][0],
                    [_, 1] => last[1][0],
                    _ => (last[0][0] + last[1][0]) * 0.5,
                }),
                l.all(match [flags[end - 1] & 1, flags[end] & 1] {
                    [1, _] => last[0][1],
                    [_, 1] => last[1][1],
                    _ => (last[0][1] + last[1][1]) * 0.5,
                }),
            ];
            for at in (first..end).step_by(8) {
                let (h0, _) = points[at..at + 8].as_flattened().as_chunks();
                let own = l.deinterleave(&h0[0], &h0[1]);
                let (h1, _) = points[at + 1..at + 9].as_flattened().as_chunks();
                let after = l.deinterleave(&h1[0], &h1[1]);
                let f0 = u64::from_le_bytes(flags[at..at + 8].try_into().expect("8 flags"));
                let on =
                    ((f0 & 0x0101_0101_0101_0101).wrapping_mul(0x0102_0408_1020_4080) >> 56) as u8;
                let f1 = u64::from_le_bytes(flags[at + 1..at + 9].try_into().expect("8 flags"));
                let then =
                    ((f1 & 0x0101_0101_0101_0101).wrapping_mul(0x0102_0408_1020_4080) >> 56) as u8;
                let some = 0xff >> 8_usize.saturating_sub(end - at);
                commands += (some & (!on | then)).count_ones() as usize;
                let mag = (own[0] & abs_mask).max(own[1] & abs_mask);
                let mag = if some == 0xff {
                    mag
                } else {
                    l.all(0.0).or(mag, l.same(l.lanes(some)))
                };
                max_raw = max_raw.max(mag);
                let (on_own, on_after) = (l.same(l.lanes(on)), l.same(l.lanes(then)));
                let share = (third + third).or(third, on_own);
                let ex = ((own[0] + after[0]) * half).or(after[0], on_after);
                let joint_x = ex.or(own[0], on_own);
                let ax = joint_x.prev(before[0]).or(own[0], on_own);
                let (px, qx) = (own[0].or(ex, on_own), own[0].or(ax, on_own));
                let (bx, cx) = (ax + share * (px - ax), ex - share * (ex - qx));
                let ey = ((own[1] + after[1]) * half).or(after[1], on_after);
                let joint_y = ey.or(own[1], on_own);
                let ay = joint_y.prev(before[1]).or(own[1], on_own);
                let (py, qy) = (own[1].or(ey, on_own), own[1].or(ay, on_own));
                let (by, cy) = (ay + share * (py - ay), ey - share * (ey - qy));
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
        self.raw_max = max_raw.array().into_iter().fold(self.raw_max, f32::max);
        (start, commands)
    }

    /// Finds how far its contours' curves reach and which may lie over one another.
    /// O(c + n²) for c curves and n contours, up to 64 of them (or O(c) past that).
    #[inline(always)]
    pub(super) fn number<L: Lanes>(&mut self, l: L, cubics: bool) {
        let extent =
            self.parts
                .number_or_extent(l, &self.eights, &self.contours, self.extent, cubics);
        self.extent = Some(extent);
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

    /// Turns the first `count` waiting curves into column-major `Eight`s at
    /// SIMD level `l`. O(count).
    #[inline(always)]
    fn turn_in<L: Lanes>(&mut self, l: L, count: usize) {
        if count == 0 {
            return;
        }
        room_for(&mut self.eights, count / 8);
        let abs_mask = l.all(f32::from_bits(0x7fff_ffff));
        let mut max_raw = l.all(0.0);
        let rows = self.rows[..count].as_chunks().0;
        let shares = self.shares[..count].as_chunks().0;
        for (rows, shares) in rows.iter().zip(shares) {
            let (eight, mag) = Eight::of(l, rows, shares, abs_mask);
            self.eights.push(eight);
            max_raw = max_raw.max(mag);
        }
        self.raw_max = max_raw.array().into_iter().fold(self.raw_max, f32::max);
    }

    /// Adds the first `count` curves that wait, eights of them. O(count).
    #[inline(never)]
    fn turn(&mut self, count: usize) {
        if count == 0 {
            return;
        }
        at_level!(Kernel::chosen(), l => self.turn_in(l, count));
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
        self.raw_max = 0.0;
        self.count = 0;
        self.commands = 0;
        self.has_cubic = false;
    }

    /// Loads a planarised, overlap-free glyph outline without numbering or
    /// rescanning its extent. O(c) for `c` output curves.
    pub(crate) fn set_planar(&mut self, glyph: &super::planar::PlanarGlyph) {
        self.eights.clear();
        self.contours.clear();
        self.parts.clear();
        self.extent = None;
        self.raw_max = glyph.raw_max;
        self.has_cubic = !glyph.cubics.is_empty();
        let total = glyph.curve_count();
        self.count = total;
        self.commands = total;
        if total == 0 {
            return;
        }
        let n_eights = total.div_ceil(8);
        room_for(&mut self.eights, n_eights);
        let pad = if let Some(&[ax, ay, ..]) = glyph.lines.first() {
            [ax, ay]
        } else if let Some(&[ax, ay, ..]) = glyph.quads.first() {
            [ax, ay]
        } else {
            let [ax, ay, ..] = glyph.cubics[0];
            [ax, ay]
        };
        let mut cur = [[0.0f32; 8]; 8];
        let mut lane = 0usize;
        let mut push_curve =
            |ax: f32, ay: f32, bx: f32, by: f32, cx: f32, cy: f32, ex: f32, ey: f32| {
                cur[0][lane] = ax;
                cur[1][lane] = ay;
                cur[2][lane] = bx;
                cur[3][lane] = by;
                cur[4][lane] = cx;
                cur[5][lane] = cy;
                cur[6][lane] = ex;
                cur[7][lane] = ey;
                lane += 1;
                if lane == 8 {
                    self.eights.push(Eight(cur));
                    lane = 0;
                }
            };
        for &[ax, ay, ex, ey] in &*glyph.lines {
            let bx = ax + THIRD * (ex - ax);
            let by = ay + THIRD * (ey - ay);
            let cx = ex - THIRD * (ex - ax);
            let cy = ey - THIRD * (ey - ay);
            push_curve(ax, ay, bx, by, cx, cy, ex, ey);
        }
        for &[ax, ay, qx, qy, ex, ey] in &*glyph.quads {
            let bx = ax + TWO_THIRDS * (qx - ax);
            let by = ay + TWO_THIRDS * (qy - ay);
            let cx = ex - TWO_THIRDS * (ex - qx);
            let cy = ey - TWO_THIRDS * (ey - qy);
            push_curve(ax, ay, bx, by, cx, cy, ex, ey);
        }
        for &[ax, ay, bx, by, cx, cy, ex, ey] in &*glyph.cubics {
            push_curve(ax, ay, bx, by, cx, cy, ex, ey);
        }
        if lane > 0 {
            while lane < 8 {
                cur[0][lane] = pad[0];
                cur[1][lane] = pad[1];
                cur[2][lane] = pad[0];
                cur[3][lane] = pad[1];
                cur[4][lane] = pad[0];
                cur[5][lane] = pad[1];
                cur[6][lane] = pad[0];
                cur[7][lane] = pad[1];
                lane += 1;
            }
            self.eights.push(Eight(cur));
        }
        self.extent = Some(glyph.extent);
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

    /// Control-point bounds in font units if non-empty and all raw and elevated
    /// coordinates are finite and within `limit`. O(1).
    pub(crate) fn bounds_within(&self, limit: f32) -> Option<[f64; 4]> {
        bounds_within(self.extent, self.raw_max, limit)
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
    /// How many commands came, as a [`crate::outline::Pen`] counts them, and whether
    /// a contour waits for its end.
    commands: usize,
    open: bool,
}

impl<'a> Pen<'a> {
    /// Closes the open contour and pads the final partial eight in `rows`
    /// without dispatching SIMD yet, returning the pending curve count. O(1).
    #[inline(always)]
    fn close_and_pad(mut self) -> (&'a mut Trace, usize) {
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
        let pending = trace.count % WAITING;
        trace.count = n;
        trace.commands = self.commands;
        (trace, pending)
    }

    /// Fills the last eight with curves of no extent, without finding which may
    /// lie over one another. O(1).
    pub(super) fn end(self) -> &'a mut Trace {
        let (trace, pending) = self.close_and_pad();
        trace.turn(pending);
        trace
    }

    /// Fills the last eight with curves of no extent, and finds which curves may
    /// lie over one another in a single SIMD level dispatch. O(c + n²) for c
    /// curves and n contours, up to 64 of them.
    pub(crate) fn finish(self) {
        let (trace, pending) = self.close_and_pad();
        let cubics = trace.has_cubic;
        at_level!(Kernel::chosen(), l => {
            trace.turn_in(l, pending);
            trace.number(l, cubics);
        });
    }

    /// Fills the last eight with curves of no extent without overlap numbering.
    /// O(1).
    pub(crate) fn finish_unnumbered(self) {
        self.end();
    }

    /// How many commands have been emitted into this pen. O(1).
    #[inline(always)]
    pub(crate) fn len(&self) -> usize {
        self.commands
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
        self.start = [x, y];
        self.at = self.start;
        self.commands += 1;
        self.open = true;
    }

    #[inline(always)]
    fn line_to(&mut self, x: f32, y: f32) {
        let to = [x, y];
        if to != self.at {
            self.trace.put([self.at, to, self.at, to], 1.0 / 3.0);
            self.at = to;
        }
        self.commands += 1;
    }

    #[inline(always)]
    fn quad_to(&mut self, bx: f32, by: f32, x: f32, y: f32) {
        let (b, to) = ([bx, by], [x, y]);
        self.trace.put([self.at, b, b, to], 2.0 / 3.0);
        self.at = to;
        self.commands += 1;
    }

    #[inline(always)]
    fn cubic_to(&mut self, bx: f32, by: f32, cx: f32, cy: f32, x: f32, y: f32) {
        let (b, c, to) = ([bx, by], [cx, cy], [x, y]);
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

/// Returns `extent` bounds when finite and both elevated control points and
/// raw pre-elevation points lie within `±limit`. O(1).
fn bounds_within(extent: Option<Extent>, raw_max: f32, limit: f32) -> Option<[f64; 4]> {
    let extent = extent.filter(|e| e.whole)?;
    if !raw_max.is_finite() || raw_max > limit {
        return None;
    }
    let all = extent.all();
    if all.iter().all(|v| v.abs() <= limit) {
        Some(all.map(f64::from))
    } else {
        None
    }
}

/// A traced, numbered outline saved in a [`TraceArena`] for reuse across
/// transforms without re-decoding or re-numbering.
#[derive(Clone, Debug)]
pub(crate) struct SavedTrace {
    pub(crate) eights: Range<usize>,
    numbers: Range<usize>,
    boxes: Range<usize>,
    extent: Option<Extent>,
    raw_max: f32,
    pub(crate) commands: usize,
}

impl SavedTrace {
    /// Control-point bounds in font units if non-empty and all raw and elevated
    /// coordinates are finite and within `limit`. O(1).
    pub(crate) fn bounds_within(&self, limit: f32) -> Option<[f64; 4]> {
        bounds_within(self.extent, self.raw_max, limit)
    }
}

/// Flat arena storing traced outlines for reuse across transforms.
#[derive(Debug, Default)]
pub(crate) struct TraceArena {
    eights: Vec<Eight>,
    numbers: Vec<u16>,
    boxes: Vec<Boxes>,
}

impl TraceArena {
    /// Empties stored traces while keeping allocated capacity for reuse. O(1).
    pub(crate) fn clear(&mut self) {
        self.eights.clear();
        self.numbers.clear();
        self.boxes.clear();
    }

    /// Heap bytes currently held by the arena's buffers. O(1).
    pub(crate) fn bytes_kept(&self) -> usize {
        self.eights.capacity() * std::mem::size_of::<Eight>()
            + self.numbers.capacity() * std::mem::size_of::<u16>()
            + self.boxes.capacity() * std::mem::size_of::<Boxes>()
    }

    /// Saves the traced curves, extent, and part numbering of `trace`.
    /// O(e + n) for e eights and n numbered curves.
    pub(crate) fn save(&mut self, trace: &Trace) -> SavedTrace {
        let e0 = self.eights.len();
        self.eights.extend_from_slice(&trace.eights);
        let n0 = self.numbers.len();
        let b0 = self.boxes.len();
        if trace.numbered() {
            self.numbers.extend_from_slice(&trace.parts.numbers);
            self.boxes.extend_from_slice(&trace.parts.boxes);
        }
        SavedTrace {
            eights: e0..self.eights.len(),
            numbers: n0..self.numbers.len(),
            boxes: b0..self.boxes.len(),
            extent: trace.extent,
            raw_max: trace.raw_max,
            commands: trace.commands,
        }
    }

    /// Loads `saved` into `trace` so [`super::Shape::set`] can transform it.
    /// O(e + n) for e eights and n numbered curves.
    pub(crate) fn load(&self, saved: &SavedTrace, trace: &mut Trace) {
        trace.eights.clear();
        trace
            .eights
            .extend_from_slice(&self.eights[saved.eights.clone()]);
        trace.extent = saved.extent;
        trace.raw_max = saved.raw_max;
        trace.parts.numbers.clear();
        trace.parts.boxes.clear();
        if !saved.numbers.is_empty() {
            trace
                .parts
                .numbers
                .extend_from_slice(&self.numbers[saved.numbers.clone()]);
            trace
                .parts
                .boxes
                .extend_from_slice(&self.boxes[saved.boxes.clone()]);
        }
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

    #[test]
    fn bounds_within_catches_out_of_limit_quadratic_off_curve_point() {
        let mut points = vec![
            [65_535.0, 0.0],
            [-70_000.0, 0.0],
            [65_535.0, 0.0],
            [0.0; 2],
            [0.0; 2],
            [0.0; 2],
            [0.0; 2],
            [0.0; 2],
            [0.0; 2],
            [0.0; 2],
            [0.0; 2],
        ];
        let mut flags = vec![1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0];
        let mut trace = Trace::default();
        trace.quads(&mut points, &mut flags, &[3]);
        assert!(trace.bounds_within(65_535.0).is_none());
        let mut arena = TraceArena::default();
        let saved = arena.save(&trace);
        assert!(saved.bounds_within(65_535.0).is_none());

        let mut pen_trace = Trace::default();
        let mut pen = pen_trace.pen();
        pen.move_to(65_535.0, 0.0);
        pen.quad_to(-70_000.0, 0.0, 65_535.0, 0.0);
        pen.finish();
        assert!(pen_trace.bounds_within(65_535.0).is_none());
    }
}
