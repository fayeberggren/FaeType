//! Flattening outlines into the path renderer's polygons
//! (`docs/design.md`, Rasterisation, step 2).
//!
//! Commands in device pixels become closed polygons of points in 24.8
//! fixed point, [`UNIT`]s of 1/256 px, within [`TOLERANCE`]. A Bézier
//! curve of degree d is cut into n pieces of equal parameter step,
//!
//! n = ⌈√(d (d − 1) M / (8 tol))⌉, M = maxᵢ |Pᵢ₊₂ − 2 Pᵢ₊₁ + Pᵢ|,
//!
//! the largest second difference of its control points (Wang's formula),
//! and its points at parameters i / n are joined by chords;
//! `quad_points` and `cubic_points` do the same at any tolerance for
//! the stroker. Each contour is closed implicitly, and repeated points,
//! which would be zero-length lines, are dropped.
//!
//! **Why each chord stays within tol of its piece.** On a piece from
//! parameter a to b = a + 1/n, let L(t) be the chord's point at the same
//! parameter, linear from C(a) to C(b). The difference e(t) = C(t) − L(t)
//! is 0 at a and b and has e'' = C'', so
//!
//! e(t) = −∫ₐᵇ G(t, s) C''(s) ds, G(t, s) = n (min(s, t) − a)(b − max(s, t)) ≥ 0,
//!
//! and as ∫ₐᵇ G(t, s) ds = (t − a)(b − t) / 2 ≤ 1 / (8 n²),
//! |e(t)| ≤ max |C''| / (8 n²). The second derivative of a curve of
//! degree d is d (d − 1) times a convex combination of its control points'
//! second differences, so max |C''| ≤ d (d − 1) M, and with n as above
//! |e(t)| ≤ tol. Each point of a piece is thus within tol of its chord's
//! point at the same parameter and each point of a chord within tol of the
//! curve's: the polyline and the curve lie within tol of each other.
//!
//! n and the points are computed in `f64`, which adds less than 2⁻²⁰ px
//! to that bound within the coordinate limit, and each point is rounded to
//! the nearest raster unit, at most √2/512 px away. A curve is flattened
//! with its control points clamped to the coordinate limit.

use super::outline::{Command, Point};
use super::raster::{Line, UNIT};
use super::simd::Kernel;

/// The flattening tolerance in device pixels.
pub const TOLERANCE: f64 = 1.0 / 16.0;

/// The largest coordinate magnitude kept, in raster units: 2³⁰, 2²² px,
/// so 24.8 coordinates and their differences fit 32 bits.
const LIMIT: f64 = (1u32 << 30) as f64;

/// The most pieces one curve is cut into, which a curve within the
/// coordinate limit, at most about 2¹⁴ pieces at [`TOLERANCE`], never
/// reaches.
const MAX_PIECES: usize = 1 << 16;

/// Closed polygons in raster units: their points, and the exclusive end
/// of each contour in them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Polygons {
    pub points: Vec<[i32; 2]>,
    pub ends: Vec<usize>,
}

impl Polygons {
    pub fn clear(&mut self) {
        self.points.clear();
        self.ends.clear();
    }

    /// Each contour as a slice of points.
    pub fn contours(&self) -> impl Iterator<Item = &[[i32; 2]]> {
        let mut start = 0;
        self.ends.iter().map(move |&end| {
            let contour = &self.points[start..end];
            start = end;
            contour
        })
    }

    /// The least and greatest x and y of the points, `None` without any.
    /// O(p).
    pub fn bounds(&self) -> Option<[i32; 4]> {
        let first = *self.points.first()?;
        Some(self.points.iter().fold(
            [first[0], first[1], first[0], first[1]],
            |[x0, y0, x1, y1], &[x, y]| [x0.min(x), y0.min(y), x1.max(x), y1.max(y)],
        ))
    }

    /// Appends every edge, moved by −`origin` units and scaled by `factor`,
    /// to `out`, each split within the rasterizer's extent, stopping once
    /// the work of walking the lines
    /// ([`line_work`](crate::raster::line_work)) passes `limit`, for edges
    /// whose extent untrusted data sets: that work, `None` when it stopped,
    /// `out` then holding the lines so far; made through the CPU's
    /// [lines kernel](crate::simd::Kernel::lines). O(p + min(n, limit)) for
    /// p points and n lines.
    pub fn lines_within(
        &self,
        origin: [i32; 2],
        factor: i32,
        out: &mut Vec<Line>,
        limit: u64,
    ) -> Option<u64> {
        Kernel::chosen().lines(&self.points, &self.ends, origin, factor, out, limit)
    }
}

/// Appends `commands`, in device pixels, to `out` as polygons. O(c + n)
/// for c commands and n points sampled, kept or dropped as repeats.
pub fn flatten(commands: &[Command], out: &mut Polygons) {
    flatten_within(commands, out, usize::MAX);
}

/// The most pieces for which [`flatten_within`] evaluates a curve by `f64`
/// forward differencing before falling back to Horner evaluation: within 256
/// steps, `f64` drift stays below 10⁻¹⁰ px.
const FORWARD_MAX: usize = 256;

/// Squared second-difference thresholds in raster units² at [`TOLERANCE`]
/// (16 raster units): a quadratic with `m2 ≤ QUAD_ONE` takes 1 piece,
/// `QUAD_TWO` 2, `QUAD_THREE` 3, `QUAD_FOUR` 4; a cubic likewise.
const QUAD_ONE: f64 = 4_096.0;
const QUAD_TWO: f64 = 65_536.0;
const QUAD_THREE: f64 = 331_776.0;
const QUAD_FOUR: f64 = 1_048_576.0;
const CUBIC_ONE: f64 = 455.111_111_111_111;
const CUBIC_TWO: f64 = 7_281.777_777_777_776;
const CUBIC_THREE: f64 = 36_864.0;
const CUBIC_FOUR: f64 = 116_508.444_444_444_44;
const INV_9: f64 = 1.0 / 9.0;
const INV_27: f64 = 1.0 / 27.0;

/// Sentinel for [`Flattener::open`] when no contour is open.
const CLOSED: usize = usize::MAX;

/// Incremental flattener that accepts commands in clamped `f64` raster units
/// (`1/256 px`, within ±[`LIMIT`]) and appends polygons to `out` within a
/// sample `limit`, matching [`flatten_within`] bit for bit.
pub(crate) struct Flattener<'a> {
    out: &'a mut Polygons,
    room: usize,
    limit: usize,
    start: [f64; 2],
    current: [f64; 2],
    open: usize,
    last: u64,
    overflowed: bool,
}

impl<'a> Flattener<'a> {
    /// Starts flattening into `out` with at most `limit` sampled points. O(1).
    #[inline(always)]
    pub(crate) fn new(out: &'a mut Polygons, limit: usize) -> Self {
        Self {
            out,
            room: limit,
            limit,
            start: [0.0, 0.0],
            current: [0.0, 0.0],
            open: CLOSED,
            last: 0,
            overflowed: false,
        }
    }

    /// Whether the sample limit has already been exceeded. O(1).
    #[inline(always)]
    pub(crate) fn overflowed(&self) -> bool {
        self.overflowed
    }

    /// Starts a new contour at `p` in clamped raster units. O(1).
    #[inline(always)]
    pub(crate) fn move_to_units(&mut self, p: [f64; 2]) {
        if self.overflowed {
            return;
        }
        if self.open != CLOSED {
            end_contour(&mut self.out.points, &mut self.out.ends, self.open);
        }
        self.start = p;
        self.current = p;
        self.open = self.out.points.len();
        if self.room == 0 {
            self.overflowed = true;
            return;
        }
        self.room -= 1;
        let packed = round_pack(p);
        self.last = packed;
        self.out.points.push(unpack(packed));
    }

    /// Appends a line to `p` in clamped raster units. O(1).
    #[inline(always)]
    pub(crate) fn line_to_units(&mut self, p: [f64; 2]) {
        if self.overflowed {
            return;
        }
        if self.open == CLOSED && !self.begin_open() {
            return;
        }
        self.current = p;
        if self.room == 0 {
            self.overflowed = true;
            return;
        }
        self.room -= 1;
        keep_f64(&mut self.out.points, &mut self.last, p);
    }

    /// Appends a quadratic curve through `c` to `p` in clamped raster units.
    /// O(min(n, room)) for its n pieces.
    #[inline(always)]
    pub(crate) fn quad_to_units(&mut self, c: [f64; 2], p: [f64; 2]) {
        if self.overflowed {
            return;
        }
        if self.open == CLOSED && !self.begin_open() {
            return;
        }
        let p0 = std::mem::replace(&mut self.current, p);
        if flatten_quad(
            &mut self.out.points,
            &mut self.last,
            &mut self.room,
            p0,
            c,
            p,
        )
        .is_none()
        {
            self.overflowed = true;
        }
    }

    /// Appends a cubic curve through `c0` and `c1` to `p` in clamped raster
    /// units. O(min(n, room)) for its n pieces.
    #[inline(always)]
    pub(crate) fn cubic_to_units(&mut self, c0: [f64; 2], c1: [f64; 2], p: [f64; 2]) {
        if self.overflowed {
            return;
        }
        if self.open == CLOSED && !self.begin_open() {
            return;
        }
        let p0 = std::mem::replace(&mut self.current, p);
        if flatten_cubic(
            &mut self.out.points,
            &mut self.last,
            &mut self.room,
            p0,
            c0,
            c1,
            p,
        )
        .is_none()
        {
            self.overflowed = true;
        }
    }

    /// Closes the current contour, if any. O(1).
    #[inline(always)]
    pub(crate) fn close(&mut self) {
        if self.overflowed {
            return;
        }
        if self.open != CLOSED {
            let first = self.open;
            self.open = CLOSED;
            end_contour(&mut self.out.points, &mut self.out.ends, first);
            self.current = self.start;
        }
    }

    /// Finishes flattening, closing any open contour; returns the number of
    /// sampled points, or `None` if the limit was exceeded. O(1).
    #[inline(always)]
    pub(crate) fn finish(self) -> Option<usize> {
        if self.overflowed {
            return None;
        }
        if self.open != CLOSED {
            end_contour(&mut self.out.points, &mut self.out.ends, self.open);
        }
        Some(self.limit - self.room)
    }

    /// Cold path: opens a contour at `self.current` when a drawing command
    /// arrives without a prior move. O(1).
    #[cold]
    #[inline(never)]
    fn begin_open(&mut self) -> bool {
        self.open = self.out.points.len();
        self.start = self.current;
        if self.room == 0 {
            self.overflowed = true;
            return false;
        }
        self.room -= 1;
        let packed = round_pack(self.current);
        self.last = packed;
        self.out.points.push(unpack(packed));
        true
    }
}

/// [`flatten`], stopping once it would sample more than `limit` points,
/// whether it keeps them or drops them as repeats, for paths whose size
/// untrusted data sets: the points sampled, `None` when it stopped, `out`
/// then holding the points sampled within the limit, as the whole
/// flattening's first. O(c + min(n, limit)) for c commands and n points it
/// would sample.
pub fn flatten_within(commands: &[Command], out: &mut Polygons, limit: usize) -> Option<usize> {
    let Polygons { points, ends } = out;
    // The samples the limit leaves; the start of the open contour in
    // raster units and in the points, none when no contour is open; the
    // current point; and the last point kept packed into one u64 so
    // duplicate checks keep it in a single GP register.
    let mut room = limit;
    let (mut start, mut current) = ([0.0, 0.0], [0.0, 0.0]);
    let mut open = None;
    let mut last = 0u64;
    for command in commands {
        match *command {
            Command::Move(p) => {
                if let Some(first) = open {
                    end_contour(points, ends, first);
                }
                let p = units(p);
                (start, current, open) = (p, p, Some(points.len()));
                if room == 0 {
                    return None;
                }
                room -= 1;
                let packed = round_pack(p);
                last = packed;
                points.push(unpack(packed));
            }
            Command::Line(p) => {
                let p = units(p);
                if open.is_none() {
                    begin(points, &mut open, &mut start, current, &mut room, &mut last)?;
                }
                current = p;
                if room == 0 {
                    return None;
                }
                room -= 1;
                keep_f64(points, &mut last, p);
            }
            Command::Quad(c, p) => {
                let (c, p) = (units(c), units(p));
                if open.is_none() {
                    begin(points, &mut open, &mut start, current, &mut room, &mut last)?;
                }
                let p0 = std::mem::replace(&mut current, p);
                flatten_quad(points, &mut last, &mut room, p0, c, p)?;
            }
            Command::Cubic(c0, c1, p) => {
                let (c0, c1, p) = (units(c0), units(c1), units(p));
                if open.is_none() {
                    begin(points, &mut open, &mut start, current, &mut room, &mut last)?;
                }
                let p0 = std::mem::replace(&mut current, p);
                flatten_cubic(points, &mut last, &mut room, p0, c0, c1, p)?;
            }
            Command::Close => {
                if let Some(first) = open.take() {
                    end_contour(points, ends, first);
                    current = start;
                }
            }
        }
    }
    if let Some(first) = open {
        end_contour(points, ends, first);
    }
    Some(limit - room)
}

/// Flattens one quadratic curve `(p0, p1, p2)` in raster units into `points`
/// at [`TOLERANCE`], using direct formulas for 1–4 pieces, `f64` forward
/// differencing up to [`FORWARD_MAX`] pieces, and Horner evaluation beyond.
/// O(min(n, room)) for its n pieces.
#[inline(always)]
fn flatten_quad(
    points: &mut Vec<[i32; 2]>,
    last: &mut u64,
    room: &mut usize,
    p0: [f64; 2],
    p1: [f64; 2],
    p2: [f64; 2],
) -> Option<()> {
    let a = [p0[0] - 2.0 * p1[0] + p2[0], p0[1] - 2.0 * p1[1] + p2[1]];
    let m2 = a[0] * a[0] + a[1] * a[1];
    if m2 <= QUAD_ONE || (p2[0] - p0[0]) * a[1] == (p2[1] - p0[1]) * a[0] {
        if *room == 0 {
            return None;
        }
        *room -= 1;
        keep_f64(points, last, p2);
        return Some(());
    }
    if m2 <= QUAD_TWO {
        let mid = [
            0.25 * (p0[0] + p2[0]) + 0.5 * p1[0],
            0.25 * (p0[1] + p2[1]) + 0.5 * p1[1],
        ];
        if *room < 2 {
            if *room == 1 {
                keep_f64(points, last, mid);
            }
            return None;
        }
        *room -= 2;
        keep_f64(points, last, mid);
        keep_f64(points, last, p2);
        return Some(());
    }
    if m2 <= QUAD_THREE {
        let p_1 = [
            (4.0 * (p0[0] + p1[0]) + p2[0]) * INV_9,
            (4.0 * (p0[1] + p1[1]) + p2[1]) * INV_9,
        ];
        let p_2 = [
            (p0[0] + 4.0 * (p1[0] + p2[0])) * INV_9,
            (p0[1] + 4.0 * (p1[1] + p2[1])) * INV_9,
        ];
        if *room < 3 {
            let pts = [p_1, p_2];
            for &pt in &pts[..(*room).min(2)] {
                keep_f64(points, last, pt);
            }
            return None;
        }
        *room -= 3;
        keep_f64(points, last, p_1);
        keep_f64(points, last, p_2);
        keep_f64(points, last, p2);
        return Some(());
    }
    if m2 <= QUAD_FOUR {
        let p_1 = [
            (9.0 * p0[0] + 6.0 * p1[0] + p2[0]) * 0.0625,
            (9.0 * p0[1] + 6.0 * p1[1] + p2[1]) * 0.0625,
        ];
        let p_2 = [
            0.25 * (p0[0] + p2[0]) + 0.5 * p1[0],
            0.25 * (p0[1] + p2[1]) + 0.5 * p1[1],
        ];
        let p_3 = [
            (p0[0] + 6.0 * p1[0] + 9.0 * p2[0]) * 0.0625,
            (p0[1] + 6.0 * p1[1] + 9.0 * p2[1]) * 0.0625,
        ];
        if *room < 4 {
            let pts = [p_1, p_2, p_3];
            for &pt in &pts[..(*room).min(3)] {
                keep_f64(points, last, pt);
            }
            return None;
        }
        *room -= 4;
        keep_f64(points, last, p_1);
        keep_f64(points, last, p_2);
        keep_f64(points, last, p_3);
        keep_f64(points, last, p2);
        return Some(());
    }
    let b = [2.0 * (p1[0] - p0[0]), 2.0 * (p1[1] - p0[1])];
    let pieces = Pieces::new(m2, 2.0, TOLERANCE * f64::from(UNIT));
    let n = pieces.count;
    if n <= FORWARD_MAX {
        let fit = n <= *room;
        let steps = if fit {
            *room -= n;
            n - 1
        } else {
            (*room).min(n - 1)
        };
        let h = pieces.step;
        let h2 = h * h;
        let ddp = [2.0 * a[0] * h2, 2.0 * a[1] * h2];
        let mut dp = [b[0] * h + a[0] * h2, b[1] * h + a[1] * h2];
        let mut p = p0;
        for _ in 0..steps {
            p = [p[0] + dp[0], p[1] + dp[1]];
            dp = [dp[0] + ddp[0], dp[1] + ddp[1]];
            keep_f64(points, last, p);
        }
        if !fit {
            return None;
        }
        keep_f64(points, last, p2);
        return Some(());
    }
    let at = move |t: f64| [p0[0] + t * (b[0] + t * a[0]), p0[1] + t * (b[1] + t * a[1])];
    samples(points, last, room, pieces, at, p2)
}

/// Flattens one cubic curve `(p0, p1, p2, p3)` in raster units into `points`
/// at [`TOLERANCE`], using direct formulas for 1–4 pieces, `f64` forward
/// differencing up to [`FORWARD_MAX`] pieces, and Horner evaluation beyond.
/// O(min(n, room)) for its n pieces.
#[inline(always)]
fn flatten_cubic(
    points: &mut Vec<[i32; 2]>,
    last: &mut u64,
    room: &mut usize,
    p0: [f64; 2],
    p1: [f64; 2],
    p2: [f64; 2],
    p3: [f64; 2],
) -> Option<()> {
    let a0 = [p0[0] - 2.0 * p1[0] + p2[0], p0[1] - 2.0 * p1[1] + p2[1]];
    let a1 = [p1[0] - 2.0 * p2[0] + p3[0], p1[1] - 2.0 * p2[1] + p3[1]];
    let (m0, m1) = (a0[0] * a0[0] + a0[1] * a0[1], a1[0] * a1[0] + a1[1] * a1[1]);
    let m2 = if m0 > m1 { m0 } else { m1 };
    if m2 <= CUBIC_ONE {
        if *room == 0 {
            return None;
        }
        *room -= 1;
        keep_f64(points, last, p3);
        return Some(());
    }
    if m2 <= CUBIC_TWO {
        let mid = [
            0.125 * (p0[0] + p3[0] + 3.0 * (p1[0] + p2[0])),
            0.125 * (p0[1] + p3[1] + 3.0 * (p1[1] + p2[1])),
        ];
        if *room < 2 {
            if *room == 1 {
                keep_f64(points, last, mid);
            }
            return None;
        }
        *room -= 2;
        keep_f64(points, last, mid);
        keep_f64(points, last, p3);
        return Some(());
    }
    if m2 <= CUBIC_THREE {
        let p_1 = [
            (8.0 * p0[0] + 12.0 * p1[0] + 6.0 * p2[0] + p3[0]) * INV_27,
            (8.0 * p0[1] + 12.0 * p1[1] + 6.0 * p2[1] + p3[1]) * INV_27,
        ];
        let p_2 = [
            (p0[0] + 6.0 * p1[0] + 12.0 * p2[0] + 8.0 * p3[0]) * INV_27,
            (p0[1] + 6.0 * p1[1] + 12.0 * p2[1] + 8.0 * p3[1]) * INV_27,
        ];
        if *room < 3 {
            let pts = [p_1, p_2];
            for &pt in &pts[..(*room).min(2)] {
                keep_f64(points, last, pt);
            }
            return None;
        }
        *room -= 3;
        keep_f64(points, last, p_1);
        keep_f64(points, last, p_2);
        keep_f64(points, last, p3);
        return Some(());
    }
    if m2 <= CUBIC_FOUR {
        let p_1 = [
            (27.0 * (p0[0] + p1[0]) + 9.0 * p2[0] + p3[0]) * 0.015625,
            (27.0 * (p0[1] + p1[1]) + 9.0 * p2[1] + p3[1]) * 0.015625,
        ];
        let p_2 = [
            0.125 * (p0[0] + p3[0] + 3.0 * (p1[0] + p2[0])),
            0.125 * (p0[1] + p3[1] + 3.0 * (p1[1] + p2[1])),
        ];
        let p_3 = [
            (p0[0] + 9.0 * p1[0] + 27.0 * (p2[0] + p3[0])) * 0.015625,
            (p0[1] + 9.0 * p1[1] + 27.0 * (p2[1] + p3[1])) * 0.015625,
        ];
        if *room < 4 {
            let pts = [p_1, p_2, p_3];
            for &pt in &pts[..(*room).min(3)] {
                keep_f64(points, last, pt);
            }
            return None;
        }
        *room -= 4;
        keep_f64(points, last, p_1);
        keep_f64(points, last, p_2);
        keep_f64(points, last, p_3);
        keep_f64(points, last, p3);
        return Some(());
    }
    let b = [3.0 * (p1[0] - p0[0]), 3.0 * (p1[1] - p0[1])];
    let c = [3.0 * a0[0], 3.0 * a0[1]];
    let d = [a1[0] - a0[0], a1[1] - a0[1]];
    let pieces = Pieces::new(m2, 6.0, TOLERANCE * f64::from(UNIT));
    let n = pieces.count;
    if n <= FORWARD_MAX {
        let fit = n <= *room;
        let steps = if fit {
            *room -= n;
            n - 1
        } else {
            (*room).min(n - 1)
        };
        let h = pieces.step;
        let h2 = h * h;
        let h3 = h2 * h;
        let ch2 = [c[0] * h2, c[1] * h2];
        let dh3 = [d[0] * h3, d[1] * h3];
        let dddp = [6.0 * dh3[0], 6.0 * dh3[1]];
        let mut ddp = [2.0 * ch2[0] + dddp[0], 2.0 * ch2[1] + dddp[1]];
        let mut dp = [b[0] * h + ch2[0] + dh3[0], b[1] * h + ch2[1] + dh3[1]];
        let mut p = p0;
        for _ in 0..steps {
            p = [p[0] + dp[0], p[1] + dp[1]];
            dp = [dp[0] + ddp[0], dp[1] + ddp[1]];
            ddp = [ddp[0] + dddp[0], ddp[1] + dddp[1]];
            keep_f64(points, last, p);
        }
        if !fit {
            return None;
        }
        keep_f64(points, last, p3);
        return Some(());
    }
    let at = move |t: f64| {
        [
            p0[0] + t * (b[0] + t * (c[0] + t * d[0])),
            p0[1] + t * (b[1] + t * (c[1] + t * d[1])),
        ]
    };
    samples(points, last, room, pieces, at, p3)
}

/// Rounds `p` in raster units to `[i32; 2]` (ties to even) packed in one `u64`.
/// O(1).
#[inline(always)]
fn round_pack(p: [f64; 2]) -> u64 {
    crate::simd::round_pack_f64x2(p)
}

/// Unpacks a `u64` returned by [`round_pack`] back into `[i32; 2]`. O(1).
#[inline(always)]
fn unpack(packed: u64) -> [i32; 2] {
    [packed as i32, (packed >> 32) as i32]
}

/// Opens a contour at the current point `at`, its first point taking a
/// sample of `room`; `None` past the limit. O(1).
#[inline(always)]
fn begin(
    points: &mut Vec<[i32; 2]>,
    open: &mut Option<usize>,
    start: &mut [f64; 2],
    at: [f64; 2],
    room: &mut usize,
    last: &mut u64,
) -> Option<()> {
    (*open, *start) = (Some(points.len()), at);
    *room = room.checked_sub(1)?;
    let packed = round_pack(at);
    *last = packed;
    points.push(unpack(packed));
    Some(())
}

/// Ends the contour that starts at `first` in `points`, dropping a last
/// point that repeats its first. O(1).
#[inline(always)]
fn end_contour(points: &mut Vec<[i32; 2]>, ends: &mut Vec<usize>, first: usize) {
    if points.len() > first + 1 && points[points.len() - 1] == points[first] {
        points.pop();
    }
    if points.len() > first {
        ends.push(points.len());
    }
}

/// Rounds `p` and appends it to `points` unless it repeats `last`. O(1).
#[inline(always)]
fn keep_f64(points: &mut Vec<[i32; 2]>, last: &mut u64, p: [f64; 2]) {
    let packed = round_pack(p);
    if packed != *last {
        points.push(unpack(packed));
        *last = packed;
    }
}

/// Adds the points of a curve `at` gives at the ends of its `pieces`, in
/// raster units, `end` at the last, each rounded and kept unless it
/// repeats `last`, taking them from `room`; past it, only those within it,
/// and `None`. O(n) for its n pieces.
#[inline(always)]
fn samples(
    points: &mut Vec<[i32; 2]>,
    last: &mut u64,
    room: &mut usize,
    pieces: Pieces,
    at: impl Fn(f64) -> [f64; 2],
    end: [f64; 2],
) -> Option<()> {
    let n = pieces.count;
    if n > *room {
        *last = some_samples(points, *last, pieces, at, *room);
        return None;
    }
    *room -= n;
    // i / n as i × (1 / n), counted in `f64`, as `Pieces::parameters`
    // gives them.
    let mut i = 0.0;
    for _ in 1..n {
        i += 1.0;
        keep_f64(points, last, at(i * pieces.step));
    }
    keep_f64(points, last, end);
    Some(())
}

/// [`samples`] of a curve whose `pieces` pass the `room` left: the points
/// within it, all of them before its end; returns the last point kept.
/// O(r) for the r points of room.
#[cold]
#[inline(never)]
fn some_samples(
    points: &mut Vec<[i32; 2]>,
    mut last: u64,
    pieces: Pieces,
    at: impl Fn(f64) -> [f64; 2],
    room: usize,
) -> u64 {
    let mut i = 0.0;
    for _ in 0..room.min(pieces.count - 1) {
        i += 1.0;
        keep_f64(points, &mut last, at(i * pieces.step));
    }
    last
}

/// `p`, in pixels, in raster units, each coordinate clamped to
/// ±[`LIMIT`], NaN taken as 0. O(1).
#[inline(always)]
pub(crate) fn units([x, y]: Point) -> [f64; 2] {
    let unit = f64::from(UNIT);
    let (x, y) = (f64::from(x) * unit, f64::from(y) * unit);
    if x.abs() <= LIMIT && y.abs() <= LIMIT {
        [x, y]
    } else {
        clamped([x, y])
    }
}

/// [`units`] of a point past the limit or not a number. O(1).
#[cold]
#[inline(never)]
fn clamped(p: [f64; 2]) -> [f64; 2] {
    p.map(|v| {
        if v.is_nan() {
            0.0
        } else {
            v.clamp(-LIMIT, LIMIT)
        }
    })
}

/// A curve's pieces of equal parameter step: their count n, and the step
/// 1 / n.
#[derive(Clone, Copy)]
struct Pieces {
    count: usize,
    step: f64,
}

impl Pieces {
    /// The pieces that keep a curve within `tolerance` of its chords,
    /// n = ⌈√(`factor` M / (8 `tolerance`))⌉ for `factor` = d (d − 1) of a
    /// curve of degree d whose largest second difference M is √`m2`; at
    /// least 1 and at most [`MAX_PIECES`]. O(1).
    #[inline(always)]
    fn new(m2: f64, factor: f64, tolerance: f64) -> Pieces {
        let n = (m2.sqrt() * (factor / (8.0 * tolerance))).sqrt().ceil();
        // NaN, from a tolerance that is not positive, takes one.
        let n = if n >= MAX_PIECES as f64 {
            MAX_PIECES as f64
        } else if n >= 1.0 {
            n
        } else {
            1.0
        };
        Pieces {
            count: n as u32 as usize,
            step: 1.0 / n,
        }
    }

    /// The parameters of the ends of the pieces but the last: i / n for i
    /// from 1 to n − 1, as i × (1 / n). O(n).
    fn parameters(self) -> impl Iterator<Item = f64> {
        (1..self.count).map(move |i| i as f64 * self.step)
    }
}

/// Whether the quadratic from `p0` through `p1` to `p2` runs along one
/// line, enclosing nothing. O(1).
#[inline(always)]
fn collinear(p0: [f64; 2], p1: [f64; 2], p2: [f64; 2]) -> bool {
    let a = [p0[0] - 2.0 * p1[0] + p2[0], p0[1] - 2.0 * p1[1] + p2[1]];
    (p2[0] - p0[0]) * a[1] == (p2[1] - p0[1]) * a[0]
}

/// The pieces that keep the quadratic from `p0` through `p1` to `p2`
/// within `tolerance` of its chords, and its point at a parameter, from
/// its power form p0 + t (b + t a). O(1).
#[inline(always)]
fn quad_form(
    p0: [f64; 2],
    p1: [f64; 2],
    p2: [f64; 2],
    tolerance: f64,
) -> (Pieces, impl Fn(f64) -> [f64; 2]) {
    let a = [p0[0] - 2.0 * p1[0] + p2[0], p0[1] - 2.0 * p1[1] + p2[1]];
    let b = [2.0 * (p1[0] - p0[0]), 2.0 * (p1[1] - p0[1])];
    let pieces = Pieces::new(a[0] * a[0] + a[1] * a[1], 2.0, tolerance);
    let at = move |t: f64| [p0[0] + t * (b[0] + t * a[0]), p0[1] + t * (b[1] + t * a[1])];
    (pieces, at)
}

/// The pieces that keep the cubic from `p0` through `p1` and `p2` to `p3`
/// within `tolerance` of its chords, and its point at a parameter, from
/// its power form p0 + t (b + t (c + t d)). O(1).
#[inline(always)]
fn cubic_form(
    p0: [f64; 2],
    p1: [f64; 2],
    p2: [f64; 2],
    p3: [f64; 2],
    tolerance: f64,
) -> (Pieces, impl Fn(f64) -> [f64; 2]) {
    let a0 = [p0[0] - 2.0 * p1[0] + p2[0], p0[1] - 2.0 * p1[1] + p2[1]];
    let a1 = [p1[0] - 2.0 * p2[0] + p3[0], p1[1] - 2.0 * p2[1] + p3[1]];
    let (m0, m1) = (a0[0] * a0[0] + a0[1] * a0[1], a1[0] * a1[0] + a1[1] * a1[1]);
    let pieces = Pieces::new(if m0 > m1 { m0 } else { m1 }, 6.0, tolerance);
    let b = [3.0 * (p1[0] - p0[0]), 3.0 * (p1[1] - p0[1])];
    let c = [3.0 * a0[0], 3.0 * a0[1]];
    let d = [a1[0] - a0[0], a1[1] - a0[1]];
    let at = move |t: f64| {
        [
            p0[0] + t * (b[0] + t * (c[0] + t * d[0])),
            p0[1] + t * (b[1] + t * (c[1] + t * d[1])),
        ]
    };
    (pieces, at)
}

/// Passes the points after `p0` of the quadratic from `p0` through `p1` to
/// `p2`, flattened within `tolerance`, with their parameters, to `emit`,
/// ending with `p2` at 1, until `emit` returns false; false when it did.
/// With `turns`, a quadratic whose points are collinear also passes the
/// point where it turns back, if it does, as a stroke needs; a fill, which
/// encloses no area there, does not. O(n) for its n segments.
pub(crate) fn quad_points(
    p0: [f64; 2],
    p1: [f64; 2],
    p2: [f64; 2],
    tolerance: f64,
    turns: bool,
    emit: &mut impl FnMut([f64; 2], f64) -> bool,
) -> bool {
    let (pieces, at) = quad_form(p0, p1, p2, tolerance);
    if collinear(p0, p1, p2) {
        // The curve runs along the points' line, turning back where its
        // derivative, b + 2 t a, is zero.
        let a = [p0[0] - 2.0 * p1[0] + p2[0], p0[1] - 2.0 * p1[1] + p2[1]];
        let b = [2.0 * (p1[0] - p0[0]), 2.0 * (p1[1] - p0[1])];
        let t = -(b[0] * a[0] + b[1] * a[1]) / (2.0 * (a[0] * a[0] + a[1] * a[1]));
        if turns && t > 0.0 && t < 1.0 && !emit(at(t), t) {
            return false;
        }
        return emit(p2, 1.0);
    }
    pieces.parameters().all(|t| emit(at(t), t)) && emit(p2, 1.0)
}

/// Passes the points after `p0` of the cubic from `p0` through `p1` and
/// `p2` to `p3`, flattened within `tolerance`, with their parameters, to
/// `emit`, ending with `p3` at 1, until `emit` returns false; false when it
/// did. O(n) for its n segments.
pub(crate) fn cubic_points(
    p0: [f64; 2],
    p1: [f64; 2],
    p2: [f64; 2],
    p3: [f64; 2],
    tolerance: f64,
    emit: &mut impl FnMut([f64; 2], f64) -> bool,
) -> bool {
    let (pieces, at) = cubic_form(p0, p1, p2, p3, tolerance);
    pieces.parameters().all(|t| emit(at(t), t)) && emit(p3, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn makes_lines_within_their_walking_work() {
        // A square of 1.000 units a side, each edge crossing 4 cells, and a
        // point.
        let square = Polygons {
            points: vec![[0, 0], [1000, 0], [1000, 1000], [0, 1000], [7, 7]],
            ends: vec![4, 5],
        };
        let each = crate::raster::CROSSING * (1 + 4);
        let mut lines = Vec::new();
        let all = square.lines_within([0, 0], 1, &mut lines, u64::MAX);
        assert_eq!(all, Some(4 * each + crate::raster::CROSSING));
        assert_eq!(lines.len(), 5);
        let mut some = Vec::new();
        assert_eq!(square.lines_within([0, 0], 1, &mut some, 2 * each), None);
        assert_eq!(some[..], lines[..3]);
        // Four times as large, each edge crosses 16 cells.
        let mut large = Vec::new();
        let work = square.lines_within([0, 0], 4, &mut large, u64::MAX);
        assert_eq!(
            work,
            Some(4 * crate::raster::CROSSING * (1 + 16) + crate::raster::CROSSING)
        );
    }

    #[test]
    fn stops_lines_of_lone_points_near_their_walking_work() {
        // 100.000 contours of one point each, a line of one cell apiece,
        // against a limit of 100 lines' work: the lines stop at the one
        // that passes it, without making the rest first.
        let points: Vec<[i32; 2]> = (0..100_000).map(|i| [i % 7 * 10, i % 5 * 10]).collect();
        let lone = Polygons {
            ends: (1..=points.len()).collect(),
            points,
        };
        let mut lines = Vec::new();
        let limit = 100 * crate::raster::CROSSING;
        assert_eq!(lone.lines_within([0, 0], 1, &mut lines, limit), None);
        assert_eq!(lines.len(), 101);
        assert!(lines.capacity() < 1024, "{}", lines.capacity());
    }

    #[test]
    fn stops_past_its_point_limit() {
        let commands = [
            Command::Move([0.0, 0.0]),
            Command::Quad([5000.0, 9000.0], [10000.0, 0.0]),
            Command::Close,
        ];
        let mut all = Polygons::default();
        assert_eq!(
            flatten_within(&commands, &mut all, usize::MAX),
            Some(all.points.len())
        );
        assert!(all.points.len() > 100);
        let mut some = Polygons::default();
        assert_eq!(flatten_within(&commands, &mut some, 100), None);
        assert_eq!(some.points.len(), 100);
        assert_eq!(some.points[..], all.points[..100]);
        let mut exact = Polygons::default();
        let n = all.points.len();
        assert_eq!(flatten_within(&commands, &mut exact, n), Some(n));
        assert_eq!(exact, all);
        // A curve past the coordinate limit is flattened with its control
        // points clamped to it: these all clamp to one corner, a point
        // sampled twice.
        let far = [
            Command::Move([1e7, 1e7]),
            Command::Quad([2e7, 9e7], [3e7, 1e7]),
            Command::Close,
        ];
        let mut one = Polygons::default();
        assert_eq!(flatten_within(&far, &mut one, usize::MAX), Some(2));
        assert_eq!(one.points, [[1 << 30, 1 << 30]]);
        // Partly past it, a curve keeps within it, and a point that is
        // not a number is taken as 0.
        let partly = [
            Command::Move([0.0, 0.0]),
            Command::Quad([1e9, -1e9], [f32::NAN, 5.0]),
            Command::Close,
        ];
        let mut within = Polygons::default();
        let sampled = flatten_within(&partly, &mut within, usize::MAX).unwrap();
        assert!(sampled > 1000, "{sampled}");
        assert_eq!(within.points.last(), Some(&[0, 5 * 256]));
        let [x0, y0, x1, y1] = within.bounds().unwrap();
        assert!(x0 == 0 && x1 <= 1 << 30 && y0 >= -(1 << 30) && y1 == 5 * 256);
    }

    #[test]
    fn keeps_the_turning_point_of_collinear_quadratics_for_strokes() {
        // Through (10, 0) and back to (5, 0): the curve reaches 20/3 at
        // t = 2/3, where its derivative, d01 − t dd, is zero.
        let mut points = Vec::new();
        let mut collect = |p, t| {
            points.push((p, t));
            true
        };
        assert!(quad_points(
            [0.0, 0.0],
            [10.0, 0.0],
            [5.0, 0.0],
            0.1,
            true,
            &mut collect
        ));
        assert_eq!(points.len(), 2);
        let ([x, _], t) = points[0];
        assert!((x - 20.0 / 3.0).abs() < 1e-12, "{points:?}");
        assert!((t - 2.0 / 3.0).abs() < 1e-12, "{points:?}");
        assert_eq!(points[1], ([5.0, 0.0], 1.0));
        // A straight quadratic, with its control point inside, has none.
        points.clear();
        let mut collect = |p, t| {
            points.push((p, t));
            true
        };
        assert!(quad_points(
            [0.0, 0.0],
            [2.0, 2.0],
            [5.0, 5.0],
            0.1,
            true,
            &mut collect
        ));
        assert_eq!(points, [([5.0, 5.0], 1.0)]);
        // A sink that refuses a point stops the curve there.
        let mut taken = 0;
        let mut refuse = |_, _| {
            taken += 1;
            taken < 3
        };
        let quad = ([0.0, 0.0], [50.0, 100.0], [100.0, 0.0]);
        assert!(!quad_points(quad.0, quad.1, quad.2, 0.1, true, &mut refuse));
        assert_eq!(taken, 3);
        // A fill drops the turning point: its fold encloses nothing, and
        // would only make the overlap test flag the outline.
        let folded = flattened(&[
            Command::Move([0.0, 0.0]),
            Command::Quad([15.0, 0.0], [10.0, 0.0]),
            Command::Line([10.0, 10.0]),
            Command::Line([0.0, 10.0]),
            Command::Close,
        ]);
        assert_eq!(folded.points, [[0, 0], [2560, 0], [2560, 2560], [0, 2560]]);
    }

    fn flattened(commands: &[Command]) -> Polygons {
        let mut out = Polygons::default();
        flatten(commands, &mut out);
        out
    }

    /// The distance from `p` to the segment from `a` to `b`.
    fn distance(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let length = dx * dx + dy * dy;
        let t = if length == 0.0 {
            0.0
        } else {
            (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / length).clamp(0.0, 1.0)
        };
        (p[0] - a[0] - t * dx).hypot(p[1] - a[1] - t * dy)
    }

    /// The largest distance from the curve `at` to the polyline `points`,
    /// both in pixels, sampled finely.
    fn deviation(points: &[[i32; 2]], at: impl Fn(f64) -> [f64; 2]) -> f64 {
        let px: Vec<[f64; 2]> = points
            .iter()
            .map(|p| [p[0] as f64 / 256.0, p[1] as f64 / 256.0])
            .collect();
        (0..=2000)
            .map(|i| {
                let p = at(i as f64 / 2000.0);
                px.windows(2)
                    .map(|w| distance(p, w[0], w[1]))
                    .fold(f64::MAX, f64::min)
            })
            .fold(0.0, f64::max)
    }

    #[test]
    fn keeps_lines_and_drops_repeated_points() {
        let polygons = flattened(&[
            Command::Move([1.0, 2.0]),
            Command::Line([1.0, 2.0]),
            Command::Line([10.5, 2.0]),
            Command::Line([1.0, 2.0]),
            Command::Close,
            Command::Line([3.0, 4.0]),
        ]);
        assert_eq!(
            polygons.points,
            [[256, 512], [2688, 512], [256, 512], [768, 1024]]
        );
        // The closing repeat of the first point is dropped; a line after
        // the close opens a contour at the last start.
        assert_eq!(polygons.ends, [2, 4]);
        assert_eq!(polygons.bounds(), Some([256, 512, 2688, 1024]));
    }

    #[test]
    fn flattens_quadratics_within_the_tolerance_in_few_segments() {
        let (p0, p1, p2) = ([0.0, 0.0], [50.0, 100.0], [100.0, 0.0]);
        let polygons = flattened(&[Command::Move(p0), Command::Quad(p1, p2)]);
        let curve = |t: f64| {
            let mt = 1.0 - t;
            [2.0 * mt * t * 50.0 + t * t * 100.0, 2.0 * mt * t * 100.0]
        };
        let error = deviation(&polygons.points, curve);
        assert!(error <= TOLERANCE + 2.0 / 256.0, "{error}");
        // Its second difference, (0, −200), takes ⌈√(2 × 200 / (8 tol))⌉
        // = ⌈√800⌉ pieces.
        let segments = polygons.points.len() - 1;
        assert_eq!(segments, 29);
    }

    #[test]
    fn flattens_cubics_within_the_tolerance() {
        let (p0, p1, p2, p3) = ([0.0f64, 0.0], [0.0, 80.0], [120.0, -40.0], [100.0, 50.0]);
        let polygons = flattened(&[
            Command::Move([0.0, 0.0]),
            Command::Cubic([0.0, 80.0], [120.0, -40.0], [100.0, 50.0]),
        ]);
        let curve = |t: f64| {
            let mt = 1.0 - t;
            let w = [mt * mt * mt, 3.0 * mt * mt * t, 3.0 * mt * t * t, t * t * t];
            [
                w[0] * p0[0] + w[1] * p1[0] + w[2] * p2[0] + w[3] * p3[0],
                w[0] * p0[1] + w[1] * p1[1] + w[2] * p2[1] + w[3] * p3[1],
            ]
        };
        let error = deviation(&polygons.points, curve);
        assert!(error <= TOLERANCE + 2.0 / 256.0, "{error}");
        assert_eq!(*polygons.points.last().unwrap(), [100 * 256, 50 * 256]);
    }

    #[test]
    fn keeps_curves_within_the_tolerance_and_its_rounding() {
        // Quadratics and cubics of control points spread over squares of
        // 0,5 to 200 px, from a fixed xorshift stream.
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        // Rounding to whole units moves a point by at most √2/2 units.
        let bound = TOLERANCE + 0.5f64.hypot(0.5) / 256.0 + 1e-9;
        for i in 0..200 {
            let size = 0.5 * 400f64.powf(next());
            let mut point = || [(next() * size) as f32, (next() * size) as f32];
            let p: [Point; 4] = [point(), point(), point(), point()];
            let q = p.map(|[x, y]| [f64::from(x), f64::from(y)]);
            let polygons = if i % 2 == 0 {
                flattened(&[Command::Move(p[0]), Command::Quad(p[1], p[2])])
            } else {
                flattened(&[Command::Move(p[0]), Command::Cubic(p[1], p[2], p[3])])
            };
            let error = deviation(&polygons.points, |t| {
                let mt = 1.0 - t;
                let w = if i % 2 == 0 {
                    [mt * mt, 2.0 * mt * t, t * t, 0.0]
                } else {
                    [mt * mt * mt, 3.0 * mt * mt * t, 3.0 * mt * t * t, t * t * t]
                };
                [0, 1].map(|k| (0..4).map(|j| w[j] * q[j][k]).sum())
            });
            assert!(error <= bound, "{i}: {p:?}: {error}");
        }
    }

    #[test]
    fn makes_lines_from_the_origin_at_a_scale() {
        let polygons = flattened(&[
            Command::Move([1.0, 1.0]),
            Command::Line([3.0, 1.0]),
            Command::Line([3.0, 2.0]),
            Command::Close,
        ]);
        let mut lines = Vec::new();
        assert!(
            polygons
                .lines_within([256, 256], 4, &mut lines, u64::MAX)
                .is_some()
        );
        assert_eq!(lines.len(), 3);
        assert_eq!(
            (lines[0].x0, lines[0].y0, lines[0].x1, lines[0].y1),
            (0, 0, 2048, 0)
        );
        assert_eq!((lines[2].x1, lines[2].y1), (0, 0));
    }
}
