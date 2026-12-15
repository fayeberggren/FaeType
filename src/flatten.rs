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
//! [`quad_points`] and [`cubic_points`] do the same at any tolerance for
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
use super::raster::{Line, UNIT, closed_lines};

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
    /// `out` then holding the lines so far. O(p + min(n, limit)) for p
    /// points and n lines.
    pub fn lines_within(
        &self,
        origin: [i32; 2],
        factor: i32,
        out: &mut Vec<Line>,
        limit: u64,
    ) -> Option<u64> {
        let at = |[x, y]: [i32; 2]| [(x - origin[0]) * factor, (y - origin[1]) * factor];
        closed_lines(&self.points, &self.ends, at, out, limit)
    }
}

/// Appends `commands`, in device pixels, to `out` as polygons. O(c + n)
/// for c commands and n points sampled, kept or dropped as repeats.
pub fn flatten(commands: &[Command], out: &mut Polygons) {
    flatten_within(commands, out, usize::MAX);
}

/// [`flatten`], stopping once it would sample more than `limit` points,
/// whether it keeps them or drops them as repeats, for paths whose size
/// untrusted data sets: the points sampled, `None` when it stopped, `out`
/// then holding a partial flattening. O(c + min(n, limit)) for c commands
/// and n points it would sample.
pub fn flatten_within(commands: &[Command], out: &mut Polygons, limit: usize) -> Option<usize> {
    let mut flattener = Flattener {
        points: &mut out.points,
        ends: &mut out.ends,
        start: [0.0, 0.0],
        current: [0.0, 0.0],
        contour: None,
        last: [0, 0],
        room: limit,
        over: false,
    };
    for command in commands {
        if flattener.over {
            return None;
        }
        match command {
            Command::Move(p) => {
                flattener.end();
                flattener.begin(units(*p));
            }
            Command::Line(p) => {
                flattener.ensure();
                flattener.line(units(*p));
            }
            Command::Quad(c, p) => {
                flattener.ensure();
                flattener.quad(units(*c), units(*p));
            }
            Command::Cubic(c0, c1, p) => {
                flattener.ensure();
                flattener.cubic(units(*c0), units(*c1), units(*p));
            }
            Command::Close => flattener.end(),
        }
    }
    flattener.end();
    (!flattener.over).then_some(limit - flattener.room)
}

struct Flattener<'a> {
    points: &'a mut Vec<[i32; 2]>,
    ends: &'a mut Vec<usize>,
    /// The start of the open contour and the current point, in raster
    /// units.
    start: [f64; 2],
    current: [f64; 2],
    /// The start of the open contour in the points, and its last point.
    contour: Option<usize>,
    last: [i32; 2],
    /// The samples the limit leaves, and whether a sample passed it.
    room: usize,
    over: bool,
}

/// `p`, in pixels, in raster units, each coordinate clamped to
/// ±[`LIMIT`], NaN taken as 0. O(1).
#[inline(always)]
fn units([x, y]: Point) -> [f64; 2] {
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

/// `p`, in raster units within ±2³¹, rounded to whole units, ties to
/// even: adding 1,5 × 2⁵² puts each coordinate where `f64` steps by 1,
/// which rounds it, and the low 32 bits of the sum's significand are the
/// rounded value's two's complement. O(1).
#[inline(always)]
fn round(p: [f64; 2]) -> [i32; 2] {
    const SHIFT: f64 = 6_755_399_441_055_744.0;
    p.map(|v| (v + SHIFT).to_bits() as i32)
}

impl Flattener<'_> {
    fn begin(&mut self, p: [f64; 2]) {
        self.contour = Some(self.points.len());
        self.start = p;
        self.current = p;
        if self.room == 0 {
            self.over = true;
            return;
        }
        self.room -= 1;
        self.last = round(p);
        self.points.push(self.last);
    }

    /// Opens a contour at the current point if none is open.
    #[inline(always)]
    fn ensure(&mut self) {
        if self.contour.is_none() {
            self.begin(self.current);
        }
    }

    /// Ends the open contour, dropping a last point that repeats its first.
    fn end(&mut self) {
        let Some(start) = self.contour.take() else {
            return;
        };
        let points = &mut *self.points;
        if points.len() > start + 1 && points[points.len() - 1] == points[start] {
            points.pop();
        }
        if points.len() > start {
            self.ends.push(points.len());
        }
        self.current = self.start;
    }

    /// Adds the line from the current point to `p`: `p` itself, rounded
    /// and kept unless it repeats the last point, within the limit. O(1).
    #[inline(always)]
    fn line(&mut self, p: [f64; 2]) {
        self.current = p;
        if self.over {
            return;
        }
        if self.room == 0 {
            self.over = true;
            return;
        }
        self.room -= 1;
        let point = round(p);
        if point != self.last {
            self.points.push(point);
            self.last = point;
        }
    }

    /// Flattens the quadratic from the current point through `c` to `p`.
    /// O(n) for its n segments.
    fn quad(&mut self, c: [f64; 2], p: [f64; 2]) {
        let p0 = std::mem::replace(&mut self.current, p);
        if collinear(p0, c, p) {
            // Its turning point, if any, encloses nothing.
            self.samples(Pieces::ONE, |_| p, p);
            return;
        }
        let (pieces, at) = quad_form(p0, c, p, TOLERANCE * f64::from(UNIT));
        self.samples(pieces, at, p);
    }

    /// Flattens the cubic from the current point through `c0` and `c1` to
    /// `p`. O(n) for its n segments.
    fn cubic(&mut self, c0: [f64; 2], c1: [f64; 2], p: [f64; 2]) {
        let p0 = std::mem::replace(&mut self.current, p);
        let (pieces, at) = cubic_form(p0, c0, c1, p, TOLERANCE * f64::from(UNIT));
        self.samples(pieces, at, p);
    }

    /// Adds to the open contour the points of a curve `at` gives at the
    /// ends of its `pieces`, in raster units, `end` at the last, each
    /// rounded and kept unless it repeats the last point; past the limit,
    /// only those within it, marking the flattening over. O(n) for its n
    /// pieces.
    #[inline(always)]
    fn samples(&mut self, pieces: Pieces, at: impl Fn(f64) -> [f64; 2], end: [f64; 2]) {
        if self.over {
            // The contour's first point passed the limit.
            return;
        }
        let n = pieces.count;
        if n > self.room {
            self.over = true;
            self.some_samples(pieces, at);
            return;
        }
        self.room -= n;
        let (points, last) = (&mut *self.points, &mut self.last);
        let mut keep = |point: [i32; 2]| {
            if point != *last {
                points.push(point);
                *last = point;
            }
        };
        // i / n as i × (1 / n), counted in `f64`, as `Pieces::parameters`
        // gives them.
        let mut i = 0.0;
        for _ in 1..n {
            i += 1.0;
            keep(round(at(i * pieces.step)));
        }
        keep(round(end));
    }

    /// [`Flattener::samples`] of a curve whose `pieces` pass the room left:
    /// the points within it, all of them before its end. O(r) for the r
    /// points of room.
    #[cold]
    #[inline(never)]
    fn some_samples(&mut self, pieces: Pieces, at: impl Fn(f64) -> [f64; 2]) {
        let taken = std::mem::take(&mut self.room);
        let mut i = 0.0;
        for _ in 0..taken.min(pieces.count - 1) {
            i += 1.0;
            let point = round(at(i * pieces.step));
            if point != self.last {
                self.points.push(point);
                self.last = point;
            }
        }
    }
}

/// A curve's pieces of equal parameter step: their count n, and the step
/// 1 / n.
#[derive(Clone, Copy)]
struct Pieces {
    count: usize,
    step: f64,
}

impl Pieces {
    const ONE: Pieces = Pieces {
        count: 1,
        step: 1.0,
    };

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
/// `p2`, flattened within `tolerance`, to `emit`, ending with `p2`, until
/// `emit` returns false; false when it did. With `turns`, a quadratic whose
/// points are collinear also passes the point where it turns back, if it
/// does, as a stroke needs; a fill, which encloses no area there, does not.
/// O(n) for its n segments.
pub(crate) fn quad_points(
    p0: [f64; 2],
    p1: [f64; 2],
    p2: [f64; 2],
    tolerance: f64,
    turns: bool,
    emit: &mut impl FnMut([f64; 2]) -> bool,
) -> bool {
    let (pieces, at) = quad_form(p0, p1, p2, tolerance);
    if collinear(p0, p1, p2) {
        // The curve runs along the points' line, turning back where its
        // derivative, b + 2 t a, is zero.
        let a = [p0[0] - 2.0 * p1[0] + p2[0], p0[1] - 2.0 * p1[1] + p2[1]];
        let b = [2.0 * (p1[0] - p0[0]), 2.0 * (p1[1] - p0[1])];
        let t = -(b[0] * a[0] + b[1] * a[1]) / (2.0 * (a[0] * a[0] + a[1] * a[1]));
        if turns && t > 0.0 && t < 1.0 && !emit(at(t)) {
            return false;
        }
        return emit(p2);
    }
    pieces.parameters().all(|t| emit(at(t))) && emit(p2)
}

/// Passes the points after `p0` of the cubic from `p0` through `p1` and
/// `p2` to `p3`, flattened within `tolerance`, to `emit`, ending with
/// `p3`, until `emit` returns false; false when it did. O(n) for its n
/// segments.
pub(crate) fn cubic_points(
    p0: [f64; 2],
    p1: [f64; 2],
    p2: [f64; 2],
    p3: [f64; 2],
    tolerance: f64,
    emit: &mut impl FnMut([f64; 2]) -> bool,
) -> bool {
    let (pieces, at) = cubic_form(p0, p1, p2, p3, tolerance);
    pieces.parameters().all(|t| emit(at(t))) && emit(p3)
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
        let mut collect = |p| {
            points.push(p);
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
        assert!((points[0][0] - 20.0 / 3.0).abs() < 1e-12, "{points:?}");
        assert_eq!(points[1], [5.0, 0.0]);
        // A straight quadratic, with its control point inside, has none.
        points.clear();
        let mut collect = |p| {
            points.push(p);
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
        assert_eq!(points, [[5.0, 5.0]]);
        // A sink that refuses a point stops the curve there.
        let mut taken = 0;
        let mut refuse = |_| {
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
