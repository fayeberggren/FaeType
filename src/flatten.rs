//! Flattening outlines into the path renderer's polygons
//! (`docs/design.md`, Rasterisation, step 2).
//!
//! Commands in device pixels become closed polygons of points in 24.8
//! fixed point, [`UNIT`]s of 1/256 px. A quadratic curve is split by the
//! parabola-integral estimate of its subdivision count and its points
//! placed by the integral's inverse, as Raph Levien's "Flattening
//! quadratic Béziers" does, for a tolerance of 1/16 px; a cubic curve is
//! first approximated by quadratics within a tenth of that, its pieces
//! counted from the cubic's third difference, and the quadratics take the
//! rest; [`quad_points`] and [`cubic_points`] do the same at any
//! tolerance for the stroker. Each contour is closed implicitly, and
//! repeated points, which would be zero-length lines, are dropped.

use super::outline::{Command, Point};
use super::raster::{Line, UNIT, push_line};

/// The flattening tolerance in device pixels.
pub const TOLERANCE: f64 = 1.0 / 16.0;

/// The largest coordinate magnitude kept, in pixels: 2²² px, so 24.8
/// coordinates and their differences fit 32 bits.
const LIMIT: f64 = (1 << 22) as f64;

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
        let mut work = 0u64;
        for contour in self.contours() {
            let Some((&start, rest)) = contour.split_first() else {
                continue;
            };
            let start = at(start);
            let mut from = start;
            // Each point to the next, the last back to the first.
            for to in rest.iter().map(|&point| at(point)).chain([start]) {
                work = work.saturating_add(push_line(out, from, to));
                if work > limit {
                    return None;
                }
                from = to;
            }
        }
        Some(work)
    }
}

/// Appends `commands`, in device pixels, to `out` as polygons. O(c + n)
/// for c commands and n points sampled, kept or dropped as repeats.
pub fn flatten(commands: &[Command], out: &mut Polygons) {
    flatten_within(commands, out, usize::MAX);
}

/// [`flatten`], stopping once it would sample more than `limit` points,
/// whether it keeps them or drops them as repeats (as where a curve far
/// past the coordinate limit clamps to one point), for paths whose size
/// untrusted data sets: the points sampled, `None` when it stopped, `out`
/// then holding a partial flattening. O(c + min(n, limit)) for c commands
/// and n points it would sample.
pub fn flatten_within(commands: &[Command], out: &mut Polygons, limit: usize) -> Option<usize> {
    let mut flattener = Flattener {
        out,
        start: [0.0, 0.0],
        current: [0.0, 0.0],
        contour: None,
        sampled: 0,
        limit,
        over: false,
    };
    for &command in commands {
        if flattener.over {
            return None;
        }
        match command {
            Command::Move(p) => {
                flattener.end();
                flattener.begin(p);
            }
            Command::Line(p) => {
                flattener.ensure();
                flattener.point(p);
            }
            Command::Quad(c, p) => {
                flattener.ensure();
                flattener.quad(flattener.current, c, p, TOLERANCE);
            }
            Command::Cubic(c0, c1, p) => {
                flattener.ensure();
                flattener.cubic(c0, c1, p);
            }
            Command::Close => flattener.end(),
        }
    }
    flattener.end();
    (!flattener.over).then_some(flattener.sampled)
}

struct Flattener<'a> {
    out: &'a mut Polygons,
    start: Point,
    current: Point,
    /// The start of the open contour in the points.
    contour: Option<usize>,
    /// The points sampled, the most it may sample, and whether a sample
    /// passed that.
    sampled: usize,
    limit: usize,
    over: bool,
}

fn f64s([x, y]: Point) -> [f64; 2] {
    [f64::from(x), f64::from(y)]
}

impl Flattener<'_> {
    fn begin(&mut self, p: Point) {
        self.contour = Some(self.out.points.len());
        self.start = p;
        self.current = p;
        self.push(f64s(p));
    }

    /// Opens a contour at the current point if none is open.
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
        let points = &mut self.out.points;
        if points.len() > start + 1 && points[points.len() - 1] == points[start] {
            points.pop();
        }
        if points.len() > start {
            self.out.ends.push(points.len());
        }
        self.current = self.start;
    }

    /// Adds `p`, in pixels, rounded to raster units, unless it repeats
    /// the last point of the contour.
    fn push(&mut self, [x, y]: [f64; 2]) {
        if self.sampled >= self.limit {
            self.over = true;
            return;
        }
        self.sampled += 1;
        let unit = |value: f64| (value.clamp(-LIMIT, LIMIT) * f64::from(UNIT)).round() as i32;
        let point = [unit(x), unit(y)];
        let start = self.contour.unwrap_or(0);
        if self.out.points.len() > start && self.out.points.last() == Some(&point) {
            return;
        }
        self.out.points.push(point);
    }

    fn point(&mut self, p: Point) {
        self.push(f64s(p));
        self.current = p;
    }

    /// Flattens the quadratic from `p0` through `p1` to `p2` within
    /// `tolerance` px, stopping past the limit. O(n) for its n segments.
    fn quad(&mut self, p0: Point, p1: Point, p2: Point, tolerance: f64) {
        quad_points(f64s(p0), f64s(p1), f64s(p2), tolerance, false, &mut |p| {
            self.push(p);
            !self.over
        });
        self.current = p2;
    }

    /// Flattens the cubic from the current point through `c0` and `c1` to
    /// `p` within the tolerance, stopping past the limit. O(q + n) for q
    /// quadratics and n segments.
    fn cubic(&mut self, c0: Point, c1: Point, p: Point) {
        let p0 = f64s(self.current);
        cubic_points(
            p0,
            f64s(c0),
            f64s(c1),
            f64s(p),
            TOLERANCE,
            false,
            &mut |q| {
                self.push(q);
                !self.over
            },
        );
        self.current = p;
    }
}

/// The share of the tolerance a cubic's approximation by quadratics takes;
/// flattening the quadratics takes the rest.
pub(crate) const CUBIC_SHARE: f64 = 0.1;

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
    let at = |t: f64| {
        let mt = 1.0 - t;
        [
            mt * mt * p0[0] + 2.0 * mt * t * p1[0] + t * t * p2[0],
            mt * mt * p0[1] + 2.0 * mt * t * p1[1] + t * t * p2[1],
        ]
    };
    let sqrt_tolerance = tolerance.sqrt();
    let d01 = [p1[0] - p0[0], p1[1] - p0[1]];
    let d12 = [p2[0] - p1[0], p2[1] - p1[1]];
    let dd = [d01[0] - d12[0], d01[1] - d12[1]];
    let cross = (p2[0] - p0[0]) * dd[1] - (p2[1] - p0[1]) * dd[0];
    let x0 = (d01[0] * dd[0] + d01[1] * dd[1]) / cross;
    let x2 = (d12[0] * dd[0] + d12[1] * dd[1]) / cross;
    let scale = (cross / (dd[0].hypot(dd[1]) * (x2 - x0))).abs();
    let a0 = approx_integral(x0);
    let a2 = approx_integral(x2);
    if cross == 0.0 || !scale.is_finite() {
        // The points are collinear: the curve runs along their line,
        // turning back where its derivative, d01 − t dd, is zero.
        let length = dd[0] * dd[0] + dd[1] * dd[1];
        let t = (d01[0] * dd[0] + d01[1] * dd[1]) / length;
        if turns && t > 0.0 && t < 1.0 && !emit(at(t)) {
            return false;
        }
        return emit(p2);
    }
    let da = (a2 - a0).abs();
    let sqrt_scale = scale.sqrt();
    let estimate = if x0.signum() == x2.signum() {
        da * sqrt_scale
    } else {
        // The curve passes its point of greatest curvature.
        let x_min = sqrt_tolerance / sqrt_scale;
        sqrt_tolerance * da / approx_integral(x_min)
    };
    let count = ((0.5 * estimate / sqrt_tolerance).ceil() as usize).clamp(1, 1 << 16);
    if count > 1 {
        let u0 = approx_inverse_integral(a0);
        let u2 = approx_inverse_integral(a2);
        for i in 1..count {
            let u = approx_inverse_integral(a0 + (a2 - a0) * i as f64 / count as f64);
            if !emit(at((u - u0) / (u2 - u0))) {
                return false;
            }
        }
    }
    emit(p2)
}

/// Passes the points after `p0` of the cubic from `p0` through `p1` and
/// `p2` to `p3`, flattened within `tolerance`, to `emit`, ending with
/// `p3`, until `emit` returns false; false when it did. The cubic is
/// approximated by quadratics within [`CUBIC_SHARE`] of the tolerance,
/// each flattened within the rest, `turns` as [`quad_points`] takes it.
/// O(q + n) for q quadratics and n segments.
pub(crate) fn cubic_points(
    p0: [f64; 2],
    p1: [f64; 2],
    p2: [f64; 2],
    p3: [f64; 2],
    tolerance: f64,
    turns: bool,
    emit: &mut impl FnMut([f64; 2]) -> bool,
) -> bool {
    let cubic_tolerance = CUBIC_SHARE * tolerance;
    // The midpoint quadratic of a cubic is within √3/36 × |p3 − 3p2 +
    // 3p1 − p0| of it, and splitting into n pieces divides that by n³.
    let third = [
        p3[0] - 3.0 * p2[0] + 3.0 * p1[0] - p0[0],
        p3[1] - 3.0 * p2[1] + 3.0 * p1[1] - p0[1],
    ];
    let error = 3f64.sqrt() / 36.0 * third[0].hypot(third[1]);
    let pieces = cube_root_ceiling(error / cubic_tolerance);
    let at = |t: f64| {
        let mt = 1.0 - t;
        let (a, b, c, d) = (mt * mt * mt, 3.0 * mt * mt * t, 3.0 * mt * t * t, t * t * t);
        [
            a * p0[0] + b * p1[0] + c * p2[0] + d * p3[0],
            a * p0[1] + b * p1[1] + c * p2[1] + d * p3[1],
        ]
    };
    let tangent = |t: f64| {
        let mt = 1.0 - t;
        let (a, b, c) = (3.0 * mt * mt, 6.0 * mt * t, 3.0 * t * t);
        [
            a * (p1[0] - p0[0]) + b * (p2[0] - p1[0]) + c * (p3[0] - p2[0]),
            a * (p1[1] - p0[1]) + b * (p2[1] - p1[1]) + c * (p3[1] - p2[1]),
        ]
    };
    let mut start = p0;
    // Each piece starts where the last ended, with its tangent there.
    let (mut t0, mut d0) = (0.0, tangent(0.0));
    for piece in 0..pieces {
        let t1 = (piece + 1) as f64 / pieces as f64;
        let end = if piece + 1 == pieces { p3 } else { at(t1) };
        let step = (t1 - t0) / 3.0;
        let d1 = tangent(t1);
        let q1 = [start[0] + step * d0[0], start[1] + step * d0[1]];
        let q2 = [end[0] - step * d1[0], end[1] - step * d1[1]];
        let control = [
            (3.0 * (q1[0] + q2[0]) - start[0] - end[0]) / 4.0,
            (3.0 * (q1[1] + q2[1]) - start[1] - end[1]) / 4.0,
        ];
        if !quad_points(
            start,
            control,
            end,
            tolerance - cubic_tolerance,
            turns,
            emit,
        ) {
            return false;
        }
        (start, t0, d0) = (end, t1, d1);
    }
    true
}

/// The most quadratics one cubic is approximated by.
const MAX_PIECES: usize = 1 << 12;

/// `(v.cbrt().ceil() as usize).clamp(1, MAX_PIECES)`, the quadratics of a
/// cubic whose midpoint error is `v` tolerances, without the cube root,
/// which takes about 330 instructions, unless `v` lies within a relative
/// 2⁻⁴⁰ of a cube: elsewhere a cube root within a relative 2⁻⁵⁰ of ∛v, as
/// any within an ulp is, has the ceiling of ∛v itself, the least n with
/// n³ ≥ v. O(n) for the result n.
fn cube_root_ceiling(v: f64) -> usize {
    // NaN and v ≤ 1 take one, as a cube root of at most 1 does.
    if v.is_nan() || v <= 1.0 {
        return 1;
    }
    // In f64, exact for n³ ≤ 2³⁶, as usize would overflow on 32-bit
    // targets.
    let cube = |n: usize| {
        let n = n as f64;
        n * n * n
    };
    if v > cube(MAX_PIECES) {
        return MAX_PIECES;
    }
    let mut n = 2;
    while cube(n) < v {
        n += 1;
    }
    let margin = 1.0 / (1u64 << 40) as f64;
    if v >= cube(n) * (1.0 - margin) || v <= cube(n - 1) * (1.0 + margin) {
        return (v.cbrt().ceil() as usize).clamp(1, MAX_PIECES);
    }
    n
}

/// Levien's approximation of the parabola's arc-length integral.
fn approx_integral(x: f64) -> f64 {
    const D: f64 = 0.67;
    x / (1.0 - D + (D.powi(4) + 0.25 * x * x).sqrt().sqrt())
}

/// Its inverse.
fn approx_inverse_integral(x: f64) -> f64 {
    const B: f64 = 0.39;
    x * (1.0 - B + (B * B + 0.25 * x * x).sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn makes_lines_within_their_walking_work() {
        // A square of 1000 units a side, each edge crossing 4 cells, and a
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
        // A curve far past the coordinate limit clamps to one point, but
        // its samples count.
        let far = [
            Command::Move([1e7, 1e7]),
            Command::Quad([2e7, 9e7], [3e7, 1e7]),
            Command::Close,
        ];
        let mut one = Polygons::default();
        let sampled = flatten_within(&far, &mut one, usize::MAX).unwrap();
        assert_eq!(one.points.len(), 1);
        assert!(sampled > 1000, "{sampled}");
        assert_eq!(flatten_within(&far, &mut Polygons::default(), 1000), None);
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

    #[test]
    fn counts_a_cubics_quadratics_as_its_cube_root_does() {
        let reference = |v: f64| (v.cbrt().ceil() as usize).clamp(1, MAX_PIECES);
        let mut values = vec![
            f64::NAN,
            f64::INFINITY,
            -1.0,
            0.0,
            1.0,
            1e300,
            4096f64.powi(3),
        ];
        // Each cube, and the values just around it.
        for n in 1..=MAX_PIECES as u64 + 1 {
            let cube = (n * n * n) as f64;
            let mut below = cube;
            let mut above = cube;
            for _ in 0..4 {
                below = below.next_down();
                above = above.next_up();
                values.extend([below, above]);
            }
            values.extend([cube, cube * (1.0 + 1e-12), cube * (1.0 - 1e-12)]);
        }
        // Values spread over the range, as a cubic's errors fall.
        let mut v = 1e-3;
        while v < 1e12 {
            values.push(v);
            v *= 1.000_37;
        }
        for v in values {
            assert_eq!(cube_root_ceiling(v), reference(v), "{v:e}");
        }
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
        // A parabola this size needs about 0.5 × its estimate / √tol pieces;
        // uniform steps in t would need about twice as many.
        let segments = polygons.points.len() - 1;
        assert!((20..=40).contains(&segments), "{segments}");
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
