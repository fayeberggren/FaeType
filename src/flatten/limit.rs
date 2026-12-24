//! Outlines past the coordinate limit, cut to the square of ±[`LIMIT`]
//! raster units.
//!
//! A segment is parted where it crosses a side's line, and each part
//! outside the square then takes the straight way between its ends, moved
//! onto the square's border by clamping each coordinate, while a part
//! inside keeps its course. Such a part lies beyond one side, so as the
//! outline moves onto the border no point of it passes over the square's
//! inside: every winding there stays as it was, and so does every slope.

use super::{Flattener, LIMIT, Pieces, Polygons};

/// The halvings that find where a curve crosses a side: as many as leave
/// its parameter within `f64`'s precision of 1.
const HALVINGS: usize = 53;

/// Whether `p` is within the limit. O(1).
#[inline(always)]
fn within(p: [f64; 2]) -> bool {
    p[0].abs() <= LIMIT && p[1].abs() <= LIMIT
}

/// `p` moved onto the square. O(1).
fn clamped(p: [f64; 2]) -> [f64; 2] {
    p.map(|v| v.clamp(-LIMIT, LIMIT))
}

/// A [`Flattener`] that takes finite points past the limit, in raster
/// units, and gives it closed contours cut to the square. Its methods
/// return `false` once the sample limit is exceeded, against which the
/// points a curve is evaluated at to find its crossings count too.
pub(super) struct Cutter<'a> {
    flattener: Flattener<'a>,
    /// The contour's first point and the last command's end, as given.
    start: [f64; 2],
    current: [f64; 2],
}

impl<'a> Cutter<'a> {
    pub(super) fn new(flattener: Flattener<'a>) -> Self {
        Cutter {
            flattener,
            start: [0.0; 2],
            current: [0.0; 2],
        }
    }

    /// Starts a contour at `p`, closing the last. O(1).
    pub(super) fn move_to(&mut self, p: [f64; 2]) -> bool {
        let closed = self.close();
        self.start = p;
        self.current = p;
        closed && self.flattener.move_to_units(clamped(p))
    }

    /// Appends a line to `p`. O(1), with at most five parts.
    pub(super) fn line_to(&mut self, p: [f64; 2]) -> bool {
        let from = std::mem::replace(&mut self.current, p);
        if !(within(from) && within(p)) {
            let d = [p[0] - from[0], p[1] - from[1]];
            let mut cuts = Cuts::default();
            for axis in 0..2 {
                for side in [-LIMIT, LIMIT] {
                    cuts.add((side - from[axis]) / d[axis]);
                }
            }
            for &t in cuts.sorted() {
                let at = [from[0] + t * d[0], from[1] + t * d[1]];
                if !self.flattener.line_to_units(clamped(at)) {
                    return false;
                }
            }
        }
        self.flattener.line_to_units(clamped(p))
    }

    /// Appends a quadratic curve through `c` to `p`. O(as for
    /// [`Self::cubic_to`]).
    pub(super) fn quad_to(&mut self, c: [f64; 2], p: [f64; 2]) -> bool {
        let from = self.current;
        if within(from) && within(c) && within(p) {
            self.current = p;
            return self.flattener.quad_to_units(c, p);
        }
        // The same curve as a cubic, whose pieces' count is the same.
        let third = |end: [f64; 2]| [0, 1].map(|i| end[i] + (c[i] - end[i]) * (2.0 / 3.0));
        self.cubic_to(third(from), third(p), p)
    }

    /// Appends a cubic curve through `c0` and `c1` to `p`. O(n) for the n
    /// pieces of its parts inside the square, at most thirteen parts in
    /// all.
    pub(super) fn cubic_to(&mut self, c0: [f64; 2], c1: [f64; 2], p: [f64; 2]) -> bool {
        let from = self.current;
        let points = [from, c0, c1, p];
        if points.iter().all(|&p| within(p)) {
            self.current = p;
            return self.flattener.cubic_to_units(c0, c1, p);
        }
        let beyond = |axis: usize| {
            points.iter().all(|p| p[axis] <= -LIMIT) || points.iter().all(|p| p[axis] >= LIMIT)
        };
        if beyond(0) || beyond(1) {
            return self.line_to(p);
        }
        self.current = p;
        // The power form from + t (b + t (c + t d)), and the second
        // differences of the control points.
        let second = |i: usize| {
            let [p, q, r] = [points[i], points[i + 1], points[i + 2]];
            [p[0] - 2.0 * q[0] + r[0], p[1] - 2.0 * q[1] + r[1]]
        };
        let (a0, a1) = (second(0), second(1));
        let b = [0, 1].map(|i| 3.0 * (c0[i] - from[i]));
        let c = a0.map(|v| 3.0 * v);
        let d = [a1[0] - a0[0], a1[1] - a0[1]];
        let on = |i: usize, t: f64| from[i] + t * (b[i] + t * (c[i] + t * d[i]));
        let mut cuts = Cuts::default();
        for axis in 0..2 {
            // Between its turning points the curve crosses a side once.
            let mut ends = Cuts::default();
            for t in turns(b[axis], c[axis], d[axis]) {
                ends.add(t);
            }
            ends.add_end();
            for side in [-LIMIT, LIMIT] {
                let mut low = 0.0;
                for &end in ends.sorted() {
                    let below = on(axis, low) < side;
                    if below != (on(axis, end) < side) {
                        if !self.flattener.spend(HALVINGS) {
                            return false;
                        }
                        let (mut low, mut high) = (low, end);
                        for _ in 0..HALVINGS {
                            let middle = 0.5 * (low + high);
                            if (on(axis, middle) < side) == below {
                                low = middle;
                            } else {
                                high = middle;
                            }
                        }
                        cuts.add(high);
                    }
                    low = end;
                }
            }
        }
        cuts.add_end();
        let mut low = 0.0;
        for &end in cuts.sorted() {
            let at = |t: f64| clamped([on(0, t), on(1, t)]);
            let extent = end - low;
            let middle = low + 0.5 * extent;
            if within([on(0, middle), on(1, middle)]) {
                // The part's own second differences: the curve's at its
                // ends, scaled by its extent's square.
                let square = |t: f64| {
                    let [x, y] = [0, 1].map(|i| (a0[i] + t * d[i]) * extent * extent);
                    x * x + y * y
                };
                let m2 = square(low).max(square(end));
                for t in Pieces::new(m2, 6.0).parameters() {
                    if !self.flattener.line_to_units(at(low + t * extent)) {
                        return false;
                    }
                }
            }
            let to = if end < 1.0 { at(end) } else { clamped(p) };
            if !self.flattener.line_to_units(to) {
                return false;
            }
            low = end;
        }
        true
    }

    /// Closes the contour, if one is open. O(1).
    pub(super) fn close(&mut self) -> bool {
        // The flattener's own closing line needs no cut within the limit.
        let whole = within(self.current) && within(self.start);
        let ok = whole || !self.flattener.is_open() || self.line_to(self.start);
        self.current = self.start;
        self.flattener.close();
        ok
    }

    /// Closes the contour and finishes the flattener. O(1).
    pub(super) fn finish(mut self) -> Option<usize> {
        self.close();
        self.flattener.finish()
    }
}

/// The parameters in (0, 1) where b t + c t² + d t³ turns, others among
/// them when it has fewer than two. O(1).
fn turns(b: f64, c: f64, d: f64) -> [f64; 2] {
    // The roots of b + 2 c t + 3 d t², without cancelling.
    let q = -(c + (c * c - 3.0 * b * d).max(0.0).sqrt().copysign(c));
    [q / (3.0 * d), b / q]
}

/// Up to twelve parameters inside (0, 1) and the end, 1.
#[derive(Default)]
struct Cuts {
    at: [f64; 13],
    len: usize,
}

impl Cuts {
    /// Adds `t` when it lies inside (0, 1), which NaN does not. O(1).
    fn add(&mut self, t: f64) {
        if t > 0.0 && t < 1.0 {
            self.at[self.len] = t;
            self.len += 1;
        }
    }

    fn add_end(&mut self) {
        self.at[self.len] = 1.0;
        self.len += 1;
    }

    /// The parameters in rising order. O(n²) for at most 13.
    fn sorted(&mut self) -> &[f64] {
        let cuts = &mut self.at[..self.len];
        cuts.sort_unstable_by(f64::total_cmp);
        cuts
    }
}

/// Appends the closed polygon of `points`, in pixels, to `out`, cut to the
/// limit; a NaN counts as 0. O(p).
pub(crate) fn polygon(points: impl IntoIterator<Item = [f64; 2]>, out: &mut Polygons) {
    let mut cutter = Cutter::new(Flattener::new(out, usize::MAX));
    let mut points = points.into_iter().map(super::scaled);
    if let Some(first) = points.next() {
        cutter.move_to(first);
        for point in points {
            cutter.line_to(point);
        }
    }
    cutter.finish();
}

#[cfg(test)]
mod tests {
    use super::super::{flatten_within, units};
    use super::*;
    use crate::outline::Command;
    use crate::raster::UNIT;

    /// A fixed xorshift stream of values in −1 to 1.
    fn stream() -> impl FnMut() -> f64 {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 52) as f64 - 1.0
        }
    }

    /// How often the closed polygon of `points` winds round `q`, and how
    /// near its edges come to it. O(p).
    fn winding(points: &[[f64; 2]], q: [f64; 2]) -> (i32, f64) {
        let (mut turns, mut nearest) = (0, f64::MAX);
        for (i, a) in points.iter().enumerate() {
            let b = points[(i + 1) % points.len()];
            let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
            let (px, py) = (q[0] - a[0], q[1] - a[1]);
            let cross = dx * py - dy * px;
            if (a[1] <= q[1]) != (b[1] <= q[1]) && (cross > 0.0) == (dy > 0.0) {
                turns += if dy > 0.0 { 1 } else { -1 };
            }
            let t = ((px * dx + py * dy) / (dx * dx + dy * dy)).clamp(0.0, 1.0);
            nearest = nearest.min((px - t * dx).hypot(py - t * dy));
        }
        (turns, nearest)
    }

    /// Checks that the contour of `commands`, whose outline is `exact` in
    /// pixels, winds round points near the origin as the outline does, and
    /// stays within the limit.
    fn check(commands: &[Command], exact: &[[f64; 2]], next: &mut impl FnMut() -> f64) -> usize {
        let mut cut = Polygons::default();
        flatten_within(commands, &mut cut, usize::MAX).unwrap();
        let limit = 1 << 30;
        assert!(cut.points.iter().flatten().all(|v| v.abs() <= limit));
        let cut: Vec<[f64; 2]> = cut
            .points
            .iter()
            .map(|p| p.map(|v| f64::from(v) / f64::from(UNIT)))
            .collect();
        let mut compared = 0;
        for _ in 0..16 {
            let q = [2000.0 * next(), 2000.0 * next()];
            let (turns, nearest) = winding(exact, q);
            if nearest > 0.5 {
                assert_eq!(winding(&cut, q).0, turns, "{commands:?} at {q:?}");
                compared += 1;
            }
        }
        compared
    }

    #[test]
    fn polygons_past_the_limit_keep_their_windings() {
        let mut next = stream();
        let mut compared = 0;
        for i in 0..400 {
            // Up to 2²⁴ px, where `f32` holds whole pixels.
            let size = f64::from(1u32 << (20 + i % 5));
            let points: Vec<[f64; 2]> = (0..3 + i % 6)
                .map(|_| [(size * next()).round(), (size * next()).round()])
                .collect();
            let line = |p: &[f64; 2]| Command::Line(p.map(|v| v as f32));
            let mut commands: Vec<Command> = points.iter().map(line).collect();
            commands[0] = Command::Move(points[0].map(|v| v as f32));
            // Closed or not, the contour closes.
            if i % 2 == 0 {
                commands.push(Command::Close);
            }
            compared += check(&commands, &points, &mut next);
        }
        assert!(compared > 6000, "{compared}");
    }

    #[test]
    fn polygons_clamped_to_sides_keep_the_windings_inside() {
        let mut next = stream();
        let sides = [-700, -300, 500, 900];
        let mut compared = 0;
        for i in 0..600 {
            let size = f64::from(1u32 << (9 + i % 21));
            let mut whole = Polygons::default();
            for contour in 0..1 + i % 3 {
                let count = 3 + (i + contour) % 6;
                let points = (0..count).map(|_| [size * next(), size * next()].map(|v| v as i32));
                whole.points.extend(points);
                whole.ends.push(whole.points.len());
            }
            let mut clamped = whole.clone();
            clamped.clamp(sides);
            for &[x, y] in &clamped.points {
                assert!(sides[0] <= x && x <= sides[2] && sides[1] <= y && y <= sides[3]);
            }
            let windings = |polygons: &Polygons, q| {
                let contours = polygons.contours();
                contours.fold((0, f64::MAX), |(turns, nearest), contour| {
                    let points: Vec<_> = contour.iter().map(|p| p.map(f64::from)).collect();
                    let (more, near) = winding(&points, q);
                    (turns + more, nearest.min(near))
                })
            };
            for _ in 0..16 {
                let q = [600.0 * next() - 100.0, 600.0 * next() + 300.0];
                let (turns, nearest) = windings(&whole, q);
                if nearest > 1.0 {
                    assert_eq!(windings(&clamped, q).0, turns, "{whole:?} at {q:?}");
                    compared += 1;
                }
            }
        }
        assert!(compared > 9000, "{compared}");
    }

    #[test]
    fn a_clamped_polygon_keeps_no_more_of_what_lies_outside_than_it_needs() {
        let clamped = |contours: &[&[[i32; 2]]]| {
            let mut polygons = Polygons::default();
            for contour in contours {
                polygons.points.extend_from_slice(contour);
                polygons.ends.push(polygons.points.len());
            }
            polygons.clamp([0, 0, 10, 10]);
            polygons
        };
        // One within the sides stays as it is, and one beside them goes.
        let within = [[0, 0], [10, 3], [4, 10]];
        let beside: Vec<_> = (0..99).map(|i| [20 + i % 2, i]).collect();
        let both = clamped(&[&within, &beside]);
        assert_eq!((&both.points[..], &both.ends[..]), (&within[..], &[3][..]));
        // Of one that wriggles up on the left and down on the right the sides
        // are left.
        let up = (-50..50).map(|i| [-20 - i % 2, i]);
        let down = (-50..50).rev().map(|i| [20 + i % 2, i]);
        let around: Vec<_> = up.chain(down).collect();
        let around = clamped(&[&around]);
        assert_eq!(around.bounds(), Some([0, 0, 10, 10]));
        assert!(around.points.len() <= 6, "{around:?}");
    }

    #[test]
    fn curves_past_the_limit_keep_their_course_inside_it() {
        let mut next = stream();
        let mut compared = 0;
        for i in 0..60 {
            let size = f64::from(1u32 << (21 + i % 4));
            // Every third ends near the origin, so its course there is
            // the curve's end.
            let near = if i % 3 == 0 { 1500.0 } else { size };
            let mut point = |size: f64| [(size * next()).round(), (size * next()).round()];
            let p = [point(near), point(size), point(size), point(size)];
            let f = p.map(|p| p.map(|v| v as f32));
            let quad = i % 2 == 0;
            let command = if quad {
                Command::Quad(f[1], f[2])
            } else {
                Command::Cubic(f[1], f[2], f[3])
            };
            let steps = 40_000;
            let exact: Vec<[f64; 2]> = (0..=steps)
                .map(|step| {
                    let t = f64::from(step) / f64::from(steps);
                    let u = 1.0 - t;
                    let w = if quad {
                        [u * u, 2.0 * u * t, t * t, 0.0]
                    } else {
                        [u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t]
                    };
                    [0, 1].map(|k| (0..4).map(|j| w[j] * p[j][k]).sum())
                })
                .collect();
            compared += check(&[Command::Move(f[0]), command], &exact, &mut next);
        }
        assert!(compared > 900, "{compared}");
    }

    #[test]
    fn a_path_partly_past_the_limit_flattens_the_rest_as_it_is() {
        let near = [
            Command::Move([1.0, 2.0]),
            Command::Quad([30.0, 40.0], [5.0, 60.0]),
            Command::Cubic([9.0, 9.0], [80.0, -7.0], [1.0, 2.0]),
            Command::Close,
            Command::Line([3.0, 9.0]),
            Command::Line([4.0, 1.0]),
        ];
        let far = [
            Command::Move([1e7, 0.0]),
            Command::Line([1e7, 9.0]),
            Command::Line([2e7, 0.0]),
        ];
        let mut alone = Polygons::default();
        flatten_within(&near, &mut alone, usize::MAX).unwrap();
        let mut both = alone.clone();
        flatten_within(&[&near[..], &far[..]].concat(), &mut both, usize::MAX).unwrap();
        let (points, ends) = (alone.points.len(), alone.ends.len());
        assert_eq!(both.points[..points], alone.points);
        assert_eq!(both.points[points..2 * points], alone.points);
        assert_eq!(both.ends[..ends], alone.ends);
    }

    #[test]
    fn a_curve_s_crossings_count_among_the_samples() {
        // A straight cubic from the origin to twice the limit crosses it
        // once: the start, the halvings that find the crossing, the ends of
        // the two parts, and the closing line's two.
        let far = 2.0 * (LIMIT / f64::from(UNIT)) as f32;
        let commands = [
            Command::Move([0.0; 2]),
            Command::Cubic([far / 3.0, 1.0], [far / 1.5, 2.0], [far, 3.0]),
        ];
        let mut out = Polygons::default();
        let sampled = flatten_within(&commands, &mut out, usize::MAX);
        assert_eq!(sampled, Some(1 + HALVINGS + 2 + 2));
        assert_eq!(flatten_within(&commands, &mut out, HALVINGS), None);
    }

    #[test]
    fn points_that_are_not_finite_stay_within_the_limit_and_the_samples() {
        for values in [
            [f32::INFINITY, f32::MAX, f32::NEG_INFINITY],
            [f32::NAN, f32::MIN, f32::INFINITY],
            [f32::MAX, f32::MIN, f32::MAX],
        ] {
            for i in 0..243 {
                let v = |k: u32| [values[0], values[1], values[2]][i / 3usize.pow(k) % 3];
                let commands = [
                    Command::Move([v(0), 7.0]),
                    Command::Cubic([v(1), v(2)], [-5.0, v(3)], [v(4), v(0)]),
                    Command::Quad([v(3), v(1)], [v(2), 1.0]),
                    Command::Close,
                ];
                let mut out = Polygons::default();
                let sampled = flatten_within(&commands, &mut out, usize::MAX).unwrap();
                assert!(out.points.iter().flatten().all(|v| v.abs() <= 1 << 30));
                let mut some = Polygons::default();
                assert_eq!(flatten_within(&commands, &mut some, sampled - 1), None);
                assert!(some.points.len() < sampled);
            }
        }
        assert_eq!(units([f64::NAN, 0.0]), None);
    }
}
