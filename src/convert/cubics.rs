//! Outlines with cubic curves alone, as few as follow the quadratic ones.
//!
//! Two quadratic curves that join smoothly are parts of one curve, on which
//! time passes steadily too, if each takes as long as its distances from the
//! control points to the joint say. So the points of a run alone tell when it
//! passes each joint. A cubic curve that leaves the run's ends in its directions
//! is then known but for how far its two control points lie along them, and the
//! places that the run is at in between give these as least squares. Where the
//! run was cut from a cubic curve, that is the one.

use std::array::from_fn;

use super::charstrings::size;
use super::shape::{Shape, Verb};

type Place = [f64; 2];

/// The most quadratic curves that become one.
const MOST: usize = 16;

/// The places sampled on each quadratic curve for least squares: its middle and
/// its end.
const SAMPLES: usize = 2;

/// The pieces each quadratic curve is split into when bounding the distance.
const PARTS: usize = 2;

/// How often the cubic difference polynomial may be halved to tighten its hull.
const DEPTH: u8 = 2;

/// The work of comparing one piece, in units of [`crate::outline::Work`], measured.
const COMPARED: u64 = 6;

fn minus(a: Place, b: Place) -> Place {
    from_fn(|axis| a[axis] - b[axis])
}

fn cross(a: Place, b: Place) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

fn dot(a: Place, b: Place) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

/// The place that is `part` of the way from `a` to `b`.
fn mix(a: Place, b: Place, part: f64) -> Place {
    from_fn(|axis| a[axis] + (b[axis] - a[axis]) * part)
}

/// A line or a curve of a contour.
#[derive(Debug)]
struct Segment {
    verb: Verb,
    /// Where it starts among the contour's points.
    from: usize,
    /// How long it takes, as a multiple of the one before, where both are
    /// quadratic curves and join smoothly; otherwise 0.
    ratio: f64,
}

/// A contour of an outline, and as it is drawn anew.
#[derive(Debug, Default)]
pub struct Contour {
    /// Its points at the peak of each of the glyph's regions.
    pub points: Vec<Vec<Place>>,
    segments: Vec<Segment>,
    /// Places on quadratic curves that join smoothly, at each peak, with the
    /// direction there, of length 1.
    samples: Vec<Vec<[Place; 2]>>,
    /// Scratch room for testing a fitted cubic across all layers.
    curves: Vec<[Place; 4]>,
    deltas: Vec<[[i32; 2]; 4]>,
    last: Vec<[Place; 3]>,
    pub verbs: Vec<Verb>,
    pub drawn: Vec<Vec<Place>>,
}

/// The start of the `length` quadratic curves from point `from` of `points` on,
/// their first and last control point, and their end. O(1).
fn ends(points: &[Place], from: usize, length: usize) -> [Place; 4] {
    [0, 1, 2 * length - 1, 2 * length].map(|at| points[from + at])
}

/// The cubic curve that leaves `ends` as quadratic curves do, its control points
/// `handles` times as far from them. O(1).
fn curve([start, first, last, end]: [Place; 4], handles: [f64; 2]) -> [Place; 4] {
    [
        start,
        mix(start, first, handles[0]),
        mix(end, last, handles[1]),
        end,
    ]
}

/// The handles for [`curve`] that take it nearest to the samples of `runs`,
/// each its ends and its samples, sideways, at `times`: about `usual`, which is
/// where they are for a cubic curve cut up. O(s) for s samples.
fn handles<'a>(
    runs: impl Iterator<Item = ([Place; 4], &'a [[Place; 2]])>,
    times: impl Iterator<Item = f64> + Clone,
    usual: [f64; 2],
) -> [f64; 2] {
    let ([mut xx, mut xy, mut yy], [mut xz, mut yz]) = ([0.0; 3], [0.0; 2]);
    for ([start, first, last, end], samples) in runs {
        for (time, &[place, along]) in times.clone().zip(samples) {
            let left = 1.0 - time;
            let x = 3.0 * left * left * time * cross(minus(first, start), along);
            let y = 3.0 * left * time * time * cross(minus(last, end), along);
            let chord = mix(start, end, time * time * (3.0 - 2.0 * time));
            let z = cross(minus(place, chord), along) - x * usual[0] - y * usual[1];
            (xx, xy, yy) = (xx + x * x, xy + x * y, yy + y * y);
            (xz, yz) = (xz + x * z, yz + y * z);
        }
    }
    // A little weight keeps a handle where the samples say nothing of it.
    let weight = 1e-3 * (xx + yy);
    let (xx, yy) = (xx + weight, yy + weight);
    let whole = xx * yy - xy * xy;
    [
        usual[0] + (xz * yy - yz * xy) / whole,
        usual[1] + (yz * xx - xz * xy) / whole,
    ]
}

/// The place and speed of cubic curve `p` at `time`. O(1).
fn cubic_at([a, b, c, d]: [Place; 4], time: f64) -> (Place, Place) {
    let (ab, bc, cd) = (mix(a, b, time), mix(b, c, time), mix(c, d, time));
    let (from, to) = (mix(ab, bc, time), mix(bc, cd, time));
    (mix(from, to, time), minus(to, from).map(|by| 3.0 * by))
}

/// The place and speed of quadratic curve `p` at `time`. O(1).
fn quad_at([a, b, c]: [Place; 3], time: f64) -> (Place, Place) {
    let (from, to) = (mix(a, b, time), mix(b, c, time));
    (mix(from, to, time), minus(to, from).map(|by| 2.0 * by))
}

/// Whether the cubic Bézier curve `d` stays within squared distance `limit_sq`
/// of the origin everywhere on `[0, 1]`, given its ends already do, checked by
/// its convex hull after up to `depth` midpoint subdivisions. O(2^`depth`).
fn within_bound(d: [Place; 4], limit_sq: f64, depth: u8) -> bool {
    if dot(d[1], d[1]) <= limit_sq && dot(d[2], d[2]) <= limit_sq {
        return true;
    }
    if depth == 0 {
        return false;
    }
    let m01 = mix(d[0], d[1], 0.5);
    let m12 = mix(d[1], d[2], 0.5);
    let m23 = mix(d[2], d[3], 0.5);
    let l2 = mix(m01, m12, 0.5);
    let r1 = mix(m12, m23, 0.5);
    let mid = mix(l2, r1, 0.5);
    dot(mid, mid) <= limit_sq
        && within_bound([d[0], m01, l2, mid], limit_sq, depth - 1)
        && within_bound([mid, r1, m23, d[3]], limit_sq, depth - 1)
}

impl Contour {
    /// How long the quadratic curve from point `to` takes as a multiple of that
    /// from point `from`, which it follows, where they join smoothly at each peak,
    /// and not at or closest to an extreme of the default outline, where a point
    /// is of use; otherwise 0. O(l) for l layers.
    fn ratio(&self, from: usize, to: usize) -> f64 {
        let mut lengths = [0.0; 2];
        for (layer, points) in self.points.iter().enumerate() {
            let steps = [from, from + 1, to, to + 1].map(|at| minus(points[at + 1], points[at]));
            // At an extreme on either side, or the joint closer to one inside
            // either curve.
            let near = |a: f64, b: f64| a * b <= 0.0 && a.abs() <= b.abs();
            let level = (0..2).any(|axis| {
                steps[1][axis] * steps[2][axis] <= 0.0
                    || near(steps[1][axis], steps[0][axis])
                    || near(steps[2][axis], steps[3][axis])
            });
            let along = dot(steps[1], steps[2]);
            if level && layer == 0 || !along.is_finite() || along <= 0.0 {
                return 0.0;
            }
            lengths = from_fn(|at| lengths[at] + dot(steps[1 + at], steps[1 + at]).sqrt());
        }
        lengths[1] / lengths[0]
    }

    /// Samples the `count` quadratic curves from point `from` on. O(c × l) for c
    /// curves in l layers.
    fn sample(&mut self, from: usize, count: usize) {
        self.samples.resize_with(self.points.len(), Vec::new);
        for (samples, points) in self.samples.iter_mut().zip(&self.points) {
            samples.clear();
            samples.reserve(SAMPLES * count);
            let curves = points[from..].windows(3).step_by(2).take(count);
            for curve in curves {
                let [a, b, c] = [curve[0], curve[1], curve[2]];
                samples.extend_from_slice(&from_fn::<_, SAMPLES, _>(|at| {
                    let time = (at + 1) as f64 / SAMPLES as f64;
                    let (from, to) = (mix(a, b, time), mix(b, c, time));
                    let along = minus(to, from);
                    let length = dot(along, along).sqrt();
                    [mix(from, to, time), along.map(|by| by / length)]
                }));
            }
        }
    }

    /// How many of the segments from `first` to `end`, quadratic curves that join
    /// smoothly, of which `sampled` more come before them in the samples, one cubic
    /// curve follows within `tolerance` with its points on a grid of `scale` places
    /// to the unit, and its handles. The work joins `work`. O((l × m + s) log m)
    /// for l layers with s shares and m = [`MOST`] curves.
    fn longest(
        &mut self,
        shape: &Shape,
        [first, end]: [usize; 2],
        sampled: usize,
        scale: f64,
        tolerance: f64,
        work: &mut u64,
    ) -> (usize, [f64; 2]) {
        let most = (end - first).min(MOST);
        // One alone is a cubic curve with its control points at two thirds.
        let mut best = (1, [2.0 / 3.0; 2]);
        // When each curve starts, and when it is at its samples, the first of them
        // taking 1.
        let mut starts = [0.0; MOST + 1];
        let mut times = [0.0; SAMPLES * MOST];
        let mut step = 1.0;
        for (at, segment) in self.segments[first..first + most].iter().enumerate() {
            step *= if at > 0 { segment.ratio } else { 1.0 };
            starts[at + 1] = starts[at] + step;
            for (part, time) in times[SAMPLES * at..][..SAMPLES].iter_mut().enumerate() {
                *time = starts[at] + step * (part + 1) as f64 / SAMPLES as f64;
            }
        }
        let limit_sq = (tolerance * tolerance).max(0.5 / (scale * scale)) * (1.0 + 1e-12);
        let layers = self.points.len();
        let mut fit = |length: usize| -> Option<[f64; 2]> {
            let whole = starts[length];
            let count = SAMPLES * length - 1;
            let times_iter = times[..count].iter().map(|time| time / whole);
            let seg0_from = self.segments[first].from;
            *work += COMPARED * (PARTS * length * layers) as u64;
            let usual = [starts[1], whole - starts[length - 1]].map(|own| whole / own / 1.5);
            let runs = (0..layers).map(|layer| {
                (
                    ends(&self.points[layer], seg0_from, length),
                    &self.samples[layer][SAMPLES * sampled..][..count],
                )
            });
            let handles = handles(runs, times_iter, usual);
            if !handles.iter().all(|&by| by > 0.0 && by.is_finite()) {
                return None;
            }
            self.curves.clear();
            for layer in 0..layers {
                self.curves
                    .push(curve(ends(&self.points[layer], seg0_from, length), handles));
            }
            shape.round_peaks(&mut self.curves, scale, &mut self.deltas);
            let fits = |d: Place| dot(d, d) <= limit_sq;
            self.last.clear();
            for layer in 0..layers {
                let p = &self.points[layer][seg0_from..];
                let (c0, c0s) = cubic_at(self.curves[layer], 0.0);
                let (q0, q0s) = quad_at([p[0], p[1], p[2]], 0.0);
                let d0 = minus(c0, q0);
                if !fits(d0) {
                    return None;
                }
                self.last.push([d0, c0s, q0s]);
            }
            let h = 1.0 / PARTS as f64;
            let mut before = 0.0;
            for at in 0..length {
                let seg_from = self.segments[first + at].from;
                if at > 0 {
                    for layer in 0..layers {
                        let p = &self.points[layer][seg_from..];
                        self.last[layer][2] = quad_at([p[0], p[1], p[2]], 0.0).1;
                    }
                }
                let start = starts[at] / whole;
                let span = (starts[at + 1] - starts[at]) / whole;
                for part in 1..=PARTS {
                    let t = part as f64 * h;
                    let time = if at + 1 == length && part == PARTS {
                        1.0
                    } else {
                        let mut u = start + span * t;
                        let (mut along, mut speeds) = (0.0, 0.0);
                        for layer in 0..layers {
                            let p = &self.points[layer][seg_from..];
                            let (q, _) = quad_at([p[0], p[1], p[2]], t);
                            let (c, cs) = cubic_at(self.curves[layer], u);
                            along += dot(minus(q, c), cs);
                            speeds += dot(cs, cs);
                        }
                        if speeds > 0.0 {
                            u += along / speeds;
                        }
                        if layers > 1 && u > before && u < 1.0 {
                            let (mut lo, mut hi) = (before - u, 1.0 - u);
                            for layer in 0..layers {
                                let p = &self.points[layer][seg_from..];
                                let (q, _) = quad_at([p[0], p[1], p[2]], t);
                                let (c, cs) = cubic_at(self.curves[layer], u);
                                let r = minus(c, q);
                                let a = dot(cs, cs);
                                let b = dot(r, cs);
                                let w = (b * b - a * (dot(r, r) - limit_sq)).sqrt();
                                if !w.is_finite() {
                                    return None;
                                }
                                if a > 0.0 {
                                    lo = lo.max((-b - w) / a);
                                    hi = hi.min((-b + w) / a);
                                }
                            }
                            if lo > hi {
                                return None;
                            }
                            u += 0.5 * (lo + hi);
                        }
                        u
                    };
                    if !(time > before && time <= 1.0) {
                        return None;
                    }
                    let by = time - before;
                    for layer in 0..layers {
                        let p = &self.points[layer][seg_from..];
                        let (q1, q1s) = quad_at([p[0], p[1], p[2]], t);
                        let (c1, c1s) = cubic_at(self.curves[layer], time);
                        let [d0, c0s, q0s] = self.last[layer];
                        let d3 = minus(c1, q1);
                        if !fits(d3) {
                            return None;
                        }
                        let d1 = from_fn(|x| d0[x] + (c0s[x] * by - q0s[x] * h) / 3.0);
                        let d2 = from_fn(|x| d3[x] - (c1s[x] * by - q1s[x] * h) / 3.0);
                        if !within_bound([d0, d1, d2, d3], limit_sq, DEPTH) {
                            return None;
                        }
                        self.last[layer] = [d3, c1s, q1s];
                    }
                    before = time;
                }
            }
            Some(handles)
        };
        let (mut length, mut past) = (most, most + 1);
        while length > best.0 {
            match fit(length) {
                Some(handles) => best = (length, handles),
                None => past = length,
            }
            length = (best.0 + past) / 2;
        }
        best
    }

    /// Draws the contour of `verbs` and the points with cubic curves for its
    /// quadratic ones, those joined that one follows within `tolerance` with its
    /// points on a grid of 2^`grid` to the unit. It is turned round, ends where it
    /// starts, and starts where charstrings are shortest: after the line that takes
    /// the most bytes, or else at a corner or an extreme. The answer is whether any
    /// took the place of several. The work joins `work`. O(p × (l + s)) for p
    /// points in l layers with s shares, which end up in the order of this.
    pub fn draw(
        &mut self,
        shape: &Shape,
        verbs: &[Verb],
        grid: u32,
        tolerance: f64,
        work: &mut u64,
    ) -> bool {
        self.verbs.clear();
        self.drawn.resize_with(self.points.len(), Vec::new);
        self.drawn.iter_mut().for_each(Vec::clear);
        // Its last point is where it starts, or a line goes there.
        let closed = |points: &Vec<Place>| points.first() == points.last();
        let line = (!self.points.iter().all(closed)).then_some(Verb::Line);
        for points in &mut self.points {
            points.extend(line.map(|_| points[0]));
            points.reverse();
        }
        self.segments.clear();
        let mut end = 0;
        for verb in line.into_iter().chain(verbs[1..].iter().rev().copied()) {
            self.segments.push(Segment {
                verb,
                from: end,
                ratio: 0.0,
            });
            end += verb.points();
        }
        for at in 0..self.segments.len() {
            let before = at.checked_sub(1).unwrap_or(self.segments.len() - 1);
            let [before, own] = [before, at].map(|at| &self.segments[at]);
            if [before.verb, own.verb] == [Verb::Quad; 2] {
                self.segments[at].ratio = self.ratio(before.from, own.from);
            }
        }
        let scale = f64::from(1u32 << grid);
        let bytes = |segment: &(usize, &Segment)| {
            let points = &self.points[0][segment.1.from..];
            let step = minus(points[1], points[0]).map(|by| (by * scale) as i32);
            let steps = step.iter().filter(|by| **by != 0);
            steps.map(|by| size(*by, grid)).sum::<u32>()
        };
        let mut all = self.segments.iter().enumerate();
        let lines = all
            .clone()
            .filter(|(_, segment)| segment.verb == Verb::Line);
        let first = match lines.max_by_key(bytes) {
            Some((line, _)) => (line + 1) % self.segments.len(),
            None => all
                .find(|(_, segment)| segment.ratio == 0.0)
                .map_or(0, |(at, _)| at),
        };
        let Some(&Segment { from: turn, .. }) = self.segments.get(first) else {
            return false;
        };
        self.segments.rotate_left(first);
        for segment in &mut self.segments {
            segment.from = (segment.from + end - turn) % end;
        }
        self.verbs.push(Verb::Move);
        for (points, drawn) in self.points.iter_mut().zip(&mut self.drawn) {
            points.pop();
            points.rotate_left(turn);
            points.push(points[0]);
            drawn.push(points[0]);
        }
        let (mut at, mut redrawn) = (0, false);
        while let Some(&Segment { verb, from, .. }) = self.segments.get(at) {
            if verb != Verb::Quad {
                self.verbs.push(verb);
                for (points, drawn) in self.points.iter().zip(&mut self.drawn) {
                    drawn.extend_from_slice(&points[from + 1..][..verb.points()]);
                }
                at += 1;
                continue;
            }
            let more = self.segments[at + 1..]
                .iter()
                .take_while(|next| next.ratio > 0.0);
            let (start, end) = (at, at + 1 + more.count());
            if end - start > 1 {
                self.sample(from, end - start);
            }
            while at < end {
                let (length, handles) =
                    self.longest(shape, [at, end], at - start, scale, tolerance, work);
                self.verbs.push(Verb::Cubic);
                for (points, drawn) in self.points.iter().zip(&mut self.drawn) {
                    let curve = curve(ends(points, self.segments[at].from, length), handles);
                    drawn.extend_from_slice(&curve[1..]);
                }
                at += length;
                redrawn |= length > 1;
            }
        }
        redrawn
    }
}

#[cfg(test)]
mod tests {
    use super::super::quadratics;
    use super::super::shape::Shape;
    use super::*;
    use crate::outline::Point;

    /// A shape of one contour, `layers` having its points.
    fn shape(verbs: &[Verb], layers: Vec<Vec<Point>>) -> Shape {
        Shape {
            verbs: [&[Verb::Move], verbs].concat(),
            regions: (1..layers.len() as u16).collect(),
            shares: vec![Vec::new(); layers.len() - 1],
            layers,
            ..Shape::default()
        }
    }

    /// The points of `curves`, each of them cut into quadratic ones within
    /// `tolerance` of it, that meet halfway between their control points.
    fn cut(curves: &[[Place; 4]], tolerance: f64) -> Vec<Vec<Point>> {
        let mut fit = quadratics::Fit::default();
        let controls = fit.fit(curves, tolerance, &mut 0);
        let each = controls.chunks_exact(controls.len() / curves.len());
        let points = curves.iter().zip(each).map(|(curve, controls)| {
            let mut points = vec![curve[0]];
            for pair in controls.windows(2) {
                points.extend([pair[0], mix(pair[0], pair[1], 0.5)]);
            }
            points.extend([controls[controls.len() - 1], curve[3]]);
            points
                .iter()
                .map(|point| point.map(|value| value as f32))
                .collect()
        });
        points.collect()
    }

    fn near(a: Place, b: Place, by: f64) -> bool {
        (0..2).all(|axis| (a[axis] - b[axis]).abs() <= by)
    }

    /// The first contour of `shape` as it is drawn anew, and whether curves were
    /// joined.
    fn draw(shape: &Shape) -> (Contour, bool) {
        let mut contour = Contour::default();
        let (verbs, range) = shape.contours().next().unwrap();
        shape.read(range, &mut contour.points, &mut 0).unwrap();
        shape.rise(&mut contour.points, &mut 0);
        let redrawn = contour.draw(shape, verbs, 0, 0.5, &mut 0);
        (contour, redrawn)
    }

    /// Places along the first `count` curves of `points`, whose control points are
    /// each `order` in number with their end.
    fn along(points: &[Place], order: usize, count: usize) -> Vec<Place> {
        let on = |curve: &[Place], time: f64| {
            let mut points = curve.to_vec();
            while points.len() > 1 {
                let pairs = points.windows(2);
                points = pairs.map(|pair| mix(pair[0], pair[1], time)).collect();
            }
            points[0]
        };
        let curves = points.windows(order + 1).step_by(order).take(count);
        let places = |curve| (0..=300).map(move |at| on(curve, f64::from(at) / 300.0));
        curves.flat_map(places).collect()
    }

    /// How far the quadratic curves through `layers`, the default ones and those at
    /// a peak, lie from the curves drawn for them at most, `part` of the way there.
    fn off(layers: [&[Point]; 2], part: f64) -> f64 {
        let moves = layers[0].iter().zip(layers[1]);
        let moves = moves.map(|(from, to)| from_fn(|axis| to[axis] - from[axis]));
        let own = vec![layers[0].to_vec(), moves.collect()];
        let (made, _) = draw(&shape(&vec![Verb::Quad; layers[0].len() / 2], own));
        let between = |[from, to]: [Vec<Place>; 2]| -> Vec<Place> {
            from.iter()
                .zip(&to)
                .map(|(from, to)| mix(*from, *to, part))
                .collect()
        };
        let own = layers.map(|points| points.iter().map(|point| point.map(f64::from)).collect());
        let own = along(&between(own), 2, usize::MAX);
        let drawn = [0, 1].map(|at| made.drawn[at].iter().map(|at| at.map(f64::round)).collect());
        let curves = made.verbs.iter().filter(|verb| **verb == Verb::Cubic);
        let drawn = along(&between(drawn), 3, curves.count());
        let far = |from: &[Place], to: &[Place]| {
            let nearest = |from: &Place| {
                let each = to
                    .iter()
                    .map(|to| dot(minus(*from, *to), minus(*from, *to)));
                each.fold(f64::MAX, f64::min)
            };
            from.iter().map(nearest).fold(0.0, f64::max).sqrt()
        };
        far(&own, &drawn).max(far(&drawn, &own))
    }

    #[test]
    fn curves_that_turn_back_or_vary_unlike_each_other_stay_near() {
        let sharp: [Point; 5] = [
            [200.5, -98.0],
            [195.0, -132.0],
            [198.0, -111.5],
            [201.0, -91.0],
            [228.0, 11.0],
        ];
        assert!(off([&sharp; 2], 0.0) < 0.72);
        // Whose curves take other shares of the whole at the peak.
        let unlike: [[Point; 11]; 2] = [
            [
                [-88.0, 95.0],
                [-88.0, 84.0],
                [-86.5, 72.5],
                [-85.0, 61.0],
                [-83.0, 50.0],
                [-81.0, 39.0],
                [-79.0, 30.5],
                [-77.0, 22.0],
                [-74.5, 17.0],
                [-72.0, 12.0],
                [-70.0, 11.0],
            ],
            [
                [-88.0, 95.0],
                [-86.0, 57.0],
                [-76.5, 48.5],
                [-67.0, 40.0],
                [-74.0, 30.0],
                [-81.0, 20.0],
                [-82.0, 22.0],
                [-83.0, 24.0],
                [-64.5, 32.0],
                [-46.0, 40.0],
                [-70.0, 11.0],
            ],
        ];
        for part in [0.0, 0.25, 0.5, 0.75, 1.0] {
            let off = off(unlike.each_ref().map(|points| &points[..]), part);
            assert!(off < 0.72, "{off} at {part}");
        }
        // Two non-default peaks whose curves take opposite shares of the whole:
        // halfway between them must stay within the bound as well.
        let mid: Vec<Point> = unlike[0]
            .iter()
            .zip(&unlike[1])
            .map(|(a, b)| [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])])
            .collect();
        let deltas = |peak: &[Point]| -> Vec<Point> {
            mid.iter()
                .zip(peak)
                .map(|(from, to)| [to[0] - from[0], to[1] - from[1]])
                .collect()
        };
        let three = vec![mid.clone(), deltas(&unlike[0]), deltas(&unlike[1])];
        let (made, _) = draw(&shape(&vec![Verb::Quad; unlike[0].len() / 2], three));
        let own = [0, 1].map(|at| {
            unlike[at]
                .iter()
                .map(|p| p.map(f64::from))
                .collect::<Vec<Place>>()
        });
        let drawn = [1, 2].map(|at| {
            made.drawn[at]
                .iter()
                .map(|p| p.map(f64::round))
                .collect::<Vec<Place>>()
        });
        let between = |a: &[Place], b: &[Place], part: f64| -> Vec<Place> {
            a.iter().zip(b).map(|(a, b)| mix(*a, *b, part)).collect()
        };
        let curves = made
            .verbs
            .iter()
            .filter(|verb| **verb == Verb::Cubic)
            .count();
        for part in [0.0, 0.25, 0.5, 0.75, 1.0] {
            let own = along(&between(&own[0], &own[1], part), 2, usize::MAX);
            let drawn = along(&between(&drawn[0], &drawn[1], part), 3, curves);
            let far = |from: &[Place], to: &[Place]| {
                from.iter()
                    .map(|p| {
                        to.iter()
                            .map(|q| dot(minus(*p, *q), minus(*p, *q)))
                            .fold(f64::MAX, f64::min)
                    })
                    .fold(0.0, f64::max)
                    .sqrt()
            };
            let off = far(&own, &drawn).max(far(&drawn, &own));
            assert!(off < 0.72, "{off} between peaks at {part}");
        }
    }

    #[test]
    fn a_cubic_curve_cut_up_comes_back() {
        let curve = [[0.0, 0.0], [0.0, 290.0], [210.0, 500.0], [500.0, 500.0]];
        let [points] = &cut(&[curve], 0.05)[..] else {
            panic!("one layer");
        };
        let count = points.len() / 2;
        assert!(count > 3, "{count}");
        let (made, redrawn) = draw(&shape(&vec![Verb::Quad; count], vec![points.clone()]));
        // Turned round, from the line that closes it on.
        assert_eq!(made.verbs, [Verb::Move, Verb::Cubic, Verb::Line]);
        assert!(redrawn);
        for (place, at) in made.drawn[0].iter().zip([3, 2, 1, 0]) {
            assert!(near(*place, curve[at], 1.0), "{place:?} of {at}");
        }
    }

    #[test]
    fn a_run_that_varies_becomes_one_curve_everywhere() {
        let curves = [
            [[0.0, 0.0], [0.0, 290.0], [210.0, 500.0], [500.0, 500.0]],
            [[0.0, 0.0], [0.0, 200.0], [400.0, 600.0], [700.0, 600.0]],
        ];
        let mut layers = cut(&curves, 0.05);
        let count = layers[0].len() / 2;
        for at in 0..layers[0].len() {
            layers[1][at] = from_fn(|axis| layers[1][at][axis] - layers[0][at][axis]);
        }
        let (made, _) = draw(&shape(&vec![Verb::Quad; count], layers));
        assert_eq!(made.verbs, [Verb::Move, Verb::Cubic, Verb::Line]);
        for (place, at) in (0..4).zip([3, 2, 1, 0]) {
            for (drawn, curve) in made.drawn.iter().zip(&curves) {
                assert!(near(drawn[place], curve[at], 2.0), "{at}");
            }
        }
    }

    #[test]
    fn corners_extremes_and_what_does_not_fit_stay() {
        let count = |points: &[Point]| {
            let verbs = vec![Verb::Quad; points.len() / 2];
            let (made, _) = draw(&shape(&verbs, vec![points.to_vec()]));
            made.verbs
                .iter()
                .filter(|verb| **verb == Verb::Cubic)
                .count()
        };
        // An arch over an extreme, one a unit off level after it, one whose
        // extreme lies inside a curve near the joint, a corner, a wave of two
        // sharp turns, and a point that others share.
        assert_eq!(
            count(&[
                [0.0, 0.0],
                [0.0, 90.0],
                [90.0, 90.0],
                [180.0, 90.0],
                [180.0, 0.0]
            ]),
            2
        );
        assert_eq!(
            count(&[
                [20.0, 100.0],
                [0.0, 80.0],
                [0.0, 50.0],
                [1.0, 20.0],
                [20.0, 0.0]
            ]),
            2
        );
        assert_eq!(
            count(&[
                [219.5, 350.5],
                [207.0, 369.0],
                [205.0, 391.0],
                [204.0, 411.0],
                [210.5, 436.0]
            ]),
            2
        );
        assert_eq!(
            count(&[
                [0.0, 0.0],
                [0.0, 90.0],
                [90.0, 90.0],
                [95.0, 0.0],
                [180.0, 5.0]
            ]),
            2
        );
        assert_eq!(
            count(&[
                [0.0, 0.0],
                [5.0, 200.0],
                [90.0, 210.0],
                [175.0, 220.0],
                [180.0, 420.0]
            ]),
            2
        );
        assert_eq!(count(&[[5.0, 5.0]; 7]), 3);
    }

    #[test]
    fn a_quadratic_curve_alone_is_a_cubic_one() {
        let (made, redrawn) = draw(&shape(
            &[Verb::Quad, Verb::Line],
            vec![vec![[0.0, 0.0], [30.0, 60.0], [90.0, 0.0], [0.0, 0.0]]],
        ));
        assert!(!redrawn);
        // After the line, which comes to the end.
        assert_eq!(made.verbs, [Verb::Move, Verb::Cubic, Verb::Line]);
        let expected = [
            [90.0, 0.0],
            [50.0, 40.0],
            [20.0, 40.0],
            [0.0, 0.0],
            [90.0, 0.0],
        ];
        for (place, expected) in made.drawn[0].iter().zip(expected) {
            assert!(near(*place, expected, 1e-4), "{place:?} for {expected:?}");
        }
    }
}
