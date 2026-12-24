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
use super::shape::Verb;

type Place = [f64; 2];

/// The most quadratic curves that become one.
const MOST: usize = 16;

/// The places compared on each quadratic curve, evenly in time, its end among
/// them. At three, curves that swing out between them pass.
const SAMPLES: usize = 4;

/// The work of comparing one, in units of [`crate::outline::Work`], measured.
const COMPARED: u64 = 2;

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

/// Whether the cubic curve of the points passes the `samples` in their order,
/// each within `tolerance`, close to `times`. O(s) for s samples.
fn is_near(
    [a, b, c, d]: [Place; 4],
    samples: &[[Place; 2]],
    times: impl Iterator<Item = f64>,
    tolerance: f64,
) -> bool {
    // Where it is at a time, and how it moves there.
    let at = |time| {
        let (ab, bc, cd) = (mix(a, b, time), mix(b, c, time), mix(c, d, time));
        let (from, to) = (mix(ab, bc, time), mix(bc, cd, time));
        (mix(from, to, time), minus(to, from).map(|by| 3.0 * by))
    };
    let mut last = 0.0;
    times.zip(samples).all(|(time, &[place, along])| {
        let (near, speed) = at(time);
        let nearest = time + dot(minus(place, near), speed) / dot(speed, speed);
        let off = minus(place, at(nearest).0);
        let in_order = last < nearest && nearest < 1.0 && dot(speed, along) > 0.0;
        last = nearest;
        in_order && dot(off, off) <= tolerance * tolerance
    })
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
        for (time, &[place, along]) in times.clone().zip(samples).skip(1).step_by(2) {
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

impl Contour {
    /// How long the quadratic curve from point `to` takes as a multiple of that
    /// from point `from`, which it follows, where they join smoothly at each peak,
    /// and not at an extreme of the default outline, where a point is of use;
    /// otherwise 0. O(l) for l layers.
    fn ratio(&self, from: usize, to: usize) -> f64 {
        let mut lengths = [0.0; 2];
        for (layer, points) in self.points.iter().enumerate() {
            let joint = points[to];
            let sides = [minus(joint, points[from + 1]), minus(points[to + 1], joint)];
            let level = (0..2).any(|axis| sides[0][axis] + sides[1][axis] == 0.0);
            if level && layer == 0 || dot(sides[0], sides[1]) <= 0.0 {
                return 0.0;
            }
            lengths = from_fn(|at| lengths[at] + dot(sides[at], sides[at]).sqrt());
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
    /// to the unit, and its handles. The work joins `work`. O(l × m log m) for l
    /// layers and m = [`MOST`] curves.
    fn longest(
        &self,
        [first, end]: [usize; 2],
        sampled: usize,
        scale: f64,
        tolerance: f64,
        work: &mut u64,
    ) -> (usize, [f64; 2]) {
        let segments = &self.segments[first..end.min(first + MOST)];
        let most = segments.len();
        // One alone is a cubic curve with its control points at two thirds.
        let mut best = (1, [2.0 / 3.0; 2]);
        // When each curve starts, and when it is at its samples, the first of them
        // taking 1.
        let mut starts = [0.0; MOST + 1];
        let mut times = [0.0; SAMPLES * MOST];
        let mut step = 1.0;
        for (at, segment) in segments.iter().enumerate() {
            step *= if at > 0 { segment.ratio } else { 1.0 };
            starts[at + 1] = starts[at] + step;
            for (part, time) in times[SAMPLES * at..][..SAMPLES].iter_mut().enumerate() {
                *time = starts[at] + step * (part + 1) as f64 / SAMPLES as f64;
            }
        }
        let round = |place: Place| place.map(|value| (value * scale + 0.5).floor() / scale);
        let mut fit = |length: usize| {
            let whole = starts[length];
            // The end is no sample: it is on the curve, but for the grid.
            let count = SAMPLES * length - 1;
            let times = times[..count].iter().map(|time| time / whole);
            let runs = self
                .points
                .iter()
                .zip(&self.samples)
                .map(|(points, samples)| {
                    let samples = &samples[SAMPLES * sampled..][..count];
                    (ends(points, segments[0].from, length), samples)
                });
            *work += COMPARED * (count * self.points.len()) as u64;
            let usual = [starts[1], whole - starts[length - 1]].map(|own| whole / own / 1.5);
            let handles = handles(runs.clone(), times.clone(), usual);
            let mut near = runs.map(|(ends, samples)| {
                let curve = curve(ends, handles).map(round);
                is_near(curve, samples, times.clone(), tolerance)
            });
            (handles.iter().all(|&by| by > 0.0) && near.all(|near| near)).then_some(handles)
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
    /// took the place of several. The work joins `work`. O(p × l) for p points in l
    /// layers, which end up in the order of this.
    pub fn draw(&mut self, verbs: &[Verb], grid: u32, tolerance: f64, work: &mut u64) -> bool {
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
                let (length, handles) = self.longest([at, end], at - start, scale, tolerance, work);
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
        let redrawn = contour.draw(verbs, 0, 0.5, &mut 0);
        (contour, redrawn)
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
        // An arch over an extreme, a corner, a wave of two sharp turns, and a
        // point that others share.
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
