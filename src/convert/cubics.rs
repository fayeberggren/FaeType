//! Contours as charstrings draw them: turned round, with cubic curves alone, and
//! from where that takes the fewest bytes.

use std::array::from_fn;

use super::charstrings::size;
use super::shape::Verb;

type Place = [f64; 2];

fn minus(a: Place, b: Place) -> Place {
    from_fn(|axis| a[axis] - b[axis])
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
}

/// A contour of an outline, and as it is drawn anew.
#[derive(Debug, Default)]
pub struct Contour {
    /// Its points at the peak of each of the glyph's regions.
    pub points: Vec<Vec<Place>>,
    segments: Vec<Segment>,
    pub verbs: Vec<Verb>,
    pub drawn: Vec<Vec<Place>>,
}

impl Contour {
    /// Draws the contour of `verbs` and the points with cubic curves for its
    /// quadratic ones, each with its control points at two thirds. It is turned
    /// round, ends where it starts, and starts after the line that takes the most
    /// bytes on a grid of 2^`grid` to the unit. O(p × l) for p points in l layers,
    /// which end up in the order of this.
    pub fn draw(&mut self, verbs: &[Verb], grid: u32) {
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
            self.segments.push(Segment { verb, from: end });
            end += verb.points();
        }
        let scale = f64::from(1u32 << grid);
        let bytes = |segment: &(usize, &Segment)| {
            let points = &self.points[0][segment.1.from..];
            let step = minus(points[1], points[0]).map(|by| (by * scale) as i32);
            let steps = step.iter().filter(|by| **by != 0);
            steps.map(|by| size(*by, grid)).sum::<u32>()
        };
        let all = self.segments.iter().enumerate();
        let lines = all.filter(|(_, segment)| segment.verb == Verb::Line);
        let first = match lines.max_by_key(bytes) {
            Some((line, _)) => (line + 1) % self.segments.len(),
            None => 0,
        };
        let Some(&Segment { from: turn, .. }) = self.segments.get(first) else {
            return;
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
        for &Segment { verb, from } in &self.segments {
            let quadratic = verb == Verb::Quad;
            self.verbs.push(if quadratic { Verb::Cubic } else { verb });
            for (points, drawn) in self.points.iter().zip(&mut self.drawn) {
                let own = &points[from..][..=verb.points()];
                if quadratic {
                    let toward = |end: Place| mix(end, own[1], 2.0 / 3.0);
                    drawn.extend([toward(own[0]), toward(own[2]), own[2]]);
                } else {
                    drawn.extend_from_slice(&own[1..]);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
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

    fn near(a: Place, b: Place, by: f64) -> bool {
        (0..2).all(|axis| (a[axis] - b[axis]).abs() <= by)
    }

    /// The first contour of `shape` as it is drawn anew.
    fn draw(shape: &Shape) -> Contour {
        let mut contour = Contour::default();
        let (verbs, range) = shape.contours().next().unwrap();
        shape.read(range, &mut contour.points, &mut 0).unwrap();
        shape.rise(&mut contour.points, &mut 0);
        contour.draw(verbs, 0);
        contour
    }

    #[test]
    fn a_quadratic_curve_alone_is_a_cubic_one() {
        let made = draw(&shape(
            &[Verb::Quad, Verb::Line],
            vec![vec![[0.0, 0.0], [30.0, 60.0], [90.0, 0.0], [0.0, 0.0]]],
        ));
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
