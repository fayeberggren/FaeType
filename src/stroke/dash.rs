//! Dashes: how far a stroke is along its pattern, and the parts of a path's
//! segments that its dashes cover.

use super::line::{Node, Segment};
use super::{MAX_DASH_STEPS, Pen, StrokeStyle, Strokes};

/// A style's dash pattern, and the place a subpath has come to in it. An
/// undashed stroke is one dash without an end.
#[derive(Debug, Default)]
pub(super) struct Dashes {
    /// The pattern's lengths, an even count of them, none for an undashed
    /// stroke.
    lengths: Vec<f64>,
    sum: f64,
    /// How far each length measured, and each place found along one, may be
    /// off.
    errors: [f64; 2],
    /// The length each subpath starts in, by index, and how far along the
    /// subpath that ends.
    start: (usize, f64),
    /// The length the subpath is in, a dash's where even, and how far along
    /// the subpath that ends.
    now: (usize, f64),
    /// How far along the subpath its segments so far go.
    pub at: f64,
    /// Whether the dash under way starts where the subpath does.
    pub leads: bool,
    /// The dash that did, kept for the last one of a closed subpath.
    pub first: Vec<Node>,
    /// The steps the stroke takes along its dashes.
    pub steps: u64,
}

impl Dashes {
    /// Takes the pattern of `style` for a path of `count` commands: none
    /// without dashes, with a negative or non-finite length, or with a zero
    /// sum. The lengths measured stray by a quarter of the pen's tolerance
    /// in all, and a dash's end by 2⁻²⁰ of it more, so that no dash, however
    /// short, is lost. O(d) for d lengths.
    pub fn begin(&mut self, style: &StrokeStyle, pen: &Pen, count: usize) {
        self.steps = 0;
        self.errors = [0.25 / count as f64, 1.0 / (1u32 << 20) as f64].map(|e| e * pen.tolerance);
        self.start = (0, f64::INFINITY);
        self.lengths.clear();
        self.lengths
            .extend(style.dashes.iter().map(|&v| f64::from(v)));
        if self.lengths.len() % 2 == 1 {
            self.lengths.extend_from_within(..);
        }
        let sum: f64 = self.lengths.iter().sum();
        self.sum = sum;
        if sum > 0.0 && sum.is_finite() && self.lengths.iter().all(|&v| v >= 0.0) {
            // NaN, for an offset that is not finite, and the sum itself, to
            // which one may round, start the pattern.
            let offset = f64::from(style.dash_offset).rem_euclid(sum);
            let offset = if offset < sum { offset } else { 0.0 };
            let (mut index, mut end) = (0, self.lengths[0] - offset);
            while end < 0.0 && index + 1 < self.lengths.len() {
                index += 1;
                end += self.lengths[index];
            }
            self.start = (index, end.max(0.0));
        } else {
            self.lengths.clear();
        }
        self.restart();
    }

    /// Starts a subpath. O(1).
    pub fn restart(&mut self) {
        (self.now, self.at) = (self.start, 0.0);
        self.leads = self.on();
        self.first.clear();
    }

    /// Whether the stroke is dashed. O(1).
    pub fn any(&self) -> bool {
        !self.lengths.is_empty()
    }

    /// Whether a dash is under way. O(1).
    pub fn on(&self) -> bool {
        self.now.0.is_multiple_of(2)
    }

    /// Goes on to the pattern's next length. O(1).
    fn next(&mut self) {
        let index = (self.now.0 + 1) % self.lengths.len();
        self.now = (index, self.now.1 + self.lengths[index]);
    }

    /// Whether [`MAX_DASH_STEPS`] holds the steps through the whole patterns
    /// along `length` more. O(1).
    fn fits(&self, length: f64) -> bool {
        let steps = (length / self.sum - 1.0) * self.lengths.len() as f64;
        self.steps as f64 + steps.max(0.0) <= MAX_DASH_STEPS as f64
    }
}

impl Strokes {
    /// Goes on along `segment`, stroking the dashes that end on it, and
    /// returns whether the stroke keeps within its limits. A dash or gap that
    /// ends where the segment does ends with the next one, so that a dash
    /// starts there along the next one. O(p + s + n + k) for p pieces the
    /// segment is measured in, s steps along the dashes, n chords, and k
    /// outline points.
    pub(super) fn dash(&mut self, segment: &Segment, pen: &Pen) -> bool {
        let mut from = 0.0;
        let [error, near] = self.dashes.errors;
        let whole = segment.measure(error, |span, length| {
            self.dashes.steps += 1;
            if !self.dashes.fits(length) {
                return false;
            }
            let mut place = (span[0], 0.0);
            while self.dashes.now.1 < self.dashes.at + length {
                let distance = self.dashes.now.1 - self.dashes.at;
                let steps;
                (place, steps) = segment.after(span, place, distance, near);
                self.dashes.steps += 1 + steps;
                let whole = !self.dashes.on() || self.end_dash(segment, [from, place.0], pen);
                if !whole || self.dashes.steps > MAX_DASH_STEPS {
                    return false;
                }
                from = place.0;
                self.dashes.next();
            }
            self.dashes.at += length;
            true
        });
        whole && (!self.dashes.on() || self.line.follow(segment, [from, 1.0], pen))
    }

    /// Strokes the dash under way, which covers `segment` last, between two
    /// parameters, or not at all where it ends at the start of it; the one
    /// that leads the subpath waits for its end. Returns whether the stroke
    /// keeps within its limits. O(n + k) for n chords and k outline points.
    fn end_dash(&mut self, segment: &Segment, span: [f64; 2], pen: &Pen) -> bool {
        let leads = std::mem::take(&mut self.dashes.leads);
        let [from, to] = span;
        if from == to && self.line.nodes.is_empty() {
            // One of zero length has its caps alone.
            let (p, d) = (segment.point(from), segment.direction(from));
            return self.sides.dot(pen, p, d);
        }
        if from < to && !self.line.follow(segment, span, pen) {
            return false;
        }
        if leads {
            std::mem::swap(&mut self.dashes.first, &mut self.line.nodes);
            return true;
        }
        let whole = self.sides.run(pen, &self.line.nodes, false);
        self.line.nodes.clear();
        whole
    }
}
