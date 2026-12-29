//! Dashes: a style's pattern laid along the parts of a subpath.

use super::line::Part;
use super::outline::{Out, Outline};
use super::{Pen, StrokeStyle};

/// A style's pattern, and where in it a stroke is.
#[derive(Debug)]
pub(super) struct Dashes<'a> {
    /// Lengths of dashes and gaps in turn, twice over if their count is odd; none
    /// for a stroke without dashes.
    lengths: &'a [f32],
    /// How many lengths the pattern has, and how long it is.
    count: usize,
    sum: f64,
    /// The length in which each subpath starts, and what is left of it there; and
    /// the same for now.
    start: (usize, f64),
    now: (usize, f64),
    /// Whether the subpath started with the dash under way.
    leads: bool,
    /// How far off a length may be.
    error: f64,
    /// The steps the stroke has taken along its dashes.
    pub steps: u64,
}

impl<'a> Dashes<'a> {
    /// Takes the pattern of `style`: none without dashes, with a negative or
    /// non-finite length, or where they sum to 0. O(d) for d lengths.
    pub fn new(style: &'a StrokeStyle, pen: &Pen) -> Dashes<'a> {
        let lengths = &style.dashes[..];
        let count = lengths.len() << (lengths.len() % 2);
        let mut dashes = Dashes {
            lengths,
            count,
            sum: (0..count)
                .map(|i| f64::from(lengths[i % lengths.len()]))
                .sum(),
            start: (0, 0.0),
            now: (0, 0.0),
            leads: true,
            error: pen.tolerance / 16.0,
            steps: 0,
        };
        let sum = dashes.sum;
        if !(sum > 0.0 && sum.is_finite() && lengths.iter().all(|&v| v >= 0.0)) {
            dashes.lengths = &[];
            return dashes;
        }
        // NaN, for an offset that is not finite, and the sum itself, to which
        // one may round, start the pattern.
        let offset = f64::from(style.dash_offset).rem_euclid(sum);
        let offset = if offset < sum { offset } else { 0.0 };
        let (mut index, mut left) = (0, dashes.length(0) - offset);
        while left < 0.0 && index + 1 < count {
            index += 1;
            left += dashes.length(index);
        }
        dashes.start = (index, left.max(0.0));
        dashes.begin();
        dashes
    }

    fn length(&self, index: usize) -> f64 {
        f64::from(self.lengths[index % self.lengths.len()])
    }

    /// Whether the stroke is dashed. O(1).
    pub fn any(&self) -> bool {
        !self.lengths.is_empty()
    }

    /// Begins a subpath. O(1).
    pub fn begin(&mut self) {
        self.now = self.start;
        self.leads = self.is_dash();
    }

    /// Whether it is within a dash, as it always is without a pattern. O(1).
    pub fn is_dash(&self) -> bool {
        self.now.0.is_multiple_of(2)
    }

    /// Whether the subpath has been one dash so far. O(1).
    pub fn leads(&self) -> bool {
        self.leads
    }

    /// Adds the next part's dashes. A dash or a gap that ends where a part does
    /// ends with the next one, so that a dash starts there along that. Once its
    /// steps and curves are more than `left`, it adds no more. O(d) for d dashes.
    pub fn part(
        &mut self,
        mut part: Part,
        pen: &Pen,
        outline: &mut Outline,
        out: &mut Out,
        left: u64,
    ) {
        let mut length = part.length(self.error);
        // None is begun whose dashes would not fit.
        let steps = (length / self.sum - 1.0).max(0.0) * self.count as f64;
        if steps > left as f64 {
            self.steps = self.steps.saturating_add(left).saturating_add(1);
            return;
        }
        let most = (self.steps + out.count as u64).saturating_add(left);
        while length > self.now.1 && self.steps + out.count as u64 <= most && !out.is_full {
            self.steps += 1;
            let (index, left) = self.now;
            let t = part.after(left, length, self.error);
            let [before, after] = part.split(t);
            if self.is_dash() {
                if t > 0.0 {
                    outline.add(before, pen, out);
                } else if !outline.is_open() {
                    outline.add(Part::dot(after.a, after.from, false), pen, out);
                }
                outline.end(self.leads, pen, out);
            }
            self.leads = false;
            part = after;
            length -= left;
            let index = (index + 1) % self.count;
            self.now = (index, self.length(index));
        }
        self.now.1 -= length;
        if self.is_dash() {
            outline.add(part, pen, out);
        }
    }
}

impl Part {
    /// Its length, to within about `error`. O(1).
    pub(super) fn length(&self, error: f64) -> f64 {
        if self.straight {
            return self.straight_length();
        }
        self.measure([0.0, 1.0], self.sum([0.0, 1.0]), error, 6)
    }

    /// The length of a straight one.
    fn straight_length(&self) -> f64 {
        let way = super::sub(self.e, self.a);
        super::dot(way, way).sqrt()
    }

    /// The length between two parameters by five points of Gauss's, which is
    /// `whole` in one go, halved until that changes little. O(2ʳ) for r `rounds`.
    fn measure(&self, [from, to]: [f64; 2], whole: f64, error: f64, rounds: u32) -> f64 {
        let middle = 0.5 * (from + to);
        let halves = [[from, middle], [middle, to]].map(|span| (span, self.sum(span)));
        let sum = halves[0].1 + halves[1].1;
        // Halved, it is some thousand times nearer.
        if rounds == 0 || (sum - whole).abs() <= 64.0 * error {
            return sum;
        }
        halves
            .map(|(span, half)| self.measure(span, half, 0.5 * error, rounds - 1))
            .iter()
            .sum()
    }

    /// The length between two parameters by five points of Gauss's. O(1).
    fn sum(&self, [from, to]: [f64; 2]) -> f64 {
        const AT: [(f64, f64); 2] = [
            (0.538_469_310_105_683_1, 0.478_628_670_499_366_47),
            (0.906_179_845_938_664, 0.236_926_885_056_189_08),
        ];
        let (middle, half) = (0.5 * (from + to), 0.5 * (to - from));
        let sides = AT.map(|(x, share)| {
            share * (self.speed(middle - half * x) + self.speed(middle + half * x))
        });
        half * (0.568_888_888_888_888_9 * self.speed(middle) + sides[0] + sides[1])
    }

    /// Where it has gone `far` of its `length`, to within about `error`. O(1).
    pub(super) fn after(&self, far: f64, length: f64, error: f64) -> f64 {
        let mut t = (far / length).clamp(0.0, 1.0);
        if self.straight || t == 0.0 {
            return t;
        }
        // Newton's method on its length, kept between what is known to be too
        // little and too much.
        let (mut low, mut high) = (0.0, 1.0);
        for _ in 0..12 {
            let off = self.measure([0.0, t], self.sum([0.0, t]), error, 6) - far;
            if off.abs() <= error {
                break;
            }
            if off > 0.0 {
                high = t
            } else {
                low = t
            }
            let next = t - off / self.speed(t);
            t = if next > low && next < high {
                next
            } else {
                0.5 * (low + high)
            };
        }
        t
    }
}
