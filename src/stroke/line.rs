//! The centre line of a stroke: a path's segments, whole or in part, as
//! chords.

use super::{MAX_VERTICES, Pen, V, add, cross, direction, dot, length, normal, scale, sub};

/// A line or curve of a path, p₀ + a t + b t² + c t³.
#[derive(Clone, Copy, Debug)]
pub(super) struct Segment {
    power: [V; 4],
    pub end: V,
    /// The unit directions in which it leaves its start and arrives at its
    /// end.
    directions: [V; 2],
}

impl Segment {
    /// The line from `p` to `q`, `None` for one without a length. O(1).
    pub fn line(p: V, q: V) -> Option<Segment> {
        let along = sub(q, p);
        let d = direction(along)?;
        Some(Segment {
            power: [p, along, [0.0; 2], [0.0; 2]],
            end: q,
            directions: [d; 2],
        })
    }

    /// The quadratic from `p` by `c` to `q`, as a cubic. O(1).
    pub fn quadratic(p: V, c: V, q: V) -> Option<Segment> {
        let third = |end: V| add(end, scale(sub(c, end), 2.0 / 3.0));
        Segment::cubic([p, third(p), third(q), q])
    }

    /// The cubic of four control points, `None` where they are one. It
    /// leaves its start toward the first that lies elsewhere, and arrives
    /// at its end from the last that does. O(1).
    pub fn cubic(points: [V; 4]) -> Option<Segment> {
        let [p, c, d, q] = points;
        let toward = points.into_iter().find(|&other| other != p)?;
        let from = points.into_iter().rev().find(|&other| other != q)?;
        let bend = add(sub(p, scale(c, 2.0)), d);
        Some(Segment {
            power: [
                p,
                scale(sub(c, p), 3.0),
                scale(bend, 3.0),
                sub(sub(q, p), scale(sub(d, c), 3.0)),
            ],
            end: q,
            directions: [direction(sub(toward, p))?, direction(sub(q, from))?],
        })
    }

    /// Whether it runs straight at one speed. O(1).
    fn is_line(&self) -> bool {
        self.power[2..] == [[0.0; 2]; 2]
    }

    /// Its point at `t`. O(1).
    pub fn point(&self, t: f64) -> V {
        let [p, a, b, c] = self.power;
        if t == 1.0 {
            return self.end;
        }
        std::array::from_fn(|i| ((c[i] * t + b[i]) * t + a[i]) * t + p[i])
    }

    /// Its derivative at `t`. O(1).
    fn speed(&self, t: f64) -> V {
        let [_, a, b, c] = self.power;
        std::array::from_fn(|i| (3.0 * c[i] * t + 2.0 * b[i]) * t + a[i])
    }

    /// Its second derivative at `t`. O(1).
    fn bend(&self, t: f64) -> V {
        let [_, _, b, c] = self.power;
        std::array::from_fn(|i| 6.0 * c[i] * t + 2.0 * b[i])
    }

    /// Its unit direction at `t`: at a cusp, where its derivative vanishes,
    /// the one in which it leaves, along the second one. O(1).
    pub fn direction(&self, t: f64) -> V {
        let [leaves, arrives] = self.directions;
        if t == 0.0 {
            return leaves;
        }
        if t == 1.0 {
            return arrives;
        }
        direction(self.speed(t))
            .or_else(|| direction(self.bend(t)))
            .unwrap_or(leaves)
    }

    /// Its place at `t`. O(1).
    fn place(&self, t: f64) -> Place {
        Place {
            t,
            p: self.point(t),
            d: self.direction(t),
        }
    }

    /// Its length over `span` by the 3-point Gauss–Legendre rule, exact
    /// where the speed is a polynomial of degree 5 or less. O(1).
    fn rule(&self, [from, to]: [f64; 2]) -> f64 {
        // √(3/5): the outer nodes on [−1, 1], weighted 5/9 to the middle's
        // 8/9.
        const NODE: f64 = 0.774_596_669_241_483_4;
        let (middle, half) = ((from + to) * 0.5, (to - from) * 0.5);
        let at = |node: f64| length(self.speed(middle + half * node));
        half / 9.0 * (5.0 * (at(-NODE) + at(NODE)) + 8.0 * at(0.0))
    }

    /// Measures it: hands on the spans it is cut into, in order, each with
    /// its length by a rule that holds for any part of it, within `error` in
    /// all, while `out` returns true, and returns whether it always did. It
    /// is halved, and so is a half again while the rule on it and the sum on
    /// its own halves differ by more than its share of `error`, each half
    /// taking half of that, at most [`HALVINGS`] times in all. O(1).
    pub fn measure(&self, error: f64, mut out: impl FnMut([f64; 2], f64) -> bool) -> bool {
        let span = [0.0, 1.0];
        if self.is_line() {
            return out(span, length(self.power[1]));
        }
        let mut left = HALVINGS;
        self.halve(span, self.rule(span), error, &mut left, &mut out)
    }

    /// [`Segment::measure`] of a span the rule finds `whole` long, with
    /// `left` halvings to go. O(h) for the h it takes.
    fn halve(
        &self,
        [from, to]: [f64; 2],
        whole: f64,
        error: f64,
        left: &mut u32,
        out: &mut impl FnMut([f64; 2], f64) -> bool,
    ) -> bool {
        let middle = (from + to) * 0.5;
        let halves = [[from, middle], [middle, to]];
        let lengths = halves.map(|half| self.rule(half));
        let sum = lengths[0] + lengths[1];
        // Where the curve turns back in it, the rules may agree by chance.
        let back = || dot(self.direction(from), self.direction(to)) < 0.0 && sum > error;
        let done = *left == 0 || ((sum - whole).abs() <= error && !back());
        *left -= u32::from(!done);
        halves.into_iter().zip(lengths).all(|(half, length)| {
            if done {
                out(half, length)
            } else {
                self.halve(half, length, error * 0.5, left, out)
            }
        })
    }

    /// The parameter as far as `distance` from the start of a span that
    /// [`Segment::measure`] handed on, within `error`, from one before it, each
    /// with its distance, and the steps it takes there: by Newton's method,
    /// halving the range that holds it where a step would leave it. O(1).
    pub fn after(
        &self,
        [from, mut high]: [f64; 2],
        (mut t, mut along): (f64, f64),
        distance: f64,
        error: f64,
    ) -> ((f64, f64), u64) {
        let (mut low, mut steps) = (t, 0);
        // Halving alone takes 64 steps to a parameter's precision.
        while (along - distance).abs() > error && steps < 64 {
            let off = along - distance;
            *(if off < 0.0 { &mut low } else { &mut high }) = t;
            t -= off / length(self.speed(t));
            if !(t > low && t < high) {
                t = (low + high) * 0.5;
            }
            along = self.rule([from, t]);
            steps += 1;
        }
        ((t, along), steps)
    }
}

/// The most times one curve is halved to measure it, which bounds its work:
/// needle-sharp parabolas, where the speed nearly vanishes as the curve turns
/// back, take up to 80.
const HALVINGS: u32 = 128;

/// A place on a segment: its parameter, point, and unit direction.
#[derive(Clone, Copy)]
struct Place {
    t: f64,
    p: V,
    d: V,
}

impl Pen {
    /// Whether the pen's end on the inner side of a chord, in the middle of
    /// it, lies farther along or back than the tolerance from where a line
    /// between the pen's own places at both ends leaves it. Where the curve
    /// is tighter than the pen, that end runs back, and what the pen sweeps
    /// there ends where its places cross, not at a side. O(1).
    fn strays(&self, [a, middle, b]: [Place; 3]) -> bool {
        let side = self.half.copysign(cross(a.d, b.d));
        let end = |at: Place| add(at.p, scale(normal(at.d), side));
        let chord = sub(b.p, a.p);
        let square = dot(chord, chord);
        let part = dot(sub(middle.p, a.p), chord) / square;
        let between = add(end(a), scale(sub(end(b), end(a)), part));
        let off = dot(sub(end(middle), between), chord);
        off * off > self.tolerance * self.tolerance * square
    }
}

/// How a flattened path goes on at one of its points.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Turn {
    /// Along a curve, or not at all.
    None,
    /// Within a curve, by more than one of the pen's own lines may.
    Pivot,
    /// From one segment to the next.
    Corner,
}

/// A point of a flattened path, where one chord ends and the next starts.
#[derive(Clone, Copy, Debug)]
pub(super) struct Node {
    pub p: V,
    /// The unit normals, to the left, of the path as it arrives and as it
    /// leaves; without a turn, as it leaves alone, longer by what the pen's
    /// sides lie out.
    pub normals: [V; 2],
    pub turn: Turn,
}

/// The centre line of a subpath or dash, flattened.
#[derive(Debug, Default)]
pub(super) struct Line {
    pub nodes: Vec<Node>,
    /// The vertices its stroke has flattened so far, but for the ends that
    /// dashes add.
    pub vertices: usize,
}

/// The most times a piece of a curve is halved.
const DEPTH: u32 = 6;

impl Line {
    /// Goes on along `segment` between two parameters, and returns whether
    /// the stroke keeps within [`MAX_VERTICES`]. O(n) for n chords.
    ///
    /// Its chords follow the curve, and the pen's sides along it, within
    /// the tolerance. A side lies half the width h off the curve and turns
    /// with it, so n equal steps leave its chords (M + h θ²) / (8 n²) away,
    /// for M the most the second derivative can be and θ the turn, taken
    /// from the directions at both ends and in the middle.
    pub fn follow(&mut self, segment: &Segment, [from, to]: [f64; 2], pen: &Pen) -> bool {
        let mut start = segment.place(from);
        let end = segment.place(to);
        let extent = to - from;
        let mut pieces = 1.0;
        if !segment.is_line() {
            let bend = length(segment.bend(from)).max(length(segment.bend(to)));
            let middle = segment.direction((from + to) * 0.5);
            let (u, v) = (sub(middle, start.d), sub(end.d, middle));
            let turn = 2.0 * (dot(u, u) + dot(v, v));
            pieces = ((bend * extent * extent + pen.half * turn) / (8.0 * pen.tolerance))
                .sqrt()
                .ceil()
                .max(1.0);
        }
        let fits = self.vertices as f64 + pieces <= MAX_VERTICES as f64;
        if !fits {
            return false;
        }
        let corner = |at: Place| Node {
            p: at.p,
            normals: [normal(at.d); 2],
            turn: Turn::Corner,
        };
        if let Some(last) = self.nodes.last_mut() {
            last.normals[1] = normal(start.d);
        } else {
            self.vertices += usize::from(from == 0.0);
            self.nodes.push(corner(start));
        }
        let first = self.nodes.len();
        if !segment.is_line() {
            for k in 1..pieces as u32 {
                let next = segment.place(from + f64::from(k) * (extent / pieces));
                self.chords(segment, [start, next], pen, DEPTH);
                start = next;
            }
            self.chords(segment, [start, end], pen, DEPTH);
            // The path's own end stands for the last chord's.
            self.nodes.pop_if(|last| last.turn == Turn::None);
        }
        self.nodes.push(corner(end));
        self.vertices += self.nodes.len() - first - usize::from(to < 1.0);
        self.vertices <= MAX_VERTICES
    }

    /// Adds the chord of a curve between two of its places, or those of its
    /// halves, at most `depth` times, while it turns by more than one of the
    /// pen's own lines may, or the pen's end strays from the chord's. What a
    /// chord still turns by after that, it turns by at its end. O(n) for n
    /// chords.
    fn chords(&mut self, curve: &Segment, [a, b]: [Place; 2], pen: &Pen, depth: u32) {
        let chord = sub(b.p, a.p);
        let square = dot(chord, chord);
        // For a turn φ along a length l, a side lies (2 l tan(φ/2) + h φ²) / 8
        // off the curve's in the middle, and two thirds of that once its ends
        // lie as far out as below.
        let cosine = dot(a.d, b.d);
        let turned = 2.0 * (1.0 - cosine);
        let rest = 12.0 * pen.tolerance - pen.half * turned;
        let turns = cosine < pen.step[0] || 2.0 * square * turned > rest * rest * (1.0 + cosine);
        // The pen's end runs half as far back as the chord goes on, or more.
        let back = 2.0 * pen.half * cross(a.d, b.d);
        if depth > 0 && (turns || back * back > square) {
            let middle = curve.place((a.t + b.t) * 0.5);
            if turns || pen.strays([a, middle, b]) {
                self.chords(curve, [a, middle], pen, depth - 1);
                self.chords(curve, [middle, b], pen, depth - 1);
                return;
            }
        }
        if turns {
            self.nodes.push(Node {
                p: b.p,
                normals: [normal(a.d), normal(b.d)],
                turn: Turn::Pivot,
            });
            return;
        }
        // The chords enclose what the curve does, and so do the pen's sides,
        // once each end lies a 24th of the second difference farther out for
        // each chord it ends. Only across the curve: along it, near a needle's
        // tip, a chord would run back, and its outline wind the wrong way.
        let extent = b.t - a.t;
        let out = |at: Place| {
            let side = normal(at.d);
            scale(side, dot(curve.bend(at.t), side) * extent * extent / 24.0)
        };
        let longer = 1.0 + turned / 24.0;
        if let Some(from) = self.nodes.last_mut()
            && from.turn == Turn::None
        {
            from.p = sub(from.p, out(a));
            from.normals[1] = scale(from.normals[1], longer);
        }
        self.nodes.push(Node {
            p: sub(b.p, out(b)),
            normals: [scale(normal(b.d), longer); 2],
            turn: Turn::None,
        });
    }
}
