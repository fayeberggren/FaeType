//! The pen's two sides along a centre line, as closed polygons whose
//! nonzero winding is the stroke.

use super::line::{Node, Turn};
use super::{Cap, Join, MAX_POINTS, Pen, V, add, cross, dot, normal, scale, sub};

/// The outline so far, and the side of it that is still to be closed.
#[derive(Debug, Default)]
pub(super) struct Sides {
    /// The points of the polygons, and the end of each in them. The last
    /// polygon, still open, holds the pen's right side along the path.
    pub points: Vec<V>,
    pub ends: Vec<usize>,
    /// The left side along the path, which the polygon goes back along.
    left: Vec<V>,
    /// The run of folds each side ends in, if any.
    folds: [Folds; 2],
}

/// A run of chords along whose side the pen runs back, from one cut that
/// crosses the next to another.
#[derive(Debug, Default)]
struct Folds {
    /// Where the side's points hold the crossings, one for each chord.
    from: usize,
    /// The points where those chords start on the side.
    starts: Vec<V>,
}

#[derive(Clone, Copy, PartialEq)]
enum Side {
    Left,
    Right,
}

/// How the stroke is cut across at a node: the points where the chord
/// before it ends and the one after it starts, on the left and on the
/// right, one point where the two meet in it.
#[derive(Clone, Copy)]
struct Cut {
    before: [V; 2],
    after: [V; 2],
}

impl Sides {
    /// Forgets the outline. O(1).
    pub fn clear(&mut self) {
        self.points.clear();
        self.ends.clear();
        self.left.clear();
        self.folds.iter_mut().for_each(|folds| folds.starts.clear());
    }

    fn go(&mut self, side: Side, p: V) {
        match side {
            Side::Left => self.left.push(p),
            Side::Right => self.points.push(p),
        }
    }

    /// The points along a side so far, and its run of folds. O(1).
    fn folding(&mut self, side: Side) -> (&mut Vec<V>, &mut Folds) {
        let [left, right] = &mut self.folds;
        match side {
            Side::Left => (&mut self.left, left),
            Side::Right => (&mut self.points, right),
        }
    }

    /// Closes the polygon. O(1).
    fn end(&mut self) {
        self.ends.push(self.points.len());
    }

    /// Whether the outline keeps within its limit. O(1).
    fn fits(&self) -> bool {
        self.points.len() + self.left.len() <= MAX_POINTS
    }

    /// Follows the pen about `p` between two of its unit directions, at
    /// most half a turn apart: to the right on the left side, to the left on
    /// the right. Its points lie as far out as makes its lines enclose what
    /// the arc does. O(k) for k points.
    fn arc(&mut self, pen: &Pen, side: Side, p: V, [from, to]: [V; 2]) {
        let [cosine, sine] = pen.step;
        let sign = if side == Side::Left { -1.0 } else { 1.0 };
        let mut d = from;
        loop {
            d = add(scale(d, cosine), scale(normal(d), sign * sine));
            // Not past the end, nor a thousandth of a step before it.
            let within = cross(d, to) * sign > 1e-3 * sine;
            if !within {
                return;
            }
            self.go(side, add(p, scale(d, pen.reach)));
        }
    }

    /// Goes around the cap at the end `p` of a stroke whose left normal is
    /// `left` there, from its right to its left side. O(k) for k points.
    fn cap(&mut self, pen: &Pen, p: V, left: V) {
        let right = scale(left, -1.0);
        match pen.cap {
            Cap::Butt => {}
            Cap::Square => {
                // Straight on is a quarter turn right of the left.
                let on = scale(normal(left), -1.0);
                for side in [right, left] {
                    self.go(Side::Right, add(p, scale(add(side, on), pen.half)));
                }
            }
            Cap::Round => self.arc(pen, Side::Right, p, [right, left]),
        }
    }

    /// Strokes the point `p` as a path along `d`: its two caps, which are
    /// nothing for a butt one. Returns whether the outline keeps within its
    /// limit. O(k) for k points.
    pub fn dot(&mut self, pen: &Pen, p: V, d: V) -> bool {
        if pen.cap != Cap::Butt {
            for left in [normal(d), scale(normal(d), -1.0)] {
                self.points.push(sub(p, scale(left, pen.half)));
                self.cap(pen, p, left);
            }
            self.end();
        }
        self.fits()
    }

    /// Strokes the line through `nodes`, at least two, as one polygon, or
    /// as one for each side where it is closed, its last node on its first.
    /// Returns whether the outline keeps within its limit. O(n + k) for n
    /// nodes and k points.
    pub fn run(&mut self, pen: &Pen, nodes: &[Node], closed: bool) -> bool {
        let last = nodes.len() - 1;
        let chord = |i: usize| sub(nodes[i].p, nodes[i - 1].p);
        let joint = Node {
            normals: [nodes[last].normals[0], nodes[0].normals[1]],
            ..nodes[0]
        };
        let (begin, end) = if closed {
            let cut = pen.cut(&joint, chord(last), chord(1));
            (cut, cut)
        } else {
            let begin = pen.across(joint.p, joint.normals[1]);
            self.join(pen, &joint, &begin);
            (begin, pen.across(nodes[last].p, joint.normals[0]))
        };
        let mut start = begin;
        for i in 1..=last {
            let (node, cut) = if i < last {
                (nodes[i], pen.cut(&nodes[i], chord(i), chord(i + 1)))
            } else {
                (joint, end)
            };
            let along = chord(i);
            let back = [0, 1].map(|k| dot(sub(cut.before[k], start.after[k]), along) < 0.0);
            if back != [false; 2] || self.folds.iter().any(|folds| !folds.starts.is_empty()) {
                self.fold([nodes[i - 1].p, nodes[i].p], [&start, &cut], back);
            }
            self.join(pen, &node, &cut);
            if !self.fits() {
                return false;
            }
            start = cut;
        }
        self.unfold(Side::Left);
        self.unfold(Side::Right);
        if closed {
            self.end();
        } else {
            self.cap(pen, nodes[last].p, joint.normals[0]);
        }
        self.points.extend(self.left.drain(..).rev());
        if !closed {
            self.cap(pen, nodes[0].p, scale(joint.normals[1], -1.0));
        }
        self.end();
        self.fits()
    }

    /// Goes on along the chord from `p` to `q`, on each side that runs `back`
    /// from the first cut to the second, where the two cross on the way. The
    /// path sweeps over the triangle of the side and the crossing, which the
    /// chord's own outline winds the wrong way round: going twice round it the
    /// right way counts it once. The triangles of a run share the cuts between
    /// them, so the side goes from crossing to crossing, until
    /// [`Sides::unfold`]. O(1), but for the runs that end.
    #[cold]
    fn fold(&mut self, [p, q]: [V; 2], [from, to]: [&Cut; 2], back: [bool; 2]) {
        for (k, side) in [Side::Left, Side::Right].into_iter().enumerate() {
            let (start, end) = (from.after[k], to.before[k]);
            let crossing = crossing([p, start], [q, end]).filter(|_| back[k]);
            let Some(crossing) = crossing else {
                self.unfold(side);
                continue;
            };
            let (points, folds) = self.folding(side);
            if folds.starts.is_empty() {
                folds.from = points.len();
            } else {
                points.pop();
            }
            points.push(crossing);
            folds.starts.push(start);
        }
    }

    /// Ends the run of folds that a side ends in, if any: from its last point
    /// back along the side, and once more along the crossings. O(n) for n
    /// folds.
    fn unfold(&mut self, side: Side) {
        let (points, folds) = self.folding(side);
        if folds.starts.is_empty() {
            return;
        }
        let end = points[points.len() - 1];
        let crossings = folds.from..folds.from + folds.starts.len();
        points.extend(folds.starts.drain(..).rev());
        points.extend_from_within(crossings);
        points.push(end);
    }

    /// Goes on along both sides through the cut at `node`. O(k) for k
    /// points.
    #[inline(always)]
    fn join(&mut self, pen: &Pen, node: &Node, cut: &Cut) {
        for (k, side) in [Side::Left, Side::Right].into_iter().enumerate() {
            self.go(side, cut.before[k]);
            if cut.before[k] != cut.after[k] {
                self.unfold(side);
                self.turn(pen, side, node);
                self.go(side, cut.after[k]);
            }
        }
    }

    /// Turns on a side from the chord before `node` to the one after it:
    /// around the join on the outer side, and through the path's point on
    /// the inner one. O(k) for k points.
    fn turn(&mut self, pen: &Pen, side: Side, node: &Node) {
        let Node { p, normals, turn } = *node;
        let pivots = turn == Turn::Pivot;
        let sign = if side == Side::Left { 1.0 } else { -1.0 };
        let arc @ [from, to] = normals.map(|n| scale(n, sign));
        if side == inner(normals) {
            self.go(side, p);
            if pivots {
                // The pen sweeps over the wedge between the chords' ends as
                // it turns: once around it.
                self.go(side, add(p, scale(to, pen.half)));
                self.arc(pen, side, p, [to, from]);
                self.go(side, add(p, scale(from, pen.half)));
                self.go(side, p);
            }
        } else if pivots || pen.join == Join::Round {
            self.arc(pen, side, p, arc);
        } else if pen.miters(normals) {
            self.go(side, add(p, pen.meeting(arc)));
        }
    }
}

/// Where the cuts from `p` to `s` and from `q` to `e` cross, if they do.
/// O(1).
fn crossing([p, s]: [V; 2], [q, e]: [V; 2]) -> Option<V> {
    let (u, v, chord) = (sub(s, p), sub(e, q), sub(q, p));
    let [along, back] = [cross(chord, v), cross(chord, u)].map(|far| far / cross(u, v));
    let within = (0.0..=1.0).contains(&along) && (0.0..=1.0).contains(&back);
    within.then(|| add(p, scale(u, along)))
}

/// The side toward which the path turns between two normals. O(1).
fn inner([a, b]: [V; 2]) -> Side {
    if cross(a, b) >= 0.0 {
        Side::Left
    } else {
        Side::Right
    }
}

impl Pen {
    /// Whether a corner between two normals has a miter rather than a
    /// bevel. O(1).
    fn miters(&self, [a, b]: [V; 2]) -> bool {
        // The miter is 2 / |a + b| widths long.
        let both = add(a, b);
        self.join == Join::Miter && dot(both, both) * self.limit * self.limit >= 4.0
    }

    /// Where the sides along two normals meet, from the path's point: not
    /// finite for opposite ones, whose sides do not. O(1).
    fn meeting(&self, [a, b]: [V; 2]) -> V {
        let both = add(a, b);
        scale(both, 2.0 * self.half / dot(both, both))
    }

    /// The cut across the path at `p`, along its normal. O(1).
    fn across(&self, p: V, normal: V) -> Cut {
        let far = scale(normal, self.half);
        let sides = [add(p, far), sub(p, far)];
        Cut {
            before: sides,
            after: sides,
        }
    }

    /// The cut at `node` between two chords. Each ends across the path's own
    /// direction, or at a corner they meet in the point where their sides
    /// cross, if both are long enough to reach it: on both sides of one with
    /// a miter, and on the inner side of any other. O(1).
    #[inline(always)]
    fn cut(&self, node: &Node, before: V, after: V) -> Cut {
        let [a, b] = node.normals;
        let mut cut = self.across(node.p, b);
        if node.turn == Turn::None {
            return cut;
        }
        cut.before = self.across(node.p, a).before;
        let meeting = self.meeting(node.normals);
        // A chord reaches from either end to its middle, on its own sides: one
        // of a curve tighter than the pen leans too far off the path's
        // direction, as its side there runs back.
        let reaches = |chord: V| {
            cross(chord, meeting) > 0.0 && 2.0 * dot(chord, meeting).abs() <= dot(chord, chord)
        };
        if node.turn == Turn::Corner && reaches(before) && reaches(after) {
            let sides = [add(node.p, meeting), sub(node.p, meeting)];
            if self.miters(node.normals) {
                return Cut {
                    before: sides,
                    after: sides,
                };
            }
            let k = usize::from(inner(node.normals) == Side::Right);
            (cut.before[k], cut.after[k]) = (sides[k], sides[k]);
        }
        cut
    }
}
