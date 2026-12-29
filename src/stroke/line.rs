//! The centre line: a subpath as parts, each a straight way or a cubic that
//! turns little enough for its sides to be cubics too.

use super::chord::Chord;
use super::{Feed, V, add, cross, dot, left, scale, sub};

/// How often a curve is halved at most: more where the pen turns about a point, as
/// the line may turn almost on the spot there.
const ROUNDS: [u32; 2] = [8, 16];

/// The share of the tolerance that is left for a curve's sides, tested at a
/// quarter, halfway, and three quarters along it.
const SIDES: f64 = 0.75;

/// A part of the centre line.
#[derive(Clone, Copy, Debug)]
pub(super) struct Part {
    /// Its ends, and the steps from the first by its control points to the last:
    /// those are a + p and e − q. The middle step is held too, as a difference of
    /// points would have no direction left where it is short.
    pub a: V,
    pub e: V,
    pub p: V,
    pub r: V,
    pub q: V,
    /// The directions at its ends.
    pub from: V,
    pub to: V,
    /// How fast it turns there, above 0 to the left: a third of the angle by its
    /// parameter, as p is a third of how fast it goes.
    pub turns: V,
    /// Whether it goes on from the part before within one curve.
    pub smooth: bool,
    pub straight: bool,
}

/// `v` with a length of 1, or `None` if it has none.
pub(super) fn unit(v: V) -> Option<V> {
    let long = dot(v, v).sqrt();
    (long > 0.0).then(|| scale(v, 1.0 / long))
}

/// A third of how fast a cubic turns, by its parameter, where the step `p` leaves
/// its end; `r` is the next one and `q` the last. O(1).
fn turn(p: V, r: V, q: V) -> f64 {
    let (pp, rr) = (dot(p, p), dot(r, r));
    if pp > 0.0 {
        (2.0 / 3.0) * cross(p, r) / pp
    } else if rr > 0.0 {
        cross(r, q) / (6.0 * rr)
    } else {
        0.0
    }
}

impl Part {
    pub fn is_dot(&self) -> bool {
        self.a == self.e
    }

    /// The straight way between two points that differ.
    pub fn line(a: V, e: V) -> Option<Part> {
        let way = sub(e, a);
        let (u, third) = (unit(way)?, scale(way, 1.0 / 3.0));
        Some(Part {
            a,
            e,
            p: third,
            r: third,
            q: third,
            from: u,
            to: u,
            turns: [0.0; 2],
            smooth: false,
            straight: true,
        })
    }

    /// A place without an extent, where the pen looks in one direction.
    pub fn dot(a: V, u: V, smooth: bool) -> Part {
        Part {
            a,
            e: a,
            p: [0.0; 2],
            r: [0.0; 2],
            q: [0.0; 2],
            from: u,
            to: u,
            turns: [0.0; 2],
            smooth,
            straight: false,
        }
    }

    /// How fast it goes at `t`. O(1).
    pub fn speed(&self, t: f64) -> f64 {
        let s = 1.0 - t;
        let step = |i: usize| self.p[i] * (s * s) + self.r[i] * (2.0 * s * t) + self.q[i] * (t * t);
        let step = [step(0), step(1)];
        3.0 * dot(step, step).sqrt()
    }

    /// The parts of it up to `t` and from there. O(1).
    pub fn split(&self, t: f64) -> [Part; 2] {
        let Part { a, e, p, r, q, .. } = *self;
        let rest = 1.0 - t;
        if self.straight {
            let m = add(a, scale(sub(e, a), t));
            return [
                Part {
                    e: m,
                    p: scale(p, t),
                    r: scale(r, t),
                    q: scale(q, t),
                    ..*self
                },
                Part {
                    a: m,
                    p: scale(p, rest),
                    r: scale(r, rest),
                    q: scale(q, rest),
                    smooth: true,
                    ..*self
                },
            ];
        }
        let mix = |a: V, b: V| add(a, scale(sub(b, a), t));
        let (pr, rq) = (mix(p, r), mix(r, q));
        let step = mix(pr, rq);
        let m = add(a, scale(add(add(p, pr), step), t));
        let long = dot(step, step).sqrt();
        let u = if long > 0.0 {
            scale(step, 1.0 / long)
        } else {
            self.to
        };
        // The same where it is cut, by the whole one's parameter.
        let k = turn(step, sub(rq, pr), [0.0; 2]);
        [
            Part {
                e: m,
                p: scale(p, t),
                r: scale(pr, t),
                q: scale(step, t),
                to: u,
                turns: [self.turns[0] * t, k * t],
                ..*self
            },
            Part {
                a: m,
                p: scale(step, rest),
                r: scale(rq, rest),
                q: scale(q, rest),
                from: u,
                turns: [k * rest, self.turns[1] * rest],
                smooth: true,
                ..*self
            },
        ]
    }
}

/// Makes parts of a path's lines and curves.
#[derive(Debug)]
pub(super) struct Line {
    pub at: V,
    /// The straight way that nothing has ended yet.
    chord: Chord,
}

impl Line {
    pub fn new(at: V, chord: Chord) -> Line {
        let mut line = Line { at, chord };
        line.start(at);
        line
    }

    /// Begins a subpath. O(1).
    pub fn start(&mut self, at: V) {
        self.chord.begin(at);
        self.at = at;
    }

    /// Goes straight to `e`. O(1).
    pub fn line(&mut self, e: V, to: &mut Feed) {
        if !self.chord.goes_on(e) {
            self.done(to);
            self.chord.goes_on(e);
        }
        self.at = e;
    }

    /// Goes to `e` in a cubic by way of `b` and `c`. O(p) for the p parts it is
    /// cut into.
    pub fn curve(&mut self, [b, c, e]: [V; 3], to: &mut Feed) {
        let a = self.at;
        self.at = e;
        if self.chord.takes(a, [b, c, e]) {
            return;
        }
        self.done(to);
        if self.chord.takes(a, [b, c, e]) {
            return;
        }
        parted([a, e], [sub(b, a), sub(c, b), sub(e, c)], 0, false, to);
        self.chord.begin(e);
    }

    /// Ends the straight way. O(1).
    pub fn done(&mut self, to: &mut Feed) {
        let [start, end] = self.chord.ends();
        if let Some(part) = Part::line(start, end) {
            to.part(part);
        }
        self.chord.begin(end);
    }
}

/// Halves a cubic until no two of its steps turn by more than 50° and its
/// sides, drawn as cubics of the same directions and turns, lie where they
/// should. It goes from a to e in the steps p, r, and q. O(p) for the p parts it
/// makes.
fn parted([a, e]: [V; 2], [p, r, q]: [V; 3], round: u32, smooth: bool, to: &mut Feed) {
    if to.is_full() {
        return;
    }
    let pen = &to.pen;
    let [pp, rr, qq] = [p, r, q].map(|v| dot(v, v));
    let (pr, rq) = (scale(add(p, r), 0.5), scale(add(r, q), 0.5));
    let step = scale(add(pr, rq), 0.5);
    let wide = |x: f64, xx: f64, yy: f64| x <= 0.0 && xx * yy > 0.0 || x * x < 0.4 * xx * yy;
    let turns = wide(dot(p, r), pp, rr) || wide(dot(r, q), rr, qq);
    let mut halve = turns && round < ROUNDS[1];
    let mut part = Part::dot(a, [0.0; 2], smooth);
    if !halve {
        let [lp, lr, lq] = [pp, rr, qq].map(f64::sqrt);
        let first = |vs: [(V, f64); 3]| {
            vs.into_iter()
                .find(|v| v.1 > 0.0)
                .map(|(v, long)| scale(v, 1.0 / long))
        };
        let (Some(from), Some(to)) = (
            first([(p, lp), (r, lr), (q, lq)]),
            first([(q, lq), (r, lr), (p, lp)]),
        ) else {
            return;
        };
        part = Part {
            a,
            e,
            p,
            r,
            q,
            from,
            to,
            turns: [turn(p, r, q), -turn(q, r, p)],
            smooth,
            straight: false,
        };
        let far = part.sides_stray(pen.half, SIDES * pen.tolerance);
        // Where it is tight the pen turns about a point; if that moves on the
        // way, about several.
        let long = dot(step, step).sqrt();
        let sharp = |turn: f64, long: f64| turn.abs() * pen.half > long;
        let tight = sharp(part.turns[0], lp)
            || sharp(part.turns[1], lq)
            || sharp(turn(step, sub(rq, pr), [0.0; 2]), long);
        let moves = tight && !turns && {
            let (way, c) = (sub(e, a), cross(from, to));
            let on = dot(way, to) / c;
            let half = scale(add(add(p, pr), step), 0.5);
            let about = sub(scale(left(from), on), half);
            c != 0.0 && on.abs() < 2.0 * pen.half && dot(about, step).abs() > pen.tolerance * long
        };
        halve = round < ROUNDS[usize::from(tight)] && (far || moves);
    }
    if halve {
        let m = add(a, scale(add(add(p, pr), step), 0.5));
        let [p, pr, step, rq, q] = [p, pr, step, rq, q].map(|v| scale(v, 0.5));
        parted([a, m], [p, pr, step], round + 1, smooth, to);
        parted([m, e], [step, rq, q], round + 1, true, to);
        return;
    }
    if turns {
        // It turns about in almost one place: the pen goes round there.
        to.part(Part::dot(a, part.from, smooth));
        if let Some(line) = Part::line(a, e) {
            to.part(Part {
                smooth: true,
                ..line
            });
        }
        to.part(Part::dot(e, part.to, true));
        return;
    }
    to.part(part);
}

impl Part {
    /// Whether its sides, `half` off, lie more than `most` from where they
    /// should a quarter in from either end or halfway along. O(1).
    fn sides_stray(&self, half: f64, most: f64) -> bool {
        let Part {
            p,
            r,
            q,
            from,
            to,
            turns,
            ..
        } = *self;
        let (b, c) = (scale(from, -turns[0]), scale(to, turns[1]));
        let strays = |way: V, off: V| {
            let long = dot(way, way).sqrt();
            half * (dot(off, left(way)) - long).abs() > most * long
        };
        let mid_way = add(add(scale(p, 0.25), scale(r, 0.5)), scale(q, 0.25));
        let mid_off = add(
            scale(add(left(from), left(to)), 0.5),
            scale(add(b, c), 0.375),
        );
        if strays(mid_way, mid_off) {
            return true;
        }
        let ends = [(from, to, b, c, p, q), (to, from, c, b, q, p)];
        ends.iter().any(|&(u, w, b, c, p, q)| {
            let way = add(add(scale(p, 0.5625), scale(r, 0.375)), scale(q, 0.0625));
            let normal = add(scale(left(u), 0.84375), scale(left(w), 0.15625));
            let off = add(normal, add(scale(b, 0.421875), scale(c, 0.140625)));
            strays(way, off)
        })
    }
}
