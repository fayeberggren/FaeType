//! Straight ways in place of many short parts that hardly leave them, as in a
//! map's coastlines.

use super::{Pen, V, add, cross, dot, left, scale, sub};

/// Directions between two, less than half a turn apart: `lo` is the farthest to
/// the right, `hi` the farthest to the left.
#[derive(Clone, Copy, Debug, Default)]
struct Cone {
    lo: V,
    hi: V,
}

impl Cone {
    fn of(u: V) -> Cone {
        Cone { lo: u, hi: u }
    }

    /// The least that holds `u` too.
    fn with(self, u: V) -> Cone {
        let Cone { lo, hi } = self;
        Cone {
            lo: if cross(u, lo) > 0.0 { u } else { lo },
            hi: if cross(hi, u) > 0.0 { u } else { hi },
        }
    }

    /// What this one and another hold both.
    fn cut(self, other: Cone) -> Cone {
        Cone {
            lo: if cross(self.lo, other.lo) > 0.0 {
                other.lo
            } else {
                self.lo
            },
            hi: if cross(other.hi, self.hi) > 0.0 {
                other.hi
            } else {
                self.hi
            },
        }
    }

    fn holds(&self, v: V) -> bool {
        cross(self.lo, v) >= 0.0 && cross(v, self.hi) >= 0.0 && dot(self.lo, v) > 0.0
    }
}

/// A line narrower than this many times the tolerance gives so little light that
/// it may lie [`FAR`] times as far off as another.
const NARROW: f64 = 2.0;
const FAR: f64 = 8.0;

/// How many times the tolerance a corner of the line's end may move.
const TILT: f64 = 4.0;

/// A straight way in place of what goes from `start` to `end`.
///
/// It gives as much light as that but for the tolerance times its length, as a
/// line covers its width times its length: so a narrow one may wind more than a
/// wide one. No point lies farther from it than `off`, and no end's corner moves
/// farther than [`TILT`] tolerances, which it does by h · sin φ where the
/// direction there is φ off.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Chord {
    start: V,
    end: V,
    /// How long what it stands for is, 0 for nothing yet.
    gone: f64,
    /// Every way from `start` within these passes all points near enough, once
    /// one lies more than `off` from there.
    points: Cone,
    far: bool,
    /// The directions of what it stands for, if they matter.
    ways: Cone,
    /// How far off points may lie; how much longer than it what it stands for may
    /// be; and the least cosine between a direction of that and its own, -1 for
    /// any.
    off: f64,
    longer: f64,
    cosine: f64,
}

impl Chord {
    /// What a pen allows. Dashes are laid along the line's own length, so with
    /// them only what is straight is taken together.
    pub fn new(pen: &Pen, dashed: bool) -> Chord {
        let (width, tolerance) = (2.0 * pen.half, pen.tolerance);
        let (off, longer) = if dashed {
            (0.0, 1.0)
        } else if width <= NARROW * tolerance {
            (FAR * tolerance, 1.0 + tolerance / width)
        } else {
            (tolerance, 1.0 + tolerance / width)
        };
        let sine = TILT * tolerance / pen.half;
        let cosine = if sine < 1.0 {
            (1.0 - sine * sine).sqrt()
        } else {
            -1.0
        };
        Chord {
            off,
            longer,
            cosine,
            ..Chord::default()
        }
    }

    pub fn begin(&mut self, at: V) {
        (self.start, self.end, self.gone, self.far) = (at, at, 0.0, false);
    }

    pub fn ends(&self) -> [V; 2] {
        [self.start, self.end]
    }

    /// Goes on straight to `e`, if one way still does for all. O(1).
    pub fn goes_on(&mut self, e: V) -> bool {
        let step = sub(e, self.end);
        self.goes(e, dot(step, step).sqrt())
    }

    /// Goes on in a cubic from `a`, which the way has come to, if one still does
    /// for all. O(1).
    pub fn takes(&mut self, a: V, [b, c, e]: [V; 3]) -> bool {
        let long = |a: V, b: V| {
            let step = sub(b, a);
            dot(step, step).sqrt()
        };
        let steps = [long(a, b), long(b, c), long(c, e)];
        let sum = steps[0] + steps[1] + steps[2];
        // Most curves turn too much by themselves.
        if sum > self.longer * long(a, e) {
            return false;
        }
        let before = *self;
        if self.goes(b, steps[0]) && self.goes(c, steps[1]) && self.goes(e, steps[2]) {
            return true;
        }
        *self = before;
        false
    }

    /// Goes on to `q`, `step` from its end. O(1).
    #[inline(always)]
    fn goes(&mut self, q: V, step: f64) -> bool {
        if step == 0.0 {
            return true;
        }
        let way = sub(q, self.start);
        let long = dot(way, way).sqrt();
        let first = self.gone == 0.0;
        let gone = self.gone + step;
        if !first && gone > self.longer * long {
            return false;
        }
        if self.cosine > 0.0 {
            let u = scale(sub(q, self.end), 1.0 / step);
            let ways = if first {
                Cone::of(u)
            } else {
                self.ways.with(u)
            };
            let least = self.cosine * long;
            if !first && (dot(ways.lo, way) < least || dot(ways.hi, way) < least) {
                return false;
            }
            self.ways = ways;
        }
        if long > self.off {
            if self.far && !self.points.holds(way) {
                return false;
            }
            let side = scale(left(way), self.off / long);
            let points = Cone {
                lo: sub(way, side),
                hi: add(way, side),
            };
            self.points = if self.far {
                self.points.cut(points)
            } else {
                points
            };
            self.far = true;
        }
        (self.end, self.gone) = (q, gone);
        true
    }
}
