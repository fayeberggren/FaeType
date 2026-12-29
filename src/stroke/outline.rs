//! The outline of a run of parts: a curve beside each on either side, a wedge
//! at each corner, a cap at each end. All of it winds one way.

use super::line::Part;
use super::{Cap, Join, Pen, V, add, cross, dot, left, scale, sub};
use crate::raster::edges::cut::{Around, HALVINGS};
use crate::raster::edges::trace::Trace;

/// Where outlines go: under a transform, each curve with the number of its
/// part ([`Trace::cubic`]).
pub(super) struct Out<'a> {
    pub trace: &'a mut Trace,
    pub m: [f64; 6],
    /// How many curves went there.
    pub count: usize,
    /// Where the outline has to be right, if the path may reach past it.
    pub around: Option<Around>,
    /// The most curves that may stay in `trace`.
    pub max_curves: usize,
    /// How many curves stayed in `trace`.
    pub kept: usize,
    /// Least and greatest x and y of the ends of kept curves when cutting.
    pub corners: [[f32; 2]; 2],
    /// Whether those that are left pass the room's bytes, and no more come.
    pub is_full: bool,
}

impl Out<'_> {
    #[inline(always)]
    fn at(&self, [x, y]: V) -> V {
        let [a, b, c, d, e, f] = self.m;
        [a * x + c * y + e, b * x + d * y + f]
    }

    /// Adds the curve from a to e, whose control points are a + p and e − q.
    #[inline(always)]
    fn cubic(&mut self, a: V, p: V, q: V, e: V, number: u32) {
        self.count += 1;
        let part = number % 32000 + 1;
        let points = [a, add(a, p), sub(e, q), e].map(|v| self.at(v));
        if let Some(around) = self.around {
            self.cut(around, points, false, part);
        } else if self.take() {
            self.trace
                .cubic(points.map(|v| [v[0] as f32, v[1] as f32]), part);
        }
    }

    #[inline(always)]
    fn line(&mut self, a: V, e: V, number: u32) {
        self.count += 1;
        let part = number % 32000 + 1;
        let [a, e] = [a, e].map(|v| self.at(v));
        if let Some(around) = self.around {
            self.cut(around, [a, a, e, e], true, part);
        } else if self.take() {
            self.trace
                .line([a[0] as f32, a[1] as f32], [e[0] as f32, e[1] as f32], part);
        }
    }

    /// Counts a kept curve and tells whether there is room for it. O(1).
    #[inline(always)]
    fn take(&mut self) -> bool {
        if self.kept < self.max_curves {
            self.kept += 1;
            return true;
        }
        self.is_full = true;
        false
    }

    /// Cuts a curve to `around`, dropping what lies above or below while keeping
    /// the ends of what stays for the extent. O(h) for h halvings.
    #[cold]
    fn cut(&mut self, around: Around, points: [V; 4], straight: bool, part: u32) {
        if self.is_full {
            return;
        }
        let halvings = around.pieces(&points, HALVINGS, &mut |piece, sides| {
            if self.is_full || sides & 3 != 0 {
                return;
            }
            if !self.take() {
                return;
            }
            if sides != 0 || straight {
                self.trace.line(piece[0], piece[3], part);
            } else {
                self.trace.cubic(piece, part);
            }
            for axis in 0..2 {
                self.corners[0][axis] = self.corners[0][axis].min(piece[3][axis]);
                self.corners[1][axis] = self.corners[1][axis].max(piece[3][axis]);
            }
        });
        self.count += halvings as usize;
    }

    /// The arc around c from c + v to c + w, a quarter turn at most, that goes to
    /// the left where `turn` is 1, to the right where it is -1.
    fn arc(&mut self, c: V, v: V, w: V, turn: f64, number: u32) {
        // The tangent of half its angle, and with that of a quarter of it.
        let half = cross(v, w).abs() / (dot(v, v) + dot(v, w));
        let long = turn * (4.0 / 3.0) * half / (1.0 + (1.0 + half * half).sqrt());
        self.cubic(
            add(c, v),
            scale(left(v), long),
            scale(left(w), long),
            add(c, w),
            number,
        );
    }

    /// The outline of an end at c, from the left of the direction `u` around to
    /// its right.
    fn cap(&mut self, c: V, u: V, pen: &Pen, number: u32) {
        let (v, m) = (scale(left(u), pen.half), scale(u, pen.half));
        let (from, to) = (add(c, v), sub(c, v));
        match pen.cap {
            Cap::Butt => self.line(from, to, number),
            Cap::Round => {
                // Of a quarter circle: 4/3 (√2 − 1).
                const LONG: f64 = 0.552_284_749_830_793_4;
                let (v, along, on) = (scale(v, LONG), scale(m, LONG), add(c, m));
                self.cubic(from, along, scale(v, -1.0), on, number);
                self.cubic(on, scale(v, -1.0), scale(along, -1.0), to, number);
            }
            Cap::Square => {
                let (first, second) = (add(from, m), add(to, m));
                self.line(from, first, number);
                self.line(first, second, number);
                self.line(second, to, number);
            }
        }
    }

    /// What a corner between two parts adds on its outer side, up to its point c
    /// on the inner one unless that is cut: a wedge.
    fn corner(&mut self, one: &Placed, two: &Placed, corner: Corner, pen: &Pen) {
        if corner == Corner::None {
            return;
        }
        let (c, u, w) = (one.part.e, one.part.to, two.part.from);
        let turn = if cross(u, w) >= 0.0 { 1.0 } else { -1.0 };
        // Its outer ends, in the direction in which the outline runs.
        let ends = [u, w].map(|u| scale(left(u), -turn * pen.half));
        let [from, to] = if turn < 0.0 { ends } else { [ends[1], ends[0]] };
        let number = if corner == Corner::Cut {
            two.number
        } else {
            // Each half belongs to the part that ends there.
            let numbers = [one.number, two.number];
            let [first, second] = if turn > 0.0 {
                numbers
            } else {
                [numbers[1], numbers[0]]
            };
            self.line(sub(c, to), c, first);
            self.line(c, sub(c, from), second);
            one.wedge
        };
        let cosine = 1.0 + dot(u, w);
        match if two.part.smooth {
            Join::Round
        } else {
            pen.join
        } {
            Join::Round if cosine > 1.0 => self.arc(c, from, to, -1.0, number),
            Join::Round => {
                let way = sub(u, w);
                let m = scale(way, pen.half / dot(way, way).sqrt());
                self.arc(c, from, m, -1.0, number);
                self.arc(c, m, to, -1.0, number);
            }
            Join::Miter if cosine >= (2.0 / (pen.limit * pen.limit)).max(1e-6) => {
                let m = add(c, scale(add(from, to), 1.0 / cosine));
                self.line(add(c, from), m, number);
                self.line(m, add(c, to), number);
            }
            _ => self.line(add(c, from), add(c, to), number),
        }
    }
}

/// A curve beside a part, in the direction in which the line goes: from a to e,
/// its control points a + p and e − q.
#[derive(Clone, Copy, Debug)]
struct Side {
    a: V,
    p: V,
    q: V,
    e: V,
}

impl Side {
    fn middle(&self) -> V {
        sub(sub(sub(self.e, self.a), self.p), self.q)
    }

    /// A third of the way it goes at `t`.
    fn step(&self, t: f64) -> V {
        let s = 1.0 - t;
        let on = add(scale(self.p, s * s), scale(self.middle(), 2.0 * s * t));
        add(on, scale(self.q, t * t))
    }

    /// The point `t` on from its start.
    fn after(&self, t: f64) -> V {
        let s = 1.0 - t;
        let on = add(
            scale(self.p, t * (1.0 + s + s * s)),
            scale(self.q, t * t * t),
        );
        add(
            self.a,
            add(on, scale(self.middle(), t * t * (1.0 + 2.0 * s))),
        )
    }

    /// The point `t` back from its end.
    fn before(&self, t: f64) -> V {
        let [p, q] = [self.q, self.p].map(|v| scale(v, -1.0));
        Side {
            a: self.e,
            p,
            q,
            e: self.a,
        }
        .after(t)
    }
}

/// Where the end of one curve crosses the start of another: how far back on the
/// one, how far on in the other, and the point, to within `near`. O(1).
fn crossing(one: &Side, two: &Side, near: f64) -> Option<(f64, f64, V)> {
    // Newton's method, from where they would cross as lines.
    let (mut s, mut t) = (0.0f64, 0.0f64);
    for _ in 0..5 {
        let (a, b) = (one.before(s), two.after(t));
        let d = sub(b, a);
        if dot(d, d) <= near * near && s > 0.0 {
            let within = s < 0.98 && t > 0.0 && t < 0.98;
            return within.then(|| (s, t, scale(add(a, b), 0.5)));
        }
        let (u, w) = (scale(one.step(1.0 - s), 3.0), scale(two.step(t), 3.0));
        let det = cross(u, w);
        s -= cross(d, w) / det;
        t += cross(d, u) / det;
        // Or neither is a number.
        if !(s > -0.5 && s < 1.5 && t > -0.5 && t < 1.5) {
            return None;
        }
    }
    None
}

/// A part of a run with what lies beside it, drawn once the corners at both its
/// ends are known.
#[derive(Clone, Copy, Debug)]
struct Placed {
    part: Part,
    /// The curve on its left and the one on its right.
    sides: [Side; 2],
    /// Where each of them starts and ends, and how much of it is cut off there, as
    /// a share of it.
    points: [[V; 2]; 2],
    cuts: [[f64; 2]; 2],
    /// The point within the pen's reach that it turns about, if there is one; and
    /// the one that the part before turned about, if this one goes on from there.
    about: Option<V>,
    before: Option<V>,
    /// Whether the part after goes on from this one's.
    goes_on: bool,
    /// Its number, that of the wedge at the corner after it, and those of the caps
    /// where a run starts or ends with it.
    number: u32,
    wedge: u32,
    caps: [u32; 2],
}

/// What a corner between two parts does to them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Corner {
    /// Nothing: their sides go on into one another.
    None,
    /// Their inner sides end where they cross.
    Cut,
    Open,
}

impl Placed {
    fn of(part: Part, h: f64) -> Placed {
        let (v, w) = (scale(left(part.from), h), scale(left(part.to), h));
        // They lead as the line does, longer or shorter by as much as it turns.
        let b = scale(part.from, -h * part.turns[0]);
        let c = scale(part.to, -h * part.turns[1]);
        let sides = [
            Side {
                a: add(part.a, v),
                p: add(part.p, b),
                q: add(part.q, c),
                e: add(part.e, w),
            },
            Side {
                a: sub(part.a, v),
                p: sub(part.p, b),
                q: sub(part.q, c),
                e: sub(part.e, w),
            },
        ];
        Placed {
            part,
            sides,
            points: sides.map(|side| [side.a, side.e]),
            cuts: [[0.0; 2]; 2],
            about: part.about(h),
            before: None,
            goes_on: false,
            number: 0,
            wedge: 0,
            caps: [0; 2],
        }
    }

    /// Settles the corner to `two`, the part after it. O(1).
    fn meet(&mut self, two: &mut Placed, pen: &Pen) -> Corner {
        let (u, w) = (self.part.to, two.part.from);
        let (sine, cosine) = (cross(u, w), 1.0 + dot(u, w));
        // What hardly turns has no corner: the next one's sides start where these
        // end.
        if u == w || cosine > 1.0 && sine.abs() <= pen.even && !two.part.is_dot() {
            for (one, two) in self.points.iter().zip(&mut two.points) {
                two[0] = one[1];
            }
            if self.about.is_some() && two.about.is_some() && self.turn() == two.turn() {
                (two.before, self.goes_on) = (self.about, true);
            }
            return Corner::None;
        }
        // The end of each has to lie within the other, or it looks out behind it.
        let far = pen.half * sine.abs();
        let short = |part: &Part, u: V| dot(sub(part.e, part.a), u) < far;
        let folds = self.about.is_some() || two.about.is_some();
        if folds || cosine < 0.01 || short(&self.part, u) || short(&two.part, w) {
            return Corner::Open;
        }
        let k = usize::from(sine < 0.0);
        let found = if self.part.straight && two.part.straight {
            let [long, wide] =
                [&self.part, &two.part].map(|part| dot(sub(part.e, part.a), part.to));
            let normal = add(left(u), left(w));
            let on = if k == 0 { pen.half } else { -pen.half } / cosine;
            let far = far / cosine;
            Some((far / long, far / wide, add(self.part.e, scale(normal, on))))
        } else {
            crossing(&self.sides[k], &two.sides[k], pen.near)
        };
        // What is left of each has to go on forwards.
        match found {
            Some((s, t, point)) if s + self.cuts[k][0] < 1.0 && t + two.cuts[k][1] < 1.0 => {
                (self.cuts[k][1], self.points[k][1]) = (s, point);
                (two.cuts[k][0], two.points[k][0]) = (t, point);
                Corner::Cut
            }
            _ => Corner::Open,
        }
    }

    /// Adds it with a cap at its start. O(1).
    fn start(&self, pen: &Pen, out: &mut Out) {
        out.cap(self.part.a, scale(self.part.from, -1.0), pen, self.caps[0]);
        self.draw(out);
    }

    /// Whether it turns to the left.
    fn turn(&self) -> bool {
        cross(self.part.from, self.part.to) > 0.0
    }

    /// Adds the curves beside it: the left one, and the right one the other way
    /// round. O(1).
    fn draw(&self, out: &mut Out) {
        let Placed {
            part,
            sides,
            points,
            cuts,
            about,
            number,
            ..
        } = self;
        if part.is_dot() {
            return;
        }
        for (k, side) in sides.iter().enumerate() {
            let [a, e] = points[k];
            // One that the pen draws backwards, as it turns about a point, is
            // turned round.
            let back = about.is_some() && (k == 0) == self.turn();
            let forth = (k == 0) != back;
            if part.straight {
                if forth {
                    out.line(a, e, *number)
                } else {
                    out.line(e, a, *number)
                }
                continue;
            }
            let (mut p, mut q) = (side.p, side.q);
            let [s, t] = cuts[k];
            if s + t > 0.0 {
                let long = 1.0 - s - t;
                (p, q) = (scale(side.step(s), long), scale(side.step(1.0 - t), long));
            }
            if forth {
                out.cubic(a, p, q, e, *number);
            } else {
                out.cubic(e, scale(q, -1.0), scale(p, -1.0), a, *number);
            }
            if let Some(about) = *about
                && back
            {
                self.fold(k, [a, e], about, out);
            }
        }
    }

    /// Goes with the side `k` over the point that it turns about, and twice, as
    /// the side itself was turned round. From one such point it goes straight to
    /// the next, since both lie on the pen between the two. O(1).
    fn fold(&self, k: usize, [a, e]: [V; 2], about: V, out: &mut Out) {
        for number in [self.number, self.number + 2] {
            let mut line = |a, e| {
                if k == 0 {
                    out.line(a, e, number)
                } else {
                    out.line(e, a, number)
                }
            };
            line(self.before.unwrap_or(a), about);
            if !self.goes_on {
                line(about, e);
            }
        }
    }
}

impl Part {
    /// The point that a pen turns about which reaches `h` to either side, if it
    /// reaches that far. O(1).
    fn about(&self, h: f64) -> Option<V> {
        let c = cross(self.from, self.to);
        if self.straight || c == 0.0 {
            return None;
        }
        let way = sub(self.e, self.a);
        let (s, t) = (dot(way, self.to) / c, dot(way, self.from) / c);
        (s.abs() < h && t.abs() < h).then(|| add(self.a, scale(left(self.from), s)))
    }
}

/// How the parts of a run are numbered, so that two of them may lie over one
/// another only where their numbers are more than one apart.
///
/// Parts have one number as long as the ways that they and their sides go stay
/// within an eighth of a turn of one direction, and each corner between them is
/// cut: seen along that direction their sides are graphs then, one above the
/// other. The next number is for what goes within an eighth of a turn of another
/// direction, a quarter from the first at most, so that both together still are.
/// A wedge or a cap lies ahead of the part that ends there, so it is one off from
/// it; but where the corner isn't cut, what the parts have in common there isn't
/// drawn, and all of them are two apart.
#[derive(Debug, Default)]
struct Numbers {
    way: V,
    now: u32,
    first: bool,
    /// Whether the part before stands alone, since it folds.
    alone: bool,
}

impl Numbers {
    /// Begins a run whose cap at its start has the number `cap`. O(1).
    fn begin(&mut self, cap: u32) {
        *self = Numbers {
            way: [0.0; 2],
            now: cap + 1,
            first: true,
            alone: false,
        };
    }

    /// Numbers the next part, whose sides go on from the last one's or are cut to
    /// them if `clean`. O(1).
    fn number(&mut self, placed: &mut Placed, clean: bool, h: f64) {
        // More than an eighth of a turn by no more than rounding.
        const EIGHTH: f64 = 1.0001;
        let part = &placed.part;
        let [left, right] = [0, 1].map(|i| placed.sides[i].middle());
        let ways = [part.from, left, right, part.to];
        let ways = if part.straight { &ways[..1] } else { &ways[..] };
        let within = |u: V| {
            ways.iter()
                .all(|&w| cross(u, w).abs() <= EIGHTH * dot(u, w))
        };
        let good = !part.is_dot()
            && placed.about.is_none()
            && h * part.turns[0].abs() < dot(part.p, part.from)
            && h * part.turns[1].abs() < dot(part.q, part.to);
        if !(clean && good && !self.alone && within(self.way)) {
            // What goes on from it mostly goes on in its last direction. One that
            // turns by more than an eighth has its own in the middle.
            let ways = [part.to, add(part.from, part.to)];
            let way = ways.into_iter().find(|&way| good && within(way));
            let goes = way.is_some();
            let way = way.unwrap_or(part.to);
            let next = clean && goes && !self.alone && dot(self.way, way) >= -1e-4;
            self.now += match (next, self.first) {
                (true, _) => 1,
                (false, false) => 4,
                // One off from the cap before it, or two.
                (false, true) => u32::from(!goes),
            };
            (self.way, self.alone) = (way, !goes);
        }
        self.first = false;
        let now = self.now;
        placed.number = now;
        // Nothing of it lies behind its ends unless it folds, and the lines over
        // the points that it turns about then have the next number but one.
        (placed.caps, placed.wedge) = if self.alone {
            ([now - 2, now + 4], now + 4)
        } else {
            ([now - 1, now + 1], now + 2)
        };
        self.now = placed.wedge - 2;
    }
}

/// The runs of a subpath as their parts come.
#[derive(Debug, Default)]
pub(super) struct Outline {
    /// The number after all that were given; 0 is for what meets nothing.
    next: u32,
    numbers: Numbers,
    /// The first part of the run under way and its last, if it has more than one,
    /// neither drawn as yet.
    first: Option<Placed>,
    last: Option<Placed>,
    /// The first part of the run that the subpath started with, which its last run
    /// may go on into.
    lead: Option<Placed>,
}

impl Outline {
    /// Whether a run is under way. O(1).
    pub fn is_open(&self) -> bool {
        self.first.is_some()
    }

    /// Goes on with the run under way, or begins one. O(1).
    pub fn add(&mut self, mut part: Part, pen: &Pen, out: &mut Out) {
        if part.is_dot() && part.from != part.to {
            // Rounding left nothing of it but that the pen turns there.
            self.add(Part::dot(part.a, part.from, part.smooth), pen, out);
            part = Part::dot(part.a, part.to, true);
        }
        let mut two = Placed::of(part, pen.half);
        let Some(one) = self.last.as_mut().or(self.first.as_mut()) else {
            self.numbers.begin(self.next + 1);
            self.numbers.number(&mut two, false, pen.half);
            self.first = Some(two);
            return;
        };
        let corner = one.meet(&mut two, pen);
        self.numbers
            .number(&mut two, corner != Corner::Open, pen.half);
        out.corner(one, &two, corner, pen);
        if let Some(last) = &self.last {
            last.draw(out);
        }
        self.last = Some(two);
    }

    /// Ends the run under way. The one that `leads` the subpath gets its cap at
    /// its start in [`Outline::done`]. One without an extent is nothing but its
    /// caps, and nothing where those are butt. O(1).
    pub fn end(&mut self, leads: bool, pen: &Pen, out: &mut Out) {
        let Some(first) = self.first.take() else {
            return;
        };
        let last = self.last.take();
        if last.is_none() && first.part.is_dot() && pen.cap == Cap::Butt {
            return;
        }
        let end = last.as_ref().unwrap_or(&first);
        out.cap(end.part.e, end.part.to, pen, end.caps[1]);
        self.next = end.wedge + 1;
        if let Some(last) = &last {
            last.draw(out);
        }
        if leads {
            self.lead = Some(first);
        } else {
            first.start(pen, out);
        }
    }

    /// Ends the subpath, and with it the run under way, which is its first if that
    /// `leads`. Where it is `closed`, one goes on into the first. O(1).
    pub fn done(&mut self, closed: bool, leads: bool, pen: &Pen, out: &mut Out) {
        match (self.first.take(), self.last.take(), self.lead.take()) {
            (Some(mut first), mut last, Some(mut lead)) if closed => {
                self.join(last.as_mut().unwrap_or(&mut first), &mut lead, pen, out);
                if let Some(last) = &last {
                    last.draw(out);
                }
                first.start(pen, out);
                lead.draw(out);
            }
            (Some(mut first), Some(mut last), None) if closed && leads => {
                self.join(&mut last, &mut first, pen, out);
                last.draw(out);
                first.draw(out);
            }
            (first, last, lead) => {
                (self.first, self.last) = (first, last);
                self.end(false, pen, out);
                if let Some(lead) = lead {
                    lead.start(pen, out);
                }
            }
        }
    }

    /// Ends a run with `last`, which goes on into `first`. O(1).
    fn join(&mut self, last: &mut Placed, first: &mut Placed, pen: &Pen, out: &mut Out) {
        let corner = last.meet(first, pen);
        out.corner(last, first, corner, pen);
        self.next = last.wedge + 1;
    }
}
