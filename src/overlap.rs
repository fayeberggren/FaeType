//! What closed polygons fill together, as lines that enclose it once
//! (`docs/design.md`, Overlapping contours).
//!
//! Accumulation is exact where the winding number takes only 0 and one
//! sign. The union makes that hold: it finds the winding on both sides of
//! every line, keeps the lines with the filled side on one side alone, and
//! cuts a line where that changes.
//!
//! **Chains.** A contour goes down and up in turn, so it falls into *chains*,
//! runs of edges none of which goes the other way; a level edge goes with
//! those before it. Chains start and end in twos, where the contour turns. A
//! line sweeps down over the outline and holds the chains it crosses in
//! order, each with the winding left of it (Bentley and Ottmann). Chains
//! change places where they cross, and only neighbours cross next, so a
//! chain is looked at against a new neighbour alone, as far down as the two
//! go on.
//!
//! **Clean outlines.** Most outlines are their own union, which a simpler
//! sweep tells for less (`Chains::are_clean`), so it comes first.
//!
//! **Strips.** Points have whole coordinates, so between two whole heights
//! nothing begins or ends. In the strip below a height the chains are
//! ordered by where they cross its middle, then by number. Everything
//! happens at whole heights, and the windings left there follow from each
//! other, so the result's lines add up to a whole winding in every row: a
//! line that is cut moves by up to half a unit, but no row is left open.
//!
//! **Order.** Which of two edges lies left is the sign of a sum of
//! products of whole numbers, never a comparison of rounded positions: edges
//! on one line stay in the order of their numbers from strip to strip.
//!
//! **Level edges** bound no strip. The result has those within a chain, and
//! of the others where the filled area ends some and some not: they add no
//! area.
//!
//! **Lanes.** The chains in order are a list. A search goes along it from
//! the left, and raises every so many chains it passes onto a lane above, on
//! which later ones overtake; and as many of those onto the next. An outline
//! of a letter has no lane.

use crate::flatten::Polygons;
use crate::raster::{FillRule, MAX_EXTENT};
use chains::{Chains, NONE, Turn};
use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

mod chains;
mod sweep;

pub use sweep::Sweep;

type P = [i32; 2];

/// The pairs of edges that one look at two neighbours compares at most.
/// Without it, a chain of many edges would be looked at to its end for each
/// neighbour.
const REACH: u64 = 32;

/// The chains of the list or of a lane that a search passes for each that
/// it raises.
const SPAN: usize = 16;

/// The work past which a [`Union`] gives its memory back, about 200 kB: ten
/// times what a CJK letter takes.
const KEPT: u64 = 1 << 12;

/// What the union of an outline's contours is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Answer {
    /// The outline itself: its windings are 0 and one of ±1. Where it is not
    /// plain that they are, the answer may be lines all the same.
    #[default]
    Clean,
    /// The lines of [`Union::outline`].
    Lines,
    /// Not found within the limit.
    TooDear,
}

const LEFT: usize = 0;
const RIGHT: usize = 1;

/// The neighbours on a lane of a chain that is not there.
const OFF: [u32; 2] = [u32::MAX; 2];

/// A chain in the sweep.
#[derive(Clone, Copy, Debug, Default)]
struct Chain {
    /// The edge that the sweep is on, or one above it, its upper end first.
    edge: [P; 2],
    /// Among the points, its lower end, and the last of the chain.
    at: u32,
    last: u32,
    beside: [u32; 2],
    /// The winding left of it.
    winding: i32,
    /// The last chain right of it that it was looked at against, and the
    /// height at which it is to be compared with that.
    seen: u32,
    due: i32,
    /// The next of the chains touched, a ring through [`NONE`], or
    /// [`UNTOUCHED`].
    touched: u32,
    /// Of what is not written yet, the first point but one, and instead of
    /// the one above it a point of [`Union::cuts`], or 0.
    rest: u32,
    cut: u32,
    /// What crossing it from left to right adds to the winding: 1 where the
    /// contour falls, −1 where it rises.
    step: i16,
    /// What that adds to the winding of the result, or [`NEW`].
    weight: i16,
}

const UNTOUCHED: u32 = u32::MAX;

/// The weight of a chain that has none yet.
const NEW: i16 = 2;

/// No event, below all others.
const LAST: u64 = u64::MAX;

/// Finds unions, with the memory it reuses.
#[derive(Debug, Default)]
pub struct Union {
    /// The lines of the last [`Answer::Lines`]: polylines, open, whose signed
    /// areas add up to what the polygons fill once. A point may repeat.
    pub outline: Polygons,
    /// The polygons' own.
    whole: Chains,
    /// The first is [`NONE`].
    chains: Vec<Chain>,
    /// Where chains were cut. The first is none.
    cuts: Vec<P>,
    /// By [`key`]: chains that are due.
    meetings: BinaryHeap<Reverse<u64>>,
    /// The neighbours of each chain, lane above lane.
    lanes: Vec<Vec<[u32; 2]>>,
    /// Every chain whose winding does not follow from the one left of it.
    loose: Vec<u32>,
    /// Chains being put in order.
    run: Vec<u32>,
    work: u64,
}

/// A number that grows with the height `y`, then with `rest`. O(1).
#[inline(always)]
fn key(y: i32, rest: u32) -> u64 {
    u64::from(y as u32 ^ 1 << 31) << 32 | u64::from(rest)
}

/// The height of a [`key`]. O(1).
#[inline(always)]
fn height(key: u64) -> i32 {
    (key >> 32) as i32 ^ i32::MIN
}

impl Union {
    /// What `polygons` fill under `rule`, each ending in its first point,
    /// without a line longer than [`MAX_EXTENT`]
    /// ([`cut`](crate::raster::cut)), of fewer than 2³⁰ points together;
    /// and the work it took to find out, which stops soon after it passes
    /// `limit`, and does not start where the points alone pass it. A unit is
    /// a point, a chain that a search passes, a pair of edges that a look at
    /// two neighbours compares, a chain put in order, or a winding changed.
    ///
    /// O((n + x) log n) for n points and x crossings of the lines through
    /// them, k lines that cross at one place counting as k. O(n + x) memory,
    /// and as much again for the chains of each lane, at most one for each
    /// power of 16 up to n; given back after an outline that takes much more
    /// of it than a letter.
    pub fn lines(&mut self, polygons: &Polygons, rule: FillRule, limit: u64) -> (Answer, u64) {
        if self.outline.points.capacity() as u64 > KEPT {
            self.outline = Polygons::default();
        }
        self.outline.clear();
        self.work = polygons.points.len() as u64;
        if self.work > limit {
            return (Answer::TooDear, 0);
        }
        self.whole.lay(polygons);
        let answer = if self.whole.are_clean() {
            Answer::Clean
        } else if self.sweep(rule, limit) {
            Answer::Lines
        } else {
            Answer::TooDear
        };
        let work = self.work;
        if work > KEPT {
            *self = Union {
                outline: std::mem::take(&mut self.outline),
                ..Union::default()
            };
        }
        (answer, work)
    }

    /// Readies all chains to be swept. O(c) for c chains.
    fn begin(&mut self) {
        let points = &self.whole.points;
        self.chains.clear();
        // Right of all others.
        self.chains.push(Chain {
            edge: [[i32::MAX; 2]; 2],
            ..Chain::default()
        });
        self.chains
            .extend(self.whole.chains[1..].iter().map(|c| Chain {
                edge: [points[c.top as usize], points[c.top as usize + 1]],
                at: c.top + 1,
                last: c.last,
                touched: UNTOUCHED,
                rest: c.top + 1,
                step: c.step as i16,
                weight: NEW,
                ..Chain::default()
            }));
        self.cuts.clear();
        self.cuts.push([0; 2]);
        self.meetings.clear();
        self.lanes.clear();
        self.loose.clear();
    }

    /// Takes the events from the top down, and what follows from them; false
    /// past `limit`. O(as for [`Union::lines`]).
    fn sweep(&mut self, rule: FillRule, limit: u64) -> bool {
        self.begin();
        let mut events = 0;
        loop {
            let mut event = self.event(events);
            let meeting = self.meetings.peek().map_or(LAST, |meeting| meeting.0);
            let first = event.min(meeting);
            if first == LAST {
                break;
            }
            if self.work > limit {
                return false;
            }
            let y = height(first);
            while event < key(y, (Turn::Start as u32) << 30) {
                match self.whole.turn(event) {
                    (_, Turn::On, [a, b]) => self.go_on(a, b),
                    (.., [a, b]) => self.end(a, b),
                }
                events += 1;
                event = self.event(events);
            }
            if height(meeting) == y {
                self.meet(y);
            }
            if event != LAST && height(event) == y {
                // Chains go in between others that are in order.
                let mut chain = self.chains[NONE as usize].touched;
                while chain != NONE {
                    self.compare(chain, y);
                    chain = self.chains[chain as usize].touched;
                }
                while event != LAST && height(event) == y {
                    let (.., [a, b]) = self.whole.turn(event);
                    self.start(a, b, y);
                    events += 1;
                    event = self.event(events);
                }
            }
            if !self.loose.is_empty() {
                self.settle(y);
            }
            loop {
                let chain = self.chains[NONE as usize].touched;
                if chain == NONE {
                    break;
                }
                let c = &mut self.chains[chain as usize];
                let after = std::mem::replace(&mut c.touched, UNTOUCHED);
                let (old, new) = (c.weight, weight(rule, c.winding, c.step));
                if old != new && old != NEW {
                    self.split(chain, y);
                }
                self.chains[chain as usize].weight = new;
                self.chains[NONE as usize].touched = after;
                self.look(chain, y);
            }
        }
        for chain in 1..self.chains.len() as u32 {
            self.write(chain, self.chains[chain as usize].last + 1, None);
        }
        true
    }

    /// The event number `at`, or none. O(1).
    #[inline(always)]
    fn event(&self, at: usize) -> u64 {
        self.whole.events.get(at).copied().unwrap_or(LAST)
    }

    /// Has a chain weighed at this height, and looked at against the one
    /// right of it. O(1).
    #[inline(always)]
    fn touch(&mut self, chain: u32) {
        if self.chains[chain as usize].touched == UNTOUCHED {
            let first = std::mem::replace(&mut self.chains[NONE as usize].touched, chain);
            self.chains[chain as usize].touched = first;
        }
    }

    /// Makes `left` and `right` neighbours. O(1).
    #[inline(always)]
    fn link(&mut self, left: u32, right: u32) {
        self.chains[left as usize].beside[RIGHT] = right;
        self.chains[right as usize].beside[LEFT] = left;
    }

    /// Takes `chain` out from between its neighbours, and gives them. O(1).
    #[inline(always)]
    fn leave(&mut self, chain: u32) -> [u32; 2] {
        let [left, right] = std::mem::take(&mut self.chains[chain as usize].beside);
        self.link(left, right);
        [left, right]
    }

    /// Has the chain `b` go on where `a` ends. O(1) amortised.
    #[inline(never)]
    fn go_on(&mut self, a: u32, b: u32) {
        let Chain {
            beside: [left, right],
            winding,
            ..
        } = self.chains[a as usize];
        self.link(left, b);
        self.link(b, right);
        self.chains[a as usize].beside = [NONE; 2];
        self.chains[b as usize].winding = winding;
        self.touch(left);
        self.touch(b);
        // `a` may have been loose.
        self.loosen(b);
        self.lower(a);
    }

    /// Takes out two chains that end at one point. O(1), amortised over the
    /// searches that raised them.
    #[inline(never)]
    fn end(&mut self, a: u32, b: u32) {
        // Where they are neighbours, the one's is the other until that goes.
        let gaps = [self.leave(a), self.leave(b)];
        for [left, right] in gaps {
            if left != b {
                self.touch(left);
            }
            self.loosen(right);
        }
        self.lower(a);
        self.lower(b);
    }

    /// Puts in two chains that start at one point. As [`Union::find`].
    #[inline(never)]
    fn start(&mut self, mut a: u32, mut b: u32, y: i32) {
        self.fall(a, y);
        self.fall(b, y);
        if !self.before(a, b, y) {
            (a, b) = (b, a);
        }
        let left = self.find(a, y);
        let right = self.chains[left as usize].beside[RIGHT];
        // Most often nothing lies between the two.
        if self.before(b, right, y) {
            self.enter([a, b], left);
        } else {
            self.enter([a], left);
            let left = self.find(b, y);
            let after = self.enter([b], left);
            self.loosen(right);
            self.loosen(after);
        }
    }

    /// Puts `chains` in right of `left`, and gives what then lies right of
    /// them. O(c) for c chains.
    #[inline(always)]
    fn enter(&mut self, chains: impl IntoIterator<Item = u32>, left: u32) -> u32 {
        self.touch(left);
        let l = &self.chains[left as usize];
        let right = l.beside[RIGHT];
        let mut winding = l.winding.wrapping_add(l.step.into());
        let mut last = left;
        for chain in chains {
            self.link(last, chain);
            self.touch(chain);
            let c = &mut self.chains[chain as usize];
            c.winding = winding;
            winding = winding.wrapping_add(c.step.into());
            last = chain;
        }
        self.link(last, right);
        right
    }

    /// The chain left of where `chain` belongs. O(log i) after i chains,
    /// amortised over the chains and the crossings: what passes more on a
    /// lane raises some.
    #[inline(always)]
    fn find(&mut self, chain: u32, y: i32) -> u32 {
        let mut left = NONE;
        for lane in (0..self.lanes.len()).rev() {
            left = self.overtake(lane, chain, left, y);
        }
        self.pass(None, chain, left, y)
    }

    /// [`Union::pass`] on a lane.
    #[cold]
    #[inline(never)]
    fn overtake(&mut self, lane: usize, chain: u32, left: u32, y: i32) -> u32 {
        self.pass(Some(lane), chain, left, y)
    }

    /// The last chain from `left` on that comes before `chain`, on a lane or
    /// in the list. O(p) for p chains that it passes.
    #[inline(always)]
    fn pass(&mut self, lane: Option<usize>, chain: u32, mut left: u32, y: i32) -> u32 {
        let (mut raised, mut passed) = (left, 0);
        loop {
            let right = match lane {
                Some(lane) => self.lanes[lane][left as usize][RIGHT],
                None => self.chains[left as usize].beside[RIGHT],
            };
            self.fall(right, y);
            if self.before(chain, right, y) {
                self.work += passed as u64;
                return left;
            }
            left = right;
            passed += 1;
            if passed % SPAN == 0 {
                self.raise(lane.map_or(0, |lane| lane + 1), raised, left);
                raised = left;
            }
        }
    }

    /// Puts `chain` on a lane right of `left`. O(1), and O(n) for n chains
    /// where the lane is new.
    #[cold]
    #[inline(never)]
    fn raise(&mut self, lane: usize, left: u32, chain: u32) {
        if self.lanes.len() == lane {
            let mut lane = vec![OFF; self.chains.len()];
            lane[NONE as usize] = [NONE; 2];
            self.lanes.push(lane);
        }
        let lane = &mut self.lanes[lane];
        let right = std::mem::replace(&mut lane[left as usize][RIGHT], chain);
        lane[chain as usize] = [left, right];
        lane[right as usize][LEFT] = chain;
    }

    /// Takes `chain` off all lanes. O(l) for the l it is on.
    #[inline(always)]
    fn lower(&mut self, chain: u32) {
        for lane in &mut self.lanes {
            let [left, right] = std::mem::replace(&mut lane[chain as usize], OFF);
            if [left, right] == OFF {
                break;
            }
            lane[left as usize][RIGHT] = right;
            lane[right as usize][LEFT] = left;
        }
    }

    /// Goes on to the edge of `chain` below the height `y`. O(1) amortised
    /// for each edge it passes.
    #[inline(always)]
    fn fall(&mut self, chain: u32, y: i32) {
        let c = &mut self.chains[chain as usize];
        while c.edge[1][1] <= y && c.at != c.last {
            c.at += 1;
            c.edge = [c.edge[1], self.whole.points[c.at as usize]];
        }
    }

    /// Whether `a` comes before `b` in the strip below the height `y`, to
    /// whose edges there both have gone on. O(1).
    #[inline(always)]
    fn before(&self, a: u32, b: u32, y: i32) -> bool {
        let [p, q] = [a, b].map(|chain| &self.chains[chain as usize].edge);
        apart(p, q) || leads(p, q, y, a < b)
    }

    /// [`Union::before`] as an order. O(1).
    #[inline(always)]
    fn order(&self, a: u32, b: u32, y: i32) -> Ordering {
        if a == b {
            Ordering::Equal
        } else if self.before(a, b, y) {
            Ordering::Less
        } else {
            Ordering::Greater
        }
    }

    /// The winding left of `chain` that follows from the chain left of it,
    /// if it has another. O(1).
    #[inline(always)]
    fn stray(&self, chain: u32) -> Option<i32> {
        let c = &self.chains[chain as usize];
        let left = &self.chains[c.beside[LEFT] as usize];
        let follows = left.winding.wrapping_add(left.step.into());
        // One that has ended has no neighbours. No other is alone: contours
        // close, so they cross each strip an even number of times.
        (chain != NONE && c.beside != [NONE; 2] && c.winding != follows).then_some(follows)
    }

    /// Notes `chain` if its winding does not follow from the one left of it.
    /// O(1).
    #[inline(always)]
    fn loosen(&mut self, chain: u32) {
        if self.stray(chain).is_some() {
            self.loose.push(chain);
        }
    }

    /// Makes the windings follow from each other again. O(k log k + m) for k
    /// loose chains and m whose winding changes.
    #[cold]
    #[inline(never)]
    fn settle(&mut self, y: i32) {
        let mut loose = std::mem::take(&mut self.loose);
        if loose.len() > 2 {
            // From left to right no winding changes twice.
            loose.retain(|&chain| self.stray(chain).is_some());
            for &chain in &loose {
                self.fall(chain, y);
            }
            loose.sort_unstable_by(|&a, &b| self.order(a, b, y));
        }
        for mut chain in loose.drain(..) {
            while let Some(winding) = self.stray(chain) {
                self.work += 1;
                self.touch(chain);
                let c = &mut self.chains[chain as usize];
                c.winding = winding;
                chain = c.beside[RIGHT];
            }
        }
        self.loose = loose;
    }

    /// Puts the chains in order that are due at the height `y`. O(d log m)
    /// for d of m, and as [`Union::sort`].
    #[cold]
    #[inline(never)]
    fn meet(&mut self, y: i32) {
        while let Some(&Reverse(meeting)) = self.meetings.peek()
            && height(meeting) == y
        {
            self.meetings.pop();
            let chain = meeting as u32;
            if self.chains[chain as usize].due == y {
                self.touch(chain);
                self.compare(chain, y);
            }
        }
    }

    /// Puts `chain` and the one right of it in order, and all beside them
    /// that are out of it. O(1), or as [`Union::sort`].
    #[inline(always)]
    fn compare(&mut self, chain: u32, y: i32) {
        let right = self.chains[chain as usize].beside[RIGHT];
        self.fall(chain, y);
        self.fall(right, y);
        if right != NONE && !self.before(chain, right, y) {
            self.sort([chain, right], y);
        }
    }

    /// Puts the chains at `ends`, neighbours that have changed places, in
    /// order, and all beside them that are out of it. O(k log k) for k
    /// chains, each of which crosses another there.
    #[cold]
    #[inline(never)]
    fn sort(&mut self, mut ends: [u32; 2], y: i32) {
        let mut run = std::mem::take(&mut self.run);
        run.extend(ends);
        // Which belong rightmost and leftmost.
        let [mut last, mut first] = ends;
        let [left, _] = loop {
            let left = self.chains[ends[LEFT] as usize].beside[LEFT];
            let right = self.chains[ends[RIGHT] as usize].beside[RIGHT];
            self.fall(left, y);
            self.fall(right, y);
            if self.before(right, last, y) {
                ends[RIGHT] = right;
                first = if self.before(right, first, y) {
                    right
                } else {
                    first
                };
                run.push(right);
            } else if left != NONE && self.before(first, left, y) {
                ends[LEFT] = left;
                last = if self.before(last, left, y) {
                    left
                } else {
                    last
                };
                run.push(left);
            } else {
                self.link(left, right);
                break [left, right];
            }
        };
        self.work += run.len() as u64;
        run.sort_unstable_by(|&a, &b| self.order(a, b, y));
        for &chain in &run {
            self.lower(chain);
        }
        let right = self.enter(run.drain(..), left);
        self.loosen(right);
        self.run = run;
    }

    /// Finds the first height from `y` on below which `a` and the chain right
    /// of it have changed places, or down to which it has looked. O(1).
    #[inline(never)]
    fn look(&mut self, a: u32, y: i32) {
        let c = &mut self.chains[a as usize];
        let b = c.beside[RIGHT];
        if b == NONE || c.seen == b && c.due > y {
            return;
        }
        (c.seen, c.due) = (b, i32::MAX);
        self.fall(a, y);
        self.fall(b, y);
        let [p, q] = [a, b].map(|chain| &self.chains[chain as usize]);
        // An edge of each: where it ends, and how far it reaches to the other.
        // What touches on the side of its number does not cross.
        let first = i32::from(a < b);
        let ([p_top, mut p_end], [q_top, mut q_end]) = (p.edge, q.edge);
        let points = &self.whole.points;
        let edge = |at: u32| [points[at as usize - 1], points[at as usize]];
        let (mut p_at, mut q_at) = (p.at, q.at);
        let (mut most, mut least) = (p_top[0].max(p_end[0]), q_top[0].min(q_end[0]) + first);
        let mut compared = 1;
        let due = loop {
            if most >= least {
                if let Some(due) = meeting(&edge(p_at), &edge(q_at), a < b, y) {
                    break due;
                }
            }
            if compared == REACH {
                break edge(p_at)[0][1].max(edge(q_at)[0][1]);
            }
            compared += 1;
            if p_end[1] <= q_end[1] {
                if p_at == p.last {
                    self.work += compared;
                    return;
                }
                p_at += 1;
                let next = points[p_at as usize];
                most = p_end[0].max(next[0]);
                p_end = next;
            } else {
                if q_at == q.last {
                    self.work += compared;
                    return;
                }
                q_at += 1;
                let next = points[q_at as usize];
                least = q_end[0].min(next[0]) + first;
                q_end = next;
            }
        };
        self.work += compared;
        self.chains[a as usize].due = due;
        self.meetings.push(Reverse(key(due, a)));
    }

    /// Writes `chain` down to the height `y`, from which on it has another
    /// weight. As [`Union::write`].
    #[cold]
    #[inline(never)]
    fn split(&mut self, chain: u32, y: i32) {
        self.fall(chain, y);
        let Chain { edge, at, .. } = self.chains[chain as usize];
        let mut cut = 0;
        if edge[0][1] == y {
            self.write(chain, at, None);
        } else {
            let point = [across(&edge, y), y];
            self.write(chain, at, Some(point));
            cut = self.cuts.len() as u32;
            self.cuts.push(point);
        }
        let c = &mut self.chains[chain as usize];
        (c.rest, c.cut) = (at, cut);
    }

    /// Writes what is left of `chain` to before the point `end`, and then
    /// `cut`, if it has a weight. O(n) for n points.
    #[inline(never)]
    fn write(&mut self, chain: u32, end: u32, cut: Option<P>) {
        let c = &self.chains[chain as usize];
        if c.weight == 0 {
            return;
        }
        let points = &self.whole.points;
        let top = match c.cut {
            0 => points[c.rest as usize - 1],
            cut => self.cuts[cut as usize],
        };
        let part = &points[c.rest as usize..end as usize];
        let out = &mut self.outline.points;
        if c.weight > 0 {
            out.push(top);
            out.extend_from_slice(part);
            out.extend(cut);
        } else {
            out.extend(cut);
            out.extend(part.iter().rev());
            out.push(top);
        }
        self.outline.ends.push(self.outline.points.len());
    }
}

/// Whether all of `a` lies left of all of `b`. O(1).
#[inline(always)]
fn apart(a: &[P; 2], b: &[P; 2]) -> bool {
    a[0][0].max(a[1][0]) < b[0][0].min(b[1][0])
}

/// Whether `a` lies left of `b`, neither having parts on both sides of an
/// upright line through the other, but at most touches it. O(1).
#[inline(always)]
fn touches(a: &[P; 2], b: &[P; 2]) -> bool {
    a[0][0].max(a[1][0]) == b[0][0].min(b[1][0]) && (a[0][0] != a[1][0] || b[0][0] != b[1][0])
}

/// Whether `a` lies left of `b` in the middle of the strip below the height
/// `y`, or, if it is `first`, on it. O(1).
#[inline(never)]
fn leads(a: &[P; 2], b: &[P; 2], y: i32, first: bool) -> bool {
    touches(a, b) || gap(a, b, y) >= i64::from(!first)
}

/// How far `b` lies right of `a` in the middle of the strip below the height
/// `y`, times twice the product of their heights, or, where they are far
/// apart, a number of the same sign. No term passes 2⁵⁸, as an edge is at
/// most [`MAX_EXTENT`] long. O(1).
#[inline(always)]
fn gap(&[a, a_end]: &[P; 2], &[b, b_end]: &[P; 2], y: i32) -> i64 {
    let d = |p: i32, q: i32| i64::from(p) - i64::from(q);
    let away = d(b[0], a[0]);
    if away.abs() > 4 * i64::from(MAX_EXTENT) {
        return away;
    }
    let (width_a, high_a) = (d(a_end[0], a[0]), d(a_end[1], a[1]));
    let (width_b, high_b) = (d(b_end[0], b[0]), d(b_end[1], b[1]));
    2 * away * high_a * high_b + (2 * d(y, b[1]) + 1) * width_b * high_a
        - (2 * d(y, a[1]) + 1) * width_a * high_b
}

/// The first height from `y` on below which `b`, right of `a` above, lies
/// left of it, or on it unless `a` is `first`, while both go on. O(1).
#[cold]
#[inline(never)]
fn meeting(a: &[P; 2], b: &[P; 2], first: bool, y: i32) -> Option<i32> {
    let d = |p: i32, q: i32| i64::from(p) - i64::from(q);
    let from = y.max(a[0][1]).max(b[0][1]);
    let last = a[1][1].min(b[1][1]) - 1;
    if from > last || touches(a, b) {
        return None;
    }
    let gap = gap(a, b, from) - i64::from(!first);
    if gap < 0 {
        return Some(from);
    }
    // What the gap loses from one strip to the next.
    let loss =
        2 * (d(a[1][0], a[0][0]) * d(b[1][1], b[0][1]) - d(b[1][0], b[0][0]) * d(a[1][1], a[0][1]));
    if loss <= 0 || gap >= loss * d(last, from) {
        return None;
    }
    Some(from + (gap / loss) as i32 + 1)
}

/// The x of an edge at the height `y`, to the nearest unit. O(1).
fn across([from, to]: &[P; 2], y: i32) -> i32 {
    let d = |p: i32, q: i32| i64::from(p) - i64::from(q);
    let high = d(to[1], from[1]);
    from[0] + (2 * d(y, from[1]) * d(to[0], from[0]) + high).div_euclid(2 * high) as i32
}

/// What a line that adds `step` to the winding `left` of it adds to the
/// winding of the result. O(1).
#[inline(always)]
fn weight(rule: FillRule, left: i32, step: i16) -> i16 {
    let [left, right] = [left, left.wrapping_add(step.into())].map(|winding| match rule {
        FillRule::NonZero => i16::from(winding != 0),
        FillRule::EvenOdd => (winding & 1) as i16,
    });
    right - left
}

#[cfg(test)]
mod tests;
