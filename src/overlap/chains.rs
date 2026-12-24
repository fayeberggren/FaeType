//! An outline's chains, and whether they cross at all (`docs/design.md`,
//! Overlapping contours).

use super::P;
use crate::flatten::Polygons;

/// A run of a contour's edges none of which goes the other way; a level edge
/// goes with those before it. Beside the [`NONE`] of a list, it has a height.
#[derive(Clone, Copy, Debug, Default)]
pub struct Chain {
    /// Among the points, its first and its last.
    pub top: u32,
    pub last: u32,
    /// The lower end of an edge that crosses the height at which chains
    /// began last.
    seen: u32,
    /// The chain that the contour goes on with.
    pub next: u32,
    /// What crossing it from left to right adds to the winding: 1 where the
    /// contour falls, −1 where it rises.
    pub step: i32,
    /// The chains beside it while it is in the list.
    left: u32,
    right: u32,
    /// How far it and the one right of it have been looked at: the lower
    /// ends of an edge of each.
    at: [u32; 2],
}

/// The chain left of the first and right of the last, which is none.
pub const NONE: u32 = 0;

/// What happens at a height to a chain and the next of its contour, by what
/// comes first there: both end, one goes on as the other, or both start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Turn {
    End,
    On,
    Start,
}

/// The chains of an outline from the top down, with the memory it reuses.
#[derive(Debug, Default)]
pub struct Chains {
    /// Each chain's points from its top down, and one below its last.
    pub points: Vec<P>,
    /// The first is [`NONE`].
    pub chains: Vec<Chain>,
    /// By height, then by [`Turn`]: [`Chains::event`].
    pub events: Vec<u64>,
}

/// The chains that a search for a place passes at most.
const FAR: usize = 32;

impl Chains {
    /// Lays out the chains of contours, each ending in its first point. O(n +
    /// c log c) for n points and c chains.
    pub fn lay(&mut self, polylines: &Polygons) {
        // A chain has the points between its ends, both of these, and one
        // more.
        let room = 3 * polylines.points.len();
        if self.points.len() < room {
            self.points.resize(room, [0; 2]);
        }
        self.chains.clear();
        self.chains.push(Chain::default());
        self.events.clear();
        let mut free = [0, room];
        for contour in polylines.contours() {
            if !contour.is_empty() {
                self.contour(contour, &mut free);
            }
        }
        self.events.sort_unstable();
    }

    /// Lays out the chains of a contour. The points of those that fall go
    /// from the first of the `free` ones on, the points of those that rise
    /// from the end of these back. O(n) for n points.
    #[inline(always)]
    fn contour(&mut self, contour: &[P], free: &mut [usize; 2]) {
        let y = contour[0][1];
        let Some(other) = contour.iter().find(|p| p[1] != y) else {
            return;
        };
        let begin = self.chains.len() as u32;
        let falls = other[1] > y;
        let mut step = if falls { 1 } else { -1 };
        let mut from = 0;
        let turn = loop {
            let number = self.chains.len() as u32;
            // The last of the points that go this way.
            let (to, top, last);
            if step > 0 {
                to = run::<true>(contour, from, &mut self.points, free[0]);
                (top, last) = (free[0], free[0] + to - from);
                free[0] = last + 2;
            } else {
                last = free[1] - 2;
                to = run::<false>(contour, from, &mut self.points, last);
                top = last - (to - from);
                free[1] = top;
            }
            let [x, y] = self.points[last];
            self.points[last + 1] = [x, y.saturating_add(1)];
            self.chains.push(Chain {
                top: top as u32,
                last: last as u32,
                seen: top as u32 + 1,
                next: number + 1,
                step,
                ..Chain::default()
            });
            if to + 1 == contour.len() {
                self.chains[number as usize].next = begin;
                break match (step > 0, falls) {
                    (true, false) => Turn::End,
                    (false, true) => Turn::Start,
                    _ => Turn::On,
                };
            }
            let turn = if step > 0 { Turn::End } else { Turn::Start };
            self.event(contour[to][1], turn, number);
            (from, step) = (to, -step);
        };
        self.event(y, turn, self.chains.len() as u32 - 1);
    }

    /// Has something happen to a chain and the next of its contour. O(1).
    #[inline(always)]
    fn event(&mut self, y: i32, turn: Turn, chain: u32) {
        self.events.push(super::key(y, (turn as u32) << 30 | chain));
    }

    /// The height of an event, what happens there, and to which two chains:
    /// where one goes on as the other, the upper first. O(1).
    #[inline(always)]
    pub fn turn(&self, event: u64) -> (i32, Turn, [u32; 2]) {
        let chain = event as u32 & ((1 << 30) - 1);
        let Chain { next, step, .. } = self.chains[chain as usize];
        let (turn, pair) = match event as u32 >> 30 {
            0 => (Turn::End, [chain, next]),
            1 if step < 0 => (Turn::On, [next, chain]),
            1 => (Turn::On, [chain, next]),
            _ => (Turn::Start, [chain, next]),
        };
        (super::height(event), turn, pair)
    }

    /// Whether the contours cross nowhere, and wind everywhere 0 or one of ±1
    /// times. Where it says no they may do so too.
    ///
    /// The chains that a height crosses are a list. Where each goes the other
    /// way than the one left of it, and no two neighbours change places, the
    /// winding is 0 and one of ±1 in turn. Neighbours are looked at when
    /// something comes between them or one of them ends, over the heights
    /// since they became neighbours. O(n) for n points.
    pub fn are_clean(&mut self) -> bool {
        self.walk().is_some()
    }

    /// [`Chains::are_clean`], `None` for no.
    fn walk(&mut self) -> Option<()> {
        // The step of a chain with none left of it.
        let mut first = 0;
        for i in 0..self.events.len() {
            let (y, turn, [mut a, mut b]) = self.turn(self.events[i]);
            let (points, chains) = (&self.points[..], &mut self.chains[..]);
            if turn == Turn::Start {
                let l = place(points, chains, a, y)?;
                let r = chains[l as usize].right;
                if l != NONE && r != NONE {
                    apart(points, chains, l, y)?;
                }
                let mut step = -chains[l as usize].step;
                if step == 0 {
                    if first == 0 {
                        first = leftmost(points, chains, [a, b]);
                    }
                    step = first;
                }
                if chains[a as usize].step != step {
                    (a, b) = (b, a);
                }
                let inner = [a, b].map(|n| chains[n as usize].seen);
                let mut outer = chains[l as usize].at;
                if r == NONE {
                    outer[0] = chains[l as usize].seen;
                }
                if l == NONE {
                    outer[1] = chains[r as usize].seen;
                }
                link(chains, l, a, [outer[0], inner[0]]);
                link(chains, a, b, inner);
                link(chains, b, r, [inner[1], outer[1]]);
                continue;
            }
            // The last that goes.
            let mut last = a;
            if turn == Turn::End {
                if chains[b as usize].right == a {
                    (a, b) = (b, a);
                } else if chains[a as usize].right != b {
                    return None;
                }
                apart(points, chains, a, y)?;
                last = b;
            }
            let (l, r) = (chains[a as usize].left, chains[last as usize].right);
            if l != NONE {
                apart(points, chains, l, y)?;
            }
            if r != NONE {
                apart(points, chains, last, y)?;
            }
            let at = [chains[l as usize].at[0], chains[last as usize].at[1]];
            if turn == Turn::End {
                link(chains, l, r, at);
            } else {
                let top = chains[b as usize].seen;
                link(chains, l, b, [at[0], top]);
                link(chains, b, r, [top, at[1]]);
            }
        }
        Some(())
    }
}

/// Copies the points of `contour` from `from` on to `points`, to `at` and
/// those after it or, unless it `FALLS`, before it, as far as no edge goes the
/// other way; and gives the last. O(n) for n points.
#[inline(always)]
fn run<const FALLS: bool>(contour: &[P], from: usize, points: &mut [P], at: usize) -> usize {
    let (mut to, mut at, mut last) = (from, at, contour[from]);
    loop {
        points[at] = last;
        let Some(&next) = contour.get(to + 1) else {
            return to;
        };
        if if FALLS {
            next[1] < last[1]
        } else {
            next[1] > last[1]
        } {
            return to;
        }
        at = if FALLS { at + 1 } else { at.wrapping_sub(1) };
        (to, last) = (to + 1, next);
    }
}

/// Makes `l` and `r` neighbours, looked at down to the edges with the lower
/// ends `at`. O(1).
#[inline(always)]
fn link(chains: &mut [Chain], l: u32, r: u32, at: [u32; 2]) {
    let chain = &mut chains[l as usize];
    (chain.right, chain.at) = (r, at);
    chains[r as usize].left = l;
}

/// The step of the one of two chains that start at a point that lies left.
/// O(1).
#[inline(always)]
fn leftmost(points: &[P], chains: &[Chain], pair: [u32; 2]) -> i32 {
    let [a, b] = pair.map(|n| &chains[n as usize]);
    let end = points[a.seen as usize];
    if past(end, edge(points, b.seen)) <= 0 {
        a.step
    } else {
        b.step
    }
}

/// The last chain that begins left of `chain` at the height `y`; `None` past
/// [`FAR`] chains. O(1) amortised over the edges.
#[inline(always)]
fn place(points: &[P], chains: &mut [Chain], chain: u32, y: i32) -> Option<u32> {
    let apex = points[chains[chain as usize].seen as usize - 1];
    let mut l = NONE;
    for _ in 0..FAR {
        let r = chains[l as usize].right;
        if r == NONE {
            return Some(l);
        }
        let c = &mut chains[r as usize];
        while points[c.seen as usize][1] <= y {
            c.seen += 1;
        }
        if past(apex, edge(points, c.seen)) <= 0 {
            return Some(l);
        }
        l = r;
    }
    None
}

/// The edge with the lower end `at`. O(1).
#[inline(always)]
fn edge(points: &[P], at: u32) -> [P; 2] {
    [points[at as usize - 1], points[at as usize]]
}

/// A number above 0 where a point lies right of `edge`, which passes its
/// height, and below 0 where it lies left of it. O(1).
#[inline(always)]
fn past([x, y]: P, [[x0, y0], [x1, y1]]: [P; 2]) -> i64 {
    let d = |a: i32, b: i32| i64::from(a) - i64::from(b);
    d(x, x0) * d(y1, y0) - d(x1, x0) * d(y, y0)
}

/// Goes on looking at the chain `l` and the one right of it, down to the
/// height `y`; `None` where they change places. O(e) for e edges.
#[inline(never)]
fn apart(points: &[P], chains: &mut [Chain], l: u32, y: i32) -> Option<()> {
    let [mut p, mut q] = chains[l as usize].at;
    let ([a, mut left], [b, mut right]) = (edge(points, p), edge(points, q));
    // How far right the one's edge reaches, and how far left the other's.
    let (mut most, mut least) = (a[0].max(left[0]), b[0].min(right[0]));
    loop {
        if left[1] <= right[1] {
            if left[1] > y {
                break;
            }
            if left[0] > least && past(left, edge(points, q)) > 0 {
                return None;
            }
            p += 1;
            let next = points[p as usize];
            most = left[0].max(next[0]);
            left = next;
        } else {
            if right[1] > y {
                break;
            }
            if right[0] < most && past(right, edge(points, p)) < 0 {
                return None;
            }
            q += 1;
            let next = points[q as usize];
            least = right[0].min(next[0]);
            right = next;
        }
    }
    chains[l as usize].at = [p, q];
    Some(())
}
