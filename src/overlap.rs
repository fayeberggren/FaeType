//! The overlap test (`docs/design.md`, Overlapping contours): whether
//! an outline's flattened contours make accumulation count area twice, so
//! its atlas entry must be supersampled.
//!
//! Accumulation is exact when the winding number over the outline takes
//! only 0 and one sign s. On the entry's own 24.8 polygons, with exact
//! integer arithmetic, the test takes each contour's edges, from each point
//! to the next and from the last back to the first, leaving out those of no
//! length, and with them contours of a single place. The outline overlaps
//! when
//!
//! - two edges share a point, crossing, touching, or lying on each other,
//!   other than the one point where one ends and the next begins; or
//! - without such a point, the windings just inside the contours, each then
//!   a simple polygon apart from the others, are not all 0 or one sign s.
//!
//! A horizontal line that sweeps over the outline from its least y to its
//! greatest finds out (Shamos and Hoey). Left and right are as seen with y
//! up.
//!
//! **Chains.** The line meets points in order of y, then of x, so every
//! edge climbs from its lower end to its upper one, a level one too. Each
//! contour falls into chains, its runs of edges between a lowest and a
//! highest point, and the line crosses a chain in one place at a time.
//! While no two edges share a point, the order of the chains on the line
//! changes only at the contours' extrema: at a lowest point two chains
//! start, side by side, and at a highest two end. These alone are the
//! sweep's events.
//!
//! **Windings.** The winding is 0 left of every chain, and across each it
//! changes by 1: up where the contour falls, down where it rises. So it
//! stays 0 or one sign exactly when chains that fall and chains that rise
//! alternate along the line, the leftmost always of the same kind. Chains
//! of that kind are the *openers*, the others the closers. Two chains that
//! start or end together are one of each.
//!
//! **Shared points.** Up to the lowest point that two edges share, the
//! chains on the line are in order, so of those that pass through that
//! point from below, any two next to each other are neighbours. The sweep
//! finds the point in one of three ways:
//!
//! - Neighbours are tested against each other from the event that makes
//!   them neighbours to the one that parts them: each point of the one must
//!   lie on its own side of the other's edge at that height, and points at
//!   one place are shared. A chain's points are thus tested once for each
//!   side of it. Two edges that fold back at a highest point are neighbours
//!   that share points below it.
//! - Two chains that start are placed by a search. It goes down a tree of
//!   the openers, and then to the closer between the two openers it ends
//!   between, comparing their lowest point with each. The two chains it
//!   comes between are among those, and so is one that passes through it.
//!   Two edges that fold back at a lowest point start in one direction,
//!   which is tested first.
//! - Two extrema at one place are events next to each other in order.
//!
//! Two chains that end together are neighbours, unless another came
//! between them, which can leave only through a point shared with one.
//!
//! A shared point spoils the order above it, and events may come before the
//! test that finds it. They cannot hide it, as each two neighbours are
//! tested over all the time they were neighbours before they part. In any
//! order the chains alternate, and every index the sweep follows stays
//! within its chain.
//!
//! **The tree** is a relaxed AVL tree, which insertions balance and
//! removals leave alone (Sen, Tarjan, and Kim, *Deletion Without
//! Rebalancing in Binary Search Trees*, 2016,
//! <https://doi.org/10.1145/2903142>). Each opener in it has a rank,
//! greater than its children's, where a missing child's is −1. The greatest
//! rank grows in insertions alone, and reaches r only once φʳ or more were
//! made, φ = (1 + √5) / 2: so whatever order an outline asks for, after i
//! insertions the tree is at most 1 + log_φ i openers high.

use super::flatten::Polygons;

type P = [i32; 2];

/// No chain: what lies beyond the outermost chains on the line, and where
/// an opener lacks a child. The root is its left child.
const NONE: u32 = 0;

/// The sides of a chain, as indices.
const LEFT: usize = 0;
const RIGHT: usize = 1;

/// The most points of an outline whose buffers stay with a [`Sweep`], about
/// 140 kB: at 64 px, 3 glyphs in 10.000 have more, and a hostile one may
/// have 2²¹.
const KEPT: usize = 1 << 10;

/// The point `[x, y]` as one number, which grows with y, then with x. O(1).
#[inline(always)]
fn key([x, y]: P) -> i64 {
    i64::from(y) << 32 | i64::from(x as u32 ^ 1 << 31)
}

/// The cross product of `b − a` and `c − a`, of [`key`]s: positive when
/// `c` lies to the left of the line from `a` to `b`. Exact for 24.8
/// coordinates. O(1).
#[inline(always)]
fn side(a: i64, b: i64, c: i64) -> i64 {
    // The difference of two keys is that of their x + 2³² that of their y,
    // and the terms of 2³² cancel.
    let rise = |p: i64| (p >> 32) - (a >> 32);
    let term = |p: i64, q: i64| p.wrapping_sub(a).wrapping_mul(rise(q));
    term(b, c).wrapping_sub(term(c, b))
}

/// Where the points from `at` on stop rising, or falling. O(r) for r of
/// them.
#[inline(always)]
fn run<const RISING: bool>(points: &[i64], at: usize) -> usize {
    let turns = |(a, b): (&i64, &i64)| if RISING { a > b } else { a < b };
    let mut edges = points[at..].iter().zip(&points[at + 1..]);
    let last = points.len() - 1 - at;
    at + edges.position(turns).unwrap_or(last)
}

/// What to add to a point's index for the next one up `chain`. O(1).
#[inline(always)]
fn up(chain: u32) -> u32 {
    (chain % 2 * 2).wrapping_sub(1)
}

/// A run of a contour's edges between a lowest point and a highest. Chains
/// 2j and 2j + 1, from j = 1 on, are the two that start at one lowest
/// point: the contour falls along the even one and rises along the odd one.
/// Chain 0 is [`NONE`], and 1 is not used.
#[derive(Clone, Copy, Debug, Default)]
struct Chain {
    /// The chains beside it on the line.
    beside: [u32; 2],
    /// The upper end of the edge up to which the neighbour on each side
    /// has been tested.
    tested: [u32; 2],
    /// The upper end of the edge that a search last compared, or its
    /// second place until one has.
    found: u32,
    /// Where it hangs in the tree while it is an opener on the line.
    parent: u32,
    child: [u32; 2],
    /// Greater there than its children's, where a missing one's is −1.
    rank: i32,
}

/// An extremum of a contour, and the two chains that start or end there,
/// in the order of the contour: the falling one first where they start, the
/// rising one where they end.
#[derive(Debug)]
struct Event {
    at: i64,
    chains: [u32; 2],
}

/// The overlap test, and the buffers it reuses.
#[derive(Debug, Default)]
pub struct Sweep {
    /// Each contour's points in turn as [`key`]s, from a highest one round
    /// to it again.
    points: Vec<i64>,
    chains: Vec<Chain>,
    events: Vec<Event>,
    /// The parity of the openers' numbers, once a chain has started.
    outer: Option<u32>,
    work: u64,
}

impl Sweep {
    /// Whether the contours of `outline`, of fewer than 2³⁰ points, overlap,
    /// true too once the test's work passes `limit`, where it stops; and
    /// the work it took. A unit is a point or a contour, a quarter of an
    /// extremum, an opener that a search compares, or a step that
    /// balances the tree. O(n + k log k) for n points, k of them extrema of
    /// their contours.
    pub fn overlaps(&mut self, outline: &Polygons, limit: u64) -> (bool, u64) {
        self.points.clear();
        self.events.clear();
        self.chains.clear();
        // `NONE`, and the one not used.
        self.chains.push(Chain {
            rank: -1,
            ..Chain::default()
        });
        self.chains.push(Chain::default());
        self.outer = None;
        for contour in outline.contours() {
            self.lay(contour);
        }
        let mut events = std::mem::take(&mut self.events);
        self.work = (outline.points.len() + outline.ends.len() + 4 * events.len()) as u64;
        let overlap = self.sweep(&mut events, limit);
        self.events = events;
        let work = self.work;
        if outline.points.len() > KEPT {
            *self = Sweep::default();
        }
        (overlap, work)
    }

    /// Lays out `contour`'s chains and extrema. Points that repeat the one
    /// before them stay inside a chain, or past its highest place, where no
    /// test takes them for an edge. O(n) for n points.
    fn lay(&mut self, contour: &[P]) {
        let Some(&first) = contour.first() else {
            return;
        };
        let base = self.points.len();
        self.points.extend(contour.iter().map(|&point| key(point)));
        self.points.push(key(first));
        // Climb to a highest point, on from the first or else back from it.
        let mut high = run::<true>(&self.points, base);
        if self.points[high] == self.points[base] {
            high = self.points.len() - 1;
            while high > base && self.points[high - 1] >= self.points[high] {
                high -= 1;
            }
        }
        self.points.extend_from_within(base + 1..=high);
        let points = &self.points[..];
        let first = self.chains.len() as u32;
        while high + 1 < points.len() {
            let low = run::<false>(points, high);
            if low + 1 == points.len() {
                // All its points lie at one place.
                return;
            }
            high = run::<true>(points, low);
            let mut second = low - 1;
            while points[second] == points[low] {
                second -= 1;
            }
            let falling = self.chains.len() as u32;
            let chain = |second| Chain {
                tested: [second; 2],
                found: second,
                ..Chain::default()
            };
            self.chains
                .extend([chain(second as u32), chain(low as u32 + 1)]);
            let next = if high + 1 < points.len() {
                falling + 2
            } else {
                first
            };
            self.events.extend([
                Event {
                    at: points[low],
                    chains: [falling, falling + 1],
                },
                Event {
                    at: points[high],
                    chains: [falling + 1, next],
                },
            ]);
        }
    }

    /// Takes `events` in order: true once one shows an overlap or the work
    /// passes `limit`. O(k log k) for k events, and O(1) amortised for each
    /// point.
    fn sweep(&mut self, events: &mut [Event], limit: u64) -> bool {
        events.sort_unstable_by_key(|event| event.at);
        let mut last = i64::MIN;
        for event in events {
            let overlap = if event.chains[0] % 2 == 0 {
                self.start(event)
            } else {
                self.end(event)
            };
            if overlap || last == event.at || self.work > limit {
                return true;
            }
            last = event.at;
        }
        false
    }

    /// Starts the two chains of a lowest point: true when they start in one
    /// direction, a chain passes through the point, the two chains around
    /// it meet up to there, or the chains no longer alternate. O(log k)
    /// amortised for k chains, and O(1) amortised for each edge it passes.
    fn start(&mut self, event: &Event) -> bool {
        let Event { at, chains } = *event;
        let [falling, rising] =
            chains.map(|chain| self.points[self.chains[chain as usize].found as usize]);
        let turn = side(at, falling, rising);
        if turn == 0 {
            return true;
        }
        let pair = if turn > 0 {
            [chains[1], chains[0]]
        } else {
            chains
        };
        let mut around = [NONE; 2];
        let (mut parent, mut way) = (NONE, LEFT);
        let mut node = self.chains[NONE as usize].child[LEFT];
        while node != NONE {
            let turn = self.turn(node, at);
            if turn == 0 {
                return true;
            }
            way = if turn > 0 { LEFT } else { RIGHT };
            around[1 - way] = node;
            (parent, node) = (node, self.chains[node as usize].child[way]);
            self.work += 1;
        }
        let outer = *self.outer.get_or_insert(pair[LEFT] % 2);
        let mut opens = outer;
        if around[LEFT] != NONE {
            // One closer lies between the two openers.
            let closer = self.chains[around[LEFT] as usize].beside[RIGHT];
            let turn = self.turn(closer, at);
            if turn == 0 {
                return true;
            }
            if turn > 0 {
                around[RIGHT] = closer;
                opens = 1 - outer;
            } else {
                around[LEFT] = closer;
            }
        }
        if pair[LEFT] % 2 != opens || self.meet(around, at) {
            return true;
        }
        // Their new neighbours start here.
        for side in [LEFT, RIGHT] {
            let chain = &mut self.chains[around[side] as usize];
            chain.tested[1 - side] = chain.found;
        }
        self.link(around[LEFT], pair[LEFT]);
        self.link(pair[LEFT], pair[RIGHT]);
        self.link(pair[RIGHT], around[RIGHT]);
        let opener = pair[usize::from(opens != outer)];
        self.hang(parent, way, opener);
        self.balance(opener);
        false
    }

    /// The side of `chain`, one on the line, that the point `at` on the
    /// line lies on: positive left of it, 0 on it. O(1) amortised for each
    /// edge it passes.
    #[inline(always)]
    fn turn(&mut self, chain: u32, at: i64) -> i64 {
        let (found, up) = (&mut self.chains[chain as usize].found, up(chain));
        let mut high = *found;
        while self.points[high as usize] < at {
            high = high.wrapping_add(up);
        }
        *found = high;
        let low = high.wrapping_sub(up);
        side(self.points[low as usize], self.points[high as usize], at)
    }

    /// Ends the two chains of a highest point: true when they are not
    /// neighbours, or one of them meets a neighbour up to there. O(1)
    /// amortised for each edge it passes.
    fn end(&mut self, event: &Event) -> bool {
        let Event {
            at,
            chains: [one, other],
        } = *event;
        let beside = |chain: u32| self.chains[chain as usize].beside;
        let pair = if beside(one)[RIGHT] == other {
            [one, other]
        } else if beside(one)[LEFT] == other {
            [other, one]
        } else {
            return true;
        };
        let around = [beside(pair[LEFT])[LEFT], beside(pair[RIGHT])[RIGHT]];
        let opener = if Some(one % 2) == self.outer {
            one
        } else {
            other
        };
        let next = beside(beside(opener)[RIGHT])[RIGHT];
        // The two may share the point they end in, and none before it.
        if self.meet([around[LEFT], pair[LEFT]], at)
            || self.meet(pair, at - 1)
            || self.meet([pair[RIGHT], around[RIGHT]], at)
        {
            return true;
        }
        self.link(around[LEFT], around[RIGHT]);
        self.remove(opener, next);
        false
    }

    /// Whether `left` and `right`, neighbours or [`NONE`], share a point,
    /// or have changed places, from where they were last tested up to the
    /// first point of either at or above `until`. A point above `until`
    /// where both have one is left to the next call. O(1) amortised for
    /// each edge it passes.
    #[inline(always)]
    fn meet(&mut self, [left, right]: [u32; 2], until: i64) -> bool {
        if left == NONE || right == NONE {
            return false;
        }
        let points = &self.points[..];
        // Of two neighbours one falls and one rises, so what goes up the
        // one goes down the other.
        let up = up(left);
        let mut l = self.chains[left as usize].tested[RIGHT];
        let mut r = self.chains[right as usize].tested[LEFT];
        let (mut low_l, mut high_l) = (points[l.wrapping_sub(up) as usize], points[l as usize]);
        let (mut low_r, mut high_r) = (points[r.wrapping_add(up) as usize], points[r as usize]);
        // A point beside both ends of an edge needs no cross product.
        let met = loop {
            if high_l < high_r {
                let least = (low_r as u32).min(high_r as u32);
                if high_l as u32 >= least && side(low_r, high_r, high_l) <= 0 {
                    break true;
                }
                if high_l >= until {
                    break false;
                }
                l = l.wrapping_add(up);
                (low_l, high_l) = (high_l, points[l as usize]);
            } else if high_r < high_l {
                let most = (low_l as u32).max(high_l as u32);
                if high_r as u32 <= most && side(low_l, high_l, high_r) >= 0 {
                    break true;
                }
                if high_r >= until {
                    break false;
                }
                r = r.wrapping_sub(up);
                (low_r, high_r) = (high_r, points[r as usize]);
            } else {
                break high_l <= until;
            }
        };
        self.chains[left as usize].tested[RIGHT] = l;
        self.chains[right as usize].tested[LEFT] = r;
        met
    }

    /// Makes `left` and `right` neighbours. O(1).
    #[inline(always)]
    fn link(&mut self, left: u32, right: u32) {
        self.chains[left as usize].beside[RIGHT] = right;
        self.chains[right as usize].beside[LEFT] = left;
    }

    /// Hangs the opener `child` on `side` of `parent`. O(1).
    #[inline(always)]
    fn hang(&mut self, parent: u32, side: usize, child: u32) {
        self.chains[parent as usize].child[side] = child;
        self.chains[child as usize].parent = parent;
    }

    /// The side of its parent that `opener` hangs on. O(1).
    #[inline(always)]
    fn way(&self, opener: u32) -> usize {
        let parent = self.chains[opener as usize].parent;
        usize::from(self.chains[parent as usize].child[RIGHT] == opener)
    }

    /// Takes `opener` out of the tree, before `next` on the line. When it
    /// has two children, `next` lies below it, without a left child, and
    /// takes its place. O(1).
    fn remove(&mut self, opener: u32, next: u32) {
        let (way, chain) = (self.way(opener), self.chains[opener as usize]);
        let [left, right] = chain.child;
        if left == NONE || right == NONE {
            self.hang(chain.parent, way, left.max(right));
            return;
        }
        if next != right {
            let below = self.chains[next as usize];
            self.hang(below.parent, LEFT, below.child[RIGHT]);
            self.hang(next, RIGHT, right);
        }
        self.hang(next, LEFT, left);
        self.chains[next as usize].rank = chain.rank;
        self.hang(chain.parent, way, next);
    }

    /// Balances the tree over `opener`, whose rank has just grown, perhaps
    /// to its parent's. O(log i) after i insertions, O(1) amortised.
    fn balance(&mut self, mut opener: u32) {
        loop {
            let Chain { parent, rank, .. } = self.chains[opener as usize];
            if parent == NONE || self.chains[parent as usize].rank > rank {
                return;
            }
            self.work += 1;
            let way = self.way(opener);
            let other = self.chains[parent as usize].child[1 - way];
            if self.chains[other as usize].rank == rank - 1 {
                self.chains[parent as usize].rank += 1;
                opener = parent;
                continue;
            }
            self.chains[parent as usize].rank -= 1;
            let inner = self.chains[opener as usize].child[1 - way];
            if self.chains[inner as usize].rank == rank - 1 {
                self.chains[inner as usize].rank += 1;
                self.chains[opener as usize].rank -= 1;
                self.rotate(inner);
                self.rotate(inner);
            } else {
                self.rotate(opener);
            }
            return;
        }
    }

    /// Turns `opener` and its parent over: the parent becomes its child,
    /// and takes the child that lay between them. O(1).
    fn rotate(&mut self, opener: u32) {
        let (parent, way) = (self.chains[opener as usize].parent, self.way(opener));
        let between = self.chains[opener as usize].child[1 - way];
        self.hang(
            self.chains[parent as usize].parent,
            self.way(parent),
            opener,
        );
        self.hang(parent, way, between);
        self.hang(opener, 1 - way, parent);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A random number generator: xorshift.
    struct Random(u64);

    impl Random {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, bound: u64) -> i64 {
            (self.next() % bound) as i64
        }
    }

    thread_local! {
        /// The sweep that a test's outlines share: what one leaves behind
        /// must not reach the next.
        static SWEEP: std::cell::RefCell<Sweep> = std::cell::RefCell::default();
    }

    /// [`Sweep::overlaps`] with the test's sweep. O(as for it).
    fn overlaps_within(outline: &Polygons, limit: u64) -> (bool, u64) {
        SWEEP.with_borrow_mut(|sweep| sweep.overlaps(outline, limit))
    }

    /// Whether `outline`'s contours overlap. O(as for [`Sweep::overlaps`]).
    fn overlaps(outline: &Polygons) -> bool {
        overlaps_within(outline, u64::MAX).0
    }

    fn polygons(contours: &[Vec<[i32; 2]>]) -> Polygons {
        let mut out = Polygons::default();
        for contour in contours {
            out.points.extend(contour);
            out.ends.push(out.points.len());
        }
        out
    }

    fn square(x: i32, y: i32, side: i32, clockwise: bool) -> Vec<[i32; 2]> {
        let mut points = vec![[x, y], [x + side, y], [x + side, y + side], [x, y + side]];
        if !clockwise {
            points.reverse();
        }
        points
    }

    /// The points of a regular polygon of `n` corners about `centre`,
    /// rounded to a grid of `step` units, every eighth moved up to two
    /// steps by `random`. O(n).
    fn wobbly(random: &mut Random, centre: [f64; 2], radius: f64, n: i64, step: i32) -> Vec<P> {
        (0..n)
            .map(|i| {
                let angle = std::f64::consts::TAU * i as f64 / n as f64;
                let wobble = if i % 8 == 0 {
                    random.below(5) as f64 - 2.0
                } else {
                    0.0
                };
                let r = radius + wobble;
                [
                    (centre[0] + r * angle.cos()).round() as i32 * step,
                    (centre[1] + r * angle.sin()).round() as i32 * step,
                ]
            })
            .collect()
    }

    #[test]
    fn passes_nested_contours_of_alternating_direction() {
        // A square with a hole, and an island in the hole.
        let ring = polygons(&[
            square(0, 0, 100, true),
            square(20, 20, 60, false),
            square(40, 40, 20, true),
        ]);
        assert!(!overlaps(&ring));
        // Two disjoint squares the same way.
        assert!(!overlaps(&polygons(&[
            square(0, 0, 10, true),
            square(20, 0, 10, true)
        ])));
        // A straight run of collinear points.
        assert!(!overlaps(&polygons(&[vec![
            [0, 0],
            [5, 0],
            [10, 0],
            [10, 10]
        ]])));
    }

    #[test]
    fn flags_crossings_touches_and_double_windings() {
        // A bow tie crosses itself.
        assert!(overlaps(&polygons(&[vec![
            [0, 0],
            [10, 10],
            [10, 0],
            [0, 10]
        ]])));
        // Two squares overlapping.
        assert!(overlaps(&polygons(&[
            square(0, 0, 10, true),
            square(5, 5, 10, true)
        ])));
        // Two squares sharing an edge touch.
        assert!(overlaps(&polygons(&[
            square(0, 0, 10, true),
            square(10, 0, 10, true)
        ])));
        // A square inside another, both the same way: winding 2.
        assert!(overlaps(&polygons(&[
            square(0, 0, 100, true),
            square(20, 20, 60, true)
        ])));
        // Disjoint squares of opposite directions: windings 1 and −1.
        assert!(overlaps(&polygons(&[
            square(0, 0, 10, true),
            square(20, 0, 10, false)
        ])));
        // A spike folding back along its own edge.
        assert!(overlaps(&polygons(&[vec![
            [0, 0],
            [10, 0],
            [5, 0],
            [5, 5]
        ]])));
        // A two-point contour lies on itself.
        assert!(overlaps(&polygons(&[vec![[0, 0], [10, 3]]])));
        // One contour's last edge crosses the next one's first, the edges
        // beside the gap between their points.
        assert!(overlaps(&polygons(&[
            vec![[0, 0], [10, 0], [10, 10], [0, 10]],
            vec![[5, -5], [5, 5], [-5, 5], [-5, -5]],
        ])));
    }

    #[test]
    fn flags_a_corner_touch_wherever_it_comes_in_order() {
        // Two squares that share only the highest point of one and the
        // lowest of the other, over 0 to 200 squares, each two extrema.
        let mut squares: Vec<_> = (0..200).map(|i| square(0, 20 * i, 10, true)).collect();
        for below in (0..=squares.len()).rev() {
            squares.truncate(below);
            for [one, other] in [[true, true], [true, false], [false, true], [false, false]] {
                let y = 20 * below as i32;
                squares.extend([square(0, y, 10, one), square(10, y + 10, 10, other)]);
                assert!(overlaps(&polygons(&squares)), "over {below} squares");
                squares.truncate(below);
            }
        }
    }

    #[test]
    fn signs_a_contour_round_the_whole_coordinate_range() {
        // A square from −2³⁰ to 2³⁰, flattening's 24.8 limit: an island
        // inside it the same way winds twice, and a hole does not.
        let edge = 1 << 30;
        for clockwise in [false, true] {
            let corners = [[-edge, -edge], [edge, -edge], [edge, edge], [-edge, edge]];
            let mut whole = corners.to_vec();
            if clockwise {
                whole.reverse();
            }
            for inner in [false, true] {
                let outline = polygons(&[whole.clone(), square(-10, -10, 20, inner)]);
                assert_eq!(overlaps(&outline), inner != clockwise);
            }
        }
    }

    #[test]
    fn finds_a_fold_across_the_whole_coordinate_range() {
        // A spike from one corner of the 24.8 range to the other and back,
        // whose edges' directions' dot product is 2⁶³, in each order the
        // contour may run.
        let edge = 1 << 30;
        for tail in [
            [edge, -edge],
            [-edge, edge],
            [edge, edge - 1],
            [-edge + 1, -edge],
        ] {
            let mut spike = vec![[-edge, -edge], [edge, edge], [-edge, -edge], tail];
            for _ in 0..4 {
                spike.rotate_left(1);
                assert!(overlaps(&polygons(&[spike.clone()])));
                let back: Vec<P> = spike.iter().rev().copied().collect();
                assert!(overlaps(&polygons(&[back])));
            }
        }
    }

    /// The work a sweep of `outline`, with `extrema` lowest and highest
    /// points, takes for its size alone, without its tree's. O(1).
    fn flat_work(outline: &Polygons, extrema: usize) -> u64 {
        (outline.points.len() + outline.ends.len() + 4 * extrema) as u64
    }

    #[test]
    fn counts_each_part_of_its_work() {
        // Squares one above the other: nothing else is open when one
        // starts, so its search compares it with nothing.
        let column: Vec<_> = (0..40).map(|i| square(0, 20 * i, 10, false)).collect();
        let outline = polygons(&column);
        let flat = flat_work(&outline, 80);
        assert_eq!(flat, 40 * (4 + 1 + 4 * 2));
        assert_eq!(overlaps_within(&outline, u64::MAX), (false, flat));
        // Two squares side by side: the search for the second compares it
        // with the first's opener, and one step balances the two.
        let two = polygons(&[square(0, 0, 10, false), square(20, 0, 10, false)]);
        let work = overlaps_within(&two, u64::MAX);
        assert_eq!(work, (false, flat_work(&two, 4) + 1 + 1));
    }

    #[test]
    fn the_tree_stays_level_wherever_contours_start() {
        // 4.096 spikes that start one after the other, all of them open at
        // once or 32 at a time: each at the right end of those there, at
        // the left end, at either in turn, in the middle, and anywhere. A
        // tree of 4.096 is at least 13 high, so a search and its balancing
        // take little more than that.
        const SPIKES: i32 = 4096;
        let mut random = Random(0x1f83_d9ab_fb41_bd6b);
        let mut anywhere: Vec<i32> = (0..SPIKES).collect();
        for i in (1..anywhere.len()).rev() {
            anywhere.swap(i, random.below(i as u64 + 1) as usize);
        }
        let turn = |i: i32| if i % 2 == 0 { i } else { -i };
        for (height, most) in [(SPIKES, 16), (32, 9)] {
            for (name, place) in [
                ("right", &(|i| i) as &dyn Fn(i32) -> i32),
                ("left", &|i| -i),
                ("ends", &turn),
                ("middle", &|i| turn(SPIKES - i)),
                ("anywhere", &|i| anywhere[i as usize]),
            ] {
                let spike = |i| {
                    let (x, top) = (4 * place(i), 4 * (i + height));
                    vec![[x, 4 * i], [x + 2, top + 1], [x, top + 1]]
                };
                let outline = polygons(&(0..SPIKES).map(spike).collect::<Vec<_>>());
                let (flagged, work) = overlaps_within(&outline, u64::MAX);
                let each = (work - flat_work(&outline, 2 * SPIKES as usize)) / SPIKES as u64;
                assert!(!flagged && each <= most, "{name}, {height} open: {each}");
            }
        }
    }

    #[test]
    fn decides_large_outlines_exactly_in_nearly_linear_work() {
        // 2.000 nested squares of alternating direction.
        let nested: Vec<Vec<P>> = (0..2000)
            .map(|i| square(-2 * i, -2 * i, 4 * i + 1, i % 2 == 0))
            .collect();
        // 7.000 triangles apart, side by side.
        let apart: Vec<Vec<P>> = (0..7000)
            .map(|i| vec![[20 * i, 0], [20 * i + 10, 0], [20 * i, 10]])
            .collect();
        // 5.000 holes in a square, 50 rows of 100.
        let mut holes = vec![square(0, 0, 2100, true)];
        for row in 0..50 {
            for column in 0..100 {
                let (x, y) = (20 + 20 * column, 20 + 40 * row);
                holes.push(vec![[x, y], [x, y + 10], [x + 10, y]]);
            }
        }
        // A comb of 5.000 teeth, whose sides are all open at once.
        let mut comb: Vec<P> = (0..10_000)
            .map(|k| [10 * k, if k % 2 == 0 { 0 } else { 1000 }])
            .collect();
        comb.extend([[99_990, -10], [0, -10]]);
        for (contours, extrema) in [
            (nested, 4000),
            (apart, 14_000),
            (holes, 10_002),
            (vec![comb], 10_000),
        ] {
            let outline = polygons(&contours);
            let (flagged, work) = overlaps_within(&outline, u64::MAX);
            let most = flat_work(&outline, extrema) + 8 * extrema as u64;
            assert!(!flagged && work <= most, "{work} of {most}");
            // The last contour's third point moved onto its first, and
            // the last contour turned round: each flaw is found.
            let (last, others) = contours.split_last().unwrap();
            let with = |last: Vec<P>| {
                let mut contours = others.to_vec();
                contours.push(last);
                overlaps(&polygons(&contours))
            };
            let mut touching = last.clone();
            touching[2] = touching[0];
            assert!(with(touching));
            let turned = with(last.iter().rev().copied().collect());
            assert_eq!(turned, contours.len() > 1);
        }
    }

    #[test]
    fn a_sweep_frees_its_buffers_after_a_huge_outline() {
        let mut sweep = Sweep::default();
        for (points, kept) in [(KEPT, true), (KEPT + 1, false)] {
            let zigzag = (0..points as i32 - 2).map(|k| [k, k % 2]);
            let contour = zigzag.chain([[points as i32, -9], [-1, -9]]).collect();
            assert!(!sweep.overlaps(&polygons(&[contour]), u64::MAX).0);
            assert_eq!(sweep.points.capacity() > 0, kept);
        }
    }

    #[test]
    fn a_sweep_stops_once_its_work_passes_the_limit() {
        // 100 squares in a row, whose sweep takes far more than their
        // reading and the units their extrema take in advance.
        let row: Vec<Vec<P>> = (0..100).map(|i| square(20 * i, 0, 10, true)).collect();
        let outline = polygons(&row);
        let (flagged, whole) = overlaps_within(&outline, u64::MAX);
        assert!(!flagged && overlaps_within(&outline, whole) == (false, whole));
        let (flagged, work) = overlaps_within(&outline, whole / 2);
        assert!(flagged && work > whole / 2 && work < whole / 2 + whole / 8);
    }

    /// Each contour of `outline` with edges, its points that repeat the one
    /// before them dropped. O(p) for p points.
    fn rings(outline: &Polygons) -> Vec<Vec<P>> {
        let ring = |points: &[P]| {
            let n = points.len();
            let kept = (0..n).filter(|&k| points[k] != points[(k + n - 1) % n]);
            kept.map(|k| points[k]).collect::<Vec<P>>()
        };
        let rings = outline.contours().map(ring);
        rings.filter(|ring| !ring.is_empty()).collect()
    }

    /// The side of the line from `a` to `b` that `c` lies on, as a sign: 1
    /// on its left, 0 on it. O(1).
    fn side(a: P, b: P, c: P) -> i32 {
        let d = |p: P, q: P, k: usize| i128::from(p[k]) - i128::from(q[k]);
        (d(b, a, 0) * d(c, a, 1) - d(b, a, 1) * d(c, a, 0)).signum() as i32
    }

    /// Whether `p` lies on the segment from `a` to `b`. O(1).
    fn on(a: P, b: P, p: P) -> bool {
        let d = |q: P, k: usize| i128::from(p[k]) - i128::from(q[k]);
        side(a, b, p) == 0 && (0..2).all(|k| d(a, k) * d(b, k) <= 0)
    }

    /// Whether any two edges of `rings` cross or touch beyond a point that
    /// consecutive ones share, by testing every pair. O(s²) for s edges.
    fn crossed(rings: &[Vec<P>]) -> bool {
        // Each edge's ends, its contour, its place there, and the contour's
        // count.
        let mut edges = Vec::new();
        for (contour, ring) in rings.iter().enumerate() {
            let n = ring.len();
            edges.extend((0..n).map(|k| (ring[k], ring[(k + 1) % n], contour, k, n)));
        }
        let meet = |i: usize, j: usize| {
            let ((a, b, contour, k, n), (c, d, other, l, _)) = (edges[i], edges[j]);
            if contour == other && k + 1 == l {
                return on(b, a, d) || on(b, d, a);
            }
            if contour == other && k == 0 && l + 1 == n {
                return on(a, b, c) || on(a, c, b);
            }
            on(a, b, c)
                || on(a, b, d)
                || on(c, d, a)
                || on(c, d, b)
                || side(a, b, c) * side(a, b, d) < 0 && side(c, d, a) * side(c, d, b) < 0
        };
        (0..edges.len()).any(|i| (i + 1..edges.len()).any(|j| meet(i, j)))
    }

    /// Whether the windings just inside `rings`, simple and apart, take a
    /// value other than 0 and one sign, each contour's first point tested
    /// against every other by a ray to −y. O(c × s) for c contours of s
    /// edges.
    fn miswinds(rings: &[Vec<P>]) -> bool {
        let edges = |ring: &'_ [P]| -> Vec<(P, P)> {
            let next = ring.iter().cycle().skip(1);
            ring.iter().copied().zip(next.copied()).collect()
        };
        let orientation = |ring: &[P]| {
            let term = |(a, b): (P, P)| {
                i128::from(a[0]) * i128::from(b[1]) - i128::from(b[0]) * i128::from(a[1])
            };
            edges(ring).into_iter().map(term).sum::<i128>().signum()
        };
        let encloses = |ring: &[P], v: P| {
            let below = |(a, b): (P, P)| {
                let (left, right) = if a[0] < b[0] { (a, b) } else { (b, a) };
                left[0] <= v[0] && v[0] < right[0] && side(left, right, v) > 0
            };
            edges(ring).into_iter().filter(|&edge| below(edge)).count() % 2 == 1
        };
        let windings: Vec<i128> = (0..rings.len())
            .map(|i| {
                let around = (0..rings.len())
                    .filter(|&j| j != i && encloses(&rings[j], rings[i][0]))
                    .map(|j| orientation(&rings[j]));
                orientation(&rings[i]) + around.sum::<i128>()
            })
            .collect();
        let takes = |w: i128| windings.contains(&w);
        windings.iter().any(|w| w.abs() > 1) || takes(1) && takes(-1)
    }

    /// The winding number at `p` by summing signed crossings of a ray to
    /// +x, from the reference's point of view: the exact value wherever
    /// `p` lies on no edge. O(s).
    fn winding_at(outline: &Polygons, p: [f64; 2]) -> i64 {
        let mut winding = 0;
        for points in outline.contours() {
            let n = points.len();
            for i in 0..n {
                let [x0, y0] = points[i].map(f64::from);
                let [x1, y1] = points[(i + 1) % n].map(f64::from);
                if (y0 > p[1]) != (y1 > p[1]) {
                    let x = x0 + (p[1] - y0) * (x1 - x0) / (y1 - y0);
                    if x > p[0] {
                        winding += if y1 > y0 { 1 } else { -1 };
                    }
                }
            }
        }
        winding
    }

    /// Checks that `outline` is flagged exactly when the reference flags it.
    /// Whether two of its edges cross or touch, and the flag. O(s²) for s
    /// edges.
    fn check(outline: &Polygons) -> [bool; 2] {
        let rings = rings(outline);
        let crossed = crossed(&rings);
        let expected = crossed || miswinds(&rings);
        assert_eq!(overlaps(outline), expected, "{outline:?}");
        [crossed, expected]
    }

    #[test]
    fn agrees_with_the_reference_on_every_contour_of_up_to_five_points() {
        // On a grid of 3 × 3 points, close together and across the whole
        // 24.8 range: every fold, spike, repeat, and collinear run that so
        // few points can make, contours of two and three points among them.
        for step in [1, 1 << 30] {
            for n in 0..=5 {
                for code in 0..9i32.pow(n) {
                    let point = |k| {
                        let at = code / 9i32.pow(k) % 9;
                        [(at % 3 - 1) * step, (at / 3 - 1) * step]
                    };
                    check(&polygons(&[(0..n).map(point).collect()]));
                }
            }
        }
    }

    #[test]
    fn agrees_with_the_reference_on_contours_at_the_coordinate_limit() {
        // One to three contours of three to five points, whose coordinates
        // are the 24.8 range's ends, the ones beside them, and those about
        // 0: cross products of up to 2⁶², and others so near 0 that only
        // exact arithmetic gives their sign.
        let edge = 1 << 30;
        let places = [-edge, 1 - edge, -1, 0, 1, edge - 1, edge];
        let mut random = Random(0x3c6e_f372_fe94_f82b);
        // Outlines that cross, that wind past one sign, and that are clean.
        let mut seen = [0; 3];
        for _ in 0..60_000 {
            let contours: Vec<Vec<P>> = (0..1 + random.below(3))
                .map(|_| {
                    let n = 3 + random.below(3);
                    let mut place = || places[random.below(7) as usize];
                    (0..n).map(|_| [place(), place()]).collect()
                })
                .collect();
            let [crossed, flagged] = check(&polygons(&contours));
            seen[usize::from(!crossed) + usize::from(!flagged)] += 1;
        }
        assert!(seen.iter().all(|&n| n > 100), "{seen:?}");
    }

    /// Changes one place of `contours`, whose coordinates are even, that
    /// `random` picks: nothing, a fold back to halfway along an edge, a
    /// spike out and back, a repeated point and the first one again as the
    /// last, a point halfway along an edge, or a point moved halfway along
    /// an edge of the next contour. Half of the changed contours then start
    /// beside that place, where their closing edge meets it. O(p) for p
    /// points.
    fn change(random: &mut Random, contours: &mut [Vec<P>]) {
        let halfway = |a: P, b: P| [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
        let place = random.below(contours.len() as u64) as usize;
        let next = contours[(place + 1) % contours.len()].clone();
        let contour = &mut contours[place];
        let k = 1 + random.below(contour.len() as u64 - 1) as usize;
        let [a, b] = [contour[k - 1], contour[k]];
        match random.below(6) {
            0 => {}
            1 => contour.insert(k + 1, halfway(a, b)),
            2 => {
                let out = [b[0] + 2 * random.below(9) as i32 + 2, b[1]];
                contour.splice(k + 1..k + 1, [out, b]);
            }
            3 => {
                contour.insert(k, b);
                contour.push(contour[0]);
            }
            4 => contour.insert(k, halfway(a, b)),
            _ => {
                let l = 1 + random.below(next.len() as u64 - 1) as usize;
                contour[k] = halfway(next[l - 1], next[l]);
            }
        }
        if random.below(2) == 0 {
            let n = contour.len();
            contour.rotate_left((k + random.below(4) as usize) % n);
        }
    }

    #[test]
    fn agrees_with_the_reference_on_outlines_of_every_size_glyphs_have() {
        // One to four polygons about circles, one in another or anywhere,
        // with one change, of 12 to 200 points together.
        let mut random = Random(0xbb67_ae85_84ca_a73b);
        let mut seen = [0; 2];
        for case in 0..2400 {
            let count = 1 + random.below(4);
            let total = 12 + random.below(189);
            let mut contours: Vec<Vec<P>> = (0..count)
                .map(|index| {
                    let n = total * (index + 1) / count - total * index / count;
                    let (centre, radius) = if case % 2 == 0 {
                        ([0.0; 2], 400.0 - 90.0 * index as f64)
                    } else {
                        let centre = [random.below(900) as f64, random.below(900) as f64];
                        (centre, 100.0 + random.below(100) as f64)
                    };
                    let mut points = wobbly(&mut random, centre, radius, n, 2);
                    if index % 2 == 1 || random.below(8) == 0 {
                        points.reverse();
                    }
                    points
                })
                .collect();
            change(&mut random, &mut contours);
            let [_, flagged] = check(&polygons(&contours));
            seen[usize::from(flagged)] += 1;
        }
        assert!(seen.iter().all(|&n| n > 500), "{seen:?}");
    }

    #[test]
    fn agrees_with_the_reference_on_large_outlines() {
        // Outlines of 300 to 600 points with one change: a page of rings,
        // each with a hole in it; rings in rings; and a comb whose teeth
        // end anywhere, all open at once.
        let mut random = Random(0x510e_527f_ade6_82d1);
        let mut seen = [[0; 2]; 3];
        for case in 0..90 {
            let mut contours: Vec<Vec<P>> = match case % 3 {
                0 => (0..25)
                    .flat_map(|k| {
                        let centre = [f64::from(k % 5 * 70), f64::from(k / 5 * 70)];
                        let ring = wobbly(&mut random, centre, 30.0, 12, 2);
                        let mut hole = wobbly(&mut random, centre, 15.0, 8, 2);
                        hole.reverse();
                        [ring, hole]
                    })
                    .collect(),
                1 => (0..30)
                    .map(|k| {
                        let radius = 400.0 - 12.0 * f64::from(k);
                        let mut ring = wobbly(&mut random, [0.0; 2], radius, 16, 2);
                        if k % 2 == 1 {
                            ring.reverse();
                        }
                        ring
                    })
                    .collect(),
                _ => {
                    let mut comb: Vec<P> = (0..300)
                        .map(|k| {
                            let end = 2 * random.below(200) as i32;
                            [4 * k, if k % 2 == 0 { end } else { 2000 - end }]
                        })
                        .collect();
                    comb.extend([[1196, -10], [0, -10]]);
                    vec![comb]
                }
            };
            change(&mut random, &mut contours);
            let [_, flagged] = check(&polygons(&contours));
            seen[case % 3][usize::from(flagged)] += 1;
        }
        assert!(seen.iter().flatten().all(|&n| n > 5), "{seen:?}");
    }

    #[test]
    fn finds_every_crossing_and_touch_on_a_coarse_grid() {
        // Contours on a grid of 5 × 5 points, and some with long runs on
        // one of 64 × 64: shared points, edges along edges, spikes, and
        // collinear runs are common, as are edges that touch at turns.
        let mut random = Random(0x2545_f491_4f6c_dd1d);
        let (mut met, mut apart) = (0, 0);
        for case in 0..60_000 {
            let (side, step, longest) = if case % 4 == 0 {
                (64, 16, 24)
            } else {
                (5, 64, 7)
            };
            let count = 1 + random.below(3) as usize;
            let contours: Vec<Vec<[i32; 2]>> = (0..count)
                .map(|_| {
                    let n = 1 + random.below(longest) as usize;
                    let mut points: Vec<[i32; 2]> = (0..n)
                        .map(|_| {
                            [
                                random.below(side) as i32 * step - 100,
                                random.below(side) as i32 * step - 70,
                            ]
                        })
                        .collect();
                    if random.below(2) == 0 {
                        // Ordered by angle about a grid point: a star,
                        // simple but for collinear and repeated points.
                        let c = [
                            random.below(side) as i32 * step - 100,
                            random.below(side) as i32 * step - 70,
                        ];
                        points.sort_by(|p, q| {
                            let angle =
                                |p: &[i32; 2]| f64::from(p[1] - c[1]).atan2(f64::from(p[0] - c[0]));
                            angle(p).total_cmp(&angle(q))
                        });
                    }
                    points
                })
                .collect();
            if check(&polygons(&contours))[0] {
                met += 1;
            } else {
                apart += 1;
            }
        }
        assert!(met > 20_000 && apart > 10_000, "{met} {apart}");
    }

    #[test]
    fn finds_every_crossing_and_touch_of_long_runs() {
        // Polygons of 20 to 80 points about a circle, rounded to a coarse
        // grid, with every eighth point moved, one to three that often
        // touch, cross, or nest.
        let mut random = Random(0x6a09_e667_f3bc_c909);
        let (mut met, mut apart) = (0, 0);
        for _ in 0..3000 {
            let count = 1 + random.below(3) as usize;
            let contours: Vec<Vec<[i32; 2]>> = (0..count)
                .map(|_| {
                    let n = 20 + random.below(61);
                    let centre = [random.below(40) as f64, random.below(40) as f64];
                    let radius = 10.0 + random.below(30) as f64;
                    wobbly(&mut random, centre, radius, n, 16)
                })
                .collect();
            if check(&polygons(&contours))[0] {
                met += 1;
            } else {
                apart += 1;
            }
        }
        assert!(met > 500 && apart > 500, "{met} {apart}");
    }

    #[test]
    fn agrees_with_brute_force_and_the_winding_on_random_contours() {
        let mut random = Random(0x9e37_79b9_7f4a_7c15);
        let (mut crossed, mut nested, mut clean) = (0, 0, 0);
        for _ in 0..400 {
            // One to four contours: small polygons on a coarse grid, which
            // makes touching and collinear edges common, or regular
            // polygons, which often nest.
            let count = 1 + random.below(4) as usize;
            let contours: Vec<Vec<[i32; 2]>> = (0..count)
                .map(|_| {
                    if random.below(2) == 0 {
                        let n = 3 + random.below(4) as usize;
                        (0..n)
                            .map(|_| [random.below(12) as i32 * 64, random.below(12) as i32 * 64])
                            .collect()
                    } else {
                        let (cx, cy) = (random.below(800) as f64, random.below(800) as f64);
                        let radius = 40.0 + random.below(400) as f64;
                        let n = 3 + random.below(9);
                        let turn = if random.below(2) == 0 { 1.0 } else { -1.0 };
                        (0..n)
                            .map(|i| {
                                let angle = turn * std::f64::consts::TAU * i as f64 / n as f64;
                                [
                                    (cx + radius * angle.cos()).round() as i32,
                                    (cy + radius * angle.sin()).round() as i32,
                                ]
                            })
                            .collect()
                    }
                })
                .collect();
            let outline = polygons(&contours);
            let [crosses, flagged] = check(&outline);
            if crosses {
                crossed += 1;
                assert!(flagged, "a crossing went unseen in {contours:?}");
                continue;
            }
            // Without crossings, the flag says whether the windings take a
            // value other than 0 and one sign, sampled off the edges.
            let mut seen = std::collections::BTreeSet::new();
            for y in 0..170 {
                for x in 0..170 {
                    let p = [
                        x as f64 * 10.0 - 450.0 + 0.371,
                        y as f64 * 10.0 - 450.0 + 0.533,
                    ];
                    seen.insert(winding_at(&outline, p));
                }
            }
            seen.remove(&0);
            let expected = seen.len() > 1 || seen.iter().any(|w| w.abs() > 1);
            assert_eq!(flagged, expected, "windings {seen:?} in {contours:?}");
            if flagged {
                nested += 1;
            } else {
                clean += 1;
            }
        }
        assert!(
            crossed > 50 && nested > 10 && clean > 50,
            "{crossed} {nested} {clean}"
        );
    }
}
