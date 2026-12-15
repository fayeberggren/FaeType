//! The overlap test (`docs/design.md`, Overlapping contours): whether
//! an outline's flattened contours make accumulation count area twice, so
//! its atlas entry must be supersampled.
//!
//! Accumulation is exact when the winding number over the outline takes
//! only 0 and one sign s. On the entry's own 24.8 polygons, with exact
//! integer arithmetic:
//!
//! 1. **Chains.** Points are ordered by y, then x. Each contour's edges of
//!    positive length split into monotone chains, the longest runs of
//!    consecutive edges that all rise in that order or all fall, each kept
//!    rising. Two edges of one chain share no point but the one consecutive
//!    edges share, since each spans its own stretch of the order.
//! 2. **Crossings.** A sweep over the chains' y extents pairs every two
//!    whose bounding boxes meet, and walks the two together along the
//!    order, testing each two of their edges whose stretches overlap: a
//!    point two edges share lies in both stretches, so no two edges that
//!    meet go untested. Any two that cross or touch, other than consecutive
//!    edges of one contour at their shared point, set the flag.
//! 3. **Nesting.** Without crossings the contours nest. For each pair where
//!    one bounding box contains the other, a half-open ray cast from the
//!    inner contour's first point decides containment; it crosses at most
//!    one edge of each chain of the outer, found by binary search. A
//!    contour's parent is its smallest container.
//! 4. **Winding.** The winding just inside a contour is its parent's plus
//!    its orientation, the sign of its shoelace area. The outline overlaps
//!    unless every such winding is 0 or one sign s.
//!
//! The sweep's pairs, their walks, and the nesting step are quadratic at
//! worst, so the test counts its work as it goes, each part before doing
//! it, and once that would pass its limit answers that the outline
//! overlaps, which is always safe: a supersampled entry is exact for any
//! winding.

use super::flatten::Polygons;

/// The most work one overlap test may spend, as [`overlaps_within`]
/// counts it: 2²⁴. The heaviest glyph of the test data's real fonts at
/// 4.096 px per em, glyph 12056 of color-fonts' noto_flags CFF build,
/// spends 227.432, about a 74th of it.
pub const MAX_WORK: u64 = 1 << 24;

type P = [i32; 2];

/// The cross product of `b − a` and `c − a`: positive when `c` lies to the
/// left of the line from `a` to `b`. Exact for 24.8 coordinates.
#[inline(always)]
fn orient(a: P, b: P, c: P) -> i64 {
    let d = |p: P, q: P, k: usize| i64::from(p[k]) - i64::from(q[k]);
    d(b, a, 0) * d(c, a, 1) - d(b, a, 1) * d(c, a, 0)
}

/// Whether `p`, collinear with the segment from `a` to `b`, lies on it.
fn within(a: P, b: P, p: P) -> bool {
    a[0].min(b[0]) <= p[0]
        && p[0] <= a[0].max(b[0])
        && a[1].min(b[1]) <= p[1]
        && p[1] <= a[1].max(b[1])
}

/// The sign bit of an `i32`, flipped in a key so that its coordinates
/// compare as unsigned words in the order of the signed values.
const SIGN: u32 = 1 << 31;

/// A point's key: its y in the high word and its x in the low, so keys
/// compare as the points do in the chains' order, by y, then x. O(1).
#[inline(always)]
fn key([x, y]: P) -> u64 {
    u64::from(y as u32 ^ SIGN) << 32 | u64::from(x as u32 ^ SIGN)
}

/// The point of `key`. O(1).
#[inline(always)]
fn point(key: u64) -> P {
    [
        (key as u32 ^ SIGN) as i32,
        ((key >> 32) as u32 ^ SIGN) as i32,
    ]
}

/// A monotone chain: the keys of its points in rising order at
/// `start..end` of the test's keys, its least and greatest x as keys'
/// low words, its least and greatest y as their high words, and the
/// chains of its contour that share its first point and its last.
#[derive(Clone, Copy, Debug)]
struct Chain {
    start: u32,
    end: u32,
    x0: u32,
    x1: u32,
    y0: u32,
    y1: u32,
    low: u32,
    high: u32,
}

/// A contour: its first point, its shoelace area, doubled, which reaches
/// 2⁶³ for a contour round the whole 24.8 range, its chains' range in the
/// test's chains, its edges of positive length, and the box of its points
/// in keys' words, empty without edges.
struct Contour {
    first: Option<P>,
    area: i128,
    chains: (u32, u32),
    edges: u32,
    bounds: [u32; 4],
}

/// The test's work so far, and the most it may spend.
struct Budget {
    spent: u64,
    limit: u64,
}

impl Budget {
    /// Counts `units` before they are done: false once that passes the
    /// limit. O(1).
    #[inline(always)]
    fn charge(&mut self, units: u64) -> bool {
        self.spent = self.spent.saturating_add(units);
        self.spent <= self.limit
    }
}

/// Whether `outline`'s contours overlap, within [`MAX_WORK`]. O(min(w,
/// [`MAX_WORK`])) for the w units [`overlaps_within`] counts.
pub fn overlaps(outline: &Polygons) -> bool {
    overlaps_within(outline, MAX_WORK).0
}

/// Whether `outline`'s contours overlap, true too once the test's work
/// would pass `limit`, and the work it spent, a stopped test's including
/// the charge that passed the limit. A unit is a point or a contour read
/// for the chains and areas, a step of sorting the chains by their least
/// y ([`sort_cost`]), an active chain the sweep passes at each chain, a
/// step of the binary searches that bound a walk of two long chains and
/// an edge the walk may pass, a box tested as a container, a chain a
/// containment ray passes with the steps of its search, and a step of
/// sorting the contours and taking their windings. It holds 16 bytes a
/// point, about 88 a contour, and about 56 a chain, which the points read
/// bound. O(min(s + k log k + k × a + w + c² + n × k' log s, `limit`)) for
/// s edges, k chains, at most a whose y extents span one y, the w edges of
/// their walks, c contours, and n pairs of nested boxes whose outer has k'
/// chains.
pub fn overlaps_within(outline: &Polygons, limit: u64) -> (bool, u64) {
    let mut budget = Budget { spent: 0, limit };
    let overlap = test(outline, &mut budget);
    (overlap, budget.spent)
}

/// The steps of sorting `n` items, counted as n (⌊log₂ n⌋ + 2). O(1).
fn sort_cost(n: u64) -> u64 {
    n * (1 + u64::from(bits(n)))
}

/// The bits a value up to `max` takes. O(1).
fn bits(max: u64) -> u32 {
    u64::BITS - max.leading_zeros()
}

/// [`overlaps_within`]'s test, true once `budget` would pass its limit.
/// O(as for [`overlaps_within`]).
fn test(outline: &Polygons, budget: &mut Budget) -> bool {
    if !budget.charge((outline.points.len() + outline.ends.len()) as u64) {
        return true;
    }
    match shape(outline) {
        Some(shape) => crossing(&shape, budget) || miswound(&shape, budget),
        // Two edges, there and back, lie on each other.
        None => true,
    }
}

/// An outline's monotone chains, their keys, and its contours.
struct Shape {
    keys: Vec<u64>,
    chains: Vec<Chain>,
    contours: Vec<Contour>,
}

/// 1. The chains of `outline`, with each contour's area and box; `None`
///    when a contour has two edges, which lie on each other. O(p) for p
///    points.
fn shape(outline: &Polygons) -> Option<Shape> {
    let points = outline.points.len();
    // A contour of n points takes at most 2n + 1 keys: its ring, closed,
    // and each falling chain copied with the point it shares.
    let mut keys = Vec::with_capacity(2 * points + outline.ends.len());
    let mut chains: Vec<Chain> = Vec::with_capacity(points.min(64));
    let mut contours = Vec::with_capacity(outline.ends.len());
    for contour in outline.contours() {
        let first_chain = chains.len() as u32;
        let (area, edges) = chain(contour, &mut keys, &mut chains)?;
        let mut bounds = [u32::MAX, u32::MAX, 0, 0];
        for chain in &chains[first_chain as usize..] {
            bounds = [
                bounds[0].min(chain.x0),
                bounds[1].min(chain.y0),
                bounds[2].max(chain.x1),
                bounds[3].max(chain.y1),
            ];
        }
        contours.push(Contour {
            first: contour.first().copied(),
            area,
            chains: (first_chain, chains.len() as u32),
            edges,
            bounds,
        });
    }
    Some(Shape {
        keys,
        chains,
        contours,
    })
}

/// 2. Whether two edges of `shape` cross or touch, other than consecutive
///    edges of a contour at their shared point, by a sweep down the
///    chains' least y that walks each chain with those before it that
///    reach its y and whose boxes meet its; true too once `budget` would
///    pass its limit. O(k log k + k × a + w) for k chains, at most a
///    spanning one y, and the w edges of their walks.
fn crossing(shape: &Shape, budget: &mut Budget) -> bool {
    let Shape { keys, chains, .. } = shape;
    if !budget.charge(sort_cost(chains.len() as u64)) {
        return true;
    }
    let mut order: Vec<u64> = chains
        .iter()
        .enumerate()
        .map(|(index, chain)| u64::from(chain.y0) << 32 | index as u64)
        .collect();
    order.sort_unstable();
    // Each active chain's greatest y, least and greatest x, and index.
    let mut active: Vec<[u32; 4]> = Vec::with_capacity(chains.len().min(64));
    for &entry in &order {
        let index = entry as u32;
        let chain = chains[index as usize];
        if !budget.charge(active.len() as u64) {
            return true;
        }
        let mut at = 0;
        while at < active.len() {
            let [y1, x0, x1, other] = active[at];
            if y1 < chain.y0 {
                active.swap_remove(at);
                continue;
            }
            if x0 <= chain.x1 && chain.x0 <= x1 {
                let with = &chains[other as usize];
                let ka = &keys[with.start as usize..with.end as usize];
                let kb = &keys[chain.start as usize..chain.end as usize];
                if walk(ka, kb, with.low == index, with.high == index, budget) {
                    return true;
                }
            }
            at += 1;
        }
        active.push([chain.y1, chain.x0, chain.x1, index]);
    }
    false
}

/// 3–4. Whether the windings just inside `shape`'s contours, which nest
///    without crossings, take a value other than 0 and one sign; true too
///    once `budget` would pass its limit. O(c² + n × k' log e) for c
///    contours and n pairs of nested boxes whose outer has k' chains of e
///    points at most.
fn miswound(shape: &Shape, budget: &mut Budget) -> bool {
    let Shape {
        keys,
        chains,
        contours,
    } = shape;
    let count = contours.len();
    // 3. Nesting: the smallest container of each contour, by area.
    let mut parent: Vec<Option<usize>> = vec![None; count];
    for (inner, contour) in contours.iter().enumerate() {
        let Some(v) = contour.first else {
            continue;
        };
        if !budget.charge(count as u64) {
            return true;
        }
        // The inner contour's box; a single point without edges.
        let b = if contour.edges > 0 {
            contour.bounds
        } else {
            let k = key(v);
            let [x, y] = [k as u32, (k >> 32) as u32];
            [x, y, x, y]
        };
        for (outer, container) in contours.iter().enumerate() {
            let a = &container.bounds;
            let contains =
                outer != inner && a[0] <= b[0] && a[1] <= b[1] && b[2] <= a[2] && b[3] <= a[3];
            if !contains {
                continue;
            }
            let (first, end) = container.chains;
            let rays = u64::from(end - first) * (1 + u64::from(bits(container.edges.into())));
            if !budget.charge(rays) {
                return true;
            }
            if !inside(keys, &chains[first as usize..end as usize], v) {
                continue;
            }
            if parent[inner]
                .is_none_or(|current| container.area.abs() < contours[current].area.abs())
            {
                parent[inner] = Some(outer);
            }
        }
    }
    // 4. Winding, parents first: containers have the larger areas.
    if !budget.charge(sort_cost(count as u64)) {
        return true;
    }
    let mut order: Vec<usize> = (0..count).collect();
    order.sort_by_key(|&contour| std::cmp::Reverse(contours[contour].area.abs()));
    let mut winding = vec![0i64; count];
    let mut sign = 0;
    for contour in order {
        let base = parent[contour].map_or(0, |parent| winding[parent]);
        winding[contour] = base + contours[contour].area.signum() as i64;
        match winding[contour] {
            0 => {}
            w if w.abs() > 1 => return true,
            w if sign == 0 => sign = w,
            w if w != sign => return true,
            _ => {}
        }
    }
    false
}

/// Appends the monotone chains of `contour`, closed from its last point
/// back to its first, to `chains`, linked to the chains beside them, and
/// their keys in rising order to `keys`; its doubled shoelace area and
/// its edges of positive length, or `None` for a contour of two, which
/// lies on itself. O(p) for p points.
fn chain(contour: &[P], keys: &mut Vec<u64>, chains: &mut Vec<Chain>) -> Option<(i128, u32)> {
    let Some((&first, rest)) = contour.split_first() else {
        return Some((0, 0));
    };
    let mut area = 0i128;
    let mut from = first;
    for &to in rest {
        area += i128::from(cross(from, to));
        from = to;
    }
    area += i128::from(cross(from, first));
    // The ring of distinct consecutive points' keys, at the end of `keys`.
    let base = keys.len();
    let mut last = key(first);
    keys.push(last);
    for &point in rest {
        let k = key(point);
        if k != last {
            keys.push(k);
            last = k;
        }
    }
    // The last point repeating the first closes on no edge.
    if keys.len() - base > 1 && keys[base] == last {
        keys.pop();
    }
    let n = keys.len() - base;
    match n {
        1 => {
            keys.truncate(base);
            return Some((area, 0));
        }
        2 => return None,
        _ => {}
    }
    // Turned to start at a point where the direction turns, which a closed
    // contour has, its edges neither all rising in the order nor all
    // falling, and closed by that point again.
    let ring = &mut keys[base..];
    let first_up = ring[1] > ring[0];
    let mut turn = 1;
    while turn < n - 1 && (ring[turn + 1] > ring[turn]) == first_up {
        turn += 1;
    }
    ring.rotate_left(turn);
    keys.push(keys[base]);
    // Each run of edges rising alike or falling alike a chain: a rising
    // one in place, a falling one copied, reversed.
    let end = keys.len() - 1;
    let first_chain = chains.len();
    let rose = keys[base + 1] > keys[base];
    let mut up = rose;
    let mut start = base;
    for at in base + 1..end {
        let next = keys[at + 1] > keys[at];
        if next != up {
            close(keys, chains, start..at + 1, up);
            (start, up) = (at, next);
        }
    }
    close(keys, chains, start..end + 1, up);
    // Each chain ends where the next starts: at its last point and the
    // next's when it rises, else at its first and the next's.
    let count = chains.len() - first_chain;
    for j in 0..count {
        let (this, next) = (
            first_chain + j,
            first_chain + if j + 1 == count { 0 } else { j + 1 },
        );
        if (j % 2 == 0) == rose {
            chains[this].high = next as u32;
            chains[next].high = this as u32;
        } else {
            chains[this].low = next as u32;
            chains[next].low = this as u32;
        }
    }
    Some((area, n as u32))
}

/// The shoelace term of the edge from `a` to `b`. O(1).
#[inline(always)]
fn cross(a: P, b: P) -> i64 {
    i64::from(a[0]) * i64::from(b[1]) - i64::from(b[0]) * i64::from(a[1])
}

/// Ends the chain of the keys at `run`, in contour order, rising when
/// `up`, else copied to the end of `keys` reversed. O(e) for its e edges.
fn close(keys: &mut Vec<u64>, chains: &mut Vec<Chain>, run: std::ops::Range<usize>, up: bool) {
    let (start, end) = if up {
        (run.start, run.end)
    } else {
        let start = keys.len();
        for at in run.rev() {
            let k = keys[at];
            keys.push(k);
        }
        (start, keys.len())
    };
    let points = &keys[start..end];
    let (mut x0, mut x1) = (u32::MAX, 0);
    for &k in points {
        (x0, x1) = (x0.min(k as u32), x1.max(k as u32));
    }
    chains.push(Chain {
        start: start as u32,
        end: end as u32,
        x0,
        x1,
        y0: (points[0] >> 32) as u32,
        y1: (points[points.len() - 1] >> 32) as u32,
        low: 0,
        high: 0,
    });
}

/// The longest chains, in edges together, a walk passes from their first
/// edges, rather than bounding its stretch by binary search.
const SHORT: usize = 16;

/// Whether an edge of the chain of keys `ka` meets one of the chain of
/// keys `kb`, their first edges consecutive in their contour when `low`
/// and their last when `high`, walking the two together along the order
/// through the stretch both span and testing each two edges whose
/// stretches overlap; true too once `budget` would pass its limit. O(log e
/// + w) for e edges of the two and the w edges the walk passes.
#[inline(always)]
fn walk(ka: &[u64], kb: &[u64], low: bool, high: bool, budget: &mut Budget) -> bool {
    let (na, nb) = (ka.len() - 1, kb.len() - 1);
    let (lo, hi) = (ka[0].max(kb[0]), ka[na].min(kb[nb]));
    if lo > hi {
        return false;
    }
    if na + nb > SHORT {
        return walk_long(ka, kb, low, high, budget);
    }
    if !budget.charge((na + nb) as u64) {
        return true;
    }
    // From the first edge of each that reaches `lo`.
    let mut i = 0;
    while ka[i + 1] < lo {
        i += 1;
    }
    let mut j = 0;
    while kb[j + 1] < lo {
        j += 1;
    }
    merge(ka, kb, i, j, hi, low, high)
}

/// [`walk`] of chains of more than [`SHORT`] edges together, the stretch
/// both span found by binary search. O(log e + w).
#[inline(never)]
fn walk_long(ka: &[u64], kb: &[u64], low: bool, high: bool, budget: &mut Budget) -> bool {
    let (na, nb) = (ka.len() - 1, kb.len() - 1);
    let (lo, hi) = (ka[0].max(kb[0]), ka[na].min(kb[nb]));
    if !budget.charge(2 * u64::from(bits(na as u64) + bits(nb as u64))) {
        return true;
    }
    let i = ka[1..].partition_point(|&k| k < lo);
    let j = kb[1..].partition_point(|&k| k < lo);
    let i1 = ka[..na].partition_point(|&k| k <= hi);
    let j1 = kb[..nb].partition_point(|&k| k <= hi);
    if !budget.charge((i1 - i + j1 - j) as u64) {
        return true;
    }
    merge(ka, kb, i, j, hi, low, high)
}

/// The walk of [`walk`] from edge `i` of the chain of keys `ka` and edge
/// `j` of `kb` through the edges that start by `hi`. O(w) for the w edges
/// it passes.
#[inline(always)]
fn merge(
    ka: &[u64],
    kb: &[u64],
    mut i: usize,
    mut j: usize,
    hi: u64,
    low: bool,
    high: bool,
) -> bool {
    let (na, nb) = (ka.len() - 1, kb.len() - 1);
    let (mut a0, mut a1, mut b0, mut b1) = (ka[i], ka[i + 1], kb[j], kb[j + 1]);
    loop {
        if a0 <= b1 && b0 <= a1 && !apart(a0, a1, b0, b1) {
            let ends = [low && i == 0 && j == 0, high && i == na - 1 && j == nb - 1];
            if meet(a0, a1, b0, b1, ends) {
                return true;
            }
        }
        // The edge that ends first gives way to its chain's next. Two that
        // end at one point meet there, so the walk has returned, unless
        // they are their chains' last edges, consecutive at the point both
        // chains end at.
        if b1 < a1 {
            j += 1;
            if j == nb || b1 > hi {
                return false;
            }
            (b0, b1) = (b1, kb[j + 1]);
            continue;
        }
        i += 1;
        if i == na || a1 > hi {
            return false;
        }
        (a0, a1) = (a1, ka[i + 1]);
    }
}

/// Whether the edges between keys `a0` and `a1` and between `b0` and `b1`
/// lie apart in x. O(1).
#[inline(always)]
fn apart(a0: u64, a1: u64, b0: u64, b1: u64) -> bool {
    let (a0, a1, b0, b1) = (a0 as u32, a1 as u32, b0 as u32, b1 as u32);
    a0.max(a1) < b0.min(b1) || b0.max(b1) < a0.min(a1)
}

/// Whether the edge between keys `a0` and `a1` and the edge between `b0`
/// and `b1`, of two chains, cross or touch, other than consecutive edges
/// at their shared point, which touch elsewhere only when one folds back
/// along the other: their chains' first edges when `ends[0]`, which share
/// `a0`, and their last when `ends[1]`, which share `a1`. O(1).
#[inline(never)]
fn meet(a0: u64, a1: u64, b0: u64, b1: u64, ends: [bool; 2]) -> bool {
    if ends[0] {
        return folds(point(a0), point(a1), point(b1));
    }
    if ends[1] {
        return folds(point(a1), point(a0), point(b0));
    }
    crosses(point(a0), point(a1), point(b0), point(b1))
}

/// Whether the edges from `shared` to `a` and to `b` lie along each other:
/// collinear, and heading the same way along an axis both move along,
/// compared by sign, as their directions' dot product reaches 2⁶³ in the
/// 24.8 range. O(1).
fn folds(shared: P, a: P, b: P) -> bool {
    let way = |p: P, k: usize| (i64::from(p[k]) - i64::from(shared[k])).signum();
    orient(shared, a, b) == 0 && way(a, 0) * way(b, 0) + way(a, 1) * way(b, 1) > 0
}

/// Whether the segments from `a` to `b` and from `c` to `d` cross or
/// touch. O(1).
fn crosses(a: P, b: P, c: P, d: P) -> bool {
    let (d1, d2) = (orient(c, d, a), orient(c, d, b));
    let (d3, d4) = (orient(a, b, c), orient(a, b, d));
    if ((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) && ((d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0)) {
        return true;
    }
    (d1 == 0 && within(c, d, a))
        || (d2 == 0 && within(c, d, b))
        || (d3 == 0 && within(a, b, c))
        || (d4 == 0 && within(a, b, d))
}

/// Whether the point `v`, on none of `chains`' edges, lies inside them by
/// the half-open ray cast to +x: each chain's y rises along it, so at most
/// one of its edges has one end at or above `v`'s y and the other below,
/// the one the ray may cross. O(k log e) for k chains of e points at most.
fn inside(keys: &[u64], chains: &[Chain], v: P) -> bool {
    let row = v[1] as u32 ^ SIGN;
    let mut crossings = 0u32;
    for chain in chains {
        if chain.y0 > row || chain.y1 <= row {
            continue;
        }
        let points = &keys[chain.start as usize..chain.end as usize];
        let t = points.partition_point(|&k| (k >> 32) as u32 <= row);
        // The crossing's x lies right of v when v lies left of the edge
        // rising from p to q.
        let (p, q) = (point(points[t - 1]), point(points[t]));
        crossings += u32::from(orient(p, q, v) > 0);
    }
    crossings % 2 == 1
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
    }

    #[test]
    fn signs_a_contour_round_the_whole_coordinate_range() {
        // A square from −2³⁰ to 2³⁰, flattening's 24.8 limit, has a doubled
        // area of 2⁶³: an island inside it the same way winds twice.
        let edge = 1 << 30;
        for clockwise in [false, true] {
            let mut whole = vec![[-edge, -edge], [edge, -edge], [edge, edge], [-edge, edge]];
            if !clockwise {
                whole.reverse();
            }
            let outline = polygons(&[whole, square(-10, -10, 20, clockwise)]);
            assert!(overlaps(&outline));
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

    /// Whether any two edges cross or touch, other than consecutive edges
    /// of a contour at their shared point, which meet only folding back, by
    /// testing every pair. O(s²).
    fn brute(outline: &Polygons) -> bool {
        // Each edge of positive length, its contour, its place there, and
        // the contour's count.
        let mut edges = Vec::new();
        for (contour, points) in outline.contours().enumerate() {
            let n = points.len();
            let ends: Vec<(P, P)> = (0..n)
                .map(|index| (points[index], points[(index + 1) % n]))
                .filter(|(start, end)| start != end)
                .collect();
            for (index, &(start, end)) in ends.iter().enumerate() {
                edges.push((start, end, contour, index, ends.len()));
            }
        }
        let meet = |e: &(P, P, usize, usize, usize), f: &(P, P, usize, usize, usize)| {
            let ((a, b, contour, index, count), (c, d, other, at, _)) = (*e, *f);
            if contour == other && count == 2 {
                return true;
            }
            if contour == other && (index + 1) % count == at {
                return folds(b, a, d);
            }
            if contour == other && (at + 1) % count == index {
                return folds(a, b, c);
            }
            crosses(a, b, c, d)
        };
        (0..edges.len()).any(|i| (i + 1..edges.len()).any(|j| meet(&edges[i], &edges[j])))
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

    /// The most one charge of the test on `outline` may be: the sort of
    /// its chains, at most one an edge, or the rays a container's chains
    /// take, or a row of box comparisons. O(1).
    fn largest_charge(outline: &Polygons) -> u64 {
        sort_cost(outline.points.len() as u64).max(outline.ends.len() as u64)
    }

    /// Checks that the test on the clean `outline` passes [`MAX_WORK`]
    /// when unbounded, and within it stops one charge past it, flagged.
    fn stops_at_the_limit(outline: &Polygons) {
        let (flagged, total) = overlaps_within(outline, u64::MAX);
        assert!(!flagged && total > MAX_WORK, "{total}");
        let (flagged, spent) = overlaps_within(outline, MAX_WORK);
        assert!(flagged);
        assert!(spent > MAX_WORK && spent <= MAX_WORK + largest_charge(outline));
        assert!(overlaps(outline));
    }

    #[test]
    fn flags_outlines_whose_test_passes_its_work_limit() {
        // 2.000 nested squares of alternating direction: clean, but the
        // sweep passes up to 4.000 active chains at each chain.
        let rings: Vec<Vec<[i32; 2]>> = (0..2000)
            .map(|i| square(-2 * i, -2 * i, 4 * i + 1, i % 2 == 0))
            .collect();
        stops_at_the_limit(&polygons(&rings));
        // 7.000 triangles apart: the boxes are compared pairwise.
        let apart: Vec<Vec<[i32; 2]>> = (0..7000)
            .map(|i| vec![[20 * i, 0], [20 * i + 10, 0], [20 * i, 10]])
            .collect();
        stops_at_the_limit(&polygons(&apart));
        // 5.000 holes in a square, 50 rows of 100: a cheap sweep, and
        // each hole's box tested against every contour's.
        let mut holes = vec![square(0, 0, 2100, true)];
        for row in 0..50 {
            for column in 0..100 {
                let (x, y) = (20 + 20 * column, 20 + 40 * row);
                holes.push(vec![[x, y], [x, y + 10], [x + 10, y]]);
            }
        }
        stops_at_the_limit(&polygons(&holes));
    }

    /// The crossing phase alone: whether any two edges meet, a contour of
    /// two edges included. O(as for [`crossing`]).
    fn crossing_alone(outline: &Polygons) -> bool {
        let mut budget = Budget {
            spent: 0,
            limit: u64::MAX,
        };
        shape(outline).is_none_or(|shape| crossing(&shape, &mut budget))
    }

    #[test]
    fn finds_every_crossing_and_touch_on_a_coarse_grid() {
        // Contours on a grid of 5 × 5 points, and some with long chains on
        // one of 64 × 64: shared points, edges along edges, spikes, and
        // collinear runs are common, as are chains that touch at turns.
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
            let outline = polygons(&contours);
            let expected = brute(&outline);
            assert_eq!(crossing_alone(&outline), expected, "{contours:?}");
            if expected {
                met += 1;
            } else {
                apart += 1;
            }
        }
        assert!(met > 20_000 && apart > 10_000, "{met} {apart}");
    }

    #[test]
    fn finds_every_crossing_and_touch_of_long_chains() {
        // Polygons of 20 to 80 points about a circle, rounded to a coarse
        // grid, with every eighth point moved, one to three that often
        // touch, cross, or nest: each half of one is a chain long enough
        // for its walks to find their stretch by binary search.
        let mut random = Random(0x6a09_e667_f3bc_c909);
        let (mut met, mut apart) = (0, 0);
        for _ in 0..3000 {
            let count = 1 + random.below(3) as usize;
            let contours: Vec<Vec<[i32; 2]>> = (0..count)
                .map(|_| {
                    let n = 20 + random.below(61);
                    let (cx, cy) = (random.below(40) as f64, random.below(40) as f64);
                    let radius = 10.0 + random.below(30) as f64;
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
                                (cx + r * angle.cos()).round() as i32 * 16,
                                (cy + r * angle.sin()).round() as i32 * 16,
                            ]
                        })
                        .collect()
                })
                .collect();
            let outline = polygons(&contours);
            let expected = brute(&outline);
            assert_eq!(crossing_alone(&outline), expected, "{contours:?}");
            if expected {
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
            let crosses = brute(&outline);
            let flagged = overlaps(&outline);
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
