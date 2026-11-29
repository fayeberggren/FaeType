//! The overlap test (`docs/design.md`, Overlapping contours): whether
//! an outline's flattened contours make accumulation count area twice, so
//! its atlas entry must be supersampled.
//!
//! Accumulation is exact when the winding number over the outline takes
//! only 0 and one sign s. On the entry's own 24.8 polygons, with exact
//! integer arithmetic:
//!
//! 1. **Crossings.** A Shamos–Hoey sweep reports whether any two edges
//!    cross or touch, other than consecutive edges of one contour at their
//!    shared point. When no two contours' bounding boxes meet, each
//!    contour is swept alone, for its self-intersections only.
//! 2. **Nesting.** Without crossings the contours nest. For each pair
//!    where one bounding box contains the other, a half-open ray cast from
//!    the inner contour's first point decides containment; a contour's
//!    parent is its smallest container.
//! 3. **Winding.** The winding just inside a contour is its parent's plus
//!    its orientation, the sign of its shoelace area. The outline overlaps
//!    unless every such winding is 0 or one sign s.
//!
//! The sweep's active list, the box comparisons, and the nesting step
//! are quadratic at worst, so the test counts its work as it goes, each
//! part before doing it, and once that would pass its limit answers that
//! the outline overlaps, which is always safe: a supersampled entry is
//! exact for any winding.

use super::flatten::Polygons;

/// The most work one overlap test may spend, as [`overlaps_within`]
/// counts it: 2²⁴. The heaviest glyph of the test data's real fonts at
/// 4096 px per em, a flag of color-fonts' noto_flags CFF build (glyph
/// 1042), spends 1,703,340, mostly sorting the 89,526 sweep events of its
/// 44,763 points.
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

/// An edge: its points in contour order, the same ordered left to right
/// (by x, then y) for the sweep, the least and greatest y of its points,
/// its contour, and its place among the contour's `count` edges.
#[derive(Clone, Copy, Debug)]
struct Edge {
    start: P,
    end: P,
    left: P,
    right: P,
    low: i32,
    high: i32,
    contour: u32,
    index: u32,
    count: u32,
}

impl Edge {
    /// The edge from `start` to `end`, which differ. O(1).
    fn new(start: P, end: P, contour: u32, index: u32, count: u32) -> Edge {
        let (left, right) = if start < end {
            (start, end)
        } else {
            (end, start)
        };
        Edge {
            start,
            end,
            left,
            right,
            low: start[1].min(end[1]),
            high: start[1].max(end[1]),
            contour,
            index,
            count,
        }
    }

    /// Whether `other` follows or precedes it in its contour, and if so
    /// their shared point and the two other ends.
    fn neighbor(&self, other: &Edge) -> Option<(P, P, P)> {
        if self.contour != other.contour {
            return None;
        }
        let next = |index: u32, count: u32| if index + 1 == count { 0 } else { index + 1 };
        if next(self.index, self.count) == other.index {
            Some((self.end, self.start, other.end))
        } else if next(other.index, other.count) == self.index {
            Some((other.end, other.start, self.end))
        } else {
            None
        }
    }
}

/// Whether two edges cross or touch, other than consecutive edges at their
/// shared point, which touch elsewhere only when one folds back along the
/// other; edges whose bounding boxes are apart share no point. O(1).
#[inline(always)]
fn meet(e: &Edge, f: &Edge) -> bool {
    if e.right[0] < f.left[0] || f.right[0] < e.left[0] || e.high < f.low || f.high < e.low {
        return false;
    }
    if let Some((shared, a, b)) = e.neighbor(f) {
        // A two-edge contour has each edge before the other: both ends are
        // shared, and the edges lie on each other.
        if e.count == 2 {
            return true;
        }
        let along = |k: usize| i64::from(a[k]) - i64::from(shared[k]);
        let ahead = |k: usize| i64::from(b[k]) - i64::from(shared[k]);
        return orient(shared, a, b) == 0 && along(0) * ahead(0) + along(1) * ahead(1) > 0;
    }
    let (a, b, c, d) = (e.start, e.end, f.start, f.end);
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
/// the charge that passed the limit. A unit is a point read for the boxes
/// and the edge counts, a pair of boxes compared, a sweep event and a step
/// of its sort ([`sweep_cost`]), charged before any edge is built, an
/// active edge passed at each event, a point of the areas, a box tested
/// as a container, an edge a ray crosses or passes, and a step of sorting
/// the contours and taking their windings. It holds 20 bytes a contour
/// until the sweeps' charge passes, and only then about 72 bytes an edge,
/// 88 where its events take 128 bits, and 76 a contour. O(min(s log s +
/// s × a + c² + k × s, `limit`)) for s edges, at most a active at once in
/// the sweep, c contours, whose bounding boxes are compared pairwise, and
/// k pairs of nested boxes.
pub fn overlaps_within(outline: &Polygons, limit: u64) -> (bool, u64) {
    let mut budget = Budget { spent: 0, limit };
    let overlap = test(outline, &mut budget);
    (overlap, budget.spent)
}

/// [`overlaps_within`]'s test, true once `budget` would pass its limit.
/// O(as for [`overlaps_within`]).
fn test(outline: &Polygons, budget: &mut Budget) -> bool {
    let count = outline.ends.len();
    // The boxes, and the edges of positive length counted, not yet built:
    // all of them, and the sweeps of each contour alone.
    if !budget.charge((outline.points.len() + count) as u64) {
        return true;
    }
    // Each contour's bounding box and edges.
    let mut boxes: Vec<([i32; 4], u32)> = Vec::with_capacity(count);
    let (mut total, mut apart) = (0, 0);
    for points in outline.contours() {
        let mut bounds = [i32::MAX, i32::MAX, i32::MIN, i32::MIN];
        let mut edges = 0;
        let mut last = points.last().copied();
        for &point in points {
            let [x, y] = point;
            bounds = [
                bounds[0].min(x),
                bounds[1].min(y),
                bounds[2].max(x),
                bounds[3].max(y),
            ];
            edges += u32::from(last != Some(point));
            last = Some(point);
        }
        total += u64::from(edges);
        apart += sweep_cost(u64::from(edges));
        boxes.push((bounds, edges));
    }
    // 1. Crossings, all contours together when any two boxes meet.
    let meets =
        |a: &[i32; 4], b: &[i32; 4]| a[0] <= b[2] && b[0] <= a[2] && a[1] <= b[3] && b[1] <= a[3];
    let mut any_meet = false;
    for i in 0..count {
        if !budget.charge((count - i - 1) as u64) {
            return true;
        }
        let a = &boxes[i].0;
        if boxes[i + 1..].iter().any(|(b, _)| meets(a, b)) {
            any_meet = true;
            break;
        }
    }
    // The sweeps' events and their sorts, before any edge is built.
    if !budget.charge(if any_meet { sweep_cost(total) } else { apart }) {
        return true;
    }
    // Each contour's edges in turn, its first point to the next and its
    // last back to the first, those of no length left out.
    let mut edges: Vec<Edge> = Vec::with_capacity(total as usize);
    let mut ranges = Vec::with_capacity(count);
    for ((contour, points), &(_, n)) in outline.contours().enumerate().zip(&boxes) {
        let first = edges.len();
        if let Some(&point) = points.first() {
            let mut start = point;
            for &end in points[1..].iter().chain([&point]) {
                if start != end {
                    let index = (edges.len() - first) as u32;
                    edges.push(Edge::new(start, end, contour as u32, index, n));
                }
                start = end;
            }
        }
        ranges.push(first..edges.len());
    }
    let mut events = Vec::new();
    if any_meet {
        if sweep(&edges, &mut events, budget) {
            return true;
        }
    } else if ranges
        .iter()
        .any(|range| sweep(&edges[range.clone()], &mut events, budget))
    {
        return true;
    }
    // 2. Nesting: the smallest container of each contour, by area.
    if !budget.charge(outline.points.len() as u64) {
        return true;
    }
    let areas: Vec<i64> = outline
        .contours()
        .map(|points| {
            let Some(&first) = points.first() else {
                return 0;
            };
            let mut from = first.map(i64::from);
            let mut area = 0;
            for &point in points[1..].iter().chain([&first]) {
                let [x1, y1] = point.map(i64::from);
                area += from[0] * y1 - x1 * from[1];
                from = [x1, y1];
            }
            area
        })
        .collect();
    let mut parent: Vec<Option<usize>> = vec![None; count];
    for (inner, points) in outline.contours().enumerate() {
        let Some(&v) = points.first() else {
            continue;
        };
        if !budget.charge(count as u64) {
            return true;
        }
        let b = &boxes[inner].0;
        for outer in 0..count {
            let a = &boxes[outer].0;
            let contains =
                outer != inner && a[0] <= b[0] && a[1] <= b[1] && b[2] <= a[2] && b[3] <= a[3];
            if !contains {
                continue;
            }
            let ring = &edges[ranges[outer].clone()];
            if !budget.charge(ring.len() as u64) {
                return true;
            }
            if !inside(ring, v) {
                continue;
            }
            if parent[inner].is_none_or(|current| areas[outer].abs() < areas[current].abs()) {
                parent[inner] = Some(outer);
            }
        }
    }
    // 3. Winding, parents first: containers have the larger areas.
    if !budget.charge(count as u64 * (1 + u64::from(usize::BITS - count.leading_zeros()))) {
        return true;
    }
    let mut order: Vec<usize> = (0..count).collect();
    order.sort_by_key(|&contour| std::cmp::Reverse(areas[contour].abs()));
    let mut winding = vec![0i64; count];
    let mut sign = 0;
    for contour in order {
        let base = parent[contour].map_or(0, |parent| winding[parent]);
        winding[contour] = base + areas[contour].signum();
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

/// Whether the point `v`, on none of `edges`, lies inside them by the
/// half-open ray cast to +x. O(e).
fn inside(edges: &[Edge], v: P) -> bool {
    let mut crossings = 0;
    for edge in edges {
        let (p, q) = (edge.start, edge.end);
        if (p[1] > v[1]) == (q[1] > v[1]) {
            continue;
        }
        // The crossing's x lies right of v: the sign of orient, by the
        // edge's direction.
        let side = orient(p, q, v);
        if (q[1] > p[1]) == (side > 0) {
            crossings += 1;
        }
    }
    crossings % 2 == 1
}

/// The events of a sweep over `edges` edges and the steps of sorting
/// them: 2e (⌊log₂ 2e⌋ + 1) for e edges, besides the 2e events. O(1).
fn sweep_cost(edges: u64) -> u64 {
    let events = 2 * edges;
    events * (1 + u64::from(u64::BITS - events.leading_zeros()))
}

/// The bits a value up to `max` takes. O(1).
fn bits(max: u64) -> u32 {
    u64::BITS - max.leading_zeros()
}

/// Whether any two of `edges` meet, by a Shamos–Hoey sweep from left to
/// right, its events in `events`' allocation: at each event point
/// insertions come before removals, so edges that only touch there are
/// still compared; true too once `budget`, which its caller has charged
/// its events and their sort ([`sweep_cost`]), would pass its limit. Each
/// event is a key that sorts as its point, by x then y, then whether it is
/// a removal, then its edge: in 64 bits relative to the edges' least
/// point where that fits, as for any glyph within an atlas entry, else in
/// 128. O(s log s + min(s × a, limit)).
fn sweep(edges: &[Edge], events: &mut Vec<u64>, budget: &mut Budget) -> bool {
    let Some(first) = edges.first() else {
        return false;
    };
    let (mut x0, mut y0, mut x1, mut y1) = (first.left[0], first.low, first.left[0], first.high);
    for edge in edges {
        (x0, x1) = (x0.min(edge.left[0]), x1.max(edge.right[0]));
        (y0, y1) = (y0.min(edge.low), y1.max(edge.high));
    }
    let span = |low: i32, high: i32| (i64::from(high) - i64::from(low)) as u64;
    let (xbits, ybits) = (bits(span(x0, x1)), bits(span(y0, y1)));
    let ibits = bits(edges.len() as u64);
    if xbits + ybits + 1 + ibits <= u64::BITS {
        let key = |p: P, remove: bool, index: usize| {
            let x = span(x0, p[0]) << (ybits + 1 + ibits);
            let y = span(y0, p[1]) << (1 + ibits);
            x | y | u64::from(remove) << ibits | index as u64
        };
        events.clear();
        events.reserve(2 * edges.len());
        for (index, edge) in edges.iter().enumerate() {
            events.push(key(edge.left, false, index));
            events.push(key(edge.right, true, index));
        }
        events.sort_unstable();
        let mask = (1u64 << ibits) - 1;
        let order = events
            .iter()
            .map(|&key| ((key >> ibits) & 1 == 1, (key & mask) as u32));
        walk(edges, order, budget)
    } else {
        let key = |p: P, remove: bool, index: usize| {
            let x = u128::from(span(x0, p[0])) << 96;
            let y = u128::from(span(y0, p[1])) << 64;
            x | y | u128::from(remove) << 32 | index as u128
        };
        let mut wide: Vec<u128> = Vec::with_capacity(2 * edges.len());
        for (index, edge) in edges.iter().enumerate() {
            wide.push(key(edge.left, false, index));
            wide.push(key(edge.right, true, index));
        }
        wide.sort_unstable();
        let order = wide.iter().map(|&key| ((key >> 32) & 1 == 1, key as u32));
        walk(edges, order, budget)
    }
}

/// [`sweep`]'s walk over its events in `order`, each whether it removes
/// its edge, and the edge. O(e × a) for e events and at most a edges
/// active at once.
fn walk(edges: &[Edge], order: impl Iterator<Item = (bool, u32)>, budget: &mut Budget) -> bool {
    // Active edges from below to above along the sweep line.
    let mut active: Vec<u32> = Vec::new();
    for (remove, index) in order {
        // Finding, inserting, or removing an edge passes the active ones.
        if !budget.charge(active.len() as u64) {
            return true;
        }
        let edge = &edges[index as usize];
        if remove {
            let Some(at) = active.iter().position(|&a| a == index) else {
                continue;
            };
            active.remove(at);
            if at > 0
                && at < active.len()
                && meet(&edges[active[at - 1] as usize], &edges[active[at] as usize])
            {
                return true;
            }
            continue;
        }
        let point = edge.left;
        // Whether active edge `a` lies below the new edge where it starts:
        // `point` left of `a`, or on its line with the new edge's other end
        // left of it; collinear ties go by index. An active edge spans the
        // point's x, so a point above or below all of it is so of its line.
        let below = |a: u32| -> bool {
            let other = &edges[a as usize];
            if point[1] > other.high {
                return true;
            }
            if point[1] < other.low {
                return false;
            }
            let side = orient(other.left, other.right, point);
            if side != 0 {
                return side > 0;
            }
            let side = orient(other.left, other.right, edge.right);
            if side != 0 {
                return side > 0;
            }
            a < index
        };
        let at = active.partition_point(|&a| below(a));
        for neighbor in [at.checked_sub(1), (at < active.len()).then_some(at)]
            .into_iter()
            .flatten()
        {
            if meet(edge, &edges[active[neighbor] as usize]) {
                return true;
            }
        }
        active.insert(at, index);
    }
    false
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

    /// Whether any two edges meet, by testing every pair. O(s²).
    fn brute(outline: &Polygons) -> bool {
        let mut edges = Vec::new();
        for (contour, points) in outline.contours().enumerate() {
            let n = points.len();
            let ends: Vec<(P, P)> = (0..n)
                .map(|index| (points[index], points[(index + 1) % n]))
                .filter(|(start, end)| start != end)
                .collect();
            for (index, &(start, end)) in ends.iter().enumerate() {
                let count = ends.len() as u32;
                edges.push(Edge::new(start, end, contour as u32, index as u32, count));
            }
        }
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

    /// The most one charge of the test on `outline` may be: its sweeps'
    /// events and their sorts, or a row of box comparisons or containers.
    /// O(1).
    fn largest_charge(outline: &Polygons) -> u64 {
        sweep_cost(outline.points.len() as u64).max(outline.ends.len() as u64)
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
        // 2,000 nested squares of alternating direction: clean, but the
        // sweep passes up to 4,000 active edges at each event.
        let rings: Vec<Vec<[i32; 2]>> = (0..2000)
            .map(|i| square(-2 * i, -2 * i, 4 * i + 1, i % 2 == 0))
            .collect();
        stops_at_the_limit(&polygons(&rings));
        // 7,000 triangles apart: the boxes are compared pairwise.
        let apart: Vec<Vec<[i32; 2]>> = (0..7000)
            .map(|i| vec![[20 * i, 0], [20 * i + 10, 0], [20 * i, 10]])
            .collect();
        stops_at_the_limit(&polygons(&apart));
        // 5,000 holes in a square, 50 rows of 100: a cheap sweep, and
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
