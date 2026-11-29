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

type P = [i64; 2];

/// The cross product of `b − a` and `c − a`: positive when `c` lies to the
/// left of the line from `a` to `b`. Exact for 24.8 coordinates.
fn orient(a: P, b: P, c: P) -> i64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

/// Whether `p`, collinear with the segment from `a` to `b`, lies on it.
fn within(a: P, b: P, p: P) -> bool {
    a[0].min(b[0]) <= p[0]
        && p[0] <= a[0].max(b[0])
        && a[1].min(b[1]) <= p[1]
        && p[1] <= a[1].max(b[1])
}

/// An edge: its points in contour order, the same ordered left to right
/// (by x, then y) for the sweep, its contour, and its place there.
#[derive(Clone, Copy, Debug)]
struct Edge {
    start: P,
    end: P,
    left: P,
    right: P,
    contour: u32,
    index: u32,
    count: u32,
}

impl Edge {
    /// Whether `other` follows or precedes it in its contour, and if so
    /// their shared point and the two other ends.
    fn neighbor(&self, other: &Edge) -> Option<(P, P, P)> {
        if self.contour != other.contour {
            return None;
        }
        if (self.index + 1) % self.count == other.index {
            Some((self.end, self.start, other.end))
        } else if (other.index + 1) % other.count == self.index {
            Some((other.end, other.start, self.end))
        } else {
            None
        }
    }
}

/// Whether two edges cross or touch, other than consecutive edges at their
/// shared point, which touch elsewhere only when one folds back along the
/// other. O(1).
fn meet(e: &Edge, f: &Edge) -> bool {
    if let Some((shared, a, b)) = e.neighbor(f) {
        // A two-edge contour has each edge before the other: both ends are
        // shared, and the edges lie on each other.
        if e.count == 2 {
            return true;
        }
        let along =
            (a[0] - shared[0]) * (b[0] - shared[0]) + (a[1] - shared[1]) * (b[1] - shared[1]);
        return orient(shared, a, b) == 0 && along > 0;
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
/// the contours and taking their windings. It holds 16 bytes a contour
/// until the sweeps' charge passes, and only then about 128 bytes an edge
/// and 72 a contour. O(min(s log s + s × a + c² + k × s, `limit`)) for s
/// edges, at most a active at once in the sweep, c contours, whose
/// bounding boxes are compared pairwise, and k pairs of nested boxes.
pub fn overlaps_within(outline: &Polygons, limit: u64) -> (bool, u64) {
    let mut budget = Budget { spent: 0, limit };
    let overlap = test(outline, &mut budget);
    (overlap, budget.spent)
}

/// [`overlaps_within`]'s test, true once `budget` would pass its limit.
/// O(as for [`overlaps_within`]).
fn test(outline: &Polygons, budget: &mut Budget) -> bool {
    let contours = outline.ends.len();
    // The boxes, and the edges of positive length counted, not yet built:
    // all of them, and the sweeps of each contour alone.
    if !budget.charge((outline.points.len() + contours) as u64) {
        return true;
    }
    let mut boxes: Vec<[i32; 4]> = Vec::with_capacity(contours);
    let (mut total, mut apart) = (0, 0);
    for points in outline.contours() {
        let n = points.len();
        let edges = (0..n).filter(|&i| points[i] != points[(i + 1) % n]).count() as u64;
        total += edges;
        apart += sweep_cost(edges);
        boxes.push(points.iter().fold(
            [i32::MAX, i32::MAX, i32::MIN, i32::MIN],
            |[x0, y0, x1, y1], &[x, y]| [x0.min(x), y0.min(y), x1.max(x), y1.max(y)],
        ));
    }
    // 1. Crossings, all contours together when any two boxes meet.
    let meets =
        |a: &[i32; 4], b: &[i32; 4]| a[0] <= b[2] && b[0] <= a[2] && a[1] <= b[3] && b[1] <= a[3];
    let mut any_meet = false;
    for i in 0..contours {
        if !budget.charge((contours - i - 1) as u64) {
            return true;
        }
        if (i + 1..contours).any(|j| meets(&boxes[i], &boxes[j])) {
            any_meet = true;
            break;
        }
    }
    // The sweeps' events and their sorts, before any edge is built.
    if !budget.charge(if any_meet { sweep_cost(total) } else { apart }) {
        return true;
    }
    let mut edges: Vec<Edge> = Vec::with_capacity(total as usize);
    let mut ranges = Vec::with_capacity(contours);
    for (contour, points) in outline.contours().enumerate() {
        let first = edges.len();
        let n = points.len();
        for index in 0..n {
            let start = points[index].map(i64::from);
            let end = points[(index + 1) % n].map(i64::from);
            if start == end {
                continue;
            }
            let (left, right) = if start < end {
                (start, end)
            } else {
                (end, start)
            };
            edges.push(Edge {
                start,
                end,
                left,
                right,
                contour: contour as u32,
                index: 0,
                count: 0,
            });
        }
        let count = (edges.len() - first) as u32;
        for (index, edge) in edges[first..].iter_mut().enumerate() {
            edge.index = index as u32;
            edge.count = count;
        }
        ranges.push(first..edges.len());
    }
    if any_meet {
        if sweep(&edges, budget) {
            return true;
        }
    } else if ranges
        .iter()
        .any(|range| sweep(&edges[range.clone()], budget))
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
            let n = points.len();
            (0..n)
                .map(|i| {
                    let [x0, y0] = points[i].map(i64::from);
                    let [x1, y1] = points[(i + 1) % n].map(i64::from);
                    x0 * y1 - x1 * y0
                })
                .sum()
        })
        .collect();
    let mut parent: Vec<Option<usize>> = vec![None; contours];
    for (inner, points) in outline.contours().enumerate() {
        let Some(&first) = points.first() else {
            continue;
        };
        if !budget.charge(contours as u64) {
            return true;
        }
        let v = first.map(i64::from);
        for outer in 0..contours {
            let (a, b) = (&boxes[outer], &boxes[inner]);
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
    if !budget.charge(contours as u64 * (1 + u64::from(usize::BITS - contours.leading_zeros()))) {
        return true;
    }
    let mut order: Vec<usize> = (0..contours).collect();
    order.sort_by_key(|&contour| std::cmp::Reverse(areas[contour].abs()));
    let mut winding = vec![0i64; contours];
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

/// Whether any two of `edges` meet, by a Shamos–Hoey sweep from left to
/// right: at each event point insertions come before removals, so edges
/// that only touch there are still compared; true too once `budget`, which
/// its caller has charged its events and their sort ([`sweep_cost`]),
/// would pass its limit. O(s log s + min(s × a, limit)).
fn sweep(edges: &[Edge], budget: &mut Budget) -> bool {
    // Events: the edge, and whether it is removed, at its left or right
    // point.
    let mut events: Vec<(P, bool, u32)> = Vec::with_capacity(2 * edges.len());
    for (index, edge) in edges.iter().enumerate() {
        events.push((edge.left, false, index as u32));
        events.push((edge.right, true, index as u32));
    }
    events.sort_unstable();
    // Active edges from below to above along the sweep line.
    let mut active: Vec<u32> = Vec::new();
    for (point, remove, index) in events {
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
        // Whether active edge `a` lies below the new edge where it starts:
        // `point` left of `a`, or on its line with the new edge's other end
        // left of it; collinear ties go by index.
        let below = |a: u32| -> bool {
            let other = &edges[a as usize];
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
            let first = edges.len();
            for index in 0..n {
                let start = points[index].map(i64::from);
                let end = points[(index + 1) % n].map(i64::from);
                if start != end {
                    let (left, right) = if start < end {
                        (start, end)
                    } else {
                        (end, start)
                    };
                    edges.push(Edge {
                        start,
                        end,
                        left,
                        right,
                        contour: contour as u32,
                        index: 0,
                        count: 0,
                    });
                }
            }
            let count = (edges.len() - first) as u32;
            for (index, edge) in edges[first..].iter_mut().enumerate() {
                edge.index = index as u32;
                edge.count = count;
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
