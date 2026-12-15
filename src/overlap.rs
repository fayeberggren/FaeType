//! The overlap test (`docs/design.md`, Overlapping contours): whether
//! an outline's flattened contours make accumulation count area twice, so
//! its atlas entry must be supersampled.
//!
//! Accumulation is exact when the winding number over the outline takes
//! only 0 and one sign s. On the entry's own 24.8 polygons, with exact
//! integer arithmetic:
//!
//! 1. **Edges.** Each contour's edges of positive length run from each
//!    point to the next distinct one, and from the last back to the first.
//!    Two consecutive edges meet beyond the point they share only when one
//!    folds back along the other, which sets the flag, as does a contour of
//!    two edges, which lie on each other.
//! 2. **Crossings.** Any two edges that cross or touch, other than
//!    consecutive ones, set the flag. Only edges whose bounding boxes meet
//!    can, and a grid over the outline finds those pairs, two ways by size:
//!    - an outline of at most [`SMALL`] distinct points, each contour's
//!      closing point included, maps each edge's box to the columns and
//!      rows of a 64 × 64 grid it spans, and sets the edge's bit in four
//!      tables of 256-bit sets: the edges whose spans start at or before
//!      each column, those whose spans end before it, and the same for
//!      rows. The earlier edges whose spans meet an edge's in both axes,
//!      but the one before it, are then four lookups and a few bitwise
//!      operations away, and each is tested exactly;
//!    - a larger one lists each edge in every cell of a uniform grid, at
//!      most as many cells as edges, that its box meets, and tests each
//!      two edges listed in one cell, in the cell holding their boxes'
//!      common least corner alone.
//!
//!    Either way, two edges that meet share a point, whose cell both
//!    edges' spans hold, so no pair that meets goes untested; and the
//!    least corner of two boxes that meet lies in both.
//! 3. **Winding.** Without crossings, each contour is a simple polygon
//!    apart from the others, and the winding just inside it is its
//!    orientation, the sign of its shoelace area, plus the orientation of
//!    each other contour that encloses its first point, which a half-open
//!    ray cast to +x across that contour's edges decides. The outline
//!    overlaps unless every such winding is 0 or one sign s.
//!
//! The large grid's pairs, the contours' box tests, and the rays are
//! quadratic at worst, so the test counts its work as it goes, each part
//! before doing it, and once that would pass its limit answers that the
//! outline overlaps, which is always safe: a supersampled entry is exact
//! for any winding.

use super::flatten::Polygons;

/// The most work one overlap test may spend, as [`overlaps_within`]
/// counts it: 2²⁴. The heaviest glyph of the test data's real fonts at
/// 4.096 px per em, glyph 12056 of color-fonts' noto_flags CFF build,
/// spends 389.339, about a 43rd of it.
pub const MAX_WORK: u64 = 1 << 24;

/// The most distinct points, each contour's closing point included, of an
/// outline whose crossings the bit-set tables find, which hold a bit a
/// point in four 64-bit words.
pub const SMALL: usize = 256;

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
/// the charge that passed the limit. A unit is a point or a contour read;
/// for an outline of at most [`SMALL`] distinct points, 8 an edge for its
/// four table entries and its four table rows read, 256 for the tables'
/// sums, and a pair of edges whose spans meet, tested exactly; for a
/// larger one, a cell of each grid tried, a cell an edge's box meets in
/// each, and a pair of edges listed in one cell; a contour's box tested
/// for another's first point; and an edge a containment ray passes. It
/// holds 8 bytes a point and 36 a contour, about 10 KiB of tables on the
/// stack for a small outline, and for a larger one 4 bytes a cell and at
/// most 16 an edge for the grid's lists, which the points read bound.
/// O(min(p + c + g + l + q + c² + r, `limit`)) for p points, c contours,
/// the g cells and l listings of the grids tried, the q pairs whose spans
/// meet or that one cell lists, and r edges the rays pass.
pub fn overlaps_within(outline: &Polygons, limit: u64) -> (bool, u64) {
    let mut budget = Budget { spent: 0, limit };
    let overlap = test(outline, &mut budget);
    (overlap, budget.spent)
}

/// [`overlaps_within`]'s test, true once `budget` would pass its limit.
/// O(as for [`overlaps_within`]).
fn test(outline: &Polygons, budget: &mut Budget) -> bool {
    if !budget.charge((outline.points.len() + outline.ends.len()) as u64) {
        return true;
    }
    let Some(shape) = shape(outline) else {
        // Two consecutive edges lie along each other.
        return true;
    };
    let crossed = if shape.points.len() <= SMALL {
        table_crossing(&shape, budget)
    } else {
        grid_crossing(&shape, budget)
    };
    crossed || miswound(&shape, budget)
}

/// An outline's contours with edges: each one's distinct consecutive
/// points, closed by its first point again, one after another in
/// `points`, so that edge k runs from point k to point k + 1; and the box
/// of all of them.
struct Shape {
    points: Vec<P>,
    contours: Vec<Contour>,
    bounds: [i32; 4],
}

/// A contour with edges: their range `start..end` in its shape's points,
/// the point at `end` closing it, the sign of its shoelace area, and the
/// box of its points.
#[derive(Clone, Copy)]
struct Contour {
    start: u32,
    end: u32,
    orientation: i32,
    bounds: [i32; 4],
}

impl Contour {
    /// Its edges. O(1).
    fn edges(&self) -> u64 {
        u64::from(self.end - self.start)
    }
}

/// 1. The contours of `outline` with edges, each with its orientation and
///    box; `None` when two consecutive edges lie along each other, as a
///    contour's two edges do. O(p) for p points.
fn shape(outline: &Polygons) -> Option<Shape> {
    let mut points = Vec::with_capacity(outline.points.len() + outline.ends.len());
    let mut contours = Vec::with_capacity(outline.ends.len());
    let mut bounds = [i32::MAX, i32::MAX, i32::MIN, i32::MIN];
    for contour in outline.contours() {
        let Some(contour) = ring(contour, &mut points)? else {
            continue;
        };
        let b = contour.bounds;
        bounds = [
            bounds[0].min(b[0]),
            bounds[1].min(b[1]),
            bounds[2].max(b[2]),
            bounds[3].max(b[3]),
        ];
        contours.push(contour);
    }
    Some(Shape {
        points,
        contours,
        bounds,
    })
}

/// Appends the distinct consecutive points of `contour`, closed from its
/// last point back to its first, to `points`, and its first again: the
/// contour, `None` inside when it has no edges; `None` when two
/// consecutive edges lie along each other. O(p) for p points.
fn ring(contour: &[P], points: &mut Vec<P>) -> Option<Option<Contour>> {
    let Some((&first, rest)) = contour.split_first() else {
        return Some(None);
    };
    let start = points.len();
    let repeats = contour
        .windows(2)
        .fold(false, |repeats, pair| repeats | (pair[0] == pair[1]));
    if repeats {
        let mut last = first;
        points.push(first);
        for &point in rest {
            if point != last {
                points.push(point);
                last = point;
            }
        }
    } else {
        points.extend_from_slice(contour);
    }
    // The last point repeating the first closes on no edge.
    if points.len() - start > 1 && points[points.len() - 1] == first {
        points.pop();
    }
    let n = points.len() - start;
    if n < 3 {
        // One point has no edges; two have two, which lie on each other.
        points.truncate(start);
        return (n < 2).then_some(None);
    }
    points.push(first);
    let ring = &points[start..];
    let mut area = cross(ring[n - 1], first);
    let mut folded = folds(first, ring[n - 1], ring[1]);
    for corner in ring.windows(3) {
        let [back, at, ahead] = [corner[0], corner[1], corner[2]];
        folded |= folds(at, back, ahead);
        area = area.wrapping_add(cross(back, at));
    }
    if folded {
        return None;
    }
    // A simple contour's doubled area, within ±2⁶³ in the 24.8 range,
    // wraps to i64::MIN at either end.
    let orientation = match area {
        i64::MIN => ring[..n]
            .iter()
            .zip(&ring[1..])
            .map(|(&a, &b)| i128::from(cross(a, b)))
            .sum::<i128>()
            .signum() as i32,
        area => area.signum() as i32,
    };
    let mut bounds = [first[0], first[1], first[0], first[1]];
    for &[x, y] in &ring[1..n] {
        bounds = [
            bounds[0].min(x),
            bounds[1].min(y),
            bounds[2].max(x),
            bounds[3].max(y),
        ];
    }
    Some(Some(Contour {
        start: start as u32,
        end: (start + n) as u32,
        orientation,
        bounds,
    }))
}

/// The shoelace term of the edge from `a` to `b`. O(1).
#[inline(always)]
fn cross(a: P, b: P) -> i64 {
    i64::from(a[0]) * i64::from(b[1]) - i64::from(b[0]) * i64::from(a[1])
}

/// Whether the edges from `shared` to `a` and to `b` lie along each other:
/// collinear, and heading the same way along an axis both move along,
/// compared by sign, as their directions' dot product reaches 2⁶³ in the
/// 24.8 range. O(1).
#[inline(always)]
fn folds(shared: P, a: P, b: P) -> bool {
    let way = |p: P, k: usize| (i64::from(p[k]) - i64::from(shared[k])).signum();
    orient(shared, a, b) == 0 && way(a, 0) * way(b, 0) + way(a, 1) * way(b, 1) > 0
}

/// The bit-set tables' columns and rows.
const CELLS: usize = 64;

/// A table of bit sets of the edges from up to [`SMALL`] points, one a
/// column or row and one past the last.
type Table = [[u64; 4]; CELLS + 1];

/// 2. Whether two edges of `shape`, of at most [`SMALL`] points, cross or
///    touch, other than consecutive edges, by the bit-set tables of the
///    cells their boxes span; true too once `budget` would pass its limit.
///    O(s + q) for s edges and q pairs whose cells meet.
fn table_crossing(shape: &Shape, budget: &mut Budget) -> bool {
    let Shape {
        points,
        contours,
        bounds,
    } = shape;
    let edges = points.len() - contours.len();
    if edges == 0 {
        return false;
    }
    if !budget.charge(8 * edges as u64 + 4 * CELLS as u64) {
        return true;
    }
    // Cells a power of two units wide in each axis, the narrowest that
    // span the outline's box in 64.
    let fit = |extent: i32| u32::BITS - (extent as u32 / CELLS as u32).leading_zeros();
    let shift = [
        fit(bounds[2].wrapping_sub(bounds[0])),
        fit(bounds[3].wrapping_sub(bounds[1])),
    ];
    // The column, or the row when `axis` is 1, of `v`, below 64 by the
    // shifts: the mask only spares the bounds checks.
    let cell = |v: i32, axis: usize| {
        (v.wrapping_sub(bounds[axis]) as u32 >> shift[axis]) as usize & (CELLS - 1)
    };
    // Each point's column and row.
    let mut columns = [0u8; SMALL];
    let mut rows = [0u8; SMALL];
    for ((point, column), row) in points.iter().zip(&mut columns).zip(&mut rows) {
        (*column, *row) = (cell(point[0], 0) as u8, cell(point[1], 1) as u8);
    }
    // Each edge's least and greatest column and row.
    let mut spans = [[0u8; 4]; SMALL];
    // The edges starting at or before each column, ending before it, and
    // the same for rows.
    let mut tables: [Table; 4] = [[[0; 4]; CELLS + 1]; 4];
    let [starts_x, ends_x, starts_y, ends_y] = &mut tables;
    for contour in contours {
        let (start, end) = (contour.start as usize, contour.end as usize);
        for k in start..end {
            let (x, y) = ([columns[k], columns[k + 1]], [rows[k], rows[k + 1]]);
            let span = [
                x[0].min(x[1]),
                x[0].max(x[1]),
                y[0].min(y[1]),
                y[0].max(y[1]),
            ];
            let (word, bit) = ((k >> 6) & 3, 1u64 << (k & 63));
            let at = span.map(|c| usize::from(c) & (CELLS - 1));
            starts_x[at[0]][word] |= bit;
            ends_x[at[1] + 1][word] |= bit;
            starts_y[at[2]][word] |= bit;
            ends_y[at[3] + 1][word] |= bit;
            spans[k] = span;
        }
    }
    for table in [&mut *starts_x, &mut *ends_x, &mut *starts_y, &mut *ends_y] {
        for row in 1..=CELLS {
            let before = table[row - 1];
            for (word, sum) in table[row].iter_mut().zip(before) {
                *word |= sum;
            }
        }
    }
    // The points below `next`, as bits: an edge from point `next + 1` on
    // meets those edges only, not the one before it.
    let mut earlier = [0u64; 4];
    let mut next = 0;
    for contour in contours {
        let (start, end) = (contour.start as usize, contour.end as usize);
        for k in start..end {
            while next + 1 < k {
                earlier[(next >> 6) & 3] |= 1 << (next & 63);
                next += 1;
            }
            let span = spans[k & (SMALL - 1)].map(usize::from);
            let (after_x, before_x) = (
                &starts_x[span[1] & (CELLS - 1)],
                &ends_x[span[0] & (CELLS - 1)],
            );
            let (after_y, before_y) = (
                &starts_y[span[3] & (CELLS - 1)],
                &ends_y[span[2] & (CELLS - 1)],
            );
            let mut meeting = [0u64; 4];
            let mut any = 0;
            for word in 0..4 {
                meeting[word] = after_x[word]
                    & after_y[word]
                    & !before_x[word]
                    & !before_y[word]
                    & earlier[word];
                any |= meeting[word];
            }
            // The last edge and the first share the contour's first point.
            let first = if k + 1 == end { start } else { usize::MAX };
            if any != 0 && meets_any(points, k, meeting, first, budget) {
                return true;
            }
        }
    }
    false
}

/// Whether edge `k` of `points` crosses or touches one of the edges
/// `among` holds, but `skip`, each charged to `budget` before its test;
/// true too once `budget` would pass its limit. O(e) for e edges.
#[inline(never)]
fn meets_any(points: &[P], k: usize, among: [u64; 4], skip: usize, budget: &mut Budget) -> bool {
    let (a, b) = (points[k], points[k + 1]);
    for (word, mut bits) in among.into_iter().enumerate() {
        while bits != 0 {
            let j = word * 64 + bits.trailing_zeros() as usize;
            bits &= bits - 1;
            if j == skip {
                continue;
            }
            if !budget.charge(1) {
                return true;
            }
            if meet(a, b, points[j], points[j + 1]) {
                return true;
            }
        }
    }
    false
}

/// Whether the segments from `a` to `b` and from `c` to `d` cross or
/// touch: their boxes meet, and they do. O(1).
#[inline(always)]
fn meet(a: P, b: P, c: P, d: P) -> bool {
    a[0].min(b[0]) <= c[0].max(d[0])
        && c[0].min(d[0]) <= a[0].max(b[0])
        && a[1].min(b[1]) <= c[1].max(d[1])
        && c[1].min(d[1]) <= a[1].max(b[1])
        && crosses(a, b, c, d)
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

/// How many cells of the uniform grid an edge's box meets on average at
/// most: past that the grid's cells double in width, which bounds the
/// lists' memory.
const SPREAD: u64 = 4;

/// A uniform grid over a box: its least corner, its cells' width as a
/// shift of units, and its columns.
struct Grid {
    origin: P,
    shift: u32,
    columns: usize,
}

impl Grid {
    /// The column, or the row when `axis` is 1, of the coordinate `v`
    /// within the grid's box. O(1).
    #[inline(always)]
    fn at(&self, v: i32, axis: usize) -> usize {
        (u64::from(v.wrapping_sub(self.origin[axis]) as u32) >> self.shift) as usize
    }

    /// The cells the box of the edge from `a` to `b` meets, as [x0, y0,
    /// x1, y1]. O(1).
    #[inline(always)]
    fn cells(&self, a: P, b: P) -> [usize; 4] {
        [
            self.at(a[0].min(b[0]), 0),
            self.at(a[1].min(b[1]), 1),
            self.at(a[0].max(b[0]), 0),
            self.at(a[1].max(b[1]), 1),
        ]
    }
}

/// 2. Whether two edges of `shape` cross or touch, other than consecutive
///    edges, by listing each edge in the cells of a uniform grid its box
///    meets and testing each two listed in one cell; true too once
///    `budget` would pass its limit. O(g + l + q) for the g cells and l
///    listings of the grids tried and q pairs listed in one cell.
fn grid_crossing(shape: &Shape, budget: &mut Budget) -> bool {
    let Shape {
        points,
        contours,
        bounds,
    } = shape;
    let count = (points.len() - contours.len()) as u64;
    if count == 0 {
        return false;
    }
    let width = u64::from(bounds[2].wrapping_sub(bounds[0]) as u32);
    let height = u64::from(bounds[3].wrapping_sub(bounds[1]) as u32);
    let size = |shift: u32| ((width >> shift) + 1, (height >> shift) + 1);
    // The finest grid of at most one cell an edge.
    let mut shift = 0;
    while size(shift).0 * size(shift).1 > count {
        shift += 1;
    }
    // Each cell's listings, then where its list ends.
    let mut ends: Vec<u32> = Vec::new();
    let (grid, rows) = loop {
        let (columns, rows) = size(shift);
        let cells = columns * rows;
        if !budget.charge(cells) {
            return true;
        }
        let grid = Grid {
            origin: [bounds[0], bounds[1]],
            shift,
            columns: columns as usize,
        };
        ends.clear();
        ends.resize(cells as usize + 1, 0);
        match count_cells(shape, &grid, &mut ends, SPREAD * count, budget) {
            Some(true) => break (grid, rows as usize),
            Some(false) => shift += 1,
            None => return true,
        }
    };
    let mut end = 0;
    for slot in &mut ends {
        end += *slot;
        *slot = end;
    }
    // Each cell's edges at `ends[cell]..ends[cell + 1]`, once placed.
    let mut lists = vec![0u32; end as usize];
    for contour in contours {
        for k in contour.start..contour.end {
            let [x0, y0, x1, y1] = grid.cells(points[k as usize], points[k as usize + 1]);
            for y in y0..=y1 {
                for cell in y * grid.columns + x0..=y * grid.columns + x1 {
                    ends[cell] -= 1;
                    lists[ends[cell] as usize] = k;
                }
            }
        }
    }
    let mut cell = 0;
    for y in 0..rows {
        for x in 0..grid.columns {
            let list = &lists[ends[cell] as usize..ends[cell + 1] as usize];
            cell += 1;
            for (at, &a) in list.iter().enumerate().skip(1) {
                if !budget.charge(at as u64) {
                    return true;
                }
                for &b in &list[..at] {
                    if meet_here(shape, &grid, [x, y], a.min(b), a.max(b)) {
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// Counts in `ends`, zeroed, how many edges of `shape` each cell of `grid`
/// lists, each edge's cells charged to `budget` before they are counted:
/// whether the listings stay within `most`, false once they would pass it;
/// `None` once `budget` would pass its limit. O(min(l, most) + s) for l
/// listings and s edges.
fn count_cells(
    shape: &Shape,
    grid: &Grid,
    ends: &mut [u32],
    most: u64,
    budget: &mut Budget,
) -> Option<bool> {
    let mut listed = 0u64;
    for contour in &shape.contours {
        let ring = &shape.points[contour.start as usize..=contour.end as usize];
        for edge in ring.windows(2) {
            let [x0, y0, x1, y1] = grid.cells(edge[0], edge[1]);
            let cells = ((x1 - x0 + 1) * (y1 - y0 + 1)) as u64;
            listed += cells;
            if listed > most {
                return Some(false);
            }
            if !budget.charge(cells) {
                return None;
            }
            for y in y0..=y1 {
                for count in &mut ends[y * grid.columns + x0..=y * grid.columns + x1] {
                    *count += 1;
                }
            }
        }
    }
    Some(true)
}

/// Whether edges `a` and `b`, `a` the earlier, of `shape`, listed in cell
/// `at` of `grid`, cross or touch there: tested in the cell that holds
/// their boxes' common least corner alone, and when not consecutive.
/// O(log c) for c contours.
#[inline(always)]
fn meet_here(shape: &Shape, grid: &Grid, at: [usize; 2], a: u32, b: u32) -> bool {
    let points = &shape.points;
    let (p, q) = (points[a as usize], points[a as usize + 1]);
    let (r, s) = (points[b as usize], points[b as usize + 1]);
    let corner = [
        p[0].min(q[0]).max(r[0].min(s[0])),
        p[1].min(q[1]).max(r[1].min(s[1])),
    ];
    if b == a + 1 || grid.at(corner[0], 0) != at[0] || grid.at(corner[1], 1) != at[1] {
        return false;
    }
    if !meet(p, q, r, s) {
        return false;
    }
    // A contour's last edge and its first share its first point.
    let contour = shape.contours.partition_point(|c| c.end <= b);
    let ring = shape.contours[contour];
    !(a == ring.start && b + 1 == ring.end)
}

/// 3. Whether the windings just inside `shape`'s contours, simple and
///    apart without crossings, take a value other than 0 and one sign;
///    true too once `budget` would pass its limit. O(c² + r) for c
///    contours and the r edges of contours whose boxes hold another's
///    first point.
fn miswound(shape: &Shape, budget: &mut Budget) -> bool {
    let Shape {
        points, contours, ..
    } = shape;
    let mut sign = 0;
    for (index, contour) in contours.iter().enumerate() {
        if !budget.charge(contours.len() as u64) {
            return true;
        }
        let v = points[contour.start as usize];
        let mut winding = contour.orientation;
        for (other, around) in contours.iter().enumerate() {
            let [x0, y0, x1, y1] = around.bounds;
            if other == index || v[0] < x0 || x1 < v[0] || v[1] < y0 || y1 < v[1] {
                continue;
            }
            if !budget.charge(around.edges()) {
                return true;
            }
            if encloses(&points[around.start as usize..=around.end as usize], v) {
                winding += around.orientation;
            }
        }
        match winding {
            0 => {}
            w if w.abs() > 1 => return true,
            w if sign == 0 => sign = w,
            w if w != sign => return true,
            _ => {}
        }
    }
    false
}

/// Whether the point `v`, on none of the edges of the closed ring of
/// points `ring`, lies inside it by the half-open ray cast to +x: an edge
/// with one end at or below `v`'s y and the other above crosses it right
/// of `v` when `v` lies left of the edge rising. O(e) for e edges.
fn encloses(ring: &[P], v: P) -> bool {
    let mut inside = false;
    for edge in ring.windows(2) {
        let (p, q) = (edge[0], edge[1]);
        if (p[1] > v[1]) != (q[1] > v[1]) {
            let (low, high) = if p[1] < q[1] { (p, q) } else { (q, p) };
            inside ^= orient(low, high, v) > 0;
        }
    }
    inside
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
    fn signs_a_contour_round_the_whole_coordinate_range() {
        // A square from −2³⁰ to 2³⁰, flattening's 24.8 limit, has a doubled
        // area of 2⁶³: an island inside it the same way winds twice.
        let edge = 1 << 30;
        for clockwise in [false, true] {
            // Its corners alone, and with 75 more points along each side,
            // past what the bit-set tables take.
            for between in [0, 75] {
                let corners = [[-edge, -edge], [edge, -edge], [edge, edge], [-edge, edge]];
                let mut whole = Vec::new();
                for (side, &from) in corners.iter().enumerate() {
                    let to = corners[(side + 1) % 4];
                    whole.extend((0..=between).map(|step| {
                        let along = |k: usize| {
                            let t = i64::from(to[k]) - i64::from(from[k]);
                            (i64::from(from[k]) + t * step / (between + 1)) as i32
                        };
                        [along(0), along(1)]
                    }));
                }
                if !clockwise {
                    whole.reverse();
                }
                let outline = polygons(&[whole, square(-10, -10, 20, clockwise)]);
                assert!(overlaps(&outline));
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

    /// The most one charge of the test on `outline` may be: its points
    /// and contours read, the bit-set tables' 8 an edge and 256, or a
    /// grid's listings, at most [`SPREAD`] an edge; a grid's cells, a
    /// cell's row of pairs, a row of box tests, and a ray's edges are
    /// fewer. O(1).
    fn largest_charge(outline: &Polygons) -> u64 {
        let points = outline.points.len() as u64;
        (8 * points + 4 * CELLS as u64)
            .max(SPREAD * points)
            .max(points + outline.ends.len() as u64)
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
        // 2.000 nested squares of alternating direction: clean, but each
        // square's first point lies in the boxes of all larger ones.
        let rings: Vec<Vec<[i32; 2]>> = (0..2000)
            .map(|i| square(-2 * i, -2 * i, 4 * i + 1, i % 2 == 0))
            .collect();
        stops_at_the_limit(&polygons(&rings));
        // 7.000 triangles apart: the boxes are compared pairwise.
        let apart: Vec<Vec<[i32; 2]>> = (0..7000)
            .map(|i| vec![[20 * i, 0], [20 * i + 10, 0], [20 * i, 10]])
            .collect();
        stops_at_the_limit(&polygons(&apart));
        // 5.000 holes in a square, 50 rows of 100: few pairs in the grid,
        // and each hole's first point tested against every contour's box.
        let mut holes = vec![square(0, 0, 2100, true)];
        for row in 0..50 {
            for column in 0..100 {
                let (x, y) = (20 + 20 * column, 20 + 40 * row);
                holes.push(vec![[x, y], [x, y + 10], [x + 10, y]]);
            }
        }
        stops_at_the_limit(&polygons(&holes));
    }

    /// The crossing phase alone, as the bit-set tables find it when the
    /// outline is small enough for them, and as the uniform grid does:
    /// whether any two edges meet, a contour of two edges included.
    /// O(as for [`table_crossing`] and [`grid_crossing`]).
    fn crossings(outline: &Polygons) -> [Option<bool>; 2] {
        let mut budget = Budget {
            spent: 0,
            limit: u64::MAX,
        };
        let Some(shape) = shape(outline) else {
            return [Some(true); 2];
        };
        let tables = (shape.points.len() <= SMALL).then(|| table_crossing(&shape, &mut budget));
        [tables, Some(grid_crossing(&shape, &mut budget))]
    }

    /// Checks that each engine that takes `outline` finds a crossing
    /// exactly when testing every pair does: whether one does. O(s²).
    fn agree_on_crossings(outline: &Polygons) -> bool {
        let expected = brute(outline);
        for found in crossings(outline).into_iter().flatten() {
            assert_eq!(found, expected, "{:?} {:?}", outline.points, outline.ends);
        }
        expected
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
            if agree_on_crossings(&polygons(&contours)) {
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
            if agree_on_crossings(&polygons(&contours)) {
                met += 1;
            } else {
                apart += 1;
            }
        }
        assert!(met > 500 && apart > 500, "{met} {apart}");
    }

    #[test]
    fn both_engines_find_crossings_about_the_size_that_divides_them() {
        // Two or three polygons about circles, of 246 to 266 points and
        // contours together, so that some fall to each engine: both agree
        // with testing every pair, and the whole test flags every outline
        // they find a crossing in.
        let mut random = Random(0xbb67_ae85_84ca_a73b);
        let mut sizes = [0; 2];
        let (mut met, mut apart) = (0, 0);
        for _ in 0..1500 {
            let count = 2 + random.below(2);
            let total = 246 + random.below(21) - count;
            let contours: Vec<Vec<[i32; 2]>> = (0..count)
                .map(|index| {
                    let n = if index + 1 == count {
                        total - (count - 1) * (total / count)
                    } else {
                        total / count
                    };
                    let centre = [random.below(300) as f64, random.below(300) as f64];
                    let radius = 40.0 + random.below(40) as f64;
                    let mut points = wobbly(&mut random, centre, radius, n, 8);
                    if random.below(2) == 0 {
                        points.reverse();
                    }
                    points
                })
                .collect();
            let outline = polygons(&contours);
            sizes[usize::from(outline.points.len() + outline.ends.len() > SMALL)] += 1;
            let crossed = agree_on_crossings(&outline);
            if crossed {
                met += 1;
                assert!(overlaps(&outline));
            } else {
                apart += 1;
            }
        }
        assert!(sizes[0] > 300 && sizes[1] > 300, "{sizes:?}");
        assert!(met > 300 && apart > 300, "{met} {apart}");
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
