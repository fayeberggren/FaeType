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
    if outline.points.len() + outline.ends.len() <= SMALL && outline.ends.len() <= 16 {
        if let Some(overlap) = test_small_borrowed(outline, budget) {
            return overlap;
        }
    }
    test_large(outline, budget)
}

/// Outcome of scanning a contour for consecutive/closing repeats, folds,
/// and shoelace orientation.
enum ContourState {
    Orientation(i32),
    Repeat,
    Fold,
}

/// Compact contour descriptor for the borrowed small-outline path (24 bytes).
#[derive(Clone, Copy)]
struct SmallContour {
    start: u16,
    end: u16,
    orientation: i32,
    bounds: [i32; 4],
}

impl SmallContour {
    const ZERO: SmallContour = SmallContour {
        start: 0,
        end: 0,
        orientation: 0,
        bounds: [0; 4],
    };

    /// Its edge count. O(1).
    #[inline(always)]
    fn edges(self) -> u64 {
        u64::from(self.end - self.start)
    }
}

/// Fast path of [`test`] for outlines of at most [`SMALL`] points and
/// contour closings and at most 16 contours whose contours have no repeated
/// consecutive/closing points or lone points (true for every flattened
/// outline): borrows `outline.points` directly with zero heap allocation.
/// Returns `None` if a contour has repeats or a lone point so [`test_large`]
/// handles deduplication. O(as for [`overlaps_within`]).
fn test_small_borrowed(outline: &Polygons, budget: &mut Budget) -> Option<bool> {
    let mut contours = [SmallContour::ZERO; 16];
    let mut contour_len = 0usize;
    let mut bounds = [i32::MAX, i32::MAX, i32::MIN, i32::MIN];
    let mut start = 0usize;
    for &end in &outline.ends {
        let contour = &outline.points[start..end];
        let n = contour.len();
        if n == 0 {
            start = end;
            continue;
        }
        if n == 1 {
            return None;
        }
        if n == 2 {
            return if contour[0] == contour[1] {
                None
            } else {
                Some(true)
            };
        }
        // Pass 1: pure min/max bounding box (auto-vectorises with no carry).
        let cb = contour_bounds(contour);
        // Pass 2: check consecutive/closing repeats, consecutive-edge folds,
        // and doubled shoelace area (8-wide i32 path when all cross products
        // and the midpoint-shifted trapezoid sum stay within i32).
        let ext_x = cb[2].wrapping_sub(cb[0]) as u32;
        let ext_y = cb[3].wrapping_sub(cb[1]) as u32;
        let state = if ext_x <= 32_767
            && ext_y <= 32_767
            && u64::from(n as u32) * u64::from(ext_x + 1) * u64::from(ext_y) <= i32::MAX as u64
        {
            let mid_x = cb[0].wrapping_add((ext_x >> 1) as i32);
            contour_orientation_i32(contour, mid_x)
        } else {
            contour_orientation_i64(contour)
        };
        let orientation = match state {
            ContourState::Orientation(o) => o,
            ContourState::Repeat => return None,
            ContourState::Fold => return Some(true),
        };
        bounds = [
            bounds[0].min(cb[0]),
            bounds[1].min(cb[1]),
            bounds[2].max(cb[2]),
            bounds[3].max(cb[3]),
        ];
        contours[contour_len] = SmallContour {
            start: start as u16,
            end: end as u16,
            orientation,
            bounds: cb,
        };
        contour_len += 1;
        start = end;
    }
    let contours = &contours[..contour_len];
    if contours.is_empty() {
        return Some(false);
    }
    let points = &outline.points[..start];
    let crossed = table_crossing_borrowed(points, contours, bounds, budget);
    Some(crossed || miswound_borrowed(points, contours, budget))
}

/// Axis-aligned bounding box of a non-empty contour. O(n) for n points.
#[inline(always)]
fn contour_bounds(contour: &[P]) -> [i32; 4] {
    let first = contour[0];
    let mut b = [first[0], first[1], first[0], first[1]];
    for &p in &contour[1..] {
        b = [
            b[0].min(p[0]),
            b[1].min(p[1]),
            b[2].max(p[0]),
            b[3].max(p[1]),
        ];
    }
    b
}

/// Fast `i32` vectorisable check of repeats, folds, and midpoint-shifted
/// trapezoid shoelace orientation for a contour (`n >= 3`) whose bounding-box
/// extents satisfy `ext_x, ext_y <= 32.767` and
/// `n * (ext_x + 1) * ext_y <= i32::MAX`, so every cross product `dx0 * dy1`
/// and the entire shifted shoelace sum fit `i32` in any accumulation order
/// without overflow. Falls back to [`contour_orientation_i64`] only when a
/// repeat or fold is detected. O(n) for n points.
#[inline(never)]
fn contour_orientation_i32(contour: &[P], mid_x: i32) -> ContourState {
    let n = contour.len();
    let first = contour[0];
    let second = contour[1];
    let last = contour[n - 1];
    if first == second || first == last {
        return ContourState::Repeat;
    }
    let two_mid = mid_x.wrapping_mul(2);
    let mut bad = 0i32;
    let mut area = 0i32;
    for ((&a, &b), &c) in contour[..n - 2]
        .iter()
        .zip(&contour[1..n - 1])
        .zip(&contour[2..])
    {
        let dx0 = b[0].wrapping_sub(a[0]);
        let dy0 = b[1].wrapping_sub(a[1]);
        let dx1 = c[0].wrapping_sub(b[0]);
        let dy1 = c[1].wrapping_sub(b[1]);
        let col = i32::from(dx0.wrapping_mul(dy1) == dy0.wrapping_mul(dx1));
        let zero = i32::from((dx1 | dy1) == 0);
        let opp = ((dx0 ^ dx1) | (dy0 ^ dy1)) >> 31;
        bad |= col & (zero | opp);
        let sx = a[0].wrapping_add(b[0]).wrapping_sub(two_mid);
        area = area.wrapping_add(sx.wrapping_mul(dy0));
    }
    if bad != 0 {
        return contour_orientation_i64(contour);
    }
    let prev = contour[n - 2];
    let dx_prev = last[0].wrapping_sub(prev[0]);
    let dy_prev = last[1].wrapping_sub(prev[1]);
    let dx_close = first[0].wrapping_sub(last[0]);
    let dy_close = first[1].wrapping_sub(last[1]);
    let dx_first = second[0].wrapping_sub(first[0]);
    let dy_first = second[1].wrapping_sub(first[1]);
    if (dx_prev.wrapping_mul(dy_close) == dy_prev.wrapping_mul(dx_close)
        && ((dx_prev ^ dx_close) | (dy_prev ^ dy_close)) < 0)
        || (dx_close.wrapping_mul(dy_first) == dy_close.wrapping_mul(dx_first)
            && ((dx_close ^ dx_first) | (dy_close ^ dy_first)) < 0)
    {
        return ContourState::Fold;
    }
    area = area.wrapping_add(
        prev[0]
            .wrapping_add(last[0])
            .wrapping_sub(two_mid)
            .wrapping_mul(dy_prev),
    );
    area = area.wrapping_add(
        last[0]
            .wrapping_add(first[0])
            .wrapping_sub(two_mid)
            .wrapping_mul(dy_close),
    );
    ContourState::Orientation(area.signum())
}

/// Exact `i64` check of a contour (`n >= 3`) for repeated consecutive or
/// closing points, consecutive-edge folds, and shoelace orientation across
/// the full ±2³⁰ coordinate range. O(n) for n points.
#[cold]
#[inline(never)]
fn contour_orientation_i64(contour: &[P]) -> ContourState {
    let n = contour.len();
    let first = contour[0];
    let second = contour[1];
    let last = contour[n - 1];
    if first == second || first == last {
        return ContourState::Repeat;
    }
    let fx = i64::from(first[0]);
    let fy = i64::from(first[1]);
    let mut prev_x = i64::from(second[0]);
    let mut prev_y = i64::from(second[1]);
    let dx_first = prev_x - fx;
    let dy_first = prev_y - fy;
    let mut dx_prev = dx_first;
    let mut dy_prev = dy_first;
    let mut area = (fx + prev_x).wrapping_mul(dy_first);
    for &p in &contour[2..] {
        let px = i64::from(p[0]);
        let py = i64::from(p[1]);
        let dx = px - prev_x;
        let dy = py - prev_y;
        if dx_prev * dy == dy_prev * dx {
            if (dx | dy) == 0 {
                return ContourState::Repeat;
            }
            if ((dx_prev ^ dx) | (dy_prev ^ dy)) < 0 {
                return ContourState::Fold;
            }
        }
        area = area.wrapping_add((prev_x + px).wrapping_mul(dy));
        dx_prev = dx;
        dy_prev = dy;
        prev_x = px;
        prev_y = py;
    }
    let dx_close = fx - prev_x;
    let dy_close = fy - prev_y;
    if folds_dir(dx_prev, dy_prev, dx_close, dy_close)
        || folds_dir(dx_close, dy_close, dx_first, dy_first)
    {
        return ContourState::Fold;
    }
    area = area.wrapping_add((prev_x + fx).wrapping_mul(dy_close));
    let orientation = if area == i64::MIN {
        orientation_i128(contour)
    } else {
        area.signum() as i32
    };
    ContourState::Orientation(orientation)
}

/// Exact orientation in `i128` for a closed contour (without duplicate
/// closing point) when its doubled area wraps `i64::MIN`. O(n) for n edges.
#[cold]
#[inline(never)]
fn orientation_i128(contour: &[P]) -> i32 {
    let mut sum = i128::from(cross(contour[contour.len() - 1], contour[0]));
    for pair in contour.windows(2) {
        sum += i128::from(cross(pair[0], pair[1]));
    }
    sum.signum() as i32
}

/// Whether consecutive non-zero edge vectors `(dx0, dy0)` and `(dx1, dy1)`
/// are collinear and fold back in opposite directions. O(1).
#[inline(always)]
fn folds_dir(dx0: i64, dy0: i64, dx1: i64, dy1: i64) -> bool {
    dx0 * dy1 == dy0 * dx1 && ((dx0 ^ dx1) | (dy0 ^ dy1)) < 0
}

/// Stride (rows per prefix-OR table) in the one-plane bit-set table.
const TABLE_STRIDE: usize = CELLS + 1;

/// Rows in one 64-edge plane (four tables of `TABLE_STRIDE` rows).
const PLANE_STRIDE: usize = 4 * TABLE_STRIDE;

/// Buffer length for the one-plane bit-set table: padded at the tail so
/// `3 * TABLE_STRIDE + 1 + usize::from(u8)` is statically in bounds without
/// masking each span byte by `CELLS - 1`. At runtime every span byte is
/// `< CELLS`, so plane 0 uses `0..PLANE_STRIDE` and the tail is never touched.
const ONE_PLANE_BUF: usize = 3 * TABLE_STRIDE + 1 + 256;

/// Stride in `u64` words per prefix-OR table in the interleaved two-plane
/// table: each grid coordinate holds `[plane0, plane1]` as two adjacent
/// `u64` words (16 bytes, so `130 * 8 = 1.040` bytes stays 16-byte aligned).
const TWO_TABLE_STRIDE: usize = 2 * TABLE_STRIDE;

/// Buffer length in `u64` words for the interleaved two-plane bit-set table:
/// padded at the tail so `3 * TWO_TABLE_STRIDE + 2 + usize::from(u8) + 1`
/// (and 128-bit pair loads `[idx, idx + 1]`) are statically in bounds without
/// masking. Every span byte is `2 * cell <= 126`, so only `0..4 * TWO_TABLE_STRIDE`
/// is ever touched (5.192 bytes total vs 5.696 bytes for two separate planes).
const TWO_PLANE_U64_BUF: usize = 3 * TWO_TABLE_STRIDE + 2 + 257;

/// 16-byte-aligned backing buffer for the interleaved two-plane bit-set tables
/// so 128-bit `[u64; 2]` prefix-OR and lookup operations are aligned on both
/// x86-64 and AArch64.
#[repr(align(16))]
struct TwoPlaneBuf([u64; TWO_PLANE_U64_BUF]);

/// Pre-filled `next_pt` sequence `[1, 2, ..., N]` so only contour closing
/// edges need patching. O(N) at compile time.
const fn next_seq<const N: usize>() -> [u8; N] {
    let mut out = [0u8; N];
    let mut i = 0;
    while i < N {
        out[i] = (i + 1) as u8;
        i += 1;
    }
    out
}

/// Inclusive bitwise-OR prefix sums over two `[u64; CELLS]` tables up to
/// index `max` in one 2×-unrolled loop with a single induction variable and
/// statically proved bounds. O(max).
#[inline(always)]
fn prefix_or_pair_64(a: &mut [u64; CELLS], b: &mut [u64; CELLS], max: usize) {
    let max = max.min(CELLS - 1);
    if max == 0 {
        return;
    }
    let (mut va, mut vb) = (a[0], b[0]);
    let mut i = 1usize;
    while i < max {
        va |= a[i];
        a[i] = va;
        va |= a[i + 1];
        a[i + 1] = va;
        vb |= b[i];
        b[i] = vb;
        vb |= b[i + 1];
        b[i + 1] = vb;
        i += 2;
    }
    if i <= max {
        va |= a[i];
        a[i] = va;
        vb |= b[i];
        b[i] = vb;
    }
}

/// Inclusive bitwise-OR prefix sums over two interleaved two-plane tables
/// (`[u64; 2 * CELLS]` each, holding `[plane0, plane1]` at `[2*i, 2*i+1]`)
/// up to cell `max` in one 2×-unrolled loop so LLVM vectorises each pair to
/// 128-bit NEON/SSE2 ORs. O(max).
#[inline(always)]
fn prefix_or_pair_128(a: &mut [u64; 2 * CELLS], b: &mut [u64; 2 * CELLS], max: usize) {
    let max = max.min(CELLS - 1);
    if max == 0 {
        return;
    }
    let (mut va0, mut va1) = (a[0], a[1]);
    let (mut vb0, mut vb1) = (b[0], b[1]);
    let mut i = 1usize;
    while i < max {
        let k = i * 2;
        va0 |= a[k];
        va1 |= a[k + 1];
        a[k] = va0;
        a[k + 1] = va1;
        va0 |= a[k + 2];
        va1 |= a[k + 3];
        a[k + 2] = va0;
        a[k + 3] = va1;
        vb0 |= b[k];
        vb1 |= b[k + 1];
        b[k] = vb0;
        b[k + 1] = vb1;
        vb0 |= b[k + 2];
        vb1 |= b[k + 3];
        b[k + 2] = vb0;
        b[k + 3] = vb1;
        i += 2;
    }
    if i <= max {
        let k = i * 2;
        va0 |= a[k];
        va1 |= a[k + 1];
        a[k] = va0;
        a[k + 1] = va1;
        vb0 |= b[k];
        vb1 |= b[k + 1];
        b[k] = vb0;
        b[k + 1] = vb1;
    }
}

/// Inclusive bitwise-OR prefix sums over all four 64-edge tables of one plane,
/// fusing the x-tables and y-tables into two loops. O(max_x + max_y).
#[inline(always)]
fn prefix_or_one_plane(t: &mut [u64], max_x: usize, max_y: usize) {
    let (tx, ty) = t.split_at_mut(2 * TABLE_STRIDE);
    let (x0, x1) = tx.split_at_mut(TABLE_STRIDE);
    let (y0, y1) = ty.split_at_mut(TABLE_STRIDE);
    prefix_or_pair_64(
        (&mut x0[..CELLS]).try_into().expect("CELLS"),
        (&mut x1[..CELLS]).try_into().expect("CELLS"),
        max_x,
    );
    prefix_or_pair_64(
        (&mut y0[..CELLS]).try_into().expect("CELLS"),
        (&mut y1[..CELLS]).try_into().expect("CELLS"),
        max_y,
    );
}

/// Inclusive bitwise-OR prefix sums over all four interleaved 128-bit tables
/// of two planes, fusing the x-tables and y-tables into two 128-bit loops.
/// O(max_x + max_y).
#[inline(always)]
fn prefix_or_two_planes_128(t: &mut [u64], max_x: usize, max_y: usize) {
    let (tx, ty) = t.split_at_mut(2 * TWO_TABLE_STRIDE);
    let (x0, x1) = tx.split_at_mut(TWO_TABLE_STRIDE);
    let (y0, y1) = ty.split_at_mut(TWO_TABLE_STRIDE);
    prefix_or_pair_128(
        (&mut x0[..2 * CELLS]).try_into().expect("2*CELLS"),
        (&mut x1[..2 * CELLS]).try_into().expect("2*CELLS"),
        max_x,
    );
    prefix_or_pair_128(
        (&mut y0[..2 * CELLS]).try_into().expect("2*CELLS"),
        (&mut y1[..2 * CELLS]).try_into().expect("2*CELLS"),
        max_y,
    );
}

/// Scatters up to 64 edges' cell spans into one plane at `OFF` using native
/// 8-byte indexed addressing without bounds checks or per-lookup masks.
/// O(s) for s <= 64 edges.
#[inline(always)]
fn scatter_plane<const OFF: usize, const LEN: usize>(
    t: &mut [u64; LEN],
    sx0: &[u8],
    sx1: &[u8],
    sy0: &[u8],
    sy1: &[u8],
) {
    let mut bit = 1u64;
    for (((&x0, &x1), &y0), &y1) in sx0.iter().zip(sx1).zip(sy0).zip(sy1) {
        debug_assert!(x0 < CELLS as u8 && x1 < CELLS as u8 && y0 < CELLS as u8 && y1 < CELLS as u8);
        t[OFF + usize::from(x0)] |= bit;
        t[OFF + TABLE_STRIDE + 1 + usize::from(x1)] |= bit;
        t[OFF + 2 * TABLE_STRIDE + usize::from(y0)] |= bit;
        t[OFF + 3 * TABLE_STRIDE + 1 + usize::from(y1)] |= bit;
        bit <<= 1;
    }
}

/// Scatters up to 64 edges' doubled cell spans (`2 * cell`) into lane `LANE`
/// (0 or 1) of the interleaved two-plane table with native 8-byte indexed
/// addressing and no bounds checks. O(s) for s <= 64 edges.
#[inline(always)]
fn scatter_two_plane_lane<const LANE: usize>(
    t: &mut [u64; TWO_PLANE_U64_BUF],
    sx0: &[u8],
    sx1: &[u8],
    sy0: &[u8],
    sy1: &[u8],
) {
    let mut bit = 1u64;
    for (((&x0, &x1), &y0), &y1) in sx0.iter().zip(sx1).zip(sy0).zip(sy1) {
        debug_assert!(
            x0 < (2 * CELLS) as u8
                && x1 < (2 * CELLS) as u8
                && y0 < (2 * CELLS) as u8
                && y1 < (2 * CELLS) as u8
        );
        t[LANE + usize::from(x0)] |= bit;
        t[TWO_TABLE_STRIDE + 2 + LANE + usize::from(x1)] |= bit;
        t[2 * TWO_TABLE_STRIDE + LANE + usize::from(y0)] |= bit;
        t[3 * TWO_TABLE_STRIDE + 2 + LANE + usize::from(y1)] |= bit;
        bit <<= 1;
    }
}

/// Bit mask of edges in the one-plane table at `OFF` whose cell spans
/// intersect `[x0..=x1] × [y0..=y1]`. O(1).
#[inline(always)]
fn lookup_plane<const OFF: usize, const LEN: usize>(
    t: &[u64; LEN],
    x0: u8,
    x1: u8,
    y0: u8,
    y1: u8,
) -> u64 {
    debug_assert!(x0 < CELLS as u8 && x1 < CELLS as u8 && y0 < CELLS as u8 && y1 < CELLS as u8);
    t[OFF + usize::from(x1)]
        & t[OFF + 2 * TABLE_STRIDE + usize::from(y1)]
        & !(t[OFF + TABLE_STRIDE + usize::from(x0)] | t[OFF + 3 * TABLE_STRIDE + usize::from(y0)])
}

/// Bit mask of plane-0 edges in the interleaved two-plane table for doubled
/// span indices `[x0..=x1] × [y0..=y1]`. O(1).
#[inline(always)]
fn lookup_two_p0(t: &[u64; TWO_PLANE_U64_BUF], x0: u8, x1: u8, y0: u8, y1: u8) -> u64 {
    t[usize::from(x1)]
        & t[2 * TWO_TABLE_STRIDE + usize::from(y1)]
        & !(t[TWO_TABLE_STRIDE + usize::from(x0)] | t[3 * TWO_TABLE_STRIDE + usize::from(y0)])
}

/// Bit masks `(plane0, plane1)` of edges in the interleaved two-plane table
/// for doubled span indices `[x0..=x1] × [y0..=y1]`, loaded as four adjacent
/// 128-bit pairs so LLVM vectorises the four loads and bitwise ops. O(1).
#[inline(always)]
fn lookup_two_both(t: &[u64; TWO_PLANE_U64_BUF], x0: u8, x1: u8, y0: u8, y1: u8) -> (u64, u64) {
    let i_x1 = usize::from(x1);
    let i_y1 = 2 * TWO_TABLE_STRIDE + usize::from(y1);
    let i_x0 = TWO_TABLE_STRIDE + usize::from(x0);
    let i_y0 = 3 * TWO_TABLE_STRIDE + usize::from(y0);
    let (a0, a1) = (t[i_x1], t[i_x1 + 1]);
    let (b0, b1) = (t[i_y1], t[i_y1 + 1]);
    let (c0, c1) = (t[i_x0], t[i_x0 + 1]);
    let (d0, d1) = (t[i_y0], t[i_y0 + 1]);
    (a0 & b0 & !(c0 | d0), a1 & b1 & !(c1 | d1))
}

/// Computes per-edge cell spans in SOA arrays (`sx0`, `sx1`, `sy0`, `sy1`),
/// shifted left by `INDEX_SHIFT` (`0` for single-plane 8-byte stride, `1` for
/// interleaved two-plane 16-byte stride), and closing-edge links (`next_pt`)
/// from `points` and `contours`. O(n) for n points.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn build_spans_soa<const N: usize, const INDEX_SHIFT: u32>(
    points: &[P],
    contours: &[SmallContour],
    bounds: [i32; 4],
    sx0: &mut [u8; N],
    sx1: &mut [u8; N],
    sy0: &mut [u8; N],
    sy1: &mut [u8; N],
    next_pt: &mut [u8; N],
) -> (usize, usize) {
    let fit = |extent: i32| u32::BITS - (extent as u32 / CELLS as u32).leading_zeros();
    let shift_x = fit(bounds[2].wrapping_sub(bounds[0]));
    let shift_y = fit(bounds[3].wrapping_sub(bounds[1]));
    let bx = bounds[0];
    let by = bounds[1];
    let max_x = (bounds[2].wrapping_sub(bx) as u32 >> shift_x) as usize & (CELLS - 1);
    let max_y = (bounds[3].wrapping_sub(by) as u32 >> shift_y) as usize & (CELLS - 1);

    let mut cx = [0u8; N];
    let mut cy = [0u8; N];
    for ((&p, x), y) in points.iter().zip(&mut cx).zip(&mut cy) {
        let cell_x = ((p[0].wrapping_sub(bx) as u32 >> shift_x) & (CELLS as u32 - 1)) as u8;
        let cell_y = ((p[1].wrapping_sub(by) as u32 >> shift_y) & (CELLS as u32 - 1)) as u8;
        *x = cell_x << INDEX_SHIFT;
        *y = cell_y << INDEX_SHIFT;
    }

    let n = points.len().min(N);
    let m = n.saturating_sub(1);
    for (((&a, &b), lo), hi) in cx[..m]
        .iter()
        .zip(&cx[1..n])
        .zip(&mut sx0[..m])
        .zip(&mut sx1[..m])
    {
        *lo = a.min(b);
        *hi = a.max(b);
    }
    for (((&a, &b), lo), hi) in cy[..m]
        .iter()
        .zip(&cy[1..n])
        .zip(&mut sy0[..m])
        .zip(&mut sy1[..m])
    {
        *lo = a.min(b);
        *hi = a.max(b);
    }

    for contour in contours {
        let (start, end) = (contour.start as usize, contour.end as usize);
        let last = end - 1;
        let (ax, bx_) = (cx[last], cx[start]);
        sx0[last] = ax.min(bx_);
        sx1[last] = ax.max(bx_);
        let (ay, by_) = (cy[last], cy[start]);
        sy0[last] = ay.min(by_);
        sy1[last] = ay.max(by_);
        next_pt[last] = start as u8;
    }
    (max_x, max_y)
}

/// Collinear/touching endpoint fallback of segment intersection when at least
/// one orientation determinant is zero. O(1).
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn crosses_touch(a: P, b: P, c: P, d: P, d1: i64, d2: i64, d3: i64, d4: i64) -> bool {
    (d1 == 0 && within(c, d, a))
        || (d2 == 0 && within(c, d, b))
        || (d3 == 0 && within(a, b, c))
        || (d4 == 0 && within(a, b, d))
}

/// Exact segment intersection test for segments whose bounding boxes already
/// meet, with the rare collinear/touching fallback out of line. O(1).
#[inline(always)]
fn crosses_fast(a: P, b: P, c: P, d: P) -> bool {
    let (ax, ay) = (i64::from(a[0]), i64::from(a[1]));
    let (abx, aby) = (i64::from(b[0]) - ax, i64::from(b[1]) - ay);
    let (cx, cy) = (i64::from(c[0]), i64::from(c[1]));
    let (dx, dy) = (i64::from(d[0]), i64::from(d[1]));
    let d3 = abx * (cy - ay) - aby * (cx - ax);
    let d4 = abx * (dy - ay) - aby * (dx - ax);
    if d3 != 0 && d4 != 0 && (d3 ^ d4) >= 0 {
        return false;
    }
    let (cdx, cdy) = (dx - cx, dy - cy);
    let d1 = cdx * (ay - cy) - cdy * (ax - cx);
    let d2 = cdx * (i64::from(b[1]) - cy) - cdy * (i64::from(b[0]) - cx);
    if d1 != 0 && d2 != 0 && (d1 ^ d2) >= 0 {
        return false;
    }
    (d1 != 0 && d2 != 0 && d3 != 0 && d4 != 0) || crosses_touch(a, b, c, d, d1, d2, d3, d4)
}

/// Shared read-only outline references and mutable work budget passed as a
/// single pointer into [`meets_any_u64`] and [`meets_any_pair`], freeing
/// caller registers and collapsing two-plane candidate checks into one call.
struct MeetCtx<'a, const N: usize> {
    points: &'a [P],
    next_pt: &'a [u8; N],
    budget: &'a mut Budget,
}

/// Tests edge `k` (with precomputed endpoints `a`, `b` and bbox) against every
/// edge `BASE + bit` set in `bits`. O(e) for e candidate edges.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn test_bits_u64<const BASE: usize, const N: usize>(
    points: &[P],
    next_pt: &[u8; N],
    a: P,
    b: P,
    ax0: i32,
    ax1: i32,
    ay0: i32,
    ay1: i32,
    mut bits: u64,
    spent: &mut u64,
    limit: u64,
) -> bool {
    while bits != 0 {
        let j = BASE + bits.trailing_zeros() as usize;
        bits &= bits - 1;
        *spent = spent.saturating_add(1);
        if *spent > limit {
            return true;
        }
        let c = points[j];
        let d = points[usize::from(next_pt[j])];
        if ax0 <= c[0].max(d[0])
            && c[0].min(d[0]) <= ax1
            && ay0 <= c[1].max(d[1])
            && c[1].min(d[1]) <= ay1
            && crosses_fast(a, b, c, d)
        {
            return true;
        }
    }
    false
}

/// Tests edge `k` against every edge index `BASE + bit` set in `bits` on
/// borrowed points without duplicate closing vertices, charging `budget`
/// once per candidate pair. O(e) for e candidate edges.
#[inline(never)]
fn meets_any_u64<const BASE: usize, const N: usize>(
    ctx: &mut MeetCtx<'_, N>,
    k: usize,
    bits: u64,
) -> bool {
    let points = ctx.points;
    let next_pt = ctx.next_pt;
    let a = points[k];
    let b = points[usize::from(next_pt[k])];
    let (ax0, ax1) = (a[0].min(b[0]), a[0].max(b[0]));
    let (ay0, ay1) = (a[1].min(b[1]), a[1].max(b[1]));
    let mut spent = ctx.budget.spent;
    let hit = test_bits_u64::<BASE, N>(
        points,
        next_pt,
        a,
        b,
        ax0,
        ax1,
        ay0,
        ay1,
        bits,
        &mut spent,
        ctx.budget.limit,
    );
    ctx.budget.spent = spent;
    hit
}

/// Tests edge `k` against every edge set in plane 0 (`m0`, edges `0..64`) and
/// plane 1 (`m1`, edges `64..128`) in a single call, computing edge `k`'s
/// bounding box and charging `budget` once across both planes. O(e) for e
/// candidate edges.
#[inline(never)]
fn meets_any_pair<const N: usize>(ctx: &mut MeetCtx<'_, N>, k: usize, m0: u64, m1: u64) -> bool {
    let points = ctx.points;
    let next_pt = ctx.next_pt;
    let a = points[k];
    let b = points[usize::from(next_pt[k])];
    let (ax0, ax1) = (a[0].min(b[0]), a[0].max(b[0]));
    let (ay0, ay1) = (a[1].min(b[1]), a[1].max(b[1]));
    let mut spent = ctx.budget.spent;
    let limit = ctx.budget.limit;
    let hit = (m0 != 0
        && test_bits_u64::<0, N>(
            points, next_pt, a, b, ax0, ax1, ay0, ay1, m0, &mut spent, limit,
        ))
        || (m1 != 0
            && test_bits_u64::<64, N>(
                points, next_pt, a, b, ax0, ax1, ay0, ay1, m1, &mut spent, limit,
            ));
    ctx.budget.spent = spent;
    hit
}

/// Bit-set crossing test on borrowed points without duplicate closing
/// vertices. The final two edges (`n - 2`, `n - 1`) are never queried as
/// earlier non-consecutive edges, so 1 plane of 64-bit rows covers `n <= 66`
/// and 2 planes cover `n <= 130` with native 8-byte indexed addressing and
/// register-held `earlier` masks. O(s + q) for s edges and q candidate pairs.
fn table_crossing_borrowed(
    points: &[P],
    contours: &[SmallContour],
    bounds: [i32; 4],
    budget: &mut Budget,
) -> bool {
    let n = points.len();
    if n == 0 {
        return false;
    }
    if !budget.charge(8 * n as u64 + 4 * CELLS as u64) {
        return true;
    }
    if n <= 66 {
        table_crossing_one_plane(points, contours, bounds, budget)
    } else if n <= 130 {
        table_crossing_two_planes(points, contours, bounds, budget)
    } else {
        table_crossing_words::<4, 256>(points, contours, bounds, budget)
    }
}

/// Crossing test for `n <= 66` edges using a single 64-bit plane.
/// O(s + q) for s edges and q candidate pairs.
#[inline(never)]
fn table_crossing_one_plane(
    points: &[P],
    contours: &[SmallContour],
    bounds: [i32; 4],
    budget: &mut Budget,
) -> bool {
    const N: usize = 66;
    let n = points.len();
    let mut sx0 = [0u8; N];
    let mut sx1 = [0u8; N];
    let mut sy0 = [0u8; N];
    let mut sy1 = [0u8; N];
    let mut next_pt = next_seq::<N>();
    let (max_x, max_y) = build_spans_soa::<N, 0>(
        points,
        contours,
        bounds,
        &mut sx0,
        &mut sx1,
        &mut sy0,
        &mut sy1,
        &mut next_pt,
    );
    let mut t0 = [0u64; ONE_PLANE_BUF];
    let scatter = n.saturating_sub(2);
    scatter_plane::<0, ONE_PLANE_BUF>(
        &mut t0,
        &sx0[..scatter],
        &sx1[..scatter],
        &sy0[..scatter],
        &sy1[..scatter],
    );
    prefix_or_one_plane(&mut t0[..PLANE_STRIDE], max_x, max_y);

    let mut ctx = MeetCtx {
        points,
        next_pt: &next_pt,
        budget,
    };
    let mut e0 = 0u64;
    for (c_idx, contour) in contours.iter().enumerate() {
        let (start, end) = (contour.start as usize, contour.end as usize);
        let last_k = end - 1;
        if c_idx > 0 {
            for (k, (((&x0, &x1), &y0), &y1)) in (start..start + 2).zip(
                sx0[start..start + 2]
                    .iter()
                    .zip(&sx1[start..start + 2])
                    .zip(&sy0[start..start + 2])
                    .zip(&sy1[start..start + 2]),
            ) {
                let m = lookup_plane::<0, ONE_PLANE_BUF>(&t0, x0, x1, y0, y1) & e0;
                if m != 0 && meets_any_u64::<0, N>(&mut ctx, k, m) {
                    return true;
                }
            }
        }
        let mut bit = 1u64 << (start & 63);
        for (k, (((&x0, &x1), &y0), &y1)) in (start + 2..last_k).zip(
            sx0[start + 2..last_k]
                .iter()
                .zip(&sx1[start + 2..last_k])
                .zip(&sy0[start + 2..last_k])
                .zip(&sy1[start + 2..last_k]),
        ) {
            e0 |= bit;
            bit <<= 1;
            let m = lookup_plane::<0, ONE_PLANE_BUF>(&t0, x0, x1, y0, y1) & e0;
            if m != 0 && meets_any_u64::<0, N>(&mut ctx, k, m) {
                return true;
            }
        }
        e0 |= 1u64 << ((last_k - 2) & 63);
        let m = lookup_plane::<0, ONE_PLANE_BUF>(
            &t0,
            sx0[last_k],
            sx1[last_k],
            sy0[last_k],
            sy1[last_k],
        ) & (e0 & !(1u64 << (start & 63)));
        if m != 0 && meets_any_u64::<0, N>(&mut ctx, last_k, m) {
            return true;
        }
        if c_idx + 1 < contours.len() {
            e0 |= 3u64 << ((end - 2) & 63);
        }
    }
    false
}

/// Crossing test for `67 <= n <= 130` edges using an interleaved two-plane
/// 128-bit table (`[plane0, plane1]` adjacent `u64` words per cell, plane 0
/// for edges `0..64` and plane 1 for edges `64..n - 2`). Edges with `prev < 64`
/// query only plane 0 with register-held `e0`; later edges have `e0 == u64::MAX`
/// for all non-closing edges and query both planes via 128-bit adjacent loads
/// with register-held `e1`. O(s + q) for s edges and q candidate pairs.
#[inline(never)]
fn table_crossing_two_planes(
    points: &[P],
    contours: &[SmallContour],
    bounds: [i32; 4],
    budget: &mut Budget,
) -> bool {
    const N: usize = 130;
    let n = points.len();
    let mut sx0 = [0u8; N];
    let mut sx1 = [0u8; N];
    let mut sy0 = [0u8; N];
    let mut sy1 = [0u8; N];
    let mut next_pt = next_seq::<N>();
    let (max_x, max_y) = build_spans_soa::<N, 1>(
        points,
        contours,
        bounds,
        &mut sx0,
        &mut sx1,
        &mut sy0,
        &mut sy1,
        &mut next_pt,
    );
    let mut buf = TwoPlaneBuf([0u64; TWO_PLANE_U64_BUF]);
    let t = &mut buf.0;
    scatter_two_plane_lane::<0>(t, &sx0[..64], &sx1[..64], &sy0[..64], &sy1[..64]);
    let p1_end = n - 2;
    scatter_two_plane_lane::<1>(
        t,
        &sx0[64..p1_end],
        &sx1[64..p1_end],
        &sy0[64..p1_end],
        &sy1[64..p1_end],
    );
    prefix_or_two_planes_128(&mut t[..4 * TWO_TABLE_STRIDE], max_x, max_y);

    let mut ctx = MeetCtx {
        points,
        next_pt: &next_pt,
        budget,
    };
    let mut e0 = 0u64;
    let mut e1 = 0u64;
    for (c_idx, contour) in contours.iter().enumerate() {
        let (start, end) = (contour.start as usize, contour.end as usize);
        let last_k = end - 1;
        if c_idx > 0 {
            if e1 == 0 {
                for (k, (((&x0, &x1), &y0), &y1)) in (start..start + 2).zip(
                    sx0[start..start + 2]
                        .iter()
                        .zip(&sx1[start..start + 2])
                        .zip(&sy0[start..start + 2])
                        .zip(&sy1[start..start + 2]),
                ) {
                    let m0 = lookup_two_p0(t, x0, x1, y0, y1) & e0;
                    if m0 != 0 && meets_any_u64::<0, N>(&mut ctx, k, m0) {
                        return true;
                    }
                }
            } else {
                for (k, (((&x0, &x1), &y0), &y1)) in (start..start + 2).zip(
                    sx0[start..start + 2]
                        .iter()
                        .zip(&sx1[start..start + 2])
                        .zip(&sy0[start..start + 2])
                        .zip(&sy1[start..start + 2]),
                ) {
                    let (r0, r1) = lookup_two_both(t, x0, x1, y0, y1);
                    let m0 = r0 & e0;
                    let m1 = r1 & e1;
                    if (m0 | m1) != 0 && meets_any_pair(&mut ctx, k, m0, m1) {
                        return true;
                    }
                }
            }
        }

        // First sub-range: prev = k - 2 < 64 (so k < 66), plane 1 is still empty.
        let split = last_k.min(66);
        if start + 2 < split {
            let mut bit = 1u64 << (start & 63);
            for (k, (((&x0, &x1), &y0), &y1)) in (start + 2..split).zip(
                sx0[start + 2..split]
                    .iter()
                    .zip(&sx1[start + 2..split])
                    .zip(&sy0[start + 2..split])
                    .zip(&sy1[start + 2..split]),
            ) {
                e0 |= bit;
                bit <<= 1;
                let m0 = lookup_two_p0(t, x0, x1, y0, y1) & e0;
                if m0 != 0 && meets_any_u64::<0, N>(&mut ctx, k, m0) {
                    return true;
                }
            }
        }

        // Second sub-range: prev = k - 2 >= 64 (so k >= 66), every edge in
        // plane 0 (0..64) is already <= k - 2 and non-closing, so e0 is all 1s.
        let hi_start = (start + 2).max(66);
        if hi_start < last_k {
            debug_assert_eq!(e0, u64::MAX);
            let mut bit = 1u64 << ((hi_start - 2) & 63);
            for (k, (((&x0, &x1), &y0), &y1)) in (hi_start..last_k).zip(
                sx0[hi_start..last_k]
                    .iter()
                    .zip(&sx1[hi_start..last_k])
                    .zip(&sy0[hi_start..last_k])
                    .zip(&sy1[hi_start..last_k]),
            ) {
                e1 |= bit;
                bit <<= 1;
                let (r0, r1) = lookup_two_both(t, x0, x1, y0, y1);
                let m0 = r0 & e0;
                let m1 = r1 & e1;
                if (m0 | m1) != 0 && meets_any_pair(&mut ctx, k, m0, m1) {
                    return true;
                }
            }
        }

        // Closing edge k = last_k: shares `start` with edge `start`.
        let prev = last_k - 2;
        if prev < 64 {
            e0 |= 1u64 << prev;
        } else {
            e1 |= 1u64 << (prev - 64);
        }
        let (x0, x1, y0, y1) = (sx0[last_k], sx1[last_k], sy0[last_k], sy1[last_k]);
        let mask0 = if start < 64 {
            e0 & !(1u64 << start)
        } else {
            e0
        };
        let mask1 = if start >= 64 {
            e1 & !(1u64 << (start - 64))
        } else {
            e1
        };
        let (m0, m1) = if mask1 != 0 {
            let (r0, r1) = lookup_two_both(t, x0, x1, y0, y1);
            (r0 & mask0, r1 & mask1)
        } else {
            (lookup_two_p0(t, x0, x1, y0, y1) & mask0, 0)
        };
        if (m0 | m1) != 0 && meets_any_pair(&mut ctx, last_k, m0, m1) {
            return true;
        }

        if c_idx + 1 < contours.len() {
            for e in end - 2..end {
                if e < 64 {
                    e0 |= 1u64 << e;
                } else {
                    e1 |= 1u64 << (e - 64);
                }
            }
        }
    }
    false
}

/// Inclusive bitwise-OR prefix sum over `rows` in place. O(r × W) for r rows.
#[inline(always)]
fn prefix_or<const W: usize>(rows: &mut [[u64; W]]) {
    let Some((first, rest)) = rows.split_first_mut() else {
        return;
    };
    let mut acc = *first;
    for row in rest {
        for (a, r) in acc.iter_mut().zip(row.iter_mut()) {
            *a |= *r;
            *r = *a;
        }
    }
}

/// Crossing test for `131..=256` edges using `W`-word (power of two) bit
/// sets over the [`CELLS`] × [`CELLS`] grid. Out of line so only the chosen
/// table size is allocated on the stack. O(s × W + q) for s edges and q
/// candidate pairs.
#[inline(never)]
fn table_crossing_words<const W: usize, const N: usize>(
    points: &[P],
    contours: &[SmallContour],
    bounds: [i32; 4],
    budget: &mut Budget,
) -> bool {
    let fit = |extent: i32| u32::BITS - (extent as u32 / CELLS as u32).leading_zeros();
    let shift_x = fit(bounds[2].wrapping_sub(bounds[0]));
    let shift_y = fit(bounds[3].wrapping_sub(bounds[1]));
    let bx = bounds[0];
    let by = bounds[1];
    let max_x = (bounds[2].wrapping_sub(bx) as u32 >> shift_x) as usize & (CELLS - 1);
    let max_y = (bounds[3].wrapping_sub(by) as u32 >> shift_y) as usize & (CELLS - 1);

    // Map each point to its grid cell (x, y) in a tight loop free of table
    // addressing so the scatter loop below keeps all pointers in registers.
    let mut cells = [[0u8; 2]; N];
    for (&p, slot) in points.iter().zip(&mut cells) {
        *slot = [
            ((p[0].wrapping_sub(bx) as u32 >> shift_x) & (CELLS as u32 - 1)) as u8,
            ((p[1].wrapping_sub(by) as u32 >> shift_y) & (CELLS as u32 - 1)) as u8,
        ];
    }

    // Flat 4-table buffer so zero-initialisation is a single memset and all
    // four tables share one base pointer.
    let mut tables = [[0u64; W]; 4 * TABLE_STRIDE];
    let mut spans = [[0u8; 4]; N];
    let mut next_pt = [0u8; N];
    let max_bits = 64 * W;
    let w_mask = W - 1;
    for contour in contours {
        let (start, end) = (contour.start as usize, contour.end as usize);
        let c_cells = &cells[start..end];
        let [fx, fy] = c_cells[0];
        let (mut px, mut py) = (usize::from(fx), usize::from(fy));
        let (fx, fy) = (px, py);
        let last_k = end - 1;
        // Split edges into 64-edge word chunks so `w` is loop-invariant and
        // LLVM hoists `tables + 8*w` into one base register across all four
        // table ORs; edges >= 64*W (at most the last two of the outline) are
        // never queried as earlier edges so they need no table bits.
        let mut pos = start;
        while pos < last_k {
            let w_raw = pos >> 6;
            let chunk_end = last_k.min((w_raw + 1) << 6);
            let rel_start = pos - start;
            let rel_end = chunk_end - start;
            if w_raw < W {
                let w = w_raw & w_mask;
                let mut bit = 1u64 << (pos & 63);
                for (((k, &[qx, qy]), span_slot), next_slot) in (pos..chunk_end)
                    .zip(&c_cells[rel_start + 1..rel_end + 1])
                    .zip(&mut spans[pos..chunk_end])
                    .zip(&mut next_pt[pos..chunk_end])
                {
                    let (qx, qy) = (usize::from(qx), usize::from(qy));
                    let (x0, x1) = (px.min(qx), px.max(qx));
                    let (y0, y1) = (py.min(qy), py.max(qy));
                    tables[x0 & (CELLS - 1)][w] |= bit;
                    tables[TABLE_STRIDE + 1 + (x1 & (CELLS - 1))][w] |= bit;
                    tables[2 * TABLE_STRIDE + (y0 & (CELLS - 1))][w] |= bit;
                    tables[3 * TABLE_STRIDE + 1 + (y1 & (CELLS - 1))][w] |= bit;
                    *span_slot = [x0 as u8, x1 as u8, y0 as u8, y1 as u8];
                    *next_slot = (k + 1) as u8;
                    bit <<= 1;
                    px = qx;
                    py = qy;
                }
            } else {
                for (((k, &[qx, qy]), span_slot), next_slot) in (pos..chunk_end)
                    .zip(&c_cells[rel_start + 1..rel_end + 1])
                    .zip(&mut spans[pos..chunk_end])
                    .zip(&mut next_pt[pos..chunk_end])
                {
                    let (qx, qy) = (usize::from(qx), usize::from(qy));
                    let (x0, x1) = (px.min(qx), px.max(qx));
                    let (y0, y1) = (py.min(qy), py.max(qy));
                    *span_slot = [x0 as u8, x1 as u8, y0 as u8, y1 as u8];
                    *next_slot = (k + 1) as u8;
                    px = qx;
                    py = qy;
                }
            }
            pos = chunk_end;
        }
        let (x0, x1) = (px.min(fx), px.max(fx));
        let (y0, y1) = (py.min(fy), py.max(fy));
        if last_k < max_bits {
            let w = (last_k >> 6) & w_mask;
            let bit = 1u64 << (last_k & 63);
            tables[x0 & (CELLS - 1)][w] |= bit;
            tables[TABLE_STRIDE + 1 + (x1 & (CELLS - 1))][w] |= bit;
            tables[2 * TABLE_STRIDE + (y0 & (CELLS - 1))][w] |= bit;
            tables[3 * TABLE_STRIDE + 1 + (y1 & (CELLS - 1))][w] |= bit;
        }
        spans[last_k] = [x0 as u8, x1 as u8, y0 as u8, y1 as u8];
        next_pt[last_k] = start as u8;
    }

    prefix_or(&mut tables[..=max_x]);
    if max_x > 0 {
        prefix_or(&mut tables[TABLE_STRIDE + 1..=TABLE_STRIDE + max_x]);
    }
    prefix_or(&mut tables[2 * TABLE_STRIDE..=2 * TABLE_STRIDE + max_y]);
    if max_y > 0 {
        prefix_or(&mut tables[3 * TABLE_STRIDE + 1..=3 * TABLE_STRIDE + max_y]);
    }

    let mut earlier = [0u64; W];
    for (c_idx, contour) in contours.iter().enumerate() {
        let (start, end) = (contour.start as usize, contour.end as usize);
        if c_idx > 0 {
            for (k, &span) in (start..start + 2).zip(&spans[start..start + 2]) {
                if query_edge::<W, N>(points, &next_pt, &tables, &earlier, span, k, None, budget) {
                    return true;
                }
            }
        }
        let last_k = end - 1;
        for (offset, &span) in spans[start + 2..last_k].iter().enumerate() {
            let prev = start + offset;
            earlier[(prev >> 6) & w_mask] |= 1u64 << (prev & 63);
            if query_edge::<W, N>(
                points,
                &next_pt,
                &tables,
                &earlier,
                span,
                prev + 2,
                None,
                budget,
            ) {
                return true;
            }
        }
        let prev = last_k - 2;
        earlier[(prev >> 6) & w_mask] |= 1u64 << (prev & 63);
        if query_edge::<W, N>(
            points,
            &next_pt,
            &tables,
            &earlier,
            spans[last_k],
            last_k,
            Some(start),
            budget,
        ) {
            return true;
        }
        if c_idx + 1 < contours.len() {
            for e in end - 2..end {
                earlier[(e >> 6) & w_mask] |= 1u64 << (e & 63);
            }
        }
    }
    false
}

/// Intersects the four prefix-OR tables for edge `k`'s `span` against
/// `earlier`, masking `skip` when present, and tests any candidate pairs.
/// O(W + q) for q candidate pairs.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn query_edge<const W: usize, const N: usize>(
    points: &[P],
    next_pt: &[u8; N],
    tables: &[[u64; W]; 4 * TABLE_STRIDE],
    earlier: &[u64; W],
    span: [u8; 4],
    k: usize,
    skip: Option<usize>,
    budget: &mut Budget,
) -> bool {
    let x0 = usize::from(span[0]) & (CELLS - 1);
    let x1 = usize::from(span[1]) & (CELLS - 1);
    let y0 = usize::from(span[2]) & (CELLS - 1);
    let y1 = usize::from(span[3]) & (CELLS - 1);
    let after_x = &tables[x1];
    let before_x = &tables[TABLE_STRIDE + x0];
    let after_y = &tables[2 * TABLE_STRIDE + y1];
    let before_y = &tables[3 * TABLE_STRIDE + y0];
    let mut meeting = [0u64; W];
    let mut any = 0u64;
    for w in 0..W {
        let m = after_x[w] & after_y[w] & !(before_x[w] | before_y[w]) & earlier[w];
        meeting[w] = m;
        any |= m;
    }
    if any == 0 {
        return false;
    }
    if let Some(skip) = skip {
        meeting[(skip >> 6) & (W - 1)] &= !(1u64 << (skip & 63));
        any = 0;
        for &m in &meeting {
            any |= m;
        }
        if any == 0 {
            return false;
        }
    }
    meets_any_borrowed::<W, N>(points, next_pt, k, &meeting, budget)
}

/// Tests edge `k` against every earlier edge set in `among` on borrowed
/// points without duplicate closing vertices, charging `budget` once per
/// candidate pair. O(e) for e candidate edges.
#[inline(never)]
fn meets_any_borrowed<const W: usize, const N: usize>(
    points: &[P],
    next_pt: &[u8; N],
    k: usize,
    among: &[u64; W],
    budget: &mut Budget,
) -> bool {
    let a = points[k];
    let b = points[usize::from(next_pt[k])];
    let (ax0, ax1) = (a[0].min(b[0]), a[0].max(b[0]));
    let (ay0, ay1) = (a[1].min(b[1]), a[1].max(b[1]));
    let mut spent = budget.spent;
    let limit = budget.limit;
    for (word, &bits_init) in among.iter().enumerate() {
        let mut bits = bits_init;
        while bits != 0 {
            let j = word * 64 + bits.trailing_zeros() as usize;
            bits &= bits - 1;
            spent = spent.saturating_add(1);
            if spent > limit {
                budget.spent = spent;
                return true;
            }
            let c = points[j];
            let d = points[usize::from(next_pt[j])];
            if ax0 <= c[0].max(d[0])
                && c[0].min(d[0]) <= ax1
                && ay0 <= c[1].max(d[1])
                && c[1].min(d[1]) <= ay1
                && crosses(a, b, c, d)
            {
                budget.spent = spent;
                return true;
            }
        }
    }
    budget.spent = spent;
    false
}

/// Winding test on borrowed contours without duplicate closing vertices.
/// O(c² + r) for c contours and r ray-tested edges.
fn miswound_borrowed(points: &[P], contours: &[SmallContour], budget: &mut Budget) -> bool {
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
            if encloses_open(&points[around.start as usize..around.end as usize], v) {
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

/// Exact orientation test for an edge that straddles the horizontal ray at
/// `v[1]`. Kept out of line so [`encloses_open`] never vectorises 64-bit
/// multiplies across non-straddling edges. O(1).
#[cold]
#[inline(never)]
fn ray_crosses(p: P, q: P, v: P, q_above: bool) -> bool {
    let (low, high) = if q_above { (p, q) } else { (q, p) };
    orient(low, high, v) > 0
}

/// Half-open +x ray test on an open ring (closing edge from last point back
/// to first): skips monotonic runs on one side of `v[1]` four points at a
/// time and calls [`ray_crosses`] only when an edge straddles `v[1]`. O(e)
/// for e edges.
#[inline(never)]
fn encloses_open(ring: &[P], v: P) -> bool {
    let vy = v[1];
    let n = ring.len();
    let mut prev = ring[n - 1];
    let mut above = prev[1] > vy;
    let mut inside = false;
    let mut i = 0;
    while i < n {
        if above {
            for chunk in ring[i..].chunks_exact(4) {
                if chunk[0][1]
                    .min(chunk[1][1])
                    .min(chunk[2][1].min(chunk[3][1]))
                    > vy
                {
                    i += 4;
                } else {
                    break;
                }
            }
            while i < n && ring[i][1] > vy {
                i += 1;
            }
        } else {
            for chunk in ring[i..].chunks_exact(4) {
                if chunk[0][1]
                    .max(chunk[1][1])
                    .max(chunk[2][1].max(chunk[3][1]))
                    <= vy
                {
                    i += 4;
                } else {
                    break;
                }
            }
            while i < n && ring[i][1] <= vy {
                i += 1;
            }
        }
        if i == n {
            break;
        }
        let q = ring[i];
        let p = if i == 0 { prev } else { ring[i - 1] };
        above = !above;
        inside ^= ray_crosses(p, q, v, above);
        prev = q;
        i += 1;
    }
    inside
}

/// General path of [`test`] for larger outlines or outlines requiring point
/// deduplication. O(as for [`overlaps_within`]).
#[cold]
#[inline(never)]
fn test_large(outline: &Polygons, budget: &mut Budget) -> bool {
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
    let (cdx, cdy) = (
        i64::from(d[0]) - i64::from(c[0]),
        i64::from(d[1]) - i64::from(c[1]),
    );
    let d1 = cdx * (i64::from(a[1]) - i64::from(c[1])) - cdy * (i64::from(a[0]) - i64::from(c[0]));
    let d2 = cdx * (i64::from(b[1]) - i64::from(c[1])) - cdy * (i64::from(b[0]) - i64::from(c[0]));
    if d1 != 0 && d2 != 0 && (d1 ^ d2) >= 0 {
        return false;
    }
    let (abx, aby) = (
        i64::from(b[0]) - i64::from(a[0]),
        i64::from(b[1]) - i64::from(a[1]),
    );
    let d3 = abx * (i64::from(c[1]) - i64::from(a[1])) - aby * (i64::from(c[0]) - i64::from(a[0]));
    let d4 = abx * (i64::from(d[1]) - i64::from(a[1])) - aby * (i64::from(d[0]) - i64::from(a[0]));
    if d3 != 0 && d4 != 0 && (d3 ^ d4) >= 0 {
        return false;
    }
    if d1 != 0 && d2 != 0 && d3 != 0 && d4 != 0 {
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
