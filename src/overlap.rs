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
//!      tables of bit sets (1, 2, or 4 64-bit words per cell by edge
//!      count): the edges whose spans start at or before each column,
//!      those whose spans end before it, and the same for rows. The
//!      earlier edges whose spans meet an edge's in both axes, but the
//!      one before it, are then four lookups and a few bitwise operations
//!      away, and each is tested exactly;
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
        // Pass 1: pure min/max bounding box over the contour's points.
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

/// Fast `i32` check of repeats, folds, and midpoint-shifted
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

/// Stride (rows per prefix-OR table) in the bit-set tables.
const TABLE_STRIDE: usize = CELLS + 1;

/// 16-byte-aligned backing buffer for the four prefix-OR tables of `W`
/// interleaved 64-bit planes (`W ∈ {1, 2, 4}`), padded at the tail so
/// indexing by `usize::from(span_byte) * STEP` (where `W = 2` pre-doubles
/// span bytes so `STEP = 1`) is statically in bounds without masking.
#[repr(align(16))]
struct TableBuf<const LEN: usize>([u64; LEN]);

/// Flat `u64` buffer length for [`TableBuf`] with `W` interleaved planes.
const fn table_buf_len(w: usize) -> usize {
    let step = if w == 2 { 1 } else { w };
    (3 * TABLE_STRIDE + 2) * w + 255 * step
}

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

/// Sets bit `index` (`index < 64 * W`) in a `W`-word bit set. O(W).
#[inline(always)]
fn set_bit<const W: usize>(words: &mut [u64; W], index: usize) {
    let bit = 1u64 << (index & 63);
    if W == 1 {
        words[0] |= bit;
        return;
    }
    let word = index >> 6;
    for (w, slot) in words.iter_mut().enumerate() {
        if w == word {
            *slot |= bit;
        }
    }
}

/// Clears bit `index` (`index < 64 * W`) in a `W`-word bit set. O(W).
#[inline(always)]
fn clear_bit<const W: usize>(words: &mut [u64; W], index: usize) {
    let mask = !(1u64 << (index & 63));
    if W == 1 {
        words[0] &= mask;
        return;
    }
    let word = index >> 6;
    for (w, slot) in words.iter_mut().enumerate() {
        if w == word {
            *slot &= mask;
        }
    }
}

/// Inclusive bitwise-OR prefix sums over two flat `W`-word-per-cell tables
/// (`CELLS * W` words each) up to cell `max` in one 2×-unrolled loop.
/// O(max × W).
#[inline(always)]
fn prefix_or_pair<const W: usize>(a: &mut [u64], b: &mut [u64], max: usize) {
    let max = max.min(CELLS - 1);
    if max == 0 {
        return;
    }
    let a = &mut a[..CELLS * W];
    let b = &mut b[..CELLS * W];
    let mut va = [0u64; W];
    let mut vb = [0u64; W];
    va.copy_from_slice(&a[..W]);
    vb.copy_from_slice(&b[..W]);
    let step = |acc: &mut [u64; W], row: &mut [u64]| {
        for (x, r) in acc.iter_mut().zip(row.iter_mut()) {
            *x |= *r;
            *r = *x;
        }
    };
    let mut i = 1usize;
    while i < max {
        let k = i * W;
        step(&mut va, &mut a[k..k + W]);
        step(&mut va, &mut a[k + W..k + 2 * W]);
        step(&mut vb, &mut b[k..k + W]);
        step(&mut vb, &mut b[k + W..k + 2 * W]);
        i += 2;
    }
    if i <= max {
        let k = i * W;
        step(&mut va, &mut a[k..k + W]);
        step(&mut vb, &mut b[k..k + W]);
    }
}

/// Intersects the four prefix-OR tables for an edge spanning
/// `[x0..=x1] × [y0..=y1]` (pre-shifted by `SHIFT`, multiplied by `STEP = W >> SHIFT`)
/// against `earlier` over planes `0..planes`, returning the candidate words
/// and their bitwise OR. O(planes).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn lookup_words<const W: usize, const STEP: usize, const LEN: usize>(
    t: &[u64; LEN],
    earlier: &[u64; W],
    planes: usize,
    x0: u8,
    x1: u8,
    y0: u8,
    y1: u8,
) -> ([u64; W], u64) {
    let stride = TABLE_STRIDE * W;
    let i_x1 = usize::from(x1) * STEP;
    let i_y1 = 2 * stride + usize::from(y1) * STEP;
    let i_x0 = stride + usize::from(x0) * STEP;
    let i_y0 = 3 * stride + usize::from(y0) * STEP;
    let mut m = [0u64; W];
    let mut any = 0u64;
    for w in 0..planes {
        let v = t[i_x1 + w] & t[i_y1 + w] & !(t[i_x0 + w] | t[i_y0 + w]) & earlier[w];
        m[w] = v;
        any |= v;
    }
    (m, any)
}

/// Computes per-edge 64 × 64 cell spans in SOA arrays (`sx0`, `sx1`, `sy0`,
/// `sy1`), shifted left by `SHIFT` (`1` for `W = 2`, `0` otherwise), and
/// closing-edge links (`next_pt`) from `points` and `contours`, returning
/// `(max_x, max_y)`. O(n) for n points.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn build_spans_soa<const N: usize, const SHIFT: u32>(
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
        *x = cell_x << SHIFT;
        *y = cell_y << SHIFT;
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

/// Collinear/touching endpoint fallback of [`crosses`] when at least one
/// orientation determinant is zero. O(1).
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn crosses_touch(a: P, b: P, c: P, d: P, d1: i64, d2: i64, d3: i64, d4: i64) -> bool {
    (d1 == 0 && within(c, d, a))
        || (d2 == 0 && within(c, d, b))
        || (d3 == 0 && within(a, b, c))
        || (d4 == 0 && within(a, b, d))
}

/// Shared read-only outline references and mutable work budget passed to
/// [`meets_any_words`].
struct MeetCtx<'a, const N: usize> {
    points: &'a [P],
    next_pt: &'a [u8; N],
    budget: &'a mut Budget,
}

/// Tests edge `k` against every earlier edge set in `among` on borrowed points
/// without duplicate closing vertices, charging `budget` once per candidate
/// pair. O(W + e) for e candidate edges.
#[inline(never)]
fn meets_any_words<const W: usize, const N: usize>(
    ctx: &mut MeetCtx<'_, N>,
    k: usize,
    among: [u64; W],
) -> bool {
    let points = ctx.points;
    let next_pt = ctx.next_pt;
    let a = points[k];
    let b = points[usize::from(next_pt[k])];
    let (ax0, ax1) = (a[0].min(b[0]), a[0].max(b[0]));
    let (ay0, ay1) = (a[1].min(b[1]), a[1].max(b[1]));
    let mut spent = ctx.budget.spent;
    let limit = ctx.budget.limit;
    for (word, mut bits) in among.into_iter().enumerate() {
        while bits != 0 {
            let j = word * 64 + bits.trailing_zeros() as usize;
            bits &= bits - 1;
            spent = spent.saturating_add(1);
            if spent > limit {
                ctx.budget.spent = spent;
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
                ctx.budget.spent = spent;
                return true;
            }
        }
    }
    ctx.budget.spent = spent;
    false
}

/// Bit-set crossing test on borrowed points without duplicate closing
/// vertices. The final two edges (`n - 2`, `n - 1`) are never queried as
/// earlier non-consecutive edges, so 1, 2, or 4 64-bit planes cover
/// `n <= 66`, `n <= 130`, and `n <= 256` respectively. O(s × W + q) for s
/// edges, W planes, and q candidate pairs.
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
        table_crossing_planes::<1, 66, 0, 1, { table_buf_len(1) }>(points, contours, bounds, budget)
    } else if n <= 130 {
        table_crossing_planes::<2, 130, 1, 1, { table_buf_len(2) }>(
            points, contours, bounds, budget,
        )
    } else {
        table_crossing_planes::<4, 256, 0, 4, { table_buf_len(4) }>(
            points, contours, bounds, budget,
        )
    }
}

/// Bit-set crossing engine for `n <= N` edges (`N <= 64 * W + 2`) using
/// `W` interleaved 64-bit planes over the [`CELLS`] × [`CELLS`] grid.
/// `SHIFT` and `STEP` satisfy `(cell << SHIFT) * STEP == cell * W`.
/// O(s × W + q) for s edges and q candidate pairs.
#[inline(never)]
fn table_crossing_planes<
    const W: usize,
    const N: usize,
    const SHIFT: u32,
    const STEP: usize,
    const LEN: usize,
>(
    points: &[P],
    contours: &[SmallContour],
    bounds: [i32; 4],
    budget: &mut Budget,
) -> bool {
    const {
        assert!(STEP << SHIFT == W);
        assert!(LEN >= table_buf_len(W));
    }
    let n = points.len();
    let mut sx0 = [0u8; N];
    let mut sx1 = [0u8; N];
    let mut sy0 = [0u8; N];
    let mut sy1 = [0u8; N];
    let mut next_pt = next_seq::<N>();
    let (max_x, max_y) = build_spans_soa::<N, SHIFT>(
        points,
        contours,
        bounds,
        &mut sx0,
        &mut sx1,
        &mut sy0,
        &mut sy1,
        &mut next_pt,
    );

    let stride = TABLE_STRIDE * W;
    let mut buf = TableBuf([0u64; LEN]);
    let t = &mut buf.0;
    let scatter = n.saturating_sub(2);
    for w in 0..W {
        let lo = w * 64;
        if lo >= scatter {
            break;
        }
        let hi = scatter.min(lo + 64);
        let mut bit = 1u64;
        for (((&x0, &x1), &y0), &y1) in sx0[lo..hi]
            .iter()
            .zip(&sx1[lo..hi])
            .zip(&sy0[lo..hi])
            .zip(&sy1[lo..hi])
        {
            t[w + usize::from(x0) * STEP] |= bit;
            t[stride + W + w + usize::from(x1) * STEP] |= bit;
            t[2 * stride + w + usize::from(y0) * STEP] |= bit;
            t[3 * stride + W + w + usize::from(y1) * STEP] |= bit;
            bit <<= 1;
        }
    }

    let (tx, ty) = t[..4 * stride].split_at_mut(2 * stride);
    let (x0_tab, x1_tab) = tx.split_at_mut(stride);
    let (y0_tab, y1_tab) = ty.split_at_mut(stride);
    prefix_or_pair::<W>(x0_tab, x1_tab, max_x);
    prefix_or_pair::<W>(y0_tab, y1_tab, max_y);

    let mut ctx = MeetCtx {
        points,
        next_pt: &next_pt,
        budget,
    };
    let mut earlier = [0u64; W];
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
                let (m, any) = lookup_words::<W, STEP, LEN>(t, &earlier, W, x0, x1, y0, y1);
                if any != 0 && meets_any_words::<W, N>(&mut ctx, k, m) {
                    return true;
                }
            }
        }
        // Step through each 64-edge plane in turn so the active plane count
        // `w + 1` and the updated word `earlier[w]` are constant per chunk.
        for w in 0..W {
            let chunk_lo = (start + 2).max(if w == 0 { 0 } else { (w << 6) + 2 });
            let chunk_hi = last_k.min(((w + 1) << 6) + 2);
            if chunk_lo >= chunk_hi {
                continue;
            }
            let mut bit = 1u64 << ((chunk_lo - 2) & 63);
            for (k, (((&x0, &x1), &y0), &y1)) in (chunk_lo..chunk_hi).zip(
                sx0[chunk_lo..chunk_hi]
                    .iter()
                    .zip(&sx1[chunk_lo..chunk_hi])
                    .zip(&sy0[chunk_lo..chunk_hi])
                    .zip(&sy1[chunk_lo..chunk_hi]),
            ) {
                earlier[w] |= bit;
                bit <<= 1;
                let (m, any) = lookup_words::<W, STEP, LEN>(t, &earlier, w + 1, x0, x1, y0, y1);
                if any != 0 && meets_any_words::<W, N>(&mut ctx, k, m) {
                    return true;
                }
            }
        }
        // Closing edge k = last_k shares `start` with edge `start`.
        set_bit(&mut earlier, last_k - 2);
        let mut mask = earlier;
        clear_bit(&mut mask, start);
        let (m, any) = lookup_words::<W, STEP, LEN>(
            t,
            &mask,
            W,
            sx0[last_k],
            sx1[last_k],
            sy0[last_k],
            sy1[last_k],
        );
        if any != 0 && meets_any_words::<W, N>(&mut ctx, last_k, m) {
            return true;
        }
        if c_idx + 1 < contours.len() {
            set_bit(&mut earlier, end - 2);
            set_bit(&mut earlier, end - 1);
        }
    }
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

/// Whether the +x ray from `v` crosses the edge from `p` to `q`, which must
/// straddle `v[1]` with `q` above it if `q_above`, else below; false when
/// `v` lies on the edge. Exact. O(1).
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

/// 2. Whether two edges of `shape`, of at most [`SMALL`] points (closing
///    duplicates included), cross or touch, other than consecutive edges, by
///    stripping the duplicate closing vertices onto the stack and delegating
///    to [`table_crossing_borrowed`]; true too once `budget` would pass its
///    limit. O(s × W + q) for s edges, W planes, and q candidate pairs.
fn table_crossing(shape: &Shape, budget: &mut Budget) -> bool {
    let mut pts = [[0i32; 2]; SMALL];
    let mut contours = [SmallContour::ZERO; SMALL / 3 + 1];
    let mut pt_len = 0usize;
    let mut c_len = 0usize;
    for c in &shape.contours {
        let slice = &shape.points[c.start as usize..c.end as usize];
        let start = pt_len;
        pts[start..start + slice.len()].copy_from_slice(slice);
        pt_len += slice.len();
        contours[c_len] = SmallContour {
            start: start as u16,
            end: pt_len as u16,
            orientation: c.orientation,
            bounds: c.bounds,
        };
        c_len += 1;
    }
    table_crossing_borrowed(&pts[..pt_len], &contours[..c_len], shape.bounds, budget)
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

/// Whether the segments from `a` to `b` and from `c` to `d` cross or touch.
/// O(1).
#[inline(always)]
fn crosses(a: P, b: P, c: P, d: P) -> bool {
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

    #[test]
    fn counts_each_part_of_its_work() {
        // Clean outlines, whose work is that of every part. For a small one
        // the parts are the points and contours read, the tables, the pairs
        // whose spans meet, the box tests, and the edges that rays pass.
        let small = |outline: &[Vec<P>], parts: [u64; 5]| {
            let work = overlaps_within(&polygons(outline), u64::MAX);
            assert_eq!(work, (false, parts.iter().sum()));
        };
        // A chevron: each two of its edges that are not consecutive span
        // the row of its middle.
        let chevron = vec![[0, 0], [100, 50], [0, 100], [50, 50]];
        small(&[chevron], [4 + 1, 8 * 4 + 256, 2, 1, 0]);
        // A square, a hole in it, and an island in the hole: a ray from the
        // hole passes the square, and one from the island both.
        let nested = [
            square(0, 0, 100, true),
            square(20, 20, 60, false),
            square(40, 40, 20, true),
        ];
        small(&nested, [12 + 3, 8 * 12 + 256, 0, 3 * 3, 4 + 2 * 4]);

        // 65 upright bars, 2 units wide and 4 apart, are past what the
        // tables take: a grid's cells, its listings, and the pairs listed in
        // one cell take the place of the tables and their pairs.
        let bars = |height: i32| {
            let bar = |x| vec![[x, 0], [x + 2, 0], [x + 2, height], [x, height]];
            polygons(&(0..65).map(|i| bar(4 * i)).collect::<Vec<_>>())
        };
        let large = |height, grids: &[[u64; 2]], pairs: u64| {
            let grids: u64 = grids.iter().flatten().sum();
            let work = (4 * 65 + 65) + grids + pairs + 65 * 65;
            assert_eq!(overlaps_within(&bars(height), u64::MAX), (false, work));
        };
        // 2 units high, cells 2 units wide: each edge lies in 2 cells, and
        // each of a bar's 4 cells lists the 2 edges that meet at a corner.
        large(2, &[[130 * 2, 65 * 8]], 65 * 4);
        // 258 units high, cells 32 units wide: a bar's upright edges lie in
        // 9 cells each and its level ones in 1, so the listings would pass 4
        // an edge, at which the count stops, and the cells double. A bar
        // then has 12 listings, 3 in its column's first and last rows and 2
        // in the 3 between, where 16 bars share each column but the last.
        let listed = |edges: u64| edges * (edges - 1) / 2;
        let column = |bars: u64| 2 * listed(3 * bars) + 3 * listed(2 * bars);
        large(
            258,
            &[[9 * 9, 4 * 4 * 65], [5 * 5, 65 * 12]],
            4 * column(16) + column(1),
        );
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

    /// Checks `outline` against the reference: the whole test flags it
    /// exactly when the reference does, and each way of finding the pairs
    /// to test that takes it finds a crossing exactly when testing every
    /// pair does. Whether there is a crossing, and the flag. O(s²) for s
    /// edges.
    fn check(outline: &Polygons) -> [bool; 2] {
        let rings = rings(outline);
        let crossed = crossed(&rings);
        let flagged = crossed || miswinds(&rings);
        let (found, _) = overlaps_within(outline, u64::MAX);
        assert_eq!(found, flagged, "{outline:?}");
        if let Some(shape) = shape(outline) {
            let mut budget = Budget {
                spent: 0,
                limit: u64::MAX,
            };
            if shape.points.len() <= SMALL {
                let found = table_crossing(&shape, &mut budget);
                assert_eq!(found, crossed, "tables: {outline:?}");
            }
            let found = grid_crossing(&shape, &mut budget);
            assert_eq!(found, crossed, "grid: {outline:?}");
        }
        [crossed, flagged]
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
    fn agrees_with_the_reference_either_side_of_each_size_it_turns_at() {
        // One to four polygons about circles, one in another or anywhere,
        // with one change, of about as many points as an edge's bit set
        // takes in one word, in two, and in four, past which the grid
        // takes over.
        let mut random = Random(0xbb67_ae85_84ca_a73b);
        for most in [66, 130, SMALL] {
            // Outlines of at most `most` points and of more, clean and
            // flagged.
            let mut seen = [[0; 2]; 2];
            for case in 0..1200 {
                let count = 1 + random.below(4);
                let total = most as i64 - 4 + random.below(8);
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
                let outline = polygons(&contours);
                let [_, flagged] = check(&outline);
                let more = rings(&outline).iter().map(Vec::len).sum::<usize>() > most;
                seen[usize::from(more)][usize::from(flagged)] += 1;
            }
            assert!(seen.iter().flatten().all(|&n| n > 50), "{most}: {seen:?}");
        }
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
