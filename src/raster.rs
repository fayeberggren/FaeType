//! The path renderer's one algorithm, which the GPU kernels and the CPU
//! executor here run alike, so their coverage agrees bit for bit
//! (`docs/design.md`, Rasterisation).
//!
//! A path is flattened to lines in 24.8 fixed point, [`UNIT`]s of 1/256
//! px, relative to the whole-pixel corner of the job it fills, four times
//! as large when the job supersamples an outline whose contours overlap.
//! Accumulation walks each line through the cells it crosses, from its top
//! to its bottom, adding to the cell it lies in the signed area between it
//! and the cell's right edge and to the next cell the rest of its signed
//! cover, in a 32-bit 16.16 buffer, [`FULL`] for a whole pixel. All
//! arithmetic is 32-bit: a crossing of a row boundary steps x by the
//! quotient and remainder of the line's slope over its height, and a
//! crossing of a column boundary steps y by those over its width, so every
//! crossing stays exact, a grid position plus a remainder over the extent;
//! the CPU executor takes the same positions from each row's whole
//! distance to the column boundary ahead.
//! A cell's area adds the remainders' shares, cover × remainder ÷ extent,
//! each rounded to nearest, so it is off by under 0,7 of a 16.16 step;
//! its full cover is the difference of the crossings' covers, each rounded
//! once, so covers sum exactly over a row and the winding beyond a line
//! is a whole number. Lines are split so neither extent passes
//! [`MAX_EXTENT`], which keeps every product below 2³¹.
//!
//! Resolution takes each row's prefix sum from the winding left of the
//! job, folds it by the fill rule, and scales it to 8 bits, averaging each
//! 4 × 4 block of a supersampled job first. Cells and sums are 32 bits and
//! wrap, so a winding counts by its remainder modulo 65.536.

pub mod gpu;

use std::hash::{Hash, Hasher};
use std::num::NonZeroU32;
use std::ops::Range;
use std::sync::Arc;

/// Raster units per pixel: coordinates are 24.8 fixed point.
pub const UNIT: i32 = 256;

/// The accumulation of a fully covered pixel, in units², 16.16.
pub const FULL: i32 = 1 << 16;

/// The largest x or y extent of one line, in raster units: 1.024 raster
/// pixels, so cover × remainder stays below 2²⁹ and every rounding below
/// 2³¹.
pub const MAX_EXTENT: i32 = 1 << 18;

/// How many raster pixels a supersampled job takes per pixel, per axis.
pub const SUPERSAMPLE: u32 = 4;

/// The scratch one sequence of jobs may take, accumulation cells and
/// coverage words together: 16 MiB.
pub const SCRATCH: u64 = 16 << 20;

/// The largest side of a glyph's or a path's raster: 2²⁰ px, within which
/// supersampled lines stay within 32 bits and tile rows and columns
/// within 16.
pub const MAX_RASTER: u32 = 1 << 20;

/// The pixels `size` counts as in the fill-work limits: its magnitude
/// rounded up to a whole pixel, 0 for none, and at most
/// [`crate::paint::MAX_SIDE`], the largest side a picture takes, past
/// which the limits stop growing. O(1).
pub fn work_size(size: f32) -> u64 {
    let size = size.abs();
    if size > 0.0 {
        size.min(crate::paint::MAX_SIDE as f32).ceil() as u64
    } else {
        0
    }
}

/// The most work filling one raster of a glyph drawn at `size` px per em,
/// or of a path drawn at `size` ([`Path::lines`]), may take, counted before
/// any of its jobs runs: [`line_work`] for walking its lines, and the cells
/// its jobs resolve with the lines its strips walk
/// ([`crate::strips::fill_work`]); a path may take [`PATH_WORK`] times as
/// much. 2²⁰ + 2¹⁷ s + 16 s² for s its [`work_size`], so 806.354.944 from
/// 4.096 px on: the strips and walks along an outline grow with its length,
/// s times its em's, and the cells of a raster as large as its em, which
/// fits an atlas entry, with s², supersampled 16 s²; the floor covers the
/// many lines of a detailed glyph at small sizes. The heaviest glyph of the
/// test data's real fonts takes, at 8, 16, 32, 64, 256, 1.024, and 4.096 px
/// per em, 153.180, 168.480, 293.984, 669.176, 4.215.584, 18.187.120, and
/// 75.078.880 (Selawik's glyph 383, overlap-flagged, 2.552 × 2.988 px),
/// margins of 13,7; 18,7; 17,9; 14,2; 8,5; 8,4; and 10,7. At 16 px a raster
/// just within the limit takes about 9,5 × 10⁶ instructions to draw, and
/// the count of one past it stops at the line that passes it, before any
/// job runs. O(1).
pub fn max_work(size: f32) -> u64 {
    let s = work_size(size);
    (1 << 20) + (1 << 17) * s + 16 * s * s
}

/// How many times [`max_work`] of the size it draws at a path's fill may
/// take: a stroke's outline has several times the lines of the path it
/// strokes. The heaviest stroke of the outlines of the test data's real
/// fonts, 1/25 em wide with round joins, is that of glyph 1042 of
/// color-fonts' noto_flags CFF build: it takes 1.314.272 at 8 px per em and
/// 514.711.176 at 4.096, margins of 6,4 and 6,3, and has larger margins at
/// the sizes between.
pub const PATH_WORK: u64 = 4;

/// What each cell a line's walk crosses counts beside each cell a job
/// resolves: walking a cell retires about 60 to 80 instructions, fewer
/// along longer walks, resolving one 14 (supersampled) to 46 in the scalar
/// reference and 1 to 10 through the [SIMD kernels](crate::simd).
pub const CROSSING: u64 = 8;

/// The work of walking `line`: [`CROSSING`] for each cell its walk may
/// cross, at most the rows it spans, ⌈|dy| / [`UNIT`]⌉ + 1, and the column
/// boundaries it crosses, ⌈|dx| / [`UNIT`]⌉, from its extents. O(1).
pub fn line_work(line: &Line) -> u64 {
    let cells = |a: i32, b: i32| {
        (i64::from(b) - i64::from(a))
            .unsigned_abs()
            .div_ceil(UNIT as u64)
    };
    CROSSING * (1 + cells(line.x0, line.x1) + cells(line.y0, line.y1))
}

/// The cells a `width` × `height` pixel job clears and resolves, 16 a
/// pixel when `supersample`. O(1).
pub fn resolve_work(width: u32, height: u32, supersample: bool) -> u64 {
    let factor = if supersample {
        u64::from(SUPERSAMPLE)
    } else {
        1
    };
    u64::from(width) * u64::from(height) * factor * factor
}

/// How a winding number fills.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FillRule {
    #[default]
    NonZero,
    EvenOdd,
}

/// A line from (`x0`, `y0`) to (`x1`, `y1`) in raster units, its fields
/// in order in memory, as the [lines kernel](crate::simd::Kernel::lines)
/// stores them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct Line {
    pub x0: i32,
    pub y0: i32,
    pub x1: i32,
    pub y1: i32,
}

/// A filled outline: closed polygons in path units, and whether its
/// contours may overlap, the overlap flag (`docs/design.md`, Overlapping
/// contours), which makes the executors supersample it. Clones share the
/// points; the hash, taken once, keys its atlas entry, and equality
/// compares the points, so a collision is a miss.
#[derive(Clone, Debug)]
pub struct Path(Arc<PathData>);

#[derive(Debug, PartialEq)]
struct PathData {
    points: Vec<[f32; 2]>,
    /// The end of each contour in `points`.
    ends: Vec<usize>,
    overlap: bool,
    /// The least x and y and the greatest x and y of the points.
    bounds: [f32; 4],
    hash: u64,
}

/// The whole device pixels a path's coverage takes at a scale, relative to
/// its origin at that scale.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Raster {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

/// `value` path units at `scale` device pixels per unit, in raster units,
/// rounded.
fn unit(value: f32, scale: f32) -> i32 {
    (value * scale * 256.0).round() as i32
}

impl Path {
    /// The polygons `contours`, each closed from its last point back to its
    /// first, a NaN coordinate taken as 0; `overlap` sets the overlap flag.
    /// O(p) for p points.
    pub fn new(contours: &[Vec<[f32; 2]>], overlap: bool) -> Path {
        let mut points = Vec::with_capacity(contours.iter().map(Vec::len).sum());
        let mut ends = Vec::with_capacity(contours.len());
        for contour in contours {
            let number = |v: f32| if v.is_nan() { 0.0 } else { v };
            points.extend(contour.iter().map(|p| p.map(number)));
            ends.push(points.len());
        }
        Path::from_contours(points, ends, overlap)
    }

    /// [`Path::new`] of the contours of `points` ending at each of `ends`
    /// in turn, none of whose coordinates is NaN. O(p) for p points.
    pub(crate) fn from_contours(points: Vec<[f32; 2]>, ends: Vec<usize>, overlap: bool) -> Path {
        let mut bounds = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
        // FNV-1a over the points' bits, the contour ends, and the flag.
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        let mut mix = |word: u64| {
            for byte in word.to_le_bytes() {
                hash = (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
            }
        };
        let mut start = 0;
        for &end in &ends {
            for &[x, y] in &points[start..end] {
                bounds = [
                    bounds[0].min(x),
                    bounds[1].min(y),
                    bounds[2].max(x),
                    bounds[3].max(y),
                ];
                mix(u64::from(x.to_bits()) | u64::from(y.to_bits()) << 32);
            }
            mix(end as u64);
            start = end;
        }
        mix(u64::from(overlap));
        Path(Arc::new(PathData {
            points,
            ends,
            overlap,
            bounds,
            hash,
        }))
    }

    pub fn overlap(&self) -> bool {
        self.0.overlap
    }

    pub fn hash(&self) -> u64 {
        self.0.hash
    }

    /// The address of the points this path and its clones share, which
    /// tells it from any other path while both live. O(1).
    pub(crate) fn address(&self) -> usize {
        Arc::as_ptr(&self.0).addr()
    }

    /// Each contour's points, in path units.
    pub fn contours(&self) -> impl Iterator<Item = &[[f32; 2]]> {
        let mut start = 0;
        self.0.ends.iter().map(move |&end| {
            let contour = &self.0.points[start..end];
            start = end;
            contour
        })
    }

    /// The pixels its coverage takes at `scale`: its points' raster units
    /// rounded out to whole pixels; empty without points.
    pub fn raster(&self, scale: f32) -> Raster {
        let [x0, y0, x1, y1] = self.0.bounds;
        if self.0.points.is_empty() {
            return Raster {
                x: 0,
                y: 0,
                width: 0,
                height: 0,
            };
        }
        let low = |value: f32| unit(value, scale).div_euclid(UNIT);
        let high = |value: f32| {
            let units = unit(value, scale);
            units.div_euclid(UNIT) + i32::from(units.rem_euclid(UNIT) != 0)
        };
        let (left, top) = (low(x0), low(y0));
        Raster {
            x: left,
            y: top,
            width: (high(x1) - left) as u32,
            height: (high(y1) - top) as u32,
        }
    }

    /// Appends its lines at `scale` to `out`, relative to its raster's
    /// corner at that scale ([`Path::raster`]), four times as large when
    /// `supersample`, each split so neither extent passes [`MAX_EXTENT`],
    /// and when the raster is larger than an atlas entry its strips into
    /// `tiling` ([`crate::strips::fill_work`]), which the strip path draws;
    /// false, `out` as it was and `tiling` empty, when the raster passes
    /// [`MAX_RASTER`] a side or filling it would pass [`PATH_WORK`] ×
    /// [`max_work`] of `size`, the size it draws at: the pixels per em of
    /// the glyph a stroke outlines, or the longer side of the area a path
    /// draws in, so its own points do not raise its limit. A stroke or
    /// path past its limits draws nothing. O(p + min(n + f, limit)) for p
    /// points, n lines, and the fill's f.
    #[must_use]
    pub fn lines(
        &self,
        scale: f32,
        size: f32,
        supersample: bool,
        out: &mut Vec<Line>,
        tiling: &mut crate::strips::Tiling,
    ) -> bool {
        let raster = self.raster(scale);
        tiling.clear();
        if raster.width > MAX_RASTER || raster.height > MAX_RASTER {
            return false;
        }
        let limit = PATH_WORK * max_work(size);
        let factor = if supersample { SUPERSAMPLE as i32 } else { 1 };
        let at = |[x, y]: [f32; 2]| {
            [
                (unit(x, scale) - raster.x * UNIT) * factor,
                (unit(y, scale) - raster.y * UNIT) * factor,
            ]
        };
        let first = out.len();
        let Some(walked) = closed_lines(&self.0.points, &self.0.ends, at, out, limit) else {
            out.truncate(first);
            return false;
        };
        let filled = crate::strips::fill_work(
            &out[first..],
            raster.width,
            raster.height,
            supersample,
            FillRule::NonZero,
            tiling,
        );
        if walked + filled > limit {
            out.truncate(first);
            *tiling = crate::strips::Tiling::default();
            return false;
        }
        true
    }
}

impl PartialEq for Path {
    fn eq(&self, other: &Path) -> bool {
        Arc::ptr_eq(&self.0, &other.0) || self.0 == other.0
    }
}

impl Eq for Path {}

impl Hash for Path {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.0.hash);
    }
}

/// The lines [`closed_lines`] makes whole between its checks of their
/// extents and work, so that lines past the limit stop within a block of
/// it; the [lines kernel](crate::simd::Kernel::lines) checks at most every
/// 2 × `LINE_BLOCK` + 6 lines (AVX2) or 2 × `LINE_BLOCK` + 2 lines
/// (SSE4.2, NEON).
pub(crate) const LINE_BLOCK: usize = 256;

/// Appends the lines of the closed polygons of `points`, the contour
/// ending at each of `ends` in turn, each point to the next and the last
/// back to the first, at the raster units `at` gives each point, to `out`,
/// each split within [`MAX_EXTENT`] ([`push_line`]); the work of walking
/// them, or `None` once it passes `limit`, `out` then holding the lines
/// up to the one that passed it. O(p + min(n, limit)) for p points and n
/// lines, twice where a line needs a split or the work passes the limit.
pub(crate) fn closed_lines<P: Copy>(
    points: &[P],
    ends: &[usize],
    at: impl Fn(P) -> [i32; 2],
    out: &mut Vec<Line>,
    limit: u64,
) -> Option<u64> {
    // Most outlines' lines need no split and stay within the limit: each
    // contour's lines whole, a block at a time and then its closing line,
    // with their cells and longest extent, so lines past the limit stop
    // within a block of it.
    const BLOCK: usize = LINE_BLOCK;
    let first = out.len();
    // `line_work`'s cells, ⌈d / UNIT⌉ for each extent d, and the longer
    // extent.
    let measure = |(cells, extent): (u64, u32), line: &Line| {
        let (dx, dy) = (line.x0.abs_diff(line.x1), line.y0.abs_diff(line.y1));
        (
            cells + u64::from(dx).div_ceil(UNIT as u64) + u64::from(dy).div_ceil(UNIT as u64),
            extent.max(dx.max(dy)),
        )
    };
    let (mut cells, mut extent) = (0u64, 0u32);
    // Whether the lines so far need a split or pass the limit.
    let past = |cells: u64, extent: u32, lines: usize| {
        extent > MAX_EXTENT as u32 || CROSSING * (lines as u64 + cells) > limit
    };
    let mut start = 0;
    for &end in ends {
        let Some((&head, rest)) = points[start..end].split_first() else {
            continue;
        };
        start = end;
        let head = at(head);
        let mut from = head;
        // Each point to the next, a block of lines at a time, each line
        // measured as it is made.
        let line = |from: &mut [i32; 2], to: [i32; 2], measured: &mut (u64, u32)| {
            let line = Line {
                x0: from[0],
                y0: from[1],
                x1: to[0],
                y1: to[1],
            };
            *from = to;
            *measured = measure(*measured, &line);
            line
        };
        let mut measured = (cells, extent);
        for chunk in rest.chunks(BLOCK) {
            out.extend(
                chunk
                    .iter()
                    .map(|&point| line(&mut from, at(point), &mut measured)),
            );
            if past(measured.0, measured.1, out.len() - first) {
                out.truncate(first);
                return split_lines(points, ends, at, out, limit);
            }
        }
        out.push(line(&mut from, head, &mut measured));
        (cells, extent) = measured;
        if past(cells, extent, out.len() - first) {
            out.truncate(first);
            return split_lines(points, ends, at, out, limit);
        }
    }
    Some(CROSSING * ((out.len() - first) as u64 + cells))
}

/// [`closed_lines`] of polygons with a line to split or past the limit,
/// `out` holding none of their lines yet. O(p + min(n, limit)) for p
/// points and n lines, twice where a line needs a split.
#[cold]
#[inline(never)]
pub(crate) fn split_lines<P: Copy>(
    points: &[P],
    ends: &[usize],
    at: impl Fn(P) -> [i32; 2],
    out: &mut Vec<Line>,
    limit: u64,
) -> Option<u64> {
    // All lines, each pushed whole, up to the first that needs a split or
    // passes the limit; then, where one needs a split, again from the
    // first with the splits.
    let first = out.len();
    let (mut work, mut long) = (0u64, false);
    let mut line = |from: [i32; 2], to: [i32; 2]| {
        let extent = |a: i32, b: i32| (i64::from(b) - i64::from(a)).unsigned_abs();
        let (dx, dy) = (extent(from[0], to[0]), extent(from[1], to[1]));
        long |= dx.max(dy) > MAX_EXTENT as u64;
        work += CROSSING * (1 + dx.div_ceil(UNIT as u64) + dy.div_ceil(UNIT as u64));
        out.push(Line {
            x0: from[0],
            y0: from[1],
            x1: to[0],
            y1: to[1],
        });
        long || work > limit
    };
    let mut start = 0;
    'contours: for &end in ends {
        let Some((&head, rest)) = points[start..end].split_first() else {
            continue;
        };
        start = end;
        let head = at(head);
        let mut from = head;
        for &point in rest {
            let to = at(point);
            if line(from, to) {
                break 'contours;
            }
            from = to;
        }
        if line(from, head) {
            break;
        }
    }
    if !long {
        // Its lines are as the splitting pass would leave them.
        return (work <= limit).then_some(work);
    }
    out.truncate(first);
    let (mut work, mut start) = (0u64, 0);
    for &end in ends {
        let Some((&head, rest)) = points[start..end].split_first() else {
            continue;
        };
        start = end;
        let head = at(head);
        let mut from = head;
        for to in rest.iter().map(|&point| at(point)).chain([head]) {
            work = work.saturating_add(push_line(out, from, to));
            if work > limit {
                return None;
            }
            from = to;
        }
    }
    Some(work)
}

/// Appends the line from `a` to `b` to `out`, split into equal pieces,
/// their ends rounded to nearest, so neither extent of a piece passes
/// [`MAX_EXTENT`]; returns the work of walking the pieces ([`line_work`]).
/// O(n) for n pieces.
#[inline]
pub fn push_line(out: &mut Vec<Line>, a: [i32; 2], b: [i32; 2]) -> u64 {
    let extent = |a: i32, b: i32| (i64::from(b) - i64::from(a)).unsigned_abs();
    let (dx, dy) = (extent(a[0], b[0]), extent(a[1], b[1]));
    if dx > MAX_EXTENT as u64 || dy > MAX_EXTENT as u64 {
        return split_line(out, a, b);
    }
    out.push(Line {
        x0: a[0],
        y0: a[1],
        x1: b[0],
        y1: b[1],
    });
    // `line_work` from the extents.
    CROSSING * (1 + dx.div_ceil(UNIT as u64) + dy.div_ceil(UNIT as u64))
}

/// [`push_line`] of a line that takes more than one piece. O(n) for n
/// pieces.
#[inline(never)]
fn split_line(out: &mut Vec<Line>, a: [i32; 2], b: [i32; 2]) -> u64 {
    let (dx, dy) = (
        i64::from(b[0]) - i64::from(a[0]),
        i64::from(b[1]) - i64::from(a[1]),
    );
    let limit = i64::from(MAX_EXTENT);
    let pieces = ((dx.abs() + limit - 1) / limit)
        .max((dy.abs() + limit - 1) / limit)
        .max(1);
    // a + d × i / n, rounded to nearest, halves up, summed in i64: the
    // offset alone can pass i32 when the ends are more than 2³¹ apart, but
    // the sum lies between the ends, so it fits.
    let along = |base: i32, d: i64, i: i64| {
        (i64::from(base) + (2 * d * i + pieces).div_euclid(2 * pieces)) as i32
    };
    let mut from = a;
    let mut work = 0u64;
    for i in 1..=pieces {
        let to = [along(a[0], dx, i), along(a[1], dy, i)];
        let line = Line {
            x0: from[0],
            y0: from[1],
            x1: to[0],
            y1: to[1],
        };
        out.push(line);
        work = work.saturating_add(line_work(&line));
        from = to;
    }
    work
}

/// A line as accumulation walks it within its job's rows: from its top
/// (`xa`, `ya`) toward its bottom (`xb`, `yb`), `ya` < `yb`, adding its
/// area, or subtracting it for a line that runs up, from `start_y`, where
/// its x is `start_x` + `start_r` / (`yb` − `ya`), to `end_y`. Its fields
/// in order are the words the kernels read for it ([`Walk::words`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Walk {
    pub xa: i32,
    pub ya: i32,
    pub xb: i32,
    pub yb: i32,
    pub start_y: i32,
    pub start_x: i32,
    pub start_r: i32,
    pub end_y: i32,
    /// [`Walk::UP`] for a line that runs up; in a batch, with its job in
    /// the bits below.
    pub tag: u32,
}

/// The words of a walk the kernels read.
pub const WALK_WORDS: usize = 9;

/// The words of a batch's line the kernels read: its ends as the batch
/// holds them, then its job ([`RasterBatch::lines`]).
pub const LINE_WORDS: usize = 5;

impl Walk {
    /// The bit of [`Walk::tag`] set for a line that runs up.
    pub const UP: u32 = 1 << 31;

    /// `line` walked from end to end, as a batch's line within its job's
    /// rows is, adding nothing when horizontal. O(1).
    #[inline(always)]
    pub fn whole(line: &Line) -> Walk {
        let up = line.y1 < line.y0;
        let [xa, ya, xb, yb] = if up {
            [line.x1, line.y1, line.x0, line.y0]
        } else {
            [line.x0, line.y0, line.x1, line.y1]
        };
        Walk {
            xa,
            ya,
            xb,
            yb,
            start_y: ya,
            start_x: xa,
            start_r: 0,
            end_y: yb,
            tag: if up { Walk::UP } else { 0 },
        }
    }

    /// `line`, moved by −`origin` units, as it is walked within `rows`
    /// raster rows of its job; `None` for a horizontal line or one outside
    /// the rows. O(1).
    pub fn new(line: &Line, origin: [i32; 2], rows: u32) -> Option<Walk> {
        let [x0, y0, x1, y1] = [
            line.x0 - origin[0],
            line.y0 - origin[1],
            line.x1 - origin[0],
            line.y1 - origin[1],
        ];
        let up = y1 < y0;
        let [xa, ya, xb, yb] = if up {
            [x1, y1, x0, y0]
        } else {
            [x0, y0, x1, y1]
        };
        let bottom = rows as i32 * UNIT;
        if ya >= 0 && yb <= bottom {
            // Within the rows, it is walked whole, unless horizontal.
            let moved = Line { x0, y0, x1, y1 };
            return (ya < yb).then(|| Walk::whole(&moved));
        }
        let start_y = ya.max(0);
        let end_y = yb.min(bottom);
        // A horizontal line has none of its rows: its start at or below
        // its end.
        if start_y >= end_y {
            return None;
        }
        // x at the start, exact: xa + (start − ya) × dx / dy, xa itself for
        // a line that starts within the rows.
        let (start_x, start_r) = if start_y == ya {
            (xa, 0)
        } else {
            entry(xa, ya, xb, yb, start_y)
        };
        Some(Walk {
            xa,
            ya,
            xb,
            yb,
            start_y,
            start_x,
            start_r,
            end_y,
            tag: if up { Walk::UP } else { 0 },
        })
    }

    /// The words the kernels read for it: its fields in order. O(1).
    pub fn words(&self) -> [u32; WALK_WORDS] {
        [
            self.xa as u32,
            self.ya as u32,
            self.xb as u32,
            self.yb as u32,
            self.start_y as u32,
            self.start_x as u32,
            self.start_r as u32,
            self.end_y as u32,
            self.tag,
        ]
    }
}

/// `line`, moved by −`origin` units, as a walk of job `job` within `rows`
/// raster rows ([`Walk::new`]), for a line that reaches past them. O(1).
#[cold]
#[inline(never)]
fn clipped(line: &Line, origin: [i32; 2], rows: u32, job: u32) -> Option<Walk> {
    Walk::new(line, origin, rows).map(|walk| Walk {
        tag: walk.tag | job,
        ..walk
    })
}

/// The x where the line from (`xa`, `ya`) to (`xb`, `yb`), `ya` < `yb`,
/// crosses y = `y`, exactly: xa + ⌊(y − ya) dx / dy⌋ and the remainder.
/// O(1).
#[cold]
#[inline(never)]
fn entry(xa: i32, ya: i32, xb: i32, yb: i32, y: i32) -> (i32, i32) {
    let offset = i64::from(y - ya) * i64::from(xb - xa);
    let height = i64::from(yb - ya);
    (
        xa + offset.div_euclid(height) as i32,
        offset.rem_euclid(height) as i32,
    )
}

/// Adds `walk`'s signed areas and covers to `cells`, `stride` cells a row:
/// the reference for the accumulation kernel, whose arithmetic it gives
/// value for value. A walk of `ya` < `yb` and `start_r` in [0, dy), as
/// [`Walk::new`] makes it, is cut into pieces, one per cell, each entering
/// and leaving its cell through a row boundary, the walk's start or end,
/// or a column boundary, in the walk's order; each piece adds its cell the
/// area
///
/// ⌊(4 dY W + r₁ − r₂ − r₃) / 8⌉, r₁ = ⌊4σW / |dx|⌉, r₂ = ⌊4 dY ρ / dy⌉,
/// r₃ = ⌊⌊256σ / |dx|⌋ ⌊256ρ / dy⌋ / 16.384⌉,
///
/// for its whole rise dY, twice the distance W of its whole x positions
/// from the cell's right edge, the difference σ of its y remainders over
/// |dx|, and the sum ρ of its x remainders over dy, and the next cell the
/// rest of its cover, the difference of its ends' y × 256, each rounded
/// once. A point on a row boundary has no y remainder and one on a column
/// boundary no x remainder, nor has the walk's start where its line
/// starts or its end where its line ends, so the terms each piece makes 0
/// are left out: a piece between row boundaries takes r₂ alone, one
/// between column boundaries r₁ alone, the same for every such piece of
/// the walk, and a vertical line none. A cell left of the row's first
/// column adds to that column, so a line left of the raster carries its
/// whole cover into it, as on a raster that went on to the left, and a
/// cell right of its last column adds nothing. A walk whose line passes
/// [`MAX_EXTENT`] along either axis, which no line split by [`push_line`]
/// makes, takes products past 32 bits: what it adds is unspecified, but
/// it ends. O(c) for c cells crossed.
#[inline(always)]
pub fn accumulate(walk: &Walk, stride: i32, cells: &mut [i32]) {
    walk_cells(walk, walk.tag & Walk::UP == 0, stride, cells);
}

/// [`accumulate`] of `line` walked whole ([`Walk::whole`]), as a batch's
/// line is. O(c) for c cells crossed.
#[inline(always)]
fn accumulate_line(line: &Line, row: &Row, stride: NonZeroU32, cells: &mut [i32]) {
    let down = line.y1 >= line.y0;
    let [xa, ya, xb, yb] = if down {
        [line.x0, line.y0, line.x1, line.y1]
    } else {
        [line.x1, line.y1, line.x0, line.y0]
    };
    accumulate_whole([xa, ya, xb, yb], down, row, stride, cells);
}

/// [`accumulate`] of a whole line from `(xa, ya)` to `(xb, yb)` (`ya <= yb`),
/// `down` when it runs down, with fast paths for 1-cell, 1-row 2-cell, and
/// 2-row 1-column lines whose start and end remainders are identically zero.
/// O(c) for c cells crossed.
#[inline(always)]
fn accumulate_whole(
    [xa, ya, xb, yb]: [i32; 4],
    down: bool,
    row: &Row,
    stride: NonZeroU32,
    cells: &mut [i32],
) {
    let dy = yb - ya;
    if dy <= 0 {
        return;
    }
    let top = ya & -UNIT;
    let left = xa & -UNIT;
    let span_y = yb - top;
    let diff_x = i64::from(xb) - i64::from(left);
    if span_y <= UNIT {
        let col = xa >> 8;
        let at = (ya >> 8) * row.stride;
        if (diff_x as u64) <= UNIT as u64 {
            // 1-row, 1-cell: no remainders, area = (dy * width + 1) >> 1.
            let width = 2 * (left + UNIT) - xa - xb;
            let area = (dy * width + 1) >> 1;
            let neg_rest = area - dy * UNIT;
            if down {
                row.pair::<true>(cells, at, col, area, neg_rest);
            } else {
                row.pair::<false>(cells, at, col, area, neg_rest);
            }
            return;
        }
        if diff_x > i64::from(UNIT) && diff_x <= i64::from(2 * UNIT) {
            // 1-row, 2-cell moving right: start_r == 0 and end_r == 0.
            let w_enter = left + UNIT - xa;
            let w_leave = xb - (left + UNIT);
            if let Some(adx) = NonZeroU32::new((xb - xa) as u32) {
                let pieces = crossed_whole::<true>(dy, w_enter, w_leave, adx);
                if down {
                    row.crossing::<true, true>(cells, at, col, pieces);
                } else {
                    row.crossing::<true, false>(cells, at, col, pieces);
                }
                return;
            }
        } else if diff_x < 0 && diff_x >= -i64::from(UNIT) {
            // 1-row, 2-cell moving left: start_r == 0 and end_r == 0.
            let w_enter = xa - left;
            let w_leave = left - xb;
            if let Some(adx) = NonZeroU32::new((xa - xb) as u32) {
                let pieces = crossed_whole::<false>(dy, w_enter, w_leave, adx);
                if down {
                    row.crossing::<false, true>(cells, at, col, pieces);
                } else {
                    row.crossing::<false, false>(cells, at, col, pieces);
                }
                return;
            }
        }
    } else if span_y <= 2 * UNIT && (diff_x as u64) <= UNIT as u64 {
        // 2-row, 1-column (right, left, or vertical): zero column crossings,
        // `s <= 262.144` always fits `plain_small`.
        if let Some(dy_nz) = NonZeroU32::new(dy as u32) {
            let dy_div = Divisor::new(dy_nz);
            let col = xa >> 8;
            let at = (ya >> 8) * row.stride;
            let rise1 = top + UNIT - ya;
            let rise2 = yb - (top + UNIT);
            let dx = xb - xa;
            let d0 = (left + UNIT - xa) * dy;
            let d1 = d0 - rise1 * dx;
            let d2 = (left + UNIT - xb) * dy;
            let a1 = plain_small(rise1, d0 + d1, dy_div);
            let a2 = plain_small(rise2, d1 + d2, dy_div);
            if down {
                row.pair::<true>(cells, at, col, a1, a1 - rise1 * UNIT);
                row.pair::<true>(cells, at + row.stride, col, a2, a2 - rise2 * UNIT);
            } else {
                row.pair::<false>(cells, at, col, a1, a1 - rise1 * UNIT);
                row.pair::<false>(cells, at + row.stride, col, a2, a2 - rise2 * UNIT);
            }
            return;
        }
    }
    walk_cells_with(Whole([xa, ya, xb, yb]), down, stride, cells);
}

/// Where the walk functions read a walk's fields: a [`Walk`] in memory,
/// or a line walked whole ([`Whole`]), which needs no walk made for it.
trait Walked: Copy {
    /// True when the walk starts at `(xa, ya)` with `start_r == 0` and ends at
    /// `(xb, yb)` with zero end remainder.
    const WHOLE: bool;
    /// Its line's top end and bottom end, (`xa`, `ya`, `xb`, `yb`).
    fn ends(self) -> [i32; 4];
    /// Where it starts, (`start_x`, `start_r`, `start_y`).
    fn start(self) -> [i32; 3];
    /// Where it ends, `end_y`.
    fn end_y(self) -> i32;
}

impl Walked for &Walk {
    const WHOLE: bool = false;
    #[inline(always)]
    fn ends(self) -> [i32; 4] {
        [self.xa, self.ya, self.xb, self.yb]
    }

    #[inline(always)]
    fn start(self) -> [i32; 3] {
        [self.start_x, self.start_r, self.start_y]
    }

    #[inline(always)]
    fn end_y(self) -> i32 {
        self.end_y
    }
}

/// A line walked from its top end to its bottom end, (`xa`, `ya`, `xb`,
/// `yb`): a walk that starts and ends where its line does.
#[derive(Clone, Copy)]
struct Whole([i32; 4]);

impl Walked for Whole {
    const WHOLE: bool = true;
    #[inline(always)]
    fn ends(self) -> [i32; 4] {
        self.0
    }

    #[inline(always)]
    fn start(self) -> [i32; 3] {
        [self.0[0], 0, self.0[1]]
    }

    #[inline(always)]
    fn end_y(self) -> i32 {
        self.0[3]
    }
}

/// [`accumulate`] of `walk`, `down` when it runs down, rows `stride` cells
/// apart. O(c) for c cells crossed.
#[inline(always)]
fn walk_cells<W: Walked>(walk: W, down: bool, stride: i32, cells: &mut [i32]) {
    if stride <= 0 {
        return;
    }
    let Some(stride) = NonZeroU32::new(stride as u32) else {
        return;
    };
    walk_cells_with(walk, down, stride, cells);
}

/// [`walk_cells`] with validated positive `stride`, dispatching vertical walks
/// to [`vertical`] and sloped walks to [`steep`] or [`shallow`].
///
/// For any sloped walk (`RIGHT` when dx ≥ 0, `DOWN` when it runs down), walked
/// row by row: where the walk enters a row, the distance d from its point
/// there to the column boundary it moves toward, in units of 1/dy, is a whole
/// number, since x = `start_x` + `start_r` / dy and each row moves it by
/// rise × |dx| / dy; it falls by rise × |dx| over the row, so the row crosses
/// the boundary when it falls below 0, and the next boundary lies 256 dy
/// further. Each piece's whole x positions and remainders are the quotient and
/// remainder of a distance by dy, and a row that crosses no boundary takes its
/// area from the two distances alone. A row it crosses takes a piece from its
/// entry to the first boundary, one a cell wide between each two boundaries,
/// and one from the last boundary to its exit; a walk at most as wide as it is
/// high (`steep`) crosses at most one boundary a row. Each piece's covers are
/// taken from the y × 256 of its ends relative to where the walk enters its
/// row, which differ from the absolute ones by the same multiple of 256 at
/// both ends. O(c) for c cells crossed.
#[inline(always)]
fn walk_cells_with<W: Walked>(walk: W, down: bool, stride: NonZeroU32, cells: &mut [i32]) {
    let [xa, ya, xb, yb] = walk.ends();
    let dy = yb - ya;
    if dy <= 0 {
        return;
    }
    let Some(dy) = NonZeroU32::new(dy as u32) else {
        return;
    };
    let dx = xb - xa;
    if dx == 0 && walk.start()[1] == 0 {
        if down {
            vertical::<true, W>(walk, stride, cells);
        } else {
            vertical::<false, W>(walk, stride, cells);
        }
        return;
    }
    let adx = dx.unsigned_abs();
    if adx <= dy.get() {
        match (dx >= 0, down) {
            (true, true) => steep::<true, true, W>(walk, adx, dy, stride, cells),
            (true, false) => steep::<true, false, W>(walk, adx, dy, stride, cells),
            (false, true) => steep::<false, true, W>(walk, adx, dy, stride, cells),
            (false, false) => steep::<false, false, W>(walk, adx, dy, stride, cells),
        }
    } else if let Some(adx) = NonZeroU32::new(adx) {
        match (dx >= 0, down) {
            (true, true) => shallow::<true, true, W>(walk, adx, dy, stride, cells),
            (true, false) => shallow::<true, false, W>(walk, adx, dy, stride, cells),
            (false, true) => shallow::<false, true, W>(walk, adx, dy, stride, cells),
            (false, false) => shallow::<false, false, W>(walk, adx, dy, stride, cells),
        }
    }
}

/// A job's rows of cells: `stride` apart (`stride >= 1`), all columns but the
/// last `inner`, and all but the last two `inner2`.
#[derive(Clone, Copy)]
struct Row {
    stride: i32,
    inner: u32,
    inner2: u32,
}

impl Row {
    /// A job's rows `stride` cells apart. O(1).
    #[inline(always)]
    fn new(stride: NonZeroU32) -> Row {
        let inner = stride.get() - 1;
        Row {
            stride: stride.get() as i32,
            inner,
            inner2: inner.saturating_sub(1),
        }
    }

    /// Adds `area` to column `col` of the row starting at cell `at` and
    /// subtracts `neg_rest` (i.e. adds `−neg_rest`) from the column after it,
    /// or with opposite signs for a walk that runs up, each as [`add_cell`]
    /// adds it. Using opposite ops on the adjacent cells keeps both updates as
    /// scalar memory adds/subs instead of 64-bit SIMD gather-add-stores. O(1).
    #[inline(always)]
    fn pair<const DOWN: bool>(
        self,
        cells: &mut [i32],
        at: i32,
        col: i32,
        area: i32,
        neg_rest: i32,
    ) {
        if (col as u32) < self.inner {
            let first = (at + col) as u32 as usize;
            let Some([left, right]) = cells.get_mut(first..first + 2) else {
                panic!("a cell pair past the cells");
            };
            if DOWN {
                *left = left.wrapping_add(area);
                *right = right.wrapping_sub(neg_rest);
            } else {
                *left = left.wrapping_sub(area);
                *right = right.wrapping_add(neg_rest);
            }
        } else {
            let (area, rest) = if DOWN {
                (area, neg_rest.wrapping_neg())
            } else {
                (area.wrapping_neg(), neg_rest)
            };
            pair_edge(cells, self.stride, at, col, area, rest);
        }
    }

    /// The three columns of a row that a walk, `RIGHT` when its dx ≥ 0, crosses
    /// a column boundary in: `x` added to `low`, `neg_y` subtracted from
    /// `low + 1`, and `z` added to `low + 2`, or with opposite signs for a walk
    /// that runs up. Alternating add/sub/add keeps all three updates scalar.
    /// O(1).
    #[inline(always)]
    fn crossing<const RIGHT: bool, const DOWN: bool>(
        self,
        cells: &mut [i32],
        at: i32,
        col: i32,
        [x, neg_y, z]: [i32; 3],
    ) {
        let low = if RIGHT { col } else { col - 1 };
        if (low as u32) < self.inner2 {
            let first = (at + low) as u32 as usize;
            let Some([a, b, c]) = cells.get_mut(first..first + 3) else {
                panic!("a cell triple past the cells");
            };
            if DOWN {
                *a = a.wrapping_add(x);
                *b = b.wrapping_sub(neg_y);
                *c = c.wrapping_add(z);
            } else {
                *a = a.wrapping_sub(x);
                *b = b.wrapping_add(neg_y);
                *c = c.wrapping_sub(z);
            }
        } else {
            let (x, y, z) = if DOWN {
                (x, neg_y.wrapping_neg(), z)
            } else {
                (x.wrapping_neg(), neg_y, z.wrapping_neg())
            };
            crossing_edge(cells, self.stride, at, low, x, y, z);
        }
    }
}

/// Adds `value` to column `col` of the row starting at `at` (row width
/// `columns`), clamping negative columns to 0 and dropping columns at or
/// past `columns`. O(1).
#[inline(always)]
fn add_cell(cells: &mut [i32], columns: i32, at: i32, col: i32, value: i32) {
    let col = col.max(0);
    if col < columns {
        let cell = &mut cells[(at + col) as usize];
        *cell = cell.wrapping_add(value);
    }
}

/// Adds `value` to column `col` of one row slice `row` (`!row.is_empty()`),
/// clamping negative columns to 0 and dropping columns at or past `row.len()`.
/// O(1).
#[inline(always)]
fn add_row_cell(row: &mut [i32], col: i32, value: i32) {
    if let Some(cell) = row.get_mut(col as u32 as usize) {
        *cell = cell.wrapping_add(value);
    } else if col < 0 {
        row[0] = row[0].wrapping_add(value);
    }
}

/// Boundary fallback for [`Row::pair`]. O(1).
#[inline(always)]
fn pair_edge(cells: &mut [i32], columns: i32, at: i32, col: i32, area: i32, rest: i32) {
    add_cell(cells, columns, at, col, area);
    add_cell(cells, columns, at, col + 1, rest);
}

/// Boundary fallback for [`Row::crossing`]. O(1).
#[inline(always)]
fn crossing_edge(cells: &mut [i32], columns: i32, at: i32, low: i32, x: i32, y: i32, z: i32) {
    add_cell(cells, columns, at, low, x);
    add_cell(cells, columns, at, low + 1, y);
    add_cell(cells, columns, at, low + 2, z);
}

/// ⌊`n` / `d`⌋ and the remainder for `n` ≥ 0 and `d` within `i32`. O(1).
#[inline(always)]
fn div(n: i32, d: NonZeroU32) -> (i32, i32) {
    let n = n as u32;
    ((n / d) as i32, (n % d) as i32)
}

/// A walk's |dx| or dy, at most [`MAX_EXTENT`], with twice it, so that a
/// quotient rounded to nearest takes one division.
#[derive(Clone, Copy)]
struct Divisor {
    one: NonZeroU32,
    two: NonZeroU32,
}

impl Divisor {
    fn new(d: NonZeroU32) -> Divisor {
        Divisor {
            one: d,
            two: d.saturating_mul(NonZeroU32::new(2).expect("2 is not 0")),
        }
    }

    #[inline(always)]
    fn get(self) -> i32 {
        self.one.get() as i32
    }

    /// ⌊`n` / d⌋ and the remainder for `n` ≥ 0. O(1).
    #[inline(always)]
    fn div(self, n: i32) -> (i32, i32) {
        div(n, self.one)
    }

    /// ⌈`m` / d⌉ and the remainder up to it, d ⌈m / d⌉ − m, for `m` ≥ 0:
    /// the quotient of m + d − 1 and d − 1 less its remainder. O(1).
    #[inline(always)]
    fn ceil(self, m: i32) -> (i32, i32) {
        let (q, r) = div(m + self.get() - 1, self.one);
        (q, self.get() - 1 - r)
    }

    /// `n` / d rounded to nearest, halves up, for 0 ≤ `n` ≤ 2³¹ − d:
    /// ⌊(2n + d) / 2d⌋, the quotient plus one where the remainder is at
    /// least half of d. O(1).
    #[inline(always)]
    fn round_up(self, n: i32) -> i32 {
        ((2 * n as u32 + self.one.get()) / self.two) as i32
    }

    /// −`m` / d rounded to nearest, halves up, for 0 ≤ `m` ≤ 2³¹ − d:
    /// −⌊(2m + d − 1) / 2d⌋, −⌊m / d⌋ less one where the remainder is more
    /// than half of d. O(1).
    #[inline(always)]
    fn round_negative(self, m: i32) -> i32 {
        -(((2 * m as u32 + self.one.get() - 1) / self.two) as i32)
    }
}

/// ⌊(4 dY W + r₁ − r₂ − r₃) / 8⌉, halves up, a piece's area from its
/// terms ([`accumulate`]). O(1).
#[inline(always)]
fn piece_area(rise: i32, width: i32, r1: i32, r23: i32) -> i32 {
    (4 * rise * width + r1 - r23 + 4) >> 3
}

/// [`accumulate`] of a vertical walk from a whole raster unit, `DOWN` when
/// it runs down: each row's piece adds its rise times the distance to the
/// right edge, exactly, the same for each whole row. O(r) for r rows.
#[inline(never)]
fn vertical<const DOWN: bool, W: Walked>(walk: W, stride: NonZeroU32, cells: &mut [i32]) {
    let row = Row::new(stride);
    let [x, _, y] = walk.start();
    let end = walk.end_y();
    let col = x >> 8;
    let width = UNIT * (col + 1) - x;
    let mut at = (y >> 8) * row.stride;
    // The first row, to its bottom or the walk's end.
    let bottom = ((y >> 8) + 1) * UNIT;
    let rise = bottom.min(end) - y;
    row.pair::<DOWN>(cells, at, col, rise * width, rise * (width - UNIT));
    if bottom >= end {
        return;
    }
    // The whole rows after it, then the last, which starts on a row
    // boundary and ends at the walk's end.
    let last = (end - 1) & -UNIT;
    let (area, neg_rest) = (UNIT * width, UNIT * (width - UNIT));
    for _ in 0..(last - bottom) >> 8 {
        at += row.stride;
        row.pair::<DOWN>(cells, at, col, area, neg_rest);
    }
    let rise = end - last;
    row.pair::<DOWN>(
        cells,
        at + row.stride,
        col,
        rise * width,
        rise * (width - UNIT),
    );
}

/// The starting cursor of a sloped walk, `RIGHT` when its dx ≥ 0, with
/// height `dy` and row `stride`: its column, row start cell, and distance
/// to the column boundary it moves toward in units of 1/dy. O(1).
#[inline(always)]
fn init_cursor<const RIGHT: bool, W: Walked>(walk: W, dy: i32, stride: i32) -> Cursor {
    let [start_x, start_r, start_y] = walk.start();
    let col = start_x >> 8;
    let d = if RIGHT {
        ((col + 1) * UNIT - start_x) * dy - start_r
    } else {
        (start_x - col * UNIT) * dy + start_r
    };
    Cursor {
        col,
        at: (start_y >> 8) * stride,
        d,
    }
}

/// A walk's place at a row's entry: its column `col`, the row's first cell
/// `at`, and the distance `d` ≥ 0 in units of 1/dy from its point there to
/// the column boundary it moves toward.
#[derive(Clone, Copy)]
struct Cursor {
    col: i32,
    at: i32,
    d: i32,
}

/// A walk's |dx| `adx`, as a divisor `dx` where it is not 0, and its
/// `dy`.
#[derive(Clone, Copy)]
struct Slope {
    adx: i32,
    dx: Divisor,
    dy: Divisor,
}

/// The rises of `walk`'s rows: the first, to its bottom or the walk's
/// end; how many whole rows follow it; and the last, which starts on a
/// row boundary, 0 when the first ends the walk. O(1).
#[inline(always)]
fn rises<W: Walked>(walk: W) -> (i32, i32, i32) {
    let (start, end) = (walk.start()[2], walk.end_y());
    let first = (((start >> 8) + 1) * UNIT).min(end);
    if first >= end {
        return (first - start, 0, 0);
    }
    let last = (end - 1) & -UNIT;
    (first - start, (last - first) >> 8, end - last)
}

/// Area of a plain piece `rise` high whose summed right-edge distances
/// `s = W dy − ρ` fit `8 dY s + dy − 1 < 2³²` (`s < 2.096.000` for
/// `dy ≤ MAX_EXTENT`), computed in one `u32` division by `2 dy`. O(1).
#[inline(always)]
fn plain_small(rise: i32, s: i32, dy: Divisor) -> i32 {
    let value = ((8 * rise as u32 * s as u32 + dy.one.get() - 1) / dy.two) as i32;
    (value + 4) >> 3
}

/// The area of a piece `rise` high that crosses no column boundary,
/// entering its row `d` and leaving it `exit` from the boundary ahead,
/// `RIGHT` when its dx ≥ 0: 4 dY W − r₂ = ⌈T / dy − 1/2⌉ for T = 4 dY (W
/// dy − ρ), which is 4 dY times the distances' sum s, or for a walk to the
/// left, 4 dY times 512 dy less it. For s < 2.096.000 and dy ≤ `MAX_EXTENT`,
/// [`plain_small`] divides once; otherwise s = a dy + b splits into
/// 4 dY a + ⌊(8 dY b + dy − 1) / 2dy⌋, within 32 bits. O(1).
#[inline(always)]
fn plain<const RIGHT: bool>(rise: i32, d: i32, exit: i32, slope: &Slope) -> i32 {
    let s = distances::<RIGHT>(d + exit, slope);
    if (s as u32) < 2_096_000 {
        return plain_small(rise, s, slope.dy);
    }
    let dy = slope.dy.get();
    let (a, b) = slope.dy.div(s);
    let value = 4 * rise * a + ((8 * rise * b + dy - 1) as u32 / slope.dy.two) as i32;
    (value + 4) >> 3
}

/// The sum of a piece's distances to the boundary ahead at its ends,
/// `sum`, for a walk `RIGHT` when its dx ≥ 0, or 512 dy less it for one to
/// the left: W dy − ρ for a piece that crosses no boundary. O(1).
#[inline(always)]
fn distances<const RIGHT: bool>(sum: i32, slope: &Slope) -> i32 {
    if RIGHT {
        sum
    } else {
        2 * UNIT * slope.dy.get() - sum
    }
}

/// r₂ + r₃ of a piece between its row's entry or exit at remainder `rem`
/// over `dy`, `rise` high, and a column boundary at ⌊256σ / |dx|⌋ = `s8`:
/// 0 when `rem` is. O(1).
#[inline(always)]
fn remainder_terms(rise: i32, rem: i32, s8: i32, dy: Divisor) -> i32 {
    if rem == 0 {
        return 0;
    }
    dy.round_up(4 * rise * rem) + ((2 * s8 * dy.div(UNIT * rem).0 + 16384) >> 15)
}

/// The y × 256 of a column boundary's crossing `cy` + `cs` / |dx| below its
/// row's entry, ⌊256 cs / |dx|⌉ added, with ⌊256 cs / |dx|⌋ and its
/// remainder, for |dx| `dx`. O(1).
#[inline(always)]
fn crossing(cy: i32, cs: i32, dx: Divisor) -> (i32, i32, i32) {
    let (q, rem) = dx.div(UNIT * cs);
    (cy * UNIT + q + i32::from(2 * rem >= dx.get()), q, rem)
}

/// Area of an entering piece from an exact whole-unit distance `exact` to a
/// column boundary crossed at `cy + cs / |dx|`. O(1).
#[inline(always)]
fn entering_exact<const RIGHT: bool>(exact: i32, cy: i32, cs: i32, dx: Divisor) -> i32 {
    let width = if RIGHT { exact } else { 2 * UNIT - exact };
    piece_area(cy, width, dx.round_up(4 * cs * width), 0)
}

/// Area of a leaving piece `rise` high from a column boundary at `cs / |dx|`
/// to an exact whole-unit exit distance `exact`. O(1).
#[inline(always)]
fn leaving_exact<const RIGHT: bool>(exact: i32, rise: i32, cs: i32, dx: Divisor) -> i32 {
    let width = if RIGHT { 2 * UNIT - exact } else { exact };
    piece_area(rise, width, dx.round_negative(4 * cs * width), 0)
}

/// Merges the entering area `first`, leaving area `second`, and crossing cover
/// `full` of a single-crossing row `rise` high into the three cell updates
/// `[x, -y, z]` ordered from `low` (`col` when `RIGHT`, else `col - 1`). O(1).
#[inline(always)]
fn merge_crossed<const RIGHT: bool>(rise: i32, full: i32, first: i32, second: i32) -> [i32; 3] {
    if RIGHT {
        let fs = full + second;
        [first, first - fs, rise * UNIT - fs]
    } else {
        let rest = full - first;
        [second, rest + second - rise * UNIT, rest]
    }
}

/// Single-crossing 1-row whole-line updates from whole-unit entry distance
/// `w_enter`, exit distance `w_leave`, height `dy`, and `|dx| = adx`. O(1).
#[inline(always)]
fn crossed_whole<const RIGHT: bool>(
    dy: i32,
    w_enter: i32,
    w_leave: i32,
    adx: NonZeroU32,
) -> [i32; 3] {
    let dx = Divisor::new(adx);
    let (cy, cs) = dx.div(w_enter * dy);
    let (full, _, _) = crossing(cy, cs, dx);
    let first = entering_exact::<RIGHT>(w_enter, cy, cs, dx);
    let second = leaving_exact::<RIGHT>(w_leave, dy - cy, cs, dx);
    merge_crossed::<RIGHT>(dy, full, first, second)
}

/// The area of the piece from a row's entry, `d` from the boundary ahead,
/// to the boundary, crossed at `cy` + `cs` / |dx| below the row's entry with
/// ⌊256 cs / |dx|⌋ `q`, `RIGHT` when dx ≥ 0. When `ZERO_REM` is true, `d` is
/// known to be an exact multiple of `dy` so the entry remainder is 0. O(1).
#[inline(always)]
fn entering<const RIGHT: bool, const ZERO_REM: bool>(
    d: i32,
    (cy, cs, q): (i32, i32, i32),
    slope: &Slope,
) -> i32 {
    if ZERO_REM {
        return entering_exact::<RIGHT>((d as u32 / slope.dy.one) as i32, cy, cs, slope.dx);
    }
    // W: the boundary less the entry's whole x, or twice a cell less the
    // entry's whole distance past the left boundary.
    let (width, pr) = if RIGHT {
        slope.dy.ceil(d)
    } else {
        let (past, pr) = slope.dy.div(d);
        (2 * UNIT - past, pr)
    };
    let r1 = slope.dx.round_up(4 * cs * width);
    piece_area(cy, width, r1, remainder_terms(cy, pr, q, slope.dy))
}

/// The area of the piece `rise` high from the last boundary a row crosses,
/// at `cs` / |dx| past a whole y with ⌊256 cs / |dx|⌋ `q` and its
/// remainder `rem`, to the row's exit `m` past it, `RIGHT` when dx ≥ 0. When
/// `ZERO_REM` is true, `m` is known to be an exact multiple of `dy` so the
/// exit remainder is 0. O(1).
#[inline(always)]
fn leaving<const RIGHT: bool, const ZERO_REM: bool>(
    m: i32,
    rise: i32,
    (cs, q, rem): (i32, i32, i32),
    slope: &Slope,
) -> i32 {
    if ZERO_REM {
        return leaving_exact::<RIGHT>((m as u32 / slope.dy.one) as i32, rise, cs, slope.dx);
    }
    // ⌊−256 cs / |dx|⌋ at the boundary, and W: twice a cell less the
    // exit's whole distance past a right boundary, or the left boundary
    // less the exit's whole x.
    let s8 = -q - i32::from(rem > 0);
    let (width, nr) = if RIGHT {
        let (past, nr) = slope.dy.div(m);
        (2 * UNIT - past, nr)
    } else {
        slope.dy.ceil(m)
    };
    let r1 = slope.dx.round_negative(4 * cs * width);
    piece_area(rise, width, r1, remainder_terms(rise, nr, s8, slope.dy))
}

/// The three merged cell updates `[x, -y, z]` of a row `rise` high that a walk
/// enters `d` before a column boundary and leaves `m` past it, ordered from
/// `low` (`col` when `RIGHT`, else `col - 1`). O(1).
#[inline(always)]
fn crossed<const RIGHT: bool, const ZERO_ENTER: bool, const ZERO_LEAVE: bool>(
    d: i32,
    m: i32,
    rise: i32,
    slope: &Slope,
) -> [i32; 3] {
    // The boundary's y from the row's entry, which lies on the walk
    // exactly.
    let (cy, cs) = slope.dx.div(d);
    let (full, q, rem) = crossing(cy, cs, slope.dx);
    let first = entering::<RIGHT, ZERO_ENTER>(d, (cy, cs, q), slope);
    let second = leaving::<RIGHT, ZERO_LEAVE>(m, rise - cy, (cs, q, rem), slope);
    merge_crossed::<RIGHT>(rise, full, first, second)
}

/// The fewest whole rows that cross no boundary [`steep`] adds together.
const PLAIN_RUN: i32 = 16;

/// [`walk_cells`] of a sloped walk of |dx| at most its dy, which crosses at
/// most one column boundary a row, `RIGHT` when dx ≥ 0 and `DOWN` when it
/// runs down. O(c) for c cells crossed.
#[inline(never)]
fn steep<const RIGHT: bool, const DOWN: bool, W: Walked>(
    walk: W,
    adx: u32,
    dy: NonZeroU32,
    stride: NonZeroU32,
    cells: &mut [i32],
) {
    if dy.get() > MAX_EXTENT as u32 || adx > MAX_EXTENT as u32 {
        return;
    }
    let rows = Row::new(stride);
    let mut cursor = init_cursor::<RIGHT, W>(walk, dy.get() as i32, rows.stride);
    let slope = Slope {
        adx: adx as i32,
        // Only a walk with a nonzero |dx| crosses a boundary and divides
        // by it.
        dx: Divisor::new(NonZeroU32::new(adx).unwrap_or(NonZeroU32::MIN)),
        dy: Divisor::new(dy),
    };
    let (first, whole, last) = rises(walk);
    if whole == 0 && last == 0 {
        steep_row::<RIGHT, DOWN, true, true>(&mut cursor, first, &slope, rows, cells, W::WHOLE);
        return;
    }
    steep_row::<RIGHT, DOWN, true, false>(&mut cursor, first, &slope, rows, cells, W::WHOLE);
    // The whole rows: runs of at least `PLAIN_RUN` plain rows step together
    // without per-row divisions; shorter runs walk row by row without a
    // `cursor.d / step` division.
    if whole > 0 {
        if whole < PLAIN_RUN {
            for _ in 0..whole {
                steep_row::<RIGHT, DOWN, false, false>(
                    &mut cursor,
                    UNIT,
                    &slope,
                    rows,
                    cells,
                    false,
                );
            }
        } else {
            let step = UNIT * slope.adx;
            let mut left = whole;
            while left > 0 {
                // A distance below 0, which only a walk past the extent or
                // with a remainder past its dy has, crosses at once.
                let plain = if step == 0 {
                    left
                } else {
                    (cursor.d / step).clamp(0, left)
                };
                if plain >= PLAIN_RUN {
                    (cursor.at, cursor.d) =
                        plain_rows::<RIGHT, DOWN>(cursor, plain, slope.adx, slope.dy, rows, cells);
                } else {
                    for _ in 0..plain {
                        plain_row::<RIGHT, DOWN>(&mut cursor, UNIT, &slope, rows, cells);
                    }
                }
                left -= plain;
                if left > 0 {
                    crossed_row::<RIGHT, DOWN, false, false>(
                        &mut cursor,
                        UNIT,
                        &slope,
                        rows,
                        cells,
                    );
                    left -= 1;
                }
            }
        }
    }
    if last > 0 {
        steep_row::<RIGHT, DOWN, false, true>(&mut cursor, last, &slope, rows, cells, W::WHOLE);
    }
}

/// Adds the pieces of `count` whole rows of a walk, entered at `cursor`,
/// that cross no column boundary, and returns the `(at, d)` past them. Each
/// row's 4 dY W − r₂ is ⌊D / 2dy⌋ for D = 2048 s + dy − 1 ([`plain`]), the
/// sum s of its distances falling by 2 × 256 |dx| a row, or rising to the
/// left, so D moves by 4.096 × 256 |dx| and its quotient and remainder by
/// 2dy step by that's, each taken within 32 bits from those of s by dy and
/// of 256 |dx| by 2dy. O(n) for n rows.
#[inline(never)]
fn plain_rows<const RIGHT: bool, const DOWN: bool>(
    cursor: Cursor,
    count: i32,
    adx: i32,
    dy_div: Divisor,
    rows: Row,
    cells: &mut [i32],
) -> (i32, i32) {
    let step = UNIT * adx;
    let (twice, dy) = (dy_div.two, dy_div.get());
    let sum = 2 * cursor.d - step;
    let s = if RIGHT { sum } else { 2 * UNIT * dy - sum };
    let (a, b) = dy_div.div(s);
    let (q, mut rem) = div(2048 * b + dy - 1, twice);
    let mut value = 1024 * a + q;
    let (sq, sr) = div(step, twice);
    let (dq, dr) = div(4096 * sr, twice);
    let dq = 4096 * sq + dq;
    let twice = twice.get() as i32;
    let (col, mut at) = (cursor.col, cursor.at);
    let inner = (col as u32) < rows.inner;
    for _ in 0..count {
        let area = (value + 4) >> 3;
        let neg_rest = area - FULL;
        if inner {
            let first = (at + col) as u32 as usize;
            let Some([left, right]) = cells.get_mut(first..first + 2) else {
                panic!("a cell pair past the cells");
            };
            if DOWN {
                *left = left.wrapping_add(area);
                *right = right.wrapping_sub(neg_rest);
            } else {
                *left = left.wrapping_sub(area);
                *right = right.wrapping_add(neg_rest);
            }
        } else {
            let (a, r) = if DOWN {
                (area, FULL - area)
            } else {
                (-area, neg_rest)
            };
            pair_edge(cells, rows.stride, at, col, a, r);
        }
        at += rows.stride;
        if RIGHT {
            (value, rem) = (value - dq, rem - dr);
            if rem < 0 {
                (value, rem) = (value - 1, rem + twice);
            }
        } else {
            (value, rem) = (value + dq, rem + dr);
            if rem >= twice {
                (value, rem) = (value + 1, rem - twice);
            }
        }
    }
    (at, cursor.d - count * step)
}

/// Adds the pieces of a steep walk's row `rise` high, entered at
/// `cursor`, and moves it to the next row. O(1).
#[inline(always)]
fn steep_row<const RIGHT: bool, const DOWN: bool, const FIRST: bool, const LAST: bool>(
    cursor: &mut Cursor,
    rise: i32,
    slope: &Slope,
    rows: Row,
    cells: &mut [i32],
    whole: bool,
) {
    if cursor.d - rise * slope.adx >= 0 {
        plain_row::<RIGHT, DOWN>(cursor, rise, slope, rows, cells);
    } else if whole {
        crossed_row::<RIGHT, DOWN, FIRST, LAST>(cursor, rise, slope, rows, cells);
    } else {
        crossed_row::<RIGHT, DOWN, false, false>(cursor, rise, slope, rows, cells);
    }
}

/// [`steep_row`] of a row that crosses no column boundary. O(1).
#[inline(always)]
fn plain_row<const RIGHT: bool, const DOWN: bool>(
    cursor: &mut Cursor,
    rise: i32,
    slope: &Slope,
    rows: Row,
    cells: &mut [i32],
) {
    let exit = cursor.d - rise * slope.adx;
    let area = plain::<RIGHT>(rise, cursor.d, exit, slope);
    rows.pair::<DOWN>(cells, cursor.at, cursor.col, area, area - rise * UNIT);
    cursor.d = exit;
    cursor.at += rows.stride;
}

/// [`steep_row`] of a row that crosses a column boundary. O(1).
#[inline(always)]
fn crossed_row<
    const RIGHT: bool,
    const DOWN: bool,
    const ZERO_ENTER: bool,
    const ZERO_LEAVE: bool,
>(
    cursor: &mut Cursor,
    rise: i32,
    slope: &Slope,
    rows: Row,
    cells: &mut [i32],
) {
    let exit = cursor.d - rise * slope.adx;
    let pieces = crossed::<RIGHT, ZERO_ENTER, ZERO_LEAVE>(cursor.d, -exit, rise, slope);
    rows.crossing::<RIGHT, DOWN>(cells, cursor.at, cursor.col, pieces);
    let col = if RIGHT {
        cursor.col + 1
    } else {
        cursor.col - 1
    };
    (cursor.col, cursor.d) = (col, exit + UNIT * slope.dy.get());
    cursor.at += rows.stride;
}

/// [`walk_cells`] of a sloped walk of |dx| wider than its dy. The y of
/// each boundary a row crosses after its first, `cy` + `cs` / |dx| below
/// the row's entry, comes by a step of ⌊256 dy / |dx|⌋ and the remainder.
/// O(c) for c cells crossed.
#[inline(never)]
fn shallow<const RIGHT: bool, const DOWN: bool, W: Walked>(
    walk: W,
    adx: NonZeroU32,
    dy: NonZeroU32,
    stride: NonZeroU32,
    cells: &mut [i32],
) {
    if dy.get() > MAX_EXTENT as u32 || adx.get() > MAX_EXTENT as u32 {
        // Past the extent, its rows' 256 dy would pass 32 bits and their
        // crossings never end.
        return;
    }
    let rows = Row::new(stride);
    let mut cursor = init_cursor::<RIGHT, W>(walk, dy.get() as i32, rows.stride);
    let slope = Slope {
        adx: adx.get() as i32,
        dx: Divisor::new(adx),
        dy: Divisor::new(dy),
    };
    // The step between boundaries, taken once a row crosses two.
    let mut between = None;
    let mut y = walk.start()[2];
    let end = walk.end_y();
    let mut next_y = ((y & -UNIT) + UNIT).min(end);
    loop {
        shallow_row::<RIGHT, DOWN, false, false>(
            &mut cursor,
            next_y - y,
            &mut between,
            &slope,
            rows,
            cells,
        );
        if next_y >= end {
            break;
        }
        y = next_y;
        next_y = (y + UNIT).min(end);
    }
}

/// Adds the pieces of a shallow walk's row `rise` high, entered at
/// `cursor`, and moves it to the next row, taking the walk's step
/// `between` boundaries the first time a row crosses two. O(k) for the k
/// boundaries the row crosses.
#[inline(always)]
fn shallow_row<
    const RIGHT: bool,
    const DOWN: bool,
    const ZERO_ENTER: bool,
    const ZERO_LEAVE: bool,
>(
    cursor: &mut Cursor,
    rise: i32,
    between: &mut Option<Between>,
    slope: &Slope,
    rows: Row,
    cells: &mut [i32],
) {
    let span = UNIT * slope.dy.get();
    let exit = cursor.d - rise * slope.adx;
    if exit >= 0 {
        let area = plain::<RIGHT>(rise, cursor.d, exit, slope);
        rows.pair::<DOWN>(cells, cursor.at, cursor.col, area, area - rise * UNIT);
        cursor.d = exit;
    } else {
        // The exit's distance from the next boundary.
        let mut ahead = exit + span;
        if ahead >= 0 {
            // Single column boundary crossed in this row: accumulate both
            // pieces directly as one three-cell crossing.
            let pieces = crossed::<RIGHT, ZERO_ENTER, ZERO_LEAVE>(cursor.d, -exit, rise, slope);
            rows.crossing::<RIGHT, DOWN>(cells, cursor.at, cursor.col, pieces);
            let col = if RIGHT {
                cursor.col + 1
            } else {
                cursor.col - 1
            };
            (cursor.col, cursor.d) = (col, ahead);
        } else {
            let (cy, cs) = slope.dx.div(cursor.d);
            let (q, rem) = slope.dx.div(UNIT * cs);
            // Track the rounded crossing ⌊256 y⌉ directly via a biased
            // remainder `r = (rem + ⌊|dx|/2⌋) mod |dx|`, so each middle step
            // needs only one carry check instead of maintaining `floor` and
            // comparing against `half`.
            let adx = slope.adx;
            let adx_half = adx >> 1;
            let mut r = rem + adx_half;
            let mut full = cy * UNIT + q;
            if r >= adx {
                full += 1;
                r -= adx;
            }
            let enter = entering::<RIGHT, ZERO_ENTER>(cursor.d, (cy, cs, q), slope);
            let between = *between.get_or_insert_with(|| Between::new(slope.dy.get(), slope.dx));
            let mut col = cursor.col;
            // Between column boundaries, a cell wide: adjacent `+between.area`
            // and `-between.area` contributions on interior cells cancel,
            // leaving two boundary pairs plus one single-cell delta per extra
            // middle column (only when 3+ boundaries are crossed).
            if RIGHT {
                rows.pair::<DOWN>(cells, cursor.at, col, enter, enter - full - between.area);
                col += 2;
                r += between.rem;
                let mut diff = between.floor;
                if r >= adx {
                    r -= adx;
                    diff += 1;
                }
                full += diff;
                ahead += span;
                let last_diff = if ahead >= 0 {
                    diff
                } else {
                    let start = cursor.at as u32 as usize;
                    let row = &mut cells[start..start + rows.stride as usize];
                    let v = if DOWN { diff } else { -diff };
                    add_row_cell(row, col, v);
                    col += 1;
                    loop {
                        r += between.rem;
                        let mut diff = between.floor;
                        if r >= adx {
                            r -= adx;
                            diff += 1;
                        }
                        full += diff;
                        ahead += span;
                        if ahead >= 0 {
                            break diff;
                        }
                        let v = if DOWN { diff } else { -diff };
                        add_row_cell(row, col, v);
                        col += 1;
                    }
                };
                let (floor, rem) = if r >= adx_half {
                    (full, r - adx_half)
                } else {
                    (full - 1, r + adx - adx_half)
                };
                let (cy, q) = (floor >> 8, floor & (UNIT - 1));
                let cs = (q * adx + rem) >> 8;
                let leave =
                    leaving::<RIGHT, ZERO_LEAVE>(span - ahead, rise - cy, (cs, q, rem), slope);
                rows.pair::<DOWN>(
                    cells,
                    cursor.at,
                    col,
                    last_diff - between.area + leave,
                    full + leave - rise * UNIT,
                );
                (cursor.col, cursor.d) = (col, ahead);
            } else {
                r += between.rem;
                let mut diff = between.floor;
                if r >= adx {
                    r -= adx;
                    diff += 1;
                }
                let prev_full = full;
                full += diff;
                rows.pair::<DOWN>(
                    cells,
                    cursor.at,
                    col,
                    enter + diff - between.area,
                    enter - prev_full,
                );
                ahead += span;
                col -= 1;
                if ahead < 0 {
                    let start = cursor.at as u32 as usize;
                    let row = &mut cells[start..start + rows.stride as usize];
                    while ahead < 0 {
                        r += between.rem;
                        let mut diff = between.floor;
                        if r >= adx {
                            r -= adx;
                            diff += 1;
                        }
                        full += diff;
                        let v = if DOWN { diff } else { -diff };
                        add_row_cell(row, col, v);
                        ahead += span;
                        col -= 1;
                    }
                }
                let (floor, rem) = if r >= adx_half {
                    (full, r - adx_half)
                } else {
                    (full - 1, r + adx - adx_half)
                };
                let (cy, q) = (floor >> 8, floor & (UNIT - 1));
                let cs = (q * adx + rem) >> 8;
                let leave =
                    leaving::<RIGHT, ZERO_LEAVE>(span - ahead, rise - cy, (cs, q, rem), slope);
                rows.pair::<DOWN>(
                    cells,
                    cursor.at,
                    col - 1,
                    leave,
                    full + leave - between.area - rise * UNIT,
                );
                (cursor.col, cursor.d) = (col - 1, ahead);
            }
        }
    }
    cursor.at += rows.stride;
}

/// The step from one column boundary's crossing to the next and the area
/// of a piece between them. The crossings' y moves by 256 dy / |dx|, cq =
/// ⌊256 dy / |dx|⌋ and the remainder cr, so their 256 y by 256 cq plus 256
/// cr / |dx|: `floor` = 256 cq + ⌊256 cr / |dx|⌋ and the remainder `rem`,
/// one more where the remainders' sum reaches |dx|. Every such piece has σ =
/// cr, or |dx| less when the crossing's y carries, which takes 1.024 off r₁
/// exactly and adds as much to 4 dY W, so all are alike.
#[derive(Clone, Copy)]
struct Between {
    floor: i32,
    rem: i32,
    area: i32,
}

impl Between {
    /// The step of a line's `dy` and |dx| `dx`. O(1).
    #[inline(always)]
    fn new(dy: i32, dx: Divisor) -> Between {
        let (cq, cr) = dx.div(UNIT * dy);
        let (q, rem) = dx.div(UNIT * cr);
        let r1 = dx.round_up(4 * cr * UNIT);
        Between {
            floor: cq * UNIT + q,
            rem,
            area: piece_area(cq, UNIT, r1, 0),
        }
    }
}

/// The coverage of 16.16 winding `sum` under `rule`, in 16.16: at most one
/// for nonzero, folded for even-odd. O(1).
pub fn fill(sum: i32, rule: FillRule) -> i32 {
    match rule {
        FillRule::NonZero => sum.clamp(-FULL, FULL).abs(),
        FillRule::EvenOdd => {
            let folded = sum.wrapping_abs() & (2 * FULL - 1);
            if folded > FULL {
                2 * FULL - folded
            } else {
                folded
            }
        }
    }
}

/// One job of a batch: a `width` × `height` coverage image filled under
/// `rule`, supersampled when `supersample`, its rows' sums starting from
/// `winding`, the gap winding of a strip; its lines and walks; and where
/// its accumulation cells and coverage words start in its sequence's
/// scratch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Job {
    pub width: u32,
    pub height: u32,
    pub rule: FillRule,
    pub supersample: bool,
    pub winding: i32,
    pub lines: Range<u32>,
    pub walks: Range<u32>,
    pub cells: u32,
    pub coverage: u32,
    pub sequence: u32,
}

/// The words of a job the kernels read.
pub const JOB_WORDS: usize = 8;

/// The words of a coverage row the kernels read: its job and its row.
pub const ROW_WORDS: usize = 2;

impl Job {
    fn factor(&self) -> u32 {
        if self.supersample { SUPERSAMPLE } else { 1 }
    }

    /// The 16.16 sum its rows start from, its winding's, wrapped to 32
    /// bits. O(1).
    pub(crate) fn start(&self) -> i32 {
        self.winding.wrapping_mul(FULL)
    }

    /// Accumulation cells per row.
    pub fn stride(&self) -> u32 {
        self.width * self.factor()
    }

    /// Accumulation rows.
    pub fn rows(&self) -> u32 {
        self.height * self.factor()
    }

    /// Coverage words per row, four bytes each, little-endian.
    pub fn out_stride(&self) -> u32 {
        self.width.div_ceil(4)
    }

    /// The scratch words it takes: cells and coverage.
    fn scratch(&self) -> u64 {
        u64::from(self.stride()) * u64::from(self.rows())
            + u64::from(self.out_stride()) * u64::from(self.height)
    }

    /// The words the kernels read: its cells' offset, cells per row, width,
    /// height, coverage offset and words per row, its flags (bit 0
    /// even-odd, bit 1 supersampled), and its starting winding. O(1).
    pub fn words(&self) -> [u32; JOB_WORDS] {
        let flags = u32::from(self.rule == FillRule::EvenOdd) | u32::from(self.supersample) << 1;
        [
            self.cells,
            self.stride(),
            self.width,
            self.height,
            self.coverage,
            self.out_stride(),
            flags,
            self.winding as u32,
        ]
    }
}

/// A run of a batch's jobs that fits the scratch: their accumulation cells
/// first, then their coverage words.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sequence {
    pub jobs: Range<u32>,
    pub lines: Range<u32>,
    pub walks: Range<u32>,
    /// Its jobs' coverage rows among the batch's, which count each job's
    /// rows in turn.
    pub rows: Range<u32>,
    /// The cells, which the sequence clears first; its coverage starts
    /// after them.
    pub cells: u32,
    pub words: u32,
}

/// Segments and jobs for the GPU path: the frame's jobs, their lines and
/// walks, and the sequences they split into, each within [`SCRATCH`],
/// whose coverage rows count the jobs' rows in order. It keeps its
/// allocations across frames.
#[derive(Debug, Default)]
pub struct RasterBatch {
    pub jobs: Vec<Job>,
    /// Each job's lines in turn that lie within its rows, moved by its
    /// origin: each is walked from end to end ([`Walk::whole`]), a
    /// horizontal one adding nothing.
    pub lines: Vec<Line>,
    /// Each job's walks in turn, each tagged with its job: a strip's, and
    /// its lines that reach past its rows, clipped to them.
    pub walks: Vec<Walk>,
    pub sequences: Vec<Sequence>,
    /// The coverage rows of its jobs.
    rows: u32,
}

impl RasterBatch {
    pub fn clear(&mut self) {
        self.jobs.clear();
        self.lines.clear();
        self.walks.clear();
        self.sequences.clear();
        self.rows = 0;
    }

    pub fn is_empty(&self) -> bool {
        self.jobs.is_empty()
    }

    /// Adds the job of filling `lines`, moved by −`origin` raster units,
    /// into a `width` × `height` image under `rule`, supersampled when
    /// `supersample`, from `winding`, in the last sequence or, when that
    /// would pass the scratch, a new one; returns its index. A line within
    /// the job's rows goes to [`RasterBatch::lines`], moved, and one that
    /// reaches past them to [`RasterBatch::walks`] clipped to them, unless
    /// horizontal. Each line lies within [`MAX_EXTENT`] along
    /// both axes, as [`push_line`] splits them: the executors' arithmetic
    /// holds only there ([`accumulate`]). O(l) for l lines.
    ///
    /// # Panics
    ///
    /// When the job alone passes the scratch.
    #[allow(clippy::too_many_arguments)]
    pub fn push(
        &mut self,
        width: u32,
        height: u32,
        rule: FillRule,
        supersample: bool,
        winding: i32,
        lines: &[Line],
        origin: [i32; 2],
    ) -> usize {
        self.push_with(
            width,
            height,
            rule,
            supersample,
            winding,
            |rows, job, kept, walks| {
                // Both ends within the rows, as unsigned compares take
                // them: the rows' bottom, at most 2³⁰ for a job with
                // cells, lies below any negative y's bits.
                let bottom = rows.saturating_mul(UNIT as u32);
                let within = |line: &Line| {
                    ((line.y0 - origin[1]) as u32 <= bottom)
                        & ((line.y1 - origin[1]) as u32 <= bottom)
                };
                let moved = |line: &Line| Line {
                    x0: line.x0 - origin[0],
                    y0: line.y0 - origin[1],
                    x1: line.x1 - origin[0],
                    y1: line.y1 - origin[1],
                };
                // A job whose lines all lie within its rows, as an atlas
                // entry's do, takes them in a pass that checks them and one
                // that copies them, with no branch per line.
                if origin == [0, 0] {
                    let max_y = lines
                        .iter()
                        .fold(0u32, |m, l| m.max(l.y0 as u32).max(l.y1 as u32));
                    if max_y <= bottom {
                        kept.extend_from_slice(lines);
                        return;
                    }
                } else if lines.iter().fold(true, |all, line| all & within(line)) {
                    kept.extend(lines.iter().map(moved));
                    return;
                }
                for line in lines {
                    if within(line) {
                        kept.push(moved(line));
                    } else if let Some(walk) = clipped(line, origin, rows, job) {
                        walks.push(walk);
                    }
                }
            },
        )
    }

    /// [`RasterBatch::push`] of a job whose lines are given as `walks`,
    /// each within the job's rows, as a strip's are
    /// ([`crate::strips::Strip::walks`]), each tagged with the job, its
    /// direction kept. O(w) for w walks.
    ///
    /// # Panics
    ///
    /// When the job alone passes the scratch; in a debug build, when a walk
    /// reaches past its rows, as one of a strip pushed with the other
    /// sampling would, whose cells lie in other jobs' and past the CPU
    /// executor's.
    pub fn push_walks(
        &mut self,
        width: u32,
        height: u32,
        rule: FillRule,
        supersample: bool,
        winding: i32,
        walks: &[Walk],
    ) -> usize {
        self.push_with(
            width,
            height,
            rule,
            supersample,
            winding,
            |rows, job, _, out| {
                debug_assert!(
                    walks.iter().all(|walk| {
                        walk.start_y >= 0
                            && i64::from(walk.end_y) <= i64::from(rows) * i64::from(UNIT)
                    }),
                    "a walk reaches past its job's {rows} rows"
                );
                out.extend(walks.iter().map(|walk| Walk {
                    tag: (walk.tag & Walk::UP) | job,
                    ..*walk
                }))
            },
        )
    }

    /// Adds a job, its lines and walks appended by `add` given its raster
    /// rows and its index. O(1) besides `add`.
    fn push_with(
        &mut self,
        width: u32,
        height: u32,
        rule: FillRule,
        supersample: bool,
        winding: i32,
        add: impl FnOnce(u32, u32, &mut Vec<Line>, &mut Vec<Walk>),
    ) -> usize {
        let index = self.jobs.len() as u32;
        let mut job = Job {
            width,
            height,
            rule,
            supersample,
            winding,
            lines: 0..0,
            walks: 0..0,
            cells: 0,
            coverage: 0,
            sequence: 0,
        };
        let needed = job.scratch();
        assert!(
            needed * 4 <= SCRATCH,
            "a {width} × {height} job passes the scratch"
        );
        let fits = self.sequences.last().is_some_and(|sequence| {
            (u64::from(sequence.cells) + u64::from(sequence.words) + needed) * 4 <= SCRATCH
        });
        if !fits {
            let (lines, walks, rows) =
                (self.lines.len() as u32, self.walks.len() as u32, self.rows);
            self.sequences.push(Sequence {
                jobs: index..index,
                lines: lines..lines,
                walks: walks..walks,
                rows: rows..rows,
                cells: 0,
                words: 0,
            });
        }
        job.sequence = self.sequences.len() as u32 - 1;
        let sequence = self.sequences.last_mut().expect("a sequence");
        job.cells = sequence.cells;
        job.coverage = sequence.words;
        sequence.cells += job.stride() * job.rows();
        sequence.words += job.out_stride() * height;
        let (lines, walks) = (self.lines.len() as u32, self.walks.len() as u32);
        add(job.rows(), index, &mut self.lines, &mut self.walks);
        job.lines = lines..self.lines.len() as u32;
        job.walks = walks..self.walks.len() as u32;
        self.rows += height;
        sequence.jobs.end = index + 1;
        sequence.lines.end = self.lines.len() as u32;
        sequence.walks.end = self.walks.len() as u32;
        sequence.rows.end = self.rows;
        self.jobs.push(job);
        index as usize
    }
}

/// Where a batch's tables start among the words the kernels read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tables {
    pub jobs: u32,
    pub rows: u32,
    pub lines: u32,
    pub walks: u32,
}

impl RasterBatch {
    /// Appends the words the kernels read to `out`: the jobs, each
    /// coverage row's job and its row there, the lines, each with its
    /// job, then the walks; returns where each table starts in `out`.
    /// O(j + r + l + w) for its jobs, coverage rows, lines, and walks.
    pub fn words(&self, out: &mut Vec<u32>) -> Tables {
        let rows: usize = self.jobs.iter().map(|job| job.height as usize).sum();
        let jobs = out.len();
        let rows_at = jobs + self.jobs.len() * JOB_WORDS;
        let lines_at = rows_at + rows * ROW_WORDS;
        let walks_at = lines_at + self.lines.len() * LINE_WORDS;
        // The tables in place, each word written over a zero.
        out.resize(walks_at + self.walks.len() * WALK_WORDS, 0);
        let (job_words, rest) = out[jobs..].split_at_mut(rows_at - jobs);
        let (mut row_words, rest) = rest.split_at_mut(lines_at - rows_at);
        let (mut line_words, walk_words) = rest.split_at_mut(walks_at - lines_at);
        let job_slots = job_words.chunks_exact_mut(JOB_WORDS);
        for ((index, job), slot) in self.jobs.iter().enumerate().zip(job_slots) {
            slot.copy_from_slice(&job.words());
            // Each coverage row's job and its row there, then each line's
            // ends and its job, each job's taking the words after the last
            // job's.
            let rows;
            (rows, row_words) =
                std::mem::take(&mut row_words).split_at_mut(job.height as usize * ROW_WORDS);
            for (row, slot) in rows.chunks_exact_mut(ROW_WORDS).enumerate() {
                slot.copy_from_slice(&[index as u32, row as u32]);
            }
            let lines = &self.lines[job.lines.start as usize..job.lines.end as usize];
            let words;
            (words, line_words) =
                std::mem::take(&mut line_words).split_at_mut(lines.len() * LINE_WORDS);
            for (&Line { x0, y0, x1, y1 }, slot) in
                lines.iter().zip(words.chunks_exact_mut(LINE_WORDS))
            {
                slot.copy_from_slice(&[x0 as u32, y0 as u32, x1 as u32, y1 as u32, index as u32]);
            }
        }
        for (walk, slot) in self
            .walks
            .iter()
            .zip(walk_words.chunks_exact_mut(WALK_WORDS))
        {
            slot.copy_from_slice(&walk.words());
        }
        Tables {
            jobs: jobs as u32,
            rows: rows_at as u32,
            lines: lines_at as u32,
            walks: walks_at as u32,
        }
    }
}

/// The executor for the CPU path: the kernels' integer arithmetic, so its
/// coverage equals theirs bit for bit, resolving through the CPU's
/// [SIMD kernel](crate::simd::Kernel::chosen). It keeps its cells across
/// jobs, each 0 between them: a job's resolve leaves its cells 0, so the
/// next needs no clear.
#[derive(Debug, Default)]
pub struct CpuRasterizer {
    cells: Vec<i32>,
    /// Whether a job stopped, by a panic, between its accumulation and the
    /// end of its resolve, which may leave cells that are not 0.
    dirty: bool,
}

impl CpuRasterizer {
    /// Fills job `index` of `batch` into `out`, its `height` rows each
    /// `stride` bytes apart, `width` bytes of coverage each. O(l + c + p)
    /// for l lines and walks, c cells crossed, and p raster pixels.
    pub fn job(&mut self, batch: &RasterBatch, index: usize, out: &mut [u8], stride: usize) {
        let job = &batch.jobs[index];
        let lines = &batch.lines[job.lines.start as usize..job.lines.end as usize];
        let walks = &batch.walks[job.walks.start as usize..job.walks.end as usize];
        self.run(job, lines, walks, out, stride);
    }

    /// Fills `lines`, moved by −`origin` raster units, into a `width` ×
    /// `height` image under `rule`, supersampled when `supersample`, its
    /// rows' sums starting from `winding`, as a job of those
    /// ([`RasterBatch::push`]) fills, without a batch or its scratch
    /// limit; its rows lie `stride` bytes apart in `out`. O(l + c + p) for
    /// l lines, c cells crossed, and p raster pixels.
    ///
    /// # Panics
    ///
    /// When `out` holds fewer than `height` rows of `width` bytes, `stride`
    /// bytes apart.
    #[allow(clippy::too_many_arguments)]
    pub fn fill(
        &mut self,
        width: u32,
        height: u32,
        rule: FillRule,
        supersample: bool,
        winding: i32,
        lines: &[Line],
        origin: [i32; 2],
        out: &mut [u8],
        stride: usize,
    ) {
        let job = Job {
            width,
            height,
            rule,
            supersample,
            winding,
            lines: 0..0,
            walks: 0..0,
            cells: 0,
            coverage: 0,
            sequence: 0,
        };
        let cells_per_row = job.stride() as i32;
        let cells = self.cells(&job);
        for line in lines {
            if let Some(walk) = Walk::new(line, origin, job.rows()) {
                accumulate(&walk, cells_per_row, cells);
            }
        }
        self.resolve(&job, out, stride);
    }

    /// [`CpuRasterizer::fill`] of `walks`, each within the job's rows, as a
    /// strip's are ([`crate::strips::Strip::walks`]). O(c + p) for c cells
    /// crossed and p raster pixels.
    ///
    /// # Panics
    ///
    /// As [`CpuRasterizer::fill`], and when a walk reaches past the job's
    /// rows.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fill_walks(
        &mut self,
        width: u32,
        height: u32,
        rule: FillRule,
        supersample: bool,
        winding: i32,
        walks: &[Walk],
        out: &mut [u8],
        stride: usize,
    ) {
        let job = Job {
            width,
            height,
            rule,
            supersample,
            winding,
            lines: 0..0,
            walks: 0..0,
            cells: 0,
            coverage: 0,
            sequence: 0,
        };
        self.run(&job, &[], walks, out, stride);
    }

    /// Accumulates `lines`, each walked whole ([`Walk::whole`]), and
    /// `walks` into `job`'s cells and resolves them into `out`. O(l + c +
    /// p) for l lines and walks, c cells crossed, and p raster pixels.
    #[inline(always)]
    fn run(&mut self, job: &Job, lines: &[Line], walks: &[Walk], out: &mut [u8], stride: usize) {
        let cells_per_row = job.stride() as i32;
        let cells = self.cells(job);
        if !lines.is_empty() {
            accumulate_lines(lines, cells_per_row, cells);
        }
        if !walks.is_empty()
            && cells_per_row > 0
            && let Some(stride) = NonZeroU32::new(cells_per_row as u32)
        {
            for walk in walks {
                walk_cells_with(walk, walk.tag & Walk::UP == 0, stride, cells);
            }
        }
        self.resolve(job, out, stride);
    }

    /// `job`'s cells, all 0, as many as it takes, marked as in use until
    /// its resolve. O(1), besides the cells it adds and, after a job that
    /// stopped, setting every cell to 0.
    #[inline(always)]
    fn cells(&mut self, job: &Job) -> &mut [i32] {
        let count = job.stride() as usize * job.rows() as usize;
        if self.dirty {
            self.cells.fill(0);
        }
        if self.cells.len() < count {
            self.cells.resize(count, 0);
        }
        self.dirty = true;
        &mut self.cells[..count]
    }

    /// Resolves `job`'s accumulated cells into `out`, rows `stride` bytes
    /// apart, leaving them 0. O(p) for p raster pixels.
    #[inline(always)]
    fn resolve(&mut self, job: &Job, out: &mut [u8], stride: usize) {
        let count = job.stride() as usize * job.rows() as usize;
        crate::simd::Kernel::chosen().resolve_clearing(job, &mut self.cells[..count], out, stride);
        self.dirty = false;
    }
}

/// [`accumulate_line`] of each of `lines`, a job's, `stride` cells a
/// row. O(c) for c cells crossed.
#[inline(never)]
fn accumulate_lines(lines: &[Line], stride: i32, cells: &mut [i32]) {
    let Some(stride) = NonZeroU32::new(stride.max(0) as u32) else {
        return;
    };
    let row = Row::new(stride);
    for line in lines {
        accumulate_line(line, &row, stride, cells);
    }
}

/// Resolves `job`'s accumulated `cells` into `out`, rows `stride` bytes
/// apart: per row the prefix sum from the job's winding, the fill rule,
/// and the scale to 8 bits, averaging each 4 × 4 block of a supersampled
/// job's resolved values first, the reference for the resolve kernel.
/// O(p) for p raster pixels.
pub fn resolve(job: &Job, cells: &[i32], out: &mut [u8], stride: usize) {
    let factor = job.factor() as usize;
    let cells_per_row = job.stride() as usize;
    for y in 0..job.height as usize {
        let mut sums = [job.start(); SUPERSAMPLE as usize];
        for x in 0..job.width as usize {
            let mut total = 0;
            for (sub, sum) in sums.iter_mut().enumerate().take(factor) {
                let row = (y * factor + sub) * cells_per_row + x * factor;
                for &cell in &cells[row..row + factor] {
                    *sum = sum.wrapping_add(cell);
                    total += fill(*sum, job.rule);
                }
            }
            out[y * stride + x] = if factor == 1 {
                (total * 255 + (1 << 15)) >> 16
            } else {
                (total * 255 + (1 << 19)) >> 20
            } as u8;
        }
    }
}

/// The coverage of `lines`, relative to the pixel `origin` in raster
/// units, in a `width` × `height` image under `rule`, supersampled when
/// `supersample`, by a one-job batch. O(c + p) for c cells crossed and p
/// raster pixels.
pub fn rasterize(
    width: u32,
    height: u32,
    rule: FillRule,
    supersample: bool,
    lines: &[Line],
) -> Vec<u8> {
    let mut batch = RasterBatch::default();
    batch.push(width, height, rule, supersample, 0, lines, [0, 0]);
    let mut out = vec![0; width as usize * height as usize];
    CpuRasterizer::default().job(&batch, 0, &mut out, width as usize);
    out
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::strips::Tiling;

    /// A line in f64 pixels and its winding direction.
    #[derive(Clone, Copy, Debug)]
    struct Edge {
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
    }

    impl Edge {
        fn x_at(&self, y: f64) -> f64 {
            self.x0 + (y - self.y0) * (self.x1 - self.x0) / (self.y1 - self.y0)
        }
    }

    /// The area of the band from `top` to `bottom` between −∞ and `x`
    /// that lies right of the edge from `x_top` to `x_bottom`. O(1).
    fn left_of(x_top: f64, x_bottom: f64, height: f64, x: f64) -> f64 {
        let (low, high) = (x_top.min(x_bottom), x_top.max(x_bottom));
        if x <= low {
            0.0
        } else if x >= high {
            height * (x - (x_top + x_bottom) * 0.5)
        } else {
            (x - low) * (x - low) * height / (2.0 * (high - low))
        }
    }

    /// The exact filled area of each pixel of a `width` × `height` image
    /// under `rule`, from `lines` in raster units, `factor` raster pixels
    /// per pixel: by horizontal bands at every row boundary, end point, and
    /// intersection, in which the lines keep their order, each pair of
    /// neighbors bounding a trapezoid whose area by column is exact. O(s² +
    /// b × s log s) for s lines and b bands.
    pub fn exact(lines: &[Line], width: u32, height: u32, rule: FillRule, factor: u32) -> Vec<f64> {
        let scale = 1.0 / (f64::from(UNIT) * f64::from(factor));
        let edges: Vec<(Edge, f64)> = lines
            .iter()
            .filter(|line| line.y0 != line.y1)
            .map(|line| {
                let edge = Edge {
                    x0: f64::from(line.x0) * scale,
                    y0: f64::from(line.y0) * scale,
                    x1: f64::from(line.x1) * scale,
                    y1: f64::from(line.y1) * scale,
                };
                (edge, if line.y1 > line.y0 { 1.0 } else { -1.0 })
            })
            .collect();
        let mut ys: Vec<f64> = (0..=height).map(f64::from).collect();
        for (edge, _) in &edges {
            ys.extend([edge.y0, edge.y1]);
        }
        for (i, (a, _)) in edges.iter().enumerate() {
            for (b, _) in &edges[i + 1..] {
                // The intersection of the two segments, if they cross.
                let (dax, day) = (a.x1 - a.x0, a.y1 - a.y0);
                let (dbx, dby) = (b.x1 - b.x0, b.y1 - b.y0);
                let denominator = dax * dby - day * dbx;
                if denominator == 0.0 {
                    continue;
                }
                let t = ((b.x0 - a.x0) * dby - (b.y0 - a.y0) * dbx) / denominator;
                let u = ((b.x0 - a.x0) * day - (b.y0 - a.y0) * dax) / denominator;
                if (0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&u) {
                    ys.push(a.y0 + t * day);
                }
            }
        }
        ys.retain(|y| (0.0..=f64::from(height)).contains(y));
        ys.sort_by(f64::total_cmp);
        ys.dedup();
        let mut area = vec![0.0; width as usize * height as usize];
        let mut active = Vec::new();
        for band in ys.windows(2) {
            let (top, bottom) = (band[0], band[1]);
            if bottom - top < 1e-12 {
                continue;
            }
            let middle = (top + bottom) * 0.5;
            let row = middle.floor() as usize;
            active.clear();
            for (edge, dir) in &edges {
                let (low, high) = (edge.y0.min(edge.y1), edge.y0.max(edge.y1));
                if low <= middle && middle < high {
                    active.push((edge.x_at(middle), edge.x_at(top), edge.x_at(bottom), *dir));
                }
            }
            active.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut winding = 0.0;
            for pair in active.windows(2) {
                winding += pair[0].3;
                let filled = match rule {
                    FillRule::NonZero => winding != 0.0,
                    FillRule::EvenOdd => (winding as i64).rem_euclid(2) == 1,
                };
                if !filled {
                    continue;
                }
                let (left, right) = (pair[0], pair[1]);
                let h = bottom - top;
                let within =
                    |x: f64| left_of(left.1, left.2, h, x) - left_of(right.1, right.2, h, x);
                let first = left.1.min(left.2).floor().max(0.0) as u32;
                let last = (right.1.max(right.2).ceil() as u32).min(width);
                for column in first..last {
                    let x = f64::from(column);
                    area[row * width as usize + column as usize] += within(x + 1.0) - within(x);
                }
            }
        }
        area
    }

    /// The subcells of a supersampled job that edges of two different
    /// contours, or two edges of one contour that do not meet end to end,
    /// both cross, counted per pixel: where accumulation may count area
    /// twice. Each edge's subcells are found by sampling it every 1/32 of a
    /// subcell. O(s × l + c²) for s lines of l subcells and c crossings.
    pub fn doubled(contours: &[Vec<Line>], width: u32, height: u32) -> Vec<u32> {
        use std::collections::HashMap;
        let mut crossed: HashMap<(i32, i32), Vec<(usize, usize)>> = HashMap::new();
        for (contour, lines) in contours.iter().enumerate() {
            for (index, line) in lines.iter().enumerate() {
                let length = (line.x1 - line.x0).abs().max((line.y1 - line.y0).abs());
                let steps = (length / 8).max(1);
                let mut seen = Vec::new();
                for step in 0..=steps {
                    let t = f64::from(step) / f64::from(steps);
                    let x = f64::from(line.x0) + t * f64::from(line.x1 - line.x0);
                    let y = f64::from(line.y0) + t * f64::from(line.y1 - line.y0);
                    // The subcells this point touches, on boundaries both.
                    for cx in [(x / 256.0).floor(), ((x - 1e-9) / 256.0).floor()] {
                        for cy in [(y / 256.0).floor(), ((y - 1e-9) / 256.0).floor()] {
                            let cell = (cx as i32, cy as i32);
                            if !seen.contains(&cell) {
                                seen.push(cell);
                            }
                        }
                    }
                }
                for cell in seen {
                    crossed.entry(cell).or_default().push((contour, index));
                }
            }
        }
        let mut count = vec![0; width as usize * height as usize];
        for ((cx, cy), edges) in crossed {
            let meet = |a: (usize, usize), b: (usize, usize)| {
                let n = contours[a.0].len();
                a.0 == b.0 && (a.1 == b.1 || (a.1 + 1) % n == b.1 || (b.1 + 1) % n == a.1)
            };
            let twice = edges
                .iter()
                .enumerate()
                .any(|(i, &a)| edges[i + 1..].iter().any(|&b| !meet(a, b)));
            let (px, py) = (cx.div_euclid(4), cy.div_euclid(4));
            if twice && (0..width as i32).contains(&px) && (0..height as i32).contains(&py) {
                count[(py as u32 * width + px as u32) as usize] += 1;
            }
        }
        count
    }

    /// A closed polygon of `n` points around (`cx`, `cy`) at `radius`,
    /// clockwise in y-down coordinates when `clockwise`, in raster units
    /// rounded to nearest, scaled by `factor`. O(n).
    pub fn circle(
        cx: f64,
        cy: f64,
        radius: f64,
        n: u32,
        clockwise: bool,
        factor: i32,
    ) -> Vec<Line> {
        let point = |i: u32| {
            let angle = std::f64::consts::TAU * f64::from(i) / f64::from(n);
            let angle = if clockwise { angle } else { -angle };
            [
                ((cx + radius * angle.cos()) * 256.0).round() as i32 * factor,
                ((cy + radius * angle.sin()) * 256.0).round() as i32 * factor,
            ]
        };
        polygon(&(0..n).map(point).collect::<Vec<_>>())
    }

    /// The closed polygon of `points`. O(n).
    pub fn polygon(points: &[[i32; 2]]) -> Vec<Line> {
        let mut lines = Vec::new();
        for (index, &point) in points.iter().enumerate() {
            push_line(&mut lines, point, points[(index + 1) % points.len()]);
        }
        lines
    }

    /// A bowl: the lower half of a ring around (`cx`, `cy`) from radius
    /// `inner` to `outer`, closed across its top, in raster units scaled
    /// by `factor`. O(n).
    pub fn bowl(cx: f64, cy: f64, inner: f64, outer: f64, n: u32, factor: i32) -> Vec<Line> {
        let at = |radius: f64, i: u32| {
            let angle = std::f64::consts::PI * f64::from(i) / f64::from(n);
            [
                ((cx + radius * angle.cos()) * 256.0).round() as i32 * factor,
                ((cy + radius * angle.sin()) * 256.0).round() as i32 * factor,
            ]
        };
        let mut points: Vec<[i32; 2]> = (0..=n).map(|i| at(outer, i)).collect();
        points.extend((0..=n).rev().map(|i| at(inner, i)));
        polygon(&points)
    }

    /// A five-pointed star drawn in one stroke, whose edges cross, around
    /// (`cx`, `cy`). O(1).
    pub fn star(cx: f64, cy: f64, radius: f64, factor: i32) -> Vec<Line> {
        let points: Vec<[i32; 2]> = (0..5)
            .map(|i| {
                let angle =
                    std::f64::consts::TAU * f64::from(i * 2) / 5.0 - std::f64::consts::FRAC_PI_2;
                [
                    ((cx + radius * angle.cos()) * 256.0).round() as i32 * factor,
                    ((cy + radius * angle.sin()) * 256.0).round() as i32 * factor,
                ]
            })
            .collect();
        polygon(&points)
    }

    /// Checks `contours`, as one unflagged or flagged job, against the
    /// exact area: within 1/255 per pixel, plus 1/16 for each subcell
    /// where a flagged job may count area twice. O(s² + c + p).
    fn check(contours: &[Vec<Line>], width: u32, height: u32, rule: FillRule, supersample: bool) {
        let lines: Vec<Line> = contours.concat();
        let coverage = rasterize(width, height, rule, supersample, &lines);
        let factor = if supersample { SUPERSAMPLE } else { 1 };
        let exact = exact(&lines, width, height, rule, factor);
        let doubled = if supersample {
            doubled(contours, width, height)
        } else {
            vec![0; exact.len()]
        };
        for (index, (&byte, &area)) in coverage.iter().zip(&exact).enumerate() {
            let allowed = 1.0 + 255.0 / 16.0 * f64::from(doubled[index]);
            let error = (f64::from(byte) - 255.0 * area).abs();
            assert!(
                error <= allowed + 1e-9,
                "{rule:?}, pixel ({}, {}): {byte} against exact {:.3}",
                index as u32 % width,
                index as u32 / width,
                255.0 * area
            );
        }
    }

    #[test]
    fn ends_a_steep_walk_past_its_extent() {
        // A line of 2³⁰ units, which `push_line` would split, higher than
        // wide, through 4 rows: `steep` returns early past `MAX_EXTENT`,
        // adding nothing.
        let line = Line {
            x0: 0,
            y0: -(1 << 29),
            x1: 1001,
            y1: 1 << 29,
        };
        let walk = Walk::new(&line, [0, 0], 4).expect("the line crosses the rows");
        let mut cells = vec![0; 64 * 4];
        accumulate(&walk, 64, &mut cells);
        assert!(cells.iter().all(|&cell| cell == 0));
    }

    #[test]
    fn starts_from_cleared_cells_after_a_job_that_stopped() {
        let lines = circle(8.0, 8.0, 6.0, 24, true, 1);
        let fill = |cpu: &mut CpuRasterizer, out: &mut [u8]| {
            cpu.fill(16, 16, FillRule::NonZero, false, 0, &lines, [0, 0], out, 16);
        };
        // A coverage buffer too short for the job stops it after its
        // accumulation, its cells not cleared by a resolve.
        let mut cpu = CpuRasterizer::default();
        let stopped = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            fill(&mut cpu, &mut [0; 10]);
        }));
        assert!(stopped.is_err());
        let (mut got, mut expected) = (vec![0; 256], vec![0; 256]);
        fill(&mut cpu, &mut got);
        fill(&mut CpuRasterizer::default(), &mut expected);
        assert_eq!(got, expected);
    }

    #[test]
    fn ends_a_shallow_walk_past_its_extent() {
        // A line of 2²⁴ units, which `push_line` would split, wider than
        // high, through 4 rows: its rows' 256 dy wraps 32 bits, and it ends
        // at once, adding nothing.
        let line = Line {
            x0: 0,
            y0: -(1 << 23),
            x1: (1 << 24) + 4096,
            y1: 1 << 23,
        };
        let walk = Walk::new(&line, [0, 0], 4).expect("the line crosses the rows");
        let mut cells = vec![0; 64 * 4];
        accumulate(&walk, 64, &mut cells);
        assert!(cells.iter().all(|&cell| cell == 0));
    }

    #[test]
    fn accumulates_exact_area_within_a_step_of_a_shallow_line() {
        // From (0, 0) to (3, 1) px and back down the right side: the first
        // pixel holds a triangle of 1/6 px², the second 1/2, the third 5/6.
        let lines = polygon(&[[0, 0], [768, 256], [768, 0]]);
        let coverage = rasterize(3, 1, FillRule::NonZero, false, &lines);
        assert_eq!(coverage, [43, 128, 213]);
    }

    #[test]
    fn matches_the_exact_area_of_circles_rings_and_bowls() {
        for rule in [FillRule::NonZero, FillRule::EvenOdd] {
            for (radius, n) in [(0.7, 8), (3.3, 24), (20.4, 90), (29.9, 160)] {
                check(
                    &[circle(32.25, 31.7, radius, n, true, 1)],
                    64,
                    64,
                    rule,
                    false,
                );
            }
            // A ring: the inner contour runs the other way.
            let ring = [
                circle(40.0, 36.3, 30.0, 120, true, 1),
                circle(40.0, 36.3, 22.5, 90, false, 1),
            ];
            check(&ring, 80, 72, rule, false);
            // A ring thinner than a pixel.
            let thin = [
                circle(20.0, 20.0, 15.4, 64, true, 1),
                circle(20.0, 20.0, 15.0, 64, false, 1),
            ];
            check(&thin, 40, 40, rule, false);
            check(&[bowl(30.0, 10.0, 12.0, 25.5, 48, 1)], 60, 40, rule, false);
        }
    }

    #[test]
    fn supersamples_crossing_contours_within_the_doubled_subcells() {
        for rule in [FillRule::NonZero, FillRule::EvenOdd] {
            check(&[star(24.0, 24.5, 22.0, 4)], 48, 48, rule, true);
            // Two overlapping circles running the same way: winding 2 where
            // they meet.
            let pair = [
                circle(18.0, 20.0, 14.0, 64, true, 4),
                circle(30.0, 20.3, 14.0, 64, true, 4),
            ];
            check(&pair, 48, 40, rule, true);
            // Supersampling keeps a shape without overlaps exact.
            check(&[circle(16.5, 16.0, 12.2, 48, true, 4)], 32, 32, rule, true);
        }
    }

    /// A job's lines left of its raster carry their whole cover into its
    /// first column and those right of it add nothing, so its coverage is
    /// the exact area of its lines on the plane, single-sampled and
    /// supersampled.
    #[test]
    fn fills_lines_past_either_side_of_the_raster_as_on_the_plane() {
        for rule in [FillRule::NonZero, FillRule::EvenOdd] {
            for factor in [1, 4] {
                let at =
                    |x: f64, y: f64| [(x * 256.0) as i32 * factor, (y * 256.0) as i32 * factor];
                // Past every side, and wholly left of the raster in its
                // middle rows.
                let past = polygon(&[
                    at(-30.6, 4.2),
                    at(18.3, -5.1),
                    at(52.7, 12.4),
                    at(14.1, 33.8),
                    at(-9.4, 21.5),
                    at(-2.2, 16.0),
                    at(-20.8, 11.3),
                ]);
                // A ring whose left side lies past the raster.
                let ring = [
                    circle(2.5, 15.3, 12.0, 60, true, factor),
                    circle(2.5, 15.3, 7.25, 40, false, factor),
                ];
                for contours in [vec![past], ring.to_vec()] {
                    check(&contours, 40, 30, rule, factor == 4);
                }
            }
        }
    }

    #[test]
    fn folds_windings_by_the_fill_rule() {
        // A square inside a square, both clockwise: winding 2 inside.
        let outer = polygon(&[[0, 0], [8 * 256, 0], [8 * 256, 8 * 256], [0, 8 * 256]]);
        let inner = polygon(&[
            [2 * 256, 2 * 256],
            [6 * 256, 2 * 256],
            [6 * 256, 6 * 256],
            [2 * 256, 6 * 256],
        ]);
        let lines = [outer, inner].concat();
        let nonzero = rasterize(8, 8, FillRule::NonZero, false, &lines);
        let evenodd = rasterize(8, 8, FillRule::EvenOdd, false, &lines);
        assert_eq!(nonzero[4 * 8 + 4], 255);
        assert_eq!(evenodd[4 * 8 + 4], 0);
        assert_eq!(evenodd[8], 255);
        assert_eq!(fill(3 * FULL / 2, FillRule::EvenOdd), FULL / 2);
        assert_eq!(fill(-3 * FULL, FillRule::EvenOdd), FULL);
        assert_eq!(fill(-3 * FULL, FillRule::NonZero), FULL);
    }

    #[test]
    fn fills_a_winding_whose_sum_wraps() {
        // 32.768 squares, of which the left halves lie inside the raster
        // and then past its left side: their sum is 2³¹ or −2³¹.
        for left in [256, -256] {
            let mut corners = [[left, 0], [768, 0], [768, 256], [left, 256]];
            for _ in 0..2 {
                let lines = polygon(&corners).repeat(1 << 15);
                let nonzero = rasterize(4, 1, FillRule::NonZero, false, &lines);
                let outside = if left > 0 { 0 } else { 255 };
                assert_eq!(nonzero, [outside, 255, 255, 0]);
                let evenodd = rasterize(4, 1, FillRule::EvenOdd, false, &lines);
                assert_eq!(evenodd, [0; 4]);
                corners.reverse();
            }
        }
        for sum in [i32::MIN, i32::MIN + 1, i32::MAX] {
            assert_eq!(fill(sum, FillRule::NonZero), FULL);
        }
    }

    #[test]
    fn keeps_products_within_32_bits_at_the_coordinate_extremes() {
        // A supersampled 256 px entry crossed corner to corner by lines as
        // long as a line may be, shallow and steep, both ways; overflow
        // panics in a debug build.
        let side = 256 * 4 * 256;
        let lines = [
            Line {
                x0: 0,
                y0: 1,
                x1: side,
                y1: side - 1,
            },
            Line {
                x0: side,
                y0: side - 1,
                x1: side - 3,
                y1: 0,
            },
            Line {
                x0: side - 3,
                y0: 0,
                x1: 0,
                y1: 1,
            },
        ];
        for line in &lines {
            assert!(
                (line.x1 - line.x0).abs() <= MAX_EXTENT && (line.y1 - line.y0).abs() <= MAX_EXTENT
            );
        }
        let coverage = rasterize(256, 256, FillRule::NonZero, true, &lines);
        let exact = exact(&lines, 256, 256, FillRule::NonZero, 4);
        for (&byte, &area) in coverage.iter().zip(&exact) {
            assert!((f64::from(byte) - 255.0 * area).abs() <= 1.0);
        }
    }

    #[test]
    fn splits_long_lines_into_pieces_within_the_extent() {
        let mut lines = Vec::new();
        push_line(&mut lines, [0, 0], [3 * MAX_EXTENT + 7, -5]);
        assert_eq!(lines.len(), 4);
        assert_eq!(
            (lines[0].x0, lines[3].x1, lines[3].y1),
            (0, 3 * MAX_EXTENT + 7, -5)
        );
        for pair in lines.windows(2) {
            assert_eq!((pair[0].x1, pair[0].y1), (pair[1].x0, pair[1].y0));
        }
        assert!(
            lines
                .iter()
                .all(|line| (line.x1 - line.x0).abs() <= MAX_EXTENT)
        );
        // A line whose ends differ by more than 2³¹ units, taken exactly:
        // 2¹⁴ pieces from end to end.
        lines.clear();
        let (a, b) = ([i32::MIN + 5, 0], [i32::MAX - 5, 3]);
        push_line(&mut lines, a, b);
        assert_eq!(lines.len(), 1 << 14);
        assert_eq!((lines[0].x0, lines[0].y0), (a[0], a[1]));
        let last = lines[lines.len() - 1];
        assert_eq!((last.x1, last.y1), (b[0], b[1]));
        for pair in lines.windows(2) {
            assert_eq!((pair[0].x1, pair[0].y1), (pair[1].x0, pair[1].y0));
        }
        assert!(lines.iter().all(|line| {
            let dx = i64::from(line.x1) - i64::from(line.x0);
            (0..=i64::from(MAX_EXTENT)).contains(&dx)
        }));
    }

    #[test]
    fn starts_a_walk_inside_its_rows_at_the_exact_crossing() {
        // From (0, −2) px to (3, 4) px, walked from row 0: x there is 1 px.
        let line = Line {
            x0: 0,
            y0: -512,
            x1: 768,
            y1: 1024,
        };
        let walk = Walk::new(&line, [0, 0], 2).unwrap();
        assert_eq!(
            (walk.start_y, walk.start_x, walk.start_r, walk.end_y),
            (0, 256, 0, 512)
        );
        // Upward, and moved: the same line from the other end.
        let up = Line {
            x0: 768,
            y0: 1024 + 100,
            x1: 0,
            y1: -512 + 100,
        };
        let walk = Walk::new(&up, [0, 100], 2).unwrap();
        assert_eq!((walk.tag, walk.start_x), (Walk::UP, 256));
        assert_eq!(walk.words()[8], 1 << 31);
        assert!(
            Walk::new(
                &Line {
                    x0: 0,
                    y0: 5,
                    x1: 9,
                    y1: 5
                },
                [0, 0],
                2
            )
            .is_none()
        );
        assert!(
            Walk::new(
                &Line {
                    x0: 0,
                    y0: 600,
                    x1: 9,
                    y1: 900
                },
                [0, 0],
                2
            )
            .is_none()
        );
    }

    #[test]
    fn splits_a_batch_into_sequences_within_the_scratch() {
        let mut batch = RasterBatch::default();
        let square = polygon(&[[0, 0], [1024, 0], [1024, 1024], [0, 1024]]);
        // A supersampled 256 px job takes 4 MiB of cells and 64 KiB of
        // coverage: three fit one sequence, the fourth starts another.
        for _ in 0..4 {
            batch.push(256, 256, FillRule::NonZero, true, 0, &square, [0, 0]);
        }
        assert_eq!(batch.sequences.len(), 2);
        assert_eq!(batch.sequences[0].jobs, 0..3);
        assert_eq!(batch.jobs[3].cells, 0);
        assert_eq!(batch.jobs[2].cells, 2 * 1024 * 1024);
        assert_eq!(batch.jobs[1].coverage, 64 * 256);
        assert_eq!(batch.sequences[0].rows, 0..768);
        assert_eq!(batch.sequences[1].rows, 768..1024);
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "reaches past its job's 16 rows")]
    fn refuses_walks_past_their_jobs_rows() {
        // A supersampled strip's walk, 64 rows high, pushed single-sampled.
        let line = Line {
            x0: 0,
            y0: 0,
            x1: 300,
            y1: 64 * 256,
        };
        let walk = Walk::new(&line, [0, 0], 64).unwrap();
        RasterBatch::default().push_walks(16, 16, FillRule::NonZero, false, 0, &[walk]);
    }

    #[test]
    fn rounds_a_path_to_whole_pixels_at_its_scale() {
        let path = Path::new(&[vec![[1.3, 2.0], [10.0, 2.0], [10.0, 7.9]]], false);
        let raster = path.raster(2.0);
        assert_eq!(
            raster,
            Raster {
                x: 2,
                y: 4,
                width: 18,
                height: 12
            }
        );
        let mut lines = Vec::new();
        assert!(path.lines(2.0, 16.0, false, &mut lines, &mut Tiling::default()));
        assert_eq!(lines.len(), 3);
        // 1,3 path units at 2 is 2,6 px, 0,6 px past the corner: 154 units.
        assert_eq!((lines[0].x0, lines[0].y0), (154, 0));
        assert_eq!(
            (lines[1].x1, lines[1].y1),
            (18 * 256, (15.8f32 * 256.0).round() as i32 - 4 * 256)
        );
        let same = Path::new(&[vec![[1.3, 2.0], [10.0, 2.0], [10.0, 7.9]]], false);
        assert_eq!(path, same);
        assert_eq!(path.hash(), same.hash());
        assert_ne!(
            path,
            Path::new(&[vec![[1.3, 2.0], [10.0, 2.0], [10.0, 7.9]]], true)
        );
    }

    #[test]
    fn rounds_a_path_past_the_least_raster_unit_to_no_pixels() {
        // Raster units reach −2³¹, 8.388.608 pixels left of the origin,
        // where points farther left lie too.
        for right in [-8_388_608.0, -8_900_000.0] {
            let path = Path::new(&[vec![[-9e6, 0.0], [right, 0.0], [right, 10.0]]], false);
            let raster = path.raster(1.0);
            assert_eq!((raster.x, raster.width, raster.height), (-8_388_608, 0, 10));
            let mut lines = Vec::new();
            assert!(path.lines(1.0, 16.0, false, &mut lines, &mut Tiling::default()));
        }
    }

    #[test]
    fn takes_a_nan_coordinate_of_a_path_as_0() {
        for (x, supersample) in [(3e6, true), (-9e6, false)] {
            let path =
                |last: f32| Path::new(&[vec![[x, 0.0], [x + 10.0, 0.0], [last, 10.0]]], false);
            assert_eq!(path(f32::NAN), path(0.0));
            // The path spans more pixels than a raster may.
            let mut lines = Vec::new();
            let tiling = &mut Tiling::default();
            assert!(!path(f32::NAN).lines(1.0, 16.0, supersample, &mut lines, tiling));
        }
    }

    #[test]
    fn counts_the_cells_a_line_may_cross_and_a_job_resolves() {
        // 300 units across, two column boundaries at most, and 1.000 down,
        // four rows spanned and one more.
        let line = Line {
            x0: 0,
            y0: 0,
            x1: 300,
            y1: -1000,
        };
        assert_eq!(line_work(&line), CROSSING * (1 + 2 + 4));
        let point = Line {
            x0: 10,
            y0: 5,
            x1: 10,
            y1: 5,
        };
        assert_eq!(line_work(&point), CROSSING);
        assert_eq!(resolve_work(10, 20, false), 200);
        assert_eq!(resolve_work(10, 20, true), 3200);
    }

    #[test]
    fn scales_the_work_limit_with_the_size() {
        assert_eq!(max_work(16.0), (1 << 20) + (1 << 17) * 16 + 16 * 256);
        assert_eq!(max_work(4096.0), 806_354_944);
        assert_eq!(max_work(15.5), max_work(16.0));
        assert_eq!(max_work(-16.0), max_work(16.0));
        for nothing in [0.0, -0.0, f32::NAN] {
            assert_eq!(max_work(nothing), 1 << 20);
        }
        for past in [4096.5, 1e6, 1e30, f32::INFINITY] {
            assert_eq!(max_work(past), 806_354_944);
        }
    }

    #[test]
    fn refuses_a_path_whose_fill_passes_its_size_limit() {
        // A zigzag of 200.000 lines in a 16 px square, supersampled: each
        // line crosses 64 raster rows and mostly no column boundary, 520
        // units, 1,04 × 10⁸ in all, more than 8 times the limit of a path
        // drawn at 16 px.
        let zigzag = |n: usize| {
            let points: Vec<[f32; 2]> = (0..n)
                .map(|i| {
                    [
                        i as f32 * 16.0 / n as f32,
                        if i % 2 == 0 { 0.0 } else { 16.0 },
                    ]
                })
                .collect();
            Path::new(&[points], true)
        };
        let limit = PATH_WORK * max_work(16.0);
        assert!(200_000 * CROSSING * 65 > 8 * limit);
        let sentinel = Line {
            x0: 1,
            y0: 2,
            x1: 3,
            y1: 4,
        };
        let mut lines = vec![sentinel];
        let mut tiling = Tiling::default();
        let path = zigzag(200_000);
        assert_eq!(path.raster(1.0).width, 16);
        assert!(!path.lines(1.0, 16.0, true, &mut lines, &mut tiling));
        // It left the lines as they were, having stopped once they passed
        // the limit, at about 24.000 of the 200.000.
        assert_eq!(lines, [sentinel]);
        assert!(lines.capacity() < 50_000, "{}", lines.capacity());
        // 4.000 of them fill, and the raster fits an atlas entry.
        assert!(zigzag(4000).lines(1.0, 16.0, true, &mut lines, &mut tiling));
        assert!(lines.len() > 4000);
        assert!(tiling.strips.is_empty());
        // All of them fill a path drawn at 1.024 px, whose limit is larger.
        lines.clear();
        assert!(path.lines(1.0, 1024.0, true, &mut lines, &mut tiling));
        assert!(lines.len() >= 200_000);
    }

    #[test]
    fn leaves_a_large_path_its_strips_and_refuses_one_past_the_raster_side() {
        let square = Path::new(
            &[vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]],
            true,
        );
        let (mut lines, mut tiling) = (Vec::new(), Tiling::default());
        // At 2¹⁵ px its strips are left for the strip path: the top row of
        // 2.048 tiles and both sides, the bottom edge lying on the raster's
        // edge and touching none.
        let side = (1 << 15) as f32;
        assert!(square.lines(side, side, true, &mut lines, &mut tiling));
        let tiles: u32 = tiling.strips.iter().map(|strip| strip.tiles).sum();
        assert_eq!(tiles, 2048 + 2 * 2047);
        // Past 2²⁰ px a side it draws nothing.
        lines.clear();
        let side = (1 << 21) as f32;
        assert!(!square.lines(side, side, true, &mut lines, &mut tiling));
        assert!(lines.is_empty() && tiling.strips.is_empty());
    }

    #[test]
    fn refuses_a_path_whose_strips_pass_its_size_limit() {
        // 64 × 64 one-pixel squares a tile apart, supersampled, 1.009 px a
        // side: their walks take little, but each square's tile holds an
        // edge, 4.096 tiles of 4.096 cells, past the limit of a path drawn
        // at 16 px and within that of one drawn at 64.
        let squares: Vec<Vec<[f32; 2]>> = (0..64 * 64)
            .map(|i| {
                let [x, y] = [(i % 64) as f32 * 16.0, (i / 64) as f32 * 16.0];
                vec![[x, y], [x + 1.0, y], [x + 1.0, y + 1.0], [x, y + 1.0]]
            })
            .collect();
        let path = Path::new(&squares, true);
        let (mut lines, mut tiling) = (Vec::new(), Tiling::default());
        assert!(path.lines(1.0, 64.0, true, &mut lines, &mut tiling));
        let walked: u64 = lines.iter().map(line_work).sum();
        let raster = path.raster(1.0);
        assert_eq!((raster.width, raster.height), (1009, 1009));
        let filled = crate::strips::fill_work(
            &lines,
            raster.width,
            raster.height,
            true,
            FillRule::NonZero,
            &mut Tiling::default(),
        );
        let limit = PATH_WORK * max_work(16.0);
        assert!(
            walked < limit / 16 && walked + filled > limit,
            "{walked} {filled}"
        );
        assert!(!tiling.strips.is_empty());
        // At 16 px the strips are built, counted, and dropped.
        let sentinel = lines[0];
        lines.truncate(1);
        assert!(!path.lines(1.0, 16.0, true, &mut lines, &mut tiling));
        assert_eq!(lines, [sentinel]);
        assert!(tiling.strips.is_empty() && tiling.walks.capacity() == 0);
    }
}
