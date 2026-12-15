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
//! crossing stays exact, a grid position plus a remainder over the extent.
//! A cell's area adds the remainders' shares, cover × remainder ÷ extent,
//! each rounded to nearest, so it is off by under 0,7 of a 16.16 step;
//! its full cover is the difference of the crossings' covers, each rounded
//! once, so covers sum exactly over a row and the winding beyond a line
//! is a whole number. Lines are split so neither extent passes
//! [`MAX_EXTENT`], which keeps every product below 2³¹.
//!
//! Resolution takes each row's prefix sum from the winding left of the
//! job, folds it by the fill rule, and scales it to 8 bits, averaging each
//! 4 × 4 block of a supersampled job first.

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
/// just within the limit takes about 4 × 10⁷ instructions to draw, and the
/// count of one past it stops at the line that passes it, before any job
/// runs. O(1).
pub fn max_work(size: f32) -> u64 {
    let s = work_size(size);
    (1 << 20) + (1 << 17) * s + 16 * s * s
}

/// How many times [`max_work`] of the size it draws at a path's fill may
/// take: a stroke's outline has several times the lines of the path it
/// strokes, and the heaviest stroke of a real glyph's outline, 1/25 em
/// wide with round joins, takes 1.297.992 at 8 px per em (Noto Color
/// Emoji's glyph 25574) and 590.094.752 at 4.096 (color-fonts' noto_flags
/// flag, glyph 1042), margins of 6,5 and 5,5, and more at the sizes
/// between.
pub const PATH_WORK: u64 = 4;

/// What each cell a line's walk crosses counts beside each cell a job
/// resolves: walking a cell retires about 80 to 100 instructions, fewer
/// along longer walks, resolving one 14 (supersampled) to 33 in the scalar
/// reference and 2 to 15 through the [SIMD kernels](crate::simd).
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

/// A line from (`x0`, `y0`) to (`x1`, `y1`) in raster units.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
    /// first; `overlap` sets the overlap flag. O(p) for p points.
    pub fn new(contours: &[Vec<[f32; 2]>], overlap: bool) -> Path {
        let mut points = Vec::with_capacity(contours.iter().map(Vec::len).sum());
        let mut ends = Vec::with_capacity(contours.len());
        for contour in contours {
            points.extend_from_slice(contour);
            ends.push(points.len());
        }
        Path::from_contours(points, ends, overlap)
    }

    /// [`Path::new`] of the contours of `points` ending at each of `ends`
    /// in turn. O(p) for p points.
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
        let high = |value: f32| -(-unit(value, scale)).div_euclid(UNIT);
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
    // each followed by their cells and longest extent, so lines past the
    // limit stop within a block of it.
    const BLOCK: usize = 256;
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
        let mut line = |to: [i32; 2]| {
            let line = Line {
                x0: from[0],
                y0: from[1],
                x1: to[0],
                y1: to[1],
            };
            from = to;
            line
        };
        for chunk in rest.chunks(BLOCK) {
            let block = out.len();
            out.extend(chunk.iter().map(|&point| line(at(point))));
            (cells, extent) = out[block..].iter().fold((cells, extent), measure);
            if past(cells, extent, out.len() - first) {
                out.truncate(first);
                return split_lines(points, ends, at, out, limit);
            }
        }
        let closing = line(head);
        (cells, extent) = measure((cells, extent), &closing);
        out.push(closing);
        if past(cells, extent, out.len() - first) {
            out.truncate(first);
            return split_lines(points, ends, at, out, limit);
        }
    }
    Some(CROSSING * ((out.len() - first) as u64 + cells))
}

/// [`closed_lines`] of polygons with a line to split or past the limit.
/// O(p + min(n, limit)) for p points and n lines, twice where a line
/// needs a split.
#[cold]
#[inline(never)]
fn split_lines<P: Copy>(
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
/// (`xa`, `ya`) toward its bottom (`xb`, `yb`), `ya` < `yb`, adding `dir`
/// times its area, from `start_y`, where its x is `start_x` + `start_r` /
/// (`yb` − `ya`), to `end_y`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Walk {
    pub xa: i32,
    pub ya: i32,
    pub xb: i32,
    pub yb: i32,
    pub start_y: i32,
    pub start_x: i32,
    pub start_r: i32,
    pub end_y: i32,
    /// 1 for a line that runs down, −1 for one that runs up.
    pub dir: i32,
}

/// The words of a walk the kernels read.
pub const WALK_WORDS: usize = 9;

impl Walk {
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
            return (ya < yb).then_some(Walk {
                xa,
                ya,
                xb,
                yb,
                start_y: ya,
                start_x: xa,
                start_r: 0,
                end_y: yb,
                dir: if up { -1 } else { 1 },
            });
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
            dir: if up { -1 } else { 1 },
        })
    }

    /// The words the kernels read for it as a walk of job `job`: the
    /// coordinates, then the job, with bit 31 set for a line that runs up.
    /// O(1).
    pub fn words(&self, job: u32) -> [u32; WALK_WORDS] {
        let up = if self.dir < 0 { 1 << 31 } else { 0 };
        [
            self.xa as u32,
            self.ya as u32,
            self.xb as u32,
            self.yb as u32,
            self.start_y as u32,
            self.start_x as u32,
            self.start_r as u32,
            self.end_y as u32,
            job | up,
        ]
    }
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
/// cell right of its last column adds nothing. O(c) for c cells crossed.
#[inline(always)]
pub fn accumulate(walk: &Walk, stride: i32, cells: &mut [i32]) {
    let dy = walk.yb - walk.ya;
    let Some(dy) = NonZeroU32::new(dy.max(0) as u32) else {
        return;
    };
    let dx = walk.xb - walk.xa;
    let row = Row {
        stride,
        columns: stride.max(0),
        inner: (stride.max(1) - 1) as u32,
    };
    match (dx, walk.dir > 0) {
        (0, down) if walk.start_r == 0 => match down {
            true => vertical::<true>(walk, row, cells),
            false => vertical::<false>(walk, row, cells),
        },
        (..0, true) => sloped::<false, true>(walk, dx, dy, row, cells),
        (..0, false) => sloped::<false, false>(walk, dx, dy, row, cells),
        (_, true) => sloped::<true, true>(walk, dx, dy, row, cells),
        (_, false) => sloped::<true, false>(walk, dx, dy, row, cells),
    }
}

/// A job's rows of cells: `stride` apart, `columns` of them in the job,
/// all but the last `inner`.
#[derive(Clone, Copy)]
struct Row {
    stride: i32,
    columns: i32,
    inner: u32,
}

impl Row {
    /// Adds `area` to column `col` of the row starting at cell `at` and
    /// `rest` to the column after it, or subtracts them for a walk that
    /// runs up, each as [`Row::add`] adds it. O(1).
    #[inline(always)]
    fn pair<const DOWN: bool>(self, cells: &mut [i32], at: i32, col: i32, area: i32, rest: i32) {
        let (area, rest) = if DOWN { (area, rest) } else { (-area, -rest) };
        if (col as u32) < self.inner {
            let first = (at + col) as u32 as usize;
            let pair = &mut cells[first..first + 2];
            pair[0] += area;
            pair[1] += rest;
        } else {
            self.add(cells, at, col, area);
            self.add(cells, at, col + 1, rest);
        }
    }

    /// Adds `value` to column `col` of the row starting at cell `at`, to
    /// its first column when `col` lies left of the job, and nowhere when
    /// it lies right of it. O(1).
    #[inline(always)]
    fn add(self, cells: &mut [i32], at: i32, col: i32, value: i32) {
        let col = col.max(0);
        if col < self.columns {
            cells[(at + col) as usize] += value;
        }
    }
}

/// ⌊`n` / `d`⌋ and the remainder for `n` ≥ 0 and `d` within `i32`. O(1).
#[inline(always)]
fn div(n: i32, d: NonZeroU32) -> (i32, i32) {
    let n = n as u32;
    ((n / d) as i32, (n % d) as i32)
}

/// `n` / `d` rounded to nearest, halves up, for `n` ≥ 0. O(1).
#[inline(always)]
fn round_up(n: i32, d: NonZeroU32) -> i32 {
    let (q, r) = div(n, d);
    q + i32::from(r >= d.get() as i32 - r)
}

/// −`m` / `d` rounded to nearest, halves up, for `m` ≥ 0: −⌊m / d⌋, less
/// one when the remainder is more than half of `d`. O(1).
#[inline(always)]
fn round_negative(m: i32, d: NonZeroU32) -> i32 {
    let (q, r) = div(m, d);
    -q - i32::from(r > d.get() as i32 - r)
}

/// [`accumulate`] of a vertical walk from a whole raster unit, `DOWN` when
/// it runs down: each row's piece adds its rise times the distance to the
/// right edge, exactly. O(r) for r rows.
#[inline(never)]
fn vertical<const DOWN: bool>(walk: &Walk, row: Row, cells: &mut [i32]) {
    let (end, x, mut y) = (walk.end_y, walk.start_x, walk.start_y);
    let col = x >> 8;
    let width = UNIT * (col + 1) - x;
    let mut bottom = ((y >> 8) + 1) * UNIT;
    let mut at = (y >> 8) * row.stride;
    loop {
        let row_y = bottom.min(end);
        let rise = row_y - y;
        row.pair::<DOWN>(cells, at, col, rise * width, rise * (UNIT - width));
        if row_y >= end {
            return;
        }
        (y, bottom, at) = (row_y, bottom + UNIT, at + row.stride);
    }
}

/// [`accumulate`] of any other walk, `RIGHT` when its dx ≥ 0 and `DOWN`
/// when it runs down, row by row from the row's entry, x = `px` + `pr` /
/// dy at y = `py`: a row it leaves at x = `nx` + `nr` / dy without
/// crossing a column boundary takes one piece, and one it crosses a piece
/// from its entry to the first boundary, one a cell wide between each two
/// boundaries, and one from the last boundary to its exit. A walk at most
/// as wide as it is high crosses at most one boundary a row. O(c) for c
/// cells crossed.
#[inline(always)]
fn sloped<const RIGHT: bool, const DOWN: bool>(
    walk: &Walk,
    dx: i32,
    dy: NonZeroU32,
    row: Row,
    cells: &mut [i32],
) {
    let adx = if RIGHT { dx } else { -dx };
    if adx as u32 <= dy.get() {
        steep::<RIGHT, DOWN>(walk, adx, dy, row, cells);
    } else {
        shallow::<RIGHT, DOWN>(walk, adx, dy, row, cells);
    }
}

/// Where `walk`, `RIGHT` when its dx ≥ 0, of |dx| `adx`, leaves the row
/// ending at `row_y` that it entered at x = `px` + `pr` / dy, y = `py`:
/// moved by rise × dx / dy exactly, or its line's end itself. O(1).
#[inline(always)]
fn exit<const RIGHT: bool>(
    walk: &Walk,
    adx: i32,
    dy: NonZeroU32,
    (px, pr, py): (i32, i32, i32),
    row_y: i32,
) -> (i32, i32) {
    if row_y == walk.yb {
        return (walk.xb, 0);
    }
    let dyi = dy.get() as i32;
    let (q, r) = div((row_y - py) * adx, dy);
    if RIGHT {
        let r = pr + r;
        if r >= dyi {
            (px + q + 1, r - dyi)
        } else {
            (px + q, r)
        }
    } else if pr >= r {
        // x − ⌈rise |dx| / dy⌉, the remainder borrowed from.
        (px - q, pr - r)
    } else {
        (px - q - 1, pr - r + dyi)
    }
}

/// Whether a walk, `RIGHT` when its dx ≥ 0, leaving its row at x = `nx` +
/// `nr` / dy, crosses the column boundary `bx` first. O(1).
#[inline(always)]
fn crosses<const RIGHT: bool>(nx: i32, nr: i32, bx: i32) -> bool {
    if RIGHT {
        nx > bx || (nx == bx && nr > 0)
    } else {
        nx < bx
    }
}

/// The piece of a row its walk enters at x = `px` + `pr` / dy and leaves
/// at x = `nx` + `nr` / dy without crossing a column boundary, `rise`
/// high, in column `col`: its area, r₂ alone. O(1).
#[inline(always)]
fn uncrossed(
    rise: i32,
    col: i32,
    (px, pr): (i32, i32),
    (nx, nr): (i32, i32),
    dy: NonZeroU32,
) -> i32 {
    let width = 2 * UNIT * (col + 1) - px - nx;
    let rho = pr + nr;
    let r2 = if rho == 0 {
        0
    } else {
        round_up(4 * rise * rho, dy)
    };
    (8 * rise * width - 2 * r2 + 8) >> 4
}

/// [`sloped`] of a walk of |dx| `adx` at most its dy, which crosses at most
/// one column boundary a row: its first row, the whole rows after it, each
/// leaving x a step of ⌊256 |dx| / dy⌋ and the remainder from where it
/// entered, and its last row. O(c) for c cells crossed.
#[inline(never)]
fn steep<const RIGHT: bool, const DOWN: bool>(
    walk: &Walk,
    adx: i32,
    dy: NonZeroU32,
    rows: Row,
    cells: &mut [i32],
) {
    let end = walk.end_y;
    let (px, py) = (walk.start_x, walk.start_y);
    let mut entry = Steep {
        px,
        pr: walk.start_r,
        py,
        col: px >> 8,
        at: (py >> 8) * rows.stride,
    };
    let first = (((py >> 8) + 1) * UNIT).min(end);
    let exit_x = exit::<RIGHT>(walk, adx, dy, (entry.px, entry.pr, entry.py), first);
    entry.row::<RIGHT, DOWN>(first, exit_x, adx, dy, rows, cells);
    if first >= end {
        return;
    }
    // The start of the last row.
    let last = (end - 1) & -UNIT;
    if entry.py < last {
        let dyi = dy.get() as i32;
        let (q, r) = div(UNIT * adx, dy);
        while entry.py < last {
            let exit_x = if RIGHT {
                let r = entry.pr + r;
                if r >= dyi {
                    (entry.px + q + 1, r - dyi)
                } else {
                    (entry.px + q, r)
                }
            } else if entry.pr >= r {
                (entry.px - q, entry.pr - r)
            } else {
                (entry.px - q - 1, entry.pr - r + dyi)
            };
            entry.row::<RIGHT, DOWN>(entry.py + UNIT, exit_x, adx, dy, rows, cells);
        }
    }
    let exit_x = exit::<RIGHT>(walk, adx, dy, (entry.px, entry.pr, entry.py), end);
    entry.row::<RIGHT, DOWN>(end, exit_x, adx, dy, rows, cells);
}

/// Where a steep walk enters its row, x = `px` + `pr` / dy at y = `py`,
/// in column `col` of the row starting at cell `at`.
struct Steep {
    px: i32,
    pr: i32,
    py: i32,
    col: i32,
    at: i32,
}

impl Steep {
    /// Adds the pieces of the row ending at `row_y`, which the walk, of
    /// |dx| `adx`, leaves at x = `nx` + `nr` / dy, crossing at most one
    /// column boundary, at y = cy + cs / |dx| from the row's entry, and
    /// enters the next row there. O(1).
    #[inline(always)]
    fn row<const RIGHT: bool, const DOWN: bool>(
        &mut self,
        row_y: i32,
        (nx, nr): (i32, i32),
        adx: i32,
        dy: NonZeroU32,
        rows: Row,
        cells: &mut [i32],
    ) {
        let Steep {
            px,
            pr,
            py,
            col,
            at,
        } = *self;
        let rise = row_y - py;
        let bx = if RIGHT { (col + 1) * UNIT } else { col * UNIT };
        if !crosses::<RIGHT>(nx, nr, bx) {
            let area = uncrossed(rise, col, (px, pr), (nx, nr), dy);
            rows.pair::<DOWN>(cells, at, col, area, rise * UNIT - area);
        } else if let Some(divisor) = NonZeroU32::new(adx as u32) {
            // The boundary's y from the row's entry, which lies on the walk
            // exactly; its y × 256, ⌊256 cs / |dx|⌉, and its floor, from
            // one quotient and remainder.
            let dyi = dy.get() as i32;
            let num = if RIGHT {
                (bx - px) * dyi - pr
            } else {
                (px - bx) * dyi + pr
            };
            let (rise, cs) = div(num, divisor);
            let cy = py + rise;
            let (q, rem) = div(UNIT * cs, divisor);
            let full = cy * UNIT + q + i32::from(rem >= adx - rem);
            // From the row's entry to the boundary.
            let width = 2 * UNIT * (col + 1) - px - bx;
            let r1 = round_up(4 * cs * width, divisor);
            let (r2, r3) = if pr == 0 {
                (0, 0)
            } else {
                let r2 = round_up(4 * rise * pr, dy);
                (r2, (2 * q * div(UNIT * pr, dy).0 + 16384) >> 15)
            };
            let area = (2 * (4 * rise * width + r1 - r2 - r3) + 8) >> 4;
            rows.pair::<DOWN>(cells, at, col, area, full - py * UNIT - area);
            // From the boundary to the row's exit, ⌊−256 cs / |dx|⌋ there.
            let col = if RIGHT { col + 1 } else { col - 1 };
            let s8 = -q - i32::from(rem > 0);
            let rise = row_y - cy;
            let width = 2 * UNIT * (col + 1) - bx - nx;
            let r1 = round_negative(4 * cs * width, divisor);
            let (r2, r3) = if nr == 0 {
                (0, 0)
            } else {
                let r2 = round_up(4 * rise * nr, dy);
                (r2, (2 * s8 * div(UNIT * nr, dy).0 + 16384) >> 15)
            };
            let area = (2 * (4 * rise * width + r1 - r2 - r3) + 8) >> 4;
            rows.pair::<DOWN>(cells, at, col, area, row_y * UNIT - full - area);
            self.col = col;
        }
        (self.px, self.pr, self.py) = (nx, nr, row_y);
        self.at += rows.stride;
    }
}

/// [`sloped`] of a walk of |dx| `adx` wider than its dy. The y of each
/// boundary it crosses, `cy` + `cs` / |dx|, comes from the row's entry at
/// its first crossing and by a step of ⌊256 dy / |dx|⌋ and the remainder
/// after. O(c) for c cells crossed.
#[inline(never)]
fn shallow<const RIGHT: bool, const DOWN: bool>(
    walk: &Walk,
    adx: i32,
    dy: NonZeroU32,
    row: Row,
    cells: &mut [i32],
) {
    let dyi = dy.get() as i32;
    let end = walk.end_y;
    let (mut px, mut pr, mut py) = (walk.start_x, walk.start_r, walk.start_y);
    let mut col = px >> 8;
    let mut bx = if RIGHT { (col + 1) * UNIT } else { col * UNIT };
    let mut at = (py >> 8) * row.stride;
    let mut row_y = (((py >> 8) + 1) * UNIT).min(end);
    // The y of the last boundary crossed, `cy` + `cs` / |dx|, and the step
    // to the next one with the area of a piece a cell wide: σ = cr, or |dx|
    // less when the crossing's y carries, which takes 1.024 off r₁ exactly
    // and adds as much to 4 dY W, so all such pieces are alike.
    let (mut cy, mut cs) = (0, 0);
    let mut crossed = false;
    let mut step: Option<Between> = None;
    loop {
        let (nx, nr) = exit::<RIGHT>(walk, adx, dy, (px, pr, py), row_y);
        let rise = row_y - py;
        if !crosses::<RIGHT>(nx, nr, bx) {
            let area = uncrossed(rise, col, (px, pr), (nx, nr), dy);
            row.pair::<DOWN>(cells, at, col, area, rise * UNIT - area);
        } else {
            // A walk that crosses a column has a nonzero |dx|.
            let Some(divisor) = NonZeroU32::new(adx as u32) else {
                return;
            };
            if crossed {
                (cy, cs) = Between::of(&mut step, dyi, divisor).next(cy, cs, adx);
            } else {
                // From the row's entry, which lies on the walk exactly.
                let num = if RIGHT {
                    (bx - px) * dyi - pr
                } else {
                    (px - bx) * dyi + pr
                };
                let (q, r) = div(num, divisor);
                (cy, cs) = (py + q, r);
                crossed = true;
            }
            // The crossing's y × 256, ⌊256 cs / |dx|⌉, and its floor, from
            // one quotient and remainder.
            let (mut q, mut rem) = div(UNIT * cs, divisor);
            let mut full = cy * UNIT + q + i32::from(rem >= adx - rem);
            // From the row's entry to the first column boundary.
            let rise = cy - py;
            let width = 2 * UNIT * (col + 1) - px - bx;
            let r1 = round_up(4 * cs * width, divisor);
            let (r2, r3) = if pr == 0 {
                (0, 0)
            } else {
                let r2 = round_up(4 * rise * pr, dy);
                (r2, (2 * q * div(UNIT * pr, dy).0 + 16384) >> 15)
            };
            let area = (2 * (4 * rise * width + r1 - r2 - r3) + 8) >> 4;
            row.pair::<DOWN>(cells, at, col, area, full - py * UNIT - area);
            loop {
                let (from_x, from_y, from_s) = (bx, cy, cs);
                // ⌊−256 cs / |dx|⌋ at the boundary left behind.
                let s8 = -q - i32::from(rem > 0);
                (col, bx) = if RIGHT {
                    (col + 1, bx + UNIT)
                } else {
                    (col - 1, bx - UNIT)
                };
                if !crosses::<RIGHT>(nx, nr, bx) {
                    // From the last column boundary to the row's exit.
                    let rise = row_y - from_y;
                    let width = 2 * UNIT * (col + 1) - from_x - nx;
                    let r1 = round_negative(4 * from_s * width, divisor);
                    let (r2, r3) = if nr == 0 {
                        (0, 0)
                    } else {
                        let r2 = round_up(4 * rise * nr, dy);
                        (r2, (2 * s8 * div(UNIT * nr, dy).0 + 16384) >> 15)
                    };
                    let area = (2 * (4 * rise * width + r1 - r2 - r3) + 8) >> 4;
                    row.pair::<DOWN>(cells, at, col, area, row_y * UNIT - full - area);
                    break;
                }
                // Between column boundaries, a cell wide.
                let between = Between::of(&mut step, dyi, divisor);
                (cy, cs) = between.next(cy, cs, adx);
                let area = between.area;
                (q, rem) = div(UNIT * cs, divisor);
                let next = cy * UNIT + q + i32::from(rem >= adx - rem);
                row.pair::<DOWN>(cells, at, col, area, next - full - area);
                full = next;
            }
        }
        if row_y >= end {
            return;
        }
        (px, pr, py) = (nx, nr, row_y);
        (at, row_y) = (at + row.stride, (row_y + UNIT).min(end));
    }
}

/// The step from one column boundary's crossing to the next, ⌊256 dy /
/// |dx|⌋ and the remainder, and the area of a piece between them.
#[derive(Clone, Copy)]
struct Between {
    cq: i32,
    cr: i32,
    area: i32,
}

impl Between {
    /// The step of a line's `dy` and |dx| `divisor`, kept in `step` from
    /// its first use. O(1).
    #[inline(always)]
    fn of(step: &mut Option<Between>, dy: i32, divisor: NonZeroU32) -> Between {
        *step.get_or_insert_with(|| Between::new(dy, divisor))
    }

    /// The step of a line's `dy` and |dx| `divisor`. O(1).
    #[inline(never)]
    fn new(dy: i32, divisor: NonZeroU32) -> Between {
        let (cq, cr) = div(UNIT * dy, divisor);
        let r1 = round_up(4 * cr * UNIT, divisor);
        Between {
            cq,
            cr,
            area: (2 * (4 * cq * UNIT + r1) + 8) >> 4,
        }
    }

    /// The crossing after `cy` + `cs` / `adx`. O(1).
    #[inline(always)]
    fn next(self, cy: i32, cs: i32, adx: i32) -> (i32, i32) {
        let (cy, cs) = (cy + self.cq, cs + self.cr);
        if cs >= adx {
            (cy + 1, cs - adx)
        } else {
            (cy, cs)
        }
    }
}

/// The coverage of 16.16 winding `sum` under `rule`, in 16.16: at most one
/// for nonzero, folded for even-odd. O(1).
pub fn fill(sum: i32, rule: FillRule) -> i32 {
    let magnitude = sum.abs();
    match rule {
        FillRule::NonZero => magnitude.min(FULL),
        FillRule::EvenOdd => {
            let folded = magnitude & (2 * FULL - 1);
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
/// `winding`, the gap winding of a strip; its walks; and where its
/// accumulation cells and coverage words start in its sequence's scratch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Job {
    pub width: u32,
    pub height: u32,
    pub rule: FillRule,
    pub supersample: bool,
    pub winding: i32,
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
    pub walks: Range<u32>,
    /// Its jobs' coverage rows among the batch's, which count each job's
    /// rows in turn.
    pub rows: Range<u32>,
    /// The cells, which the sequence clears first; its coverage starts
    /// after them.
    pub cells: u32,
    pub words: u32,
}

/// Segments and jobs for the GPU path: the frame's jobs, their walks, and
/// the sequences they split into, each within [`SCRATCH`], whose coverage
/// rows count the jobs' rows in order. It keeps its allocations across
/// frames.
#[derive(Debug, Default)]
pub struct RasterBatch {
    pub jobs: Vec<Job>,
    pub walks: Vec<Walk>,
    pub sequences: Vec<Sequence>,
    /// The coverage rows of its jobs.
    rows: u32,
}

impl RasterBatch {
    pub fn clear(&mut self) {
        self.jobs.clear();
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
    /// would pass the scratch, a new one; returns its index. O(l) for l
    /// lines.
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
        self.push_with(width, height, rule, supersample, winding, |rows, walks| {
            walks.extend(
                lines
                    .iter()
                    .filter_map(|line| Walk::new(line, origin, rows)),
            );
        })
    }

    /// [`RasterBatch::push`] of a job whose lines are given as `walks`,
    /// each within the job's rows, as a strip's are
    /// ([`crate::strips::Strip::walks`]). O(w) for w walks.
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
        self.push_with(width, height, rule, supersample, winding, |rows, out| {
            debug_assert!(
                walks.iter().all(|walk| {
                    walk.start_y >= 0 && i64::from(walk.end_y) <= i64::from(rows) * i64::from(UNIT)
                }),
                "a walk reaches past its job's {rows} rows"
            );
            out.extend_from_slice(walks)
        })
    }

    /// Adds a job, its walks appended by `walks` given its raster rows.
    /// O(1) besides `walks`.
    fn push_with(
        &mut self,
        width: u32,
        height: u32,
        rule: FillRule,
        supersample: bool,
        winding: i32,
        walks: impl FnOnce(u32, &mut Vec<Walk>),
    ) -> usize {
        let index = self.jobs.len() as u32;
        let mut job = Job {
            width,
            height,
            rule,
            supersample,
            winding,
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
            let (walks, rows) = (self.walks.len() as u32, self.rows);
            self.sequences.push(Sequence {
                jobs: index..index,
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
        let first = self.walks.len() as u32;
        walks(job.rows(), &mut self.walks);
        job.walks = first..self.walks.len() as u32;
        self.rows += height;
        sequence.jobs.end = index + 1;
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
    pub walks: u32,
}

impl RasterBatch {
    /// Appends the words the kernels read to `out`: the jobs, each
    /// coverage row's job and its row there, then the walks; returns where
    /// each table starts in `out`. O(j + r + w) for its jobs, coverage
    /// rows, and walks.
    pub fn words(&self, out: &mut Vec<u32>) -> Tables {
        let walks_of = |job: &Job| &self.walks[job.walks.start as usize..job.walks.end as usize];
        let rows: usize = self.jobs.iter().map(|job| job.height as usize).sum();
        let walks: usize = self.jobs.iter().map(|job| walks_of(job).len()).sum();
        let jobs = out.len();
        let (rows_at, walks_at) = (
            jobs + self.jobs.len() * JOB_WORDS,
            jobs + self.jobs.len() * JOB_WORDS + rows * ROW_WORDS,
        );
        // The tables in place, each word written over a zero.
        out.resize(walks_at + walks * WALK_WORDS, 0);
        let (job_words, rest) = out[jobs..].split_at_mut(rows_at - jobs);
        let (row_words, walk_words) = rest.split_at_mut(walks_at - rows_at);
        let mut row_slots = row_words.chunks_exact_mut(ROW_WORDS);
        let mut walk_slots = walk_words.chunks_exact_mut(WALK_WORDS);
        let job_slots = job_words.chunks_exact_mut(JOB_WORDS);
        for ((index, job), slot) in self.jobs.iter().enumerate().zip(job_slots) {
            slot.copy_from_slice(&job.words());
            // Each coverage row's job and its row there, in order.
            for (row, slot) in (0..job.height).zip(&mut row_slots) {
                slot.copy_from_slice(&[index as u32, row]);
            }
            for (walk, slot) in walks_of(job).iter().zip(&mut walk_slots) {
                slot.copy_from_slice(&walk.words(index as u32));
            }
        }
        Tables {
            jobs: jobs as u32,
            rows: rows_at as u32,
            walks: walks_at as u32,
        }
    }
}

/// The executor for the CPU path: the kernels' integer arithmetic, so its
/// coverage equals theirs bit for bit, resolving through the CPU's
/// [SIMD kernel](crate::simd::Kernel::chosen). It keeps its cells across
/// jobs.
#[derive(Debug, Default)]
pub struct CpuRasterizer {
    cells: Vec<i32>,
}

impl CpuRasterizer {
    /// Fills job `index` of `batch` into `out`, its `height` rows each
    /// `stride` bytes apart, `width` bytes of coverage each. O(c + p) for c
    /// cells crossed and p raster pixels.
    pub fn job(&mut self, batch: &RasterBatch, index: usize, out: &mut [u8], stride: usize) {
        let job = &batch.jobs[index];
        let walks = &batch.walks[job.walks.start as usize..job.walks.end as usize];
        self.walks(job, walks, out, stride);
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
            walks: 0..0,
            cells: 0,
            coverage: 0,
            sequence: 0,
        };
        let cells_per_row = job.stride() as i32;
        self.cells.clear();
        self.cells
            .resize(job.stride() as usize * job.rows() as usize, 0);
        for line in lines {
            if let Some(walk) = Walk::new(line, origin, job.rows()) {
                accumulate(&walk, cells_per_row, &mut self.cells);
            }
        }
        crate::simd::Kernel::chosen().resolve(&job, &self.cells, out, stride);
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
            walks: 0..0,
            cells: 0,
            coverage: 0,
            sequence: 0,
        };
        self.walks(&job, walks, out, stride);
    }

    /// Accumulates `walks` into `job`'s cells and resolves them into `out`.
    /// O(c + p) for c cells crossed and p raster pixels.
    fn walks(&mut self, job: &Job, walks: &[Walk], out: &mut [u8], stride: usize) {
        let cells_per_row = job.stride() as i32;
        self.cells.clear();
        self.cells
            .resize(job.stride() as usize * job.rows() as usize, 0);
        for walk in walks {
            accumulate(walk, cells_per_row, &mut self.cells);
        }
        crate::simd::Kernel::chosen().resolve(job, &self.cells, out, stride);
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
        let mut sums = [job.winding * FULL; SUPERSAMPLE as usize];
        for x in 0..job.width as usize {
            let mut total = 0;
            for (sub, sum) in sums.iter_mut().enumerate().take(factor) {
                let row = (y * factor + sub) * cells_per_row + x * factor;
                for &cell in &cells[row..row + factor] {
                    *sum += cell;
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
        assert_eq!((walk.dir, walk.start_x), (-1, 256));
        assert_eq!(walk.words(7)[8], 7 | 1 << 31);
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
