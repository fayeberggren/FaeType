//! Sparse strips, the path renderer's form for paths larger than the atlas
//! takes or whose geometry changes every frame (`docs/design.md`,
//! Sparse strips).
//!
//! The lines of a path's raster are binned into the 16 × 16 pixel tiles
//! each touches, horizontal lines too, since they part windings inside a
//! tile though they add no cover; each line's hits in one tile row are a
//! run of columns, and the runs are sorted by row and column with a radix
//! sort. Touching runs of a tile row merge into a strip of edge tiles,
//! which the executors fill as one job whose prefix sums start from the
//! winding of the gap before it. A gap is touched by no line, so its
//! winding is the same in all its pixel rows: the covers of the strips
//! left of it, summed over the tile row's height, divided by that height.
//! A gap the fill rule fills is a span, drawn solid.
//!
//! [`fill_work`] counts what filling a raster takes in whichever form the
//! path renderer fills it, so its producers can bound it
//! ([`crate::raster::max_work`]) before any job runs. [`Tiling::draw`]
//! assembles a tiling's strips and spans into a caller's R8 buffer on the
//! CPU, for a caller without a GPU.

use std::ops::Range;

use super::atlas::MAX_ENTRY;
use super::raster::{
    CROSSING, CpuRasterizer, FillRule, Line, MAX_RASTER, SUPERSAMPLE, UNIT, Walk, resolve_work,
};

/// A tile's side in pixels.
pub const TILE: u32 = 16;

/// The frame's strip page: one R8 page of 2.048 × 2.048 pixels, 128 × 128
/// tiles.
pub const STRIP_PAGE: u32 = 2048;
pub const PAGE_TILES: u32 = (STRIP_PAGE / TILE) * (STRIP_PAGE / TILE);

/// A run of consecutive edge tiles in one tile row: its first tile
/// column, its tiles, the winding left of it, and its walks' range in
/// [`Tiling::walks`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Strip {
    pub row: u32,
    pub column: u32,
    pub tiles: u32,
    pub winding: i32,
    pub walks: Range<u32>,
}

/// A gap between two strips that the fill rule fills.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub row: u32,
    pub column: u32,
    pub tiles: u32,
}

/// A tile's side in raster units as a shift, single-sampled and
/// supersampled: a power of two, so a floor division by it is a shift.
const TILE_SHIFT: u32 = (TILE * UNIT as u32).trailing_zeros();
const SUPERSAMPLED_TILE_SHIFT: u32 = (TILE * SUPERSAMPLE * UNIT as u32).trailing_zeros();

/// A line's hit on one tile row: its dense tile index `row * columns + first`
/// in `key`, its last tile index `row * columns + last` in `last`, the cover
/// it adds over the row, signed, in raster units, and its walk's index in
/// [`Tiling`]'s clips, its own in the order of binning, [`NO_WALK`] for a
/// horizontal line, which has none.
#[derive(Clone, Copy, Debug, Default)]
struct Hit {
    key: u32,
    last: u32,
    cover: i32,
    walk: u32,
}

/// The walk index of a hit without one.
const NO_WALK: u32 = u32::MAX;

/// A path's strips and spans. It keeps its allocations across paths.
#[derive(Debug, Default)]
pub struct Tiling {
    pub strips: Vec<Strip>,
    pub spans: Vec<Span>,
    /// Each strip's walks in turn: the lines of its tiles but horizontal
    /// ones, each clipped to the strip's tile row once, as
    /// [`crate::raster::Walk::new`] clips a line to a job's rows, relative
    /// to the strip's top-left corner.
    pub walks: Vec<Walk>,
    /// The raster it was built for: its sides in pixels, whether it
    /// supersamples, and its fill rule.
    width: u32,
    height: u32,
    supersample: bool,
    rule: FillRule,
    /// The number of hits binned, the first of `hits` and of `clips`,
    /// which grow only when they fill and keep their lengths between
    /// builds; sorting may swap `hits` with `sorted`.
    count: usize,
    hits: Vec<Hit>,
    sorted: Vec<Hit>,
    /// Each hit's walk, at its index in the order of binning, relative to
    /// its tile row's left end; a horizontal line's is left as it was.
    clips: Vec<Walk>,
    /// Reusable bucket counts for [`radix_sort`], avoiding stack zeroing of
    /// [`BUCKETS`] counters on every build.
    counts: Vec<u32>,
}

/// A raster's tiles as binning keys them: `shift` the bits of a tile's
/// side in raster units, and `columns` and `rows` of tiles.
#[derive(Clone, Copy)]
struct Grid {
    shift: u32,
    columns: u32,
    rows: u32,
}

impl Grid {
    /// The column of tiles x lies in, those past either side clamped to
    /// it. O(1).
    #[inline(always)]
    fn column(self, x: i32) -> u32 {
        (x >> self.shift).max(0).min(self.columns as i32 - 1) as u32
    }

    /// The hit on tile row `row` between the columns `a` and `b`, either
    /// way, adding `cover`, its walk `walk`. O(1).
    #[inline(always)]
    fn hit(self, row: i32, a: u32, b: u32, cover: i32, walk: u32) -> Hit {
        let base = row as u32 * self.columns;
        Hit {
            key: base + a.min(b),
            last: base + a.max(b),
            cover,
            walk,
        }
    }
}

/// Writes each of `lines`' hits on the tile rows of `grid` it crosses into
/// `hits` from the first, in the order of the lines, and its walk within
/// each row, relative to the row's left end, into `clips` at the hit's
/// index, growing both as they fill; returns the number of hits. O(l + h)
/// for l lines and h hits.
fn bin(lines: &[Line], grid: Grid, hits: &mut Vec<Hit>, clips: &mut Vec<Walk>) -> usize {
    let within = if grid.shift == SUPERSAMPLED_TILE_SHIFT {
        bin_within::<SUPERSAMPLED_TILE_SHIFT>
    } else {
        bin_within::<TILE_SHIFT>
    };
    let mut at = (0, 0);
    loop {
        let room = hits.len().min(clips.len());
        match within(lines, grid, &mut hits[..room], &mut clips[..room], at) {
            Ok(n) => return n,
            Err(full) => at = full,
        }
        let len = (2 * room).max(64);
        hits.resize(hits.len().max(len), Hit::default());
        clips.resize(clips.len().max(len), Walk::default());
    }
}

/// [`bin`] of `lines` from line `index` and hit `n` into `hits` and
/// `clips`, of the same length: the number of hits, or where they filled,
/// the indices of the line that did not fit and of its first hit. O(l + h)
/// for l lines and h hits.
fn bin_within<const SHIFT: u32>(
    lines: &[Line],
    grid: Grid,
    hits: &mut [Hit],
    clips: &mut [Walk],
    (mut index, mut n): (usize, usize),
) -> Result<usize, (usize, usize)> {
    let grid = Grid {
        shift: SHIFT,
        ..grid
    };
    let clips = &mut clips[..hits.len()];
    while let Some(line) = lines.get(index) {
        let &Line { x0, y0, x1, y1 } = line;
        let (ya, yb) = (y0.min(y1), y0.max(y1));
        let row = ya >> SHIFT;
        if ya == yb || row == (yb - 1) >> SHIFT {
            // Within one tile row, its walk the line itself, unless it is
            // horizontal.
            if (row as u32) < grid.rows {
                let (Some(hit), Some(clip)) = (hits.get_mut(n), clips.get_mut(n)) else {
                    return Err((index, n));
                };
                let (a, b) = (grid.column(x0), grid.column(x1));
                if ya == yb {
                    *hit = grid.hit(row, a, b, 0, NO_WALK);
                } else {
                    *hit = grid.hit(row, a, b, y1 - y0, n as u32);
                    let up = y1 < y0;
                    let (xa, xb) = if up { (x1, x0) } else { (x0, x1) };
                    let oy = row << SHIFT;
                    *clip = Walk {
                        xa,
                        ya: ya - oy,
                        xb,
                        yb: yb - oy,
                        start_y: ya - oy,
                        start_x: xa,
                        start_r: 0,
                        end_y: yb - oy,
                        tag: if up { Walk::UP } else { 0 },
                    };
                }
                n += 1;
            }
        } else if row >= 0 && row + 1 == (yb - 1) >> SHIFT && ((row + 1) as u32) < grid.rows {
            // Across two tile rows of the raster, as most crossing lines
            // of a glyph's curves are: as `cross` bins it, inline, from
            // its exact x where it crosses the rows' boundary.
            let (Some([hit, next]), Some([clip, below])) =
                (hits.get_mut(n..n + 2), clips.get_mut(n..n + 2))
            else {
                return Err((index, n));
            };
            let up = y1 < y0;
            let (xa, xb) = if up { (x1, x0) } else { (x0, x1) };
            let (dir, tag) = if up { (-1, Walk::UP) } else { (1, 0) };
            let (oy, boundary) = (row << SHIFT, (row + 1) << SHIFT);
            let (x, r) = x_at(xa, ya, xb, yb, boundary);
            let crossed = grid.column(x);
            *hit = grid.hit(
                row,
                grid.column(xa),
                crossed,
                dir * (boundary - ya),
                n as u32,
            );
            *next = grid.hit(
                row + 1,
                crossed,
                grid.column(xb),
                dir * (yb - boundary),
                n as u32 + 1,
            );
            *clip = Walk {
                xa,
                ya: ya - oy,
                xb,
                yb: yb - oy,
                start_y: ya - oy,
                start_x: xa,
                start_r: 0,
                end_y: 1 << SHIFT,
                tag,
            };
            *below = Walk {
                xa,
                ya: ya - boundary,
                xb,
                yb: yb - boundary,
                start_y: 0,
                start_x: x,
                start_r: r,
                end_y: yb - boundary,
                tag,
            };
            n += 2;
        } else {
            // Across the raster's rows it crosses: none above or below
            // them, where its x is never taken.
            let first = row.max(0);
            let last = (((yb - 1) >> SHIFT) + 1).min(grid.rows as i32);
            if first < last {
                let end = n + (last - first) as usize;
                let (Some(into), Some(walks)) = (hits.get_mut(n..end), clips.get_mut(n..end))
                else {
                    return Err((index, n));
                };
                cross::<SHIFT>(line, first, grid, into, walks, n as u32);
                n = end;
            }
        }
        index += 1;
    }
    Ok(n)
}

/// The hits of line `line`, which crosses tile rows, on the rows from
/// `first`, one for each of `hits`, and their walks into `clips`, their
/// indices from `walk`: from where it enters each row to where it leaves
/// it. Its x where it enters each row is exact, xa + ⌊(y − ya) dx / dy⌋
/// and the remainder, as [`Walk::new`] finds where a line enters a job's
/// rows; its floor finds the same tile as the exact value, and a row's
/// bottom is the next one's top. O(h) for its h hits.
#[inline(never)]
fn cross<const SHIFT: u32>(
    line: &Line,
    first: i32,
    grid: Grid,
    hits: &mut [Hit],
    clips: &mut [Walk],
    walk: u32,
) {
    let (xa, ya, xb, yb) = oriented(line);
    let (dir, tag) = if line.y1 < line.y0 {
        (-1, Walk::UP)
    } else {
        (1, 0)
    };
    // First where it enters each row, relative to the row's top, and the
    // exact x there: the first row at its top end or the raster's top,
    // each after it at its top. The hits are written after.
    let top = first << SHIFT;
    let (y, (x, r)) = if top > ya {
        (top, x_at(xa, ya, xb, yb, top))
    } else {
        (ya, (xa, 0))
    };
    let mut rows = clips.iter_mut().zip(first..);
    if let Some((clip, _)) = rows.next() {
        (clip.start_y, clip.start_x, clip.start_r) = (y - top, x, r);
    }
    for (clip, row) in rows {
        let (x, r) = x_at(xa, ya, xb, yb, row << SHIFT);
        (clip.start_y, clip.start_x, clip.start_r) = (0, x, r);
    }
    // Where it leaves the last row: at its end, or at the raster's bottom,
    // at most 2³⁰ raster units within MAX_RASTER a side.
    let last = first + clips.len() as i32 - 1;
    let below = i64::from(last + 1) << SHIFT;
    let (end_x, end_y) = if below < i64::from(yb) {
        (x_at(xa, ya, xb, yb, below as i32).0, 1 << SHIFT)
    } else {
        (xb, yb - (last << SHIFT))
    };
    // Each row's hit, from the x where it enters to where it leaves, the
    // next row's, and the rest of its walk.
    let mut column = grid.column(x);
    for (i, ((hit, row), walk)) in hits.iter_mut().zip(first..).zip(walk..).enumerate() {
        let (next, bottom) = match clips.get(i + 1) {
            Some(below) => (below.start_x, 1 << SHIFT),
            None => (end_x, end_y),
        };
        let next_column = grid.column(next);
        let clip = &mut clips[i];
        let oy = row << SHIFT;
        *hit = grid.hit(
            row,
            column,
            next_column,
            dir * (bottom - clip.start_y),
            walk,
        );
        (clip.xa, clip.ya, clip.xb, clip.yb) = (xa, ya - oy, xb, yb - oy);
        (clip.end_y, clip.tag) = (bottom, tag);
        column = next_column;
    }
}

/// `line` from its top end to its bottom end, (xa, ya, xb, yb). O(1).
#[inline(always)]
fn oriented(&Line { x0, y0, x1, y1 }: &Line) -> (i32, i32, i32, i32) {
    if y1 < y0 {
        (x1, y1, x0, y0)
    } else {
        (x0, y0, x1, y1)
    }
}

/// x at `y` strictly between `ya` and `yb` on the line from (`xa`, `ya`) to
/// (`xb`, `yb`), exact: xa + ⌊(y − ya) dx / dy⌋ and the remainder. O(1).
#[inline(always)]
fn x_at(xa: i32, ya: i32, xb: i32, yb: i32, y: i32) -> (i32, i32) {
    // dy, at least 1 as ya < yb, taken as at least 1, so the division
    // checks for neither zero nor overflow.
    let (dx, dy) = (
        i64::from(xb) - i64::from(xa),
        (i64::from(yb) - i64::from(ya)).max(1),
    );
    let offset = (i64::from(y) - i64::from(ya)) * dx;
    (
        (i64::from(xa) + offset.div_euclid(dy)) as i32,
        offset.rem_euclid(dy) as i32,
    )
}

/// The bits a value up to `max` takes. O(1).
fn bits(max: u32) -> u32 {
    u32::BITS - max.leading_zeros()
}

impl Tiling {
    /// Empties its strips, spans, and walks, and forgets its raster,
    /// keeping its allocations.
    pub fn clear(&mut self) {
        self.strips.clear();
        self.spans.clear();
        self.walks.clear();
        self.count = 0;
        (self.width, self.height) = (0, 0);
    }

    /// The hits it binned, horizontal lines' included. O(1).
    pub fn hits(&self) -> usize {
        self.count
    }

    /// Tiles `lines`, in raster units relative to the corner of a `width`
    /// × `height` pixel raster, four times as large when `supersample`,
    /// into strips and the spans `rule` fills. Each line lies within
    /// [`MAX_EXTENT`](crate::raster::MAX_EXTENT) along both axes, as the
    /// path renderer splits them ([`crate::raster::push_line`]): binning's
    /// arithmetic holds only there. A raster past [`MAX_RASTER`] a side,
    /// whose tile count (`rows × columns`) would pass the 32 bits a hit's
    /// dense key holds, takes no strips or spans, so it draws nothing, as a
    /// path past it draws nothing ([`crate::raster::Path::lines`]).
    /// O(l + h + s) for l lines, h tile rows they cross, and s strips and
    /// spans.
    pub fn build(
        &mut self,
        lines: &[Line],
        width: u32,
        height: u32,
        supersample: bool,
        rule: FillRule,
    ) {
        self.clear();
        if width > MAX_RASTER || height > MAX_RASTER {
            return;
        }
        (self.width, self.height) = (width, height);
        (self.supersample, self.rule) = (supersample, rule);
        let shift = if supersample {
            SUPERSAMPLED_TILE_SHIFT
        } else {
            TILE_SHIFT
        };
        let columns = width.div_ceil(TILE);
        let rows = height.div_ceil(TILE);
        if columns == 0 || rows == 0 {
            return;
        }
        let grid = Grid {
            shift,
            columns,
            rows,
        };
        self.count = bin(lines, grid, &mut self.hits, &mut self.clips);
        // The greatest dense key: within MAX_RASTER a side, at most
        // 65.536 × 65.536 − 1 (32 bits).
        let max = (u64::from(rows) * u64::from(columns) - 1) as u32;
        radix_sort(
            &mut self.hits,
            &mut self.sorted,
            &mut self.counts,
            self.count,
            max,
        );
        self.merge(shift, columns);
    }

    /// Merges the sorted hits' touching runs of each tile row into strips,
    /// fills the gaps between them, and gathers each strip's walks, moved
    /// to its corner, `shift` and `columns` as [`bin`] took them. A gap's
    /// winding is the covers of the hits left of it summed over the row,
    /// divided by a tile's side. O(h + s) for h hits and s strips and spans.
    fn merge(&mut self, shift: u32, columns: u32) {
        let hits = &self.hits[..self.count];
        let Some(head) = hits.first() else {
            return;
        };
        let mut row = head.key / columns;
        let mut row_start = row * columns;
        let mut row_end = row_start + (columns - 1);
        let mut open = Open {
            key: head.key,
            last: head.last,
            hits: 0,
            before: 0,
            cover: 0,
        };
        // The column after the strip closed last: in the open one's row
        // where it has any covers before it, as a filled gap needs.
        let mut end = 0;
        for (at, hit) in hits.iter().enumerate() {
            // A hit past the open strip's row, or past the column after its
            // last, starts another strip.
            if hit.key > row_end || hit.key > open.last.saturating_add(1) {
                end = open.close(
                    shift,
                    row,
                    row_start,
                    self.rule,
                    end,
                    at,
                    &mut self.strips,
                    &mut self.spans,
                );
                let same_row = hit.key <= row_end;
                if !same_row {
                    if hit.key - row_end <= columns {
                        row += 1;
                        row_start += columns;
                        row_end += columns;
                    } else {
                        row = hit.key / columns;
                        row_start = row * columns;
                        row_end = row_start + (columns - 1);
                    }
                }
                open = Open {
                    key: hit.key,
                    last: hit.last,
                    hits: at as u32,
                    before: if same_row {
                        open.before + open.cover
                    } else {
                        0
                    },
                    cover: 0,
                };
            }
            open.last = open.last.max(hit.last);
            open.cover += i64::from(hit.cover);
        }
        open.close(
            shift,
            row,
            row_start,
            self.rule,
            end,
            hits.len(),
            &mut self.strips,
            &mut self.spans,
        );
        // Each strip's walks in turn, its range of hits until now.
        self.walks.reserve(hits.len());
        let clips = &self.clips[..self.count];
        for strip in &mut self.strips {
            let ox = (strip.column << shift) as i32;
            let start = self.walks.len() as u32;
            for hit in &hits[strip.walks.start as usize..strip.walks.end as usize] {
                if let Some(walk) = clips.get(hit.walk as usize) {
                    // Copied once there is room for it, then shifted to
                    // the strip's corner.
                    self.walks.extend_from_slice(std::slice::from_ref(walk));
                    if let Some(walk) = self.walks.last_mut() {
                        walk.xa -= ox;
                        walk.xb -= ox;
                        walk.start_x -= ox;
                    }
                }
            }
            strip.walks = start..self.walks.len() as u32;
        }
    }

    /// The work of gathering all its hits and drawing the strips of the tile
    /// rows `rows` ([`Self::draw_rows`]): [`CROSSING`] for each hit, and the
    /// cells of the strips' tiles. O(log s + r) for s strips, r of them in
    /// those rows.
    pub fn work(&self, rows: Range<u32>) -> u64 {
        let tiles: u64 = within(&self.strips, &rows, |strip| strip.row)
            .iter()
            .map(|strip| u64::from(strip.tiles))
            .sum();
        CROSSING * self.count as u64 + tiles * resolve_work(TILE, TILE, self.supersample)
    }

    /// Draws its strips and spans into `out`, the R8 coverage of the raster
    /// it was built for, its rows `stride` bytes apart from the raster's
    /// top-left pixel ([`Self::draw_rows`]). O(w + c + p) for w walks of its
    /// strips, c cells they cross, and p pixels of their tiles and its
    /// spans.
    ///
    /// # Panics
    ///
    /// When `stride` is less than the raster's width, or `out` holds fewer
    /// rows than its height.
    pub fn draw(&self, cpu: &mut CpuRasterizer, out: &mut [u8], stride: usize) {
        self.draw_rows(0..self.height.div_ceil(TILE), cpu, out, stride);
    }

    /// Draws the strips and spans of the tile rows `rows` into `out`, the R8
    /// coverage of the raster it was built for from their first pixel row,
    /// its rows `stride` bytes apart: each strip through `cpu` as one job
    /// from its gap's winding, clipped to the raster, and each span at full
    /// coverage. Where a strip or span lies, `out` takes the coverage of
    /// filling the whole raster as one job, bit for bit; the pixels between
    /// them, which the path leaves uncovered, are left as they were, so a
    /// zeroed `out` holds the coverage of those rows. O(log s + w + c + p)
    /// for s strips and spans in all, and w walks of the rows' strips, c
    /// cells they cross, and p pixels of their tiles and of the rows' spans.
    ///
    /// # Panics
    ///
    /// When `stride` is less than the raster's width, or `out` holds fewer
    /// rows than the raster has there.
    pub fn draw_rows(
        &self,
        rows: Range<u32>,
        cpu: &mut CpuRasterizer,
        out: &mut [u8],
        stride: usize,
    ) {
        let tile = TILE as usize;
        let width = self.width as usize;
        let height = (self.height.min(rows.end.saturating_mul(TILE)) as usize)
            .saturating_sub(rows.start as usize * tile);
        if width == 0 || height == 0 {
            return;
        }
        assert!(
            stride >= width && out.len() >= (height - 1) * stride + width,
            "a {width} × {height} raster takes rows of at least its width"
        );
        let mut tiles = Vec::new();
        for strip in within(&self.strips, &rows, |strip| strip.row) {
            let walks = &self.walks[strip.walks.start as usize..strip.walks.end as usize];
            let wide = (strip.tiles * TILE) as usize;
            tiles.clear();
            tiles.resize(wide * tile, 0);
            cpu.fill_walks(
                strip.tiles * TILE,
                TILE,
                self.rule,
                self.supersample,
                strip.winding,
                walks,
                &mut tiles,
                wide,
            );
            let x = strip.column as usize * tile;
            let y = (strip.row - rows.start) as usize * tile;
            let columns = wide.min(width - x);
            for row in 0..tile.min(height - y) {
                out[(y + row) * stride + x..][..columns]
                    .copy_from_slice(&tiles[row * wide..][..columns]);
            }
        }
        for span in within(&self.spans, &rows, |span| span.row) {
            let x = span.column as usize * tile;
            let y = (span.row - rows.start) as usize * tile;
            let columns = (span.tiles as usize * tile).min(width - x);
            for row in y..(y + tile).min(height) {
                out[row * stride + x..][..columns].fill(255);
            }
        }
    }
}

/// Those of `all`, in the order of the tile rows `row` gives them, that lie
/// in the tile rows `rows`. O(log a) for a of them in all.
fn within<'a, T>(all: &'a [T], rows: &Range<u32>, row: impl Fn(&T) -> u32) -> &'a [T] {
    let from = all.partition_point(|one| row(one) < rows.start);
    let to = all.partition_point(|one| row(one) < rows.end);
    &all[from..to.max(from)]
}

/// The work of filling `lines`, in raster units from the corner of a
/// `width` × `height` pixel raster and four times as large when
/// `supersample`, as the path renderer fills it, besides walking each line
/// once ([`crate::raster::line_work`]): one job of the raster's cells,
/// `tiling` left empty, when both its sides fit an atlas entry
/// ([`MAX_ENTRY`]), even where it draws as strips, which take at most the
/// walk and 2²⁰ cells more; else the strips `tiling` builds under `rule`
/// for the strip path to draw, [`CROSSING`] for each line a strip walks
/// and the cells of the strips' tiles, which hold 104 bytes or so for each
/// such line; past [`MAX_RASTER`] a side, where [`Tiling::build`] takes no
/// strips and the raster draws nothing, 0. `lines` lie within
/// [`MAX_EXTENT`](crate::raster::MAX_EXTENT), as there. O(1) for a raster
/// that fits an entry, else as for [`Tiling::build`].
pub fn fill_work(
    lines: &[Line],
    width: u32,
    height: u32,
    supersample: bool,
    rule: FillRule,
    tiling: &mut Tiling,
) -> u64 {
    if width <= MAX_ENTRY && height <= MAX_ENTRY {
        tiling.clear();
        return resolve_work(width, height, supersample);
    }
    tiling.build(lines, width, height, supersample, rule);
    tiling.work(0..height.div_ceil(TILE))
}

/// A strip as [`Tiling::merge`] gathers it: its first and last dense keys
/// (`row * columns + col`) as [`bin`] keys them, its first hit, and the
/// covers of the hits before it in its row and of its own, in raster units.
struct Open {
    key: u32,
    last: u32,
    hits: u32,
    before: i64,
    cover: i64,
}

impl Open {
    /// Ends it before hit `hits`, on tile `row` starting at dense key
    /// `row_start`, a tile's side `1 << shift` raster units: pushes it to
    /// `strips`, from the winding of the gap before it, its range of hits as
    /// its walks, and the gap, from column `end`, to `spans` when `rule`
    /// fills it; returns the column after it. O(1).
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn close(
        &self,
        shift: u32,
        row: u32,
        row_start: u32,
        rule: FillRule,
        end: u32,
        hits: usize,
        strips: &mut Vec<Strip>,
        spans: &mut Vec<Span>,
    ) -> u32 {
        let first = self.key - row_start;
        // The covers before it over a tile's side, rounded toward zero as
        // a division rounds: only a strip after another in its row has
        // any, so a filled gap has a strip on either side.
        let tile = 1i64 << shift;
        let winding = ((self.before + (self.before >> 63 & (tile - 1))) >> shift) as i32;
        if filled(winding, rule) {
            spans.push(Span {
                row,
                column: end,
                tiles: first - end,
            });
        }
        strips.push(Strip {
            row,
            column: first,
            tiles: self.last - self.key + 1,
            winding,
            walks: self.hits..hits as u32,
        });
        self.last - row_start + 1
    }
}

/// Whether winding `winding` is filled under `rule`.
fn filled(winding: i32, rule: FillRule) -> bool {
    match rule {
        FillRule::NonZero => winding != 0,
        FillRule::EvenOdd => winding % 2 != 0,
    }
}

/// The most buckets a pass of [`radix_sort`] counts hits in, those of an
/// 11-bit digit.
const BUCKETS: usize = 1 << 11;

/// Sorts the first `n` of `hits` by their keys, none past `max`, stably,
/// in a least-significant-digit radix sort through `scratch` and reusable
/// `counts`, in the fewest passes whose digits, of equal width, take at most
/// 8 bits, or up to 11 where their buckets number at most 8 for each hit, so
/// that the counts' prefix sums cost about what a pass over the hits saves.
/// Only the buckets up to the greatest digit of a key up to `max` are
/// counted, and a pass whose digit all the hits share leaves their order.
/// Either vector may grow, and either may come to hold the other's
/// allocation. O(n) for n hits: each pass takes O(n + b) for its b buckets,
/// at most 256 or 8 for each hit.
fn radix_sort(
    hits: &mut Vec<Hit>,
    scratch: &mut Vec<Hit>,
    counts: &mut Vec<u32>,
    n: usize,
    max: u32,
) {
    let key_bits = bits(max);
    if n < 2 || key_bits == 0 {
        return;
    }
    if scratch.len() < n {
        scratch.resize(n, Hit::default());
    }
    if counts.len() < BUCKETS {
        counts.resize(BUCKETS, 0);
    }
    let widest = (8 * n).ilog2().clamp(8, BUCKETS.ilog2());
    let passes = key_bits.div_ceil(widest);
    if passes == 1 {
        let used = max as usize + 1;
        let buckets = &mut counts[..BUCKETS];
        buckets[..used].fill(0);
        let (from, to) = (&hits[..n], &mut scratch[..n]);
        for hit in from {
            buckets[hit.key as usize & (BUCKETS - 1)] += 1;
        }
        if buckets[from[0].key as usize & (BUCKETS - 1)] as usize == n {
            return;
        }
        let mut sum = 0;
        let mut fours = buckets[..used].chunks_exact_mut(4);
        for four in &mut fours {
            for count in four {
                (*count, sum) = (sum, sum + *count);
            }
        }
        for count in fours.into_remainder() {
            (*count, sum) = (sum, sum + *count);
        }
        for hit in from {
            let at = &mut buckets[hit.key as usize & (BUCKETS - 1)];
            to[*at as usize] = *hit;
            *at += 1;
        }
        std::mem::swap(hits, scratch);
        return;
    }
    let width = key_bits.div_ceil(passes);
    // Within the buckets, as its digits are, so counting needs no check.
    let mask = ((1 << width) - 1) & (BUCKETS as u32 - 1);
    let buckets = &mut counts[..BUCKETS];
    for pass in 0..passes {
        let shift = pass * width;
        let digit = |hit: &Hit| ((hit.key >> shift) & mask) as usize;
        let used = ..(max >> shift).min(mask) as usize + 1;
        buckets[used].fill(0);
        let (from, to) = (&hits[..n], &mut scratch[..n]);
        for hit in from {
            buckets[digit(hit)] += 1;
        }
        // All hits share a digit exactly when the first one's counts them
        // all.
        if buckets[digit(&from[0])] as usize == n {
            continue;
        }
        // Each count becomes the sum of those before it, in fours.
        let mut sum = 0;
        let mut fours = buckets[used].chunks_exact_mut(4);
        for four in &mut fours {
            for count in four {
                (*count, sum) = (sum, sum + *count);
            }
        }
        for count in fours.into_remainder() {
            (*count, sum) = (sum, sum + *count);
        }
        for hit in from {
            let at = &mut buckets[digit(hit)];
            to[*at as usize] = *hit;
            *at += 1;
        }
        std::mem::swap(hits, scratch);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raster::rasterize;
    use crate::raster::tests::{bowl, circle, polygon};

    /// The coverage of `lines` drawn as strips and spans into a zeroed
    /// `width` × `height` image ([`Tiling::draw`]). O(c + p) for c cells
    /// crossed and p raster pixels.
    fn assembled(
        lines: &[Line],
        width: u32,
        height: u32,
        supersample: bool,
        rule: FillRule,
    ) -> Vec<u8> {
        let mut tiling = Tiling::default();
        tiling.build(lines, width, height, supersample, rule);
        let mut image = vec![0u8; width as usize * height as usize];
        tiling.draw(&mut CpuRasterizer::default(), &mut image, width as usize);
        image
    }

    #[test]
    fn counts_a_fill_as_one_job_or_as_its_strips() {
        let mut tiling = Tiling::default();
        // 100 px a side fits an atlas entry: one job of its cells.
        let small = polygon(&[
            [0, 0],
            [100 * 256, 0],
            [100 * 256, 100 * 256],
            [0, 100 * 256],
        ]);
        let work = fill_work(&small, 100, 100, true, FillRule::NonZero, &mut tiling);
        assert_eq!(work, 100 * 100 * 16);
        // 600 × 20 px does not: its top and bottom edges touch the 38
        // tiles of both tile rows, which each strip walks with the two
        // sides, six lines in all.
        let (w, h) = (600 * 256, 20 * 256);
        let wide = polygon(&[[0, 0], [w, 0], [w, h], [0, h]]);
        let work = fill_work(&wide, 600, 20, false, FillRule::NonZero, &mut tiling);
        assert_eq!(tiling.strips.len(), 2);
        assert_eq!(work, CROSSING * 6 + 2 * 38 * 16 * 16);
    }

    #[test]
    fn matches_the_atlas_path_bit_for_bit() {
        for rule in [FillRule::NonZero, FillRule::EvenOdd] {
            // A ring and a bowl with filled interiors between edge tiles.
            let ring = [
                circle(300.3, 290.0, 280.0, 360, true, 1),
                circle(300.3, 290.0, 200.5, 300, false, 1),
            ]
            .concat();
            assert_eq!(
                assembled(&ring, 600, 580, false, rule),
                rasterize(600, 580, rule, false, &ring)
            );
            let bowl = bowl(260.0, 20.0, 150.0, 250.7, 120, 1);
            assert_eq!(
                assembled(&bowl, 520, 280, false, rule),
                rasterize(520, 280, rule, false, &bowl)
            );
            // A polygon reaching past the top and bottom of its raster,
            // whose walks are clipped to its rows, single-sampled and
            // supersampled, a triangle wholly above it, and a polygon
            // reaching past its left and right sides, wholly left of it in
            // some tile rows.
            for factor in [1, 4] {
                let (w, h) = (300 * 256 * factor, 200 * 256 * factor);
                let mut past = polygon(&[
                    [10 * 256 * factor, 50 * 256 * factor],
                    [150 * 256 * factor, -70 * 256 * factor],
                    [w - 5 * 256 * factor, 120 * 256 * factor],
                    [170 * 256 * factor, h + 60 * 256 * factor],
                ]);
                past.extend(polygon(&[
                    [10 * 256 * factor, -900 * 256 * factor],
                    [290 * 256 * factor, -300 * 256 * factor],
                    [30 * 256 * factor, -100 * 256 * factor],
                ]));
                past.extend(polygon(&[
                    [-40 * 256 * factor, 20 * 256 * factor],
                    [w + 25 * 256 * factor, 60 * 256 * factor],
                    [120 * 256 * factor, 110 * 256 * factor],
                    [-3 * 256 * factor, 150 * 256 * factor],
                    [-70 * 256 * factor, 90 * 256 * factor],
                ]));
                let supersample = factor == 4;
                assert_eq!(
                    assembled(&past, 300, 200, supersample, rule),
                    rasterize(300, 200, rule, supersample, &past)
                );
            }
            // Overlapping circles, supersampled.
            let pair = [
                circle(130.0, 150.0, 120.0, 200, true, 4),
                circle(250.0, 150.4, 120.0, 200, true, 4),
            ]
            .concat();
            assert_eq!(
                assembled(&pair, 380, 300, true, rule),
                rasterize(380, 300, rule, true, &pair)
            );
        }
    }

    /// Every printable ASCII glyph of the bundled faces at 300 to 600 px
    /// per em, its pen on and off the grid, drawn as strips and spans into
    /// rows wider than its raster equals its whole raster filled as one
    /// job by the scalar reference, bit for bit, single-sampled and
    /// supersampled, and leaves the rows' padding as it was.
    #[test]
    fn draws_real_glyphs_as_their_whole_raster_fills() {
        use crate::face::{FaceInstance, Scratch};
        use crate::fit::Mode;
        use crate::raster::{Job, accumulate, resolve};
        const PAD: usize = 7;
        let (mut scratch, mut lines) = (Scratch::default(), Vec::new());
        let (mut cpu, mut tiling, mut cells) =
            (CpuRasterizer::default(), Tiling::default(), Vec::new());
        let mut drawn = [0; 2];
        for face in crate::test_fonts::bundled() {
            let instance = FaceInstance::new(face, &[]);
            for glyph in ('!'..='~').filter_map(|c| instance.glyph(c)) {
                for (size, phase) in [
                    (300.0, [0.0, 0.0]),
                    (451.5, [0.25, 0.5]),
                    (600.0, [0.75, 0.0]),
                ] {
                    lines.clear();
                    let Some(raster) =
                        instance.raster(glyph, size, phase, Mode::None, &mut scratch, &mut lines)
                    else {
                        continue;
                    };
                    let (width, height) = (raster.raster.width, raster.raster.height);
                    let supersample = raster.overlap;
                    let job = Job {
                        width,
                        height,
                        rule: FillRule::NonZero,
                        supersample,
                        winding: 0,
                        lines: 0..0,
                        walks: 0..0,
                        cells: 0,
                        coverage: 0,
                        sequence: 0,
                    };
                    cells.clear();
                    cells.resize(job.stride() as usize * job.rows() as usize, 0);
                    for line in &lines {
                        if let Some(walk) = Walk::new(line, [0, 0], job.rows()) {
                            accumulate(&walk, job.stride() as i32, &mut cells);
                        }
                    }
                    let (width, height) = (width as usize, height as usize);
                    let mut whole = vec![0u8; width * height];
                    resolve(&job, &cells, &mut whole, width);
                    tiling.build(
                        &lines,
                        job.width,
                        job.height,
                        supersample,
                        FillRule::NonZero,
                    );
                    let stride = width + PAD;
                    let mut strips = vec![0x5a; stride * height];
                    for row in strips.chunks_mut(stride) {
                        row[..width].fill(0);
                    }
                    tiling.draw(&mut cpu, &mut strips, stride);
                    for (y, row) in strips.chunks(stride).enumerate() {
                        assert!(
                            row[..width] == whole[y * width..][..width],
                            "glyph {glyph} at {size} px, row {y}"
                        );
                        assert!(row[width..].iter().all(|&v| v == 0x5a));
                    }
                    drawn[usize::from(supersample)] += 1;
                }
            }
        }
        assert!(drawn[0] > 0 && drawn[1] > 0, "{drawn:?}");
    }

    #[test]
    fn fills_the_gaps_inside_a_ring_and_leaves_its_hole() {
        // Squares of 200 and 100 px, the inner running the other way,
        // their edges on tile boundaries.
        let outer = polygon(&[
            [0, 0],
            [200 * 256, 0],
            [200 * 256, 200 * 256],
            [0, 200 * 256],
        ]);
        let inner = polygon(&[
            [48 * 256, 48 * 256],
            [48 * 256, 160 * 256],
            [160 * 256, 160 * 256],
            [160 * 256, 48 * 256],
        ]);
        let mut tiling = Tiling::default();
        tiling.build(&[outer, inner].concat(), 200, 200, false, FillRule::NonZero);
        // Tile row 5, through the hole: edge tiles at columns 0, 3, 10, and
        // 12, the last clamped to the raster's 13 columns.
        let strips: Vec<(u32, u32, i32)> = tiling
            .strips
            .iter()
            .filter(|strip| strip.row == 5)
            .map(|strip| (strip.column, strip.tiles, strip.winding))
            .collect();
        assert_eq!(strips, [(0, 1, 0), (3, 1, -1), (10, 1, 0), (12, 1, -1)]);
        let spans: Vec<(u32, u32)> = tiling
            .spans
            .iter()
            .filter(|span| span.row == 5)
            .map(|span| (span.column, span.tiles))
            .collect();
        assert_eq!(spans, [(1, 2), (11, 1)]);
        // Tile row 0 holds the top edge along its whole width: one strip.
        assert_eq!(
            tiling.strips.iter().filter(|strip| strip.row == 0).count(),
            1
        );
    }

    #[test]
    fn bins_a_line_into_the_tiles_it_touches() {
        // From (5, 3) px to (40, 37) px: tile rows 0 to 2, each a run.
        let line = Line {
            x0: 5 * 256,
            y0: 3 * 256,
            x1: 40 * 256,
            y1: 37 * 256,
        };
        let back = Line {
            x0: line.x1,
            y0: line.y1,
            x1: line.x0,
            y1: line.y0,
        };
        let mut tiling = Tiling::default();
        tiling.build(&[line, back], 48, 48, false, FillRule::NonZero);
        let runs: Vec<(u32, u32, u32)> = tiling
            .strips
            .iter()
            .map(|strip| (strip.row, strip.column, strip.tiles))
            .collect();
        // x is 18,4 px at y 16 and 34,9 px at y 32.
        assert_eq!(runs, [(0, 0, 2), (1, 1, 2), (2, 2, 1)]);
        assert!(tiling.strips.iter().all(|strip| strip.winding == 0));
        assert!(tiling.spans.is_empty());
    }

    #[test]
    fn parts_strips_of_rows_that_meet_at_the_last_column() {
        // 512 px wide, 32 columns, all the bits their keys' columns take:
        // tile row 0 runs to the last column, past the raster's right
        // side, and tile row 1 starts at the first, past its left.
        let line = |x0: i32, y0: i32, x1: i32, y1: i32| Line {
            x0: x0 * 256,
            y0: y0 * 256,
            x1: x1 * 256,
            y1: y1 * 256,
        };
        let lines = [line(100, 5, 600, 6), line(-50, 20, 10, 21)];
        let mut tiling = Tiling::default();
        tiling.build(&lines, 512, 48, false, FillRule::NonZero);
        let strips: Vec<(u32, u32, u32)> = tiling
            .strips
            .iter()
            .map(|strip| (strip.row, strip.column, strip.tiles))
            .collect();
        assert_eq!(strips, [(0, 6, 26), (1, 0, 1)]);
    }

    #[test]
    fn sorts_the_keys_of_the_largest_raster_and_draws_nothing_past_it() {
        let line = |x0: i32, y0: i32, x1: i32, y1: i32| Line {
            x0: x0 * 256,
            y0: y0 * 256,
            x1: x1 * 256,
            y1: y1 * 256,
        };
        let side = MAX_RASTER as i32;
        let lines = [
            line(side - 8, side - 9, side - 7, side - 6),
            line(side - 6, side - 9, side - 5, side - 6),
            line(200, 20, 201, 21),
            line(100, 5, 101, 6),
        ];
        let strips = |tiling: &Tiling| -> Vec<(u32, u32, u32)> {
            (tiling.strips.iter())
                .map(|strip| (strip.row, strip.column, strip.tiles))
                .collect()
        };
        // MAX_RASTER a side: 65.536 tile rows and columns, whose keys take
        // all 32 bits, the last tile's sorting after the first rows'.
        let mut tiling = Tiling::default();
        let last = MAX_RASTER / TILE - 1;
        for supersample in [false, true] {
            let factor = if supersample { 4 } else { 1 };
            let scaled = lines.map(|l| Line {
                x0: l.x0 * factor,
                y0: l.y0 * factor,
                x1: l.x1 * factor,
                y1: l.y1 * factor,
            });
            let (width, height) = (MAX_RASTER, MAX_RASTER);
            tiling.build(&scaled, width, height, supersample, FillRule::NonZero);
            assert_eq!(strips(&tiling), [(0, 6, 1), (1, 12, 1), (last, last, 1)]);
        }
        // Past it either way, as 400.000 × 2.097.153 px, whose 131.073
        // tile rows and 25.000 columns would wrap the keys, it takes no
        // strips or spans and counts no work, so it draws nothing.
        let mut image = vec![0x5a; 64];
        for (width, height) in [(400_000, 2_097_153), (MAX_RASTER + 1, 64)] {
            tiling.build(&lines, width, height, false, FillRule::NonZero);
            assert!(tiling.strips.is_empty() && tiling.spans.is_empty());
            tiling.draw(&mut CpuRasterizer::default(), &mut image, 0);
            let work = fill_work(&lines, width, height, true, FillRule::NonZero, &mut tiling);
            assert_eq!(work, 0);
            assert!(tiling.strips.is_empty() && tiling.walks.is_empty());
        }
        assert!(image.iter().all(|&v| v == 0x5a));
    }

    #[test]
    fn sorts_hits_by_row_then_column() {
        let hit = |row: u32, first: u32, walk| Hit {
            key: row << 9 | first,
            last: first,
            cover: 0,
            walk,
        };
        let mut hits = vec![
            hit(3, 300, 0),
            hit(0, 7, 1),
            hit(3, 2, 2),
            hit(1, 0x1ff, 3),
            hit(0, 1, 4),
            hit(0, 7, 5),
        ];
        let n = hits.len();
        radix_sort(
            &mut hits,
            &mut Vec::new(),
            &mut Vec::new(),
            n,
            3 << 9 | 0x1ff,
        );
        let keys: Vec<(u32, u32, u32)> = hits
            .iter()
            .map(|hit| (hit.key >> 9, hit.key & 0x1ff, hit.walk))
            .collect();
        assert_eq!(
            keys,
            [
                (0, 1, 4),
                (0, 7, 1),
                (0, 7, 5),
                (1, 0x1ff, 3),
                (3, 2, 2),
                (3, 300, 0)
            ]
        );
    }
}
