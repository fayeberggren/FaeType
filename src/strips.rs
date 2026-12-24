//! Sparse strips, the path renderer's form for paths larger than the atlas
//! takes or whose geometry changes every frame (`docs/design.md`,
//! Sparse strips).
//!
//! The lines of a path's raster are binned into the 16 × 16 pixel tiles
//! each touches, horizontal lines too, since they part windings inside a
//! tile though they add no cover; each line's hits in one tile row are a
//! run of columns, and the runs are sorted by row and column with a radix
//! sort. Touching runs of a tile row merge into a strip of edge tiles,
//! which the GPU fills as one job whose prefix sums start from the
//! winding of the gap before it. A gap is touched by no line, so its
//! winding is the same in all its pixel rows: the covers of the strips
//! left of it, summed over the tile row's height, divided by that height.
//! A gap whose winding is not 0 is a span, drawn solid. The lines of a
//! [union](crate::overlap) leave some level edges out: where one would
//! part a gap's rows, the covers are no whole number of heights, and the
//! gap joins the strip.

use std::ops::Range;

use super::flatten::Polygons;
use super::raster::{Figure, Raster, UNIT, Walk};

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

/// A gap between two strips that the path fills.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub row: u32,
    pub column: u32,
    pub tiles: u32,
}

/// A tile's side in raster units as a shift: a power of two, so a floor
/// division by it is a shift.
const SHIFT: u32 = (TILE * UNIT as u32).trailing_zeros();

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
    /// ones, each clipped to the strip's tile row once, relative to the
    /// strip's top-left corner.
    pub walks: Vec<Walk>,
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

/// A raster's tiles as binning keys them.
#[derive(Clone, Copy)]
struct Grid {
    columns: u32,
    rows: u32,
}

impl Grid {
    /// The column of tiles x lies in, the last for the raster's right side.
    /// O(1).
    #[inline(always)]
    fn column(self, x: i32) -> u32 {
        (x >> SHIFT).min(self.columns as i32 - 1) as u32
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

/// Writes the hits of the lines of `polylines`, which lie within the raster,
/// on the tile rows of `grid` they cross into `hits` from the first, in the
/// order of the lines, and each line's walk within each row, relative to the
/// row's left end, into `clips` at the hit's index, growing both as they
/// fill; returns the number of hits. O(p + h) for p points and h hits.
fn bin(polylines: &Polygons, grid: Grid, hits: &mut Vec<Hit>, clips: &mut Vec<Walk>) -> usize {
    let mut n = 0;
    for polyline in polylines.contours() {
        let mut at = (0, n);
        n = loop {
            let room = hits.len().min(clips.len());
            match bin_within(polyline, grid, &mut hits[..room], &mut clips[..room], at) {
                Ok(n) => break n,
                Err(full) => at = full,
            }
            let len = (2 * room).max(64);
            hits.resize(hits.len().max(len), Hit::default());
            clips.resize(clips.len().max(len), Walk::default());
        };
    }
    n
}

/// [`bin`] of the lines of one polyline from point `index` and hit `n` into
/// `hits` and `clips`, of the same length: the number of hits, or where they
/// filled, the indices of the line that did not fit and of its first hit.
/// O(p + h) for p points and h hits.
fn bin_within(
    polyline: &[[i32; 2]],
    grid: Grid,
    hits: &mut [Hit],
    clips: &mut [Walk],
    (mut index, mut n): (usize, usize),
) -> Result<usize, (usize, usize)> {
    let clips = &mut clips[..hits.len()];
    while let Some(&[from, to]) = polyline[index..].first_chunk() {
        let up = to[1] < from[1];
        let ([xa, ya], [xb, yb]) = if up { (to, from) } else { (from, to) };
        let row = ya >> SHIFT;
        if ya == yb || row == (yb - 1) >> SHIFT {
            // Within one tile row, its walk the line itself, unless it is
            // horizontal, as one on the raster's lower side is, which touches
            // no tile.
            if (row as u32) < grid.rows {
                let (Some(hit), Some(clip)) = (hits.get_mut(n), clips.get_mut(n)) else {
                    return Err((index, n));
                };
                let (a, b) = (grid.column(xa), grid.column(xb));
                if ya == yb {
                    *hit = grid.hit(row, a, b, 0, NO_WALK);
                } else {
                    *hit = grid.hit(row, a, b, to[1] - from[1], n as u32);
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
        } else {
            let end = n + (((yb - 1) >> SHIFT) + 1 - row) as usize;
            let (Some(into), Some(walks)) = (hits.get_mut(n..end), clips.get_mut(n..end)) else {
                return Err((index, n));
            };
            cross([from, to], row, grid, into, walks, n as u32);
            n = end;
        }
        index += 1;
    }
    Ok(n)
}

/// The hits of a line that crosses tile rows on each of them, from `first`,
/// one for each of `hits`, and their walks into `clips`, their indices from
/// `walk`: from where it enters each row to where it leaves it. Its x where
/// it enters each row after the first is exact, xa + ⌊(y − ya) dx / dy⌋ and
/// the remainder; its floor finds the same tile as the exact value, and a
/// row's bottom is the next one's top. O(h) for its h hits.
fn cross(
    [from, to]: [[i32; 2]; 2],
    first: i32,
    grid: Grid,
    hits: &mut [Hit],
    clips: &mut [Walk],
    walk: u32,
) {
    let up = to[1] < from[1];
    let ([xa, ya], [xb, yb]) = if up { (to, from) } else { (from, to) };
    let (dir, tag) = if up { (-1, Walk::UP) } else { (1, 0) };
    let (dx, dy) = (i64::from(xb) - i64::from(xa), i64::from(yb) - i64::from(ya));
    let mut enters = (ya, xa, 0);
    for ((hit, clip), (row, walk)) in hits.iter_mut().zip(clips).zip((first..).zip(walk..)) {
        let (oy, below) = (row << SHIFT, (row + 1) << SHIFT);
        // Where it leaves: at its end, or at the row's bottom.
        let (end, x, r) = if yb <= below {
            (yb, xb, 0)
        } else {
            let across = (i64::from(below) - i64::from(ya)) * dx;
            // `dy`, at least 1, so that the divisions check for neither zero
            // nor overflow.
            let x = i64::from(xa) + across.div_euclid(dy.max(1));
            (below, x as i32, across.rem_euclid(dy.max(1)) as i32)
        };
        let (start, start_x, start_r) = std::mem::replace(&mut enters, (end, x, r));
        let (a, b) = (grid.column(start_x), grid.column(x));
        *hit = grid.hit(row, a, b, dir * (end - start), walk);
        *clip = Walk {
            xa,
            ya: ya - oy,
            xb,
            yb: yb - oy,
            start_y: start - oy,
            start_x,
            start_r,
            end_y: end - oy,
            tag,
        };
    }
}

/// The bits a value up to `max` takes. O(1).
fn bits(max: u32) -> u32 {
    u32::BITS - max.leading_zeros()
}

impl Tiling {
    /// Empties its strips, spans, and walks, keeping its allocations.
    pub fn clear(&mut self) {
        self.strips.clear();
        self.spans.clear();
        self.walks.clear();
        self.count = 0;
    }

    /// Tiles what `figure` fills into strips and spans, and gives whether it
    /// did: a figure that is drawn [four times as
    /// large](crate::raster::Shape::is_large) has none, as only the CPU draws
    /// it. O(p + h + s) for p points, h tile rows their lines cross, and s
    /// strips and spans.
    #[must_use]
    pub fn build(&mut self, figure: &Figure) -> bool {
        self.clear();
        if figure.shape().is_large() {
            return false;
        }
        let Raster { width, height, .. } = figure.raster();
        let [columns, rows] = [width, height].map(|side| side.div_ceil(TILE));
        if columns == 0 || rows == 0 {
            return true;
        }
        let polylines = figure.shape().polylines();
        self.count = bin(
            polylines,
            Grid { columns, rows },
            &mut self.hits,
            &mut self.clips,
        );
        // The greatest dense key: of a raster of at most MAX_RASTER a side,
        // within 65.536 × 65.536 − 1 (32 bits).
        let max = (u64::from(rows) * u64::from(columns) - 1) as u32;
        radix_sort(
            &mut self.hits,
            &mut self.sorted,
            &mut self.counts,
            self.count,
            max,
        );
        self.merge(columns);
        true
    }

    /// Merges the sorted hits' touching runs of each tile row into strips,
    /// fills the gaps between them, and gathers each strip's walks, moved
    /// to its corner. A gap's winding is the covers of the hits left of it
    /// summed over the row, divided by a tile's side. O(h + s) for h hits and
    /// s strips and spans.
    fn merge(&mut self, columns: u32) {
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
            // last, starts another strip, if the gap between has the same
            // winding in all its rows.
            let whole = (open.before + open.cover) & ((1 << SHIFT) - 1) == 0;
            if hit.key > row_end || whole && hit.key > open.last.saturating_add(1) {
                end = open.close(row, row_start, end, at, &mut self.strips, &mut self.spans);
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
            row,
            row_start,
            end,
            hits.len(),
            &mut self.strips,
            &mut self.spans,
        );
        // Each strip's walks in turn, its range of hits until now.
        self.walks.reserve(hits.len());
        let clips = &self.clips[..self.count];
        for strip in &mut self.strips {
            let ox = (strip.column << SHIFT) as i32;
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
    /// `row_start`: pushes it to `strips`, from the winding of the gap before
    /// it, its range of hits as its walks, and the gap, from column `end`, to
    /// `spans` when its winding is not 0; returns the column after it. O(1).
    #[inline(always)]
    fn close(
        &self,
        row: u32,
        row_start: u32,
        end: u32,
        hits: usize,
        strips: &mut Vec<Strip>,
        spans: &mut Vec<Span>,
    ) -> u32 {
        let first = self.key - row_start;
        // The covers before it over a tile's side: only a strip after
        // another in its row has any, so a filled gap has a strip on either
        // side.
        let winding = (self.before >> SHIFT) as i32;
        if winding != 0 {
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
    use crate::raster::cells::Rasterizer;
    use crate::raster::reference::draw;
    use crate::raster::tests::{bowl, circle, figure, polygon, together};
    use crate::raster::{FillRule, MAX_RASTER};

    /// Checks that `figure`'s strips, each drawn as a job from its gap's
    /// winding, and its spans, full, make the image that its cells draw, bit
    /// for bit. O(w + c + p) for w walks, c cells crossed, and p pixels.
    fn check(tiling: &mut Tiling, cells: &mut Rasterizer, figure: &Figure) {
        assert!(tiling.build(figure));
        let Raster { width, height, .. } = figure.raster();
        let (width, height) = (width as usize, height as usize);
        let mut image = vec![0; width * height];
        let mut put = |row: u32, column: u32, tiles: u32, coverage: &[u8]| {
            let (x, y) = ((column * TILE) as usize, (row * TILE) as usize);
            let wide = (tiles * TILE) as usize;
            for (y, pixels) in (y..height).zip(coverage.chunks(wide)) {
                let columns = wide.min(width - x);
                image[y * width + x..][..columns].copy_from_slice(&pixels[..columns]);
            }
        };
        for strip in &tiling.strips {
            let walks = &tiling.walks[strip.walks.start as usize..strip.walks.end as usize];
            let (size, walks) = ([strip.tiles * TILE, TILE], walks.iter().copied());
            let (_, drawn) = draw(size, strip.winding, FillRule::NonZero, walks);
            put(strip.row, strip.column, strip.tiles, &drawn);
        }
        for span in &tiling.spans {
            let full = vec![255; (span.tiles * TILE * TILE) as usize];
            put(span.row, span.column, span.tiles, &full);
        }
        let mut whole = vec![0; width * height];
        figure.draw(cells, &mut whole, width);
        assert!(image == whole, "{:?}", figure.shape());
    }

    #[test]
    fn matches_the_whole_raster_bit_for_bit() {
        // A ring and a bowl with filled interiors between edge tiles.
        let ring = together(&[
            circle(300.3, 290.0, 280.0, 360, true),
            circle(300.3, 290.0, 200.5, 300, false),
        ]);
        let bowl = bowl(260.0, 20.0, 150.0, 250.7, 120);
        let (mut tiling, mut cells) = (Tiling::default(), Rasterizer::default());
        for figure in [figure(&ring, [600, 580]), figure(&bowl, [520, 280])] {
            check(&mut tiling, &mut cells, &figure);
            assert!(tiling.spans.len() > 20);
        }
    }

    /// Every printable ASCII glyph of the bundled faces at 300 to 600 px
    /// per em, its pen on and off the grid, drawn as strips and spans equals
    /// what its cells draw, bit for bit.
    #[test]
    fn draws_real_glyphs_as_their_cells_do() {
        use crate::face::{FaceInstance, Scratch};
        use crate::fit::Mode;
        let mut scratch = Scratch::default();
        let (mut tiling, mut cells) = (Tiling::default(), Rasterizer::default());
        let mut drawn = 0;
        for face in crate::test_fonts::bundled() {
            let instance = FaceInstance::new(face, &[]);
            for glyph in ('!'..='~').filter_map(|c| instance.glyph(c)) {
                for (size, phase) in [
                    (300.0, [0.0, 0.0]),
                    (451.5, [0.25, 0.5]),
                    (600.0, [0.75, 0.0]),
                ] {
                    if (instance.raster(glyph, size, phase, Mode::None, &mut scratch)).is_none() {
                        continue;
                    }
                    check(&mut tiling, &mut cells, scratch.figure());
                    drawn += 1;
                }
            }
        }
        assert!(drawn > 1000, "{drawn}");
    }

    #[test]
    fn draws_the_lines_of_a_union_as_their_whole_raster_fills() {
        use crate::raster::Path;
        use crate::shader::interpret::Random;
        // Overlapping rectangles and triangles of up to 700 px. Where a line
        // ends inside a tile row, and the level edge that goes on is left
        // out, the winding of the gap beside it differs between the row's
        // pixels.
        let mut random = Random(0x9e37_79b9_7f4a_7c15);
        let (mut figure, mut tiling) = (Figure::default(), Tiling::default());
        let mut cells = Rasterizer::default();
        let (mut filled, mut wide) = (0, 0);
        for round in 0..200 {
            let contours: Vec<Vec<[f32; 2]>> = (0..2 + round % 5)
                .map(|_| {
                    let mut at = || random.below(700 * 4) as f32 / 4.0;
                    let ([a, b], [c, d]) = ([at(), at()], [at(), at()]);
                    if round % 3 == 0 {
                        vec![[a, b], [c, b], [a, d]]
                    } else {
                        vec![[a, b], [c, b], [c, d], [a, d]]
                    }
                })
                .collect();
            let path = Path::new(&contours, true);
            let rule = [FillRule::NonZero, FillRule::EvenOdd][round % 2];
            assert!(path.figure(rule, 1.0, 700.0, &mut figure).is_some());
            check(&mut tiling, &mut cells, &figure);
            filled += tiling.spans.len();
            // More tiles than the lines alone touch.
            let mut next = 0;
            let new = |hit: &Hit| {
                let from = hit.key.max(next);
                next = next.max(hit.last + 1);
                next - from.min(next)
            };
            let touched: u32 = tiling.hits[..tiling.count].iter().map(new).sum();
            let tiles: u32 = tiling.strips.iter().map(|strip| strip.tiles).sum();
            wide += usize::from(tiles > touched);
        }
        assert!(filled > 1000 && wide > 10, "{filled} {wide}");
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
        assert!(tiling.build(&figure(&together(&[outer, inner]), [200, 200])));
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

    /// The strips of `tiling`: the row, first column, and tiles of each. O(s)
    /// for s strips.
    fn strips(tiling: &Tiling) -> Vec<(u32, u32, u32)> {
        let strips = tiling.strips.iter();
        strips.map(|s| (s.row, s.column, s.tiles)).collect()
    }

    #[test]
    fn bins_a_line_into_the_tiles_it_touches() {
        // From (5, 3) px to (40, 37) px and back: tile rows 0 to 2, each a
        // run. x is 18,4 px at y 16 and 34,9 px at y 32.
        let line = polygon(&[[5 * 256, 3 * 256], [40 * 256, 37 * 256]]);
        let mut tiling = Tiling::default();
        assert!(tiling.build(&figure(&line, [48, 48])));
        assert_eq!(strips(&tiling), [(0, 0, 2), (1, 1, 2), (2, 2, 1)]);
        assert!(tiling.strips.iter().all(|strip| strip.winding == 0));
        assert!(tiling.spans.is_empty());
    }

    #[test]
    fn parts_strips_of_rows_that_meet_at_the_last_column() {
        // 512 px wide, 32 columns, all the bits their keys' columns take:
        // tile row 0 runs to the last column, up to the raster's right side,
        // and tile row 1 starts at the first.
        let line = |ends: [[i32; 2]; 2]| polygon(&ends.map(|p| p.map(|v| v * 256)));
        let lines = [line([[100, 5], [512, 6]]), line([[0, 20], [10, 21]])];
        let mut tiling = Tiling::default();
        assert!(tiling.build(&figure(&together(&lines), [512, 48])));
        assert_eq!(strips(&tiling), [(0, 6, 26), (1, 0, 1)]);
    }

    #[test]
    fn sorts_the_keys_of_the_largest_raster() {
        // MAX_RASTER a side: 65.536 tile rows and columns, whose keys take
        // all 32 bits, the last tile's sorting after the first rows'.
        let line = |x: i32, y: i32| polygon(&[[x, y], [x + 1, y + 3]].map(|p| p.map(|v| v * 256)));
        let side = MAX_RASTER as i32;
        let lines = [
            line(side - 8, side - 9),
            line(side - 6, side - 9),
            line(200, 20),
            line(100, 5),
        ];
        let mut tiling = Tiling::default();
        assert!(tiling.build(&figure(&together(&lines), [MAX_RASTER; 2])));
        let last = MAX_RASTER / TILE - 1;
        assert_eq!(strips(&tiling), [(0, 6, 1), (1, 12, 1), (last, last, 1)]);
    }

    #[test]
    fn leaves_what_only_the_cpu_draws() {
        // 400 slivers cross each other, whose union takes too long to find.
        let slivers: Vec<Vec<[f32; 2]>> = (0..400)
            .map(|i| {
                vec![
                    [i as f32, 0.0],
                    [i as f32 + 1.0, 0.0],
                    [400.0 - i as f32, 300.0],
                ]
            })
            .collect();
        let path = crate::raster::Path::new(&slivers, true);
        let (mut tiling, mut large) = (Tiling::default(), Figure::default());
        assert!(
            path.figure(FillRule::NonZero, 1.0, 64.0, &mut large)
                .is_some()
                && large.shape().is_large()
        );
        assert!(!tiling.build(&large) && tiling.strips.is_empty());
        assert_eq!(crate::raster::RasterBatch::default().push(&large), None);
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
