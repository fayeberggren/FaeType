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
use super::raster::{CROSSING, CpuRasterizer, FillRule, Line, SUPERSAMPLE, UNIT, resolve_work};

/// A tile's side in pixels.
pub const TILE: u32 = 16;

/// The frame's strip page: one R8 page of 2048 × 2048 pixels, 128 × 128
/// tiles.
pub const STRIP_PAGE: u32 = 2048;
pub const PAGE_TILES: u32 = (STRIP_PAGE / TILE) * (STRIP_PAGE / TILE);

/// A run of consecutive edge tiles in one tile row: its first tile
/// column, its tiles, the winding left of it, and its lines' range in
/// [`Tiling::lines`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Strip {
    pub row: u32,
    pub column: u32,
    pub tiles: u32,
    pub winding: i32,
    pub lines: Range<u32>,
}

/// A gap between two strips that the fill rule fills.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub row: u32,
    pub column: u32,
    pub tiles: u32,
}

/// A line's hit on one tile row: the columns it touches there, the cover
/// it adds over the row, signed, in raster units, and the line.
#[derive(Clone, Copy, Debug)]
struct Hit {
    row: u32,
    first: u32,
    last: u32,
    cover: i32,
    line: u32,
}

impl Hit {
    /// Its row then its first column, the column in the low `bits`.
    fn key(&self, bits: u32) -> u32 {
        self.row << bits | self.first
    }
}

/// A path's strips and spans. It keeps its allocations across paths.
#[derive(Debug, Default)]
pub struct Tiling {
    pub strips: Vec<Strip>,
    pub spans: Vec<Span>,
    /// Each strip's lines in turn.
    pub lines: Vec<Line>,
    /// The raster it was built for: its sides in pixels, whether it
    /// supersamples, and its fill rule.
    width: u32,
    height: u32,
    supersample: bool,
    rule: FillRule,
    hits: Vec<Hit>,
    sorted: Vec<Hit>,
}

/// ⌊`n` / `d`⌋ for `d` > 0, in `i64`.
fn floor(n: i64, d: i64) -> i64 {
    n.div_euclid(d)
}

/// The bits a value up to `max` takes. O(1).
fn bits(max: u32) -> u32 {
    u32::BITS - max.leading_zeros()
}

impl Tiling {
    /// Empties its strips, spans, and lines, and forgets its raster,
    /// keeping its allocations.
    pub fn clear(&mut self) {
        self.strips.clear();
        self.spans.clear();
        self.lines.clear();
        (self.width, self.height) = (0, 0);
    }

    /// Tiles `lines`, in raster units relative to the corner of a `width`
    /// × `height` pixel raster, four times as large when `supersample`,
    /// into strips and the spans `rule` fills. O(l + h + s) for l lines, h
    /// tile rows they cross, and s strips and spans.
    pub fn build(
        &mut self,
        lines: &[Line],
        width: u32,
        height: u32,
        supersample: bool,
        rule: FillRule,
    ) {
        self.clear();
        self.hits.clear();
        (self.width, self.height) = (width, height);
        (self.supersample, self.rule) = (supersample, rule);
        let factor = if supersample { SUPERSAMPLE } else { 1 };
        // A tile's side in raster units, a power of two, so a floor
        // division by it is a shift.
        let shift = (TILE * factor * UNIT as u32).trailing_zeros();
        let side = 1i64 << shift;
        let columns = width.div_ceil(TILE);
        let rows = height.div_ceil(TILE);
        if columns == 0 || rows == 0 {
            return;
        }
        let column = |x: i64| (x >> shift).clamp(0, i64::from(columns) - 1) as u32;
        for (index, line) in lines.iter().enumerate() {
            let (x0, y0, x1, y1) = (
                i64::from(line.x0),
                i64::from(line.y0),
                i64::from(line.x1),
                i64::from(line.y1),
            );
            if y0 == y1 {
                let row = y0 >> shift;
                if (0..i64::from(rows)).contains(&row) {
                    self.hits.push(Hit {
                        row: row as u32,
                        first: column(x0.min(x1)),
                        last: column(x0.max(x1)),
                        cover: 0,
                        line: index as u32,
                    });
                }
                continue;
            }
            let (dir, xa, ya, xb, yb) = if y1 > y0 {
                (1, x0, y0, x1, y1)
            } else {
                (-1, x1, y1, x0, y0)
            };
            // x at `y` on the line, rounded down to a whole unit, which
            // finds the same tile as the exact value; a row's bottom is the
            // next one's top.
            let x_at = |y: i64| xa + floor((y - ya) * (xb - xa), yb - ya);
            let first = (ya >> shift).max(0);
            let last = (((yb - 1) >> shift) + 1).min(i64::from(rows));
            let mut top = (first * side).max(ya);
            let mut a = x_at(top);
            for row in first..last {
                let bottom = ((row + 1) * side).min(yb);
                let b = x_at(bottom);
                self.hits.push(Hit {
                    row: row as u32,
                    first: column(a.min(b)),
                    last: column(a.max(b)),
                    cover: (dir * (bottom - top)) as i32,
                    line: index as u32,
                });
                (top, a) = (bottom, b);
            }
        }
        radix_sort(
            &mut self.hits,
            &mut self.sorted,
            bits(columns - 1),
            rows - 1,
        );
        // Merge touching runs into strips, and fill the gaps between them.
        let mut start = 0;
        let mut cover = 0i64;
        while start < self.hits.len() {
            let row = self.hits[start].row;
            if start == 0 || self.hits[start - 1].row != row {
                cover = 0;
            }
            let mut end = start;
            let mut last = self.hits[start].last;
            let mut added = 0i64;
            while end < self.hits.len()
                && self.hits[end].row == row
                && self.hits[end].first <= last + 1
            {
                last = last.max(self.hits[end].last);
                added += i64::from(self.hits[end].cover);
                end += 1;
            }
            let first = self.hits[start].first;
            let winding = (cover / side) as i32;
            let before = self.strips.last().filter(|previous| previous.row == row);
            if let Some(previous) = before.filter(|_| filled(winding, rule)) {
                let column = previous.column + previous.tiles;
                self.spans.push(Span {
                    row,
                    column,
                    tiles: first - column,
                });
            }
            let lines_start = self.lines.len() as u32;
            self.lines.extend(
                self.hits[start..end]
                    .iter()
                    .map(|hit| lines[hit.line as usize]),
            );
            self.strips.push(Strip {
                row,
                column: first,
                tiles: last - first + 1,
                winding,
                lines: lines_start..self.lines.len() as u32,
            });
            cover += added;
            start = end;
        }
    }

    /// Draws its strips and spans into `out`, the R8 coverage of the raster
    /// it was built for, its rows `stride` bytes apart from the raster's
    /// top-left pixel: each strip through `cpu` as one job from its gap's
    /// winding, clipped to the raster, and each span at full coverage. Where
    /// a strip or span lies, `out` takes the coverage of filling the whole
    /// raster as one job, bit for bit; the pixels between them, which the
    /// path leaves uncovered, are left as they were, so a zeroed `out`
    /// holds the whole raster's coverage. O(l + c + p) for l lines of its
    /// strips, c cells they cross, and p pixels of their tiles and its
    /// spans.
    ///
    /// # Panics
    ///
    /// When `stride` is less than the raster's width, or `out` holds fewer
    /// rows than its height.
    pub fn draw(&self, cpu: &mut CpuRasterizer, out: &mut [u8], stride: usize) {
        let (width, height) = (self.width as usize, self.height as usize);
        if width == 0 || height == 0 {
            return;
        }
        assert!(
            stride >= width && out.len() >= (height - 1) * stride + width,
            "a {width} × {height} raster takes rows of at least its width"
        );
        let factor = if self.supersample {
            SUPERSAMPLE as i32
        } else {
            1
        };
        let side = TILE as i32 * factor * UNIT;
        let tile = TILE as usize;
        let mut tiles = Vec::new();
        for strip in &self.strips {
            let lines = &self.lines[strip.lines.start as usize..strip.lines.end as usize];
            let wide = (strip.tiles * TILE) as usize;
            tiles.clear();
            tiles.resize(wide * tile, 0);
            cpu.fill(
                strip.tiles * TILE,
                TILE,
                self.rule,
                self.supersample,
                strip.winding,
                lines,
                [strip.column as i32 * side, strip.row as i32 * side],
                &mut tiles,
                wide,
            );
            let (x, y) = (strip.column as usize * tile, strip.row as usize * tile);
            let columns = wide.min(width - x);
            for row in 0..tile.min(height - y) {
                out[(y + row) * stride + x..][..columns]
                    .copy_from_slice(&tiles[row * wide..][..columns]);
            }
        }
        for span in &self.spans {
            let (x, y) = (span.column as usize * tile, span.row as usize * tile);
            let columns = (span.tiles as usize * tile).min(width - x);
            for row in y..(y + tile).min(height) {
                out[row * stride + x..][..columns].fill(255);
            }
        }
    }
}

/// The work of filling `lines`, in raster units from the corner of a
/// `width` × `height` pixel raster and four times as large when
/// `supersample`, as the path renderer fills it, besides walking each line
/// once ([`crate::raster::line_work`]): one job of the raster's cells,
/// `tiling` left empty, when both its sides fit an atlas entry
/// ([`MAX_ENTRY`]), even where it draws as strips, which take at most the
/// walk and 2²⁰ cells more; else the strips `tiling` builds under `rule`
/// for the strip path to draw, [`CROSSING`] for each line a strip walks
/// and the cells of the strips' tiles, which hold 56 bytes or so for each
/// such line. O(1) for a raster that fits an entry, else as for
/// [`Tiling::build`].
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
    let tiles: u64 = tiling
        .strips
        .iter()
        .map(|strip| u64::from(strip.tiles))
        .sum();
    CROSSING * tiling.lines.len() as u64 + tiles * resolve_work(TILE, TILE, supersample)
}

/// Whether winding `winding` is filled under `rule`.
fn filled(winding: i32, rule: FillRule) -> bool {
    match rule {
        FillRule::NonZero => winding != 0,
        FillRule::EvenOdd => winding % 2 != 0,
    }
}

/// Sorts `hits` by row, then first column, stably, in the 8-bit passes of
/// a least-significant-digit radix sort through `scratch` that their keys
/// take, the column in the low `bits` and rows up to `last_row`; a pass
/// whose digit all hits share leaves their order. O(n) for n hits.
fn radix_sort(hits: &mut Vec<Hit>, scratch: &mut Vec<Hit>, bits: u32, last_row: u32) {
    let passes = self::bits(last_row << bits | ((1 << bits) - 1)).div_ceil(8);
    scratch.clear();
    scratch.resize(
        hits.len(),
        Hit {
            row: 0,
            first: 0,
            last: 0,
            cover: 0,
            line: 0,
        },
    );
    for pass in 0..passes {
        let shift = pass * 8;
        let mut counts = [0usize; 257];
        for hit in hits.iter() {
            counts[((hit.key(bits) >> shift) & 0xff) as usize + 1] += 1;
        }
        if counts.contains(&hits.len()) {
            continue;
        }
        for digit in 0..256 {
            counts[digit + 1] += counts[digit];
        }
        for hit in hits.iter() {
            let digit = ((hit.key(bits) >> shift) & 0xff) as usize;
            scratch[counts[digit]] = *hit;
            counts[digit] += 1;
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
        use crate::raster::{Job, Walk, accumulate, resolve};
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
                        walks: 0..0,
                        cells: 0,
                        coverage: 0,
                        sequence: 0,
                    };
                    cells.clear();
                    cells.resize(job.stride() as usize * job.rows() as usize, 0);
                    for line in &lines {
                        if let Some(walk) = Walk::new(line, [0, 0], job.rows(), 0) {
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
        // x is 18.4 px at y 16 and 34.9 px at y 32.
        assert_eq!(runs, [(0, 0, 2), (1, 1, 2), (2, 2, 1)]);
        assert!(tiling.strips.iter().all(|strip| strip.winding == 0));
        assert!(tiling.spans.is_empty());
    }

    #[test]
    fn sorts_hits_by_row_then_column() {
        let hit = |row, first| Hit {
            row,
            first,
            last: first,
            cover: 0,
            line: 0,
        };
        let mut hits = vec![hit(3, 300), hit(0, 7), hit(3, 2), hit(1, 0x1ff), hit(0, 1)];
        radix_sort(&mut hits, &mut Vec::new(), 9, 3);
        let keys: Vec<(u32, u32)> = hits.iter().map(|hit| (hit.row, hit.first)).collect();
        assert_eq!(keys, [(0, 1), (0, 7), (1, 0x1ff), (3, 2), (3, 300)]);
    }
}
