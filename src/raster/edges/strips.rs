//! Sparse strips, for what is larger than the atlas takes or changes every frame
//! (`docs/design.md`, Sparse strips): of a figure's tiles, 16 pixels a side, only
//! those that an edge touches are drawn. Such tiles next to each other are a strip,
//! which the GPU fills as one job. Between strips the winding is the same in every
//! pixel, and where that fills there is a span.
//!
//! Eight pieces at a time are asked, a line of tiles after another along their main
//! axis, between which tiles across they lie there, and how much they add to the
//! winding right of these. A tile that is touched is a bit, so that the strips come
//! out in order and nothing is sorted.

use super::form::FLAT;
use super::gpu::{self, Block};
use super::lanes::{Ints, Lanes, VertFloats, map};
use super::pieces::Placed;
use super::step::{Number, place};
use super::steps::bits;
use super::{Figure, ONE, Shape, at_level};
use crate::raster::{FillRule, Raster};
use crate::simd::Kernel;
use std::ops::Range;

/// A tile's side in pixels.
pub const TILE: u32 = 16;

/// The frame's strip page: one R8 page of 2.048 × 2.048 pixels, 128 × 128 tiles.
pub const STRIP_PAGE: u32 = 2048;
pub const PAGE_TILES: u32 = (STRIP_PAGE / TILE) * (STRIP_PAGE / TILE);

/// A tile's side in 1/1.024 pixel, 2 to the power of `SHIFT`.
const SIDE: i32 = TILE as i32 * ONE;
const SHIFT: i32 = SIDE.trailing_zeros() as i32;

/// Touched tiles next to each other in one row of them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Strip {
    pub row: u32,
    pub column: u32,
    pub tiles: u32,
    /// The winding left of it.
    pub winding: i32,
    /// The place of its last in [`Tiling`]'s `uses`, or [`NONE`].
    last: u32,
}

/// Tiles between two strips that are filled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub row: u32,
    pub column: u32,
    pub tiles: u32,
}

/// What a piece does in a row of tiles.
#[derive(Clone, Copy, Debug)]
struct Hit {
    /// The row's one before it, or [`NONE`].
    before: u32,
    /// 8 times the piece's block and its lane, or [`NONE`] if it changes nothing.
    of: u32,
    /// The columns of tiles it touches, from one to another; none if the first is
    /// the greater.
    first: u32,
    last: u32,
    /// By how much it raises the winding right of it, in 1/1.024 pixel of the
    /// tiles' height, all told.
    cover: i32,
}

const NONE: u32 = u32::MAX;

/// What the hits that begin in a tile add up to, 0 between two rows of tiles, and the
/// strip that has it, if one does.
#[derive(Clone, Copy, Debug, Default)]
struct Tile {
    cover: i64,
    strip: u32,
}

/// The strips and spans of a figure. It keeps its memory from one to the next.
#[derive(Debug, Default)]
pub struct Tiling {
    pub strips: Vec<Strip>,
    pub spans: Vec<Span>,
    /// The pixels that are tiled.
    area: Raster,
    columns: u32,
    pub(super) bounds: [i32; 4],
    pub(super) even_odd: bool,
    /// The pixels in the tiles that may have to be settled.
    pub(super) crossing: [i32; 4],
    pub(super) blocks: Vec<Block>,
    /// For those of a block's pieces that touch a strip, 2⁸ times the strip and a bit
    /// for each; and the block. In the order of the strips' rows.
    pub(super) uses: Vec<[u32; 2]>,
    /// Of each row of tiles the last hit, or [`NONE`].
    rows: Vec<u32>,
    hits: Vec<Hit>,
    /// A row's tiles, and a bit for each that is touched, none between two rows.
    tiles: Vec<Tile>,
    touched: Vec<u64>,
}

impl Tiling {
    /// Makes it the strips and spans of what `figure` fills in `view`, and gives the
    /// pixels that they tile, from the corner of the first tile: those of the
    /// figure's raster in the view. O(p + h + t) for p pieces, h tiles or rows of them
    /// that they pass there, and t tiles / 64 in the rows that they do.
    pub fn build(&mut self, figure: &Figure, view: &Raster) -> Raster {
        let raster = figure.raster;
        let along = |at: [i32; 2], long: [u32; 2]| {
            let first = at[0].max(at[1]);
            let ends = [0, 1].map(|i| i64::from(at[i]) + i64::from(long[i]));
            (
                first,
                (ends[0].min(ends[1]) - i64::from(first)).max(0) as u32,
            )
        };
        let (x, width) = along([raster.x, view.x], [raster.width, view.width]);
        let (y, height) = along([raster.y, view.y], [raster.height, view.height]);
        self.tile(
            Kernel::chosen(),
            &figure.shape,
            Raster {
                x,
                y,
                width,
                height,
            },
        );
        self.area
    }

    /// Makes it the strips and spans of the tiles that cover `area`, at a kernel's level.
    /// O(p + h + t) for p pieces, h tiles or rows of them that they pass there, and t
    /// tiles / 64 in the rows that they touch.
    pub(super) fn tile(&mut self, kernel: Kernel, shape: &Shape, area: Raster) {
        self.strips.clear();
        self.spans.clear();
        self.blocks.clear();
        self.uses.clear();
        self.hits.clear();
        self.rows.clear();
        self.area = area;
        self.bounds = shape.bounds;
        self.even_odd = shape.rule == FillRule::EvenOdd;
        if area.width == 0 || area.height == 0 {
            return;
        }
        let [columns, rows] = [area.width, area.height].map(|side| side.div_ceil(TILE));
        self.columns = columns;
        self.rows.resize(rows as usize, NONE);
        let (width, height) = (columns * TILE, rows * TILE);
        self.crossing = shape.crossing(gpu::sides(&Raster {
            width,
            height,
            ..area
        }));
        self.tiles.resize(columns as usize, Tile::default());
        self.touched.resize(columns.div_ceil(64) as usize, 0);
        at_level!(kernel, l => self.find(l, shape));
        for row in 0..rows {
            if self.rows[row as usize] != NONE {
                self.merge(row);
            }
        }
    }

    /// The pixels of a strip. O(1).
    pub(super) fn area(&self, strip: &Strip) -> Raster {
        Raster {
            x: self.area.x + (strip.column * TILE) as i32,
            y: self.area.y + (strip.row * TILE) as i32,
            width: strip.tiles * TILE,
            height: TILE,
        }
    }

    /// Finds which tiles the pieces of a shape touch. O(p + h).
    #[inline(always)]
    fn find<L: Lanes>(&mut self, l: L, shape: &Shape) {
        let place = shape.place(l);
        let rows = [
            self.area.y,
            self.area.y + (self.rows.len() as u32 * TILE) as i32,
        ];
        let (part, settles) = (self.area != shape.pixels(), gpu::holds(self.crossing));
        for mut placed in (0..place.len()).filter_map(|at| place.eight(at, part)) {
            if part {
                placed.some = placed.within(l, rows);
            }
            if placed.some == 0 {
                continue;
            }
            let (block, first) = (gpu::block(l, &placed), 8 * self.blocks.len() as u32);
            let before_hits = self.hits.len();
            let kinds = placed.kinds();
            for i in bits(kinds.upright.into()) {
                let [from, to, x] = map([0, 1, 2], |k| block[k][i] as i32);
                self.upright([from, to], x, block[5][i] & 1 != 0, first + i as u32);
            }
            // Level lines change nothing, but the winding above one and that below it
            // differ.
            for i in bits(kinds.level.into()) {
                let [from, to, y] = map([0, 1, 2], |k| block[k][i] as i32);
                self.level([from, to], y, if settles { first + i as u32 } else { NONE });
            }
            let others = kinds.steep | kinds.flat;
            if others != 0 {
                self.slanted(l, &placed, &block, others.into(), first);
            }
            if self.hits[before_hits..]
                .iter()
                .any(|hit| hit.first <= hit.last && hit.of != NONE)
            {
                self.blocks.push(block);
            } else {
                for hit in &mut self.hits[before_hits..] {
                    hit.of = NONE;
                }
            }
        }
    }

    /// Finds the rows of tiles that an upright line passes. O(h) for h of them.
    fn upright(&mut self, [from, to]: [i32; 2], x: i32, turned: bool, of: u32) {
        let x = x.max(self.bounds[0] * ONE).min(self.bounds[2] * ONE);
        let column = (x - self.area.x * ONE) >> SHIFT;
        let top = self.area.y * ONE;
        let (from, to) = (
            (from - top).max(0),
            (to - top).min(self.rows.len() as i32 * SIDE),
        );
        for row in from >> SHIFT..(to + SIDE - 1) >> SHIFT {
            let long = to.min((row + 1) * SIDE) - from.max(row * SIDE);
            self.hit(row, [column; 2], if turned { -long } else { long }, of);
        }
    }

    /// Finds the tiles that a level line passes, unless it runs between two rows of
    /// them. O(1).
    fn level(&mut self, ends: [i32; 2], y: i32, of: u32) {
        let y = y - self.area.y * ONE;
        if y % SIDE != 0 && (0..self.rows.len() as i32).contains(&(y >> SHIFT)) {
            let [first, last] = [ends[0], ends[1] - 1].map(|v| (v - self.area.x * ONE) >> SHIFT);
            self.hit(y >> SHIFT, [first, last], 0, of);
        }
    }

    /// Finds the tiles that those of a block's pieces touch that `some` has a bit for,
    /// steep ones and flat ones: none is longer than [`LONG`](super::pieces::LONG),
    /// so it takes O(1).
    #[inline(always)]
    fn slanted<L: Lanes>(
        &mut self,
        l: L,
        placed: &Placed<L>,
        block: &Block,
        some: u32,
        first: u32,
    ) {
        let (p, flat) = (&placed.p, placed.notes.flat());
        // All that follows counts from the first tile's corner.
        #[inline(always)]
        fn either<L: Lanes>(l: L, flat: L::I, steep: i32, of_flat: i32) -> L::I {
            l.wholes(steep).or(l.wholes(of_flat), flat)
        }
        #[inline(always)]
        fn far<L: Lanes>(l: L, v: L::I) -> L::F {
            l.floats(v.max(l.wholes(0) - v))
        }
        let (left, top) = (self.area.x * ONE, self.area.y * ONE);
        let (along, across) = (either(l, flat, top, left), either(l, flat, left, top));
        let (rows, columns) = (self.rows.len() as i32, self.columns as i32);
        let (from, to) = (p[0] - along, p[1] - along);
        let [x0, y0, x1, y1] = self.bounds;
        let least = either(l, flat, x0 * ONE, y0 * ONE) - across;
        let most = either(l, flat, x1 * ONE, y1 * ONE) - across;
        // A parabola's middle lies an eighth of how sharply it bends times the square
        // of its length off the line between its ends, and a cubic's nearer than one's
        // that bends as it does at most. A step may round by a little more.
        let long = far(l, to - from);
        let bend = far(l, p[6]) + far(l, p[7]) * (long * l.all(0.5f32.powi(13)) + l.all(0.25));
        let within = long.min(l.all(SIDE as f32));
        let bulge = bend * (within * within) * l.all(3.0 * 0.5f32.powi(36));
        let more = bulge.min(l.all(SIDE as f32 * 64.0)).whole() + l.wholes(3);

        let to = to.min(either(l, flat, rows * SIDE, columns * SIDE));
        let start = from.down::<SHIFT>().up::<SHIFT>();
        // Steep ones have nothing to say above the tiles.
        let mut start = start.max(l.wholes(0)).or(start, flat);
        let mut near = (place(p, (start + along).down::<10>()) - across)
            .max(least)
            .min(most);
        loop {
            let some = some & to.above(start).signs();
            if some == 0 {
                break;
            }
            let next = start + l.wholes(SIDE);
            let far = (place(p, (next + along).down::<10>()) - across)
                .max(least)
                .min(most);
            let low = (near.min(far) - more).max(least);
            let high = (near.max(far) + more).min(most);
            let firsts = low.down::<SHIFT>();
            let lasts = (high - l.wholes(1)).down::<SHIFT>().max(firsts);
            let long = (to.min(next) - from.max(start)).array();
            let lines = start.down::<SHIFT>().array();
            let [firsts, lasts, a, b] = map([firsts, lasts, near, far], Ints::array);
            for i in bits(some) {
                let (line, of) = (lines[i], first + i as u32);
                let sign = 1 - 2 * (block[5][i] as i32 & 1);
                if block[8][i] as i32 & FLAT == 0 {
                    self.hit(line, [firsts[i], lasts[i]], sign * long[i], of);
                    continue;
                }
                for row in firsts[i].max(0)..=lasts[i].min(rows - 1) {
                    let share = |y: i32| (y - row * SIDE).clamp(0, SIDE);
                    self.hit(row, [line; 2], sign * (share(b[i]) - share(a[i])), of);
                }
            }
            (near, start) = (far, next);
        }
    }

    /// Adds what a piece does in some tiles of a row. O(1).
    #[inline(always)]
    fn hit(&mut self, row: i32, [first, last]: [i32; 2], cover: i32, of: u32) {
        if first >= self.columns as i32 {
            return;
        }
        // One that passes the row left of all tiles changes each of its pixels'
        // rows alike. Any other there counts in the first tile, as it does in the
        // light.
        let (first, last) = if last < 0 && cover.abs() == SIDE {
            (1, 0)
        } else {
            (
                first.max(0) as u32,
                (last.max(0) as u32).min(self.columns - 1),
            )
        };
        let own = self.hits.len() as u32;
        let before = std::mem::replace(&mut self.rows[row as usize], own);
        self.hits.push(Hit {
            before,
            of,
            first,
            last,
            cover,
        });
    }

    /// Makes the strips and spans of a row of tiles from its hits. O(h + t) for h of
    /// them and t tiles that they touch, and t / 64 for all tiles.
    fn merge(&mut self, row: u32) {
        let (hits, own) = (&self.hits[..], self.rows[row as usize]);
        let (tiles, touched) = (&mut self.tiles[..], &mut self.touched[..]);
        // Of all left of a tile.
        let mut cover = 0i64;
        let mut at = own;
        while let Some(hit) = hits.get(at as usize) {
            at = hit.before;
            if hit.first > hit.last {
                cover += i64::from(hit.cover);
                continue;
            }
            tiles[hit.first as usize].cover += i64::from(hit.cover);
            set(touched, hit.first..hit.last + 1);
        }
        let first_strip = self.strips.len();
        let mut borders = Borders {
            words: touched.iter_mut(),
            from: 0,
            before: 0,
            left: 0,
        };
        let mut end = 0;
        loop {
            let column = borders.next().unwrap_or(self.columns);
            let winding = (cover >> SHIFT) as i32;
            if column > end {
                debug_assert!(
                    cover == i64::from(winding) << SHIFT,
                    "a gap whose rows differ: {cover}"
                );
                let odd = winding % 2 != 0;
                if odd || winding != 0 && !self.even_odd {
                    self.spans.push(Span {
                        row,
                        column: end,
                        tiles: column - end,
                    });
                }
            }
            if column == self.columns {
                break;
            }
            end = borders.next().unwrap_or(self.columns);
            let strip = self.strips.len() as u32;
            for tile in &mut tiles[column as usize..end as usize] {
                cover += std::mem::replace(tile, Tile { cover: 0, strip }).cover;
            }
            self.strips.push(Strip {
                row,
                column,
                tiles: end - column,
                winding,
                last: NONE,
            });
        }
        // If strip 0 starts at column 0 (`known = false`), any flat piece added to
        // strip 0's `uses` is re-accumulated from `x < 0` on the GPU. Subtract any
        // full-row left-of-tile-0 winding that piece contributed to `strip0.winding`
        // so it is not counted twice.
        let strip0 = self
            .strips
            .get(first_strip)
            .filter(|strip| strip.column == 0)
            .map(|_| first_strip);
        let mut cur_block = NONE;
        let mut left_windings = [0i32; 8];
        let mut left_mask = 0u8;
        let flush_left =
            |strips: &mut [Strip], uses: &[[u32; 2]], block: u32, windings: &[i32; 8], mask: u8| {
                if mask == 0 {
                    return;
                }
                if let Some(s0) = strip0
                    && let Some(&[lanes, of]) = uses.get(strips[s0].last as usize)
                    && of == block
                {
                    let overlap = (lanes as u8) & mask;
                    for i in bits(overlap.into()) {
                        strips[s0].winding -= windings[i];
                    }
                }
            };
        // All hits of a block come one after another, but a strip may have a piece twice.
        let mut at = own;
        while let Some(hit) = hits.get(at as usize) {
            at = hit.before;
            if hit.of == NONE {
                continue;
            }
            let (block, lane_idx) = (hit.of / 8, (hit.of % 8) as usize);
            if block != cur_block {
                flush_left(
                    &mut self.strips,
                    &self.uses,
                    cur_block,
                    &left_windings,
                    left_mask,
                );
                cur_block = block;
                left_windings = [0; 8];
                left_mask = 0;
            }
            if hit.first > hit.last {
                left_windings[lane_idx] += hit.cover >> SHIFT;
                left_mask |= 1 << lane_idx;
                continue;
            }
            let (strip, lane) = (tiles[hit.first as usize].strip, 1u32 << lane_idx);
            let last = &mut self.strips[strip as usize].last;
            match self.uses.get_mut(*last as usize) {
                Some([lanes, of]) if *of == block => *lanes |= lane,
                _ => {
                    *last = self.uses.len() as u32;
                    self.uses.push([strip << 8 | lane, block]);
                }
            }
        }
        flush_left(
            &mut self.strips,
            &self.uses,
            cur_block,
            &left_windings,
            left_mask,
        );
    }
}

/// Where in a row of bits, each time, one is set after one that isn't, or the other way
/// round; and it leaves none of them set. O(1) for each and each word.
struct Borders<'a> {
    words: std::slice::IterMut<'a, u64>,
    /// After a word: the first bit of the next, and the word's own last.
    from: u32,
    before: u64,
    /// A bit for each that is left in the word.
    left: u64,
}

impl Iterator for Borders<'_> {
    type Item = u32;

    #[inline(always)]
    fn next(&mut self) -> Option<u32> {
        while self.left == 0 {
            let word = std::mem::take(self.words.next()?);
            self.left = word ^ (word << 1 | self.before);
            self.before = word >> 63;
            self.from += 64;
        }
        let bit = self.left.trailing_zeros();
        self.left &= self.left - 1;
        Some(self.from + bit - 64)
    }
}

/// Sets the bits of a range. O(w) for w words that it reaches into.
#[inline(always)]
fn set(words: &mut [u64], range: Range<u32>) {
    let [first, last] = [range.start, range.end - 1].map(|bit| bit as usize / 64);
    let (low, high) = (
        u64::MAX << (range.start % 64),
        u64::MAX >> (63 - (range.end - 1) % 64),
    );
    if first == last {
        words[first] |= low & high;
        return;
    }
    words[first] |= low;
    words[first + 1..last].fill(u64::MAX);
    words[last] |= high;
}

#[cfg(test)]
pub(super) mod tests;
