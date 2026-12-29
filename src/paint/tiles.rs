//! A layer's pixels in tiles of sixteen by eight.
//!
//! Most of a picture is flat: nothing, a ground, the inside of a shape. So a
//! layer holds pixels only for the tiles that need their own. One whose pixels
//! are all the same is this pixel, and what covers it wholly changes it at once.
//! A tile can also be a gradient's, whose colours are computed when something
//! needs them: not where a shape hides them, and once where several layers pass
//! them on.

use std::ops::Range;

use super::gradient::Gradient;
use super::pixels::{Block, CLEAR, Cover, Form, LANES, encode_block, encoded, worked};
use super::{Bounds, Pixel};
use crate::simd::{Kernel, Task};

/// The blocks across a tile, its rows, and all its blocks.
pub(super) const COLUMNS: usize = 2;
pub(super) const ROWS: usize = 8;
const BLOCKS: usize = COLUMNS * ROWS;
/// The pixels across a tile.
const ACROSS: i32 = (COLUMNS * LANES) as i32;

/// A tile's blocks, row by row, and what is covered of them.
pub(super) type Pixels = [Block; BLOCKS];
pub(super) type Covers = [Cover; BLOCKS];

/// What is covered of a row of a tile's pixels.
type Span = [Cover; COLUMNS];

/// All of a tile covered.
pub(super) const WHOLE: Covers = [[255; LANES]; BLOCKS];

/// Which tile of the device's: its column and its row, 0 those from pixel 0 on.
pub(super) type Place = [i32; 2];

/// What is known of a tile's pixels.
#[derive(Clone, Copy, Debug)]
pub(super) enum Tile<'a> {
    /// Each is this one.
    One(Pixel),
    /// Each has this gradient's colour.
    Shade(&'a Gradient),
    /// The layer holds them, here.
    Held(u32),
}

/// A layer's pixels over a window of device pixels, transparent everywhere
/// else, though a tile may hold any there. It may hold only some rows of tiles at a
/// time, from top to bottom ([`Self::flow`]).
#[derive(Debug, Default)]
pub(super) struct Tiles<'a> {
    window: Bounds,
    /// The rows of tiles it holds.
    down: Range<i32>,
    /// Those of the rows that the window reaches into, row by row.
    tiles: Vec<Tile<'a>>,
    /// The pixels of those that hold their own, of which the first `used` are some
    /// tile's, but those that `free` lists.
    held: Vec<Pixels>,
    used: u32,
    free: Vec<u32>,
}

/// What a shape covers of a region's pixels, or all of them without one.
#[derive(Debug, Default)]
pub(super) struct Coverage {
    region: Bounds,
    /// Of a shape: the rows of all tiles that the region reaches into, 0 for each
    /// pixel outside it.
    values: Vec<Span>,
}

/// What a [`Brush`] draws on a tile.
pub(super) enum Drawn<'a> {
    Nothing,
    /// All of it becomes this.
    Tile(Tile<'a>),
    /// Something of its own on each pixel ([`Brush::pixels`]).
    Pixels,
}

/// What draws on a layer's tiles.
pub(super) trait Brush<'a> {
    /// Readies it to draw on the tiles that `region` reaches into, row by row. O(w) for
    /// the region's w columns.
    fn start(&mut self, _region: &Bounds) {}

    /// What it draws on a tile, which is `below` where all of it is covered, else
    /// `None`. O(1).
    fn tile(&mut self, place: Place, below: Option<Tile<'a>>) -> Drawn<'a>;

    /// Draws on the pixels of a tile, limited by `covers`. O(1).
    fn pixels(&mut self, place: Place, covers: &Covers, onto: &mut Pixels);

    /// Draws on a previously transparent tile, overwriting every block of
    /// `onto` without reading prior transparent contents. O(1).
    #[inline(always)]
    fn pixels_over_clear(&mut self, place: Place, covers: &Covers, onto: &mut Pixels) {
        *onto = [CLEAR; BLOCKS];
        self.pixels(place, covers, onto);
    }
}

/// Composites a tile of `colors` source-over, weighted by `covers`. O(1).
#[inline(always)]
pub(super) fn cover(onto: &mut Pixels, colors: &Pixels, covers: &Covers) {
    for ((block, color), cover) in onto.iter_mut().zip(colors).zip(covers) {
        if *cover != [0; LANES] {
            block.cover(color, cover);
        }
    }
}

impl Tile<'_> {
    pub const CLEAR: Tile<'static> = Tile::One([0.0; 4]);

    /// Whether it is known to be transparent. O(1).
    #[inline(always)]
    pub fn is_clear(&self) -> bool {
        matches!(self, Tile::One([0.0, 0.0, 0.0, 0.0]))
    }

    /// Whether it and `other` in the same row of tiles are known to have the same one
    /// colour in each row of pixels. O(1).
    #[inline(always)]
    fn levels(&self, other: &Tile) -> bool {
        match (self, other) {
            (Tile::One(a), Tile::One(b)) => a.map(f32::to_bits) == b.map(f32::to_bits),
            (Tile::Shade(a), Tile::Shade(b)) => std::ptr::eq(*a, *b) && a.repeats()[1],
            _ => false,
        }
    }
}

/// The columns and the rows of the tiles that `bounds` reaches into. O(1).
#[inline(always)]
pub(super) fn places(bounds: &Bounds) -> [Range<i32>; 2] {
    if bounds.is_empty() {
        return [0..0, 0..0];
    }
    let range = |from: i32, to: i32, side| from.div_euclid(side)..(to - 1).div_euclid(side) + 1;
    [
        range(bounds.x0, bounds.x1, ACROSS),
        range(bounds.y0, bounds.y1, ROWS as i32),
    ]
}

/// Whether all pixels of a tile lie in `bounds`. O(1).
#[inline(always)]
pub(super) fn holds(bounds: &Bounds, [x, y]: Place) -> bool {
    let (left, top) = (i64::from(x) * i64::from(ACROSS), i64::from(y) * ROWS as i64);
    let across = i64::from(bounds.x0) <= left && i64::from(bounds.x1) - left >= i64::from(ACROSS);
    across && i64::from(bounds.y0) <= top && i64::from(bounds.y1) - top >= ROWS as i64
}

/// Has `covers` be 255 for each pixel of a tile that lies in `bounds`, 0 for the
/// others. O(1).
#[inline(always)]
fn within(bounds: &Bounds, [x, y]: Place, covers: &mut Covers) {
    let (left, top) = (x * ACROSS, y * ROWS as i32);
    let mut own = [[0; LANES]; COLUMNS];
    for (i, cover) in own.as_flattened_mut().iter_mut().enumerate() {
        let x = left + i as i32;
        *cover = if (bounds.x0 <= x) & (x < bounds.x1) {
            255
        } else {
            0
        };
    }
    for (r, row) in covers.as_chunks_mut::<COLUMNS>().0.iter_mut().enumerate() {
        let within = (bounds.y0..bounds.y1).contains(&(top + r as i32));
        *row = if within { own } else { [[0; LANES]; COLUMNS] };
    }
}

impl Coverage {
    /// Heap bytes currently held by this coverage buffer. O(1).
    pub(crate) fn bytes_kept(&self) -> usize {
        self.values.capacity() * size_of::<Span>()
    }

    /// Makes it that of no pixel but by what [`Self::shape`] writes, of a region in
    /// tiles that take what they hold already. O(p) for the region's p pixels.
    pub fn reset(&mut self, region: Bounds) {
        let [across, down] = places(&region);
        self.region = region;
        self.values.clear();
        let count = across.len() * down.len() * ROWS;
        self.values.resize(count, [[0; LANES]; COLUMNS]);
    }

    /// Makes it that of all the pixels of `region`. O(1).
    pub fn whole(&mut self, region: Bounds) {
        self.region = region;
        self.values.clear();
    }

    /// The bytes from that of the region's first pixel on, and those from one row to
    /// the next. O(1).
    pub fn shape(&mut self) -> (&mut [u8], usize) {
        let [across, _] = places(&self.region);
        let stride = across.len() * COLUMNS * LANES;
        let skip = [
            self.region.x0.rem_euclid(ACROSS) as usize,
            self.region.y0.rem_euclid(ROWS as i32) as usize,
        ];
        let bytes = self.values.as_flattened_mut().as_flattened_mut();
        (&mut bytes[skip[1] * stride + skip[0]..], stride)
    }

    /// What a shape covers of the pixels in the tiles' row `y`, or none without
    /// one. O(1).
    #[inline(always)]
    fn strip(&self, y: i32) -> [&[Span]; ROWS] {
        if self.values.is_empty() {
            return [&[]; ROWS];
        }
        let [across, down] = places(&self.region);
        let width = across.len();
        let strip = &self.values[(y - down.start) as usize * ROWS * width..][..ROWS * width];
        std::array::from_fn(|r| &strip[r * width..][..width])
    }

    /// Has `covers` be what it covers of a tile, `at` the first of its row, whose
    /// [`Self::strip`] is `rows`; whether any of it, and whether all that `window` has
    /// of it. O(1).
    #[inline(always)]
    fn tile(
        &self,
        place: Place,
        rows: &[&[Span]; ROWS],
        at: usize,
        window: &Bounds,
        covers: &mut Covers,
    ) -> [bool; 2] {
        if self.values.is_empty() {
            if holds(&self.region, place) {
                *covers = WHOLE;
                return [true; 2];
            }
            within(&self.region, place, covers);
        } else {
            let mut any = 0u64;
            let mut all = u64::MAX;
            for (dst, row) in covers.as_chunks_mut().0.iter_mut().zip(rows) {
                let span = row[at];
                let lo = u64::from_ne_bytes(span[0]);
                let hi = u64::from_ne_bytes(span[1]);
                any |= lo | hi;
                all &= lo & hi;
                *dst = span;
            }
            if any == 0 {
                return [false; 2];
            }
            if all == u64::MAX {
                return [true; 2];
            }
        }
        if holds(window, place) {
            return [true, false];
        }
        let mut seen = WHOLE;
        within(window, place, &mut seen);
        let pairs = covers.as_flattened().iter().zip(seen.as_flattened());
        [
            true,
            pairs.fold(0, |left, (cover, seen)| left | !cover & seen) == 0,
        ]
    }
}

impl<'a> Tiles<'a> {
    /// Reuses an existing tile-pixel buffer for a new layer. O(1).
    pub fn from_held(held: Vec<Pixels>) -> Tiles<'a> {
        Tiles {
            held,
            ..Tiles::default()
        }
    }

    /// Returns the tile-pixel buffer for reuse across renders. O(1).
    pub fn into_held(self) -> Vec<Pixels> {
        self.held
    }

    /// Settles any gradient tiles and converts into `Tiles<'static>` reusing
    /// all buffers. O(t) for t tiles.
    pub fn into_static(mut self) -> Tiles<'static> {
        let down = self.down.clone();
        self.settle(down);
        let tiles = self
            .tiles
            .into_iter()
            .map(|t| match t {
                Tile::One(p) => Tile::One(p),
                Tile::Held(slot) => Tile::Held(slot),
                Tile::Shade(_) => unreachable!("settled"),
            })
            .collect();
        Tiles {
            window: self.window,
            down: self.down,
            tiles,
            held: self.held,
            used: self.used,
            free: self.free,
        }
    }

    /// Converts a `Tiles<'static>` into `Tiles<'a>` reusing all buffers. O(t).
    pub fn from_static(self_static: Tiles<'static>) -> Tiles<'a> {
        let tiles = self_static
            .tiles
            .into_iter()
            .map(|t| match t {
                Tile::One(p) => Tile::One(p),
                Tile::Held(slot) => Tile::Held(slot),
                Tile::Shade(g) => Tile::Shade(g),
            })
            .collect();
        Tiles {
            window: self_static.window,
            down: self_static.down,
            tiles,
            held: self_static.held,
            used: self_static.used,
            free: self_static.free,
        }
    }

    /// Writes `pixel` directly into `(x, y)` inside `self.window`. O(1).
    pub fn set_pixel(&mut self, x: i32, y: i32, pixel: Pixel) {
        let tx = x.div_euclid(ACROSS);
        let ty = y.div_euclid(ROWS as i32);
        let lx = x.rem_euclid(ACROSS) as usize;
        let ly = y.rem_euclid(ROWS as i32) as usize;
        let tile = self.hold([tx, ty]);
        let blk = &mut tile[ly * COLUMNS + lx / LANES];
        let lane = lx % LANES;
        for c in 0..4 {
            blk.0[c][lane] = pixel[c];
        }
    }

    /// Transparent pixels over `window`. O(t) for its t tiles.
    #[cfg(test)]
    pub fn new(window: Bounds) -> Tiles<'a> {
        let mut tiles = Tiles::default();
        tiles.reset(window);
        tiles
    }

    /// Makes it transparent over `window`, in the memory it holds. O(t) for its t
    /// tiles.
    pub fn reset(&mut self, window: Bounds) {
        let [across, down] = places(&window);
        self.window = window;
        self.tiles.clear();
        (self.tiles).resize(across.len() * down.len(), Tile::CLEAR);
        self.down = down;
        self.free.clear();
        self.used = 0;
    }

    /// Makes it transparent over `window`, with none of its rows held yet, in the memory
    /// it holds. O(1).
    pub fn begin(&mut self, window: Bounds) {
        let [_, down] = places(&window);
        self.resume(window, down.start);
    }

    /// Makes it transparent over `window`, continuing from tile row `end` with none held
    /// yet, in the memory it holds. O(1).
    pub fn resume(&mut self, window: Bounds, end: i32) {
        self.reset(Bounds::EMPTY);
        (self.window, self.down) = (window, end..end);
    }

    /// The first row of tiles past those it has held. O(1).
    pub fn down_end(&self) -> i32 {
        self.down.end
    }

    /// Lets the rows of tiles before `start` go, and holds those that the window has
    /// down to the row of pixels `end` from now on, the new ones transparent; the new
    /// ones. O(t) for the t tiles it held and holds.
    pub fn flow(&mut self, start: i32, end: i32) -> Range<i32> {
        let [across, down] = places(&self.window);
        let held = self.down.clone();
        let end = end.div_euclid(ROWS as i32) + i32::from(end.rem_euclid(ROWS as i32) > 0);
        self.down = start.clamp(held.start, held.end)..end.min(down.end).max(held.end);
        let gone = (self.down.start - held.start) as usize * across.len();
        for tile in self.tiles.drain(..gone) {
            if let Tile::Held(slot) = tile {
                self.free.push(slot);
            }
        }
        let count = self.down.len() * across.len();
        self.tiles.resize(count, Tile::CLEAR);
        held.end..self.down.end
    }

    pub fn window(&self) -> Bounds {
        self.window
    }

    /// The bytes that the pixels of `window` take, in whole blocks. O(1).
    pub fn bytes(window: &Bounds) -> u64 {
        worked(window).saturating_mul(size_of::<Pixel>() as u64)
    }

    /// Bytes held by this layer's currently allocated pixel tiles. O(1).
    pub(crate) fn bytes_used(&self) -> u64 {
        (self.used as u64).saturating_mul(size_of::<Pixels>() as u64)
    }

    /// Where `tiles` holds the one at a place, one that it holds. O(1).
    #[inline(always)]
    fn index(&self, [x, y]: Place) -> usize {
        let [across, _] = places(&self.window);
        (y - self.down.start) as usize * across.len() + (x - across.start) as usize
    }

    /// What is known of a tile, transparent where it holds none. O(1).
    #[inline(always)]
    pub fn tile(&self, [x, y]: Place) -> Tile<'a> {
        let [across, _] = places(&self.window);
        if across.contains(&x) && self.down.contains(&y) {
            self.tiles[self.index([x, y])]
        } else {
            Tile::CLEAR
        }
    }

    /// Has a tile be `tile`, in whose place `at` it lies. O(1).
    #[inline(always)]
    fn set(&mut self, at: usize, tile: Tile<'a>) {
        if let Tile::Held(slot) = self.tiles[at] {
            self.free.push(slot);
        }
        self.tiles[at] = tile;
    }

    /// The pixels of a tile that it holds, its own from now on. O(1), and
    /// as for [`Gradient::paint`].
    #[inline(always)]
    pub fn hold(&mut self, place: Place) -> &mut Pixels {
        let at = self.index(place);
        let tile = self.tiles[at];
        match tile {
            Tile::Held(slot) => &mut self.held[slot as usize],
            Tile::One(pixel) => {
                let block = Block::splat(pixel);
                let slot = self.free.pop().unwrap_or(self.used);
                self.tiles[at] = Tile::Held(slot);
                if slot == self.used {
                    self.used += 1;
                    if slot as usize == self.held.len() {
                        if self.held.is_empty() {
                            self.held.reserve_exact(self.tiles.len().min(8));
                        } else {
                            self.held.reserve(1);
                        }
                        let dst = self.held.spare_capacity_mut()[0].as_mut_ptr();
                        // SAFETY: `reserve`/`reserve_exact` guaranteed at least one spare
                        // `Pixels` slot; we initialise every `Block` element before `set_len`.
                        unsafe {
                            let blocks = dst.cast::<Block>();
                            for i in 0..BLOCKS {
                                blocks.add(i).write(block);
                            }
                            self.held.set_len(slot as usize + 1);
                        }
                        return &mut self.held[slot as usize];
                    }
                }
                let pixels = &mut self.held[slot as usize];
                for own in pixels.iter_mut() {
                    *own = block;
                }
                pixels
            }
            Tile::Shade(gradient) => {
                let pixels = self.own(at);
                gradient.paint(place, &WHOLE, pixels);
                pixels
            }
        }
    }

    /// Room for the pixels of the tile that `tiles` holds in place `at`, with these
    /// where it holds them, else any. O(1).
    #[inline(always)]
    fn own(&mut self, at: usize) -> &mut Pixels {
        let slot = match self.tiles[at] {
            Tile::Held(slot) => slot,
            _ => self.free.pop().unwrap_or(self.used),
        };
        if slot == self.used {
            self.used += 1;
            if self.held.is_empty() {
                // Reserve up to 8 tiles upfront to cover small bands without over-allocating sparse ones.
                self.held.reserve_exact(self.tiles.len().min(8));
            }
            if slot as usize == self.held.len() {
                self.held.push([CLEAR; BLOCKS]);
            }
        }
        self.tiles[at] = Tile::Held(slot);
        &mut self.held[slot as usize]
    }

    /// The pixels of a tile: `one` for each, or its blocks. O(1), and as for
    /// [`Self::hold`].
    #[inline(always)]
    pub fn read<'r>(&'r mut self, place: Place, one: &'r mut Block) -> &'r [Block] {
        if let Tile::One(pixel) = self.tile(place) {
            *one = Block::splat(pixel);
            return std::slice::from_ref(one);
        }
        self.hold(place)
    }

    /// Has the tiles in `rows` hold nothing outside the window, and none be a
    /// gradient's, so that others can [`Self::look`] at them. O(t) for their number t,
    /// and as for [`Self::hold`] for those that change.
    pub fn settle(&mut self, rows: Range<i32>) {
        Kernel::chosen().run(Settle { tiles: self, rows });
    }

    /// The pixels of a tile, all as the one block or each in its own. The tile is
    /// settled ([`Self::settle`]). O(1).
    #[inline(always)]
    pub fn look<'r>(&'r self, place: Place, one: &'r mut Block) -> &'r [Block] {
        match self.tile(place) {
            Tile::Held(slot) => &self.held[slot as usize],
            Tile::One(pixel) => {
                *one = Block::splat(pixel);
                std::slice::from_ref(one)
            }
            Tile::Shade(_) => unreachable!("a settled tile"),
        }
    }

    /// Makes the first blocks of `own` a tile of its pixels moved by `by`, one where all
    /// are like it; how many. Those it reads are settled. O(1).
    #[inline(always)]
    pub fn moved(&self, [x, y]: Place, by: [i32; 2], own: &mut Pixels) -> usize {
        let first = |place: i32, side: i32, by: i32| {
            let first = i64::from(place) * i64::from(side) - i64::from(by);
            let side = i64::from(side);
            (
                first.div_euclid(side) as i32,
                first.rem_euclid(side) as usize,
            )
        };
        let ((x, right), (y, below)) = (first(x, ACROSS, by[0]), first(y, ROWS as i32, by[1]));
        // Those of the two rows of two tiles that it reaches into.
        let (wide, tall) = (usize::from(right > 0), usize::from(below > 0));
        let mut ones = [CLEAR; 4];
        let [a, b, c, d] = &mut ones;
        let mut tiles: [&[Block]; 4] = [&[]; 4];
        tiles[0] = self.look([x, y], a);
        tiles[1] = if wide > 0 {
            self.look([x + 1, y], b)
        } else {
            tiles[0]
        };
        tiles[2] = if tall > 0 {
            self.look([x, y + 1], c)
        } else {
            tiles[0]
        };
        tiles[3] = match (wide, tall) {
            (0, _) => tiles[2],
            (_, 0) => tiles[1],
            _ => self.look([x + 1, y + 1], d),
        };
        let mut alike = true;
        for tile in &tiles {
            alike &= tile.len() == 1 && tile[0].same(&tiles[0][0]);
        }
        if alike {
            own[0] = tiles[0][0];
            return 1;
        }
        let (shift, skip) = (right / LANES, right % LANES);
        for (r, own) in own.as_chunks_mut::<COLUMNS>().0.iter_mut().enumerate() {
            let row = below + r;
            let pair = &tiles[row / ROWS * 2..][..2];
            // The row of both tiles.
            let mut blocks = [&CLEAR; 2 * COLUMNS];
            for (i, block) in blocks.iter_mut().enumerate() {
                let tile = pair[i / COLUMNS];
                let at = row % ROWS * COLUMNS + i % COLUMNS;
                *block = &tile[at & (tile.len() - 1)];
            }
            let from = &blocks[shift..];
            if skip == 0 {
                own[0] = *from[0];
                own[1] = *from[1];
            } else {
                for (c, own) in own.iter_mut().enumerate() {
                    *own = Block::of(|component| {
                        join(&from[c].0[component], &from[c + 1].0[component], skip)
                    });
                }
            }
        }
        own.len()
    }

    /// Has a tile that it holds be the first `count` blocks of `own`, one that all are
    /// like, or each its own, but for what lies outside the window. O(1).
    #[inline(always)]
    pub fn put(&mut self, place: Place, own: &mut Pixels, count: usize) {
        let at = self.index(place);
        if count == 1 && own[0].is_clear() {
            return self.set(at, Tile::CLEAR);
        }
        if !holds(&self.window, place) {
            if count == 1 {
                *own = [own[0]; BLOCKS];
            }
            let mut covers = WHOLE;
            within(&self.window, place, &mut covers);
            for (block, cover) in own.iter_mut().zip(&covers) {
                block.keep(cover);
            }
        } else if count == 1 {
            return self.set(at, Tile::One(own[0].get(0)));
        }
        let mut clear = 0;
        while clear < BLOCKS && own[clear].is_clear() {
            clear += 1;
        }
        if clear == BLOCKS {
            self.set(at, Tile::CLEAR);
        } else {
            *self.own(at) = *own;
        }
    }

    /// Has `brush` draw on what `coverage` covers of its region, which lies in the
    /// window. O(p) for its p pixels.
    pub fn draw(&mut self, brush: impl Brush<'a>, coverage: &Coverage) {
        Kernel::chosen().run(Draw {
            brush,
            coverage,
            onto: self,
        });
    }

    /// O(p) for the region's p pixels.
    #[inline(always)]
    fn run(&mut self, brush: &mut impl Brush<'a>, coverage: &Coverage) {
        let [across, down] = places(&coverage.region);
        let mut covers = WHOLE;
        brush.start(&coverage.region);
        for y in down {
            let first = self.index([across.start, y]);
            let rows = coverage.strip(y);
            for i in 0..across.len() {
                let (place, at) = ([across.start + i as i32, y], first + i);
                let [any, all] = coverage.tile(place, &rows, i, &self.window, &mut covers);
                if !any {
                    continue;
                }
                let below = if all { Some(self.tiles[at]) } else { None };
                match brush.tile(place, below) {
                    Drawn::Nothing => {}
                    Drawn::Tile(tile) => self.set(at, tile),
                    Drawn::Pixels => {
                        if self.tiles[at].is_clear() {
                            let onto = self.own(at);
                            brush.pixels_over_clear(place, &covers, onto);
                        } else {
                            brush.pixels(place, &covers, self.hold(place));
                        }
                    }
                }
            }
        }
    }

    /// Writes its rows, top to bottom, to `rows` in `form`, using `painted` as
    /// scratch storage when encoding gradient tiles. When `fresh_zero` is true,
    /// `rows` are known to be pre-zeroed so transparent uniform tiles are
    /// skipped. O(p) for its p pixels.
    pub fn encode<'r>(
        &self,
        form: Form,
        fresh_zero: bool,
        rows: &mut impl Iterator<Item = &'r mut [u8]>,
        painted: &mut Vec<Pixels>,
    ) {
        Kernel::chosen().run(EncodeBand {
            tiles: self,
            form,
            fresh_zero,
            rows,
            painted,
        });
    }

    /// The rows of pixels that the window has of the tiles in row `y`. O(1).
    #[inline(always)]
    fn rows(&self, y: i32) -> Range<i32> {
        let top = y * ROWS as i32;
        top.max(self.window.y0)..top.saturating_add(ROWS as i32).min(self.window.y1)
    }
}

/// Encodes all tile rows of a band in one SIMD dispatch: what the window has of
/// its rows of pixels, top to bottom. O(p) for their p pixels.
struct EncodeBand<'r, 'a, I> {
    tiles: &'r Tiles<'a>,
    form: Form,
    fresh_zero: bool,
    rows: &'r mut I,
    painted: &'r mut Vec<Pixels>,
}

impl<'o, I: Iterator<Item = &'o mut [u8]>> Task for EncodeBand<'_, '_, I> {
    #[inline(always)]
    fn run(self) {
        match self.form {
            Form::Linear => self.encode_band::<{ 4 * LANES }>(Form::Linear),
            Form::Srgb => self.encode_band::<{ 4 * LANES }>(Form::Srgb),
            Form::Straight => self.encode_band::<{ 4 * LANES }>(Form::Straight),
            Form::Alpha => self.encode_band::<LANES>(Form::Alpha),
        }
    }
}

impl<'o, I: Iterator<Item = &'o mut [u8]>> EncodeBand<'_, '_, I> {
    /// Encodes every tile row of `self.tiles` in `form`. O(p) for the band's p
    /// pixels.
    #[inline(always)]
    fn encode_band<const N: usize>(self, form: Form) {
        let mut above: &[u8] = &[];
        for y in self.tiles.down.clone() {
            let own = self.tiles.rows(y);
            let mut out: [&mut [u8]; ROWS] = Default::default();
            for (out, _) in out.iter_mut().zip(own.clone()) {
                *out = self.rows.next().unwrap_or_default();
            }
            encode_strip::<N>(
                self.tiles,
                y,
                form,
                self.fresh_zero,
                above,
                &mut out[..own.len()],
                self.painted,
            );
            let last: &mut [u8] = std::mem::take(&mut out[own.len() - 1]);
            above = last;
        }
    }
}

/// Encodes one tile row `y` into `out` in `form`, of which a block takes `N`
/// bytes. O(p) for the row's p pixels.
#[inline(always)]
fn encode_strip<const N: usize>(
    tiles: &Tiles<'_>,
    y: i32,
    form: Form,
    fresh_zero: bool,
    above: &[u8],
    out: &mut [&mut [u8]],
    painted_buf: &mut Vec<Pixels>,
) {
    let window = tiles.window;
    let [across, _] = places(&window);
    let rows = tiles.rows(y);
    let top = (rows.start - y * ROWS as i32) as usize;
    let row = &tiles.tiles[tiles.index([across.start, y])..][..across.len()];
    fn slice(row: &mut [u8], part: Range<usize>) -> &mut [u8] {
        let len = row.len();
        &mut row[part.start.min(len)..part.end.min(len)]
    }
    let mut at = 0;
    while at < row.len() {
        let (x, tile) = (across.start + at as i32, row[at]);
        let first = at;
        at += 1;
        while at < row.len() && tile.levels(&row[at]) {
            at += 1;
        }
        // The bytes of its pixels, and which these are of its own.
        let left = (x * ACROSS).max(window.x0);
        let right = (x + (at - first) as i32).saturating_mul(ACROSS);
        let part = [left, right.min(window.x1)]
            .map(|x| (i64::from(x) - i64::from(window.x0)) as usize * N / LANES);
        let part = part[0]..part[1];
        let skip = (left - x * ACROSS) as usize * N / LANES;
        let above_tile = tiles.tile([x, y - 1]);
        let full = part.len() == COLUMNS * N;
        let columns = skip / N..COLUMNS.min((skip + part.len()).div_ceil(N));
        let mut bytes = [[0; N]; COLUMNS];
        // The blocks that gave `bytes`.
        let mut last: Option<&[Block]> = None;
        let (pixels, repeats) = match tile {
            Tile::One(pixel) => {
                if fresh_zero && pixel == [0.0; 4] {
                    continue;
                }
                let pixel = encoded(pixel, form);
                for out in out.iter_mut() {
                    level(slice(out, part.clone()), pixel, form);
                }
                continue;
            }
            Tile::Held(slot) => {
                if let Tile::Held(above_slot) = above_tile
                    && full
                    && above.len() >= part.end
                {
                    let above_px = &tiles.held[above_slot as usize];
                    copy_small(bytes.as_flattened_mut(), &above[part.clone()]);
                    last = Some(&above_px[BLOCKS - COLUMNS..]);
                }
                (&tiles.held[slot as usize], false)
            }
            Tile::Shade(gradient) => {
                let [down, across] = gradient.repeats();
                if down
                    && !across
                    && let Tile::Shade(above_g) = above_tile
                    && std::ptr::eq(gradient, above_g)
                    && above.len() >= part.end
                {
                    for out in out.iter_mut() {
                        let out = slice(out, part.clone());
                        out.copy_from_slice(&above[part.start..part.start + out.len()]);
                    }
                    continue;
                }
                if painted_buf.is_empty() {
                    painted_buf.push([CLEAR; BLOCKS]);
                }
                let painted = &mut painted_buf[0];
                gradient.paint_inline([x, y], &WHOLE, painted);
                if across {
                    for (r, out) in out.iter_mut().enumerate() {
                        let pixel = encoded(painted[(top + r) * COLUMNS].get(0), form);
                        level(slice(out, part.clone()), pixel, form);
                    }
                    continue;
                }
                (&*painted, down)
            }
        };
        for (r, out) in out.iter_mut().enumerate() {
            if r == 0 || !repeats {
                // Encoding is the dearest step of a plain picture, so a block
                // like the one above it or before it copies that one's bytes.
                let blocks = &pixels[(top + r) * COLUMNS..][..COLUMNS];
                for c in columns.clone() {
                    if let Some(last) = last
                        && blocks[c].same(&last[c])
                    {
                        continue;
                    }
                    bytes[c] = if c > columns.start && blocks[c].same(&blocks[c - 1]) {
                        bytes[c - 1]
                    } else {
                        encode_block(&blocks[c], form)
                    };
                }
                last = Some(blocks);
            }
            let out = slice(out, part.clone());
            if full && out.len() == COLUMNS * N {
                out.as_chunks_mut::<N>().0.copy_from_slice(&bytes);
                continue;
            }
            for c in columns.clone() {
                let from = (c * N).max(skip)..(c * N + N).min(skip + out.len());
                if from.start >= from.end {
                    continue;
                }
                let out = &mut out[from.start - skip..from.end - skip];
                // Whole blocks without a call.
                if let Ok(out) = <&mut [u8; N]>::try_from(&mut *out) {
                    *out = bytes[c];
                } else {
                    copy_small(out, &bytes.as_flattened()[from]);
                }
            }
        }
    }
}

/// Copies a small byte slice (`<= 64` bytes) inline without calling glibc
/// `memcpy`, avoiding `vzeroupper` transitions inside SIMD loops. O(n).
#[inline(always)]
fn copy_small(dst: &mut [u8], src: &[u8]) {
    let mut rem = src.len();
    assert_eq!(dst.len(), rem);
    let (mut d, mut s) = (dst.as_mut_ptr(), src.as_ptr());
    // SAFETY: `dst` and `src` are valid non-overlapping slices of length `rem`;
    // unaligned reads/writes stay within `0..rem`.
    unsafe {
        while rem >= 16 {
            d.cast::<u64>()
                .write_unaligned(s.cast::<u64>().read_unaligned());
            d.add(8)
                .cast::<u64>()
                .write_unaligned(s.add(8).cast::<u64>().read_unaligned());
            d = d.add(16);
            s = s.add(16);
            rem -= 16;
        }
        if rem >= 8 {
            d.cast::<u64>()
                .write_unaligned(s.cast::<u64>().read_unaligned());
            d = d.add(8);
            s = s.add(8);
            rem -= 8;
        }
        if rem >= 4 {
            d.cast::<u32>()
                .write_unaligned(s.cast::<u32>().read_unaligned());
            d = d.add(4);
            s = s.add(4);
            rem -= 4;
        }
        if rem >= 2 {
            d.cast::<u16>()
                .write_unaligned(s.cast::<u16>().read_unaligned());
            d = d.add(2);
            s = s.add(2);
            rem -= 2;
        }
        if rem >= 1 {
            *d = *s;
        }
    }
}

/// Writes `pixel`, in `form`, to all of `out`. O(n) for its n bytes.
#[inline(always)]
fn level(out: &mut [u8], pixel: [u8; 4], form: Form) {
    if form == Form::Alpha {
        out.fill(pixel[3]);
        return;
    }
    for own in out.as_chunks_mut().0 {
        *own = pixel;
    }
}

/// The eight values from `skip` of `a` into `b` (1 to 7). O(1).
#[inline(always)]
fn join(a: &[f32; LANES], b: &[f32; LANES], skip: usize) -> [f32; LANES] {
    match skip {
        1 => [a[1], a[2], a[3], a[4], a[5], a[6], a[7], b[0]],
        2 => [a[2], a[3], a[4], a[5], a[6], a[7], b[0], b[1]],
        3 => [a[3], a[4], a[5], a[6], a[7], b[0], b[1], b[2]],
        4 => [a[4], a[5], a[6], a[7], b[0], b[1], b[2], b[3]],
        5 => [a[5], a[6], a[7], b[0], b[1], b[2], b[3], b[4]],
        6 => [a[6], a[7], b[0], b[1], b[2], b[3], b[4], b[5]],
        7 => [a[7], b[0], b[1], b[2], b[3], b[4], b[5], b[6]],
        _ => *a,
    }
}

/// What [`Tiles::settle`] does.
struct Settle<'r, 'a> {
    tiles: &'r mut Tiles<'a>,
    rows: Range<i32>,
}

impl Task for Settle<'_, '_> {
    #[inline(always)]
    fn run(self) {
        let tiles = self.tiles;
        let window = tiles.window;
        let [across, _] = places(&window);
        let mut covers = WHOLE;
        for y in self.rows {
            for x in across.clone() {
                let (place, tile) = ([x, y], tiles.tile([x, y]));
                if tile.is_clear() {
                    continue;
                }
                if !holds(&window, place) {
                    within(&window, place, &mut covers);
                    for (block, cover) in tiles.hold(place).iter_mut().zip(&covers) {
                        block.keep(cover);
                    }
                } else if matches!(tile, Tile::Shade(_)) {
                    tiles.hold(place);
                }
            }
        }
    }
}

/// What [`Tiles::draw`] does.
struct Draw<'r, 'a, B> {
    brush: B,
    coverage: &'r Coverage,
    onto: &'r mut Tiles<'a>,
}

impl<'a, B: Brush<'a>> Task for Draw<'_, 'a, B> {
    #[inline(always)]
    fn run(mut self) {
        self.onto.run(&mut self.brush, self.coverage);
    }
}
