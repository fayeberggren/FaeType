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
use super::pixels::{
    Block, CLEAR, Cover, Form, LANES, Plane, blocks, encode_block, encoded, sides,
};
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
/// else, though a tile may hold any there.
#[derive(Debug, Default)]
pub(super) struct Tiles<'a> {
    window: Bounds,
    /// Those that the window reaches into, row by row.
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
fn holds(bounds: &Bounds, [x, y]: Place) -> bool {
    let (left, top) = (x * ACROSS, y * ROWS as i32);
    let across = bounds.x0 <= left && bounds.x1 - left >= ACROSS;
    across && bounds.y0 <= top && bounds.y1 - top >= ROWS as i32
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
            let mut any = [0; COLUMNS * LANES];
            for row in rows {
                let row = row[at].as_flattened();
                any = std::array::from_fn(|i| any[i] | row[i]);
            }
            if u128::from_ne_bytes(any) == 0 {
                return [false; 2];
            }
            for (covers, row) in covers.as_chunks_mut().0.iter_mut().zip(rows) {
                *covers = row[at];
            }
        }
        if *covers == WHOLE {
            return [true; 2];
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
    /// Transparent pixels over `window`. O(t) for its t tiles.
    pub fn new(window: Bounds) -> Tiles<'a> {
        let mut tiles = Tiles::default();
        tiles.reset(window);
        tiles
    }

    /// One over `window` that holds no tiles, which only counts. O(1).
    pub fn counted(window: Bounds) -> Tiles<'a> {
        Tiles {
            window,
            ..Tiles::default()
        }
    }

    /// Makes it transparent over `window`, in the memory it holds. O(t) for its t
    /// tiles.
    pub fn reset(&mut self, window: Bounds) {
        let [across, down] = places(&window);
        self.window = window;
        self.tiles.clear();
        (self.tiles).resize(across.len() * down.len(), Tile::CLEAR);
        self.free.clear();
        self.used = 0;
    }

    /// The pixels of `plane`. O(p) for its p pixels.
    pub fn of(plane: &Plane) -> Tiles<'a> {
        let mut tiles = Tiles::new(plane.window());
        Kernel::chosen().run(Take {
            tiles: &mut tiles,
            plane,
        });
        tiles
    }

    /// Its pixels in rows. O(p) for its p pixels, and as for [`Gradient::paint`].
    pub fn plane(mut self) -> Plane {
        // One that only counts has none.
        if self.tiles.is_empty() {
            return Plane::counted(self.window);
        }
        let mut plane = Plane::new(self.window);
        Kernel::chosen().run(Give {
            tiles: &mut self,
            plane: &mut plane,
        });
        plane
    }

    pub fn window(&self) -> Bounds {
        self.window
    }

    /// The most bytes its pixels take, or would. O(1).
    pub fn bytes(&self) -> u64 {
        Plane::size(&self.window)
    }

    /// Where `tiles` holds the one at a place, which the window reaches into. O(1).
    #[inline(always)]
    fn index(&self, [x, y]: Place) -> usize {
        let [across, down] = places(&self.window);
        (y - down.start) as usize * across.len() + (x - across.start) as usize
    }

    /// What is known of a tile, which is transparent outside the window. O(1).
    #[inline(always)]
    pub fn tile(&self, [x, y]: Place) -> Tile<'a> {
        let [across, down] = places(&self.window);
        if across.contains(&x) && down.contains(&y) {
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

    /// The pixels of a tile that the window reaches into, held from now on. O(1), and
    /// as for [`Gradient::paint`].
    #[inline(always)]
    pub fn hold(&mut self, place: Place) -> &mut Pixels {
        let at = self.index(place);
        let tile = self.tiles[at];
        let pixels = self.own(at);
        match tile {
            Tile::One(pixel) => {
                let block = Block::splat(pixel);
                for own in pixels.iter_mut() {
                    *own = block;
                }
            }
            Tile::Shade(gradient) => gradient.paint(place, &WHOLE, pixels),
            Tile::Held(_) => {}
        }
        pixels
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
                // Room for all of a small layer, or to grow from.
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

    /// Makes what its tiles hold outside the window transparent. O(t) for its t tiles,
    /// and as for [`Self::hold`] for those that the window has a part of.
    pub fn crop(&mut self) {
        Kernel::chosen().run(Crop(self));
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
                    Drawn::Pixels => brush.pixels(place, &covers, self.hold(place)),
                }
            }
        }
    }

    /// Writes its rows, top to bottom, to `rows` in `form`. O(p) for its p pixels.
    pub fn encode<'r>(&self, form: Form, rows: &mut impl Iterator<Item = &'r mut [u8]>) {
        let [_, down] = places(&self.window);
        let mut above: &[u8] = &[];
        for y in down {
            let own = self.rows(y);
            let mut out: [&mut [u8]; ROWS] = Default::default();
            for (out, _) in out.iter_mut().zip(own.clone()) {
                *out = rows.next().unwrap_or_default();
            }
            Kernel::chosen().run(Strip {
                tiles: self,
                y,
                form,
                above,
                out: &mut out,
            });
            let last: &mut [u8] = std::mem::take(&mut out[own.len() - 1]);
            above = last;
        }
    }

    /// The rows of pixels that the window has of the tiles in row `y`. O(1).
    #[inline(always)]
    fn rows(&self, y: i32) -> Range<i32> {
        let top = y * ROWS as i32;
        top.max(self.window.y0)..top.saturating_add(ROWS as i32).min(self.window.y1)
    }
}

/// Encodes a row of tiles: what the window has of its rows of pixels, one after
/// another. O(p) for their p pixels.
struct Strip<'r, 'o, 'a> {
    tiles: &'r Tiles<'a>,
    y: i32,
    form: Form,
    /// What the row of pixels above gave, empty for the first.
    above: &'r [u8],
    out: &'r mut [&'o mut [u8]; ROWS],
}

impl Task for Strip<'_, '_, '_> {
    #[inline(always)]
    fn run(self) {
        match self.form {
            Form::Linear => self.encode::<{ 4 * LANES }>(Form::Linear),
            Form::Srgb => self.encode::<{ 4 * LANES }>(Form::Srgb),
            Form::Straight => self.encode::<{ 4 * LANES }>(Form::Straight),
            Form::Alpha => self.encode::<LANES>(Form::Alpha),
        }
    }
}

impl Strip<'_, '_, '_> {
    /// The loop, compiled for each form alone, of which a block takes `N` bytes.
    #[inline(always)]
    fn encode<const N: usize>(self, form: Form) {
        let (tiles, window) = (self.tiles, self.tiles.window);
        let [across, _] = places(&window);
        let rows = tiles.rows(self.y);
        let top = (rows.start - self.y * ROWS as i32) as usize;
        let out = &mut self.out[..rows.len()];
        let row = &tiles.tiles[tiles.index([across.start, self.y])..][..across.len()];
        let mut painted = [CLEAR; BLOCKS];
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
            let part = [left, right.min(window.x1)].map(|x| (x - window.x0) as usize * N / LANES);
            let part = part[0]..part[1];
            let skip = (left - x * ACROSS) as usize * N / LANES;
            let above = tiles.tile([x, self.y - 1]);
            let full = part.len() == COLUMNS * N;
            let columns = skip / N..COLUMNS.min((skip + part.len()).div_ceil(N));
            let mut bytes = [[0; N]; COLUMNS];
            // The blocks that gave `bytes`.
            let mut last: Option<&[Block]> = None;
            let (pixels, repeats) = match tile {
                Tile::One(pixel) => {
                    let pixel = encoded(pixel, form);
                    for out in out.iter_mut() {
                        level(&mut out[part.clone()], pixel, form);
                    }
                    continue;
                }
                Tile::Held(slot) => {
                    if let Tile::Held(above) = above
                        && full
                    {
                        let above = &tiles.held[above as usize];
                        bytes
                            .as_flattened_mut()
                            .copy_from_slice(&self.above[part.clone()]);
                        last = Some(&above[BLOCKS - COLUMNS..]);
                    }
                    (&tiles.held[slot as usize], false)
                }
                Tile::Shade(gradient) => {
                    let [down, across] = gradient.repeats();
                    if down
                        && let Tile::Shade(above) = above
                        && std::ptr::eq(gradient, above)
                    {
                        for out in out.iter_mut() {
                            out[part.clone()].copy_from_slice(&self.above[part.clone()]);
                        }
                        continue;
                    }
                    gradient.paint([x, self.y], &WHOLE, &mut painted);
                    if across {
                        for (r, out) in out.iter_mut().enumerate() {
                            let pixel = encoded(painted[(top + r) * COLUMNS].get(0), form);
                            level(&mut out[part.clone()], pixel, form);
                        }
                        continue;
                    }
                    (&painted, down)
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
                let out = &mut out[part.clone()];
                if full {
                    out.as_chunks_mut::<N>().0.copy_from_slice(&bytes);
                    continue;
                }
                for c in columns.clone() {
                    let from = (c * N).max(skip)..(c * N + N).min(skip + out.len());
                    let out = &mut out[from.start - skip..from.end - skip];
                    // Whole blocks without a call.
                    if let Ok(out) = <&mut [u8; N]>::try_from(&mut *out) {
                        *out = bytes[c];
                    } else {
                        out.copy_from_slice(&bytes.as_flattened()[from]);
                    }
                }
            }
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

/// Makes `tiles`, transparent over the window of `plane`, its pixels. O(p) for
/// its p pixels.
struct Take<'r, 'a> {
    tiles: &'r mut Tiles<'a>,
    plane: &'r Plane,
}

impl Task for Take<'_, '_> {
    #[inline(always)]
    fn run(self) {
        let window = self.tiles.window;
        let [across, down] = places(&window);
        // The blocks of the first tile that the window does not reach into.
        let skip = (blocks(&window).start - across.start * COLUMNS as i32) as usize;
        for y in down {
            let mut rows: [&[Block]; ROWS] = Default::default();
            for y in self.tiles.rows(y) {
                rows[y.rem_euclid(ROWS as i32) as usize] = self.plane.span(y, &window);
            }
            let first = self.tiles.index([across.start, y]);
            for at in 0..across.len() {
                let block = |i: usize| {
                    let at = (at * COLUMNS + i % COLUMNS).wrapping_sub(skip);
                    rows[i / COLUMNS].get(at).unwrap_or(&CLEAR)
                };
                let one = Block::splat(block(0).get(0));
                let mut same = 0;
                while same < BLOCKS && block(same).same(&one) {
                    same += 1;
                }
                if same == BLOCKS {
                    self.tiles.tiles[first + at] = Tile::One(one.get(0));
                    continue;
                }
                let pixels = self.tiles.own(first + at).as_chunks_mut::<COLUMNS>().0;
                let start = (at * COLUMNS).wrapping_sub(skip);
                for (r, own) in pixels.iter_mut().enumerate() {
                    match rows[r].get(start..start.wrapping_add(COLUMNS)) {
                        Some(row) => own.copy_from_slice(row),
                        None => *own = std::array::from_fn(|c| *block(r * COLUMNS + c)),
                    }
                }
            }
        }
    }
}

/// Writes the pixels of `tiles` to `plane`, transparent over the same window.
/// O(p) for its p pixels, and as for [`Gradient::paint`].
struct Give<'r, 'a> {
    tiles: &'r mut Tiles<'a>,
    plane: &'r mut Plane,
}

impl Task for Give<'_, '_> {
    #[inline(always)]
    fn run(self) {
        let window = self.tiles.window;
        let [across, down] = places(&window);
        let skip = (blocks(&window).start - across.start * COLUMNS as i32) as usize;
        let sides = sides(&window);
        let mut one = CLEAR;
        for (y, x) in down.flat_map(|y| across.clone().map(move |x| (y, x))) {
            if self.tiles.tile([x, y]).is_clear() {
                continue;
            }
            let rows = self.tiles.rows(y);
            let pixels = self.tiles.read([x, y], &mut one);
            let start = ((x - across.start) as usize * COLUMNS).wrapping_sub(skip);
            for y in rows {
                let row = self.plane.span_mut(y, &window);
                let r = y.rem_euclid(ROWS as i32) as usize;
                let own = |c: usize| pixels[(r * COLUMNS + c) & (pixels.len() - 1)];
                if let Some(row) = row.get_mut(start..start.wrapping_add(COLUMNS)) {
                    row.copy_from_slice(&[own(0), own(1)]);
                    continue;
                }
                for c in 0..COLUMNS {
                    if let Some(block) = row.get_mut(start.wrapping_add(c)) {
                        *block = own(c);
                    }
                }
            }
        }
        // A tile may hold anything outside the window, a plane nothing.
        for (_, row) in self.plane.rows_mut() {
            row[0].keep(&sides[0]);
            row[row.len() - 1].keep(&sides[1]);
        }
    }
}

/// What [`Tiles::crop`] does.
struct Crop<'r, 'a>(&'r mut Tiles<'a>);

impl Task for Crop<'_, '_> {
    #[inline(always)]
    fn run(self) {
        let window = self.0.window;
        let [across, down] = places(&window);
        let mut covers = WHOLE;
        for y in down {
            for x in across.clone() {
                if holds(&window, [x, y]) || self.0.tile([x, y]).is_clear() {
                    continue;
                }
                within(&window, [x, y], &mut covers);
                for (block, cover) in self.0.hold([x, y]).iter_mut().zip(&covers) {
                    block.keep(cover);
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
