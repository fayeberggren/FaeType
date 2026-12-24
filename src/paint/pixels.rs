//! A layer's pixels, and the loops that composite them.
//!
//! A row's pixels are held in blocks of eight ([`Block`]) that start at the
//! device x that are multiples of eight, and coverage in the same eights, so
//! one comparison skips eight that nothing covers. A [`Plane`] holds the blocks
//! over a window of device pixels.

use std::ops::Range;

use super::{Bounds, blend, blend::Mode};
pub(super) use crate::image::pixels::{Block, Encode, Form, LANES, lanes};
use crate::simd::{Kernel, Task};

/// The coverage of eight neighbouring pixels, of 255.
pub(super) type Cover = [u8; LANES];

/// Where the centres of a block's pixels lie from its left side.
pub(super) const CENTERS: [f64; LANES] = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5];

/// The shares that coverage of 255 is. O(1).
#[inline(always)]
pub(super) fn weights(cover: &Cover) -> [f32; LANES] {
    let cover = u64::from_le_bytes(*cover);
    lanes(|i| (cover >> (8 * i) & 255) as u32 as i32 as f32 / 255.0)
}

impl Block {
    /// Composites `source`, weighted by `cover`, source-over. O(1).
    #[inline(always)]
    pub fn cover(&mut self, source: &Block, cover: &Cover) {
        if *cover == [255; LANES] && source.0[3] == [1.0; LANES] {
            *self = *source;
        } else {
            self.over(source, &weights(cover));
        }
    }

    /// Composites `source`, each pixel weighted by its own of `weights`,
    /// source-over. O(1).
    #[inline(always)]
    pub fn over(&mut self, source: &Block, weights: &[f32; LANES]) {
        let (from, to) = (&source.0, &self.0);
        let left = lanes(|i| 1.0 - from[3][i] * weights[i]);
        *self = Block::of(|c| lanes(|i| from[c][i] * weights[i] + to[c][i] * left[i]));
    }

    /// It composited onto `below` under `mode`. O(1).
    #[inline(always)]
    pub fn onto(self, below: &Block, mode: Mode) -> Block {
        match mode.fractions() {
            Some(fractions) => self.zip(below, |s, d| fractions.composite(s, d)),
            None => blend::composite(mode, &self, below),
        }
    }

    /// Composites `source` under `mode`, each pixel taking `effect` of the
    /// way from what it is to the result. O(1).
    #[inline(always)]
    pub fn composite(&mut self, mode: Mode, source: Block, effect: &[f32; LANES]) {
        *self = self.mix(&source.onto(self, mode), effect);
    }
}

/// Values in blocks of eight over a window of device pixels, such as a
/// layer's colour or a shape's coverage, zero everywhere else.
#[derive(Clone, Debug, Default)]
pub(super) struct Plane<T> {
    window: Bounds,
    /// The blocks that hold the window's rows, top to bottom.
    values: Vec<T>,
}

/// One row of a plane, or none of its values outside its window.
#[derive(Clone, Copy, Debug)]
pub(super) struct Row<'a, T> {
    window: Bounds,
    values: &'a [T],
}

/// The blocks that hold the pixels from `x0` to `x1`. O(1).
pub(super) fn blocks(bounds: &Bounds) -> Range<i32> {
    let lanes = LANES as i32;
    let more = i32::from(bounds.x1.rem_euclid(lanes) != 0);
    bounds.x0.div_euclid(lanes)..bounds.x1.div_euclid(lanes) + more
}

/// The pixels of the blocks that hold those of `bounds`, which a loop over
/// them works on. O(1).
pub(super) fn worked(bounds: &Bounds) -> u64 {
    (blocks(bounds).len() * LANES) as u64 * bounds.height() as u64
}

/// Which pixels of the first and the last of [`blocks`] lie right of
/// `bounds`' left side and left of its right one: 255 for each, 0 for the
/// others. O(1).
pub(super) fn sides(bounds: &Bounds) -> [Cover; 2] {
    let lanes = LANES as i32;
    let (first, past) = (bounds.x0.rem_euclid(lanes), (-bounds.x1).rem_euclid(lanes));
    let within = |within: bool| if within { 255 } else { 0 };
    [
        std::array::from_fn(|i| within(i as i32 >= first)),
        std::array::from_fn(|i| within((i as i32) < lanes - past)),
    ]
}

impl<T: Copy + Default> Plane<T> {
    /// Zeros over `window`. O(p) for its p pixels.
    pub fn new(window: Bounds) -> Plane<T> {
        let mut plane = Plane {
            window,
            values: Vec::new(),
        };
        plane.reset(window);
        plane
    }

    /// One over `window` that holds no values, which only count. O(1).
    pub fn counted(window: Bounds) -> Plane<T> {
        Plane {
            window,
            values: Vec::new(),
        }
    }

    /// Makes it zeros over `window`, in the memory it holds. O(p) for its p
    /// pixels.
    pub fn reset(&mut self, window: Bounds) {
        self.window = window;
        self.values.clear();
        self.values
            .resize(blocks(&window).len() * window.height(), T::default());
    }

    pub fn window(&self) -> Bounds {
        self.window
    }

    /// The bytes of a plane over `window`. O(1).
    pub fn size(window: &Bounds) -> u64 {
        worked(window) / LANES as u64 * size_of::<T>() as u64
    }

    /// The bytes its values take, or would.
    pub fn bytes(&self) -> u64 {
        Plane::<T>::size(&self.window)
    }

    pub fn values_mut(&mut self) -> &mut [T] {
        &mut self.values
    }

    /// The row at `y`. O(1).
    pub fn row(&self, y: i32) -> Row<'_, T> {
        let within = y >= self.window.y0 && y < self.window.y1;
        Row {
            window: self.window,
            values: if within {
                &self.values[self.range(y, &self.window)]
            } else {
                &[]
            },
        }
    }

    /// The blocks of the row at `y` that hold the pixels from `within.x0`
    /// to `within.x1`, all in the window. O(1).
    pub fn span(&self, y: i32, within: &Bounds) -> &[T] {
        &self.values[self.range(y, within)]
    }

    /// [`Self::span`], to write. O(1).
    pub fn span_mut(&mut self, y: i32, within: &Bounds) -> &mut [T] {
        let range = self.range(y, within);
        &mut self.values[range]
    }

    fn range(&self, y: i32, within: &Bounds) -> Range<usize> {
        let (own, part) = (blocks(&self.window), blocks(within));
        let start = (y - self.window.y0) as usize * own.len();
        start + (part.start - own.start) as usize..start + (part.end - own.start) as usize
    }
}

impl<'a, T: Copy + Default> Row<'a, T> {
    pub fn values(&self) -> &'a [T] {
        self.values
    }

    /// The block `at`, if the plane has it. O(1).
    #[inline(always)]
    pub fn get(&self, at: i32) -> Option<&'a T> {
        let index = at.wrapping_sub(self.window.x0.div_euclid(LANES as i32)) as u32 as usize;
        self.values.get(index)
    }

    /// The block `at`, zeros where the plane has none. O(1).
    #[inline(always)]
    pub fn block(&self, at: i32) -> T {
        self.get(at).copied().unwrap_or_default()
    }
}

impl Row<'_, Block> {
    /// The eight pixels from `x` on, transparent outside the window. O(1).
    #[inline(always)]
    pub fn from(&self, x: i32) -> Block {
        let (at, skip) = (
            x.div_euclid(LANES as i32),
            x.rem_euclid(LANES as i32) as usize,
        );
        let mut block = self.block(at);
        if skip > 0 {
            for (values, next) in block.0.iter_mut().zip(self.block(at + 1).0) {
                let both = [*values, next];
                *values = lanes(|i| both.as_flattened()[skip + i]);
            }
        }
        block
    }
}

impl Plane<Block> {
    /// Sets each block to what `row` gives for its y, given the x of the
    /// block's first pixel and the block, within the window. O(p) for its p
    /// pixels.
    pub fn map<F: Fn(i32, Block) -> Block>(&mut self, row: impl Fn(i32) -> F) {
        Kernel::chosen().run(Map { plane: self, row });
    }
}

/// [`Plane::map`]'s loop.
struct Map<'a, R> {
    plane: &'a mut Plane<Block>,
    row: R,
}

impl<F: Fn(i32, Block) -> Block, R: Fn(i32) -> F> Task for Map<'_, R> {
    #[inline(always)]
    fn run(self) {
        let window = self.plane.window;
        let (across, sides) = (blocks(&window), sides(&window));
        let rows = self.plane.values.chunks_exact_mut(across.len().max(1));
        for (y, row) in (window.y0..).zip(rows) {
            let color = (self.row)(y);
            for (at, block) in across.clone().zip(&mut *row) {
                *block = color(at * LANES as i32, *block);
            }
            for (at, side) in [0, row.len() - 1].into_iter().zip(sides) {
                for values in &mut row[at].0 {
                    *values = lanes(|i| if side[i] == 0 { 0.0 } else { values[i] });
                }
            }
        }
    }
}
