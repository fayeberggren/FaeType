//! Images as paints: each device pixel's centre takes the bilinear sample of
//! the four texels around it, premultiplied before they mix, the image extended
//! past its edges.
//!
//! An upright image, moved, scaled, or mirrored but not turned, shows the same
//! columns of texels in every row of the device. So each of its rows is mixed
//! across once, and the device's rows between it and the next only mix the two.

use std::sync::Arc;

use super::gradient::{Extend, Solid};
use super::pixels::{self, Block, CENTERS, CLEAR, Cover, LANES, lanes, weights};
use super::tiles::{Brush, COLUMNS, Covers, Drawn, Pixels, Place, ROWS, Tile};
use super::{Affine, Bounds, Image, ImagePaint, Space, invert};
use crate::image::color::decode_table;

/// An image paint prepared for one fill.
#[derive(Clone, Debug)]
pub(super) struct Texture {
    /// Device pixels to texels, whose centres lie on halves.
    inverse: Affine,
    pub image: Arc<Image>,
    /// The linear light of each colour byte, in a picture that blends in it.
    decode: Option<&'static [f32; 256]>,
    extend: Extend,
}

/// The two texels around each of eight points along an axis, and the second
/// one's share of what shows there.
#[derive(Clone, Copy, Debug)]
struct Between {
    texels: [[usize; LANES]; 2],
    share: [f32; LANES],
}

impl Between {
    /// The first and the last texel. O(1).
    #[inline(always)]
    fn ends(&self) -> [usize; 2] {
        let texels = self.texels.as_flattened();
        texels.iter().fold([usize::MAX, 0], |[first, last], &at| {
            [first.min(at), last.max(at)]
        })
    }
}

/// What a block of pixels shows of each row of an upright image.
#[derive(Clone, Copy, Debug)]
struct Columns {
    texels: Between,
    ends: [usize; 2],
    /// Whether the first ones are neighbours, and the second those after them.
    run: bool,
    /// Whether only the first ones show.
    whole: bool,
}

/// Eight texels, their bytes from the lowest, transparent ones past the image's.
/// O(1).
#[inline(always)]
fn texels(image: &[[u8; 4]], at: impl Fn(usize) -> usize) -> [u32; LANES] {
    lanes(|i| {
        let texel = image.get(at(i));
        texel.map_or(0, |&texel| u32::from_le_bytes(texel))
    })
}

/// Wraps `at` into `0..n` according to `extend`. O(1).
#[inline(always)]
fn wrap_axis(extend: Extend, at: [i32; LANES], n: i32) -> [usize; LANES] {
    let wrapped = match extend {
        Extend::Pad => lanes(|i| at[i].clamp(0, n - 1)),
        Extend::Repeat => {
            let at = lanes(|i| if at[i] < n { at[i] } else { at[i] - n });
            lanes(|i| if at[i] < n { at[i] } else { at[i] - n })
        }
        Extend::Reflect => {
            let at = lanes(|i| if at[i] < 2 * n { at[i] } else { 0 });
            lanes(|i| at[i].min(2 * n - 1 - at[i]))
        }
    };
    lanes(|i| wrapped[i] as usize)
}

/// Writes or composites `block` into `dst` under non-zero `cover`. O(1).
#[inline(always)]
fn write_block<const OVER_CLEAR: bool>(dst: &mut Block, block: &Block, cover: &Cover) {
    if OVER_CLEAR {
        let bits = u64::from_ne_bytes(*cover);
        if bits == u64::MAX {
            *dst = *block;
        } else {
            let w = weights(cover);
            *dst = Block::of(|c| lanes(|i| block.0[c][i] * w[i]));
        }
    } else {
        dst.cover(block, cover);
    }
}

impl Texture {
    /// `paint` prepared for `space`; `None` for a transform that collapses the
    /// image. O(1).
    pub fn new(paint: &ImagePaint, space: Space) -> Option<Texture> {
        Some(Texture {
            inverse: invert(&paint.transform)?,
            image: paint.image.clone(),
            decode: (space == Space::Linear).then(decode_table),
            extend: paint.extend,
        })
    }

    /// Whether every row of the device shows the same columns of texels. O(1).
    pub fn is_upright(&self) -> bool {
        self.inverse[1] == 0.0 && self.inverse[2] == 0.0
    }

    /// The texels around the points `at` on an axis of `n` of them. O(1).
    #[inline(always)]
    fn between(&self, at: [f64; LANES], n: u32) -> Between {
        // An image's sides are far shorter than this.
        let n = n.clamp(1, 1 << 29) as i32;
        let period = f64::from(2 * n);
        let at = lanes(|i| at[i] - 0.5);
        let at = if self.extend == Extend::Pad {
            lanes(|i| {
                if at[i] > -1.0 {
                    at[i].min(f64::from(n))
                } else {
                    -1.0
                }
            })
        } else {
            // Whole periods moved.
            let at = lanes(|i| at[i] - (at[i] / period).floor() * period);
            lanes(|i| {
                if (0.0 <= at[i]) & (at[i] < period) {
                    at[i]
                } else {
                    0.0
                }
            })
        };
        let floor = lanes(|i| at[i].floor());
        // Adding 1,5 × 2⁵² leaves a whole number in the low bits.
        const WHOLE: f64 = 6_755_399_441_055_744.0;
        let first = lanes(|i| (floor[i] + WHOLE).to_bits() as i32);
        Between {
            texels: [
                wrap_axis(self.extend, first, n),
                wrap_axis(self.extend, lanes(|i| first[i].wrapping_add(1)), n),
            ],
            share: lanes(|i| (at[i] - floor[i]) as f32),
        }
    }

    /// Eight texels premultiplied in the picture's space. O(1).
    #[inline(always)]
    fn colors(&self, texels: [u32; LANES]) -> Block {
        let alpha = lanes(|i| (texels[i] >> 24) as i32 as f32 / 255.0);
        let mut colors = Block([[0.0; LANES], [0.0; LANES], [0.0; LANES], alpha]);
        match self.decode {
            Some(table) => {
                for (c, color) in colors.0[..3].iter_mut().enumerate() {
                    let steps = lanes(|i| texels[i] >> (8 * c) & 255);
                    let values = lanes(|i| table[steps[i] as usize & 255]);
                    *color = lanes(|i| values[i] * alpha[i]);
                }
            }
            None => {
                for (c, color) in colors.0[..3].iter_mut().enumerate() {
                    let steps = lanes(|i| texels[i] >> (8 * c) & 255);
                    let values = lanes(|i| steps[i] as i32 as f32 / 255.0);
                    *color = lanes(|i| values[i] * alpha[i]);
                }
            }
        }
        colors
    }

    /// Eight texels of a `row`, those at `columns`, mixed across. O(1).
    #[inline(always)]
    fn mix(&self, row: &[[u8; 4]], columns: &Columns) -> Block {
        let [first, second] = &columns.texels.texels;
        // Neighbours, as most are, load at once.
        if columns.run
            && let Some(run) = row.get(first[0]..first[0] + LANES + 1)
        {
            let block = self.colors(texels(run, |i| i));
            if columns.whole {
                return block;
            }
            let second = self.colors(texels(&run[1..], |i| i));
            return block.mix(&second, &columns.texels.share);
        }
        if columns.ends[1] < row.len() {
            // SAFETY: `columns.ends[1]` is the maximum index across both `first`
            // and `second`, so every lane index is strictly less than `row.len()`.
            let block = self.colors(lanes(|i| unsafe {
                u32::from_le_bytes(*row.get_unchecked(first[i]))
            }));
            if columns.whole {
                return block;
            }
            // SAFETY: `columns.ends[1]` covers every index in `second`.
            let second = self.colors(lanes(|i| unsafe {
                u32::from_le_bytes(*row.get_unchecked(second[i]))
            }));
            return block.mix(&second, &columns.texels.share);
        }
        let block = self.colors(texels(row, |i| first[i]));
        if columns.whole {
            return block;
        }
        let second = self.colors(texels(row, |i| second[i]));
        block.mix(&second, &columns.texels.share)
    }

    /// A brush of the image, of these `pixels`. O(1).
    pub fn brush<'a, 'b>(&'a self, pixels: &'a [u8]) -> impl Brush<'b> + use<'a, 'b> {
        Sample {
            texture: self,
            texels: pixels.as_chunks().0,
            columns: Vec::new(),
            first: 0,
            rows: None,
            solid: None,
            flat: false,
        }
    }

    /// The offsets of the pixels' centres of the block `at` along an axis of the
    /// device. O(1).
    #[inline(always)]
    fn centers(at: i32) -> [f64; LANES] {
        let first = f64::from(at) * LANES as f64;
        lanes(|i| first + CENTERS[i])
    }

    /// What the block `at` of a row shows of an upright image. O(1).
    #[inline(always)]
    fn columns(&self, at: i32) -> Columns {
        let [a, .., e, _] = self.inverse;
        let x = Texture::centers(at);
        let texels = self.between(lanes(|i| a * x[i] + e), self.image.size().width);
        let [first, second] = &texels.texels;
        let next = lanes(|i| first[0] + i);
        Columns {
            run: *first == next && *second == lanes(|i| next[i] + 1),
            whole: texels.share == [0.0; LANES],
            ends: texels.ends(),
            texels,
        }
    }
}

/// An image as a brush.
struct Sample<'a> {
    texture: &'a Texture,
    texels: &'a [[u8; 4]],
    /// Of an upright image, what the blocks from `first` on show of each row.
    columns: Vec<Columns>,
    first: i32,
    /// The rows of texels that those of a row of tiles show, their ends, and this one.
    rows: Option<(i32, Between, [usize; 2])>,
    /// The last texel that was all that a tile shows, as a brush, and whether it is of
    /// this one.
    solid: Option<([u8; 4], Solid)>,
    flat: bool,
}

/// The most texels along an axis under a tile that are looked at for one colour.
const LOOKED: usize = 64;

impl Sample<'_> {
    /// The rows of texels that those of the row `y` of tiles show of an upright image,
    /// and their ends. O(1).
    #[inline(always)]
    fn rows(&mut self, y: i32) -> (Between, [usize; 2]) {
        if let Some((row, rows, ends)) = self.rows
            && row == y
        {
            return (rows, ends);
        }
        let (texture, down) = (self.texture, Texture::centers(y));
        let [.., d, _, f] = texture.inverse;
        let height = texture.image.size().height;
        let rows = texture.between(lanes(|r| d * down[r] + f), height);
        let ends = rows.ends();
        self.rows = Some((y, rows, ends));
        (rows, ends)
    }

    /// The texel that is all that a tile shows, as in most of a pattern, if one is seen
    /// to be. O(1).
    #[inline(always)]
    fn flat(&mut self, [x, y]: Place) -> Option<[u8; 4]> {
        if !self.texture.is_upright() {
            return None;
        }
        let (_, [top, bottom]) = self.rows(y);
        let [mut left, mut right] = [usize::MAX, 0];
        for c in 0..COLUMNS as i32 {
            let at = (x * COLUMNS as i32 + c - self.first) as usize;
            if let Some(columns) = self.columns.get(at) {
                left = left.min(columns.ends[0]);
                right = right.max(columns.ends[1]);
            }
        }
        let size = self.texture.image.size();
        if size.width == 0
            || size.height == 0
            || left > right
            || right.wrapping_sub(left) > LOOKED
            || bottom.wrapping_sub(top) > LOOKED
        {
            return None;
        }
        let width = size.width as usize;
        let last = bottom.checked_mul(width)?.checked_add(right)?;
        if last >= self.texels.len() {
            return None;
        }
        let first = self.texels[top * width + left];
        if (bottom > top || right - left > 1)
            && (self.texels[top * width + right] != first
                || self.texels[bottom * width + left] != first
                || self.texels[last] != first
                || (right > left && self.texels[top * width + left + 1] != first))
        {
            return None;
        }
        for row in top..=bottom {
            let row = &self.texels[row * width + left..=row * width + right];
            let differs = |all, texel: &[u8; 4]| {
                all | (u32::from_ne_bytes(*texel) ^ u32::from_ne_bytes(first))
            };
            if row.iter().fold(0, differs) != 0 {
                return None;
            }
        }
        Some(first)
    }

    /// Writes or composites the image directly into `onto` on the blocks that
    /// `covers` covers. When `OVER_CLEAR` is true, every block of `onto` is
    /// overwritten without reading prior contents. O(1).
    #[inline(always)]
    fn paint_onto<const OVER_CLEAR: bool>(
        &mut self,
        [x, y]: Place,
        covers: &Covers,
        onto: &mut Pixels,
    ) {
        const { assert!(ROWS == LANES) };
        let (texture, image) = (self.texture, self.texels);
        let (size, [a, b, c, d, e, f]) = (texture.image.size(), texture.inverse);
        if size.width == 0 || size.height == 0 {
            if OVER_CLEAR {
                *onto = [CLEAR; COLUMNS * ROWS];
            }
            return;
        }
        let width = size.width as usize;
        let down = Texture::centers(y);
        let blocks = [0, 1].map(|c| x * COLUMNS as i32 + c);
        if !texture.is_upright() {
            let across = blocks.map(Texture::centers);
            for ((i, cover), dst) in covers.iter().enumerate().zip(onto.iter_mut()) {
                if *cover == [0; LANES] {
                    if OVER_CLEAR {
                        *dst = CLEAR;
                    }
                    continue;
                }
                let (left, y) = (&across[i % COLUMNS], down[i / COLUMNS]);
                let across = lanes(|i| a * left[i] + c * y + e);
                let down = lanes(|i| b * left[i] + d * y + f);
                let x = texture.between(across, size.width);
                let y = texture.between(down, size.height);
                let corner = |i: usize, j: usize| {
                    let (x, y) = (&x.texels[i], &y.texels[j]);
                    texels(image, |k| y[k] * width + x[k])
                };
                let [a0, a1] = [texture.colors(corner(0, 0)), texture.colors(corner(1, 0))];
                let [b0, b1] = [texture.colors(corner(0, 1)), texture.colors(corner(1, 1))];
                let (above, below) = (a0.mix(&a1, &x.share), b0.mix(&b1, &x.share));
                write_block::<OVER_CLEAR>(dst, &above.mix(&below, &y.share), cover);
            }
            return;
        }
        let (rows, _) = self.rows(y);
        for (c, at) in blocks.into_iter().enumerate() {
            let Some(columns) = self.columns.get((at - self.first) as usize) else {
                if OVER_CLEAR {
                    for r in 0..ROWS {
                        onto[r * COLUMNS + c] = CLEAR;
                    }
                }
                continue;
            };
            // The rows of texels above and below that of pixels, mixed across, and
            // which these are.
            let mut held = [(usize::MAX, Block::default()); 2];
            let mut first = 0;
            for r in 0..ROWS {
                let idx = r * COLUMNS + c;
                let cover = &covers[idx];
                if *cover == [0; LANES] {
                    if OVER_CLEAR {
                        onto[idx] = CLEAR;
                    }
                    continue;
                }
                let wanted = [rows.texels[0][r], rows.texels[1][r]];
                let share = rows.share[r];
                if held[first ^ 1].0 == wanted[0] || held[first].0 == wanted[1] {
                    first ^= 1;
                }
                for (i, wanted) in wanted.into_iter().enumerate() {
                    let held = &mut held[first ^ i];
                    if held.0 != wanted && (i == 0 || share != 0.0) {
                        let row = image
                            .get(wanted * width..(wanted + 1) * width)
                            .unwrap_or_default();
                        *held = (wanted, texture.mix(row, columns));
                    }
                }
                let (above, below) = (&held[first].1, &held[first ^ 1].1);
                let block = if share == 0.0 {
                    *above
                } else {
                    above.mix(below, &[share; LANES])
                };
                write_block::<OVER_CLEAR>(&mut onto[idx], &block, cover);
            }
        }
    }
}

impl<'a> Brush<'a> for Sample<'_> {
    #[inline(always)]
    fn start(&mut self, region: &Bounds) {
        if self.texture.is_upright() {
            let blocks = pixels::blocks(region);
            self.first = blocks.start;
            for at in blocks {
                self.columns.push(self.texture.columns(at));
            }
        }
    }

    #[inline(always)]
    fn tile(&mut self, place: Place, below: Option<Tile<'a>>) -> Drawn<'a> {
        let flat = self.flat(place);
        self.flat = flat.is_some();
        let Some(texel) = flat else {
            return Drawn::Pixels;
        };
        if texel[3] == 0 {
            return Drawn::Nothing;
        }
        match &mut self.solid {
            Some((of, solid)) if *of == texel => solid.tile(place, below),
            solid => {
                let color = self.texture.colors([u32::from_le_bytes(texel); LANES]);
                let (_, solid) = solid.insert((texel, Solid::new(color.get(0))));
                solid.tile(place, below)
            }
        }
    }

    #[inline(always)]
    fn pixels(&mut self, place: Place, covers: &Covers, onto: &mut Pixels) {
        if let Some((_, solid)) = &mut self.solid
            && self.flat
        {
            solid.pixels(place, covers, onto);
            return;
        }
        self.paint_onto::<false>(place, covers, onto);
    }

    #[inline(always)]
    fn pixels_over_clear(&mut self, place: Place, covers: &Covers, onto: &mut Pixels) {
        if let Some((_, solid)) = &mut self.solid
            && self.flat
        {
            solid.pixels_over_clear(place, covers, onto);
            return;
        }
        self.paint_onto::<true>(place, covers, onto);
    }
}
