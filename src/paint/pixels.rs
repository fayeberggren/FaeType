//! A layer's pixels, and the loops that composite them.
//!
//! A row's pixels are held in blocks of eight ([`Block`]) that start at the
//! device x that are multiples of eight, and coverage in the same eights, so
//! one comparison skips eight that nothing covers. A [`Tiles`](super::tiles::Tiles)
//! layer holds tiles of blocks over a window of device pixels.

use std::ops::Range;

use super::{Bounds, Pixel, blend, blend::Mode, fraction};
pub(super) use crate::image::pixels::{Block, Form, LANES, encode_block, encoded, lanes};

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

/// Eight transparent pixels.
pub(super) const CLEAR: Block = Block([[0.0; LANES]; 4]);

impl Block {
    /// Makes clear those whose cover is 0, that of the others being 255. O(1).
    #[inline(always)]
    pub fn keep(&mut self, cover: &Cover) {
        // From one number, as [`weights`].
        let cover = u64::from_le_bytes(*cover);
        if cover == u64::MAX {
            return;
        }
        let kept = lanes(|i| (cover >> (8 * i) & 255) as u32 * 0x0101_0101);
        for values in &mut self.0 {
            *values = lanes(|i| f32::from_bits(values[i].to_bits() & kept[i]));
        }
    }

    /// Its alphas clamped to 0 to 1, and its colours to 0 to the alpha. O(1).
    #[inline(always)]
    pub fn clamped(&self) -> Block {
        let of = &self.0;
        let alpha = lanes(|i| fraction(of[3][i]));
        let color = |c: usize| lanes(|i| fraction(of[c][i]).min(alpha[i]));
        Block([color(0), color(1), color(2), alpha])
    }

    /// The part of `color` that each alpha is. O(1).
    #[inline(always)]
    pub fn tinted(&self, color: &Pixel) -> Block {
        let alpha = &self.0[3];
        Block::of(|c| lanes(|i| color[c] * fraction(alpha[i])))
    }

    /// Composites `source`, weighted by `cover`, source-over. O(1).
    #[inline(always)]
    pub fn cover(&mut self, source: &Block, cover: &Cover) {
        if *cover != [255; LANES] {
            self.over(source, &weights(cover));
        } else if source.is_opaque() {
            *self = *source;
        } else {
            // As under weights of 1.
            let (from, to) = (&source.0, &self.0);
            let left = lanes(|i| 1.0 - from[3][i]);
            *self = Block::of(|c| lanes(|i| from[c][i] + to[c][i] * left[i]));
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

/// The blocks that hold the pixels from `x0` to `x1`. O(1).
pub(super) fn blocks(bounds: &Bounds) -> Range<i32> {
    if bounds.is_empty() {
        return 0..0;
    }
    let lanes = LANES as i32;
    let more = i32::from(bounds.x1.rem_euclid(lanes) != 0);
    bounds.x0.div_euclid(lanes)..bounds.x1.div_euclid(lanes) + more
}

/// The pixels of the blocks that hold those of `bounds`, which a loop over
/// them works on. O(1).
pub(super) fn worked(bounds: &Bounds) -> u64 {
    ((blocks(bounds).len() as u64).saturating_mul(LANES as u64))
        .saturating_mul(bounds.height() as u64)
}
