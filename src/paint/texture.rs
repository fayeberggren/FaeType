//! Images as paints: each device pixel's centre takes the bilinear sample of
//! the four texels around it, premultiplied before they mix, the image extended
//! past its edges.
//!
//! An upright image, moved, scaled, or mirrored but not turned, shows the same
//! columns of texels in every row of the device. So each of its rows is mixed
//! across once, and the device's rows between it and the next only mix the two.

use std::sync::Arc;

use super::gradient::Extend;
use super::pixels::{self, Block, Cover, LANES, Plane, lanes};
use super::{Affine, Bounds, Image, ImagePaint, Space, apply, invert};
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

/// The two texels around a point along an axis, [`NOWHERE`] for none, and the
/// second's share of what shows there.
#[derive(Clone, Copy, Debug, Default)]
struct Between {
    texels: [usize; 2],
    share: f32,
}

/// Where no texel is, whose colour is transparent.
const NOWHERE: usize = usize::MAX;

/// The texel at `x` of a row, its bytes from the lowest, transparent past it.
/// O(1).
#[inline(always)]
fn texel(row: &[[u8; 4]], x: usize) -> u32 {
    row.get(x).map_or(0, |&texel| u32::from_le_bytes(texel))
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

    /// The texels around `at` on an axis of `n` of them. O(1).
    #[inline(always)]
    fn between(&self, at: f64, n: u32) -> Between {
        let (at, n) = (at - 0.5, i64::from(n));
        if n == 0 || !at.is_finite() {
            return Between {
                texels: [NOWHERE; 2],
                share: 0.0,
            };
        }
        let at = match self.extend {
            Extend::Pad => at.clamp(-1.0, n as f64),
            // Whole periods moved, so that the indices stay small.
            Extend::Repeat | Extend::Reflect => {
                let period = (2 * n) as f64;
                at - (at / period).floor() * period
            }
        };
        let first = at.floor();
        let wrap = |i: i64| match self.extend {
            Extend::Pad => i.clamp(0, n - 1),
            Extend::Repeat => i.rem_euclid(n),
            Extend::Reflect => {
                let i = i.rem_euclid(2 * n);
                i.min(2 * n - 1 - i)
            }
        } as usize;
        Between {
            texels: [wrap(first as i64), wrap(first as i64 + 1)],
            share: (at - first) as f32,
        }
    }

    /// Eight texels premultiplied in the picture's space. O(1).
    #[inline(always)]
    fn colors(&self, texels: [u32; LANES]) -> Block {
        let step = |c: usize, i: usize| texels[i] >> (8 * c) & 255;
        let fraction = |c: usize| lanes(|i| step(c, i) as i32 as f32 / 255.0);
        let alpha = fraction(3);
        Block::of(|c| match self.decode {
            _ if c == 3 => alpha,
            Some(table) => lanes(|i| table[step(c, i) as usize & 255] * alpha[i]),
            None => {
                let color = fraction(c);
                lanes(|i| color[i] * alpha[i])
            }
        })
    }

    /// Composites the image, of these `pixels`, onto the pixels `region` of
    /// `plane`, source-over, weighted by `cover`. O(p) for the region's p
    /// pixels.
    #[inline(always)]
    pub fn fill(
        &self,
        pixels: &[u8],
        region: &Bounds,
        cover: &Plane<Cover>,
        plane: &mut Plane<Block>,
    ) {
        let size = self.image.size();
        let (width, texels) = (size.width as usize, pixels.as_chunks().0);
        let row = |y: usize| {
            let start = y.checked_mul(width);
            let row = start.and_then(|start| texels.get(start..start + width));
            row.unwrap_or_default()
        };
        let across = pixels::blocks(region);
        let centers =
            |at: i32| -> [f64; LANES] { lanes(|i| f64::from(at) * LANES as f64 + i as f64 + 0.5) };
        if !self.is_upright() {
            for y in region.y0..region.y1 {
                let blocks = across.clone().zip(plane.span_mut(y, region));
                for ((at, block), cover) in blocks.zip(cover.span(y, region)) {
                    if *cover == [0; LANES] {
                        continue;
                    }
                    let x = centers(at);
                    let at = lanes(|i| apply(&self.inverse, [x[i], f64::from(y) + 0.5]));
                    let x = lanes(|i| self.between(at[i][0], size.width));
                    let y = lanes(|i| self.between(at[i][1], size.height));
                    let corner = |i: usize, j: usize| {
                        self.colors(lanes(|k| texel(row(y[k].texels[j]), x[k].texels[i])))
                    };
                    let share = lanes(|i| x[i].share);
                    let above = corner(0, 0).mix(&corner(1, 0), &share);
                    let below = corner(0, 1).mix(&corner(1, 1), &share);
                    block.cover(&above.mix(&below, &lanes(|i| y[i].share)), cover);
                }
            }
            return;
        }
        let [a, _, _, d, e, f] = self.inverse;
        let columns: Vec<[Between; LANES]> = across
            .map(|at| {
                let x = centers(at);
                lanes(|i| self.between(a * x[i] + e, size.width))
            })
            .collect();
        // The rows of texels above and below the device's, mixed across.
        let mut rows = [0; 2].map(|_| (NOWHERE, vec![Block::default(); columns.len()]));
        for y in region.y0..region.y1 {
            let Between { texels, share } = self.between(d * (f64::from(y) + 0.5) + f, size.height);
            if rows[1].0 == texels[0] || rows[0].0 == texels[1] {
                rows.swap(0, 1);
            }
            for ((held, blocks), wanted) in rows.iter_mut().zip(texels) {
                if *held == wanted {
                    continue;
                }
                *held = wanted;
                let row = row(wanted);
                for (block, columns) in blocks.iter_mut().zip(&columns) {
                    let side = |i: usize| self.colors(lanes(|k| texel(row, columns[k].texels[i])));
                    *block = side(0).mix(&side(1), &lanes(|i| columns[i].share));
                }
            }
            let [(_, above), (_, below)] = &rows;
            let blocks = plane.span_mut(y, region).iter_mut();
            let blocks = blocks.zip(cover.span(y, region));
            for ((block, cover), (above, below)) in blocks.zip(above.iter().zip(below)) {
                if *cover != [0; LANES] {
                    block.cover(&above.mix(below, &[share; LANES]), cover);
                }
            }
        }
    }
}
