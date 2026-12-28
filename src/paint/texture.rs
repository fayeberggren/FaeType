//! Images as paints: each device pixel's centre takes the bilinear sample of
//! the four texels around it, premultiplied before they mix, the image extended
//! past its edges.
//!
//! An upright image, moved, scaled, or mirrored but not turned, shows the same
//! columns of texels in every row of the device. So each of its rows is mixed
//! across once, and the device's rows between it and the next only mix the two.

use std::sync::Arc;

use super::gradient::Extend;
use super::pixels::{self, Block, CENTERS, Cover, LANES, Plane, lanes};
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

/// Eight texels, their bytes from the lowest, transparent ones past the image's.
/// O(1).
#[inline(always)]
fn texels(image: &[[u8; 4]], at: impl Fn(usize) -> usize) -> [u32; LANES] {
    lanes(|i| {
        let texel = image.get(at(i));
        texel.map_or(0, |&texel| u32::from_le_bytes(texel))
    })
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
        let wrap = |at: [i32; LANES]| match self.extend {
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
        let texels = [wrap(first), wrap(lanes(|i| first[i].wrapping_add(1)))];
        Between {
            texels: [
                lanes(|i| texels[0][i] as usize),
                lanes(|i| texels[1][i] as usize),
            ],
            share: lanes(|i| (at[i] - floor[i]) as f32),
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
        if size.width == 0 || size.height == 0 {
            return;
        }
        let (width, image) = (size.width as usize, pixels.as_chunks().0);
        let across = pixels::blocks(region);
        // The centres of a block's pixels.
        let centers = |at: i32| {
            let left = f64::from(at) * LANES as f64;
            lanes(|i| left + CENTERS[i])
        };
        let [a, b, c, d, e, f] = self.inverse;
        if !self.is_upright() {
            for y in region.y0..region.y1 {
                let rows = plane
                    .span_mut(y, region)
                    .iter_mut()
                    .zip(cover.span(y, region));
                let y = f64::from(y) + 0.5;
                for (at, (block, cover)) in across.clone().zip(rows) {
                    if *cover == [0; LANES] {
                        continue;
                    }
                    let left = centers(at);
                    let x = lanes(|i| a * left[i] + c * y + e);
                    let y = lanes(|i| b * left[i] + d * y + f);
                    let x = self.between(x, size.width);
                    let y = self.between(y, size.height);
                    let corner = |i: usize, j: usize| {
                        let (x, y) = (&x.texels[i], &y.texels[j]);
                        texels(image, |k| y[k] * width + x[k])
                    };
                    let [a0, a1] = [self.colors(corner(0, 0)), self.colors(corner(1, 0))];
                    let [b0, b1] = [self.colors(corner(0, 1)), self.colors(corner(1, 1))];
                    let (above, below) = (a0.mix(&a1, &x.share), b0.mix(&b1, &x.share));
                    block.cover(&above.mix(&below, &y.share), cover);
                }
            }
            return;
        }
        // The columns each block shows, whether they are neighbours, and whether
        // only the first of each two shows.
        let columns: Vec<(Between, bool, bool)> = across
            .map(|at| {
                let x = centers(at);
                let columns = self.between(lanes(|i| a * x[i] + e), size.width);
                let [first, second] = &columns.texels;
                let next = lanes(|i| first[0] + i);
                let run = *first == next && *second == lanes(|i| next[i] + 1);
                (columns, run, columns.share == [0.0; LANES])
            })
            .collect();
        // The rows of texels above and below the device's, mixed across.
        let mut rows = [0; 2].map(|_| (usize::MAX, vec![Block::default(); columns.len()]));
        for y in region.y0..region.y1 {
            let at = self.between([d * (f64::from(y) + 0.5) + f; LANES], size.height);
            let (wanted, share) = ([at.texels[0][0], at.texels[1][0]], at.share);
            if rows[1].0 == wanted[0] || rows[0].0 == wanted[1] {
                rows.swap(0, 1);
            }
            for (i, ((held, blocks), wanted)) in rows.iter_mut().zip(wanted).enumerate() {
                if *held == wanted || i == 1 && share[0] == 0.0 {
                    continue;
                }
                *held = wanted;
                let row = image
                    .get(wanted * width..(wanted + 1) * width)
                    .unwrap_or_default();
                for (block, (columns, run, whole)) in blocks.iter_mut().zip(&columns) {
                    let [first, second] = &columns.texels;
                    let run = row.get(first[0]..first[0] + LANES + 1).filter(|_| *run);
                    let side = |at: &[usize; LANES], skip: usize| match run {
                        Some(run) => texels(&run[skip..skip + LANES], |i| i),
                        None => texels(row, |i| at[i]),
                    };
                    *block = self.colors(side(first, 0));
                    if !whole {
                        *block = block.mix(&self.colors(side(second, 1)), &columns.share);
                    }
                }
            }
            let [(_, above), (_, below)] = &rows;
            let blocks = plane.span_mut(y, region).iter_mut();
            let blocks = blocks.zip(cover.span(y, region));
            for ((block, cover), (above, below)) in blocks.zip(above.iter().zip(below)) {
                if *cover == [0; LANES] {
                    continue;
                }
                if share[0] == 0.0 {
                    block.cover(above, cover);
                } else {
                    block.cover(&above.mix(below, &share), cover);
                }
            }
        }
    }
}
