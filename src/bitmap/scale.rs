//! Mipmapped resampling of texture-form RGBA8 images, colour premultiplied
//! in linear light and sRGB-encoded ([`Form::Texture`]): box-filtered
//! halvings while the image is at least twice the target size on an axis,
//! then bilinear sampling to the target, every filter computing on linear
//! premultiplied values, so filtering happens in linear light as sampling
//! a texture does.
//!
//! [`Form::Texture`]: crate::image::Form::Texture

use crate::image::color::decode_table;
use crate::image::pixels::{Block, Encode, Form, LANES};
use crate::simd::Kernel;

/// `v` from 0 to 1 in steps of 1/65535, rounded to the nearest: a half is
/// rounded up, and as the addend is the last value below one, nothing less
/// is. O(1).
fn quantize(v: f32) -> u16 {
    (v * 65535.0 + 0.499_999_97) as u16
}

/// An image to sample: the texture-form bytes it starts as, or a level of
/// 16-bit linear premultiplied texels a halving made.
enum Texels<'a> {
    Bytes(&'a [u8]),
    Linear(Vec<[u16; 4]>),
}

struct Level<'a> {
    width: usize,
    height: usize,
    texels: Texels<'a>,
}

impl Level<'_> {
    /// The texel at `x`, `y`, linear premultiplied on 0 to 1. O(1).
    fn texel(&self, x: usize, y: usize) -> [f32; 4] {
        let at = y * self.width + x;
        match &self.texels {
            Texels::Bytes(bytes) => {
                let table = decode_table();
                let pixel = &bytes[4 * at..4 * at + 4];
                [
                    table[usize::from(pixel[0])],
                    table[usize::from(pixel[1])],
                    table[usize::from(pixel[2])],
                    f32::from(pixel[3]) / 255.0,
                ]
            }
            Texels::Linear(texels) => texels[at].map(|v| f32::from(v) / 65535.0),
        }
    }

    /// Halves the axes `halve` names by a box filter: each texel averages
    /// two of the level's, three at the end of an odd axis, so every
    /// texel contributes. O(width × height).
    fn halve(&self, halve: [bool; 2]) -> Level<'static> {
        let spans = |size: usize, halve: bool| -> Vec<(usize, usize)> {
            if !halve {
                return (0..size).map(|i| (i, 1)).collect();
            }
            let half = size / 2;
            (0..half)
                .map(|i| (2 * i, if i + 1 == half { size - 2 * i } else { 2 }))
                .collect()
        };
        let columns = spans(self.width, halve[0]);
        let rows = spans(self.height, halve[1]);
        let mut texels = Vec::with_capacity(columns.len() * rows.len());
        for &(y, rows_spanned) in &rows {
            for &(x, columns_spanned) in &columns {
                let mut sum = [0.0f32; 4];
                for dy in 0..rows_spanned {
                    for dx in 0..columns_spanned {
                        let texel = self.texel(x + dx, y + dy);
                        for (s, t) in sum.iter_mut().zip(texel) {
                            *s += t;
                        }
                    }
                }
                let count = (rows_spanned * columns_spanned) as f32;
                texels.push(sum.map(|s| quantize(s / count)));
            }
        }
        Level {
            width: columns.len(),
            height: rows.len(),
            texels: Texels::Linear(texels),
        }
    }

    /// Samples the level bilinearly at each target pixel's centre, edges
    /// clamped, into texture-form RGBA8: across each of its rows once, then
    /// down between the two nearest. O(width × height of the target), which
    /// is more than half the level's size on each axis.
    fn sample(&self, width: usize, height: usize) -> Vec<u8> {
        let place = |i: usize, target: usize, source: usize| -> (usize, usize, f32) {
            let at = ((i as f32 + 0.5) * source as f32 / target as f32 - 0.5)
                .clamp(0.0, (source - 1) as f32);
            let low = at.floor() as usize;
            (low, (low + 1).min(source - 1), at - low as f32)
        };
        let lerp = |a: [f32; 4], b: [f32; 4], t: f32| -> [f32; 4] {
            std::array::from_fn(|i| a[i] + (b[i] - a[i]) * t)
        };
        let columns: Vec<_> = (0..width).map(|x| place(x, width, self.width)).collect();
        let blank = vec![Block::default(); width.div_ceil(LANES)];
        // The last two rows sampled across, each after its place in the level.
        let mut near = [(usize::MAX, blank.clone()), (usize::MAX, blank.clone())];
        let mut row = blank;
        let mut out = vec![0; 4 * width * height];
        for (y, out) in out.chunks_exact_mut(4 * width).enumerate() {
            let (y0, y1, fy) = place(y, height, self.height);
            if near[1].0 == y0 {
                near.swap(0, 1);
            }
            for ((held, across), y) in near.iter_mut().zip([y0, y1]) {
                if *held != y {
                    *held = y;
                    for (x, &(x0, x1, fx)) in columns.iter().enumerate() {
                        let value = lerp(self.texel(x0, y), self.texel(x1, y), fx);
                        across[x / LANES].set(x % LANES, value);
                    }
                }
            }
            let [(_, top), (_, bottom)] = &near;
            for (row, (top, bottom)) in row.iter_mut().zip(top.iter().zip(bottom)) {
                *row = top.zip(bottom, |a, b| lerp(a, b, fy));
            }
            Kernel::chosen().run(Encode {
                row: &row,
                above: None,
                skip: 0,
                form: Form::Linear,
                out,
            });
        }
        out
    }
}

/// Resamples the texture-form RGBA8 image `pixels` of `width` × `height`
/// to `target_width` × `target_height`, all at least 1: unchanged at its
/// own size, else halved while at least twice the target on an axis, then
/// sampled bilinearly. O(width × height + target width × target height).
pub fn resize(
    pixels: &[u8],
    width: usize,
    height: usize,
    target_width: usize,
    target_height: usize,
) -> Vec<u8> {
    debug_assert_eq!(pixels.len(), 4 * width * height);
    if (width, height) == (target_width, target_height) {
        return pixels.to_vec();
    }
    let mut level = Level {
        width,
        height,
        texels: Texels::Bytes(pixels),
    };
    loop {
        let halve = [
            level.width >= 2 * target_width,
            level.height >= 2 * target_height,
        ];
        if halve == [false, false] {
            break;
        }
        level = level.halve(halve);
    }
    level.sample(target_width, target_height)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::color::{srgb_decode, srgb_encode};

    #[test]
    fn halves_by_box_filters_in_linear_light() {
        // Black and white columns average to linear half, sRGB 188.
        let pixels = [0, 0, 0, 255, 255, 255, 255, 255].repeat(2);
        let half = resize(&pixels, 2, 2, 1, 1);
        assert_eq!(half, [188, 188, 188, 255]);
        // Opaque white beside transparent black: premultiplied half.
        let pixels = [255, 255, 255, 255, 0, 0, 0, 0];
        assert_eq!(resize(&pixels, 2, 1, 1, 1), [188, 188, 188, 128]);
        // An odd axis's last texel averages three.
        let mut pixels = Vec::new();
        for value in [255u8, 255, 0] {
            pixels.extend([value, value, value, 255]);
        }
        let third = resize(&pixels, 3, 1, 1, 1);
        let expected = (srgb_encode(2.0 / 3.0) * 255.0).round() as u8;
        assert_eq!(third, [expected, expected, expected, 255]);
    }

    /// The resampling in `f64`, unquantized between levels: box halvings
    /// while at least twice the target, then bilinear sampling. O(width ×
    /// height + target pixels).
    fn reference(pixels: &[u8], size: [usize; 2], target: [usize; 2]) -> Vec<u8> {
        let mut level: Vec<[f64; 4]> = pixels
            .chunks(4)
            .map(|p| {
                let c = |v: u8| srgb_decode(f64::from(v) / 255.0);
                [c(p[0]), c(p[1]), c(p[2]), f64::from(p[3]) / 255.0]
            })
            .collect();
        let [mut width, mut height] = size;
        // Each output index's source span on an axis halved or not.
        let spans = |size: usize, halve: bool| -> Vec<Vec<usize>> {
            if !halve {
                return (0..size).map(|i| vec![i]).collect();
            }
            let half = size / 2;
            (0..half)
                .map(|i| {
                    let end = if i + 1 == half { size } else { 2 * i + 2 };
                    (2 * i..end).collect()
                })
                .collect()
        };
        while width >= 2 * target[0] || height >= 2 * target[1] {
            let columns = spans(width, width >= 2 * target[0]);
            let rows = spans(height, height >= 2 * target[1]);
            let mut next = Vec::new();
            for row in &rows {
                for column in &columns {
                    let mut sum = [0.0; 4];
                    for &y in row {
                        for &x in column {
                            for (s, v) in sum.iter_mut().zip(level[y * width + x]) {
                                *s += v;
                            }
                        }
                    }
                    next.push(sum.map(|s| s / (row.len() * column.len()) as f64));
                }
            }
            (width, height, level) = (columns.len(), rows.len(), next);
        }
        let place = |i: usize, target: usize, size: usize| {
            let at = ((i as f64 + 0.5) * size as f64 / target as f64 - 0.5)
                .clamp(0.0, (size - 1) as f64);
            let low = at.floor() as usize;
            (low, (low + 1).min(size - 1), at - low as f64)
        };
        let mut out = Vec::new();
        for y in 0..target[1] {
            let (y0, y1, fy) = place(y, target[1], height);
            for x in 0..target[0] {
                let (x0, x1, fx) = place(x, target[0], width);
                let texel = |x: usize, y: usize| level[y * width + x];
                let value: [f64; 4] = std::array::from_fn(|i| {
                    let top = texel(x0, y0)[i] * (1.0 - fx) + texel(x1, y0)[i] * fx;
                    let bottom = texel(x0, y1)[i] * (1.0 - fx) + texel(x1, y1)[i] * fx;
                    top * (1.0 - fy) + bottom * fy
                });
                let alpha = value[3].clamp(0.0, 1.0);
                for &c in &value[..3] {
                    out.push((srgb_encode(c.clamp(0.0, alpha)) * 255.0).round() as u8);
                }
                out.push((alpha * 255.0).round() as u8);
            }
        }
        out
    }

    #[test]
    fn matches_an_unquantized_reference_within_one_step() {
        let mut state = 0x2545_f491u32;
        let pixels: Vec<u8> = (0..4 * 7 * 5)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                state as u8
            })
            .collect();
        for target in [[3, 2], [1, 1], [5, 4], [2, 5], [12, 9], [3, 7]] {
            let got = resize(&pixels, 7, 5, target[0], target[1]);
            let want = reference(&pixels, [7, 5], target);
            assert_eq!(got.len(), want.len());
            for (i, (&a, &b)) in got.iter().zip(&want).enumerate() {
                assert!(a.abs_diff(b) <= 1, "{target:?} byte {i}: {a} for {b}");
            }
        }
    }

    #[test]
    fn keeps_its_own_size_and_samples_bilinearly_otherwise() {
        let pixels: Vec<u8> = (0..16).map(|i| (i * 16) as u8).collect();
        assert_eq!(resize(&pixels, 2, 2, 2, 2), pixels);
        // Upscaling a uniform image keeps it uniform.
        let gray = [120, 120, 120, 255].repeat(4);
        let large = resize(&gray, 2, 2, 5, 3);
        assert_eq!(large.len(), 4 * 15);
        assert!(large.chunks(4).all(|p| p == [120, 120, 120, 255]));
        // 8 to 3 halves once to 4, then samples between texels.
        let mut ramp = Vec::new();
        for x in 0..8u8 {
            ramp.extend([0, 0, 0, x * 32]);
        }
        let small = resize(&ramp, 8, 1, 3, 1);
        let alphas: Vec<u8> = small.chunks(4).map(|p| p[3]).collect();
        assert!(alphas.windows(2).all(|w| w[0] < w[1]), "{alphas:?}");
        assert!(small.chunks(4).all(|p| p[..3] == [0, 0, 0]));
    }
}
