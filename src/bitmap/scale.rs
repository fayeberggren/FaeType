//! Mipmapped resampling of texture-form RGBA8 images, colour premultiplied
//! in linear light and sRGB-encoded ([`Form::Texture`]): box-filtered
//! halvings while the image is at least twice the target size on an axis,
//! then bilinear sampling to the target, every filter computing on linear
//! premultiplied values, so filtering happens in linear light as sampling
//! a texture does.
//!
//! [`Form::Texture`]: crate::image::Form::Texture

use std::sync::OnceLock;

use crate::image::color::{srgb_decode, srgb_encode};

/// Linear light of each sRGB-encoded byte. O(256) once.
fn decoded() -> &'static [f32; 256] {
    static TABLE: OnceLock<[f32; 256]> = OnceLock::new();
    TABLE.get_or_init(|| std::array::from_fn(|i| srgb_decode(i as f64 / 255.0) as f32))
}

/// The sRGB-encoded byte of each 16-bit linear value. O(2¹⁶) once.
fn encoded() -> &'static [u8; 65536] {
    static TABLE: OnceLock<Box<[u8; 65536]>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = Box::new([0; 65536]);
        for (i, entry) in table.iter_mut().enumerate() {
            *entry = (srgb_encode(i as f64 / 65535.0) * 255.0).round() as u8;
        }
        table
    })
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
                let table = decoded();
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
                texels.push(sum.map(|s| (s / count * 65535.0).round() as u16));
            }
        }
        Level {
            width: columns.len(),
            height: rows.len(),
            texels: Texels::Linear(texels),
        }
    }

    /// Samples the level bilinearly at each target pixel's centre, edges
    /// clamped, into texture-form RGBA8. O(width × height of the target).
    fn sample(&self, width: usize, height: usize) -> Vec<u8> {
        let table = encoded();
        let place = |i: usize, target: usize, source: usize| -> (usize, usize, f32) {
            let at = ((i as f32 + 0.5) * source as f32 / target as f32 - 0.5)
                .clamp(0.0, (source - 1) as f32);
            let low = at.floor() as usize;
            (low, (low + 1).min(source - 1), at - low as f32)
        };
        let mut out = Vec::with_capacity(4 * width * height);
        for y in 0..height {
            let (y0, y1, fy) = place(y, height, self.height);
            for x in 0..width {
                let (x0, x1, fx) = place(x, width, self.width);
                let [a, b, c, d] = [
                    self.texel(x0, y0),
                    self.texel(x1, y0),
                    self.texel(x0, y1),
                    self.texel(x1, y1),
                ];
                let value: [f32; 4] = std::array::from_fn(|i| {
                    let top = a[i] + (b[i] - a[i]) * fx;
                    let bottom = c[i] + (d[i] - c[i]) * fx;
                    top + (bottom - top) * fy
                });
                let alpha = value[3].clamp(0.0, 1.0);
                for &channel in &value[..3] {
                    // Premultiplied colour stays within its alpha.
                    let linear = channel.clamp(0.0, alpha);
                    out.push(table[(linear * 65535.0).round() as usize]);
                }
                out.push((alpha * 255.0).round() as u8);
            }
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
