//! Premultiplied pixels in blocks of eight, and the loop that encodes them.
//!
//! A block holds each component's eight values together, so a loop over its
//! pixels computes all eight at once. What a loop does to a pixel is written
//! once, for one pixel; every CPU level runs it ([`Kernel::run`]) and gives the
//! same bits, as IEEE arithmetic on each value alone does.
//!
//! [`Kernel::run`]: crate::simd::Kernel::run

use super::color::{decode, encode, fraction, srgb_decode, srgb_encode, to_byte};
use crate::simd::Task;

/// A premultiplied colour: red, green, blue, and alpha.
pub(crate) type Pixel = [f32; 4];

/// The pixels a block holds.
pub(crate) const LANES: usize = 8;

/// Eight neighbouring pixels of a row, premultiplied: their reds, greens,
/// blues, and alphas.
#[derive(Clone, Copy, Debug, Default)]
#[repr(align(32))]
pub(crate) struct Block(pub [[f32; LANES]; 4]);

impl Block {
    /// Eight pixels of `color`. O(1).
    pub fn splat(color: Pixel) -> Block {
        Block(color.map(|c| [c; LANES]))
    }

    #[inline(always)]
    pub fn get(&self, i: usize) -> Pixel {
        let [r, g, b, a] = &self.0;
        [r[i], g[i], b[i], a[i]]
    }

    #[inline(always)]
    pub fn set(&mut self, i: usize, pixel: Pixel) {
        let [r, g, b, a] = &mut self.0;
        [r[i], g[i], b[i], a[i]] = pixel;
    }

    /// What `f` gives of each pixel. O(1).
    #[inline(always)]
    pub fn map(mut self, f: impl Fn(Pixel) -> Pixel) -> Block {
        for i in 0..LANES {
            self.set(i, f(self.get(i)));
        }
        self
    }

    /// What `f` gives of each pixel and `other`'s. O(1).
    #[inline(always)]
    pub fn zip(mut self, other: &Block, f: impl Fn(Pixel, Pixel) -> Pixel) -> Block {
        for i in 0..LANES {
            self.set(i, f(self.get(i), other.get(i)));
        }
        self
    }

    /// Whether each value has the bits of `other`'s. O(1).
    #[inline(always)]
    fn same(&self, other: &Block) -> bool {
        let values = self.0.as_flattened().iter().zip(other.0.as_flattened());
        values.fold(0, |all, (a, b)| all | (a.to_bits() ^ b.to_bits())) == 0
    }
}

/// What [`Encode`] makes of premultiplied pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Form {
    /// The atlas encoding of linear light.
    Linear,
    /// The atlas encoding of sRGB-encoded values.
    Srgb,
    /// Straight sRGB-encoded values of the same.
    Straight,
    /// The alpha alone.
    Alpha,
}

impl Form {
    /// The bytes a pixel takes. O(1).
    pub fn bytes(self) -> usize {
        if self == Form::Alpha { 1 } else { 4 }
    }
}

/// A premultiplied pixel in `form`, NaN as 0: what [`Encode`] gives. O(1).
pub(crate) fn encoded([r, g, b, a]: Pixel, form: Form) -> [u8; 4] {
    let a = fraction(a);
    let color = |c: f32| {
        let straight = if a > 0.0 { fraction(c / a) } else { 0.0 };
        let (straight, a) = (f64::from(straight), f64::from(a));
        to_byte(match form {
            Form::Linear => srgb_encode(f64::from(fraction(c)).min(a)),
            Form::Srgb => srgb_encode(srgb_decode(straight) * a),
            Form::Straight | Form::Alpha => straight,
        })
    };
    [color(r), color(g), color(b), to_byte(f64::from(a))]
}

/// How near the middle between two bytes [`encoded`] decides: more than twice
/// the most that [`steps`] errs.
const NEAR: f32 = 1.0 / 2048.0;

/// The colour of a premultiplied pixel in `form`, on 0 to 255, not yet
/// rounded, each component within half of [`NEAR`]. O(1).
#[inline(always)]
fn steps([r, g, b, a]: Pixel, form: Form) -> [f32; 3] {
    let clamp = |v: f32, most: f32| {
        let v = if v > 0.0 { v } else { 0.0 };
        if v < most { v } else { most }
    };
    let a = fraction(a);
    let color = |c: f32| {
        255.0
            * match form {
                Form::Linear => encode(clamp(c, a)),
                Form::Srgb => encode(decode(clamp(c / a, 1.0)) * a),
                Form::Straight if a > 0.0 => clamp(c / a, 1.0),
                Form::Straight | Form::Alpha => 0.0,
            }
    };
    [color(r), color(g), color(b)]
}

/// An alpha as its nearest 8-bit step, exactly, NaN as 0. The one alpha
/// half-way, 0,5, goes to the even 128. O(1).
#[inline(always)]
fn alpha_step(a: f32) -> u32 {
    // Adding 2⁵² rounds to a whole number, which the low bits then hold.
    const WHOLE: f64 = (1_u64 << 52) as f64;
    (255.0 * f64::from(fraction(a)) + WHOLE).to_bits() as u32 & 255
}

/// Writes a row's pixels in `form`, RGBA8 or the alpha alone, over all of
/// `out`, NaN as 0, from the pixel `skip` of its first block on. O(w) for its
/// w pixels.
pub(crate) struct Encode<'a> {
    pub row: &'a [Block],
    pub skip: usize,
    pub form: Form,
    pub out: &'a mut [u8],
}

impl Task for Encode<'_> {
    #[inline(always)]
    fn run(self) {
        match self.form {
            Form::Linear => self.row(Form::Linear),
            Form::Srgb => self.row(Form::Srgb),
            Form::Straight => self.row(Form::Straight),
            Form::Alpha => self.row(Form::Alpha),
        }
    }
}

impl Encode<'_> {
    /// The loop, compiled for each form alone. O(w) for the row's w pixels.
    #[inline(always)]
    fn row(self, form: Form) {
        let size = form.bytes();
        let mut last = (Block::default(), [0; 4 * LANES]);
        let (mut out, mut skip) = (self.out, size * self.skip);
        for block in self.row {
            if !block.same(&last.0) {
                last = (*block, encode_block(block, form));
            }
            let pixels = &last.1[skip..size * LANES];
            let (here, rest) = out.split_at_mut(pixels.len().min(out.len()));
            here.copy_from_slice(&pixels[..here.len()]);
            (out, skip) = (rest, 0);
        }
    }
}

/// The bytes of a block's pixels in `form`, first in the array: their
/// [`steps`] rounded and their [`alpha_step`]s, and [`encoded`] of a pixel
/// with a colour component too near the middle between two bytes for that.
/// O(1).
#[inline(always)]
fn encode_block(block: &Block, form: Form) -> [u8; 4 * LANES] {
    let mut bytes = [0; 4 * LANES];
    if form == Form::Alpha {
        for (byte, &a) in bytes.iter_mut().zip(&block.0[3]) {
            *byte = alpha_step(a) as u8;
        }
        return bytes;
    }
    // Adding 2²³ rounds to a whole number, which the low bits then hold.
    const WHOLE: f32 = (1 << 23) as f32;
    let mut out = [0; LANES];
    let mut near = [0; LANES];
    for i in 0..LANES {
        let pixel = block.get(i);
        let steps = steps(pixel, form);
        let whole = steps.map(|step| step + WHOLE);
        let [r, g, b] = whole.map(|whole| whole.to_bits() & 255);
        out[i] = r | g << 8 | b << 16 | alpha_step(pixel[3]) << 24;
        let near_middle = |k: usize| u32::from((steps[k] - (whole[k] - WHOLE)).abs() > 0.5 - NEAR);
        near[i] = near_middle(0) | near_middle(1) | near_middle(2);
    }
    if near.iter().fold(0, |any, near| any | near) != 0 {
        for i in 0..LANES {
            if near[i] != 0 {
                out[i] = u32::from_le_bytes(encoded(block.get(i), form));
            }
        }
    }
    for (bytes, pixel) in bytes.chunks_exact_mut(4).zip(out) {
        bytes.copy_from_slice(&pixel.to_le_bytes());
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::Kernel;

    #[test]
    fn rows_encode_as_each_pixel_alone_does() {
        // Every byte's edges, in light and in values, and the floats beside
        // them, under several alphas; values no picture holds; and random ones.
        let mut pixels: Vec<Pixel> = Vec::new();
        let near = |v: f32, ulps: i32| f32::from_bits((v.to_bits() as i32 + ulps) as u32);
        for byte in 0..=255 {
            let edge = (f64::from(byte) + 0.5) / 255.0;
            for value in [edge, srgb_decode(edge)].map(|value| value as f32) {
                for (alpha, k) in [1.0, 0.75, 0.2, 0.013]
                    .into_iter()
                    .flat_map(|alpha| (-3..4).map(move |k| (alpha, k)))
                {
                    let v = value * alpha;
                    pixels.push([near(v, k), near(v, -k), near(v, 4 * k), alpha]);
                    pixels.push([0.5 * alpha, 0.0, alpha, near(value, k)]);
                }
            }
        }
        let odd = [f32::NAN, f32::INFINITY, -1.0, -0.0, 0.0, 1e-40, 0.3, 2.0];
        for i in 0..odd.len().pow(2) {
            let (c, a) = (odd[i / odd.len()], odd[i % odd.len()]);
            pixels.push([c, 0.2, odd[(i * 3) % odd.len()], a]);
        }
        let mut seed = 0x2545_f491_4f6c_dd1d_u64;
        let mut random = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 40) as f32 / (1 << 24) as f32
        };
        pixels.extend((0..100_000).map(|_| {
            let a = random();
            [random() * a, random() * random() * a, random(), a]
        }));
        pixels.resize(pixels.len().next_multiple_of(LANES), [0.0; 4]);
        let row: Vec<Block> = pixels
            .chunks_exact(LANES)
            .map(|pixels| {
                let mut block = Block::default();
                (0..LANES).for_each(|i| block.set(i, pixels[i]));
                block
            })
            .collect();
        for form in [Form::Linear, Form::Srgb, Form::Straight, Form::Alpha] {
            let alone: Vec<[u8; 4]> = pixels.iter().map(|&pixel| encoded(pixel, form)).collect();
            // The whole row, and a part that starts and ends within a block.
            for part in [0..pixels.len(), 3..pixels.len() - 2] {
                for kernel in Kernel::supported() {
                    let mut out = vec![0; part.len() * form.bytes()];
                    kernel.run(Encode {
                        row: &row,
                        skip: part.start,
                        form,
                        out: &mut out,
                    });
                    for (out, i) in out.chunks_exact(form.bytes()).zip(part.clone()) {
                        let (level, pixel) = (kernel.name(), pixels[i]);
                        // The alpha is the last byte of four.
                        let alone = &alone[i][4 - form.bytes()..];
                        assert_eq!(out, alone, "{level}, {form:?}: {pixel:?}");
                    }
                }
            }
        }
    }
}
