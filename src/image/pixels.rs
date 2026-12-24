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

/// What `f` gives of each of eight pixels. O(1).
#[inline(always)]
pub(crate) fn lanes<T: Copy + Default>(f: impl Fn(usize) -> T) -> [T; LANES] {
    let mut values = [T::default(); LANES];
    for (i, value) in values.iter_mut().enumerate() {
        *value = f(i);
    }
    values
}

/// Eight neighbouring pixels of a row, premultiplied: their reds, greens,
/// blues, and alphas.
#[derive(Clone, Copy, Debug, Default)]
#[repr(align(32))]
pub(crate) struct Block(pub [[f32; LANES]; 4]);

impl Block {
    /// Eight pixels whose components `values` gives, one after another. O(1).
    #[inline(always)]
    pub fn of(values: impl Fn(usize) -> [f32; LANES]) -> Block {
        Block([values(0), values(1), values(2), values(3)])
    }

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
    pub fn zip(&self, other: &Block, f: impl Fn(Pixel, Pixel) -> Pixel) -> Block {
        let mut block = Block::default();
        for i in 0..LANES {
            block.set(i, f(self.get(i), other.get(i)));
        }
        block
    }

    /// Whether each value has the bits of `other`'s. O(1).
    #[inline(always)]
    pub fn same(&self, other: &Block) -> bool {
        let values = self.0.as_flattened().iter().zip(other.0.as_flattened());
        values.fold(0, |all, (a, b)| all | (a.to_bits() ^ b.to_bits())) == 0
    }

    /// Whether every pixel is transparent, without a colour. O(1).
    #[inline(always)]
    pub fn is_clear(&self) -> bool {
        let [r, g, b, a] = &self.0;
        // Zeros but for a sign, which the shift drops.
        let none = |values: &[f32; LANES]| values.iter().fold(0, |all, v| all | v.to_bits() << 1);
        none(a) == 0 && none(r) == 0 && none(g) == 0 && none(b) == 0
    }

    /// Whether every pixel is opaque. O(1).
    #[inline(always)]
    pub fn is_opaque(&self) -> bool {
        let one = 1_f32.to_bits();
        self.0[3].iter().fold(0, |all, a| all | (a.to_bits() ^ one)) == 0
    }

    /// Mixed with `other`, each pixel by the share it takes of `other`'s. O(1).
    #[inline(always)]
    pub fn mix(&self, other: &Block, share: &[f32; LANES]) -> Block {
        let (from, to) = (&self.0, &other.0);
        Block::of(|c| lanes(|i| from[c][i] + (to[c][i] - from[c][i]) * share[i]))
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
fn encoded([r, g, b, a]: Pixel, form: Form) -> [u8; 4] {
    let a = fraction(a);
    let color = |c: f32| {
        let straight = if a > 0.0 { fraction(c / a) } else { 0.0 };
        let (straight, a) = (f64::from(straight), f64::from(a));
        to_byte(match form {
            Form::Linear => srgb_encode(f64::from(fraction(c)).min(a)),
            Form::Srgb if a < 1.0 => srgb_encode(srgb_decode(straight) * a),
            // An opaque pixel's colour is the straight one.
            Form::Srgb | Form::Straight | Form::Alpha => straight,
        })
    };
    [color(r), color(g), color(b), to_byte(f64::from(a))]
}

/// How near the middle between two bytes [`encoded`] decides a component in
/// `form`: more than twice the most that [`component`] errs before it rounds,
/// which of a straight one is what a multiplication rounds. O(1).
#[inline(always)]
fn near(form: Form) -> f32 {
    match form {
        Form::Straight => 1.0 / 32_768.0,
        _ => 1.0 / 2048.0,
    }
}

/// `v` clamped to 0 to `most`, NaN as 0. O(1).
#[inline(always)]
fn clamp(v: f32, most: f32) -> f32 {
    let v = if v > 0.0 { v } else { 0.0 };
    if v < most { v } else { most }
}

/// The bytes of a component of eight premultiplied pixels beside their alphas
/// `a`, on 0 to 1, in `form`; and 1 for each [too near](near) the middle between
/// two bytes. O(1).
#[inline(always)]
fn component(values: &[f32; LANES], a: &[f32; LANES], form: Form) -> ([u32; LANES], [u32; LANES]) {
    // Adding 2²³ rounds to a whole number, which the low bits then hold.
    const WHOLE: f32 = (1 << 23) as f32;
    let (mut bytes, mut close) = ([0; LANES], [0; LANES]);
    for i in 0..LANES {
        let straight = clamp(values[i] / a[i], 1.0);
        let step = 255.0
            * match form {
                Form::Linear => encode(clamp(values[i], a[i])),
                Form::Srgb => encode(decode(straight) * a[i]),
                Form::Straight if a[i] > 0.0 => straight,
                Form::Straight | Form::Alpha => 0.0,
            };
        let whole = step + WHOLE;
        bytes[i] = whole.to_bits() & 255;
        close[i] = u32::from((step - (whole - WHOLE)).abs() > 0.5 - near(form));
    }
    (bytes, close)
}

/// An alpha as its nearest 8-bit step, exactly, NaN as 0. The one alpha
/// half-way, 0,5, goes to the even 128. O(1).
#[inline(always)]
fn alpha_step(a: f32) -> u32 {
    // Adding 2⁵² rounds to a whole number, which the low bits then hold.
    const WHOLE: f64 = (1_u64 << 52) as f64;
    (255.0 * f64::from(fraction(a)) + WHOLE).to_bits() as u32 & 255
}

/// Whether two rows have the same bits. O(b) for b blocks, up to the first that
/// differs.
#[inline(always)]
fn alike(a: &[Block], b: &[Block]) -> bool {
    let mut at = 0;
    while at < a.len().min(b.len()) && a[at].same(&b[at]) {
        at += 1;
    }
    at == a.len() && at == b.len()
}

/// Writes a row's pixels in `form`, RGBA8 or the alpha alone, over all of
/// `out`, NaN as 0, from the pixel `skip` of its first block on. O(w) for its
/// w pixels.
pub(crate) struct Encode<'a> {
    pub row: &'a [Block],
    /// Another row of the same width, and what it gave in the same form: where
    /// the two are the same, that is copied.
    pub above: Option<(&'a [Block], &'a [u8])>,
    pub skip: usize,
    pub form: Form,
    pub out: &'a mut [u8],
}

impl Task for Encode<'_> {
    #[inline(always)]
    fn run(self) {
        if let Some((above, bytes)) = self.above
            && alike(above, self.row)
        {
            self.out.copy_from_slice(bytes);
            return;
        }
        match self.form {
            Form::Linear => self.row::<{ 4 * LANES }>(Form::Linear),
            Form::Srgb => self.row::<{ 4 * LANES }>(Form::Srgb),
            Form::Straight => self.row::<{ 4 * LANES }>(Form::Straight),
            Form::Alpha => self.row::<LANES>(Form::Alpha),
        }
    }
}

impl Encode<'_> {
    /// The loop, compiled for each form alone, of which a block takes `N`
    /// bytes. O(w) for the row's w pixels.
    #[inline(always)]
    fn row<const N: usize>(self, form: Form) {
        let mut row = self.row.iter();
        let mut out = self.out;
        // The part of a block that the row starts within.
        if self.skip > 0
            && let Some(block) = row.next()
        {
            let bytes = &encode_block::<N>(block, form)[self.skip * N / LANES..];
            let (first, rest) = out.split_at_mut(bytes.len().min(out.len()));
            first.copy_from_slice(&bytes[..first.len()]);
            out = rest;
        }
        let (row, (whole, part)) = (row.as_slice(), out.as_chunks_mut::<N>());
        let count = whole.len().min(row.len());
        let (blocks, whole) = (&row[..count], &mut whole[..count]);
        for i in 0..count {
            whole[i] = if i > 0 && blocks[i].same(&blocks[i - 1]) {
                whole[i - 1]
            } else {
                encode_block(&blocks[i], form)
            };
        }
        if let Some(block) = row.get(count) {
            part.copy_from_slice(&encode_block::<N>(block, form)[..part.len()]);
        }
    }
}

/// A block's pixels in `form`, each as the bytes of a number from its lowest on:
/// each [`component`] and the [`alpha_step`]s, and [`encoded`] of a pixel with a
/// colour component too near the middle between two bytes for that. O(1).
#[inline(always)]
fn rounded(block: &Block, form: Form) -> [u32; LANES] {
    let [r, g, b, alpha] = &block.0;
    let a = lanes(|i| fraction(alpha[i]));
    let (r, near_r) = component(r, &a, form);
    let (g, near_g) = component(g, &a, form);
    let (b, near_b) = component(b, &a, form);
    let mut out = lanes(|i| r[i] | g[i] << 8 | b[i] << 16 | alpha_step(alpha[i]) << 24);
    let close = lanes(|i| near_r[i] | near_g[i] | near_b[i]);
    if close.iter().fold(0, |any, close| any | close) != 0 {
        for i in 0..LANES {
            if close[i] != 0 {
                out[i] = u32::from_le_bytes(encoded(block.get(i), form));
            }
        }
    }
    out
}

/// The `N` bytes of a block's pixels in `form`. O(1).
#[inline(always)]
fn encode_block<const N: usize>(block: &Block, form: Form) -> [u8; N] {
    let mut bytes = [0; N];
    let [r, g, b, a] = block.0;
    if form == Form::Alpha {
        for (byte, a) in bytes.iter_mut().zip(a) {
            *byte = alpha_step(a) as u8;
        }
        return bytes;
    }
    let pixels = if form != Form::Linear && block.is_opaque() {
        // The alphas as constants, which nothing divides by.
        rounded(&Block([r, g, b, [1.0; LANES]]), Form::Straight)
    } else {
        rounded(block, form)
    };
    for (bytes, pixel) in bytes.chunks_exact_mut(4).zip(pixels) {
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
                        above: None,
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

    #[test]
    fn encoding_copies_what_the_same_row_gave() {
        let color = [0.1, 0.2, 0.3, 0.5];
        let row = [Block::splat(color); 3];
        let mut other = row;
        other[2].set(7, [0.1, 0.2, 0.3_f32.next_up(), 0.5]);
        for kernel in Kernel::supported() {
            for (above, copies) in [(row, true), (other, false)] {
                let mut out = [0; 4 * 3 * LANES];
                kernel.run(Encode {
                    row: &row,
                    above: Some((&above, &[7; 4 * 3 * LANES])),
                    skip: 0,
                    form: Form::Straight,
                    out: &mut out,
                });
                assert_eq!(out == [7; 4 * 3 * LANES], copies, "{}", kernel.name());
            }
        }
    }
}
