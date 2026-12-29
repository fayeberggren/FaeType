//! The colors that a frame's components hold, and their conversion to RGB.

use super::super::lanes::{Job, Lanes, Wide, widest};

/// The color the components hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ColorSpace {
    Gray,
    YCbCr,
    Rgb,
    /// CMYK stored inverted, as Adobe writes it, or not.
    Cmyk {
        inverted: bool,
    },
    Ycck,
}

/// Makes opaque `pixels`, RGBA8, of rows of `samples`, one for each component,
/// the others any: each of as many samples as there are pixels and fill the last
/// 32. O(pixels).
pub(super) fn convert(space: ColorSpace, samples: [&[u8]; 4], pixels: &mut [u8]) {
    widest(Convert {
        space,
        samples,
        pixels,
    });
}

/// The arguments of [`convert`].
struct Convert<'a> {
    space: ColorSpace,
    samples: [&'a [u8]; 4],
    pixels: &'a mut [u8],
}

const SPACE_GRAY: u8 = 0;
const SPACE_RGB: u8 = 1;
const SPACE_YCBCR: u8 = 2;
const SPACE_YCCK: u8 = 3;
const SPACE_CMYK_INVERTED: u8 = 4;
const SPACE_CMYK_PLAIN: u8 = 5;

impl Job for Convert<'_> {
    #[inline(always)]
    fn run<W: Wide>(self, wide: W) {
        match self.space {
            ColorSpace::Gray => self.each::<W, SPACE_GRAY>(wide),
            ColorSpace::Rgb => self.each::<W, SPACE_RGB>(wide),
            ColorSpace::YCbCr => self.each::<W, SPACE_YCBCR>(wide),
            ColorSpace::Ycck => self.each::<W, SPACE_YCCK>(wide),
            ColorSpace::Cmyk { inverted: true } => self.each::<W, SPACE_CMYK_INVERTED>(wide),
            ColorSpace::Cmyk { inverted: false } => self.each::<W, SPACE_CMYK_PLAIN>(wide),
        }
    }
}

impl Convert<'_> {
    /// Writes the pixels of `SPACE` in 32-pixel steps with no closures or
    /// `array::map`, so every intrinsic stays inlined inside the AVX2 frame on
    /// `x86-64-v2`. O(pixels).
    #[inline(always)]
    fn each<W: Wide, const SPACE: u8>(self, wide: W) {
        let count = self.pixels.len().div_ceil(4 * 32);
        let s0 = &self.samples[0].as_chunks::<32>().0[..count];
        let s1 = &self.samples[1].as_chunks::<32>().0[..count];
        let s2 = &self.samples[2].as_chunks::<32>().0[..count];
        let s3 = &self.samples[3].as_chunks::<32>().0[..count];
        let (whole, rest) = self.pixels.as_chunks_mut::<{ 4 * 32 }>();
        let mut i = 0;
        while i < whole.len() {
            let [r, g, b] = convert_32::<W, SPACE>(wide, &s0[i], &s1[i], &s2[i], &s3[i]);
            store_interleaved(wide, r, g, b, &mut whole[i]);
            i += 1;
        }
        if !rest.is_empty() {
            let mut tail = [0u8; 4 * 32];
            let [r, g, b] = convert_32::<W, SPACE>(wide, &s0[i], &s1[i], &s2[i], &s3[i]);
            store_interleaved(wide, r, g, b, &mut tail);
            rest.copy_from_slice(&tail[..rest.len()]);
        }
    }
}

/// Converts 32 samples of `SPACE` to `[r, g, b]`. O(1).
#[inline(always)]
fn convert_32<W: Wide, const SPACE: u8>(
    wide: W,
    s0: &[u8; 32],
    s1: &[u8; 32],
    s2: &[u8; 32],
    s3: &[u8; 32],
) -> [W; 3] {
    let not = |samples: W| wide.of([Lanes::of([!0; 4]); 2]).less_words(samples);
    let c0 = wide.load_bytes(s0);
    match SPACE {
        SPACE_GRAY => [c0, c0, c0],
        SPACE_RGB => [c0, wide.load_bytes(s1), wide.load_bytes(s2)],
        SPACE_YCBCR => from_ycc(wide, c0, wide.load_bytes(s1), wide.load_bytes(s2)),
        // YCC holds the inks inverted, and K is stored so.
        SPACE_YCCK => {
            let [r, g, b] = from_ycc(wide, c0, wide.load_bytes(s1), wide.load_bytes(s2));
            let k = wide.load_bytes(s3);
            [
                scaled(wide, not(r), k),
                scaled(wide, not(g), k),
                scaled(wide, not(b), k),
            ]
        }
        SPACE_CMYK_INVERTED => {
            let c1 = wide.load_bytes(s1);
            let c2 = wide.load_bytes(s2);
            let k = wide.load_bytes(s3);
            [
                scaled(wide, c0, k),
                scaled(wide, c1, k),
                scaled(wide, c2, k),
            ]
        }
        _ => {
            let c1 = wide.load_bytes(s1);
            let c2 = wide.load_bytes(s2);
            let nk = not(wide.load_bytes(s3));
            [
                scaled(wide, not(c0), nk),
                scaled(wide, not(c1), nk),
                scaled(wide, not(c2), nk),
            ]
        }
    }
}

/// Stores 32 opaque RGBA pixels from their red, green, and blue lanes using
/// full-width lane joins and 32-byte stores. O(1).
#[inline(always)]
fn store_interleaved<W: Wide>(wide: W, r: W, g: W, b: W, out: &mut [u8; 4 * 32]) {
    let opaque = wide.of([Lanes::of([!0; 4]); 2]);
    let [rg0, rg1] = r.zip_bytes(g);
    let [ba0, ba1] = b.zip_bytes(opaque);
    let [p0, p1] = rg0.zip_halves(ba0);
    let [p2, p3] = rg1.zip_halves(ba1);
    let (chunks, _) = out.as_chunks_mut::<32>();
    p0.join_low(p1).store_bytes(&mut chunks[0]);
    p2.join_low(p3).store_bytes(&mut chunks[1]);
    p0.join_high(p1).store_bytes(&mut chunks[2]);
    p2.join_high(p3).store_bytes(&mut chunks[3]);
}

/// The products of bytes over 255, rounded: `((a * b + 128) + ((a * b + 128) >> 8)) >> 8`.
/// O(1).
#[inline(always)]
fn scaled<W: Wide>(wide: W, one: W, other: W) -> W {
    let zero = wide.of([Lanes::of([0; 4]); 2]);
    let bias = wide.of([Lanes::of_halves([128; 8]); 2]);
    let [a0, a1] = one.zip_bytes(zero);
    let [b0, b1] = other.zip_bytes(zero);
    let p0 = a0.times(b0).add_halves(bias);
    let v0 = p0.add_halves(p0.shr_halves::<8>()).shr_halves::<8>();
    let p1 = a1.times(b1).add_halves(bias);
    let v1 = p1.add_halves(p1.shr_halves::<8>()).shr_halves::<8>();
    v0.to_bytes(v1)
}

/// Red, green, and blue of Y, Cb, and Cr. O(1).
#[inline(always)]
fn from_ycc<W: Wide>(wide: W, y: W, cb: W, cr: W) -> [W; 3] {
    let zero = wide.of([Lanes::of([0; 4]); 2]);
    let c_neg128 = wide.of([Lanes::of_halves([-128; 8]); 2]);
    let c_5 = wide.of([Lanes::of_halves([5; 8]); 2]);
    let c_6587 = wide.of([Lanes::of_halves([6_587; 8]); 2]);
    let c_green = wide.of([Lanes::of_halves([
        -11_277, -23_401, -11_277, -23_401, -11_277, -23_401, -11_277, -23_401,
    ]); 2]);
    let c_round14 =
        wide.of([Lanes::of_halves([1 << 14, 0, 1 << 14, 0, 1 << 14, 0, 1 << 14, 0]); 2]);
    let c_neg29884 = wide.of([Lanes::of_halves([-29_884; 8]); 2]);
    let c_2 = wide.of([Lanes::of_halves([2; 8]); 2]);
    let c_16384 = wide.of([Lanes::of_halves([1 << 14; 8]); 2]);

    let [y0, y1] = y.zip_bytes(zero);
    let [cb0, cb1] = cb.zip_bytes(zero);
    let [cr0, cr1] = cr.zip_bytes(zero);

    // What JFIF 1.02 adds to Y: 1,402 Cr for red, −0,344 Cb − 0,714 Cr for green,
    // and 1,772 Cb for blue, 128 taken off each, with the factors rounded to 16
    // fractional bits and each sum half up.
    let cb0 = cb0.add_halves(c_neg128);
    let cr0 = cr0.add_halves(c_neg128);
    let tw_r0 = cr0.add_halves(cr0);
    let r0 = y0.add_halves(cr0.add_halves(tw_r0.add_halves(tw_r0).add_halves(c_5).high(c_6587)));
    let [g0a, g0b] = cb0.zip_halves(cr0);
    let g0a = g0a.dot(c_green).add_words(c_round14).down::<15>();
    let g0b = g0b.dot(c_green).add_words(c_round14).down::<15>();
    let g0 = y0.add_halves(g0a.to_halves(g0b));
    let tw_b0 = cb0.add_halves(cb0);
    let b0 = y0.add_halves(tw_b0.add_halves(tw_b0.high(c_neg29884).add_halves(c_2).high(c_16384)));

    let cb1 = cb1.add_halves(c_neg128);
    let cr1 = cr1.add_halves(c_neg128);
    let tw_r1 = cr1.add_halves(cr1);
    let r1 = y1.add_halves(cr1.add_halves(tw_r1.add_halves(tw_r1).add_halves(c_5).high(c_6587)));
    let [g1a, g1b] = cb1.zip_halves(cr1);
    let g1a = g1a.dot(c_green).add_words(c_round14).down::<15>();
    let g1b = g1b.dot(c_green).add_words(c_round14).down::<15>();
    let g1 = y1.add_halves(g1a.to_halves(g1b));
    let tw_b1 = cb1.add_halves(cb1);
    let b1 = y1.add_halves(tw_b1.add_halves(tw_b1.high(c_neg29884).add_halves(c_2).high(c_16384)));

    [r0.to_bytes(r1), g0.to_bytes(g1), b0.to_bytes(b1)]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One pixel of `samples`. O(1).
    fn pixel(space: ColorSpace, samples: [u8; 4]) -> [u8; 3] {
        let rows = samples.map(|sample| [sample; 32]);
        let mut pixel = [0; 4];
        convert(space, rows.each_ref().map(|row| &row[..]), &mut pixel);
        let [r, g, b, a] = pixel;
        assert_eq!(a, 255);
        [r, g, b]
    }

    #[test]
    fn converts_every_chroma_as_djpeg() {
        let expected = |y: u8, cb: u8, cr: u8| {
            let (cb, cr) = (i32::from(cb) - 128, i32::from(cr) - 128);
            [91_881 * cr, -22_554 * cb - 46_802 * cr, 116_130 * cb]
                .map(|offset| (i32::from(y) + ((offset + (1 << 15)) >> 16)).clamp(0, 255) as u8)
        };
        let every: [u8; 256] = std::array::from_fn(|i| i as u8);
        for (y, cb) in (0..=255).flat_map(|cb| [0, 100, 128, 255].map(|y| (y, cb))) {
            // As many as leave the last vector part empty.
            let mut pixels = [[0; 4]; 250];
            let samples = [&[y; 256][..], &[cb; 256], &every, &every];
            convert(ColorSpace::YCbCr, samples, pixels.as_flattened_mut());
            for (cr, [r, g, b, a]) in pixels.into_iter().enumerate() {
                assert_eq!([r, g, b], expected(y, cb, cr as u8), "{y} {cb} {cr}");
                assert_eq!(a, 255);
            }
        }
        // Gray stays gray, then full red.
        assert_eq!(pixel(ColorSpace::YCbCr, [128, 128, 128, 0]), [128; 3]);
        assert_eq!(pixel(ColorSpace::YCbCr, [76, 85, 255, 0]), [254, 0, 0]);
    }

    #[test]
    fn converts_ink_as_djpeg() {
        let inverted = ColorSpace::Cmyk { inverted: true };
        for (c, k) in (0..=255).flat_map(|c| (0..=255).map(move |k| (c, k))) {
            // C·K / 255, rounded.
            let expected = ((u32::from(c) * u32::from(k) + 127) / 255) as u8;
            assert_eq!(pixel(inverted, [c, 255, 0, k]), [expected, k, 0]);
        }
        let plain = ColorSpace::Cmyk { inverted: false };
        assert_eq!(pixel(plain, [127, 0, 255, 127]), [64, 128, 0]);
        // Its first three as RGB are 128 each, inverted: 127.
        assert_eq!(pixel(ColorSpace::Ycck, [128, 128, 128, 255]), [127; 3]);
        assert_eq!(pixel(ColorSpace::Gray, [7, 1, 2, 3]), [7; 3]);
        assert_eq!(pixel(ColorSpace::Rgb, [7, 8, 9, 3]), [7, 8, 9]);
    }
}
