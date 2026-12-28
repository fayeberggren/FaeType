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

impl Job for Convert<'_> {
    #[inline(always)]
    fn run<W: Wide>(self, wide: W) {
        let not = |samples: W| wide.of([Lanes::of([!0; 4]); 2]).less_words(samples);
        match self.space {
            ColorSpace::Gray => self.each(wide, |[y, ..]| [y; 3]),
            ColorSpace::Rgb => self.each(wide, |[r, g, b, _]| [r, g, b]),
            ColorSpace::YCbCr => self.each(wide, |[y, cb, cr, _]| from_ycc(wide, [y, cb, cr])),
            // YCC holds the inks inverted, and K is stored so.
            ColorSpace::Ycck => self.each(wide, |[y, cb, cr, k]| {
                from_ycc(wide, [y, cb, cr]).map(|light| scaled(wide, not(light), k))
            }),
            ColorSpace::Cmyk { inverted: true } => self.each(wide, |[c, m, y, k]| {
                [c, m, y].map(|light| scaled(wide, light, k))
            }),
            ColorSpace::Cmyk { inverted: false } => self.each(wide, |[c, m, y, k]| {
                [c, m, y].map(|ink| scaled(wide, not(ink), not(k)))
            }),
        }
    }
}

impl Convert<'_> {
    /// Writes the pixels whose red, green, and blue `rgb` gives for the samples of
    /// 32. O(pixels).
    #[inline(always)]
    fn each<W: Wide>(self, wide: W, rgb: impl Fn([W; 4]) -> [W; 3]) {
        let count = self.pixels.len().div_ceil(4 * 32);
        let samples = self.samples.map(|row| &row.as_chunks::<32>().0[..count]);
        let made = |i: usize| {
            let samples = samples.map(|row| {
                let (parts, _) = row[i].as_chunks();
                wide.of([Lanes::of_bytes(parts[0]), Lanes::of_bytes(parts[1])])
            });
            interleaved(wide, rgb(samples))
        };
        let (whole, rest) = self.pixels.as_chunks_mut::<{ 4 * 32 }>();
        for (i, pixels) in whole.iter_mut().enumerate() {
            for (pixels, made) in pixels.as_chunks_mut().0.iter_mut().zip(made(i)) {
                *pixels = made;
            }
        }
        if !rest.is_empty() {
            rest.copy_from_slice(&made(whole.len()).as_flattened()[..rest.len()]);
        }
    }
}

/// 32 opaque pixels of their red, green, and blue. O(1).
#[inline(always)]
fn interleaved<W: Wide>(wide: W, [r, g, b]: [W; 3]) -> [[u8; 16]; 8] {
    let opaque = wide.of([Lanes::of([!0; 4]); 2]);
    let (rg, ba) = (r.zip_bytes(g), b.zip_bytes(opaque));
    let [first, last] = [0, 1].map(|i| rg[i].zip_halves(ba[i]).map(W::parts));
    let fours = [first[0], first[1], last[0], last[1]];
    std::array::from_fn(|i| fours[i % 4][i / 4].bytes())
}

/// The products of bytes over 255, rounded. O(1).
#[inline(always)]
fn scaled<W: Wide>(wide: W, one: W, other: W) -> W {
    let [one, other] = [one.parts(), other.parts()];
    let mut out = [Lanes::of([0; 4]); 2];
    for part in 0..2 {
        let (a, b) = (one[part].bytes(), other[part].bytes());
        let mut bytes = [0; 16];
        for i in 0..16 {
            let product = u16::from(a[i]) * u16::from(b[i]) + 128;
            // Over 256, and that over 256 more: the same as over 255 for each.
            bytes[i] = ((product + (product >> 8)) >> 8) as u8;
        }
        out[part] = Lanes::of_bytes(bytes);
    }
    wide.of(out)
}

/// Red, green, and blue of Y, Cb, and Cr. O(1).
#[inline(always)]
fn from_ycc<W: Wide>(wide: W, samples: [W; 3]) -> [W; 3] {
    let pairs = |one: i16, other: i16| {
        wide.of([Lanes::of_halves([one, other, one, other, one, other, one, other]); 2])
    };
    let all = |half: i16| pairs(half, half);
    let [y, cb, cr] = samples.map(|samples| samples.zip_bytes(all(0)));
    // What JFIF 1.02 adds to Y: 1,402 Cr for red, −0,344 Cb − 0,714 Cr for green,
    // and 1,772 Cb for blue, 128 taken off each, with the factors rounded to 16
    // fractional bits and each sum half up. In 16 bits the red and the blue one
    // are these for every sample.
    let [first, last] = [0, 1].map(|i| {
        let [cb, cr] = [cb[i], cr[i]].map(|samples| samples.add_halves(all(-128)));
        let twice = cr.add_halves(cr);
        let part = twice.add_halves(twice).add_halves(all(5)).high(all(6_587));
        let red = cr.add_halves(part);
        let [one, other] = cb.zip_halves(cr).map(|samples| {
            let sums = samples.dot(pairs(-11_277, -23_401));
            sums.add_words(pairs(1 << 14, 0)).down::<15>()
        });
        let green = one.to_halves(other);
        let twice = cb.add_halves(cb);
        let part = twice
            .high(all(-29_884))
            .add_halves(all(2))
            .high(all(1 << 14));
        let blue = twice.add_halves(part);
        [red, green, blue].map(|offset| offset.add_halves(y[i]))
    });
    [0, 1, 2].map(|c| first[c].to_bytes(last[c]))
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
