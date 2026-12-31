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

/// Fuses 4:2:0 or 4:2:2 triangle chroma upsampling with JFIF 1.02 YCbCr→RGBA8
/// conversion across an entire row in a single dispatch. `y_row` starts at
/// sample 0 (with ≥ 32 readable bytes past the last chunk start); chroma rows
/// start at sample −1 (with ≥ 18 readable bytes past each `cx = 16 * chunk`).
/// Bit-exact with separate `upsample::Across` + [`convert`]. O(pixels).
#[allow(clippy::too_many_arguments)]
pub(super) fn convert_420_row(
    y_row: &[u8],
    cb_near: &[u8],
    cb_far: &[u8],
    cr_near: &[u8],
    cr_far: &[u8],
    add: [u16; 2],
    pixels: &mut [u8],
) {
    #[cfg(target_arch = "x86_64")]
    if crate::simd::Kernel::chosen().level() == crate::simd::Level::Avx2 {
        // SAFETY: `Kernel::chosen()` only reports `Level::Avx2` on AVX2 CPUs.
        return unsafe {
            convert_420_row_avx2(y_row, cb_near, cb_far, cr_near, cr_far, add, pixels)
        };
    }
    convert_420_row_scalar(y_row, cb_near, cb_far, cr_near, cr_far, add, pixels);
}

/// Portable scalar fallback for [`convert_420_row`]. O(pixels).
#[allow(clippy::too_many_arguments)]
fn convert_420_row_scalar(
    y_row: &[u8],
    cb_near: &[u8],
    cb_far: &[u8],
    cr_near: &[u8],
    cr_far: &[u8],
    add: [u16; 2],
    pixels: &mut [u8],
) {
    let n = pixels.len() / 4;
    let upsample = |near: &[u8], far: &[u8], cx: usize| -> [u8; 2] {
        let sl = 3 * u16::from(near[cx]) + u16::from(far[cx]);
        let sm = 3 * u16::from(near[cx + 1]) + u16::from(far[cx + 1]);
        let sr = 3 * u16::from(near[cx + 2]) + u16::from(far[cx + 2]);
        [
            ((3 * sm + sl + add[0]) >> 4) as u8,
            ((3 * sm + sr + add[1]) >> 4) as u8,
        ]
    };
    for i in 0..n {
        let cx = i / 2;
        let side = i % 2;
        let y = i32::from(y_row[i]);
        let cb = i32::from(upsample(cb_near, cb_far, cx)[side]) - 128;
        let cr = i32::from(upsample(cr_near, cr_far, cx)[side]) - 128;
        let r = (y + ((91_881 * cr + (1 << 15)) >> 16)).clamp(0, 255) as u8;
        let g = (y + ((-22_554 * cb - 46_802 * cr + (1 << 15)) >> 16)).clamp(0, 255) as u8;
        let b = (y + ((116_130 * cb + (1 << 15)) >> 16)).clamp(0, 255) as u8;
        pixels[4 * i..4 * i + 4].copy_from_slice(&[r, g, b, 255]);
    }
}

/// AVX2 fused 4:2:0 / 4:2:2 triangle upsample + YCbCr→RGBA8 (32 px / iter,
/// zero closures, 4 × 32-byte `vperm2i128` stores). O(pixels).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
fn convert_420_row_avx2(
    y_row: &[u8],
    cb_near: &[u8],
    cb_far: &[u8],
    cr_near: &[u8],
    cr_far: &[u8],
    add: [u16; 2],
    pixels: &mut [u8],
) {
    use std::arch::x86_64::*;

    let px_count = pixels.len() / 4;
    if px_count == 0 {
        return;
    }
    let blocks32 = px_count.div_ceil(32);
    let y_need = blocks32 * 32;
    let c_need = blocks32 * 16 + 2;
    assert!(
        y_row.len() >= y_need
            && cb_near.len() >= c_need
            && cb_far.len() >= c_need
            && cr_near.len() >= c_need
            && cr_far.len() >= c_need,
        "fused 4:2:0 row buffers too short for {px_count} px"
    );

    let zero = _mm256_setzero_si256();
    let c_neg128 = _mm256_set1_epi16(-128);
    let c_add0 = _mm256_set1_epi16(add[0] as i16);
    let c_add1 = _mm256_set1_epi16(add[1] as i16);
    let c_5 = _mm256_set1_epi16(5);
    let c_6587 = _mm256_set1_epi16(6_587);
    let c_green =
        _mm256_set1_epi32((-11_277i16 as u16 as u32 | ((-23_401i16 as u16 as u32) << 16)) as i32);
    let c_round14 = _mm256_set1_epi32(1 << 14);
    let c_neg29884 = _mm256_set1_epi16(-29_884);
    let c_2 = _mm256_set1_epi16(2);
    let c_16384 = _mm256_set1_epi16(1 << 14);
    let opaque = _mm256_set1_epi8(-1);

    macro_rules! upsample_16 {
        ($near:expr, $far:expr, $cx:expr) => {{
            // SAFETY: caller guarantees `>= 18` readable bytes past `$cx`.
            let (nl, nm, nr, fl, fm, fr) = unsafe {
                (
                    _mm256_cvtepu8_epi16(_mm_loadu_si128($near.add($cx).cast())),
                    _mm256_cvtepu8_epi16(_mm_loadu_si128($near.add($cx + 1).cast())),
                    _mm256_cvtepu8_epi16(_mm_loadu_si128($near.add($cx + 2).cast())),
                    _mm256_cvtepu8_epi16(_mm_loadu_si128($far.add($cx).cast())),
                    _mm256_cvtepu8_epi16(_mm_loadu_si128($far.add($cx + 1).cast())),
                    _mm256_cvtepu8_epi16(_mm_loadu_si128($far.add($cx + 2).cast())),
                )
            };
            let sl = _mm256_add_epi16(_mm256_add_epi16(nl, _mm256_slli_epi16::<1>(nl)), fl);
            let sm = _mm256_add_epi16(_mm256_add_epi16(nm, _mm256_slli_epi16::<1>(nm)), fm);
            let sr = _mm256_add_epi16(_mm256_add_epi16(nr, _mm256_slli_epi16::<1>(nr)), fr);
            let m3 = _mm256_add_epi16(sm, _mm256_slli_epi16::<1>(sm));
            let even = _mm256_srli_epi16::<4>(_mm256_add_epi16(_mm256_add_epi16(m3, sl), c_add0));
            let odd = _mm256_srli_epi16::<4>(_mm256_add_epi16(_mm256_add_epi16(m3, sr), c_add1));
            (
                _mm256_add_epi16(_mm256_unpacklo_epi16(even, odd), c_neg128),
                _mm256_add_epi16(_mm256_unpackhi_epi16(even, odd), c_neg128),
            )
        }};
    }

    macro_rules! ycc_32 {
        ($i:expr, $out_ptr:expr) => {{
            let x = $i * 32;
            let cx = $i * 16;
            // SAFETY: caller guarantees `>= 32` readable bytes past `x`.
            let yv = unsafe { _mm256_loadu_si256(y_row.as_ptr().add(x).cast()) };
            let y0 = _mm256_unpacklo_epi8(yv, zero);
            let y1 = _mm256_unpackhi_epi8(yv, zero);
            let (cb0, cb1) = upsample_16!(cb_near.as_ptr(), cb_far.as_ptr(), cx);
            let (cr0, cr1) = upsample_16!(cr_near.as_ptr(), cr_far.as_ptr(), cx);

            let tw_r0 = _mm256_add_epi16(cr0, cr0);
            let r0 = _mm256_add_epi16(
                y0,
                _mm256_add_epi16(
                    cr0,
                    _mm256_mulhi_epi16(
                        _mm256_add_epi16(_mm256_add_epi16(tw_r0, tw_r0), c_5),
                        c_6587,
                    ),
                ),
            );
            let g0a = _mm256_srai_epi32::<15>(_mm256_add_epi32(
                _mm256_madd_epi16(_mm256_unpacklo_epi16(cb0, cr0), c_green),
                c_round14,
            ));
            let g0b = _mm256_srai_epi32::<15>(_mm256_add_epi32(
                _mm256_madd_epi16(_mm256_unpackhi_epi16(cb0, cr0), c_green),
                c_round14,
            ));
            let g0 = _mm256_add_epi16(y0, _mm256_packs_epi32(g0a, g0b));
            let tw_b0 = _mm256_add_epi16(cb0, cb0);
            let b0 = _mm256_add_epi16(
                y0,
                _mm256_add_epi16(
                    tw_b0,
                    _mm256_mulhi_epi16(
                        _mm256_add_epi16(_mm256_mulhi_epi16(tw_b0, c_neg29884), c_2),
                        c_16384,
                    ),
                ),
            );

            let tw_r1 = _mm256_add_epi16(cr1, cr1);
            let r1 = _mm256_add_epi16(
                y1,
                _mm256_add_epi16(
                    cr1,
                    _mm256_mulhi_epi16(
                        _mm256_add_epi16(_mm256_add_epi16(tw_r1, tw_r1), c_5),
                        c_6587,
                    ),
                ),
            );
            let g1a = _mm256_srai_epi32::<15>(_mm256_add_epi32(
                _mm256_madd_epi16(_mm256_unpacklo_epi16(cb1, cr1), c_green),
                c_round14,
            ));
            let g1b = _mm256_srai_epi32::<15>(_mm256_add_epi32(
                _mm256_madd_epi16(_mm256_unpackhi_epi16(cb1, cr1), c_green),
                c_round14,
            ));
            let g1 = _mm256_add_epi16(y1, _mm256_packs_epi32(g1a, g1b));
            let tw_b1 = _mm256_add_epi16(cb1, cb1);
            let b1 = _mm256_add_epi16(
                y1,
                _mm256_add_epi16(
                    tw_b1,
                    _mm256_mulhi_epi16(
                        _mm256_add_epi16(_mm256_mulhi_epi16(tw_b1, c_neg29884), c_2),
                        c_16384,
                    ),
                ),
            );

            let r = _mm256_packus_epi16(r0, r1);
            let g = _mm256_packus_epi16(g0, g1);
            let b = _mm256_packus_epi16(b0, b1);
            let rg_lo = _mm256_unpacklo_epi8(r, g);
            let rg_hi = _mm256_unpackhi_epi8(r, g);
            let ba_lo = _mm256_unpacklo_epi8(b, opaque);
            let ba_hi = _mm256_unpackhi_epi8(b, opaque);
            let p0 = _mm256_unpacklo_epi16(rg_lo, ba_lo);
            let p1 = _mm256_unpackhi_epi16(rg_lo, ba_lo);
            let p2 = _mm256_unpacklo_epi16(rg_hi, ba_hi);
            let p3 = _mm256_unpackhi_epi16(rg_hi, ba_hi);
            // SAFETY: `$out_ptr` has 128 writable bytes.
            unsafe {
                _mm256_storeu_si256($out_ptr.cast(), _mm256_permute2x128_si256::<0x20>(p0, p1));
                _mm256_storeu_si256(
                    $out_ptr.add(32).cast(),
                    _mm256_permute2x128_si256::<0x20>(p2, p3),
                );
                _mm256_storeu_si256(
                    $out_ptr.add(64).cast(),
                    _mm256_permute2x128_si256::<0x31>(p0, p1),
                );
                _mm256_storeu_si256(
                    $out_ptr.add(96).cast(),
                    _mm256_permute2x128_si256::<0x31>(p2, p3),
                );
            }
        }};
    }

    let (whole, rest) = pixels.as_chunks_mut::<{ 4 * 32 }>();
    let mut i = 0;
    while i < whole.len() {
        ycc_32!(i, whole[i].as_mut_ptr());
        i += 1;
    }
    if !rest.is_empty() {
        let mut tail = [0u8; 4 * 32];
        ycc_32!(i, tail.as_mut_ptr());
        rest.copy_from_slice(&tail[..rest.len()]);
    }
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

/// Bitwise complement of 32 packed bytes. O(1).
#[inline(always)]
fn not<W: Wide>(wide: W, samples: W) -> W {
    wide.of([Lanes::of([!0; 4]); 2]).less_words(samples)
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
                scaled(wide, not(wide, r), k),
                scaled(wide, not(wide, g), k),
                scaled(wide, not(wide, b), k),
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
            let nk = not(wide, wide.load_bytes(s3));
            [
                scaled(wide, not(wide, c0), nk),
                scaled(wide, not(wide, c1), nk),
                scaled(wide, not(wide, c2), nk),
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
    fn converts_420_fused_bit_exact() {
        let mut seed = 0x51a7_3c91u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed >> 16) as u8
        };
        let y_row: Vec<u8> = (0..128 + 32).map(|_| next()).collect();
        let cb_near: Vec<u8> = (0..64 + 32).map(|_| next()).collect();
        let cb_far: Vec<u8> = (0..64 + 32).map(|_| next()).collect();
        let cr_near: Vec<u8> = (0..64 + 32).map(|_| next()).collect();
        let cr_far: Vec<u8> = (0..64 + 32).map(|_| next()).collect();
        for width in [1, 3, 17, 32, 33, 64, 99, 128] {
            for add in [[8, 7], [4, 8]] {
                let mut got = vec![0u8; width * 4];
                let mut want = vec![0u8; width * 4];
                convert_420_row(&y_row, &cb_near, &cb_far, &cr_near, &cr_far, add, &mut got);
                convert_420_row_scalar(
                    &y_row, &cb_near, &cb_far, &cr_near, &cr_far, add, &mut want,
                );
                assert_eq!(got, want, "width={width} add={add:?}");
            }
        }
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
