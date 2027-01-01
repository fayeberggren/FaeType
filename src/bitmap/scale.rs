//! Mipmapped resampling of RGBA8 images into texture form (colour premultiplied
//! in linear light and sRGB-encoded, [`Form::Texture`]): single-pass linear
//! box-downsampling while the image is at least twice the target size on an
//! axis, then SoA bilinear sampling and 3-channel sRGB encoding.
//!
//! [`Form::Texture`]: crate::image::Form::Texture

use crate::image::color::{DECODE_U16, encode};
#[cfg(target_arch = "x86_64")]
use crate::simd::{Kernel, Level};

/// Computes `((x + 128) + ((x + 128) >> 8)) >> 8`, equivalent to rounded `x / 255`
/// for `0 <= x <= 65535 * 255`. O(1).
#[inline(always)]
fn div255(x: u32) -> u16 {
    let t = x + 128;
    ((t + (t >> 8)) >> 8) as u16
}

/// Decodes one RGBA8 pixel to linear premultiplied `[u16; 4]`. When `PREMUL` is
/// true, `pixels` is straight RGBA8; otherwise it is already in texture form.
/// O(1).
#[inline(always)]
fn decode_px<const PREMUL: bool>(px: [u8; 4]) -> [u16; 4] {
    let a = px[3];
    if a == 255 {
        return [
            DECODE_U16[usize::from(px[0])],
            DECODE_U16[usize::from(px[1])],
            DECODE_U16[usize::from(px[2])],
            65535,
        ];
    }
    if a == 0 {
        return [0; 4];
    }
    if PREMUL {
        let a32 = u32::from(a);
        [
            div255(u32::from(DECODE_U16[usize::from(px[0])]) * a32),
            div255(u32::from(DECODE_U16[usize::from(px[1])]) * a32),
            div255(u32::from(DECODE_U16[usize::from(px[2])]) * a32),
            u16::from(a) * 257,
        ]
    } else {
        [
            DECODE_U16[usize::from(px[0])],
            DECODE_U16[usize::from(px[1])],
            DECODE_U16[usize::from(px[2])],
            u16::from(a) * 257,
        ]
    }
}

/// Encodes one linear premultiplied `[u16; 4]` texel to texture-form RGBA8.
/// O(1).
#[inline(always)]
fn encode_px(ch: [u16; 4]) -> [u8; 4] {
    let a = ch[3];
    if a == 0 {
        return [0; 4];
    }
    let ch_enc = |v: u16| -> u8 {
        let f = f32::from(v.min(a)) * (1.0 / 65535.0);
        (encode(f) * 255.0 + 0.5) as u8
    };
    [
        ch_enc(ch[0]),
        ch_enc(ch[1]),
        ch_enc(ch[2]),
        ((u32::from(a) * 255 + 32768) >> 16) as u8,
    ]
}

/// Computes the number of halving steps `(kx, ky)` and the halved dimensions
/// `(w, h)` for resampling `src` to `dst`. O(log(src / dst)).
fn halving(src_w: usize, src_h: usize, dst_w: usize, dst_h: usize) -> (usize, usize, usize, usize) {
    let mut kx = 0usize;
    let mut w = src_w;
    while w >= 2 * dst_w {
        w /= 2;
        kx += 1;
    }
    let mut ky = 0usize;
    let mut h = src_h;
    while h >= 2 * dst_h {
        h /= 2;
        ky += 1;
    }
    (kx, ky, w, h)
}

/// Computes a single-pass linear box-downsample of RGBA8 bytes using the
/// fastest available path (AVX2 8-pixel transparent skip when aligned).
/// O(src_w × src_h).
fn to_linear_downsampled<const PREMUL: bool>(
    pixels: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> (usize, usize, Vec<[u16; 4]>) {
    let (kx, ky, w, h) = halving(src_w, src_h, dst_w, dst_h);
    let bx = 1usize << kx;
    let by = 1usize << ky;
    // Route `kx + ky > 16` (which would overflow `u32` accumulators on solid
    // blocks, e.g. `512×512 → 1×1`) and odd axes that do not divide evenly by
    // `2^k` to recursive halving so trailing 3-wide spans match the reference.
    if kx + ky > 16
        || (kx > 0 && !src_w.is_multiple_of(bx))
        || (ky > 0 && !src_h.is_multiple_of(by))
    {
        return to_linear_odd::<PREMUL>(pixels, src_w, src_h, dst_w, dst_h);
    }
    #[cfg(target_arch = "x86_64")]
    if Kernel::chosen().level() == Level::Avx2 {
        // SAFETY: `Kernel::chosen()` only reports `Level::Avx2` on AVX2 CPUs.
        return (w, h, unsafe {
            to_linear_pow2_avx2::<PREMUL>(pixels, src_w, src_h, w, h, kx, ky)
        });
    }
    (
        w,
        h,
        to_linear_pow2_scalar::<PREMUL>(pixels, src_w, src_h, w, h, kx, ky),
    )
}

/// General odd-axis fallback: decodes to linear `u16` and halves recursively
/// with 3-wide tail spans. O(src_w × src_h).
fn to_linear_odd<const PREMUL: bool>(
    pixels: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> (usize, usize, Vec<[u16; 4]>) {
    let mut width = src_w;
    let mut height = src_h;
    let mut level: Vec<[u16; 4]> = pixels
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&px| decode_px::<PREMUL>(px))
        .collect();
    while width >= 2 * dst_w || height >= 2 * dst_h {
        let hx = width >= 2 * dst_w;
        let hy = height >= 2 * dst_h;
        let nw = if hx { width / 2 } else { width };
        let nh = if hy { height / 2 } else { height };
        let mut next = Vec::with_capacity(nw * nh);
        for oy in 0..nh {
            let (sy, sh) = if hy {
                (2 * oy, if oy + 1 == nh { height - 2 * oy } else { 2 })
            } else {
                (oy, 1)
            };
            for ox in 0..nw {
                let (sx, sw) = if hx {
                    (2 * ox, if ox + 1 == nw { width - 2 * ox } else { 2 })
                } else {
                    (ox, 1)
                };
                let mut sum = [0u32; 4];
                for dy in 0..sh {
                    for dx in 0..sw {
                        let p = level[(sy + dy) * width + (sx + dx)];
                        sum[0] += u32::from(p[0]);
                        sum[1] += u32::from(p[1]);
                        sum[2] += u32::from(p[2]);
                        sum[3] += u32::from(p[3]);
                    }
                }
                let cnt = (sw * sh) as u32;
                let half = cnt / 2;
                next.push([
                    ((sum[0] + half) / cnt) as u16,
                    ((sum[1] + half) / cnt) as u16,
                    ((sum[2] + half) / cnt) as u16,
                    ((sum[3] + half) / cnt) as u16,
                ]);
            }
        }
        level = next;
        width = nw;
        height = nh;
    }
    (width, height, level)
}

/// Portable scalar power-of-two linear box downsampler. O(src_w × src_h).
#[allow(clippy::too_many_arguments)]
fn to_linear_pow2_scalar<const PREMUL: bool>(
    pixels: &[u8],
    src_w: usize,
    src_h: usize,
    w: usize,
    h: usize,
    kx: usize,
    ky: usize,
) -> Vec<[u16; 4]> {
    if kx == 0 && ky == 0 {
        return pixels
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&px| decode_px::<PREMUL>(px))
            .collect();
    }
    let bx = 1usize << kx;
    let by = 1usize << ky;
    let shift = kx + ky;
    let half = 1u32 << (shift - 1);
    let mut out = vec![[0u16; 4]; w * h];
    let mut acc = vec![[0u32; 4]; w];
    debug_assert_eq!(h * by, src_h);
    for oy in 0..h {
        acc.fill([0; 4]);
        for dy in 0..by {
            let sy = oy * by + dy;
            let srow = &pixels[sy * src_w * 4..(sy + 1) * src_w * 4];
            for (ox, a) in acc.iter_mut().enumerate() {
                let cell = &srow[ox * bx * 4..(ox + 1) * bx * 4];
                for &px in cell.as_chunks::<4>().0 {
                    let p = decode_px::<PREMUL>(px);
                    a[0] += u32::from(p[0]);
                    a[1] += u32::from(p[1]);
                    a[2] += u32::from(p[2]);
                    a[3] += u32::from(p[3]);
                }
            }
        }
        let orow = &mut out[oy * w..(oy + 1) * w];
        for (o, a) in orow.iter_mut().zip(&acc) {
            *o = [
                ((a[0] + half) >> shift) as u16,
                ((a[1] + half) >> shift) as u16,
                ((a[2] + half) >> shift) as u16,
                ((a[3] + half) >> shift) as u16,
            ];
        }
    }
    out
}

/// AVX2 power-of-two linear box downsampler with 8-pixel/4-pixel transparent
/// skipping. O(src_w × src_h).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
fn to_linear_pow2_avx2<const PREMUL: bool>(
    pixels: &[u8],
    src_w: usize,
    src_h: usize,
    w: usize,
    h: usize,
    kx: usize,
    ky: usize,
) -> Vec<[u16; 4]> {
    use std::arch::x86_64::*;

    let bx = 1usize << kx;
    let by = 1usize << ky;
    let alpha_mask = _mm256_set1_epi32(0xff00_0000u32 as i32);

    if kx == 0 && ky == 0 {
        let mut out = vec![[0u16; 4]; src_w * src_h];
        let (in_chunks, in_rest) = pixels.as_chunks::<32>();
        let (out_chunks, out_rest) = out.as_chunks_mut::<8>();
        for (oc, ic) in out_chunks.iter_mut().zip(in_chunks) {
            // SAFETY: `ic` is 32 readable bytes and this function has AVX2.
            let v = unsafe { _mm256_loadu_si256(ic.as_ptr().cast()) };
            if _mm256_testz_si256(v, alpha_mask) != 0 {
                continue;
            }
            let (pxs, _) = ic.as_chunks::<4>();
            for i in 0..8 {
                oc[i] = decode_px::<PREMUL>(pxs[i]);
            }
        }
        for (o, &px) in out_rest.iter_mut().zip(in_rest.as_chunks::<4>().0) {
            *o = decode_px::<PREMUL>(px);
        }
        return out;
    }

    let shift = (kx + ky) as i32;
    let half = _mm_set1_epi32(1 << (shift - 1));
    let sh = _mm_cvtsi32_si128(shift);
    let alpha_mask_128 = _mm_set1_epi32(0xff00_0000u32 as i32);
    let mut out = vec![[0u16; 4]; w * h];
    let mut acc = vec![[0u32; 4]; w];
    debug_assert_eq!(h * by, src_h);

    macro_rules! acc_px {
        ($a:expr, $px:expr) => {{
            let p = decode_px::<PREMUL>($px);
            $a[0] += u32::from(p[0]);
            $a[1] += u32::from(p[1]);
            $a[2] += u32::from(p[2]);
            $a[3] += u32::from(p[3]);
        }};
    }

    for oy in 0..h {
        acc.fill([0; 4]);
        for dy in 0..by {
            let sy = oy * by + dy;
            let srow = &pixels[sy * src_w * 4..(sy + 1) * src_w * 4];
            if bx == 8 {
                for (a, chunk) in acc.iter_mut().zip(srow.as_chunks::<32>().0) {
                    // SAFETY: `chunk` is 32 readable bytes.
                    let v = unsafe { _mm256_loadu_si256(chunk.as_ptr().cast()) };
                    if _mm256_testz_si256(v, alpha_mask) != 0 {
                        continue;
                    }
                    for &px in chunk.as_chunks::<4>().0 {
                        acc_px!(a, px);
                    }
                }
            } else if bx == 4 {
                for (a, chunk) in acc.iter_mut().zip(srow.as_chunks::<16>().0) {
                    // SAFETY: `chunk` is 16 readable bytes.
                    let v = unsafe { _mm_loadu_si128(chunk.as_ptr().cast()) };
                    if _mm_testz_si128(v, alpha_mask_128) != 0 {
                        continue;
                    }
                    for &px in chunk.as_chunks::<4>().0 {
                        acc_px!(a, px);
                    }
                }
            } else if bx == 2 {
                let (acc_quads, acc_tail) = acc.as_chunks_mut::<4>();
                let (in_32, in_tail) = srow.as_chunks::<32>();
                for (ac, chunk) in acc_quads.iter_mut().zip(in_32) {
                    // SAFETY: `chunk` is 32 readable bytes.
                    let v = unsafe { _mm256_loadu_si256(chunk.as_ptr().cast()) };
                    if _mm256_testz_si256(v, alpha_mask) != 0 {
                        continue;
                    }
                    for (a, pair) in ac.iter_mut().zip(chunk.as_chunks::<8>().0) {
                        for &px in pair.as_chunks::<4>().0 {
                            acc_px!(a, px);
                        }
                    }
                }
                for (a, pair) in acc_tail.iter_mut().zip(in_tail.as_chunks::<8>().0) {
                    for &px in pair.as_chunks::<4>().0 {
                        acc_px!(a, px);
                    }
                }
            } else {
                for (a, cell) in acc.iter_mut().zip(srow.chunks_exact(bx * 4)) {
                    for &px in cell.as_chunks::<4>().0 {
                        acc_px!(a, px);
                    }
                }
            }
        }
        let orow = &mut out[oy * w..(oy + 1) * w];
        for (o, a) in orow.iter_mut().zip(&acc) {
            // SAFETY: `a` is 16 readable bytes and `o` is 8 writable bytes.
            unsafe {
                let av = _mm_loadu_si128(a.as_ptr().cast());
                let avg = _mm_srl_epi32(_mm_add_epi32(av, half), sh);
                let packed = _mm_packus_epi32(avg, avg);
                _mm_storel_epi64(o.as_mut_ptr().cast(), packed);
            }
        }
    }
    out
}

/// Bilinear placement for output coordinate `i` mapping `target` to `source`.
/// Returns `(low, high, frac_q15)` where `frac_q15` is in `0..32768`. O(1).
#[inline(always)]
fn place(i: usize, target: usize, source: usize) -> (usize, usize, u16) {
    let at =
        ((i as f32 + 0.5) * source as f32 / target as f32 - 0.5).clamp(0.0, (source - 1) as f32);
    let low = at.floor() as usize;
    let frac = ((at - low as f32) * 32768.0 + 0.5) as u16;
    let high = (low + 1).min(source - 1);
    if frac == 32768 {
        return (high, high, 0);
    }
    (low, high, frac)
}

/// Horizontally resamples `srow` into SoA planes `[r, g, b, a]` of length `pad_w`.
/// O(dst_w).
#[inline(always)]
fn fill_horiz_scalar(
    srow: &[[u16; 4]],
    cols: &[(usize, usize, u16)],
    dr: &mut [u16],
    dg: &mut [u16],
    db: &mut [u16],
    da: &mut [u16],
) {
    for (x, &(x0, x1, fx)) in cols.iter().enumerate() {
        let a = srow[x0];
        let b = srow[x1];
        if fx == 0 || a == b {
            dr[x] = a[0];
            dg[x] = a[1];
            db[x] = a[2];
            da[x] = a[3];
        } else {
            let w1 = u32::from(fx);
            let w0 = 32768 - w1;
            dr[x] = ((u32::from(a[0]) * w0 + u32::from(b[0]) * w1 + 16384) >> 15) as u16;
            dg[x] = ((u32::from(a[1]) * w0 + u32::from(b[1]) * w1 + 16384) >> 15) as u16;
            db[x] = ((u32::from(a[2]) * w0 + u32::from(b[2]) * w1 + 16384) >> 15) as u16;
            da[x] = ((u32::from(a[3]) * w0 + u32::from(b[3]) * w1 + 16384) >> 15) as u16;
        }
    }
}

/// Samples linear premultiplied `u16` texels bilinearly into texture-form
/// RGBA8 (`dst_w × dst_h`) using the fastest available path. O(dst_w × dst_h).
pub(crate) fn sample_linear(
    src: &[[u16; 4]],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<u8> {
    #[cfg(target_arch = "x86_64")]
    if Kernel::chosen().level() == Level::Avx2 {
        // SAFETY: `Kernel::chosen()` only reports `Level::Avx2` on AVX2 CPUs.
        return unsafe { sample_linear_avx2(src, src_w, src_h, dst_w, dst_h) };
    }
    sample_linear_scalar(src, src_w, src_h, dst_w, dst_h)
}

/// Portable scalar SoA bilinear sampler for [`sample_linear`].
/// O(dst_w × dst_h).
fn sample_linear_scalar(
    src: &[[u16; 4]],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<u8> {
    let cols: Vec<(usize, usize, u16)> = (0..dst_w).map(|x| place(x, dst_w, src_w)).collect();
    let mut buf = vec![0u16; 8 * dst_w];
    let (mut n0, mut n1) = buf.split_at_mut(4 * dst_w);
    let mut held0 = usize::MAX;
    let mut held1 = usize::MAX;
    let mut out = vec![0u8; 4 * dst_w * dst_h];

    for (y, out_row) in out.chunks_exact_mut(4 * dst_w).enumerate() {
        let (y0, y1, fy) = place(y, dst_h, src_h);
        if held1 == y0 {
            std::mem::swap(&mut n0, &mut n1);
            std::mem::swap(&mut held0, &mut held1);
        }
        if held0 != y0 {
            held0 = y0;
            let (r, rest) = n0.split_at_mut(dst_w);
            let (g, rest) = rest.split_at_mut(dst_w);
            let (b, a) = rest.split_at_mut(dst_w);
            fill_horiz_scalar(&src[y0 * src_w..(y0 + 1) * src_w], &cols, r, g, b, a);
        }
        if held1 != y1 {
            held1 = y1;
            if y1 == y0 {
                n1.copy_from_slice(n0);
            } else {
                let (r, rest) = n1.split_at_mut(dst_w);
                let (g, rest) = rest.split_at_mut(dst_w);
                let (b, a) = rest.split_at_mut(dst_w);
                fill_horiz_scalar(&src[y1 * src_w..(y1 + 1) * src_w], &cols, r, g, b, a);
            }
        }
        let w1 = u32::from(fy);
        let w0 = 32768 - w1;
        let fy_zero = fy == 0;
        let (r0, rest0) = n0.split_at(dst_w);
        let (g0, rest0) = rest0.split_at(dst_w);
        let (b0, a0) = rest0.split_at(dst_w);
        let (r1, rest1) = n1.split_at(dst_w);
        let (g1, rest1) = rest1.split_at(dst_w);
        let (b1, a1) = rest1.split_at(dst_w);
        let mut prev: Option<([u16; 4], [u8; 4])> = None;
        for (x, px) in out_row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let ta = a0[x];
            let ba = a1[x];
            if ta == 0 && ba == 0 {
                continue;
            }
            let ch = if fy_zero {
                [r0[x], g0[x], b0[x], ta]
            } else {
                [
                    ((u32::from(r0[x]) * w0 + u32::from(r1[x]) * w1 + 16384) >> 15) as u16,
                    ((u32::from(g0[x]) * w0 + u32::from(g1[x]) * w1 + 16384) >> 15) as u16,
                    ((u32::from(b0[x]) * w0 + u32::from(b1[x]) * w1 + 16384) >> 15) as u16,
                    ((u32::from(ta) * w0 + u32::from(ba) * w1 + 16384) >> 15) as u16,
                ]
            };
            match prev {
                Some((pin, pout)) if ch == pin => *px = pout,
                _ => {
                    let enc = encode_px(ch);
                    prev = Some((ch, enc));
                    *px = enc;
                }
            }
        }
    }
    out
}

/// Horizontally resamples `srow` into SoA planes of length `pad_w` using
/// 64-bit SSE2 lerp (4 channels at once). O(dst_w).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
fn fill_horiz_avx2(srow: &[[u16; 4]], cols: &[(usize, usize, u16)], dst: &mut [u16], pad_w: usize) {
    use std::arch::x86_64::*;

    let (dr, rest) = dst.split_at_mut(pad_w);
    let (dg, rest) = rest.split_at_mut(pad_w);
    let (db, da) = rest.split_at_mut(pad_w);
    for (x, &(x0, x1, fx)) in cols.iter().enumerate() {
        let a = srow[x0];
        let b = srow[x1];
        if fx == 0 || a == b {
            dr[x] = a[0];
            dg[x] = a[1];
            db[x] = a[2];
            da[x] = a[3];
        } else {
            let w1 = (fx << 1) as i16;
            let w0 = ((65536u32 - (u32::from(fx) << 1)) & 0xffff) as i16;
            // SAFETY: `a` and `b` are 8 readable bytes (`[u16; 4]`).
            let (av, bv) = unsafe {
                (
                    _mm_loadl_epi64(a.as_ptr().cast()),
                    _mm_loadl_epi64(b.as_ptr().cast()),
                )
            };
            let lo = _mm_adds_epu16(
                _mm_add_epi16(
                    _mm_mulhi_epu16(av, _mm_set1_epi16(w0)),
                    _mm_mulhi_epu16(bv, _mm_set1_epi16(w1)),
                ),
                _mm_set1_epi16(1),
            );
            dr[x] = _mm_extract_epi16::<0>(lo) as u16;
            dg[x] = _mm_extract_epi16::<1>(lo) as u16;
            db[x] = _mm_extract_epi16::<2>(lo) as u16;
            da[x] = _mm_extract_epi16::<3>(lo) as u16;
        }
    }
}

/// Combined winning AVX2 SoA bilinear sampler: single dispatch, single SoA
/// scratch allocation, 16-pixel 256-bit vertical lerp with zero-block and
/// flat-block skip, half-block alpha skip, and 3-channel SoA sRGB polynomial
/// encoding (no `sqrt` on alpha). O(dst_w × dst_h).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn sample_linear_avx2(
    src: &[[u16; 4]],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<u8> {
    use std::arch::x86_64::*;

    let cols: Vec<(usize, usize, u16)> = (0..dst_w).map(|x| place(x, dst_w, src_w)).collect();
    let pad_w = dst_w.next_multiple_of(16);
    // One contiguous allocation holding two 4-plane SoA rows.
    let mut buf = vec![0u16; 8 * pad_w];
    let (mut n0, mut n1) = buf.split_at_mut(4 * pad_w);
    let mut held0 = usize::MAX;
    let mut held1 = usize::MAX;
    let mut out = vec![0u8; 4 * dst_w * dst_h];

    let inv65535 = _mm256_set1_ps(1.0 / 65535.0);
    let c5 = _mm256_set1_ps(-0.033_772_53);
    let c4 = _mm256_set1_ps(0.312_001_53);
    let c3 = _mm256_set1_ps(0.910_733_64);
    let c2 = _mm256_set1_ps(-0.163_995_64);
    let c1 = _mm256_set1_ps(0.033_302_05);
    let c0 = _mm256_set1_ps(-0.058_269_132);
    let c_lin = _mm256_set1_ps(12.92);
    let c_thresh = _mm256_set1_ps(0.003_130_8);
    let c_255 = _mm256_set1_ps(255.0);
    let c_32768 = _mm256_set1_epi32(32768);
    let c_u16_1_256 = _mm256_set1_epi16(1);
    let c_neg1_256 = _mm256_set1_epi16(-1);

    macro_rules! enc_8f {
        ($u16x8:expr) => {{
            let f = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32($u16x8)), inv65535);
            let t = _mm256_sqrt_ps(_mm256_sqrt_ps(_mm256_sqrt_ps(f)));
            let p = _mm256_add_ps(_mm256_mul_ps(c5, t), c4);
            let p = _mm256_add_ps(_mm256_mul_ps(p, t), c3);
            let p = _mm256_add_ps(_mm256_mul_ps(p, t), c2);
            let p = _mm256_add_ps(_mm256_mul_ps(p, t), c1);
            let p = _mm256_add_ps(_mm256_mul_ps(p, t), c0);
            let lin = _mm256_mul_ps(f, c_lin);
            let mask = _mm256_cmp_ps::<_CMP_LE_OQ>(f, c_thresh);
            let srgb = _mm256_blendv_ps(p, lin, mask);
            _mm256_cvtps_epi32(_mm256_mul_ps(srgb, c_255))
        }};
    }

    macro_rules! encode_half {
        ($r:expr, $g:expr, $b:expr, $a:expr) => {{
            let ri = enc_8f!(_mm_min_epu16($r, $a));
            let gi = enc_8f!(_mm_min_epu16($g, $a));
            let bi = enc_8f!(_mm_min_epu16($b, $a));
            // Exact `((a * 255 + 32768) >> 16)` in 32-bit lanes (bit-exact with
            // `encode_px` for all 65.536 `u16` values, avoiding `u16` saturation
            // that truncated 255 → 254).
            let a32 = _mm256_cvtepu16_epi32($a);
            let ai = _mm256_srli_epi32::<16>(_mm256_add_epi32(
                _mm256_sub_epi32(_mm256_slli_epi32::<8>(a32), a32),
                c_32768,
            ));
            let rg = _mm256_or_si256(ri, _mm256_slli_epi32::<8>(gi));
            let ba_p = _mm256_or_si256(_mm256_slli_epi32::<16>(bi), _mm256_slli_epi32::<24>(ai));
            _mm256_or_si256(rg, ba_p)
        }};
    }

    for (y, out_row) in out.chunks_exact_mut(4 * dst_w).enumerate() {
        let (y0, y1, fy) = place(y, dst_h, src_h);
        if held1 == y0 {
            std::mem::swap(&mut n0, &mut n1);
            std::mem::swap(&mut held0, &mut held1);
        }
        if held0 != y0 {
            held0 = y0;
            fill_horiz_avx2(&src[y0 * src_w..(y0 + 1) * src_w], &cols, n0, pad_w);
        }
        if held1 != y1 {
            held1 = y1;
            if y1 == y0 {
                n1.copy_from_slice(n0);
            } else {
                fill_horiz_avx2(&src[y1 * src_w..(y1 + 1) * src_w], &cols, n1, pad_w);
            }
        }

        let w1_v = _mm256_set1_epi16((fy << 1) as i16);
        let w0_v = _mm256_set1_epi16(((65536u32 - (u32::from(fy) << 1)) & 0xffff) as i16);
        let fy_zero = fy == 0;

        let mut prev_tr = c_neg1_256;
        let mut prev_tg = c_neg1_256;
        let mut prev_tb = c_neg1_256;
        let mut prev_ta = c_neg1_256;
        let mut prev_br = c_neg1_256;
        let mut prev_bg = c_neg1_256;
        let mut prev_bb = c_neg1_256;
        let mut prev_ba = c_neg1_256;
        let mut prev_out0 = _mm256_setzero_si256();
        let mut prev_out1 = _mm256_setzero_si256();
        let mut has_prev = false;

        let (r0, rest0) = n0.split_at(pad_w);
        let (g0, rest0) = rest0.split_at(pad_w);
        let (b0, a0) = rest0.split_at(pad_w);
        let (r1, rest1) = n1.split_at(pad_w);
        let (g1, rest1) = rest1.split_at(pad_w);
        let (b1, a1) = rest1.split_at(pad_w);

        let chunks_16 = dst_w / 16;
        for blk in 0..chunks_16 {
            let x = blk * 16;
            // SAFETY: `x + 16 <= dst_w <= pad_w` so all 32-byte loads are in bounds.
            let (ta, ba) = unsafe {
                (
                    _mm256_loadu_si256(a0.as_ptr().add(x).cast()),
                    _mm256_loadu_si256(a1.as_ptr().add(x).cast()),
                )
            };
            let any_a = _mm256_or_si256(ta, ba);
            if _mm256_testz_si256(any_a, any_a) != 0 {
                has_prev = false;
                continue;
            }
            // SAFETY: as above.
            let (tr, tg, tb, br, bg, bb) = unsafe {
                (
                    _mm256_loadu_si256(r0.as_ptr().add(x).cast()),
                    _mm256_loadu_si256(g0.as_ptr().add(x).cast()),
                    _mm256_loadu_si256(b0.as_ptr().add(x).cast()),
                    _mm256_loadu_si256(r1.as_ptr().add(x).cast()),
                    _mm256_loadu_si256(g1.as_ptr().add(x).cast()),
                    _mm256_loadu_si256(b1.as_ptr().add(x).cast()),
                )
            };
            // Flat/repeated 16-pixel block skip BEFORE vertical lerp.
            if has_prev {
                let d0 =
                    _mm256_or_si256(_mm256_xor_si256(tr, prev_tr), _mm256_xor_si256(tg, prev_tg));
                let d1 =
                    _mm256_or_si256(_mm256_xor_si256(tb, prev_tb), _mm256_xor_si256(ta, prev_ta));
                let d2 =
                    _mm256_or_si256(_mm256_xor_si256(br, prev_br), _mm256_xor_si256(bg, prev_bg));
                let d3 =
                    _mm256_or_si256(_mm256_xor_si256(bb, prev_bb), _mm256_xor_si256(ba, prev_ba));
                let diff = _mm256_or_si256(_mm256_or_si256(d0, d1), _mm256_or_si256(d2, d3));
                if _mm256_testz_si256(diff, diff) != 0 {
                    // SAFETY: `x * 4 + 64 <= dst_w * 4 == out_row.len()`.
                    unsafe {
                        let dst = out_row.as_mut_ptr().add(x * 4);
                        _mm256_storeu_si256(dst.cast(), prev_out0);
                        _mm256_storeu_si256(dst.add(32).cast(), prev_out1);
                    }
                    continue;
                }
            }
            prev_tr = tr;
            prev_tg = tg;
            prev_tb = tb;
            prev_ta = ta;
            prev_br = br;
            prev_bg = bg;
            prev_bb = bb;
            prev_ba = ba;

            let (r, g, b, a) = if fy_zero {
                (tr, tg, tb, ta)
            } else {
                (
                    _mm256_adds_epu16(
                        _mm256_add_epi16(
                            _mm256_mulhi_epu16(tr, w0_v),
                            _mm256_mulhi_epu16(br, w1_v),
                        ),
                        c_u16_1_256,
                    ),
                    _mm256_adds_epu16(
                        _mm256_add_epi16(
                            _mm256_mulhi_epu16(tg, w0_v),
                            _mm256_mulhi_epu16(bg, w1_v),
                        ),
                        c_u16_1_256,
                    ),
                    _mm256_adds_epu16(
                        _mm256_add_epi16(
                            _mm256_mulhi_epu16(tb, w0_v),
                            _mm256_mulhi_epu16(bb, w1_v),
                        ),
                        c_u16_1_256,
                    ),
                    _mm256_adds_epu16(
                        _mm256_add_epi16(
                            _mm256_mulhi_epu16(ta, w0_v),
                            _mm256_mulhi_epu16(ba, w1_v),
                        ),
                        c_u16_1_256,
                    ),
                )
            };

            // Check pre-`+1` alpha (`any_a`) so transparent halves actually skip.
            let lo_any_a = _mm256_castsi256_si128(any_a);
            let out0 = if _mm_testz_si128(lo_any_a, lo_any_a) != 0 {
                _mm256_setzero_si256()
            } else {
                encode_half!(
                    _mm256_castsi256_si128(r),
                    _mm256_castsi256_si128(g),
                    _mm256_castsi256_si128(b),
                    _mm256_castsi256_si128(a)
                )
            };
            let hi_any_a = _mm256_extracti128_si256::<1>(any_a);
            let out1 = if _mm_testz_si128(hi_any_a, hi_any_a) != 0 {
                _mm256_setzero_si256()
            } else {
                encode_half!(
                    _mm256_extracti128_si256::<1>(r),
                    _mm256_extracti128_si256::<1>(g),
                    _mm256_extracti128_si256::<1>(b),
                    _mm256_extracti128_si256::<1>(a)
                )
            };
            prev_out0 = out0;
            prev_out1 = out1;
            has_prev = true;
            // SAFETY: `x * 4 + 64 <= dst_w * 4 == out_row.len()`.
            unsafe {
                let dst = out_row.as_mut_ptr().add(x * 4);
                _mm256_storeu_si256(dst.cast(), out0);
                _mm256_storeu_si256(dst.add(32).cast(), out1);
            }
        }

        // Tail of 0..15 pixels.
        let w1 = u32::from(fy);
        let w0 = 32768 - w1;
        for x in chunks_16 * 16..dst_w {
            let ta = a0[x];
            let ba = a1[x];
            if ta == 0 && ba == 0 {
                continue;
            }
            let ch = if fy_zero {
                [r0[x], g0[x], b0[x], ta]
            } else {
                [
                    ((u32::from(r0[x]) * w0 + u32::from(r1[x]) * w1 + 16384) >> 15) as u16,
                    ((u32::from(g0[x]) * w0 + u32::from(g1[x]) * w1 + 16384) >> 15) as u16,
                    ((u32::from(b0[x]) * w0 + u32::from(b1[x]) * w1 + 16384) >> 15) as u16,
                    ((u32::from(ta) * w0 + u32::from(ba) * w1 + 16384) >> 15) as u16,
                ]
            };
            let px = encode_px(ch);
            out_row[4 * x..4 * x + 4].copy_from_slice(&px);
        }
    }
    out
}

/// Resamples straight RGBA8 pixels (`width × height`) to texture-form RGBA8
/// (`target_width × target_height`) in linear light, fusing premultiplication
/// and box downsampling into one pass. O(width × height + target_width × target_height).
pub(crate) fn resize_straight(
    pixels: &[u8],
    width: usize,
    height: usize,
    target_width: usize,
    target_height: usize,
) -> Vec<u8> {
    debug_assert_eq!(pixels.len(), 4 * width * height);
    let (lw, lh, lin) =
        to_linear_downsampled::<true>(pixels, width, height, target_width, target_height);
    sample_linear(&lin, lw, lh, target_width, target_height)
}

/// Resamples texture-form RGBA8 pixels (`width × height`) to texture-form RGBA8
/// (`target_width × target_height`) in linear light. Unchanged at its own size.
/// O(width × height + target_width × target_height).
#[cfg(test)]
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
    let (lw, lh, lin) =
        to_linear_downsampled::<false>(pixels, width, height, target_width, target_height);
    sample_linear(&lin, lw, lh, target_width, target_height)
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
    fn simd_matches_scalar_and_reference_across_sizes() {
        let mut state = 0x9e37_79b9u32;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state >> 16) as u8
        };
        let (src_w, src_h) = (64, 64);
        let mut pixels = vec![0u8; 4 * src_w * src_h];
        for (i, px) in pixels.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            // Mix transparent, opaque, and semi-transparent pixels.
            let a = match i % 5 {
                0 => 0,
                1 => 255,
                _ => next(),
            };
            *px = [next(), next(), next(), a];
        }
        for target in [[1, 1], [16, 16], [32, 32], [64, 64], [128, 128], [512, 512]] {
            let (kx, ky, w, h) = halving(src_w, src_h, target[0], target[1]);
            let lin_s = to_linear_pow2_scalar::<true>(&pixels, src_w, src_h, w, h, kx, ky);
            let (_, _, lin_d) =
                to_linear_downsampled::<true>(&pixels, src_w, src_h, target[0], target[1]);
            assert_eq!(
                lin_s, lin_d,
                "linear downsample mismatch for {target:?} (kx={kx}, ky={ky})"
            );
            let scalar = sample_linear_scalar(&lin_s, w, h, target[0], target[1]);
            let dispatched = sample_linear(&lin_d, w, h, target[0], target[1]);
            assert_eq!(scalar.len(), dispatched.len());
            for (i, (&a, &b)) in scalar.iter().zip(&dispatched).enumerate() {
                assert!(
                    a.abs_diff(b) <= 1,
                    "SIMD/scalar diff for {target:?} byte {i}: {a} vs {b}"
                );
            }
            if target[0] <= 128 {
                let mut tex = pixels.clone();
                crate::image::color::to_texture(&mut tex);
                let want = reference(&tex, [src_w, src_h], target);
                for (i, (&a, &b)) in dispatched.iter().zip(&want).enumerate() {
                    assert!(
                        a.abs_diff(b) <= 1,
                        "ref diff for {target:?} byte {i}: {a} vs {b}"
                    );
                }
            }
        }
    }

    #[test]
    fn preserves_opaque_alpha_and_downscales_512_to_1() {
        for (src, dst) in [(24, 20), (40, 32)] {
            let pixels = [120u8, 180, 240, 255].repeat(src * src);
            let out = resize(&pixels, src, src, dst, dst);
            assert!(
                out.as_chunks::<4>().0.iter().all(|p| p[3] == 255),
                "expected opaque alpha 255 for {src}×{src} → {dst}×{dst}"
            );
        }
        // Exhaustive check of AVX2 alpha rounding formula vs `encode_px`.
        for a in 0..=u16::MAX {
            let a32 = u32::from(a);
            let got = (((a32 << 8) - a32 + 32768) >> 16) as u8;
            let want = if a == 0 {
                0
            } else {
                encode_px([0, 0, 0, a])[3]
            };
            assert_eq!(got, want, "alpha mismatch for {a}");
        }
        // `kx + ky == 18 > 16`: must not overflow or panic.
        let white = [255u8, 255, 255, 255].repeat(512 * 512);
        let one = resize(&white, 512, 512, 1, 1);
        assert_eq!(one, [255, 255, 255, 255]);
        // Direct scalar check for opaque white (`[u16::MAX; 4]`) on row start.
        assert_eq!(
            sample_linear_scalar(&[[u16::MAX; 4]; 2], 2, 1, 2, 1),
            [255, 255, 255, 255, 255, 255, 255, 255]
        );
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
