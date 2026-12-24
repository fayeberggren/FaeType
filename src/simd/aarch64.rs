//! The helpers' forms for AArch64, in NEON.

use std::arch::aarch64::*;

use super::glyf;

/// Rounds two `f64` coordinates (each within `±2³⁰`) to nearest `i32` (ties
/// to even) and packs `[x, y]` into one `u64` (`x` in low 32 bits, `y` in high
/// 32 bits) via NEON `fcvtns` + `xtn`. O(1).
#[inline(always)]
pub(super) fn round_pack_f64x2_neon(p: [f64; 2]) -> u64 {
    // SAFETY: NEON is statically enabled for this module (`cfg(target_feature = "neon")`),
    // and `p` holds two contiguous `f64` values.
    unsafe {
        let v = vld1q_f64(p.as_ptr());
        let i64s = vcvtnq_s64_f64(v);
        vget_lane_u64::<0>(vreinterpret_u64_s32(vmovn_s64(i64s)))
    }
}

/// Decodes up to 8 consecutive one-byte CFF/CFF2 integers (`32..=246` ->
/// `-107..=107`) from `src` into `dst` in one NEON step, returning the count
/// (`0..=8`) before the first non-1-byte byte. Writes all 8 lanes of `dst`.
/// O(1).
#[inline(always)]
pub(super) fn cff_decode_1b_8_neon(src: &[u8; 8], dst: &mut [f32; 8]) -> usize {
    // SAFETY: NEON is statically enabled for this module (`cfg(target_feature = "neon")`);
    // `src` holds 8 readable bytes and `dst` holds 8 writable `f32`s.
    unsafe {
        let bytes = vld1_u8(src.as_ptr());
        let bad = vcge_u8(vsub_u8(bytes, vdup_n_u8(32)), vdup_n_u8(215));
        let mask = vget_lane_u64::<0>(vreinterpret_u64_u8(bad));
        let u16s = vmovl_u8(bytes);
        let v139 = vdupq_n_s32(139);
        let lo = vsubq_s32(vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(u16s))), v139);
        let hi = vsubq_s32(vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(u16s))), v139);
        vst1q_f32(dst.as_mut_ptr(), vcvtq_f32_s32(lo));
        vst1q_f32(dst.as_mut_ptr().add(4), vcvtq_f32_s32(hi));
        (mask.trailing_zeros() >> 3) as usize
    }
}

/// `bytes` as a vector. O(1).
#[inline]
#[target_feature(enable = "neon")]
fn table(bytes: &[u8; 16]) -> uint8x16_t {
    // SAFETY: the array holds the 16 bytes read.
    unsafe { vld1q_u8(bytes.as_ptr()) }
}

/// The deltas of 8 points on the axis whose bits their flags, shifted
/// right, hold in those of [`glyf::KIND`], from the bytes of `bytes` at
/// `at`, and the bytes they take. O(1).
#[inline]
#[target_feature(enable = "neon")]
fn glyf_deltas(flags: uint8x8_t, bytes: &[u8], at: u32) -> (int16x8_t, u32) {
    let window = match bytes.get(at as usize..at as usize + 16) {
        // SAFETY: the slice holds the 16 bytes read.
        Some(window) => unsafe { vld1q_u8(window.as_ptr()) },
        None => table(&crate::tables::padded(bytes, at as usize)),
    };
    let kinds = vand_u8(flags, vdup_n_u8(glyf::KIND));
    let look_up = |by_kind: &[u8; 16]| vqtbl1_u8(table(by_kind), kinds);
    // Where each delta ends: the sum of the sizes up to its own.
    let sizes = vget_lane_u64::<0>(vreinterpret_u64_u8(look_up(&glyf::SIZES)));
    let ends = sizes.wrapping_mul(0x0101_0101_0101_0101);
    let end = vcreate_u8(ends);
    let low = vadd_u8(end, look_up(&glyf::LOW));
    let high = vadd_u8(end, look_up(&glyf::HIGH));
    let places = vcombine_u8(vzip1_u8(low, high), vzip2_u8(low, high));
    let deltas = vreinterpretq_s16_u8(vqtbl1q_u8(window, places));
    let signs = vmovl_s8(vreinterpret_s8_u8(look_up(&glyf::SIGNS)));
    (vmulq_s16(deltas, signs), (ends >> 56) as u32)
}

/// [`super::glyf_points`] in NEON: a step decodes 8 points, one axis after
/// the other. O(f) for f flags.
#[target_feature(enable = "neon")]
pub(super) fn glyf_points_neon(
    flags: &[u8],
    bytes: &[u8],
    at: u32,
    start: i32,
    points: &mut [[f32; 2]],
) -> (u32, u32) {
    let mut x_size = 0;
    for flags in flags.chunks_exact(16) {
        // SAFETY: the chunk holds the 16 bytes read.
        let flags = unsafe { vld1q_u8(flags.as_ptr()) };
        let kinds = vandq_u8(vshrq_n_u8::<1>(flags), vdupq_n_u8(glyf::KIND));
        x_size += u32::from(vaddlvq_u8(vqtbl1q_u8(table(&glyf::SIZES), kinds)));
    }
    let (mut x, mut y) = (at, at + x_size);
    // The sums of 4 deltas up to each, after the sum before them.
    let add_up = |deltas: int16x4_t, sum: int32x4_t| {
        let sums = vmovl_s16(deltas);
        let sums = vaddq_s32(sums, vextq_s32::<3>(vdupq_n_s32(0), sums));
        let sums = vaddq_s32(sums, vextq_s32::<2>(vdupq_n_s32(0), sums));
        vaddq_s32(sums, sum)
    };
    // The x sum and the y sum, each in every lane.
    let (mut sum_x, mut sum_y) = (vdupq_n_s32(start), vdupq_n_s32(0));
    let mut largest = vdupq_n_u32(0);
    for (flags, points) in flags.chunks_exact(8).zip(points.chunks_exact_mut(8)) {
        // SAFETY: the chunk holds the 8 bytes read.
        let flags = unsafe { vld1_u8(flags.as_ptr()) };
        let (dx, x_size) = glyf_deltas(vshr_n_u8::<1>(flags), bytes, x);
        let (dy, y_size) = glyf_deltas(vshr_n_u8::<2>(flags), bytes, y);
        x += x_size;
        y += y_size;
        let halves = [
            (vget_low_s16(dx), vget_low_s16(dy)),
            (vget_high_s16(dx), vget_high_s16(dy)),
        ];
        for ((dx, dy), points) in halves.into_iter().zip(points.chunks_exact_mut(4)) {
            let (xs, ys) = (add_up(dx, sum_x), add_up(dy, sum_y));
            (sum_x, sum_y) = (vdupq_laneq_s32::<3>(xs), vdupq_laneq_s32::<3>(ys));
            for sums in [xs, ys] {
                largest = vmaxq_u32(largest, vreinterpretq_u32_s32(vabsq_s32(sums)));
            }
            let coordinates = float32x4x2_t(vcvtq_f32_s32(xs), vcvtq_f32_s32(ys));
            // SAFETY: the chunk holds the 4 points written.
            unsafe { vst2q_f32(points.as_mut_ptr().cast(), coordinates) };
        }
    }
    (y, vmaxvq_u32(largest))
}
