//! The helpers' forms for x86-64: SSE2, SSE4.2, and AVX2.

use std::arch::x86_64::*;

#[cfg(any(test, target_feature = "sse4.2"))]
use super::glyf;

/// Rounds two `f64` coordinates (each within `±2³⁰`) to nearest `i32` (ties
/// to even) and packs `[x, y]` into one `u64` (`x` in low 32 bits, `y` in high
/// 32 bits) via SSE2 `cvtpd2dq` + `movq`. O(1).
#[cfg(target_feature = "sse2")]
#[inline(always)]
pub(super) fn round_pack_f64x2_sse2(p: [f64; 2]) -> u64 {
    // SAFETY: SSE2 is statically enabled by `cfg(target_feature = "sse2")`,
    // and `p` holds two contiguous `f64` values.
    unsafe {
        let v = _mm_loadu_pd(p.as_ptr());
        _mm_cvtsi128_si64(_mm_cvtpd_epi32(v)) as u64
    }
}

/// The numbers of 8 one-byte CFF operands (`32..=246` -> `-107..=107`) as
/// signed bytes, and the count (`0..=8`) before the first byte that is
/// none. O(1).
#[cfg(any(test, target_feature = "sse4.2"))]
#[inline]
#[target_feature(enable = "sse4.2")]
fn cff_numbers(src: &[u8; 8]) -> (__m128i, usize) {
    // SAFETY: `src` holds 8 readable bytes.
    let bytes = unsafe { _mm_loadl_epi64(src.as_ptr().cast()) };
    // Moved up by 96, operands are the signed bytes below 87, and the zeros
    // above the 8 bytes are not, which ends the run there.
    let moved = _mm_add_epi8(bytes, _mm_set1_epi8(96));
    let operands = _mm_movemask_epi8(_mm_cmpgt_epi8(_mm_set1_epi8(87), moved));
    // Moved down by 139, which is up by 117.
    let numbers = _mm_add_epi8(bytes, _mm_set1_epi8(117));
    (numbers, (!operands).trailing_zeros() as usize)
}

/// Decodes up to 8 consecutive one-byte CFF/CFF2 integers (`32..=246` ->
/// `-107..=107`) from `src` into `dst`, 8 at once, returning the count
/// (`0..=8`) before the first non-1-byte byte. Writes all 8 lanes of `dst`.
/// O(1).
#[cfg(any(test, target_feature = "avx2"))]
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn cff_decode_1b_8_avx2(src: &[u8; 8], dst: &mut [f32; 8]) -> usize {
    let (numbers, count) = cff_numbers(src);
    let values = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(numbers));
    // SAFETY: `dst` holds 8 writable `f32`s.
    unsafe { _mm256_storeu_ps(dst.as_mut_ptr(), values) };
    count
}

/// [`cff_decode_1b_8_avx2`], 4 numbers at once. O(1).
#[cfg(any(test, all(target_feature = "sse4.2", not(target_feature = "avx2"))))]
#[inline]
#[target_feature(enable = "sse4.2")]
pub(super) fn cff_decode_1b_8_sse42(src: &[u8; 8], dst: &mut [f32; 8]) -> usize {
    let (numbers, count) = cff_numbers(src);
    let low = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(numbers));
    let high = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128::<4>(numbers)));
    // SAFETY: `dst` holds 8 writable `f32`s.
    unsafe {
        _mm_storeu_ps(dst.as_mut_ptr(), low);
        _mm_storeu_ps(dst.as_mut_ptr().add(4), high);
    }
    count
}

/// The 16 bytes of `bytes` at `at`, 0 past its end. O(1).
#[cfg(any(test, target_feature = "sse4.2"))]
#[inline]
#[target_feature(enable = "sse4.2")]
fn window(bytes: &[u8], at: u32) -> __m128i {
    match bytes.get(at as usize..at as usize + 16) {
        // SAFETY: the slice holds the 16 bytes read.
        Some(window) => unsafe { _mm_loadu_si128(window.as_ptr().cast()) },
        None => table(&crate::tables::padded(bytes, at as usize)),
    }
}

/// `bytes` as a vector. O(1).
#[cfg(any(test, target_feature = "sse4.2"))]
#[inline]
#[target_feature(enable = "sse4.2")]
fn table(bytes: &[u8; 16]) -> __m128i {
    // SAFETY: the array holds the 16 bytes read.
    unsafe { _mm_loadu_si128(bytes.as_ptr().cast()) }
}

/// [`super::glyf_points`] with AVX2: a step decodes 8 points, both axes at
/// once. O(f) for f flags.
#[cfg(any(test, target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
pub(super) fn glyf_points_avx2(
    flags: &[u8],
    bytes: &[u8],
    at: u32,
    start: i32,
    points: &mut [[f32; 2]],
) -> (u32, u32) {
    let look_up = |by_kind: &[u8; 16], kinds: __m256i| {
        _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(table(by_kind)), kinds)
    };
    let kind = _mm256_set1_epi8(glyf::KIND as i8);
    // The x deltas' sizes, added up into 4 lanes.
    let mut sizes = _mm256_setzero_si256();
    for flags in flags.chunks_exact(32) {
        // SAFETY: the chunk holds the 32 bytes read.
        let flags = unsafe { _mm256_loadu_si256(flags.as_ptr().cast()) };
        let kinds = _mm256_and_si256(_mm256_srli_epi16::<1>(flags), kind);
        let size = _mm256_sad_epu8(look_up(&glyf::SIZES, kinds), _mm256_setzero_si256());
        sizes = _mm256_add_epi64(sizes, size);
    }
    let sizes = _mm_add_epi64(
        _mm256_castsi256_si128(sizes),
        _mm256_extracti128_si256::<1>(sizes),
    );
    let x_size = _mm_cvtsi128_si32(_mm_add_epi64(sizes, _mm_unpackhi_epi64(sizes, sizes)));
    let (mut x, mut y) = (at, at + x_size as u32);
    // The x and y sums, in each pair of 32-bit lanes.
    let mut sums = _mm256_set1_epi64x(i64::from(start as u32));
    let mut largest = _mm256_setzero_si256();
    for (flags, points) in flags.chunks_exact(8).zip(points.chunks_exact_mut(8)) {
        // The low half holds what concerns x, and the high half y.
        let flags = i64::from_le_bytes(flags.try_into().expect("8 flags"));
        let shifts = _mm256_setr_epi64x(1, 1, 2, 2);
        let kinds = _mm256_and_si256(_mm256_srlv_epi64(_mm256_set1_epi64x(flags), shifts), kind);
        // Where each delta ends: the sum of the sizes up to its own.
        let ends = look_up(&glyf::SIZES, kinds);
        let ends = _mm256_add_epi8(ends, _mm256_slli_epi64::<8>(ends));
        let ends = _mm256_add_epi8(ends, _mm256_slli_epi64::<16>(ends));
        let ends = _mm256_add_epi8(ends, _mm256_slli_epi64::<32>(ends));
        let low = _mm256_add_epi8(ends, look_up(&glyf::LOW, kinds));
        let high = _mm256_add_epi8(ends, look_up(&glyf::HIGH, kinds));
        let stream = _mm256_set_m128i(window(bytes, y), window(bytes, x));
        let deltas = _mm256_shuffle_epi8(stream, _mm256_unpacklo_epi8(low, high));
        let signs = look_up(&glyf::SIGNS, kinds);
        let deltas = _mm256_sign_epi16(deltas, _mm256_unpacklo_epi8(signs, signs));
        let (dx, dy) = (
            _mm256_castsi256_si128(deltas),
            _mm256_extracti128_si256::<1>(deltas),
        );
        let halves = [_mm_unpacklo_epi16(dx, dy), _mm_unpackhi_epi16(dx, dy)];
        for (deltas, points) in halves.into_iter().zip(points.chunks_exact_mut(4)) {
            // Each point's sums within its pair, the first pair's last ones
            // added to the second, then those before.
            let deltas = _mm256_cvtepi16_epi32(deltas);
            let pairs = _mm256_add_epi32(deltas, _mm256_slli_si256::<8>(deltas));
            let last = _mm256_shuffle_epi32::<0b11_10_11_10>(pairs);
            let first = _mm256_permute2x128_si256::<0x08>(last, last);
            let coordinates = _mm256_add_epi32(_mm256_add_epi32(pairs, first), sums);
            sums = _mm256_permute4x64_epi64::<0b11_11_11_11>(coordinates);
            largest = _mm256_max_epu32(largest, _mm256_abs_epi32(coordinates));
            // SAFETY: the chunk holds the 4 points written.
            unsafe {
                _mm256_storeu_ps(points.as_mut_ptr().cast(), _mm256_cvtepi32_ps(coordinates));
            }
        }
        x += (_mm_cvtsi128_si64(_mm256_castsi256_si128(ends)) as u64 >> 56) as u32;
        y += _mm_extract_epi8::<7>(_mm256_extracti128_si256::<1>(ends)) as u32;
    }
    let largest = _mm_max_epu32(
        _mm256_castsi256_si128(largest),
        _mm256_extracti128_si256::<1>(largest),
    );
    (y, largest_lane(largest))
}

/// The largest of 4 unsigned lanes. O(1).
#[cfg(any(test, target_feature = "sse4.2"))]
#[inline]
#[target_feature(enable = "sse4.2")]
fn largest_lane(lanes: __m128i) -> u32 {
    let lanes = _mm_max_epu32(lanes, _mm_srli_si128::<8>(lanes));
    let lanes = _mm_max_epu32(lanes, _mm_srli_si128::<4>(lanes));
    _mm_cvtsi128_si32(lanes) as u32
}

/// The deltas of 8 points on the axis whose bits their flags, shifted
/// right, hold in those of [`glyf::KIND`], from the 16 bytes of `window`,
/// and the bytes they take. O(1).
#[cfg(any(test, all(target_feature = "sse4.2", not(target_feature = "avx2"))))]
#[inline]
#[target_feature(enable = "sse4.2")]
fn glyf_deltas(flags: __m128i, window: __m128i) -> (__m128i, u32) {
    let kinds = _mm_and_si128(flags, _mm_set1_epi8(glyf::KIND as i8));
    let look_up = |by_kind: &[u8; 16]| _mm_shuffle_epi8(table(by_kind), kinds);
    // Where each delta ends: the sum of the sizes up to its own.
    let sizes = _mm_cvtsi128_si64(look_up(&glyf::SIZES)) as u64;
    let ends = sizes.wrapping_mul(0x0101_0101_0101_0101);
    let end = _mm_cvtsi64_si128(ends as i64);
    let low = _mm_add_epi8(end, look_up(&glyf::LOW));
    let high = _mm_add_epi8(end, look_up(&glyf::HIGH));
    let deltas = _mm_shuffle_epi8(window, _mm_unpacklo_epi8(low, high));
    let signs = look_up(&glyf::SIGNS);
    let deltas = _mm_sign_epi16(deltas, _mm_unpacklo_epi8(signs, signs));
    (deltas, (ends >> 56) as u32)
}

/// [`super::glyf_points`] with SSE4.2: a step decodes 8 points, one axis
/// after the other. O(f) for f flags.
#[cfg(any(test, all(target_feature = "sse4.2", not(target_feature = "avx2"))))]
#[target_feature(enable = "sse4.2")]
pub(super) fn glyf_points_sse42(
    flags: &[u8],
    bytes: &[u8],
    at: u32,
    start: i32,
    points: &mut [[f32; 2]],
) -> (u32, u32) {
    // The x deltas' sizes, added up into 2 lanes.
    let mut sizes = _mm_setzero_si128();
    for flags in flags.chunks_exact(16) {
        // SAFETY: the chunk holds the 16 bytes read.
        let flags = unsafe { _mm_loadu_si128(flags.as_ptr().cast()) };
        let kinds = _mm_and_si128(_mm_srli_epi16::<1>(flags), _mm_set1_epi8(glyf::KIND as i8));
        let size = _mm_shuffle_epi8(table(&glyf::SIZES), kinds);
        sizes = _mm_add_epi64(sizes, _mm_sad_epu8(size, _mm_setzero_si128()));
    }
    let x_size = _mm_cvtsi128_si32(_mm_add_epi64(sizes, _mm_unpackhi_epi64(sizes, sizes)));
    let (mut x, mut y) = (at, at + x_size as u32);
    // The x and y sums, in each pair of 32-bit lanes.
    let mut sums = _mm_set1_epi64x(i64::from(start as u32));
    let mut largest = _mm_setzero_si128();
    for (flags, points) in flags.chunks_exact(8).zip(points.chunks_exact_mut(8)) {
        let flags = i64::from_le_bytes(flags.try_into().expect("8 flags"));
        let flags = _mm_cvtsi64_si128(flags);
        let (dx, x_size) = glyf_deltas(_mm_srli_epi16::<1>(flags), window(bytes, x));
        let (dy, y_size) = glyf_deltas(_mm_srli_epi16::<2>(flags), window(bytes, y));
        x += x_size;
        y += y_size;
        let (low, high) = (_mm_unpacklo_epi16(dx, dy), _mm_unpackhi_epi16(dx, dy));
        let pairs = [
            _mm_cvtepi16_epi32(low),
            _mm_cvtepi16_epi32(_mm_srli_si128::<8>(low)),
            _mm_cvtepi16_epi32(high),
            _mm_cvtepi16_epi32(_mm_srli_si128::<8>(high)),
        ];
        for (deltas, points) in pairs.into_iter().zip(points.chunks_exact_mut(2)) {
            let coordinates =
                _mm_add_epi32(_mm_add_epi32(sums, deltas), _mm_slli_si128::<8>(deltas));
            sums = _mm_shuffle_epi32::<0b11_10_11_10>(coordinates);
            largest = _mm_max_epu32(largest, _mm_abs_epi32(coordinates));
            // SAFETY: the chunk holds the 2 points written.
            unsafe {
                _mm_storeu_ps(points.as_mut_ptr().cast(), _mm_cvtepi32_ps(coordinates));
            }
        }
    }
    (y, largest_lane(largest))
}
