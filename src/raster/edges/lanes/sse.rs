//! What [`four`](super) asks of a level, as SSE4.2 has it.
//!
//! A comparison sets every bit of a lane that it holds for, and none of another.

use std::arch::x86_64::*;
pub use std::arch::x86_64::{
    __m128 as F, __m128i as I, _mm_abs_epi16 as abs16, _mm_add_epi16 as add16,
    _mm_add_epi32 as add, _mm_add_ps as add_f, _mm_adds_epu8 as add8, _mm_and_ps as and_f,
    _mm_and_si128 as and, _mm_castps_si128 as bits_of, _mm_castsi128_ps as same,
    _mm_ceil_ps as ceil, _mm_cmpeq_epi32 as equal, _mm_cmpeq_ps as equal_f,
    _mm_cmpgt_epi32 as above, _mm_cmple_ps as at_most, _mm_cmplt_ps as less,
    _mm_cvtepi32_ps as floats, _mm_cvtps_epi32 as whole, _mm_cvttps_epi32 as cut,
    _mm_div_ps as div, _mm_floor_ps as floor, _mm_max_epi32 as max, _mm_max_epu8 as max8,
    _mm_max_epu16 as max16, _mm_max_ps as max_f, _mm_min_epi16 as min16, _mm_min_epi32 as min,
    _mm_min_epu32 as min_places, _mm_min_ps as min_f, _mm_mul_ps as mul_f, _mm_mullo_epi32 as mul,
    _mm_or_ps as or_f, _mm_or_si128 as or, _mm_packs_epi32 as pack32, _mm_packus_epi16 as pack16,
    _mm_set1_epi16 as all16, _mm_set1_epi32 as all, _mm_set1_ps as all_f, _mm_sqrt_ps as sqrt,
    _mm_sub_epi16 as sub16, _mm_sub_epi32 as sub, _mm_sub_ps as sub_f,
    _mm_unpackhi_epi32 as zip_high, _mm_unpacklo_epi32 as zip_low, _mm_xor_ps as xor_f,
    _mm_xor_si128 as xor,
};

/// Precomputed byte shuffle masks for picking four lanes from two vectors.
pub type Perm = [I; 2];

/// Functions of a level, each safe where the CPU has it.
macro_rules! level {
    ($($(#[$doc:meta])* fn $name:ident$(<const $n:ident: i32>)?($($arg:ident: $type:ty),*) -> $out:ty $body:block)*) => { $(
        $(#[$doc])*
        ///
        /// # Safety
        ///
        /// The CPU has SSE4.2, and what a pointer is to is there.
        #[inline(always)]
        pub unsafe fn $name$(<const $n: i32>)?($($arg: $type),*) -> $out {
            // SAFETY: the caller's.
            unsafe { $body }
        }
    )* };
}

level! {
    fn load(from: *const i32) -> I { _mm_loadu_si128(from.cast()) }
    fn store(to: *mut i32, v: I) -> () { _mm_storeu_si128(to.cast(), v) }
    fn near(v: F) -> F { _mm_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(v) }
    fn without_f(v: F, mask: F) -> F { _mm_andnot_ps(mask, v) }
    fn without(v: I, mask: I) -> I { _mm_andnot_si128(mask, v) }
    /// The second where a mask holds.
    fn choose(a: I, b: I, mask: I) -> I { _mm_blendv_epi8(a, b, mask) }
    fn up<const N: i32>(v: I) -> I { _mm_slli_epi32::<N>(v) }
    fn down<const N: i32>(v: I) -> I { _mm_srai_epi32::<N>(v) }
    /// Times 2 to the power of `by`, from 0 to 31.
    fn up_by(v: I, by: I) -> I {
        // That power as a float; 2³¹, which no whole number holds, becomes the one
        // that has its bits.
        let power = _mm_add_epi32(_mm_slli_epi32::<23>(by), _mm_set1_epi32(127 << 23));
        _mm_mullo_epi32(v, _mm_cvttps_epi32(_mm_castsi128_ps(power)))
    }
    /// The lanes below 0, the first lane's bit lowest.
    fn signs(v: I) -> u32 { _mm_movemask_ps(_mm_castsi128_ps(v)) as u32 }
    /// The lanes of the first but its first, and then the first of the second.
    fn then(a: I, b: I) -> I { _mm_alignr_epi8::<4>(b, a) }
    /// The last lane of the first, and then the lanes of the second but its last.
    fn prev(a: I, b: I) -> I { _mm_alignr_epi8::<12>(b, a) }
    /// Deinterleaves two `[x0, y0, x1, y1]` vectors into `[x, y]`.
    fn deinterleave(a: F, b: F) -> [F; 2] {
        [_mm_shuffle_ps::<0x88>(a, b), _mm_shuffle_ps::<0xDD>(a, b)]
    }
    /// Zero-extends eight bytes into two vectors of four `i32`.
    fn first(from: *const u8) -> [I; 2] {
        let raw = _mm_loadl_epi64(from.cast());
        [_mm_cvtepu8_epi32(raw), _mm_cvtepu8_epi32(_mm_srli_si128::<4>(raw))]
    }
    /// Precomputes byte shuffle masks for picking four lanes from eight.
    fn perm(lanes: I) -> Perm {
        let bytes = _mm_mullo_epi32(lanes, _mm_set1_epi32(0x0404_0404));
        let bytes = _mm_add_epi32(bytes, _mm_set1_epi32(0x0302_0100));
        [
            _mm_adds_epu8(bytes, _mm_set1_epi8(0x70)),
            _mm_sub_epi8(bytes, _mm_set1_epi8(16)),
        ]
    }
    /// Picks four lanes from eight using precomputed shuffle masks.
    fn pick_with(of: [I; 2], perm: Perm) -> I {
        _mm_or_si128(_mm_shuffle_epi8(of[0], perm[0]), _mm_shuffle_epi8(of[1], perm[1]))
    }
    /// In each lane that of eight which `lanes` names.
    fn pick(of: [I; 2], lanes: I) -> I {
        pick_with(of, perm(lanes))
    }
    /// Four rows as columns.
    fn turned(rows: [F; 4]) -> [F; 4] {
        let [a, b, c, d] = rows;
        let low = [_mm_unpacklo_ps(a, b), _mm_unpacklo_ps(c, d)];
        let high = [_mm_unpackhi_ps(a, b), _mm_unpackhi_ps(c, d)];
        [
            _mm_movelh_ps(low[0], low[1]),
            _mm_movehl_ps(low[1], low[0]),
            _mm_movelh_ps(high[0], high[1]),
            _mm_movehl_ps(high[1], high[0]),
        ]
    }
    /// The lower half of each lane of the first, and that of the second above it.
    fn both(a: I, b: I) -> I { _mm_blend_epi16::<0b1010_1010>(a, _mm_slli_epi32::<16>(b)) }
    /// Adds two 16-bit numbers packed in `both` to those at `to`.
    fn add_two(to: *mut i16, both: i32) -> () {
        let sum = _mm_add_epi16(_mm_loadu_si32(to.cast()), _mm_cvtsi32_si128(both));
        _mm_storeu_si32(to.cast(), sum);
    }
    /// Shifts eight 16-bit lanes up by one lane, zero-filling lane 0.
    fn shl16_1(v: I) -> I { _mm_slli_si128::<2>(v) }
    /// Extracts the last 16-bit lane.
    fn extract_last16(v: I) -> i16 { _mm_extract_epi16::<7>(v) as i16 }
    /// Adds four 16-bit numbers to those at `to`.
    fn add_four(to: *mut i16, changes: *const i16) -> () {
        let sum = _mm_add_epi16(_mm_loadl_epi64(to.cast()), _mm_loadl_epi64(changes.cast()));
        _mm_storel_epi64(to.cast(), sum);
    }
    /// Whether no bit is set.
    fn is_zero(v: I) -> bool { _mm_testz_si128(v, v) != 0 }
    /// The sums of 16-bit numbers from the first to each.
    fn sums16(v: I) -> I {
        let v = _mm_add_epi16(v, _mm_slli_si128::<2>(v));
        let v = _mm_add_epi16(v, _mm_slli_si128::<4>(v));
        _mm_add_epi16(v, _mm_slli_si128::<8>(v))
    }
    /// The last 16-bit number in every lane.
    fn last16(v: I) -> I { _mm_shuffle_epi8(v, _mm_set1_epi16(0x0f0e)) }
    /// The last byte in every lane.
    fn last8(v: I) -> I { _mm_shuffle_epi8(v, _mm_set1_epi8(15)) }
    /// The products of 16-bit numbers divided by 2¹⁵, rounded.
    fn share16(a: I, b: I) -> I { _mm_mulhrs_epi16(a, b) }
    /// The greatest of eight numbers from 0 to 65.535.
    fn most16(v: I) -> u16 {
        // The least of them is that of all but their bits.
        let rest = _mm_xor_si128(v, _mm_set1_epi16(-1));
        !_mm_cvtsi128_si32(_mm_minpos_epu16(rest)) as u16
    }
    /// A bit for each byte that isn't 255.
    fn below_255(v: I) -> u32 {
        !_mm_movemask_epi8(_mm_cmpeq_epi8(v, _mm_set1_epi8(-1))) as u32 & 0xffff
    }
}
