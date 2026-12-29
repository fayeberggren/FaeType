//! What [`four`](super) asks of a level, as NEON has it.
//!
//! A comparison sets every bit of a lane that it holds for, and none of another.

use std::arch::aarch64::*;
pub use std::arch::aarch64::{
    float32x4_t as F, int32x4_t as I, vaddq_f32 as add_f, vaddq_s32 as add, vandq_s32 as and,
    vcvtnq_s32_f32 as whole, vcvtq_f32_s32 as floats, vcvtq_s32_f32 as cut, vdivq_f32 as div,
    vdupq_n_f32 as all_f, vdupq_n_s32 as all, veorq_s32 as xor, vld1q_s32 as load,
    vmaxq_s32 as max, vminq_s32 as min, vmulq_f32 as mul_f, vmulq_s32 as mul, vorrq_s32 as or,
    vreinterpretq_f32_s32 as same, vreinterpretq_s32_f32 as bits_of, vrndmq_f32 as floor,
    vrndnq_f32 as near, vrndpq_f32 as ceil, vshlq_s32 as up_by, vsqrtq_f32 as sqrt,
    vst1q_s32 as store, vsubq_f32 as sub_f, vsubq_s32 as sub, vzip1q_s32 as zip_low,
    vzip2q_s32 as zip_high,
};

/// Precomputed byte shuffle indices for picking four lanes from two vectors.
pub type Perm = I;

/// Functions of a level, each safe where the CPU has it.
macro_rules! level {
    ($($(#[$doc:meta])* fn $name:ident$(<const $n:ident: i32>)?($($arg:ident: $type:ty),*) -> $out:ty $body:block)*) => { $(
        $(#[$doc])*
        ///
        /// # Safety
        ///
        /// The CPU has NEON, and what a pointer is to is there.
        #[inline(always)]
        pub unsafe fn $name$(<const $n: i32>)?($($arg: $type),*) -> $out {
            // SAFETY: the caller's.
            unsafe { $body }
        }
    )* };
}

/// Functions of two vectors as those of other lanes, whose bits they hold.
macro_rules! of_lanes {
    ($as:ident $from:ident: $($name:ident $f:ident;)*) => {
        level! { $(
            #[doc = concat!("As `", stringify!($f), "`.")]
            fn $name(a: I, b: I) -> I { $from($f($as(a), $as(b))) }
        )* }
    };
}
of_lanes! { vreinterpretq_u32_s32 vreinterpretq_s32_u32:
    min_places vminq_u32;
}
of_lanes! { vreinterpretq_s16_s32 vreinterpretq_s32_s16:
    add16 vaddq_s16;
    sub16 vsubq_s16;
    min16 vminq_s16;
    // The products of 16-bit numbers divided by 2¹⁵, rounded.
    share16 vqrdmulhq_s16;
    both vtrn1q_s16;
}
of_lanes! { vreinterpretq_u16_s32 vreinterpretq_s32_u16:
    max16 vmaxq_u16;
}
of_lanes! { vreinterpretq_u8_s32 vreinterpretq_s32_u8:
    add8 vqaddq_u8;
    max8 vmaxq_u8;
}

level! {
    fn above(a: I, b: I) -> I { vreinterpretq_s32_u32(vcgtq_s32(a, b)) }
    fn equal(a: I, b: I) -> I { vreinterpretq_s32_u32(vceqq_s32(a, b)) }
    fn less(a: F, b: F) -> F { vreinterpretq_f32_u32(vcltq_f32(a, b)) }
    fn at_most(a: F, b: F) -> F { vreinterpretq_f32_u32(vcleq_f32(a, b)) }
    fn equal_f(a: F, b: F) -> F { vreinterpretq_f32_u32(vceqq_f32(a, b)) }
    // The second where either is no number.
    fn min_f(a: F, b: F) -> F { vbslq_f32(vcltq_f32(a, b), a, b) }
    fn max_f(a: F, b: F) -> F { vbslq_f32(vcgtq_f32(a, b), a, b) }
    fn and_f(a: F, b: F) -> F { same(and(bits_of(a), bits_of(b))) }
    fn or_f(a: F, b: F) -> F { same(or(bits_of(a), bits_of(b))) }
    fn xor_f(a: F, b: F) -> F { same(xor(bits_of(a), bits_of(b))) }
    fn without_f(v: F, mask: F) -> F { same(without(bits_of(v), bits_of(mask))) }
    fn without(v: I, mask: I) -> I { vbicq_s32(v, mask) }
    /// The second where a mask holds.
    fn choose(a: I, b: I, mask: I) -> I { vbslq_s32(vreinterpretq_u32_s32(mask), b, a) }
    fn up<const N: i32>(v: I) -> I { vshlq_s32(v, vdupq_n_s32(N)) }
    fn down<const N: i32>(v: I) -> I { vshlq_s32(v, vdupq_n_s32(-N)) }
    /// The lanes below 0, the first lane's bit lowest.
    fn signs(v: I) -> u32 {
        let places = vld1q_s32([0, 1, 2, 3].as_ptr());
        vaddvq_u32(vshlq_u32(vshrq_n_u32::<31>(vreinterpretq_u32_s32(v)), places))
    }
    /// The lanes of the first but its first, and then the first of the second.
    fn then(a: I, b: I) -> I { vextq_s32::<1>(a, b) }
    /// The last lane of the first, and then the lanes of the second but its last.
    fn prev(a: I, b: I) -> I { vextq_s32::<3>(a, b) }
    /// Deinterleaves two `[x0, y0, x1, y1]` vectors into `[x, y]`.
    fn deinterleave(a: F, b: F) -> [F; 2] { [vuzp1q_f32(a, b), vuzp2q_f32(a, b)] }
    /// Zero-extends eight bytes into two vectors of four `i32`.
    fn first(from: *const u8) -> [I; 2] {
        let u16s = vmovl_u8(vld1_u8(from));
        [
            vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(u16s))),
            vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(u16s))),
        ]
    }
    /// Precomputes byte shuffle indices for picking four lanes from eight.
    fn perm(lanes: I) -> Perm {
        let bytes = vmulq_n_s32(lanes, 0x0404_0404);
        vaddq_s32(bytes, vdupq_n_s32(0x0302_0100))
    }
    /// Picks four lanes from eight using precomputed shuffle indices.
    fn pick_with(of: [I; 2], perm: Perm) -> I {
        let of = uint8x16x2_t(vreinterpretq_u8_s32(of[0]), vreinterpretq_u8_s32(of[1]));
        vreinterpretq_s32_u8(vqtbl2q_u8(of, vreinterpretq_u8_s32(perm)))
    }
    /// In each lane that of eight which `lanes` names.
    fn pick(of: [I; 2], lanes: I) -> I {
        pick_with(of, perm(lanes))
    }
    /// Four rows as columns.
    fn turned(rows: [F; 4]) -> [F; 4] {
        let [a, b, c, d] = rows;
        let two = |v: F| vreinterpretq_f64_f32(v);
        let four = |v: float64x2_t| vreinterpretq_f32_f64(v);
        let (even, odd) = (
            [two(vtrn1q_f32(a, b)), two(vtrn1q_f32(c, d))],
            [two(vtrn2q_f32(a, b)), two(vtrn2q_f32(c, d))],
        );
        [
            four(vzip1q_f64(even[0], even[1])),
            four(vzip1q_f64(odd[0], odd[1])),
            four(vzip2q_f64(even[0], even[1])),
            four(vzip2q_f64(odd[0], odd[1])),
        ]
    }
    fn all16(value: i16) -> I { vreinterpretq_s32_s16(vdupq_n_s16(value)) }
    fn abs16(v: I) -> I { vreinterpretq_s32_s16(vabsq_s16(vreinterpretq_s16_s32(v))) }
    /// Adds two 16-bit numbers packed in `both` to those at `to`.
    fn add_two(to: *mut i16, both: i32) -> () {
        let [a, b]: [i16; 2] = std::mem::transmute(both);
        *to = (*to).wrapping_add(a);
        *to.add(1) = (*to.add(1)).wrapping_add(b);
    }
    /// Shifts eight 16-bit lanes up by one lane, zero-filling lane 0.
    fn shl16_1(v: I) -> I {
        vreinterpretq_s32_s16(vextq_s16::<7>(vdupq_n_s16(0), vreinterpretq_s16_s32(v)))
    }
    /// Extracts the last 16-bit lane.
    fn extract_last16(v: I) -> i16 { vgetq_lane_s16::<7>(vreinterpretq_s16_s32(v)) }
    /// Adds four 16-bit numbers to those at `to`.
    fn add_four(to: *mut i16, changes: *const i16) -> () {
        vst1_s16(to, vadd_s16(vld1_s16(to), vld1_s16(changes)));
    }
    /// Whether no bit is set.
    fn is_zero(v: I) -> bool { vmaxvq_u32(vreinterpretq_u32_s32(v)) == 0 }
    /// The sums of 16-bit numbers from the first to each.
    fn sums16(v: I) -> I {
        let (zero, v) = (vdupq_n_s16(0), vreinterpretq_s16_s32(v));
        let v = vaddq_s16(v, vextq_s16::<7>(zero, v));
        let v = vaddq_s16(v, vextq_s16::<6>(zero, v));
        vreinterpretq_s32_s16(vaddq_s16(v, vextq_s16::<4>(zero, v)))
    }
    /// The last 16-bit number in every lane.
    fn last16(v: I) -> I {
        vreinterpretq_s32_s16(vdupq_laneq_s16::<7>(vreinterpretq_s16_s32(v)))
    }
    /// The last byte in every lane.
    fn last8(v: I) -> I { vreinterpretq_s32_u8(vdupq_laneq_u8::<15>(vreinterpretq_u8_s32(v))) }
    /// Eight numbers in 16 bits, those that these don't hold at their ends.
    fn pack32(a: I, b: I) -> I {
        vreinterpretq_s32_s16(vqmovn_high_s32(vqmovn_s32(a), b))
    }
    /// Sixteen 16-bit numbers as bytes, those that no byte holds at their ends.
    fn pack16(a: I, b: I) -> I {
        let first = vqmovun_s16(vreinterpretq_s16_s32(a));
        vreinterpretq_s32_u8(vqmovun_high_s16(first, vreinterpretq_s16_s32(b)))
    }
    /// The greatest of eight numbers from 0 to 65.535.
    fn most16(v: I) -> u16 { vmaxvq_u16(vreinterpretq_u16_s32(v)) }
    /// A bit for each byte that isn't 255.
    fn below_255(v: I) -> u32 {
        let v = vreinterpretq_u8_s32(v);
        if vminvq_u8(v) == 255 {
            return 0;
        }
        let bits = vreinterpretq_u8_u64(vdupq_n_u64(0x8040_2010_0804_0201));
        let some = vbicq_u8(bits, vceqq_u8(v, vdupq_n_u8(255)));
        let some = vpaddq_u8(some, some);
        let some = vpaddq_u8(some, some);
        vgetq_lane_u16::<0>(vreinterpretq_u16_u8(vpaddq_u8(some, some))).into()
    }
}
