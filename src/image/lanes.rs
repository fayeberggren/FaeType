//! Sixteen bytes worked on side by side, [`Lanes`]: in SSE2, which every x86-64
//! CPU has, in NEON, or as an array; and twice as many, [`Wide`], in AVX2 where
//! the CPU has it.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
use crate::simd::{Kernel, Level};

#[cfg(not(any(
    target_arch = "x86_64",
    all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    )
)))]
pub use array::Lanes;
#[cfg(any(
    target_arch = "x86_64",
    all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    )
))]
pub use vector::Lanes;

/// The operations that take two values, each by its function of `$vector`: the
/// first ones byte by byte, `times` the low bits of the products of halves,
/// `high` the high ones, of signed halves, `dot` for each word the sum of the
/// products of its two signed halves, `add_halves`, `add_words`, and `less_words`
/// half by half or word by word, wrapping, `to_halves` the signed words of both
/// as the nearest signed halves, and `to_bytes` the signed halves of both as the
/// nearest bytes. O(1).
macro_rules! pairwise {
    ($vector:ty, $($name:ident = $function:path,)*) => {
        /// Sixteen bytes, eight halves of the first to the last two, or four
        /// words of the first to the last four.
        #[derive(Clone, Copy)]
        pub struct Lanes($vector);

        impl Lanes {
            $(
                #[inline(always)]
                pub fn $name(self, other: Lanes) -> Lanes {
                    // SAFETY: the module is only built for CPUs that have the
                    // instruction, or the function is a safe one.
                    #[allow(unused_unsafe)]
                    Lanes(unsafe { $function(self.0, other.0) })
                }
            )*
        }
    };
}

#[cfg(target_arch = "x86_64")]
mod vector {
    use std::arch::x86_64::*;

    pairwise! {
        __m128i,
        and = _mm_and_si128,
        or = _mm_or_si128,
        add = _mm_add_epi8,
        less = _mm_subs_epu8,
        min = _mm_min_epu8,
        max = _mm_max_epu8,
        equals = _mm_cmpeq_epi8,
        times = _mm_mullo_epi16,
        high = _mm_mulhi_epi16,
        dot = _mm_madd_epi16,
        add_halves = _mm_add_epi16,
        add_words = _mm_add_epi32,
        less_words = _mm_sub_epi32,
        to_halves = _mm_packs_epi32,
        to_bytes = _mm_packus_epi16,
    }

    impl Lanes {
        #[inline(always)]
        pub fn of(words: [u32; 4]) -> Lanes {
            // SAFETY: both types are sixteen bytes of any value.
            Lanes(unsafe { std::mem::transmute::<[u32; 4], __m128i>(words) })
        }

        #[inline(always)]
        pub fn words(self) -> [u32; 4] {
            // SAFETY: as in `of`.
            unsafe { std::mem::transmute::<__m128i, [u32; 4]>(self.0) }
        }

        #[inline(always)]
        pub fn of_bytes(bytes: [u8; 16]) -> Lanes {
            // SAFETY: as in `of`.
            Lanes(unsafe { std::mem::transmute::<[u8; 16], __m128i>(bytes) })
        }

        #[inline(always)]
        pub fn bytes(self) -> [u8; 16] {
            // SAFETY: as in `of`.
            unsafe { std::mem::transmute::<__m128i, [u8; 16]>(self.0) }
        }

        #[inline(always)]
        pub fn of_halves(halves: [i16; 8]) -> Lanes {
            // SAFETY: as in `of`.
            Lanes(unsafe { std::mem::transmute::<[i16; 8], __m128i>(halves) })
        }

        /// The words with `first` before them, without the last.
        #[inline(always)]
        pub fn pushed(self, first: u32) -> Lanes {
            // SAFETY: every x86-64 CPU has SSE2.
            Lanes(unsafe {
                _mm_or_si128(
                    _mm_slli_si128::<4>(self.0),
                    _mm_cvtsi32_si128(first.cast_signed()),
                )
            })
        }

        /// The mean of both bytes, rounded down.
        #[inline(always)]
        pub fn mean(self, other: Lanes) -> Lanes {
            // SAFETY: as in `pushed`.
            Lanes(unsafe {
                // This mean is rounded up, so one more where the sum is odd.
                let odd = _mm_and_si128(_mm_xor_si128(self.0, other.0), _mm_set1_epi8(1));
                _mm_sub_epi8(_mm_avg_epu8(self.0, other.0), odd)
            })
        }

        /// The bytes of `yes` where these are 255, and those of `no` where they
        /// are 0.
        #[inline(always)]
        pub fn pick(self, yes: Lanes, no: Lanes) -> Lanes {
            // SAFETY: as in `pushed`.
            Lanes(unsafe {
                _mm_or_si128(_mm_and_si128(self.0, yes.0), _mm_andnot_si128(self.0, no.0))
            })
        }

        /// The two in turn, half by half: those of the first eight bytes, then
        /// of the last.
        #[inline(always)]
        pub fn zip_halves(self, other: Lanes) -> [Lanes; 2] {
            // SAFETY: as in `pushed`.
            unsafe {
                [
                    Lanes(_mm_unpacklo_epi16(self.0, other.0)),
                    Lanes(_mm_unpackhi_epi16(self.0, other.0)),
                ]
            }
        }

        /// [`Lanes::zip_halves`], byte by byte.
        #[inline(always)]
        pub fn zip_bytes(self, other: Lanes) -> [Lanes; 2] {
            // SAFETY: as in `pushed`.
            unsafe {
                [
                    Lanes(_mm_unpacklo_epi8(self.0, other.0)),
                    Lanes(_mm_unpackhi_epi8(self.0, other.0)),
                ]
            }
        }

        /// The signed words shifted right, rounded down.
        #[inline(always)]
        pub fn down<const BITS: i32>(self) -> Lanes {
            // SAFETY: as in `pushed`.
            Lanes(unsafe { _mm_srai_epi32::<BITS>(self.0) })
        }

        /// The unsigned halves shifted right by `BITS`.
        #[inline(always)]
        pub fn shr_halves<const BITS: i32>(self) -> Lanes {
            // SAFETY: as in `pushed`.
            Lanes(unsafe { _mm_srli_epi16::<BITS>(self.0) })
        }
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
mod vector {
    use std::arch::aarch64::*;

    /// The low bits of the products of halves. O(1).
    #[inline(always)]
    fn times(one: uint8x16_t, other: uint8x16_t) -> uint8x16_t {
        // SAFETY: the module is only built for CPUs that have NEON.
        unsafe {
            vreinterpretq_u8_u16(vmulq_u16(
                vreinterpretq_u16_u8(one),
                vreinterpretq_u16_u8(other),
            ))
        }
    }

    /// The high bits of the products of signed halves. O(1).
    #[inline(always)]
    fn high(one: uint8x16_t, other: uint8x16_t) -> uint8x16_t {
        // SAFETY: as in `times`.
        unsafe {
            let (one, other) = (vreinterpretq_s16_u8(one), vreinterpretq_s16_u8(other));
            let low = vmull_s16(vget_low_s16(one), vget_low_s16(other));
            let last = vmull_high_s16(one, other);
            vreinterpretq_u8_s16(vuzp2q_s16(
                vreinterpretq_s16_s32(low),
                vreinterpretq_s16_s32(last),
            ))
        }
    }

    /// The sums of halves. O(1).
    #[inline(always)]
    fn add_halves(one: uint8x16_t, other: uint8x16_t) -> uint8x16_t {
        // SAFETY: as in `times`.
        unsafe {
            vreinterpretq_u8_u16(vaddq_u16(
                vreinterpretq_u16_u8(one),
                vreinterpretq_u16_u8(other),
            ))
        }
    }

    /// The sums of two products of signed halves next to each other. O(1).
    #[inline(always)]
    fn dot(one: uint8x16_t, other: uint8x16_t) -> uint8x16_t {
        // SAFETY: as in `times`.
        unsafe {
            let (one, other) = (vreinterpretq_s16_u8(one), vreinterpretq_s16_u8(other));
            vreinterpretq_u8_s32(vpaddq_s32(
                vmull_s16(vget_low_s16(one), vget_low_s16(other)),
                vmull_high_s16(one, other),
            ))
        }
    }

    /// The sums of words. O(1).
    #[inline(always)]
    fn add_words(one: uint8x16_t, other: uint8x16_t) -> uint8x16_t {
        // SAFETY: as in `times`.
        unsafe {
            vreinterpretq_u8_u32(vaddq_u32(
                vreinterpretq_u32_u8(one),
                vreinterpretq_u32_u8(other),
            ))
        }
    }

    /// The differences of words. O(1).
    #[inline(always)]
    fn less_words(one: uint8x16_t, other: uint8x16_t) -> uint8x16_t {
        // SAFETY: as in `times`.
        unsafe {
            vreinterpretq_u8_u32(vsubq_u32(
                vreinterpretq_u32_u8(one),
                vreinterpretq_u32_u8(other),
            ))
        }
    }

    /// The signed words of both as the nearest signed halves. O(1).
    #[inline(always)]
    fn to_halves(one: uint8x16_t, other: uint8x16_t) -> uint8x16_t {
        // SAFETY: as in `times`.
        unsafe {
            let low = vqmovn_s32(vreinterpretq_s32_u8(one));
            vreinterpretq_u8_s16(vqmovn_high_s32(low, vreinterpretq_s32_u8(other)))
        }
    }

    /// The signed halves of both as the nearest bytes. O(1).
    #[inline(always)]
    fn to_bytes(one: uint8x16_t, other: uint8x16_t) -> uint8x16_t {
        // SAFETY: as in `times`.
        unsafe {
            let low = vqmovun_s16(vreinterpretq_s16_u8(one));
            vqmovun_high_s16(low, vreinterpretq_s16_u8(other))
        }
    }

    pairwise! {
        uint8x16_t,
        and = vandq_u8,
        or = vorrq_u8,
        add = vaddq_u8,
        less = vqsubq_u8,
        min = vminq_u8,
        max = vmaxq_u8,
        equals = vceqq_u8,
        mean = vhaddq_u8,
        times = times,
        high = high,
        dot = dot,
        add_halves = add_halves,
        add_words = add_words,
        less_words = less_words,
        to_halves = to_halves,
        to_bytes = to_bytes,
    }

    impl Lanes {
        #[inline(always)]
        pub fn of(words: [u32; 4]) -> Lanes {
            // SAFETY: both types are sixteen bytes of any value.
            Lanes(unsafe { std::mem::transmute::<[u32; 4], uint8x16_t>(words) })
        }

        #[inline(always)]
        pub fn words(self) -> [u32; 4] {
            // SAFETY: as in `of`.
            unsafe { std::mem::transmute::<uint8x16_t, [u32; 4]>(self.0) }
        }

        #[inline(always)]
        pub fn of_bytes(bytes: [u8; 16]) -> Lanes {
            // SAFETY: as in `of`.
            Lanes(unsafe { std::mem::transmute::<[u8; 16], uint8x16_t>(bytes) })
        }

        #[inline(always)]
        pub fn bytes(self) -> [u8; 16] {
            // SAFETY: as in `of`.
            unsafe { std::mem::transmute::<uint8x16_t, [u8; 16]>(self.0) }
        }

        #[inline(always)]
        pub fn of_halves(halves: [i16; 8]) -> Lanes {
            // SAFETY: as in `of`.
            Lanes(unsafe { std::mem::transmute::<[i16; 8], uint8x16_t>(halves) })
        }

        /// The words with `first` before them, without the last.
        #[inline(always)]
        pub fn pushed(self, first: u32) -> Lanes {
            // SAFETY: the module is only built for CPUs that have NEON.
            Lanes(unsafe { vextq_u8::<12>(vreinterpretq_u8_u32(vdupq_n_u32(first)), self.0) })
        }

        /// The bytes of `yes` where these are 255, and those of `no` where they
        /// are 0.
        #[inline(always)]
        pub fn pick(self, yes: Lanes, no: Lanes) -> Lanes {
            // SAFETY: as in `pushed`.
            Lanes(unsafe { vbslq_u8(self.0, yes.0, no.0) })
        }

        /// The two in turn, half by half: those of the first eight bytes, then
        /// of the last.
        #[inline(always)]
        pub fn zip_halves(self, other: Lanes) -> [Lanes; 2] {
            // SAFETY: as in `pushed`.
            unsafe {
                let [one, other] = [self, other].map(|lanes| vreinterpretq_u16_u8(lanes.0));
                [vzip1q_u16(one, other), vzip2q_u16(one, other)]
                    .map(|halves| Lanes(vreinterpretq_u8_u16(halves)))
            }
        }

        /// [`Lanes::zip_halves`], byte by byte.
        #[inline(always)]
        pub fn zip_bytes(self, other: Lanes) -> [Lanes; 2] {
            // SAFETY: as in `pushed`.
            unsafe {
                [
                    Lanes(vzip1q_u8(self.0, other.0)),
                    Lanes(vzip2q_u8(self.0, other.0)),
                ]
            }
        }

        /// The signed words shifted right, rounded down.
        #[inline(always)]
        pub fn down<const BITS: i32>(self) -> Lanes {
            // SAFETY: as in `pushed`.
            Lanes(unsafe {
                vreinterpretq_u8_s32(vshrq_n_s32::<BITS>(vreinterpretq_s32_u8(self.0)))
            })
        }

        /// The unsigned halves shifted right by `BITS`.
        #[inline(always)]
        pub fn shr_halves<const BITS: i32>(self) -> Lanes {
            // SAFETY: as in `pushed`.
            Lanes(unsafe {
                vreinterpretq_u8_u16(vshrq_n_u16::<BITS>(vreinterpretq_u16_u8(self.0)))
            })
        }
    }
}

#[cfg(any(
    test,
    not(any(
        target_arch = "x86_64",
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        )
    ))
))]
mod array {
    /// `of` each pair of bytes. O(1).
    fn each(one: [u8; 16], other: [u8; 16], of: impl Fn(u8, u8) -> u8) -> [u8; 16] {
        std::array::from_fn(|i| of(one[i], other[i]))
    }

    /// `of` each pair of signed halves of a word, given as words. O(1).
    fn words(one: [u8; 16], other: [u8; 16], of: impl Fn(i32, i32) -> i32) -> [u8; 16] {
        let [one, other] = [one, other].map(|bytes| Lanes(bytes).words());
        Lanes::of(std::array::from_fn(|i| {
            of(one[i] as i32, other[i] as i32) as u32
        }))
        .0
    }

    /// `of` each pair of signed halves, given as words. O(1).
    fn halves(one: [u8; 16], other: [u8; 16], of: impl Fn(i32, i32) -> i32) -> [u8; 16] {
        words(one, other, |a, b| {
            let low = of(i32::from(a as i16), i32::from(b as i16));
            i32::from(low as u16) | of(a >> 16, b >> 16) << 16
        })
    }

    /// The low bits of the products of halves. O(1).
    fn times(one: [u8; 16], other: [u8; 16]) -> [u8; 16] {
        halves(one, other, |a, b| a * b)
    }

    /// The high bits of the products of signed halves. O(1).
    fn high(one: [u8; 16], other: [u8; 16]) -> [u8; 16] {
        halves(one, other, |a, b| (a * b) >> 16)
    }

    /// The sums of halves. O(1).
    fn add_halves(one: [u8; 16], other: [u8; 16]) -> [u8; 16] {
        halves(one, other, |a, b| a + b)
    }

    /// The sums of two products of signed halves next to each other. O(1).
    fn dot(one: [u8; 16], other: [u8; 16]) -> [u8; 16] {
        words(one, other, |a, b| {
            let low = i32::from(a as i16) * i32::from(b as i16);
            low.wrapping_add((a >> 16) * (b >> 16))
        })
    }

    /// The signed words of both as the nearest signed halves. O(1).
    fn to_halves(one: [u8; 16], other: [u8; 16]) -> [u8; 16] {
        let words = [one, other].map(|bytes| Lanes(bytes).words());
        std::array::from_fn(|i| {
            let word = words[i / 8][i / 2 % 4] as i32;
            (word.clamp(-1 << 15, (1 << 15) - 1) >> (i % 2 * 8)) as u8
        })
    }

    /// The signed halves of both as the nearest bytes. O(1).
    fn to_bytes(one: [u8; 16], other: [u8; 16]) -> [u8; 16] {
        let bytes = [one, other];
        std::array::from_fn(|i| {
            let from = &bytes[i / 8][i % 8 * 2..];
            i16::from_le_bytes([from[0], from[1]]).clamp(0, 255) as u8
        })
    }

    macro_rules! functions {
        ($($name:ident: $of:expr,)*) => {
            $(
                fn $name(one: [u8; 16], other: [u8; 16]) -> [u8; 16] {
                    each(one, other, $of)
                }
            )*
        };
    }

    functions! {
        and: |a, b| a & b,
        or: |a, b| a | b,
        add: u8::wrapping_add,
        less: u8::saturating_sub,
        min: u8::min,
        max: u8::max,
        equals: |a, b| if a == b { 255 } else { 0 },
        mean: |a, b| (a & b) + ((a ^ b) >> 1),
    }

    /// The sums of words. O(1).
    fn add_words(one: [u8; 16], other: [u8; 16]) -> [u8; 16] {
        words(one, other, i32::wrapping_add)
    }

    /// The differences of words. O(1).
    fn less_words(one: [u8; 16], other: [u8; 16]) -> [u8; 16] {
        words(one, other, i32::wrapping_sub)
    }

    pairwise! {
        [u8; 16],
        and = and,
        or = or,
        add = add,
        less = less,
        min = min,
        max = max,
        equals = equals,
        mean = mean,
        times = times,
        high = high,
        dot = dot,
        add_halves = add_halves,
        add_words = add_words,
        less_words = less_words,
        to_halves = to_halves,
        to_bytes = to_bytes,
    }

    impl Lanes {
        pub fn of(words: [u32; 4]) -> Lanes {
            Lanes(std::array::from_fn(|i| words[i / 4].to_le_bytes()[i % 4]))
        }

        pub fn words(self) -> [u32; 4] {
            std::array::from_fn(|i| u32::from_le_bytes(std::array::from_fn(|j| self.0[4 * i + j])))
        }

        pub fn of_bytes(bytes: [u8; 16]) -> Lanes {
            Lanes(bytes)
        }

        pub fn bytes(self) -> [u8; 16] {
            self.0
        }

        pub fn of_halves(halves: [i16; 8]) -> Lanes {
            Lanes(std::array::from_fn(|i| halves[i / 2].to_le_bytes()[i % 2]))
        }

        /// The words with `first` before them, without the last.
        pub fn pushed(self, first: u32) -> Lanes {
            let [a, b, c, _] = self.words();
            Lanes::of([first, a, b, c])
        }

        /// The bytes of `yes` where these are 255, and those of `no` where they
        /// are 0.
        pub fn pick(self, yes: Lanes, no: Lanes) -> Lanes {
            Lanes(std::array::from_fn(|i| {
                if self.0[i] == 0 { no.0[i] } else { yes.0[i] }
            }))
        }

        /// The two in turn, half by half: those of the first eight bytes, then
        /// of the last.
        pub fn zip_halves(self, other: Lanes) -> [Lanes; 2] {
            self.zip::<2>(other)
        }

        /// [`Lanes::zip_halves`], byte by byte.
        pub fn zip_bytes(self, other: Lanes) -> [Lanes; 2] {
            self.zip::<1>(other)
        }

        /// The two in turn, `SIZE` bytes of each at a time. O(1).
        fn zip<const SIZE: usize>(self, other: Lanes) -> [Lanes; 2] {
            let from = [self.0, other.0];
            [0, 8].map(|start| {
                Lanes(std::array::from_fn(|i| {
                    from[i / SIZE % 2][start + i / SIZE / 2 * SIZE + i % SIZE]
                }))
            })
        }

        /// The signed words shifted right, rounded down.
        pub fn down<const BITS: i32>(self) -> Lanes {
            Lanes::of(self.words().map(|word| (word as i32 >> BITS) as u32))
        }

        /// The unsigned halves shifted right by `BITS`.
        pub fn shr_halves<const BITS: i32>(self) -> Lanes {
            let mut bytes = [0u8; 16];
            for i in 0..8 {
                let v = u16::from_le_bytes([self.0[2 * i], self.0[2 * i + 1]]) >> BITS;
                let le = v.to_le_bytes();
                bytes[2 * i] = le[0];
                bytes[2 * i + 1] = le[1];
            }
            Lanes(bytes)
        }
    }
}

/// Two [`Lanes`] in one value: each operation does for both what `Lanes` does.
macro_rules! wide {
    ($($name:ident = $avx2:ident,)*) => {
        pub trait Wide: Copy {
            /// A value of this type, which shows that the CPU has its instructions,
            /// makes others.
            fn of(self, parts: [Lanes; 2]) -> Self;
            fn parts(self) -> [Lanes; 2];
            fn load_bytes(self, bytes: &[u8; 32]) -> Self;
            fn store_bytes(self, bytes: &mut [u8; 32]);
            fn zip_halves(self, other: Self) -> [Self; 2];
            fn zip_bytes(self, other: Self) -> [Self; 2];
            fn join_low(self, other: Self) -> Self;
            fn join_high(self, other: Self) -> Self;
            fn down<const BITS: i32>(self) -> Self;
            fn shr_halves<const BITS: i32>(self) -> Self;
            /// Runs a 2-block exact `djpeg -dct int` IDCT (`vpmaddwd`,
            /// `COSINES`, `COLUMN_BITS = 11`, `ROW_BITS = 18`) when supported.
            /// Returns `false` if unavailable.
            #[allow(clippy::too_many_arguments)]
            fn idct_2blk_djpeg(
                self,
                _b0: &[i16; 64],
                _b1: &[i16; 64],
                _quant: &[u16; 64],
                _samples: &mut [u8],
                _at0: usize,
                _at1: usize,
                _stride: usize,
            ) -> bool {
                false
            }
            $(fn $name(self, other: Self) -> Self;)*
        }

        impl Wide for [Lanes; 2] {
            #[inline(always)]
            fn of(self, parts: [Lanes; 2]) -> Self {
                parts
            }

            #[inline(always)]
            fn parts(self) -> [Lanes; 2] {
                self
            }

            #[inline(always)]
            fn load_bytes(self, bytes: &[u8; 32]) -> Self {
                let (parts, _) = bytes.as_chunks::<16>();
                [Lanes::of_bytes(parts[0]), Lanes::of_bytes(parts[1])]
            }

            #[inline(always)]
            fn store_bytes(self, bytes: &mut [u8; 32]) {
                let (parts, _) = bytes.as_chunks_mut::<16>();
                parts[0] = self[0].bytes();
                parts[1] = self[1].bytes();
            }

            #[inline(always)]
            fn zip_halves(self, other: Self) -> [Self; 2] {
                let [first, last] = [0, 1].map(|i| self[i].zip_halves(other[i]));
                [[first[0], last[0]], [first[1], last[1]]]
            }

            #[inline(always)]
            fn zip_bytes(self, other: Self) -> [Self; 2] {
                let [first, last] = [0, 1].map(|i| self[i].zip_bytes(other[i]));
                [[first[0], last[0]], [first[1], last[1]]]
            }

            #[inline(always)]
            fn join_low(self, other: Self) -> Self {
                [self[0], other[0]]
            }

            #[inline(always)]
            fn join_high(self, other: Self) -> Self {
                [self[1], other[1]]
            }

            #[inline(always)]
            fn down<const BITS: i32>(self) -> Self {
                self.map(Lanes::down::<BITS>)
            }

            #[inline(always)]
            fn shr_halves<const BITS: i32>(self) -> Self {
                [self[0].shr_halves::<BITS>(), self[1].shr_halves::<BITS>()]
            }

            $(
                #[inline(always)]
                fn $name(self, other: Self) -> Self {
                    [self[0].$name(other[0]), self[1].$name(other[1])]
                }
            )*
        }

        /// Only made where the CPU has AVX2.
        #[cfg(target_arch = "x86_64")]
        #[derive(Clone, Copy)]
        struct Avx2(__m256i);

        #[cfg(target_arch = "x86_64")]
        impl Wide for Avx2 {
            #[inline(always)]
            fn of(self, parts: [Lanes; 2]) -> Self {
                // SAFETY: both types are 32 bytes of any value.
                Avx2(unsafe { std::mem::transmute::<[Lanes; 2], __m256i>(parts) })
            }

            #[inline(always)]
            fn parts(self) -> [Lanes; 2] {
                // SAFETY: as in `of`.
                unsafe { std::mem::transmute::<__m256i, [Lanes; 2]>(self.0) }
            }

            #[inline(always)]
            fn load_bytes(self, bytes: &[u8; 32]) -> Self {
                // SAFETY: `bytes` is 32 readable bytes and `self` proves AVX2.
                Avx2(unsafe { _mm256_loadu_si256(bytes.as_ptr().cast()) })
            }

            #[inline(always)]
            fn store_bytes(self, bytes: &mut [u8; 32]) {
                // SAFETY: `bytes` is 32 writable bytes and `self` proves AVX2.
                unsafe { _mm256_storeu_si256(bytes.as_mut_ptr().cast(), self.0) };
            }

            #[inline(always)]
            fn zip_halves(self, other: Self) -> [Self; 2] {
                // SAFETY: as `self` shows, the CPU has AVX2.
                unsafe {
                    [
                        Avx2(_mm256_unpacklo_epi16(self.0, other.0)),
                        Avx2(_mm256_unpackhi_epi16(self.0, other.0)),
                    ]
                }
            }

            #[inline(always)]
            fn zip_bytes(self, other: Self) -> [Self; 2] {
                // SAFETY: as in `zip_halves`.
                unsafe {
                    [
                        Avx2(_mm256_unpacklo_epi8(self.0, other.0)),
                        Avx2(_mm256_unpackhi_epi8(self.0, other.0)),
                    ]
                }
            }

            #[inline(always)]
            fn join_low(self, other: Self) -> Self {
                // SAFETY: as in `zip_halves`.
                Avx2(unsafe { _mm256_permute2x128_si256::<0x20>(self.0, other.0) })
            }

            #[inline(always)]
            fn join_high(self, other: Self) -> Self {
                // SAFETY: as in `zip_halves`.
                Avx2(unsafe { _mm256_permute2x128_si256::<0x31>(self.0, other.0) })
            }

            #[inline(always)]
            fn down<const BITS: i32>(self) -> Self {
                // SAFETY: as in `zip_halves`.
                Avx2(unsafe { _mm256_srai_epi32::<BITS>(self.0) })
            }

            #[inline(always)]
            fn shr_halves<const BITS: i32>(self) -> Self {
                // SAFETY: as in `zip_halves`.
                Avx2(unsafe { _mm256_srli_epi16::<BITS>(self.0) })
            }

            #[inline(always)]
            fn idct_2blk_djpeg(
                self,
                b0: &[i16; 64],
                b1: &[i16; 64],
                quant: &[u16; 64],
                samples: &mut [u8],
                at0: usize,
                at1: usize,
                stride: usize,
            ) -> bool {
                // SAFETY: `self` proves AVX2, `b0`/`b1`/`quant` are 64-element
                // arrays, and `avx2_idct_2blk_djpeg` asserts `samples` bounds.
                unsafe { avx2_idct_2blk_djpeg(b0, b1, quant, samples, at0, at1, stride) }
            }

            $(
                #[inline(always)]
                fn $name(self, other: Self) -> Self {
                    // SAFETY: as in `zip_halves`.
                    Avx2(unsafe { $avx2(self.0, other.0) })
                }
            )*
        }
    };
}

wide! {
    times = _mm256_mullo_epi16,
    high = _mm256_mulhi_epi16,
    dot = _mm256_madd_epi16,
    add_halves = _mm256_add_epi16,
    add_words = _mm256_add_epi32,
    less_words = _mm256_sub_epi32,
    to_halves = _mm256_packs_epi32,
    to_bytes = _mm256_packus_epi16,
}

/// 2-block exact `djpeg -dct int` AVX2 IDCT (row-major `ZIGZAG`, 32-bit
/// `vpmaddwd`, exact Loeffler/LLM `COSINES`, `COLUMN_BITS = 11`, `ROW_BITS = 18`).
/// Matches FæType's reference `transform::<W, 8>` bit-for-bit on every input.
/// O(1).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn avx2_idct_2blk_djpeg(
    b0: &[i16; 64],
    b1: &[i16; 64],
    quant: &[u16; 64],
    samples: &mut [u8],
    at0: usize,
    at1: usize,
    stride: usize,
) -> bool {
    const C0: [i16; 4] = [8192, 8192, 8192, 8192];
    const C1: [i16; 4] = [11363, 9633, 6437, 2260];
    const C2: [i16; 4] = [10703, 4433, -4433, -10703];
    const C3: [i16; 4] = [9633, -2259, -11362, -6436];
    const C4: [i16; 4] = [8192, -8192, -8192, 8192];
    const C5: [i16; 4] = [6437, -11362, 2261, 9633];
    const C6: [i16; 4] = [4433, -10704, 10704, -4433];
    const C7: [i16; 4] = [2260, -6436, 9633, -11363];

    let mut r = [_mm256_setzero_si256(); 8];
    let mut i = 0;
    while i < 8 {
        // SAFETY: `i * 8 + 8 <= 64`.
        let (l, h, q128) = unsafe {
            (
                _mm_loadu_si128(b0.as_ptr().add(i * 8).cast()),
                _mm_loadu_si128(b1.as_ptr().add(i * 8).cast()),
                _mm_loadu_si128(quant.as_ptr().add(i * 8).cast()),
            )
        };
        r[i] = _mm256_mullo_epi16(_mm256_set_m128i(h, l), _mm256_set_m128i(q128, q128));
        i += 1;
    }

    macro_rules! pair_const {
        ($a:expr, $b:expr) => {
            _mm256_set1_epi32((u32::from($a as u16) | (u32::from($b as u16) << 16)) as i32)
        };
    }

    macro_rules! idct_1d {
        ($src:expr, $bits:expr, $rnd:expr) => {{
            let rounding = _mm256_set1_epi32($rnd);
            let p04_lo = _mm256_unpacklo_epi16($src[0], $src[4]);
            let p04_hi = _mm256_unpackhi_epi16($src[0], $src[4]);
            let p26_lo = _mm256_unpacklo_epi16($src[2], $src[6]);
            let p26_hi = _mm256_unpackhi_epi16($src[2], $src[6]);
            let p13_lo = _mm256_unpacklo_epi16($src[1], $src[3]);
            let p13_hi = _mm256_unpackhi_epi16($src[1], $src[3]);
            let p57_lo = _mm256_unpacklo_epi16($src[5], $src[7]);
            let p57_hi = _mm256_unpackhi_epi16($src[5], $src[7]);

            // Compute each `d_k` pair right before packing `(out[k], out[7 - k])`
            // and split even rows `(0, 3, 4, 7)` from `(1, 2, 5, 6)` so `s`/`o`/
            // `e`/`d` die immediately and stay within 16 YMM registers.
            let s0_lo = _mm256_add_epi32(
                _mm256_madd_epi16(p04_lo, pair_const!(C0[0], C4[0])),
                rounding,
            );
            let s0_hi = _mm256_add_epi32(
                _mm256_madd_epi16(p04_hi, pair_const!(C0[0], C4[0])),
                rounding,
            );
            let o0_lo = _mm256_madd_epi16(p26_lo, pair_const!(C2[0], C6[0]));
            let o0_hi = _mm256_madd_epi16(p26_hi, pair_const!(C2[0], C6[0]));
            let e0_lo = _mm256_add_epi32(s0_lo, o0_lo);
            let e0_hi = _mm256_add_epi32(s0_hi, o0_hi);
            let e3_lo = _mm256_sub_epi32(s0_lo, o0_lo);
            let e3_hi = _mm256_sub_epi32(s0_hi, o0_hi);

            let d0_lo = _mm256_add_epi32(
                _mm256_madd_epi16(p13_lo, pair_const!(C1[0], C3[0])),
                _mm256_madd_epi16(p57_lo, pair_const!(C5[0], C7[0])),
            );
            let d0_hi = _mm256_add_epi32(
                _mm256_madd_epi16(p13_hi, pair_const!(C1[0], C3[0])),
                _mm256_madd_epi16(p57_hi, pair_const!(C5[0], C7[0])),
            );
            let out0 = _mm256_packs_epi32(
                _mm256_srai_epi32::<$bits>(_mm256_add_epi32(e0_lo, d0_lo)),
                _mm256_srai_epi32::<$bits>(_mm256_add_epi32(e0_hi, d0_hi)),
            );
            let out7 = _mm256_packs_epi32(
                _mm256_srai_epi32::<$bits>(_mm256_sub_epi32(e0_lo, d0_lo)),
                _mm256_srai_epi32::<$bits>(_mm256_sub_epi32(e0_hi, d0_hi)),
            );

            let d3_lo = _mm256_add_epi32(
                _mm256_madd_epi16(p13_lo, pair_const!(C1[3], C3[3])),
                _mm256_madd_epi16(p57_lo, pair_const!(C5[3], C7[3])),
            );
            let d3_hi = _mm256_add_epi32(
                _mm256_madd_epi16(p13_hi, pair_const!(C1[3], C3[3])),
                _mm256_madd_epi16(p57_hi, pair_const!(C5[3], C7[3])),
            );
            let out3 = _mm256_packs_epi32(
                _mm256_srai_epi32::<$bits>(_mm256_add_epi32(e3_lo, d3_lo)),
                _mm256_srai_epi32::<$bits>(_mm256_add_epi32(e3_hi, d3_hi)),
            );
            let out4 = _mm256_packs_epi32(
                _mm256_srai_epi32::<$bits>(_mm256_sub_epi32(e3_lo, d3_lo)),
                _mm256_srai_epi32::<$bits>(_mm256_sub_epi32(e3_hi, d3_hi)),
            );

            let s1_lo = _mm256_add_epi32(
                _mm256_madd_epi16(p04_lo, pair_const!(C0[1], C4[1])),
                rounding,
            );
            let s1_hi = _mm256_add_epi32(
                _mm256_madd_epi16(p04_hi, pair_const!(C0[1], C4[1])),
                rounding,
            );
            let o1_lo = _mm256_madd_epi16(p26_lo, pair_const!(C2[1], C6[1]));
            let o1_hi = _mm256_madd_epi16(p26_hi, pair_const!(C2[1], C6[1]));
            let e1_lo = _mm256_add_epi32(s1_lo, o1_lo);
            let e1_hi = _mm256_add_epi32(s1_hi, o1_hi);
            let e2_lo = _mm256_sub_epi32(s1_lo, o1_lo);
            let e2_hi = _mm256_sub_epi32(s1_hi, o1_hi);

            let d1_lo = _mm256_add_epi32(
                _mm256_madd_epi16(p13_lo, pair_const!(C1[1], C3[1])),
                _mm256_madd_epi16(p57_lo, pair_const!(C5[1], C7[1])),
            );
            let d1_hi = _mm256_add_epi32(
                _mm256_madd_epi16(p13_hi, pair_const!(C1[1], C3[1])),
                _mm256_madd_epi16(p57_hi, pair_const!(C5[1], C7[1])),
            );
            let out1 = _mm256_packs_epi32(
                _mm256_srai_epi32::<$bits>(_mm256_add_epi32(e1_lo, d1_lo)),
                _mm256_srai_epi32::<$bits>(_mm256_add_epi32(e1_hi, d1_hi)),
            );
            let out6 = _mm256_packs_epi32(
                _mm256_srai_epi32::<$bits>(_mm256_sub_epi32(e1_lo, d1_lo)),
                _mm256_srai_epi32::<$bits>(_mm256_sub_epi32(e1_hi, d1_hi)),
            );

            let d2_lo = _mm256_add_epi32(
                _mm256_madd_epi16(p13_lo, pair_const!(C1[2], C3[2])),
                _mm256_madd_epi16(p57_lo, pair_const!(C5[2], C7[2])),
            );
            let d2_hi = _mm256_add_epi32(
                _mm256_madd_epi16(p13_hi, pair_const!(C1[2], C3[2])),
                _mm256_madd_epi16(p57_hi, pair_const!(C5[2], C7[2])),
            );
            let out2 = _mm256_packs_epi32(
                _mm256_srai_epi32::<$bits>(_mm256_add_epi32(e2_lo, d2_lo)),
                _mm256_srai_epi32::<$bits>(_mm256_add_epi32(e2_hi, d2_hi)),
            );
            let out5 = _mm256_packs_epi32(
                _mm256_srai_epi32::<$bits>(_mm256_sub_epi32(e2_lo, d2_lo)),
                _mm256_srai_epi32::<$bits>(_mm256_sub_epi32(e2_hi, d2_hi)),
            );

            [out0, out1, out2, out3, out4, out5, out6, out7]
        }};
    }

    // Pass 1: columns (`COLUMN_BITS = 11`, `more = 0`).
    let c = idct_1d!(r, 11, 1 << 10);

    // 2×8×8 `i16` transpose within each 128-bit lane.
    let t0 = _mm256_unpacklo_epi16(c[0], c[1]);
    let t1 = _mm256_unpackhi_epi16(c[0], c[1]);
    let t2 = _mm256_unpacklo_epi16(c[2], c[3]);
    let t3 = _mm256_unpackhi_epi16(c[2], c[3]);
    let t4 = _mm256_unpacklo_epi16(c[4], c[5]);
    let t5 = _mm256_unpackhi_epi16(c[4], c[5]);
    let t6 = _mm256_unpacklo_epi16(c[6], c[7]);
    let t7 = _mm256_unpackhi_epi16(c[6], c[7]);

    let u0 = _mm256_unpacklo_epi32(t0, t2);
    let u1 = _mm256_unpackhi_epi32(t0, t2);
    let u2 = _mm256_unpacklo_epi32(t1, t3);
    let u3 = _mm256_unpackhi_epi32(t1, t3);
    let u4 = _mm256_unpacklo_epi32(t4, t6);
    let u5 = _mm256_unpackhi_epi32(t4, t6);
    let u6 = _mm256_unpacklo_epi32(t5, t7);
    let u7 = _mm256_unpackhi_epi32(t5, t7);

    let tr = [
        _mm256_unpacklo_epi64(u0, u4),
        _mm256_unpackhi_epi64(u0, u4),
        _mm256_unpacklo_epi64(u1, u5),
        _mm256_unpackhi_epi64(u1, u5),
        _mm256_unpacklo_epi64(u2, u6),
        _mm256_unpackhi_epi64(u2, u6),
        _mm256_unpacklo_epi64(u3, u7),
        _mm256_unpackhi_epi64(u3, u7),
    ];

    // Pass 2: rows (`ROW_BITS = 18`, `more = 128 << 18`).
    let o = idct_1d!(tr, 18, (128 << 18) + (1 << 17));

    // Pack to u8 and transpose 2×8×8 bytes in 12 ops.
    let p01 = _mm256_packus_epi16(o[0], o[1]);
    let p23 = _mm256_packus_epi16(o[2], o[3]);
    let p45 = _mm256_packus_epi16(o[4], o[5]);
    let p67 = _mm256_packus_epi16(o[6], o[7]);

    let b_t0 = _mm256_unpacklo_epi8(p01, p23);
    let b_t1 = _mm256_unpackhi_epi8(p01, p23);
    let b_t2 = _mm256_unpacklo_epi8(p45, p67);
    let b_t3 = _mm256_unpackhi_epi8(p45, p67);

    let b_u0 = _mm256_unpacklo_epi8(b_t0, b_t1);
    let b_u1 = _mm256_unpackhi_epi8(b_t0, b_t1);
    let b_u2 = _mm256_unpacklo_epi8(b_t2, b_t3);
    let b_u3 = _mm256_unpackhi_epi8(b_t2, b_t3);

    let w = [
        _mm256_unpacklo_epi32(b_u0, b_u2),
        _mm256_unpackhi_epi32(b_u0, b_u2),
        _mm256_unpacklo_epi32(b_u1, b_u3),
        _mm256_unpackhi_epi32(b_u1, b_u3),
    ];

    assert!(
        samples.len()
            >= at0
                .max(at1)
                .saturating_add(stride.saturating_mul(7))
                .saturating_add(8)
    );
    let base = samples.as_mut_ptr();
    // SAFETY: asserted above that both 8×8 blocks fit in `samples`.
    unsafe {
        let d0 = base.add(at0);
        let d1 = base.add(at1);
        let mut p = 0;
        while p < 4 {
            let v0 = _mm256_castsi256_si128(w[p]);
            _mm_storel_epi64(d0.add((2 * p) * stride).cast(), v0);
            _mm_storel_epi64(d0.add((2 * p + 1) * stride).cast(), _mm_srli_si128::<8>(v0));
            let v1 = _mm256_extracti128_si256::<1>(w[p]);
            _mm_storel_epi64(d1.add((2 * p) * stride).cast(), v1);
            _mm_storel_epi64(d1.add((2 * p + 1) * stride).cast(), _mm_srli_si128::<8>(v1));
            p += 1;
        }
    }
    true
}

/// What [`widest`] does with [`Wide`] values.
pub trait Job {
    /// Does it. `wide` may hold anything. As with [`Task`](crate::simd::Task),
    /// this and what does the work in it is `#[inline(always)]`.
    fn run<W: Wide>(self, wide: W);
}

/// Runs `job` with the widest values the CPU works on. O(1) besides `job`.
pub fn widest(job: impl Job) {
    #[cfg(target_arch = "x86_64")]
    if Kernel::chosen().level() == Level::Avx2 {
        #[target_feature(enable = "avx2")]
        fn avx2(job: impl Job) {
            job.run(Avx2(_mm256_setzero_si256()));
        }
        // SAFETY: the kernel is chosen from what the CPU has.
        return unsafe { avx2(job) };
    }
    job.run([Lanes::of([0; 4]); 2]);
}

#[cfg(test)]
mod tests {
    use super::{Job, Lanes, Wide, array, widest};

    #[test]
    fn gives_what_the_array_gives() {
        let words = |seed: u32| {
            [0x9e37_79b9, 0x7f4a_7c15, 0xf39c_c060, 0x5ced_c834]
                .map(|word: u32| word.wrapping_mul(seed))
        };
        for seed in 0..5_000 {
            let (one, other, mask) = (
                words(seed),
                words(seed.rotate_left(7) ^ 0x1234_5601),
                words(!seed),
            );
            macro_rules! results {
                ($lanes:ty) => {{
                    let [a, b, c] = [one, other, mask].map(<$lanes>::of);
                    let mask = a.min(c).equals(a);
                    let halves = std::array::from_fn(|i| (one[i / 2] >> (i % 2 * 16)) as i16);
                    [
                        a.words(),
                        <$lanes>::of_bytes(a.bytes()).words(),
                        <$lanes>::of_halves(halves).words(),
                        a.and(b).words(),
                        a.or(b).words(),
                        a.add(b).words(),
                        a.less(b).words(),
                        a.min(b).words(),
                        a.max(b).words(),
                        a.equals(b.min(a)).words(),
                        a.mean(b).words(),
                        a.pushed(seed).words(),
                        mask.pick(b, c).words(),
                        a.times(b).words(),
                        a.high(b).words(),
                        a.add_halves(b).words(),
                        a.dot(b).words(),
                        a.add_words(b).words(),
                        a.less_words(b).words(),
                        a.to_halves(b).words(),
                        a.down::<12>().to_halves(b.down::<17>()).words(),
                        a.down::<9>().words(),
                        a.shr_halves::<8>().words(),
                        a.to_bytes(b).words(),
                        a.down::<20>().to_bytes(b.down::<22>()).words(),
                        a.zip_halves(b)[0].words(),
                        a.zip_halves(b)[1].words(),
                        a.zip_bytes(b)[0].words(),
                        a.zip_bytes(b)[1].words(),
                    ]
                }};
            }
            assert_eq!(results!(Lanes), results!(array::Lanes), "{seed}");
            assert_eq!(
                results!(Lanes)[0],
                Lanes::of_bytes(Lanes::of(one).bytes()).words()
            );
        }
    }

    #[test]
    fn gives_wide_what_its_parts_give() {
        /// The results of every operation on `values`, whatever they are. O(1).
        struct Every<'a>([[Lanes; 2]; 2], &'a mut Vec<[u8; 16]>);

        impl Job for Every<'_> {
            #[inline(always)]
            fn run<W: Wide>(self, wide: W) {
                let [a, b] = self.0.map(|parts| wide.of(parts));
                let results = [
                    a,
                    a.zip_halves(b)[0],
                    a.zip_halves(b)[1],
                    a.zip_bytes(b)[0],
                    a.zip_bytes(b)[1],
                    a.join_low(b),
                    a.join_high(b),
                    a.down::<9>(),
                    a.shr_halves::<8>(),
                    a.times(b),
                    a.high(b),
                    a.dot(b),
                    a.add_halves(b),
                    a.add_words(b),
                    a.less_words(b),
                    a.down::<12>().to_halves(b),
                    a.down::<20>().to_bytes(b),
                ];
                self.1
                    .extend(results.into_iter().flat_map(W::parts).map(Lanes::bytes));
            }
        }

        for seed in 0..5_000u32 {
            let part = |i: u32| {
                let word = |j: u32| (seed * 16 + i * 4 + j).wrapping_mul(0x9e37_79b9);
                Lanes::of([0, 1, 2, 3].map(|j| word(j) ^ word(j) >> 15))
            };
            let values = [[part(0), part(1)], [part(2), part(3)]];
            let (mut widest_results, mut parts_results) = (Vec::new(), Vec::new());
            widest(Every(values, &mut widest_results));
            Every(values, &mut parts_results).run([Lanes::of([0; 4]); 2]);
            assert_eq!(widest_results, parts_results, "{seed}");
        }
    }
}
