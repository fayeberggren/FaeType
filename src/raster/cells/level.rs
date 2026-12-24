//! What the cells do differently by CPU level. Their code is one source,
//! compiled for each level ([`Level::apart`]). Four operations also have
//! forms written by hand: a block's pixels for AVX2, SSE4.2, and NEON, and
//! for x86-64 the axes of points, integers as `f64`, and the areas of a row
//! that crosses columns. All give the same bits.

use super::{BLOCK, ROWS};

/// Added to a small value, each rounds it to a multiple of its own last
/// bit, 1/4 and 2¹⁴, and leaves that multiple's count in the sum's low 32
/// bits.
const QUARTERS: f64 = 1.5 * (1u64 << 50) as f64;
const COARSE: f64 = 1.5 * (1u128 << 66) as f64;

/// A CPU level. A value of it proves that the CPU has its instructions.
pub trait Level: Copy {
    /// Calls `f` as a function of its own, compiled for the level.
    fn apart<R>(self, f: impl FnOnce() -> R) -> R;

    /// The x and the y of four points. O(1).
    #[inline(always)]
    fn axes(self, points: [[i32; 2]; 4]) -> [[i32; 4]; 2] {
        [0, 1].map(|axis| points.map(|point| point[axis]))
    }

    /// Four integers as `f64`. O(1).
    #[inline(always)]
    fn float(self, v: [i32; 4]) -> [f64; 4] {
        v.map(f64::from)
    }

    /// Writes a block's 8 × 8 pixels to `out`, rows `stride` bytes apart,
    /// and sets its cells to 0. `sums` has each row's winding left of the
    /// block, 16.16, and then right of it. O(1).
    #[inline(always)]
    fn block<const EVEN_ODD: bool>(
        self,
        cells: &mut [i32; BLOCK],
        sums: &mut [i32; ROWS],
        out: &mut [u8],
        stride: usize,
    ) {
        for (x, column) in cells.chunks_exact_mut(ROWS).enumerate() {
            for (y, (cell, sum)) in column.iter_mut().zip(&mut *sums).enumerate() {
                *sum = sum.wrapping_add(std::mem::take(cell));
                // Past 1, even-odd coverage falls again.
                let cover = if EVEN_ODD { (*sum << 15) >> 15 } else { *sum };
                let cover = cover.unsigned_abs().min(65_535);
                out[y * stride + x] = ((cover * 255 + (1 << 15)) >> 16) as u8;
            }
        }
    }

    /// The areas of two pieces of lines, each from the time T it takes, T as
    /// a `whole` number W, and `minus` the sum E of its ends' distances
    /// ([`walk`](super::walk)): with π = ⌈E⌉ − E,
    /// `(⌊4⌈E⌉T + ½⌋ − ⌊4Wπ + ½⌋ − ((⌊256(T − W)⌋⌊256π⌋ + 8192) >> 14) + 4) >> 3`.
    /// O(1).
    #[inline(always)]
    fn pieces(self, time: [f64; 2], whole: [f64; 2], minus: [f64; 2]) -> [i32; 2] {
        std::array::from_fn(|i| {
            let below = minus[i].floor();
            let short = minus[i] - below;
            let fine = ((time[i] - whole[i]) * 256.0).floor() * (short * 256.0).floor();
            let a = QUARTERS + 1.0 - below * time[i];
            let b = QUARTERS + whole[i] * short;
            let c = fine + 0.5 + COARSE;
            let [a, b, c] = [a, b, c].map(|v| v.to_bits() as i32);
            a.wrapping_sub(b).wrapping_sub(c) >> 3
        })
    }
}

/// The level of the build itself.
#[derive(Clone, Copy)]
pub struct Scalar;

impl Level for Scalar {
    #[inline(never)]
    fn apart<R>(self, f: impl FnOnce() -> R) -> R {
        f()
    }
}

#[cfg(target_arch = "x86_64")]
pub use x86::{Avx2, Sse42};

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;

    /// SSE4.2 with the SSE4.1 and SSSE3 it extends.
    #[derive(Clone, Copy)]
    pub struct Sse42(());

    /// AVX2 with the levels it extends.
    #[derive(Clone, Copy)]
    pub struct Avx2(());

    impl Sse42 {
        /// # Safety
        ///
        /// The CPU has SSE4.2, SSE4.1, SSSE3, and SSE3.
        pub unsafe fn new() -> Sse42 {
            Sse42(())
        }
    }

    impl Avx2 {
        /// # Safety
        ///
        /// The CPU has AVX2, AVX, SSE4.2, SSE4.1, SSSE3, and SSE3.
        pub unsafe fn new() -> Avx2 {
            Avx2(())
        }
    }

    impl Level for Sse42 {
        #[inline(always)]
        fn apart<R>(self, f: impl FnOnce() -> R) -> R {
            #[target_feature(enable = "sse4.2")]
            #[inline(never)]
            fn call<R>(f: impl FnOnce() -> R) -> R {
                f()
            }
            // SAFETY: `self` proves that the CPU has the level.
            unsafe { call(f) }
        }

        #[inline(always)]
        fn axes(self, points: [[i32; 2]; 4]) -> [[i32; 4]; 2] {
            axes(points)
        }

        #[inline(always)]
        fn float(self, v: [i32; 4]) -> [f64; 4] {
            float(v)
        }

        #[inline(always)]
        fn block<const EVEN_ODD: bool>(
            self,
            cells: &mut [i32; BLOCK],
            sums: &mut [i32; ROWS],
            out: &mut [u8],
            stride: usize,
        ) {
            assert!(7 * stride + 8 <= out.len());
            // SAFETY: `self` proves that the CPU has the level. A column's
            // half and the sums' are 4 `i32`s of their arrays, and `out`
            // holds 8 rows of 8 bytes.
            unsafe {
                // Four rows at a time.
                for half in 0..2 {
                    let sums: *mut __m128i = sums.as_mut_ptr().add(4 * half).cast();
                    let mut sum = _mm_loadu_si128(sums);
                    // Two columns each, as 16 bits a pixel.
                    let mut columns = [_mm_setzero_si128(); 4];
                    for (i, two) in columns.iter_mut().enumerate() {
                        let mut covers = [_mm_setzero_si128(); 2];
                        for (j, cover) in covers.iter_mut().enumerate() {
                            let cells = cells.as_mut_ptr().add((2 * i + j) * ROWS + 4 * half);
                            sum = _mm_add_epi32(sum, _mm_loadu_si128(cells.cast()));
                            _mm_storeu_si128(cells.cast(), _mm_setzero_si128());
                            *cover = if EVEN_ODD {
                                _mm_srai_epi32::<15>(_mm_slli_epi32::<15>(sum))
                            } else {
                                sum
                            };
                            *cover = _mm_min_epu32(_mm_abs_epi32(*cover), _mm_set1_epi32(65_535));
                        }
                        // (v × 510 / 65.536 + 1) / 2.
                        *two = _mm_packus_epi32(covers[0], covers[1]);
                        *two = _mm_mulhi_epu16(*two, _mm_set1_epi16(510));
                        *two = _mm_avg_epu16(*two, _mm_setzero_si128());
                    }
                    _mm_storeu_si128(sums, sum);
                    // Columns 0 to 3 and 4 to 7, a row's bytes together.
                    let rows = _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
                    let left = _mm_shuffle_epi8(_mm_packus_epi16(columns[0], columns[1]), rows);
                    let right = _mm_shuffle_epi8(_mm_packus_epi16(columns[2], columns[3]), rows);
                    let out = out.as_mut_ptr().add(4 * half * stride);
                    two_rows(_mm_unpacklo_epi32(left, right), out, stride);
                    two_rows(_mm_unpackhi_epi32(left, right), out.add(2 * stride), stride);
                }
            }
        }

        #[inline(always)]
        fn pieces(self, time: [f64; 2], whole: [f64; 2], minus: [f64; 2]) -> [i32; 2] {
            // SAFETY: `self` proves that the CPU has SSE4.1.
            unsafe { pieces(time, whole, minus) }
        }
    }

    impl Level for Avx2 {
        #[inline(always)]
        fn apart<R>(self, f: impl FnOnce() -> R) -> R {
            #[target_feature(enable = "avx2")]
            #[inline(never)]
            fn call<R>(f: impl FnOnce() -> R) -> R {
                f()
            }
            // SAFETY: `self` proves that the CPU has the level.
            unsafe { call(f) }
        }

        #[inline(always)]
        fn axes(self, points: [[i32; 2]; 4]) -> [[i32; 4]; 2] {
            axes(points)
        }

        /// As in SSE4.2, rows 0 to 3 in each vector's lower half and 4 to 7
        /// in its upper.
        #[inline(always)]
        fn block<const EVEN_ODD: bool>(
            self,
            cells: &mut [i32; BLOCK],
            sums: &mut [i32; ROWS],
            out: &mut [u8],
            stride: usize,
        ) {
            assert!(7 * stride + 8 <= out.len());
            // SAFETY: `self` proves that the CPU has the level. A column and
            // the sums are 8 `i32`s of their arrays, and `out` holds 8 rows
            // of 8 bytes.
            unsafe {
                let sums: *mut __m256i = sums.as_mut_ptr().cast();
                let mut sum = _mm256_loadu_si256(sums);
                let mut columns = [_mm256_setzero_si256(); 4];
                for (i, two) in columns.iter_mut().enumerate() {
                    let mut covers = [_mm256_setzero_si256(); 2];
                    for (j, cover) in covers.iter_mut().enumerate() {
                        let cells = cells.as_mut_ptr().add((2 * i + j) * ROWS);
                        sum = _mm256_add_epi32(sum, _mm256_loadu_si256(cells.cast()));
                        _mm256_storeu_si256(cells.cast(), _mm256_setzero_si256());
                        *cover = if EVEN_ODD {
                            _mm256_srai_epi32::<15>(_mm256_slli_epi32::<15>(sum))
                        } else {
                            sum
                        };
                        *cover =
                            _mm256_min_epu32(_mm256_abs_epi32(*cover), _mm256_set1_epi32(65_535));
                    }
                    *two = _mm256_packus_epi32(covers[0], covers[1]);
                    *two = _mm256_mulhi_epu16(*two, _mm256_set1_epi16(510));
                    *two = _mm256_avg_epu16(*two, _mm256_setzero_si256());
                }
                _mm256_storeu_si256(sums, sum);
                let rows = _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
                let rows = _mm256_broadcastsi128_si256(rows);
                let left = _mm256_shuffle_epi8(_mm256_packus_epi16(columns[0], columns[1]), rows);
                let right = _mm256_shuffle_epi8(_mm256_packus_epi16(columns[2], columns[3]), rows);
                let (a, b) = (
                    _mm256_unpacklo_epi32(left, right),
                    _mm256_unpackhi_epi32(left, right),
                );
                let out = out.as_mut_ptr();
                two_rows(_mm256_castsi256_si128(a), out, stride);
                two_rows(_mm256_castsi256_si128(b), out.add(2 * stride), stride);
                two_rows(
                    _mm256_extracti128_si256::<1>(a),
                    out.add(4 * stride),
                    stride,
                );
                two_rows(
                    _mm256_extracti128_si256::<1>(b),
                    out.add(6 * stride),
                    stride,
                );
            }
        }

        #[inline(always)]
        fn pieces(self, time: [f64; 2], whole: [f64; 2], minus: [f64; 2]) -> [i32; 2] {
            // SAFETY: `self` proves that the CPU has SSE4.1.
            unsafe { pieces(time, whole, minus) }
        }
    }

    /// [`Level::axes`]. O(1).
    #[inline(always)]
    fn axes(points: [[i32; 2]; 4]) -> [[i32; 4]; 2] {
        // SAFETY: all of them are 32 bytes of any value; every x86-64 CPU
        // has SSE2.
        unsafe {
            let [a, b]: [__m128; 2] = std::mem::transmute(points);
            std::mem::transmute([
                _mm_shuffle_ps::<0b10_00_10_00>(a, b),
                _mm_shuffle_ps::<0b11_01_11_01>(a, b),
            ])
        }
    }

    /// [`Level::float`]. O(1).
    #[inline(always)]
    fn float(v: [i32; 4]) -> [f64; 4] {
        // SAFETY: arrays of the same sizes; every x86-64 CPU has SSE2.
        unsafe {
            let v: __m128i = std::mem::transmute(v);
            let high = _mm_shuffle_epi32::<0b11_10>(v);
            std::mem::transmute([_mm_cvtepi32_pd(v), _mm_cvtepi32_pd(high)])
        }
    }

    /// Writes a vector's halves to 8 bytes each, `stride` bytes apart. O(1).
    ///
    /// # Safety
    ///
    /// 8 bytes at `out` and `stride` bytes on may be written.
    #[inline(always)]
    unsafe fn two_rows(two: __m128i, out: *mut u8, stride: usize) {
        // SAFETY: the caller's; every x86-64 CPU has SSE2.
        unsafe {
            _mm_storel_pd(out.cast(), _mm_castsi128_pd(two));
            _mm_storeh_pd(out.add(stride).cast(), _mm_castsi128_pd(two));
        }
    }

    /// [`Level::pieces`]. O(1).
    ///
    /// # Safety
    ///
    /// The CPU has SSE4.1.
    #[inline(always)]
    unsafe fn pieces(time: [f64; 2], whole: [f64; 2], minus: [f64; 2]) -> [i32; 2] {
        // SAFETY: the caller's.
        unsafe {
            let [time, whole, minus] = [time, whole, minus].map(|v| _mm_set_pd(v[1], v[0]));
            let floor_256 = |v| _mm_floor_pd(_mm_mul_pd(v, _mm_set1_pd(256.0)));
            let below = _mm_floor_pd(minus);
            let short = _mm_sub_pd(minus, below);
            let fine = _mm_mul_pd(floor_256(_mm_sub_pd(time, whole)), floor_256(short));
            let a = _mm_sub_pd(_mm_set1_pd(QUARTERS + 1.0), _mm_mul_pd(below, time));
            let b = _mm_add_pd(_mm_set1_pd(QUARTERS), _mm_mul_pd(whole, short));
            let c = _mm_add_pd(_mm_add_pd(fine, _mm_set1_pd(0.5)), _mm_set1_pd(COARSE));
            let [a, b, c] = [a, b, c].map(|v| _mm_castpd_si128(v));
            let areas = _mm_srai_epi32::<3>(_mm_sub_epi32(_mm_sub_epi32(a, b), c));
            [_mm_cvtsi128_si32(areas), _mm_extract_epi32::<2>(areas)]
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub use aarch64::Neon;

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod aarch64 {
    use super::*;
    use std::arch::aarch64::*;

    /// NEON, in a build that enables it for every function.
    #[derive(Clone, Copy)]
    pub struct Neon;

    impl Level for Neon {
        #[inline(never)]
        fn apart<R>(self, f: impl FnOnce() -> R) -> R {
            f()
        }

        #[inline(always)]
        fn block<const EVEN_ODD: bool>(
            self,
            cells: &mut [i32; BLOCK],
            sums: &mut [i32; ROWS],
            out: &mut [u8],
            stride: usize,
        ) {
            assert!(7 * stride + 8 <= out.len());
            // SAFETY: the build enables NEON. A column's half and the sums'
            // are 4 `i32`s of their arrays, and `out` holds 8 rows of 8
            // bytes.
            unsafe {
                let mut halves = [0, 4].map(|half| vld1q_s32(sums.as_ptr().add(half)));
                let columns: [uint8x8_t; 8] = std::array::from_fn(|x| {
                    let [a, b]: [uint32x4_t; 2] = std::array::from_fn(|i| {
                        let cells = cells.as_mut_ptr().add(x * ROWS + 4 * i);
                        halves[i] = vaddq_s32(halves[i], vld1q_s32(cells));
                        vst1q_s32(cells, vdupq_n_s32(0));
                        let cover = if EVEN_ODD {
                            vshrq_n_s32::<15>(vshlq_n_s32::<15>(halves[i]))
                        } else {
                            halves[i]
                        };
                        // Narrowed, it stops at 65.535.
                        let cover = vqmovn_u32(vreinterpretq_u32_s32(vabsq_s32(cover)));
                        vmull_n_u16(cover, 255)
                    });
                    vmovn_u16(vcombine_u16(vrshrn_n_u32::<16>(a), vrshrn_n_u32::<16>(b)))
                });
                vst1q_s32(sums.as_mut_ptr(), halves[0]);
                vst1q_s32(sums.as_mut_ptr().add(4), halves[1]);
                // Interleaved three times, 8 columns of 8 are 8 rows of 8.
                let [a, b, c, d]: [uint8x8x2_t; 4] =
                    std::array::from_fn(|i| vzip_u8(columns[i], columns[i + 4]));
                let halves = [(a.0, b.0, c.0, d.0), (a.1, b.1, c.1, d.1)];
                let out = out.as_mut_ptr();
                for (half, (a, b, c, d)) in halves.into_iter().enumerate() {
                    let (even, odd) = (vzip_u8(a, c), vzip_u8(b, d));
                    let rows = [vzip_u8(even.0, odd.0), vzip_u8(even.1, odd.1)];
                    for (two, rows) in rows.into_iter().enumerate() {
                        let out = out.add((4 * half + 2 * two) * stride);
                        vst1_u8(out, rows.0);
                        vst1_u8(out.add(stride), rows.1);
                    }
                }
            }
        }
    }
}
