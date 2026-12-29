//! Eight lanes in a vector of AVX2.

use super::*;
use std::arch::x86_64::*;

/// The pixels of a vector of changes.
const HALF: usize = RUN / 2;

/// Every bit of as many as are asked for, and none of the others.
static OWN: [i16; 2 * HALF] = {
    let mut own = [0; 2 * HALF];
    let mut i = 0;
    while i < HALF {
        own[i] = -1;
        i += 1;
    }
    own
};

/// AVX2 with the levels it extends.
#[derive(Clone, Copy)]
pub struct Avx2(());

/// Eight `f32`, made only with an [`Avx2`].
#[derive(Clone, Copy)]
pub struct F(__m256);

/// Eight `i32`, made only with an [`Avx2`].
#[derive(Clone, Copy)]
pub struct I(__m256i);

impl Avx2 {
    /// # Safety
    ///
    /// The CPU has AVX2 and what it implies.
    pub unsafe fn new() -> Avx2 {
        Avx2(())
    }
}

/// Methods of one vector.
macro_rules! one {
    ($type:ident -> $to:ty: $($name:ident $f:expr;)*) => { $(
        #[inline(always)]
        fn $name(self) -> $to {
            // SAFETY: a value of the type proves that the CPU has AVX2,
            // and a vector and an array are 32 bytes of any value.
            #[allow(clippy::redundant_closure_call)]
            unsafe { $f(self.0) }
        }
    )* };
}
/// Methods of two vectors.
macro_rules! both {
    ($type:ident: $($name:ident $f:expr;)*) => { $(
        #[inline(always)]
        fn $name(self, other: Self) -> Self {
            // SAFETY: a value of the type proves that the CPU has AVX2.
            #[allow(clippy::redundant_closure_call)]
            unsafe { $type($f(self.0, other.0)) }
        }
    )* };
}
/// Operators of two vectors, each an instruction.
macro_rules! operators {
    ($type:ident: $($operator:ident $name:ident $f:ident;)*) => { $(
        impl $operator for $type {
            type Output = $type;
            both! { $type: $name $f; }
        }
    )* };
}
operators! { F:
    Add add _mm256_add_ps;
    Sub sub _mm256_sub_ps;
    Mul mul _mm256_mul_ps;
    Div div _mm256_div_ps;
    BitAnd bitand _mm256_and_ps;
    BitOr bitor _mm256_or_ps;
    BitXor bitxor _mm256_xor_ps;
}
operators! { I:
    Add add _mm256_add_epi32;
    Sub sub _mm256_sub_epi32;
    Mul mul _mm256_mullo_epi32;
    BitAnd bitand _mm256_and_si256;
    BitOr bitor _mm256_or_si256;
    BitXor bitxor _mm256_xor_si256;
}

impl VertFloats for F {
    type I = I;

    both! { F:
        min _mm256_min_ps;
        max _mm256_max_ps;
        less _mm256_cmp_ps::<_CMP_LT_OQ>;
        at_most _mm256_cmp_ps::<_CMP_LE_OQ>;
        equal _mm256_cmp_ps::<_CMP_EQ_OQ>;
        without |a, mask| _mm256_andnot_ps(mask, a);
    }
    one! { F -> F:
        near |v| F(_mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(v));
        sqrt |v| F(_mm256_sqrt_ps(v));
    }
    one! { F -> u32: signs |v| _mm256_movemask_ps(v) as u32; }
    one! { F -> I:
        whole |v| I(_mm256_cvtps_epi32(v));
        bits |v| I(_mm256_castps_si256(v));
    }
    #[inline(always)]
    fn or(self, other: F, mask: F) -> F {
        // SAFETY: as in `both`.
        unsafe { F(_mm256_blendv_ps(self.0, other.0, mask.0)) }
    }
}

impl Floats for F {
    both! { F:
        then |a, next| {
            let halves = _mm256_castps_si256(_mm256_permute2f128_ps::<0x21>(a, next));
            _mm256_castsi256_ps(_mm256_alignr_epi8::<4>(halves, _mm256_castps_si256(a)))
        };
        prev |a, before| {
            let halves = _mm256_castps_si256(_mm256_permute2f128_ps::<0x03>(a, before));
            _mm256_castsi256_ps(_mm256_alignr_epi8::<12>(_mm256_castps_si256(a), halves))
        };
    }
    #[inline(always)]
    fn pick(self, lanes: I) -> F {
        // SAFETY: as in `both`.
        unsafe { F(_mm256_permutevar8x32_ps(self.0, lanes.0)) }
    }
    one! { F -> F:
        floor |v| F(_mm256_floor_ps(v));
        ceil |v| F(_mm256_ceil_ps(v));
    }
    one! { F -> [f32; 8]: array |v| std::mem::transmute::<__m256, [f32; 8]>(v); }
}

impl Number for I {
    type Test = I;

    both! { I:
        min _mm256_min_epi32;
        max _mm256_max_epi32;
        above _mm256_cmpgt_epi32;
        // The quotient lies at least 1 / b below the next whole number, and
        // rounding to 24 bits moves it by less.
        over |a, b| {
            let a = _mm256_min_epi32(a, _mm256_set1_epi32(1 << 24));
            let quotient = _mm256_div_ps(_mm256_cvtepi32_ps(a), _mm256_cvtepi32_ps(b));
            _mm256_cvttps_epi32(quotient)
        };
    }
    #[inline(always)]
    fn all(self, value: i32) -> I {
        // SAFETY: as in `both`, here and below.
        unsafe { I(_mm256_set1_epi32(value)) }
    }
    #[inline(always)]
    fn up<const N: i32>(self) -> I {
        // SAFETY: as above.
        unsafe { I(_mm256_slli_epi32::<N>(self.0)) }
    }
    #[inline(always)]
    fn down<const N: i32>(self) -> I {
        // SAFETY: as above.
        unsafe { I(_mm256_srai_epi32::<N>(self.0)) }
    }
    #[inline(always)]
    fn or(self, other: I, mask: I) -> I {
        // SAFETY: as above.
        unsafe { I(_mm256_blendv_epi8(self.0, other.0, mask.0)) }
    }
}

impl Bits for I {
    both! { I:
        up_by _mm256_sllv_epi32;
    }
    #[inline(always)]
    fn every(self, test: I) -> I {
        test
    }
}

impl Ints for I {
    both! { I:
        equal _mm256_cmpeq_epi32;
        without |a, mask| _mm256_andnot_si256(mask, a);
        pick _mm256_permutevar8x32_epi32;
    }
    one! { I -> u32: signs |v| _mm256_movemask_ps(_mm256_castsi256_ps(v)) as u32; }
    one! { I -> [i32; 8]: array |v| std::mem::transmute::<__m256i, [i32; 8]>(v); }
}

/// Four rows of four as columns, in each half.
///
/// # Safety
///
/// The CPU has AVX2.
#[inline(always)]
unsafe fn four([a, b, c, d]: [__m256; 4]) -> [__m256; 4] {
    // SAFETY: the caller's.
    unsafe {
        let low = [_mm256_unpacklo_ps(a, b), _mm256_unpacklo_ps(c, d)];
        let high = [_mm256_unpackhi_ps(a, b), _mm256_unpackhi_ps(c, d)];
        // The first two of each four of two vectors, and the last two.
        [
            _mm256_shuffle_ps::<0b01_00_01_00>(low[0], low[1]),
            _mm256_shuffle_ps::<0b11_10_11_10>(low[0], low[1]),
            _mm256_shuffle_ps::<0b01_00_01_00>(high[0], high[1]),
            _mm256_shuffle_ps::<0b11_10_11_10>(high[0], high[1]),
        ]
    }
}

/// Eight rows of 32 bytes as columns.
///
/// # Safety
///
/// The CPU has AVX2, and the rows can be read.
#[inline(always)]
unsafe fn columns_of(rows: [*const f32; 8]) -> [__m256; 8] {
    // SAFETY: the caller's; the halves of a row are four values each.
    unsafe {
        let half = |row: usize, from: usize| {
            let load = |row: usize| _mm_loadu_ps(rows[row].add(from));
            _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(load(row)), load(row + 4))
        };
        let [a, b, c, d] = four([half(0, 0), half(1, 0), half(2, 0), half(3, 0)]);
        let [e, f, g, h] = four([half(0, 4), half(1, 4), half(2, 4), half(3, 4)]);
        [a, b, c, d, e, f, g, h]
    }
}

/// Eight columns as rows.
///
/// # Safety
///
/// The CPU has AVX2.
#[inline(always)]
unsafe fn rows_of([a, b, c, d, e, f, g, h]: [__m256; 8]) -> [__m256; 8] {
    // SAFETY: the caller's.
    unsafe {
        let (left, right) = (four([a, b, c, d]), four([e, f, g, h]));
        let low = |i: usize| _mm256_permute2f128_ps::<0x20>(left[i], right[i]);
        let high = |i: usize| _mm256_permute2f128_ps::<0x31>(left[i], right[i]);
        [
            low(0),
            low(1),
            low(2),
            low(3),
            high(0),
            high(1),
            high(2),
            high(3),
        ]
    }
}

/// Local 16-lane prefix sums of `v` starting from 0 and the broadcast sum of
/// all 16 lanes, independent of the incoming carry so consecutive chunks chain
/// in one cycle. O(1).
///
/// # Safety
///
/// The CPU has AVX2.
#[inline(always)]
unsafe fn prefix_of(v: __m256i) -> (__m256i, __m256i) {
    // SAFETY: the caller's.
    unsafe {
        let last = _mm256_set1_epi16(0x0f0e);
        let v = _mm256_add_epi16(v, _mm256_slli_si256::<2>(v));
        let v = _mm256_add_epi16(v, _mm256_slli_si256::<4>(v));
        let v = _mm256_add_epi16(v, _mm256_slli_si256::<8>(v));
        // The lower half's last to all of the upper half.
        let low = _mm256_permute2x128_si256::<0x08>(v, v);
        let v = _mm256_add_epi16(v, _mm256_shuffle_epi8(low, last));
        let high = _mm256_permute4x64_epi64::<0xff>(v);
        (v, _mm256_shuffle_epi8(high, last))
    }
}

/// Branchless [`Lanes::light`] of 16 already-loaded changes, updating the
/// running sum, greatest magnitude, and (when `UPDATE_LIGHT`) cached solid
/// light vector. Eliminates per-chunk `testz` branch mispredictions on dense
/// edge crossings. O(1).
///
/// # Safety
///
/// The CPU has AVX2.
#[inline(always)]
unsafe fn half_loaded<const EVEN_ODD: bool, const KEEP: bool, const UPDATE_LIGHT: bool>(
    [sum, light, most]: &mut [__m256i; 3],
    changes: __m256i,
    image: &mut [i16; HALF],
    out: &mut [u8; HALF],
) {
    let (image, out) = (image.as_mut_ptr().cast(), out.as_mut_ptr().cast());
    // SAFETY: the caller's; that is a vector of changes and half a one of light.
    unsafe {
        let (local, total) = prefix_of(changes);
        let before = *sum;
        let sums = _mm256_add_epi16(local, before);
        *sum = _mm256_add_epi16(before, total);
        let left = if KEEP { sums } else { _mm256_setzero_si256() };
        _mm256_storeu_si256(image, left);
        // [`shade`], 255 for all that is more.
        let sums = if EVEN_ODD {
            let two = 2 * ONE as i16;
            let part = _mm256_and_si256(sums, _mm256_set1_epi16(two - 1));
            _mm256_min_epi16(part, _mm256_sub_epi16(_mm256_set1_epi16(two), part))
        } else {
            let sums = _mm256_abs_epi16(sums);
            *most = _mm256_max_epu16(*most, sums);
            sums
        };
        let some = _mm256_mulhrs_epi16(sums, _mm256_set1_epi16(255 * 32));
        let some = _mm256_permute4x64_epi64::<0b10_10_10_00>(_mm256_packus_epi16(some, some));
        _mm_storeu_si128(out, _mm256_castsi256_si128(some));
        if UPDATE_LIGHT {
            *light = _mm256_shuffle_epi8(some, _mm256_set1_epi8(15));
        }
    }
}

/// Branchless [`Lanes::light`] of 32 already-loaded changes (two 16-pixel
/// halves), packing all 32 output bytes in one `vpackuswb` + 32-byte store.
/// O(1).
///
/// # Safety
///
/// The CPU has AVX2.
#[inline(always)]
unsafe fn pair_loaded<const EVEN_ODD: bool, const KEEP: bool, const UPDATE_LIGHT: bool>(
    [sum, light, most]: &mut [__m256i; 3],
    a: __m256i,
    b: __m256i,
    img_a: &mut [i16; HALF],
    img_b: &mut [i16; HALF],
    out_ptr: *mut __m256i,
) {
    // SAFETY: the caller's; two vectors of changes and one 32-byte vector of light.
    unsafe {
        let (local_a, tot_a) = prefix_of(a);
        let (local_b, tot_b) = prefix_of(b);
        let before = *sum;
        let sums_a = _mm256_add_epi16(local_a, before);
        let mid = _mm256_add_epi16(before, tot_a);
        let sums_b = _mm256_add_epi16(local_b, mid);
        *sum = _mm256_add_epi16(mid, tot_b);
        if KEEP {
            _mm256_storeu_si256(img_a.as_mut_ptr().cast(), sums_a);
            _mm256_storeu_si256(img_b.as_mut_ptr().cast(), sums_b);
        } else {
            let zero = _mm256_setzero_si256();
            _mm256_storeu_si256(img_a.as_mut_ptr().cast(), zero);
            _mm256_storeu_si256(img_b.as_mut_ptr().cast(), zero);
        }
        let scale = _mm256_set1_epi16(255 * 32);
        let (sa, sb) = if EVEN_ODD {
            let two = _mm256_set1_epi16(2 * ONE as i16);
            let mask = _mm256_set1_epi16(2 * ONE as i16 - 1);
            let pa = _mm256_and_si256(sums_a, mask);
            let pb = _mm256_and_si256(sums_b, mask);
            (
                _mm256_min_epi16(pa, _mm256_sub_epi16(two, pa)),
                _mm256_min_epi16(pb, _mm256_sub_epi16(two, pb)),
            )
        } else {
            let aa = _mm256_abs_epi16(sums_a);
            let ab = _mm256_abs_epi16(sums_b);
            *most = _mm256_max_epu16(*most, _mm256_max_epu16(aa, ab));
            (aa, ab)
        };
        let ba = _mm256_mulhrs_epi16(sa, scale);
        let bb = _mm256_mulhrs_epi16(sb, scale);
        let packed = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packus_epi16(ba, bb));
        _mm256_storeu_si256(out_ptr, packed);
        if UPDATE_LIGHT {
            let hi = _mm256_permute2x128_si256::<0x11>(packed, packed);
            *light = _mm256_shuffle_epi8(hi, _mm256_set1_epi8(15));
        }
    }
}

/// [`pair_loaded`] of 32 pixels: skips 32 unchanged pixels at once, and
/// resolves active blocks branchlessly 32 pixels at a time from the already-loaded
/// vectors. O(1).
///
/// # Safety
///
/// The CPU has AVX2.
#[inline(always)]
unsafe fn two_halves<const EVEN_ODD: bool, const KEEP: bool>(
    last: &mut [__m256i; 3],
    images: &mut [[i16; HALF]; 2],
    outs: &mut [[u8; HALF]; 2],
) {
    // SAFETY: the caller's; they are two vectors of changes and one of light.
    unsafe {
        let a = _mm256_loadu_si256(images[0].as_ptr().cast());
        let b = _mm256_loadu_si256(images[1].as_ptr().cast());
        let all = _mm256_or_si256(a, b);
        let out = outs.as_mut_ptr().cast::<__m256i>();
        if _mm256_testz_si256(all, all) != 0 {
            if KEEP {
                let sum = last[0];
                _mm256_storeu_si256(images[0].as_mut_ptr().cast(), sum);
                _mm256_storeu_si256(images[1].as_mut_ptr().cast(), sum);
            }
            _mm256_storeu_si256(out, last[1]);
            return;
        }
        let [i0, i1] = images;
        pair_loaded::<EVEN_ODD, KEEP, true>(last, a, b, i0, i1, out);
    }
}

/// [`pair_loaded`] of 64 pixels: skips 64 unchanged pixels in one check (for
/// both `KEEP == false` and `KEEP == true`), skips any empty 32-pixel half
/// within an active block, and resolves active 32-pixel pairs branchlessly
/// from the already-loaded vectors. O(1).
///
/// # Safety
///
/// The CPU has AVX2.
#[inline(always)]
unsafe fn four_halves<const EVEN_ODD: bool, const KEEP: bool>(
    last: &mut [__m256i; 3],
    images: &mut [[i16; HALF]; 4],
    outs: &mut [[u8; HALF]; 4],
) {
    // SAFETY: the caller's; they are four vectors of changes and two of light.
    unsafe {
        let a = _mm256_loadu_si256(images[0].as_ptr().cast());
        let b = _mm256_loadu_si256(images[1].as_ptr().cast());
        let c = _mm256_loadu_si256(images[2].as_ptr().cast());
        let d = _mm256_loadu_si256(images[3].as_ptr().cast());
        let ab = _mm256_or_si256(a, b);
        let cd = _mm256_or_si256(c, d);
        let all = _mm256_or_si256(ab, cd);
        let out = outs.as_mut_ptr().cast::<__m256i>();
        if _mm256_testz_si256(all, all) != 0 {
            if KEEP {
                let sum = last[0];
                _mm256_storeu_si256(images[0].as_mut_ptr().cast(), sum);
                _mm256_storeu_si256(images[1].as_mut_ptr().cast(), sum);
                _mm256_storeu_si256(images[2].as_mut_ptr().cast(), sum);
                _mm256_storeu_si256(images[3].as_mut_ptr().cast(), sum);
            }
            _mm256_storeu_si256(out, last[1]);
            _mm256_storeu_si256(out.add(1), last[1]);
            return;
        }
        let [i0, i1, i2, i3] = images;
        if _mm256_testz_si256(ab, ab) != 0 {
            if KEEP {
                let sum = last[0];
                _mm256_storeu_si256(i0.as_mut_ptr().cast(), sum);
                _mm256_storeu_si256(i1.as_mut_ptr().cast(), sum);
            }
            _mm256_storeu_si256(out, last[1]);
            pair_loaded::<EVEN_ODD, KEEP, true>(last, c, d, i2, i3, out.add(1));
        } else if _mm256_testz_si256(cd, cd) != 0 {
            pair_loaded::<EVEN_ODD, KEEP, true>(last, a, b, i0, i1, out);
            if KEEP {
                let sum = last[0];
                _mm256_storeu_si256(i2.as_mut_ptr().cast(), sum);
                _mm256_storeu_si256(i3.as_mut_ptr().cast(), sum);
            }
            _mm256_storeu_si256(out.add(1), last[1]);
        } else {
            pair_loaded::<EVEN_ODD, KEEP, false>(last, a, b, i0, i1, out);
            pair_loaded::<EVEN_ODD, KEEP, true>(last, c, d, i2, i3, out.add(1));
        }
    }
}

impl Vertical for Avx2 {
    type F = F;
    type I = I;

    #[inline(always)]
    fn all(self, value: f32) -> F {
        // SAFETY: `self` proves that the CPU has the level.
        unsafe { F(_mm256_set1_ps(value)) }
    }
    #[inline(always)]
    fn wholes(self, value: i32) -> I {
        // SAFETY: as above.
        unsafe { I(_mm256_set1_epi32(value)) }
    }
    #[inline(always)]
    fn floats(self, values: I) -> F {
        // SAFETY: as above.
        unsafe { F(_mm256_cvtepi32_ps(values.0)) }
    }
}

impl Lanes for Avx2 {
    type Perm = I;
    const FAST_PERMUTE: bool = true;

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
    fn perm(self, lanes: I) -> I {
        lanes
    }
    #[inline(always)]
    fn pick_f(self, v: F, perm: I) -> F {
        v.pick(perm)
    }
    #[inline(always)]
    fn pick_i(self, v: I, perm: I) -> I {
        v.pick(perm)
    }
    #[inline(always)]
    fn deinterleave(self, lo: &[f32; 8], hi: &[f32; 8]) -> [F; 2] {
        // SAFETY: as above, of two eight-float chunks.
        unsafe {
            let (a, b) = (_mm256_loadu_ps(lo.as_ptr()), _mm256_loadu_ps(hi.as_ptr()));
            let x = _mm256_castsi256_ps(_mm256_permute4x64_epi64::<0b11_01_10_00>(
                _mm256_castps_si256(_mm256_shuffle_ps::<0x88>(a, b)),
            ));
            let y = _mm256_castsi256_ps(_mm256_permute4x64_epi64::<0b11_01_10_00>(
                _mm256_castps_si256(_mm256_shuffle_ps::<0xDD>(a, b)),
            ));
            [F(x), F(y)]
        }
    }
    #[inline(always)]
    fn load(self, values: &[f32; 8]) -> F {
        // SAFETY: as above, of eight values.
        unsafe { F(_mm256_loadu_ps(values.as_ptr())) }
    }
    #[inline(always)]
    fn load_wholes(self, values: &[i32; 8]) -> I {
        // SAFETY: as above.
        unsafe { I(_mm256_loadu_si256(values.as_ptr().cast())) }
    }
    #[inline(always)]
    fn columns(self, rows: [&[f32; 8]; 8]) -> [F; 8] {
        // SAFETY: as above, of rows that are there.
        unsafe { map(columns_of(map(rows, |row| row.as_ptr())), F) }
    }
    #[inline(always)]
    fn whole_columns(self, rows: [&[i32; 8]; 8]) -> [I; 8] {
        // SAFETY: as above; both are 32 bits of any value.
        unsafe {
            map(columns_of(map(rows, |row| row.as_ptr().cast())), |v| {
                I(_mm256_castps_si256(v))
            })
        }
    }
    #[inline(always)]
    fn rows(self, columns: [F; 8]) -> [[f32; 8]; 8] {
        // SAFETY: as above; a vector and a row are 32 bytes of any value.
        unsafe { std::mem::transmute(rows_of(map(columns, |v| v.0))) }
    }
    #[inline(always)]
    fn whole_rows(self, columns: [I; 8]) -> [[i32; 8]; 8] {
        // SAFETY: as above.
        unsafe { std::mem::transmute(rows_of(map(columns, |v| _mm256_castsi256_ps(v.0)))) }
    }
    #[inline(always)]
    fn first(self, some: u32) -> I {
        // SAFETY: as above; a row of the table is 8 bytes.
        unsafe {
            I(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                FIRST[some as usize % 256].as_ptr().cast(),
            )))
        }
    }
    #[inline(always)]
    fn narrow(self, [a, b, c, d]: [I; 4]) -> [[u8; 8]; 4] {
        // SAFETY: as above; a vector and four rows are 32 bytes of any value.
        unsafe {
            let halves = (_mm256_packs_epi32(a.0, b.0), _mm256_packs_epi32(c.0, d.0));
            let bytes = _mm256_packus_epi16(halves.0, halves.1);
            let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
            std::mem::transmute(_mm256_permutevar8x32_epi32(bytes, order))
        }
    }
    #[inline(always)]
    fn near(self, rows: &[u8], n: usize, mut found: impl FnMut(usize, usize, u32)) {
        let long = rows.len() / 4;
        assert!(long >= n + n / 2 + 32);
        let base = rows.as_ptr();
        for from in (0..n).step_by(32) {
            let some = u32::MAX >> 32_usize.saturating_sub(n - from);
            // SAFETY: as above; `from` is below n and `far` at most n / 2, so 32
            // bytes from both together on are in a row.
            unsafe {
                let own0 = _mm256_loadu_si256(base.add(from).cast());
                let own1 = _mm256_loadu_si256(base.add(long + from).cast());
                let own2 = _mm256_loadu_si256(base.add(2 * long + from).cast());
                let own3 = _mm256_loadu_si256(base.add(3 * long + from).cast());
                let ff = _mm256_set1_epi8(-1);
                for far in 2..=n / 2 {
                    let at = from + far;
                    let s0 = _mm256_adds_epu8(own2, _mm256_loadu_si256(base.add(at).cast()));
                    let s1 = _mm256_adds_epu8(own3, _mm256_loadu_si256(base.add(long + at).cast()));
                    let s2 =
                        _mm256_adds_epu8(own0, _mm256_loadu_si256(base.add(2 * long + at).cast()));
                    let s3 =
                        _mm256_adds_epu8(own1, _mm256_loadu_si256(base.add(3 * long + at).cast()));
                    let all = _mm256_max_epu8(_mm256_max_epu8(s0, s1), _mm256_max_epu8(s2, s3));
                    let apart = _mm256_cmpeq_epi8(all, ff);
                    let near = !(_mm256_movemask_epi8(apart) as u32) & some;
                    if near != 0 {
                        found(from, far, near);
                    }
                }
            }
        }
    }
    #[inline(always)]
    fn same(self, values: I) -> F {
        // SAFETY: as above.
        unsafe { F(_mm256_castsi256_ps(values.0)) }
    }
    #[inline(always)]
    fn change(self, image: &mut [i16], places: I, [a, b, c]: [I; 3]) {
        let last = (image.len() - PAST) as i32;
        // SAFETY: as above; a place is at most `last`, from which `PAST`
        // changes, 8 bytes of any value, are in the image, and as many are
        // read from what holds 8 for each lane.
        unsafe {
            let places = I(_mm256_min_epu32(places.0, _mm256_set1_epi32(last))).array();
            let two = _mm256_blend_epi16::<0b1010_1010>(a.0, _mm256_slli_epi32::<16>(b.0));
            let third = _mm256_blend_epi16::<0b1010_1010>(c.0, _mm256_setzero_si256());
            let (low, high) = (
                _mm256_unpacklo_epi32(two, third),
                _mm256_unpackhi_epi32(two, third),
            );
            let changes: [[i16; 4]; 8] = std::mem::transmute([low, high]);
            let image = image.as_mut_ptr();
            for (lane, i) in [0, 1, 4, 5, 2, 3, 6, 7].into_iter().enumerate() {
                let pixels = image.add(places[i] as u32 as usize).cast();
                let change = _mm_loadl_epi64(changes.as_ptr().add(lane).cast());
                _mm_storel_epi64(pixels, _mm_add_epi16(change, _mm_loadl_epi64(pixels)));
            }
        }
    }
    #[inline(always)]
    fn change_some(self, image: &mut [i16], places: I, [a, b]: [I; 2], some: u32) {
        let last = (image.len() - PAST) as i32;
        // SAFETY: as above, of two changes, 4 bytes.
        unsafe {
            let places = I(_mm256_min_epu32(places.0, _mm256_set1_epi32(last))).array();
            let two = _mm256_blend_epi16::<0b1010_1010>(a.0, _mm256_slli_epi32::<16>(b.0));
            let changes = I(two).array();
            let image = image.as_mut_ptr();
            if some == 255 {
                for i in 0..8 {
                    let pixels = image.add(places[i] as u32 as usize).cast();
                    let change = _mm_cvtsi32_si128(changes[i]);
                    _mm_storeu_si32(pixels, _mm_add_epi16(change, _mm_loadu_si32(pixels)));
                }
            } else {
                for i in bits(some) {
                    let pixels = image.add(places[i] as u32 as usize).cast();
                    let change = _mm_cvtsi32_si128(changes[i]);
                    _mm_storeu_si32(pixels, _mm_add_epi16(change, _mm_loadu_si32(pixels)));
                }
            }
        }
    }
    #[inline(always)]
    fn change_row(self, image: &mut [i16], base: usize, [a, b]: [I; 2]) {
        assert!(base + 9 <= image.len());
        // SAFETY: AVX2 is available and `base + 9 <= image.len()`.
        unsafe {
            let pack = |v: __m256i| {
                _mm_packs_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v))
            };
            let a16 = pack(a.0);
            let b16 = pack(b.0);
            let delta = _mm_add_epi16(a16, _mm_slli_si128::<2>(b16));
            let ptr = image.as_mut_ptr().add(base).cast::<__m128i>();
            _mm_storeu_si128(ptr, _mm_add_epi16(_mm_loadu_si128(ptr), delta));
            let tail = _mm_extract_epi16::<7>(b16) as i16;
            *image.get_unchecked_mut(base + 8) = image.get_unchecked(base + 8).wrapping_add(tail);
        }
    }
    #[inline(always)]
    fn light<const EVEN_ODD: bool, const KEEP: bool>(
        self,
        image: &mut [[i16; RUN]],
        out: &mut [u8],
    ) -> u16 {
        // The last sum, its light, and the greatest magnitudes.
        // SAFETY: as above, here and below.
        let mut last = [unsafe { _mm256_setzero_si256() }; 3];
        let (out, rest) = out.as_chunks_mut();
        let (whole, more) = image
            .as_flattened_mut()
            .as_chunks_mut()
            .0
            .split_at_mut(out.len());
        let (fours, rest_w) = whole.as_chunks_mut();
        let (out_fours, rest_o) = out.as_chunks_mut();
        for (image, out) in fours.iter_mut().zip(out_fours) {
            // SAFETY: as above.
            unsafe { four_halves::<EVEN_ODD, KEEP>(&mut last, image, out) };
        }
        let (pairs, some) = rest_w.as_chunks_mut();
        let (out_pairs, out) = rest_o.as_chunks_mut();
        for (image, out) in pairs.iter_mut().zip(out_pairs) {
            // SAFETY: as above.
            unsafe { two_halves::<EVEN_ODD, KEEP>(&mut last, image, out) };
        }
        for (image, out) in some.iter_mut().zip(out) {
            // SAFETY: as above.
            unsafe {
                let changes = _mm256_loadu_si256(image.as_ptr().cast());
                half_loaded::<EVEN_ODD, KEEP, false>(&mut last, changes, image, out);
            }
        }
        if let ([image, ..], false) = (more, rest.is_empty()) {
            let mut out = [0; HALF];
            // What is past the last pixel is no sum.
            let pixels = &OWN[HALF - rest.len()..][..HALF];
            // SAFETY: as above; all are 32 bytes of any value.
            unsafe {
                let sums = _mm256_loadu_si256(image.as_ptr().cast());
                let own = _mm256_loadu_si256(pixels.as_ptr().cast());
                let masked = _mm256_and_si256(sums, own);
                half_loaded::<EVEN_ODD, KEEP, false>(&mut last, masked, image, &mut out);
                // Inline 1..15-byte copy avoids a library memcpy call and AVX state transition.
                let n = rest.len();
                let (dst, src) = (rest.as_mut_ptr(), out.as_ptr());
                let mut i = 0;
                if n >= 8 {
                    dst.cast::<u64>()
                        .write_unaligned(src.cast::<u64>().read_unaligned());
                    i = 8;
                }
                if n - i >= 4 {
                    dst.add(i)
                        .cast::<u32>()
                        .write_unaligned(src.add(i).cast::<u32>().read_unaligned());
                    i += 4;
                }
                if n - i >= 2 {
                    dst.add(i)
                        .cast::<u16>()
                        .write_unaligned(src.add(i).cast::<u16>().read_unaligned());
                    i += 2;
                }
                if i < n {
                    *dst.add(i) = *src.add(i);
                }
            }
        }
        if EVEN_ODD {
            return 0;
        }
        // SAFETY: as above; the least of eight is that of all but their bits.
        unsafe {
            let [low, high] = [
                _mm256_castsi256_si128(last[2]),
                _mm256_extracti128_si256::<1>(last[2]),
            ];
            let rest = _mm_xor_si128(_mm_max_epu16(low, high), _mm_set1_epi16(-1));
            !_mm_cvtsi128_si32(_mm_minpos_epu16(rest)) as u16
        }
    }
}
