//! Stack-buffered, 100% bit-exact fast path for small unmarked `NonZero`
//! views (`width * height <= MAX_PIXELS`): runs [`steps::draw`] into a
//! stack `i16` delta buffer and resolves 16 pixels per iteration with an
//! in-register Hillis-Steele AVX2 prefix sum.

use std::arch::x86_64::*;
use std::mem::MaybeUninit;

use super::bands::Bands;
use super::cells::SURE;
use super::lanes;
use super::mixed::Marks;
use super::steps::{self, PAST, Page};
use super::{ONE, Shape};

/// Largest pixel count handled by the stack-buffered small-glyph fast path.
pub(super) const MAX_PIXELS: usize = 1024;

/// Number of `i16` entries on the stack, rounded up to a 16-lane AVX2 vector
/// including [`PAST`] trailing delta slots.
const STACK_CELLS: usize = (MAX_PIXELS + PAST + 15) & !15;

/// Multiplier turning a clamped `0..=1024` coverage sum into
/// `((sum * 255 + 512) >> 10)` via `_mm256_mulhrs_epi16`:
/// `(sum * (255 * 32) + 16384) >> 15 == (sum * 255 + 512) >> 10`.
const SCALE_255: i16 = 255 * 32;

static TAIL_MASK: [i16; 32] = {
    let mut m = [0i16; 32];
    let mut i = 0;
    while i < 16 {
        m[i] = -1;
        i += 1;
    }
    m
};

/// Whether `view` (`[left, top, right, bottom]`) is non-empty and fits within
/// [`MAX_PIXELS`]. O(1).
#[inline(always)]
pub(super) fn fits([left, top, right, bottom]: [i32; 4]) -> bool {
    if right <= left || bottom <= top {
        return false;
    }
    let w = right.wrapping_sub(left) as u32 as usize;
    let h = bottom.wrapping_sub(top) as u32 as usize;
    w.saturating_mul(h) <= MAX_PIXELS
}

/// 32-byte aligned stack buffer for [`draw_avx2`] so zeroing and
/// [`resolve_16`] never split 64-byte cache lines.
#[repr(align(32))]
struct AlignedCells([MaybeUninit<i16>; STACK_CELLS]);

/// Draws a small unmarked `NonZero` shape whose `view == shape.bounds` into
/// tightly packed `out` (`width == stride`), returning whether 16-bit sums are
/// guaranteed sufficient (`most <= SURE * ONE`). Bit-identical to
/// `Drawer::view` + `Avx2::light::<false, false>`.
/// O(p + r + w × h) for p pieces, r rows and columns they pass, and w × h pixels.
///
/// # Safety
///
/// The CPU must support AVX2, `view` must equal `shape.bounds`, satisfy
/// [`fits`], and `out.len() >= width * height`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn draw_avx2(
    shape: &Shape,
    view @ [left, top, right, bottom]: [i32; 4],
    bands: &mut Bands,
    marks: &mut Marks,
    out: &mut [u8],
) -> bool {
    let width = (right - left) as usize;
    let height = (bottom - top) as usize;
    let pixels = width * height;
    let clear = (pixels + PAST).next_multiple_of(16);

    let mut raw = AlignedCells([MaybeUninit::<i16>::uninit(); STACK_CELLS]);
    let ptr = raw.0.as_mut_ptr().cast::<i16>();
    // SAFETY: `raw` is 32-byte aligned and `clear` is a multiple of 16 `i16`s
    // (32 bytes) with `clear <= STACK_CELLS`.
    unsafe { std::ptr::write_bytes(ptr, 0, clear) };
    // SAFETY: `0..clear` was just zero-initialized.
    let image = unsafe { std::slice::from_raw_parts_mut(ptr, clear) };

    // SAFETY: caller guarantees AVX2 support.
    let l = unsafe { lanes::Avx2::new() };
    let place = shape.place(l);
    bands.single([top, bottom]);
    bands.begin(0);
    let mut no_left = Vec::new();
    let mut page = Page {
        view,
        bounds: shape.bounds,
        image: &mut image[..pixels + PAST],
        left: &mut no_left,
    };
    steps::draw::<lanes::Avx2, false>(l, &place, bands, &mut page, marks);

    // SAFETY: `clear` is a multiple of 16 covering `pixels`, and `out.len() >= pixels`.
    let most = unsafe { resolve_16(image.as_ptr(), pixels, out.as_mut_ptr()) };
    i32::from(most) <= SURE * ONE
}

/// One 16-lane Hillis-Steele wrapping `i16` prefix sum, returning 16 packed
/// `NonZero` coverage bytes and the broadcast carry for the next vector.
/// O(1).
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hillis_steele_16(
    d: __m256i,
    carry: __m256i,
    splat_last: __m256i,
    one: __m256i,
    scale: __m256i,
    vmax: &mut __m256i,
) -> (__m128i, __m256i) {
    let s1 = _mm256_add_epi16(d, _mm256_slli_si256::<2>(d));
    let s2 = _mm256_add_epi16(s1, _mm256_slli_si256::<4>(s1));
    let s4 = _mm256_add_epi16(s2, _mm256_slli_si256::<8>(s2));
    let lo_in_hi = _mm256_permute2x128_si256::<0x08>(s4, s4);
    let local = _mm256_add_epi16(s4, _mm256_shuffle_epi8(lo_in_hi, splat_last));
    let pref = _mm256_add_epi16(local, carry);
    let abs = _mm256_abs_epi16(pref);
    *vmax = _mm256_max_epu16(*vmax, abs);
    let cov = _mm256_min_epu16(abs, one);
    let u16_8 = _mm256_mulhrs_epi16(cov, scale);
    let packed = _mm256_packus_epi16(u16_8, u16_8);
    let fixed = _mm256_permute4x64_epi64::<0b11_01_10_00>(packed);
    let total = _mm256_shuffle_epi8(_mm256_permute2x128_si256::<0x11>(local, local), splat_last);
    (
        _mm256_castsi256_si128(fixed),
        _mm256_add_epi16(carry, total),
    )
}

/// Resolves `pixels` row-major `i16` deltas into `NonZero` coverage bytes and
/// returns the greatest unsigned magnitude of any prefix sum.
/// O(p) for p pixels.
#[target_feature(enable = "avx2")]
unsafe fn resolve_16(src: *const i16, pixels: usize, dst: *mut u8) -> u16 {
    let splat_last = _mm256_set1_epi16(0x0f0e);
    let one = _mm256_set1_epi16(ONE as i16);
    let scale = _mm256_set1_epi16(SCALE_255);
    let mut carry = _mm256_setzero_si256();
    let mut vmax = _mm256_setzero_si256();

    let full = pixels >> 4;
    for i in 0..full {
        // SAFETY: caller guarantees `pixels.next_multiple_of(16)` readable `i16`s
        // and `pixels` writable `u8`s.
        let d = unsafe { _mm256_loadu_si256(src.add(i << 4).cast()) };
        let px;
        // SAFETY: caller guarantees AVX2 support.
        (px, carry) = unsafe { hillis_steele_16(d, carry, splat_last, one, scale, &mut vmax) };
        // SAFETY: `i < full` guarantees 16 writable bytes at `dst.add(i << 4)`.
        unsafe { _mm_storeu_si128(dst.add(i << 4).cast(), px) };
    }
    let rem = pixels & 15;
    if rem != 0 {
        let base = full << 4;
        // SAFETY: tail vector lies within zero-padded `clear`, and mask zeros lanes `>= rem`.
        let d = unsafe { _mm256_loadu_si256(src.add(base).cast()) };
        // SAFETY: `rem` is in `1..=15`, so `16 - rem` leaves 16 readable `i16`s inside `TAIL_MASK`.
        let mask = unsafe { _mm256_loadu_si256(TAIL_MASK.as_ptr().add(16 - rem).cast()) };
        let d = _mm256_and_si256(d, mask);
        // SAFETY: caller guarantees AVX2 support.
        let (px, _) = unsafe { hillis_steele_16(d, carry, splat_last, one, scale, &mut vmax) };
        let mut tmp = [0u8; 16];
        // SAFETY: `tmp` holds 16 bytes; copy only `rem` bytes inline to avoid `memcpy`/`vzeroupper`.
        unsafe {
            _mm_storeu_si128(tmp.as_mut_ptr().cast(), px);
            let out = dst.add(base);
            let mut i = 0;
            if rem >= 8 {
                out.cast::<u64>()
                    .write_unaligned(tmp.as_ptr().cast::<u64>().read_unaligned());
                i = 8;
            }
            if rem - i >= 4 {
                out.add(i)
                    .cast::<u32>()
                    .write_unaligned(tmp.as_ptr().add(i).cast::<u32>().read_unaligned());
                i += 4;
            }
            if rem - i >= 2 {
                out.add(i)
                    .cast::<u16>()
                    .write_unaligned(tmp.as_ptr().add(i).cast::<u16>().read_unaligned());
                i += 2;
            }
            if i < rem {
                *out.add(i) = tmp[i];
            }
        }
    }

    let lo = _mm256_castsi256_si128(vmax);
    let hi = _mm256_extracti128_si256::<1>(vmax);
    let inv = _mm_xor_si128(_mm_max_epu16(lo, hi), _mm_set1_epi16(-1));
    !_mm_cvtsi128_si32(_mm_minpos_epu16(inv)) as u16
}
