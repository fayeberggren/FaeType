//! The x86-64 resolve kernels: AVX2 over 8 lanes and SSE4.2 over 4.
//!
//! A row's cells are summed a vector at a time: each vector's inclusive
//! prefix sum by shifted adds, plus the row's sum before it, held in every
//! lane, which then moves on by the vector's total, so each vector's sums
//! wait on the one before by a single add. A supersampled row adds its four
//! subrows' coverage lane by lane, then each pixel's four lanes by
//! horizontal adds. A single-sampled row's last cells, fewer than a step's
//! worth, run as one more step padded with zeros, whose extra lanes are
//! dropped: AVX2 loads them masked, SSE4.2 copies them into a zeroed
//! block. A supersampled row's last pixels, fewer than a step's, run two
//! at a time (AVX2), then one, each pixel's subrow 4 cells. A job's rows
//! run through one loop chosen for its sampling and fill rule.
//!
//! Cells that are all 0 leave the sum as it was. In a single-sampled row,
//! a whole step of them repeats the coverage of the last pixel before them,
//! or of the row's starting sum; the last step always computes. In a
//! supersampled step, a subrow's vector of them takes the coverage of the
//! subrow's sum, kept since the sum last moved.

use std::arch::x86_64::*;

use super::subrows;
use crate::raster::{FULL, FillRule, Job};

/// [`crate::raster::resolve`] in AVX2. O(p) for p raster pixels.
#[target_feature(enable = "avx2")]
pub(super) fn resolve_avx2(job: &Job, cells: &[i32], out: &mut [u8], stride: usize) {
    match (job.supersample, job.rule) {
        (false, FillRule::NonZero) => avx2_job::<false>(job, cells, out, stride),
        (false, FillRule::EvenOdd) => avx2_job::<true>(job, cells, out, stride),
        (true, FillRule::NonZero) => avx2_supersampled_job::<false>(job, cells, out, stride),
        (true, FillRule::EvenOdd) => avx2_supersampled_job::<true>(job, cells, out, stride),
    }
}

/// [`resolve_avx2`] of a single-sampled job, under even-odd when
/// `EVEN_ODD`, else nonzero. O(p) for p raster pixels.
#[target_feature(enable = "avx2")]
fn avx2_job<const EVEN_ODD: bool>(job: &Job, cells: &[i32], out: &mut [u8], stride: usize) {
    let start = job.winding * FULL;
    // The coverage byte of the sum each row starts from.
    let zero = _mm256_setzero_si256();
    let first = avx2_pixels::<EVEN_ODD>(zero, &mut _mm256_set1_epi32(start))[0];
    let width = job.width as usize;
    let rows = cells[..width * job.height as usize].chunks_exact(width);
    for (y, cells) in rows.enumerate() {
        avx2_row::<EVEN_ODD>(cells, &mut out[y * stride..][..width], start, first);
    }
}

/// [`resolve_avx2`] of a supersampled job, under even-odd when
/// `EVEN_ODD`, else nonzero. O(p) for p raster pixels.
#[target_feature(enable = "avx2")]
fn avx2_supersampled_job<const EVEN_ODD: bool>(
    job: &Job,
    cells: &[i32],
    out: &mut [u8],
    stride: usize,
) {
    let start = job.winding * FULL;
    let width = job.width as usize;
    let span = width * 16;
    let rows = cells[..span * job.height as usize].chunks_exact(span);
    for (y, cells) in rows.enumerate() {
        avx2_supersampled_row::<EVEN_ODD>(cells, &mut out[y * stride..][..width], start);
    }
}

/// The coverage bytes of a row of `cells`, one per cell, into `out`, its
/// sums starting from `start`, whose coverage byte is `first`, under
/// even-odd when `EVEN_ODD`, else nonzero. A whole step of 8 cells that
/// are all 0 leaves the sum as it was, so its bytes repeat the coverage of
/// the last cell before them, or `first`. O(n) for n cells.
#[target_feature(enable = "avx2")]
fn avx2_row<const EVEN_ODD: bool>(cells: &[i32], out: &mut [u8], start: i32, first: u8) {
    let mut carry = _mm256_set1_epi32(start);
    // The last coverage byte, in each byte of a word.
    let mut last = u64::from(first) * 0x0101_0101_0101_0101;
    let mut chunks = cells.chunks_exact(8);
    let mut bytes = out.chunks_exact_mut(8);
    for (cells, bytes) in (&mut chunks).zip(&mut bytes) {
        let cells = avx2_load(cells);
        let coverage = if _mm256_testz_si256(cells, cells) == 0 {
            let coverage = u64::from_le_bytes(avx2_pixels::<EVEN_ODD>(cells, &mut carry));
            last = (coverage >> 56) * 0x0101_0101_0101_0101;
            coverage
        } else {
            last
        };
        bytes.copy_from_slice(&coverage.to_le_bytes());
    }
    let rest = chunks.remainder();
    if !rest.is_empty() {
        let coverage = avx2_pixels::<EVEN_ODD>(avx2_load(rest), &mut carry);
        bytes
            .into_remainder()
            .copy_from_slice(&coverage[..rest.len()]);
    }
}

/// The coverage bytes of a supersampled row of `cells`, its four subrows
/// in turn, one per 4 × 4 cells, into `out`, each subrow's sums starting
/// from `start`, under even-odd when `EVEN_ODD`, else nonzero: 8 pixels a
/// step, then 2, then the last one alone. O(n) for n cells.
#[target_feature(enable = "avx2")]
fn avx2_supersampled_row<const EVEN_ODD: bool>(cells: &[i32], out: &mut [u8], start: i32) {
    let mut carries = [_mm256_set1_epi32(start); 4];
    let mut filled = [avx2_fill::<EVEN_ODD>(carries[0]); 4];
    let mut subrows = subrows(cells, 32);
    let mut bytes = out.chunks_exact_mut(8);
    for bytes in &mut bytes {
        let block = subrows.each_mut().map(|chunks| {
            let cells = chunks.next().expect("32 cells per 8 pixels");
            <&[i32; 32]>::try_from(cells).expect("32 cells")
        });
        bytes.copy_from_slice(&avx2_block::<EVEN_ODD>(block, &mut carries, &mut filled));
    }
    // The rest, fewer than 8 pixels, 2 a step, each pixel's subrow a half
    // of a vector.
    let rest = subrows.each_ref().map(|chunks| chunks.remainder());
    let mut pairs = rest.map(|cells| cells.chunks_exact(8));
    let mut bytes = bytes.into_remainder().chunks_exact_mut(2);
    for bytes in &mut bytes {
        let mut total = _mm256_setzero_si256();
        for (cells, carry) in pairs.each_mut().into_iter().zip(&mut carries) {
            let cells = avx2_load(cells.next().expect("8 cells per 2 pixels"));
            let coverage = avx2_fill::<EVEN_ODD>(avx2_sums(cells, carry));
            total = _mm256_add_epi32(total, coverage);
        }
        // Each half's sum in its first lane.
        let sums = _mm256_hadd_epi32(total, total);
        let sums = _mm256_hadd_epi32(sums, sums);
        let lanes = avx2_scale::<20>(sums);
        bytes[0] = _mm256_extract_epi32::<0>(lanes) as u8;
        bytes[1] = _mm256_extract_epi32::<4>(lanes) as u8;
    }
    if let [byte] = bytes.into_remainder() {
        let mut carries = carries.map(|carry| _mm256_castsi256_si128(carry));
        let cells = pairs.each_ref().map(|chunks| chunks.remainder());
        *byte = sse_pixel::<EVEN_ODD>(cells, &mut carries);
    }
}

/// The coverage bytes of 8 single-sampled `cells`. O(1).
#[target_feature(enable = "avx2")]
fn avx2_pixels<const EVEN_ODD: bool>(cells: __m256i, carry: &mut __m256i) -> [u8; 8] {
    avx2_bytes(avx2_scale::<16>(avx2_fill::<EVEN_ODD>(avx2_sums(
        cells, carry,
    ))))
}

/// The coverage bytes of 8 supersampled pixels from their four subrows' 32
/// cells each, `carries` holding each subrow's sum before them and `filled`
/// its coverage, in every lane. 8 cells that are all 0 leave the sum as it
/// was, so their coverage is `filled`'s. O(1).
#[target_feature(enable = "avx2")]
fn avx2_block<const EVEN_ODD: bool>(
    subrows: [&[i32; 32]; 4],
    carries: &mut [__m256i; 4],
    filled: &mut [__m256i; 4],
) -> [u8; 8] {
    // `totals[k]` sums the subrows' coverage of pixel 2k in its low half
    // and of pixel 2k + 1 in its high half, a lane per cell.
    let mut totals = [_mm256_setzero_si256(); 4];
    for ((cells, carry), filled) in subrows.into_iter().zip(carries).zip(filled) {
        for (total, cells) in totals.iter_mut().zip(cells.chunks_exact(8)) {
            let cells = avx2_load(cells);
            let coverage = if _mm256_testz_si256(cells, cells) == 0 {
                let coverage = avx2_fill::<EVEN_ODD>(avx2_sums(cells, carry));
                *filled = avx2_fill::<EVEN_ODD>(*carry);
                coverage
            } else {
                *filled
            };
            *total = _mm256_add_epi32(*total, coverage);
        }
    }
    // Two rounds of horizontal adds, which work within each half, leave
    // pixels 0, 2, 4, and 6 in the low half and 1, 3, 5, and 7 in the high.
    let pairs = _mm256_hadd_epi32(
        _mm256_hadd_epi32(totals[0], totals[1]),
        _mm256_hadd_epi32(totals[2], totals[3]),
    );
    let ordered = _mm256_permutevar8x32_epi32(pairs, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
    avx2_bytes(avx2_scale::<20>(ordered))
}

/// The first 8 of `cells` in a vector's lanes, the lanes past its end 0,
/// which a row's last cells take. O(1).
#[target_feature(enable = "avx2")]
fn avx2_load(cells: &[i32]) -> __m256i {
    if cells.len() >= 8 {
        // SAFETY: `cells` holds at least 32 readable bytes, and the load
        // takes any alignment.
        unsafe { _mm256_loadu_si256(cells.as_ptr().cast()) }
    } else {
        let count = _mm256_set1_epi32(cells.len() as i32);
        let lanes = _mm256_cmpgt_epi32(count, _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
        // SAFETY: the mask takes only the lanes before `cells.len()`,
        // which lie within `cells`, and the load reads no other.
        unsafe { _mm256_maskload_epi32(cells.as_ptr(), lanes) }
    }
}

/// The row's sums through each of 8 `cells`, `carry` holding the sum
/// before them in every lane and then the sum after them. O(1).
#[target_feature(enable = "avx2")]
fn avx2_sums(cells: __m256i, carry: &mut __m256i) -> __m256i {
    let sums = _mm256_add_epi32(cells, _mm256_slli_si256::<4>(cells));
    let sums = _mm256_add_epi32(sums, _mm256_slli_si256::<8>(sums));
    // Each half now holds its own prefix sums: the low half's total
    // carries into the high half.
    let low = _mm256_shuffle_epi32::<0xff>(sums);
    let sums = _mm256_add_epi32(sums, _mm256_permute2x128_si256::<0x08>(low, low));
    let running = _mm256_add_epi32(sums, *carry);
    let total = _mm256_permutevar8x32_epi32(sums, _mm256_set1_epi32(7));
    *carry = _mm256_add_epi32(*carry, total);
    running
}

/// Each lane's coverage of its 16.16 winding, as
/// [`crate::raster::fill`] gives it under even-odd when `EVEN_ODD`, else
/// nonzero. O(1).
#[target_feature(enable = "avx2")]
fn avx2_fill<const EVEN_ODD: bool>(sums: __m256i) -> __m256i {
    let magnitude = _mm256_abs_epi32(sums);
    if EVEN_ODD {
        // Both are on 0 to 2 × FULL, and the lesser is the reference's
        // fold: 2 × FULL − folded past FULL, folded up to it.
        let folded = _mm256_and_si256(magnitude, _mm256_set1_epi32(2 * FULL - 1));
        let mirrored = _mm256_sub_epi32(_mm256_set1_epi32(2 * FULL), folded);
        _mm256_min_epi32(folded, mirrored)
    } else {
        _mm256_min_epi32(magnitude, _mm256_set1_epi32(FULL))
    }
}

/// Each lane × 255, rounded to nearest at `SHIFT` bits: the scale to 8
/// bits of a pixel's coverage at 16, and of a supersampled pixel's 16
/// values at 20. O(1).
#[target_feature(enable = "avx2")]
fn avx2_scale<const SHIFT: i32>(total: __m256i) -> __m256i {
    let times = _mm256_sub_epi32(_mm256_slli_epi32::<8>(total), total);
    let rounded = _mm256_add_epi32(times, _mm256_set1_epi32(1 << (SHIFT - 1)));
    _mm256_srai_epi32::<SHIFT>(rounded)
}

/// The low byte of each lane, the R8 texels of its 8 pixels. O(1).
#[target_feature(enable = "avx2")]
fn avx2_bytes(lanes: __m256i) -> [u8; 8] {
    // Each half's four low bytes into its first 4 bytes, then the two
    // halves' side by side.
    #[rustfmt::skip]
    let low = _mm256_setr_epi8(
        0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    );
    let picked = _mm256_shuffle_epi8(lanes, low);
    let joined = _mm256_permutevar8x32_epi32(picked, _mm256_setr_epi32(0, 4, 0, 0, 0, 0, 0, 0));
    _mm_cvtsi128_si64(_mm256_castsi256_si128(joined)).to_le_bytes()
}

/// [`crate::raster::resolve`] in SSE4.2. O(p) for p raster pixels.
#[target_feature(enable = "sse4.2")]
pub(super) fn resolve_sse42(job: &Job, cells: &[i32], out: &mut [u8], stride: usize) {
    match (job.supersample, job.rule) {
        (false, FillRule::NonZero) => sse_job::<false>(job, cells, out, stride),
        (false, FillRule::EvenOdd) => sse_job::<true>(job, cells, out, stride),
        (true, FillRule::NonZero) => sse_supersampled_job::<false>(job, cells, out, stride),
        (true, FillRule::EvenOdd) => sse_supersampled_job::<true>(job, cells, out, stride),
    }
}

/// [`avx2_job`] over 4 lanes. O(p) for p raster pixels.
#[target_feature(enable = "sse4.2")]
fn sse_job<const EVEN_ODD: bool>(job: &Job, cells: &[i32], out: &mut [u8], stride: usize) {
    let start = job.winding * FULL;
    let zero = _mm_setzero_si128();
    let first = sse_pixels::<EVEN_ODD>(zero, &mut _mm_set1_epi32(start))[0];
    let width = job.width as usize;
    let rows = cells[..width * job.height as usize].chunks_exact(width);
    for (y, cells) in rows.enumerate() {
        sse_row::<EVEN_ODD>(cells, &mut out[y * stride..][..width], start, first);
    }
}

/// [`avx2_supersampled_job`] over 4 lanes. O(p) for p raster pixels.
#[target_feature(enable = "sse4.2")]
fn sse_supersampled_job<const EVEN_ODD: bool>(
    job: &Job,
    cells: &[i32],
    out: &mut [u8],
    stride: usize,
) {
    let start = job.winding * FULL;
    let width = job.width as usize;
    let span = width * 16;
    let rows = cells[..span * job.height as usize].chunks_exact(span);
    for (y, cells) in rows.enumerate() {
        sse_supersampled_row::<EVEN_ODD>(cells, &mut out[y * stride..][..width], start);
    }
}

/// [`avx2_row`] over 4 lanes. O(n) for n cells.
#[target_feature(enable = "sse4.2")]
fn sse_row<const EVEN_ODD: bool>(cells: &[i32], out: &mut [u8], start: i32, first: u8) {
    let mut carry = _mm_set1_epi32(start);
    let mut last = u32::from(first) * 0x0101_0101;
    let mut chunks = cells.chunks_exact(4);
    let mut bytes = out.chunks_exact_mut(4);
    for (cells, bytes) in (&mut chunks).zip(&mut bytes) {
        let cells = sse_load(cells.try_into().expect("4 cells"));
        let coverage = if _mm_testz_si128(cells, cells) == 0 {
            let coverage = u32::from_le_bytes(sse_pixels::<EVEN_ODD>(cells, &mut carry));
            last = (coverage >> 24) * 0x0101_0101;
            coverage
        } else {
            last
        };
        bytes.copy_from_slice(&coverage.to_le_bytes());
    }
    let rest = chunks.remainder();
    if !rest.is_empty() {
        let mut padded = [0; 4];
        padded[..rest.len()].copy_from_slice(rest);
        let coverage = sse_pixels::<EVEN_ODD>(sse_load(&padded), &mut carry);
        bytes
            .into_remainder()
            .copy_from_slice(&coverage[..rest.len()]);
    }
}

/// [`avx2_supersampled_row`] over 4 lanes, 4 pixels a step, then the
/// rest one at a time. O(n) for n cells.
#[target_feature(enable = "sse4.2")]
fn sse_supersampled_row<const EVEN_ODD: bool>(cells: &[i32], out: &mut [u8], start: i32) {
    let mut carries = [_mm_set1_epi32(start); 4];
    let mut filled = [sse_fill::<EVEN_ODD>(carries[0]); 4];
    let mut subrows = subrows(cells, 16);
    let mut bytes = out.chunks_exact_mut(4);
    for bytes in &mut bytes {
        let block = subrows.each_mut().map(|chunks| {
            let cells = chunks.next().expect("16 cells per 4 pixels");
            <&[i32; 16]>::try_from(cells).expect("16 cells")
        });
        bytes.copy_from_slice(&sse_block::<EVEN_ODD>(block, &mut carries, &mut filled));
    }
    let mut rest = subrows.map(|chunks| chunks.remainder().chunks_exact(4));
    for byte in bytes.into_remainder() {
        let cells = rest
            .each_mut()
            .map(|chunks| chunks.next().expect("4 cells a pixel"));
        *byte = sse_pixel::<EVEN_ODD>(cells, &mut carries);
    }
}

/// The coverage byte of one supersampled pixel from its four subrows' 4
/// cells each, `carries` holding each subrow's sum before them in every
/// lane. O(1).
#[target_feature(enable = "sse4.2")]
fn sse_pixel<const EVEN_ODD: bool>(subrows: [&[i32]; 4], carries: &mut [__m128i; 4]) -> u8 {
    let mut total = _mm_setzero_si128();
    for (cells, carry) in subrows.into_iter().zip(carries) {
        let cells = sse_load(cells.try_into().expect("4 cells"));
        total = _mm_add_epi32(total, sse_fill::<EVEN_ODD>(sse_sums(cells, carry)));
    }
    let sums = _mm_hadd_epi32(total, total);
    let sum = _mm_hadd_epi32(sums, sums);
    _mm_cvtsi128_si32(sse_scale::<20>(sum)) as u8
}

/// The coverage bytes of 4 single-sampled `cells`. O(1).
#[target_feature(enable = "sse4.2")]
fn sse_pixels<const EVEN_ODD: bool>(cells: __m128i, carry: &mut __m128i) -> [u8; 4] {
    sse_bytes(sse_scale::<16>(sse_fill::<EVEN_ODD>(sse_sums(
        cells, carry,
    ))))
}

/// [`avx2_block`] over 4 lanes, 4 pixels. O(1).
#[target_feature(enable = "sse4.2")]
fn sse_block<const EVEN_ODD: bool>(
    subrows: [&[i32; 16]; 4],
    carries: &mut [__m128i; 4],
    filled: &mut [__m128i; 4],
) -> [u8; 4] {
    // `totals[k]` sums the subrows' coverage of pixel k, a lane per cell.
    let mut totals = [_mm_setzero_si128(); 4];
    for ((cells, carry), filled) in subrows.into_iter().zip(carries).zip(filled) {
        for (total, cells) in totals.iter_mut().zip(cells.chunks_exact(4)) {
            let cells = sse_load(cells.try_into().expect("4 cells"));
            let coverage = if _mm_testz_si128(cells, cells) == 0 {
                let coverage = sse_fill::<EVEN_ODD>(sse_sums(cells, carry));
                *filled = sse_fill::<EVEN_ODD>(*carry);
                coverage
            } else {
                *filled
            };
            *total = _mm_add_epi32(*total, coverage);
        }
    }
    let pixels = _mm_hadd_epi32(
        _mm_hadd_epi32(totals[0], totals[1]),
        _mm_hadd_epi32(totals[2], totals[3]),
    );
    sse_bytes(sse_scale::<20>(pixels))
}

/// 4 `cells` in a vector's lanes. O(1).
#[target_feature(enable = "sse4.2")]
fn sse_load(cells: &[i32; 4]) -> __m128i {
    // SAFETY: `cells` is 16 readable bytes, and the load takes any
    // alignment.
    unsafe { _mm_loadu_si128(cells.as_ptr().cast()) }
}

/// [`avx2_sums`] over 4 lanes. O(1).
#[target_feature(enable = "sse4.2")]
fn sse_sums(cells: __m128i, carry: &mut __m128i) -> __m128i {
    let sums = _mm_add_epi32(cells, _mm_slli_si128::<4>(cells));
    let sums = _mm_add_epi32(sums, _mm_slli_si128::<8>(sums));
    let running = _mm_add_epi32(sums, *carry);
    *carry = _mm_add_epi32(*carry, _mm_shuffle_epi32::<0xff>(sums));
    running
}

/// [`avx2_fill`] over 4 lanes. O(1).
#[target_feature(enable = "sse4.2")]
fn sse_fill<const EVEN_ODD: bool>(sums: __m128i) -> __m128i {
    let magnitude = _mm_abs_epi32(sums);
    if EVEN_ODD {
        let folded = _mm_and_si128(magnitude, _mm_set1_epi32(2 * FULL - 1));
        let mirrored = _mm_sub_epi32(_mm_set1_epi32(2 * FULL), folded);
        _mm_min_epi32(folded, mirrored)
    } else {
        _mm_min_epi32(magnitude, _mm_set1_epi32(FULL))
    }
}

/// [`avx2_scale`] over 4 lanes. O(1).
#[target_feature(enable = "sse4.2")]
fn sse_scale<const SHIFT: i32>(total: __m128i) -> __m128i {
    let times = _mm_sub_epi32(_mm_slli_epi32::<8>(total), total);
    let rounded = _mm_add_epi32(times, _mm_set1_epi32(1 << (SHIFT - 1)));
    _mm_srai_epi32::<SHIFT>(rounded)
}

/// The low byte of each lane, the R8 texels of its 4 pixels. O(1).
#[target_feature(enable = "sse4.2")]
fn sse_bytes(lanes: __m128i) -> [u8; 4] {
    let low = _mm_setr_epi8(0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    _mm_cvtsi128_si32(_mm_shuffle_epi8(lanes, low)).to_le_bytes()
}
