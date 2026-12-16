//! The x86-64 resolve and lines kernels: AVX2 over 8 resolve lanes and 4
//! lines per step, and SSE4.2 over 4 resolve lanes and 2 lines per step.
//!
//! A single-sampled row's cells are summed 8 at a time, one AVX2 vector or
//! two SSE4.2 vectors: each vector's inclusive prefix sum by shifted adds,
//! plus the row's sum before it, held in every lane, which then moves on to
//! the vector's last sum. Their magnitudes, held to 16 bits by an unsigned
//! saturating pack, scale to 8 bits by a multiply-high and a rounding
//! average, and pack to bytes. A row runs 16 cells a step, then 8, then 4
//! (SSE4.2), then its last cells, which AVX2 loads masked and SSE4.2 builds
//! from them, their extra lanes 0 and dropped. A job whose rows fill `out`
//! without gaps and hold whole steps, as every strip's do, runs its rows
//! and their steps in two plain loops, without slicing each row.
//!
//! A supersampled row runs a group of 2 pixels (AVX2) or 1 (SSE4.2) at a
//! time, its four subrows' cells transposed so that each vector holds a
//! column, a lane per subrow: each subrow's sum then moves on by one add a
//! column, and a pixel's coverage adds its columns lane by lane, then its
//! subrows by horizontal adds, 8 or 4 pixels at once. A row's last pixels,
//! fewer than that, run with the groups past them 0, their bytes dropped.
//!
//! A single-sampled job whose rows fill `out` without gaps in whole steps,
//! as every strip's do, has a clearing resolve too, which the CPU executor
//! takes: each step sets its halves that are not all 0 to 0 once read, so
//! the job's cells are 0 afterwards. Rows of one or two steps, as a strip
//! of one or two tiles has, run their steps unrolled.
//!
//! Cells that are all 0 leave the sums as they were. In a single-sampled
//! row, 8 of them, or 4, or a row's last few, repeat the coverage byte of
//! the cell before them, or of the row's starting sum; when the first 8 of
//! a step of 16 are 0, that byte fills all 16, which the second 8 leave
//! when 0 too. In a supersampled row, a group of them takes 4 times the
//! coverage of its subrows' sums, kept since the sums last moved.
//!
//! The lines kernels make 4 lines (AVX2, [`lines_avx2`]) or 2 lines
//! (SSE4.2, [`lines_sse42`]) a step from a contour's next points in a
//! vector, aligning the connecting lines across consecutive vectors and
//! measuring their extents lane by lane.

use std::arch::x86_64::*;
use std::mem::MaybeUninit;

use super::{Step, subrows};
use crate::raster::{CROSSING, FULL, FillRule, Job, LINE_BLOCK, Line, MAX_EXTENT, UNIT};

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

/// [`resolve_avx2`] of a single-sampled job whose `cells`, its first
/// width × height, fill whole steps of 16 a row and whose rows lie in
/// `out` without gaps, leaving those cells 0: each step sets its halves of
/// 8 that are not all 0 to 0 once read. O(p) for p raster pixels.
#[target_feature(enable = "avx2")]
pub(super) fn resolve_clearing_avx2(job: &Job, cells: &mut [i32], out: &mut [u8]) {
    match job.rule {
        FillRule::NonZero => avx2_job_clearing::<false>(job, cells, out),
        FillRule::EvenOdd => avx2_job_clearing::<true>(job, cells, out),
    }
}

/// The coverage byte of a row's starting winding `sum` (a multiple of
/// [`FULL`]) in every byte of a 128-bit vector, matching
/// [`crate::raster::resolve`] bit for bit (including wrapped `i32::MIN`).
/// O(1).
#[target_feature(enable = "sse2")]
fn sse_start_coverage<const EVEN_ODD: bool>(sum: i32) -> __m128i {
    let filled = if EVEN_ODD {
        sum & FULL != 0
    } else {
        sum != 0 && sum != i32::MIN
    };
    _mm_set1_epi8(if filled { -1 } else { 0 })
}

/// [`resolve_clearing_avx2`] under even-odd when `EVEN_ODD`, else nonzero.
/// O(p) for p raster pixels.
#[target_feature(enable = "avx2")]
fn avx2_job_clearing<const EVEN_ODD: bool>(job: &Job, cells: &mut [i32], out: &mut [u8]) {
    let sum = job.winding * FULL;
    let start = _mm256_set1_epi32(sum);
    let first = sse_start_coverage::<EVEN_ODD>(sum);
    let width = job.width as usize;
    let cells = &mut cells[..width * job.height as usize];
    let out = &mut out[..cells.len()];
    // A strip of one or two tiles, as most are, takes each row's steps
    // unrolled.
    let starts = (start, first);
    match width {
        16 => avx2_rows_clearing::<EVEN_ODD, 1>(cells, out, width, starts),
        32 => avx2_rows_clearing::<EVEN_ODD, 2>(cells, out, width, starts),
        _ => avx2_rows_clearing::<EVEN_ODD, 0>(cells, out, width, starts),
    }
}

/// [`avx2_job_clearing`]'s rows of `width` cells, which is 16 × `STEPS`
/// unless `STEPS` is 0, each row's sums from `start` and its coverage
/// before any cell `first`. O(p) for p raster pixels.
#[target_feature(enable = "avx2")]
fn avx2_rows_clearing<const EVEN_ODD: bool, const STEPS: usize>(
    cells: &mut [i32],
    out: &mut [u8],
    width: usize,
    (start, first): (__m256i, __m128i),
) {
    debug_assert!(STEPS == 0 || width == 16 * STEPS);
    let width = if STEPS > 0 { 16 * STEPS } else { width };
    for (cells, out) in cells
        .chunks_exact_mut(width)
        .zip(out.chunks_exact_mut(width))
    {
        let (mut carry, mut last) = (start, first);
        for (cells, bytes) in cells.chunks_exact_mut(16).zip(out.chunks_exact_mut(16)) {
            avx2_step16::<EVEN_ODD, _>(cells, bytes, &mut carry, &mut last);
        }
    }
}

/// [`resolve_avx2`] of a single-sampled job, under even-odd when
/// `EVEN_ODD`, else nonzero: when its rows fill `out` without gaps and each
/// holds whole steps of 16 cells, its rows and their steps in two plain
/// loops, else each row through [`avx2_row`]. O(p) for p raster pixels.
#[target_feature(enable = "avx2")]
fn avx2_job<const EVEN_ODD: bool>(job: &Job, cells: &[i32], out: &mut [u8], stride: usize) {
    let sum = job.winding * FULL;
    let start = _mm256_set1_epi32(sum);
    // The coverage byte of the sum each row starts from, in every byte.
    let first = sse_start_coverage::<EVEN_ODD>(sum);
    let (width, height) = (job.width as usize, job.height as usize);
    let cells = &cells[..width * height];
    if stride == width && width.is_multiple_of(16) {
        let rows = out[..cells.len()].chunks_exact_mut(width);
        for (cells, out) in cells.chunks_exact(width).zip(rows) {
            let (mut carry, mut last) = (start, first);
            for (cells, bytes) in cells.chunks_exact(16).zip(out.chunks_exact_mut(16)) {
                avx2_step16::<EVEN_ODD, _>(cells, bytes, &mut carry, &mut last);
            }
        }
    } else {
        let mut at = 0;
        for cells in cells.chunks_exact(width) {
            avx2_row::<EVEN_ODD>(cells, &mut out[at..][..width], start, first);
            at += stride;
        }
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
    let mut at = 0;
    for cells in cells[..span * job.height as usize].chunks_exact(span) {
        avx2_supersampled_row::<EVEN_ODD>(cells, &mut out[at..][..width], start);
        at += stride;
    }
}

/// The coverage bytes of a row of `cells`, one per cell, into `out`, its
/// sums starting from `start`, whose coverage byte `first` holds in every
/// byte, under even-odd when `EVEN_ODD`, else nonzero: 16 cells a step,
/// then 8, then the rest. O(n) for n cells.
#[target_feature(enable = "avx2")]
fn avx2_row<const EVEN_ODD: bool>(cells: &[i32], out: &mut [u8], start: __m256i, first: __m128i) {
    let mut carry = start;
    let mut last = first;
    let mut steps = cells.chunks_exact(16);
    let mut bytes = out.chunks_exact_mut(16);
    for (cells, bytes) in (&mut steps).zip(&mut bytes) {
        avx2_step16::<EVEN_ODD, _>(cells, bytes, &mut carry, &mut last);
    }
    let mut cells = steps.remainder();
    if cells.is_empty() {
        return;
    }
    let mut bytes = bytes.into_remainder();
    if cells.len() >= 8 {
        let (step, rest) = cells.split_at(8);
        let (step_bytes, rest_bytes) = bytes.split_at_mut(8);
        avx2_step8::<EVEN_ODD>(avx2_load(step), step_bytes, &mut carry, &mut last);
        (cells, bytes) = (rest, rest_bytes);
    }
    if !cells.is_empty() {
        avx2_step8::<EVEN_ODD>(avx2_load(cells), bytes, &mut carry, &mut last);
    }
}

/// The coverage bytes of 16 `cells` into `out`, 8 at a time or all 16
/// together when both halves are non-zero, `carry` holding the row's sum
/// before them in every lane and then the sum after them, and `last` the
/// coverage byte of the cell before them in every byte and then of their
/// last. 8 cells that are all 0 leave the sum as it was, so they repeat
/// `last`: when the first 8 are, `last` goes into all 16 bytes, which the
/// second 8, when all 0 too, leave. O(1).
#[target_feature(enable = "avx2")]
fn avx2_step16<const EVEN_ODD: bool, C: Step>(
    mut cells: C,
    out: &mut [u8],
    carry: &mut __m256i,
    last: &mut __m128i,
) {
    let (low, high) = (avx2_load(&cells.get()[..8]), avx2_load(&cells.get()[8..16]));
    if _mm256_testz_si256(low, low) != 0 {
        sse_store(out.try_into().expect("16 bytes"), *last);
        if _mm256_testz_si256(high, high) == 0 {
            avx2_compute8::<EVEN_ODD>(high, &mut out[8..16], carry, last);
            avx2_clear8(&mut cells, 8);
        }
    } else if _mm256_testz_si256(high, high) != 0 {
        avx2_compute8::<EVEN_ODD>(low, &mut out[..8], carry, last);
        avx2_clear8(&mut cells, 0);
        sse_store_start(&mut out[8..16], *last);
    } else {
        // Both halves are non-zero: pack, scale, and store all 16 pixels
        // together in 256-bit lanes and update `last` once.
        let m_low = avx2_magnitudes::<EVEN_ODD>(avx2_sums(low, carry));
        let m_high = avx2_magnitudes::<EVEN_ODD>(avx2_sums(high, carry));
        let words = _mm256_packus_epi32(m_low, m_high);
        let doubled = _mm256_mulhi_epu16(words, _mm256_set1_epi16(510));
        let scaled = _mm256_avg_epu16(doubled, _mm256_setzero_si256());
        let bytes = _mm_packus_epi16(
            _mm256_castsi256_si128(scaled),
            _mm256_extracti128_si256::<1>(scaled),
        );
        let bytes = _mm_shuffle_epi32::<0b11_01_10_00>(bytes);
        sse_store(out.try_into().expect("16 bytes"), bytes);
        *last = _mm_shuffle_epi8(bytes, _mm_set1_epi8(15));
        avx2_clear8(&mut cells, 0);
        avx2_clear8(&mut cells, 8);
    }
}

/// Sets the 8 cells at `at` in `cells` to 0 with one unaligned AVX2 store
/// when `cells` is clearing. O(1).
#[target_feature(enable = "avx2")]
fn avx2_clear8<C: Step>(cells: &mut C, at: usize) {
    if let Some(slice) = cells.get_mut() {
        let half: &mut [i32; 8] = (&mut slice[at..at + 8]).try_into().expect("8 cells");
        // SAFETY: `half` is 32 writable bytes, and the store takes any
        // alignment.
        unsafe { _mm256_storeu_si256(half.as_mut_ptr().cast(), _mm256_setzero_si256()) };
    }
}

/// [`avx2_step16`] of 8 `cells`, or of the first `out.len()` of them,
/// fewer. O(1).
#[target_feature(enable = "avx2")]
fn avx2_step8<const EVEN_ODD: bool>(
    cells: __m256i,
    out: &mut [u8],
    carry: &mut __m256i,
    last: &mut __m128i,
) {
    if _mm256_testz_si256(cells, cells) != 0 {
        sse_store_start(out, *last);
    } else {
        avx2_compute8::<EVEN_ODD>(cells, out, carry, last);
    }
}

/// [`avx2_step8`] of `cells` that are not all 0. O(1).
#[target_feature(enable = "avx2")]
fn avx2_compute8<const EVEN_ODD: bool>(
    cells: __m256i,
    out: &mut [u8],
    carry: &mut __m256i,
    last: &mut __m128i,
) {
    let coverage = avx2_coverage::<EVEN_ODD>(cells, carry);
    sse_store_start(out, coverage);
    *last = _mm_shuffle_epi8(coverage, _mm_set1_epi8(7));
}

/// The coverage bytes of a supersampled row of `cells`, its four subrows
/// in turn, one per 4 × 4 cells, into `out`, each subrow's sums starting
/// from `start`, under even-odd when `EVEN_ODD`, else nonzero: 8 pixels a
/// step, 2 a group, then the rest, the groups past them 0. O(n) for n
/// cells.
#[target_feature(enable = "avx2")]
fn avx2_supersampled_row<const EVEN_ODD: bool>(cells: &[i32], out: &mut [u8], start: i32) {
    let mut carry = _mm256_set1_epi32(start);
    let mut filled = _mm256_slli_epi32::<2>(avx2_fill::<EVEN_ODD>(carry));
    let mut subrows = subrows(cells, 32);
    let mut bytes = out.chunks_exact_mut(8);
    for bytes in &mut bytes {
        let block = subrows
            .each_mut()
            .map(|chunks| chunks.next().expect("32 cells per 8 pixels"));
        let totals = std::array::from_fn(|group| {
            let cells = block.map(|cells| avx2_load(&cells[8 * group..8 * group + 8]));
            avx2_group::<EVEN_ODD>(cells, &mut carry, &mut filled)
        });
        sse_store_start(bytes, avx2_pixels(totals));
    }
    let bytes = bytes.into_remainder();
    if bytes.is_empty() {
        return;
    }
    // The last pixel of an odd count is half a group, its other half 0.
    let rest = subrows.each_ref().map(|chunks| chunks.remainder());
    let mut totals = [_mm256_setzero_si256(); 4];
    let groups = bytes.len().div_ceil(2);
    for (group, total) in totals.iter_mut().enumerate().take(groups) {
        let cells = rest.map(|cells| avx2_load(&cells[8 * group..]));
        *total = avx2_group::<EVEN_ODD>(cells, &mut carry, &mut filled);
    }
    sse_store_start(bytes, avx2_pixels(totals));
}

/// The coverage bytes of 8 single-sampled `cells`, in the low 8 bytes,
/// `carry` holding the row's sum before them in every lane and then the
/// sum after them. O(1).
#[target_feature(enable = "avx2")]
fn avx2_coverage<const EVEN_ODD: bool>(cells: __m256i, carry: &mut __m256i) -> __m128i {
    let magnitudes = avx2_magnitudes::<EVEN_ODD>(avx2_sums(cells, carry));
    sse_scale_words(_mm_packus_epi32(
        _mm256_castsi256_si128(magnitudes),
        _mm256_extracti128_si256::<1>(magnitudes),
    ))
}

/// The coverage sums of 2 supersampled pixels from their four subrows' 8
/// `cells` each: lane s sums subrow s's 4 values of the first pixel, and
/// lane 4 + s those of the second. `carry` holds subrow s's sum before
/// them in lanes s and 4 + s and then the sum after them, and `filled` 4
/// times its coverage, the sums of a pixel whose cells are all 0, which
/// leave the sums as they were. O(1).
#[target_feature(enable = "avx2")]
fn avx2_group<const EVEN_ODD: bool>(
    cells: [__m256i; 4],
    carry: &mut __m256i,
    filled: &mut __m256i,
) -> __m256i {
    let [a, b, c, d] = cells;
    let any = _mm256_or_si256(_mm256_or_si256(a, b), _mm256_or_si256(c, d));
    if _mm256_testz_si256(any, any) != 0 {
        return *filled;
    }
    // The 4 × 8 cells transposed within each half: `columns[m]` holds
    // column m's cells, one per subrow, in its low half and column m + 4's
    // in its high.
    let (ab, ab_high) = (_mm256_unpacklo_epi32(a, b), _mm256_unpackhi_epi32(a, b));
    let (cd, cd_high) = (_mm256_unpacklo_epi32(c, d), _mm256_unpackhi_epi32(c, d));
    let columns = [
        _mm256_unpacklo_epi64(ab, cd),
        _mm256_unpackhi_epi64(ab, cd),
        _mm256_unpacklo_epi64(ab_high, cd_high),
        _mm256_unpackhi_epi64(ab_high, cd_high),
    ];
    // Each half's sums through each of its columns; the low half's total
    // then carries into the high half, and the sums before them into both.
    let mut sums = columns;
    for m in 1..4 {
        sums[m] = _mm256_add_epi32(sums[m - 1], columns[m]);
    }
    let before = _mm256_add_epi32(*carry, _mm256_permute2x128_si256::<0x08>(sums[3], sums[3]));
    let sums = sums.map(|sums| _mm256_add_epi32(sums, before));
    let coverage = sums.map(|sums| avx2_fill::<EVEN_ODD>(sums));
    // The high half's last column holds the sums after them.
    *carry = _mm256_permute2x128_si256::<0x11>(sums[3], sums[3]);
    *filled = _mm256_slli_epi32::<2>(_mm256_permute2x128_si256::<0x11>(coverage[3], coverage[3]));
    let pairs = [0, 2].map(|m| _mm256_add_epi32(coverage[m], coverage[m + 1]));
    _mm256_add_epi32(pairs[0], pairs[1])
}

/// The coverage bytes of 8 supersampled pixels from the sums of 4 groups
/// ([`avx2_group`]), in the low 8 bytes. O(1).
#[target_feature(enable = "avx2")]
fn avx2_pixels(totals: [__m256i; 4]) -> __m128i {
    // Two rounds of horizontal adds, which work within each half, leave
    // pixels 0, 2, 4, and 6 in the low half and 1, 3, 5, and 7 in the high.
    let pairs = _mm256_hadd_epi32(
        _mm256_hadd_epi32(totals[0], totals[1]),
        _mm256_hadd_epi32(totals[2], totals[3]),
    );
    let ordered = _mm256_permutevar8x32_epi32(pairs, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
    avx2_bytes(avx2_scale(ordered))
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
    *carry = _mm256_permutevar8x32_epi32(running, _mm256_set1_epi32(7));
    running
}

/// Each lane's coverage of its 16.16 winding, as [`crate::raster::fill`]
/// gives it under even-odd when `EVEN_ODD`, else nonzero, before nonzero's
/// clamp to `FULL`: past it, or `i32::MIN`, whose magnitude wraps, as the
/// reference's does. O(1).
#[target_feature(enable = "avx2")]
fn avx2_magnitudes<const EVEN_ODD: bool>(sums: __m256i) -> __m256i {
    if EVEN_ODD {
        // The sum's low 17 bits, sign-extended, lie on −FULL to FULL − 1,
        // and their magnitude is the reference's fold, whose period of
        // 2 × FULL it keeps and which is even.
        _mm256_abs_epi32(_mm256_srai_epi32::<15>(_mm256_slli_epi32::<15>(sums)))
    } else {
        _mm256_abs_epi32(sums)
    }
}

/// Each lane's coverage of its 16.16 winding, as [`crate::raster::fill`]
/// gives it under even-odd when `EVEN_ODD`, else nonzero. O(1).
#[target_feature(enable = "avx2")]
fn avx2_fill<const EVEN_ODD: bool>(sums: __m256i) -> __m256i {
    let magnitudes = avx2_magnitudes::<EVEN_ODD>(sums);
    if EVEN_ODD {
        magnitudes
    } else {
        _mm256_min_epi32(magnitudes, _mm256_set1_epi32(FULL))
    }
}

/// Each lane × 255, rounded to nearest at 20 bits: the scale to 8 bits of
/// a supersampled pixel's 16 values. O(1).
#[target_feature(enable = "avx2")]
fn avx2_scale(total: __m256i) -> __m256i {
    let times = _mm256_sub_epi32(_mm256_slli_epi32::<8>(total), total);
    let rounded = _mm256_add_epi32(times, _mm256_set1_epi32(1 << 19));
    _mm256_srai_epi32::<20>(rounded)
}

/// The low byte of each lane, the R8 texels of its 8 pixels, in the low 8
/// bytes. O(1).
#[target_feature(enable = "avx2")]
fn avx2_bytes(lanes: __m256i) -> __m128i {
    // Each half's four low bytes into its first 4 bytes, then the two
    // halves' side by side.
    #[rustfmt::skip]
    let low = _mm256_setr_epi8(
        0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    );
    let picked = _mm256_shuffle_epi8(lanes, low);
    let joined = _mm256_permutevar8x32_epi32(picked, _mm256_setr_epi32(0, 4, 0, 0, 0, 0, 0, 0));
    _mm256_castsi256_si128(joined)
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

/// [`resolve_clearing_avx2`] in SSE4.2. O(p) for p raster pixels.
#[target_feature(enable = "sse4.2")]
pub(super) fn resolve_clearing_sse42(job: &Job, cells: &mut [i32], out: &mut [u8]) {
    match job.rule {
        FillRule::NonZero => sse_job_clearing::<false>(job, cells, out),
        FillRule::EvenOdd => sse_job_clearing::<true>(job, cells, out),
    }
}

/// [`avx2_job_clearing`] over 4 lanes. O(p) for p raster pixels.
#[target_feature(enable = "sse4.2")]
fn sse_job_clearing<const EVEN_ODD: bool>(job: &Job, cells: &mut [i32], out: &mut [u8]) {
    let sum = job.winding * FULL;
    let start = _mm_set1_epi32(sum);
    let first = sse_start_coverage::<EVEN_ODD>(sum);
    let width = job.width as usize;
    let cells = &mut cells[..width * job.height as usize];
    let out = &mut out[..cells.len()];
    let starts = (start, first);
    match width {
        16 => sse_rows_clearing::<EVEN_ODD, 1>(cells, out, width, starts),
        32 => sse_rows_clearing::<EVEN_ODD, 2>(cells, out, width, starts),
        _ => sse_rows_clearing::<EVEN_ODD, 0>(cells, out, width, starts),
    }
}

/// [`avx2_rows_clearing`] over 4 lanes. O(p) for p raster pixels.
#[target_feature(enable = "sse4.2")]
fn sse_rows_clearing<const EVEN_ODD: bool, const STEPS: usize>(
    cells: &mut [i32],
    out: &mut [u8],
    width: usize,
    (start, first): (__m128i, __m128i),
) {
    debug_assert!(STEPS == 0 || width == 16 * STEPS);
    let width = if STEPS > 0 { 16 * STEPS } else { width };
    for (cells, out) in cells
        .chunks_exact_mut(width)
        .zip(out.chunks_exact_mut(width))
    {
        let (mut carry, mut last) = (start, first);
        for (cells, bytes) in cells.chunks_exact_mut(16).zip(out.chunks_exact_mut(16)) {
            sse_step16::<EVEN_ODD, _>(cells, bytes, &mut carry, &mut last);
        }
    }
}

/// [`avx2_job`] over 4 lanes. O(p) for p raster pixels.
#[target_feature(enable = "sse4.2")]
fn sse_job<const EVEN_ODD: bool>(job: &Job, cells: &[i32], out: &mut [u8], stride: usize) {
    let sum = job.winding * FULL;
    let start = _mm_set1_epi32(sum);
    let first = sse_start_coverage::<EVEN_ODD>(sum);
    let (width, height) = (job.width as usize, job.height as usize);
    let cells = &cells[..width * height];
    if stride == width && width.is_multiple_of(16) {
        let rows = out[..cells.len()].chunks_exact_mut(width);
        for (cells, out) in cells.chunks_exact(width).zip(rows) {
            let (mut carry, mut last) = (start, first);
            for (cells, bytes) in cells.chunks_exact(16).zip(out.chunks_exact_mut(16)) {
                sse_step16::<EVEN_ODD, _>(cells, bytes, &mut carry, &mut last);
            }
        }
    } else {
        let mut at = 0;
        for cells in cells.chunks_exact(width) {
            sse_row::<EVEN_ODD>(cells, &mut out[at..][..width], start, first);
            at += stride;
        }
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
    let mut at = 0;
    for cells in cells[..span * job.height as usize].chunks_exact(span) {
        sse_supersampled_row::<EVEN_ODD>(cells, &mut out[at..][..width], start);
        at += stride;
    }
}

/// [`avx2_row`] over 4 lanes: 16 cells a step, then 8, then 4, then the
/// rest. O(n) for n cells.
#[target_feature(enable = "sse4.2")]
fn sse_row<const EVEN_ODD: bool>(cells: &[i32], out: &mut [u8], start: __m128i, first: __m128i) {
    let mut carry = start;
    let mut last = first;
    let mut steps = cells.chunks_exact(16);
    let mut bytes = out.chunks_exact_mut(16);
    for (cells, bytes) in (&mut steps).zip(&mut bytes) {
        sse_step16::<EVEN_ODD, _>(cells, bytes, &mut carry, &mut last);
    }
    let mut cells = steps.remainder();
    if cells.is_empty() {
        return;
    }
    let mut bytes = bytes.into_remainder();
    if cells.len() >= 8 {
        let pair = [sse_load(cells), sse_load(&cells[4..])];
        let step_bytes;
        (step_bytes, bytes) = bytes.split_at_mut(8);
        let any = _mm_or_si128(pair[0], pair[1]);
        sse_step8::<EVEN_ODD>(pair, any, step_bytes, &mut carry, &mut last);
        cells = &cells[8..];
    }
    if cells.len() >= 4 {
        let step_bytes;
        (step_bytes, bytes) = bytes.split_at_mut(4);
        sse_step4::<EVEN_ODD>(sse_load(cells), step_bytes, &mut carry, &mut last);
        cells = &cells[4..];
    }
    if !cells.is_empty() {
        sse_step4::<EVEN_ODD>(sse_load_start(cells), bytes, &mut carry, &mut last);
    }
}

/// [`avx2_step16`] over 4 lanes, 8 cells in two vectors. O(1).
#[target_feature(enable = "sse4.2")]
fn sse_step16<const EVEN_ODD: bool, C: Step>(
    mut cells: C,
    out: &mut [u8],
    carry: &mut __m128i,
    last: &mut __m128i,
) {
    let [a, b, c, d] = [0, 4, 8, 12].map(|at| sse_load(&cells.get()[at..at + 4]));
    let (low, high) = (_mm_or_si128(a, b), _mm_or_si128(c, d));
    if _mm_testz_si128(low, low) != 0 {
        sse_store(out.try_into().expect("16 bytes"), *last);
        if _mm_testz_si128(high, high) == 0 {
            sse_compute8::<EVEN_ODD>([c, d], &mut out[8..16], carry, last);
            sse_clear8(&mut cells, 8);
        }
    } else if _mm_testz_si128(high, high) != 0 {
        sse_compute8::<EVEN_ODD>([a, b], &mut out[..8], carry, last);
        sse_clear8(&mut cells, 0);
        sse_store_start(&mut out[8..16], *last);
    } else {
        let low_bytes = sse_coverage::<EVEN_ODD>([a, b], carry);
        let high_bytes = sse_coverage::<EVEN_ODD>([c, d], carry);
        let bytes = _mm_unpacklo_epi64(low_bytes, high_bytes);
        sse_store(out.try_into().expect("16 bytes"), bytes);
        *last = _mm_shuffle_epi8(bytes, _mm_set1_epi8(15));
        sse_clear8(&mut cells, 0);
        sse_clear8(&mut cells, 8);
    }
}

/// Sets the 8 cells at `at` in `cells` to 0 with two unaligned SSE stores
/// when `cells` is clearing. O(1).
#[target_feature(enable = "sse4.2")]
fn sse_clear8<C: Step>(cells: &mut C, at: usize) {
    if let Some(slice) = cells.get_mut() {
        let half: &mut [i32; 8] = (&mut slice[at..at + 8]).try_into().expect("8 cells");
        let zero = _mm_setzero_si128();
        // SAFETY: `half` is 32 writable bytes, and each store takes any
        // alignment.
        unsafe {
            _mm_storeu_si128(half.as_mut_ptr().cast(), zero);
            _mm_storeu_si128(half.as_mut_ptr().add(4).cast(), zero);
        }
    }
}

/// [`avx2_step8`] over 4 lanes, of 8 cells in two vectors, `any` their
/// lanes ORed. O(1).
#[target_feature(enable = "sse4.2")]
fn sse_step8<const EVEN_ODD: bool>(
    cells: [__m128i; 2],
    any: __m128i,
    out: &mut [u8],
    carry: &mut __m128i,
    last: &mut __m128i,
) {
    if _mm_testz_si128(any, any) != 0 {
        sse_store_start(out, *last);
    } else {
        sse_compute8::<EVEN_ODD>(cells, out, carry, last);
    }
}

/// [`sse_step8`] of `cells` that are not all 0. O(1).
#[target_feature(enable = "sse4.2")]
fn sse_compute8<const EVEN_ODD: bool>(
    cells: [__m128i; 2],
    out: &mut [u8],
    carry: &mut __m128i,
    last: &mut __m128i,
) {
    let coverage = sse_coverage::<EVEN_ODD>(cells, carry);
    sse_store_start(out, coverage);
    *last = _mm_shuffle_epi8(coverage, _mm_set1_epi8(7));
}

/// [`sse_step8`] of 4 cells in a vector, or of the first `out.len()` of
/// them, fewer. O(1).
#[target_feature(enable = "sse4.2")]
fn sse_step4<const EVEN_ODD: bool>(
    cells: __m128i,
    out: &mut [u8],
    carry: &mut __m128i,
    last: &mut __m128i,
) {
    if _mm_testz_si128(cells, cells) != 0 {
        sse_store_start(out, *last);
    } else {
        let magnitudes = sse_magnitudes::<EVEN_ODD>(sse_sums(cells, carry));
        let coverage = sse_scale_words(_mm_packus_epi32(magnitudes, magnitudes));
        sse_store_start(out, coverage);
        *last = _mm_shuffle_epi8(coverage, _mm_set1_epi8(3));
    }
}

/// [`avx2_coverage`] of 8 cells in two vectors. O(1).
#[target_feature(enable = "sse4.2")]
fn sse_coverage<const EVEN_ODD: bool>(cells: [__m128i; 2], carry: &mut __m128i) -> __m128i {
    let low = sse_magnitudes::<EVEN_ODD>(sse_sums(cells[0], carry));
    let high = sse_magnitudes::<EVEN_ODD>(sse_sums(cells[1], carry));
    sse_scale_words(_mm_packus_epi32(low, high))
}

/// The coverage bytes of 8 words, each a pixel's coverage on 0 to `FULL`
/// held to 65.535, in the low 8 bytes and again in the high: the
/// reference's scale `(v × 255 + 2¹⁵) >> 16`, as ⌊510 v / 2¹⁶⌋ halved,
/// rounding up, since ⌊(⌊x⌋ + 1) / 2⌋ = ⌊(x + 1) / 2⌋. `FULL`, and the
/// greater magnitudes nonzero clamps to it, held to 65.535 give its byte,
/// 255, and `i32::MIN`'s, held to 0, the reference's wrapped 0. O(1).
#[target_feature(enable = "sse4.2")]
fn sse_scale_words(words: __m128i) -> __m128i {
    let doubled = _mm_mulhi_epu16(words, _mm_set1_epi16(510));
    let scaled = _mm_avg_epu16(doubled, _mm_setzero_si128());
    _mm_packus_epi16(scaled, scaled)
}

/// `bytes` into `out`. O(1).
#[target_feature(enable = "sse4.2")]
fn sse_store(out: &mut [u8; 16], bytes: __m128i) {
    // SAFETY: `out` is 16 writable bytes, and the store takes any
    // alignment.
    unsafe { _mm_storeu_si128(out.as_mut_ptr().cast(), bytes) }
}

/// The first `out.len()` of `bytes`, at most 8, into `out`: 8 as one
/// store, fewer as two stores of 4 or of 2, which overlap, or one byte.
/// O(1).
#[target_feature(enable = "sse4.2")]
fn sse_store_start(out: &mut [u8], bytes: __m128i) {
    let len = out.len();
    if len >= 8 {
        let out: &mut [u8; 8] = (&mut out[..8]).try_into().expect("8 bytes");
        // As a double, the bytes the two branches of a step store stay in
        // a vector register where LLVM merges the stores, not moved through
        // a general one; the store keeps every bit.
        let bytes = _mm_cvtsd_f64(_mm_castsi128_pd(bytes));
        // SAFETY: `out` is 8 writable bytes, and the unaligned write takes
        // any alignment.
        unsafe { out.as_mut_ptr().cast::<f64>().write_unaligned(bytes) };
        return;
    }
    let word = _mm_cvtsi128_si64(bytes) as u64;
    if len >= 4 {
        out[..4].copy_from_slice(&(word as u32).to_le_bytes());
        let end = (word >> (8 * (len - 4))) as u32;
        out[len - 4..].copy_from_slice(&end.to_le_bytes());
    } else if len >= 2 {
        out[..2].copy_from_slice(&(word as u16).to_le_bytes());
        let end = (word >> (8 * (len - 2))) as u16;
        out[len - 2..].copy_from_slice(&end.to_le_bytes());
    } else if let Some(byte) = out.first_mut() {
        *byte = word as u8;
    }
}

/// [`avx2_supersampled_row`] over 4 lanes, 4 pixels a step, each pixel a
/// group. O(n) for n cells.
#[target_feature(enable = "sse4.2")]
fn sse_supersampled_row<const EVEN_ODD: bool>(cells: &[i32], out: &mut [u8], start: i32) {
    let mut carry = _mm_set1_epi32(start);
    let mut filled = _mm_slli_epi32::<2>(sse_fill::<EVEN_ODD>(carry));
    let mut subrows = subrows(cells, 16);
    let mut bytes = out.chunks_exact_mut(4);
    for bytes in &mut bytes {
        let block = subrows
            .each_mut()
            .map(|chunks| chunks.next().expect("16 cells per 4 pixels"));
        let totals = std::array::from_fn(|pixel| {
            let cells = block.map(|cells| sse_load(&cells[4 * pixel..]));
            sse_group::<EVEN_ODD>(cells, &mut carry, &mut filled)
        });
        bytes.copy_from_slice(&_mm_cvtsi128_si32(sse_pixels(totals)).to_le_bytes());
    }
    let bytes = bytes.into_remainder();
    if bytes.is_empty() {
        return;
    }
    let rest = subrows.each_ref().map(|chunks| chunks.remainder());
    let mut totals = [_mm_setzero_si128(); 4];
    for (pixel, total) in totals.iter_mut().enumerate().take(bytes.len()) {
        let cells = rest.map(|cells| sse_load(&cells[4 * pixel..]));
        *total = sse_group::<EVEN_ODD>(cells, &mut carry, &mut filled);
    }
    sse_store_start(bytes, sse_pixels(totals));
}

/// [`avx2_group`] over 4 lanes, of 1 pixel: lane s sums subrow s's 4
/// values. O(1).
#[target_feature(enable = "sse4.2")]
fn sse_group<const EVEN_ODD: bool>(
    cells: [__m128i; 4],
    carry: &mut __m128i,
    filled: &mut __m128i,
) -> __m128i {
    let [a, b, c, d] = cells;
    let any = _mm_or_si128(_mm_or_si128(a, b), _mm_or_si128(c, d));
    if _mm_testz_si128(any, any) != 0 {
        return *filled;
    }
    let (ab, ab_high) = (_mm_unpacklo_epi32(a, b), _mm_unpackhi_epi32(a, b));
    let (cd, cd_high) = (_mm_unpacklo_epi32(c, d), _mm_unpackhi_epi32(c, d));
    let columns = [
        _mm_unpacklo_epi64(ab, cd),
        _mm_unpackhi_epi64(ab, cd),
        _mm_unpacklo_epi64(ab_high, cd_high),
        _mm_unpackhi_epi64(ab_high, cd_high),
    ];
    let coverage = columns.map(|column| {
        *carry = _mm_add_epi32(*carry, column);
        sse_fill::<EVEN_ODD>(*carry)
    });
    *filled = _mm_slli_epi32::<2>(coverage[3]);
    let pairs = [0, 2].map(|m| _mm_add_epi32(coverage[m], coverage[m + 1]));
    _mm_add_epi32(pairs[0], pairs[1])
}

/// [`avx2_pixels`] of 4 pixels, in the low 4 bytes. O(1).
#[target_feature(enable = "sse4.2")]
fn sse_pixels(totals: [__m128i; 4]) -> __m128i {
    let pixels = _mm_hadd_epi32(
        _mm_hadd_epi32(totals[0], totals[1]),
        _mm_hadd_epi32(totals[2], totals[3]),
    );
    sse_bytes(sse_scale(pixels))
}

/// The first 4 of `cells`, or all of fewer, in a vector's lanes, the lanes
/// past them 0. O(1).
#[target_feature(enable = "sse4.2")]
fn sse_load_start(cells: &[i32]) -> __m128i {
    match *cells {
        [] => _mm_setzero_si128(),
        [a] => _mm_setr_epi32(a, 0, 0, 0),
        [a, b] => _mm_setr_epi32(a, b, 0, 0),
        [a, b, c] => _mm_setr_epi32(a, b, c, 0),
        _ => sse_load(cells),
    }
}

/// The first 4 of `cells` in a vector's lanes. O(1).
#[target_feature(enable = "sse4.2")]
fn sse_load(cells: &[i32]) -> __m128i {
    let cells: &[i32; 4] = cells[..4].try_into().expect("4 cells");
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
    *carry = _mm_shuffle_epi32::<0xff>(running);
    running
}

/// [`avx2_magnitudes`] over 4 lanes. O(1).
#[target_feature(enable = "sse4.2")]
fn sse_magnitudes<const EVEN_ODD: bool>(sums: __m128i) -> __m128i {
    if EVEN_ODD {
        _mm_abs_epi32(_mm_srai_epi32::<15>(_mm_slli_epi32::<15>(sums)))
    } else {
        _mm_abs_epi32(sums)
    }
}

/// [`avx2_fill`] over 4 lanes. O(1).
#[target_feature(enable = "sse4.2")]
fn sse_fill<const EVEN_ODD: bool>(sums: __m128i) -> __m128i {
    let magnitudes = sse_magnitudes::<EVEN_ODD>(sums);
    if EVEN_ODD {
        magnitudes
    } else {
        _mm_min_epi32(magnitudes, _mm_set1_epi32(FULL))
    }
}

/// [`avx2_scale`] over 4 lanes. O(1).
#[target_feature(enable = "sse4.2")]
fn sse_scale(total: __m128i) -> __m128i {
    let times = _mm_sub_epi32(_mm_slli_epi32::<8>(total), total);
    let rounded = _mm_add_epi32(times, _mm_set1_epi32(1 << 19));
    _mm_srai_epi32::<20>(rounded)
}

/// The low byte of each lane, the R8 texels of its 4 pixels, in the low 4
/// bytes. O(1).
#[target_feature(enable = "sse4.2")]
fn sse_bytes(lanes: __m128i) -> __m128i {
    let low = _mm_setr_epi8(0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    _mm_shuffle_epi8(lanes, low)
}

/// [`Kernel::lines`](super::Kernel::lines) in AVX2 (4 lines per step), but
/// for lines that need a split or pass `limit`: returns the work of walking
/// them, or `None` with `out` restored so the reference splits them.
/// Specialises `factor == 1` (subtract only) and `factor == 4` (shift left
/// by 2) to avoid 32-bit multiplies. O(p) for p points.
#[target_feature(enable = "avx2")]
pub(super) fn lines_avx2(
    points: &[[i32; 2]],
    ends: &[usize],
    origin: [i32; 2],
    factor: i32,
    out: &mut Vec<Line>,
    limit: u64,
) -> Option<u64> {
    match factor {
        1 => lines_avx2_mode::<0>(points, ends, origin, factor, out, limit),
        4 => lines_avx2_mode::<1>(points, ends, origin, factor, out, limit),
        _ => lines_avx2_mode::<2>(points, ends, origin, factor, out, limit),
    }
}

/// [`lines_avx2`] specialised for `MODE`: 0 for `factor == 1`, 1 for
/// `factor == 4`, 2 for any other factor. O(p) for p points.
#[target_feature(enable = "avx2")]
fn lines_avx2_mode<const MODE: u8>(
    points: &[[i32; 2]],
    ends: &[usize],
    origin: [i32; 2],
    factor: i32,
    out: &mut Vec<Line>,
    limit: u64,
) -> Option<u64> {
    const _: () = assert!(LINE_BLOCK.is_multiple_of(4));
    let first = out.len();
    let shift256 = _mm256_setr_epi32(
        origin[0], origin[1], origin[0], origin[1], origin[0], origin[1], origin[0], origin[1],
    );
    let scale256 = _mm256_set1_epi32(factor);
    let shift128 = _mm256_castsi256_si128(shift256);
    let scale128 = _mm256_castsi256_si128(scale256);
    let mut measure = MeasureAvx2 {
        cells: _mm256_setzero_si256(),
        widest: _mm256_setzero_si256(),
        checked: 0,
    };
    let mut unchecked = 0;
    let mut start = 0;
    for &end in ends {
        let contour = &points[start..end];
        start = end;
        let Some(&head) = contour.first() else {
            continue;
        };
        let (quads, rem) = contour.split_at(contour.len() & !3);
        if let Some((first_quad, mut quads)) = quads.split_first_chunk::<4>() {
            let mut prev = avx_moved::<MODE>(avx_quad(first_quad), shift256, scale256);
            while quads.len() > LINE_BLOCK {
                let block;
                (block, quads) = quads.split_at(LINE_BLOCK);
                let slots = sse_slots(out, LINE_BLOCK);
                prev = avx_steps::<MODE>(prev, block, slots, (shift256, scale256), &mut measure);
                // SAFETY: `avx_steps` wrote `LINE_BLOCK` lines into the room
                // `sse_slots` reserved.
                unsafe { out.set_len(out.len() + LINE_BLOCK) };
                if measure.past(out.len() - first, limit) {
                    out.truncate(first);
                    return None;
                }
                unchecked = 0;
            }
            let made = quads.len() + 4;
            let slots = sse_slots(out, made + rem.len());
            let (main_slots, rem_slots) = slots.split_at_mut(made);
            let (step_slots, closing4) = main_slots.split_at_mut(quads.len());
            prev = avx_steps::<MODE>(prev, quads, step_slots, (shift256, scale256), &mut measure);
            let next_pt = *rem.first().unwrap_or(&head);
            let next_v = avx_moved::<MODE>(
                _mm256_zextsi128_si256(_mm_setr_epi32(next_pt[0], next_pt[1], 0, 0)),
                shift256,
                scale256,
            );
            avx_lines4(
                prev,
                next_v,
                closing4.try_into().expect("four lines"),
                &mut measure,
            );
            match *rem {
                [] => {}
                [r0] => {
                    let tail = sse_moved_mode::<MODE>(
                        _mm_setr_epi32(r0[0], r0[1], head[0], head[1]),
                        shift128,
                        scale128,
                    );
                    sse_put(&mut rem_slots[0], tail);
                    measure.add_alone(tail);
                }
                [r0, r1] => {
                    let p = sse_moved_mode::<MODE>(
                        _mm_setr_epi32(r0[0], r0[1], r1[0], r1[1]),
                        shift128,
                        scale128,
                    );
                    let h = sse_moved_mode::<MODE>(
                        _mm_setr_epi32(head[0], head[1], 0, 0),
                        shift128,
                        scale128,
                    );
                    avx_sse_lines2(p, h, rem_slots.try_into().expect("two lines"), &mut measure);
                }
                [r0, r1, r2] => {
                    let p = sse_moved_mode::<MODE>(
                        _mm_setr_epi32(r0[0], r0[1], r1[0], r1[1]),
                        shift128,
                        scale128,
                    );
                    let tail = sse_moved_mode::<MODE>(
                        _mm_setr_epi32(r2[0], r2[1], head[0], head[1]),
                        shift128,
                        scale128,
                    );
                    avx_sse_lines2(
                        p,
                        tail,
                        (&mut rem_slots[..2]).try_into().expect("two lines"),
                        &mut measure,
                    );
                    sse_put(&mut rem_slots[2], tail);
                    measure.add_alone(tail);
                }
                _ => unreachable!("remainder of split by 4 is at most 3"),
            }
            // SAFETY: all `made + rem.len()` slots were initialised above.
            unsafe { out.set_len(out.len() + made + rem.len()) };
            unchecked += made + rem.len();
        } else {
            match *contour {
                [p0] => {
                    let tail = sse_moved_mode::<MODE>(
                        _mm_setr_epi32(p0[0], p0[1], p0[0], p0[1]),
                        shift128,
                        scale128,
                    );
                    sse_put(&mut sse_slots(out, 1)[0], tail);
                    measure.add_alone(tail);
                    // SAFETY: 1 slot reserved and initialised above.
                    unsafe { out.set_len(out.len() + 1) };
                    unchecked += 1;
                }
                [p0, p1] => {
                    let p = sse_moved_mode::<MODE>(
                        _mm_setr_epi32(p0[0], p0[1], p1[0], p1[1]),
                        shift128,
                        scale128,
                    );
                    let h = sse_moved_mode::<MODE>(
                        _mm_setr_epi32(p0[0], p0[1], 0, 0),
                        shift128,
                        scale128,
                    );
                    let slots = sse_slots(out, 2);
                    avx_sse_lines2(p, h, slots.try_into().expect("two lines"), &mut measure);
                    // SAFETY: 2 slots reserved and initialised above.
                    unsafe { out.set_len(out.len() + 2) };
                    unchecked += 2;
                }
                [p0, p1, p2] => {
                    let p = sse_moved_mode::<MODE>(
                        _mm_setr_epi32(p0[0], p0[1], p1[0], p1[1]),
                        shift128,
                        scale128,
                    );
                    let tail = sse_moved_mode::<MODE>(
                        _mm_setr_epi32(p2[0], p2[1], p0[0], p0[1]),
                        shift128,
                        scale128,
                    );
                    let slots = sse_slots(out, 3);
                    avx_sse_lines2(
                        p,
                        tail,
                        (&mut slots[..2]).try_into().expect("two lines"),
                        &mut measure,
                    );
                    sse_put(&mut slots[2], tail);
                    measure.add_alone(tail);
                    // SAFETY: 3 slots reserved and initialised above.
                    unsafe { out.set_len(out.len() + 3) };
                    unchecked += 3;
                }
                _ => unreachable!("contour length < 4 and non-empty"),
            }
        }
        if unchecked >= LINE_BLOCK {
            if measure.past(out.len() - first, limit) {
                out.truncate(first);
                return None;
            }
            unchecked = 0;
        }
    }
    if measure.past(out.len() - first, limit) {
        out.truncate(first);
        return None;
    }
    Some(CROSSING * ((out.len() - first) as u64 + measure.checked))
}

/// 8-lane AVX2 extent and cell accumulator for [`lines_avx2`].
struct MeasureAvx2 {
    cells: __m256i,
    widest: __m256i,
    checked: u64,
}

impl MeasureAvx2 {
    /// Adds the extents of 4 lines whose start and end points lie lane by lane
    /// in `a` and `b`. O(1).
    #[target_feature(enable = "avx2")]
    fn add4(&mut self, a: __m256i, b: __m256i) {
        let extents = _mm256_sub_epi32(_mm256_max_epi32(a, b), _mm256_min_epi32(a, b));
        let rounded = _mm256_add_epi32(extents, _mm256_set1_epi32(UNIT - 1));
        let cells = _mm256_srli_epi32::<{ UNIT.trailing_zeros() as i32 }>(rounded);
        self.cells = _mm256_add_epi32(self.cells, cells);
        self.widest = _mm256_max_epu32(self.widest, extents);
    }

    /// Adds the extents of 2 lines whose start and end points lie in `a` and `b`.
    /// O(1).
    #[target_feature(enable = "avx2")]
    fn add2(&mut self, a: __m128i, b: __m128i) {
        let extents = _mm_sub_epi32(_mm_max_epi32(a, b), _mm_min_epi32(a, b));
        let rounded = _mm_add_epi32(extents, _mm_set1_epi32(UNIT - 1));
        let cells = _mm_srli_epi32::<{ UNIT.trailing_zeros() as i32 }>(rounded);
        self.cells = _mm256_add_epi32(self.cells, _mm256_zextsi128_si256(cells));
        self.widest = _mm256_max_epu32(self.widest, _mm256_zextsi128_si256(extents));
    }

    /// Adds the extents of one line whose ends are `line`'s two 64-bit halves.
    /// O(1).
    #[target_feature(enable = "avx2")]
    fn add_alone(&mut self, line: __m128i) {
        let ends = _mm_shuffle_epi32::<0b01_00_11_10>(line);
        let extents = _mm_sub_epi32(_mm_max_epi32(line, ends), _mm_min_epi32(line, ends));
        let rounded = _mm_add_epi32(extents, _mm_set1_epi32(UNIT - 1));
        let cells = _mm_and_si128(
            _mm_srli_epi32::<{ UNIT.trailing_zeros() as i32 }>(rounded),
            _mm_set_epi64x(0, -1),
        );
        self.cells = _mm256_add_epi32(self.cells, _mm256_zextsi128_si256(cells));
        self.widest = _mm256_max_epu32(self.widest, _mm256_zextsi128_si256(extents));
    }

    /// Whether `lines` lines with the measured cells need a split or pass
    /// `limit`, folding the 8 vector lanes into `checked`. O(1).
    #[target_feature(enable = "avx2")]
    fn past(&mut self, lines: usize, limit: u64) -> bool {
        let c = _mm_add_epi32(
            _mm256_castsi256_si128(self.cells),
            _mm256_extracti128_si256::<1>(self.cells),
        );
        let c = _mm_add_epi32(c, _mm_shuffle_epi32::<0b01_00_11_10>(c));
        let c = _mm_add_epi32(c, _mm_shuffle_epi32::<0b10_11_00_01>(c));
        self.checked += u64::from(_mm_cvtsi128_si32(c) as u32);
        self.cells = _mm256_setzero_si256();
        let w = _mm_max_epu32(
            _mm256_castsi256_si128(self.widest),
            _mm256_extracti128_si256::<1>(self.widest),
        );
        let w = _mm_max_epu32(w, _mm_shuffle_epi32::<0b01_00_11_10>(w));
        let w = _mm_max_epu32(w, _mm_shuffle_epi32::<0b10_11_00_01>(w));
        let extent = _mm_cvtsi128_si32(w) as u32;
        extent > MAX_EXTENT as u32 || CROSSING * (lines as u64 + self.checked) > limit
    }
}

/// Loads four points into an AVX2 vector. O(1).
#[target_feature(enable = "avx2")]
fn avx_quad(quad: &[[i32; 2]; 4]) -> __m256i {
    // SAFETY: `quad` is 32 readable bytes, and the load takes any alignment.
    unsafe { _mm256_loadu_si256(quad.as_ptr().cast()) }
}

/// Moves `v`'s four points by −`shift` and scales by `MODE` (0: ×1, 1: ×4,
/// 2: ×`scale`), wrapping in 32 bits. O(1).
#[target_feature(enable = "avx2")]
fn avx_moved<const MODE: u8>(v: __m256i, shift: __m256i, scale: __m256i) -> __m256i {
    let d = _mm256_sub_epi32(v, shift);
    match MODE {
        0 => d,
        1 => _mm256_slli_epi32::<2>(d),
        _ => _mm256_mullo_epi32(d, scale),
    }
}

/// Steps through 4-point chunks of `points`, writing 4 lines per step into
/// `slots` and returning the last 4-point vector. O(n) for n points.
#[target_feature(enable = "avx2")]
fn avx_steps<const MODE: u8>(
    mut prev: __m256i,
    points: &[[i32; 2]],
    slots: &mut [MaybeUninit<Line>],
    (shift, scale): (__m256i, __m256i),
    measure: &mut MeasureAvx2,
) -> __m256i {
    for (quad, slots) in points.chunks_exact(4).zip(slots.chunks_exact_mut(4)) {
        let quad = quad.try_into().expect("four points");
        let next = avx_moved::<MODE>(avx_quad(quad), shift, scale);
        avx_lines4(prev, next, slots.try_into().expect("four lines"), measure);
        prev = next;
    }
    prev
}

/// Writes the 4 lines from `prev = [p0, p1, p2, p3]` to `[p1, p2, p3, p4]`
/// (where `p4` is `next`'s first point) into `slots` and measures them. O(1).
#[target_feature(enable = "avx2")]
fn avx_lines4(
    prev: __m256i,
    next: __m256i,
    slots: &mut [MaybeUninit<Line>; 4],
    measure: &mut MeasureAvx2,
) {
    let mid = _mm256_permute2x128_si256::<0x21>(prev, next);
    let shifted = _mm256_alignr_epi8::<8>(mid, prev);
    let u_lo = _mm256_unpacklo_epi64(prev, shifted);
    let u_hi = _mm256_unpackhi_epi64(prev, shifted);
    let l01 = _mm256_permute2x128_si256::<0x20>(u_lo, u_hi);
    let l23 = _mm256_permute2x128_si256::<0x31>(u_lo, u_hi);
    // SAFETY: `slots` holds 4 contiguous `Line`s (64 bytes), unaligned stores.
    unsafe {
        _mm256_storeu_si256(slots.as_mut_ptr().cast(), l01);
        _mm256_storeu_si256(slots.as_mut_ptr().add(2).cast(), l23);
    }
    measure.add4(prev, shifted);
}

/// Writes 2 remainder lines from `prev` and `next` into `slots` and measures
/// them into `measure`. O(1).
#[target_feature(enable = "avx2")]
fn avx_sse_lines2(
    prev: __m128i,
    next: __m128i,
    slots: &mut [MaybeUninit<Line>; 2],
    measure: &mut MeasureAvx2,
) {
    let second = _mm_alignr_epi8::<8>(next, prev);
    sse_put(&mut slots[0], prev);
    sse_put(&mut slots[1], second);
    measure.add2(prev, second);
}

/// [`Kernel::lines`](super::Kernel::lines) in SSE4.2, but for lines that
/// need a split or pass `limit`: the work of walking them, or `None`,
/// `out` then as it was, for the reference to make them. Each step loads a
/// contour's next two points, moved and scaled, as a vector and makes two
/// lines: the vector before it, its two points, and that vector's second
/// point to the step's first, aligned from both. Their lanes' differences
/// are the two lines' extents, which add the cells `line_work` counts and
/// keep the greatest. A contour's last step takes its first point after
/// its last pair, and an odd contour's last point before it, its closing
/// line then a line of its own. The lines are checked after each block of
/// a contour's steps, after a contour once a block of lines is unchecked,
/// so at most every 2 × [`LINE_BLOCK`] + 2 lines, and at the end. The
/// reference checks more often, but as the work and the widest extent
/// only grow, its outcome is the one all the lines give, which the last
/// check finds: past the limit or with an extent to split, both take the
/// reference's splitting path. O(p) for p points.
#[target_feature(enable = "sse4.2")]
pub(super) fn lines_sse42(
    points: &[[i32; 2]],
    ends: &[usize],
    origin: [i32; 2],
    factor: i32,
    out: &mut Vec<Line>,
    limit: u64,
) -> Option<u64> {
    match factor {
        1 => lines_sse42_mode::<0>(points, ends, origin, factor, out, limit),
        4 => lines_sse42_mode::<1>(points, ends, origin, factor, out, limit),
        _ => lines_sse42_mode::<2>(points, ends, origin, factor, out, limit),
    }
}

/// [`lines_sse42`] specialised for `MODE`: 0 for `factor == 1`, 1 for
/// `factor == 4`, 2 for any other factor. O(p) for p points.
#[target_feature(enable = "sse4.2")]
fn lines_sse42_mode<const MODE: u8>(
    points: &[[i32; 2]],
    ends: &[usize],
    origin: [i32; 2],
    factor: i32,
    out: &mut Vec<Line>,
    limit: u64,
) -> Option<u64> {
    const STEPS: usize = LINE_BLOCK / 2;
    let first = out.len();
    let shift = _mm_setr_epi32(origin[0], origin[1], origin[0], origin[1]);
    let scale = _mm_set1_epi32(factor);
    let mut measure = Measure {
        cells: _mm_setzero_si128(),
        widest: _mm_setzero_si128(),
        checked: 0,
    };
    // The lines made since the last check.
    let mut unchecked = 0;
    let mut start = 0;
    for &end in ends {
        let contour = &points[start..end];
        start = end;
        let Some(&head) = contour.first() else {
            continue;
        };
        // Its pairs of points, and an odd contour's last point.
        let (pairs, rest) = contour.split_at(contour.len() & !1);
        let last = *rest.first().unwrap_or(&head);
        let tail = _mm_setr_epi32(last[0], last[1], head[0], head[1]);
        let tail = sse_moved_mode::<MODE>(tail, shift, scale);
        if let Some((pair, mut pairs)) = pairs.split_first_chunk::<2>() {
            let mut prev = sse_moved_mode::<MODE>(sse_pair(pair), shift, scale);
            // A contour past a block makes its steps a block at a time.
            while pairs.len() > 2 * STEPS {
                let block;
                (block, pairs) = pairs.split_at(2 * STEPS);
                let slots = sse_slots(out, 2 * STEPS);
                prev = sse_steps::<MODE>(prev, block, slots, (shift, scale), &mut measure);
                // SAFETY: the steps wrote the lines past its length, within
                // the room `sse_slots` reserved.
                unsafe { out.set_len(out.len() + 2 * STEPS) };
                if measure.past(out.len() - first, limit) {
                    out.truncate(first);
                    return None;
                }
                unchecked = 0;
            }
            let made = pairs.len() + 2;
            let slots = sse_slots(out, made + rest.len());
            let (steps, alone) = slots.split_at_mut(made);
            let (steps, closing) = steps.split_at_mut(made - 2);
            prev = sse_steps::<MODE>(prev, pairs, steps, (shift, scale), &mut measure);
            let closing: &mut [_; 2] = closing.try_into().expect("two lines");
            sse_lines(prev, tail, closing, &mut measure);
            if let Some(slot) = alone.first_mut() {
                sse_put(slot, tail);
                measure.add_alone(tail);
            }
            // SAFETY: as above.
            unsafe { out.set_len(out.len() + made + rest.len()) };
            unchecked += made + rest.len();
        } else {
            sse_put(&mut sse_slots(out, 1)[0], tail);
            measure.add_alone(tail);
            // SAFETY: as above.
            unsafe { out.set_len(out.len() + 1) };
            unchecked += 1;
        }
        if unchecked >= LINE_BLOCK {
            if measure.past(out.len() - first, limit) {
                out.truncate(first);
                return None;
            }
            unchecked = 0;
        }
    }
    if measure.past(out.len() - first, limit) {
        out.truncate(first);
        return None;
    }
    Some(CROSSING * ((out.len() - first) as u64 + measure.checked))
}

/// What [`lines_sse42`] measures of its lines: each lane's sum of their
/// cells, ⌈d / `UNIT`⌉ for each extent d, since the last check, at most
/// 1.024 a line within [`MAX_EXTENT`] and at most 2 × [`LINE_BLOCK`] + 2
/// lines, so the four lanes' sum, which [`Measure::past`] takes in 32
/// bits, stays within them; each lane's greatest extent; and the cells
/// checked.
struct Measure {
    cells: __m128i,
    widest: __m128i,
    checked: u64,
}

impl Measure {
    /// Adds the extents of the lines whose ends are the lanes of `a` and
    /// `b` lane by lane: their differences, exact in 32 bits unsigned as
    /// the greater less the lesser. A difference past 2³² − 256 wraps its
    /// cells, which only a line that passes `MAX_EXTENT`, and so takes the
    /// reference, has. O(1).
    #[target_feature(enable = "sse4.2")]
    fn add(&mut self, a: __m128i, b: __m128i) {
        let extents = _mm_sub_epi32(_mm_max_epi32(a, b), _mm_min_epi32(a, b));
        self.add_extents(extents, _mm_set1_epi32(-1));
    }

    /// Adds the extents of the line whose two ends are `line`'s halves.
    /// O(1).
    #[target_feature(enable = "sse4.2")]
    fn add_alone(&mut self, line: __m128i) {
        let ends = _mm_shuffle_epi32::<0b01_00_11_10>(line);
        let extents = _mm_sub_epi32(_mm_max_epi32(line, ends), _mm_min_epi32(line, ends));
        self.add_extents(extents, _mm_set_epi64x(0, -1));
    }

    /// Adds `extents`' cells in the lanes `lanes` sets, and their greatest.
    /// O(1).
    #[target_feature(enable = "sse4.2")]
    fn add_extents(&mut self, extents: __m128i, lanes: __m128i) {
        let rounded = _mm_add_epi32(extents, _mm_set1_epi32(UNIT - 1));
        let cells = _mm_srli_epi32::<{ UNIT.trailing_zeros() as i32 }>(rounded);
        let cells = _mm_and_si128(cells, lanes);
        self.cells = _mm_add_epi32(self.cells, cells);
        self.widest = _mm_max_epu32(self.widest, extents);
    }

    /// Whether `lines` lines with the cells measured need a split or pass
    /// `limit`, the reference's test of them; the lanes' cells move into
    /// the cells checked. O(1).
    #[target_feature(enable = "sse4.2")]
    fn past(&mut self, lines: usize, limit: u64) -> bool {
        let halves = _mm_add_epi32(self.cells, _mm_shuffle_epi32::<0b01_00_11_10>(self.cells));
        let sum = _mm_add_epi32(halves, _mm_shuffle_epi32::<0b10_11_00_01>(halves));
        self.checked += u64::from(_mm_cvtsi128_si32(sum) as u32);
        self.cells = _mm_setzero_si128();
        let widest = _mm_max_epu32(self.widest, _mm_shuffle_epi32::<0b01_00_11_10>(self.widest));
        let widest = _mm_max_epu32(widest, _mm_shuffle_epi32::<0b10_11_00_01>(widest));
        let extent = _mm_cvtsi128_si32(widest) as u32;
        extent > MAX_EXTENT as u32 || CROSSING * (lines as u64 + self.checked) > limit
    }
}

/// `v`'s points moved by −`shift` and scaled by `MODE` (0: ×1, 1: ×4,
/// 2: ×`scale`), wrapping, as the reference's 32-bit arithmetic does in a
/// release build. O(1).
#[target_feature(enable = "sse4.2")]
fn sse_moved_mode<const MODE: u8>(v: __m128i, shift: __m128i, scale: __m128i) -> __m128i {
    let d = _mm_sub_epi32(v, shift);
    match MODE {
        0 => d,
        1 => _mm_slli_epi32::<2>(d),
        _ => _mm_mullo_epi32(d, scale),
    }
}

/// Two points in a vector's lanes, x and y of each. O(1).
#[target_feature(enable = "sse4.2")]
fn sse_pair(pair: &[[i32; 2]; 2]) -> __m128i {
    // SAFETY: `pair` is 16 readable bytes, and the load takes any
    // alignment.
    unsafe { _mm_loadu_si128(pair.as_ptr().cast()) }
}

/// The room for `count` lines past `out`'s length, reserved. O(1) besides
/// a reallocation.
#[target_feature(enable = "sse4.2")]
fn sse_slots(out: &mut Vec<Line>, count: usize) -> &mut [MaybeUninit<Line>] {
    out.reserve(count);
    &mut out.spare_capacity_mut()[..count]
}

/// The steps from `prev` through each pair of `points`, moved and scaled
/// by `(shift, scale)` under `MODE`, their lines into `slots`, two a step,
/// measured; the last pair's vector, `prev` without any. O(n) for n points.
#[target_feature(enable = "sse4.2")]
fn sse_steps<const MODE: u8>(
    mut prev: __m128i,
    points: &[[i32; 2]],
    slots: &mut [MaybeUninit<Line>],
    (shift, scale): (__m128i, __m128i),
    measure: &mut Measure,
) -> __m128i {
    for (pair, slots) in points.chunks_exact(2).zip(slots.chunks_exact_mut(2)) {
        let pair = pair.try_into().expect("two points");
        let next = sse_moved_mode::<MODE>(sse_pair(pair), shift, scale);
        sse_lines(prev, next, slots.try_into().expect("two lines"), measure);
        prev = next;
    }
    prev
}

/// The two lines from the points of `prev` and from its second point to
/// the first of `next` into `slots`, measured. O(1).
#[target_feature(enable = "sse4.2")]
fn sse_lines(
    prev: __m128i,
    next: __m128i,
    slots: &mut [MaybeUninit<Line>; 2],
    measure: &mut Measure,
) {
    let second = _mm_alignr_epi8::<8>(next, prev);
    sse_put(&mut slots[0], prev);
    sse_put(&mut slots[1], second);
    measure.add(prev, second);
}

/// The line whose ends are `line`'s lanes into `slot`. O(1).
#[target_feature(enable = "sse4.2")]
fn sse_put(slot: &mut MaybeUninit<Line>, line: __m128i) {
    // SAFETY: `slot` is a line's 16 writable bytes, its four `i32` fields
    // in order (`repr(C)`), and the store takes any alignment.
    unsafe { _mm_storeu_si128(slot.as_mut_ptr().cast(), line) }
}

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

/// Decodes up to 8 consecutive one-byte CFF/CFF2 integers (`32..=246` ->
/// `-107..=107`) from `src` into `dst` in one AVX2 vector step, returning
/// the count (`0..=8`) before the first non-1-byte byte. Writes all 8 lanes
/// of `dst`. O(1).
#[cfg(target_feature = "avx2")]
#[inline(always)]
pub(super) fn cff_decode_1b_8_avx2(src: &[u8; 8], dst: &mut [f32; 8]) -> usize {
    // SAFETY: AVX2 is statically enabled by `cfg(target_feature = "avx2")`;
    // `src` holds 8 readable bytes and `dst` holds 8 writable `f32`s.
    unsafe {
        let bytes = _mm_loadl_epi64(src.as_ptr().cast());
        let ints = _mm256_add_epi32(_mm256_cvtepu8_epi32(bytes), _mm256_set1_epi32(-139));
        let bad = _mm256_cmpgt_epi32(_mm256_abs_epi32(ints), _mm256_set1_epi32(107));
        let mask = (_mm256_movemask_ps(_mm256_castsi256_ps(bad)) as u32) | 0x100;
        _mm256_storeu_ps(dst.as_mut_ptr(), _mm256_cvtepi32_ps(ints));
        mask.trailing_zeros() as usize
    }
}

/// Decodes up to 8 consecutive one-byte CFF/CFF2 integers (`32..=246` ->
/// `-107..=107`) from `src` into `dst` using 4-wide SSE4.2 steps, returning
/// the count (`0..=8`) before the first non-1-byte byte. May write past the
/// returned count within `dst`. O(1).
#[cfg(all(target_feature = "sse4.2", not(target_feature = "avx2")))]
#[inline(always)]
pub(super) fn cff_decode_1b_8_sse42(src: &[u8; 8], dst: &mut [f32; 8]) -> usize {
    // SAFETY: SSE4.2 is statically enabled by `cfg(target_feature = "sse4.2")`;
    // `src` holds 8 readable bytes and `dst` holds 8 writable `f32`s.
    unsafe {
        let neg139 = _mm_set1_epi32(-139);
        let lim107 = _mm_set1_epi32(107);
        let w0 = std::ptr::read_unaligned(src.as_ptr().cast::<i32>());
        let ints0 = _mm_add_epi32(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(w0)), neg139);
        let bad0 = _mm_cmpgt_epi32(_mm_abs_epi32(ints0), lim107);
        let mask0 = _mm_movemask_ps(_mm_castsi128_ps(bad0)) as u32;
        _mm_storeu_ps(dst.as_mut_ptr(), _mm_cvtepi32_ps(ints0));
        if mask0 != 0 {
            return mask0.trailing_zeros() as usize;
        }
        let w1 = std::ptr::read_unaligned(src.as_ptr().add(4).cast::<i32>());
        let ints1 = _mm_add_epi32(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(w1)), neg139);
        let bad1 = _mm_cmpgt_epi32(_mm_abs_epi32(ints1), lim107);
        let mask1 = (_mm_movemask_ps(_mm_castsi128_ps(bad1)) as u32) | 0x10;
        _mm_storeu_ps(dst.as_mut_ptr().add(4), _mm_cvtepi32_ps(ints1));
        4 + mask1.trailing_zeros() as usize
    }
}
