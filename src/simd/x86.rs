//! The x86-64 resolve and lines kernels: AVX2 over 8 resolve lanes and 4
//! lines per step, and SSE4.2 over 4 resolve lanes and 2 lines per step.
//!
//! A single-sampled row's cells are summed 8 at a time, one AVX2 vector or
//! two SSE4.2 vectors: each vector's inclusive prefix sum by shifted adds,
//! plus the row's sum before it, held in every lane, which then moves on to
//! the vector's last sum. Their coverage, held to 16 bits by an unsigned
//! saturating pack, scales to 8 bits by a multiply-high and a rounding
//! average, and packs to bytes. A row runs 16 cells a step, then 8, then 4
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
//! The lines kernels make 4 lines (AVX2, [`Avx2Lines`]) or 2 lines
//! (SSE4.2, [`Sse42Lines`]) a step through the shared [`drive_lines`]
//! driver, aligning the connecting lines across consecutive vectors and
//! measuring their extents lane by lane.

use std::arch::x86_64::*;
use std::mem::MaybeUninit;

#[cfg(any(test, target_feature = "sse4.2"))]
use super::glyf;
use super::{LinesBackend, Step, drive_lines, subrows};
use crate::raster::{FULL, FillRule, Job, Line, UNIT, fill};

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

/// The coverage byte of the sum `job`'s rows start from, a multiple of
/// [`FULL`], in every byte of a 128-bit vector. O(1).
#[target_feature(enable = "sse2")]
fn sse_start_coverage(job: &Job) -> __m128i {
    _mm_set1_epi8(if fill(job.start(), job.rule) != 0 {
        -1
    } else {
        0
    })
}

/// [`resolve_clearing_avx2`] under even-odd when `EVEN_ODD`, else nonzero.
/// O(p) for p raster pixels.
#[target_feature(enable = "avx2")]
fn avx2_job_clearing<const EVEN_ODD: bool>(job: &Job, cells: &mut [i32], out: &mut [u8]) {
    let start = _mm256_set1_epi32(job.start());
    let first = sse_start_coverage(job);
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
    let start = _mm256_set1_epi32(job.start());
    let first = sse_start_coverage(job);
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
    let start = job.start();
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
        let low = avx2_fill::<EVEN_ODD>(avx2_sums(low, carry));
        let high = avx2_fill::<EVEN_ODD>(avx2_sums(high, carry));
        let words = _mm256_packus_epi32(low, high);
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
    let coverage = avx2_fill::<EVEN_ODD>(avx2_sums(cells, carry));
    sse_scale_words(_mm_packus_epi32(
        _mm256_castsi256_si128(coverage),
        _mm256_extracti128_si256::<1>(coverage),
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
/// gives it under even-odd when `EVEN_ODD`, else nonzero. O(1).
#[target_feature(enable = "avx2")]
fn avx2_fill<const EVEN_ODD: bool>(sums: __m256i) -> __m256i {
    if EVEN_ODD {
        // The sum's low 17 bits, sign-extended, lie on −FULL to FULL − 1,
        // and their magnitude is the reference's fold, whose period of
        // 2 × FULL it keeps and which is even.
        _mm256_abs_epi32(_mm256_srai_epi32::<15>(_mm256_slli_epi32::<15>(sums)))
    } else {
        // The magnitude of `i32::MIN` is 2³¹ as an unsigned number.
        _mm256_min_epu32(_mm256_abs_epi32(sums), _mm256_set1_epi32(FULL))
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
    let start = _mm_set1_epi32(job.start());
    let first = sse_start_coverage(job);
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
    let start = _mm_set1_epi32(job.start());
    let first = sse_start_coverage(job);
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
    let start = job.start();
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
        let coverage = sse_fill::<EVEN_ODD>(sse_sums(cells, carry));
        let coverage = sse_scale_words(_mm_packus_epi32(coverage, coverage));
        sse_store_start(out, coverage);
        *last = _mm_shuffle_epi8(coverage, _mm_set1_epi8(3));
    }
}

/// [`avx2_coverage`] of 8 cells in two vectors. O(1).
#[target_feature(enable = "sse4.2")]
fn sse_coverage<const EVEN_ODD: bool>(cells: [__m128i; 2], carry: &mut __m128i) -> __m128i {
    let low = sse_fill::<EVEN_ODD>(sse_sums(cells[0], carry));
    let high = sse_fill::<EVEN_ODD>(sse_sums(cells[1], carry));
    sse_scale_words(_mm_packus_epi32(low, high))
}

/// The coverage bytes of 8 words, each a pixel's coverage on 0 to `FULL`
/// held to 65.535, in the low 8 bytes and again in the high: the
/// reference's scale `(v × 255 + 2¹⁵) >> 16`, as ⌊510 v / 2¹⁶⌋ halved,
/// rounding up, since ⌊(⌊x⌋ + 1) / 2⌋ = ⌊(x + 1) / 2⌋. `FULL` held to
/// 65.535 gives its byte, 255. O(1).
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
        // Stored as one `f64`, whose store keeps every bit.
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

/// [`avx2_fill`] over 4 lanes. O(1).
#[target_feature(enable = "sse4.2")]
fn sse_fill<const EVEN_ODD: bool>(sums: __m128i) -> __m128i {
    if EVEN_ODD {
        _mm_abs_epi32(_mm_srai_epi32::<15>(_mm_slli_epi32::<15>(sums)))
    } else {
        _mm_min_epu32(_mm_abs_epi32(sums), _mm_set1_epi32(FULL))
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

/// AVX2 backend for [`drive_lines`] (4 lines per step).
pub(super) struct Avx2Lines {
    shift256: __m256i,
    scale256: __m256i,
    shift128: __m128i,
    scale128: __m128i,
    cells: __m256i,
    widest: __m256i,
}

impl Avx2Lines {
    #[inline]
    #[target_feature(enable = "avx2")]
    fn fold_128(&mut self, (extents, cells): (__m128i, __m128i)) {
        self.cells = _mm256_add_epi32(self.cells, _mm256_zextsi128_si256(cells));
        self.widest = _mm256_max_epu32(self.widest, _mm256_zextsi128_si256(extents));
    }
}

// SAFETY: `emit` writes all 4 slots via two 256-bit stores; `close_with_tail`
// writes 4 slots via `emit` and `rem.len()` slots via `emit_tail`; `emit_tail`
// writes `pts.len()` slots for every `pts.len() < 4` (and panics otherwise).
unsafe impl LinesBackend for Avx2Lines {
    const STEP: usize = 4;
    type Vec = __m256i;

    #[target_feature(enable = "avx2")]
    unsafe fn run_mode<const MODE: u8>(
        points: &[[i32; 2]],
        ends: &[usize],
        origin: [i32; 2],
        factor: i32,
        out: &mut Vec<Line>,
        limit: u64,
    ) -> Option<u64> {
        // SAFETY: this function enables AVX2.
        unsafe { drive_lines::<MODE, Self>(points, ends, origin, factor, out, limit) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn new(origin: [i32; 2], factor: i32) -> Self {
        let shift256 = _mm256_setr_epi32(
            origin[0], origin[1], origin[0], origin[1], origin[0], origin[1], origin[0], origin[1],
        );
        let scale256 = _mm256_set1_epi32(factor);
        Self {
            shift256,
            scale256,
            shift128: _mm256_castsi256_si128(shift256),
            scale128: _mm256_castsi256_si128(scale256),
            cells: _mm256_setzero_si256(),
            widest: _mm256_setzero_si256(),
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn load<const MODE: u8>(&self, chunk: &[[i32; 2]]) -> __m256i {
        let quad: &[[i32; 2]; 4] = chunk.try_into().expect("four points");
        // SAFETY: `quad` is 32 readable bytes, and the load takes any alignment.
        let v = unsafe { _mm256_loadu_si256(quad.as_ptr().cast()) };
        avx_moved::<MODE>(v, self.shift256, self.scale256)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn emit(&mut self, prev: __m256i, next: __m256i, slots: &mut [MaybeUninit<Line>]) {
        let mid = _mm256_permute2x128_si256::<0x21>(prev, next);
        let shifted = _mm256_alignr_epi8::<8>(mid, prev);
        let u_lo = _mm256_unpacklo_epi64(prev, shifted);
        let u_hi = _mm256_unpackhi_epi64(prev, shifted);
        let l01 = _mm256_permute2x128_si256::<0x20>(u_lo, u_hi);
        let l23 = _mm256_permute2x128_si256::<0x31>(u_lo, u_hi);
        let slots: &mut [MaybeUninit<Line>; 4] = slots.try_into().expect("four lines");
        // SAFETY: `slots` holds 4 contiguous `Line`s (64 bytes), unaligned stores.
        unsafe {
            _mm256_storeu_si256(slots.as_mut_ptr().cast(), l01);
            _mm256_storeu_si256(slots.as_mut_ptr().add(2).cast(), l23);
        }
        let extents = _mm256_sub_epi32(
            _mm256_max_epi32(prev, shifted),
            _mm256_min_epi32(prev, shifted),
        );
        let rounded = _mm256_add_epi32(extents, _mm256_set1_epi32(UNIT - 1));
        let cells = _mm256_srli_epi32::<{ UNIT.trailing_zeros() as i32 }>(rounded);
        self.cells = _mm256_add_epi32(self.cells, cells);
        self.widest = _mm256_max_epu32(self.widest, extents);
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn close_with_tail<const MODE: u8>(
        &mut self,
        prev: __m256i,
        rem: &[[i32; 2]],
        head: [i32; 2],
        slots: &mut [MaybeUninit<Line>],
    ) {
        let (closing4, rem_slots) = slots.split_at_mut(4);
        let next_pt = *rem.first().unwrap_or(&head);
        let next_v = avx_moved::<MODE>(
            _mm256_zextsi128_si256(_mm_setr_epi32(next_pt[0], next_pt[1], 0, 0)),
            self.shift256,
            self.scale256,
        );
        // SAFETY: this function enables AVX2.
        unsafe {
            self.emit(prev, next_v, closing4);
            self.emit_tail::<MODE>(rem, head, rem_slots);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn emit_tail<const MODE: u8>(
        &mut self,
        pts: &[[i32; 2]],
        head: [i32; 2],
        slots: &mut [MaybeUninit<Line>],
    ) {
        debug_assert!(pts.len() < 4);
        match *pts {
            [] => {}
            [r0] => {
                let tail = sse_moved_mode::<MODE>(
                    _mm_setr_epi32(r0[0], r0[1], head[0], head[1]),
                    self.shift128,
                    self.scale128,
                );
                self.fold_128(sse_emit_alone(&mut slots[0], tail));
            }
            [r0, r1] => {
                let p = sse_moved_mode::<MODE>(
                    _mm_setr_epi32(r0[0], r0[1], r1[0], r1[1]),
                    self.shift128,
                    self.scale128,
                );
                let h = sse_moved_mode::<MODE>(
                    _mm_setr_epi32(head[0], head[1], 0, 0),
                    self.shift128,
                    self.scale128,
                );
                self.fold_128(sse_emit_two(p, h, slots.try_into().expect("two lines")));
            }
            [r0, r1, r2] => {
                let p = sse_moved_mode::<MODE>(
                    _mm_setr_epi32(r0[0], r0[1], r1[0], r1[1]),
                    self.shift128,
                    self.scale128,
                );
                let tail = sse_moved_mode::<MODE>(
                    _mm_setr_epi32(r2[0], r2[1], head[0], head[1]),
                    self.shift128,
                    self.scale128,
                );
                self.fold_128(sse_emit_two(
                    p,
                    tail,
                    (&mut slots[..2]).try_into().expect("two lines"),
                ));
                self.fold_128(sse_emit_alone(&mut slots[2], tail));
            }
            _ => unreachable!("AVX2 tail length is at most 3"),
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn flush_extents(&mut self) -> (u32, u32) {
        let c = _mm_add_epi32(
            _mm256_castsi256_si128(self.cells),
            _mm256_extracti128_si256::<1>(self.cells),
        );
        let c = _mm_add_epi32(c, _mm_shuffle_epi32::<0b01_00_11_10>(c));
        let c = _mm_add_epi32(c, _mm_shuffle_epi32::<0b10_11_00_01>(c));
        self.cells = _mm256_setzero_si256();
        let w = _mm_max_epu32(
            _mm256_castsi256_si128(self.widest),
            _mm256_extracti128_si256::<1>(self.widest),
        );
        let w = _mm_max_epu32(w, _mm_shuffle_epi32::<0b01_00_11_10>(w));
        let w = _mm_max_epu32(w, _mm_shuffle_epi32::<0b10_11_00_01>(w));
        (_mm_cvtsi128_si32(c) as u32, _mm_cvtsi128_si32(w) as u32)
    }
}

/// Moves `v`'s four points by −`shift` and scales by `MODE` (0: ×1, 1: ×4,
/// 2: ×`scale`), wrapping in 32 bits. O(1).
#[inline]
#[target_feature(enable = "avx2")]
fn avx_moved<const MODE: u8>(v: __m256i, shift: __m256i, scale: __m256i) -> __m256i {
    let d = _mm256_sub_epi32(v, shift);
    match MODE {
        0 => d,
        1 => _mm256_slli_epi32::<2>(d),
        _ => _mm256_mullo_epi32(d, scale),
    }
}

/// SSE4.2 backend for [`drive_lines`] (2 lines per step).
pub(super) struct Sse42Lines {
    shift: __m128i,
    scale: __m128i,
    cells: __m128i,
    widest: __m128i,
}

impl Sse42Lines {
    #[inline]
    #[target_feature(enable = "sse4.2")]
    fn fold_128(&mut self, (extents, cells): (__m128i, __m128i)) {
        self.cells = _mm_add_epi32(self.cells, cells);
        self.widest = _mm_max_epu32(self.widest, extents);
    }
}

// SAFETY: `emit` writes all 2 slots via `sse_emit_two`; `close_with_tail`
// writes 2 slots via `emit` plus the 3rd slot when `rem.len() == 1`;
// `emit_tail` writes 0 slots for `[]` and 1 slot for `[r0]` (all `pts.len() < 2`).
unsafe impl LinesBackend for Sse42Lines {
    const STEP: usize = 2;
    type Vec = __m128i;

    #[target_feature(enable = "sse4.2")]
    unsafe fn run_mode<const MODE: u8>(
        points: &[[i32; 2]],
        ends: &[usize],
        origin: [i32; 2],
        factor: i32,
        out: &mut Vec<Line>,
        limit: u64,
    ) -> Option<u64> {
        // SAFETY: this function enables SSE4.2.
        unsafe { drive_lines::<MODE, Self>(points, ends, origin, factor, out, limit) }
    }

    #[inline]
    #[target_feature(enable = "sse4.2")]
    unsafe fn new(origin: [i32; 2], factor: i32) -> Self {
        Self {
            shift: _mm_setr_epi32(origin[0], origin[1], origin[0], origin[1]),
            scale: _mm_set1_epi32(factor),
            cells: _mm_setzero_si128(),
            widest: _mm_setzero_si128(),
        }
    }

    #[inline]
    #[target_feature(enable = "sse4.2")]
    unsafe fn load<const MODE: u8>(&self, chunk: &[[i32; 2]]) -> __m128i {
        let pair: &[[i32; 2]; 2] = chunk.try_into().expect("two points");
        // SAFETY: `pair` is 16 readable bytes, and the load takes any alignment.
        let v = unsafe { _mm_loadu_si128(pair.as_ptr().cast()) };
        sse_moved_mode::<MODE>(v, self.shift, self.scale)
    }

    #[inline]
    #[target_feature(enable = "sse4.2")]
    unsafe fn emit(&mut self, prev: __m128i, next: __m128i, slots: &mut [MaybeUninit<Line>]) {
        self.fold_128(sse_emit_two(
            prev,
            next,
            slots.try_into().expect("two lines"),
        ));
    }

    #[inline]
    #[target_feature(enable = "sse4.2")]
    unsafe fn close_with_tail<const MODE: u8>(
        &mut self,
        prev: __m128i,
        rem: &[[i32; 2]],
        head: [i32; 2],
        slots: &mut [MaybeUninit<Line>],
    ) {
        let last = *rem.first().unwrap_or(&head);
        let tail = sse_moved_mode::<MODE>(
            _mm_setr_epi32(last[0], last[1], head[0], head[1]),
            self.shift,
            self.scale,
        );
        let (closing, alone) = slots.split_at_mut(2);
        // SAFETY: this function enables SSE4.2.
        unsafe { self.emit(prev, tail, closing) };
        if let Some(slot) = alone.first_mut() {
            self.fold_128(sse_emit_alone(slot, tail));
        }
    }

    #[inline]
    #[target_feature(enable = "sse4.2")]
    unsafe fn emit_tail<const MODE: u8>(
        &mut self,
        pts: &[[i32; 2]],
        head: [i32; 2],
        slots: &mut [MaybeUninit<Line>],
    ) {
        debug_assert!(pts.len() < 2);
        if let [r0] = *pts {
            let tail = sse_moved_mode::<MODE>(
                _mm_setr_epi32(r0[0], r0[1], head[0], head[1]),
                self.shift,
                self.scale,
            );
            self.fold_128(sse_emit_alone(&mut slots[0], tail));
        }
    }

    #[inline]
    #[target_feature(enable = "sse4.2")]
    unsafe fn flush_extents(&mut self) -> (u32, u32) {
        let halves = _mm_add_epi32(self.cells, _mm_shuffle_epi32::<0b01_00_11_10>(self.cells));
        let sum = _mm_add_epi32(halves, _mm_shuffle_epi32::<0b10_11_00_01>(halves));
        self.cells = _mm_setzero_si128();
        let widest = _mm_max_epu32(self.widest, _mm_shuffle_epi32::<0b01_00_11_10>(self.widest));
        let widest = _mm_max_epu32(widest, _mm_shuffle_epi32::<0b10_11_00_01>(widest));
        (
            _mm_cvtsi128_si32(sum) as u32,
            _mm_cvtsi128_si32(widest) as u32,
        )
    }
}

/// `v`'s points moved by −`shift` and scaled by `MODE` (0: ×1, 1: ×4,
/// 2: ×`scale`), wrapping, as the reference's 32-bit arithmetic does in a
/// release build. O(1).
#[inline]
#[target_feature(enable = "sse4.2")]
fn sse_moved_mode<const MODE: u8>(v: __m128i, shift: __m128i, scale: __m128i) -> __m128i {
    let d = _mm_sub_epi32(v, shift);
    match MODE {
        0 => d,
        1 => _mm_slli_epi32::<2>(d),
        _ => _mm_mullo_epi32(d, scale),
    }
}

/// The line whose ends are `line`'s lanes into `slot`. O(1).
#[target_feature(enable = "sse4.2")]
fn sse_put(slot: &mut MaybeUninit<Line>, line: __m128i) {
    // SAFETY: `slot` is a line's 16 writable bytes, its four `i32` fields
    // in order (`repr(C)`), and the store takes any alignment.
    unsafe { _mm_storeu_si128(slot.as_mut_ptr().cast(), line) }
}

/// Stores two connecting lines from `prev` and `next` into `slots` and returns
/// `(extents, cell_counts)` across all four coordinate lanes. O(1).
#[inline]
#[target_feature(enable = "sse4.2")]
fn sse_emit_two(
    prev: __m128i,
    next: __m128i,
    slots: &mut [MaybeUninit<Line>; 2],
) -> (__m128i, __m128i) {
    let second = _mm_alignr_epi8::<8>(next, prev);
    sse_put(&mut slots[0], prev);
    sse_put(&mut slots[1], second);
    let extents = _mm_sub_epi32(_mm_max_epi32(prev, second), _mm_min_epi32(prev, second));
    let rounded = _mm_add_epi32(extents, _mm_set1_epi32(UNIT - 1));
    let cells = _mm_srli_epi32::<{ UNIT.trailing_zeros() as i32 }>(rounded);
    (extents, cells)
}

/// Stores one closing line into `slot` and returns `(extents, cell_counts)`
/// with the high two cell lanes masked to 0 so the line's extents count once.
/// O(1).
#[inline]
#[target_feature(enable = "sse4.2")]
fn sse_emit_alone(slot: &mut MaybeUninit<Line>, line: __m128i) -> (__m128i, __m128i) {
    sse_put(slot, line);
    let ends = _mm_shuffle_epi32::<0b01_00_11_10>(line);
    let extents = _mm_sub_epi32(_mm_max_epi32(line, ends), _mm_min_epi32(line, ends));
    let rounded = _mm_add_epi32(extents, _mm_set1_epi32(UNIT - 1));
    let cells = _mm_and_si128(
        _mm_srli_epi32::<{ UNIT.trailing_zeros() as i32 }>(rounded),
        _mm_set_epi64x(0, -1),
    );
    (extents, cells)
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
