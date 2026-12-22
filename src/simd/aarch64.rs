//! The AArch64 resolve kernel: NEON over 4 lanes, which every AArch64 CPU
//! has, so the build enables it and the kernel needs no detection.
//!
//! A row's cells are summed a vector at a time: each vector's inclusive
//! prefix sum by shifted adds, plus the row's sum before it, held in every
//! lane, which then moves on to the vector's last sum. A single-sampled
//! row's coverage scales to 8 bits by a multiply and a rounding narrow
//! shift, 16 cells a step, then 8, then its last cells, padded with zeros
//! whose lanes are dropped. A job whose rows fill `out` without gaps and
//! hold whole steps, as every strip's do, runs its rows and their steps in
//! two plain loops, without slicing each row, and has a clearing resolve
//! too, which the CPU executor takes: each step sets its halves that are
//! not all 0 to 0 once read, so the job's cells are 0 afterwards. Rows of
//! one or two steps, as a strip of one or two tiles has, run their steps
//! unrolled.
//!
//! 8 single-sampled cells that are all 0, or a row's last few, leave the
//! sum as it was, so they repeat the coverage byte of the cell before them,
//! or of the row's starting sum; when the first 8 of a step of 16 are 0,
//! that byte fills all 16, which the second 8 leave when 0 too.
//!
//! A supersampled row adds its four subrows' coverage lane by lane, then
//! each pixel's four lanes by pairwise adds; a pixel whose cells are all 0
//! takes 4 times the coverage of its subrows' sums, kept since the sums
//! last moved. A row's last pixels, fewer
//! than a step's worth, run as one more step padded with zeros, whose
//! extra lanes are dropped.

use std::arch::aarch64::*;
use std::mem::MaybeUninit;

#[cfg(target_endian = "little")]
use super::glyf;
use super::{LinesBackend, Step, drive_lines, subrows};
use crate::raster::{FULL, FillRule, Job, Line, UNIT, fill};

/// [`crate::raster::resolve`] in NEON. O(p) for p raster pixels.
#[target_feature(enable = "neon")]
pub(super) fn resolve_neon(job: &Job, cells: &[i32], out: &mut [u8], stride: usize) {
    match (job.supersample, job.rule) {
        (false, FillRule::NonZero) => neon_job::<false>(job, cells, out, stride),
        (false, FillRule::EvenOdd) => neon_job::<true>(job, cells, out, stride),
        (true, FillRule::NonZero) => neon_supersampled_job::<false>(job, cells, out, stride),
        (true, FillRule::EvenOdd) => neon_supersampled_job::<true>(job, cells, out, stride),
    }
}

/// [`resolve_neon`] of a single-sampled job whose `cells`, its first
/// width × height, fill whole steps of 16 a row and whose rows lie in
/// `out` without gaps, leaving those cells 0: each step sets its halves of
/// 8 that are not all 0 to 0 once read. O(p) for p raster pixels.
#[target_feature(enable = "neon")]
pub(super) fn resolve_clearing_neon(job: &Job, cells: &mut [i32], out: &mut [u8]) {
    match job.rule {
        FillRule::NonZero => neon_job_clearing::<false>(job, cells, out),
        FillRule::EvenOdd => neon_job_clearing::<true>(job, cells, out),
    }
}

/// [`resolve_clearing_neon`] under even-odd when `EVEN_ODD`, else
/// nonzero. O(p) for p raster pixels.
#[target_feature(enable = "neon")]
fn neon_job_clearing<const EVEN_ODD: bool>(job: &Job, cells: &mut [i32], out: &mut [u8]) {
    let starts = neon_starts(job);
    let width = job.width as usize;
    let cells = &mut cells[..width * job.height as usize];
    let out = &mut out[..cells.len()];
    // A strip of one or two tiles, as most are, takes each row's steps
    // unrolled.
    match width {
        16 => neon_rows_clearing::<EVEN_ODD, 1>(cells, out, width, starts),
        32 => neon_rows_clearing::<EVEN_ODD, 2>(cells, out, width, starts),
        _ => neon_rows_clearing::<EVEN_ODD, 0>(cells, out, width, starts),
    }
}

/// [`neon_job_clearing`]'s rows of `width` cells, which is 16 × `STEPS`
/// unless `STEPS` is 0, each row's sums from `start` and its coverage
/// before any cell `first`. O(p) for p raster pixels.
#[target_feature(enable = "neon")]
fn neon_rows_clearing<const EVEN_ODD: bool, const STEPS: usize>(
    cells: &mut [i32],
    out: &mut [u8],
    width: usize,
    (start, first): (int32x4_t, uint8x16_t),
) {
    debug_assert!(STEPS == 0 || width == 16 * STEPS);
    let width = if STEPS > 0 { 16 * STEPS } else { width };
    for (cells, out) in cells
        .chunks_exact_mut(width)
        .zip(out.chunks_exact_mut(width))
    {
        let (mut carry, mut last) = (start, first);
        for (cells, bytes) in cells.chunks_exact_mut(16).zip(out.chunks_exact_mut(16)) {
            neon_step16::<EVEN_ODD, _>(cells, bytes, &mut carry, &mut last);
        }
    }
}

/// The sum `job`'s rows start from, a multiple of [`FULL`], in every lane,
/// and its coverage byte, in every byte. O(1).
#[target_feature(enable = "neon")]
fn neon_starts(job: &Job) -> (int32x4_t, uint8x16_t) {
    let sum = job.start();
    let filled = fill(sum, job.rule) != 0;
    (vdupq_n_s32(sum), vdupq_n_u8(if filled { 255 } else { 0 }))
}

/// [`resolve_neon`] of a single-sampled job, under even-odd when
/// `EVEN_ODD`, else nonzero: when its rows fill `out` without gaps and each
/// holds whole steps of 16 cells, its rows and their steps in two plain
/// loops, else each row through [`neon_row`]. O(p) for p raster pixels.
#[target_feature(enable = "neon")]
fn neon_job<const EVEN_ODD: bool>(job: &Job, cells: &[i32], out: &mut [u8], stride: usize) {
    let (start, first) = neon_starts(job);
    let (width, height) = (job.width as usize, job.height as usize);
    let cells = &cells[..width * height];
    if stride == width && width.is_multiple_of(16) {
        let rows = out[..cells.len()].chunks_exact_mut(width);
        for (cells, out) in cells.chunks_exact(width).zip(rows) {
            let (mut carry, mut last) = (start, first);
            for (cells, bytes) in cells.chunks_exact(16).zip(out.chunks_exact_mut(16)) {
                neon_step16::<EVEN_ODD, _>(cells, bytes, &mut carry, &mut last);
            }
        }
    } else {
        let mut at = 0;
        for cells in cells.chunks_exact(width) {
            neon_row::<EVEN_ODD>(cells, &mut out[at..][..width], start, first);
            at += stride;
        }
    }
}

/// [`resolve_neon`] of a supersampled job, under even-odd when
/// `EVEN_ODD`, else nonzero. O(p) for p raster pixels.
#[target_feature(enable = "neon")]
fn neon_supersampled_job<const EVEN_ODD: bool>(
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
        neon_supersampled_row::<EVEN_ODD>(cells, &mut out[at..][..width], start);
        at += stride;
    }
}

/// The coverage bytes of a row of `cells`, one per cell, into `out`, its
/// sums starting from `start`, whose coverage byte `first` holds in every
/// byte, under even-odd when `EVEN_ODD`, else nonzero: 16 cells a step,
/// then 8, then the rest. O(n) for n cells.
#[target_feature(enable = "neon")]
fn neon_row<const EVEN_ODD: bool>(
    cells: &[i32],
    out: &mut [u8],
    start: int32x4_t,
    first: uint8x16_t,
) {
    let (mut carry, mut last) = (start, first);
    let mut steps = cells.chunks_exact(16);
    let mut bytes = out.chunks_exact_mut(16);
    for (cells, bytes) in (&mut steps).zip(&mut bytes) {
        neon_step16::<EVEN_ODD, _>(cells, bytes, &mut carry, &mut last);
    }
    let mut cells = steps.remainder();
    let mut bytes = bytes.into_remainder();
    if cells.len() >= 8 {
        let step_bytes;
        (step_bytes, bytes) = bytes.split_at_mut(8);
        let step = neon_step8::<EVEN_ODD>(neon_load8(&cells[..8]), &mut carry, &mut last);
        neon_store8(step_bytes, step);
        cells = &cells[8..];
    }
    if !cells.is_empty() {
        let mut padded = [0; 8];
        padded[..cells.len()].copy_from_slice(cells);
        let step = neon_step8::<EVEN_ODD>(neon_load8(&padded), &mut carry, &mut last);
        let mut coverage = [0; 8];
        neon_store8(&mut coverage, step);
        bytes.copy_from_slice(&coverage[..bytes.len()]);
    }
}

/// The coverage bytes of 16 `cells` into `out`, 8 at a time, `carry`
/// holding the row's sum before them in every lane and then the sum after
/// them, and `last` the coverage byte of the cell before them in every
/// byte and then of their last. 8 cells that are all 0 leave the sum as it
/// was, so they repeat `last`: when the first 8 are, `last` goes into all
/// 16 bytes, which the second 8, when all 0 too, leave. O(1).
#[target_feature(enable = "neon")]
fn neon_step16<const EVEN_ODD: bool, C: Step>(
    mut cells: C,
    out: &mut [u8],
    carry: &mut int32x4_t,
    last: &mut uint8x16_t,
) {
    let out: &mut [u8; 16] = out.try_into().expect("16 bytes");
    let step: &[i32; 16] = cells.get().try_into().expect("16 cells");
    // SAFETY: `step` is 16 readable `i32`s, and the load takes any
    // alignment.
    let int32x4x4_t(a, b, c, d) = unsafe { vld1q_s32_x4(step.as_ptr()) };
    // The greater of each pair of lanes of the first 8 cells, then of the
    // second 8, as two words: each nonzero when its 8 cells are.
    let any = vpmaxq_u32(
        vreinterpretq_u32_s32(vorrq_s32(a, b)),
        vreinterpretq_u32_s32(vorrq_s32(c, d)),
    );
    let any = vreinterpretq_u64_u32(any);
    let (low, high) = (vgetq_lane_u64::<0>(any) != 0, vgetq_lane_u64::<1>(any) != 0);
    if !low {
        // SAFETY: `out` is 16 writable bytes, and the store takes any
        // alignment.
        unsafe { vst1q_u8(out.as_mut_ptr(), *last) };
        if high {
            neon_store8(
                &mut out[8..],
                neon_compute8::<EVEN_ODD>([c, d], carry, last),
            );
            neon_clear8(&mut cells, 8);
        }
    } else if !high {
        neon_store8(
            &mut out[..8],
            neon_compute8::<EVEN_ODD>([a, b], carry, last),
        );
        neon_clear8(&mut cells, 0);
        neon_store8(&mut out[8..], vget_low_u8(*last));
    } else {
        let low_bytes = neon_coverage::<EVEN_ODD>([a, b], carry);
        let high_bytes = neon_coverage::<EVEN_ODD>([c, d], carry);
        let bytes = vcombine_u8(low_bytes, high_bytes);
        // SAFETY: `out` is 16 writable bytes, and the store takes any
        // alignment.
        unsafe { vst1q_u8(out.as_mut_ptr(), bytes) };
        *last = vdupq_laneq_u8::<15>(bytes);
        neon_clear16(&mut cells);
    }
}

/// Sets the 8 cells at `at` in `cells` to 0 with one NEON store when `cells`
/// is clearing. O(1).
#[target_feature(enable = "neon")]
fn neon_clear8<C: Step>(cells: &mut C, at: usize) {
    if let Some(slice) = cells.get_mut() {
        let half: &mut [i32; 8] = (&mut slice[at..at + 8]).try_into().expect("8 cells");
        let zero = vdupq_n_s32(0);
        // SAFETY: `half` is 8 writable `i32`s, and the store takes any
        // alignment.
        unsafe { vst1q_s32_x2(half.as_mut_ptr(), int32x4x2_t(zero, zero)) };
    }
}

/// Sets all 16 cells of `cells` to 0 with one NEON store when `cells` is
/// clearing. O(1).
#[target_feature(enable = "neon")]
fn neon_clear16<C: Step>(cells: &mut C) {
    if let Some(slice) = cells.get_mut() {
        let step: &mut [i32; 16] = slice.try_into().expect("16 cells");
        let zero = vdupq_n_s32(0);
        // SAFETY: `step` is 16 writable `i32`s, and the store takes any
        // alignment.
        unsafe { vst1q_s32_x4(step.as_mut_ptr(), int32x4x4_t(zero, zero, zero, zero)) };
    }
}

/// The coverage bytes of 8 `cells`, `carry` and `last` as in
/// [`neon_step16`]: `last`'s when they are all 0. O(1).
#[target_feature(enable = "neon")]
fn neon_step8<const EVEN_ODD: bool>(
    cells: [int32x4_t; 2],
    carry: &mut int32x4_t,
    last: &mut uint8x16_t,
) -> uint8x8_t {
    let any = vorrq_s32(cells[0], cells[1]);
    if vmaxvq_u32(vreinterpretq_u32_s32(any)) == 0 {
        vget_low_u8(*last)
    } else {
        neon_compute8::<EVEN_ODD>(cells, carry, last)
    }
}

/// [`neon_step8`] of `cells` that are not all 0. O(1).
#[target_feature(enable = "neon")]
fn neon_compute8<const EVEN_ODD: bool>(
    cells: [int32x4_t; 2],
    carry: &mut int32x4_t,
    last: &mut uint8x16_t,
) -> uint8x8_t {
    let coverage = neon_coverage::<EVEN_ODD>(cells, carry);
    *last = vdupq_lane_u8::<7>(coverage);
    coverage
}

/// The coverage bytes of 8 single-sampled `cells` in two vectors, `carry`
/// holding the row's sum before them in every lane and then the sum after
/// them: each lane × 255, rounded to nearest at 16 bits by a rounding
/// narrow shift. O(1).
#[target_feature(enable = "neon")]
fn neon_coverage<const EVEN_ODD: bool>(cells: [int32x4_t; 2], carry: &mut int32x4_t) -> uint8x8_t {
    let low = neon_fill::<EVEN_ODD>(neon_sums(cells[0], carry));
    let high = neon_fill::<EVEN_ODD>(neon_sums(cells[1], carry));
    let low = vrshrn_n_s32::<16>(vmulq_n_s32(low, 255));
    let words = vrshrn_high_n_s32::<16>(low, vmulq_n_s32(high, 255));
    vreinterpret_u8_s8(vmovn_s16(words))
}

/// The 8 `cells` in two vectors. O(1).
#[target_feature(enable = "neon")]
fn neon_load8(cells: &[i32]) -> [int32x4_t; 2] {
    let cells: &[i32; 8] = cells.try_into().expect("8 cells");
    // SAFETY: `cells` is 8 readable `i32`s, and the load takes any
    // alignment.
    let int32x4x2_t(low, high) = unsafe { vld1q_s32_x2(cells.as_ptr()) };
    [low, high]
}

/// `bytes` into `out`, 8 bytes. O(1).
#[target_feature(enable = "neon")]
fn neon_store8(out: &mut [u8], bytes: uint8x8_t) {
    let out: &mut [u8; 8] = out.try_into().expect("8 bytes");
    // SAFETY: `out` is 8 writable bytes, and the store takes any
    // alignment.
    unsafe { vst1_u8(out.as_mut_ptr(), bytes) }
}

/// The coverage bytes of a supersampled row of `cells`, its four subrows
/// in turn, one per 4 × 4 cells, into `out`, each subrow's sums starting
/// from `start`, under even-odd when `EVEN_ODD`, else nonzero, 4 pixels a
/// step. O(n) for n cells.
#[target_feature(enable = "neon")]
fn neon_supersampled_row<const EVEN_ODD: bool>(cells: &[i32], out: &mut [u8], start: i32) {
    let mut carries = [vdupq_n_s32(start); 4];
    let mut filled = vshlq_n_s32::<2>(neon_fill::<EVEN_ODD>(carries[0]));
    let mut subrows = subrows(cells, 16);
    let mut bytes = out.chunks_exact_mut(4);
    for bytes in &mut bytes {
        let block = subrows.each_mut().map(|chunks| {
            let cells = chunks.next().expect("16 cells per 4 pixels");
            <&[i32; 16]>::try_from(cells).expect("16 cells")
        });
        bytes.copy_from_slice(&neon_block::<EVEN_ODD>(block, &mut carries, &mut filled));
    }
    let rest = bytes.into_remainder();
    if !rest.is_empty() {
        let mut padded = [[0; 16]; 4];
        for (padded, chunks) in padded.iter_mut().zip(&subrows) {
            let cells = chunks.remainder();
            padded[..cells.len()].copy_from_slice(cells);
        }
        let coverage = neon_block::<EVEN_ODD>(padded.each_ref(), &mut carries, &mut filled);
        rest.copy_from_slice(&coverage[..rest.len()]);
    }
}

/// The coverage bytes of 4 supersampled pixels from their four subrows' 16
/// cells each, `carries` holding each subrow's sum before them, and
/// `filled` the sum of the subrows' coverage of those sums, in every lane:
/// a pixel whose cells are all 0, which leave the sums as they were, takes
/// it for each of its four columns. O(1).
#[target_feature(enable = "neon")]
fn neon_block<const EVEN_ODD: bool>(
    subrows: [&[i32; 16]; 4],
    carries: &mut [int32x4_t; 4],
    filled: &mut int32x4_t,
) -> [u8; 4] {
    // `cells[s][k]`: subrow s's 4 cells of pixel k.
    let cells = subrows.map(|cells| {
        // SAFETY: `cells` is 16 readable `i32`s, and the load takes any
        // alignment.
        let int32x4x4_t(a, b, c, d) = unsafe { vld1q_s32_x4(cells.as_ptr()) };
        [a, b, c, d]
    });
    // `totals[k]` sums the subrows' coverage of pixel k, a lane per column.
    let mut totals = [vdupq_n_s32(0); 4];
    for (k, total) in totals.iter_mut().enumerate() {
        let any = vorrq_s32(
            vorrq_s32(cells[0][k], cells[1][k]),
            vorrq_s32(cells[2][k], cells[3][k]),
        );
        if vmaxvq_u32(vreinterpretq_u32_s32(any)) == 0 {
            *total = *filled;
            continue;
        }
        for (subrow, carry) in cells.iter().zip(carries.iter_mut()) {
            *total = vaddq_s32(*total, neon_fill::<EVEN_ODD>(neon_sums(subrow[k], carry)));
        }
        // The last column's lane sums the subrows' coverage of their sums
        // after the pixel.
        *filled = vdupq_laneq_s32::<3>(*total);
    }
    let pixels = vpaddq_s32(
        vpaddq_s32(totals[0], totals[1]),
        vpaddq_s32(totals[2], totals[3]),
    );
    let scaled = neon_scale::<20>(pixels);
    let [a, b, c, d, ..] = neon_bytes(scaled, scaled);
    [a, b, c, d]
}

/// The row's sums through each of 4 `cells`, `carry` holding the sum
/// before them in every lane and then the sum after them. O(1).
#[target_feature(enable = "neon")]
fn neon_sums(cells: int32x4_t, carry: &mut int32x4_t) -> int32x4_t {
    let zero = vdupq_n_s32(0);
    let sums = vaddq_s32(cells, vextq_s32::<3>(zero, cells));
    let sums = vaddq_s32(sums, vextq_s32::<2>(zero, sums));
    let running = vaddq_s32(sums, *carry);
    *carry = vdupq_laneq_s32::<3>(running);
    running
}

/// Each lane's coverage of its 16.16 winding, as
/// [`crate::raster::fill`] gives it under even-odd when `EVEN_ODD`, else
/// nonzero. O(1).
#[target_feature(enable = "neon")]
fn neon_fill<const EVEN_ODD: bool>(sums: int32x4_t) -> int32x4_t {
    if EVEN_ODD {
        // Both are on 0 to 2 × FULL, and the lesser is the reference's
        // fold: 2 × FULL − folded past FULL, folded up to it.
        let folded = vandq_s32(vabsq_s32(sums), vdupq_n_s32(2 * FULL - 1));
        vminq_s32(folded, vsubq_s32(vdupq_n_s32(2 * FULL), folded))
    } else {
        // The magnitude of `i32::MIN` saturates.
        vminq_s32(vqabsq_s32(sums), vdupq_n_s32(FULL))
    }
}

/// Each lane × 255, rounded to nearest at `SHIFT` bits: the scale to 8
/// bits of a supersampled pixel's 16 values at 20. O(1).
#[target_feature(enable = "neon")]
fn neon_scale<const SHIFT: i32>(total: int32x4_t) -> int32x4_t {
    let times = vsubq_s32(vshlq_n_s32::<8>(total), total);
    vshrq_n_s32::<SHIFT>(vaddq_s32(times, vdupq_n_s32(1 << (SHIFT - 1))))
}

/// The low byte of each lane of `low`, then of `high`, the R8 texels of
/// their 8 pixels: each narrowing keeps the low half. O(1).
#[target_feature(enable = "neon")]
fn neon_bytes(low: int32x4_t, high: int32x4_t) -> [u8; 8] {
    let halves = vcombine_s16(vmovn_s32(low), vmovn_s32(high));
    vget_lane_u64::<0>(vreinterpret_u64_s8(vmovn_s16(halves))).to_le_bytes()
}

/// NEON backend for [`drive_lines`] (2 lines per step).
pub(super) struct NeonLines {
    shift: int32x4_t,
    scale: int32x4_t,
    cells: uint32x4_t,
    widest: uint32x4_t,
}

impl NeonLines {
    #[inline]
    #[target_feature(enable = "neon")]
    fn emit_alone(&mut self, slot: &mut MaybeUninit<Line>, line: int32x4_t) {
        neon_put(slot, line);
        let ends = vextq_s32::<2>(line, line);
        let extents =
            vreinterpretq_u32_s32(vsubq_s32(vmaxq_s32(line, ends), vminq_s32(line, ends)));
        let rounded = vaddq_u32(extents, vdupq_n_u32(UNIT as u32 - 1));
        let cells = vshrq_n_u32::<{ UNIT.trailing_zeros() as i32 }>(rounded);
        let masked = vcombine_u32(vget_low_u32(cells), vdup_n_u32(0));
        self.cells = vaddq_u32(self.cells, masked);
        self.widest = vmaxq_u32(self.widest, extents);
    }
}

// SAFETY: `emit` writes all 2 slots via two `neon_put` stores;
// `close_with_tail` writes 2 slots via `emit` plus the 3rd slot when
// `rem.len() == 1`; `emit_tail` writes 0 slots for `[]` and 1 slot for `[r0]`
// (all `pts.len() < 2`).
unsafe impl LinesBackend for NeonLines {
    const STEP: usize = 2;
    type Vec = int32x4_t;

    #[target_feature(enable = "neon")]
    unsafe fn run_mode<const MODE: u8>(
        points: &[[i32; 2]],
        ends: &[usize],
        origin: [i32; 2],
        factor: i32,
        out: &mut Vec<Line>,
        limit: u64,
    ) -> Option<u64> {
        // SAFETY: NEON is enabled for this module.
        unsafe { drive_lines::<MODE, Self>(points, ends, origin, factor, out, limit) }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn new(origin: [i32; 2], factor: i32) -> Self {
        let shift_arr = [origin[0], origin[1], origin[0], origin[1]];
        // SAFETY: `shift_arr` holds 4 contiguous `i32`s.
        let shift = unsafe { vld1q_s32(shift_arr.as_ptr()) };
        Self {
            shift,
            scale: vdupq_n_s32(factor),
            cells: vdupq_n_u32(0),
            widest: vdupq_n_u32(0),
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn load<const MODE: u8>(&self, chunk: &[[i32; 2]]) -> int32x4_t {
        let pair: &[[i32; 2]; 2] = chunk.try_into().expect("two points");
        // SAFETY: `pair` holds 4 contiguous `i32`s.
        let v = unsafe { vld1q_s32(pair.as_ptr().cast()) };
        neon_moved::<MODE>(v, self.shift, self.scale)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn emit(&mut self, prev: int32x4_t, next: int32x4_t, slots: &mut [MaybeUninit<Line>]) {
        let second = vextq_s32::<2>(prev, next);
        neon_put(&mut slots[0], prev);
        neon_put(&mut slots[1], second);
        let extents =
            vreinterpretq_u32_s32(vsubq_s32(vmaxq_s32(prev, second), vminq_s32(prev, second)));
        let rounded = vaddq_u32(extents, vdupq_n_u32(UNIT as u32 - 1));
        let cells = vshrq_n_u32::<{ UNIT.trailing_zeros() as i32 }>(rounded);
        self.cells = vaddq_u32(self.cells, cells);
        self.widest = vmaxq_u32(self.widest, extents);
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn close_with_tail<const MODE: u8>(
        &mut self,
        prev: int32x4_t,
        rem: &[[i32; 2]],
        head: [i32; 2],
        slots: &mut [MaybeUninit<Line>],
    ) {
        let last = *rem.first().unwrap_or(&head);
        let tail_arr = [last[0], last[1], head[0], head[1]];
        // SAFETY: `tail_arr` holds 4 contiguous `i32`s.
        let tail = neon_moved::<MODE>(
            unsafe { vld1q_s32(tail_arr.as_ptr()) },
            self.shift,
            self.scale,
        );
        let (closing, alone) = slots.split_at_mut(2);
        // SAFETY: NEON is enabled for this module.
        unsafe { self.emit(prev, tail, closing) };
        if let Some(slot) = alone.first_mut() {
            self.emit_alone(slot, tail);
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn emit_tail<const MODE: u8>(
        &mut self,
        pts: &[[i32; 2]],
        head: [i32; 2],
        slots: &mut [MaybeUninit<Line>],
    ) {
        debug_assert!(pts.len() < 2);
        if let [r0] = *pts {
            let tail_arr = [r0[0], r0[1], head[0], head[1]];
            // SAFETY: `tail_arr` holds 4 contiguous `i32`s.
            let tail = neon_moved::<MODE>(
                unsafe { vld1q_s32(tail_arr.as_ptr()) },
                self.shift,
                self.scale,
            );
            self.emit_alone(&mut slots[0], tail);
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn flush_extents(&mut self) -> (u32, u32) {
        let cells = vaddvq_u32(self.cells);
        self.cells = vdupq_n_u32(0);
        (cells, vmaxvq_u32(self.widest))
    }
}

/// Moves `v`'s two points by −`shift` and scales by `MODE` (0: ×1, 1: ×4,
/// 2: ×`scale`), wrapping in 32 bits. O(1).
#[inline]
#[target_feature(enable = "neon")]
fn neon_moved<const MODE: u8>(v: int32x4_t, shift: int32x4_t, scale: int32x4_t) -> int32x4_t {
    let d = vsubq_s32(v, shift);
    match MODE {
        0 => d,
        1 => vshlq_n_s32::<2>(d),
        _ => vmulq_s32(d, scale),
    }
}

/// Stores one line's four `i32` coordinates into `slot`. O(1).
#[target_feature(enable = "neon")]
fn neon_put(slot: &mut MaybeUninit<Line>, line: int32x4_t) {
    // SAFETY: `slot` is 16 writable bytes for a `repr(C)` `Line`.
    unsafe { vst1q_s32(slot.as_mut_ptr().cast(), line) }
}

/// Rounds two `f64` coordinates (each within `±2³⁰`) to nearest `i32` (ties
/// to even) and packs `[x, y]` into one `u64` (`x` in low 32 bits, `y` in high
/// 32 bits) via NEON `fcvtns` + `xtn`. O(1).
#[cfg(target_endian = "little")]
#[inline(always)]
pub(super) fn round_pack_f64x2_neon(p: [f64; 2]) -> u64 {
    // SAFETY: NEON is statically enabled for this module (`cfg(target_feature = "neon")`),
    // and `p` holds two contiguous `f64` values.
    unsafe {
        let v = vld1q_f64(p.as_ptr());
        let i64s = vcvtnq_s64_f64(v);
        vget_lane_u64::<0>(vreinterpret_u64_s32(vmovn_s64(i64s)))
    }
}

/// Decodes up to 8 consecutive one-byte CFF/CFF2 integers (`32..=246` ->
/// `-107..=107`) from `src` into `dst` in one NEON step, returning the count
/// (`0..=8`) before the first non-1-byte byte. Writes all 8 lanes of `dst`.
/// O(1).
#[cfg(target_endian = "little")]
#[inline(always)]
pub(super) fn cff_decode_1b_8_neon(src: &[u8; 8], dst: &mut [f32; 8]) -> usize {
    // SAFETY: NEON is statically enabled for this module (`cfg(target_feature = "neon")`);
    // `src` holds 8 readable bytes and `dst` holds 8 writable `f32`s.
    unsafe {
        let bytes = vld1_u8(src.as_ptr());
        let bad = vcge_u8(vsub_u8(bytes, vdup_n_u8(32)), vdup_n_u8(215));
        let mask = vget_lane_u64::<0>(vreinterpret_u64_u8(bad));
        let u16s = vmovl_u8(bytes);
        let v139 = vdupq_n_s32(139);
        let lo = vsubq_s32(vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(u16s))), v139);
        let hi = vsubq_s32(vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(u16s))), v139);
        vst1q_f32(dst.as_mut_ptr(), vcvtq_f32_s32(lo));
        vst1q_f32(dst.as_mut_ptr().add(4), vcvtq_f32_s32(hi));
        (mask.trailing_zeros() >> 3) as usize
    }
}

/// `bytes` as a vector. O(1).
#[cfg(target_endian = "little")]
#[inline]
#[target_feature(enable = "neon")]
fn table(bytes: &[u8; 16]) -> uint8x16_t {
    // SAFETY: the array holds the 16 bytes read.
    unsafe { vld1q_u8(bytes.as_ptr()) }
}

/// The deltas of 8 points on the axis whose bits their flags, shifted
/// right, hold in those of [`glyf::KIND`], from the bytes of `bytes` at
/// `at`, and the bytes they take. O(1).
#[cfg(target_endian = "little")]
#[inline]
#[target_feature(enable = "neon")]
fn glyf_deltas(flags: uint8x8_t, bytes: &[u8], at: u32) -> (int16x8_t, u32) {
    let window = match bytes.get(at as usize..at as usize + 16) {
        // SAFETY: the slice holds the 16 bytes read.
        Some(window) => unsafe { vld1q_u8(window.as_ptr()) },
        None => table(&crate::tables::padded(bytes, at as usize)),
    };
    let kinds = vand_u8(flags, vdup_n_u8(glyf::KIND));
    let look_up = |by_kind: &[u8; 16]| vqtbl1_u8(table(by_kind), kinds);
    // Where each delta ends: the sum of the sizes up to its own.
    let sizes = vget_lane_u64::<0>(vreinterpret_u64_u8(look_up(&glyf::SIZES)));
    let ends = sizes.wrapping_mul(0x0101_0101_0101_0101);
    let end = vcreate_u8(ends);
    let low = vadd_u8(end, look_up(&glyf::LOW));
    let high = vadd_u8(end, look_up(&glyf::HIGH));
    let places = vcombine_u8(vzip1_u8(low, high), vzip2_u8(low, high));
    let deltas = vreinterpretq_s16_u8(vqtbl1q_u8(window, places));
    let signs = vmovl_s8(vreinterpret_s8_u8(look_up(&glyf::SIGNS)));
    (vmulq_s16(deltas, signs), (ends >> 56) as u32)
}

/// [`super::glyf_points`] in NEON: a step decodes 8 points, one axis after
/// the other. O(f) for f flags.
#[cfg(target_endian = "little")]
#[target_feature(enable = "neon")]
pub(super) fn glyf_points_neon(
    flags: &[u8],
    bytes: &[u8],
    at: u32,
    start: i32,
    points: &mut [[f32; 2]],
) -> (u32, u32) {
    let mut x_size = 0;
    for flags in flags.chunks_exact(16) {
        // SAFETY: the chunk holds the 16 bytes read.
        let flags = unsafe { vld1q_u8(flags.as_ptr()) };
        let kinds = vandq_u8(vshrq_n_u8::<1>(flags), vdupq_n_u8(glyf::KIND));
        x_size += u32::from(vaddlvq_u8(vqtbl1q_u8(table(&glyf::SIZES), kinds)));
    }
    let (mut x, mut y) = (at, at + x_size);
    // The sums of 4 deltas up to each, after the sum before them.
    let add_up = |deltas: int16x4_t, sum: int32x4_t| {
        let sums = vmovl_s16(deltas);
        let sums = vaddq_s32(sums, vextq_s32::<3>(vdupq_n_s32(0), sums));
        let sums = vaddq_s32(sums, vextq_s32::<2>(vdupq_n_s32(0), sums));
        vaddq_s32(sums, sum)
    };
    // The x sum and the y sum, each in every lane.
    let (mut sum_x, mut sum_y) = (vdupq_n_s32(start), vdupq_n_s32(0));
    let mut largest = vdupq_n_u32(0);
    for (flags, points) in flags.chunks_exact(8).zip(points.chunks_exact_mut(8)) {
        // SAFETY: the chunk holds the 8 bytes read.
        let flags = unsafe { vld1_u8(flags.as_ptr()) };
        let (dx, x_size) = glyf_deltas(vshr_n_u8::<1>(flags), bytes, x);
        let (dy, y_size) = glyf_deltas(vshr_n_u8::<2>(flags), bytes, y);
        x += x_size;
        y += y_size;
        let halves = [
            (vget_low_s16(dx), vget_low_s16(dy)),
            (vget_high_s16(dx), vget_high_s16(dy)),
        ];
        for ((dx, dy), points) in halves.into_iter().zip(points.chunks_exact_mut(4)) {
            let (xs, ys) = (add_up(dx, sum_x), add_up(dy, sum_y));
            (sum_x, sum_y) = (vdupq_laneq_s32::<3>(xs), vdupq_laneq_s32::<3>(ys));
            for sums in [xs, ys] {
                largest = vmaxq_u32(largest, vreinterpretq_u32_s32(vabsq_s32(sums)));
            }
            let coordinates = float32x4x2_t(vcvtq_f32_s32(xs), vcvtq_f32_s32(ys));
            // SAFETY: the chunk holds the 4 points written.
            unsafe { vst2q_f32(points.as_mut_ptr().cast(), coordinates) };
        }
    }
    (y, vmaxvq_u32(largest))
}
