//! The AArch64 resolve kernel: NEON over 4 lanes, which every AArch64 CPU
//! has, so the build enables it and the kernel needs no detection.
//!
//! As on x86-64, a row's cells are summed a vector at a time: each
//! vector's inclusive prefix sum by shifted adds, plus the row's sum before
//! it, held in every lane, which then moves on by the vector's total. A
//! supersampled row adds its four subrows' coverage lane by lane, then
//! each pixel's four lanes by pairwise adds. A row's last cells, fewer than
//! a step's worth, run as one more step padded with zeros, whose extra
//! lanes are dropped.

use std::arch::aarch64::*;

use super::{row, subrows};
use crate::raster::{FULL, FillRule, Job};

/// [`crate::raster::resolve`] in NEON. O(p) for p raster pixels.
#[target_feature(enable = "neon")]
pub(super) fn resolve_neon(job: &Job, cells: &[i32], out: &mut [u8], stride: usize) {
    let start = job.winding * FULL;
    for y in 0..job.height as usize {
        let (cells, coverage) = row(job, cells, out, stride, y);
        match (job.supersample, job.rule) {
            (false, FillRule::NonZero) => neon_row::<false>(cells, coverage, start),
            (false, FillRule::EvenOdd) => neon_row::<true>(cells, coverage, start),
            (true, FillRule::NonZero) => neon_supersampled_row::<false>(cells, coverage, start),
            (true, FillRule::EvenOdd) => neon_supersampled_row::<true>(cells, coverage, start),
        }
    }
}

/// The coverage bytes of a row of `cells`, one per cell, into `out`, its
/// sums starting from `start`, under even-odd when `EVEN_ODD`, else
/// nonzero, 8 cells a step. O(n) for n cells.
#[target_feature(enable = "neon")]
fn neon_row<const EVEN_ODD: bool>(cells: &[i32], out: &mut [u8], start: i32) {
    let mut carry = vdupq_n_s32(start);
    let mut chunks = cells.chunks_exact(8);
    let mut bytes = out.chunks_exact_mut(8);
    for (cells, bytes) in (&mut chunks).zip(&mut bytes) {
        let cells = cells.try_into().expect("8 cells");
        bytes.copy_from_slice(&neon_pixels::<EVEN_ODD>(cells, &mut carry));
    }
    let rest = chunks.remainder();
    if !rest.is_empty() {
        let mut padded = [0; 8];
        padded[..rest.len()].copy_from_slice(rest);
        let coverage = neon_pixels::<EVEN_ODD>(&padded, &mut carry);
        bytes
            .into_remainder()
            .copy_from_slice(&coverage[..rest.len()]);
    }
}

/// The coverage bytes of a supersampled row of `cells`, its four subrows
/// in turn, one per 4 × 4 cells, into `out`, each subrow's sums starting
/// from `start`, under even-odd when `EVEN_ODD`, else nonzero, 4 pixels a
/// step. O(n) for n cells.
#[target_feature(enable = "neon")]
fn neon_supersampled_row<const EVEN_ODD: bool>(cells: &[i32], out: &mut [u8], start: i32) {
    let mut carries = [vdupq_n_s32(start); 4];
    let mut subrows = subrows(cells, 16);
    let mut bytes = out.chunks_exact_mut(4);
    for bytes in &mut bytes {
        let block = subrows.each_mut().map(|chunks| {
            let cells = chunks.next().expect("16 cells per 4 pixels");
            <&[i32; 16]>::try_from(cells).expect("16 cells")
        });
        bytes.copy_from_slice(&neon_block::<EVEN_ODD>(block, &mut carries));
    }
    let rest = bytes.into_remainder();
    if !rest.is_empty() {
        let mut padded = [[0; 16]; 4];
        for (padded, chunks) in padded.iter_mut().zip(&subrows) {
            let cells = chunks.remainder();
            padded[..cells.len()].copy_from_slice(cells);
        }
        let coverage = neon_block::<EVEN_ODD>(padded.each_ref(), &mut carries);
        rest.copy_from_slice(&coverage[..rest.len()]);
    }
}

/// The coverage bytes of 8 single-sampled `cells`. O(1).
#[target_feature(enable = "neon")]
fn neon_pixels<const EVEN_ODD: bool>(cells: &[i32; 8], carry: &mut int32x4_t) -> [u8; 8] {
    let (low, high) = cells.split_at(4);
    let low = neon_fill::<EVEN_ODD>(neon_sums(low.try_into().expect("4 cells"), carry));
    let high = neon_fill::<EVEN_ODD>(neon_sums(high.try_into().expect("4 cells"), carry));
    neon_bytes(neon_scale::<16>(low), neon_scale::<16>(high))
}

/// The coverage bytes of 4 supersampled pixels from their four subrows' 16
/// cells each, `carries` holding each subrow's sum before them. O(1).
#[target_feature(enable = "neon")]
fn neon_block<const EVEN_ODD: bool>(
    subrows: [&[i32; 16]; 4],
    carries: &mut [int32x4_t; 4],
) -> [u8; 4] {
    // `totals[k]` sums the subrows' coverage of pixel k, a lane per cell.
    let mut totals = [vdupq_n_s32(0); 4];
    for (cells, carry) in subrows.into_iter().zip(carries) {
        for (total, cells) in totals.iter_mut().zip(cells.chunks_exact(4)) {
            let cells = cells.try_into().expect("4 cells");
            *total = vaddq_s32(*total, neon_fill::<EVEN_ODD>(neon_sums(cells, carry)));
        }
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
fn neon_sums(cells: &[i32; 4], carry: &mut int32x4_t) -> int32x4_t {
    // SAFETY: `cells` is 4 readable, aligned `i32`s.
    let cells = unsafe { vld1q_s32(cells.as_ptr()) };
    let zero = vdupq_n_s32(0);
    let sums = vaddq_s32(cells, vextq_s32::<3>(zero, cells));
    let sums = vaddq_s32(sums, vextq_s32::<2>(zero, sums));
    let running = vaddq_s32(sums, *carry);
    *carry = vaddq_s32(*carry, vdupq_laneq_s32::<3>(sums));
    running
}

/// Each lane's coverage of its 16.16 winding, as
/// [`crate::raster::fill`] gives it under even-odd when `EVEN_ODD`, else
/// nonzero. O(1).
#[target_feature(enable = "neon")]
fn neon_fill<const EVEN_ODD: bool>(sums: int32x4_t) -> int32x4_t {
    let magnitude = vabsq_s32(sums);
    if EVEN_ODD {
        // Both are on 0 to 2 × FULL, and the lesser is the reference's
        // fold: 2 × FULL − folded past FULL, folded up to it.
        let folded = vandq_s32(magnitude, vdupq_n_s32(2 * FULL - 1));
        vminq_s32(folded, vsubq_s32(vdupq_n_s32(2 * FULL), folded))
    } else {
        vminq_s32(magnitude, vdupq_n_s32(FULL))
    }
}

/// Each lane × 255, rounded to nearest at `SHIFT` bits: the scale to 8
/// bits of a pixel's coverage at 16, and of a supersampled pixel's 16
/// values at 20. O(1).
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
