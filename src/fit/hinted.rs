//! Fitting by a CFF glyph's horizontal stem hints (Adobe TN 5177, 4.1 and
//! 4.3): each `hstem` is placed once using the Private DICT's validated
//! `StdHW`/`StemSnapH` widths and unified `DeadZone(0.15)` 1-edge-anchored
//! optical widths, with its edge in an alignment zone where [`Blues::place`]
//! puts it. An edge hint (width −20, the top edge at the stem's position;
//! −21, the bottom edge at position − 21; or width 0) acts as a 0-width
//! fixed barrier in the stem solver. A single-pass optimality certificate
//! bypasses the cold global 1D DP/DAG solver whenever no conflict can beat
//! the unary optimum. The points drawn under each `hintmask` move by the
//! piecewise-linear map through the edges of the stems it makes active, all
//! of them before the first mask, synchronising closing endpoints to their
//! contour's `Move` so mid-contour mask switches never tear closed contours.

use super::super::outline::{Command, Hints, MAX_STEMS};
use super::blues::Blues;
use super::points::ys;
use super::{
    DpScratch, LAMBDA_G, StemSpec, both_blue_fits, on_grid, pair_cost, pinned_du, place_both_blue,
    place_free_unary, place_from, round, row_contrast_cost, solve_chain_dp_cold, solve_dag_cold,
    stem_width_snaps, within_a_pixel,
};

/// One fitted stem edge: before and after fitting in font units, and its
/// stem's index among the glyph's stems.
#[derive(Clone, Copy, Debug)]
struct Edge {
    original: f32,
    fitted: f32,
    stem: usize,
}

#[derive(Debug, Default)]
pub struct Scratch {
    edges: Vec<Edge>,
    /// Packed `(original, fitted, interval_slope)` entries for each distinct
    /// horizontal `hintmask` seen in the current glyph.
    active: Vec<(f32, f32, f32)>,
    /// Cached `(horiz_mask, start, end)` slices into `active` so repeated
    /// horizontal masks are built at most once per glyph.
    mask_cache: Vec<(u128, u32, u32)>,
    dp: DpScratch,
    h_idx: Vec<usize>,
    placed_info: Vec<(f32, f32, f32, f32, u64)>,
    mask_bits: Vec<u128>,
}

/// Packs a 96-stem `hintmask` byte array into the top 96 bits of a `u128` so
/// stem `si` (`si < 96`) is bit `127 - si`. O(1).
#[inline(always)]
fn mask_to_u128(m: &[u8; MAX_STEMS / 8]) -> u128 {
    const { assert!(MAX_STEMS / 8 == 12) };
    u128::from_be_bytes([
        m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9], m[10], m[11], 0, 0, 0, 0,
    ])
}

/// Bitset of which of the first 64 mask intervals (bit 0 = before first mask,
/// bits 1..=63 = `mask_bits[0..63]`) activate stem `si`. Hoists the bit probe
/// outside the loop so `x86-64-v2` never executes variable 128-bit shifts per
/// mask. O(m) for m ≤ 63.
#[inline(always)]
fn stem_mask_bits(mask_bits: &[u128], pre_mask: bool, si: usize) -> u64 {
    if mask_bits.is_empty() {
        return 1;
    }
    let mut bits = u64::from(pre_mask);
    if si < 64 {
        let probe = 1u64 << (63 - si);
        for (mi, &mb) in mask_bits.iter().enumerate().take(63) {
            if ((mb >> 64) as u64) & probe != 0 {
                bits |= 1u64 << (mi + 1);
            }
        }
    } else {
        let probe = 1u64 << (127 - si);
        for (mi, &mb) in mask_bits.iter().enumerate().take(63) {
            if (mb as u64) & probe != 0 {
                bits |= 1u64 << (mi + 1);
            }
        }
    }
    bits
}

/// Exact decoupled certificate for sorted stems where `total_g >= min_du`
/// only because of non-collapsing gaps against fixed (`pinned`, unrelaxable)
/// neighbours. Uses the same backward `below_bits` shadowing relation as
/// `solve_dag_cold` and returns `true` only when every free stem has
/// `width < 1.0`, shares no co-active edge with another free stem, and its
/// unary optimum strictly beats every alternative candidate under exact
/// incident `pair_cost`. O(k³).
#[inline(always)]
fn decoupled_cert_ok(specs: &[StemSpec], masks: &[u64], has_masks: bool) -> bool {
    let k = specs.len();
    if k == 0 || k > 64 || (k > 1 && !specs.windows(2).all(|w| w[0].low <= w[1].low)) {
        return false;
    }
    let is_fixed = |s: &StemSpec| {
        matches!(
            s.pinned,
            Some((pl, ph))
                if !(s.raw_width > 0.0
                    && (ph - pl) > 1.0 + 1e-4
                    && (s.blue_low.is_some() || s.blue_high.is_some()))
        )
    };
    if !specs.iter().any(|s| !is_fixed(s)) {
        return true;
    }
    let coactive = |a: usize, b: usize| !has_masks || (masks[a] & masks[b]) != 0;
    let mut below_bits = [0u64; 64];
    for i in 0..k {
        let cur_low = specs[i].low;
        for j in (0..i).rev() {
            let j_high = specs[j].high;
            if cur_low <= j_high + 1.0 / 1024.0 || !coactive(j, i) {
                continue;
            }
            let mut bm = below_bits[i];
            let mut shadowed = false;
            while bm != 0 {
                let m = bm.trailing_zeros() as usize;
                bm &= bm - 1;
                if specs[m].low > j_high + 1.0 / 1024.0 && coactive(j, m) {
                    shadowed = true;
                    break;
                }
            }
            if !shadowed {
                below_bits[i] |= 1u64 << j;
                if !has_masks {
                    break;
                }
            }
        }
    }
    for i in 0..k {
        let s = &specs[i];
        if is_fixed(s) {
            continue;
        }
        // Handle free sub-pixel stems (width < 1.0); defer larger/relaxed stems to DP.
        if s.pinned.is_some() || s.width >= 1.0 {
            return false;
        }
        let lf = s.low.floor();
        let hf = s.high.floor();
        if s.low - lf <= 1e-5
            || (lf + 1.0) - s.low <= 1e-5
            || s.high - hf <= 1e-5
            || (hf + 1.0) - s.high <= 1e-5
        {
            return false;
        }
        let ((bfl, bfh), _) = place_free_unary(s.low, s.high, s.width, false);
        let mid = 0.5 * (s.low + s.high);
        let u = |fl: f32, fh: f32| {
            let d = 0.5 * (fl + fh) - mid;
            d * d + if on_grid(fl) { 0.0 } else { 1e-5 }
        };
        let mut best_cost = u(bfl, bfh);
        // Immediate co-active neighbours matching `solve_dag_cold`'s `below_bits`.
        let mut bm = below_bits[i];
        while bm != 0 {
            let j = bm.trailing_zeros() as usize;
            bm &= bm - 1;
            if !is_fixed(&specs[j]) {
                return false;
            }
            let (p_flo, p_fhi) = specs[j].pinned.unwrap();
            best_cost += pair_cost(specs[j].high, s.low, p_flo, p_fhi, bfl, bfh);
        }
        let i_bit = 1u64 << i;
        for m in (i + 1)..k {
            if (below_bits[m] & i_bit) == 0 {
                continue;
            }
            if !is_fixed(&specs[m]) {
                return false;
            }
            let (p_flo, p_fhi) = specs[m].pinned.unwrap();
            best_cost += pair_cost(s.high, specs[m].low, bfl, bfh, p_flo, p_fhi);
        }
        let cands = [
            (lf, lf + s.width),
            (lf + 1.0, lf + 1.0 + s.width),
            (hf - s.width, hf),
            (hf + 1.0 - s.width, hf + 1.0),
        ];
        for (fl, fh) in cands {
            if (fl - s.low).abs() > 1.0 + 1e-5 || (fh - s.high).abs() > 1.0 + 1e-5 {
                continue;
            }
            if (fl - bfl).abs() < 1e-4 && (fh - bfh).abs() < 1e-4 {
                continue;
            }
            let mut cost = u(fl, fh);
            if cost > best_cost + 1e-6 {
                continue;
            }
            let mut bm = below_bits[i];
            while bm != 0 {
                let j = bm.trailing_zeros() as usize;
                bm &= bm - 1;
                let (p_flo, p_fhi) = specs[j].pinned.unwrap();
                cost += pair_cost(specs[j].high, s.low, p_flo, p_fhi, fl, fh);
            }
            if cost > best_cost + 1e-6 {
                continue;
            }
            for m in (i + 1)..k {
                if (below_bits[m] & i_bit) == 0 {
                    continue;
                }
                let (p_flo, p_fhi) = specs[m].pinned.unwrap();
                cost += pair_cost(s.high, specs[m].low, fl, fh, p_flo, p_fhi);
            }
            if cost <= best_cost + 1e-6 {
                return false;
            }
        }
    }
    true
}

/// Cold two-sided global 1D DP/DAG resolution reusing pass-1 `StemSpec`s so
/// `stem_width_snaps` and `blues.place` are never recomputed.
/// O(h log h + h · C²) for h ≤ 96 stems and C ≤ 4 (plus exact extra masks).
#[cold]
#[inline(never)]
fn resolve_hints_dp_cold(
    hints: &mut Hints,
    blues: &Blues,
    scale: f32,
    inv_scale: f32,
    scratch: &mut Scratch,
    stems: &mut Vec<[f32; 2]>,
) {
    let Scratch {
        edges, dp, h_idx, ..
    } = scratch;
    let k = dp.specs.len();
    if k == 0 {
        return;
    }
    dp.order.clear();
    dp.order.extend(0..k);
    if k > 1
        && !dp
            .order
            .windows(2)
            .all(|w| dp.specs[w[0]].low <= dp.specs[w[1]].low)
    {
        dp.order.sort_unstable_by(|&a, &b| {
            dp.specs[a]
                .low
                .total_cmp(&dp.specs[b].low)
                .then_with(|| dp.specs[a].high.total_cmp(&dp.specs[b].high))
        });
    }
    let has_masks = !hints.masks.is_empty();
    let has_overlaps = (1..k).any(|i| {
        let prev = dp.specs[dp.order[i - 1]];
        let cur = dp.specs[dp.order[i]];
        cur.low <= prev.high + 1.0 / 1024.0
    });
    if !has_overlaps && !has_masks {
        solve_chain_dp_cold(dp);
    } else {
        let extra_masks = if hints.masks.len() > 63 {
            &hints.masks[63..]
        } else {
            &[]
        };
        solve_dag_cold(dp, has_masks, h_idx, extra_masks);
    }
    edges.clear();
    stems.clear();
    for (pos, &orig_i) in dp.order.iter().enumerate() {
        let si = h_idx[orig_i];
        let spec = dp.specs[orig_i];
        let stem = &mut hints.stems[si];
        if spec.raw_width <= 0.0 {
            let top = stem.width != -21.0;
            let orig_u = if top {
                stem.position
            } else {
                stem.position + stem.width
            };
            let fu = dp.solved[pos].0 * inv_scale;
            edges.push(Edge {
                original: orig_u,
                fitted: fu,
                stem: si,
            });
            stem.position = if top { fu } else { fu + 21.0 };
        } else {
            let (mut fl, mut fh) = dp.solved[pos];
            if spec.pinned.is_none() && !on_grid(fh - fl) {
                if !on_grid(fh) {
                    if let Some(top) = blues.place(fh * inv_scale, true, scale) {
                        let top = within_a_pixel(top, spec.high);
                        if let Some(bot) = place_from(top, spec.low, spec.width, false) {
                            (fl, fh) = (bot, top);
                        }
                    }
                } else if !on_grid(fl)
                    && let Some(bot) = blues.place(fl * inv_scale, false, scale)
                {
                    let bot = within_a_pixel(bot, spec.low);
                    if let Some(top) = place_from(bot, spec.high, spec.width, true) {
                        (fl, fh) = (bot, top);
                    }
                }
            }
            let (lu, hu) = (fl * inv_scale, fh * inv_scale);
            let (orig_lo, orig_hi) = (stem.position, stem.position + stem.width);
            edges.push(Edge {
                original: orig_lo,
                fitted: lu,
                stem: si,
            });
            edges.push(Edge {
                original: orig_hi,
                fitted: hu,
                stem: si,
            });
            (stem.position, stem.width) = (lu, hu - lu);
            stems.push([lu, hu]);
        }
    }
}

/// Updates the fast-path optimality certificate against the previously placed
/// co-active stem(s) (or single preceding stem without masks). O(1) without
/// masks; O(m) for m placed stems with masks.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn check_prev(
    has_masks: bool,
    lo: f32,
    fl: f32,
    fh: f32,
    my_mask: u64,
    placed_info: &[(f32, f32, f32, f32, u64)],
    has_prev: &mut bool,
    prev_lo: &mut f32,
    prev_hi: &mut f32,
    prev_flo: &mut f32,
    prev_fhi: &mut f32,
    conflict: &mut bool,
    total_g: &mut f32,
) {
    if !has_masks {
        if *has_prev {
            let g_raw = lo - *prev_hi;
            if lo < *prev_lo || lo <= *prev_hi + 1.0 / 1024.0 {
                *conflict = true;
            } else if g_raw > 1.0 / 1024.0 {
                let g_fit = fl - *prev_fhi;
                if g_fit < g_raw.min(0.5) {
                    *conflict = true;
                } else {
                    let dg = g_fit - g_raw;
                    *total_g += LAMBDA_G * dg * dg
                        + row_contrast_cost(g_raw, g_fit, *prev_flo, *prev_fhi, fl, fh);
                }
            }
        }
        *has_prev = true;
        *prev_lo = lo;
    } else {
        let mut uncovered = my_mask;
        for &(p_lo, p_hi, p_flo, p_fhi, p_mask) in placed_info.iter().rev() {
            if (uncovered & p_mask) == 0 {
                continue;
            }
            uncovered &= !p_mask;
            let g_raw = lo - p_hi;
            if lo < p_lo || lo <= p_hi + 1.0 / 1024.0 {
                *conflict = true;
            } else if g_raw > 1.0 / 1024.0 {
                let g_fit = fl - p_fhi;
                if g_fit < g_raw.min(0.5) {
                    *conflict = true;
                } else {
                    let dg = g_fit - g_raw;
                    *total_g +=
                        LAMBDA_G * dg * dg + row_contrast_cost(g_raw, g_fit, p_flo, p_fhi, fl, fh);
                }
            }
            if uncovered == 0 || *conflict {
                break;
            }
        }
    }
}

/// Fits `commands` by the horizontal stems of `hints` against `blues`
/// (including `StdHW`/`StemSnapH`) at `scale` pixels per font unit, and
/// rewrites those stems at their fitted positions, pushing each fitted
/// stem's edges onto `stems`; `false`, with nothing changed, when the glyph
/// has no horizontal stem among its first 96, the most a mask can name.
/// O(h log h + m × h + p log h) on the fast path, plus O(h · C²) on cold
/// conflicts, for h ≤ 96 stems, m masks, p points, and C ≤ 4.
pub fn fit(
    commands: &mut [Command],
    hints: &mut Hints,
    blues: &Blues,
    scale: f32,
    scratch: &mut Scratch,
    stems: &mut Vec<[f32; 2]>,
) -> bool {
    let inv_scale = 1.0 / scale;
    let has_masks = !hints.masks.is_empty();
    let snaps_u = &blues.stem_snap_h;
    scratch.edges.clear();
    scratch.dp.specs.clear();
    scratch.dp.masks.clear();
    scratch.h_idx.clear();
    scratch.placed_info.clear();
    scratch.mask_bits.clear();
    let pre_mask = has_masks && hints.masks[0].0 > 0;
    if has_masks {
        scratch
            .mask_bits
            .extend(hints.masks.iter().map(|(_, m)| mask_to_u128(m)));
    }
    let mut conflict = hints.masks.len() > 63;
    let mut total_g = 0.0f32;
    let mut min_du = f32::INFINITY;
    let mut has_prev = false;
    let (mut prev_lo, mut prev_hi, mut prev_flo, mut prev_fhi) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut horiz_bits = 0u128;

    for (index, stem) in hints.stems.iter().enumerate().take(MAX_STEMS) {
        if !stem.horizontal {
            continue;
        }
        horiz_bits |= 1u128 << (127 - index);
        if stem.width == -20.0 || stem.width == -21.0 || stem.width == 0.0 {
            let top = stem.width != -21.0;
            let orig_u = if top {
                stem.position
            } else {
                stem.position + stem.width
            };
            let at = orig_u * scale;
            let fitted = if on_grid(at) {
                round(at)
            } else {
                blues
                    .place(orig_u, top, scale)
                    .map_or(round(at), |target| within_a_pixel(target, at))
            };
            let my_mask = stem_mask_bits(&scratch.mask_bits, pre_mask, index);
            if !conflict {
                check_prev(
                    has_masks,
                    at,
                    fitted,
                    fitted,
                    my_mask,
                    &scratch.placed_info,
                    &mut has_prev,
                    &mut prev_lo,
                    &mut prev_hi,
                    &mut prev_flo,
                    &mut prev_fhi,
                    &mut conflict,
                    &mut total_g,
                );
            }
            if has_masks {
                scratch.placed_info.push((at, at, fitted, fitted, my_mask));
            } else {
                (prev_hi, prev_flo, prev_fhi) = (at, fitted, fitted);
            }
            scratch.h_idx.push(index);
            scratch.dp.masks.push(my_mask);
            scratch.dp.specs.push(StemSpec {
                low: at,
                high: at,
                raw_width: 0.0,
                width: 0.0,
                pinned: Some((fitted, fitted)),
                blue_low: None,
                blue_high: None,
            });
            scratch.edges.push(Edge {
                original: orig_u,
                fitted: fitted * inv_scale,
                stem: index,
            });
        } else if stem.width > 0.0 {
            let (orig_lo, orig_hi) = (stem.position, stem.position + stem.width);
            let (lo, hi) = (orig_lo * scale, orig_hi * scale);
            let raw_w = hi - lo;
            if raw_w <= 0.0 {
                let fitted = if on_grid(lo) {
                    round(lo)
                } else {
                    blues
                        .place(orig_lo, true, scale)
                        .map_or(round(lo), |target| within_a_pixel(target, lo))
                };
                let my_mask = stem_mask_bits(&scratch.mask_bits, pre_mask, index);
                if !conflict {
                    check_prev(
                        has_masks,
                        lo,
                        fitted,
                        fitted,
                        my_mask,
                        &scratch.placed_info,
                        &mut has_prev,
                        &mut prev_lo,
                        &mut prev_hi,
                        &mut prev_flo,
                        &mut prev_fhi,
                        &mut conflict,
                        &mut total_g,
                    );
                }
                if has_masks {
                    scratch.placed_info.push((lo, lo, fitted, fitted, my_mask));
                } else {
                    (prev_hi, prev_flo, prev_fhi) = (lo, fitted, fitted);
                }
                scratch.h_idx.push(index);
                scratch.dp.masks.push(my_mask);
                scratch.dp.specs.push(StemSpec {
                    low: lo,
                    high: lo,
                    raw_width: 0.0,
                    width: 0.0,
                    pinned: Some((fitted, fitted)),
                    blue_low: None,
                    blue_high: None,
                });
                scratch.edges.push(Edge {
                    original: orig_lo,
                    fitted: fitted * inv_scale,
                    stem: index,
                });
                continue;
            }
            let (w, is_int) = if on_grid(lo) && on_grid(hi) && raw_w >= 0.5 {
                (round(raw_w), true)
            } else {
                stem_width_snaps(raw_w, snaps_u, scale)
            };
            // Evaluate each endpoint's blue zone at most once per stem.
            let lo_on = on_grid(lo);
            let hi_on = on_grid(hi);
            let lo_blue = if lo_on {
                None
            } else {
                blues
                    .place(orig_lo, false, scale)
                    .map(|t| within_a_pixel(t, lo))
            };
            let hi_blue = if hi_on {
                None
            } else {
                blues
                    .place(orig_hi, true, scale)
                    .map(|t| within_a_pixel(t, hi))
            };
            let (mut pinned, mut bl, mut bh) = (None, None, None);
            let ((mut fl, mut fh), mut du) = if let (Some(b), Some(t)) = (lo_blue, hi_blue) {
                let (pair, du, b_lo, b_hi) = place_both_blue(lo, hi, raw_w, w, is_int, b, t);
                let both_pinned = b_lo.is_none() && b_hi.is_none() && du.is_infinite();
                if both_pinned || b_lo.is_some() || b_hi.is_some() {
                    pinned = Some(pair);
                    bl = b_lo;
                    bh = b_hi;
                }
                (pair, du)
            } else if lo_on
                && !hi_on
                && (hi_blue.is_none()
                    || blues
                        .place(orig_lo, false, scale)
                        .is_some_and(|b0| within_a_pixel(b0, lo) == round(lo)))
            {
                let b = round(lo);
                if let Some(t) = hi_blue.filter(|&t| both_blue_fits(raw_w, w, t - b)) {
                    pinned = Some((b, t));
                    ((b, t), f32::INFINITY)
                } else {
                    // Refit guard: preserve an already bottom-anchored optical
                    // stem and never drag a blue-pinned on-grid edge off the grid.
                    pinned = Some((b, b + raw_w));
                    ((b, b + raw_w), f32::INFINITY)
                }
            } else if hi_on
                && !lo_on
                && (lo_blue.is_none()
                    || blues
                        .place(orig_hi, true, scale)
                        .is_some_and(|t0| within_a_pixel(t0, hi) == round(hi)))
            {
                let t = round(hi);
                if let Some(b) = lo_blue.filter(|&b| both_blue_fits(raw_w, w, t - b)) {
                    pinned = Some((b, t));
                    ((b, t), f32::INFINITY)
                } else {
                    // Refit guard: preserve an already top-anchored optical
                    // stem and never drag a blue-pinned on-grid edge off the grid.
                    pinned = Some((t - raw_w, t));
                    ((t - raw_w, t), f32::INFINITY)
                }
            } else if let Some(b) = lo_blue.and_then(|b| {
                let fh = place_from(b, hi, w, true)?;
                if !on_grid(fh)
                    && let Some(t) = blues
                        .place(fh * inv_scale, true, scale)
                        .map(|t| within_a_pixel(t, hi))
                        .filter(|&t| both_blue_fits(raw_w, w, t - b))
                {
                    return Some((b, t, true));
                }
                Some((b, fh, false))
            }) {
                let both_blue = b.2;
                let pair = (b.0, b.1);
                let du = if both_blue {
                    f32::INFINITY
                } else {
                    bl = Some(pair.0);
                    pinned_du(lo, hi, w, pair.0, pair.1, true)
                };
                pinned = Some(pair);
                (pair, du)
            } else if let Some(t) = hi_blue.and_then(|t| {
                let fl = place_from(t, lo, w, false)?;
                if !on_grid(fl)
                    && let Some(b) = blues
                        .place(fl * inv_scale, false, scale)
                        .map(|b| within_a_pixel(b, lo))
                        .filter(|&b| both_blue_fits(raw_w, w, t - b))
                {
                    return Some((b, t, true));
                }
                Some((fl, t, false))
            }) {
                let both_blue = t.2;
                let pair = (t.0, t.1);
                let du = if both_blue {
                    f32::INFINITY
                } else {
                    bh = Some(pair.1);
                    pinned_du(lo, hi, w, pair.0, pair.1, false)
                };
                pinned = Some(pair);
                (pair, du)
            } else {
                place_free_unary(lo, hi, w, is_int)
            };
            if pinned.is_none() && !on_grid(fh - fl) {
                if !on_grid(fh) {
                    if let Some(top) = blues.place(fh * inv_scale, true, scale) {
                        let top = within_a_pixel(top, hi);
                        if let Some(bot) = place_from(top, lo, w, false) {
                            (fl, fh) = (bot, top);
                            bh = Some(top);
                            pinned = Some((bot, top));
                            du = pinned_du(lo, hi, w, bot, top, false);
                        }
                    }
                } else if !on_grid(fl)
                    && let Some(bot) = blues.place(fl * inv_scale, false, scale)
                {
                    let bot = within_a_pixel(bot, lo);
                    if let Some(top) = place_from(bot, hi, w, true) {
                        (fl, fh) = (bot, top);
                        bl = Some(bot);
                        pinned = Some((bot, top));
                        du = pinned_du(lo, hi, w, bot, top, true);
                    }
                }
            }
            let spec_w = if pinned.is_some() && bl.is_none() && bh.is_none() {
                raw_w
            } else {
                w
            };
            if du < min_du {
                min_du = du;
            }
            let my_mask = stem_mask_bits(&scratch.mask_bits, pre_mask, index);
            if !conflict {
                check_prev(
                    has_masks,
                    lo,
                    fl,
                    fh,
                    my_mask,
                    &scratch.placed_info,
                    &mut has_prev,
                    &mut prev_lo,
                    &mut prev_hi,
                    &mut prev_flo,
                    &mut prev_fhi,
                    &mut conflict,
                    &mut total_g,
                );
            }
            if has_masks {
                scratch.placed_info.push((lo, hi, fl, fh, my_mask));
            } else {
                (prev_hi, prev_flo, prev_fhi) = (hi, fl, fh);
            }
            scratch.h_idx.push(index);
            scratch.dp.masks.push(my_mask);
            scratch.dp.specs.push(StemSpec {
                low: lo,
                high: hi,
                raw_width: raw_w,
                width: spec_w,
                pinned,
                blue_low: bl,
                blue_high: bh,
            });
            let (lu, hu) = (fl * inv_scale, fh * inv_scale);
            scratch.edges.push(Edge {
                original: orig_lo,
                fitted: lu,
                stem: index,
            });
            scratch.edges.push(Edge {
                original: orig_hi,
                fitted: hu,
                stem: index,
            });
            stems.push([lu, hu]);
        }
    }

    if scratch.edges.is_empty() {
        return false;
    }

    let mut ran_dp = false;
    if conflict || (total_g > 0.0 && total_g >= min_du - 1e-5) {
        let cert_ok = !conflict
            && hints.masks.len() <= 63
            && decoupled_cert_ok(&scratch.dp.specs, &scratch.dp.masks, has_masks);
        if !cert_ok {
            resolve_hints_dp_cold(hints, blues, scale, inv_scale, scratch, stems);
            ran_dp = true;
        }
    }
    if !ran_dp {
        let mut i = 0usize;
        while i < scratch.edges.len() {
            let si = scratch.edges[i].stem;
            let stem = &mut hints.stems[si];
            if i + 1 < scratch.edges.len() && scratch.edges[i + 1].stem == si {
                let (lu, hu) = (scratch.edges[i].fitted, scratch.edges[i + 1].fitted);
                (stem.position, stem.width) = (lu, hu - lu);
                i += 2;
            } else {
                let fu = scratch.edges[i].fitted;
                stem.position = if stem.width != -21.0 { fu } else { fu + 21.0 };
                i += 1;
            }
        }
    }

    let Scratch {
        edges,
        active,
        mask_cache,
        mask_bits,
        ..
    } = scratch;
    if edges.len() > 1 && !edges.windows(2).all(|w| w[0].original <= w[1].original) {
        edges.sort_unstable_by(|a, b| a.original.total_cmp(&b.original));
    }
    if hints.masks.is_empty() {
        active.clear();
        select_u128(edges, u128::MAX, active);
        let active = active.as_slice();
        if let Some(&(f0, ff0, _)) = active.first() {
            let last = active.len() - 1;
            let (fl, ffl, _) = active[last];
            let (shift_lo, shift_hi) = (ff0 - f0, ffl - fl);
            if active.len() <= 8 {
                for command in commands {
                    ys(command, |y| {
                        *y = map_packed_small(active, f0, shift_lo, fl, shift_hi, last, *y);
                    });
                }
            } else {
                for command in commands {
                    ys(command, |y| *y = map_packed_wide(active, *y));
                }
            }
        }
        return true;
    }

    // Single-pass multi-mask mapping with closing endpoint y-sync so mid-contour
    // hintmask switches never tear closed contours open, caching each distinct
    // horizontal mask's packed table so repeated/vertical-only masks never
    // rebuild it.
    active.clear();
    mask_cache.clear();
    let masks = std::iter::once(u128::MAX).chain(mask_bits.iter().copied());
    let ends = hints.masks.iter().map(|(at, _)| *at);
    let mut from = 0usize;
    let mut prev: Option<(u128, usize, usize)> = None;
    let mut move_orig: Option<[f32; 2]> = None;
    let mut move_fitted_y = 0.0f32;
    let mut last_orig_end: Option<(usize, [f32; 2])> = None;
    for (mask_u128, end) in masks.zip(ends.chain([usize::MAX])) {
        let stop = end.min(commands.len());
        if stop <= from {
            continue;
        }
        let hm = mask_u128 & horiz_bits;
        let (a_start, a_end) = match prev {
            Some((phm, s, e)) if phm == hm => (s, e),
            _ => {
                let found = mask_cache.iter().find(|&&(k, _, _)| k == hm);
                let (s, e) = match found {
                    Some(&(_, s, e)) => (s as usize, e as usize),
                    None => {
                        let s = active.len();
                        select_u128(edges, hm, active);
                        let e = active.len();
                        mask_cache.push((hm, s as u32, e as u32));
                        (s, e)
                    }
                };
                prev = Some((hm, s, e));
                (s, e)
            }
        };
        let slice = &active[a_start..a_end];
        if slice.is_empty() {
            for i in from..stop {
                match &mut commands[i] {
                    Command::Move(p) => {
                        move_orig = Some(*p);
                        move_fitted_y = p[1];
                        last_orig_end = None;
                    }
                    Command::Line(p) | Command::Quad(_, p) | Command::Cubic(_, _, p) => {
                        last_orig_end = Some((i, *p));
                    }
                    Command::Close => {
                        if let (Some(mp), Some((li, lp))) = (move_orig.take(), last_orig_end.take())
                            && mp == lp
                        {
                            match &mut commands[li] {
                                Command::Line(p)
                                | Command::Quad(_, p)
                                | Command::Cubic(_, _, p) => {
                                    p[1] = move_fitted_y;
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
        } else if slice.len() <= 8 {
            let (f0, ff0, _) = slice[0];
            let last = slice.len() - 1;
            let (fl, ffl, _) = slice[last];
            let (shift_lo, shift_hi) = (ff0 - f0, ffl - fl);
            for i in from..stop {
                match &mut commands[i] {
                    Command::Move(p) => {
                        move_orig = Some(*p);
                        p[1] = map_packed_small(slice, f0, shift_lo, fl, shift_hi, last, p[1]);
                        move_fitted_y = p[1];
                        last_orig_end = None;
                    }
                    Command::Line(p) => {
                        last_orig_end = Some((i, *p));
                        p[1] = map_packed_small(slice, f0, shift_lo, fl, shift_hi, last, p[1]);
                    }
                    Command::Quad(c, p) => {
                        last_orig_end = Some((i, *p));
                        c[1] = map_packed_small(slice, f0, shift_lo, fl, shift_hi, last, c[1]);
                        p[1] = map_packed_small(slice, f0, shift_lo, fl, shift_hi, last, p[1]);
                    }
                    Command::Cubic(c0, c1, p) => {
                        last_orig_end = Some((i, *p));
                        c0[1] = map_packed_small(slice, f0, shift_lo, fl, shift_hi, last, c0[1]);
                        c1[1] = map_packed_small(slice, f0, shift_lo, fl, shift_hi, last, c1[1]);
                        p[1] = map_packed_small(slice, f0, shift_lo, fl, shift_hi, last, p[1]);
                    }
                    Command::Close => {
                        if let (Some(mp), Some((li, lp))) = (move_orig.take(), last_orig_end.take())
                            && mp == lp
                        {
                            match &mut commands[li] {
                                Command::Line(p)
                                | Command::Quad(_, p)
                                | Command::Cubic(_, _, p) => {
                                    p[1] = move_fitted_y;
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
        } else {
            for i in from..stop {
                match &mut commands[i] {
                    Command::Move(p) => {
                        move_orig = Some(*p);
                        p[1] = map_packed_wide(slice, p[1]);
                        move_fitted_y = p[1];
                        last_orig_end = None;
                    }
                    Command::Line(p) => {
                        last_orig_end = Some((i, *p));
                        p[1] = map_packed_wide(slice, p[1]);
                    }
                    Command::Quad(c, p) => {
                        last_orig_end = Some((i, *p));
                        c[1] = map_packed_wide(slice, c[1]);
                        p[1] = map_packed_wide(slice, p[1]);
                    }
                    Command::Cubic(c0, c1, p) => {
                        last_orig_end = Some((i, *p));
                        c0[1] = map_packed_wide(slice, c0[1]);
                        c1[1] = map_packed_wide(slice, c1[1]);
                        p[1] = map_packed_wide(slice, p[1]);
                    }
                    Command::Close => {
                        if let (Some(mp), Some((li, lp))) = (move_orig.take(), last_orig_end.take())
                            && mp == lp
                        {
                            match &mut commands[li] {
                                Command::Line(p)
                                | Command::Quad(_, p)
                                | Command::Cubic(_, _, p) => {
                                    p[1] = move_fitted_y;
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
        }
        from = stop;
    }
    true
}

/// Appends to `active` the edges of the stems `hm` makes active (stem `si` at
/// bit `127 - si`), in order, packed as `(original, fitted, interval_slope)`,
/// each fitted no lower than the one before and one per original position.
/// Keeps the previous entry in registers to avoid repeated `last_mut()` checks.
/// O(h).
#[inline(always)]
fn select_u128(edges: &[Edge], hm: u128, active: &mut Vec<(f32, f32, f32)>) {
    let (hm_hi, hm_lo) = ((hm >> 64) as u64, hm as u64);
    let mut has_prev = false;
    let (mut prev_o, mut prev_f) = (0.0f32, 0.0f32);
    for edge in edges {
        let on = if edge.stem < 64 {
            hm_hi & (1u64 << (63 - edge.stem)) != 0
        } else {
            hm_lo & (1u64 << (127 - edge.stem)) != 0
        };
        if !on {
            continue;
        }
        if has_prev {
            if prev_o == edge.original {
                continue;
            }
            let f = edge.fitted.max(prev_f);
            active.push((prev_o, prev_f, (f - prev_f) / (edge.original - prev_o)));
            (prev_o, prev_f) = (edge.original, f);
        } else {
            has_prev = true;
            (prev_o, prev_f) = (edge.original, edge.fitted);
        }
    }
    if has_prev {
        active.push((prev_o, prev_f, 0.0));
    }
}

/// `y` through a non-empty packed piecewise-linear map of at most 8 entries
/// with endpoint shifts hoisted by the caller. O(e).
#[inline(always)]
fn map_packed_small(
    active: &[(f32, f32, f32)],
    f0: f32,
    shift_lo: f32,
    fl: f32,
    shift_hi: f32,
    last: usize,
    y: f32,
) -> f32 {
    if y <= f0 {
        return y + shift_lo;
    }
    if y >= fl {
        return y + shift_hi;
    }
    let mut idx = 0usize;
    while idx + 1 < last && active[idx + 1].0 <= y {
        idx += 1;
    }
    let (ax, ay, slope) = active[idx];
    ay + (y - ax) * slope
}

/// Out-of-line binary search fallback of [`map_packed_small`] for
/// `active.len() > 8`. O(log e).
#[cold]
#[inline(never)]
fn map_packed_wide(mut active: &[(f32, f32, f32)], y: f32) -> f32 {
    let Some(&(f0, ff0, _)) = active.first() else {
        return y;
    };
    if y <= f0 {
        return y + (ff0 - f0);
    }
    let last = active.len() - 1;
    let (fl, ffl, _) = active[last];
    if y >= fl {
        return y + (ffl - fl);
    }
    while active.len() > 8 {
        let mid = active.len() / 2;
        if active[mid].0 > y {
            active = &active[..=mid];
        } else {
            active = &active[mid..];
        }
    }
    let last = active.len() - 1;
    let mut idx = 0usize;
    while idx + 1 < last && active[idx + 1].0 <= y {
        idx += 1;
    }
    let (ax, ay, slope) = active[idx];
    ay + (y - ax) * slope
}

/// `y` through the piecewise-linear map of `edges`, sorted original
/// positions with their fitted ones; unmoved without edges, or when it is
/// not a number. O(log e).
pub fn map(mut edges: &[(f32, f32)], y: f32) -> f32 {
    let (Some(first), Some(last)) = (edges.first(), edges.last()) else {
        return y;
    };
    if y <= first.0 {
        return y + first.1 - first.0;
    }
    if y >= last.0 {
        return y + last.1 - last.0;
    }
    // Looking at so few one after another takes fewer instructions than
    // halving them.
    while edges.len() > 8 {
        let (low, high) = edges.split_at(edges.len() / 2);
        edges = if high[0].0 > y {
            &edges[..=low.len()]
        } else {
            high
        };
    }
    let Some(above) = edges.iter().position(|edge| edge.0 > y) else {
        return y;
    };
    let (a, b) = (edges[above - 1], edges[above]);
    a.1 + (y - a.0) * (b.1 - a.1) / (b.0 - a.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_between_past_and_on_any_number_of_edges() {
        // Edges at 0, 10, 20 …, each fitted one further up than the last.
        for count in 1..40 {
            let edges: Vec<(f32, f32)> = (0..count)
                .map(|at| (10.0 * at as f32, 11.0 * at as f32))
                .collect();
            for &(original, fitted) in &edges {
                assert_eq!(map(&edges, original), fitted, "{count} edges");
            }
            for pair in edges.windows(2) {
                assert_eq!(map(&edges, pair[0].0 + 5.0), pair[0].1 + 5.5);
            }
            let (last, fitted) = edges[edges.len() - 1];
            assert_eq!(map(&edges, -3.0), -3.0);
            assert_eq!(map(&edges, last + 3.0), fitted + 3.0);
        }
        assert_eq!(map(&[], 5.0), 5.0);
    }

    fn mask_with(stems: &[usize]) -> [u8; MAX_STEMS / 8] {
        let mut m = [0u8; MAX_STEMS / 8];
        for &s in stems {
            m[s / 8] |= 0x80 >> (s % 8);
        }
        m
    }

    #[test]
    fn multi_mask_check_prev_checks_all_uncovered_bits_and_many_masks() {
        use crate::outline::Stem;

        // Stem 0 (mask A) and stem 1 (mask B) precede stem 2 (mask A|B).
        // Stem 2 sits cleanly above stem 1 (mask B), while colliding/crushing
        // the gap with stem 0 (mask A). check_prev must not stop at stem 1.
        let mut hints = Hints {
            stems: vec![
                Stem {
                    position: 0.0,
                    width: 100.0,
                    horizontal: true,
                },
                Stem {
                    position: 10.0,
                    width: 20.0,
                    horizontal: true,
                },
                Stem {
                    position: 100.5,
                    width: 100.0,
                    horizontal: true,
                },
            ],
            masks: vec![(0, mask_with(&[0, 2])), (2, mask_with(&[1, 2]))],
        };
        let mut cmds = vec![
            Command::Move([0.0, 0.0]),
            Command::Line([0.0, 200.0]),
            Command::Line([100.0, 200.0]),
            Command::Line([100.0, 0.0]),
            Command::Close,
        ];
        let blues = Blues::default();
        let mut scratch = Scratch::default();
        let mut out_stems = Vec::new();
        assert!(fit(
            &mut cmds,
            &mut hints,
            &blues,
            0.01,
            &mut scratch,
            &mut out_stems
        ));
        // Stem 2's mask overlaps stem 0 (0..100, width 1.0 px) with raw gap 0.005 px
        // and must have entered the cold DAG solver (not skipped past stem 1).
        assert!(scratch.dp.masks[0] & scratch.dp.masks[2] != 0);
        assert!(scratch.dp.masks[1] & scratch.dp.masks[2] != 0);
        assert_eq!(scratch.dp.masks[0] & scratch.dp.masks[1], 0);
        assert_eq!(scratch.dp.solved.len(), 3);
        // Verify > 63 masks forces the cold DP path instead of the 64-bit certificate.
        let mut many_hints = Hints {
            stems: vec![
                Stem {
                    position: 0.0,
                    width: 100.0,
                    horizontal: true,
                },
                Stem {
                    position: 200.0,
                    width: 100.0,
                    horizontal: true,
                },
            ],
            masks: (0..64)
                .map(|i| (i % 2, mask_with(if i % 2 == 0 { &[0] } else { &[1] })))
                .collect(),
        };
        let mut cmds2 = cmds.clone();
        let mut scratch2 = Scratch::default();
        let mut out2 = Vec::new();
        assert!(fit(
            &mut cmds2,
            &mut many_hints,
            &blues,
            0.01,
            &mut scratch2,
            &mut out2
        ));
        // Cold DP writes `dp.solved` with one entry per horizontal stem.
        assert_eq!(scratch2.dp.solved.len(), 2);
    }

    #[test]
    fn decoupled_cert_matches_dag_shadowing_on_four_stem_cases() {
        // Masks: A=1, B=2, C=4, D=8, E=16.
        // Counterexample 1: {A,D}, {A,B,E}, {B,C}, {C,D,E} -> edge (0, 3) active in DAG.
        // Counterexample 2: {A,E,D}, {A,B}, {B,C,E}, {C,D} -> edge (0, 3) shadowed in DAG.
        let mask_sets = [
            [1 | 8, 1 | 2 | 16, 2 | 4, 4 | 8 | 16],
            [1 | 16 | 8, 1 | 2, 2 | 4 | 16, 4 | 8],
        ];
        // Stem 0 is free (width 0.7), stem 1 is neutral, and stem 3 pulls stem 0
        // down from (0.3, 1.0) to (0.0, 0.7) whenever (0, 3) is an active DAG edge.
        let specs = [
            StemSpec {
                low: 0.35,
                high: 1.05,
                raw_width: 0.7,
                width: 0.7,
                pinned: None,
                blue_low: None,
                blue_high: None,
            },
            StemSpec {
                low: 2.00,
                high: 3.00,
                raw_width: 1.0,
                width: 1.0,
                pinned: Some((2.0, 3.0)),
                blue_low: None,
                blue_high: None,
            },
            StemSpec {
                low: 3.50,
                high: 4.50,
                raw_width: 1.0,
                width: 1.0,
                pinned: Some((4.0, 5.0)),
                blue_low: None,
                blue_high: None,
            },
            StemSpec {
                low: 5.00,
                high: 6.00,
                raw_width: 1.0,
                width: 1.0,
                pinned: Some((4.0, 5.0)),
                blue_low: None,
                blue_high: None,
            },
        ];
        let unary = place_free_unary(specs[0].low, specs[0].high, specs[0].width, false).0;
        assert!(!decoupled_cert_ok(&specs, &mask_sets[0], true));
        let mut dp0 = DpScratch {
            specs: specs.to_vec(),
            masks: mask_sets[0].to_vec(),
            order: vec![0, 1, 2, 3],
            ..DpScratch::default()
        };
        solve_dag_cold(&mut dp0, true, &[0, 1, 2, 3], &[]);
        assert!(
            (dp0.solved[0].0 - 0.0).abs() < 1e-4 && (dp0.solved[0].1 - 0.7).abs() < 1e-4,
            "expected stem 0 pulled to (0.0, 0.7), got {:?}",
            dp0.solved[0]
        );
        assert!(decoupled_cert_ok(&specs, &mask_sets[1], true));
        let mut dp1 = DpScratch {
            specs: specs.to_vec(),
            masks: mask_sets[1].to_vec(),
            order: vec![0, 1, 2, 3],
            ..DpScratch::default()
        };
        solve_dag_cold(&mut dp1, true, &[0, 1, 2, 3], &[]);
        assert!(
            (dp1.solved[0].0 - unary.0).abs() < 1e-4 && (dp1.solved[0].1 - unary.1).abs() < 1e-4,
            "certificate accepted shadowed set but unary {unary:?} != dag {:?}",
            dp1.solved[0]
        );
    }

    #[test]
    fn double_blue_pinned_stem_stays_unrelaxed() {
        use crate::outline::Stem;
        use crate::tables::cff::HintValues;

        let values = HintValues {
            blue_values: vec![0.0, 10.0, 200.0, 220.0],
            other_blues: Vec::new(),
            blue_scale: Some(0.039625),
            blue_shift: Some(7.0),
            blue_fuzz: Some(1.0),
            std_hw: None,
            stem_snap_h: Vec::new(),
        };
        let blues = Blues::new(&values, 1000.0);
        // Scale 0.01: stem [5, 205] -> [0.05, 2.05] px (width 2.00 px),
        // bottom hits zone 0 (0 px), top hits zone 200 (2.0 px), spanning 2.0 px
        // (a genuinely relaxable height > 1.0 px).
        // Second stem [220, 320] -> [2.20, 3.20] presses against its top.
        let mut hints = Hints {
            stems: vec![
                Stem {
                    position: 5.0,
                    width: 200.0,
                    horizontal: true,
                },
                Stem {
                    position: 220.0,
                    width: 100.0,
                    horizontal: true,
                },
            ],
            masks: Vec::new(),
        };
        let mut cmds = vec![
            Command::Move([0.0, 5.0]),
            Command::Line([100.0, 205.0]),
            Command::Line([100.0, 320.0]),
            Command::Close,
        ];
        let mut scratch = Scratch::default();
        let mut out_stems = Vec::new();
        assert!(fit(
            &mut cmds,
            &mut hints,
            &blues,
            0.01,
            &mut scratch,
            &mut out_stems
        ));
        let s0 = &scratch.dp.specs[0];
        assert!(s0.pinned.is_some());
        assert_eq!(
            (s0.blue_low, s0.blue_high),
            (None, None),
            "double-blue-pinned stem must not expose relaxation candidates"
        );
    }

    #[test]
    fn closed_contour_across_empty_and_active_horiz_mask_does_not_tear() {
        use crate::outline::Stem;

        // Stem 0 is horizontal (shifts y=200 up by +0.5 px); stem 1 is vertical only.
        let mut hints = Hints {
            stems: vec![
                Stem {
                    position: 50.0,
                    width: 100.0,
                    horizontal: true,
                },
                Stem {
                    position: 10.0,
                    width: 50.0,
                    horizontal: false,
                },
            ],
            masks: vec![
                // Contour 1: Move in active horiz mask (0..2), closes in empty horiz mask (2..4).
                (0, mask_with(&[0])),
                (2, mask_with(&[1])),
                // Contour 2: Move in empty horiz mask (4..6), closes in active horiz mask (6..8).
                (4, mask_with(&[1])),
                (6, mask_with(&[0])),
            ],
        };
        let mut cmds = vec![
            // Contour 1
            Command::Move([0.0, 50.0]),
            Command::Line([100.0, 150.0]),
            Command::Line([0.0, 50.0]),
            Command::Close,
            // Contour 2
            Command::Move([0.0, 50.0]),
            Command::Line([100.0, 150.0]),
            Command::Line([0.0, 50.0]),
            Command::Close,
        ];
        let blues = Blues::default();
        let mut scratch = Scratch::default();
        let mut out_stems = Vec::new();
        assert!(fit(
            &mut cmds,
            &mut hints,
            &blues,
            0.01,
            &mut scratch,
            &mut out_stems
        ));
        let y_of = |c: &Command| match *c {
            Command::Move(p) | Command::Line(p) => p[1],
            _ => panic!("unexpected command"),
        };
        assert_eq!(y_of(&cmds[0]), y_of(&cmds[2]), "contour 1 tore on close");
        assert_eq!(y_of(&cmds[4]), 50.0, "contour 2 inherited stale move y");
        assert_eq!(y_of(&cmds[4]), y_of(&cmds[6]), "contour 2 tore on close");
    }

    #[test]
    fn fast_path_certificate_matches_dp_with_row_contrast_cost() {
        use crate::outline::Stem;
        use crate::tables::cff::HintValues;

        let run_case = |stems: &[Stem], blues: &Blues| {
            let mut hints = Hints {
                stems: stems.to_vec(),
                masks: Vec::new(),
            };
            let mut cmds = vec![
                Command::Move([0.0, 0.0]),
                Command::Line([100.0, 0.0]),
                Command::Line([100.0, 300.0]),
                Command::Close,
            ];
            let mut scratch = Scratch::default();
            let mut out_stems = Vec::new();
            assert!(fit(
                &mut cmds,
                &mut hints,
                blues,
                0.01,
                &mut scratch,
                &mut out_stems
            ));
            let mut dp = DpScratch {
                specs: scratch.dp.specs.clone(),
                order: (0..stems.len()).collect(),
                ..DpScratch::default()
            };
            solve_chain_dp_cold(&mut dp);
            let got: Vec<(f32, f32)> = hints
                .stems
                .iter()
                .map(|s| (s.position * 0.01, (s.position + s.width) * 0.01))
                .collect();
            (got, dp.solved, scratch.dp.solved.len())
        };
        // Case A: 0 < row_contrast_cost < min_du (fast path skips cold DP and matches it).
        let blues_a = Blues::new(
            &HintValues {
                blue_values: vec![-10.0, 0.0, 100.0, 110.0],
                other_blues: Vec::new(),
                blue_scale: Some(0.039625),
                blue_shift: Some(7.0),
                blue_fuzz: Some(1.0),
                std_hw: None,
                stem_snap_h: Vec::new(),
            },
            1000.0,
        );
        let stems_a = [
            Stem {
                position: 0.0,
                width: 100.0,
                horizontal: true,
            },
            Stem {
                position: 162.0,
                width: 38.0,
                horizontal: true,
            },
        ];
        let (got_a, dp_a, dp_len_a) = run_case(&stems_a, &blues_a);
        assert_eq!(dp_len_a, 0, "Case A should stay on the fast path");
        for (g, d) in got_a.iter().zip(&dp_a) {
            assert!(
                (g.0 - d.0).abs() < 1e-4 && (g.1 - d.1).abs() < 1e-4,
                "{g:?} vs {d:?}"
            );
        }
        // Case B: row_contrast_cost pushes total_g >= min_du (cold DP runs and moves stem 1).
        let stems_b = [
            Stem {
                position: 102.0,
                width: 40.0,
                horizontal: true,
            },
            Stem {
                position: 168.0,
                width: 30.0,
                horizontal: true,
            },
        ];
        let (got_b, dp_b, dp_len_b) = run_case(&stems_b, &Blues::default());
        assert_eq!(
            dp_len_b, 2,
            "Case B should trigger cold DP via row contrast"
        );
        for (g, d) in got_b.iter().zip(&dp_b) {
            assert!(
                (g.0 - d.0).abs() < 1e-4 && (g.1 - d.1).abs() < 1e-4,
                "{g:?} vs {d:?}"
            );
        }
        assert!(
            (got_b[1].0 - 2.0).abs() < 1e-4 && (got_b[1].1 - 2.3).abs() < 1e-4,
            "expected stem 1 separated to (2.0, 2.3), got {:?}",
            got_b[1]
        );
    }

    #[test]
    fn double_blue_optical_fallback_refits_idempotently() {
        use crate::outline::Stem;
        use crate::tables::cff::HintValues;

        let blues = Blues::new(
            &HintValues {
                blue_values: vec![-15.0, 0.0, 125.0, 140.0],
                other_blues: Vec::new(),
                blue_scale: Some(0.039625),
                blue_shift: Some(7.0),
                blue_fuzz: Some(1.0),
                std_hw: None,
                stem_snap_h: Vec::new(),
            },
            1000.0,
        );
        let mut hints = Hints {
            stems: vec![Stem {
                position: 1.0,
                width: 139.0,
                horizontal: true,
            }],
            masks: Vec::new(),
        };
        let mut cmds = vec![
            Command::Move([0.0, 1.0]),
            Command::Line([100.0, 140.0]),
            Command::Line([100.0, 1.0]),
            Command::Close,
        ];
        let mut scratch = Scratch::default();
        let mut out_stems = Vec::new();
        assert!(fit(
            &mut cmds,
            &mut hints,
            &blues,
            0.01,
            &mut scratch,
            &mut out_stems
        ));
        let pass1_cmds = cmds.clone();
        let pass1_hints = hints.clone();
        assert!(fit(
            &mut cmds,
            &mut hints,
            &blues,
            0.01,
            &mut scratch,
            &mut out_stems
        ));
        assert_eq!(cmds, pass1_cmds, "refit moved double-blue fallback outline");
        assert_eq!(hints.stems[0].position, pass1_hints.stems[0].position);
        assert_eq!(hints.stems[0].width, pass1_hints.stems[0].width);
    }
}
