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
    DpScratch, LAMBDA_G, StemSpec, on_grid, pinned_du, place_free_unary, place_from, round,
    solve_chain_dp_cold, solve_dag_cold, stem_width_snaps, within_a_pixel,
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
    active: Vec<(f32, f32)>,
    dp: DpScratch,
    h_idx: Vec<usize>,
    placed_info: Vec<(f32, f32, f32, u64)>,
}

/// Bitset of which of the first 64 mask intervals (bit 0 = before first mask,
/// bits 1..=63 = `hints.masks[0..63]`) activate stem `si`. O(m) for m ≤ 63.
#[inline(always)]
fn stem_mask_bits(hints: &Hints, si: usize) -> u64 {
    if hints.masks.is_empty() {
        return 1;
    }
    let mut bits = if hints.masks[0].0 > 0 { 1u64 } else { 0u64 };
    for (mi, &(_, m)) in hints.masks.iter().enumerate().take(63) {
        if m[si / 8] & (0x80 >> (si % 8)) != 0 {
            bits |= 1u64 << (mi + 1);
        }
    }
    bits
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
        edges,
        dp,
        h_idx,
        ..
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
    let mut conflict = false;
    let mut total_g = 0.0f32;
    let mut min_du = f32::INFINITY;

    let check_prev = |lo: f32,
                      fl: f32,
                      my_mask: u64,
                      placed_info: &[(f32, f32, f32, u64)],
                      conflict: &mut bool,
                      total_g: &mut f32| {
        let Some(&(prev_lo, prev_hi, prev_fhi, _)) = placed_info.last() else {
            return;
        };
        if !has_masks {
            let g_raw = lo - prev_hi;
            if lo < prev_lo || lo <= prev_hi + 1.0 / 1024.0 {
                *conflict = true;
            } else if g_raw > 1.0 / 1024.0 {
                let g_fit = fl - prev_fhi;
                if g_fit < g_raw.min(0.5) {
                    *conflict = true;
                } else {
                    let dg = g_fit - g_raw;
                    *total_g += LAMBDA_G * dg * dg;
                }
            }
        } else {
            for &(p_lo, p_hi, p_fhi, p_mask) in placed_info.iter().rev() {
                if (my_mask & p_mask) == 0 {
                    continue;
                }
                let g_raw = lo - p_hi;
                if lo < p_lo || lo <= p_hi + 1.0 / 1024.0 {
                    *conflict = true;
                } else if g_raw > 1.0 / 1024.0 {
                    let g_fit = fl - p_fhi;
                    if g_fit < g_raw.min(0.5) {
                        *conflict = true;
                    } else {
                        let dg = g_fit - g_raw;
                        *total_g += LAMBDA_G * dg * dg;
                    }
                }
                break;
            }
        }
    };

    for (index, stem) in hints.stems.iter().enumerate().take(MAX_STEMS) {
        if !stem.horizontal {
            continue;
        }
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
            let my_mask = stem_mask_bits(hints, index);
            if !conflict {
                check_prev(
                    at,
                    fitted,
                    my_mask,
                    &scratch.placed_info,
                    &mut conflict,
                    &mut total_g,
                );
            }
            scratch.placed_info.push((at, at, fitted, my_mask));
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
                let my_mask = stem_mask_bits(hints, index);
                if !conflict {
                    check_prev(
                        lo,
                        fitted,
                        my_mask,
                        &scratch.placed_info,
                        &mut conflict,
                        &mut total_g,
                    );
                }
                scratch.placed_info.push((lo, lo, fitted, my_mask));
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
            let ze = |epx: f32, eu: f32, top: bool| {
                if on_grid(epx) {
                    None
                } else {
                    blues.place(eu, top, scale)
                }
            };
            let (mut pinned, mut bl, mut bh) = (None, None, None);
            let ((fl, fh), du) = if let Some(b) = ze(lo, orig_lo, false)
                .map(|t| within_a_pixel(t, lo))
                .and_then(|b| Some((b, place_from(b, hi, w, true)?)))
            {
                bl = Some(b.0);
                pinned = Some(b);
                (b, pinned_du(lo, hi, w, b.0, b.1, true))
            } else if let Some(t) = ze(hi, orig_hi, true)
                .map(|t| within_a_pixel(t, hi))
                .and_then(|t| Some((place_from(t, lo, w, false)?, t)))
            {
                bh = Some(t.1);
                pinned = Some(t);
                (t, pinned_du(lo, hi, w, t.0, t.1, false))
            } else if on_grid(lo) && !on_grid(hi) {
                // Refit 1-ULP guard: preserve an already bottom-anchored optical stem.
                let b = round(lo);
                pinned = Some((b, b + raw_w));
                ((b, b + raw_w), f32::INFINITY)
            } else if on_grid(hi) && !on_grid(lo) {
                // Refit 1-ULP guard: preserve an already top-anchored optical stem.
                let t = round(hi);
                pinned = Some((t - raw_w, t));
                ((t - raw_w, t), f32::INFINITY)
            } else {
                place_free_unary(lo, hi, w, is_int)
            };
            let spec_w = if pinned.is_some() && bl.is_none() && bh.is_none() {
                raw_w
            } else {
                w
            };
            if du < min_du {
                min_du = du;
            }
            let my_mask = stem_mask_bits(hints, index);
            if !conflict {
                check_prev(
                    lo,
                    fl,
                    my_mask,
                    &scratch.placed_info,
                    &mut conflict,
                    &mut total_g,
                );
            }
            scratch.placed_info.push((lo, hi, fh, my_mask));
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

    if conflict || (total_g > 0.0 && total_g >= min_du - 1e-5) {
        resolve_hints_dp_cold(hints, blues, scale, inv_scale, scratch, stems);
    } else {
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

    let Scratch { edges, active, .. } = scratch;
    if edges.len() > 1 && !edges.windows(2).all(|w| w[0].original <= w[1].original) {
        edges.sort_unstable_by(|a, b| a.original.total_cmp(&b.original));
    }
    if hints.masks.is_empty() {
        active.clear();
        for e in &*edges {
            match active.last() {
                Some(&(original, _)) if original == e.original => {}
                Some(&(_, fitted)) => active.push((e.original, e.fitted.max(fitted))),
                None => active.push((e.original, e.fitted)),
            }
        }
        for command in commands {
            ys(command, |y| *y = map(active, *y));
        }
        return true;
    }

    // Single-pass multi-mask mapping with closing endpoint y-sync so mid-contour
    // hintmask switches never tear closed contours open.
    let all = [0xff; MAX_STEMS / 8];
    let masks = std::iter::once(&all).chain(hints.masks.iter().map(|(_, mask)| mask));
    let ends = hints.masks.iter().map(|(at, _)| *at);
    let mut from = 0usize;
    let mut move_orig: Option<[f32; 2]> = None;
    let mut move_fitted_y = 0.0f32;
    let mut last_orig_end: Option<(usize, [f32; 2])> = None;
    for (mask, end) in masks.zip(ends.chain([usize::MAX])) {
        let stop = end.min(commands.len());
        if stop <= from {
            continue;
        }
        select(edges, mask, active);
        for i in from..stop {
            match &mut commands[i] {
                Command::Move(p) => {
                    move_orig = Some(*p);
                    p[1] = map(active, p[1]);
                    move_fitted_y = p[1];
                    last_orig_end = None;
                }
                Command::Line(p) => {
                    last_orig_end = Some((i, *p));
                    p[1] = map(active, p[1]);
                }
                Command::Quad(c, p) => {
                    last_orig_end = Some((i, *p));
                    c[1] = map(active, c[1]);
                    p[1] = map(active, p[1]);
                }
                Command::Cubic(c0, c1, p) => {
                    last_orig_end = Some((i, *p));
                    c0[1] = map(active, c0[1]);
                    c1[1] = map(active, c1[1]);
                    p[1] = map(active, p[1]);
                }
                Command::Close => {
                    if let (Some(mp), Some((li, lp))) = (move_orig.take(), last_orig_end.take())
                        && mp == lp
                    {
                        match &mut commands[li] {
                            Command::Line(p) | Command::Quad(_, p) | Command::Cubic(_, _, p) => {
                                p[1] = move_fitted_y;
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
        from = stop;
    }
    true
}

/// Into `active`, the edges of the stems `mask` makes active, in order,
/// as original and fitted positions, each fitted no lower than the one
/// before and one per original position. O(h).
fn select(edges: &[Edge], mask: &[u8; MAX_STEMS / 8], active: &mut Vec<(f32, f32)>) {
    active.clear();
    for edge in edges {
        if mask[edge.stem / 8] & (0x80 >> (edge.stem % 8)) == 0 {
            continue;
        }
        match active.last() {
            Some(&(original, _)) if original == edge.original => {}
            Some(&(_, fitted)) => active.push((edge.original, edge.fitted.max(fitted))),
            None => active.push((edge.original, edge.fitted)),
        }
    }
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
}
