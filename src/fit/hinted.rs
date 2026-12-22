//! Fitting by a CFF glyph's horizontal stem hints (Adobe TN 5177, 4.1 and
//! 4.3): each `hstem` is placed once, its edge in an alignment zone where
//! [`Blues::place`] puts it, its other edge at its width rounded to whole
//! pixels, at least one, from there, and a stem outside every zone with
//! its lower edge on the grid. An edge hint (width −20, the top edge at
//! the stem's position; −21, the bottom edge at position − 21) places
//! only its one edge. The points drawn under each `hintmask` then move by
//! the piecewise-linear map through the edges of the stems it makes
//! active, all of them before the first mask: a point on an edge lands on
//! it, one between two edges keeps its proportion between them, and one
//! past the outermost moves with it.

use super::super::outline::{Hints, MAX_STEMS};
use super::blues::Blues;
use super::points::Points;
use super::{on_grid, place_from, place_stem, round, stem_width, within_a_pixel};

/// One fitted stem edge: before and after fitting in pixels, and its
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
}

/// Fits `points` by the horizontal stems of `hints` against `blues` at
/// `scale` pixels per font unit, and rewrites those stems at their fitted
/// positions, pushing each fitted stem's edges onto `stems`; `None`, with
/// nothing changed, when the glyph has no horizontal stem among its first
/// 96, the most a mask can name, and else one for each 32 edges or fewer
/// each mask in force at a point chose among. O(h log h + m × h + p log h)
/// for h ≤ 96 stems, m masks, and p points.
pub fn fit(
    points: &mut Points,
    hints: &mut Hints,
    blues: &Blues,
    scale: f32,
    scratch: &mut Scratch,
    stems: &mut Vec<[f32; 2]>,
) -> Option<u64> {
    scratch.edges.clear();
    for (index, stem) in hints.stems.iter().enumerate().take(MAX_STEMS) {
        if !stem.horizontal {
            continue;
        }
        let position = stem.position * scale;
        let mut edge = |original: f32, fitted: f32| {
            scratch.edges.push(Edge {
                original,
                fitted,
                stem: index,
            })
        };
        if stem.width == -20.0 || stem.width == -21.0 || stem.width == 0.0 {
            // An edge hint, or a stem of no width, which is one edge too.
            let top = stem.width != -21.0;
            let at = if top {
                position
            } else {
                position + stem.width * scale
            };
            let fitted = if on_grid(at) {
                round(at)
            } else {
                blues
                    .place(at / scale, top, scale)
                    .map_or(round(at), |target| within_a_pixel(target, at))
            };
            edge(at, fitted);
        } else if stem.width > 0.0 {
            let (low, high) = (position, position + stem.width * scale);
            let width = stem_width(high - low, None);
            // An edge on a whole pixel, as a fitted stem's are, stays as an
            // edge in a zone would go there.
            let place = |edge: f32, top: bool| {
                if on_grid(edge) {
                    Some(round(edge))
                } else {
                    blues.place(edge / scale, top, scale)
                }
            };
            let (bottom, top) = (place(low, false), place(high, true));
            let from_bottom = bottom.and_then(|bottom| {
                let bottom = within_a_pixel(bottom, low);
                Some((bottom, place_from(bottom, high, width, true)?))
            });
            let from_top = || {
                let top = within_a_pixel(top?, high);
                Some((place_from(top, low, width, false)?, top))
            };
            let (fitted_low, fitted_high) = from_bottom
                .or_else(from_top)
                .unwrap_or_else(|| place_stem(low, high, width));
            edge(low, fitted_low);
            edge(high, fitted_high);
        }
    }
    if scratch.edges.is_empty() {
        return None;
    }
    // The stems at their fitted positions, and their edges as placed, from
    // the edges in stem order, a stem's one or two together.
    let mut at = 0;
    while at < scratch.edges.len() {
        let first = scratch.edges[at];
        let stem = &mut hints.stems[first.stem];
        match scratch
            .edges
            .get(at + 1)
            .filter(|edge| edge.stem == first.stem)
        {
            Some(second) => {
                let (low, high) = (first.fitted / scale, second.fitted / scale);
                stem.position = low;
                stem.width = high - low;
                stems.push([low, high]);
                at += 2;
            }
            None => {
                let edge = first.fitted / scale;
                stem.position = if stem.width == -21.0 {
                    edge + 21.0
                } else {
                    edge
                };
                at += 1;
            }
        }
    }
    scratch
        .edges
        .sort_by(|a, b| a.original.total_cmp(&b.original));
    let all = [0xff; MAX_STEMS / 8];
    let mut masks = hints.masks.iter().peekable();
    let mut mask = &all;
    let mut stale = true;
    let mut masked = 0;
    for point in 0..points.len() {
        let command = points.command[point] as usize;
        while let Some((_, next)) = masks.next_if(|(at, _)| *at <= command) {
            mask = next;
            stale = true;
        }
        if stale {
            active(&scratch.edges, mask, &mut scratch.active);
            masked += scratch.edges.len().div_ceil(32) as u64;
            stale = false;
        }
        let y = points.y[point] * scale;
        points.y[point] = map(&scratch.active, y) / scale;
    }
    Some(masked)
}

/// Into `active`, the edges of the stems `mask` makes active, in order,
/// as original and fitted positions, each fitted no lower than the one
/// before and one per original position. O(h).
fn active(edges: &[Edge], mask: &[u8; MAX_STEMS / 8], active: &mut Vec<(f32, f32)>) {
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
/// positions with their fitted ones; unmoved without edges. O(log e).
pub fn map(edges: &[(f32, f32)], y: f32) -> f32 {
    let (Some(first), Some(last)) = (edges.first(), edges.last()) else {
        return y;
    };
    if y <= first.0 {
        return y + first.1 - first.0;
    }
    if y >= last.0 {
        return y + last.1 - last.0;
    }
    let above = edges.partition_point(|edge| edge.0 <= y);
    let (a, b) = (edges[above - 1], edges[above]);
    a.1 + (y - a.0) * (b.1 - a.1) / (b.0 - a.0)
}
