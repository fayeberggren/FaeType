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

use super::super::outline::{Command, Hints, MAX_STEMS};
use super::blues::Blues;
use super::points::ys;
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

/// Fits `commands` by the horizontal stems of `hints` against `blues` at
/// `scale` pixels per font unit, and rewrites those stems at their fitted
/// positions, pushing each fitted stem's edges onto `stems`; `false`, with
/// nothing changed, when the glyph has no horizontal stem among its first
/// 96, the most a mask can name. O(h log h + m × h + p log h) for h ≤ 96
/// stems, m masks, and p points.
pub fn fit(
    commands: &mut [Command],
    hints: &mut Hints,
    blues: &Blues,
    scale: f32,
    scratch: &mut Scratch,
    stems: &mut Vec<[f32; 2]>,
) -> bool {
    let Scratch { edges, active } = scratch;
    edges.clear();
    for (index, stem) in hints.stems.iter_mut().enumerate().take(MAX_STEMS) {
        if !stem.horizontal {
            continue;
        }
        let position = stem.position * scale;
        let mut edge = |original: f32, fitted: f32| {
            edges.push(Edge {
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
            let fitted = fitted / scale;
            stem.position = if top { fitted } else { fitted + 21.0 };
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
            let from_bottom = place(low, false).and_then(|bottom| {
                let bottom = within_a_pixel(bottom, low);
                Some((bottom, place_from(bottom, high, width, true)?))
            });
            let from_top = || {
                let top = within_a_pixel(place(high, true)?, high);
                Some((place_from(top, low, width, false)?, top))
            };
            let (fitted_low, fitted_high) = from_bottom
                .or_else(from_top)
                .unwrap_or_else(|| place_stem(low, high, width));
            edge(low, fitted_low);
            edge(high, fitted_high);
            let (low, high) = (fitted_low / scale, fitted_high / scale);
            (stem.position, stem.width) = (low, high - low);
            stems.push([low, high]);
        }
    }
    if edges.is_empty() {
        return false;
    }
    edges.sort_by(|a, b| a.original.total_cmp(&b.original));
    // Each mask holds from its command to the next one's, and before the
    // first all stems are active.
    let all = [0xff; MAX_STEMS / 8];
    let masks = std::iter::once(&all).chain(hints.masks.iter().map(|(_, mask)| mask));
    let ends = hints.masks.iter().map(|(at, _)| *at);
    let (mut rest, mut from) = (commands, 0);
    for (mask, end) in masks.zip(ends.chain([usize::MAX])) {
        let (part, after) = rest.split_at_mut(end.saturating_sub(from).min(rest.len()));
        (rest, from) = (after, from + part.len());
        if part.is_empty() {
            continue;
        }
        select(edges, mask, active);
        for command in part {
            ys(command, |y| *y = map(active, *y * scale) / scale);
        }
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
