//! Outline analysis and vertical fitting of one glyph, after the published
//! FreeType auto-hinter design ("Feature Detection", "Blue Zones", "Edge
//! and Segment Alignment", and "Strong versus Weak Interpolation" at
//! <https://freetype.org/autohinting/>; Turner and Lemberg, TUGboat 24:3).
//!
//! 1. **Segments:** the points in a row at one height, curves' extrema, and
//!    pointed tips (`segments`). An extremum less than 1/16 pixel past
//!    its curve's farther end counts only at the glyph's top or bottom or
//!    within reach of a blue zone.
//! 2. **Links:** each segment's best opposite segment across ink, by
//!    distance plus 3.000 ÷ the horizontal overlap (font units at 2.048 per
//!    em, scaled), overlaps of at least 8 units only, among its 32 nearest
//!    segments; one within 1/16 pixel, level across a counter fitting
//!    closed, is none. Two segments each other's best form a stem; a
//!    segment whose best is in a stem with another is a serif of that
//!    other.
//! 3. **Edges:** segments of one direction within a quarter pixel, or a
//!    quarter of the standard stem height, of the first of them, at the
//!    outermost; an edge is round when all its segments are, and takes the
//!    links of its longest linked segment.
//! 4. **Blue edges:** an edge whose ink lies below may align to a top
//!    zone, one whose ink lies above to a bottom zone: a flat edge from
//!    1/40 em short of the reference to the overshoot, or 1/40 em past the
//!    reference when that is farther; a round one from the reference, or
//!    1/40 em short of it when the zone has no separate overshoot, to 1/40
//!    em past the overshoot. A round edge nearer the overshoot takes the
//!    overshoot's fitted position ([`ScaledStyle::place`]).
//! 5. **Fitting**, in pixels: an edge already on a whole pixel stays, and
//!    blue edges go to their zones; then stems with one edge placed, the
//!    other at the stem's width from it (the standard height when within a
//!    quarter of it and half a pixel, rounded, at least a pixel), a blue
//!    edge giving up its zone when no such width keeps the other within a
//!    pixel; then free stems, their lower edge on the grid; then serifs at
//!    their rounded distance from their stem's edge; then single edges at
//!    their proportion between the placed edges below and above, rounded
//!    and kept between them. Last, a stem whose edges were placed apart
//!    under a pixel from each other gets a pixel at least, its edge
//!    outside a zone moving from the other, or both placed as a free stem.
//!    Every edge lands on a whole pixel within a pixel of where it was.
//! 6. **Points:** a segment's points move with its edge; strong points
//!    (on-curve points where the contour turns by more than arctan(1/12))
//!    take their proportion between the nearest
//!    edges below and above, each edge's fitted position taken no lower
//!    than the ones below it so they keep their order; weak points
//!    (control points and smooth on-curve points) take theirs between the
//!    nearest moved points of their contour before and after, or move
//!    with the nearer one. Every point moves by a mix of edge movements,
//!    so at most a pixel.

use std::ops::Range;

use super::globals::ScaledStyle;
use super::hinted;
use super::points::{Point, Points};
use super::segments::{self, FLAT_SLOPE, NO_CURVE, NONE, Segment};
use super::{on_grid, place_from, place_stem, round, stem_width, within_a_pixel};

/// How many neighbours in order of position a link search examines on
/// either side of a segment.
const LINK_CANDIDATES: usize = 32;
/// Opposite segments nearer than this in pixels lie level, as across a
/// counter fitting closed, and form no stem.
const LEVEL_PIXELS: f32 = 1.0 / 16.0;
/// The same in font units when measuring a face's standard stems.
const LEVEL_UNITS: f32 = 1.0 / 64.0;

/// Segments of one direction at one position.
#[derive(Clone, Copy, Debug)]
struct Edge {
    pos: f32,
    /// Its position before and after fitting, in pixels until every edge is
    /// placed, and then in font units after fitting.
    original: f32,
    fitted: f32,
    top: bool,
    round: bool,
    /// Of tips alone, unplaced unless a blue zone aligns it.
    tip: bool,
    /// Whether a blue zone aligns it.
    blue: bool,
    placed: bool,
    /// Placed as one edge of a stem.
    in_stem: bool,
    /// Its stem's other edge, and as a serif its stem's edge: those of its
    /// longest segments with such a one, whose lengths are `longest`.
    link: u32,
    serif: u32,
    longest: [f32; 2],
}

#[derive(Debug, Default)]
pub struct Scratch {
    segments: segments::Scratch,
    /// The segments in order of position, equal ones as they were found:
    /// each one's index below its position's [`total_key`].
    order: Vec<u64>,
    edges: Vec<Edge>,
    /// The edges in order of position.
    sorted: Vec<u32>,
    /// The stems placed, as their lower and upper edges.
    stems: Vec<(u32, u32)>,
    map: Vec<(f32, f32)>,
}

/// The heights of the stems `points` draws, in font units of a face of
/// `units_per_em`, into `heights`. O(p + s log s) for p points and s
/// segments.
pub fn stem_heights(
    points: &Points,
    units_per_em: f32,
    scratch: &mut Scratch,
    heights: &mut Vec<f32>,
) {
    let Scratch {
        segments, order, ..
    } = scratch;
    segments.find(points, LEVEL_UNITS, 0.0, |_| true);
    let segments = &mut segments.all;
    link(units_per_em, LEVEL_UNITS, segments, order);
    for (index, segment) in (0..).zip(&*segments).filter(|(_, segment)| !segment.top) {
        if let Some(other) = partner(segments, index) {
            heights.push(segments[other as usize].pos - segment.pos);
        }
    }
}

/// Fits `points`, a glyph in font units of a face of `units_per_em`, at
/// `scale` pixels per font unit against `style`'s zones and standard stem
/// height, pushing the stems it places onto `stems`; `false`, with no point
/// moved, when its area is not finite, as with a coordinate that is not.
/// O(p log s + s log s + (s + e) × z) for p points, s segments, and e extrema
/// of curves against z ≤ 7 zones.
pub fn fit(
    points: &mut Points,
    units_per_em: f32,
    style: &ScaledStyle,
    scale: f32,
    scratch: &mut Scratch,
    stems: &mut Vec<[f32; 2]>,
) -> bool {
    let level = LEVEL_PIXELS / scale;
    let standard = style.standard;
    let threshold = (0.25 / scale).min(standard.map_or(f32::MAX, |s| s / scale / 4.0));
    let found = scratch
        .segments
        .find(points, level, threshold, |y| style.reaches(y));
    if !found {
        return false;
    }
    let segments = &mut scratch.segments.all;
    link(units_per_em, level, segments, &mut scratch.order);
    group(threshold, scratch);
    for edge in &mut scratch.edges {
        edge.original = edge.pos * scale;
        let zone = style.place(edge.pos, edge.top, edge.round);
        edge.blue = zone.is_some();
        edge.tip &= !edge.blue;
        if edge.tip {
            continue;
        }
        if on_grid(edge.original) {
            // Already on the grid, as a fitted outline's edges are.
            (edge.fitted, edge.placed) = (round(edge.original), true);
        } else if let Some(zone) = zone {
            (edge.fitted, edge.placed) = (within_a_pixel(zone, edge.original), true);
        }
    }
    let width = |a: &Edge, b: &Edge| stem_width((a.pos - b.pos).abs() * scale, standard);
    place(scratch, width);
    for edge in &mut scratch.edges {
        edge.fitted /= scale;
    }
    let fitted = |edge: u32| scratch.edges[edge as usize].fitted;
    let placed = scratch.stems.iter();
    stems.extend(placed.map(|&(low, high)| [fitted(low), fitted(high)]));
    align(points, scratch);
    true
}

/// A float's bits as a key whose unsigned order is [`f32::total_cmp`]'s.
/// O(1).
fn total_key(value: f32) -> u32 {
    let bits = value.to_bits();
    if bits >> 31 == 1 {
        !bits
    } else {
        bits | (1 << 31)
    }
}

/// Sorts `segments` into `order` and finds each one's best opposite one
/// across ink, more than `level` font units away: the least distance plus
/// penalty for a short overlap. O(s log s), each segment against at most
/// [`LINK_CANDIDATES`] before it.
fn link(units_per_em: f32, level: f32, segments: &mut [Segment], order: &mut Vec<u64>) {
    order.clear();
    let key = |(index, segment): (u64, &Segment)| u64::from(total_key(segment.pos)) << 32 | index;
    order.extend((0..).zip(&*segments).map(key));
    order.sort_unstable();
    // The least overlap, and the penalty's numerator.
    let unit = units_per_em / 2048.0;
    let (least, penalty) = ((8.0 * unit).max(f32::MIN_POSITIVE), 3000.0 * unit * unit);
    // Ink lies above a bottom and below its partner, a top after it.
    for at in 0..order.len() {
        let index = order[at] as u32;
        let high = segments[index as usize];
        if !high.top {
            continue;
        }
        let (mut best, mut score) = (NONE, f32::MAX);
        for &key in order[at.saturating_sub(LINK_CANDIDATES)..at].iter().rev() {
            let low = &mut segments[key as u32 as usize];
            let distance = high.pos - low.pos;
            if low.top || distance < level || distance >= score && distance >= low.score {
                continue;
            }
            let overlap = high.max.min(low.max) - high.min.max(low.min);
            if overlap >= least {
                let this = distance + penalty / overlap;
                if this < score {
                    (best, score) = (key as u32, this);
                }
                if this < low.score {
                    (low.best, low.score) = (index, this);
                }
            }
        }
        segments[index as usize].best = best;
    }
}

/// The segment that forms a stem with `segment`, each the other's best.
/// O(1).
fn partner(segments: &[Segment], segment: u32) -> Option<u32> {
    let best = segments[segment as usize].best;
    (segments.get(best as usize)?.best == segment).then_some(best)
}

/// Groups the segments into edges, those of one direction within
/// `threshold` font units of the first, and orders the edges by position, a
/// bottom one before a top one at the same, in `sorted`. O(s).
fn group(threshold: f32, scratch: &mut Scratch) {
    let Scratch {
        segments,
        order,
        edges,
        sorted,
        ..
    } = scratch;
    let segments = &mut segments.all;
    edges.clear();
    sorted.clear();
    // The last bottom edge and the last top one, and where they start.
    let (mut open, mut start) = ([NONE; 2], [f32::NAN; 2]);
    for &key in &*order {
        let segment = &mut segments[key as u32 as usize];
        let side = usize::from(segment.top);
        if segment.pos - start[side] <= threshold {
            let edge = &mut edges[open[side] as usize];
            edge.round &= segment.round;
            edge.tip &= segment.tip;
            // At its outermost segment, away from the ink.
            if edge.top {
                edge.pos = segment.pos;
            }
        } else {
            (open[side], start[side]) = (edges.len() as u32, segment.pos);
            sorted.push(open[side]);
            edges.push(Edge {
                pos: segment.pos,
                original: 0.0,
                fitted: 0.0,
                top: segment.top,
                round: segment.round,
                tip: segment.tip,
                blue: false,
                placed: false,
                in_stem: false,
                link: NONE,
                serif: NONE,
                longest: [0.0; 2],
            });
        }
        segment.edge = open[side];
    }
    // The edges lie in order of their first segments, and a top one's position
    // is its last segment's. That lies past the start of one bottom edge at
    // most, as those of one direction start over `threshold` apart.
    let after = |a: &Edge, b: &Edge| a.pos > b.pos || a.pos == b.pos && a.top && !b.top;
    for at in 1..sorted.len() {
        if after(&edges[sorted[at - 1] as usize], &edges[sorted[at] as usize]) {
            sorted.swap(at - 1, at);
        }
    }
    // Each edge takes the links of its longest linked segment, the last
    // found of equal ones.
    for (index, segment) in (0..).zip(&*segments) {
        let Some(best) = segments.get(segment.best as usize) else {
            continue;
        };
        let stem = best.best == index;
        let other = if stem {
            segment.best
        } else if let Some(other) = partner(segments, segment.best) {
            other
        } else {
            continue;
        };
        let (edge, length) = (&mut edges[segment.edge as usize], segment.max - segment.min);
        let longest = &mut edge.longest[usize::from(stem)];
        if length >= *longest {
            *longest = length;
            let link = if stem {
                &mut edge.link
            } else {
                &mut edge.serif
            };
            *link = segments[other as usize].edge;
        }
    }
}

/// Places every edge in pixels, in the order of the module's step 5, those
/// on the grid and in zones placed before, and lists the stems placed;
/// `width` is the fitted width of the stem between two edges. O(e).
fn place(scratch: &mut Scratch, width: impl Fn(&Edge, &Edge) -> f32) {
    let Scratch {
        edges,
        sorted,
        stems,
        ..
    } = scratch;
    stems.clear();
    // Stems with one edge placed.
    for &index in &*sorted {
        let e = edges[index as usize];
        if !e.placed || e.link == NONE || edges[e.link as usize].placed {
            continue;
        }
        let o = &mut edges[e.link as usize];
        let up = o.pos > e.pos;
        let stem = if up { (index, e.link) } else { (e.link, index) };
        let w = width(&e, o);
        match place_from(e.fitted, o.original, w, up) {
            Some(fitted) => o.fitted = fitted,
            // A blue edge that moved toward its stem's other edge by more
            // than the stem's width gives up its zone.
            None if e.blue => place_both(edges, stem, w),
            None => continue,
        }
        settle(edges, stem, stems);
    }
    if !edges.iter().all(|edge| edge.placed) {
        place_free(edges, sorted, stems, &width);
    }
    // A stem whose edges were placed apart, on the grid or in zones, gets
    // a pixel at least: its edge outside a zone moves from the other, or
    // else both are placed as a free stem.
    for &index in &*sorted {
        let e = &edges[index as usize];
        if e.link == NONE || e.in_stem || edges[e.link as usize].in_stem {
            continue;
        }
        let stem = pair(edges, index, e.link);
        let (low, high) = (edges[stem.0 as usize], edges[stem.1 as usize]);
        if high.fitted - low.fitted < 1.0 {
            let w = width(&low, &high);
            let from_high = || {
                Some((
                    place_from(high.fitted, low.original, w, false)?,
                    high.fitted,
                ))
            };
            let from_low = || Some((low.fitted, place_from(low.fitted, high.original, w, true)?));
            let placed = match (low.blue, high.blue) {
                (_, true) => from_high().or_else(from_low),
                (true, false) => from_low(),
                (false, false) => None,
            };
            match placed {
                Some((a, b)) => {
                    edges[stem.0 as usize].fitted = a;
                    edges[stem.1 as usize].fitted = b;
                }
                None => place_both(edges, stem, w),
            }
        }
        settle(edges, stem, stems);
    }
}

/// Places the edges that neither the grid, a zone, nor a stem with one of
/// those holds: free stems, serifs, and single edges. O(e).
fn place_free(
    edges: &mut [Edge],
    sorted: &[u32],
    stems: &mut Vec<(u32, u32)>,
    width: impl Fn(&Edge, &Edge) -> f32,
) {
    for &index in sorted {
        let e = &edges[index as usize];
        if e.placed || e.link == NONE || edges[e.link as usize].placed {
            continue;
        }
        let (stem, w) = (
            pair(edges, index, e.link),
            width(e, &edges[e.link as usize]),
        );
        place_both(edges, stem, w);
        settle(edges, stem, stems);
    }
    for &index in sorted {
        let e = edges[index as usize];
        if e.placed || e.link != NONE || e.serif == NONE || !edges[e.serif as usize].placed {
            continue;
        }
        let stem = &edges[e.serif as usize];
        let fitted = stem.fitted + round(e.original - stem.original);
        let near = (fitted - e.original).abs() <= 1.0;
        let e = &mut edges[index as usize];
        e.fitted = if near { fitted } else { round(e.original) };
        e.placed = true;
    }
    // The single edges between each two placed ones, before the first, and
    // after the last.
    let (mut low, mut at) = (None, 0);
    while at < sorted.len() {
        let mut next = at;
        let mut high = None;
        while high.is_none() && next < sorted.len() {
            let edge = &edges[sorted[next] as usize];
            high = edge.placed.then_some((edge.original, edge.fitted));
            next += 1;
        }
        for &index in &sorted[at..next - usize::from(high.is_some())] {
            single(&mut edges[index as usize], low, high);
        }
        (low, at) = (high, next);
    }
}

/// Edges `a` and `b`, the lower one first. O(1).
fn pair(edges: &[Edge], a: u32, b: u32) -> (u32, u32) {
    if edges[a as usize].pos <= edges[b as usize].pos {
        (a, b)
    } else {
        (b, a)
    }
}

/// Places both edges of `stem` for its fitted width. O(1).
fn place_both(edges: &mut [Edge], stem: (u32, u32), width: f32) {
    let (low, high) = (stem.0 as usize, stem.1 as usize);
    (edges[low].fitted, edges[high].fitted) =
        place_stem(edges[low].original, edges[high].original, width);
}

/// Lists `stem`, both of whose edges are placed, among `stems`. O(1)
/// amortised.
fn settle(edges: &mut [Edge], stem: (u32, u32), stems: &mut Vec<(u32, u32)>) {
    for edge in [stem.0, stem.1] {
        let edge = &mut edges[edge as usize];
        (edge.placed, edge.in_stem) = (true, true);
    }
    stems.push(stem);
}

/// Places `edge`, in no stem, unless it is of tips alone: in proportion
/// between the placed edges next below and above it, their positions before
/// and after fitting, rounded, within a pixel of where it was and between
/// them. O(1).
fn single(edge: &mut Edge, low: Option<(f32, f32)>, high: Option<(f32, f32)>) {
    if edge.tip {
        return;
    }
    let original = edge.original;
    let target = match (low, high) {
        (Some((a, fa)), Some((b, fb))) if b > a => fa + (original - a) * (fb - fa) / (b - a),
        (Some((near, fitted)), _) | (None, Some((near, fitted))) => original + fitted - near,
        (None, None) => original,
    };
    let mut fitted = round(target);
    if (fitted - original).abs() > 1.0 {
        fitted += if fitted > original { -1.0 } else { 1.0 };
    }
    if let Some((_, low)) = low {
        fitted = fitted.max(low);
    }
    if let Some((_, high)) = high {
        fitted = fitted.min(high);
    }
    edge.fitted = fitted;
}

/// Moves the points with the fitted edges, as the module's step 6 says.
/// O(p log e).
fn align(points: &mut Points, scratch: &mut Scratch) {
    let Scratch {
        segments,
        edges,
        sorted,
        map,
        ..
    } = scratch;
    for segment in &segments.all {
        // Each segment moves with its edge, keeping its place in it.
        let edge = &edges[segment.edge as usize];
        if edge.tip {
            continue;
        }
        let shift = edge.fitted - edge.pos;
        if segment.curve != NO_CURVE {
            let cb = segments.curves[usize::from(segment.curve)];
            for k in 0..usize::from(cb.count) {
                if (cb.claimed & (1 << k)) != 0 {
                    let point = &mut points.all[cb.pts[k] as usize];
                    if !point.moved {
                        (point.fitted, point.moved) = (point.y + shift, true);
                    }
                }
            }
        } else {
            for part in segment.points(points) {
                for point in points.all[part].iter_mut().filter(|point| !point.moved) {
                    (point.fitted, point.moved) = (point.y + shift, true);
                }
            }
        }
    }
    // Strong points move by a map that keeps their order: each edge's
    // fitted position no lower than the one's below.
    map.clear();
    let mut last = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for &index in &*sorted {
        let edge = &edges[index as usize];
        if !edge.tip && edge.pos > last.0 {
            last = (edge.pos, edge.fitted.max(last.1));
            map.push(last);
        }
    }
    for contour in &points.contours {
        let points = &mut points.all[contour.clone()];
        // The first and the last point moved so far, weak ones apart.
        let (mut first, mut last) = (None, 0);
        for at in 0..points.len() {
            if !points[at].moved {
                if !strong(points, at) {
                    continue;
                }
                points[at].fitted = hinted::map(map, points[at].y);
            }
            if first.is_some() {
                weak(points, last, at, last + 1..at);
            } else {
                first = Some(at);
            }
            last = at;
        }
        match first {
            Some(first) => {
                weak(points, last, first, last + 1..points.len());
                weak(points, last, first, 0..first);
            }
            None => points.iter_mut().for_each(|point| point.fitted = point.y),
        }
    }
}

/// Whether point `at` of a contour of `points` is strong: on the curve,
/// where the contour does not run on smoothly. O(1).
fn strong(points: &[Point], at: usize) -> bool {
    let this = points[at];
    if !this.on {
        return false;
    }
    let before = points[if at == 0 { points.len() - 1 } else { at - 1 }];
    let after = points.get(at + 1).unwrap_or(&points[0]);
    let (ix, iy) = (this.x - before.x, this.y - before.y);
    let (ox, oy) = (after.x - this.x, after.y - this.y);
    let dot = ix * ox + iy * oy;
    let cross = ix * oy - iy * ox;
    dot <= 0.0 || cross.abs() * FLAT_SLOPE > dot
}

/// Moves the weak `points` of `range` between the moved ones `a` and `b`:
/// in the same proportion as they lie between them by y, or as the nearer
/// one when they lie outside. O(the range).
#[inline(always)]
fn weak(points: &mut [Point], a: usize, b: usize, range: Range<usize>) {
    if range.is_empty() {
        return;
    }
    let (low, high) = if points[a].y <= points[b].y {
        (points[a], points[b])
    } else {
        (points[b], points[a])
    };
    for point in &mut points[range] {
        point.fitted = if point.y <= low.y || low.y == high.y {
            point.y + low.fitted - low.y
        } else if point.y >= high.y {
            point.y + high.fitted - high.y
        } else {
            low.fitted + (point.y - low.y) * (high.fitted - low.fitted) / (high.y - low.y)
        };
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::outline::Command;
    use super::*;

    /// The points of the rectangles `(x0, y0, x1, y1)`, drawn clockwise.
    fn rectangles(rects: &[(f32, f32, f32, f32)]) -> Points {
        let mut commands = Vec::new();
        for &(x0, y0, x1, y1) in rects {
            commands.extend([
                Command::Move([x0, y0]),
                Command::Line([x0, y1]),
                Command::Line([x1, y1]),
                Command::Line([x1, y0]),
                Command::Close,
            ]);
        }
        let mut points = Points::default();
        points.load(&commands);
        points
    }

    #[test]
    fn links_a_stem_across_its_whole_width_before_a_nearer_corner() {
        // Under the first bar's top lies its own bottom, 100 below, and the
        // second's bottom, 80 below but over 5 units of its width alone.
        let points = rectangles(&[(0.0, 0.0, 400.0, 100.0), (395.0, 20.0, 500.0, 50.0)]);
        let mut heights = Vec::new();
        stem_heights(&points, 1000.0, &mut Scratch::default(), &mut heights);
        assert_eq!(heights, [100.0, 30.0]);
    }

    #[test]
    fn orders_edges_by_their_outermost_segments() {
        // Tops at 500 and 520 are one edge, at 520. It lies past the bottom
        // edge at 510, which starts after it.
        let points = rectangles(&[
            (0.0, 300.0, 100.0, 500.0),
            (200.0, 300.0, 300.0, 520.0),
            (400.0, 510.0, 500.0, 800.0),
        ]);
        let mut scratch = Scratch::default();
        assert!(scratch.segments.find(&points, 1.0, 0.0, |_| false));
        link(1000.0, 1.0, &mut scratch.segments.all, &mut scratch.order);
        group(25.0, &mut scratch);
        let edges = scratch.sorted.iter().map(|&at| scratch.edges[at as usize]);
        let found: Vec<_> = edges.map(|edge| (edge.pos, edge.top)).collect();
        let expected = [(300.0, false), (510.0, false), (520.0, true), (800.0, true)];
        assert_eq!(found, expected);
    }

    #[test]
    fn places_a_single_edge_in_proportion_between_its_neighbours() {
        // At 16 ppem the bars' inner edges go from 1,6 to 2 and from 14,4 to
        // 14. A top at 10,4 between them, with no stem, comes to 10,25.
        let mut points = Points::default();
        points.load(&[
            Command::Move([0.0, 0.0]),
            Command::Line([0.0, 100.0]),
            Command::Line([400.0, 100.0]),
            Command::Line([400.0, 0.0]),
            Command::Close,
            Command::Move([0.0, 900.0]),
            Command::Line([0.0, 1000.0]),
            Command::Line([400.0, 1000.0]),
            Command::Line([400.0, 900.0]),
            Command::Close,
            Command::Move([650.0, 600.0]),
            Command::Line([600.0, 650.0]),
            Command::Line([700.0, 650.0]),
            Command::Close,
        ]);
        let (style, scale) = (ScaledStyle::default(), 0.016);
        let mut scratch = Scratch::default();
        assert!(fit(
            &mut points,
            1000.0,
            &style,
            scale,
            &mut scratch,
            &mut Vec::new()
        ));
        let pixels = [1, 4, 9].map(|at| round(points.all[at].fitted * scale));
        assert_eq!(pixels, [2.0, 14.0, 10.0]);
    }

    #[test]
    fn keys_order_positions_by_total_order() {
        let mut positions = [
            f32::NAN,
            1.0,
            -0.0,
            f32::NEG_INFINITY,
            0.0,
            -f32::NAN,
            -1.0,
            f32::INFINITY,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
        ];
        positions.sort_by(f32::total_cmp);
        assert!(positions.is_sorted_by(|&a, &b| total_key(a) < total_key(b)));
    }
}
