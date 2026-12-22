//! Outline analysis and vertical fitting of one glyph, after the published
//! FreeType auto-hinter design ("Feature Detection", "Blue Zones", "Edge
//! and Segment Alignment", and "Strong versus Weak Interpolation" at
//! <https://freetype.org/autohinting/>; Turner and Lemberg, TUGboat 24:3).
//!
//! 1. **Segments:** maximal runs of successive points whose steps run
//!    horizontally within arctan(1/12), about 4,7°, one way, at their
//!    outermost on-curve point on the side away from the ink. A segment is
//!    round when both its end points are control points. Beyond the
//!    published design, two more kinds of round segment let hand-drawn
//!    and pointed shapes align. A curve whose y extremum lies inside it,
//!    more than 1/64 unit past both its ends, extends a run of its
//!    direction that holds one of its points when the extremum lies past
//!    the run, and otherwise, unless a run holds one of its control
//!    points, is a segment of its own at the extremum; one lying less than
//!    1/16 pixel past its farther end counts only at the glyph's top or
//!    bottom or within reach of a blue zone. An on-curve point at the
//!    glyph's top or bottom where the contour turns back, a pointed tip,
//!    is a segment too, placed only when a blue zone aligns it. A
//!    segment's direction says on which side the ink lies, from the
//!    outline's orientation, so TrueType's clockwise and PostScript's
//!    anticlockwise outer contours read alike.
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
//!    overshoot's fitted position.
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

use super::globals::ScaledStyle;
use super::points::{DEPTH, Points, curve_extrema, next, previous};
use super::{on_grid, place_from, place_stem, round, stem_width, within_a_pixel};

const NONE: u32 = u32::MAX;
/// A point the tip search has looked at and left in no segment.
const EXAMINED: u32 = u32::MAX - 1;
/// The most opposite segments a link search examines.
const LINK_CANDIDATES: usize = 32;
/// A step runs horizontally when its rise is at most 1/12 of its run.
const FLAT_SLOPE: f32 = 12.0;
/// How far, in font units, a curve's extremum must lie past a run for the
/// run to take the curve in, past the rounding of an extremum at the
/// curve's end.
const BEYOND: f32 = 0.05;
/// Opposite segments nearer than this in pixels lie level, as across a
/// counter fitting closed, and form no stem.
const LEVEL_PIXELS: f32 = 1.0 / 16.0;
/// The same in font units when measuring a face's standard stems.
const LEVEL_UNITS: f32 = 1.0 / 64.0;

/// A run of points along the x axis.
#[derive(Clone, Copy, Debug)]
pub struct Segment {
    contour: u32,
    first: u32,
    last: u32,
    /// Its y in font units.
    pub pos: f32,
    min: f32,
    max: f32,
    /// 1 when the ink lies below it, the top of a feature; −1 above; 0
    /// for a curve or tip whose way along x is not a number.
    pub dir: i8,
    pub round: bool,
    /// A pointed tip, which aligns only to a blue zone.
    tip: bool,
    best: u32,
    link: u32,
    serif: u32,
    edge: u32,
}

impl Segment {
    fn length(&self) -> f32 {
        self.max - self.min
    }
}

/// Segments of one direction at one position.
#[derive(Clone, Copy, Debug)]
struct Edge {
    pos: f32,
    dir: i8,
    round: bool,
    /// Of tips alone, unplaced unless a blue zone aligns it.
    tip: bool,
    link: u32,
    serif: u32,
    /// The fitted pixel of an aligning blue zone.
    blue: Option<f32>,
    fitted: f32,
    done: bool,
    /// Placed as one edge of a stem.
    in_stem: bool,
}

/// A y extremum inside a curve ([`curve_extrema`]): the curve's contour,
/// the extremum's y, the sign of the curve's x velocity there, how far it
/// lies beyond the curve's farther end, and the curve's first and last
/// points.
#[derive(Clone, Copy, Debug)]
struct Extremum {
    contour: u32,
    y: f32,
    way: f32,
    depth: f32,
    first: u32,
    last: u32,
}

#[derive(Debug, Default)]
pub struct Scratch {
    segments: Vec<Segment>,
    /// How each step of a contour runs ([`step`]), and the extrema of the
    /// curves of every contour.
    steps: Vec<i8>,
    extrema: Vec<Extremum>,
    /// The segments in order of position ([`by_position`]), and what the
    /// link search reads of each.
    order: Vec<u32>,
    spans: Vec<Span>,
    /// The sort keys of the last [`by_position`].
    keys: Vec<u64>,
    edges: Vec<Edge>,
    sorted: Vec<u32>,
    original: Vec<f32>,
    touched: Vec<bool>,
    member: Vec<u32>,
    longest: Vec<(f32, f32)>,
    below: Vec<u32>,
    placed: Vec<(usize, usize)>,
    map: Vec<(f32, f32)>,
}

/// The constants of the link search for `units_per_em`: the least
/// overlap and the overlap penalty's numerator.
fn link_constants(units_per_em: f32) -> (f32, f32) {
    let unit = units_per_em / 2048.0;
    (8.0 * unit, 3000.0 * unit * unit)
}

/// Finds the segments of `points` and links them into `scratch`: curves
/// whose extremum lies less than `level` font units past their ends count
/// only at the glyph's top or bottom or where `zoned` holds for the
/// extremum's y, and opposite segments within `level` are not linked.
/// O(p + s log s) for p points and s segments.
fn analyse(
    points: &Points,
    units_per_em: f32,
    level: f32,
    zoned: &dyn Fn(f32) -> bool,
    scratch: &mut Scratch,
) {
    segments(points, level, zoned, scratch);
    link(scratch, units_per_em, level);
}

/// The heights of the stems `points` draws, in font units, into
/// `heights`. O(p + s log s).
pub fn stem_heights(
    points: &Points,
    units_per_em: f32,
    scratch: &mut Scratch,
    heights: &mut Vec<f32>,
) {
    analyse(points, units_per_em, LEVEL_UNITS, &|_| true, scratch);
    for segment in &scratch.segments {
        if segment.link != NONE && segment.dir < 0 {
            heights.push(scratch.segments[segment.link as usize].pos - segment.pos);
        }
    }
}

/// How a step by `dx` and `dy` runs: 1 rightward or −1 leftward along
/// the x axis, 2 when it does not move, and 0 otherwise. O(1).
#[inline(always)]
fn step(dx: f32, dy: f32) -> i8 {
    let still = (dx == 0.0) & (dy == 0.0);
    let flat = dy.abs() * FLAT_SLOPE <= dx.abs();
    let along = if dx > 0.0 { 1 } else { -1 };
    let way = if flat { along } else { 0 };
    if still { 2 } else { way }
}

/// The signed area of `points`' polygon of all its points, positive when
/// anticlockwise in y-up coordinates, and the lowest and highest y of its
/// on-curve points. O(p).
fn area_and_bounds(points: &Points) -> (f32, Option<(f32, f32)>) {
    let mut sum = 0.0;
    // Each comparison keeps the lower or higher y as `min` and `max` do,
    // passing over NaN.
    let (mut low, mut high) = (f32::INFINITY, f32::NEG_INFINITY);
    let mut bound = |y: f32, on: bool| {
        let (below, above) = if on { (y, y) } else { (low, high) };
        low = if below < low { below } else { low };
        high = if above > high { above } else { high };
    };
    for contour in &points.contours {
        let (x, y) = (&points.x[contour.clone()], &points.y[contour.clone()]);
        let on = &points.on[contour.clone()];
        // Each point with the next, then the last with the first.
        let pairs = x.iter().zip(&x[1..]).zip(y.iter().zip(&y[1..]));
        for (((&x0, &x1), (&y0, &y1)), &on) in pairs.zip(on) {
            sum += x0 * y1 - x1 * y0;
            bound(y0, on);
        }
        if let (Some(&x0), Some(&y0), Some(&x1), Some(&y1), Some(&on)) =
            (x.last(), y.last(), x.first(), y.first(), on.last())
        {
            sum += x0 * y1 - x1 * y0;
            bound(y0, on);
        }
    }
    (sum / 2.0, (low <= high).then_some((low, high)))
}

/// How each step of a contour of `x` and `y` runs ([`step`]) into `ways`,
/// from each point to the next, then from the last to the first. O(n) for
/// its n points.
fn steps(x: &[f32], y: &[f32], ways: &mut Vec<i8>) {
    ways.clear();
    ways.resize(x.len(), 0);
    let pairs = x.iter().zip(&x[1..]).zip(y.iter().zip(&y[1..]));
    for (way, ((&x0, &x1), (&y0, &y1))) in ways.iter_mut().zip(pairs) {
        *way = step(x1 - x0, y1 - y0);
    }
    if let (Some(&x0), Some(&y0), Some(&x1), Some(&y1), Some(way)) =
        (x.last(), y.last(), x.first(), y.first(), ways.last_mut())
    {
        *way = step(x1 - x0, y1 - y0);
    }
}

/// Takes a point at `x` and `y`, on the curve when `on`, into a run
/// whose ink lies on side `dir`: its extent along x from `min` to `max`,
/// and `pos`, its outermost on-curve y away from its ink, NaN before one.
/// O(1).
#[inline(always)]
fn take((x, y, on): (f32, f32, bool), dir: f32, min: &mut f32, max: &mut f32, pos: &mut f32) {
    *min = min.min(x);
    *max = max.max(x);
    if on && (pos.is_nan() || dir * (y - *pos) > 0.0) {
        *pos = y;
    }
}

/// The runs of `contour` of `points`, its index and its points, as
/// segments onto `segments`, from step `start` of the contour's steps
/// `ways`: maximal runs of steps one way along the x axis, a still step
/// joining the run before it, `flip` turning a run's way into the side its
/// ink lies on. Each point's entry of `member`, the contour's, names the
/// last segment holding it. O(n) for its n points.
fn runs(
    points: &Points,
    (index, contour): (usize, &std::ops::Range<usize>),
    (ways, start): (&[i8], usize),
    flip: i8,
    segments: &mut Vec<Segment>,
    member: &mut [u32],
) {
    let (x, y) = (&points.x[contour.clone()], &points.y[contour.clone()]);
    let on = &points.on[contour.clone()];
    let point = |p: usize| (x[p], y[p], on[p]);
    let n = ways.len();
    // The open run: its way, 0 when none is open, its first and last
    // points, the side its ink lies on, its extent along x, and its
    // position.
    let mut way = 0;
    let (mut first, mut last, mut dir) = (0, 0, 0.0);
    let (mut min, mut max, mut pos) = (0.0, 0.0, 0.0);
    let close = |segments: &mut Vec<Segment>,
                 (first, last): (usize, usize),
                 way: i8,
                 (min, max, pos): (f32, f32, f32)| {
        segments.push(Segment {
            contour: index as u32,
            first: (contour.start + first) as u32,
            last: (contour.start + last) as u32,
            pos,
            min,
            max,
            dir: way * flip,
            round: !on[first] && !on[last],
            tip: false,
            best: NONE,
            link: NONE,
            serif: NONE,
            edge: NONE,
        });
    };
    // Each step from `start` on, cyclically: from `start` to the last,
    // then from the first to `start`, from point `k` to the next.
    for (from, to) in [(start, n), (0, start)] {
        for (k, &this) in (from..to).zip(&ways[from..to]) {
            if this == 0 {
                if way != 0 {
                    close(segments, (first, last), way, (min, max, pos));
                    way = 0;
                }
                continue;
            }
            if this != 2 && this != way {
                if way != 0 {
                    close(segments, (first, last), way, (min, max, pos));
                }
                (way, first, dir) = (this, k, f32::from(this * flip));
                (min, max, pos) = (f32::MAX, f32::MIN, f32::NAN);
                take(point(k), dir, &mut min, &mut max, &mut pos);
                member[k] = segments.len() as u32;
            }
            if way != 0 {
                last = if k + 1 < n { k + 1 } else { 0 };
                take(point(last), dir, &mut min, &mut max, &mut pos);
                member[last] = segments.len() as u32;
            }
        }
    }
    if way != 0 {
        close(segments, (first, last), way, (min, max, pos));
    }
}

/// The segments of `points` into `scratch.segments`, curves whose
/// extremum lies less than `shallow` font units past their ends only at
/// the glyph's top or bottom or where `zoned` holds. O(p).
fn segments(points: &Points, shallow: f32, zoned: &dyn Fn(f32) -> bool, scratch: &mut Scratch) {
    let Scratch {
        segments,
        member,
        steps: ways,
        extrema,
        ..
    } = scratch;
    segments.clear();
    member.clear();
    member.resize(points.len(), NONE);
    let (area, mut bounds) = area_and_bounds(points);
    // TrueType's outer contours run clockwise, so their tops run right;
    // PostScript's run the other way.
    let flip: i8 = if area > 0.0 { -1 } else { 1 };
    for (index, contour) in points.contours.iter().enumerate() {
        if contour.len() < 2 {
            continue;
        }
        let (x, y) = (&points.x[contour.clone()], &points.y[contour.clone()]);
        steps(x, y, ways);
        let ways = &ways[..];
        // Start at a step that ends any run before it: a turn off the
        // axis, or a reversal along it, the way before the first step
        // being the contour's last.
        let mut way = ways.iter().rev().copied().find(|&s| s == 1 || s == -1);
        let start = ways.iter().position(|&this| match this {
            0 => true,
            2 => false,
            this => way.replace(this).is_some_and(|before| before != this),
        });
        if let Some(start) = start {
            let member = &mut member[contour.clone()];
            runs(
                points,
                (index, contour),
                (ways, start),
                flip,
                segments,
                member,
            );
        }
    }
    // The outline's lowest and highest y, of its on-curve points and its
    // curves' extrema, found once.
    extrema.clear();
    for (index, contour) in points.contours.iter().enumerate() {
        curve_extrema(points, contour, |y, way, depth, first, last| {
            let (low, high) = bounds.get_or_insert((y, y));
            (*low, *high) = (low.min(y), high.max(y));
            extrema.push(Extremum {
                contour: index as u32,
                y,
                way,
                depth,
                first: first as u32,
                last: last as u32,
            });
        });
    }
    let (low, high) = bounds.unwrap_or((0.0, 0.0));
    // A curve with an extremum inside joins a run of its direction holding
    // one of its points when the extremum lies beyond the run, which then
    // lies at it; a run holding one of its control points takes it in
    // anyway; otherwise the curve is its own segment.
    for extremum in extrema.iter() {
        let Extremum {
            contour: index,
            y,
            way,
            depth,
            first,
            last,
        } = *extremum;
        let (index, first, last) = (index as usize, first as usize, last as usize);
        let contour = &points.contours[index];
        'extremum: {
            let extreme = y - low <= DEPTH || high - y <= DEPTH;
            if depth < shallow && !extreme && !zoned(y) {
                break 'extremum;
            }
            let dir = way as i8 * flip;
            // The run holding a point of the curve, a control point first.
            let (mut held, mut by_control) = (NONE, false);
            let mut point = first;
            loop {
                if member[point] != NONE {
                    if point != first && point != last {
                        (held, by_control) = (member[point], true);
                        break;
                    }
                    if held == NONE {
                        held = member[point];
                    }
                }
                if point == last {
                    break;
                }
                point = next(point, contour);
            }
            if let Some(run) = segments.get_mut(held as usize) {
                let beyond = run.pos.is_nan() || f32::from(dir) * (y - run.pos) > BEYOND;
                if run.dir == dir && beyond {
                    run.pos = y;
                    let mut point = first;
                    loop {
                        if point != first && point == run.first as usize {
                            run.first = first as u32;
                        }
                        if point != last && point == run.last as usize {
                            run.last = last as u32;
                        }
                        member[point] = held;
                        run.min = run.min.min(points.x[point]);
                        run.max = run.max.max(points.x[point]);
                        if point == last {
                            break;
                        }
                        point = next(point, contour);
                    }
                    break 'extremum;
                }
                if by_control {
                    break 'extremum;
                }
            }
            let mut own = segment(points, index, contour, first, last, dir);
            own.pos = y;
            own.round = true;
            segments.push(own);
        }
    }
    // An on-curve point in no segment at the glyph's top or bottom where the
    // contour turns back along the y axis, a pointed tip, is a round
    // segment of its own, with the points that coincide with it.
    let candidate = |(&y, &on): (&f32, &bool), member: u32| {
        on & ((y - low <= DEPTH) | (high - y <= DEPTH)) & (member == NONE)
    };
    for (index, contour) in points.contours.iter().enumerate() {
        let (ys, on) = (&points.y[contour.clone()], &points.on[contour.clone()]);
        // Most contours have none, found without stopping at each point.
        let all = ys.iter().zip(on).zip(&member[contour.clone()]);
        if !all.fold(false, |any, (point, &member)| {
            any | candidate(point, member)
        }) {
            continue;
        }
        // Each in turn, those coinciding with an earlier one taken with it.
        let mut from = 0;
        loop {
            let members = &member[contour.clone()];
            let Some(found) = ys[from..]
                .iter()
                .zip(&on[from..])
                .zip(&members[from..])
                .position(|(point, &member)| candidate(point, member))
            else {
                break;
            };
            let (point, y) = (contour.start + from + found, ys[from + found]);
            from += found + 1;
            // The run of points coinciding with it, each examined once.
            let same = |p: usize| points.x[p] == points.x[point] && points.y[p] == points.y[point];
            let (mut first, mut last) = (point, point);
            while previous(first, contour) != last && same(previous(first, contour)) {
                first = previous(first, contour);
            }
            while next(last, contour) != first && same(next(last, contour)) {
                last = next(last, contour);
            }
            let (before, after) = (previous(first, contour), next(last, contour));
            let (rise_before, rise_after) = (points.y[before] - y, points.y[after] - y);
            // The way along x the contour turns back, none when the
            // neighbours share an x, which takes no tip.
            let along = points.x[after] - points.x[before];
            let way = along.signum();
            let mut free = true;
            let mut p = first;
            loop {
                free &= member[p] == NONE;
                if p == last {
                    break;
                }
                p = next(p, contour);
            }
            let tip = free && before != last && rise_before * rise_after > 0.0 && along != 0.0;
            let mark = if tip { segments.len() as u32 } else { EXAMINED };
            let mut p = first;
            loop {
                if member[p] == NONE {
                    member[p] = mark;
                }
                if p == last {
                    break;
                }
                p = next(p, contour);
            }
            if tip {
                let mut tip = segment(points, index, contour, first, last, way as i8 * flip);
                tip.round = true;
                tip.tip = true;
                segments.push(tip);
            }
        }
    }
    for segment in segments.iter_mut().filter(|segment| segment.pos.is_nan()) {
        // Control points alone, with no extremum between them.
        let contour = &points.contours[segment.contour as usize];
        let (mut sum, mut count, mut point) = (0.0, 0.0, segment.first as usize);
        loop {
            sum += points.y[point];
            count += 1.0;
            if point == segment.last as usize {
                break;
            }
            point = next(point, contour);
        }
        segment.pos = sum / count;
    }
}

/// The segment of `contour`'s points from `first` to `last`, cyclically,
/// running `dir`, at its outermost on-curve point on the side away from
/// its ink, or NaN without one. O(its points).
fn segment(
    points: &Points,
    contour_index: usize,
    contour: &std::ops::Range<usize>,
    first: usize,
    last: usize,
    dir: i8,
) -> Segment {
    let (mut min, mut max) = (f32::MAX, f32::MIN);
    let mut pos = f32::NAN;
    let mut point = first;
    loop {
        min = min.min(points.x[point]);
        max = max.max(points.x[point]);
        let y = points.y[point];
        if points.on[point] && (pos.is_nan() || f32::from(dir) * (y - pos) > 0.0) {
            pos = y;
        }
        if point == last {
            break;
        }
        point = next(point, contour);
    }
    Segment {
        contour: contour_index as u32,
        first: first as u32,
        last: last as u32,
        pos,
        min,
        max,
        dir,
        round: !points.on[first] && !points.on[last],
        tip: false,
        best: NONE,
        link: NONE,
        serif: NONE,
        edge: NONE,
    }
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

/// Into `order`, the indices `0..` of `positions` in order of position by
/// [`f32::total_cmp`], equal ones in index order, as a stable sort orders
/// them: each sorted as one key, the position's above the index, in
/// `keys`. O(n log n) for n positions.
fn by_position(positions: impl Iterator<Item = f32>, keys: &mut Vec<u64>, order: &mut Vec<u32>) {
    keys.clear();
    keys.extend(
        positions
            .enumerate()
            .map(|(index, pos)| (u64::from(total_key(pos)) << 32) | index as u64),
    );
    keys.sort_unstable();
    order.clear();
    order.extend(keys.iter().map(|&key| key as u32));
}

/// What the link search reads of a segment.
#[derive(Clone, Copy, Debug)]
struct Span {
    pos: f32,
    min: f32,
    max: f32,
    dir: i8,
}

/// Links each segment to its best opposite one across ink, then forms
/// stems and serifs. O(s log s), each search examining at most 32
/// candidates.
fn link(scratch: &mut Scratch, units_per_em: f32, level: f32) {
    let Scratch {
        segments,
        order,
        keys,
        spans,
        ..
    } = scratch;
    by_position(segments.iter().map(|segment| segment.pos), keys, order);
    spans.clear();
    spans.extend(order.iter().map(|&index| {
        let segment = &segments[index as usize];
        Span {
            pos: segment.pos,
            min: segment.min,
            max: segment.max,
            dir: segment.dir,
        }
    }));
    let (least, penalty) = link_constants(units_per_em);
    let least = least.max(f32::MIN_POSITIVE);
    for (at, a) in spans.iter().enumerate() {
        // The best score and its segment, and the candidates examined;
        // each candidate's look says whether to look further.
        let mut best = (f32::MAX, NONE);
        let mut examined = 0;
        let mut consider = |k: usize, best: &mut (f32, u32)| {
            let b = &spans[k];
            let distance = (b.pos - a.pos).abs();
            if distance >= best.0 || examined == LINK_CANDIDATES {
                return false;
            }
            examined += 1;
            // Ink lies between a segment and its partner, so they differ
            // in position: a segment level with an opposite one meets it
            // across a closed counter.
            if b.dir == a.dir || distance < level {
                return true;
            }
            let overlap = a.max.min(b.max) - a.min.max(b.min);
            if overlap >= least {
                let score = distance + penalty / overlap;
                if score < best.0 {
                    *best = (score, order[k]);
                }
            }
            true
        };
        // Ink above a segment running −1, so its partner lies above.
        if a.dir < 0 {
            for k in at + 1..spans.len() {
                if !consider(k, &mut best) {
                    break;
                }
            }
        } else {
            for k in (0..at).rev() {
                if !consider(k, &mut best) {
                    break;
                }
            }
        }
        segments[order[at] as usize].best = best.1;
    }
    for a in 0..segments.len() {
        let best = segments[a].best;
        if best != NONE && segments[best as usize].best == a as u32 {
            segments[a].link = best;
        }
    }
    for a in 0..segments.len() {
        let best = segments[a].best;
        if segments[a].link == NONE && best != NONE {
            segments[a].serif = segments[best as usize].link;
        }
    }
}

/// Groups the segments into edges, sorted by position in `sorted`, from
/// the link search's order of the segments by position. O(s log s).
fn edges(scratch: &mut Scratch, threshold: f32) {
    let Scratch {
        segments,
        order,
        keys,
        edges,
        sorted,
        longest,
        ..
    } = scratch;
    edges.clear();
    debug_assert_eq!(order.len(), segments.len(), "the link search's order");
    // The segments by direction, then position: the link search's order
    // by position, one direction a segment can take at a time.
    let mut start_pos = f32::NAN;
    for dir in [-1, 0, 1] {
        for &index in order.iter() {
            let segment = segments[index as usize];
            if segment.dir != dir {
                continue;
            }
            let joins = edges.last().is_some_and(|edge: &Edge| {
                edge.dir == segment.dir && segment.pos - start_pos <= threshold
            });
            if !joins {
                start_pos = segment.pos;
                edges.push(Edge {
                    pos: segment.pos,
                    dir: segment.dir,
                    round: true,
                    tip: true,
                    link: NONE,
                    serif: NONE,
                    blue: None,
                    fitted: 0.0,
                    done: false,
                    in_stem: false,
                });
            }
            let edge = edges.last_mut().expect("pushed");
            edge.round &= segment.round;
            edge.tip &= segment.tip;
            // At its outermost segment, away from the ink.
            if f32::from(segment.dir) * (segment.pos - edge.pos) > 0.0 {
                edge.pos = segment.pos;
            }
            segments[index as usize].edge = edges.len() as u32 - 1;
        }
    }
    debug_assert!(segments.iter().all(|segment| segment.edge != NONE));
    // Each edge takes the links of its longest linked segment.
    longest.clear();
    longest.resize(edges.len(), (0.0, 0.0));
    for segment in segments.iter() {
        let edge = segment.edge as usize;
        if segment.link != NONE && segment.length() >= longest[edge].0 {
            longest[edge].0 = segment.length();
            edges[edge].link = segments[segment.link as usize].edge;
        }
        if segment.serif != NONE && segment.length() >= longest[edge].1 {
            longest[edge].1 = segment.length();
            edges[edge].serif = segments[segment.serif as usize].edge;
        }
    }
    for edge in edges.iter_mut() {
        if edge.link != NONE {
            edge.serif = NONE;
        }
    }
    by_position(edges.iter().map(|edge| edge.pos), keys, sorted);
}

/// The fitted pixel of the zone of `style` that aligns `edge`, if any.
/// O(z).
fn blue(edge: &Edge, style: &ScaledStyle, reach: f32) -> Option<f32> {
    let mut best: Option<(f32, f32)> = None;
    for zone in &style.zones {
        if zone.top != (edge.dir > 0) {
            continue;
        }
        // Along the zone's outward direction: up for a top zone.
        let sign = if zone.top { 1.0 } else { -1.0 };
        let pos = sign * edge.pos;
        let (reference, overshoot) = (sign * zone.reference, sign * zone.overshoot);
        let holds = if edge.round {
            // A zone measured from round extrema alone holds round edges
            // on both sides of it.
            let below = if overshoot == reference { reach } else { 0.0 };
            reference - below <= pos && pos <= overshoot + reach
        } else {
            reference - reach <= pos && pos <= overshoot.max(reference + reach)
        };
        if !holds {
            continue;
        }
        let distance = (pos - reference).abs();
        if best.is_none_or(|(d, _)| distance < d) {
            let target = if edge.round && pos - reference > overshoot - pos {
                zone.fitted_overshoot
            } else {
                zone.fitted_reference
            };
            best = Some((distance, target));
        }
    }
    best.map(|(_, target)| target)
}

/// Fits `points`, a glyph in font units of a face of `units_per_em`, at
/// `scale` pixels per font unit against `style`'s zones and standard stem
/// height, pushing the stems it places onto `stems`, and returns how many
/// segments the outline has. O(p log p).
pub fn fit(
    points: &mut Points,
    units_per_em: f32,
    style: &ScaledStyle,
    scale: f32,
    scratch: &mut Scratch,
    stems: &mut Vec<[f32; 2]>,
) -> u64 {
    let reach = units_per_em / 40.0;
    let zoned = |y: f32| {
        style.zones.iter().any(|zone| {
            let low = zone.reference.min(zone.overshoot) - reach;
            let high = zone.reference.max(zone.overshoot) + reach;
            (low..=high).contains(&y)
        })
    };
    analyse(points, units_per_em, LEVEL_PIXELS / scale, &zoned, scratch);
    let standard = style.standard;
    let threshold = (0.25 / scale).min(standard.map_or(f32::MAX, |s| s / scale / 4.0));
    edges(scratch, threshold);
    for edge in &mut scratch.edges {
        edge.blue = blue(edge, style, reach);
        edge.tip &= edge.blue.is_none();
        edge.fitted = edge.pos * scale;
    }
    fit_edges(scratch, standard, scale, stems);
    align(points, scratch, scale);
    scratch.segments.len() as u64
}

/// Places every edge in pixels, in the order of the module's step 5.
/// O(e).
fn fit_edges(scratch: &mut Scratch, standard: Option<f32>, scale: f32, stems: &mut Vec<[f32; 2]>) {
    let Scratch {
        edges,
        sorted,
        below,
        placed,
        ..
    } = scratch;
    for edge in edges.iter_mut().filter(|edge| !edge.tip) {
        let original = edge.pos * scale;
        if on_grid(original) {
            // Already on the grid, as a fitted outline's edges are.
            edge.fitted = round(original);
            edge.done = true;
        } else if let Some(target) = edge.blue {
            edge.fitted = within_a_pixel(target, original);
            edge.done = true;
        }
    }
    let width = |a: &Edge, b: &Edge| stem_width((a.pos - b.pos).abs() * scale, standard);
    // The stems placed, as their lower and upper edges.
    placed.clear();
    // Stems with one edge placed.
    for &index in sorted.iter() {
        let e = edges[index as usize];
        let other = e.link as usize;
        if !e.done || e.link == NONE || edges[other].done {
            continue;
        }
        let o = edges[other];
        let up = o.pos > e.pos;
        let (low, high) = if up {
            (index as usize, other)
        } else {
            (other, index as usize)
        };
        match place_from(e.fitted, o.pos * scale, width(&e, &o), up) {
            Some(fitted) => edges[other].fitted = fitted,
            // A blue edge that moved toward its stem's other edge by more
            // than the stem's width gives up its zone.
            None if e.blue.is_some() => {
                let (a, b) = (edges[low].pos * scale, edges[high].pos * scale);
                (edges[low].fitted, edges[high].fitted) = place_stem(a, b, width(&e, &o));
            }
            None => continue,
        }
        edges[other].done = true;
        edges[low].in_stem = true;
        edges[high].in_stem = true;
        placed.push((low, high));
    }
    // Free stems.
    for &index in sorted.iter() {
        let e = edges[index as usize];
        let other = e.link as usize;
        if e.done || e.link == NONE || edges[other].done {
            continue;
        }
        let o = edges[other];
        let (low, high) = if e.pos <= o.pos { (e, o) } else { (o, e) };
        let (fitted_low, fitted_high) =
            place_stem(low.pos * scale, high.pos * scale, width(&e, &o));
        let (low_index, high_index) = if e.pos <= o.pos {
            (index as usize, other)
        } else {
            (other, index as usize)
        };
        edges[low_index].fitted = fitted_low;
        edges[high_index].fitted = fitted_high;
        edges[low_index].done = true;
        edges[high_index].done = true;
        edges[low_index].in_stem = true;
        edges[high_index].in_stem = true;
        placed.push((low_index, high_index));
    }
    // Serifs, then single edges.
    for &index in sorted.iter() {
        let e = edges[index as usize];
        if e.done || e.serif == NONE || !edges[e.serif as usize].done {
            continue;
        }
        let master = edges[e.serif as usize];
        let original = e.pos * scale;
        let fitted = master.fitted + round(original - master.pos * scale);
        edges[index as usize].fitted = if (fitted - original).abs() <= 1.0 {
            fitted
        } else {
            round(original)
        };
        edges[index as usize].done = true;
    }
    // A single edge takes its proportion between the placed edges below
    // and above it, rounded, within a pixel of where it was and between
    // them.
    below.clear();
    below.resize(sorted.len(), NONE);
    let mut last = NONE;
    for (at, &index) in sorted.iter().enumerate() {
        below[at] = last;
        if edges[index as usize].done {
            last = index;
        }
    }
    let mut above = NONE;
    for (at, &index) in sorted.iter().enumerate().rev() {
        let index = index as usize;
        if edges[index].done {
            above = index as u32;
            continue;
        }
        if edges[index].tip {
            continue;
        }
        let original = edges[index].pos * scale;
        let neighbour = |other: u32| {
            let edge = edges.get(other as usize)?;
            Some((edge.pos * scale, edge.fitted))
        };
        let (low, high) = (neighbour(below[at]), neighbour(above));
        let target = match (low, high) {
            (Some((a, fa)), Some((b, fb))) if b > a => fa + (original - a) * (fb - fa) / (b - a),
            (Some((a, fa)), _) => original + fa - a,
            (None, Some((b, fb))) => original + fb - b,
            (None, None) => original,
        };
        let mut fitted = round(target);
        if (fitted - original).abs() > 1.0 {
            fitted += if fitted > original { -1.0 } else { 1.0 };
        }
        if let Some((_, fa)) = low {
            fitted = fitted.max(fa);
        }
        if let Some((_, fb)) = high {
            fitted = fitted.min(fb);
        }
        edges[index].fitted = fitted;
    }
    for edge in edges.iter_mut() {
        edge.done = true;
    }
    // A stem whose edges were placed apart, on the grid or in zones, gets
    // a pixel at least: its edge outside a zone moves from the other, or
    // else both are placed as a free stem.
    for &index in sorted.iter() {
        let e = edges[index as usize];
        let other = e.link as usize;
        if e.link == NONE || e.in_stem || edges[other].in_stem {
            continue;
        }
        let o = edges[other];
        let (low, high) = if e.pos <= o.pos {
            (index as usize, other)
        } else {
            (other, index as usize)
        };
        let (lo, hi) = (edges[low], edges[high]);
        if hi.fitted - lo.fitted < 1.0 {
            let w = width(&lo, &hi);
            let (a, b) = (lo.pos * scale, hi.pos * scale);
            let from_high = || Some((place_from(hi.fitted, a, w, false)?, hi.fitted));
            let from_low = || Some((lo.fitted, place_from(lo.fitted, b, w, true)?));
            let refit = match (lo.blue, hi.blue) {
                (_, Some(_)) => from_high().or_else(from_low),
                (Some(_), None) => from_low(),
                (None, None) => None,
            };
            (edges[low].fitted, edges[high].fitted) = refit.unwrap_or_else(|| place_stem(a, b, w));
        }
        edges[low].in_stem = true;
        edges[high].in_stem = true;
        placed.push((low, high));
    }
    for &(low, high) in placed.iter() {
        stems.push([edges[low].fitted / scale, edges[high].fitted / scale]);
    }
}

/// Moves the points with the fitted edges, as the module's step 6 says.
/// O(p log e).
fn align(points: &mut Points, scratch: &mut Scratch, scale: f32) {
    let Scratch {
        segments,
        edges,
        sorted,
        original,
        touched,
        map,
        ..
    } = scratch;
    original.clear();
    original.extend_from_slice(&points.y);
    touched.clear();
    touched.resize(points.len(), false);
    for segment in segments.iter() {
        // Each segment moves with its edge, keeping its place in it.
        let edge = &edges[segment.edge as usize];
        if edge.tip {
            continue;
        }
        let shift = edge.fitted / scale - edge.pos;
        let contour = &points.contours[segment.contour as usize];
        let mut point = segment.first as usize;
        loop {
            if !touched[point] {
                points.y[point] = original[point] + shift;
                touched[point] = true;
            }
            if point == segment.last as usize {
                break;
            }
            point = next(point, contour);
        }
    }
    // Strong points move by a map that keeps their order: each edge's
    // fitted position no lower than the one's below.
    map.clear();
    for &index in sorted.iter() {
        let edge = &edges[index as usize];
        if edge.tip {
            continue;
        }
        match map.last() {
            Some(&(pos, _)) if pos >= edge.pos => {}
            Some(&(_, fitted)) => map.push((edge.pos, (edge.fitted / scale).max(fitted))),
            None => map.push((edge.pos, edge.fitted / scale)),
        }
    }
    // Strong points, then weak points, contour by contour, each read in
    // the contour's own slices.
    let Points { x, y, on, .. } = points;
    for contour in &points.contours {
        let (x, on) = (&x[contour.clone()], &on[contour.clone()]);
        let (original, fitted) = (&original[contour.clone()], &mut y[contour.clone()]);
        let touched = &mut touched[contour.clone()];
        for point in 0..x.len() {
            if !touched[point] && !weak((x, original, on), point) {
                fitted[point] = super::hinted::map(map, original[point]);
                touched[point] = true;
            }
        }
        let n = x.len();
        let next = |point: usize| if point + 1 < n { point + 1 } else { 0 };
        let Some(first) = touched.iter().position(|&touched| touched) else {
            continue;
        };
        let mut from = first;
        loop {
            let mut to = next(from);
            while !touched[to] {
                to = next(to);
            }
            let between = interpolation(original, fitted, from, to);
            let mut point = next(from);
            while point != to {
                fitted[point] = between(original[point]);
                point = next(point);
            }
            if to == first {
                break;
            }
            from = to;
        }
    }
}

/// Whether `point` of a contour of `x`, `y`, and `on` is weak: a control
/// point, or an on-curve point where the contour runs on smoothly. O(1).
fn weak((x, y, on): (&[f32], &[f32], &[bool]), point: usize) -> bool {
    if !on[point] {
        return true;
    }
    let n = x.len();
    let a = if point == 0 { n - 1 } else { point - 1 };
    let b = if point + 1 < n { point + 1 } else { 0 };
    let (ix, iy) = (x[point] - x[a], y[point] - y[a]);
    let (ox, oy) = (x[b] - x[point], y[b] - y[point]);
    let dot = ix * ox + iy * oy;
    let cross = ix * oy - iy * ox;
    dot > 0.0 && cross.abs() * FLAT_SLOPE <= dot
}

/// The fitted y of a point between the moved points `a` and `b`, by its
/// original y: in the same proportion when it lies between theirs, else
/// moved as the nearer one; `original` holds the y coordinates before
/// fitting and `fitted` after. O(1).
fn interpolation(
    original: &[f32],
    fitted: &[f32],
    a: usize,
    b: usize,
) -> impl Fn(f32) -> f32 + use<> {
    let (low, high) = if original[a] <= original[b] {
        (a, b)
    } else {
        (b, a)
    };
    let (y0, y1) = (original[low], original[high]);
    let (f0, f1) = (fitted[low], fitted[high]);
    move |y| {
        if y <= y0 || y1 == y0 {
            y + f0 - y0
        } else if y >= y1 {
            y + f1 - y1
        } else {
            f0 + (y - y0) * (f1 - f0) / (y1 - y0)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tips `segments` takes from the closed contour `xy`, all points
    /// on the curve: each tip's first point and direction. O(p log p) for
    /// p points.
    fn tips(xy: &[(f32, f32)]) -> Vec<(u32, i8)> {
        let points = Points {
            x: xy.iter().map(|p| p.0).collect(),
            y: xy.iter().map(|p| p.1).collect(),
            on: vec![true; xy.len()],
            command: (0..xy.len() as u32).collect(),
            contours: std::iter::once(0..xy.len()).collect(),
        };
        let mut scratch = Scratch::default();
        segments(&points, 0.0, &|_| false, &mut scratch);
        scratch
            .segments
            .iter()
            .filter(|segment| segment.tip)
            .map(|segment| (segment.first, segment.dir))
            .collect()
    }

    #[test]
    fn takes_a_tip_only_where_the_contour_turns_back_along_x() {
        // A pointed top whose neighbours lie left and right of it is a tip.
        assert_eq!(tips(&[(0.0, 0.0), (50.0, 1000.0), (100.0, 0.0)]).len(), 1);
        // A needle whose top's neighbours share an x turns back with no way
        // along x, so it takes no tip, for either sign of the zero.
        assert!(tips(&[(50.0, 0.0), (50.0, 1000.0), (50.0, 500.0)]).is_empty());
        assert!(tips(&[(-0.0, 0.0), (0.0, 1000.0), (0.0, 500.0)]).is_empty());
    }

    #[test]
    fn orders_positions_as_a_stable_sort_by_total_order() {
        let positions = [
            f32::NAN,
            1.0,
            -0.0,
            f32::NEG_INFINITY,
            0.0,
            -f32::NAN,
            1.0,
            -1.0,
            f32::INFINITY,
            0.0,
            -0.0,
            f32::MIN_POSITIVE,
            -1.0,
        ];
        let (mut keys, mut order) = (Vec::new(), Vec::new());
        by_position(positions.iter().copied(), &mut keys, &mut order);
        let mut stable: Vec<u32> = (0..positions.len() as u32).collect();
        stable.sort_by(|&a, &b| positions[a as usize].total_cmp(&positions[b as usize]));
        assert_eq!(order, stable);
    }
}
