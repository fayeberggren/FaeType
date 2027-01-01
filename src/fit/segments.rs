//! The segments of an outline: maximal runs of successive points whose
//! steps run horizontally within arctan(1/12), about 4,8°, one way, at
//! their outermost on-curve point on the side away from the ink. A segment
//! is round when both its end points are control points.
//!
//! Beyond FreeType's published design ([`super::autofit`]), two more kinds
//! of round segment let hand-drawn and pointed shapes align:
//!
//! - A curve whose y extremum lies inside it, more than 1/64 unit past both
//!   its ends, extends a run of its direction that holds one of its points
//!   when the extremum lies past the run, and otherwise, unless a run holds
//!   one of its control points, is a segment of its own at the extremum.
//!   One lying less than a given height past its farther end counts only at
//!   the glyph's top or bottom or within reach of a blue zone.
//! - An on-curve point at the glyph's top or bottom where the contour turns
//!   back, a pointed tip, is a segment too, placed only when a blue zone
//!   aligns it.
//!
//! A segment's direction says on which side the ink lies, from the
//! outline's orientation, so TrueType's clockwise and PostScript's
//! anticlockwise outer contours read alike.

use std::ops::Range;

use super::points::{DEPTH, Extremum, Point, Points, next, previous};

/// The place of nothing, past every segment, edge, or point.
pub const NONE: u32 = u32::MAX;
/// Sentinel indicating a segment is not backed by an out-of-line [`CurveBind`].
pub const NO_CURVE: u16 = u16::MAX;
/// A step runs horizontally when its rise is at most 1/12 of its run.
pub const FLAT_SLOPE: f32 = 12.0;
/// How far, in font units, a curve's extremum must lie past a run for the
/// run to take the curve in, past the rounding of an extremum at the
/// curve's end.
const BEYOND: f32 = 0.05;

/// Out-of-line curve binding for a segment created from an interior Bézier
/// extremum, recording which points belong locally to the extremum so wide
/// S-curves and opposite-winding holes never hijack distant endpoints.
#[derive(Clone, Copy, Debug)]
pub struct CurveBind {
    pub seg: u32,
    pub pts: [u32; 4],
    pub count: u8,
    pub claimed: u8,
    pub t: f32,
}

/// Points in a row at one height.
#[derive(Clone, Copy, Debug)]
pub struct Segment {
    contour: u32,
    first: u32,
    last: u32,
    /// Its extent along x, and that of its on-curve points along y, the
    /// lowest above the highest without any.
    pub min: f32,
    pub max: f32,
    low: f32,
    high: f32,
    /// Whether its contour runs rightward there.
    right: bool,
    /// Its y in font units.
    pub pos: f32,
    /// Whether the ink lies below it, the top of a feature, or above.
    pub top: bool,
    pub round: bool,
    /// A pointed tip, which aligns only to a blue zone.
    pub tip: bool,
    /// Its best opposite segment, and for a bottom one that one's score.
    pub best: u32,
    pub score: f32,
    pub edge: u32,
    /// Index into `Scratch::curves`, or [`NO_CURVE`].
    pub curve: u16,
}

#[derive(Debug, Default)]
pub struct Scratch {
    /// The segments found, runs contour by contour before curves and tips.
    pub all: Vec<Segment>,
    /// Out-of-line curve bindings for curve-extremum segments.
    pub curves: Vec<CurveBind>,
    /// Whether any curve-extremum segment in `curves` left an endpoint
    /// unclaimed (so Pass 3 Bernstein compensation needs to run).
    pub has_partial_curve: bool,
    extrema: Vec<Extremum>,
    /// The points that may be tips, with their contours' indices.
    tips: Vec<(u32, u32)>,
    /// The last run holding each point, with the curves that it took in,
    /// where the outline has extrema.
    member: Vec<u32>,
}

impl Scratch {
    /// Finds the segments of `points`, not linked yet: curves whose
    /// extremum lies less than `shallow` font units past their ends count
    /// only at the glyph's top or bottom or where `zoned` holds for the
    /// extremum's y; curve endpoints within `threshold` of the extremum are
    /// claimed locally when their adjacent control point is claimed. `false`,
    /// with no segment, when a coordinate is not finite. O(p) for p points,
    /// and `zoned` once an extremum at most.
    pub fn find(
        &mut self,
        points: &Points,
        shallow: f32,
        threshold: f32,
        zoned: impl Fn(f32) -> bool,
    ) -> bool {
        let Scratch {
            all: segments,
            curves,
            has_partial_curve,
            extrema,
            tips,
            member,
        } = self;
        segments.clear();
        curves.clear();
        *has_partial_curve = false;
        extrema.clear();
        tips.clear();
        let mut area = 0.0;
        for (index, contour) in (0..).zip(&points.contours) {
            area = runs(points, (index, contour), area, segments, tips);
        }
        if !area.is_finite() {
            segments.clear();
            return false;
        }
        // TrueType's outer contours run clockwise, so their tops run right;
        // PostScript's run the other way.
        let clockwise = area <= 0.0;
        for run in &mut *segments {
            let control = |point: u32| !points.all[point as usize].on;
            run.top = run.right == clockwise;
            run.pos = if run.top { run.high } else { run.low };
            run.round = control(run.first) && control(run.last);
        }
        points.extrema(|extremum| extrema.push(extremum));
        let (low, high) = points.y_bounds(extrema).unwrap_or((0.0, 0.0));
        let extreme = |y: f32| y - low <= DEPTH || high - y <= DEPTH;
        // Each point's segment, which only an extremum asks for.
        member.clear();
        if !extrema.is_empty() {
            member.resize(points.all.len(), NONE);
            for (index, segment) in (0..).zip(&*segments) {
                for part in segment.points(points) {
                    member[part].fill(index);
                }
            }
        }
        for extremum in &*extrema {
            if extremum.depth >= shallow || extreme(extremum.y) || zoned(extremum.y) {
                bend(
                    points,
                    extremum,
                    clockwise,
                    threshold,
                    member,
                    segments,
                    curves,
                    has_partial_curve,
                );
            }
        }
        for &(contour, last) in &*tips {
            if extreme(points.all[last as usize].y) {
                tip(points, (contour, last), clockwise, member, segments);
            }
        }
        for segment in segments
            .iter_mut()
            .filter(|segment| segment.pos.is_infinite())
        {
            // Control points alone, with no extremum between them.
            let points = segment.points(points).map(|part| &points.all[part]);
            let ys = points.iter().copied().flatten().map(|point| point.y);
            let (sum, count) = ys.fold((0.0, 0.0), |(sum, count), y| (sum + y, count + 1.0));
            segment.pos = sum / count;
        }
        true
    }
}

/// The runs of `contour` and its index onto `segments`: maximal runs of
/// steps one way along the x axis, a still step joining the run before it.
/// Its points where it turns back along y between two steps off the axis go
/// onto `tips`, the last of those at one place. Returns `area` with twice
/// its signed area, positive when anticlockwise in y-up coordinates, added.
/// O(n) for its n points.
fn runs(
    points: &Points,
    (index, contour): (u32, &Range<usize>),
    area: f32,
    segments: &mut Vec<Segment>,
    tips: &mut Vec<(u32, u32)>,
) -> f32 {
    let (all, start) = (&points.all[contour.clone()], contour.start as u32);
    let open = segments.len();
    let mut walk = Walk {
        contour: index,
        open,
        area,
        rise: 0.0,
        segments,
        tips,
    };
    for (from, pair) in (start..).zip(all.windows(2)) {
        walk.step((&pair[0], from), (&pair[1], from + 1));
    }
    let end = all.len() - 1;
    walk.step((&all[end], start + end as u32), (&all[0], start));
    let Walk { area, rise, .. } = walk;
    // The contour's end goes on with its start, the last of the points at
    // the place of its first.
    let away = |b: &Point| (b.x, b.y) != (all[0].x, all[0].y);
    let Some(still) = all[1..].iter().position(away) else {
        return area;
    };
    let (lead, b) = (start + still as u32, &all[still + 1]);
    let (dx, dy) = (b.x - all[0].x, b.y - all[0].y);
    if rise * dy < 0.0 && dy.abs() * FLAT_SLOPE > dx.abs() {
        tips.push((index, lead));
    }
    let Some(last) = segments[open..].last_mut() else {
        return area;
    };
    if last.last == start {
        for (at, point) in (start..=lead).zip(all) {
            last.add(point, at);
        }
    }
    // The first run comes last when it runs the way the last one does, and
    // the two are one when they meet.
    let (first, last) = (segments[open], segments[segments.len() - 1]);
    if first.first == lead && first.right == last.right {
        segments.remove(open);
        match segments[open..].last_mut() {
            Some(last) if last.last == lead => {
                last.last = first.last;
                (last.min, last.max) = (last.min.min(first.min), last.max.max(first.max));
                (last.low, last.high) = (last.low.min(first.low), last.high.max(first.high));
            }
            _ => segments.push(first),
        }
    }
    area
}

/// A walk along the points of contour `contour`, whose runs go onto
/// `segments` from `open` on.
struct Walk<'a> {
    contour: u32,
    open: usize,
    area: f32,
    /// The rise of the last step that did not stand still, 0 along the x
    /// axis.
    rise: f32,
    segments: &'a mut Vec<Segment>,
    tips: &'a mut Vec<(u32, u32)>,
}

impl Walk<'_> {
    /// Steps from point `a` to `b`, each with its index. O(1).
    #[inline(always)]
    fn step(&mut self, (a, from): (&Point, u32), (b, to): (&Point, u32)) {
        self.area += a.x * b.y - b.x * a.y;
        let (dx, dy) = (b.x - a.x, b.y - a.y);
        if dy.abs() * FLAT_SLOPE > dx.abs() {
            if self.rise * dy < 0.0 {
                self.tips.push((self.contour, from));
            }
            self.rise = dy;
            return;
        }
        let (still, right) = (dx == 0.0, dx > 0.0);
        if !still {
            self.rise = 0.0;
        }
        match self.segments[self.open..].last_mut() {
            Some(run) if run.last == from && (still || run.right == right) => run.add(b, to),
            _ if still => {}
            _ => {
                let mut run = Segment::new(self.contour, from, right);
                run.add(a, from);
                run.add(b, to);
                self.segments.push(run);
            }
        }
    }
}

/// Takes in the curve with `extremum` inside using pure geometric pull
/// direction (`y_ext > p0.y`), independent of contour winding so inner holes
/// never flip which control point(s) are claimed. Claims only controls
/// pulling toward the extremum and endpoints within `threshold` of `y_ext`
/// whose adjacent control is claimed, storing the local binding out-of-line
/// in `curves`. O(1).
#[allow(clippy::too_many_arguments)]
#[cold]
fn bend(
    points: &Points,
    extremum: &Extremum,
    clockwise: bool,
    threshold: f32,
    member: &mut [u32],
    segments: &mut Vec<Segment>,
    curves: &mut Vec<CurveBind>,
    has_partial_curve: &mut bool,
) {
    let cnt = usize::from(extremum.count);
    let top = extremum.right == clockwise;
    let pull_sign = if extremum.y > points.all[extremum.pts[0] as usize].y {
        1.0
    } else {
        -1.0
    };
    let mut claimed = 0u8;
    for k in 1..cnt - 1 {
        if pull_sign * (points.all[extremum.pts[k] as usize].y - extremum.y) >= -1e-4 {
            claimed |= 1 << k;
        }
    }
    if claimed == 0 {
        let best_k = (1..cnt - 1)
            .max_by(|&a, &b| {
                (pull_sign * points.all[extremum.pts[a] as usize].y)
                    .total_cmp(&(pull_sign * points.all[extremum.pts[b] as usize].y))
            })
            .unwrap();
        claimed |= 1 << best_k;
    }
    if (claimed & 2) != 0
        && (points.all[extremum.pts[0] as usize].y - extremum.y).abs() <= threshold
    {
        claimed |= 1;
    }
    if (claimed & (1 << (cnt - 2))) != 0
        && (points.all[extremum.pts[cnt - 1] as usize].y - extremum.y).abs() <= threshold
    {
        claimed |= 1 << (cnt - 1);
    }
    let by_control = (1..cnt - 1)
        .filter(|&k| (claimed & (1 << k)) != 0)
        .find_map(|k| Some(member[extremum.pts[k] as usize]).filter(|&m| m != NONE));
    let holder = by_control.or_else(|| {
        [0, cnt - 1]
            .into_iter()
            .filter(|&k| (claimed & (1 << k)) != 0)
            .find_map(|k| Some(member[extremum.pts[k] as usize]).filter(|&m| m != NONE))
    });
    if let Some(index) = holder {
        let run = &mut segments[index as usize];
        let past = if top {
            extremum.y - run.pos
        } else {
            run.pos - extremum.y
        };
        if run.curve == NO_CURVE && run.top == top && past > BEYOND {
            if claimed == (1u8 << cnt) - 1 {
                run.pos = extremum.y;
                for &pt in &extremum.pts[..cnt] {
                    let p = pt as usize;
                    member[p] = index;
                    (run.min, run.max) =
                        (run.min.min(points.all[p].x), run.max.max(points.all[p].x));
                }
                return;
            }
            if by_control.is_some() {
                run.pos = extremum.y;
                return;
            }
        }
        if by_control.is_some() {
            return;
        }
    }
    let Ok(cslot) = u16::try_from(curves.len()) else {
        return;
    };
    if cslot == NO_CURVE {
        return;
    }
    let seg_i = segments.len() as u32;
    let (mut min, mut max) = (extremum.x, extremum.x);
    for (k, &pt) in extremum.pts[..cnt].iter().enumerate() {
        if (claimed & (1 << k)) != 0 {
            let p = pt as usize;
            if member[p] == NONE {
                member[p] = seg_i;
            }
            (min, max) = (min.min(points.all[p].x), max.max(points.all[p].x));
        }
    }
    if claimed != (1u8 << cnt) - 1 {
        *has_partial_curve = true;
    }
    curves.push(CurveBind {
        seg: seg_i,
        pts: extremum.pts,
        count: extremum.count,
        claimed,
        t: extremum.t,
    });
    segments.push(Segment {
        contour: extremum.contour,
        first: extremum.pts[0],
        last: extremum.pts[cnt - 1],
        min,
        max,
        low: extremum.y,
        high: extremum.y,
        right: extremum.right,
        pos: extremum.y,
        top,
        round: true,
        tip: false,
        best: NONE,
        score: f32::MAX,
        edge: NONE,
        curve: cslot,
    });
}

/// Pushes onto `segments` the tip at point `last` of contour `index` and
/// those before it that coincide with it, if one of them is on the curve,
/// none is in a segment, as `member` tells of those not runs, and the
/// contour turns back there along the y axis but not along x. O(the points
/// that coincide).
fn tip(
    points: &Points,
    (index, last): (u32, u32),
    clockwise: bool,
    member: &[u32],
    segments: &mut Vec<Segment>,
) {
    let contour = &points.contours[index as usize];
    let (all, Point { x, y, .. }) = (&points.all, points.all[last as usize]);
    let (mut at, mut on, mut free) = (last as usize, false, true);
    let before = loop {
        let point = &all[at];
        if (point.x, point.y) != (x, y) {
            break point;
        }
        on |= point.on;
        free &= member.get(at).is_none_or(|&held| held == NONE);
        at = previous(at, contour);
        if at == last as usize {
            break point;
        }
    };
    let after = &all[next(last as usize, contour)];
    if on && free && before.x != after.x {
        let right = after.x > before.x;
        let mut own = Segment::new(index, next(at, contour) as u32, right);
        own.add(&all[last as usize], last);
        segments.push(Segment {
            pos: y,
            top: right == clockwise,
            round: true,
            tip: true,
            ..own
        });
    }
}

impl Segment {
    /// A segment of contour `contour` from point `first` on, which runs
    /// rightward if `right`, without points yet. O(1).
    fn new(contour: u32, first: u32, right: bool) -> Segment {
        Segment {
            contour,
            first,
            last: first,
            min: f32::INFINITY,
            max: f32::NEG_INFINITY,
            low: f32::INFINITY,
            high: f32::NEG_INFINITY,
            right,
            pos: 0.0,
            top: false,
            round: false,
            tip: false,
            best: NONE,
            score: f32::MAX,
            edge: NONE,
            curve: NO_CURVE,
        }
    }

    /// Takes in `point`, the contour's next, whose index is `at`. O(1).
    #[inline(always)]
    fn add(&mut self, point: &Point, at: u32) {
        let least = |a: f32, b: f32| if a < b { a } else { b };
        let most = |a: f32, b: f32| if a > b { a } else { b };
        self.last = at;
        (self.min, self.max) = (least(point.x, self.min), most(point.x, self.max));
        if point.on {
            (self.low, self.high) = (least(point.y, self.low), most(point.y, self.high));
        }
    }

    /// The indices of its points, in the order drawn, in two parts as it
    /// may pass the contour's end. O(1).
    pub fn points(&self, points: &Points) -> [Range<usize>; 2] {
        let (first, last) = (self.first as usize, self.last as usize);
        if first <= last {
            return [first..last + 1, 0..0];
        }
        let contour = &points.contours[self.contour as usize];
        [first..contour.end, contour.start..last + 1]
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::outline::Command;
    use super::*;

    /// The segments of the outline `commands` draw, where every extremum
    /// counts. O(p) for p points.
    fn find(commands: &[Command]) -> (Points, Vec<Segment>) {
        let (mut points, mut scratch) = (Points::default(), Scratch::default());
        points.load(commands);
        assert!(scratch.find(&points, 0.0, 0.0, |_| false));
        (points, scratch.all)
    }

    /// The closed contour of the points `xy`, all on the curve.
    fn polygon(xy: &[[f32; 2]]) -> Vec<Command> {
        let mut commands = vec![Command::Move(xy[0])];
        commands.extend(xy[1..].iter().map(|&p| Command::Line(p)));
        commands.push(Command::Close);
        commands
    }

    #[test]
    fn takes_a_tip_only_where_the_contour_turns_back_along_x() {
        let tips = |xy: &[[f32; 2]]| {
            let (_, segments) = find(&polygon(xy));
            segments.iter().filter(|segment| segment.tip).count()
        };
        // A pointed top whose neighbours lie left and right of it is a tip.
        assert_eq!(tips(&[[0.0, 0.0], [50.0, 1000.0], [100.0, 0.0]]), 1);
        // A needle whose top's neighbours share an x turns back with no way
        // along x, so it takes no tip, for either sign of the zero.
        assert_eq!(tips(&[[50.0, 0.0], [50.0, 1000.0], [50.0, 500.0]]), 0);
        assert_eq!(tips(&[[-0.0, 0.0], [0.0, 1000.0], [0.0, 500.0]]), 0);
    }

    #[test]
    fn joins_a_run_across_the_first_point_of_its_contour() {
        // A clockwise square whose first point lies within its top, or at
        // either end of it.
        let square = [
            [50.0, 100.0],
            [100.0, 100.0],
            [100.0, 0.0],
            [0.0, 0.0],
            [0.0, 100.0],
        ];
        for turn in 0..square.len() {
            let mut turned = square;
            turned.rotate_left(turn);
            let (points, segments) = find(&polygon(&turned));
            let mut found: Vec<_> = segments
                .iter()
                .map(|segment| (segment.top, segment.pos, segment.min, segment.max))
                .collect();
            found.sort_by_key(|segment| segment.0);
            let expected = [(false, 0.0, 0.0, 100.0), (true, 100.0, 0.0, 100.0)];
            assert_eq!(found, expected, "from point {turn}");
            // The top holds its three points, whichever comes first.
            let top = segments.iter().find(|segment| segment.top).unwrap();
            let held = top.points(&points).into_iter().flatten().count();
            assert_eq!(held, 3, "from point {turn}");
        }
    }
}
