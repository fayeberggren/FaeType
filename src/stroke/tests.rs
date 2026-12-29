//! Tests of the stroker, most against the stroke as it is defined ([`swept`]).

mod swept;

use super::*;
use crate::outline::{IDENTITY, Transform};
use crate::raster::edges::{Drawer, Shape as Drawn};
use crate::raster::{FillRule, Raster};
use crate::simd::Kernel;
use crate::test_memory::peak_while;
use std::collections::HashMap;
use std::f64::consts::PI;
use swept::swept;

type V = [f64; 2];

/// Polygons whose nonzero winding is a shape.
type Shape = Vec<Vec<V>>;

fn add(a: V, b: V) -> V {
    [a[0] + b[0], a[1] + b[1]]
}

fn sub(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1]]
}

fn scale(a: V, s: f64) -> V {
    a.map(|v| v * s)
}

/// `v` turned a quarter turn to the left.
fn normal(v: V) -> V {
    [-v[1], v[0]]
}

/// The unit vector along `v`, which is not zero.
fn unit(v: V) -> V {
    scale(v, 1.0 / v[0].hypot(v[1]))
}

/// How far the sides of a stroke may lie from where they should, and how far
/// what a pen sweeps that is wider than a curve is tight.
const SIDES: f64 = 1.25 * TOLERANCE;
const SWEPT: f64 = 4.0 * TOLERANCE;

/// A width-2 style.
fn style(cap: Cap, join: Join) -> StrokeStyle {
    StrokeStyle {
        width: 2.0,
        cap,
        join,
        ..StrokeStyle::default()
    }
}

fn dashed(dashes: &[f32], offset: f32) -> StrokeStyle {
    StrokeStyle {
        dashes: dashes.to_vec(),
        dash_offset: offset,
        ..style(Cap::Butt, Join::Miter)
    }
}

/// The open polyline through `points`. O(n).
fn polyline(points: &[[f32; 2]]) -> Vec<Command> {
    let mut path = vec![Command::Move(points[0])];
    path.extend(points[1..].iter().map(|&p| Command::Line(p)));
    path
}

fn square() -> Vec<Command> {
    let mut path = polyline(&[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]);
    path.push(Command::Close);
    path
}

/// A left turn at (10, 0), y up.
fn corner() -> Vec<Command> {
    polyline(&[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]])
}

/// The curves of a stroke's outline, whose pixels are the output's units, and the
/// work that it took. O(as for [`stroke`]).
fn traced(path: &[Command], style: &StrokeStyle, transform: &Transform) -> (Trace, u64) {
    traced_in(path, style, transform, &Room::ALL).unwrap()
}

/// The same with no more `room` than that. O(as for [`stroke`]).
fn traced_in(
    path: &[Command],
    style: &StrokeStyle,
    transform: &Transform,
    room: &Room,
) -> Result<(Trace, u64), TooLarge> {
    let (mut trace, transform) = (Trace::default(), transform.map(f64::from));
    let work = stroke(path, style, &transform, [1.0; 2], room, &mut trace)?;
    Ok((trace, work))
}

/// The curves of `trace` that have an extent, and their parts' numbers. O(c).
fn curves(trace: &Trace) -> Vec<([[f32; 2]; 4], u32)> {
    let mut curves = Vec::new();
    for (at, eight) in trace.eights().iter().enumerate() {
        let numbers = trace.parts(at);
        let of = (0..8).map(|lane| (eight.cubic(lane), numbers[lane] as u32));
        curves.extend(of.filter(|(cubic, _)| *cubic != [cubic[0]; 4]));
    }
    curves
}

/// The outline [`stroke`] makes, as polygons nearer than a 4.000th to its
/// curves. O(c + p) for c curves and p points, besides the stroke.
///
/// # Panics
///
/// Unless as many curves end at each point as start there.
fn outline(path: &[Command], style: &StrokeStyle, transform: &Transform) -> Shape {
    let (trace, _) = traced(path, style, transform);
    let key = |p: [f32; 2]| p.map(|v| (v + 0.0).to_bits());
    let curves = curves(&trace);
    let mut starts: HashMap<[u32; 2], Vec<usize>> = HashMap::new();
    for (i, (cubic, number)) in curves.iter().enumerate().rev() {
        assert_ne!(*number, 0);
        starts.entry(key(cubic[0])).or_default().push(i);
    }
    let mut next = |p: [f32; 2]| starts.get_mut(&key(p)).and_then(Vec::pop);
    let mut shape = Shape::new();
    for (cubic, _) in &curves {
        let start = cubic[0];
        // One that starts with the first of those left there.
        let Some(mut i) = next(start) else { continue };
        let mut polygon = Vec::new();
        loop {
            let cubic = curves[i].0;
            let points = cubic.map(|p| p.map(f64::from));
            let bend = |i: usize| {
                let d = sub(
                    sub(points[i], points[i + 1]),
                    sub(points[i + 1], points[i + 2]),
                );
                d[0].hypot(d[1])
            };
            let lines = (0.75 * bend(0).max(bend(1)) * 4096.0)
                .sqrt()
                .ceil()
                .clamp(1.0, 256.0) as u32;
            let at = |k: u32| cubic_at(&points, f64::from(k) / f64::from(lines)).0;
            polygon.extend((0..lines).map(at));
            if key(cubic[3]) == key(start) {
                break;
            }
            i = next(cubic[3])
                .unwrap_or_else(|| panic!("does not close: {path:?} {style:?} {transform:?}"));
        }
        shape.push(polygon);
    }
    assert!(starts.values().all(Vec::is_empty));
    shape
}

/// The coverage of the pixels `area` by the stroke of `path`. O(as for [`stroke`]
/// and [`Drawer::fill`]).
fn drawn(path: &[Command], style: &StrokeStyle, transform: &Transform, area: &Raster) -> Vec<u8> {
    let (mut trace, _) = traced(path, style, transform);
    let mut shape = Drawn::default();
    shape.set(&mut trace, &IDENTITY, FillRule::NonZero, usize::MAX);
    let mut out = vec![0; (area.width * area.height) as usize];
    Drawer::default().fill(
        Kernel::chosen(),
        &shape,
        area,
        &mut out,
        area.width as usize,
    );
    out
}

/// The outline of a stroke whose pixels are the path's units.
fn drawn_as(path: &[Command], style: &StrokeStyle) -> Shape {
    outline(path, style, &IDENTITY)
}

/// The nonzero winding of `contours` around `q`. O(p).
fn winding(contours: &Shape, q: V) -> i32 {
    let mut winding = 0;
    for contour in contours {
        for (i, &a) in contour.iter().enumerate() {
            let b = contour[(i + 1) % contour.len()];
            let side = (b[0] - a[0]) * (q[1] - a[1]) - (q[0] - a[0]) * (b[1] - a[1]);
            if a[1] <= q[1] && q[1] < b[1] && side > 0.0 {
                winding += 1;
            } else if b[1] <= q[1] && q[1] < a[1] && side < 0.0 {
                winding -= 1;
            }
        }
    }
    winding
}

/// The least and greatest coordinates in `shapes`. O(p).
fn bounds<'a>(shapes: impl IntoIterator<Item = &'a Shape>) -> [V; 2] {
    let (mut low, mut high) = ([f64::MAX; 2], [f64::MIN; 2]);
    for p in shapes.into_iter().flatten().flatten() {
        low = [low[0].min(p[0]), low[1].min(p[1])];
        high = [high[0].max(p[0]), high[1].max(p[1])];
    }
    [low, high]
}

/// Which points of a grid `shape` covers. O(as for [`windings`]).
fn covered(shape: &Shape, start: V, step: f64, count: [usize; 2]) -> Vec<bool> {
    let windings = windings(shape, start, step, count);
    windings.into_iter().map(|winding| winding != 0).collect()
}

/// The nonzero winding of `shape` around the points of a grid: rows of
/// `columns`, `step` apart from `start`. O(p r + n) for p points of the
/// shape, r rows, and n points.
fn windings(shape: &Shape, start: V, step: f64, [columns, rows]: [usize; 2]) -> Vec<i32> {
    let mut turns = vec![0; columns * rows];
    let first = |from: f64, at: f64, most: usize| {
        let steps = ((at - from) / step).ceil();
        steps.clamp(0.0, most as f64) as usize
    };
    for polygon in shape {
        for (i, &a) in polygon.iter().enumerate() {
            let b = polygon[(i + 1) % polygon.len()];
            let [from, to] = [a, b].map(|p| first(start[1], p[1], rows));
            for row in from.min(to)..from.max(to) {
                let y = start[1] + step * row as f64;
                let x = a[0] + (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]);
                let column = first(start[0], x, columns);
                if column < columns {
                    turns[row * columns + column] += if from < to { 1 } else { -1 };
                }
            }
        }
    }
    for row in turns.chunks_mut(columns) {
        let mut winding = 0;
        for turn in row {
            winding += *turn;
            *turn = winding;
        }
    }
    turns
}

/// Whether `windings` go one way round. O(n).
fn one_way(windings: &[i32]) -> bool {
    windings.iter().all(|&w| w >= 0) || windings.iter().all(|&w| w <= 0)
}

/// Where `actual` and `expected` differ on a grid of `step` by more than
/// `margin`: a point only one of them covers, and no point of a ring that
/// far around it, or half as far, is the same to that one. O(as for
/// [`covered`]) and O(p) a point where they differ.
fn apart(actual: &Shape, expected: &Shape, step: f64, margin: f64) -> Option<String> {
    let [low, high] = bounds([actual, expected]);
    // Off the round coordinates the shapes' edges lie on.
    let start = low.map(|v| v - 1.0 + 0.0137);
    let [columns, rows] = [0, 1].map(|i| ((high[i] + 1.0 - start[i]) / step) as usize);
    let on = [actual, expected].map(|shape| covered(shape, start, step, [columns, rows]));
    for (i, (&actual, &other)) in on[0].iter().zip(&on[1]).enumerate() {
        let [x, y] = [i % columns, i / columns].map(|k| step * k as f64);
        let q = add(start, [x, y]);
        let near = || {
            (0..32).any(|k| {
                let (sin, cos) = (f64::from(k) * PI / 8.0).sin_cos();
                let far = if k < 16 { margin } else { margin * 0.5 };
                let r = add(q, [far * cos, far * sin]);
                (winding(expected, r) != 0) == actual
            })
        };
        if actual != other && !near() {
            let fault = if actual { "covered" } else { "left out" };
            return Some(format!("{fault} at {q:?}"));
        }
    }
    None
}

/// Checks that the polygons `actual` cover what `expected` do. O(as for
/// [`apart`]).
fn assert_covers(actual: &Shape, expected: &[&[V]]) {
    let expected: Shape = expected.iter().map(|polygon| polygon.to_vec()).collect();
    if let Some(fault) = apart(actual, &expected, 0.1, 1e-4) {
        panic!("{fault}: {actual:?} for {expected:?}");
    }
}

/// Checks that the stroke of `path` lies within [`SWEPT`] of the one by its
/// definition, both ways. O(as for [`apart`]).
fn assert_swept(path: &[Command], style: &StrokeStyle, transform: &Transform) {
    let actual = outline(path, style, transform);
    let expected = swept(path, style, transform);
    if let Some(fault) = apart(&actual, &expected, 0.1, SWEPT) {
        panic!("{fault}: {path:?} {style:?} {transform:?}");
    }
}

/// The area that `shape` covers, by 64 points a unit along each axis:
/// exact for edges along the axes at multiples of a 64th, and else within
/// half a point for each row an edge crosses. O(as for [`covered`]).
fn area(shape: &Shape) -> f64 {
    const STEP: f64 = 1.0 / 64.0;
    let [low, high] = bounds([shape]);
    let start = low.map(|v| v.min(0.0).floor() + STEP * 0.5);
    let count = [0, 1].map(|i| ((high[i].max(0.0) - start[i]) / STEP) as usize + 1);
    let covered = covered(shape, start, STEP, count);
    covered.iter().filter(|&&on| on).count() as f64 * STEP * STEP
}

/// Checks that `shape` covers the area `expected`. O(as for [`area`]).
fn assert_area(shape: &Shape, expected: f64) {
    let area = area(shape);
    assert!(
        (area - expected).abs() <= 1.0 / 64.0,
        "area {area}, expected {expected}"
    );
}

/// The area of a simple polygon. O(n).
fn shoelace(points: &[[f64; 2]]) -> f64 {
    let mut twice = 0.0;
    for (i, a) in points.iter().enumerate() {
        let b = points[(i + 1) % points.len()];
        twice += a[0] * b[1] - b[0] * a[1];
    }
    twice.abs() * 0.5
}

#[test]
fn caps_joins_and_dashes_as_defined() {
    // Every cap and join, whole and dashed, thin, as wide as an icon's, and
    // thicker than the curves are tight, in user space under a shear that
    // mirrors: a line, corners either way and sharp, a reversal, a closed
    // square, curves alone and joined, a hook, a loop back to its start,
    // points, and several subpaths. No two caps touch in one point alone,
    // where any error makes the crevice between them end elsewhere.
    let hook = [
        Command::Move([3.0, 3.0]),
        Command::Quad([14.0, 2.0], [5.0, 5.0]),
        Command::Line([9.0, 9.0]),
        Command::Cubic([20.0, 9.0], [0.0, 14.0], [13.0, 14.0]),
    ];
    let around = [
        Command::Move([2.0, 2.0]),
        Command::Cubic([14.0, -6.0], [14.0, 14.0], [2.0, 2.0]),
        Command::Close,
        Command::Line([1.0, 9.0]),
        Command::Move([12.0, 12.0]),
        Command::Close,
        Command::Move([5.0, 5.0]),
    ];
    let paths = [
        polyline(&[[1.0, 2.0], [11.0, 5.0]]),
        polyline(&[[0.0, 0.0], [9.0, 0.0], [9.0, 7.0], [16.0, 9.0], [9.0, 10.0]]),
        polyline(&[[0.0, 0.0], [10.0, 0.0], [4.0, 0.0]]),
        square(),
        hook.to_vec(),
        around.to_vec(),
    ];
    let shear = [1.3, 0.4, 0.5, -0.8, 3.0, 2.0];
    for path in &paths {
        for (cap, join) in [
            (Cap::Butt, Join::Miter),
            (Cap::Round, Join::Round),
            (Cap::Square, Join::Bevel),
        ] {
            for dashes in [&[][..], &[3.0, 2.6], &[0.0, 1.7, 5.1]] {
                for (width, transform) in [(0.5, IDENTITY), (2.0, shear), (7.0, IDENTITY)] {
                    let style = StrokeStyle {
                        width,
                        dashes: dashes.to_vec(),
                        dash_offset: 1.3,
                        ..style(cap, join)
                    };
                    assert_swept(path, &style, &transform);
                }
            }
        }
    }
}

#[test]
fn covers_a_thick_pen_in_a_tight_hook() {
    // The pen, 8,3 wide, sweeps over the pixel at (34, 13) as it turns.
    let path = [
        Command::Move([36.221_38, 14.796_013]),
        Command::Quad([36.462_105, 15.063_884], [36.014_946, 14.847_39]),
        Command::Line([36.081_898, 14.370_859]),
    ];
    let style = StrokeStyle {
        width: 8.295,
        ..style(Cap::Butt, Join::Bevel)
    };
    assert_swept(&path, &style, &IDENTITY);
    let pixel = Raster {
        x: 34,
        y: 13,
        width: 1,
        height: 1,
    };
    assert_eq!(drawn(&path, &style, &IDENTITY, &pixel), [255]);
}

#[test]
fn covers_the_areas_of_caps_and_joins() {
    // By hand, apart from the reference: a rectangle 10 × 2 and its caps,
    // and two of them that overlap in a unit square, with a join there. A
    // round one holds what its circle does within a 90th.
    let line = polyline(&[[0.0, 0.0], [10.0, 0.0]]);
    let back = polyline(&[[0.0, 0.0], [10.0, 0.0], [0.0, 0.0]]);
    let zero = polyline(&[[5.0, 5.0], [5.0, 5.0]]);
    for (path, cap, join, area) in [
        (&line, Cap::Butt, Join::Miter, 20.0),
        (&line, Cap::Square, Join::Miter, 24.0),
        (&line, Cap::Round, Join::Miter, 20.0 + PI),
        (&corner(), Cap::Butt, Join::Miter, 40.0),
        (&corner(), Cap::Butt, Join::Bevel, 39.5),
        (&corner(), Cap::Butt, Join::Round, 39.0 + PI / 4.0),
        (&back, Cap::Butt, Join::Miter, 20.0),
        (&back, Cap::Butt, Join::Round, 20.0 + PI / 2.0),
        (&square(), Cap::Round, Join::Miter, 144.0 - 64.0),
        (&zero, Cap::Butt, Join::Miter, 0.0),
        (&zero, Cap::Square, Join::Miter, 4.0),
        (&zero, Cap::Round, Join::Miter, PI),
    ] {
        let round = cap == Cap::Round || join == Join::Round;
        let within = if round { PI / 90.0 } else { 1.0 / 64.0 };
        let actual = self::area(&drawn_as(path, &style(cap, join)));
        assert!((actual - area).abs() <= within, "{actual} for {area}");
    }
}

#[test]
fn cuts_miters_past_the_limit_to_bevels() {
    let limited = |limit: f32| StrokeStyle {
        miter_limit: limit,
        ..style(Cap::Butt, Join::Miter)
    };
    // A right angle's miter is √2 widths long. A negative limit is invalid,
    // taken as the initial 4.
    for (limit, area) in [(1.41, 39.5), (1.42, 40.0), (-1.0, 40.0), (f32::NAN, 40.0)] {
        assert_area(&drawn_as(&corner(), &limited(limit)), area);
    }
    // A 30° corner's, 1 / sin 15° ≈ 3,86 widths, is within the initial
    // limit: its tip lies that far from the corner along the bisector, at
    // (10 + 2 + √3, −1). An 11° corner's, about 10,2 widths, is not, but an
    // infinite limit cuts none.
    let sharp = polyline(&[[0.0, 0.0], [10.0, 0.0], [10.0 - 8.660_254, 5.0]]);
    let tip = [12.0 + 3f64.sqrt() - 0.05, -0.98];
    assert_ne!(winding(&drawn_as(&sharp, &limited(4.0)), tip), 0);
    assert_eq!(winding(&drawn_as(&sharp, &limited(3.8)), tip), 0);
    let sharper = polyline(&[[0.0, 0.0], [10.0, 0.0], [0.0, 2.0]]);
    let past = [12.0, -0.5];
    assert_eq!(winding(&drawn_as(&sharper, &limited(4.0)), past), 0);
    assert_ne!(
        winding(&drawn_as(&sharper, &limited(f32::INFINITY)), past),
        0
    );
}

#[test]
fn joins_a_closed_subpath_where_it_closes() {
    let round = style(Cap::Round, Join::Miter);
    let closed = drawn_as(&square(), &round);
    assert_covers(
        &closed,
        &[
            &[[-1.0, -1.0], [11.0, -1.0], [11.0, 11.0], [-1.0, 11.0]],
            &[[1.0, 1.0], [1.0, 9.0], [9.0, 9.0], [9.0, 1.0]],
        ],
    );
    // Closing at the start by a line of its own leaves the closing segment
    // without a length; it is dropped, and the join stays.
    let mut explicit = square();
    explicit.insert(4, Command::Line([0.0, 0.0]));
    assert_eq!(drawn_as(&explicit, &round), closed);
    // Without the close, the ends are capped, not joined.
    explicit.pop();
    let open = drawn_as(&explicit, &style(Cap::Butt, Join::Miter));
    assert_area(&open, 80.0 - 1.0);
}

#[test]
fn draws_zero_length_subpaths_as_dots_along_x() {
    let square = style(Cap::Square, Join::Miter);
    let at = polyline(&[[5.0, 5.0], [5.0, 5.0]]);
    let dot = drawn_as(&at, &square);
    assert_covers(&dot, &[&[[4.0, 4.0], [6.0, 4.0], [6.0, 6.0], [4.0, 6.0]]]);
    // A close draws one, and so does a curve whose points all coincide; a
    // lone move draws nothing, and nor does a butt cap.
    let p = [5.0, 5.0];
    assert_eq!(drawn_as(&[Command::Move(p), Command::Close], &square), dot);
    let curve = [Command::Move(p), Command::Cubic(p, p, p)];
    assert_eq!(drawn_as(&curve, &square), dot);
    assert!(drawn_as(&[Command::Move(p)], &square).is_empty());
    assert!(drawn_as(&at, &style(Cap::Butt, Join::Miter)).is_empty());
    // The square is along user space's x, so a rotation turns it with the
    // path, and a non-scaling stroke keeps it along device x.
    let q = std::f32::consts::FRAC_1_SQRT_2;
    let rotation = [q, q, -q, q, 0.0, 0.0];
    let origin = polyline(&[[0.0, 0.0], [0.0, 0.0]]);
    let turned = outline(&origin, &square, &rotation);
    let far = 2f64.sqrt();
    assert_covers(
        &turned,
        &[&[[far, 0.0], [0.0, far], [-far, 0.0], [0.0, -far]]],
    );
    let fixed = StrokeStyle {
        non_scaling: true,
        ..square
    };
    let device = outline(&origin, &fixed, &rotation);
    assert_covers(
        &device,
        &[&[[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]],
    );
}

/// Checks that `actual` is the rectangles of a width-2 horizontal line's
/// dashes from x0 to x1, one polygon each. O(as for [`apart`]).
fn assert_dashes(actual: &Shape, spans: &[[f64; 2]]) {
    assert_eq!(actual.len(), spans.len(), "{actual:?}");
    let rectangle = |&[a, b]: &[f64; 2]| vec![[a, -1.0], [b, -1.0], [b, 1.0], [a, 1.0]];
    let expected: Shape = spans.iter().map(rectangle).collect();
    assert_covers(actual, &expected.iter().map(|p| &p[..]).collect::<Vec<_>>());
}

#[test]
fn dashes_by_length_from_the_offset() {
    let line = polyline(&[[0.0, 0.0], [10.0, 0.0]]);
    let dash = |dashes: &[f32], offset| drawn_as(&line, &dashed(dashes, offset));
    assert_dashes(&dash(&[3.0, 2.0], 0.0), &[[0.0, 3.0], [5.0, 8.0]]);
    // An odd list repeats: 3 1 2 3 1 2.
    assert_dashes(
        &dash(&[3.0, 1.0, 2.0], 0.0),
        &[[0.0, 3.0], [4.0, 6.0], [9.0, 10.0]],
    );
    // The offset moves into the pattern; a negative one counts back from
    // its end.
    assert_dashes(&dash(&[3.0, 2.0], 4.0), &[[1.0, 4.0], [6.0, 9.0]]);
    assert_eq!(dash(&[3.0, 2.0], -1.0), dash(&[3.0, 2.0], 4.0));
    assert_eq!(dash(&[3.0, 2.0], 9.0), dash(&[3.0, 2.0], 4.0));
    // Zero-length dashes are dots with the caps.
    let dotted = StrokeStyle {
        cap: Cap::Square,
        ..dashed(&[0.0, 4.0], 0.0)
    };
    assert_dashes(
        &drawn_as(&line, &dotted),
        &[[-1.0, 1.0], [3.0, 5.0], [7.0, 9.0]],
    );
    // An array summing to 0, or with a negative or non-finite length, draws
    // the undashed stroke.
    let solid = dash(&[], 0.0);
    assert_dashes(&solid, &[[0.0, 10.0]]);
    for dashes in [
        &[0.0, 0.0][..],
        &[3.0, -1.0],
        &[f32::NAN, 1.0],
        &[f32::INFINITY],
    ] {
        assert_eq!(dash(dashes, 0.0), solid, "{dashes:?}");
    }
    assert_eq!(dash(&[3.0, 2.0], f32::NAN), dash(&[3.0, 2.0], 0.0));
    // 81.920 steps, 40.960 dashes, are within the limit.
    assert_eq!(dash(&[1.0 / 8192.0; 2], 0.0).len(), 40_960);
    // Dashes of zero length with butt caps draw nothing.
    assert!(dash(&[0.0, 1.0], 0.0).is_empty());
}

#[test]
fn dashes_through_corners_with_their_joins() {
    let cut = |dashes: &[f32], cap| {
        let style = StrokeStyle {
            cap,
            ..dashed(dashes, 0.0)
        };
        drawn_as(&corner(), &style)
    };
    // A dash over the corner gets its miter.
    assert_covers(
        &cut(&[12.0, 100.0], Cap::Butt),
        &[&[
            [0.0, -1.0],
            [11.0, -1.0],
            [11.0, 2.0],
            [9.0, 2.0],
            [9.0, 1.0],
            [0.0, 1.0],
        ]],
    );
    // A dash starting at the corner leaves along the next segment, one
    // ending there arrives along the last, and neither is joined.
    let first: &[V] = &[[0.0, -1.0], [5.0, -1.0], [5.0, 1.0], [0.0, 1.0]];
    assert_covers(
        &cut(&[5.0, 5.0], Cap::Butt),
        &[first, &[[9.0, 0.0], [11.0, 0.0], [11.0, 5.0], [9.0, 5.0]]],
    );
    let first: &[V] = &[[0.0, -1.0], [10.0, -1.0], [10.0, 1.0], [0.0, 1.0]];
    assert_covers(
        &cut(&[10.0, 5.0], Cap::Butt),
        &[first, &[[9.0, 5.0], [11.0, 5.0], [11.0, 10.0], [9.0, 10.0]]],
    );
    // A zero-length dash at the corner is one whole square; none starts at
    // the path's very end.
    let dots = cut(&[0.0, 10.0], Cap::Square);
    assert_eq!(dots.len(), 2);
    assert_covers(
        &vec![dots[1].clone()],
        &[&[[9.0, -1.0], [11.0, -1.0], [11.0, 1.0], [9.0, 1.0]]],
    );
}

#[test]
fn joins_a_closed_subpaths_first_and_last_dashes() {
    // Dashes 0–30 and 35–40 of the 40-unit square meet at its start, so
    // they are one dash from 35 around to 30, mitered at (0, 0); it ends
    // with butt caps at (0, 10), where the 5-unit gap starts, and at (0, 5).
    let merged = drawn_as(&square(), &dashed(&[30.0, 5.0], 0.0));
    assert_eq!(merged.len(), 1);
    assert_area(&merged, 80.0 - 10.0);
    assert_ne!(winding(&merged, [-0.5, -0.5]), 0);
    assert_eq!(winding(&merged, [-0.5, 7.0]), 0);
    assert_eq!(winding(&merged, [-0.5, 10.5]), 0);
    // Dashes that do not reach the start are capped there.
    let apart = drawn_as(&square(), &dashed(&[30.0, 5.0], 31.0));
    assert_eq!(apart.len(), 2);
    assert_eq!(winding(&apart, [-0.5, -0.5]), 0);
    // One dash all around, or exactly around, draws the closed stroke.
    let closed = drawn_as(&square(), &style(Cap::Butt, Join::Miter));
    for dash in [50.0, 40.0] {
        assert_eq!(drawn_as(&square(), &dashed(&[dash, 10.0], 0.0)), closed);
    }
    // So for a loop of one cubic that turns a right angle at its start, its
    // dashes joined there.
    let mut path = path_of(&[[0.0, 0.0], [30.0, -30.0], [30.0, 30.0], [0.0, 0.0]]);
    path.push(Command::Close);
    let total = exact_length(
        &[[0.0, 0.0], [30.0, -30.0], [30.0, 30.0], [0.0, 0.0]],
        0.0,
        1.0,
    );
    let style = StrokeStyle {
        width: 4.0,
        dashes: vec![(0.35 * total) as f32, (0.4 * total) as f32],
        ..StrokeStyle::default()
    };
    assert_swept(&path, &style, &IDENTITY);
}

#[test]
fn strokes_in_user_space_or_device_space() {
    let wide = [2.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    let up = polyline(&[[0.0, 0.0], [0.0, 10.0]]);
    let scaled = |path: &[Command], style: &StrokeStyle| {
        [false, true].map(|non_scaling| {
            let style = StrokeStyle {
                non_scaling,
                ..style.clone()
            };
            outline(path, &style, &wide)
        })
    };
    let [user, device] = scaled(&up, &style(Cap::Butt, Join::Miter));
    assert_covers(
        &user,
        &[&[[-2.0, 0.0], [2.0, 0.0], [2.0, 10.0], [-2.0, 10.0]]],
    );
    assert_covers(
        &device,
        &[&[[-1.0, 0.0], [1.0, 0.0], [1.0, 10.0], [-1.0, 10.0]]],
    );
    // Dash lengths are in the stroking space's units too.
    let across = polyline(&[[0.0, 0.0], [10.0, 0.0]]);
    let [user, device] = scaled(&across, &dashed(&[3.0, 2.0], 0.0));
    assert_dashes(&user, &[[0.0, 6.0], [10.0, 16.0]]);
    assert_dashes(
        &device,
        &[[0.0, 3.0], [5.0, 8.0], [10.0, 13.0], [15.0, 18.0]],
    );
}

#[test]
fn cuts_curves_finer_the_more_they_are_stretched() {
    let shear = [1.0, 0.0, 1.0, 1.0, 0.0, 0.0];
    // (1 + √5) / 2, the golden ratio, stretches the shear's unit circle
    // most.
    assert!((largest_stretch(&shear) - (1.0 + 5f64.sqrt()) / 2.0).abs() < 1e-6);
    assert_eq!(largest_stretch(&[8.0, 0.0, 0.0, 1.0, 0.0, 0.0]), 8.0);
    assert_eq!(largest_stretch(&[0.0, -3.0, 2.0, 0.0, 5.0, 5.0]), 3.0);
    let (_, path) = circle([0.0, 0.0], 8.0);
    let butt = style(Cap::Butt, Join::Miter);
    let count = |[x, y]: [f32; 2]| {
        let (trace, _) = traced(&path, &butt, &[x, 0.0, 0.0, y, 0.0, 0.0]);
        curves(&trace).len()
    };
    // Two sides of each quarter.
    assert_eq!(count([1.0, 1.0]), 4 * 2);
    let large = count([256.0, 256.0]);
    assert!(large > 8, "{large}");
    assert_eq!(count([256.0, 1.0]), large);
    assert_eq!(count([1.0, 256.0]), large);
}

/// The area of convex `polygon` inside the pixel at (`x`, `y`): the
/// polygon clipped to each of the pixel's edges in turn. O(n).
fn pixel_area(polygon: &[V], x: f64, y: f64) -> f64 {
    let mut points = polygon.to_vec();
    let edges: [(usize, f64, bool); 4] = [
        (0, x, true),
        (0, x + 1.0, false),
        (1, y, true),
        (1, y + 1.0, false),
    ];
    for (axis, bound, above) in edges {
        let inside = |p: &V| {
            if above {
                p[axis] >= bound
            } else {
                p[axis] <= bound
            }
        };
        let mut clipped = Vec::new();
        for (i, &a) in points.iter().enumerate() {
            let b = points[(i + 1) % points.len()];
            if inside(&a) {
                clipped.push(a);
            }
            if inside(&a) != inside(&b) {
                let t = (bound - a[axis]) / (b[axis] - a[axis]);
                clipped.push(add(a, scale(sub(b, a), t)));
            }
        }
        points = clipped;
        if points.is_empty() {
            return 0.0;
        }
    }
    shoelace(&points)
}

#[test]
fn covers_a_straight_stroke_as_its_rectangle() {
    let lines: [([f32; 2], [f32; 2], f32); 5] = [
        ([2.3, 3.7], [40.1, 3.7], 2.0),
        ([1.5, 1.25], [30.25, 21.75], 1.0),
        ([5.2, 30.1], [25.7, 2.9], 2.5),
        ([10.3, 2.1], [10.3, 35.6], 3.0),
        ([3.0, 4.0], [3.0 + 30.0 * 0.866, 4.0 + 30.0 * 0.5], 2.0),
    ];
    for (a, b, width) in lines {
        let stroked = StrokeStyle {
            width,
            ..StrokeStyle::default()
        };
        let raster = Raster {
            x: 0,
            y: 0,
            width: 48,
            height: 48,
        };
        let coverage = drawn(&polyline(&[a, b]), &stroked, &IDENTITY, &raster);
        // The exact rectangle, from the end points and the width.
        let (a, b) = (
            [f64::from(a[0]), f64::from(a[1])],
            [f64::from(b[0]), f64::from(b[1])],
        );
        let side = scale(normal(unit(sub(b, a))), f64::from(width) * 0.5);
        let rectangle = [add(a, side), add(b, side), sub(b, side), sub(a, side)];
        let mut total = 0.0;
        for row in 0..raster.height {
            for column in 0..raster.width {
                let x = f64::from(raster.x) + f64::from(column);
                let y = f64::from(raster.y) + f64::from(row);
                let exact = pixel_area(&rectangle, x, y);
                let covered = f64::from(coverage[(row * raster.width + column) as usize]) / 255.0;
                assert!(
                    (covered - exact).abs() <= 1.0 / 255.0,
                    "{a:?}–{b:?} at ({x}, {y}): {covered} for {exact}"
                );
                total += covered;
            }
        }
        let area = sub(b, a)[0].hypot(sub(b, a)[1]) * f64::from(width);
        assert!(
            (total - area).abs() < 0.05 * area.sqrt(),
            "{total} for {area}"
        );
    }
}

/// The point and derivative of the cubic `c` at `t`. O(1).
fn cubic_at(c: &[V; 4], t: f64) -> (V, V) {
    let mt = 1.0 - t;
    let w = [mt * mt * mt, 3.0 * mt * mt * t, 3.0 * mt * t * t, t * t * t];
    let dw = [
        -3.0 * mt * mt,
        3.0 * mt * (1.0 - 3.0 * t),
        3.0 * t * (2.0 - 3.0 * t),
        3.0 * t * t,
    ];
    let mut point = [0.0, 0.0];
    let mut derivative = [0.0, 0.0];
    for (i, p) in c.iter().enumerate() {
        point = add(point, scale(*p, w[i]));
        derivative = add(derivative, scale(*p, dw[i]));
    }
    (point, derivative)
}

/// The cubics of a circle around `centre` of `radius`, counterclockwise
/// from +x, each a quarter, and the path they make, closed. O(1).
fn circle(centre: V, radius: f64) -> (Vec<[V; 4]>, Vec<Command>) {
    let k = 0.552_284_749_830_793_4 * radius;
    let at = |x: f64, y: f64| add(centre, [x, y]);
    let quarter = |a: V, b: V| {
        [
            a,
            add(a, scale(b, k / radius)),
            add(b, scale(a, k / radius)),
            b,
        ]
    };
    let axes = [[radius, 0.0], [0.0, radius], [-radius, 0.0], [0.0, -radius]];
    let mut cubics = Vec::new();
    for i in 0..4 {
        let [a, b] = [axes[i], axes[(i + 1) % 4]];
        let [p0, p1, p2, p3] = quarter(a, b);
        cubics.push([
            at(p0[0], p0[1]),
            at(p1[0], p1[1]),
            at(p2[0], p2[1]),
            at(p3[0], p3[1]),
        ]);
    }
    // The exact curves are the f32 path's own.
    let narrow = |p: V| [p[0] as f32, p[1] as f32];
    for c in &mut cubics {
        *c = c.map(|p| narrow(p).map(f64::from));
    }
    let mut path = vec![Command::Move(narrow(cubics[0][0]))];
    for c in &cubics {
        path.push(Command::Cubic(narrow(c[1]), narrow(c[2]), narrow(c[3])));
    }
    path.push(Command::Close);
    (cubics, path)
}

/// The linear part of `t` applied to `v`. O(1).
fn linear(t: &Transform, v: V) -> V {
    let [a, b, c, d, _, _] = t.map(f64::from);
    [a * v[0] + c * v[1], b * v[0] + d * v[1]]
}

/// Checks that the stroke of `cubics` in `contours` has its boundary
/// within `tolerance` of the exact offset curves, in device space:
/// along each offset's device normal, the point `tolerance` (and more)
/// beyond is outside the stroke and the point as far within is inside.
/// O(s × p) for s samples and p outline points.
fn assert_offsets_within(
    cubics: &[[V; 4]],
    style: &StrokeStyle,
    transform: &Transform,
    tolerance: f64,
    contours: &Shape,
) {
    let h = f64::from(style.width) * 0.5;
    let margin = tolerance + 2e-4;
    for cubic in cubics {
        for i in 0..=400 {
            let (point, derivative) = cubic_at(cubic, f64::from(i) / 400.0);
            let tangent = linear(transform, derivative);
            for side in [1.0, -1.0] {
                let (exact, outward) = if style.non_scaling {
                    let n = scale(normal(unit(tangent)), side * h);
                    (add(map(&transform.map(f64::from), point), n), n)
                } else {
                    let n = scale(normal(unit(derivative)), side * h);
                    let p = add(point, n);
                    let [a, b, c, d, e, f] = transform.map(f64::from);
                    let device = [a * p[0] + c * p[1] + e, b * p[0] + d * p[1] + f];
                    (device, linear(transform, n))
                };
                let mut nu = unit(normal(tangent));
                if nu[0] * outward[0] + nu[1] * outward[1] < 0.0 {
                    nu = scale(nu, -1.0);
                }
                for beyond in [margin, 2.0 * margin, 0.5] {
                    let q = add(exact, scale(nu, beyond));
                    assert_eq!(winding(contours, q), 0, "outside at {q:?}");
                }
                let q = sub(exact, scale(nu, margin));
                assert_ne!(winding(contours, q), 0, "inside at {q:?}");
            }
        }
    }
}

#[test]
fn strokes_a_circle_within_the_tolerance_under_transforms() {
    let (cubics, path) = circle([12.0, 10.0], 8.0);
    let transforms = [
        [8.0, 0.0, 0.0, 1.0, 3.0, 2.0],
        [1.0, 0.0, 0.0, 8.0, -1.0, 4.0],
        [1.0, 0.0, 0.75, 1.0, 0.0, 0.0],
        [2.0, 0.5, -1.0, 3.0, 7.0, -2.0],
    ];
    for transform in transforms {
        for join in [Join::Miter, Join::Round, Join::Bevel] {
            for non_scaling in [false, true] {
                let style = StrokeStyle {
                    width: 2.0,
                    join,
                    non_scaling,
                    ..StrokeStyle::default()
                };
                let contours = outline(&path, &style, &transform);
                assert_offsets_within(&cubics, &style, &transform, SIDES, &contours);
            }
        }
    }
    // Far from the origin, moved back by the transform: the tolerance's
    // floor follows the path's extent, not its position.
    let (cubics, path) = circle([1e5, 1e5], 8.0);
    for transform in [
        [1.0, 0.0, 0.0, 1.0, -1e5 + 12.0, -1e5 + 10.0],
        [8.0, 0.0, 0.0, 1.0, -8e5, -1e5 + 10.0],
    ] {
        let style = StrokeStyle {
            width: 2.0,
            ..StrokeStyle::default()
        };
        let contours = outline(&path, &style, &transform);
        assert_offsets_within(&cubics, &style, &transform, SIDES, &contours);
    }
}

/// Checks the butt end of `contours` at the cut through `point` across
/// `along`, its stroke behind it, or ahead of it when `ahead`: along
/// the cut, within half the width `h` less `margin` of the curve, the
/// point `margin` on the stroke's side is inside and the one `margin`
/// past it outside; where it is not, the offset along the cut. O(p)
/// for p outline points.
fn cut_within(
    contours: &Shape,
    (point, along): (V, V),
    h: f64,
    ahead: bool,
    margin: f64,
) -> Result<(), f64> {
    for i in 0..=20 {
        let u = -h + margin + 2.0 * (h - margin) * f64::from(i) / 20.0;
        let q = add(point, scale(normal(along), u));
        let (before, after) = (sub(q, scale(along, margin)), add(q, scale(along, margin)));
        let (inside, outside) = if ahead {
            (after, before)
        } else {
            (before, after)
        };
        if winding(contours, inside) == 0 || winding(contours, outside) != 0 {
            return Err(u);
        }
    }
    Ok(())
}

/// The length of the cubic `c` between the parameters `from` and `to`,
/// a reference for the stroker's: adaptive Simpson's rule on its speed
/// from its Bernstein form, each piece halved at least 4 times and
/// then until its halves' sum is within 15 times its share of 10⁻¹²
/// of the most its speed can be over the range, each half taking half
/// its share, at most 50 times. The share outweighs the speed's
/// rounding, which grows with the control points, and is far below
/// the stroker's. O(k) for k pieces.
fn exact_length(c: &[V; 4], from: f64, to: f64) -> f64 {
    fn halve(
        speed: &dyn Fn(f64) -> f64,
        [a, b]: [f64; 2],
        [fa, fm, fb]: [f64; 3],
        (whole, share): (f64, f64),
        depth: u32,
    ) -> f64 {
        let m = (a + b) * 0.5;
        let (fl, fr) = (speed((a + m) * 0.5), speed((m + b) * 0.5));
        let left = (m - a) / 6.0 * (fa + 4.0 * fl + fm);
        let right = (b - m) / 6.0 * (fm + 4.0 * fr + fb);
        let both = left + right;
        if depth == 50 || (depth >= 4 && (both - whole).abs() <= 15.0 * share) {
            return both + (both - whole) / 15.0;
        }
        let half = share * 0.5;
        halve(speed, [a, m], [fa, fl, fm], (left, half), depth + 1)
            + halve(speed, [m, b], [fm, fr, fb], (right, half), depth + 1)
    }
    let speed = |t: f64| {
        let d = cubic_at(c, t).1;
        d[0].hypot(d[1])
    };
    let fastest = c.windows(2).map(|w| {
        let d = sub(w[1], w[0]);
        3.0 * d[0].hypot(d[1])
    });
    let share = 1e-15 * fastest.fold(0.0, f64::max) * (to - from).abs();
    let ends = [speed(from), speed((from + to) * 0.5), speed(to)];
    let whole = (to - from) / 6.0 * (ends[0] + 4.0 * ends[1] + ends[2]);
    halve(&speed, [from, to], ends, (whole, share), 0)
}

/// The parameter of the cubic `c` at `length` along it from its start,
/// by bisection on [`exact_length`], 1 past its length. O(k) for k
/// pieces of it.
fn exact_parameter(c: &[V; 4], length: f64) -> f64 {
    let (mut low, mut high, mut reached) = (0.0, 1.0, 0.0);
    for _ in 0..60 {
        let middle = (low + high) * 0.5;
        let piece = exact_length(c, low, middle);
        if reached + piece < length {
            (low, reached) = (middle, reached + piece);
        } else {
            high = middle;
        }
    }
    (low + high) * 0.5
}

/// The point at `length` along the cubics `cubics`, each starting
/// where the last ends, and its unit direction. O(k) for k pieces of
/// them.
fn exact_at(cubics: &[[V; 4]], length: f64) -> (V, V) {
    let mut rest = length;
    for c in cubics {
        let whole = exact_length(c, 0.0, 1.0);
        if rest <= whole {
            let (p, d) = cubic_at(c, exact_parameter(c, rest));
            return (p, unit(d));
        }
        rest -= whole;
    }
    panic!("{length} lies past the cubics");
}

/// A cubic arc of `radius` about the origin counterclockwise from +x
/// through `angle`, its points those of the f32 path that draws it.
/// O(1).
fn arc(radius: f64, angle: f64) -> [V; 4] {
    let k = 4.0 / 3.0 * (angle / 4.0).tan() * radius;
    let (sin, cos) = angle.sin_cos();
    let end = [radius * cos, radius * sin];
    [
        [radius, 0.0],
        [radius, k],
        add(end, [k * sin, -k * cos]),
        end,
    ]
    .map(|p| [p[0] as f32, p[1] as f32].map(f64::from))
}

/// The open path of the cubic `c`. O(1).
fn path_of(c: &[V; 4]) -> Vec<Command> {
    let narrow = |p: V| [p[0] as f32, p[1] as f32];
    vec![
        Command::Move(narrow(c[0])),
        Command::Cubic(narrow(c[1]), narrow(c[2]), narrow(c[3])),
    ]
}

/// A parabola 2,5 in radius of curvature at its tip, as a cubic and as
/// the quadratic that draws it. O(1).
fn parabola() -> ([V; 4], Vec<Command>) {
    let tight = [[0.0, 0.0], [5.0, 10.0], [10.0, 0.0]];
    let elevated = [
        tight[0],
        add(tight[0], scale(sub(tight[1], tight[0]), 2.0 / 3.0)),
        add(tight[2], scale(sub(tight[1], tight[2]), 2.0 / 3.0)),
        tight[2],
    ];
    let path = vec![
        Command::Move([0.0, 0.0]),
        Command::Quad([5.0, 10.0], [10.0, 0.0]),
    ];
    (elevated, path)
}

#[test]
fn caps_curves_and_their_dashes_across_their_direction() {
    // Circles of radius 6 to 50, stroked 2 to 16 wide: a chord turns off the
    // curve's direction by up to half its turn, about 0,05 radians at radius
    // 50, so a butt end across a chord would reach past the exact cut by up
    // to h sin δ at its corner, 0,25 for half a width of 5. Each end lies
    // within the tolerance of the exact cut, the curve's normal where the
    // dash ends along the curve, at places all along it, the circle's joins
    // among them, and just before and past those.
    let margin = TOLERANCE + 0.01;
    for (radius, h) in [(50.0, 5.0), (20.0, 8.0), (8.0, 1.0), (6.0, 4.5)] {
        let (cubics, path) = circle([0.0, 0.0], radius);
        let whole = StrokeStyle {
            width: 2.0 * h as f32,
            ..StrokeStyle::default()
        };
        let check = |shape: &Shape, cut: (V, V), ahead: bool, what: &str| {
            cut_within(shape, cut, h, ahead, margin)
                .unwrap_or_else(|u| panic!("radius {radius}, half width {h}, {what}: {u}"));
        };
        // A quarter of it alone, its ends the curve's own.
        let solid = drawn_as(&path_of(&cubics[0]), &whole);
        for (t, ahead) in [(0.0, true), (1.0, false)] {
            let (p, d) = cubic_at(&cubics[0], t);
            check(&solid, (p, unit(d)), ahead, "an end");
        }
        let total: f64 = cubics.iter().map(|c| exact_length(c, 0.0, 1.0)).sum();
        for i in 0..=48 {
            for off in [-0.05, -0.005, 0.0, 0.005, 0.05] {
                // The length as the pattern holds it.
                let length = f64::from((total * f64::from(i) / 48.0 + off) as f32);
                if !(0.1..total - 0.1).contains(&length) {
                    continue;
                }
                let dash = |dashes: Vec<f32>| {
                    let style = StrokeStyle {
                        dashes,
                        ..whole.clone()
                    };
                    drawn_as(&path, &style)
                };
                let cut = exact_at(&cubics, length);
                let what = format!("a dash at {length}");
                check(&dash(vec![length as f32, 1e4]), cut, false, &what);
                check(&dash(vec![0.0, length as f32, 1e4, 1e4]), cut, true, &what);
            }
        }
    }
}

#[test]
fn sweeps_a_cusp_and_tight_curves_as_defined() {
    // A cusp at (0; 7,5), where the derivative vanishes at t = 1/2, and the
    // stroke turns all the way round; larger; and an S-curve that inflects
    // at t = 1/2. Past its centre of curvature, a curve tighter than half
    // the width folds over: a circle's normals of radius ρ sweep a sector
    // of radius h − ρ beyond its centre. Arcs of a quarter and of 150° of
    // radius 1 to 3 at half widths 2 to 8, a parabola 2,5 in radius at its
    // tip, and a closed circle of radius 2 at 5, which fills a disc.
    let cusp = [[-10.0, 0.0], [10.0, 10.0], [-10.0, 10.0], [10.0, 0.0]];
    let bend = [[0.3, 0.7], [1.67, 0.7], [0.3, 3.82], [1.67, 3.82]];
    let mut cases = vec![
        (path_of(&cusp), 2.0),
        (path_of(&cusp.map(|p| scale(p, 1.1))), 2.0),
        (path_of(&bend), 2.0),
        (circle([0.0, 0.0], 2.0).1, 10.0),
    ];
    for (radius, angle, widths) in [
        (1.0, PI / 2.0, &[4.0, 8.0][..]),
        (2.0, PI / 2.0, &[6.0, 10.0, 16.0]),
        (3.0, PI / 2.0, &[8.0]),
        (2.0, PI * 5.0 / 6.0, &[4.8, 10.0]),
    ] {
        cases.extend(widths.iter().map(|&w| (path_of(&arc(radius, angle)), w)));
    }
    cases.extend([6.0, 8.0, 16.0].map(|w| (parabola().1, w)));
    for (path, width) in cases {
        for join in [Join::Miter, Join::Round, Join::Bevel] {
            let style = StrokeStyle {
                width,
                ..style(Cap::Butt, join)
            };
            assert_swept(&path, &style, &IDENTITY);
        }
    }
    // A collinear quadratic turns back at x = 20/3, where it is capped round
    // by the turn; ending 5/3 back from there, within half the width of the
    // turn from 3,5 wide on, it keeps the stroke it passed on its way out.
    let back = [
        Command::Move([0.0, 0.0]),
        Command::Quad([10.0, 0.0], [5.0, 0.0]),
    ];
    for width in [2.0, 3.5, 4.0, 6.0] {
        let style = StrokeStyle {
            width,
            ..style(Cap::Butt, Join::Miter)
        };
        assert_swept(&back, &style, &IDENTITY);
    }
}

#[test]
fn goes_round_a_tight_curve_without_crossing_it_at_each_chord() {
    // The two sides of a circle of radius 1 under a pen 100 wide lie at radii
    // 51 and 49, the inner one running back all the way. A raster walks every
    // cell that a line crosses, so lines across the pen at each chord would
    // cost it 26 times what both sides do.
    let style = StrokeStyle {
        width: 100.0,
        ..style(Cap::Butt, Join::Miter)
    };
    let shape = drawn_as(&circle([0.0; 2], 1.0).1, &style);
    let side = |polygon: &Vec<V>| -> f64 {
        let next = polygon.iter().cycle().skip(1);
        polygon
            .iter()
            .zip(next)
            .map(|(&a, &b)| {
                let way = sub(b, a);
                way[0].hypot(way[1])
            })
            .sum()
    };
    let total: f64 = shape.iter().map(side).sum();
    assert!(total < 3.0 * std::f64::consts::TAU * 51.0, "{total}");
}

#[test]
fn covers_a_slight_corner_beside_a_curve_tighter_than_the_pen() {
    // A side of the curve runs back from the corner, so the other segment's
    // goes on to its own end there rather than to where the two would meet.
    let curve = Command::Cubic([107.5, 100.7], [113.8, 105.8], [116.0, 113.0]);
    let back = Command::Cubic([113.8, 105.8], [107.5, 100.7], [100.0, 100.0]);
    for (path, width) in [
        (
            vec![
                Command::Move([80.0, 100.0]),
                Command::Line([100.0, 100.0]),
                curve,
            ],
            38.0,
        ),
        (
            vec![
                Command::Move([116.0, 113.0]),
                back,
                Command::Line([80.0, 100.0]),
            ],
            38.0,
        ),
        (
            vec![
                Command::Move([4.0, 10.0]),
                Command::Line([10.0, 10.0]),
                Command::Cubic([11.6, 10.3], [12.7, 11.8], [12.6, 13.4]),
            ],
            8.0,
        ),
    ] {
        for join in [Join::Miter, Join::Round, Join::Bevel] {
            let style = StrokeStyle {
                width,
                ..style(Cap::Butt, join)
            };
            assert_swept(&path, &style, &IDENTITY);
        }
    }
}

#[test]
fn covers_what_wide_pens_turn_over_in_tight_curves() {
    // The sector that the pen's inner end sweeps as it turns on the spot, at
    // a dash's start; its place past the centre of a tight curve, off a
    // chord's own end; and a corner past the middle of a short last chord.
    for (path, width, dashes, dash_offset) in [
        (
            vec![
                Command::Move([36.84, 22.05]),
                Command::Cubic([36.5, 22.32], [29.56, 15.49], [39.65, 25.06]),
            ],
            8.01,
            vec![6.93, 1.7, 1.9],
            0.0,
        ),
        (
            vec![
                Command::Move([15.26, 29.25]),
                Command::Cubic([15.43, 28.82], [39.6, 36.69], [29.82, 9.35]),
                Command::Quad([19.17, 20.94], [29.65, 29.88]),
            ],
            11.76,
            Vec::new(),
            0.0,
        ),
        (
            vec![
                Command::Move([25.77, 11.9]),
                Command::Line([25.37, 20.66]),
                Command::Quad([38.1, 40.85], [38.64, 37.37]),
                Command::Cubic([7.51, 6.79], [7.51, 38.03], [14.06, 10.74]),
                Command::Quad([8.26, 7.99], [14.63, 32.05]),
            ],
            11.76,
            vec![7.99, 6.61, 5.09],
            -2.8,
        ),
    ] {
        let style = StrokeStyle {
            width,
            dash_offset,
            dashes,
            ..style(Cap::Butt, Join::Bevel)
        };
        assert_swept(&path, &style, &IDENTITY);
    }
}

#[test]
fn winds_one_way_round_hairpins() {
    // Another subpath's stroke that wound the other way would cut a hole
    // where the two cross. The last is of a pen thinner than the tolerance,
    // whose last chord turns by most of a quarter turn before the corner.
    for (path, width) in [
        (
            vec![
                Command::Move([16.86, 10.38]),
                Command::Line([17.09, 38.19]),
                Command::Quad([17.05, 41.56], [17.05, 36.65]),
            ],
            3.43,
        ),
        (
            vec![
                Command::Move([34.56, 15.95]),
                Command::Line([23.84, 25.37]),
                Command::Quad([12.82, 37.2], [37.87, 10.28]),
            ],
            5.88,
        ),
        (
            vec![
                Command::Move([11.49, 16.89]),
                Command::Quad([19.57, 39.02], [17.21, 36.73]),
                Command::Quad([40.97, 31.78], [8.06, 38.58]),
            ],
            6.4,
        ),
        (
            vec![
                Command::Move([8.49, 24.37]),
                Command::Cubic([20.68, 27.04], [36.11, 41.64], [25.2, 38.79]),
                Command::Quad([7.36, 36.22], [38.86, 40.77]),
            ],
            18.52,
        ),
        (
            vec![
                Command::Move([22.550_497, 24.851_284]),
                Command::Quad([41.794_197, 27.109_589], [41.357_29, 25.220_348]),
                Command::Quad([39.416_466, 27.591_003], [31.963_58, 11.732_986]),
            ],
            0.242_370_32,
        ),
    ] {
        for cap in [Cap::Butt, Cap::Round, Cap::Square] {
            let style = StrokeStyle {
                width,
                ..style(cap, Join::Miter)
            };
            // The thin one is drawn four times as large as the tolerance.
            let zoom = if width < 1.0 { 4.0 } else { 1.0 };
            let transform = [zoom, 0.0, 0.0, zoom, 0.0, 0.0];
            let shape = outline(&path, &style, &transform);
            let [low, high] = bounds([&shape]);
            let start = low.map(|v| v + 0.0137);
            let count = [0, 1].map(|i| ((high[i] - start[i]) * 16.0) as usize + 1);
            let windings = windings(&shape, start, 1.0 / 16.0, count);
            assert!(one_way(&windings), "{path:?} {style:?}");
        }
    }
}

#[test]
fn cuts_dashes_of_tight_curves_across_their_own_normals() {
    // Dashes of an arc of 150° of radius 3, 4 wide, whose normals cross no
    // cut within half the width, and of curves tighter than half the width,
    // whose normals cross past their cuts beyond the centre of curvature:
    // arcs of a quarter and of 150° of radius 3, 8 and 10 wide; the
    // parabola, 12 wide, whose curvature changes along each chord; and a
    // cusp, 2 and 4 wide, dashes ending and starting about it. Each takes
    // dashes from its start, to its end, in its middle, and 0,01 and 0,05
    // long.
    let cusp = [[-10.0, 0.0], [10.0, 10.0], [-10.0, 10.0], [10.0, 0.0]];
    let long = arc(3.0, PI * 5.0 / 6.0);
    let quarter = arc(3.0, PI / 2.0);
    for (c, width) in [
        (long, 4.0),
        (quarter, 8.0),
        (quarter, 10.0),
        (long, 8.0),
        (long, 10.0),
        (parabola().0, 12.0),
        (cusp, 2.0),
        (cusp, 4.0),
    ] {
        let total = exact_length(&c, 0.0, 1.0);
        let mut spans: Vec<[f64; 2]> = Vec::new();
        if c == cusp {
            let at = exact_length(&c, 0.0, 0.5);
            for d in [-0.1, -0.01, 0.001, 0.01, 0.1] {
                spans.extend([[0.0, at + d], [at + d, total]]);
            }
        } else {
            spans.extend([0.3, 0.5, 0.7, 0.95].map(|f| [0.0, f * total]));
            spans.extend([0.05, 0.3, 0.5, 0.7].map(|f| [f * total, total]));
            spans.push([0.2 * total, 0.8 * total]);
            for start in [0.4 * total, 0.47 * total] {
                spans.extend([[start, start + 0.01], [start, start + 0.05]]);
            }
        }
        for [from, to] in spans {
            let style = StrokeStyle {
                width,
                dashes: [0.0, from, to - from, 1e4].map(|v| v as f32).to_vec(),
                ..StrokeStyle::default()
            };
            assert_swept(&path_of(&c), &style, &IDENTITY);
        }
    }
}

#[test]
fn joins_a_curve_from_its_own_normal_at_its_end() {
    // A quarter circle of radius r arriving along −x at (0, r), then a line
    // turning off it. The curve's last chord turns off its end direction by
    // about δ = √(2 tol / r), so its own rectangle would reach past the
    // end's normal by h sin δ on the inner side, beyond a bevel there by up
    // to about h δ sin(θ/2) for a turn of θ: 0,5 at radius 10, half width 5,
    // turning 170°. Turning right, the bevel and a miter past its limit lie
    // on the curve's inner side; turning left, on its outer side. The last
    // case's dash ends 0,25 past the corner.
    for (radius, width, degrees, join, dash) in [
        (10.0, 10.0, 90.0, Join::Bevel, None),
        (10.0, 10.0, 150.0, Join::Bevel, None),
        (10.0, 10.0, 150.0, Join::Miter, None),
        (10.0, 10.0, 170.0, Join::Miter, None),
        (10.0, 10.0, -90.0, Join::Bevel, None),
        (3.0, 5.0, 150.0, Join::Bevel, None),
        (50.0, 10.0, 120.0, Join::Bevel, None),
        (10.0, 10.0, 150.0, Join::Bevel, Some(0.25)),
    ] {
        let c = arc(radius, PI / 2.0);
        let (sin, cos) = f64::to_radians(180.0 - degrees).sin_cos();
        let end = add(c[3], scale([cos, sin], 10.0));
        let mut path = path_of(&c);
        path.push(Command::Line(end.map(|v| v as f32)));
        let length = |past: f64| (exact_length(&c, 0.0, 1.0) + past) as f32;
        let style = StrokeStyle {
            dashes: dash.map_or(Vec::new(), |past| vec![length(past), 1e4]),
            width,
            ..style(Cap::Butt, join)
        };
        assert_swept(&path, &style, &IDENTITY);
    }
}

/// The open path of the cubics `cubics`, each starting where the last
/// ends. O(n).
fn chained(cubics: &[[V; 4]]) -> Vec<Command> {
    let narrow = |p: V| [p[0] as f32, p[1] as f32];
    let mut path = vec![Command::Move(narrow(cubics[0][0]))];
    path.extend(
        cubics
            .iter()
            .map(|c| Command::Cubic(narrow(c[1]), narrow(c[2]), narrow(c[3]))),
    );
    path
}

/// A spiral of `quarters` quarter circles counterclockwise from
/// (`radius`, 0), each `step` larger in radius than the last, about a
/// centre moved back along the last one's end normal, so that it leaves
/// that end along its direction, as cubics, their points the f32
/// path's own. O(n) for n quarters.
fn spiral(radius: f64, step: f64, quarters: usize) -> Vec<[V; 4]> {
    let k = 0.552_284_749_830_793_4;
    let axes = [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]];
    let narrow = |p: V| [p[0] as f32, p[1] as f32].map(f64::from);
    let mut centre = [0.0, 0.0];
    let mut cubics: Vec<[V; 4]> = Vec::new();
    for i in 0..quarters {
        let r = radius + step * i as f64;
        let (from, to) = (axes[i % 4], axes[(i + 1) % 4]);
        let (start, end) = (add(centre, scale(from, r)), add(centre, scale(to, r)));
        let c = [
            start,
            add(start, scale(to, k * r)),
            add(end, scale(from, k * r)),
            end,
        ]
        .map(narrow);
        // Each starts where the last ends, as the path does.
        cubics.push([cubics.last().map_or(c[0], |l| l[3]), c[1], c[2], c[3]]);
        centre = sub(centre, scale(to, step));
    }
    cubics
}

#[test]
fn dashes_curves_by_their_own_length_over_turns() {
    // SVG 2 places dash ends by distance along the path itself. A
    // curve's chords, flattened within σ of a curve of radius ρ, fall
    // short of it by about σ / (3ρ) of their length, about 2σ a full
    // turn whatever the radius, so ends measured along them drift past
    // the tolerance within a turn: 0,11 a turn at 1/16. Spirals of
    // quarter circles of radius 6 to 21 and 50 to 65, four turns each;
    // a wave of parabolas 2,5 in radius at their tips, turning 4,2
    // times; and a wave of cubics with an inflection each, turning 4,3
    // times; each 2 wide, so its turns and waves stay apart. Each dash
    // ending, and each starting, at lengths spread along them lies
    // within the tolerance of the cut across the curve's normal at its
    // exact length along the path.
    let margin = TOLERANCE + 0.01;
    let h = 1.0;
    let elevated = |[p0, c, p2]: [V; 3]| {
        let third = |p: V| add(p, scale(sub(c, p), 2.0 / 3.0));
        [p0, third(p0), third(p2), p2]
    };
    let parabolas: Vec<[V; 3]> = (0..12)
        .map(|i| {
            let x = 10.0 * f64::from(i);
            let apex = if i % 2 == 0 { 10.0 } else { -10.0 };
            [[x, 0.0], [x + 5.0, apex], [x + 10.0, 0.0]]
        })
        .collect();
    let mut waved = vec![Command::Move([0.0, 0.0])];
    waved.extend(
        parabolas
            .iter()
            .map(|q| Command::Quad([q[1][0] as f32, q[1][1] as f32], [q[2][0] as f32, 0.0])),
    );
    let inflected: Vec<[V; 4]> = (0..6)
        .map(|i| {
            let x = 24.0 * f64::from(i);
            [
                [x, 0.0],
                [x + 8.0, 24.0],
                [x + 16.0, -24.0],
                [x + 24.0, 0.0],
            ]
        })
        .collect();
    let cases = [
        ("the spiral from 6", spiral(6.0, 1.0, 16), None),
        ("the spiral from 50", spiral(50.0, 1.0, 16), None),
        (
            "the parabolas",
            parabolas.iter().map(|&q| elevated(q)).collect(),
            Some(waved),
        ),
        ("the inflected cubics", inflected, None),
    ];
    for (what, cubics, path) in cases {
        let path = path.unwrap_or_else(|| chained(&cubics));
        let total: f64 = cubics.iter().map(|c| exact_length(c, 0.0, 1.0)).sum();
        for i in 0..25 {
            // The length as the pattern holds it.
            let length = f64::from((total * (f64::from(i) + 0.37) / 25.0) as f32);
            let style = |dashes: Vec<f32>| StrokeStyle {
                width: 2.0 * h as f32,
                dashes,
                ..StrokeStyle::default()
            };
            let ending = style(vec![length as f32, 1e4]);
            let starting = style(vec![0.0, length as f32, 1e4, 1e4]);
            let ends = outline(&path, &ending, &IDENTITY);
            let starts = outline(&path, &starting, &IDENTITY);
            let cut = exact_at(&cubics, length);
            cut_within(&ends, cut, h, false, margin)
                .unwrap_or_else(|u| panic!("{what}: a dash ending at {length} of {total}: {u}"));
            cut_within(&starts, cut, h, true, margin)
                .unwrap_or_else(|u| panic!("{what}: a dash starting at {length} of {total}: {u}"));
        }
    }
}

#[test]
fn dashes_a_long_path_by_the_sum_of_its_curves() {
    // A thousand curves that turn back twice each. What each length is off by
    // adds up along them, so the last dash's end tells the share each keeps.
    const COUNT: usize = 1000;
    let wave = |i: usize| {
        let x = 24.0 * i as f64;
        [
            [x, 0.0],
            [x + 18.0, 20.0],
            [x + 6.0, -20.0],
            [x + 24.0, 0.0],
        ]
    };
    let cubics: Vec<[V; 4]> = (0..COUNT).map(wave).collect();
    let length = exact_length(&cubics[0], 0.0, 1.0);
    let cut = exact_at(&cubics[COUNT - 1..], length * 0.3);
    let style = StrokeStyle {
        dashes: vec![(length * (COUNT as f64 - 0.7)) as f32, 1e6],
        ..style(Cap::Butt, Join::Round)
    };
    let ends = outline(&chained(&cubics), &style, &IDENTITY);
    cut_within(&ends, cut, 1.0, false, TOLERANCE + 0.01).unwrap();
}

#[test]
fn measures_parts_within_the_tolerance_of_dashes() {
    // Arcs of up to an eighth of a turn, 0,3 to 10⁴ in radius; a wave; and one
    // along whose way the speed changes most.
    let mut cubics: Vec<[V; 4]> = [0.3, 8.0, 300.0, 1e4]
        .into_iter()
        .flat_map(|radius| [0.1, 0.4, PI / 4.0].map(|angle| arc(radius, angle)))
        .collect();
    cubics.extend([
        [[0.0, 0.0], [10.0, 6.0], [20.0, 0.0], [30.0, 6.0]],
        [[0.0, 0.0], [0.1, 0.0], [30.0, 0.0], [60.0, 30.0]],
    ]);
    for c in cubics {
        let [a, b, d, e] = c;
        let part = Part {
            a,
            e,
            p: super::sub(b, a),
            r: super::sub(d, b),
            q: super::sub(e, d),
            ..Part::dot(a, [1.0, 0.0], false)
        };
        let whole = exact_length(&c, 0.0, 1.0);
        for error in [1.0 / 16.0, 1.0 / 1024.0] {
            let most = error + whole / f64::from(1 << 20);
            let length = part.length(error);
            assert!((length - whole).abs() <= most, "{c:?}: {length}");
            for share in [0.01, 0.3, 0.77] {
                let t = part.after(share * length, length, error);
                let off = exact_length(&c, 0.0, t) - share * length;
                assert!(off.abs() <= 2.0 * most, "{c:?} at {t}: {off}");
            }
        }
    }
}

#[test]
fn gives_an_empty_outline_for_degenerate_input() {
    let line = polyline(&[[0.0, 0.0], [10.0, 0.0]]);
    let butt = style(Cap::Butt, Join::Miter);
    let none = |path: &[Command], style: &StrokeStyle, transform: &Transform| {
        let (trace, _) = traced(path, style, transform);
        assert_eq!(trace.eights().len(), 0);
    };
    for width in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        let style = StrokeStyle {
            width,
            ..butt.clone()
        };
        none(&line, &style, &IDENTITY);
    }
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        none(&polyline(&[[0.0, 0.0], [bad, 0.0]]), &butt, &IDENTITY);
        none(&line, &butt, &[1.0, 0.0, 0.0, 1.0, bad, 0.0]);
    }
    // A transform that is not invertible collapses the stroke.
    for singular in [[1.0, 2.0, 2.0, 4.0, 0.0, 0.0], [0.0; 6]] {
        for non_scaling in [false, true] {
            let style = StrokeStyle {
                non_scaling,
                ..butt.clone()
            };
            none(&line, &style, &singular);
        }
    }
    // Nothing to stroke.
    none(&[], &butt, &IDENTITY);
    none(&[Command::Close], &butt, &IDENTITY);
}

#[test]
fn dashes_a_coastline_of_many_curves() {
    // A map may hold a coastline or border in one path: cubics 1 and 10 long
    // that turn back twice each, and gentle waves of 5.
    let bays = |size: f32, count: usize| {
        let mut path = vec![Command::Move([0.0; 2])];
        let mut last = [0.0; 2];
        for i in 0..count {
            let up = if i % 2 == 0 { size } else { -size };
            let end = [(i % 50) as f32 * size / 10.0, last[1] + 0.3 * up];
            path.push(Command::Cubic(
                [last[0] + 0.3 * size, last[1] + 0.4 * up],
                [end[0] - 0.2 * size, end[1] + 0.5 * size],
                end,
            ));
            last = end;
        }
        path
    };
    let wave = |i: usize| {
        let x = (i % 200) as f32 * 5.0;
        let up = if i.is_multiple_of(2) { 1.0 } else { -1.0 };
        let y = (i / 200) as f32;
        let [c, d] = [1.0, 2.0].map(|k| [x + k * 5.0 / 3.0, y + up]);
        Command::Cubic(c, d, [x + 5.0, y])
    };
    let mut waves = vec![Command::Move([0.0; 2])];
    waves.extend((0..65_783).map(wave));
    for (path, dashes) in [
        (bays(1.0, 40_237), [4.0, 2.0]),
        (bays(10.0, 20_480), [40.0, 20.0]),
        (waves, [6.0, 3.0]),
    ] {
        let style = StrokeStyle {
            width: 1.0,
            ..dashed(&dashes, 0.0)
        };
        assert!(!outline(&path, &style, &IDENTITY).is_empty());
    }
}

#[test]
fn drops_zero_length_segments_and_opens_subpaths_as_svg_does() {
    let butt = style(Cap::Butt, Join::Miter);
    let expected = drawn_as(&corner(), &butt);
    let repeated = [
        Command::Move([0.0, 0.0]),
        Command::Line([10.0, 0.0]),
        Command::Line([10.0, 0.0]),
        Command::Quad([10.0, 0.0], [10.0, 0.0]),
        Command::Cubic([10.0, 0.0], [10.0, 0.0], [10.0, 0.0]),
        Command::Line([10.0, 10.0]),
    ];
    assert_eq!(drawn_as(&repeated, &butt), expected);
    // A drawing command without a move starts at the origin of user space,
    // in device space as well for a non-scaling stroke.
    assert_eq!(drawn_as(&repeated[1..], &butt), expected);
    let moved = [1.0, 0.0, 0.0, 1.0, 100.0, 100.0];
    for non_scaling in [false, true] {
        let style = StrokeStyle {
            non_scaling,
            ..butt.clone()
        };
        let line = outline(&[Command::Line([10.0, 0.0])], &style, &moved);
        assert_covers(
            &line,
            &[&[[100.0, 99.0], [110.0, 99.0], [110.0, 101.0], [100.0, 101.0]]],
        );
    }
    // After a close, one starts at the closed subpath's start.
    let after = [
        Command::Move([5.0, 5.0]),
        Command::Line([10.0, 5.0]),
        Command::Close,
        Command::Line([5.0, 10.0]),
    ];
    let strokes = drawn_as(&after, &butt);
    assert_eq!(strokes.len(), 3);
    assert_covers(
        &strokes[2..].to_vec(),
        &[&[[4.0, 5.0], [6.0, 5.0], [6.0, 10.0], [4.0, 10.0]]],
    );
    // A close of no subpath draws nothing.
    let twice = [after[0], after[1], Command::Close, Command::Close];
    assert_eq!(drawn_as(&twice, &butt), strokes[..2]);
}

#[test]
fn takes_no_more_than_its_room() {
    // A tolerance finer than what 64-bit points can show is raised to their
    // precision, and halving is capped, so a circle drawn 10³⁰ times as large
    // stays bounded.
    let (_, path) = circle([12.0, 10.0], 8.0);
    let round = style(Cap::Round, Join::Round);
    let huge = [1e30, 0.0, 0.0, 1e30, 0.0, 0.0];
    let count = curves(&traced(&path, &round, &huge).0).len();
    assert!((32..=2048).contains(&count), "{count}");

    // The work counts what draws nothing too: a line 1.000 long dotted by
    // zero-length butt dashes every unit, its 2 commands, 2 dash lengths, and 1
    // part, and the 1.000 dots and 999 gaps.
    let line = polyline(&[[0.0, 0.0], [1000.0, 0.0]]);
    let dots = |cap: Cap, gap: f32| StrokeStyle {
        width: 0.1,
        dashes: vec![0.0, gap],
        ..style(cap, Join::Miter)
    };
    let (_, work) = traced(&line, &dots(Cap::Butt, 1.0), &IDENTITY);
    assert_eq!(work, 2 + 2 + 1 + 1000 + 999);
    // Undashed, its part and that's 4 curves.
    let butt = style(Cap::Butt, Join::Miter);
    assert_eq!(traced(&line, &butt, &IDENTITY).1, 2 + 1 + 4);

    // A stroke takes as much as it needs, and with less it stops soon after, or
    // before a part whose dashes alone would pass it.
    let within = |path: &[Command], style: &StrokeStyle, most: u64| {
        let room = Room {
            work: most,
            ..Room::ALL
        };
        let (trace, work) = traced_in(path, style, &IDENTITY, &room).unwrap();
        assert_eq!(work > most, trace.eights().is_empty());
        assert!(work <= most.max(path.len() as u64) + 100, "{work}");
        work
    };
    // A path of 2.000 parts of corners.
    let corners: Vec<[f32; 2]> = (0..2000)
        .map(|i| [i as f32, 10.0 * (i % 2) as f32])
        .collect();
    let corners = polyline(&corners);
    let squares = dots(Cap::Square, 0.25);
    for (path, style) in [(&corners, &butt), (&corners, &squares), (&line, &squares)] {
        let (_, whole) = traced(path, style, &IDENTITY);
        for most in [0, 1, whole / 3, whole - 1] {
            assert!(within(path, style, most) > most);
        }
        assert_eq!(within(path, style, whole), whole);
    }
    // A subpath 10³⁰ long dotted every 1,2 units.
    let hostile = [
        Command::Move([0.0, 0.0]),
        Command::Quad([34.4, 1e30], [-46.0, 36.9]),
    ];
    let dotted = StrokeStyle {
        width: 7.7,
        dashes: vec![0.0, 1.2],
        non_scaling: true,
        ..style(Cap::Round, Join::Bevel)
    };
    within(&hostile, &dotted, 1 << 20);
    // One that has bytes for half of the corners.
    let (whole, _) = traced(&corners, &butt, &IDENTITY);
    let room = |bytes: usize| Room { bytes, ..Room::ALL };
    let bytes = size_of_val(whole.eights());
    assert!(traced_in(&corners, &butt, &IDENTITY, &room(bytes)).is_ok());

    // Real strokes need little: a 24 px icon's circle, and an SVG stroke of 10⁵
    // segments.
    let count = |path: &[Command]| self::curves(&traced(path, &round, &IDENTITY).0).len();
    let icon = count(&circle([12.0, 12.0], 10.0).1);
    let segments: Vec<[f32; 2]> = (0..100_000)
        .map(|i| [i as f32 * 0.01, (i as f32 * 0.37).sin() * 3.0])
        .collect();
    let svg = count(&polyline(&segments));
    assert!(
        icon <= 16 && (100_000..600_000).contains(&svg),
        "{icon} {svg}"
    );
}

#[test]
fn strokes_a_path_however_long() {
    // Some 2²⁰ corners, whose sides alone are 2²¹ curves, of a coast that goes to
    // and fro 8 high, on for 2.048 px and back 16 higher, and so on.
    const LONG: usize = (1 << 20) + 4096;
    const PASS: usize = 2 * 2048;
    let point = |i: usize| {
        let (row, along) = (i / PASS, i % PASS);
        let along = if row % 2 == 0 {
            along
        } else {
            PASS - 1 - along
        };
        [
            0.5 * along as f32,
            16.0 * row as f32 + 4.0 + 8.0 * (i % 2) as f32,
        ]
    };
    let points: Vec<[f32; 2]> = (0..LONG).map(point).collect();
    let (path, style) = (polyline(&points), style(Cap::Butt, Join::Bevel));
    // A picture of it 64 px wide, at the end of its 201st pass, with the place for
    // what is there alone.
    const SIDE: usize = 64;
    let to = [1.0, 0.0, 0.0, 1.0, -2008.0, -3192.0];
    let room = Room {
        area: [0.0, 0.0, SIDE as f64, SIDE as f64],
        bytes: 4 << 20,
        work: u64::MAX,
    };
    let area = Raster {
        x: 0,
        y: 0,
        width: SIDE as u32,
        height: SIDE as u32,
    };
    let draw = |path: &[Command], room: &Room| {
        let (mut shape, mut out) = (Drawn::default(), vec![0; SIDE * SIDE]);
        let (mut trace, work) = traced_in(path, &style, &to, room)?;
        assert!(shape.set_pixels(&mut trace, FillRule::NonZero, room.bytes));
        Drawer::default().fill(Kernel::chosen(), &shape, &area, &mut out, SIDE);
        Ok((out, work))
    };
    let ((drawn, work), peak) = peak_while(|| draw(&path, &room).unwrap());
    assert!(work > 1 << 21, "{work}");
    assert!(peak < 16 << 20, "{peak}");
    // As the passes there alone draw.
    let near = polyline(&points[196 * PASS..206 * PASS]);
    let (expected, _) = draw(&near, &room).unwrap();
    assert!(drawn == expected);
    assert!(drawn.contains(&255) && drawn.contains(&0));
    // All of it takes more bytes.
    let all = Room {
        area: Room::ALL.area,
        ..room
    };
    assert_eq!(draw(&path, &all), Err(TooLarge));
}

/// A xorshift generator.
struct Random(u64);

impl Random {
    /// O(1).
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// O(1).
    fn below(&mut self, bound: u64) -> u64 {
        self.next() % bound
    }

    /// A value in [−`range`, `range`]. O(1).
    fn within(&mut self, range: f32) -> f32 {
        (self.below(1 << 24) as f32 / (1 << 23) as f32 - 1.0) * range
    }

    /// One in [−`range`, `range`], or one time in 200 an extreme: 0, a huge
    /// or tiny magnitude, an infinity, or NaN. O(1).
    fn value(&mut self, range: f32) -> f32 {
        match self.below(1000) {
            0 => 0.0,
            1 => 1e30,
            2 => -1e-30,
            3 => f32::INFINITY,
            4 => f32::NAN,
            _ => self.within(range),
        }
    }

    fn point(&mut self, range: f32) -> [f32; 2] {
        [self.value(range), self.value(range)]
    }
}

#[test]
fn strokes_random_paths_and_styles_within_their_room() {
    let mut random = Random(0x9e37_79b9_7f4a_7c15);
    let mut drawn = 0;
    for iteration in 0..3000 {
        let mut path = Vec::new();
        for _ in 0..random.below(12) {
            path.push(match random.below(6) {
                0 => Command::Move(random.point(50.0)),
                1 => Command::Line(random.point(50.0)),
                2 => Command::Quad(random.point(50.0), random.point(50.0)),
                3 => Command::Cubic(random.point(50.0), random.point(50.0), random.point(50.0)),
                4 => Command::Close,
                // A repeat of the current point, a zero-length segment.
                _ => match path.last() {
                    Some(&Command::Line(p) | &Command::Move(p)) => Command::Line(p),
                    _ => Command::Close,
                },
            });
        }
        let caps = [Cap::Butt, Cap::Square, Cap::Round];
        let joins = [Join::Miter, Join::Round, Join::Bevel];
        let dashes = (0..random.below(5))
            .map(|_| random.value(10.0).abs())
            .collect();
        let style = StrokeStyle {
            width: random.value(8.0).abs(),
            cap: caps[random.below(3) as usize],
            join: joins[random.below(3) as usize],
            miter_limit: random.value(10.0),
            dashes,
            dash_offset: random.value(20.0),
            non_scaling: random.below(2) == 0,
        };
        let transform = [
            random.value(4.0),
            random.value(1.0),
            random.value(1.0),
            random.value(4.0),
            random.value(100.0),
            random.value(100.0),
        ];
        let room = Room {
            work: 1 << 20,
            ..Room::ALL
        };
        let (trace, work) = traced_in(&path, &style, &transform, &room).unwrap();
        let curves = curves(&trace);
        drawn += usize::from(!curves.is_empty());
        assert!(work <= room.work + 100, "iteration {iteration}: {work}");
        assert!(curves.len() as u64 <= work, "iteration {iteration}");
        // Where all are finite, they close.
        if work <= room.work
            && curves
                .iter()
                .all(|c| c.0.as_flattened().iter().all(|v| v.is_finite()))
        {
            outline(&path, &style, &transform);
        }
    }
    // Most inputs stroke something rather than stopping at a check.
    assert!(drawn > 1500, "{drawn}");
}

/// Checks that `count` random strokes cover each pixel within an 8th, two
/// edges a tolerance off, of what they do by definition, and wind one way
/// round: up to three subpaths of up to five segments across 36 px, some of
/// their points on the last one, straight above it, or near it, 0,3 to 20
/// wide, a quarter of them dashed, a third under a random transform. O(as for
/// [`covered`]) a stroke.
fn sweep_random_strokes(count: usize) {
    const SIDE: usize = 48;
    const POINTS: usize = 16;
    let mut random = Random(0x9e37_79b9_7f4a_7c15);
    for _ in 0..count {
        let mut last = [24.0f32; 2];
        let mut point = |random: &mut Random| {
            let place = |random: &mut Random| 24.0 + random.within(18.0);
            last = match random.below(12) {
                0 => last,
                1 => last.map(|v| v + random.within(0.5)),
                2 => [last[0], place(random)],
                _ => [place(random), place(random)],
            };
            last
        };
        let mut path = Vec::new();
        for _ in 0..=random.below(3) {
            path.push(Command::Move(point(&mut random)));
            for _ in 0..=random.below(5) {
                let mut next = || point(&mut random);
                let points = [next(), next(), next()];
                path.push(match random.below(3) {
                    0 => Command::Line(points[2]),
                    1 => Command::Quad(points[1], points[2]),
                    _ => Command::Cubic(points[0], points[1], points[2]),
                });
            }
            if random.below(3) == 0 {
                path.push(Command::Close);
            }
        }
        let dashes = match random.below(4) {
            0 => (0..=random.below(3))
                .map(|_| random.within(8.0).abs())
                .collect(),
            _ => Vec::new(),
        };
        let style = StrokeStyle {
            width: 2.45 * random.within(2.1).exp(),
            cap: [Cap::Butt, Cap::Round, Cap::Square][random.below(3) as usize],
            join: [Join::Miter, Join::Round, Join::Bevel][random.below(3) as usize],
            miter_limit: 1.0 + random.within(9.0).abs(),
            dashes,
            dash_offset: random.within(5.0),
            non_scaling: false,
        };
        let [a, b, c, d] = [(); 4].map(|()| random.within(1.2));
        let turned = [a, b, c, d, 24.0 - 24.0 * (a + c), 24.0 - 24.0 * (b + d)];
        let transform = [turned, IDENTITY, IDENTITY][random.below(3) as usize];
        let actual = outline(&path, &style, &transform);
        // Each pixel by 16 × 16 points.
        let step = 1.0 / POINTS as f64;
        let count = [SIDE * POINTS; 2];
        let start = [step * 0.4937; 2];
        let windings = windings(&actual, start, step, count);
        assert!(one_way(&windings), "{path:?} {style:?} {transform:?}");
        let expected = covered(&swept(&path, &style, &transform), start, step, count);
        let mut off = vec![0i32; SIDE * SIDE];
        for (i, (&actual, &expected)) in windings.iter().zip(&expected).enumerate() {
            let [x, y] = [i % count[0], i / count[0]].map(|k| k / POINTS);
            off[y * SIDE + x] += i32::from(actual != 0) - i32::from(expected);
        }
        let most = off.iter().map(|off| off.abs()).max().unwrap();
        let share = f64::from(most) / (POINTS * POINTS) as f64;
        assert!(share <= 0.125, "{share}: {path:?} {style:?} {transform:?}");
        // Drawn, each pixel is as light as it is covered.
        let area = Raster {
            x: 0,
            y: 0,
            width: SIDE as u32,
            height: SIDE as u32,
        };
        let drawn = drawn(&path, &style, &transform, &area);
        let mut covered = vec![0i32; SIDE * SIDE];
        for (i, &expected) in expected.iter().enumerate() {
            let [x, y] = [i % count[0], i / count[0]].map(|k| k / POINTS);
            covered[y * SIDE + x] += i32::from(expected);
        }
        for (i, (&drawn, &covered)) in drawn.iter().zip(&covered).enumerate() {
            let off = f64::from(drawn) / 255.0 - f64::from(covered) / (POINTS * POINTS) as f64;
            let at = [i % SIDE, i / SIDE];
            assert!(
                off.abs() <= 0.125,
                "{off} at {at:?}: {path:?} {style:?} {transform:?}"
            );
        }
    }
}

#[test]
fn covers_random_strokes_as_defined() {
    sweep_random_strokes(100);
}

#[test]
#[ignore = "sweeps 3.000 strokes: see docs/testing.md"]
fn covers_many_random_strokes_as_defined() {
    sweep_random_strokes(3000);
}

#[test]
fn holds_nothing_but_the_curves_it_gives() {
    // Many subpaths of a point, or of a line; and one of many curves smaller than
    // the tolerance, each a turn all the way round.
    let at = |i: usize| [(i % 512) as f32, (i / 512) as f32];
    let mut dots = Vec::new();
    let mut dashes = Vec::new();
    for i in 0..1 << 16 {
        let p = at(i);
        dots.extend([Command::Move(p), Command::Close]);
        dashes.extend([Command::Move(p), Command::Line([p[0] + 0.5, p[1]])]);
    }
    let mut loops = vec![Command::Move([0.0, 0.0])];
    loops.extend((0..1 << 16).map(|_| Command::Cubic([0.0, 1e-3], [0.0, 1e-3], [0.0, 0.0])));
    for path in [&dots, &dashes, &loops] {
        for cap in [Cap::Butt, Cap::Round] {
            let style = StrokeStyle {
                width: 0.5,
                cap,
                ..StrokeStyle::default()
            };
            let ((trace, _), peak) = peak_while(|| traced(path, &style, &IDENTITY));
            // Each eight curves take 256 bytes and their numbers 32. A list that
            // grows holds both what it held and up to twice what it needs.
            let most = 3 * (trace.eights().len() + 1) * (256 + 32);
            assert!(peak <= most, "{cap:?} caps: {peak} bytes of {most}");
        }
    }
}
