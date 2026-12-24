//! Tests of the stroker, most against the stroke as it is defined ([`swept`]).

mod swept;

use super::line::Node;
use super::*;
use crate::outline::IDENTITY;
use crate::raster::{Figure, FillRule, Raster, cells::Rasterizer};
use crate::test_memory::peak_while;
use std::f64::consts::PI;
use swept::swept;

/// Polygons whose nonzero winding is a shape.
type Shape = Vec<Vec<V>>;

/// The tolerance most tests stroke within.
const TOLERANCE: f64 = 1.0 / 16.0;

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

/// The outline [`stroke`] makes, `None` past a limit or for input that
/// strokes nothing. O(as for [`stroke`]).
fn outline(
    path: &[Command],
    style: &StrokeStyle,
    transform: &Transform,
    tolerance: f64,
) -> Option<Shape> {
    let mut strokes = Strokes::default();
    let (after, _) = strokes.outline(path, style, &transform.map(f64::from), [1.0; 2], tolerance);
    let after = after?;
    let Sides { points, ends, .. } = strokes.sides;
    let mut from = 0;
    let polygon = |&end: &usize| {
        let polygon = points[from..end].iter().map(|&p| map(&after, p)).collect();
        from = end;
        polygon
    };
    Some(ends.iter().map(polygon).collect())
}

/// The coverage of the pixels `path` takes. O(as for [`Path::figure`] and
/// [`Figure::draw`]).
fn coverage(path: &Path) -> Vec<u8> {
    let Raster { width, height, .. } = path.raster(1.0);
    let mut figure = Figure::default();
    path.figure(
        FillRule::NonZero,
        1.0,
        width.max(height) as f32,
        &mut figure,
    )
    .expect("its fill keeps within the limit");
    let mut out = vec![0; (width * height) as usize];
    figure.draw(&mut Rasterizer::default(), &mut out, width as usize);
    out
}

/// The outline of a stroke within [`TOLERANCE`], on the raster as it is.
fn drawn_as(path: &[Command], style: &StrokeStyle) -> Shape {
    outline(path, style, &IDENTITY, TOLERANCE).unwrap()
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

/// The unit vector along `v`, which is not zero.
fn unit(v: V) -> V {
    direction(v).unwrap()
}

/// `shape` in f32, as a [`Path`] takes it. O(p).
fn narrowed(shape: &Shape) -> Vec<Vec<[f32; 2]>> {
    let narrow = |p: &V| p.map(|v| v as f32);
    shape
        .iter()
        .map(|p| p.iter().map(narrow).collect())
        .collect()
}

/// Checks that the polygons `actual` cover what `expected` do. O(as for
/// [`apart`]).
fn assert_covers(actual: &Shape, expected: &[&[V]]) {
    let expected: Shape = expected.iter().map(|polygon| polygon.to_vec()).collect();
    if let Some(fault) = apart(actual, &expected, 0.1, 1e-4) {
        panic!("{fault}: {actual:?} for {expected:?}");
    }
}

/// Checks that the stroke of `path` lies within the tolerance of the one by
/// its definition, both ways. O(as for [`apart`]).
fn assert_swept(path: &[Command], style: &StrokeStyle, transform: &Transform) {
    let actual = outline(path, style, transform, TOLERANCE).unwrap();
    let expected = swept(path, style, transform);
    if let Some(fault) = apart(&actual, &expected, 0.1, TOLERANCE + 1e-3) {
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
    let (path, _) = stroke(&path, &style, &IDENTITY, TOLERANCE);
    let raster = path.raster(1.0);
    let at = (13 - raster.y) * raster.width as i32 + 34 - raster.x;
    assert_eq!(coverage(&path)[at as usize], 255);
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
    let turned = outline(&origin, &square, &rotation, TOLERANCE).unwrap();
    let far = 2f64.sqrt();
    assert_covers(
        &turned,
        &[&[[far, 0.0], [0.0, far], [-far, 0.0], [0.0, -far]]],
    );
    let fixed = StrokeStyle {
        non_scaling: true,
        ..square
    };
    let device = outline(&origin, &fixed, &rotation, TOLERANCE).unwrap();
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
    // A pattern of more steps than the limit gives an empty outline; 81.920
    // steps, 40.960 dashes, are within it.
    let steps = |dashes: &[f32]| outline(&line, &dashed(dashes, 0.0), &IDENTITY, TOLERANCE);
    assert_eq!(steps(&[1e-6, 1e-6]), None);
    assert_eq!(steps(&[1.0 / 8192.0; 2]).unwrap().len(), 40_960);
    // Dashes of zero length with butt caps draw nothing, past the limit or
    // within it.
    assert_eq!(steps(&[0.0, 1e-6]), None);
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
    let mut path = drawn(&[[0.0, 0.0], [30.0, -30.0], [30.0, 30.0], [0.0, 0.0]]);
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
            outline(path, &style, &wide, TOLERANCE).unwrap()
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
fn flattens_within_the_tolerance_over_the_largest_stretch() {
    let shear = [1.0, 0.0, 1.0, 1.0, 0.0, 0.0];
    // (1 + √5) / 2, the golden ratio, stretches the shear's unit circle
    // most.
    assert!((largest_stretch(&shear) - (1.0 + 5f64.sqrt()) / 2.0).abs() < 1e-6);
    assert_eq!(largest_stretch(&[8.0, 0.0, 0.0, 1.0, 0.0, 0.0]), 8.0);
    assert_eq!(largest_stretch(&[0.0, -3.0, 2.0, 0.0, 5.0, 5.0]), 3.0);
    // A half circle of radius 1 at 1/4 is 3 lines; at 1/32, 2 acos(31/32) ≈
    // 0,501 radians a line, 7.
    let path = polyline(&[[0.0, 0.0], [10.0, 0.0]]);
    let round = style(Cap::Round, Join::Miter);
    let points = |t: &Transform| outline(&path, &round, t, 0.25).unwrap()[0].len();
    assert_eq!(points(&IDENTITY), 4 + 2 * 2);
    assert_eq!(points(&[8.0, 0.0, 0.0, 8.0, 0.0, 0.0]), 4 + 2 * 6);
    assert_eq!(points(&[8.0, 0.0, 0.0, 1.0, 0.0, 0.0]), 4 + 2 * 6);
    assert_eq!(points(&[1.0, 0.0, 0.0, 8.0, 0.0, 0.0]), 4 + 2 * 6);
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
        let (path, _) = stroke(&polyline(&[a, b]), &stroked, &IDENTITY, 0.25);
        assert!(path.overlap());
        let (raster, coverage) = (path.raster(1.0), coverage(&path));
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
    let tolerance = 1.0 / 16.0;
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
                let contours = outline(&path, &style, &transform, tolerance).unwrap();
                assert_offsets_within(&cubics, &style, &transform, tolerance, &contours);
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
        let contours = outline(&path, &style, &transform, tolerance).unwrap();
        assert_offsets_within(&cubics, &style, &transform, tolerance, &contours);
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
fn drawn(c: &[V; 4]) -> Vec<Command> {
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
        let solid = drawn_as(&drawn(&cubics[0]), &whole);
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
        (drawn(&cusp), 2.0),
        (drawn(&cusp.map(|p| scale(p, 1.1))), 2.0),
        (drawn(&bend), 2.0),
        (circle([0.0, 0.0], 2.0).1, 10.0),
    ];
    for (radius, angle, widths) in [
        (1.0, PI / 2.0, &[4.0, 8.0][..]),
        (2.0, PI / 2.0, &[6.0, 10.0, 16.0]),
        (3.0, PI / 2.0, &[8.0]),
        (2.0, PI * 5.0 / 6.0, &[4.8, 10.0]),
    ] {
        cases.extend(widths.iter().map(|&w| (drawn(&arc(radius, angle)), w)));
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
            .map(|(&a, &b)| length(sub(b, a)))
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
fn turns_a_corner_in_one_point_of_each_side() {
    // Both sides of a square that miters, and the inner one where its joins
    // round, but not under a pen wider than the square, whose inner sides do
    // not reach each other.
    let points = |width: f32, join: Join| -> Vec<usize> {
        let style = StrokeStyle {
            width,
            ..style(Cap::Butt, join)
        };
        drawn_as(&square(), &style).iter().map(Vec::len).collect()
    };
    assert_eq!(points(9.9, Join::Miter), [4, 4]);
    assert!(points(9.9, Join::Round).contains(&4));
    assert!(!points(10.1, Join::Miter).contains(&4));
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
            let tolerance = f64::from(zoom * zoom) * TOLERANCE;
            let shape = outline(&path, &style, &transform, tolerance).unwrap();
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
            assert_swept(&drawn(&c), &style, &IDENTITY);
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
        let mut path = drawn(&c);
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
    let tolerance = 1.0 / 16.0;
    let margin = tolerance + 0.01;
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
            let ends = outline(&path, &ending, &IDENTITY, tolerance).unwrap();
            let starts = outline(&path, &starting, &IDENTITY, tolerance).unwrap();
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
    let ends = outline(&chained(&cubics), &style, &IDENTITY, TOLERANCE).unwrap();
    cut_within(&ends, cut, 1.0, false, TOLERANCE + 0.01).unwrap();
}

#[test]
fn measures_curves_within_a_share_of_the_tolerance() {
    // Each length as dashes take it within its share of a quarter of the
    // tolerance of the curve's own, in a path of 2 to 2²⁰ commands, and the
    // length to a parameter a cut takes within 2⁻²⁰ of it more, of a whole
    // curve and of parts: on circles of radius 0,005 to 10⁴; needle-sharp
    // parabolas, whose speed nearly vanishes as they turn back, and a milder
    // one; cubics with inflections; a cusp, and near-cusps, looped and not; a
    // loop smaller than the tolerance; a cubic along a line, which turns back
    // twice, its speed vanishing there; and one that turns back where its
    // handle lies on its end, whose rules agree by chance.
    let near = TOLERANCE / (1u32 << 20) as f64;
    let mut curves: Vec<[V; 4]> = Vec::new();
    for radius in [0.005, 0.3, 8.0, 1e4] {
        curves.extend(circle([0.0, 0.0], radius).0);
    }
    for (control, end) in [
        ([5.0, 1e5], [10.0, 3e4]),
        ([-7.0, 3e4], [10.0, -2e3]),
        ([23.0, 2e5], [10.0, 7e4]),
        ([5.0, 100.0], [10.0, 0.0]),
    ] {
        let third = |p: V| add(p, scale(sub(control, p), 2.0 / 3.0));
        curves.push([[0.0, 0.0], third([0.0, 0.0]), third(end), end]);
    }
    curves.extend([
        [[0.0, 0.0], [10.0, 10.0], [0.0, 10.0], [10.0, 20.0]],
        [[0.0, 0.0], [5.0, 20.0], [5.0, -20.0], [10.0, 0.0]],
        [[-10.0, 0.0], [10.0, 10.0], [-10.0, 10.0], [10.0, 0.0]],
        [[-10.0, 0.0], [10.0, 10.1], [-10.0, 10.0], [10.0, 0.0]],
        [[-10.0, 0.0], [10.0, 9.999], [-10.0, 10.0], [10.0, 0.0]],
        [[0.0, 0.0], [0.2, 0.2], [-0.1, 0.2], [0.1, 0.0]],
        [[0.0, 0.0], [100.0, 0.0], [-100.0, 0.0], [1.0, 0.0]],
        [[24.0, 16.24], [24.0, 13.52], [24.0, 37.61], [24.0, 37.61]],
    ]);
    for c in &curves {
        let segment = Segment::cubic(*c).unwrap();
        for commands in [2, 16, 1 << 10, 1 << 20] {
            let error = TOLERANCE / 4.0 / f64::from(commands);
            let (mut end, mut count) = (0.0, 0);
            segment.measure(error, |span, whole| {
                let start = end;
                end += whole;
                count += 1;
                let off = end - exact_length(c, 0.0, span[1]);
                assert!(off.abs() <= error, "{c:?} to {}: {off}", span[1]);
                let mut place = (span[0], 0.0);
                for part in [0.1, 0.5, 0.93] {
                    let steps;
                    (place, steps) = segment.after(span, place, part * whole, near);
                    let off = exact_length(c, 0.0, place.0) - (start + part * whole);
                    assert!(off.abs() <= error + near, "{c:?} at {}: {off}", place.0);
                    assert!(steps <= 64);
                }
                true
            });
            assert!((2..=258).contains(&count), "{c:?}: {count}");
        }
    }
}

#[test]
fn gives_an_empty_outline_for_degenerate_input() {
    let line = polyline(&[[0.0, 0.0], [10.0, 0.0]]);
    let butt = style(Cap::Butt, Join::Miter);
    let none = |path: &[Command], style: &StrokeStyle, transform: &Transform, tolerance| {
        assert_eq!(outline(path, style, transform, tolerance), None);
        let (path, _) = stroke(path, style, transform, tolerance);
        assert_eq!(path.raster(1.0).width, 0);
        assert!(path.overlap());
    };
    for width in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        let style = StrokeStyle {
            width,
            ..butt.clone()
        };
        none(&line, &style, &IDENTITY, 0.25);
    }
    for tolerance in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        none(&line, &butt, &IDENTITY, tolerance);
    }
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        none(&polyline(&[[0.0, 0.0], [bad, 0.0]]), &butt, &IDENTITY, 0.25);
        none(&line, &butt, &[1.0, 0.0, 0.0, 1.0, bad, 0.0], 0.25);
    }
    // A transform that is not invertible collapses the stroke.
    for singular in [[1.0, 2.0, 2.0, 4.0, 0.0, 0.0], [0.0; 6]] {
        for non_scaling in [false, true] {
            let style = StrokeStyle {
                non_scaling,
                ..butt.clone()
            };
            none(&line, &style, &singular, 0.25);
        }
    }
    // Points that overflow f32 in device space make no path.
    let far = polyline(&[[0.0, 0.0], [1e10, 0.0]]);
    let huge = [1e30, 0.0, 0.0, 1e30, 0.0, 0.0];
    let (path, _) = stroke(&far, &butt, &huge, 0.25);
    assert_eq!(path.raster(1.0).width, 0);
    // Nothing to stroke.
    for nothing in [&[][..], &[Command::Close]] {
        assert_eq!(outline(nothing, &butt, &IDENTITY, 0.25), Some(Vec::new()));
    }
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
        assert!(outline(&path, &style, &IDENTITY, TOLERANCE).is_some());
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
        let line = outline(&[Command::Line([10.0, 0.0])], &style, &moved, TOLERANCE);
        assert_covers(
            &line.unwrap(),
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
fn bounds_the_work_of_a_stroke() {
    // A tolerance finer than the outline's f32 points can show is raised to
    // their precision, so the circle stays a few thousand points.
    let (_, path) = circle([12.0, 10.0], 8.0);
    let round = style(Cap::Round, Join::Round);
    let count = |shape: Shape| shape.iter().map(Vec::len).sum::<usize>();
    let points = count(outline(&path, &round, &IDENTITY, 1e-30).unwrap());
    assert!((1000..20_000).contains(&points), "{points}");
    // Round caps of 800 strokes 10⁶ wide at 1/4 make about 2,52 × 10⁶
    // points, past the limit.
    let mut lines = Vec::new();
    for i in 0..800 {
        lines.extend(polyline(&[[0.0, i as f32], [1.0, i as f32]]));
    }
    let wide = StrokeStyle {
        width: 1e6,
        ..style(Cap::Round, Join::Miter)
    };
    assert_eq!(outline(&lines, &wide, &IDENTITY, 0.25), None);
    assert_eq!(
        outline(&lines[..200], &wide, &IDENTITY, 0.25).map(|c| c.len()),
        Some(100)
    );
    // So do round joins of a long zigzag 10⁶ wide, and round dots of a dense
    // dash pattern.
    let zigzag: Vec<[f32; 2]> = (0..20_000)
        .map(|i| [i as f32, (i % 2) as f32 * 10.0])
        .collect();
    let joined = StrokeStyle {
        width: 1e6,
        ..style(Cap::Butt, Join::Round)
    };
    assert_eq!(outline(&polyline(&zigzag), &joined, &IDENTITY, 0.25), None);
    let dots = StrokeStyle {
        width: 1e6,
        dashes: vec![0.0, 0.5],
        ..style(Cap::Round, Join::Miter)
    };
    let long = polyline(&[[0.0, 0.0], [10_000.0, 0.0]]);
    assert_eq!(outline(&long, &dots, &IDENTITY, 0.25), None);
    // A subpath 10³⁰ long dotted every 1,2 units takes more steps than the
    // limit.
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
    assert_eq!(outline(&hostile, &dotted, &IDENTITY, 0.01), None);
    // The work counts what draws nothing too: a line 1.000 long dotted by
    // zero-length butt dashes every unit, its 2 commands, 2 dash lengths, 1
    // length measured, the ends of 1.000 dots and 999 gaps, and one step to
    // find each of the gaps'.
    let line = polyline(&[[0.0, 0.0], [1000.0, 0.0]]);
    let (path, work) = stroke(&line, &dashed(&[0.0, 1.0], 0.0), &IDENTITY, 0.25);
    assert_eq!(path.raster(1.0).width, 0);
    assert_eq!(work, 2 + 2 + 1 + 1000 + 999 + 999);
    // Undashed, its 2 vertices and 4 outline points instead; past the points'
    // limit, the limit, after the steps to the dots that reach it.
    let butt = style(Cap::Butt, Join::Miter);
    assert_eq!(stroke(&line, &butt, &IDENTITY, 0.25).1, 2 + 2 + 4);
    let (_, work) = stroke(&long, &dots, &IDENTITY, 0.25);
    let steps = work - MAX_POINTS as u64;
    assert!((1000..3000).contains(&steps), "{steps}");

    // A pattern whose steps along a segment would not fit is refused before
    // any, and one whose steps along many would not, at the limit.
    let (_, work) = stroke(&line, &dashed(&[1e-4, 1e-4], 0.0), &IDENTITY, 0.25);
    assert_eq!(work, 2 + 2 + 1);
    let back = polyline(&[[0.0, 0.0], [800.0, 0.0], [0.0, 0.0]]);
    let (_, work) = stroke(&back, &dashed(&[0.0, 2e-3], 0.0), &IDENTITY, 0.25);
    assert!(
        (MAX_DASH_STEPS..MAX_DASH_STEPS + 10).contains(&work),
        "{work}"
    );

    // Real strokes sit far below the limit: a 24 px icon's circle, and an
    // SVG stroke of 10⁵ segments.
    let icon = count(drawn_as(&circle([12.0, 12.0], 10.0).1, &round));
    let segments: Vec<[f32; 2]> = (0..100_000)
        .map(|i| [i as f32 * 0.01, (i as f32 * 0.37).sin() * 3.0])
        .collect();
    let svg = count(drawn_as(&polyline(&segments), &round));
    assert!(icon < 100 && svg < 600_000, "{icon} {svg}");
    // A path of more vertices than the limit is not stroked, however thin,
    // nor dashed.
    let many: Vec<[f32; 2]> = (0..MAX_VERTICES + 2)
        .map(|i| [i as f32 * 0.01, (i % 2) as f32])
        .collect();
    let thin = |dashes: Vec<f32>| StrokeStyle {
        width: 0.01,
        dashes,
        ..style(Cap::Butt, Join::Bevel)
    };
    for style in [thin(Vec::new()), thin(vec![1e6, 1.0])] {
        assert_eq!(outline(&polyline(&many), &style, &IDENTITY, 0.25), None);
        assert!(outline(&polyline(&many[..1000]), &style, &IDENTITY, 0.25).is_some());
    }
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
fn strokes_random_paths_and_styles_within_its_limits() {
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
        let tolerance = f64::from(random.value(1.0).abs());
        let Some(contours) = outline(&path, &style, &transform, tolerance) else {
            continue;
        };
        drawn += usize::from(!contours.is_empty());
        let points: usize = contours.iter().map(Vec::len).sum();
        assert!(
            points <= MAX_POINTS,
            "iteration {iteration}: {points} points"
        );
        for contour in &contours {
            assert!(contour.len() >= 3, "iteration {iteration}");
            let finite = contour.iter().flatten().all(|v| v.is_finite());
            assert!(finite, "iteration {iteration}");
        }
        let path = Path::new(&narrowed(&contours), true);
        assert!(path.overlap());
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
    const POINTS: usize = 8;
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
        // None for the few whose dashes are too short to stroke.
        let Some(actual) = outline(&path, &style, &transform, TOLERANCE) else {
            continue;
        };
        // Each pixel by 8 × 8 points.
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
fn holds_its_vertices_by_need_however_many_subpaths() {
    // What docs/design.md gives a stroke's lists to hold at most: its
    // outline's points, and the largest subpath's vertices with a fold each.
    let points = MAX_POINTS * size_of::<V>();
    let vertices = MAX_VERTICES * (size_of::<Node>() + size_of::<V>());
    assert_eq!([points, vertices].map(|b| b >> 20), [32, 36]);
    let at = |i: usize| [(i % 512) as f32, (i / 512) as f32];
    // 2¹⁹ − 1 closed one-point subpaths.
    let mut dots = Vec::new();
    for i in 0..MAX_VERTICES - 1 {
        dots.extend([Command::Move(at(i)), Command::Close]);
    }
    // 2¹⁸ − 1 two-point ones, within the vertex limit.
    let mut dashes = Vec::new();
    for i in 0..MAX_VERTICES / 2 - 1 {
        let p = at(i);
        dashes.extend([Command::Move(p), Command::Line([p[0] + 0.5, p[1]])]);
    }
    // 2²⁰ curves smaller than the tolerance, each a turn all the way round.
    let mut loops = vec![Command::Move([0.0, 0.0])];
    loops.extend((0..1 << 20).map(|_| Command::Cubic([0.0, 1e-3], [0.0, 1e-3], [0.0, 0.0])));
    // A list that grows holds up to twice what it needs, and what it held
    // before besides; each dot is a polygon, whose end is held too.
    let ends = MAX_VERTICES * size_of::<usize>();
    for (name, path, cap, most) in [
        ("dots", &dots, Cap::Butt, 1 << 10),
        ("dots", &dots, Cap::Round, 3 * (points + ends)),
        ("dashes", &dashes, Cap::Butt, 3 * points),
        ("loops", &loops, Cap::Butt, 3 * vertices),
    ] {
        let style = StrokeStyle {
            width: 0.5,
            cap,
            ..StrokeStyle::default()
        };
        let (_, peak) = peak_while(|| stroke(path, &style, &IDENTITY, TOLERANCE));
        assert!(peak <= most, "{name}, {cap:?} caps: {peak} bytes");
    }
}
