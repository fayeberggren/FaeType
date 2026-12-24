use super::*;
use crate::raster::{close, cut};
use crate::shader::interpret::Random;
use crate::test_memory::peak_while;
use FillRule::{EvenOdd, NonZero};

#[path = "../../tests/common/winding.rs"]
mod winding;

/// `contours` as the union takes them. O(n) for n points and pieces.
fn polygons(contours: &[Vec<P>]) -> Polygons {
    let mut out = Polygons::default();
    for contour in contours {
        close(contour, &[contour.len()], |point| point, &mut out);
    }
    cut(&mut out, usize::MAX);
    out
}

/// A rectangle, whose left side rises.
fn rectangle([x0, y0, x1, y1]: [i32; 4]) -> Vec<P> {
    vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
}

/// The answer to `contours`, its lines checked against their windings
/// ([`winding::check`]). O(as there).
fn check(union: &mut Union, contours: &[Vec<P>], rule: FillRule) -> Answer {
    let whole = polygons(contours);
    let (answer, _) = union.lines(&whole, rule, u64::MAX);
    let own: Vec<[P; 2]> = (contours.iter())
        .flat_map(|points| (0..points.len()).map(|i| [points[i], points[(i + 1) % points.len()]]))
        .collect();
    let checked = |lines: &[[P; 2]]| {
        winding::check(&own, lines, |winding| match rule {
            NonZero => winding != 0,
            EvenOdd => winding % 2 != 0,
        })
    };
    let good = match answer {
        // Its windings are 1, or −1 and those of its edges turned round 1.
        Answer::Clean => {
            let back: Vec<[P; 2]> = own.iter().map(|&[a, b]| [b, a]).collect();
            checked(&own).or(checked(&back))
        }
        Answer::Lines => {
            let polylines = union.outline.contours();
            let lines: Vec<[P; 2]> = polylines
                .flat_map(|points| points.windows(2).map(|edge| [edge[0], edge[1]]))
                .collect();
            checked(&lines)
        }
        Answer::TooDear => Err("too dear".to_string()),
    };
    assert_eq!(good, Ok(()), "{answer:?} under {rule:?}: {contours:?}");
    answer
}

#[test]
fn gives_an_outline_that_fills_once_as_it_is() {
    let mut union = Union::default();
    let mut clean = |contours: &[Vec<P>]| check(&mut union, contours, NonZero) == Answer::Clean;
    let back = |rectangle: Vec<P>| rectangle.into_iter().rev().collect::<Vec<P>>();
    let ring = [
        rectangle([0, 0, 100, 100]),
        back(rectangle([20, 20, 80, 80])),
        rectangle([40, 40, 60, 60]),
    ];
    assert!(clean(&ring));
    assert!(clean(&ring.map(back)));
    // Side by side, and one on the other.
    assert!(clean(&[rectangle([0, 0, 9, 9]), rectangle([20, 0, 29, 9])]));
    assert!(clean(&[rectangle([0, 0, 9, 9]), rectangle([3, 9, 5, 20])]));
    // One that begins with a level edge between two that go on the same way.
    assert!(clean(&[vec![[1, 2], [3, 2], [2, 0], [0, 3]]]));
    // Nothing at all, and what has no area.
    assert!(clean(&[]));
    assert!(clean(&[vec![], vec![[5, 5]], vec![[0, 0], [9, 0]]]));
    // Apart, but one the other way round.
    assert!(!clean(&[
        rectangle([0, 0, 9, 9]),
        back(rectangle([20, 0, 29, 9]))
    ]));
}

#[test]
fn encloses_two_squares_that_overlap_once() {
    let mut union = Union::default();
    let squares = [rectangle([0, 0, 10, 10]), rectangle([5, 5, 15, 15])];
    assert_eq!(check(&mut union, &squares, NonZero), Answer::Lines);
    let mut lines: Vec<&[P]> = union.outline.contours().collect();
    lines.sort_unstable();
    // The sides inside end where they go in. Of the level edges, each comes
    // with the side before it.
    assert_eq!(
        lines,
        [
            &[[0, 0], [0, 10]][..],
            &[[5, 10], [5, 15]],
            &[[5, 15], [15, 15], [15, 5], [5, 5]],
            &[[10, 5], [10, 0], [0, 0]],
        ]
    );
    // Even-odd leaves the part they share empty.
    assert_eq!(check(&mut union, &squares, EvenOdd), Answer::Lines);
}

#[test]
fn puts_windings_right_where_chains_end_together() {
    // Four chains end at the height 38, the one's neighbours among them, and
    // leave two between which the winding is −1.
    let contour = [
        [-42, 30],
        [-12, 38],
        [12, 38],
        [-22, 16],
        [13, 41],
        [-35, 25],
        [-12, 38],
    ];
    // Two end left of a third just where that goes on as another.
    let triangles = [
        vec![[31, 18], [12, 24], [28, 12]],
        vec![[30, 1], [0, 13], [33, 18]],
    ];
    let mut union = Union::default();
    for contours in [&[contour.to_vec()][..], &triangles] {
        assert_eq!(check(&mut union, contours, NonZero), Answer::Lines);
    }
}

/// `n` places on a grid of `side` by `side` steps of `step`, moved by
/// `from`. O(n).
fn places(random: &mut Random, n: u64, side: [u64; 2], step: i32, from: P) -> Vec<P> {
    let mut at = |k: usize| random.below(side[k]) as i32 * step + from[k];
    (0..n).map(|_| [at(0), at(1)]).collect()
}

#[test]
fn fills_random_outlines_as_their_windings_do() {
    // Contours of a few places on grids of a few steps, which share points,
    // edges, and lines; flat and tall ones; and ones of any slope: each
    // through one union, near 0 and near the coordinate limit.
    let grids: [([u64; 2], i32); 9] = [
        ([3, 3], 1),
        ([4, 4], 7),
        ([6, 6], 256),
        ([7, 7], 700),
        ([5000, 8], 1),
        ([200_000, 5], 1),
        ([5, 200_000], 1),
        ([40, 40], 1),
        ([60_000, 60_000], 1),
    ];
    let (mut union, mut random) = (Union::default(), Random(0x9e37_79b9_7f4a_7c15));
    let mut clean = 0;
    for round in 0..9000 {
        let (side, step) = grids[round % grids.len()];
        let limit = (1 << 30) - 200_000;
        let from = [[0, 0], [limit, -(1 << 30)]][usize::from(random.below(8) == 0)];
        let mut contours: Vec<Vec<P>> = (0..=random.below(4))
            .map(|_| {
                let n = 1 + random.below(9);
                places(&mut random, n, side, step, from)
            })
            .collect();
        if random.below(4) == 0 {
            // One of them again, or back.
            let mut again = contours[0].clone();
            if random.below(2) == 0 {
                again.reverse();
            }
            contours.push(again);
        }
        let rule = [NonZero, EvenOdd][random.below(2) as usize];
        clean += usize::from(check(&mut union, &contours, rule) == Answer::Clean);
    }
    assert!((500..5000).contains(&clean), "{clean} of 9000 are clean");
}

#[test]
fn orders_many_edges_that_lie_on_each_other() {
    // Some 150 edges between 16 places. Of upright ones on each other none
    // lies left of the rest, so only their numbers order them: a sort of so
    // many panics where two are each before the other.
    let (mut union, mut random) = (Union::default(), Random(0x9e37_79b9_7f4a_7c15));
    for round in 0..60 {
        let contours: Vec<Vec<P>> = (0..8)
            .map(|_| {
                let n = 1 + random.below(40);
                places(&mut random, n, [4, 4], 1, [0, 0])
            })
            .collect();
        check(&mut union, &contours, [NonZero, EvenOdd][round % 2]);
    }
}

#[test]
fn keeps_edges_on_one_line_in_order() {
    // Triangles whose long edges lie on one line, from points between each
    // other's: a position rounded in any strip would make them cross there.
    for slope in [[3, 7], [5, 3], [-11, 13], [1, 3]] {
        let at = |k: i32| slope.map(|d| d * k);
        let one = |i: i32| {
            vec![
                at(3 * i),
                at(4000 - 5 * i),
                [at(4000)[0] * (i % 2), at(2000)[1]],
            ]
        };
        let contours: Vec<Vec<P>> = (0..12).map(one).collect();
        let mut union = Union::default();
        assert_eq!(check(&mut union, &contours, NonZero), Answer::Lines);
        let (_, work) = union.lines(&polygons(&contours), NonZero, u64::MAX);
        assert!(work < 1000, "{work}");
    }
}

/// `n` triangles, each inside the one before it, on one base line.
fn nested(n: i32) -> Polygons {
    let one = |i| vec![[n, i], [2 * n - i, 4 * n], [i, 4 * n]];
    polygons(&(0..n).map(one).collect::<Vec<_>>())
}

#[test]
fn takes_contours_on_one_base_line_in_linear_work() {
    // Where they end together, each leaves by itself.
    let mut union = Union::default();
    let mut work = |n| {
        let (answer, work) = union.lines(&nested(n), NonZero, u64::MAX);
        assert_eq!(answer, Answer::Lines);
        work
    };
    assert_eq!(work(3000) / work(1500), 2);
    assert!(work(1500) < 1500 * 40, "{}", work(1500));
}

/// `n` upright bars side by side, each of which starts below the one before
/// it, and ends above it if `back`. O(n).
fn stair(n: i32, back: bool) -> Vec<Vec<P>> {
    let one = |i| {
        rectangle([
            5 * i,
            i,
            5 * i + 3,
            if back { 3 * n - i } else { 2 * n + i },
        ])
    };
    (0..n).map(one).collect()
}

#[test]
fn finds_places_among_many_chains_in_little_work() {
    // Each bar starts right of all before it, and its search passes few.
    let mut union = Union::default();
    for back in [false, true] {
        check(&mut union, &stair(300, back), NonZero);
        let mut work = |n| union.lines(&polygons(&stair(n, back)), NonZero, u64::MAX).1;
        let (few, many) = (work(1000), work(8000));
        assert!(few < 1000 * 60 && many < 8000 * 80, "{few} {many}");
    }
    // Bars and slants across them, which leave their lanes where they cross.
    let slant = |i: i32| {
        vec![
            [40 * i, 0],
            [40 * i + 9, 0],
            [900 - 30 * i, 900],
            [890 - 30 * i, 900],
        ]
    };
    let contours = [stair(180, false), (0..20).map(slant).collect()].concat();
    for rule in [NonZero, EvenOdd] {
        assert_eq!(check(&mut union, &contours, rule), Answer::Lines);
    }
}

/// `n` bars across `n` upright ones, 1 px thick and 3 px apart.
fn mesh(n: i32) -> Polygons {
    let side = 4 * 256 * n;
    let bars = (0..n).map(|i| 4 * 256 * i + 7).flat_map(|at| {
        [
            rectangle([at, 0, at + 256, side]),
            rectangle([0, at, side, at + 256]),
        ]
    });
    polygons(&bars.collect::<Vec<_>>())
}

#[test]
fn stops_soon_past_its_limit() {
    let mut union = Union::default();
    let mut random = Random(7);
    // A closed line through random places crosses itself about n² / 5 times.
    let scribble = places(&mut random, 1000, [256_000; 2], 1, [0; 2]);
    for (outline, most) in [(mesh(200), 1000), (polygons(&[scribble]), 5000)] {
        let limit = 10_000;
        let (answer, work) = union.lines(&outline, NonZero, limit);
        assert_eq!(answer, Answer::TooDear);
        assert!((limit..limit + most).contains(&work), "{work}");
        let (answer, work) = union.lines(&outline, NonZero, u64::MAX);
        assert_eq!(answer, Answer::Lines);
        assert!(work > 10 * limit, "{work}");
        // Exactly its work is enough, and fewer than its points are not
        // tried.
        assert_eq!(union.lines(&outline, NonZero, work).0, Answer::Lines);
        let limit = outline.points.len() as u64 - 1;
        assert_eq!(union.lines(&outline, NonZero, limit), (Answer::TooDear, 0));
    }
}

#[test]
fn gives_back_the_memory_a_rare_outline_took() {
    let small = polygons(&[rectangle([0, 0, 9, 9])]);
    // A stair of squares, each over the next one's corner.
    let stair = (0..10_000)
        .map(|i| 7 * i)
        .map(|at| rectangle([at, at, at + 9, at + 9]));
    let large = polygons(&stair.collect::<Vec<_>>());
    let mut union = Union::default();
    union.lines(&small, NonZero, u64::MAX);
    let kept = |union: &Union| union.whole.points.capacity() + union.whole.chains.capacity();
    assert!(kept(&union) > 0);
    let (_, most) = peak_while(|| union.lines(&large, NonZero, u64::MAX));
    assert!((1 << 21..1 << 24).contains(&most), "{most}");
    assert_eq!(kept(&union) + union.chains.capacity(), 0);
    // Its lines stay until the next outline comes.
    assert!(!union.outline.points.is_empty());
    union.lines(&small, NonZero, u64::MAX);
    assert!(union.outline.points.capacity() == 0);
}

#[test]
fn takes_lines_as_long_as_they_may_be() {
    let mut union = Union::default();
    // Two triangles 32 times as high, one upside down, whose sides cross.
    let far = 1 << 22;
    let wide = [
        vec![[-far / 4, -far], [far / 4, -far], [3, far]],
        vec![[-far / 4, far], [7, -far], [far / 4, far]],
    ];
    assert_eq!(check(&mut union, &wide, NonZero), Answer::Lines);
    // One across the whole coordinate range, which is not to overflow.
    let far = 1 << 30;
    let whole = polygons(&[vec![[-far, -far], [far, 0], [-far, far], [far, far]]]);
    assert_eq!(union.lines(&whole, NonZero, u64::MAX).0, Answer::Lines);
    let within = |edge: &[P]| (0..2).all(|k| edge[0][k].abs_diff(edge[1][k]) <= 1 << 18);
    let mut lines = union.outline.contours();
    assert!(lines.all(|points| points.windows(2).all(within)));
}
