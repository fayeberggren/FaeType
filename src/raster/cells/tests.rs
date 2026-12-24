use super::*;
use crate::flatten::Polygons;
use crate::raster::reference::{accumulate, rasterize, walk};
use crate::raster::{MAX_EXTENT, UNIT, close, cut};

/// A xorshift generator.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, bound: i32) -> i32 {
        (self.next() % bound as u64) as i32
    }
}

/// The image of `area` that the plain [reference](crate::raster::reference)
/// gives for the lines of polylines: the part there of one that holds them
/// all. O(l + c + p) for l lines, c cells crossed, and p pixels of that
/// image.
fn reference(points: &[[i32; 2]], ends: &[usize], area: &Raster, rule: FillRule) -> Vec<u8> {
    let (right, bottom) = (area.x + area.width as i32, area.y + area.height as i32);
    let [mut x0, mut y0, mut x1, mut y1] = [area.x, area.y, right, bottom];
    for [x, y] in points.iter().map(|point| point.map(|v| v.div_euclid(UNIT))) {
        (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x + 1), y1.max(y + 1));
    }
    let mut lines = Vec::new();
    let mut start = 0;
    for &end in ends {
        let moved = |[x, y]: [i32; 2]| [x - x0 * UNIT, y - y0 * UNIT];
        let pairs = points[start..end].windows(2);
        lines.extend(pairs.map(|ends| [ends[0], ends[1]].map(moved)));
        start = end;
    }
    let width = (x1 - x0) as usize;
    let whole = rasterize(width as u32, (y1 - y0) as u32, rule, &lines);
    (area.y - y0..bottom - y0)
        .flat_map(|y| &whole[y as usize * width..][(area.x - x0) as usize..][..area.width as usize])
        .copied()
        .collect()
}

/// `area` drawn at every level, in rows `gap` bytes longer than it, against
/// the reference, the bytes between the rows and the memory left behind
/// included.
fn check(rasterizer: &mut Rasterizer, points: &[[i32; 2]], ends: &[usize], area: &Raster) {
    let width = area.width as usize;
    for rule in [FillRule::NonZero, FillRule::EvenOdd] {
        let expected = reference(points, ends, area, rule);
        for (gap, kernel) in Kernel::supported().into_iter().enumerate() {
            let mut out = vec![0; (width + gap) * area.height as usize];
            for row in out.chunks_mut(width + gap) {
                row[width..].fill(0xa5);
            }
            rasterizer.draw(kernel, points, ends, area, rule, &mut out, width + gap);
            for (y, (row, expected)) in out
                .chunks(width + gap)
                .zip(expected.chunks(width))
                .enumerate()
            {
                assert!(
                    row[..width] == *expected && row[width..].iter().all(|&byte| byte == 0xa5),
                    "row {y} of {area:?} differs at {} under {rule:?}: {points:?} {ends:?}",
                    kernel.name()
                );
            }
        }
    }
    let Rasterizer { cells, marks, .. } = rasterizer;
    assert!(cells.iter().all(|&cell| cell == 0) && marks.iter().all(|&mark| mark == 0));
}

/// A cell that is off by one shows here, where a pixel need not.
#[test]
fn gives_each_cell_the_area_that_the_reference_does() {
    let mut random = Random(0x6c07_8965_d2f1_4ae3);
    // Of these lines, the third rounding of an area falls on a half, which
    // decides the area: one line in 270.000 does so.
    let halves = [
        [246, 77, 266, 464],
        [117, 254, 630, 266],
        [171, 11, 341, 530],
        [150, 163, 613, 422],
        [82, 254, 391, 258],
    ];
    let mirrored = halves.map(|[x0, y0, x1, y1]| [1024 - x0, y0, 1024 - x1, y1]);
    let any = std::iter::from_fn(|| {
        let [across, down] = [[40, 40], [900, 40], [2000, 1500]][random.below(3) as usize];
        let grid = 1 << random.below(8);
        let (x0, y0) = (random.below(2048), random.below(2048));
        let x1 = x0 + random.below(2 * across) - across;
        let y1 = y0 + random.below(2 * down) - down;
        Some([x0, y0, x1, y1].map(|v| v.clamp(0, 2047) / grid * grid))
    });
    let (pitch, columns) = (128, 16);
    for [x0, y0, x1, y1] in halves.into_iter().chain(mirrored).chain(any.take(60_000)) {
        let points = [[x0, y0], [x1, y1]];
        let mut expected = [0; 128];
        if let Some(walk) = walk(points, 8) {
            accumulate(&walk, columns, &mut expected);
        }
        for kernel in Kernel::supported() {
            let mut cells = [0; 128];
            at_level!(kernel, level => {
                let mut window = Window {
                    level,
                    points: &points,
                    number: 0,
                    left: 0,
                    top: 0,
                    cells: &mut cells,
                    marks: &mut [0],
                    pitch,
                    shift: BLOCK.ilog2(),
                    marking: true,
                    waiting: &mut Waiting::default(),
                };
                level.apart(|| window.draw_all(&[2]));
            });
            for (at, &cell) in expected.iter().enumerate() {
                let (row, column) = (at / 16, at % 16);
                assert_eq!(
                    cells[column * ROWS + row],
                    cell,
                    "{points:?} {row} {column}"
                );
            }
        }
    }
}

#[test]
fn draws_any_lines_as_the_reference() {
    let mut random = Random(0x9e37_79b9_7f4a_7c15);
    let mut rasterizer = Rasterizer::default();
    for round in 0..3000 {
        // A few cells, a letter, one of several windows, and bands of more
        // than 64 blocks.
        let (across, down) = [(12, 12), (40, 60), (300, 200), (900, 40)][match round % 100 {
            0 => 3,
            1..5 => 2,
            5..40 => 1,
            _ => 0,
        }];
        // Coordinates on whole pixels, halves, …, single units, so that
        // lines end on edges and areas on halves.
        let grid = 1 << random.below(9);
        let (mut points, mut ends) = (Vec::new(), Vec::new());
        for _ in 0..1 + random.below(3) {
            for _ in 0..random.below(12) {
                let to = [across, down].map(|size| random.below(size * UNIT / grid + 1) * grid);
                // Upright, level, and short lines are common.
                let last = *points.last().unwrap_or(&to);
                points.push(match random.below(8) {
                    0 | 1 => [last[0], to[1]],
                    2 | 3 => [to[0], last[1]],
                    4 | 5 => last.map(|v| v + random.below(16)),
                    _ => to,
                });
            }
            ends.push(points.len());
        }
        let moved = [random.below(64) - 32, random.below(64) - 32];
        for point in &mut points {
            *point = [point[0] + moved[0] * UNIT, point[1] + moved[1] * UNIT];
        }
        // All of it, or a part that lines pass on every side.
        let [x, y, width, height] = if random.below(2) == 0 {
            [0, 0, across + 1, down + 1]
        } else {
            let (x, y) = (random.below(across), random.below(down));
            let width = 1 + random.below(across - x);
            [x, y, width, 1 + random.below(down - y)]
        };
        let area = Raster {
            x: x + moved[0],
            y: y + moved[1],
            width: width as u32,
            height: height as u32,
        };
        check(&mut rasterizer, &points, &ends, &area);
    }
    // No raster above has a band larger than a window.
    assert!(rasterizer.cells.len() <= WINDOW);
}

#[test]
fn draws_the_longest_lines_exactly() {
    let long = MAX_EXTENT;
    let mut rasterizer = Rasterizer::default();
    let area = |x, y, width, height| Raster {
        x,
        y,
        width,
        height,
    };
    for (across, down) in [(long, long), (long, 3), (5, long), (long - 1, long - 7)] {
        let points = [[0, 0], [across, down], [3, 0], [0, down], [across, 1]];
        for area in [
            area(0, 0, 60, 60),
            area(1000, 990, 25, 35),
            area(300, 0, 700, 9),
        ] {
            check(&mut rasterizer, &points, &[5], &area);
        }
    }
}

#[test]
fn draws_lines_from_end_to_end_of_the_coordinates() {
    let far = 1 << 30;
    let mut square = Polygons::default();
    let corners = [[-1, -1], [-1, 1], [1, 1], [1, -1]];
    close(&corners, &[4], |p| p.map(|v| v * far), &mut square);
    assert_eq!(square.points.len(), 5);
    cut(&mut square, usize::MAX);
    let Polygons { points, ends } = square;
    let mut rasterizer = Rasterizer::default();
    for (x, y, covered) in [(-50, 7, 255), (far / UNIT, 0, 0), (-far / UNIT, 0, 255)] {
        let area = Raster {
            x,
            y,
            width: 30,
            height: 500,
        };
        for kernel in Kernel::supported() {
            let mut out = vec![0; 30 * 500];
            rasterizer.draw(
                kernel,
                &points,
                &ends,
                &area,
                FillRule::NonZero,
                &mut out,
                30,
            );
            assert!(out.iter().all(|&byte| byte == covered), "{area:?}");
        }
    }
}

#[test]
fn draws_right_after_a_raster_that_panicked() {
    let points = [[0, 0], [0, 2000], [2000, 2000], [2000, 0], [0, 0]];
    let area = Raster {
        x: 0,
        y: 0,
        width: 200,
        height: 9,
    };
    let mut rasterizer = Rasterizer::default();
    let mut draw = |ends: &[usize], out: &mut [u8]| {
        let drawn = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let kernel = Kernel::chosen();
            rasterizer.draw(kernel, &points, ends, &area, FillRule::NonZero, out, 200);
        }));
        drawn.is_ok()
    };
    let mut out = vec![0; 200 * 9];
    assert!(!draw(&[5], &mut out[1..]), "it draws past the image");
    assert!(!draw(&[5, 9], &mut out), "it reads past the points");
    out.fill(0);
    assert!(draw(&[5], &mut out));
    assert!(out == reference(&points, &[5], &area, FillRule::NonZero));
}

#[test]
fn draws_nothing_without_pixels_or_lines() {
    let mut rasterizer = Rasterizer::default();
    for (width, height) in [(0, 5), (5, 0), (0, 0)] {
        let area = Raster {
            x: 0,
            y: 0,
            width,
            height,
        };
        let points = [[0, 0], [0, 300], [300, 300], [0, 0]];
        let rule = FillRule::NonZero;
        rasterizer.draw(Kernel::chosen(), &points, &[4], &area, rule, &mut [], 0);
    }
    let area = Raster {
        x: 0,
        y: 0,
        width: 5,
        height: 5,
    };
    for (points, ends) in [(&[][..], &[][..]), (&[], &[0, 0]), (&[[0, 0]], &[0, 1, 1])] {
        check(&mut rasterizer, points, ends, &area);
    }
}

#[test]
fn averages_a_drawing_four_times_as_large() {
    // A raster drawn in one go, and one of more pixels than that.
    let mut random = Random(0x0123_4567_89ab_cdef);
    for (width, height) in [(37, 21), (1001, 150)] {
        let area = Raster {
            x: -20,
            y: 9,
            width,
            height,
        };
        let mut at = |from: i32, side: u32| from * UNIT + random.below(side as i32 * UNIT);
        let contour: Vec<[i32; 2]> = (0..9)
            .map(|_| [at(area.x, width), at(area.y, height)])
            .collect();
        let mut whole = Polygons::default();
        close(&contour, &[9], |p| p.map(|v| 4 * v), &mut whole);
        cut(&mut whole, usize::MAX);
        let polygon = Polygons {
            points: contour,
            ends: vec![9],
        };
        let large = Raster {
            x: 4 * area.x,
            y: 4 * area.y,
            width: 4 * width,
            height: 4 * height,
        };
        let (row, stride) = (4 * width as usize, width as usize + 5);
        for rule in [FillRule::NonZero, FillRule::EvenOdd] {
            let image = reference(&whole.points, &whole.ends, &large, rule);
            let mut shape = Shape::new(&polygon, rule, usize::MAX);
            shape.enlarge(usize::MAX);
            for kernel in Kernel::supported() {
                let mut out = vec![0; stride * height as usize];
                Rasterizer::default().fill(kernel, &shape, &area, &mut out, stride);
                for (y, pixels) in out.chunks(stride).enumerate() {
                    for (x, &pixel) in pixels.iter().enumerate() {
                        let expected = if x < width as usize {
                            let four = |k: usize| &image[(4 * y + k) * row + 4 * x..][..4];
                            let sum: u32 = (0..4).flat_map(four).map(|&v| u32::from(v)).sum();
                            (sum + 8) / 16
                        } else {
                            0
                        };
                        assert_eq!(u32::from(pixel), expected, "({x}, {y}) under {rule:?}");
                    }
                }
            }
        }
    }
}
