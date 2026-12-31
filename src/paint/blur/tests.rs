//! Blurs against the Gaussian summed in `f64`, and against themselves over
//! other pixels.

use super::super::BAND;
use super::super::tests::{pixel, set};
use super::*;
use crate::test_memory::peak_while;

/// Deviations of each kind, those between which a blur changes how it goes,
/// and 2,9, whose samples lie on every second pixel and so furthest from the
/// others.
const SIGMAS: [f64; 21] = [
    0.0, 0.1, 0.2, 0.201, 0.35, 0.5, 0.75, 1.0, 1.001, 1.4, 1.8, 1.801, 2.0, 2.5, 2.9, 3.0, 4.2,
    6.0, 9.5, 14.0, 23.7,
];

fn bounds(edges: [i32; 4]) -> Bounds {
    Bounds::new(edges)
}

/// The pixels of `tiles`, where each is, and its components.
fn pixels(tiles: &Tiles, within: Bounds) -> Vec<([i32; 2], [f32; 4])> {
    let rows = (within.y0..within.y1).flat_map(|y| (within.x0..within.x1).map(move |x| [x, y]));
    rows.map(|at| (at, pixel(tiles, at))).collect()
}

/// The pixels `ink` of a picture.
fn drawn(ink: Bounds, picture: impl Fn(i32, i32) -> [f32; 4]) -> Tiles<'static> {
    let mut tiles = Tiles::new(ink);
    for y in ink.y0..ink.y1 {
        for x in ink.x0..ink.x1 {
            set(&mut tiles, [x, y], picture(x, y));
        }
    }
    tiles
}

/// Has the blur `pass` write its result with `kernel`, `rows` rows more at a time, from
/// all the pixels that it reads.
fn run<'a>(pass: &Pass, kernel: Kernel, image: &Tiles<'a>, rows: i32) -> Tiles<'a> {
    let (target, side) = (pass.target, ROWS as i32);
    let mut result = Tiles::new(target);
    let mut blur = Blurring::new(pass.clone(), After::Keep);
    let mut to = target.y0.div_euclid(side) * side;
    while to < target.y1 {
        to += rows;
        blur.run(kernel, image, &mut result, i64::from(to));
    }
    result
}

/// The pixels `ink` of `picture` blurred by `sigma` with `kernel`, over
/// `target`.
fn blurred(
    kernel: Kernel,
    sigma: [f64; 2],
    ink: Bounds,
    target: Bounds,
    picture: impl Fn(i32, i32) -> [f32; 4],
) -> Tiles<'static> {
    let pass = Pass::new(Blur::new(sigma), 0..4, ink, target);
    run(&pass, kernel, &drawn(ink, picture), BAND as i32)
}

/// The Gaussian of `sigma` at whole pixels as far as it is anything, over its
/// sum.
fn gaussian(sigma: f64) -> impl Fn(i32) -> f64 {
    let end = (9.0 * sigma).ceil() as i32;
    let bell = move |x: i32| {
        if x == 0 {
            1.0
        } else {
            (-0.5 * (f64::from(x) / sigma).powi(2)).exp()
        }
    };
    let sum: f64 = (-end..=end).map(bell).sum();
    move |x| if x.abs() <= end { bell(x) / sum } else { 0.0 }
}

#[test]
fn no_picture_brings_a_blur_far_from_the_gaussian() {
    for sigma in SIGMAS {
        let gaussian = gaussian(sigma);
        let side = 2 * (7.0 * sigma).ceil() as i32 + 24;
        let square = bounds([-side / 2, -side / 2, side / 2, side / 2]);
        // Each row, and each column, is lit in one pixel, so the result has
        // what each pixel is of each.
        let lit = |x, y| [f32::from(u8::from(x == y)); 4];
        for (axis, sigmas) in [[sigma, 0.0], [0.0, sigma]].into_iter().enumerate() {
            let result = blurred(Kernel::chosen(), sigmas, square, square, lit);
            // The pictures that bring a pixel furthest up and down are lit
            // where it is of more and where of less than it should be.
            let mut off = vec![[0.0; 2]; side as usize];
            for (at, color) in pixels(&result, square) {
                let by = f64::from(color[3]) - gaussian(at[0] - at[1]);
                let pixel = (at[axis] - square.x0) as usize;
                off[pixel][usize::from(by < 0.0)] += by.abs();
            }
            let most = off.into_iter().flatten().fold(0.0, f64::max);
            assert!(most <= 5.2e-5, "σ {sigma}, axis {axis}: {most:e}");
        }
    }
}

/// A picture of pixels of 0 and 1, each its own.
fn noise(x: i32, y: i32) -> [f32; 4] {
    from_fn(|i| {
        let seed = (x as u32).wrapping_mul(0x9E37_79B1) ^ (y as u32).wrapping_mul(0x85EB_CA77);
        let bits = (seed ^ seed >> 15 ^ i as u32).wrapping_mul(0x2C1B_3C6D);
        (bits >> 21 & 1) as f32
    })
}

#[test]
fn a_blur_convolves_with_the_gaussian_of_each_axis() {
    let (ink, target) = (bounds([-21, 3, 34, 41]), bounds([-30, 9, 27, 50]));
    for (x, y) in SIGMAS.into_iter().zip(SIGMAS.into_iter().rev()) {
        let (across, down) = (gaussian(x), gaussian(y));
        let result = blurred(Kernel::chosen(), [x, y], ink, target, noise);
        let rows: Vec<Vec<[f64; 4]>> = (ink.y0..ink.y1)
            .map(|v| {
                let row = (target.x0..target.x1).map(|to| {
                    (ink.x0..ink.x1).fold([0.0; 4], |sum, from| {
                        let color = noise(from, v);
                        from_fn(|i| sum[i] + across(to - from) * f64::from(color[i]))
                    })
                });
                row.collect()
            })
            .collect();
        for ([u, v], color) in pixels(&result, target) {
            let column = (u - target.x0) as usize;
            let exact = (ink.y0..).zip(&rows).fold([0.0; 4], |sum, (from, row)| {
                from_fn(|i: usize| sum[i] + down(v - from) * row[column][i])
            });
            for (color, exact) in color.into_iter().zip(exact) {
                let off = (f64::from(color) - exact).abs();
                assert!(off <= 1e-4, "σ {x} × {y} at {u}, {v}: {off:e}");
            }
        }
    }
}

#[test]
fn a_blurred_pixel_has_the_same_bits_whatever_else_is_blurred() {
    let (ink, all) = (bounds([-40, -35, 61, 52]), bounds([-50, -41, 66, 57]));
    let bits = |tiles: &Tiles, target: Bounds| -> Vec<[u32; 4]> {
        let colors = pixels(tiles, target).into_iter();
        colors.map(|(_, color)| color.map(f32::to_bits)).collect()
    };
    for (x, y) in SIGMAS.into_iter().zip(SIGMAS.into_iter().cycle().skip(7)) {
        let blur = Blur::new([x, y]);
        let whole = blurred(Kernel::chosen(), [x, y], ink, all, noise);
        for target in [
            all,
            bounds([3, -7, 29, 14]),
            bounds([-50, -41, -49, 57]),
            bounds([17, 20, 18, 21]),
        ] {
            let read = blur.around(target).intersect(&ink);
            for (kernel, rows) in Kernel::supported().into_iter().zip([32, 8, 24, 200]) {
                let pass = Pass::new(blur, 0..4, read, target);
                let part = run(&pass, kernel, &drawn(read, noise), rows);
                assert!(
                    bits(&part, target) == bits(&whole, target),
                    "σ {x} × {y}, {target:?}, {}",
                    kernel.name()
                );
            }
        }
    }
}

#[test]
fn a_blur_works_in_the_memory_it_counts() {
    let (ink, target) = (bounds([0, 0, 120, 90]), bounds([-20, 10, 97, 130]));
    let input = drawn(ink, noise);
    for sigma in [[0.7, 1.3], [1.5, 9.0], [2.0, 0.4], [30.0, 4.0], [1e9, 1e9]] {
        let pass = Pass::new(Blur::new(sigma), 0..4, ink, target);
        let mut result = Tiles::new(target);
        for y in 2..17 {
            for x in -2..7 {
                result.hold([x, y - 1]);
            }
        }
        result.reset(target);
        let ((), held) = peak_while(|| {
            let mut blur = Blurring::new(pass.clone(), After::Keep);
            for to in 1..5 {
                blur.run(
                    Kernel::chosen(),
                    &input,
                    &mut result,
                    i64::from(to * BAND as i32 + 8),
                );
            }
        });
        let counted = pass.bytes();
        assert!(held as u64 <= counted, "σ {sigma:?}: {held} of {counted}");
        assert!(
            held as u64 * 10 >= counted * 8,
            "σ {sigma:?}: {held} of {counted}"
        );
    }
}
