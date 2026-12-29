//! The core's levels against one another.

use super::gpu::tests::{cut, figure};
use super::*;
use crate::outline::Command;
use crate::shader::interpret::Random;

/// The numbers of a figure's curves and its pieces, as a level makes them.
fn made(kernel: Kernel, trace: &mut Trace, to: &Transform) -> (Vec<u16>, Vec<[u32; 8]>) {
    let mut form = Form::default();
    let numbers = at_level!(kernel, l => {
        trace.number(l, true);
        let numbers = trace.parts.numbers.clone();
        form.set(l, trace, to, usize::MAX);
        numbers
    });
    let pieces = form.eights().iter().flat_map(|v| v.0);
    (numbers, pieces.map(|v| v.map(f32::to_bits)).collect())
}

/// The pieces of an unnumbered figure, as a level makes them.
fn made_unnumbered(kernel: Kernel, trace: &mut Trace, to: &Transform) -> Vec<[u32; 8]> {
    let mut form = Form::default();
    at_level!(kernel, l => {
        form.set(l, trace, to, usize::MAX);
    });
    form.eights()
        .iter()
        .flat_map(|v| v.0)
        .map(|v| v.map(f32::to_bits))
        .collect()
}

#[test]
fn every_level_draws_the_same_bits() {
    let mut random = Random(17);
    let (mut trace, mut drawer) = (Trace::default(), Drawer::default());
    let count = if cfg!(debug_assertions) { 300 } else { 6_000 };
    for _ in 0..count {
        let commands = figure(&mut random);
        let to = [1.0, random.below(2) as f32 * 0.25, 0.0, -1.5, 3.25, -7.5];
        let mut all = Vec::new();
        for kernel in Kernel::supported() {
            trace.set(commands.iter().copied());
            all.push(made(kernel, &mut trace, &to));
        }
        assert!(all.iter().all(|other| other == &all[0]), "{commands:?}");

        // Exercise unnumbered (`NUMBERED = false`) and numbered->unnumbered->numbered
        // `Trace::halves` reuse across all SIMD levels.
        let mut unnumbered = Vec::new();
        for kernel in Kernel::supported() {
            trace.set(commands.iter().copied());
            let _ = made(kernel, &mut trace, &to);
            trace.contours(commands.iter().copied());
            let plain = made_unnumbered(kernel, &mut trace, &to);
            trace.set(commands.iter().copied());
            let again = made(kernel, &mut trace, &to);
            assert_eq!(again, all[0], "reused {} {commands:?}", kernel.name());
            unnumbered.push(plain);
        }
        assert!(
            unnumbered.iter().all(|other| other == &unnumbered[0]),
            "unnumbered {commands:?}"
        );

        trace.set(commands.iter().copied());
        let rule = [FillRule::NonZero, FillRule::EvenOdd][random.below(2) as usize];
        let mut shape = Shape::default();
        shape.set(&mut trace, &to, rule, usize::MAX);
        let area = shape.pixels();
        let part = cut(area, &mut random);
        let mut draw = |kernel, area: &Raster| {
            let stride = area.width as usize + 3;
            let mut out = vec![9; stride * area.height as usize];
            drawer.fill(kernel, &shape, area, &mut out, stride);
            out
        };
        let [whole, seen] = [area, part].map(|area| draw(Kernel::supported()[0], &area));
        for kernel in Kernel::supported() {
            assert!(
                draw(kernel, &area) == whole,
                "{} {commands:?}",
                kernel.name()
            );
            assert!(
                draw(kernel, &part) == seen,
                "{} {part:?} {commands:?}",
                kernel.name()
            );
        }
        // A view shows what the whole does, and nothing past it.
        for (y, row) in seen.chunks(part.width as usize + 3).enumerate() {
            for (x, &light) in row[..part.width as usize].iter().enumerate() {
                let (x, y) = (x as i32 + part.x - area.x, y as i32 + part.y - area.y);
                let inside =
                    (0..area.width as i32).contains(&x) && (0..area.height as i32).contains(&y);
                assert_eq!(
                    light,
                    if inside {
                        whole[y as usize * (area.width as usize + 3) + x as usize]
                    } else {
                        0
                    },
                    "{part:?} {commands:?}"
                );
            }
        }
    }
}

#[test]
fn small_deep_fallback_clears_stale_marks() {
    let square = |x0: f32, y0: f32, x1: f32, y1: f32| {
        [
            Command::Move([x0, y0]),
            Command::Line([x1, y0]),
            Command::Line([x1, y1]),
            Command::Line([x0, y1]),
            Command::Close,
        ]
    };
    let to: Transform = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    let mut trace = Trace::default();

    // First draw an overlapping/marked shape covering [0, 0, 40, 40] so `drawer.marks`
    // retains stale state from a larger marked view.
    let mut marked_cmds = Vec::new();
    marked_cmds.extend_from_slice(&square(0.0, 0.0, 40.0, 40.0));
    marked_cmds.extend_from_slice(&square(10.0, 10.0, 30.0, 30.0));
    trace.set(marked_cmds.iter().copied());
    let mut marked_shape = Shape::default();
    marked_shape.set(&mut trace, &to, FillRule::NonZero, usize::MAX);
    let marked_area = marked_shape.pixels();
    let mut reused = Drawer::default();
    let mut scratch_out = vec![0u8; (marked_area.width * marked_area.height) as usize];
    reused.fill(
        Kernel::chosen(),
        &marked_shape,
        &marked_area,
        &mut scratch_out,
        marked_area.width as usize,
    );

    // Next draw an unmarked NonZero shape on [0, 0, 10, 10] with 9 stacked squares
    // so `most > SURE * ONE` triggers `small::draw_avx2`'s `!sure` fallback to `redo`.
    let mut stacked_cmds = Vec::new();
    for _ in 0..9 {
        stacked_cmds.extend_from_slice(&square(0.0, 0.0, 10.0, 10.0));
    }
    trace.contours(stacked_cmds.iter().copied());
    let mut stacked_shape = Shape::default();
    stacked_shape.set(&mut trace, &to, FillRule::NonZero, usize::MAX);
    let area = stacked_shape.pixels();
    assert_eq!((area.width, area.height), (10, 10));

    let mut got = vec![0u8; 100];
    reused.fill(Kernel::chosen(), &stacked_shape, &area, &mut got, 10);

    let mut fresh = Drawer::default();
    let mut expected = vec![0u8; 100];
    fresh.fill(Kernel::chosen(), &stacked_shape, &area, &mut expected, 10);

    assert_eq!(got, expected);
    assert!(got.iter().all(|&px| px == 255));
}
