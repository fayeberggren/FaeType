//! The core's levels against one another.

use super::gpu::tests::{cut, figure};
use super::*;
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
