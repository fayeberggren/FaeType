use super::super::deep::tests::{FOURS, many};
use super::super::gpu::RasterBatch;
use super::super::gpu::tests::{Case, cut, drawn, figure, shape};
use super::*;
use crate::face::{FaceInstance, Scratch};
use crate::fit::Mode;
use crate::outline::Command;
use crate::shader::interpret::Random;

/// The light of a view put together of its strips and spans: each strip's as
/// `light` has it.
fn together(tiling: &Tiling, area: Raster, light: &[Vec<u8>]) -> Vec<u8> {
    let (width, height) = (area.width as usize, area.height as usize);
    let mut out = vec![0; width * height];
    let mut put = |[row, column, tiles]: [u32; 3], light: &dyn Fn(usize) -> u8| {
        let [top, left, wide] = [row, column, tiles].map(|v| (v * TILE) as usize);
        for at in 0..wide * TILE as usize {
            let (y, x) = (top + at / wide, left + at % wide);
            if y < height && x < width {
                assert_eq!(out[y * width + x], 0, "it is drawn twice");
                out[y * width + x] = light(at);
            }
        }
    };
    assert_eq!(tiling.strips.len(), light.len());
    for (strip, light) in tiling.strips.iter().zip(light) {
        put([strip.row, strip.column, strip.tiles], &|at| light[at]);
    }
    for span in &tiling.spans {
        put([span.row, span.column, span.tiles], &|_| 255);
    }
    out
}

/// Random contours, larger than those of the kernels' tests.
fn large(random: &mut Random) -> Vec<Command> {
    let mut commands = figure(random);
    let scale = 2f32.powi(random.below(4) as i32);
    for command in &mut commands {
        *command = match *command {
            Command::Move(a) => Command::Move(a.map(|v| v * scale)),
            Command::Line(a) => Command::Line(a.map(|v| v * scale)),
            Command::Quad(a, b) => Command::Quad(a.map(|v| v * scale), b.map(|v| v * scale)),
            Command::Cubic(a, b, c) => Command::Cubic(
                a.map(|v| v * scale),
                b.map(|v| v * scale),
                c.map(|v| v * scale),
            ),
            Command::Close => Command::Close,
        };
    }
    commands
}

/// The strips have every pixel that isn't as the ones around it, and the spans
/// every other that is filled.
#[test]
fn makes_the_whole_of_strips_and_spans() {
    let mut random = Random(7);
    let mut tiling = Tiling::default();
    let (mut strips, mut spans) = (0, 0);
    let count = if cfg!(debug_assertions) {
        1_000
    } else {
        40_000
    };
    for _ in 0..count {
        let rule = [FillRule::NonZero, FillRule::EvenOdd][random.below(2) as usize];
        let shape = shape(&large(&mut random), rule);
        let mut area = shape.pixels();
        if random.below(2) == 0 {
            area = cut(area, &mut random);
        }
        let kernels = Kernel::supported();
        let kernel = kernels[random.below(kernels.len() as u64) as usize];
        tiling.tile(kernel, &shape, area);
        let light: Vec<Vec<u8>> = tiling
            .strips
            .iter()
            .map(|strip| drawn(&shape, &tiling.area(strip)))
            .collect();
        let (got, whole) = (together(&tiling, area, &light), drawn(&shape, &area));
        if let Some(at) = got.iter().zip(&whole).position(|(a, b)| a != b) {
            let (x, y) = (at as u32 % area.width, at as u32 / area.width);
            panic!(
                "{} for {} at {x}, {y} in {area:?} of {shape:?}",
                got[at], whole[at]
            );
        }
        // The kernels would add a piece twice that a strip had twice.
        let mut uses: Vec<_> = tiling
            .uses
            .iter()
            .map(|[own, block]| [own >> 8, *block])
            .collect();
        uses.sort_unstable();
        assert!(
            uses.windows(2).all(|two| two[0] != two[1]),
            "{area:?} of {shape:?}"
        );
        (strips, spans) = (strips + tiling.strips.len(), spans + tiling.spans.len());
    }
    assert!(
        strips > 2 * count && spans > count / 8,
        "{strips} strips, {spans} spans"
    );
}

#[test]
fn draws_strips_as_the_cpu_does() {
    let mut ran = 0;
    cases(12, &mut |case, random| {
        ran += case.check(random);
    });
    eprintln!(
        "gpu strips: {} instructions",
        crate::test_common::number(ran)
    );
}

/// Checks so many batches of the strips of random figures, whole and cut.
pub fn cases(count: usize, check: &mut dyn FnMut(&Case, &mut Random)) {
    let mut random = Random(8);
    let mut tiling = Tiling::default();
    for _ in 0..count {
        let mut case = Case::default();
        for _ in 0..4 {
            let shape = shape(&large(&mut random), FillRule::NonZero);
            let mut area = shape.pixels();
            if random.below(2) == 0 {
                area = cut(area, &mut random);
            }
            tiling.tile(Kernel::chosen(), &shape, area);
            case.strips(&shape, &tiling);
        }
        check(&case, &mut random);
    }
}

/// Every printable ASCII glyph of the bundled faces, on the pixel grid and off it.
#[test]
fn makes_the_whole_of_real_glyphs() {
    let mut scratch = Scratch::default();
    let mut tiling = Tiling::default();
    let mut count = 0;
    for face in crate::test_fonts::bundled() {
        let instance = FaceInstance::new(face, &[]);
        for glyph in ('!'..='~').filter_map(|c| instance.glyph(c)) {
            for (size, phase) in [
                (300.0, [0.0, 0.0]),
                (451.5, [0.25, 0.5]),
                (600.0, [0.75, 0.0]),
            ] {
                let raster = instance.raster(glyph, size, phase, Mode::None, &mut scratch);
                let Some(raster) = raster else {
                    continue;
                };
                let figure = scratch.figure();
                let area = tiling.build(figure, &raster);
                assert_eq!(area, raster);
                let strips = tiling.strips.iter();
                let light: Vec<Vec<u8>> = strips
                    .map(|strip| drawn(&figure.shape, &tiling.area(strip)))
                    .collect();
                let whole = drawn(&figure.shape, &area);
                assert!(
                    together(&tiling, area, &light) == whole,
                    "glyph {glyph} at {size} px"
                );
                count += 1;
            }
        }
    }
    assert!(count > 1000, "{count}");
}

/// Between strips and in them alike.
#[test]
fn has_any_number_of_windings() {
    let mut random = Random(10);
    let mut tiling = Tiling::default();
    for corners in [FOURS[0], FOURS[2]].map(|four| four.map(|at| at.map(|v| 3.0 * v))) {
        for times in [1, 33, 64, -64, 1000] {
            for rule in [FillRule::NonZero, FillRule::EvenOdd] {
                let shape = many(&[(&corners, times)], rule);
                let area = shape.pixels();
                tiling.tile(Kernel::chosen(), &shape, area);
                assert_eq!(
                    !tiling.spans.is_empty(),
                    rule == FillRule::NonZero || times % 2 != 0
                );
                let mut case = Case::default();
                case.strips(&shape, &tiling);
                let light = &case.light;
                // The interpreter would take minutes for all of them.
                if times == 33 && corners[0][0] == corners[1][0] {
                    case.check(&mut random);
                }
                assert_eq!(
                    together(&tiling, area, light),
                    drawn(&shape, &area),
                    "{times}, {rule:?}"
                );
            }
        }
    }
}

/// A piece may leave a row of tiles and come back into it: an arch whose top alone
/// lies above the row, and whose foot is in two strips of it.
#[test]
fn draws_a_piece_that_two_strips_of_a_row_have() {
    let mut random = Random(9);
    let mut twice = 0;
    for height in 1..24 {
        let top = 16.0 - 0.5 * height as f32;
        let arch = [
            Command::Move([0.0, 17.0]),
            Command::Quad([30.0, 2.0 * top - 17.0], [60.0, 17.0]),
            Command::Line([60.0, 40.0]),
            Command::Line([0.0, 40.0]),
            Command::Close,
        ];
        let shape = shape(&arch, FillRule::NonZero);
        let mut tiling = Tiling::default();
        tiling.tile(
            Kernel::chosen(),
            &shape,
            Raster {
                x: 0,
                y: 0,
                width: 64,
                height: 48,
            },
        );
        let mut case = Case::default();
        case.strips(&shape, &tiling);
        case.check(&mut random);
        let of_row = tiling.strips.iter().filter(|strip| strip.row == 1).count();
        twice += usize::from(of_row == 2);
    }
    assert!(twice > 0, "no arch is in two strips of a row");
}

/// What doesn't fit the scratch leaves the batch as it was.
#[test]
fn takes_all_strips_or_none() {
    let bar = |width: f32| {
        shape(
            &[
                Command::Move([0.0, 1.0]),
                Command::Line([width, 1.0]),
                Command::Line([width, 9.0]),
                Command::Line([0.0, 9.0]),
                Command::Close,
            ],
            FillRule::NonZero,
        )
    };
    let (mut tiling, mut batch) = (Tiling::default(), RasterBatch::default());
    let words = |batch: &RasterBatch| {
        let mut words = Vec::new();
        (batch.words(&mut words), words, batch.sequences.clone())
    };
    let (small, large) = (bar(100.0), bar(250_000.0));
    tiling.tile(Kernel::chosen(), &small, small.pixels());
    assert_eq!(batch.push_strips(&tiling), Some(0));
    let before = words(&batch);
    tiling.tile(Kernel::chosen(), &large, large.pixels());
    assert_eq!(batch.push_strips(&tiling), None);
    assert_eq!(
        batch.push_view(
            &large,
            Raster {
                height: 16,
                ..large.pixels()
            }
        ),
        None
    );
    assert_eq!(words(&batch), before);
}

/// A flat piece that crosses a full tile row left of tile 0 and also enters
/// strip 0 must not have its left-of-tile-0 winding counted both in strip 0's
/// `winding` and again by `edges_accumulate` (`known = false`).
#[test]
fn does_not_double_count_flat_piece_crossing_left_of_strip_zero() {
    // Flat cubic x(t) = -16 + 32t with y(-16) = -0,05, y(16) = 31,85,
    // y'(-16) = 1,005, y'(16) = 0,98: crosses row 0 (y = 0..16) in x ∈ [-16, 0)
    // and enters x ∈ [0, 16) at y = 16,0.
    let commands = [
        Command::Move([-16.0, -0.05]),
        Command::Cubic(
            [-16.0 + 32.0 / 3.0, -0.05 + 32.16 / 3.0],
            [16.0 - 32.0 / 3.0, 31.85 - 31.36 / 3.0],
            [16.0, 31.85],
        ),
        Command::Line([16.0, 40.0]),
        Command::Line([-20.0, 40.0]),
        Command::Line([-20.0, -0.05]),
        Command::Close,
    ];
    let area = Raster {
        x: 0,
        y: 0,
        width: 32,
        height: 32,
    };
    let mut random = Random(73);
    for rule in [FillRule::EvenOdd, FillRule::NonZero] {
        let s = shape(&commands, rule);
        let mut tiling = Tiling::default();
        tiling.tile(Kernel::chosen(), &s, area);
        assert!(
            tiling
                .strips
                .iter()
                .any(|strip| strip.row == 0 && strip.column == 0),
            "{rule:?}: expected a strip at (0, 0)"
        );
        let mut case = Case::default();
        case.strips(&s, &tiling);
        case.check(&mut random);
        assert_eq!(
            together(&tiling, area, &case.light),
            drawn(&s, &area),
            "{rule:?}: strip reconstruction differs"
        );
    }
}
