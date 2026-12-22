//! The path renderer's rows: CPU rasterisation of glyphs, the overlap
//! test, a stroked icon, sparse strips, the GPU path's CPU-side work, and
//! a COLRv1 picture.

use std::hint::black_box;
use std::path::Path;

use faetype::color::{self, Rendered, Style};
use faetype::face::{FaceInstance, MAX_FLATTENED, Scratch};
use faetype::fit::Mode;
use faetype::flatten::{self, Polygons};
use faetype::outline::{Command, Transform};
use faetype::overlap::Sweep;
use faetype::raster::{self, CpuRasterizer, FillRule, Line, RasterBatch, SUPERSAMPLE, UNIT, gpu};
use faetype::strips::{TILE, Tiling};
use faetype::stroke::{self, Cap, Join, StrokeStyle};
use faetype::tables::Tag;

use crate::common::number;
use crate::counter::Counter;
use crate::face;
use crate::outlines::{glyph_count, glyphs};
use crate::samples::{Measured, Recorder};
use crate::text::{JAPANESE, LATIN};

const REPETITIONS: usize = 10;

/// The four horizontal subpixel phases glyphs are drawn at.
const PHASES: [f32; 4] = [0.0, 0.25, 0.5, 0.75];

/// Latin faces whose glyphs' contours lie apart: a `glyf` face and a CFF
/// face.
const APART_FACES: [&str; 2] = [
    "harfbuzz/test/api/fonts/OpenSans-Regular.ttf",
    "harfbuzz/test/api/fonts/SourceSansPro-Regular.otf",
];

/// A face with overlapping contours in 19 of its 52 Latin letters.
const OVERLAPPING_FACE: &str =
    "harfbuzz/test/shape/data/text-rendering-tests/fonts/Selawik-variable.ttf";

/// A CFF2 face with a weight axis, whose ideographs are overlapping
/// strokes, and the weight it is measured at, between its masters.
const CJK_FACE: &str = "source-han-sans/Variable/OTF/Subset/SourceHanSansJP-VF.otf";
const CJK_WEIGHT: [(Tag, f32); 1] = [(Tag::new(b"wght"), 500.0)];

/// The faces searched for glyphs of the overlap row's shape.
const OVERLAP_FACES: [&str; 5] = [
    "harfbuzz/test/api/fonts/NotoSans-Bold.ttf",
    "harfbuzz/test/api/fonts/OpenSans-Regular.ttf",
    "harfbuzz/test/api/fonts/SourceSansPro-Regular.otf",
    "harfbuzz/test/api/fonts/Mplus1p-Regular.ttf",
    "harfbuzz/test/shape/data/text-rendering-tests/fonts/Selawik-variable.ttf",
];

const EMOJI_FACE: &str = "noto-emoji/fonts/Noto-COLRv1.ttf";

/// What filling a glyph's coverage reuses.
#[derive(Default)]
struct Fill {
    scratch: Scratch,
    lines: Vec<Line>,
    batch: RasterBatch,
    cpu: CpuRasterizer,
    out: Vec<u8>,
}

/// One sample of `FaceInstance::raster` of `glyph` at `size` px and
/// `phase`, unfitted, then the CPU executor's fill of its coverage as a
/// one-job batch; whether it covers anything. O(as for
/// `FaceInstance::raster` and `CpuRasterizer::job`).
fn rasterize(
    recorder: &mut Recorder,
    fill: &mut Fill,
    instance: &FaceInstance,
    glyph: u16,
    size: f32,
    phase: f32,
) -> bool {
    fill.lines.clear();
    let Some(drawn) = recorder.part("outline to lines", || {
        instance.raster(
            glyph,
            size,
            [phase, 0.0],
            Mode::None,
            &mut fill.scratch,
            &mut fill.lines,
        )
    }) else {
        return false;
    };
    let (width, height) = (drawn.raster.width, drawn.raster.height);
    fill.out.resize(width as usize * height as usize, 0);
    recorder.part("batch", || {
        fill.batch.clear();
        let lines = &fill.lines;
        fill.batch.push(
            width,
            height,
            FillRule::NonZero,
            drawn.overlap,
            0,
            lines,
            [0, 0],
        )
    });
    recorder.part("fill", || {
        fill.cpu.job(&fill.batch, 0, &mut fill.out, width as usize)
    });
    true
}

/// CPU rasterisation at 16 px of each distinct glyph of `sentences` in
/// `faces` at `settings`, at four phases, after a first raster of each.
/// O(f × g × p × r) rasters for f faces, g glyphs, p phases, and r
/// repetitions.
fn rasters(
    data: &Path,
    counter: &Counter,
    faces: &[&str],
    settings: &[(Tag, f32)],
    sentences: &[&str],
) -> Result<Measured, String> {
    let mut recorder = Recorder::new(counter);
    let mut warm = Recorder::new(counter);
    let mut fill = Fill::default();
    let mut count = 0;
    for path in faces {
        let instance = FaceInstance::new(face(data, path)?, settings);
        for glyph in glyphs(instance.face(), sentences) {
            if !rasterize(&mut warm, &mut fill, &instance, glyph, 16.0, 0.0) {
                continue;
            }
            for phase in PHASES {
                for _ in 0..REPETITIONS {
                    rasterize(&mut recorder, &mut fill, &instance, glyph, 16.0, phase);
                    recorder.end(1.0);
                }
            }
            count += 1;
        }
    }
    if count == 0 {
        return Err(format!("{faces:?} draw no glyph"));
    }
    Ok(recorder.finish(format!(
        "{} glyphs of the sentences in {} at 4 phases, {REPETITIONS} times each",
        number(count),
        faces.join(", ")
    )))
}

pub fn raster_latin(data: &Path, counter: &Counter) -> Result<Measured, String> {
    rasters(data, counter, &APART_FACES, &[], &LATIN)
}

pub fn raster_flagged(data: &Path, counter: &Counter) -> Result<Measured, String> {
    rasters(data, counter, &[OVERLAPPING_FACE], &[], &LATIN)
}

pub fn raster_cjk(data: &Path, counter: &Counter) -> Result<Measured, String> {
    rasters(data, counter, &[CJK_FACE], &CJK_WEIGHT, &JAPANESE)
}

/// The transform from `instance`'s font units to `size` device pixels per
/// em, y downward, the pen `phase` px right of a whole pixel. O(1).
fn device(instance: &FaceInstance, size: f32, phase: f32) -> Transform {
    let scale = size / f32::from(instance.face().units_per_em());
    [scale, 0.0, 0.0, -scale, phase, 0.0]
}

/// `Sweep::overlaps` on the 16 px flattening of every glyph of five real
/// faces with 3 contours and 110 to 130 segments. O(f × g) flattenings for
/// f faces of g glyphs each, and O(n × r) tests of the n glyphs chosen for
/// r repetitions.
pub fn overlap_test(data: &Path, counter: &Counter) -> Result<Measured, String> {
    let mut recorder = Recorder::new(counter);
    let (mut scratch, mut sweep) = (Scratch::default(), Sweep::default());
    let mut polygons = Polygons::default();
    let mut count = 0;
    for path in OVERLAP_FACES {
        let instance = FaceInstance::new(face(data, path)?, &[]);
        for glyph in 0..glyph_count(instance.face()) {
            polygons.clear();
            let transform = device(&instance, 16.0, 0.0);
            if instance
                .polygons(glyph, transform, &mut scratch, &mut polygons)
                .is_err()
                || polygons.ends.len() != 3
                || !(110..=130).contains(&polygons.points.len())
            {
                continue;
            }
            for _ in 0..REPETITIONS {
                recorder.part("overlap test", || sweep.overlaps(&polygons, u64::MAX));
                recorder.end(1.0);
            }
            count += 1;
        }
    }
    if count == 0 {
        return Err("no glyph of 3 contours and 110 to 130 segments at 16 px".into());
    }
    Ok(recorder.finish(format!(
        "{} glyphs of {} with 3 contours and 110 to 130 segments at 16 px, \
         {REPETITIONS} tests each",
        number(count),
        OVERLAP_FACES.join(", ")
    )))
}

/// A centre-line icon on a 24-unit grid, drawn as Lucide's are with a
/// width of 2, round caps, and round joins: a rounded frame, a circle, and
/// a check mark, its arcs as cubics with the usual 0,5523 handle ratio.
/// O(1).
fn icon() -> Vec<Command> {
    const K: f32 = 0.552_284_8;
    let mut path = Vec::new();
    // The frame from (3, 5) to (21, 19), corners of radius 2.
    let (x0, y0, x1, y1, r) = (3.0, 5.0, 21.0, 19.0, 2.0);
    path.push(Command::Move([x0 + r, y0]));
    path.push(Command::Line([x1 - r, y0]));
    path.push(Command::Cubic(
        [x1 - r + r * K, y0],
        [x1, y0 + r - r * K],
        [x1, y0 + r],
    ));
    path.push(Command::Line([x1, y1 - r]));
    path.push(Command::Cubic(
        [x1, y1 - r + r * K],
        [x1 - r + r * K, y1],
        [x1 - r, y1],
    ));
    path.push(Command::Line([x0 + r, y1]));
    path.push(Command::Cubic(
        [x0 + r - r * K, y1],
        [x0, y1 - r + r * K],
        [x0, y1 - r],
    ));
    path.push(Command::Line([x0, y0 + r]));
    path.push(Command::Cubic(
        [x0, y0 + r - r * K],
        [x0 + r - r * K, y0],
        [x0 + r, y0],
    ));
    path.push(Command::Close);
    // The circle of radius 3 about (15, 10).
    let (cx, cy, r) = (15.0, 10.0, 3.0);
    path.push(Command::Move([cx + r, cy]));
    path.push(Command::Cubic(
        [cx + r, cy + r * K],
        [cx + r * K, cy + r],
        [cx, cy + r],
    ));
    path.push(Command::Cubic(
        [cx - r * K, cy + r],
        [cx - r, cy + r * K],
        [cx - r, cy],
    ));
    path.push(Command::Cubic(
        [cx - r, cy - r * K],
        [cx - r * K, cy - r],
        [cx, cy - r],
    ));
    path.push(Command::Cubic(
        [cx + r * K, cy - r],
        [cx + r, cy - r * K],
        [cx + r, cy],
    ));
    path.push(Command::Close);
    // The check mark, open.
    path.push(Command::Move([6.0, 14.0]));
    path.push(Command::Line([9.0, 17.0]));
    path.push(Command::Line([12.0, 12.0]));
    path
}

/// Stroking [`icon`] at 24 px, 1 px a unit, at four horizontal phases, and
/// rasterising its overlap-flagged outline on the CPU. O(p × r) strokes
/// and rasters for p phases and r repetitions.
pub fn stroke_icon(_data: &Path, counter: &Counter) -> Result<Measured, String> {
    let mut recorder = Recorder::new(counter);
    let commands = icon();
    let style = StrokeStyle {
        width: 2.0,
        cap: Cap::Round,
        join: Join::Round,
        ..StrokeStyle::default()
    };
    let (mut lines, mut tiling) = (Vec::new(), Tiling::default());
    let (mut batch, mut cpu, mut out) =
        (RasterBatch::default(), CpuRasterizer::default(), Vec::new());
    for phase in PHASES {
        let transform = [1.0, 0.0, 0.0, 1.0, phase, 0.0];
        let mut sample = |recorder: &mut Recorder| {
            let (path, _) = recorder.part("stroke", || {
                stroke::stroke(&commands, &style, &transform, flatten::TOLERANCE)
            });
            let raster = path.raster(1.0);
            lines.clear();
            let drawn = recorder.part("lines", || {
                path.lines(1.0, 24.0, true, &mut lines, &mut tiling)
            });
            assert!(
                drawn && path.overlap(),
                "the icon strokes to a flagged outline"
            );
            out.resize(raster.width as usize * raster.height as usize, 0);
            recorder.part("batch", || {
                batch.clear();
                let lines = &lines;
                batch.push(
                    raster.width,
                    raster.height,
                    FillRule::NonZero,
                    true,
                    0,
                    lines,
                    [0, 0],
                )
            });
            recorder.part("fill", || {
                cpu.job(&batch, 0, &mut out, raster.width as usize)
            });
        };
        sample(&mut Recorder::new(counter));
        for _ in 0..REPETITIONS {
            sample(&mut recorder);
            recorder.end(1.0);
        }
    }
    Ok(recorder.finish(format!(
        "a framed circle and check mark, {} commands, at 4 phases, {REPETITIONS} times each",
        number(commands.len())
    )))
}

/// `FaceInstance::raster` at 512 px of each distinct glyph of [`LATIN`] in
/// the unflagged faces, which tiles it into strips, then the CPU
/// executor's fill of each strip as a job of one batch. O(f × g × r)
/// rasters and strip fills for f faces, g glyphs, and r repetitions.
pub fn strips(data: &Path, counter: &Counter) -> Result<Measured, String> {
    let mut recorder = Recorder::new(counter);
    let (mut scratch, mut lines) = (Scratch::default(), Vec::new());
    let (mut batch, mut cpu) = (RasterBatch::default(), CpuRasterizer::default());
    let mut out = Vec::new();
    let mut count = 0;
    for path in APART_FACES {
        let instance = FaceInstance::new(face(data, path)?, &[]);
        for glyph in glyphs(instance.face(), &LATIN) {
            let mut sample = |recorder: &mut Recorder| -> Option<usize> {
                lines.clear();
                let drawn = recorder.part("outline to strips", || {
                    instance.raster(
                        glyph,
                        512.0,
                        [0.0, 0.0],
                        Mode::None,
                        &mut scratch,
                        &mut lines,
                    )
                })?;
                let tiling = scratch.strips();
                recorder.part("batch", || {
                    batch.clear();
                    for strip in &tiling.strips {
                        let walks =
                            &tiling.walks[strip.walks.start as usize..strip.walks.end as usize];
                        batch.push_walks(
                            strip.tiles * TILE,
                            TILE,
                            FillRule::NonZero,
                            drawn.overlap,
                            strip.winding,
                            walks,
                        );
                    }
                });
                let widest = tiling.strips.iter().map(|strip| strip.tiles).max()?;
                out.resize((widest * TILE * TILE) as usize, 0);
                recorder.part("fill", || {
                    for (job, strip) in tiling.strips.iter().enumerate() {
                        cpu.job(&batch, job, &mut out, (strip.tiles * TILE) as usize);
                    }
                });
                Some(tiling.strips.len())
            };
            if sample(&mut Recorder::new(counter)).is_none() {
                continue;
            }
            for _ in 0..REPETITIONS {
                sample(&mut recorder);
                recorder.end(1.0);
            }
            count += 1;
        }
    }
    Ok(recorder.finish(format!(
        "{} glyphs of the Latin sentences in {} at 512 px, {REPETITIONS} times each",
        number(count),
        APART_FACES.join(", ")
    )))
}

/// The GPU path's CPU-side work for a frame of each sentence of [`LATIN`],
/// its distinct glyphs at 16 px at one phase in the unflagged faces, per
/// glyph: each glyph's flattening from its loaded outline, its lines, and
/// its job in the frame's batch, then the batch's words, each sequence's
/// dispatch plan with each dispatch's push constants, and each job's copy
/// region, the outline loads and overlap decisions made before.
/// O(f × s × p × (c × g + r × g)) for f faces, s sentences of c characters
/// and g distinct glyphs each, p phases, and r repetitions.
pub fn gpu_cpu_side(data: &Path, counter: &Counter) -> Result<Measured, String> {
    let mut recorder = Recorder::new(counter);
    let mut scratch = Scratch::default();
    let (mut polygons, mut lines, mut batch, mut words) = (
        Polygons::default(),
        Vec::new(),
        RasterBatch::default(),
        Vec::new(),
    );
    let mut frames = 0;
    for path in APART_FACES {
        let instance = FaceInstance::new(face(data, path)?, &[]);
        for sentence in LATIN {
            for phase in PHASES {
                // Each distinct glyph's outline in device pixels and its
                // overlap decision.
                let mut glyphs: Vec<(Vec<Command>, bool)> = Vec::new();
                let mut seen = Vec::new();
                for c in sentence.chars() {
                    let Some(glyph) = instance.glyph(c).filter(|glyph| !seen.contains(glyph))
                    else {
                        continue;
                    };
                    seen.push(glyph);
                    let mut commands = Vec::new();
                    let transform = device(&instance, 16.0, phase);
                    instance
                        .outline(glyph, transform, &mut scratch, &mut commands)
                        .map_err(|error| format!("{path} glyph {glyph}: {error}"))?;
                    polygons.clear();
                    flatten::flatten(&commands, &mut polygons);
                    if polygons.points.is_empty() {
                        continue;
                    }
                    let (overlap, _) = Sweep::default().overlaps(&polygons, u64::MAX);
                    glyphs.push((commands, overlap));
                }
                let mut frame = |recorder: &mut Recorder| {
                    batch.clear();
                    words.clear();
                    for (commands, overlap) in &glyphs {
                        polygons.clear();
                        recorder.part("flatten", || {
                            flatten::flatten_within(commands, &mut polygons, MAX_FLATTENED)
                        });
                        lines.clear();
                        let raster = recorder.part("lines", || {
                            let [x0, y0, x1, y1] = polygons.bounds()?;
                            let (left, top) = (x0.div_euclid(UNIT), y0.div_euclid(UNIT));
                            let (right, bottom) =
                                (-(-x1).div_euclid(UNIT), -(-y1).div_euclid(UNIT));
                            let factor = if *overlap { SUPERSAMPLE as i32 } else { 1 };
                            polygons.lines_within(
                                [left * UNIT, top * UNIT],
                                factor,
                                &mut lines,
                                raster::max_work(16.0),
                            )?;
                            Some(((right - left) as u32, (bottom - top) as u32))
                        });
                        let Some((width, height)) = raster else {
                            continue;
                        };
                        recorder.part("batch", || {
                            let lines = &lines;
                            batch.push(width, height, FillRule::NonZero, *overlap, 0, lines, [0, 0])
                        });
                    }
                    let tables = recorder.part("words", || batch.words(&mut words));
                    // Each result goes through `black_box`, as a caller
                    // records it, so that none of it is optimised away.
                    recorder.part("dispatch plans", || {
                        for sequence in &batch.sequences {
                            let plan = black_box(gpu::plan(sequence, tables));
                            for dispatch in plan.accumulate.chain(plan.resolve) {
                                black_box((dispatch.push.bytes(), dispatch.groups));
                            }
                        }
                    });
                    recorder.part("copy regions", || {
                        for job in 0..batch.jobs.len() {
                            black_box(gpu::coverage(&batch, job));
                        }
                    });
                };
                frame(&mut Recorder::new(counter));
                for _ in 0..REPETITIONS {
                    frame(&mut recorder);
                    recorder.end(glyphs.len() as f64);
                }
                frames += 1;
            }
        }
    }
    Ok(recorder.finish(format!(
        "{} frames, each a Latin sentence's distinct glyphs at 16 px and one phase in {}, \
         {REPETITIONS} times each",
        number(frames),
        APART_FACES.join(", ")
    )))
}

/// `color::render` at 20 px of every glyph of Noto Color Emoji's COLRv1
/// build that draws a picture, after a first render of each. O(g × r)
/// renders for g glyphs and r repetitions.
pub fn paint_emoji(data: &Path, counter: &Counter) -> Result<Measured, String> {
    let mut recorder = Recorder::new(counter);
    let instance = FaceInstance::new(face(data, EMOJI_FACE)?, &[]);
    let mut scratch = Scratch::default();
    let style = Style {
        size: 20.0,
        phase: [0.0, 0.0],
        palette: 0,
        foreground: [0.0, 0.0, 0.0, 1.0],
    };
    let mut count = 0;
    for glyph in 0..glyph_count(instance.face()) {
        let first = color::render(&instance, glyph, &style, &mut scratch);
        if !matches!(first, Ok(Rendered::Picture(_))) {
            continue;
        }
        for _ in 0..EMOJI_REPETITIONS {
            let _ = recorder.part("picture", || {
                color::render(&instance, glyph, &style, &mut scratch)
            });
            recorder.end(1.0);
        }
        count += 1;
    }
    if count == 0 {
        return Err(format!("{EMOJI_FACE} draws no picture"));
    }
    Ok(recorder.finish(format!(
        "{} colour glyphs of {EMOJI_FACE}, {EMOJI_REPETITIONS} renders each",
        number(count)
    )))
}

/// Renders per emoji: each takes a few hundred thousand instructions.
const EMOJI_REPETITIONS: usize = 3;
