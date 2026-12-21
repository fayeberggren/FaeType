//! The kernels' interface and layouts, `spirv-val`'s check of their
//! modules, and their coverage, run by the interpreter of the emitted
//! SPIR-V (`crate::shader::interpret`) as a caller records each sequence,
//! against [`CpuRasterizer`]'s bit for bit, the accumulated cells and the
//! coverage both: on the raster tests' shapes,
//! strips with their gap windings, random overlapping contours, a batch of
//! several sequences, and real glyphs of the bundled faces and of the
//! test data's fonts. No GPU runs here; [`device`] runs the kernels on
//! these batches on one when asked for.

use std::path::Path;
use std::sync::{Arc, OnceLock};

use super::*;
use crate::face::{Face, FaceInstance, Scratch};
use crate::fit::Mode;
use crate::raster::tests::{bowl, circle, polygon, star};
use crate::raster::{CpuRasterizer, FillRule, Line, SUPERSAMPLE, Walk, push_line};
use crate::shader::interpret::{Module, Random};
use crate::shader::tests::validates;
use crate::strips::{TILE, Tiling};
use crate::test_common::number;
use crate::test_data::not_run;

mod device;
mod vulkan;

#[test]
fn emits_coverage_kernels_that_spirv_val_accepts() {
    for (kernel, name) in [
        (Kernel::Accumulate, "coverage_accumulate"),
        (Kernel::Resolve, "coverage_resolve"),
    ] {
        let words = kernel.spirv();
        validates(name, &words);
        assert_eq!(words, kernel.spirv());
    }
}

#[test]
fn lays_the_push_constants_out_as_five_words() {
    let push = Push {
        first: 1,
        count: 2,
        jobs: 3,
        coverage: 0x0405_0607,
        record: 9,
    };
    let bytes = push.bytes();
    assert_eq!(bytes[0..4], 1u32.to_ne_bytes());
    assert_eq!(bytes[12..16], 0x0405_0607u32.to_ne_bytes());
    assert_eq!(bytes[16..20], 9u32.to_ne_bytes());
    assert_eq!(
        [
            std::mem::offset_of!(Push, first),
            std::mem::offset_of!(Push, count),
            std::mem::offset_of!(Push, jobs),
            std::mem::offset_of!(Push, coverage),
            std::mem::offset_of!(Push, record),
        ],
        [0, 4, 8, 12, 16]
    );
}

#[test]
fn plans_each_sequence_s_clear_and_dispatches() {
    // Four supersampled 256 px jobs: three fit the first sequence, the
    // fourth starts the second. Each square's four sides lie within its
    // rows, and the fourth's are also pushed reaching a pixel above them:
    // the sides that do are clipped into walks, and the edge above the
    // rows, horizontal, goes nowhere.
    let mut batch = RasterBatch::default();
    let square = polygon(&[[0, 0], [1024, 0], [1024, 1024], [0, 1024]]);
    for _ in 0..3 {
        batch.push(256, 256, FillRule::NonZero, true, 0, &square, [0, 0]);
    }
    let taller = polygon(&[[0, -1024], [1024, -1024], [1024, 1024], [0, 1024]]);
    batch.push(
        256,
        256,
        FillRule::NonZero,
        true,
        0,
        &[square, taller].concat(),
        [0, 0],
    );
    assert_eq!((batch.lines.len(), batch.walks.len()), (17, 2));
    let mut words = vec![7; 5];
    let tables = batch.words(&mut words);
    assert_eq!(batch.sequences.len(), 2);
    let second = &batch.sequences[1];
    assert_eq!((second.lines.clone(), second.walks.clone()), (12..17, 0..2));
    let plan = plan(second, tables);
    assert_eq!(plan.clear, 4 * u64::from(second.cells));
    let accumulate: Vec<Dispatch> = plan.accumulate.collect();
    let push = |first, count, record| Push {
        first,
        count,
        jobs: tables.jobs,
        coverage: second.cells,
        record,
    };
    assert_eq!(
        accumulate,
        [
            Dispatch {
                push: push(tables.lines + 12 * LINE_WORDS as u32, 5, LINE_WORDS as u32),
                groups: 1,
            },
            Dispatch {
                push: push(tables.walks, 2, WALK_WORDS as u32),
                groups: 1,
            }
        ]
    );
    // Each line's record is its ends and its job, each walk's its words.
    let line = &words[tables.lines as usize + 12 * LINE_WORDS..][..LINE_WORDS];
    let first = batch.lines[12];
    assert_eq!(
        line,
        [first.x0, first.y0, first.x1, first.y1, 3].map(|word| word as u32)
    );
    let walk = &words[tables.walks as usize..][..WALK_WORDS];
    assert_eq!(walk, batch.walks[0].words());
    assert_eq!(batch.walks[0].tag & !Walk::UP, 3);
    let resolve: Vec<Dispatch> = plan.resolve.collect();
    assert_eq!(resolve.len(), 1);
    assert_eq!(resolve[0].push.first, tables.rows + 768 * ROW_WORDS as u32);
    assert_eq!((resolve[0].push.count, resolve[0].groups), (256, 4));
    assert_eq!(resolve[0].push.record, ROW_WORDS as u32);
    // The fourth job's coverage follows its sequence's cells.
    let fourth = coverage(&batch, 3);
    assert_eq!(
        fourth,
        Some(Coverage {
            offset: 4 * u64::from(second.cells),
            row_length: 256,
            width: 256,
            height: 256,
        })
    );
    assert_eq!(
        coverage(&batch, 1).unwrap().offset,
        4 * u64::from(batch.sequences[0].cells) + 4 * 64 * 256
    );
}

#[test]
fn splits_dispatches_at_the_least_workgroup_count_limit() {
    let most = MAX_GROUPS * WORKGROUP;
    let sequence = Sequence {
        jobs: 0..1,
        lines: 1..2 + most,
        walks: 3..3 + 2 * most + 5,
        rows: 0..0,
        cells: 12,
        words: 3,
    };
    let tables = Tables {
        jobs: 1,
        rows: 9,
        lines: 9,
        walks: 2_000_000_000,
    };
    let plan = plan(&sequence, tables);
    let dispatches: Vec<Dispatch> = plan.accumulate.collect();
    let counts: Vec<(u32, u32, u32, u32)> = dispatches
        .iter()
        .map(|dispatch| {
            let push = dispatch.push;
            (push.first, push.count, push.record, dispatch.groups)
        })
        .collect();
    // The lines' dispatches, then the walks'.
    let (line, walk) = (LINE_WORDS as u32, WALK_WORDS as u32);
    let (lines, walks) = (9 + line, 2_000_000_000 + 3 * walk);
    assert_eq!(
        counts,
        [
            (lines, most, line, MAX_GROUPS),
            (lines + most * line, 1, line, 1),
            (walks, most, walk, MAX_GROUPS),
            (walks + most * walk, most, walk, MAX_GROUPS),
            (walks + 2 * most * walk, 5, walk, 1)
        ]
    );
    assert!(
        dispatches
            .iter()
            .all(|dispatch| dispatch.push.coverage == 12)
    );
    // No rows, no resolution; no cells, no clear.
    assert_eq!(plan.resolve.count(), 0);
    let empty = Sequence {
        cells: 0,
        ..sequence
    };
    assert_eq!(super::plan(&empty, tables).clear, 0);
}

#[test]
fn pads_coverage_rows_to_whole_words() {
    let mut batch = RasterBatch::default();
    batch.push(10, 3, FillRule::EvenOdd, false, 0, &[], [0, 0]);
    batch.push(5, 2, FillRule::NonZero, true, 1, &[], [0, 0]);
    let cells = batch.sequences[0].cells;
    assert_eq!(cells, 10 * 3 + 20 * 8);
    assert_eq!(
        coverage(&batch, 1),
        Some(Coverage {
            offset: 4 * u64::from(cells + 3 * 3),
            row_length: 8,
            width: 5,
            height: 2,
        })
    );
    // A job of no pixels has no coverage to copy.
    batch.push(0, 4, FillRule::NonZero, false, 0, &[], [0, 0]);
    batch.push(4, 0, FillRule::NonZero, false, 0, &[], [0, 0]);
    assert_eq!((coverage(&batch, 2), coverage(&batch, 3)), (None, None));
}

/// The kernels' modules, decoded once.
fn modules() -> &'static [Module; 2] {
    static MODULES: OnceLock<[Module; 2]> = OnceLock::new();
    MODULES.get_or_init(|| {
        [Kernel::Accumulate, Kernel::Resolve]
            .map(|kernel| Module::parse(&kernel.spirv()).expect("the kernels decode"))
    })
}

/// Each job's coverage from the kernels, run as a caller records `batch`:
/// per sequence the clear its plan gives, each kernel's dispatches in
/// order, then the copies of its jobs' coverage, each job's rows `width`
/// bytes apart; the scratch holds just the words the sequences take and
/// starts as noise, so a word a kernel should write and does not shows,
/// and one it should not touch is out of bounds. Returns the coverage and
/// the instructions run. O(i + w) for i instructions run and w scratch
/// words per dispatch.
fn on_the_gpu(batch: &RasterBatch, random: &mut Random) -> (Vec<Vec<u8>>, u64) {
    let [accumulate, resolve] = modules();
    let mut input = Vec::new();
    let tables = batch.words(&mut input);
    let mut scratch = scratch_noise(batch, random);
    let mut out = vec![Vec::new(); batch.jobs.len()];
    let mut ran = 0;
    for sequence in &batch.sequences {
        let plan = plan(sequence, tables);
        scratch[..(plan.clear / 4) as usize].fill(0);
        for (kernel, module, dispatches) in [
            (Kernel::Accumulate, accumulate, plan.accumulate),
            (Kernel::Resolve, resolve, plan.resolve),
        ] {
            for dispatch in dispatches {
                let buffers = &mut [
                    (INPUT_BINDING.set, INPUT_BINDING.binding, &mut input[..]),
                    (
                        SCRATCH_BINDING.set,
                        SCRATCH_BINDING.binding,
                        &mut scratch[..],
                    ),
                ];
                ran += module
                    .dispatch(dispatch.groups, &dispatch.push.bytes(), buffers, random)
                    .unwrap_or_else(|error| panic!("{kernel:?} {dispatch:?}: {error}"));
            }
            if kernel == Kernel::Accumulate {
                accumulates_the_cpu_s_cells(batch, sequence, &scratch, "the kernel");
            }
        }
        copy_coverage(batch, sequence, &scratch, &mut out);
    }
    (out, ran)
}

/// The scratch a run of `batch` starts from: just the words its largest
/// sequence takes, each the next of `random`. O(s + w) for s sequences
/// and w words.
fn scratch_noise(batch: &RasterBatch, random: &mut Random) -> Vec<u32> {
    let words = batch
        .sequences
        .iter()
        .map(|sequence| (sequence.cells + sequence.words) as usize)
        .max()
        .unwrap_or(0);
    (0..words).map(|_| random.next() as u32).collect()
}

/// Copies each job of `sequence` of `batch` with pixels out of `scratch`
/// into its entry of `out`, rows `width` bytes apart, as a caller's copies
/// ([`coverage`]) read it once the sequence's resolution has run. O(w + p)
/// for w scratch words and p pixels.
fn copy_coverage(batch: &RasterBatch, sequence: &Sequence, scratch: &[u32], out: &mut [Vec<u8>]) {
    let bytes: Vec<u8> = scratch.iter().flat_map(|word| word.to_le_bytes()).collect();
    for index in sequence.jobs.clone() {
        let Some(copy) = coverage(batch, index as usize) else {
            continue;
        };
        let (width, row_length) = (copy.width as usize, copy.row_length as usize);
        out[index as usize] = (0..copy.height as usize)
            .flat_map(|row| {
                let start = copy.offset as usize + row * row_length;
                bytes[start..start + width].iter().copied()
            })
            .collect();
    }
}

/// Checks the accumulation cells of `sequence` of `batch` in `scratch`,
/// from `who`, against [`super::super::accumulate`]'s, each a 16.16 sum,
/// so a difference too small to change a coverage byte shows. O(c + w)
/// for c cells crossed and w cells.
fn accumulates_the_cpu_s_cells(
    batch: &RasterBatch,
    sequence: &Sequence,
    scratch: &[u32],
    who: &str,
) {
    let mut cells = vec![0; sequence.cells as usize];
    for index in sequence.jobs.clone() {
        let job = &batch.jobs[index as usize];
        let start = job.cells as usize;
        let own = &mut cells[start..start + (job.stride() * job.rows()) as usize];
        for line in &batch.lines[job.lines.start as usize..job.lines.end as usize] {
            super::super::accumulate(&Walk::whole(line), job.stride() as i32, own);
        }
        for walk in &batch.walks[job.walks.start as usize..job.walks.end as usize] {
            super::super::accumulate(walk, job.stride() as i32, own);
        }
    }
    let got = scratch[..cells.len()].iter().map(|&word| word as i32);
    if let Some(at) = got.zip(&cells).position(|(got, &expected)| got != expected) {
        let job = sequence
            .jobs
            .clone()
            .rfind(|&index| batch.jobs[index as usize].cells as usize <= at)
            .expect("a job holds the cell");
        panic!(
            "cell {at} of job {job}: {} from {who}, {} from the CPU",
            scratch[at] as i32, cells[at]
        );
    }
}

/// Checks every job of `batch` from the kernels, their invocations in an
/// order `seed` draws, against the CPU executor's coverage, bit for bit;
/// returns the instructions the kernels ran. O(i + c + p) for i
/// instructions run, c cells crossed, and p raster pixels.
fn matches_the_cpu(batch: &RasterBatch, seed: u64) -> u64 {
    let (got, ran) = on_the_gpu(batch, &mut Random(seed));
    same_coverage(batch, &got, &cpu_coverage(batch), "the kernels");
    ran
}

/// The CPU executor's coverage of each job of `batch`, rows `width`
/// bytes apart. O(c + p) for c cells crossed and p raster pixels.
fn cpu_coverage(batch: &RasterBatch) -> Vec<Vec<u8>> {
    let mut cpu = CpuRasterizer::default();
    (0..batch.jobs.len())
        .map(|index| {
            let job = &batch.jobs[index];
            let mut out = vec![0; job.width as usize * job.height as usize];
            cpu.job(batch, index, &mut out, job.width as usize);
            out
        })
        .collect()
}

/// Checks each job's coverage `got` from `who` against the CPU's,
/// `expected`, bit for bit. O(p) for p pixels.
fn same_coverage(batch: &RasterBatch, got: &[Vec<u8>], expected: &[Vec<u8>], who: &str) {
    for (index, (got, expected)) in got.iter().zip(expected).enumerate() {
        if got != expected {
            let job = &batch.jobs[index];
            let pixel = got.iter().zip(expected).position(|(a, b)| a != b).unwrap();
            panic!(
                "job {index}, {} × {} {:?}, supersampled {}, from winding {}: pixel ({}, {}) \
                 is {} from {who}, {} from the CPU",
                job.width,
                job.height,
                job.rule,
                job.supersample,
                job.winding,
                pixel % job.width as usize,
                pixel / job.width as usize,
                got[pixel],
                expected[pixel]
            );
        }
    }
}

/// What the corpora below call on each batch with its seed: a check of
/// its coverage, returning the instructions the interpreter ran.
type Check<'a> = &'a mut dyn FnMut(&RasterBatch, u64) -> u64;

#[test]
fn matches_the_cpu_on_the_raster_tests_shapes() {
    let batch = shapes();
    let ran = matches_the_cpu(&batch, SHAPES_SEED);
    eprintln!(
        "gpu shapes: {} jobs, {} instructions",
        number(batch.jobs.len()),
        number(ran)
    );
}

/// The seed of [`shapes`]' check.
const SHAPES_SEED: u64 = 1;

/// The raster tests' shapes under both fill rules, single-sampled and
/// supersampled, from the windings strips' gaps give, and the longest
/// lines, as one batch. O(l) for l lines.
fn shapes() -> RasterBatch {
    let mut batch = RasterBatch::default();
    for rule in [FillRule::NonZero, FillRule::EvenOdd] {
        for (radius, n) in [(0.7, 8), (3.3, 24), (20.4, 90), (29.9, 160)] {
            let lines = circle(32.25, 31.7, radius, n, true, 1);
            batch.push(64, 64, rule, false, 0, &lines, [0, 0]);
        }
        let ring = [
            circle(40.0, 36.3, 30.0, 120, true, 1),
            circle(40.0, 36.3, 22.5, 90, false, 1),
        ]
        .concat();
        batch.push(80, 72, rule, false, 0, &ring, [0, 0]);
        // The ring cut by the job's edges, from the windings a strip's
        // gap would give, the last of which makes a sum of −2³¹.
        for winding in [-2, 1, 1 << 15] {
            batch.push(37, 29, rule, false, winding, &ring, [21 * 256, 17 * 256]);
        }
        let thin = [
            circle(20.0, 20.0, 15.4, 64, true, 1),
            circle(20.0, 20.0, 15.0, 64, false, 1),
        ]
        .concat();
        batch.push(40, 40, rule, false, 0, &thin, [0, 0]);
        let bowl = bowl(30.0, 10.0, 12.0, 25.5, 48, 1);
        batch.push(60, 40, rule, false, 0, &bowl, [0, 0]);
        // Supersampled: a star whose edges cross, two circles overlapping
        // the same way, a circle without overlaps.
        batch.push(48, 48, rule, true, 0, &star(24.0, 24.5, 22.0, 4), [0, 0]);
        let pair = [
            circle(18.0, 20.0, 14.0, 64, true, 4),
            circle(30.0, 20.3, 14.0, 64, true, 4),
        ]
        .concat();
        batch.push(48, 40, rule, true, 0, &pair, [0, 0]);
        let lines = circle(16.5, 16.0, 12.2, 48, true, 4);
        batch.push(32, 32, rule, true, 0, &lines, [0, 0]);
        // Squares nested the same way, winding 2 inside.
        let outer = polygon(&[[0, 0], [2048, 0], [2048, 2048], [0, 2048]]);
        let inner = polygon(&[[512, 512], [1536, 512], [1536, 1536], [512, 1536]]);
        batch.push(8, 8, rule, false, 0, &[outer, inner].concat(), [0, 0]);
    }
    let shallow = polygon(&[[0, 0], [768, 256], [768, 0]]);
    batch.push(3, 1, FillRule::NonZero, false, 0, &shallow, [0, 0]);
    // A supersampled 256 px entry crossed corner to corner by lines as
    // long as a line may be, shallow and steep, both ways.
    let side = 256 * 4 * 256;
    let extremes = [
        Line {
            x0: 0,
            y0: 1,
            x1: side,
            y1: side - 1,
        },
        Line {
            x0: side,
            y0: side - 1,
            x1: side - 3,
            y1: 0,
        },
        Line {
            x0: side - 3,
            y0: 0,
            x1: 0,
            y1: 1,
        },
    ];
    batch.push(256, 256, FillRule::NonZero, true, 0, &extremes, [0, 0]);
    batch
}

#[test]
fn matches_the_cpu_on_strips_from_their_gap_windings() {
    let jobs = strips(&mut matches_the_cpu);
    eprintln!("gpu strips: {} jobs", number(jobs));
}

/// Calls `check` on batches of a ring, a bowl, and a polygon reaching past
/// both sides of its raster, too large for an atlas entry, as strips, each
/// a job from its gap's winding, single-sampled and supersampled under both
/// fill rules; returns the jobs. O(l + p) for l lines and p pixels,
/// besides `check`.
fn strips(check: Check) -> usize {
    let mut jobs = 0;
    for supersample in [false, true] {
        let factor = if supersample { SUPERSAMPLE as i32 } else { 1 };
        let at = |x: i32, y: i32| [x * 256 * factor, y * 256 * factor];
        let past = polygon(&[
            at(-40, 20),
            at(325, 60),
            at(120, 110),
            at(-3, 150),
            at(-70, 90),
        ]);
        let shapes = [
            (
                [
                    circle(150.0, 140.0, 130.0, 360, true, factor),
                    circle(150.0, 140.0, 100.5, 300, false, factor),
                ]
                .concat(),
                300,
                280,
            ),
            (bowl(160.0, 20.0, 60.0, 150.5, 200, factor), 320, 180),
            (past, 300, 180),
        ];
        for rule in [FillRule::NonZero, FillRule::EvenOdd] {
            let mut batch = RasterBatch::default();
            for (lines, width, height) in &shapes {
                let mut tiling = Tiling::default();
                tiling.build(lines, *width, *height, supersample, rule);
                assert!(tiling.strips.iter().any(|strip| strip.winding != 0));
                for strip in &tiling.strips {
                    let walks = &tiling.walks[strip.walks.start as usize..strip.walks.end as usize];
                    let tiles = strip.tiles * TILE;
                    batch.push_walks(tiles, TILE, rule, supersample, strip.winding, walks);
                }
            }
            jobs += batch.jobs.len();
            check(&batch, 5);
        }
    }
    jobs
}

/// A random closed polygon of `n` points within `width` × `height` raster
/// units and half as far again beyond each edge. O(n).
fn random_polygon(random: &mut Random, n: usize, width: i32, height: i32) -> Vec<Line> {
    let points: Vec<[i32; 2]> = (0..n)
        .map(|_| {
            [
                random.below(2 * width as u64 + 1) as i32 - width / 2,
                random.below(2 * height as u64 + 1) as i32 - height / 2,
            ]
        })
        .collect();
    polygon(&points)
}

#[test]
fn matches_the_cpu_on_random_overlapping_contours() {
    let (jobs, ran) = random_contours(&mut matches_the_cpu);
    eprintln!(
        "gpu random contours: {} jobs, {} instructions",
        number(jobs),
        number(ran)
    );
}

/// Calls `check` on 60 batches of up to six jobs of random overlapping
/// contours, of random sizes, sampling, fill rules, and windings, some 0
/// px wide; returns the jobs and the instructions `check` reports.
/// O(l + p) for l lines and p pixels, besides `check`.
fn random_contours(check: Check) -> (usize, u64) {
    let mut random = Random(0x9e37_79b9_7f4a_7c15);
    let (mut jobs, mut ran) = (0, 0);
    for round in 0..60 {
        let mut batch = RasterBatch::default();
        for _ in 0..1 + random.below(6) {
            // Every tenth round's first jobs may be 0 px wide.
            let width = random.below(70) as u32 + u32::from(round % 10 != 0);
            let height = random.below(70) as u32 + 1;
            let supersample = random.below(2) == 0;
            let rule = [FillRule::NonZero, FillRule::EvenOdd][random.below(2) as usize];
            let winding = random.below(7) as i32 - 3;
            let factor = if supersample { SUPERSAMPLE as i32 } else { 1 };
            let (w, h) = (width as i32 * UNIT * factor, height as i32 * UNIT * factor);
            let mut lines = Vec::new();
            for _ in 0..1 + random.below(4) {
                let n = 3 + random.below(10) as usize;
                lines.extend(random_polygon(&mut random, n, w.max(UNIT), h));
            }
            // Now and then a line across the whole job and far beyond,
            // split into pieces within the extent.
            if random.below(4) == 0 {
                push_line(&mut lines, [-3 * w, h / 3], [4 * w, h / 2]);
                push_line(&mut lines, [4 * w, h / 2], [-3 * w, h / 3 + 7]);
            }
            batch.push(width, height, rule, supersample, winding, &lines, [0, 0]);
        }
        jobs += batch.jobs.len();
        ran += check(&batch, round + 11);
    }
    (jobs, ran)
}

#[test]
fn matches_the_cpu_across_sequences() {
    let ran = matches_the_cpu(&sequences(), SEQUENCES_SEED);
    eprintln!("gpu sequences: {} instructions", number(ran));
}

/// The seed of [`sequences`]' check.
const SEQUENCES_SEED: u64 = 9;

/// A batch of two sequences: five supersampled 256 px jobs, the first
/// three filling the first sequence, and a small one, so the second
/// sequence's coverage starts after its own cells. O(l) for l lines.
fn sequences() -> RasterBatch {
    let mut batch = RasterBatch::default();
    for k in 0..5 {
        let lines = [
            circle(128.0, 120.0, 100.0 + 5.0 * f64::from(k), 200, true, 4),
            star(128.0, 128.0, 90.0, 4),
        ]
        .concat();
        batch.push(256, 256, FillRule::NonZero, true, k - 2, &lines, [0, 0]);
    }
    let lines = star(6.0, 3.5, 5.0, 1);
    batch.push(13, 7, FillRule::EvenOdd, false, 0, &lines, [0, 0]);
    assert_eq!(batch.sequences.len(), 2);
    batch
}

/// Pushes every `every`th glyph of `face` at `sizes`, alternately unfitted
/// and Light, at the phases a glyph's ID picks, onto batches of 64 jobs,
/// a glyph larger than an atlas entry as its strips, and calls `check` on
/// each batch; returns the jobs and the supersampled ones. O(g × s × p)
/// for g glyphs, s sizes, and each glyph's p pixels, besides `check`.
fn glyphs(face: Arc<Face>, sizes: &[f32], every: u16, check: Check) -> (usize, usize) {
    let instance = FaceInstance::new(face.clone(), &[]);
    let mut scratch = Scratch::default();
    let mut batch = RasterBatch::default();
    let (mut jobs, mut supersampled) = (0, 0);
    let mut lines = Vec::new();
    let mut check = |batch: &mut RasterBatch| {
        jobs += batch.jobs.len();
        supersampled += batch.jobs.iter().filter(|job| job.supersample).count();
        check(batch, u64::from(face.glyph_count) + jobs as u64);
        batch.clear();
    };
    for (index, &size) in sizes.iter().enumerate() {
        for glyph in (0..face.glyph_count).step_by(every as usize) {
            let phase = [f32::from(glyph % 4) / 4.0, f32::from(glyph % 3) / 4.0];
            let mode = if index % 2 == 0 {
                Mode::None
            } else {
                Mode::Light
            };
            lines.clear();
            let Some(drawn) = instance.raster(glyph, size, phase, mode, &mut scratch, &mut lines)
            else {
                continue;
            };
            let tiling = scratch.strips();
            if tiling.strips.is_empty() {
                let raster = drawn.raster;
                let (width, height) = (raster.width, raster.height);
                batch.push(
                    width,
                    height,
                    FillRule::NonZero,
                    drawn.overlap,
                    0,
                    &lines,
                    [0, 0],
                );
            } else {
                for strip in &tiling.strips {
                    let walks = &tiling.walks[strip.walks.start as usize..strip.walks.end as usize];
                    let tiles = strip.tiles * TILE;
                    let rule = FillRule::NonZero;
                    batch.push_walks(tiles, TILE, rule, drawn.overlap, strip.winding, walks);
                }
            }
            if batch.jobs.len() >= 64 {
                check(&mut batch);
            }
        }
    }
    check(&mut batch);
    (jobs, supersampled)
}

#[test]
fn matches_the_cpu_on_the_bundled_faces_glyphs() {
    bundled_glyphs("gpu", &mut matches_the_cpu);
}

/// Calls `check` on batches of every glyph of each bundled face at 11
/// and 26,5 px, and prints the jobs after `label`. O(g × p) for g glyphs
/// of p pixels each, besides `check`.
fn bundled_glyphs(label: &str, check: Check) {
    for face in crate::test_fonts::bundled() {
        let (jobs, supersampled) = glyphs(face, &[11.0, 26.5], 1, &mut *check);
        assert!(jobs > 100);
        eprintln!(
            "{label} bundled glyphs: {} jobs, {} supersampled",
            number(jobs),
            number(supersampled)
        );
    }
}

#[test]
fn matches_the_cpu_on_the_test_data_s_glyphs() {
    test_data_glyphs("gpu", &mut matches_the_cpu);
}

/// Calls `check` on batches of the glyphs of four of the test data's
/// fonts, and prints the jobs after `label`, or that a font is absent.
/// O(g × p) for g glyphs of p pixels each, besides `check`.
fn test_data_glyphs(label: &str, check: Check) {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/data");
    // A CFF face, a variable TrueType face whose glyphs take the overlap
    // test, and two TrueType faces: their glyphs at 18 px, Light at 41 px,
    // and every 16th of those as strips at 300 px.
    let fonts = [
        ("harfbuzz/test/api/fonts/SourceSansPro-Regular.otf", 1),
        (
            "harfbuzz/test/shape/data/text-rendering-tests/fonts/Selawik-variable.ttf",
            3,
        ),
        ("katex/fonts/KaTeX_Main-Regular.ttf", 3),
        ("katex/fonts/KaTeX_AMS-Regular.ttf", 3),
    ];
    for (path, every) in fonts {
        let Ok(bytes) = std::fs::read(data.join(path)) else {
            not_run(&format!("{label} glyphs"), path);
            continue;
        };
        let face = Arc::new(Face::parse(bytes.into(), 0).expect("the font parses"));
        let (jobs, supersampled) = glyphs(face.clone(), &[18.0, 41.0], every, &mut *check);
        let (strips, _) = glyphs(face, &[300.0], every * 16, &mut *check);
        eprintln!(
            "{label} glyphs: {path}: {} jobs, {} supersampled, {} at 300 px",
            number(jobs),
            number(supersampled),
            number(strips)
        );
    }
}
