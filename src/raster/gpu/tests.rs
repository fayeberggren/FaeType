//! The kernels' interface and layouts, `spirv-val`'s check of their
//! modules, and their coverage, run by the interpreter of the emitted
//! SPIR-V (`crate::shader::interpret`) as a caller records each sequence,
//! against the plain [reference]'s bit for bit, the accumulated cells and
//! the coverage both: on the raster tests' shapes, the open polylines of
//! unions, strips with their gap windings, random overlapping contours, a
//! batch of several sequences, and real glyphs of the bundled faces and of
//! the test data's fonts. No GPU runs here; [`device`] runs the kernels on
//! these batches on one when asked for.

use std::path::Path;
use std::sync::{Arc, OnceLock};

use super::*;
use crate::atlas::MAX_ENTRY;
use crate::face::{Face, FaceInstance, Scratch};
use crate::fit::{Mode, Reference};
use crate::flatten::Polygons;
use crate::raster::tests::{bowl, circle, figure, polygon, star, together};
use crate::raster::{Figure, FillRule, Raster, Walk, reference};
use crate::shader::interpret::{Module, Random};
use crate::shader::tests::validates;
use crate::strips::Tiling;
use crate::test_common::number;
use crate::test_data::not_run;

mod device;
mod vulkan;

/// The most instructions the interpreter may run for a batch that a device
/// takes too: nearly twice the corpus's heaviest batch, the two-sequence
/// one's 143.311.380.
const MAX_INSTRUCTIONS: u64 = 1 << 28;

/// The most workgroups of one dispatch a device takes, 8.192 invocations: the
/// corpus's largest dispatch has 102, and a dispatch that hung would hold few
/// of the shader engines a compositor shares.
const MAX_DEVICE_GROUPS: u32 = 128;

/// Adds the job of `polygons` as they are, which lie in a raster of `size`
/// pixels, to `batch`, from `winding`. O(p) for p points.
fn push(batch: &mut RasterBatch, polygons: &Polygons, size: [u32; 2], winding: i32) {
    let figure = figure(polygons, size);
    batch.push_polylines(size[0], size[1], winding, figure.shape().polylines());
}

/// Makes `figure` the union of `polygons` in a raster of `size` pixels.
/// O(as for [`Figure::set`]).
fn unite(figure: &mut Figure, polygons: &Polygons, [width, height]: [u32; 2]) {
    let raster = Raster {
        x: 0,
        y: 0,
        width,
        height,
    };
    let Polygons { points, ends } = polygons;
    let (work, _) = figure.set(
        points,
        ends,
        |p| p,
        raster,
        Some(FillRule::NonZero),
        [u64::MAX; 2],
    );
    assert!(work.is_some() && !figure.shape().is_large());
}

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
    // 51 jobs of 256 px a side fit the first sequence, and the next starts
    // the second, in which a strip follows it: the top tile row of a 40 px
    // square, whose level side has no walk.
    let square = |side: i32| polygon(&[[0, 0], [side, 0], [side, side], [0, side]]);
    let mut batch = RasterBatch::default();
    for _ in 0..52 {
        push(&mut batch, &square(256 * UNIT), [256; 2], 0);
    }
    let mut tiling = Tiling::default();
    assert!(tiling.build(&figure(&square(40 * UNIT), [40; 2])));
    assert_eq!(batch.push_strip(&tiling, &tiling.strips[0]), 52);
    assert_eq!((batch.points.len(), batch.walks.len()), (52 * 5, 2));
    let mut words = vec![7; 5];
    let tables = batch.words(&mut words);
    assert_eq!(batch.sequences.len(), 2);
    let second = &batch.sequences[1];
    let first = 51 * 5;
    assert_eq!(second.points, first..first + 5);
    assert_eq!((second.jobs.clone(), second.walks.clone()), (51..53, 0..2));
    let plan = plan(second, tables);
    assert_eq!(plan.clear, 4 * (256 * 256 + 48 * 16));
    let accumulate: Vec<Dispatch> = plan.accumulate.collect();
    let push = |first, count, record| Push {
        first,
        count,
        jobs: tables.jobs,
        coverage: second.cells,
        record,
    };
    let (point, walk) = (POINT_WORDS as u32, WALK_WORDS as u32);
    assert_eq!(
        accumulate,
        [
            Dispatch {
                push: push(tables.points + first * point, 5, point),
                groups: 1,
            },
            Dispatch {
                push: push(tables.walks, 2, walk),
                groups: 1,
            }
        ]
    );
    // Each point's record is its place and its job, marked at a polyline's
    // last, each walk's its words.
    let side = 256 * UNIT as u32;
    let points = &words[(tables.points + first * point) as usize..][..5 * POINT_WORDS];
    assert_eq!(points[..6], [0, 0, 51, side, 0, 51]);
    assert_eq!(points[12..], [0, 0, 51 | LAST]);
    let walk = &words[tables.walks as usize..][..WALK_WORDS];
    assert_eq!(walk, batch.walks[0].words());
    assert_eq!(batch.walks[0].tag & !Walk::UP, 52);
    let resolve: Vec<Dispatch> = plan.resolve.collect();
    assert_eq!(resolve.len(), 1);
    let row = ROW_WORDS as u32;
    assert_eq!(resolve[0].push.first, tables.rows + 51 * 256 * row);
    assert_eq!((resolve[0].push.count, resolve[0].groups), (272, 5));
    assert_eq!(resolve[0].push.record, row);
    // The jobs' coverage follows their sequence's cells, in turn.
    assert_eq!(
        coverage(&batch, 52),
        Some(Coverage {
            offset: 4 * u64::from(second.cells + 64 * 256),
            row_length: 48,
            width: 48,
            height: 16,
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
        points: 1..2 + most,
        walks: 3..3 + 2 * most + 5,
        rows: 0..0,
        cells: 12,
        words: 3,
    };
    let tables = Tables {
        jobs: 1,
        rows: 9,
        points: 9,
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
    // The points' dispatches, then the walks'.
    let (point, walk) = (POINT_WORDS as u32, WALK_WORDS as u32);
    let (points, walks) = (9 + point, 2_000_000_000 + 3 * walk);
    assert_eq!(
        counts,
        [
            (points, most, point, MAX_GROUPS),
            (points + most * point, 1, point, 1),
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
    let none = Polygons::default();
    push(&mut batch, &none, [10, 3], 0);
    push(&mut batch, &none, [5, 2], 1);
    let cells = batch.sequences[0].cells;
    assert_eq!(cells, 10 * 3 + 5 * 2);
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
    push(&mut batch, &none, [0, 4], 0);
    push(&mut batch, &none, [4, 0], 0);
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
                assert!(
                    dispatch.groups <= MAX_DEVICE_GROUPS,
                    "a dispatch of {} workgroups passes {MAX_DEVICE_GROUPS}",
                    dispatch.groups
                );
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
                accumulates_the_reference_s_cells(batch, sequence, &scratch, "the kernel");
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
/// from `who`, against the reference's, each a 16.16 sum, so a difference
/// too small to change a coverage byte shows. O(c + w) for c cells crossed
/// and w cells.
fn accumulates_the_reference_s_cells(
    batch: &RasterBatch,
    sequence: &Sequence,
    scratch: &[u32],
    who: &str,
) {
    let cells: Vec<i32> = (sequence.jobs.clone())
        .flat_map(|index| expected(batch, index as usize).0)
        .collect();
    let got = scratch[..cells.len()].iter().map(|&word| word as i32);
    if let Some(at) = got.zip(&cells).position(|(got, &expected)| got != expected) {
        let job = sequence
            .jobs
            .clone()
            .rfind(|&index| batch.jobs[index as usize].cells as usize <= at)
            .expect("a job holds the cell");
        panic!(
            "cell {at} of job {job}: {} from {who}, not {}",
            scratch[at] as i32, cells[at]
        );
    }
}

/// Checks every job of `batch` from the kernels, their invocations in an
/// order `seed` draws, against the reference's coverage, bit for bit;
/// returns the instructions the kernels ran. O(i + c + p) for i
/// instructions run, c cells crossed, and p raster pixels.
fn matches_the_reference(batch: &RasterBatch, seed: u64) -> u64 {
    let (got, ran) = on_the_gpu(batch, &mut Random(seed));
    assert!(
        ran <= MAX_INSTRUCTIONS,
        "a batch of {ran} instructions passes {MAX_INSTRUCTIONS}"
    );
    same_coverage(batch, &got, &expected_coverage(batch), "the kernels");
    ran
}

/// The reference's cells and coverage of job `index` of `batch`. O(c + p) for
/// c cells crossed and p raster pixels.
fn expected(batch: &RasterBatch, index: usize) -> (Vec<i32>, Vec<u8>) {
    let job = &batch.jobs[index];
    let points = &batch.points[job.points.start as usize..job.points.end as usize];
    let lines = points.windows(2).filter(|pair| pair[0][2] & LAST == 0);
    let ends = lines.map(|pair| [pair[0], pair[1]].map(|[x, y, _]| [x as i32, y as i32]));
    let whole = ends.filter_map(|line| reference::walk(line, job.height));
    let walks = &batch.walks[job.walks.start as usize..job.walks.end as usize];
    let walks = whole.chain(walks.iter().copied());
    let size = [job.width, job.height];
    reference::draw(size, job.winding, FillRule::NonZero, walks)
}

/// The reference's coverage of each job of `batch`, rows `width` bytes apart.
/// O(as for [`expected`] of each).
fn expected_coverage(batch: &RasterBatch) -> Vec<Vec<u8>> {
    let jobs = 0..batch.jobs.len();
    jobs.map(|index| expected(batch, index).1).collect()
}

/// Checks each job's coverage `got` from `who` against `expected`, bit for
/// bit. O(p) for p pixels.
fn same_coverage(batch: &RasterBatch, got: &[Vec<u8>], expected: &[Vec<u8>], who: &str) {
    for (index, (got, expected)) in got.iter().zip(expected).enumerate() {
        if got != expected {
            let job = &batch.jobs[index];
            let pixel = got.iter().zip(expected).position(|(a, b)| a != b).unwrap();
            panic!(
                "job {index}, {} × {} from winding {}: pixel ({}, {}) is {} from {who}, not {}",
                job.width,
                job.height,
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
fn matches_the_reference_on_the_raster_tests_shapes() {
    let batch = shapes();
    let ran = matches_the_reference(&batch, SHAPES_SEED);
    eprintln!(
        "gpu shapes: {} jobs, {} instructions",
        number(batch.jobs.len()),
        number(ran)
    );
}

/// The seed of [`shapes`]' check.
const SHAPES_SEED: u64 = 1;

/// The raster tests' shapes from the windings strips' gaps give, the unions
/// of some that overlap, whose polylines are open, and the longest lines, as
/// one batch. O(l) for l lines, and as for the unions.
fn shapes() -> RasterBatch {
    let mut batch = RasterBatch::default();
    for (radius, n) in [(0.7, 8), (3.3, 24), (20.4, 90), (29.9, 160)] {
        let circle = circle(32.25, 31.7, radius, n, true);
        push(&mut batch, &circle, [64, 64], 0);
    }
    let ring = together(&[
        circle(40.0, 36.3, 30.0, 120, true),
        circle(40.0, 36.3, 22.5, 90, false),
    ]);
    // The last of these windings makes a sum of −2³¹.
    for winding in [0, -2, 1, 1 << 15] {
        push(&mut batch, &ring, [80, 72], winding);
    }
    let thin = together(&[
        circle(20.0, 20.0, 15.4, 64, true),
        circle(20.0, 20.0, 15.0, 64, false),
    ]);
    push(&mut batch, &thin, [40, 40], 0);
    let bowl = bowl(30.0, 10.0, 12.0, 25.5, 48);
    push(&mut batch, &bowl, [60, 40], 0);
    // A star whose edges cross, and two circles that overlap the same way,
    // of winding 2 where they do, as they are and as their unions.
    let star = star(24.0, 24.5, 22.0);
    let pair = together(&[
        circle(18.0, 20.0, 14.0, 64, true),
        circle(30.0, 20.3, 14.0, 64, true),
    ]);
    let mut figure = Figure::default();
    for polygons in [star, pair] {
        push(&mut batch, &polygons, [48, 48], 0);
        unite(&mut figure, &polygons, [48, 48]);
        let mut polylines = figure.shape().polylines().contours();
        assert!(polylines.any(|line| line.first() != line.last()));
        assert_eq!(batch.push(&figure), Some(batch.jobs.len() - 1));
    }
    let shallow = polygon(&[[0, 0], [768, 256], [768, 0]]);
    push(&mut batch, &shallow, [3, 1], 0);
    // 1.024 px crossed corner to corner by lines as long as a line may be,
    // shallow and steep, both ways.
    let side = 1024 * 256;
    let extremes = polygon(&[[0, 1], [side, side - 1], [side - 3, 0]]);
    push(&mut batch, &extremes, [1024, 1024], 0);
    batch
}

#[test]
fn matches_the_reference_on_strips_from_their_gap_windings() {
    let jobs = strips(&mut matches_the_reference);
    eprintln!("gpu strips: {} jobs", number(jobs));
}

/// Calls `check` on a batch of a ring, a bowl, and the union of a star and two
/// circles, too large for an atlas entry, as strips, each a job from its
/// gap's winding; returns the jobs. O(l + p) for l lines and p pixels, besides
/// `check`.
fn strips(check: Check) -> usize {
    let ring = together(&[
        circle(150.0, 140.0, 130.0, 360, true),
        circle(150.0, 140.0, 100.5, 300, false),
    ]);
    let bowl = bowl(160.0, 20.0, 60.0, 150.5, 200);
    let crossing = together(&[
        star(160.0, 160.0, 150.0),
        circle(120.0, 200.0, 90.5, 200, true),
        circle(200.0, 150.0, 80.0, 200, true),
    ]);
    let mut united = Figure::default();
    unite(&mut united, &crossing, [320, 320]);
    let mut batch = RasterBatch::default();
    let mut tiling = Tiling::default();
    for figure in [figure(&ring, [300, 280]), figure(&bowl, [320, 180]), united] {
        assert!(tiling.build(&figure));
        assert!(tiling.strips.iter().any(|strip| strip.winding != 0));
        for strip in &tiling.strips {
            batch.push_strip(&tiling, strip);
        }
    }
    check(&batch, 5);
    batch.jobs.len()
}

/// A random closed polygon of `n` points within `width` × `height` raster
/// units. O(n).
fn random_polygon(random: &mut Random, n: usize, width: i32, height: i32) -> Polygons {
    let points: Vec<[i32; 2]> = (0..n)
        .map(|_| {
            [
                random.below(width as u64 + 1) as i32,
                random.below(height as u64 + 1) as i32,
            ]
        })
        .collect();
    polygon(&points)
}

#[test]
fn matches_the_reference_on_random_overlapping_contours() {
    let (jobs, ran) = random_contours(&mut matches_the_reference);
    eprintln!(
        "gpu random contours: {} jobs, {} instructions",
        number(jobs),
        number(ran)
    );
}

/// Calls `check` on 60 batches of up to six jobs of random overlapping
/// contours, of random sizes and windings, some 0 px wide, as they are or as
/// their union; returns the jobs and the instructions `check` reports.
/// O(l + p) for l lines and p pixels, besides `check`.
fn random_contours(check: Check) -> (usize, u64) {
    let mut random = Random(0x9e37_79b9_7f4a_7c15);
    let (mut jobs, mut ran) = (0, 0);
    let mut figure = Figure::default();
    for round in 0..60 {
        let mut batch = RasterBatch::default();
        for _ in 0..1 + random.below(6) {
            // Every tenth round's first jobs may be 0 px wide.
            let width = random.below(70) as u32 + u32::from(round % 10 != 0);
            let height = random.below(70) as u32 + 1;
            let winding = random.below(7) as i32 - 3;
            let (w, h) = (width as i32 * UNIT, height as i32 * UNIT);
            let mut polygons = Vec::new();
            for _ in 0..1 + random.below(4) {
                let n = 3 + random.below(10) as usize;
                polygons.push(random_polygon(&mut random, n, w, h));
            }
            let polygons = together(&polygons);
            if random.below(2) == 0 {
                push(&mut batch, &polygons, [width, height], winding);
            } else {
                unite(&mut figure, &polygons, [width, height]);
                assert_eq!(batch.push(&figure), Some(batch.jobs.len() - 1));
            }
        }
        jobs += batch.jobs.len();
        ran += check(&batch, round + 11);
    }
    (jobs, ran)
}

#[test]
fn matches_the_reference_across_sequences() {
    let ran = matches_the_reference(&sequences(), SEQUENCES_SEED);
    eprintln!("gpu sequences: {} instructions", number(ran));
}

/// The seed of [`sequences`]' check.
const SEQUENCES_SEED: u64 = 9;

/// A batch of two sequences: 13 jobs of 1.024 × 256 px, of which 12 fill the
/// first, and a small one, so the second sequence's coverage starts after its
/// own cells. Their few long rows keep each dispatch within
/// [`MAX_DEVICE_GROUPS`]. O(l) for l lines.
fn sequences() -> RasterBatch {
    let mut batch = RasterBatch::default();
    for k in (0..5).cycle().take(13) {
        let shapes = [
            circle(512.0, 128.0, 100.0 + 5.0 * f64::from(k), 200, true),
            star(512.0, 128.0, 90.0),
        ];
        push(&mut batch, &together(&shapes), [1024, 256], k - 2);
    }
    push(&mut batch, &star(6.0, 6.5, 5.0), [13, 13], 0);
    assert_eq!(batch.sequences.len(), 2);
    batch
}

/// Pushes every `every`th glyph of `face` at `sizes`, alternately unfitted
/// and Light, at the phases a glyph's ID picks, onto batches of 64 jobs,
/// a glyph larger than an atlas entry as its strips, and calls `check` on
/// each batch, without the glyphs that only the CPU draws; returns the
/// jobs. O(g × s × p) for g glyphs, s sizes, and each glyph's p pixels,
/// besides `check`.
fn glyphs(face: Arc<Face>, sizes: &[f32], every: u16, check: Check) -> usize {
    let instance = FaceInstance::new(face.clone(), &[]);
    let mut scratch = Scratch::default();
    let mut batch = RasterBatch::default();
    let mut jobs = 0;
    let mut tiling = Tiling::default();
    let mut check = |batch: &mut RasterBatch| {
        jobs += batch.jobs.len();
        check(batch, u64::from(face.glyph_count) + jobs as u64);
        batch.clear();
    };
    for (index, &size) in sizes.iter().enumerate() {
        for glyph in (0..face.glyph_count).step_by(every as usize) {
            let phase = [f32::from(glyph % 4) / 4.0, f32::from(glyph % 3) / 4.0];
            let mode = if index % 2 == 0 {
                Mode::None
            } else {
                Mode::Light(Reference::LATIN)
            };
            let Some(raster) = instance.raster(glyph, size, phase, mode, &mut scratch) else {
                continue;
            };
            let (width, height) = (raster.width, raster.height);
            if width <= MAX_ENTRY && height <= MAX_ENTRY {
                batch.push(scratch.figure());
            } else if tiling.build(scratch.figure()) {
                for strip in &tiling.strips {
                    batch.push_strip(&tiling, strip);
                }
            }
            if batch.jobs.len() >= 64 {
                check(&mut batch);
            }
        }
    }
    check(&mut batch);
    jobs
}

#[test]
fn matches_the_reference_on_the_bundled_faces_glyphs() {
    bundled_glyphs("gpu", &mut matches_the_reference);
}

/// Calls `check` on batches of every glyph of each bundled face at 11
/// and 26,5 px, and prints the jobs after `label`. O(g × p) for g glyphs
/// of p pixels each, besides `check`.
fn bundled_glyphs(label: &str, check: Check) {
    for face in crate::test_fonts::bundled() {
        let jobs = glyphs(face, &[11.0, 26.5], 1, &mut *check);
        assert!(jobs > 100);
        eprintln!("{label} bundled glyphs: {} jobs", number(jobs));
    }
}

#[test]
fn matches_the_reference_on_the_test_data_s_glyphs() {
    test_data_glyphs("gpu", &mut matches_the_reference);
}

/// Calls `check` on batches of the glyphs of four of the test data's
/// fonts, and prints the jobs after `label`, or that a font is absent.
/// O(g × p) for g glyphs of p pixels each, besides `check`.
fn test_data_glyphs(label: &str, check: Check) {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/data");
    // A CFF face, a variable TrueType face whose glyphs take the union,
    // and two TrueType faces: their glyphs at 18 px, Light at 41 px,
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
        let jobs = glyphs(face.clone(), &[18.0, 41.0], every, &mut *check);
        let strips = glyphs(face, &[300.0], every * 16, &mut *check);
        eprintln!(
            "{label} glyphs: {path}: {} jobs, {} at 300 px",
            number(jobs),
            number(strips)
        );
    }
}
