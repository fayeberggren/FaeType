//! The kernels against the CPU's drawing, bit for bit, in the interpreter for their
//! SPIR-V: on random figures, whole and cut, on strips, on batches of several
//! sequences, and on real glyphs. No GPU runs here; [`device`] runs the same batches on
//! one when asked for.

use std::path::Path;
use std::sync::{Arc, OnceLock};

use super::super::deep::tests::{FOURS, many};
use super::super::form::Kinds;
use super::super::{Drawer, steps};
use super::*;
use crate::face::{Face, FaceInstance, Scratch};
use crate::fit::{Mode, Reference};
use crate::outline::{Command, IDENTITY};
use crate::raster::edges::trace::Trace;
use crate::shader::interpret::{DispatchStats, Module, Random};
use crate::shader::tests::validates;
use crate::test_common::number;
use crate::test_data::not_run;

mod device;
mod vulkan;

/// The most instructions the interpreter may run for a batch that a device takes too.
const MAX_INSTRUCTIONS: u64 = 1 << 28;

/// The most workgroups of one dispatch that a device takes here, 8.192 invocations: one
/// that hung would hold few of the shader engines that a compositor shares.
const MAX_DEVICE_GROUPS: u32 = 128;

/// A batch, and the light of each of its jobs by the CPU.
#[derive(Default)]
pub struct Case {
    pub batch: RasterBatch,
    pub light: Vec<Vec<u8>>,
}

impl Case {
    /// Adds the job of drawing a view of `shape`. O(as for [`Drawer::fill`]).
    fn view(&mut self, shape: &Shape, area: Raster) {
        assert_eq!(self.batch.push_view(shape, area), Some(self.light.len()));
        self.light.push(drawn(shape, &area));
    }

    /// Adds the jobs of the strips of `tiling`, which it is of `shape`. O(as for
    /// [`Drawer::fill`] of each).
    pub fn strips(&mut self, shape: &Shape, tiling: &Tiling) {
        assert_eq!(self.batch.push_strips(tiling), Some(self.light.len()));
        let strips = tiling.strips.iter();
        self.light
            .extend(strips.map(|strip| drawn(shape, &tiling.area(strip))));
    }

    /// Fails unless `got`, from `who`, is the light of its jobs. O(p) for p pixels.
    fn is(&self, got: &[Vec<u8>], who: &str) {
        assert_eq!(got.len(), self.light.len());
        for (index, (got, light)) in got.iter().zip(&self.light).enumerate() {
            let [_, _, width, height, x, y, ..] = self.batch.jobs[index];
            assert_eq!(got.len(), light.len(), "job {index}, {width} × {height}");
            if let Some(at) = got.iter().zip(light).position(|(a, b)| a != b) {
                let (column, row) = (at % width as usize, at / width as usize);
                panic!(
                    "job {index}, {width} × {height} from {}, {}: pixel {column}, {row} is {} from {who}, not {}",
                    x as i32, y as i32, got[at], light[at]
                );
            }
        }
    }

    /// Fails unless the interpreter draws it as the CPU does, in an order of the
    /// invocations that `random` draws, and gives how many instructions it ran.
    /// O(i + p) for i of them and p pixels.
    pub fn check(&self, random: &mut Random) -> u64 {
        let (light, ran) = interpreted(&self.batch, random);
        self.is(&light, "the kernels");
        ran
    }
}

/// What the cases below are checked with.
type Check<'a> = &'a mut dyn FnMut(&Case, &mut Random) -> u64;

/// The kernels' modules.
fn modules() -> &'static [Module; 4] {
    static MODULES: OnceLock<[Module; 4]> = OnceLock::new();
    MODULES.get_or_init(|| {
        [
            Kernel::Accumulate,
            Kernel::Resolve,
            Kernel::Settle,
            Kernel::Local,
        ]
        .map(|kernel| Module::parse(&kernel.spirv()).expect("it decodes"))
    })
}

impl Dispatches {
    /// The same in dispatches that a device takes here.
    fn short(self) -> impl Iterator<Item = Dispatch> {
        let words = self.words;
        self.flat_map(move |Dispatch { push, groups }| {
            (0..groups)
                .step_by(MAX_DEVICE_GROUPS as usize)
                .map(move |before| {
                    let count =
                        (push.count - before * WORKGROUP).min(MAX_DEVICE_GROUPS * WORKGROUP);
                    Dispatch {
                        push: Push {
                            first: push.first + before * words,
                            count,
                            ..push
                        },
                        groups: count.div_ceil(WORKGROUP),
                    }
                })
        })
    }
}

/// What the scratch may hold before a batch is drawn: any numbers, as many as its
/// largest sequence takes. O(w) for w of them.
fn noise(batch: &RasterBatch, random: &mut Random) -> Vec<u32> {
    let words = batch.sequences.iter().map(Sequence::words).max();
    assert!(4 * words.unwrap_or(0) <= SCRATCH);
    (0..words.unwrap_or(0))
        .map(|_| random.next() as u32)
        .collect()
}

/// Adds the light of a sequence's jobs, from `scratch`, to `light`. O(p) for p pixels.
fn copy(batch: &RasterBatch, sequence: &Sequence, scratch: &[u32], light: &mut Vec<Vec<u8>>) {
    for index in sequence.jobs.clone() {
        let Some(coverage) = batch.coverage(sequence, index as usize) else {
            light.push(Vec::new());
            continue;
        };
        let (width, long) = (coverage.width as usize, coverage.row_length as usize);
        let words = &scratch[coverage.offset as usize / 4..][..long / 4 * coverage.height as usize];
        let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_ne_bytes()).collect();
        let rows = bytes.chunks(long).flat_map(|row| &row[..width]);
        light.push(rows.copied().collect());
    }
}

/// The light of each job of a batch, by the interpreter, in an order of the
/// invocations that `random` draws, and how many instructions it ran.
fn interpreted(batch: &RasterBatch, random: &mut Random) -> (Vec<Vec<u8>>, u64) {
    let (light, stats, _) = interpreted_stats(batch, random);
    (light, stats.instructions)
}

/// As [`interpreted`], returning accumulated dynamic stats and total dispatch count.
fn interpreted_stats(
    batch: &RasterBatch,
    random: &mut Random,
) -> (Vec<Vec<u8>>, DispatchStats, u64) {
    // The tables need not start at the first word.
    let mut input = vec![7; 5];
    let tables = batch.words(&mut input);
    let mut scratch = noise(batch, random);
    let mut light = Vec::new();
    let mut total = DispatchStats::default();
    let mut dispatches_ran = 0u64;
    for sequence in &batch.sequences {
        let plan = plan(sequence, tables);
        if plan.clear > 0 {
            scratch[..plan.clear as usize / 4].fill(0);
        }
        for (module, (kernel, dispatches)) in modules().iter().zip(plan.kernels) {
            for Dispatch { push, groups } in dispatches.short() {
                let [input, scratch] = [
                    (INPUT_BINDING, &mut input[..]),
                    (SCRATCH_BINDING, &mut scratch[..]),
                ]
                .map(|(Binding { set, binding }, words)| (set, binding, words));
                let st = module
                    .dispatch_stats(groups, &push.bytes(), &mut [input, scratch], random)
                    .unwrap_or_else(|error| panic!("{kernel:?} {push:?}: {error}"));
                total.instructions += st.instructions;
                total.global_atomics += st.global_atomics;
                total.global_hot_atomics += st.global_hot_atomics;
                total.workgroup_atomics += st.workgroup_atomics;
                total.workgroup_barriers += st.workgroup_barriers;
                dispatches_ran += 1;
            }
        }
        copy(batch, sequence, &scratch, &mut light);
    }
    (light, total, dispatches_ran)
}

/// The light of `shape` in `area` by the CPU.
pub fn drawn(shape: &Shape, area: &Raster) -> Vec<u8> {
    let mut out = vec![0; (area.width * area.height) as usize];
    Drawer::default().fill(
        simd::Kernel::chosen(),
        shape,
        area,
        &mut out,
        area.width as usize,
    );
    out
}

pub fn shape(commands: &[Command], rule: FillRule) -> Shape {
    let (mut trace, mut shape) = (Trace::default(), Shape::default());
    trace.set(commands.iter().copied());
    shape.set(&mut trace, &IDENTITY, rule, usize::MAX);
    shape
}

pub fn real(random: &mut Random) -> f32 {
    random.next() as f32 / u64::MAX as f32
}

/// A closed contour of up to seven lines and curves of any size up to 60
/// pixels, some points on another, in line with it, or a hair from it.
pub fn contour(random: &mut Random) -> Vec<Command> {
    let reach = 60.0 * 2f32.powf(real(random) * -12.0);
    let mut last = [0.0f32; 2];
    let mut point = |random: &mut Random| {
        let mut p: [f32; 2] = std::array::from_fn(|_| (real(random) - 0.5) * reach);
        match random.below(12) {
            0 => p = last,
            1 => p[0] = last[0],
            2 => p[1] = last[1],
            3 => p = last.map(|v| v + (real(random) - 0.5) / 512.0),
            4 => p = p.map(f32::round),
            _ => {}
        }
        last = p;
        p
    };
    let mut commands = vec![Command::Move(point(random))];
    for _ in 0..1 + random.below(7) {
        let [a, b, c] = std::array::from_fn(|_| point(random));
        commands.push(match random.below(3) {
            0 => Command::Line(a),
            1 => Command::Quad(a, b),
            _ => Command::Cubic(a, b, c),
        });
    }
    commands.push(Command::Close);
    commands
}

/// Up to four contours, of which some may lie over others.
pub fn figure(random: &mut Random) -> Vec<Command> {
    (0..1 + random.below(4) * random.below(2))
        .flat_map(|_| contour(random))
        .collect()
}

/// `area` cut or made larger by a few pixels at each side.
pub fn cut(area: Raster, random: &mut Random) -> Raster {
    Raster {
        x: area.x + random.below(8) as i32 - 3,
        y: area.y + random.below(8) as i32 - 3,
        width: random.below(u64::from(area.width) + 4) as u32,
        height: random.below(u64::from(area.height) + 4) as u32,
    }
}

#[test]
fn emits_kernels_that_spirv_val_accepts() {
    const OP_S_DIV: u16 = 135;
    const OP_S_REM: u16 = 138;
    const OP_CONTROL_BARRIER: u16 = 224;
    const OP_ATOMIC_EXCHANGE: u16 = 229;
    const OP_ATOMIC_I_ADD: u16 = 234;
    for (kernel, name) in [
        (Kernel::Accumulate, "edges_accumulate"),
        (Kernel::Resolve, "edges_resolve"),
        (Kernel::Settle, "edges_settle"),
        (Kernel::Local, "edges_local"),
    ] {
        let words = kernel.spirv();
        validates(name, &words);
        let mut const_u32 = std::collections::HashMap::new();
        let (mut insts, mut dev_atomics, mut wg_atomics, mut barriers) = (0usize, 0, 0, 0);
        let mut at = 5;
        while at < words.len() {
            let count = (words[at] >> 16) as usize;
            let opcode = words[at] as u16;
            let ops = &words[at + 1..at + count];
            insts += 1;
            if opcode == 43 && ops.len() == 3 {
                const_u32.insert(ops[1], ops[2]);
            }
            if opcode == OP_ATOMIC_EXCHANGE || opcode == OP_ATOMIC_I_ADD {
                match const_u32.get(&ops[3]).copied() {
                    Some(1) => dev_atomics += 1,
                    Some(2) => wg_atomics += 1,
                    other => panic!("{name}: unexpected atomic scope {other:?}"),
                }
            }
            if opcode == OP_CONTROL_BARRIER {
                barriers += 1;
            }
            assert!(
                opcode != OP_S_DIV && opcode != OP_S_REM,
                "{name}: emitted forbidden signed division/remainder opcode {opcode}"
            );
            at += count;
        }
        if kernel == Kernel::Local {
            assert_eq!(dev_atomics, 0, "edges_local must emit zero device atomics");
        }
        eprintln!(
            "{name}: {} SPIR-V words, {} insts, {dev_atomics} device atomics, {wg_atomics} wg atomics, {barriers} barriers",
            number(words.len()),
            number(insts)
        );
        assert_eq!(words, kernel.spirv());
    }
}

#[test]
fn lays_the_push_constants_out_as_six_words() {
    let push = Push {
        first: 1,
        count: 2,
        jobs: 3,
        figures: 0x0405_0607,
        blocks: 8,
        cells: 9,
    };
    let words = [1, 2, 3, 0x0405_0607, 8, 9].map(u32::to_ne_bytes);
    assert_eq!(push.bytes(), words.as_flattened());
}

/// Dispatches of so many invocations, over entries that make `each` of them.
fn over(count: u32, each: u32) -> Dispatches {
    Dispatches {
        next: Push {
            first: 11,
            count,
            ..Push::default()
        },
        words: ENTRY_WORDS * (WORKGROUP / each),
    }
}

#[test]
fn splits_dispatches_at_the_least_workgroup_count_limit() {
    let of = |all: &[Dispatch]| -> Vec<[u32; 3]> {
        let all = all
            .iter()
            .map(|one| [one.push.first, one.push.count, one.groups]);
        all.collect()
    };
    let most = MAX_GROUPS * WORKGROUP;
    let all: Vec<Dispatch> = over(2 * most + 65, ROWS_EACH).collect();
    // A workgroup takes 4 entries of 16 rows.
    let next = |groups: u32| 11 + groups * 4 * ENTRY_WORDS;
    assert_eq!(
        of(&all),
        [
            [11, most, MAX_GROUPS],
            [next(MAX_GROUPS), most, MAX_GROUPS],
            [next(2 * MAX_GROUPS), 65, 2]
        ]
    );
    assert_eq!(over(0, 8).next(), None);
    let short: Vec<Dispatch> = over(3 * MAX_DEVICE_GROUPS * WORKGROUP / 2, 8)
        .short()
        .collect();
    let (whole, half) = (
        MAX_DEVICE_GROUPS * WORKGROUP,
        MAX_DEVICE_GROUPS * WORKGROUP / 2,
    );
    assert_eq!(
        of(&short),
        [
            [11, whole, MAX_DEVICE_GROUPS],
            [
                11 + MAX_DEVICE_GROUPS * 8 * ENTRY_WORDS,
                half,
                MAX_DEVICE_GROUPS / 2
            ]
        ]
    );
}

/// A square `side` pixels a side from a corner on.
fn square(corner: [f32; 2], side: f32) -> Vec<Command> {
    let [a, b, c, d] = [[0.0, 0.0], [side, 0.0], [side, side], [0.0, side]]
        .map(|v| [v[0] + corner[0], v[1] + corner[1]]);
    use Command::{Close, Line, Move};
    vec![Move(a), Line(b), Line(c), Line(d), Close]
}

#[test]
fn starts_a_sequence_where_the_scratch_is_full() {
    let shape = shape(&square([0.0, 0.0], 256.0), FillRule::NonZero);
    let mut batch = RasterBatch::default();
    // Each takes 256 KiB of cells and 64 KiB of light, so 51 fit, but for the words
    // that are no job's.
    for index in 0..52 {
        assert_eq!(batch.push_view(&shape, shape.pixels()), Some(index));
    }
    let jobs: Vec<_> = batch.sequences.iter().map(|one| one.jobs.clone()).collect();
    assert_eq!(jobs, [0..51, 51..52]);
    let [first, second] = &batch.sequences[..] else {
        unreachable!()
    };
    assert_eq!(
        (first.cells, second.cells),
        (4 + 51 * 256 * 256, 4 + 256 * 256)
    );
    let place = |sequence, index| batch.coverage(sequence, index).unwrap().offset;
    let light = 4 * u64::from(first.cells);
    assert_eq!(place(first, 0), light);
    assert_eq!(place(first, 2), light + 2 * 256 * 256);
    assert_eq!(place(second, 51), 4 * u64::from(second.cells));
    let mut words = vec![0; 9];
    let tables = batch.words(&mut words);
    assert_eq!(tables.jobs, 9);
    let [uses, rows, pixels, locals] = plan(second, tables)
        .kernels
        .map(|(_, all)| all.collect::<Vec<_>>());
    // Four lines in one block, 256 rows, nothing to settle, and no local jobs.
    let push = |first| Push {
        first,
        count: 0,
        jobs: tables.jobs,
        figures: tables.figures,
        blocks: tables.blocks,
        cells: second.cells,
    };
    let of = |first, count, groups| Dispatch {
        push: Push {
            count,
            ..push(first)
        },
        groups,
    };
    assert_eq!(uses, [of(tables.uses + 51 * ENTRY_WORDS, 8, 1)]);
    assert_eq!(rows, [of(tables.rows + 51 * 16 * ENTRY_WORDS, 256, 4)]);
    assert_eq!(pixels, []);
    assert_eq!(locals, []);
}

#[test]
fn pads_rows_to_whole_words() {
    let mut batch = RasterBatch::default();
    let none = Shape::default();
    for [width, height] in [[10, 3], [5, 2], [0, 4], [4, 0]] {
        let area = Raster {
            width,
            height,
            ..Raster::default()
        };
        assert!(batch.push_view(&none, area).is_some());
    }
    let sequence = &batch.sequences[0];
    // Small views go to `Kernel::Local` with zero global cells cleared.
    assert_eq!(sequence.cells, 0);
    assert_eq!(sequence.light_words, (12 * 3 + 8 * 2) / 4);
    assert_eq!(
        batch.coverage(sequence, 1),
        Some(Coverage {
            offset: 12 * 3,
            row_length: 8,
            width: 5,
            height: 2,
        })
    );
    // One of no pixels has nothing to copy.
    let none = [2, 3].map(|index| batch.coverage(sequence, index));
    assert_eq!(none, [None, None]);
}

/// A figure of a shape in its own pixels.
fn figure_of(shape: Shape) -> Figure {
    Figure {
        raster: shape.pixels(),
        shape,
        ..Figure::default()
    }
}

/// So many windings touch each pixel along their edges that a scratch holds no more.
#[test]
fn knows_what_the_scratch_holds() {
    let mut batch = RasterBatch::default();
    let mut tiling = Tiling::default();
    let mut seen = [[false; 2]; 2];
    for scale in [1.0, 16.0] {
        let corners = FOURS[0].map(|at| at.map(|v| v * scale));
        for times in [1, 100, 1_000, 2_000, 2_500, 3_000, 4_000] {
            let figure = figure_of(many(&[(&corners, times)], FillRule::NonZero));
            let whole = figure.raster.width <= MAX_ENTRY;
            batch.clear();
            let fits = if whole {
                batch.push(&figure).is_some()
            } else {
                tiling.build(&figure, &figure.raster);
                batch.push_strips(&tiling).is_some()
            };
            let suits = figure.suits_gpu();
            assert!(fits || !suits, "{times} of {:?}", figure.raster);
            // It never says no where a job fits.
            assert!(!whole || suits == fits, "{times}");
            seen[usize::from(whole)][usize::from(suits)] = true;
        }
    }
    assert_eq!(seen, [[true; 2]; 2]);
}

/// `Figure::suits_gpu` must agree with `RasterBatch::push_strips` when pieces
/// cross multiple disjoint strips in one row (arches) and when a figure's width
/// is not a multiple of `TILE` (including near `VIEW`).
#[test]
fn suits_gpu_matches_push_strips_for_multi_strip_arches_and_unaligned_widths() {
    let mut batch = RasterBatch::default();
    let mut tiling = Tiling::default();

    // 1. Overlapping arches spanning two disjoint strips in row 1, repeated near
    // the scratch limit: before per-strip horizontal clipping, `push_strips`
    // counted each arch's touches once per strip and could reject what `suits_gpu`
    // accepted.
    let mut cmds = Vec::new();
    for k in 0..800 {
        let dy = (k % 7) as f32 * 0.05;
        cmds.extend([
            Command::Move([0.0, 17.0 + dy]),
            Command::Quad([300.0, 2.0 * (8.0 + dy) - 17.0], [600.0, 17.0 + dy]),
            Command::Line([600.0, 40.0 + dy]),
            Command::Line([0.0, 40.0 + dy]),
            Command::Close,
        ]);
    }
    let fig = figure_of(shape(&cmds, FillRule::NonZero));
    assert!(fig.raster.width > MAX_ENTRY);
    tiling.build(&fig, &fig.raster);
    assert!(
        tiling.strips.iter().filter(|s| s.row == 1).count() >= 2,
        "expected an arch row with at least two strips"
    );
    batch.clear();
    let fits = batch.push_strips(&tiling).is_some();
    assert!(
        fits || !fig.suits_gpu(),
        "suits_gpu true but push_strips rejected arches"
    );

    // 2. Unaligned width near `VIEW` (32.753 px -> tiles round up to 32.768 px).
    let wide = figure_of(shape(
        &[
            Command::Move([0.0, 0.5]),
            Command::Line([32_753.0, 0.5]),
            Command::Line([32_753.0, 15.5]),
            Command::Line([0.0, 15.5]),
            Command::Close,
            Command::Move([10.0, 2.0]),
            Command::Line([32_740.0, 2.0]),
            Command::Line([32_740.0, 14.0]),
            Command::Line([10.0, 14.0]),
            Command::Close,
        ],
        FillRule::NonZero,
    ));
    assert_eq!(wide.raster.width, 32_753);
    assert!(wide.suits_gpu());
    tiling.build(&wide, &wide.raster);
    batch.clear();
    assert!(batch.push_strips(&tiling).is_some());
}

#[test]
fn checks_raster_batch_fits_and_guards() {
    assert!(RasterBatch::fits(0, 0));
    assert!(RasterBatch::fits(0, u32::MAX));
    assert!(RasterBatch::fits(u32::MAX, 0));
    assert!(!RasterBatch::fits(u32::MAX, u32::MAX));
    assert!(!RasterBatch::fits(u32::MAX, 1));
    assert!(!RasterBatch::fits(1, u32::MAX));
    assert!(RasterBatch::fits(MAX_ENTRY, MAX_ENTRY));
    assert!(RasterBatch::fits(1830, 1830));
    assert!(!RasterBatch::fits(2048, 2048));

    // Empty tiling adds no figure or blocks and leaves sequences unchanged.
    let mut batch = RasterBatch::default();
    let tiling = Tiling::default();
    assert_eq!(batch.push_strips(&tiling), Some(0));
    assert!(batch.is_empty());
    assert!(batch.figures.is_empty());
    assert!(batch.blocks.is_empty());
    assert!(batch.sequences.is_empty());

    // An oversized view is rejected before mutating any table.
    let shape = shape(&square([0.0, 0.0], 16.0), FillRule::NonZero);
    assert_eq!(
        batch.push_view(
            &shape,
            Raster {
                x: 0,
                y: 0,
                width: 2048,
                height: 2048,
            }
        ),
        None
    );
    assert!(batch.is_empty());
    assert!(batch.figures.is_empty());
    assert!(batch.blocks.is_empty());
    assert!(batch.uses.is_empty());
    assert!(batch.rows.is_empty());
    assert!(batch.pixels.is_empty());
    assert!(batch.sequences.is_empty());
}

/// Puts together the image of `tiling` over `area` from its solid `spans` and
/// the GPU coverage of its strips, starting at `jobs[first]`. O(w × h + s).
fn strips_image(tiling: &Tiling, area: Raster, jobs: &[Vec<u8>], first: usize) -> Vec<u8> {
    let (w, h, tile) = (area.width as usize, area.height as usize, TILE as usize);
    let mut out = vec![0; w * h];
    for span in &tiling.spans {
        let y0 = span.row as usize * tile;
        let x0 = span.column as usize * tile;
        let y1 = (y0 + tile).min(h);
        let x1 = (x0 + span.tiles as usize * tile).min(w);
        for row in y0..y1 {
            out[row * w + x0..row * w + x1].fill(255);
        }
    }
    for (i, strip) in tiling.strips.iter().enumerate() {
        let job_w = strip.tiles as usize * tile;
        let pixels = &jobs[first + i];
        let y0 = strip.row as usize * tile;
        let x0 = strip.column as usize * tile;
        let rows = tile.min(h.saturating_sub(y0));
        let cols = job_w.min(w.saturating_sub(x0));
        for row in 0..rows {
            let src = row * job_w;
            let dst = (y0 + row) * w + x0;
            out[dst..dst + cols].copy_from_slice(&pixels[src..src + cols]);
        }
    }
    out
}

/// Regular polygon of `n` vertices around (`cx`, `cy`) at `radius`. O(n).
fn circle_commands(cx: f32, cy: f32, radius: f32, n: u32, clockwise: bool) -> Vec<Command> {
    let mut commands = Vec::with_capacity(n as usize + 1);
    for i in 0..n {
        let angle = std::f32::consts::TAU * i as f32 / n as f32;
        let angle = if clockwise { angle } else { -angle };
        let p = [cx + radius * angle.cos(), cy + radius * angle.sin()];
        commands.push(if i == 0 {
            Command::Move(p)
        } else {
            Command::Line(p)
        });
    }
    commands.push(Command::Close);
    commands
}

/// Five-pointed self-crossing star around (`cx`, `cy`). O(1).
fn star_commands(cx: f32, cy: f32, radius: f32) -> Vec<Command> {
    let mut commands = Vec::with_capacity(6);
    for i in 0..5 {
        let angle = std::f32::consts::TAU * (i * 2) as f32 / 5.0 - std::f32::consts::FRAC_PI_2;
        let p = [cx + radius * angle.cos(), cy + radius * angle.sin()];
        commands.push(if i == 0 {
            Command::Move(p)
        } else {
            Command::Line(p)
        });
    }
    commands.push(Command::Close);
    commands
}

#[test]
fn draws_mixed_direct_and_strip_jobs_in_one_sequence() {
    let mut case = Case::default();
    let mut tiling = Tiling::default();
    let disk = shape(
        &circle_commands(20.0, 20.0, 14.5, 48, true),
        FillRule::NonZero,
    );
    case.view(&disk, disk.pixels());

    let big = shape(
        &circle_commands(80.0, 80.0, 72.0, 96, true),
        FillRule::NonZero,
    );
    let big_area = big.pixels();
    tiling.tile(simd::Kernel::chosen(), &big, big_area);
    assert!(tiling.strips.iter().any(|s| s.winding != 0));
    assert!(!tiling.spans.is_empty());
    let strip_first = case.light.len();
    case.strips(&big, &tiling);

    let star = shape(&star_commands(24.0, 24.5, 22.0), FillRule::NonZero);
    case.view(&star, star.pixels());

    assert_eq!(case.batch.sequences.len(), 1);
    let (got, ran) = interpreted(&case.batch, &mut Random(17));
    case.is(&got, "the kernels");
    assert_eq!(
        strips_image(&tiling, big_area, &got, strip_first),
        drawn(&big, &big_area)
    );
    eprintln!(
        "gpu mixed sequence: {} jobs, {} instructions",
        number(case.batch.jobs.len()),
        number(ran)
    );
}

#[test]
fn draws_end_to_end_cpu_figure_parity() {
    let mut ran = 0;
    let mut jobs = 0;
    let mut drawer = Drawer::default();
    let mut fig_draw = |fig: &Figure| -> Vec<u8> {
        let Raster { width, height, .. } = fig.raster();
        let mut out = vec![0; (width * height) as usize];
        fig.draw(&mut drawer, &mut out, width as usize);
        out
    };
    let check_batch = |batch: &RasterBatch,
                       direct_jobs: &[(usize, Vec<u8>)],
                       strip_expected: &[(Tiling, Raster, usize, Vec<u8>)],
                       seed: u64| {
        if batch.is_empty() {
            return 0;
        }
        let (got, n) = interpreted(batch, &mut Random(seed));
        assert!(n <= MAX_INSTRUCTIONS);
        for (job, expected) in direct_jobs {
            assert_eq!(
                &got[*job], expected,
                "direct job {job} differs from Figure::draw"
            );
        }
        for (t, area, first, expected) in strip_expected {
            assert_eq!(
                &strips_image(t, *area, &got, *first),
                expected,
                "strip image from job {first} differs from Figure::draw"
            );
        }
        n
    };

    let mut batch = RasterBatch::default();
    let mut direct_expected = Vec::new();
    let mut strip_expected = Vec::new();

    // Direct atlas-sized figures (simple and crossing).
    let mut ring_cmds = circle_commands(20.0, 20.0, 16.0, 64, true);
    ring_cmds.extend(circle_commands(20.0, 20.0, 10.5, 48, false));
    for cmds in [
        circle_commands(16.0, 16.0, 12.25, 48, true),
        ring_cmds,
        star_commands(24.0, 24.5, 22.0),
    ] {
        let fig = figure_of(shape(&cmds, FillRule::NonZero));
        let idx = batch.push(&fig).expect("fits");
        direct_expected.push((idx, fig_draw(&fig)));
    }

    // Strip-sized figures reconstructed with `Tiling::spans`.
    let mut big_ring = circle_commands(150.0, 140.0, 130.0, 180, true);
    big_ring.extend(circle_commands(150.0, 140.0, 100.5, 140, false));
    let mut big_cross = star_commands(120.0, 120.0, 105.0);
    big_cross.extend(circle_commands(90.0, 140.0, 65.5, 96, true));
    for cmds in [big_ring, big_cross] {
        let fig = figure_of(shape(&cmds, FillRule::NonZero));
        let mut t = Tiling::default();
        let area = t.build(&fig, &fig.raster());
        let first = batch.push_strips(&t).expect("fits");
        strip_expected.push((t, area, first, fig_draw(&fig)));
    }
    jobs += batch.jobs.len();
    ran += check_batch(&batch, &direct_expected, &strip_expected, 31);

    // Sampled bundled glyphs at 12, 16, and 18 px (direct) and 300 px (strips).
    // Assert `scratch.fill()` equals both `Figure::draw()` and GPU `RasterBatch`
    // byte-for-byte so `FaceInstance::raster() + Scratch::fill()` cannot diverge.
    let mut scratch = Scratch::default();
    for (face_i, face) in crate::test_fonts::bundled().into_iter().enumerate() {
        let instance = FaceInstance::new(face.clone(), &[]);
        for (size_i, size) in [12.0, 16.0, 18.0].into_iter().enumerate() {
            batch.clear();
            direct_expected.clear();
            strip_expected.clear();
            for glyph in (0..face.glyph_count).step_by(7) {
                let phase = [f32::from(glyph % 4) / 4.0, f32::from(glyph % 3) / 4.0];
                let Some(raster) = instance.raster(glyph, size, phase, Mode::None, &mut scratch)
                else {
                    continue;
                };
                if raster.width <= MAX_ENTRY && raster.height <= MAX_ENTRY {
                    let mut filled = vec![0; (raster.width * raster.height) as usize];
                    scratch.fill(&mut filled, raster.width as usize);
                    let fig = scratch.figure();
                    assert_eq!(
                        raster,
                        fig.raster(),
                        "face {face_i} glyph {glyph} at {size} px: raster differs from Figure::raster"
                    );
                    assert_eq!(
                        filled,
                        fig_draw(fig),
                        "face {face_i} glyph {glyph} at {size} px: scratch.fill differs from Figure::draw"
                    );
                    let idx = batch.push(fig).expect("fits");
                    direct_expected.push((idx, filled));
                }
            }
            jobs += batch.jobs.len();
            ran += check_batch(
                &batch,
                &direct_expected,
                &strip_expected,
                100 + (face_i * 4 + size_i) as u64,
            );
        }

        batch.clear();
        direct_expected.clear();
        strip_expected.clear();
        for glyph in (0..face.glyph_count).step_by(29) {
            let Some(raster) = instance.raster(glyph, 300.0, [0.25, 0.0], Mode::None, &mut scratch)
            else {
                continue;
            };
            let fig = scratch.figure();
            let mut t = Tiling::default();
            let area = t.build(fig, &raster);
            let first = batch.push_strips(&t).expect("fits");
            strip_expected.push((t, area, first, fig_draw(fig)));
            if batch.jobs.len() >= 64 {
                jobs += batch.jobs.len();
                ran += check_batch(&batch, &direct_expected, &strip_expected, 200 + jobs as u64);
                batch.clear();
                strip_expected.clear();
            }
        }
        jobs += batch.jobs.len();
        ran += check_batch(
            &batch,
            &direct_expected,
            &strip_expected,
            300 + face_i as u64,
        );
    }
    eprintln!(
        "gpu end-to-end cpu==gpu: {} jobs, {} instructions",
        number(jobs),
        number(ran)
    );
}

#[test]
fn draws_even_odd_direct_and_strips_as_the_cpu_does() {
    let mut batch = RasterBatch::default();
    let mut drawer = Drawer::default();
    let mut fig_draw = |fig: &Figure| -> Vec<u8> {
        let Raster { width, height, .. } = fig.raster();
        let mut out = vec![0; (width * height) as usize];
        fig.draw(&mut drawer, &mut out, width as usize);
        out
    };
    let mut direct = Vec::new();
    let mut stripped = Vec::new();

    let mut nested_small = square([0.0, 0.0], 16.0);
    nested_small.extend(square([4.0, 4.0], 8.0));
    let mut pair_small = circle_commands(18.0, 20.0, 14.0, 48, true);
    pair_small.extend(circle_commands(30.0, 20.3, 14.0, 48, true));
    for cmds in [nested_small, star_commands(24.0, 24.5, 22.0), pair_small] {
        let fig = figure_of(shape(&cmds, FillRule::EvenOdd));
        let idx = batch.push(&fig).expect("fits");
        direct.push((idx, fig_draw(&fig)));
    }

    let mut nested_large = square([0.0, 0.0], 240.0);
    nested_large.extend(square([60.0, 60.0], 120.0));
    let mut cross_large = star_commands(140.0, 140.0, 125.0);
    cross_large.extend(circle_commands(140.0, 140.0, 80.5, 120, true));
    for cmds in [nested_large, cross_large] {
        let fig = figure_of(shape(&cmds, FillRule::EvenOdd));
        let mut t = Tiling::default();
        let area = t.build(&fig, &fig.raster());
        let first = batch.push_strips(&t).expect("fits");
        stripped.push((t, area, first, fig_draw(&fig)));
    }

    let (got, ran) = interpreted(&batch, &mut Random(37));
    assert!(ran <= MAX_INSTRUCTIONS);
    for (job, expected) in direct {
        assert_eq!(got[job], expected, "even-odd job {job} differs");
    }
    for (t, area, first, expected) in stripped {
        assert_eq!(
            strips_image(&t, area, &got, first),
            expected,
            "even-odd strip from job {first} differs"
        );
    }
    eprintln!(
        "gpu even-odd: {} jobs, {} instructions",
        number(batch.jobs.len()),
        number(ran)
    );
}

#[test]
fn draws_edge_and_stress_cases_as_the_cpu_does() {
    let mut ran = 0;

    // 1. Empty shape (no accumulate dispatches) and cut interior views.
    let mut solid = Case::default();
    let empty_shape = Shape::default();
    solid.view(
        &empty_shape,
        Raster {
            x: 0,
            y: 0,
            width: 7,
            height: 3,
        },
    );
    let mut words = Vec::new();
    let tables = solid.batch.words(&mut words);
    let solid_plan = plan(&solid.batch.sequences[0], tables);
    assert_eq!(solid_plan.kernels[0].1.clone().count(), 0);
    // Cut view entirely inside a large square (solid nonzero winding from edges left of view).
    let big_sq = shape(&square([-20.0, -20.0], 60.0), FillRule::NonZero);
    solid.view(
        &big_sq,
        Raster {
            x: 0,
            y: 0,
            width: 7,
            height: 3,
        },
    );
    assert_eq!(solid.light[1], vec![255; 21]);
    ran += solid.check(&mut Random(41));

    // 2. Zero-width and zero-height jobs interleaved with normal jobs.
    let mut mixed_empty = Case::default();
    let disk = shape(
        &circle_commands(10.0, 10.0, 8.25, 32, true),
        FillRule::NonZero,
    );
    let star = shape(&star_commands(15.0, 15.0, 12.0), FillRule::NonZero);
    for area in [
        Raster {
            x: 0,
            y: 0,
            width: 0,
            height: 0,
        },
        Raster {
            x: 0,
            y: 0,
            width: 0,
            height: 5,
        },
        Raster {
            x: 0,
            y: 0,
            width: 5,
            height: 0,
        },
    ] {
        mixed_empty.view(&disk, area);
    }
    assert!(mixed_empty.batch.uses.is_empty());
    assert!(mixed_empty.batch.rows.is_empty());
    assert!(mixed_empty.batch.pixels.is_empty());
    mixed_empty.view(&disk, disk.pixels());
    mixed_empty.view(
        &star,
        Raster {
            x: 0,
            y: 0,
            width: 0,
            height: 3,
        },
    );
    mixed_empty.view(
        &star,
        Raster {
            x: 0,
            y: 0,
            width: 12,
            height: 0,
        },
    );
    mixed_empty.view(&star, star.pixels());
    assert_eq!(mixed_empty.batch.jobs.len(), 7);
    let seq = &mixed_empty.batch.sequences[0];
    for idx in [0, 1, 2, 4, 5] {
        assert_eq!(mixed_empty.batch.coverage(seq, idx), None);
    }
    for idx in [3, 6] {
        assert!(mixed_empty.batch.coverage(seq, idx).is_some());
    }
    ran += mixed_empty.check(&mut Random(43));

    // 3. Narrow widths 1..=5 px (all four resolve byte-packing lanes).
    let mut narrow = Case::default();
    for width in 1..=5u32 {
        let w = width as f32;
        let tri = [
            Command::Move([0.0, 0.0]),
            Command::Line([w, 7.0]),
            Command::Line([0.0, 7.0]),
            Command::Close,
        ];
        for rule in [FillRule::NonZero, FillRule::EvenOdd] {
            let s = shape(&tri, rule);
            narrow.view(
                &s,
                Raster {
                    x: 0,
                    y: 0,
                    width,
                    height: 7,
                },
            );
        }
    }
    ran += narrow.check(&mut Random(47));

    // 4. Exact-edge and exact-corner shapes in all four orientations plus diagonals.
    let mut edges = Case::default();
    let (w, h) = (6.0f32, 5.0f32);
    use Command::{Close, Line, Move};
    let edge_shapes = [
        vec![
            Move([0.0, 0.0]),
            Line([w, 0.0]),
            Line([w, h]),
            Line([0.0, h]),
            Close,
        ],
        vec![
            Move([0.0, 0.0]),
            Line([0.0, h]),
            Line([w, h]),
            Line([w, 0.0]),
            Close,
        ],
        vec![Move([0.0, 0.0]), Line([w, h]), Line([w, 0.0]), Close],
        vec![Move([w, h]), Line([0.0, 0.0]), Line([0.0, h]), Close],
        vec![Move([w, 0.0]), Line([0.0, h]), Line([0.0, 0.0]), Close],
        vec![Move([0.0, h]), Line([w, 0.0]), Line([w, h]), Close],
        square([0.0, 0.0], 4.0),
        vec![
            Move([4.0, 4.0]),
            Line([0.0, 4.0]),
            Line([0.0, 0.0]),
            Line([4.0, 0.0]),
            Close,
        ],
    ];
    for (i, cmds) in edge_shapes.into_iter().enumerate() {
        let (width, height) = if i < 6 { (6, 5) } else { (4, 4) };
        let s = shape(&cmds, FillRule::NonZero);
        edges.view(
            &s,
            Raster {
                x: 0,
                y: 0,
                width,
                height,
            },
        );
    }
    ran += edges.check(&mut Random(53));

    // 5. Steepest and shallowest long lines across 1.024 px.
    let mut extremes = Case::default();
    let long = 1024.0f32;
    let extreme_cases = [
        (
            [1024, 1],
            vec![
                Move([long, 0.0]),
                Line([0.0, 1.0]),
                Line([long, 1.0]),
                Close,
            ],
        ),
        (
            [1024, 1],
            vec![Move([long, 1.0]), Line([0.0, 0.0]), Line([0.0, 1.0]), Close],
        ),
        (
            [1024, 1],
            vec![
                Move([0.0, 0.0]),
                Line([long, 0.01]),
                Line([long, 0.0]),
                Close,
            ],
        ),
        (
            [1024, 1],
            vec![
                Move([long, 0.0]),
                Line([0.0, 0.01]),
                Line([0.0, 0.0]),
                Close,
            ],
        ),
        (
            [1, 1024],
            vec![
                Move([0.0, 0.0]),
                Line([0.01, long]),
                Line([0.0, long]),
                Close,
            ],
        ),
        (
            [1, 1024],
            vec![
                Move([0.01, 0.0]),
                Line([0.0, long]),
                Line([0.01, long]),
                Close,
            ],
        ),
    ];
    for ([width, height], cmds) in extreme_cases {
        let s = shape(&cmds, FillRule::NonZero);
        extremes.view(
            &s,
            Raster {
                x: 0,
                y: 0,
                width,
                height,
            },
        );
    }
    ran += extremes.check(&mut Random(59));

    // 6. Extreme winding `-(1 << 21)` where `winding << 10 == i32::MIN`.
    let mut min_sum = RasterBatch::default();
    let area = Raster {
        x: 0,
        y: 0,
        width: 5,
        height: 2,
    };
    for even_odd in [false, true] {
        min_sum.hold([0, 0, 5, 2], [0; 4], even_odd);
        let left = 2 * (-(1 << 21));
        let px = pixels_of(&area);
        let total = room(px, px / 4, 0).expect("fits");
        min_sum.append_jobs(
            min_sum.uses.len(),
            [0; 4],
            total,
            0,
            [(area, left)].into_iter(),
        );
    }
    let (min_got, n) = interpreted(&min_sum, &mut Random(63));
    ran += n;
    assert_eq!(min_got[0], vec![255; 10], "i32::MIN nonzero sum must fill");
    assert_eq!(
        min_got[1],
        vec![0; 10],
        "i32::MIN even-odd sum must be empty"
    );

    eprintln!("gpu edge and stress: {} instructions", number(ran));
}

#[test]
fn lds_small_jobs_run_single_pass_with_zero_global_atomics() {
    // Clean small shapes up to exact 64x64 (unpadded LDS limit) + overlapping
    // NonZero and EvenOdd small shapes all route to Kernel::Local with 0 global atomics.
    let mut case = Case::default();
    for rule in [FillRule::NonZero, FillRule::EvenOdd] {
        let small_sq = shape(&square([0.3, 0.7], 15.0), rule);
        case.view(&small_sq, small_sq.pixels());
        let max_clean = shape(&square([0.0, 0.0], 64.0), rule);
        case.view(
            &max_clean,
            Raster {
                x: 0,
                y: 0,
                width: 64,
                height: 64,
            },
        );
        let star = shape(&star_commands(16.0, 16.3, 14.0), rule);
        case.view(&star, star.pixels());
        let corners = [[2.3, 1.1], [12.9, 3.4], [10.2, 13.8], [1.7, 9.5]];
        let moved = corners.map(|[x, y]| [x + 2.6, y + 1.3]);
        let overlap = many(&[(&corners, 3), (&moved, -2)], rule);
        case.view(&overlap, overlap.pixels());
    }
    assert_eq!(case.batch.sequences.len(), 1);
    let seq = &case.batch.sequences[0];
    assert_eq!(seq.cells, 0, "local-only sequence clears zero global cells");
    assert_eq!(seq.touches, 0);
    assert!(seq.uses.is_empty() && seq.rows.is_empty() && seq.pixels.is_empty());
    assert_eq!(seq.locals.len(), case.light.len());

    let mut words = Vec::new();
    let tables = case.batch.words(&mut words);
    let p = plan(seq, tables);
    assert_eq!(p.clear, 0);
    assert_eq!(p.kernels[0].1.clone().count(), 0);
    assert_eq!(p.kernels[1].1.clone().count(), 0);
    assert_eq!(p.kernels[2].1.clone().count(), 0);
    assert_eq!(p.kernels[3].1.clone().count(), 1);

    let (got, stats, dispatches) = interpreted_stats(&case.batch, &mut Random(101));
    case.is(&got, "edges_local");
    assert_eq!(dispatches, 1);
    assert_eq!(stats.global_atomics, 0);
    assert_eq!(stats.global_hot_atomics, 0);
    assert!(stats.workgroup_atomics > 0);
    assert!(stats.workgroup_barriers > 0);
    eprintln!(
        "gpu lds small batch: {} jobs, {} dispatch, 0 global atomics, {} lds atomics, {} instructions",
        case.light.len(),
        dispatches,
        number(stats.workgroup_atomics),
        number(stats.instructions)
    );
}

#[test]
fn lds_boundary_falls_back_to_global_with_batched_touch_counter() {
    // 1. 64x65 clean exceeds 16 KiB LDS -> routes to global path.
    let mut case = Case::default();
    let tall = shape(&square([0.0, 0.0], 64.0), FillRule::NonZero);
    case.view(
        &tall,
        Raster {
            x: 0,
            y: 0,
            width: 64,
            height: 65,
        },
    );
    // 2. Large overlapping glyph (80x80) routes to global path with workgroup-batched scratch[0].
    let corners = FOURS[0].map(|[x, y]| [x * 4.5, y * 4.5]);
    let shifted = corners.map(|[x, y]| [x + 8.3, y + 6.7]);
    let big_overlap = many(&[(&corners, 6), (&shifted, -3)], FillRule::EvenOdd);
    case.view(&big_overlap, big_overlap.pixels());
    // 3. Small shape with excessive touches (> LDS_WORDS) also falls back cleanly to global path.
    let tiny = FOURS[0].map(|[x, y]| [x * 0.5, y * 0.5]);
    let dense = many(&[(&tiny, 200)], FillRule::NonZero);
    case.view(&dense, dense.pixels());

    let seq = &case.batch.sequences[0];
    assert!(seq.locals.is_empty(), "all three exceed LDS_WORDS");
    assert!(!seq.uses.is_empty() && !seq.rows.is_empty() && !seq.pixels.is_empty());

    let mut words = Vec::new();
    let tables = case.batch.words(&mut words);
    let acc_groups: u64 = plan(seq, tables).kernels[0]
        .1
        .clone()
        .map(|d| u64::from(d.groups))
        .sum();

    let (got, stats, _) = interpreted_stats(&case.batch, &mut Random(103));
    case.is(&got, "batched global");
    assert!(
        stats.global_hot_atomics <= acc_groups,
        "expected at most 1 global scratch[0] atomic per workgroup ({acc_groups}), got {}",
        stats.global_hot_atomics
    );
    eprintln!(
        "gpu batched global fallback: {} acc workgroups, {} hot scratch[0] atomics (vs {} total touches bound), {} instructions",
        acc_groups,
        stats.global_hot_atomics,
        seq.touches,
        number(stats.instructions)
    );
}

#[test]
fn lds_cjk_and_selawik_overlapping_glyphs_zero_global_atomics() {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/data");
    let corpora = [
        (
            "source-han-sans/Variable/OTF/Subset/SourceHanSansJP-VF.otf",
            &[16.0f32, 32.0][..],
            "日本語の文字描画と重複輪郭の検証漢字鬱響警",
        ),
        (
            "harfbuzz/test/shape/data/text-rendering-tests/fonts/Selawik-variable.ttf",
            &[16.0f32, 24.0][..],
            "Sphinx of black quartz, judge my vow! 0123456789",
        ),
    ];
    for (path, sizes, text) in corpora {
        let Ok(bytes) = std::fs::read(data.join(path)) else {
            not_run("gpu lds corpus", path);
            continue;
        };
        let face = Arc::new(Face::parse(bytes.into(), 0).expect("font parses"));
        let instance = FaceInstance::new(face, &[]);
        let mut scratch = Scratch::default();
        for &size in sizes {
            let mut case = Case::default();
            let mut seen = Vec::new();
            for c in text.chars() {
                let Some(gid) = instance.glyph(c).filter(|g| !seen.contains(g)) else {
                    continue;
                };
                seen.push(gid);
                let Some(raster) =
                    instance.raster(gid, size, [0.25, 0.0], Mode::None, &mut scratch)
                else {
                    continue;
                };
                case.view(&scratch.figure().shape, raster);
            }
            if case.light.is_empty() {
                continue;
            }
            let (got, stats, dispatches) = interpreted_stats(&case.batch, &mut Random(209));
            case.is(&got, path);
            let local_jobs: usize = case.batch.sequences.iter().map(|s| s.locals.len()).sum();
            let global_jobs = case.light.len() - local_jobs;
            eprintln!(
                "gpu lds {path} @ {size}px: {} local / {} global jobs, {} dispatches, {} global atomics ({} hot), {} lds atomics, {} instructions",
                local_jobs,
                global_jobs,
                dispatches,
                number(stats.global_atomics),
                number(stats.global_hot_atomics),
                number(stats.workgroup_atomics),
                number(stats.instructions)
            );
            if global_jobs == 0 {
                assert_eq!(stats.global_atomics, 0);
                assert_eq!(stats.global_hot_atomics, 0);
                assert_eq!(dispatches, case.batch.sequences.len() as u64);
            }
        }
    }
}

#[test]
fn draws_a_tall_wraparound_job_as_the_cpu_does() {
    // 1 × 40.000 job: 2.500 resolve entries across 625 workgroups, exercising
    // multi-chunk `Dispatches::short()` and heights past 32.768.
    let h = 40_000.0f32;
    let cmds = [
        Command::Move([0.0, 0.0]),
        Command::Line([1.0, h]),
        Command::Line([0.0, h]),
        Command::Close,
    ];
    let s = shape(&cmds, FillRule::NonZero);
    let area = Raster {
        x: 0,
        y: 0,
        width: 1,
        height: 40_000,
    };
    let mut case = Case::default();
    case.view(&s, area);
    let ran = case.check(&mut Random(61));
    eprintln!("gpu tall wraparound: {} instructions", number(ran));
}

#[test]
fn draws_what_the_cpu_draws() {
    let mut total = 0;
    let most = random_figures(12, &mut |case, random| {
        let n = case.check(random);
        total += n;
        n
    });
    eprintln!(
        "gpu figures: {} instructions (at most {} per batch)",
        number(total),
        number(most)
    );
}

/// Checks `count` batches of random figures, whole and cut, and gives the most that a
/// check gave.
fn random_figures(count: usize, check: Check) -> u64 {
    let mut random = Random(24);
    let mut most = 0;
    for _ in 0..count {
        let mut case = Case::default();
        for _ in 0..16 {
            let rule = [FillRule::NonZero, FillRule::EvenOdd][random.below(2) as usize];
            let shape = shape(&figure(&mut random), rule);
            let mut area = shape.pixels();
            if random.below(2) == 0 {
                area = cut(area, &mut random);
            }
            case.view(&shape, area);
        }
        most = most.max(check(&case, &mut random));
    }
    most
}

#[test]
fn draws_any_number_of_windings_as_the_cpu_does() {
    let ran = windings(&mut Case::check);
    eprintln!("gpu windings: {} instructions", number(ran));
}

/// Checks figures drawn so many times that neither five bits nor sixteen hold their
/// windings, whole and cut.
fn windings(check: Check) -> u64 {
    let mut random = Random(31);
    let mut case = Case::default();
    for (i, times) in [3, 9, 23, 24, 31, 40, 64, 130].into_iter().enumerate() {
        for rule in [FillRule::NonZero, FillRule::EvenOdd] {
            let corners = |by: f32| FOURS[i % 2].map(|[x, y]| [x / 3.0 + by, y / 3.0]);
            let moved = [corners(0.0), corners(0.7), corners(3.3)];
            let figures: [(&[_], _); 3] =
                [(&moved[0], times), (&moved[1], -times / 2), (&moved[2], 1)];
            let shape = many(&figures, rule);
            let mut area = shape.pixels();
            if i % 3 == 0 {
                area = cut(area, &mut random);
            }
            case.view(&shape, area);
        }
    }
    check(&case, &mut random)
}

#[test]
fn draws_every_sequence_as_the_cpu_does() {
    let ran = sequences(&mut Case::check);
    eprintln!("gpu sequences: {} instructions", number(ran));
}

/// Checks a batch of two sequences: wide jobs, of which the last doesn't fit the first
/// one's, and a small one.
fn sequences(check: Check) -> u64 {
    let mut random = Random(9);
    let mut case = Case::default();
    let area = Raster {
        x: -7,
        y: 0,
        width: 2048,
        height: 128,
    };
    for k in 0..7 {
        // Two squares that lie over one another in few rows of many pixels.
        let long = |y: f32| {
            let [a, b, c, d] = [
                [0.0, y],
                [2000.0, y + 9.0],
                [1990.0, y + 30.0],
                [40.0, y + 21.0],
            ];
            use Command::{Close, Line, Move};
            [Move(a), Line(b), Line(c), Line(d), Close]
        };
        let commands = [long(3.0 * k as f32), long(12.5 + 4.0 * k as f32)].concat();
        case.view(&shape(&commands, FillRule::NonZero), area);
    }
    let small = shape(&square([1.3, 2.6], 9.0), FillRule::NonZero);
    case.view(&small, small.pixels());
    assert_eq!(case.batch.sequences.len(), 2);
    check(&case, &mut random)
}

/// Checks batches of 64 jobs or more of every `every`th glyph of `face` at `sizes`,
/// one unfitted and the next Light, at a place that its number picks, a glyph larger
/// than an atlas entry as its strips, and gives how many jobs there were.
fn glyphs(face: Arc<Face>, sizes: &[f32], every: u16, check: Check) -> usize {
    let instance = FaceInstance::new(face.clone(), &[]);
    let (mut scratch, mut tiling) = (Scratch::default(), Tiling::default());
    let (mut case, mut random, mut jobs) = (Case::default(), Random(77), 0);
    let mut flush = |case: &mut Case| {
        jobs += case.light.len();
        check(case, &mut random);
        *case = Case::default();
    };
    for (index, &size) in sizes.iter().enumerate() {
        for glyph in (0..face.glyph_count).step_by(every.into()) {
            let phase = [f32::from(glyph % 4) / 4.0, f32::from(glyph % 3) / 4.0];
            let mode = if index % 2 == 0 {
                Mode::None
            } else {
                Mode::Light(Reference::LATIN)
            };
            let Some(raster) = instance.raster(glyph, size, phase, mode, &mut scratch) else {
                continue;
            };
            let figure = scratch.figure();
            assert!(figure.suits_gpu());
            if raster.width.max(raster.height) <= MAX_ENTRY {
                case.view(&figure.shape, raster);
            } else {
                tiling.build(figure, &raster);
                case.strips(&figure.shape, &tiling);
            }
            if case.light.len() >= 64 {
                flush(&mut case);
            }
        }
    }
    flush(&mut case);
    jobs
}

#[test]
fn draws_the_bundled_faces_glyphs_as_the_cpu_does() {
    bundled_glyphs("gpu", &mut Case::check);
}

/// Checks every glyph of each bundled face at 11 and 26,5 px, and prints how many jobs
/// and instructions that were after `label`.
fn bundled_glyphs(label: &str, check: Check) {
    for face in crate::test_fonts::bundled() {
        let mut ran = 0;
        let jobs = glyphs(face, &[11.0, 26.5], 1, &mut |case, random| {
            let n = check(case, random);
            ran += n;
            n
        });
        assert!(jobs > 100);
        eprintln!(
            "{label} bundled glyphs: {} jobs, {} instructions",
            number(jobs),
            number(ran)
        );
    }
}

#[test]
fn draws_the_test_data_s_glyphs_as_the_cpu_does() {
    test_data_glyphs("gpu", &mut Case::check);
}

/// Checks glyphs of four of the test data's fonts, and prints how many jobs and
/// instructions that were after `label`, or that a font is absent.
fn test_data_glyphs(label: &str, check: Check) {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/data");
    // A CFF face, a variable TrueType face whose contours overlap, and two TrueType
    // faces: their glyphs at 18 px, Light at 41 px, and every 16th of those as strips
    // at 300 px.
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
        let mut ran = 0;
        let mut counted = |case: &Case, random: &mut Random| {
            let n = check(case, random);
            ran += n;
            n
        };
        let jobs = glyphs(face.clone(), &[18.0, 41.0], every, &mut counted);
        let strips = glyphs(face, &[300.0], every * 16, &mut counted);
        eprintln!(
            "{label} glyphs: {path}: {} jobs, {} at 300 px, {} instructions",
            number(jobs),
            number(strips),
            number(ran)
        );
    }
}

/// A number without bounds, or none once something had to be known of one that
/// 32 bits don't hold.
#[derive(Clone, Copy, Debug)]
struct Exact(Option<i64>);

impl Exact {
    fn with(self, other: Exact, f: impl Fn(i64, i64) -> i64) -> Exact {
        Exact(self.0.zip(other.0).map(|(a, b)| f(a, b)))
    }

    /// Itself, if 32 bits hold it.
    fn held(self) -> Exact {
        Exact(self.0.filter(|v| i32::try_from(*v).is_ok()))
    }
}

macro_rules! operators {
    ($($operator:ident $name:ident $f:expr;)*) => { $(
        impl std::ops::$operator for Exact {
            type Output = Exact;
            fn $name(self, other: Exact) -> Exact {
                self.with(other, $f)
            }
        }
    )* };
}
operators! {
    Add add |a, b| a + b;
    Sub sub |a, b| a - b;
    Mul mul |a, b| a * b;
    BitAnd bitand |a, b| a & b;
}

impl Number for Exact {
    type Test = Option<bool>;

    fn all(self, value: i32) -> Exact {
        Exact(Some(value.into()))
    }
    fn min(self, other: Exact) -> Exact {
        self.held().with(other.held(), i64::min)
    }
    fn max(self, other: Exact) -> Exact {
        self.held().with(other.held(), i64::max)
    }
    fn up<const N: i32>(self) -> Exact {
        Exact(self.0.map(|v| v << N))
    }
    fn down<const N: i32>(self) -> Exact {
        Exact(self.held().0.map(|v| v >> N))
    }
    fn over(self, other: Exact) -> Exact {
        let small = |v: Exact, least: i64| Exact(v.0.filter(|v| (least..1 << 24).contains(v)));
        small(self, 0).with(small(other, 1), |a, b| a / b)
    }
    fn above(self, other: Exact) -> Option<bool> {
        self.held().0.zip(other.held().0).map(|(a, b)| a > b)
    }
    fn or(self, other: Exact, test: Option<bool>) -> Exact {
        test.map_or(Exact(None), |test| if test { other } else { self })
    }
}

/// Sums and products may wrap on the way. But whatever is compared, shifted
/// down, or divided must be the true number, or the light is any.
#[test]
fn knows_every_number_that_it_acts_on() {
    let mut random = Random(5);
    for _ in 0..3_000 {
        let mut commands = contour(&mut random);
        // As it is, or as large as numbers get.
        let scale = 2f32.powi(random.below(14) as i32 * random.below(2) as i32);
        for command in &mut commands {
            match command {
                Command::Move(a) | Command::Line(a) => *a = a.map(|v| v * scale),
                Command::Quad(a, b) => [*a, *b] = [*a, *b].map(|p| p.map(|v| v * scale)),
                Command::Cubic(a, b, c) => {
                    [*a, *b, *c] = [*a, *b, *c].map(|p| p.map(|v| v * scale));
                }
                Command::Close => {}
            }
        }
        let shape = shape(&commands, FillRule::NonZero);
        let place = shape.place(Scalar);
        for placed in (0..place.len()).filter_map(|at| place.eight(at, false)) {
            let Kinds {
                steep,
                upright,
                flat,
                ..
            } = placed.kinds();
            for i in steps::bits((steep | upright | flat).into()) {
                let flat = flat >> i & 1;
                let exact = |v: i32| Exact(Some(v.into()));
                let side = usize::from(flat);
                let sides = [side, side + 2].map(|i| exact(shape.bounds[i] * ONE));
                let piece = placed.piece(i);
                let (first, end) = (piece[0] >> 10, (piece[1] + ONE - 1) >> 10);
                for line in (first..end).step_by(1 + (end - first) as usize / 100) {
                    let s = step(&piece.map(exact), exact(line), sides);
                    let changes = if flat == 0 {
                        s.steep().to_vec()
                    } else {
                        [s.flat(), s.flat_second(), s.flat_third()].concat()
                    };
                    let known = changes.iter().all(|v| v.held().0.is_some());
                    assert!(known, "line {line} of {piece:?} in {:?}", shape.bounds);
                }
            }
        }
    }
}
