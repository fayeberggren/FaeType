//! The GPU executor's coverage kernels (`docs/design.md`, Rasterisation),
//! as SPIR-V 1.5 compute modules for Vulkan, written with the kernel
//! builder: accumulation, one invocation per line or walk, adding each
//! cell's area and cover with atomic integer adds, and resolution, one
//! invocation per coverage row, writing four 8-bit values per word. Both read a
//! [`RasterBatch`]'s words and the scratch, and give the CPU executor's
//! integer results ([`super::accumulate`], [`super::resolve`]) value for
//! value, so their coverage equals
//! [`CpuRasterizer`](super::CpuRasterizer)'s bit for bit; integer addition
//! is associative, so the order of the adds does not matter. A strip of
//! [`crate::strips`] is a job like any other, its rows' sums starting from
//! its gap winding.
//!
//! Each kernel's interface:
//!
//! | Part | Layout |
//! |---|---|
//! | Workgroup | [`WORKGROUP`] × 1 × 1 invocations; invocation x takes the line, walk, or row whose record starts at word `first` + x × `record` of the input, [`LINE_WORDS`], [`WALK_WORDS`], or [`ROW_WORDS`], and those from `count` on do nothing |
//! | [`INPUT_BINDING`] | Read-only storage buffer of `u32`: the words [`RasterBatch::words`](super::RasterBatch::words) lays out |
//! | [`SCRATCH_BINDING`] | Read-write storage buffer of `i32`, [`SCRATCH`](super::SCRATCH) bytes: a sequence's accumulation cells from word 0, then its coverage, four 8-bit values per word, rows padded to whole words |
//! | Push constants | [`Push`], 20 bytes at offset 0 |
//!
//! For each sequence of a batch, [`plan`] gives the clear of its cells and
//! the dispatches of each kernel, and [`coverage`] where each of its jobs'
//! coverage lies for the copies into the pages.
//!
//! The atomics take `Device` scope, so a device that enables the
//! `vulkanMemoryModel` feature must enable `vulkanMemoryModelDeviceScope`
//! too (VUID-RuntimeSpirv-vulkanMemoryModel-06265).
//!
//! Nothing beyond Vulkan 1.2, which SPIR-V 1.5 needs, is required of the
//! device: the kernels compute in 32-bit integers, and 32-bit atomic adds
//! on storage buffers are core in compute kernels. They divide only
//! non-negative values by positive ones, where truncating and flooring
//! division agree: SPIR-V states no rounding for `OpSDiv`, and without the
//! `maintenance8` feature Vulkan makes `OpSRem` of a negative operand
//! poison. Division by a vertical line's zero width divides by 1 instead,
//! and its results go unused, as SPIR-V leaves a division by zero
//! undefined; a horizontal line adds nothing and is not walked.

use std::ops::Range;

use super::{
    FULL, JOB_WORDS, LINE_WORDS, ROW_WORDS, RasterBatch, Sequence, Tables, UNIT, WALK_WORDS,
};
use crate::shader::{self, Access, Bool, Buffer, Builder, I32, Shader, U32, Var, select};

/// Invocations per workgroup of both kernels, along x.
pub const WORKGROUP: u32 = 64;

/// A storage buffer's descriptor set and binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Binding {
    pub set: u32,
    pub binding: u32,
}

/// The batch's words.
pub const INPUT_BINDING: Binding = Binding { set: 0, binding: 0 };

/// The scratch.
pub const SCRATCH_BINDING: Binding = Binding { set: 0, binding: 1 };

/// A kernel's push constants, five `u32` words.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Push {
    /// The word of the dispatch's first line, walk, or row record in the
    /// input.
    pub first: u32,
    /// How many lines, walks, or rows the dispatch takes.
    pub count: u32,
    /// The word of the batch's first job record in the input.
    pub jobs: u32,
    /// The scratch word where the sequence's coverage starts, after its
    /// cells.
    pub coverage: u32,
    /// The words of each of the dispatch's records: [`LINE_WORDS`] for a
    /// batch's lines and [`WALK_WORDS`] for its walks, which the
    /// accumulation tells apart by it, or [`ROW_WORDS`] for coverage rows.
    pub record: u32,
}

/// The size of [`Push`] in bytes, the push-constant range of a pipeline
/// layout that runs the kernels.
pub const PUSH_BYTES: u32 = 20;

const _: () = assert!(size_of::<Push>() == PUSH_BYTES as usize);

impl Push {
    /// The bytes `vkCmdPushConstants` takes at offset 0: the words in
    /// order, in the host's byte order.
    pub fn bytes(&self) -> [u8; PUSH_BYTES as usize] {
        let mut out = [0; PUSH_BYTES as usize];
        let words = [
            self.first,
            self.count,
            self.jobs,
            self.coverage,
            self.record,
        ];
        for (bytes, word) in out.chunks_exact_mut(4).zip(words) {
            bytes.copy_from_slice(&word.to_ne_bytes());
        }
        out
    }
}

/// One of the coverage kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kernel {
    /// One invocation per line or walk, adding to the sequence's cells.
    Accumulate,
    /// One invocation per coverage row, resolving the cells into coverage.
    Resolve,
}

impl Kernel {
    /// Its SPIR-V 1.5 module, whose one entry point, `main`, is a
    /// `GLCompute` kernel. O(1): the kernels are fixed.
    pub fn spirv(self) -> Vec<u32> {
        let shader = match self {
            Kernel::Accumulate => accumulate(),
            Kernel::Resolve => resolve(),
        };
        shader.expect("the coverage kernels build").spirv()
    }
}

/// The most workgroups one dispatch takes: 65.535, the least
/// `maxComputeWorkGroupCount[0]` Vulkan allows, so every device takes it.
pub const MAX_GROUPS: u32 = 65_535;

/// One dispatch of a kernel: `vkCmdDispatch` of `groups` × 1 × 1
/// workgroups with `push`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dispatch {
    pub push: Push,
    pub groups: u32,
}

/// The dispatches of one kernel over a sequence's records, in order, each
/// of at most [`MAX_GROUPS`] workgroups: the accumulation's over its lines,
/// then over its walks, and the resolution's over its rows. They need no
/// dependency between them: the accumulation's adds are atomic, and the
/// resolution's rows write disjoint words.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dispatches {
    /// The next dispatch's push constants, its count all that is left of
    /// its table's records.
    next: Push,
    /// The push constants of the records of another table that follow
    /// them, a count of 0 for none.
    then: Push,
}

impl Iterator for Dispatches {
    type Item = Dispatch;

    /// O(1).
    fn next(&mut self) -> Option<Dispatch> {
        if self.next.count == 0 {
            if self.then.count == 0 {
                return None;
            }
            self.next = std::mem::take(&mut self.then);
        }
        let count = self.next.count.min(MAX_GROUPS * WORKGROUP);
        let push = Push { count, ..self.next };
        self.next.first += count * self.next.record;
        self.next.count -= count;
        Some(Dispatch {
            push,
            groups: count.div_ceil(WORKGROUP),
        })
    }
}

/// What a caller records for one sequence of a batch, in this order, with
/// the dependencies of `docs/design.md`'s Atlas between the steps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    /// The bytes of the scratch from offset 0 that `vkCmdFillBuffer`
    /// clears to 0 first, the sequence's cells; 0, and no clear, when it
    /// has none.
    pub clear: u64,
    /// The accumulation kernel's dispatches, over the sequence's lines and
    /// then its walks, after the clear.
    pub accumulate: Dispatches,
    /// The resolution kernel's dispatches, after every accumulation
    /// dispatch; the jobs' coverage ([`coverage`]) is ready for copies
    /// after them.
    pub resolve: Dispatches,
}

/// The plan of `sequence`, of a batch whose words
/// ([`RasterBatch::words`]) the input buffer holds with its tables at
/// `tables`. The input's 4 bytes a word must fit the device's
/// `maxStorageBufferRange`, which Vulkan lets be as small as 2²⁷ bytes.
/// O(1).
pub fn plan(sequence: &Sequence, tables: Tables) -> Plan {
    let push = |table: u32, records: &Range<u32>, record: usize| Push {
        first: table + records.start * record as u32,
        count: records.end - records.start,
        jobs: tables.jobs,
        coverage: sequence.cells,
        record: record as u32,
    };
    Plan {
        clear: 4 * u64::from(sequence.cells),
        accumulate: Dispatches {
            next: push(tables.lines, &sequence.lines, LINE_WORDS),
            then: push(tables.walks, &sequence.walks, WALK_WORDS),
        },
        resolve: Dispatches {
            next: push(tables.rows, &sequence.rows, ROW_WORDS),
            then: Push::default(),
        },
    }
}

/// Where a job's coverage lies in the scratch once its sequence's
/// resolution has run, as `vkCmdCopyBufferToImage` copies it into an R8
/// page: from byte `offset` (`bufferOffset`, a multiple of 4), `height`
/// rows `row_length` texels apart (`bufferRowLength`), each `width` texels
/// of coverage, a byte each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Coverage {
    pub offset: u64,
    pub row_length: u32,
    pub width: u32,
    pub height: u32,
}

/// The coverage of job `index` of `batch`; `None` for a job of no pixels,
/// which has none to copy, as a copy's extent may not be 0. A strip's job
/// holds its tiles side by side, tile t's coverage
/// [`TILE`](crate::strips::TILE) × t bytes after the job's, each copied into
/// its own slot of the strip page. O(1).
///
/// # Panics
///
/// When `batch` has no job `index`.
pub fn coverage(batch: &RasterBatch, index: usize) -> Option<Coverage> {
    let job = &batch.jobs[index];
    if job.width == 0 || job.height == 0 {
        return None;
    }
    let sequence = &batch.sequences[job.sequence as usize];
    Some(Coverage {
        offset: 4 * (u64::from(sequence.cells) + u64::from(job.coverage)),
        row_length: 4 * job.out_stride(),
        width: job.width,
        height: job.height,
    })
}

/// ⌊`n` / `d`⌋ and the remainder, in [0, `d`), for `d` > 0, dividing
/// only a non-negative value: a negative `n` is −1 − m for m = −1 − `n` ≥
/// 0, so its quotient is −1 − ⌊m / `d`⌋ and its remainder `d` − 1 − (m mod
/// `d`).
fn floor_div(n: I32, d: I32) -> (I32, I32) {
    let negative = n.lt(0);
    let m = select(negative, -1 - n, n);
    let (q, r) = (m / d, m % d);
    (select(negative, -1 - q, q), select(negative, d - 1 - r, r))
}

/// `n` / `d` rounded to nearest, halves up, for `d` > 0.
fn round_div(n: I32, d: impl Into<I32>) -> I32 {
    let d = d.into();
    floor_div(n * 2 + d, d * 2).0
}

/// x + r / dy moved along a line of slope dx / dy by `rise`.
fn advance(x: I32, r: I32, rise: I32, dx: I32, dy: I32) -> (I32, I32) {
    let (q, rem) = floor_div(rise * dx, dy);
    let sum = r + rem;
    let carry = sum.ge(dy);
    (
        select(carry, x + q + 1, x + q),
        select(carry, sum - dy, sum),
    )
}

/// The accumulation kernel. O(1): the kernel is fixed.
fn accumulate() -> Result<Shader, shader::Error> {
    shader::build("coverage_accumulate", WORKGROUP, |b| {
        let [first, count, jobs, _, record] = b.push_constants();
        let input = b.storage::<u32>(INPUT_BINDING.set, INPUT_BINDING.binding, Access::Read);
        let cells = b.storage::<i32>(
            SCRATCH_BINDING.set,
            SCRATCH_BINDING.binding,
            Access::ReadWrite,
        );
        let id = b.invocation_x();
        b.if_then(id.lt(count), |b| {
            let base = first + id * record;
            // A walk's record holds where it starts and ends, and its tag;
            // a line's, its ends as given and its job, walked from its top
            // end to its bottom end. A line's reads stay within its
            // record.
            let clipped = record.eq(WALK_WORDS as u32);
            let word = |k: u32| input.load(base + k).to_i32_bits();
            let clip = |k: u32| input.load(select(clipped, base + k, base)).to_i32_bits();
            let (x0, y0, x1, y1) = (word(0), word(1), word(2), word(3));
            let packed = input.load(base + select(clipped, U32::lit(8), U32::lit(4)));
            let swap = !clipped & y1.lt(y0);
            let (xa, ya) = (select(swap, x1, x0), select(swap, y1, y0));
            let (xb, yb) = (select(swap, x0, x1), select(swap, y0, y1));
            let job = select(clipped, packed & 0x7fff_ffffu32, packed);
            let up = select(clipped, (packed >> 31u32).eq(1u32), swap);
            let dir = select(up, I32::lit(-1), I32::lit(1));
            let job_base = jobs + job * JOB_WORDS as u32;
            let walk = WalkValues {
                xa,
                ya,
                xb,
                yb,
                start_y: select(clipped, clip(4), ya),
                start_x: select(clipped, clip(5), xa),
                start_r: select(clipped, clip(6), I32::lit(0)),
                end: select(clipped, clip(7), yb),
                dir,
                first_cell: input.load(job_base).to_i32_bits(),
                stride: input.load(job_base + 1u32).to_i32_bits(),
            };
            // A horizontal line, which a batch's lines may hold, adds
            // nothing, and its dy of 0 divides nothing.
            b.if_then(walk.yb.gt(walk.ya), |b| walk_cells(b, &walk, &cells));
        });
    })
}

/// A walk's words and its job's cells.
struct WalkValues {
    xa: I32,
    ya: I32,
    xb: I32,
    yb: I32,
    start_y: I32,
    start_x: I32,
    start_r: I32,
    end: I32,
    dir: I32,
    first_cell: I32,
    stride: I32,
}

/// The current point of a walk and its next row and column events.
struct State {
    px: Var<I32>,
    pr: Var<I32>,
    py: Var<I32>,
    ps: Var<I32>,
    pfull: Var<I32>,
    row: Var<I32>,
    col: Var<I32>,
    row_y: Var<I32>,
    nx: Var<I32>,
    nr: Var<I32>,
    col_x: Var<I32>,
    cy: Var<I32>,
    cs: Var<I32>,
}

/// Adds `walk`'s areas and covers to `cells`, as [`super::accumulate`]
/// does.
fn walk_cells(b: &mut Builder, walk: &WalkValues, cells: &Buffer<i32>) {
    let unit = I32::lit(UNIT);
    let dy = walk.yb - walk.ya;
    let dx = walk.xb - walk.xa;
    let adx = dx.abs();
    let has_x = adx.gt(0);
    let divisor = adx.max(1);
    let right = dx.gt(0);
    let left = dx.lt(0);
    let step = select(right, I32::lit(1), select(left, I32::lit(-1), I32::lit(0)));
    let (start_x, start_r, start_y) = (walk.start_x, walk.start_r, walk.start_y);
    let row0 = start_y / unit;
    let col0 = floor_div(start_x, unit).0;
    let row_y0 = ((row0 + 1) * unit).min(walk.end);
    let (nx0, nr0) = advance(start_x, start_r, row_y0 - start_y, dx, dy);
    let col_x0 = select(right, (col0 + 1) * unit, col0 * unit);
    let num = select(
        right,
        (col_x0 - start_x) * dy - start_r,
        (start_x - col_x0) * dy + start_r,
    );
    let zero = I32::lit(0);
    let state = State {
        px: b.var(start_x),
        pr: b.var(start_r),
        py: b.var(start_y),
        ps: b.var(zero),
        pfull: b.var(start_y * unit),
        row: b.var(row0),
        col: b.var(col0),
        row_y: b.var(row_y0),
        nx: b.var(nx0),
        nr: b.var(nr0),
        col_x: b.var(col_x0),
        cy: b.var(select(has_x, start_y + num / divisor, zero)),
        cs: b.var(select(has_x, num % divisor, zero)),
    };
    let col_q = select(has_x, dy * unit / divisor, zero);
    let col_r = select(has_x, dy * unit % divisor, zero);
    b.loop_(|b| {
        let (px, pr, py, ps) = (
            state.px.get(),
            state.pr.get(),
            state.py.get(),
            state.ps.get(),
        );
        let (nx, nr, col_x) = (state.nx.get(), state.nr.get(), state.col_x.get());
        let (cy, cs, row_y) = (state.cy.get(), state.cs.get(), state.row_y.get());
        let (row, col) = (state.row.get(), state.col.get());
        let column: Bool =
            (right & (nx.gt(col_x) | (nx.eq(col_x) & nr.gt(0)))) | (left & nx.lt(col_x));
        let qx = select(column, col_x, nx);
        let qr = select(column, zero, nr);
        let qy = select(column, cy, row_y);
        let qs = select(column, cs, zero);
        let qfull = select(
            column,
            cy * unit + round_div(cs * unit, divisor),
            row_y * unit,
        );
        let rise = qy - py;
        let width = (col + 1) * (2 * UNIT) - px - qx;
        let snum = qs - ps;
        let rnum = pr + qr;
        let r1 = select(has_x, round_div(snum * width * 4, divisor), zero);
        let s8 = select(has_x, floor_div(snum * unit, divisor).0, zero);
        let r2 = round_div(rise * rnum * 4, dy);
        let r8 = rnum * unit / dy;
        let r3 = round_div(s8 * r8, 16384);
        let area = round_div(rise * width * 4 + r1 - r2 - r3, 8);
        let cover = qfull - state.pfull.get();
        // A cell left of the job adds to its first column, one right of it
        // nowhere.
        let at = walk.first_cell + row * walk.stride;
        for (col, value) in [(col, area), (col + 1, cover - area)] {
            let col = col.max(0);
            b.if_then(col.lt(walk.stride), |_| {
                let _ = cells.atomic_add((at + col).to_u32_bits(), walk.dir * value);
            });
        }
        state.px.set(qx);
        state.pr.set(qr);
        state.py.set(qy);
        state.ps.set(qs);
        state.pfull.set(qfull);
        b.break_if(!column & row_y.ge(walk.end));
        b.if_(
            column,
            |_| {
                state.col.set(col + step);
                state.col_x.set(col_x + step * unit);
                let sum = cs + col_r;
                let carry = sum.ge(adx);
                state.cs.set(select(carry, sum - adx, sum));
                state.cy.set(cy + col_q + select(carry, I32::lit(1), zero));
            },
            |_| {
                state.row.set(row + 1);
                let next = (row_y + unit).min(walk.end);
                let (x, r) = advance(nx, nr, next - row_y, dx, dy);
                state.nx.set(x);
                state.nr.set(r);
                state.row_y.set(next);
            },
        );
    });
}

/// The coverage of 16.16 winding `sum`, folded for even-odd, else at most
/// one, as [`super::fill`] gives it.
fn fill(sum: I32, even_odd: Bool) -> I32 {
    let magnitude = sum.abs();
    let folded = magnitude & (2 * FULL - 1);
    let even = select(folded.gt(FULL), 2 * FULL - folded, folded);
    select(even_odd, even, magnitude.min(FULL))
}

/// The resolution kernel. O(1): the kernel is fixed.
fn resolve() -> Result<Shader, shader::Error> {
    shader::build("coverage_resolve", WORKGROUP, |b| {
        let [first, count, jobs, coverage, record] = b.push_constants();
        let input = b.storage::<u32>(INPUT_BINDING.set, INPUT_BINDING.binding, Access::Read);
        let scratch = b.storage::<i32>(
            SCRATCH_BINDING.set,
            SCRATCH_BINDING.binding,
            Access::ReadWrite,
        );
        let id = b.invocation_x();
        b.if_then(id.lt(count), |b| {
            let row_base = first + id * record;
            let job = input.load(row_base);
            let y = input.load(row_base + 1u32).to_i32_bits();
            let job_base = jobs + job * JOB_WORDS as u32;
            let word = |k: u32| input.load(job_base + k);
            let first_cell = word(0).to_i32_bits();
            let stride = word(1).to_i32_bits();
            let width = word(2).to_i32_bits();
            let job_coverage = word(4).to_i32_bits();
            let out_stride = word(5).to_i32_bits();
            let flags = word(6);
            let start = word(7).to_i32_bits() * FULL;
            let even_odd = (flags & 1u32).eq(1u32);
            let supersampled = (flags & 2u32).eq(2u32);
            let sums = [0; 4].map(|_| b.var(start));
            let packed = b.var(U32::lit(0));
            let x = b.var(I32::lit(0));
            let out_row = coverage.to_i32_bits() + job_coverage + y * out_stride;
            b.loop_(|b| {
                let column = x.get();
                b.break_if(column.ge(width));
                let total = b.var(I32::lit(0));
                b.if_(
                    supersampled,
                    |_| {
                        for (sub, sum) in sums.iter().enumerate() {
                            let row = first_cell + (y * 4 + sub as i32) * stride + column * 4;
                            for cell in 0..4 {
                                let value = sum.get() + scratch.load((row + cell).to_u32_bits());
                                sum.set(value);
                                total.set(total.get() + fill(value, even_odd));
                            }
                        }
                    },
                    |_| {
                        let cell = first_cell + y * stride + column;
                        let value = sums[0].get() + scratch.load(cell.to_u32_bits());
                        sums[0].set(value);
                        total.set(fill(value, even_odd));
                    },
                );
                let t = total.get();
                let byte = select(
                    supersampled,
                    (t * 255 + (1 << 19)) >> 20,
                    (t * 255 + (1 << 15)) >> 16,
                );
                let shift = ((column & 3) * 8).to_u32_bits();
                let word = packed.get() | (byte.to_u32_bits() << shift);
                let last = (column & 3).eq(3) | (column + 1).ge(width);
                b.if_(
                    last,
                    |_| {
                        let at = out_row + (column >> 2);
                        scratch.store(at.to_u32_bits(), word.to_i32_bits());
                        packed.set(U32::lit(0));
                    },
                    |_| packed.set(word),
                );
                x.set(column + 1);
            });
        });
    })
}

#[cfg(test)]
mod tests;
