//! The GPU's part of drawing: figures, or strips of them, as jobs that four
//! kernels fill bit for bit as the CPU does. Large jobs run through three
//! global-scratch kernels: [`Kernel::Accumulate`] adds what every piece changes
//! and lists what touches each pixel where parts may lie over one another (with
//! workgroup-batched touch-counter reservation), [`Kernel::Resolve`] sums the
//! rows, and [`Kernel::Settle`] settles the pixels that no sum tells. Small
//! jobs whose working set fits in 16 KiB of workgroup-shared memory run in one
//! single-pass [`Kernel::Local`] dispatch with zero global atomics and no
//! global cell clear. The arithmetic is that of `step()` and of `cells`, run on
//! a kernel's values: 32-bit whole numbers only, using unsigned division
//! (`OpUDiv`) with non-zero divisors and never `OpSDiv` or `OpSRem`. Integers
//! add up to the same in any order, and what settles a pixel asks for none
//! either.
//!
//! | Part | Layout |
//! |---|---|
//! | Workgroup | [`WORKGROUP`] × 1 × 1 invocations, of which those from `count` on do nothing. From word `first` on lie entries of two words for [`Kernel::Accumulate`] (8 pieces), [`Kernel::Resolve`] (16 rows), and [`Kernel::Settle`] (64 pixels), or three words for [`Kernel::Local`] (one workgroup per small job) |
//! | [`INPUT_BINDING`] | Read-only storage buffer of `u32`: the words that [`RasterBatch::words`] lays out |
//! | [`SCRATCH_BINDING`] | Read-write storage buffer of `i32`, [`SCRATCH`] bytes: `cells` words cleared to 0 before the global kernels (0 when a sequence has only local jobs), then global touches, then each job's packed light (four pixels per word) |
//! | Push constants | [`Push`], [`PUSH_BYTES`] bytes at offset 0 |
//!
//! [`plan`] gives what a caller records for a sequence of a batch, and
//! [`RasterBatch::coverage`] where each job's light lies then, for the copies into the
//! pages. Nothing past Vulkan 1.2, which SPIR-V 1.5 takes, is asked of the device: 32-bit
//! atomic additions and exchanges on storage buffers and 16 KiB of workgroup-shared memory
//! are core. Global atomics take `Device` scope, so a device that enables
//! `vulkanMemoryModel` must enable `vulkanMemoryModelDeviceScope` too
//! (VUID-RuntimeSpirv-vulkanMemoryModel-06265).

use super::cells::{
    self, Bits, DEEP, FEW, Heights, PLANES, ROWS, Rows, SURE, half, height as cell_height, rounded,
    row_from,
};
use super::form::{FLAT, STRAIGHT};
use super::lanes::{Ints, Lanes, Scalar, map};
use super::mixed::MOST;
use super::pieces::Placed;
use super::step::{Number, step};
use super::steps::bits;
use super::strips::{Strip, TILE, Tiling};
use super::{Figure, ONE, Shape, at_level};
use crate::atlas::MAX_ENTRY;
use crate::raster::{FillRule, Raster, SCRATCH};
use crate::shader::{self, Access, Bool, Buffer, Builder, I32, Shader, Shared, U32, Var, select};
use crate::simd;
use std::ops::Range;

#[cfg(test)]
pub(super) mod tests;

/// Invocations per workgroup of all kernels.
pub const WORKGROUP: u32 = 64;

/// The most workgroups one dispatch takes: the least `maxComputeWorkGroupCount[0]`
/// that Vulkan allows, so every device takes it.
pub const MAX_GROUPS: u32 = 65_535;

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

/// Eight pieces as the kernels read them: a column for each of their numbers, and
/// one of 8 times the number of each one's part, or 0, with [`FLAT`] and [`STRAIGHT`].
pub(super) type Block = [[u32; 8]; 9];
const BLOCK_WORDS: u32 = 72;
/// What a level line has.
const LEVEL: i32 = FLAT | STRAIGHT;

/// The most jobs one batch may hold: piece-use entries pack a job index above an
/// 8-bit lane mask (`job << 8 | some`), so job indices fit in 24 bits.
const MAX_JOBS: usize = 1 << 24;

/// A figure's words: left, top, right, and bottom of its own box, and of all pixels
/// to settle; and how it fills, 1 for even-odd.
const FIGURE_WORDS: u32 = 9;

/// A job's words: its first global cell; its light word offset in the scratch;
/// its width and height; its left and top; twice the winding left of it, and
/// one more if that is without what its own pieces change there; and its figure.
const JOB_WORDS: u32 = 8;

/// The words of an entry: a job, and the first of its rows or pixels; or a job × 2⁸
/// and a bit for each piece that it has of a block, and the block.
const ENTRY_WORDS: u32 = 2;
type Entry = [u32; ENTRY_WORDS as usize];
/// The words of a local-job entry: its job index, the start word of its block uses
/// in the input buffer, and how many block-use entries it has.
const LOCAL_ENTRY_WORDS: u32 = 3;
type LocalEntry = [u32; LOCAL_ENTRY_WORDS as usize];
/// The rows and the pixels of an entry, powers of two.
const ROWS_EACH: u32 = 16;
const PIXELS_EACH: u32 = 64;

/// Workgroup-shared `i32` words in [`Kernel::Local`]: 16 KiB, the minimum
/// `maxComputeSharedMemorySize` Vulkan guarantees on every device.
const LDS_WORDS: u32 = 4_096;

/// The words of a touch: the one before it on its pixel, counted from 1; the first
/// word of the piece; and the row or column of the step.
const TOUCH_WORDS: u32 = 3;

/// The first of the cleared words counts a sequence's touches. A job's cells begin
/// at a multiple of 4, as each row does.
const COUNTER_WORDS: u32 = 4;

/// The words of a kernel's push constants, each a `u32`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Push {
    /// The word of the first entry.
    pub first: u32,
    /// How many invocations have something to do.
    pub count: u32,
    /// The words of the batch's first job, figure, and block.
    pub jobs: u32,
    pub figures: u32,
    pub blocks: u32,
    /// The words that are cleared, after which global touches begin.
    pub cells: u32,
}

/// The size of [`Push`] in bytes.
pub const PUSH_BYTES: u32 = 24;

impl Push {
    /// The bytes `vkCmdPushConstants` takes at offset 0.
    pub fn bytes(&self) -> [u8; PUSH_BYTES as usize] {
        let mut out = [0; PUSH_BYTES as usize];
        let words = [
            self.first,
            self.count,
            self.jobs,
            self.figures,
            self.blocks,
            self.cells,
        ];
        for (bytes, word) in out.as_chunks_mut().0.iter_mut().zip(words) {
            *bytes = word.to_ne_bytes();
        }
        out
    }
}

/// One of the kernels, in the order in which they run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kernel {
    /// Adds what the pieces change, and lists what they touch.
    Accumulate,
    /// Sums the rows, and makes light of the sums.
    Resolve,
    /// Settles the pixels that no sum tells.
    Settle,
    /// Fills small jobs in a single pass using workgroup-shared memory.
    Local,
}

impl Kernel {
    /// Its SPIR-V 1.5 module, whose one entry point is `main`. O(1).
    pub fn spirv(self) -> Vec<u32> {
        let shader = match self {
            Kernel::Accumulate => accumulate(),
            Kernel::Resolve => resolve(),
            Kernel::Settle => settle(),
            Kernel::Local => local(),
        };
        shader.expect("the kernels build").spirv()
    }
}

/// `vkCmdDispatch` of `groups` × 1 × 1 workgroups with `push`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dispatch {
    pub push: Push,
    pub groups: u32,
}

/// The dispatches of a kernel, each of at most [`MAX_GROUPS`] workgroups. They need
/// no dependency between them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dispatches {
    /// The next one's, but for its count, which is all that is left.
    next: Push,
    /// The words that a workgroup's entries take.
    words: u32,
}

impl Iterator for Dispatches {
    type Item = Dispatch;

    fn next(&mut self) -> Option<Dispatch> {
        let count = self.next.count.min(MAX_GROUPS * WORKGROUP);
        if count == 0 {
            return None;
        }
        let push = Push { count, ..self.next };
        let groups = count.div_ceil(WORKGROUP);
        self.next.first += groups * self.words;
        self.next.count -= count;
        Some(Dispatch { push, groups })
    }
}

/// What a caller records for a sequence, in this order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    /// The bytes of the scratch, from its first, that are cleared to 0; 0 when
    /// no job in the sequence uses global accumulation cells, in which case the
    /// caller skips the clear.
    pub clear: u64,
    /// Each kernel's dispatches. [`Kernel::Resolve`] and [`Kernel::Settle`]
    /// wait for the global passes before them; [`Kernel::Local`] writes only to
    /// its own disjoint output words and needs no barrier against the others.
    pub kernels: [(Kernel, Dispatches); 4],
}

/// Where a job's light lies in the scratch: from byte `offset` on, a multiple of 4,
/// `height` rows `row_length` bytes apart, each of `width` pixels of a byte.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Coverage {
    pub offset: u64,
    pub row_length: u32,
    pub width: u32,
    pub height: u32,
}

/// Jobs whose words fit the scratch together.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sequence {
    pub jobs: Range<u32>,
    /// Entries of global block uses, rows, pixels to settle, and local jobs.
    uses: Range<u32>,
    rows: Range<u32>,
    pixels: Range<u32>,
    locals: Range<u32>,
    /// Global cleared words, global touch bound, and packed light words.
    cells: u32,
    touches: u32,
    light_words: u32,
}

impl Sequence {
    /// Word offset in the scratch where packed light begins. O(1).
    fn light_base(&self) -> u32 {
        self.cells + TOUCH_WORDS * self.touches
    }

    /// The words of the scratch that it takes. O(1).
    fn words(&self) -> u64 {
        u64::from(self.cells)
            + u64::from(TOUCH_WORDS) * u64::from(self.touches)
            + u64::from(self.light_words)
    }
}

/// Where a batch's tables start among the words the kernels read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tables {
    jobs: u32,
    figures: u32,
    uses: u32,
    rows: u32,
    pixels: u32,
    locals: u32,
    blocks: u32,
}

/// A frame's jobs, in sequences that each fit the scratch. It keeps its memory from
/// one frame to the next.
#[derive(Debug, Default)]
pub struct RasterBatch {
    jobs: Vec<[u32; JOB_WORDS as usize]>,
    figures: Vec<[u32; FIGURE_WORDS as usize]>,
    uses: Vec<Entry>,
    rows: Vec<Entry>,
    pixels: Vec<Entry>,
    locals: Vec<LocalEntry>,
    local_uses: Vec<Entry>,
    blocks: Vec<Block>,
    pub sequences: Vec<Sequence>,
}

/// Eight pieces as the kernels read them. O(1).
#[inline(always)]
pub(super) fn block<L: Lanes>(l: L, placed: &Placed<L>) -> Block {
    let [a, b, c, d, e, f, g, h] = map(placed.p, |v| map(v.array(), |word| word as u32));
    let own = placed.part.up::<3>() | placed.notes.0 & l.wholes(LEVEL);
    [a, b, c, d, e, f, g, h, map(own.array(), |word| word as u32)]
}

/// The most pixels of a box, in as many of its columns and rows, that those pieces of a
/// block touch that `some` has a bit for: three in each row or column that one passes,
/// or one if it is straight. O(1).
fn touches(block: &Block, some: u32, of: [i32; 4], most: [u32; 2]) -> u32 {
    let one = |i: usize| {
        let own = block[8][i] as i32;
        let axis = usize::from(own & FLAT == 0);
        let (start, end) = (
            (block[0][i] as i32) >> 10,
            (block[1][i] as i32 + ONE - 1) >> 10,
        );
        let lines = end.min(of[axis + 2]) - start.max(of[axis]);
        (lines.max(0) as u32).min(most[axis]) * if own & STRAIGHT == 0 { 3 } else { 1 }
    };
    bits(some).map(one).sum()
}

/// The words of the scratch that jobs take of so many global cells, packed
/// light words, and global touches, if it holds them. O(1).
fn room(cells: u64, light_words: u64, touches: u64) -> Option<u64> {
    let touch_words = u64::from(TOUCH_WORDS).checked_mul(touches)?;
    let words = cells.checked_add(light_words)?.checked_add(touch_words)?;
    let overhead = if cells > 0 {
        u64::from(COUNTER_WORDS)
    } else {
        0
    };
    (words <= SCRATCH / 4 - overhead).then_some(words)
}

/// Whether a non-empty view of `width` × `height` with at most `most` touches
/// fits inside [`LDS_WORDS`] for single-pass [`Kernel::Local`]. Uses an odd LDS
/// row stride (`stride + 1`) whenever it fits to eliminate 32-bank conflicts.
/// O(1).
fn lds_fits(width: u32, height: u32, settles: bool, most: u64) -> bool {
    if width == 0 || height == 0 {
        return false;
    }
    let stride = u64::from(width).next_multiple_of(4);
    let h = u64::from(height);
    let limit = u64::from(LDS_WORDS);
    let lds_stride = if (stride + 1).checked_mul(h).is_some_and(|p| p <= limit) {
        stride + 1
    } else {
        stride
    };
    let Some(lds_pixels) = lds_stride.checked_mul(h) else {
        return false;
    };
    if !settles {
        return lds_pixels <= limit;
    }
    lds_pixels
        .checked_mul(2)
        .and_then(|v| v.checked_add(1))
        .and_then(|v| v.checked_add(u64::from(TOUCH_WORDS).checked_mul(most)?))
        .is_some_and(|needed| needed <= limit)
}

/// The width of the views that [`Figure::suits_gpu`] answers for, in pixels.
const VIEW: u32 = 1 << 15;

impl Figure {
    /// Whether the scratch is sure to hold what drawing it takes: as one job if it is
    /// no larger than an [atlas entry](MAX_ENTRY), or else as the strips of any view
    /// that is up to 32.768 pixels wide. O(1), or O(p) for p pieces where so many may
    /// lie over one another that they have to be counted.
    pub fn suits_gpu(&self) -> bool {
        let Raster { width, height, .. } = self.raster;
        let whole = width.max(height) <= MAX_ENTRY;
        let padded = if whole {
            self.raster
        } else {
            Raster {
                width: width.div_ceil(TILE).saturating_mul(TILE),
                height: height.div_ceil(TILE).saturating_mul(TILE),
                ..self.raster
            }
        };
        let crossing = self.shape.crossing(sides(&padded));
        if !holds(crossing) {
            return true;
        }
        let (view_w, rows) = if whole {
            (width, height)
        } else {
            (width.min(VIEW).next_multiple_of(TILE), TILE)
        };
        let area = Raster {
            width: view_w,
            height: rows,
            ..self.raster
        };
        let px = pixels_of(&area);
        let suits = |touches| room(2 * px, px / 4, touches).is_some();
        // A piece passes no more than 66 rows or columns, unless it is straight.
        let [left, top, right, bottom] = crossing;
        let most = [
            ((right - left) as u32).min(view_w),
            ((bottom - top) as u32).min(rows),
        ];
        let long = most[0].max(most[1]);
        let pieces = 8 * self.shape.form.eights().len() as u64;
        let upper = pieces.checked_mul(u64::from(long.max(3 * long.min(66))));
        upper.is_some_and(suits) || suits(self.touches(crossing, most))
    }

    /// The most pixels of a box, in as many of its columns and rows, that its pieces
    /// touch, one after another. O(p) for p of them.
    #[cold]
    fn touches(&self, of: [i32; 4], most: [u32; 2]) -> u64 {
        let place = self.shape.place(Scalar);
        let all = (0..place.len()).filter_map(|at| place.eight(at, false));
        let count = |placed: Placed<Scalar>| {
            let (block, some) = (block(Scalar, &placed), placed.some);
            u64::from(touches(&block, some.into(), of, most))
        };
        all.map(count).sum()
    }
}

/// Left, top, right, and bottom of pixels. O(1).
pub(super) fn sides(area: &Raster) -> [i32; 4] {
    [
        area.x,
        area.y,
        area.x.saturating_add_unsigned(area.width),
        area.y.saturating_add_unsigned(area.height),
    ]
}

/// The cells of an area, whose rows begin at multiples of 4. O(1).
fn pixels_of(area: &Raster) -> u64 {
    u64::from(area.width).next_multiple_of(4) * u64::from(area.height)
}

/// What two boxes share. O(1).
fn clipped(a: [i32; 4], b: [i32; 4]) -> [i32; 4] {
    std::array::from_fn(|i| {
        if i < 2 {
            a[i].max(b[i])
        } else {
            a[i].min(b[i])
        }
    })
}

/// Whether a box holds pixels. O(1).
pub(super) fn holds([left, top, right, bottom]: [i32; 4]) -> bool {
    left < right && top < bottom
}

impl RasterBatch {
    pub fn clear(&mut self) {
        self.jobs.clear();
        self.figures.clear();
        self.uses.clear();
        self.rows.clear();
        self.pixels.clear();
        self.locals.clear();
        self.local_uses.clear();
        self.blocks.clear();
        self.sequences.clear();
    }

    pub fn is_empty(&self) -> bool {
        self.jobs.is_empty()
    }

    /// Whether a single `width` × `height` job without overlapping parts fits in
    /// [`SCRATCH`]: its accumulation cells and padded coverage words together,
    /// 4 bytes each. O(1).
    pub fn fits(width: u32, height: u32) -> bool {
        let cells = u64::from(width).next_multiple_of(4) * u64::from(height);
        room(cells, cells / 4, 0).is_some()
    }

    /// Adds the job of filling `figure`, an image of its raster's size, and gives
    /// its number; or nothing if it doesn't fit the scratch by itself, or the batch
    /// already holds 2²⁴ jobs. O(p + h) for p pieces and h rows.
    pub fn push(&mut self, figure: &Figure) -> Option<usize> {
        self.push_view(&figure.shape, figure.raster)
    }

    /// What `add` adds and gives, or nothing of it if it gives nothing. O(1) but for
    /// `add`.
    fn all_or_none(&mut self, add: impl FnOnce(&mut Self) -> Option<usize>) -> Option<usize> {
        let entries = [&self.uses, &self.rows, &self.pixels, &self.local_uses].map(Vec::len);
        let others = [
            self.jobs.len(),
            self.figures.len(),
            self.locals.len(),
            self.blocks.len(),
            self.sequences.len(),
        ];
        let last = self.sequences.last().cloned();
        let first = add(self);
        if first.is_none() {
            for (table, len) in [
                &mut self.uses,
                &mut self.rows,
                &mut self.pixels,
                &mut self.local_uses,
            ]
            .into_iter()
            .zip(entries)
            {
                table.truncate(len);
            }
            self.jobs.truncate(others[0]);
            self.figures.truncate(others[1]);
            self.locals.truncate(others[2]);
            self.blocks.truncate(others[3]);
            self.sequences.truncate(others[4]);
            if let (Some(held), Some(last)) = (self.sequences.last_mut(), last) {
                *held = last;
            }
        }
        first
    }

    /// [`RasterBatch::push`] of a view of a shape. Small jobs whose working set
    /// fits in [`LDS_WORDS`] route to single-pass [`Kernel::Local`]; larger or
    /// touch-heavy jobs route to the global three-kernel pipeline. O(p + h) for
    /// p pieces and h rows.
    pub(super) fn push_view(&mut self, shape: &Shape, area: Raster) -> Option<usize> {
        if self.jobs.len() >= MAX_JOBS {
            return None;
        }
        let empty = area.width == 0 || area.height == 0;
        let crossing = if empty {
            [0; 4]
        } else {
            shape.crossing(sides(&area))
        };
        let settles = holds(crossing);
        let words = pixels_of(&area);
        let light_words = words / 4;
        let may_local = !empty && lds_fits(area.width, area.height, settles, 0);
        let cells = if settles {
            words.checked_mul(2)?
        } else {
            words
        };
        if !may_local {
            room(cells, light_words, 0)?;
        }

        let (first_use, first_local_use, first_block) =
            (self.uses.len(), self.local_uses.len(), self.blocks.len());
        let job = (self.jobs.len() as u32) << 8;
        let mut most = 0u64;
        if !empty {
            let target = if may_local {
                &mut self.local_uses
            } else {
                &mut self.uses
            };
            at_level!(simd::Kernel::chosen(), l => {
                let place = shape.place(l);
                let count = place.len();
                target.reserve(count);
                self.blocks.reserve(count);
                for at in 0..count {
                    let Some(placed) = place.eight(at, false) else {
                        continue;
                    };
                    // Level lines change nothing unless pixels are settled.
                    let level = if settles { 0 } else { placed.kinds().level };
                    let some = placed.some & !level;
                    if some != 0 {
                        let b = block(l, &placed);
                        if settles {
                            most = most.saturating_add(u64::from(touches(
                                &b,
                                u32::from(some),
                                crossing,
                                [u32::MAX; 2],
                            )));
                        }
                        target.push([job | u32::from(some), self.blocks.len() as u32]);
                        self.blocks.push(b);
                    }
                }
            });
        }
        if may_local && lds_fits(area.width, area.height, settles, most) {
            self.hold(shape.bounds, crossing, shape.rule == FillRule::EvenOdd);
            return Some(self.append_local(first_local_use, area, 1));
        }
        if may_local {
            // Too many overlapping touches for LDS: move entries to the global path.
            self.uses.extend(self.local_uses.drain(first_local_use..));
        }
        let Some(total) = room(cells, light_words, most) else {
            self.uses.truncate(first_use);
            self.blocks.truncate(first_block);
            return None;
        };
        self.hold(shape.bounds, crossing, shape.rule == FillRule::EvenOdd);
        Some(self.append_jobs(first_use, crossing, total, most, [(area, 1)].into_iter()))
    }

    /// Adds a job for each strip of `tiling`, one after another, an image of its tiles
    /// side by side, and gives the first one's number; or nothing if any row's don't fit
    /// the scratch together, or adding them would pass 2²⁴ jobs. O(b + s + u) for b blocks
    /// of pieces, s strips, and u blocks that a strip has pieces of.
    pub fn push_strips(&mut self, tiling: &Tiling) -> Option<usize> {
        let first = self.jobs.len();
        if tiling.strips.is_empty() {
            return Some(first);
        }
        if first.checked_add(tiling.strips.len())? > MAX_JOBS {
            return None;
        }
        // Validate strip widths and per-row cell counts before mutating any table.
        for row in tiling.strips.chunk_by(|a, b| a.row == b.row) {
            let row_cells = row.iter().try_fold(0u64, |acc, strip| {
                let width = strip.tiles.checked_mul(TILE)?;
                acc.checked_add(u64::from(width) * u64::from(TILE))
            })?;
            let [_, top, _, bottom] = sides(&tiling.area(&row[0]));
            let crossing = clipped(tiling.crossing, [i32::MIN, top, i32::MAX, bottom]);
            let cells = if holds(crossing) {
                row_cells.checked_mul(2)?
            } else {
                row_cells
            };
            room(cells, row_cells / 4, 0)?;
        }
        let blocks = self.blocks.len() as u32;
        self.all_or_none(|all| {
            all.hold(tiling.bounds, tiling.crossing, tiling.even_odd);
            all.blocks.extend_from_slice(&tiling.blocks);
            all.uses.reserve(tiling.uses.len());
            all.jobs.reserve(tiling.strips.len());
            all.rows.reserve(tiling.strips.len());
            let (mut uses, first_job, before) = (
                tiling.uses.iter().peekable(),
                first as u32,
                (first as u32) << 8,
            );
            for row in tiling.strips.chunk_by(|a, b| a.row == b.row) {
                let row_first = all.jobs.len() as u32;
                let (from, end) = (all.uses.len(), row_first + row.len() as u32);
                while let Some([own, block]) = uses.next_if(|[own, _]| (own >> 8) + first_job < end)
                {
                    all.uses.push([own + before, block + blocks]);
                }
                let [_, top, _, bottom] = sides(&tiling.area(&row[0]));
                let crossing = clipped(tiling.crossing, [i32::MIN, top, i32::MAX, bottom]);
                let words = row.iter().try_fold(0u64, |acc, strip| {
                    acc.checked_add(pixels_of(&tiling.area(strip)))
                })?;
                let (cells, most) = if holds(crossing) {
                    // Clip each use entry horizontally to its own strip so a piece
                    // crossing several strips in a row is not counted multiple times.
                    let most = all.uses[from..]
                        .iter()
                        .try_fold(0u64, |acc, [own, block]| {
                            let strip = &row[(own >> 8) as usize - row_first as usize];
                            let box_j = clipped(crossing, sides(&tiling.area(strip)));
                            acc.checked_add(u64::from(touches(
                                &all.blocks[*block as usize],
                                own & 255,
                                box_j,
                                [u32::MAX; 2],
                            )))
                        })?;
                    (words.checked_mul(2)?, most)
                } else {
                    (words, 0)
                };
                let total = room(cells, words / 4, most)?;
                // Left of all tiles nothing else tells what a piece changes.
                let left = |strip: &Strip| {
                    strip
                        .winding
                        .wrapping_mul(2)
                        .wrapping_add(i32::from(strip.column == 0))
                };
                let jobs = row.iter().map(|strip| (tiling.area(strip), left(strip)));
                all.append_jobs(from, crossing, total, most, jobs);
            }
            Some(first)
        })
    }

    /// Adds a figure, but its blocks. O(1).
    fn hold(&mut self, bounds: [i32; 4], crossing: [i32; 4], even_odd: bool) {
        let [[a, b, c, d], [e, f, g, h]] = [bounds, crossing].map(|of| of.map(|v| v as u32));
        self.figures.push([a, b, c, d, e, f, g, h, even_odd.into()]);
    }

    /// Appends one single-pass LDS-privatised local job of the last figure. O(1).
    #[inline(always)]
    fn append_local(&mut self, first_local_use: usize, area: Raster, left: i32) -> usize {
        let index = self.jobs.len() as u32;
        let light_words = (pixels_of(&area) / 4) as u32;
        let last = self.sequences.last();
        if last.is_none_or(|last| 4 * (last.words() + u64::from(light_words)) > SCRATCH) {
            let from = |at: usize| at as u32..at as u32;
            self.sequences.push(Sequence {
                jobs: index..index,
                uses: from(self.uses.len()),
                rows: from(self.rows.len()),
                pixels: from(self.pixels.len()),
                locals: from(self.locals.len()),
                cells: 0,
                touches: 0,
                light_words: 0,
            });
        }
        let sequence = self.sequences.last_mut().expect("a sequence");
        let figure = self.figures.len() as u32 - 1;
        let light_rel = sequence.light_words;
        let Raster {
            x,
            y,
            width,
            height,
        } = area;
        self.jobs.push([
            0,
            light_rel,
            width,
            height,
            x as u32,
            y as u32,
            left as u32,
            figure,
        ]);
        let use_count = (self.local_uses.len() - first_local_use) as u32;
        self.locals
            .push([index, first_local_use as u32 * ENTRY_WORDS, use_count]);
        sequence.light_words += light_words;
        sequence.jobs.end = self.jobs.len() as u32;
        sequence.locals.end = self.locals.len() as u32;
        index as usize
    }

    /// Appends global `jobs` of the last figure, already known to fit the scratch in
    /// `total` words (excluding the global counter header) with `most` touches, to
    /// the last sequence or a new one. O(j + h) for j jobs and h rows, and pixels to
    /// settle / 64.
    #[inline(always)]
    fn append_jobs(
        &mut self,
        first: usize,
        crossing: [i32; 4],
        total: u64,
        most: u64,
        jobs: impl Iterator<Item = (Raster, i32)>,
    ) -> usize {
        let index = self.jobs.len() as u32;
        let needs_counter = total > 0;
        let fits_last = self.sequences.last().is_some_and(|last| {
            let header = if last.cells == 0 && needs_counter {
                u64::from(COUNTER_WORDS)
            } else {
                0
            };
            4 * (last.words() + header + total) <= SCRATCH
        });
        if !fits_last {
            let from = |at: usize| at as u32..at as u32;
            self.sequences.push(Sequence {
                jobs: index..index,
                uses: from(first),
                rows: from(self.rows.len()),
                pixels: from(self.pixels.len()),
                locals: from(self.locals.len()),
                cells: if needs_counter { COUNTER_WORDS } else { 0 },
                touches: 0,
                light_words: 0,
            });
        }
        let sequence = self.sequences.last_mut().expect("a sequence");
        if sequence.cells == 0 && needs_counter {
            sequence.cells = COUNTER_WORDS;
        }
        let (mut at, mut light_rel, figure, settles) = (
            sequence.cells,
            sequence.light_words,
            self.figures.len() as u32 - 1,
            holds(crossing),
        );
        for (area, left) in jobs {
            let (
                index,
                Raster {
                    x,
                    y,
                    width,
                    height,
                },
            ) = (self.jobs.len() as u32, area);
            self.jobs.push([
                at,
                light_rel,
                width,
                height,
                x as u32,
                y as u32,
                left as u32,
                figure,
            ]);
            if width == 0 || height == 0 {
                continue;
            }
            self.rows.reserve(height.div_ceil(ROWS_EACH) as usize);
            let mut row = 0;
            while row < height {
                self.rows.push([index, row]);
                row += ROWS_EACH;
            }
            let pixels = pixels_of(&area) as u32;
            at += pixels;
            light_rel += pixels / 4;
            if settles {
                at += pixels;
                let [left, top, right, bottom] = clipped(crossing, sides(&area));
                if left < right && top < bottom {
                    let rows = (top - y) as u32..(bottom - y) as u32;
                    let stride = width.next_multiple_of(4);
                    let own =
                        (rows.start * stride..rows.end * stride).step_by(PIXELS_EACH as usize);
                    self.pixels.extend(own.map(|pixel| [index, pixel]));
                }
            }
        }
        sequence.cells = at;
        sequence.touches += most as u32;
        sequence.light_words = light_rel;
        sequence.jobs.end = self.jobs.len() as u32;
        sequence.uses.end = self.uses.len() as u32;
        sequence.rows.end = self.rows.len() as u32;
        sequence.pixels.end = self.pixels.len() as u32;
        index as usize
    }

    /// Appends the words the kernels read to `out`, and gives where each table
    /// starts there. O(w) for w words.
    pub fn words(&self, out: &mut Vec<u32>) -> Tables {
        let blocks = self.blocks.as_flattened().as_flattened();
        let [uses, rows, pixels, local_uses] =
            [&self.uses, &self.rows, &self.pixels, &self.local_uses]
                .map(|table| table.as_flattened());
        let total = self.jobs.len() * JOB_WORDS as usize
            + self.figures.len() * FIGURE_WORDS as usize
            + uses.len()
            + rows.len()
            + pixels.len()
            + local_uses.len()
            + self.locals.len() * LOCAL_ENTRY_WORDS as usize
            + blocks.len();
        out.reserve(total);
        // Resolve each job's light word offset against its sequence's final light base.
        let jobs = out.len() as u32;
        for sequence in &self.sequences {
            let light_base = sequence.light_base();
            for index in sequence.jobs.clone() {
                let mut job = self.jobs[index as usize];
                job[1] += light_base;
                out.extend_from_slice(&job);
            }
        }
        let figures = out.len() as u32;
        out.extend_from_slice(self.figures.as_flattened());
        let uses_at = out.len() as u32;
        out.extend_from_slice(uses);
        let rows_at = out.len() as u32;
        out.extend_from_slice(rows);
        let pixels_at = out.len() as u32;
        out.extend_from_slice(pixels);
        let local_uses_at = out.len() as u32;
        out.extend_from_slice(local_uses);
        let locals_at = out.len() as u32;
        for &[job, rel_start, count] in &self.locals {
            out.extend_from_slice(&[job, local_uses_at + rel_start, count]);
        }
        let blocks_at = out.len() as u32;
        out.extend_from_slice(blocks);
        Tables {
            jobs,
            figures,
            uses: uses_at,
            rows: rows_at,
            pixels: pixels_at,
            locals: locals_at,
            blocks: blocks_at,
        }
    }

    /// The light of the job `index` of `sequence`; none for a job of no pixels, as a
    /// copy's extent may not be 0. A strip's holds its tiles side by side. O(1).
    ///
    /// # Panics
    ///
    /// When there is no such job.
    pub fn coverage(&self, sequence: &Sequence, index: usize) -> Option<Coverage> {
        let [_, light_rel, width, height, ..] = self.jobs[index];
        (width > 0 && height > 0).then(|| Coverage {
            offset: 4 * (u64::from(sequence.light_base()) + u64::from(light_rel)),
            row_length: width.next_multiple_of(4),
            width,
            height,
        })
    }
}

/// The plan of `sequence`, of a batch whose words the input buffer holds with its
/// tables at `tables`. O(1).
pub fn plan(sequence: &Sequence, tables: Tables) -> Plan {
    let dispatches = |table: u32, of: &Range<u32>, each: u32, entry_words: u32| Dispatches {
        next: Push {
            first: table + of.start * entry_words,
            count: (of.end - of.start) * each,
            jobs: tables.jobs,
            figures: tables.figures,
            blocks: tables.blocks,
            cells: sequence.cells,
        },
        words: entry_words * (WORKGROUP / each),
    };
    Plan {
        clear: 4 * u64::from(sequence.cells),
        kernels: [
            (
                Kernel::Accumulate,
                dispatches(tables.uses, &sequence.uses, 8, ENTRY_WORDS),
            ),
            (
                Kernel::Resolve,
                dispatches(tables.rows, &sequence.rows, ROWS_EACH, ENTRY_WORDS),
            ),
            (
                Kernel::Settle,
                dispatches(tables.pixels, &sequence.pixels, PIXELS_EACH, ENTRY_WORDS),
            ),
            (
                Kernel::Local,
                dispatches(
                    tables.locals,
                    &sequence.locals,
                    WORKGROUP,
                    LOCAL_ENTRY_WORDS,
                ),
            ),
        ],
    }
}

impl Number for I32 {
    type Test = Bool;

    fn all(self, value: i32) -> I32 {
        I32::lit(value)
    }
    fn min(self, other: I32) -> I32 {
        I32::min(self, other)
    }
    fn max(self, other: I32) -> I32 {
        I32::max(self, other)
    }
    fn up<const N: i32>(self) -> I32 {
        self << N
    }
    fn down<const N: i32>(self) -> I32 {
        self >> N
    }
    fn over(self, other: I32) -> I32 {
        (I32::min(self, 1 << 24).to_u32_bits() / other.to_u32_bits()).to_i32_bits()
    }
    fn above(self, other: I32) -> Bool {
        self.gt(other)
    }
    fn or(self, other: I32, test: Bool) -> I32 {
        select(test, other, self)
    }
}

impl Bits for I32 {
    fn up_by(self, other: I32) -> I32 {
        self << other
    }
}

/// The buffers and push constants of a kernel.
struct Interface {
    input: Buffer<u32>,
    scratch: Buffer<i32>,
    first: U32,
    count: U32,
    jobs: U32,
    figures: U32,
    blocks: U32,
    cells: U32,
}

impl Interface {
    fn of(b: &mut Builder) -> Self {
        let [first, count, jobs, figures, blocks, cells] = b.push_constants();
        Interface {
            input: b.storage(INPUT_BINDING.set, INPUT_BINDING.binding, Access::Read),
            scratch: b.storage(
                SCRATCH_BINDING.set,
                SCRATCH_BINDING.binding,
                Access::ReadWrite,
            ),
            first,
            count,
            jobs,
            figures,
            blocks,
            cells,
        }
    }

    fn word(&self, at: U32) -> I32 {
        self.input.load(at).to_i32_bits()
    }

    /// Word offset of job `index` in the input buffer. O(1).
    fn job_at(&self, index: U32) -> U32 {
        self.jobs + index * JOB_WORDS
    }

    /// Word offset of figure `index` in the input buffer. O(1).
    fn figure_at(&self, index: I32) -> U32 {
        self.figures + index.to_u32_bits() * FIGURE_WORDS
    }

    /// The 8 numbers of the piece whose first word is `at`. O(1).
    fn piece_words(&self, at: U32) -> [I32; 8] {
        std::array::from_fn(|i| self.word(at + 8 * i as u32))
    }

    /// What an invocation does with the two words of its entry, which it has with so
    /// many others as make `each`, and with its number among these.
    fn entry(&self, b: &mut Builder, each: u32, body: impl FnOnce(&mut Builder, [U32; 2], U32)) {
        let id = b.invocation_x();
        b.if_then(id.lt(self.count), |b| {
            let at = self.first + (id >> each.ilog2()) * ENTRY_WORDS;
            body(
                b,
                [self.input.load(at), self.input.load(at + 1u32)],
                id & (each - 1),
            );
        });
    }
}

/// Memory backing accumulation cells and touch lists: global scratch or
/// workgroup-shared memory.
#[derive(Clone, Copy)]
enum Mem<'a> {
    Global(&'a Buffer<i32>),
    Local(Shared<i32>),
}

impl Mem<'_> {
    fn load(self, index: U32) -> I32 {
        match self {
            Mem::Global(buf) => buf.load(index),
            Mem::Local(lds) => lds.load(index),
        }
    }

    fn store(self, index: U32, value: I32) {
        match self {
            Mem::Global(buf) => buf.store(index, value),
            Mem::Local(lds) => lds.store(index, value),
        }
    }

    fn atomic_add(self, index: U32, value: I32) -> I32 {
        match self {
            Mem::Global(buf) => buf.atomic_add(index, value),
            Mem::Local(lds) => lds.atomic_add(index, value),
        }
    }

    fn atomic_exchange(self, index: U32, value: I32) -> I32 {
        match self {
            Mem::Global(buf) => buf.atomic_exchange(index, value),
            Mem::Local(lds) => lds.atomic_exchange(index, value),
        }
    }
}

/// Steps one piece along its main axis, accumulating coverage deltas into `mem`
/// and recording pixel touches when `marks` holds. O(r) for r rows or columns
/// passed by the piece.
#[allow(clippy::too_many_arguments)]
fn accumulate_piece(
    b: &mut Builder,
    mem: Mem<'_>,
    cells: I32,
    width: I32,
    height: I32,
    left: I32,
    top: I32,
    stride: I32,
    known: Bool,
    bounds: [I32; 2],
    first: U32,
    piece: &[I32; 8],
    flat: Bool,
    level: Bool,
    marks: Bool,
    crossing: [I32; 4],
    heads_base: I32,
    touch_base: U32,
    alloc_touch: impl Fn(&mut Builder) -> I32,
) {
    let [c_left, c_top, c_right, c_bottom] = crossing;
    // A steep piece's rows outside the job would change nothing.
    let (start, end) = (piece[0] >> 10, (piece[1] + (ONE - 1)) >> 10);
    let held = I32::max(start, select(flat, left, top));
    let line = b.var(select(flat & !level & !known, start, held));
    let limit = b.var(I32::min(end, select(flat, left + width, top + height)));
    // A level line only records touches inside the crossing box.
    b.if_then(level, |_| {
        let level_row = piece[2] >> 10;
        let hits = marks & level_row.ge(c_top) & level_row.lt(c_bottom);
        line.set(I32::max(start, c_left));
        limit.set(select(hits, I32::min(end, c_right), start));
    });
    let end = limit.get();
    b.loop_(|b| {
        let at = line.get();
        b.break_if(at.ge(end));
        let s = step(piece, at, bounds);
        b.if_(
            flat,
            |b| {
                b.if_then(!level, |b| {
                    let col0 = I32::max(at - left, 0);
                    let col1 = I32::max(at + 1 - left, 0);
                    let in0 = col0.lt(width);
                    let in1 = col1.lt(width);
                    let add_row = |b: &mut Builder, row: I32, [begun, rest]: [I32; 2]| {
                        let r = row - top;
                        b.if_then(r.ge(0) & r.lt(height), |b| {
                            let row_base = cells + r * stride;
                            b.if_then(in0 & !begun.eq(0), |_| {
                                let _ = mem.atomic_add((row_base + col0).to_u32_bits(), begun);
                            });
                            b.if_then(in1 & !rest.eq(0), |_| {
                                let _ = mem.atomic_add((row_base + col1).to_u32_bits(), rest);
                            });
                        });
                    };
                    let all = s.flat();
                    b.if_(
                        s.over.gt(0),
                        |b| {
                            let second = s.flat_second();
                            add_row(b, s.first, [all[0] - second[0], all[1] - second[1]]);
                            b.if_(
                                s.over.gt(ONE),
                                |b| {
                                    let third = s.flat_third();
                                    add_row(
                                        b,
                                        s.first + 1,
                                        [second[0] - third[0], second[1] - third[1]],
                                    );
                                    add_row(b, s.first + 2, third);
                                },
                                |b| {
                                    add_row(b, s.first + 1, second);
                                },
                            );
                        },
                        |b| {
                            add_row(b, s.first, all);
                        },
                    );
                });
            },
            |b| {
                // `at` is already clamped to `[top, top + height)`.
                let row_base = cells + (at - top) * stride;
                for (i, change) in s.steep().into_iter().enumerate() {
                    let col = I32::max(s.first + i as i32 - left, 0);
                    b.if_then(col.lt(width) & !change.eq(0), |_| {
                        let _ = mem.atomic_add((row_base + col).to_u32_bits(), change);
                    });
                }
            },
        );
        b.if_then(marks, |b| {
            let (row0, col0) = (select(flat, s.first, at), select(flat, at, s.first));
            let down = select(flat, I32::lit(1), I32::lit(0));
            let aside = select(flat, I32::lit(0), I32::lit(1));
            let record = |b: &mut Builder, row: I32, column: I32| {
                let inside =
                    row.ge(c_top) & row.lt(c_bottom) & column.ge(c_left) & column.lt(c_right);
                b.if_then(inside, |b| {
                    let cell = (row - top) * stride + column - left;
                    let number = alloc_touch(b);
                    let last = (heads_base + cell).to_u32_bits();
                    let before = mem.atomic_exchange(last, number);
                    let touch = touch_base + (number - 1).to_u32_bits() * TOUCH_WORDS;
                    mem.store(touch, before);
                    mem.store(touch + 1u32, first.to_i32_bits());
                    mem.store(touch + 2u32, at);
                });
            };
            record(b, row0, col0);
            b.if_then(s.over.gt(0), |b| {
                record(b, row0 + down, col0 + aside);
                b.if_then(s.over.gt(ONE), |b| {
                    record(b, row0 + (down << 1), col0 + (aside << 1));
                });
            });
        });
        line.set(at + 1);
    });
}

/// Adds what each piece changes in its job's pixels, a line after another, and
/// lists those it touches that may have to be settled, batching touch-slot
/// reservations once per workgroup to eliminate per-pixel global `scratch[0]`
/// contention. An invocation takes O(r) for the r rows or columns passed by its
/// piece.
fn accumulate() -> Result<Shader, shader::Error> {
    shader::build("edges_accumulate", WORKGROUP, |b| {
        let own = Interface::of(b);
        // 2-word workgroup scratch: [0] total touches needed, [1] global base.
        let wg = b.shared::<i32>(2);
        let id = b.invocation_x();
        let tid = b.local_x();
        b.if_then(tid.eq(0u32), |_| wg.store(U32::lit(0), I32::lit(0)));

        let need = b.var(I32::lit(0));
        let some_var = b.var(U32::lit(0));
        let block_var = b.var(U32::lit(0));
        let notes_var = b.var(I32::lit(0));
        let active = b.var(U32::lit(0).eq(1u32));
        let lane = id & 7u32;
        b.if_then(id.lt(own.count), |b| {
            let at = own.first + (id >> 3u32) * ENTRY_WORDS;
            let some = own.input.load(at);
            let hit = ((some >> lane) & 1u32).eq(1);
            b.if_then(hit, |b| {
                let block = own.input.load(at + 1u32);
                let first = own.blocks + block * BLOCK_WORDS + lane;
                let notes = own.word(first + 64u32);
                some_var.set(some);
                block_var.set(block);
                notes_var.set(notes);
                active.set(hit);
                b.if_then(notes.gt(7), |b| {
                    let flat = (notes & FLAT).eq(FLAT);
                    let level = (notes & LEVEL).eq(LEVEL);
                    let p0 = own.word(first);
                    let p1 = own.word(first + 8u32);
                    let p2 = own.word(first + 16u32);
                    let across = (p2 & (ONE - 1)).gt(0);
                    b.if_then(!level | across, |b| {
                        let job_at = own.job_at(some >> 8u32);
                        let width = own.word(job_at + 2u32);
                        let height = own.word(job_at + 3u32);
                        let left = own.word(job_at + 4u32);
                        let top = own.word(job_at + 5u32);
                        let fig = own.figure_at(own.word(job_at + 7u32));
                        let cl = I32::max(own.word(fig + 4u32), left);
                        let ct = I32::max(own.word(fig + 5u32), top);
                        let cr = I32::min(own.word(fig + 6u32), left + width);
                        let cb = I32::min(own.word(fig + 7u32), top + height);
                        b.if_then(cl.lt(cr) & ct.lt(cb), |_| {
                            let start = p0 >> 10;
                            let end = (p1 + (ONE - 1)) >> 10;
                            let m_start = I32::max(start, select(flat, cl, ct));
                            let m_end = I32::min(end, select(flat, cr, cb));
                            let lines = I32::max(m_end - m_start, 0);
                            let level_row = p2 >> 10;
                            let level_hit = !level | (level_row.ge(ct) & level_row.lt(cb));
                            let per_step =
                                select((notes & STRAIGHT).eq(STRAIGHT), I32::lit(1), I32::lit(3));
                            need.set(select(level_hit, lines * per_step, I32::lit(0)));
                        });
                    });
                });
            });
        });

        // Uniform workgroup-batched reservation from global `scratch[0]`.
        b.workgroup_barrier();
        let local_off = b.var(I32::lit(0));
        b.if_then(need.get().gt(0), |_| {
            local_off.set(wg.atomic_add(U32::lit(0), need.get()));
        });
        b.workgroup_barrier();
        b.if_then(tid.eq(0u32), |b| {
            let total = wg.load(U32::lit(0));
            b.if_then(total.gt(0), |_| {
                let base = own.scratch.atomic_add(U32::lit(0), total);
                wg.store(U32::lit(1), base);
            });
        });
        b.workgroup_barrier();

        let next_touch = b.var(I32::lit(0));
        b.if_then(need.get().gt(0), |_| {
            next_touch.set(wg.load(U32::lit(1)) + local_off.get() + 1);
        });

        b.if_then(active.get(), |b| {
            let some = some_var.get();
            let block = block_var.get();
            let first = own.blocks + block * BLOCK_WORDS + lane;
            let notes = notes_var.get();
            let flat = (notes & FLAT).eq(FLAT);
            let level = (notes & LEVEL).eq(LEVEL);
            let piece = own.piece_words(first);
            let marks = need.get().gt(0);
            b.if_then(!level | marks, |b| {
                let job_at = own.job_at(some >> 8u32);
                let [cells, _light, width, height, left, top, before, figure] =
                    std::array::from_fn(|i| own.word(job_at + i as u32));
                let stride = (width + 3) & -4;
                let known = (before & 1).eq(0);
                let fig = own.figure_at(figure);
                let axis = select(flat, U32::lit(1), U32::lit(0));
                let bounds = [
                    own.word(fig + axis) << 10,
                    own.word(fig + axis + 2u32) << 10,
                ];
                let [c_left, c_top, c_right, c_bottom, heads_base] = vars(b, [I32::lit(0); 5]);
                b.if_then(marks, |_| {
                    c_left.set(I32::max(own.word(fig + 4u32), left));
                    c_top.set(I32::max(own.word(fig + 5u32), top));
                    c_right.set(I32::min(own.word(fig + 6u32), left + width));
                    c_bottom.set(I32::min(own.word(fig + 7u32), top + height));
                    heads_base.set(cells + stride * height);
                });
                accumulate_piece(
                    b,
                    Mem::Global(&own.scratch),
                    cells,
                    width,
                    height,
                    left,
                    top,
                    stride,
                    known,
                    bounds,
                    first,
                    &piece,
                    flat,
                    level,
                    marks,
                    [c_left.get(), c_top.get(), c_right.get(), c_bottom.get()],
                    heads_base.get(),
                    own.cells,
                    |_| {
                        let number = next_touch.get();
                        next_touch.set(number + 1);
                        number
                    },
                );
            });
        });
    })
}

/// The light of a sum that rounds to 8 bits. O(1).
fn shade(light: I32) -> I32 {
    (light * 255 + ONE / 2) >> 10
}

/// What a sum of changes fills, in 1/1.024. O(1).
fn filled(sum: I32, even_odd: Bool) -> I32 {
    let part = sum & (2 * ONE - 1);
    let folded = I32::min(part, 2 * ONE - part);
    let mag = sum.abs();
    let nonzero = select(mag.to_u32_bits().lt(ONE as u32), mag, I32::lit(ONE));
    select(even_odd, folded, nonzero)
}

/// Sums each row's changes, leaves the sums in their place where pixels may be
/// settled, and stores their light, four pixels per iteration for full words.
/// An invocation takes O(c) for its row's c columns.
fn resolve() -> Result<Shader, shader::Error> {
    shader::build("edges_resolve", WORKGROUP, |b| {
        let own = Interface::of(b);
        own.entry(b, ROWS_EACH, |b, [job, first], lane| {
            let row = (first + lane).to_i32_bits();
            let job_at = own.job_at(job);
            let height = own.word(job_at + 3u32);
            b.if_then(row.lt(height), |b| {
                let cells = own.word(job_at);
                let light_word = own.input.load(job_at + 1u32);
                let width = own.word(job_at + 2u32);
                let top = own.word(job_at + 5u32);
                let winding = own.word(job_at + 6u32) >> 1;
                let fig = own.figure_at(own.word(job_at + 7u32));
                let even_odd = own.word(fig + 8u32).eq(1);
                let row_y = top + row;
                let row_settles = row_y.ge(own.word(fig + 5u32))
                    & row_y.lt(own.word(fig + 7u32))
                    & own.word(fig + 4u32).lt(own.word(fig + 6u32));
                let stride = (width + 3) & -4;
                let from = cells + row * stride;
                let out_base = light_word + ((row * stride) >> 2).to_u32_bits();
                let full_words = width & -4;
                let sum = b.var(winding << 10);
                let x = b.var(I32::lit(0));
                b.loop_(|b| {
                    let column = x.get();
                    b.break_if(column.ge(full_words));
                    let base = from + column;
                    let s0 = sum.get() + own.scratch.load(base.to_u32_bits());
                    let s1 = s0 + own.scratch.load((base + 1).to_u32_bits());
                    let s2 = s1 + own.scratch.load((base + 2).to_u32_bits());
                    let s3 = s2 + own.scratch.load((base + 3).to_u32_bits());
                    sum.set(s3);
                    b.if_then(row_settles, |_| {
                        own.scratch.store(base.to_u32_bits(), s0);
                        own.scratch.store((base + 1).to_u32_bits(), s1);
                        own.scratch.store((base + 2).to_u32_bits(), s2);
                        own.scratch.store((base + 3).to_u32_bits(), s3);
                    });
                    let packed = shade(filled(s0, even_odd))
                        | (shade(filled(s1, even_odd)) << 8)
                        | (shade(filled(s2, even_odd)) << 16)
                        | (shade(filled(s3, even_odd)) << 24);
                    own.scratch
                        .store(out_base + (column >> 2).to_u32_bits(), packed);
                    x.set(column + 4);
                });
                let tail = width & 3;
                b.if_then(tail.gt(0), |b| {
                    let base = from + full_words;
                    let word = b.var(I32::lit(0));
                    let k = b.var(I32::lit(0));
                    b.loop_(|b| {
                        let lane = k.get();
                        b.break_if(lane.ge(tail));
                        let cell = base + lane;
                        let own_sum = sum.get() + own.scratch.load(cell.to_u32_bits());
                        sum.set(own_sum);
                        b.if_then(row_settles, |_| {
                            own.scratch.store(cell.to_u32_bits(), own_sum);
                        });
                        word.set(word.get() | (shade(filled(own_sum, even_odd)) << (lane << 3)));
                        k.set(lane + 1);
                    });
                    own.scratch
                        .store(out_base + (full_words >> 2).to_u32_bits(), word.get());
                });
            });
        });
    })
}

fn differ(a: Bool, b: Bool) -> Bool {
    (a | b) & !(a & b)
}

/// A variable for each of `values`.
fn vars<const N: usize>(b: &mut Builder, values: [I32; N]) -> [Var<I32>; N] {
    values.map(|value| b.var(value))
}

/// Walks `touched` in `mem` (with touch nodes starting at `touch_base`) and, if
/// non-adjacent parts touch the pixel, settles it and passes its light to `done`.
/// O(t) for the pixel's t touches.
#[allow(clippy::too_many_arguments)]
fn settle_touched(
    b: &mut Builder,
    own: &Interface,
    mem: Mem<'_>,
    touch_base: U32,
    bounds: [I32; 4],
    even_odd: Bool,
    at: [I32; 2],
    sum: I32,
    touched: I32,
    done: impl FnOnce(&mut Builder, I32),
) {
    let [next, least, most, count] =
        vars(b, [touched, I32::lit(i32::MAX), I32::lit(0), I32::lit(0)]);
    b.loop_(|b| {
        let cur = next.get();
        b.break_if(cur.eq(0));
        let touch = touch_base + (cur - 1).to_u32_bits() * TOUCH_WORDS;
        let part = own.word(mem.load(touch + 1u32).to_u32_bits() + 64u32) >> 3;
        least.set(least.get().min(part));
        most.set(most.get().max(part));
        count.set(count.get() + 1);
        next.set(mem.load(touch));
    });
    let apart = (most.get() - least.get()).gt(1) | most.get().gt(MOST - 1);
    b.if_then(apart, |b| {
        let px = Pixel {
            bounds,
            even_odd,
            at,
            sum,
            touched,
            count: count.get(),
            touch_base,
        };
        let sure = sum.abs().to_u32_bits().lt((SURE * ONE + 1) as u32) | even_odd;
        let light = b.var(I32::lit(0));
        b.if_(
            count.get().gt(FEW) | !sure,
            |b| light.set(deep(b, own, mem, &px)),
            |b| light.set(mixed(b, own, mem, &px)),
        );
        done(b, light.get());
    });
}

/// Settles each pixel that is touched by parts which may lie over one another:
/// those whose numbers are more than one apart, or [`MOST`]. An invocation takes O(t)
/// for the t touches of its pixel.
fn settle() -> Result<Shader, shader::Error> {
    shader::build("edges_settle", WORKGROUP, |b| {
        let own = Interface::of(b);
        own.entry(b, PIXELS_EACH, |b, [job, first], lane| {
            let pixel = (first + lane).to_i32_bits();
            let job_at = own.job_at(job);
            let width = own.word(job_at + 2u32);
            let height = own.word(job_at + 3u32);
            let stride = (width + 3) & -4;
            let pixels = stride * height;
            b.if_then(pixel.lt(pixels), |b| {
                let cells = own.word(job_at);
                let cell = cells + pixel;
                let touched = own.scratch.load((cell + pixels).to_u32_bits());
                b.if_then(!touched.eq(0), |b| {
                    let light_word = own.input.load(job_at + 1u32);
                    let left = own.word(job_at + 4u32);
                    let top = own.word(job_at + 5u32);
                    let fig = own.figure_at(own.word(job_at + 7u32));
                    let bounds = std::array::from_fn(|i| own.word(fig + i as u32) << 10);
                    let even_odd = own.word(fig + 8u32).eq(1);
                    let sum = own.scratch.load(cell.to_u32_bits());
                    let (u_pixel, u_stride) = (pixel.to_u32_bits(), stride.to_u32_bits());
                    let row_off = u_pixel / u_stride;
                    let col_off = u_pixel - row_off * u_stride;
                    let row = top + row_off.to_i32_bits();
                    let column = left + col_off.to_i32_bits();
                    settle_touched(
                        b,
                        &own,
                        Mem::Global(&own.scratch),
                        own.cells,
                        bounds,
                        even_odd,
                        [row, column],
                        sum,
                        touched,
                        |b, light| {
                            let more = shade(light) - shade(filled(sum, even_odd));
                            // The other three pixels of the word may be settled as well.
                            b.if_then(!more.eq(0), |_| {
                                let word = light_word + (pixel >> 2).to_u32_bits();
                                let _ = own.scratch.atomic_add(word, more << ((pixel & 3) << 3));
                            });
                        },
                    );
                });
            });
        });
    })
}

/// Fills small jobs end-to-end in a single dispatch using 16 KiB of workgroup-shared
/// memory (`LDS_WORDS`): zero global atomics, zero global scratch cells, and one
/// coalesced store per four output pixels. One workgroup owns one job. O(p + w × h + t)
/// for p piece steps, w × h pixels, and t settled touches across the workgroup.
fn local() -> Result<Shader, shader::Error> {
    shader::build("edges_local", WORKGROUP, |b| {
        let own = Interface::of(b);
        let lds = b.shared::<i32>(LDS_WORDS);
        let group = b.workgroup_x();
        let tid = b.local_x();
        // Uniform guard: `count` is a multiple of `WORKGROUP`.
        b.if_then((group * WORKGROUP).lt(own.count), |b| {
            let entry = own.first + group * LOCAL_ENTRY_WORDS;
            let job = own.input.load(entry);
            let uses_base = own.input.load(entry + 1u32);
            let uses_count = own.input.load(entry + 2u32);

            let job_at = own.job_at(job);
            let width = own.word(job_at + 2u32);
            let height = own.word(job_at + 3u32);
            let figure = own.word(job_at + 7u32);
            let fig = own.figure_at(figure);

            // Only load crossing bounds when the figure itself has a non-empty crossing box.
            let fig_cl = own.word(fig + 4u32);
            let fig_cr = own.word(fig + 6u32);
            let [c_left_v, c_top_v, c_right_v, c_bottom_v] = vars(b, [I32::lit(0); 4]);
            let settles_v = b.var(U32::lit(0).eq(1u32));
            b.if_then(fig_cl.lt(fig_cr), |_| {
                let left = own.word(job_at + 4u32);
                let top = own.word(job_at + 5u32);
                let cl = I32::max(fig_cl, left);
                let ct = I32::max(own.word(fig + 5u32), top);
                let cr = I32::min(fig_cr, left + width);
                let cb = I32::min(own.word(fig + 7u32), top + height);
                c_left_v.set(cl);
                c_top_v.set(ct);
                c_right_v.set(cr);
                c_bottom_v.set(cb);
                settles_v.set(cl.lt(cr) & ct.lt(cb));
            });
            let settles = settles_v.get();

            let stride = (width + 3) & -4;
            let lds_stride = select(
                ((stride + 1) * height).gt(LDS_WORDS as i32),
                stride,
                stride + 1,
            );
            let lds_pixels = lds_stride * height;
            let clear_words = select(settles, (lds_pixels << 1) + 1, lds_pixels);

            // Phase 0: zero LDS deltas (and touch heads + local counter if settling).
            let clear_i = b.var(tid);
            b.loop_(|b| {
                let idx = clear_i.get();
                b.break_if(idx.to_i32_bits().ge(clear_words));
                lds.store(idx, I32::lit(0));
                clear_i.set(idx + WORKGROUP);
            });
            b.workgroup_barrier();

            // Phase 1: piece-parallel accumulation into LDS (zero global atomics).
            let counter_idx = (lds_pixels << 1).to_u32_bits();
            let touch_base = counter_idx + 1u32;
            let total_slots = uses_count << 3u32;
            b.if_then(tid.lt(total_slots), |b| {
                let left = own.word(job_at + 4u32);
                let top = own.word(job_at + 5u32);
                let known = (own.word(job_at + 6u32) & 1).eq(0);
                let crossing = [
                    c_left_v.get(),
                    c_top_v.get(),
                    c_right_v.get(),
                    c_bottom_v.get(),
                ];
                let slot = b.var(tid);
                b.loop_(|b| {
                    let cur = slot.get();
                    b.break_if(!cur.lt(total_slots));
                    let use_at = uses_base + (cur >> 3u32) * ENTRY_WORDS;
                    let some = own.input.load(use_at);
                    let lane = cur & 7u32;
                    b.if_then(((some >> lane) & 1u32).eq(1), |b| {
                        let block = own.input.load(use_at + 1u32);
                        let first = own.blocks + block * BLOCK_WORDS + lane;
                        let notes = own.word(first + 64u32);
                        let flat = (notes & FLAT).eq(FLAT);
                        let level = (notes & LEVEL).eq(LEVEL);
                        let piece = own.piece_words(first);
                        let across = (piece[2] & (ONE - 1)).gt(0);
                        let marks = settles & notes.gt(7) & (!level | across);
                        b.if_then(!level | marks, |b| {
                            let axis = select(flat, U32::lit(1), U32::lit(0));
                            let axis_bounds = [
                                own.word(fig + axis) << 10,
                                own.word(fig + axis + 2u32) << 10,
                            ];
                            accumulate_piece(
                                b,
                                Mem::Local(lds),
                                I32::lit(0),
                                width,
                                height,
                                left,
                                top,
                                lds_stride,
                                known,
                                axis_bounds,
                                first,
                                &piece,
                                flat,
                                level,
                                marks,
                                crossing,
                                lds_pixels,
                                touch_base,
                                |_| lds.atomic_add(counter_idx, I32::lit(1)) + 1,
                            );
                        });
                    });
                    slot.set(cur + WORKGROUP);
                });
            });
            b.workgroup_barrier();

            // Phase 2 & 3: resolve prefix sums from LDS and write final packed light.
            let row_words = (stride >> 2).to_u32_bits();
            b.if_(
                settles,
                |b| {
                    // Row-parallel prefix sum stored back into LDS for pixel settling.
                    b.if_then(tid.to_i32_bits().lt(height), |b| {
                        let winding = own.word(job_at + 6u32) >> 1;
                        let row = b.var(tid.to_i32_bits());
                        b.loop_(|b| {
                            let r = row.get();
                            b.break_if(r.ge(height));
                            let base = r * lds_stride;
                            let sum = b.var(winding << 10);
                            let x = b.var(I32::lit(0));
                            b.loop_(|b| {
                                let col = x.get();
                                b.break_if(col.ge(width));
                                let idx = (base + col).to_u32_bits();
                                let s = sum.get() + lds.load(idx);
                                sum.set(s);
                                lds.store(idx, s);
                                x.set(col + 1);
                            });
                            row.set(r + WORKGROUP as i32);
                        });
                    });
                    // Uniform barrier: `settles` is uniform across the workgroup.
                    b.workgroup_barrier();

                    // Word-parallel settle + packed store (zero global atomics).
                    let total_words = row_words * height.to_u32_bits();
                    b.if_then(tid.lt(total_words), |b| {
                        let light_word = own.input.load(job_at + 1u32);
                        let even_odd = own.word(fig + 8u32).eq(1);
                        let left = own.word(job_at + 4u32);
                        let top = own.word(job_at + 5u32);
                        let widx = b.var(tid);
                        b.loop_(|b| {
                            let cur = widx.get();
                            b.break_if(!cur.lt(total_words));
                            let row_off = cur / row_words;
                            let word_col = cur - row_off * row_words;
                            let r = row_off.to_i32_bits();
                            let col4 = (word_col << 2u32).to_i32_bits();
                            let row_base = r * lds_stride;
                            let packed = b.var(I32::lit(0));
                            let k = b.var(I32::lit(0));
                            b.loop_(|b| {
                                let lane = k.get();
                                let col = col4 + lane;
                                b.break_if(lane.ge(4) | col.ge(width));
                                let cell = row_base + col;
                                let sum = lds.load(cell.to_u32_bits());
                                let touched = lds.load((lds_pixels + cell).to_u32_bits());
                                let byte = b.var(shade(filled(sum, even_odd)));
                                b.if_then(!touched.eq(0), |b| {
                                    let bounds =
                                        std::array::from_fn(|i| own.word(fig + i as u32) << 10);
                                    settle_touched(
                                        b,
                                        &own,
                                        Mem::Local(lds),
                                        touch_base,
                                        bounds,
                                        even_odd,
                                        [top + r, left + col],
                                        sum,
                                        touched,
                                        |_, light| byte.set(shade(light)),
                                    );
                                });
                                packed.set(packed.get() | (byte.get() << (lane << 3)));
                                k.set(lane + 1);
                            });
                            own.scratch.store(light_word + cur, packed.get());
                            widx.set(cur + WORKGROUP);
                        });
                    });
                },
                |b| {
                    // Clean fast path: row-parallel prefix sum directly to packed output.
                    b.if_then(tid.to_i32_bits().lt(height), |b| {
                        let light_word = own.input.load(job_at + 1u32);
                        let winding = own.word(job_at + 6u32) >> 1;
                        let even_odd = own.word(fig + 8u32).eq(1);
                        let full_words = width & -4;
                        let tail = width & 3;
                        let row = b.var(tid.to_i32_bits());
                        b.loop_(|b| {
                            let r = row.get();
                            b.break_if(r.ge(height));
                            let from = r * lds_stride;
                            let out_base = light_word + r.to_u32_bits() * row_words;
                            let sum = b.var(winding << 10);
                            let x = b.var(I32::lit(0));
                            b.loop_(|b| {
                                let col = x.get();
                                b.break_if(col.ge(full_words));
                                let base = from + col;
                                let s0 = sum.get() + lds.load(base.to_u32_bits());
                                let s1 = s0 + lds.load((base + 1).to_u32_bits());
                                let s2 = s1 + lds.load((base + 2).to_u32_bits());
                                let s3 = s2 + lds.load((base + 3).to_u32_bits());
                                sum.set(s3);
                                let packed = shade(filled(s0, even_odd))
                                    | (shade(filled(s1, even_odd)) << 8)
                                    | (shade(filled(s2, even_odd)) << 16)
                                    | (shade(filled(s3, even_odd)) << 24);
                                own.scratch
                                    .store(out_base + (col >> 2).to_u32_bits(), packed);
                                x.set(col + 4);
                            });
                            b.if_then(tail.gt(0), |b| {
                                let base = from + full_words;
                                let word = b.var(I32::lit(0));
                                let k = b.var(I32::lit(0));
                                b.loop_(|b| {
                                    let lane = k.get();
                                    b.break_if(lane.ge(tail));
                                    let own_sum = sum.get() + lds.load((base + lane).to_u32_bits());
                                    sum.set(own_sum);
                                    word.set(
                                        word.get()
                                            | (shade(filled(own_sum, even_odd)) << (lane << 3)),
                                    );
                                    k.set(lane + 1);
                                });
                                own.scratch
                                    .store(out_base + (full_words >> 2).to_u32_bits(), word.get());
                            });
                            row.set(r + WORKGROUP as i32);
                        });
                    });
                },
            );
        });
    })
}

/// A pixel to settle: its figure's bounds and fill rule, its row and column, its
/// sum, the last of its touches and how many they are, and the touch-list base word.
struct Pixel {
    bounds: [I32; 4],
    even_odd: Bool,
    at: [I32; 2],
    sum: I32,
    touched: I32,
    count: I32,
    touch_base: U32,
}

/// A step that touches a pixel: from which point through which one to which it goes,
/// from the pixel's corner, whether the winding right of it or above it is lower, and
/// what it adds to the pixel's sum (when requested).
struct Touched {
    points: [[I32; 2]; 3],
    turned: Bool,
    own: I32,
}

impl Pixel {
    /// Does something for each of its touches. O(t) for t of them.
    fn each(
        &self,
        b: &mut Builder,
        own: &Interface,
        mem: Mem<'_>,
        need_own: bool,
        act: impl Fn(&mut Builder, Touched),
    ) {
        let [left, top, right, bottom] = self.bounds;
        let next = b.var(self.touched);
        b.loop_(|b| {
            let cur = next.get();
            b.break_if(cur.eq(0));
            let touch = self.touch_base + (cur - 1).to_u32_bits() * TOUCH_WORDS;
            next.set(mem.load(touch));
            let piece_at = mem.load(touch + 1u32).to_u32_bits();
            let flat = (own.word(piece_at + 64u32) & FLAT).eq(FLAT);
            let piece = own.piece_words(piece_at);
            let s = step(
                &piece,
                mem.load(touch + 2u32),
                [select(flat, top, left), select(flat, bottom, right)],
            );
            let n = select(flat, self.at[0], self.at[1]) - s.first;
            let points = s.points().map(|[along, across]| {
                let across = across - (n << 10);
                [select(flat, along, across), select(flat, across, along)]
            });
            let own_change = if need_own {
                let val = b.var(I32::lit(0));
                b.if_(
                    flat,
                    |b| {
                        b.if_(
                            n.eq(0),
                            |b| {
                                let all = s.flat()[0];
                                b.if_(
                                    s.over.gt(0),
                                    |_| val.set(all - s.flat_second()[0]),
                                    |_| val.set(all),
                                );
                            },
                            |b| {
                                b.if_(
                                    n.eq(1),
                                    |b| {
                                        let second = s.flat_second()[0];
                                        b.if_(
                                            s.over.gt(ONE),
                                            |_| val.set(second - s.flat_third()[0]),
                                            |_| val.set(second),
                                        );
                                    },
                                    |_| val.set(s.flat_third()[0]),
                                );
                            },
                        );
                    },
                    |_| {
                        let [first, second, third] = s.steep();
                        val.set(select(
                            n.gt(1),
                            first + second + third,
                            select(n.gt(0), first + second, first),
                        ));
                    },
                );
                val.get()
            } else {
                I32::lit(0)
            };
            act(
                b,
                Touched {
                    points,
                    turned: (piece[5] & 1).eq(1),
                    own: own_change,
                },
            );
        });
    }

    /// Its light, of which so much is `empty` and its steps tell so much of its sum. O(1).
    fn light(&self, told: I32, least: I32, empty: I32) -> I32 {
        let empty = cells::share(empty);
        let light = |even_odd| cells::light(self.sum, told, least, empty, even_odd);
        let light = select(self.even_odd, light(true), light(false));
        select(self.count.gt(FEW), I32::lit(ONE) - empty, light)
    }
}

impl Touched {
    /// At which heights it comes in from the left or goes there, 0 where it doesn't, as
    /// no row lies above that; and whether the winding above is lower. O(1).
    fn sides(&self) -> [(I32, Bool); 2] {
        let [first, _, last] = self.points;
        [(first, self.turned), (last, !self.turned)]
            .map(|([x, y], less)| (select(x.gt(0), I32::lit(0), y), less))
    }
}

/// What the ends of a pixel's touches tell of it.
struct Ends {
    /// The windings on its left side, in 1/1.024.
    least: Var<I32>,
    /// Where the first step ends past each row but the last, or `ONE`.
    rows: [Var<I32>; ROWS - 1],
}

impl Ends {
    fn of(b: &mut Builder, pixel: &Pixel) -> Self {
        Ends {
            least: b.var(pixel.sum),
            rows: vars(b, [I32::lit(ONE); ROWS - 1]),
        }
    }

    /// Adds a touch. O(1).
    fn add(&self, b: &mut Builder, touched: &Touched) {
        let (zero, one) = (I32::lit(0), I32::lit(ONE));
        let mut least = self.least.get() - touched.own;
        for (y, less) in touched.sides() {
            let enters = y.max(zero).min(one);
            least = least + select(less, enters, zero - enters);
        }
        self.least.set(least);
        let end_idx = b.var(I32::lit(0));
        b.loop_(|b| {
            let k = end_idx.get();
            b.break_if(k.ge(2));
            let first = k.eq(0);
            let x = select(first, touched.points[0][0], touched.points[2][0]);
            let y = select(first, touched.points[0][1], touched.points[2][1]);
            // One that ends beside the pixel does nothing at that height.
            let inside = x.ge(0) & !x.gt(ONE) & y.ge(0) & y.lt(ONE);
            b.if_then(inside, |_| {
                let from = row_from(y);
                for (i, end) in self.rows.iter().enumerate() {
                    let hit = from.eq(i as i32 + 1);
                    end.set(select(hit, end.get().min(y), end.get()));
                }
            });
            end_idx.set(k + 1);
        });
    }

    /// Where the `i`th row begins, or the one before it ends. O(1).
    fn side(&self, i: usize) -> I32 {
        match i {
            0 => I32::lit(0),
            ROWS => I32::lit(ONE),
            _ => {
                let end = self.rows[i - 1].get();
                select(end.lt(ONE), end, I32::lit(half(i - 1)))
            }
        }
    }

    /// The windings on the pixel's left side. O(1).
    fn least(&self) -> I32 {
        rounded(self.least.get())
    }
}

/// Computes the 2⁻¹² horizontal slope of a half-step from `[x, y]` to `[end, to]`,
/// emitting only unsigned division. O(1).
fn half_slope([x, y]: [I32; 2], [end, to]: [I32; 2]) -> I32 {
    let (rise, long) = ((end - x) << 12, to - y);
    let slope = (rise.abs().to_u32_bits() / long.abs().max(1).to_u32_bits()).to_i32_bits();
    select((rise ^ long).lt(0), 0 - slope, slope)
}

/// Rows as variables.
struct Kept<const BITS: usize> {
    planes: [Var<I32>; BITS],
    left: Var<I32>,
    right: Var<I32>,
}

impl<const BITS: usize> Kept<BITS> {
    fn none(b: &mut Builder) -> Self {
        let zero = I32::lit(0);
        Kept {
            planes: vars(b, [zero; BITS]),
            left: b.var(zero),
            right: b.var(zero),
        }
    }

    fn get(&self) -> Rows<I32, BITS> {
        Rows {
            planes: std::array::from_fn(|i| self.planes[i].get()),
            left: self.left.get(),
            right: self.right.get(),
            net: I32::lit(0),
        }
    }

    fn set_pass(&self, rows: Rows<I32, BITS>) {
        for (plane, now) in self.planes.iter().zip(rows.planes) {
            plane.set(now);
        }
        self.right.set(rows.right);
    }
}

/// What nothing fills of a row, by its share. O(1).
fn empty<const BITS: usize>(
    b: &mut Builder,
    bits: &Var<I32>,
    rows: &Rows<I32, BITS>,
    even_odd: Bool,
    least: I32,
    share: I32,
) -> I32 {
    b.if_(
        even_odd,
        |_| bits.set(rows.empty(least, true)),
        |_| bits.set(rows.empty(least, false)),
    );
    bits.get().count_ones() * share
}

/// The light of a pixel of few touches and windings, as `Marks::light` has it on the
/// CPU. O(t) for its t touches.
fn mixed(b: &mut Builder, own: &Interface, mem: Mem<'_>, pixel: &Pixel) -> I32 {
    // One lane of each row.
    let heights: [Heights<I32>; ROWS] =
        std::array::from_fn(|row| Heights::from(row, |v| I32::lit(v[0])));
    let rows: [Kept<PLANES>; ROWS] = std::array::from_fn(|_| Kept::none(b));
    let ends = Ends::of(b, pixel);
    pixel.each(b, own, mem, true, |b, touched| {
        ends.add(b, &touched);
        let sides = touched.sides();
        let side_idx = b.var(I32::lit(0));
        b.loop_(|b| {
            let k = side_idx.get();
            b.break_if(k.ge(2));
            let first = k.eq(0);
            let y = select(first, sides[0].0, sides[1].0);
            // `beside` only changes rows whose height lies strictly below `y`.
            b.if_then(y.gt(cell_height(0)), |_| {
                let less = y.every(select(first, sides[0].1, sides[1].1));
                for (row, h) in rows.iter().zip(&heights) {
                    let mut now = Rows::<I32, PLANES> {
                        planes: [I32::lit(0); PLANES],
                        left: row.left.get(),
                        right: I32::lit(0),
                        net: I32::lit(0),
                    };
                    now.beside(h, y, less);
                    row.left.set(now.left);
                }
            });
            side_idx.set(k + 1);
        });

        let [a, m, end_pt] = touched.points;
        let half_idx = b.var(I32::lit(0));
        b.loop_(|b| {
            let k = half_idx.get();
            b.break_if(k.ge(2));
            let first = k.eq(0);
            let x = select(first, a[0], m[0]);
            let y = select(first, a[1], m[1]);
            let end = select(first, m[0], end_pt[0]);
            let to = select(first, m[1], end_pt[1]);
            b.if_then(!y.eq(to), |b| {
                let slope = half_slope([x, y], [end, to]);
                let less = y.every(differ(y.gt(to), touched.turned));
                let low_y = y.min(to);
                let high_y = y.max(to);
                for (r, (row, h)) in rows.iter().zip(&heights).enumerate() {
                    let row_y = cell_height(r);
                    b.if_then(!low_y.gt(row_y) & high_y.gt(row_y), |_| {
                        let mut now = Rows {
                            planes: std::array::from_fn(|i| row.planes[i].get()),
                            left: I32::lit(0),
                            right: row.right.get(),
                            net: I32::lit(0),
                        };
                        now.pass(h, I32::lit(-1), [x, y], slope, less);
                        row.set_pass(now);
                    });
                }
            });
            half_idx.set(k + 1);
        });
    });
    let (mut told, mut none) = (I32::lit(0), I32::lit(0));
    let least = ends.least();
    let sides: [I32; ROWS + 1] = std::array::from_fn(|i| ends.side(i));
    let bits = b.var(I32::lit(0));
    for (i, rows) in rows.iter().enumerate() {
        let (rows, share) = (rows.get(), sides[i + 1] - sides[i]);
        told = told + rows.known(share)[1];
        none = none + empty(b, &bits, &rows, pixel.even_odd, least, share);
    }
    pixel.light(rounded(told) + (least << 10), least, none)
}

/// The same of any number of touches and windings, one row after another. O(t) for
/// its t touches.
fn deep(b: &mut Builder, own: &Interface, mem: Mem<'_>, pixel: &Pixel) -> I32 {
    let ends = Ends::of(b, pixel);
    pixel.each(b, own, mem, true, |b, touched| ends.add(b, &touched));
    let zero = I32::lit(0);
    let least = ends.least();
    let sides: [I32; ROWS + 1] = std::array::from_fn(|i| ends.side(i));
    let [row, whole, part, none, bits] = vars(b, [zero; 5]);
    b.loop_(|b| {
        let at = row.get();
        b.break_if(at.ge(ROWS as i32));
        let heights = Heights::of(at);
        let rows = Kept::<DEEP>::none(b);
        pixel.each(b, own, mem, false, |b, touched| {
            let mut left = rows.left.get();
            for (y, less) in touched.sides() {
                let mut now = Rows::<I32, DEEP> {
                    planes: [zero; DEEP],
                    left,
                    right: zero,
                    net: zero,
                };
                now.beside(&heights, y, y.every(less));
                left = now.left;
            }
            rows.left.set(left);
            let [a, m, end_pt] = touched.points;
            let half_idx = b.var(zero);
            b.loop_(|b| {
                let k = half_idx.get();
                b.break_if(k.ge(2));
                let first = k.eq(0);
                let x = select(first, a[0], m[0]);
                let y = select(first, a[1], m[1]);
                let end = select(first, m[0], end_pt[0]);
                let to = select(first, m[1], end_pt[1]);
                let passed = heights.passed(y, to);
                b.if_then(!passed.eq(0), |_| {
                    let slope = half_slope([x, y], [end, to]);
                    let less = y.every(differ(y.gt(to), touched.turned));
                    let mut now = Rows {
                        planes: std::array::from_fn(|i| rows.planes[i].get()),
                        left: zero,
                        right: rows.right.get(),
                        net: zero,
                    };
                    now.pass(&heights, passed, [x, y], slope, less);
                    rows.set_pass(now);
                });
                half_idx.set(k + 1);
            });
        });
        let side =
            |at: I32| (0..=ROWS).fold(zero, |side, i| select(at.eq(i as i32), sides[i], side));
        let (rows, share) = (rows.get(), side(at + 1) - side(at));
        let known = rows.known(share);
        whole.set(whole.get() + known[0]);
        part.set(part.get() + known[1]);
        none.set(none.get() + empty(b, &bits, &rows, pixel.even_odd, least, share));
        row.set(at + 1);
    });
    let told = whole.get() + rounded(part.get());
    pixel.light(told + (least << 10), least, none.get())
}
