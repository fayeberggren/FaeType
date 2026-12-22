//! The CPU executor's SIMD kernels (`docs/design.md`, SIMD kernels): the
//! resolve of a job's accumulated cells, its per-row prefix sums, their
//! coverage under the fill rule scaled to 8 bits, and that coverage packed
//! into the job's R8 rows, in AVX2 and SSE4.2 on x86-64 and NEON on
//! AArch64, beside the scalar reference, [`raster::resolve`]; and the
//! lines of a glyph's flattened points ([`Kernel::lines`]) in AVX2, SSE4.2,
//! and NEON, beside the scalar reference.
//!
//! Each kernel runs the reference's 32-bit integer arithmetic, its sums
//! wrapping as the reference's do; the order of its additions differs,
//! which integer addition does not see, and where the kernels fold sums by
//! the fill rule and scale single-sampled coverage by other operations,
//! those give the reference's byte for every 32-bit sum, so its coverage
//! is the reference's bit for bit. The kernel is chosen once per process
//! from the CPU's features, unless [`Kernel::choose`] fixes another the CPU
//! runs first. Accumulation scatters into the cells and stays scalar.

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod aarch64;
#[cfg(any(
    all(target_arch = "x86_64", any(test, target_feature = "sse4.2")),
    all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    )
))]
mod glyf;
#[cfg(target_arch = "x86_64")]
mod x86;

use std::slice::ChunksExact;
use std::sync::OnceLock;

use crate::raster::{self, Job, Line};

/// The kernel [`Kernel::chosen`] gives: the widest the CPU runs, set on
/// its first use, unless [`Kernel::choose`] set another first.
static CHOSEN: OnceLock<Kernel> = OnceLock::new();

/// A loop [`Kernel::run`] compiles for each kernel's instructions.
pub(crate) trait Task {
    /// Runs the loop. A kernel's instructions reach only what is inlined
    /// here, so each implementation, and each function that does the loop's
    /// work, is `#[inline(always)]`; `tests/dispatch.rs` counts whether
    /// they do.
    fn run(self);
}

/// A level of kernels the CPU runs, its resolve and its lines. Only
/// [`Kernel::supported`] and [`Kernel::chosen`] make one, after detecting
/// its instructions, so holding one proves they are present.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Kernel(Level);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Level {
    /// The references: [`raster::resolve`], and `raster::closed_lines`
    /// for lines.
    Scalar,
    /// SSE4.2 with the SSE4.1, SSSE3, and SSE3 it extends: 4 lanes.
    #[cfg(target_arch = "x86_64")]
    Sse42,
    /// AVX2: 8 lanes.
    #[cfg(target_arch = "x86_64")]
    Avx2,
    /// NEON, part of every AArch64 CPU: 4 lanes.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    Neon,
}

impl Kernel {
    /// The kernels the CPU runs, the scalar reference first and the widest
    /// last. O(1).
    pub fn supported() -> Vec<Kernel> {
        let mut kernels = vec![Kernel(Level::Scalar)];
        #[cfg(target_arch = "x86_64")]
        {
            // Each kernel's target feature lets the compiler use every
            // feature it implies, so each of those is detected too; the
            // standard library's detection of one does not check the others.
            use std::arch::is_x86_feature_detected as detected;
            let sse = detected!("sse4.2")
                && detected!("sse4.1")
                && detected!("ssse3")
                && detected!("sse3");
            if sse {
                kernels.push(Kernel(Level::Sse42));
            }
            if sse && detected!("avx") && detected!("avx2") {
                kernels.push(Kernel(Level::Avx2));
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        kernels.push(Kernel(Level::Neon));
        kernels
    }

    /// The widest kernel the CPU runs, chosen on first use, unless
    /// [`Kernel::choose`] chose another before. O(1).
    pub fn chosen() -> Kernel {
        *CHOSEN.get_or_init(|| {
            *Kernel::supported()
                .last()
                .expect("the scalar kernel is always supported")
        })
    }

    /// Makes this kernel, one the CPU runs, the one [`Kernel::chosen`]
    /// gives for the rest of the process, as measuring a lower CPU level on
    /// this CPU needs; false, changing nothing, once a kernel has been
    /// chosen. O(1).
    pub fn choose(self) -> bool {
        CHOSEN.set(self).is_ok()
    }

    /// Its instruction set: `scalar`, `sse4.2`, `avx2`, or `neon`.
    pub fn name(self) -> &'static str {
        match self.0 {
            Level::Scalar => "scalar",
            #[cfg(target_arch = "x86_64")]
            Level::Sse42 => "sse4.2",
            #[cfg(target_arch = "x86_64")]
            Level::Avx2 => "avx2",
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            Level::Neon => "neon",
        }
    }

    /// Runs `task` compiled for this kernel's instructions, which changes
    /// no result: each operation stays the one it states. O(1) besides
    /// `task`.
    pub(crate) fn run(self, task: impl Task) {
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2")]
        fn avx2(task: impl Task) {
            task.run();
        }
        match self.0 {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: as in `Kernel::resolve`.
            Level::Avx2 => unsafe { avx2(task) },
            _ => task.run(),
        }
    }

    /// Resolves `job`'s accumulated `cells` into `out`, rows `stride` bytes
    /// apart, as [`raster::resolve`] does, bit for bit; `cells` or `out`
    /// too short for the job panics as there. O(p) for p raster pixels.
    pub fn resolve(self, job: &Job, cells: &[i32], out: &mut [u8], stride: usize) {
        if job.width == 0 || job.height == 0 {
            return;
        }
        match self.0 {
            Level::Scalar => raster::resolve(job, cells, out, stride),
            #[cfg(target_arch = "x86_64")]
            // SAFETY: a `Sse42` kernel is made only where SSE4.2 and the
            // SSE4.1, SSSE3, and SSE3 it implies were detected.
            Level::Sse42 => unsafe { x86::resolve_sse42(job, cells, out, stride) },
            #[cfg(target_arch = "x86_64")]
            // SAFETY: an `Avx2` kernel is made only where AVX2 and the AVX,
            // SSE4.2, SSE4.1, SSSE3, and SSE3 it implies were detected.
            Level::Avx2 => unsafe { x86::resolve_avx2(job, cells, out, stride) },
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            // SAFETY: a `Neon` kernel is made only in a build that enables
            // NEON for every function.
            Level::Neon => unsafe { aarch64::resolve_neon(job, cells, out, stride) },
        }
    }
}

impl Kernel {
    /// Appends the lines of the closed polygons of `points`, the contour
    /// ending at each of `ends` in turn, moved by −`origin` and scaled by
    /// `factor`, to `out`, as `Polygons::lines_within` makes them: the
    /// scalar reference's lines and work, or `None` with the lines it holds
    /// then, bit for bit. The AVX2 kernel makes four lines a step and the
    /// SSE4.2 and NEON kernels make two, leaving lines that need a split or
    /// pass `limit` to the reference; the scalar kernel runs the reference
    /// directly. O(p + min(n, limit)) for p points and n lines, as there.
    pub fn lines(
        self,
        points: &[[i32; 2]],
        ends: &[usize],
        origin: [i32; 2],
        factor: i32,
        out: &mut Vec<Line>,
        limit: u64,
    ) -> Option<u64> {
        let moved = |[x, y]: [i32; 2]| [(x - origin[0]) * factor, (y - origin[1]) * factor];
        match self.0 {
            #[cfg(target_arch = "x86_64")]
            Level::Avx2 => {
                // SAFETY: as in `Kernel::resolve`, `Avx2` detection includes AVX2.
                match unsafe {
                    dispatch_lines::<x86::Avx2Lines>(points, ends, origin, factor, out, limit)
                } {
                    Some(work) => Some(work),
                    None => raster::split_lines(points, ends, moved, out, limit),
                }
            }
            #[cfg(target_arch = "x86_64")]
            Level::Sse42 => {
                // SAFETY: as in `Kernel::resolve`, `Sse42` detection includes SSE4.2.
                match unsafe {
                    dispatch_lines::<x86::Sse42Lines>(points, ends, origin, factor, out, limit)
                } {
                    Some(work) => Some(work),
                    None => raster::split_lines(points, ends, moved, out, limit),
                }
            }
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            Level::Neon => {
                // SAFETY: `Neon` is built only where NEON is statically enabled.
                match unsafe {
                    dispatch_lines::<aarch64::NeonLines>(points, ends, origin, factor, out, limit)
                } {
                    Some(work) => Some(work),
                    None => raster::split_lines(points, ends, moved, out, limit),
                }
            }
            Level::Scalar => raster::closed_lines(points, ends, moved, out, limit),
        }
    }

    /// [`Kernel::resolve`], leaving `job`'s cells, the first stride × rows
    /// of `cells`, 0, as the CPU executor keeps its cells between jobs. A
    /// single-sampled job whose rows fill `out` without gaps and hold whole
    /// steps of 16 cells, as a strip's do, sets each half of a step that
    /// is not all 0 to 0 as it reads it, in AVX2, SSE4.2, and NEON, and the
    /// cells that are 0 already, most of a strip's, are left; every other
    /// job's are set to 0 after its resolve. `cells` or `out` too short for
    /// the job panics, as in [`Kernel::resolve`]. O(p) for p raster pixels.
    pub fn resolve_clearing(self, job: &Job, cells: &mut [i32], out: &mut [u8], stride: usize) {
        if job.width == 0 || job.height == 0 {
            // No pixels, and no cells.
            return;
        }
        #[cfg(any(
            target_arch = "x86_64",
            all(target_arch = "aarch64", target_feature = "neon")
        ))]
        if !job.supersample && stride == job.width as usize && job.width.is_multiple_of(16) {
            match self.0 {
                #[cfg(target_arch = "x86_64")]
                // SAFETY: as in `Kernel::resolve`.
                Level::Avx2 => return unsafe { x86::resolve_clearing_avx2(job, cells, out) },
                #[cfg(target_arch = "x86_64")]
                // SAFETY: as in `Kernel::resolve`.
                Level::Sse42 => return unsafe { x86::resolve_clearing_sse42(job, cells, out) },
                #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                // SAFETY: as in `Kernel::resolve`.
                Level::Neon => return unsafe { aarch64::resolve_clearing_neon(job, cells, out) },
                _ => {}
            }
        }
        self.resolve(job, cells, out, stride);
        let count = job.stride() as usize * job.rows() as usize;
        cells[..count].fill(0);
    }
}

/// A single-sampled step's 16 cells, which a kernel reads and, when they
/// are a job's cells to clear, sets to 0 by halves of 8 once read.
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon")
))]
trait Step {
    fn get(&self) -> &[i32];
    /// Its 16 cells as a mutable slice when they are to be cleared, `None`
    /// otherwise. O(1).
    fn get_mut(&mut self) -> Option<&mut [i32]>;
}

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon")
))]
impl Step for &[i32] {
    #[inline(always)]
    fn get(&self) -> &[i32] {
        self
    }

    #[inline(always)]
    fn get_mut(&mut self) -> Option<&mut [i32]> {
        None
    }
}

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon")
))]
impl Step for &mut [i32] {
    #[inline(always)]
    fn get(&self) -> &[i32] {
        self
    }

    #[inline(always)]
    fn get_mut(&mut self) -> Option<&mut [i32]> {
        Some(self)
    }
}

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon")
))]
pub(super) use lines::{LinesBackend, drive_lines};

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon")
))]
mod lines {
    use std::mem::MaybeUninit;

    use crate::raster::{CROSSING, LINE_BLOCK, Line, MAX_EXTENT};

    /// Per-architecture SIMD backend for [`drive_lines`].
    ///
    /// # Safety
    /// Every `unsafe fn` may assume the backend's required SIMD instructions
    /// (`AVX2`, `SSE4.2`, or `NEON`) are active on the executing CPU.
    /// Implementors must guarantee the slot-initialisation invariants that
    /// [`drive_lines`] relies on when advancing `Vec::set_len`:
    /// - [`emit`](Self::emit) initialises all `Self::STEP` entries of `slots`.
    /// - [`close_with_tail`](Self::close_with_tail) initialises all
    ///   `Self::STEP + rem.len()` entries of `slots` for `rem.len() < Self::STEP`.
    /// - [`emit_tail`](Self::emit_tail) initialises all `pts.len()` entries of
    ///   `slots` for `pts.len() < Self::STEP`.
    pub(crate) unsafe trait LinesBackend: Sized {
        /// Points processed per vector step (`4` for AVX2, `2` for SSE4.2 and NEON).
        const STEP: usize;
        type Vec: Copy;

        /// Dispatches [`drive_lines`] under the backend's target features for
        /// `MODE`. O(p) for p points.
        unsafe fn run_mode<const MODE: u8>(
            points: &[[i32; 2]],
            ends: &[usize],
            origin: [i32; 2],
            factor: i32,
            out: &mut Vec<Line>,
            limit: u64,
        ) -> Option<u64>;

        /// Initialises per-call origin, factor, and extent accumulators. O(1).
        unsafe fn new(origin: [i32; 2], factor: i32) -> Self;
        /// Loads and transforms `B::STEP` points from `chunk`. O(1).
        unsafe fn load<const MODE: u8>(&self, chunk: &[[i32; 2]]) -> Self::Vec;
        /// Emits `B::STEP` connecting lines from `prev` to `next` into `slots`.
        /// O(1).
        unsafe fn emit(
            &mut self,
            prev: Self::Vec,
            next: Self::Vec,
            slots: &mut [MaybeUninit<Line>],
        );
        /// Emits the final vector, `rem` tail points (`rem.len() < B::STEP`),
        /// and the contour closing line to `head`. O(1).
        unsafe fn close_with_tail<const MODE: u8>(
            &mut self,
            prev: Self::Vec,
            rem: &[[i32; 2]],
            head: [i32; 2],
            slots: &mut [MaybeUninit<Line>],
        );
        /// Emits a short contour (`1..B::STEP` points) closing to `head`. O(1).
        unsafe fn emit_tail<const MODE: u8>(
            &mut self,
            pts: &[[i32; 2]],
            head: [i32; 2],
            slots: &mut [MaybeUninit<Line>],
        );
        /// Folds accumulated lane cell counts (resetting them to 0) and
        /// returns `(cells_sum, max_extent)`. O(1).
        unsafe fn flush_extents(&mut self) -> (u32, u32);
    }

    /// Dispatches `B::run_mode` by `factor` (`0`: ×1, `1`: ×4, `2`: general).
    /// O(p) for p points.
    #[inline(always)]
    pub(super) unsafe fn dispatch_lines<B: LinesBackend>(
        points: &[[i32; 2]],
        ends: &[usize],
        origin: [i32; 2],
        factor: i32,
        out: &mut Vec<Line>,
        limit: u64,
    ) -> Option<u64> {
        // SAFETY: caller guarantees `B`'s SIMD features are active.
        unsafe {
            match factor {
                1 => B::run_mode::<0>(points, ends, origin, factor, out, limit),
                4 => B::run_mode::<1>(points, ends, origin, factor, out, limit),
                _ => B::run_mode::<2>(points, ends, origin, factor, out, limit),
            }
        }
    }

    /// Reserves room for `count` lines past `out`'s length. O(1) when `out`
    /// has capacity for `count` more lines; O(n) worst case for
    /// `n = out.len() + count` when reallocating.
    #[inline(always)]
    fn reserve_slots(out: &mut Vec<Line>, count: usize) -> &mut [MaybeUninit<Line>] {
        out.reserve(count);
        &mut out.spare_capacity_mut()[..count]
    }

    /// Steps `backend` through `points` (a multiple of `B::STEP`) into `slots`,
    /// returning the final transformed vector. O(n) for n points.
    #[inline(always)]
    unsafe fn step_chunks<const MODE: u8, B: LinesBackend>(
        backend: &mut B,
        mut prev: B::Vec,
        points: &[[i32; 2]],
        slots: &mut [MaybeUninit<Line>],
    ) -> B::Vec {
        for (chunk, chunk_slots) in points
            .chunks_exact(B::STEP)
            .zip(slots.chunks_exact_mut(B::STEP))
        {
            // SAFETY: `chunk` and `chunk_slots` have length `B::STEP`.
            unsafe {
                let next = backend.load::<MODE>(chunk);
                backend.emit(prev, next, chunk_slots);
                prev = next;
            }
        }
        prev
    }

    /// Folds `backend`'s accumulated extents into `checked` and reports whether
    /// any extent passes `MAX_EXTENT` or total work passes `limit`. O(1).
    #[inline(always)]
    unsafe fn past<B: LinesBackend>(
        backend: &mut B,
        checked: &mut u64,
        lines: usize,
        limit: u64,
    ) -> bool {
        // SAFETY: `B`'s target features are active.
        let (cells, widest) = unsafe { backend.flush_extents() };
        *checked += u64::from(cells);
        widest > MAX_EXTENT as u32 || CROSSING * (lines as u64 + *checked) > limit
    }

    /// Shared contour, block, and limit-folding driver for all SIMD lines
    /// kernels: emits whole contours via `B`, checking extents and `limit`
    /// after each `LINE_BLOCK` step block, after contours once `LINE_BLOCK`
    /// lines are unchecked (at most every `2 × LINE_BLOCK + 2 × B::STEP - 2`
    /// lines), and at the end; returns `None` with `out` restored if any line
    /// needs splitting or work passes `limit`. O(p) for p points.
    #[inline(always)]
    pub(crate) unsafe fn drive_lines<const MODE: u8, B: LinesBackend>(
        points: &[[i32; 2]],
        ends: &[usize],
        origin: [i32; 2],
        factor: i32,
        out: &mut Vec<Line>,
        limit: u64,
    ) -> Option<u64> {
        const {
            assert!(B::STEP.is_power_of_two() && LINE_BLOCK.is_multiple_of(B::STEP));
        }
        let first = out.len();
        // SAFETY: caller (`B::run_mode`) runs under `B`'s target features.
        let mut backend = unsafe { B::new(origin, factor) };
        let mut checked = 0u64;
        let mut unchecked = 0;
        let mut start = 0;
        for &end in ends {
            let contour = &points[start..end];
            start = end;
            let Some(&head) = contour.first() else {
                continue;
            };
            let (chunks, rem) = contour.split_at(contour.len() & !(B::STEP - 1));
            if chunks.len() >= B::STEP {
                let (first_chunk, mut rest) = chunks.split_at(B::STEP);
                // SAFETY: `first_chunk` has length `B::STEP`.
                let mut prev = unsafe { backend.load::<MODE>(first_chunk) };
                while rest.len() > LINE_BLOCK {
                    let block;
                    (block, rest) = rest.split_at(LINE_BLOCK);
                    let slots = reserve_slots(out, LINE_BLOCK);
                    // SAFETY: `LINE_BLOCK` is a multiple of `B::STEP`, so
                    // `step_chunks` initialises all `LINE_BLOCK` slots.
                    unsafe {
                        prev = step_chunks::<MODE, B>(&mut backend, prev, block, slots);
                        out.set_len(out.len() + LINE_BLOCK);
                        if past(&mut backend, &mut checked, out.len() - first, limit) {
                            out.truncate(first);
                            return None;
                        }
                    }
                    unchecked = 0;
                }
                let total = rest.len() + B::STEP + rem.len();
                let slots = reserve_slots(out, total);
                let (step_slots, closing_slots) = slots.split_at_mut(rest.len());
                // SAFETY: `rest` and `step_slots` have matching
                // multiple-of-`STEP` length; `closing_slots` has length
                // `B::STEP + rem.len()`.
                unsafe {
                    prev = step_chunks::<MODE, B>(&mut backend, prev, rest, step_slots);
                    backend.close_with_tail::<MODE>(prev, rem, head, closing_slots);
                    out.set_len(out.len() + total);
                }
                unchecked += total;
            } else {
                let total = contour.len();
                let slots = reserve_slots(out, total);
                // SAFETY: `contour` is non-empty with length `< B::STEP`, and
                // `emit_tail` initialises all `total` reserved slots.
                unsafe {
                    backend.emit_tail::<MODE>(contour, head, slots);
                    out.set_len(out.len() + total);
                }
                unchecked += total;
            }
            if unchecked >= LINE_BLOCK {
                // SAFETY: `B`'s target features are active.
                if unsafe { past(&mut backend, &mut checked, out.len() - first, limit) } {
                    out.truncate(first);
                    return None;
                }
                unchecked = 0;
            }
        }
        // SAFETY: `B`'s target features are active.
        if unsafe { past(&mut backend, &mut checked, out.len() - first, limit) } {
            out.truncate(first);
            return None;
        }
        Some(CROSSING * ((out.len() - first) as u64 + checked))
    }
}

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon")
))]
use lines::dispatch_lines;

/// The four subrows of a supersampled row's `cells`, each in chunks of
/// `size` cells. O(1).
fn subrows(cells: &[i32], size: usize) -> [ChunksExact<'_, i32>; 4] {
    let span = cells.len() / 4;
    std::array::from_fn(|sub| cells[sub * span..(sub + 1) * span].chunks_exact(size))
}

/// Scalar reference for [`round_pack_f64x2`]: rounds two `f64` values within
/// `±2³⁰` to nearest `i32` (ties to even) via the IEEE-754 `2⁵² + 2⁵¹` shift
/// and packs them into one `u64`. O(1).
#[cfg(any(
    test,
    not(any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        )
    ))
))]
#[inline(always)]
fn round_pack_f64x2_scalar(p: [f64; 2]) -> u64 {
    const SHIFT: f64 = 6_755_399_441_055_744.0;
    let x = (p[0] + SHIFT).to_bits() as u32;
    let y = (p[1] + SHIFT).to_bits() as u32;
    u64::from(x) | (u64::from(y) << 32)
}

/// Rounds two `f64` coordinates (each within `±2³⁰`) to nearest `i32`, ties
/// to even, and returns them packed into one `u64` (`x` in the low 32 bits,
/// `y` in the high 32 bits). Chosen at compile time for the build target's
/// instruction set. O(1).
#[inline(always)]
pub(crate) fn round_pack_f64x2(p: [f64; 2]) -> u64 {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        x86::round_pack_f64x2_sse2(p)
    }
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        aarch64::round_pack_f64x2_neon(p)
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        )
    )))]
    {
        round_pack_f64x2_scalar(p)
    }
}

/// Scalar reference for [`cff_decode_1b_8`]. O(1).
#[cfg(any(
    test,
    not(any(
        all(target_arch = "x86_64", target_feature = "sse4.2"),
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        )
    ))
))]
#[inline(always)]
fn cff_decode_1b_8_scalar(src: &[u8; 8], dst: &mut [f32; 8]) -> usize {
    let mut i = 0;
    while i < 8 {
        let b = src[i];
        if b.wrapping_sub(32) >= 215 {
            return i;
        }
        dst[i] = (i32::from(b) - 139) as f32;
        i += 1;
    }
    8
}

/// Decodes up to 8 consecutive one-byte CFF/CFF2 integers (`32..=246` ->
/// `-107..=107`) from `src` into `dst` using the build target's compile-time
/// vector instructions, returning the count (`0..=8`) before the first
/// non-1-byte byte. May write into `dst` past the returned count. O(1).
#[inline(always)]
pub(crate) fn cff_decode_1b_8(src: &[u8; 8], dst: &mut [f32; 8]) -> usize {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        // SAFETY: the build enables AVX2.
        unsafe { x86::cff_decode_1b_8_avx2(src, dst) }
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse4.2",
        not(target_feature = "avx2")
    ))]
    {
        // SAFETY: the build enables SSE4.2.
        unsafe { x86::cff_decode_1b_8_sse42(src, dst) }
    }
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        aarch64::cff_decode_1b_8_neon(src, dst)
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "sse4.2"),
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        )
    )))]
    {
        cff_decode_1b_8_scalar(src, dst)
    }
}

/// The flags [`glyf_points`] takes at once.
pub(crate) const GLYF_FLAGS: usize = 32;
/// The points [`glyf_points`] decodes at once.
pub(crate) const GLYF_POINTS: usize = 8;

/// Scalar reference for [`glyf_points`]. O(f) for f flags.
#[cfg(any(
    test,
    not(any(
        all(target_arch = "x86_64", target_feature = "sse4.2"),
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        )
    ))
))]
fn glyf_points_scalar(
    flags: &[u8],
    bytes: &[u8],
    at: u32,
    start: i32,
    points: &mut [[f32; 2]],
) -> (u32, u32) {
    // A point's delta on the axis whose bits its flag, shifted right, holds
    // in bits 0 and 3, and the bytes it takes.
    let delta = |flag: u8, at: u32| {
        let byte = |at: u32| bytes.get(at as usize).copied().unwrap_or(0);
        match (flag & 1 != 0, flag & 8 != 0) {
            (true, true) => (i32::from(byte(at)), 1),
            (true, false) => (-i32::from(byte(at)), 1),
            (false, true) => (0, 0),
            (false, false) => (i32::from(i16::from_be_bytes([byte(at), byte(at + 1)])), 2),
        }
    };
    let x_size: u32 = flags.iter().map(|flag| delta(flag >> 1, at).1).sum();
    let mut at = [at, at + x_size];
    let (mut sums, mut largest) = ([start, 0i32], 0);
    for (point, flag) in points.iter_mut().zip(flags) {
        for axis in 0..2 {
            let (delta, size) = delta(flag >> (1 + axis), at[axis]);
            at[axis] += size;
            sums[axis] = sums[axis].wrapping_add(delta);
            largest = largest.max(sums[axis].unsigned_abs());
            point[axis] = sums[axis] as f32;
        }
    }
    (at[1], largest)
}

/// The points of a simple `glyf` glyph, one for each of `flags`, into
/// `points`, from the stream of their x deltas at `at` in `bytes`, which
/// ends where that of their y deltas starts; bytes past the end of `bytes`
/// read as 0. The x sums start at `start` and the y sums at 0, and they wrap
/// as an `i32`. Returns where the y stream ends, and the largest magnitude
/// among the coordinates.
///
/// `flags` holds a multiple of [`GLYF_FLAGS`], and `points` a multiple of
/// [`GLYF_POINTS`] no larger; the flags past the glyph's own mark a delta of
/// 0 on both axes. Chosen at compile time for the build target's instruction
/// set. O(f) for f flags.
#[inline(always)]
pub(crate) fn glyf_points(
    flags: &[u8],
    bytes: &[u8],
    at: u32,
    start: i32,
    points: &mut [[f32; 2]],
) -> (u32, u32) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        // SAFETY: the build enables AVX2.
        unsafe { x86::glyf_points_avx2(flags, bytes, at, start, points) }
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse4.2",
        not(target_feature = "avx2")
    ))]
    {
        // SAFETY: the build enables SSE4.2.
        unsafe { x86::glyf_points_sse42(flags, bytes, at, start, points) }
    }
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        // SAFETY: the build enables NEON.
        unsafe { aarch64::glyf_points_neon(flags, bytes, at, start, points) }
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "sse4.2"),
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        )
    )))]
    {
        glyf_points_scalar(flags, bytes, at, start, points)
    }
}

#[cfg(test)]
mod tests;
