//! The CPU executor's SIMD kernels (`docs/design.md`, SIMD kernels): the
//! resolve of a job's accumulated cells, its per-row prefix sums, their
//! coverage under the fill rule scaled to 8 bits, and that coverage packed
//! into the job's R8 rows, in AVX2 and SSE4.2 on x86-64 and NEON on
//! AArch64, beside the scalar reference, [`raster::resolve`]; and the
//! lines of a glyph's flattened points ([`Kernel::lines`]) in AVX2, SSE4.2,
//! and NEON, beside the scalar reference.
//!
//! Each kernel runs the reference's 32-bit integer arithmetic, wrapping
//! where it wraps and keeping the low byte where it narrows to 8 bits; the
//! order of its additions differs, which integer addition does not see,
//! and where the x86 kernels fold even-odd sums, and they and NEON scale
//! single-sampled coverage, by other operations, those give the
//! reference's byte for every 32-bit sum, so its coverage is the
//! reference's bit for bit. The
//! kernel is chosen once per process from the CPU's features, unless
//! [`Kernel::choose`] fixes another the CPU runs first. Accumulation
//! scatters into the cells and stays scalar.

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod aarch64;
#[cfg(target_arch = "x86_64")]
mod x86;

use std::slice::ChunksExact;
use std::sync::OnceLock;

use crate::raster::{self, Job, Line};

/// The kernel [`Kernel::chosen`] gives: the widest the CPU runs, set on
/// its first use, unless [`Kernel::choose`] set another first.
static CHOSEN: OnceLock<Kernel> = OnceLock::new();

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
    /// gives for the rest of the process, as measuring on this CPU what a
    /// CPU of a lower level runs needs; false, changing nothing, once a
    /// kernel has been chosen. O(1).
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
                match unsafe { x86::lines_avx2(points, ends, origin, factor, out, limit) } {
                    Some(work) => Some(work),
                    None => raster::split_lines(points, ends, moved, out, limit),
                }
            }
            #[cfg(target_arch = "x86_64")]
            Level::Sse42 => {
                // SAFETY: as in `Kernel::resolve`, `Sse42` detection includes SSE4.2.
                match unsafe { x86::lines_sse42(points, ends, origin, factor, out, limit) } {
                    Some(work) => Some(work),
                    None => raster::split_lines(points, ends, moved, out, limit),
                }
            }
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            Level::Neon => {
                // SAFETY: `Neon` is built only where NEON is statically enabled.
                match unsafe { aarch64::lines_neon(points, ends, origin, factor, out, limit) } {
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

/// The four subrows of a supersampled row's `cells`, each in chunks of
/// `size` cells. O(1).
fn subrows(cells: &[i32], size: usize) -> [ChunksExact<'_, i32>; 4] {
    let span = cells.len() / 4;
    std::array::from_fn(|sub| cells[sub * span..(sub + 1) * span].chunks_exact(size))
}

/// Rounds two `f64` coordinates (each within `±2³⁰`) to nearest `i32`, ties
/// to even, and returns them packed into one `u64` (`x` in the low 32 bits,
/// `y` in the high 32 bits). O(1).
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
        const SHIFT: f64 = 6_755_399_441_055_744.0;
        let x = (p[0] + SHIFT).to_bits() as u32;
        let y = (p[1] + SHIFT).to_bits() as u32;
        u64::from(x) | (u64::from(y) << 32)
    }
}

/// Decodes up to 8 consecutive one-byte CFF/CFF2 integers (`32..=246` ->
/// `-107..=107`) from `src` into `dst` using the build target's vector
/// instructions, returning the count (`0..=8`) before the first non-1-byte
/// byte. May write into `dst` past the returned count. O(1).
#[inline(always)]
pub(crate) fn cff_decode_1b_8(src: &[u8; 8], dst: &mut [f32; 8]) -> usize {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        x86::cff_decode_1b_8_avx2(src, dst)
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse4.2",
        not(target_feature = "avx2")
    ))]
    {
        x86::cff_decode_1b_8_sse42(src, dst)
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
}

#[cfg(test)]
mod tests;
