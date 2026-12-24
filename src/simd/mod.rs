//! The CPU's levels of SIMD instructions (`docs/design.md`, SIMD kernels),
//! and helpers with a form for each.
//!
//! The [cells](crate::raster::cells) and the paint pipeline's loops over
//! pixels are compiled for each level and run at the [`Kernel`] chosen once
//! per process from the CPU's features, unless [`Kernel::choose`] fixes
//! another the CPU runs first. The helpers here are chosen at compile time.
//! At every level each gives what its scalar reference does, bit for bit.

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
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
pub(crate) mod pairs;
#[cfg(target_arch = "x86_64")]
mod x86;

use std::sync::OnceLock;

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

/// A level of instructions that the CPU has. Only [`Kernel::supported`] and
/// [`Kernel::chosen`] make one, after detecting them, so holding one proves
/// they are present.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Kernel(Level);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Level {
    /// The instructions of the build itself.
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
    /// The kernels the CPU runs, the scalar one first and the widest last.
    /// O(1).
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

    /// Its CPU level, whose instructions the CPU has. O(1).
    pub(crate) fn level(self) -> Level {
        self.0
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
            // SAFETY: an `Avx2` kernel is made only where AVX2 and the AVX,
            // SSE4.2, SSE4.1, SSSE3, and SSE3 it implies were detected.
            Level::Avx2 => unsafe { avx2(task) },
            _ => task.run(),
        }
    }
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

// The build target's forms of the decoders below.
#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
use aarch64::{cff_decode_1b_8_neon as decode_numbers, glyf_points_neon as decode_points};
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
use x86::{cff_decode_1b_8_avx2 as decode_numbers, glyf_points_avx2 as decode_points};
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "sse4.2",
    not(target_feature = "avx2")
))]
use x86::{cff_decode_1b_8_sse42 as decode_numbers, glyf_points_sse42 as decode_points};
#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "sse4.2"),
    all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    )
)))]
use {cff_decode_1b_8_scalar as decode_numbers, glyf_points_scalar as decode_points};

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
    // SAFETY: the build enables the instructions of the form it chose.
    #[allow(unused_unsafe)]
    unsafe {
        decode_numbers(src, dst)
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
    // SAFETY: the build enables the instructions of the form it chose.
    #[allow(unused_unsafe)]
    unsafe {
        decode_points(flags, bytes, at, start, points)
    }
}

#[cfg(test)]
mod tests;
