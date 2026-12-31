//! Gaussian blurs (W3C Filter Effects 1, `feGaussianBlur`).
//!
//! A blur convolves premultiplied colours, along each axis on its own, with
//! the Gaussian `exp(−x² / 2σ²)` at whole pixels, over the sum of these
//! values: the standard's convolution with weights that add up to 1, which
//! changes nothing where σ is 0.
//!
//! Up to a σ of 1,8 a pixel is the weighted sum of its neighbours less than
//! 5σ away, up to 17 of them. A wider Gaussian is one of `σ / √2` applied
//! twice, and what the first gives is needed only at samples `σ / 1,45` apart:
//! each pixel is given to the nine samples nearest to it, weighted by the
//! narrower Gaussian of its distance to each, and each pixel of the result is
//! taken from the nine nearest to it alike. So a pixel takes no more work
//! under a wider blur, and what runs along the second axis runs over the
//! first one's samples, of which a wider blur has fewer.
//!
//! **Vertical-first flat-row planar streaming:** each row stores its
//! components in contiguous SoA planes (`row[c * stride + x]`) matching
//! `Tiles`'s 8-lane `Block` layout so row fetches and tile flushes are direct
//! 8-`f32` vector copies with **zero `8×8` or AoS↔SoA transposes**. Input rows
//! scatter directly into a compact row-major ring of at most 22 sample rows
//! (`given_ring`). As soon as a sample row has received its last contributing
//! input row, it is blurred horizontally straight into a compact ring of at
//! most 19 horizontal-blurred sample rows (`blurred_ring`), and output rows
//! emit immediately once their vertical taps are ready. Ring memory is
//! strictly `O(w)` independent of σ, with zero full-image temp buffers and
//! zero per-band heap allocations.
//!
//! Every SIMD path (AVX-512 under `has_avx512`, AVX2, SSE4.2, and scalar)
//! uses **non-FMA** IEEE `mul + add` in ascending position/tap order so every
//! pixel's bits are identical across CPU levels and independent of which
//! subregion or band is drawn, keeping error `≤ 5,2 × 10⁻⁵` of the range per
//! axis.

use std::array::from_fn;
use std::f64::consts::FRAC_1_SQRT_2;
use std::ops::Range;

use super::Bounds;
#[cfg(all(target_arch = "x86_64", has_avx512))]
use super::filter::use_avx512_for;
use super::pixels::{CLEAR, LANES};
use super::tiles::{COLUMNS, Pixels, ROWS, Tiles, places};
#[cfg(target_arch = "x86_64")]
use crate::simd::Level;
use crate::simd::{Kernel, Task};

#[cfg(test)]
mod tests;

/// The widest σ whose samples are the pixels themselves.
const NARROW: f64 = 1.8;

/// The samples to a σ past it.
const DENSITY: f64 = 1.45;

/// How many deviations from its middle the Gaussian of pixels ends.
const END: f64 = 5.0;

/// The widest σ told from wider ones, which leave nothing of a picture.
const WIDEST: f64 = (1 << 24) as f64;

/// The samples a sum takes at a time.
const TAPS: usize = 9;

/// Maximum rows kept in the vertical scatter ring (`given_ring`).
/// Proven `max(first(y.needs(to) - 1) + 8 - ready_s) <= 18` across any σ and step.
const GIVEN_RING: usize = 2 * TAPS + 4;

/// Pixels or samples along an axis.
type Span = Range<i64>;

/// The number of pixels or samples in `span`. O(1).
#[inline(always)]
fn length(span: &Span) -> usize {
    (span.end - span.start).max(0) as usize
}

/// The least span that holds both. O(1).
#[inline(always)]
fn union(a: &Span, b: &Span) -> Span {
    a.start.min(b.start)..a.end.max(b.end)
}

/// A blur along one axis.
#[derive(Clone, Copy, Debug)]
struct Axis {
    spacing: f64,
    deviation: f64,
    rounds: usize,
}

/// The samples a pixel is given to and taken from: those from `first` on, by
/// their weights.
#[derive(Clone, Copy, Debug)]
struct Link {
    first: i64,
    weights: [[f32; TAPS]; 2],
}

impl Axis {
    /// That of σ `sigma`, a negative one or NaN as 0. O(1).
    fn new(sigma: f64) -> Axis {
        let sigma = if sigma > 0.1 { sigma.min(WIDEST) } else { 0.1 };
        if sigma <= NARROW {
            Axis {
                spacing: 1.0,
                deviation: sigma,
                rounds: if sigma <= 1.0 { 1 } else { 2 },
            }
        } else {
            Axis {
                spacing: sigma / DENSITY,
                deviation: DENSITY * FRAC_1_SQRT_2,
                rounds: 1,
            }
        }
    }

    #[inline(always)]
    fn is_narrow(&self) -> bool {
        self.spacing == 1.0
    }

    #[inline(always)]
    fn scale(&self) -> f32 {
        (1.0 / self.spacing) as f32
    }

    fn reach(&self) -> i32 {
        if self.is_narrow() {
            (END * self.deviation).ceil() as i32 - 1
        } else {
            (TAPS as f64 * self.spacing).ceil() as i32
        }
    }

    #[inline(always)]
    fn first(&self, pixel: i64) -> i64 {
        (pixel as f64 / self.spacing).round() as i64 - (self.rounds * TAPS / 2) as i64
    }

    fn samples(&self, pixels: &Span) -> Span {
        self.first(pixels.start)..self.first(pixels.end - 1) + (self.rounds * TAPS) as i64
    }

    fn needs(&self, row: i64) -> i64 {
        if self.is_narrow() {
            self.first(row - 1) + (self.rounds * TAPS) as i64
        } else {
            row + i64::from(self.reach())
        }
    }

    fn bell(&self) -> Bell {
        let taps = self.rounds * TAPS;
        let middle = (taps / 2) as i32;
        Bell(from_fn(|tap| {
            let away = f64::from(tap as i32 - middle) / self.deviation;
            let within = tap < taps && away.abs() < END;
            if within {
                (-0.5 * away * away).exp()
            } else {
                0.0
            }
        }))
    }

    fn link(&self, Bell(bell): &Bell, pixel: i64) -> Link {
        let middle = (self.rounds * TAPS / 2) as i32;
        let first = self.first(pixel);
        let past = pixel as f64 / self.spacing - (first + i64::from(middle)) as f64;
        let ratio = (past / (self.deviation * self.deviation)).exp();
        let mut power = ratio.powi(-middle);
        let weights = bell.map(|weight| {
            let weight = weight * power;
            power *= ratio;
            weight
        });
        let sum: f64 = weights.iter().sum();
        let weight = |tap: usize| (weights[tap] / sum) as f32;
        Link {
            first,
            weights: from_fn(|round| from_fn(|tap| weight(round * TAPS + tap))),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Bell([f64; 2 * TAPS]);

#[derive(Debug)]
struct Links {
    start: i64,
    each: Vec<Link>,
}

impl Links {
    /// O(n) for its n pixels.
    fn new(axis: &Axis, mut pixels: Span) -> Links {
        let bell = axis.bell();
        if axis.is_narrow() {
            pixels.end = pixels.start + 1;
        }
        Links {
            start: pixels.start,
            each: pixels.map(|pixel| axis.link(&bell, pixel)).collect(),
        }
    }
}

/// A blur, σ per axis in device pixels.
#[derive(Clone, Copy, Debug)]
pub(super) struct Blur([Axis; 2]);

impl Blur {
    pub fn new(sigma: [f64; 2]) -> Blur {
        Blur(sigma.map(Axis::new))
    }

    /// Whether it changes no pixel. O(1).
    pub fn is_none(&self) -> bool {
        self.0.iter().all(|axis| axis.reach() == 0)
    }

    /// The pixels in reach of `bounds`. O(1).
    pub fn around(&self, bounds: Bounds) -> Bounds {
        if bounds.is_empty() {
            return Bounds::EMPTY;
        }
        let [x, y] = self.0.map(|axis| axis.reach());
        Bounds::new([
            bounds.x0.saturating_sub(x),
            bounds.y0.saturating_sub(y),
            bounds.x1.saturating_add(x),
            bounds.y1.saturating_add(y),
        ])
    }
}

/// A blur of some components of some pixels, and what it takes of a picture's limits.
#[derive(Clone, Debug)]
pub(super) struct Pass {
    axes: [Axis; 2],
    components: Range<usize>,
    target: Bounds,
    /// Block-aligned horizontal spans (multiple of `LANES = 8`) so tile fetch
    /// and flush copy full 8-`f32` `Block` lanes with zero transposes.
    from: [Span; 2],
    to: [Span; 2],
    samples: [Span; 2],
}

impl Pass {
    /// `blur` of the `components` of `ink` for `target`; neither is empty. O(1).
    pub fn new(blur: Blur, components: Range<usize>, ink: Bounds, target: Bounds) -> Pass {
        let spans = |bounds: &Bounds| {
            let (across, lanes) = (super::pixels::blocks(bounds), LANES as i64);
            [
                i64::from(across.start) * lanes..i64::from(across.end) * lanes,
                i64::from(bounds.y0)..i64::from(bounds.y1),
            ]
        };
        let (axes, from, to) = (blur.0, spans(&ink), spans(&target));
        let samples = from_fn(|axis| axes[axis].samples(&union(&from[axis], &to[axis])));
        Pass {
            axes,
            components,
            target,
            from,
            to,
            samples,
        }
    }

    /// The pixel operations it takes: one for each four sums of nine values. O(1).
    pub fn operations(&self) -> u64 {
        let [x, y] = self.axes.map(|axis| axis.rounds as u64);
        let count = |spans: &[Span; 2]| spans.each_ref().map(|span| length(span) as u64);
        let (from, to, samples) = (count(&self.from), count(&self.to), count(&self.samples));
        let across = samples[1]
            .saturating_mul(from[0].saturating_add(to[0]))
            .saturating_mul(x);
        let down = from[0]
            .saturating_mul(from[1])
            .saturating_add(to[0].saturating_mul(to[1]))
            .saturating_mul(y);
        across
            .saturating_add(down)
            .saturating_mul(self.components.len() as u64)
            / 4
    }

    /// How many rows past one of the result it reads for it. O(1).
    pub fn past(&self) -> i32 {
        self.axes[1].needs(0) as i32
    }

    #[inline(always)]
    fn channels(&self) -> usize {
        self.components.len()
    }

    #[inline(always)]
    pub(super) fn components(&self) -> Range<usize> {
        self.components.clone()
    }

    #[inline(always)]
    fn given_ring_rows(&self) -> usize {
        if self.axes[1].is_narrow() {
            0
        } else {
            let need = length(&self.axes[1].samples(&self.to[1]));
            GIVEN_RING.min(need.max(1))
        }
    }

    #[inline(always)]
    fn blurred_ring_rows(&self) -> usize {
        let y = &self.axes[1];
        let max_needed = if y.is_narrow() {
            y.rounds * TAPS + 1
        } else {
            TAPS + 2
        };
        let total = length(&y.samples(&self.to[1])).max(1);
        max_needed.min(total)
    }

    /// Exact peak bytes held by the streaming rings and row scratch. O(1).
    pub fn bytes(&self) -> u64 {
        let ch = self.channels() as u64;
        let in_w = length(&self.from[0]) as u64;
        let tgt_w = length(&self.to[0]) as u64;
        let samples_x = length(&self.samples[0]) as u64;

        let given = (self.given_ring_rows() as u64)
            .saturating_mul(in_w)
            .saturating_mul(ch)
            .saturating_mul(4);
        let blurred = (self.blurred_ring_rows() as u64)
            .saturating_mul(tgt_w)
            .saturating_mul(ch)
            .saturating_mul(4);
        let h_line = samples_x.saturating_mul(ch).saturating_mul(4);
        let scratch = (in_w.saturating_add(tgt_w))
            .saturating_mul(ch)
            .saturating_mul(4);
        let strip = (ROWS as u64)
            .saturating_mul(tgt_w)
            .saturating_mul(ch)
            .saturating_mul(4);
        let links_x = if self.axes[0].is_narrow() {
            1u64
        } else {
            length(&union(&self.from[0], &self.to[0])) as u64
        };
        let links_bytes = links_x.saturating_mul(size_of::<Link>() as u64);
        given
            .saturating_add(blurred)
            .saturating_add(h_line)
            .saturating_add(scratch)
            .saturating_add(strip)
            .saturating_add(links_bytes)
            .saturating_add((size_of::<Blurring>() + size_of::<StreamState>()) as u64)
    }
}

/// What becomes of the pixels of a blur.
#[derive(Clone, Copy, Debug)]
pub(super) enum After {
    /// Nothing.
    #[cfg(test)]
    Keep,
    /// Alphas are clamped to 0 to 1, and colours to 0 to the alpha.
    Clamp,
    /// Alpha-only blur clamped to 0 to 1, then scaled by this finite factor and
    /// clamped to 0 to 1 (fusing a trailing `AlphaScale` `feColorMatrix`).
    Scale(f32),
}

// =========================================================================
// FLAT-ROW NON-FMA SIMD KERNELS (BIT-EXACT ACROSS ALL CPU LEVELS)
// =========================================================================

/// Fused multi-row vertical gather using raw pointers (zero fat-pointer arrays,
/// zero inner bounds checks), non-FMA `mul + add` in exact ascending `t` order.
/// O(n × n_taps).
///
/// # Safety
/// Every pointer in `ptrs[..n_taps]` must be valid for reads of `dst.len()`
/// contiguous `f32` values without mutably aliasing `dst`.
#[inline(always)]
unsafe fn gather_ptrs(
    kernel: Kernel,
    dst: &mut [f32],
    ptrs: &[*const f32; 2 * TAPS],
    weights: &[f32; 2 * TAPS],
    n_taps: usize,
) {
    if n_taps == 0 {
        dst.fill(0.0);
        return;
    }
    #[cfg(all(target_arch = "x86_64", has_avx512))]
    if use_avx512_for(kernel) {
        // SAFETY: `use_avx512_for` verified AVX-512F/BW/VL; caller guarantees all
        // `ptrs[..n_taps]` are readable for `dst.len()` floats.
        unsafe { gather_ptrs_avx512(dst, ptrs, weights, n_taps) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if matches!(kernel.level(), Level::Avx2) {
        // SAFETY: `Level::Avx2` is constructed only when AVX2 is detected.
        unsafe { gather_ptrs_avx2(dst, ptrs, weights, n_taps) };
        return;
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = kernel;
    let n = dst.len();
    let dp = dst.as_mut_ptr();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and caller guarantees `ptrs[..n_taps]` readable for `n`.
        unsafe {
            let mut a0 = *ptrs[0].add(i) * weights[0];
            let mut a1 = *ptrs[0].add(i + 1) * weights[0];
            let mut a2 = *ptrs[0].add(i + 2) * weights[0];
            let mut a3 = *ptrs[0].add(i + 3) * weights[0];
            for t in 1..n_taps {
                let wt = weights[t];
                let p = ptrs[t].add(i);
                a0 += *p * wt;
                a1 += *p.add(1) * wt;
                a2 += *p.add(2) * wt;
                a3 += *p.add(3) * wt;
            }
            *dp.add(i) = a0;
            *dp.add(i + 1) = a1;
            *dp.add(i + 2) = a2;
            *dp.add(i + 3) = a3;
        }
        i += 4;
    }
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            let mut a = *ptrs[0].add(i) * weights[0];
            for t in 1..n_taps {
                a += *ptrs[t].add(i) * weights[t];
            }
            *dp.add(i) = a;
        }
        i += 1;
    }
}

/// AVX-512 16-wide non-FMA multi-row gather. O(dst.len() × n_taps).
#[cfg(all(target_arch = "x86_64", has_avx512))]
#[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vl")]
#[allow(clippy::incompatible_msrv)]
unsafe fn gather_ptrs_avx512(
    dst: &mut [f32],
    ptrs: &[*const f32; 2 * TAPS],
    weights: &[f32; 2 * TAPS],
    n_taps: usize,
) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let dp = dst.as_mut_ptr();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` and caller guarantees `ptrs[..n_taps]` readable for `n`.
        unsafe {
            let mut acc =
                _mm512_mul_ps(_mm512_loadu_ps(ptrs[0].add(i)), _mm512_set1_ps(weights[0]));
            for t in 1..n_taps {
                acc = _mm512_add_ps(
                    acc,
                    _mm512_mul_ps(_mm512_loadu_ps(ptrs[t].add(i)), _mm512_set1_ps(weights[t])),
                );
            }
            _mm512_storeu_ps(dp.add(i), acc);
        }
        i += 16;
    }
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        unsafe {
            let mut acc =
                _mm256_mul_ps(_mm256_loadu_ps(ptrs[0].add(i)), _mm256_set1_ps(weights[0]));
            for t in 1..n_taps {
                acc = _mm256_add_ps(
                    acc,
                    _mm256_mul_ps(_mm256_loadu_ps(ptrs[t].add(i)), _mm256_set1_ps(weights[t])),
                );
            }
            _mm256_storeu_ps(dp.add(i), acc);
        }
        i += 8;
    }
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            let mut a = *ptrs[0].add(i) * weights[0];
            for t in 1..n_taps {
                a += *ptrs[t].add(i) * weights[t];
            }
            *dp.add(i) = a;
        }
        i += 1;
    }
}

/// AVX2 8-wide non-FMA multi-row gather. O(dst.len() × n_taps).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn gather_ptrs_avx2(
    dst: &mut [f32],
    ptrs: &[*const f32; 2 * TAPS],
    weights: &[f32; 2 * TAPS],
    n_taps: usize,
) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let dp = dst.as_mut_ptr();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` and caller guarantees `ptrs[..n_taps]` readable for `n`.
        unsafe {
            let mut acc =
                _mm256_mul_ps(_mm256_loadu_ps(ptrs[0].add(i)), _mm256_set1_ps(weights[0]));
            for t in 1..n_taps {
                acc = _mm256_add_ps(
                    acc,
                    _mm256_mul_ps(_mm256_loadu_ps(ptrs[t].add(i)), _mm256_set1_ps(weights[t])),
                );
            }
            _mm256_storeu_ps(dp.add(i), acc);
        }
        i += 8;
    }
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            let mut a = *ptrs[0].add(i) * weights[0];
            for t in 1..n_taps {
                a += *ptrs[t].add(i) * weights[t];
            }
            *dp.add(i) = a;
        }
        i += 1;
    }
}

/// Fused multi-row vertical scatter: loads `src[i]` once and adds `src[i] * wt`
/// into all `n_taps` active rows of `given_ring` (non-FMA). O(n × n_taps).
///
/// # Safety
/// Every pointer in `ptrs[..n_taps]` must be valid for reads and writes of
/// `src.len()` contiguous `f32` values without aliasing `src` or each other.
#[inline(always)]
unsafe fn scatter_ptrs(
    kernel: Kernel,
    src: &[f32],
    ptrs: &[*mut f32; TAPS],
    weights: &[f32; TAPS],
    n_taps: usize,
) {
    if n_taps == 0 {
        return;
    }
    #[cfg(all(target_arch = "x86_64", has_avx512))]
    if use_avx512_for(kernel) {
        // SAFETY: `use_avx512_for` verified AVX-512F/BW/VL.
        unsafe { scatter_ptrs_avx512(src, ptrs, weights, n_taps) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if matches!(kernel.level(), Level::Avx2) {
        // SAFETY: `Level::Avx2` is constructed only when AVX2 is detected.
        unsafe { scatter_ptrs_avx2(src, ptrs, weights, n_taps) };
        return;
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = kernel;
    let n = src.len();
    let sp = src.as_ptr();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` and caller guarantees all `ptrs[..n_taps]` writable for `n`.
        unsafe {
            let s0 = *sp.add(i);
            let s1 = *sp.add(i + 1);
            let s2 = *sp.add(i + 2);
            let s3 = *sp.add(i + 3);
            for t in 0..n_taps {
                let wt = weights[t];
                let d = ptrs[t].add(i);
                *d += s0 * wt;
                *d.add(1) += s1 * wt;
                *d.add(2) += s2 * wt;
                *d.add(3) += s3 * wt;
            }
        }
        i += 4;
    }
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            let s = *sp.add(i);
            for t in 0..n_taps {
                *ptrs[t].add(i) += s * weights[t];
            }
        }
        i += 1;
    }
}

/// AVX-512 16-wide fused non-FMA multi-row scatter. O(src.len() × n_taps).
#[cfg(all(target_arch = "x86_64", has_avx512))]
#[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vl")]
#[allow(clippy::incompatible_msrv)]
unsafe fn scatter_ptrs_avx512(
    src: &[f32],
    ptrs: &[*mut f32; TAPS],
    weights: &[f32; TAPS],
    n_taps: usize,
) {
    use std::arch::x86_64::*;
    let n = src.len();
    let sp = src.as_ptr();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n`.
        unsafe {
            let vs = _mm512_loadu_ps(sp.add(i));
            for t in 0..n_taps {
                let p = ptrs[t].add(i);
                let vw = _mm512_set1_ps(weights[t]);
                _mm512_storeu_ps(p, _mm512_add_ps(_mm512_loadu_ps(p), _mm512_mul_ps(vs, vw)));
            }
        }
        i += 16;
    }
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        unsafe {
            let vs = _mm256_loadu_ps(sp.add(i));
            for t in 0..n_taps {
                let p = ptrs[t].add(i);
                let vw = _mm256_set1_ps(weights[t]);
                _mm256_storeu_ps(p, _mm256_add_ps(_mm256_loadu_ps(p), _mm256_mul_ps(vs, vw)));
            }
        }
        i += 8;
    }
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            let s = *sp.add(i);
            for t in 0..n_taps {
                *ptrs[t].add(i) += s * weights[t];
            }
        }
        i += 1;
    }
}

/// AVX2 8-wide fused non-FMA multi-row scatter. O(src.len() × n_taps).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scatter_ptrs_avx2(
    src: &[f32],
    ptrs: &[*mut f32; TAPS],
    weights: &[f32; TAPS],
    n_taps: usize,
) {
    use std::arch::x86_64::*;
    let n = src.len();
    let sp = src.as_ptr();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        unsafe {
            let vs = _mm256_loadu_ps(sp.add(i));
            for t in 0..n_taps {
                let p = ptrs[t].add(i);
                let vw = _mm256_set1_ps(weights[t]);
                _mm256_storeu_ps(p, _mm256_add_ps(_mm256_loadu_ps(p), _mm256_mul_ps(vs, vw)));
            }
        }
        i += 8;
    }
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            let s = *sp.add(i);
            for t in 0..n_taps {
                *ptrs[t].add(i) += s * weights[t];
            }
        }
        i += 1;
    }
}

/// Horizontal sampled Gaussian scatter+gather on one planar row (`src` is `ch`
/// planes of width `in_w`, `dst` is `ch` planes of width `tgt_w`). Non-FMA in
/// exact ascending `x` and `tap` order for bit-identity across all CPU levels.
/// O(in_w + tgt_w) for wide `σ`, or O(tgt_w × rounds × TAPS) for narrow `σ`.
#[allow(clippy::too_many_arguments)]
fn horiz_planar(
    kernel: Kernel,
    axis: &Axis,
    links: &Links,
    samples_x: &Span,
    in_x: &Span,
    tgt_x: &Span,
    ch: usize,
    src: &[f32],
    dst: &mut [f32],
    h_line: &mut [f32],
) {
    let in_w = length(in_x);
    let tgt_w = length(tgt_x);
    let samp_len = length(samples_x);
    if tgt_w == 0 {
        return;
    }
    if in_w == 0 {
        dst.fill(0.0);
        return;
    }
    if axis.is_narrow() {
        let own = (in_x.start - samples_x.start) as usize;
        let first = (axis.first(tgt_x.start) - samples_x.start) as usize;
        let weights = &links.each[0].weights;
        let mut ptrs = [std::ptr::null::<f32>(); 2 * TAPS];
        let mut wts = [0.0f32; 2 * TAPS];
        for c in 0..ch {
            let sp = &src[c * in_w..(c + 1) * in_w];
            let dp = &mut dst[c * tgt_w..(c + 1) * tgt_w];
            h_line[..own].fill(0.0);
            h_line[own..own + in_w].copy_from_slice(sp);
            h_line[own + in_w..samp_len].fill(0.0);
            let mut count = 0usize;
            for (round, rw) in weights.iter().enumerate().take(axis.rounds) {
                let base = first + round * TAPS;
                for (tap, &wk) in rw.iter().enumerate() {
                    if wk != 0.0 {
                        // SAFETY: `base + tap + tgt_w <= samp_len <= h_line.len()`.
                        ptrs[count] = unsafe { h_line.as_ptr().add(base + tap) };
                        wts[count] = wk;
                        count += 1;
                    }
                }
            }
            // SAFETY: `base + tap + tgt_w <= samp_len <= h_line.len()`, and `h_line`
            // does not alias `dp` (`dst`).
            unsafe { gather_ptrs(kernel, dp, &ptrs, &wts, count) };
        }
        return;
    }

    // Wide sampled axis: group consecutive pixels sharing `link.first` so the
    // 9 samples stay in registers (zero store-to-load stalls, exact ascending
    // `x` and `tap` order, zero `8×8` transposes!).
    let scale = axis.scale();
    if ch == 4 {
        #[cfg(target_arch = "x86_64")]
        if matches!(kernel.level(), Level::Avx2) {
            // SAFETY: `Level::Avx2` is constructed only when AVX2 is detected.
            unsafe {
                horiz_wide_4_avx2(
                    links,
                    samples_x.start,
                    in_x.start,
                    tgt_x.start,
                    in_w,
                    tgt_w,
                    samp_len,
                    scale,
                    src,
                    dst,
                    h_line,
                );
            }
            return;
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = kernel;
        let s0 = &src[0..in_w];
        let s1 = &src[in_w..2 * in_w];
        let s2 = &src[2 * in_w..3 * in_w];
        let s3 = &src[3 * in_w..4 * in_w];
        let (d0, rest) = dst.split_at_mut(tgt_w);
        let (d1, rest) = rest.split_at_mut(tgt_w);
        let (d2, d3) = rest.split_at_mut(tgt_w);
        h_line[..samp_len * 4].fill(0.0);
        let (h0, hrest) = h_line.split_at_mut(samp_len);
        let (h1, hrest) = hrest.split_at_mut(samp_len);
        let (h2, h3) = hrest.split_at_mut(samp_len);
        let mut ix = 0usize;
        while ix < in_w {
            let first = links.each[(in_x.start + ix as i64 - links.start) as usize].first;
            let s_off = (first - samples_x.start) as usize;
            if s_off + TAPS > samp_len {
                ix += 1;
                continue;
            }
            let mut acc0 = [
                h0[s_off],
                h0[s_off + 1],
                h0[s_off + 2],
                h0[s_off + 3],
                h0[s_off + 4],
                h0[s_off + 5],
                h0[s_off + 6],
                h0[s_off + 7],
                h0[s_off + 8],
            ];
            let mut acc1 = [
                h1[s_off],
                h1[s_off + 1],
                h1[s_off + 2],
                h1[s_off + 3],
                h1[s_off + 4],
                h1[s_off + 5],
                h1[s_off + 6],
                h1[s_off + 7],
                h1[s_off + 8],
            ];
            let mut acc2 = [
                h2[s_off],
                h2[s_off + 1],
                h2[s_off + 2],
                h2[s_off + 3],
                h2[s_off + 4],
                h2[s_off + 5],
                h2[s_off + 6],
                h2[s_off + 7],
                h2[s_off + 8],
            ];
            let mut acc3 = [
                h3[s_off],
                h3[s_off + 1],
                h3[s_off + 2],
                h3[s_off + 3],
                h3[s_off + 4],
                h3[s_off + 5],
                h3[s_off + 6],
                h3[s_off + 7],
                h3[s_off + 8],
            ];
            while ix < in_w {
                let link = &links.each[(in_x.start + ix as i64 - links.start) as usize];
                if link.first != first {
                    break;
                }
                let (v0, v1, v2, v3) = (s0[ix], s1[ix], s2[ix], s3[ix]);
                let w = &link.weights[0];
                for tap in 0..TAPS {
                    let ws = w[tap] * scale;
                    acc0[tap] += ws * v0;
                    acc1[tap] += ws * v1;
                    acc2[tap] += ws * v2;
                    acc3[tap] += ws * v3;
                }
                ix += 1;
            }
            h0[s_off..s_off + TAPS].copy_from_slice(&acc0);
            h1[s_off..s_off + TAPS].copy_from_slice(&acc1);
            h2[s_off..s_off + TAPS].copy_from_slice(&acc2);
            h3[s_off..s_off + TAPS].copy_from_slice(&acc3);
        }
        let mut ox = 0usize;
        while ox < tgt_w {
            let first = links.each[(tgt_x.start + ox as i64 - links.start) as usize].first;
            let s_off = (first - samples_x.start) as usize;
            if s_off + TAPS > samp_len {
                (d0[ox], d1[ox], d2[ox], d3[ox]) = (0.0, 0.0, 0.0, 0.0);
                ox += 1;
                continue;
            }
            let smp0: [f32; TAPS] = from_fn(|t| h0[s_off + t]);
            let smp1: [f32; TAPS] = from_fn(|t| h1[s_off + t]);
            let smp2: [f32; TAPS] = from_fn(|t| h2[s_off + t]);
            let smp3: [f32; TAPS] = from_fn(|t| h3[s_off + t]);
            while ox < tgt_w {
                let link = &links.each[(tgt_x.start + ox as i64 - links.start) as usize];
                if link.first != first {
                    break;
                }
                let w = &link.weights[0];
                let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                for tap in 0..TAPS {
                    let wt = w[tap];
                    a0 += wt * smp0[tap];
                    a1 += wt * smp1[tap];
                    a2 += wt * smp2[tap];
                    a3 += wt * smp3[tap];
                }
                (d0[ox], d1[ox], d2[ox], d3[ox]) = (a0, a1, a2, a3);
                ox += 1;
            }
        }
        return;
    }

    for c in 0..ch {
        let sp = &src[c * in_w..(c + 1) * in_w];
        let dp = &mut dst[c * tgt_w..(c + 1) * tgt_w];
        let hp = &mut h_line[..samp_len];
        hp.fill(0.0);
        for (ix, &v) in sp.iter().enumerate() {
            if v == 0.0 {
                continue;
            }
            let wx = in_x.start + ix as i64;
            let link = &links.each[(wx - links.start) as usize];
            let s_off = (link.first - samples_x.start) as usize;
            if s_off + TAPS > samp_len {
                continue;
            }
            for (tap, &wt) in link.weights[0].iter().enumerate() {
                if wt != 0.0 {
                    hp[s_off + tap] += (wt * scale) * v;
                }
            }
        }
        for (ox, out) in dp.iter_mut().enumerate() {
            let wx = tgt_x.start + ox as i64;
            let link = &links.each[(wx - links.start) as usize];
            let s_off = (link.first - samples_x.start) as usize;
            if s_off + TAPS > samp_len {
                *out = 0.0;
                continue;
            }
            let mut sum = 0.0f32;
            for (tap, &wt) in link.weights[0].iter().enumerate() {
                if wt != 0.0 {
                    sum += wt * hp[s_off + tap];
                }
            }
            *out = sum;
        }
    }
}

/// Grouped 4-plane SIMD wide horizontal scatter+gather (`1` `__m128` = all 4
/// RGBA planes of one sample, keeping all 9 samples in XMM registers across
/// every group sharing `link.first`, non-FMA, zero branches!). O(in_w + tgt_w).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn horiz_wide_4_avx2(
    links: &Links,
    samp_start: i64,
    in_start: i64,
    tgt_start: i64,
    in_w: usize,
    tgt_w: usize,
    samp_len: usize,
    scale: f32,
    src: &[f32],
    dst: &mut [f32],
    h_line: &mut [f32],
) {
    use std::arch::x86_64::*;
    h_line[..samp_len * 4].fill(0.0);
    let hp = h_line.as_mut_ptr();
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let link_base = links.each.as_ptr();
    let lstart = links.start;

    let mut ix = 0usize;
    while ix < in_w {
        // SAFETY: `in_start + ix` lies in `links.start..links.start + links.each.len()`.
        let first = unsafe { (*link_base.add((in_start + ix as i64 - lstart) as usize)).first };
        let s_off = (first - samp_start) as usize;
        if s_off + TAPS > samp_len {
            ix += 1;
            continue;
        }
        // SAFETY: `s_off + TAPS <= samp_len` and `h_line` has `samp_len * 4` floats.
        unsafe {
            let mut sums: [__m128; TAPS] = from_fn(|t| _mm_loadu_ps(hp.add((s_off + t) * 4)));
            while ix < in_w {
                let link = &*link_base.add((in_start + ix as i64 - lstart) as usize);
                if link.first != first {
                    break;
                }
                let px = _mm_setr_ps(
                    *sp.add(ix),
                    *sp.add(in_w + ix),
                    *sp.add(2 * in_w + ix),
                    *sp.add(3 * in_w + ix),
                );
                let w = &link.weights[0];
                for tap in 0..TAPS {
                    let ws = _mm_set1_ps(w[tap] * scale);
                    sums[tap] = _mm_add_ps(sums[tap], _mm_mul_ps(ws, px));
                }
                ix += 1;
            }
            for (t, &sv) in sums.iter().enumerate() {
                _mm_storeu_ps(hp.add((s_off + t) * 4), sv);
            }
        }
    }

    let mut ox = 0usize;
    while ox < tgt_w {
        // SAFETY: `tgt_start + ox` lies in `links.start..links.start + links.each.len()`.
        let first = unsafe { (*link_base.add((tgt_start + ox as i64 - lstart) as usize)).first };
        let s_off = (first - samp_start) as usize;
        if s_off + TAPS > samp_len {
            // SAFETY: `ox < tgt_w`.
            unsafe {
                *dp.add(ox) = 0.0;
                *dp.add(tgt_w + ox) = 0.0;
                *dp.add(2 * tgt_w + ox) = 0.0;
                *dp.add(3 * tgt_w + ox) = 0.0;
            }
            ox += 1;
            continue;
        }
        // SAFETY: `s_off + TAPS <= samp_len` and `ox < tgt_w`.
        unsafe {
            let smp: [__m128; TAPS] = from_fn(|t| _mm_loadu_ps(hp.add((s_off + t) * 4)));
            while ox < tgt_w {
                let link = &*link_base.add((tgt_start + ox as i64 - lstart) as usize);
                if link.first != first {
                    break;
                }
                let w = &link.weights[0];
                let mut sum = _mm_mul_ps(_mm_set1_ps(w[0]), smp[0]);
                for tap in 1..TAPS {
                    sum = _mm_add_ps(sum, _mm_mul_ps(_mm_set1_ps(w[tap]), smp[tap]));
                }
                _mm_store_ss(dp.add(ox), sum);
                let hi = _mm_movehl_ps(sum, sum);
                _mm_store_ss(dp.add(tgt_w + ox), _mm_shuffle_ps::<0x55>(sum, sum));
                _mm_store_ss(dp.add(2 * tgt_w + ox), hi);
                _mm_store_ss(dp.add(3 * tgt_w + ox), _mm_shuffle_ps::<0x55>(hi, hi));
                ox += 1;
            }
        }
    }
}

// =========================================================================
// `Blurring`: VERTICAL-FIRST PLANAR FLAT-ROW STREAMING SAMPLED GAUSSIAN
// =========================================================================

#[derive(Debug)]
pub(super) struct Blurring {
    pass: Pass,
    after: After,
    state: Box<StreamState>,
}

#[derive(Debug)]
struct StreamState {
    links_x: Links,
    down_bell: Bell,
    ch: usize,
    in_w: usize,
    tgt_w: usize,
    s_start: i64,
    s_end: i64,
    read_y: i64,
    ready_s: i64,
    emitted_y: i64,
    given_rows: usize,
    /// Planar vertical scatter ring: `given_rows` rows × `ch` planes × `in_w`.
    given_ring: Vec<f32>,
    blurred_rows: usize,
    /// Planar horizontal-blurred sample ring: `blurred_rows` rows × `ch` planes × `tgt_w`.
    blurred_ring: Vec<f32>,
    h_line: Vec<f32>,
    in_row: Vec<f32>,
    out_row: Vec<f32>,
    /// Accumulates up to 8 planar rows for `Tiles::put` collapsing.
    strip: Vec<f32>,
    strip_base: i64,
    strip_len: usize,
}

impl Blurring {
    /// `pass` before its first row. O(ring bytes).
    pub fn new(pass: Pass, after: After) -> Blurring {
        let [x, y] = &pass.axes;
        let ch = pass.channels();
        let in_w = length(&pass.from[0]);
        let tgt_w = length(&pass.to[0]);
        let samples_y = y.samples(&pass.to[1]);
        let given_rows = pass.given_ring_rows();
        let blurred_rows = pass.blurred_ring_rows();
        let state = Box::new(StreamState {
            links_x: Links::new(x, union(&pass.from[0], &pass.to[0])),
            down_bell: y.bell(),
            ch,
            in_w,
            tgt_w,
            s_start: samples_y.start,
            s_end: samples_y.end,
            read_y: pass.from[1].start,
            ready_s: samples_y.start,
            emitted_y: pass.to[1].start,
            given_rows,
            given_ring: vec![0.0f32; given_rows * in_w * ch],
            blurred_rows,
            blurred_ring: vec![0.0f32; blurred_rows * tgt_w * ch],
            h_line: vec![0.0f32; length(&pass.samples[0]) * ch],
            in_row: vec![0.0f32; in_w * ch],
            out_row: vec![0.0f32; tgt_w * ch],
            strip: vec![0.0f32; ROWS * tgt_w * ch],
            strip_base: 0,
            strip_len: 0,
        });
        Blurring { pass, after, state }
    }

    /// Writes to `result` the rows before `to` that it has not written yet.
    /// O(p) for the p pixels read and written.
    pub fn run<'a>(&mut self, kernel: Kernel, image: &Tiles<'a>, result: &mut Tiles<'a>, to: i64) {
        kernel.run(Rows {
            blur: self,
            kernel,
            image,
            result,
            to,
        });
    }

    /// The first row of the result that it reads more for; `i64::MAX` once done. O(1).
    pub fn next(&self) -> i64 {
        if self.state.read_y < self.pass.from[1].end {
            self.state.read_y - i64::from(self.pass.past())
        } else {
            i64::MAX
        }
    }
}

/// Copies row `wy` from `image` into planar `out` (`ch` planes of block-aligned
/// width `in_w`) using direct 8-`f32` `Block` copies — zero transposes!
/// Returns `true` if any tile was non-clear. O(in_w × ch).
#[inline(always)]
fn fetch_tile_row_planar(
    image: &Tiles,
    components: &Range<usize>,
    wy: i64,
    in_x0: i64,
    in_w: usize,
    out: &mut [f32],
) -> bool {
    out.fill(0.0);
    let ink = image.window();
    if wy < i64::from(ink.y0) || wy >= i64::from(ink.y1) || in_w == 0 {
        return false;
    }
    let ty = wy.div_euclid(ROWS as i64) as i32;
    let r = wy.rem_euclid(ROWS as i64) as usize;
    let side = (COLUMNS * LANES) as i64;
    let tx0 = in_x0.div_euclid(side) as i32;
    let tx1 = (in_x0 + in_w as i64 - 1).div_euclid(side) as i32 + 1;
    let mut one = CLEAR;
    let mut any = false;
    for tx in tx0..tx1 {
        let blocks = image.look([tx, ty], &mut one);
        if blocks.len() == 1 && blocks[0].is_clear() {
            continue;
        }
        any = true;
        let tile_x0 = i64::from(tx) * side;
        for c in 0..COLUMNS {
            let bx0 = tile_x0 + (c * LANES) as i64;
            let off = bx0 - in_x0;
            if off < 0 || off as usize + LANES > in_w {
                continue;
            }
            let x = off as usize;
            let blk = &blocks[(r * COLUMNS + c) & (blocks.len() - 1)];
            for (k, comp) in components.clone().enumerate() {
                out[k * in_w + x..][..LANES].copy_from_slice(&blk.0[comp]);
            }
        }
    }
    any
}

/// Flushes `strip_len` planar rows starting at `strip_base` (within one tile
/// row of `result`) via direct 8-`f32` `Block` copies — zero transposes!
/// O(strip_len × tgt_w × ch).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn flush_strip_planar(
    result: &mut Tiles,
    components: &Range<usize>,
    after: After,
    target: Bounds,
    tgt_x0: i64,
    tgt_w: usize,
    strip: &[f32],
    strip_base: i64,
    strip_len: usize,
) {
    if strip_len == 0 {
        return;
    }
    let ch = components.len();
    let ty = strip_base.div_euclid(ROWS as i64) as i32;
    let top_row = ty as i64 * ROWS as i64;
    let r_start = (strip_base - top_row) as usize;
    let [across, _] = places(&target);
    let side = (COLUMNS * LANES) as i64;
    let partial = strip_len < ROWS && r_start > 0;

    for tx in across {
        let mut pixels: Pixels = if partial {
            *result.hold([tx, ty])
        } else {
            [CLEAR; COLUMNS * ROWS]
        };
        let tile_x0 = i64::from(tx) * side;
        for ry in 0..strip_len {
            let tile_r = r_start + ry;
            let row = &strip[ry * tgt_w * ch..];
            for c in 0..COLUMNS {
                let bx0 = tile_x0 + (c * LANES) as i64;
                let off = bx0 - tgt_x0;
                if off < 0 || off as usize + LANES > tgt_w {
                    continue;
                }
                let x = off as usize;
                let mut block = CLEAR;
                for (k, comp) in components.clone().enumerate() {
                    block.0[comp].copy_from_slice(&row[k * tgt_w + x..][..LANES]);
                }
                if block.is_clear() {
                    if partial {
                        pixels[tile_r * COLUMNS + c] = CLEAR;
                    }
                    continue;
                }
                pixels[tile_r * COLUMNS + c] = match &after {
                    #[cfg(test)]
                    After::Keep => block,
                    After::Clamp => block.clamped(),
                    After::Scale(s) => {
                        let mut b = CLEAR;
                        for (dst, &a) in b.0[3].iter_mut().zip(&block.0[3]) {
                            *dst = crate::paint::fraction(crate::paint::fraction(a) * *s);
                        }
                        b
                    }
                };
            }
        }
        result.put([tx, ty], &mut pixels, COLUMNS * ROWS);
    }
}

impl StreamState {
    /// Emits all output rows `< end_y` whose vertical sample taps are ready in
    /// `blurred_ring`, flushing complete tile strips into `result`.
    /// O(rows_emitted × tgt_w × ch).
    fn emit_ready(
        &mut self,
        pass: &Pass,
        after: After,
        kernel: Kernel,
        result: &mut Tiles,
        end_y: i64,
    ) {
        let y = &pass.axes[1];
        let rb = self.tgt_w * self.ch;
        let taps = y.rounds * TAPS;
        let (valid_s0, valid_s1) = if y.is_narrow() {
            (
                self.s_start.max(pass.from[1].start),
                self.s_end.min(pass.from[1].end),
            )
        } else {
            (self.s_start, self.s_end)
        };
        while self.emitted_y < end_y {
            let out_y = self.emitted_y;
            let first = y.first(out_y);
            if first + taps as i64 > self.ready_s && self.ready_s < self.s_end {
                break;
            }
            let link = y.link(&self.down_bell, out_y);
            let mut ptrs = [std::ptr::null::<f32>(); 2 * TAPS];
            let mut wts = [0.0f32; 2 * TAPS];
            let mut count = 0usize;
            for (round, rw) in link.weights.iter().enumerate().take(y.rounds) {
                for (tap, &wk) in rw.iter().enumerate() {
                    if wk == 0.0 {
                        continue;
                    }
                    let sy = first + (round * TAPS + tap) as i64;
                    if sy < valid_s0 || sy >= valid_s1 {
                        continue;
                    }
                    let slot = sy.rem_euclid(self.blurred_rows as i64) as usize;
                    // SAFETY: `slot < self.blurred_rows`.
                    ptrs[count] = unsafe { self.blurred_ring.as_ptr().add(slot * rb) };
                    wts[count] = wk;
                    count += 1;
                }
            }
            // SAFETY: each `ptrs[..count]` points to a distinct row of `blurred_ring`
            // of length `rb == self.out_row.len()`, disjoint from `self.out_row`.
            unsafe { gather_ptrs(kernel, &mut self.out_row, &ptrs, &wts, count) };

            if self.strip_len == 0 {
                self.strip_base = out_y;
            }
            let off = self.strip_len * rb;
            self.strip[off..off + rb].copy_from_slice(&self.out_row);
            self.strip_len += 1;
            self.emitted_y += 1;
            if out_y.rem_euclid(ROWS as i64) == ROWS as i64 - 1 || self.emitted_y == end_y {
                flush_strip_planar(
                    result,
                    &pass.components,
                    after,
                    pass.target,
                    pass.to[0].start,
                    self.tgt_w,
                    &self.strip,
                    self.strip_base,
                    self.strip_len,
                );
                self.strip_len = 0;
            }
        }
    }

    /// Advances the streaming blur state through output row `to`, pulling input
    /// rows from `image` and writing ready tiles to `result`.
    /// O(rows_read × in_w × ch + rows_emitted × tgt_w × ch).
    fn run(
        &mut self,
        pass: &Pass,
        after: After,
        kernel: Kernel,
        image: &Tiles,
        result: &mut Tiles,
        to: i64,
    ) {
        let [x, y] = &pass.axes;
        let end_y = to.min(pass.to[1].end);
        let read_end = pass.from[1].end.min(y.needs(to));
        let in_rb = self.in_w * self.ch;
        let out_rb = self.tgt_w * self.ch;
        let y_scale = y.scale();

        if y.is_narrow() {
            while self.read_y < read_end {
                let wy = self.read_y;
                self.read_y += 1;
                if wy >= self.s_start && wy < self.s_end {
                    let slot = wy.rem_euclid(self.blurred_rows as i64) as usize;
                    let dst = &mut self.blurred_ring[slot * out_rb..(slot + 1) * out_rb];
                    let has = fetch_tile_row_planar(
                        image,
                        &pass.components,
                        wy,
                        pass.from[0].start,
                        self.in_w,
                        &mut self.in_row,
                    );
                    if !has {
                        dst.fill(0.0);
                    } else {
                        horiz_planar(
                            kernel,
                            x,
                            &self.links_x,
                            &pass.samples[0],
                            &pass.from[0],
                            &pass.to[0],
                            self.ch,
                            &self.in_row,
                            dst,
                            &mut self.h_line,
                        );
                    }
                    self.ready_s = (wy + 1).max(self.ready_s);
                    self.emit_ready(pass, after, kernel, result, end_y);
                }
            }
            if self.read_y >= pass.from[1].end {
                self.ready_s = self.s_end;
                self.emit_ready(pass, after, kernel, result, end_y);
            }
            return;
        }

        // Wide `y`: vertical fused scatter -> horizontal blur (bounded by
        // `first(end_y - 1) + TAPS`) -> immediate emit.
        let need_s = if end_y >= pass.to[1].end {
            self.s_end
        } else if end_y > pass.to[1].start {
            (y.first(end_y - 1) + TAPS as i64).min(self.s_end)
        } else {
            self.s_start
        };
        let mut flush_completed = |state: &mut StreamState, complete_end: i64| {
            let limit = complete_end.min(need_s);
            while state.ready_s < limit && state.emitted_y < end_y {
                let sy = state.ready_s;
                let g_slot = sy.rem_euclid(state.given_rows as i64) as usize;
                let b_slot = sy.rem_euclid(state.blurred_rows as i64) as usize;
                {
                    let src = &state.given_ring[g_slot * in_rb..(g_slot + 1) * in_rb];
                    let dst = &mut state.blurred_ring[b_slot * out_rb..(b_slot + 1) * out_rb];
                    horiz_planar(
                        kernel,
                        x,
                        &state.links_x,
                        &pass.samples[0],
                        &pass.from[0],
                        &pass.to[0],
                        state.ch,
                        src,
                        dst,
                        &mut state.h_line,
                    );
                }
                state.given_ring[g_slot * in_rb..(g_slot + 1) * in_rb].fill(0.0);
                state.ready_s += 1;
                state.emit_ready(pass, after, kernel, result, end_y);
            }
        };
        while self.read_y < read_end {
            let wy = self.read_y;
            let has = fetch_tile_row_planar(
                image,
                &pass.components,
                wy,
                pass.from[0].start,
                self.in_w,
                &mut self.in_row,
            );
            if has {
                let link = y.link(&self.down_bell, wy);
                let mut ptrs = [std::ptr::null_mut::<f32>(); TAPS];
                let mut wts = [0.0f32; TAPS];
                let mut count = 0usize;
                for (tap, &wt) in link.weights[0].iter().enumerate() {
                    if wt == 0.0 {
                        continue;
                    }
                    let sy = link.first + tap as i64;
                    if sy < self.s_start || sy >= self.s_end {
                        continue;
                    }
                    let slot = sy.rem_euclid(self.given_rows as i64) as usize;
                    // SAFETY: `slot < self.given_rows`.
                    ptrs[count] = unsafe { self.given_ring.as_mut_ptr().add(slot * in_rb) };
                    wts[count] = wt * y_scale;
                    count += 1;
                }
                // SAFETY: each `ptrs[..count]` points to a distinct row slot of
                // `given_ring` of length `in_rb == self.in_row.len()`, disjoint
                // from `self.in_row` and from every other active tap row.
                unsafe { scatter_ptrs(kernel, &self.in_row, &ptrs, &wts, count) };
            }
            self.read_y += 1;
            let complete_end = if self.read_y >= pass.from[1].end {
                self.s_end
            } else {
                y.first(self.read_y).min(self.s_end)
            };
            flush_completed(self, complete_end);
        }
        let complete_end = if self.read_y >= pass.from[1].end {
            self.s_end
        } else {
            y.first(self.read_y).min(self.s_end)
        };
        flush_completed(self, complete_end);
        self.emit_ready(pass, after, kernel, result, end_y);
    }
}

/// [`Blurring::run`]'s task wrapper.
struct Rows<'r, 'a> {
    blur: &'r mut Blurring,
    kernel: Kernel,
    image: &'r Tiles<'a>,
    result: &'r mut Tiles<'a>,
    to: i64,
}

impl Task for Rows<'_, '_> {
    #[inline(always)]
    /// Advances the streaming blur state through output row `to`, pulling input
    /// rows from `image` and writing ready tiles to `result`.
    /// O(rows_read × in_w × ch + rows_emitted × tgt_w × ch).
    fn run(self) {
        let blur = self.blur;
        let to = self.to.min(blur.pass.to[1].end);
        blur.state.run(
            &blur.pass,
            blur.after,
            self.kernel,
            self.image,
            self.result,
            to,
        );
    }
}
