//! Single-pass zero-mask stack-band painting for tiny flat scenes (`<= 32 × 32`).
//!
//! Bypasses `Tiles` and `Coverage` entirely for small direct-fill scenes
//! (solid and gradient fills without groups, filters, or images), holding the
//! whole picture in a 16 KiB L1d-resident stack buffer tracked by a per-row
//! dirty bitmask so untouched background blocks are never zeroed, loaded, or
//! encoded.

use std::mem::MaybeUninit;
use std::ops::Range;

use super::Bounds;
use super::gradient::{FastNested, FastPaint, MAX_FAST_STOPS, Shader};
use super::pixels::{Block, Cover, Form, LANES, encode_block, lanes, weights};
use super::plan::{Scene, Step};
use crate::raster::edges::{Drawer, Shape};
use crate::raster::{FillRule, Raster};
#[cfg(target_arch = "x86_64")]
use crate::simd::Level;
use crate::simd::{Kernel, Task};

/// Maximum side for the single-band zero-`Tiles` stack canvas (`32 × 32`).
pub(super) const SMALL_MAX: usize = 32;

/// Maximum 8-pixel blocks per row (`32 / 8 = 4`).
const SMALL_BLOCKS: usize = SMALL_MAX / LANES;

/// Total `Block`s in the stack canvas (`32 × 4 = 128`, 16 KiB).
const SMALL_STORAGE: usize = SMALL_MAX * SMALL_BLOCKS;

/// `ONE` in `edges`: 1.024 units per full pixel winding.
const EDGE_ONE: i32 = 1024;

/// `SURE * ONE` in `edges`: maximum safe 16-bit winding magnitude.
const EDGE_SURE_MAX: u16 = 8 * EDGE_ONE as u16;

// =========================================================================
// SCENE ENTRY POINT (`<= 32 × 32`, direct fills only)
// =========================================================================

/// Whether `scene` is a tiny flat direct-fill scene that fits in one
/// L1d-resident stack band without `Tiles`. O(1).
#[inline(always)]
pub(super) fn can_draw(scene: &Scene) -> bool {
    scene.direct
        && !scene.window.is_empty()
        && scene.window.width() <= SMALL_MAX
        && scene.window.height() <= SMALL_MAX
}

/// Draws a tiny (`<= 32 × 32`) direct-fill `scene` in a single stack band into
/// `rows` in `form`, with zero heap allocations. O(s + covered pixels × layers)
/// for s steps.
pub(super) fn draw_scene<'r>(
    scene: &Scene,
    drawer: &mut Drawer,
    form: Form,
    fresh_zero: bool,
    rows: &mut impl Iterator<Item = &'r mut [u8]>,
) {
    let window = scene.window;
    let width = window.width();
    let height = window.height();
    let row_blocks = width.div_ceil(LANES);
    let kernel = Kernel::chosen();

    let mut canvas = SmallCanvas::new(row_blocks);

    for step in &scene.steps {
        let Step::Fill {
            region,
            shape,
            shader,
        } = step
        else {
            continue;
        };
        let hit = region.intersect(&window);
        if hit.is_empty() {
            continue;
        }
        let paint = match shader {
            Shader::Solid(color) => FastPaint::Solid {
                color: *color,
                opaque: color[3] == 1.0,
            },
            Shader::Gradient(gradient) => gradient.fast_paint(hit),
            Shader::Image(_) => continue,
        };
        match shape {
            None => small_fill_rect(kernel, &mut canvas, window, hit, &paint),
            Some(shape) => {
                small_fill_shape(kernel, drawer, &mut canvas, window, hit, shape, &paint)
            }
        }
    }

    encode_small(kernel, &canvas, width, height, form, fresh_zero, rows);
}

// =========================================================================
// L1d STACK CANVAS (`<= 32 × 32`, 16 KiB, dirty bitmask per row)
// =========================================================================

/// L1d-resident stack buffer for up to `32 × 32` `f32` RGBA pixels (`16 KiB`).
pub(super) struct SmallCanvas {
    blocks: [MaybeUninit<Block>; SMALL_STORAGE],
    dirty: [u8; SMALL_MAX],
    row_blocks: usize,
}

impl SmallCanvas {
    /// Creates an uninitialised stack canvas with all dirty masks clear. O(1).
    #[inline(always)]
    pub(super) fn new(row_blocks: usize) -> Self {
        debug_assert!(row_blocks <= SMALL_BLOCKS);
        SmallCanvas {
            blocks: [const { MaybeUninit::uninit() }; SMALL_STORAGE],
            dirty: [0; SMALL_MAX],
            row_blocks,
        }
    }

    #[inline(always)]
    unsafe fn get_unchecked(&self, r: usize, b: usize) -> &Block {
        // SAFETY: caller guarantees dirty bit `(r, b)` is set.
        unsafe {
            self.blocks
                .get_unchecked(r * self.row_blocks + b)
                .assume_init_ref()
        }
    }

    #[inline(always)]
    unsafe fn get_mut_unchecked(&mut self, r: usize, b: usize) -> &mut Block {
        // SAFETY: caller guarantees dirty bit `(r, b)` is set.
        unsafe {
            self.blocks
                .get_unchecked_mut(r * self.row_blocks + b)
                .assume_init_mut()
        }
    }

    #[inline(always)]
    fn write_block(&mut self, r: usize, b: usize, block: Block) {
        self.blocks[r * self.row_blocks + b].write(block);
        self.dirty[r] |= 1u8 << b;
    }

    /// Fills `hit` (optionally clipped to `shape`) with `paint` directly in
    /// registers/L1d without a `Coverage` heap buffer. O(w × h).
    #[inline(always)]
    pub(super) fn fill(
        &mut self,
        drawer: &mut Drawer,
        window: Bounds,
        hit: Bounds,
        shape: Option<&Shape>,
        paint: &FastPaint<'_>,
    ) {
        let kernel = Kernel::chosen();
        match shape {
            None => small_fill_rect(kernel, self, window, hit, paint),
            Some(shape) => small_fill_shape(kernel, drawer, self, window, hit, shape, paint),
        }
    }

    /// Encodes `width × height` rows into `rows` in `form`. O(w × h).
    pub(super) fn encode<'r>(
        &self,
        width: usize,
        height: usize,
        form: Form,
        fresh_zero: bool,
        rows: &mut impl Iterator<Item = &'r mut [u8]>,
    ) {
        encode_small(
            Kernel::chosen(),
            self,
            width,
            height,
            form,
            fresh_zero,
            rows,
        );
    }

    /// Encodes a sub-rectangle `sub` inside `window` into `rows` in `form`
    /// using SIMD 8-pixel block encoding. O(sub.w × sub.h).
    pub(super) fn encode_sub<'r>(
        &self,
        window: Bounds,
        sub: Bounds,
        form: Form,
        fresh_zero: bool,
        rows: &mut impl Iterator<Item = &'r mut [u8]>,
    ) {
        if sub == window {
            self.encode(window.width(), window.height(), form, fresh_zero, rows);
            return;
        }
        Kernel::chosen().run(EncodeSub {
            canvas: self,
            x_skip: (sub.x0 - window.x0) as usize,
            y_skip: (sub.y0 - window.y0) as usize,
            width: sub.width(),
            height: sub.height(),
            form,
            fresh_zero,
            rows,
        });
    }

    /// Copies this small canvas into a `Tiles<'static>` over `window`,
    /// preserving all drawn pixels. O(w × h).
    pub(super) fn write_tiles(&self, window: Bounds, tiles: &mut super::tiles::Tiles<'static>) {
        tiles.reset(window);
        let width = window.width();
        let height = window.height();
        for r in 0..height {
            let dirty = self.dirty[r];
            if dirty == 0 {
                continue;
            }
            let py = window.y0 + r as i32;
            for b in 0..self.row_blocks {
                if (dirty & (1u8 << b)) == 0 {
                    continue;
                }
                // SAFETY: `dirty & (1 << b) != 0` guarantees initialised block.
                let blk = unsafe { self.get_unchecked(r, b) };
                let x_base = b * LANES;
                let lanes_in = (width - x_base).min(LANES);
                for lane in 0..lanes_in {
                    let px = blk.get(lane);
                    if px != [0.0; 4] {
                        tiles.set_pixel(window.x0 + (x_base + lane) as i32, py, px);
                    }
                }
            }
        }
    }
}

// =========================================================================
// DISPATCH: RECTANGLE & SHAPE FILLS
// =========================================================================

/// Fills an axis-aligned rectangle `hit` inside `window` onto `canvas`.
/// O(p) for the rectangle's p pixels.
fn small_fill_rect(
    kernel: Kernel,
    canvas: &mut SmallCanvas,
    window: Bounds,
    hit: Bounds,
    paint: &FastPaint<'_>,
) {
    let rel_x0 = (hit.x0 - window.x0) as usize;
    let rel_x1 = (hit.x1 - window.x0) as usize;
    let b0 = rel_x0 / LANES;
    let b1 = rel_x1.div_ceil(LANES);
    let mut row_cov = [0u8; SMALL_MAX + 16];
    row_cov[rel_x0..rel_x1].fill(255);
    let r0 = (hit.y0 - window.y0) as usize;
    let r1 = (hit.y1 - window.y0) as usize;
    #[cfg(target_arch = "x86_64")]
    if kernel.level() == Level::Avx2 {
        // SAFETY: `kernel.level() == Level::Avx2` proves AVX2 support.
        unsafe {
            small_shade_rows_avx2(canvas, window, r0..r1, b0..b1, &row_cov, paint);
        }
        return;
    }
    let _ = kernel;
    for r in r0..r1 {
        let y = f64::from(window.y0 + r as i32) + 0.5;
        small_shade_row_scalar(canvas, r, window.x0, y, b0..b1, &row_cov, paint);
    }
}

/// Fills `shape` clipped to `hit` inside `window` onto `canvas` in a single
/// pass without a separate coverage buffer when unmarked. O(p + shape) for p
/// covered pixels.
fn small_fill_shape(
    kernel: Kernel,
    drawer: &mut Drawer,
    canvas: &mut SmallCanvas,
    window: Bounds,
    hit: Bounds,
    shape: &Shape,
    paint: &FastPaint<'_>,
) {
    let sb = shape.bounds();
    let view = [
        hit.x0.max(sb[0]),
        hit.y0.max(sb[1]),
        hit.x1.min(sb[2]),
        hit.y1.min(sb[3]),
    ];
    if view[0] >= view[2] || view[1] >= view[3] {
        return;
    }
    let view_w = (view[2] - view[0]) as usize;
    let view_h = (view[3] - view[1]) as usize;
    let rel_x0 = (view[0] - window.x0) as usize;
    let rel_x1 = rel_x0 + view_w;
    let b0 = rel_x0 / LANES;
    let b1 = rel_x1.div_ceil(LANES);
    let r0 = (view[1] - window.y0) as usize;

    if !shape.is_unmarked(view) {
        let mut mask = [0u8; SMALL_MAX * SMALL_MAX];
        let raster = Raster {
            x: view[0],
            y: view[1],
            width: view_w as u32,
            height: view_h as u32,
        };
        drawer.fill(kernel, shape, &raster, &mut mask[..view_w * view_h], view_w);
        let mut row_cov = [0u8; SMALL_MAX + 16];
        #[cfg(target_arch = "x86_64")]
        if kernel.level() == Level::Avx2 {
            // SAFETY: `kernel.level() == Level::Avx2` proves AVX2 support.
            unsafe {
                small_blend_mask_avx2(
                    canvas,
                    window.x0,
                    view[1],
                    r0,
                    view_w,
                    view_h,
                    rel_x0,
                    b0..b1,
                    &mask[..view_w * view_h],
                    &mut row_cov,
                    paint,
                );
            }
            return;
        }
        for r in 0..view_h {
            row_cov[rel_x0..rel_x1].copy_from_slice(&mask[r * view_w..(r + 1) * view_w]);
            let y = f64::from(view[1] + r as i32) + 0.5;
            small_shade_row_scalar(canvas, r0 + r, window.x0, y, b0..b1, &row_cov, paint);
        }
        return;
    }

    let even_odd = shape.rule() == FillRule::EvenOdd;
    let mut overflow_rows = 0u32;

    drawer.with_clean_deltas(kernel, shape, view, |chunks, sure| {
        if !sure {
            chunks.as_flattened_mut().fill(0);
            overflow_rows = u32::MAX;
            return;
        }
        let deltas = chunks.as_flattened_mut();
        #[cfg(target_arch = "x86_64")]
        if kernel.level() == Level::Avx2 {
            // SAFETY: `kernel.level() == Level::Avx2` proves AVX2 support.
            overflow_rows = unsafe {
                small_resolve_and_blend_avx2(
                    canvas,
                    window.x0,
                    view,
                    r0,
                    rel_x0,
                    b0..b1,
                    deltas,
                    paint,
                    even_odd,
                )
            };
            return;
        }
        let mut row_cov = [0u8; SMALL_MAX + 16];
        let mut carry = 0i16;
        for r in 0..view_h {
            let row_d = &mut deltas[r * view_w..(r + 1) * view_w];
            let (any, ovf) =
                resolve_clear_row_scalar(row_d, &mut row_cov[rel_x0..rel_x1], &mut carry, even_odd);
            if ovf {
                overflow_rows |= 1u32 << r;
                continue;
            }
            if !any {
                continue;
            }
            let y = f64::from(view[1] + r as i32) + 0.5;
            small_shade_row_scalar(canvas, r0 + r, window.x0, y, b0..b1, &row_cov, paint);
        }
    });

    if overflow_rows != 0 {
        let mut mask = [0u8; SMALL_MAX];
        let mut row_cov = [0u8; SMALL_MAX + 16];
        for r in 0..view_h {
            if (overflow_rows & (1u32 << r)) == 0 {
                continue;
            }
            let row_raster = Raster {
                x: view[0],
                y: view[1] + r as i32,
                width: view_w as u32,
                height: 1,
            };
            drawer.fill(kernel, shape, &row_raster, &mut mask[..view_w], view_w);
            row_cov[rel_x0..rel_x1].copy_from_slice(&mask[..view_w]);
            let y = f64::from(view[1] + r as i32) + 0.5;
            #[cfg(target_arch = "x86_64")]
            if kernel.level() == Level::Avx2 {
                // SAFETY: `kernel.level() == Level::Avx2` proves AVX2 support.
                unsafe {
                    small_shade_row_avx2(canvas, r0 + r, window.x0, y, b0..b1, &row_cov, paint);
                }
                continue;
            }
            small_shade_row_scalar(canvas, r0 + r, window.x0, y, b0..b1, &row_cov, paint);
        }
    }
}

// =========================================================================
// PORTABLE SCALAR / NEON / SSE4.2 HELPERS
// =========================================================================

/// Resolves and clears one row of `deltas` into `out` in scalar, carrying
/// winding sum across rows. O(w).
#[inline(always)]
fn resolve_clear_row_scalar(
    deltas: &mut [i16],
    out: &mut [u8],
    carry: &mut i16,
    even_odd: bool,
) -> (bool, bool) {
    let mut sum = *carry;
    let mut any = 0u8;
    let mut max_abs = 0u16;
    for (d, o) in deltas.iter_mut().zip(out.iter_mut()) {
        let delta = *d;
        *d = 0;
        sum = sum.wrapping_add(delta);
        let mag = if even_odd {
            let part = i32::from(sum) & (2 * EDGE_ONE - 1);
            part.min(2 * EDGE_ONE - part)
        } else {
            let abs = sum.unsigned_abs();
            max_abs = max_abs.max(abs);
            i32::from(abs).min(EDGE_ONE)
        };
        let cov = ((mag * 255 + EDGE_ONE / 2) >> 10) as u8;
        *o = cov;
        any |= cov;
    }
    *carry = sum;
    (any != 0, !even_odd && max_abs > EDGE_SURE_MAX)
}

/// Evaluates `count` piecewise-linear gradient stops over eight lanes. O(count).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn eval_stops_n_scalar(
    t: [f32; LANES],
    count: usize,
    from: &[f32; MAX_FAST_STOPS],
    scale: &[f32; MAX_FAST_STOPS],
    c0: &[[f32; 4]; MAX_FAST_STOPS],
    dc: &[[f32; 4]; MAX_FAST_STOPS],
    first: [f32; 4],
    straight: bool,
) -> Block {
    let mut r = [first[0]; LANES];
    let mut g = [first[1]; LANES];
    let mut b = [first[2]; LANES];
    let mut a = [first[3]; LANES];
    for s in 0..count {
        let o0 = from[s];
        let sc = scale[s];
        let base = c0[s];
        let diff = dc[s];
        for i in 0..LANES {
            if t[i] >= o0 {
                let f = ((t[i] - o0) * sc).clamp(0.0, 1.0);
                r[i] = base[0] + diff[0] * f;
                g[i] = base[1] + diff[1] * f;
                b[i] = base[2] + diff[2] * f;
                a[i] = base[3] + diff[3] * f;
            }
        }
    }
    if straight {
        for i in 0..LANES {
            let al = a[i];
            r[i] *= al;
            g[i] *= al;
            b[i] *= al;
        }
    }
    Block([r, g, b, a])
}

/// Evaluates radial gradient parameter `t` across eight lanes at `(left_x, y)`.
/// O(1).
#[inline(always)]
fn eval_radial_t_scalar(radial: &FastNested, left_x: f32, y: f32) -> [f32; LANES] {
    const CENTERS: [f32; LANES] = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5];
    let cx = radial.center[0] + radial.center[1] * y;
    let middle = radial.middle[0] + radial.middle[1] * y;
    let dy = y - radial.least[2];
    let least = radial.least[0] + radial.least[1] * (dy * dy);
    let left_u = left_x - cx;
    lanes(|i| {
        let u = left_u + CENTERS[i];
        let root = (radial.square * (u * u) + least).sqrt();
        middle + radial.slope * u + radial.factor * root
    })
}

/// Shades one 8-pixel block from `paint` at `(left_x, y)`. O(s) for s fast
/// stops or O(log s) for general ramps.
#[inline(always)]
fn shade_block_scalar(paint: &FastPaint<'_>, left_x: i32, y: f64) -> (Block, bool) {
    const CENTERS: [f32; LANES] = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5];
    match *paint {
        FastPaint::Solid { color, opaque } => (Block::splat(color), opaque),
        FastPaint::Linear2 {
            a,
            b,
            c,
            c0,
            dc,
            straight,
            opaque,
        } => {
            let base = a * left_x as f32 + b * y as f32 + c;
            let f = lanes(|i| (base + a * CENTERS[i]).clamp(0.0, 1.0));
            let mut blk = Block::of(|ch| lanes(|i| c0[ch] + dc[ch] * f[i]));
            if straight {
                let al = blk.0[3];
                for ch in &mut blk.0[..3] {
                    *ch = lanes(|i| ch[i] * al[i]);
                }
            }
            (blk, opaque)
        }
        FastPaint::LinearN {
            a,
            b,
            c,
            count,
            from,
            scale,
            c0,
            dc,
            first,
            straight,
            opaque,
        } => {
            let base = a * left_x as f32 + b * y as f32 + c;
            let t = lanes(|i| base + a * CENTERS[i]);
            (
                eval_stops_n_scalar(t, count, &from, &scale, &c0, &dc, first, straight),
                opaque,
            )
        }
        FastPaint::Radial2 {
            radial,
            from,
            scale,
            c0,
            dc,
            straight,
            opaque,
        } => {
            let t = eval_radial_t_scalar(&radial, left_x as f32, y as f32);
            let f = lanes(|i| ((t[i] - from) * scale).clamp(0.0, 1.0));
            let mut blk = Block::of(|ch| lanes(|i| c0[ch] + dc[ch] * f[i]));
            if straight {
                let al = blk.0[3];
                for ch in &mut blk.0[..3] {
                    *ch = lanes(|i| ch[i] * al[i]);
                }
            }
            (blk, opaque)
        }
        FastPaint::RadialN {
            radial,
            count,
            from,
            scale,
            c0,
            dc,
            first,
            straight,
            opaque,
        } => {
            let t = eval_radial_t_scalar(&radial, left_x as f32, y as f32);
            (
                eval_stops_n_scalar(t, count, &from, &scale, &c0, &dc, first, straight),
                opaque,
            )
        }
        FastPaint::General(g) => (g.shade_block_at(f64::from(left_x), y), g.is_opaque()),
    }
}

/// Shades and blends one row of `blocks` into `canvas` using portable scalar
/// code. O(b) for b blocks.
fn small_shade_row_scalar(
    canvas: &mut SmallCanvas,
    cr: usize,
    win_x0: i32,
    y: f64,
    blocks: Range<usize>,
    row_cov: &[u8; SMALL_MAX + 16],
    paint: &FastPaint<'_>,
) {
    for b in blocks {
        let cov: Cover = row_cov[b * LANES..(b + 1) * LANES]
            .try_into()
            .expect("8 bytes");
        let bits = u64::from_ne_bytes(cov);
        if bits == 0 {
            continue;
        }
        let (src, opaque) = shade_block_scalar(paint, win_x0 + (b * LANES) as i32, y);
        let bit = 1u8 << b;
        if (canvas.dirty[cr] & bit) == 0 {
            if bits == u64::MAX {
                canvas.write_block(cr, b, src);
            } else {
                let w = weights(&cov);
                canvas.write_block(cr, b, Block::of(|c| lanes(|i| src.0[c][i] * w[i])));
            }
        } else if bits == u64::MAX && opaque {
            canvas.write_block(cr, b, src);
        } else {
            // SAFETY: dirty bit `(cr, b)` is set.
            let dst = unsafe { canvas.get_mut_unchecked(cr, b) };
            dst.cover(&src, &cov);
        }
    }
}

// =========================================================================
// AVX2 SMALL-CANVAS PATH (`x86_64`, bit-exact with scalar/SSE4.2)
// =========================================================================

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// 16-lane `i16` Hillis-Steele inclusive prefix sum in AVX2, updating `carry`.
/// O(1).
///
/// # Safety
///
/// Caller guarantees AVX2 support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn prefix16_avx2(d: __m256i, carry: &mut __m256i, splat_last: __m256i) -> __m256i {
    let mut s = _mm256_add_epi16(d, _mm256_slli_si256::<2>(d));
    s = _mm256_add_epi16(s, _mm256_slli_si256::<4>(s));
    s = _mm256_add_epi16(s, _mm256_slli_si256::<8>(s));
    let lo_hi = _mm256_permute2x128_si256::<0x08>(s, _mm256_setzero_si256());
    let lo_last = _mm256_shuffle_epi8(lo_hi, splat_last);
    s = _mm256_add_epi16(s, lo_last);
    s = _mm256_add_epi16(s, *carry);
    let hi = _mm256_permute2x128_si256::<0x11>(s, s);
    *carry = _mm256_shuffle_epi8(hi, splat_last);
    s
}

/// Converts 32 `i16` prefix sums into 32 `u8` coverage values in AVX2. O(1).
///
/// # Safety
///
/// Caller guarantees AVX2 support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn shade32_avx2(
    s0: __m256i,
    s1: __m256i,
    v_max: &mut __m256i,
    v_one: __m256i,
    v_two: __m256i,
    v_eo_mask: __m256i,
    v_scale: __m256i,
    even_odd: bool,
) -> __m256i {
    let (m0, m1) = if even_odd {
        let p0 = _mm256_and_si256(s0, v_eo_mask);
        let p1 = _mm256_and_si256(s1, v_eo_mask);
        (
            _mm256_min_epi16(p0, _mm256_sub_epi16(v_two, p0)),
            _mm256_min_epi16(p1, _mm256_sub_epi16(v_two, p1)),
        )
    } else {
        let a0 = _mm256_abs_epi16(s0);
        let a1 = _mm256_abs_epi16(s1);
        *v_max = _mm256_max_epu16(*v_max, _mm256_max_epu16(a0, a1));
        (_mm256_min_epu16(a0, v_one), _mm256_min_epu16(a1, v_one))
    };
    let c0 = _mm256_mulhrs_epi16(m0, v_scale);
    let c1 = _mm256_mulhrs_epi16(m1, v_scale);
    let packed = _mm256_packus_epi16(c0, c1);
    _mm256_permute4x64_epi64::<0b11_01_10_00>(packed)
}

/// Resolves and clears one row of `deltas` into `out` in AVX2 with 32-pixel
/// zero-delta fast skipping, carrying winding sum across rows. O(w).
///
/// # Safety
///
/// Caller guarantees AVX2 support and `deltas.len() == out.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn resolve_clear_row_avx2(
    deltas: &mut [i16],
    out: &mut [u8],
    carry: &mut i16,
    even_odd: bool,
) -> (bool, bool) {
    let w = deltas.len();
    let dptr = deltas.as_mut_ptr();
    let optr = out.as_mut_ptr();
    let zero = _mm256_setzero_si256();
    let v_one = _mm256_set1_epi16(EDGE_ONE as i16);
    let v_two = _mm256_set1_epi16((2 * EDGE_ONE) as i16);
    let v_eo_mask = _mm256_set1_epi16((2 * EDGE_ONE - 1) as i16);
    let v_scale = _mm256_set1_epi16((255 * 32) as i16);
    let splat_last = _mm256_setr_epi8(
        14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14,
        15, 14, 15, 14, 15, 14, 15, 14, 15,
    );

    let mut v_carry = _mm256_set1_epi16(*carry);
    let init_mag = if even_odd {
        let part = i32::from(*carry) & (2 * EDGE_ONE - 1);
        part.min(2 * EDGE_ONE - part)
    } else {
        i32::from(carry.unsigned_abs()).min(EDGE_ONE)
    };
    let init_light = ((init_mag * 255 + EDGE_ONE / 2) >> 10) as u8;
    let mut v_light = _mm256_set1_epi8(init_light as i8);
    let mut v_max = if even_odd {
        zero
    } else {
        _mm256_set1_epi16(carry.unsigned_abs() as i16)
    };
    let mut v_any = zero;

    let mut c = 0usize;
    while c + 32 <= w {
        // SAFETY: `c + 32 <= w` bounds loads/stores on `dptr` and `optr`.
        unsafe {
            let p0 = dptr.add(c).cast::<__m256i>();
            let p1 = dptr.add(c + 16).cast::<__m256i>();
            let d0 = _mm256_loadu_si256(p0);
            let d1 = _mm256_loadu_si256(p1);
            let all = _mm256_or_si256(d0, d1);
            if _mm256_testz_si256(all, all) != 0 {
                _mm256_storeu_si256(optr.add(c).cast(), v_light);
                v_any = _mm256_or_si256(v_any, v_light);
                c += 32;
                continue;
            }
            _mm256_storeu_si256(p0, zero);
            _mm256_storeu_si256(p1, zero);
            let s0 = prefix16_avx2(d0, &mut v_carry, splat_last);
            let s1 = prefix16_avx2(d1, &mut v_carry, splat_last);
            let packed = shade32_avx2(
                s0, s1, &mut v_max, v_one, v_two, v_eo_mask, v_scale, even_odd,
            );
            _mm256_storeu_si256(optr.add(c).cast(), packed);
            v_any = _mm256_or_si256(v_any, packed);
            let hi = _mm256_permute2x128_si256::<0x11>(packed, packed);
            v_light = _mm256_shuffle_epi8(hi, _mm256_set1_epi8(15));
        }
        c += 32;
    }
    if c + 16 <= w {
        // SAFETY: `c + 16 <= w` bounds load/store.
        unsafe {
            let p0 = dptr.add(c).cast::<__m256i>();
            let d0 = _mm256_loadu_si256(p0);
            if _mm256_testz_si256(d0, d0) != 0 {
                let l128 = _mm256_castsi256_si128(v_light);
                _mm_storeu_si128(optr.add(c).cast(), l128);
                v_any = _mm256_or_si256(v_any, v_light);
            } else {
                _mm256_storeu_si256(p0, zero);
                let s0 = prefix16_avx2(d0, &mut v_carry, splat_last);
                let mag = if even_odd {
                    let part = _mm256_and_si256(s0, v_eo_mask);
                    _mm256_min_epi16(part, _mm256_sub_epi16(v_two, part))
                } else {
                    let abs = _mm256_abs_epi16(s0);
                    v_max = _mm256_max_epu16(v_max, abs);
                    _mm256_min_epu16(abs, v_one)
                };
                let u16_cov = _mm256_mulhrs_epi16(mag, v_scale);
                let packed = _mm256_packus_epi16(u16_cov, u16_cov);
                let fixed = _mm256_permute4x64_epi64::<0b11_01_10_00>(packed);
                let px = _mm256_castsi256_si128(fixed);
                _mm_storeu_si128(optr.add(c).cast(), px);
                v_any = _mm256_or_si256(v_any, _mm256_zextsi128_si256(px));
            }
        }
        c += 16;
    }

    let mut sum = _mm_extract_epi16::<0>(_mm256_castsi256_si128(v_carry)) as i16;
    let mut tail_max = 0u16;
    let mut tail_any = 0u8;
    while c < w {
        // SAFETY: `c < w`.
        let d = unsafe {
            let p = dptr.add(c);
            let v = *p;
            *p = 0;
            v
        };
        sum = sum.wrapping_add(d);
        let mag = if even_odd {
            let part = i32::from(sum) & (2 * EDGE_ONE - 1);
            part.min(2 * EDGE_ONE - part)
        } else {
            let abs = sum.unsigned_abs();
            tail_max = tail_max.max(abs);
            i32::from(abs).min(EDGE_ONE)
        };
        let cov = ((mag * 255 + EDGE_ONE / 2) >> 10) as u8;
        // SAFETY: `c < w`.
        unsafe { *optr.add(c) = cov };
        tail_any |= cov;
        c += 1;
    }
    *carry = sum;

    let any = tail_any != 0 || _mm256_testz_si256(v_any, v_any) == 0;
    let overflow = if even_odd {
        false
    } else {
        let lo = _mm256_castsi256_si128(v_max);
        let hi = _mm256_extracti128_si256::<1>(v_max);
        let inv = _mm_xor_si128(_mm_max_epu16(lo, hi), _mm_set1_epi16(-1));
        let row_max = (!_mm_cvtsi128_si32(_mm_minpos_epu16(inv)) as u16).max(tail_max);
        row_max > EDGE_SURE_MAX
    };
    (any, overflow)
}

/// Blends one 8-pixel source `[sr, sg, sb, sa]` into an aligned `Block` pointer
/// with `bits` (8 coverage bytes packed in a `u64`). O(1).
///
/// # Safety
///
/// Caller guarantees AVX2 support, `dst_ptr` points to a 32-byte aligned
/// `Block`, and if `!is_clear` the block is already initialised.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn blend_block_avx2(
    dst_ptr: *mut f32,
    [sr, sg, sb, sa]: [__m256; 4],
    bits: u64,
    is_clear: bool,
    opaque: bool,
    v_one: __m256,
    v_255: __m256,
) {
    if is_clear {
        if bits == u64::MAX {
            // SAFETY: caller guarantees `dst_ptr` is a 32-byte aligned `Block`.
            unsafe {
                _mm256_store_ps(dst_ptr, sr);
                _mm256_store_ps(dst_ptr.add(8), sg);
                _mm256_store_ps(dst_ptr.add(16), sb);
                _mm256_store_ps(dst_ptr.add(24), sa);
            }
        } else {
            let w = _mm256_div_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(bits as i64))),
                v_255,
            );
            // SAFETY: caller guarantees `dst_ptr` is a 32-byte aligned `Block`.
            unsafe {
                _mm256_store_ps(dst_ptr, _mm256_mul_ps(sr, w));
                _mm256_store_ps(dst_ptr.add(8), _mm256_mul_ps(sg, w));
                _mm256_store_ps(dst_ptr.add(16), _mm256_mul_ps(sb, w));
                _mm256_store_ps(dst_ptr.add(24), _mm256_mul_ps(sa, w));
            }
        }
    } else if bits == u64::MAX && opaque {
        // SAFETY: caller guarantees `dst_ptr` is a 32-byte aligned `Block`.
        unsafe {
            _mm256_store_ps(dst_ptr, sr);
            _mm256_store_ps(dst_ptr.add(8), sg);
            _mm256_store_ps(dst_ptr.add(16), sb);
            _mm256_store_ps(dst_ptr.add(24), sa);
        }
    } else if bits == u64::MAX {
        let left = _mm256_sub_ps(v_one, sa);
        // SAFETY: `!is_clear` guarantees `Block` is initialised.
        unsafe {
            let dr = _mm256_load_ps(dst_ptr);
            let dg = _mm256_load_ps(dst_ptr.add(8));
            let db = _mm256_load_ps(dst_ptr.add(16));
            let da = _mm256_load_ps(dst_ptr.add(24));
            _mm256_store_ps(dst_ptr, _mm256_add_ps(sr, _mm256_mul_ps(dr, left)));
            _mm256_store_ps(dst_ptr.add(8), _mm256_add_ps(sg, _mm256_mul_ps(dg, left)));
            _mm256_store_ps(dst_ptr.add(16), _mm256_add_ps(sb, _mm256_mul_ps(db, left)));
            _mm256_store_ps(dst_ptr.add(24), _mm256_add_ps(sa, _mm256_mul_ps(da, left)));
        }
    } else {
        let w = _mm256_div_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(bits as i64))),
            v_255,
        );
        let left = _mm256_sub_ps(v_one, _mm256_mul_ps(sa, w));
        // SAFETY: `!is_clear` guarantees `Block` is initialised.
        unsafe {
            let dr = _mm256_load_ps(dst_ptr);
            let dg = _mm256_load_ps(dst_ptr.add(8));
            let db = _mm256_load_ps(dst_ptr.add(16));
            let da = _mm256_load_ps(dst_ptr.add(24));
            _mm256_store_ps(
                dst_ptr,
                _mm256_add_ps(_mm256_mul_ps(sr, w), _mm256_mul_ps(dr, left)),
            );
            _mm256_store_ps(
                dst_ptr.add(8),
                _mm256_add_ps(_mm256_mul_ps(sg, w), _mm256_mul_ps(dg, left)),
            );
            _mm256_store_ps(
                dst_ptr.add(16),
                _mm256_add_ps(_mm256_mul_ps(sb, w), _mm256_mul_ps(db, left)),
            );
            _mm256_store_ps(
                dst_ptr.add(24),
                _mm256_add_ps(_mm256_mul_ps(sa, w), _mm256_mul_ps(da, left)),
            );
        }
    }
}

/// Evaluates `count` piecewise-linear stops in AVX2 registers. O(count).
///
/// # Safety
///
/// Caller guarantees AVX2 support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_stops_n_avx2(
    vt: __m256,
    count: usize,
    from: &[f32; MAX_FAST_STOPS],
    scale: &[f32; MAX_FAST_STOPS],
    c0: &[[f32; 4]; MAX_FAST_STOPS],
    dc: &[[f32; 4]; MAX_FAST_STOPS],
    first: [f32; 4],
    straight: bool,
) -> [__m256; 4] {
    let v_zero = _mm256_setzero_ps();
    let v_one = _mm256_set1_ps(1.0);
    let mut cr = _mm256_set1_ps(first[0]);
    let mut cg = _mm256_set1_ps(first[1]);
    let mut cb = _mm256_set1_ps(first[2]);
    let mut ca = _mm256_set1_ps(first[3]);
    for s in 0..count {
        let o0 = _mm256_set1_ps(from[s]);
        let sc = _mm256_set1_ps(scale[s]);
        let f = _mm256_min_ps(
            _mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(vt, o0), sc), v_zero),
            v_one,
        );
        let mask = _mm256_cmp_ps::<_CMP_GE_OQ>(vt, o0);
        let a = c0[s];
        let d = dc[s];
        let nr = _mm256_add_ps(_mm256_set1_ps(a[0]), _mm256_mul_ps(_mm256_set1_ps(d[0]), f));
        let ng = _mm256_add_ps(_mm256_set1_ps(a[1]), _mm256_mul_ps(_mm256_set1_ps(d[1]), f));
        let nb = _mm256_add_ps(_mm256_set1_ps(a[2]), _mm256_mul_ps(_mm256_set1_ps(d[2]), f));
        let na = _mm256_add_ps(_mm256_set1_ps(a[3]), _mm256_mul_ps(_mm256_set1_ps(d[3]), f));
        cr = _mm256_blendv_ps(cr, nr, mask);
        cg = _mm256_blendv_ps(cg, ng, mask);
        cb = _mm256_blendv_ps(cb, nb, mask);
        ca = _mm256_blendv_ps(ca, na, mask);
    }
    if straight {
        cr = _mm256_mul_ps(cr, ca);
        cg = _mm256_mul_ps(cg, ca);
        cb = _mm256_mul_ps(cb, ca);
    }
    [cr, cg, cb, ca]
}

/// AVX2 hoisted-paint row shading into `SmallCanvas`. O(b) for b blocks.
///
/// # Safety
///
/// Caller guarantees AVX2 support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn small_shade_row_avx2(
    canvas: &mut SmallCanvas,
    cr: usize,
    win_x0: i32,
    y: f64,
    blocks: Range<usize>,
    row_cov: &[u8; SMALL_MAX + 16],
    paint: &FastPaint<'_>,
) {
    let v_zero = _mm256_setzero_ps();
    let v_one = _mm256_set1_ps(1.0);
    let v_255 = _mm256_set1_ps(255.0);
    let v_centers = _mm256_setr_ps(0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5);
    let row_base = cr * canvas.row_blocks;
    let mut dirty = canvas.dirty[cr];

    match *paint {
        FastPaint::Solid { color, opaque } => {
            let src = [
                _mm256_set1_ps(color[0]),
                _mm256_set1_ps(color[1]),
                _mm256_set1_ps(color[2]),
                _mm256_set1_ps(color[3]),
            ];
            for b in blocks {
                // SAFETY: `b < SMALL_BLOCKS`.
                let bits = unsafe {
                    row_cov
                        .as_ptr()
                        .add(b * LANES)
                        .cast::<u64>()
                        .read_unaligned()
                };
                if bits == 0 {
                    continue;
                }
                let bit = 1u8 << b;
                let is_clear = (dirty & bit) == 0;
                let p = canvas.blocks[row_base + b].as_mut_ptr().cast::<f32>();
                // SAFETY: AVX2 active; `p` points to aligned `Block`; `dirty` tracks init.
                unsafe { blend_block_avx2(p, src, bits, is_clear, opaque, v_one, v_255) };
                dirty |= bit;
            }
        }
        FastPaint::Linear2 {
            a,
            b: gb,
            c,
            c0,
            dc,
            straight,
            opaque,
        } => {
            let va_off = _mm256_mul_ps(_mm256_set1_ps(a), v_centers);
            let vc0 = [
                _mm256_set1_ps(c0[0]),
                _mm256_set1_ps(c0[1]),
                _mm256_set1_ps(c0[2]),
                _mm256_set1_ps(c0[3]),
            ];
            let vdc = [
                _mm256_set1_ps(dc[0]),
                _mm256_set1_ps(dc[1]),
                _mm256_set1_ps(dc[2]),
                _mm256_set1_ps(dc[3]),
            ];
            let y_term = gb * y as f32 + c;
            for b in blocks {
                // SAFETY: `b < SMALL_BLOCKS`.
                let bits = unsafe {
                    row_cov
                        .as_ptr()
                        .add(b * LANES)
                        .cast::<u64>()
                        .read_unaligned()
                };
                if bits == 0 {
                    continue;
                }
                let lx = (win_x0 + (b * LANES) as i32) as f32;
                let vt = _mm256_add_ps(_mm256_set1_ps(a * lx + y_term), va_off);
                let f = _mm256_min_ps(_mm256_max_ps(vt, v_zero), v_one);
                let mut sr = _mm256_add_ps(vc0[0], _mm256_mul_ps(vdc[0], f));
                let mut sg = _mm256_add_ps(vc0[1], _mm256_mul_ps(vdc[1], f));
                let mut sb = _mm256_add_ps(vc0[2], _mm256_mul_ps(vdc[2], f));
                let sa = _mm256_add_ps(vc0[3], _mm256_mul_ps(vdc[3], f));
                if straight {
                    sr = _mm256_mul_ps(sr, sa);
                    sg = _mm256_mul_ps(sg, sa);
                    sb = _mm256_mul_ps(sb, sa);
                }
                let bit = 1u8 << b;
                let is_clear = (dirty & bit) == 0;
                let p = canvas.blocks[row_base + b].as_mut_ptr().cast::<f32>();
                // SAFETY: AVX2 active; `p` points to aligned `Block`.
                unsafe {
                    blend_block_avx2(p, [sr, sg, sb, sa], bits, is_clear, opaque, v_one, v_255);
                }
                dirty |= bit;
            }
        }
        FastPaint::LinearN {
            a,
            b: gb,
            c,
            count,
            from,
            scale,
            c0,
            dc,
            first,
            straight,
            opaque,
        } => {
            let va_off = _mm256_mul_ps(_mm256_set1_ps(a), v_centers);
            let y_term = gb * y as f32 + c;
            for b in blocks {
                // SAFETY: `b < SMALL_BLOCKS`.
                let bits = unsafe {
                    row_cov
                        .as_ptr()
                        .add(b * LANES)
                        .cast::<u64>()
                        .read_unaligned()
                };
                if bits == 0 {
                    continue;
                }
                let lx = (win_x0 + (b * LANES) as i32) as f32;
                let vt = _mm256_add_ps(_mm256_set1_ps(a * lx + y_term), va_off);
                // SAFETY: AVX2 active.
                let src = unsafe {
                    eval_stops_n_avx2(vt, count, &from, &scale, &c0, &dc, first, straight)
                };
                let bit = 1u8 << b;
                let is_clear = (dirty & bit) == 0;
                let p = canvas.blocks[row_base + b].as_mut_ptr().cast::<f32>();
                // SAFETY: AVX2 active; `p` points to aligned `Block`.
                unsafe { blend_block_avx2(p, src, bits, is_clear, opaque, v_one, v_255) };
                dirty |= bit;
            }
        }
        FastPaint::Radial2 {
            radial,
            from,
            scale,
            c0,
            dc,
            straight,
            opaque,
        } => {
            let yf = y as f32;
            let cx = radial.center[0] + radial.center[1] * yf;
            let v_mid = _mm256_set1_ps(radial.middle[0] + radial.middle[1] * yf);
            let dy = yf - radial.least[2];
            let v_least = _mm256_set1_ps(radial.least[0] + radial.least[1] * (dy * dy));
            let v_sq = _mm256_set1_ps(radial.square);
            let v_sl = _mm256_set1_ps(radial.slope);
            let v_fa = _mm256_set1_ps(radial.factor);
            let v_from = _mm256_set1_ps(from);
            let v_sc = _mm256_set1_ps(scale);
            let vc0 = [
                _mm256_set1_ps(c0[0]),
                _mm256_set1_ps(c0[1]),
                _mm256_set1_ps(c0[2]),
                _mm256_set1_ps(c0[3]),
            ];
            let vdc = [
                _mm256_set1_ps(dc[0]),
                _mm256_set1_ps(dc[1]),
                _mm256_set1_ps(dc[2]),
                _mm256_set1_ps(dc[3]),
            ];
            for b in blocks {
                // SAFETY: `b < SMALL_BLOCKS`.
                let bits = unsafe {
                    row_cov
                        .as_ptr()
                        .add(b * LANES)
                        .cast::<u64>()
                        .read_unaligned()
                };
                if bits == 0 {
                    continue;
                }
                let left_u = (win_x0 + (b * LANES) as i32) as f32 - cx;
                let vu = _mm256_add_ps(_mm256_set1_ps(left_u), v_centers);
                let vroot = _mm256_sqrt_ps(_mm256_add_ps(
                    _mm256_mul_ps(v_sq, _mm256_mul_ps(vu, vu)),
                    v_least,
                ));
                let vt = _mm256_add_ps(
                    _mm256_add_ps(v_mid, _mm256_mul_ps(v_sl, vu)),
                    _mm256_mul_ps(v_fa, vroot),
                );
                let f = _mm256_min_ps(
                    _mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(vt, v_from), v_sc), v_zero),
                    v_one,
                );
                let mut sr = _mm256_add_ps(vc0[0], _mm256_mul_ps(vdc[0], f));
                let mut sg = _mm256_add_ps(vc0[1], _mm256_mul_ps(vdc[1], f));
                let mut sb = _mm256_add_ps(vc0[2], _mm256_mul_ps(vdc[2], f));
                let sa = _mm256_add_ps(vc0[3], _mm256_mul_ps(vdc[3], f));
                if straight {
                    sr = _mm256_mul_ps(sr, sa);
                    sg = _mm256_mul_ps(sg, sa);
                    sb = _mm256_mul_ps(sb, sa);
                }
                let bit = 1u8 << b;
                let is_clear = (dirty & bit) == 0;
                let p = canvas.blocks[row_base + b].as_mut_ptr().cast::<f32>();
                // SAFETY: AVX2 active; `p` points to aligned `Block`.
                unsafe {
                    blend_block_avx2(p, [sr, sg, sb, sa], bits, is_clear, opaque, v_one, v_255);
                }
                dirty |= bit;
            }
        }
        FastPaint::RadialN {
            radial,
            count,
            from,
            scale,
            c0,
            dc,
            first,
            straight,
            opaque,
        } => {
            let yf = y as f32;
            let cx = radial.center[0] + radial.center[1] * yf;
            let v_mid = _mm256_set1_ps(radial.middle[0] + radial.middle[1] * yf);
            let dy = yf - radial.least[2];
            let v_least = _mm256_set1_ps(radial.least[0] + radial.least[1] * (dy * dy));
            let v_sq = _mm256_set1_ps(radial.square);
            let v_sl = _mm256_set1_ps(radial.slope);
            let v_fa = _mm256_set1_ps(radial.factor);
            for b in blocks {
                // SAFETY: `b < SMALL_BLOCKS`.
                let bits = unsafe {
                    row_cov
                        .as_ptr()
                        .add(b * LANES)
                        .cast::<u64>()
                        .read_unaligned()
                };
                if bits == 0 {
                    continue;
                }
                let left_u = (win_x0 + (b * LANES) as i32) as f32 - cx;
                let vu = _mm256_add_ps(_mm256_set1_ps(left_u), v_centers);
                let vroot = _mm256_sqrt_ps(_mm256_add_ps(
                    _mm256_mul_ps(v_sq, _mm256_mul_ps(vu, vu)),
                    v_least,
                ));
                let vt = _mm256_add_ps(
                    _mm256_add_ps(v_mid, _mm256_mul_ps(v_sl, vu)),
                    _mm256_mul_ps(v_fa, vroot),
                );
                // SAFETY: AVX2 active.
                let src = unsafe {
                    eval_stops_n_avx2(vt, count, &from, &scale, &c0, &dc, first, straight)
                };
                let bit = 1u8 << b;
                let is_clear = (dirty & bit) == 0;
                let p = canvas.blocks[row_base + b].as_mut_ptr().cast::<f32>();
                // SAFETY: AVX2 active; `p` points to aligned `Block`.
                unsafe { blend_block_avx2(p, src, bits, is_clear, opaque, v_one, v_255) };
                dirty |= bit;
            }
        }
        FastPaint::General(g) => {
            let opaque = g.is_opaque();
            for b in blocks {
                // SAFETY: `b < SMALL_BLOCKS`.
                let bits = unsafe {
                    row_cov
                        .as_ptr()
                        .add(b * LANES)
                        .cast::<u64>()
                        .read_unaligned()
                };
                if bits == 0 {
                    continue;
                }
                let blk = g.shade_block_at(f64::from(win_x0 + (b * LANES) as i32), y);
                // SAFETY: `blk.0` is 32-byte aligned.
                let src = unsafe {
                    [
                        _mm256_load_ps(blk.0[0].as_ptr()),
                        _mm256_load_ps(blk.0[1].as_ptr()),
                        _mm256_load_ps(blk.0[2].as_ptr()),
                        _mm256_load_ps(blk.0[3].as_ptr()),
                    ]
                };
                let bit = 1u8 << b;
                let is_clear = (dirty & bit) == 0;
                let p = canvas.blocks[row_base + b].as_mut_ptr().cast::<f32>();
                // SAFETY: AVX2 active; `p` points to aligned `Block`.
                unsafe { blend_block_avx2(p, src, bits, is_clear, opaque, v_one, v_255) };
                dirty |= bit;
            }
        }
    }
    canvas.dirty[cr] = dirty;
}

/// Shades and blends `rows` of `blocks` with a constant coverage row under
/// AVX2. O(r × b) for r rows and b blocks.
///
/// # Safety
///
/// Caller guarantees AVX2 support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn small_shade_rows_avx2(
    canvas: &mut SmallCanvas,
    window: Bounds,
    rows: Range<usize>,
    blocks: Range<usize>,
    row_cov: &[u8; SMALL_MAX + 16],
    paint: &FastPaint<'_>,
) {
    for r in rows {
        let y = f64::from(window.y0 + r as i32) + 0.5;
        // SAFETY: AVX2 is active in this function.
        unsafe { small_shade_row_avx2(canvas, r, window.x0, y, blocks.clone(), row_cov, paint) };
    }
}

/// Blends a pre-rasterised `mask` into `canvas` under AVX2. O(w × h).
///
/// # Safety
///
/// Caller guarantees AVX2 support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn small_blend_mask_avx2(
    canvas: &mut SmallCanvas,
    win_x0: i32,
    view_y0: i32,
    r0: usize,
    view_w: usize,
    view_h: usize,
    rel_x0: usize,
    blocks: Range<usize>,
    mask: &[u8],
    row_cov: &mut [u8; SMALL_MAX + 16],
    paint: &FastPaint<'_>,
) {
    for r in 0..view_h {
        row_cov[rel_x0..rel_x0 + view_w].copy_from_slice(&mask[r * view_w..(r + 1) * view_w]);
        let y = f64::from(view_y0 + r as i32) + 0.5;
        // SAFETY: AVX2 is active in this function.
        unsafe { small_shade_row_avx2(canvas, r0 + r, win_x0, y, blocks.clone(), row_cov, paint) };
    }
}

/// Resolves `i16` edge deltas row-by-row, zeroes them in place, and shades
/// covered blocks directly into `canvas` under AVX2; returns a bitmask of rows
/// whose winding overflowed `i16`. O(w × h).
///
/// # Safety
///
/// Caller guarantees AVX2 support.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn small_resolve_and_blend_avx2(
    canvas: &mut SmallCanvas,
    win_x0: i32,
    view: [i32; 4],
    r0: usize,
    rel_x0: usize,
    blocks: Range<usize>,
    deltas: &mut [i16],
    paint: &FastPaint<'_>,
    even_odd: bool,
) -> u32 {
    let view_w = (view[2] - view[0]) as usize;
    let view_h = (view[3] - view[1]) as usize;
    let mut row_cov = [0u8; SMALL_MAX + 16];
    let mut carry = 0i16;
    let mut overflow_rows = 0u32;
    for r in 0..view_h {
        let row_d = &mut deltas[r * view_w..(r + 1) * view_w];
        // SAFETY: AVX2 is active in this function.
        let (any, ovf) = unsafe {
            resolve_clear_row_avx2(
                row_d,
                &mut row_cov[rel_x0..rel_x0 + view_w],
                &mut carry,
                even_odd,
            )
        };
        if ovf {
            overflow_rows |= 1u32 << r;
            continue;
        }
        if !any {
            continue;
        }
        let y = f64::from(view[1] + r as i32) + 0.5;
        // SAFETY: AVX2 is active in this function.
        unsafe { small_shade_row_avx2(canvas, r0 + r, win_x0, y, blocks.clone(), &row_cov, paint) };
    }
    overflow_rows
}

// =========================================================================
// SMALL CANVAS ENCODING (`Block` -> RGBA8 / Alpha in `Form`)
// =========================================================================

/// Dispatches SIMD encoding of `canvas` rows into `form`. O(w × h).
fn encode_small<'r>(
    kernel: Kernel,
    canvas: &SmallCanvas,
    width: usize,
    bh: usize,
    form: Form,
    fresh_zero: bool,
    rows: &mut impl Iterator<Item = &'r mut [u8]>,
) {
    kernel.run(EncodeSmall {
        canvas,
        width,
        bh,
        form,
        fresh_zero,
        rows,
    });
}

struct EncodeSmall<'a, 'r, I> {
    canvas: &'a SmallCanvas,
    width: usize,
    bh: usize,
    form: Form,
    fresh_zero: bool,
    rows: &'r mut I,
}

impl<'o, I: Iterator<Item = &'o mut [u8]>> Task for EncodeSmall<'_, '_, I> {
    #[inline(always)]
    fn run(self) {
        match self.form {
            Form::Linear => self.run_form::<{ 4 * LANES }>(Form::Linear),
            Form::Srgb => self.run_form::<{ 4 * LANES }>(Form::Srgb),
            Form::Straight => self.run_form::<{ 4 * LANES }>(Form::Straight),
            Form::Alpha => self.run_form::<LANES>(Form::Alpha),
        }
    }
}

impl<'o, I: Iterator<Item = &'o mut [u8]>> EncodeSmall<'_, '_, I> {
    /// Encodes `self.bh` rows, skipping untouched clear rows/blocks when
    /// `fresh_zero` and reusing encoded bytes for adjacent identical blocks.
    /// O(w × bh).
    #[inline(always)]
    fn run_form<const N: usize>(self, form: Form) {
        let px_bytes = N / LANES;
        let max_bytes = self.width * px_bytes;
        let mut prev_row_bytes = [[0u8; N]; SMALL_BLOCKS];
        let mut prev_row_dirty = 0u8;

        for r in 0..self.bh {
            let Some(out) = self.rows.next() else {
                break;
            };
            let out_len = out.len().min(max_bytes);
            let out = &mut out[..out_len];
            let dirty = self.canvas.dirty[r];
            if dirty == 0 {
                if !self.fresh_zero {
                    out.fill(0);
                }
                prev_row_dirty = 0;
                continue;
            }
            let whole_blocks = out_len / N;
            let tail_bytes = out_len - whole_blocks * N;
            let (whole, tail) = out.split_at_mut(whole_blocks * N);
            let mut prev_blk: Option<&Block> = None;
            let mut prev_enc = [0u8; N];

            for (b, dst) in whole.chunks_exact_mut(N).enumerate() {
                let bit = 1u8 << b;
                if (dirty & bit) == 0 {
                    if !self.fresh_zero {
                        dst.fill(0);
                    }
                    prev_blk = None;
                    continue;
                }
                // SAFETY: `dirty & bit != 0` guarantees `(r, b)` is initialised.
                let blk = unsafe { self.canvas.get_unchecked(r, b) };
                let encoded = if let Some(pb) = prev_blk
                    && blk.same(pb)
                {
                    prev_enc
                } else if r > 0 && (prev_row_dirty & bit) != 0 {
                    // SAFETY: `prev_row_dirty & bit != 0` guarantees `(r - 1, b)` is initialised.
                    let above = unsafe { self.canvas.get_unchecked(r - 1, b) };
                    if blk.same(above) {
                        prev_row_bytes[b]
                    } else {
                        encode_block::<N>(blk, form)
                    }
                } else {
                    encode_block::<N>(blk, form)
                };
                dst.copy_from_slice(&encoded);
                prev_row_bytes[b] = encoded;
                prev_blk = Some(blk);
                prev_enc = encoded;
            }

            if tail_bytes > 0 {
                let b = whole_blocks;
                let bit = 1u8 << b;
                if (dirty & bit) == 0 {
                    if !self.fresh_zero {
                        tail[..tail_bytes].fill(0);
                    }
                } else {
                    // SAFETY: `dirty & bit != 0` guarantees `(r, b)` is initialised.
                    let blk = unsafe { self.canvas.get_unchecked(r, b) };
                    let encoded = if let Some(pb) = prev_blk
                        && blk.same(pb)
                    {
                        prev_enc
                    } else if r > 0 && (prev_row_dirty & bit) != 0 {
                        // SAFETY: `prev_row_dirty & bit != 0` guarantees `(r - 1, b)` is initialised.
                        let above = unsafe { self.canvas.get_unchecked(r - 1, b) };
                        if blk.same(above) {
                            prev_row_bytes[b]
                        } else {
                            encode_block::<N>(blk, form)
                        }
                    } else {
                        encode_block::<N>(blk, form)
                    };
                    tail[..tail_bytes].copy_from_slice(&encoded[..tail_bytes]);
                    prev_row_bytes[b] = encoded;
                }
            }
            prev_row_dirty = dirty;
        }
    }
}

/// Encodes a sub-rectangle `(x_skip, y_skip, width, height)` of `SmallCanvas`
/// using 8-pixel SIMD `encode_block`. O(width × height).
struct EncodeSub<'a, 'r, I> {
    canvas: &'a SmallCanvas,
    x_skip: usize,
    y_skip: usize,
    width: usize,
    height: usize,
    form: Form,
    fresh_zero: bool,
    rows: &'r mut I,
}

impl<'o, I: Iterator<Item = &'o mut [u8]>> Task for EncodeSub<'_, '_, I> {
    #[inline(always)]
    fn run(self) {
        match self.form {
            Form::Linear => self.run_form::<{ 4 * LANES }>(Form::Linear),
            Form::Srgb => self.run_form::<{ 4 * LANES }>(Form::Srgb),
            Form::Straight => self.run_form::<{ 4 * LANES }>(Form::Straight),
            Form::Alpha => self.run_form::<LANES>(Form::Alpha),
        }
    }
}

impl<'o, I: Iterator<Item = &'o mut [u8]>> EncodeSub<'_, '_, I> {
    /// Encodes a sub-rectangle row by row using block-level SIMD `encode_block`
    /// and horizontal/vertical block deduplication. O(width × height).
    #[inline(always)]
    fn run_form<const N: usize>(self, form: Form) {
        let px_bytes = N / LANES;
        let x0 = self.x_skip;
        let x1 = x0 + self.width;
        let b0 = x0 / LANES;
        let b1 = x1.div_ceil(LANES);
        let max_bytes = self.width * px_bytes;
        let mut prev_row_bytes = [[0u8; N]; SMALL_BLOCKS];
        let mut prev_row_dirty = 0u8;

        for r in 0..self.height {
            let Some(out) = self.rows.next() else {
                break;
            };
            let out_len = out.len().min(max_bytes);
            let out = &mut out[..out_len];
            let cr = self.y_skip + r;
            let dirty = self.canvas.dirty[cr];
            if dirty == 0 {
                if !self.fresh_zero {
                    out.fill(0);
                }
                prev_row_dirty = 0;
                continue;
            }
            let mut prev_blk: Option<&Block> = None;
            let mut prev_enc = [0u8; N];
            for (b, prev_cell) in prev_row_bytes.iter_mut().enumerate().take(b1).skip(b0) {
                let bx = b * LANES;
                let lo = x0.max(bx) - bx;
                let hi = x1.min(bx + LANES) - bx;
                let dst_start = (bx + lo - x0) * px_bytes;
                let dst_end = ((bx + hi - x0) * px_bytes).min(out_len);
                if dst_start >= dst_end {
                    continue;
                }
                let bit = 1u8 << b;
                if (dirty & bit) == 0 {
                    if !self.fresh_zero {
                        out[dst_start..dst_end].fill(0);
                    }
                    prev_blk = None;
                    continue;
                }
                // SAFETY: `dirty & bit != 0` guarantees `(cr, b)` is initialised.
                let blk = unsafe { self.canvas.get_unchecked(cr, b) };
                let enc = if let Some(pb) = prev_blk
                    && blk.same(pb)
                {
                    prev_enc
                } else if r > 0 && (prev_row_dirty & bit) != 0 {
                    // SAFETY: `prev_row_dirty & bit != 0` guarantees `(cr - 1, b)` is initialised.
                    let above = unsafe { self.canvas.get_unchecked(cr - 1, b) };
                    if blk.same(above) {
                        *prev_cell
                    } else {
                        encode_block::<N>(blk, form)
                    }
                } else {
                    encode_block::<N>(blk, form)
                };
                let src_start = lo * px_bytes;
                let len = dst_end - dst_start;
                out[dst_start..dst_end].copy_from_slice(&enc[src_start..src_start + len]);
                *prev_cell = enc;
                prev_blk = Some(blk);
                prev_enc = enc;
            }
            prev_row_dirty = dirty;
        }
    }
}
