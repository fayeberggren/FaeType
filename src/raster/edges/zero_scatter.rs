//! Zero-scatter register-resident exact analytical integral (`I(c+1) - I(c)`)
//! rasteriser (`5A-1a`, `W <= 32 && H <= 32`) for the fused zero-IR
//! `5A-1a-Glyf` fast path.
//!
//! Evaluates the exact sign-agnostic cumulative integral
//! `dy * I(x) = dy * min(u0, u1) + k * (u0 - u1)^2` with
//! `k = 0.5 * dy_seg / |dx_seg|` across 16 columns at once (16-wide AVX-512,
//! 2 × 8-wide AVX2, or scalar), resolving each row with one finite difference.
//!
//! Cross-CPU bit-exactness: every kernel uses pure IEEE-754 non-FMA `f32`
//! arithmetic (`+`, `-`, `*`, `/`, `min`, `max`) with exact division once per
//! segment and consistent evaluation order — no hardware FMA and no x86-specific
//! `rcp14` — so `Scalar`, `Sse42`, `Avx2`, `Avx512`, and `Neon` produce
//! byte-for-byte identical output.

#[cfg(target_arch = "x86_64")]
use std::mem::MaybeUninit;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use crate::simd::Kernel;
#[cfg(target_arch = "x86_64")]
use crate::simd::Level;

/// Maximum viewport side handled by `5A-1a`.
pub(crate) const SMALL_SIDE: usize = 32;

/// Exact sign-agnostic cumulative integral at `knot` for a segment row piece
/// `(x0, x1)` with signed height `dy` and row-invariant `k`. O(1).
#[inline(always)]
fn eval_i_scalar(knot: f32, x0: f32, x1: f32, dy: f32, k: f32) -> f32 {
    let u0 = (knot - x0).max(0.0);
    let u1 = (knot - x1).max(0.0);
    let dt = u0 - u1;
    (dt * dt) * k + u0.min(u1) * dy
}

/// Non-FMA multiply-add `(a * b) + c` matching IEEE-754 across all targets.
/// O(1).
#[inline(always)]
fn mul_add_ieee(a: f32, b: f32, c: f32) -> f32 {
    (a * b) + c
}

/// Clears the sign bit of an `f32`. O(1).
#[inline(always)]
fn abs_f32(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0x7FFF_FFFF)
}

/// Converts a raw accumulated coverage value into a `u8` in `0..=255`. O(1).
#[inline(always)]
fn cov_to_u8_scalar(raw: f32, even_odd: bool) -> u8 {
    let cov = if !even_odd {
        abs_f32(raw).min(1.0)
    } else {
        let q = (raw * 0.5).round_ties_even();
        let rem = raw - q * 2.0;
        abs_f32(rem).min(1.0)
    };
    (cov * 255.0).round_ties_even() as i32 as u8
}

/// Dispatches `5A-1a` over pre-flattened SoA segment arrays.
/// O(n + sum_i r_span_i + width × height).
///
/// # Safety
///
/// `px0`, `py0`, `px1`, `py1` must point to at least `n` initialized `f32`
/// values; `1 <= width <= SMALL_SIDE`, `1 <= height <= SMALL_SIDE`,
/// `stride >= width`, and `out.len() >= (height - 1) * stride + width`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn draw_small_soa(
    kernel: Kernel,
    px0: *const f32,
    py0: *const f32,
    px1: *const f32,
    py1: *const f32,
    n: usize,
    width: usize,
    height: usize,
    even_odd: bool,
    out: &mut [u8],
    stride: usize,
) {
    #[cfg(all(target_arch = "x86_64", has_avx512))]
    if kernel.level() == Level::Avx2
        && std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512vl")
    {
        // SAFETY: runtime detection proved `avx512f`, `avx512bw`, `avx512vl`;
        // pointer/dimension invariants are forwarded from the caller.
        return unsafe {
            small_avx512(px0, py0, px1, py1, n, width, height, even_odd, out, stride)
        };
    }
    #[cfg(target_arch = "x86_64")]
    if kernel.level() == Level::Avx2 {
        // SAFETY: `kernel.level() == Level::Avx2` proves AVX2 support;
        // pointer/dimension invariants are forwarded from the caller.
        return unsafe { small_avx2(px0, py0, px1, py1, n, width, height, even_odd, out, stride) };
    }
    #[cfg(target_arch = "x86_64")]
    if kernel.level() == Level::Sse42 {
        // SAFETY: `kernel.level() == Level::Sse42` proves SSE4.2 support;
        // pointer/dimension invariants are forwarded from the caller.
        return unsafe { small_sse42(px0, py0, px1, py1, n, width, height, even_odd, out, stride) };
    }
    let _ = kernel;
    // SAFETY: pointer/dimension invariants are forwarded from the caller.
    unsafe { small_scalar(px0, py0, px1, py1, n, width, height, even_odd, out, stride) }
}

// =========================================================================
// Scalar reference kernel (also used on non-x86_64 targets) — ZERO FMA!
// =========================================================================

/// Prepares one raw segment for `5A-1a` using the exact same IEEE-754 non-FMA
/// operations and thresholds as the SSE4.2, AVX2, and AVX-512 prep paths. O(1).
#[inline(always)]
#[allow(clippy::type_complexity)]
fn prep_small_one(
    rx0: f32,
    ry0: f32,
    rx1: f32,
    ry1: f32,
    hf: f32,
    hmax: i32,
) -> Option<(f32, f32, f32, f32, f32, f32, f32, i32, i32, bool)> {
    if !(rx0.is_finite() && ry0.is_finite() && rx1.is_finite() && ry1.is_finite()) {
        return None;
    }
    let swap = ry0 > ry1;
    let (vx0, vy0, vx1, vy1, sign) = if swap {
        (rx1, ry1, rx0, ry0, -1.0f32)
    } else {
        (rx0, ry0, rx1, ry1, 1.0f32)
    };
    let vdy = vy1 - vy0;
    let vdx = vx1 - vx0;
    let abs_dx = abs_f32(vdx);
    if !(vdy >= 1e-6 && vy1 > 0.0 && vy0 < hf && vdy.is_finite() && vdx.is_finite()) {
        return None;
    }
    let slope = vdx / vdy;
    let is_vert = abs_dx < 1e-5;
    let k = if is_vert {
        0.0
    } else {
        ((0.5 * sign) * vdy) / abs_dx
    };
    if !slope.is_finite() || !k.is_finite() {
        return None;
    }
    let cx0 = if vy0 < 0.0 { vx0 - vy0 * slope } else { vx0 };
    let cy0 = if vy0 < 0.0 { 0.0 } else { vy0 };
    let cx1 = if vy1 > hf {
        vx1 - (vy1 - hf) * slope
    } else {
        vx1
    };
    let cy1 = if vy1 > hf { hf } else { vy1 };
    if !(cx0.is_finite() && cx1.is_finite()) {
        return None;
    }
    let rs = (cy0 as i32).min(hmax);
    let re = ((cy1 - 1e-6).max(cy0) as i32).min(hmax);
    Some((cx0, cy0, cx1, cy1, slope, k, sign, rs, re, is_vert))
}

/// Scalar `5A-1a` zero-scatter `I(c)` kernel (`W <= 32, H <= 32`), using the
/// exact same 16-column tile boundary (`a0`, `a16`, `dy1`, `ldy`) and
/// IEEE-754 non-FMA operation order as `small_avx2` and `small_avx512`.
/// O(n + sum_i r_span_i + width × height).
///
/// # Safety
///
/// Same preconditions as [`draw_small_soa`].
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn small_scalar(
    px0: *const f32,
    py0: *const f32,
    px1: *const f32,
    py1: *const f32,
    n_segs: usize,
    width: usize,
    height: usize,
    even_odd: bool,
    out: &mut [u8],
    stride: usize,
) {
    let hf = height as f32;
    let wf = width as f32;
    let hmax = (height - 1) as i32;
    let two_tiles = width > 16;
    let w0 = width.min(16);
    let w1 = width.saturating_sub(16);
    let mut acc0 = [[0.0f32; 16]; 32];
    let mut acc1 = [[0.0f32; 16]; 32];
    let mut a0 = [0.0f32; 32];
    let mut a16 = [0.0f32; 32];
    let mut dy1 = [0.0f32; 32];
    let mut ldy = [0.0f32; 32];

    for i in 0..n_segs {
        // SAFETY: `i < n_segs` is guaranteed by the caller.
        let (rx0, ry0, rx1, ry1) = unsafe { (*px0.add(i), *py0.add(i), *px1.add(i), *py1.add(i)) };
        let Some((x0, y0, x1, y1, slope, k, sign, rs_i, re_i, is_vert)) =
            prep_small_one(rx0, ry0, rx1, ry1, hf, hmax)
        else {
            continue;
        };
        let rs = rs_i as usize;
        let re = re_i as usize;
        let x_min = x0.min(x1);
        let x_max = x0.max(x1);
        if x_min >= wf {
            continue;
        }
        if x_max <= 0.0 {
            if rs == re {
                ldy[rs] += (y1 - y0) * sign;
            } else {
                ldy[rs] += ((rs + 1) as f32 - y0) * sign;
                for dy_r in &mut ldy[rs + 1..re] {
                    *dy_r += sign;
                }
                ldy[re] += (y1 - re as f32) * sign;
            }
            continue;
        }

        if is_vert {
            let in_t0 = !two_tiles || x0 < 16.0;
            let base = if in_t0 { 0.0 } else { 16.0 };
            let target = if in_t0 { &mut acc0 } else { &mut acc1 };
            let tw = if in_t0 { w0 } else { w1 };
            let mut u = [0.0f32; 16];
            for (c, uc) in u[..tw].iter_mut().enumerate() {
                *uc = ((base + (c + 1) as f32) - x0).max(0.0);
            }
            if rs == re {
                let dy = (y1 - y0) * sign;
                for (a, &uc) in target[rs][..tw].iter_mut().zip(&u[..tw]) {
                    *a = mul_add_ieee(uc, dy, *a);
                }
                if in_t0 {
                    if x0 < 0.0 {
                        a0[rs] += dy * (-x0);
                    }
                    if two_tiles {
                        dy1[rs] += dy;
                    }
                }
            } else {
                let dy_t = ((rs + 1) as f32 - y0) * sign;
                let dy_b = (y1 - re as f32) * sign;
                for (a, &uc) in target[rs][..tw].iter_mut().zip(&u[..tw]) {
                    *a = mul_add_ieee(uc, dy_t, *a);
                }
                if rs + 1 < re {
                    let sign_pos = sign > 0.0;
                    for row in &mut target[rs + 1..re] {
                        for (a, &uc) in row[..tw].iter_mut().zip(&u[..tw]) {
                            *a = if sign_pos { *a + uc } else { *a - uc };
                        }
                    }
                }
                for (a, &uc) in target[re][..tw].iter_mut().zip(&u[..tw]) {
                    *a = mul_add_ieee(uc, dy_b, *a);
                }
                if in_t0 {
                    if x0 < 0.0 {
                        let l0 = -x0;
                        a0[rs] += dy_t * l0;
                        for a in &mut a0[rs + 1..re] {
                            *a += sign * l0;
                        }
                        a0[re] += dy_b * l0;
                    }
                    if two_tiles {
                        dy1[rs] += dy_t;
                        for d in &mut dy1[rs + 1..re] {
                            *d += sign;
                        }
                        dy1[re] += dy_b;
                    }
                }
            }
            continue;
        }

        if !two_tiles {
            if rs == re {
                let dy = (y1 - y0) * sign;
                for (c, a) in acc0[rs][..w0].iter_mut().enumerate() {
                    let knot = (c + 1) as f32;
                    let u0 = (knot - x0).max(0.0);
                    let u1 = (knot - x1).max(0.0);
                    let dt = u0 - u1;
                    let base = mul_add_ieee(u0.min(u1), dy, *a);
                    *a = mul_add_ieee(dt * dt, k, base);
                }
                if x_min < 0.0 {
                    a0[rs] += eval_i_scalar(0.0, x0, x1, dy, k);
                }
            } else {
                let ny0 = (rs + 1) as f32;
                let nx0 = mul_add_ieee(ny0 - y0, slope, x0);
                let dy0 = (ny0 - y0) * sign;
                let mut u_cur = [0.0f32; 16];
                let mut d_cur = [0.0f32; 16];
                let neg = x_min < 0.0;
                for c in 0..w0 {
                    let knot = (c + 1) as f32;
                    let u0 = (knot - x0).max(0.0);
                    let d1 = knot - nx0;
                    let u1 = d1.max(0.0);
                    let dt = u0 - u1;
                    let base = mul_add_ieee(u0.min(u1), dy0, acc0[rs][c]);
                    acc0[rs][c] = mul_add_ieee(dt * dt, k, base);
                    u_cur[c] = u1;
                    d_cur[c] = d1;
                }
                if neg && (x0 < 0.0 || nx0 < 0.0) {
                    a0[rs] += eval_i_scalar(0.0, x0, nx0, dy0, k);
                }
                let mut cx = nx0;
                if rs + 1 < re {
                    let slope_pos = slope >= 0.0;
                    let sign_pos = sign > 0.0;
                    for r in (rs + 1)..re {
                        for c in 0..w0 {
                            let d_n = d_cur[c] - slope;
                            let u_n = d_n.max(0.0);
                            let dt = u_cur[c] - u_n;
                            let um = if slope_pos { u_n } else { u_cur[c] };
                            let ar = if sign_pos {
                                acc0[r][c] + um
                            } else {
                                acc0[r][c] - um
                            };
                            acc0[r][c] = mul_add_ieee(dt * dt, k, ar);
                            d_cur[c] = d_n;
                            u_cur[c] = u_n;
                        }
                        if neg {
                            let nx = cx + slope;
                            if cx < 0.0 || nx < 0.0 {
                                a0[r] += eval_i_scalar(0.0, cx, nx, sign, k);
                            }
                            cx = nx;
                        }
                    }
                }
                let dy_e = (y1 - re as f32) * sign;
                for c in 0..w0 {
                    let knot = (c + 1) as f32;
                    let u_n = (knot - x1).max(0.0);
                    let dt = u_cur[c] - u_n;
                    let base = mul_add_ieee(u_cur[c].min(u_n), dy_e, acc0[re][c]);
                    acc0[re][c] = mul_add_ieee(dt * dt, k, base);
                }
                if neg && (cx < 0.0 || x1 < 0.0) {
                    a0[re] += eval_i_scalar(0.0, cx, x1, dy_e, k);
                }
            }
        } else {
            let mut cy = y0;
            let mut cx = x0;
            for r in rs..=re {
                let ny = if r == re { y1 } else { (r + 1) as f32 };
                let nx = if r == re {
                    x1
                } else {
                    mul_add_ieee(ny - y0, slope, x0)
                };
                let dy = (ny - cy) * sign;
                let rl = cx.min(nx);
                let rh = cx.max(nx);
                if rh <= 0.0 {
                    ldy[r] += dy;
                } else if rh <= 16.0 {
                    for (c, a) in acc0[r][..16].iter_mut().enumerate() {
                        let knot = (c + 1) as f32;
                        let u0 = (knot - cx).max(0.0);
                        let u1 = (knot - nx).max(0.0);
                        let dt = u0 - u1;
                        let base = mul_add_ieee(u0.min(u1), dy, *a);
                        *a = mul_add_ieee(dt * dt, k, base);
                    }
                    if rl < 0.0 {
                        a0[r] += eval_i_scalar(0.0, cx, nx, dy, k);
                    }
                    dy1[r] += dy;
                } else if rl >= 16.0 {
                    if rl < wf {
                        for (c, a) in acc1[r][..w1].iter_mut().enumerate() {
                            let knot = 16.0 + (c + 1) as f32;
                            let u0 = (knot - cx).max(0.0);
                            let u1 = (knot - nx).max(0.0);
                            let dt = u0 - u1;
                            let base = mul_add_ieee(u0.min(u1), dy, *a);
                            *a = mul_add_ieee(dt * dt, k, base);
                        }
                    }
                } else {
                    for (c, a) in acc0[r][..16].iter_mut().enumerate() {
                        let knot = (c + 1) as f32;
                        let u0 = (knot - cx).max(0.0);
                        let u1 = (knot - nx).max(0.0);
                        let dt = u0 - u1;
                        let base = mul_add_ieee(u0.min(u1), dy, *a);
                        *a = mul_add_ieee(dt * dt, k, base);
                    }
                    for (c, a) in acc1[r][..w1].iter_mut().enumerate() {
                        let knot = 16.0 + (c + 1) as f32;
                        let u0 = (knot - cx).max(0.0);
                        let u1 = (knot - nx).max(0.0);
                        let dt = u0 - u1;
                        let base = mul_add_ieee(u0.min(u1), dy, *a);
                        *a = mul_add_ieee(dt * dt, k, base);
                    }
                    if rl < 0.0 {
                        a0[r] += eval_i_scalar(0.0, cx, nx, dy, k);
                    }
                    a16[r] += eval_i_scalar(16.0, cx, nx, dy, k);
                }
                cx = nx;
                cy = ny;
            }
        }
    }

    for r in 0..height {
        let mut prev = a0[r];
        let l = ldy[r];
        let row_out = &mut out[r * stride..r * stride + width];
        for (dst, &cur) in row_out[..w0].iter_mut().zip(&acc0[r][..w0]) {
            let raw = (cur - prev) + l;
            *dst = cov_to_u8_scalar(raw, even_odd);
            prev = cur;
        }
        if two_tiles {
            let mut prev1 = a16[r];
            let d1 = dy1[r];
            for (dst, &cur) in row_out[16..].iter_mut().zip(&acc1[r][..w1]) {
                let raw = ((cur - prev1) + d1) + l;
                *dst = cov_to_u8_scalar(raw, even_odd);
                prev1 = cur;
            }
        }
    }
}

/// Writes `len` bytes from `src` to `dst` inline without calling glibc `memcpy`.
/// O(len).
///
/// # Safety
///
/// `len <= 16` and `dst` must be valid for `len` writable bytes.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn store_prefix_u8(dst: *mut u8, src: __m128i, len: usize) {
    let mut tmp = [0u8; 16];
    // SAFETY: `tmp` is 16 writable bytes and `len <= 16`.
    unsafe {
        _mm_storeu_si128(tmp.as_mut_ptr().cast(), src);
        let mut i = 0;
        if len >= 8 {
            dst.cast::<u64>()
                .write_unaligned(tmp.as_ptr().cast::<u64>().read_unaligned());
            i = 8;
        }
        if len - i >= 4 {
            dst.add(i)
                .cast::<u32>()
                .write_unaligned(tmp.as_ptr().add(i).cast::<u32>().read_unaligned());
            i += 4;
        }
        if len - i >= 2 {
            dst.add(i)
                .cast::<u16>()
                .write_unaligned(tmp.as_ptr().add(i).cast::<u16>().read_unaligned());
            i += 2;
        }
        if i < len {
            *dst.add(i) = tmp[i];
        }
    }
}

// =========================================================================
// SSE4.2 kernel (x86-64-v2 & Rust 1.88!) — 4-wide IEEE-754, ZERO FMA!
// =========================================================================

/// SSE4.2 `5A-1a` zero-scatter `I(c)` kernel (`W <= 32, H <= 32`), pure
/// IEEE-754 non-FMA, using 4-wide vectorised segment prep and the exact same
/// 16-column tile boundary (`a0`, `a16`, `dy1`, `ldy`) as `small_scalar`,
/// `small_avx2`, and `small_avx512` (four 4-wide vectors per 16-col tile).
/// Uses inline macros so `x86-64-v2` builds emit zero out-of-line `_mm*` calls.
/// O(n + sum_i r_span_i + width × height).
///
/// # Safety
///
/// CPU must support SSE4.2, plus preconditions of [`draw_small_soa`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn small_sse42(
    px0: *const f32,
    py0: *const f32,
    px1: *const f32,
    py1: *const f32,
    n_segs: usize,
    width: usize,
    height: usize,
    even_odd: bool,
    out: &mut [u8],
    stride: usize,
) {
    let hf = height as f32;
    let wf = width as f32;
    let two_tiles = width > 16;
    let v_zero = _mm_setzero_ps();
    let v_hf = _mm_set1_ps(hf);
    let v_wf = _mm_set1_ps(wf);
    let v_eps = _mm_set1_ps(1e-6);
    let v_veps = _mm_set1_ps(1e-5);
    let v_half = _mm_set1_ps(0.5);
    let v_one = _mm_set1_ps(1.0);
    let v_neg1 = _mm_set1_ps(-1.0);
    let v_two = _mm_set1_ps(2.0);
    let v_255 = _mm_set1_ps(255.0);
    let v_hmax = _mm_set1_epi32((height - 1) as i32);
    let v_abs_mask = _mm_set1_epi32(0x7FFF_FFFF);
    let c0 = _mm_setr_ps(1.0, 2.0, 3.0, 4.0);
    let vc0 = [
        c0,
        _mm_add_ps(c0, _mm_set1_ps(4.0)),
        _mm_add_ps(c0, _mm_set1_ps(8.0)),
        _mm_add_ps(c0, _mm_set1_ps(12.0)),
    ];
    let vc1 = [
        _mm_add_ps(c0, _mm_set1_ps(16.0)),
        _mm_add_ps(c0, _mm_set1_ps(20.0)),
        _mm_add_ps(c0, _mm_set1_ps(24.0)),
        _mm_add_ps(c0, _mm_set1_ps(28.0)),
    ];
    let nq0 = width.min(16).div_ceil(4);
    let nq1 = width.saturating_sub(16).div_ceil(4);

    let mut acc0_u = MaybeUninit::<[[__m128; 4]; 32]>::uninit();
    let mut a0_u = MaybeUninit::<[f32; 32]>::uninit();
    let mut ldy_u = MaybeUninit::<[f32; 32]>::uninit();
    let acc0 = acc0_u.as_mut_ptr().cast::<[__m128; 4]>();
    let a0 = a0_u.as_mut_ptr().cast::<f32>();
    let ldy = ldy_u.as_mut_ptr().cast::<f32>();
    for r in 0..height {
        // SAFETY: `r < height <= 32`.
        unsafe {
            let p = acc0.add(r).cast::<__m128>();
            p.write(v_zero);
            p.add(1).write(v_zero);
            p.add(2).write(v_zero);
            p.add(3).write(v_zero);
            a0.add(r).write(0.0);
            ldy.add(r).write(0.0);
        }
    }

    let mut acc1_u = MaybeUninit::<[[__m128; 4]; 32]>::uninit();
    let mut a16_u = MaybeUninit::<[f32; 32]>::uninit();
    let mut dy1_u = MaybeUninit::<[f32; 32]>::uninit();
    let acc1 = acc1_u.as_mut_ptr().cast::<[__m128; 4]>();
    let a16 = a16_u.as_mut_ptr().cast::<f32>();
    let dy1 = dy1_u.as_mut_ptr().cast::<f32>();
    if two_tiles {
        for r in 0..height {
            // SAFETY: `r < height <= 32`.
            unsafe {
                let p = acc1.add(r).cast::<__m128>();
                p.write(v_zero);
                p.add(1).write(v_zero);
                p.add(2).write(v_zero);
                p.add(3).write(v_zero);
                a16.add(r).write(0.0);
                dy1.add(r).write(0.0);
            }
        }
    }

    macro_rules! deposit_quad {
        ($acc:expr, $vc:expr, $vx0:expr, $vx1:expr, $vdy:expr, $vk:expr) => {{
            let u0 = _mm_max_ps(_mm_sub_ps($vc, $vx0), v_zero);
            let u1 = _mm_max_ps(_mm_sub_ps($vc, $vx1), v_zero);
            let dt = _mm_sub_ps(u0, u1);
            let base = _mm_add_ps(_mm_mul_ps(_mm_min_ps(u0, u1), $vdy), $acc);
            $acc = _mm_add_ps(_mm_mul_ps(_mm_mul_ps(dt, dt), $vk), base);
        }};
    }

    macro_rules! resolve_tile16 {
        ($acc:expr, $vc_left:expr, $d_tile:expr, $l:expr, $has_d_tile:expr, $nq:expr, $dst:expr, $rem_w:expr) => {{
            let v_l = _mm_set1_ps($l);
            let v_d = _mm_set1_ps($d_tile);
            let mut carry = $vc_left;
            let mut tmp = [0u8; 16];
            for q in 0..$nq {
                // SAFETY: caller guarantees `$acc` points to an initialized `[__m128; 4]` and `q < 4`.
                let a = unsafe { *$acc.cast::<__m128>().add(q) };
                let prev = _mm_castsi128_ps(_mm_alignr_epi8::<12>(
                    _mm_castps_si128(a),
                    _mm_castps_si128(_mm_set1_ps(carry)),
                ));
                carry = _mm_cvtss_f32(_mm_shuffle_ps::<0xFF>(a, a));
                let raw = if $has_d_tile {
                    _mm_add_ps(_mm_add_ps(_mm_sub_ps(a, prev), v_d), v_l)
                } else {
                    _mm_add_ps(_mm_sub_ps(a, prev), v_l)
                };
                let cov = if !even_odd {
                    let av = _mm_castsi128_ps(_mm_and_si128(_mm_castps_si128(raw), v_abs_mask));
                    _mm_min_ps(av, v_one)
                } else {
                    let qv = _mm_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
                        _mm_mul_ps(raw, v_half),
                    );
                    let rem = _mm_sub_ps(raw, _mm_mul_ps(qv, v_two));
                    let av = _mm_castsi128_ps(_mm_and_si128(_mm_castps_si128(rem), v_abs_mask));
                    _mm_min_ps(av, v_one)
                };
                let iv = _mm_cvtps_epi32(_mm_mul_ps(cov, v_255));
                let i16s = _mm_packus_epi32(iv, iv);
                let u8s = _mm_packus_epi16(i16s, i16s);
                let packed = _mm_cvtsi128_si32(u8s) as u32;
                // SAFETY: `q < nq <= 4`, so `q * 4 + 4 <= 16`.
                unsafe {
                    tmp.as_mut_ptr()
                        .add(q * 4)
                        .cast::<u32>()
                        .write_unaligned(packed);
                }
            }
            // SAFETY: caller guarantees `$rem_w <= 16` writable bytes at `$dst`.
            unsafe {
                let mut idx = 0usize;
                let dst: *mut u8 = $dst;
                let len: usize = $rem_w;
                if len == 16 {
                    dst.cast::<u64>()
                        .write_unaligned(tmp.as_ptr().cast::<u64>().read_unaligned());
                    dst.add(8)
                        .cast::<u64>()
                        .write_unaligned(tmp.as_ptr().add(8).cast::<u64>().read_unaligned());
                } else {
                    if len >= 8 {
                        dst.cast::<u64>()
                            .write_unaligned(tmp.as_ptr().cast::<u64>().read_unaligned());
                        idx = 8;
                    }
                    if len - idx >= 4 {
                        dst.add(idx)
                            .cast::<u32>()
                            .write_unaligned(tmp.as_ptr().add(idx).cast::<u32>().read_unaligned());
                        idx += 4;
                    }
                    if len - idx >= 2 {
                        dst.add(idx)
                            .cast::<u16>()
                            .write_unaligned(tmp.as_ptr().add(idx).cast::<u16>().read_unaligned());
                        idx += 2;
                    }
                    if idx < len {
                        *dst.add(idx) = tmp[idx];
                    }
                }
            }
        }};
    }

    let mut sx0 = [0.0f32; 4];
    let mut sy0 = [0.0f32; 4];
    let mut sx1 = [0.0f32; 4];
    let mut sy1 = [0.0f32; 4];
    let mut s_slope = [0.0f32; 4];
    let mut s_k = [0.0f32; 4];
    let mut s_sign = [0.0f32; 4];
    let mut s_rs = [0i32; 4];
    let mut s_re = [0i32; 4];
    let mut s_xmin = [0.0f32; 4];

    let mut base = 0usize;
    while base < n_segs {
        let cnt = (n_segs - base).min(4);
        let valid_m: i32 = (1i32 << cnt) - 1;

        let (rx0, ry0, rx1, ry1) = if cnt == 4 {
            // SAFETY: `base + 4 <= n_segs`.
            unsafe {
                (
                    _mm_loadu_ps(px0.add(base)),
                    _mm_loadu_ps(py0.add(base)),
                    _mm_loadu_ps(px1.add(base)),
                    _mm_loadu_ps(py1.add(base)),
                )
            }
        } else {
            let mut tx0 = [0.0f32; 4];
            let mut ty0 = [0.0f32; 4];
            let mut tx1 = [0.0f32; 4];
            let mut ty1 = [0.0f32; 4];
            for l in 0..cnt {
                // SAFETY: `base + l < n_segs`.
                unsafe {
                    tx0[l] = *px0.add(base + l);
                    ty0[l] = *py0.add(base + l);
                    tx1[l] = *px1.add(base + l);
                    ty1[l] = *py1.add(base + l);
                }
            }
            // SAFETY: local 4-element arrays are initialized.
            unsafe {
                (
                    _mm_loadu_ps(tx0.as_ptr()),
                    _mm_loadu_ps(ty0.as_ptr()),
                    _mm_loadu_ps(tx1.as_ptr()),
                    _mm_loadu_ps(ty1.as_ptr()),
                )
            }
        };

        let k_swap = _mm_cmpgt_ps(ry0, ry1);
        let vx0 = _mm_blendv_ps(rx0, rx1, k_swap);
        let vy0 = _mm_blendv_ps(ry0, ry1, k_swap);
        let vx1 = _mm_blendv_ps(rx1, rx0, k_swap);
        let vy1 = _mm_blendv_ps(ry1, ry0, k_swap);
        let vsign = _mm_blendv_ps(v_one, v_neg1, k_swap);

        let vdy = _mm_sub_ps(vy1, vy0);
        let vdx = _mm_sub_ps(vx1, vx0);
        let vabs_dx = _mm_castsi128_ps(_mm_and_si128(_mm_castps_si128(vdx), v_abs_mask));

        let v_fin_in = _mm_and_ps(
            _mm_and_ps(
                _mm_and_ps(_mm_cmpord_ps(rx0, ry0), _mm_cmpord_ps(rx1, ry1)),
                _mm_and_ps(
                    _mm_cmpord_ps(_mm_mul_ps(vdy, v_zero), v_zero),
                    _mm_cmpord_ps(_mm_mul_ps(vdx, v_zero), v_zero),
                ),
            ),
            _mm_and_ps(
                _mm_and_ps(
                    _mm_cmpord_ps(_mm_mul_ps(rx0, v_zero), v_zero),
                    _mm_cmpord_ps(_mm_mul_ps(ry0, v_zero), v_zero),
                ),
                _mm_and_ps(
                    _mm_cmpord_ps(_mm_mul_ps(rx1, v_zero), v_zero),
                    _mm_cmpord_ps(_mm_mul_ps(ry1, v_zero), v_zero),
                ),
            ),
        );
        let v_act = _mm_and_ps(
            v_fin_in,
            _mm_and_ps(
                _mm_cmpge_ps(vdy, v_eps),
                _mm_and_ps(_mm_cmpgt_ps(vy1, v_zero), _mm_cmplt_ps(vy0, v_hf)),
            ),
        );
        let mut act = valid_m & _mm_movemask_ps(v_act);
        if act == 0 {
            base += 4;
            continue;
        }

        // Exact IEEE-754 `f32` division (ZERO `rcp`, ZERO FMA).
        let k_vert = _mm_cmplt_ps(vabs_dx, v_veps);
        let safe_dy = _mm_max_ps(vdy, v_eps);
        let safe_dx = _mm_max_ps(vabs_dx, v_veps);
        let vslope = _mm_div_ps(vdx, safe_dy);
        let vk = _mm_andnot_ps(
            k_vert,
            _mm_div_ps(_mm_mul_ps(_mm_mul_ps(v_half, vsign), vdy), safe_dx),
        );

        let k_top = _mm_cmplt_ps(vy0, v_zero);
        let k_bot = _mm_cmpgt_ps(vy1, v_hf);
        let vcx0 = _mm_blendv_ps(vx0, _mm_sub_ps(vx0, _mm_mul_ps(vy0, vslope)), k_top);
        let vcy0 = _mm_blendv_ps(vy0, v_zero, k_top);
        let vcx1 = _mm_blendv_ps(
            vx1,
            _mm_sub_ps(vx1, _mm_mul_ps(_mm_sub_ps(vy1, v_hf), vslope)),
            k_bot,
        );
        let vcy1 = _mm_blendv_ps(vy1, v_hf, k_bot);

        let v_fin_out = _mm_and_ps(
            _mm_and_ps(
                _mm_cmpord_ps(_mm_mul_ps(vslope, v_zero), v_zero),
                _mm_cmpord_ps(_mm_mul_ps(vk, v_zero), v_zero),
            ),
            _mm_and_ps(
                _mm_cmpord_ps(_mm_mul_ps(vcx0, v_zero), v_zero),
                _mm_cmpord_ps(_mm_mul_ps(vcx1, v_zero), v_zero),
            ),
        );
        let v_xmin = _mm_min_ps(vcx0, vcx1);
        let v_xmax = _mm_max_ps(vcx0, vcx1);
        act &= _mm_movemask_ps(_mm_and_ps(v_fin_out, _mm_cmplt_ps(v_xmin, v_wf)));
        if act == 0 {
            base += 4;
            continue;
        }

        let v_rs = _mm_min_epi32(_mm_cvttps_epi32(vcy0), v_hmax);
        let v_re = _mm_min_epi32(
            _mm_cvttps_epi32(_mm_max_ps(_mm_sub_ps(vcy1, v_eps), vcy0)),
            v_hmax,
        );
        let m_left = _mm_movemask_ps(_mm_cmple_ps(v_xmax, v_zero));
        let m_vert = _mm_movemask_ps(k_vert);

        // SAFETY: all destination arrays have length 4.
        unsafe {
            _mm_storeu_ps(sx0.as_mut_ptr(), vcx0);
            _mm_storeu_ps(sy0.as_mut_ptr(), vcy0);
            _mm_storeu_ps(sx1.as_mut_ptr(), vcx1);
            _mm_storeu_ps(sy1.as_mut_ptr(), vcy1);
            _mm_storeu_ps(s_slope.as_mut_ptr(), vslope);
            _mm_storeu_ps(s_k.as_mut_ptr(), vk);
            _mm_storeu_ps(s_sign.as_mut_ptr(), vsign);
            _mm_storeu_si128(s_rs.as_mut_ptr().cast(), v_rs);
            _mm_storeu_si128(s_re.as_mut_ptr().cast(), v_re);
            _mm_storeu_ps(s_xmin.as_mut_ptr(), v_xmin);
        }

        // Process active lanes strictly in input order `0..cnt`.
        while act != 0 {
            let lane = act.trailing_zeros() as usize;
            act &= act - 1;
            let bit = 1i32 << lane;

            let x0 = sx0[lane];
            let y0 = sy0[lane];
            let x1 = sx1[lane];
            let y1 = sy1[lane];
            let slope = s_slope[lane];
            let k = s_k[lane];
            let sign = s_sign[lane];
            let rs_i = s_rs[lane];
            let re_i = s_re[lane];
            let rs = rs_i as usize;
            let re = re_i as usize;
            let x_min = s_xmin[lane];

            if (m_left & bit) != 0 {
                // SAFETY: `rs <= re < height <= 32`.
                unsafe {
                    if rs == re {
                        *ldy.add(rs) += (y1 - y0) * sign;
                    } else {
                        *ldy.add(rs) += ((rs_i + 1) as f32 - y0) * sign;
                        for r in (rs + 1)..re {
                            *ldy.add(r) += sign;
                        }
                        *ldy.add(re) += (y1 - re_i as f32) * sign;
                    }
                }
                continue;
            }

            if (m_vert & bit) != 0 {
                let in_t0 = !two_tiles || x0 < 16.0;
                let vx = _mm_set1_ps(x0);
                let (vc, acc, nq) = if in_t0 {
                    (&vc0, acc0, nq0)
                } else {
                    (&vc1, acc1, nq1)
                };
                let u = [
                    _mm_max_ps(_mm_sub_ps(vc[0], vx), v_zero),
                    _mm_max_ps(_mm_sub_ps(vc[1], vx), v_zero),
                    _mm_max_ps(_mm_sub_ps(vc[2], vx), v_zero),
                    _mm_max_ps(_mm_sub_ps(vc[3], vx), v_zero),
                ];
                if rs == re {
                    let dy = (y1 - y0) * sign;
                    let vdy = _mm_set1_ps(dy);
                    for (q, &uq) in u.iter().enumerate().take(nq) {
                        // SAFETY: `rs < height`, `q < nq <= 4`.
                        unsafe {
                            let pa = acc.add(rs).cast::<__m128>().add(q);
                            *pa = _mm_add_ps(_mm_mul_ps(uq, vdy), *pa);
                        }
                    }
                    if in_t0 {
                        // SAFETY: `rs < height`.
                        unsafe {
                            if x0 < 0.0 {
                                *a0.add(rs) += dy * (-x0);
                            }
                            if two_tiles {
                                *dy1.add(rs) += dy;
                            }
                        }
                    }
                } else {
                    let dy_t = ((rs_i + 1) as f32 - y0) * sign;
                    let dy_b = (y1 - re_i as f32) * sign;
                    let vdyt = _mm_set1_ps(dy_t);
                    let vdyb = _mm_set1_ps(dy_b);
                    let sign_pos = sign > 0.0;
                    for (q, &uq) in u.iter().enumerate().take(nq) {
                        // SAFETY: `rs <= re < height`, `q < nq <= 4`.
                        unsafe {
                            let ps = acc.add(rs).cast::<__m128>().add(q);
                            *ps = _mm_add_ps(_mm_mul_ps(uq, vdyt), *ps);
                            for r in (rs + 1)..re {
                                let pr = acc.add(r).cast::<__m128>().add(q);
                                *pr = if sign_pos {
                                    _mm_add_ps(*pr, uq)
                                } else {
                                    _mm_sub_ps(*pr, uq)
                                };
                            }
                            let pe = acc.add(re).cast::<__m128>().add(q);
                            *pe = _mm_add_ps(_mm_mul_ps(uq, vdyb), *pe);
                        }
                    }
                    if in_t0 {
                        // SAFETY: `rs <= re < height`.
                        unsafe {
                            if x0 < 0.0 {
                                let l0 = -x0;
                                *a0.add(rs) += dy_t * l0;
                                for r in (rs + 1)..re {
                                    *a0.add(r) += sign * l0;
                                }
                                *a0.add(re) += dy_b * l0;
                            }
                            if two_tiles {
                                *dy1.add(rs) += dy_t;
                                for r in (rs + 1)..re {
                                    *dy1.add(r) += sign;
                                }
                                *dy1.add(re) += dy_b;
                            }
                        }
                    }
                }
                continue;
            }

            if !two_tiles {
                let vk_s = _mm_set1_ps(k);
                if rs == re {
                    let dy = (y1 - y0) * sign;
                    let vdy = _mm_set1_ps(dy);
                    let vx0 = _mm_set1_ps(x0);
                    let vx1 = _mm_set1_ps(x1);
                    for (q, &vcq) in vc0.iter().enumerate().take(nq0) {
                        // SAFETY: `rs < height`, `q < nq0 <= 4`.
                        unsafe {
                            let pa = acc0.add(rs).cast::<__m128>().add(q);
                            deposit_quad!(*pa, vcq, vx0, vx1, vdy, vk_s);
                        }
                    }
                    if x_min < 0.0 {
                        // SAFETY: `rs < height`.
                        unsafe { *a0.add(rs) += eval_i_scalar(0.0, x0, x1, dy, k) };
                    }
                } else {
                    let ny0 = (rs_i + 1) as f32;
                    let nx0 = mul_add_ieee(ny0 - y0, slope, x0);
                    let dy0 = (ny0 - y0) * sign;
                    let dy_e = (y1 - re_i as f32) * sign;
                    let vdy0 = _mm_set1_ps(dy0);
                    let vdye = _mm_set1_ps(dy_e);
                    let vx0 = _mm_set1_ps(x0);
                    let vnx0 = _mm_set1_ps(nx0);
                    let vx1 = _mm_set1_ps(x1);
                    let v_slope = _mm_set1_ps(slope);
                    let slope_pos = slope >= 0.0;
                    let sign_pos = sign > 0.0;

                    // Loop `q` outside `r` so each quad stays in registers
                    // across all interior rows.
                    for (q, &vcq) in vc0.iter().enumerate().take(nq0) {
                        let mut uq = _mm_max_ps(_mm_sub_ps(vcq, vx0), v_zero);
                        let mut dq = _mm_sub_ps(vcq, vnx0);
                        let mut unq = _mm_max_ps(dq, v_zero);
                        let dt0 = _mm_sub_ps(uq, unq);
                        // SAFETY: `rs <= re < height`, `q < nq0 <= 4`.
                        unsafe {
                            let ps = acc0.add(rs).cast::<__m128>().add(q);
                            let base0 = _mm_add_ps(_mm_mul_ps(_mm_min_ps(uq, unq), vdy0), *ps);
                            *ps = _mm_add_ps(_mm_mul_ps(_mm_mul_ps(dt0, dt0), vk_s), base0);
                            uq = unq;
                            for r in (rs + 1)..re {
                                dq = _mm_sub_ps(dq, v_slope);
                                unq = _mm_max_ps(dq, v_zero);
                                let dt = _mm_sub_ps(uq, unq);
                                let um = if slope_pos { unq } else { uq };
                                let pr = acc0.add(r).cast::<__m128>().add(q);
                                let ar = if sign_pos {
                                    _mm_add_ps(*pr, um)
                                } else {
                                    _mm_sub_ps(*pr, um)
                                };
                                *pr = _mm_add_ps(_mm_mul_ps(_mm_mul_ps(dt, dt), vk_s), ar);
                                uq = unq;
                            }
                            let une = _mm_max_ps(_mm_sub_ps(vcq, vx1), v_zero);
                            let dte = _mm_sub_ps(uq, une);
                            let pe = acc0.add(re).cast::<__m128>().add(q);
                            let ae = _mm_add_ps(_mm_mul_ps(_mm_min_ps(uq, une), vdye), *pe);
                            *pe = _mm_add_ps(_mm_mul_ps(_mm_mul_ps(dte, dte), vk_s), ae);
                        }
                    }

                    if x_min < 0.0 {
                        // SAFETY: `rs <= re < height`.
                        unsafe {
                            if x0 < 0.0 || nx0 < 0.0 {
                                *a0.add(rs) += eval_i_scalar(0.0, x0, nx0, dy0, k);
                            }
                            let mut cx = nx0;
                            for r in (rs + 1)..re {
                                let nx = cx + slope;
                                if cx < 0.0 || nx < 0.0 {
                                    *a0.add(r) += eval_i_scalar(0.0, cx, nx, sign, k);
                                }
                                cx = nx;
                            }
                            if cx < 0.0 || x1 < 0.0 {
                                *a0.add(re) += eval_i_scalar(0.0, cx, x1, dy_e, k);
                            }
                        }
                    }
                }
            } else {
                let vk_s = _mm_set1_ps(k);
                let mut cy = y0;
                let mut cx = x0;
                for r in rs..=re {
                    let ny = if r == re { y1 } else { (r + 1) as f32 };
                    let nx = if r == re {
                        x1
                    } else {
                        mul_add_ieee(ny - y0, slope, x0)
                    };
                    let dy = (ny - cy) * sign;
                    let rl = cx.min(nx);
                    let rh = cx.max(nx);
                    // SAFETY: `r < height` and `two_tiles` initialized `acc1`/`a16`/`dy1`.
                    unsafe {
                        if rh <= 0.0 {
                            *ldy.add(r) += dy;
                        } else if rh <= 16.0 {
                            let vdy = _mm_set1_ps(dy);
                            let vx0 = _mm_set1_ps(cx);
                            let vx1 = _mm_set1_ps(nx);
                            for (q, &vcq) in vc0.iter().enumerate() {
                                let pa = acc0.add(r).cast::<__m128>().add(q);
                                deposit_quad!(*pa, vcq, vx0, vx1, vdy, vk_s);
                            }
                            if rl < 0.0 {
                                *a0.add(r) += eval_i_scalar(0.0, cx, nx, dy, k);
                            }
                            *dy1.add(r) += dy;
                        } else if rl >= 16.0 {
                            if rl < wf {
                                let vdy = _mm_set1_ps(dy);
                                let vx0 = _mm_set1_ps(cx);
                                let vx1 = _mm_set1_ps(nx);
                                for (q, &vcq) in vc1.iter().enumerate().take(nq1) {
                                    let pa = acc1.add(r).cast::<__m128>().add(q);
                                    deposit_quad!(*pa, vcq, vx0, vx1, vdy, vk_s);
                                }
                            }
                        } else {
                            let vdy = _mm_set1_ps(dy);
                            let vx0 = _mm_set1_ps(cx);
                            let vx1 = _mm_set1_ps(nx);
                            for (q, &vcq) in vc0.iter().enumerate() {
                                let pa = acc0.add(r).cast::<__m128>().add(q);
                                deposit_quad!(*pa, vcq, vx0, vx1, vdy, vk_s);
                            }
                            for (q, &vcq) in vc1.iter().enumerate().take(nq1) {
                                let pa = acc1.add(r).cast::<__m128>().add(q);
                                deposit_quad!(*pa, vcq, vx0, vx1, vdy, vk_s);
                            }
                            if rl < 0.0 {
                                *a0.add(r) += eval_i_scalar(0.0, cx, nx, dy, k);
                            }
                            *a16.add(r) += eval_i_scalar(16.0, cx, nx, dy, k);
                        }
                    }
                    cx = nx;
                    cy = ny;
                }
            }
        }
        base += 4;
    }

    for r in 0..height {
        // SAFETY: `r < height` and caller guarantees `out.len() >= (height - 1) * stride + width`.
        let (l, a0_r, row_ptr, p_acc0) = unsafe {
            (
                *ldy.add(r),
                *a0.add(r),
                out.as_mut_ptr().add(r * stride),
                acc0.add(r),
            )
        };
        resolve_tile16!(p_acc0, a0_r, 0.0, l, false, nq0, row_ptr, width.min(16));
        if two_tiles {
            // SAFETY: `two_tiles` guarantees `width > 16` and `acc1`/`a16`/`dy1` initialized.
            let (d1, a16_r, dst1, p_acc1) =
                unsafe { (*dy1.add(r), *a16.add(r), row_ptr.add(16), acc1.add(r)) };
            resolve_tile16!(p_acc1, a16_r, d1, l, true, nq1, dst1, width - 16);
        }
    }
}

// =========================================================================
// AVX2 kernels (x86-64-v2/v3 & Rust 1.88!) — 8-wide IEEE-754, ZERO FMA!
// =========================================================================

/// Deposits one segment row piece into an 8-column AVX2 accumulator using
/// pure IEEE-754 non-FMA arithmetic. O(1).
///
/// # Safety
///
/// CPU must support AVX2 and `acc` must point to a valid writable `__m256`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn deposit_row_avx2(acc: *mut __m256, vc: __m256, x0: f32, x1: f32, dy: f32, k: f32) {
    let v_zero = _mm256_setzero_ps();
    let u0 = _mm256_max_ps(_mm256_sub_ps(vc, _mm256_set1_ps(x0)), v_zero);
    let u1 = _mm256_max_ps(_mm256_sub_ps(vc, _mm256_set1_ps(x1)), v_zero);
    let dt = _mm256_sub_ps(u0, u1);
    // SAFETY: caller ensures `acc` points to a valid accumulator vector.
    unsafe {
        let base = _mm256_add_ps(
            _mm256_mul_ps(_mm256_min_ps(u0, u1), _mm256_set1_ps(dy)),
            *acc,
        );
        *acc = _mm256_add_ps(
            _mm256_mul_ps(_mm256_mul_ps(dt, dt), _mm256_set1_ps(k)),
            base,
        );
    }
}

/// Converts 8 accumulated AVX2 coverage values into packed `u8` bytes. O(1).
///
/// # Safety
///
/// CPU must support AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn cov_to_u8_avx2(raw: __m256, even_odd: bool) -> __m128i {
    let v_one = _mm256_set1_ps(1.0);
    let v_255 = _mm256_set1_ps(255.0);
    let v_abs_mask = _mm256_set1_epi32(0x7FFF_FFFF);
    let abs_ps = |v: __m256| -> __m256 {
        _mm256_castsi256_ps(_mm256_and_si256(_mm256_castps_si256(v), v_abs_mask))
    };
    let cov = if !even_odd {
        _mm256_min_ps(abs_ps(raw), v_one)
    } else {
        let v_half = _mm256_set1_ps(0.5);
        let v_two = _mm256_set1_ps(2.0);
        let q = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
            _mm256_mul_ps(raw, v_half),
        );
        let rem = _mm256_sub_ps(raw, _mm256_mul_ps(q, v_two));
        _mm256_min_ps(abs_ps(rem), v_one)
    };
    let i = _mm256_cvtps_epi32(_mm256_mul_ps(cov, v_255));
    let lo = _mm256_castsi256_si128(i);
    let hi = _mm256_extracti128_si256::<1>(i);
    let i16s = _mm_packus_epi32(lo, hi);
    _mm_packus_epi16(i16s, i16s)
}

/// Resolves an 8-column AVX2 cumulative integral tile via finite difference. O(1).
///
/// # Safety
///
/// CPU must support AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn resolve_tile8_avx2(a: __m256, left_val: f32, ldy: f32, even_odd: bool) -> __m128i {
    let carry = _mm256_set1_ps(left_val);
    let lo_hi = _mm256_permute2f128_ps::<0x03>(a, carry);
    let prev = _mm256_castsi256_ps(_mm256_alignr_epi8::<12>(
        _mm256_castps_si256(a),
        _mm256_castps_si256(lo_hi),
    ));
    let raw = _mm256_add_ps(_mm256_sub_ps(a, prev), _mm256_set1_ps(ldy));
    // SAFETY: caller guarantees AVX2 support.
    unsafe { cov_to_u8_avx2(raw, even_odd) }
}

/// AVX2 `5A-1a` zero-scatter `I(c)` kernel (`W <= 32, H <= 32`), pure IEEE-754
/// non-FMA, using the exact same 16-column tile boundary (`a0`, `a16`, `dy1`,
/// `ldy`) as `small_scalar` and `small_avx512` (two 8-wide vectors per 16-col tile).
/// O(n + sum_i r_span_i + width × height).
///
/// # Safety
///
/// CPU must support AVX2, plus preconditions of [`draw_small_soa`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn small_avx2(
    px0: *const f32,
    py0: *const f32,
    px1: *const f32,
    py1: *const f32,
    n_segs: usize,
    width: usize,
    height: usize,
    even_odd: bool,
    out: &mut [u8],
    stride: usize,
) {
    let hf = height as f32;
    let wf = width as f32;
    let hmax = (height - 1) as i32;
    let two_tiles = width > 16;
    let v_zero = _mm256_setzero_ps();
    let base_c = _mm256_setr_ps(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0);
    let vc0_lo = base_c;
    let vc0_hi = _mm256_add_ps(base_c, _mm256_set1_ps(8.0));
    let vc1_lo = _mm256_add_ps(base_c, _mm256_set1_ps(16.0));
    let vc1_hi = _mm256_add_ps(base_c, _mm256_set1_ps(24.0));

    let mut acc0_lo = [v_zero; 32];
    let mut acc0_hi = [v_zero; 32];
    let mut acc1_lo = [v_zero; 32];
    let mut acc1_hi = [v_zero; 32];
    let mut a0 = [0.0f32; 32];
    let mut a16 = [0.0f32; 32];
    let mut dy1 = [0.0f32; 32];
    let mut ldy = [0.0f32; 32];

    for i in 0..n_segs {
        // SAFETY: `i < n_segs` is guaranteed by caller.
        let (rx0, ry0, rx1, ry1) = unsafe { (*px0.add(i), *py0.add(i), *px1.add(i), *py1.add(i)) };
        let Some((x0, y0, x1, y1, slope, k, sign, rs_i, re_i, is_vert)) =
            prep_small_one(rx0, ry0, rx1, ry1, hf, hmax)
        else {
            continue;
        };
        let rs = rs_i as usize;
        let re = re_i as usize;
        let x_min = x0.min(x1);
        let x_max = x0.max(x1);
        if x_min >= wf {
            continue;
        }
        if x_max <= 0.0 {
            if rs == re {
                ldy[rs] += (y1 - y0) * sign;
            } else {
                ldy[rs] += ((rs + 1) as f32 - y0) * sign;
                for dy_r in &mut ldy[rs + 1..re] {
                    *dy_r += sign;
                }
                ldy[re] += (y1 - re as f32) * sign;
            }
            continue;
        }

        if is_vert {
            let in_t0 = !two_tiles || x0 < 16.0;
            let vx = _mm256_set1_ps(x0);
            let (u_lo, u_hi) = if in_t0 {
                (
                    _mm256_max_ps(_mm256_sub_ps(vc0_lo, vx), v_zero),
                    _mm256_max_ps(_mm256_sub_ps(vc0_hi, vx), v_zero),
                )
            } else {
                (
                    _mm256_max_ps(_mm256_sub_ps(vc1_lo, vx), v_zero),
                    _mm256_max_ps(_mm256_sub_ps(vc1_hi, vx), v_zero),
                )
            };
            let (t_lo, t_hi) = if in_t0 {
                (&mut acc0_lo, &mut acc0_hi)
            } else {
                (&mut acc1_lo, &mut acc1_hi)
            };
            if rs == re {
                let dy = (y1 - y0) * sign;
                let vdy = _mm256_set1_ps(dy);
                t_lo[rs] = _mm256_add_ps(_mm256_mul_ps(u_lo, vdy), t_lo[rs]);
                t_hi[rs] = _mm256_add_ps(_mm256_mul_ps(u_hi, vdy), t_hi[rs]);
                if in_t0 {
                    if x0 < 0.0 {
                        a0[rs] += dy * (-x0);
                    }
                    if two_tiles {
                        dy1[rs] += dy;
                    }
                }
            } else {
                let dy_t = ((rs + 1) as f32 - y0) * sign;
                let dy_b = (y1 - re as f32) * sign;
                let vdyt = _mm256_set1_ps(dy_t);
                let vdyb = _mm256_set1_ps(dy_b);
                t_lo[rs] = _mm256_add_ps(_mm256_mul_ps(u_lo, vdyt), t_lo[rs]);
                t_hi[rs] = _mm256_add_ps(_mm256_mul_ps(u_hi, vdyt), t_hi[rs]);
                if rs + 1 < re {
                    let sign_pos = sign > 0.0;
                    for r in (rs + 1)..re {
                        t_lo[r] = if sign_pos {
                            _mm256_add_ps(t_lo[r], u_lo)
                        } else {
                            _mm256_sub_ps(t_lo[r], u_lo)
                        };
                        t_hi[r] = if sign_pos {
                            _mm256_add_ps(t_hi[r], u_hi)
                        } else {
                            _mm256_sub_ps(t_hi[r], u_hi)
                        };
                    }
                }
                t_lo[re] = _mm256_add_ps(_mm256_mul_ps(u_lo, vdyb), t_lo[re]);
                t_hi[re] = _mm256_add_ps(_mm256_mul_ps(u_hi, vdyb), t_hi[re]);
                if in_t0 {
                    if x0 < 0.0 {
                        let l0 = -x0;
                        a0[rs] += dy_t * l0;
                        for a in &mut a0[rs + 1..re] {
                            *a += sign * l0;
                        }
                        a0[re] += dy_b * l0;
                    }
                    if two_tiles {
                        dy1[rs] += dy_t;
                        for d in &mut dy1[rs + 1..re] {
                            *d += sign;
                        }
                        dy1[re] += dy_b;
                    }
                }
            }
            continue;
        }

        if !two_tiles {
            if rs == re {
                let dy = (y1 - y0) * sign;
                // SAFETY: AVX2 supported; `rs < 32`.
                unsafe {
                    deposit_row_avx2(&mut acc0_lo[rs], vc0_lo, x0, x1, dy, k);
                    deposit_row_avx2(&mut acc0_hi[rs], vc0_hi, x0, x1, dy, k);
                }
                if x_min < 0.0 {
                    a0[rs] += eval_i_scalar(0.0, x0, x1, dy, k);
                }
            } else {
                let v_k = _mm256_set1_ps(k);
                let ny0 = (rs + 1) as f32;
                let nx0 = mul_add_ieee(ny0 - y0, slope, x0);
                let dy0 = (ny0 - y0) * sign;
                let vdy0 = _mm256_set1_ps(dy0);
                let mut ulo = _mm256_max_ps(_mm256_sub_ps(vc0_lo, _mm256_set1_ps(x0)), v_zero);
                let mut dlo = _mm256_sub_ps(vc0_lo, _mm256_set1_ps(nx0));
                let mut unlo = _mm256_max_ps(dlo, v_zero);
                let dtlo = _mm256_sub_ps(ulo, unlo);
                let alo = _mm256_add_ps(_mm256_mul_ps(_mm256_min_ps(ulo, unlo), vdy0), acc0_lo[rs]);
                acc0_lo[rs] = _mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(dtlo, dtlo), v_k), alo);

                let mut uhi = _mm256_max_ps(_mm256_sub_ps(vc0_hi, _mm256_set1_ps(x0)), v_zero);
                let mut dhi = _mm256_sub_ps(vc0_hi, _mm256_set1_ps(nx0));
                let mut unhi = _mm256_max_ps(dhi, v_zero);
                let dthi = _mm256_sub_ps(uhi, unhi);
                let ahi = _mm256_add_ps(_mm256_mul_ps(_mm256_min_ps(uhi, unhi), vdy0), acc0_hi[rs]);
                acc0_hi[rs] = _mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(dthi, dthi), v_k), ahi);

                let neg = x_min < 0.0;
                if neg && (x0 < 0.0 || nx0 < 0.0) {
                    a0[rs] += eval_i_scalar(0.0, x0, nx0, dy0, k);
                }
                let mut cx = nx0;
                ulo = unlo;
                uhi = unhi;
                if rs + 1 < re {
                    let v_slope = _mm256_set1_ps(slope);
                    let slope_pos = slope >= 0.0;
                    let sign_pos = sign > 0.0;
                    for r in (rs + 1)..re {
                        dlo = _mm256_sub_ps(dlo, v_slope);
                        unlo = _mm256_max_ps(dlo, v_zero);
                        let dt_l = _mm256_sub_ps(ulo, unlo);
                        let um_l = if slope_pos { unlo } else { ulo };
                        let ar_l = if sign_pos {
                            _mm256_add_ps(acc0_lo[r], um_l)
                        } else {
                            _mm256_sub_ps(acc0_lo[r], um_l)
                        };
                        acc0_lo[r] =
                            _mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(dt_l, dt_l), v_k), ar_l);
                        ulo = unlo;

                        dhi = _mm256_sub_ps(dhi, v_slope);
                        unhi = _mm256_max_ps(dhi, v_zero);
                        let dt_h = _mm256_sub_ps(uhi, unhi);
                        let um_h = if slope_pos { unhi } else { uhi };
                        let ar_h = if sign_pos {
                            _mm256_add_ps(acc0_hi[r], um_h)
                        } else {
                            _mm256_sub_ps(acc0_hi[r], um_h)
                        };
                        acc0_hi[r] =
                            _mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(dt_h, dt_h), v_k), ar_h);
                        uhi = unhi;

                        if neg {
                            let nx = cx + slope;
                            if cx < 0.0 || nx < 0.0 {
                                a0[r] += eval_i_scalar(0.0, cx, nx, sign, k);
                            }
                            cx = nx;
                        }
                    }
                }
                let dy_e = (y1 - re as f32) * sign;
                let vdye = _mm256_set1_ps(dy_e);
                unlo = _mm256_max_ps(_mm256_sub_ps(vc0_lo, _mm256_set1_ps(x1)), v_zero);
                let dt_le = _mm256_sub_ps(ulo, unlo);
                let ae_l =
                    _mm256_add_ps(_mm256_mul_ps(_mm256_min_ps(ulo, unlo), vdye), acc0_lo[re]);
                acc0_lo[re] = _mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(dt_le, dt_le), v_k), ae_l);

                unhi = _mm256_max_ps(_mm256_sub_ps(vc0_hi, _mm256_set1_ps(x1)), v_zero);
                let dt_he = _mm256_sub_ps(uhi, unhi);
                let ae_h =
                    _mm256_add_ps(_mm256_mul_ps(_mm256_min_ps(uhi, unhi), vdye), acc0_hi[re]);
                acc0_hi[re] = _mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(dt_he, dt_he), v_k), ae_h);

                if neg && (cx < 0.0 || x1 < 0.0) {
                    a0[re] += eval_i_scalar(0.0, cx, x1, dy_e, k);
                }
            }
        } else {
            let mut cy = y0;
            let mut cx = x0;
            for r in rs..=re {
                let ny = if r == re { y1 } else { (r + 1) as f32 };
                let nx = if r == re {
                    x1
                } else {
                    mul_add_ieee(ny - y0, slope, x0)
                };
                let dy = (ny - cy) * sign;
                let rl = cx.min(nx);
                let rh = cx.max(nx);
                if rh <= 0.0 {
                    ldy[r] += dy;
                } else if rh <= 16.0 {
                    // SAFETY: AVX2 supported; `r < 32`.
                    unsafe {
                        deposit_row_avx2(&mut acc0_lo[r], vc0_lo, cx, nx, dy, k);
                        deposit_row_avx2(&mut acc0_hi[r], vc0_hi, cx, nx, dy, k);
                    }
                    if rl < 0.0 {
                        a0[r] += eval_i_scalar(0.0, cx, nx, dy, k);
                    }
                    dy1[r] += dy;
                } else if rl >= 16.0 {
                    if rl < wf {
                        // SAFETY: AVX2 supported; `r < 32`.
                        unsafe {
                            deposit_row_avx2(&mut acc1_lo[r], vc1_lo, cx, nx, dy, k);
                            deposit_row_avx2(&mut acc1_hi[r], vc1_hi, cx, nx, dy, k);
                        }
                    }
                } else {
                    // SAFETY: AVX2 supported; `r < 32`.
                    unsafe {
                        deposit_row_avx2(&mut acc0_lo[r], vc0_lo, cx, nx, dy, k);
                        deposit_row_avx2(&mut acc0_hi[r], vc0_hi, cx, nx, dy, k);
                        deposit_row_avx2(&mut acc1_lo[r], vc1_lo, cx, nx, dy, k);
                        deposit_row_avx2(&mut acc1_hi[r], vc1_hi, cx, nx, dy, k);
                    }
                    if rl < 0.0 {
                        a0[r] += eval_i_scalar(0.0, cx, nx, dy, k);
                    }
                    a16[r] += eval_i_scalar(16.0, cx, nx, dy, k);
                }
                cx = nx;
                cy = ny;
            }
        }
    }

    for r in 0..height {
        let l = ldy[r];
        // SAFETY: `r < height` and caller guarantees `out.len() >= (height - 1) * stride + width`.
        let row_ptr = unsafe { out.as_mut_ptr().add(r * stride) };
        let c0_last = _mm_cvtss_f32(_mm_shuffle_ps::<0xFF>(
            _mm256_extractf128_ps::<1>(acc0_lo[r]),
            _mm256_extractf128_ps::<1>(acc0_lo[r]),
        ));
        // SAFETY: AVX2 supported; row holds `width` writable bytes.
        unsafe {
            let b0_lo = resolve_tile8_avx2(acc0_lo[r], a0[r], l, even_odd);
            store_prefix_u8(row_ptr, b0_lo, width.min(8));
            if width > 8 {
                let b0_hi = resolve_tile8_avx2(acc0_hi[r], c0_last, l, even_odd);
                store_prefix_u8(row_ptr.add(8), b0_hi, (width - 8).min(8));
            }
            if two_tiles {
                let d1 = dy1[r];
                let c1_last = _mm_cvtss_f32(_mm_shuffle_ps::<0xFF>(
                    _mm256_extractf128_ps::<1>(acc1_lo[r]),
                    _mm256_extractf128_ps::<1>(acc1_lo[r]),
                ));
                let carry_lo = _mm256_set1_ps(a16[r]);
                let lo_hi0 = _mm256_permute2f128_ps::<0x03>(acc1_lo[r], carry_lo);
                let prev1_lo = _mm256_castsi256_ps(_mm256_alignr_epi8::<12>(
                    _mm256_castps_si256(acc1_lo[r]),
                    _mm256_castps_si256(lo_hi0),
                ));
                let raw1_lo = _mm256_add_ps(
                    _mm256_add_ps(_mm256_sub_ps(acc1_lo[r], prev1_lo), _mm256_set1_ps(d1)),
                    _mm256_set1_ps(l),
                );
                let b1_lo = cov_to_u8_avx2(raw1_lo, even_odd);
                store_prefix_u8(row_ptr.add(16), b1_lo, (width - 16).min(8));
                if width > 24 {
                    let carry_hi = _mm256_set1_ps(c1_last);
                    let lo_hi1 = _mm256_permute2f128_ps::<0x03>(acc1_hi[r], carry_hi);
                    let prev1_hi = _mm256_castsi256_ps(_mm256_alignr_epi8::<12>(
                        _mm256_castps_si256(acc1_hi[r]),
                        _mm256_castps_si256(lo_hi1),
                    ));
                    let raw1_hi = _mm256_add_ps(
                        _mm256_add_ps(_mm256_sub_ps(acc1_hi[r], prev1_hi), _mm256_set1_ps(d1)),
                        _mm256_set1_ps(l),
                    );
                    let b1_hi = cov_to_u8_avx2(raw1_hi, even_odd);
                    store_prefix_u8(row_ptr.add(24), b1_hi, (width - 24).min(8));
                }
            }
        }
    }
}

// =========================================================================
// AVX-512 kernels (`has_avx512`, `avx512f,avx512bw,avx512vl`) — ZERO FMA!
// =========================================================================

/// Returns the 16 column knot positions `base + [1..=16]`. O(1).
///
/// # Safety
///
/// CPU must support `avx512f`, `avx512bw`, and `avx512vl`.
#[cfg(all(target_arch = "x86_64", has_avx512))]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[allow(clippy::incompatible_msrv)]
#[inline]
unsafe fn load_vc16_avx512(base: f32) -> __m512 {
    _mm512_add_ps(
        _mm512_set1_ps(base),
        _mm512_setr_ps(
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
        ),
    )
}

/// Converts 16 accumulated AVX-512 coverage values into packed `u8` bytes. O(1).
///
/// # Safety
///
/// CPU must support `avx512f`, `avx512bw`, and `avx512vl`.
#[cfg(all(target_arch = "x86_64", has_avx512))]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[allow(clippy::incompatible_msrv)]
#[inline]
unsafe fn cov_to_u8_avx512(raw: __m512, even_odd: bool) -> __m128i {
    let v_one = _mm512_set1_ps(1.0);
    let v_255 = _mm512_set1_ps(255.0);
    let v_abs_mask = _mm512_set1_epi32(0x7FFF_FFFF);
    let abs_ps = |v: __m512| -> __m512 {
        _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), v_abs_mask))
    };
    let cov = if !even_odd {
        _mm512_min_ps(abs_ps(raw), v_one)
    } else {
        let v_half = _mm512_set1_ps(0.5);
        let v_two = _mm512_set1_ps(2.0);
        let q = _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
            _mm512_mul_ps(raw, v_half),
        );
        let rem = _mm512_sub_ps(raw, _mm512_mul_ps(q, v_two));
        _mm512_min_ps(abs_ps(rem), v_one)
    };
    _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(cov, v_255)))
}

/// Deposits one segment row piece into a 16-column AVX-512 accumulator using
/// pure IEEE-754 non-FMA arithmetic. O(1).
///
/// # Safety
///
/// CPU must support `avx512f`, `avx512bw`, and `avx512vl`, and `acc` must
/// point to a valid writable `__m512`.
#[cfg(all(target_arch = "x86_64", has_avx512))]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[allow(clippy::incompatible_msrv)]
#[inline]
unsafe fn deposit_row_avx512(acc: *mut __m512, vc: __m512, x0: f32, x1: f32, dy: f32, k: f32) {
    let v_zero = _mm512_setzero_ps();
    let u0 = _mm512_max_ps(_mm512_sub_ps(vc, _mm512_set1_ps(x0)), v_zero);
    let u1 = _mm512_max_ps(_mm512_sub_ps(vc, _mm512_set1_ps(x1)), v_zero);
    let dt = _mm512_sub_ps(u0, u1);
    // SAFETY: caller ensures `acc` points to a valid accumulator vector.
    unsafe {
        let base = _mm512_add_ps(
            _mm512_mul_ps(_mm512_min_ps(u0, u1), _mm512_set1_ps(dy)),
            *acc,
        );
        *acc = _mm512_add_ps(
            _mm512_mul_ps(_mm512_mul_ps(dt, dt), _mm512_set1_ps(k)),
            base,
        );
    }
}

/// AVX-512 `5A-1a` zero-scatter `I(c)` kernel (`W <= 32, H <= 32`), pure
/// IEEE-754 non-FMA. O(n + sum_i r_span_i + width × height).
///
/// # Safety
///
/// CPU must support `avx512f`, `avx512bw`, and `avx512vl`, plus preconditions
/// of [`draw_small_soa`].
#[cfg(all(target_arch = "x86_64", has_avx512))]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[allow(clippy::too_many_arguments, clippy::incompatible_msrv)]
unsafe fn small_avx512(
    px0: *const f32,
    py0: *const f32,
    px1: *const f32,
    py1: *const f32,
    n_segs: usize,
    width: usize,
    height: usize,
    even_odd: bool,
    out: &mut [u8],
    stride: usize,
) {
    // SAFETY: CPU feature precondition guarantees AVX-512 support.
    let vc0 = unsafe { load_vc16_avx512(0.0) };
    let v_zero = _mm512_setzero_ps();
    let v_hf = _mm512_set1_ps(height as f32);
    let v_wf = _mm512_set1_ps(width as f32);
    let v_eps = _mm512_set1_ps(1e-6);
    let v_veps = _mm512_set1_ps(1e-5);
    let v_half = _mm512_set1_ps(0.5);
    let v_one = _mm512_set1_ps(1.0);
    let v_neg1 = _mm512_set1_ps(-1.0);
    let v_hmax = _mm512_set1_epi32((height - 1) as i32);
    let v_abs_mask = _mm512_set1_epi32(0x7FFF_FFFF);
    let wf = width as f32;

    let mut acc0_u = MaybeUninit::<[__m512; 32]>::uninit();
    let mut a0_u = MaybeUninit::<[f32; 32]>::uninit();
    let mut ldy_u = MaybeUninit::<[f32; 32]>::uninit();
    let acc0 = acc0_u.as_mut_ptr().cast::<__m512>();
    let a0 = a0_u.as_mut_ptr().cast::<f32>();
    let ldy = ldy_u.as_mut_ptr().cast::<f32>();
    // Store in 4-row chunks to discourage LLVM from emitting glibc `memset` +
    // `vzeroupper` prologues inside an AVX-512 kernel.
    let mut r = 0usize;
    while r + 4 <= height {
        // SAFETY: `r + 4 <= height <= 32`.
        unsafe {
            acc0.add(r).write(v_zero);
            acc0.add(r + 1).write(v_zero);
            acc0.add(r + 2).write(v_zero);
            acc0.add(r + 3).write(v_zero);
            a0.add(r).write(0.0);
            a0.add(r + 1).write(0.0);
            a0.add(r + 2).write(0.0);
            a0.add(r + 3).write(0.0);
            ldy.add(r).write(0.0);
            ldy.add(r + 1).write(0.0);
            ldy.add(r + 2).write(0.0);
            ldy.add(r + 3).write(0.0);
        }
        r += 4;
    }
    while r < height {
        // SAFETY: `r < height <= 32`.
        unsafe {
            acc0.add(r).write(v_zero);
            a0.add(r).write(0.0);
            ldy.add(r).write(0.0);
        }
        r += 1;
    }

    let two_tiles = width > 16;
    let vc1 = if two_tiles {
        // SAFETY: CPU feature precondition guarantees AVX-512 support.
        unsafe { load_vc16_avx512(16.0) }
    } else {
        v_zero
    };
    let mut acc1_u = MaybeUninit::<[__m512; 32]>::uninit();
    let mut a16_u = MaybeUninit::<[f32; 32]>::uninit();
    let mut dy1_u = MaybeUninit::<[f32; 32]>::uninit();
    let acc1 = acc1_u.as_mut_ptr().cast::<__m512>();
    let a16 = a16_u.as_mut_ptr().cast::<f32>();
    let dy1 = dy1_u.as_mut_ptr().cast::<f32>();
    if two_tiles {
        let mut r = 0usize;
        while r + 4 <= height {
            // SAFETY: `r + 4 <= height <= 32`.
            unsafe {
                acc1.add(r).write(v_zero);
                acc1.add(r + 1).write(v_zero);
                acc1.add(r + 2).write(v_zero);
                acc1.add(r + 3).write(v_zero);
                a16.add(r).write(0.0);
                a16.add(r + 1).write(0.0);
                a16.add(r + 2).write(0.0);
                a16.add(r + 3).write(0.0);
                dy1.add(r).write(0.0);
                dy1.add(r + 1).write(0.0);
                dy1.add(r + 2).write(0.0);
                dy1.add(r + 3).write(0.0);
            }
            r += 4;
        }
        while r < height {
            // SAFETY: `r < height <= 32`.
            unsafe {
                acc1.add(r).write(v_zero);
                a16.add(r).write(0.0);
                dy1.add(r).write(0.0);
            }
            r += 1;
        }
    }

    let mut sx0 = [0.0f32; 16];
    let mut sy0 = [0.0f32; 16];
    let mut sx1 = [0.0f32; 16];
    let mut sy1 = [0.0f32; 16];
    let mut s_slope = [0.0f32; 16];
    let mut s_k = [0.0f32; 16];
    let mut s_sign = [0.0f32; 16];
    let mut s_rs = [0i32; 16];
    let mut s_re = [0i32; 16];

    let mut base = 0usize;
    while base < n_segs {
        let cnt = (n_segs - base).min(16);
        let valid_m: __mmask16 = if cnt == 16 {
            0xFFFF
        } else {
            ((1u32 << cnt) - 1) as __mmask16
        };

        // SAFETY: `valid_m` masks loads strictly to `base..base + cnt <= n_segs`.
        let (rx0, ry0, rx1, ry1) = unsafe {
            (
                _mm512_maskz_loadu_ps(valid_m, px0.add(base)),
                _mm512_maskz_loadu_ps(valid_m, py0.add(base)),
                _mm512_maskz_loadu_ps(valid_m, px1.add(base)),
                _mm512_maskz_loadu_ps(valid_m, py1.add(base)),
            )
        };

        let k_swap: __mmask16 = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(ry0, ry1);
        let vx0 = _mm512_mask_blend_ps(k_swap, rx0, rx1);
        let vy0 = _mm512_mask_blend_ps(k_swap, ry0, ry1);
        let vx1 = _mm512_mask_blend_ps(k_swap, rx1, rx0);
        let vy1 = _mm512_mask_blend_ps(k_swap, ry1, ry0);
        let vsign = _mm512_mask_blend_ps(k_swap, v_one, v_neg1);

        let vdy = _mm512_sub_ps(vy1, vy0);
        let vdx = _mm512_sub_ps(vx1, vx0);
        let vabs_dx = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(vdx), v_abs_mask));

        // Guard finiteness (NaN/Inf fails ordered comparison) + active y range.
        let v_fin_in = _mm512_cmp_ps_mask::<_CMP_ORD_Q>(rx0, ry0)
            & _mm512_cmp_ps_mask::<_CMP_ORD_Q>(rx1, ry1)
            & _mm512_cmp_ps_mask::<_CMP_ORD_Q>(_mm512_mul_ps(vdy, v_zero), v_zero)
            & _mm512_cmp_ps_mask::<_CMP_ORD_Q>(_mm512_mul_ps(vdx, v_zero), v_zero)
            & _mm512_cmp_ps_mask::<_CMP_ORD_Q>(_mm512_mul_ps(rx0, v_zero), v_zero)
            & _mm512_cmp_ps_mask::<_CMP_ORD_Q>(_mm512_mul_ps(ry0, v_zero), v_zero)
            & _mm512_cmp_ps_mask::<_CMP_ORD_Q>(_mm512_mul_ps(rx1, v_zero), v_zero)
            & _mm512_cmp_ps_mask::<_CMP_ORD_Q>(_mm512_mul_ps(ry1, v_zero), v_zero);

        let mut act: __mmask16 = valid_m
            & v_fin_in
            & _mm512_cmp_ps_mask::<_CMP_GE_OQ>(vdy, v_eps)
            & _mm512_cmp_ps_mask::<_CMP_GT_OQ>(vy1, v_zero)
            & _mm512_cmp_ps_mask::<_CMP_LT_OQ>(vy0, v_hf);
        if act == 0 {
            base += 16;
            continue;
        }

        // Exact IEEE-754 `f32` division (ZERO `vrcp14ps`, ZERO FMA!).
        let k_vert: __mmask16 = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(vabs_dx, v_veps);
        let safe_dy = _mm512_max_ps(vdy, v_eps);
        let safe_dx = _mm512_max_ps(vabs_dx, v_veps);
        // Compute `vslope` for all lanes (including near-vertical) so top/bottom
        // clipping matches `prep_small_one` bit-for-bit.
        let vslope = _mm512_div_ps(vdx, safe_dy);
        let vk = _mm512_maskz_div_ps(
            !k_vert,
            _mm512_mul_ps(_mm512_mul_ps(v_half, vsign), vdy),
            safe_dx,
        );

        let k_top = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(vy0, v_zero);
        let k_bot = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(vy1, v_hf);
        let cx0 = _mm512_mask_sub_ps(vx0, k_top, vx0, _mm512_mul_ps(vy0, vslope));
        let cy0 = _mm512_max_ps(vy0, v_zero);
        let cx1 = _mm512_mask_sub_ps(
            vx1,
            k_bot,
            vx1,
            _mm512_mul_ps(_mm512_sub_ps(vy1, v_hf), vslope),
        );
        let cy1 = _mm512_min_ps(vy1, v_hf);

        let v_fin_out = _mm512_cmp_ps_mask::<_CMP_ORD_Q>(_mm512_mul_ps(vslope, v_zero), v_zero)
            & _mm512_cmp_ps_mask::<_CMP_ORD_Q>(_mm512_mul_ps(vk, v_zero), v_zero)
            & _mm512_cmp_ps_mask::<_CMP_ORD_Q>(_mm512_mul_ps(cx0, v_zero), v_zero)
            & _mm512_cmp_ps_mask::<_CMP_ORD_Q>(_mm512_mul_ps(cx1, v_zero), v_zero);
        let k_right = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(_mm512_min_ps(cx0, cx1), v_wf);
        act &= v_fin_out & !k_right;
        if act == 0 {
            base += 16;
            continue;
        }

        let vrs = _mm512_min_epi32(_mm512_cvttps_epi32(cy0), v_hmax);
        let vre = _mm512_min_epi32(
            _mm512_cvttps_epi32(_mm512_max_ps(_mm512_sub_ps(cy1, v_eps), cy0)),
            v_hmax,
        );

        let k_left = _mm512_cmp_ps_mask::<_CMP_LE_OQ>(_mm512_max_ps(cx0, cx1), v_zero);
        let k_negx = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(_mm512_min_ps(cx0, cx1), v_zero);
        let k_1row = _mm512_cmpeq_epi32_mask(vrs, vre);

        // SAFETY: stack arrays hold 16 elements each.
        unsafe {
            _mm512_storeu_ps(sx0.as_mut_ptr(), cx0);
            _mm512_storeu_ps(sy0.as_mut_ptr(), cy0);
            _mm512_storeu_ps(sx1.as_mut_ptr(), cx1);
            _mm512_storeu_ps(sy1.as_mut_ptr(), cy1);
            _mm512_storeu_ps(s_slope.as_mut_ptr(), vslope);
            _mm512_storeu_ps(s_k.as_mut_ptr(), vk);
            _mm512_storeu_ps(s_sign.as_mut_ptr(), vsign);
            _mm512_storeu_si512(s_rs.as_mut_ptr().cast(), vrs);
            _mm512_storeu_si512(s_re.as_mut_ptr().cast(), vre);
        }

        // Process active segments in exact input order `0..n_segs` so float
        // accumulation order matches `small_scalar` and `small_avx2` bit-for-bit.
        let mut m = act;
        while m != 0 {
            let l = m.trailing_zeros() as usize;
            let bit = 1u16 << l;
            m &= m - 1;
            let rs = s_rs[l] as usize;
            let re = s_re[l] as usize;
            let x0 = sx0[l];
            let y0 = sy0[l];
            let x1 = sx1[l];
            let y1 = sy1[l];
            let sign = s_sign[l];

            if (k_left & bit) != 0 {
                // SAFETY: `0 <= rs <= re < height <= 32`.
                unsafe {
                    if rs == re {
                        *ldy.add(rs) += (y1 - y0) * sign;
                    } else {
                        *ldy.add(rs) += ((rs + 1) as f32 - y0) * sign;
                        for r in (rs + 1)..re {
                            *ldy.add(r) += sign;
                        }
                        *ldy.add(re) += (y1 - re as f32) * sign;
                    }
                }
                continue;
            }

            if (k_vert & bit) != 0 {
                let in_t0 = !two_tiles || x0 < 16.0;
                let v_u = _mm512_max_ps(
                    _mm512_sub_ps(if in_t0 { vc0 } else { vc1 }, _mm512_set1_ps(x0)),
                    v_zero,
                );
                let target = if in_t0 { acc0 } else { acc1 };
                // SAFETY: `0 <= rs <= re < height <= 32`.
                unsafe {
                    if rs == re {
                        let dy = (y1 - y0) * sign;
                        let p = target.add(rs);
                        *p = _mm512_add_ps(_mm512_mul_ps(v_u, _mm512_set1_ps(dy)), *p);
                        if in_t0 {
                            if x0 < 0.0 {
                                *a0.add(rs) += dy * (-x0);
                            }
                            if two_tiles {
                                *dy1.add(rs) += dy;
                            }
                        }
                    } else {
                        let dy_t = ((rs + 1) as f32 - y0) * sign;
                        let dy_b = (y1 - re as f32) * sign;
                        let p0 = target.add(rs);
                        *p0 = _mm512_add_ps(_mm512_mul_ps(v_u, _mm512_set1_ps(dy_t)), *p0);
                        if rs + 1 < re {
                            let vs = if sign > 0.0 {
                                v_u
                            } else {
                                _mm512_sub_ps(v_zero, v_u)
                            };
                            for r in (rs + 1)..re {
                                let pr = target.add(r);
                                *pr = _mm512_add_ps(*pr, vs);
                            }
                        }
                        let pe = target.add(re);
                        *pe = _mm512_add_ps(_mm512_mul_ps(v_u, _mm512_set1_ps(dy_b)), *pe);
                        if in_t0 {
                            if x0 < 0.0 {
                                let l0 = -x0;
                                *a0.add(rs) += dy_t * l0;
                                for r in (rs + 1)..re {
                                    *a0.add(r) += sign * l0;
                                }
                                *a0.add(re) += dy_b * l0;
                            }
                            if two_tiles {
                                *dy1.add(rs) += dy_t;
                                for r in (rs + 1)..re {
                                    *dy1.add(r) += sign;
                                }
                                *dy1.add(re) += dy_b;
                            }
                        }
                    }
                }
                continue;
            }

            let slope = s_slope[l];
            let k = s_k[l];
            if !two_tiles {
                if (k_1row & bit) != 0 {
                    let dy = (y1 - y0) * sign;
                    // SAFETY: `rs < height <= 32`.
                    unsafe {
                        deposit_row_avx512(acc0.add(rs), vc0, x0, x1, dy, k);
                        if (k_negx & bit) != 0 {
                            *a0.add(rs) += eval_i_scalar(0.0, x0, x1, dy, k);
                        }
                    }
                } else {
                    let v_k = _mm512_set1_ps(k);
                    let ny0 = (rs + 1) as f32;
                    let nx0 = mul_add_ieee(ny0 - y0, slope, x0);
                    let dy0 = (ny0 - y0) * sign;
                    let mut v_u_cur = _mm512_max_ps(_mm512_sub_ps(vc0, _mm512_set1_ps(x0)), v_zero);
                    let mut v_d_cur = _mm512_sub_ps(vc0, _mm512_set1_ps(nx0));
                    let mut v_u_nxt = _mm512_max_ps(v_d_cur, v_zero);
                    let dt = _mm512_sub_ps(v_u_cur, v_u_nxt);
                    let neg = (k_negx & bit) != 0;
                    // SAFETY: `0 <= rs <= re < height <= 32`.
                    unsafe {
                        let p0 = acc0.add(rs);
                        let a = _mm512_add_ps(
                            _mm512_mul_ps(_mm512_min_ps(v_u_cur, v_u_nxt), _mm512_set1_ps(dy0)),
                            *p0,
                        );
                        *p0 = _mm512_add_ps(_mm512_mul_ps(_mm512_mul_ps(dt, dt), v_k), a);
                        if neg && (x0 < 0.0 || nx0 < 0.0) {
                            *a0.add(rs) += eval_i_scalar(0.0, x0, nx0, dy0, k);
                        }
                        let mut cx = nx0;
                        v_u_cur = v_u_nxt;
                        if rs + 1 < re {
                            let v_slope = _mm512_set1_ps(slope);
                            let slope_pos = slope >= 0.0;
                            let sign_pos = sign > 0.0;
                            for r in (rs + 1)..re {
                                v_d_cur = _mm512_sub_ps(v_d_cur, v_slope);
                                v_u_nxt = _mm512_max_ps(v_d_cur, v_zero);
                                let dt_r = _mm512_sub_ps(v_u_cur, v_u_nxt);
                                let um = if slope_pos { v_u_nxt } else { v_u_cur };
                                let pr = acc0.add(r);
                                let ar = if sign_pos {
                                    _mm512_add_ps(*pr, um)
                                } else {
                                    _mm512_sub_ps(*pr, um)
                                };
                                *pr = _mm512_add_ps(
                                    _mm512_mul_ps(_mm512_mul_ps(dt_r, dt_r), v_k),
                                    ar,
                                );
                                if neg {
                                    let nx = cx + slope;
                                    if cx < 0.0 || nx < 0.0 {
                                        *a0.add(r) += eval_i_scalar(0.0, cx, nx, sign, k);
                                    }
                                    cx = nx;
                                }
                                v_u_cur = v_u_nxt;
                            }
                        }
                        let dy_e = (y1 - re as f32) * sign;
                        v_u_nxt = _mm512_max_ps(_mm512_sub_ps(vc0, _mm512_set1_ps(x1)), v_zero);
                        let dt_e = _mm512_sub_ps(v_u_cur, v_u_nxt);
                        let pe = acc0.add(re);
                        let ae = _mm512_add_ps(
                            _mm512_mul_ps(_mm512_min_ps(v_u_cur, v_u_nxt), _mm512_set1_ps(dy_e)),
                            *pe,
                        );
                        *pe = _mm512_add_ps(_mm512_mul_ps(_mm512_mul_ps(dt_e, dt_e), v_k), ae);
                        if neg && (cx < 0.0 || x1 < 0.0) {
                            *a0.add(re) += eval_i_scalar(0.0, cx, x1, dy_e, k);
                        }
                    }
                }
            } else {
                let mut cy = y0;
                let mut cx = x0;
                for r in rs..=re {
                    let ny = if r == re { y1 } else { (r + 1) as f32 };
                    let nx = if r == re {
                        x1
                    } else {
                        mul_add_ieee(ny - y0, slope, x0)
                    };
                    let dy = (ny - cy) * sign;
                    let rl = cx.min(nx);
                    let rh = cx.max(nx);
                    // SAFETY: `r < height <= 32`.
                    unsafe {
                        if rh <= 0.0 {
                            *ldy.add(r) += dy;
                        } else if rh <= 16.0 {
                            deposit_row_avx512(acc0.add(r), vc0, cx, nx, dy, k);
                            if rl < 0.0 {
                                *a0.add(r) += eval_i_scalar(0.0, cx, nx, dy, k);
                            }
                            *dy1.add(r) += dy;
                        } else if rl >= 16.0 {
                            if rl < wf {
                                deposit_row_avx512(acc1.add(r), vc1, cx, nx, dy, k);
                            }
                        } else {
                            deposit_row_avx512(acc0.add(r), vc0, cx, nx, dy, k);
                            deposit_row_avx512(acc1.add(r), vc1, cx, nx, dy, k);
                            if rl < 0.0 {
                                *a0.add(r) += eval_i_scalar(0.0, cx, nx, dy, k);
                            }
                            *a16.add(r) += eval_i_scalar(16.0, cx, nx, dy, k);
                        }
                    }
                    cx = nx;
                    cy = ny;
                }
            }
        }
        base += 16;
    }

    let m0: __mmask16 = if width >= 16 {
        0xFFFF
    } else {
        ((1u32 << width) - 1) as __mmask16
    };
    let m1: __mmask16 = if two_tiles {
        ((1u32 << (width - 16)) - 1) as __mmask16
    } else {
        0
    };
    for r in 0..height {
        // SAFETY: `r < height <= 32`, `r * stride + width <= out.len()`.
        unsafe {
            let v_ldy = _mm512_set1_ps(*ldy.add(r));
            let val0 = *acc0.add(r);
            let prev0 = _mm512_castsi512_ps(_mm512_alignr_epi32::<15>(
                _mm512_castps_si512(val0),
                _mm512_castps_si512(_mm512_set1_ps(*a0.add(r))),
            ));
            let raw0 = _mm512_add_ps(_mm512_sub_ps(val0, prev0), v_ldy);
            let b0 = cov_to_u8_avx512(raw0, even_odd);
            let row_ptr = out.as_mut_ptr().add(r * stride).cast::<i8>();
            _mm_mask_storeu_epi8(row_ptr, m0, b0);
            if two_tiles {
                let val1 = *acc1.add(r);
                let prev1 = _mm512_castsi512_ps(_mm512_alignr_epi32::<15>(
                    _mm512_castps_si512(val1),
                    _mm512_castps_si512(_mm512_set1_ps(*a16.add(r))),
                ));
                let raw1 = _mm512_add_ps(
                    _mm512_add_ps(_mm512_sub_ps(val1, prev1), _mm512_set1_ps(*dy1.add(r))),
                    v_ldy,
                );
                let b1 = cov_to_u8_avx512(raw1, even_odd);
                _mm_mask_storeu_epi8(row_ptr.add(16), m1, b1);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn segs_from_rect(x0: f32, y0: f32, x1: f32, y1: f32) -> [(f32, f32, f32, f32); 4] {
        [
            (x0, y0, x1, y0),
            (x1, y0, x1, y1),
            (x1, y1, x0, y1),
            (x0, y1, x0, y0),
        ]
    }

    fn run_soa(
        kernel: Kernel,
        segs: &[(f32, f32, f32, f32)],
        width: usize,
        height: usize,
        even_odd: bool,
        stride: usize,
    ) -> Vec<u8> {
        let px0: Vec<f32> = segs.iter().map(|s| s.0).collect();
        let py0: Vec<f32> = segs.iter().map(|s| s.1).collect();
        let px1: Vec<f32> = segs.iter().map(|s| s.2).collect();
        let py1: Vec<f32> = segs.iter().map(|s| s.3).collect();
        let mut out = vec![0xA5u8; (height - 1) * stride + width];
        // SAFETY: all four SoA arrays have length `segs.len()` and `out` fits `stride × height`.
        unsafe {
            draw_small_soa(
                kernel,
                px0.as_ptr(),
                py0.as_ptr(),
                px1.as_ptr(),
                py1.as_ptr(),
                segs.len(),
                width,
                height,
                even_odd,
                &mut out,
                stride,
            );
        }
        out
    }

    #[test]
    fn all_simd_levels_match_bit_for_bit() {
        let mut nested = Vec::new();
        nested.extend_from_slice(&segs_from_rect(1.25, 1.5, 22.75, 22.25));
        nested.extend_from_slice(&segs_from_rect(6.1, 6.9, 17.3, 17.4));
        let diamond = [
            (15.25, 0.75, 29.5, 15.25),
            (29.5, 15.25, 15.25, 29.75),
            (15.25, 29.75, 1.0, 15.25),
            (1.0, 15.25, 15.25, 0.75),
        ];
        let clipped = [
            (-3.37, -2.13, 18.7, 5.2),
            (18.7, 5.2, 13.4, 21.8),
            (13.4, 21.8, -1.9, 17.1),
            (-1.9, 17.1, -3.37, -2.13),
        ];
        // Exercises tile-1 resolve with both left-clipped `ldy` and tile-0 `dy1`.
        let mut t1_left_and_t0 = Vec::new();
        t1_left_and_t0.extend_from_slice(&segs_from_rect(-2.5, 1.25, 22.75, 22.5));
        t1_left_and_t0.extend_from_slice(&segs_from_rect(3.1, 4.3, 11.7, 19.8));
        t1_left_and_t0.extend_from_slice(&segs_from_rect(17.2, 6.4, 21.9, 17.6));
        let kernels = Kernel::supported();
        for (name, base, w, h) in [
            ("nested", nested.as_slice(), 24usize, 24usize),
            ("t1_left_and_t0", t1_left_and_t0.as_slice(), 24, 24),
            ("diamond", diamond.as_slice(), 32, 32),
            ("clipped", clipped.as_slice(), 16, 16),
            ("narrow", diamond.as_slice(), 7, 15),
        ] {
            for even_odd in [false, true] {
                for phase in [[0.0, 0.0], [0.5, 0.5], [0.99, 0.01], [0.13, 0.37]] {
                    let shifted: Vec<_> = base
                        .iter()
                        .map(|&(x0, y0, x1, y1)| {
                            (x0 + phase[0], y0 + phase[1], x1 + phase[0], y1 + phase[1])
                        })
                        .collect();
                    let stride = w + 5;
                    let expected = run_soa(kernels[0], &shifted, w, h, even_odd, stride);
                    for &k in &kernels[1..] {
                        let got = run_soa(k, &shifted, w, h, even_odd, stride);
                        assert_eq!(
                            got,
                            expected,
                            "{name} even_odd={even_odd} phase={phase:?}: {} != {}",
                            k.name(),
                            kernels[0].name()
                        );
                    }
                    #[cfg(all(target_arch = "x86_64", has_avx512))]
                    if std::arch::is_x86_feature_detected!("avx512f")
                        && std::arch::is_x86_feature_detected!("avx512bw")
                        && std::arch::is_x86_feature_detected!("avx512vl")
                    {
                        let px0: Vec<f32> = shifted.iter().map(|s| s.0).collect();
                        let py0: Vec<f32> = shifted.iter().map(|s| s.1).collect();
                        let px1: Vec<f32> = shifted.iter().map(|s| s.2).collect();
                        let py1: Vec<f32> = shifted.iter().map(|s| s.3).collect();
                        let mut got = vec![0xA5u8; (h - 1) * stride + w];
                        // SAFETY: runtime check proved AVX-512 support; buffers valid.
                        unsafe {
                            small_avx512(
                                px0.as_ptr(),
                                py0.as_ptr(),
                                px1.as_ptr(),
                                py1.as_ptr(),
                                shifted.len(),
                                w,
                                h,
                                even_odd,
                                &mut got,
                                stride,
                            );
                        }
                        assert_eq!(
                            got,
                            expected,
                            "{name} even_odd={even_odd} phase={phase:?}: avx512 != {}",
                            kernels[0].name()
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn non_zero_even_odd_and_four_side_clip() {
        let mut segs = Vec::new();
        segs.extend_from_slice(&segs_from_rect(0.0, 0.0, 16.0, 16.0));
        segs.extend_from_slice(&segs_from_rect(4.0, 4.0, 12.0, 12.0));
        for (eo, inner) in [(false, 255u8), (true, 0u8)] {
            let out = run_soa(Kernel::chosen(), &segs, 16, 16, eo, 16);
            for y in 0..16 {
                for x in 0..16 {
                    let want = if (4..12).contains(&x) && (4..12).contains(&y) {
                        inner
                    } else {
                        255
                    };
                    assert_eq!(out[y * 16 + x], want, "eo={eo} at ({x},{y})");
                }
            }
        }
        // Far-left / top / right / bottom clipping and non-finite coords.
        let far = segs_from_rect(-150_000.0, -5.0, 10.0, 20.0);
        let far_out = run_soa(Kernel::chosen(), &far, 12, 10, false, 12);
        for row in far_out.chunks(12) {
            assert!(row[..10].iter().all(|&px| px == 255));
            assert!(row[10..].iter().all(|&px| px == 0));
        }
        let bad = [
            (f32::NAN, 0.0, 1.0, 1.0),
            (f32::INFINITY, 0.0, 1.0, 1.0),
            (f32::NEG_INFINITY, 0.0, 1.0, 1.0),
        ];
        let bad_out = run_soa(Kernel::chosen(), &bad, 16, 16, false, 16);
        assert!(bad_out.iter().all(|&px| px == 0));
    }
}
