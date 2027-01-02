//! Cubic curves as quadratic ones.
//!
//! A cubic becomes n quadratics of which every two meet halfway between their
//! control points, with one direction: a point that `glyf` leaves out. The
//! first control point lies on the cubic's tangent at its start, and the last
//! on that at its end, so that curves that met smoothly still do.
//!
//! Exact O(1) minimax Chebyshev–Bernstein certificates accept `n = 1` and
//! `n = 2` directly without sampling when their error and tangent guards hold
//! on all masters and midpoints. For `n >= 2`, control points start from the
//! linear minimax Chebyshev–Bernstein C1 spline (`BETA_TABLE` shifts applied to
//! the Hermite midpoint spline). `n = 2` refines via a zero-`sqrt` 2×2 tangent
//! Gauss–Newton solver; `n >= 3` refines via banded least squares. A curve that
//! varies has as many quadratics at each of its locations, where they move as
//! often, and is compared halfway between these as well.

use std::array::from_fn;

type P = [f64; 2];

/// How often the control points move for `n >= 3`. A third time takes away
/// less than one in a hundred.
const ROUNDS: usize = 2;

/// The places of each quadratic that are compared with the cubic. Between them it
/// may lie a fiftieth of the tolerance farther, or a ninth where a curve of a few
/// units turns back.
const SAMPLES: u32 = 6;

/// Maximum curve count tabulated in [`C_TABLE`] and [`BETA_TABLE`].
const MAX_TABLE_N: usize = 6;

/// Conservative upper bound on `sqrt(3) / 36` (`0.048112522432468809...`) for
/// an unclamped `n = 1` midpoint quadratic.
const C_1: f64 = 0.048_112_522_432_468_82;

/// Exact parametric error constant `C_2 / 2^3 = (4 / 27) / 8 = 1 / 54` for the
/// `n = 2` linear C1 quadratic spline.
const C_2_OVER_8: f64 = 1.0 / 54.0;

/// Worst-case scalar error constants `C_n` for `n = 1..=6` such that the linear
/// minimax Chebyshev–Bernstein C1 spline with shifts [`BETA_TABLE`]`[n]` stays
/// within `C_n * |d3| / n^3` of the cubic, where `d3 = p3 - p0 + 3*(c1 - c2)`.
/// For `n > 6` using the 2-interior-shift boundary stencil from `BETA_TABLE[6]`
/// (`[0.25, b1, b2, 0, ..., 0, -b2, -b1, -0.25]`), pieces 0 and 1 dominate with
/// constant `C_TABLE[6] = 0.1516154861705389`.
const C_TABLE: [f64; MAX_TABLE_N + 1] = [
    0.210_937_5,              // n = 0 (unused)
    C_1,                      // n = 1
    0.148_148_148_148_148_14, // n = 2
    0.210_937_5,              // n = 3
    0.148_148_148_148_148_14, // n = 4
    0.151_879_367_253_955,    // n = 5
    0.151_615_486_170_538_9,  // n = 6
];

/// Antisymmetric shift vectors `beta^(n)` (`beta_0 = +0.25`, `beta_{n-1} = -0.25`)
/// for the linear minimax Chebyshev–Bernstein C1 spline `Q_k = Q_k^mid + beta_k * d3 / n^3`.
const BETA_TABLE: [[f64; MAX_TABLE_N]; MAX_TABLE_N + 1] = [
    // n = 0
    [0.0; MAX_TABLE_N],
    // n = 1
    [0.0; MAX_TABLE_N],
    // n = 2
    [0.25, -0.25, 0.0, 0.0, 0.0, 0.0],
    // n = 3
    [0.25, 0.0, -0.25, 0.0, 0.0, 0.0],
    // n = 4
    [0.25, -0.25, 0.25, -0.25, 0.0, 0.0],
    // n = 5
    [
        0.25,
        -0.233_348_548_412_323,
        0.0,
        0.233_348_548_412_323,
        -0.25,
        0.0,
    ],
    // n = 6
    [
        0.25,
        -0.234_517_157_077_789_3,
        0.015_484_869_480_133_057,
        -0.015_484_869_480_133_057,
        0.234_517_157_077_789_3,
        -0.25,
    ],
];

/// `a + (b − a) t`.
fn mix(a: P, b: P, t: f64) -> P {
    from_fn(|axis| a[axis] + (b[axis] - a[axis]) * t)
}

fn minus(a: P, b: P) -> P {
    from_fn(|axis| a[axis] - b[axis])
}

fn dot(a: P, b: P) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

fn cross(a: P, b: P) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

/// Third-difference vector `p3 - p0 + 3*(c1 - c2)` of a cubic. O(1).
fn d3_vec([p0, c1, c2, p3]: [P; 4]) -> P {
    from_fn(|axis| p3[axis] - p0[axis] + 3.0 * (c1[axis] - c2[axis]))
}

/// Unclamped midpoint control point for `n = 1`. O(1).
fn unclamped_mid([p0, c1, c2, p3]: [P; 4]) -> P {
    mix(mix(p0, c1, 1.5), mix(p3, c2, 1.5), 0.5)
}

/// The place of the cubic `curve` at `t`, and how fast it moves there. O(1).
fn cubic([p0, c1, c2, p3]: [P; 4], t: f64) -> [P; 2] {
    let (a, b, c) = (mix(p0, c1, t), mix(c1, c2, t), mix(c2, p3, t));
    let (d, e) = (mix(a, b, t), mix(b, c, t));
    [mix(d, e, t), minus(e, d).map(|speed| 3.0 * speed)]
}

/// Evaluates all `n` control points of the linear minimax Chebyshev–Bernstein
/// C1 quadratic spline for `curve` into `out` (`out.len() == n`). For `n == 1`,
/// clamps the midpoint onto the nearer endpoint if it falls behind either
/// tangent. O(n) for `n` quadratics.
fn eval_cheb_linear(curve: [P; 4], n: usize, out: &mut [P]) {
    let [p0, c1, c2, p3] = curve;
    if n == 1 {
        let mid = unclamped_mid(curve);
        let [start, end] = tangents(curve);
        out[0] = if dot(minus(mid, p0), start) < 0.0 {
            p0
        } else if dot(minus(mid, p3), end) < 0.0 {
            p3
        } else {
            mid
        };
        return;
    }
    let nf = n as f64;
    out[0] = mix(p0, c1, 1.5 / nf);
    out[n - 1] = mix(p3, c2, 1.5 / nf);
    if n == 2 {
        return;
    }
    let inv_n = 1.0 / nf;
    let inv_n3 = inv_n * inv_n * inv_n;
    let d3 = d3_vec(curve);
    let d3p: P = [d3[0] * inv_n3, d3[1] * inv_n3];
    let mut prev = cubic(curve, inv_n);
    for (k, slot) in out.iter_mut().enumerate().take(n - 1).skip(1) {
        let next = cubic(curve, (k + 1) as f64 * inv_n);
        let bk = if n <= MAX_TABLE_N {
            BETA_TABLE[n][k]
        } else if k == 1 {
            BETA_TABLE[MAX_TABLE_N][1]
        } else if k == 2 {
            BETA_TABLE[MAX_TABLE_N][2]
        } else if k + 3 == n {
            -BETA_TABLE[MAX_TABLE_N][2]
        } else if k + 2 == n {
            -BETA_TABLE[MAX_TABLE_N][1]
        } else {
            0.0
        };
        *slot = [
            0.5 * (prev[0][0] + next[0][0])
                + 0.25 * (prev[1][0] - next[1][0]) * inv_n
                + bk * d3p[0],
            0.5 * (prev[0][1] + next[0][1])
                + 0.25 * (prev[1][1] - next[1][1]) * inv_n
                + bk * d3p[1],
        ];
        prev = next;
    }
}

/// A place on one of a curve's quadratics.
struct Place {
    /// The quadratic, and how far along it the place is, from 0 to 1.
    piece: usize,
    t: f64,
    /// How far the place lies from one on the cubic near it, and how fast the
    /// cubic moves there.
    off: P,
    speed: P,
}

/// [`SAMPLES`] places on each quadratic of `controls` against `curve`, each
/// compared with where the cubic comes nearest to it, for which one step along
/// the cubic is taken from where the parameter is the same. O(n) for n
/// quadratics.
fn places(curve: [P; 4], controls: &[P]) -> impl Iterator<Item = Place> {
    let last = controls.len() - 1;
    (0..=last).flat_map(move |piece| {
        let own = controls[piece];
        let end = |other: usize| mix(own, controls[other], 0.5);
        let from = if piece == 0 { curve[0] } else { end(piece - 1) };
        let to = if piece == last {
            curve[3]
        } else {
            end(piece + 1)
        };
        (1..=SAMPLES).map(move |sample| {
            let t = f64::from(sample) / f64::from(SAMPLES);
            let place = mix(mix(from, own, t), mix(own, to, t), t);
            let at = (piece as f64 + t) / (last + 1) as f64;
            let [near, speed] = cubic(curve, at);
            let along = dot(minus(place, near), speed) / dot(speed, speed);
            let [near, speed] = if along.is_finite() {
                cubic(curve, (at + along).clamp(0.0, 1.0))
            } else {
                [near, speed]
            };
            Place {
                piece,
                t,
                off: minus(place, near),
                speed,
            }
        })
    })
}

/// The directions in which `curve` leaves its start and, seen backwards, its
/// end, each 1 long, or 0 for a curve of one point. O(1).
fn tangents([p0, c1, c2, p3]: [P; 4]) -> [P; 2] {
    let toward = |from: P, others: [P; 3]| {
        let away = others.map(|to| minus(to, from));
        let away = away.into_iter().find(|by| *by != [0.0; 2]);
        away.map_or([0.0; 2], |by| by.map(|part| part / by[0].hypot(by[1])))
    };
    [toward(p0, [c1, c2, p3]), toward(p3, [c2, c1, p0])]
}

/// Whether the quadratics of `controls` leave `curve`'s ends forward along its
/// tangents with each end control point no farther than twice `tolerance` from
/// the tangent line. O(1).
fn leaves_ok(curve: [P; 4], controls: &[P], tolerance: f64) -> bool {
    let last = controls.len() - 1;
    let ends = [
        (
            curve[0],
            controls[0],
            controls.get(1).copied().unwrap_or(curve[3]),
        ),
        (
            curve[3],
            controls[last],
            last.checked_sub(1).map_or(curve[0], |at| controls[at]),
        ),
    ];
    ends.iter()
        .zip(tangents(curve))
        .all(|(&(end, control, next), tangent)| {
            let by = minus(control, end);
            let aside = (by[0] * tangent[1] - by[1] * tangent[0]).abs();
            let forward = if by == [0.0; 2] { minus(next, end) } else { by };
            dot(forward, tangent) >= 0.0 && aside <= 2.0 * tolerance
        })
}

/// Whether the quadratics of `controls` keep within `tolerance` of `curve`,
/// and leave its ends as it does: forward, and with the control point there no
/// farther than twice the tolerance from the tangent. O(n).
fn close(curve: [P; 4], controls: &[P], tolerance: f64) -> bool {
    leaves_ok(curve, controls, tolerance)
        && places(curve, controls).all(|place| dot(place.off, place.off) <= tolerance * tolerance)
}

/// Exact O(c) certificate for `n = 1` across `c` curves: returns `true` only
/// when every master satisfies `(C_1^2) * |d3|^2 <= tolerance^2`, the unclamped
/// midpoint control point satisfies `leaves_ok` (proving forward tangent without
/// clamping, or the stricter fallback when `mid == end`, so VF affine linearity
/// holds) on every master and every midpoint curve `0.5 * (curves[0] + curves[k])`.
/// O(c) for `c` curves.
fn cert_n1_all(curves: &[[P; 4]], tolerance: f64, work: &mut usize) -> bool {
    let tol2 = tolerance * tolerance;
    let c1_sq = C_1 * C_1;
    let mut q0 = [0.0; 2];
    for (i, &curve) in curves.iter().enumerate() {
        *work += 1;
        let d3 = d3_vec(curve);
        if (c1_sq * dot(d3, d3))
            .partial_cmp(&tol2)
            .is_none_or(std::cmp::Ordering::is_gt)
        {
            return false;
        }
        let mid = unclamped_mid(curve);
        if !leaves_ok(curve, &[mid], tolerance) {
            return false;
        }
        if i == 0 {
            q0 = mid;
        }
    }
    for &other in &curves[1..] {
        *work += 1;
        let mid_c: [P; 4] = from_fn(|i| mix(curves[0][i], other[i], 0.5));
        // Unclamped `mid` is affine in curve control points, so averaging `q0`
        // and `unclamped_mid(other)` equals `unclamped_mid(mid_c)` exactly, and
        // `|d3(mid_c)| <= max_d3` by convexity of the norm.
        let mid_q = mix(q0, unclamped_mid(other), 0.5);
        if !leaves_ok(mid_c, &[mid_q], tolerance) {
            return false;
        }
    }
    true
}

/// Exact O(c) certificate for `n = 2` across `c` curves: returns `true` only
/// when every master satisfies `(1/54)^2 * |d3|^2 <= tolerance^2` and
/// `leaves_ok` holds on every master and every midpoint curve
/// `0.5 * (curves[0] + curves[k])`. O(c) for `c` curves.
fn cert_n2_all(curves: &[[P; 4]], tolerance: f64, work: &mut usize) -> bool {
    let tol2 = tolerance * tolerance;
    let c2_sq = C_2_OVER_8 * C_2_OVER_8;
    let n2_controls = |c: [P; 4]| -> [P; 2] { [mix(c[0], c[1], 0.75), mix(c[3], c[2], 0.75)] };
    let mut q0 = [[0.0; 2]; 2];
    for (i, &curve) in curves.iter().enumerate() {
        *work += 2;
        let d3 = d3_vec(curve);
        if (c2_sq * dot(d3, d3))
            .partial_cmp(&tol2)
            .is_none_or(std::cmp::Ordering::is_gt)
        {
            return false;
        }
        let q = n2_controls(curve);
        if !leaves_ok(curve, &q, tolerance) {
            return false;
        }
        if i == 0 {
            q0 = q;
        }
    }
    for &other in &curves[1..] {
        *work += 2;
        let mid_c: [P; 4] = from_fn(|i| mix(curves[0][i], other[i], 0.5));
        let qk = n2_controls(other);
        // `n2_controls` is affine in curve control points, and `|d3(mid_c)| <= max_d3`.
        let mid_q = [mix(q0[0], qk[0], 0.5), mix(q0[1], qk[1], 0.5)];
        if !leaves_ok(mid_c, &mid_q, tolerance) {
            return false;
        }
    }
    true
}

/// Zero-`sqrt` 2×2 normal-projected Gauss–Newton solver for `n = 2`, keeping
/// `Q_0 = p0 + a0 * (c1 - p0)` and `Q_1 = p3 + a1 * (c2 - p3)` on the endpoint
/// tangents. Performs 2 iterations over 5 interior sample points from `(0.75, 0.75)`.
/// O(1).
fn settle_n2_fast(curve: [P; 4], controls: &mut [P; 2]) {
    const PTS: [(usize, f64); 5] = [
        (0, 1.0 / 3.0),
        (0, 2.0 / 3.0),
        (0, 1.0),
        (1, 1.0 / 3.0),
        (1, 2.0 / 3.0),
    ];
    let [p0, c1, c2, p3] = curve;
    let v0 = minus(c1, p0);
    let v1 = minus(c2, p3);
    let ridge0 = 1e-6 * dot(v0, v0);
    let ridge1 = 1e-6 * dot(v1, v1);
    let mut a0 = 0.75f64;
    let mut a1 = 0.75f64;
    for _ in 0..2 {
        let q0 = [p0[0] + a0 * v0[0], p0[1] + a0 * v0[1]];
        let q1 = [p3[0] + a1 * v1[0], p3[1] + a1 * v1[1]];
        let mid = mix(q0, q1, 0.5);
        let ([mut g00, mut g01, mut g11], [mut r0, mut r1]) = ([ridge0, 0.0, ridge1], [0.0; 2]);
        for &(pc, u) in &PTS {
            let (from, own, to) = if pc == 0 {
                (p0, q0, mid)
            } else {
                (mid, q1, p3)
            };
            let place = mix(mix(from, own, u), mix(own, to, u), u);
            let at = (pc as f64 + u) * 0.5;
            let [near, speed] = cubic(curve, at);
            let s2 = dot(speed, speed);
            let [near, speed] = if s2 > 1e-18 {
                let along = dot(minus(place, near), speed) / s2;
                cubic(curve, (at + along).clamp(0.0, 1.0))
            } else {
                [near, speed]
            };
            let s2 = dot(speed, speed);
            if s2 <= 1e-18 {
                continue;
            }
            let inv_s2 = 1.0 / s2;
            let (w0, w1) = if pc == 0 {
                (2.0 * u * (1.0 - u) + 0.5 * u * u, 0.5 * u * u)
            } else {
                let om = 1.0 - u;
                (0.5 * om * om, 0.5 * om * om + 2.0 * u * om)
            };
            // Normal projection without `sqrt`: `cross(v, speed)` weighted by `1 / |speed|^2`.
            let j0 = w0 * cross(v0, speed);
            let j1 = w1 * cross(v1, speed);
            let err = cross(minus(place, near), speed);
            let wj0 = j0 * inv_s2;
            let wj1 = j1 * inv_s2;
            g00 += wj0 * j0;
            g01 += wj0 * j1;
            g11 += wj1 * j1;
            r0 -= wj0 * err;
            r1 -= wj1 * err;
        }
        let det = g00 * g11 - g01 * g01;
        if det.is_finite() && det.abs() > 1e-18 {
            let next_a0 = (a0 + (r0 * g11 - r1 * g01) / det).max(0.0);
            let next_a1 = (a1 + (r1 * g00 - r0 * g01) / det).max(0.0);
            if next_a0.is_finite() && next_a1.is_finite() {
                a0 = next_a0;
                a1 = next_a1;
            }
        }
    }
    controls[0] = [p0[0] + a0 * v0[0], p0[1] + a0 * v0[1]];
    controls[1] = [p3[0] + a1 * v1[0], p3[1] + a1 * v1[1]];
}

/// Moves `controls` to where the places of their quadratics lie nearest to
/// `curve` by least squares, each place keeping where it is compared, and the
/// first and the last control point keeping to the tangents. `rows` and `sums`
/// are its room. O(n): each place hangs on three control points, so that each
/// unknown meets five others.
fn settle(curve: [P; 4], controls: &mut [P], rows: &mut Vec<[f64; 6]>, sums: &mut Vec<f64>) {
    // Two unknowns for each control point, and for one before the first and
    // one after the last, which stay 0. A row has its own term and the five
    // after it.
    let count = 2 * (controls.len() + 2);
    rows.clear();
    rows.resize(count + 5, [0.0; 6]);
    sums.clear();
    sums.resize(count + 5, 0.0);
    let mut add = |first: usize, terms: [f64; 6], off: f64| {
        let rows: &mut [_; 6] = rows[first..].first_chunk_mut().expect("rows past the last");
        let sums: &mut [_; 6] = sums[first..].first_chunk_mut().expect("as many");
        for at in 0..6 {
            for after in at..6 {
                rows[at][after - at] += terms[at] * terms[after];
            }
            sums[at] -= terms[at] * off;
        }
    };
    for place in places(curve, controls) {
        let Place {
            piece,
            t,
            off,
            speed,
        } = place;
        // Upright to the cubic, and 1 long, or 0 where it has no direction.
        let length = dot(speed, speed).sqrt();
        let upright = [-speed[1], speed[0]].map(|part| part / length);
        let normal = if length > 0.0 { upright } else { [0.0; 2] };
        // The shares of the control points before, at, and after the piece,
        // the first and the last without one beside them.
        let [before, after] = [(1.0 - t) * (1.0 - t) / 2.0, t * t / 2.0];
        let mut shares = [before, 2.0 * t * (1.0 - t), after];
        for (side, end) in [(0, 0), (2, controls.len() - 1)] {
            if piece == end {
                shares[side] = 0.0;
            } else {
                shares[1] += shares[side];
            }
        }
        let terms: [f64; 6] = from_fn(|at| shares[at / 2] * normal[at % 2]);
        add(2 * piece, terms, dot(off, normal));
    }
    let [first, last] = tangents(curve);
    for (at, [x, y]) in [(1, first), (controls.len(), last)] {
        add(2 * at, [-y * 1e4, x * 1e4, 0.0, 0.0, 0.0, 0.0], 0.0);
    }
    for (at, row) in rows.iter_mut().enumerate() {
        // Along the curve, or past its ends, nothing else holds a point.
        row[0] += if at < count { 1e-6 } else { 1.0 };
    }
    for at in 0..count {
        let row = rows[at];
        for after in 1..6 {
            let share = row[after] / row[0];
            for more in after..6 {
                rows[at + after][more - after] -= share * row[more];
            }
            sums[at + after] -= share * sums[at];
        }
    }
    for at in (0..count).rev() {
        let known: f64 = (1..6).map(|after| rows[at][after] * sums[at + after]).sum();
        sums[at] = (sums[at] - known) / rows[at][0];
    }
    for (at, control) in controls.iter_mut().enumerate() {
        *control = from_fn(|axis| control[axis] + sums[2 * at + 2 + axis]);
    }
}

/// Fits quadratics to cubics, one after another in the same room.
#[derive(Debug, Default)]
pub struct Fit {
    /// The control points of those tried last, and of the best so far: as many for
    /// each curve, one curve after another.
    tried: Vec<P>,
    best: Vec<P>,
    /// The curves, that which was farthest off last first, as it tells soonest.
    order: Vec<usize>,
    /// How often the control points of each have moved, `None` where it has none.
    moved: Vec<Option<usize>>,
    rows: Vec<[f64; 6]>,
    sums: Vec<f64>,
}

impl Fit {
    /// The control points of the quadratics for each of `curves`, which are one
    /// cubic at several locations, one curve after another: as many for each, and
    /// the fewest that keep within `tolerance`. Exact O(c) certificates handle
    /// `n = 1` and `n = 2`; `n = 2` is then probed directly (using
    /// [`settle_n2_fast`] when every master has non-degenerate handles, else
    /// banded [`settle`]) before binary searching `[3, most]`, where `most` is
    /// the smallest `n >= 3` satisfying `C_n * max_d3 / n^3 <= tolerance` with
    /// `C_n = C_TABLE[6]` for `n > 6`. Control points checked and refined join
    /// `work`. O(c × m log m) for `c` curves and upper bound `m`.
    pub fn fit(&mut self, curves: &[[P; 4]], tolerance: f64, work: &mut usize) -> &[P] {
        // Exact O(c) certificate for n = 1 (unclamped midpoint, affine across VF masters).
        if cert_n1_all(curves, tolerance, work) {
            self.best.resize(curves.len(), [0.0; 2]);
            for (slot, &curve) in self.best.iter_mut().zip(curves) {
                *slot = unclamped_mid(curve);
            }
            return &self.best;
        }

        self.best.clear();
        self.order.clear();
        self.order.extend(0..curves.len());

        // Check n = 1 via exact `leaves_ok` on the actual (possibly clamped)
        // control point for every master before calling `try_with(1, ...)`.
        let n1_leaves_ok = curves.iter().all(|&curve| {
            let mut q = [[0.0; 2]];
            eval_cheb_linear(curve, 1, &mut q);
            leaves_ok(curve, &q, tolerance)
        });
        if n1_leaves_ok && self.try_with(1, curves, tolerance, work) {
            std::mem::swap(&mut self.tried, &mut self.best);
            return &self.best;
        }

        // Exact O(c) certificate for n = 2 (C_2 / 8 = 1/54, affine across VF masters).
        if cert_n2_all(curves, tolerance, work) {
            self.best.resize(2 * curves.len(), [0.0; 2]);
            for (i, &curve) in curves.iter().enumerate() {
                eval_cheb_linear(curve, 2, &mut self.best[i * 2..(i + 1) * 2]);
            }
            return &self.best;
        }

        let max_d3 = curves
            .iter()
            .map(|&curve| {
                let [x, y] = d3_vec(curve);
                x.hypot(y)
            })
            .fold(0.0f64, f64::max);

        // Tight upper bound `most >= 3` from the minimax Chebyshev–Bernstein table.
        // For `n > 6`, the 2-interior-shift boundary stencil from `BETA_TABLE[6]`
        // gives constant `C_TABLE[6]` on pieces 0 and 1.
        let mut most = (3..=MAX_TABLE_N)
            .find(|&n| C_TABLE[n] * max_d3 / (n * n * n) as f64 <= tolerance)
            .unwrap_or_else(|| {
                let need = (C_TABLE[MAX_TABLE_N] * max_d3 / tolerance).cbrt().ceil();
                (need as usize).max(MAX_TABLE_N + 1)
            });

        // Probe n = 2 directly before searching [3, most].
        if self.try_with(2, curves, tolerance, work) {
            std::mem::swap(&mut self.tried, &mut self.best);
            return &self.best;
        }

        let mut least = 3;
        while least < most {
            let n = (least + most) / 2;
            if self.try_with(n, curves, tolerance, work) {
                std::mem::swap(&mut self.tried, &mut self.best);
                most = n;
            } else {
                least = n + 1;
            }
        }
        if self.best.is_empty() {
            self.best.resize(most * curves.len(), [0.0; 2]);
            for (i, &curve) in curves.iter().enumerate() {
                eval_cheb_linear(curve, most, &mut self.best[i * most..(i + 1) * most]);
            }
        }
        &self.best
    }

    /// Whether `n` quadratics keep within `tolerance` of each of `curves` once
    /// all have moved as often: up to 1 round of [`settle_n2_fast`] (2 Gauss–Newton
    /// iterations) for `n == 2` when every master has non-degenerate handles, and
    /// up to [`ROUNDS`] rounds of banded [`settle`] otherwise.
    /// O(c × n) for `c` curves.
    fn try_with(&mut self, n: usize, curves: &[[P; 4]], tolerance: f64, work: &mut usize) -> bool {
        let count = curves.len();
        let n2_fast = n == 2
            && curves.iter().all(|&[p0, c1, c2, p3]| {
                let v0 = minus(c1, p0);
                let v1 = minus(c2, p3);
                dot(v0, v0) > 1e-4 && dot(v1, v1) > 1e-4
            });
        self.tried.clear();
        self.tried.resize(n * count, [0.0; 2]);
        self.moved.clear();
        self.moved.resize(count, None);
        let (mut round, mut at) = (0, 0);
        while at < 2 * count - 1 {
            *work += n;
            let near = if at < count {
                let own = self.order[at];
                let controls = &mut self.tried[n * own..][..n];
                let moved = self.moved[own].unwrap_or_else(|| {
                    eval_cheb_linear(curves[own], n, controls);
                    0
                });
                if n2_fast && moved == 0 && round > 0 {
                    *work += 2;
                    let mut c2 = [controls[0], controls[1]];
                    settle_n2_fast(curves[own], &mut c2);
                    controls[0] = c2[0];
                    controls[1] = c2[1];
                } else {
                    for _ in moved..round {
                        *work += n;
                        settle(curves[own], controls, &mut self.rows, &mut self.sums);
                    }
                }
                self.moved[own] = Some(round);
                close(curves[own], controls, tolerance)
            } else {
                // Between the outlines an interpolated one is as near only where the
                // curves move alike, so halfway from the first to each is compared
                // as well.
                let other = at + 1 - count;
                let [first, other] = [0, other].map(|at| (&curves[at], &self.tried[n * at..][..n]));
                let mid_c: [P; 4] = from_fn(|i| mix(first.0[i], other.0[i], 0.5));
                if n == 2 {
                    let mid_q = [
                        mix(first.1[0], other.1[0], 0.5),
                        mix(first.1[1], other.1[1], 0.5),
                    ];
                    close(mid_c, &mid_q, tolerance)
                } else {
                    let controls: Vec<P> = first
                        .1
                        .iter()
                        .zip(other.1)
                        .map(|(a, b)| mix(*a, *b, 0.5))
                        .collect();
                    close(mid_c, &controls, tolerance)
                }
            };
            if near {
                at += 1;
                continue;
            }
            if n == 1 || (n2_fast && round >= 1) || round == ROUNDS {
                return false;
            }
            if at < count {
                self.order.swap(0, at);
            }
            (round, at) = (round + 1, 0);
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The control points for each of `curves`.
    fn fit(curves: &[[P; 4]], tolerance: f64, work: &mut usize) -> Vec<Vec<P>> {
        let mut fit = Fit::default();
        let controls = fit.fit(curves, tolerance, work);
        let each = controls.chunks_exact(controls.len() / curves.len());
        each.map(<[P]>::to_vec).collect()
    }

    /// The lines that a curve is cut into to measure distances from it.
    const DENSE: usize = 1000;

    /// The quadratics that `controls` make of `curve`. O(n).
    fn quadratics(curve: [P; 4], controls: &[P]) -> Vec<[P; 3]> {
        let n = controls.len();
        (0..n)
            .map(|at| {
                let end = |at: usize| mix(controls[at - 1], controls[at], 0.5);
                let from = if at == 0 { curve[0] } else { end(at) };
                let to = if at + 1 == n { curve[3] } else { end(at + 1) };
                [from, controls[at], to]
            })
            .collect()
    }

    /// The greatest distance of a point of the quadratics from `curve`.
    /// O([`DENSE`]) for each of 64 points a quadratic.
    fn farthest(curve: [P; 4], controls: &[P]) -> f64 {
        let on: Vec<P> = (0..=DENSE)
            .map(|at| cubic(curve, at as f64 / DENSE as f64)[0])
            .collect();
        let mut farthest = 0.0f64;
        for [a, b, c] in quadratics(curve, controls) {
            for at in 0..=64 {
                let t = f64::from(at) / 64.0;
                let [x, y] = mix(mix(a, b, t), mix(b, c, t), t);
                let nearest = on.windows(2).map(|line| {
                    let [u, v]: P = from_fn(|axis| line[1][axis] - line[0][axis]);
                    let [p, q] = [x - line[0][0], y - line[0][1]];
                    let along = (p * u + q * v) / (u * u + v * v);
                    let along = if along > 0.0 { along.min(1.0) } else { 0.0 };
                    (p - along * u).hypot(q - along * v)
                });
                farthest = farthest.max(nearest.fold(f64::MAX, f64::min));
            }
        }
        farthest
    }

    /// Curves of the sizes and bends that glyphs have.
    fn curves() -> Vec<[P; 4]> {
        let mut state = 7u64;
        let mut next = |span: f64| {
            state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(11);
            ((state >> 40) as f64 / (1u64 << 24) as f64 - 0.5) * span
        };
        let mut curves: Vec<[P; 4]> = (0..60)
            .map(|at| {
                let span = [60.0, 400.0, 1500.0][at % 3];
                from_fn(|_| [next(span), next(span)])
            })
            .collect();
        // A quarter of a circle, one with a loop, a cusp, a line, and a point.
        curves.extend([
            [[0.0, 0.0], [0.0, 276.0], [224.0, 500.0], [500.0, 500.0]],
            [[0.0, 0.0], [600.0, 400.0], [-300.0, 400.0], [300.0, 0.0]],
            [[0.0, 0.0], [300.0, 300.0], [0.0, 300.0], [300.0, 0.0]],
            [[0.0, 0.0], [100.0, 0.0], [200.0, 0.0], [300.0, 0.0]],
            [[5.0, 5.0]; 4],
        ]);
        curves
    }

    #[test]
    fn a_quadratic_curve_comes_back() {
        let [p, q, r] = [[0.0, 0.0], [120.0, 700.0], [600.0, 450.0]];
        let raised = [p, mix(p, q, 2.0 / 3.0), mix(r, q, 2.0 / 3.0), r];
        let back = fit(&[raised], 0.5, &mut 0);
        assert_eq!(back[0].len(), 1);
        let [x, y] = minus(back[0][0], q);
        assert!(x.hypot(y) < 1e-9, "{back:?}");
        // A rounded raised quadratic with a zero handle stays one quadratic.
        let corner = [
            [250.0, 1216.0],
            [253.0, 1216.0],
            [254.0, 1216.0],
            [254.0, 1216.0],
        ];
        let back = fit(&[corner], 1.0, &mut 0);
        assert_eq!(back[0].len(), 1);
        assert!(farthest(corner, &back[0]) <= 1.0);
        // A cubic whose handle leaves backwards must not clamp onto the end.
        let back_handle = [[0.0, 0.0], [-6.0, 0.0], [40.0, 0.0], [96.0, 0.0]];
        let fitted = fit(&[back_handle], 0.5, &mut 0);
        assert!(fitted[0].len() > 1, "{fitted:?}");
    }

    #[test]
    fn the_quadratics_keep_within_the_tolerance() {
        for curve in curves() {
            // Alone, and with itself, as one that varies.
            for curves in [&[curve][..], &[curve; 2]] {
                let controls = &fit(curves, 0.5, &mut 0)[0];
                let off = farthest(curve, controls);
                assert!(off < 0.56, "{curve:?} by {controls:?}: {off}");
            }
        }
    }

    #[test]
    fn a_quarter_of_a_circle_takes_three() {
        let quarter = [[0.0, 0.0], [0.0, 276.0], [224.0, 500.0], [500.0, 500.0]];
        let controls = &fit(&[quarter], 0.5, &mut 0)[0];
        assert_eq!(controls.len(), 3);
        // Their ends keep its tangents.
        assert!(controls[0][0].abs() < 1e-3 && controls[0][1] > 0.0);
        assert!((controls[2][1] - 500.0).abs() < 1e-3 && controls[2][0] < 500.0);
    }

    #[test]
    fn a_curve_counts_what_it_tries() {
        // A line whose control points lie far past its ends.
        let line = [[0.0, 0.0], [3e4, 0.0], [-3e4, 0.0], [100.0, 0.0]];
        let mut tried = 0;
        let controls = &fit(&[line], 0.5, &mut tried)[0];
        assert!(tried > 5 * controls.len(), "{tried}, {}", controls.len());
    }

    #[test]
    fn one_number_serves_every_location() {
        let [flat, round] = [
            [[0.0, 0.0], [100.0, 0.0], [200.0, 0.0], [300.0, 0.0]],
            [[0.0, 0.0], [0.0, 552.0], [448.0, 1000.0], [1000.0, 1000.0]],
        ];
        assert_eq!(fit(&[flat], 0.5, &mut 0)[0].len(), 1);
        let both = fit(&[flat, round], 0.5, &mut 0);
        assert_eq!(both[0].len(), both[1].len());
        assert!(farthest(round, &both[1]) <= 0.51);
        // Nor does the curve halfway between them go farther.
        let half = |(a, b): (&P, &P)| mix(*a, *b, 0.5);
        let controls: Vec<P> = both[0].iter().zip(&both[1]).map(half).collect();
        assert!(farthest(from_fn(|at| half((&flat[at], &round[at]))), &controls) <= 0.51);
    }

    /// Exact maximum scalar error `max_{k, u} |e_k(u)|` of the linear C1 spline
    /// with shift vector `beta[0..n]` on a unit cubic (`d3_piece = 1`). O(n).
    fn eval_beta_max_err(n: usize, beta: &[f64]) -> f64 {
        let mut worst = 0.0f64;
        for (k, &dc) in beta.iter().enumerate().take(n) {
            let df = if k == 0 {
                0.0
            } else {
                0.5 * (beta[k - 1] + dc)
            };
            let dt = if k + 1 == n {
                0.0
            } else {
                0.5 * (dc + beta[k + 1])
            };
            let a = 1.0;
            let b = -1.5 - df + 2.0 * dc - dt;
            let c = 0.5 + 2.0 * df - 2.0 * dc;
            let d = -df;
            let val = |u: f64| ((a * u + b) * u + c) * u + d;
            worst = worst.max(val(0.0).abs()).max(val(1.0).abs());
            let disc = 4.0 * b * b - 12.0 * a * c;
            if disc >= 0.0 {
                let sq = disc.sqrt();
                for u in [(-2.0 * b - sq) / (6.0 * a), (-2.0 * b + sq) / (6.0 * a)] {
                    if u > 0.0 && u < 1.0 {
                        worst = worst.max(val(u).abs());
                    }
                }
            }
        }
        worst
    }

    #[test]
    fn minimax_table_matches_exact_error_eval() {
        assert!((C_TABLE[1] - 3.0f64.sqrt() / 36.0).abs() < 1e-15);
        assert!(C_TABLE[1] >= 3.0f64.sqrt() / 36.0);
        assert!((C_TABLE[2] - 4.0 / 27.0).abs() < 1e-15);
        assert!((C_TABLE[2] / 8.0 - C_2_OVER_8).abs() < 1e-15);
        for n in 2..=MAX_TABLE_N {
            let exact = eval_beta_max_err(n, &BETA_TABLE[n][..n]);
            assert!(
                (C_TABLE[n] - exact).abs() < 1e-12,
                "n={n}: table={}, exact={exact}",
                C_TABLE[n]
            );
        }
        // Verify `C_TABLE[6]` holds for all `n >= 6` with the 2-interior-shift
        // boundary stencil `[0.25, b1, b2, 0, ..., 0, -b2, -b1, -0.25]`.
        let b1 = BETA_TABLE[MAX_TABLE_N][1];
        let b2 = BETA_TABLE[MAX_TABLE_N][2];
        for n in [6usize, 7, 8, 12, 16, 32, 64] {
            let mut b = vec![0.0; n];
            b[0] = 0.25;
            b[1] = b1;
            b[2] = b2;
            b[n - 3] = -b2;
            b[n - 2] = -b1;
            b[n - 1] = -0.25;
            let exact = eval_beta_max_err(n, &b);
            assert!(
                (C_TABLE[MAX_TABLE_N] - exact).abs() < 1e-12,
                "n={n}: table={}, exact={exact}",
                C_TABLE[MAX_TABLE_N]
            );
        }
    }

    #[test]
    fn cert_n1_accepts_unclamped_and_rejects_clamped_and_bad_vf_midpoint() {
        let raised = |p: P, q: P, r: P| [p, mix(p, q, 2.0 / 3.0), mix(r, q, 2.0 / 3.0), r];
        let c0 = raised([0.0, 0.0], [100.0, 500.0], [500.0, 400.0]);
        let c1 = raised([0.0, 0.0], [150.0, 450.0], [520.0, 380.0]);
        let mut work = 0;
        assert!(cert_n1_all(&[c0], 0.5, &mut work));
        assert!(work == 1);
        work = 0;
        assert!(cert_n1_all(&[c0, c1], 0.5, &mut work));
        assert!(work == 3);

        // Clamped rounded corner: `mid` passes `p3` backwards, so cert_n1_all must reject
        // it while `fit` still recovers `n = 1` via the guarded `try_with(1, ...)` check.
        let corner = [
            [250.0, 1216.0],
            [253.0, 1216.0],
            [254.0, 1216.0],
            [254.0, 1216.0],
        ];
        assert!(!cert_n1_all(&[corner], 1.0, &mut 0));
        let back = fit(&[corner], 1.0, &mut 0);
        assert_eq!(back[0].len(), 1);
        assert!(farthest(corner, &back[0]) <= 1.0);

        // Backwards handle: both normal and tiny scaled (where C_1 * |d3| <= tol).
        let back_handle = [[0.0, 0.0], [-6.0, 0.0], [40.0, 0.0], [96.0, 0.0]];
        assert!(!cert_n1_all(&[back_handle], 0.5, &mut 0));
        let tiny_back = [[0.0, 0.0], [-0.1, 0.0], [0.8, 0.0], [1.0, 0.0]];
        let [dx, dy] = d3_vec(tiny_back);
        assert!(C_1 * dx.hypot(dy) <= 1.0);
        assert!(!cert_n1_all(&[tiny_back], 1.0, &mut 0));

        // Zero start handle whose unclamped mid lies behind `p3`.
        let zero_clamped = [[0.0, 0.0], [0.0, 0.0], [10.0, 0.0], [9.0, 0.0]];
        assert!(!cert_n1_all(&[zero_clamped], 5.0, &mut 0));

        // VF pair where both masters pass `cert_n1_all` individually, while their
        // midpoint curve has `c1_mid == p0` and `mid_q` behind `t0_mid = normalize(c2 - p0)`.
        let m0 = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 4.0]];
        let m1 = [[0.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, 4.0]];
        let tol = 1.0;
        assert!(cert_n1_all(&[m0], tol, &mut 0));
        assert!(cert_n1_all(&[m1], tol, &mut 0));
        assert!(!cert_n1_all(&[m0, m1], tol, &mut 0));
    }

    #[test]
    fn cert_n2_accepts_valid_and_rejects_bad_tangent_guards() {
        // Cubic where C_1 * |d3| > tol (fails n = 1) but (1/54) * |d3| <= tol (passes n = 2).
        let c = [[0.0, 0.0], [0.0, 15.0], [15.0, 25.0], [25.0, 25.0]];
        let tol = 0.5;
        let [dx, dy] = d3_vec(c);
        let d3_len = dx.hypot(dy);
        assert!(C_1 * d3_len > tol);
        assert!(C_2_OVER_8 * d3_len <= tol);
        let mut work = 0;
        assert!(cert_n2_all(&[c], tol, &mut work));
        assert_eq!(work, 2);

        // Degenerate zero-handle curve whose `leaves_ok` check fails at `p0`.
        let bad_leaf = [[0.0, 0.0], [0.0, 0.0], [0.0, 1.0], [0.0, -4.0]];
        assert!(!cert_n2_all(&[bad_leaf], 5.0, &mut 0));

        // Opposing VF master handles whose midpoint has `c1_mid == p0`, `q0_mid == p0`,
        // and `q1_mid` behind `t0_mid = normalize(c2_mid - p0)` (so `leaves_ok` fails).
        let m0 = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, -4.0]];
        let m1 = [[0.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -4.0]];
        let tol = 5.0;
        assert!(cert_n2_all(&[m0], tol, &mut 0));
        assert!(cert_n2_all(&[m1], tol, &mut 0));
        assert!(!cert_n2_all(&[m0, m1], tol, &mut 0));
    }

    #[test]
    fn settle_n2_fast_converges_and_stays_finite() {
        // Quarter-circle arc slightly too tight for `cert_n2_all` at `tol = 0.5`:
        // `settle_n2_fast` reduces Hausdorff below `tol`.
        let arc = [[0.0, 0.0], [0.0, 40.0], [32.0, 72.0], [72.0, 72.0]];
        let tol = 0.5;
        assert!(!cert_n2_all(&[arc], tol, &mut 0));
        let mut q = [mix(arc[0], arc[1], 0.75), mix(arc[3], arc[2], 0.75)];
        settle_n2_fast(arc, &mut q);
        assert!(q.iter().flatten().all(|v| v.is_finite()));
        assert!(farthest(arc, &q) <= tol, "{}", farthest(arc, &q));

        // Degenerate inputs must never produce NaN or Inf.
        let degenerates = [
            [[5.0, 5.0]; 4],
            [[0.0, 0.0], [100.0, 0.0], [200.0, 0.0], [300.0, 0.0]],
            [[0.0, 0.0], [300.0, 300.0], [0.0, 300.0], [300.0, 0.0]],
            [[0.0, 0.0], [0.0, 0.0], [10.0, 20.0], [30.0, 20.0]],
            [[0.0, 0.0], [10.0, 20.0], [30.0, 20.0], [30.0, 20.0]],
            [[0.0, 0.0], [0.0, 0.0], [10.0, 0.0], [10.0, 0.0]],
        ];
        for curve in degenerates {
            let mut q = [mix(curve[0], curve[1], 0.75), mix(curve[3], curve[2], 0.75)];
            settle_n2_fast(curve, &mut q);
            assert!(
                q.iter().flatten().all(|v| v.is_finite()),
                "non-finite for {curve:?}: {q:?}"
            );
        }
    }

    #[test]
    fn clamped_n1_and_zero_handle_n2_regressions() {
        // Clamped `n = 1` curve where `0.25 * |cross(d3, t1)| > 2 * tol` even though
        // clamping onto `p3` passes `leaves_ok` and stays within tolerance.
        let clamped = [[0.0, 0.0], [10.0, 0.0], [9.8, 0.2], [10.0, 0.0]];
        let [_, t1] = tangents(clamped);
        assert!(0.25 * cross(d3_vec(clamped), t1).abs() > 2.0 * 0.5);
        let fitted = fit(&[clamped], 0.5, &mut 0);
        assert_eq!(fitted[0].len(), 1);
        assert!(farthest(clamped, &fitted[0]) <= 0.5);

        // Zero start handle: `try_with(2, ...)` must fall back to banded `settle` so
        // `Q_0` can slide along `tangents(curve)` and keep `n = 2` (frozen `Q_0` fails).
        let zero_handle = [[0.0, 0.0], [0.0, 0.0], [70.0, 60.0], [50.0, 50.0]];
        assert!(!cert_n2_all(&[zero_handle], 0.5, &mut 0));
        let fitted = fit(&[zero_handle], 0.5, &mut 0);
        assert_eq!(fitted[0].len(), 2);
        assert!(farthest(zero_handle, &fitted[0]) <= 0.5);
    }
}
