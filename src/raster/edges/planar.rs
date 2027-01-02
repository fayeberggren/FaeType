//! Exact unfitted Bézier planarisation via μ-basis / Cayley–Bézout implicitisation.
//!
//! Converts overlapping font-unit outline commands into degree-preserved,
//! non-overlapping `lines`, `quads`, and `cubics` so `Trace::set_planar` feeds
//! the clean (`NUMBERED = false`) rasterisation path on every draw including the
//! first.

use super::form::{Extent, MAX_RAW};
use super::trace::{THIRD, TWO_THIRDS};
use crate::outline::{Command, Hints, MAX_STEMS, Stem};
use crate::raster::FillRule;
#[cfg(any(target_arch = "x86_64", test))]
use crate::simd::Kernel;
#[cfg(target_arch = "x86_64")]
use crate::simd::Level;

/// Hostile / DoS limits guarding planarisation time and memory.
pub(crate) const MAX_IN_CURVES: usize = 512;
pub(crate) const MAX_INTERSECTIONS: usize = 1_024;
pub(crate) const MAX_OUTPUT_ARCS: usize = 2_048;

type P2 = [f64; 2];

/// Degree-preserved curve in 64-bit font units during planarisation.
#[derive(Clone, Copy, Debug)]
enum Curve {
    Line([P2; 2]),
    Quad([P2; 3]),
    Cubic([P2; 4]),
}

/// Planarised, overlap-free font-unit glyph outline with cached metadata.
#[derive(Debug)]
pub struct PlanarGlyph {
    /// Line segments `[ax, ay, ex, ey]`.
    pub lines: Box<[[f32; 4]]>,
    /// Quadratic Bézier segments `[ax, ay, bx, by, ex, ey]`.
    pub quads: Box<[[f32; 6]]>,
    /// Cubic Bézier segments `[ax, ay, bx, by, cx, cy, ex, ey]`.
    pub cubics: Box<[[f32; 8]]>,
    /// Exact elevated-control-point extent matching `form::extent`.
    pub extent: Extent,
    /// Maximum `abs()` magnitude across all raw output control points.
    pub raw_max: f32,
    /// Decoder work matching `FaceInstance::outline`.
    pub work: u64,
    /// CFF stem hints matching `Scratch::hints()`.
    pub hints: Hints,
}

impl PlanarGlyph {
    /// Exact heap bytes owned by this glyph entry for cache budgeting. O(1).
    pub fn bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + std::mem::size_of_val(&*self.lines)
            + std::mem::size_of_val(&*self.quads)
            + std::mem::size_of_val(&*self.cubics)
            + self.hints.stems.capacity() * std::mem::size_of::<Stem>()
            + self.hints.masks.capacity() * std::mem::size_of::<(usize, [u8; MAX_STEMS / 8])>()
    }

    /// Total number of output curves across all degrees. O(1).
    #[inline(always)]
    pub fn curve_count(&self) -> usize {
        self.lines.len() + self.quads.len() + self.cubics.len()
    }
}

#[derive(Clone, Copy)]
struct ArcPiece {
    curve: Curve,
    orig_idx: usize,
    t0_orig: f64,
    t1_orig: f64,
    contour: usize,
    split_start: bool,
    split_end: bool,
}

#[derive(Clone, Copy)]
struct Group {
    rep: usize,
    mult: i32,
    mem_start: u32,
    mem_len: u32,
}

#[derive(Clone, Copy)]
struct ChainInfo {
    arc_start: u32,
    arc_len: u32,
    best_group: usize,
    mult: i32,
    start_pt: P2,
    end_pt: P2,
    start_dir: Option<P2>,
    end_dir: Option<P2>,
    start_v: u32,
    end_v: u32,
    w_left: i32,
    w_right: i32,
    w_known: bool,
}

#[derive(Clone, Copy)]
struct HalfEdge {
    chain: u32,
    is_start: bool,
    pt: P2,
    angle: f64,
    dir: P2,
    dir_ok: bool,
    delta_ccw: i32,
    vert: u32,
}

/// Reusable arena for steady-state zero-heap planarisation.
#[derive(Default)]
pub struct PlanarScratch {
    curves: Vec<Curve>,
    contour_of: Vec<usize>,
    bboxes: Vec<[f64; 4]>,
    grid_l: Vec<u8>,
    grid_t: Vec<u8>,
    grid_ir: Vec<u8>,
    grid_ib: Vec<u8>,
    pairs: Vec<(usize, usize)>,
    split_events: Vec<(usize, f64)>,
    isect_pts: Vec<P2>,
    arcs: Vec<ArcPiece>,
    arc_mids: Vec<P2>,
    mid_order: Vec<usize>,
    arc_group: Vec<usize>,
    groups: Vec<Group>,
    group_members: Vec<usize>,
    contour_spans: Vec<(usize, usize)>,
    hit_pts: Vec<P2>,
    group_visited: Vec<bool>,
    chain_groups: Vec<usize>,
    chain_arcs: Vec<usize>,
    chains: Vec<ChainInfo>,
    half_edges: Vec<HalfEdge>,
    he_order: Vec<usize>,
    vert_counts: Vec<u32>,
    vert_offsets: Vec<u32>,
    vert_cursor: Vec<u32>,
    vert_he: Vec<usize>,
    vert_ok: Vec<bool>,
    vert_done: Vec<bool>,
    bfs_queue: Vec<usize>,
    kept: Vec<Curve>,
    snap_pts: Vec<P2>,
    snap_order: Vec<usize>,
    snap_rep: Vec<u32>,
    out_lines: Vec<[f32; 4]>,
    out_quads: Vec<[f32; 6]>,
    out_cubics: Vec<[f32; 8]>,
}

impl std::fmt::Debug for PlanarScratch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PlanarScratch")
            .field("bytes_kept", &self.bytes_kept())
            .finish_non_exhaustive()
    }
}

impl PlanarScratch {
    /// Total heap bytes currently retained by all reusable vectors. O(1).
    pub fn bytes_kept(&self) -> usize {
        macro_rules! cap_bytes {
            ($($field:ident : $ty:ty),+ $(,)?) => {
                0 $(+ self.$field.capacity() * std::mem::size_of::<$ty>())+
            };
        }
        cap_bytes!(
            curves: Curve,
            contour_of: usize,
            bboxes: [f64; 4],
            grid_l: u8,
            grid_t: u8,
            grid_ir: u8,
            grid_ib: u8,
            pairs: (usize, usize),
            split_events: (usize, f64),
            isect_pts: P2,
            arcs: ArcPiece,
            arc_mids: P2,
            mid_order: usize,
            arc_group: usize,
            groups: Group,
            group_members: usize,
            contour_spans: (usize, usize),
            hit_pts: P2,
            group_visited: bool,
            chain_groups: usize,
            chain_arcs: usize,
            chains: ChainInfo,
            half_edges: HalfEdge,
            he_order: usize,
            vert_counts: u32,
            vert_offsets: u32,
            vert_cursor: u32,
            vert_he: usize,
            vert_ok: bool,
            vert_done: bool,
            bfs_queue: usize,
            kept: Curve,
            snap_pts: P2,
            snap_order: usize,
            snap_rep: u32,
            out_lines: [f32; 4],
            out_quads: [f32; 6],
            out_cubics: [f32; 8],
        )
    }
}

#[inline(always)]
fn add(a: P2, b: P2) -> P2 {
    [a[0] + b[0], a[1] + b[1]]
}
#[inline(always)]
fn sub(a: P2, b: P2) -> P2 {
    [a[0] - b[0], a[1] - b[1]]
}
#[inline(always)]
fn scale(a: P2, s: f64) -> P2 {
    [a[0] * s, a[1] * s]
}
#[inline(always)]
fn dot(a: P2, b: P2) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}
#[inline(always)]
fn cross(a: P2, b: P2) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}
#[inline(always)]
fn dist2(a: P2, b: P2) -> f64 {
    let d = sub(a, b);
    dot(d, d)
}
#[inline(always)]
fn lerp(a: P2, b: P2, t: f64) -> P2 {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
}

impl Curve {
    /// Start point of the curve. O(1).
    #[inline(always)]
    fn start(&self) -> P2 {
        match *self {
            Curve::Line([a, _]) | Curve::Quad([a, _, _]) | Curve::Cubic([a, _, _, _]) => a,
        }
    }

    /// End point of the curve. O(1).
    #[inline(always)]
    fn end(&self) -> P2 {
        match *self {
            Curve::Line([_, e]) | Curve::Quad([_, _, e]) | Curve::Cubic([_, _, _, e]) => e,
        }
    }

    /// Curve with reversed parameterisation. O(1).
    #[inline(always)]
    fn reversed(&self) -> Curve {
        match *self {
            Curve::Line([a, b]) => Curve::Line([b, a]),
            Curve::Quad([a, b, c]) => Curve::Quad([c, b, a]),
            Curve::Cubic([a, b, c, d]) => Curve::Cubic([d, c, b, a]),
        }
    }

    /// Evaluates the curve at parameter `t`. O(1).
    #[inline(always)]
    fn eval(&self, t: f64) -> P2 {
        let mt = 1.0 - t;
        match *self {
            Curve::Line([a, b]) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t],
            Curve::Quad([a, b, c]) => {
                let w0 = mt * mt;
                let w1 = 2.0 * mt * t;
                let w2 = t * t;
                [
                    w0 * a[0] + w1 * b[0] + w2 * c[0],
                    w0 * a[1] + w1 * b[1] + w2 * c[1],
                ]
            }
            Curve::Cubic([a, b, c, d]) => {
                let mt2 = mt * mt;
                let t2 = t * t;
                let w0 = mt2 * mt;
                let w1 = 3.0 * mt2 * t;
                let w2 = 3.0 * mt * t2;
                let w3 = t2 * t;
                [
                    w0 * a[0] + w1 * b[0] + w2 * c[0] + w3 * d[0],
                    w0 * a[1] + w1 * b[1] + w2 * c[1] + w3 * d[1],
                ]
            }
        }
    }

    /// First derivative at parameter `t`. O(1).
    #[inline(always)]
    fn deriv(&self, t: f64) -> P2 {
        let mt = 1.0 - t;
        match *self {
            Curve::Line([a, b]) => sub(b, a),
            Curve::Quad([a, b, c]) => {
                let d0 = sub(b, a);
                let d1 = sub(c, b);
                [
                    2.0 * (mt * d0[0] + t * d1[0]),
                    2.0 * (mt * d0[1] + t * d1[1]),
                ]
            }
            Curve::Cubic([a, b, c, d]) => {
                let d0 = sub(b, a);
                let d1 = sub(c, b);
                let d2 = sub(d, c);
                let w0 = 3.0 * mt * mt;
                let w1 = 6.0 * mt * t;
                let w2 = 3.0 * t * t;
                [
                    w0 * d0[0] + w1 * d1[0] + w2 * d2[0],
                    w0 * d0[1] + w1 * d1[1] + w2 * d2[1],
                ]
            }
        }
    }

    /// Control-polygon axis-aligned bounding box `[min_x, min_y, max_x, max_y]`. O(1).
    #[inline(always)]
    fn bbox(&self) -> [f64; 4] {
        match *self {
            Curve::Line([a, b]) => [
                a[0].min(b[0]),
                a[1].min(b[1]),
                a[0].max(b[0]),
                a[1].max(b[1]),
            ],
            Curve::Quad([a, b, c]) => [
                a[0].min(b[0]).min(c[0]),
                a[1].min(b[1]).min(c[1]),
                a[0].max(b[0]).max(c[0]),
                a[1].max(b[1]).max(c[1]),
            ],
            Curve::Cubic([a, b, c, d]) => [
                a[0].min(b[0]).min(c[0]).min(d[0]),
                a[1].min(b[1]).min(c[1]).min(d[1]),
                a[0].max(b[0]).max(c[0]).max(d[0]),
                a[1].max(b[1]).max(c[1]).max(d[1]),
            ],
        }
    }

    /// Exact de Casteljau split at parameter `t`. O(1).
    #[inline(always)]
    fn split_at(&self, t: f64) -> (Curve, Curve) {
        match *self {
            Curve::Line([a, b]) => {
                let m = lerp(a, b, t);
                (Curve::Line([a, m]), Curve::Line([m, b]))
            }
            Curve::Quad([a, b, c]) => {
                let ab = lerp(a, b, t);
                let bc = lerp(b, c, t);
                let m = lerp(ab, bc, t);
                (Curve::Quad([a, ab, m]), Curve::Quad([m, bc, c]))
            }
            Curve::Cubic([a, b, c, d]) => {
                let ab = lerp(a, b, t);
                let bc = lerp(b, c, t);
                let cd = lerp(c, d, t);
                let abc = lerp(ab, bc, t);
                let bcd = lerp(bc, cd, t);
                let m = lerp(abc, bcd, t);
                (Curve::Cubic([a, ab, abc, m]), Curve::Cubic([m, bcd, cd, d]))
            }
        }
    }

    /// Exact subcurve on `[t0, t1]`. O(1).
    #[inline(always)]
    fn subcurve(&self, t0: f64, t1: f64) -> Curve {
        if t0 <= 0.0 && t1 >= 1.0 {
            return *self;
        }
        let (_, right) = self.split_at(t0);
        if t1 >= 1.0 {
            return right;
        }
        let u = ((t1 - t0) / (1.0 - t0)).clamp(0.0, 1.0);
        right.split_at(u).0
    }

    /// Exact degree elevation to cubic control points. O(1).
    #[inline(always)]
    fn to_cubic(self) -> [P2; 4] {
        match self {
            Curve::Line([a, b]) => [a, lerp(a, b, 1.0 / 3.0), lerp(a, b, 2.0 / 3.0), b],
            Curve::Quad([a, b, c]) => [a, lerp(a, b, 2.0 / 3.0), lerp(c, b, 2.0 / 3.0), c],
            Curve::Cubic(pts) => pts,
        }
    }

    /// Control-polygon arc length upper bound. O(1).
    #[inline(always)]
    fn poly_len(&self) -> f64 {
        match *self {
            Curve::Line([a, b]) => dist2(a, b).sqrt(),
            Curve::Quad([a, b, c]) => dist2(a, b).sqrt() + dist2(b, c).sqrt(),
            Curve::Cubic([a, b, c, d]) => {
                dist2(a, b).sqrt() + dist2(b, c).sqrt() + dist2(c, d).sqrt()
            }
        }
    }

    /// Outgoing unit tangent at `t = 0`, or `None` when degenerate or a cusp. O(1).
    #[inline(always)]
    fn start_unit_dir(&self) -> Option<P2> {
        let l = self.poly_len();
        let len2 = l * l;
        let v = match *self {
            Curve::Line([a, b]) | Curve::Quad([a, b, _]) | Curve::Cubic([a, b, _, _]) => sub(b, a),
        };
        let v2 = dot(v, v);
        if v2 <= 1e-12 * len2.max(1e-24) {
            return None;
        }
        Some(scale(v, 1.0 / v2.sqrt()))
    }

    /// Forward unit tangent at `t = 1`, or `None` when degenerate or a cusp. O(1).
    #[inline(always)]
    fn end_unit_dir(&self) -> Option<P2> {
        let l = self.poly_len();
        let len2 = l * l;
        let v = match *self {
            Curve::Line([a, b]) | Curve::Quad([_, a, b]) | Curve::Cubic([_, _, a, b]) => sub(b, a),
        };
        let v2 = dot(v, v);
        if v2 <= 1e-12 * len2.max(1e-24) {
            return None;
        }
        Some(scale(v, 1.0 / v2.sqrt()))
    }
}

/// Exact twice-signed-area contribution of a curve relative to the origin. O(1).
#[inline(always)]
fn signed_area2(c: &Curve) -> f64 {
    match *c {
        Curve::Line([a, b]) => cross(a, b),
        Curve::Quad([a, b, e]) => (2.0 * (cross(a, b) + cross(b, e)) + cross(a, e)) * (1.0 / 3.0),
        Curve::Cubic([a, b, c, e]) => {
            let near = 2.0 * (cross(a, b) + cross(c, e)) + cross(a, c) + cross(b, c) + cross(b, e);
            (3.0 * near + cross(a, e)) * 0.1
        }
    }
}

/// Separating chord-strip test proving `a` and `b` disjoint without implicitisation. O(1).
#[inline(always)]
fn separated_by_chord_one_way(a: &Curve, b: &Curve, tol: f64) -> bool {
    let (a0, a_end) = (a.start(), a.end());
    let d = sub(a_end, a0);
    let l2 = dot(d, d);
    if l2 <= 1e-24 {
        return false;
    }
    let h = |p: P2| (p[0] - a0[0]) * d[1] - (p[1] - a0[1]) * d[0];
    let (lo_a, hi_a) = match *a {
        Curve::Line(_) => (0.0, 0.0),
        Curve::Quad([_, p1, _]) => {
            let h1 = h(p1) * 0.5;
            (h1.min(0.0), h1.max(0.0))
        }
        Curve::Cubic([_, p1, p2, _]) => {
            let h1 = h(p1);
            let h2 = h(p2);
            let f = if h1 * h2 > 0.0 { 0.75 } else { 4.0 / 9.0 };
            (f * h1.min(h2).min(0.0), f * h1.max(h2).max(0.0))
        }
    };
    let (lo_b, hi_b) = match *b {
        Curve::Line([q0, q1]) => {
            let (v0, v1) = (h(q0), h(q1));
            (v0.min(v1), v0.max(v1))
        }
        Curve::Quad([q0, q1, q2]) => {
            let (v0, v1, v2) = (h(q0), h(q1), h(q2));
            (v0.min(v1).min(v2), v0.max(v1).max(v2))
        }
        Curve::Cubic([q0, q1, q2, q3]) => {
            let (v0, v1, v2, v3) = (h(q0), h(q1), h(q2), h(q3));
            (v0.min(v1).min(v2).min(v3), v0.max(v1).max(v2).max(v3))
        }
    };
    let pad = tol * l2.sqrt() * 2.0;
    lo_b > hi_a + pad || hi_b < lo_a - pad
}

#[inline(always)]
fn separated_by_chord(a: &Curve, b: &Curve, tol: f64) -> bool {
    separated_by_chord_one_way(a, b, tol) || separated_by_chord_one_way(b, a, tol)
}

/// Evaluates Bernstein polynomial `c` (degree <= 9) and its derivative at `t`.
/// O(d²) for degree `d = c.len() - 1`.
#[inline(always)]
fn bernstein_eval_deriv(c: &[f64], t: f64) -> (f64, f64) {
    let n = c.len() - 1;
    let mut b = [0.0f64; 10];
    b[..=n].copy_from_slice(c);
    let mt = 1.0 - t;
    for r in 1..n {
        for i in 0..=(n - r) {
            b[i] = mt * b[i] + t * b[i + 1];
        }
    }
    (mt * b[0] + t * b[1], (n as f64) * (b[1] - b[0]))
}

/// Splits Bernstein polynomial `c` (degree <= 9) at `t = 0.5`.
/// O(d²) for degree `d = c.len() - 1`.
#[inline(always)]
fn bernstein_halve(c: &[f64], left: &mut [f64], right: &mut [f64]) {
    let n = c.len() - 1;
    let mut b = [0.0f64; 10];
    b[..=n].copy_from_slice(c);
    left[0] = b[0];
    right[n] = b[n];
    for r in 1..=n {
        for i in 0..=(n - r) {
            b[i] = 0.5 * (b[i] + b[i + 1]);
        }
        left[r] = b[0];
        right[n - r] = b[n - r];
    }
}

/// Counts sign changes and computes `[min, max]` of Bernstein coefficients `c`.
/// O(d) for degree `d = c.len() - 1`.
#[inline(always)]
fn bernstein_sign_changes(c: &[f64], eps: f64) -> (usize, f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    let mut changes = 0usize;
    let mut prev_sign = 0i8;
    for &v in c {
        if v < lo {
            lo = v;
        }
        if v > hi {
            hi = v;
        }
        let s = if v > eps {
            1
        } else if v < -eps {
            -1
        } else {
            0
        };
        if s != 0 {
            if prev_sign != 0 && s != prev_sign {
                changes += 1;
            }
            prev_sign = s;
        }
    }
    (changes, lo, hi)
}

/// Safeguarded Newton–bisection refinement of a bracketed unique root of
/// Bernstein polynomial `c` on `[0, 1]`. O(`iters` · d²) for degree `d`.
#[inline(always)]
fn refine_bernstein_root(c: &[f64], f_eps: f64, span_eps: f64, iters: usize) -> f64 {
    let n = c.len() - 1;
    let fa = c[0];
    let fb = c[n];
    if fa == 0.0 {
        return 0.0;
    }
    if fb == 0.0 {
        return 1.0;
    }
    let (mut a, mut b) = (0.0f64, 1.0f64);
    let mut u = (-fa / (fb - fa)).clamp(0.05, 0.95);
    for _ in 0..iters {
        let (fu, dfu) = bernstein_eval_deriv(c, u);
        if fu.abs() <= f_eps || (b - a) < span_eps {
            break;
        }
        if (fa < 0.0) == (fu < 0.0) {
            a = u;
        } else {
            b = u;
        }
        let next = if dfu.abs() > 1e-30 {
            u - fu / dfu
        } else {
            0.5 * (a + b)
        };
        u = if next > a && next < b {
            next
        } else {
            0.5 * (a + b)
        };
    }
    u
}

/// Clusters 2D points within `eps` via x-sorted greedy sweep, writing each
/// point's canonical cluster representative index into `reps`.
/// O(p log p + p · k) for `p` points and `k` points per `eps`-wide x-slab.
fn cluster_points_x(pts: &[P2], order: &mut Vec<usize>, reps: &mut Vec<u32>, eps: f64) {
    let n = pts.len();
    order.clear();
    order.extend(0..n);
    order.sort_unstable_by(|&a, &b| pts[a][0].total_cmp(&pts[b][0]));
    reps.clear();
    reps.resize(n, u32::MAX);
    let eps2 = eps * eps;
    for pos in 0..n {
        let i = order[pos];
        if reps[i] != u32::MAX {
            continue;
        }
        let pi = pts[i];
        reps[i] = i as u32;
        for &j in &order[(pos + 1)..] {
            if pts[j][0] - pi[0] > eps {
                break;
            }
            if reps[j] == u32::MAX && dist2(pi, pts[j]) <= eps2 {
                reps[j] = i as u32;
            }
        }
    }
}

/// Stack-allocated root isolator for Bernstein polynomial `c` (degree <= 9).
/// Returns `None` if root storage overflows or subdivision exceeds the node budget.
/// O(d² · R · log(1/eps)) for degree `d` and `R` roots.
fn isolate_bernstein_roots_stack(c: &[f64], scale_g: f64, roots: &mut [f64; 12]) -> Option<usize> {
    let n = c.len() - 1;
    let eps_zero = 1e-11 * scale_g.max(1e-30);
    let mut n_roots = 0usize;

    let mut push_root = |r: f64| -> bool {
        let r = r.clamp(0.0, 1.0);
        for &x in &roots[..n_roots] {
            if (x - r).abs() < 1e-7 {
                return true;
            }
        }
        if n_roots >= 12 {
            return false;
        }
        roots[n_roots] = r;
        n_roots += 1;
        true
    };

    let (ch0, lo0, hi0) = bernstein_sign_changes(c, eps_zero);
    if lo0 > eps_zero || hi0 < -eps_zero {
        return Some(0);
    }
    if ch0 == 0 {
        if c[0].abs() <= eps_zero && !push_root(0.0) {
            return None;
        }
        if c[n].abs() <= eps_zero && !push_root(1.0) {
            return None;
        }
        if c[0].abs() > eps_zero && c[n].abs() > eps_zero {
            let (vm, _) = bernstein_eval_deriv(c, 0.5);
            if vm.abs() <= 1e-7 * scale_g.max(1e-30) && !push_root(0.5) {
                return None;
            }
        }
        return Some(n_roots);
    }
    if ch0 == 1 && c[0].abs() > eps_zero && c[n].abs() > eps_zero && (c[0] * c[n] < 0.0) {
        let u = refine_bernstein_root(c, 1e-13 * scale_g.max(1e-30), 1e-12, 12);
        return push_root(u).then_some(n_roots);
    }

    type RootTask = ([f64; 10], f64, f64, u8);
    let mut stack: [std::mem::MaybeUninit<RootTask>; 48] =
        [const { std::mem::MaybeUninit::uninit() }; 48];
    let mut init = [0.0f64; 10];
    init[..=n].copy_from_slice(c);
    stack[0].write((init, 0.0, 1.0, 0));
    let mut sp = 1usize;
    let mut nodes = 0usize;

    while sp > 0 {
        sp -= 1;
        // SAFETY: `sp` only reads slots previously initialised via `write`.
        let (poly, t0, t1, depth) = unsafe { stack[sp].assume_init() };
        nodes += 1;
        if nodes > 256 {
            return None;
        }
        let p = &poly[..=n];
        let (changes, lo, hi) = bernstein_sign_changes(p, eps_zero);
        if lo > eps_zero || hi < -eps_zero {
            continue;
        }
        if p[0].abs() <= eps_zero && !push_root(t0) {
            return None;
        }
        if p[n].abs() <= eps_zero && !push_root(t1) {
            return None;
        }
        if changes == 0 {
            if p[0].abs() > eps_zero && p[n].abs() > eps_zero {
                let (vm, _) = bernstein_eval_deriv(p, 0.5);
                if vm.abs() <= 1e-7 * scale_g.max(1e-30) && !push_root(0.5 * (t0 + t1)) {
                    return None;
                }
            }
            continue;
        }
        if depth >= 26 || (t1 - t0) < 1e-9 || sp + 2 > 48 {
            let tm = 0.5 * (t0 + t1);
            let (vm, _) = bernstein_eval_deriv(p, 0.5);
            if (vm.abs() <= 1e-5 * scale_g.max(1e-30) || (p[0] * p[n] <= 0.0)) && !push_root(tm) {
                return None;
            }
            continue;
        }
        if changes == 1 && p[0].abs() > eps_zero && p[n].abs() > eps_zero && (p[0] * p[n] < 0.0) {
            let u = refine_bernstein_root(p, 1e-13 * scale_g.max(1e-30), 1e-12, 12);
            if !push_root(t0 + u * (t1 - t0)) {
                return None;
            }
            continue;
        }
        let mut left = [0.0f64; 10];
        let mut right = [0.0f64; 10];
        bernstein_halve(p, &mut left[..=n], &mut right[..=n]);
        let tm = 0.5 * (t0 + t1);
        stack[sp].write((right, tm, t1, depth + 1));
        stack[sp + 1].write((left, t0, tm, depth + 1));
        sp += 2;
    }
    Some(n_roots)
}

#[inline(always)]
fn bern_mul_3x3(a: [f64; 4], b: [f64; 4]) -> [f64; 7] {
    [
        a[0] * b[0],
        0.5 * (a[0] * b[1] + a[1] * b[0]),
        (3.0 * (a[0] * b[2] + a[2] * b[0]) + 9.0 * a[1] * b[1]) * (1.0 / 15.0),
        (a[0] * b[3] + a[3] * b[0] + 9.0 * (a[1] * b[2] + a[2] * b[1])) * 0.05,
        (3.0 * (a[1] * b[3] + a[3] * b[1]) + 9.0 * a[2] * b[2]) * (1.0 / 15.0),
        0.5 * (a[2] * b[3] + a[3] * b[2]),
        a[3] * b[3],
    ]
}

#[inline(always)]
fn bern_mul_6x3(a: [f64; 7], b: [f64; 4]) -> [f64; 10] {
    const C6: [f64; 7] = [1.0, 6.0, 15.0, 20.0, 15.0, 6.0, 1.0];
    const C3: [f64; 4] = [1.0, 3.0, 3.0, 1.0];
    const INV_C9: [f64; 10] = [
        1.0,
        1.0 / 9.0,
        1.0 / 36.0,
        1.0 / 84.0,
        1.0 / 126.0,
        1.0 / 126.0,
        1.0 / 84.0,
        1.0 / 36.0,
        1.0 / 9.0,
        1.0,
    ];
    let mut out = [0.0f64; 10];
    for i in 0..7 {
        let ai = a[i] * C6[i];
        for j in 0..4 {
            out[i + j] += ai * b[j] * C3[j];
        }
    }
    for k in 0..10 {
        out[k] *= INV_C9[k];
    }
    out
}

#[inline(always)]
fn bern_sq_2(u: [f64; 3]) -> [f64; 5] {
    [
        u[0] * u[0],
        u[0] * u[1],
        (u[0] * u[2] + 2.0 * u[1] * u[1]) * (1.0 / 3.0),
        u[1] * u[2],
        u[2] * u[2],
    ]
}

#[inline(always)]
fn bern_elev_2_to_4(v: [f64; 3]) -> [f64; 5] {
    [
        v[0],
        0.5 * (v[0] + v[1]),
        (v[0] + 4.0 * v[1] + v[2]) * (1.0 / 6.0),
        0.5 * (v[1] + v[2]),
        v[2],
    ]
}

/// Closed-form crunode (self-intersection) solver for a polynomial cubic. O(1).
fn cubic_self_intersection(pts: [P2; 4]) -> Option<(f64, f64)> {
    let [p0, p1, p2, p3] = pts;
    let c1 = scale(sub(p1, p0), 3.0);
    let c2 = [
        3.0 * (p0[0] - 2.0 * p1[0] + p2[0]),
        3.0 * (p0[1] - 2.0 * p1[1] + p2[1]),
    ];
    let c3 = [
        -p0[0] + 3.0 * p1[0] - 3.0 * p2[0] + p3[0],
        -p0[1] + 3.0 * p1[1] - 3.0 * p2[1] + p3[1],
    ];
    let delta = cross(c2, c3);
    let sc2 = dot(c1, c1) + dot(c2, c2) + dot(c3, c3);
    if delta.abs() <= 1e-12 * sc2 {
        return None;
    }
    let sigma = (c3[0] * c1[1] - c3[1] * c1[0]) / delta;
    let tau = (c1[0] * c2[1] - c1[1] * c2[0]) / delta;
    let disc = 4.0 * tau - 3.0 * sigma * sigma;
    if disc <= 1e-14 {
        return None;
    }
    let root = disc.sqrt();
    let t1 = 0.5 * (sigma - root);
    let t2 = 0.5 * (sigma + root);
    if t1 > 1e-7 && t2 < 1.0 - 1e-7 && t2 - t1 > 1e-7 {
        Some((t1, t2))
    } else {
        None
    }
}

struct HitBuf {
    data: [(f64, f64); 16],
    len: usize,
    overflow: bool,
}

impl HitBuf {
    #[inline(always)]
    fn new() -> Self {
        Self {
            data: [(0.0, 0.0); 16],
            len: 0,
            overflow: false,
        }
    }
    #[inline(always)]
    fn clear(&mut self) {
        self.len = 0;
        self.overflow = false;
    }
    #[inline(always)]
    fn push(&mut self, s: f64, t: f64) {
        let s = s.clamp(0.0, 1.0);
        let t = t.clamp(0.0, 1.0);
        for &(hs, ht) in &self.data[..self.len] {
            if (hs - s).abs() < 1e-7 && (ht - t).abs() < 1e-7 {
                return;
            }
        }
        if self.len >= 16 {
            self.overflow = true;
            return;
        }
        self.data[self.len] = (s, t);
        self.len += 1;
    }
    #[inline(always)]
    fn push_swapped(&mut self, s: f64, t: f64, swap: bool) {
        if swap {
            self.push(t, s);
        } else {
            self.push(s, t);
        }
    }
    #[inline(always)]
    fn as_slice(&self) -> &[(f64, f64)] {
        &self.data[..self.len]
    }
}

/// Three-step safeguarded 2D Newton polish for intersection `(s, t)`. O(1).
#[inline(always)]
fn polish_2d(a: &Curve, b: &Curve, mut s: f64, mut t: f64) -> (f64, f64, f64) {
    for _ in 0..3 {
        let d = sub(a.eval(s), b.eval(t));
        let err2 = dot(d, d);
        if err2 <= 1e-24 {
            return (s, t, err2);
        }
        let da = a.deriv(s);
        let db = b.deriv(t);
        let det = cross(da, db);
        if det.abs() <= 1e-14 * (dot(da, da) + dot(db, db)).max(1e-30) {
            return (s, t, err2);
        }
        let ds = (-d[0] * db[1] + d[1] * db[0]) / det;
        let dt = (-d[0] * da[1] + d[1] * da[0]) / det;
        let ns = (s + ds).clamp(0.0, 1.0);
        let nt = (t + dt).clamp(0.0, 1.0);
        let nd = sub(a.eval(ns), b.eval(nt));
        if dot(nd, nd) < err2 {
            s = ns;
            t = nt;
        } else {
            return (s, t, err2);
        }
    }
    let d = sub(a.eval(s), b.eval(t));
    (s, t, dot(d, d))
}

/// Exact line-line intersection including collinear overlap endpoints. O(1).
fn intersect_line_line(a: [P2; 2], b: [P2; 2], tol: f64, hits: &mut HitBuf) {
    let da = sub(a[1], a[0]);
    let db = sub(b[1], b[0]);
    let la2 = dot(da, da);
    let lb2 = dot(db, db);
    if la2 <= 1e-24 || lb2 <= 1e-24 {
        return;
    }
    let denom = cross(da, db);
    let rel = sub(b[0], a[0]);
    if denom.abs() > 1e-12 * (la2 * lb2).sqrt() {
        let s = cross(rel, db) / denom;
        let t = cross(rel, da) / denom;
        if (-1e-7..=1.0 + 1e-7).contains(&s) && (-1e-7..=1.0 + 1e-7).contains(&t) {
            let sc = s.clamp(0.0, 1.0);
            let tc = t.clamp(0.0, 1.0);
            if dist2(lerp(a[0], a[1], sc), lerp(b[0], b[1], tc)) <= tol * tol {
                hits.push(sc, tc);
            }
        }
    } else {
        let perp = cross(rel, da).abs() / la2.sqrt();
        if perp <= tol {
            for (t, p) in [(0.0, b[0]), (1.0, b[1])] {
                let s = dot(sub(p, a[0]), da) / la2;
                if (-1e-7..=1.0 + 1e-7).contains(&s) {
                    hits.push(s, t);
                }
            }
            for (s, p) in [(0.0, a[0]), (1.0, a[1])] {
                let t = dot(sub(p, b[0]), db) / lb2;
                if (-1e-7..=1.0 + 1e-7).contains(&t) {
                    hits.push(s, t);
                }
            }
        }
    }
}

/// Inverts a collinear quadratic `Q([p0, p1, p2])` at point `p` along axis `p2 - p0`. O(1).
fn invert_collinear_quad(pts: [P2; 3], p: P2) -> f64 {
    let [p0, p1, p2] = pts;
    let u = sub(p2, p0);
    let l2 = dot(u, u);
    if l2 <= 1e-24 {
        return 0.0;
    }
    let a1 = dot(sub(p1, p0), u) / l2;
    let ap = dot(sub(p, p0), u) / l2;
    let c2 = 1.0 - 2.0 * a1;
    let c1 = 2.0 * a1;
    let c0 = -ap;
    if c2.abs() <= 1e-12 {
        return if c1.abs() > 1e-30 {
            (ap / c1).clamp(0.0, 1.0)
        } else {
            0.0
        };
    }
    let disc = (c1 * c1 - 4.0 * c2 * c0).max(0.0).sqrt();
    let s1 = (-c1 + disc) / (2.0 * c2);
    let s2 = (-c1 - disc) / (2.0 * c2);
    if (-1e-6..=1.0 + 1e-6).contains(&s1) {
        s1.clamp(0.0, 1.0)
    } else {
        s2.clamp(0.0, 1.0)
    }
}

/// Solves `c2·t² + c1·t + c0 = 0` via the Citardauq form when `disc >= 0.0`. O(1).
#[inline(always)]
fn quad_two_roots(c0: f64, c1: f64, c2: f64, disc: f64) -> (f64, f64) {
    let r = disc.sqrt();
    let q = -0.5 * (c1 + r.copysign(c1));
    let t1 = if q.abs() > 1e-30 {
        q / c2
    } else {
        -c1 / (2.0 * c2)
    };
    let t2 = if q.abs() > 1e-30 { c0 / q } else { t1 };
    (t1, t2)
}

/// Line vs quadratic/cubic intersection via signed-distance root isolation.
/// Returns `false` on overflow.
/// O(1) for quadratics; O(d² · R · log(1/eps)) for cubics (`d = 3`).
fn intersect_line_curve(a: [P2; 2], b: &Curve, tol: f64, swap: bool, hits: &mut HitBuf) -> bool {
    let da = sub(a[1], a[0]);
    let la2 = dot(da, da);
    if la2 <= 1e-24 {
        return true;
    }
    let inv_la = 1.0 / la2.sqrt();
    let nx = -da[1] * inv_la;
    let ny = da[0] * inv_la;
    let signed_dist = |p: P2| (p[0] - a[0][0]) * nx + (p[1] - a[0][1]) * ny;

    let mut add_t = |t: f64| {
        let p = b.eval(t);
        let s = dot(sub(p, a[0]), da) / la2;
        if (-1e-7..=1.0 + 1e-7).contains(&s) {
            let sc = s.clamp(0.0, 1.0);
            let pa = lerp(a[0], a[1], sc);
            if dist2(pa, p) <= tol * tol * 16.0 {
                hits.push_swapped(sc, t, swap);
            }
        }
    };

    match *b {
        Curve::Line(_) => unreachable!("line-line handled by intersect_pair_mubasis"),
        Curve::Quad([q0, q1, q2]) => {
            let h = [signed_dist(q0), signed_dist(q1), signed_dist(q2)];
            let lo = h[0].min(h[1]).min(h[2]);
            let hi = h[0].max(h[1]).max(h[2]);
            if lo > tol || hi < -tol {
                return true;
            }
            if hi - lo <= tol && lo.abs() <= tol {
                add_t(0.0);
                add_t(1.0);
                for (s, pa) in [(0.0, a[0]), (1.0, a[1])] {
                    let t = invert_collinear_quad([q0, q1, q2], pa);
                    if dist2(b.eval(t), pa) <= tol * tol * 16.0 {
                        hits.push_swapped(s, t, swap);
                    }
                }
                return !hits.overflow;
            }
            let c0 = h[0];
            let c1 = 2.0 * (h[1] - h[0]);
            let c2 = h[0] - 2.0 * h[1] + h[2];
            if c2.abs() <= 1e-12 * (c0.abs() + c1.abs()).max(1e-30) {
                if c1.abs() > 1e-15 {
                    let t = -c0 / c1;
                    if (-1e-7..=1.0 + 1e-7).contains(&t) {
                        add_t(t.clamp(0.0, 1.0));
                    }
                }
            } else {
                let disc = c1 * c1 - 4.0 * c2 * c0;
                if disc >= 0.0 {
                    let (t1, t2) = quad_two_roots(c0, c1, c2, disc);
                    if (-1e-7..=1.0 + 1e-7).contains(&t1) {
                        add_t(t1.clamp(0.0, 1.0));
                    }
                    if (-1e-7..=1.0 + 1e-7).contains(&t2) {
                        add_t(t2.clamp(0.0, 1.0));
                    }
                } else {
                    let te = (-c1 / (2.0 * c2)).clamp(0.0, 1.0);
                    let val = (c2 * te + c1) * te + c0;
                    if val.abs() <= tol {
                        add_t(te);
                    }
                }
            }
        }
        Curve::Cubic([q0, q1, q2, q3]) => {
            let h = [
                signed_dist(q0),
                signed_dist(q1),
                signed_dist(q2),
                signed_dist(q3),
            ];
            let lo = h[0].min(h[1]).min(h[2]).min(h[3]);
            let hi = h[0].max(h[1]).max(h[2]).max(h[3]);
            if lo > tol || hi < -tol {
                return true;
            }
            let sc = hi.abs().max(lo.abs());
            if sc <= tol {
                add_t(0.0);
                add_t(1.0);
                return !hits.overflow;
            }
            let mut roots = [0.0f64; 12];
            let nr = match isolate_bernstein_roots_stack(&h, sc, &mut roots) {
                Some(nr) => nr,
                None => return false,
            };
            for &t in &roots[..nr] {
                add_t(t);
            }
        }
    }
    !hits.overflow
}

/// Quadratic vs quadratic/cubic intersection via μ-basis implicitisation.
/// Returns `false` on root-isolator or hit-buffer overflow.
/// O(d² · R · log(1/eps)) for resultant degree `d <= 6` and `R <= 6` roots.
fn intersect_quad_curve_mubasis(
    a_pts: [P2; 3],
    b: &Curve,
    tol: f64,
    swap: bool,
    hits: &mut HitBuf,
) -> bool {
    let [p0, p1, p2] = a_pts;
    let a1 = scale(sub(p1, p0), 2.0);
    let a2 = [p0[0] - 2.0 * p1[0] + p2[0], p0[1] - 2.0 * p1[1] + p2[1]];
    let d = cross(a1, a2);
    let sc_a = dot(a1, a1) + dot(a2, a2);
    if d.abs() <= 1e-11 * sc_a {
        let mut tmp = HitBuf::new();
        if !intersect_line_curve([p0, p2], b, tol, false, &mut tmp) {
            return false;
        }
        let a_curve = Curve::Quad(a_pts);
        for &(_, t) in tmp.as_slice() {
            let pt = b.eval(t);
            let s = invert_collinear_quad(a_pts, pt);
            if dist2(a_curve.eval(s), pt) <= tol * tol * 16.0 {
                hits.push_swapped(s, t, swap);
            }
        }
        return !hits.overflow;
    }
    let l0 = |p: P2| a2[1] * (p[0] - p0[0]) - a2[0] * (p[1] - p0[1]);
    let l1 = |p: P2| a1[0] * (p[1] - p0[1]) - a1[1] * (p[0] - p0[0]);
    let a_curve = Curve::Quad(a_pts);

    let mut roots = [0.0f64; 12];
    let nr = match *b {
        Curve::Line(_) => unreachable!("line-quad handled by intersect_pair_mubasis"),
        Curve::Quad([q0, q1, q2]) => {
            let u = [l0(q0), l0(q1), l0(q2)];
            let v = [l1(q0), l1(q1), l1(q2)];
            let u2 = bern_sq_2(u);
            let ve = bern_elev_2_to_4(v);
            let mut g = [0.0f64; 5];
            let mut mx = 0.0f64;
            let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
            for k in 0..5 {
                let val = u2[k] - d * ve[k];
                g[k] = val;
                mx = mx.max(val.abs());
                lo = lo.min(val);
                hi = hi.max(val);
            }
            let scale_g = mx.max(d * d * 1e-12);
            if mx
                <= 1e-10
                    * (u[0].abs() + u[1].abs() + u[2].abs())
                        .powi(2)
                        .max(d.abs() * sc_a)
            {
                for (t, q) in [(0.0, q0), (1.0, q2)] {
                    let s = l0(q) / d;
                    if (-1e-6..=1.0 + 1e-6).contains(&s)
                        && dist2(a_curve.eval(s.clamp(0.0, 1.0)), q) <= tol * tol * 16.0
                    {
                        hits.push_swapped(s, t, swap);
                    }
                }
                let b1 = scale(sub(q1, q0), 2.0);
                let b2 = [q0[0] - 2.0 * q1[0] + q2[0], q0[1] - 2.0 * q1[1] + q2[1]];
                let db = cross(b1, b2);
                if db.abs() > 1e-11 * (dot(b1, b1) + dot(b2, b2)) {
                    for (s, pa) in [(0.0, p0), (1.0, p2)] {
                        let t = (b2[1] * (pa[0] - q0[0]) - b2[0] * (pa[1] - q0[1])) / db;
                        if (-1e-6..=1.0 + 1e-6).contains(&t)
                            && dist2(b.eval(t.clamp(0.0, 1.0)), pa) <= tol * tol * 16.0
                        {
                            hits.push_swapped(s, t, swap);
                        }
                    }
                }
                return !hits.overflow;
            }
            if lo > 1e-10 * scale_g || hi < -1e-10 * scale_g {
                return true;
            }
            match isolate_bernstein_roots_stack(&g, scale_g, &mut roots) {
                Some(nr) => nr,
                None => return false,
            }
        }
        Curve::Cubic([q0, q1, q2, q3]) => {
            let u = [l0(q0), l0(q1), l0(q2), l0(q3)];
            let v = [l1(q0), l1(q1), l1(q2), l1(q3)];
            let u2 = bern_mul_3x3(u, u);
            let ve = bern_mul_3x3(v, [1.0; 4]);
            let mut g = [0.0f64; 7];
            let mut mx = 0.0f64;
            let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
            for k in 0..7 {
                let val = u2[k] - d * ve[k];
                g[k] = val;
                mx = mx.max(val.abs());
                lo = lo.min(val);
                hi = hi.max(val);
            }
            let scale_g = mx.max(d * d * 1e-12);
            if lo > 1e-10 * scale_g || hi < -1e-10 * scale_g {
                return true;
            }
            match isolate_bernstein_roots_stack(&g, scale_g, &mut roots) {
                Some(nr) => nr,
                None => return false,
            }
        }
    };

    let tol2 = (tol * 8.0) * (tol * 8.0);
    for &t in &roots[..nr] {
        let pt = b.eval(t);
        let s = l0(pt) / d;
        if (-1e-5..=1.0 + 1e-5).contains(&s) {
            let (ps, pt_p, err2) = polish_2d(&a_curve, b, s.clamp(0.0, 1.0), t);
            if err2 <= tol2 {
                hits.push_swapped(ps, pt_p, swap);
            }
        }
    }
    !hits.overflow
}

/// Cubic vs cubic intersection via Cayley–Bézout implicitisation.
/// Returns `false` for degenerate vanishing resultants or root/hit overflow.
/// O(d² · R · log(1/eps)) for resultant degree `d = 9` and `R <= 9` roots.
fn intersect_cubic_cubic_mubasis(
    a_pts: [P2; 4],
    b_pts: [P2; 4],
    tol: f64,
    hits: &mut HitBuf,
) -> bool {
    let [a0, a1, a2, a3] = a_pts;
    let p1 = scale(sub(a1, a0), 3.0);
    let p2 = [
        3.0 * (a0[0] - 2.0 * a1[0] + a2[0]),
        3.0 * (a0[1] - 2.0 * a1[1] + a2[1]),
    ];
    let p3 = [
        -a0[0] + 3.0 * a1[0] - 3.0 * a2[0] + a3[0],
        -a0[1] + 3.0 * a1[1] - 3.0 * a2[1] + a3[1],
    ];
    let max_coord =
        (p1[0].abs() + p1[1].abs() + p2[0].abs() + p2[1].abs() + p3[0].abs() + p3[1].abs())
            .max(1e-30);
    if p3[0].abs() + p3[1].abs() <= 1e-10 * max_coord {
        let q1 = lerp(a0, a1, 1.5);
        return intersect_quad_curve_mubasis([a0, q1, a3], &Curve::Cubic(b_pts), tol, false, hits);
    }
    let inv_s = 1.0 / max_coord;
    let c1 = scale(p1, inv_s);
    let c2 = scale(p2, inv_s);
    let c3 = scale(p3, inv_s);

    let b32 = cross(c3, c2);
    let b31 = cross(c3, c1);
    let b21 = cross(c2, c1);

    let q: [P2; 4] = b_pts.map(|pt| scale(sub(pt, a0), inv_s));
    let eval_l = |c: P2| -> [f64; 4] {
        [
            c[1] * q[0][0] - c[0] * q[0][1],
            c[1] * q[1][0] - c[0] * q[1][1],
            c[1] * q[2][0] - c[0] * q[2][1],
            c[1] * q[3][0] - c[0] * q[3][1],
        ]
    };
    let l3 = eval_l(c3);
    let l2 = eval_l(c2);
    let l1 = eval_l(c1);

    let l3_sq = bern_mul_3x3(l3, l3);
    let l3_cu = bern_mul_6x3(l3_sq, l3);
    let l2_l3 = bern_mul_3x3(l2, l3);
    let l2_sq = bern_mul_3x3(l2, l2);
    let l1_l3 = bern_mul_3x3(l1, l3);

    let mut d6 = [0.0f64; 7];
    for k in 0..7 {
        d6[k] = -b21 * l3_sq[k] + 2.0 * b31 * l2_l3[k] - b32 * l2_sq[k] + b32 * l1_l3[k];
    }
    let d6_9 = bern_mul_6x3(d6, [1.0; 4]);
    let d3_9 = bern_mul_6x3([1.0; 7], l1);
    let c_l1 = b32 * b21 - b31 * b31;

    let mut g = [0.0f64; 10];
    let mut mx = 0.0f64;
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for k in 0..10 {
        let val = -l3_cu[k] + d6_9[k] + c_l1 * d3_9[k];
        g[k] = val;
        mx = mx.max(val.abs());
        lo = lo.min(val);
        hi = hi.max(val);
    }

    let a_curve = Curve::Cubic(a_pts);
    let b_curve = Curve::Cubic(b_pts);
    if mx <= 1e-13 {
        // Vanishing resultant: emit matching endpoints for identical or reversed cubic pairs.
        let tol2 = tol * tol * 16.0;
        let same = (0..4).all(|k| dist2(a_pts[k], b_pts[k]) <= tol2);
        let rev = (0..4).all(|k| dist2(a_pts[k], b_pts[3 - k]) <= tol2);
        if same {
            hits.push(0.0, 0.0);
            hits.push(1.0, 1.0);
            return !hits.overflow;
        }
        if rev {
            hits.push(0.0, 1.0);
            hits.push(1.0, 0.0);
            return !hits.overflow;
        }
        return false;
    }
    if lo > 1e-10 * mx || hi < -1e-10 * mx {
        return true;
    }

    let mut roots = [0.0f64; 12];
    let nr = match isolate_bernstein_roots_stack(&g, mx, &mut roots) {
        Some(nr) => nr,
        None => return false,
    };

    let tol2 = (tol * 10.0) * (tol * 10.0);
    for &t in &roots[..nr] {
        let pt = b_curve.eval(t);
        let rp = scale(sub(pt, a0), inv_s);
        let lv3 = c3[1] * rp[0] - c3[0] * rp[1];
        let lv2 = c2[1] * rp[0] - c2[0] * rp[1];
        let denom = b32 * lv3 + c_l1;
        if denom.abs() > 1e-10 * (b32.abs() + b31.abs() + c_l1.abs()).max(1e-30) {
            let s = (b31 * lv3 - b32 * lv2) / denom;
            if (-1e-4..=1.0 + 1e-4).contains(&s) {
                let (ps, pt_p, err2) = polish_2d(&a_curve, &b_curve, s.clamp(0.0, 1.0), t);
                if err2 <= tol2 {
                    hits.push(ps, pt_p);
                }
            }
        } else {
            let mut try_s = |s: f64| {
                if (-1e-4..=1.0 + 1e-4).contains(&s) {
                    let (ps, pt_p, err2) = polish_2d(&a_curve, &b_curve, s.clamp(0.0, 1.0), t);
                    if err2 <= tol2 {
                        hits.push(ps, pt_p);
                    }
                }
            };
            if b32.abs() > 1e-12 {
                let disc = (b31 * b31 - 4.0 * b32 * lv3).max(0.0).sqrt();
                try_s((-b31 - disc) / (2.0 * b32));
                try_s((-b31 + disc) / (2.0 * b32));
            } else if b31.abs() > 1e-12 {
                try_s(-lv3 / b31);
            }
        }
    }
    !hits.overflow
}

/// Exact pairwise curve intersection using μ-basis / Cayley–Bézout implicitisation.
/// O(d² · R · log(1/eps)) for implicitised degree `d <= 9` and `R <= 9` roots.
fn intersect_pair_mubasis(a: &Curve, b: &Curve, tol: f64, hits: &mut HitBuf) -> bool {
    match (*a, *b) {
        (Curve::Line(al), Curve::Line(bl)) => {
            intersect_line_line(al, bl, tol, hits);
            !hits.overflow
        }
        (Curve::Line(al), _) => intersect_line_curve(al, b, tol, false, hits),
        (_, Curve::Line(bl)) => intersect_line_curve(bl, a, tol, true, hits),
        (Curve::Quad(aq), _) => intersect_quad_curve_mubasis(aq, b, tol, false, hits),
        (_, Curve::Quad(bq)) => intersect_quad_curve_mubasis(bq, a, tol, true, hits),
        (Curve::Cubic(ac), Curve::Cubic(bc)) => intersect_cubic_cubic_mubasis(ac, bc, tol, hits),
    }
}

/// Scalar AABB overlap broadphase fallback for non-AVX2 targets. O(n²) for `n` curves.
fn broadphase_scalar(bboxes: &[[f64; 4]], pad: f64, pairs: &mut Vec<(usize, usize)>) {
    pairs.clear();
    let n = bboxes.len();
    for i in 0..n {
        let a = bboxes[i];
        for (j, &b) in bboxes.iter().enumerate().skip(i + 1) {
            if a[2] + pad >= b[0] && b[2] + pad >= a[0] && a[3] + pad >= b[1] && b[3] + pad >= a[1]
            {
                pairs.push((i, j));
            }
        }
    }
}

/// AVX2 8-bit quantised grid broadphase collecting candidate overlapping pairs.
/// O(n² / 32 + k) for `n` curves and `k` candidate pairs.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn broadphase_avx2(bboxes: &[[f64; 4]], global: [f64; 4], pad: f64, sc: &mut PlanarScratch) {
    use std::arch::x86_64::*;

    sc.pairs.clear();
    let n = bboxes.len();
    if n < 2 {
        return;
    }
    if n <= 12 {
        broadphase_scalar(bboxes, pad, &mut sc.pairs);
        return;
    }

    let gx0 = global[0] - pad;
    let gy0 = global[1] - pad;
    let dx = (global[2] - global[0] + 2.0 * pad).max(1e-12);
    let dy = (global[3] - global[1] + 2.0 * pad).max(1e-12);
    let sx = 254.0 / dx;
    let sy = 254.0 / dy;

    let stride = (n + 31) & !31;
    sc.grid_l.clear();
    sc.grid_l.resize(stride, 255);
    sc.grid_t.clear();
    sc.grid_t.resize(stride, 255);
    sc.grid_ir.clear();
    sc.grid_ir.resize(stride, 255);
    sc.grid_ib.clear();
    sc.grid_ib.resize(stride, 255);

    for (i, &b) in bboxes.iter().enumerate() {
        let l = (((b[0] - pad - gx0) * sx).floor() as i32).clamp(0, 254) as u8;
        let t = (((b[1] - pad - gy0) * sy).floor() as i32).clamp(0, 254) as u8;
        let r = (((b[2] + pad - gx0) * sx).ceil() as i32).clamp(0, 254) as u8;
        let bt = (((b[3] + pad - gy0) * sy).ceil() as i32).clamp(0, 254) as u8;
        sc.grid_l[i] = l;
        sc.grid_t[i] = t;
        sc.grid_ir[i] = 254 - r;
        sc.grid_ib[i] = 254 - bt;
    }

    let ff = _mm256_set1_epi8(-1);
    for (i, &a) in bboxes.iter().enumerate() {
        let li = _mm256_set1_epi8(sc.grid_l[i] as i8);
        let ti = _mm256_set1_epi8(sc.grid_t[i] as i8);
        let iri = _mm256_set1_epi8(sc.grid_ir[i] as i8);
        let ibi = _mm256_set1_epi8(sc.grid_ib[i] as i8);

        let mut j0 = (i + 1) & !31;
        while j0 < n {
            // SAFETY: `j0` is 32-aligned and all `grid_*` buffers are padded to `stride = (n + 31) & !31`.
            let near = unsafe {
                let lj = _mm256_loadu_si256(sc.grid_l.as_ptr().add(j0).cast());
                let tj = _mm256_loadu_si256(sc.grid_t.as_ptr().add(j0).cast());
                let irj = _mm256_loadu_si256(sc.grid_ir.as_ptr().add(j0).cast());
                let ibj = _mm256_loadu_si256(sc.grid_ib.as_ptr().add(j0).cast());

                let ap0 = _mm256_cmpeq_epi8(_mm256_adds_epu8(li, irj), ff);
                let ap1 = _mm256_cmpeq_epi8(_mm256_adds_epu8(lj, iri), ff);
                let ap2 = _mm256_cmpeq_epi8(_mm256_adds_epu8(ti, ibj), ff);
                let ap3 = _mm256_cmpeq_epi8(_mm256_adds_epu8(tj, ibi), ff);
                let apart = _mm256_or_si256(_mm256_or_si256(ap0, ap1), _mm256_or_si256(ap2, ap3));
                (!_mm256_movemask_epi8(apart)) as u32
            };
            let mut near = near;
            if j0 <= i {
                let shift = i + 1 - j0;
                if shift >= 32 {
                    near = 0;
                } else {
                    near &= !((1u32 << shift) - 1);
                }
            }
            while near != 0 {
                let bit = near.trailing_zeros() as usize;
                near &= near - 1;
                let j = j0 + bit;
                if j < n {
                    let b = bboxes[j];
                    if a[2] + pad >= b[0]
                        && b[2] + pad >= a[0]
                        && a[3] + pad >= b[1]
                        && b[3] + pad >= a[1]
                    {
                        sc.pairs.push((i, j));
                    }
                }
            }
            j0 += 32;
        }
    }
}

/// Counts signed +X ray crossings of curve `c` from `[px, py]`. Returns `None` on root overflow.
/// O(1) for lines/quadratics and monotone cubics; O(d² · R · log(1/eps)) for non-monotone cubics (`d = 3`).
#[inline(always)]
fn ray_x_crossings(c: &Curve, bbox: [f64; 4], [px, py]: P2, exclude_t: Option<f64>) -> Option<i32> {
    if py < bbox[1] || py > bbox[3] || px > bbox[2] {
        return Some(0);
    }
    match *c {
        Curve::Line([a, b]) => {
            if exclude_t.is_some() {
                return Some(0);
            }
            let (y0, y1) = (a[1], b[1]);
            if (y0 <= py && y1 > py) || (y1 <= py && y0 > py) {
                let t = (py - y0) / (y1 - y0);
                let x = a[0] + t * (b[0] - a[0]);
                if x > px {
                    return Some(if y1 > y0 { 1 } else { -1 });
                }
            }
            Some(0)
        }
        Curve::Quad([p0, p1, p2]) => {
            if exclude_t.is_none() && px < bbox[0] {
                return Some(i32::from(p2[1] > py) - i32::from(p0[1] > py));
            }
            let y0 = p0[1] - py;
            let y1 = p1[1] - py;
            let y2 = p2[1] - py;
            let c2 = y0 - 2.0 * y1 + y2;
            let c1 = 2.0 * (y1 - y0);
            let c0 = y0;
            let mut ts = [0.0f64; 2];
            let mut nt = 0usize;
            let mut is_double = false;
            if c2.abs() <= 1e-13 * (c0.abs() + c1.abs()).max(1e-30) {
                if c1.abs() > 1e-15 {
                    let t = -c0 / c1;
                    if (0.0..=1.0).contains(&t) {
                        ts[nt] = t;
                        nt += 1;
                    }
                }
            } else {
                let disc = c1 * c1 - 4.0 * c2 * c0;
                if disc == 0.0 {
                    // Tangency: keep only endpoint hits; interior double roots contribute 0.
                    let t = -c1 / (2.0 * c2);
                    if (0.0..=1.0).contains(&t) {
                        ts[nt] = t;
                        nt += 1;
                        is_double = true;
                    }
                } else if disc > 0.0 {
                    // Keep both roots without deduplication so near-tangent interior pairs cancel.
                    let (t1, t2) = quad_two_roots(c0, c1, c2, disc);
                    if (0.0..=1.0).contains(&t1) {
                        ts[nt] = t1;
                        nt += 1;
                    }
                    if (0.0..=1.0).contains(&t2) {
                        ts[nt] = t2;
                        nt += 1;
                    }
                }
            }
            let mut sum = 0i32;
            for &t in &ts[..nt] {
                if let Some(ex) = exclude_t
                    && (t - ex).abs() < 1e-5
                {
                    continue;
                }
                let dy = 2.0 * ((1.0 - t) * (y1 - y0) + t * (y2 - y1));
                let step = if t <= 1e-12 {
                    let eff = if dy != 0.0 { dy } else { y2 - y0 };
                    if eff == 0.0 || (y0 > 0.0) == (eff > 0.0) {
                        continue;
                    }
                    if eff > 0.0 { 1 } else { -1 }
                } else if t >= 1.0 - 1e-12 {
                    let eff = if dy != 0.0 { dy } else { y2 - y0 };
                    if eff == 0.0 || (y2 > 0.0) == (eff < 0.0) {
                        continue;
                    }
                    if eff > 0.0 { 1 } else { -1 }
                } else if is_double || dy == 0.0 {
                    continue;
                } else if dy > 0.0 {
                    1
                } else {
                    -1
                };
                if c.eval(t)[0] > px {
                    sum += step;
                }
            }
            Some(sum)
        }
        Curve::Cubic([p0, p1, p2, p3]) => {
            if exclude_t.is_none() && px < bbox[0] {
                return Some(i32::from(p3[1] > py) - i32::from(p0[1] > py));
            }
            let h = [p0[1] - py, p1[1] - py, p2[1] - py, p3[1] - py];
            let sc = h[0].abs().max(h[1].abs()).max(h[2].abs()).max(h[3].abs());
            if sc <= 1e-15 {
                return Some(0);
            }
            let mono_inc = h[0] <= h[1] && h[1] <= h[2] && h[2] <= h[3];
            let mono_dec = h[0] >= h[1] && h[1] >= h[2] && h[2] >= h[3];
            if mono_inc || mono_dec {
                let (y0, y3) = (h[0], h[3]);
                if !((y0 <= 0.0 && y3 > 0.0) || (y3 <= 0.0 && y0 > 0.0)) {
                    return Some(0);
                }
                if exclude_t.is_some() {
                    return Some(0);
                }
                let u = refine_bernstein_root(&h, 1e-12 * sc, 1e-11, 8);
                return Some(if c.eval(u)[0] > px {
                    if mono_inc { 1 } else { -1 }
                } else {
                    0
                });
            }

            let mut roots = [0.0f64; 12];
            let nr = isolate_bernstein_roots_stack(&h, sc, &mut roots)?;
            let mut sum = 0i32;
            for &t in &roots[..nr] {
                if let Some(ex) = exclude_t
                    && (t - ex).abs() < 1e-5
                {
                    continue;
                }
                let mut dy = c.deriv(t)[1];
                if dy.abs() <= 1e-12 * sc {
                    // Tangency, horizontal endpoint, or inflection: classify
                    // analytically from higher derivatives so odd-multiplicity
                    // crossings and half-open endpoints are never dropped, while
                    // interior horizontal tangencies contribute 0.
                    let mt = 1.0 - t;
                    let d2y =
                        6.0 * ((h[2] - 2.0 * h[1] + h[0]) * mt + (h[3] - 2.0 * h[2] + h[1]) * t);
                    let d3y = 6.0 * (h[3] - 3.0 * h[2] + 3.0 * h[1] - h[0]);
                    if t <= 1e-12 {
                        dy = if d2y.abs() > 1e-12 * sc { d2y } else { d3y };
                    } else if t >= 1.0 - 1e-12 {
                        dy = if d2y.abs() > 1e-12 * sc { -d2y } else { d3y };
                    } else if d2y.abs() <= 1e-12 * sc && d3y.abs() > 1e-12 * sc {
                        dy = d3y;
                    } else {
                        continue;
                    }
                }
                if t <= 1e-12 && (dy == 0.0 || (h[0] > 0.0) == (dy > 0.0)) {
                    continue;
                }
                if t >= 1.0 - 1e-12 && (dy == 0.0 || (h[3] > 0.0) == (dy < 0.0)) {
                    continue;
                }
                if c.eval(t)[0] > px {
                    sum += if dy > 0.0 { 1 } else { -1 };
                }
            }
            Some(sum)
        }
    }
}

/// Counts signed +Y ray crossings of curve `c` from `[px, py]`. Returns `None` on root overflow.
/// O(as for [`ray_x_crossings`]).
#[inline(always)]
fn ray_y_crossings(c: &Curve, bbox: [f64; 4], [px, py]: P2, exclude_t: Option<f64>) -> Option<i32> {
    if px < bbox[0] || px > bbox[2] || py > bbox[3] {
        return Some(0);
    }
    let swap_p = |p: P2| [p[1], p[0]];
    let sc = match *c {
        Curve::Line([a, b]) => Curve::Line([swap_p(a), swap_p(b)]),
        Curve::Quad([a, b, e]) => Curve::Quad([swap_p(a), swap_p(b), swap_p(e)]),
        Curve::Cubic([a, b, d, e]) => Curve::Cubic([swap_p(a), swap_p(b), swap_p(d), swap_p(e)]),
    };
    let sbbox = [bbox[1], bbox[0], bbox[3], bbox[2]];
    ray_x_crossings(&sc, sbbox, [py, px], exclude_t).map(|v| -v)
}

/// Appends `c`, downgrading monotonic collinear quads and cubics to `Curve::Line`. O(1).
#[inline(always)]
fn push_simplified_curve(
    c: Curve,
    cid: usize,
    curves: &mut Vec<Curve>,
    contour_of: &mut Vec<usize>,
) {
    match c {
        Curve::Line([a, b]) => {
            if dist2(a, b) > 1e-18 {
                curves.push(Curve::Line([a, b]));
                contour_of.push(cid);
            }
        }
        Curve::Quad([a, b, e]) => {
            let d = sub(e, a);
            let l2 = dot(d, d);
            if l2 <= 1e-18 {
                if dist2(a, b) > 1e-18 {
                    curves.push(Curve::Quad([a, b, e]));
                    contour_of.push(cid);
                }
                return;
            }
            let h = cross(sub(b, a), d);
            if h * h <= 1e-20 * l2 * l2 {
                let alpha = dot(sub(b, a), d) / l2;
                if (-1e-9..=1.0 + 1e-9).contains(&alpha) {
                    curves.push(Curve::Line([a, e]));
                    contour_of.push(cid);
                    return;
                }
            }
            curves.push(Curve::Quad([a, b, e]));
            contour_of.push(cid);
        }
        Curve::Cubic([a, b, c_pt, e]) => {
            let d = sub(e, a);
            let l2 = dot(d, d);
            if l2 <= 1e-18 {
                if dist2(a, b) > 1e-18 || dist2(b, c_pt) > 1e-18 {
                    curves.push(Curve::Cubic([a, b, c_pt, e]));
                    contour_of.push(cid);
                }
                return;
            }
            let h1 = cross(sub(b, a), d);
            let h2 = cross(sub(c_pt, a), d);
            if h1 * h1 <= 1e-20 * l2 * l2 && h2 * h2 <= 1e-20 * l2 * l2 {
                let a1 = dot(sub(b, a), d) / l2;
                let a2 = dot(sub(c_pt, a), d) / l2;
                if (-1e-9..=1.0 + 1e-9).contains(&a1)
                    && (-1e-9..=1.0 + 1e-9).contains(&a2)
                    && a1 <= a2 + 1e-9
                {
                    curves.push(Curve::Line([a, e]));
                    contour_of.push(cid);
                    return;
                }
            }
            curves.push(Curve::Cubic([a, b, c_pt, e]));
            contour_of.push(cid);
        }
    }
}

/// Ingests `commands` into `sc.curves` / `sc.contour_of`, rejecting non-finite
/// coordinates, magnitudes beyond [`MAX_RAW`], or outlines exceeding
/// [`MAX_IN_CURVES`]. O(c) for `c` commands.
fn ingest_commands(commands: &[Command], sc: &mut PlanarScratch) -> Option<f64> {
    sc.curves.clear();
    sc.contour_of.clear();
    let max_raw = f64::from(MAX_RAW);
    let mut cid = 0usize;
    let mut start = [0.0f64; 2];
    let mut pen = [0.0f64; 2];
    let mut open = false;
    let (mut min_x, mut min_y, mut max_x, mut max_y) = (
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    );
    let mut upd = |p: P2| -> bool {
        if !p[0].is_finite() || !p[1].is_finite() || p[0].abs() > max_raw || p[1].abs() > max_raw {
            return false;
        }
        min_x = min_x.min(p[0]);
        min_y = min_y.min(p[1]);
        max_x = max_x.max(p[0]);
        max_y = max_y.max(p[1]);
        true
    };
    let close_contour = |open: &mut bool,
                         pen: &mut P2,
                         start: P2,
                         cid: &mut usize,
                         curves: &mut Vec<Curve>,
                         contour_of: &mut Vec<usize>| {
        if *open {
            if dist2(*pen, start) > 1e-18 {
                push_simplified_curve(Curve::Line([*pen, start]), *cid, curves, contour_of);
            }
            *pen = start;
            *cid += 1;
            *open = false;
        }
    };

    for &cmd in commands {
        match cmd {
            Command::Move([x, y]) => {
                close_contour(
                    &mut open,
                    &mut pen,
                    start,
                    &mut cid,
                    &mut sc.curves,
                    &mut sc.contour_of,
                );
                start = [f64::from(x), f64::from(y)];
                pen = start;
                if !upd(pen) {
                    return None;
                }
                open = true;
            }
            Command::Line([x, y]) => {
                let p = [f64::from(x), f64::from(y)];
                if !upd(p) {
                    return None;
                }
                if !open {
                    start = p;
                    pen = p;
                    open = true;
                } else {
                    push_simplified_curve(
                        Curve::Line([pen, p]),
                        cid,
                        &mut sc.curves,
                        &mut sc.contour_of,
                    );
                    pen = p;
                }
            }
            Command::Quad([bx, by], [ex, ey]) => {
                let b = [f64::from(bx), f64::from(by)];
                let e = [f64::from(ex), f64::from(ey)];
                if !upd(b) || !upd(e) {
                    return None;
                }
                push_simplified_curve(
                    Curve::Quad([pen, b, e]),
                    cid,
                    &mut sc.curves,
                    &mut sc.contour_of,
                );
                pen = e;
                open = true;
            }
            Command::Cubic([bx, by], [cx, cy], [ex, ey]) => {
                let b = [f64::from(bx), f64::from(by)];
                let c = [f64::from(cx), f64::from(cy)];
                let e = [f64::from(ex), f64::from(ey)];
                if !upd(b) || !upd(c) || !upd(e) {
                    return None;
                }
                push_simplified_curve(
                    Curve::Cubic([pen, b, c, e]),
                    cid,
                    &mut sc.curves,
                    &mut sc.contour_of,
                );
                pen = e;
                open = true;
            }
            Command::Close => {
                close_contour(
                    &mut open,
                    &mut pen,
                    start,
                    &mut cid,
                    &mut sc.curves,
                    &mut sc.contour_of,
                );
            }
        }
        if sc.curves.len() > MAX_IN_CURVES {
            return None;
        }
    }
    close_contour(
        &mut open,
        &mut pen,
        start,
        &mut cid,
        &mut sc.curves,
        &mut sc.contour_of,
    );
    if sc.curves.len() > MAX_IN_CURVES {
        return None;
    }
    if min_x.is_finite() {
        let diag = (max_x - min_x).hypot(max_y - min_y).max(1.0);
        diag.is_finite().then_some(diag)
    } else {
        Some(1.0)
    }
}

/// Tests whether two consecutive curves sharing a contour endpoint are separated
/// across that endpoint by a line through it. O(1).
fn adjacent_separated(ca: &Curve, cb: &Curve, end_eps2: f64) -> bool {
    let (a_end, b_start) = (ca.end(), cb.start());
    let (c1, c2, at) = if dist2(a_end, b_start) <= end_eps2 {
        (ca, cb, b_start)
    } else if dist2(cb.end(), ca.start()) <= end_eps2 {
        (cb, ca, ca.start())
    } else {
        return false;
    };
    let p1 = c1.to_cubic();
    let p2 = c2.to_cubic();
    let parts_along = |up: P2| -> bool {
        let d = |p: P2| (p[0] - at[0]) * up[0] + (p[1] - at[1]) * up[1];
        let (a0, a1, a2) = (d(p1[0]), d(p1[1]), d(p1[2]));
        let (b1, b2, b3) = (d(p2[1]), d(p2[2]), d(p2[3]));
        let amin = a0.min(a1).min(a2).min(0.0);
        let amax = a0.max(a1).max(a2).max(0.0);
        let bmin = b1.min(b2).min(b3).min(0.0);
        let bmax = b1.max(b2).max(b3).max(0.0);
        (amax <= 0.0 && bmin >= 0.0) || (bmax <= 0.0 && amin >= 0.0)
    };
    let fast = sub(at, p1[2]);
    if dot(fast, fast) > 1e-24 && parts_along(fast) {
        return true;
    }
    let unit = |vs: [P2; 3]| -> P2 {
        for v in vs {
            let l2 = dot(v, v);
            if l2 > 1e-24 {
                return scale(v, 1.0 / l2.sqrt());
            }
        }
        [0.0, 0.0]
    };
    let from = unit([sub(at, p1[2]), sub(at, p1[1]), sub(at, p1[0])]);
    let to = unit([sub(p2[1], at), sub(p2[2], at), sub(p2[3], at)]);
    let sum = add(from, to);
    let between = [to[1] - from[1], from[0] - to[0]];
    (dot(sum, sum) > 1e-24 && parts_along(sum))
        || (dot(between, between) > 1e-24 && parts_along(between))
}

/// Snaps shared endpoints identically in `f64` before casting to `f32`, packs
/// degree-preserved output buffers, and computes exact `Extent` and `raw_max`.
/// O(k log k) for `k` output curves.
fn pack_output(
    sc: &mut PlanarScratch,
    snap_eps: f64,
    work: u64,
    hints: Hints,
) -> Option<PlanarGlyph> {
    let k = sc.kept.len();
    if k > MAX_OUTPUT_ARCS {
        return None;
    }
    sc.out_lines.clear();
    sc.out_quads.clear();
    sc.out_cubics.clear();
    if k == 0 {
        return Some(PlanarGlyph {
            lines: Box::from([]),
            quads: Box::from([]),
            cubics: Box::from([]),
            extent: Extent::new([0.0; 4], [0.0; 4], true),
            raw_max: 0.0,
            work,
            hints,
        });
    }

    // Collect all start/end points and cluster within `snap_eps` so every curve
    // incident on a shared vertex receives bit-identical f64 (and thus f32) endpoints.
    sc.snap_pts.clear();
    sc.snap_pts.reserve(k * 2);
    for c in &sc.kept {
        sc.snap_pts.push(c.start());
        sc.snap_pts.push(c.end());
    }
    let np = sc.snap_pts.len();
    cluster_points_x(&sc.snap_pts, &mut sc.snap_order, &mut sc.snap_rep, snap_eps);

    let [mut e_min_x, mut e_min_y, mut e_max_x, mut e_max_y] = [
        f32::INFINITY,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
    ];
    let [mut o_min_x, mut o_min_y, mut o_max_x, mut o_max_y] = [
        f32::INFINITY,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
    ];
    // Track per-vertex signed balance (out - in) so any unclosed loop falls
    // back cleanly to numbered `trace` instead of leaking winding across rows.
    sc.vert_counts.clear();
    sc.vert_counts.resize(np, 0);
    let mut raw_max = 0.0f32;
    let mut check_raw = |vals: &[f32]| -> bool {
        for &v in vals {
            let a = v.abs();
            if !a.is_finite() || a > MAX_RAW {
                return false;
            }
            if a > raw_max {
                raw_max = a;
            }
        }
        true
    };
    let mut upd_extent =
        |ax: f32, ay: f32, bx: f32, by: f32, cx: f32, cy: f32, ex: f32, ey: f32| -> bool {
            if !(ax.is_finite()
                && ay.is_finite()
                && bx.is_finite()
                && by.is_finite()
                && cx.is_finite()
                && cy.is_finite()
                && ex.is_finite()
                && ey.is_finite())
            {
                return false;
            }
            e_min_x = e_min_x.min(ax).min(ex);
            e_min_y = e_min_y.min(ay).min(ey);
            e_max_x = e_max_x.max(ax).max(ex);
            e_max_y = e_max_y.max(ay).max(ey);
            o_min_x = o_min_x.min(bx).min(cx);
            o_min_y = o_min_y.min(by).min(cy);
            o_max_x = o_max_x.max(bx).max(cx);
            o_max_y = o_max_y.max(by).max(cy);
            true
        };

    for (idx, &c) in sc.kept.iter().enumerate() {
        let rs = sc.snap_rep[idx * 2] as usize;
        let re = sc.snap_rep[idx * 2 + 1] as usize;
        let s = sc.snap_pts[rs];
        let e = sc.snap_pts[re];
        let (ax, ay, ex, ey) = (s[0] as f32, s[1] as f32, e[0] as f32, e[1] as f32);
        match c {
            Curve::Line(_) => {
                if ax == ex && ay == ey {
                    continue;
                }
                if !check_raw(&[ax, ay, ex, ey]) {
                    return None;
                }
                let bx = ax + THIRD * (ex - ax);
                let by = ay + THIRD * (ey - ay);
                let cx = ex - THIRD * (ex - ax);
                let cy = ey - THIRD * (ey - ay);
                if !upd_extent(ax, ay, bx, by, cx, cy, ex, ey) {
                    return None;
                }
                sc.out_lines.push([ax, ay, ex, ey]);
                sc.vert_counts[rs] = sc.vert_counts[rs].wrapping_add(1);
                sc.vert_counts[re] = sc.vert_counts[re].wrapping_sub(1);
            }
            Curve::Quad([_, b, _]) => {
                let (qx, qy) = (b[0] as f32, b[1] as f32);
                if ax == qx && ay == qy && ax == ex && ay == ey {
                    continue;
                }
                if !check_raw(&[ax, ay, qx, qy, ex, ey]) {
                    return None;
                }
                let bx = ax + TWO_THIRDS * (qx - ax);
                let by = ay + TWO_THIRDS * (qy - ay);
                let cx = ex - TWO_THIRDS * (ex - qx);
                let cy = ey - TWO_THIRDS * (ey - qy);
                if !upd_extent(ax, ay, bx, by, cx, cy, ex, ey) {
                    return None;
                }
                sc.out_quads.push([ax, ay, qx, qy, ex, ey]);
                sc.vert_counts[rs] = sc.vert_counts[rs].wrapping_add(1);
                sc.vert_counts[re] = sc.vert_counts[re].wrapping_sub(1);
            }
            Curve::Cubic([_, b, d, _]) => {
                let (bx, by, cx, cy) = (b[0] as f32, b[1] as f32, d[0] as f32, d[1] as f32);
                if ax == bx && ay == by && ax == cx && ay == cy && ax == ex && ay == ey {
                    continue;
                }
                if !check_raw(&[ax, ay, bx, by, cx, cy, ex, ey]) {
                    return None;
                }
                if !upd_extent(ax, ay, bx, by, cx, cy, ex, ey) {
                    return None;
                }
                sc.out_cubics.push([ax, ay, bx, by, cx, cy, ex, ey]);
                sc.vert_counts[rs] = sc.vert_counts[rs].wrapping_add(1);
                sc.vert_counts[re] = sc.vert_counts[re].wrapping_sub(1);
            }
        }
    }

    if !raw_max.is_finite() || sc.vert_counts.iter().any(|&d| d != 0) {
        return None;
    }
    let total = sc.out_lines.len() + sc.out_quads.len() + sc.out_cubics.len();
    if total > MAX_OUTPUT_ARCS {
        return None;
    }
    let extent = if total == 0 {
        Extent::new([0.0; 4], [0.0; 4], true)
    } else {
        Extent::new(
            [e_min_x, e_min_y, e_max_x, e_max_y],
            [o_min_x, o_min_y, o_max_x, o_max_y],
            true,
        )
    };
    Some(PlanarGlyph {
        lines: sc.out_lines.as_slice().into(),
        quads: sc.out_quads.as_slice().into(),
        cubics: sc.out_cubics.as_slice().into(),
        extent,
        raw_max,
        work,
        hints,
    })
}

/// Planarise font-unit `commands` under `rule` via μ-basis / Cayley–Bézout exact
/// intersection and planar-graph BFS winding propagation.
///
/// Returns `None` if any hostile/DoS cap triggers (`in_curves > 512`,
/// `intersections > 1_024`, `output_arcs > 2_048`, `bfs_conflicts > 0`), any
/// degenerate resultant or root-isolator overflow occurs, or any output
/// coordinate is non-finite or exceeds `MAX_RAW`.
///
/// O(n² / 32 + m log m + E log E + C · n) for `n` input curves, `m` split arcs,
/// `E` maximal chains, and `C` ray-cast seed components.
pub fn planarise(
    commands: &[Command],
    rule: FillRule,
    work: u64,
    hints: Hints,
    sc: &mut PlanarScratch,
) -> Option<PlanarGlyph> {
    let diag = ingest_commands(commands, sc)?;
    let n = sc.curves.len();
    if n == 0 {
        sc.kept.clear();
        return pack_output(sc, 0.0, work, hints);
    }

    let tol = (1e-6 * diag).max(1e-9);
    let pad = tol * 4.0;

    // 1. Tight control-polygon AABBs + global extent.
    sc.bboxes.clear();
    let mut global = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    for c in &sc.curves {
        let bb = c.bbox();
        global[0] = global[0].min(bb[0]);
        global[1] = global[1].min(bb[1]);
        global[2] = global[2].max(bb[2]);
        global[3] = global[3].max(bb[3]);
        sc.bboxes.push(bb);
    }

    // 2. Broadphase candidate pairs.
    let bboxes_tmp = std::mem::take(&mut sc.bboxes);
    #[cfg(target_arch = "x86_64")]
    if Kernel::chosen().level() == Level::Avx2 {
        // SAFETY: `Kernel::chosen().level() == Level::Avx2` guarantees AVX2 support.
        unsafe { broadphase_avx2(&bboxes_tmp, global, pad, sc) };
    } else {
        broadphase_scalar(&bboxes_tmp, pad, &mut sc.pairs);
    }
    #[cfg(not(target_arch = "x86_64"))]
    broadphase_scalar(&bboxes_tmp, pad, &mut sc.pairs);
    sc.bboxes = bboxes_tmp;

    // 3. Narrow-phase exact intersections and cubic crunodes.
    sc.split_events.clear();
    sc.isect_pts.clear();
    let mut intersections = 0usize;
    let mut any_split = false;
    let mut any_same_contour_hit = false;

    for i in 0..n {
        if let Curve::Cubic(pts) = sc.curves[i]
            && let Some((t1, t2)) = cubic_self_intersection(pts)
        {
            intersections += 1;
            if intersections > MAX_INTERSECTIONS {
                return None;
            }
            sc.split_events.push((i, t1));
            sc.split_events.push((i, t2));
            sc.isect_pts.push(sc.curves[i].eval(t1));
            any_split = true;
            any_same_contour_hit = true;
        }
    }

    let mut hits = HitBuf::new();
    let end_eps2 = (tol * 2.0) * (tol * 2.0);
    for pi in 0..sc.pairs.len() {
        let (i, j) = sc.pairs[pi];
        let same_contour = sc.contour_of[i] == sc.contour_of[j];
        let ca = sc.curves[i];
        let cb = sc.curves[j];
        if same_contour && adjacent_separated(&ca, &cb, end_eps2) {
            continue;
        }
        if !matches!((ca, cb), (Curve::Line(_), Curve::Line(_)))
            && separated_by_chord(&ca, &cb, tol)
        {
            continue;
        }
        hits.clear();
        if !intersect_pair_mubasis(&ca, &cb, tol, &mut hits) {
            return None;
        }
        for &(s, t) in hits.as_slice() {
            let i_end = !(1e-6..=1.0 - 1e-6).contains(&s);
            let j_end = !(1e-6..=1.0 - 1e-6).contains(&t);
            if same_contour && i_end && j_end {
                let pa = ca.eval(if s < 0.5 { 0.0 } else { 1.0 });
                let pb = cb.eval(if t < 0.5 { 0.0 } else { 1.0 });
                if dist2(pa, pb) <= end_eps2 {
                    continue;
                }
            }
            intersections += 1;
            if intersections > MAX_INTERSECTIONS {
                return None;
            }
            sc.isect_pts.push(ca.eval(s));
            if !i_end {
                sc.split_events.push((i, s));
                any_split = true;
            }
            if !j_end {
                sc.split_events.push((j, t));
                any_split = true;
            }
            if same_contour {
                any_same_contour_hit = true;
            } else {
                any_split = true;
            }
        }
    }

    // Detect any self-touching / pinch vertex (3+ incident curve endpoints) so
    // neither the single-contour fast path nor chain merging skips across it.
    let coin_eps = tol * 4.0;
    let coin_eps2 = coin_eps * coin_eps;
    sc.snap_pts.clear();
    sc.snap_pts.reserve(n * 2);
    for c in &sc.curves {
        sc.snap_pts.push(c.start());
        sc.snap_pts.push(c.end());
    }
    let n_ep = sc.snap_pts.len();
    cluster_points_x(&sc.snap_pts, &mut sc.snap_order, &mut sc.snap_rep, coin_eps);
    sc.vert_counts.clear();
    sc.vert_counts.resize(n_ep, 0);
    for &rep in &sc.snap_rep {
        sc.vert_counts[rep as usize] += 1;
    }
    let mut has_pinch = false;
    for (i, &deg) in sc.vert_counts.iter().enumerate() {
        if deg > 2 {
            has_pinch = true;
            sc.isect_pts.push(sc.snap_pts[i]);
        }
    }

    let n_contours = sc.contour_of.last().copied().unwrap_or(0) + 1;
    let snap_eps = (1e-5 * diag).max(1e-7);
    if !any_split && !any_same_contour_hit && !has_pinch && n_contours == 1 {
        let area: f64 = sc.curves.iter().map(signed_area2).sum();
        sc.kept.clear();
        if area < 0.0 {
            sc.kept.extend_from_slice(&sc.curves);
        } else {
            sc.kept.extend(sc.curves.iter().rev().map(Curve::reversed));
        }
        return pack_output(sc, snap_eps, work, hints);
    }

    // 4. Split curves at sorted events into atomic arcs.
    sc.split_events
        .sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    sc.arcs.clear();
    let min_len = tol * 0.25;
    let mut ev_idx = 0usize;
    let ev_len = sc.split_events.len();

    for i in 0..n {
        if ev_idx >= ev_len || sc.split_events[ev_idx].0 != i {
            sc.arcs.push(ArcPiece {
                curve: sc.curves[i],
                orig_idx: i,
                t0_orig: 0.0,
                t1_orig: 1.0,
                contour: sc.contour_of[i],
                split_start: false,
                split_end: false,
            });
            continue;
        }
        let mut prev = 0.0f64;
        while ev_idx < ev_len && sc.split_events[ev_idx].0 == i {
            let t = sc.split_events[ev_idx].1;
            ev_idx += 1;
            if t - prev > 1e-6 {
                let sub = sc.curves[i].subcurve(prev, t);
                if sub.poly_len() > min_len {
                    sc.arcs.push(ArcPiece {
                        curve: sub,
                        orig_idx: i,
                        t0_orig: prev,
                        t1_orig: t,
                        contour: sc.contour_of[i],
                        split_start: prev > 0.0,
                        split_end: true,
                    });
                    prev = t;
                }
            }
        }
        if 1.0 - prev > 1e-6 {
            let sub = sc.curves[i].subcurve(prev, 1.0);
            if sub.poly_len() > min_len {
                sc.arcs.push(ArcPiece {
                    curve: sub,
                    orig_idx: i,
                    t0_orig: prev,
                    t1_orig: 1.0,
                    contour: sc.contour_of[i],
                    split_start: prev > 0.0,
                    split_end: false,
                });
            }
        }
    }
    let m_arcs = sc.arcs.len();
    if m_arcs > MAX_OUTPUT_ARCS {
        return None;
    }

    // 5. Coincident arc grouping & signed multiplicity cancellation. O(m log m).
    sc.arc_group.clear();
    sc.arc_group.resize(m_arcs, usize::MAX);
    sc.groups.clear();
    sc.group_members.clear();
    sc.arc_mids.clear();
    sc.arc_mids
        .extend(sc.arcs.iter().map(|a| a.curve.eval(0.5)));

    sc.mid_order.clear();
    sc.mid_order.extend(0..m_arcs);
    sc.mid_order
        .sort_unstable_by(|&a, &b| sc.arc_mids[a][0].total_cmp(&sc.arc_mids[b][0]));

    for pos in 0..m_arcs {
        let i = sc.mid_order[pos];
        if sc.arc_group[i] != usize::MAX {
            continue;
        }
        let gi = sc.groups.len();
        sc.arc_group[i] = gi;
        let mut mult = 1i32;
        let mem_start = sc.group_members.len() as u32;
        sc.group_members.push(i);
        let (s_i, e_i, m_i) = (
            sc.arcs[i].curve.start(),
            sc.arcs[i].curve.end(),
            sc.arc_mids[i],
        );

        for &j in &sc.mid_order[(pos + 1)..] {
            if sc.arc_mids[j][0] - m_i[0] > coin_eps {
                break;
            }
            if sc.arc_group[j] != usize::MAX {
                continue;
            }
            if dist2(m_i, sc.arc_mids[j]) > coin_eps2 {
                continue;
            }
            let (s_j, e_j) = (sc.arcs[j].curve.start(), sc.arcs[j].curve.end());
            if dist2(s_i, s_j) <= coin_eps2 && dist2(e_i, e_j) <= coin_eps2 {
                sc.arc_group[j] = gi;
                mult += 1;
                sc.group_members.push(j);
            } else if dist2(s_i, e_j) <= coin_eps2 && dist2(e_i, s_j) <= coin_eps2 {
                sc.arc_group[j] = gi;
                mult -= 1;
                sc.group_members.push(j);
            }
        }
        let mem_len = sc.group_members.len() as u32 - mem_start;
        sc.groups.push(Group {
            rep: i,
            mult,
            mem_start,
            mem_len,
        });
    }

    // 6. Maximal bidirectional chaining & planar-graph BFS winding propagation.
    sc.contour_spans.clear();
    {
        let mut s = 0usize;
        while s < m_arcs {
            let cid = sc.arcs[s].contour;
            let mut e = s + 1;
            while e < m_arcs && sc.arcs[e].contour == cid {
                e += 1;
            }
            sc.contour_spans.push((s, e));
            s = e;
        }
    }

    sc.hit_pts.clear();
    sc.hit_pts.extend_from_slice(&sc.isect_pts);
    for a in &sc.arcs {
        if a.split_start {
            sc.hit_pts.push(a.curve.start());
        }
        if a.split_end {
            sc.hit_pts.push(a.curve.end());
        }
    }
    for g in &sc.groups {
        if g.mem_len > 1 {
            sc.hit_pts.push(sc.arcs[g.rep].curve.start());
            sc.hit_pts.push(sc.arcs[g.rep].curve.end());
        }
    }
    sc.hit_pts.sort_unstable_by(|a, b| a[0].total_cmp(&b[0]));
    let is_junction = |hit_pts: &[P2], p: P2| -> bool {
        let idx = hit_pts.partition_point(|hp| hp[0] < p[0] - coin_eps);
        for hp in &hit_pts[idx..] {
            if hp[0] > p[0] + coin_eps {
                break;
            }
            if dist2(p, *hp) <= coin_eps2 {
                return true;
            }
        }
        false
    };

    sc.group_visited.clear();
    sc.group_visited.resize(sc.groups.len(), false);
    sc.chain_arcs.clear();
    sc.chains.clear();

    let span_of_arc = |spans: &[(usize, usize)], a: usize| -> (usize, usize) {
        let idx = spans.partition_point(|&(_, e)| e <= a);
        spans[idx]
    };

    for a_seed in 0..m_arcs {
        let g_seed = sc.arc_group[a_seed];
        if sc.group_visited[g_seed] {
            continue;
        }
        let g0 = sc.groups[g_seed];
        if g0.mult == 0 {
            sc.group_visited[g_seed] = true;
            continue;
        }

        sc.chain_groups.clear();
        if g0.mem_len == 1 {
            let (cs, ce) = span_of_arc(&sc.contour_spans, a_seed);
            let clen = ce - cs;
            let mut start_a = a_seed;
            let mut steps = 0usize;
            while steps + 1 < clen {
                if sc.arcs[start_a].split_start
                    || is_junction(&sc.hit_pts, sc.arcs[start_a].curve.start())
                {
                    break;
                }
                let prev_a = if start_a == cs { ce - 1 } else { start_a - 1 };
                if sc.arcs[prev_a].split_end
                    || dist2(sc.arcs[prev_a].curve.end(), sc.arcs[start_a].curve.start())
                        > coin_eps2
                {
                    break;
                }
                let pg = sc.arc_group[prev_a];
                if sc.group_visited[pg]
                    || sc.groups[pg].mem_len != 1
                    || sc.groups[pg].mult != g0.mult
                {
                    break;
                }
                start_a = prev_a;
                steps += 1;
            }

            let mut cur_a = start_a;
            loop {
                let cg = sc.arc_group[cur_a];
                sc.group_visited[cg] = true;
                sc.chain_groups.push(cg);
                if sc.chain_groups.len() >= clen {
                    break;
                }
                if sc.arcs[cur_a].split_end || is_junction(&sc.hit_pts, sc.arcs[cur_a].curve.end())
                {
                    break;
                }
                let next_a = if cur_a + 1 == ce { cs } else { cur_a + 1 };
                if sc.arcs[next_a].split_start
                    || dist2(sc.arcs[cur_a].curve.end(), sc.arcs[next_a].curve.start()) > coin_eps2
                {
                    break;
                }
                let ng = sc.arc_group[next_a];
                if sc.group_visited[ng]
                    || sc.groups[ng].mem_len != 1
                    || sc.groups[ng].mult != g0.mult
                {
                    break;
                }
                cur_a = next_a;
            }
        } else {
            sc.group_visited[g_seed] = true;
            sc.chain_groups.push(g_seed);
        }

        let arc_start = sc.chain_arcs.len() as u32;
        let mut best_g = sc.chain_groups[0];
        let mut best_len = sc.arcs[sc.groups[best_g].rep].curve.poly_len();
        for &cg in &sc.chain_groups {
            let rep_a = sc.groups[cg].rep;
            sc.chain_arcs.push(rep_a);
            let l = sc.arcs[rep_a].curve.poly_len();
            if l > best_len {
                best_len = l;
                best_g = cg;
            }
        }
        let arc_len = sc.chain_arcs.len() as u32 - arc_start;
        let first_c = sc.arcs[sc.chain_arcs[arc_start as usize]].curve;
        let last_c = sc.arcs[sc.chain_arcs[(arc_start + arc_len - 1) as usize]].curve;
        sc.chains.push(ChainInfo {
            arc_start,
            arc_len,
            best_group: best_g,
            mult: g0.mult,
            start_pt: first_c.start(),
            end_pt: last_c.end(),
            start_dir: first_c.start_unit_dir(),
            end_dir: last_c.end_unit_dir(),
            start_v: u32::MAX,
            end_v: u32::MAX,
            w_left: 0,
            w_right: 0,
            w_known: false,
        });
    }

    let n_chains = sc.chains.len();
    sc.half_edges.clear();
    sc.half_edges.reserve(n_chains * 2);
    for (ci, ch) in sc.chains.iter().enumerate() {
        let (sd, sok) = match ch.start_dir {
            Some(d) => (d, true),
            None => ([1.0, 0.0], false),
        };
        sc.half_edges.push(HalfEdge {
            chain: ci as u32,
            is_start: true,
            pt: ch.start_pt,
            angle: sd[1].atan2(sd[0]),
            dir: sd,
            dir_ok: sok,
            delta_ccw: ch.mult,
            vert: u32::MAX,
        });
        let (ed, eok) = match ch.end_dir {
            Some(d) => ([-d[0], -d[1]], true),
            None => ([1.0, 0.0], false),
        };
        sc.half_edges.push(HalfEdge {
            chain: ci as u32,
            is_start: false,
            pt: ch.end_pt,
            angle: ed[1].atan2(ed[0]),
            dir: ed,
            dir_ok: eok,
            delta_ccw: -ch.mult,
            vert: u32::MAX,
        });
    }

    let n_he = sc.half_edges.len();
    let vert_eps = coin_eps * 2.0;
    sc.snap_pts.clear();
    sc.snap_pts.extend(sc.half_edges.iter().map(|he| he.pt));
    cluster_points_x(&sc.snap_pts, &mut sc.he_order, &mut sc.snap_rep, vert_eps);
    sc.vert_counts.clear();
    for i in 0..n_he {
        let rep = sc.snap_rep[i] as usize;
        if sc.half_edges[rep].vert == u32::MAX {
            let vid = sc.vert_counts.len() as u32;
            sc.half_edges[rep].vert = vid;
            sc.vert_counts.push(0);
        }
        let vid = sc.half_edges[rep].vert;
        sc.half_edges[i].vert = vid;
        sc.vert_counts[vid as usize] += 1;
    }

    for he in &sc.half_edges {
        if he.is_start {
            sc.chains[he.chain as usize].start_v = he.vert;
        } else {
            sc.chains[he.chain as usize].end_v = he.vert;
        }
    }

    let n_verts = sc.vert_counts.len();
    sc.vert_offsets.clear();
    sc.vert_offsets.reserve(n_verts + 1);
    let mut acc = 0u32;
    for &c in &sc.vert_counts {
        sc.vert_offsets.push(acc);
        acc += c;
    }
    sc.vert_offsets.push(acc);

    sc.vert_cursor.clear();
    sc.vert_cursor
        .extend_from_slice(&sc.vert_offsets[..n_verts]);
    sc.vert_he.clear();
    sc.vert_he.resize(n_he, 0);
    for (hi, he) in sc.half_edges.iter().enumerate() {
        let v = he.vert as usize;
        let slot = sc.vert_cursor[v] as usize;
        sc.vert_he[slot] = hi;
        sc.vert_cursor[v] += 1;
    }

    sc.vert_ok.clear();
    sc.vert_ok.resize(n_verts, false);
    for v in 0..n_verts {
        let s = sc.vert_offsets[v] as usize;
        let e = sc.vert_offsets[v + 1] as usize;
        let k = e - s;
        if k < 2 {
            continue;
        }
        let slice = &mut sc.vert_he[s..e];
        for i in 1..k {
            let key = slice[i];
            let ka = sc.half_edges[key].angle;
            let mut j = i;
            while j > 0 && sc.half_edges[slice[j - 1]].angle > ka {
                slice[j] = slice[j - 1];
                j -= 1;
            }
            slice[j] = key;
        }
        let mut ok = true;
        let mut dsum = 0i32;
        for r in 0..k {
            let h0 = sc.half_edges[slice[r]];
            let h1 = sc.half_edges[slice[(r + 1) % k]];
            dsum += h0.delta_ccw;
            if !h0.dir_ok {
                ok = false;
                break;
            }
            let c_ang = dot(h0.dir, h1.dir);
            let s_ang = cross(h0.dir, h1.dir);
            if c_ang > 0.9999 && s_ang.abs() < 1e-2 {
                ok = false;
                break;
            }
        }
        if ok && dsum == 0 {
            sc.vert_ok[v] = true;
        }
    }

    sc.vert_done.clear();
    sc.vert_done.resize(n_verts, false);
    sc.bfs_queue.clear();

    for ci in 0..n_chains {
        if sc.chains[ci].w_known {
            continue;
        }
        let bg = sc.groups[sc.chains[ci].best_group];
        let rep_arc = sc.arcs[bg.rep];
        let mut sample = None;
        for u in [0.5, 0.37, 0.63] {
            let tg = rep_arc.curve.deriv(u);
            if dot(tg, tg) > 1e-24 {
                sample = Some((u, rep_arc.curve.eval(u), tg));
                break;
            }
        }
        let (u_sample, m_pt, tang) = sample?;
        let use_x_ray = tang[1].abs() >= 0.25 * tang[0].abs();
        let mem_slice =
            &sc.group_members[bg.mem_start as usize..(bg.mem_start + bg.mem_len) as usize];

        let mut w_after = 0i32;
        for oi in 0..n {
            let mut excl_t: Option<f64> = None;
            for &mi in mem_slice {
                let arc = &sc.arcs[mi];
                if arc.orig_idx == oi {
                    let u = if dist2(arc.curve.start(), rep_arc.curve.start())
                        <= dist2(arc.curve.start(), rep_arc.curve.end())
                    {
                        u_sample
                    } else {
                        1.0 - u_sample
                    };
                    excl_t = Some(arc.t0_orig + u * (arc.t1_orig - arc.t0_orig));
                    break;
                }
            }
            let delta = if use_x_ray {
                ray_x_crossings(&sc.curves[oi], sc.bboxes[oi], m_pt, excl_t)?
            } else {
                ray_y_crossings(&sc.curves[oi], sc.bboxes[oi], m_pt, excl_t)?
            };
            w_after += delta;
        }

        let step_sign = if use_x_ray {
            if tang[1] > 0.0 { 1 } else { -1 }
        } else if tang[0] > 0.0 {
            -1
        } else {
            1
        };
        let (w_left, w_right) = if step_sign > 0 {
            (w_after + bg.mult, w_after)
        } else {
            (w_after, w_after - bg.mult)
        };
        sc.chains[ci].w_left = w_left;
        sc.chains[ci].w_right = w_right;
        sc.chains[ci].w_known = true;

        sc.bfs_queue.clear();
        sc.bfs_queue.push(ci);
        let mut q_head = 0usize;
        while q_head < sc.bfs_queue.len() {
            let cur = sc.bfs_queue[q_head];
            q_head += 1;
            let cur_ch = sc.chains[cur];
            for (v_u32, cur_is_start) in [(cur_ch.start_v, true), (cur_ch.end_v, false)] {
                let v = v_u32 as usize;
                if v >= n_verts || !sc.vert_ok[v] || sc.vert_done[v] {
                    continue;
                }
                sc.vert_done[v] = true;
                let s = sc.vert_offsets[v] as usize;
                let e = sc.vert_offsets[v + 1] as usize;
                let k = e - s;
                let mut r0 = None;
                for r in 0..k {
                    let h = sc.half_edges[sc.vert_he[s + r]];
                    if h.chain as usize == cur && h.is_start == cur_is_start {
                        r0 = Some(r);
                        break;
                    }
                }
                let Some(r0) = r0 else { continue };
                let mut w_cur = if cur_is_start {
                    cur_ch.w_right
                } else {
                    cur_ch.w_left
                };
                for step in 0..k {
                    let h = sc.half_edges[sc.vert_he[s + (r0 + step) % k]];
                    let w_cw = w_cur;
                    let w_ccw = w_cur + h.delta_ccw;
                    w_cur = w_ccw;
                    let (wl, wr) = if h.is_start {
                        (w_ccw, w_cw)
                    } else {
                        (w_cw, w_ccw)
                    };
                    let target = h.chain as usize;
                    if !sc.chains[target].w_known {
                        sc.chains[target].w_left = wl;
                        sc.chains[target].w_right = wr;
                        sc.chains[target].w_known = true;
                        sc.bfs_queue.push(target);
                    } else if sc.chains[target].w_left != wl || sc.chains[target].w_right != wr {
                        return None;
                    }
                }
            }
        }
    }

    // 7. Emit boundary chains where fill(w_left) != fill(w_right).
    sc.kept.clear();
    let fill_pred = |w: i32| -> bool {
        match rule {
            FillRule::NonZero => w != 0,
            FillRule::EvenOdd => (w & 1) != 0,
        }
    };
    for ch in &sc.chains {
        let f_l = fill_pred(ch.w_left);
        let f_r = fill_pred(ch.w_right);
        if f_l == f_r {
            continue;
        }
        let a_slice = &sc.chain_arcs[ch.arc_start as usize..(ch.arc_start + ch.arc_len) as usize];
        if f_r {
            for &ai in a_slice {
                sc.kept.push(sc.arcs[ai].curve);
            }
        } else {
            for &ai in a_slice.iter().rev() {
                sc.kept.push(sc.arcs[ai].curve.reversed());
            }
        }
    }

    pack_output(sc, snap_eps, work, hints)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::outline::IDENTITY;
    use crate::raster::edges::trace::Trace;
    use crate::raster::edges::{Drawer, Raster, Shape};

    fn draw_commands(commands: &[Command], rule: FillRule, w: u32, h: u32) -> Vec<u8> {
        let mut trace = Trace::default();
        trace.set(commands.iter().copied());
        let mut shape = Shape::default();
        shape.set(&mut trace, &IDENTITY, rule, usize::MAX);
        let area = Raster {
            x: 0,
            y: 0,
            width: w,
            height: h,
        };
        let mut out = vec![0u8; (w * h) as usize];
        Drawer::default().fill(Kernel::chosen(), &shape, &area, &mut out, w as usize);
        out
    }

    fn draw_planar(pg: &PlanarGlyph, w: u32, h: u32) -> Vec<u8> {
        let mut trace = Trace::default();
        trace.set_planar(pg);
        assert!(!trace.numbered());
        let mut shape = Shape::default();
        shape.set(&mut trace, &IDENTITY, FillRule::NonZero, usize::MAX);
        let area = Raster {
            x: 0,
            y: 0,
            width: w,
            height: h,
        };
        let mut out = vec![0u8; (w * h) as usize];
        Drawer::default().fill(Kernel::chosen(), &shape, &area, &mut out, w as usize);
        out
    }

    /// Exact 32-row-per-pixel analytic-subspan reference rasteriser in f64.
    fn ref_fill_f64(commands: &[Command], w: usize, h: usize, rule: FillRule) -> Vec<f64> {
        let mut curves = Vec::new();
        let mut sc = PlanarScratch::default();
        let _ = ingest_commands(commands, &mut sc);
        curves.extend_from_slice(&sc.curves);
        let bboxes: Vec<[f64; 4]> = curves.iter().map(Curve::bbox).collect();
        let mut out = vec![0.0f64; w * h];
        const SY: usize = 32;
        const SX: usize = 32;
        let inv = 1.0 / (SX * SY) as f64;
        for py in 0..h {
            for sy in 0..SY {
                let y = py as f64 + (sy as f64 + 0.5) / SY as f64;
                for px in 0..w {
                    let mut filled = 0usize;
                    for sx in 0..SX {
                        let x = px as f64 + (sx as f64 + 0.5) / SX as f64;
                        let mut wind = 0i32;
                        for (c, &bb) in curves.iter().zip(&bboxes) {
                            wind += ray_x_crossings(c, bb, [x, y], None).unwrap_or(0);
                        }
                        let inside = match rule {
                            FillRule::NonZero => wind != 0,
                            FillRule::EvenOdd => (wind & 1) != 0,
                        };
                        if inside {
                            filled += 1;
                        }
                    }
                    out[py * w + px] += filled as f64 * inv;
                }
            }
        }
        out
    }

    fn max_diff_f64(rf: &[f64], got: &[u8]) -> u8 {
        rf.iter()
            .zip(got)
            .map(|(&r, &g)| (r * 255.0 - f64::from(g)).abs().round() as u8)
            .max()
            .unwrap_or(0)
    }

    #[test]
    fn planarises_self_crossing_tangent_cusp_collinear_and_nested() {
        let mut sc = PlanarScratch::default();
        let cases: &[(&str, FillRule, Vec<Command>)] = &[
            (
                "bowtie",
                FillRule::NonZero,
                vec![
                    Command::Move([8.0, 8.0]),
                    Command::Line([56.0, 56.0]),
                    Command::Line([56.0, 8.0]),
                    Command::Line([8.0, 56.0]),
                    Command::Close,
                ],
            ),
            (
                "overlapping_squares_nonzero",
                FillRule::NonZero,
                vec![
                    Command::Move([8.0, 8.0]),
                    Command::Line([40.0, 8.0]),
                    Command::Line([40.0, 40.0]),
                    Command::Line([8.0, 40.0]),
                    Command::Close,
                    Command::Move([24.0, 24.0]),
                    Command::Line([56.0, 24.0]),
                    Command::Line([56.0, 56.0]),
                    Command::Line([24.0, 56.0]),
                    Command::Close,
                ],
            ),
            (
                "overlapping_squares_evenodd",
                FillRule::EvenOdd,
                vec![
                    Command::Move([8.0, 8.0]),
                    Command::Line([40.0, 8.0]),
                    Command::Line([40.0, 40.0]),
                    Command::Line([8.0, 40.0]),
                    Command::Close,
                    Command::Move([24.0, 24.0]),
                    Command::Line([56.0, 24.0]),
                    Command::Line([56.0, 56.0]),
                    Command::Line([24.0, 56.0]),
                    Command::Close,
                ],
            ),
            (
                "tangent_quads",
                FillRule::NonZero,
                vec![
                    Command::Move([8.0, 32.0]),
                    Command::Quad([32.0, 4.0], [56.0, 32.0]),
                    Command::Quad([32.0, 60.0], [8.0, 32.0]),
                    Command::Close,
                    Command::Move([16.0, 32.0]),
                    Command::Quad([32.0, 4.0], [48.0, 32.0]),
                    Command::Quad([32.0, 60.0], [16.0, 32.0]),
                    Command::Close,
                ],
            ),
            (
                "cubic_crunode_loop",
                FillRule::NonZero,
                vec![
                    Command::Move([10.0, 50.0]),
                    Command::Cubic([58.0, 4.0], [6.0, 4.0], [54.0, 50.0]),
                    Command::Line([10.0, 50.0]),
                    Command::Close,
                ],
            ),
            (
                "collinear_quad_overlap",
                FillRule::NonZero,
                vec![
                    Command::Move([8.0, 16.0]),
                    Command::Quad([32.0, 16.0], [56.0, 16.0]),
                    Command::Line([56.0, 48.0]),
                    Command::Line([8.0, 48.0]),
                    Command::Close,
                    Command::Move([20.0, 16.0]),
                    Command::Line([44.0, 16.0]),
                    Command::Line([44.0, 56.0]),
                    Command::Line([20.0, 56.0]),
                    Command::Close,
                ],
            ),
            (
                "nested_counter",
                FillRule::NonZero,
                vec![
                    Command::Move([6.0, 6.0]),
                    Command::Line([58.0, 6.0]),
                    Command::Line([58.0, 58.0]),
                    Command::Line([6.0, 58.0]),
                    Command::Close,
                    Command::Move([18.0, 18.0]),
                    Command::Line([18.0, 46.0]),
                    Command::Line([46.0, 46.0]),
                    Command::Line([46.0, 18.0]),
                    Command::Close,
                ],
            ),
        ];
        for (name, rule, cmds) in cases {
            let pg = planarise(cmds, *rule, 42, Hints::default(), &mut sc)
                .unwrap_or_else(|| panic!("{name} failed to planarise"));
            assert_eq!(pg.work, 42);
            let got = draw_planar(&pg, 64, 64);
            let rf = ref_fill_f64(cmds, 64, 64, *rule);
            let diff_ref = max_diff_f64(&rf, &got);
            assert!(diff_ref <= 16, "{name}: max diff vs f64 ref = {diff_ref}");
            let orig = draw_commands(cmds, *rule, 64, 64);
            let diff_orig = orig
                .iter()
                .zip(&got)
                .map(|(&a, &b)| a.abs_diff(b))
                .max()
                .unwrap_or(0);
            assert!(
                diff_orig <= 16,
                "{name}: max diff vs numbered = {diff_orig}"
            );
        }
    }

    #[test]
    fn ray_x_crossings_endpoint_side_flip() {
        let bbox = |pts: &[P2]| -> [f64; 4] {
            let mut b = [
                f64::INFINITY,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NEG_INFINITY,
            ];
            for &[x, y] in pts {
                b[0] = b[0].min(x);
                b[1] = b[1].min(y);
                b[2] = b[2].max(x);
                b[3] = b[3].max(y);
            }
            b
        };
        let cases: &[(Curve, i32, &str)] = &[
            // Crossing cases with y_end > 0
            (
                Curve::Cubic([[10.0, 1e-10], [0.0, -50.0], [10.0, -100.0], [10.0, -50.0]]),
                -1,
                "cubic t~=0 crossing down from +1e-10",
            ),
            (
                Curve::Cubic([[10.0, -50.0], [10.0, -100.0], [0.0, -50.0], [10.0, 1e-10]]),
                1,
                "cubic t~=1 crossing up to +1e-10",
            ),
            (
                Curve::Quad([[10.0, 1e-14], [-1.0, -0.5], [10.0, -1.0]]),
                -1,
                "quad t~=0 crossing down from +1e-14",
            ),
            (
                Curve::Quad([[10.0, -1.0], [-1.0, -0.5], [10.0, 1e-14]]),
                1,
                "quad t~=1 crossing up to +1e-14",
            ),
            // Non-crossing counterparts staying above py = 0.0
            (
                Curve::Cubic([[10.0, 1e-10], [0.0, 50.0], [10.0, 100.0], [10.0, 50.0]]),
                0,
                "cubic t~=0 staying above 0",
            ),
            (
                Curve::Cubic([[10.0, 50.0], [10.0, 100.0], [0.0, 50.0], [10.0, 1e-10]]),
                0,
                "cubic t~=1 staying above 0",
            ),
            (
                Curve::Quad([[10.0, 1e-14], [-1.0, 0.5], [10.0, 1.0]]),
                0,
                "quad t~=0 staying above 0",
            ),
            (
                Curve::Quad([[10.0, 1.0], [-1.0, 0.5], [10.0, 1e-14]]),
                0,
                "quad t~=1 staying above 0",
            ),
        ];
        for &(c, want, label) in cases {
            let b = match c {
                Curve::Line(p) => bbox(&p),
                Curve::Quad(p) => bbox(&p),
                Curve::Cubic(p) => bbox(&p),
            };
            assert_eq!(
                ray_x_crossings(&c, b, [0.0, 0.0], None),
                Some(want),
                "{label}"
            );
        }
    }

    #[test]
    fn enforces_in_curve_cap() {
        let mut cmds = Vec::new();
        cmds.push(Command::Move([0.0, 0.0]));
        for i in 1..=513 {
            cmds.push(Command::Line([i as f32, (i & 1) as f32 * 10.0]));
        }
        cmds.push(Command::Close);
        let mut sc = PlanarScratch::default();
        assert!(planarise(&cmds, FillRule::NonZero, 0, Hints::default(), &mut sc).is_none());
    }

    #[test]
    fn enforces_non_finite_cap() {
        let cmds = [
            Command::Move([0.0, 0.0]),
            Command::Line([f32::NAN, 10.0]),
            Command::Line([10.0, 10.0]),
            Command::Close,
        ];
        let mut sc = PlanarScratch::default();
        assert!(planarise(&cmds, FillRule::NonZero, 0, Hints::default(), &mut sc).is_none());
    }
}
