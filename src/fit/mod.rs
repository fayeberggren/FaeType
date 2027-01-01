//! Grid fitting (`docs/design.md`, Grid fitting): moving outline points
//! vertically so stems and alignment zones land on the pixel grid, from
//! data only, never font code.
//!
//! [`mode`] chooses none or light fitting from the size, the device
//! scale, and the caller's Fontconfig `hintstyle`. Light fitting moves
//! only y coordinates, by at most one pixel, from one of two sources:
//!
//! - A CFF or CFF2 glyph with horizontal stem hints fits them
//!   ([`hinted`]): each `hstem`, edge hints included, snaps to the
//!   Private DICT's alignment zones ([`blues`]) or the grid with a
//!   unified `DeadZone(0.15)` optical width anchored on one edge (whole
//!   pixel widths when inside the dead zone or at least one pixel),
//!   resolving conflicts with a global 1D DP/DAG solver; its points
//!   follow the stems `hintmask` makes active where they are drawn.
//! - Any other glyph is analysed ([`autofit`]): segments and edges are
//!   found on the outline and linked into stems, and fitted against the
//!   blue zones and standard stem heights ([`globals`]) of the script of
//!   its text; strong points move with the edges and weak points
//!   are interpolated.
//!
//! The method follows the published FreeType auto-hinter design (David
//! Turner's pages at <https://freetype.org/autohinting/>, and Turner and
//! Lemberg, "Real-Time Grid Fitting of Typographic Outlines", TUGboat
//! 24:3, 2003); no FreeType code was read. Every fitted stem anchors at
//! least one edge on a whole pixel (or blue zone) and every point moves
//! by at most one pixel, while an unlinked edge inside a sub-pixel gap
//! keeps its proportional position without rounding. An edge already on
//! a whole pixel stays: fitting a hinted glyph's fitted outline again by
//! its fitted hints leaves it in place, while analysing a fitted outline
//! again can find segments where fitting flattened a curve or closed a
//! counter, and move it.

pub mod autofit;
pub mod blues;
pub mod globals;
pub mod hinted;
mod points;
mod scripts;
mod segments;
#[cfg(test)]
mod tests;

pub use globals::{Globals, Reference, ScaledStyle, Style};
pub use points::{Point, Points};

use super::outline::{Command, Hints};
use blues::Blues;

/// How a glyph is fitted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Mode {
    /// Unfitted: the outline as designed, positioned at subpixel phases.
    #[default]
    None,
    /// Vertical fitting only; horizontal subpixel positioning is kept. A
    /// glyph without stem hints is fitted by the heights and stems of the
    /// reference.
    Light(Reference),
}

impl Mode {
    /// Its number, under 64: 0 for none, else 1 and the place of the
    /// reference in `scripts::REFERENCES`. O(1).
    pub(crate) fn number(self) -> u8 {
        const { assert!(scripts::REFERENCES.len() < 63) };
        match self {
            Mode::None => 0,
            Mode::Light(Reference(place)) => 1 + place,
        }
    }
}

/// Fontconfig's `hintstyle` (`hintnone`, `hintslight`, `hintmedium`,
/// `hintfull`), or the same choice from another source.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HintStyle {
    None,
    Slight,
    Medium,
    Full,
}

/// The device scale from which glyphs are never fitted.
pub const HIGH_DENSITY: f32 = 1.5;
/// The size in device pixels per em from which glyphs are unfitted unless
/// a `hintstyle` asks otherwise.
pub const LARGE_PPEM: f32 = 24.0;

/// The mode for text of `ppem` device pixels per em at `device_scale`
/// device pixels per dp: none at a device scale of 1,5 or more, whatever
/// `style` says; below it, `style` decides when set (`None` selects none,
/// the others light), and otherwise light below 24 ppem. Light fitting is by
/// `reference`. O(1).
pub fn mode(style: Option<HintStyle>, ppem: f32, device_scale: f32, reference: Reference) -> Mode {
    if device_scale >= HIGH_DENSITY {
        return Mode::None;
    }
    match style {
        Some(HintStyle::None) => Mode::None,
        Some(HintStyle::Slight | HintStyle::Medium | HintStyle::Full) => Mode::Light(reference),
        None if ppem < LARGE_PPEM => Mode::Light(reference),
        None => Mode::None,
    }
}

/// What fitting reuses between glyphs, and what the last fit placed.
#[derive(Debug, Default)]
pub struct Scratch {
    points: Points,
    autofit: autofit::Scratch,
    hinted: hinted::Scratch,
    stems: Vec<[f32; 2]>,
}

impl Scratch {
    /// The stems the last fit placed, each its lower and upper edge in
    /// font units after fitting.
    pub fn stems(&self) -> &[[f32; 2]] {
        &self.stems
    }

    /// Forgets the stems, as for an outline that nothing fits. O(1).
    pub fn clear(&mut self) {
        self.stems.clear();
    }
}

/// Whether there is a grid to fit to at `scale` pixels per font unit. O(1).
fn fits_at(scale: f32) -> bool {
    scale.is_finite() && scale > 0.0
}

/// Fits `commands`, a CFF or CFF2 glyph in font units, at `scale` pixels per
/// font unit by its stem `hints`, against the alignment zones `blues` of its
/// Private DICT, and rewrites those hints to their fitted positions. `false`,
/// with nothing changed, where none is horizontal or `scale` is not a finite
/// one above 0. Only y coordinates change. O(as for [`hinted::fit`]).
pub fn by_hints(
    commands: &mut [Command],
    hints: &mut Hints,
    blues: &Blues,
    scale: f32,
    scratch: &mut Scratch,
) -> bool {
    let Scratch { hinted, stems, .. } = scratch;
    stems.clear();
    fits_at(scale) && hinted::fit(commands, hints, blues, scale, hinted, stems)
}

/// Fits `commands`, an outline in font units of a face of `units_per_em`, at
/// `scale` pixels per font unit by analysing it against `style`, its
/// reference's at that size. An outline that has a coordinate that is not
/// finite stays as it is, as any does where `scale` is not a finite one above
/// 0. Only y coordinates change. O(as for [`autofit::fit`]).
pub fn by_outline(
    commands: &mut [Command],
    units_per_em: f32,
    style: &ScaledStyle,
    scale: f32,
    scratch: &mut Scratch,
) {
    let Scratch {
        points,
        autofit,
        stems,
        ..
    } = scratch;
    stems.clear();
    if !fits_at(scale) {
        return;
    }
    points.load(commands);
    if autofit::fit(points, units_per_em, style, scale, autofit, stems) {
        points.store(commands);
    }
}

/// Maximum DP candidates kept per stem.
const MAX_CANDS: usize = 4;
/// Grid alignment tolerance in pixels (`1 / 1.024`).
const GRID_EPS: f32 = 1.0 / 1024.0;
/// Stems at least 1 px wide snap to an integer width when within this many
/// pixels of one, eliminating faint secondary-row fringes while preserving
/// optical weights elsewhere.
const DEAD_ZONE: f32 = 0.15;
/// Objective weights for two-sided global 1D stem placement.
const LAMBDA_W: f32 = 2.0;
pub(crate) const LAMBDA_G: f32 = 0.75;
const LAMBDA_C: f32 = 12.0;
const LAMBDA_BLEED: f32 = 6.0;
const LAMBDA_ADJ: f32 = 0.8;
const LAMBDA_ROW: f32 = 4.0;

/// Rounds `value` to the nearest whole number, halves up, as pixel
/// positions round. O(1).
fn round(value: f32) -> f32 {
    (value + 0.5).floor()
}

/// Whether `value` pixels lies on a whole pixel, within 1/1.024, as a
/// fitted edge does. O(1).
fn on_grid(value: f32) -> bool {
    (value - round(value)).abs() <= 1.0 / 1024.0
}

/// The whole pixel nearest the whole pixel `target` within one pixel of
/// `original`, or `target` where that is not a number. O(1).
fn within_a_pixel(target: f32, original: f32) -> f32 {
    let (low, high) = ((original - 1.0).ceil(), (original + 1.0).floor());
    if target < low {
        low
    } else if target > high {
        high
    } else {
        target
    }
}

/// Applies the unified `DeadZone(0.15)` optical width rule to a regularised
/// width in pixels, returning `(fitted_width, is_integer)`. O(1).
#[inline(always)]
fn apply_dead_zone(width: f32) -> (f32, bool) {
    if width < 1.0 {
        return (width, false);
    }
    let rounded = round(width).max(1.0);
    if (width - rounded).abs() <= DEAD_ZONE {
        (rounded, true)
    } else {
        (width, false)
    }
}

/// Fitted width in pixels given `width` in pixels and an optional single
/// standard width in pixels, returning `(fitted_width, is_integer)`. O(1).
#[inline(always)]
pub(crate) fn stem_width_single(width: f32, standard: Option<f32>) -> (f32, bool) {
    let best_s = match standard {
        Some(s) if s > 0.0 && !(width < 1.0 && s >= 1.0) => {
            let tol = if width < 1.0 {
                (s * 0.25).min(0.5)
            } else {
                (s * 0.15).min(0.5)
            };
            if (width - s).abs() <= tol { s } else { width }
        }
        _ => width,
    };
    apply_dead_zone(best_s)
}

/// Fitted width in pixels given `width` in pixels and sorted snap widths in
/// font units (`StdHW`/`StemSnapH`), scaled on the fly by `scale`. Returns
/// `(fitted_width, is_integer)`. O(s) for s ≤ 12 snaps.
#[inline(always)]
pub(crate) fn stem_width_snaps(width: f32, snaps_units: &[f32], scale: f32) -> (f32, bool) {
    let mut best_s = width;
    if !snaps_units.is_empty() {
        let mut best_d = f32::INFINITY;
        let sub = width < 1.0;
        for &su in snaps_units {
            let s = su * scale;
            if !s.is_finite() || s <= 0.0 || (sub && s >= 1.0) {
                continue;
            }
            let tol = if sub {
                (s * 0.25).min(0.5)
            } else {
                (s * 0.15).min(0.5)
            };
            let d = (width - s).abs();
            if d <= tol && d < best_d {
                best_d = d;
                best_s = s;
            }
        }
    }
    apply_dead_zone(best_s)
}

/// The edge `free` pixels of a stem whose other edge is fitted at `anchor`,
/// `width` its fitted width, `up` when the free edge is the upper one: keeps
/// exact optical `width` when within a pixel, otherwise for `width >= 1`
/// tries whole widths near `width` within a pixel. `None` when none fits.
/// O(1).
#[inline(always)]
fn place_from(anchor: f32, free: f32, width: f32, up: bool) -> Option<f32> {
    let sign = if up { 1.0 } else { -1.0 };
    let exact = anchor + sign * width;
    if (exact - free).abs() <= 1.0 {
        return Some(exact);
    }
    if width < 1.0 {
        return None;
    }
    let base = round(width).max(1.0);
    for w in [base, base - 1.0, base + 1.0, base - 2.0, base + 2.0] {
        if w >= 1.0 {
            let edge = anchor + sign * w;
            if (edge - free).abs() <= 1.0 {
                return Some(edge);
            }
        }
    }
    None
}

/// Places a free stem `[low, high]` with target `width` (`is_int` when whole)
/// at its unary-optimal 1-edge-anchored position minimising midpoint
/// displacement, returning `((fl, fh), du)` where `du >= 0` is a conservative
/// lower bound on the unary cost increase `U(c') - U(c*)` of any other valid
/// DP candidate `c' != c*`. O(1).
#[inline(always)]
pub(crate) fn place_free_unary(low: f32, high: f32, width: f32, is_int: bool) -> ((f32, f32), f32) {
    let mid = 0.5 * (low + high);
    if !is_int {
        let lf = low.floor();
        let hf = high.floor();
        let hw = 0.5 * width;
        let t_tie = if on_grid(hf - width) { 0.0 } else { 1e-5 };
        let mut best = (0.0f32, 0.0f32);
        let mut best_c = f32::INFINITY;
        let mut alt_c = f32::INFINITY;
        let mut consider = |fl: f32, fh: f32, d: f32, tie: f32, ok: bool| {
            if ok {
                let c = d * d + tie;
                if c < best_c {
                    alt_c = best_c;
                    best_c = c;
                    best = (fl, fh);
                } else if c < alt_c {
                    alt_c = c;
                }
            }
        };
        let db = lf + hw - mid;
        let b0h = lf + width;
        consider(lf, b0h, db, 0.0, (b0h - high).abs() <= 1.0 && width >= 0.0);
        let b1h = lf + 1.0 + width;
        consider(
            lf + 1.0,
            b1h,
            db + 1.0,
            0.0,
            (b1h - high).abs() <= 1.0 && width >= 0.0,
        );
        let dt = hf - hw - mid;
        let t0l = hf - width;
        consider(t0l, hf, dt, t_tie, (t0l - low).abs() <= 1.0 && width >= 0.0);
        let t1l = hf + 1.0 - width;
        consider(
            t1l,
            hf + 1.0,
            dt + 1.0,
            t_tie,
            (t1l - low).abs() <= 1.0 && width >= 0.0,
        );
        if !best_c.is_finite() {
            let a = round(low);
            return ((a, a + width), 0.0);
        }
        let dm = (0.5 * (best.0 + best.1) - mid).abs();
        let shift_du = (1.0 - 2.0 * dm).max(0.0);
        let mut du = (alt_c - best_c).max(0.0).min(shift_du);
        if width > 1.0 + 1e-4 {
            let rw = width.floor().max(1.0);
            let dw = width - rw;
            let relax_du = (LAMBDA_W * dw * dw - best_c).max(0.0);
            du = du.min(relax_du);
        }
        return (best, du);
    }
    let k = round(mid - 0.5 * width);
    let (fl, fh) = (k, k + width);
    if (fl - low).abs() <= 1.0 && (fh - high).abs() <= 1.0 {
        let dm = (k + 0.5 * width - mid).abs();
        let du = (1.0 - 2.0 * dm).max(0.0).min((LAMBDA_W - dm * dm).max(0.0));
        return ((fl, fh), du);
    }
    let k2 = if fl < low { k + 1.0 } else { k - 1.0 };
    if (k2 - low).abs() <= 1.0 && (k2 + width - high).abs() <= 1.0 {
        return ((k2, k2 + width), 0.0);
    }
    let a = round(low);
    ((a, within_a_pixel(a + width, high)), 0.0)
}

/// Whether a double-blue-zone stem of raw height `raw_w` and optical target
/// `w` may pin both edges to `span = blue_hi - blue_lo`: never compresses
/// below 1 px (or `raw_w` for sub-pixel strokes), and allows up to
/// `max(DEAD_ZONE, 0.15 * raw_w)` so tall body spans (baseline → x-height)
/// keep shared flat heights while strokes never distort sharply. O(1).
#[inline(always)]
pub(crate) fn both_blue_fits(raw_w: f32, w: f32, span: f32) -> bool {
    let min_span = if raw_w >= 1.0 { 1.0 } else { raw_w };
    let tol = DEAD_ZONE.max(0.15 * raw_w);
    span >= min_span - 1e-3 && (span - w).abs() <= tol + 1e-3
}

/// Places a stem whose lower and upper edges both fall in alignment zones
/// (`blue_lo`, `blue_hi`), pinning both only when [`both_blue_fits`] holds.
/// Otherwise delegates to [`place_both_blue_fallback`]. Returns
/// `((fl, fh), du, bl, bh)`. O(1).
#[inline(always)]
pub(crate) fn place_both_blue(
    lo: f32,
    hi: f32,
    raw_w: f32,
    w: f32,
    is_int: bool,
    blue_lo: f32,
    blue_hi: f32,
) -> ((f32, f32), f32, Option<f32>, Option<f32>) {
    let span = blue_hi - blue_lo;
    if both_blue_fits(raw_w, w, span) {
        return ((blue_lo, blue_hi), f32::INFINITY, None, None);
    }
    place_both_blue_fallback(lo, hi, w, is_int, blue_lo, blue_hi)
}

/// Cold single-blue/free fallback for [`place_both_blue`] when pinning both
/// zones would distort the stroke: picks the valid 1-edge-anchored candidate
/// with smaller midpoint displacement (ties to `blue_lo`). O(1).
#[cold]
#[inline(never)]
fn place_both_blue_fallback(
    lo: f32,
    hi: f32,
    w: f32,
    is_int: bool,
    blue_lo: f32,
    blue_hi: f32,
) -> ((f32, f32), f32, Option<f32>, Option<f32>) {
    let mid = 0.5 * (lo + hi);
    let cand_lo = place_from(blue_lo, hi, w, true).map(|fh| (blue_lo, fh));
    let cand_hi = place_from(blue_hi, lo, w, false).map(|fl| (fl, blue_hi));
    match (cand_lo, cand_hi) {
        (Some(a), Some(b)) => {
            let da = (0.5 * (a.0 + a.1) - mid).abs();
            let db = (0.5 * (b.0 + b.1) - mid).abs();
            if da <= db {
                (a, pinned_du(lo, hi, w, a.0, a.1, true), Some(blue_lo), None)
            } else {
                (
                    b,
                    pinned_du(lo, hi, w, b.0, b.1, false),
                    None,
                    Some(blue_hi),
                )
            }
        }
        (Some(a), None) => (a, pinned_du(lo, hi, w, a.0, a.1, true), Some(blue_lo), None),
        (None, Some(b)) => (
            b,
            pinned_du(lo, hi, w, b.0, b.1, false),
            None,
            Some(blue_hi),
        ),
        (None, None) => {
            let (pair, du) = place_free_unary(lo, hi, w, is_int);
            (pair, du, None, None)
        }
    }
}

/// Conservative unary cost increase for relaxing a blue-pinned stem `[pl, ph]`
/// inward by at least one pixel while keeping its blue edge fixed. O(1).
#[inline(always)]
pub(crate) fn pinned_du(low: f32, high: f32, width: f32, pl: f32, ph: f32, from_low: bool) -> f32 {
    if ph - pl <= 1.0 + 1e-4 {
        return f32::INFINITY;
    }
    let rw = ((ph - pl) - 1.0).floor().max(1.0);
    if rw >= (ph - pl) - 1e-4 {
        return f32::INFINITY;
    }
    let (rl, rh) = if from_low {
        (pl, pl + rw)
    } else {
        (ph - rw, ph)
    };
    if (rl - low).abs() > 1.0 + 1e-5 || (rh - high).abs() > 1.0 + 1e-5 {
        return f32::INFINITY;
    }
    let mid = 0.5 * (low + high);
    let dp = 0.5 * (pl + ph) - mid;
    let wp = (ph - pl) - width;
    let dr = 0.5 * (rl + rh) - mid;
    let wr = (rh - rl) - width;
    ((dr * dr + LAMBDA_W * wr * wr) - (dp * dp + LAMBDA_W * wp * wp)).max(0.0)
}

/// A stem or 0-width fixed barrier submitted to the global 1D stem solver.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct StemSpec {
    pub(crate) low: f32,
    pub(crate) high: f32,
    pub(crate) raw_width: f32,
    pub(crate) width: f32,
    pub(crate) pinned: Option<(f32, f32)>,
    pub(crate) blue_low: Option<f32>,
    pub(crate) blue_high: Option<f32>,
}

#[derive(Clone, Copy, Debug)]
struct CandList {
    cands: [(f32, f32); MAX_CANDS],
    unary: [f32; MAX_CANDS],
    len: u8,
}

impl CandList {
    #[inline(always)]
    fn new() -> Self {
        Self {
            cands: [(0.0, 0.0); MAX_CANDS],
            unary: [0.0; MAX_CANDS],
            len: 0,
        }
    }

    /// Fast path: when a stem is hard-pinned with no relaxation candidate,
    /// skip `build_cands` and construct a single-candidate list directly.
    #[inline(always)]
    fn single(fl: f32, fh: f32) -> Self {
        let mut cands = [(0.0, 0.0); MAX_CANDS];
        cands[0] = (fl, fh);
        Self {
            cands,
            unary: [0.0; MAX_CANDS],
            len: 1,
        }
    }

    #[inline(always)]
    fn push(&mut self, fl: f32, fh: f32, cost: f32) {
        if !fl.is_finite() || !fh.is_finite() || fh < fl {
            return;
        }
        let n = usize::from(self.len);
        for i in 0..n {
            if (self.cands[i].0 - fl).abs() < 1e-4 && (self.cands[i].1 - fh).abs() < 1e-4 {
                if cost < self.unary[i] {
                    self.unary[i] = cost;
                }
                return;
            }
        }
        if n < MAX_CANDS {
            self.cands[n] = (fl, fh);
            self.unary[n] = cost;
            self.len += 1;
        } else {
            let mut worst = 0;
            for i in 1..MAX_CANDS {
                if self.unary[i] > self.unary[worst] {
                    worst = i;
                }
            }
            if cost < self.unary[worst] {
                self.cands[worst] = (fl, fh);
                self.unary[worst] = cost;
            }
        }
    }
}

#[inline(always)]
fn unary_cost(s: &StemSpec, fl: f32, fh: f32) -> f32 {
    let disp = 0.5 * ((fl + fh) - (s.low + s.high));
    let w_err = (fh - fl) - s.width;
    let tie = if on_grid(fl) { 0.0 } else { 1e-5 };
    disp * disp + LAMBDA_W * w_err * w_err + tie
}

/// Inner pixel-row counter-contrast calculation given precomputed
/// `k = (b_fl + GRID_EPS).floor()` and `c_a = (a_fh - GRID_EPS).ceil()` with
/// `k <= c_a`. For `g_fit >= -1e-4`, `k < c_a` holds iff both `a_fh` and `b_fl`
/// lie strictly inside the same pixel row `c_a - 1` beyond `GRID_EPS` from
/// both boundaries. O(1).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn row_contrast_body(
    g_raw: f32,
    g_fit: f32,
    k: f32,
    c_a: f32,
    a_fl: f32,
    a_fh: f32,
    b_fl: f32,
    b_fh: f32,
) -> f32 {
    let w_min = g_raw.min(1.0);
    if k < c_a {
        let bleed = (1.0 - g_fit).max(0.0);
        LAMBDA_BLEED * w_min * bleed * bleed
    } else if a_fh - a_fl < 1.0 && b_fh - b_fl < 1.0 {
        LAMBDA_ADJ * w_min
    } else {
        let row_a = a_fh - a_fl.max(k - 1.0);
        let row_b = b_fh.min(k + 1.0) - b_fl;
        let row_ink = row_a.min(row_b);
        if row_ink > 0.35 {
            let ex = row_ink - 0.35;
            LAMBDA_ROW * w_min * ex * ex
        } else {
            0.0
        }
    }
}

/// Cold out-of-line entry for [`row_contrast_cost`], keeping hot stem loops
/// compact when adjacent stems leave an empty pixel row. O(1).
#[allow(clippy::too_many_arguments)]
#[cold]
#[inline(never)]
fn row_contrast_cost_cold(
    g_raw: f32,
    g_fit: f32,
    k: f32,
    c_a: f32,
    a_fl: f32,
    a_fh: f32,
    b_fl: f32,
    b_fh: f32,
) -> f32 {
    row_contrast_body(g_raw, g_fit, k, c_a, a_fl, a_fh, b_fl, b_fh)
}

/// Non-negative pixel-row counter-contrast penalty between adjacent fitted
/// stems `[a_fl, a_fh]` and `[b_fl, b_fh]` with raw gap `g_raw` and fitted gap
/// `g_fit`, penalising same-row fractional bleed, adjacent sub-pixel rows, and
/// heavy ink facing an occupied row with no empty row between them. O(1).
#[inline(always)]
pub(crate) fn row_contrast_cost(
    g_raw: f32,
    g_fit: f32,
    a_fl: f32,
    a_fh: f32,
    b_fl: f32,
    b_fh: f32,
) -> f32 {
    if g_raw >= 0.25 && g_fit < 2.0 {
        let k = (b_fl + GRID_EPS).floor();
        let c_a = (a_fh - GRID_EPS).ceil();
        if k <= c_a {
            return row_contrast_cost_cold(g_raw, g_fit, k, c_a, a_fl, a_fh, b_fl, b_fh);
        }
    }
    0.0
}

/// Pairwise transition cost between adjacent fitted stems `[a_fl, a_fh]` and
/// `[b_fl, b_fh]` with original edges `a_high` and `b_low`: gap drift,
/// counter-collapse penalty, overlap barrier, and pixel-row counter contrast.
/// Always non-negative for finite inputs. O(1).
#[inline(always)]
pub(crate) fn pair_cost(
    a_high: f32,
    b_low: f32,
    a_fl: f32,
    a_fh: f32,
    b_fl: f32,
    b_fh: f32,
) -> f32 {
    let g_raw = b_low - a_high;
    if g_raw <= GRID_EPS {
        return 0.0;
    }
    let g_fit = b_fl - a_fh;
    if g_fit < -1e-4 {
        return 1000.0 + 100.0 * (-g_fit);
    }
    let dg = g_fit - g_raw;
    let mut cost = LAMBDA_G * dg * dg;
    let target = g_raw.min(0.5);
    if g_fit < target {
        let def = 1.0 - g_fit.max(0.0) / target;
        cost += LAMBDA_C * g_raw.min(1.0) * def * def;
    }
    if g_raw >= 0.25 && g_fit < 2.0 {
        let k = (b_fl + GRID_EPS).floor();
        let c_a = (a_fh - GRID_EPS).ceil();
        if k <= c_a {
            cost += row_contrast_body(g_raw, g_fit, k, c_a, a_fl, a_fh, b_fl, b_fh);
        }
    }
    cost
}

fn build_cands(s: &StemSpec) -> CandList {
    let mut list = CandList::new();
    let valid = |fl: f32, fh: f32| {
        (fl - s.low).abs() <= 1.0 + 1e-5 && (fh - s.high).abs() <= 1.0 + 1e-5 && fh >= fl
    };
    if let Some((pl, ph)) = s.pinned {
        let can_relax = s.raw_width > 0.0
            && (ph - pl) > 1.0 + 1e-4
            && (s.blue_low.is_some() || s.blue_high.is_some());
        if !can_relax {
            return CandList::single(pl, ph);
        }
        list.push(pl, ph, unary_cost(s, pl, ph));
        let relaxed = ((ph - pl) - 1.0).floor().max(1.0);
        if relaxed < (ph - pl) - 1e-4 {
            if let Some(bl) = s.blue_low
                && valid(bl, bl + relaxed)
            {
                list.push(bl, bl + relaxed, unary_cost(s, bl, bl + relaxed));
            }
            if let Some(bh) = s.blue_high
                && valid(bh - relaxed, bh)
            {
                list.push(bh - relaxed, bh, unary_cost(s, bh - relaxed, bh));
            }
        }
        return list;
    }
    let lf = s.low.floor();
    let mut push_anchor = |fl: f32, fh: f32| {
        if valid(fl, fh) {
            list.push(fl, fh, unary_cost(s, fl, fh));
        }
    };
    if s.width < 1.0 || !on_grid(s.width) {
        if s.low - lf <= 1e-5 {
            push_anchor(lf - 1.0, lf - 1.0 + s.width);
        }
        for kk in [lf, lf + 1.0] {
            push_anchor(kk, kk + s.width);
        }
        if (lf + 1.0) - s.low <= 1e-5 {
            push_anchor(lf + 2.0, lf + 2.0 + s.width);
        }
        let hf = s.high.floor();
        if s.high - hf <= 1e-5 {
            push_anchor(hf - 1.0 - s.width, hf - 1.0);
        }
        for mm in [hf, hf + 1.0] {
            push_anchor(mm - s.width, mm);
        }
        if (hf + 1.0) - s.high <= 1e-5 {
            push_anchor(hf + 2.0 - s.width, hf + 2.0);
        }
        if s.width > 1.0 + 1e-4 {
            let rw = s.width.floor().max(1.0);
            if s.low - lf <= 1e-5 {
                push_anchor(lf - 1.0, lf - 1.0 + rw);
            }
            for kk in [lf, lf + 1.0] {
                push_anchor(kk, kk + rw);
            }
            if (lf + 1.0) - s.low <= 1e-5 {
                push_anchor(lf + 2.0, lf + 2.0 + rw);
            }
        }
    } else {
        for w in [s.width, s.width - 1.0, s.width + 1.0] {
            if w < 1.0 {
                continue;
            }
            if s.low - lf <= 1e-5 {
                push_anchor(lf - 1.0, lf - 1.0 + w);
            }
            for kk in [lf, lf + 1.0] {
                push_anchor(kk, kk + w);
            }
            if (lf + 1.0) - s.low <= 1e-5 {
                push_anchor(lf + 2.0, lf + 2.0 + w);
            }
        }
    }
    if list.len == 0 {
        let (p, _) = place_free_unary(s.low, s.high, s.width, on_grid(s.width));
        list.push(p.0, p.1, 0.0);
    }
    list
}

/// Reusable scratch buffers for the cold global 1D stem solver.
#[derive(Debug, Default)]
pub(crate) struct DpScratch {
    pub(crate) specs: Vec<StemSpec>,
    pub(crate) pairs: Vec<Option<(u32, u32)>>,
    pub(crate) order: Vec<usize>,
    pub(crate) masks: Vec<u64>,
    ordered: Vec<StemSpec>,
    cands: Vec<CandList>,
    back: Vec<[u8; MAX_CANDS]>,
    pub(crate) solved: Vec<(f32, f32)>,
    below_bits: Vec<u128>,
    above_bits: Vec<u128>,
    choice: Vec<usize>,
}

/// Exact two-sided 1D Viterbi DP for a sorted chain of stems `dp.order`.
/// O(k · C²) for k stems and C ≤ [`MAX_CANDS`].
#[cold]
#[inline(never)]
pub(crate) fn solve_chain_dp_cold(dp: &mut DpScratch) {
    let k = dp.order.len();
    if k == 0 {
        return;
    }
    dp.cands.clear();
    for &idx in &dp.order {
        dp.cands.push(build_cands(&dp.specs[idx]));
    }
    dp.back.clear();
    dp.back.resize(k, [0u8; MAX_CANDS]);
    dp.solved.resize(k, (0.0, 0.0));
    let mut prev_dp = [f32::INFINITY; MAX_CANDS];
    let mut cur_dp = [f32::INFINITY; MAX_CANDS];
    let n0 = usize::from(dp.cands[0].len);
    prev_dp[..n0].copy_from_slice(&dp.cands[0].unary[..n0]);
    for i in 1..k {
        let a_high = dp.specs[dp.order[i - 1]].high;
        let b_low = dp.specs[dp.order[i]].low;
        let n_p = usize::from(dp.cands[i - 1].len);
        let n_i = usize::from(dp.cands[i].len);
        for ci in 0..n_i {
            let (fl_i, fh_i) = dp.cands[i].cands[ci];
            let mut best_cost = f32::INFINITY;
            let mut best_p = 0u8;
            for cp in 0..n_p {
                if prev_dp[cp] >= best_cost {
                    continue;
                }
                let (fl_p, fh_p) = dp.cands[i - 1].cands[cp];
                let tr = pair_cost(a_high, b_low, fl_p, fh_p, fl_i, fh_i);
                let total = prev_dp[cp] + tr;
                if total < best_cost {
                    best_cost = total;
                    best_p = cp as u8;
                }
            }
            cur_dp[ci] = best_cost + dp.cands[i].unary[ci];
            dp.back[i][ci] = best_p;
        }
        prev_dp = cur_dp;
    }
    let mut best = 0usize;
    for c in 1..usize::from(dp.cands[k - 1].len) {
        if prev_dp[c] < prev_dp[best] {
            best = c;
        }
    }
    dp.solved[k - 1] = dp.cands[k - 1].cands[best];
    let mut cur = best;
    for i in (1..k).rev() {
        cur = usize::from(dp.back[i][cur]);
        dp.solved[i - 1] = dp.cands[i - 1].cands[cur];
    }
}

/// Checks whether stems `sa` and `sb` share any mask beyond the first 63.
/// O(m_extra) for m_extra masks beyond 63.
#[cold]
#[inline(never)]
fn coactive_extra(
    sa: usize,
    sb: usize,
    extra_masks: &[(usize, [u8; super::outline::MAX_STEMS / 8])],
) -> bool {
    extra_masks
        .iter()
        .any(|(_, m)| m[sa / 8] & (0x80 >> (sa % 8)) != 0 && m[sb / 8] & (0x80 >> (sb % 8)) != 0)
}

/// Fast co-activity check for ordered stems `a_pos` and `b_pos`, reading
/// `masks` via `order` and falling back to [`coactive_extra`] only when
/// `extra_masks` is non-empty. O(1) for ≤ 63 masks, O(m_extra) otherwise.
#[inline(always)]
fn coactive_fast(
    has_masks: bool,
    masks: &[u64],
    order: &[usize],
    stem_indices: &[usize],
    extra_masks: &[(usize, [u8; super::outline::MAX_STEMS / 8])],
    a_pos: usize,
    b_pos: usize,
) -> bool {
    !has_masks
        || (masks[order[a_pos]] & masks[order[b_pos]]) != 0
        || (!extra_masks.is_empty()
            && coactive_extra(
                stem_indices[order[a_pos]],
                stem_indices[order[b_pos]],
                extra_masks,
            ))
}

/// Co-active DAG solver for vertically overlapping or multi-mask CFF stems.
/// Builds non-overlapping immediate co-active neighbours in flat `u128`
/// bitsets for `k ≤ 128` (zero inner heap allocations; cold slice fallback
/// for `k > 128`). Solves in one exact pass when no two free stems share an
/// edge, via exact 1D DP with broken links for simple chains, and otherwise
/// via 4 alternating sweeps of exact coordinate + stressed pair descent.
/// O(k³ · m_extra + k³ · C + k² · C²) for k stems, C ≤ [`MAX_CANDS`], and
/// m_extra masks beyond 63.
#[cold]
#[inline(never)]
pub(crate) fn solve_dag_cold(
    dp: &mut DpScratch,
    has_masks: bool,
    stem_indices: &[usize],
    extra_masks: &[(usize, [u8; super::outline::MAX_STEMS / 8])],
) {
    let k = dp.order.len();
    if k == 0 {
        return;
    }
    dp.ordered.clear();
    dp.cands.clear();
    for &idx in &dp.order {
        let spec = dp.specs[idx];
        dp.ordered.push(spec);
        let c = match spec.pinned {
            Some((pl, ph))
                if !(spec.raw_width > 0.0
                    && (ph - pl) > 1.0 + 1e-4
                    && (spec.blue_low.is_some() || spec.blue_high.is_some())) =>
            {
                CandList::single(pl, ph)
            }
            _ => build_cands(&spec),
        };
        dp.cands.push(c);
    }
    dp.solved.resize(k, (0.0, 0.0));
    if k == 1 {
        let c = &dp.cands[0];
        let mut best = 0;
        for i in 1..usize::from(c.len) {
            if c.unary[i] < c.unary[best] {
                best = i;
            }
        }
        dp.solved[0] = c.cands[best];
        return;
    }
    if k > 128 {
        solve_dag_wide_cold(dp, has_masks, stem_indices, extra_masks);
        return;
    }

    dp.below_bits.clear();
    dp.below_bits.resize(k, 0);
    dp.above_bits.clear();
    dp.above_bits.resize(k, 0);
    let mut has_free_edge = false;
    for i in 0..k {
        let cur_low = dp.ordered[i].low;
        let i_free = dp.cands[i].len > 1;
        for j in (0..i).rev() {
            let j_high = dp.ordered[j].high;
            if cur_low <= j_high + 1.0 / 1024.0
                || !coactive_fast(
                    has_masks,
                    &dp.masks,
                    &dp.order,
                    stem_indices,
                    extra_masks,
                    j,
                    i,
                )
            {
                continue;
            }
            let mut bm = dp.below_bits[i];
            let mut shadowed = false;
            while bm != 0 {
                let m = bm.trailing_zeros() as usize;
                bm &= bm - 1;
                if dp.ordered[m].low > j_high + 1.0 / 1024.0
                    && coactive_fast(
                        has_masks,
                        &dp.masks,
                        &dp.order,
                        stem_indices,
                        extra_masks,
                        j,
                        m,
                    )
                {
                    shadowed = true;
                    break;
                }
            }
            if !shadowed {
                dp.below_bits[i] |= 1u128 << j;
                dp.above_bits[j] |= 1u128 << i;
                has_free_edge |= i_free && dp.cands[j].len > 1;
                if !has_masks {
                    break;
                }
            }
        }
    }

    // Exact single-pass fixed-neighbour solve: when every edge has at least one
    // fixed (len == 1) endpoint, all free stems decouple completely.
    if !has_free_edge {
        for i in 0..k {
            if dp.cands[i].len <= 1 {
                dp.solved[i] = dp.cands[i].cands[0];
            }
        }
        for i in 0..k {
            let n_i = usize::from(dp.cands[i].len);
            if n_i <= 1 {
                continue;
            }
            let i_spec = dp.ordered[i];
            let mut best_c = 0usize;
            let mut best_val = f32::INFINITY;
            for ci in 0..n_i {
                let mut val = dp.cands[i].unary[ci];
                if val >= best_val {
                    continue;
                }
                let (fl, fh) = dp.cands[i].cands[ci];
                let mut bm = dp.below_bits[i];
                while bm != 0 {
                    let j = bm.trailing_zeros() as usize;
                    bm &= bm - 1;
                    val += pair_cost(
                        dp.ordered[j].high,
                        i_spec.low,
                        dp.solved[j].0,
                        dp.solved[j].1,
                        fl,
                        fh,
                    );
                }
                if val >= best_val {
                    continue;
                }
                let mut am = dp.above_bits[i];
                while am != 0 {
                    let m = am.trailing_zeros() as usize;
                    am &= am - 1;
                    val += pair_cost(
                        i_spec.high,
                        dp.ordered[m].low,
                        fl,
                        fh,
                        dp.solved[m].0,
                        dp.solved[m].1,
                    );
                }
                if val < best_val {
                    best_val = val;
                    best_c = ci;
                }
            }
            dp.solved[i] = dp.cands[i].cands[best_c];
        }
        return;
    }

    let is_simple_chain = (0..k).all(|i| {
        dp.below_bits[i].count_ones() <= 1
            && dp.above_bits[i].count_ones() <= 1
            && (i == 0 || dp.below_bits[i] == 0 || dp.below_bits[i] == (1u128 << (i - 1)))
    });
    if is_simple_chain {
        dp.back.clear();
        dp.back.resize(k, [0u8; MAX_CANDS]);
        let mut prev_dp = [f32::INFINITY; MAX_CANDS];
        let mut cur_dp = [f32::INFINITY; MAX_CANDS];
        let n0 = usize::from(dp.cands[0].len);
        prev_dp[..n0].copy_from_slice(&dp.cands[0].unary[..n0]);
        for i in 1..k {
            let linked = dp.below_bits[i] != 0;
            let a_high = dp.ordered[i - 1].high;
            let b_low = dp.ordered[i].low;
            let n_p = usize::from(dp.cands[i - 1].len);
            let n_i = usize::from(dp.cands[i].len);
            for ci in 0..n_i {
                let (fl_i, fh_i) = dp.cands[i].cands[ci];
                let mut best_cost = f32::INFINITY;
                let mut best_p = 0u8;
                for cp in 0..n_p {
                    if prev_dp[cp] >= best_cost {
                        continue;
                    }
                    let tr = if linked {
                        let (fl_p, fh_p) = dp.cands[i - 1].cands[cp];
                        pair_cost(a_high, b_low, fl_p, fh_p, fl_i, fh_i)
                    } else {
                        0.0
                    };
                    let total = prev_dp[cp] + tr;
                    if total < best_cost {
                        best_cost = total;
                        best_p = cp as u8;
                    }
                }
                cur_dp[ci] = best_cost + dp.cands[i].unary[ci];
                dp.back[i][ci] = best_p;
            }
            prev_dp = cur_dp;
        }
        let mut best = 0usize;
        for c in 1..usize::from(dp.cands[k - 1].len) {
            if prev_dp[c] < prev_dp[best] {
                best = c;
            }
        }
        dp.solved[k - 1] = dp.cands[k - 1].cands[best];
        let mut cur = best;
        for i in (1..k).rev() {
            cur = usize::from(dp.back[i][cur]);
            dp.solved[i - 1] = dp.cands[i - 1].cands[cur];
        }
        return;
    }

    dp.choice.clear();
    dp.choice.resize(k, 0);
    for i in 0..k {
        let mut best = 0;
        for c in 1..usize::from(dp.cands[i].len) {
            if dp.cands[i].unary[c] < dp.cands[i].unary[best] {
                best = c;
            }
        }
        dp.choice[i] = best;
    }
    for pass in 0..4 {
        let mut changed = false;
        for step in 0..k {
            let i = if pass % 2 == 0 { step } else { k - 1 - step };
            let n_i = usize::from(dp.cands[i].len);
            if n_i <= 1 {
                continue;
            }
            let i_spec = dp.ordered[i];
            let cur_c = dp.choice[i];
            let mut best_c = cur_c;
            let (cur_fl, cur_fh) = dp.cands[i].cands[cur_c];
            let mut best_val = dp.cands[i].unary[cur_c];
            let mut bm = dp.below_bits[i];
            while bm != 0 {
                let j = bm.trailing_zeros() as usize;
                bm &= bm - 1;
                let (j_fl, j_fh) = dp.cands[j].cands[dp.choice[j]];
                best_val += pair_cost(dp.ordered[j].high, i_spec.low, j_fl, j_fh, cur_fl, cur_fh);
            }
            let mut am = dp.above_bits[i];
            while am != 0 {
                let m = am.trailing_zeros() as usize;
                am &= am - 1;
                let (m_fl, m_fh) = dp.cands[m].cands[dp.choice[m]];
                best_val += pair_cost(i_spec.high, dp.ordered[m].low, cur_fl, cur_fh, m_fl, m_fh);
            }
            for ci in 0..n_i {
                if ci == cur_c {
                    continue;
                }
                let mut val = dp.cands[i].unary[ci];
                if val >= best_val - 1e-6 {
                    continue;
                }
                let (fl, fh) = dp.cands[i].cands[ci];
                let mut bm = dp.below_bits[i];
                while bm != 0 {
                    let j = bm.trailing_zeros() as usize;
                    bm &= bm - 1;
                    let (j_fl, j_fh) = dp.cands[j].cands[dp.choice[j]];
                    val += pair_cost(dp.ordered[j].high, i_spec.low, j_fl, j_fh, fl, fh);
                }
                if val >= best_val - 1e-6 {
                    continue;
                }
                let mut am = dp.above_bits[i];
                while am != 0 {
                    let m = am.trailing_zeros() as usize;
                    am &= am - 1;
                    let (m_fl, m_fh) = dp.cands[m].cands[dp.choice[m]];
                    val += pair_cost(i_spec.high, dp.ordered[m].low, fl, fh, m_fl, m_fh);
                }
                if val < best_val - 1e-6 {
                    best_val = val;
                    best_c = ci;
                }
            }
            if best_c != cur_c {
                dp.choice[i] = best_c;
                changed = true;
            }
        }
        for i in 0..k {
            let n_i = usize::from(dp.cands[i].len);
            if n_i <= 1 {
                continue;
            }
            let i_spec = dp.ordered[i];
            let mut bm = dp.below_bits[i];
            while bm != 0 {
                let j = bm.trailing_zeros() as usize;
                bm &= bm - 1;
                let n_j = usize::from(dp.cands[j].len);
                if n_j <= 1 {
                    continue;
                }
                let cur_i = dp.choice[i];
                let (cur_i_fl, cur_i_fh) = dp.cands[i].cands[cur_i];
                let j_spec = dp.ordered[j];
                let cur_j = dp.choice[j];
                let (cur_j_fl, cur_j_fh) = dp.cands[j].cands[cur_j];
                let cur_edge_cost = pair_cost(
                    j_spec.high,
                    i_spec.low,
                    cur_j_fl,
                    cur_j_fh,
                    cur_i_fl,
                    cur_i_fh,
                );
                if cur_edge_cost <= 1e-4 {
                    continue;
                }
                let mut cur_bj = dp.cands[j].unary[cur_j];
                let mut pbm = dp.below_bits[j];
                while pbm != 0 {
                    let p = pbm.trailing_zeros() as usize;
                    pbm &= pbm - 1;
                    let (p_fl, p_fh) = dp.cands[p].cands[dp.choice[p]];
                    cur_bj += pair_cost(
                        dp.ordered[p].high,
                        j_spec.low,
                        p_fl,
                        p_fh,
                        cur_j_fl,
                        cur_j_fh,
                    );
                }
                let mut pam = dp.above_bits[j] & !(1u128 << i);
                while pam != 0 {
                    let m = pam.trailing_zeros() as usize;
                    pam &= pam - 1;
                    let (m_fl, m_fh) = dp.cands[m].cands[dp.choice[m]];
                    cur_bj += pair_cost(
                        j_spec.high,
                        dp.ordered[m].low,
                        cur_j_fl,
                        cur_j_fh,
                        m_fl,
                        m_fh,
                    );
                }
                let mut cur_bi = dp.cands[i].unary[cur_i];
                let mut pbm = dp.below_bits[i] & !(1u128 << j);
                while pbm != 0 {
                    let p = pbm.trailing_zeros() as usize;
                    pbm &= pbm - 1;
                    let (p_fl, p_fh) = dp.cands[p].cands[dp.choice[p]];
                    cur_bi += pair_cost(
                        dp.ordered[p].high,
                        i_spec.low,
                        p_fl,
                        p_fh,
                        cur_i_fl,
                        cur_i_fh,
                    );
                }
                let mut pam = dp.above_bits[i];
                while pam != 0 {
                    let m = pam.trailing_zeros() as usize;
                    pam &= pam - 1;
                    let (m_fl, m_fh) = dp.cands[m].cands[dp.choice[m]];
                    cur_bi += pair_cost(
                        i_spec.high,
                        dp.ordered[m].low,
                        cur_i_fl,
                        cur_i_fh,
                        m_fl,
                        m_fh,
                    );
                }
                let mut best_pair = (cur_j, cur_i);
                let mut best_val = cur_bj + cur_bi + cur_edge_cost;
                let min_u_i = dp.cands[i].unary[..n_i]
                    .iter()
                    .copied()
                    .fold(f32::INFINITY, f32::min);
                let mut base_j = [f32::INFINITY; MAX_CANDS];
                let mut min_vj = cur_bj;
                for (cj, bj) in base_j.iter_mut().enumerate().take(n_j) {
                    if cj == cur_j {
                        *bj = cur_bj;
                        continue;
                    }
                    let mut v = dp.cands[j].unary[cj];
                    if v + min_u_i >= best_val - 1e-6 {
                        continue;
                    }
                    let (j_fl, j_fh) = dp.cands[j].cands[cj];
                    let mut pbm = dp.below_bits[j];
                    while pbm != 0 {
                        let p = pbm.trailing_zeros() as usize;
                        pbm &= pbm - 1;
                        let (p_fl, p_fh) = dp.cands[p].cands[dp.choice[p]];
                        v += pair_cost(dp.ordered[p].high, j_spec.low, p_fl, p_fh, j_fl, j_fh);
                    }
                    if v + min_u_i >= best_val - 1e-6 {
                        continue;
                    }
                    let mut pam = dp.above_bits[j] & !(1u128 << i);
                    while pam != 0 {
                        let m = pam.trailing_zeros() as usize;
                        pam &= pam - 1;
                        let (m_fl, m_fh) = dp.cands[m].cands[dp.choice[m]];
                        v += pair_cost(j_spec.high, dp.ordered[m].low, j_fl, j_fh, m_fl, m_fh);
                    }
                    *bj = v;
                    if v < min_vj {
                        min_vj = v;
                    }
                }
                if min_vj + min_u_i >= best_val - 1e-6 {
                    continue;
                }
                let mut base_i = [f32::INFINITY; MAX_CANDS];
                let mut min_vi = cur_bi;
                for (ci, bi_v) in base_i.iter_mut().enumerate().take(n_i) {
                    if ci == cur_i {
                        *bi_v = cur_bi;
                        continue;
                    }
                    let mut v = dp.cands[i].unary[ci];
                    if min_vj + v >= best_val - 1e-6 {
                        continue;
                    }
                    let (i_fl, i_fh) = dp.cands[i].cands[ci];
                    let mut pbm = dp.below_bits[i] & !(1u128 << j);
                    while pbm != 0 {
                        let p = pbm.trailing_zeros() as usize;
                        pbm &= pbm - 1;
                        let (p_fl, p_fh) = dp.cands[p].cands[dp.choice[p]];
                        v += pair_cost(dp.ordered[p].high, i_spec.low, p_fl, p_fh, i_fl, i_fh);
                    }
                    if min_vj + v >= best_val - 1e-6 {
                        continue;
                    }
                    let mut pam = dp.above_bits[i];
                    while pam != 0 {
                        let m = pam.trailing_zeros() as usize;
                        pam &= pam - 1;
                        let (m_fl, m_fh) = dp.cands[m].cands[dp.choice[m]];
                        v += pair_cost(i_spec.high, dp.ordered[m].low, i_fl, i_fh, m_fl, m_fh);
                    }
                    *bi_v = v;
                    if v < min_vi {
                        min_vi = v;
                    }
                }
                if min_vj + min_vi >= best_val - 1e-6 {
                    continue;
                }
                for (cj, &vj) in base_j.iter().enumerate().take(n_j) {
                    if vj + min_vi >= best_val - 1e-6 {
                        continue;
                    }
                    let (j_fl, j_fh) = dp.cands[j].cands[cj];
                    for (ci, &vi) in base_i.iter().enumerate().take(n_i) {
                        if (cj == cur_j && ci == cur_i) || vj + vi >= best_val - 1e-6 {
                            continue;
                        }
                        let (i_fl, i_fh) = dp.cands[i].cands[ci];
                        let val =
                            vj + vi + pair_cost(j_spec.high, i_spec.low, j_fl, j_fh, i_fl, i_fh);
                        if val < best_val - 1e-6 {
                            best_val = val;
                            best_pair = (cj, ci);
                        }
                    }
                }
                if best_pair != (cur_j, cur_i) {
                    dp.choice[j] = best_pair.0;
                    dp.choice[i] = best_pair.1;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    for i in 0..k {
        dp.solved[i] = dp.cands[i].cands[dp.choice[i]];
    }
}

/// Cold fallback for DAGs with more than 128 stems (only reachable in
/// autofit on unusually complex outlines; CFF caps `MAX_STEMS` at 96).
/// O(k³ · m_extra + k² · C) for k stems, C ≤ [`MAX_CANDS`], and m_extra masks
/// beyond 63.
#[cold]
#[inline(never)]
fn solve_dag_wide_cold(
    dp: &mut DpScratch,
    has_masks: bool,
    stem_indices: &[usize],
    extra_masks: &[(usize, [u8; super::outline::MAX_STEMS / 8])],
) {
    let k = dp.ordered.len();
    let coactive = |a_pos: usize, b_pos: usize| -> bool {
        if !has_masks {
            return true;
        }
        let (oa, ob) = (dp.order[a_pos], dp.order[b_pos]);
        if (dp.masks[oa] & dp.masks[ob]) != 0 {
            return true;
        }
        if extra_masks.is_empty() {
            return false;
        }
        let (sa, sb) = (stem_indices[oa], stem_indices[ob]);
        extra_masks.iter().any(|(_, m)| {
            m[sa / 8] & (0x80 >> (sa % 8)) != 0 && m[sb / 8] & (0x80 >> (sb % 8)) != 0
        })
    };
    let mut below: Vec<Vec<usize>> = vec![Vec::new(); k];
    let mut above: Vec<Vec<usize>> = vec![Vec::new(); k];
    for i in 0..k {
        let cur_low = dp.ordered[i].low;
        for j in (0..i).rev() {
            let j_high = dp.ordered[j].high;
            if cur_low <= j_high + 1.0 / 1024.0 || !coactive(j, i) {
                continue;
            }
            let shadowed = below[i]
                .iter()
                .any(|&m| dp.ordered[m].low > j_high + 1.0 / 1024.0 && coactive(j, m));
            if !shadowed {
                below[i].push(j);
                above[j].push(i);
                if !has_masks {
                    break;
                }
            }
        }
    }
    dp.choice.clear();
    dp.choice.resize(k, 0);
    for i in 0..k {
        let mut best = 0;
        for c in 1..usize::from(dp.cands[i].len) {
            if dp.cands[i].unary[c] < dp.cands[i].unary[best] {
                best = c;
            }
        }
        dp.choice[i] = best;
    }
    for pass in 0..4 {
        let mut changed = false;
        for step in 0..k {
            let i = if pass % 2 == 0 { step } else { k - 1 - step };
            let n_i = usize::from(dp.cands[i].len);
            if n_i <= 1 {
                continue;
            }
            let i_spec = dp.ordered[i];
            let mut best_c = dp.choice[i];
            let mut best_val = f32::INFINITY;
            for ci in 0..n_i {
                let (fl, fh) = dp.cands[i].cands[ci];
                let mut val = dp.cands[i].unary[ci];
                for &j in &below[i] {
                    let (j_fl, j_fh) = dp.cands[j].cands[dp.choice[j]];
                    val += pair_cost(dp.ordered[j].high, i_spec.low, j_fl, j_fh, fl, fh);
                }
                for &m in &above[i] {
                    let (m_fl, m_fh) = dp.cands[m].cands[dp.choice[m]];
                    val += pair_cost(i_spec.high, dp.ordered[m].low, fl, fh, m_fl, m_fh);
                }
                if val < best_val - 1e-6 {
                    best_val = val;
                    best_c = ci;
                }
            }
            if best_c != dp.choice[i] {
                dp.choice[i] = best_c;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    for i in 0..k {
        dp.solved[i] = dp.cands[i].cands[dp.choice[i]];
    }
}
