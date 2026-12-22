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
//!   Private DICT's alignment zones ([`blues`]) or the grid at a whole
//!   pixel width of at least one, and its points follow the stems
//!   `hintmask` makes active where they are drawn.
//! - Any other glyph is analysed ([`autofit`]): segments and edges are
//!   found on the outline and linked into stems, and fitted against the
//!   blue zones and standard stem heights ([`globals`]) of the glyph's
//!   script; strong points move with the edges and weak points
//!   are interpolated.
//!
//! The method follows the published FreeType auto-hinter design (David
//! Turner's pages at <https://freetype.org/autohinting/>, and Turner and
//! Lemberg, "Real-Time Grid Fitting of Typographic Outlines", TUGboat
//! 24:3, 2003); no FreeType code was read. Every fitted edge lands on a
//! whole pixel and moves at most one pixel, so every point does, and an
//! edge already on a whole pixel stays: fitting a hinted glyph's fitted
//! outline again by its fitted hints leaves it in place, while analysing
//! a fitted outline again can find segments where fitting flattened a
//! curve or closed a counter, and move it.

pub mod autofit;
pub mod blues;
pub mod globals;
pub mod hinted;
mod points;
mod scripts;
#[cfg(test)]
mod tests;

pub use globals::{Globals, ScaledStyle, Style};
pub use points::Points;

use super::outline::{Command, Hints, Kind};

/// How a glyph is fitted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Mode {
    /// Unfitted: the outline as designed, positioned at subpixel phases.
    #[default]
    None,
    /// Vertical fitting only; horizontal subpixel positioning is kept.
    Light,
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
/// the others light), and otherwise light below 24 ppem. O(1).
pub fn mode(style: Option<HintStyle>, ppem: f32, device_scale: f32) -> Mode {
    if device_scale >= HIGH_DENSITY {
        return Mode::None;
    }
    match style {
        Some(HintStyle::None) => Mode::None,
        Some(HintStyle::Slight | HintStyle::Medium | HintStyle::Full) => Mode::Light,
        None if ppem < LARGE_PPEM => Mode::Light,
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
}

/// The glyph a fit applies to: how its outline was stored, and for a CFF
/// or CFF2 glyph its stem hints and the index of its Private DICT.
pub struct Glyph<'a> {
    pub kind: Kind,
    pub hints: Option<(&'a mut Hints, usize)>,
}

/// Fits `commands`, an outline in font units of `glyph`, at `scale` pixels
/// per font unit: by the glyph's CFF stem hints when it has horizontal
/// ones, which are then rewritten to their fitted positions, and else by
/// outline analysis against `style`, its script's at that size, which is
/// asked for only then; an outline with a coordinate that is not finite is
/// left alone. Only y coordinates change. Returns its work in
/// units of at most about 210 instructions of the outlines measured:
/// for an analysed outline one for each point and 8 for each segment, and
/// for a hinted one 3 for each point and 5 for each 32 stem edges or fewer
/// a hint mask chooses among. O(p log p) for p points, plus O(m × h) for m
/// hint masks over h ≤ 96 stems.
pub fn fit<'a>(
    commands: &mut [Command],
    glyph: Glyph,
    globals: &Globals,
    scale: f32,
    style: impl FnOnce() -> &'a ScaledStyle,
    scratch: &mut Scratch,
) -> u64 {
    scratch.stems.clear();
    if !(scale.is_finite() && scale > 0.0) {
        return 0;
    }
    scratch.points.load(commands);
    // A value is finite when its magnitude's bits lie below infinity's.
    let finite = |values: &[f32]| {
        let most = values.iter().fold(0, |most: u32, value| {
            most.max(value.to_bits() & 0x7fff_ffff)
        });
        most < f32::INFINITY.to_bits()
    };
    let points = scratch.points.len() as u64;
    if points == 0 || !finite(&scratch.points.x) || !finite(&scratch.points.y) {
        return points;
    }
    let hinted = match glyph.hints {
        Some((hints, font)) if matches!(glyph.kind, Kind::Cff | Kind::Cff2) => hinted::fit(
            &mut scratch.points,
            hints,
            globals.blues(font),
            scale,
            &mut scratch.hinted,
            &mut scratch.stems,
        ),
        _ => None,
    };
    let work = match hinted {
        Some(masked) => 3 * points + 5 * masked,
        None => {
            let segments = autofit::fit(
                &mut scratch.points,
                globals.units_per_em(),
                style(),
                scale,
                &mut scratch.autofit,
                &mut scratch.stems,
            );
            points + 8 * segments
        }
    };
    scratch.points.store(commands);
    work
}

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
/// `original`. O(1).
fn within_a_pixel(target: f32, original: f32) -> f32 {
    target.clamp((original - 1.0).ceil(), (original + 1.0).floor())
}

/// The fitted width in pixels of a stem `width` pixels wide: the standard
/// width `standard` when it is within a quarter of it and half a pixel,
/// rounded, and at least one pixel. O(1).
fn stem_width(width: f32, standard: Option<f32>) -> f32 {
    let width = match standard {
        Some(standard) if (width - standard).abs() <= (standard / 4.0).min(0.5) => standard,
        _ => width,
    };
    round(width).max(1.0)
}

/// The fitted edges `(low, high)` in pixels of a stem from `low` to
/// `high`, `width` its fitted width: the lower edge on the whole pixel
/// nearest it, or the other neighbour, and the width, or one pixel more
/// or less, whichever first keeps both edges within one pixel of where
/// they were. O(1).
fn place_stem(low: f32, high: f32, width: f32) -> (f32, f32) {
    let floor = low.floor();
    let anchors = if low - floor < 0.5 {
        [floor, floor + 1.0]
    } else {
        [floor + 1.0, floor]
    };
    for w in [width, width - 1.0, width + 1.0] {
        if w < 1.0 {
            continue;
        }
        for anchor in anchors {
            if (anchor - low).abs() <= 1.0 && (anchor + w - high).abs() <= 1.0 {
                return (anchor, anchor + w);
            }
        }
    }
    let anchor = round(low);
    (anchor, within_a_pixel(anchor + width, high))
}

/// The edge `free` pixels of a stem whose other edge, at `fixed` before
/// fitting, is fitted at `anchor`, `width` its fitted width, `up` when
/// the free edge is the upper one: `width`, or up to two pixels less or
/// more, at least one, from the anchor, the first within one pixel of
/// where it was; `None` when none is, as when the anchor moved toward the
/// free edge by more than the stem's width. O(1).
fn place_from(anchor: f32, free: f32, width: f32, up: bool) -> Option<f32> {
    let sign = if up { 1.0 } else { -1.0 };
    [width, width - 1.0, width + 1.0, width - 2.0, width + 2.0]
        .into_iter()
        .filter(|&w| w >= 1.0)
        .map(|w| anchor + sign * w)
        .find(|&edge| (edge - free).abs() <= 1.0)
}
