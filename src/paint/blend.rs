//! The composite modes of W3C Compositing and Blending Level 1: the
//! Porter–Duff operators (§ 9.1) and the separable (§ 10.1) and
//! non-separable (§ 10.2) blend modes, which composite with source-over.
//!
//! Colours are premultiplied, `[r, g, b, a]`, each on 0 to 1, in whichever
//! space the picture composites in. A blend mode unpremultiplies both
//! sides, mixes them with its function B(Cb, Cs) clamped to 0 to 1, and
//! composites the mix with source-over (§ 10): co = cs × (1 − αb) +
//! cb × (1 − αs) + αs × αb × B(Cb, Cs), αo = αs + αb − αs × αb.

use super::fraction;
use super::pixels::{Block, LANES, lanes};

/// How a group's source composites onto its backdrop.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Mode {
    Clear,
    /// "Copy".
    Source,
    Destination,
    SourceOver,
    DestinationOver,
    SourceIn,
    DestinationIn,
    SourceOut,
    DestinationOut,
    SourceAtop,
    DestinationAtop,
    Xor,
    /// "Lighter", clamped to 1.
    Plus,
    Multiply,
    Screen,
    Overlay,
    Darken,
    Lighten,
    ColorDodge,
    ColorBurn,
    HardLight,
    SoftLight,
    Difference,
    Exclusion,
    Hue,
    Saturation,
    Color,
    Luminosity,
}

impl Mode {
    /// Every mode, Porter–Duff operators first.
    pub const ALL: [Mode; 28] = [
        Mode::Clear,
        Mode::Source,
        Mode::Destination,
        Mode::SourceOver,
        Mode::DestinationOver,
        Mode::SourceIn,
        Mode::DestinationIn,
        Mode::SourceOut,
        Mode::DestinationOut,
        Mode::SourceAtop,
        Mode::DestinationAtop,
        Mode::Xor,
        Mode::Plus,
        Mode::Multiply,
        Mode::Screen,
        Mode::Overlay,
        Mode::Darken,
        Mode::Lighten,
        Mode::ColorDodge,
        Mode::ColorBurn,
        Mode::HardLight,
        Mode::SoftLight,
        Mode::Difference,
        Mode::Exclusion,
        Mode::Hue,
        Mode::Saturation,
        Mode::Color,
        Mode::Luminosity,
    ];

    /// Whether a transparent source leaves the backdrop as it is, so the
    /// mode needs to run only where the source has content: false for
    /// clear, copy, source-in, destination-in, source-out, and
    /// destination-atop, which clear the backdrop there.
    pub fn keeps_backdrop(self) -> bool {
        self.fractions()
            .is_none_or(|fractions| fractions.b[0] == 1.0)
    }

    /// The pixel operations a pixel it composites counts: 1 of an operator, 2 to
    /// 15 instructions, and 2 of a blend mode, 19 to 48. O(1).
    pub(super) fn work(self) -> u64 {
        if self.fractions().is_some() { 1 } else { 2 }
    }

    /// The Porter–Duff fractions of an operator, `None` for a blend mode.
    /// O(1).
    pub(super) fn fractions(self) -> Option<Fractions> {
        let (a, b) = match self {
            Mode::Clear => ([0.0, 0.0], [0.0, 0.0]),
            Mode::Source => ([1.0, 0.0], [0.0, 0.0]),
            Mode::Destination => ([0.0, 0.0], [1.0, 0.0]),
            Mode::SourceOver => ([1.0, 0.0], [1.0, -1.0]),
            Mode::DestinationOver => ([1.0, -1.0], [1.0, 0.0]),
            Mode::SourceIn => ([0.0, 1.0], [0.0, 0.0]),
            Mode::DestinationIn => ([0.0, 0.0], [0.0, 1.0]),
            Mode::SourceOut => ([1.0, -1.0], [0.0, 0.0]),
            Mode::DestinationOut => ([0.0, 0.0], [1.0, -1.0]),
            Mode::SourceAtop => ([0.0, 1.0], [1.0, -1.0]),
            Mode::DestinationAtop => ([1.0, -1.0], [0.0, 1.0]),
            Mode::Xor => ([1.0, -1.0], [1.0, -1.0]),
            Mode::Plus => ([1.0, 0.0], [1.0, 0.0]),
            _ => return None,
        };
        let most = if self == Mode::Plus {
            1.0
        } else {
            f32::INFINITY
        };
        Some(Fractions { a, b, most })
    }
}

/// What a Porter–Duff operator takes of its source, Fa = `a[0]` + `a[1]`
/// αb, and of its backdrop, Fb = `b[0]` + `b[1]` αs, and the most a
/// component of its result is.
#[derive(Clone, Copy, Debug)]
pub(super) struct Fractions {
    a: [f32; 2],
    b: [f32; 2],
    most: f32,
}

impl Fractions {
    /// Source `s` composited onto backdrop `d`: co = αs × Fa × Cs + αb × Fb
    /// × Cb, with premultiplied cs and cb. O(1).
    #[inline(always)]
    pub fn composite(&self, s: [f32; 4], d: [f32; 4]) -> [f32; 4] {
        let fa = self.a[0] + self.a[1] * d[3];
        let fb = self.b[0] + self.b[1] * s[3];
        let c = |k: usize| {
            let c = s[k] * fa + d[k] * fb;
            if c < self.most { c } else { self.most }
        };
        [c(0), c(1), c(2), c(3)]
    }
}

/// The pixels `s` composited onto the backdrop `d` under a blend `mode`, both
/// premultiplied. O(1).
#[inline(always)]
pub(super) fn composite(mode: Mode, s: &Block, d: &Block) -> Block {
    let ([.., source], [.., backdrop]) = (&s.0, &d.0);
    let mixed = mix(mode, straight(d), straight(s));
    let both = lanes(|i| source[i] * backdrop[i]);
    let [r, g, b] = each(|k, i| {
        let (s, d) = (
            s.0[k][i] * (1.0 - backdrop[i]),
            d.0[k][i] * (1.0 - source[i]),
        );
        s + d + both[i] * fraction(mixed[k][i])
    });
    let alpha = lanes(|i| source[i] + backdrop[i] - both[i]);
    Block([r, g, b, alpha])
}

/// One number of each of eight pixels.
type Eight = [f32; LANES];

/// The blend function B(Cb, Cs) of `mode` on unpremultiplied colours. Only
/// functions stand here, as compilers leave closures that large out of the
/// kernels' code. O(1).
#[inline(always)]
fn mix(mode: Mode, b: [Eight; 3], s: [Eight; 3]) -> [Eight; 3] {
    match mode {
        Mode::Multiply => separable(b, s, multiply),
        Mode::Screen => separable(b, s, screen),
        Mode::Overlay => separable(s, b, hard_light),
        Mode::Darken => separable(b, s, f32::min),
        Mode::Lighten => separable(b, s, f32::max),
        Mode::ColorDodge => separable(b, s, color_dodge),
        Mode::ColorBurn => separable(b, s, color_burn),
        Mode::HardLight => separable(b, s, hard_light),
        Mode::SoftLight => separable(b, s, soft_light),
        Mode::Difference => separable(b, s, difference),
        Mode::Exclusion => separable(b, s, exclusion),
        Mode::Hue => set_lum(set_sat(s, sat(&b)), lum(&b)),
        Mode::Saturation => set_lum(set_sat(b, sat(&s)), lum(&b)),
        Mode::Color => set_lum(s, lum(&b)),
        Mode::Luminosity => set_lum(b, lum(&s)),
        // Normal: the source.
        _ => s,
    }
}

/// The unpremultiplied colours of `block`, black where it is transparent.
/// O(1).
#[inline(always)]
fn straight(block: &Block) -> [Eight; 3] {
    let (color, alpha) = (&block.0, &block.0[3]);
    each(|k, i| {
        let straight = fraction(color[k][i] / alpha[i]);
        if alpha[i] > 0.0 { straight } else { 0.0 }
    })
}

/// What `f` gives of each component of each pixel. Written out, as compilers
/// call a closure that is used three times. O(1).
#[inline(always)]
fn each(f: impl Fn(usize, usize) -> f32) -> [Eight; 3] {
    [lanes(|i| f(0, i)), lanes(|i| f(1, i)), lanes(|i| f(2, i))]
}

/// The blend function `f` on each component. O(1).
#[inline(always)]
fn separable(b: [Eight; 3], s: [Eight; 3], f: impl Fn(f32, f32) -> f32) -> [Eight; 3] {
    each(|k, i| f(b[k][i], s[k][i]))
}

#[inline(always)]
fn multiply(b: f32, s: f32) -> f32 {
    b * s
}

#[inline(always)]
fn screen(b: f32, s: f32) -> f32 {
    b + s - b * s
}

#[inline(always)]
fn hard_light(b: f32, s: f32) -> f32 {
    if s <= 0.5 {
        multiply(b, 2.0 * s)
    } else {
        screen(b, 2.0 * s - 1.0)
    }
}

#[inline(always)]
fn difference(b: f32, s: f32) -> f32 {
    (b - s).abs()
}

#[inline(always)]
fn exclusion(b: f32, s: f32) -> f32 {
    b + s - 2.0 * b * s
}

/// How far from black and white rounding may leave a backdrop that is: 2⁻²⁰.
/// Up to 256 composites of white leave at most 8 × 2⁻²⁴, and 11 with a
/// conversion between the spaces. A wider range would take more of a
/// gradient's darkest colours for black. [`color_dodge`] jumps at the one and
/// [`color_burn`] at the other.
const ROUNDED: f32 = 1.0 / 1_048_576.0;

#[inline(always)]
fn color_dodge(b: f32, s: f32) -> f32 {
    if b <= ROUNDED {
        0.0
    } else {
        // A white source divides by 0, which gives infinity, so 1.
        (b / (1.0 - s)).min(1.0)
    }
}

#[inline(always)]
fn color_burn(b: f32, s: f32) -> f32 {
    if b >= 1.0 - ROUNDED {
        1.0
    } else {
        // A black source divides by 0, which gives infinity, so 0.
        1.0 - ((1.0 - b) / s).min(1.0)
    }
}

#[inline(always)]
fn soft_light(b: f32, s: f32) -> f32 {
    if s <= 0.5 {
        b - (1.0 - 2.0 * s) * b * (1.0 - b)
    } else {
        let d = if b <= 0.25 {
            ((16.0 * b - 12.0) * b + 4.0) * b
        } else {
            b.sqrt()
        };
        b + (2.0 * s - 1.0) * (d - b)
    }
}

#[inline(always)]
fn lum(c: &[Eight; 3]) -> Eight {
    lanes(|i| 0.3 * c[0][i] + 0.59 * c[1][i] + 0.11 * c[2][i])
}

#[inline(always)]
fn least(c: &[Eight; 3]) -> Eight {
    lanes(|i| c[0][i].min(c[1][i]).min(c[2][i]))
}

#[inline(always)]
fn greatest(c: &[Eight; 3]) -> Eight {
    lanes(|i| c[0][i].max(c[1][i]).max(c[2][i]))
}

#[inline(always)]
fn sat(c: &[Eight; 3]) -> Eight {
    let (least, greatest) = (least(c), greatest(c));
    lanes(|i| greatest[i] - least[i])
}

/// ClipColor, each scaling skipped when rounding has left the extreme
/// component at the luminance, where it would divide 0 by 0; the
/// components are clamped afterwards.
#[inline(always)]
fn clip_color(c: [Eight; 3]) -> [Eight; 3] {
    let (l, n, x) = (lum(&c), least(&c), greatest(&c));
    each(|k, i| {
        let (v, l, n, x) = (c[k][i], l[i], n[i], x[i]);
        let raised = l + (v - l) * l / (l - n);
        let v = if (n < 0.0) & (l > n) { raised } else { v };
        let lowered = l + (v - l) * (1.0 - l) / (x - l);
        if (x > 1.0) & (x > l) { lowered } else { v }
    })
}

#[inline(always)]
fn set_lum(c: [Eight; 3], l: Eight) -> [Eight; 3] {
    let of = lum(&c);
    clip_color(each(|k, i| c[k][i] + (l[i] - of[i])))
}

/// The colour with saturation `s`: its components from their least, 0, to
/// their greatest, `s`. O(1).
#[inline(always)]
fn set_sat(c: [Eight; 3], s: Eight) -> [Eight; 3] {
    let (least, range) = (least(&c), sat(&c));
    each(|k, i| {
        let scaled = (c[k][i] - least[i]) * s[i] / range[i];
        if range[i] > 0.0 { scaled } else { 0.0 }
    })
}
