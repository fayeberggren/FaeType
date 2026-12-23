//! The composite modes of W3C Compositing and Blending Level 1: the
//! Porter–Duff operators (§ 9.1) and the separable (§ 10.1) and
//! non-separable (§ 10.2) blend modes, which composite with source-over.
//!
//! Colours are premultiplied, `[r, g, b, a]`, each on 0 to 1, in whichever
//! space the picture composites in. A blend mode unpremultiplies both
//! sides, mixes them with its function B(Cb, Cs) clamped to 0 to 1, and
//! composites the mix with source-over (§ 10): co = cs × (1 − αb) +
//! cb × (1 − αs) + αs × αb × B(Cb, Cs), αo = αs + αb − αs × αb.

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

    /// The pixel operations a pixel it composites counts: 1 of an operator,
    /// 25 instructions, and 2 of a blend mode, 145 to 240. O(1).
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

/// Source `s` composited onto backdrop `d` under a blend `mode`, both
/// premultiplied. O(1).
pub(super) fn composite(mode: Mode, s: [f32; 4], d: [f32; 4]) -> [f32; 4] {
    let (sa, da) = (s[3], d[3]);
    let unpremultiply = |c: [f32; 4]| -> [f32; 3] {
        if c[3] > 0.0 {
            [c[0] / c[3], c[1] / c[3], c[2] / c[3]].map(|v| v.clamp(0.0, 1.0))
        } else {
            [0.0; 3]
        }
    };
    let (cs, cb) = (unpremultiply(s), unpremultiply(d));
    let mixed = blend(mode, cb, cs).map(|v| v.clamp(0.0, 1.0));
    let both = sa * da;
    [
        s[0] * (1.0 - da) + d[0] * (1.0 - sa) + both * mixed[0],
        s[1] * (1.0 - da) + d[1] * (1.0 - sa) + both * mixed[1],
        s[2] * (1.0 - da) + d[2] * (1.0 - sa) + both * mixed[2],
        sa + da - both,
    ]
}

/// The blend function B(Cb, Cs) of a blend mode on unpremultiplied
/// colours. O(1).
fn blend(mode: Mode, cb: [f32; 3], cs: [f32; 3]) -> [f32; 3] {
    let separable = |f: fn(f32, f32) -> f32| std::array::from_fn(|i| f(cb[i], cs[i]));
    match mode {
        Mode::Multiply => separable(multiply),
        Mode::Screen => separable(screen),
        Mode::Overlay => separable(|b, s| hard_light(s, b)),
        Mode::Darken => separable(f32::min),
        Mode::Lighten => separable(f32::max),
        Mode::ColorDodge => separable(color_dodge),
        Mode::ColorBurn => separable(color_burn),
        Mode::HardLight => separable(hard_light),
        Mode::SoftLight => separable(soft_light),
        Mode::Difference => separable(|b, s| (b - s).abs()),
        Mode::Exclusion => separable(|b, s| b + s - 2.0 * b * s),
        Mode::Hue => set_lum(set_sat(cs, sat(cb)), lum(cb)),
        Mode::Saturation => set_lum(set_sat(cb, sat(cs)), lum(cb)),
        Mode::Color => set_lum(cs, lum(cb)),
        Mode::Luminosity => set_lum(cb, lum(cs)),
        // Normal: the source.
        _ => cs,
    }
}

fn multiply(b: f32, s: f32) -> f32 {
    b * s
}

fn screen(b: f32, s: f32) -> f32 {
    b + s - b * s
}

fn hard_light(b: f32, s: f32) -> f32 {
    if s <= 0.5 {
        multiply(b, 2.0 * s)
    } else {
        screen(b, 2.0 * s - 1.0)
    }
}

/// How far from black and white rounding may leave a backdrop that is: 2⁻²⁰.
/// Up to 256 composites of white leave at most 8 × 2⁻²⁴, and 11 with a
/// conversion between the spaces. A wider range would take more of a
/// gradient's darkest colours for black. [`color_dodge`] jumps at the one and
/// [`color_burn`] at the other.
const ROUNDED: f32 = 1.0 / 1_048_576.0;

fn color_dodge(b: f32, s: f32) -> f32 {
    if b <= ROUNDED {
        0.0
    } else {
        // A white source divides by 0, which gives infinity, so 1.
        (b / (1.0 - s)).min(1.0)
    }
}

fn color_burn(b: f32, s: f32) -> f32 {
    if b >= 1.0 - ROUNDED {
        1.0
    } else {
        // A black source divides by 0, which gives infinity, so 0.
        1.0 - ((1.0 - b) / s).min(1.0)
    }
}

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

fn lum(c: [f32; 3]) -> f32 {
    0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2]
}

/// ClipColor, each scaling skipped when rounding has left the extreme
/// component at the luminance, where it would divide 0 by 0; the
/// components are clamped afterwards.
fn clip_color(c: [f32; 3]) -> [f32; 3] {
    let l = lum(c);
    let n = c[0].min(c[1]).min(c[2]);
    let x = c[0].max(c[1]).max(c[2]);
    let mut c = c;
    if n < 0.0 && l > n {
        c = c.map(|v| l + (v - l) * l / (l - n));
    }
    if x > 1.0 && x > l {
        c = c.map(|v| l + (v - l) * (1.0 - l) / (x - l));
    }
    c
}

fn set_lum(c: [f32; 3], l: f32) -> [f32; 3] {
    let d = l - lum(c);
    clip_color(c.map(|v| v + d))
}

fn sat(c: [f32; 3]) -> f32 {
    c[0].max(c[1]).max(c[2]) - c[0].min(c[1]).min(c[2])
}

/// The colour with saturation `s`: its components from their least, 0, to
/// their greatest, `s`. O(1).
fn set_sat(c: [f32; 3], s: f32) -> [f32; 3] {
    let least = c[0].min(c[1]).min(c[2]);
    let range = sat(c);
    c.map(|v| {
        if range > 0.0 {
            (v - least) * s / range
        } else {
            0.0
        }
    })
}
