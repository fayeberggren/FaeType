//! Paints prepared for one fill: each maps a device pixel's centre to a
//! premultiplied colour in the picture's space.
//!
//! A colour line follows the OpenType COLR chapter's "Color lines": its
//! stops are taken in offset order, a stable sort keeping the order given
//! for equal offsets, so the first of several stops at one offset colours
//! the line below it and the last at and above it; with no stops it is
//! transparent, with one it is that stop's colour everywhere, and
//! repeated or reflected with every stop at one offset it is ill-formed and
//! draws nothing. Outside its stops' interval it pads, repeats, or
//! reflects. Interpolation follows the CPAL chapter's "Interpolation of
//! colors": premultiplied, in linear light or in sRGB-encoded values, or
//! unpremultiplied in sRGB-encoded values, as SVG renderers do.
//!
//! A linear gradient is COLRv1's three-point form: t is the projection onto
//! p₀p₃, where p₃ − p₀ is p₁ − p₀ less its component along p₂ − p₀; it is
//! ill-formed when p₁ or p₂ is p₀ or when p₀p₁ and p₀p₂ are parallel. A
//! radial gradient draws the WHATWG canvas two-circle gradient as the COLR
//! chapter's "Radial gradients" adapts it: the colour at a point is that of
//! the largest ω with r(ω) ≥ 0 whose circle passes through it. The
//! algorithm's steps take r(ω) > 0, but its notes paint a cone on the side
//! of its tip where r(ω) ≥ 0, and SVG maps the 0% stop to the focal
//! circle, a point for `fr = 0`: the tip, a circle of radius 0, is painted
//! with its colour. Where one circle touches the other from inside, every
//! circle past the tip passes through it, so no largest ω exists and the
//! tip stays unpainted. Circles alike, or radii both 0 or equal and
//! negative, draw nothing. A sweep gradient's offset 0 lies at its start
//! angle and 1 at its end angle, in counter-clockwise degrees in paint
//! space, sampled over [0°, 360°); repeated or reflected with equal angles,
//! it draws nothing.

use std::sync::{Arc, OnceLock};

use super::{Affine, Color, Image, Paint, Space, fraction, invert};
use crate::image::color::{srgb_decode, srgb_encode};

/// How a colour line extends past its stops.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Extend {
    Pad,
    Repeat,
    Reflect,
}

/// How a colour line interpolates between stops.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Interpolation {
    /// Premultiplied, in linear light: COLR's rule.
    LinearPremultiplied,
    /// Premultiplied, in sRGB-encoded values: SVG-in-OpenType's under
    /// `color-interpolation: sRGB`.
    SrgbPremultiplied,
    /// Unpremultiplied, in sRGB-encoded values, premultiplied afterwards:
    /// SVG's, as Chromium and resvg interpolate.
    SrgbStraight,
}

/// A stop: an offset on the colour line and a straight sRGB-encoded
/// colour.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stop {
    pub offset: f32,
    pub color: Color,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ColorLine {
    pub stops: Vec<Stop>,
    pub extend: Extend,
    pub interpolation: Interpolation,
}

/// COLRv1's three-point linear gradient, in paint space; SVG's two-point
/// form is [`Linear::two_point`].
#[derive(Clone, Debug, PartialEq)]
pub struct Linear {
    pub p0: [f64; 2],
    pub p1: [f64; 2],
    pub p2: [f64; 2],
    pub line: ColorLine,
    /// Paint space to device pixels.
    pub transform: Affine,
}

impl Linear {
    /// The gradient from `p0` to `p1` whose colours run perpendicular to
    /// p₀p₁: p₂ is p₀ plus p₁ − p₀ turned a quarter.
    pub fn two_point(p0: [f64; 2], p1: [f64; 2], line: ColorLine, transform: Affine) -> Linear {
        let p2 = [p0[0] - (p1[1] - p0[1]), p0[1] + (p1[0] - p0[0])];
        Linear {
            p0,
            p1,
            p2,
            line,
            transform,
        }
    }
}

/// A two-circle radial gradient, in paint space.
#[derive(Clone, Debug, PartialEq)]
pub struct Radial {
    pub c0: [f64; 2],
    pub r0: f64,
    pub c1: [f64; 2],
    pub r1: f64,
    pub line: ColorLine,
    pub transform: Affine,
}

/// A sweep gradient around `center`, angles in counter-clockwise degrees
/// from paint space's positive x axis.
#[derive(Clone, Debug, PartialEq)]
pub struct Sweep {
    pub center: [f64; 2],
    pub start: f64,
    pub end: f64,
    pub line: ColorLine,
    pub transform: Affine,
}

/// An image sampled with bilinear filtering; the fill's shape bounds it.
#[derive(Clone, Debug, PartialEq)]
pub struct ImagePaint {
    pub image: Arc<Image>,
    /// Image pixels, (0, 0) at the corner of the first texel, to device
    /// pixels.
    pub transform: Affine,
    /// Past its edges: its edge texels extended (`Pad`), or the image
    /// tiled (`Repeat`) or mirrored (`Reflect`), as an SVG pattern's tile
    /// repeats.
    pub extend: Extend,
}

/// The decoding of every sRGB-encoded byte to linear light. O(256) once.
pub(super) fn decode_table() -> &'static [f32; 256] {
    static TABLE: OnceLock<[f32; 256]> = OnceLock::new();
    TABLE.get_or_init(|| std::array::from_fn(|i| srgb_decode(i as f64 / 255.0) as f32))
}

/// A straight sRGB-encoded colour as premultiplied in `space`, NaN
/// components as 0. O(1).
pub fn premultiply(color: Color, space: Space) -> [f32; 4] {
    let a = fraction(color[3]);
    let c = |v: f32| {
        let v = fraction(v);
        match space {
            Space::Linear => srgb_decode(f64::from(v)) as f32 * a,
            Space::Srgb => v * a,
        }
    };
    [c(color[0]), c(color[1]), c(color[2]), a]
}

/// A colour line prepared for lookups: stops sorted, colours in the
/// interpolation's form.
#[derive(Clone, Debug)]
pub(super) struct Ramp {
    offsets: Vec<f64>,
    colors: Vec<[f32; 4]>,
    extend: Extend,
    interpolation: Interpolation,
    space: Space,
}

impl Ramp {
    /// `None` when the line draws nothing: no stops, or repeated or
    /// reflected with every stop at one offset. O(s log s) for s stops.
    fn new(line: &ColorLine, space: Space) -> Option<Ramp> {
        let mut stops: Vec<Stop> = line
            .stops
            .iter()
            .copied()
            .filter(|stop| stop.offset.is_finite())
            .collect();
        stops.sort_by(|a, b| a.offset.total_cmp(&b.offset));
        let (first, last) = (stops.first()?, stops.last()?);
        if stops.len() > 1 && first.offset == last.offset && line.extend != Extend::Pad {
            return None;
        }
        let colors = stops
            .iter()
            .map(|stop| {
                let c = stop.color.map(fraction);
                match line.interpolation {
                    Interpolation::LinearPremultiplied => premultiply(c, Space::Linear),
                    Interpolation::SrgbPremultiplied => premultiply(c, Space::Srgb),
                    Interpolation::SrgbStraight => c,
                }
            })
            .collect();
        Some(Ramp {
            offsets: stops.iter().map(|stop| f64::from(stop.offset)).collect(),
            colors,
            extend: line.extend,
            interpolation: line.interpolation,
            space,
        })
    }

    /// The premultiplied colour in the picture's space at `t`, NaN
    /// counting as below the line. O(log s).
    fn at(&self, t: f64) -> [f32; 4] {
        let n = self.offsets.len();
        let (min, max) = (self.offsets[0], self.offsets[n - 1]);
        let t = if n == 1 || (min <= t && t <= max) {
            t
        } else {
            match self.extend {
                Extend::Pad => {
                    let index = if t > max { n - 1 } else { 0 };
                    return self.convert(self.colors[index]);
                }
                // Above the interval each repetition takes (min, max], below
                // it [min, max).
                Extend::Repeat => {
                    let f = (t - min) / (max - min);
                    let r = if t > max {
                        f - f.ceil() + 1.0
                    } else {
                        f - f.floor()
                    };
                    min + r * (max - min)
                }
                Extend::Reflect => {
                    let f = ((t - min) / (max - min)).rem_euclid(2.0);
                    min + if f <= 1.0 { f } else { 2.0 - f } * (max - min)
                }
            }
        };
        // The last stop at or below t, and the next.
        let i = self.offsets.partition_point(|&offset| offset <= t);
        let color = if i == 0 {
            self.colors[0]
        } else if i == n {
            self.colors[n - 1]
        } else {
            let (a, b) = (self.offsets[i - 1], self.offsets[i]);
            let f = ((t - a) / (b - a)) as f32;
            let (ca, cb) = (self.colors[i - 1], self.colors[i]);
            std::array::from_fn(|k| ca[k] + (cb[k] - ca[k]) * f)
        };
        self.convert(color)
    }

    /// A colour in the interpolation's form as premultiplied in the
    /// picture's space. O(1).
    fn convert(&self, c: [f32; 4]) -> [f32; 4] {
        match (self.interpolation, self.space) {
            (Interpolation::LinearPremultiplied, Space::Linear)
            | (Interpolation::SrgbPremultiplied, Space::Srgb) => c,
            (Interpolation::SrgbStraight, space) => premultiply(c, space),
            (Interpolation::LinearPremultiplied, Space::Srgb) => {
                premultiply(unpremultiply(c, srgb_encode), Space::Srgb)
            }
            (Interpolation::SrgbPremultiplied, Space::Linear) => {
                premultiply(unpremultiply(c, |v| v), Space::Linear)
            }
        }
    }
}

/// A premultiplied colour unpremultiplied, each component then mapped by
/// `f`. O(1).
fn unpremultiply(c: [f32; 4], f: fn(f64) -> f64) -> Color {
    if c[3] <= 0.0 {
        return [0.0; 4];
    }
    let u = |v: f32| f(f64::from((v / c[3]).clamp(0.0, 1.0))) as f32;
    [u(c[0]), u(c[1]), u(c[2]), c[3]]
}

/// A paint prepared for one fill.
#[derive(Clone, Debug)]
pub(super) enum Shader {
    Solid([f32; 4]),
    /// t = a x + b y + c in device pixels.
    Linear {
        t: [f64; 3],
        ramp: Ramp,
    },
    Radial {
        inverse: Affine,
        c0: [f64; 2],
        r0: f64,
        cd: [f64; 2],
        dr: f64,
        a: f64,
        ramp: Ramp,
    },
    Sweep {
        inverse: Affine,
        center: [f64; 2],
        start: f64,
        end: f64,
        ramp: Ramp,
    },
    Image {
        inverse: Affine,
        image: Arc<Image>,
        space: Space,
        extend: Extend,
    },
}

impl Shader {
    /// `paint` prepared for `space`; `None` when it draws nothing: an
    /// ill-formed colour line or gradient, or a transform that collapses
    /// paint space. O(s log s) for s stops.
    pub(super) fn new(paint: &Paint, space: Space) -> Option<Shader> {
        Some(match paint {
            Paint::Solid(color) => Shader::Solid(premultiply(*color, space)),
            Paint::Linear(g) => {
                let ramp = Ramp::new(&g.line, space)?;
                let inverse = invert(&g.transform)?;
                let v = [g.p1[0] - g.p0[0], g.p1[1] - g.p0[1]];
                let w = [g.p2[0] - g.p0[0], g.p2[1] - g.p0[1]];
                let (vv, ww) = (v[0] * v[0] + v[1] * v[1], w[0] * w[0] + w[1] * w[1]);
                let cross = v[0] * w[1] - v[1] * w[0];
                // Parallel within a sine of 10⁻⁶, or a point on p₀.
                if vv == 0.0 || ww == 0.0 || cross * cross <= 1e-12 * vv * ww {
                    return None;
                }
                // d: v less its projection on w; t = (p − p₀)·d / d·d.
                let k = (v[0] * w[0] + v[1] * w[1]) / ww;
                let d = [v[0] - k * w[0], v[1] - k * w[1]];
                let dd = d[0] * d[0] + d[1] * d[1];
                let (u0, u1) = (d[0] / dd, d[1] / dd);
                // p = inverse × (x, y): t is affine in x and y.
                let [ia, ib, ic, id, ie, if_] = inverse;
                Shader::Linear {
                    t: [
                        ia * u0 + ib * u1,
                        ic * u0 + id * u1,
                        (ie - g.p0[0]) * u0 + (if_ - g.p0[1]) * u1,
                    ],
                    ramp,
                }
            }
            Paint::Radial(g) => {
                // r(ω) is then never positive, or both circles are one.
                if g.r0 == g.r1 && (g.c0 == g.c1 || g.r0 <= 0.0) {
                    return None;
                }
                let ramp = Ramp::new(&g.line, space)?;
                let cd = [g.c1[0] - g.c0[0], g.c1[1] - g.c0[1]];
                let dr = g.r1 - g.r0;
                let a = cd[0] * cd[0] + cd[1] * cd[1] - dr * dr;
                // One circle touching the other from inside: the equation
                // is linear.
                let scale = cd[0] * cd[0] + cd[1] * cd[1] + dr * dr;
                Shader::Radial {
                    inverse: invert(&g.transform)?,
                    c0: g.c0,
                    r0: g.r0,
                    cd,
                    dr,
                    a: if a.abs() <= 1e-12 * scale { 0.0 } else { a },
                    ramp,
                }
            }
            Paint::Sweep(g) => {
                let ramp = Ramp::new(&g.line, space)?;
                if g.start == g.end && ramp.extend != Extend::Pad {
                    return None;
                }
                Shader::Sweep {
                    inverse: invert(&g.transform)?,
                    center: g.center,
                    start: g.start,
                    end: g.end,
                    ramp,
                }
            }
            Paint::Image(p) => Shader::Image {
                inverse: invert(&p.transform)?,
                image: p.image.clone(),
                space,
                extend: p.extend,
            },
        })
    }

    /// The premultiplied colour at device point (`x`, `y`). O(log s) for
    /// s stops.
    pub(super) fn at(&self, x: f64, y: f64) -> [f32; 4] {
        match self {
            Shader::Solid(c) => *c,
            Shader::Linear { t, ramp } => ramp.at(t[0] * x + t[1] * y + t[2]),
            Shader::Radial {
                inverse,
                c0,
                r0,
                cd,
                dr,
                a,
                ramp,
            } => {
                let p = super::apply(inverse, [x, y]);
                let pd = [p[0] - c0[0], p[1] - c0[1]];
                // |pd − ω cd| = r₀ + ω dr: a ω² − 2 b ω + c = 0.
                let b = pd[0] * cd[0] + pd[1] * cd[1] + r0 * dr;
                let c = pd[0] * pd[0] + pd[1] * pd[1] - r0 * r0;
                let radius = |w: f64| r0 + w * dr;
                let omega = if *a == 0.0 {
                    if b == 0.0 {
                        None
                    } else {
                        Some(c / (2.0 * b)).filter(|&w| radius(w) >= 0.0)
                    }
                } else {
                    let discriminant = b * b - a * c;
                    if discriminant < 0.0 {
                        None
                    } else {
                        let root = discriminant.sqrt();
                        let (w1, w2) = ((b + root) / a, (b - root) / a);
                        let (high, low) = if w1 >= w2 { (w1, w2) } else { (w2, w1) };
                        [high, low].into_iter().find(|&w| radius(w) >= 0.0)
                    }
                };
                match omega {
                    Some(w) => ramp.at(w),
                    None => [0.0; 4],
                }
            }
            Shader::Sweep {
                inverse,
                center,
                start,
                end,
                ramp,
            } => {
                let p = super::apply(inverse, [x, y]);
                let mut angle = (p[1] - center[1]).atan2(p[0] - center[0]).to_degrees();
                if angle < 0.0 {
                    angle += 360.0;
                }
                if angle >= 360.0 {
                    angle -= 360.0;
                }
                let t = if start == end {
                    // Coincident angles pad: the first colour before them,
                    // the last from them on.
                    if angle < *start {
                        f64::NEG_INFINITY
                    } else {
                        f64::INFINITY
                    }
                } else {
                    (angle - start) / (end - start)
                };
                ramp.at(t)
            }
            Shader::Image {
                inverse,
                image,
                space,
                extend,
            } => {
                let p = super::apply(inverse, [x, y]);
                sample(image, p[0] - 0.5, p[1] - 0.5, *space, *extend)
            }
        }
    }
}

/// Texel index `i` of a side of `n` texels under `extend`. O(1).
fn wrap(i: i64, n: i64, extend: Extend) -> usize {
    (match extend {
        Extend::Pad => i.clamp(0, n - 1),
        Extend::Repeat => i.rem_euclid(n),
        Extend::Reflect => {
            let i = i.rem_euclid(2 * n);
            if i < n { i } else { 2 * n - 1 - i }
        }
    }) as usize
}

/// The bilinear sample of `image` at texel coordinates (`u`, `v`), texel
/// centres on whole numbers, extended past its edges by `extend`, each
/// texel premultiplied in `space` before filtering. O(1).
fn sample(image: &Image, u: f64, v: f64, space: Space, extend: Extend) -> [f32; 4] {
    let (width, height) = (image.width as i64, image.height as i64);
    if width == 0 || height == 0 || !u.is_finite() || !v.is_finite() {
        return [0.0; 4];
    }
    let (u, v) = match extend {
        Extend::Pad => (u.clamp(-1.0, width as f64), v.clamp(-1.0, height as f64)),
        // Whole periods moved, so the texel indices stay small.
        Extend::Repeat | Extend::Reflect => {
            let (pw, ph) = (2.0 * width as f64, 2.0 * height as f64);
            (u.rem_euclid(pw), v.rem_euclid(ph))
        }
    };
    let (x0, y0) = (u.floor(), v.floor());
    let (fx, fy) = ((u - x0) as f32, (v - y0) as f32);
    let decode = decode_table();
    let texel = |x: i64, y: i64| -> [f32; 4] {
        let x = wrap(x, width, extend);
        let y = wrap(y, height, extend);
        let at = 4 * (y * image.width as usize + x);
        let p = &image.pixels[at..at + 4];
        let a = f32::from(p[3]) / 255.0;
        let c = |byte: u8| match space {
            Space::Linear => decode[usize::from(byte)] * a,
            Space::Srgb => f32::from(byte) / 255.0 * a,
        };
        [c(p[0]), c(p[1]), c(p[2]), a]
    };
    let (x0, y0) = (x0 as i64, y0 as i64);
    let (t00, t10, t01, t11) = (
        texel(x0, y0),
        texel(x0 + 1, y0),
        texel(x0, y0 + 1),
        texel(x0 + 1, y0 + 1),
    );
    std::array::from_fn(|k| {
        let top = t00[k] + (t10[k] - t00[k]) * fx;
        let bottom = t01[k] + (t11[k] - t01[k]) * fx;
        top + (bottom - top) * fy
    })
}
