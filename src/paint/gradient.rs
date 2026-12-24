//! Paints prepared for one fill: each maps a device pixel's centre to a
//! premultiplied colour in the picture's space, eight pixels at a time
//! where one piece of a colour line, between two stops, holds them all.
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

use std::array::from_fn;
use std::sync::Arc;

use super::pixels::{Block, Cover, LANES, lanes};
use super::texture::Texture;
use super::{Affine, Color, Image, Paint, Pixel, Space, fraction, invert};
use crate::image::color::{decode, encode};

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

/// A straight sRGB-encoded colour as premultiplied in `space`, NaN
/// components as 0. O(1).
#[inline(always)]
pub fn premultiply(color: Color, space: Space) -> [f32; 4] {
    let a = fraction(color[3]);
    let c = |v: f32| {
        let v = fraction(v);
        match space {
            Space::Linear => decode(v) * a,
            Space::Srgb => v * a,
        }
    };
    [c(color[0]), c(color[1]), c(color[2]), a]
}

/// Colours premultiplied in `from`, premultiplied in `to`. O(1).
#[inline(always)]
pub(super) fn convert(block: Block, from: Space, to: Space) -> Block {
    #[inline(always)]
    fn by(block: Block, curve: impl Fn(f32) -> f32) -> Block {
        block.map(|[r, g, b, a]| {
            let c = |v: f32| curve(fraction(v / a)) * a;
            [c(r), c(g), c(b), a]
        })
    }
    match (from, to) {
        (Space::Srgb, Space::Linear) => by(block, decode),
        (Space::Linear, Space::Srgb) => by(block, encode),
        _ => block,
    }
}

/// The part of a colour line between two stops, colours in the
/// interpolation's form.
#[derive(Clone, Copy, Debug)]
struct Part {
    from: f64,
    to: f64,
    /// The colour at `from`, and what it changes by up to `to`.
    color: [f32; 4],
    change: [f32; 4],
}

impl Part {
    /// How far `t` lies from its start to its end. O(1).
    #[inline(always)]
    fn share(&self, t: f64) -> f32 {
        ((t - self.from) / (self.to - self.from)) as f32
    }
}

/// A colour line prepared for lookups: the parts between its sorted stops, and
/// before the first and after the last one of its colour from the least offset
/// and up to the greatest, so that every offset lies in one.
#[derive(Clone, Debug)]
pub(super) struct Ramp {
    parts: Vec<Part>,
    extend: Extend,
    interpolation: Interpolation,
    space: Space,
}

impl Ramp {
    /// `None` when the line draws nothing: no stops, or repeated or
    /// reflected with every stop at one offset. O(s) for s stops in order,
    /// else O(s log s), of which a COLR line holds at most 65.535.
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
        let extend = if first.offset == last.offset {
            Extend::Pad
        } else {
            line.extend
        };
        let color = |stop: &Stop| match line.interpolation {
            Interpolation::LinearPremultiplied => premultiply(stop.color, Space::Linear),
            Interpolation::SrgbPremultiplied => premultiply(stop.color, Space::Srgb),
            Interpolation::SrgbStraight => stop.color.map(fraction),
        };
        let mut at = (f64::MIN, color(first));
        let past = (f64::MAX, color(last));
        let ends = stops
            .iter()
            .map(|stop| (f64::from(stop.offset), color(stop)));
        let parts = ends.chain([past]).map(|end| {
            let (from, start) = std::mem::replace(&mut at, end);
            Part {
                from,
                to: end.0,
                color: start,
                change: from_fn(|c| end.1[c] - start[c]),
            }
        });
        Some(Ramp {
            parts: parts.collect(),
            extend,
            interpolation: line.interpolation,
            space,
        })
    }

    /// The pixel operations that finding a pixel's stops counts: 1 of a line
    /// that repeats or reflects its s stops, and ⌊log₂ (s + 2) / 4⌋, so none
    /// of up to 13. O(1).
    fn work(&self) -> u64 {
        u64::from(self.extend != Extend::Pad) + u64::from((self.parts.len() + 1).ilog2() / 4)
    }

    /// The offset `t` moved into the stops' interval, as a line that repeats
    /// or reflects them has it. O(1).
    fn within(&self, t: f64) -> f64 {
        let (min, max) = (self.parts[0].to, self.parts[self.parts.len() - 1].from);
        if min <= t && t <= max {
            return t;
        }
        let f = (t - min) / (max - min);
        match self.extend {
            Extend::Reflect => {
                let f = f.rem_euclid(2.0);
                min + if f <= 1.0 { f } else { 2.0 - f } * (max - min)
            }
            // Above the interval each repetition takes (min, max], below it
            // [min, max).
            _ if t > max => min + (f - f.ceil() + 1.0) * (max - min),
            _ => min + (f - f.floor()) * (max - min),
        }
    }

    /// The last part from `t` or before it on, the first at a NaN. O(log s) for
    /// s stops.
    fn at(&self, t: f64) -> usize {
        let after = self.parts.partition_point(|part| part.from <= t);
        after.saturating_sub(1)
    }

    /// The premultiplied colours in the picture's space at the offsets `t`,
    /// transparent at a NaN. `near` is the part that the last ones lay in, and
    /// then that of these. O(1) in the same part, else O(log s) for s stops, or
    /// O(log s) for each where they lie in different ones.
    #[inline(always)]
    fn block(&self, t: [f64; LANES], near: &mut usize) -> Block {
        let t = if self.extend == Extend::Pad {
            t
        } else {
            lanes(|i| self.within(t[i]))
        };
        let holds =
            |part: &Part| lanes(|i| (part.from <= t[i]) & (t[i] < part.to)) == [true; LANES];
        let mut whole = holds(&self.parts[*near]);
        if !whole {
            *near = self.at(t[0]);
            whole = holds(&self.parts[*near]);
        }
        let part = &self.parts[*near];
        let block = if whole {
            let share = lanes(|i| part.share(t[i]));
            Block::of(|c| lanes(|i| part.color[c] + part.change[c] * share[i]))
        } else {
            let mut block = Block::default();
            for (i, t) in t.iter().enumerate().filter(|(_, t)| !t.is_nan()) {
                let t = t.clamp(f64::MIN, f64::MAX);
                let part = &self.parts[self.at(t)];
                let f = part.share(t);
                for (c, values) in block.0.iter_mut().enumerate() {
                    values[i] = part.color[c] + part.change[c] * f;
                }
            }
            block
        };
        // From the interpolation's form.
        let space = self.space;
        match self.interpolation {
            Interpolation::LinearPremultiplied => convert(block, Space::Linear, space),
            Interpolation::SrgbPremultiplied => convert(block, Space::Srgb, space),
            Interpolation::SrgbStraight => convert(
                block.map(|c| premultiply(c, Space::Srgb)),
                Space::Srgb,
                space,
            ),
        }
    }
}

/// A paint prepared for one fill.
#[derive(Clone, Debug)]
pub(super) enum Shader {
    Solid(Pixel),
    Gradient(Box<(Offset, Ramp)>),
    Image(Box<Texture>),
}

/// Where on its colour line a gradient has the colour of a device point.
#[derive(Clone, Debug)]
pub(super) enum Offset {
    /// a x + b y + c.
    Linear([f64; 3]),
    Radial(Circles),
    Sweep {
        inverse: Affine,
        center: [f64; 2],
        start: f64,
        end: f64,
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
                let offset = Offset::Linear([
                    ia * u0 + ib * u1,
                    ic * u0 + id * u1,
                    (ie - g.p0[0]) * u0 + (if_ - g.p0[1]) * u1,
                ]);
                Shader::Gradient(Box::new((offset, ramp)))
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
                let offset = Offset::Radial(Circles {
                    inverse: invert(&g.transform)?,
                    c0: g.c0,
                    r0: g.r0,
                    cd,
                    dr,
                    a: if a.abs() <= 1e-12 * scale { 0.0 } else { a },
                });
                Shader::Gradient(Box::new((offset, ramp)))
            }
            Paint::Sweep(g) => {
                let ramp = Ramp::new(&g.line, space)?;
                if g.start == g.end && g.line.extend != Extend::Pad {
                    return None;
                }
                let offset = Offset::Sweep {
                    inverse: invert(&g.transform)?,
                    center: g.center,
                    start: g.start,
                    end: g.end,
                };
                Shader::Gradient(Box::new((offset, ramp)))
            }
            Paint::Image(paint) => Shader::Image(Box::new(Texture::new(paint, space)?)),
        })
    }

    /// The pixel operations a pixel it shades counts: 1 of a solid colour, 7
    /// instructions; 1 of a linear or radial gradient, 33 to 84, or 3 of a
    /// sweep, about 220, and what finding its stops counts
    /// ([`Ramp::work`]); 1 of an upright image, and 8 of another. O(1).
    pub(super) fn work(&self) -> u64 {
        match self {
            Shader::Solid(_) => 1,
            Shader::Gradient(gradient) => {
                let (offset, ramp) = &**gradient;
                let sweeps = matches!(offset, Offset::Sweep { .. });
                ramp.work() + if sweeps { 3 } else { 1 }
            }
            Shader::Image(texture) if texture.is_upright() => 1,
            Shader::Image(_) => 8,
        }
    }

    /// Composites the paint, but an image, source-over onto `row`, whose blocks
    /// start with block `first` of the device row `y`, weighted by `cover`.
    /// O(w log s) for the row's w pixels and s stops.
    #[inline(always)]
    pub(super) fn fill(&self, row: &mut [Block], cover: &[Cover], first: i32, y: i32) {
        let y = f64::from(y) + 0.5;
        let left = |i: usize| f64::from(first + i as i32) * LANES as f64 + 0.5;
        let mut near = 0;
        // The colours of all the row's blocks, where they are the same.
        let same = match self {
            Shader::Solid(color) => Block::splat(*color),
            Shader::Gradient(gradient) => match &**gradient {
                (offset @ Offset::Linear([0.0, ..]), ramp) => {
                    ramp.block(offset.block(left(0), y), &mut near)
                }
                (offset, ramp) => {
                    for (i, (block, cover)) in row.iter_mut().zip(cover).enumerate() {
                        if *cover != [0; LANES] {
                            let colors = ramp.block(offset.block(left(i), y), &mut near);
                            block.cover(&colors, cover);
                        }
                    }
                    return;
                }
            },
            Shader::Image(_) => return,
        };
        let opaque = same.0[3] == [1.0; LANES];
        for (block, cover) in row.iter_mut().zip(cover) {
            if opaque && *cover == [255; LANES] {
                *block = same;
            } else if *cover != [0; LANES] {
                block.cover(&same, cover);
            }
        }
    }
}

impl Offset {
    /// The offsets of the eight points from (`left`, `y`) on, a pixel apart,
    /// NaN where the gradient has no colour. O(1).
    #[inline(always)]
    fn block(&self, left: f64, y: f64) -> [f64; LANES] {
        #[inline(always)]
        fn each(left: f64, at: impl Fn(f64) -> f64) -> [f64; LANES] {
            lanes(|i| at(left + i as f64))
        }
        match self {
            Offset::Linear([a, b, c]) => each(left, |x| a * x + b * y + c),
            Offset::Radial(circles) => each(left, |x| circles.at(x, y)),
            Offset::Sweep {
                inverse,
                center,
                start,
                end,
            } => each(left, |x| {
                let p = super::apply(inverse, [x, y]);
                let mut angle = (p[1] - center[1]).atan2(p[0] - center[0]).to_degrees();
                if angle < 0.0 {
                    angle += 360.0;
                }
                if angle >= 360.0 {
                    angle -= 360.0;
                }
                // Coincident angles pad: the first colour before them, the
                // last from them on.
                if start != end {
                    (angle - start) / (end - start)
                } else if angle < *start {
                    f64::MIN
                } else {
                    f64::MAX
                }
            }),
        }
    }
}

/// A radial gradient's two circles: r(ω) = r₀ + ω dr around c₀ + ω cd.
#[derive(Clone, Debug)]
pub(super) struct Circles {
    inverse: Affine,
    c0: [f64; 2],
    r0: f64,
    cd: [f64; 2],
    dr: f64,
    a: f64,
}

impl Circles {
    /// The largest ω with r(ω) at least 0 whose circle passes through the
    /// device point (`x`, `y`), NaN without one. O(1).
    #[inline(always)]
    fn at(&self, x: f64, y: f64) -> f64 {
        let p = super::apply(&self.inverse, [x, y]);
        let pd = [p[0] - self.c0[0], p[1] - self.c0[1]];
        // |pd − ω cd| = r₀ + ω dr: a ω² − 2 b ω + c = 0.
        let b = pd[0] * self.cd[0] + pd[1] * self.cd[1] + self.r0 * self.dr;
        let c = pd[0] * pd[0] + pd[1] * pd[1] - self.r0 * self.r0;
        let radius = |w: f64| self.r0 + w * self.dr;
        if self.a == 0.0 {
            // Infinite or NaN where b is 0, as no circle passes there.
            let w = c / (2.0 * b);
            return if radius(w) >= 0.0 && b != 0.0 {
                w
            } else {
                f64::NAN
            };
        }
        // NaN, as both its solutions are, where none is real.
        let root = (b * b - self.a * c).sqrt();
        let (w1, w2) = ((b + root) / self.a, (b - root) / self.a);
        let (high, low) = if w1 >= w2 { (w1, w2) } else { (w2, w1) };
        if radius(high) >= 0.0 {
            high
        } else if radius(low) >= 0.0 {
            low
        } else {
            f64::NAN
        }
    }
}
