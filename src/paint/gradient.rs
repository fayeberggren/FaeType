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

use super::pixels::{Block, CENTERS, LANES, lanes, weights};
use super::texture::Texture;
use super::tiles::{self, Brush, COLUMNS, Covers, Drawn, Pixels, Place, ROWS, Tile};
use super::{Affine, Color, Image, Paint, Pixel, Space, fraction, invert};
use crate::image::color::{decode, encode};
use crate::simd::{Kernel, Task};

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
    /// The inverse of its length, 0 where it has one colour.
    scale: f64,
    /// The colour at `from`, and what it changes by up to `to`.
    color: [f32; 4],
    change: [f32; 4],
}

impl Part {
    /// Whether all of `t` lie in it. O(n) for n of them.
    #[inline(always)]
    fn holds(&self, t: &[f64]) -> bool {
        let mut out = 0;
        for &t in t {
            out |= u64::from(!((self.from <= t) & (t < self.to)));
        }
        out == 0
    }

    /// How far `t` lies from its start to its end. O(1).
    #[inline(always)]
    fn share(&self, t: f64) -> f32 {
        ((t - self.from) * self.scale) as f32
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
        // Opaque colours are the same in both sRGB forms.
        let interpolation = match line.interpolation {
            Interpolation::SrgbStraight if stops.iter().all(|stop| stop.color[3] >= 1.0) => {
                Interpolation::SrgbPremultiplied
            }
            interpolation => interpolation,
        };
        let color = |stop: &Stop| match interpolation {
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
                scale: if start == end.1 {
                    0.0
                } else {
                    1.0 / (end.0 - from)
                },
                color: start,
                change: from_fn(|c| end.1[c] - start[c]),
            }
        });
        Some(Ramp {
            parts: parts.collect(),
            extend,
            interpolation,
            space,
        })
    }

    /// The pixel operations that finding a pixel's stops counts: 1 of a line
    /// that repeats or reflects its s stops, and ⌊log₂ (s + 2) / 4⌋, so none
    /// of up to 13. O(1).
    fn work(&self) -> u64 {
        u64::from(self.extend != Extend::Pad) + u64::from((self.parts.len() + 1).ilog2() / 4)
    }

    /// The offsets `t` moved into the stops' interval, as a line that repeats or
    /// reflects them has it. O(1).
    #[inline(always)]
    fn within(&self, t: [f64; LANES]) -> [f64; LANES] {
        if self.extend == Extend::Pad {
            return t;
        }
        let (min, max) = (self.parts[0].to, self.parts[self.parts.len() - 1].from);
        let f = lanes(|i| (t[i] - min) / (max - min));
        let f = if self.extend == Extend::Reflect {
            let f = lanes(|i| f[i] - 2.0 * (f[i] / 2.0).floor());
            lanes(|i| if f[i] <= 1.0 { f[i] } else { 2.0 - f[i] })
        } else {
            // Above the interval each repetition takes (min, max], below it
            // [min, max).
            let (above, below) = (
                lanes(|i| f[i] - f[i].ceil() + 1.0),
                lanes(|i| f[i] - f[i].floor()),
            );
            lanes(|i| if t[i] > max { above[i] } else { below[i] })
        };
        let moved = lanes(|i| min + f[i] * (max - min));
        lanes(|i| {
            if (min <= t[i]) & (t[i] <= max) {
                t[i]
            } else {
                moved[i]
            }
        })
    }

    /// The last part from `t` or before it on, the first at a NaN. O(log s) for
    /// s stops.
    fn at(&self, t: f64) -> &Part {
        let after = self.parts.partition_point(|part| part.from <= t);
        &self.parts[after.saturating_sub(1)]
    }

    /// Computes the colours at `offsets` of the blocks of a tile that `covers` has some
    /// of, in its first `rows` and `columns`. O(p + k log s) for their p pixels, s
    /// stops, and k times that the offsets come to another part between two.
    #[inline(always)]
    fn fill(
        &self,
        offsets: &impl Offsets,
        [x, y]: Place,
        covers: &Covers,
        [rows, columns]: [usize; 2],
        out: &mut Pixels,
    ) {
        let form = match self.interpolation {
            Interpolation::LinearPremultiplied => Space::Linear,
            _ => Space::Srgb,
        };
        const EIGHT: f64 = LANES as f64;
        let left = f64::from(x) * EIGHT * COLUMNS as f64;
        let top = f64::from(y) * ROWS as f64 + 0.5;
        let mut part = &self.parts[0];
        for r in 0..rows {
            let y = top + r as f64;
            for c in 0..columns {
                let at = r * COLUMNS + c;
                if covers[at] == [0; LANES] {
                    continue;
                }
                let t = self.within(offsets.at(left + c as f64 * EIGHT, y));
                if !part.holds(&t) {
                    part = self.at(t[0]);
                }
                let mut block = if part.holds(&t) {
                    let share = lanes(|i| part.share(t[i]));
                    Block::of(|c| lanes(|i| part.color[c] + part.change[c] * share[i]))
                } else {
                    self.parts(&t)
                };
                // From the interpolation's form.
                if self.interpolation == Interpolation::SrgbStraight {
                    let straight = block.0;
                    let alpha = lanes(|i| fraction(straight[3][i]));
                    block = Block::of(|c| {
                        let color = lanes(|i| fraction(straight[c][i]) * alpha[i]);
                        if c < 3 { color } else { alpha }
                    });
                }
                if form != self.space {
                    block = convert(block, form, self.space);
                }
                out[at] = block;
            }
        }
    }

    /// The colours in the interpolation's form at the offsets `t` that don't all lie
    /// in one part, transparent at a NaN. O(k log s) for the k times that one
    /// lies in another part than the one before, 8 at most, and s stops.
    #[inline(always)]
    fn parts(&self, t: &[f64; LANES]) -> Block {
        let mut block = Block::default();
        let mut part = &self.parts[0];
        for (i, &t) in t.iter().enumerate() {
            if t.is_nan() {
                continue;
            }
            if !part.holds(&[t]) {
                part = self.at(t);
            }
            let share = part.share(t.clamp(f64::MIN, f64::MAX));
            let color = |c: usize| part.color[c] + part.change[c] * share;
            block.set(i, [color(0), color(1), color(2), color(3)]);
        }
        block
    }
}

/// A paint prepared for one fill.
#[derive(Clone, Debug)]
pub(super) enum Shader {
    Solid(Pixel),
    Gradient(Box<Gradient>),
    Image(Box<Texture>),
}

/// A gradient prepared for one fill.
#[derive(Clone, Debug)]
pub(super) struct Gradient {
    offset: Offset,
    ramp: Ramp,
    /// Whether every pixel is opaque.
    opaque: bool,
}

/// Where on its colour line a gradient has the colour of a device point.
#[derive(Clone, Debug)]
enum Offset {
    Linear(Line),
    Nested(Nested),
    Radial(Circles),
    Sweep(Turn),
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
                let offset = Offset::Linear(Line {
                    a: ia * u0 + ib * u1,
                    b: ic * u0 + id * u1,
                    c: (ie - g.p0[0]) * u0 + (if_ - g.p0[1]) * u1,
                });
                Gradient::shader(offset, ramp)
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
                let circles = Circles {
                    inverse: invert(&g.transform)?,
                    c0: g.c0,
                    r0: g.r0,
                    cd,
                    dr,
                    a: if a.abs() <= 1e-12 * scale { 0.0 } else { a },
                };
                let offset = if circles.a < 0.0 {
                    Offset::Nested(circles.nested())
                } else {
                    Offset::Radial(circles)
                };
                Gradient::shader(offset, ramp)
            }
            Paint::Sweep(g) => {
                let ramp = Ramp::new(&g.line, space)?;
                if g.start == g.end && g.line.extend != Extend::Pad {
                    return None;
                }
                let offset = Offset::Sweep(Turn {
                    inverse: invert(&g.transform)?,
                    center: g.center,
                    start: g.start,
                    end: g.end,
                });
                Gradient::shader(offset, ramp)
            }
            Paint::Image(paint) => Shader::Image(Box::new(Texture::new(paint, space)?)),
        })
    }

    /// The pixel operations a pixel it shades counts: 1 of a solid colour, 2 to
    /// 6 instructions; 1 of a linear or radial gradient, 14 to 45, or 3 of a
    /// sweep, about 200, and what finding its stops counts ([`Ramp::work`]); 1
    /// of an upright image, 17 to 57, and 8 of another, 90 to 140. O(1).
    pub(super) fn work(&self) -> u64 {
        match self {
            Shader::Solid(_) => 1,
            Shader::Gradient(gradient) => {
                let sweeps = matches!(gradient.offset, Offset::Sweep(_));
                gradient.ramp.work() + if sweeps { 3 } else { 1 }
            }
            Shader::Image(texture) if texture.is_upright() => 1,
            Shader::Image(_) => 8,
        }
    }
}

/// One colour over all pixels.
pub(super) struct Solid {
    color: Pixel,
    eight: Block,
    opaque: bool,
}

impl Solid {
    pub fn new(color: Pixel) -> Solid {
        Solid {
            color,
            eight: Block::splat(color),
            opaque: color[3] == 1.0,
        }
    }
}

impl<'a> Brush<'a> for Solid {
    #[inline(always)]
    fn tile(&mut self, _: Place, below: Option<Tile<'a>>) -> Drawn<'a> {
        match below {
            Some(below) if self.opaque || below.is_clear() => Drawn::Tile(Tile::One(self.color)),
            Some(Tile::One(below)) => {
                let mut below = Block::splat(below);
                below.over(&self.eight, &[1.0; LANES]);
                Drawn::Tile(Tile::One(below.get(0)))
            }
            _ => Drawn::Pixels,
        }
    }

    #[inline(always)]
    fn pixels(&mut self, _: Place, covers: &Covers, onto: &mut Pixels) {
        if self.opaque {
            for (block, cover) in onto.iter_mut().zip(covers) {
                let bits = u64::from_ne_bytes(*cover);
                if bits == u64::MAX {
                    *block = self.eight;
                } else if bits != 0 {
                    block.over(&self.eight, &weights(cover));
                }
            }
        } else {
            for (block, cover) in onto.iter_mut().zip(covers) {
                if u64::from_ne_bytes(*cover) != 0 {
                    block.over(&self.eight, &weights(cover));
                }
            }
        }
    }

    #[inline(always)]
    fn pixels_over_clear(&mut self, _: Place, covers: &Covers, onto: &mut Pixels) {
        let from = &self.eight.0;
        for (block, cover) in onto.iter_mut().zip(covers) {
            let bits = u64::from_ne_bytes(*cover);
            if bits == 0 {
                *block = super::pixels::CLEAR;
            } else if bits == u64::MAX {
                *block = self.eight;
            } else {
                let w = weights(cover);
                *block = Block::of(|c| lanes(|i| from[c][i] * w[i]));
            }
        }
    }
}

/// A gradient's colours.
pub(super) struct Shade<'a, 's> {
    gradient: &'a Gradient,
    /// Reusable scratch tile for the tile it draws on.
    colors: &'s mut Pixels,
}

impl<'a, 's> Shade<'a, 's> {
    pub fn new(gradient: &'a Gradient, colors: &'s mut Pixels) -> Shade<'a, 's> {
        Shade { gradient, colors }
    }
}

impl<'a> Brush<'a> for Shade<'a, '_> {
    #[inline(always)]
    fn tile(&mut self, _: Place, below: Option<Tile<'a>>) -> Drawn<'a> {
        match below {
            Some(below) if self.gradient.opaque || below.is_clear() => {
                Drawn::Tile(Tile::Shade(self.gradient))
            }
            _ => Drawn::Pixels,
        }
    }

    #[inline(always)]
    fn pixels(&mut self, place: Place, covers: &Covers, onto: &mut Pixels) {
        self.gradient.paint_inline(place, covers, self.colors);
        tiles::cover(onto, self.colors, covers);
    }

    #[inline(always)]
    fn pixels_over_clear(&mut self, place: Place, covers: &Covers, onto: &mut Pixels) {
        self.gradient.paint_inline(place, covers, self.colors);
        for ((dst, color), cover) in onto.iter_mut().zip(self.colors.iter()).zip(covers) {
            let bits = u64::from_ne_bytes(*cover);
            if bits == 0 {
                *dst = super::pixels::CLEAR;
            } else if bits == u64::MAX {
                *dst = *color;
            } else {
                let w = weights(cover);
                let from = &color.0;
                *dst = Block::of(|c| lanes(|i| from[c][i] * w[i]));
            }
        }
    }
}

impl Gradient {
    /// O(s) for the s stops.
    fn shader(offset: Offset, ramp: Ramp) -> Shader {
        let clear = |part: &Part| part.color[3] < 1.0 || part.change[3] != 0.0;
        // Circles that don't lie in one another leave points without a colour.
        let some = matches!(offset, Offset::Radial(_));
        let opaque = !some && !ramp.parts.iter().any(clear);
        Shader::Gradient(Box::new(Gradient {
            offset,
            ramp,
            opaque,
        }))
    }

    /// Whether every pixel is opaque. O(1).
    pub fn is_opaque(&self) -> bool {
        self.opaque
    }

    /// Whether all rows are the same, and whether all columns are. O(1).
    #[inline(always)]
    pub fn repeats(&self) -> [bool; 2] {
        match self.offset {
            Offset::Linear(Line { a, b, .. }) => [b == 0.0, a == 0.0],
            _ => [false; 2],
        }
    }

    /// Computes the colours of the blocks of a tile that `covers` has some of, and maybe
    /// of others, directly inside an active SIMD kernel. O(log s) for s stops.
    #[inline(always)]
    pub fn paint_inline(&self, place: Place, covers: &Covers, out: &mut Pixels) {
        let Gradient { offset, ramp, .. } = self;
        let [down, across] = self.repeats();
        let own = [
            if down { 1 } else { ROWS },
            if across { 1 } else { COLUMNS },
        ];
        let mut local = *covers;
        if down {
            // Once for the rows.
            local = tiles::WHOLE;
        } else if across {
            for row in local.as_chunks_mut::<COLUMNS>().0 {
                let any = row.iter().any(|cover| *cover != [0; LANES]);
                row[0] = [u8::from(any); LANES];
            }
        }
        match offset {
            Offset::Linear(line) => ramp.fill(line, place, &local, own, out),
            Offset::Nested(circles) => ramp.fill(circles, place, &local, own, out),
            Offset::Radial(circles) => ramp.fill(circles, place, &local, own, out),
            Offset::Sweep(turn) => ramp.fill(turn, place, &local, own, out),
        }
        let (own, others) = out.as_chunks_mut::<COLUMNS>().0.split_at_mut(own[0]);
        if across {
            for row in &mut *own {
                *row = [row[0]; COLUMNS];
            }
        }
        for row in others {
            *row = own[0];
        }
    }

    /// Out-of-line SIMD entry for callers outside a gradient brush (such as
    /// `Tiles::hold` when materialising a `Tile::Shade`), avoiding duplicating
    /// gradient math into solid/blend brushes. O(log s) for s stops.
    #[cold]
    #[inline(never)]
    pub fn paint(&self, place: Place, covers: &Covers, out: &mut Pixels) {
        Kernel::chosen().run(Colors {
            gradient: self,
            place,
            covers,
            out,
        });
    }
}

/// What [`Gradient::paint`] does.
struct Colors<'a> {
    gradient: &'a Gradient,
    place: Place,
    covers: &'a Covers,
    out: &'a mut Pixels,
}

impl Task for Colors<'_> {
    #[inline(always)]
    fn run(self) {
        self.gradient
            .paint_inline(self.place, self.covers, self.out);
    }
}

/// Where on its colour line a gradient has the colours of device points.
trait Offsets {
    /// The offsets of the eight pixels' centres from the device x `left` on, whose y
    /// is `y`, NaN where the gradient has no colour. O(1).
    fn at(&self, left: f64, y: f64) -> [f64; LANES];
}

/// A linear gradient's offsets: a x + b y + c.
#[derive(Clone, Debug)]
pub(super) struct Line {
    a: f64,
    b: f64,
    c: f64,
}

impl Offsets for Line {
    #[inline(always)]
    fn at(&self, left: f64, y: f64) -> [f64; LANES] {
        let left = self.a * left + (self.b * y + self.c);
        lanes(|i| left + self.a * CENTERS[i])
    }
}

/// A sweep gradient's angles around its centre.
#[derive(Clone, Debug)]
pub(super) struct Turn {
    inverse: Affine,
    center: [f64; 2],
    start: f64,
    end: f64,
}

impl Offsets for Turn {
    #[inline(always)]
    fn at(&self, left: f64, y: f64) -> [f64; LANES] {
        let turn = self;
        lanes(|i| {
            let p = super::apply(&turn.inverse, [left + CENTERS[i], y]);
            let mut angle = (p[1] - turn.center[1]).atan2(p[0] - turn.center[0]);
            angle = angle.to_degrees();
            if angle < 0.0 {
                angle += 360.0;
            }
            if angle >= 360.0 {
                angle -= 360.0;
            }
            // Coincident angles pad: the first colour before them, the last from
            // them on.
            if turn.start != turn.end {
                (angle - turn.start) / (turn.end - turn.start)
            } else if angle < turn.start {
                f64::MIN
            } else {
                f64::MAX
            }
        })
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

/// Those of circles of which one lies in the other. Each point then lies on one
/// circle with r(ω) of at least 0, and on one of the cone past the tip. In the
/// row `y`, with u the way from the x `center`, ω is
/// `middle` + `slope` u + `factor` √(`square` u² + `least`).
#[derive(Clone, Debug)]
pub(super) struct Nested {
    /// These two at y 0, and what they change by for each row.
    center: [f64; 2],
    middle: [f64; 2],
    slope: f64,
    factor: f64,
    square: f64,
    /// `least` as `least[0]` + `least[1]` (y − `least[2]`)².
    least: [f64; 3],
}

impl Circles {
    /// The same of circles of which one lies in the other, for a below 0. O(1).
    fn nested(&self) -> Nested {
        let [xx, yx, xy, yy, dx, dy] = self.inverse;
        // Seen from c₀, the point of the row y and the column x is p = `at` + y `w` +
        // x `v`, and |p − ω cd| = r₀ + ω dr has the solutions (b ± √d) ÷ a, d = b² −
        // a (|p|² − r₀²). b is linear in p and d quadratic, in a row least at its
        // centre, and there quadratic in y.
        let at = [dx - self.c0[0], dy - self.c0[1]];
        let (v, w, cd, a) = ([xx, yx], [xy, yy], self.cd, self.a);
        let dot = |p: [f64; 2], q: [f64; 2]| p[0] * q[0] + p[1] * q[1];
        let add = |p: [f64; 2], k: f64, q: [f64; 2]| [p[0] + k * q[0], p[1] + k * q[1]];
        let slope = dot(v, cd);
        let b = [dot(at, cd) + self.r0 * self.dr, dot(w, cd)];
        let square = slope * slope - a * dot(v, v);
        let center = [
            (a * dot(at, v) - b[0] * slope) / square,
            (a * dot(w, v) - b[1] * slope) / square,
        ];
        let b = add(b, slope, center);
        let (at, w) = (add(at, center[0], v), add(w, center[1], v));
        let curve = b[1] * b[1] - a * dot(w, w);
        let top = (a * dot(at, w) - b[0] * b[1]) / curve;
        let (p, d) = (add(at, top, w), b[0] + top * b[1]);
        let least = d * d - a * (dot(p, p) - self.r0 * self.r0);
        Nested {
            center,
            middle: b.map(|b| b / a),
            slope: slope / a,
            factor: -self.dr.signum() / a,
            square,
            least: [least.max(0.0), curve, top],
        }
    }
}

impl Offsets for Nested {
    #[inline(always)]
    fn at(&self, left: f64, y: f64) -> [f64; LANES] {
        let left = left - (self.center[0] + self.center[1] * y);
        let middle = self.middle[0] + self.middle[1] * y;
        let [least, curve, top] = self.least;
        let least = least + curve * ((y - top) * (y - top));
        let u = lanes(|i| left + CENTERS[i]);
        let root = lanes(|i| (self.square * (u[i] * u[i]) + least).sqrt());
        lanes(|i| middle + self.slope * u[i] + self.factor * root[i])
    }
}

impl Offsets for Circles {
    /// The largest ω with r(ω) at least 0 whose circle passes through the point, for
    /// circles that don't lie in one another.
    #[inline(always)]
    fn at(&self, left: f64, y: f64) -> [f64; LANES] {
        let &Circles {
            inverse: [xx, yx, xy, yy, dx, dy],
            c0,
            r0,
            cd,
            dr,
            a,
        } = self;
        let x = lanes(|i| left + CENTERS[i]);
        let px = lanes(|i| xx * x[i] + xy * y + dx - c0[0]);
        let py = lanes(|i| yx * x[i] + yy * y + dy - c0[1]);
        // |pd − ω cd| = r₀ + ω dr: a ω² − 2 b ω + c = 0.
        let b = lanes(|i| px[i] * cd[0] + py[i] * cd[1] + r0 * dr);
        let c = lanes(|i| px[i] * px[i] + py[i] * py[i] - r0 * r0);
        let radius = |w: f64| r0 + w * dr;
        if a == 0.0 {
            return lanes(|i| {
                // Infinite or NaN where b is 0, as no circle passes there.
                let w = c[i] / (2.0 * b[i]);
                let passes = (radius(w) >= 0.0) & (b[i] != 0.0);
                if passes { w } else { f64::NAN }
            });
        }
        // NaN, as both its solutions are, where none is real.
        let root = lanes(|i| (b[i] * b[i] - a * c[i]).sqrt());
        let high = lanes(|i| (b[i] + root[i]) / a);
        let low = lanes(|i| (b[i] - root[i]) / a);
        let (first, second) = (lanes(|i| radius(high[i])), lanes(|i| radius(low[i])));
        let low = lanes(|i| if second[i] >= 0.0 { low[i] } else { f64::NAN });
        lanes(|i| if first[i] >= 0.0 { high[i] } else { low[i] })
    }
}
