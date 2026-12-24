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

use super::pixels::{Block, Cover, LANES, Plane, blocks, lanes, weights};
use super::texture::Texture;
use super::{Affine, Bounds, Color, Image, Paint, Pixel, Space, fraction, invert};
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
    /// Whether `t` lies in it. O(1).
    #[inline(always)]
    fn holds(&self, t: f64) -> bool {
        (self.from <= t) & (t < self.to)
    }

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

    /// Composites the colours at `offsets` source-over onto `row`, whose blocks
    /// start with block `first` of the row centred on `y`, weighted by `cover`.
    /// O(w log s) for the row's w pixels and s stops.
    #[inline(always)]
    fn fill(&self, offsets: &impl Offsets, row: &mut [Block], cover: &[Cover], first: i32, y: f64) {
        let mut near = &self.parts[0];
        for (at, (block, cover)) in (first..).zip(row.iter_mut().zip(cover)) {
            if *cover != [0; LANES] {
                let left = f64::from(at) * LANES as f64;
                let t = offsets.at(lanes(|i| left + CENTERS[i]), y);
                block.cover(&self.block(t, &mut near), cover);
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
            if !part.holds(t) {
                part = self.at(t);
            }
            let share = part.share(t.clamp(f64::MIN, f64::MAX));
            let color = |c: usize| part.color[c] + part.change[c] * share;
            block.set(i, [color(0), color(1), color(2), color(3)]);
        }
        block
    }

    /// The premultiplied colours in the picture's space at the offsets `t`,
    /// transparent at a NaN. `near` is the part that the last ones lay in, and
    /// then that of these. O(1) in the same part, else O(log s) for s stops, or
    /// O(log s) for each where they lie in different ones.
    #[inline(always)]
    fn block<'a>(&'a self, t: [f64; LANES], near: &mut &'a Part) -> Block {
        let t = if self.extend == Extend::Pad {
            t
        } else {
            self.within(t)
        };
        let holds = |part: &Part| lanes(|i| u64::from(part.holds(t[i]))) == [1; LANES];
        let mut whole = holds(near);
        if !whole {
            *near = self.at(t[0]);
            whole = holds(near);
        }
        let block = if whole {
            let share = lanes(|i| near.share(t[i]));
            Block::of(|c| lanes(|i| near.color[c] + near.change[c] * share[i]))
        } else {
            self.parts(&t)
        };
        // From the interpolation's form.
        let space = self.space;
        match self.interpolation {
            Interpolation::LinearPremultiplied => convert(block, Space::Linear, space),
            Interpolation::SrgbPremultiplied => convert(block, Space::Srgb, space),
            Interpolation::SrgbStraight => {
                let alpha = lanes(|i| fraction(block.0[3][i]));
                let color = |c: usize| lanes(|i| fraction(block.0[c][i]) * alpha[i]);
                let block = Block::of(|c| if c == 3 { alpha } else { color(c) });
                convert(block, Space::Srgb, space)
            }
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
    Linear(Line),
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
                let offset = Offset::Sweep(Turn {
                    inverse: invert(&g.transform)?,
                    center: g.center,
                    start: g.start,
                    end: g.end,
                });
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
                let sweeps = matches!(offset, Offset::Sweep(_));
                ramp.work() + if sweeps { 3 } else { 1 }
            }
            Shader::Image(texture) if texture.is_upright() => 1,
            Shader::Image(_) => 8,
        }
    }

    /// Composites the paint, but an image, source-over onto the pixels `region`
    /// of `plane`, weighted by `cover`. O(p log s) for the region's p pixels and
    /// s stops.
    #[inline(always)]
    pub(super) fn fill(&self, region: &Bounds, cover: &Plane<Cover>, plane: &mut Plane<Block>) {
        let first = blocks(region).start;
        // The colours of a row, where all have the same.
        let mut same = Vec::new();
        if let Shader::Gradient(gradient) = self
            && let (Offset::Linear(line @ Line { b: 0.0, .. }), ramp) = &**gradient
        {
            same.resize(blocks(region).len(), Block::default());
            let whole = vec![[255; LANES]; same.len()];
            ramp.fill(line, &mut same, &whole, first, 0.0);
        }
        for y in region.y0..region.y1 {
            let (row, cover) = (plane.span_mut(y, region), cover.span(y, region));
            if !same.is_empty() {
                for ((block, color), cover) in row.iter_mut().zip(&same).zip(cover) {
                    if *cover != [0; LANES] {
                        block.cover(color, cover);
                    }
                }
                continue;
            }
            let y = f64::from(y) + 0.5;
            // The colours of all the row's blocks, where they are the same.
            let level = match self {
                Shader::Solid(color) => Block::splat(*color),
                Shader::Gradient(gradient) => {
                    let (offset, ramp) = &**gradient;
                    match offset {
                        Offset::Linear(Line { a: 0.0, b, c }) => {
                            ramp.block([b * y + c; LANES], &mut &ramp.parts[0])
                        }
                        Offset::Linear(line) => {
                            ramp.fill(line, row, cover, first, y);
                            continue;
                        }
                        Offset::Radial(circles) => {
                            ramp.fill(circles, row, cover, first, y);
                            continue;
                        }
                        Offset::Sweep(turn) => {
                            ramp.fill(turn, row, cover, first, y);
                            continue;
                        }
                    }
                }
                Shader::Image(_) => return,
            };
            let opaque = level.0[3] == [1.0; LANES];
            for (block, cover) in row.iter_mut().zip(cover) {
                if opaque && *cover == [255; LANES] {
                    *block = level;
                } else if *cover != [0; LANES] {
                    block.over(&level, &weights(cover));
                }
            }
        }
    }
}

/// Where the centres of a block's pixels lie from its left side.
const CENTERS: [f64; LANES] = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5];

/// Where on its colour line a gradient has the colours of points.
trait Offsets {
    /// The offsets of the device points at `x` of the row `y`, NaN where the
    /// gradient has no colour. O(1).
    fn at(&self, x: [f64; LANES], y: f64) -> [f64; LANES];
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
    fn at(&self, x: [f64; LANES], y: f64) -> [f64; LANES] {
        lanes(|i| self.a * x[i] + self.b * y + self.c)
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
    fn at(&self, x: [f64; LANES], y: f64) -> [f64; LANES] {
        lanes(|i| {
            let p = super::apply(&self.inverse, [x[i], y]);
            let mut angle = (p[1] - self.center[1]).atan2(p[0] - self.center[0]);
            angle = angle.to_degrees();
            if angle < 0.0 {
                angle += 360.0;
            }
            if angle >= 360.0 {
                angle -= 360.0;
            }
            // Coincident angles pad: the first colour before them, the last from
            // them on.
            if self.start != self.end {
                (angle - self.start) / (self.end - self.start)
            } else if angle < self.start {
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

impl Offsets for Circles {
    /// The largest ω with r(ω) at least 0 whose circle passes through the point.
    #[inline(always)]
    fn at(&self, x: [f64; LANES], y: f64) -> [f64; LANES] {
        let [xx, yx, xy, yy, dx, dy] = self.inverse;
        let px = lanes(|i| xx * x[i] + xy * y + dx - self.c0[0]);
        let py = lanes(|i| yx * x[i] + yy * y + dy - self.c0[1]);
        // |pd − ω cd| = r₀ + ω dr: a ω² − 2 b ω + c = 0.
        let b = lanes(|i| px[i] * self.cd[0] + py[i] * self.cd[1] + self.r0 * self.dr);
        let c = lanes(|i| px[i] * px[i] + py[i] * py[i] - self.r0 * self.r0);
        let radius = |w: f64| self.r0 + w * self.dr;
        if self.a == 0.0 {
            return lanes(|i| {
                // Infinite or NaN where b is 0, as no circle passes there.
                let w = c[i] / (2.0 * b[i]);
                let passes = (radius(w) >= 0.0) & (b[i] != 0.0);
                if passes { w } else { f64::NAN }
            });
        }
        // NaN, as both its solutions are, where none is real. The larger one is
        // that with a root of a's sign.
        let sign = self.a.signum();
        let root = lanes(|i| sign * (b[i] * b[i] - self.a * c[i]).sqrt());
        let high = lanes(|i| (b[i] + root[i]) / self.a);
        let low = lanes(|i| (b[i] - root[i]) / self.a);
        let (first, second) = (lanes(|i| radius(high[i])), lanes(|i| radius(low[i])));
        let low = lanes(|i| if second[i] >= 0.0 { low[i] } else { f64::NAN });
        lanes(|i| if first[i] >= 0.0 { high[i] } else { low[i] })
    }
}
