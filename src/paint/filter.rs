//! Filter effects (W3C Filter Effects 1): a [`Filter`] on a group replaces
//! the group's content, its SourceGraphic, with the result of its
//! primitives before the group composites.
//!
//! A filter is given in device pixels, as an SVG renderer resolves a
//! `filter` element: its region bounds the group's layer, whose pixels
//! outside it are transparent, and each primitive's subregion, clipped
//! to the region, bounds that primitive's result. Each primitive reads
//! its inputs, the source, its alpha, or an earlier primitive's result,
//! converted into the colour space it operates in, linear light or
//! sRGB-encoded values, as `color-interpolation-filters` selects; a flood
//! is produced in sRGB-encoded values and an offset keeps its input's
//! space. Results are premultiplied colour clamped to 0 to 1; the last
//! primitive's result, converted to the picture's space, is the group's
//! content.
//!
//! Gaussian blurs follow resvg 0.50's `filter/box_blur.rs` and
//! `filter/iir_blur.rs`, so its reference images apply: σ below 0,05 on
//! an axis is 0 there, and both 0 leaves the input as it is; when either
//! σ is at least 2, each axis takes five box blurs whose sizes come from
//! σ as [`box_radii`] states; otherwise Alvarez and Mazorra's cascade of
//! four first-order recursive (IIR) passes each way per axis, with zeros
//! past the region's edges, in `f64`. Every pass treats pixels outside
//! the region as transparent. Offsets are whole device pixels.
//!
//! Each primitive charges its pixel operations, and each buffer it keeps
//! its bytes, against the picture's limits; a result is freed after its
//! last use.

use super::blend::{self, Mode};
use super::{Bounds, Color, Error, Executor, Space, fraction, premultiply};
use crate::image::color::{srgb_decode, srgb_encode};

/// A filter in device pixels.
#[derive(Clone, Debug, PartialEq)]
pub struct Filter {
    /// The filter region, `[x0, y0, x1, y1]`, half-open.
    pub region: [i32; 4],
    pub primitives: Vec<Primitive>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Primitive {
    pub kind: Kind,
    /// Where its result may be other than transparent, `[x0, y0, x1, y1]`,
    /// half-open; the region clips it.
    pub subregion: [i32; 4],
    /// The space it operates in: [`Space::Linear`] for `linearRGB`,
    /// [`Space::Srgb`] for `sRGB`.
    pub space: Space,
}

/// What a primitive reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Input {
    /// The group's content, SourceGraphic.
    Source,
    /// Its alpha with black colour, SourceAlpha.
    SourceAlpha,
    /// The result of the primitive at this index, which must be earlier;
    /// a later or missing one reads as transparent.
    Result(usize),
}

/// How `feComposite` combines its inputs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Operator {
    /// `over`, `in`, `out`, `atop`, `xor`, or `lighter`, the input as the
    /// source and the second input as the backdrop.
    Mode(Mode),
    /// k1 i1 i2 + k2 i1 + k3 i2 + k4 on premultiplied components.
    Arithmetic([f32; 4]),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Kind {
    /// `feGaussianBlur`, σ per axis in device pixels.
    Blur { input: Input, sigma: [f64; 2] },
    /// `feOffset`, in whole device pixels.
    Offset { input: Input, offset: [i32; 2] },
    /// `feDropShadow`: the input over its alpha blurred, offset, and
    /// filled with a straight sRGB-encoded colour whose alpha includes
    /// `flood-opacity`.
    DropShadow {
        input: Input,
        sigma: [f64; 2],
        offset: [i32; 2],
        color: Color,
    },
    /// `feFlood`: a straight sRGB-encoded colour whose alpha includes
    /// `flood-opacity`.
    Flood { color: Color },
    Composite {
        input: Input,
        input2: Input,
        operator: Operator,
    },
    /// `feMerge`: its inputs source-over in order, the first at the
    /// bottom.
    Merge { inputs: Vec<Input> },
    /// `feColorMatrix`: the 4 × 5 matrix, row by row, on unpremultiplied
    /// `[r, g, b, a, 1]`.
    ColorMatrix { input: Input, matrix: [f32; 20] },
    /// `feBlend`: the input blended as the source onto the second input.
    Blend {
        input: Input,
        input2: Input,
        mode: Mode,
    },
    /// Its input unchanged.
    Pass { input: Input },
    /// Transparent black: a disabled primitive.
    Transparent,
}

/// A buffer of premultiplied colour over the region, and its space.
#[derive(Clone, Debug)]
struct Image {
    pixels: Vec<[f32; 4]>,
    space: Space,
}

/// The pixels of `extent` and the buffer of one image over it.
#[derive(Clone, Copy, Debug)]
struct Frame {
    extent: Bounds,
    width: usize,
    height: usize,
}

impl Frame {
    fn area(&self) -> usize {
        self.width * self.height
    }

    fn bytes(&self) -> u64 {
        self.area() as u64 * 16
    }
}

/// The colour `c`, premultiplied in `from`, premultiplied in `to`. O(1).
fn convert(c: [f32; 4], from: Space, to: Space) -> [f32; 4] {
    if from == to || c[3] <= 0.0 {
        return if c[3] <= 0.0 { [0.0; 4] } else { c };
    }
    let a = c[3];
    let map = |v: f32| {
        let v = f64::from((v / a).clamp(0.0, 1.0));
        let v = match to {
            Space::Linear => srgb_decode(v),
            Space::Srgb => srgb_encode(v),
        };
        v as f32 * a
    };
    [map(c[0]), map(c[1]), map(c[2]), a]
}

impl Executor {
    /// Runs `filter` on `source`, the group's content over `extent` in the
    /// picture's space, returning the filtered content over `extent`, or
    /// no pixels where the executor only counts. O(Σ primitives' pixel
    /// operations), each O(p) for the p pixels of the extent, a blur O(p)
    /// per pass; O(n + i) for n primitives of i inputs where it counts.
    pub(super) fn run_filter(
        &mut self,
        filter: &Filter,
        source: &[[f32; 4]],
        extent: Bounds,
    ) -> Result<Vec<[f32; 4]>, Error> {
        let frame = Frame {
            extent,
            width: extent.width(),
            height: extent.height(),
        };
        let count = filter.primitives.len();
        if count == 0 {
            return Ok(vec![[0.0; 4]; if self.draw { frame.area() } else { 0 }]);
        }
        // Each result's last reader, itself when none reads it; the last
        // primitive's is kept.
        let mut last: Vec<usize> = (0..count).collect();
        for (index, primitive) in filter.primitives.iter().enumerate() {
            for input in inputs(&primitive.kind) {
                if let Input::Result(i) = input
                    && i < index
                {
                    last[i] = index;
                }
            }
        }
        last[count - 1] = count;
        // The results each primitive reads for the last time.
        let mut frees = vec![Vec::new(); count];
        for (i, &reader) in last.iter().enumerate() {
            if reader < count {
                frees[reader].push(i);
            }
        }
        let mut results: Vec<Option<Image>> = vec![None; count];
        let mut held = 0;
        let outcome = (|| {
            for (index, primitive) in filter.primitives.iter().enumerate() {
                self.spend(frame.area() as u64)?;
                self.charge(frame.bytes())?;
                held += frame.bytes();
                results[index] = Some(if self.draw {
                    let mut image = self.primitive(primitive, index, &results, source, frame)?;
                    clip_to(&mut image, primitive.subregion, frame);
                    image
                } else {
                    self.count(primitive, frame)?
                });
                for &i in &frees[index] {
                    if results[i].take().is_some() {
                        self.live -= frame.bytes();
                        held -= frame.bytes();
                    }
                }
            }
            Ok(())
        })();
        self.live -= held;
        outcome?;
        let image = results[count - 1].take().expect("the last result");
        // The converted copy, while the result is alive.
        self.charge(frame.bytes())?;
        self.live -= frame.bytes();
        let space = self.space;
        Ok(image
            .pixels
            .into_iter()
            .map(|p| convert(p, image.space, space))
            .collect())
    }

    /// Charges what [`Self::primitive`] does for `primitive`, giving an
    /// image without pixels. O(i) for its i inputs.
    fn count(&mut self, primitive: &Primitive, frame: Frame) -> Result<Image, Error> {
        self.charge(3 * frame.bytes())?;
        for _ in inputs(&primitive.kind) {
            self.spend(frame.area() as u64)?;
        }
        if let Kind::Blur { sigma, .. } | Kind::DropShadow { sigma, .. } = primitive.kind {
            self.blur(&mut [], sigma, frame)?;
        }
        self.live -= 3 * frame.bytes();
        Ok(Image {
            pixels: Vec::new(),
            space: primitive.space,
        })
    }

    /// The input `input` of primitive `index` in `space`. O(p).
    fn input(
        &mut self,
        input: Input,
        index: usize,
        results: &[Option<Image>],
        source: &[[f32; 4]],
        space: Space,
        frame: Frame,
    ) -> Result<Image, Error> {
        self.spend(frame.area() as u64)?;
        let picture = self.space;
        Ok(match input {
            Input::Source => Image {
                pixels: source.iter().map(|&p| convert(p, picture, space)).collect(),
                space,
            },
            Input::SourceAlpha => Image {
                pixels: source.iter().map(|p| [0.0, 0.0, 0.0, p[3]]).collect(),
                space,
            },
            Input::Result(i) => match results.get(i).and_then(Option::as_ref) {
                Some(image) if i < index => Image {
                    pixels: image
                        .pixels
                        .iter()
                        .map(|&p| convert(p, image.space, space))
                        .collect(),
                    space,
                },
                _ => Image {
                    pixels: vec![[0.0; 4]; frame.area()],
                    space,
                },
            },
        })
    }

    /// The result of `primitive`, the `index`th, before its subregion
    /// clips it. O(p) per pass over the p pixels.
    fn primitive(
        &mut self,
        primitive: &Primitive,
        index: usize,
        results: &[Option<Image>],
        source: &[[f32; 4]],
        frame: Frame,
    ) -> Result<Image, Error> {
        let space = primitive.space;
        // Inputs, their conversions, and a drop shadow's shadow are
        // charged while they are alive.
        self.charge(3 * frame.bytes())?;
        let result = (|| {
            Ok(match &primitive.kind {
                Kind::Blur { input, sigma } => {
                    let mut image = self.input(*input, index, results, source, space, frame)?;
                    self.blur(&mut image.pixels, *sigma, frame)?;
                    image
                }
                Kind::Offset { input, offset } => {
                    let own = match input {
                        Input::Result(i) => results
                            .get(*i)
                            .and_then(Option::as_ref)
                            .map_or(space, |image| image.space),
                        _ => self.space,
                    };
                    let image = self.input(*input, index, results, source, own, frame)?;
                    Image {
                        pixels: shift(&image.pixels, *offset, frame),
                        space: own,
                    }
                }
                Kind::DropShadow {
                    input,
                    sigma,
                    offset,
                    color,
                } => {
                    let image = self.input(*input, index, results, source, space, frame)?;
                    let mut shadow = image.pixels.clone();
                    self.blur(&mut shadow, *sigma, frame)?;
                    let flood = convert(premultiply(*color, Space::Srgb), Space::Srgb, space);
                    for p in &mut shadow {
                        let a = fraction(p[3]);
                        *p = flood.map(|v| v * a);
                    }
                    let shadow = shift(&shadow, *offset, frame);
                    Image {
                        pixels: image
                            .pixels
                            .iter()
                            .zip(&shadow)
                            .map(|(&s, &d)| blend::composite(Mode::SourceOver, s, d))
                            .collect(),
                        space,
                    }
                }
                Kind::Flood { color } => {
                    let c = premultiply(*color, Space::Srgb);
                    Image {
                        pixels: vec![c; frame.area()],
                        space: Space::Srgb,
                    }
                }
                Kind::Composite {
                    input,
                    input2,
                    operator,
                } => {
                    let a = self.input(*input, index, results, source, space, frame)?;
                    let b = self.input(*input2, index, results, source, space, frame)?;
                    let pixels = a
                        .pixels
                        .iter()
                        .zip(&b.pixels)
                        .map(|(&s, &d)| match operator {
                            Operator::Mode(mode) => blend::composite(*mode, s, d),
                            Operator::Arithmetic(k) => arithmetic(*k, s, d),
                        })
                        .collect();
                    Image { pixels, space }
                }
                Kind::Merge { inputs } => {
                    let mut pixels = vec![[0.0; 4]; frame.area()];
                    for input in inputs {
                        let layer = self.input(*input, index, results, source, space, frame)?;
                        for (d, &s) in pixels.iter_mut().zip(&layer.pixels) {
                            *d = blend::composite(Mode::SourceOver, s, *d);
                        }
                    }
                    Image { pixels, space }
                }
                Kind::ColorMatrix { input, matrix } => {
                    let mut image = self.input(*input, index, results, source, space, frame)?;
                    for p in &mut image.pixels {
                        *p = color_matrix(matrix, *p);
                    }
                    image
                }
                Kind::Blend {
                    input,
                    input2,
                    mode,
                } => {
                    let a = self.input(*input, index, results, source, space, frame)?;
                    let b = self.input(*input2, index, results, source, space, frame)?;
                    let pixels = a
                        .pixels
                        .iter()
                        .zip(&b.pixels)
                        .map(|(&s, &d)| blend::composite(*mode, s, d))
                        .collect();
                    Image { pixels, space }
                }
                Kind::Pass { input } => {
                    let own = match input {
                        Input::Result(i) => results
                            .get(*i)
                            .and_then(Option::as_ref)
                            .map_or(space, |image| image.space),
                        _ => self.space,
                    };
                    self.input(*input, index, results, source, own, frame)?
                }
                Kind::Transparent => Image {
                    pixels: vec![[0.0; 4]; frame.area()],
                    space,
                },
            })
        })();
        self.live -= 3 * frame.bytes();
        let mut image = result?;
        for p in &mut image.pixels {
            let a = fraction(p[3]);
            *p = [
                fraction(p[0]).min(a),
                fraction(p[1]).min(a),
                fraction(p[2]).min(a),
                a,
            ];
        }
        Ok(image)
    }

    /// Blurs `pixels` over `frame` by σ per axis, as resvg does, or only
    /// charges it where the executor counts. O(p) per pass: 5 box passes
    /// per axis, or 8 recursive passes per axis.
    fn blur(
        &mut self,
        pixels: &mut [[f32; 4]],
        sigma: [f64; 2],
        frame: Frame,
    ) -> Result<(), Error> {
        let [mut sx, mut sy] = sigma;
        if sx.abs() <= f64::EPSILON * 4.0 && sy.abs() <= f64::EPSILON * 4.0 {
            return Ok(());
        }
        if sx.is_nan() || sx < 0.05 {
            sx = 0.0;
        }
        if sy.is_nan() || sy < 0.05 {
            sy = 0.0;
        }
        let area = frame.area() as u64;
        if sx >= 2.0 || sy >= 2.0 {
            self.spend(10 * area)?;
            if !self.draw {
                return Ok(());
            }
            let (rx, ry) = (box_radii(sx as f32), box_radii(sy as f32));
            let mut line = Vec::new();
            for step in 0..5 {
                box_pass(
                    pixels,
                    frame.width,
                    frame.height,
                    ry[step],
                    false,
                    &mut line,
                );
                box_pass(pixels, frame.width, frame.height, rx[step], true, &mut line);
            }
        } else {
            self.spend(16 * area)?;
            if self.draw {
                iir_blur(pixels, frame.width, frame.height, sx, sy);
            }
        }
        Ok(())
    }
}

/// The inputs `kind` reads. O(inputs).
fn inputs(kind: &Kind) -> Vec<Input> {
    match kind {
        Kind::Blur { input, .. }
        | Kind::Offset { input, .. }
        | Kind::DropShadow { input, .. }
        | Kind::ColorMatrix { input, .. }
        | Kind::Pass { input } => vec![*input],
        Kind::Composite { input, input2, .. } | Kind::Blend { input, input2, .. } => {
            vec![*input, *input2]
        }
        Kind::Merge { inputs } => inputs.clone(),
        Kind::Flood { .. } | Kind::Transparent => Vec::new(),
    }
}

/// Clears the pixels of `image` outside `subregion`. O(p).
fn clip_to(image: &mut Image, subregion: [i32; 4], frame: Frame) {
    let [x0, y0, x1, y1] = subregion;
    let e = frame.extent;
    for y in 0..frame.height {
        let py = e.y0 + y as i32;
        let inside_row = py >= y0 && py < y1;
        for x in 0..frame.width {
            let px = e.x0 + x as i32;
            if !(inside_row && px >= x0 && px < x1) {
                image.pixels[y * frame.width + x] = [0.0; 4];
            }
        }
    }
}

/// `pixels` moved by `offset` whole pixels, transparent where nothing
/// moves in. O(p).
fn shift(pixels: &[[f32; 4]], offset: [i32; 2], frame: Frame) -> Vec<[f32; 4]> {
    let (w, h) = (frame.width as i64, frame.height as i64);
    let (dx, dy) = (i64::from(offset[0]), i64::from(offset[1]));
    let mut out = vec![[0.0; 4]; pixels.len()];
    for y in 0..h {
        let from_y = y - dy;
        if from_y < 0 || from_y >= h {
            continue;
        }
        for x in 0..w {
            let from_x = x - dx;
            if from_x >= 0 && from_x < w {
                out[(y * w + x) as usize] = pixels[(from_y * w + from_x) as usize];
            }
        }
    }
    out
}

/// feComposite's arithmetic operator on premultiplied colours, each
/// component clamped to 0 to 1 and the colour to the alpha. O(1).
fn arithmetic(k: [f32; 4], i1: [f32; 4], i2: [f32; 4]) -> [f32; 4] {
    let mut out: [f32; 4] = std::array::from_fn(|c| {
        fraction(k[0] * i1[c] * i2[c] + k[1] * i1[c] + k[2] * i2[c] + k[3])
    });
    for c in 0..3 {
        out[c] = out[c].min(out[3]);
    }
    out
}

/// `matrix` applied to the unpremultiplied colour of `p`, each component
/// clamped to 0 to 1, premultiplied again. O(1).
fn color_matrix(m: &[f32; 20], p: [f32; 4]) -> [f32; 4] {
    let a = p[3];
    let c = if a > 0.0 {
        [p[0] / a, p[1] / a, p[2] / a, a].map(|v| v.clamp(0.0, 1.0))
    } else {
        [0.0; 4]
    };
    let row = |r: usize| {
        let m = &m[r * 5..r * 5 + 5];
        fraction(m[0] * c[0] + m[1] * c[1] + m[2] * c[2] + m[3] * c[3] + m[4])
    };
    let out_a = row(3);
    [row(0) * out_a, row(1) * out_a, row(2) * out_a, out_a]
}

/// The radii of the five box blurs that approximate a Gaussian of σ, as
/// resvg 0.50 sizes them, in `f32`: the lower width wₗ = ⌊√(12σ²/5) + 1⌋,
/// less 1 when even, and wₗ + 2, m boxes of wₗ and the rest of wₗ + 2, m
/// the rounding of (12σ² − 5wₗ² − 20wₗ − 15) / (−4wₗ − 4); all 0 for σ not
/// above 0. O(1).
pub fn box_radii(sigma: f32) -> [usize; 5] {
    if sigma.is_nan() || sigma <= 0.0 {
        return [0; 5];
    }
    let n = 5.0f32;
    let ideal = (12.0 * sigma * sigma / n).sqrt() + 1.0;
    // Widths past 2³⁰ blur a region of at most 4.096 pixels alike.
    let mut lower = (ideal.floor() as i64).min(1 << 30);
    if lower % 2 == 0 {
        lower -= 1;
    }
    let l = lower as f32;
    let m = ((12.0 * sigma * sigma - n * l * l - 4.0 * n * l - 3.0 * n) / (-4.0 * l - 4.0)).round();
    let m = if m > 0.0 { m as usize } else { 0 };
    std::array::from_fn(|i| {
        let size = if i < m { lower } else { lower + 2 };
        ((size.max(1) - 1) / 2) as usize
    })
}

/// One box blur of `radius` along rows (`horizontal`) or columns of the
/// `width` × `height` pixels, zeros outside, each output the mean of the
/// 2 × radius + 1 pixels centred on it. O(p) for p pixels.
fn box_pass(
    pixels: &mut [[f32; 4]],
    width: usize,
    height: usize,
    radius: usize,
    horizontal: bool,
    sums: &mut Vec<[f64; 4]>,
) {
    if radius == 0 || width == 0 || height == 0 {
        return;
    }
    let (lines, length, step, stride) = if horizontal {
        (height, width, 1, width)
    } else {
        (width, height, width, 1)
    };
    let scale = 1.0 / (2 * radius + 1) as f64;
    for line in 0..lines {
        let start = line * stride;
        // Prefix sums of the line.
        sums.clear();
        sums.push([0.0; 4]);
        let mut total = [0.0f64; 4];
        for i in 0..length {
            let p = pixels[start + i * step];
            for c in 0..4 {
                total[c] += f64::from(p[c]);
            }
            sums.push(total);
        }
        for i in 0..length {
            let low = i.saturating_sub(radius);
            let high = (i + radius + 1).min(length);
            let (a, b) = (sums[low], sums[high]);
            pixels[start + i * step] = std::array::from_fn(|c| ((b[c] - a[c]) * scale) as f32);
        }
    }
}

/// Alvarez and Mazorra's recursive Gaussian of σ per axis, as resvg 0.50
/// runs it: per axis with σ above 0, λ = σ² / 8 and ν = (1 + 2λ −
/// √(1 + 4λ)) / (2λ), four passes each way along each line, each starting
/// from the line's end sample unscaled, so zeros lie past the edges, then
/// every value scaled by (ν / λ)⁴ per blurred axis, in `f64`. O(p) per
/// pass.
fn iir_blur(pixels: &mut [[f32; 4]], width: usize, height: usize, sx: f64, sy: f64) {
    const STEPS: usize = 4;
    if width == 0 || height == 0 {
        return;
    }
    let coefficients = |sigma: f64| {
        let lambda = sigma * sigma / (2.0 * STEPS as f64);
        let nu = (1.0 + 2.0 * lambda - (1.0 + 4.0 * lambda).sqrt()) / (2.0 * lambda);
        (lambda, nu)
    };
    let mut buffer = vec![0.0f64; width * height];
    for channel in 0..4 {
        for (b, p) in buffer.iter_mut().zip(pixels.iter()) {
            *b = f64::from(p[channel]);
        }
        let mut scale = 1.0;
        if sx > 0.0 {
            let (lambda, nu) = coefficients(sx);
            for row in buffer.chunks_mut(width) {
                for _ in 0..STEPS {
                    for x in 1..width {
                        row[x] += nu * row[x - 1];
                    }
                    for x in (1..width).rev() {
                        row[x - 1] += nu * row[x];
                    }
                }
            }
            scale *= (nu / lambda).powi(STEPS as i32);
        }
        if sy > 0.0 {
            let (lambda, nu) = coefficients(sy);
            for x in 0..width {
                for _ in 0..STEPS {
                    for y in 1..height {
                        buffer[y * width + x] += nu * buffer[(y - 1) * width + x];
                    }
                    for y in (1..height).rev() {
                        buffer[(y - 1) * width + x] += nu * buffer[y * width + x];
                    }
                }
            }
            scale *= (nu / lambda).powi(STEPS as i32);
        }
        for (b, p) in buffer.iter().zip(pixels.iter_mut()) {
            p[channel] = (b * scale) as f32;
        }
    }
}
