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
//! Each image holds only the pixels where it may be other than transparent
//! and what reads it uses it, and reads as transparent past them. A box
//! blur's running sums round by what they passed, so its passes run from
//! where the blurred input starts, which gives what passes over the whole
//! region would, and a recursive blur's run over the whole region along
//! each axis they blur.
//!
//! Each primitive charges its result's pixels once for the result and once
//! for each input, and a blur those its passes run over 10 times for boxes
//! and 16 times for recursive passes, against the picture's work limit; and
//! each image it holds its bytes against the memory limit, until its last
//! reader has run.

use super::blend::{self, Mode};
use super::plane::Plane;
use super::{Bounds, Color, Error, Executor, Pixel, Space, fraction, premultiply, window};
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

/// The pixels from `x0` to `x1` and `y0` to `y1`. O(1).
fn spanning([x0, x1]: [i32; 2], [y0, y1]: [i32; 2]) -> Bounds {
    Bounds::new([x0, y0, x1, y1])
}

/// How a blur runs.
#[derive(Clone, Copy, Debug)]
enum Blur {
    /// Its input unchanged.
    None,
    /// Five boxes of these radii per axis.
    Boxes([[usize; 5]; 2]),
    /// Recursive passes of these σ per axis, 0 for none.
    Recursive([f64; 2]),
}

impl Blur {
    /// The blur of `sigma` per axis, as resvg picks it. O(1).
    fn new(sigma: [f64; 2]) -> Blur {
        let [sx, sy] = sigma.map(|s| if s.is_nan() || s < 0.05 { 0.0 } else { s });
        if sx == 0.0 && sy == 0.0 {
            Blur::None
        } else if sx >= 2.0 || sy >= 2.0 {
            Blur::Boxes([box_radii(sx as f32), box_radii(sy as f32)])
        } else {
            Blur::Recursive([sx, sy])
        }
    }

    /// How far along each axis it carries a value, `None` across the whole
    /// frame. O(1).
    fn spread(&self) -> [Option<i32>; 2] {
        match self {
            Blur::None => [Some(0); 2],
            Blur::Boxes(radii) => radii.map(|radii| {
                let sum: usize = radii.iter().sum();
                Some(i32::try_from(sum).unwrap_or(i32::MAX))
            }),
            Blur::Recursive(sigma) => sigma.map(|s| (s == 0.0).then_some(0)),
        }
    }

    /// The pixels it may paint of an input that paints `ink`. O(1).
    fn ink(&self, ink: Bounds, frame: Bounds) -> Bounds {
        let [x, y] = self.spread();
        let axis = |spread: Option<i32>, [from, to]: [i32; 2], whole: [i32; 2]| match spread {
            Some(r) => [from.saturating_sub(r), to.saturating_add(r)],
            None => whole,
        };
        if ink.is_empty() {
            return Bounds::EMPTY;
        }
        spanning(
            axis(x, [ink.x0, ink.x1], [frame.x0, frame.x1]),
            axis(y, [ink.y0, ink.y1], [frame.y0, frame.y1]),
        )
    }

    /// The pixels of its input that `target`'s come from: along an axis it
    /// blurs, every one before them too, as its running sums start with the
    /// line and round by what they passed. O(1).
    fn reads(&self, target: Bounds) -> Bounds {
        let [x, y] = self.spread();
        let axis = |spread: Option<i32>, [from, to]: [i32; 2]| match spread {
            Some(0) => [from, to],
            Some(r) => [i32::MIN, to.saturating_add(r)],
            None => [i32::MIN, i32::MAX],
        };
        if target.is_empty() {
            return Bounds::EMPTY;
        }
        spanning(
            axis(x, [target.x0, target.x1]),
            axis(y, [target.y0, target.y1]),
        )
    }

    /// The pixels its passes run over to give those of `target`, which it
    /// may paint, of an input held over `input`: along an axis it blurs,
    /// from where the blurred input starts to where `target` stops reading.
    /// O(1).
    fn runs(&self, input: Bounds, target: Bounds, frame: Bounds) -> Bounds {
        if input.is_empty() {
            return target;
        }
        let around = self.ink(input, frame);
        let reads = self.reads(target);
        let axis = |spread: Option<i32>, own: [i32; 2], around: [i32; 2], end: i32| match spread {
            Some(0) => own,
            _ => [around[0].min(own[0]), around[1].min(end).max(own[1])],
        };
        let [x, y] = self.spread();
        spanning(
            axis(x, [target.x0, target.x1], [around.x0, around.x1], reads.x1),
            axis(y, [target.y0, target.y1], [around.y0, around.y1], reads.y1),
        )
        .intersect(&frame)
    }
}

/// The pixels a filter's images hold, each those where it may be other
/// than transparent and what reads it uses it.
#[derive(Clone, Debug, Default)]
pub(super) struct Spans {
    /// The source's.
    pub source: Bounds,
    /// Each primitive's result's.
    results: Vec<Bounds>,
}

impl Spans {
    /// The filter's own result's.
    pub fn result(&self) -> Bounds {
        self.results.last().copied().unwrap_or_default()
    }
}

impl Filter {
    /// The pixels its images hold for the pixels `used` of its result, run
    /// over `frame`, of a source that paints `ink`. O(p + i) for p
    /// primitives and their i inputs.
    pub(super) fn spans(&self, ink: Bounds, used: Bounds, frame: Bounds) -> Spans {
        let inks = self.inks(ink, frame);
        let mut spans = self.backward(used, &inks);
        spans.source = spans.source.intersect(&ink);
        spans
    }

    /// The pixels its result may paint, run over `frame`, of a source that
    /// paints `ink`. O(p + i) for p primitives and their i inputs.
    pub(super) fn ink(&self, ink: Bounds, frame: Bounds) -> Bounds {
        self.inks(ink, frame).pop().unwrap_or_default()
    }

    /// The pixels each primitive's result may paint, run over `frame`, of
    /// a source that paints `ink`. O(p + i) for p primitives and their i
    /// inputs.
    fn inks(&self, ink: Bounds, frame: Bounds) -> Vec<Bounds> {
        let mut inks: Vec<Bounds> = Vec::with_capacity(self.primitives.len());
        for primitive in &self.primitives {
            let of = |input: &Input| match input {
                Input::Source | Input::SourceAlpha => ink,
                Input::Result(i) => inks.get(*i).copied().unwrap_or_default(),
            };
            let clear = [0.0; 4];
            let painted = match &primitive.kind {
                Kind::Blur { input, sigma } => Blur::new(*sigma).ink(of(input), frame),
                Kind::Offset { input, offset } => of(input).moved(*offset),
                Kind::DropShadow {
                    input,
                    sigma,
                    offset,
                    ..
                } => {
                    let shadow = Blur::new(*sigma).ink(of(input), frame);
                    of(input).union(&shadow.intersect(&frame).moved(*offset))
                }
                Kind::Flood { color } if premultiply(*color, Space::Srgb) == clear => Bounds::EMPTY,
                Kind::Flood { .. } => frame,
                Kind::Composite {
                    input,
                    input2,
                    operator,
                } => match operator {
                    Operator::Mode(mode) => window::painted(*mode, of(input), of(input2)),
                    Operator::Arithmetic(k) if arithmetic(*k, clear, clear) == clear => {
                        of(input).union(&of(input2))
                    }
                    Operator::Arithmetic(_) => frame,
                },
                Kind::Merge { inputs } => inputs
                    .iter()
                    .fold(Bounds::EMPTY, |all, input| all.union(&of(input))),
                Kind::ColorMatrix { input, matrix } if color_matrix(matrix, clear) == clear => {
                    of(input)
                }
                Kind::ColorMatrix { .. } => frame,
                Kind::Blend {
                    input,
                    input2,
                    mode,
                } => window::painted(*mode, of(input), of(input2)),
                Kind::Pass { input } => of(input),
                Kind::Transparent => Bounds::EMPTY,
            };
            inks.push(
                painted
                    .intersect(&Bounds::new(primitive.subregion))
                    .intersect(&frame),
            );
        }
        inks
    }

    /// The pixels of each image that `used` of the filter's result comes
    /// from, each primitive's among those of `within`. O(p + i) for p
    /// primitives and their i inputs.
    fn backward(&self, used: Bounds, within: &[Bounds]) -> Spans {
        let mut spans = Spans {
            source: Bounds::EMPTY,
            results: vec![Bounds::EMPTY; self.primitives.len()],
        };
        if let Some(last) = spans.results.last_mut() {
            *last = used;
        }
        for (index, primitive) in self.primitives.iter().enumerate().rev() {
            let target = spans.results[index].intersect(&within[index]);
            spans.results[index] = target;
            if target.is_empty() {
                continue;
            }
            let mut read = |input: &Input, bounds: Bounds| {
                let image = match input {
                    Input::Source | Input::SourceAlpha => &mut spans.source,
                    Input::Result(i) if *i < index => &mut spans.results[*i],
                    Input::Result(_) => return,
                };
                *image = image.union(&bounds);
            };
            match &primitive.kind {
                Kind::Blur { input, sigma } => read(input, Blur::new(*sigma).reads(target)),
                Kind::Offset { input, offset } => {
                    read(input, target.moved(offset.map(i32::saturating_neg)));
                }
                Kind::DropShadow {
                    input,
                    sigma,
                    offset,
                    ..
                } => {
                    let shadow = target.moved(offset.map(i32::saturating_neg));
                    read(input, target);
                    read(input, Blur::new(*sigma).reads(shadow));
                }
                kind => inputs(kind).iter().for_each(|input| read(input, target)),
            }
        }
        spans
    }
}

/// Premultiplied colour, and the space it is in.
#[derive(Clone, Debug)]
struct Image {
    plane: Plane<Pixel>,
    space: Space,
}

/// The images alive while a filter runs: the source, then each primitive's
/// result, `None` once its last reader has run.
struct Images {
    held: Vec<Option<Image>>,
    /// The images each primitive is the last to read.
    frees: Vec<Vec<usize>>,
    /// The pixels the filter runs over, transparent past them.
    frame: Bounds,
}

/// An image as a primitive reads it: as it is, or its alpha with black
/// colour, converted to `space`.
#[derive(Clone, Copy, Debug)]
struct Reader<'a> {
    image: Option<&'a Image>,
    alpha: bool,
    space: Space,
}

impl Reader<'_> {
    /// The pixels it may be other than transparent in.
    fn window(&self) -> Bounds {
        self.image
            .map_or(Bounds::EMPTY, |image| image.plane.window())
    }

    /// Its row at `y`, as a colour at each `x`. O(1), and for each colour.
    fn row(&self, y: i32) -> impl Fn(i32) -> Pixel + '_ {
        let row = self.image.map(|image| (image.plane.row(y), image.space));
        move |x| {
            let Some((row, space)) = &row else {
                return [0.0; 4];
            };
            let p = row.at(x);
            if self.alpha {
                [0.0, 0.0, 0.0, p[3]]
            } else {
                convert(p, *space, self.space)
            }
        }
    }
}

impl Images {
    /// The images a filter of `primitives` starts from. O(p + i) for p
    /// primitives and their i inputs.
    fn new(source: Image, primitives: &[Primitive], frame: Bounds) -> Images {
        // Each image's last reader, a result's its own primitive when none
        // reads it; the last result is kept.
        let count = primitives.len();
        let mut last: Vec<usize> = (0..=count).map(|image| image.saturating_sub(1)).collect();
        for (index, primitive) in primitives.iter().enumerate() {
            for input in inputs(&primitive.kind) {
                match input {
                    Input::Source | Input::SourceAlpha => last[0] = index,
                    Input::Result(i) if i < index => last[i + 1] = index,
                    Input::Result(_) => {}
                }
            }
        }
        let mut frees = vec![Vec::new(); count];
        for (image, &reader) in last[..count].iter().enumerate() {
            frees[reader].push(image);
        }
        Images {
            held: vec![Some(source)],
            frees,
            frame,
        }
    }

    /// The image `input` names, `None` for one that reads as transparent.
    fn get(&self, input: Input) -> Option<&Image> {
        let index = match input {
            Input::Source | Input::SourceAlpha => 0,
            Input::Result(i) => i.checked_add(1)?,
        };
        self.held.get(index)?.as_ref()
    }

    fn reader(&self, input: Input, space: Space) -> Reader<'_> {
        Reader {
            image: self.get(input),
            alpha: input == Input::SourceAlpha,
            space,
        }
    }
}

/// Sets each colour of `plane` to `mix` of it and of `reader`'s colour
/// there. O(p) for its p pixels.
fn combine(plane: &mut Plane<Pixel>, reader: Reader, mix: impl Fn(Pixel, Pixel) -> Pixel) {
    let x0 = plane.window().x0;
    for (y, pixels) in plane.rows_mut() {
        let row = reader.row(y);
        for (x, p) in (x0..).zip(pixels) {
            *p = mix(*p, row(x));
        }
    }
}

impl Executor<'_> {
    /// Runs `filter` over `frame` on `source`, the group's content in the
    /// picture's space, whose bytes are charged, and returns the filtered
    /// content, its bytes charged instead, each image over its pixels of
    /// `spans`; unless the part draws, only charging what it takes. O(Σ
    /// primitives' pixel operations), each O(p) for the p pixels it gives,
    /// a blur O(p) per pass for those it runs over; O(n + i) for n
    /// primitives of i inputs unless it draws.
    pub(super) fn run_filter(
        &mut self,
        filter: &Filter,
        spans: &Spans,
        source: Plane<Pixel>,
        frame: Bounds,
    ) -> Result<Plane<Pixel>, Error> {
        let source = Image {
            plane: source,
            space: self.space,
        };
        if filter.primitives.is_empty() {
            self.release(source.plane.bytes());
            return Ok(Plane::empty());
        }
        let mut images = Images::new(source, &filter.primitives, frame);
        for (index, primitive) in filter.primitives.iter().enumerate() {
            let target = spans.results[index];
            let mut image = if target.is_empty() {
                Image {
                    plane: Plane::empty(),
                    space: primitive.space,
                }
            } else {
                // The result, and each input it reads.
                let count = 1 + inputs(&primitive.kind).len() as u64;
                self.spend(count * target.area())?;
                self.primitive(primitive, index, target, &mut images)?
            };
            for p in image.plane.values_mut() {
                let a = fraction(p[3]);
                *p = [
                    fraction(p[0]).min(a),
                    fraction(p[1]).min(a),
                    fraction(p[2]).min(a),
                    a,
                ];
            }
            images.held.push(Some(image));
            self.free(&mut images, index);
        }
        let last = images.held.pop().flatten();
        let mut image = last.expect("the last result, which no primitive frees");
        for p in image.plane.values_mut() {
            *p = convert(*p, image.space, self.space);
        }
        Ok(image.plane)
    }

    /// Frees the images primitive `index` is the last to read. O(i) for i
    /// images.
    fn free(&mut self, images: &mut Images, index: usize) {
        for &image in &images.frees[index] {
            if let Some(image) = images.held.get_mut(image).and_then(Option::take) {
                self.release(image.plane.bytes());
            }
        }
    }

    /// The colours of `reader` over `window`, their bytes charged. O(p)
    /// for its p pixels.
    fn read(&mut self, reader: Reader, window: Bounds) -> Result<Plane<Pixel>, Error> {
        let mut plane = self.plane(window)?;
        if !self.draws() {
            return Ok(plane);
        }
        let held = window.intersect(&reader.window());
        for y in held.y0..held.y1 {
            let row = reader.row(y);
            for (x, p) in (held.x0..).zip(plane.span_mut(y, held.x0, held.x1)) {
                *p = row(x);
            }
        }
        Ok(plane)
    }

    /// The result of `primitive`, the `index`th, over `target`, before it
    /// is clamped. O(p) per input and pass over the p pixels.
    fn primitive(
        &mut self,
        primitive: &Primitive,
        index: usize,
        target: Bounds,
        images: &mut Images,
    ) -> Result<Image, Error> {
        let space = primitive.space;
        // An offset's or a pass's result stays in its input's space.
        let own = |images: &Images, input: Input| images.get(input).map_or(space, |i| i.space);
        Ok(match &primitive.kind {
            Kind::Blur { input, sigma } => {
                let plane = self.blur(images, index, *input, space, *sigma, target)?;
                Image { plane, space }
            }
            Kind::Offset { input, offset } => {
                let space = own(images, *input);
                let [dx, dy] = *offset;
                let reader = images.reader(*input, space);
                let mut plane = self.plane(target)?;
                for (y, pixels) in plane.rows_mut() {
                    let row = reader.row(y.saturating_sub(dy));
                    for (x, p) in (target.x0..).zip(pixels) {
                        *p = row(x.saturating_sub(dx));
                    }
                }
                Image { plane, space }
            }
            Kind::DropShadow {
                input,
                sigma,
                offset,
                color,
            } => {
                let [dx, dy] = *offset;
                let mut plane = self.read(images.reader(*input, space), target)?;
                let ink =
                    Blur::new(*sigma).ink(images.reader(*input, space).window(), images.frame);
                let shadowed = target
                    .moved([dx, dy].map(i32::saturating_neg))
                    .intersect(&ink)
                    .intersect(&images.frame);
                let shadow = self.blur(images, index, *input, space, *sigma, shadowed)?;
                let flood = convert(premultiply(*color, Space::Srgb), Space::Srgb, space);
                for (y, pixels) in plane.rows_mut() {
                    let row = shadow.row(y.saturating_sub(dy));
                    for (x, p) in (target.x0..).zip(pixels) {
                        let a = fraction(row.at(x.saturating_sub(dx))[3]);
                        *p = blend::composite(Mode::SourceOver, *p, flood.map(|v| v * a));
                    }
                }
                self.release(shadow.bytes());
                Image { plane, space }
            }
            Kind::Flood { color } => {
                let mut plane = self.plane(target)?;
                plane.values_mut().fill(premultiply(*color, Space::Srgb));
                Image {
                    plane,
                    space: Space::Srgb,
                }
            }
            Kind::Composite {
                input,
                input2,
                operator,
            } => {
                let mut plane = self.read(images.reader(*input, space), target)?;
                let reader = images.reader(*input2, space);
                combine(&mut plane, reader, |s, d| match operator {
                    Operator::Mode(mode) => blend::composite(*mode, s, d),
                    Operator::Arithmetic(k) => arithmetic(*k, s, d),
                });
                Image { plane, space }
            }
            Kind::Merge { inputs } => {
                let mut plane = self.plane(target)?;
                for input in inputs {
                    combine(&mut plane, images.reader(*input, space), |d, s| {
                        blend::composite(Mode::SourceOver, s, d)
                    });
                }
                Image { plane, space }
            }
            Kind::ColorMatrix { input, matrix } => {
                let mut plane = self.read(images.reader(*input, space), target)?;
                for p in plane.values_mut() {
                    *p = color_matrix(matrix, *p);
                }
                Image { plane, space }
            }
            Kind::Blend {
                input,
                input2,
                mode,
            } => {
                let mut plane = self.read(images.reader(*input, space), target)?;
                combine(&mut plane, images.reader(*input2, space), |s, d| {
                    blend::composite(*mode, s, d)
                });
                Image { plane, space }
            }
            Kind::Pass { input } => {
                let space = own(images, *input);
                Image {
                    plane: self.read(images.reader(*input, space), target)?,
                    space,
                }
            }
            Kind::Transparent => Image {
                plane: Plane::empty(),
                space,
            },
        })
    }

    /// The colours of `input`, in `space`, blurred by `sigma` per axis as
    /// resvg does, over `target`, once the images primitive `index` is the
    /// last to read are freed, so it reads `input` last. O(p) per pass for
    /// the p pixels the passes run over: 5 box passes per axis, or 8
    /// recursive passes per axis.
    fn blur(
        &mut self,
        images: &mut Images,
        index: usize,
        input: Input,
        space: Space,
        sigma: [f64; 2],
        target: Bounds,
    ) -> Result<Plane<Pixel>, Error> {
        let reader = images.reader(input, space);
        let window = reader.window();
        let blur = Blur::new(sigma);
        let runs = blur.runs(window, target, images.frame);
        match blur {
            Blur::None => {
                let plane = self.read(reader, target)?;
                self.free(images, index);
                Ok(plane)
            }
            Blur::Boxes([rx, ry]) => {
                let mut plane = self.read(reader, runs)?;
                self.free(images, index);
                self.spend(10 * runs.area())?;
                if self.draws() {
                    let (width, height) = (runs.width(), runs.height());
                    let (pixels, mut line) = (plane.values_mut(), Vec::new());
                    for step in 0..5 {
                        box_pass(pixels, width, height, ry[step], false, &mut line);
                        box_pass(pixels, width, height, rx[step], true, &mut line);
                    }
                }
                let bytes = plane.bytes();
                plane.crop(target);
                self.release(bytes - plane.bytes());
                Ok(plane)
            }
            Blur::Recursive(sigma) => {
                let input = self.read(reader, window.intersect(&runs))?;
                self.free(images, index);
                self.spend(16 * runs.area())?;
                let passes = runs.area() * size_of::<f64>() as u64;
                self.charge(passes)?;
                let mut plane = self.plane(target)?;
                if self.draws() {
                    iir_blur(&input, runs, sigma, &mut plane);
                }
                self.release(passes + input.bytes());
                Ok(plane)
            }
        }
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
/// runs it, of `input` over the pixels `runs`, which hold `output`'s, into
/// `output`: per axis with σ above 0, λ = σ² / 8 and ν = (1 + 2λ −
/// √(1 + 4λ)) / (2λ), four passes each way along each line, each starting
/// from the line's end sample unscaled, so zeros lie past the edges, then
/// every value scaled by (ν / λ)⁴ per blurred axis, in `f64`. O(p) per
/// pass for p pixels of `runs`.
fn iir_blur(input: &Plane<Pixel>, runs: Bounds, [sx, sy]: [f64; 2], output: &mut Plane<Pixel>) {
    const STEPS: usize = 4;
    let (width, height) = (runs.width(), runs.height());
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
        for (y, line) in (runs.y0..).zip(buffer.chunks_mut(width)) {
            let row = input.row(y);
            for (x, b) in (runs.x0..).zip(line) {
                *b = f64::from(row.at(x)[channel]);
            }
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
        let window = output.window();
        for y in window.y0..window.y1 {
            let start = (y - runs.y0) as usize * width + (window.x0 - runs.x0) as usize;
            let span = output.span_mut(y, window.x0, window.x1);
            for (b, p) in buffer[start..].iter().zip(span) {
                p[channel] = (b * scale) as f32;
            }
        }
    }
}
