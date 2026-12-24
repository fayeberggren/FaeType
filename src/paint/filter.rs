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
//! is produced in sRGB-encoded values and an offset by whole pixels keeps
//! its input's space. Results are premultiplied colour clamped to 0 to 1;
//! the last primitive's result, converted to the picture's space, is the
//! group's content.
//!
//! Blurs are Gaussian to a fifth of a step of 8 bits (`paint::blur`), and
//! offsets by a fraction of a pixel bilinear.
//!
//! Each image holds only the pixels where it may be other than transparent
//! and what reads it uses it: the pixels used of the filter's result, moved
//! by the offsets and widened by the reach of the blurs that lead to them. It
//! reads as transparent past them. Which pixels it holds changes the bits of
//! none, so the result's are the same whatever part of it is used.
//!
//! Against the picture's work limit, in whole blocks of eight pixels, each
//! primitive charges its result's pixels once for the result and once for each
//! input, mixing two under a blend mode counting as a group's composite does,
//! and moving one by a fraction of a pixel once for each of the up to four
//! images it adds; a blur one more for each four sums of nine values it takes;
//! and an image converted into another space once. Each image held charges its
//! bytes against the memory limit until its last reader has run, which may make
//! its result in it, and a blur those it works in while it does.

use super::blend::Mode;
use super::blur::{Blur, Pass};
use super::canvas::Canvas;
use super::gradient::convert;
use super::pixels::{Block, Plane, worked};
use super::plan::painted;
use super::{Bounds, Color, Error, Pixel, Space, fraction, premultiply};
use crate::simd::Kernel;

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

impl Input {
    /// Where the image it names is among those of [`Images`].
    fn image(self) -> Option<usize> {
        match self {
            Input::Source | Input::SourceAlpha => Some(0),
            Input::Result(i) => i.checked_add(1),
        }
    }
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
    /// `feOffset`, in device pixels.
    Offset { input: Input, offset: [f64; 2] },
    /// `feDropShadow`: the input over its alpha blurred, offset, and
    /// filled with a straight sRGB-encoded colour whose alpha includes
    /// `flood-opacity`.
    DropShadow {
        input: Input,
        sigma: [f64; 2],
        offset: [f64; 2],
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
    /// Transparent black, which holds no pixels.
    Transparent,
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

impl Filter {
    /// The pixels of its source that those `used` of its result come from,
    /// each `[x0, y0, x1, y1]`: no others change any of them. O(p + i) for p
    /// primitives and their i inputs.
    pub(crate) fn source(&self, used: [i32; 4]) -> [i32; 4] {
        let region = Bounds::new(self.region);
        self.spans(region, Bounds::new(used)).source.edges()
    }

    /// The pixels its result may paint, for a source that paints `ink`, each
    /// `[x0, y0, x1, y1]`. O(p + i) for p primitives and their i inputs.
    pub(crate) fn painted(&self, ink: [i32; 4]) -> [i32; 4] {
        self.ink(Bounds::new(ink)).edges()
    }

    /// How many inputs its primitives have in all. O(p + i) for p primitives
    /// and their i inputs.
    pub(super) fn inputs(&self) -> usize {
        let count = |primitive: &Primitive| inputs(&primitive.kind).len();
        self.primitives.iter().map(count).sum()
    }

    /// The pixels its images hold for the pixels `used` of its result, of a
    /// source that paints `ink`. O(p + i) for p primitives and their i
    /// inputs.
    pub(super) fn spans(&self, ink: Bounds, used: Bounds) -> Spans {
        let mut spans = self.backward(used, &self.inks(ink));
        spans.source = spans.source.intersect(&ink);
        spans
    }

    /// The pixels its result may paint, of a source that paints `ink`.
    /// O(p + i) for p primitives and their i inputs.
    pub(super) fn ink(&self, ink: Bounds) -> Bounds {
        self.inks(ink).pop().unwrap_or_default()
    }

    /// The pixels each primitive's result may paint, of a source that paints
    /// `ink`. O(p + i) for p primitives and their i inputs.
    fn inks(&self, ink: Bounds) -> Vec<Bounds> {
        let region = Bounds::new(self.region);
        let ink = ink.intersect(&region);
        let mut inks: Vec<Bounds> = Vec::with_capacity(self.primitives.len());
        for primitive in &self.primitives {
            let of = |input: &Input| match input {
                Input::Source | Input::SourceAlpha => ink,
                Input::Result(i) => inks.get(*i).copied().unwrap_or_default(),
            };
            let clear = [0.0; 4];
            let painted = match &primitive.kind {
                Kind::Blur { input, sigma } => Blur::new(*sigma).around(of(input)),
                Kind::Offset { input, offset } => onto(of(input), *offset),
                Kind::DropShadow {
                    input,
                    sigma,
                    offset,
                    ..
                } => {
                    let shadow = Blur::new(*sigma).around(of(input));
                    of(input).union(&onto(shadow.intersect(&region), *offset))
                }
                Kind::Flood { .. } => region,
                Kind::Composite {
                    input,
                    input2,
                    operator,
                } => match operator {
                    Operator::Mode(mode) => painted(*mode, of(input), of(input2)),
                    Operator::Arithmetic(k) if arithmetic(*k, clear, clear) == clear => {
                        of(input).union(&of(input2))
                    }
                    Operator::Arithmetic(_) => region,
                },
                Kind::Merge { inputs } => inputs
                    .iter()
                    .fold(Bounds::EMPTY, |all, input| all.union(&of(input))),
                Kind::ColorMatrix { input, matrix } if color_matrix(matrix, clear) == clear => {
                    of(input)
                }
                Kind::ColorMatrix { .. } => region,
                Kind::Blend {
                    input,
                    input2,
                    mode,
                } => painted(*mode, of(input), of(input2)),
                Kind::Pass { input } => of(input),
                Kind::Transparent => Bounds::EMPTY,
            };
            inks.push(
                painted
                    .intersect(&Bounds::new(primitive.subregion))
                    .intersect(&region),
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
                Kind::Blur { input, sigma } => read(input, Blur::new(*sigma).around(target)),
                Kind::Offset { input, offset } => read(input, under(target, *offset)),
                Kind::DropShadow {
                    input,
                    sigma,
                    offset,
                    ..
                } => {
                    read(input, target);
                    read(input, Blur::new(*sigma).around(under(target, *offset)));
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
    plane: Plane<Block>,
    space: Space,
}

/// The images alive while a filter runs: the source, then each primitive's
/// result, `None` once its last reader has run.
struct Images<'a> {
    filter: &'a Filter,
    held: Vec<Option<Image>>,
    /// The images each primitive is the last to read.
    frees: Vec<Vec<usize>>,
}

/// An image as a primitive reads it: none as transparent, and maybe only its
/// alpha, with black colour.
#[derive(Clone, Copy, Debug)]
struct Reader<'a> {
    plane: Option<&'a Plane<Block>>,
    alpha: bool,
}

impl Reader<'_> {
    /// Its row at `y`, as the eight colours from each `x` on. O(1), and for
    /// each eight.
    fn row(&self, y: i32) -> impl Fn(i32) -> Block + '_ {
        let row = self.plane.map(|plane| plane.row(y));
        move |x| match &row {
            Some(row) if self.alpha => row.from(x).map(|[.., a]| [0.0, 0.0, 0.0, a]),
            Some(row) => row.from(x),
            None => Block::default(),
        }
    }
}

impl Images<'_> {
    /// The images `filter` starts from. O(p + i) for its p primitives and
    /// their i inputs.
    fn new(source: Image, filter: &Filter) -> Images<'_> {
        let primitives = &filter.primitives;
        // Each image's last reader, a result's its own primitive when none
        // reads it; the last result is kept.
        let count = primitives.len();
        let mut last: Vec<usize> = (0..=count).map(|image| image.saturating_sub(1)).collect();
        for (index, primitive) in primitives.iter().enumerate() {
            let read = inputs(&primitive.kind).into_iter().filter_map(Input::image);
            for image in read.filter(|&image| image <= index) {
                last[image] = index;
            }
        }
        let mut frees = vec![Vec::new(); count];
        for (image, &reader) in last[..count].iter().enumerate() {
            frees[reader].push(image);
        }
        Images {
            filter,
            held: vec![Some(source)],
            frees,
        }
    }

    /// The image `input` names, `None` for one that reads as transparent.
    fn get(&self, input: Input) -> Option<&Image> {
        self.held.get(input.image()?)?.as_ref()
    }

    /// The image whose colours `input` reads, `None` for an alpha alone.
    fn colors_mut(&mut self, input: Input) -> Option<&mut Image> {
        let index = (input != Input::SourceAlpha).then(|| input.image())??;
        self.held.get_mut(index)?.as_mut()
    }

    fn reader(&self, input: Input) -> Reader<'_> {
        Reader {
            plane: self.get(input).map(|image| &image.plane),
            alpha: input == Input::SourceAlpha,
        }
    }
}

impl Canvas {
    /// Runs `filter` on `source`, the group's content in the
    /// picture's `space`, whose bytes are charged, and returns the filtered
    /// content, its bytes charged instead, each image over its pixels of
    /// `spans`; unless it draws, only charging what they take, and the pixel
    /// operations. O(Σ p) for each primitive's p pixels, a blur's those it
    /// reads and gives, or O(n + i) for the n primitives and their i inputs
    /// not to draw.
    pub(super) fn run_filter(
        &mut self,
        filter: &Filter,
        spans: &Spans,
        source: Plane<Block>,
        space: Space,
    ) -> Result<Plane<Block>, Error> {
        let source = Image {
            plane: source,
            space,
        };
        if filter.primitives.is_empty() {
            self.release(source.plane.bytes());
            return Ok(Plane::default());
        }
        let mut images = Images::new(source, filter);
        for (index, primitive) in filter.primitives.iter().enumerate() {
            // Also for a result that is not used here, so that what else reads
            // the images reads the same bits wherever it is. An offset by
            // whole pixels and a pass keep their input's space.
            let keeps = match primitive.kind {
                Kind::Offset { offset, .. } => steps(offset).count() == 1,
                Kind::Pass { .. } => true,
                _ => false,
            };
            if !keeps {
                for input in inputs(&primitive.kind) {
                    if let Some(image) = images.colors_mut(input) {
                        self.convert(image, primitive.space)?;
                    }
                }
            }
            let target = spans.results[index];
            let mut image = if target.is_empty() {
                Image {
                    plane: Plane::default(),
                    space: primitive.space,
                }
            } else {
                // Mixing its inputs into its result, up to four times one that
                // moves by a fraction of a pixel, and reading each.
                let mix = match primitive.kind {
                    Kind::Blend { mode, .. } => mode.work(),
                    Kind::Offset { offset, .. } | Kind::DropShadow { offset, .. } => {
                        steps(offset).count() as u64
                    }
                    _ => 1,
                };
                let count = mix + inputs(&primitive.kind).len() as u64;
                self.work.spend(worked(&target).saturating_mul(count))?;
                self.primitive(&mut images, index, target)?
            };
            let clamped = |[r, g, b, a]: Pixel| {
                let a = fraction(a);
                [
                    fraction(r).min(a),
                    fraction(g).min(a),
                    fraction(b).min(a),
                    a,
                ]
            };
            image.plane.map(|_| |_, block| block.map(clamped));
            images.held.push(Some(image));
            self.free(&mut images, index);
        }
        let last = images.held.pop().flatten();
        let mut image = last.expect("the last result, which no primitive frees");
        self.convert(&mut image, space)?;
        Ok(image.plane)
    }

    /// Converts `image` into `space`. O(p) for its p pixels.
    fn convert(&mut self, image: &mut Image, space: Space) -> Result<(), Error> {
        if image.space != space {
            self.work.spend(worked(&image.plane.window()))?;
            let from = std::mem::replace(&mut image.space, space);
            image
                .plane
                .map(|_| move |_, block| convert(block, from, space));
        }
        Ok(())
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

    /// The colours that primitive `index` reads as `input` over `window`, to
    /// make its result of, their bytes charged: the image itself where that
    /// holds the same pixels and is not read again, else a copy. O(p) for its
    /// p pixels.
    fn own(
        &mut self,
        images: &mut Images,
        index: usize,
        input: Input,
        window: Bounds,
    ) -> Result<Plane<Block>, Error> {
        let reads = inputs(&images.filter.primitives[index].kind);
        let times = reads.iter().filter(|read| read.image() == input.image());
        let mut freed = images.frees[index].iter();
        if let Some(&image) = freed.find(|&&image| Some(image) == input.image())
            && times.count() == 1
            && input != Input::SourceAlpha
            && let Some(own) = images.held[image].take_if(|own| own.plane.window() == window)
        {
            return Ok(own.plane);
        }
        self.read(images.reader(input), window)
    }

    /// The colours of `reader` over `window`, their bytes charged. O(p)
    /// for its p pixels.
    fn read(&mut self, reader: Reader, window: Bounds) -> Result<Plane<Block>, Error> {
        let mut plane = self.plane(window)?;
        combine(&mut plane, reader, |_, p| p);
        Ok(plane)
    }

    /// The colours of `reader` over `window` once moved by `offset`, their
    /// bytes charged. O(p) for its p pixels.
    fn moved(
        &mut self,
        reader: Reader,
        offset: [f64; 2],
        window: Bounds,
    ) -> Result<Plane<Block>, Error> {
        let mut plane = self.plane(window)?;
        for ([dx, dy], share) in steps(offset) {
            let add = move |sum: Pixel, p: Pixel| std::array::from_fn(|c| sum[c] + p[c] * share);
            plane.map(|y| {
                let row = reader.row(y.saturating_sub(dy));
                move |x, sum| sum.zip(&row(x.saturating_sub(dx)), add)
            });
        }
        Ok(plane)
    }

    /// The result of primitive `index` of `images`' filter over `target`,
    /// before it is clamped. O(p) for each input over the p pixels.
    fn primitive(
        &mut self,
        images: &mut Images,
        index: usize,
        target: Bounds,
    ) -> Result<Image, Error> {
        let filter = images.filter;
        let primitive = &filter.primitives[index];
        let space = match primitive.kind {
            Kind::Offset { input, .. } | Kind::Pass { input } => images
                .get(input)
                .map_or(primitive.space, |image| image.space),
            Kind::Flood { .. } => Space::Srgb,
            _ => primitive.space,
        };
        let plane = match &primitive.kind {
            Kind::Blur { input, sigma } => self.blur(images.reader(*input), *sigma, target)?,
            Kind::Offset { input, offset } => self.moved(images.reader(*input), *offset, target)?,
            Kind::DropShadow {
                input,
                sigma,
                offset,
                color,
            } => {
                let shadowed = under(target, *offset).intersect(&Bounds::new(filter.region));
                let reader = images.reader(*input);
                let alpha = Reader {
                    alpha: true,
                    ..reader
                };
                let mut shadow = self.blur(alpha, *sigma, shadowed)?;
                let flood = premultiply(*color, space);
                shadow.map(|_| |_, block| block.map(|[.., a]| flood.map(|v| v * fraction(a))));
                let below = Reader {
                    plane: Some(&shadow),
                    alpha: false,
                };
                let mut plane = self.moved(below, *offset, target)?;
                combine(&mut plane, reader, |below, p| {
                    p.onto(&below, Mode::SourceOver)
                });
                self.release(shadow.bytes());
                plane
            }
            Kind::Flood { color } => {
                let mut plane = self.plane(target)?;
                let color = Block::splat(premultiply(*color, space));
                plane.map(|_| move |_, _| color);
                plane
            }
            Kind::Composite {
                input,
                input2,
                operator,
            } => {
                let mut plane = self.own(images, index, *input, target)?;
                combine(&mut plane, images.reader(*input2), |s, d| match operator {
                    Operator::Mode(mode) => s.onto(&d, *mode),
                    Operator::Arithmetic(k) => s.zip(&d, |s, d| arithmetic(*k, s, d)),
                });
                plane
            }
            Kind::Merge { inputs } => {
                let mut plane = self.plane(target)?;
                for input in inputs {
                    let over = |d, s: Block| s.onto(&d, Mode::SourceOver);
                    combine(&mut plane, images.reader(*input), over);
                }
                plane
            }
            Kind::ColorMatrix { input, matrix } => {
                let mut plane = self.own(images, index, *input, target)?;
                plane.map(|_| |_, block| block.map(|p| color_matrix(matrix, p)));
                plane
            }
            Kind::Blend {
                input,
                input2,
                mode,
            } => {
                let mut plane = self.own(images, index, *input, target)?;
                combine(&mut plane, images.reader(*input2), |s, d| s.onto(&d, *mode));
                plane
            }
            Kind::Pass { input } => self.own(images, index, *input, target)?,
            Kind::Transparent => Plane::default(),
        };
        Ok(Image { plane, space })
    }

    /// `reader`'s pixels blurred by `sigma`, over those of `target` in its
    /// reach, their bytes charged. It leaves anything in the result's blocks
    /// past its sides. O(p) for the p pixels read and given.
    fn blur(
        &mut self,
        reader: Reader,
        sigma: [f64; 2],
        target: Bounds,
    ) -> Result<Plane<Block>, Error> {
        let blur = Blur::new(sigma);
        if blur.is_none() {
            return self.read(reader, target);
        }
        let Some(input) = reader.plane else {
            return Ok(Plane::default());
        };
        let target = blur.around(input.window()).intersect(&target);
        let mut result = self.plane(target)?;
        if !target.is_empty() {
            let components = if reader.alpha { 3..4 } else { 0..4 };
            let ink = blur.around(target).intersect(&input.window());
            let pass = Pass::new(blur, components, ink, target);
            self.work.spend(pass.operations())?;
            self.charge(pass.bytes())?;
            if self.draws {
                pass.run(Kernel::chosen(), input, &mut result);
            }
            self.release(pass.bytes());
        }
        Ok(result)
    }
}

/// Sets each block of `plane` to `mix` of it and of `reader`'s there. O(p)
/// for its p pixels.
fn combine(plane: &mut Plane<Block>, reader: Reader, mix: impl Fn(Block, Block) -> Block) {
    let mix = &mix;
    plane.map(|y| {
        let row = reader.row(y);
        move |x, block| mix(block, row(x))
    });
}

/// The whole offsets next to `offset`, two along an axis on which it lies
/// between them, each with the share of a colour that moves by it, greater the
/// nearer it is. The shares sum to 1. NaN moves nothing. O(1).
fn steps(offset: [f64; 2]) -> impl Iterator<Item = ([i32; 2], f32)> {
    let [x, y] = offset.map(|v| {
        let past = fraction((v - v.floor()) as f32);
        let whole = v.floor() as i32;
        [(whole, 1.0 - past), (whole.saturating_add(1), past)]
    });
    let across = move |(y, down): (i32, f32)| x.map(|(x, right)| ([x, y], right * down));
    y.into_iter()
        .flat_map(across)
        .filter(|(_, share)| *share > 0.0)
}

/// The pixels that those of `bounds` show in once moved by `offset`. O(1).
fn onto(bounds: Bounds, offset: [f64; 2]) -> Bounds {
    let moved = steps(offset).map(|(by, _)| bounds.moved(by));
    moved.fold(Bounds::EMPTY, |all, moved| all.union(&moved))
}

/// The pixels that show in those of `bounds` once moved by `offset`. O(1).
fn under(bounds: Bounds, offset: [f64; 2]) -> Bounds {
    let moved = steps(offset).map(|(by, _)| bounds.moved(by.map(i32::saturating_neg)));
    moved.fold(Bounds::EMPTY, |all, moved| all.union(&moved))
}

/// The inputs `kind` reads. O(inputs).
pub(crate) fn inputs(kind: &Kind) -> Vec<Input> {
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
