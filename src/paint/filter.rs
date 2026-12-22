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
//! A region too large to run whole (`runs_whole`) is cut to the part the
//! pixels used come from: those, moved by the offsets and widened by the
//! blurs that lead to them, and each blur's passes run only over the pixels
//! that far around those it gives. The result differs from the whole
//! region's by rounding alone: the coverage of edges crossing the cut, the
//! last bits of a blur's `f64` sums. A primitive that divides by the alpha,
//! as a colour matrix does, or cuts it off can make that visible in pixels
//! a box blur leaves all but transparent, where its sums over other pixels
//! round to another alpha, or to none.
//!
//! Against the picture's work limit, in whole blocks of eight pixels, each
//! primitive charges its result's pixels once for the result and once for each
//! input, mixing two under a blend mode counting as a group's composite does; a
//! blur those its passes run over, 10 times for boxes and 16 times for
//! recursive passes; and an image converted into another space 4 times. Each
//! image held charges its bytes against the memory limit until its last reader
//! has run, and a box blur its sums and rows while it runs.

use super::blend::Mode;
use super::canvas::Canvas;
use super::pixels::{Block, LANES, Plane, blocks, worked};
use super::plan::painted;
use super::{Bounds, Color, Error, MAX_SIDE, MEMORY, Pixel, Space, fraction, premultiply};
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

/// The most bytes an image takes over a region that runs whole: those of
/// 819.196 pixels, so five fit [`MEMORY`], as a primitive of two inputs takes
/// beside the source and a result kept for later, and a box blur's scratch
/// too.
const WHOLE: u64 = (MEMORY - Lines::size(MAX_SIDE as usize)) / 5;

/// The pixel operations of converting a pixel between linear light and
/// sRGB-encoded values, whose three powers take 380 instructions: with 4,
/// each takes about what the heaviest of a primitive do.
const CONVERSION: u64 = 4;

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

    /// How far along each axis the pixels lie that give a pixel its value,
    /// and that one gives theirs: past it a box blur's result is 0, and a
    /// recursive blur's rounds to 0 ([`tail`]). O(1).
    fn reach(&self) -> [i32; 2] {
        match self {
            Blur::None => [0; 2],
            Blur::Boxes(radii) => radii.map(|radii| {
                let sum: usize = radii.iter().sum();
                i32::try_from(sum).unwrap_or(i32::MAX)
            }),
            Blur::Recursive(sigma) => sigma.map(tail),
        }
    }

    /// The pixels it may paint of an input that paints `ink`, which are
    /// also those of its input that `ink` of its result comes from. O(1).
    fn around(&self, ink: Bounds) -> Bounds {
        let [x, y] = self.reach();
        if ink.is_empty() {
            return Bounds::EMPTY;
        }
        spanning(
            [ink.x0.saturating_sub(x), ink.x1.saturating_add(x)],
            [ink.y0.saturating_sub(y), ink.y1.saturating_add(y)],
        )
    }

    /// The pixels of its input that `target`'s come from bit for bit: along
    /// an axis it blurs, those before them too for boxes, whose running
    /// sums start with the line and round by what they passed, and the
    /// whole line for recursive passes. O(1).
    fn lines(&self, target: Bounds) -> Bounds {
        let around = self.around(target);
        let [x, y] = self.reach();
        let axis = |reach: i32, [from, to]: [i32; 2]| match self {
            _ if reach == 0 => [from, to],
            Blur::Recursive(_) => [i32::MIN, i32::MAX],
            _ => [i32::MIN, to],
        };
        if target.is_empty() {
            return Bounds::EMPTY;
        }
        spanning(
            axis(x, [around.x0, around.x1]),
            axis(y, [around.y0, around.y1]),
        )
    }

    /// The pixels its passes run over to give those of `target`, which it
    /// may paint, of an input held over `input`: those `target` comes from,
    /// bit for bit when `whole` is set, within `frame`; but for whole
    /// recursive passes, from where the blurred input starts to where it
    /// ends. O(1).
    fn runs(&self, input: Bounds, target: Bounds, frame: Bounds, whole: bool) -> Bounds {
        let runs = match self {
            Blur::Recursive(_) if whole && !input.is_empty() => self.lines(target),
            _ if whole => self.lines(target).intersect(&self.around(input)),
            _ => self.around(target).intersect(&self.around(input)),
        };
        runs.intersect(&frame).union(&target)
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

/// Whether a filter over `region`, of a picture drawn at `size`, runs over
/// all of it: at most [`MAX_SIDE`] a side, 4 s² pixels, for s the size's
/// [`work_size`](crate::raster::work_size), and [`WHOLE`] an image. O(1).
pub(crate) fn runs_whole(region: [i32; 4], size: f32) -> bool {
    let region = Bounds::new(region);
    let s = crate::raster::work_size(size);
    region.width().max(region.height()) <= MAX_SIDE as usize
        && region.area() <= 4 * s * s
        && Plane::<Block>::size(&region) <= WHOLE
}

impl Filter {
    /// The pixels it runs over in a picture drawn at `size` that uses the
    /// pixels `used` of its result, `[x0, y0, x1, y1]`: its region, or,
    /// where that is too large ([`runs_whole`]), the part of it that
    /// `used` comes from. O(p + i) for p primitives and their i inputs.
    pub(crate) fn frame(&self, used: [i32; 4], size: f32) -> [i32; 4] {
        if runs_whole(self.region, size) {
            self.region
        } else {
            self.reach(Bounds::new(used)).edges()
        }
    }

    /// The pixels a picture drawn at `size` counts its result over, for a
    /// source that paints `source`, each `[x0, y0, x1, y1]`: those it may
    /// paint where its region is cut, but its region where that runs whole
    /// ([`runs_whole`]), so that the clips and masks around it round their
    /// coverage at its side. O(p + i) for p primitives and their i inputs.
    pub(crate) fn extent(&self, source: [i32; 4], size: f32) -> [i32; 4] {
        if runs_whole(self.region, size) {
            return self.region;
        }
        let region = Bounds::new(self.region);
        let source = Bounds::new(source).intersect(&region);
        self.ink(source, region).edges()
    }

    /// The pixels of its region that `used` of its result comes from:
    /// those, and all its primitives read for them, by its offsets and its
    /// blurs' reach. O(p + i) for p primitives and their i inputs.
    fn reach(&self, used: Bounds) -> Bounds {
        let region = Bounds::new(self.region);
        let within: Vec<Bounds> = self
            .primitives
            .iter()
            .map(|primitive| Bounds::new(primitive.subregion).intersect(&region))
            .collect();
        let used = used.intersect(&region);
        let mut blurred = Bounds::EMPTY;
        let spans = self.backward(used, &within, |blur, target| {
            // Its passes carry values past the pixels its input paints and
            // back.
            let around = blur.around(target);
            blurred = blurred.union(&around);
            around
        });
        let all = spans.results.iter().fold(used, |all, b| all.union(b));
        all.union(&spans.source).union(&blurred).intersect(&region)
    }

    /// How many inputs its primitives have in all. O(p + i) for p primitives
    /// and their i inputs.
    pub(super) fn inputs(&self) -> usize {
        let count = |primitive: &Primitive| inputs(&primitive.kind).len();
        self.primitives.iter().map(count).sum()
    }

    /// Whether running over `frame` is running over its whole region. O(1).
    fn is_whole(&self, frame: Bounds) -> bool {
        frame == Bounds::new(self.region)
    }

    /// The pixels its images hold for the pixels `used` of its result, run
    /// over `frame`, of a source that paints `ink`. O(p + i) for p
    /// primitives and their i inputs.
    pub(super) fn spans(&self, ink: Bounds, used: Bounds, frame: Bounds) -> Spans {
        let inks = self.inks(ink, frame);
        let reads = if self.is_whole(frame) {
            Blur::lines
        } else {
            Blur::around
        };
        let mut spans = self.backward(used, &inks, reads);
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
                Kind::Blur { input, sigma } => Blur::new(*sigma).around(of(input)),
                Kind::Offset { input, offset } => of(input).moved(*offset),
                Kind::DropShadow {
                    input,
                    sigma,
                    offset,
                    ..
                } => {
                    let shadow = Blur::new(*sigma).around(of(input));
                    of(input).union(&shadow.intersect(&frame).moved(*offset))
                }
                Kind::Flood { .. } => frame,
                Kind::Composite {
                    input,
                    input2,
                    operator,
                } => match operator {
                    Operator::Mode(mode) => painted(*mode, of(input), of(input2)),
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
                } => painted(*mode, of(input), of(input2)),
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
    /// from, each primitive's among those of `within`, where `reads` gives
    /// the pixels of a blur's input that some of its result come from.
    /// O(p + i) for p primitives and their i inputs.
    fn backward(
        &self,
        used: Bounds,
        within: &[Bounds],
        mut reads: impl FnMut(&Blur, Bounds) -> Bounds,
    ) -> Spans {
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
                Kind::Blur { input, sigma } => read(input, reads(&Blur::new(*sigma), target)),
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
                    read(input, reads(&Blur::new(*sigma), shadow));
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
struct Images {
    held: Vec<Option<Image>>,
    /// The images each primitive is the last to read.
    frees: Vec<Vec<usize>>,
    /// The pixels the filter runs over, transparent past them, and whether
    /// they are its whole region.
    frame: Bounds,
    whole: bool,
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

    /// The pixel operations of converting its colours over `window`. O(1).
    fn conversion(&self, window: Bounds) -> u64 {
        match self.image {
            Some(image) if !self.alpha && image.space != self.space => {
                CONVERSION * worked(&window.intersect(&image.plane.window()))
            }
            _ => 0,
        }
    }

    /// Its row at `y`, as the eight colours from each `x` on. O(1), and for
    /// each eight.
    fn row(&self, y: i32) -> impl Fn(i32) -> Block + '_ {
        let row = self.image.map(|image| (image.plane.row(y), image.space));
        move |x| match &row {
            Some((row, _)) if self.alpha => row.from(x).map(|[.., a]| [0.0, 0.0, 0.0, a]),
            Some((row, space)) if *space == self.space => row.from(x),
            Some((row, space)) => row.from(x).map(|p| convert(p, *space, self.space)),
            None => Block::default(),
        }
    }
}

impl Images {
    /// The images `filter` starts from, run over `frame`. O(p + i) for its
    /// p primitives and their i inputs.
    fn new(source: Image, filter: &Filter, frame: Bounds) -> Images {
        let primitives = &filter.primitives;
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
            whole: filter.is_whole(frame),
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

impl Canvas {
    /// Runs `filter` over `frame` on `source`, the group's content in the
    /// picture's `space`, whose bytes are charged, and returns the filtered
    /// content, its bytes charged instead, each image over its pixels of
    /// `spans`; unless it draws, only charging what they take, and the pixel
    /// operations. O(Σ primitives' pixel operations), each O(p) for the p
    /// pixels it gives, a blur O(p) per pass for those it runs over, or O(n +
    /// i) for its n primitives and their i inputs not to draw.
    pub(super) fn run_filter(
        &mut self,
        filter: &Filter,
        spans: &Spans,
        source: Plane<Block>,
        frame: Bounds,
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
        let mut images = Images::new(source, filter, frame);
        for (index, primitive) in filter.primitives.iter().enumerate() {
            let target = spans.results[index];
            let mut image = if target.is_empty() {
                Image {
                    plane: Plane::default(),
                    space: primitive.space,
                }
            } else {
                // Mixing its inputs into its result, and reading each.
                let mix = match primitive.kind {
                    Kind::Blend { mode, .. } => mode.work(),
                    _ => 1,
                };
                let count = mix + inputs(&primitive.kind).len() as u64;
                self.spend(count * worked(&target))?;
                self.primitive(primitive, index, target, &mut images)?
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
        if image.space != space {
            self.spend(CONVERSION * worked(&image.plane.window()))?;
            let from = image.space;
            image
                .plane
                .map(|_| move |_, block| block.map(|p| convert(p, from, space)));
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

    /// Sets each block of `plane` to `mix` of it and of `reader`'s there. O(p)
    /// for its p pixels.
    fn combine(
        &mut self,
        plane: &mut Plane<Block>,
        reader: Reader,
        mix: impl Fn(Block, Block) -> Block,
    ) -> Result<(), Error> {
        self.spend(reader.conversion(plane.window()))?;
        let mix = &mix;
        plane.map(|y| {
            let row = reader.row(y);
            move |x, block| mix(block, row(x))
        });
        Ok(())
    }

    /// The colours of `reader` over `window`, their bytes charged. O(p)
    /// for its p pixels.
    fn read(&mut self, reader: Reader, window: Bounds) -> Result<Plane<Block>, Error> {
        let mut plane = self.plane(window)?;
        self.combine(&mut plane, reader, |_, p| p)?;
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
                plane.map(|y| {
                    let row = reader.row(y.saturating_sub(dy));
                    move |x, _| row(x.saturating_sub(dx))
                });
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
                let ink = Blur::new(*sigma).around(images.reader(*input, space).window());
                let shadowed = target
                    .moved([dx, dy].map(i32::saturating_neg))
                    .intersect(&ink)
                    .intersect(&images.frame);
                let shadow = self.blur(images, index, *input, space, *sigma, shadowed)?;
                let flood = convert(premultiply(*color, Space::Srgb), Space::Srgb, space);
                plane.map(|y| {
                    let row = shadow.row(y.saturating_sub(dy));
                    move |x, block| {
                        let shadow = row.from(x.saturating_sub(dx));
                        let shadow = shadow.map(|[.., a]| flood.map(|v| v * fraction(a)));
                        block.onto(&shadow, Mode::SourceOver)
                    }
                });
                self.release(shadow.bytes());
                Image { plane, space }
            }
            Kind::Flood { color } => {
                let mut plane = self.plane(target)?;
                let color = Block::splat(premultiply(*color, Space::Srgb));
                plane.map(|_| move |_, _| color);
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
                self.combine(&mut plane, reader, |s, d| match operator {
                    Operator::Mode(mode) => s.onto(&d, *mode),
                    Operator::Arithmetic(k) => s.zip(&d, |s, d| arithmetic(*k, s, d)),
                })?;
                Image { plane, space }
            }
            Kind::Merge { inputs } => {
                let mut plane = self.plane(target)?;
                for input in inputs {
                    self.combine(&mut plane, images.reader(*input, space), |d, s| {
                        s.onto(&d, Mode::SourceOver)
                    })?;
                }
                Image { plane, space }
            }
            Kind::ColorMatrix { input, matrix } => {
                let mut plane = self.read(images.reader(*input, space), target)?;
                plane.map(|_| |_, block| block.map(|p| color_matrix(matrix, p)));
                Image { plane, space }
            }
            Kind::Blend {
                input,
                input2,
                mode,
            } => {
                let mut plane = self.read(images.reader(*input, space), target)?;
                self.combine(&mut plane, images.reader(*input2, space), |s, d| {
                    s.onto(&d, *mode)
                })?;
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
                plane: Plane::default(),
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
    ) -> Result<Plane<Block>, Error> {
        let reader = images.reader(input, space);
        let window = reader.window();
        let blur = Blur::new(sigma);
        let runs = blur.runs(window, target, images.frame, images.whole);
        match blur {
            Blur::None => {
                let plane = self.read(reader, target)?;
                self.free(images, index);
                Ok(plane)
            }
            Blur::Boxes([rx, ry]) => {
                let mut plane = self.read(reader, runs)?;
                self.free(images, index);
                self.spend(10 * worked(&runs))?;
                let places = runs.height().max(blocks(&runs).len() * LANES);
                let scratch = Lines::size(places);
                self.charge(scratch)?;
                if self.draws {
                    let mut lines = Lines::new(places);
                    for step in 0..5 {
                        box_pass(&mut plane, ry[step], false, &mut lines);
                        box_pass(&mut plane, rx[step], true, &mut lines);
                    }
                }
                let bytes = plane.bytes();
                plane.crop(target);
                self.release(bytes - plane.bytes() + scratch);
                Ok(plane)
            }
            Blur::Recursive(sigma) => {
                let input = self.read(reader, window.intersect(&runs))?;
                self.free(images, index);
                self.spend(16 * worked(&runs))?;
                let passes = runs.area() * size_of::<f64>() as u64;
                self.charge(passes)?;
                let mut plane = self.plane(target)?;
                if self.draws {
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

/// Eight lines of a plane, side by side: a block of their pixels at each
/// place along them, and the sums of those up to each.
struct Lines {
    pixels: Vec<Block>,
    sums: Vec<Sums>,
}

type Sums = [[f64; LANES]; 4];

/// One box blur of `radius` along rows (`horizontal`) or columns of
/// `plane`, zeros outside, each output the mean of the
/// 2 × radius + 1 pixels centred on it. O(p) for p pixels.
fn box_pass(plane: &mut Plane<Block>, radius: usize, horizontal: bool, lines: &mut Lines) {
    let window = plane.window();
    if radius == 0 || window.is_empty() {
        return;
    }
    let skip = window.x0.rem_euclid(LANES as i32) as usize;
    let values = plane.values_mut();
    let blocks = values.len() / window.height();
    if !horizontal {
        for column in 0..blocks {
            lines.pixels.clear();
            let pixels = values[column..].iter().step_by(blocks);
            lines.pixels.extend(pixels);
            lines.blur(radius);
            let pixels = values[column..].iter_mut().step_by(blocks);
            pixels.zip(&lines.pixels).for_each(|(to, from)| *to = *from);
        }
        return;
    }
    for rows in values.chunks_mut(LANES * blocks) {
        lines.pixels.clear();
        for at in 0..blocks {
            let row = |lane| rows.get(lane * blocks + at).copied().unwrap_or_default();
            let places = turned(&std::array::from_fn(row));
            lines.pixels.extend_from_slice(&places);
        }
        lines.blur(radius);
        // Past the window it stays transparent.
        lines.pixels[..skip].fill(Block::default());
        lines.pixels[skip + window.width()..].fill(Block::default());
        for (at, places) in lines.pixels.as_chunks().0.iter().enumerate() {
            for (row, block) in rows.chunks_mut(blocks).zip(&turned(places)) {
                row[at] = *block;
            }
        }
    }
}

/// The blocks whose pixel `i` is that of the `i`th of `blocks`: rows as
/// columns, and back. O(1).
fn turned(blocks: &[Block; LANES]) -> [Block; LANES] {
    use std::array::from_fn;
    from_fn(|i| Block(from_fn(|c| from_fn(|lane| blocks[lane].0[c][i]))))
}

impl Lines {
    /// Room for lines of `places` blocks. O(1).
    fn new(places: usize) -> Lines {
        Lines {
            pixels: Vec::with_capacity(places),
            sums: Vec::with_capacity(places + 1),
        }
    }

    /// The bytes that room takes. O(1).
    const fn size(places: usize) -> u64 {
        (places * size_of::<Block>() + (places + 1) * size_of::<Sums>()) as u64
    }

    /// [`box_pass`] along these lines. O(n) for their n pixels.
    fn blur(&mut self, radius: usize) {
        let mut total: Sums = [[0.0; LANES]; 4];
        self.sums.clear();
        self.sums.push(total);
        for block in &self.pixels {
            let values = block.0.as_flattened().iter();
            for (total, value) in total.as_flattened_mut().iter_mut().zip(values) {
                *total += f64::from(*value);
            }
            self.sums.push(total);
        }
        let scale = 1.0 / (2 * radius + 1) as f64;
        let length = self.pixels.len();
        for (i, block) in self.pixels.iter_mut().enumerate() {
            let low = &self.sums[i.saturating_sub(radius)];
            let high = &self.sums[(i + radius + 1).min(length)];
            let mean = |c: usize, lane: usize| ((high[c][lane] - low[c][lane]) * scale) as f32;
            block.0 = std::array::from_fn(|c| std::array::from_fn(|lane| mean(c, lane)));
        }
    }
}

/// The passes each way of a recursive blur along each line.
const STEPS: usize = 4;

/// λ = σ² / 8 and ν = (1 + 2λ − √(1 + 4λ)) / (2λ) of a recursive blur of
/// σ above 0, whose passes add to each value ν times the one before. O(1).
fn recursion(sigma: f64) -> (f64, f64) {
    let lambda = sigma * sigma / (2.0 * STEPS as f64);
    let nu = (1.0 + 2.0 * lambda - (1.0 + 4.0 * lambda).sqrt()) / (2.0 * lambda);
    (lambda, nu)
}

/// How far from a pixel a recursive blur of a σ below 2, 0 for none, can
/// read or carry anything its `f32` result shows.
///
/// A primitive that divides by the alpha, as a colour matrix does, shows
/// any alpha an `f32` holds, so all that reaches 2⁻¹⁵⁰, half the least,
/// counts, to the last bit of its `f64`: 2⁻²⁰³. Values are at most 1, and
/// carrying one a pixel weighs it by ν, so what the four passes of one
/// direction carry d pixels or more adds up to at most ν^d Σ C(d + 3, j),
/// j from 0 to 3, which is below 2¹⁹ ν^d for d to 128. Two directions
/// along two axes leave out below 2²¹ ν^d, and this d, at most 118, makes
/// that 2⁻²⁰³. O(1).
fn tail(sigma: f64) -> i32 {
    if sigma == 0.0 {
        return 0;
    }
    let (_, nu) = recursion(sigma);
    (224.0 / -nu.log2()).ceil() as i32
}

/// Alvarez and Mazorra's recursive Gaussian of σ per axis, as resvg 0.50
/// runs it, of `input` over the pixels `runs`, which hold `output`'s, into
/// `output`: per axis with σ above 0, [`STEPS`] passes each way along each
/// line ([`recursion`]), each starting from the line's end sample unscaled,
/// so zeros lie past the edges, then every value scaled by (ν / λ)⁴ per
/// blurred axis, in `f64`. O(p) per pass for p pixels of `runs`.
fn iir_blur(input: &Plane<Block>, runs: Bounds, [sx, sy]: [f64; 2], output: &mut Plane<Block>) {
    let (width, height) = (runs.width(), runs.height());
    if width == 0 || height == 0 {
        return;
    }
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
            let (lambda, nu) = recursion(sx);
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
            let (lambda, nu) = recursion(sy);
            let carry = |from: &[f64], to: &mut [f64]| {
                for (to, from) in to.iter_mut().zip(from) {
                    *to += nu * from;
                }
            };
            for _ in 0..STEPS {
                for y in 1..height {
                    let (above, row) = buffer[(y - 1) * width..].split_at_mut(width);
                    carry(above, row);
                }
                for y in (1..height).rev() {
                    let (above, row) = buffer[(y - 1) * width..].split_at_mut(width);
                    carry(&row[..width], above);
                }
            }
            scale *= (nu / lambda).powi(STEPS as i32);
        }
        let window = output.window();
        let skip = window.x0.rem_euclid(LANES as i32) as usize;
        for y in window.y0..window.y1 {
            let start = (y - runs.y0) as usize * width + (window.x0 - runs.x0) as usize;
            let row = output.span_mut(y, &window).iter_mut();
            let values = row.flat_map(|block| &mut block.0[channel]).skip(skip);
            for (value, b) in values.zip(&buffer[start..][..window.width()]) {
                *value = (b * scale) as f32;
            }
        }
    }
}
