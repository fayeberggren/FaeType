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
//! The images are made together, from top to bottom and a few rows at a time.
//! Each is ahead of what reads it by the rows that this needs past its
//! own: a blur its reach, an offset what it moves by. And each holds only the rows
//! that something still reads. So a filter takes memory for its width, not its height.
//!
//! Against the picture's work limit, in whole blocks of eight pixels, each
//! primitive charges its result's pixels once for the result and once for each
//! input, mixing two under a blend mode counting as a group's composite does,
//! and moving one by a fraction of a pixel once for each of the up to four
//! images it adds; a blur one more for each four sums of nine values it takes;
//! and an image converted into another space once. Against the memory limit it
//! charges the most rows that its images hold at once, and what its blurs work in.

use super::blend::Mode;
use std::ops::Range;

use super::blur::{After, Blur, Blurring, Pass};
use super::gradient::convert;
use super::pixels::{Block, CLEAR, LANES, lanes, worked};
use super::plan::painted;
use super::tiles::{COLUMNS, Pixels, Place, ROWS, Tiles, places};
use super::{BAND, Bounds, Color, Error, Pixel, Space, fraction, premultiply};
use crate::simd::{Kernel, Task};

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
    /// Where the image it names is among the source and the results.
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

impl Filter {
    /// The pixels of its source that those `used` of its result come from,
    /// each `[x0, y0, x1, y1]`: no others change any of them. O(p + i) for p
    /// primitives and their i inputs.
    pub(crate) fn source(&self, used: [i32; 4]) -> [i32; 4] {
        let region = Bounds::new(self.region);
        self.spans(region, Bounds::new(used))[0].edges()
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
    /// source that paints `ink`: the source's, and each primitive's result's, those
    /// where it may be other than transparent and what reads it uses it. O(p + i) for p
    /// primitives and their i inputs.
    pub(super) fn spans(&self, ink: Bounds, used: Bounds) -> Vec<Bounds> {
        let mut spans = self.backward(used, &self.inks(ink));
        spans[0] = spans[0].intersect(&ink);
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
    /// from, the source's and each primitive's among those of `within`. O(p + i) for p
    /// primitives and their i inputs.
    fn backward(&self, used: Bounds, within: &[Bounds]) -> Vec<Bounds> {
        let mut spans = vec![Bounds::EMPTY; self.primitives.len() + 1];
        if let Some(last) = spans[1..].last_mut() {
            *last = used;
        }
        for (index, primitive) in self.primitives.iter().enumerate().rev() {
            let target = spans[index + 1].intersect(&within[index]);
            spans[index + 1] = target;
            if target.is_empty() {
                continue;
            }
            let mut read = |input: &Input, bounds: Bounds| {
                if let Some(image) = input.image().filter(|&image| image <= index) {
                    spans[image] = spans[image].union(&bounds);
                }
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

/// The images a filter makes of some pixels, in an order in which each reads those
/// before it, the group's content first. All are made together, a few rows at a time.
#[derive(Debug)]
pub(super) struct Flow<'a> {
    nodes: Vec<Node<'a>>,
    reads: Vec<Read>,
    /// The first row that anything asks for, a multiple of [`ROWS`].
    start: i64,
}

/// One of the images.
#[derive(Debug)]
struct Node<'a> {
    /// The pixels it holds; it is transparent past them.
    window: Bounds,
    space: Space,
    does: Does<'a>,
    /// Those of the flow's reads that it does.
    reads: Range<usize>,
    /// `[ahead, kept]`: how many rows past those asked for it is made, and from which
    /// on it is still read then, both multiples of [`ROWS`]; `None` where nothing
    /// reads it.
    live: Option<[i64; 2]>,
    /// The last node that reads this image, 0 if none.
    last: usize,
}

impl Node<'_> {
    /// Whether no row of it is read in a later step. O(1).
    fn once(&self, at: usize, last: usize, whole: bool) -> bool {
        at < last && !(at == 0 && whole) && self.live.is_some_and(|[ahead, kept]| ahead == kept)
    }
}

/// An image that another is made of: none reads as transparent.
#[derive(Clone, Copy, Debug)]
struct Read {
    image: Option<usize>,
    /// Whether only its alpha is read, with black colour.
    alpha: bool,
    /// How far it is moved.
    by: [i32; 2],
}

/// What makes the pixels of an image, of those that it reads.
#[derive(Debug)]
enum Does<'a> {
    /// The group draws them.
    Source,
    /// All are of this colour.
    Fill(Pixel),
    /// A blur, and what it takes.
    Blur(Pass, After),
    /// Each composited onto those before it.
    Merge,
    /// The sum of these parts of each.
    Sum(Vec<f32>),
    /// The part of this colour that the alpha is.
    Tint(Pixel),
    /// The first onto the second.
    Onto(Mode),
    /// `feComposite`'s arithmetic operator of both.
    Arithmetic([f32; 4]),
    Matrix(&'a [f32; 20]),
    /// Each converted from the space of the one read.
    Convert(Space),
}

impl<'a> Flow<'a> {
    /// What `filter` does over the pixels `spans` of its images ([`Filter::spans`]), for
    /// a group and its layer below in `space`; and the pixel operations it takes. `None`
    /// where the result is empty. O(p + i) for its p primitives and their i inputs.
    pub fn new(filter: &'a Filter, spans: &[Bounds], space: Space) -> (Option<Flow<'a>>, u64) {
        let mut making = Making {
            flow: Flow {
                nodes: Vec::with_capacity(spans.len()),
                reads: Vec::new(),
                start: 0,
            },
            others: Vec::new(),
            work: 0,
        };
        let source = making.node(spans[0], space, Does::Source, &[]);
        let mut images = vec![Some(source)];
        for (primitive, &target) in filter.primitives.iter().zip(&spans[1..]) {
            let image = if target.is_empty() {
                None
            } else {
                making.primitive(filter, primitive, target, &images)
            };
            images.push(image);
        }
        let last = images.last().copied().flatten();
        let last = last
            .filter(|_| images.len() > 1)
            .map(|last| making.converted(last, space));
        let Making { mut flow, work, .. } = making;
        let Some(last) = last else {
            return (None, work);
        };
        flow.nodes.truncate(last + 1);
        flow.plan();
        (Some(flow), work)
    }

    /// Finds how far each image is ahead of the last, which nothing is, and which of
    /// its rows are kept. O(n + r) for n images and r reads.
    fn plan(&mut self) {
        let side = ROWS as i64;
        let floor = |row: i64| row.div_euclid(side) * side;
        let ceil = |row: i64| floor(row.saturating_add(side - 1));
        if let Some(last) = self.nodes.last_mut() {
            last.live = Some([0, 0]);
        }
        for at in (0..self.nodes.len()).rev() {
            let (before, after) = self.nodes.split_at_mut(at);
            let node = &after[0];
            let Some([ahead, _]) = node.live else {
                continue;
            };
            // A blur reads each row once, those that it needs.
            let past = match &node.does {
                Does::Blur(pass, _) => i64::from(pass.past()),
                _ => 0,
            };
            for read in &self.reads[node.reads.clone()] {
                let Some(image) = read.image else {
                    continue;
                };
                let row = ahead
                    .saturating_sub(i64::from(read.by[1]))
                    .saturating_add(past);
                let image = &mut before[image];
                image.last = image.last.max(at);
                image.live = Some(match image.live {
                    None => [ceil(row), floor(row)],
                    Some([ahead, kept]) => [ahead.max(ceil(row)), kept.min(floor(row))],
                });
            }
        }
        let first = self.nodes.iter().filter_map(|node| {
            let [ahead, _] = node.live?;
            (!node.window.is_empty()).then(|| i64::from(node.window.y0).saturating_sub(ahead))
        });
        self.start = floor(first.min().unwrap_or(0));
    }

    /// The pixels of its result, all others being transparent. O(1).
    pub fn window(&self) -> Bounds {
        self.nodes.last().map_or(Bounds::EMPTY, |node| node.window)
    }

    /// The pixels of the group's content that it reads. O(1).
    pub fn source(&self) -> Bounds {
        let source = &self.nodes[0];
        if source.live.is_none() {
            Bounds::EMPTY
        } else {
            source.window
        }
    }

    /// The most bytes that its images take, and its blurs work in, with all rows of the
    /// source at once if `whole`. O(n) for its n images.
    pub fn bytes(&self, whole: bool) -> u64 {
        let last = self.nodes.len().saturating_sub(1);
        let tiles = |at: usize, node: &Node, [ahead, kept]: [i64; 2]| {
            let [across, down] = places(&node.window);
            let rows = (BAND as i64).saturating_add(ahead.saturating_sub(kept));
            let rows = (rows / ROWS as i64).saturating_add(1) as u64;
            let rows = if whole && at == 0 {
                down.len() as u64
            } else {
                (down.len() as u64).min(rows)
            };
            (across.len() as u64)
                .saturating_mul(rows)
                .saturating_mul(size_of::<Pixels>() as u64)
        };
        let (mut kept, mut live, mut peak) = (0_u64, 0_u64, 0_u64);
        let mut freed = vec![0_u64; self.nodes.len()];
        for (at, node) in self.nodes.iter().enumerate() {
            let Some(range) = node.live else {
                continue;
            };
            if let Does::Blur(pass, _) = &node.does {
                kept = kept.saturating_add(pass.bytes());
            }
            let bytes = tiles(at, node, range);
            if node.once(at, last, whole) {
                live = live.saturating_add(bytes);
                peak = peak.max(live);
                if node.last > at {
                    freed[node.last] = freed[node.last].saturating_add(bytes);
                } else {
                    live = live.saturating_sub(bytes);
                }
            } else {
                kept = kept.saturating_add(bytes);
            }
            live = live.saturating_sub(freed[at]);
        }
        kept.saturating_add(peak)
    }
}

/// A [`Flow`] being made.
struct Making<'a> {
    flow: Flow<'a>,
    /// For each image, the one that has it in the other space, once something reads it
    /// there.
    others: Vec<Option<usize>>,
    work: u64,
}

impl<'a> Making<'a> {
    /// Adds an image of the pixels `window`; its place among all. O(r) for its r reads.
    fn node(&mut self, window: Bounds, space: Space, does: Does<'a>, reads: &[Read]) -> usize {
        let first = self.flow.reads.len();
        self.flow.reads.extend(reads);
        self.flow.nodes.push(Node {
            window,
            space,
            does,
            reads: first..first + reads.len(),
            live: None,
            last: 0,
        });
        self.others.push(None);
        self.flow.nodes.len() - 1
    }

    /// The image `image` in `space`. O(1).
    fn converted(&mut self, image: usize, space: Space) -> usize {
        let &Node {
            window, space: own, ..
        } = &self.flow.nodes[image];
        if own == space {
            return image;
        }
        if let Some(other) = self.others[image] {
            return other;
        }
        self.work = self.work.saturating_add(worked(&window));
        let read = Read {
            image: Some(image),
            alpha: false,
            by: [0; 2],
        };
        let other = self.node(window, space, Does::Convert(own), &[read]);
        self.others[image] = Some(other);
        other
    }

    /// The result of `primitive` of `filter` over the pixels `target`, made of
    /// `images`, the source and each result before it; `None` where it is empty. O(i)
    /// for its i inputs.
    fn primitive(
        &mut self,
        filter: &Filter,
        primitive: &'a Primitive,
        target: Bounds,
        images: &[Option<usize>],
    ) -> Option<usize> {
        // Mixing its inputs into its result, up to four times one that moves by a
        // fraction of a pixel, and reading each.
        let (mix, keeps) = match primitive.kind {
            Kind::Blend { mode, .. } => (mode.work(), false),
            Kind::Offset { offset, .. } => {
                let steps = steps(offset).count() as u64;
                (steps, steps == 1)
            }
            Kind::DropShadow { offset, .. } => (steps(offset).count() as u64, false),
            Kind::Pass { .. } => (1, true),
            _ => (1, false),
        };
        let count = mix + inputs(&primitive.kind).len() as u64;
        self.work = (self.work).saturating_add(worked(&target).saturating_mul(count));
        // An offset by whole pixels and a pass keep their input's space.
        let mut read = |input: Input| {
            let image = input.image().and_then(|image| *images.get(image)?);
            let alpha = input == Input::SourceAlpha;
            let keeps = alpha || keeps;
            Read {
                image: image.map(|image| match keeps {
                    true => image,
                    false => self.converted(image, primitive.space),
                }),
                alpha,
                by: [0; 2],
            }
        };
        let (does, reads) = match &primitive.kind {
            Kind::Blur { input, sigma } => {
                let from = read(*input);
                return self.blur(from, *sigma, target, primitive.space, After::Clamp);
            }
            Kind::Offset { input, offset } => {
                let from = read(*input);
                let space = from.image.map(|image| self.flow.nodes[image].space);
                return self.moved(from, *offset, target, space.unwrap_or(primitive.space));
            }
            Kind::DropShadow {
                input,
                sigma,
                offset,
                color,
            } => {
                let from = read(*input);
                let alpha = Read {
                    alpha: true,
                    ..from
                };
                let shadowed = under(target, *offset).intersect(&Bounds::new(filter.region));
                let tint = After::Tint(premultiply(*color, primitive.space));
                let blurred = self.blur(alpha, *sigma, shadowed, primitive.space, tint);
                let shadow = Read {
                    image: blurred,
                    alpha: false,
                    by: [0; 2],
                };
                let below = match whole(*offset) {
                    Some(by) => Read { by, ..shadow },
                    None => {
                        let around = blurred.map(|image| self.flow.nodes[image].window);
                        let around = onto(around.unwrap_or_default(), *offset);
                        let window = around.intersect(&target);
                        let image = self.moved(shadow, *offset, window, primitive.space);
                        Read { image, ..shadow }
                    }
                };
                (Does::Merge, vec![below, from])
            }
            Kind::Flood { color } => {
                let color = premultiply(*color, Space::Srgb);
                return Some(self.node(target, Space::Srgb, Does::Fill(color), &[]));
            }
            Kind::Composite {
                input,
                input2,
                operator,
            } => {
                let does = match operator {
                    Operator::Mode(mode) => Does::Onto(*mode),
                    Operator::Arithmetic(k) => Does::Arithmetic(*k),
                };
                (does, vec![read(*input), read(*input2)])
            }
            Kind::Blend {
                input,
                input2,
                mode,
            } => (Does::Onto(*mode), vec![read(*input), read(*input2)]),
            Kind::Merge { inputs } => {
                let reads = inputs.iter().map(|input| read(*input));
                (Does::Merge, reads.collect())
            }
            Kind::ColorMatrix { input, matrix } => (Does::Matrix(matrix), vec![read(*input)]),
            Kind::Pass { input } => {
                let from = read(*input);
                let space = from.image.map(|image| self.flow.nodes[image].space);
                return self.moved(from, [0.0; 2], target, space.unwrap_or(primitive.space));
            }
            Kind::Transparent => return None,
        };
        Some(self.node(target, primitive.space, does, &reads))
    }

    /// The image of `read` moved by `offset`, over the pixels `target`. O(1).
    fn moved(
        &mut self,
        read: Read,
        offset: [f64; 2],
        target: Bounds,
        space: Space,
    ) -> Option<usize> {
        if target.is_empty() {
            return None;
        }
        if let Some(by) = whole(offset) {
            return Some(self.node(target, space, Does::Merge, &[Read { by, ..read }]));
        }
        let reads: Vec<Read> = steps(offset).map(|(by, _)| Read { by, ..read }).collect();
        let shares = steps(offset).map(|(_, share)| share).collect();
        Some(self.node(target, space, Does::Sum(shares), &reads))
    }

    /// The image of `read` blurred by `sigma`, over the pixels of `target` in its
    /// reach. O(1).
    fn blur(
        &mut self,
        read: Read,
        sigma: [f64; 2],
        target: Bounds,
        space: Space,
        after: After,
    ) -> Option<usize> {
        let (blur, window) = (Blur::new(sigma), self.flow.nodes[read.image?].window);
        let target = blur.around(window).intersect(&target);
        if target.is_empty() {
            return None;
        }
        if blur.is_none() {
            let does = match after {
                After::Tint(color) => Does::Tint(color),
                _ => Does::Merge,
            };
            return Some(self.node(target, space, does, &[read]));
        }
        let components = if read.alpha { 3..4 } else { 0..4 };
        let ink = blur.around(target).intersect(&window);
        let pass = Pass::new(blur, components, ink, target);
        self.work = self.work.saturating_add(pass.operations());
        Some(self.node(target, space, Does::Blur(pass, after), &[read]))
    }
}

/// The images of a [`Flow`] while their rows come and go.
#[derive(Debug)]
pub(super) struct Running<'a> {
    images: Vec<Tiles<'a>>,
    /// The first row of tiles past those each image has held.
    ends: Vec<i32>,
    /// Tiles freed once read only in the step that made them.
    spare: Vec<Tiles<'a>>,
    /// Those that are blurs.
    blurs: Vec<Option<Box<Blurring>>>,
    /// The rows of the result before it are made.
    y: i64,
}

impl<'a> Running<'a> {
    /// The images of `flow` without any rows. O(n + w) for its n images, and the w
    /// columns that blurs read and write.
    pub fn new(flow: &Flow) -> Running<'a> {
        let image = |node: &Node| {
            let mut tiles = Tiles::default();
            tiles.begin(node.window);
            tiles
        };
        let end = |node: &Node| places(&node.window)[1].start;
        let blur = |node: &Node| match &node.does {
            Does::Blur(pass, after) if node.live.is_some() => {
                Some(Box::new(Blurring::new(pass.clone(), *after)))
            }
            _ => None,
        };
        Running {
            images: flow.nodes.iter().map(image).collect(),
            ends: flow.nodes.iter().map(end).collect(),
            spare: Vec::new(),
            blurs: flow.nodes.iter().map(blur).collect(),
            y: flow.start,
        }
    }

    /// The result of `flow` in `rows`, past those it was asked for before. `draw` draws
    /// the group's content on its image in the rows it is given, all of them at once if
    /// `whole`. O(p) for the p pixels that the images make on the way there, and for the
    /// drawing.
    pub fn run(
        &mut self,
        flow: &Flow<'a>,
        rows: Range<i32>,
        whole: bool,
        mut draw: impl FnMut(&mut Tiles<'a>, Bounds) -> Result<(), Error>,
    ) -> Result<&mut Tiles<'a>, Error> {
        let side = ROWS as i64;
        let last = flow.nodes.len() - 1;
        let rows_end = i64::from(rows.end);
        while self.y < rows_end {
            let done = self.y;
            // Past the rows with which nothing is made, and no further than asked for but
            // for the rest of a row of tiles.
            let from = self.next(flow).max(done).div_euclid(side) * side;
            let to = ((rows_end - 1).div_euclid(side) + 1) * side;
            self.y = from.saturating_add(BAND as i64).min(to);
            for (at, node) in flow.nodes.iter().enumerate() {
                let Some([ahead, kept]) = node.live else {
                    continue;
                };
                if node.once(at, last, whole) {
                    let mut tiles = self.spare.pop().unwrap_or_default();
                    tiles.resume(node.window, self.ends[at]);
                    self.images[at] = tiles;
                }
                let start = if at == last {
                    i64::from(rows.start)
                } else {
                    done.saturating_add(kept)
                };
                let end = if at == 0 && whole {
                    i64::from(i32::MAX)
                } else {
                    self.y.saturating_add(ahead)
                };
                let (before, images) = self.images.split_at_mut(at);
                let image = &mut images[0];
                let start_tile = start
                    .div_euclid(side)
                    .clamp(i64::from(i32::MIN), i64::from(i32::MAX))
                    as i32;
                let end_pixel = end.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
                let new = image.flow(start_tile, end_pixel);
                self.ends[at] = image.down_end();
                let reads = &flow.reads[node.reads.clone()];
                if let Some(blur) = &mut self.blurs[at] {
                    if let Some(from) = reads[0].image {
                        blur.run(Kernel::chosen(), &before[from], image, end);
                    }
                } else if !new.is_empty() {
                    if matches!(node.does, Does::Source) {
                        let part = Bounds {
                            y0: node.window.y0.max(new.start * ROWS as i32),
                            y1: node.window.y1.min(new.end.saturating_mul(ROWS as i32)),
                            ..node.window
                        };
                        draw(image, part)?;
                        image.settle(new);
                    } else {
                        Kernel::chosen().run(Points {
                            node,
                            reads,
                            before,
                            image,
                            rows: new,
                        });
                    }
                }
                for read in reads {
                    if let Some(i) = read.image
                        && flow.nodes[i].last == at
                        && flow.nodes[i].once(i, last, whole)
                        && !self.images[i].window().is_empty()
                    {
                        let mut tiles = std::mem::take(&mut self.images[i]);
                        tiles.reset(Bounds::EMPTY);
                        self.spare.push(tiles);
                    }
                }
            }
        }
        Ok(&mut self.images[last])
    }

    /// The row of the result with which something is next made or read. O(n) for its n
    /// images.
    fn next(&self, flow: &Flow) -> i64 {
        let next = |((node, &end), blur): ((&Node, &i32), &Option<Box<Blurring>>)| {
            let [ahead, _] = node.live?;
            let made = i64::from(end) * ROWS as i64;
            let own = if made < i64::from(node.window.y1) {
                made
            } else {
                i64::MAX
            };
            let read = blur.as_ref().map_or(i64::MAX, |blur| blur.next());
            Some(own.min(read).saturating_sub(ahead))
        };
        let nodes = flow.nodes.iter().zip(&self.ends).zip(&self.blurs);
        nodes.filter_map(next).min().unwrap_or(i64::MAX)
    }
}

/// Makes the tiles of an image that has its pixels of those of others alone. O(p r)
/// for their p pixels and r reads.
struct Points<'r, 'a> {
    node: &'r Node<'a>,
    reads: &'r [Read],
    before: &'r [Tiles<'a>],
    image: &'r mut Tiles<'a>,
    /// The rows of tiles.
    rows: Range<i32>,
}

impl Task for Points<'_, '_> {
    #[inline(always)]
    fn run(self) {
        let [across, _] = places(&self.node.window);
        for y in self.rows.clone() {
            for x in across.clone() {
                let mut own = [CLEAR; COLUMNS * ROWS];
                let count = self.tile([x, y], &mut own);
                self.image.put([x, y], &mut own, count);
            }
        }
    }
}

impl Points<'_, '_> {
    /// Makes the first blocks of `own` those of a tile; how many there are: one where
    /// all are like it. O(r) for r reads.
    #[inline(always)]
    fn tile(&self, place: Place, own: &mut Pixels) -> usize {
        let mut moved = [[CLEAR; COLUMNS * ROWS]; 2];
        let [first, second] = &mut moved;
        let mut count = 1;
        match &self.node.does {
            Does::Source | Does::Blur(..) => return 1,
            Does::Fill(color) => own[0] = Block::splat(*color),
            Does::Merge => {
                for read in self.reads {
                    let from = read.look(self.before, place, first);
                    count = spread(own, count, from.len());
                    for i in 0..count {
                        let from = &from[i & (from.len() - 1)];
                        if !from.is_clear() {
                            own[i].cover(from, &[255; LANES]);
                        }
                    }
                }
            }
            Does::Sum(shares) => {
                for (read, share) in self.reads.iter().zip(shares) {
                    let from = read.look(self.before, place, first);
                    count = spread(own, count, from.len());
                    for i in 0..count {
                        let (sum, from) = (own[i].0, &from[i & (from.len() - 1)].0);
                        own[i] = Block::of(|c| lanes(|i| sum[c][i] + from[c][i] * share));
                    }
                }
            }
            Does::Onto(mode) => {
                let above = self.reads[0].look(self.before, place, first);
                let below = self.reads[1].look(self.before, place, second);
                count = above.len().max(below.len());
                for i in 0..count {
                    let below = &below[i & (below.len() - 1)];
                    own[i] = above[i & (above.len() - 1)].onto(below, *mode);
                }
            }
            Does::Arithmetic(k) => {
                let above = self.reads[0].look(self.before, place, first);
                let below = self.reads[1].look(self.before, place, second);
                count = above.len().max(below.len());
                for i in 0..count {
                    let below = &below[i & (below.len() - 1)];
                    own[i] = above[i & (above.len() - 1)].zip(below, |s, d| arithmetic(*k, s, d));
                }
            }
            Does::Matrix(matrix) => {
                let from = self.reads[0].look(self.before, place, first);
                count = from.len();
                for i in 0..count {
                    own[i] = from[i].map(|p| color_matrix(matrix, p));
                }
            }
            Does::Tint(color) => {
                let from = self.reads[0].look(self.before, place, first);
                for i in 0..from.len() {
                    own[i] = from[i].tinted(color);
                }
                return from.len();
            }
            Does::Convert(space) => {
                let from = self.reads[0].look(self.before, place, first);
                for i in 0..from.len() {
                    // Dearer than the comparison, and shapes are mostly flat.
                    if i > 0 && from[i].same(&from[i - 1]) {
                        own[i] = own[i - 1];
                    } else if !from[i].is_clear() {
                        own[i] = convert(from[i], *space, self.node.space);
                    }
                }
                return from.len();
            }
        }
        for own in &mut own[..count] {
            if !own.is_clear() {
                *own = own.clamped();
            }
        }
        count
    }
}

/// Has the first `count` blocks of `own`, one or all, become as many as `more` are, if
/// it are more; how many there are then. O(1).
#[inline(always)]
fn spread(own: &mut Pixels, count: usize, more: usize) -> usize {
    if count < more {
        *own = [own[0]; COLUMNS * ROWS];
    }
    count.max(more)
}

impl Read {
    /// The blocks it reads for a tile, one where all are like it, maybe put in `own`.
    /// O(1).
    #[inline(always)]
    fn look<'r>(&self, images: &'r [Tiles], place: Place, own: &'r mut Pixels) -> &'r [Block] {
        let Some(image) = self.image.map(|image| &images[image]) else {
            own[0] = CLEAR;
            return &own[..1];
        };
        if self.by == [0; 2] && !self.alpha {
            return image.look(place, &mut own[0]);
        }
        let count = image.moved(place, self.by, own);
        if self.alpha {
            for block in &mut own[..count] {
                block.0[..3].fill([0.0; LANES]);
            }
        }
        &own[..count]
    }
}

/// `offset` if it is of whole pixels. O(1).
fn whole(offset: [f64; 2]) -> Option<[i32; 2]> {
    let mut steps = steps(offset);
    let (by, _) = steps.next()?;
    steps.next().is_none().then_some(by)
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
#[inline(always)]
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
#[inline(always)]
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
