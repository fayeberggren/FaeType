//! The paint pipeline (`docs/design.md`, Paint pipeline): COLR paint
//! graphs, COLRv0 layers, and SVG documents compile to one list of
//! [`Op`]s, which [`execute`] runs on the CPU into an RGBA8 picture.
//!
//! An op fills a coverage [`Shape`] ([`crate::raster::edges`]) with a
//! [`Paint`], composited source-over; or pushes a [`Group`], whose content draws into its own
//! transparent layer until the matching pop composites it onto the layer
//! below with its opacity, its [`Mode`], its clip, and an optional mask,
//! whose content an [`Op::Mask`] starts. A group with a [`Filter`] draws
//! where the filter's region is and its result reads it ([`filter`]),
//! whatever its parent's extent, and its content is replaced by the
//! filter's result first. Opacity
//! multiplies the group's content; the clip's coverage and the mask's
//! values limit where the composite takes effect, blending the backdrop
//! toward the composited result, so outside the clip even a clearing mode
//! leaves the backdrop as it was.
//!
//! Layers hold premultiplied `f32` colour in the picture's [`Space`]:
//! linear light for COLR, whose composites and blends compute in linear
//! light, or sRGB-encoded values for SVG, whose groups composite in them.
//! A layer holds only the pixels its content may paint and the layers
//! below use, of the rows drawn at once, from the first op that draws into
//! it until its composite, and reads as transparent past them; the picture
//! is the one layers over all of it would give. Paints are sampled at pixel centres. The finished
//! picture is written in the atlas encoding ([`Picture`]).
//!
//! Limits: groups nest at most [`MAX_DEPTH`] deep; a picture is at most
//! [`MAX_SIDE`] pixels a side, and an image drawn for it, and the shapes a
//! filter reads around either, [`WIDEST`]; and the layers alive at once and the
//! images the ops draw total at most [`MEMORY`] and [`image_memory`] bytes,
//! the picture's own surface not counted, nor as much of the surface of an
//! image drawn for it ([`Drawing`]), in each of the at most 64 parts it
//! draws in ([`execute`]), where encoded ones take turns as that needs
//! ([`Images`]); and the picture takes at most [`max_work`] of the size the
//! caller draws at in pixel operations, its own surface's pixels among them.
//! Passing a limit abandons the picture with an [`Error`], which the
//! caller maps to its fallback. Cost O(ops × covered pixels).

pub mod blend;
mod blur;
mod draw;
pub mod filter;
mod fused;
pub mod gradient;
pub mod image;
mod pixels;
mod plan;
mod stream;
#[cfg(test)]
mod tests;
mod texture;
mod tiles;
mod tracer;

use std::fmt;
use std::sync::Arc;

pub use blend::Mode;
pub use filter::Filter;
pub use gradient::{
    ColorLine, Extend, ImagePaint, Interpolation, Linear, Radial, Stop, Sweep, premultiply,
};
pub use image::{Drawing, Image, Images, image_memory, max_image};

pub use crate::geometry::{Affine, IDENTITY, apply, invert, multiply};
pub(crate) use crate::image::color::fraction;
pub use crate::raster::edges::Shape;

use crate::image::Size;
pub(crate) use crate::image::pixels::Form;
use crate::image::pixels::Pixel;
use crate::raster::Raster;
use crate::raster::edges::Drawer;
use crate::stroke::StrokeStyle;
pub(crate) use draw::PaintScratch;
use draw::draw;
use image::Bytes;
use plan::Plan;
pub(crate) use stream::Stream;
use tiles::Tiles;
pub(crate) use tracer::{Traced, Tracer, Within};

/// The deepest groups nest.
pub const MAX_DEPTH: usize = 64;

/// The widest and tallest picture: the decoders' 4.096 pixels.
pub const MAX_SIDE: u32 = crate::image::MAX_DIMENSION;

/// The widest pixels a shape rasterises in. Two things pass a picture's own:
/// what a filter reads around it, and an image drawn for it ([`Drawing`]), of
/// which it shows up to √2 times its side
/// under a rotation.
pub const WIDEST: u32 = 2 * MAX_SIDE;

/// The device pixels of the picture of a glyph that paints within `[x0, y0,
/// x1, y1]`, `None` when it paints none: all of them, or, along an axis where
/// they pass [`MAX_SIDE`], as many as that, those nearest `middle`, the middle
/// of the glyph's em square. O(1).
pub(crate) fn picture_area([x0, y0, x1, y1]: [f64; 4], middle: [f64; 2]) -> Option<Raster> {
    let side = f64::from(MAX_SIDE);
    // The first pixel along an axis, and how many.
    let along = |from: f64, to: f64, middle: f64| {
        let (from, to) = (from.floor(), to.ceil());
        if to - from <= side {
            return (from as i32, (to - from) as u32);
        }
        let nearest = (middle - side / 2.0).floor();
        (nearest.max(from).min(to - side) as i32, MAX_SIDE)
    };
    let (x, width) = along(x0, x1, middle[0]);
    let (y, height) = along(y0, y1, middle[1]);
    (width > 0 && height > 0).then_some(Raster {
        x,
        y,
        width,
        height,
    })
}

/// The bytes the live layers, the rows that filters hold, and the decoded
/// images of one picture may take while a part of it draws: 64 MiB, a template
/// choice. It leaves out what the shapes take: the coverage of one, a byte a
/// pixel of the rows drawn at once, and their pieces.
pub const MEMORY: u64 = 64 << 20;

/// The most pixel operations one picture may take at any size, the cap of
/// [`max_work`]: 2³¹, a template choice, 128 passes over a picture of
/// [`MAX_SIDE`]² pixels.
pub const MAX_WORK: u64 = 1 << 31;

/// The most pixel operations one picture drawn at `size` may take, counted
/// before it draws, each at most about 100 instructions with AVX2, but for
/// some over a few pixels in all and some of the picture's own surface:
///
/// - reading its ops, 32 for each and more for what they hold;
/// - for each pixel of its own surface, of a layer, of a fill without a shape,
///   and of a composite, in whole blocks of eight: 1, but 2 of a composite
///   under a blend mode;
/// - for each shape, 1 for each pixel of its bounds in such blocks, for both
///   its coverage and its colour, what its curves take ([`Shape::work`]), and 1
///   for every eight of its pieces in each band after the first;
/// - for each pixel painted, 2 more of a sweep gradient, 7 more of an image
///   that is turned or skewed, and more of a gradient that repeats or has many
///   stops;
/// - what its filters take ([`filter`]).
///
/// 2²² + 2¹⁷ s + 2⁸ s² for s its [`crate::raster::work_size`], at most
/// [`MAX_WORK`], which it reaches from 2.649 px. The floor covers a detailed
/// picture's many curves at small sizes, 2¹⁷ s the steps along them, and
/// 2⁸ s² the pixels of dozens of overlapping gradients. An SVG document adds
/// to it for each element and path segment it has ([`crate::svg`]). O(1).
pub fn max_work(size: f32) -> u64 {
    let s = crate::raster::work_size(size);
    MAX_WORK.min((1 << 22) + (1 << 17) * s + (1 << 8) * s * s)
}

/// The pixel operations a picture has taken, and the most it may.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Work {
    pub spent: u64,
    pub limit: u64,
}

impl Work {
    /// None yet of the [`max_work`] of a picture drawn at `size`. O(1).
    pub fn new(size: f32) -> Work {
        let limit = max_work(size);
        Work { spent: 0, limit }
    }

    /// None yet, and no limit. O(1).
    fn unlimited() -> Work {
        let limit = u64::MAX;
        Work { spent: 0, limit }
    }

    /// Those it may still take. O(1).
    pub fn left(&self) -> u64 {
        self.limit.saturating_sub(self.spent)
    }

    /// Takes `operations`, or none of them where they pass the limit. O(1).
    pub fn spend(&mut self, operations: u64) -> Result<(), Error> {
        if operations > self.left() {
            return Err(Error::Work);
        }
        self.spent += operations;
        Ok(())
    }
}

/// A straight (unpremultiplied) sRGB-encoded colour with alpha,
/// `[r, g, b, a]`, each on 0 to 1.
pub type Color = [f32; 4];

/// The space layers composite in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Space {
    /// Premultiplied linear light: COLR.
    Linear,
    /// Premultiplied sRGB-encoded values: SVG.
    Srgb,
}

/// What a fill draws.
#[derive(Clone, Debug, PartialEq)]
pub enum Paint {
    Solid(Color),
    Linear(Linear),
    Radial(Radial),
    Sweep(Sweep),
    Image(ImagePaint),
}

impl Paint {
    /// How many stops its gradient has. O(1).
    fn stops(&self) -> usize {
        match self {
            Paint::Solid(_) | Paint::Image(_) => 0,
            Paint::Linear(Linear { line, .. })
            | Paint::Radial(Radial { line, .. })
            | Paint::Sweep(Sweep { line, .. }) => line.stops.len(),
        }
    }

    /// Multiplies its alpha by `opacity`, unless it is an image, and gives
    /// whether it did. O(s) for its s stops.
    pub(crate) fn fade(&mut self, opacity: f32) -> bool {
        match self {
            Paint::Solid(color) => color[3] *= opacity,
            Paint::Linear(Linear { line, .. })
            | Paint::Radial(Radial { line, .. })
            | Paint::Sweep(Sweep { line, .. }) => {
                for stop in &mut line.stops {
                    stop.color[3] *= opacity;
                }
            }
            Paint::Image(_) => return false,
        }
        true
    }
}

/// How a group composites onto the layer below.
#[derive(Clone, Debug, PartialEq)]
pub struct Group {
    /// Multiplies the group's content, 0 to 1.
    pub opacity: f32,
    pub mode: Mode,
    /// Where the composite takes effect; everywhere when `None`.
    pub clip: Option<Shape>,
    /// The filter that replaces the group's content before it composites.
    pub filter: Option<Arc<Filter>>,
}

impl Group {
    /// A group of full opacity, no clip, and no filter.
    pub fn new(mode: Mode) -> Group {
        Group {
            opacity: 1.0,
            mode,
            clip: None,
            filter: None,
        }
    }
}

/// What a mask's values are.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MaskKind {
    /// Its alpha.
    Alpha,
    /// Its luminance, 0,2125 R + 0,7154 G + 0,0721 B of its
    /// unpremultiplied colour in the picture's space (SVG's
    /// `luminanceToAlpha` coefficients), times its alpha.
    Luminance,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Op {
    /// Fills `shape`, or the whole layer when `None`, with `paint`,
    /// source-over.
    Fill { shape: Option<Shape>, paint: Paint },
    /// Opens a group: the ops up to its pop draw into a new layer.
    Push(Group),
    /// Starts the mask of the innermost open group: the ops up to its pop
    /// draw the mask.
    Mask(MaskKind),
    /// Closes the innermost open group, compositing it.
    Pop,
}

/// Why a picture was abandoned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The picture passes [`MAX_SIDE`] pixels a side, or a shape that a filter
    /// reads around it twice as many across.
    Size,
    /// Groups nest deeper than [`MAX_DEPTH`].
    Depth,
    /// The live layers and images pass [`MEMORY`] in the least part.
    Memory,
    /// The picture passes its pixel-operation limit ([`Work`]).
    Work,
    /// A pop or mask without an open group, or a group left open.
    Unbalanced,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Error::Size => "picture over 4.096 pixels a side, or its filters' input over 8.192",
            Error::Depth => "groups nested deeper than 64",
            Error::Memory => "picture layers and images over their memory limit",
            Error::Work => "picture over its pixel-operation limit",
            Error::Unbalanced => "unbalanced group operations",
        })
    }
}

impl std::error::Error for Error {}

/// A finished picture in the atlas encoding: RGBA8, colour premultiplied
/// in linear light and then sRGB-encoded, `encode(decode(c) × a)`, with
/// linear alpha ([codecs](crate::image)), rows top to bottom.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Picture {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

/// Device pixels from (`x0`, `y0`) to (`x1`, `y1`), half-open; empty when
/// either side is not positive.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Bounds {
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
}

impl Bounds {
    /// `[x0, y0, x1, y1]`, [`Bounds::EMPTY`] when it holds no pixel. O(1).
    fn new([x0, y0, x1, y1]: [i32; 4]) -> Bounds {
        let bounds = Bounds { x0, y0, x1, y1 };
        if bounds.is_empty() {
            Bounds::EMPTY
        } else {
            bounds
        }
    }

    /// `[x0, y0, x1, y1]`. O(1).
    fn edges(&self) -> [i32; 4] {
        [self.x0, self.y0, self.x1, self.y1]
    }

    /// The device pixels of `area`. O(1).
    fn of(area: Raster) -> Bounds {
        Bounds::new([
            area.x,
            area.y,
            area.x
                .saturating_add(area.width.min(i32::MAX as u32) as i32),
            area.y
                .saturating_add(area.height.min(i32::MAX as u32) as i32),
        ])
    }

    /// Its pixels as a raster. O(1).
    fn raster(&self) -> Raster {
        Raster {
            x: self.x0,
            y: self.y0,
            width: self.width() as u32,
            height: self.height() as u32,
        }
    }

    const EMPTY: Bounds = Bounds {
        x0: 0,
        y0: 0,
        x1: 0,
        y1: 0,
    };

    const ALL: Bounds = Bounds {
        x0: i32::MIN,
        y0: i32::MIN,
        x1: i32::MAX,
        y1: i32::MAX,
    };

    fn is_empty(&self) -> bool {
        self.x1 <= self.x0 || self.y1 <= self.y0
    }

    fn width(&self) -> usize {
        (i64::from(self.x1) - i64::from(self.x0)).max(0) as usize
    }

    fn height(&self) -> usize {
        (i64::from(self.y1) - i64::from(self.y0)).max(0) as usize
    }

    fn area(&self) -> u64 {
        self.width() as u64 * self.height() as u64
    }

    /// Its rows above the middle one, and the rest. O(1).
    fn halves(&self) -> [Bounds; 2] {
        let middle = self.y0 + (self.height() / 2) as i32;
        let (mut top, mut bottom) = (*self, *self);
        (top.y1, bottom.y0) = (middle, middle);
        [top, bottom]
    }

    /// Its rows in bands that end [`BAND`] after the last row of tiles before them, or
    /// all of them if `whole`. O(1), and for each band.
    fn bands(self, whole: bool) -> impl Iterator<Item = Bounds> {
        let side = tiles::ROWS as i32;
        let end = move |y0: i32| {
            let end = (y0.div_euclid(side) * side).saturating_add(BAND as i32);
            if whole { self.y1 } else { self.y1.min(end) }
        };
        let band = move |y0: i32| Bounds {
            y0,
            y1: end(y0),
            ..self
        };
        let first = (!self.is_empty()).then(|| band(self.y0));
        std::iter::successors(first, move |last| {
            (last.y1 < self.y1).then(|| band(last.y1))
        })
    }

    fn intersect(&self, other: &Bounds) -> Bounds {
        Bounds::new([
            self.x0.max(other.x0),
            self.y0.max(other.y0),
            self.x1.min(other.x1),
            self.y1.min(other.y1),
        ])
    }

    /// Its pixels moved by `x` and `y`. O(1).
    fn moved(&self, [x, y]: [i32; 2]) -> Bounds {
        Bounds::new([
            self.x0.saturating_add(x),
            self.y0.saturating_add(y),
            self.x1.saturating_add(x),
            self.y1.saturating_add(y),
        ])
    }

    fn union(&self, other: &Bounds) -> Bounds {
        if self.is_empty() {
            return *other;
        }
        if other.is_empty() {
            return *self;
        }
        Bounds {
            x0: self.x0.min(other.x0),
            y0: self.y0.min(other.y0),
            x1: self.x1.max(other.x1),
            y1: self.y1.max(other.y1),
        }
    }
}

/// The most rows that a [`plan::Scene`] draws at once in bands, a multiple of a row of
/// tiles'.
const BAND: usize = 32;

/// The most times a picture is halved to draw it in parts that [`MEMORY`]
/// holds, so in at most 64: a part of a [`MAX_SIDE`] picture is then 64
/// rows, of which 16 whole layers fit, and 32 where no filter reads more
/// than a band at once. A template choice.
const MAX_HALVINGS: u32 = 6;

/// The most times as many pixel operations that an image drawn beforehand may
/// take in parts as whole, since each part reads the rows around it that its
/// filters do again. One that takes more passes the memory, so that it draws
/// from fewer pixels.
const MAX_REREADING: u64 = 3;

/// Runs `ops` into a picture of the device pixels `area`, compositing in
/// `space`, within [`max_work`] of `size` ([`prepare`]). O(as for that and for
/// [`Prepared::picture`]).
pub fn execute(ops: &[Op], area: Raster, space: Space, size: f32) -> Result<Picture, Error> {
    prepare(ops, area, space, size, Work::new(size))?.picture(Images::default())
}

/// Plans the picture that `ops` draw of the device pixels `area`, compositing
/// in `space`, and the images that draw before it: all they take is within the
/// limits once this succeeds, and none of them has drawn. Its pixel operations
/// come from `work`, of which its compilation may have taken some. `size` is
/// the size it draws at: the pixels per em of a glyph's picture, or the longer
/// side of another whole, of which `area` may be a tile. Where its layers would
/// pass [`MEMORY`], it draws in parts of whole rows, which come out alike.
/// O(n + p + min(l, limit) + f) for n ops, their shapes' p points and l lines,
/// the limit of `work`, and the f inputs of their filters' primitives, all for
/// each part that it and each image draws in.
pub fn prepare(
    ops: &[Op],
    area: Raster,
    space: Space,
    size: f32,
    mut work: Work,
) -> Result<Prepared<'_>, Error> {
    if area.width.max(area.height) > MAX_SIDE {
        return Err(Error::Size);
    }
    let parts = [(area, [0; 2])];
    let planned = Planned::new(
        ops,
        &parts,
        space,
        size,
        None,
        PlanLimits::DEFAULT,
        &mut work,
    )?;
    Ok(Prepared {
        area,
        space,
        work,
        planned,
    })
}

/// A picture that is within its limits, ready to draw ([`prepare`]).
#[derive(Debug)]
pub struct Prepared<'a> {
    area: Raster,
    space: Space,
    /// The pixel operations taken once it has drawn, and their limit.
    pub work: Work,
    planned: Planned<'a>,
}

impl Prepared<'_> {
    /// Draws the picture, its encoded images decoded into `images`, anew for
    /// each part that has no room for them all. O(ops × covered pixels), and
    /// for each part more, the rows its filters read again and O(n + p + l) for
    /// n ops and their shapes' p points and l lines; and as for
    /// [`crate::image::Encoded::decode`] for each encoded image, at most once
    /// for each fill that draws it in each part.
    pub fn picture(self, images: Images) -> Result<Picture, Error> {
        self.picture_with(images, &mut Drawer::default(), &mut PaintScratch::default())
    }

    /// Like [`Prepared::picture`], reusing `drawer` and `scratch` buffers. O(as
    /// for [`Prepared::picture`]).
    pub(crate) fn picture_with(
        self,
        images: Images,
        drawer: &mut Drawer,
        scratch: &mut PaintScratch,
    ) -> Result<Picture, Error> {
        let form = match self.space {
            Space::Linear => Form::Linear,
            Space::Srgb => Form::Srgb,
        };
        self.draw(form, images, drawer, scratch)
    }

    /// The pixels of a picture in [`Space::Srgb`], or, where all it paints has
    /// one colour, their coverage, its alpha, in a byte each, and that colour,
    /// opaque: the coverage drawn in it gives the picture. O(as for
    /// [`Self::picture`]).
    pub(crate) fn compact(self, images: Images) -> Result<(Vec<u8>, Option<Color>), Error> {
        let color = one_color(self.planned.ops);
        let form = match color {
            Some(_) => Form::Alpha,
            None => Form::Srgb,
        };
        Ok((
            self.draw(
                form,
                images,
                &mut Drawer::default(),
                &mut PaintScratch::default(),
            )?
            .pixels,
            color,
        ))
    }

    /// The picture, its pixels in `form`. O(as for [`Self::picture`]).
    fn draw(
        self,
        form: Form,
        mut images: Images,
        drawer: &mut Drawer,
        scratch: &mut PaintScratch,
    ) -> Result<Picture, Error> {
        let Raster { width, height, .. } = self.area;
        let row = width as usize * form.bytes();
        let (mut pixels, bytes) = (Vec::new(), row * height as usize);
        self.planned.draw(
            &mut images,
            (drawer, scratch),
            form,
            &mut pixels,
            bytes,
            row,
        )?;
        Ok(Picture {
            width,
            height,
            pixels,
        })
    }
}

/// The colour, made opaque, that every fill of `ops` has, when each only adds
/// to how much of it a pixel holds: source-over, whatever its alpha and the
/// clips and opacities of its groups. O(n) for n ops, up to the first that
/// does otherwise.
fn one_color(ops: &[Op]) -> Option<Color> {
    let mut one = None;
    for op in ops {
        match op {
            Op::Fill {
                paint: Paint::Solid([r, g, b, _]),
                ..
            } => {
                let color = [*r, *g, *b, 1.0];
                if *one.get_or_insert(color) != color {
                    return None;
                }
            }
            Op::Push(group) if group.mode == Mode::SourceOver && group.filter.is_none() => {}
            Op::Pop => {}
            _ => return None,
        }
    }
    one
}

/// Depth and live-memory limits inherited from an enclosing streaming painter.
#[derive(Clone, Copy, Debug)]
struct PlanLimits {
    max_depth: usize,
    base_bytes: u64,
}

impl PlanLimits {
    const DEFAULT: PlanLimits = PlanLimits {
        max_depth: MAX_DEPTH,
        base_bytes: 0,
    };
}

/// Ops planned within the limits, and the images that draw before them.
#[derive(Debug)]
struct Planned<'a> {
    ops: &'a [Op],
    /// The images, each with its drawings ([`Drawing`]).
    images: Vec<(&'a Arc<Image>, Vec<Planned<'a>>)>,
    /// What the ops draw on, one after another: a picture's surface, or those
    /// of the parts of an image, each with the column and row of the image that
    /// its first pixel goes to.
    surfaces: Vec<(Surface, Parts<'a>, [u32; 2])>,
}

impl<'a> Planned<'a> {
    /// `ops` over the areas of `parts` ([`Drawing::parts`]), for a picture, or
    /// for an image that draws before one: beside the bytes `drawn` of such
    /// images that are alive while its ops' own draw, and those that are too once
    /// these have, its own unless an earlier drawing began it. Those alive at once
    /// take at most [`max_image`] bytes. O(as for [`prepare`]).
    fn new(
        ops: &'a [Op],
        parts: &[(Raster, [u32; 2])],
        space: Space,
        size: f32,
        drawn: Option<[u64; 2]>,
        limits: PlanLimits,
        work: &mut Work,
    ) -> Result<Planned<'a>, Error> {
        let [mut alive, own] = drawn.unwrap_or_default();
        let mut images = Vec::new();
        for image in image::drawn(ops) {
            let Size { width, height } = image.size();
            if width.max(height) > WIDEST {
                return Err(Error::Size);
            }
            let bytes = image.bytes();
            if alive + bytes > max_image(size) {
                return Err(Error::Memory);
            }
            let mut drawings = Vec::new();
            for Drawing { ops, parts } in image.drawings() {
                let drawn = match drawings.len() {
                    0 => [alive, bytes],
                    _ => [alive + bytes, 0],
                };
                let planned =
                    Planned::new(ops, parts, Space::Srgb, size, Some(drawn), limits, work);
                drawings.push(planned?);
            }
            images.push((image, drawings));
            alive += bytes;
        }
        alive += own;
        if alive > max_image(size) {
            return Err(Error::Memory);
        }
        // An image draws before the picture's own surface exists.
        let uncounted = match drawn {
            Some(_) => crate::raster::work_size(size).pow(2),
            None => u64::MAX,
        };
        let plan = |&(area, place): &(Raster, _)| {
            if area.width.max(area.height) > WIDEST {
                return Err(Error::Size);
            }
            let surface = Surface {
                drawn: alive,
                uncounted,
                max_depth: limits.max_depth,
                base_bytes: limits.base_bytes,
                ..Surface::new(ops, area, space, size)
            };
            Ok((surface, surface.plan(ops, work)?, place))
        };
        Ok(Planned {
            ops,
            images,
            surfaces: parts.iter().map(plan).collect::<Result<_, _>>()?,
        })
    }

    /// Draws the images, and then the ops into the `bytes` of `pixels`, which
    /// exist from then on, and whose rows take `row` each in `form`. O(as for
    /// [`Prepared::picture`]).
    fn draw(
        self,
        images: &mut Images,
        (drawer, scratch): (&mut Drawer, &mut PaintScratch),
        form: Form,
        pixels: &mut Vec<u8>,
        bytes: usize,
        row: usize,
    ) -> Result<(), Error> {
        let mut drawn = Vec::new();
        for (image, drawings) in self.images {
            let key = Arc::as_ptr(image);
            if images.drawn.contains_key(&key) {
                continue;
            }
            let form = Form::Straight;
            let row = image.size().width as usize * form.bytes();
            let bytes = image.bytes() as usize;
            // Clear without a drawing to begin it.
            let mut pixels = vec![0; if drawings.is_empty() { bytes } else { 0 }];
            for planned in drawings {
                planned.draw(images, (drawer, scratch), form, &mut pixels, bytes, row)?;
            }
            images.drawn.insert(key, pixels);
            drawn.push(key);
        }
        let fresh_zero = pixels.is_empty();
        if fresh_zero {
            *pixels = vec![0; bytes];
        }
        let fresh_zero = fresh_zero && self.surfaces.len() == 1;
        for (surface, parts, place) in self.surfaces {
            let [left, top] = place.map(|v| v as usize);
            let start = left.saturating_mul(form.bytes());
            let end = start.saturating_add(surface.area.width().saturating_mul(form.bytes()));
            let pitch = row.max(1);
            let skip = top.saturating_mul(pitch).min(pixels.len());
            let rows = pixels[skip..].chunks_exact_mut(pitch);
            let rows = rows.map(|row| {
                let len = row.len();
                &mut row[start.min(len)..end.min(len)]
            });
            surface.draw(
                self.ops,
                parts,
                images,
                (drawer, scratch),
                form,
                fresh_zero,
                rows,
            )?;
        }
        for key in drawn {
            images.drawn.remove(&key);
        }
        Ok(())
    }
}

/// What ops draw on, and beside.
#[derive(Clone, Copy, Debug)]
struct Surface {
    area: Bounds,
    space: Space,
    /// The size they draw at.
    size: f32,
    /// The bytes of the images drawn beforehand that are alive while they draw.
    drawn: u64,
    /// The bytes of the encoded images they draw.
    encoded: Bytes,
    /// The pixels of its own that their memory does not count: all of a
    /// picture's, and of an image's, which exists before the picture's, the s²
    /// that these may be, for s the size's [`crate::raster::work_size`].
    uncounted: u64,
    /// Maximum nested group depth allowed on this surface.
    max_depth: usize,
    /// Live layer bytes inherited from an enclosing streaming painter.
    base_bytes: u64,
}

/// The parts that ops draw on a surface in.
#[derive(Debug)]
struct Parts<'a> {
    /// The rows of each, top to bottom.
    rows: Vec<Bounds>,
    /// The first one's plan.
    first: Plan<'a>,
    /// The bytes that the encoded images may take.
    held: u64,
}

impl Surface {
    /// A picture's of the device pixels `area`, drawn by `ops` at `size` beside
    /// no image drawn beforehand. O(n log n) for n ops.
    fn new(ops: &[Op], area: Raster, space: Space, size: f32) -> Surface {
        Surface {
            area: Bounds::of(area),
            space,
            size,
            drawn: 0,
            encoded: Bytes::encoded(ops),
            uncounted: u64::MAX,
            max_depth: MAX_DEPTH,
            base_bytes: 0,
        }
    }

    /// Plans how `ops` draw on it, taking the pixel operations that takes from
    /// `work`. Where the encoded images pass what they may take beside
    /// [`MEMORY`], all of them are held if they fit, else they take turns, and
    /// else those that have no room are left out. An image drawn beforehand
    /// takes at most [`MAX_REREADING`] times what it would whole. O(as for
    /// [`Self::parts`]).
    fn plan<'a>(&self, ops: &'a [Op], work: &mut Work) -> Result<Parts<'a>, Error> {
        let before = *work;
        let beside = image_memory(self.size).saturating_sub(self.drawn);
        let mut held = self.encoded.all;
        let mut parts = self.parts(ops, held, work);
        for fewer in [self.encoded.largest.max(beside), beside] {
            if held > fewer && matches!(parts, Err(Error::Memory)) {
                (held, *work) = (fewer, before);
                parts = self.parts(ops, held, work);
            }
        }
        let parts = parts?;
        if parts.rows.len() > 1 && self.uncounted < u64::MAX {
            let mut whole = Work::unlimited();
            Plan::new(ops, self, self.area, held, &mut whole)?;
            let whole = plan::reading(ops).saturating_add(whole.spent);
            if work.spent - before.spent > MAX_REREADING.saturating_mul(whole) {
                return Err(Error::Memory);
            }
        }
        Ok(parts)
    }

    /// The parts that `ops` draw on it in with room for `held` bytes of encoded
    /// images: all rows or, while [`MEMORY`] does not hold what drawing them
    /// takes, halves of them. Takes the pixel operations of all from `work`.
    /// O(n + p + min(l, limit) + f) for each part of n ops with p points, l
    /// lines, and filters of f inputs.
    fn parts<'a>(&self, ops: &'a [Op], held: u64, work: &mut Work) -> Result<Parts<'a>, Error> {
        let reading = plan::reading(ops);
        let (mut rows, mut first) = (Vec::new(), None);
        let mut left = vec![(self.area, MAX_HALVINGS)];
        while let Some((part, halvings)) = left.pop() {
            work.spend(reading)?;
            let before = *work;
            let plan = Plan::new(ops, self, part, held, work)?;
            if plan.bytes <= MEMORY {
                first.get_or_insert(plan);
                rows.push(part);
            } else if halvings > 0 && part.height() > 1 {
                *work = before;
                let [top, bottom] = part.halves();
                left.extend([bottom, top].map(|half| (half, halvings - 1)));
            } else {
                return Err(Error::Memory);
            }
        }
        Ok(Parts {
            rows,
            first: first.expect("a part at least"),
            held,
        })
    }

    /// Draws `ops` in `parts` into `rows`, the pixels in `form` of each of its
    /// rows, top to bottom. O(as for [`Prepared::picture`]).
    #[allow(clippy::too_many_arguments)]
    fn draw<'p>(
        &self,
        ops: &[Op],
        parts: Parts,
        images: &mut Images,
        (drawer, scratch): (&mut Drawer, &mut PaintScratch),
        form: Form,
        fresh_zero: bool,
        mut rows: impl Iterator<Item = &'p mut [u8]>,
    ) -> Result<(), Error> {
        let mut first = Some(parts.first);
        for part in parts.rows {
            let plan = match first.take() {
                Some(plan) => plan,
                None => Plan::new(ops, self, part, parts.held, &mut Work::unlimited())?,
            };
            if fused::can_draw(&plan.scene) {
                images.keep(plan.room);
                fused::draw_scene(&plan.scene, drawer, form, fresh_zero, &mut rows);
                continue;
            }
            // Parts that decode the same images again share the work left by
            // their rows, so that each draws the same ones.
            let work = images.work.left();
            let below = (self.area.y1 - part.y1) as u64;
            let total_rows = below + part.height() as u64;
            let turns = parts.held < self.encoded.all;
            let later = if turns {
                work * below / total_rows.max(1)
            } else {
                0
            };
            images.work.reserve(later);
            let mut emit = |band: &Tiles, painted: &mut Vec<tiles::Pixels>| {
                band.encode(form, fresh_zero, &mut rows, painted)
            };
            let drawn = draw(&plan, images, drawer, scratch, &mut emit);
            images.work.release(later);
            drawn?;
        }
        Ok(())
    }
}
