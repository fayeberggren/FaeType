//! The paint pipeline (`docs/design.md`, Paint pipeline): COLR paint
//! graphs, COLRv0 layers, and SVG documents compile to one list of
//! [`Op`]s, which [`execute`] runs on the CPU into an RGBA8 picture.
//!
//! An op fills a coverage [`Shape`], rasterized by the path renderer's
//! CPU executor ([`crate::raster`]), with a [`Paint`], composited
//! source-over; or pushes a [`Group`], whose content draws into its own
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
//! below use, from the first op that draws into it until its composite,
//! and reads as transparent past them; the picture is the one layers over
//! all of it would give. Paints are sampled at pixel centres. The finished
//! picture is written in the atlas encoding ([`Picture`]).
//!
//! Limits: groups nest at most [`MAX_DEPTH`] deep; a picture is at most
//! [`MAX_SIDE`] pixels a side, and an image drawn for it, and the shapes a
//! filter reads around either, [`WIDEST`]; and the layers alive at once and the
//! images the ops draw total at most [`MEMORY`] and [`image_memory`] bytes,
//! the picture's own surface not counted, nor as much of the surface of an
//! image drawn for it ([`execute_image`]), in each of the at most 64 parts it
//! draws in ([`execute`]), where encoded ones take turns as that needs
//! ([`Images`]); each fill's and clip's coverage takes at most
//! [`max_fill_work`] of the size the caller draws at; and the picture takes at
//! most [`max_work`] of that size in pixel operations, its own surface's
//! pixels among them.
//! Passing a limit abandons the picture with an [`Error`], which the
//! caller maps to its fallback. Cost O(ops × covered pixels).

pub mod blend;
mod blur;
mod canvas;
mod draw;
pub mod filter;
pub mod gradient;
pub mod image;
pub(crate) mod pixels;
mod plan;
#[cfg(test)]
mod tests;

use std::fmt;
use std::sync::Arc;

pub use blend::Mode;
pub use filter::Filter;
pub use gradient::{
    ColorLine, Extend, ImagePaint, Interpolation, Linear, Radial, Stop, Sweep, premultiply,
};
pub use image::{Image, Images, image_memory, max_image};

use crate::flatten::Polygons;
use crate::raster::{FillRule, Raster, UNIT};
use crate::simd::Kernel;
use canvas::Canvas;
use draw::{Emit, draw};
use image::Bytes;
use pixels::{Block, Encode, Form, LANES, Plane};
use plan::Plan;

/// The deepest groups nest.
pub const MAX_DEPTH: usize = 64;

/// The widest and tallest picture: the decoders' 4.096 pixels.
pub const MAX_SIDE: u32 = crate::image::MAX_DIMENSION;

/// The widest pixels a shape rasterises in: as wide as the 32 rows drawn at
/// once, supersampled, fit the rasteriser's
/// [`SCRATCH`](crate::raster::SCRATCH) in.
/// Two things pass a picture's own: what a filter reads around it, and an image
/// drawn for it ([`execute_image`]), of which it shows up to √2 times its side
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

/// The bytes the live layers, a filter's images among them, and the decoded
/// images of one picture may take while a part of it draws: 64 MiB, a template
/// choice. It leaves out what the shapes take: the coverage of one, a byte a
/// pixel of the rows drawn at once, and their lines.
pub const MEMORY: u64 = 64 << 20;

/// The most pixel operations one picture may take at any size, the cap of
/// [`max_work`]: 2³¹, a template choice, 128 passes over a picture of
/// [`MAX_SIDE`]² pixels.
pub const MAX_WORK: u64 = 1 << 31;

/// The most pixel operations one picture drawn at `size` may take, counted
/// before it draws, each at most about 100 instructions with AVX2, but for
/// some of filters and of the picture's own surface:
///
/// - reading its ops, 32 for each and more for what they hold;
/// - for each pixel of its own surface, of a layer, of a fill without a shape,
///   and of a composite, in whole blocks of eight: 1, but 2 of a composite
///   under a blend mode;
/// - for each shape, 1 for each pixel of its bounds in such blocks, for both
///   its coverage and its colour, [`CROSSING`](crate::raster::CROSSING) for
///   each cell its lines, but horizontal ones, may cross, and 1 for each line
///   in each band after the first;
/// - for each pixel painted, 2 more of a sweep gradient, 7 more of an image,
///   and more of a gradient that repeats or has many stops;
/// - what its filters take ([`filter`]).
///
/// 2²² + 2¹⁷ s + 2⁸ s² for s its [`crate::raster::work_size`], at most
/// [`MAX_WORK`], which it reaches from 2.649 px. The floor covers a detailed
/// picture's many lines at small sizes, 2¹⁷ s the walks along them, and
/// 2⁸ s² the pixels of dozens of overlapping gradients. O(1).
pub fn max_work(size: f32) -> u64 {
    let s = crate::raster::work_size(size);
    MAX_WORK.min((1 << 22) + (1 << 17) * s + (1 << 8) * s * s)
}

/// The most work the coverage of one fill or clip of a picture drawn at
/// `size` may take, counted before it draws: 2²⁰ + 2¹⁷ s + 64 s² for s its
/// [`crate::raster::work_size`], [`crate::raster::max_work`] of the size
/// but for its cells, of which a picture may span 2 em a side, so four
/// times as many. O(1).
pub fn max_fill_work(size: f32) -> u64 {
    let s = crate::raster::work_size(size);
    crate::raster::max_work(size) + 48 * s * s
}

/// `v` clamped to 0 to 1, NaN as 0. O(1).
#[inline(always)]
pub(crate) fn fraction(v: f32) -> f32 {
    let v = if v > 0.0 { v } else { 0.0 };
    if v < 1.0 { v } else { 1.0 }
}

/// A straight (unpremultiplied) sRGB-encoded colour with alpha,
/// `[r, g, b, a]`, each on 0 to 1.
pub type Color = [f32; 4];

/// A 2 × 3 transform, (x, y) ↦ (a x + c y + e, b x + d y + f), as
/// `[a, b, c, d, e, f]`.
pub type Affine = [f64; 6];

pub const IDENTITY: Affine = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];

/// The point `p` under `m`. O(1).
pub fn apply(m: &Affine, [x, y]: [f64; 2]) -> [f64; 2] {
    [m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]]
}

/// `m` after `n`: the transform that applies `n`, then `m`. O(1).
pub fn multiply(m: &Affine, n: &Affine) -> Affine {
    [
        m[0] * n[0] + m[2] * n[1],
        m[1] * n[0] + m[3] * n[1],
        m[0] * n[2] + m[2] * n[3],
        m[1] * n[2] + m[3] * n[3],
        m[0] * n[4] + m[2] * n[5] + m[4],
        m[1] * n[4] + m[3] * n[5] + m[5],
    ]
}

/// The inverse of `m`, `None` when it collapses the plane or is not
/// finite: a determinant within 10⁻¹² of its scale. O(1).
pub fn invert(m: &Affine) -> Option<Affine> {
    let det = m[0] * m[3] - m[1] * m[2];
    let scale = m[0] * m[0] + m[1] * m[1] + m[2] * m[2] + m[3] * m[3];
    if !det.is_finite() || !scale.is_finite() || det.abs() <= 1e-12 * scale {
        return None;
    }
    let (a, b, c, d) = (m[3] / det, -m[1] / det, -m[2] / det, m[0] / det);
    let inverse = [a, b, c, d, -(a * m[4] + c * m[5]), -(b * m[4] + d * m[5])];
    inverse.iter().all(|v| v.is_finite()).then_some(inverse)
}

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
}

/// A coverage path: closed polygons in 24.8 device pixels, as
/// [`crate::flatten`] writes them, a fill rule, and whether the path
/// renderer supersamples it ([overlapping contours](crate::overlap)).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shape {
    pub polygons: Polygons,
    pub rule: FillRule,
    pub supersample: bool,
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

impl Shape {
    /// The device pixels it may cover. O(p) for p points.
    fn pixels(&self) -> Bounds {
        let Some([x0, y0, x1, y1]) = self.polygons.bounds() else {
            return Bounds::EMPTY;
        };
        Bounds::new([
            x0.div_euclid(UNIT),
            y0.div_euclid(UNIT),
            -(-x1).div_euclid(UNIT),
            -(-y1).div_euclid(UNIT),
        ])
    }

    /// Whether it is an upright rectangle around `[x0, y0, x1, y1]`, in
    /// device pixels, which covers all of that whole. O(1).
    pub(crate) fn surrounds(&self, [x0, y0, x1, y1]: [f64; 4]) -> bool {
        let ([a, b, c, d], 1) = (&self.polygons.points[..], self.polygons.ends.len()) else {
            return false;
        };
        let upright = |[a, b, c, d]: [&[i32; 2]; 4]| {
            a[0] == b[0] && b[1] == c[1] && c[0] == d[0] && d[1] == a[1]
        };
        let within = |axis: usize, from: f64, to: f64| {
            let (low, high) = (a[axis].min(c[axis]), a[axis].max(c[axis]));
            let unit = f64::from(UNIT);
            f64::from(low) <= from * unit && to * unit <= f64::from(high)
        };
        (upright([a, b, c, d]) || upright([b, c, d, a])) && within(0, x0, x1) && within(1, y0, y1)
    }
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
    /// The picture passes its pixel-operation limit ([`max_work`]).
    Work,
    /// A fill's or clip's coverage passes its fill-work limit
    /// ([`max_fill_work`]).
    Fill,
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
            Error::Fill => "picture fill over its fill-work limit",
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

/// Premultiplied colour in the picture's space.
type Pixel = [f32; 4];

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
        Bounds {
            x0: area.x,
            y0: area.y,
            x1: area.x.saturating_add(area.width as i32),
            y1: area.y.saturating_add(area.height as i32),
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

    /// Its rows in bands of at most `rows`. O(1), and for each band.
    fn bands(self, rows: usize) -> impl Iterator<Item = Bounds> {
        let bottom = move |y0: i32| self.y1.min(y0.saturating_add(rows as i32));
        (self.y0..self.y1)
            .step_by(rows.max(1))
            .map(move |y0| Bounds {
                y0,
                y1: bottom(y0),
                ..self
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

/// The most rows drawn at once, but where a filter reads others.
const BAND: usize = 32;

/// The most times a picture is halved to draw it in parts that [`MEMORY`]
/// holds, so in at most 64: a part of a [`MAX_SIDE`] picture is then 64
/// rows, of which 16 whole layers fit, and 32 where no filter reads more
/// than a band at once. A template choice.
const MAX_HALVINGS: u32 = 6;

/// The most fill work any fill or clip of `ops` takes, counted as drawing
/// counts it but each within the picture's device pixels `area` rather than
/// its layer's extent, which `area` holds, and without a limit or drawing
/// them. O(Σ (p + l)) for each shape's p points and l lines.
pub fn fill_work(ops: &[Op], area: Raster) -> u64 {
    plan::fill_work(ops, Bounds::of(area))
}

/// Runs `ops` into a picture of the device pixels `area`, compositing in
/// `space`, each fill's and clip's coverage within [`max_fill_work`] of
/// `size`, the size it draws at: the pixels per em of a glyph's picture,
/// or the longer side of another whole, of which `area` may be a tile; and
/// the picture, its area's pixels first, within [`max_work`] of it. Where
/// its layers would pass [`MEMORY`], it draws in parts of whole rows, which
/// come out alike, its encoded images decoded anew for each that has no room
/// for them all. O(ops × covered pixels), and for each part more,
/// O(n + p + l) for n ops and their shapes' p points and l lines, and the
/// rows its filters read again.
pub fn execute(ops: &[Op], area: Raster, space: Space, size: f32) -> Result<Picture, Error> {
    execute_spent(ops, area, space, size, &mut 0, &mut Images::default())
}

/// [`execute`] for a picture whose drawing has already taken `spent` of
/// its [`max_work`] of `size` in pixel operations, as an SVG's
/// compilation does, adding those it takes to `spent`, or, when it fails,
/// before it draws, those that reading `ops` took; and whose encoded images
/// decode into `images`. O(ops × covered pixels), and as for
/// [`crate::image::Encoded::decode`] for each of those, at most once for each
/// fill that draws it in each part of the picture.
pub fn execute_spent(
    ops: &[Op],
    area: Raster,
    space: Space,
    size: f32,
    spent: &mut u64,
    images: &mut Images,
) -> Result<Picture, Error> {
    let form = match space {
        Space::Linear => Form::Linear,
        Space::Srgb => Form::Srgb,
    };
    Ok(Picture {
        width: area.width,
        height: area.height,
        pixels: execute_as(form, ops, area, space, size, spent, images)?,
    })
}

/// The pixels of [`execute_spent`]'s picture in [`Space::Srgb`], or, where
/// all it paints has one colour, their coverage, its alpha, in a byte each,
/// and that colour, opaque: the coverage drawn in it gives the picture.
/// O(as for `execute_spent`).
pub(crate) fn execute_compact(
    ops: &[Op],
    area: Raster,
    size: f32,
    spent: &mut u64,
    images: &mut Images,
) -> Result<(Vec<u8>, Option<Color>), Error> {
    let color = one_color(ops);
    let form = match color {
        Some(_) => Form::Alpha,
        None => Form::Srgb,
    };
    let pixels = execute_as(form, ops, area, Space::Srgb, size, spent, images)?;
    Ok((pixels, color))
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

/// The pixels, in `form`, of [`execute_spent`]'s picture. O(as for it).
fn execute_as(
    form: Form,
    ops: &[Op],
    area: Raster,
    space: Space,
    size: f32,
    spent: &mut u64,
    images: &mut Images,
) -> Result<Vec<u8>, Error> {
    let surface = Surface::new(ops, sized(area)?, space, size);
    let row = area.width as usize * form.bytes();
    let mut pixels = vec![0; row * area.height as usize];
    let rows = pixels.chunks_exact_mut(row.max(1));
    surface.draw(ops, spent, images, form, rows)?;
    Ok(pixels)
}

/// [`execute_spent`] in [`Space::Srgb`] into `rows`, each the bytes of one
/// of the area's rows, top to bottom, in an [`Image`] that draws again as a
/// paint, as an SVG pattern's tile does. The area is at most [`WIDEST`] pixels a
/// side, for the caller to check. It draws beside `drawn`, the bytes
/// of all images alive that are drawn beforehand, that one's and those that
/// `ops` draw among them; and before the picture's own surface exists, so the
/// rows of its surface alive at once count against [`MEMORY`], but not the s²
/// pixels that one may take, for s the size's [`crate::raster::work_size`].
/// O(ops × covered pixels).
pub fn execute_image<'a>(
    ops: &[Op],
    area: Raster,
    size: f32,
    drawn: u64,
    spent: &mut u64,
    images: &mut Images,
    rows: impl Iterator<Item = &'a mut [u8]>,
) -> Result<(), Error> {
    let mut surface = Surface::new(ops, area, Space::Srgb, size);
    surface.images.drawn = drawn;
    surface.uncounted = crate::raster::work_size(size).pow(2);
    surface.draw(ops, spent, images, Form::Straight, rows)
}

/// The pixel operations [`execute_spent`] takes over `ops`, counted as it
/// counts them and within the same limits, without drawing. O(n + p + min(l,
/// limit) + f) for n ops, their shapes' p points and l lines, the limit of
/// [`max_work`], and the f inputs of their filters' primitives, all for each
/// part the picture draws in.
pub fn work(ops: &[Op], area: Raster, space: Space, size: f32, spent: u64) -> Result<u64, Error> {
    let mut work = spent;
    Surface::new(ops, sized(area)?, space, size).run(ops, &mut work, None)?;
    Ok(work)
}

/// `area` for a picture, or [`Error::Size`] past [`MAX_SIDE`] a side. O(1).
fn sized(area: Raster) -> Result<Raster, Error> {
    if area.width.max(area.height) > MAX_SIDE {
        return Err(Error::Size);
    }
    Ok(area)
}

/// Where a picture's bands go, and what it decodes its images into.
type Output<'a> = (&'a mut Emit<'a>, &'a mut Images);

/// What a picture draws on, and beside.
#[derive(Debug)]
struct Surface {
    area: Bounds,
    space: Space,
    /// The size it draws at.
    size: f32,
    /// Whether it draws a filter, which reads other rows than those it
    /// gives.
    filtered: bool,
    /// The images alive while it draws, and those it decodes.
    images: Bytes,
    /// The pixels of its own that its memory does not count.
    uncounted: u64,
}

impl Surface {
    /// One of `ops` over the device pixels `area`, drawn at `size` as for
    /// [`execute`], none of whose own pixels its memory counts. O(n log n)
    /// for n ops.
    fn new(ops: &[Op], area: Raster, space: Space, size: f32) -> Surface {
        let is_filtered = |op: &Op| matches!(op, Op::Push(group) if group.filter.is_some());
        Surface {
            area: Bounds::of(area),
            space,
            size,
            filtered: ops.iter().any(is_filtered),
            images: Bytes::of(ops),
            uncounted: u64::MAX,
        }
    }

    /// Draws `ops` into `rows`, the pixels in `form` of each of its rows, top
    /// to bottom. O(as for [`execute`]).
    fn draw<'a>(
        &self,
        ops: &[Op],
        spent: &mut u64,
        images: &mut Images,
        form: Form,
        mut rows: impl Iterator<Item = &'a mut [u8]>,
    ) -> Result<(), Error> {
        let skip = self.area.x0.rem_euclid(LANES as i32) as usize;
        let mut emit = |band: &Plane<Block>| {
            for (y, out) in (band.window().y0..band.window().y1).zip(&mut rows) {
                Kernel::chosen().run(Encode {
                    row: band.row(y).values(),
                    skip,
                    form,
                    out,
                });
            }
        };
        self.run(ops, spent, Some((&mut emit, images)))
    }

    /// Runs `ops`, adding the pixel operations they take to `spent`, and gives
    /// `output` each band of its pixels, top to bottom, with the images it draws
    /// them from, or, without it, only counts. It fails before any of them
    /// draws ([`Self::parts`]). Where the encoded images pass what they may take
    /// beside [`MEMORY`], all of them are held if they fit, else they take
    /// turns, and else those that have no room are left out. O(as for
    /// [`execute`]), or O(k (n + p + l + f)) to count k parts of n ops with p
    /// points, l lines and filters of f inputs.
    fn run(&self, ops: &[Op], spent: &mut u64, output: Option<Output>) -> Result<(), Error> {
        let (before, encoded) = (*spent, self.images.encoded);
        let beside = image_memory(self.size).saturating_sub(self.images.drawn);
        let mut held = encoded;
        let mut parts = self.parts(ops, held, spent);
        for fewer in [self.images.largest.max(beside), beside] {
            if held > fewer && matches!(parts, Err(Error::Memory)) {
                (held, *spent) = (fewer, before);
                parts = self.parts(ops, held, spent);
            }
        }
        let (parts, first) = parts?;
        let Some((emit, images)) = output else {
            return Ok(());
        };
        let mut first = Some(first);
        for part in parts {
            let plan = match first.take() {
                Some(plan) => plan,
                None => {
                    let mut counted = Canvas {
                        limit: u64::MAX,
                        ..Canvas::default()
                    };
                    Plan::new(ops, self, part, held, &mut counted)?
                }
            };
            // Parts that decode the same images again share the work left by
            // their rows, so that each draws the same ones.
            let work = images.work.left();
            let below = (self.area.y1 - part.y1) as u64;
            let rows = below + part.height() as u64;
            let turns = held < encoded;
            let later = if turns { work * below / rows.max(1) } else { 0 };
            images.work.reserve(later);
            let drawn = draw(&plan, self.space, images, emit);
            images.work.release(later);
            drawn?;
        }
        Ok(())
    }

    /// The parts that `ops` draw in, top to bottom, with room for `held` bytes
    /// of encoded images, and the first one's plan: all rows or, while
    /// [`MEMORY`] does not hold what drawing them takes, halves of them. Adds to
    /// `spent` the pixel operations of all, or, where one passes a limit, only
    /// those of reading the ops for each planned ([`plan::reading`]). O(as for
    /// [`Self::run`] to count).
    fn parts<'a>(
        &self,
        ops: &'a [Op],
        held: u64,
        spent: &mut u64,
    ) -> Result<(Vec<Bounds>, Plan<'a>), Error> {
        let reading = plan::reading(ops);
        let mut canvas = Canvas {
            spent: *spent,
            limit: max_work(self.size),
            ..Canvas::default()
        };
        let (mut parts, mut first) = (Vec::new(), None);
        let mut left = vec![(self.area, MAX_HALVINGS)];
        while let Some((part, halvings)) = left.pop() {
            canvas.spend(reading)?;
            *spent += reading;
            let before = canvas.spent;
            match Plan::new(ops, self, part, held, &mut canvas) {
                Err(Error::Memory) if halvings > 0 && part.height() > 1 => {
                    canvas.spent = before;
                    let [top, bottom] = part.halves();
                    left.extend([bottom, top].map(|half| (half, halvings - 1)));
                }
                plan => {
                    first.get_or_insert(plan?);
                    parts.push(part);
                }
            }
        }
        *spent = canvas.spent;
        Ok((parts, first.expect("a part at least")))
    }
}
