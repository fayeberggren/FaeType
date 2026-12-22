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
//! within the filter's region, or the part of a large one that the
//! picture shows ([`filter`]), whatever its parent's extent, and its
//! content is replaced by the filter's result first. Opacity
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
//! [`MAX_SIDE`] pixels a side, so every layer is too; and the layers alive
//! at once, their clip coverage, and the decoded images the ops draw total
//! at most [`MEMORY`] bytes, the picture's own surface not counted, nor as
//! much of the surface of an image drawn for it ([`execute_image`]), a
//! picture that would pass them drawing in parts, at most 64 ([`execute`]);
//! each fill's and clip's coverage takes at most [`max_fill_work`] of the size
//! the caller draws at; and the picture takes at most [`max_work`] of
//! that size in pixel operations, its own surface's pixels among them.
//! Passing a limit abandons the picture with an [`Error`], which the
//! caller maps to its fallback. Cost O(ops × covered pixels).

pub mod blend;
pub mod filter;
pub mod gradient;
mod plane;
#[cfg(test)]
mod tests;
mod window;

use std::fmt;
use std::ops::Range;
use std::sync::{Arc, OnceLock};

pub use blend::Mode;
pub use filter::Filter;
pub use gradient::{
    ColorLine, Extend, ImagePaint, Interpolation, Linear, Radial, Stop, Sweep, premultiply,
};

use crate::atlas::MAX_ENTRY;
use crate::flatten::Polygons;
use crate::image::color::srgb_decode;
use crate::raster::{
    CROSSING, CpuRasterizer, FillRule, Line, Raster, RasterBatch, SCRATCH, SUPERSAMPLE, UNIT,
    push_line, resolve_work,
};
use crate::strips::{TILE, Tiling};
use gradient::Shader;
use plane::Plane;
use window::{Extent, Window};

/// The deepest groups nest.
pub const MAX_DEPTH: usize = 64;

/// The widest and tallest picture: the decoders' 4.096 pixels.
pub const MAX_SIDE: u32 = crate::image::MAX_DIMENSION;

/// The bytes the live layers, their clip coverage, and the decoded images
/// of one picture may take in each part of it drawn: 64 MiB, a template
/// choice.
pub const MEMORY: u64 = 64 << 20;

/// The most times a picture is halved to draw it in parts that [`MEMORY`]
/// holds, so in at most 64: a part of a [`MAX_SIDE`] picture is then 64
/// rows, of which 16 whole layers fit. A template choice.
const MAX_HALVINGS: u32 = 6;

/// The pixel operations that a part of a picture counts for each op and
/// each filter primitive it reads again, a template choice: reading them
/// takes no longer than that many pixel operations of a solid fill do.
const PLAN_WORK: u64 = 64;

/// The most pixel operations one picture may take at any size, the cap of
/// [`max_work`]: 2³⁰, a template choice, about 64 passes over a picture of
/// [`MAX_SIDE`]² pixels.
pub const MAX_WORK: u64 = 1 << 30;

/// The most pixel operations one picture drawn at `size` may take, each
/// pixel of its own surface, a pixel a fill shades, a layer clears or
/// composites, or a raster cell its coverage resolves, and [`CROSSING`]
/// for each cell a coverage line's walk crosses
/// ([`crate::raster::line_work`]) and for each line each band of coverage
/// rows after the first sets up, or each tile row it crosses where a
/// supersampled coverage fills as sparse strips, charged before the
/// coverage is rasterised: 2²² + 2¹⁰ s² for s its
/// [`crate::raster::work_size`], at most [`MAX_WORK`], which it reaches
/// from 1.022 px. The floor covers a detailed picture's many line walks at
/// small sizes, and 2¹⁰ s² is 256 operations a pixel of a picture 2 em a
/// side. O(1).
pub fn max_work(size: f32) -> u64 {
    let s = crate::raster::work_size(size);
    MAX_WORK.min((1 << 22) + (1 << 10) * s * s)
}

/// The most work one fill or clip of a picture drawn at `size` may take,
/// counted before its coverage rasterises: 2²⁰ + 2¹⁷ s + 64 s² for s its
/// [`crate::raster::work_size`], [`crate::raster::max_work`] of the size
/// and 48 s² more, since a fill may resolve every cell of its bands, its
/// sparse strips counted instead only where they count less, and a
/// picture may span 2 em a side, 64 s² cells supersampled. From 32 to
/// 105 px and from 3.197 px it passes the picture's own limit
/// ([`max_work`]), which then bounds a fill instead. The heaviest fill or
/// clip of a COLR glyph of Noto Color Emoji's and color-fonts' builds
/// takes, at 8, 16, 32, 64, 256, 1.024, 2.048, 3.072, 3.584, and 4.096 px
/// per em, 141.420, 156.632, 211.928, 339.008, 1.123.792, 8.624.752,
/// 30.108.016, 65.813.016, 16.957.855, and 16.719.137, margins of 14,9;
/// 20,2; 25,0; 28,6; 34,5; 23,5; 17,9; 15,3; 76,2; and 96,4: its work
/// grows with the size until its picture passes [`MAX_SIDE`] a side, as
/// the heaviest's does from 3.584 px, and at 3.072 px it is under a 16th
/// of [`MAX_WORK`]. O(1).
pub fn max_fill_work(size: f32) -> u64 {
    let s = crate::raster::work_size(size);
    crate::raster::max_work(size) + 48 * s * s
}

/// `v` clamped to 0 to 1, NaN as 0. O(1).
pub(crate) fn fraction(v: f32) -> f32 {
    if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) }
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

/// A decoded image: straight sRGB-encoded RGBA8, as the decoders'
/// [`Form::Straight`](crate::image::Form::Straight) writes it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    width: u32,
    height: u32,
    pixels: Vec<u8>,
}

impl Image {
    /// `None` unless `pixels` holds `width` × `height` RGBA8 pixels within
    /// [`MAX_SIDE`] a side.
    pub fn new(width: u32, height: u32, pixels: Vec<u8>) -> Option<Image> {
        let fits = width <= MAX_SIDE
            && height <= MAX_SIDE
            && pixels.len() == width as usize * height as usize * 4;
        fits.then_some(Image {
            width,
            height,
            pixels,
        })
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    fn bytes(&self) -> u64 {
        self.pixels.len() as u64
    }

    /// The bytes of each row from `top` down, from the pixel `left` on.
    pub(crate) fn rows_mut(&mut self, [left, top]: [usize; 2]) -> impl Iterator<Item = &mut [u8]> {
        let rows = self.pixels.chunks_exact_mut(4 * self.width.max(1) as usize);
        rows.skip(top).map(move |row| &mut row[4 * left..])
    }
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
    /// The stops of its gradient. O(1).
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

    /// The cells a side that each of its pixels fills in. O(1).
    fn factor(&self) -> i32 {
        if self.supersample {
            SUPERSAMPLE as i32
        } else {
            1
        }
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
    /// The picture passes [`MAX_SIDE`] pixels a side.
    Size,
    /// Groups nest deeper than [`MAX_DEPTH`].
    Depth,
    /// The live layers and images pass [`MEMORY`] in a 64th of the picture.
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
            Error::Size => "picture larger than 4.096 pixels a side",
            Error::Depth => "groups nested deeper than 64",
            Error::Memory => "picture layers and images over 64 MiB",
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

    fn intersect(&self, other: &Bounds) -> Bounds {
        Bounds::new([
            self.x0.max(other.x0),
            self.y0.max(other.y0),
            self.x1.min(other.x1),
            self.y1.min(other.y1),
        ])
    }

    /// Its rows above the middle one, and the rest. O(1).
    fn halves(&self) -> [Bounds; 2] {
        let middle = self.y0 + (self.height() / 2) as i32;
        [
            Bounds {
                y1: middle,
                ..*self
            },
            Bounds {
                y0: middle,
                ..*self
            },
        ]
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

/// What a layer is.
#[derive(Debug)]
enum Role<'a> {
    /// The picture's surface.
    Root,
    /// A group's content, with its clip's coverage, zero outside the clip.
    Group(&'a Group, Window, Option<Plane<u8>>),
    /// The mask of the group below it.
    Mask(MaskKind),
}

#[derive(Debug)]
struct Layer<'a> {
    /// Where its shapes rasterise.
    frame: Bounds,
    /// The pixels it holds once something draws into it ([`Window`]).
    window: Bounds,
    /// Their colour, without a pixel until then.
    plane: Plane<Pixel>,
    /// The pixels drawn so far, within `frame`.
    dirty: Bounds,
    role: Role<'a>,
}

impl<'a> Layer<'a> {
    /// A layer nothing has drawn into. O(1).
    fn new(frame: Bounds, window: Bounds, role: Role<'a>) -> Layer<'a> {
        Layer {
            frame,
            window,
            plane: Plane::default(),
            dirty: Bounds::EMPTY,
            role,
        }
    }
}

/// The most bytes a tiling holds for each hit of a line on a tile row:
/// the hit and its sorted copy, of 16 bytes each, two walks of 36, and a
/// strip of 24 and a span of 12 at most, as each strip takes a hit and
/// each span precedes a strip ([`strips::Tiling`]), twice that where
/// their vectors grow by doubling.
const HIT_BYTES: u64 = 2 * (16 + 16 + 36 + 36 + 24 + 12);

/// How [`Rasterizer::rasterize`] fills the coverage it counted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fill {
    /// In bands of this many rows, each one job of the path renderer.
    Bands(usize),
    /// As the sparse strips of [`Rasterizer::tiling`].
    Strips,
}

/// What rasterizing coverage reuses.
#[derive(Debug, Default)]
struct Rasterizer {
    batch: RasterBatch,
    executor: CpuRasterizer,
    /// The last coverage's lines within its bounds, followed, when it
    /// fills as strips, by those its strips need beyond them, which
    /// `beyond` holds while it counts.
    lines: Vec<Line>,
    beyond: Vec<Line>,
    tiling: Tiling,
    /// The last coverage drawn.
    cover: Plane<u8>,
}

impl Rasterizer {
    /// Makes the lines of `shape` within `bounds`, which are its pixels
    /// ([`Shape::pixels`]) in an extent, at least one, into `lines`, and
    /// counts the work of rasterizing the rows `rows` of them, at least one:
    /// the least, and how it fills. It stops with `Err` once that passes
    /// `limit`.
    ///
    /// Bands take each line's walk ([`push_line`]), the cells they resolve,
    /// and [`CROSSING`] for each line that each band after the first sets up.
    /// Strips ([`Tiling::work`]), for a supersampled shape past an atlas
    /// entry ([`MAX_ENTRY`]) a side, take the walks of the lines beyond the
    /// bounds too; and once they are tiled, bands count [`CROSSING`] more
    /// for each hit binned. They are tiled only where they may count less,
    /// where their tiling cannot pass the scratch a band takes, and where
    /// bands within `limit` stay within it counting the most hits.
    ///
    /// O(p + min(l, limit)) for p points and l lines, and O(h + s) more for
    /// strips, for h tile rows their lines cross and s strips and spans.
    fn count(
        &mut self,
        shape: &Shape,
        bounds: Bounds,
        rows: &Range<usize>,
        limit: u64,
    ) -> Result<(u64, Fill), ()> {
        let factor = shape.factor();
        let (width, height) = (bounds.width(), bounds.height());
        let unit = f64::from(UNIT * factor);
        let (right, bottom) = (width as f64 * unit, height as f64 * unit);
        // Strips take lines through each tile row whole, down to the last
        // one's bottom.
        let floor = height.next_multiple_of(TILE as usize) as f64 * unit;
        let origin = [
            i64::from(bounds.x0) * i64::from(UNIT),
            i64::from(bounds.y0) * i64::from(UNIT),
        ];
        let at = |[x, y]: [i32; 2]| {
            [
                ((i64::from(x) - origin[0]) * i64::from(factor)) as f64,
                ((i64::from(y) - origin[1]) * i64::from(factor)) as f64,
            ]
        };
        // The most hits lines and their walks make: 2 a line, and one for
        // each tile row a walk crosses, 64 of the rows its work counts.
        let most_hits = |lines: usize, walks: u64| {
            2 * lines as u64 + walks / (CROSSING * u64::from(TILE * SUPERSAMPLE))
        };
        let mut strips = shape.supersample && width.max(height) > MAX_ENTRY as usize;
        let cells = resolve_work(width as u32, rows.len() as u32, shape.supersample);
        // The walks of the lines within the bounds, and of those strips need
        // beyond them.
        let (mut inner, mut outer) = (0, 0);
        let room = limit.saturating_sub(cells);
        let (lines, beyond) = (&mut self.lines, &mut self.beyond);
        lines.clear();
        beyond.clear();
        for contour in shape.polygons.contours() {
            let Some(&first) = contour.first() else {
                continue;
            };
            let mut a = at(first);
            for &point in contour[1..].iter().chain([&first]) {
                let b = at(point);
                clip_edge(a, b, right, [0.0, bottom], |from, to, past| {
                    if !past {
                        inner += push_line(lines, from, to);
                    }
                });
                if strips {
                    outer += push_beyond(beyond, a, b, right, [bottom, floor]);
                    let hits = most_hits(lines.len() + beyond.len(), inner + outer);
                    strips = inner + outer <= limit && hits * HIT_BYTES <= SCRATCH;
                }
                if !strips && inner > room {
                    return Err(());
                }
                a = b;
            }
        }
        // Bands of rows whose cells and coverage words fit the scratch,
        // each setting up every line's walk, which it takes only within its
        // rows.
        let f = factor as usize;
        let words_per_row = width * f * f + width.div_ceil(4);
        let band = ((SCRATCH as usize / 4) / words_per_row).clamp(1, height);
        let setups = lines.len() as u64 * (rows.len().div_ceil(band) as u64 - 1);
        let mut banded = cells.saturating_add(inner + CROSSING * setups);
        if strips {
            let (count, walks) = (lines.len() + beyond.len(), inner + outer);
            let least = walks + CROSSING * count as u64;
            let gathering = CROSSING * most_hits(count, walks);
            if least < banded && (banded > limit || banded.saturating_add(gathering) <= limit) {
                let within = lines.len();
                lines.append(beyond);
                self.tiling
                    .build(lines, width as u32, height as u32, true, shape.rule);
                let work = walks + self.tiling.work(tile_rows(rows));
                banded = banded.saturating_add(CROSSING * self.tiling.hits() as u64);
                if work < banded {
                    return if work > limit {
                        Err(())
                    } else {
                        Ok((work, Fill::Strips))
                    };
                }
                lines.truncate(within);
            }
        }
        if banded > limit {
            Err(())
        } else {
            Ok((banded, Fill::Bands(band)))
        }
    }

    /// Rasterizes the rows of `shape` that `drawn` holds within `bounds`,
    /// its pixels in an extent, at least one, into `cover`, returning the
    /// work it took ([`Self::count`]), the work counted before any band
    /// runs: [`Error::Fill`] past `fill_limit`, else [`Error::Work`] past
    /// `left`, `cover` then unchanged, as it is unless `draw` is set. Each
    /// row is the one that rasterizing all of `bounds` gives.
    ///
    /// In bands, O(p + min(l × b + c + r, limit)) for p points, l lines, b
    /// bands of rows that fit the path renderer's scratch, c cells crossed,
    /// r raster pixels, and the lesser limit, all of which but the points it
    /// counts; as strips, O(p + min(l + h + s + c + t, limit) + r) for h
    /// tile rows the lines cross, s strips and spans, and t raster pixels of
    /// the strips' tiles, all of which but the points and the r pixels it
    /// zeroes it counts; O(p + min(l + h + s, limit)) unless `draw` is set.
    fn rasterize(
        &mut self,
        shape: &Shape,
        bounds: Bounds,
        drawn: Bounds,
        left: u64,
        fill_limit: u64,
        draw: bool,
    ) -> Result<u64, Error> {
        let over = if fill_limit < left {
            Error::Fill
        } else {
            Error::Work
        };
        let rows = (drawn.y0 - bounds.y0) as usize..(drawn.y1 - bounds.y0) as usize;
        let (work, fill) = self
            .count(shape, bounds, &rows, left.min(fill_limit))
            .map_err(|()| over)?;
        if !draw {
            return Ok(work);
        }
        let (width, height) = (bounds.width(), bounds.height());
        // The rows of `bounds` it covers: strips take whole tile rows.
        let tiles = tile_rows(&rows);
        let covered = match fill {
            Fill::Strips => {
                (tiles.start * TILE) as usize..((tiles.end * TILE) as usize).min(height)
            }
            Fill::Bands(_) => rows,
        };
        self.cover.reset(Bounds {
            y0: bounds.y0 + covered.start as i32,
            y1: bounds.y0 + covered.end as i32,
            ..bounds
        });
        let cover = self.cover.values_mut();
        match fill {
            // The coverage of filling the bounds as one job, which the
            // zeroed cover keeps where neither a strip nor a span lies.
            Fill::Strips => self
                .tiling
                .draw_rows(tiles, &mut self.executor, cover, width),
            Fill::Bands(band) => {
                for (top, cover) in covered
                    .clone()
                    .step_by(band)
                    .zip(cover.chunks_mut(band * width))
                {
                    self.batch.clear();
                    self.batch.push(
                        width as u32,
                        (covered.end - top).min(band) as u32,
                        shape.rule,
                        shape.supersample,
                        0,
                        &self.lines,
                        [0, top as i32 * UNIT * shape.factor()],
                    );
                    self.executor.job(&self.batch, 0, cover, width);
                }
            }
        }
        Ok(work)
    }
}

/// The tile rows that hold the pixel rows `rows`, at least one. O(1).
fn tile_rows(rows: &Range<usize>) -> Range<u32> {
    rows.start as u32 / TILE..(rows.end as u32).div_ceil(TILE)
}

/// The most fill work any fill or clip of `ops` takes, counted as the
/// executor counts it but each within the picture's device pixels `area`
/// rather than its layer's extent, which `area` holds, and without a
/// limit or drawing them: the executor's count within a smaller extent
/// crosses fewer cells but may split more lines at its left side, and
/// tiles strips from another corner. O(Σ (p + l + h + s)) for each
/// shape's p points and l lines, and the h tile rows its lines cross and
/// s strips and spans where it may fill as strips.
pub fn fill_work(ops: &[Op], area: Raster) -> u64 {
    let extent = Bounds::of(area);
    let mut rasterizer = Rasterizer::default();
    let mut most = 0;
    for op in ops {
        let shape = match op {
            Op::Fill {
                shape: Some(shape), ..
            } => shape,
            Op::Push(Group {
                clip: Some(shape), ..
            }) => shape,
            _ => continue,
        };
        let bounds = shape.pixels().intersect(&extent);
        if !bounds.is_empty()
            && let Ok((work, _)) = rasterizer.count(shape, bounds, &(0..bounds.height()), u64::MAX)
        {
            most = most.max(work);
        }
    }
    most
}

/// Pushes the parts of the edge from `a` to `b` that strips need besides
/// those within a box, `right` units wide and `bottom` high: those right of
/// it, those below it down to `floor`, the last tile row's bottom, and a
/// horizontal edge, which parts windings within a tile. The work of their
/// walks. O(1), but for lines too long for one piece ([`push_line`]).
#[inline(never)]
fn push_beyond(
    beyond: &mut Vec<Line>,
    a: [f64; 2],
    b: [f64; 2],
    right: f64,
    [bottom, floor]: [f64; 2],
) -> u64 {
    let mut work = 0;
    clip_edge(a, b, right, [0.0, bottom], |from, to, past| {
        if past {
            work += push_line(beyond, from, to);
        }
    });
    clip_edge(a, b, right, [bottom, floor], |from, to, _| {
        work += push_line(beyond, from, to);
    });
    if a[1] == b[1] && (0.0..floor).contains(&a[1]) {
        let x = |v: f64| v.clamp(0.0, right).round() as i32;
        let y = a[1].round() as i32;
        work += push_line(beyond, [x(a[0]), y], [x(b[0]), y]);
    }
    work
}

/// Clips the edge from `a` to `b`, in raster units from a box's corner,
/// to the rows from `rows[0]` to `rows[1]` units down and the box's
/// `right` units of width: parts above or below those rows dropped, and
/// parts left or right of the box moved onto its side, which keeps the
/// winding they carry into it. Gives `emit` each part's ends, rounded to
/// whole units, and whether it lies right of the box. O(1), with at most
/// three parts.
fn clip_edge(
    a: [f64; 2],
    b: [f64; 2],
    right: f64,
    rows: [f64; 2],
    mut emit: impl FnMut([i32; 2], [i32; 2], bool),
) {
    if a[1] == b[1] {
        return;
    }
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    // The parameter range within the rows.
    let (ta, tb) = ((rows[0] - a[1]) / dy, (rows[1] - a[1]) / dy);
    let (t0, t1) = (ta.min(tb).max(0.0), ta.max(tb).min(1.0));
    if t0 >= t1 {
        return;
    }
    let mut cuts = [t0, t1, t1, t1];
    let mut count = 2;
    if dx != 0.0 {
        for x in [0.0, right] {
            let t = (x - a[0]) / dx;
            if t0 < t && t < t1 {
                cuts[count] = t;
                count += 1;
            }
        }
    }
    let cuts = &mut cuts[..count];
    cuts.sort_by(f64::total_cmp);
    let point = |t: f64| -> [f64; 2] {
        if t == 0.0 {
            a
        } else if t == 1.0 {
            b
        } else {
            [a[0] + t * dx, a[1] + t * dy]
        }
    };
    let round = |v: f64| v.round() as i32;
    for pair in cuts.windows(2) {
        let (p, q) = (point(pair[0]), point(pair[1]));
        let middle = (p[0] + q[0]) * 0.5;
        let (px, qx) = if middle < 0.0 {
            (0.0, 0.0)
        } else if middle > right {
            (right, right)
        } else {
            (p[0].clamp(0.0, right), q[0].clamp(0.0, right))
        };
        emit(
            [round(px), round(p[1])],
            [round(qx), round(q[1])],
            middle > right,
        );
    }
}

/// What the executor does with a part of the picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pass {
    /// Charges its layers' and filters' memory only, to find whether it
    /// fits.
    Plan,
    /// Counts the work drawing it takes too.
    Count,
    Draw,
}

/// The executor's state: the layer stack and the memory it takes.
struct Executor<'a> {
    ops: &'a [Op],
    /// The pixels each op may cover ([`window::shapes`]), and what each
    /// group may paint ([`window::extents`]).
    shapes: Vec<Bounds>,
    extents: Vec<Extent<'a>>,
    /// The picture's pixels.
    area: Bounds,
    space: Space,
    /// The size it draws at.
    size: f32,
    pass: Pass,
    layers: Vec<Layer<'a>>,
    /// The windows of the groups in the part, in the order they open, and
    /// how many have.
    windows: Vec<Window>,
    opened: usize,
    /// The bytes of the images alive while it draws.
    images: u64,
    /// The pixels of the picture's own surface that its memory does not
    /// count.
    uncounted: u64,
    /// The bytes counted against [`MEMORY`]: the images', and the live
    /// layers' but for the uncounted pixels.
    live: u64,
    /// The pixel operations taken so far.
    work: u64,
    /// The most pixel operations the picture may take ([`max_work`]).
    limit: u64,
    /// The most fill work one fill or clip may take.
    fill_limit: u64,
    raster: Rasterizer,
}

/// Runs `ops` into a picture of the device pixels `area`, compositing in
/// `space`, each fill's and clip's coverage within [`max_fill_work`] of
/// `size`, the size it draws at: the pixels per em of a glyph's picture,
/// or the longer side of the area another draws in; and the picture, its
/// area's pixels first, within [`max_work`] of it. Where its layers would
/// pass [`MEMORY`], it draws in parts of whole rows, each in turn, which
/// give the pixels the whole would. A filter region too large for `size`
/// runs over what a part of the picture shows of it, whose result may round
/// otherwise ([`filter`]). O(ops × covered pixels), and for each part more,
/// O(n + p) for n ops and their shapes' p points, their lines' walks, and
/// what its filters repeat.
pub fn execute(ops: &[Op], area: Raster, space: Space, size: f32) -> Result<Picture, Error> {
    execute_spent(ops, area, space, size, &mut 0)
}

/// [`execute`] for a picture whose drawing has already taken `spent` of
/// its [`max_work`] of `size` in pixel operations, as an SVG's
/// compilation does, adding those it takes to `spent`, also when it
/// fails. O(ops × covered pixels).
pub fn execute_spent(
    ops: &[Op],
    area: Raster,
    space: Space,
    size: f32,
    spent: &mut u64,
) -> Result<Picture, Error> {
    let mut pixels = Vec::new();
    Executor::new(ops, area, space, size)?.run(Pass::Draw, spent, |part| {
        encode(part, space, &mut pixels);
    })?;
    Ok(Picture {
        width: area.width,
        height: area.height,
        pixels,
    })
}

/// [`execute_spent`] in [`Space::Srgb`] into `rows`, each the bytes of one
/// of the area's rows, top to bottom, in an [`Image`] that draws again as a
/// paint, as an SVG pattern's tile does. It draws beside `images`, the bytes
/// of all images alive, that one's and those that `ops` draw among them; and
/// before the picture's own surface exists, so its surface counts against
/// [`MEMORY`] only past the s² pixels that one may take, for s the size's
/// [`crate::raster::work_size`]. O(ops × covered pixels).
pub fn execute_image<'a>(
    ops: &[Op],
    area: Raster,
    size: f32,
    images: u64,
    spent: &mut u64,
    mut rows: impl Iterator<Item = &'a mut [u8]>,
) -> Result<(), Error> {
    let mut executor = Executor::new(ops, area, Space::Srgb, size)?;
    executor.uncounted = crate::raster::work_size(size).pow(2);
    executor.images = images;
    executor.run(Pass::Draw, spent, |part| {
        for (line, row) in part.chunks(area.width.max(1) as usize).zip(&mut rows) {
            for (&pixel, out) in line.iter().zip(row.chunks_exact_mut(4)) {
                out.copy_from_slice(&straight(pixel));
            }
        }
    })
}

/// Premultiplied `[r, g, b, a]` as straight bytes in its own space, NaN as
/// 0. O(1).
fn straight([r, g, b, a]: Pixel) -> [u8; 4] {
    let a = fraction(a);
    let [r, g, b] = [r, g, b].map(|c| match a > 0.0 {
        true => (f64::from(fraction(c / a)) * 255.0).round() as u8,
        false => 0,
    });
    [r, g, b, (a * 255.0).round() as u8]
}

/// The pixel operations [`execute_spent`] takes over `ops`, counted as it
/// counts them and within the same limits, without drawing: no coverage
/// is rasterised, no pixel shaded or composited, and no filter run. O(Σ (p +
/// l + h + s)) for each fill's and clip's p points and l lines, and the h
/// tile rows its lines cross and s strips and spans where it may fill as
/// strips, plus O(n + f) for n ops and their filters' f primitives' inputs,
/// all for each part the picture draws in.
pub fn work(ops: &[Op], area: Raster, space: Space, size: f32, spent: u64) -> Result<u64, Error> {
    let mut work = spent;
    Executor::new(ops, area, space, size)?.run(Pass::Count, &mut work, |_| {})?;
    Ok(work)
}

/// The bytes of the distinct images `ops` draw. O(n log n) for n image
/// paints.
fn image_bytes(ops: &[Op]) -> u64 {
    let mut images: Vec<&Arc<Image>> = ops
        .iter()
        .filter_map(|op| match op {
            Op::Fill {
                paint: Paint::Image(paint),
                ..
            } => Some(&paint.image),
            _ => None,
        })
        .collect();
    images.sort_by_key(|image| Arc::as_ptr(image));
    images.dedup_by(|a, b| Arc::ptr_eq(a, b));
    images.iter().map(|image| image.bytes()).sum()
}

impl<'a> Executor<'a> {
    /// One of `ops` over the picture `area`, drawn at `size` as for
    /// [`execute`], whose surface its memory leaves out. O(n log n + f + p)
    /// for n ops, their filters' f primitives' inputs, and their shapes' p
    /// points.
    fn new(ops: &'a [Op], area: Raster, space: Space, size: f32) -> Result<Executor<'a>, Error> {
        if area.width > MAX_SIDE || area.height > MAX_SIDE {
            return Err(Error::Size);
        }
        let area = Bounds::of(area);
        let shapes = window::shapes(ops);
        Ok(Executor {
            ops,
            extents: window::extents(ops, &shapes, area),
            shapes,
            area,
            space,
            size,
            pass: Pass::Plan,
            layers: Vec::new(),
            windows: Vec::new(),
            opened: 0,
            images: image_bytes(ops),
            uncounted: u64::MAX,
            live: 0,
            work: 0,
            limit: max_work(size),
            fill_limit: max_fill_work(size),
            raster: Rasterizer::default(),
        })
    }

    /// Runs the picture as `pass` does, whose drawing has taken `spent`,
    /// adding the pixel operations it takes, its surface's first, also when
    /// it fails, and giving `emit` the colour of each part it draws in, top
    /// to bottom. O(as for [`execute`], or for [`work`]).
    fn run(
        &mut self,
        pass: Pass,
        spent: &mut u64,
        mut emit: impl FnMut(&[Pixel]),
    ) -> Result<(), Error> {
        self.work = *spent;
        let surface = self.take(self.area.area());
        let result = surface.and_then(|()| self.halve(self.area, MAX_HALVINGS, pass, &mut emit));
        *spent = self.work;
        result
    }

    /// Runs the pixels `part` of the picture as `pass` does, giving `emit`
    /// their colour, or where the memory does not hold its layers, or a side
    /// its filters, each of its halves so, halved `halvings` times at most.
    /// It fails when a part does not fit however often it is halved: its
    /// images, or those a filter that runs over its whole region holds, are
    /// the same in every part. Every halving counts the two halves' ops and
    /// points as work, which bounds what finding and drawing the parts adds.
    /// O(k × (n + f) + p) for k parts, n ops, their filters' f primitives'
    /// inputs, and their shapes' p points, and as for [`Self::part`] for
    /// each.
    fn halve(
        &mut self,
        part: Bounds,
        halvings: u32,
        pass: Pass,
        emit: &mut impl FnMut(&[Pixel]),
    ) -> Result<(), Error> {
        self.windows = window::windows(&self.extents, self.area, part, self.size);
        let most = window::bytes(&self.extents, &self.windows);
        let fits = most.is_some_and(|bytes| self.images + self.surface(part) + bytes <= MEMORY);
        if !fits {
            match self.part(part, Pass::Plan) {
                Err(Error::Memory | Error::Size) if halvings > 0 && part.height() > 1 => {
                    self.take(2 * self.part_work())?;
                    let mut halves = part.halves().into_iter();
                    return halves.try_for_each(|half| self.halve(half, halvings - 1, pass, emit));
                }
                planned => planned?,
            };
        }
        emit(self.part(part, pass)?.values());
        Ok(())
    }

    /// The bytes of the picture's own surface over `part` that count against
    /// the memory. O(1).
    fn surface(&self, part: Bounds) -> u64 {
        part.area().saturating_sub(self.uncounted) * size_of::<Pixel>() as u64
    }

    /// The pixel operations that a part of the picture counts for reading
    /// its ops again: [`PLAN_WORK`] for each and for each primitive of their
    /// filters, and one for each point of their shapes, stop of their
    /// gradients, and input of the primitives. O(n + f) for n ops and their
    /// filters' f primitives' inputs.
    fn part_work(&self) -> u64 {
        let points = |shape: &Option<Shape>| match shape {
            Some(shape) => shape.polygons.points.len(),
            None => 0,
        };
        let read = |op: &Op| match op {
            Op::Fill { shape, paint } => (1, points(shape) + paint.stops()),
            Op::Push(Group { clip, filter, .. }) => match filter {
                Some(filter) => (1 + filter.primitives.len(), points(clip) + filter.inputs()),
                None => (1, points(clip)),
            },
            Op::Mask(_) | Op::Pop => (1, 0),
        };
        let work = |(steps, values): (usize, usize)| PLAN_WORK * steps as u64 + values as u64;
        self.ops.iter().map(|op| work(read(op))).sum()
    }

    /// Runs the ops as `pass` does over the pixels `part` of the picture,
    /// whose windows are set ([`window::windows`]), and returns their colour.
    /// O(ops × covered pixels) to draw, O(n + f) to plan for n ops and their
    /// filters' f primitives' inputs, and as for [`work`] to count.
    fn part(&mut self, part: Bounds, pass: Pass) -> Result<Plane<Pixel>, Error> {
        (self.pass, self.opened) = (pass, 0);
        self.live = self.images;
        self.charge(self.surface(part))?;
        let mut root = Layer::new(self.area, part, Role::Root);
        root.plane = self.blank(part);
        self.layers.clear();
        self.layers.push(root);
        let mut depth = 0;
        let ops = self.ops;
        for (index, op) in ops.iter().enumerate() {
            let pixels = self.shapes[index];
            match op {
                Op::Fill { shape, paint } => self.fill(shape.as_ref(), pixels, paint)?,
                Op::Push(group) => {
                    depth += 1;
                    if depth > MAX_DEPTH {
                        return Err(Error::Depth);
                    }
                    self.push(group, pixels)?;
                }
                Op::Mask(kind) => self.mask(*kind)?,
                Op::Pop => {
                    if depth == 0 {
                        return Err(Error::Unbalanced);
                    }
                    depth -= 1;
                    self.pop()?;
                }
            }
        }
        if self.layers.len() != 1 {
            return Err(Error::Unbalanced);
        }
        Ok(self.layers.pop().expect("the root layer").plane)
    }

    fn draws(&self) -> bool {
        self.pass == Pass::Draw
    }

    fn top(&mut self) -> &mut Layer<'a> {
        self.layers.last_mut().expect("the root layer")
    }

    /// Makes the top layer hold its window's pixels, when it does not yet.
    /// O(p) for its p pixels.
    fn hold(&mut self) -> Result<(), Error> {
        let top = self.top();
        let window = top.window;
        if top.plane.window() != window {
            self.spend(window.area())?;
            self.top().plane = self.plane(window)?;
        }
        Ok(())
    }

    /// Fills `shape`, which may cover `pixels`, or the whole top layer, with
    /// `paint`. O(p log s) for p pixels covered and s gradient stops, plus
    /// the rasterization.
    fn fill(&mut self, shape: Option<&Shape>, pixels: Bounds, paint: &Paint) -> Result<(), Error> {
        let Some(shader) = Shader::new(paint, self.space) else {
            return Ok(());
        };
        let layer = self.top();
        let bounds = pixels.intersect(&layer.frame);
        layer.dirty = layer.dirty.union(&bounds);
        let drawn = bounds.intersect(&layer.window);
        if drawn.is_empty() {
            return Ok(());
        }
        if let Some(shape) = shape {
            self.rasterize(shape, bounds, drawn)?;
        }
        self.spend(drawn.area())?;
        self.hold()?;
        if !self.draws() {
            return Ok(());
        }
        let layer = self.layers.last_mut().expect("the root layer");
        for y in drawn.y0..drawn.y1 {
            let cover = shape.map(|_| self.raster.cover.span(y, drawn.x0, drawn.x1));
            let span = layer.plane.span_mut(y, drawn.x0, drawn.x1);
            for (i, (x, d)) in (drawn.x0..).zip(span).enumerate() {
                let coverage = match cover {
                    Some(cover) if cover[i] == 0 => continue,
                    Some(cover) => f32::from(cover[i]) / 255.0,
                    None => 1.0,
                };
                let color = shader.at(f64::from(x) + 0.5, f64::from(y) + 0.5);
                let s = color.map(|v| v * coverage);
                let keep = 1.0 - s[3];
                *d = std::array::from_fn(|k| s[k] + d[k] * keep);
            }
        }
        Ok(())
    }

    /// The pixel operations left of the picture's limit.
    fn left(&self) -> u64 {
        self.limit.saturating_sub(self.work)
    }

    /// Rasterizes the rows of `shape` that `drawn` holds within `bounds`
    /// into the coverage, charging the work, unless the part is only
    /// planned. O(as for [`Rasterizer::rasterize`]).
    fn rasterize(&mut self, shape: &Shape, bounds: Bounds, drawn: Bounds) -> Result<(), Error> {
        if self.pass == Pass::Plan {
            return Ok(());
        }
        let (left, limit, draws) = (self.left(), self.fill_limit, self.draws());
        let work = self
            .raster
            .rasterize(shape, bounds, drawn, left, limit, draws)?;
        self.take(work)
    }

    /// Charges `operations` pixel operations against the picture's limit,
    /// unless the part is only planned.
    fn spend(&mut self, operations: u64) -> Result<(), Error> {
        if self.pass == Pass::Plan {
            return Ok(());
        }
        self.take(operations)
    }

    /// Charges `operations` pixel operations against the picture's limit.
    fn take(&mut self, operations: u64) -> Result<(), Error> {
        self.work = self.work.saturating_add(operations);
        if self.work > self.limit {
            Err(Error::Work)
        } else {
            Ok(())
        }
    }

    /// Charges `bytes` against the memory limit.
    fn charge(&mut self, bytes: u64) -> Result<(), Error> {
        self.live += bytes;
        if self.live > MEMORY {
            Err(Error::Memory)
        } else {
            Ok(())
        }
    }

    /// Takes `bytes`, freed, off the memory limit's charge.
    fn release(&mut self, bytes: u64) {
        self.live -= bytes;
    }

    /// Zeros over `window`, their bytes charged, which hold no value unless
    /// the part draws. O(p) for its p pixels to draw, else O(1).
    fn plane<T: Copy + Default>(&mut self, window: Bounds) -> Result<Plane<T>, Error> {
        self.charge(window.area() * size_of::<T>() as u64)?;
        Ok(self.blank(window))
    }

    /// [`Self::plane`], uncharged. O(p) for its p pixels to draw, else O(1).
    fn blank<T: Copy + Default>(&self, window: Bounds) -> Plane<T> {
        if self.draws() {
            Plane::new(window)
        } else {
            Plane::counted(window)
        }
    }

    /// Opens `group`, whose clip may cover `pixels`: a layer within the top
    /// layer's frame and the clip, or over its filter's, and the clip's
    /// coverage. O(p) for the coverage's p pixels, plus the clip's
    /// rasterization.
    fn push(&mut self, group: &'a Group, pixels: Bounds) -> Result<(), Error> {
        let window = self.windows.get(self.opened).cloned();
        let window = window.ok_or(Error::Unbalanced)?;
        self.opened += 1;
        let filtered = group.filter.is_some();
        if filtered && window.frame.width().max(window.frame.height()) > MAX_SIDE as usize {
            return Err(Error::Size);
        }
        let clip = match &group.clip {
            None => None,
            Some(_) if window.effect.is_empty() => Some(Plane::default()),
            Some(shape) => {
                // Coverage of at most MAX_SIDE² bytes, charged where it is
                // kept.
                let around = if filtered {
                    window.frame
                } else {
                    self.top().frame
                };
                // They hold the effect's, so at least one.
                let bounds = pixels.intersect(&around);
                let effect = window.effect;
                self.rasterize(shape, bounds, effect)?;
                let mut cover = self.plane(effect)?;
                for (y, row) in cover.rows_mut() {
                    row.copy_from_slice(self.raster.cover.span(y, effect.x0, effect.x1));
                }
                Some(cover)
            }
        };
        self.layers.push(Layer::new(
            window.frame,
            window.content,
            Role::Group(group, window, clip),
        ));
        Ok(())
    }

    /// Starts the mask of the top group. O(1).
    fn mask(&mut self, kind: MaskKind) -> Result<(), Error> {
        let Role::Group(_, window, _) = &self.top().role else {
            return Err(Error::Unbalanced);
        };
        let layer = Layer::new(window.frame, window.effect, Role::Mask(kind));
        self.layers.push(layer);
        Ok(())
    }

    /// Closes the top group, with its mask if it has one, compositing it
    /// onto the layer below. O(p) for the p pixels it composites, plus its
    /// filter's cost.
    fn pop(&mut self) -> Result<(), Error> {
        let mut layer = self.layers.pop().expect("the root layer");
        let mut mask = None;
        if let Role::Mask(kind) = layer.role {
            mask = Some((kind, layer.plane));
            layer = self.layers.pop().expect("a mask's group");
        }
        let Role::Group(group, window, clip) = layer.role else {
            return Err(Error::Unbalanced);
        };
        let mut content = layer.plane;
        if let Some(filter) = &group.filter {
            content = self.run_filter(filter, &window.spans, content, layer.frame)?;
            layer.dirty = layer.frame;
        }
        let parent = self.top();
        let reached = if group.mode.keeps_backdrop() {
            layer.dirty
        } else {
            parent.dirty.union(&layer.dirty).intersect(&layer.frame)
        }
        .intersect(&parent.frame);
        parent.dirty = parent.dirty.union(&reached);
        let region = reached.intersect(&window.effect);
        if !region.is_empty() {
            self.spend(region.area())?;
            self.hold()?;
            if self.draws() {
                let mask = mask.as_ref();
                self.composite(group, region, &content, clip.as_ref(), mask);
            }
        }
        self.release(content.bytes() + clip.map_or(0, |clip| clip.bytes()));
        self.release(mask.map_or(0, |(_, mask)| mask.bytes()));
        Ok(())
    }

    /// Composites `content` onto the top layer's pixels in `region` with
    /// the opacity and mode of `group`, limited by its clip's coverage,
    /// which is kept over all of `region`, and its mask. O(p) for the p
    /// pixels of `region`.
    fn composite(
        &mut self,
        group: &Group,
        region: Bounds,
        content: &Plane<Pixel>,
        clip: Option<&Plane<u8>>,
        mask: Option<&(MaskKind, Plane<Pixel>)>,
    ) {
        let opacity = fraction(group.opacity);
        let plane = &mut self.top().plane;
        for y in region.y0..region.y1 {
            let content = content.row(y);
            let clip = clip.map(|clip| clip.span(y, region.x0, region.x1));
            let mask = mask.map(|(kind, mask)| (kind, mask.row(y)));
            let span = plane.span_mut(y, region.x0, region.x1);
            for (i, (x, d)) in (region.x0..).zip(span).enumerate() {
                let mut effect = clip.map_or(1.0, |clip| f32::from(clip[i]) / 255.0);
                if let Some((kind, mask)) = &mask {
                    let m = mask.at(x);
                    effect *= fraction(match kind {
                        MaskKind::Alpha => m[3],
                        MaskKind::Luminance => 0.2125 * m[0] + 0.7154 * m[1] + 0.0721 * m[2],
                    });
                }
                if effect == 0.0 {
                    continue;
                }
                let s = content.at(x).map(|v| v * opacity);
                let r = blend::composite(group.mode, s, *d);
                *d = std::array::from_fn(|k| d[k] + (r[k] - d[k]) * effect);
            }
        }
    }
}

/// The linear-light value at each midpoint between two consecutive
/// sRGB-encoded bytes: a value encodes, rounded to nearest, to the count
/// of midpoints at or below it. O(256) once.
fn encode_thresholds() -> &'static [f32; 255] {
    static TABLE: OnceLock<[f32; 255]> = OnceLock::new();
    TABLE.get_or_init(|| std::array::from_fn(|i| srgb_decode((i as f64 + 0.5) / 255.0) as f32))
}

/// A linear-light value on 0 to 1 sRGB-encoded to the nearest byte. O(log
/// 256).
fn encode_byte(value: f32) -> u8 {
    encode_thresholds().partition_point(|&t| t <= value) as u8
}

/// Appends premultiplied layer pixels in `space` to `out` as atlas-encoded
/// RGBA8, NaN as 0. O(p) for p pixels.
fn encode(pixels: &[[f32; 4]], space: Space, out: &mut Vec<u8>) {
    out.reserve(pixels.len() * 4);
    for &[r, g, b, a] in pixels {
        let a = fraction(a);
        let color = [r, g, b].map(|c| match space {
            Space::Linear => fraction(c).min(a),
            Space::Srgb if a > 0.0 => srgb_decode(f64::from(fraction(c / a))) as f32 * a,
            Space::Srgb => 0.0,
        });
        let [r, g, b] = color.map(encode_byte);
        out.extend_from_slice(&[r, g, b, (a * 255.0).round() as u8]);
    }
}
