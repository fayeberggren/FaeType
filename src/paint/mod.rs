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
//! into a layer over the filter's region, whatever its parent's extent,
//! and its content is replaced by the filter's result first. Opacity
//! multiplies the group's content; the clip's coverage and the mask's
//! values limit where the composite takes effect, blending the backdrop
//! toward the composited result, so outside the clip even a clearing mode
//! leaves the backdrop as it was.
//!
//! Layers hold premultiplied `f32` colour in the picture's [`Space`]:
//! linear light for COLR, whose composites and blends compute in linear
//! light, or sRGB-encoded values for SVG, whose groups composite in them.
//! Paints are sampled at pixel centres. The finished picture is written in
//! the atlas encoding ([`Picture`]).
//!
//! Limits: groups nest at most [`MAX_DEPTH`] deep; a picture is at most
//! [`MAX_SIDE`] pixels a side, so every layer is too; and the layers alive
//! at once, their clip coverage, and the decoded images the ops draw total
//! at most [`MEMORY`] bytes, the picture's own surface not counted; each
//! fill's and clip's coverage takes at most [`max_fill_work`] of the size
//! the caller draws at; and the picture takes at most [`max_work`] of
//! that size in pixel operations, its own surface's pixels among them.
//! Passing a limit abandons the picture with an [`Error`], which the
//! caller maps to its fallback. Cost O(ops × covered pixels).

pub mod blend;
pub mod filter;
pub mod gradient;
#[cfg(test)]
mod tests;

use std::fmt;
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
    line_work, push_line, resolve_work,
};
use crate::strips::{self, TILE, Tiling};
use gradient::Shader;

/// The deepest groups nest.
pub const MAX_DEPTH: usize = 64;

/// The widest and tallest picture: the decoders' 4.096 pixels.
pub const MAX_SIDE: u32 = crate::image::MAX_DIMENSION;

/// The bytes the live layers, their clip coverage, and the decoded images
/// of one picture may take: 64 MiB, a template choice.
pub const MEMORY: u64 = 64 << 20;

/// The most pixel operations one picture may take at any size, the cap of
/// [`max_work`]: 2³⁰, a template choice, about 64 passes over a picture of
/// [`MAX_SIDE`]² pixels.
pub const MAX_WORK: u64 = 1 << 30;

/// The most pixel operations one picture drawn at `size` may take, each
/// pixel of its own surface, a pixel a fill shades, a layer clears or
/// composites, or a raster cell its coverage resolves, and [`CROSSING`]
/// for each cell a coverage line's walk crosses ([`line_work`]) and for
/// each line each band of coverage rows after the first sets up, or each
/// tile row it crosses where a supersampled coverage fills as sparse
/// strips, charged before the coverage is rasterised: 2²² + 2¹⁰ s² for s
/// its [`crate::raster::work_size`], at most [`MAX_WORK`], which it
/// reaches from 1.022 px. The floor covers a detailed picture's many line
/// walks at small sizes, and 2¹⁰ s² is 256 operations a pixel of a picture
/// 2 em a side. O(1).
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

    pub(crate) fn pixels(&self) -> &[u8] {
        &self.pixels
    }

    fn bytes(&self) -> u64 {
        self.pixels.len() as u64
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
    /// The live layers and images pass [`MEMORY`].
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

/// Device pixels from (`x0`, `y0`) to (`x1`, `y1`), half-open; empty when
/// either side is not positive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Bounds {
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
}

impl Bounds {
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
        (self.x1 - self.x0).max(0) as usize
    }

    fn height(&self) -> usize {
        (self.y1 - self.y0).max(0) as usize
    }

    fn area(&self) -> u64 {
        self.width() as u64 * self.height() as u64
    }

    fn intersect(&self, other: &Bounds) -> Bounds {
        let b = Bounds {
            x0: self.x0.max(other.x0),
            y0: self.y0.max(other.y0),
            x1: self.x1.min(other.x1),
            y1: self.y1.min(other.y1),
        };
        if b.is_empty() { Bounds::EMPTY } else { b }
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
enum Role {
    /// The picture's surface.
    Root,
    /// A group's content, with its clip's coverage over the layer, empty
    /// where the executor only counts.
    Group(Group, Option<Vec<u8>>),
    /// The mask of the group below it.
    Mask(MaskKind),
}

#[derive(Debug)]
struct Layer {
    /// The pixels it holds.
    extent: Bounds,
    /// Premultiplied colour, `extent`'s rows top to bottom, or none where
    /// the executor only counts.
    pixels: Vec<[f32; 4]>,
    /// The pixels drawn so far, within `extent`.
    dirty: Bounds,
    role: Role,
}

impl Layer {
    /// A transparent layer over `extent`, holding its pixels where `draw`
    /// is set. O(p) for those p pixels.
    fn new(extent: Bounds, role: Role, draw: bool) -> Layer {
        Layer {
            extent,
            pixels: vec![[0.0; 4]; if draw { extent.area() as usize } else { 0 }],
            dirty: Bounds::EMPTY,
            role,
        }
    }

    /// The bytes it takes to draw, its clip's coverage included. O(1).
    fn bytes(&self) -> u64 {
        let clip = u64::from(matches!(self.role, Role::Group(_, Some(_))));
        self.extent.area() * (16 + clip)
    }

    /// The index of device pixel (`x`, `y`) in its pixels, which must lie
    /// within the extent.
    fn index(&self, x: i32, y: i32) -> usize {
        (y - self.extent.y0) as usize * self.extent.width() + (x - self.extent.x0) as usize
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
    /// `beyond` holds while it counts ([`Rasterizer::count_strips`]).
    lines: Vec<Line>,
    beyond: Vec<Line>,
    tiling: Tiling,
    /// The last coverage, its bounds' width a row.
    cover: Vec<u8>,
}

impl Rasterizer {
    /// Makes the lines of `shape` within `extent` into `lines` and counts
    /// the work rasterizing them takes, stopping once that passes `limit`,
    /// with `Err` and the lines so far: [`line_work`] for its lines, and
    /// in bands of rows that fit the path renderer's scratch, the cells
    /// resolved and [`CROSSING`] for each line each band after the first
    /// sets up; or, for a supersampled shape past an atlas entry
    /// ([`MAX_ENTRY`]) a side, whichever counts less of that and its
    /// sparse strips ([`Self::count_strips`]). Its pixels within `extent`,
    /// the work, and how it fills, `None` when it covers none there. O(p +
    /// min(l, limit)) for p points and l lines, and O(h + s) more for
    /// strips, for h tile rows their lines cross and s strips and spans.
    fn count(
        &mut self,
        shape: &Shape,
        extent: Bounds,
        limit: u64,
    ) -> Result<Option<(Bounds, u64, Fill)>, ()> {
        let Some([x0, y0, x1, y1]) = shape.polygons.bounds() else {
            return Ok(None);
        };
        let bounds = Bounds {
            x0: x0.div_euclid(UNIT),
            y0: y0.div_euclid(UNIT),
            x1: -(-x1).div_euclid(UNIT),
            y1: -(-y1).div_euclid(UNIT),
        }
        .intersect(&extent);
        if bounds.is_empty() {
            return Ok(None);
        }
        let factor = if shape.supersample {
            crate::raster::SUPERSAMPLE as i32
        } else {
            1
        };
        let (width, height) = (bounds.width(), bounds.height());
        let unit = f64::from(UNIT * factor);
        let (right, bottom) = (width as f64 * unit, height as f64 * unit);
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
        // Bands of rows whose cells and coverage words fit the scratch,
        // each setting up every line's walk, which it takes only within its
        // rows.
        let f = factor as usize;
        let words_per_row = width * f * f + width.div_ceil(4);
        let band = ((SCRATCH as usize / 4) / words_per_row).clamp(1, height);
        if shape.supersample
            && width.max(height) > MAX_ENTRY as usize
            && let Some((work, fill)) = self.count_strips(shape, at, width, height, band, limit)?
        {
            return Ok(Some((bounds, work, fill)));
        }
        let mut work = resolve_work(width as u32, height as u32, shape.supersample);
        self.lines.clear();
        if work > limit {
            return Err(());
        }
        for contour in shape.polygons.contours() {
            for (index, &point) in contour.iter().enumerate() {
                let next = contour[(index + 1) % contour.len()];
                let start = self.lines.len();
                clip_edge(
                    at(point),
                    at(next),
                    right,
                    [0.0, bottom],
                    |from, to, past| {
                        if !past {
                            push_line(&mut self.lines, from, to);
                        }
                    },
                );
                work = self.lines[start..]
                    .iter()
                    .fold(work, |work, line| work.saturating_add(line_work(line)));
                if work > limit {
                    return Err(());
                }
            }
        }
        let bands = height.div_ceil(band) as u64;
        work = work.saturating_add(CROSSING * self.lines.len() as u64 * (bands - 1));
        if work > limit {
            return Err(());
        }
        Ok(Some((bounds, work, Fill::Bands(band))))
    }

    /// [`Self::count`] of a supersampled shape, `at` placing its points in
    /// raster units from the corner of its bounds, `width` × `height`
    /// pixels, its bands of `band` rows: the lesser count of its sparse
    /// strips ([`strips::fill_work`]), with the walks of the lines they need
    /// beyond its bounds ([`clip_edge`]), and of its bands, which, once it
    /// tiles them, count [`CROSSING`] more for each hit the strips binned,
    /// and how it fills; `None` once its lines' walks pass `limit` or its
    /// tiling could pass the scratch a band takes. It tiles only where
    /// strips may count less, and where bands within `limit` stay within it
    /// counting the most hits the strips could bin. O(p + min(l, limit) +
    /// h + s) for p points, l lines, h tile rows they cross, and s strips
    /// and spans.
    #[inline(never)]
    fn count_strips(
        &mut self,
        shape: &Shape,
        at: impl Fn([i32; 2]) -> [f64; 2],
        width: usize,
        height: usize,
        band: usize,
        limit: u64,
    ) -> Result<Option<(u64, Fill)>, ()> {
        let unit = f64::from(UNIT * SUPERSAMPLE as i32);
        let (right, bottom) = (width as f64 * unit, height as f64 * unit);
        // Strips take lines through each tile row whole, down to the last
        // one's bottom.
        let floor = height.next_multiple_of(TILE as usize) as f64 * unit;
        let (mut work, mut beyond_work) = (0u64, 0u64);
        self.lines.clear();
        self.beyond.clear();
        let walk = |work: u64, line: &Line| work.saturating_add(line_work(line));
        // The most hits lines and their walks make: 2 a line, and one for
        // each tile row a walk crosses, 64 of the rows its work counts.
        let most_hits = |lines: usize, walks: u64| {
            2 * lines as u64 + walks / (CROSSING * u64::from(TILE * SUPERSAMPLE))
        };
        for contour in shape.polygons.contours() {
            for (index, &point) in contour.iter().enumerate() {
                let next = contour[(index + 1) % contour.len()];
                let (a, b) = (at(point), at(next));
                let (lines, beyond) = (&mut self.lines, &mut self.beyond);
                let (start, beyond_start) = (lines.len(), beyond.len());
                // The parts within the bounds; besides, the parts right of
                // them and below them down to the last tile row's bottom,
                // and horizontal edges, which part windings within a tile.
                clip_edge(a, b, right, [0.0, bottom], |from, to, past| {
                    push_line(if past { &mut *beyond } else { &mut *lines }, from, to);
                });
                clip_edge(a, b, right, [bottom, floor], |from, to, _| {
                    push_line(beyond, from, to);
                });
                if a[1] == b[1] && (0.0..floor).contains(&a[1]) {
                    let x = |v: f64| v.clamp(0.0, right).round() as i32;
                    let y = a[1].round() as i32;
                    push_line(beyond, [x(a[0]), y], [x(b[0]), y]);
                }
                work = lines[start..].iter().fold(work, walk);
                beyond_work = beyond[beyond_start..].iter().fold(beyond_work, walk);
                let walks = work.saturating_add(beyond_work);
                let hits = most_hits(lines.len() + beyond.len(), walks);
                if walks > limit || hits.saturating_mul(HIT_BYTES) > SCRATCH {
                    return Ok(None);
                }
            }
        }
        let bands = height.div_ceil(band) as u64;
        let mut banded = work
            .saturating_add(resolve_work(width as u32, height as u32, true))
            .saturating_add(CROSSING * self.lines.len() as u64 * (bands - 1));
        // Strips where they may count less, as their walks and a hit for
        // each line within the tile rows do, and where gathering them, which
        // bands then count too, cannot take bands within the limit past it.
        let (lines, walks) = (
            self.lines.len() + self.beyond.len(),
            work.saturating_add(beyond_work),
        );
        let least = walks.saturating_add(CROSSING * lines as u64);
        let gathering = CROSSING * most_hits(lines, walks);
        if least < banded && (banded > limit || banded.saturating_add(gathering) <= limit) {
            let within = self.lines.len();
            self.lines.append(&mut self.beyond);
            let strips = walks.saturating_add(strips::fill_work(
                &self.lines,
                width as u32,
                height as u32,
                true,
                shape.rule,
                &mut self.tiling,
            ));
            // Tiled, bands too take gathering the strips' hits.
            banded = banded.saturating_add(CROSSING * self.tiling.hits() as u64);
            if strips < banded {
                return if strips > limit {
                    Err(())
                } else {
                    Ok(Some((strips, Fill::Strips)))
                };
            }
            self.lines.truncate(within);
        }
        if banded > limit {
            return Err(());
        }
        Ok(Some((banded, Fill::Bands(band))))
    }

    /// Rasterizes `shape` within `extent` into `cover`, returning the
    /// pixels it may cover there and the work it took ([`Self::count`]),
    /// `None` when none, the work counted before any band runs:
    /// [`Error::Fill`] past `fill_limit`, else [`Error::Work`] past `left`,
    /// `cover` then unchanged, as it also is unless `draw` is set. In bands,
    /// O(p + min(l × b + c + r, limit)) for p points, l lines, b bands of
    /// rows that fit the path renderer's scratch, c cells crossed, r raster
    /// pixels, and the lesser limit, all of which but the points it counts;
    /// as strips, O(p + min(l + h + s + c + t, limit) + r) for h tile rows
    /// the lines cross, s strips and spans, and t raster pixels of the
    /// strips' tiles, all of which but the points and the r pixels it zeroes
    /// it counts; O(p + min(l + h + s, limit)) unless `draw` is set.
    fn rasterize(
        &mut self,
        shape: &Shape,
        extent: Bounds,
        left: u64,
        fill_limit: u64,
        draw: bool,
    ) -> Result<Option<(Bounds, u64)>, Error> {
        let over = if fill_limit < left {
            Error::Fill
        } else {
            Error::Work
        };
        let Some((bounds, work, fill)) = self
            .count(shape, extent, left.min(fill_limit))
            .map_err(|()| over)?
        else {
            return Ok(None);
        };
        if !draw {
            return Ok(Some((bounds, work)));
        }
        let factor = if shape.supersample {
            crate::raster::SUPERSAMPLE as i32
        } else {
            1
        };
        let (width, height) = (bounds.width(), bounds.height());
        self.cover.clear();
        self.cover.resize(width * height, 0);
        match fill {
            // The coverage of filling the bounds as one job, which the
            // zeroed cover keeps where neither a strip nor a span lies.
            Fill::Strips => self.tiling.draw(&mut self.executor, &mut self.cover, width),
            Fill::Bands(band) => {
                for top in (0..height).step_by(band) {
                    let rows = band.min(height - top);
                    self.batch.clear();
                    self.batch.push(
                        width as u32,
                        rows as u32,
                        shape.rule,
                        shape.supersample,
                        0,
                        &self.lines,
                        [0, top as i32 * UNIT * factor],
                    );
                    self.executor
                        .job(&self.batch, 0, &mut self.cover[top * width..], width);
                }
            }
        }
        Ok(Some((bounds, work)))
    }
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
        if let Ok(Some((_, work, _))) = rasterizer.count(shape, extent, u64::MAX) {
            most = most.max(work);
        }
    }
    most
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

/// The executor's state: the layer stack and the memory it takes.
struct Executor {
    space: Space,
    layers: Vec<Layer>,
    /// The bytes of the live layers but the root, and of the images.
    live: u64,
    /// The pixel operations taken so far.
    work: u64,
    /// The most pixel operations the picture may take ([`max_work`]).
    limit: u64,
    /// The most fill work one fill or clip may take.
    fill_limit: u64,
    raster: Rasterizer,
    /// Whether it draws, or only counts the work drawing takes.
    draw: bool,
}

/// Runs `ops` into a picture of the device pixels `area`, compositing in
/// `space`, each fill's and clip's coverage within [`max_fill_work`] of
/// `size`, the size it draws at: the pixels per em of a glyph's picture,
/// or the longer side of the area another draws in; and the picture, its
/// area's pixels first, within [`max_work`] of it. O(ops × covered
/// pixels).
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
    let root = run(ops, area, space, size, spent, true)?;
    Ok(Picture {
        width: area.width,
        height: area.height,
        pixels: encode(&root.pixels, space),
    })
}

/// [`execute_spent`] into an [`Image`], straight sRGB-encoded RGBA8, for
/// drawing again as a paint, as an SVG pattern's tile is. O(ops × covered
/// pixels).
pub fn execute_image(
    ops: &[Op],
    area: Raster,
    space: Space,
    size: f32,
    spent: &mut u64,
) -> Result<Image, Error> {
    let root = run(ops, area, space, size, spent, true)?;
    let mut pixels = Vec::with_capacity(root.pixels.len() * 4);
    for &[r, g, b, a] in &root.pixels {
        let a = fraction(a);
        let color = [r, g, b].map(|c| {
            if a <= 0.0 {
                return 0;
            }
            let c = f64::from(fraction(c / a));
            let c = match space {
                Space::Linear => crate::image::color::srgb_encode(c),
                Space::Srgb => c,
            };
            (c * 255.0).round() as u8
        });
        pixels.extend(color);
        pixels.push((a * 255.0).round() as u8);
    }
    Image::new(area.width, area.height, pixels).ok_or(Error::Size)
}

/// The pixel operations [`execute_spent`] takes over `ops`, counted as it
/// counts them and within the same limits, without drawing: no coverage
/// is rasterised, no layer's pixels held, and no filter run. O(Σ (p + l +
/// h + s)) for each fill's and clip's p points and l lines, and the h tile
/// rows its lines cross and s strips and spans where it may fill as
/// strips, plus the primitives and inputs of each filter.
pub fn work(ops: &[Op], area: Raster, space: Space, size: f32, spent: u64) -> Result<u64, Error> {
    let mut work = spent;
    run(ops, area, space, size, &mut work, false).map(|_| work)
}

/// Runs `ops` into the root layer over `area`, drawn at `size` as for
/// [`execute`], adding the pixel operations it takes to `spent`, also
/// when it fails, and returns the layer; unless `draw` is set, only
/// counting them ([`work`]). O(ops × covered pixels).
fn run(
    ops: &[Op],
    area: Raster,
    space: Space,
    size: f32,
    spent: &mut u64,
    draw: bool,
) -> Result<Layer, Error> {
    if area.width > MAX_SIDE || area.height > MAX_SIDE {
        return Err(Error::Size);
    }
    let limit = max_work(size);
    *spent = spent.saturating_add(u64::from(area.width) * u64::from(area.height));
    if *spent > limit {
        return Err(Error::Work);
    }
    let extent = Bounds::of(area);
    let mut executor = Executor {
        space,
        layers: vec![Layer::new(extent, Role::Root, draw)],
        live: image_bytes(ops),
        work: *spent,
        limit,
        fill_limit: max_fill_work(size),
        raster: Rasterizer::default(),
        draw,
    };
    let root = executor.run(ops);
    *spent = executor.work;
    root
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

impl Executor {
    /// Runs `ops` over the root layer and returns it. O(ops × covered
    /// pixels).
    fn run(&mut self, ops: &[Op]) -> Result<Layer, Error> {
        if self.live > MEMORY {
            return Err(Error::Memory);
        }
        let mut depth = 0;
        for op in ops {
            match op {
                Op::Fill { shape, paint } => self.fill(shape.as_ref(), paint)?,
                Op::Push(group) => {
                    depth += 1;
                    if depth > MAX_DEPTH {
                        return Err(Error::Depth);
                    }
                    self.push(group)?;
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
        Ok(self.layers.pop().expect("the root layer"))
    }

    fn top(&mut self) -> &mut Layer {
        self.layers.last_mut().expect("the root layer")
    }

    /// Fills `shape`, or the whole top layer, with `paint`. O(p log s)
    /// for p pixels covered and s gradient stops, plus the rasterization.
    fn fill(&mut self, shape: Option<&Shape>, paint: &Paint) -> Result<(), Error> {
        let Some(shader) = Shader::new(paint, self.space) else {
            return Ok(());
        };
        let extent = self.top().extent;
        let bounds = match shape {
            None => extent,
            Some(shape) => {
                match self.raster.rasterize(
                    shape,
                    extent,
                    self.left(),
                    self.fill_limit,
                    self.draw,
                )? {
                    Some((bounds, work)) => {
                        self.spend(work)?;
                        bounds
                    }
                    None => return Ok(()),
                }
            }
        };
        if bounds.is_empty() {
            return Ok(());
        }
        self.spend(bounds.area())?;
        if !self.draw {
            let layer = self.top();
            layer.dirty = layer.dirty.union(&bounds);
            return Ok(());
        }
        let cover = shape.map(|_| self.raster.cover.as_slice());
        let layer = self.layers.last_mut().expect("the root layer");
        let width = bounds.width();
        for y in bounds.y0..bounds.y1 {
            let row = (y - bounds.y0) as usize * width;
            for x in bounds.x0..bounds.x1 {
                let coverage = match cover {
                    Some(cover) => {
                        let c = cover[row + (x - bounds.x0) as usize];
                        if c == 0 {
                            continue;
                        }
                        f32::from(c) / 255.0
                    }
                    None => 1.0,
                };
                let color = shader.at(f64::from(x) + 0.5, f64::from(y) + 0.5);
                let s = color.map(|v| v * coverage);
                let index = layer.index(x, y);
                let d = &mut layer.pixels[index];
                let keep = 1.0 - s[3];
                *d = std::array::from_fn(|k| s[k] + d[k] * keep);
            }
        }
        layer.dirty = layer.dirty.union(&bounds);
        Ok(())
    }

    /// The pixel operations left of the picture's limit.
    fn left(&self) -> u64 {
        self.limit.saturating_sub(self.work)
    }

    /// Charges `operations` pixel operations against the picture's limit.
    fn spend(&mut self, operations: u64) -> Result<(), Error> {
        self.work += operations;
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

    /// Opens `group`: a layer over the top layer's extent within its
    /// clip's pixels, or over its filter's region, and its clip's coverage
    /// there. O(p) for the layer's p pixels, plus the clip's
    /// rasterization.
    fn push(&mut self, group: &Group) -> Result<(), Error> {
        let parent = match &group.filter {
            Some(filter) => {
                let [x0, y0, x1, y1] = filter.region;
                let region = Bounds { x0, y0, x1, y1 };
                let region = if region.is_empty() {
                    Bounds::EMPTY
                } else {
                    region
                };
                if region.width() > MAX_SIDE as usize || region.height() > MAX_SIDE as usize {
                    return Err(Error::Size);
                }
                region
            }
            None => self.top().extent,
        };
        let (extent, clip) = match &group.clip {
            None => (parent, None),
            Some(shape) => {
                // Coverage within the parent's extent, at most MAX_SIDE²
                // bytes, charged with the layer below.
                match self.raster.rasterize(
                    shape,
                    parent,
                    self.left(),
                    self.fill_limit,
                    self.draw,
                )? {
                    Some((bounds, work)) if group.filter.is_some() => {
                        // A filter reads its whole region: the coverage
                        // spread over it.
                        self.spend(work + parent.area())?;
                        let mut cover = Vec::new();
                        if self.draw {
                            cover.resize(parent.area() as usize, 0);
                            let left = (bounds.x0 - parent.x0) as usize;
                            let rows = cover.chunks_exact_mut(parent.width());
                            let own = self.raster.cover.chunks_exact(bounds.width());
                            let top = (bounds.y0 - parent.y0) as usize;
                            for (row, own) in rows.skip(top).zip(own) {
                                row[left..left + own.len()].copy_from_slice(own);
                            }
                        }
                        (parent, Some(cover))
                    }
                    Some((bounds, work)) => {
                        self.spend(work)?;
                        (bounds, Some(self.raster.cover.clone()))
                    }
                    None => (Bounds::EMPTY, Some(Vec::new())),
                }
            }
        };
        self.spend(extent.area())?;
        self.charge(extent.area() * (16 + u64::from(clip.is_some())))?;
        let mut group = group.clone();
        group.clip = None;
        self.layers
            .push(Layer::new(extent, Role::Group(group, clip), self.draw));
        Ok(())
    }

    /// Starts the mask of the top group. O(p) for its p pixels.
    fn mask(&mut self, kind: MaskKind) -> Result<(), Error> {
        let top = self.top();
        if !matches!(top.role, Role::Group(..)) {
            return Err(Error::Unbalanced);
        }
        let extent = top.extent;
        self.spend(extent.area())?;
        self.charge(extent.area() * 16)?;
        self.layers
            .push(Layer::new(extent, Role::Mask(kind), self.draw));
        Ok(())
    }

    /// Closes the top group, with its mask if it has one, compositing it
    /// onto the layer below. O(p) for the p pixels it composites.
    fn pop(&mut self) -> Result<(), Error> {
        let mut layer = self.layers.pop().expect("the root layer");
        let mut mask = None;
        if let Role::Mask(kind) = layer.role {
            self.live -= layer.bytes();
            mask = Some((kind, layer));
            layer = self.layers.pop().expect("a mask's group");
        }
        if let Role::Group(group, _) = &layer.role
            && let Some(filter) = group.filter.clone()
        {
            layer.pixels = self.run_filter(&filter, &layer.pixels, layer.extent)?;
            layer.dirty = layer.extent;
        }
        self.live -= layer.bytes();
        let Role::Group(group, clip) = &layer.role else {
            return Err(Error::Unbalanced);
        };
        let parent = self.layers.last_mut().ok_or(Error::Unbalanced)?;
        let region = if group.mode.keeps_backdrop() {
            layer.dirty
        } else {
            parent.dirty.union(&layer.dirty).intersect(&layer.extent)
        }
        .intersect(&parent.extent);
        self.work += region.area();
        if self.work > self.limit {
            return Err(Error::Work);
        }
        if !self.draw {
            parent.dirty = parent.dirty.union(&region);
            return Ok(());
        }
        let opacity = fraction(group.opacity);
        for y in region.y0..region.y1 {
            for x in region.x0..region.x1 {
                let own = layer.index(x, y);
                let mut effect = clip.as_ref().map_or(1.0, |c| f32::from(c[own]) / 255.0);
                if let Some((kind, mask)) = &mask {
                    let m = mask.pixels[own];
                    effect *= fraction(match kind {
                        MaskKind::Alpha => m[3],
                        MaskKind::Luminance => 0.2125 * m[0] + 0.7154 * m[1] + 0.0721 * m[2],
                    });
                }
                if effect == 0.0 {
                    continue;
                }
                let s = layer.pixels[own].map(|v| v * opacity);
                let index = parent.index(x, y);
                let d = parent.pixels[index];
                let r = blend::composite(group.mode, s, d);
                parent.pixels[index] = std::array::from_fn(|k| d[k] + (r[k] - d[k]) * effect);
            }
        }
        parent.dirty = parent.dirty.union(&region);
        Ok(())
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

/// Premultiplied layer pixels in `space` as atlas-encoded RGBA8, NaN as
/// 0. O(p) for p pixels.
fn encode(pixels: &[[f32; 4]], space: Space) -> Vec<u8> {
    let mut out = Vec::with_capacity(pixels.len() * 4);
    for &[r, g, b, a] in pixels {
        let a = fraction(a);
        let color = [r, g, b].map(|c| match space {
            Space::Linear => fraction(c).min(a),
            Space::Srgb if a > 0.0 => srgb_decode(f64::from(fraction(c / a))) as f32 * a,
            Space::Srgb => 0.0,
        });
        out.extend(color.map(encode_byte));
        out.push((a * 255.0).round() as u8);
    }
    out
}
