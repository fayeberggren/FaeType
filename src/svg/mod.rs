//! The SVG renderer (`docs/design.md`, SVG): documents parsed into a
//! typed tree once, then compiled to the [paint pipeline](crate::paint)'s
//! ops at a transform and drawn into an RGBA picture.
//!
//! [`SvgDocument::parse`] reads the XML ([`crate::xml`]) and keeps the
//! SVG elements the renderer draws or references (`tree`), with their
//! attributes' values (`element`), among them the outlines of path data
//! (`path`), and the properties they declare (`style`).
//! [`SvgDocument::render`] resolves units, viewports, `use`, `symbol`,
//! `switch`, transforms, shapes, strokes, paints, images, opacity, blending,
//! clip paths, masks, and filters (`render`), and runs the ops in
//! sRGB-encoded values, as SVG's `color-interpolation` of `sRGB`
//! composites. [`SvgDocument::image`] draws the same as coverage where it
//! comes to one colour, and [`SvgDocument::shapes`] instead gives out the
//! shapes that the same walk finds, with their paints and strokes (`shapes`).
//!
//! Nothing outside the document is read: a reference to another document
//! is ignored, and an `image` draws only a `data:image/png;base64,` or
//! `data:image/jpeg;base64,` URI, decoded with the untrusted-input limits
//! of [`crate::image`]; one that fails to decode is skipped while the
//! rest draws.
//!
//! Limits ([`Limits`]): the input at most 256 MiB; at most 400.000 elements
//! in the document and nested at most 256 deep; at most 100.000 elements
//! and 262.144 path segments more than the document has drawn once `use`
//! references expand, counting each element and segment, gradient stops and
//! filter primitives among them, each time a reference draws it again, and as
//! many measured for bounding boxes, each once for a viewport; references nested
//! at most 32 deep, a reference closing a cycle drawing nothing; and at most
//! 64 MiB of compiled ops, outlines, gradient stops, and filter primitives with
//! their inputs, and as many of outlines in the document's path data and points,
//! drawn or not. A document over a limit at parse is rejected, and a
//! picture over one at render is abandoned with an [`Error`], drawing
//! nothing, as are the paint pipeline's own limits. Parsing counts the
//! elements and segments that the root draws; an SVG-in-OpenType document's
//! root is not drawn, so its glyphs' count only as they draw, each up to
//! those 100.000 and 262.144. An arc counts as cubics of a quarter of a turn
//! each, which a scale may cut finer where they draw (`path`).

mod element;
mod filter;
mod image;
mod path;
mod render;
mod servers;
mod shapes;
pub(crate) mod style;
#[cfg(test)]
pub(crate) mod tests;
mod tree;
mod units;

use std::fmt;

pub use shapes::{Shape, Shapes};

use crate::image::{MAX_WORK, Work, document_work};
use crate::paint::{self, Affine, Picture};
use crate::raster::Raster;
use element::Kind;
use style::Context;
use tree::Tree;

/// The caps on what one document may cost. The elements and path segments that
/// `input` and `elements` let it have also each let its pictures take 512 pixel
/// operations more, so fewer of them bound the time that a picture takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// The most input bytes, after an SVG-in-OpenType document is
    /// gunzipped.
    pub input: usize,
    /// The most elements in the document. The most found in a real one, the
    /// largest of Noto Color Emoji's `SVG ` table, are 105.581.
    pub elements: usize,
    /// How many more elements may be drawn than the document has, each time a
    /// reference draws it, or measured for bounding boxes; of an
    /// SVG-in-OpenType document, how many each glyph may draw.
    pub instances: u64,
    /// How many more path segments than the document has, counted likewise.
    pub segments: u64,
}

impl Limits {
    /// The design's limits: 256 MiB, which hold five photographs of 50
    /// megapixels at 40 MB each, 400.000 elements, and by references 100.000
    /// elements and 262.144 path segments.
    pub const DEFAULT: Limits = Limits {
        input: 256 << 20,
        elements: 400_000,
        instances: 100_000,
        segments: 262_144,
    };
}

impl Default for Limits {
    fn default() -> Limits {
        Limits::DEFAULT
    }
}

/// The deepest references nest: `use`, clip paths, masks, patterns, and
/// filters inside one another.
pub const MAX_REFERENCES: usize = 32;

/// The deepest elements nest once references expand.
pub const MAX_NESTING: usize = crate::xml::MAX_DEPTH;

/// The bytes of ops, outlines, gradient stops, and filter primitives with
/// their inputs one picture may compile to, those one list of shapes may
/// hold, and those of the outlines one document's path data and points may
/// come to: 64 MiB, a template choice.
pub const MAX_COMPILED: usize = 64 << 20;

/// Why a document was rejected or a picture abandoned.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    /// The input is larger than [`Limits::input`].
    InputSize,
    /// The input is not UTF-8.
    Encoding,
    /// The XML is malformed or over the XML reader's limits.
    Xml(crate::xml::Error),
    /// The root is not an SVG `svg` element.
    NotSvg,
    /// A limit of the renderer, which it names.
    Limit(&'static str),
    /// A limit of the paint pipeline.
    Paint(paint::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::InputSize => f.write_str("SVG document over the input limit"),
            Error::Encoding => f.write_str("SVG document not UTF-8"),
            Error::Xml(error) => write!(f, "SVG document malformed: {error}"),
            Error::NotSvg => f.write_str("root element not an SVG svg element"),
            Error::Limit(limit) => write!(f, "SVG document over a limit: {limit}"),
            Error::Paint(error) => write!(f, "SVG picture over a limit: {error}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<paint::Error> for Error {
    fn from(error: paint::Error) -> Error {
        Error::Paint(error)
    }
}

/// A parsed SVG document.
#[derive(Clone, Debug, PartialEq)]
pub struct SvgDocument {
    tree: Tree,
    limits: Limits,
    /// Whether it is an SVG-in-OpenType document, which reads palette
    /// variables and forbids `switch` and `a`.
    opentype: bool,
}

/// The pixel operations a picture may take past [`paint::max_work`] for each
/// element and each path segment that its document has: what one takes that covers
/// next to nothing. A map's coasts take about 140 for each segment, and corners
/// stroked 1 px wide with round joins, the heaviest measured, 333. A template
/// choice.
const OWN_WORK: u64 = 512;

impl SvgDocument {
    /// Parses `bytes`, rejecting a document over `limits`. O(n + c +
    /// b log a) expected for n input bytes, b of them attribute names, at
    /// most a attributes an element, and c outline commands of path data.
    pub fn parse(bytes: &[u8], limits: &Limits) -> Result<SvgDocument, Error> {
        SvgDocument::parse_as(bytes, limits, false)
    }

    /// [`SvgDocument::parse`] as a standalone document or as an
    /// SVG-in-OpenType one. O(as for `parse`).
    pub(crate) fn parse_as(
        bytes: &[u8],
        limits: &Limits,
        opentype: bool,
    ) -> Result<SvgDocument, Error> {
        if bytes.len() > limits.input {
            return Err(Error::InputSize);
        }
        let text = std::str::from_utf8(bytes).map_err(|_| Error::Encoding)?;
        let tree = Tree::read(text, limits.elements, opentype)?;
        let document = SvgDocument {
            tree,
            limits: *limits,
            opentype,
        };
        if !opentype {
            render::check_instances(&document)?;
        }
        Ok(document)
    }

    /// The elements and path segments it has, which its input paid for, so that
    /// drawing each once is within any limit: none of an SVG-in-OpenType
    /// document's, of which a glyph draws few. O(1).
    fn own(&self) -> [u64; 2] {
        if self.opentype {
            return [0; 2];
        }
        [self.tree.nodes.len() as u64, self.tree.segments]
    }

    /// Images that may take as much work to read and decode as one picture of it
    /// may. O(n) for its n elements.
    fn images(&self) -> paint::Images {
        paint::Images::new(Work::new(if self.opentype {
            MAX_WORK
        } else {
            document_work(self.tree.image_bytes())
        }))
    }

    /// The pixel operations that a picture of it drawn at `size` may take. O(1).
    fn work(&self, size: f32) -> paint::Work {
        let mut work = paint::Work::new(size);
        work.limit += OWN_WORK * self.own().iter().sum::<u64>();
        work
    }

    /// The bytes the parsed document keeps, at most. O(n) for its n
    /// elements and properties.
    pub(crate) fn bytes(&self) -> usize {
        self.tree.bytes()
    }

    /// The document's size in CSS pixels: the root's `width` and
    /// `height`, a percentage of the `viewBox`'s. A side that is absent,
    /// malformed, or not positive follows from the other by the
    /// `viewBox`'s ratio, and takes the `viewBox`'s when neither side is
    /// given; without a `viewBox`, 100 stands for its sides, which then
    /// have no ratio. O(1).
    pub fn size(&self) -> [f64; 2] {
        let Kind::Svg(root) = &self.tree.nodes[0].kind else {
            return [100.0; 2];
        };
        let view_box = root.view_box;
        let natural = view_box.map_or([100.0; 2], |b| [b[2], b[3]]);
        let [.., width, height] = render::user_sides(&root.sides, natural);
        let ratio = view_box
            .filter(|b| b[2] > 0.0 && b[3] > 0.0)
            .map(|b| b[3] / b[2]);
        match (
            width.filter(|&v| v > 0.0),
            height.filter(|&v| v > 0.0),
            ratio,
        ) {
            (Some(width), None, Some(ratio)) => [width, width * ratio],
            (None, Some(height), Some(ratio)) => [height / ratio, height],
            (width, height, _) => [width.unwrap_or(natural[0]), height.unwrap_or(natural[1])],
        }
    }

    /// Draws the document into the device pixels `area`, its CSS pixels
    /// mapped to device pixels by `transform`, its compilation's work
    /// among it, within the picture limit of the size it draws at
    /// ([`paint::max_work`]) and what its elements and path segments add to
    /// it, and its images within the reading and
    /// decoding work of one draw ([`crate::image::document_work`]).
    ///
    /// The size is the longer side of `area` or of the whole document under
    /// `transform` ([`Self::size`]), whichever is longer. So `area` may be a
    /// tile of the document, which draws wherever the whole does, though
    /// under wide blurs, which read far around it, a tile may take as much
    /// work as the whole. A caller that scales documents by anything but
    /// their size lets each choose its limits, up to those of 4.096 px.
    /// O(e + s + o × p + d) for e elements and s path segments drawn, o ops
    /// each covering p pixels, and the images' decoding work d.
    pub fn render(&self, transform: &Affine, area: Raster) -> Result<Picture, Error> {
        let context = Context::document();
        let [width, height] = self.size();
        let [x0, y0, x1, y1] = render::map_rect([0.0, 0.0, width, height], transform);
        let whole = (x1 - x0).max(y1 - y0);
        let size = whole.max(f64::from(area.width.max(area.height))) as f32;
        render::render_document(self, &context, transform, area, size)
    }

    /// The pixels of [`SvgDocument::render`]'s picture, or, where all that it
    /// paints has one colour, their coverage in a byte each, and that colour,
    /// opaque (`Picture::compact`). O(as for `render`).
    pub(crate) fn compact(
        &self,
        transform: &Affine,
        area: Raster,
    ) -> Result<(Vec<u8>, Option<paint::Color>), Error> {
        self.draw(transform, area, |picture| picture.compact(self.images()))
    }

    /// The pixel operations [`SvgDocument::render`] takes drawing the
    /// document, its compilation's among them, counted before it draws
    /// ([`paint::prepare`]), and the limit's [`Error`] when the compilation or
    /// the picture passes one. O(as for `render`'s compilation and for
    /// [`paint::prepare`]).
    pub fn picture_work(&self, transform: &Affine, area: Raster) -> Result<u64, Error> {
        self.draw(transform, area, |picture| Ok(picture.work.spent))
    }

    /// What `draw` makes of the picture that [`SvgDocument::render`] draws into
    /// `area`. O(as for [`render::draw`]).
    fn draw<T>(
        &self,
        transform: &Affine,
        area: Raster,
        draw: impl FnOnce(paint::Prepared) -> Result<T, paint::Error>,
    ) -> Result<T, Error> {
        let context = Context::document();
        let [width, height] = self.size();
        let [x0, y0, x1, y1] = render::map_rect([0.0, 0.0, width, height], transform);
        let whole = (x1 - x0).max(y1 - y0);
        let size = whole.max(f64::from(area.width.max(area.height))) as f32;
        let root = render::Root::Document(area);
        let draw = |picture: paint::Prepared, _| draw(picture);
        let drawn = render::draw(self, &context, root, transform, size, draw)?;
        Ok(drawn.expect("a picture of the area"))
    }

    /// Whether the document has a drawable element for `glyph`, the one with
    /// the id `glyph<N>`. O(log g) for the document's g glyphs.
    pub(crate) fn has_element(&self, glyph: u16) -> bool {
        self.tree
            .glyph(glyph)
            .is_some_and(|node| self.tree.nodes[node].kind.draws(true))
    }

    /// Draws the element for `glyph` as SVG-in-OpenType draws a glyph:
    /// as a `use` of it in the root's coordinate system, whose viewport is
    /// `em` units square, with CPAL `palette` and the text's `foreground`
    /// colour, its units mapped to device pixels by `transform`, within
    /// the picture limit of the pixels per em it draws at
    /// ([`paint::max_work`]). Returns the picture within the pixels it
    /// paints, the device pixel of its top-left corner, and whether a
    /// `currentColor` resolved to the text colour, or `None` when there is
    /// no such element or it draws nothing whatever its colours and images
    /// are. O(as for `render`).
    pub(crate) fn render_element(
        &self,
        glyph: u16,
        em: f64,
        palette: Vec<Option<paint::Color>>,
        foreground: paint::Color,
        transform: &Affine,
    ) -> Result<Option<(Picture, i32, i32, bool)>, Error> {
        let draw = |picture: paint::Prepared, area: Raster| {
            let (picture, [left, top]) = trimmed(&picture.picture(self.images())?);
            Ok((picture, area.x + left as i32, area.y + top as i32))
        };
        let drawn = self.draw_element(glyph, em, palette, foreground, transform, draw)?;
        Ok(drawn.map(|((picture, x, y), reads_foreground)| (picture, x, y, reads_foreground)))
    }

    /// The pixel operations [`SvgDocument::render_element`] takes drawing
    /// the element, its compilation's among them, counted before it draws
    /// ([`paint::prepare`]), or `None` when there is no such element or it draws
    /// nothing. O(as for `render`'s compilation and for [`paint::prepare`]).
    pub(crate) fn element_work(
        &self,
        glyph: u16,
        em: f64,
        palette: Vec<Option<paint::Color>>,
        foreground: paint::Color,
        transform: &Affine,
    ) -> Result<Option<u64>, Error> {
        let draw = |picture: paint::Prepared, _| Ok(picture.work.spent);
        let drawn = self.draw_element(glyph, em, palette, foreground, transform, draw)?;
        Ok(drawn.map(|(work, _)| work))
    }

    /// What `draw` makes of the picture that [`SvgDocument::render_element`]
    /// draws and the device pixels it paints, and whether a `currentColor`
    /// resolved to the text colour; `None` when there is no such element or it
    /// paints no pixel. O(as for [`render::draw`]).
    fn draw_element<T>(
        &self,
        glyph: u16,
        em: f64,
        palette: Vec<Option<paint::Color>>,
        foreground: paint::Color,
        transform: &Affine,
        draw: impl FnOnce(paint::Prepared, Raster) -> Result<T, paint::Error>,
    ) -> Result<Option<(T, bool)>, Error> {
        let Some(node) = self.tree.glyph(glyph) else {
            return Ok(None);
        };
        if !self.tree.nodes[node].kind.draws(true) {
            return Ok(None);
        }
        let context = Context {
            palette,
            foreground,
            opentype: self.opentype,
            reads_foreground: Default::default(),
        };
        let s = (transform[0] * transform[0] + transform[1] * transform[1]).sqrt()
            * (transform[2] * transform[2] + transform[3] * transform[3]).sqrt();
        let size = (em * em * s).sqrt() as f32;
        let root = render::Root::Element(node, em);
        let drawn = render::draw(self, &context, root, transform, size, draw)?;
        Ok(drawn.map(|drawn| (drawn, context.reads_foreground.get())))
    }
}

/// `picture` without the clear columns and rows at its sides, such as those
/// a blur's values fade out in, and how many were left of it and above it;
/// one that is clear throughout keeps a pixel. O(p) for its p pixels.
fn trimmed(picture: &Picture) -> (Picture, [usize; 2]) {
    let rows = || picture.pixels.chunks_exact(4 * picture.width as usize);
    let paints = |pixel: &[u8]| pixel != [0; 4];
    let [mut left, mut top, mut right, mut bottom] = [usize::MAX, usize::MAX, 0, 0];
    for (y, row) in rows().enumerate() {
        let mut pixels = row.chunks_exact(4);
        if let Some(first) = pixels.position(paints) {
            let last = pixels.rposition(paints).map_or(first, |x| first + 1 + x);
            (left, right) = (left.min(first), right.max(last + 1));
            (top, bottom) = (top.min(y), y + 1);
        }
    }
    if bottom == 0 {
        [left, top, right, bottom] = [0, 0, 1, 1];
    }
    let held = rows().take(bottom).skip(top);
    let held: Vec<&[u8]> = held.map(|row| &row[4 * left..4 * right]).collect();
    let picture = Picture {
        width: (right - left) as u32,
        height: (bottom - top) as u32,
        pixels: held.concat(),
    };
    (picture, [left, top])
}
