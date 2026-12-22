//! Colour glyphs (`docs/design.md`, Colour glyphs): a face's colour
//! presentation of a glyph.
//!
//! [`render`] takes the face's formats in their order of preference:
//! `COLR` version 1, then version 0 ([`colr`]), then SVG-in-OpenType
//! ([`svg`]), each drawn by the [paint pipeline](crate::paint) into an
//! RGBA picture placed by its bearings; then the colour bitmap strikes,
//! `CBDT` before `sbix` ([`crate::bitmap`]). A `COLR` table without a
//! `CPAL` table is ignored, as the COLR chapter requires, and so is a
//! malformed one. Each glyph's picture goes into its face's
//! [`Meter::Picture`] strain ([`Face::strain`]), and a hostile face's
//! glyphs draw as `.notdef`.
//!
//! [`has_color`] and [`has_color_glyph`] tell whether a face, or one of
//! its glyphs, has a colour presentation in any of those formats, for
//! paragraph layout's presentation order.

pub mod colr;
pub mod svg;
#[cfg(test)]
pub(crate) mod tests;

use std::fmt;

use crate::bitmap::{self, ColorGlyph};
use crate::face::{Face, FaceInstance, Meter, Scratch};
use crate::paint::{self, Color, Picture};
use crate::tables::Tag;
use crate::tables::svg::Svg;

/// How a colour glyph is drawn: its size in device pixels per em, its
/// pen's offset right of and below a whole device pixel, its CPAL
/// palette, palette 0 for one past the face's palettes, and the text's
/// colour, which foreground-colour paints take.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Style {
    pub size: f32,
    pub phase: [f32; 2],
    pub palette: u16,
    pub foreground: Color,
}

/// A drawn colour glyph: its picture, the device pixel of its top-left
/// corner relative to the pen's whole pixel, y downward, and whether it
/// may read the text colour, which the atlas then keys it by: a `COLR`
/// colour reference to the foreground, or an SVG `currentColor` that
/// resolves to the text colour, whether or not it reaches a pixel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColorPicture {
    pub picture: Picture,
    pub x: i32,
    pub y: i32,
    pub reads_foreground: bool,
}

/// What drawing a glyph's colour presentation gives.
#[derive(Clone, Debug, PartialEq)]
pub enum Rendered {
    /// The face has no colour presentation of the glyph, or none of its
    /// bitmap records decodes: it draws as its outline.
    Absent,
    /// It draws nothing: it paints no pixel, or its paint graph is
    /// unbounded without a clip box, which the COLR chapter forbids
    /// drawing.
    Nothing,
    Picture(ColorPicture),
    /// A colour bitmap strike's image, at the requested size.
    Bitmap(ColorGlyph),
    /// None of the glyph's bitmap records decodes and it has no outline,
    /// or the face is hostile ([`Face::strain`]): it draws as the face's
    /// `.notdef`.
    Notdef,
}

/// Draws the colour presentation of `glyph` of `instance` in `style` from
/// the first of the face's formats, in order of preference, that holds
/// one: `COLR` version 1, version 0, `SVG `, then the colour bitmap
/// strikes at `style.size` pixels per em; [`Rendered::Notdef`] for a
/// hostile face's ([`Face::strain`]). A picture's work strains its face
/// as `strain` counts it. O(as for [`colr::render`], then for
/// [`svg::render`], then for [`bitmap::color_glyph`]).
pub fn render(
    instance: &FaceInstance,
    glyph: u16,
    style: &Style,
    scratch: &mut Scratch,
) -> Result<Rendered, Error> {
    if instance.face().hostile() {
        return Ok(Rendered::Notdef);
    }
    let rendered = colr::render(instance, glyph, style, scratch)?;
    if rendered != Rendered::Absent {
        return Ok(rendered);
    }
    let rendered = svg::render(instance, glyph, style)?;
    if rendered != Rendered::Absent {
        return Ok(rendered);
    }
    Ok(
        match bitmap::color_glyph(instance.face(), glyph, style.size) {
            bitmap::Color::Bitmap(drawn) => Rendered::Bitmap(drawn),
            bitmap::Color::Outline => Rendered::Absent,
            bitmap::Color::Notdef => Rendered::Notdef,
        },
    )
}

/// Whether `face` has colour glyphs, as paragraph layout orders faces by
/// presentation (`docs/design.md`, Paragraph layout, step 1): a `COLR`
/// table with its `CPAL`, an `SVG ` table, or colour bitmap strikes
/// (`CBDT` with `CBLC`, or `sbix`), each that parses. O(log t + r) for t
/// tables and r `SVG ` records.
pub fn has_color(face: &Face) -> bool {
    colr::has_table(face) || svg_table(face).is_some() || bitmap::has_color_strikes(face)
}

/// Whether `glyph` of `face` has a colour presentation: a `COLR` base
/// glyph of either version, an `SVG ` document record, or a record in a
/// colour bitmap strike, whether or not its picture draws. O(log t + log
/// b + r) for t tables, b `COLR` base glyphs, and r `SVG ` records, plus
/// [`bitmap::has_color_record`]'s strike search.
pub fn has_color_glyph(face: &Face, glyph: u16) -> bool {
    colr::has_glyph(face, glyph)
        || svg_table(face).is_some_and(|svg| svg.document(glyph).is_some())
        || bitmap::has_color_record(face, glyph)
}

/// The pixel operations a colour picture drawn at `size` lets out of its
/// face's [`Meter::Picture`] strain: three quarters of 2²² + 3 × 2¹⁰ s² for s
/// its [`work_size`](crate::raster::work_size), so of its limit
/// ([`paint::max_work`]) until that stops growing, and all of it from 682 px
/// per em. O(1).
pub fn drain(size: f32) -> u64 {
    let s = crate::raster::work_size(size);
    paint::MAX_WORK.min(3 * ((1 << 20) + (3 << 8) * s * s))
}

/// Adds a colour picture of `face` drawn at `size` to the face's
/// [`Meter::Picture`] strain ([`Face::strain`]): 32 for each pixel operation
/// of the `work` it took, its compilation's among them, as far as it got, and
/// at most its limit ([`paint::max_work`]); letting out 32 for each that
/// [`drain`] gives, or, unless it was `drawn`, no more than it adds, so a
/// glyph that draws nothing, asked for anew each time, cannot make room for
/// heavy ones. O(1).
fn strain(face: &Face, size: f32, work: u64, drawn: bool) {
    let work = 32 * work.min(paint::max_work(size));
    let drain = 32 * drain(size);
    let drain = if drawn { drain } else { drain.min(work) };
    face.strain_by(Meter::Picture, work, drain);
}

/// The face's `SVG ` table, when it parses. O(log t + r) for r records.
fn svg_table(face: &Face) -> Option<Svg<'_>> {
    Svg::new(face.font().table(Tag::new(b"SVG "))?).ok()
}

/// Why a colour glyph was abandoned: it passes a limit, and draws its
/// monochrome outline instead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// A limit of the paint graph, which it names.
    Graph(&'static str),
    /// A limit of the SVG renderer, which it names.
    Svg(&'static str),
    /// A limit of the paint pipeline.
    Paint(paint::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Graph(limit) => write!(f, "colour glyph over a limit: {limit}"),
            Error::Svg(limit) => write!(f, "SVG glyph over a limit: {limit}"),
            Error::Paint(error) => write!(f, "colour glyph over a limit: {error}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<paint::Error> for Error {
    fn from(error: paint::Error) -> Error {
        Error::Paint(error)
    }
}
