//! Colour glyphs (`docs/design.md`, Colour glyphs): a face's colour
//! presentation of a glyph.
//!
//! [`render`] takes the face's formats in their order of preference:
//! `COLR` version 1, then version 0 ([`colr`]), then SVG-in-OpenType
//! ([`svg`]), each drawn by the [paint pipeline](crate::paint) into an
//! RGBA picture placed by its bearings; then the colour bitmap strikes,
//! `CBDT` before `sbix` ([`crate::bitmap`]). A `COLR` table without a
//! `CPAL` table is ignored, as the COLR chapter requires, and so is a
//! malformed one.

pub mod colr;
pub mod svg;
#[cfg(test)]
mod tests;

use std::fmt;

use crate::bitmap::{self, ColorGlyph};
use crate::face::{FaceInstance, Scratch};
use crate::paint::{self, Color, Picture};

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

/// A drawn colour glyph: its picture, and the device pixel of its
/// top-left corner relative to the pen's whole pixel, y downward.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColorPicture {
    pub picture: Picture,
    pub x: i32,
    pub y: i32,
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
    /// None of the glyph's bitmap records decodes and it has no outline:
    /// it draws as the face's `.notdef`.
    Notdef,
}

/// Draws the colour presentation of `glyph` of `instance` in `style` from
/// the first of the face's formats, in order of preference, that holds
/// one: `COLR` version 1, version 0, `SVG `, then the colour bitmap
/// strikes at `style.size` pixels per em. O(as for [`colr::render`],
/// then for [`svg::render`], then for [`bitmap::color_glyph`]).
pub fn render(
    instance: &FaceInstance,
    glyph: u16,
    style: &Style,
    scratch: &mut Scratch,
) -> Result<Rendered, Error> {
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
