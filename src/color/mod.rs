//! Colour glyphs (`docs/design.md`, Colour glyphs): a face's colour
//! presentation of a glyph, drawn by the [paint pipeline](crate::paint)
//! into an RGBA picture placed by its bearings.
//!
//! `COLR` version 1 is preferred to version 0 ([`colr`]). A `COLR` table
//! without a `CPAL` table is ignored, as the COLR chapter requires, and so
//! is a malformed one.

pub mod colr;
#[cfg(test)]
mod tests;

use std::fmt;

pub use colr::render;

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
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Rendered {
    /// The face has no colour presentation of the glyph: it draws as an
    /// outline.
    Absent,
    /// It draws nothing: it paints no pixel, or its paint graph is
    /// unbounded without a clip box, which the COLR chapter forbids
    /// drawing.
    Nothing,
    Picture(ColorPicture),
}

/// Why a colour glyph was abandoned: it passes a limit, and draws its
/// monochrome outline instead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// A limit of the paint graph, which it names.
    Graph(&'static str),
    /// A limit of the paint pipeline.
    Paint(paint::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Graph(limit) => write!(f, "colour glyph over a limit: {limit}"),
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
