//! Paragraph layout (`docs/design.md`, Paragraph layout): a text with
//! style spans laid out into lines by walking its units (usually words) with
//! cached shaping and Unicode line-break state, marking only paragraphs that
//! need bidi reordering, font fallback, boxes, tabs, or complex-script breaks.
//! Lines are placed, reordered, justified, hit-tested, and drawn on demand.

mod draw;
mod faces;
mod hit;
mod itemize;
mod marks;
mod paragraph;
mod row;
mod rules;
mod shaped;
mod spacing;
mod tabs;
mod units;
mod walk;

use std::num::NonZeroUsize;
use std::ops::Range;

use crate::paint::Color;
use crate::shape::{Direction, Feature};

pub use faces::Faces;
#[cfg(target_os = "linux")]
pub use faces::Families;
pub use hit::{Affinity, Caret, CaretRect, Cursor};
pub use itemize::Presentation;
pub use paragraph::{Glyph, GlyphRun, Line, ParagraphLayout, PlacedBox};
pub(crate) use paragraph::{LayoutCache, LayoutEntry};
use shaped::pixels;
pub(crate) use walk::Machine;

/// How a span's characters are shaped and painted. Spans whose styles
/// differ only in colour and decoration shape as one, so joining,
/// ligatures, and kerning continue across them; they split only glyph
/// runs.
#[derive(Clone, Debug, PartialEq)]
pub struct Style {
    /// A fallback chain of face instances, or a family list that
    /// discovery resolves to one.
    pub faces: Faces,
    /// Pixels per em; a size over 65.535 lays out as 65.535, a negative or
    /// non-finite one as 0.
    pub size: f32,
    /// The space between characters in pixels, as CSS `letter-spacing`: half
    /// of it on each side of every grapheme cluster, none at the ends of a
    /// line. A negative one brings them together, one over 65.535 lays out as
    /// 65.535, and a non-finite one as 0. The letters of a cursive script,
    /// such as Arabic, stay joined, and only their words stand apart. Other
    /// letters form no optional ligature (`liga`, `clig`) unless `features`
    /// asks for it.
    pub letter_spacing: f32,
    /// Features for the whole span; their ranges are ignored.
    pub features: Vec<Feature>,
    /// A BCP 47 language tag, or empty.
    pub language: String,
    /// The text's colour, which the foreground paints of colour glyphs
    /// take too.
    pub color: Color,
    pub decoration: Decoration,
    /// The box that each U+FFFC OBJECT REPLACEMENT CHARACTER in the span
    /// stands for, drawn by you where [`Line::boxes`] places it; without one
    /// U+FFFC is a character as any other.
    pub inline_box: Option<InlineBox>,
}

impl Style {
    /// Text in `faces` at `size` pixels per em as it comes: opaque black,
    /// without letter spacing, features, a language, decoration, or a box.
    pub fn new(faces: Faces, size: f32) -> Style {
        Style {
            faces,
            size,
            letter_spacing: 0.0,
            features: Vec::new(),
            language: String::new(),
            color: [0.0, 0.0, 0.0, 1.0],
            decoration: Decoration::default(),
            inline_box: None,
        }
    }

    /// Whether text in `self` and in `other` shapes alike: they differ at
    /// most in colour, decoration, box, and the feature ranges shaping ignores.
    /// O(faces + families + features + language).
    fn shapes_like(&self, other: &Style) -> bool {
        let same = |(a, b): (&Feature, &Feature)| (a.tag, a.value) == (b.tag, b.value);
        self.faces == other.faces
            && pixels(self) == pixels(other)
            && spacing::half(self) == spacing::half(other)
            && self.features.len() == other.features.len()
            && self.features.iter().zip(&other.features).all(same)
            && self.language == other.language
    }
}

/// A box in a line of text, such as a formula or a picture, which you draw:
/// its width, and how far it reaches above and below its baseline, in pixels.
/// A length over 65.535 lays out as 65.535, and a negative width or a length
/// that is not finite as 0.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct InlineBox {
    pub width: f32,
    pub ascent: f32,
    pub descent: f32,
}

/// The lines drawn with a span's glyphs, as CSS `text-decoration-line`;
/// the caller draws them in the span's colour.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Decoration {
    pub underline: bool,
    pub overline: bool,
    pub line_through: bool,
}

/// A style over a range of the text.
#[derive(Clone, Debug)]
pub struct StyleSpan {
    /// Byte offsets in the text, on character boundaries.
    pub range: Range<usize>,
    pub style: Style,
}

/// How lines sit in the paragraph's width, as CSS `text-align`: `Start`
/// and `End` follow each line's paragraph direction, and `Justify`
/// justifies the lines a soft break ends and aligns the others to the
/// start, as `text-align-last: auto` does.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Align {
    #[default]
    Start,
    End,
    Left,
    Right,
    Center,
    Justify,
}

/// How lines run and where the next one lies, as CSS `writing-mode` (CSS
/// Writing Modes 4, 3.2). In the vertical modes Han, kana, and Hangul stand
/// upright and other scripts lie on their side, as with `text-orientation:
/// mixed` and by UAX #50.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WritingMode {
    /// Across the page, the next line below.
    #[default]
    Horizontal,
    /// Down the page, the next line to the left: WebVTT's `vertical:rl`.
    VerticalRl,
    /// Down the page, the next line to the right: WebVTT's `vertical:lr`.
    VerticalLr,
}

/// How a layout's text flows into lines, as the properties of a CSS block do:
/// by default horizontally, in each paragraph's own direction, unwrapped,
/// aligned to the start.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParagraphStyle {
    pub writing_mode: WritingMode,
    /// The direction of every bidi paragraph (UAX #9, P1), or for `None`
    /// that of its own first strong character (P2, P3).
    pub direction: Option<Direction>,
    /// How wide lines may be, or how high vertical ones, how many there may
    /// be, and how they align ([`ParagraphLayout::rebreak`]).
    pub max_width: f32,
    pub max_lines: Option<NonZeroUsize>,
    pub align: Align,
    /// The height of every line in pixels, as CSS `line-height`, or by `None`
    /// what its text needs.
    pub line_height: Option<f32>,
    /// How far in pixels the first line of each bidi paragraph starts from the
    /// start edge, as CSS `text-indent`.
    pub indent: f32,
}

impl Default for ParagraphStyle {
    fn default() -> ParagraphStyle {
        ParagraphStyle {
            writing_mode: WritingMode::Horizontal,
            direction: None,
            max_width: f32::INFINITY,
            max_lines: None,
            align: Align::Start,
            line_height: None,
            indent: 0.0,
        }
    }
}

#[cfg(test)]
mod tests;
