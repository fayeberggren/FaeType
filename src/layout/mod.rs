//! Paragraph layout (`docs/design.md`, Paragraph layout): a text with
//! style spans resolved into bidi paragraphs and levels (UAX #9),
//! itemised by paragraph, style span, bidi level, script, presentation
//! (UTS #51), and face, a style's faces given as a chain or resolved from
//! a family list through discovery, shaped in each item's direction, and
//! broken into lines, up to a line
//! limit that ends the last with an ellipsis; each line reordered into
//! glyph runs, justified, and aligned, its runs set on their baselines
//! by the paragraph's baseline table; then hit-tested from points to
//! cursors and from cursors to carets. A layout holds its paragraphs in a
//! tree, so an edit lays out again only those it touches.

mod breaking;
mod faces;
mod hit;
mod itemize;
mod line;
mod paragraph;
mod shaped;
mod spacing;
mod tabs;
mod tree;

use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::Arc;

use crate::paint::Color;
use crate::shape::{Direction, Feature, ShapeCache};
use crate::unicode::bidi;

pub use faces::Faces;
#[cfg(target_os = "linux")]
pub use faces::Families;
use faces::{Span, Styled};
pub use hit::{Affinity, Caret, CaretRect, Cursor};
use itemize::Itemizer;
pub use itemize::Presentation;
use line::Row;
pub use line::{Glyph, GlyphRun, Line, PlacedBox};
use paragraph::{Measure, Paragraph};
use shaped::pixels;
use tabs::TabStops;
use tree::{Extent, Tree};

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
///
/// It stands on the alphabetic baseline of the text around it. In a vertical
/// line, along which its width runs, it stands on the central one, so one whose
/// ascent and descent are equal is centred. A picture that is upright on the page
/// takes its height as the width, and half its width as each of the other two.
///
/// Its line is at least as high as it and as the text of its span's style would
/// be. A line may break on either side of it, but not before a closing bracket or
/// a comma, and not beside a word joiner (U+2060) or a no-break space (UAX #14,
/// class CB). It takes part in the rest as a character does: reordering, as a
/// neutral one (UAX #9), justification, letter spacing, an ellipsis, which hides
/// it whole, cursors, and edits.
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
    /// what its text needs. What it leaves beside the ascent and descent of the
    /// text goes half above and half below. The text is the first of its
    /// paragraph, in the first face of its style, so the baselines stay equally
    /// far apart whichever sizes the lines mix. Only a box ([`InlineBox`]) that
    /// does not fit raises its line, and a fallback face whose ascent and descent
    /// together exceed the height, so that its lines do not overlap. Where they
    /// do not, a tall accent may stand a little above its line. Carets are as
    /// high as their lines.
    ///
    /// Under a height smaller than the text, lines overlap, and the text reaches
    /// past the heights that [`ParagraphLayout::edit`] and
    /// [`ParagraphLayout::lines_from`] go by. A height over 65.535 lays out as
    /// 65.535, and a negative or non-finite one as 0.
    pub line_height: Option<f32>,
    /// How far in pixels the first line of each bidi paragraph starts from the
    /// start edge, as CSS `text-indent`: from the left, or the right in a
    /// paragraph that runs right to left. A negative one starts it outside the
    /// layout. The line has that much less room, and its tab stops stay where
    /// those of the other lines are. After a line separator (U+2028), the break
    /// within a paragraph, no new first line starts.
    ///
    /// To indent all lines but the first, as of a list item whose label stands
    /// before it, lay the text out in a width smaller by that much, with the
    /// negative of it as the indent, and draw the layout that much further
    /// along: a label with a tab after it then has the text at the edge of the
    /// other lines.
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

/// A laid out text of one or more paragraphs: its lines from the top, in
/// pixels from its top left, y downward. [`ParagraphLayout::edit`] changes
/// its text, and [`ParagraphLayout::rebreak`] its lines. Two layouts are
/// equal when they place the same lines, clusters, and glyphs.
///
/// A vertical layout is laid out as a horizontal one and turned a quarter
/// clockwise on the page: in all it gives and takes, x runs along the lines
/// and y across them, from the side that is on the page's right, and
/// [`ParagraphLayout::to_page`] turns a place. So an underline lies below the
/// baseline, `Align::Left` is the page's top, and text drawn, decorated, and
/// selected through `to_page` is so in any writing mode. Below is the page's
/// left. Japanese, Korean, and Mongolian have the underline on the right, above
/// the text.
#[derive(Clone, Debug)]
pub struct ParagraphLayout {
    writing_mode: WritingMode,
    /// Its bidi paragraphs, at least one, the only one that may be empty.
    paragraphs: Tree,
    /// The level they all take, if any.
    base: Option<u8>,
    measure: Measure,
    max_lines: Option<NonZeroUsize>,
    align: Align,
    truncated: bool,
}

impl PartialEq for ParagraphLayout {
    /// Whether both place the same lines, clusters, and glyph runs in the
    /// same width and height. O(lines + clusters + glyphs) of the lines.
    fn eq(&self, other: &ParagraphLayout) -> bool {
        self.writing_mode == other.writing_mode
            && self.lines().eq(other.lines())
            && self.width() == other.width()
            && self.height() == other.height()
            && self.truncated == other.truncated
    }
}

/// A text put together from parts of paragraphs and new text, with its
/// spans, as a [`Paragraph`] has them.
#[derive(Default)]
struct Draft {
    text: String,
    spans: Vec<Span>,
}

impl Draft {
    /// Gives the text after the last span the style `styled`: as one with
    /// that span where the styles are the same, and in place of it where it
    /// is empty. O(faces + families + features + language).
    fn style(&mut self, styled: &Arc<Styled>) {
        let end = self.text.len();
        let before = self.spans.len().checked_sub(2);
        let start = before.map_or(0, |before| self.spans[before].end);
        self.spans.pop_if(|last| last.end == start);
        match self.spans.last_mut() {
            Some(last)
                if Arc::ptr_eq(&last.styled, styled) || last.styled.style == styled.style =>
            {
                last.end = end;
            }
            _ => self.spans.push(Span {
                end,
                styled: styled.clone(),
            }),
        }
    }

    /// Adds bytes `range` of `paragraph` in their styles; at its end, the
    /// empty line after it keeps its own. O(range + spans).
    fn part(&mut self, paragraph: &Paragraph, range: Range<usize>) {
        let mut start = 0;
        for span in &paragraph.source.spans {
            if start <= range.end && span.end >= range.start {
                self.text +=
                    &paragraph.source.text[start.max(range.start)..span.end.min(range.end)];
                self.style(&span.styled);
            }
            start = span.end;
        }
    }

    /// Adds `text` in `spans`, which partition it. O(n + s × (faces +
    /// families + features + language)) for n bytes and s spans, plus
    /// [`Styled::new`] for each style.
    fn new_text(&mut self, text: &str, spans: &[StyleSpan]) {
        for span in spans {
            self.text += &text[span.range.clone()];
            let last = self.spans.last().map(|last| &last.styled);
            let styled = match last {
                Some(last) if last.style == span.style => last.clone(),
                _ => Styled::new(&span.style, last.map(|last| &**last)),
            };
            self.style(&styled);
        }
    }

    /// Its paragraphs at level `base`, or each at its own, in lines that are
    /// `vertical` or not, and `line_height` high where that is set, shaped
    /// through `cache`, not broken: one that is empty where the text is.
    /// O(n + s) for n characters and s spans, plus [`Paragraph::new`] for each.
    fn paragraphs(
        &self,
        cache: &mut ShapeCache,
        base: Option<u8>,
        vertical: bool,
        line_height: Option<f32>,
    ) -> Vec<Paragraph> {
        let mut itemizer = Itemizer::new(vertical);
        let mut spans = self.spans.iter().peekable();
        let empty = self.text.is_empty().then_some(0..0);
        let ranges = bidi::paragraphs(&self.text).chain(empty);
        ranges
            .map(|range| {
                let mut own = Vec::new();
                // The spans up to the one that ends with it or goes on past
                // it, and with the text's end, an empty one after that.
                while let Some(span) = spans.peek() {
                    own.push(Span {
                        end: span.end.min(range.end) - range.start,
                        styled: span.styled.clone(),
                    });
                    let ends = span.end >= range.end;
                    if span.end <= range.end {
                        spans.next();
                    }
                    if ends && range.end < self.text.len() {
                        break;
                    }
                }
                Paragraph::new(
                    cache,
                    &self.text[range],
                    own,
                    base,
                    line_height,
                    &mut itemizer,
                )
            })
            .collect()
    }
}

impl ParagraphLayout {
    /// Lays out `text` in `spans`, which partition it in order, by `style`:
    /// each bidi paragraph is itemised and shaped, then broken into lines as
    /// [`ParagraphLayout::rebreak`] breaks them. The layout keeps copies of
    /// `text` and `spans`.
    ///
    /// Every run the layout shapes goes through `cache`, which you own:
    /// keep one for all the layouts of a thread, and a text laid out again
    /// takes its shaped runs from it, as does any other text that holds
    /// one of them between the same characters. What the cache holds never
    /// changes the layout.
    ///
    /// It is an [edit](ParagraphLayout::edit) of an empty text, and costs
    /// that.
    ///
    /// # Panics
    ///
    /// If `spans` do not partition `text` in order on character
    /// boundaries, a span's style is a chain without a face, or `text` is
    /// 4 GiB long or longer.
    pub fn new(
        cache: &mut ShapeCache,
        text: &str,
        spans: &[StyleSpan],
        style: &ParagraphStyle,
    ) -> ParagraphLayout {
        let base = |direction| u8::from(direction == Direction::RightToLeft);
        let mut layout = ParagraphLayout {
            writing_mode: style.writing_mode,
            paragraphs: Tree::default(),
            base: style.direction.map(base),
            measure: Measure::new(style),
            max_lines: style.max_lines,
            align: style.align,
            truncated: false,
        };
        layout.edit(cache, 0..0, text, spans);
        layout
    }

    /// Replaces bytes `range` of the text by `text`, whose `spans` partition
    /// it in order, their ranges counted from its start; the characters
    /// around it keep their styles. So an insertion has an empty range, a
    /// deletion an empty text, and a change of style the text it replaces.
    /// The layout is then the one [`ParagraphLayout::new`] would give of the
    /// whole text in its styles, however often it was edited: it depends on
    /// the style of each character, not on where spans of one style meet.
    ///
    /// The empty line of a text that is empty or ends in a separator takes
    /// the last of `spans` where `range` ends with the text, as in a new
    /// layout, an empty span too; with none given it keeps the style the text
    /// ended in.
    ///
    /// Only the paragraphs from the one that holds the character before
    /// `range` to the one that holds the character after it are laid out
    /// again, their runs shaped through `cache`. O(m + log p) for the m
    /// characters of those paragraphs and p paragraphs, plus their shaping
    /// ([`ShapeCache::shape`]) and breaking, the faces of their clusters, each
    /// sought once for a script and a style's faces, and the resolution of the
    /// family lists of `spans`. With a line limit, and where the first
    /// character's style changes that the tab stops of other paragraphs come
    /// from, all lines are broken again as [`ParagraphLayout::rebreak`] does.
    ///
    /// Returns the heights to draw again, in pixels from the new layout's top:
    /// those of the paragraphs laid out again, or of the whole layout where all
    /// lines are broken again or [`ParagraphLayout::width`], in which they
    /// align, changes. The lines before are as they were, and those after have
    /// only moved, by the change of [`ParagraphLayout::height`]; but in a
    /// [`WritingMode::VerticalLr`] layout, whose lines follow each other
    /// upwards, those before have moved.
    ///
    /// # Panics
    ///
    /// If `range` does not lie in the text on character boundaries, and as
    /// [`ParagraphLayout::new`] does for `text`, `spans`, and the length of
    /// the whole text.
    pub fn edit(
        &mut self,
        cache: &mut ShapeCache,
        range: Range<usize>,
        text: &str,
        spans: &[StyleSpan],
    ) -> Range<f32> {
        check_spans(text, spans);
        let bytes = self.paragraphs.sum().bytes;
        assert!(
            range.start <= range.end && range.end <= bytes,
            "an edit's range must lie in the text"
        );
        let len = bytes - range.len() + text.len();
        assert!(
            u32::try_from(len).is_ok(),
            "a layout's text must be under 4 GiB"
        );
        // The paragraph that holds the character at an offset, or the last.
        let holding = |offset: usize| {
            let past = |end: &Extent| end.bytes > offset || end.bytes == bytes;
            self.paragraphs.seek(past).next()
        };
        let mut draft = Draft::default();
        let (mut start, mut end) = (0, 0);
        if let Some((before, first)) = holding(range.start.saturating_sub(1)) {
            start = before.bytes;
            draft.part(first, 0..range.start - start);
        }
        draft.new_text(text, spans);
        if let Some((before, last)) = holding(range.end) {
            end = before.bytes + last.source.text.len();
            if range.end < bytes || spans.is_empty() {
                draft.part(last, range.end - before.bytes..last.source.text.len());
            }
        }
        let width = self.width();
        let (before, rest) = std::mem::take(&mut self.paragraphs).split(start);
        let after = match end {
            _ if end == bytes => Tree::default(),
            _ => rest.split(end - start).1,
        };
        let vertical = self.writing_mode != WritingMode::Horizontal;
        let height = self.measure.line_height;
        let mut paragraphs = draft.paragraphs(cache, self.base, vertical, height);
        // The first character's style stands for the text's.
        let mut tabs = TabStops::default();
        let holds_tab = |paragraph: &Paragraph| paragraph.reach.has_tabs();
        let kept = before.sum().tabs || after.sum().tabs;
        if kept || paragraphs.iter().any(holds_tab) {
            let first = before.seek(|_| true).next();
            let first = first.map_or(&paragraphs[0], |(_, first)| first);
            let styled = &first.source.spans[0].styled;
            tabs = TabStops::new(cache, &styled.style, styled.faces.first.as_ref());
        }
        let all = kept && tabs != self.measure.tabs || self.max_lines.is_some();
        self.measure.tabs = tabs;
        if !all {
            let mut following = after.sum().bytes;
            for paragraph in paragraphs.iter_mut().rev() {
                paragraph.break_lines(cache, &self.measure, usize::MAX, following);
                following += paragraph.source.text.len();
            }
        }
        let (top, edited) = (before.sum().height, Tree::new(paragraphs));
        let bottom = top + edited.sum().height;
        self.paragraphs = before.join(edited).join(after);
        if all {
            self.break_all(cache);
        }
        if all || self.width() != width {
            return 0.0..self.height();
        }
        match self.writing_mode {
            WritingMode::VerticalLr => {
                let height = self.paragraphs.sum().height;
                (height - bottom) as f32..(height - top) as f32
            }
            _ => top as f32..bottom as f32,
        }
    }

    /// Breaks the layout's shaped items again, into lines at most
    /// `max_width` pixels wide, except where one cluster is wider; a
    /// negative width counts as 0, and a width of +∞ or NaN breaks only at
    /// mandatory breaks. Each bidi paragraph starts a line. A text that is
    /// empty or ends in a separator ends with an empty line, at the level of
    /// the paragraph before it, or the direction's. With `max_lines`, text
    /// past that many lines is hidden: the last line keeps the clusters from
    /// its start that fit with an ellipsis, U+2026 in the first face of its
    /// first span's chain that has it, up to its paragraph's end and without
    /// the white space they end with, and the ellipsis follows them at the
    /// paragraph's level, so at the end of the paragraph's own direction;
    /// that line's range runs to the text's end, the ellipsis standing for
    /// what it hides. Lines align by `align` in `max_width`, or in the
    /// widest line's content when that is infinite. Only the pieces a line
    /// cuts where the shaping marked a break unsafe, and the ellipsis, are
    /// shaped again, through `cache` as in [`ParagraphLayout::new`], so the
    /// lines equal a new layout's. O(p) for p paragraphs, plus
    /// `Paragraph::break_lines` for each up to the line limit.
    pub fn rebreak(
        &mut self,
        cache: &mut ShapeCache,
        max_width: f32,
        max_lines: Option<NonZeroUsize>,
        align: Align,
    ) {
        self.measure = self.measure.within(max_width, align);
        (self.max_lines, self.align) = (max_lines, align);
        self.break_all(cache);
    }

    /// Breaks every paragraph into lines, up to the line limit. O(as for
    /// [`ParagraphLayout::rebreak`]).
    fn break_all(&mut self, cache: &mut ShapeCache) {
        let mut limit = self.max_lines.map_or(usize::MAX, NonZeroUsize::get);
        let mut after = self.paragraphs.sum().bytes;
        self.truncated = false;
        self.paragraphs.update(&mut |paragraph| {
            after -= paragraph.source.text.len();
            self.truncated |= paragraph.break_lines(cache, &self.measure, limit, after);
            limit -= paragraph.rows.len();
        });
    }

    /// Whether the line limit hides text behind an ellipsis.
    pub fn truncated(&self) -> bool {
        self.truncated
    }

    /// How many lines it has. O(1).
    pub fn line_count(&self) -> usize {
        self.paragraphs.sum().rows
    }

    /// The lines, in the text's order. O(1) each, over all of them.
    pub fn lines(&self) -> impl Iterator<Item = Line<'_>> {
        self.lines_from(match self.writing_mode {
            WritingMode::VerticalLr => f32::INFINITY,
            _ => f32::NEG_INFINITY,
        })
    }

    /// The lines from the one that holds `y` on, in the text's order, `y` in
    /// pixels from the top: all of them for a `y` before the first, and the
    /// last alone for one after it. A line holds its `top` but not its
    /// [`Line::bottom`]. O(log p + log l) for p paragraphs and l lines of one to
    /// find the first, then O(1) a line.
    pub fn lines_from(&self, y: f32) -> impl Iterator<Item = Line<'_>> {
        let Extent { rows, height, .. } = self.paragraphs.sum();
        let upwards = self.writing_mode == WritingMode::VerticalLr;
        // Whether a line that ends `end` pixels from the first one's start
        // holds `y` or comes after it, rounded as a line's `top` is, so that a
        // line holds its own.
        let holds = move |end: f64| match upwards {
            true => (height - end) as f32 <= y,
            false => end as f32 > y,
        };
        let past = move |end: &Extent| holds(end.height) || end.rows == rows;
        let paragraphs = self.paragraphs.seek(past);
        paragraphs.flat_map(move |(before, paragraph)| {
            let rows = &paragraph.rows;
            let above = |row: &Row| !holds(before.height + row.bottom());
            let first = rows
                .partition_point(above)
                .min(rows.len().saturating_sub(1));
            let line = move |row| self.line(&before, paragraph, row);
            rows[first..].iter().map(line)
        })
    }

    /// The line `row` of `paragraph`, which comes after `before`. O(as for
    /// `Line::new`).
    fn line<'a>(&self, before: &Extent, paragraph: &'a Paragraph, row: &'a Row) -> Line<'a> {
        Line::new(self, paragraph, (before.bytes, before.height), row)
    }

    /// The width lines align in: the maximum width, or when that is infinite
    /// the largest [`Line::content_width`], in which the same text keeps its
    /// lines. O(1).
    pub fn width(&self) -> f32 {
        if self.measure.width.is_finite() {
            self.measure.width
        } else {
            self.paragraphs.sum().content
        }
    }

    /// The height of all lines. O(1).
    pub fn height(&self) -> f32 {
        self.paragraphs.sum().height as f32
    }

    /// Where the place (`x`, `y`) of the layout lies on the page, in pixels
    /// from its top left corner there: itself in horizontal text, and in
    /// vertical text that turned a quarter clockwise, where the layout takes
    /// [`ParagraphLayout::height`] pixels across the page and
    /// [`ParagraphLayout::width`] down it. O(1).
    pub fn to_page(&self, [x, y]: [f32; 2]) -> [f32; 2] {
        match self.writing_mode {
            WritingMode::Horizontal => [x, y],
            _ => [self.height() - y, x],
        }
    }

    /// The place of the layout that [`ParagraphLayout::to_page`] puts at
    /// (`x`, `y`), as for a pointer to [hit-test](ParagraphLayout::hit_test).
    /// O(1).
    pub fn from_page(&self, [x, y]: [f32; 2]) -> [f32; 2] {
        match self.writing_mode {
            WritingMode::Horizontal => [x, y],
            _ => [y, self.height() - x],
        }
    }
}

/// Checks that `spans` partition `text` in order on character boundaries
/// and that each has a face. O(spans).
fn check_spans(text: &str, spans: &[StyleSpan]) {
    let mut at = 0;
    for span in spans {
        assert!(
            span.range.start == at && span.range.start <= span.range.end,
            "style spans must partition the text in order"
        );
        assert!(
            text.is_char_boundary(span.range.end),
            "a style span must end on a character boundary"
        );
        match &span.style.faces {
            Faces::Chain(chain) => assert!(!chain.is_empty(), "a style needs a face"),
            #[cfg(target_os = "linux")]
            Faces::Families(_) => {}
        }
        at = span.range.end;
    }
    assert!(at == text.len(), "style spans must cover the text");
}

#[cfg(test)]
mod tests;
