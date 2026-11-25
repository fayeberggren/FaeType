//! Paragraph layout (`docs/design.md`, Paragraph layout): a text with
//! style spans resolved into bidi paragraphs and levels (UAX #9),
//! itemized by paragraph, style span, bidi level, script, and face,
//! shaped in each item's direction, broken into lines, and each line
//! reordered into glyph runs, justified, and aligned; then hit-tested
//! from points to cursors and cursors to carets.

mod breaking;
mod hit;
pub mod itemize;
mod line;
mod shaped;

use std::ops::Range;

use crate::face::FaceInstance;
use crate::shape::{Direction, Feature};
use crate::unicode::bidi::{self, Paragraph};

use breaking::{Breaker, Broken};
pub use hit::{Affinity, Caret, CaretRect, Cursor};
pub use line::{Glyph, GlyphRun, Line};
use shaped::{Item, is_break, pixels, shape_range};

/// How a span's characters are shaped. Discovery resolves a family list,
/// weight, width, slope, and variations to the fallback chain.
#[derive(Clone, Debug)]
pub struct Style {
    /// The fallback chain, in order; at least one face.
    pub faces: Vec<FaceInstance>,
    /// Pixels per em; a negative or non-finite size lays out as 0.
    pub size: f32,
    /// Features for the whole span; their ranges are ignored.
    pub features: Vec<Feature>,
    /// A BCP 47 language tag, or empty.
    pub language: String,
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

/// A laid out paragraph: its lines from the top, in pixels from its top
/// left, y downward.
#[derive(Clone, Debug)]
pub struct ParagraphLayout {
    lines: Vec<Line>,
    width: f32,
    text_len: usize,
    height: f32,
}

/// Whether BCP 47 `language` is Chinese or Japanese, for line breaking's
/// tailoring. O(1).
fn chinese_or_japanese(language: &str) -> bool {
    let primary = language.split(['-', '_']).next().unwrap_or("");
    primary.eq_ignore_ascii_case("zh") || primary.eq_ignore_ascii_case("ja")
}

impl ParagraphLayout {
    /// Lays out `text` in `spans`, which partition it in order, in lines
    /// at most `max_width` pixels wide, except where one grapheme cluster
    /// is wider; an infinite or NaN width breaks only at mandatory breaks.
    /// Each bidi paragraph (UAX #9, P1) starts a line and takes
    /// `direction`, or the direction of its first strong character (P2,
    /// P3) when `None`. A text that is empty or ends in a separator ends
    /// with an empty line. Lines align by `align` in `max_width`, or in
    /// the widest line's content when that is infinite. O(n × faces) to
    /// itemize, plus the shaping of the items and [`Breaker::lines`]'
    /// reshaping.
    ///
    /// # Panics
    ///
    /// If `spans` do not partition `text` in order on character
    /// boundaries, or a span's style has no face.
    pub fn new(
        text: &str,
        spans: &[StyleSpan],
        max_width: f32,
        direction: Option<Direction>,
        align: Align,
    ) -> ParagraphLayout {
        check_spans(text, spans);
        let max_width = if max_width.is_nan() {
            f32::INFINITY
        } else {
            max_width
        };
        let base = direction.map(|d| u8::from(d == Direction::RightToLeft));
        let mut items: Vec<Item> = Vec::new();
        let mut shaped = Vec::new();
        let mut lines: Vec<Line> = Vec::new();
        let mut top = 0.0;
        let mut last_level = base.unwrap_or(0);
        for range in bidi::paragraphs(text) {
            let paragraph = Paragraph::new(&text[range.clone()], base);
            last_level = paragraph.level;
            let cj = spans
                .iter()
                .filter(|span| span.range.start < range.end && range.start < span.range.end)
                .all(|span| chinese_or_japanese(&span.style.language));
            let flags = breaking::flags(&text[range.clone()], cj);
            let first = items.len();
            let levels = &paragraph.levels;
            items.extend(paragraph_items(text, &range, spans, levels, &flags));
            for (index, item) in items.iter().enumerate().skip(first) {
                let style = &spans[item.span].style;
                let piece = item.range.clone();
                shaped.push(shape_range(text, &range, index, item, style, piece));
            }
            let breaker = Breaker {
                text,
                paragraph: range.clone(),
                items: &items,
                shaped: &shaped,
                first,
                last: items.len(),
                spans,
                flags: &flags,
                max_width,
            };
            let context = line::Context {
                text,
                items: &items,
                spans,
                level: paragraph.level,
                empty: empty_metrics(spans, range.start),
                justify: (align == Align::Justify && max_width.is_finite()).then_some(max_width),
                flags: &flags,
                flags_start: range.start,
            };
            let mut char_start = 0;
            for broken in breaker.lines() {
                let count = text[broken.range.clone()].chars().count();
                let levels = paragraph.line_levels(char_start..char_start + count);
                char_start += count;
                let line = line::place(&context, broken, &levels, top);
                top += line.height();
                lines.push(line);
            }
        }
        if text.chars().next_back().is_none_or(is_break) {
            let broken = Broken {
                range: text.len()..text.len(),
                pieces: Vec::new(),
                hard: true,
            };
            let context = line::Context {
                text,
                items: &items,
                spans,
                level: last_level,
                empty: empty_metrics(spans, text.len()),
                justify: None,
                flags: &[],
                flags_start: text.len(),
            };
            let line = line::place(&context, broken, &[], top);
            top += line.height();
            lines.push(line);
        }
        let width = if max_width.is_finite() {
            max_width
        } else {
            lines.iter().map(Line::content_width).fold(0.0, f32::max)
        };
        for line in &mut lines {
            line.align(align, width);
        }
        ParagraphLayout {
            lines,
            width,
            text_len: text.len(),
            height: top,
        }
    }

    /// The lines, from the top.
    pub fn lines(&self) -> &[Line] {
        &self.lines
    }

    /// The width lines align in: the maximum width, or the widest line's
    /// content when that is infinite.
    pub fn width(&self) -> f32 {
        self.width
    }

    /// The height of all lines.
    pub fn height(&self) -> f32 {
        self.height
    }
}

/// The items of the bidi paragraph `text[paragraph]`, whose characters
/// have `levels` and which has the break `flags`: its runs of one style
/// span and level between mandatory breaks, so no cluster holds one,
/// itemized by script and face. O(n × faces).
fn paragraph_items(
    text: &str,
    paragraph: &Range<usize>,
    spans: &[StyleSpan],
    levels: &[u8],
    flags: &[u8],
) -> Vec<Item> {
    let local = &text[paragraph.clone()];
    let mut runs: Vec<(Range<usize>, usize, u8)> = Vec::new();
    let mut span = spans.partition_point(|span| span.range.end <= paragraph.start);
    for ((offset, c), &level) in local.char_indices().zip(levels) {
        while spans[span].range.end <= paragraph.start + offset {
            span += 1;
        }
        let end = offset + c.len_utf8();
        let mandatory = flags[offset] & breaking::MANDATORY != 0;
        match runs.last_mut() {
            Some((range, s, l)) if *s == span && *l == level && !mandatory => range.end = end,
            _ => runs.push((offset..end, span, level)),
        }
    }
    let chains: Vec<Vec<&FaceInstance>> = runs
        .iter()
        .map(|&(_, span, _)| spans[span].style.faces.iter().collect())
        .collect();
    let ranges: Vec<(Range<usize>, &[&FaceInstance])> = runs
        .iter()
        .zip(&chains)
        .map(|((range, ..), chain)| (range.clone(), chain.as_slice()))
        .collect();
    itemize::itemize_runs(local, &ranges)
        .into_iter()
        .map(|(run, item)| {
            let (_, span, level) = runs[run];
            Item {
                range: paragraph.start + item.range.start..paragraph.start + item.range.end,
                face: spans[span].style.faces[item.face].clone(),
                script: item.script,
                span,
                level,
            }
        })
        .collect()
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
        assert!(!span.style.faces.is_empty(), "a style needs a face");
        at = span.range.end;
    }
    assert!(at == text.len(), "style spans must cover the text");
}

/// The metrics of an empty line at byte offset `at`: those of the first
/// face of the span there, or before it at the text's end. O(spans).
fn empty_metrics(spans: &[StyleSpan], at: usize) -> [f32; 3] {
    let span = spans
        .iter()
        .rfind(|span| span.range.start <= at)
        .or(spans.first());
    span.map_or([0.0; 3], |span| {
        let face = &span.style.faces[0];
        let scale = pixels(&span.style) / f32::from(face.face().units_per_em().max(1));
        line::metrics(face, scale)
    })
}

#[cfg(test)]
mod tests;
