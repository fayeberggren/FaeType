//! Paragraph layout (`docs/design.md`, Paragraph layout): a text with
//! style spans itemized by paragraph, style span, script, and face,
//! shaped, and broken into lines of glyph runs.

mod breaking;
pub mod itemize;
mod line;
mod shaped;

use std::ops::Range;

use crate::face::FaceInstance;
use crate::shape::Feature;
use crate::unicode::bidi;

use breaking::Breaker;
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

/// A laid out paragraph: its lines from the top, in pixels from its top
/// left, y downward.
#[derive(Clone, Debug)]
pub struct ParagraphLayout {
    lines: Vec<Line>,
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
    /// The text's bidi paragraphs (UAX #9, P1) each start a line, and a
    /// text that is empty or ends in a separator ends with an empty line.
    /// O(n × faces) to itemize and the shaping of the items, plus
    /// [`Breaker::lines`]' reshaping.
    ///
    /// # Panics
    ///
    /// If `spans` do not partition `text` in order on character
    /// boundaries, or a span's style has no face.
    pub fn new(text: &str, spans: &[StyleSpan], max_width: f32) -> ParagraphLayout {
        check_spans(text, spans);
        let max_width = if max_width.is_nan() {
            f32::INFINITY
        } else {
            max_width
        };
        let mut items: Vec<Item> = Vec::new();
        let mut shaped = Vec::new();
        let mut lines: Vec<Line> = Vec::new();
        let mut top = 0.0;
        for paragraph in bidi::paragraphs(text) {
            let first = items.len();
            let runs: Vec<(Range<usize>, usize)> = spans
                .iter()
                .enumerate()
                .filter_map(|(index, span)| {
                    let start = span.range.start.max(paragraph.start);
                    let end = span.range.end.min(paragraph.end);
                    (start < end).then_some((start..end, index))
                })
                .collect();
            let chains: Vec<Vec<&FaceInstance>> = runs
                .iter()
                .map(|&(_, span)| spans[span].style.faces.iter().collect())
                .collect();
            let relative: Vec<(Range<usize>, &[&FaceInstance])> = runs
                .iter()
                .zip(&chains)
                .map(|((range, _), chain)| {
                    (
                        range.start - paragraph.start..range.end - paragraph.start,
                        chain.as_slice(),
                    )
                })
                .collect();
            for (run, item) in itemize::itemize_runs(&text[paragraph.clone()], &relative) {
                let span = runs[run].1;
                items.push(Item {
                    range: paragraph.start + item.range.start..paragraph.start + item.range.end,
                    face: spans[span].style.faces[item.face].clone(),
                    script: item.script,
                    span,
                    level: 0,
                });
            }
            for (index, item) in items.iter().enumerate().skip(first) {
                let style = &spans[item.span].style;
                let range = item.range.clone();
                shaped.push(shape_range(text, &paragraph, index, item, style, range));
            }
            let cj = runs
                .iter()
                .all(|&(_, span)| chinese_or_japanese(&spans[span].style.language));
            let flags = breaking::flags(&text[paragraph.clone()], cj);
            let breaker = Breaker {
                text,
                paragraph: paragraph.clone(),
                items: &items,
                shaped: &shaped,
                first,
                last: items.len(),
                spans,
                flags: &flags,
                max_width,
            };
            let context = line::Context {
                items: &items,
                spans,
                level: 0,
                empty: empty_metrics(spans, paragraph.start),
            };
            for broken in breaker.lines() {
                let line = line::place(&context, broken, top);
                top += line.height();
                lines.push(line);
            }
        }
        if text.chars().next_back().is_none_or(is_break) {
            let broken = breaking::Broken {
                range: text.len()..text.len(),
                pieces: Vec::new(),
                hard: true,
            };
            let context = line::Context {
                items: &items,
                spans,
                level: 0,
                empty: empty_metrics(spans, text.len()),
            };
            let line = line::place(&context, broken, top);
            top += line.height();
            lines.push(line);
        }
        ParagraphLayout { lines, height: top }
    }

    /// The lines, from the top.
    pub fn lines(&self) -> &[Line] {
        &self.lines
    }

    /// The height of all lines.
    pub fn height(&self) -> f32 {
        self.height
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
