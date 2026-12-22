//! Paragraph layout (`docs/design.md`, Paragraph layout): a text with
//! style spans resolved into bidi paragraphs and levels (UAX #9),
//! itemised by paragraph, style span, bidi level, script, presentation
//! (UTS #51), and face, a style's faces given as a chain or resolved from
//! a family list through discovery, shaped in each item's direction, and
//! broken into lines, up to a line
//! limit that ends the last with an ellipsis; each line reordered into
//! glyph runs, justified, and aligned, its runs set on their baselines
//! by the paragraph's baseline table; then hit-tested from points to
//! cursors and from cursors to carets.

mod breaking;
mod faces;
mod hit;
mod itemize;
mod line;
mod shaped;
mod tabs;

use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::Arc;

use crate::paint::Color;
use crate::shape::cache::ShapeCache;
use crate::shape::{Direction, Feature};
use crate::unicode::bidi::{self, Paragraph};
use crate::unicode::props::Script;

use breaking::{Breaker, Broken};
pub use faces::Faces;
#[cfg(target_os = "linux")]
pub use faces::Families;
use faces::{Resolver, SpanFaces};
pub use hit::{Affinity, Caret, CaretRect, Cursor};
pub use itemize::Presentation;
pub use line::{Glyph, GlyphRun, Line};
use shaped::{
    Item, Shaped, Source, baseline_shift, baseline_table, is_break, pixels, shape_ellipsis,
    shape_range,
};

use crate::tables::base::Baselines;
use tabs::TabStops;

/// How a span's characters are shaped and painted. Spans whose styles
/// differ only in colour and decoration shape as one, so joining,
/// ligatures, and kerning continue across them; they split only glyph
/// runs.
#[derive(Clone, Debug)]
pub struct Style {
    /// A fallback chain of face instances, or a family list that
    /// discovery resolves to one.
    pub faces: Faces,
    /// Pixels per em; a size over 65.535 lays out as 65.535, a negative or
    /// non-finite one as 0.
    pub size: f32,
    /// Features for the whole span; their ranges are ignored.
    pub features: Vec<Feature>,
    /// A BCP 47 language tag, or empty.
    pub language: String,
    /// The text's colour, which the foreground paints of colour glyphs
    /// take too.
    pub color: Color,
    pub decoration: Decoration,
}

impl Style {
    /// Whether text in `self` and in `other` shapes alike: they differ at
    /// most in colour, decoration, and the feature ranges shaping ignores.
    /// O(faces + families + features + language).
    fn shapes_like(&self, other: &Style) -> bool {
        let settings = |style: &Style| {
            style
                .features
                .iter()
                .map(|f| (f.tag, f.value))
                .collect::<Vec<_>>()
        };
        self.faces == other.faces
            && pixels(self) == pixels(other)
            && settings(self) == settings(other)
            && self.language == other.language
    }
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

/// A laid out paragraph: its lines from the top, in pixels from its top
/// left, y downward, and the shaped items they are broken from, which
/// [`ParagraphLayout::rebreak`] breaks again. Two layouts are equal when
/// they place the same lines, clusters, and glyphs.
#[derive(Clone, Debug)]
pub struct ParagraphLayout {
    text: String,
    spans: Vec<StyleSpan>,
    /// The faces breaking reads for each span.
    span_faces: Vec<SpanFaces>,
    tabs: TabStops,
    /// The bidi paragraphs, in order, and their items' shaping.
    paragraphs: Vec<Prepared>,
    shaped: Vec<Arc<Shaped>>,
    /// The level of the empty line after a final separator.
    end_level: u8,
    lines: Vec<Line>,
    /// The lines' segments and glyph runs, each line's a range of them.
    segments: Vec<line::Segment>,
    runs: Vec<GlyphRun>,
    width: f32,
    height: f32,
    truncated: bool,
}

/// A bidi paragraph, itemised and shaped.
#[derive(Clone, Debug)]
struct Prepared {
    range: Range<usize>,
    bidi: Paragraph,
    /// [`breaking::flags`] of its text.
    flags: Vec<u8>,
    /// Whether all its characters sit at its level.
    uniform: bool,
    /// When not, the level of each of its bytes ([`byte_levels`]).
    levels: Vec<u8>,
    /// Its clusters in logical order ([`breaking::order`]), and what
    /// breaking reads of them.
    order: Vec<(usize, usize)>,
    reach: breaking::Reach,
    /// Its baseline table ([`baseline_table`]).
    baselines: Baselines,
}

impl PartialEq for ParagraphLayout {
    /// Whether both place the same lines, segments, and glyph runs in the
    /// same width and height. O(lines + clusters + glyphs) of the lines.
    fn eq(&self, other: &ParagraphLayout) -> bool {
        self.lines == other.lines
            && self.segments == other.segments
            && self.runs == other.runs
            && self.width == other.width
            && self.height == other.height
            && self.truncated == other.truncated
    }
}

/// Whether BCP 47 `language` is Chinese or Japanese, for line breaking's
/// tailoring. O(tag length).
fn chinese_or_japanese(language: &str) -> bool {
    let primary = language.split(['-', '_']).next().unwrap_or("");
    primary.eq_ignore_ascii_case("zh") || primary.eq_ignore_ascii_case("ja")
}

impl ParagraphLayout {
    /// Lays out `text` in `spans`, which partition it in order: each bidi
    /// paragraph (UAX #9, P1) takes `direction`, or the direction of its
    /// first strong character (P2, P3) when `None`, and is itemised and
    /// shaped, then broken into lines as [`ParagraphLayout::rebreak`]
    /// breaks them. The layout keeps copies of `text` and `spans`.
    ///
    /// Every run the layout shapes goes through `cache`, which you own:
    /// keep one for all the layouts of a thread, and a text laid out again
    /// takes its shaped runs from it, as does any other text that holds
    /// one of them between the same characters. What the cache holds never
    /// changes the layout.
    ///
    /// O(n × faces + p × log s) for p paragraphs and s spans to itemise,
    /// plus the shaping of the items ([`ShapeCache::shape`]) and the
    /// breaking, and the resolution of family lists.
    ///
    /// # Panics
    ///
    /// If `spans` do not partition `text` in order on character
    /// boundaries, or a span's style is a chain without a face.
    pub fn new(
        cache: &mut ShapeCache,
        text: &str,
        spans: &[StyleSpan],
        max_width: f32,
        direction: Option<Direction>,
        max_lines: Option<NonZeroUsize>,
        align: Align,
    ) -> ParagraphLayout {
        check_spans(text, spans);
        let base = direction.map(|d| u8::from(d == Direction::RightToLeft));
        let mut resolver = Resolver::new(spans);
        let span_faces: Vec<SpanFaces> = (0..spans.len())
            .map(|span| resolver.span_faces(span).clone())
            .collect();
        // The first span that holds text stands for the paragraph's style.
        let holds_text = |span: &StyleSpan| !span.range.is_empty();
        let tabs = match spans.iter().position(holds_text) {
            Some(span) if text.contains('\t') => {
                TabStops::new(cache, &spans[span].style, span_faces[span].first.as_ref())
            }
            _ => TabStops::default(),
        };
        let mut shaped = Vec::new();
        let mut paragraphs = Vec::new();
        for range in bidi::paragraphs(text) {
            let bidi = Paragraph::new(&text[range.clone()], base);
            let cj = spans[spans.partition_point(|span| span.range.end <= range.start)..]
                .iter()
                .take_while(|span| span.range.start < range.end)
                .filter(|span| !span.range.is_empty())
                .all(|span| chinese_or_japanese(&span.style.language));
            let flags = breaking::flags(&text[range.clone()], cj);
            let items = paragraph_items(text, &range, &mut resolver, &bidi.levels, &flags);
            let baselines = baseline_table(&items, spans);
            let source = Source {
                text,
                spans,
                paragraph: range.clone(),
                level: bidi.level,
                flags: &flags,
            };
            let first = shaped.len();
            for mut item in items {
                let own = item.baselines(&spans[item.span].style);
                item.shift = baseline_shift(&baselines, &own);
                let whole = item.range.clone();
                shaped.push(Arc::new(shape_range(
                    cache,
                    &source,
                    &Arc::new(item),
                    whole,
                )));
            }
            let uniform = bidi.levels.iter().all(|&level| level == bidi.level);
            let order = breaking::order(&shaped[first..], first);
            let reach = breaking::Reach::new(text, &shaped, &order, &flags, range.start);
            let levels = if uniform {
                Vec::new()
            } else {
                byte_levels(&text[range.clone()], &bidi)
            };
            paragraphs.push(Prepared {
                range,
                bidi,
                flags,
                uniform,
                levels,
                order,
                reach,
                baselines,
            });
        }
        let end_level = paragraphs
            .last()
            .map_or(base.unwrap_or(0), |paragraph| paragraph.bidi.level);
        let mut layout = ParagraphLayout {
            text: text.to_owned(),
            spans: spans.to_vec(),
            span_faces,
            tabs,
            paragraphs,
            shaped,
            end_level,
            lines: Vec::new(),
            segments: Vec::new(),
            runs: Vec::new(),
            width: 0.0,
            height: 0.0,
            truncated: false,
        };
        layout.rebreak(cache, max_width, max_lines, align);
        layout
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
    /// lines equal a new layout's. O(l × log c + p + h + s × levels + r ×
    /// (log spans + log c)) for l lines, c clusters of a paragraph, p
    /// pieces, h clusters hanging at the lines' ends, s segments, and r
    /// runs, as `line::place` places each line; plus O(log spans) per
    /// paragraph for its empty lines' metrics; in paragraphs that are not
    /// uniform, the lines' clusters and the bytes of the clusters that end
    /// them; the ellipsis's shaping on the line a line limit cuts; and the
    /// shaping and measuring of `Breaker::fit` and `Breaker::ends`, over a
    /// paragraph O(c) clusters measured for any font.
    pub fn rebreak(
        &mut self,
        cache: &mut ShapeCache,
        max_width: f32,
        max_lines: Option<NonZeroUsize>,
        align: Align,
    ) {
        let max_width = if max_width.is_nan() {
            f32::INFINITY
        } else {
            max_width.max(0.0)
        };
        let justify = (align == Align::Justify && max_width.is_finite()).then_some(max_width);
        let limit = max_lines.map_or(usize::MAX, NonZeroUsize::get);
        let (text, spans) = (self.text.as_str(), self.spans.as_slice());
        // The last breaking's lines go, and their room is reused.
        let mut lines = std::mem::take(&mut self.lines);
        let mut segments = std::mem::take(&mut self.segments);
        let mut runs = std::mem::take(&mut self.runs);
        lines.clear();
        segments.clear();
        runs.clear();
        let mut pieces = Vec::new();
        let mut top = 0.0;
        let mut truncated = false;
        for (index, prepared) in self.paragraphs.iter().enumerate() {
            let (range, paragraph, flags) = (&prepared.range, &prepared.bidi, &prepared.flags);
            let source = Source {
                text,
                spans,
                paragraph: range.clone(),
                level: paragraph.level,
                flags,
            };
            let clusters = (&prepared.order[..], &prepared.reach);
            let (shaped, tabs) = (&self.shaped, self.tabs);
            let mut breaker = Breaker::new(cache, source, shaped, clusters, tabs, max_width);
            let mut context = line::Context {
                text,
                levels: &prepared.levels,
                start: range.start,
                spans,
                paragraph: index,
                level: paragraph.level,
                uniform: prepared.uniform,
                empty: empty_metrics(spans, &self.span_faces, range.start),
                baselines: prepared.baselines,
                justify,
            };
            let mut cut_from = None;
            let mut first = 0;
            while first < prepared.order.len() && lines.len() < limit {
                let (next, broken) = breaker.line(first, &mut pieces);
                if lines.len() + 1 == limit && broken.range.end < text.len() {
                    cut_from = Some(broken.range.start);
                    break;
                }
                let output = (&mut segments, &mut runs);
                let line = line::place(&context, broken, &pieces, top, output);
                top += line.height();
                lines.push(line);
                first = next;
            }
            let Some(start) = cut_from else {
                continue;
            };
            // The last line: what fits from `start` with the ellipsis.
            let span = spans.partition_point(|span| span.range.end <= start);
            let style = &spans[span].style;
            let mut ellipsis = Item {
                range: start..start,
                face: self.span_faces[span].ellipsis.clone(),
                script: Script::Common,
                presentation: Presentation::Text,
                span,
                level: paragraph.level,
                shift: 0.0,
            };
            ellipsis.shift = baseline_shift(&prepared.baselines, &ellipsis.baselines(style));
            let ellipsis = shape_ellipsis(breaker.cache, &Arc::new(ellipsis), style);
            let broken = breaker.truncate(start, ellipsis, &mut pieces);
            context.justify = None;
            let output = (&mut segments, &mut runs);
            let line = line::place(&context, broken, &pieces, top, output);
            top += line.height();
            lines.push(line);
            truncated = true;
            break;
        }
        if !truncated && lines.len() < limit && text.chars().next_back().is_none_or(is_break) {
            let broken = Broken {
                range: text.len()..text.len(),
                room: 0.0,
                hard: true,
            };
            let context = line::Context {
                text,
                levels: &[],
                start: text.len(),
                spans,
                paragraph: self.paragraphs.len().saturating_sub(1),
                level: self.end_level,
                uniform: true,
                empty: empty_metrics(spans, &self.span_faces, text.len()),
                baselines: empty_baselines(spans, &self.span_faces, text.len()),
                justify: None,
            };
            let output = (&mut segments, &mut runs);
            let line = line::place(&context, broken, &[], top, output);
            top += line.height();
            lines.push(line);
        }
        let width = if max_width.is_finite() {
            max_width
        } else {
            lines.iter().map(Line::content_width).fold(0.0, f32::max)
        };
        for line in &mut lines {
            let segments = &mut segments[line.segments.clone()];
            line.align(align, width, segments, &mut runs[line.runs.clone()]);
        }
        self.lines = lines;
        self.segments = segments;
        self.runs = runs;
        self.width = width;
        self.height = top;
        self.truncated = truncated;
    }

    /// Whether the line limit hides text behind an ellipsis.
    pub fn truncated(&self) -> bool {
        self.truncated
    }

    /// The lines, from the top.
    pub fn lines(&self) -> &[Line] {
        &self.lines
    }

    /// The glyph runs of `line`, one of this layout's current
    /// [`ParagraphLayout::lines`], from left to right. A line of another
    /// layout, or one kept from before a re-break, names runs by index
    /// only: it gets whatever this layout holds there, or none. O(1).
    pub fn runs(&self, line: &Line) -> &[GlyphRun] {
        self.runs.get(line.runs.clone()).unwrap_or(&[])
    }

    /// The width lines align in: the maximum width, or when that is infinite
    /// the largest [`Line::content_width`], in which the same text keeps its
    /// lines.
    pub fn width(&self) -> f32 {
        self.width
    }

    /// The height of all lines.
    pub fn height(&self) -> f32 {
        self.height
    }
}

/// The level of each byte of `text`, the bidi paragraph `bidi`: that of
/// its character after L1 for the whole paragraph as one line, which a
/// line's end changes only by resetting the characters it ends with that
/// L1 resets there. O(n) for its n bytes.
fn byte_levels(text: &str, bidi: &Paragraph) -> Vec<u8> {
    let l1 = bidi.line_levels(0..text.chars().count());
    let mut levels = vec![bidi.level; text.len()];
    for ((offset, c), &level) in text.char_indices().zip(&l1) {
        levels[offset..offset + c.len_utf8()].fill(level);
    }
    levels
}

/// The items of the bidi paragraph `text[paragraph]`, whose characters have
/// `levels` and which has the break `flags`: each tab alone, and between
/// them its runs of one level and of style spans that shape alike, between
/// mandatory breaks, so no cluster holds one, each grapheme cluster whole at
/// its first character's level and in its span, itemised by script,
/// presentation, and face, each item taking the first span of its run, its
/// faces from `resolver`. O(n × faces + s × (faces + features)) for s spans,
/// the second from comparing styles at each span change, plus the resolver's
/// work.
fn paragraph_items(
    text: &str,
    paragraph: &Range<usize>,
    resolver: &mut Resolver,
    levels: &[u8],
    flags: &[u8],
) -> Vec<Item> {
    let spans = resolver.spans();
    let local = &text[paragraph.clone()];
    let mut runs: Vec<(Range<usize>, usize, u8)> = Vec::new();
    let mut span = spans.partition_point(|span| span.range.end <= paragraph.start);
    // Whether the current span shapes like the last run's first span.
    let (mut previous, mut alike) = (usize::MAX, false);
    let mut after_tab = false;
    for ((offset, c), &level) in local.char_indices().zip(levels) {
        let end = offset + c.len_utf8();
        if flags[offset] & breaking::GRAPHEME == 0 {
            if let Some((range, ..)) = runs.last_mut() {
                range.end = end;
            }
            continue;
        }
        while spans[span].range.end <= paragraph.start + offset {
            span += 1;
        }
        if span != previous {
            previous = span;
            alike = runs
                .last()
                .is_some_and(|&(_, first, _)| spans[first].style.shapes_like(&spans[span].style));
        }
        let mandatory = flags[offset] & breaking::MANDATORY != 0;
        let apart = mandatory || after_tab || c == '\t';
        after_tab = c == '\t';
        match runs.last_mut() {
            Some((range, _, l)) if alike && *l == level && !apart => range.end = end,
            _ => {
                runs.push((offset..end, span, level));
                alike = true;
            }
        }
    }
    let ranges: Vec<(Range<usize>, usize)> = runs
        .iter()
        .map(|(range, span, _)| (range.clone(), *span))
        .collect();
    itemize::itemize_runs(local, &ranges, resolver)
        .into_iter()
        .map(|(run, item)| {
            let (_, span, level) = runs[run];
            Item {
                range: paragraph.start + item.range.start..paragraph.start + item.range.end,
                face: item.face,
                script: item.script,
                presentation: item.presentation,
                span,
                level,
                shift: 0.0,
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
        match &span.style.faces {
            Faces::Chain(chain) => assert!(!chain.is_empty(), "a style needs a face"),
            #[cfg(target_os = "linux")]
            Faces::Families(_) => {}
        }
        at = span.range.end;
    }
    assert!(at == text.len(), "style spans must cover the text");
}

/// The metrics of an empty line at byte offset `at`: those of the first
/// face of the last span that starts there or before, whose faces
/// `span_faces` holds. O(log spans).
fn empty_metrics(spans: &[StyleSpan], span_faces: &[SpanFaces], at: usize) -> [f32; 3] {
    let index = spans.partition_point(|span| span.range.start <= at);
    let index = index.saturating_sub(1);
    spans.get(index).map_or([0.0; 3], |span| {
        let Some(face) = &span_faces[index].first else {
            return [0.0; 3];
        };
        let scale = pixels(&span.style) / f32::from(face.face().units_per_em().max(1));
        line::metrics(face, scale)
    })
}

/// The baseline table of an empty line at byte offset `at`, which no
/// paragraph's items give: the baselines, in Common script, of the face
/// [`empty_metrics`] takes. O(log spans) plus one
/// [`FaceInstance::baselines`](crate::face::FaceInstance::baselines).
fn empty_baselines(spans: &[StyleSpan], span_faces: &[SpanFaces], at: usize) -> Baselines {
    let index = spans.partition_point(|span| span.range.start <= at);
    let index = index.saturating_sub(1);
    let face = span_faces.get(index).and_then(|faces| faces.first.as_ref());
    match (spans.get(index), face) {
        (Some(span), Some(face)) => face.baselines(Script::Common, pixels(&span.style)),
        _ => Baselines::default(),
    }
}

#[cfg(test)]
mod tests;
