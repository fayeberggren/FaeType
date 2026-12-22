//! A bidi paragraph of a layout (UAX #9, P1): its text and styles, what
//! preparing it once gives, its items, shaped, with their clusters, and the
//! lines it breaks into. Nothing in it says where it lies: every offset
//! counts from its start and every height from its top, so it stays as it is
//! while the text around it changes.

use crate::shape::cache::ShapeCache;
use crate::tables::base::Baselines;
use crate::unicode::bidi;
use crate::unicode::props::Script;

use super::Align;
use super::breaking::{self, Breaker, GRAPHEME, Reach};
use super::faces::Span;
use super::itemize::Itemizer;
use super::line::{self, Row, Segment};
use super::shaped::{Shapes, Source, baseline_shift, baseline_table, is_break, metrics, pixels};
use super::tabs::TabStops;
use super::tree::Extent;

#[derive(Clone, Debug)]
pub(super) struct Paragraph {
    pub text: Box<str>,
    /// Its style spans: they partition its text in order, none empty but
    /// the last where it gives the empty line after the text its style.
    /// Spans of one style never meet.
    pub spans: Vec<Span>,
    /// Its embedding level.
    pub level: u8,
    /// Its clusters' levels as one line, after L1, which a line's end changes
    /// only by resetting the clusters it ends with that L1 resets there: the
    /// runs of one level, each up to the byte offset it names.
    pub levels: Vec<(usize, u8)>,
    /// Its break [`flags`](breaking::flags).
    flags: Vec<u8>,
    /// Its items and their clusters, and what breaking reads of them.
    pub shapes: Shapes,
    pub reach: Reach,
    /// Its baseline table ([`baseline_table`]).
    pub baselines: Baselines,
    /// The pieces its lines shape again, their tabs, and an ellipsis.
    pub cut: Shapes,
    /// Its lines, and their segments, each line's a range of them.
    pub rows: Vec<Row>,
    pub segments: Vec<Segment>,
}

/// How a layout breaks its paragraphs.
#[derive(Clone, Copy, Debug)]
pub(super) struct Measure {
    /// The width of a line, not negative, or infinite.
    pub width: f32,
    /// Whether the lines that a soft break ends fill it.
    pub justify: bool,
    pub tabs: TabStops,
}

impl Measure {
    /// Lines at most `max_width` pixels wide, a negative width counting as 0
    /// and NaN as infinite, aligned by `align`, with `tabs`.
    pub fn new(max_width: f32, align: Align, tabs: TabStops) -> Measure {
        let width = if max_width.is_nan() {
            f32::INFINITY
        } else {
            max_width.max(0.0)
        };
        Measure {
            width,
            justify: align == Align::Justify && width.is_finite(),
            tabs,
        }
    }
}

/// The runs of one level of the grapheme clusters of `text`, the bidi
/// paragraph `bidi` with the break `flags`, each by its end: a cluster has its
/// first character's level, after L1 for the whole paragraph as one line.
/// O(n) for its n characters.
fn level_runs(text: &str, bidi: &bidi::Paragraph, flags: &[u8]) -> Vec<(usize, u8)> {
    if bidi.levels.iter().all(|&level| level == bidi.level) {
        return vec![(text.len(), bidi.level)];
    }
    let mut runs: Vec<(usize, u8)> = Vec::new();
    let levels = bidi.line_levels(0..bidi.levels.len());
    for ((at, c), &level) in text.char_indices().zip(&levels) {
        let end = at + c.len_utf8();
        match runs.last_mut() {
            Some(run) if run.1 == level || flags[at] & GRAPHEME == 0 => run.0 = end,
            _ => runs.push((end, level)),
        }
    }
    runs
}

/// Whether BCP 47 `language` is Chinese or Japanese, for line breaking's
/// tailoring. O(tag length).
fn chinese_or_japanese(language: &str) -> bool {
    let primary = language.split(['-', '_']).next().unwrap_or("");
    primary.eq_ignore_ascii_case("zh") || primary.eq_ignore_ascii_case("ja")
}

impl Paragraph {
    /// The paragraph `text` in `spans`, which partition it, at embedding
    /// level `base`, or the level of its first strong character (P2, P3)
    /// when `None`: itemised by `itemizer` and shaped through `cache`, not
    /// broken yet. O(n + s) for n characters and s spans, plus
    /// [`breaking::flags`], [`Itemizer::items`], and the shaping of the
    /// items ([`ShapeCache::shape`]).
    pub fn new<'a>(
        cache: &mut ShapeCache,
        text: &'a str,
        spans: Vec<Span>,
        base: Option<u8>,
        itemizer: &mut Itemizer<'a>,
    ) -> Paragraph {
        let bidi = bidi::Paragraph::new(text, base);
        // An empty span after its characters has no say in their breaks.
        let last = spans.partition_point(|span| span.end < text.len());
        let styling = spans.iter().take(last + 1);
        let mut languages = styling.map(|span| &span.styled.style.language);
        let flags = breaking::flags(text, languages.all(|tag| chinese_or_japanese(tag)));
        let items = itemizer.items(text, &spans, &bidi.levels, &flags);
        let baselines = baseline_table(&items, &spans);
        let source = Source {
            text,
            spans: &spans,
            level: bidi.level,
            flags: &flags,
        };
        let graphemes = flags.iter().filter(|&&flag| flag & GRAPHEME != 0).count();
        let mut shapes = Shapes::with_capacity(graphemes - 1);
        for mut item in items {
            let own = item.baselines(&spans[item.span].styled.style);
            item.shift = baseline_shift(&baselines, &own);
            shapes.shape(cache, &source, item);
        }
        Paragraph {
            level: bidi.level,
            levels: level_runs(text, &bidi, &flags),
            reach: Reach::new(&shapes, &flags),
            text: text.into(),
            spans,
            flags,
            shapes,
            baselines,
            cut: Shapes::with_capacity(0),
            rows: Vec::new(),
            segments: Vec::new(),
        }
    }

    /// Its text and what shaping and breaking read of it. O(1).
    pub fn source(&self) -> Source<'_> {
        Source {
            text: &self.text,
            spans: &self.spans,
            level: self.level,
            flags: &self.flags,
        }
    }

    /// Breaks it into lines by `measure`, at most `limit` of them, `after`
    /// bytes of text following it: where the text goes on past the last line
    /// allowed, that one ends with an ellipsis for the rest
    /// ([`Breaker::truncate`]); and the text's last paragraph ends with an
    /// empty line where it is empty or ends in a separator. Returns whether
    /// the limit hides text. O(l × log c + p + h + s × (log spans + log c))
    /// for l lines, c clusters, p pieces, h clusters hanging at the lines'
    /// ends, and s segments, as [`line::place`] places each line; plus the
    /// bytes of the clusters that end a line where levels differ, and the
    /// shaping and measuring of [`Breaker::line`] and [`Breaker::truncate`],
    /// over all lines O(c) clusters measured for any font.
    pub fn break_lines(
        &mut self,
        cache: &mut ShapeCache,
        measure: &Measure,
        limit: usize,
        after: usize,
    ) -> bool {
        // The last breaking's lines go, and their room is reused.
        let mut cut = std::mem::replace(&mut self.cut, Shapes::with_capacity(0));
        let mut segments = std::mem::take(&mut self.segments);
        let mut rows = std::mem::take(&mut self.rows);
        cut.truncate(0, 0);
        segments.clear();
        rows.clear();
        let (len, count) = (self.text.len(), self.shapes.count());
        let mut breaker = Breaker::new(cache, self, &mut cut, measure);
        let mut pieces = Vec::new();
        let (mut top, mut first, mut truncated) = (0.0, 0, false);
        while first < count && rows.len() < limit {
            let (next, mut broken) = breaker.line(first, &mut pieces);
            truncated = rows.len() + 1 == limit && broken.range.end < len + after;
            if truncated {
                broken = breaker.truncate(first, &self.baselines, len + after, &mut pieces);
            }
            let context = line::Context {
                paragraph: self,
                cut: breaker.cut,
                justify: (measure.justify && !broken.hard).then_some(measure.width),
            };
            let row = line::place(&context, broken, &pieces, top, &mut segments);
            top = row.bottom();
            rows.push(row);
            first = next;
        }
        let ended = self.text.chars().next_back().is_none_or(is_break);
        if after == 0 && ended && !truncated && rows.len() < limit {
            rows.push(Row::empty(len, self.empty_metrics(), top, segments.len()));
        }
        (self.cut, self.segments, self.rows) = (cut, segments, rows);
        truncated
    }

    /// The metrics of an empty line after its text: those of the first face
    /// of its last span. O(1).
    fn empty_metrics(&self) -> [f32; 3] {
        let span = self.spans.last();
        let face = span.and_then(|span| Some((span, span.styled.faces.first.as_ref()?)));
        face.map_or([0.0; 3], |(span, face)| {
            let size = pixels(&span.styled.style);
            metrics(face, size / f32::from(face.face().units_per_em().max(1)))
        })
    }

    /// The baseline table of an empty line after its text, which no items
    /// give: the baselines, in Common script, of the face
    /// [`Paragraph::empty_metrics`] takes. O(1) plus one
    /// [`FaceInstance::baselines`](crate::face::FaceInstance::baselines).
    pub fn empty_baselines(&self) -> Baselines {
        let span = self.spans.last();
        let face = span.and_then(|span| Some((span, span.styled.faces.first.as_ref()?)));
        face.map_or_else(Baselines::default, |(span, face)| {
            face.baselines(Script::Common, pixels(&span.styled.style))
        })
    }

    /// What it adds to the layout. O(lines).
    pub fn extent(&self) -> Extent {
        Extent {
            bytes: self.text.len(),
            rows: self.rows.len(),
            height: self.rows.last().map_or(0.0, Row::bottom),
            content: self.rows.iter().map(|row| row.content).fold(0.0, f32::max),
            tabs: self.reach.has_tabs(),
        }
    }
}
