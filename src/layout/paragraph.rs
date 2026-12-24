//! A bidi paragraph of a layout (UAX #9, P1): its text and styles, what
//! preparing it once gives, its items, shaped, with their clusters, and the
//! lines it breaks into. Nothing in it says where it lies: every offset
//! counts from its start and every height from its top, so it stays as it is
//! while the text around it changes.

use crate::shape::ShapeCache;
use crate::unicode::props::{BidiClass, Place};
use crate::unicode::{bidi, has_language};

use super::breaking::{self, Breaker, GRAPHEME, Reach};
use super::faces::Span;
use super::itemize::Itemizer;
use super::line::{self, Row, Segment};
use super::shaped::{
    BOX, Frame, Item, Orientation, ScriptMetrics, Setting, Shapes, Source, dominant, is_break,
    length, on_grid, turned,
};
use super::tabs::TabStops;
use super::tree::Extent;
use super::{Align, ParagraphStyle};

#[derive(Clone, Debug)]
pub(super) struct Paragraph {
    pub source: Source,
    /// Its clusters' levels as one line, after L1, which a line's end changes
    /// only by resetting the clusters it ends with that L1 resets there: the
    /// runs of one level, each up to the byte offset it names.
    pub levels: Vec<(usize, u8)>,
    /// Its items and their clusters, and what breaking reads of them.
    pub shapes: Shapes,
    pub reach: Reach,
    /// What its [`dominant`] run gives its lines.
    pub frame: Frame,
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
    /// How far in pixels a paragraph's first line starts from the start edge,
    /// on the grid ([`super::shaped::length`]).
    pub indent: f32,
    /// The height that is set for the lines, if any, not negative and on the
    /// grid.
    pub line_height: Option<f32>,
}

impl Measure {
    /// Lines as `style` has them, with the default tab stops.
    pub fn new(style: &ParagraphStyle) -> Measure {
        Measure {
            width: 0.0,
            justify: false,
            tabs: TabStops::default(),
            indent: length(style.indent),
            line_height: style.line_height.map(|height| length(height).max(0.0)),
        }
        .within(style.max_width, style.align)
    }

    /// The same for lines at most `max_width` pixels wide, a negative width
    /// counting as 0 and NaN as infinite, aligned by `align`.
    pub fn within(self, max_width: f32, align: Align) -> Measure {
        let width = if max_width.is_nan() {
            f32::INFINITY
        } else {
            max_width.max(0.0)
        };
        Measure {
            width,
            justify: align == Align::Justify && width.is_finite(),
            ..self
        }
    }
}

/// The runs of one level of the grapheme clusters of `text`, the bidi
/// paragraph `bidi` with the break `flags`, each by its end: a cluster has its
/// first character's level, after L1 for the whole paragraph as one line.
/// O(n) for its n bytes.
fn level_runs(text: &str, bidi: &bidi::Paragraph, flags: &[u8]) -> Vec<(usize, u8)> {
    if bidi.runs.is_empty() {
        return vec![(text.len(), bidi.level)];
    }
    let mut runs: Vec<(usize, u8)> = Vec::new();
    for (mut end, level) in bidi.line_runs(text, 0..text.len()) {
        if runs.last().is_some_and(|run| end <= run.0) {
            // It lies in the last cluster, whose end is known.
            continue;
        }
        while flags[end] & GRAPHEME == 0 {
            end += 1;
        }
        match runs.last_mut() {
            Some(run) if run.1 == level => run.0 = end,
            _ => runs.push((end, level)),
        }
    }
    runs
}

/// The ascent, descent, and line gap of a line of `height` pixels, on the grid
/// ([`on_grid`]), about text of `metrics`: what it leaves beside their ascent and
/// descent, or lacks, goes half above and half below, as the half-leading of CSS
/// Inline 3 (5.3), and nothing into the gap. O(1).
fn about([ascent, descent, _]: [f32; 3], height: f32) -> [f32; 3] {
    let above = on_grid(ascent + (height - ascent - descent) / 2.0);
    [above, height - above, 0.0]
}

impl Paragraph {
    /// The paragraph `text` in `spans`, which partition it, at embedding
    /// level `base`, or the level of its first strong character (P2, P3)
    /// when `None`, whose lines are `line_height` pixels high where that is
    /// set: itemised by `itemizer` and shaped through `cache`, not broken yet.
    /// O(n + s) for n characters and s spans, plus [`breaking::flags`],
    /// [`Itemizer::items`], and the shaping of the items
    /// ([`ShapeCache::shape`]).
    pub fn new<'a>(
        cache: &mut ShapeCache,
        text: &'a str,
        spans: Vec<Span>,
        base: Option<u8>,
        line_height: Option<f32>,
        itemizer: &mut Itemizer<'a>,
    ) -> Paragraph {
        let bidi = bidi::Paragraph::new(text, base);
        // An empty span after its characters has no say in them.
        let last = spans.partition_point(|span| span.end < text.len());
        let mut styles = spans.iter().take(last + 1).map(|span| &span.styled.style);
        let spaced = styles.clone().any(|style| style.letter_spacing != 0.0);
        let boxed = styles.clone().any(|style| style.inline_box.is_some());
        let chinese_or_japanese = styles.all(|style| has_language(&style.language, &["zh", "ja"]));
        let mut flags = breaking::flags(text, chinese_or_japanese);
        if boxed {
            // No character before a box joins it, as a prepended mark does the
            // character after it (UAX #29, GB9b).
            for (at, _) in text.match_indices(BOX) {
                flags[at] |= GRAPHEME;
            }
        }
        let items = itemizer.items(cache, text, &spans, &bidi, &flags);
        let source = Source {
            text: text.into(),
            spans,
            level: bidi.level,
            flags,
            spaced,
            vertical: itemizer.vertical,
        };
        let mut metrics = |item: &Item| itemizer.metrics(item, &source.spans[item.span].styled);
        let dominant = dominant(&items);
        let given = dominant.map_or_else(ScriptMetrics::default, &mut metrics);
        let word = match source.vertical {
            true => turned(&items, text, &source.spans),
            false => None,
        };
        let mut frame = Frame::new(&given, word.map(&mut metrics).as_ref());
        // Of the style alone, not of the face that a fallback chose, so that
        // paragraphs of one style have one strut in every script, about the centre
        // of a vertical line.
        frame.strut = line_height.map(|height| {
            let text = dominant.map_or_else(Setting::default, |item| {
                let first = ScriptMetrics::first(&source.spans[item.span].styled);
                let orientation = match source.vertical {
                    true => Orientation::Upright,
                    false => Orientation::Level,
                };
                first.on(&frame, orientation)
            });
            about(text.metrics, height)
        });
        let flags = source.flags.iter();
        let graphemes = flags.filter(|&&flag| flag & GRAPHEME != 0).count();
        let mut shapes = Shapes::with_capacity(graphemes - 1);
        for mut item in items {
            item.setting = metrics(&item).on(&frame, item.orientation);
            if let Some(held) = source.inline_box(&item) {
                // The line gap, half above the line's ascent and half below its
                // descent, belongs to the text: a box reaches into it.
                let [ascent, descent, line_gap] = &mut item.setting.metrics;
                let (under, half) = (frame.under_box(item.orientation), *line_gap / 2.0);
                *ascent = ascent.max(held.ascent + under - half);
                *descent = descent.max(held.descent - under - half);
            }
            shapes.shape(cache, &source, item);
        }
        Paragraph {
            levels: level_runs(text, &bidi, &source.flags),
            reach: Reach::new(&shapes, &source.flags),
            source,
            shapes,
            frame,
            cut: Shapes::with_capacity(0),
            rows: Vec::new(),
            segments: Vec::new(),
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
        let (len, count) = (self.source.text.len(), self.shapes.count());
        let mut breaker = Breaker::new(cache, self, &mut cut, measure);
        let mut pieces = Vec::new();
        let (mut top, mut first, mut truncated) = (0.0, 0, false);
        while first < count && rows.len() < limit {
            let (next, mut broken) = breaker.line(first, &mut pieces);
            if rows.len() + 1 == limit && broken.range.end < len + after {
                (broken, truncated) =
                    breaker.truncate(first, &self.frame, len + after, &mut pieces);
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
        let last = self.source.text.chars().next_back();
        let ended = last.is_none_or(|c| is_break(Place::of(c)));
        if after == 0 && ended && !truncated && rows.len() < limit {
            // A line separator ends no paragraph, so starts none.
            let starts = last.is_none_or(|c| Place::of(c).class().bidi() == BidiClass::B);
            let indent = if starts { measure.indent } else { 0.0 };
            let after = self.after();
            let frame = Frame::new(&after, None);
            let metrics = after.on(&frame, self.source.lying()).metrics;
            let height = measure.line_height;
            let metrics = height.map_or(metrics, |height| about(metrics, height));
            rows.push(Row::empty((len, segments.len()), metrics, top, indent));
        }
        (self.cut, self.segments, self.rows) = (cut, segments, rows);
        truncated
    }

    /// What the first face of its last span gives an empty line after its text,
    /// which has no items, in Common script. O(as for [`ScriptMetrics::new`]).
    pub fn after(&self) -> ScriptMetrics {
        let last = self.source.spans.last();
        last.map_or_else(ScriptMetrics::default, |last| {
            ScriptMetrics::first(&last.styled)
        })
    }

    /// What it adds to the layout. O(lines).
    pub fn extent(&self) -> Extent {
        Extent {
            bytes: self.source.text.len(),
            rows: self.rows.len(),
            height: self.rows.last().map_or(0.0, Row::bottom),
            content: self.rows.iter().map(|row| row.content).fold(0.0, f32::max),
            tabs: self.reach.has_tabs(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cluster_of_many_levels_is_looked_over_once() {
        // An Arabic and a Kaithi number sign, which join what follows: one cluster.
        // Looking for its end from each of its runs would take 10^10 steps.
        let text = "\u{600}\u{110BD}".repeat(100_000) + "a";
        let bidi = bidi::Paragraph::new(&text, Some(0));
        assert!(bidi.runs.len() >= 200_000);
        let runs = level_runs(&text, &bidi, &breaking::flags(&text, false));
        assert_eq!(runs, [(text.len(), 2)]);
    }
}
