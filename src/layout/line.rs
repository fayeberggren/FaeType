//! Lines (`docs/design.md`, Paragraph layout, step 4): a broken line's
//! pieces cut into segments of one piece, bidi level, and style span, the
//! segments reordered by level and justified, and its metrics from its faces
//! and their baseline shifts. A line's row keeps what depends on its own
//! paragraph alone; [`Line`] and [`GlyphRun`] place it, aligned, as they
//! are read. A segment is a range of its shaping's clusters, whose sums of
//! advances place each of them, so placing a line costs per segment.

use std::ops::Range;

use crate::face::FaceInstance;
use crate::tables::base::Baselines;
use crate::unicode::bidi;
use crate::unicode::props::{Place, Script};

use super::breaking::{Broken, Piece};
use super::itemize::Presentation;
use super::paragraph::Paragraph;
use super::shaped::{Cluster, Item, Kind, Orientation, Shapes, Widens, on_grid, pixels};
use super::spacing::Space;
use super::{Align, InlineBox, ParagraphLayout, Style, WritingMode};

/// A glyph placed in the layout.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Glyph {
    pub id: u16,
    /// Its origin in pixels from the layout's top left, y downward: on
    /// its line's baseline, moved by its item's baseline shift and the
    /// glyph's offset. In vertical text
    /// [`to_page`](ParagraphLayout::to_page) puts it on the page.
    pub x: f32,
    pub y: f32,
    /// Its advance in pixels, without letter spacing and justification.
    pub advance: f32,
    /// The byte offset in the text of the first character it draws.
    pub cluster: usize,
}

/// Glyphs of one face, size, presentation, style, and bidi level, in
/// visual order from left to right: a shaped item's glyphs cut where the
/// style changes, so each run paints in its colour and decoration, but
/// not inside a ligature, which takes its first character's; or a tab,
/// without glyphs, over whose width its style's decoration runs. It gives
/// its glyphs, placed, when read; two runs are equal when they draw the same
/// glyphs alike, over the same width.
#[derive(Clone, Debug)]
pub struct GlyphRun<'a> {
    pub face: &'a FaceInstance,
    /// Pixels per em.
    pub size: f32,
    /// Emoji or text presentation (UTS #51), which chose the face.
    pub presentation: Presentation,
    /// The script of its text, whose characters common to scripts take the
    /// surrounding one: what [`Reference::of`](crate::fit::Reference::of)
    /// asks to fit a glyph of it to the pixel grid.
    pub script: Script,
    /// The style whose characters it draws, a glyph whose cluster spans
    /// several taking its first character's.
    pub style: &'a Style,
    /// The bidi level of its characters: odd for right to left.
    pub level: u8,
    /// Whether its glyphs are drawn turned a quarter clockwise about their
    /// origins: those of a vertical layout but for upright characters, such as
    /// Han (UAX #50).
    pub turned: bool,
    placed: Placed<'a>,
    baseline: f32,
    /// Where its paragraph starts in the text.
    start: usize,
}

impl<'a> GlyphRun<'a> {
    /// Its left edge in pixels from the layout's left. O(1).
    pub fn x(&self) -> f32 {
        self.placed.left as f32
    }

    /// Its advance width in pixels, with its white space, even that which
    /// hangs at its line's end, its letter spacing, and its justification.
    /// O(1).
    pub fn width(&self) -> f32 {
        self.placed.advance(self.placed.clusters()) as f32
    }

    /// Its glyphs from left to right, each placed in the layout, on
    /// its line's baseline moved up by its item's baseline shift; the
    /// separators that end a line draw none. O(clusters + glyphs).
    pub fn glyphs(&self) -> impl Iterator<Item = Glyph> + use<'a> {
        let (placed, start) = (self.placed, self.start);
        let item = placed.item();
        let (glyphs, scale) = (item.glyphs(), item.setting.scale);
        let baseline = self.baseline - item.setting.shift;
        // Where a ligature starts whose parts, right to left, come before
        // the first, which has its glyphs.
        let mut ligature = None;
        let clusters = placed.visual().map(move |k| (k, placed.cluster(k)));
        let drawn = clusters.filter(|(_, cluster)| cluster.kind != Kind::Break);
        drawn.flat_map(move |(k, cluster)| {
            let left = placed.glyphs_left(k);
            let mut pen = match cluster.inner {
                true if placed.rtl() => *ligature.get_or_insert(left),
                _ => ligature.take().unwrap_or(left),
            };
            let at = start + cluster.range().start;
            let (Range { end, .. }, inside) = (cluster.glyphs(), placed.space(k).inside);
            cluster.glyphs().map(move |g| {
                let glyph = &glyphs[g];
                if g + 1 == end {
                    pen += f64::from(inside);
                }
                let advance = glyph.x_advance as f32 * scale;
                let x = pen as f32 + glyph.x_offset as f32 * scale;
                pen += f64::from(advance);
                Glyph {
                    id: glyph.glyph,
                    x,
                    y: baseline - glyph.y_offset as f32 * scale,
                    advance,
                    cluster: at,
                }
            })
        })
    }

    /// How many glyphs it draws. O(clusters).
    pub fn len(&self) -> usize {
        let clusters = self.placed.clusters().map(|k| self.placed.cluster(k));
        clusters
            .filter(|cluster| cluster.kind != Kind::Break)
            .map(|cluster| cluster.glyphs().len())
            .sum()
    }

    /// Whether it draws no glyph. O(clusters).
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl PartialEq for GlyphRun<'_> {
    /// The same face, size, presentation, style, and level, the same place,
    /// and the same glyphs at the same places. O(clusters + glyphs).
    fn eq(&self, other: &GlyphRun) -> bool {
        self.face == other.face
            && self.size == other.size
            && self.presentation == other.presentation
            && self.style == other.style
            && self.level == other.level
            && self.turned == other.turned
            && (self.x(), self.width()) == (other.x(), other.width())
            && self.glyphs().eq(other.glyphs())
    }
}

/// A box ([`Style::inline_box`]) placed in the layout.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlacedBox<'a> {
    /// Its left edge and its baseline in pixels from the layout's top left, y
    /// downward. In vertical text [`to_page`](ParagraphLayout::to_page) puts
    /// them on the page.
    pub x: f32,
    pub y: f32,
    /// The box as it is laid out.
    pub size: InlineBox,
    /// The byte offset in the text of its U+FFFC.
    pub cluster: usize,
    pub style: &'a Style,
}

/// The justification of a segment: by default none.
#[derive(Clone, Debug, Default)]
struct Justify {
    /// The space of each opportunity in pixels.
    each: f64,
    /// Its clusters from the first that shows to the last content one that
    /// does: the opportunities between these are its own.
    clusters: Range<usize>,
}

/// A run of a line's clusters of one piece, bidi level, and style span.
#[derive(Clone, Debug)]
pub(super) struct Segment {
    piece: Piece,
    pub level: u8,
    span: usize,
    /// Its left edge from the line's.
    x: f64,
    justify: Justify,
    /// Whether it also has the space of an opportunity before all its clusters,
    /// and after them, where it meets another segment ([`Context::fill`]). Only
    /// one that runs right to left has any before them.
    ends: [bool; 2],
    /// Whether its opportunities are those of a line that has no other
    /// ([`Shapes::opportunities`]).
    loose: bool,
    /// The clusters of its shaping whose letter spacing before, and after,
    /// them is dropped, as a line has none at its ends.
    trim: [Option<usize>; 2],
}

/// A segment in the layout: what it draws, and its left edge there.
#[derive(Clone, Copy, Debug)]
pub(super) struct Placed<'a> {
    shapes: &'a Shapes,
    segment: &'a Segment,
    left: f64,
}

impl<'a> Placed<'a> {
    pub fn rtl(&self) -> bool {
        self.segment.level % 2 == 1
    }

    /// Its clusters in its shaping, logical.
    pub fn clusters(&self) -> Range<usize> {
        self.segment.piece.clusters.clone()
    }

    /// The cluster drawn in place `at` of them from the left, as if they
    /// were numbered as their places are; and so the place of cluster `at`.
    /// O(1).
    pub fn flip(&self, at: usize) -> usize {
        let Range { start, end } = self.segment.piece.clusters;
        if self.rtl() { start + end - 1 - at } else { at }
    }

    /// The letter spacing of cluster `k`, without what is dropped. O(1).
    fn space(&self, k: usize) -> Space {
        let mut space = self.shapes.space(k);
        let [lead, tail] = self.segment.trim;
        if lead == Some(k) {
            space.lead = 0.0;
        }
        if tail == Some(k) {
            space.tail = 0.0;
        }
        space
    }

    /// Its clusters from left to right. O(1) each.
    pub fn visual(self) -> impl Iterator<Item = usize> + use<'a> {
        self.clusters().map(move |at| self.flip(at))
    }

    /// Those of its clusters that advance less than nothing, in logical
    /// order. O(log b) for the b of its shaping.
    pub fn backward(&self) -> &'a [usize] {
        let Range { start, end } = self.clusters();
        let backward = &self.shapes.backward;
        let index = |at| backward.partition_point(|&k| k < at);
        &backward[index(start)..index(end)]
    }

    /// Cluster `k` of its shaping. O(1).
    pub fn cluster(&self, k: usize) -> &'a Cluster {
        &self.shapes.clusters[k]
    }

    fn item(&self) -> &'a Item {
        &self.shapes.items[self.segment.piece.item]
    }

    /// The opportunities whose space justification puts in its clusters `range`,
    /// each with the cluster before it but for the one before them all. O(1).
    fn opportunities(&self, range: Range<usize>) -> usize {
        let Range { start, end } = self.clusters();
        let clusters = &self.segment.justify.clusters;
        let [before, after] = self.segment.ends;
        let within = |k: usize| k.clamp(clusters.start, clusters.end);
        self.shapes
            .opportunities(within(range.start), within(range.end), self.segment.loose)
            + usize::from(before && range.contains(&start))
            + usize::from(after && range.contains(&(end - 1)))
    }

    /// The advance of its clusters `range` with their letter spacing. O(1).
    fn own(&self, range: Range<usize>) -> f64 {
        let own = self.shapes.advance(range.clone());
        if !self.shapes.spaced() {
            return own;
        }
        let trim = self.segment.trim.map(|k| k.filter(|k| range.contains(k)));
        let [lead, tail] = trim.map(|k| k.map_or_else(Space::default, |k| self.shapes.space(k)));
        own - f64::from(lead.lead) - f64::from(tail.tail)
    }

    /// The advance of its clusters `range`, with their letter spacing and
    /// justification space. O(1).
    fn advance(&self, range: Range<usize>) -> f64 {
        let own = self.own(range.clone());
        match self.segment.justify.each {
            0.0 => own,
            each => own + each * self.opportunities(range) as f64,
        }
    }

    /// Where its boundary before cluster `k` lies, or after its last. O(1).
    pub fn edge(&self, k: usize) -> f64 {
        let Range { start, end } = self.clusters();
        self.left + self.advance(if self.rtl() { k..end } else { start..k })
    }

    /// The edges of cluster `k`, from left to right. O(1).
    pub fn edges(&self, k: usize) -> (f32, f32) {
        let (leading, trailing) = (self.edge(k) as f32, self.edge(k + 1) as f32);
        if self.rtl() {
            (trailing, leading)
        } else {
            (leading, trailing)
        }
    }

    /// Where the glyphs of cluster `k` start: past the letter spacing on its
    /// left, and right to left between its justification spaces. O(1).
    fn glyphs_left(&self, k: usize) -> f64 {
        let space = self.space(k);
        if self.rtl() {
            let Segment { justify, ends, .. } = self.segment;
            let before = if ends[0] && k == self.clusters().start {
                justify.each
            } else {
                0.0
            };
            self.edge(k) - before - self.own(k..k + 1) + f64::from(space.tail)
        } else {
            self.edge(k) + f64::from(space.lead)
        }
    }
}

/// A line as its paragraph keeps it: its offsets count from the
/// paragraph's start, its top from the paragraph's.
#[derive(Clone, Debug)]
pub(super) struct Row {
    pub range: Range<usize>,
    pub top: f64,
    /// The ascent, descent, and line gap of [`Line`].
    metrics: [f32; 3],
    /// [`Line::width`].
    width: f32,
    /// How far from its paragraph's start edge it starts.
    indent: f32,
    /// [`Line::content_width`].
    pub content: f32,
    /// The advance of the white space and separators that hang at its
    /// end: those of the classes L1 resets to the paragraph's level, and
    /// U+202F where its item is at that level, so they sit at its visual
    /// end.
    hang: f32,
    pub hard_break: bool,
    /// Where the separators that end it start: the last offset a cursor
    /// on it takes.
    pub content_end: usize,
    /// Its segments in the paragraph's, from left to right.
    segments: Range<usize>,
}

/// The height of a line of `metrics`, its ascent, descent, and line gap, on
/// the grid ([`on_grid`]). O(1).
fn height([ascent, descent, line_gap]: [f32; 3]) -> f32 {
    on_grid(ascent + descent + line_gap)
}

impl Row {
    /// The empty line at `at` of `metrics`, its top at `top` and its start
    /// `indent` pixels in, after `segments` segments.
    pub fn empty((at, segments): (usize, usize), metrics: [f32; 3], top: f64, indent: f32) -> Row {
        Row {
            range: at..at,
            top,
            metrics,
            width: 0.0,
            indent,
            content: indent.max(0.0),
            hang: 0.0,
            hard_break: true,
            content_end: at,
            segments: segments..segments,
        }
    }

    /// Its bottom from its paragraph's top. O(1).
    pub fn bottom(&self) -> f64 {
        self.top + f64::from(height(self.metrics))
    }

    /// The left edge of a line of level `level` aligned in `width` pixels, less
    /// its indent on their start side, by `align` (CSS `text-align`): its
    /// content, without the white space that hangs at its visual end, lies at
    /// the left or right edge or in the centre, start and end following its
    /// paragraph's direction; a justified line, and a `Justify` line that is
    /// not, align to the start, as does content wider than `width`. O(1).
    fn align(&self, align: Align, width: f32, level: u8) -> f32 {
        let rtl = level % 2 == 1;
        let width = width - self.indent;
        let content = self.width - self.hang;
        // The content's left edge from the line's.
        let left = if rtl { self.hang } else { 0.0 };
        let (to_left, to_right) = (-left, width - content - left);
        let start = if rtl { to_right } else { to_left };
        let x = match align {
            _ if content > width => start,
            Align::Start | Align::Justify => start,
            Align::End if rtl => to_left,
            Align::End => to_right,
            Align::Left => to_left,
            Align::Right => to_right,
            Align::Center => (width - content) / 2.0 - left,
        };
        if rtl { x } else { x + self.indent }
    }
}

/// A line of the layout.
#[derive(Clone, Debug)]
pub struct Line<'a> {
    /// Its characters, as byte offsets in the text.
    pub range: Range<usize>,
    /// The embedding level of its bidi paragraph: odd for right to left.
    pub level: u8,
    /// Its top in pixels, with half its line gap above `ascent`. The next
    /// line's is its bottom, but in a [`WritingMode::VerticalLr`] layout the
    /// line before it is below it.
    pub top: f32,
    /// Its baseline: `top` plus half the line gap plus `ascent`, where the
    /// glyph origins of its paragraph's dominant run sit in horizontal text.
    pub baseline: f32,
    /// The largest ascent, descent, and line gap of its faces, in pixels,
    /// each ascent and descent from `baseline`, moved by its item's
    /// baseline shift. One is negative where the whole line lies on the other
    /// side of `baseline`. A box that reaches past them and half the line gap
    /// adds the rest to them. A set [`ParagraphStyle::line_height`] is
    /// shared out between the ascent and the descent instead, with no gap.
    ///
    /// [`ParagraphStyle::line_height`]: super::ParagraphStyle::line_height
    pub ascent: f32,
    pub descent: f32,
    pub line_gap: f32,
    /// Its paragraph's baseline table: the baselines of its dominant run's
    /// face, each a height in pixels above `baseline`, by which its runs
    /// align.
    pub baselines: Baselines,
    /// The left edge of its glyphs in pixels, and their advance width,
    /// with the white space that hangs at its end.
    pub x: f32,
    pub width: f32,
    /// A mandatory break or the end of its paragraph ends it.
    pub hard_break: bool,
    /// Its paragraph, where that starts in the text, its row there, and its
    /// top, exact.
    paragraph: &'a Paragraph,
    start: usize,
    exact_top: f64,
    pub(super) row: &'a Row,
}

impl<'a> Line<'a> {
    /// The line `row` of `paragraph`, which starts at byte offset `start` of
    /// the text and `above` pixels down in `layout`. O(1), plus
    /// [`Paragraph::after`] for an empty line.
    pub(super) fn new(
        layout: &ParagraphLayout,
        paragraph: &'a Paragraph,
        (start, above): (usize, f64),
        row: &'a Row,
    ) -> Line<'a> {
        let [ascent, descent, line_gap] = row.metrics;
        let top = match layout.writing_mode {
            WritingMode::VerticalLr => layout.paragraphs.sum().height - (above + row.bottom()),
            _ => above + row.top,
        };
        Line {
            range: start + row.range.start..start + row.range.end,
            level: paragraph.source.level,
            top: top as f32,
            baseline: (top + f64::from(line_gap) / 2.0 + f64::from(ascent)) as f32,
            ascent,
            descent,
            line_gap,
            baselines: if row.range.is_empty() {
                paragraph.after().baselines
            } else {
                paragraph.frame.baselines
            },
            x: row.align(layout.align, layout.width(), paragraph.source.level),
            width: row.width,
            hard_break: row.hard_break,
            paragraph,
            start,
            exact_top: top,
            row,
        }
    }

    /// Its bottom in pixels: the very `top` of the line below it, which the
    /// rounded sum of `top` and [`Line::height`] can miss. O(1).
    pub fn bottom(&self) -> f32 {
        (self.exact_top + f64::from(self.height())) as f32
    }

    /// Its height: ascent, descent, and line gap, rounded to 1/65.536 px.
    pub fn height(&self) -> f32 {
        height(self.row.metrics)
    }

    /// The width it needs: its indent and that of its content, without the
    /// white space that hangs at its end, or of the room its break was found in
    /// where a piece shaped again there is narrower; for a justified line, the
    /// width it fills. In every width from the largest of its lines' to the one
    /// it was broken in, a layout that overflows neither keeps its lines, laid
    /// out again or re-broken, unless measuring them runs out of work
    /// (`docs/design.md`, Paragraph layout, step 3).
    pub fn content_width(&self) -> f32 {
        self.row.content
    }

    /// Its glyph runs, from left to right: each of its segments that draws a
    /// glyph or is a tab. O(1) each.
    pub fn runs(&self) -> impl Iterator<Item = GlyphRun<'a>> + use<'a> {
        let (paragraph, start, baseline) = (self.paragraph, self.start, self.baseline);
        self.placed().filter_map(move |placed| {
            let item = placed.item();
            let face = item.face.as_ref()?;
            // A face's shaping has glyphs for every cluster or, drawing
            // nothing it covers, for none, and a tab and a box have none.
            // Separators end a line and draw nothing; a part of them alone has
            // no run.
            let first = placed.cluster(placed.clusters().start).kind;
            let draws = !item.glyphs().is_empty() || first == Kind::Tab;
            (draws && first != Kind::Break).then(|| GlyphRun {
                face,
                size: pixels(&paragraph.source.spans[item.span].styled.style),
                presentation: item.presentation,
                script: item.script,
                style: &paragraph.source.spans[placed.segment.span].styled.style,
                level: placed.segment.level,
                turned: item.orientation == Orientation::Turned,
                placed,
                baseline,
                start,
            })
        })
    }

    /// Its boxes, from left to right. O(1) for each of its segments.
    pub fn boxes(&self) -> impl Iterator<Item = PlacedBox<'a>> + use<'a> {
        let (paragraph, start, baseline) = (self.paragraph, self.start, self.baseline);
        self.placed().filter_map(move |placed| {
            let (item, first) = (placed.item(), placed.clusters().start);
            // An ellipsis may stand for a box, and draws none.
            if placed.cluster(first).kind == Kind::Ellipsis {
                return None;
            }
            Some(PlacedBox {
                x: placed.glyphs_left(first) as f32,
                y: baseline - paragraph.frame.under_box(item.orientation),
                size: paragraph.source.inline_box(item)?,
                cluster: start + item.range.start,
                style: &paragraph.source.spans[placed.segment.span].styled.style,
            })
        })
    }

    /// Its segments, placed, from left to right. O(1) each.
    pub(super) fn placed(&self) -> impl Iterator<Item = Placed<'a>> + use<'a> {
        let (paragraph, x) = (self.paragraph, f64::from(self.x));
        let segments = paragraph.segments[self.row.segments.clone()].iter();
        segments.map(move |segment| Placed {
            shapes: segment.piece.shapes(&paragraph.shapes, &paragraph.cut),
            segment,
            left: x + segment.x,
        })
    }

    /// The byte offset in the text of `at` in its paragraph.
    pub(super) fn offset(&self, at: usize) -> usize {
        self.start + at
    }

    /// Its clusters, placed, from left to right. O(clusters).
    pub(super) fn clusters(&self) -> impl Iterator<Item = Visual> + use<'a> {
        let start = self.start;
        self.placed().flat_map(move |placed| {
            placed.visual().map(move |k| {
                let cluster = placed.cluster(k);
                let (left, right) = placed.edges(k);
                Visual {
                    range: start + cluster.range().start..start + cluster.range().end,
                    kind: cluster.kind,
                    left,
                    right,
                    rtl: placed.rtl(),
                }
            })
        })
    }
}

/// A cluster of a line in the layout: its characters, as byte offsets in
/// the text, and its edges in pixels, its justification space with it.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Visual {
    pub range: Range<usize>,
    pub kind: Kind,
    pub left: f32,
    pub right: f32,
    pub rtl: bool,
}

impl PartialEq for Line<'_> {
    /// The same characters, level, and place, and the same clusters, glyph
    /// runs, and boxes at the same places. O(clusters + glyphs).
    fn eq(&self, other: &Line) -> bool {
        let line = |line: &Line| {
            let edges = [line.top, line.baseline, line.x, line.width];
            let row = (line.row.metrics, line.row.content, line.row.hang);
            let ends = (line.hard_break, line.offset(line.row.content_end));
            (line.range.clone(), line.level, edges, row, ends)
        };
        line(self) == line(other)
            && self.baselines == other.baselines
            && self.clusters().eq(other.clusters())
            && self.runs().eq(other.runs())
            && self.boxes().eq(other.boxes())
    }
}

/// The least `f32` that is not below `x`. O(1).
fn round_up(x: f64) -> f32 {
    let nearest = x as f32;
    if f64::from(nearest) < x {
        nearest.next_up()
    } else {
        nearest
    }
}

/// What placing a line reads besides the line.
pub(super) struct Context<'a> {
    pub paragraph: &'a Paragraph,
    /// The pieces the paragraph's lines shape again.
    pub cut: &'a Shapes,
    /// The width to justify the line to, if any.
    pub justify: Option<f32>,
}

impl<'a> Context<'a> {
    /// The shaping that has `piece`. O(1).
    fn shapes(&self, piece: &Piece) -> &'a Shapes {
        piece.shapes(&self.paragraph.shapes, self.cut)
    }

    /// `segment`, one of the line's, placed at 0. O(1).
    fn placed<'s>(&'s self, segment: &'s Segment) -> Placed<'s> {
        Placed {
            shapes: self.shapes(&segment.piece),
            segment,
            left: 0.0,
        }
    }

    /// Where the clusters start that take the paragraph's level in a line of
    /// `pieces` that ends at byte offset `end`: all of them where it has no
    /// other, else those that end the line and hold only characters L1 resets
    /// there, or are an ellipsis. It passes over what else hangs among them, as
    /// a direction mark, so all white space that hangs lies at the line's end.
    /// O(1), or their bytes where it has others.
    fn reset(&self, pieces: &[Piece], end: usize) -> usize {
        let Paragraph { source, levels, .. } = self.paragraph;
        if *levels == [(source.text.len(), source.level)] {
            return 0;
        }
        let clusters = |piece: &Piece| self.shapes(piece).clusters[piece.clusters.clone()].iter();
        let from_end = pieces.iter().rev().flat_map(|piece| clusters(piece).rev());
        let resets = |cluster: &&Cluster| {
            let resets = |c| bidi::resets_at_line_end(Place::of(c).class().bidi());
            cluster.kind == Kind::Ellipsis || source.text[cluster.range()].chars().all(resets)
        };
        let ending = from_end.take_while(|cluster| cluster.kind.hangs() || resets(cluster));
        let first = ending.filter(resets).last();
        first.map_or(end, |cluster| cluster.range().start)
    }

    /// Cuts `piece` into segments of one style span and level, pushed to
    /// `segments` in logical order at 0: those of their clusters' first
    /// characters, but the paragraph's level from byte offset `reset` on, and
    /// for an ellipsis the span it is shaped in. O(s × (log spans + log r +
    /// log c)) for s segments, r runs of one level, and c clusters.
    fn segment(&self, piece: &Piece, reset: usize, segments: &mut Vec<Segment>) {
        let Paragraph { source, levels, .. } = self.paragraph;
        let shapes = self.shapes(piece);
        let clusters = &shapes.clusters[..piece.clusters.end];
        let mut k = piece.clusters.start;
        while k < clusters.len() {
            let at = clusters[k].range().start;
            // The level and span of its first character, up to where either
            // changes.
            let (mut until, mut level) = (usize::MAX, source.level);
            if at < reset {
                let (end, own) = levels[levels.partition_point(|&(end, _)| end <= at)];
                if own != level || end < reset {
                    (until, level) = (end.min(reset), own);
                }
            }
            let mut span = shapes.items[piece.item].span;
            if clusters[k].kind != Kind::Ellipsis {
                span = source.spans.partition_point(|span| span.end <= at);
                until = until.min(source.spans[span].end);
            }
            let within = |cluster: &Cluster| cluster.range().start < until;
            let mut end = clusters.len();
            if !within(&clusters[end - 1]) {
                end = k + clusters[k..].partition_point(within);
            }
            // A ligature stays with its first character.
            while end < clusters.len() && clusters[end].inner {
                end += 1;
            }
            segments.push(Segment {
                piece: Piece {
                    clusters: k..end,
                    ..*piece
                },
                level,
                span,
                x: 0.0,
                justify: Justify::default(),
                ends: [false; 2],
                loose: false,
                trim: [None; 2],
            });
            k = end;
        }
    }

    /// Where the last content cluster starts of the line `segments`, in logical
    /// order, as a byte offset; the advance of the white space and
    /// separators that hang after it; and where the separators start, the
    /// line's end being byte offset `end`. O(h) for the h clusters that hang.
    fn content(&self, segments: &[Segment], end: usize) -> (Option<usize>, f64, usize) {
        let (mut hang, mut content_end, mut breaks) = (0.0, end, true);
        for segment in segments.iter().rev() {
            let shapes = self.shapes(&segment.piece);
            for k in segment.piece.clusters.clone().rev() {
                let cluster = &shapes.clusters[k];
                if !cluster.kind.hangs() {
                    return (Some(cluster.range().start), hang, content_end);
                }
                hang += shapes.advance(k..k + 1);
                breaks &= cluster.kind == Kind::Break;
                if breaks {
                    content_end = cluster.range().start;
                }
            }
        }
        (None, hang, content_end)
    }

    /// Drops the letter spacing at both ends of the line `segments`, in visual
    /// order: before what shows first along its paragraph's direction, and after
    /// what shows last there up to `last`, where its last content cluster starts
    /// ([`Context::content`]), and before an ellipsis, whose own space stands
    /// between them. O(s + h) for s segments and h clusters at its ends that hang
    /// or are hidden.
    fn trim(&self, segments: &mut [Segment], last: Option<usize>) {
        let level = self.paragraph.source.level;
        // Whether a segment runs against its paragraph's direction.
        let turned = |segment: &Segment| segment.level % 2 != level % 2;
        let count = segments.len();
        let along = (0..count).flat_map(|at| {
            let s = if level % 2 == 1 { count - 1 - at } else { at };
            let (Range { start, end }, turned) =
                (segments[s].piece.clusters.clone(), turned(&segments[s]));
            (start..end).map(move |k| (s, if turned { start + end - 1 - k } else { k }))
        });
        let cluster = |(s, k): (usize, usize)| &self.shapes(&segments[s].piece).clusters[k];
        let first = along.clone().find(|&at| cluster(at).kind != Kind::Hidden);
        let last = along.rev().find(|&at| {
            let cluster = cluster(at);
            Some(cluster.range().start) <= last
                && !matches!(cluster.kind, Kind::Hidden | Kind::Ellipsis)
        });
        for (side, found) in [first, last].into_iter().enumerate() {
            if let Some((s, k)) = found {
                let side = side ^ usize::from(turned(&segments[s]));
                segments[s].trim[side] = Some(k);
            }
        }
    }

    /// Shares `room` pixels equally by the opportunities of the line `segments`,
    /// in visual order, whose last content cluster starts at byte offset `last`,
    /// and places them anew: by those of its spaces and block scripts, or where it
    /// has none, by those of its clustered scripts ([`Context::open`]). The
    /// segments' advance then, or None where there is no opportunity. O(s + h) for
    /// s segments and h clusters at their ends that hang or are hidden.
    fn fill(&self, segments: &mut [Segment], last: usize, room: f64) -> Option<f64> {
        let levels = &[false, true][..=usize::from(self.paragraph.shapes.loosens())];
        let mut counts = levels.iter().map(|&loose| self.open(segments, last, loose));
        let count = counts.find(|&count| count > 0)?;
        let mut x = 0.0f64;
        for segment in segments {
            segment.justify.each = room / count as f64;
            segment.x = x;
            let clusters = segment.piece.clusters.clone();
            x += self.placed(segment).advance(clusters);
        }
        Some(x)
    }

    /// Opens the opportunities of the line `segments`, in visual order, and counts
    /// them: those among what it shows up to its last content cluster, which starts
    /// at byte offset `last`, and past the last tab, so that what follows the tab
    /// stays at its stop (CSS Text 3, 6.1). They lie between two clusters of a
    /// segment, and between two segments that show side by side. There too a word
    /// separator has one after it, so on its right only where it runs left to right,
    /// and a block-script character has one on either side, or where the line has
    /// none of these (`loose`), a character of a clustered script. The space lies in
    /// the segment that ends there, as it does where one is cut in two, or in the
    /// left one where both do or neither does. O(s + h) for s segments and h clusters
    /// at their ends that hang or are hidden.
    fn open(&self, segments: &mut [Segment], last: usize, loose: bool) -> usize {
        let first = |segment: &Segment| {
            let cluster = &self.shapes(&segment.piece).clusters[segment.piece.clusters.start];
            (cluster.range().start, cluster.kind)
        };
        let tabs = segments.iter().map(first);
        let tabs = tabs.filter(|&(start, kind)| kind == Kind::Tab && start < last);
        let from = tabs.map(|(start, _)| start + 1).max().unwrap_or(0);
        let mut count = 0;
        // The right side of the segment before: the segment, whether it starts
        // there (0) or ends (1), and what its cluster there widens.
        let mut before: Option<(usize, usize, Widens)> = None;
        for s in 0..segments.len() {
            if first(&segments[s]).0 < from {
                continue;
            }
            let shapes = self.shapes(&segments[s].piece);
            let mut shown = segments[s].piece.clusters.clone().filter(|&k| {
                let cluster = &shapes.clusters[k];
                cluster.kind != Kind::Hidden && cluster.range().start <= last
            });
            let Some(start) = shown.next() else {
                continue;
            };
            let end = shown.next_back().unwrap_or(start);
            count += shapes.opportunities(start, end, loose);
            segments[s].justify.clusters = start..end;
            segments[s].loose = loose;
            let widens = [start, end].map(|k| shapes.clusters[k].widens);
            let rtl = usize::from(segments[s].level % 2);
            let [left, right] = [rtl, 1 - rtl].map(|side| (s, side, widens[side]));
            let Some(before) = before.replace(right) else {
                continue;
            };
            let sides = [before, left];
            let mut takes = sides.map(|(_, side, widens)| side == 1 && widens == Widens::After);
            if takes == [false; 2] {
                // The right one where it alone ends there.
                let ends = usize::from(before.1 < left.1);
                takes[ends] = match loose {
                    false => sides.iter().any(|side| side.2 == Widens::Around),
                    true => {
                        let clustered =
                            |&(_, _, w)| matches!(w, Widens::LooselyAfter | Widens::LooselyAround);
                        let continues = |&(_, side, w)| side == 0 && w == Widens::LooselyAfter;
                        sides.iter().any(clustered) && !sides.iter().any(continues)
                    }
                };
            }
            for ((s, side, _), takes) in sides.into_iter().zip(takes) {
                count += usize::from(takes);
                segments[s].ends[side] = takes;
            }
        }
        count
    }
}

/// The line `broken` of `pieces`, its top `top` pixels below its paragraph's:
/// its pieces cut into segments of one style span and level, at the levels
/// after L1 of their clusters' first characters, which the paragraph gives for
/// itself as one line, the clusters that end the line holding only characters
/// L1 resets there taking the paragraph's level; the segments reordered by L2,
/// which, a segment's level being uniform, reverses the clusters of each odd one
/// and keeps each cluster's glyphs in their shaped order, which is visual, so a
/// run shaped right to left reads right to left and marks stay with their bases
/// (L3); the letter spacing at its ends dropped; justified when the context asks;
/// its metrics the largest of its pieces' faces', moved by their items' baseline
/// shifts. O(p + h + s × (l + log spans + log r + log c)) for p pieces, h clusters
/// that hang at its end, s segments, the highest level l, r runs of one level, and
/// c clusters, plus the bytes of the clusters that end the line where the
/// paragraph's levels differ from its own.
pub(super) fn place(
    context: &Context,
    broken: Broken,
    pieces: &[Piece],
    top: f64,
    segments: &mut Vec<Segment>,
) -> Row {
    let metrics = |piece: &Piece| context.shapes(piece).items[piece.item].setting.metrics;
    let largest = |a: [f32; 3], b: [f32; 3]| [a[0].max(b[0]), a[1].max(b[1]), a[2].max(b[2])];
    let metrics = pieces.iter().map(metrics).reduce(largest);
    // The segments in logical order, pushed after the lines' before.
    let first_segment = segments.len();
    let reset = context.reset(pieces, broken.range.end);
    for piece in pieces {
        context.segment(piece, reset, segments);
    }
    let segments = &mut segments[first_segment..];
    let (last, hang, content_end) = context.content(segments, broken.range.end);
    // L2 at segment granularity.
    bidi::reorder(segments, |segment| segment.level);
    if context.paragraph.source.spaced {
        context.trim(segments, last);
    }
    let mut x = 0.0f64;
    for segment in &mut *segments {
        segment.x = x;
        let clusters = segment.piece.clusters.clone();
        x += context.placed(segment).own(clusters);
    }
    let indent = f64::from(broken.indent);
    let mut content = round_up(broken.room + indent).max(0.0);
    if let (Some(width), Some(last)) = (context.justify, last) {
        let room = f64::from(width) - indent - (x - hang);
        if room > 0.0
            && let Some(filled) = context.fill(segments, last, room)
        {
            (x, content) = (filled, width);
        }
    }
    // Without content all of it hangs, but for what its ends drop.
    let hang = last.map_or(x, |_| hang);
    Row {
        range: broken.range,
        top,
        metrics: metrics.unwrap_or_default(),
        width: x as f32,
        indent: broken.indent,
        // Its ends as reordered may drop less than those of its text.
        content: content.max((x - hang + indent) as f32),
        hang: hang as f32,
        hard_break: broken.hard,
        content_end,
        segments: first_segment..first_segment + segments.len(),
    }
}
