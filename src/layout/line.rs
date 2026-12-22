//! Lines (`docs/design.md`, Paragraph layout, step 4): a broken line's
//! pieces cut into segments of one piece and bidi level, the segments
//! reordered by level, justified, and aligned, its metrics from its faces
//! and their baseline shifts, and its glyph runs. A line keeps the
//! shaping its segments share, and places a segment by its left edge and
//! a cluster or glyph in it by the shaping's sums of advances, so placing
//! a line costs per segment and run, and positions of clusters and glyphs
//! are derived when read.

use std::ops::Range;
use std::sync::Arc;

use crate::face::FaceInstance;
use crate::tables::base::Baselines;
use crate::unicode::bidi;
use crate::unicode::props;

use super::breaking::{Broken, Piece};
use super::itemize::Presentation;
use super::shaped::{Cluster, Kind, Shaped, opens, pixels};
use super::{Align, StyleSpan};

/// A glyph placed in the paragraph.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Glyph {
    pub id: u16,
    /// Its origin in pixels from the paragraph's top left, y downward: on
    /// its line's baseline, moved by its item's baseline shift and the
    /// glyph's offset.
    pub x: f32,
    pub y: f32,
    /// Its advance in pixels.
    pub advance: f32,
    /// The byte offset in the text of the first character it draws.
    pub cluster: usize,
}

/// Glyphs of one face, size, presentation, style span, and bidi level, in
/// visual order from left to right: a shaped item's glyphs cut where the
/// span changes, so each run paints in its span's colour and decoration, but
/// not inside a ligature, which takes its first character's; or a tab,
/// without glyphs, over whose width its span's decoration runs. It holds the
/// shaping it draws from and its place, and gives its glyphs when read; two
/// runs are equal when they draw the same glyphs alike, over the same width.
#[derive(Clone, Debug)]
pub struct GlyphRun {
    pub face: FaceInstance,
    /// Pixels per em.
    pub size: f32,
    /// Emoji or text presentation (UTS #51), which chose the face.
    pub presentation: Presentation,
    /// The index of the style span whose characters it draws, a glyph
    /// whose cluster spans several taking its first character's.
    pub span: usize,
    /// The bidi level of its characters: odd for right to left.
    pub level: u8,
    /// The segment it lies in and its clusters there, logical.
    segment: Segment,
    clusters: Range<usize>,
    baseline: f32,
}

impl GlyphRun {
    /// Its left edge in pixels from the paragraph's left. O(1).
    pub fn x(&self) -> f32 {
        let leftmost = if self.segment.rtl() {
            self.clusters.end - 1
        } else {
            self.clusters.start
        };
        self.segment.place(leftmost).x
    }

    /// Its advance width in pixels, with its white space, even that which
    /// hangs at its line's end, and its justification. O(1).
    pub fn width(&self) -> f32 {
        self.segment.advance(self.clusters.clone()) as f32
    }

    /// Its glyphs from left to right, each placed in the paragraph, on
    /// its line's baseline moved up by its item's baseline shift; the
    /// separators that end a line draw none. O(clusters + glyphs).
    pub fn glyphs(&self) -> impl Iterator<Item = Glyph> + '_ {
        let shaped = &*self.segment.shaped;
        let glyphs = shaped.glyphs();
        let baseline = self.baseline - shaped.item.shift;
        let rtl = self.segment.rtl();
        // Where a ligature starts whose parts, right to left, come before
        // the first, which has its glyphs.
        let mut ligature = None;
        self.segment
            .placed(self.clusters.clone())
            .filter(|placed| placed.cluster.kind != Kind::Break)
            .flat_map(move |placed| {
                let cluster = placed.cluster;
                let first = cluster.glyphs.start;
                let left = match cluster.inner {
                    true if rtl => *ligature.get_or_insert(placed.glyphs_left),
                    _ => ligature.take().unwrap_or(placed.glyphs_left),
                };
                cluster.glyphs.clone().map(move |g| {
                    let glyph = &glyphs[g];
                    let scale = shaped.scale;
                    Glyph {
                        id: glyph.glyph,
                        x: left
                            + (shaped.glyph_x[g] - shaped.glyph_x[first]) as f32
                            + glyph.x_offset as f32 * scale,
                        y: baseline - glyph.y_offset as f32 * scale,
                        advance: glyph.x_advance as f32 * scale,
                        cluster: cluster.range.start,
                    }
                })
            })
    }

    /// How many glyphs it draws. O(clusters).
    pub fn len(&self) -> usize {
        let clusters = &self.segment.shaped.clusters[self.clusters.clone()];
        clusters
            .iter()
            .filter(|c| c.kind != Kind::Break)
            .map(|c| c.glyphs.len())
            .sum()
    }

    /// Whether it draws no glyph. O(clusters).
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl PartialEq for GlyphRun {
    /// The same face, size, presentation, span, and level, the same place,
    /// and the same glyphs at the same places. O(clusters + glyphs).
    fn eq(&self, other: &GlyphRun) -> bool {
        self.face == other.face
            && self.size == other.size
            && self.presentation == other.presentation
            && self.span == other.span
            && self.level == other.level
            && (self.x(), self.width()) == (other.x(), other.width())
            && self.glyphs().eq(other.glyphs())
    }
}

/// The justification of a piece's segments: the space after each
/// opportunity; the cluster from which the piece's clusters take none
/// (the line's last content cluster and the hanging ones after it); and
/// the piece's last cluster, whose opportunity depends on the next
/// piece's first, with whether it has one.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Justify {
    pub each: f64,
    pub end: usize,
    pub tail: usize,
    pub opens: bool,
}

/// A run of a line's clusters of one piece and bidi level: a range of a
/// shaping's clusters, placed by its left edge.
#[derive(Clone, Debug)]
pub(super) struct Segment {
    pub shaped: Arc<Shaped>,
    /// Its clusters in the shaping, logical.
    pub clusters: Range<usize>,
    pub level: u8,
    /// Its left edge, and its advance with its justification space.
    pub x: f32,
    pub width: f32,
    pub justify: Justify,
}

/// A cluster of a segment, placed: its left edge, its advance with its
/// justification space, and the left edge of its glyphs, after that
/// space right to left.
#[derive(Clone, Copy, Debug)]
pub(super) struct Placed<'a> {
    pub cluster: &'a Cluster,
    pub x: f32,
    pub width: f32,
    pub glyphs_left: f32,
}

impl PartialEq for Segment {
    /// The same level and place, and the same clusters at the same
    /// places. O(clusters).
    fn eq(&self, other: &Segment) -> bool {
        let same = |a: Placed, b: Placed| {
            a.cluster.range == b.cluster.range
                && a.cluster.kind == b.cluster.kind
                && (a.x, a.width, a.glyphs_left) == (b.x, b.width, b.glyphs_left)
        };
        self.level == other.level
            && (self.x, self.width) == (other.x, other.width)
            && self.clusters.len() == other.clusters.len()
            && self
                .placed(self.clusters.clone())
                .zip(other.placed(other.clusters.clone()))
                .all(|(a, b)| same(a, b))
    }
}

impl Segment {
    pub fn rtl(&self) -> bool {
        self.level % 2 == 1
    }

    /// The justification opportunities of its clusters `range`: those
    /// before the piece's last cluster that open onto the next cluster of
    /// the shaping, then the last's, before the justification's end.
    /// O(1).
    fn opportunities(&self, range: Range<usize>) -> usize {
        let end = range.end.min(self.justify.end);
        if range.start >= end {
            return 0;
        }
        let tail = self.justify.tail;
        let opportunities = &self.shaped.opportunities;
        let inner = opportunities[end.min(tail)] - opportunities[range.start];
        inner + usize::from(end > tail && self.justify.opens)
    }

    /// The justification space after cluster `k`. O(1).
    fn extra(&self, k: usize) -> f32 {
        (self.justify.each * self.opportunities(k..k + 1) as f64) as f32
    }

    /// The advance of its clusters `range`, with their justification space.
    /// O(1).
    fn advance(&self, range: Range<usize>) -> f64 {
        let x = &self.shaped.cluster_x;
        let space = self.justify.each * self.opportunities(range.clone()) as f64;
        x[range.end] - x[range.start] + space
    }

    /// Cluster `k` placed. O(1).
    pub fn place(&self, k: usize) -> Placed<'_> {
        let left = if self.rtl() {
            k + 1..self.clusters.end
        } else {
            self.clusters.start..k
        };
        let x = self.x + self.advance(left) as f32;
        let cluster = &self.shaped.clusters[k];
        let extra = self.extra(k);
        Placed {
            cluster,
            x,
            width: cluster.advance + extra,
            glyphs_left: if self.rtl() { x + extra } else { x },
        }
    }

    /// Its clusters `range` placed, from left to right. O(range).
    pub fn placed(&self, range: Range<usize>) -> impl Iterator<Item = Placed<'_>> + '_ {
        let rtl = self.rtl();
        let count = range.len();
        (0..count).map(move |i| {
            let k = if rtl {
                range.end - 1 - i
            } else {
                range.start + i
            };
            self.place(k)
        })
    }
}

/// A line of the paragraph.
#[derive(Clone, Debug, PartialEq)]
pub struct Line {
    /// Its characters, as byte offsets in the text.
    pub range: Range<usize>,
    /// The embedding level of its bidi paragraph: odd for right to left.
    pub level: u8,
    /// Its top in pixels, with half its line gap above `ascent`.
    pub top: f32,
    /// Its baseline: `top` plus half the line gap plus `ascent`, where the
    /// glyph origins of its paragraph's dominant run sit.
    pub baseline: f32,
    /// The largest ascent, descent, and line gap of its faces, in pixels,
    /// each ascent and descent from `baseline`, moved by its item's
    /// baseline shift.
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
    /// Its glyph runs in the layout's, from left to right
    /// ([`ParagraphLayout::runs`](super::ParagraphLayout::runs)).
    pub(super) runs: Range<usize>,
    /// [`Line::content_width`].
    content: f32,
    /// The advance of the white space and separators that hang at its
    /// end: those of the classes L1 resets to the paragraph's level, and
    /// U+202F where its item is at that level, so they sit at its visual
    /// end.
    hang: f32,
    /// Where the separators that end it start: the last offset a cursor
    /// on it takes.
    pub(super) content_end: usize,
    /// Its segments in the layout's, from left to right.
    pub(super) segments: Range<usize>,
}

/// A cluster of a line, placed, with its bidi level after L1.
#[derive(Clone, Copy, Debug)]
pub(super) struct VisualCluster<'a> {
    pub placed: Placed<'a>,
    pub level: u8,
}

impl VisualCluster<'_> {
    pub fn rtl(&self) -> bool {
        self.level % 2 == 1
    }

    pub fn range(&self) -> Range<usize> {
        self.placed.cluster.range.clone()
    }
}

impl Line {
    /// Its height: ascent, descent, and line gap.
    pub fn height(&self) -> f32 {
        self.ascent + self.descent + self.line_gap
    }

    /// The width it needs: that of its content, without the white space
    /// that hangs at its end, or of the room its break was found in where a
    /// piece shaped again there is narrower; for a justified line, the width
    /// it fills. In every width from the largest of its lines' to the one it
    /// was broken in, a layout that overflows neither keeps its lines, laid
    /// out again or re-broken, unless measuring them runs out of work
    /// (`docs/design.md`, Paragraph layout, step 3).
    pub fn content_width(&self) -> f32 {
        self.content
    }

    /// Its clusters from left to right, placed, given its `segments`.
    /// O(clusters).
    pub(super) fn clusters<'a>(
        &self,
        segments: &'a [Segment],
    ) -> impl Iterator<Item = VisualCluster<'a>> + 'a {
        segments.iter().flat_map(|segment| {
            segment
                .placed(segment.clusters.clone())
                .map(move |placed| VisualCluster {
                    placed,
                    level: segment.level,
                })
        })
    }

    /// Moves the line, with its `segments` and `runs`, `dx` pixels to the
    /// right. O(segments + runs).
    fn shift(&mut self, dx: f32, segments: &mut [Segment], runs: &mut [GlyphRun]) {
        self.x += dx;
        for segment in segments {
            segment.x += dx;
        }
        for run in runs {
            run.segment.x += dx;
        }
    }

    /// Aligns the line in `width` pixels by `align` (CSS `text-align`):
    /// its content, without the white space that hangs at its visual end,
    /// moves to the left or right edge or the centre, start and end
    /// following its paragraph's direction; a justified line, and a
    /// `Justify` line that is not, align to the start, as does content
    /// wider than `width`; its `segments` and `runs` move with it.
    /// O(segments + runs).
    pub(super) fn align(
        &mut self,
        align: Align,
        width: f32,
        segments: &mut [Segment],
        runs: &mut [GlyphRun],
    ) {
        let rtl = self.level % 2 == 1;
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
        if x != self.x {
            self.shift(x - self.x, segments, runs);
        }
    }
}

impl super::ParagraphLayout {
    /// The clusters of `line`, one of the layout's, from left to right,
    /// placed. O(clusters).
    pub(super) fn clusters<'a>(
        &'a self,
        line: &Line,
    ) -> impl Iterator<Item = VisualCluster<'a>> + 'a {
        line.clusters(&self.segments[line.segments.clone()])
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

/// The ascent, descent, and line gap of `face` at `scale` pixels per
/// font unit. O(1).
pub(super) fn metrics(face: &FaceInstance, scale: f32) -> [f32; 3] {
    let m = face.metrics();
    [m.ascender * scale, -m.descender * scale, m.line_gap * scale]
}

/// What placing a line reads besides the line.
pub(super) struct Context<'a> {
    pub text: &'a str,
    /// The level of each byte of the paragraph, which starts at byte
    /// offset `start` of the text, after L1 for it as one line; empty when
    /// it is uniform.
    pub levels: &'a [u8],
    pub start: usize,
    pub spans: &'a [StyleSpan],
    /// The embedding level of the bidi paragraph.
    pub level: u8,
    /// Whether all the paragraph's characters sit at its level, so L1 and
    /// L2 leave every line's levels at it.
    pub uniform: bool,
    /// The metrics of a line without glyphs.
    pub empty: [f32; 3],
    /// The paragraph's baseline table.
    pub baselines: Baselines,
    /// The width a line that a soft break ends justifies to, if any.
    pub justify: Option<f32>,
}

/// The line `broken` of `pieces` placed with its top at `top`: its pieces
/// cut, when the context's paragraph is not uniform, into segments of one
/// level, at the levels after L1 of their clusters' first characters, which
/// the context gives for the paragraph as one line, the clusters that end
/// the line holding only characters L1 resets there taking the paragraph's
/// level; the segments reordered by L2, which, a segment's level being
/// uniform, reverses the clusters of each odd one and keeps each cluster's
/// glyphs in their shaped order, which is visual, so a run shaped right to
/// left reads right to left and marks stay with their bases (L3); justified
/// when the context asks and a soft break ends it, the space shared equally
/// by the opportunities between its content clusters past the last tab among
/// them and put after each opportunity's cluster on its logical end's side;
/// its metrics the largest of its pieces' faces', moved by their items'
/// baseline shifts; a glyph run for each part of a segment in one span (that
/// of a cluster's first character, or for the ellipsis the span it is shaped
/// in) that draws a glyph or is a tab. O(pieces + h + segments + runs × (log
/// spans + log clusters)) for the h clusters that hang at its end, plus the
/// line's clusters and the bytes of those that end it for a line of a
/// paragraph that is not uniform.
pub(super) fn place(
    context: &Context,
    broken: Broken,
    pieces: &[Piece],
    top: f32,
    (all_segments, all_runs): (&mut Vec<Segment>, &mut Vec<GlyphRun>),
) -> Line {
    let [ascent, descent, line_gap] = if pieces.is_empty() {
        context.empty
    } else {
        pieces.iter().fold([0.0f32; 3], |max, piece| {
            let m = piece.shaped.metrics;
            [max[0].max(m[0]), max[1].max(m[1]), max[2].max(m[2])]
        })
    };
    let baseline = top + line_gap / 2.0 + ascent;

    // The white space and separators that hang at the end, the last
    // content cluster before them, and where the separators start.
    let (mut hang, mut content_end, mut breaks) = (0.0f64, broken.range.end, true);
    let mut last = None;
    'back: for (p, piece) in pieces.iter().enumerate().rev() {
        for k in piece.clusters.clone().rev() {
            let cluster = &piece.shaped.clusters[k];
            if !cluster.kind.hangs() {
                last = Some((p, k));
                break 'back;
            }
            hang += f64::from(cluster.advance);
            breaks &= cluster.kind == Kind::Break;
            if breaks {
                content_end = cluster.range.start;
            }
        }
    }

    // No space goes before the last tab among the content, so that what
    // follows it stays at its stop (CSS Text 3, 6.1).
    let tab = context
        .justify
        .and(last)
        .and_then(|(q, _)| pieces[..q].iter().rposition(Piece::is_tab));

    // A piece's justification: the cluster its clusters take none from,
    // and whether its last cluster opens onto the next piece's first.
    let justify = |p: usize| {
        if context.justify.is_none() {
            return Justify::default();
        }
        let piece = &pieces[p];
        let end = match last {
            _ if tab.is_some_and(|tab| p <= tab) => piece.clusters.start,
            Some((q, _)) if p < q => piece.clusters.end,
            Some((q, k)) if p == q => k,
            _ => piece.clusters.start,
        };
        let next = pieces.get(p + 1).and_then(|next| next.clusters().first());
        let tail = piece.clusters().last();
        Justify {
            each: 0.0,
            end,
            tail: piece.clusters.end.saturating_sub(1),
            opens: matches!((tail, next), (Some(a), Some(b)) if opens(a, b)),
        }
    };

    // The segments in logical order: the pieces of a uniform paragraph's
    // line, else the runs of one level of each piece; pushed after the
    // lines' before.
    let first_segment = all_segments.len();
    let segments = all_segments;
    if context.uniform {
        for (p, piece) in pieces.iter().enumerate() {
            segments.push(Segment {
                shaped: piece.shaped.clone(),
                clusters: piece.clusters.clone(),
                level: context.level,
                x: 0.0,
                width: 0.0,
                justify: justify(p),
            });
        }
    } else {
        // L1 resets the clusters that end the line and hold only characters
        // it resets there to the paragraph's level, which an ellipsis takes
        // too; the others take their first character's level.
        let mut kept: usize = pieces.iter().map(|piece| piece.clusters.len()).sum();
        'tail: for piece in pieces.iter().rev() {
            for k in piece.clusters.clone().rev() {
                let cluster = &piece.shaped.clusters[k];
                let mut chars = context.text[cluster.range.clone()].chars();
                let resets = cluster.kind == Kind::Ellipsis
                    || chars.all(|c| bidi::resets_at_line_end(props::get(c).bidi_class));
                if !resets {
                    break 'tail;
                }
                kept -= 1;
            }
        }
        let mut index = 0;
        for (p, piece) in pieces.iter().enumerate() {
            let justify = justify(p);
            for k in piece.clusters.clone() {
                let start = piece.shaped.clusters[k].range.start;
                let level = match context.levels.get(start.wrapping_sub(context.start)) {
                    Some(&level) if index < kept => level,
                    _ => context.level,
                };
                index += 1;
                match segments[first_segment..].last_mut() {
                    // A ligature stays at its first character's level.
                    Some(segment)
                        if Arc::ptr_eq(&segment.shaped, &piece.shaped)
                            && segment.clusters.end == k
                            && (segment.level == level || piece.shaped.clusters[k].inner) =>
                    {
                        segment.clusters.end = k + 1;
                    }
                    _ => segments.push(Segment {
                        shaped: piece.shaped.clone(),
                        clusters: k..k + 1,
                        level,
                        x: 0.0,
                        width: 0.0,
                        justify,
                    }),
                }
            }
        }
    }

    // Justification shares the room equally among the opportunities.
    let mut needed = round_up(broken.room);
    if let Some(width) = context.justify.filter(|_| !broken.hard) {
        let content = pieces.iter().map(Piece::advance).sum::<f64>() - hang;
        let each_segment = segments[first_segment..].iter();
        let count: usize = each_segment
            .map(|s| s.opportunities(s.clusters.clone()))
            .sum();
        let room = f64::from(width) - content;
        if count > 0 && room > 0.0 {
            for segment in &mut segments[first_segment..] {
                segment.justify.each = room / count as f64;
            }
            needed = width;
        }
    }

    // L2 at segment granularity.
    bidi::reorder(&mut segments[first_segment..], |segment| segment.level);
    let mut x = 0.0f64;
    let first_run = all_runs.len();
    for segment in &mut segments[first_segment..] {
        let width = segment.advance(segment.clusters.clone());
        segment.x = x as f32;
        segment.width = width as f32;
        x += width;
        runs_of(context, segment, baseline, all_runs);
    }
    Line {
        range: broken.range,
        level: context.level,
        top,
        baseline,
        ascent,
        descent,
        line_gap,
        baselines: context.baselines,
        x: 0.0,
        width: x as f32,
        hard_break: broken.hard,
        runs: first_run..all_runs.len(),
        content: needed,
        hang: hang as f32,
        content_end,
        segments: first_segment..segments.len(),
    }
}

/// Pushes `segment`'s glyph runs to `runs`, from left to right: one for
/// each part of it in one span that draws a glyph or is a tab, the ellipsis
/// in the span it is shaped in. O(parts × (log spans + log clusters)).
fn runs_of(context: &Context, segment: &Segment, baseline: f32, runs: &mut Vec<GlyphRun>) {
    let shaped = &*segment.shaped;
    let item = &shaped.item;
    let Some(face) = &item.face else {
        return;
    };
    let clusters = &shaped.clusters;
    // A face's shaping has glyphs for every cluster or, drawing nothing it
    // covers, for none, and a tab has none.
    if shaped.glyphs().is_empty() && !shaped.is_tab() {
        return;
    }
    let spans = context.spans;
    let first = runs.len();
    let mut push = |range: Range<usize>, span: usize| {
        // Separators end a line and draw nothing; a part of them alone
        // has no run.
        if clusters[range.start].kind == Kind::Break {
            return;
        }
        runs.push(GlyphRun {
            face: face.clone(),
            size: pixels(&context.spans[item.span].style),
            presentation: item.presentation,
            span,
            level: segment.level,
            segment: segment.clone(),
            clusters: range,
            baseline,
        });
    };
    if clusters[segment.clusters.start].kind == Kind::Ellipsis {
        push(segment.clusters.clone(), item.span);
    } else {
        let mut at = segment.clusters.start;
        while at < segment.clusters.end {
            let start = clusters[at].range.start;
            let span = spans.partition_point(|span| span.range.end <= start);
            let until = spans[span].range.end;
            let rest = &clusters[at..segment.clusters.end];
            let mut end = match rest.last() {
                Some(last) if last.range.start < until => segment.clusters.end,
                _ => at + rest.partition_point(|c| c.range.start < until).max(1),
            };
            while end < segment.clusters.end && clusters[end].inner {
                end += 1;
            }
            push(at..end, span);
            at = end;
        }
    }
    // Right to left, the parts read from the last.
    if segment.rtl() {
        runs[first..].reverse();
    }
}
