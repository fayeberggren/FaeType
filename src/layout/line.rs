//! Lines (`docs/design.md`, Paragraph layout, step 4): a broken line's
//! clusters reordered by bidi level, justified, and aligned, its metrics
//! from its faces, and its glyph runs.

use std::ops::Range;

use crate::face::FaceInstance;
use crate::unicode::bidi;

use super::breaking::Broken;
use super::hit;
use super::itemize::Presentation;
use super::shaped::{Cluster, Item, Kind, pixels};
use super::{Align, StyleSpan};

/// A glyph placed in the paragraph.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Glyph {
    pub id: u16,
    /// Its origin in pixels from the paragraph's top left, y downward: on
    /// its line's baseline, moved by the glyph's offset.
    pub x: f32,
    pub y: f32,
    /// Its advance in pixels.
    pub advance: f32,
    /// The byte offset in the text of its cluster's first character.
    pub cluster: usize,
}

/// Glyphs of one face, size, presentation, style span, and bidi level, in
/// visual order from left to right: a shaped item's glyphs cut where the
/// span changes, so each run paints in its span's colour and decoration.
#[derive(Clone, Debug, PartialEq)]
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
    pub glyphs: Vec<Glyph>,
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
    /// Its baseline: `top` plus half the line gap plus `ascent`.
    pub baseline: f32,
    /// The largest ascent, descent, and line gap of its faces, in pixels.
    pub ascent: f32,
    pub descent: f32,
    pub line_gap: f32,
    /// The left edge of its glyphs in pixels, and their advance width,
    /// with the white space that hangs at its end.
    pub x: f32,
    pub width: f32,
    /// A mandatory break or the end of its paragraph ends it.
    pub hard_break: bool,
    /// Its glyph runs, from left to right.
    pub runs: Vec<GlyphRun>,
    /// The advance of the white space and separators that end it, which
    /// L1 puts at the paragraph's level, so they sit at its visual end.
    hang: f32,
    /// Where the separators that end it start: the last offset a cursor
    /// on it takes.
    pub(super) content_end: usize,
    /// Its clusters from left to right, for hit-testing.
    pub(super) clusters: Vec<VisualCluster>,
}

/// A cluster of a line, placed.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct VisualCluster {
    /// Its characters, as byte offsets in the text.
    pub range: Range<usize>,
    /// Its left edge and its advance with its justification space.
    pub x: f32,
    pub width: f32,
    /// Its bidi level after L1.
    pub level: u8,
    /// The grapheme boundaries inside it, in logical order, each with its
    /// caret's x.
    pub stops: Vec<(usize, f32)>,
}

impl VisualCluster {
    pub fn rtl(&self) -> bool {
        self.level % 2 == 1
    }
}

impl Line {
    /// Its height: ascent, descent, and line gap.
    pub fn height(&self) -> f32 {
        self.ascent + self.descent + self.line_gap
    }

    /// The advance of its content, without the white space that hangs at
    /// its end.
    pub fn content_width(&self) -> f32 {
        self.width - self.hang
    }

    /// Moves the line `dx` pixels to the right. O(glyphs).
    fn shift(&mut self, dx: f32) {
        self.x += dx;
        for glyph in self.runs.iter_mut().flat_map(|run| &mut run.glyphs) {
            glyph.x += dx;
        }
        for cluster in &mut self.clusters {
            cluster.x += dx;
            for (_, x) in &mut cluster.stops {
                *x += dx;
            }
        }
    }

    /// Aligns the line in `width` pixels by `align` (CSS `text-align`):
    /// its content, without the white space that hangs at its visual end,
    /// moves to the left or right edge or the centre, start and end
    /// following its paragraph's direction; a justified line, and a
    /// `Justify` line that is not, align to the start, as does content
    /// wider than `width`. O(glyphs).
    pub(super) fn align(&mut self, align: Align, width: f32) {
        let rtl = self.level % 2 == 1;
        let content = self.content_width();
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
        self.shift(x - self.x);
    }
}

/// The space justification adds after each of `logical`, the clusters of
/// a line in logical order, to widen its content by `room`: shared
/// equally by the justification opportunities between its content
/// clusters, after a word separator (inter-word) and on either side of a
/// block-script character (inter-character); nothing when it has none.
/// O(clusters).
fn justification(logical: &[(usize, &Cluster)], room: f32) -> Vec<f32> {
    let mut extras = vec![0.0; logical.len()];
    let Some(last) = logical.iter().rposition(|(_, c)| !c.kind.hangs()) else {
        return extras;
    };
    let opportunity = |i: usize| {
        let (a, b) = (logical[i].1, logical[i + 1].1);
        a.separator || a.block || b.block
    };
    let count = (0..last).filter(|&i| opportunity(i)).count();
    if count > 0 {
        let each = room / count as f32;
        for (i, extra) in extras.iter_mut().enumerate().take(last) {
            if opportunity(i) {
                *extra = each;
            }
        }
    }
    extras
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
    /// The layout's items, and the ellipsis of a line its line limit
    /// cuts, which takes the index after them.
    pub items: &'a [Item],
    pub ellipsis: Option<&'a Item>,
    pub spans: &'a [StyleSpan],
    /// The paragraph's embedding level.
    pub level: u8,
    /// Whether all the paragraph's characters sit at its level, so L1 and
    /// L2 leave every line's levels at it.
    pub uniform: bool,
    /// The metrics of a line without glyphs.
    pub empty: [f32; 3],
    /// The width a line that a soft break ends justifies to, if any.
    pub justify: Option<f32>,
    /// The paragraph's break flags, which start at byte offset
    /// `flags_start` of the text.
    pub flags: &'a [u8],
    pub flags_start: usize,
}

impl Context<'_> {
    /// Item `index`, the ellipsis past the items. O(1).
    pub fn item(&self, index: usize) -> &Item {
        match self.items.get(index) {
            Some(item) => item,
            None => self.ellipsis.expect("an ellipsis piece has its item"),
        }
    }
}

/// The line `broken` placed with its top at `top`, given the levels of
/// its characters after UAX #9's rule L1, or none when the context's
/// paragraph is uniform: its clusters reordered by L2 at their first
/// characters' levels, each cluster's glyphs kept in their shaped order,
/// which is visual, so a run shaped right to left reads right to left and
/// marks stay with their bases (L3); justified when the context asks and
/// a soft break ends it, each cluster's extra space on its logical end's
/// side; its metrics the largest of its pieces' faces; its glyph runs cut
/// by piece, level, and the span of each cluster's first character. O(line
/// bytes + glyphs on the line + clusters × levels) for a line of a
/// paragraph that is not uniform, O(clusters + glyphs on the line) for
/// one that is, plus O(log spans + log clusters) for each span change and
/// the cursor stops of [`hit::stops`].
pub(super) fn place(context: &Context, broken: Broken, levels: &[u8], top: f32) -> Line {
    let pieces = &broken.pieces;
    let [ascent, descent, line_gap] = if pieces.is_empty() {
        context.empty
    } else {
        pieces.iter().fold([0.0f32; 3], |max, piece| {
            let shaped = piece.shaped();
            let face = context.item(shaped.item).face.as_ref();
            let m = face.map_or([0.0; 3], |face| metrics(face, shaped.scale));
            [max[0].max(m[0]), max[1].max(m[1]), max[2].max(m[2])]
        })
    };
    let baseline = top + line_gap / 2.0 + ascent;

    let logical: Vec<(usize, &Cluster)> = pieces
        .iter()
        .enumerate()
        .flat_map(|(p, piece)| piece.clusters().iter().map(move |c| (p, c)))
        .collect();
    let count = logical.len();
    // A uniform paragraph's clusters all take its level, and L2 keeps or
    // reverses them whole.
    let mut cluster_levels = Vec::new();
    if !context.uniform {
        cluster_levels.reserve(count);
        let mut chars = context.text[broken.range.clone()].chars();
        let (mut at, mut index) = (broken.range.start, 0);
        for (_, cluster) in &logical {
            while at < cluster.range.start {
                let Some(c) = chars.next() else { break };
                at += c.len_utf8();
                index += 1;
            }
            cluster_levels.push(levels.get(index).copied().unwrap_or(context.level));
        }
    }
    let visual = if context.uniform {
        Vec::new()
    } else {
        bidi::visual_order(&cluster_levels)
    };
    let reversed = context.uniform && context.level % 2 == 1;
    let hang: f32 = logical
        .iter()
        .rev()
        .take_while(|(_, c)| c.kind.hangs())
        .map(|(_, c)| c.advance)
        .sum();
    let content: f32 = logical.iter().map(|(_, c)| c.advance).sum::<f32>() - hang;
    let extras = match context.justify {
        Some(width) if !broken.hard && content < width => {
            Some(justification(&logical, width - content))
        }
        _ => None,
    };

    let content_end = logical
        .iter()
        .rev()
        .take_while(|(_, c)| c.kind == Kind::Break)
        .last()
        .map_or(broken.range.end, |(_, c)| c.range.start);

    let mut x = 0.0;
    let mut runs: Vec<GlyphRun> = Vec::new();
    let mut clusters = Vec::with_capacity(count);
    let mut current = None;
    // The span the last cluster painted in, and its range.
    let (mut span, mut span_range) = (0, 0..0);
    // The logical index of the cluster `i`th from the left.
    let logical_at = |i: usize| match (context.uniform, reversed) {
        (true, false) => i,
        (true, true) => count - 1 - i,
        (false, _) => visual[i],
    };
    for i in 0..count {
        let k = logical_at(i);
        let (p, cluster) = logical[k];
        let level = if context.uniform {
            context.level
        } else {
            cluster_levels[k]
        };
        let extra = extras.as_ref().map_or(0.0, |extras| extras[k]);
        let rtl = level % 2 == 1;
        let glyphs_left = if rtl { x + extra } else { x };
        let shaped = pieces[p].shaped();
        clusters.push(VisualCluster {
            range: cluster.range.clone(),
            x,
            width: cluster.advance + extra,
            level,
            stops: if cluster.range.len() > 1 {
                hit::stops(context, shaped, cluster, glyphs_left, rtl)
            } else {
                Vec::new()
            },
        });
        let item = context.item(shaped.item);
        // Only a face's clusters have glyphs.
        if let (Some(face), false) = (
            &item.face,
            cluster.kind == Kind::Break || cluster.glyphs.is_empty(),
        ) {
            // A cluster paints in the span of its first character; the
            // ellipsis in the span it is shaped in.
            if cluster.kind == Kind::Ellipsis {
                span = item.span;
                span_range = 0..0;
            } else if !span_range.contains(&cluster.range.start) {
                let spans = context.spans;
                span = spans.partition_point(|span| span.range.end <= cluster.range.start);
                span_range = spans[span].range.clone();
            }
            if current != Some((p, level, span)) {
                current = Some((p, level, span));
                // A uniform line makes one run of each piece and span, so
                // reserving the glyphs of the piece's clusters in the span
                // reserves each glyph once; a mixed line's runs grow.
                let glyphs: usize = if context.uniform {
                    let clusters = pieces[p].clusters();
                    let painted = &context.spans[span].range;
                    let first = clusters.partition_point(|c| c.range.start < painted.start);
                    let last = clusters.partition_point(|c| c.range.start < painted.end);
                    let within = if cluster.kind == Kind::Ellipsis {
                        clusters
                    } else {
                        &clusters[first..last.max(first)]
                    };
                    within.iter().map(|c| c.glyphs.len()).sum()
                } else {
                    0
                };
                runs.push(GlyphRun {
                    face: face.clone(),
                    size: pixels(&context.spans[item.span].style),
                    presentation: item.presentation,
                    span,
                    level,
                    glyphs: Vec::with_capacity(glyphs),
                });
            }
            let glyphs = &mut runs.last_mut().expect("a run was pushed").glyphs;
            let scale = shaped.scale;
            let mut pen = glyphs_left;
            for glyph in &shaped.glyphs[cluster.glyphs.clone()] {
                glyphs.push(Glyph {
                    id: glyph.glyph,
                    x: pen + glyph.x_offset as f32 * scale,
                    y: baseline - glyph.y_offset as f32 * scale,
                    advance: glyph.x_advance as f32 * scale,
                    cluster: cluster.range.start,
                });
                pen += glyph.x_advance as f32 * scale;
            }
        }
        x += cluster.advance + extra;
    }
    Line {
        range: broken.range,
        level: context.level,
        top,
        baseline,
        ascent,
        descent,
        line_gap,
        x: 0.0,
        width: x,
        hard_break: broken.hard,
        runs,
        hang,
        content_end,
        clusters,
    }
}
