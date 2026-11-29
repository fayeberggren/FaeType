//! Lines (`docs/design.md`, Paragraph layout, step 4): a broken line's
//! clusters reordered by bidi level, justified, and aligned, its metrics
//! from its faces, and its glyph runs.

use std::ops::Range;

use crate::face::FaceInstance;
use crate::unicode::bidi;
use crate::unicode::props::{self, EastAsianWidth, Script};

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
    pub glyphs: Vec<Glyph>,
}

/// A line of the paragraph.
#[derive(Clone, Debug)]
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

/// Whether `c` separates words, which inter-word justification widens:
/// CSS Text 3's word-separator characters. O(1).
fn is_word_separator(c: char) -> bool {
    matches!(
        c,
        '\u{20}' | '\u{A0}' | '\u{1361}' | '\u{10100}' | '\u{10101}' | '\u{1039F}' | '\u{1091F}'
    )
}

/// Whether `c` belongs to CSS Text 3's block scripts (Bopomofo, Han,
/// Hangul, Hiragana, Katakana, and Yi) or is wide or fullwidth, which
/// inter-character justification spaces. O(1).
fn is_block(c: char) -> bool {
    let properties = props::get(c);
    matches!(
        properties.script,
        Script::Bopomofo
            | Script::Han
            | Script::Hangul
            | Script::Hiragana
            | Script::Katakana
            | Script::Yi
    ) || matches!(
        properties.east_asian_width,
        EastAsianWidth::W | EastAsianWidth::F
    )
}

/// The space justification adds after each of `logical`, the clusters of
/// a line in logical order, to widen its content by `room`: shared
/// equally by the justification opportunities between its content
/// clusters, after a word separator (inter-word) and on either side of a
/// block-script character (inter-character); nothing when it has none.
/// O(clusters).
fn justification(text: &str, logical: &[(usize, &Cluster)], room: f32) -> Vec<f32> {
    let mut extras = vec![0.0; logical.len()];
    let Some(last) = logical.iter().rposition(|(_, c)| !c.kind.hangs()) else {
        return extras;
    };
    let first_char = |cluster: &Cluster| text[cluster.range.clone()].chars().next();
    let block = |cluster: &Cluster| text[cluster.range.clone()].chars().any(is_block);
    let opportunities: Vec<usize> = (0..last)
        .filter(|&i| {
            let (a, b) = (logical[i].1, logical[i + 1].1);
            first_char(a).is_some_and(is_word_separator) || block(a) || block(b)
        })
        .collect();
    if !opportunities.is_empty() {
        let each = room / opportunities.len() as f32;
        for i in opportunities {
            extras[i] = each;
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
    pub items: &'a [Item],
    pub spans: &'a [StyleSpan],
    /// The paragraph's embedding level.
    pub level: u8,
    /// The metrics of a line without glyphs.
    pub empty: [f32; 3],
    /// The width a line that a soft break ends justifies to, if any.
    pub justify: Option<f32>,
    /// The paragraph's break flags, which start at byte offset
    /// `flags_start` of the text.
    pub flags: &'a [u8],
    pub flags_start: usize,
}

/// The line `broken` placed with its top at `top`, given the levels of
/// its characters after UAX #9's rule L1: its clusters reordered by L2 at
/// their first characters' levels, each cluster's glyphs kept in their
/// shaped order, which is visual, so a run shaped right to left reads
/// right to left and marks stay with their bases (L3); justified when
/// the context asks and a soft break ends it, each cluster's extra space
/// on its logical end's side; its metrics the largest of its pieces'
/// faces; its glyph runs cut by piece, level, and the span of each
/// cluster's first character. O(line bytes + glyphs on the line +
/// clusters × (levels + log spans)), plus the cursor stops of
/// [`hit::stops`].
pub(super) fn place(context: &Context, broken: Broken, levels: &[u8], top: f32) -> Line {
    let pieces = &broken.pieces;
    let [ascent, descent, line_gap] = if pieces.is_empty() {
        context.empty
    } else {
        pieces.iter().fold([0.0f32; 3], |max, piece| {
            let face = &context.items[piece.item].face;
            let m = metrics(face, piece.scale);
            [max[0].max(m[0]), max[1].max(m[1]), max[2].max(m[2])]
        })
    };
    let baseline = top + line_gap / 2.0 + ascent;

    let logical: Vec<(usize, &Cluster)> = pieces
        .iter()
        .enumerate()
        .flat_map(|(p, piece)| piece.clusters.iter().map(move |c| (p, c)))
        .collect();
    let mut cluster_levels = Vec::with_capacity(logical.len());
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
    let hang: f32 = logical
        .iter()
        .rev()
        .take_while(|(_, c)| c.kind.hangs())
        .map(|(_, c)| c.advance)
        .sum();
    let content: f32 = logical.iter().map(|(_, c)| c.advance).sum::<f32>() - hang;
    let extras = match context.justify {
        Some(width) if !broken.hard && content < width => {
            justification(context.text, &logical, width - content)
        }
        _ => vec![0.0; logical.len()],
    };

    let content_end = logical
        .iter()
        .rev()
        .take_while(|(_, c)| c.kind == Kind::Break)
        .last()
        .map_or(broken.range.end, |(_, c)| c.range.start);

    let mut x = 0.0;
    let mut runs: Vec<GlyphRun> = Vec::new();
    let mut clusters = Vec::with_capacity(logical.len());
    let mut current = None;
    for k in bidi::visual_order(&cluster_levels) {
        let (p, cluster) = logical[k];
        let level = cluster_levels[k];
        let extra = extras[k];
        let rtl = level % 2 == 1;
        let glyphs_left = if rtl { x + extra } else { x };
        clusters.push(VisualCluster {
            range: cluster.range.clone(),
            x,
            width: cluster.advance + extra,
            level,
            stops: hit::stops(context, &pieces[p], cluster, glyphs_left, rtl),
        });
        if cluster.kind != Kind::Break && !cluster.glyphs.is_empty() {
            let piece = &pieces[p];
            let item = &context.items[piece.item];
            // A cluster paints in the span of its first character; the
            // ellipsis in the span it is shaped in.
            let span = match cluster.kind {
                Kind::Ellipsis => item.span,
                _ => context
                    .spans
                    .partition_point(|span| span.range.end <= cluster.range.start),
            };
            if current != Some((p, level, span)) {
                current = Some((p, level, span));
                runs.push(GlyphRun {
                    face: item.face.clone(),
                    size: pixels(&context.spans[item.span].style),
                    presentation: item.presentation,
                    span,
                    level,
                    glyphs: Vec::new(),
                });
            }
            let glyphs = &mut runs.last_mut().expect("a run was pushed").glyphs;
            let scale = piece.scale;
            let mut pen = glyphs_left;
            for glyph in &piece.glyphs[cluster.glyphs.clone()] {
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
