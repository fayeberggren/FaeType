//! Lines (`docs/design.md`, Paragraph layout, step 4): a broken line's
//! clusters reordered by bidi level and placed from the left, its
//! metrics from its faces, and its glyph runs.

use std::ops::Range;

use crate::face::FaceInstance;
use crate::unicode::bidi;

use super::StyleSpan;
use super::breaking::Broken;
use super::shaped::{Cluster, Item, Kind, pixels};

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

/// Glyphs of one face, size, style span, and bidi level, in visual order
/// from left to right.
#[derive(Clone, Debug)]
pub struct GlyphRun {
    pub face: FaceInstance,
    /// Pixels per em.
    pub size: f32,
    /// The index of the style span whose characters it draws.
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
}

impl Line {
    /// Its height: ascent, descent, and line gap.
    pub fn height(&self) -> f32 {
        self.ascent + self.descent + self.line_gap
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
    pub items: &'a [Item],
    pub spans: &'a [StyleSpan],
    /// The paragraph's embedding level.
    pub level: u8,
    /// The metrics of a line without glyphs.
    pub empty: [f32; 3],
}

/// The line `broken` placed with its top at `top`, given the levels of
/// its characters after UAX #9's rule L1: its clusters reordered by L2 at
/// their first characters' levels, each cluster's glyphs kept in their
/// shaped order, which is visual, so a run shaped right to left reads
/// right to left and marks stay with their bases (L3); its metrics the
/// largest of its pieces' faces. O(glyphs on the line + clusters ×
/// levels).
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

    let mut x = 0.0;
    let mut runs: Vec<GlyphRun> = Vec::new();
    let mut current = None;
    for k in bidi::visual_order(&cluster_levels) {
        let (p, cluster) = logical[k];
        let level = cluster_levels[k];
        if cluster.kind != Kind::Break && !cluster.glyphs.is_empty() {
            let piece = &pieces[p];
            let item = &context.items[piece.item];
            if current != Some((p, level)) {
                current = Some((p, level));
                runs.push(GlyphRun {
                    face: item.face.clone(),
                    size: pixels(&context.spans[item.span].style),
                    span: item.span,
                    level,
                    glyphs: Vec::new(),
                });
            }
            let glyphs = &mut runs.last_mut().expect("a run was pushed").glyphs;
            let scale = piece.scale;
            let mut pen = x;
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
        x += cluster.advance;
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
    }
}
