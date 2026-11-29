//! Hit-testing (`docs/design.md`, Paragraph layout, step 5): a point to
//! the cursor nearest it, by binary search over lines and then over a
//! line's clusters, and a cursor to its caret, split in two where the
//! characters on either side of it lie apart, at bidi boundaries. Cursors
//! stop at grapheme boundaries; inside a cluster that spans several
//! graphemes, such as a ligature, the stops sit at `GDEF`'s ligature
//! carets, else divide the cluster's advance equally.

use crate::face::FaceInstance;
use crate::tables::layout::Gdef;

use super::ParagraphLayout;
use super::breaking::GRAPHEME;
use super::line::{Context, Line, VisualCluster};
use super::shaped::{Cluster, Kind, Shaped, pixels};

/// Which line a cursor at a soft line break belongs to: the line after
/// it (downstream) or the line before it (upstream).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Affinity {
    #[default]
    Downstream,
    Upstream,
}

/// A position between grapheme clusters: a byte offset in the text.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cursor {
    pub offset: usize,
    pub affinity: Affinity,
}

/// A caret: a zero-width rectangle from the line's ascent to its descent,
/// at `x`, with the direction of the characters it stands beside.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CaretRect {
    pub x: f32,
    pub top: f32,
    pub height: f32,
    pub rtl: bool,
}

/// The carets of a cursor: `primary` where a character of the paragraph's
/// direction typed at the cursor would appear, and `secondary` at the
/// other position the cursor stands for, where the characters before and
/// after it lie apart.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Caret {
    pub primary: CaretRect,
    pub secondary: Option<CaretRect>,
}

/// The ligature carets of `glyph` in `face` at `size` pixels per em, in
/// font units. O(log g + c), as [`Gdef::lig_carets`].
fn lig_carets(face: &FaceInstance, glyph: u16, size: f32) -> Option<Vec<f32>> {
    let data = face.face();
    let range = data.layout().gdef.clone()?;
    let gdef = Gdef::parse(data.font().data().get(range)?).ok()?;
    let ppem = size.round().min(f32::from(u16::MAX)) as u16;
    gdef.lig_carets(glyph, ppem, data.units_per_em(), face.layout_scalars())
}

/// The cursor stops inside `cluster` of `piece`, whose glyphs start at
/// `left`, in logical order with their carets' x: its grapheme boundaries
/// after its start. A ligature glyph's carets place them when there is
/// one per boundary or one per character boundary, counted from the
/// glyph's leading side; otherwise they divide the cluster's advance
/// equally from its leading side. An ellipsis has none: the text it hides
/// has no stops. O(b × s + g × (log l + c)) for b cluster bytes, s stops,
/// g glyphs, l ligatures with carets, and c carets.
pub(super) fn stops(
    context: &Context,
    piece: &Shaped,
    cluster: &Cluster,
    left: f32,
    rtl: bool,
) -> Vec<(usize, f32)> {
    if cluster.kind == Kind::Ellipsis {
        return Vec::new();
    }
    let inside: Vec<usize> = (cluster.range.start + 1..cluster.range.end)
        .filter(|&at| {
            context
                .flags
                .get(at - context.flags_start)
                .is_some_and(|flag| flag & GRAPHEME != 0)
        })
        .collect();
    if inside.is_empty() {
        return Vec::new();
    }
    let item = context.item(piece.item);
    let size = pixels(&context.spans[item.span].style);
    let scale = piece.scale;
    let text = context.text;
    let mut pen = left;
    for glyph in &piece.glyphs[cluster.glyphs.clone()] {
        let advance = glyph.x_advance as f32 * scale;
        let carets = item.face.as_ref();
        let Some(carets) = carets.and_then(|face| lig_carets(face, glyph.glyph, size)) else {
            pen += advance;
            continue;
        };
        let origin = pen + glyph.x_offset as f32 * scale;
        let count = carets.len();
        let chars = text[cluster.range.clone()].chars().count();
        // The caret of the boundary `index` from the leading side.
        let caret = |index: usize| {
            let index = if rtl { count - 1 - index } else { index };
            origin + carets[index] * scale
        };
        if count == inside.len() {
            return inside
                .iter()
                .enumerate()
                .map(|(i, &at)| (at, caret(i)))
                .collect();
        }
        if count + 1 == chars {
            let before = |at: usize| text[cluster.range.start..at].chars().count();
            return inside
                .iter()
                .map(|&at| (at, caret(before(at) - 1)))
                .collect();
        }
        break;
    }
    let parts = (inside.len() + 1) as f32;
    let advance = cluster.advance;
    inside
        .iter()
        .enumerate()
        .map(|(i, &at)| {
            let along = advance * (i + 1) as f32 / parts;
            (
                at,
                if rtl {
                    left + advance - along
                } else {
                    left + along
                },
            )
        })
        .collect()
}

/// The edge of `cluster` that a cursor after it stands at: its right
/// edge left to right, its left edge right to left. O(1).
fn trailing(cluster: &VisualCluster) -> f32 {
    if cluster.rtl() {
        cluster.x
    } else {
        cluster.x + cluster.width
    }
}

/// The edge of `cluster` that a cursor before it stands at. O(1).
fn leading(cluster: &VisualCluster) -> f32 {
    if cluster.rtl() {
        cluster.x + cluster.width
    } else {
        cluster.x
    }
}

impl ParagraphLayout {
    /// The cursor nearest the point (`x`, `y`): on the line whose box
    /// holds `y`, or the first or last line beyond them, at the cluster
    /// edge or stop nearest `x`, never after the separators that end the
    /// line; upstream at the end of a line a soft break ends. O(log lines
    /// + log clusters + stops in the cluster).
    pub fn hit_test(&self, x: f32, y: f32) -> Cursor {
        let lines = self.lines();
        let index = lines
            .partition_point(|line| line.top + line.height() <= y)
            .min(lines.len() - 1);
        let line = &lines[index];
        let clusters = &line.clusters;
        if clusters.is_empty() {
            return Cursor {
                offset: line.range.start,
                affinity: Affinity::Downstream,
            };
        }
        let at = clusters
            .partition_point(|c| c.x + c.width <= x)
            .min(clusters.len() - 1);
        let cluster = &clusters[at];
        let (start, end) = (cluster.range.start, cluster.range.end);
        let (left, right) = if cluster.rtl() {
            (end, start)
        } else {
            (start, end)
        };
        let mut best = (left, (x - cluster.x).abs());
        let edges = cluster.stops.iter().copied();
        for (offset, edge) in edges.chain([(right, cluster.x + cluster.width)]) {
            let distance = (x - edge).abs();
            if distance < best.1 {
                best = (offset, distance);
            }
        }
        let offset = best.0.min(line.content_end);
        let affinity = if offset == line.range.end && !line.hard_break {
            Affinity::Upstream
        } else {
            Affinity::Downstream
        };
        Cursor { offset, affinity }
    }

    /// The caret of `cursor`, on the line that holds its offset, or that
    /// a soft break ends there when it is upstream. An offset past the
    /// text is its end, one in the separators ending a line is their
    /// start, and one inside a grapheme cluster is the stop before it.
    /// Where the clusters before and after the offset lie apart, the
    /// primary caret stands at the one whose direction is the paragraph's
    /// (the line's start or end counting as the paragraph's direction),
    /// the secondary at the other. O(log lines + clusters in the line).
    pub fn caret(&self, cursor: Cursor) -> Caret {
        let lines = self.lines();
        let offset = cursor.offset.min(self.text.len());
        let mut index = lines
            .partition_point(|line| line.range.start <= offset)
            .saturating_sub(1);
        if cursor.affinity == Affinity::Upstream
            && index > 0
            && lines[index].range.start == offset
            && !lines[index - 1].hard_break
        {
            index -= 1;
        }
        let line = &lines[index];
        let offset = offset.clamp(line.range.start, line.content_end);
        let rect = |x: f32, rtl: bool| CaretRect {
            x,
            top: line.baseline - line.ascent,
            height: line.ascent + line.descent,
            rtl,
        };
        let mut offset = offset;
        if let Some(cluster) = line
            .clusters
            .iter()
            .find(|c| c.range.start < offset && offset < c.range.end)
        {
            match cluster.stops.iter().rev().find(|(at, _)| *at <= offset) {
                Some(&(_, x)) => {
                    return Caret {
                        primary: rect(x, cluster.rtl()),
                        secondary: None,
                    };
                }
                None => offset = cluster.range.start,
            }
        }
        let (before, after) = neighbours(line, offset);
        let rtl = line.level % 2 == 1;
        let before = rect(before.0, before.1);
        let after = rect(after.0, after.1);
        let (primary, secondary) = if before.rtl == rtl || after.rtl != rtl {
            (before, after)
        } else {
            (after, before)
        };
        Caret {
            primary,
            secondary: ((primary.x - secondary.x).abs() > 1e-3).then_some(secondary),
        }
    }
}

/// The positions a cursor at `offset`, a cluster boundary of `line`,
/// stands for, with their directions: after the cluster before it, or
/// at the line's start, and before the cluster after it, or at the line's
/// end; the line's start and end take the paragraph's direction. O(clusters
/// in the line).
fn neighbours(line: &Line, offset: usize) -> ((f32, bool), (f32, bool)) {
    let rtl = line.level % 2 == 1;
    let (left, right) = (line.x, line.x + line.width);
    let before = line
        .clusters
        .iter()
        .find(|c| c.range.end == offset && c.range.start < offset)
        .map_or((if rtl { right } else { left }, rtl), |c| {
            (trailing(c), c.rtl())
        });
    let after = line
        .clusters
        .iter()
        .find(|c| c.range.start == offset && offset < c.range.end)
        .map_or((if rtl { left } else { right }, rtl), |c| {
            (leading(c), c.rtl())
        });
    (before, after)
}
