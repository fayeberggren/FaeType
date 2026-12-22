//! Hit-testing (`docs/design.md`, Paragraph layout, step 5): a point to
//! the cursor nearest it, by binary search over lines and then a walk
//! over a line's clusters, and a cursor to its caret, split in two where
//! the characters on either side of it lie apart, at bidi boundaries.
//! Cursors stop at grapheme boundaries, the edges of a line's clusters,
//! which are placed as they are read.

use std::ops::Range;

use super::ParagraphLayout;
use super::line::{Line, Segment, VisualCluster};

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

/// The edge of `cluster` that a cursor after it stands at: its right
/// edge left to right, its left edge right to left. O(1).
fn trailing(cluster: &VisualCluster) -> f32 {
    let placed = cluster.placed;
    if cluster.rtl() {
        placed.x
    } else {
        placed.x + placed.width
    }
}

/// The edge of `cluster` that a cursor before it stands at. O(1).
fn leading(cluster: &VisualCluster) -> f32 {
    let placed = cluster.placed;
    if cluster.rtl() {
        placed.x + placed.width
    } else {
        placed.x
    }
}

impl ParagraphLayout {
    /// The cursor nearest the point (`x`, `y`): on the line whose box
    /// holds `y`, or the first or last line beyond them, at the cluster
    /// edge nearest `x`, never after the separators that end the line;
    /// upstream at the end of a line a soft break ends. O(log lines +
    /// clusters in the line).
    pub fn hit_test(&self, x: f32, y: f32) -> Cursor {
        let lines = self.lines();
        let index = lines
            .partition_point(|line| line.top + line.height() <= y)
            .min(lines.len() - 1);
        let line = &lines[index];
        // The first cluster that ends past `x`, else the last.
        let mut found = None;
        for cluster in self.clusters(line) {
            let past = cluster.placed.x + cluster.placed.width > x;
            found = Some(cluster);
            if past {
                break;
            }
        }
        let Some(cluster) = found else {
            return Cursor {
                offset: line.range.start,
                affinity: Affinity::Downstream,
            };
        };
        let range = cluster.range();
        let (left, right) = if cluster.rtl() {
            (range.end, range.start)
        } else {
            (range.start, range.end)
        };
        let placed = cluster.placed;
        let from_right = (x - (placed.x + placed.width)).abs();
        let nearest = if from_right < (x - placed.x).abs() {
            right
        } else {
            left
        };
        let offset = nearest.min(line.content_end);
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
        let mut offset = offset.clamp(line.range.start, line.content_end);
        let rect = |x: f32, rtl: bool| CaretRect {
            x,
            top: line.baseline - line.ascent,
            height: line.ascent + line.descent,
            rtl,
        };
        let inside = |range: &Range<usize>| range.start < offset && offset < range.end;
        if let Some(range) = self.clusters(line).map(|c| c.range()).find(inside) {
            offset = range.start;
        }
        let (before, after) = neighbours(line, &self.segments[line.segments.clone()], offset);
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

/// The positions a cursor at `offset`, a cluster boundary of `line`, whose
/// segments are `segments`,
/// stands for, with their directions: after the cluster before it, or
/// at the line's start, and before the cluster after it, or at the line's
/// end; the line's start and end take the paragraph's direction. O(clusters
/// in the line).
fn neighbours(line: &Line, segments: &[Segment], offset: usize) -> ((f32, bool), (f32, bool)) {
    let rtl = line.level % 2 == 1;
    let (left, right) = (line.x, line.x + line.width);
    let before = line
        .clusters(segments)
        .find(|c| c.range().end == offset && c.range().start < offset)
        .map_or((if rtl { right } else { left }, rtl), |c| {
            (trailing(&c), c.rtl())
        });
    let after = line
        .clusters(segments)
        .find(|c| c.range().start == offset && offset < c.range().end)
        .map_or((if rtl { left } else { right }, rtl), |c| {
            (leading(&c), c.rtl())
        });
    (before, after)
}
