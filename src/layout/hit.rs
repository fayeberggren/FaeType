//! Hit-testing (`docs/design.md`, Paragraph layout, step 5): a point to
//! the cursor nearest it, and a cursor to its caret, split in two where
//! the characters on either side of it lie apart, at bidi boundaries; both
//! by binary search over the paragraphs, their lines, and the clusters of
//! each of a line's segments. Cursors stop at grapheme boundaries, the edges
//! of a line's clusters.

use std::ops::Range;

use super::ParagraphLayout;
use super::line::{Line, Placed};
use super::tree::Extent;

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

/// The first of `range` that `holds` does not hold for, or its end, as it
/// holds for none after that. O(log r) for the r in it.
fn partition(range: Range<usize>, holds: impl Fn(usize) -> bool) -> usize {
    let Range { mut start, mut end } = range;
    while start < end {
        let middle = start + (end - start) / 2;
        if holds(middle) {
            start = middle + 1;
        } else {
            end = middle;
        }
    }
    start
}

impl Placed<'_> {
    /// The first of its clusters from the left whose right edge lies past
    /// `x`. From one cluster to the next those edges move left only where it
    /// advances less than nothing, so each stretch between such clusters is
    /// searched. O((1 + b) × log c) for c clusters, b of them such.
    fn past(&self, x: f32) -> Option<usize> {
        let backward = self.backward().iter();
        let mut stretches: Vec<usize> = backward.map(|&k| self.flip(k)).collect();
        if self.rtl() {
            stretches.reverse();
        }
        stretches.push(self.clusters().end);
        let mut start = self.clusters().start;
        for end in stretches {
            let found = partition(start..end, |at| self.edges(self.flip(at)).1 <= x);
            if found < end {
                return Some(self.flip(found));
            }
            start = end;
        }
        None
    }
}

impl<'a> Line<'a> {
    /// The cluster nearest the left edge that ends past `x`, else the last
    /// from the left, with its segment; none on an empty line. O(s) searches
    /// ([`Placed::past`]) for s segments.
    fn past(&self, x: f32) -> Option<(Placed<'a>, usize)> {
        let mut last = None;
        for placed in self.placed() {
            if let Some(k) = placed.past(x) {
                return Some((placed, k));
            }
            last = Some((placed, placed.flip(placed.clusters().end - 1)));
        }
        last
    }

    /// The cluster that holds byte offset `at` of the paragraph, with its
    /// segment. O(s × log c) for s segments of up to c clusters.
    fn holding(&self, at: usize) -> Option<(Placed<'a>, usize)> {
        self.placed().find_map(|placed| {
            let clusters = placed.clusters();
            let range = |k: usize| placed.cluster(k).range();
            let found = partition(clusters.clone(), |k| range(k).end <= at);
            (found < clusters.end && range(found).start <= at).then_some((placed, found))
        })
    }

    /// The positions a cursor at byte offset `at` of the paragraph, a cluster
    /// boundary of the line, stands for, with their directions: after the
    /// cluster before it, or at the line's start, and before the cluster
    /// after it, or at the line's end; the line's start and end take the
    /// paragraph's direction. O(as for [`Line::holding`]).
    fn neighbours(&self, at: usize) -> [(f32, bool); 2] {
        let rtl = self.level % 2 == 1;
        let (mut start, mut end) = (self.x, self.x + self.width);
        if rtl {
            std::mem::swap(&mut start, &mut end);
        }
        let before = (at > self.row.range.start).then(|| self.holding(at - 1));
        let edge = |found: Option<(Placed, usize)>, after: usize, none: f32| {
            found.map_or((none, rtl), |(placed, k)| {
                (placed.edge(k + after) as f32, placed.rtl())
            })
        };
        [
            edge(before.flatten(), 1, start),
            edge(self.holding(at), 0, end),
        ]
    }
}

impl ParagraphLayout {
    /// The cursor nearest the point (`x`, `y`): on the line whose box
    /// holds `y`, or the first or last line beyond them, at the cluster
    /// edge nearest `x`, never after the separators that end the line;
    /// upstream at the end of a line a soft break ends. O(log p + log l +
    /// s × log c) for p paragraphs, l lines of one, and s segments of up to c
    /// clusters on the line, and log c more for each cluster there that
    /// advances less than nothing.
    pub fn hit_test(&self, x: f32, y: f32) -> Cursor {
        let line = self.lines_from(y).next().expect("a layout has a line");
        let Some((placed, k)) = line.past(x) else {
            return Cursor {
                offset: line.range.start,
                affinity: Affinity::Downstream,
            };
        };
        let range = placed.cluster(k).range();
        let (at_left, at_right) = if placed.rtl() {
            (range.end, range.start)
        } else {
            (range.start, range.end)
        };
        let (left, right) = placed.edges(k);
        let nearest = if (x - right).abs() < (x - left).abs() {
            at_right
        } else {
            at_left
        };
        let offset = line.offset(nearest.min(line.row.content_end));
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
    /// the secondary at the other. O(log p + log l + s × log c) for p
    /// paragraphs, l lines of one, and s segments of up to c clusters on the
    /// line.
    pub fn caret(&self, cursor: Cursor) -> Caret {
        let all = self.paragraphs.sum();
        let offset = cursor.offset.min(all.bytes);
        // A line limit's last line stands for all the text after it.
        let past = |end: &Extent| end.bytes > offset || end.rows == all.rows;
        let mut found = self.paragraphs.seek(past);
        let (before, paragraph) = found.next().expect("a layout has a line");
        let (rows, at) = (&paragraph.rows, offset - before.bytes);
        let mut index = rows.partition_point(|row| row.range.start <= at) - 1;
        if cursor.affinity == Affinity::Upstream
            && index > 0
            && rows[index].range.start == at
            && !rows[index - 1].hard_break
        {
            index -= 1;
        }
        let row = &rows[index];
        let line = self.line(&before, paragraph, row);
        let mut at = at.clamp(row.range.start, row.content_end);
        if let Some((placed, k)) = line.holding(at) {
            at = placed.cluster(k).range().start;
        }
        let rtl = line.level % 2 == 1;
        let [before, after] = line.neighbours(at).map(|(x, rtl)| CaretRect {
            x,
            top: line.baseline - line.ascent,
            height: line.ascent + line.descent,
            rtl,
        });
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
