//! Line breaking (`docs/design.md`, Paragraph layout, step 3): greedy, at
//! UAX #14 opportunities and the dictionary breaks of Thai, Lao, Khmer,
//! and Myanmar, measuring the advances of shaped clusters. A line takes
//! the last opportunity whose content, without the white space that hangs
//! at its end, fits the width; a mandatory break ends it. A line whose
//! ends cut an item where the shaping marked a break unsafe, or inside a
//! cluster, takes those pieces reshaped, and when the reshaped content
//! does not fit, the line takes the opportunity before. A line with no
//! opportunity that fits breaks at the last grapheme boundary that does,
//! as CSS `overflow-wrap: anywhere`, after at least one grapheme cluster,
//! taking the white space after it. Opportunities inside a cluster are not
//! taken: a cluster's glyphs stay on one line. The last line a line limit
//! keeps shows the grapheme clusters from its start that fit beside the
//! ellipsis.

use std::ops::Range;

use crate::unicode::complex;
use crate::unicode::segment::{graphemes, line_breaks};

use super::StyleSpan;
use super::shaped::{Cluster, Item, Kind, Shaped, shape_range};

/// A grapheme cluster boundary.
pub(super) const GRAPHEME: u8 = 1;
/// A line break opportunity.
pub(super) const BREAK: u8 = 2;
/// A mandatory line break.
pub(super) const MANDATORY: u8 = 4;

/// The break flags of each byte offset of a paragraph's `text`, from 0 to
/// its length: its grapheme boundaries, its UAX #14 opportunities under
/// [`line_breaks`]' tailoring for Chinese or Japanese, its dictionary
/// breaks, and which breaks are mandatory. O(n) plus [`complex::breaks`]'
/// dictionary walks.
pub(super) fn flags(text: &str, chinese_or_japanese: bool) -> Vec<u8> {
    let mut flags = vec![0u8; text.len() + 1];
    for at in graphemes(text) {
        flags[at] |= GRAPHEME;
    }
    flags[text.len()] |= GRAPHEME;
    for opportunity in line_breaks(text, chinese_or_japanese) {
        flags[opportunity.offset] |= BREAK;
        if opportunity.mandatory {
            flags[opportunity.offset] |= MANDATORY;
        }
    }
    complex::breaks(text, |at| flags[at] |= BREAK);
    flags[text.len()] |= BREAK | MANDATORY;
    flags
}

/// The clusters of `shaped`, the shaping of a paragraph's items, in
/// logical order, as (item, cluster) indices from item `first`. O(c) for
/// its c clusters.
pub(super) fn order(shaped: &[Shaped], first: usize) -> Vec<(usize, usize)> {
    shaped
        .iter()
        .enumerate()
        .flat_map(|(index, shaped)| (0..shaped.clusters.len()).map(move |c| (first + index, c)))
        .collect()
}

/// A line of a paragraph, broken.
#[derive(Debug)]
pub(super) struct Broken<'a> {
    pub range: Range<usize>,
    /// The pieces of its items, in logical order.
    pub pieces: Vec<Piece<'a>>,
    /// A mandatory break or the paragraph's end ends it.
    pub hard: bool,
}

/// The part of an item on a line: a range of the clusters of its cached
/// shaping, or the part shaped again where a line cuts it unsafely.
#[derive(Debug)]
pub(super) enum Piece<'a> {
    Cached(&'a Shaped, Range<usize>),
    Reshaped(Shaped),
}

impl Piece<'_> {
    /// The shaping whose glyphs its clusters index.
    pub fn shaped(&self) -> &Shaped {
        match self {
            Piece::Cached(shaped, _) => shaped,
            Piece::Reshaped(shaped) => shaped,
        }
    }

    /// Its clusters, in logical order.
    pub fn clusters(&self) -> &[Cluster] {
        match self {
            Piece::Cached(shaped, clusters) => &shaped.clusters[clusters.clone()],
            Piece::Reshaped(shaped) => &shaped.clusters,
        }
    }
}

/// What breaking one paragraph reads.
pub(super) struct Breaker<'a> {
    pub text: &'a str,
    pub paragraph: Range<usize>,
    /// The layout's items and their shaping; `first..last` lie in the
    /// paragraph.
    pub items: &'a [Item],
    pub shaped: &'a [Shaped],
    pub first: usize,
    pub last: usize,
    /// The paragraph's clusters in logical order, as [`order`] gives them.
    pub order: &'a [(usize, usize)],
    pub spans: &'a [StyleSpan],
    /// [`flags`] of the paragraph.
    pub flags: &'a [u8],
    pub max_width: f32,
}

/// The content width of `pieces`: their advance without the white space
/// and separators that end them. O(clusters).
pub(super) fn content_width(pieces: &[Piece]) -> f32 {
    let mut width = 0.0;
    let mut content = 0.0;
    for cluster in pieces.iter().flat_map(|piece| piece.clusters()) {
        width += cluster.advance;
        if cluster.kind == Kind::Content {
            content = width;
        }
    }
    content
}

impl<'a> Breaker<'a> {
    /// The flags at byte offset `at` of the text.
    fn flag(&self, at: usize) -> u8 {
        self.flags[at - self.paragraph.start]
    }

    fn cluster(&self, (item, index): (usize, usize)) -> &Cluster {
        &self.shaped[item].clusters[index]
    }

    /// The paragraph's first `limit` lines. O(c) for its c clusters, plus
    /// the reshaping of the pieces that unsafe breaks cut: at most one
    /// piece at each end of each candidate break of a line tried, O(b × p
    /// × applied lookups) for a line with b candidates and pieces p
    /// characters long.
    pub fn lines(&self, limit: usize) -> Vec<Broken<'a>> {
        let order = self.order;
        let mut lines = Vec::new();
        let mut fits = Vec::new();
        let mut first = 0;
        while first < order.len() && lines.len() < limit {
            let start = self.cluster(order[first]).range.start;
            let end_at = |next: usize| self.cluster(order[next - 1]).range.end;
            self.candidates(order, first, &mut fits);
            let chosen = fits
                .iter()
                .rev()
                .copied()
                .find_map(|next| Some((next, self.fit(start..end_at(next), self.max_width)?)));
            let (next, pieces) = match chosen {
                Some(chosen) => chosen,
                None => self.emergency(order, first),
            };
            let end = end_at(next);
            lines.push(Broken {
                range: start..end,
                pieces,
                hard: self.flag(end) & MANDATORY != 0,
            });
            first = next;
        }
        lines
    }

    /// The opportunities a line from cluster `first` of `order` may end
    /// at, by the advances of the items' own shaping, as the index of the
    /// cluster after each, into `fits`: those whose content fits, up to
    /// the first mandatory one. O(clusters on the line).
    fn candidates(&self, order: &[(usize, usize)], first: usize, fits: &mut Vec<usize>) {
        let mut width = 0.0;
        let mut content = 0.0;
        fits.clear();
        for (k, &at) in order.iter().enumerate().skip(first) {
            let cluster = self.cluster(at);
            width += cluster.advance;
            if cluster.kind == Kind::Content {
                content = width;
            }
            if content > self.max_width {
                break;
            }
            let flag = self.flag(cluster.range.end);
            if flag & BREAK != 0 {
                fits.push(k + 1);
                if flag & MANDATORY != 0 {
                    break;
                }
            }
        }
    }

    /// The end of a line from cluster `first` that no opportunity ends:
    /// after the last grapheme boundary whose content fits, or else after
    /// the first, with the white space and a separator after it. O(clusters
    /// on the line), plus the reshaping of [`Breaker::fit`].
    fn emergency(&self, order: &[(usize, usize)], first: usize) -> (usize, Vec<Piece<'a>>) {
        let start = self.cluster(order[first]).range.start;
        let mut width = 0.0;
        let mut content = 0.0;
        let mut ends = Vec::new();
        for (k, &at) in order.iter().enumerate().skip(first) {
            let cluster = self.cluster(at);
            width += cluster.advance;
            if cluster.kind == Kind::Content {
                content = width;
            }
            if content > self.max_width && !ends.is_empty() {
                break;
            }
            if self.flag(cluster.range.end) & GRAPHEME != 0 {
                ends.push(k + 1);
                if content > self.max_width {
                    break;
                }
            }
        }
        let end_at = |next: usize| self.cluster(order[next - 1]).range.end;
        let fitting = ends
            .iter()
            .rev()
            .find_map(|&next| Some((next, self.fit(start..end_at(next), self.max_width)?)));
        let (mut next, pieces) = fitting.unwrap_or_else(|| {
            // A paragraph's last cluster ends at a grapheme boundary.
            let next = ends.first().copied().unwrap_or(order.len());
            (next, self.pieces(start..end_at(next)))
        });
        let chosen = next;
        while next < order.len() && self.cluster(order[next]).kind == Kind::Space {
            next += 1;
        }
        if next < order.len() && self.cluster(order[next]).kind == Kind::Break {
            next += 1;
        }
        if next == chosen {
            (next, pieces)
        } else {
            (next, self.pieces(start..end_at(next)))
        }
    }

    /// The pieces of the line `range` when they fit `width`: always when
    /// both ends are safe breaks, whose pieces' advances are those the
    /// candidates measured, else by the reshaped pieces' content. O(range)
    /// plus the reshaping.
    fn fit(&self, range: Range<usize>, width: f32) -> Option<Vec<Piece<'a>>> {
        let exact = self.unsafe_at(range.start) || self.unsafe_at(range.end);
        let pieces = self.pieces(range);
        (!exact || content_width(&pieces) <= width).then_some(pieces)
    }

    /// The visible part of the last line of a layout its line limit cuts,
    /// which starts at byte offset `start`, a cluster boundary: the
    /// grapheme clusters from there whose advance fits `width`, up to the
    /// paragraph's first separator, without the white space they end with;
    /// none when even the first does not fit. Returns where the hidden text
    /// starts and the visible pieces. O(c) for the paragraph's c clusters, plus
    /// [`Breaker::fit`]'s reshaping for each grapheme boundary tried.
    pub fn truncate(&self, start: usize, width: f32) -> (usize, Vec<Piece<'a>>) {
        let order = self.order;
        let first = order.partition_point(|&at| self.cluster(at).range.start < start);
        let mut advance = 0.0;
        let mut ends = Vec::new();
        for (k, &at) in order.iter().enumerate().skip(first) {
            let cluster = self.cluster(at);
            advance += cluster.advance;
            if cluster.kind == Kind::Break || advance > width {
                break;
            }
            if self.flag(cluster.range.end) & GRAPHEME != 0 {
                ends.push(k + 1);
            }
        }
        for mut next in ends.into_iter().rev() {
            while next > first && self.cluster(order[next - 1]).kind == Kind::Space {
                next -= 1;
            }
            if next == first {
                break;
            }
            let end = self.cluster(order[next - 1]).range.end;
            if let Some(pieces) = self.fit(start..end, width) {
                return (end, pieces);
            }
        }
        (start, Vec::new())
    }

    /// Whether a line break at byte offset `at` cuts an item where its
    /// shaping is not safe to break: inside a cluster, or before one the
    /// shaping marked. O(log items + log clusters).
    fn unsafe_at(&self, at: usize) -> bool {
        let items = &self.items[self.first..self.last];
        let index = self.first + items.partition_point(|item| item.range.end <= at);
        index < self.last && self.items[index].range.start < at && self.unsafe_in(index, at)
    }

    /// [`Breaker::unsafe_at`] for `at` inside item `index`. O(log
    /// clusters).
    fn unsafe_in(&self, index: usize, at: usize) -> bool {
        let clusters = &self.shaped[index].clusters;
        match clusters.binary_search_by_key(&at, |c| c.range.start) {
            Ok(found) => clusters[found].unsafe_before,
            Err(_) => true,
        }
    }

    /// The pieces of the items over `range`, in logical order: the
    /// clusters of an item's shaping over the piece where both of its cuts
    /// are safe, or else the piece reshaped. O(items × log clusters) plus
    /// the reshaping.
    pub fn pieces(&self, range: Range<usize>) -> Vec<Piece<'a>> {
        let items = &self.items[self.first..self.last];
        let mut index = self.first + items.partition_point(|item| item.range.end <= range.start);
        let mut pieces = Vec::new();
        while index < self.last && self.items[index].range.start < range.end {
            let item = &self.items[index];
            let piece = item.range.start.max(range.start)..item.range.end.min(range.end);
            let whole = &self.shaped[index];
            let cut = |at: usize| {
                at != item.range.start && at != item.range.end && self.unsafe_in(index, at)
            };
            pieces.push(if cut(piece.start) || cut(piece.end) {
                let style = &self.spans[item.span].style;
                Piece::Reshaped(shape_range(
                    self.text,
                    &self.paragraph,
                    index,
                    item,
                    style,
                    piece,
                ))
            } else {
                let clusters = &whole.clusters;
                let first = clusters.partition_point(|c| c.range.start < piece.start);
                let last = clusters.partition_point(|c| c.range.start < piece.end);
                Piece::Cached(whole, first..last)
            });
            index += 1;
        }
        pieces
    }
}
