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
//! taking the white space that hangs after it. Opportunities inside a
//! cluster are not taken: a cluster's glyphs stay on one line. The last
//! line a line limit keeps shows the grapheme clusters from its start
//! that fit beside the ellipsis.

use std::ops::Range;
use std::sync::Arc;

use crate::unicode::complex;
use crate::unicode::segment::{graphemes, line_breaks};

use super::StyleSpan;
use super::shaped::{Cluster, Item, Kind, Shaped, is_space, shape_range};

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
pub(super) fn order(shaped: &[Arc<Shaped>], first: usize) -> Vec<(usize, usize)> {
    shaped
        .iter()
        .enumerate()
        .flat_map(|(index, shaped)| (0..shaped.clusters.len()).map(move |c| (first + index, c)))
        .collect()
}

/// What breaking a paragraph reads of its clusters in order, by index in
/// the order, which stays the same at every width: the advance before
/// each; the farthest content reached before each, the advance up to the
/// end of the last content cluster before it, kept rising; the last index
/// at or before each that a line may end at, after a cluster that ends at
/// a break opportunity, else 0; and the first index at or after each that
/// a mandatory break ends a line at, else the count. Past a line's start,
/// the content reached is the larger of the line's own and that reached
/// before the line, which lies beyond the start only after a negative
/// advance, which positioning can give.
#[derive(Clone, Debug, Default)]
pub(super) struct Reach {
    x: Vec<f64>,
    content: Vec<f64>,
    breaks: Vec<usize>,
    mandatory: Vec<usize>,
}

impl Reach {
    /// The reach of the paragraph whose clusters `order` takes from
    /// `shaped`, with the break `flags` of its text from byte offset
    /// `start`. O(c) for its c clusters.
    pub fn new(
        shaped: &[Arc<Shaped>],
        order: &[(usize, usize)],
        flags: &[u8],
        start: usize,
    ) -> Reach {
        let count = order.len();
        let mut reach = Reach {
            x: Vec::with_capacity(count + 1),
            content: Vec::with_capacity(count + 1),
            breaks: Vec::with_capacity(count + 1),
            mandatory: vec![count; count + 1],
        };
        let (mut x, mut content, mut last) = (0.0f64, 0.0f64, 0usize);
        reach.x.push(x);
        reach.content.push(content);
        reach.breaks.push(last);
        for (k, &(item, index)) in order.iter().enumerate() {
            let cluster = &shaped[item].clusters[index];
            x += f64::from(cluster.advance);
            if cluster.kind == Kind::Content {
                content = content.max(x);
            }
            let flag = flags[cluster.range.end - start];
            if flag & BREAK != 0 {
                last = k + 1;
            }
            reach.x.push(x);
            reach.content.push(content);
            reach.breaks.push(last);
            if flag & MANDATORY != 0 {
                reach.mandatory[k + 1] = k + 1;
            }
        }
        for k in (0..count).rev() {
            reach.mandatory[k] = reach.mandatory[k].min(reach.mandatory[k + 1]);
        }
        reach
    }

    /// The farthest end, past `first`, of a line from cluster `first`
    /// whose content, without the white space and separators that end
    /// it, fits `width`; `first` when none does. None when the content
    /// reached before the line lies more than `width` past its start,
    /// where the content reached past it cannot tell whether the line's
    /// own fits; otherwise the line's own fits exactly where the content
    /// reached does. O(log c).
    fn fits(&self, first: usize, width: f32) -> Option<usize> {
        let base = self.x[first];
        let width = f64::from(width);
        if self.content[first] - base > width {
            return None;
        }
        let ends = &self.content[first + 1..];
        Some(first + ends.partition_point(|&content| content - base <= width))
    }
}

/// A line of a paragraph, broken.
#[derive(Debug)]
pub(super) struct Broken {
    pub range: Range<usize>,
    /// The pieces of its items, in logical order, in the pieces of the
    /// breaking.
    pub pieces: Range<usize>,
    /// A mandatory break or the paragraph's end ends it.
    pub hard: bool,
}

/// The part of an item on a line: a range of the clusters of a shaping,
/// the item's own, which the layout keeps, or the part shaped again where
/// a line cuts the item unsafely.
#[derive(Clone, Debug)]
pub(super) struct Piece {
    pub shaped: Arc<Shaped>,
    pub clusters: Range<usize>,
}

impl Piece {
    /// The whole of `shaped`. O(1).
    pub fn whole(shaped: Shaped) -> Piece {
        let clusters = 0..shaped.clusters.len();
        Piece {
            shaped: Arc::new(shaped),
            clusters,
        }
    }

    /// Its clusters, in logical order.
    pub fn clusters(&self) -> &[Cluster] {
        &self.shaped.clusters[self.clusters.clone()]
    }
}

/// What breaking one paragraph reads.
pub(super) struct Breaker<'a> {
    pub text: &'a str,
    /// The paragraph's range in the text, and its embedding level.
    pub paragraph: Range<usize>,
    pub level: u8,
    /// The layout's items and their shaping.
    pub items: &'a [Item],
    pub shaped: &'a [Arc<Shaped>],
    /// The paragraph's clusters in logical order, as [`order`] gives them,
    /// and their [`Reach`].
    pub order: &'a [(usize, usize)],
    pub reach: &'a Reach,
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

    /// The paragraph's first `limit` lines. Each line takes the last
    /// opportunity, up to the first mandatory one, whose content fits by
    /// the [`Reach`]'s sums of the items' own advances, trying earlier
    /// ones while the reshaping at an unsafe end does not fit, else the
    /// [`Breaker::emergency`] end. O(l × log c + p) for its l lines, its c
    /// clusters, and the p pieces pushed, plus, for each candidate break
    /// tried at an unsafe end, its line's content, O(clusters on the
    /// line), and the reshaping of at most one piece at each end, O(b × n
    /// × applied lookups) for a line with b candidates and pieces n
    /// characters long; and the walks of the emergency ends and of the
    /// lines [`Reach::fits`] cannot measure.
    pub fn lines(&self, limit: usize, out: &mut Vec<Piece>) -> Vec<Broken> {
        let (order, reach) = (self.order, self.reach);
        let mut lines = Vec::new();
        let mut first = 0;
        while first < order.len() && lines.len() < limit {
            let start = self.cluster(order[first]).range.start;
            let end_at = |next: usize| self.cluster(order[next - 1]).range.end;
            let mandatory = reach.mandatory[first + 1];
            let bound = match reach.fits(first, self.max_width) {
                Some(end) => end.min(mandatory),
                None => self.walk(first, mandatory),
            };
            let mut candidate = reach.breaks[bound];
            let mut chosen = None;
            while candidate > first {
                if let Some(pieces) = self.fit(first, candidate, self.max_width, out) {
                    chosen = Some((candidate, pieces));
                    break;
                }
                candidate = reach.breaks[candidate - 1];
            }
            let (next, pieces) = match chosen {
                Some(chosen) => chosen,
                None => self.emergency(order, first, out),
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

    /// The farthest end, up to `last`, of a line from cluster `first` whose
    /// own content fits, measured cluster by cluster, for a line the
    /// [`Reach`] cannot measure; `first` when none does. O(k) for the k
    /// clusters from `first` to the first whose content overflows, or to
    /// `last`.
    fn walk(&self, first: usize, last: usize) -> usize {
        let width = f64::from(self.max_width);
        let (mut x, mut content) = (0.0f64, 0.0f64);
        for (k, &at) in self.order[first..last].iter().enumerate() {
            let cluster = self.cluster(at);
            x += f64::from(cluster.advance);
            if cluster.kind == Kind::Content {
                content = content.max(x);
            }
            if content > width {
                return first + k;
            }
        }
        last
    }

    /// The end of a line from cluster `first` that no opportunity ends:
    /// after the last grapheme boundary whose content fits, or else after
    /// the first, with the white space that hangs and a separator after
    /// it, its pieces pushed to `out`. O(k × e) for the k clusters it walks
    /// and the e grapheme boundaries it tries, plus the reshaping of
    /// [`Breaker::fit`].
    fn emergency(
        &self,
        order: &[(usize, usize)],
        first: usize,
        out: &mut Vec<Piece>,
    ) -> (usize, Range<usize>) {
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
        let fitting = ends
            .iter()
            .rev()
            .find_map(|&next| Some((next, self.fit(first, next, self.max_width, out)?)));
        let (mut next, pieces) = fitting.unwrap_or_else(|| {
            // A paragraph's last cluster ends at a grapheme boundary.
            let next = ends.first().copied().unwrap_or(order.len());
            (next, self.pieces(first, next, out))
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
            out.truncate(pieces.start);
            (next, self.pieces(first, next, out))
        }
    }

    /// The pieces of the line of clusters `first..next` of the order when
    /// they fit `width`: always when both ends are safe breaks, whose
    /// pieces' advances are those the candidates measured, else by the
    /// reshaped pieces' content; the pieces are pushed to `out`. O(items
    /// on the line) plus the reshaping and its content's clusters.
    fn fit(
        &self,
        first: usize,
        next: usize,
        width: f32,
        out: &mut Vec<Piece>,
    ) -> Option<Range<usize>> {
        let exact = self.unsafe_before(first) || self.unsafe_before(next);
        let pieces = self.pieces(first, next, out);
        if !exact || content_width(&out[pieces.clone()]) <= width {
            Some(pieces)
        } else {
            out.truncate(pieces.start);
            None
        }
    }

    /// The visible part of the last line of a layout its line limit cuts,
    /// which starts at byte offset `start`, a cluster boundary: the
    /// grapheme clusters from there whose advance fits `width`, up to the
    /// paragraph's first separator, without the white space they end with;
    /// none when even the first does not fit; the white space is that of
    /// its characters ([`is_space`]), hanging or not. Returns where the
    /// hidden text starts and the visible pieces, pushed to `out`.
    /// O(log c + k × t) for the paragraph's c clusters, the k clusters
    /// from `start` to the first that does not fit or separates, and the
    /// t grapheme boundaries tried, plus [`Breaker::fit`]'s reshaping for
    /// each.
    pub fn truncate(
        &self,
        start: usize,
        width: f32,
        out: &mut Vec<Piece>,
    ) -> (usize, Range<usize>) {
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
            while next > first && self.white_space(order[next - 1]) {
                next -= 1;
            }
            if next == first {
                break;
            }
            let end = self.cluster(order[next - 1]).range.end;
            if let Some(pieces) = self.fit(first, next, width, out) {
                return (end, pieces);
            }
        }
        (start, out.len()..out.len())
    }

    /// Whether the cluster at `at` holds only white space ([`is_space`]).
    /// O(cluster).
    fn white_space(&self, at: (usize, usize)) -> bool {
        let cluster = self.cluster(at);
        self.text[cluster.range.clone()].chars().all(is_space)
    }

    /// Whether a line break before cluster `k` of the order cuts an item
    /// where its shaping is not safe to break: inside it, before a cluster
    /// the shaping marked. O(1).
    fn unsafe_before(&self, k: usize) -> bool {
        let order = self.order;
        0 < k
            && k < order.len()
            && order[k - 1].0 == order[k].0
            && self.cluster(order[k]).unsafe_before
    }

    /// The pieces of the items over clusters `first..next` of the order,
    /// in logical order: the clusters of an item's shaping where both of
    /// the piece's cuts are safe, or else the piece reshaped, pushed to
    /// `out`. O(items on the line) plus the reshaping.
    pub fn pieces(&self, first: usize, next: usize, out: &mut Vec<Piece>) -> Range<usize> {
        let (start, end) = (self.order[first], self.order[next - 1]);
        let base = out.len();
        let pieces = out;
        for index in start.0..=end.0 {
            let whole = &self.shaped[index];
            let clusters = &whole.clusters;
            let from = if index == start.0 { start.1 } else { 0 };
            let to = if index == end.0 {
                end.1 + 1
            } else {
                clusters.len()
            };
            let cut = (from > 0 && clusters[from].unsafe_before)
                || (to < clusters.len() && clusters[to].unsafe_before);
            pieces.push(if cut {
                let item = &self.items[index];
                let style = &self.spans[item.span].style;
                let range = clusters[from].range.start..clusters[to - 1].range.end;
                Piece::whole(shape_range(
                    self.text,
                    &self.paragraph,
                    self.level,
                    index,
                    item,
                    style,
                    range,
                ))
            } else {
                Piece {
                    shaped: whole.clone(),
                    clusters: from..to,
                }
            });
        }
        base..pieces.len()
    }
}
