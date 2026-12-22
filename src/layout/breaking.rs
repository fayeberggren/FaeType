//! Line breaking (`docs/design.md`, Paragraph layout, step 3): greedy, at
//! UAX #14 opportunities and the dictionary breaks of Thai, Lao, Khmer,
//! and Myanmar, measuring the advances of shaped clusters. A line takes
//! the last opportunity whose content, without the white space that hangs
//! at its end, fits the width; a mandatory break ends it. A line whose
//! ends cut an item where the shaping marked a break unsafe takes those
//! pieces reshaped, and their content, narrower or wider than the items'
//! own, decides ([`Breaker::last_fitting`]). Whatever measures a line, its
//! paragraph's sums or its pieces, gives the same content, as cluster
//! advances lie on a grid whose sums in `f64` are exact. A line with no
//! opportunity that fits breaks after the last cluster that does, as CSS
//! `overflow-wrap: anywhere`, after at least one, taking the white space
//! that hangs after it. Opportunities inside a cluster are not taken: a
//! cluster's glyphs stay on one line, and a cluster holds whole grapheme
//! clusters, inside which CSS allows no break (CSS Text 3, 5.5). The last
//! line a line limit keeps shows the clusters from its start that fit
//! beside the ellipsis.

use std::borrow::Cow;
use std::ops::Range;
use std::sync::Arc;

use crate::shape::cache::ShapeCache;
use crate::shape::unicode::is_default_ignorable;
use crate::unicode::complex;
use crate::unicode::props::{self, LineBreak};
use crate::unicode::segment::{graphemes, line_breaks};

use super::shaped::{Cluster, Kind, Shaped, Source, is_space, shape_range};
use super::tabs::TabStops;

/// A grapheme cluster boundary.
pub(super) const GRAPHEME: u8 = 1;
/// A line break opportunity.
pub(super) const BREAK: u8 = 2;
/// A mandatory line break.
pub(super) const MANDATORY: u8 = 4;

/// The break flags of each byte offset of a paragraph's `text`, from 0 to
/// its length: its grapheme boundaries, its UAX #14 opportunities under
/// [`line_breaks`]' tailoring for Chinese or Japanese, its dictionary
/// breaks, and which breaks are mandatory. A soft hyphen, with the marks on
/// it (LB9), gives none after it, as with CSS `hyphens: none`: a word that
/// broke there would need the hyphen it stands for. O(n) plus
/// [`complex::breaks`]' dictionary walks.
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
    for (at, hyphen) in text.match_indices('\u{ad}') {
        let after = at + hyphen.len();
        let class = |c: &char| props::get(*c).line_break;
        let mark = |c: &char| matches!(class(c), LineBreak::CM | LineBreak::ZWJ);
        let marks = text[after..].chars().take_while(mark);
        flags[after + marks.map(char::len_utf8).sum::<usize>()] &= !BREAK;
    }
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
/// a break opportunity, else 0, and the first after each, up to the count,
/// which is one; and whether a line break before each cuts an item where its
/// shaping is not safe to break.
/// The tabs, whose advances depend on where on a line they stand, count as
/// 0.
#[derive(Clone, Debug, Default)]
pub(super) struct Reach {
    x: Vec<f64>,
    content: Vec<f64>,
    breaks: Vec<usize>,
    next_break: Vec<usize>,
    /// One past the last cluster before each that shows ([`shows`]) or
    /// reaches farther than the content before it, or 0.
    shown: Vec<usize>,
    unsafe_before: Vec<bool>,
    /// The indices that a mandatory break ends a line at, in order, the last
    /// of them the count.
    mandatory: Vec<usize>,
    /// The indices of the tabs, in order.
    tabs: Vec<usize>,
}

impl Reach {
    /// The reach of the paragraph whose clusters `order` takes from
    /// `shaped`, with the break `flags` of its text from byte offset
    /// `start` of `text`. O(c) for its c clusters.
    pub fn new(
        text: &str,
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
            next_break: vec![count + 1; count + 1],
            shown: Vec::with_capacity(count + 1),
            unsafe_before: Vec::with_capacity(count + 1),
            mandatory: Vec::new(),
            tabs: Vec::new(),
        };
        let (mut x, mut content) = (0.0f64, 0.0f64);
        let (mut last, mut shown) = (0usize, 0usize);
        reach.x.push(x);
        reach.content.push(content);
        reach.breaks.push(last);
        reach.shown.push(shown);
        for (k, &(item, index)) in order.iter().enumerate() {
            let cluster = &shaped[item].clusters[index];
            // A line break between two items is safe.
            reach.unsafe_before.push(index > 0 && cluster.unsafe_before);
            x += f64::from(cluster.advance);
            if !cluster.kind.hangs() {
                if x > content || shows(text, cluster) {
                    shown = k + 1;
                }
                content = content.max(x);
            }
            if cluster.kind == Kind::Tab {
                reach.tabs.push(k);
            }
            let flag = flags[cluster.range.end - start];
            if flag & BREAK != 0 {
                reach.next_break[last..=k].fill(k + 1);
                last = k + 1;
            }
            reach.x.push(x);
            reach.content.push(content);
            reach.breaks.push(last);
            reach.shown.push(shown);
            if flag & MANDATORY != 0 {
                reach.mandatory.push(k + 1);
            }
        }
        reach.unsafe_before.push(false);
        reach
    }

    /// Where the first mandatory break after cluster `first` ends a line.
    /// O(log m) for m of them.
    fn stop(&self, first: usize) -> usize {
        self.mandatory[self.mandatory.partition_point(|&end| end <= first)]
    }

    /// The first tab from cluster `first` on, or the count of clusters.
    /// O(log t) for t tabs.
    fn tab(&self, first: usize) -> usize {
        let next = self.tabs.partition_point(|&tab| tab < first);
        self.tabs.get(next).copied().unwrap_or(self.x.len() - 1)
    }
}

/// Whether `cluster`, of `text`, has a character that shaping does not hide.
/// O(cluster).
fn shows(text: &str, cluster: &Cluster) -> bool {
    let mut chars = text[cluster.range.clone()].chars();
    chars.any(|c| !is_default_ignorable(u32::from(c)))
}

/// The ends that a line may take, from its first cluster in the order, and
/// the content reached at each, which never falls from one to the next: how
/// far past `base` the line's clusters reach by their items' own advances
/// and to its tab stops, without the white space and separators that end
/// them. Two ends are alike when nothing between them shows, and only the
/// last of such ends a line.
struct Ends<'a> {
    first: usize,
    base: f64,
    /// By end, from the line's start itself.
    content: Cow<'a, [f64]>,
    /// By end, one past the last cluster before it, by its index in the
    /// order, that shows or adds to the content.
    shown: Cow<'a, [usize]>,
}

impl Ends<'_> {
    /// The last end whose content fits `width`, or the start. O(log e) for e
    /// ends.
    fn fitting(&self, width: f64) -> usize {
        let fits = |&content: &f64| content - self.base <= width;
        self.first + self.content.partition_point(fits).saturating_sub(1)
    }

    /// The last end alike to `end`. O(log d) for its distance d.
    fn alike(&self, end: usize) -> usize {
        let shown = &self.shown[end - self.first..];
        end - 1 + leading(shown, |&other| other <= shown[0])
    }

    /// The last end before `end` that is not alike to it, or the start. O(1).
    fn before(&self, end: usize) -> usize {
        let shown = self.shown[end - self.first];
        shown.saturating_sub(1).max(self.first)
    }

    /// The content of `end`. O(1).
    fn content(&self, end: usize) -> f64 {
        (self.content[end - self.first] - self.base).max(0.0)
    }
}

/// How many of `sorted`'s elements `keep` holds for, which it does for the
/// first and for none after one it does not. O(log d) for d of them.
fn leading<T>(sorted: &[T], keep: impl Fn(&T) -> bool) -> usize {
    let mut end = 1;
    while end < sorted.len() && keep(&sorted[end]) {
        end *= 2;
    }
    let known = end / 2 + 1;
    known + sorted[known..end.min(sorted.len())].partition_point(keep)
}

/// Where a line may end.
#[derive(Clone, Copy)]
enum At {
    /// At a break opportunity.
    Opportunity,
    /// After any cluster.
    Anywhere,
    /// After any cluster but white space and separators, for an ellipsis of
    /// the given advance to follow it.
    Ellipsis(f64),
}

/// A line of a paragraph, broken.
#[derive(Debug)]
pub(super) struct Broken {
    pub range: Range<usize>,
    /// The width its end needs, [`Breaker::fit`]'s.
    pub room: f64,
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

    /// Its advance in pixels. O(1).
    pub fn advance(&self) -> f64 {
        let x = &self.shaped.cluster_x;
        x[self.clusters.end] - x[self.clusters.start]
    }

    /// Whether it is a tab, which is a piece alone. O(1).
    pub fn is_tab(&self) -> bool {
        self.shaped.is_tab()
    }
}

/// What breaking one paragraph reads, and the cache it shapes pieces
/// through.
pub(super) struct Breaker<'a> {
    pub cache: &'a mut ShapeCache,
    pub source: Source<'a>,
    /// The shaping of the layout's items.
    pub shaped: &'a [Arc<Shaped>],
    /// The paragraph's clusters in logical order, as [`order`] gives them,
    /// and their [`Reach`].
    pub order: &'a [(usize, usize)],
    pub reach: &'a Reach,
    pub tabs: TabStops,
    pub max_width: f64,
    /// How many more clusters [`Breaker::fit`] and [`Breaker::ends`] may
    /// measure one by one, from [`WORK`] times the paragraph's.
    pub work: usize,
    /// The pieces of an end tried past one that fits.
    spare: Vec<Piece>,
}

/// How many clusters breaking a paragraph measures one by one, for each it
/// has, before lines end where the items' own advances alone put them.
const WORK: usize = 32;

/// The content of `pieces`: how far from their start those of their
/// clusters reach that do not hang at a line's end. O(clusters).
fn measure(pieces: &[Piece]) -> f64 {
    let (mut x, mut content) = (0.0f64, 0.0f64);
    for cluster in pieces.iter().flat_map(|piece| piece.clusters()) {
        x += f64::from(cluster.advance);
        if !cluster.kind.hangs() {
            content = content.max(x);
        }
    }
    content
}

impl<'a> Breaker<'a> {
    /// The breaker of the paragraph `source`, whose clusters `order` takes
    /// from `shaped`, with their `reach`, into lines with `tabs` and
    /// `max_width` wide, not negative, shaping through `cache`. O(1).
    pub fn new(
        cache: &'a mut ShapeCache,
        source: Source<'a>,
        shaped: &'a [Arc<Shaped>],
        (order, reach): (&'a [(usize, usize)], &'a Reach),
        tabs: TabStops,
        max_width: f32,
    ) -> Breaker<'a> {
        Breaker {
            cache,
            source,
            shaped,
            order,
            reach,
            tabs,
            max_width: f64::from(max_width),
            work: WORK * order.len(),
            spare: Vec::new(),
        }
    }

    fn cluster(&self, (item, index): (usize, usize)) -> &'a Cluster {
        &self.shaped[item].clusters[index]
    }

    /// The line from cluster `first` of the order, one of its c, with its
    /// pieces, in logical order, put in `out`, whatever it held; and the
    /// cluster that starts the next line. It ends at the last opportunity
    /// that fits, else after the last cluster that does, else after the
    /// first and what hangs after it. O(log c + p) for its p pieces, plus
    /// O(e) for the e ends [`Breaker::ends`] sums where the line holds a
    /// tab or starts after a negative advance, and [`Breaker::fit`]'s
    /// shaping and measuring of each end tried that cuts an item unsafely,
    /// or whose line's start does. Over a paragraph's lines that is O(c)
    /// clusters measured, and their characters shaped, for any text and
    /// font.
    pub fn line(&mut self, first: usize, out: &mut Vec<Piece>) -> (usize, Broken) {
        let ends = self.ends(first);
        let (next, room) = self
            .last_fitting(&ends, At::Opportunity, out)
            .or_else(|| self.last_fitting(&ends, At::Anywhere, out))
            .unwrap_or_else(|| {
                let next = ends.alike(first + 1);
                self.pieces(first, next, out);
                (next, measure(out).max(self.max_width))
            });
        let start = self.cluster(self.order[first]).range.start;
        let end = self.cluster(self.order[next - 1]).range.end;
        let broken = Broken {
            range: start..end,
            room,
            hard: self.source.flag(end) & MANDATORY != 0,
        };
        (next, broken)
    }

    /// The farthest content of an end that is tried, past the first
    /// cluster's: twice the width, or the width once `work` is spent.
    fn most(&self) -> f64 {
        self.max_width * if self.work > 0 { 2.0 } else { 1.0 }
    }

    /// The ends a line from cluster `first` may take, up to the first
    /// mandatory break. The [`Reach`] gives their content, O(log m + log t)
    /// for m mandatory breaks and t tabs, except past a tab, and where a
    /// negative advance leaves the content reached before the line past its
    /// start. Where such an end may be tried, one running sum gives the
    /// content, up to the farthest end tried, O(e) for these e ends.
    fn ends(&mut self, first: usize) -> Ends<'a> {
        let reach = self.reach;
        let last = reach.stop(first);
        let (base, content) = (reach.x[first], &reach.content);
        let mut most = self.most();
        let tab = reach.tab(first).min(last);
        let beyond = content[tab] > (base + most).max(content[first + 1]);
        if content[first] <= base && (tab == last || beyond) {
            return Ends {
                first,
                base,
                content: Cow::Borrowed(&content[first..=tab]),
                shown: Cow::Borrowed(&reach.shown[first..=tab]),
            };
        }
        let (mut content, mut shown) = (vec![0.0f64], vec![0usize]);
        let (mut x, mut reached, mut last_shown) = (0.0f64, 0.0f64, 0usize);
        for &at in &self.order[first..last] {
            let cluster = self.cluster(at);
            x += f64::from(match cluster.kind {
                Kind::Tab => self.tabs.advance(x),
                _ => cluster.advance,
            });
            if !cluster.kind.hangs() {
                if x > reached || shows(self.source.text, cluster) {
                    last_shown = first + content.len();
                }
                reached = reached.max(x);
            }
            if content.len() == 1 {
                most = most.max(reached);
            } else if reached > most {
                break;
            }
            content.push(reached);
            shown.push(last_shown);
        }
        self.work = self.work.saturating_sub(content.len());
        Ends {
            first,
            base: 0.0,
            content: Cow::Owned(content),
            shown: Cow::Owned(shown),
        }
    }

    /// The last end `at` allows whose line fits the width, with the width
    /// it needs ([`Breaker::fit`]) and its pieces put in `out`; none when
    /// none fits. The search starts at the last end that fits by the items'
    /// own advances. A piece shaped again at an unsafe cut can be wider, so
    /// where that end does not fit, the first before it that does is the
    /// one; or narrower, so where it does, or there is none, the ends after
    /// it are tried until one does not fit. O(log c) and [`Breaker::fit`]
    /// for each end tried.
    fn last_fitting(&mut self, ends: &Ends, at: At, out: &mut Vec<Piece>) -> Option<(usize, f64)> {
        let mark = match at {
            At::Ellipsis(advance) => advance,
            At::Opportunity | At::Anywhere => 0.0,
        };
        let fitting = ends.fitting(self.max_width - mark);
        let start = self.allowed(ends, at, fitting);
        let mut end = start;
        let mut found = loop {
            if end == ends.first {
                break None;
            }
            if let Some(room) = self.fit(ends, end, mark, out) {
                break Some((end, room));
            }
            end = self.allowed(ends, at, ends.before(end));
        };
        if end != start {
            return found;
        }
        let mut next = self.next(ends, at, fitting);
        while let Some(end) = next {
            let mut spare = std::mem::take(&mut self.spare);
            let room = self.fit(ends, end, mark, &mut spare);
            if room.is_some() {
                std::mem::swap(out, &mut spare);
            }
            self.spare = spare;
            let Some(room) = room else {
                break;
            };
            found = Some((end, room));
            next = self.next(ends, at, end);
        }
        found
    }

    /// The last end up to `end` that `at` allows, or the line's start. O(1),
    /// or for an ellipsis O(w) for the w clusters of white space before it.
    fn allowed(&self, ends: &Ends, at: At, end: usize) -> usize {
        match at {
            At::Opportunity => self.reach.breaks[end].max(ends.first),
            At::Anywhere => end,
            At::Ellipsis(_) => {
                let line = &self.order[ends.first..end];
                let shown = line.iter().rposition(|&at| !self.white_space(at));
                shown.map_or(ends.first, |last| ends.first + last + 1)
            }
        }
    }

    /// The end `at` allows after `end`, the last alike to the first, past
    /// what fits by the items' own advances: none where they alone give its
    /// line's content ([`Breaker::cuts`]), or it is past the farthest tried.
    /// O(log d) for its distance d, or for an ellipsis O(d).
    fn next(&self, ends: &Ends, at: At, end: usize) -> Option<usize> {
        let last = ends.first + ends.content.len() - 1;
        let after = match at {
            At::Opportunity => self.reach.next_break[end],
            At::Anywhere => end + 1,
            At::Ellipsis(_) => {
                let rest = &self.order[end..last];
                end + 1 + rest.iter().take_while(|&&at| self.white_space(at)).count()
            }
        };
        if after > last || ends.content(after) > self.most() {
            return None;
        }
        let next = self.allowed(ends, at, ends.alike(after));
        self.cuts(ends.first, next).then_some(next)
    }

    /// Whether the line from cluster `first` to `end` cuts an item where its
    /// shaping is not safe to break. O(1).
    fn cuts(&self, first: usize, end: usize) -> bool {
        self.reach.unsafe_before[first] || self.reach.unsafe_before[end]
    }

    /// Whether the line from the start of `ends` to `end`, with `mark`
    /// pixels after it, fits the width; if so its pieces, put in `out`, and
    /// the width it needs to end there: at least its content by the items'
    /// own advances, by which the search that finds the end starts, so in
    /// any width from that to this one the line ends at `end` too. O(1)
    /// where it does not, else O(p) for its p pieces, tabs or not; where an
    /// end cuts an item unsafely, always that, the shaping of the pieces
    /// cut, and the measuring of the line's clusters, until `work` is spent
    /// and the items' own advances decide.
    fn fit(&mut self, ends: &Ends, end: usize, mark: f64, out: &mut Vec<Piece>) -> Option<f64> {
        let first = ends.first;
        let own = ends.content(end) + mark;
        let safe = !self.cuts(first, end);
        if safe || self.work == 0 {
            return (own <= self.max_width).then(|| {
                self.pieces(first, end, out);
                if safe { own } else { self.max_width }
            });
        }
        self.work = self.work.saturating_sub(end - first);
        self.pieces(first, end, out);
        let content = measure(out) + mark;
        (content <= self.max_width).then(|| content.max(own).min(self.max_width))
    }

    /// The last line of a layout its line limit cuts, which starts at byte
    /// offset `start`, a cluster boundary: the clusters from there that fit
    /// the width with `ellipsis` after them, up to the paragraph's first
    /// separator, without the white space they end with, that of its
    /// characters ([`is_space`]), hanging or not; none when even the first
    /// does not fit. Then the ellipsis, which stands for the text after
    /// them, so the line runs to the text's end. Its pieces are put in
    /// `out`. O(log c) for the paragraph's c clusters, plus
    /// [`Breaker::last_fitting`].
    pub fn truncate(&mut self, start: usize, mut ellipsis: Shaped, out: &mut Vec<Piece>) -> Broken {
        let order = self.order;
        let mark = f64::from(ellipsis.clusters[0].advance);
        let first = order.partition_point(|&at| self.cluster(at).range.start < start);
        let ends = self.ends(first);
        let shown = self.last_fitting(&ends, At::Ellipsis(mark), out);
        let (cut, room) = match shown {
            Some((next, room)) => (self.cluster(order[next - 1]).range.end, room),
            None => {
                out.clear();
                (start, mark)
            }
        };
        let end = self.source.text.len();
        ellipsis.clusters[0].range = cut..end;
        out.push(Piece::whole(ellipsis));
        Broken {
            range: start..end,
            room,
            hard: true,
        }
    }

    /// Whether the cluster at `at` is a separator or holds only white space
    /// ([`is_space`]). O(cluster).
    fn white_space(&self, at: (usize, usize)) -> bool {
        let cluster = self.cluster(at);
        let text = &self.source.text[cluster.range.clone()];
        cluster.kind == Kind::Break || text.chars().all(is_space)
    }

    /// Puts in `out`, whatever it held, the pieces of the items over
    /// clusters `first..next` of the order, in logical order: the clusters
    /// of an item's shaping where both of the piece's cuts are safe, or else
    /// the piece reshaped, and each tab advancing to its stop. O(items on
    /// the line) plus the reshaping.
    fn pieces(&mut self, first: usize, next: usize, out: &mut Vec<Piece>) {
        out.clear();
        let shaped = self.shaped;
        let (start, end) = (self.order[first], self.order[next - 1]);
        let mut x = 0.0f64;
        for (index, whole) in (start.0..).zip(&shaped[start.0..=end.0]) {
            let clusters = &whole.clusters;
            let from = if index == start.0 { start.1 } else { 0 };
            let to = if index == end.0 {
                end.1 + 1
            } else {
                clusters.len()
            };
            let cut = (from > 0 && clusters[from].unsafe_before)
                || (to < clusters.len() && clusters[to].unsafe_before);
            let piece = if whole.is_tab() {
                Piece::whole(whole.advanced(self.tabs.advance(x)))
            } else if cut {
                let range = clusters[from].range.start..clusters[to - 1].range.end;
                Piece::whole(shape_range(self.cache, &self.source, &whole.item, range))
            } else {
                Piece {
                    shaped: whole.clone(),
                    clusters: from..to,
                }
            };
            x += piece.advance();
            out.push(piece);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::face::{Face, FaceInstance};
    use crate::layout::{Align, Decoration, Faces, ParagraphLayout, Style, StyleSpan};
    use crate::test_data::not_run;
    use crate::test_fonts;

    /// `text`, of one bidi paragraph, in `face` at `size`, unwrapped.
    fn lay(cache: &mut ShapeCache, text: &str, face: &FaceInstance, size: f32) -> ParagraphLayout {
        let spans = [StyleSpan {
            range: 0..text.len(),
            style: Style {
                faces: Faces::Chain(vec![face.clone()]),
                size,
                features: Vec::new(),
                language: String::new(),
                color: [0.0, 0.0, 0.0, 1.0],
                decoration: Decoration::default(),
            },
        }];
        ParagraphLayout::new(cache, text, &spans, f32::INFINITY, None, None, Align::Start)
    }

    /// Breaks the paragraph of `layout` into lines `max_width` wide.
    fn breaker<'a>(
        cache: &'a mut ShapeCache,
        layout: &'a ParagraphLayout,
        max_width: f32,
    ) -> Breaker<'a> {
        let paragraph = &layout.paragraphs[0];
        let source = Source {
            text: &layout.text,
            spans: &layout.spans,
            paragraph: paragraph.range.clone(),
            level: paragraph.bidi.level,
            flags: &paragraph.flags,
        };
        let clusters = (&paragraph.order[..], &paragraph.reach);
        let (shaped, tabs) = (&layout.shaped, layout.tabs);
        Breaker::new(cache, source, shaped, clusters, tabs, max_width)
    }

    /// The lines `breaker` breaks its paragraph into: where each ends in
    /// the order, and the width it needs.
    fn lines(breaker: &mut Breaker) -> Vec<(usize, f64)> {
        let (mut out, mut first) = (Vec::new(), 0);
        while first < breaker.order.len() {
            let (next, line) = breaker.line(first, &mut Vec::new());
            out.push((next, line.room));
            first = next;
        }
        out
    }

    /// Checks the lines of `text` in `face` at `size` in widths from
    /// `widths`: each opportunity a line passes over up to its end's or its
    /// own advances' fit does not fit, nor does the next, and so for every
    /// cluster in a line without one; a line that overflows is no wider than
    /// its first cluster; and in every width down to the one it needs a line
    /// ends alike. Returns how many lines end past what fits by the items'
    /// own advances, and how many of those by more than a cluster.
    fn check(text: &str, face: &FaceInstance, size: f32, widths: Range<u16>) -> (usize, usize) {
        let mut cache = ShapeCache::new();
        let layout = lay(&mut cache, text, face, size);
        let (mut past, mut far) = (0, 0);
        for width in widths.map(|w| f32::from(w) * size / 32.0) {
            let mut breaker = breaker(&mut cache, &layout, width);
            let broken = lines(&mut breaker);
            let count = breaker.order.len();
            assert!(breaker.work > (WORK - 8) * count, "{text:?} in {width}");
            let mut first = 0;
            for &(next, room) in &broken {
                breaker.work = usize::MAX;
                let ends = breaker.ends(first);
                let fits = |breaker: &mut Breaker, end: usize| {
                    breaker.fit(&ends, end, 0.0, &mut Vec::new()).is_some()
                };
                let fitting = ends.fitting(breaker.max_width);
                let breaks = &breaker.reach.breaks;
                let opportunities = |range: Range<usize>| range.filter(|&end| breaks[end] == end);
                let last = ends.first + ends.content.len() - 1;
                let taken = breaks[next] == next && fits(&mut breaker, next);
                let from = if taken { next } else { first };
                let passed = opportunities(from + 1..fitting + 1);
                let after = opportunities(next.max(fitting) + 1..last + 1).take(1);
                for end in passed.chain(after).collect::<Vec<_>>() {
                    assert!(
                        !fits(&mut breaker, end),
                        "{text:?} in {width}: {first}, {end}"
                    );
                }
                if !taken {
                    let fits_width = room <= breaker.max_width;
                    let from = if fits_width { next } else { first };
                    let end = ends.alike((from.max(fitting) + 1).min(last));
                    let tried = |end: &usize| {
                        ends.alike(*end) == *end && ends.content(*end) <= breaker.most()
                    };
                    for end in (from + 1..end + 1).filter(tried).collect::<Vec<_>>() {
                        assert!(
                            !fits(&mut breaker, end),
                            "{text:?} in {width}: {first}, {end} anywhere"
                        );
                    }
                }
                if room > breaker.max_width {
                    let mut alone = Vec::new();
                    breaker.pieces(first, first + 1, &mut alone);
                    let alone = measure(&alone);
                    assert!(room <= alone, "{text:?} in {width}: {first}, {room}");
                }
                if next > fitting && room == breaker.max_width {
                    past += 1;
                    far += usize::from(ends.before(next) > fitting);
                }
                first = next;
            }
            let needed = broken.iter().fold(0.0f64, |max, line| max.max(line.1));
            for part in 0..4 {
                let narrower = needed + (f64::from(width) - needed) * f64::from(part) / 4.0;
                if needed <= f64::from(width) {
                    breaker.max_width = narrower;
                    breaker.work = usize::MAX;
                    let again: Vec<usize> = lines(&mut breaker).iter().map(|line| line.0).collect();
                    let ends: Vec<usize> = broken.iter().map(|line| line.0).collect();
                    assert_eq!(again, ends, "{text:?} in {width}, then {narrower}");
                }
            }
        }
        (past, far)
    }

    #[test]
    fn a_line_takes_every_end_that_fits_as_it_is_cut() {
        // Comic Neue widens the first of "_j", "TT", and "sf", so a line
        // that a cut between them ends is narrower than by the kerned
        // advances, and Noto Nastaliq Urdu's words slope and overlap.
        let [_, _, neue, _] = test_fonts::bundled();
        let neue = FaceInstance::new(neue, &[]);
        for text in [
            "T-TTT_jj_jT sf-sfTTa-A To-TAV-A-",
            "T-TTT\t_jj_jT sf-sf\tTTa-A\t\tTo-TAV-A-",
        ] {
            let (past, _) = check(text, &neue, 20.0, 0..400);
            assert!(past > 0);
        }
        // A hidden character after white space adds the white space to the
        // content, so it goes with what follows.
        let text = "To \u{ad}Ta\t\u{ad}T \u{2060}\u{ad} A\u{2060}\u{ad}";
        check(text, &neue, 20.0, 0..200);
        let font = "harfbuzz/test/api/fonts/NotoNastaliqUrdu-Regular.ttf";
        let path = format!("{}/target/data/{font}", env!("CARGO_MANIFEST_DIR"));
        let Ok(data) = std::fs::read(path) else {
            return not_run("lines of sloping words", font);
        };
        let face = Face::parse(Cow::Owned(data), 0).expect("Noto Nastaliq Urdu parses");
        let text = "کرنا چاہئے ہر شخص ان تمام آزادیوں اور حقوق کا مستحق ہے";
        let face = FaceInstance::new(Arc::new(face), &[]);
        let (_, far) = check(text, &face, 13.3, 0..400);
        assert!(far > 0);
        // The second letter of each word advances nothing before the third,
        // though it shows, and widens a line that ends after it.
        check("بحر تجز ثخر ججز", &face, 13.3, 0..100);
    }

    #[test]
    fn clusters_that_advance_nothing_are_passed_at_once() {
        // Comic Neue kerns A before V over the invisible characters, with an
        // opportunity after each pair of them, so a line of A and any number
        // of them fits by the kerned advance and not as it is cut.
        let [_, _, neue, _] = test_fonts::bundled();
        let neue = FaceInstance::new(neue, &[]);
        let mut cache = ShapeCache::new();
        let alone = lay(&mut cache, "A", &neue, 100.0).width();
        for count in [500, 1000] {
            let text = format!("A{}V", "\u{2061}\u{200b}".repeat(count));
            let layout = lay(&mut cache, &text, &neue, 100.0);
            let mut breaker = breaker(&mut cache, &layout, alone - 1.0);
            let ends: Vec<usize> = lines(&mut breaker).iter().map(|line| line.0).collect();
            assert_eq!(ends, [2 * count + 1, 2 * count + 2]);
            let clusters = breaker.order.len();
            let spent = WORK * clusters - breaker.work;
            assert!(spent <= 3 * clusters, "{spent} of {clusters}");
        }
    }

    #[test]
    fn a_line_with_tabs_is_summed_once() {
        let [_, _, neue, _] = test_fonts::bundled();
        let neue = FaceInstance::new(neue, &[]);
        let mut cache = ShapeCache::new();
        let width = lay(&mut cache, "\tA", &neue, 100.0).width() - 1.0;
        for count in [500, 1000] {
            let nothing = "\u{2061}\u{200b}".repeat(count);
            for text in [
                format!("\tA{nothing}V"),
                format!("\t{nothing}a"),
                format!("AV\t{nothing}\tAV"),
                "\t".repeat(count),
                "AV\t".repeat(count),
            ] {
                let layout = lay(&mut cache, &text, &neue, 100.0);
                for part in 0..16 {
                    let width = width * part as f32 / 8.0;
                    let mut breaker = breaker(&mut cache, &layout, width);
                    lines(&mut breaker);
                    let clusters = breaker.order.len();
                    let spent = WORK * clusters - breaker.work;
                    assert!(spent <= 8 * clusters, "{spent} of {clusters} in {width}");
                }
            }
        }
    }

    #[test]
    fn a_paragraph_that_has_spent_its_work_breaks_by_its_items_advances() {
        let [_, _, neue, _] = test_fonts::bundled();
        let neue = FaceInstance::new(neue, &[]);
        let mut cache = ShapeCache::new();
        let layout = lay(&mut cache, "TTTT To-Ta AVAV", &neue, 20.0);
        for width in 0..200 {
            let mut breaker = breaker(&mut cache, &layout, f32::from(width as u8));
            breaker.work = 0;
            let mut first = 0;
            for (next, _) in lines(&mut breaker) {
                let ends = breaker.ends(first);
                let first_alone = ends.before(next) == first;
                assert!(first_alone || ends.content(next) <= breaker.max_width);
                first = next;
            }
            assert_eq!(first, breaker.order.len());
            assert_eq!(breaker.work, 0);
        }
    }
}
