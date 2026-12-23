//! Line breaking (`docs/design.md`, Paragraph layout, step 3): greedy, at
//! UAX #14 opportunities and the dictionary breaks of Thai, Lao, Khmer,
//! and Myanmar, measuring the advances of shaped clusters. A line takes
//! the last opportunity whose content, without the white space that hangs
//! at its end, fits the width; a mandatory break ends it. A line whose
//! ends cut an item where the shaping marked a break unsafe, or inside a
//! ligature, takes those pieces reshaped, and their content, narrower or
//! wider than the items' own, decides ([`Breaker::last_fitting`]). Whatever
//! measures a line, its paragraph's sums or its pieces, gives the same
//! content, as cluster advances lie on a grid whose sums in `f64` are exact.
//! A line with no opportunity that fits breaks after the last cluster that
//! does, as CSS `overflow-wrap: anywhere`, after at least one, taking the
//! white space that hangs after it. No line ends inside a cluster, a grapheme
//! cluster, as CSS allows no break there (CSS Text 3, 5.5). The last line a
//! line limit keeps shows the clusters from its start that fit beside the
//! ellipsis.

use std::borrow::Cow;
use std::ops::Range;

use crate::shape::{ShapeCache, is_default_ignorable};
use crate::tables::base::Baselines;
use crate::unicode::complex;
use crate::unicode::props::{self, Script};
use crate::unicode::segment::{self, MARK};
pub(super) use crate::unicode::segment::{BREAK, GRAPHEME, MANDATORY};

use super::itemize::Presentation;
use super::paragraph::{Measure, Paragraph};
use super::shaped::{
    Alone, Cluster, Item, Kind, ScriptMetrics, Shaped, Shapes, Source, is_space, shape_alone,
};
use super::tabs::TabStops;

/// The break flags of each byte offset of a paragraph's `text`, from 0 to
/// its length: those of [`segment::flags`], with its dictionary breaks. A soft
/// hyphen, with the marks on it, gives none after it, as with CSS
/// `hyphens: none`: a word that broke there would need the hyphen it stands
/// for. O(n) plus [`complex::breaks`]' dictionary walks.
pub(super) fn flags(text: &str, chinese_or_japanese: bool) -> Vec<u8> {
    let mut flags = segment::flags(text, chinese_or_japanese);
    complex::breaks(text, &mut flags);
    for (at, hyphen) in text.match_indices('\u{ad}') {
        let mut after = at + hyphen.len();
        while flags[after] & MARK != 0 || !text.is_char_boundary(after) {
            after += 1;
        }
        flags[after] &= !BREAK;
    }
    flags[text.len()] |= BREAK | MANDATORY;
    flags
}

/// What breaking a paragraph reads of its clusters, by index, which stays
/// the same at every width: the farthest content reached before each, the
/// advance up to the end of the last content cluster before it, without the
/// letter spacing after that, kept rising; and the last index at or before each
/// that a line may end at, after a cluster that ends at a break opportunity,
/// else 0. The tabs, whose advances depend on where on a line they stand, count
/// as 0.
#[derive(Clone, Debug, Default)]
pub(super) struct Reach {
    content: Vec<f64>,
    breaks: Vec<u32>,
    /// The indices that a mandatory break ends a line at, in order, the last
    /// of them the count.
    mandatory: Vec<usize>,
    /// The indices of the tabs, in order.
    tabs: Vec<usize>,
}

impl Reach {
    /// The reach of the paragraph whose items are `shapes`, with the break
    /// `flags` of its text. O(c) for its c clusters.
    pub fn new(shapes: &Shapes, flags: &[u8]) -> Reach {
        let count = shapes.count();
        let mut reach = Reach {
            content: Vec::with_capacity(count + 1),
            breaks: Vec::with_capacity(count + 1),
            mandatory: Vec::new(),
            tabs: Vec::new(),
        };
        let (mut content, mut tail, mut last) = (0.0f64, 0.0, 0);
        reach.content.push(content);
        reach.breaks.push(last);
        for (k, cluster) in shapes.clusters[..count].iter().enumerate() {
            tail = shapes.tail(k, tail);
            if !cluster.kind.hangs() {
                content = content.max(shapes.advance(0..k + 1) - tail);
            }
            if cluster.kind == Kind::Tab {
                reach.tabs.push(k);
            }
            let flag = flags[cluster.range().end];
            if flag & BREAK != 0 {
                last = k as u32 + 1;
            }
            reach.content.push(content);
            reach.breaks.push(last);
            if flag & MANDATORY != 0 {
                reach.mandatory.push(k + 1);
            }
        }
        reach
    }

    /// Whether the paragraph holds a tab. O(1).
    pub fn has_tabs(&self) -> bool {
        !self.tabs.is_empty()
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
        self.tabs
            .get(next)
            .copied()
            .unwrap_or(self.breaks.len() - 1)
    }
}

/// Whether `cluster`, of `text`, has a character that shaping does not hide.
/// O(cluster).
fn shows(text: &str, cluster: &Cluster) -> bool {
    let mut chars = text[cluster.range()].chars();
    chars.any(|c| !is_default_ignorable(u32::from(c)))
}

/// The ends that a line may take, from its first cluster, and
/// the content reached at each, which never falls from one to the next: how
/// far past `base` the line's clusters reach by their items' own advances
/// and to its tab stops, without the white space and separators that end
/// them.
struct Ends<'a> {
    first: usize,
    base: f64,
    /// By end, from the line's start itself.
    content: Cow<'a, [f64]>,
}

impl Ends<'_> {
    /// The last end whose content fits `width`, or the start. O(log e) for e
    /// ends.
    fn fitting(&self, width: f64) -> usize {
        let fits = |&content: &f64| content - self.base <= width;
        self.first + self.content.partition_point(fits).saturating_sub(1)
    }

    /// The content of `end`. O(1).
    fn content(&self, end: usize) -> f64 {
        (self.content[end - self.first] - self.base).max(0.0)
    }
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
    /// How far from its paragraph's start edge it starts.
    pub indent: f32,
    /// The width its end needs, [`Breaker::fit`]'s.
    pub room: f64,
    /// A mandatory break or the paragraph's end ends it.
    pub hard: bool,
}

/// The part of an item on a line: some clusters of a shaping, the item's
/// own, which the paragraph keeps, or the part shaped again where a line cuts
/// the item unsafely.
#[derive(Clone, Debug)]
pub(super) struct Piece {
    /// Whether its shaping is one of those its paragraph's lines cut.
    pub cut: bool,
    /// Its shaping's index there.
    pub item: usize,
    pub clusters: Range<usize>,
}

impl Piece {
    /// The last item of `cut`, whole. O(1).
    pub fn last(cut: &Shapes) -> Piece {
        let item = cut.items.len() - 1;
        Piece {
            cut: true,
            item,
            clusters: cut.items[item].shaped.clusters.clone(),
        }
    }

    /// Where its shaping is, `own` holding its paragraph's items and `cut`
    /// the pieces its lines shape again. O(1).
    pub fn shapes<'a>(&self, own: &'a Shapes, cut: &'a Shapes) -> &'a Shapes {
        if self.cut { cut } else { own }
    }
}

/// What breaking one paragraph reads, and the cache it shapes pieces
/// through.
pub(super) struct Breaker<'a> {
    pub cache: &'a mut ShapeCache,
    source: &'a Source,
    /// The shaping of the paragraph's items, and the [`Reach`] of their
    /// clusters.
    own: &'a Shapes,
    pub reach: &'a Reach,
    /// The pieces shaped again for the paragraph's lines, and how many items
    /// and clusters it held when the current line began.
    pub cut: &'a mut Shapes,
    kept: (usize, usize),
    tabs: TabStops,
    pub max_width: f64,
    /// How far from the start edge the paragraph's first line starts, and the
    /// current line, which has `room` pixels up to the other edge.
    indent: f32,
    start: f32,
    room: f64,
    /// How many more clusters [`Breaker::fit`] and [`Breaker::ends`] may
    /// measure one by one, from [`WORK`] times the paragraph's.
    pub work: usize,
}

/// How many of `items` lie before the first for which `holds` does not, which
/// holds for none after that. O(log n) for these n, however many follow.
fn prefix<T>(items: &[T], holds: impl Fn(&T) -> bool) -> usize {
    let mut end = 1;
    while end < items.len() && holds(&items[end]) {
        end *= 2;
    }
    let start = end / 2;
    start + items[start..end.min(items.len())].partition_point(holds)
}

/// How many clusters breaking a paragraph measures one by one, for each it
/// has, before lines end where the items' own advances alone put them.
const WORK: usize = 32;

impl<'a> Breaker<'a> {
    /// The breaker of `paragraph` into lines by `measure`, shaping through
    /// `cache` the pieces they cut, which go to `cut`. O(1).
    pub fn new(
        cache: &'a mut ShapeCache,
        paragraph: &'a Paragraph,
        cut: &'a mut Shapes,
        measure: &Measure,
    ) -> Breaker<'a> {
        Breaker {
            cache,
            source: &paragraph.source,
            own: &paragraph.shapes,
            reach: &paragraph.reach,
            kept: (0, 0),
            cut,
            tabs: measure.tabs,
            max_width: f64::from(measure.width),
            indent: measure.indent,
            start: 0.0,
            room: 0.0,
            work: WORK * paragraph.shapes.count(),
        }
    }

    /// Cluster `k` of the paragraph's.
    fn cluster(&self, k: usize) -> &'a Cluster {
        &self.own.clusters[k]
    }

    /// The content of `pieces`: how far from their start those of their
    /// clusters reach that do not hang at a line's end, without the letter
    /// spacing before the first and after the last. O(clusters).
    pub fn measure(&self, pieces: &[Piece]) -> f64 {
        let lead = pieces.iter().find_map(|piece| self.lead(piece));
        let (mut x, mut content, mut tail) = (-lead.unwrap_or(0.0), 0.0f64, 0.0);
        for piece in pieces {
            let shapes = piece.shapes(self.own, self.cut);
            let first = piece.clusters.start;
            for k in piece.clusters.clone() {
                tail = shapes.tail(k, tail);
                if !shapes.clusters[k].kind.hangs() {
                    content = content.max(x + shapes.advance(first..k + 1) - tail);
                }
            }
            x += shapes.advance(piece.clusters.clone());
        }
        content
    }

    /// The letter spacing before the first cluster of `piece` that shows, if
    /// any does. O(as for [`Shapes::lead`]).
    fn lead(&self, piece: &Piece) -> Option<f64> {
        let shapes = piece.shapes(self.own, self.cut);
        shapes.lead(piece.clusters.clone())
    }

    /// The advance of the tab that is cluster `k`, `x` pixels past its line's
    /// start, between its letter spacing: up to where what follows it starts,
    /// after its own, on the next stop (CSS Text 4, 4.1.2). O(as for
    /// [`Shapes::lead`]).
    fn tab(&self, k: usize, x: f64) -> f32 {
        let space = self.own.space(k);
        let next = self.own.lead(k + 1..self.own.count()).unwrap_or(0.0);
        let x = f64::from(self.start) + x + f64::from(space.lead);
        self.tabs.advance(x) - space.tail - next as f32
    }

    /// The line from cluster `first`, one of the paragraph's c, with its
    /// pieces, in logical order, put in `out`, whatever it held; and the
    /// cluster that starts the next line. It ends at the last opportunity
    /// that fits, else after the last cluster that does, else after the
    /// first with what does not show and then hangs after it. O(log c + p) for
    /// its p pieces, plus O(e) for the e ends [`Breaker::ends`] sums where the
    /// line holds a tab or starts after a negative advance, and
    /// [`Breaker::fit`]'s shaping and measuring of each end tried that cuts
    /// an item unsafely, or whose line's start does. Over a paragraph's
    /// lines that is O(c) clusters measured, and their characters shaped,
    /// for any text and font.
    pub fn line(&mut self, first: usize, out: &mut Vec<Piece>) -> (usize, Broken) {
        self.kept = (self.cut.items.len(), self.cut.count());
        self.start = if first == 0 { self.indent } else { 0.0 };
        self.room = (self.max_width - f64::from(self.start)).max(0.0);
        let ends = self.ends(first);
        let (next, room) = self
            .last_fitting(&ends, At::Opportunity, out)
            .or_else(|| self.last_fitting(&ends, At::Anywhere, out))
            .unwrap_or_else(|| {
                let rest = self.own.clusters[first + 1..self.reach.stop(first)].iter();
                let shows = |cluster: &&Cluster| shows(&self.source.text, cluster);
                let hidden = rest.clone().take_while(|c| !shows(c)).count();
                let hanging = rest.skip(hidden).take_while(|c| c.kind.hangs());
                let next = first + 1 + hidden + hanging.count();
                self.pieces(first, next, out);
                (next, self.measure(out).max(self.room))
            });
        let start = self.cluster(first).range().start;
        let end = self.cluster(next - 1).range().end;
        let broken = Broken {
            range: start..end,
            indent: self.start,
            room,
            hard: self.source.flags[end] & MANDATORY != 0,
        };
        (next, broken)
    }

    /// The farthest content of an end that is tried: twice the width, or the
    /// width once `work` is spent.
    fn most(&self) -> f64 {
        self.room * if self.work > 0 { 2.0 } else { 1.0 }
    }

    /// The ends a line from cluster `first` may take, up to the first
    /// mandatory break. The [`Reach`] gives their content, O(log m + log t)
    /// for m mandatory breaks and t tabs, except past a tab, and where a
    /// negative advance or letter spacing leaves the content reached before
    /// the line past its start. Where such an end may be tried, one running
    /// sum gives the content, up to the farthest end tried, O(e) for these e
    /// ends. Finding the line's first space costs as [`Shapes::lead`].
    fn ends(&mut self, first: usize) -> Ends<'a> {
        let reach = self.reach;
        let last = reach.stop(first);
        let lead = self.own.lead(first..last).unwrap_or(0.0);
        // Where the first cluster that shows starts, after its own space.
        let base = self.own.advance(0..first) + lead;
        let content = &reach.content;
        let most = self.most();
        let tab = reach.tab(first).min(last);
        let beyond = content[tab] > base + most;
        if content[first] <= base && (tab == last || beyond) {
            return Ends {
                first,
                base,
                content: Cow::Borrowed(&content[first..=tab]),
            };
        }
        let mut content = vec![0.0f64];
        let (mut x, mut reached, mut tail) = (-lead, 0.0f64, 0.0);
        for k in first..last {
            let kind = self.cluster(k).kind;
            if kind == Kind::Tab {
                x += f64::from(self.tab(k, x));
            }
            x += self.own.advance(k..k + 1);
            tail = self.own.tail(k, tail);
            if !kind.hangs() {
                reached = reached.max(x - tail);
            }
            content.push(reached);
            if reached > most {
                break;
            }
        }
        self.work = self.work.saturating_sub(content.len());
        Ends {
            first,
            base: 0.0,
            content: Cow::Owned(content),
        }
    }

    /// The last end `at` allows whose line fits the width, with the width
    /// it needs ([`Breaker::fit`]) and its pieces put in `out`; none when
    /// none fits. A piece shaped again at an unsafe cut can be narrower than
    /// by its item's own advances, so the ends after the last that fits by
    /// those are tried first, until one does not fit; or wider, so where none
    /// of them fits, the first before them that does is the one. O(log c) and
    /// [`Breaker::fit`] for each end tried.
    fn last_fitting(&mut self, ends: &Ends, at: At, out: &mut Vec<Piece>) -> Option<(usize, f64)> {
        let mark = match at {
            At::Ellipsis(advance) => advance,
            At::Opportunity | At::Anywhere => 0.0,
        };
        let fitting = ends.fitting(self.room - mark);
        let mut found = None;
        let mut next = self.next(ends, at, fitting);
        while let Some(end) = next {
            let Some(room) = self.fit(ends, end, mark, out) else {
                break;
            };
            found = Some((end, room));
            next = self.next(ends, at, end);
        }
        if let Some((end, _)) = found {
            // The end tried after it left its own there.
            self.pieces(ends.first, end, out);
            return found;
        }
        let mut end = self.allowed(ends, at, fitting);
        while end > ends.first {
            if let Some(room) = self.fit(ends, end, mark, out) {
                return Some((end, room));
            }
            end = self.allowed(ends, at, end - 1);
        }
        None
    }

    /// The last end up to `end` that `at` allows, or the line's start. O(1),
    /// or for an ellipsis O(w) for the w clusters of white space before it.
    fn allowed(&self, ends: &Ends, at: At, end: usize) -> usize {
        match at {
            At::Opportunity => (self.reach.breaks[end] as usize).max(ends.first),
            At::Anywhere => end,
            At::Ellipsis(_) => {
                let shown = (ends.first..end).rfind(|&k| !self.white_space(k));
                shown.map_or(ends.first, |last| last + 1)
            }
        }
    }

    /// The end `at` allows after `end`, past what fits by the items' own
    /// advances: none where they alone give its line's content
    /// ([`Breaker::cuts`]), or it is past the farthest tried. O(log d) for the d
    /// clusters up to it, or for an ellipsis O(w) for the w clusters of white
    /// space before it.
    fn next(&self, ends: &Ends, at: At, end: usize) -> Option<usize> {
        let last = ends.first + ends.content.len() - 1;
        let after = match at {
            At::Opportunity => {
                let breaks = &self.reach.breaks[end + 1..];
                end + 1 + prefix(breaks, |&last| last as usize <= end)
            }
            At::Anywhere => end + 1,
            At::Ellipsis(_) => end + 1 + (end..last).take_while(|&k| self.white_space(k)).count(),
        };
        if after > last || ends.content(after) > self.most() {
            return None;
        }
        self.cuts(ends.first, after).then_some(after)
    }

    /// Whether the line from cluster `first` to `end` cuts an item where its
    /// shaping is not safe to break. O(1).
    fn cuts(&self, first: usize, end: usize) -> bool {
        self.cluster(first).unsafe_before || self.cluster(end).unsafe_before
    }

    /// Whether the line from the start of `ends` to `end`, with `mark`
    /// pixels after it, fits the width; if so its pieces, put in `out`, and
    /// the width it needs to end there: at least its content by the items'
    /// own advances, by which the search that finds the end starts, so in
    /// any width from that to this one the line ends at `end` too. O(1)
    /// where it does not, else O(p) for its p pieces, tabs or not; where an
    /// end cuts an item unsafely, always that, the shaping of the pieces
    /// cut, and the measuring of the line's clusters. Once `work` is spent,
    /// the items' own advances decide, and the width needed is the line's
    /// or, where its pieces are wider, theirs.
    fn fit(&mut self, ends: &Ends, end: usize, mark: f64, out: &mut Vec<Piece>) -> Option<f64> {
        let first = ends.first;
        let own = ends.content(end) + mark;
        let (safe, spent) = (!self.cuts(first, end), self.work == 0);
        if (safe || spent) && own > self.room {
            return None;
        }
        self.pieces(first, end, out);
        let least = if spent { self.room } else { own.min(self.room) };
        if safe {
            return Some(least);
        }
        self.work = self.work.saturating_sub(end - first);
        let content = self.measure(out) + mark;
        (spent || content <= self.room).then(|| content.max(least))
    }

    /// The last line of a layout its line limit cuts, which starts at cluster
    /// `first`, in place of the one [`Breaker::line`] gave: the clusters from
    /// there that fit the width with an ellipsis after them, U+2026 in the
    /// face the style of the first has for it, up to the paragraph's first
    /// separator, without the white space they end with, that of its
    /// characters ([`is_space`]), hanging or not; none when even the first
    /// does not fit. Then the ellipsis, at the paragraph's level, moved to
    /// its baselines `table`, which stands for the text after them, so the
    /// line runs to the text's end, byte offset `end`. Its pieces are put in
    /// `out`. O(log c) for the paragraph's c clusters, plus
    /// [`Breaker::last_fitting`] and the ellipsis's shaping.
    pub fn truncate(
        &mut self,
        first: usize,
        table: &Baselines,
        end: usize,
        out: &mut Vec<Piece>,
    ) -> Broken {
        let start = self.cluster(first).range().start;
        let span = &self.source.spans;
        let span = span.partition_point(|span| span.end <= start);
        let styled = &self.source.spans[span].styled;
        let ellipsis = styled.faces.ellipsis.as_ref();
        let mut item = Item {
            range: start..end,
            face: ellipsis.cloned(),
            script: Script::Common,
            presentation: Presentation::Text,
            span,
            level: self.source.level,
            setting: ScriptMetrics::new(ellipsis, Script::Common, &styled.style).on(table),
            shaped: Shaped::default(),
        };
        let direction = item.direction();
        let alone: Option<Alone> = ellipsis
            .map(|face| shape_alone(self.cache, face, &styled.style, "\u{2026}", direction));
        let mut room = alone.as_ref().map_or(0.0, |alone| f64::from(alone.advance));
        let ends = self.ends(first);
        // However close its style sets it, it leaves the text no more room.
        let mark = (room + 2.0 * f64::from(item.setting.spacing)).max(0.0);
        let shown = self.last_fitting(&ends, At::Ellipsis(mark), out);
        if let Some((next, needed)) = shown {
            item.range.start = self.cluster(next - 1).range().end;
            // Its own space stands only after what shows.
            if self.own.lead(first..next).is_some() {
                room = needed;
            }
        } else {
            self.pieces(first, first, out);
        }
        self.cut.push_ellipsis(item, alone);
        out.push(Piece::last(self.cut));
        Broken {
            range: start..end,
            indent: self.start,
            room,
            hard: true,
        }
    }

    /// Whether cluster `k` is a separator or holds only white space
    /// ([`is_space`]). O(cluster).
    fn white_space(&self, k: usize) -> bool {
        let cluster = self.cluster(k);
        let mut chars = self.source.text[cluster.range()].chars();
        cluster.kind == Kind::Break || chars.all(|c| is_space(c, props::get(c)))
    }

    /// Puts in `out`, whatever it held, the pieces of the items over
    /// clusters `first..next`, in logical order: the clusters of an item's
    /// shaping where both of the piece's cuts are safe, or else the piece
    /// reshaped, and each tab advancing to its stop. O(log i + p) for i items,
    /// p of them on the line, plus the reshaping.
    fn pieces(&mut self, first: usize, next: usize, out: &mut Vec<Piece>) {
        out.clear();
        self.cut.truncate(self.kept.0, self.kept.1);
        let items = &self.own.items;
        let before = |item: &Item| item.shaped.clusters.end <= first;
        let mut index = items.partition_point(before);
        let (mut from, mut x, mut lead) = (first, 0.0f64, None);
        while from < next {
            let item = &items[index];
            let to = item.shaped.clusters.end.min(next);
            let mut piece = if self.cuts(from, to) {
                let range = self.cluster(from).range().start..self.cluster(to - 1).range().end;
                self.cut.shape(self.cache, self.source, item.part(range));
                Piece::last(self.cut)
            } else {
                Piece {
                    cut: false,
                    item: index,
                    clusters: from..to,
                }
            };
            if lead.is_none() {
                lead = self.lead(&piece);
                x -= lead.unwrap_or(0.0);
            }
            if self.cluster(from).kind == Kind::Tab {
                let tab = item.part(item.range.clone());
                self.cut.push_tab(tab, self.tab(from, x));
                piece = Piece::last(self.cut);
            }
            let shapes = piece.shapes(self.own, self.cut);
            x += shapes.advance(piece.clusters.clone());
            out.push(piece);
            (index, from) = (index + 1, to);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::face::{Face, FaceInstance};
    use crate::layout::{Decoration, Faces, ParagraphLayout, ParagraphStyle, Style, StyleSpan};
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
                letter_spacing: 0.0,
                language: String::new(),
                color: [0.0, 0.0, 0.0, 1.0],
                decoration: Decoration::default(),
                inline_box: None,
            },
        }];
        ParagraphLayout::new(cache, text, &spans, &ParagraphStyle::default())
    }

    /// Breaks the first paragraph of `layout` into lines `max_width` wide,
    /// the pieces it cuts put in `cut`.
    fn breaker<'a>(
        cache: &'a mut ShapeCache,
        layout: &'a ParagraphLayout,
        cut: &'a mut Shapes,
        max_width: f32,
    ) -> Breaker<'a> {
        let mut paragraphs = layout.paragraphs.seek(|_| true);
        let (_, paragraph) = paragraphs.next().expect("a paragraph");
        let measure = Measure {
            width: max_width,
            ..layout.measure
        };
        Breaker::new(cache, paragraph, cut, &measure)
    }

    /// The lines `breaker` breaks its paragraph into: the cluster each ends
    /// before, and the width it needs.
    fn lines(breaker: &mut Breaker) -> Vec<(usize, f64)> {
        let (mut out, mut first) = (Vec::new(), 0);
        while first < breaker.own.count() {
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
            let cut = &mut Shapes::with_capacity(0);
            let mut breaker = breaker(&mut cache, &layout, cut, width);
            let broken = lines(&mut breaker);
            let count = breaker.own.count();
            assert!(breaker.work > (WORK - 8) * count, "{text:?} in {width}");
            let mut first = 0;
            for &(next, room) in &broken {
                breaker.work = usize::MAX;
                let ends = breaker.ends(first);
                let fits = |breaker: &mut Breaker, end: usize| {
                    breaker.fit(&ends, end, 0.0, &mut Vec::new()).is_some()
                };
                let fitting = ends.fitting(breaker.max_width);
                let breaks = |end: usize| breaker.reach.breaks[end] as usize == end;
                let opportunities = |range: Range<usize>| range.filter(|&end| breaks(end));
                let last = ends.first + ends.content.len() - 1;
                let taken = breaks(next) && next <= last && fits(&mut breaker, next);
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
                    let end = (from.max(fitting) + 1).min(last);
                    let tried = |end: &usize| ends.content(*end) <= breaker.most();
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
                    let alone = breaker.measure(&alone);
                    assert!(room <= alone, "{text:?} in {width}: {first}, {room}");
                }
                if next > fitting && room == breaker.max_width {
                    past += 1;
                    far += usize::from(next > fitting + 1);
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
    fn a_prefix_counts_up_to_the_first_other_item() {
        for len in 0..40 {
            for count in 0..=len {
                let items: Vec<usize> = (0..len).collect();
                assert_eq!(prefix(&items, |&item| item < count), count, "{len}");
            }
        }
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
    fn a_line_with_tabs_is_summed_once() {
        let [_, _, neue, _] = test_fonts::bundled();
        let neue = FaceInstance::new(neue, &[]);
        let mut cache = ShapeCache::new();
        let width = lay(&mut cache, "\tA", &neue, 100.0).width() - 1.0;
        for count in [500, 1000] {
            let nothing = "\u{2061}\u{200b}".repeat(count);
            for text in [
                format!("\tA{nothing}A"),
                format!("\t{nothing}a"),
                format!("AV\t{nothing}\tAV"),
                "\t".repeat(count),
                "AV\t".repeat(count),
            ] {
                let layout = lay(&mut cache, &text, &neue, 100.0);
                for part in 0..16 {
                    let width = width * part as f32 / 8.0;
                    let cut = &mut Shapes::with_capacity(0);
                    let mut breaker = breaker(&mut cache, &layout, cut, width);
                    lines(&mut breaker);
                    let clusters = breaker.own.count();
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
            let cut = &mut Shapes::with_capacity(0);
            let mut breaker = breaker(&mut cache, &layout, cut, f32::from(width as u8));
            breaker.work = 0;
            let mut first = 0;
            for (next, _) in lines(&mut breaker) {
                let ends = breaker.ends(first);
                let content = ends.content(next);
                assert!(content <= breaker.max_width || content == ends.content(first + 1));
                first = next;
            }
            assert_eq!(first, breaker.own.count());
            assert_eq!(breaker.work, 0);
        }
    }
}
