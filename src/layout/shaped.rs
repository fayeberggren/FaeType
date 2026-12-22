//! Shaping for paragraph layout (`docs/design.md`, Paragraph layout, step
//! 2): an item, or the piece of one that a line break cuts, shaped through
//! the caller's cache with up to [`CONTEXT`](crate::shape::CONTEXT)
//! characters of its paragraph on each side, and its glyphs grouped into
//! clusters in logical order, one for each grapheme cluster, with their
//! advances in pixels and whether a break before them is safe. A ligature
//! over several grapheme clusters is parted into theirs at the carets that
//! `GDEF` gives it, else equally. Offsets count from the paragraph's start.

use std::ops::Range;
use std::sync::Arc;

use crate::face::FaceInstance;
use crate::shape::cache::ShapeCache;
use crate::shape::unicode::is_default_ignorable;
use crate::shape::{Direction, Feature, Run, ShapedGlyph, ShapedRun};
use crate::tables::layout::Gdef;
use crate::unicode::bidi;
use crate::unicode::props::{
    self, BidiClass, EastAsianWidth, GeneralCategory, LineBreak, Properties, Script,
};

use super::Style;
use super::breaking::GRAPHEME;
use super::faces::Span;
use super::itemize::Presentation;
use crate::tables::base::Baselines;

/// A bidi paragraph, as shaping and breaking its items read it.
#[derive(Clone, Copy, Debug)]
pub(super) struct Source<'a> {
    pub text: &'a str,
    /// Its style spans, which partition it in order.
    pub spans: &'a [Span],
    /// Its embedding level.
    pub level: u8,
    /// Its break [`flags`](super::breaking::flags).
    pub flags: &'a [u8],
}

/// An item: a range of one face, script, presentation, style span, and
/// bidi level; of no face when its span's style resolves to none, so it
/// draws nothing. Or a piece of one, shaped again.
#[derive(Clone, Debug)]
pub(super) struct Item {
    pub range: Range<usize>,
    pub face: Option<FaceInstance>,
    pub script: Script,
    pub presentation: Presentation,
    /// The index of its style span.
    pub span: usize,
    pub level: u8,
    /// How far in pixels its glyphs' origin sits above its line's
    /// baseline ([`baseline_shift`]).
    pub shift: f32,
    /// What shaping gives it ([`Shapes::shape`]).
    pub shaped: Shaped,
}

/// A shaping of an item: nothing before it is shaped.
#[derive(Clone, Debug, Default)]
pub(super) struct Shaped {
    /// Its glyphs, which layouts of the same text share through the cache;
    /// none without a face.
    pub run: Option<Arc<ShapedRun>>,
    /// Its clusters in its [`Shapes`], which partition its range in order.
    pub clusters: Range<usize>,
    /// Pixels per font unit.
    pub scale: f32,
    /// The ascent, descent, and line gap of its face in pixels, the ascent
    /// and descent moved by its item's shift, which its lines take the
    /// largest of; zeros without a face.
    pub metrics: [f32; 3],
}

impl Item {
    /// The part of this item over `range`, not shaped. O(1).
    pub fn part(&self, range: Range<usize>) -> Item {
        Item {
            range,
            face: self.face.clone(),
            shaped: Shaped::default(),
            ..*self
        }
    }

    pub fn rtl(&self) -> bool {
        self.level % 2 == 1
    }

    pub fn direction(&self) -> Direction {
        if self.rtl() {
            Direction::RightToLeft
        } else {
            Direction::LeftToRight
        }
    }

    /// Its face's baselines for its script at `style`'s size, the default
    /// ones without a face. O(as for [`FaceInstance::baselines`]).
    pub fn baselines(&self, style: &Style) -> Baselines {
        self.face.as_ref().map_or_else(Baselines::default, |face| {
            face.baselines(self.script, pixels(style))
        })
    }

    /// Its glyphs in visual order. O(1).
    pub fn glyphs(&self) -> &[ShapedGlyph] {
        self.shaped.run.as_ref().map_or(&[], |run| &run.glyphs)
    }
}

/// The baseline table of a paragraph whose items are `items`, in `spans`:
/// the baselines of its dominant run, its first item with a face and a
/// script other than Common, Inherited, and Unknown, else its first with
/// a face, at that item's size, as OpenType's `BASE` defines baselines
/// relative to one run of one script at one size; the default baselines
/// without a face. O(items) plus one [`FaceInstance::baselines`].
pub(super) fn baseline_table(items: &[Item], spans: &[Span]) -> Baselines {
    let real = |item: &&Item| {
        !matches!(
            item.script,
            Script::Common | Script::Inherited | Script::Unknown
        )
    };
    let with_face = || items.iter().filter(|item| item.face.is_some());
    with_face()
        .find(real)
        .or_else(|| with_face().next())
        .map_or_else(Baselines::default, |item| {
            item.baselines(&spans[item.span].styled.style)
        })
}

/// How far in pixels above a line's baseline, where `table`, the
/// paragraph's baseline table, puts its baselines, the glyph origin of a
/// run with `own` baselines sits: so that its dominant baseline lies on
/// the table's same baseline when both give it, else its alphabetic
/// baseline on the table's. O(1).
pub(super) fn baseline_shift(table: &Baselines, own: &Baselines) -> f32 {
    match (table.get(own.dominant), own.get(own.dominant)) {
        (Some(line), Some(run)) => line - run,
        _ => table.alphabetic() - own.alphabetic(),
    }
}

/// What a cluster's characters are, for line breaking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    /// Anything drawn.
    Content,
    /// White space that hangs at the end of a line ([`hanging_space`]).
    Space,
    /// A tab, which draws nothing, advances to a tab stop of its line, and
    /// hangs at the line's end.
    Tab,
    /// A line or paragraph separator, which ends its line, advances
    /// nothing, and draws nothing.
    Break,
    /// The ellipsis ending the last line of a layout that its line limit
    /// cuts, standing for the text it hides.
    Ellipsis,
}

impl Kind {
    /// Whether a cluster of this kind hangs at the end of a line.
    pub fn hangs(self) -> bool {
        matches!(self, Kind::Space | Kind::Tab | Kind::Break)
    }
}

/// Where justification may widen a line at a cluster (CSS Text 3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Widens {
    Nowhere,
    /// After it: its first character separates words.
    After,
    /// On either side: it holds a block-script character.
    Around,
}

/// One grapheme cluster and its glyphs, or its part of a ligature.
#[derive(Clone, Debug)]
pub(super) struct Cluster {
    /// The advance in pixels of the clusters before it in its [`Shapes`].
    x: f64,
    /// Its characters, as byte offsets in the paragraph.
    start: u32,
    end: u32,
    /// Its glyphs in its item's, which are in visual order; a ligature's
    /// first part has them all.
    first_glyph: u32,
    last_glyph: u32,
    /// The justification opportunities between the clusters up to it: after
    /// a cluster that starts with a word separator, or where it or the
    /// cluster after it holds a block-script character.
    opportunities: u32,
    pub kind: Kind,
    pub widens: Widens,
    /// A break before it would shape differently (HarfBuzz's
    /// `UNSAFE_TO_BREAK`); never at an item's start, where it is safe.
    pub unsafe_before: bool,
    /// It is a part of a ligature after the first. The parts have the kind
    /// and the justification classes of the whole, and no space goes between
    /// them.
    pub inner: bool,
}

impl Cluster {
    /// A cluster of `kind` over `range` without glyphs, safe to break
    /// before, and which justification widens nowhere. O(1).
    pub fn blank(range: Range<usize>, kind: Kind) -> Cluster {
        Cluster {
            x: 0.0,
            start: range.start as u32,
            end: range.end as u32,
            first_glyph: 0,
            last_glyph: 0,
            opportunities: 0,
            kind,
            widens: Widens::Nowhere,
            unsafe_before: false,
            inner: false,
        }
    }

    /// Its characters, as byte offsets in the paragraph.
    pub fn range(&self) -> Range<usize> {
        self.start as usize..self.end as usize
    }

    /// Its glyphs in its item's.
    pub fn glyphs(&self) -> Range<usize> {
        self.first_glyph as usize..self.last_glyph as usize
    }
}

/// Items, shaped, and their clusters in one array, with the sums that place
/// any run of them in constant time.
#[derive(Clone, Debug)]
pub(super) struct Shapes {
    pub items: Vec<Item>,
    /// The items' clusters, item after item, then an end mark, whose sums
    /// are those of all of them.
    pub clusters: Vec<Cluster>,
    /// The clusters that advance less than nothing, in order.
    pub backward: Vec<usize>,
}

/// Whether justification may widen the boundary between `cluster` and
/// `next`, the cluster after it on its line: after a word separator, and
/// on either side of a block-script character (CSS Text 3), but not inside
/// a ligature. O(1).
pub(super) fn opens(cluster: &Cluster, next: &Cluster) -> bool {
    !next.inner && (cluster.widens != Widens::Nowhere || next.widens == Widens::Around)
}

impl Shapes {
    /// No items, with room for `clusters` clusters.
    pub fn with_capacity(clusters: usize) -> Shapes {
        let mut shapes = Shapes {
            items: Vec::new(),
            clusters: Vec::with_capacity(clusters + 1),
            backward: Vec::new(),
        };
        shapes.clusters.push(Cluster::blank(0..0, Kind::Break));
        shapes
    }

    /// How many clusters it holds. O(1).
    pub fn count(&self) -> usize {
        self.clusters.len() - 1
    }

    /// Drops the items from `items` on and the clusters from `clusters` on.
    /// O(1) for each dropped.
    pub fn truncate(&mut self, items: usize, clusters: usize) {
        self.items.truncate(items);
        // The first cluster dropped has the sums of those before it.
        self.clusters.truncate(clusters + 1);
        while self.backward.pop_if(|&mut at| at >= clusters).is_some() {}
    }

    /// The advance of clusters `range` in pixels, exact. O(1).
    pub fn advance(&self, range: Range<usize>) -> f64 {
        self.clusters[range.end].x - self.clusters[range.start].x
    }

    /// The justification opportunities at the boundaries between clusters
    /// `first` to `last`. O(1).
    pub fn opportunities(&self, first: usize, last: usize) -> usize {
        (self.clusters[last].opportunities - self.clusters[first].opportunities) as usize
    }

    /// Whether `item`, one of its items, is a tab, which is one alone. O(1).
    pub fn is_tab(&self, item: &Item) -> bool {
        self.clusters[item.shaped.clusters.start].kind == Kind::Tab
    }

    /// Pushes `cluster`, advancing `advance` pixels. O(1).
    pub fn push(&mut self, cluster: Cluster, advance: f32) {
        let at = self.count();
        // The end mark has the sums of those before it.
        let Cluster {
            x,
            mut opportunities,
            ..
        } = self.clusters[at];
        if at > 0 && opens(&self.clusters[at - 1], &cluster) {
            opportunities += 1;
        }
        self.clusters[at] = Cluster {
            x,
            opportunities,
            ..cluster
        };
        self.clusters.push(Cluster {
            x: x + f64::from(advance),
            opportunities,
            ..Cluster::blank(0..0, Kind::Break)
        });
        if advance < 0.0 {
            self.backward.push(at);
        }
    }

    /// Pushes `item`, whose clusters are those from `first` on, with its
    /// glyphs `run` at `scale`. O(1).
    pub fn push_item(
        &mut self,
        mut item: Item,
        first: usize,
        run: Option<Arc<ShapedRun>>,
        scale: f32,
    ) {
        let metrics = item.face.as_ref().map_or([0.0; 3], |face| {
            let [ascent, descent, line_gap] = self::metrics(face, scale);
            [ascent + item.shift, descent - item.shift, line_gap]
        });
        item.shaped = Shaped {
            run,
            clusters: first..self.count(),
            scale,
            metrics,
        };
        self.items.push(item);
    }

    /// Shapes `item` of the paragraph `source`, whose range starts and ends
    /// at grapheme boundaries, and pushes it: its text in its face, script,
    /// and direction with its style's size, language, and features, which
    /// apply to the whole range, through `cache`; without a face, a cluster
    /// per grapheme cluster without glyphs or advance. A tab, which is an
    /// item alone, is not shaped, and has no advance until its line gives it
    /// one ([`Shapes::push_tab`]). O(range), plus [`ShapeCache::shape`]'s
    /// cost.
    pub fn shape(&mut self, cache: &mut ShapeCache, source: &Source, item: Item) {
        let style = &source.spans[item.span].styled.style;
        let size = pixels(style);
        let first = self.count();
        let Some(face) = &item.face else {
            let mut start = item.range.start;
            for at in item.range.start + 1..=item.range.end {
                if source.flags[at] & GRAPHEME != 0 {
                    self.group(source, &item, &[], Group::blank(start..at));
                    start = at;
                }
            }
            return self.push_item(item, first, None, 0.0);
        };
        if &source.text[item.range.clone()] == "\t" {
            let scale = size / f32::from(face.face().units_per_em().max(1));
            return self.push_tab(item, 0.0, scale);
        }
        let run = Run {
            text: source.text,
            range: item.range.clone(),
            script: item.script,
            language: &style.language,
            direction: item.direction(),
            size: size.round() as u16,
        };
        let whole = |feature: &Feature| Feature {
            start: 0,
            end: Feature::GLOBAL_END,
            ..*feature
        };
        let features: Vec<Feature> = style.features.iter().map(whole).collect();
        let run = cache.shape(face, &run, &features);
        let scale = size / f32::from(run.units_per_em.max(1));
        self.groups(source, &item, &run.glyphs, scale);
        self.push_item(item, first, Some(run), scale);
    }

    /// Pushes the tab `item`, which advances `advance` pixels, at `scale`.
    /// O(1).
    pub fn push_tab(&mut self, item: Item, advance: f32, scale: f32) {
        let first = self.count();
        self.push(Cluster::blank(item.range.clone(), Kind::Tab), advance);
        self.push_item(item, first, None, scale);
    }

    /// Pushes the ellipsis `item`, shaped as `alone`, over the text it hides:
    /// one cluster, without glyphs when the item has no face. O(1).
    pub fn push_ellipsis(&mut self, item: Item, alone: Option<Alone>) {
        let first = self.count();
        let (run, scale, advance) = match alone {
            Some(alone) => (Some(alone.run), alone.scale, alone.advance),
            None => (None, 0.0, 0.0),
        };
        let cluster = Cluster {
            last_glyph: run.as_ref().map_or(0, |run| run.glyphs.len()) as u32,
            ..Cluster::blank(item.range.clone(), Kind::Ellipsis)
        };
        self.push(cluster, advance);
        self.push_item(item, first, run, scale);
    }

    /// Pushes the clusters of `item` of `source`, whose `glyphs`, in visual
    /// order (reversed right to left), have cluster values that are byte
    /// offsets from its start: each run of glyphs with one value, in logical
    /// order, takes the characters up to the next, the first from the item's
    /// start. A value out of logical order joins the cluster before it, as
    /// does one inside a grapheme cluster (UAX #29), which shaping may part,
    /// such as a conjunct its face does not form; and an item without glyphs
    /// is one cluster without glyphs. O(glyphs + range), plus the ligatures'
    /// carets.
    fn groups(&mut self, source: &Source, item: &Item, glyphs: &[ShapedGlyph], scale: f32) {
        let Range { start, end } = item.range;
        let (count, rtl) = (glyphs.len(), item.rtl());
        let mut group = Group {
            scale,
            ..Group::blank(start..end)
        };
        // The cluster value of the group's first glyph.
        let mut value = start;
        for i in 0..count {
            let g = if rtl { count - 1 - i } else { i };
            let glyph = &glyphs[g];
            let at = start + (glyph.cluster as usize).min(end - start - 1);
            let advance = glyph.x_advance as f32 * scale;
            if i > 0 && (at <= value || source.flags[at] & GRAPHEME == 0) {
                group.glyphs = group.glyphs.start.min(g)..group.glyphs.end.max(g + 1);
                group.advance += advance;
                group.unsafe_before |= glyph.unsafe_to_break && at <= value;
                continue;
            }
            let mut from = start;
            if i > 0 {
                from = at;
                group.range.end = at;
                self.group(source, item, glyphs, group);
            }
            value = at;
            group = Group {
                range: from..end,
                glyphs: g..g + 1,
                advance,
                scale,
                unsafe_before: glyph.unsafe_to_break,
            };
        }
        self.group(source, item, glyphs, group);
    }

    /// Pushes the cluster `group` of `item` of `source`, which has `glyphs`:
    /// its kind and justification class from its characters ([`classify`]),
    /// and parted ([`Shapes::parts`]) where it spans several grapheme
    /// clusters. O(group), plus [`ligature_carets`].
    fn group(&mut self, source: &Source, item: &Item, glyphs: &[ShapedGlyph], group: Group) {
        let Range { start, end } = group.range;
        let at_level = item.level == source.level;
        let (kind, widens) = classify(&source.text[start..end], at_level);
        let cluster = Cluster {
            first_glyph: group.glyphs.start as u32,
            last_glyph: group.glyphs.end as u32,
            widens,
            // A break between two items is safe.
            unsafe_before: group.unsafe_before && start > item.range.start,
            ..Cluster::blank(start..end, kind)
        };
        let advance = match kind {
            Kind::Break => 0.0,
            _ => on_grid(group.advance),
        };
        let mut inside = source.flags[start + 1..end].iter();
        if inside.all(|&flag| flag & GRAPHEME == 0) {
            self.push(cluster, advance);
        } else {
            self.parts(
                source,
                item,
                &glyphs[group.glyphs],
                group.scale,
                (cluster, advance),
            );
        }
    }

    /// Pushes `cluster`, of `glyphs` in `item` at `scale` advancing `advance`
    /// pixels, parted into the grapheme clusters of `source` that it spans:
    /// the first has the glyphs, and each its part of the advance, from the
    /// leading side, by the carets of a ligature among them ([`by_carets`]),
    /// else [`equally`]. A break before any part but the first is unsafe, as
    /// it draws the characters as themselves. O(cluster) plus
    /// [`ligature_carets`].
    fn parts(
        &mut self,
        source: &Source,
        item: &Item,
        glyphs: &[ShapedGlyph],
        scale: f32,
        (cluster, advance): (Cluster, f32),
    ) {
        let range = cluster.range();
        let mut bounds = vec![range.start];
        bounds.extend((range.start + 1..range.end).filter(|&at| source.flags[at] & GRAPHEME != 0));
        bounds.push(range.end);
        let texts: Vec<&str> = bounds
            .windows(2)
            .map(|b| &source.text[b[0]..b[1]])
            .collect();
        let ppem = pixels(&source.spans[item.span].styled.style).round() as u16;
        // More carets than there are places between the characters fit no
        // parts.
        let most = source.text[range].chars().count() - 1;
        let carets = ligature_carets(item, glyphs, most, ppem, scale, advance);
        let ends = carets
            .and_then(|carets| by_carets(&texts, &carets, advance))
            .unwrap_or_else(|| equally(&texts, advance));
        let mut before = 0.0;
        for (k, bound) in bounds.windows(2).enumerate() {
            let after = ends.get(k).map_or(advance, |&end| on_grid(end));
            let part = Cluster {
                start: bound[0] as u32,
                end: bound[1] as u32,
                first_glyph: match k {
                    0 => cluster.first_glyph,
                    _ => cluster.last_glyph,
                },
                unsafe_before: k > 0 || cluster.unsafe_before,
                inner: k > 0,
                ..cluster
            };
            self.push(part, after - before);
            before = after;
        }
    }
}

/// The glyphs shaping gives a range of an item, before they are a cluster.
struct Group {
    range: Range<usize>,
    glyphs: Range<usize>,
    /// Their advance in pixels, at `scale` pixels per font unit.
    advance: f32,
    scale: f32,
    unsafe_before: bool,
}

impl Group {
    /// `range` without glyphs.
    fn blank(range: Range<usize>) -> Group {
        Group {
            range,
            glyphs: 0..0,
            advance: 0.0,
            scale: 0.0,
            unsafe_before: false,
        }
    }
}

/// The ascent, descent, and line gap of `face` at `scale` pixels per
/// font unit. O(1).
pub(super) fn metrics(face: &FaceInstance, scale: f32) -> [f32; 3] {
    let m = face.metrics();
    [m.ascender * scale, -m.descender * scale, m.line_gap * scale]
}

/// The parts of a pixel cluster advances and line heights are multiples of.
const GRID: f32 = 65_536.0;

/// `length` rounded to a multiple of 1 / [`GRID`] px, so that in `f64` sums
/// of lengths are exact, whatever their order, up to 2³⁷ px. O(1).
pub(super) fn on_grid(length: f32) -> f32 {
    (length * GRID).round_ties_even() / GRID
}

/// The pixels per em of `style`: its size, up to [`u16::MAX`], the most a
/// font's tables can be asked for, which keeps every position finite; 0
/// when it is negative or not finite. O(1).
pub(super) fn pixels(style: &Style) -> f32 {
    if style.size.is_finite() && style.size > 0.0 {
        style.size.min(f32::from(u16::MAX))
    } else {
        0.0
    }
}

/// A text shaped apart from any paragraph.
pub(super) struct Alone {
    pub run: Arc<ShapedRun>,
    /// Pixels per font unit.
    pub scale: f32,
    /// Its advance in pixels, on the grid ([`on_grid`]).
    pub advance: f32,
}

/// `text` of the Common script shaped alone through `cache` in `face` and
/// `direction` with `style`'s size and language, without its features.
/// O(text), plus [`ShapeCache::shape`]'s cost.
pub(super) fn shape_alone(
    cache: &mut ShapeCache,
    face: &FaceInstance,
    style: &Style,
    text: &str,
    direction: Direction,
) -> Alone {
    let size = pixels(style);
    let run = Run {
        text,
        range: 0..text.len(),
        script: Script::Common,
        language: &style.language,
        direction,
        size: size.round() as u16,
    };
    let run = cache.shape(face, &run, &[]);
    let scale = size / f32::from(run.units_per_em.max(1));
    let advance: f32 = run.glyphs.iter().map(|g| g.x_advance as f32).sum();
    Alone {
        run,
        scale,
        advance: on_grid(advance * scale),
    }
}

/// The kind and the justification class of a cluster of characters `text`,
/// in an item at its paragraph's embedding level (`at_level`) or not: a
/// separator, white space that hangs ([`hanging_space`]), or content; and
/// widened around it where any character is of a block script, else after it
/// where its first separates words. O(text).
fn classify(text: &str, at_level: bool) -> (Kind, Widens) {
    let (mut breaks, mut hangs, mut block) = (true, true, false);
    for c in text.chars() {
        let properties = props::get(c);
        breaks &= separates(properties);
        hangs &= hanging_space(c, properties, at_level);
        block |= is_block(properties);
    }
    let kind = match (breaks, hangs) {
        (true, _) => Kind::Break,
        (_, true) => Kind::Space,
        _ => Kind::Content,
    };
    let widens = if block {
        Widens::Around
    } else if text.chars().next().is_some_and(is_word_separator) {
        Widens::After
    } else {
        Widens::Nowhere
    };
    (kind, widens)
}

/// Whether `c` separates lines or paragraphs ([`separates`]). O(1).
pub(super) fn is_break(c: char) -> bool {
    separates(props::get(c))
}

/// Whether a character of `properties` separates lines or paragraphs: a
/// mandatory break of UAX #14 (BK, CR, LF, NL) or a paragraph separator of
/// UAX #9 (B). O(1).
fn separates(properties: &Properties) -> bool {
    matches!(
        properties.line_break,
        LineBreak::BK | LineBreak::CR | LineBreak::LF | LineBreak::NL
    ) || properties.bidi_class == BidiClass::B
}

/// Whether `c` is white space as CSS Text 3 (4.1.2) hangs it: a tab, or
/// a space or other space separator (`Zs` but U+00A0 NO-BREAK SPACE).
/// O(1).
pub(super) fn is_space(c: char) -> bool {
    white(c, props::get(c))
}

/// [`is_space`] of `c`, which has `properties`. O(1).
fn white(c: char, properties: &Properties) -> bool {
    c == '\t' || (properties.general_category == GeneralCategory::Zs && c != '\u{A0}')
}

/// Whether `c`, which has `properties`, in an item at its paragraph's
/// embedding level (`at_level`) or not, is white space that hangs at the end
/// of a line. CSS Text 3 hangs the white space ([`is_space`]) that ends a
/// line after bidi reordering. L1 puts the classes it resets at the
/// paragraph's level, so at the line's end; U+202F NARROW NO-BREAK SPACE, of
/// class CS, keeps its item's level, which surely puts it there when that is
/// the paragraph's. Above it, U+202F stays content, even where L2 leaves it
/// at the line's end. O(1).
fn hanging_space(c: char, properties: &Properties, at_level: bool) -> bool {
    white(c, properties) && (at_level || bidi::resets_at_line_end(properties.bidi_class))
}

/// Whether `c` separates words, which inter-word justification widens:
/// CSS Text 3's word-separator characters. O(1).
fn is_word_separator(c: char) -> bool {
    matches!(
        c,
        '\u{20}' | '\u{A0}' | '\u{1361}' | '\u{10100}' | '\u{10101}' | '\u{1039F}' | '\u{1091F}'
    )
}

/// Whether a character of `properties` belongs to CSS Text 3's block scripts
/// (Bopomofo, Han, Hangul, Hiragana, Katakana, and Yi) or is wide or
/// fullwidth, which inter-character justification spaces. O(1).
fn is_block(properties: &Properties) -> bool {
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

/// How far from the leading side of a ligature that advances `advance`
/// pixels its parts of `texts` end, but the last: at its `carets`, when
/// there is one between each two parts or each two characters, kept in
/// order and within the advance. O(texts).
fn by_carets(texts: &[&str], carets: &[f32], advance: f32) -> Option<Vec<f32>> {
    let characters = |text: &&str| text.chars().count();
    let each_character = carets.len() + 1 == texts.iter().map(characters).sum();
    if !(advance > 0.0 && (each_character || carets.len() + 1 == texts.len())) {
        return None;
    }
    let (mut count, mut least) = (0, 0.0);
    let end = |text: &&str| {
        count += if carets.len() + 1 == texts.len() {
            1
        } else {
            characters(text)
        };
        least = carets[count - 1].clamp(least, advance);
        least
    };
    Some(texts[..texts.len() - 1].iter().map(end).collect())
}

/// How far from the leading side of a ligature that advances `advance`
/// pixels its parts of `texts` end, but the last, when they are equal,
/// except that one whose characters shaping hides takes nothing, unless all
/// are. O(texts).
fn equally(texts: &[&str], advance: f32) -> Vec<f32> {
    let hidden = |text: &&str| text.chars().all(|c| is_default_ignorable(u32::from(c)));
    let all = texts.iter().all(hidden);
    let shown = |text: &&str| all || !hidden(text);
    let total = texts.iter().filter(|text| shown(text)).count() as f32;
    let mut count = 0;
    let end = |text: &&str| {
        count += usize::from(shown(text));
        advance * count as f32 / total
    };
    texts[..texts.len() - 1].iter().map(end).collect()
}

/// The carets that `GDEF` gives the first ligature with up to `most` of them
/// among `glyphs`, one cluster's of `item` with an advance of `advance`
/// pixels at `scale` and `ppem`, in pixels from the cluster's leading side,
/// in the font's order from there. O(g × log l + c × r) for g glyphs, l
/// ligatures with carets, c carets, up to `most`, and r regions of a caret's
/// variation delta set, as [`Gdef::lig_carets`].
fn ligature_carets(
    item: &Item,
    glyphs: &[ShapedGlyph],
    most: usize,
    ppem: u16,
    scale: f32,
    advance: f32,
) -> Option<Vec<f32>> {
    let instance = item.face.as_ref()?;
    let face = instance.face();
    let range = face.layout().gdef.clone()?;
    let gdef = Gdef::parse(face.font().data().get(range)?).ok()?;
    let mut pen = 0.0;
    for glyph in glyphs {
        let origin = pen + glyph.x_offset as f32 * scale;
        pen += glyph.x_advance as f32 * scale;
        let (id, upem) = (glyph.glyph, face.units_per_em());
        let Some(carets) = gdef.lig_carets(id, most, ppem, upem, instance.layout_scalars()) else {
            continue;
        };
        let x = carets.iter().map(|caret| origin + caret * scale);
        return Some(if item.rtl() {
            x.rev().map(|x| advance - x).collect()
        } else {
            x.collect()
        });
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::breaking::flags;
    use crate::layout::faces::Styled;
    use crate::layout::{Decoration, Faces};
    use crate::test_fonts;

    #[test]
    fn clusters_partition_their_range_in_logical_order() {
        let [mono, ..] = test_fonts::bundled();
        let face = FaceInstance::new(mono, &[]);
        let text = "x ab\ncd";
        let item = |range, level| Item {
            range,
            face: Some(face.clone()),
            script: Script::Latin,
            presentation: Presentation::Text,
            span: 0,
            level,
            shift: 0.0,
            shaped: Shaped::default(),
        };
        let style = Style {
            faces: Faces::Chain(vec![face.clone()]),
            size: 20.0,
            features: Vec::new(),
            language: String::new(),
            color: [0.0, 0.0, 0.0, 1.0],
            decoration: Decoration::default(),
        };
        let source = Source {
            text,
            spans: &[Span {
                end: text.len(),
                styled: Styled::new(&style, None),
            }],
            level: 0,
            flags: &flags(text, false),
        };
        let mut cache = ShapeCache::new();
        let mut shape = |item| {
            let mut shapes = Shapes::with_capacity(0);
            shapes.shape(&mut cache, &source, item);
            shapes
        };
        for level in [0, 1] {
            let shapes = shape(item(2..7, level));
            let clusters = &shapes.clusters[..shapes.count()];
            let ranges: Vec<Range<usize>> = clusters.iter().map(Cluster::range).collect();
            assert_eq!(ranges, [2..3, 3..4, 4..5, 5..6, 6..7]);
            assert_eq!(clusters[2].kind, Kind::Break);
            assert_eq!(shapes.advance(2..3), 0.0);
            // Comic Mono advances 1.116 of 2.048 units.
            assert_eq!(shapes.advance(0..1), 1116.0 * 20.0 / 2048.0);
            // Right to left, the first logical cluster's glyph is last.
            assert_eq!(clusters[0].glyphs(), if level == 0 { 0..1 } else { 4..5 });
        }
        let shapes = shape(item(0..2, 0));
        let spaces = [shapes.clusters[0].kind, shapes.clusters[1].kind];
        assert_eq!(spaces, [Kind::Content, Kind::Space]);
    }
}
