//! Shaping for paragraph layout (`docs/design.md`, Paragraph layout, step
//! 2): an item, or the piece of one that a line break cuts, shaped through
//! the caller's cache with up to [`CONTEXT`](crate::shape::CONTEXT)
//! characters of its paragraph on each side, and its glyphs grouped into
//! clusters in logical order, one for each grapheme cluster, with their
//! advances in pixels and whether a break before them is safe. A ligature
//! over several grapheme clusters is parted into theirs at the carets that
//! `GDEF` gives it, else equally. Offsets count from the paragraph's start.

use std::cmp::Ordering;
use std::ops::Range;
use std::sync::Arc;

use crate::face::FaceInstance;
use crate::shape::{
    Direction, Feature, Run, ShapeCache, ShapedGlyph, ShapedRun, is_default_ignorable,
};
use crate::unicode::bidi;
use crate::unicode::props::{
    self, BidiClass, EastAsianWidth, GeneralCategory, LineBreak, Place, Properties, Script,
};

use super::breaking::GRAPHEME;
use super::faces::{Span, Styled};
use super::itemize::{Presentation, is_own};
use super::spacing::{self, Space, is_cursive};
use super::{InlineBox, Style};
use crate::tables::base::{Baseline, Baselines};

/// What shaping and breaking the items of a bidi paragraph read of it.
#[derive(Clone, Debug)]
pub(super) struct Source {
    pub text: Box<str>,
    /// Its style spans: they partition its text in order, none empty but
    /// the last where it gives the empty line after the text its style.
    /// Spans of one style never meet.
    pub spans: Vec<Span>,
    /// Its embedding level.
    pub level: u8,
    /// Its break [`flags`](super::breaking::flags).
    pub flags: Vec<u8>,
    /// Whether any of its styles has letter spacing.
    pub spaced: bool,
    /// Whether its lines are vertical.
    pub vertical: bool,
}

/// U+FFFC OBJECT REPLACEMENT CHARACTER, which stands for a box.
pub(super) const BOX: char = '\u{fffc}';

impl Source {
    /// How a character that is not upright on a vertical line stands on its
    /// lines. O(1).
    pub fn lying(&self) -> Orientation {
        match self.vertical {
            true => Orientation::Turned,
            false => Orientation::Level,
        }
    }

    /// The box that `item`, one of the paragraph's, stands for, if any, its
    /// lengths as they are laid out ([`length`]). O(1).
    pub fn inline_box(&self, item: &Item) -> Option<InlineBox> {
        let given = self.spans[item.span].styled.style.inline_box?;
        let is_box = self.text[item.range.clone()].starts_with(BOX);
        is_box.then(|| InlineBox {
            width: length(given.width).max(0.0),
            ascent: length(given.ascent),
            descent: length(given.descent),
        })
    }
}

/// How an item's glyphs stand on their line.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Orientation {
    /// Upright on a horizontal line.
    #[default]
    Level,
    /// On a vertical line, turned with it.
    Turned,
    /// On a vertical line, upright, one below the other.
    Upright,
}

/// An item: a range of one face, script, presentation, orientation, style
/// span, and bidi level; of no face when its span's style resolves to none,
/// so it draws nothing. Or a piece of one, shaped again.
#[derive(Clone, Debug)]
pub(super) struct Item {
    pub range: Range<usize>,
    pub face: Option<FaceInstance>,
    pub script: Script,
    pub presentation: Presentation,
    /// The index of its style span.
    pub span: usize,
    pub level: u8,
    pub orientation: Orientation,
    /// How its paragraph's lines set it ([`ScriptMetrics::on`]).
    pub setting: Setting,
    /// What shaping gives it ([`Shapes::shape`]).
    pub shaped: Shaped,
}

/// How an item stands on its lines.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Setting {
    /// Pixels per font unit.
    pub scale: f32,
    /// How far in pixels its glyphs' pen moves above its line's baseline.
    pub shift: f32,
    /// The ascent, descent, and line gap of its face in pixels, the ascent
    /// and descent from its line's baseline, one of them negative where all of
    /// it lies on the other side; or those that a set line height gives
    /// ([`Frame::strut`]), for a fallback face raised to hold it ([`raised`]).
    /// Its lines take the largest of their items'.
    pub metrics: [f32; 3],
    /// Half its style's letter spacing in pixels ([`spacing::half`]).
    pub spacing: f32,
}

/// What a face gives text of one script at one size: zeros and the default
/// baselines without a face.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct ScriptMetrics {
    /// Pixels per em.
    size: f32,
    /// Pixels per font unit.
    pub scale: f32,
    /// Its ascent, descent, and line gap in pixels, the gap not negative.
    pub metrics: [f32; 3],
    pub baselines: Baselines,
    /// Half its style's letter spacing in pixels ([`spacing::half`]).
    pub spacing: f32,
    /// Whether the face is another than its style's first.
    pub fallback: bool,
}

/// What the dominant run of a paragraph ([`dominant`]) gives its lines.
#[derive(Clone, Debug, Default)]
pub(super) struct Frame {
    /// The paragraph's baseline table.
    pub baselines: Baselines,
    /// The height of the central baseline of a vertical line in it
    /// ([`ScriptMetrics::central`]).
    central: f32,
    /// How far above its alphabetic baseline text turned on that line has the
    /// central one, per em: one height for all of a paragraph's, so that words in
    /// any faces lie level. In an `f64`, times its size it is the very height it
    /// comes from. Without a turned item, that of the text's own face.
    turned: Option<f64>,
    /// The ascent, descent, and line gap that text in the first faces of its
    /// styles has where the height of its lines is set.
    pub strut: Option<[f32; 3]>,
}

impl Frame {
    /// The frame of a paragraph whose dominant run has `metrics`, and the
    /// [`turned`] item of its vertical lines, if any, those of `word`. O(1).
    pub fn new(metrics: &ScriptMetrics, word: Option<&ScriptMetrics>) -> Frame {
        Frame {
            baselines: metrics.baselines,
            central: metrics.central(),
            turned: word.map(|word| f64::from(word.central()) / f64::from(word.size)),
            strut: None,
        }
    }

    /// The height above the line's baseline of the one that a box in
    /// `orientation` stands on: the alphabetic one, or on a vertical line the
    /// central one. O(1).
    pub fn under_box(&self, orientation: Orientation) -> f32 {
        match orientation {
            Orientation::Level => self.baselines.alphabetic(),
            Orientation::Turned | Orientation::Upright => self.central,
        }
    }
}

/// The ascent, descent, and line gap `strut` with room for a face of the ascent
/// and descent `own`, so that lines of that face alone do not overlap: higher by
/// what `own` exceeds it in sum, on the side or sides where `own` reaches past
/// it. O(1).
fn raised(strut: [f32; 3], own: [f32; 2]) -> [f32; 3] {
    let [above, below, line_gap] = strut;
    let (up, down) = (own[0] - above, own[1] - below);
    let excess = (up + down).max(0.0);
    let (up, down) = (up.clamp(0.0, excess), down.clamp(0.0, excess));
    [above + up, below + down, line_gap]
}

impl ScriptMetrics {
    /// What the first face of `styled` gives text of it in Common script.
    /// O(as for [`ScriptMetrics::new`]).
    pub fn first(styled: &Styled) -> ScriptMetrics {
        ScriptMetrics::new(styled.faces.first.as_ref(), Script::Common, styled)
    }

    /// What `face` gives text of `script` in the style `styled`. O(as for
    /// [`FaceInstance::baselines`]).
    pub fn new(face: Option<&FaceInstance>, script: Script, styled: &Styled) -> ScriptMetrics {
        face.map_or_else(ScriptMetrics::default, |face| {
            let size = pixels(&styled.style);
            let scale = size / f32::from(face.face().units_per_em().max(1));
            let m = face.metrics();
            // CSS Inline 3 (3.2.2) floors it at zero.
            let line_gap = m.line_gap.max(0.0);
            ScriptMetrics {
                size,
                scale,
                metrics: [m.ascender * scale, -m.descender * scale, line_gap * scale],
                baselines: face.baselines(script, size),
                spacing: spacing::half(&styled.style),
                fallback: styled.faces.first.as_ref() != Some(face),
            }
        })
    }

    /// The height above its glyphs' origin that lies halfway between its
    /// ascender and descender.
    fn middle(&self) -> f32 {
        (self.metrics[0] - self.metrics[1]) / 2.0
    }

    /// The height of its central baseline above its glyphs' origin: halfway
    /// between the edges of its ideographic em box, or without one its
    /// [`middle`](ScriptMetrics::middle) (CSS Writing Modes 4, 4.2). O(1).
    fn central(&self) -> f32 {
        let edges = [Baseline::IdeographicUnder, Baseline::IdeographicOver];
        match edges.map(|edge| self.baselines.get(edge)) {
            [Some(under), Some(over)] => (under + over) / 2.0,
            _ => self.middle(),
        }
    }

    /// Text of it in `orientation` on a line where `frame`, its paragraph's,
    /// puts its baselines: so that its dominant baseline lies on the table's
    /// same baseline when both give it, else its alphabetic baseline on the
    /// table's. On a vertical line the central baselines meet (CSS Writing Modes
    /// 4, 4.2): upright glyphs have their pen there and take as much room on
    /// either side, and turned text has it at the height that `frame` gives all of
    /// the paragraph's. O(1).
    pub fn on(&self, frame: &Frame, orientation: Orientation) -> Setting {
        let (own, table) = (&self.baselines, &frame.baselines);
        // How far its glyphs move, and its ascent and descent.
        let (shift, moved) = match orientation {
            Orientation::Level => {
                let shift = match (table.get(own.dominant), own.get(own.dominant)) {
                    (Some(line), Some(run)) => line - run,
                    _ => table.alphabetic() - own.alphabetic(),
                };
                (shift, shift)
            }
            Orientation::Turned => {
                let own = self.central();
                let level = |height| (height * f64::from(self.size)) as f32;
                let shift = frame.central - frame.turned.map_or(own, level);
                // It takes as much room on either side of its own central baseline.
                (shift, shift + (own - self.middle()))
            }
            Orientation::Upright => (frame.central, frame.central - self.middle()),
        };
        let [ascent, descent, line_gap] = self.metrics;
        let (ascent, descent) = (ascent + moved, descent - moved);
        Setting {
            scale: self.scale,
            shift,
            metrics: match frame.strut {
                None => [ascent, descent, line_gap],
                Some(strut) if self.fallback => raised(strut, [ascent, descent]),
                Some(strut) => strut,
            },
            spacing: self.spacing,
        }
    }
}

/// A shaping of an item: nothing before it is shaped.
#[derive(Clone, Debug, Default)]
pub(super) struct Shaped {
    /// Its glyphs, which layouts of the same text share through the cache;
    /// none without a face.
    pub run: Option<Arc<ShapedRun>>,
    /// Its clusters in its [`Shapes`], which partition its range in order.
    pub clusters: Range<usize>,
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

    /// The direction it is shaped in: a turned item's is that of its text
    /// on a horizontal line. O(1).
    pub fn direction(&self) -> Direction {
        match (self.orientation, self.rtl()) {
            (Orientation::Upright, false) => Direction::TopToBottom,
            (Orientation::Upright, true) => Direction::BottomToTop,
            (_, false) => Direction::LeftToRight,
            (_, true) => Direction::RightToLeft,
        }
    }

    /// Its glyphs in visual order. O(1).
    pub fn glyphs(&self) -> &[ShapedGlyph] {
        self.shaped.run.as_ref().map_or(&[], |run| &run.glyphs)
    }
}

/// The dominant run of a paragraph whose items are `items`, whose baselines
/// are its baseline table, as OpenType's `BASE` defines baselines relative to
/// one run of one script at one size: its first item with a face and a script
/// of its own ([`is_own`]), else its first with a face. O(items).
pub(super) fn dominant(items: &[Item]) -> Option<&Item> {
    let mut with_face = items.iter().filter(|item| item.face.is_some());
    let own = with_face.clone().find(|item| is_own(item.script));
    own.or_else(|| with_face.next())
}

/// The item among the paragraph `text`'s `items`, in `spans`, that is centred on
/// its vertical lines, and with which the other turned ones lie level: the first
/// turned one with a letter or a number, so that a foreign word in Han text is
/// centred whatever marks and spaces lie before it, else the first turned one.
/// None without a turned item with a face and a size. O(n) for n characters.
pub(super) fn turned<'a>(items: &'a [Item], text: &str, spans: &[Span]) -> Option<&'a Item> {
    let sized = |item: &Item| pixels(&spans[item.span].styled.style) > 0.0;
    let mut lying = items.iter().filter(|item| {
        item.orientation == Orientation::Turned && item.face.is_some() && sized(item)
    });
    let word = |item: &&Item| text[item.range.clone()].chars().any(is_alphanumeric);
    lying.clone().find(word).or_else(|| lying.next())
}

/// What a cluster's characters are, for line breaking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    /// Anything drawn.
    Content,
    /// Only characters that shaping hides, which draw nothing. Letter spacing
    /// and justification pass over them, and white space before them hangs as
    /// though they were not there.
    Hidden,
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
    /// Whether a cluster of this kind is no content at the end of a line: it
    /// hangs there, or is hidden.
    pub fn hangs(self) -> bool {
        matches!(self, Kind::Hidden | Kind::Space | Kind::Tab | Kind::Break)
    }
}

/// Where justification may widen a line at a cluster (CSS Text 3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Widens {
    Nowhere,
    /// After it, in a line that has none of the last two: its first character is
    /// of a clustered script and goes on with a syllable ([`widens_loosely`]).
    LooselyAfter,
    /// On either side, in such a line: its first character is another of a
    /// clustered script.
    LooselyAround,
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
    /// Its glyphs in its item's, which are in visual order; the first part of
    /// a ligature that shows has them all.
    first_glyph: u32,
    last_glyph: u32,
    /// The justification opportunities between the clusters up to it
    /// ([`opens`]).
    opportunities: u32,
    pub kind: Kind,
    /// Of a hidden cluster, that of the cluster before it where that is
    /// [`Widens::After`] or [`Widens::Around`].
    pub widens: Widens,
    /// A break before it would shape differently (HarfBuzz's
    /// `UNSAFE_TO_BREAK`); never at an item's start, where it is safe.
    pub unsafe_before: bool,
    /// It is a part of a ligature after the first that shows. The parts have
    /// the kind and the justification class of the whole, or of its characters'
    /// clustered script each its own, and no space goes between them.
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
    /// The clusters that advance less than nothing, in order, with their
    /// letter spacing or without it.
    pub backward: Vec<usize>,
    /// The letter spacing of the clusters, none in a paragraph without any: it
    /// is in the sums too.
    spaces: Vec<Space>,
    /// For each cluster of an item of a clustered script, the boundaries of the
    /// item up to it that [`opens_loosely`] opens; 0 for those of other items
    /// before the last such one, and none after it.
    loose: Vec<u32>,
}

/// Whether justification may widen the boundary between `cluster` and
/// `next`, the cluster after it: after a word separator, and
/// on either side of a block-script character (CSS Text 3), but not inside
/// a ligature, and of the boundaries around hidden clusters only the last.
/// O(1).
fn opens(cluster: &Cluster, next: &Cluster) -> bool {
    let widens = cluster.widens >= Widens::After || next.widens == Widens::Around;
    widens && !next.inner && next.kind != Kind::Hidden
}

/// Whether justification may widen the boundary between two clusters that show,
/// of the classes `before` and `next`, in a line where it may widen no other:
/// on either side of a character of a clustered script (CSS Text 3), but not
/// inside a syllable. O(1).
pub(super) fn opens_loosely(before: Widens, next: Widens) -> bool {
    match next {
        Widens::LooselyAround => true,
        Widens::LooselyAfter => false,
        _ => matches!(before, Widens::LooselyAfter | Widens::LooselyAround),
    }
}

impl Shapes {
    /// No items, with room for `clusters` clusters.
    pub fn with_capacity(clusters: usize) -> Shapes {
        let mut shapes = Shapes {
            items: Vec::new(),
            clusters: Vec::with_capacity(clusters + 1),
            backward: Vec::new(),
            spaces: Vec::new(),
            loose: Vec::new(),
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
        // Each item has a cluster.
        if clusters >= self.count() {
            return;
        }
        self.items.truncate(items);
        // The first cluster dropped has the sums of those before it.
        self.clusters.truncate(clusters + 1);
        while self.backward.pop_if(|&mut at| at >= clusters).is_some() {}
        self.spaces.truncate(clusters);
        self.loose.truncate(clusters);
    }

    /// The advance of clusters `range` in pixels, their letter spacing with
    /// it, exact. O(1).
    pub fn advance(&self, range: Range<usize>) -> f64 {
        self.clusters[range.end].x - self.clusters[range.start].x
    }

    /// The justification opportunities at the boundaries between clusters
    /// `first` to `last` of one item: those of a line that has no other
    /// (`loose`, [`opens_loosely`]), or the others ([`opens`]). O(1).
    pub fn opportunities(&self, first: usize, last: usize, loose: bool) -> usize {
        let up_to = |k: usize| match loose {
            false => self.clusters[k].opportunities,
            true => self.loose.get(k).copied().unwrap_or_default(),
        };
        (up_to(last) - up_to(first)) as usize
    }

    /// Whether it has an item of a clustered script. O(1).
    pub fn loosens(&self) -> bool {
        !self.loose.is_empty()
    }

    /// Whether its clusters have letter spacing. O(1).
    pub fn spaced(&self) -> bool {
        !self.spaces.is_empty()
    }

    /// The letter spacing of cluster `k`. O(1).
    pub fn space(&self, k: usize) -> Space {
        self.spaces.get(k).copied().unwrap_or_default()
    }

    /// The letter spacing before the first of clusters `range` that shows, if
    /// any does. O(h) for the h hidden ones before it, O(1) without spacing.
    pub fn lead(&self, mut range: Range<usize>) -> Option<f64> {
        if !self.spaced() {
            return Some(0.0);
        }
        let shown = range.find(|&k| self.clusters[k].kind != Kind::Hidden)?;
        Some(f64::from(self.space(shown).lead))
    }

    /// The letter spacing after the last cluster up to `k` that shows, where
    /// `before` is that for the cluster before `k`. O(1).
    pub fn tail(&self, k: usize, before: f64) -> f64 {
        if !self.spaced() {
            return 0.0;
        }
        match self.clusters[k].kind {
            Kind::Hidden => before,
            _ => f64::from(self.space(k).tail),
        }
    }

    /// Pushes `cluster`, advancing `advance` pixels. O(1).
    pub fn push(&mut self, mut cluster: Cluster, advance: f32) {
        let at = self.count();
        // The end mark has the sums of those before it.
        let Cluster {
            x,
            mut opportunities,
            ..
        } = self.clusters[at];
        if at > 0 {
            let before = &self.clusters[at - 1];
            opportunities += u32::from(opens(before, &cluster));
            if cluster.kind == Kind::Hidden {
                cluster.widens = before.widens;
            }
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

    /// Gives the clusters from `first` on, which have no letter spacing,
    /// `spaces`, one for each. O(clusters from there on), amortised.
    pub fn set_apart(&mut self, first: usize, spaces: Vec<Space>) {
        while self.backward.pop_if(|&mut at| at >= first).is_some() {}
        let (mut start, mut added) = (self.clusters[first].x, 0.0);
        for (k, space) in (first..).zip(&spaces) {
            let end = &mut self.clusters[k + 1].x;
            let (advance, sum) = (*end - start, space.sum());
            (start, added) = (*end, added + sum);
            *end += added;
            if advance < 0.0 || advance + sum < 0.0 {
                self.backward.push(k);
            }
        }
        self.spaces.resize(first, Space::default());
        self.spaces.extend(spaces);
    }

    /// Pushes `item`, whose clusters are those from `first` on, with its
    /// glyphs `run`. O(1).
    pub fn push_item(&mut self, mut item: Item, first: usize, run: Option<Arc<ShapedRun>>) {
        item.shaped = Shaped {
            run,
            clusters: first..self.count(),
        };
        self.items.push(item);
    }

    /// Shapes `item` of the paragraph `source`, whose range starts and ends
    /// at grapheme boundaries, and pushes it: its text in its face, script,
    /// and direction with its style's size, language, and features, which
    /// apply to the whole range, through `cache`; without a face, a cluster
    /// per grapheme cluster without glyphs or advance. Letters that spacing
    /// parts form no optional ligature unless the features ask for it, by
    /// which alone spacing changes what is shaped. A box and a tab, each an
    /// item alone, are not shaped: the box is a cluster as wide as it is, and
    /// the tab has no advance until its line gives it one
    /// ([`Shapes::push_tab`]). O(range), plus [`ShapeCache::shape`]'s cost.
    pub fn shape(&mut self, cache: &mut ShapeCache, source: &Source, item: Item) {
        let style = &source.spans[item.span].styled.style;
        let first = self.count();
        if let Some(InlineBox { width, .. }) = source.inline_box(&item) {
            let alone = Group {
                advance: f64::from(width),
                ..Group::blank(item.range.clone())
            };
            self.group(source, &item, &[], alone);
            self.space_out(source, &item, first);
            return self.push_item(item, first, None);
        }
        let Some(face) = &item.face else {
            let mut start = item.range.start;
            for at in item.range.start + 1..=item.range.end {
                if source.flags[at] & GRAPHEME != 0 {
                    self.group(source, &item, &[], Group::blank(start..at));
                    start = at;
                }
            }
            self.loosen(source, &item, first);
            return self.push_item(item, first, None);
        };
        if &source.text[item.range.clone()] == "\t" {
            return self.push_tab(item, 0.0);
        }
        let run = Run {
            text: &source.text,
            range: item.range.clone(),
            script: item.script,
            language: &style.language,
            direction: item.direction(),
            size: pixels(style).round() as u16,
        };
        let whole = |feature: &Feature| Feature {
            range: None,
            ..*feature
        };
        let mut features = Vec::new();
        if item.setting.spacing != 0.0 && !is_cursive(item.script) {
            // The style's own come after them and win.
            features.extend([b"liga", b"clig"].map(|tag| Feature::new(tag, 0)));
        }
        features.extend(style.features.iter().map(whole));
        let mut run = cache.shape(face, &run, &features);
        if item.orientation == Orientation::Upright {
            run = Arc::new(along_line(&run));
        }
        self.groups(source, &item, &run.glyphs);
        self.loosen(source, &item, first);
        self.space_out(source, &item, first);
        self.push_item(item, first, Some(run));
    }

    /// Gives the clusters from `first` on, those of `item`, if it is of a
    /// clustered script, the justification class of such a script where they have
    /// no other, each part of a ligature its own, and counts the boundaries that
    /// it opens. O(range), and O(1) for an item of another script.
    fn loosen(&mut self, source: &Source, item: &Item, first: usize) {
        if !is_clustered(item.script) {
            return;
        }
        self.loose.resize(first, 0);
        let (mut count, mut before) = (0, Widens::Nowhere);
        let last = self.count();
        for cluster in &mut self.clusters[first..last] {
            if cluster.kind != Kind::Hidden {
                if cluster.widens == Widens::Nowhere {
                    cluster.widens = widens_loosely(&source.text[cluster.range()]);
                }
                count += u32::from(!cluster.inner && opens_loosely(before, cluster.widens));
                before = cluster.widens;
            }
            self.loose.push(count);
        }
    }

    /// Gives the clusters from `first` on, those of `item`, the letter spacing
    /// of its style ([`Space::about`]): none for a separator and for one that
    /// shaping hides, and none between the parts of a ligature. O(range), plus
    /// [`Space::about`], and O(1) in a paragraph without spacing.
    fn space_out(&mut self, source: &Source, item: &Item, first: usize) {
        if !source.spaced {
            return;
        }
        // Not its setting's, which comes of a face: a box may have none.
        let half = spacing::half(&source.spans[item.span].styled.style);
        let space = |pair: &[Cluster]| {
            let [cluster, next] = pair else {
                return Space::default();
            };
            if !matches!(cluster.kind, Kind::Content | Kind::Space) {
                return Space::default();
            }
            let part = cluster.inner || next.inner;
            let glyphs = if part { 0 } else { cluster.glyphs().len() };
            let space = Space::about(&source.text, cluster.range(), half, glyphs);
            Space {
                lead: if cluster.inner { 0.0 } else { space.lead },
                tail: if next.inner { 0.0 } else { space.tail },
                ..space
            }
        };
        let spaces = self.clusters[first..].windows(2).map(space).collect();
        self.set_apart(first, spaces);
    }

    /// Pushes the tab `item`, which advances `advance` pixels between its
    /// letter spacing. O(1).
    pub fn push_tab(&mut self, item: Item, advance: f32) {
        let first = self.count();
        let tab = Cluster::blank(item.range.clone(), Kind::Tab);
        self.push(tab, advance);
        let half = item.setting.spacing;
        if half != 0.0 {
            let space = Space {
                lead: half,
                tail: half,
                inside: 0.0,
            };
            self.set_apart(first, vec![space]);
        }
        self.push_item(item, first, None);
    }

    /// Pushes the ellipsis `item`, shaped as `alone`, over the text it hides:
    /// one cluster, without glyphs when the item has no face, its style's
    /// whole letter spacing before it. O(1).
    pub fn push_ellipsis(&mut self, item: Item, alone: Option<Alone>) {
        let first = self.count();
        let (run, advance) = match alone {
            Some(alone) => (Some(alone.run), alone.advance),
            None => (None, 0.0),
        };
        let cluster = Cluster {
            last_glyph: run.as_ref().map_or(0, |run| run.glyphs.len()) as u32,
            ..Cluster::blank(item.range.clone(), Kind::Ellipsis)
        };
        self.push(cluster, advance);
        if item.setting.spacing != 0.0 {
            let space = Space {
                lead: 2.0 * item.setting.spacing,
                ..Space::default()
            };
            self.set_apart(first, vec![space]);
        }
        self.push_item(item, first, run);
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
    fn groups(&mut self, source: &Source, item: &Item, glyphs: &[ShapedGlyph]) {
        let Range { start, end } = item.range;
        let (count, rtl, scale) = (glyphs.len(), item.rtl(), item.setting.scale);
        let mut group = Group::blank(start..end);
        // The cluster value of the group's first glyph.
        let mut value = start;
        for i in 0..count {
            let g = if rtl { count - 1 - i } else { i };
            let glyph = &glyphs[g];
            let at = start + (glyph.cluster as usize).min(end - start - 1);
            let advance = f64::from(glyph.x_advance as f32 * scale);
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
            _ => on_grid(group.advance as f32),
        };
        let mut inside = source.flags[start + 1..end].iter();
        if inside.all(|&flag| flag & GRAPHEME == 0) {
            self.push(cluster, advance);
        } else {
            self.parts(source, item, &glyphs[group.glyphs], (cluster, advance));
        }
    }

    /// Pushes `cluster`, of `glyphs` in `item` advancing `advance` pixels,
    /// parted into the grapheme clusters of `source` that it spans: the first
    /// that shaping does not hide begins the ligature and has the glyphs, and
    /// each has its part of the advance, from the leading side, by the carets of
    /// a ligature among them ([`by_carets`]), else [`equally`]. A break before
    /// any part but the first is unsafe, as it draws the characters as
    /// themselves. O(cluster) plus [`ligature_carets`].
    fn parts(
        &mut self,
        source: &Source,
        item: &Item,
        glyphs: &[ShapedGlyph],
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
        let carets = ligature_carets(item, glyphs, most, ppem, advance);
        let ends = carets
            .and_then(|carets| by_carets(&texts, &carets, advance))
            .unwrap_or_else(|| equally(&texts, advance));
        let first = texts.iter().position(|text| !is_hidden(text)).unwrap_or(0);
        let mut before = 0.0;
        for (k, bound) in bounds.windows(2).enumerate() {
            let after = ends.get(k).map_or(advance, |&end| on_grid(end));
            let (start, end) = (cluster.first_glyph, cluster.last_glyph);
            let (first_glyph, last_glyph) = match k.cmp(&first) {
                Ordering::Less => (start, start),
                Ordering::Equal => (start, end),
                Ordering::Greater => (end, end),
            };
            let part = Cluster {
                kind: match cluster.kind {
                    // One of them has its glyph, which stays undrawn.
                    Kind::Break => Kind::Break,
                    _ if is_hidden(texts[k]) => Kind::Hidden,
                    kind => kind,
                },
                start: bound[0] as u32,
                end: bound[1] as u32,
                first_glyph,
                last_glyph,
                unsafe_before: k > 0 || cluster.unsafe_before,
                inner: k > first,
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
    /// Their advance in pixels.
    advance: f64,
    unsafe_before: bool,
}

impl Group {
    /// `range` without glyphs.
    fn blank(range: Range<usize>) -> Group {
        Group {
            range,
            glyphs: 0..0,
            advance: 0.0,
            unsafe_before: false,
        }
    }
}

/// `run`, shaped from top to bottom, as its line sees it, which is turned a
/// quarter clockwise: down is along the line, and right is above its
/// baseline. O(glyphs).
fn along_line(run: &ShapedRun) -> ShapedRun {
    let along = |glyph: &ShapedGlyph| ShapedGlyph {
        x_advance: glyph.y_advance.saturating_neg(),
        y_advance: 0,
        x_offset: glyph.y_offset.saturating_neg(),
        y_offset: glyph.x_offset,
        ..*glyph
    };
    ShapedRun {
        glyphs: run.glyphs.iter().map(along).collect(),
        ..*run
    }
}

/// The parts of a pixel cluster advances and line heights are multiples of.
const GRID: f32 = 65_536.0;

/// `length` rounded to a multiple of 1 / [`GRID`] px, so that in `f64` sums
/// of lengths are exact, whatever their order, up to 2³⁷ px. O(1).
pub(super) fn on_grid(length: f32) -> f32 {
    (length * GRID).round_ties_even() / GRID
}

/// The pixels of a length that a caller gives, on the grid ([`on_grid`]):
/// within ±[`u16::MAX`], as [`pixels`] is, and 0 when it is not finite. O(1).
pub(super) fn length(given: f32) -> f32 {
    let most = f32::from(u16::MAX);
    match given.is_finite() {
        true => on_grid(given.clamp(-most, most)),
        false => 0.0,
    }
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
        advance: on_grid(advance * scale),
    }
}

/// Whether shaping hides all the characters of `text`. O(text).
pub(super) fn is_hidden(text: &str) -> bool {
    text.chars().all(|c| is_default_ignorable(u32::from(c)))
}

/// The kind and the justification class of a cluster of characters `text`,
/// in an item at its paragraph's embedding level (`at_level`) or not: hidden, a
/// separator or white space that hangs ([`hanging_space`]), among characters
/// that shaping hides or alone, or content; and widened around it where any
/// character is of a block script, else after it where the first that isn't
/// hidden separates words. O(text).
fn classify(text: &str, at_level: bool) -> (Kind, Widens) {
    let (mut breaks, mut hangs, mut first, mut block) = (true, true, None, false);
    for c in text.chars() {
        let place = Place::of(c);
        let properties = place.properties();
        let hides = properties.default_ignorable && is_default_ignorable(u32::from(c));
        breaks &= hides || is_break(place);
        hangs &= hides || hanging_space(c, place, at_level);
        first = first.or((!hides).then_some(c));
        block |= is_block(properties);
    }
    let kind = match (first, breaks, hangs) {
        (None, ..) => Kind::Hidden,
        (_, true, _) => Kind::Break,
        (.., true) => Kind::Space,
        _ => Kind::Content,
    };
    let widens = if block {
        Widens::Around
    } else if first.is_some_and(is_word_separator) {
        Widens::After
    } else {
        Widens::Nowhere
    };
    (kind, widens)
}

/// Whether the character at `place` separates lines or paragraphs: a
/// mandatory break of UAX #14 (BK, CR, LF, NL) or a paragraph separator of
/// UAX #9 (B). O(1).
pub(super) fn is_break(place: Place) -> bool {
    matches!(
        place.properties().line_break,
        LineBreak::BK | LineBreak::CR | LineBreak::LF | LineBreak::NL
    ) || place.class().bidi() == BidiClass::B
}

/// Whether `c`, which has `properties`, is white space as CSS Text 3 (4.1.2)
/// hangs it: a tab, or a space or other space separator (`Zs` but U+00A0
/// NO-BREAK SPACE). O(1).
pub(super) fn is_space(c: char, properties: &Properties) -> bool {
    c == '\t' || (properties.general_category == GeneralCategory::Zs && c != '\u{A0}')
}

/// Whether `c`, which is at `place`, in an item at its paragraph's
/// embedding level (`at_level`) or not, is white space that hangs at the end
/// of a line. CSS Text 3 hangs the white space ([`is_space`]) that ends a
/// line after bidi reordering. L1 puts the classes it resets at the
/// paragraph's level, so at the line's end; U+202F NARROW NO-BREAK SPACE, of
/// class CS, keeps its item's level, which surely puts it there when that is
/// the paragraph's. Above it, U+202F stays content, even where L2 leaves it
/// at the line's end. O(1).
fn hanging_space(c: char, place: Place, at_level: bool) -> bool {
    is_space(c, place.properties()) && (at_level || bidi::resets_at_line_end(place.class().bidi()))
}

/// Whether `c` is a letter or a number. O(1).
pub(super) fn is_alphanumeric(c: char) -> bool {
    use GeneralCategory::{Ll, Lm, Lo, Lt, Lu, Nd, Nl, No};
    let category = props::get(c).general_category;
    matches!(category, Lu | Ll | Lt | Lm | Lo | Nd | Nl | No)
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

/// Whether `script` is one of CSS Text 3's clustered scripts, whose words have no
/// separators between them. O(1).
fn is_clustered(script: Script) -> bool {
    matches!(
        script,
        Script::Khmer
            | Script::Lao
            | Script::Myanmar
            | Script::NewTaiLue
            | Script::TaiLe
            | Script::TaiTham
            | Script::TaiViet
            | Script::Thai
    )
}

/// Where justification may widen a line with no other opportunity at the grapheme
/// cluster `text`, in an item of a clustered script: nowhere, if its first character
/// is of none. Not before it, where it goes on with the syllable before it: it starts
/// with a mark or, in Myanmar, holds an asat or a stack, whose first consonant ends
/// that syllable (Unicode Technical Note #11). O(text).
fn widens_loosely(text: &str) -> Widens {
    let mut characters = text.chars();
    let first = characters.next().map(props::get);
    let Some(first) = first.filter(|first| is_clustered(first.script)) else {
        return Widens::Nowhere;
    };
    let goes_on = first.general_category.is_mark()
        || characters.any(|c| matches!(c, '\u{1039}' | '\u{103A}'));
    match goes_on {
        true => Widens::LooselyAfter,
        false => Widens::LooselyAround,
    }
}

/// How far from the leading side of a ligature that advances `advance`
/// pixels its parts of `texts` end, but the last: at its `carets`, when
/// there is one between each two parts or each two characters, kept in
/// order and within the advance. O(texts).
fn by_carets(texts: &[&str], carets: &[f32], advance: f32) -> Option<Vec<f32>> {
    let by_part = carets.len() + 1 == texts.len();
    let carets_of = |text: &&str| if by_part { 1 } else { text.chars().count() };
    if !(advance > 0.0 && carets.len() + 1 == texts.iter().map(carets_of).sum()) {
        return None;
    }
    let (mut count, mut least) = (0, 0.0);
    let end = |text: &&str| {
        count += carets_of(text);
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
    let all = texts.iter().all(|text| is_hidden(text));
    let shown = |text: &&str| all || !is_hidden(text);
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
/// pixels at `ppem`, in pixels from the cluster's leading side,
/// in the font's order from there; none for upright glyphs of a vertical
/// line, along which `GDEF` gives no carets. O(g × log l + c × r) for g
/// glyphs, l ligatures with carets, c carets, up to `most`, and r regions of
/// a caret's variation delta set, as
/// [`lig_carets`](crate::tables::layout::Gdef::lig_carets).
fn ligature_carets(
    item: &Item,
    glyphs: &[ShapedGlyph],
    most: usize,
    ppem: u16,
    advance: f32,
) -> Option<Vec<f32>> {
    if item.orientation == Orientation::Upright {
        return None;
    }
    let instance = item.face.as_ref()?;
    let (face, scale) = (instance.face(), item.setting.scale);
    let gdef = face.gdef()?;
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
    use crate::layout::Faces;
    use crate::layout::breaking::flags;
    use crate::layout::faces::Styled;
    use crate::test_fonts;

    #[test]
    fn clusters_partition_their_range_in_logical_order() {
        let [mono, ..] = test_fonts::bundled();
        let face = FaceInstance::new(mono, &[]);
        let text = "x ab\ncd";
        let style = Style::new(Faces::Chain(vec![face.clone()]), 20.0);
        let styled = Styled::new(&style, None);
        let metrics = ScriptMetrics::new(Some(&face), Script::Latin, &styled);
        let item = |range, level| Item {
            range,
            face: Some(face.clone()),
            script: Script::Latin,
            presentation: Presentation::Text,
            span: 0,
            level,
            orientation: Orientation::Level,
            setting: metrics.on(&Frame::new(&metrics, None), Orientation::Level),
            shaped: Shaped::default(),
        };
        let source = Source {
            text: text.into(),
            spans: vec![Span {
                end: text.len(),
                styled,
            }],
            level: 0,
            flags: flags(text, false),
            spaced: false,
            vertical: false,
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
