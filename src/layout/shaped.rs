//! Shaping for paragraph layout (`docs/design.md`, Paragraph layout, step
//! 2): an item, or the piece of one that a line break cuts, shaped through
//! the caller's cache with up to [`CONTEXT`](crate::shape::CONTEXT)
//! characters of its paragraph on each side, and its glyphs grouped into
//! clusters in logical order, one for each grapheme cluster, with their
//! advances in pixels and whether a break before them is safe. A ligature
//! over several grapheme clusters is parted into theirs at the carets that
//! `GDEF` gives it, else equally.

use std::ops::Range;
use std::sync::Arc;

use crate::face::FaceInstance;
use crate::shape::cache::ShapeCache;
use crate::shape::unicode::is_default_ignorable;
use crate::shape::{Direction, Feature, Run, ShapedGlyph, ShapedRun};
use crate::tables::layout::Gdef;
use crate::unicode::bidi;
use crate::unicode::props::{self, BidiClass, EastAsianWidth, GeneralCategory, LineBreak, Script};

use super::breaking::GRAPHEME;
use super::itemize::Presentation;
use super::{Style, StyleSpan};
use crate::tables::base::Baselines;

/// A bidi paragraph of a layout, as shaping and breaking its items read
/// it.
#[derive(Clone, Debug)]
pub(super) struct Source<'a> {
    /// The layout's text and style spans.
    pub text: &'a str,
    pub spans: &'a [StyleSpan],
    /// The paragraph's range in the text, and its embedding level.
    pub paragraph: Range<usize>,
    pub level: u8,
    /// [`flags`](super::breaking::flags) of the paragraph.
    pub flags: &'a [u8],
}

impl Source<'_> {
    /// The break flags at byte offset `at` of the text, in the paragraph
    /// or at its end. O(1).
    pub fn flag(&self, at: usize) -> u8 {
        self.flags[at - self.paragraph.start]
    }
}

/// An item: a range of one face, script, presentation, style span, and
/// bidi level; of no face when its span's style resolves to none, so it
/// draws nothing.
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
}

impl Item {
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
}

/// The baseline table of a paragraph whose items are `items`, in `spans`:
/// the baselines of its dominant run, its first item with a face and a
/// script other than Common, Inherited, and Unknown, else its first with
/// a face, at that item's size, as OpenType's `BASE` defines baselines
/// relative to one run of one script at one size; the default baselines
/// without a face. O(items) plus one [`FaceInstance::baselines`].
pub(super) fn baseline_table(items: &[Item], spans: &[StyleSpan]) -> Baselines {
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
            item.baselines(&spans[item.span].style)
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

/// One grapheme cluster and its glyphs, or its part of a ligature.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Cluster {
    /// Its characters, as byte offsets in the layout's text.
    pub range: Range<usize>,
    /// Its glyphs in its run's glyphs, which are in visual order; a
    /// ligature's first part has them all.
    pub glyphs: Range<usize>,
    /// Its advance in pixels, on the grid ([`on_grid`]).
    pub advance: f32,
    /// A break before it would shape differently (HarfBuzz's
    /// `UNSAFE_TO_BREAK`).
    pub unsafe_before: bool,
    pub kind: Kind,
    /// Its first character separates words, which inter-word
    /// justification widens after it.
    pub separator: bool,
    /// It holds a block-script character, which inter-character
    /// justification spaces on either side.
    pub block: bool,
    /// It is a part of a ligature after the first. The parts have the kind
    /// and the justification classes of the whole, and no space goes between
    /// them.
    pub inner: bool,
}

/// A shaped item, or a piece of one, with the sums that place any run of
/// its clusters in constant time.
#[derive(Clone, Debug)]
pub(super) struct Shaped {
    pub item: Arc<Item>,
    /// Its glyphs, which layouts of the same text share through the cache;
    /// none without a face.
    pub run: Option<Arc<ShapedRun>>,
    /// Its clusters in logical order, which partition its range.
    pub clusters: Vec<Cluster>,
    /// Pixels per font unit.
    pub scale: f32,
    /// The advance of the clusters before each, and of all at the end, in
    /// `f64`, so a difference of two is the clusters' own sum.
    pub cluster_x: Vec<f64>,
    /// The advance of the glyphs before each, and of all at the end.
    pub glyph_x: Vec<f64>,
    /// The justification opportunities after the clusters before each:
    /// after a cluster that starts with a word separator, or where it or
    /// the cluster after it holds a block-script character. The last
    /// cluster has none here: its opportunity depends on what follows it
    /// on a line.
    pub opportunities: Vec<usize>,
    /// The ascent, descent, and line gap of its face in pixels, the ascent
    /// and descent moved by its item's shift, which its lines take the
    /// largest of; zeros without a face.
    pub metrics: [f32; 3],
}

impl Shaped {
    /// The shaping of `item`: the glyphs of `run` and `clusters` at `scale`,
    /// with their sums and the item's face's metrics. O(glyphs + clusters).
    pub fn new(
        item: &Arc<Item>,
        run: Option<Arc<ShapedRun>>,
        clusters: Vec<Cluster>,
        scale: f32,
    ) -> Shaped {
        let mut cluster_x = Vec::with_capacity(clusters.len() + 1);
        let mut opportunities = Vec::with_capacity(clusters.len() + 1);
        let (mut x, mut count) = (0.0, 0);
        for (k, cluster) in clusters.iter().enumerate() {
            cluster_x.push(x);
            opportunities.push(count);
            x += f64::from(cluster.advance);
            if clusters.get(k + 1).is_some_and(|next| opens(cluster, next)) {
                count += 1;
            }
        }
        cluster_x.push(x);
        opportunities.push(count);
        let glyphs = run.as_ref().map_or(&[][..], |run| &run.glyphs);
        let mut glyph_x = Vec::with_capacity(glyphs.len() + 1);
        let mut pen = 0.0;
        for glyph in glyphs {
            glyph_x.push(pen);
            pen += f64::from(glyph.x_advance as f32 * scale);
        }
        glyph_x.push(pen);
        let shift = item.shift;
        let metrics = item.face.as_ref().map_or([0.0; 3], |face| {
            let m = face.metrics();
            [
                m.ascender * scale + shift,
                -m.descender * scale - shift,
                m.line_gap * scale,
            ]
        });
        Shaped {
            item: item.clone(),
            run,
            clusters,
            scale,
            cluster_x,
            glyph_x,
            opportunities,
            metrics,
        }
    }

    /// Whether it is a tab, which is an item alone. O(1).
    pub fn is_tab(&self) -> bool {
        matches!(&self.clusters[..], [tab] if tab.kind == Kind::Tab)
    }

    /// This tab, advancing `advance` pixels. O(1).
    pub fn advanced(&self, advance: f32) -> Shaped {
        let tab = Cluster {
            advance,
            ..self.clusters[0].clone()
        };
        Shaped::new(&self.item, None, vec![tab], self.scale)
    }

    /// Its glyphs in visual order. O(1).
    pub fn glyphs(&self) -> &[ShapedGlyph] {
        self.run.as_ref().map_or(&[], |run| &run.glyphs)
    }
}

/// Whether justification may widen the boundary between `cluster` and
/// `next`, the cluster after it on its line: after a word separator, and
/// on either side of a block-script character (CSS Text 3), but not inside
/// a ligature. O(1).
pub(super) fn opens(cluster: &Cluster, next: &Cluster) -> bool {
    !next.inner && (cluster.separator || cluster.block || next.block)
}

/// The parts of a pixel cluster advances are multiples of.
const GRID: f32 = 65_536.0;

/// `advance` rounded to a multiple of 1 / [`GRID`] px, so that in `f64`
/// sums of advances are exact, whatever their order, up to 2³⁷ px. O(1).
fn on_grid(advance: f32) -> f32 {
    (advance * GRID).round_ties_even() / GRID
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

/// The text of `range`, which starts and ends at grapheme boundaries in
/// `item` of the paragraph `source`, shaped in the item's face, script, and
/// direction with its style's size, language, and features, which apply to
/// the whole range, through `cache`; without a face, a cluster per grapheme
/// without glyphs or advance. A tab, which is an item alone, is not shaped,
/// and has no advance until its line gives it one ([`Shaped::advanced`]).
/// O(range), plus [`ShapeCache::shape`]'s cost.
pub(super) fn shape_range(
    cache: &mut ShapeCache,
    source: &Source,
    item: &Arc<Item>,
    range: Range<usize>,
) -> Shaped {
    let style = &source.spans[item.span].style;
    let size = pixels(style);
    let at_level = item.level == source.level;
    let Some(face) = &item.face else {
        let clusters = faceless(source, &range, at_level);
        return Shaped::new(item, None, clusters, 0.0);
    };
    if &source.text[range.clone()] == "\t" {
        let scale = size / f32::from(face.face().units_per_em().max(1));
        let tab = Cluster {
            range,
            glyphs: 0..0,
            advance: 0.0,
            unsafe_before: false,
            kind: Kind::Tab,
            separator: false,
            block: false,
            inner: false,
        };
        return Shaped::new(item, None, vec![tab], scale);
    }
    let start = source.paragraph.start;
    let run = Run {
        text: &source.text[source.paragraph.clone()],
        range: range.start - start..range.end - start,
        script: item.script,
        language: &style.language,
        direction: item.direction(),
        size: size.round() as u16,
    };
    let features: Vec<Feature> = style
        .features
        .iter()
        .map(|feature| Feature {
            start: 0,
            end: Feature::GLOBAL_END,
            ..*feature
        })
        .collect();
    let shaped = cache.shape(face, &run, &features);
    let scale = size / f32::from(shaped.units_per_em.max(1));
    let clusters = clusters(source, &range, &shaped.glyphs, item, scale, at_level);
    Shaped::new(item, Some(shaped), clusters, scale)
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

/// The ellipsis U+2026 shaped through `cache` in `item`'s face and direction
/// with `style`: one cluster of kind [`Kind::Ellipsis`] over the item's
/// range, without glyphs when the item has no face. O(1).
pub(super) fn shape_ellipsis(cache: &mut ShapeCache, item: &Arc<Item>, style: &Style) -> Shaped {
    let direction = item.direction();
    let alone = item
        .face
        .as_ref()
        .map(|face| shape_alone(cache, face, style, "\u{2026}", direction));
    let cluster = Cluster {
        range: item.range.clone(),
        glyphs: 0..alone.as_ref().map_or(0, |alone| alone.run.glyphs.len()),
        advance: alone.as_ref().map_or(0.0, |alone| alone.advance),
        unsafe_before: false,
        kind: Kind::Ellipsis,
        separator: false,
        block: false,
        inner: false,
    };
    let scale = alone.as_ref().map_or(0.0, |alone| alone.scale);
    Shaped::new(item, alone.map(|alone| alone.run), vec![cluster], scale)
}

/// The clusters of `range` of `source` drawn by no face: one per grapheme
/// cluster, without glyphs or advance, of the kind its characters make in
/// an item `at_level` or not ([`classify`]). O(range).
fn faceless(source: &Source, range: &Range<usize>, at_level: bool) -> Vec<Cluster> {
    let starts = range.clone().filter(|&at| source.flag(at) & GRAPHEME != 0);
    let mut out: Vec<Cluster> = starts
        .map(|start| Cluster {
            range: start..start,
            glyphs: 0..0,
            advance: 0.0,
            unsafe_before: false,
            kind: Kind::Content,
            separator: false,
            block: false,
            inner: false,
        })
        .collect();
    for i in 0..out.len() {
        let end = out.get(i + 1).map_or(range.end, |next| next.range.start);
        out[i].range.end = end;
        classify(source.text, &mut out[i], at_level);
    }
    out
}

/// Sets `cluster`'s kind and justification classes from its characters,
/// in an item at its paragraph's embedding level (`at_level`) or not: a
/// separator, white space that hangs ([`hanging_space`]), or content; its
/// first character a word separator; any character of a block script.
/// O(cluster).
fn classify(text: &str, cluster: &mut Cluster, at_level: bool) {
    let chars = || text[cluster.range.clone()].chars();
    cluster.separator = chars().next().is_some_and(is_word_separator);
    cluster.block = chars().any(is_block);
    if chars().all(is_break) {
        cluster.kind = Kind::Break;
        cluster.advance = 0.0;
    } else if chars().all(|c| hanging_space(c, at_level)) {
        cluster.kind = Kind::Space;
    }
}

/// Whether `c` separates lines or paragraphs: a mandatory break of UAX
/// #14 (BK, CR, LF, NL) or a paragraph separator of UAX #9 (B). O(1).
pub(super) fn is_break(c: char) -> bool {
    let properties = props::get(c);
    matches!(
        properties.line_break,
        LineBreak::BK | LineBreak::CR | LineBreak::LF | LineBreak::NL
    ) || properties.bidi_class == BidiClass::B
}

/// Whether `c` is white space as CSS Text 3 (4.1.2) hangs it: a tab, or
/// a space or other space separator (`Zs` but U+00A0 NO-BREAK SPACE).
/// O(1).
pub(super) fn is_space(c: char) -> bool {
    c == '\t' || (props::get(c).general_category == GeneralCategory::Zs && c != '\u{A0}')
}

/// Whether `c`, in an item at its paragraph's embedding level
/// (`at_level`) or not, is white space that hangs at the end of a line.
/// CSS Text 3 hangs the white space ([`is_space`]) that ends a line after
/// bidi reordering. L1 puts the classes it resets at the paragraph's
/// level, so at the line's end; U+202F NARROW NO-BREAK SPACE, of class CS,
/// keeps its item's level, which surely puts it there when that is the
/// paragraph's. Above it, U+202F stays content, even where L2 leaves it
/// at the line's end. O(1).
fn hanging_space(c: char, at_level: bool) -> bool {
    is_space(c) && (at_level || bidi::resets_at_line_end(props::get(c).bidi_class))
}

/// Whether `c` separates words, which inter-word justification widens:
/// CSS Text 3's word-separator characters. O(1).
fn is_word_separator(c: char) -> bool {
    matches!(
        c,
        '\u{20}' | '\u{A0}' | '\u{1361}' | '\u{10100}' | '\u{10101}' | '\u{1039F}' | '\u{1091F}'
    )
}

/// Whether `c` belongs to CSS Text 3's block scripts (Bopomofo, Han,
/// Hangul, Hiragana, Katakana, and Yi) or is wide or fullwidth, which
/// inter-character justification spaces. O(1).
fn is_block(c: char) -> bool {
    let properties = props::get(c);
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

/// The clusters of `glyphs`, shaped from `range` of `source` in visual
/// order (reversed when `rtl`) with cluster values that are byte offsets
/// from `range.start`: each run of glyphs with one value, in logical order,
/// takes the characters up to the next, the first from the range's
/// start. A value out of logical order joins the cluster before it, as does
/// one inside a grapheme cluster (UAX #29), which shaping may part, such as
/// a conjunct its face does not form; and a range without glyphs is one
/// cluster without glyphs. Each cluster's kind and justification classes
/// come from its characters, in `item`, `at_level` or not ([`classify`]);
/// then one that spans several grapheme clusters is parted into them
/// ([`parts`]). O(glyphs + range), plus the ligatures' carets.
fn clusters(
    source: &Source,
    range: &Range<usize>,
    glyphs: &[ShapedGlyph],
    item: &Item,
    scale: f32,
    at_level: bool,
) -> Vec<Cluster> {
    let (count, rtl) = (glyphs.len(), item.rtl());
    let mut out: Vec<Cluster> = Vec::new();
    for i in 0..count {
        let g = if rtl { count - 1 - i } else { i };
        let glyph = &glyphs[g];
        let start = range.start + (glyph.cluster as usize).min(range.len());
        let advance = glyph.x_advance as f32 * scale;
        match out.last_mut() {
            Some(last) if start <= last.range.start || source.flag(start) & GRAPHEME == 0 => {
                last.glyphs = last.glyphs.start.min(g)..last.glyphs.end.max(g + 1);
                last.advance += advance;
                last.unsafe_before |= glyph.unsafe_to_break && start <= last.range.start;
            }
            _ => out.push(Cluster {
                range: start..start,
                glyphs: g..g + 1,
                advance,
                unsafe_before: glyph.unsafe_to_break,
                kind: Kind::Content,
                separator: false,
                block: false,
                inner: false,
            }),
        }
    }
    if out.is_empty() && !range.is_empty() {
        out.push(Cluster {
            range: range.clone(),
            glyphs: 0..0,
            advance: 0.0,
            unsafe_before: false,
            kind: Kind::Content,
            separator: false,
            block: false,
            inner: false,
        });
    }
    if let Some(first) = out.first_mut() {
        first.range.start = range.start;
    }
    for i in 0..out.len() {
        let end = out.get(i + 1).map_or(range.end, |next| next.range.start);
        let cluster = &mut out[i];
        cluster.range.end = end;
        cluster.advance = on_grid(cluster.advance);
        classify(source.text, cluster, at_level);
    }
    if out
        .iter()
        .all(|cluster| inside(source, cluster).next().is_none())
    {
        return out;
    }
    let part = |cluster| parts(source, item, glyphs, scale, cluster);
    out.into_iter().flat_map(part).collect()
}

/// The grapheme cluster boundaries inside `cluster` of `source`. O(cluster).
fn inside<'a>(source: &'a Source, cluster: &Cluster) -> impl Iterator<Item = usize> + 'a {
    (cluster.range.start + 1..cluster.range.end).filter(|&at| source.flag(at) & GRAPHEME != 0)
}

/// `cluster`, of `glyphs` in `item` at `scale`, parted into the grapheme
/// clusters of `source` that it spans, if more than one: the first has the
/// glyphs, and each its part of the advance, from the leading side, by the
/// carets of a ligature among them ([`by_carets`]), else [`equally`]. A
/// break before any part but the first is unsafe, as it draws the
/// characters as themselves. O(cluster) plus [`ligature_carets`].
fn parts(
    source: &Source,
    item: &Item,
    glyphs: &[ShapedGlyph],
    scale: f32,
    cluster: Cluster,
) -> Vec<Cluster> {
    let Range { start, end } = cluster.range;
    let mut bounds = vec![start];
    bounds.extend(inside(source, &cluster));
    bounds.push(end);
    let texts: Vec<&str> = bounds
        .windows(2)
        .map(|b| &source.text[b[0]..b[1]])
        .collect();
    if texts.len() == 1 {
        return vec![cluster];
    }
    let ppem = pixels(&source.spans[item.span].style).round() as u16;
    let own = &glyphs[cluster.glyphs.clone()];
    // More carets than there are places between the characters fit no parts.
    let most = source.text[start..end].chars().count() - 1;
    let carets = ligature_carets(item, own, most, ppem, scale, cluster.advance);
    let ends = carets
        .and_then(|carets| by_carets(&texts, &carets, cluster.advance))
        .unwrap_or_else(|| equally(&texts, cluster.advance));
    let none = cluster.glyphs.end..cluster.glyphs.end;
    let mut before = 0.0;
    let part = |(k, bound): (usize, &[usize])| {
        let after = ends.get(k).map_or(cluster.advance, |&end| on_grid(end));
        let advance = after - before;
        before = after;
        Cluster {
            range: bound[0]..bound[1],
            glyphs: if k == 0 {
                cluster.glyphs.clone()
            } else {
                none.clone()
            },
            advance,
            unsafe_before: k > 0 || cluster.unsafe_before,
            inner: k > 0,
            ..cluster
        }
    };
    bounds.windows(2).enumerate().map(part).collect()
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
    use crate::layout::{Decoration, Faces};
    use crate::test_fonts;

    fn style(face: &FaceInstance) -> Style {
        Style {
            faces: Faces::Chain(vec![face.clone()]),
            size: 20.0,
            features: Vec::new(),
            language: String::new(),
            color: [0.0, 0.0, 0.0, 1.0],
            decoration: Decoration::default(),
        }
    }

    #[test]
    fn clusters_partition_their_range_in_logical_order() {
        let [mono, ..] = test_fonts::bundled();
        let face = FaceInstance::new(mono, &[]);
        let text = "x ab\ncd";
        let item = |level| {
            Arc::new(Item {
                range: 2..7,
                face: Some(face.clone()),
                script: Script::Latin,
                presentation: Presentation::Text,
                span: 0,
                level,
                shift: 0.0,
            })
        };
        let spans = [StyleSpan {
            range: 0..text.len(),
            style: style(&face),
        }];
        let source = Source {
            text,
            spans: &spans,
            paragraph: 0..text.len(),
            level: 0,
            flags: &flags(text, false),
        };
        let mut cache = ShapeCache::new();
        for level in [0, 1] {
            let shaped = shape_range(&mut cache, &source, &item(level), 2..7);
            let ranges: Vec<Range<usize>> =
                shaped.clusters.iter().map(|c| c.range.clone()).collect();
            assert_eq!(ranges, [2..3, 3..4, 4..5, 5..6, 6..7]);
            let kinds: Vec<Kind> = shaped.clusters.iter().map(|c| c.kind).collect();
            assert_eq!(kinds[2], Kind::Break);
            assert_eq!(shaped.clusters[2].advance, 0.0);
            // Comic Mono advances 1.116 of 2.048 units.
            assert_eq!(shaped.clusters[0].advance, 1116.0 * 20.0 / 2048.0);
            // Right to left, the first logical cluster's glyph is last.
            let first = shaped.clusters[0].glyphs.clone();
            assert_eq!(first, if level == 0 { 0..1 } else { 4..5 });
        }
        let spaces: Vec<Kind> = shape_range(&mut cache, &source, &item(0), 0..2)
            .clusters
            .iter()
            .map(|c| c.kind)
            .collect();
        assert_eq!(spaces, [Kind::Content, Kind::Space]);
    }
}
