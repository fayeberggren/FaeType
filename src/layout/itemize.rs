//! Itemisation (`docs/design.md`, Paragraph layout, step 1) by script,
//! presentation, and face: common and inherited characters take the
//! script around them, and each grapheme cluster takes the first face, in
//! its presentation's order of a chain, that covers all its code points,
//! in its NFC or its NFD form.
//!
//! A cluster's presentation and face order follow UTS #51's properties
//! and sequences: an emoji ZWJ, modifier, flag, tag, or keycap sequence,
//! an `Emoji` base followed by VS16, or an `Emoji_Presentation` base
//! without VS15 takes emoji presentation and tries the faces with colour
//! glyphs first; an `Emoji` base without `Emoji_Presentation` and without
//! VS16, or followed by VS15, takes text presentation and tries the faces
//! without a colour glyph for the base first, that glyph being the one
//! `cmap` format 14 gives the base and its selector, the span's first face
//! counting as one, so a colour text font chosen first keeps its digits
//! and symbols; any other cluster
//! takes text presentation in chain order. A cluster of characters that
//! shaping hides, such as a soft hyphen or a bidi mark, stays in the item
//! of the cluster before it, or of the one after it at a run's start, so it
//! parts no word. What shaping hides, tabs, and the separators that end
//! lines, which draw nothing, count as covered by every face, and spaces by
//! every face with U+0020, except U+1680 OGHAM SPACE MARK; a cluster no
//! face covers takes the first face in its order that covers its base, else
//! the chain's first, which draws `.notdef`. A cluster stays in one face,
//! so an emoji ZWJ sequence its face does not ligate shapes there as its
//! components, the joiners hidden. A family list's chain depends on the
//! cluster's script and presentation ([`super::faces`]).

use std::cell::LazyCell;
use std::collections::HashMap;
use std::sync::Arc;

use crate::chain::Late;
use crate::face::FaceInstance;
use crate::lookup::Seed;
use crate::shape::{ShapeCache, is_default_ignorable};
use crate::tables::cmap::Variant;
use crate::unicode::bidi;
use crate::unicode::normalize::{self, Form};
use crate::unicode::props::{
    self, GeneralCategory, GraphemeBreak, Place, Script, VerticalOrientation,
};

use super::breaking::{GRAPHEME, MANDATORY};
use super::faces::{Resolver, Span, StyleFaces, Styled};
use super::shaped::{BOX, Item, Orientation, ScriptMetrics, Setting, Shaped, is_break, is_hidden};

/// U+FE0E VARIATION SELECTOR-15, the text presentation selector.
const VS15: char = '\u{FE0E}';
/// U+FE0F VARIATION SELECTOR-16, the emoji presentation selector.
const VS16: char = '\u{FE0F}';
const ZWJ: char = '\u{200D}';
/// U+20E3 COMBINING ENCLOSING KEYCAP.
const KEYCAP: char = '\u{20E3}';
/// U+E007F CANCEL TAG, which ends a tag sequence.
const CANCEL_TAG: char = '\u{E007F}';

/// How a cluster is presented (UTS #51, Presentation Style).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Presentation {
    #[default]
    Text,
    Emoji,
}

/// The order in which a cluster tries a chain's faces (`docs/design.md`,
/// Paragraph layout, step 1's table).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Order {
    /// Emoji presentation: the faces with colour glyphs first.
    Emoji,
    /// The text presentation of an emoji character: the faces without a
    /// colour glyph for the base first.
    Text,
    /// Chain order.
    Chain,
}

/// Whether `script` is one of its own, which common and inherited characters
/// around its characters take. O(1).
pub(super) fn is_own(script: Script) -> bool {
    !matches!(script, Script::Common | Script::Inherited | Script::Unknown)
}

/// Whether `face` draws `c`: maps it, or `c` draws nothing (what shaping
/// hides, a tab, or a separator) or is a space the face's U+0020 draws.
/// O(log s).
fn covers(face: &FaceInstance, c: char) -> bool {
    let place = Place::of(c);
    if is_default_ignorable(u32::from(c)) || c == '\t' || is_break(place) {
        return true;
    }
    if place.properties().general_category == GeneralCategory::Zs && c != '\u{1680}' {
        return face.glyph(' ').is_some();
    }
    face.glyph(c).is_some()
}

/// The end of the emoji ZWJ element (UTS #51, ED-15a) that starts at
/// `chars[at]`: an emoji flag sequence (ED-14), keycap sequence (ED-14c),
/// or emoji character (ED-3) with an emoji presentation selector (ED-9a)
/// or an emoji modifier (ED-13) after it, then tag specification
/// characters and a cancel tag (ED-14a) when they follow; `None` when no
/// element starts there. O(element).
fn element(chars: &[char], at: usize) -> Option<usize> {
    let c = *chars.get(at)?;
    let next = chars.get(at + 1).copied();
    let regional = |c: char| props::get(c).grapheme_break == GraphemeBreak::RegionalIndicator;
    if regional(c) && next.is_some_and(regional) {
        return Some(at + 2);
    }
    if matches!(c, '0'..='9' | '#' | '*')
        && next == Some(VS16)
        && chars.get(at + 2) == Some(&KEYCAP)
    {
        return Some(at + 3);
    }
    let properties = props::get(c);
    if !properties.emoji {
        return None;
    }
    let mut end = at + 1;
    if next == Some(VS16)
        || (properties.emoji_modifier_base && next.is_some_and(|n| props::get(n).emoji_modifier))
    {
        end += 1;
    }
    let tags = chars[end..]
        .iter()
        .take_while(|&&t| ('\u{E0020}'..='\u{E007E}').contains(&t))
        .count();
    if tags > 0 && chars.get(end + tags) == Some(&CANCEL_TAG) {
        end += tags + 1;
    }
    Some(end)
}

/// Whether `chars` is an emoji sequence longer than one character: emoji
/// ZWJ elements joined by ZWJ (UTS #51, ED-16), or one element that is a
/// flag, keycap, modifier, tag, or emoji presentation sequence. O(n).
fn emoji_sequence(chars: &[char]) -> bool {
    let mut at = 0;
    loop {
        let Some(end) = element(chars, at) else {
            return false;
        };
        if end == chars.len() {
            return chars.len() > 1;
        }
        if chars[end] != ZWJ {
            return false;
        }
        at = end + 1;
    }
}

/// The face order of `cluster`, by step 1's table. O(cluster).
fn order(cluster: &str) -> Order {
    let mut chars = cluster.chars();
    let (Some(base), second) = (chars.next(), chars.next()) else {
        return Order::Chain;
    };
    // Variation selectors make presentation sequences only after emoji
    // characters (UTS #51, ED-8a and ED-9a).
    let properties = props::get(base);
    if !properties.emoji {
        return Order::Chain;
    }
    if second == Some(VS15) {
        return Order::Text;
    }
    if second == Some(VS16) || properties.emoji_presentation {
        return Order::Emoji;
    }
    let all: Vec<char> = cluster.chars().collect();
    if emoji_sequence(&all) {
        Order::Emoji
    } else {
        Order::Text
    }
}

/// The presentation of a cluster of face order `order` (UTS #51). O(1).
fn presentation(order: Order) -> Presentation {
    match order {
        Order::Emoji => Presentation::Emoji,
        Order::Text | Order::Chain => Presentation::Text,
    }
}

/// The glyph `face` draws `base` with when `selector` follows it: the
/// `cmap` format 14 variant, else the nominal glyph. O(log v + log m +
/// log s).
fn base_glyph(face: &FaceInstance, base: char, selector: Option<char>) -> Option<u16> {
    match selector.map(|s| face.face().variant(base, s)) {
        Some(Variant::Glyph(glyph)) => Some(glyph),
        _ => face.glyph(base),
    }
}

/// The face of a grapheme cluster of `script` in the style `styled` and its
/// presentation: the first face, in the cluster's order of the chain the
/// resolver gives, that covers it whole in either form; else, for a
/// family list, the face discovery's last fallback step gives it; else
/// the first in that order that covers its base; else the style's first
/// face, if it has one. O(cluster) calls of [`covers`] for each face tried,
/// plus [`crate::color::has_color_glyph`] once per chain for each face with
/// colour glyphs and each base glyph of an emoji character in text
/// presentation, and the resolver's work.
fn face_of(
    cluster: &str,
    resolver: &mut Resolver,
    styled: &Styled,
    script: Script,
) -> (Option<FaceInstance>, Presentation) {
    let order = order(cluster);
    let presentation = presentation(order);
    let mut chars = cluster.chars();
    let base = chars.next().unwrap_or(' ');
    let selector = chars
        .next()
        .filter(|&c| matches!(c, '\u{FE00}'..='\u{FE0F}' | '\u{E0100}'..='\u{E01EF}'));
    let (style, first) = (&styled.style, styled.faces.first.as_ref());
    let (chain, colour_glyphs) = resolver.chain(style, script, presentation);
    // Whether the cluster tries a face of the chain before the others.
    let early = |index: usize, late: &Late| match order {
        Order::Chain => true,
        Order::Emoji => late.colour,
        Order::Text if !late.colour => true,
        // The style's first face keeps its glyphs.
        Order::Text => late.get().is_none_or(|face| {
            Some(face) == first
                || base_glyph(face, base, selector)
                    .is_none_or(|glyph| !colour_glyphs.has(index, face, glyph))
        }),
    };
    let of_chain = |wanted: bool| {
        let faces = chain.faces.iter().enumerate();
        let group = faces.filter(move |&(index, face)| early(index, face) == wanted);
        group.map(|(_, face)| face)
    };
    let ranked = || {
        let faces = of_chain(true).chain(&chain.emoji).chain(of_chain(false));
        faces.filter_map(Late::get)
    };
    let composed = normalize::normalize(cluster, Form::Nfc);
    // Most clusters have one form.
    let decomposed = LazyCell::new(|| {
        Some(normalize::normalize(cluster, Form::Nfd)).filter(|form| *form != composed)
    });
    let whole = ranked().find(|face| {
        let covered = |text: &str| text.chars().all(|c| covers(face, c));
        covered(&composed) || decomposed.as_deref().is_some_and(covered)
    });
    if let Some(face) = whole {
        return (Some(face.clone()), presentation);
    }
    let covering_base = || ranked().find(|face| covers(face, base)).cloned();
    let face = Resolver::beyond(style, cluster, script, presentation)
        .or_else(covering_base)
        .or_else(|| first.cloned());
    (face, presentation)
}

/// How `cluster` of `script` in `face` stands on a vertical line, by CSS's
/// `text-orientation: mixed` and UAX #50: as its first character's
/// `Vertical_Orientation` says, but upright where an enclosing mark holds it
/// (3.2.1). One of value `Tr` is turned where the face has no vertical form for
/// it in `language`, except a fullwidth colon or semicolon: faces with forms
/// for other characters leave these alone as traditional Chinese sets them
/// upright. O(cluster), plus [`ShapeCache::has_vertical_form`].
fn orientation(
    cache: &mut ShapeCache,
    cluster: &str,
    face: Option<&FaceInstance>,
    script: Script,
    language: &str,
) -> Orientation {
    let encloses = |c| props::get(c).general_category == GeneralCategory::Me;
    let first = cluster.chars().next().unwrap_or(' ');
    let mut has_form =
        || face.is_some_and(|face| cache.has_vertical_form(face, first, script, language));
    let upright = match props::get(first).vertical_orientation {
        VerticalOrientation::U | VerticalOrientation::Tu => true,
        VerticalOrientation::Tr => matches!(first, '\u{FF1A}' | '\u{FF1B}') || has_form(),
        VerticalOrientation::R => false,
    };
    if upright || cluster.chars().any(encloses) {
        Orientation::Upright
    } else {
        Orientation::Turned
    }
}

/// The face, presentation, and orientation of each cluster of one script in
/// styles that share their faces, by its text, as [`face_of`] and
/// [`orientation`] found them.
type Found<'a> = HashMap<&'a str, (Option<FaceInstance>, Presentation, Orientation), Seed>;

/// Itemises the paragraphs of a text, and keeps what it found for their
/// clusters, by the address of their style's faces and their script, and what
/// their faces give their items, by the address of their style and their
/// script. The text's spans keep both addresses meanwhile.
#[derive(Default)]
pub(super) struct Itemizer<'a> {
    /// Whether the text's lines are vertical.
    pub vertical: bool,
    resolver: Resolver,
    found: HashMap<(*const StyleFaces, Script), Found<'a>, Seed>,
    metrics: HashMap<(*const Styled, Script, Option<FaceInstance>), ScriptMetrics, Seed>,
}

impl<'a> Itemizer<'a> {
    /// One for a text in lines that are `vertical` or not.
    pub fn new(vertical: bool) -> Itemizer<'a> {
        Itemizer {
            vertical,
            ..Itemizer::default()
        }
    }

    /// What the face of `item`, whose style is `styled`, gives it. O(1) after
    /// the first item of its style, script, and face, which costs
    /// [`ScriptMetrics::new`].
    pub fn metrics(&mut self, item: &Item, styled: &Styled) -> ScriptMetrics {
        let new = || ScriptMetrics::new(item.face.as_ref(), item.script, styled);
        let key = (std::ptr::from_ref(styled), item.script, item.face.clone());
        *self.metrics.entry(key).or_insert_with(new)
    }

    /// The items of the bidi paragraph `text` in `spans`, which has the levels of
    /// `bidi` and the break `flags`: its grapheme clusters, each whole at its
    /// first character's level and in its span, joined while they keep one
    /// script, presentation, face, and on a vertical line
    /// [`orientation`] within a run of one level and of style spans that shape
    /// alike, between mandatory breaks, so no cluster holds one; and each tab
    /// alone, and each box, in its style's first face and the Common script. An
    /// item takes the first span of its run, and its faces from that one's
    /// style. A cluster's script is its first character's; common and inherited
    /// characters take the script before them, else the first after them, across
    /// the runs, and `Common` where the paragraph has no other.
    /// O(n + s × (faces + features) + k × f) for n characters, s spans, whose
    /// styles are compared at each change, and k distinct clusters of a style's
    /// faces and a script, for each of which [`face_of`] finds a face once, in
    /// O(f), and on a vertical line [`orientation`], through `cache`, how it
    /// stands.
    pub fn items(
        &mut self,
        cache: &mut ShapeCache,
        text: &'a str,
        spans: &[Span],
        bidi: &bidi::Paragraph,
        flags: &[u8],
    ) -> Vec<Item> {
        let Itemizer {
            vertical,
            resolver,
            found,
            ..
        } = self;
        let own = |c: char| Some(props::get(c).script).filter(|&script| is_own(script));
        let mut script = text.chars().find_map(own).unwrap_or(Script::Common);
        let mut items: Vec<Item> = Vec::new();
        // The current span, and whether it shapes like the run's first, `first`.
        let (mut span, mut first, mut alike) = (0, 0, false);
        let mut after_alone = false;
        // Whether shaping hides all of the run so far.
        let mut blank = false;
        let Some(Span { styled, .. }) = spans.first() else {
            return items;
        };
        // What is found for the clusters of the run's first span and a script.
        let mut key = (Arc::as_ptr(&styled.faces), script);
        let mut known = found.entry(key).or_default();
        let mut levels = bidi.runs.iter().peekable();
        let mut chars = text.char_indices().peekable();
        while let Some((start, c)) = chars.next() {
            while levels.next_if(|run| run.0 <= start).is_some() {}
            let level = levels.peek().map_or(bidi.level, |run| run.1);
            script = own(c).unwrap_or(script);
            let cluster_script = script;
            let mut end = start + c.len_utf8();
            while let Some((at, c)) = chars.next_if(|&(at, _)| flags[at] & GRAPHEME == 0) {
                script = own(c).unwrap_or(script);
                end = at + c.len_utf8();
            }
            let cluster = &text[start..end];
            if spans[span].end <= start {
                while spans[span].end <= start {
                    span += 1;
                }
                let [first, next] = [first, span].map(|span| &spans[span].styled.style);
                alike = first.shapes_like(next);
            }
            let holds_box = |span: usize| spans[span].styled.style.inline_box.is_some();
            let is_box = c == BOX && holds_box(span);
            let alone = is_box || c == '\t';
            // A U+FFFC without a box is no item of a span before it that has one.
            let boxless = c == BOX && holds_box(first);
            let apart = after_alone || alone || boxless || flags[start] & MANDATORY != 0;
            after_alone = alone;
            let run = items.last().filter(|last| last.level == level);
            let joins = run.is_some() && alike && !apart;
            if !joins {
                (first, alike) = (span, true);
            }
            let hidden = is_hidden(cluster);
            if joins && hidden && !blank {
                items.last_mut().expect("the run's").range.end = end;
                continue;
            }
            let styled = &spans[first].styled;
            if is_box {
                items.push(Item {
                    range: start..end,
                    face: styled.faces.first.clone(),
                    script: Script::Common,
                    presentation: Presentation::Text,
                    span: first,
                    level,
                    orientation: match vertical {
                        true => Orientation::Upright,
                        false => Orientation::Level,
                    },
                    setting: Setting::default(),
                    shaped: Shaped::default(),
                });
                blank = false;
                continue;
            }
            if key != (Arc::as_ptr(&styled.faces), cluster_script) {
                key = (Arc::as_ptr(&styled.faces), cluster_script);
                known = found.entry(key).or_default();
            }
            let (face, presentation, orientation) = known.entry(cluster).or_insert_with(|| {
                let (face, presentation) = face_of(cluster, resolver, styled, cluster_script);
                let language = &styled.style.language;
                let orientation = match vertical {
                    true => orientation(cache, cluster, face.as_ref(), cluster_script, language),
                    false => Orientation::Level,
                };
                (face, presentation, orientation)
            });
            let item = |start| Item {
                range: start..end,
                face: face.clone(),
                script: cluster_script,
                presentation: *presentation,
                span: first,
                level,
                orientation: *orientation,
                setting: Setting::default(),
                shaped: Shaped::default(),
            };
            match items.last_mut().filter(|_| joins) {
                Some(last)
                    if last.face == *face
                        && last.script == cluster_script
                        && last.presentation == *presentation
                        && last.orientation == *orientation =>
                {
                    last.range.end = end;
                }
                // What shaping hides at a run's start goes with what follows it.
                Some(last) if blank => *last = item(last.range.start),
                _ => items.push(item(start)),
            }
            blank = hidden;
        }
        items
    }
}

#[cfg(test)]
mod tests {
    use std::ops::Range;

    use super::*;
    use crate::layout::breaking::flags;
    use crate::layout::tests::mapping;
    use crate::layout::{Faces, Style};
    use crate::test_fonts as text;
    use crate::unicode::bidi::Paragraph;

    /// A span up to `end` in `faces`.
    fn span(end: usize, faces: &[&FaceInstance]) -> Span {
        let faces = faces.iter().map(|&face| face.clone()).collect();
        let styled = Styled::new(&Style::new(Faces::Chain(faces), 16.0), None);
        Span { end, styled }
    }

    /// The levels of a text whose characters are all at level 0, of any class.
    fn level_0() -> Paragraph {
        Paragraph::new("", Some(0))
    }

    /// The items of `text` at level 0, whose spans are `runs`, each a range
    /// with its chain, with each item's span and its face's index in that
    /// chain.
    fn itemized(
        text: &str,
        runs: &[(Range<usize>, &[&FaceInstance])],
    ) -> Vec<(usize, Item, usize)> {
        let spans = runs.iter().map(|(range, faces)| span(range.end, faces));
        let spans: Vec<Span> = spans.collect();
        let (bidi, flags) = (level_0(), flags(text, false));
        Itemizer::default()
            .items(&mut ShapeCache::new(), text, &spans, &bidi, &flags)
            .into_iter()
            .map(|item| {
                let mut chain = runs[item.span].1.iter();
                let index = chain.position(|&face| Some(face) == item.face.as_ref());
                (item.span, item, index.unwrap())
            })
            .collect()
    }

    /// `text` itemised in one chain: each item and its face's index.
    fn itemize(text: &str, faces: &[&FaceInstance]) -> Vec<(Item, usize)> {
        itemized(text, &[(0..text.len(), faces)])
            .into_iter()
            .map(|(_, item, index)| (item, index))
            .collect()
    }

    #[test]
    fn tabs_and_separators_stay_in_the_first_face() {
        // A face that maps U+0009 and U+000A after one that maps neither:
        // they draw nothing, so no other face is sought for them.
        let other = mapping(&[('\t', '\n', 1)]);
        let [mono, ..] = text::bundled();
        let mono = FaceInstance::new(mono, &[]);
        assert!(mono.glyph('\t').is_none() && mono.glyph('\n').is_none());
        assert!(other.glyph('\t').is_some() && other.glyph('\n').is_some());
        // A tab is an item alone.
        for (text, count) in [("a\tb", 3), ("ab\n", 1)] {
            let items = itemize(text, &[&mono, &other]);
            assert_eq!(items.len(), count, "{items:?}");
            assert!(items.iter().all(|&(_, face)| face == 0), "{text:?}");
        }
    }

    #[test]
    fn clusters_of_a_vertical_line_stand_by_uax_50() {
        let [mono, ..] = text::bundled();
        let mono = FaceInstance::new(mono, &[]);
        let found = |text: &str| -> Vec<(Range<usize>, bool)> {
            let (bidi, flags) = (level_0(), flags(text, false));
            let spans = [span(text.len(), &[&mono])];
            let cache = &mut ShapeCache::new();
            let items = Itemizer::new(true).items(cache, text, &spans, &bidi, &flags);
            let items = items.into_iter();
            items
                .map(|item| (item.range, item.orientation == Orientation::Upright))
                .collect()
        };
        // Han, kana, Hangul, a fullwidth letter, an ideographic space and full
        // stop, a copyright sign and an emoji; a fullwidth colon, also without a
        // vertical form; and a digit in an enclosing mark.
        let upright = "\u{4e00}\u{3042}\u{d55c}\u{ff21}\u{3000}\u{3002}\u{a9}\u{1f600}\u{ff1a}";
        for text in upright.chars() {
            let text = text.to_string();
            assert_eq!(found(&text), [(0..text.len(), true)], "{text}");
        }
        assert_eq!(found("1\u{20dd}"), [(0..4, true)]);
        assert_eq!(found("1\u{fe0f}\u{20e3}"), [(0..7, true)]);
        // Latin, a digit, a space, Hebrew, Mongolian, a dash and an ellipsis;
        // and a corner bracket and a long vowel mark in Comic Mono, which has
        // no vertical forms.
        for text in "a1 \u{5d0}\u{1820}\u{2014}\u{2026}\u{300c}\u{30fc}".chars() {
            let text = text.to_string();
            assert_eq!(found(&text), [(0..text.len(), false)], "{text}");
        }
        // What shaping hides stays with what is beside it.
        assert_eq!(found("\u{4e00}\u{200b}\u{4e01}"), [(0..9, true)]);
        assert_eq!(
            found("\u{200b}\u{4e00}a\u{200b}\u{4e01}"),
            [(0..6, true), (6..10, false), (10..13, true)]
        );
    }

    #[test]
    fn hidden_characters_stay_in_the_items_beside_them() {
        // Comic Mono, then a face that maps a lam and an alef.
        let arabic = mapping(&[('\u{627}', '\u{627}', 1), ('\u{644}', '\u{644}', 2)]);
        let [mono, ..] = text::bundled();
        let mono = FaceInstance::new(mono, &[]);
        let found = |text: &str| -> Vec<(Range<usize>, usize)> {
            let items = itemize(text, &[&mono, &arabic]);
            let items = items.into_iter();
            items.map(|(item, face)| (item.range, face)).collect()
        };
        for hidden in "\u{ad}\u{180e}\u{200b}\u{200e}\u{2060}\u{2061}\u{feff}".chars() {
            let own = hidden.len_utf8();
            let word = format!("\u{644}{hidden}\u{627}");
            assert_eq!(found(&word), [(0..4 + own, 1)], "{hidden:?}");
            let first = format!("{hidden}{hidden}\u{627}");
            assert_eq!(found(&first), [(0..2 * own + 2, 1)], "{hidden:?}");
            let mixed = format!("a{hidden}\u{627}{hidden}");
            let split = own + 1;
            let end = mixed.len();
            assert_eq!(found(&mixed), [(0..split, 0), (split..end, 1)]);
            assert_eq!(found(&hidden.to_string()), [(0..own, 0)]);
        }
    }

    #[test]
    fn a_hangul_filler_takes_a_face_that_maps_it() {
        let filler = mapping(&[('\u{3164}', '\u{3164}', 1)]);
        let [mono, ..] = text::bundled();
        let mono = FaceInstance::new(mono, &[]);
        let items = itemize("a\u{3164}", &[&mono, &filler]);
        let faces: Vec<usize> = items.iter().map(|&(_, face)| face).collect();
        assert_eq!(faces, [0, 1]);
    }

    #[test]
    fn clusters_take_the_first_face_that_covers_them() {
        let [mono, _, neue, _] = text::bundled();
        let mono = FaceInstance::new(mono, &[]);
        let neue = FaceInstance::new(neue, &[]);
        let chain = [&mono, &neue];
        // Comic Mono has ASCII but not é, which Comic Neue has; e + U+0301
        // composes to é, so it takes Comic Neue whole.
        let items = itemize("caf\u{e9} cafe\u{301}!", &chain);
        let faces: Vec<(Range<usize>, usize)> = items
            .iter()
            .map(|(i, face)| (i.range.clone(), *face))
            .collect();
        assert_eq!(
            faces,
            [(0..3, 0), (3..5, 1), (5..9, 0), (9..12, 1), (12..13, 0)]
        );
        // Default-ignorables and spaces never split a run.
        let items = itemize("a\u{200D}b\u{2003}c", &chain);
        assert_eq!(items.len(), 1);
        // Nothing covers U+4E00, so it takes the first face.
        assert_eq!(itemize("\u{4E00}", &chain)[0].1, 0);
    }

    #[test]
    fn runs_itemize_with_their_own_chains() {
        let [mono, _, neue, _] = text::bundled();
        let mono = FaceInstance::new(mono, &[]);
        let neue = FaceInstance::new(neue, &[]);
        let first: &[&FaceInstance] = &[&mono, &neue];
        let second: &[&FaceInstance] = &[&neue, &mono];
        let found = |text: &str, cut: usize| -> Vec<(usize, Range<usize>, Script, usize)> {
            itemized(text, &[(0..cut, first), (cut..text.len(), second)])
                .into_iter()
                .map(|(run, i, face)| (run, i.range, i.script, face))
                .collect()
        };
        // Comic Mono lacks é: the first run falls back to Comic Neue for
        // it, the second takes Comic Neue first.
        assert_eq!(
            found("1 \u{e9}\u{e9}", 4),
            [
                (0, 0..2, Script::Latin, 0),
                (0, 2..4, Script::Latin, 1),
                (1, 4..6, Script::Latin, 0),
            ]
        );
        // The digit and space take the Greek after them across the runs'
        // boundary.
        let greek = found("1 \u{3b1}", 2);
        assert_eq!((greek[0].1.clone(), greek[0].2), (0..2, Script::Greek));
        assert!(greek.iter().all(|item| item.2 == Script::Greek));
    }

    #[test]
    fn common_characters_take_the_surrounding_script() {
        let [mono, ..] = text::bundled();
        let mono = FaceInstance::new(mono, &[]);
        // The digit takes the first script after it; the space after the
        // Greek takes the Greek.
        let items = itemize("1 \u{3b1}\u{3b2} ab", &[&mono]);
        let scripts: Vec<(Range<usize>, Script)> = items
            .iter()
            .map(|(i, _)| (i.range.clone(), i.script))
            .collect();
        assert_eq!(scripts, [(0..7, Script::Greek), (7..9, Script::Latin)]);
    }

    #[test]
    fn presentation_follows_uts_51_sequences_and_selectors() {
        let emoji = [
            // Emoji_Presentation bases, alone, with a modifier, or with a
            // tag sequence.
            "\u{1F600}",
            "\u{1F44D}\u{1F3FB}",
            "\u{1F3F4}\u{E0067}\u{E0062}\u{E0065}\u{E006E}\u{E0067}\u{E007F}",
            // A flag, and a lone regional indicator.
            "\u{1F1FA}\u{1F1F8}",
            "\u{1F1FA}",
            // A keycap, and a text-default base with VS16.
            "1\u{FE0F}\u{20E3}",
            "\u{A9}\u{FE0F}",
            // A text-default modifier base with a modifier.
            "\u{261D}\u{1F3FB}",
            // ZWJ sequences whose first element is text-default, fully
            // qualified or not.
            "\u{2764}\u{FE0F}\u{200D}\u{1F525}",
            "\u{2764}\u{200D}\u{1F525}",
            "\u{1F441}\u{200D}\u{1F5E8}",
            // A text-default base with a tag sequence.
            "\u{2764}\u{E0061}\u{E007F}",
        ];
        for cluster in emoji {
            assert_eq!(order(cluster), Order::Emoji, "{cluster:?}");
            assert_eq!(presentation(order(cluster)), Presentation::Emoji);
        }
        let text = [
            // Text-default emoji characters, alone or in sequences that
            // are not emoji sequences.
            "\u{A9}",
            "#",
            "1\u{20E3}",
            "\u{2764}\u{200D}",
            "\u{2764}\u{E0061}",
            "\u{A9}\u{1F3FB}",
            // VS15 after an emoji base, emoji-default or not, even before
            // a ZWJ.
            "\u{1F600}\u{FE0E}",
            "\u{2764}\u{FE0E}\u{200D}\u{1F525}",
        ];
        for cluster in text {
            assert_eq!(order(cluster), Order::Text, "{cluster:?}");
            assert_eq!(presentation(order(cluster)), Presentation::Text);
        }
        // Selectors after a character that is not an emoji character make
        // no presentation sequence.
        let plain = [
            "a",
            "a\u{301}",
            "\u{5d0}",
            " ",
            "\u{200D}",
            "a\u{FE0F}",
            "a\u{FE0E}",
        ];
        for cluster in plain {
            assert_eq!(order(cluster), Order::Chain, "{cluster:?}");
        }
    }
}
