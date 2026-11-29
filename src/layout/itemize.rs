//! Itemization (`docs/design.md`, Paragraph layout, step 1) by script,
//! presentation, and face: common and inherited characters take the
//! script around them, and each grapheme cluster takes the first face, in
//! its presentation's order of a chain, that covers all its code points,
//! in its NFC or its NFD form.
//!
//! A cluster's presentation and face order follow UTS #51's properties
//! and sequences: an emoji ZWJ, modifier, flag, tag, or keycap sequence, a
//! base followed by VS16, or an `Emoji_Presentation` base without VS15
//! takes emoji presentation and tries the faces with colour glyphs first;
//! an `Emoji` base without `Emoji_Presentation` and without VS16, or any
//! base followed by VS15, takes text presentation and tries the faces
//! without a colour glyph for the base first, that glyph being the one
//! `cmap` format 14 gives the base and its selector; any other cluster
//! takes text presentation in chain order. Default-ignorables count as
//! covered by every face, and spaces by every face with U+0020, except
//! U+1680 OGHAM SPACE MARK; a cluster no face covers takes the first face
//! in its order that covers its base, else the chain's first, which draws
//! `.notdef`. A cluster stays in one face, so an emoji ZWJ sequence its
//! face does not ligate shapes there as its components, the joiners
//! hidden. [`itemize_runs`] itemises ranges of a text, each with its own
//! chain, as paragraph layout cuts it by style and bidi level.

use std::ops::Range;

use crate::color;
use crate::face::FaceInstance;
use crate::tables::cmap::Variant;
use crate::unicode::normalize::{self, Form};
use crate::unicode::props::{self, GeneralCategory, GraphemeBreak, Script};
use crate::unicode::segment::graphemes;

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

/// A run of one script, presentation, and face of the chain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Item {
    pub range: Range<usize>,
    pub script: Script,
    pub presentation: Presentation,
    /// The face's index in the chain.
    pub face: usize,
}

/// Whether `face` draws `c`: maps it, or `c` is default-ignorable, or a
/// space the face's U+0020 draws. O(log s).
fn covers(face: &FaceInstance, c: char) -> bool {
    let properties = props::get(c);
    if properties.default_ignorable {
        return true;
    }
    if properties.general_category == GeneralCategory::Zs && c != '\u{1680}' {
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
    if second == Some(VS15) {
        return Order::Text;
    }
    let properties = props::get(base);
    if second == Some(VS16) {
        return Order::Emoji;
    }
    if !properties.emoji {
        return Order::Chain;
    }
    if properties.emoji_presentation {
        return Order::Emoji;
    }
    let all: Vec<char> = cluster.chars().collect();
    if emoji_sequence(&all) {
        Order::Emoji
    } else {
        Order::Text
    }
}

/// The presentation of `cluster`, a grapheme cluster (UTS #51). O(cluster).
pub fn presentation(cluster: &str) -> Presentation {
    match order(cluster) {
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

/// The face of a grapheme cluster and its presentation: the first of
/// `faces`, in the cluster's order, that covers it whole in either form,
/// else the first in that order that covers its base, else 0. `colour`
/// tells which faces have colour glyphs. O(faces × (cluster + log
/// faces)), plus [`color::has_color_glyph`] for each face with colour
/// glyphs when the cluster is an emoji character in text presentation.
fn face_of(cluster: &str, faces: &[&FaceInstance], colour: &[bool]) -> (usize, Presentation) {
    let order = order(cluster);
    let mut chars = cluster.chars();
    let base = chars.next().unwrap_or(' ');
    let selector = chars
        .next()
        .filter(|&c| matches!(c, '\u{FE00}'..='\u{FE0F}' | '\u{E0100}'..='\u{E01EF}'));
    let mut ranked: Vec<usize> = (0..faces.len()).collect();
    // Both sorts are stable, so chain order holds within each group.
    match order {
        Order::Emoji => ranked.sort_by_key(|&i| !colour[i]),
        Order::Text => ranked.sort_by_cached_key(|&i| {
            colour[i]
                && base_glyph(faces[i], base, selector)
                    .is_some_and(|glyph| color::has_color_glyph(faces[i].face(), glyph))
        }),
        Order::Chain => {}
    }
    let presentation = match order {
        Order::Emoji => Presentation::Emoji,
        Order::Text | Order::Chain => Presentation::Text,
    };
    let forms = [
        normalize::normalize(cluster, Form::Nfc),
        normalize::normalize(cluster, Form::Nfd),
    ];
    let whole = ranked.iter().copied().find(|&i| {
        forms
            .iter()
            .any(|form| form.chars().all(|c| covers(faces[i], c)))
    });
    let face = whole
        .or_else(|| ranked.iter().copied().find(|&i| covers(faces[i], base)))
        .unwrap_or(0);
    (face, presentation)
}

/// The script of each character: its own, or for common and inherited
/// characters the resolved script before them, else the first after
/// them; `Common` when the text has no other. O(n).
fn scripts(text: &str) -> Vec<Script> {
    let own: Vec<Script> = text.chars().map(|c| props::get(c).script).collect();
    let real = |s: Script| !matches!(s, Script::Common | Script::Inherited | Script::Unknown);
    let first = own
        .iter()
        .copied()
        .find(|&s| real(s))
        .unwrap_or(Script::Common);
    let mut current = first;
    own.into_iter()
        .map(|s| {
            if real(s) {
                current = s;
            }
            current
        })
        .collect()
}

/// `text` cut into items of one script, presentation, and face of
/// `faces`, a fallback chain in order. O(n × faces + n log n).
pub fn itemize(text: &str, faces: &[&FaceInstance]) -> Vec<Item> {
    itemize_runs(text, &[(0..text.len(), faces)])
        .into_iter()
        .map(|(_, item)| item)
        .collect()
}

/// The items of each of `runs`, ranges of `text` in order with their
/// fallback chains, each with the index of the run it lies in. Scripts
/// resolve over the whole text, across the runs; grapheme clusters do
/// not cross a run's ends. O(n × faces × log faces + n log n) for n
/// bytes and the longest chain, the logs from ordering each cluster's
/// faces and finding its script, plus a table lookup per face for each
/// run.
pub fn itemize_runs(text: &str, runs: &[(Range<usize>, &[&FaceInstance])]) -> Vec<(usize, Item)> {
    let scripts = scripts(text);
    let starts: Vec<usize> = text.char_indices().map(|(at, _)| at).collect();
    let script_at = |byte: usize| scripts[starts.partition_point(|&s| s < byte)];
    let mut items: Vec<(usize, Item)> = Vec::new();
    for (run, (range, faces)) in runs.iter().enumerate() {
        let colour: Vec<bool> = faces
            .iter()
            .map(|face| color::has_color(face.face()))
            .collect();
        let first = items.len();
        let mut boundaries: Vec<usize> = graphemes(&text[range.clone()])
            .map(|at| range.start + at)
            .chain(std::iter::once(range.end))
            .collect();
        boundaries.dedup();
        for window in boundaries.windows(2) {
            let (start, end) = (window[0], window[1]);
            let (face, presentation) = face_of(&text[start..end], faces, &colour);
            // A cluster may hold more than one script only through marks,
            // which take their base's.
            let script = script_at(start);
            match items[first..].last_mut() {
                Some((_, last))
                    if last.face == face
                        && last.script == script
                        && last.presentation == presentation =>
                {
                    last.range.end = end
                }
                _ => items.push((
                    run,
                    Item {
                        range: start..end,
                        script,
                        presentation,
                        face,
                    },
                )),
            }
        }
    }
    items
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_fonts as text;

    #[test]
    fn clusters_take_the_first_face_that_covers_them() {
        let [mono, _, neue, _] = text::bundled();
        let mono = FaceInstance::new(mono, &[]);
        let neue = FaceInstance::new(neue, &[]);
        let chain = [&mono, &neue];
        // Comic Mono has ASCII but not é, which Comic Neue has; e + U+0301
        // composes to é, so it takes Comic Neue whole.
        let items = itemize("caf\u{e9} cafe\u{301}!", &chain);
        let faces: Vec<(Range<usize>, usize)> =
            items.iter().map(|i| (i.range.clone(), i.face)).collect();
        assert_eq!(
            faces,
            [(0..3, 0), (3..5, 1), (5..9, 0), (9..12, 1), (12..13, 0)]
        );
        // Default-ignorables and spaces never split a run.
        let items = itemize("a\u{200D}b\u{2003}c", &chain);
        assert_eq!(items.len(), 1);
        // Nothing covers U+4E00, so it takes the first face.
        assert_eq!(itemize("\u{4E00}", &chain)[0].face, 0);
    }

    #[test]
    fn runs_itemize_with_their_own_chains() {
        let [mono, _, neue, _] = text::bundled();
        let mono = FaceInstance::new(mono, &[]);
        let neue = FaceInstance::new(neue, &[]);
        let first: &[&FaceInstance] = &[&mono, &neue];
        let second: &[&FaceInstance] = &[&neue, &mono];
        let found = |text: &str, cut: usize| -> Vec<(usize, Range<usize>, Script, usize)> {
            itemize_runs(text, &[(0..cut, first), (cut..text.len(), second)])
                .into_iter()
                .map(|(run, i)| (run, i.range, i.script, i.face))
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
        let scripts: Vec<(Range<usize>, Script)> =
            items.iter().map(|i| (i.range.clone(), i.script)).collect();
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
            // A keycap, and text-default bases with VS16.
            "1\u{FE0F}\u{20E3}",
            "\u{A9}\u{FE0F}",
            "a\u{FE0F}",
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
            assert_eq!(presentation(cluster), Presentation::Emoji);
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
            // VS15 after any base, emoji-default or not, even before a
            // ZWJ.
            "\u{1F600}\u{FE0E}",
            "\u{2764}\u{FE0E}\u{200D}\u{1F525}",
            "a\u{FE0E}",
        ];
        for cluster in text {
            assert_eq!(order(cluster), Order::Text, "{cluster:?}");
            assert_eq!(presentation(cluster), Presentation::Text);
        }
        for cluster in ["a", "a\u{301}", "\u{5d0}", " ", "\u{200D}"] {
            assert_eq!(order(cluster), Order::Chain, "{cluster:?}");
        }
    }
}
