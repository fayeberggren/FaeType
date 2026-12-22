//! Text segmentation: extended grapheme clusters, words, and sentences
//! (UAX #29), and line break opportunities (UAX #14). The UAX #29 iterators
//! yield every boundary as a byte offset in increasing order, from 0 to the
//! text's length, or nothing for empty text, so the boundaries partition
//! the text; the line breaker yields each opportunity after the start.
//!
//! `tools/ucd-gen/src/segment.rs` holds the rules, in the annexes' notation,
//! and compiles each set to an automaton that takes one step a character.

use super::props;

#[rustfmt::skip]
#[path = "../tables/segment.rs"]
mod data;

use data::{ANSWERS, HELD, HOLD};

/// A line break opportunity before the character at `offset`, or at the
/// end of the text; `mandatory` for one after a hard line break and at the
/// end of the text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Break {
    pub offset: usize,
    pub mandatory: bool,
}

/// The boundaries of `text`'s extended grapheme clusters (UAX #29, section
/// 3.1.1). O(1); iterating is O(n) for n bytes.
pub fn graphemes(text: &str) -> impl Iterator<Item = usize> + '_ {
    let class = |c| props::get(c).grapheme_class;
    boundaries(text, &data::GRAPHEME, class)
}

/// The end of the extended grapheme cluster that starts at `start`, which
/// must be a boundary below the text's length. O(cluster length).
pub fn next_grapheme_boundary(text: &str, start: usize) -> usize {
    let mut boundaries = graphemes(&text[start..]);
    boundaries
        .nth(1)
        .map_or(text.len(), |length| start + length)
}

/// The boundaries of `text`'s words (UAX #29, section 4.1.1). O(1);
/// iterating is O(n) for n bytes.
pub fn words(text: &str) -> impl Iterator<Item = usize> + '_ {
    let class = |c| props::get(c).word_class;
    boundaries(text, &data::WORD, class)
}

/// The boundaries of `text`'s sentences (UAX #29, section 5.1.1). O(1);
/// iterating is O(n) for n bytes.
pub fn sentences(text: &str) -> impl Iterator<Item = usize> + '_ {
    let class = |c| props::get(c).sentence_class;
    boundaries(text, &data::SENTENCE, class)
}

/// The line break opportunities of `text`, those of [`flags`], after its
/// start and up to its end. O(n) for n bytes.
pub fn line_breaks(text: &str, chinese_or_japanese: bool) -> impl Iterator<Item = Break> + use<> {
    let flags = flags(text, chinese_or_japanese).into_iter().enumerate();
    flags
        .skip(1)
        .filter(|(_, flag)| flag & BREAK != 0)
        .map(|(offset, flag)| Break {
            offset,
            mandatory: flag & MANDATORY != 0,
        })
}

/// A line break opportunity, in [`flags`].
pub const BREAK: u8 = data::BREAK as u8;
/// A mandatory line break.
pub const MANDATORY: u8 = data::MANDATORY as u8;
/// A grapheme cluster boundary.
pub const GRAPHEME: u8 = 4;
/// A mark on the character before it (LB9); no line breaks between them.
pub const MARK: u8 = data::MARK as u8;

/// What lies at each byte offset of `text`: a grapheme cluster boundary, a
/// line break opportunity, a mandatory one, a mark; at its length, the first
/// three. Lines break under CSS Text 3's `line-break: normal`, which differs
/// from UAX #14's default rules in two places: no line breaks before a suffix
/// (PO) or after a prefix (PR) of East_Asian_Width A, F, or W, which only
/// `loose` allows; and where the text's writing system is
/// `chinese_or_japanese`, U+301C WAVE DASH and U+30A0 KATAKANA-HIRAGANA DOUBLE
/// HYPHEN are as ideographs, so a line may break before them. O(n) for n
/// bytes.
pub fn flags(text: &str, chinese_or_japanese: bool) -> Vec<u8> {
    let mut flags = vec![0; text.len() + 1];
    let (mut cluster, mut line, mut held) = (0, 0, 0);
    for (offset, c) in text.char_indices() {
        let ideograph = chinese_or_japanese && matches!(c, '\u{301C}' | '\u{30A0}');
        let class = props::get(if ideograph { '\u{4E00}' } else { c });
        cluster =
            data::GRAPHEME[usize::from(cluster >> ANSWERS)][usize::from(class.grapheme_class)];
        line = data::LINE[usize::from(line >> ANSWERS)][usize::from(class.line_class)];
        flags[offset] = line as u8 & (BREAK | MANDATORY | MARK);
        if cluster & data::BREAK != 0 {
            flags[offset] |= GRAPHEME;
        }
        if line & HELD != 0 {
            flags[held] |= BREAK;
        }
        if line & HOLD != 0 {
            held = offset;
        }
    }
    let [.., end] = data::LINE[usize::from(line >> ANSWERS)];
    if end & HELD != 0 {
        flags[held] |= BREAK;
    }
    flags[text.len()] = GRAPHEME | BREAK | MANDATORY;
    flags
}

/// The boundaries of `text` that the automaton `rows` finds, given each
/// character's class. O(1); iterating is O(n) for n bytes.
fn boundaries<'a, const CLASSES: usize>(
    text: &'a str,
    rows: &'static [[u16; CLASSES]],
    class: impl Fn(char) -> u8 + 'a,
) -> impl Iterator<Item = usize> + 'a {
    let characters = text.char_indices();
    let classes = characters.map(move |(offset, c)| (offset, usize::from(class(c))));
    let (mut cell, mut held) = (0, 0);
    let steps = classes.chain([(text.len(), CLASSES - 1)]);
    steps.flat_map(move |(offset, class)| {
        cell = rows[usize::from(cell >> ANSWERS)][class];
        let decided = (cell & HELD != 0).then_some(held);
        if cell & HOLD != 0 {
            held = offset;
        }
        let here = (cell & data::BREAK != 0).then_some(offset);
        decided.into_iter().chain(here)
    })
}

#[cfg(test)]
mod tests;
