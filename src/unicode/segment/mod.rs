//! Text segmentation: extended grapheme clusters, words, and sentences
//! (UAX #29), and line break opportunities (UAX #14). The UAX #29 iterators
//! yield every boundary as a byte offset in increasing order, from 0 to the
//! text's length, or nothing for empty text, so the boundaries partition
//! the text; the line breaker yields each opportunity after the start.
//!
//! `tools/ucd-gen/src/segment.rs` holds the rules, in the annexes' notation,
//! and compiles each set to an automaton that takes one step a character.

use super::props::{self, Class, Place};

#[rustfmt::skip]
#[path = "../tables/segment.rs"]
mod data;

use data::ANSWERS;
/// A break is where the automaton last answered `HOLD` before this cell, which may
/// answer it again, since what follows allows one there.
pub use data::HELD;
/// What follows decides whether there is a break here.
pub use data::HOLD;

/// The compiled rules of one kind of boundary: `rows` has one for each state, and
/// `columns` each class's column.
#[derive(Clone, Copy)]
pub struct Automaton<const WIDTH: usize> {
    rows: &'static [[u16; WIDTH]],
    columns: &'static [u8; 256],
}

/// UAX #29's grapheme clusters, words, and sentences.
pub const GRAPHEMES: Automaton<32> = Automaton {
    rows: &data::GRAPHEME,
    columns: &props::GRAPHEME,
};
pub const WORDS: Automaton<32> = Automaton {
    rows: &data::WORD,
    columns: &props::WORD,
};
pub const SENTENCES: Automaton<32> = Automaton {
    rows: &data::SENTENCE,
    columns: &props::SENTENCE,
};

/// The rules of [`flags`] for line breaks. O(1).
pub fn lines(chinese_or_japanese: bool) -> Automaton<64> {
    Automaton {
        rows: &data::LINE,
        columns: match chinese_or_japanese {
            true => &props::LINE_CJ,
            false => &props::LINE,
        },
    }
}

impl<const WIDTH: usize> Automaton<WIDTH> {
    /// The cell after `cell`, 0 at the text's start, for a character of `class`, or
    /// for the text's end: the answers for the place before it, [`BREAK`],
    /// [`MANDATORY`], [`MARK`], [`HOLD`], and [`HELD`], and above them the state,
    /// which is all of a cell that the next step reads. O(1).
    #[inline(always)]
    pub fn step(self, cell: u16, class: Option<Class>) -> u16 {
        let row = usize::from(cell >> ANSWERS << ANSWERS) * (WIDTH >> ANSWERS);
        let column = class.map_or(WIDTH - 1, |class| {
            usize::from(self.columns[usize::from(class.0)])
        });
        self.rows.as_flattened()[row + column]
    }

    /// The boundaries in `text`, with the answers there. O(1); iterating is O(n) for
    /// n bytes.
    fn boundaries(self, text: &str) -> Boundaries<'_, WIDTH> {
        Boundaries {
            automaton: self,
            text: text.as_bytes(),
            next: 0,
            at: 0,
            held: 0,
            cell: 0,
        }
    }
}

struct Boundaries<'a, const WIDTH: usize> {
    automaton: Automaton<WIDTH>,
    text: &'a [u8],
    /// Where the next character starts, or past the text after its end.
    next: usize,
    /// The place looked at last, and the last held one.
    at: usize,
    held: usize,
    /// The cell there, without [`HELD`] once the break at the held place is given.
    cell: u16,
}

impl<const WIDTH: usize> Iterator for Boundaries<'_, WIDTH> {
    type Item = (usize, u16);

    #[inline(always)]
    fn next(&mut self) -> Option<(usize, u16)> {
        if self.cell & HELD != 0 {
            self.cell -= HELD;
            if self.cell & data::BREAK != 0 {
                return Some((self.at, self.cell));
            }
        }
        loop {
            self.at = self.next;
            let class = match Place::read(self.text, self.at) {
                Some((place, next)) => {
                    self.next = next;
                    Some(place.class())
                }
                None if self.at > self.text.len() => return None,
                None => {
                    self.next += 1;
                    None
                }
            };
            self.cell = self.automaton.step(self.cell, class);
            match self.cell & (data::BREAK | HOLD | HELD) {
                0 => continue,
                data::BREAK => return Some((self.at, self.cell)),
                _ => {}
            }
            let before = self.held;
            if self.cell & HOLD != 0 {
                self.held = self.at;
            }
            if self.cell & HELD != 0 {
                return Some((before, 0));
            }
        }
    }
}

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
    GRAPHEMES.boundaries(text).map(|(offset, _)| offset)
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
    WORDS.boundaries(text).map(|(offset, _)| offset)
}

/// The boundaries of `text`'s sentences (UAX #29, section 5.1.1). O(1);
/// iterating is O(n) for n bytes.
pub fn sentences(text: &str) -> impl Iterator<Item = usize> + '_ {
    SENTENCES.boundaries(text).map(|(offset, _)| offset)
}

/// The line break opportunities of `text`, those of [`flags`], after its
/// start and up to its end. O(1); iterating is O(n) for n bytes.
pub fn line_breaks(text: &str, chinese_or_japanese: bool) -> impl Iterator<Item = Break> + '_ {
    let breaks = lines(chinese_or_japanese).boundaries(text);
    breaks.map(|(offset, cell)| Break {
        offset,
        mandatory: cell & data::MANDATORY != 0,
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
    let lines = lines(chinese_or_japanese);
    let mut flags = vec![0; text.len() + 1];
    let (mut at, mut cluster, mut line, mut held) = (0, 0, 0, 0);
    while let Some((place, next)) = Place::read(text.as_bytes(), at) {
        cluster = GRAPHEMES.step(cluster, Some(place.class()));
        line = lines.step(line, Some(place.class()));
        flags[at] = line as u8 & (BREAK | MANDATORY | MARK);
        if cluster & data::BREAK != 0 {
            flags[at] |= GRAPHEME;
        }
        if line & HELD != 0 {
            flags[held] |= BREAK;
        }
        if line & HOLD != 0 {
            held = at;
        }
        at = next;
    }
    if lines.step(line, None) & HELD != 0 {
        flags[held] |= BREAK;
    }
    flags[at] = GRAPHEME | BREAK | MANDATORY;
    flags
}

#[cfg(test)]
mod tests;
