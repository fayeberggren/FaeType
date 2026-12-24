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

use data::WIDTH;
pub use data::{BREAK, HELD, HOLD, MANDATORY, MARK};

/// A grapheme cluster boundary, in [`flags`].
pub const GRAPHEME: u8 = 4;

/// The compiled rules of one kind of boundary: `rows` has one for each state, and
/// `columns` each class's column.
#[derive(Clone, Copy)]
pub struct Automaton {
    rows: &'static [[u16; WIDTH]],
    columns: &'static [u8; 256],
}

/// What an automaton says of the place before a character, and its state behind that;
/// by default those at the text's start.
#[derive(Clone, Copy, Default)]
pub struct Cell(u16);

/// UAX #29's grapheme clusters, words, and sentences.
pub const GRAPHEMES: Automaton = Automaton {
    rows: &data::GRAPHEME,
    columns: &props::GRAPHEME,
};
pub const WORDS: Automaton = Automaton {
    rows: &data::WORD,
    columns: &props::WORD,
};
pub const SENTENCES: Automaton = Automaton {
    rows: &data::SENTENCE,
    columns: &props::SENTENCE,
};

/// The rules of [`flags`] for line breaks. O(1).
pub fn lines(chinese_or_japanese: bool) -> Automaton {
    Automaton {
        rows: &data::LINE,
        columns: match chinese_or_japanese {
            true => &props::LINE_CJ,
            false => &props::LINE,
        },
    }
}

impl Cell {
    /// [`BREAK`], [`MANDATORY`], [`HOLD`], [`HELD`], and [`MARK`]. O(1).
    #[inline(always)]
    pub fn answers(self) -> u8 {
        self.0 as u8 & (WIDTH - 1) as u8
    }
}

impl Automaton {
    /// The cell behind `cell` for a character of `class`, or for the text's end. O(1).
    #[inline(always)]
    pub fn step(self, cell: Cell, class: Option<Class>) -> Cell {
        let row = usize::from(cell.0) & !(WIDTH - 1);
        let column = class.map_or(WIDTH - 1, |class| {
            usize::from(self.columns[usize::from(class.0)])
        });
        Cell(self.rows.as_flattened()[row + column])
    }

    /// The boundaries in `text`. O(1); iterating is O(n) for n bytes.
    fn boundaries(self, text: &str) -> Boundaries<'_> {
        Boundaries {
            automaton: self,
            text: text.as_bytes(),
            next: 0,
            at: 0,
            held: 0,
            cell: Cell::default(),
        }
    }
}

struct Boundaries<'a> {
    automaton: Automaton,
    text: &'a [u8],
    /// Where the next character starts, or past the text after its end.
    next: usize,
    /// The place looked at last, and the last held one.
    at: usize,
    held: usize,
    /// The cell there, without [`HELD`] once the break at the held place is given.
    cell: Cell,
}

impl Boundaries<'_> {
    /// The boundary at the place looked at last. O(1).
    #[inline(always)]
    fn here(&self) -> Break {
        Break {
            offset: self.at,
            mandatory: self.cell.answers() & MANDATORY != 0,
        }
    }
}

impl Iterator for Boundaries<'_> {
    type Item = Break;

    #[inline(always)]
    fn next(&mut self) -> Option<Break> {
        if self.cell.answers() & HELD != 0 {
            self.cell.0 -= u16::from(HELD);
            if self.cell.answers() & BREAK != 0 {
                return Some(self.here());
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
            match self.cell.answers() & (BREAK | HOLD | HELD) {
                0 => continue,
                BREAK => return Some(self.here()),
                _ => {}
            }
            let offset = self.held;
            if self.cell.answers() & HOLD != 0 {
                self.held = self.at;
            }
            if self.cell.answers() & HELD != 0 {
                return Some(Break {
                    offset,
                    mandatory: false,
                });
            }
        }
    }
}

/// A boundary before the character at `offset`, or at the end of the text; `mandatory`
/// for a line break after a hard one and at the end of the text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Break {
    pub offset: usize,
    pub mandatory: bool,
}

/// The boundaries of `text`'s extended grapheme clusters (UAX #29, section
/// 3.1.1). O(1); iterating is O(n) for n bytes.
pub fn graphemes(text: &str) -> impl Iterator<Item = usize> {
    GRAPHEMES.boundaries(text).map(|found| found.offset)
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
pub fn words(text: &str) -> impl Iterator<Item = usize> {
    WORDS.boundaries(text).map(|found| found.offset)
}

/// The boundaries of `text`'s sentences (UAX #29, section 5.1.1). O(1);
/// iterating is O(n) for n bytes.
pub fn sentences(text: &str) -> impl Iterator<Item = usize> {
    SENTENCES.boundaries(text).map(|found| found.offset)
}

/// The line break opportunities of `text`, those of [`flags`], after its
/// start and up to its end. O(1); iterating is O(n) for n bytes.
pub fn line_breaks(text: &str, chinese_or_japanese: bool) -> impl Iterator<Item = Break> {
    lines(chinese_or_japanese).boundaries(text)
}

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
    let (mut at, mut held) = (0, 0);
    let (mut cluster, mut line) = (Cell::default(), Cell::default());
    while let Some((place, next)) = Place::read(text.as_bytes(), at) {
        cluster = GRAPHEMES.step(cluster, Some(place.class()));
        line = lines.step(line, Some(place.class()));
        flags[at] = line.answers() & (BREAK | MANDATORY | MARK);
        if cluster.answers() & BREAK != 0 {
            flags[at] |= GRAPHEME;
        }
        if line.answers() & HELD != 0 {
            flags[held] |= BREAK;
        }
        if line.answers() & HOLD != 0 {
            held = at;
        }
        at = next;
    }
    if lines.step(line, None).answers() & HELD != 0 {
        flags[held] |= BREAK;
    }
    flags[at] = GRAPHEME | BREAK | MANDATORY;
    flags
}

#[cfg(test)]
mod tests;
