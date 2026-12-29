//! Text segmentation: extended grapheme clusters, words, and sentences
//! (UAX #29), and line break opportunities (UAX #14). The UAX #29 iterators
//! yield every boundary as a byte offset in increasing order, from 0 to the
//! text's length, or nothing for empty text, so the boundaries partition
//! the text; the line breaker yields each opportunity after the start.
//!
//! `tools/ucd-gen/src/segment.rs` holds the rules, in the annexes' notation,
//! and compiles each set to an automaton that takes one step a character.

use super::complex::{Purpose, Run};
use super::props::{self, Class, Place};

#[rustfmt::skip]
#[path = "../tables/segment.rs"]
mod data;

pub use data::{BREAK, HELD, HOLD, MANDATORY, MARK};

/// A grapheme cluster boundary, in [`flags`].
pub const GRAPHEME: u8 = 4;

/// The compiled rules of one kind of boundary: the cell at a text's start, and each
/// class's column.
#[derive(Clone, Copy)]
pub struct Automaton {
    pub start: Cell,
    columns: &'static [u8; 256],
}

/// What an automaton says of the place before a character, and its state behind that.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cell(u16);

/// UAX #29's grapheme clusters, words, and sentences.
pub const GRAPHEMES: Automaton = Automaton {
    start: Cell(data::GRAPHEME as u16),
    columns: &props::GRAPHEME,
};
pub const WORDS: Automaton = Automaton {
    start: Cell(data::WORD as u16),
    columns: &props::WORD,
};
pub const SENTENCES: Automaton = Automaton {
    start: Cell(data::SENTENCE as u16),
    columns: &props::SENTENCE,
};

/// The rules of [`flags`] for line breaks. O(1).
pub fn lines(chinese_or_japanese: bool) -> Automaton {
    Automaton {
        start: Cell(data::LINE as u16),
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
        (self.0 & !(data::STATE as u16)) as u8
    }
}

impl Automaton {
    /// The cell behind `cell` for a character of `class`, or for the text's end. O(1).
    #[inline(always)]
    pub fn step(self, cell: Cell, class: Option<Class>) -> Cell {
        let column = class.map_or(data::END, |class| self.columns[usize::from(class.0)]);
        // The row and the column share no bit. `+` costs one or two instructions more a character.
        Cell(data::CELLS[usize::from(cell.0 & data::STATE as u16 | u16::from(column))])
    }

    /// The boundaries in `text`, of which some are held if it `HOLDS`. O(1); iterating is
    /// O(n) for n bytes.
    fn boundaries<const HOLDS: bool>(self, text: &str) -> Boundaries<'_, HOLDS> {
        Boundaries {
            automaton: self,
            text: text.as_bytes(),
            end: text.len(),
            next: 0,
            at: 0,
            held: 0,
            cell: self.start,
            due: false,
        }
    }

    /// The same, but in runs of scripts that write words without spaces
    /// (Thai, Lao, Khmer, Myanmar, and for words Chinese and Japanese) the
    /// words that [`complex`](super::complex) finds for `purpose`. O(bytes
    /// before the first run); iterating is O(n) for n bytes.
    #[inline]
    fn with_words(self, text: &str, purpose: Purpose) -> WithWords<'_> {
        let found = WithWords {
            rules: self.boundaries(text),
            run: None,
        };
        found.before(text.as_bytes(), Run::first(text, purpose))
    }
}

#[derive(Clone, Copy)]
struct Boundaries<'a, const HOLDS: bool> {
    automaton: Automaton,
    /// The text up to where to stop, and where it ends.
    text: &'a [u8],
    end: usize,
    /// Where the next character starts, or past any text after this one's end.
    next: usize,
    /// The place looked at last, and the last held one.
    at: usize,
    held: usize,
    /// The cell there, and whether the boundary there is still to be given.
    cell: Cell,
    due: bool,
}

impl<const HOLDS: bool> Boundaries<'_, HOLDS> {
    /// The boundary at the place looked at last. O(1).
    #[inline(always)]
    fn here(&self) -> Break {
        Break {
            offset: self.at,
            mandatory: self.cell.answers() & MANDATORY != 0,
        }
    }
}

impl<const HOLDS: bool> Iterator for Boundaries<'_, HOLDS> {
    type Item = Break;

    #[inline(always)]
    fn next(&mut self) -> Option<Break> {
        if HOLDS && std::mem::take(&mut self.due) {
            return Some(self.here());
        }
        loop {
            self.at = self.next;
            let class = match Place::read(self.text, self.at) {
                Some((place, next)) => {
                    self.next = next;
                    Some(place.class())
                }
                None if self.at != self.end => return None,
                None => {
                    self.next = usize::MAX;
                    None
                }
            };
            self.cell = self.automaton.step(self.cell, class);
            let answers = self.cell.answers();
            debug_assert!(HOLDS || answers & (HOLD | HELD) == 0);
            if answers & (BREAK | HOLD | HELD) == 0 {
                continue;
            }
            if !HOLDS || answers & (HOLD | HELD) == 0 {
                return Some(self.here());
            }
            let offset = self.held;
            if answers & HOLD != 0 {
                self.held = self.at;
            }
            if answers & HELD != 0 {
                self.due = answers & BREAK != 0;
                return Some(Break {
                    offset,
                    mandatory: false,
                });
            }
        }
    }
}

/// The boundaries of an automaton outside runs of scripts that write words
/// without spaces, and in them the starts of their words.
#[derive(Clone, Copy)]
struct WithWords<'a> {
    /// The automaton, which stops after the next run's first letter.
    rules: Boundaries<'a, true>,
    run: Option<Run<'a>>,
}

impl<'a> WithWords<'a> {
    /// Lets the automaton go on in the UTF-8 `text` up to the next `run`. O(1).
    fn before(mut self, text: &'a [u8], run: Option<Run<'a>>) -> Self {
        // A single letter at the text's end has nothing inside.
        self.run = run.filter(|run| run.first_end() < text.len());
        let stop = self.run.map_or(text.len(), |run| run.first_end());
        self.rules.text = &text[..stop];
        self
    }

    /// The next word's start in the run; when it has no more, the automaton goes on
    /// after it. O(bytes read).
    #[inline(never)]
    fn inside(mut self, mut run: Run<'a>) -> (Self, Option<usize>) {
        let word = run.next();
        self.run = Some(run);
        if word.is_none() {
            // Only the last base letter of a run (if not already read as its
            // first) and any trailing mark on it matter to what follows.
            let (base, mark) = run.last_cluster();
            let mut step = |at| {
                if let Some((place, _)) = Place::read(run.text, at) {
                    self.rules.cell = self
                        .rules
                        .automaton
                        .step(self.rules.cell, Some(place.class()));
                }
            };
            if base > run.start {
                step(base);
            }
            if mark > base {
                step(mark);
            }
            self.rules.next = run.at;
            self = self.before(run.text, run.following());
        }
        (self, word)
    }
}

impl Iterator for WithWords<'_> {
    type Item = Break;

    #[inline(always)]
    fn next(&mut self) -> Option<Break> {
        loop {
            if let Some(boundary) = self.rules.next() {
                return Some(boundary);
            }
            let word;
            (*self, word) = self.inside(self.run?);
            if let Some(offset) = word {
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
    GRAPHEMES
        .boundaries::<false>(text)
        .map(|found| found.offset)
}

/// The end of the extended grapheme cluster that starts at `start`, which
/// must be a boundary below the text's length. O(cluster length).
pub fn next_grapheme_boundary(text: &str, start: usize) -> usize {
    let mut boundaries = graphemes(&text[start..]);
    boundaries
        .nth(1)
        .map_or(text.len(), |length| start + length)
}

/// The boundaries of `text`'s words (UAX #29, section 4.1.1), those inside a
/// run of Thai, Lao, Khmer, Myanmar, Han, hiragana, or katakana letters only
/// where [`complex`](super::complex) finds a word's start. O(bytes before the
/// first such run); iterating is O(n) for n bytes.
#[inline]
pub fn words(text: &str) -> impl Iterator<Item = usize> {
    let words = WORDS.with_words(text, Purpose::Words);
    words.map(|found| found.offset)
}

/// The boundaries of `text`'s sentences (UAX #29, section 5.1.1). O(1);
/// iterating is O(n) for n bytes.
pub fn sentences(text: &str) -> impl Iterator<Item = usize> {
    SENTENCES.boundaries::<true>(text).map(|found| found.offset)
}

/// The line break opportunities of `text`, those of [`flags`] and of
/// [`breaks`](super::complex::breaks), after its start and up to its end. O(bytes
/// before the first run of that); iterating is O(n) for n bytes.
#[inline]
pub fn line_breaks(text: &str, chinese_or_japanese: bool) -> impl Iterator<Item = Break> {
    lines(chinese_or_japanese).with_words(text, Purpose::Lines)
}

/// What lies at each byte offset of `text`: a grapheme cluster boundary, a
/// line break opportunity, a mandatory one, a mark; at its length, the first
/// three. Lines break under CSS Text 3's `line-break: normal`, which differs
/// from UAX #14's default rules in two places: no line breaks before a suffix
/// (PO) or after a prefix (PR) of East_Asian_Width A, F, or W, which only
/// `loose` allows; and where the text's writing system is
/// `chinese_or_japanese`, U+301C WAVE DASH and U+30A0 KATAKANA-HIRAGANA DOUBLE
/// HYPHEN are as ideographs, so a line may break before them. In addition, no
/// line breaks across spaces between a Thai or Lao letter and U+0E46 or U+0EC6.
/// O(n) for n bytes.
pub fn flags(text: &str, chinese_or_japanese: bool) -> Vec<u8> {
    let lines = lines(chinese_or_japanese);
    let mut flags = vec![0; text.len() + 1];
    let (mut at, mut held) = (0, 0);
    let (mut cluster, mut line) = (GRAPHEMES.start, lines.start);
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
