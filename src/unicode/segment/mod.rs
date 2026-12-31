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

/// Class IDs that contain Thai, Lao, Myanmar, and Khmer letters (`lb=SA`
/// plus `U+109E`/`U+109F` and `U+17D7`/`U+17DC`).
const SEA_CLASSES: [u8; 6] = [51, 87, 88, 89, 94, 103];
/// Class IDs that contain Han, hiragana, and katakana letters.
const HANKANA_CLASSES: [u8; 8] = [172, 173, 177, 179, 180, 182, 185, 192];

const fn fused_word() -> [u8; 256] {
    let mut cols = props::WORD;
    let mut i = 0;
    while i < SEA_CLASSES.len() {
        let c = SEA_CLASSES[i] as usize;
        cols[c] = match cols[c] {
            0 => data::WORD_COMPLEX_OTHER,
            11 => data::WORD_COMPLEX_ALETTER,
            18 => data::WORD_COMPLEX_KATA,
            other => other,
        };
        i += 1;
    }
    let mut i = 0;
    while i < HANKANA_CLASSES.len() {
        let c = HANKANA_CLASSES[i] as usize;
        cols[c] = match cols[c] {
            0 => data::WORD_COMPLEX_OTHER,
            11 => data::WORD_COMPLEX_ALETTER,
            18 => data::WORD_COMPLEX_KATA,
            other => other,
        };
        i += 1;
    }
    cols
}

const fn fused_line(base: [u8; 256]) -> [u8; 256] {
    let mut cols = base;
    // Classes 87, 88, and 89 already map to columns whose `CELLS` entries carry
    // `COMPLEX`; only the `AL`-merged SEA classes (51, 94, 103) need the
    // duplicate column.
    cols[51] = data::LINE_COMPLEX_AL;
    cols[94] = data::LINE_COMPLEX_AL;
    cols[103] = data::LINE_COMPLEX_AL;
    cols
}

static WORD_FUSED: [u8; 256] = fused_word();
static LINE_FUSED: [u8; 256] = fused_line(props::LINE);
static LINE_CJ_FUSED: [u8; 256] = fused_line(props::LINE_CJ);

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

/// The fused line-break automaton carrying `COMPLEX` on SEA letters. O(1).
fn lines_fused(chinese_or_japanese: bool) -> Automaton {
    Automaton {
        start: Cell(data::LINE as u16),
        columns: match chinese_or_japanese {
            true => &LINE_CJ_FUSED,
            false => &LINE_FUSED,
        },
    }
}

const WORDS_FUSED: Automaton = Automaton {
    start: Cell(data::WORD as u16),
    columns: &WORD_FUSED,
};

impl Cell {
    /// [`BREAK`], [`MANDATORY`], [`HOLD`], [`HELD`], and [`MARK`]. O(1).
    #[inline(always)]
    pub fn answers(self) -> u8 {
        (self.0 & !(data::STATE as u16) & !(data::COMPLEX as u16)) as u8
    }

    /// As [`Cell::answers`], retaining the internal fused `COMPLEX` bit for
    /// [`WithWords`]. O(1).
    #[inline(always)]
    fn raw_answers(self) -> u8 {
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

    /// The same, detecting runs of scripts that write words without spaces
    /// (Thai, Lao, Khmer, Myanmar, and for words Chinese and Japanese) in a
    /// single automaton pass via the fused `COMPLEX` bit. O(1); iterating is
    /// O(n) for n bytes.
    #[inline]
    fn with_words<const WORDS_PURPOSE: bool>(self, text: &str) -> WithWords<'_, WORDS_PURPOSE> {
        WithWords {
            rules: self.boundaries(text),
            run: None,
            state: NORMAL,
        }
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

const NORMAL: u8 = 0;
const DUE: u8 = 1;
const IN_RUN: u8 = 2;

/// The boundaries of an automaton outside runs of scripts that write words
/// without spaces, and in them the starts of their words.
struct WithWords<'a, const WORDS_PURPOSE: bool> {
    /// The automaton, whose `columns` carry the fused `COMPLEX` bit.
    rules: Boundaries<'a, true>,
    run: Option<Run<'a>>,
    state: u8,
}

impl<const WORDS_PURPOSE: bool> WithWords<'_, WORDS_PURPOSE> {
    /// Handles a cell carrying `HOLD`, `HELD`, or the fused `COMPLEX` bit.
    /// Outlined so complex-script run initialization never spills registers
    /// inside [`WithWords::next`]'s hot loop. O(first cluster length).
    #[cold]
    #[inline(never)]
    fn handle_complex(&mut self, answers: u8) -> Option<Break> {
        if answers & data::COMPLEX != 0 && self.rules.next < self.rules.end {
            let purpose = if WORDS_PURPOSE {
                Purpose::Words
            } else {
                Purpose::Lines
            };
            if let Some(run) = Run::starting_at(self.rules.text, self.rules.at, purpose) {
                self.run = Some(run);
                self.state = IN_RUN;
            }
        }
        if answers & (BREAK | HOLD | HELD) == 0 {
            return None;
        }
        if answers & (HOLD | HELD) == 0 {
            return Some(self.rules.here());
        }
        let offset = self.rules.held;
        if answers & HOLD != 0 {
            self.rules.held = self.rules.at;
        }
        if answers & HELD != 0 {
            if answers & BREAK != 0 {
                self.state = DUE;
            }
            return Some(Break {
                offset,
                mandatory: false,
            });
        }
        None
    }

    /// Yields the next word's start inside the active run; when the run ends,
    /// advances the automaton over the run's last cluster and resumes normal
    /// scanning without any pre-scan. O(bytes read).
    #[inline(never)]
    fn next_complex(&mut self) -> Option<Break> {
        let run = self.run.as_mut()?;
        let next = if WORDS_PURPOSE {
            run.next()
        } else {
            run.next_sea()
        };
        if let Some(offset) = next {
            return Some(Break {
                offset,
                mandatory: false,
            });
        }
        self.finish_run();
        None
    }

    /// Advances the automaton over the finished run's last cluster and resets
    /// scanning to `NORMAL` right after it. O(1).
    #[cold]
    #[inline(never)]
    fn finish_run(&mut self) {
        self.state = NORMAL;
        let Some(run) = self.run.take() else { return };
        // Only the last base letter of a run (if not already read as its
        // first) and any trailing mark on it matter to what follows.
        let (base, mark) = run.last_cluster();
        let mut step = |at| {
            if let Some((place, _)) = Place::read(self.rules.text, at) {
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
    }
}

impl<const WORDS_PURPOSE: bool> Iterator for WithWords<'_, WORDS_PURPOSE> {
    type Item = Break;

    #[inline(always)]
    fn next(&mut self) -> Option<Break> {
        if self.state != NORMAL {
            if self.state == DUE {
                self.state = if self.run.is_some() { IN_RUN } else { NORMAL };
                return Some(self.rules.here());
            }
            if let Some(found) = self.next_complex() {
                return Some(found);
            }
        }
        loop {
            let rules = &mut self.rules;
            rules.at = rules.next;
            let class = match Place::read(rules.text, rules.at) {
                Some((place, next)) => {
                    rules.next = next;
                    Some(place.class())
                }
                None if rules.at != rules.end => return None,
                None => {
                    rules.next = usize::MAX;
                    None
                }
            };
            rules.cell = rules.automaton.step(rules.cell, class);
            let answers = rules.cell.raw_answers();
            if answers & (BREAK | HOLD | HELD | data::COMPLEX) == 0 {
                continue;
            }
            if answers & (HOLD | HELD | data::COMPLEX) == 0 {
                return Some(rules.here());
            }
            if let Some(found) = self.handle_complex(answers) {
                return Some(found);
            }
            if self.state == IN_RUN
                && let Some(found) = self.next_complex()
            {
                return Some(found);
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
/// where [`complex`](super::complex) finds a word's start. O(1); iterating is
/// O(n) for n bytes.
#[inline]
pub fn words(text: &str) -> impl Iterator<Item = usize> {
    let words = WORDS_FUSED.with_words::<true>(text);
    words.map(|found| found.offset)
}

/// The default UAX #29 word boundaries of `text`, without complex-script word
/// segmentation (used by `to_titlecase` per Unicode Section 3.13 R3).
/// O(1); iterating is O(n) for n bytes.
#[inline]
pub(super) fn raw_words(text: &str) -> impl Iterator<Item = usize> {
    WORDS.boundaries::<true>(text).map(|found| found.offset)
}

/// The boundaries of `text`'s sentences (UAX #29, section 5.1.1). O(1);
/// iterating is O(n) for n bytes.
pub fn sentences(text: &str) -> impl Iterator<Item = usize> {
    SENTENCES.boundaries::<true>(text).map(|found| found.offset)
}

/// The line break opportunities of `text`, those of [`flags`] and of
/// [`breaks`](super::complex::breaks), after its start and up to its end. O(1);
/// iterating is O(n) for n bytes.
#[inline]
pub fn line_breaks(text: &str, chinese_or_japanese: bool) -> impl Iterator<Item = Break> {
    lines_fused(chinese_or_japanese).with_words::<false>(text)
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
