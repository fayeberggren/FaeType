//! The words of Thai, Lao, Khmer, Myanmar, Chinese, and Japanese text, which
//! write them without spaces: Thai, Lao, Khmer, and Myanmar for line breaking
//! (UAX #14 class SA) and word selection, and Chinese and Japanese for word
//! selection (`segment::words`).
//!
//! No list of words decides, but how much speaks for a word's start at each
//! place where the spelling allows one (`complex/units.rs`). Each spelling unit, alone,
//! with the one before it, and with the two before it, names three rows of a
//! table, and a row holds four weights: for a start two units before, one
//! before, at, and after the unit that completes it. A place thus sums twelve
//! weights, and a word starts there if they come to more than a bound.
//! `tools/ucd-gen/src/words.rs` learns the weights from marked texts.

mod units;

use units::{Rows, Script, Units};

/// The rows of Thai, Lao, Khmer, and Myanmar together, each a `u16` in
/// little-endian order: four weights of 4 bits, each 7 more than its value,
/// which is from -7 to 7. They weigh on, from the lowest bits, the place two
/// units before, the one at, the one before, and the one after.
static WEIGHTS: &[u8; 1 << 19] = include_bytes!("tables/words.bin");

/// The rows of Chinese and Japanese in the same format, 2^19 rows (1 MiB).
static WEIGHTS_CJ: &[u8; 1 << 20] = include_bytes!("tables/words_cj.bin");

/// How many bytes [`Run::find`] looks at together.
const PIECE: usize = 64;

/// The four weights of `row` from a fixed-size `table` (of 2^(32 - `SHIFT`)
/// rows), a byte each in the order of their places. The fixed length lets the
/// compiler prove away the bounds checks. O(1).
#[inline(always)]
fn read_weights<const N: usize, const SHIFT: u32>(table: &[u8; N], row: u32) -> u32 {
    const { assert!((1usize << (32 - SHIFT)) * 2 == N) };
    let at = (row >> SHIFT) as usize * 2;
    let row = u32::from(u16::from_le_bytes([table[at], table[at + 1]]));
    (row | row << 12) & 0x0F0F_0F0F
}

/// What a run is split for.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Purpose {
    /// The places where a line may end (Thai, Lao, Khmer, and Myanmar only).
    /// Where authors mark these themselves, as in Lao, they do so between the
    /// parts of compounds too.
    Lines,
    /// The words that a reader selects (includes Chinese and Japanese).
    Words,
}

/// The words of one run: letters of one of the scripts, with the marks on
/// them. Iterating yields where each but the first starts.
#[derive(Clone, Copy)]
pub(super) struct Run<'a> {
    units: Units<'a>,
    rows: Rows,
    /// What the weights of a word's start, as the table holds them, sum to
    /// more than.
    bound: u32,
    /// The sums of the last four places that a unit weighs on, a byte each,
    /// the first of them lowest.
    sums: u32,
    /// Where the first two of those are, but for the one just decided.
    places: [usize; 2],
    /// Where the run started.
    pub(super) start: usize,
    /// Where the last word found starts, or the run ends once it has no more.
    pub(super) at: usize,
}

impl<'a> Run<'a> {
    /// Starts a run at `start` in `text` if `text[start..]` begins with a
    /// letter of one of this `purpose`'s scripts. O(length of the first cluster).
    #[inline(always)]
    pub(super) fn starting_at(text: &'a [u8], start: usize, purpose: Purpose) -> Option<Run<'a>> {
        let script = Script::of(&text[start..], purpose == Purpose::Words)?;
        Some(Run::new(text, start, script, purpose))
    }

    /// Builds a run whose script is already known. O(length of the first cluster).
    #[inline(always)]
    fn new(text: &'a [u8], start: usize, script: Script, purpose: Purpose) -> Run<'a> {
        let bound = match (script, purpose) {
            (Script::Thai, _) => 82,
            (Script::Lao, Purpose::Lines) => 79,
            (Script::Lao, Purpose::Words) => 84,
            (Script::Khmer, _) => 82,
            (Script::Myanmar, _) => 85,
            (Script::HanKana, _) => 81,
        };
        Run {
            units: Units::new(text, start, script),
            rows: Rows::new(script),
            bound,
            sums: 0,
            places: [start; 2],
            start,
            at: start,
        }
    }

    /// The first run in `text`. O(bytes up to it); iterating is O(n) for its n
    /// bytes.
    #[cfg(test)]
    pub(super) fn first(text: &'a str, purpose: Purpose) -> Option<Run<'a>> {
        Run::find(text.as_bytes(), 0, purpose)
    }

    /// The next run in `text` from byte `from` on. O(bytes up to it).
    #[cfg(test)]
    pub(super) fn after(text: &'a str, from: usize, purpose: Purpose) -> Option<Run<'a>> {
        Run::find(text.as_bytes(), from, purpose)
    }

    /// The byte offsets of the last base letter of the run and its last mark
    /// (equal when it has no trailing mark). O(1).
    pub(super) fn last_cluster(&self) -> (usize, usize) {
        self.units.last_cluster()
    }

    /// The first run from the byte `from` of the UTF-8 `text` on. O(bytes up to it).
    fn find(text: &'a [u8], from: usize, purpose: Purpose) -> Option<Run<'a>> {
        let han_kana = purpose == Purpose::Words;
        // For lines, letters start with E0 or E1; for words, Han and kana
        // add 3- and 4-byte lead bytes (>= E0), leaving ASCII and 2-byte UTF-8
        // untouched. Each piece is tested as a whole before looking inside it.
        let lead = |byte: u8| {
            if han_kana {
                byte >= 0xE0
            } else {
                byte & 0xFE == 0xE0
            }
        };
        let pieces = (from..).step_by(PIECE).zip(text[from..].chunks(PIECE));
        let (start, script) = pieces
            .filter(|(_, piece)| piece.iter().fold(false, |any, &byte| any | lead(byte)))
            .flat_map(|(at, piece)| (at..).zip(piece).filter(|&(_, &byte)| lead(byte)))
            .find_map(|(at, _)| Some((at, Script::of(&text[at..], han_kana)?)))?;
        Some(Run::new(text, start, script, purpose))
    }

    /// Advances over `table` (fixed-size for bounds-check elimination).
    /// O(units until the next word start or the run's end).
    #[inline(always)]
    fn next_in<const N: usize, const SHIFT: u32>(&mut self, table: &[u8; N]) -> Option<usize> {
        while self.units.end() != Some(self.at) {
            // Units of nothing follow the run and decide its last places.
            let (place, key) = self.units.next().unwrap_or((self.units.place(), 0));
            self.sums >>= 8;
            let [r0, r1, r2] = self.rows.next(key);
            self.sums += read_weights::<N, SHIFT>(table, r0)
                + read_weights::<N, SHIFT>(table, r1)
                + read_weights::<N, SHIFT>(table, r2);
            let [decided, next] = self.places;
            self.places = [next, place];
            if self.units.end() == Some(decided) {
                self.at = decided;
            } else if decided > self.at && self.sums & 0xFF > self.bound {
                self.at = decided;
                return Some(decided);
            }
        }
        None
    }

    /// Advances over the SEA weights table directly without checking `HanKana`.
    /// O(units until the next word start or the run's end).
    #[inline(always)]
    pub(super) fn next_sea(&mut self) -> Option<usize> {
        self.next_in::<{ 1 << 19 }, 14>(WEIGHTS)
    }
}

impl Iterator for Run<'_> {
    type Item = usize;

    #[inline(always)]
    fn next(&mut self) -> Option<usize> {
        if self.units.script() == Script::HanKana {
            self.next_in::<{ 1 << 20 }, 13>(WEIGHTS_CJ)
        } else {
            self.next_in::<{ 1 << 19 }, 14>(WEIGHTS)
        }
    }
}

/// The places between the words of each run in `text`, where a line may end,
/// but not the runs' ends, which UAX #14 decides. O(bytes before the first run);
/// iterating is O(n) for n bytes.
pub fn breaks(text: &str) -> impl Iterator<Item = usize> {
    let bytes = text.as_bytes();
    let mut run = Run::find(bytes, 0, Purpose::Lines);
    std::iter::from_fn(move || {
        loop {
            let open = run.as_mut()?;
            if let Some(at) = open.next() {
                return Some(at);
            }
            let from = open.at;
            run = Run::find(bytes, from, Purpose::Lines);
        }
    })
}

/// Whether `c` is accepted as a letter or mark by any complex-script word
/// segmenter (Thai, Lao, Khmer, Myanmar, or Han/kana). O(1).
#[cfg(test)]
pub(super) fn is_complex_word_char(c: char) -> bool {
    let mut buf = [0u8; 4];
    let bytes = c.encode_utf8(&mut buf).as_bytes();
    [
        Script::Thai,
        Script::Lao,
        Script::Khmer,
        Script::Myanmar,
        Script::HanKana,
    ]
    .into_iter()
    .any(|script| script.class(bytes).0 != 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::unicode::props::{self, GeneralCategory, LineBreak};
    use crate::unicode::segment::{self, GRAPHEME, MARK};

    fn split(text: &str) -> Vec<&str> {
        let mut ends: Vec<usize> = breaks(text).collect();
        ends.push(text.len());
        let mut start = 0;
        let word = |end| &text[std::mem::replace(&mut start, end)..end];
        ends.into_iter().map(word).collect()
    }

    #[test]
    fn classes_are_those_of_the_unicode_character_database() {
        let scripts = [
            (Script::Thai, 0xE00..=0xE7F),
            (Script::Lao, 0xE80..=0xEFF),
            (Script::Khmer, 0x1780..=0x17FF),
            (Script::Myanmar, 0x1000..=0x109F),
        ];
        for (script, block) in scripts {
            for c in block.filter_map(char::from_u32) {
                let text = c.to_string();
                let class = script.class(text.as_bytes()).0;
                let properties = props::get(c);
                let mark = matches!(
                    properties.general_category,
                    GeneralCategory::Mn | GeneralCategory::Mc
                );
                let expected = match properties.line_break {
                    LineBreak::SA if mark => units::MARK,
                    LineBreak::SA => units::LETTER,
                    _ => 0,
                };
                assert_eq!(class & (units::LETTER | units::MARK), expected, "{c:?}");
                let starts = Run::first(&text, Purpose::Lines).is_some();
                assert_eq!(starts, expected == units::LETTER, "{c:?}");
            }
        }
    }

    #[test]
    fn runs_break_into_words() {
        assert_eq!(
            split("ภาษาไทยง่ายนิดเดียว"),
            ["ภาษา", "ไทย", "ง่าย", "นิด", "เดียว"]
        );
        assert_eq!(split("ฉันกินข้าวที่บ้าน"), ["ฉัน", "กิน", "ข้าว", "ที่", "บ้าน"]);
        assert_eq!(split("ພາສາລາວ"), ["ພາສາ", "ລາວ"]);
        assert_eq!(split("ភាសាខ្មែរ"), ["ភាសា", "ខ្មែរ"]);
        assert_eq!(split("မြန်မာစာ"), ["မြန်မာ", "စာ"]);
    }

    #[test]
    fn breaks_stay_inside_runs() {
        assert_eq!(split("hello ภาษาไทย world"), ["hello ภาษา", "ไทย world"]);
        assert_eq!(split("ภาษาພາສາ"), ["ภาษาພາສາ"]);
        assert_eq!(split("plain"), ["plain"]);
        assert_eq!(split(""), [""]);
        // Marks stay on their letters, and one on a Latin letter is no part
        // of the run after it.
        assert_eq!(
            split("ภาษา\u{E48}\u{E48}ไทย"),
            ["ภาษา\u{E48}\u{E48}", "ไทย"]
        );
        assert_eq!(split("ab\u{E31}ไทย"), ["ab\u{E31}ไทย"]);
        // The sign that repeats a word starts no line.
        assert_eq!(split("ต่างๆ"), ["ต่างๆ"]);
        // Degenerate runs of binding vowels, repeat signs, or stacked marks
        // stay one unit and never panic or break inside.
        for degenerate in [
            "เ".repeat(10_000),
            "ๆ".repeat(10_000),
            format!("ก{}", "\u{E48}\u{200D}\u{200C}".repeat(10_000)),
        ] {
            assert_eq!(breaks(&degenerate).count(), 0);
        }
    }

    /// Letters and marks in any order, joiners among them, break between
    /// grapheme clusters only, and never before a mark.
    #[test]
    fn breaks_fall_between_clusters() {
        let mut random = 1u32;
        for block in [0xE00, 0xE80, 0x1000, 0x1040, 0x1780] {
            let text = std::iter::repeat_with(|| {
                random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let c = if random >> 28 == 0 { 0x200C } else { block };
                char::from_u32(c + (random >> 16 & if c == block { 127 } else { 1 })).unwrap()
            });
            let text: String = text.take(20_000).collect();
            let flags = segment::flags(&text, false);
            for at in breaks(&text) {
                assert_eq!(
                    flags[at] & (GRAPHEME | MARK),
                    GRAPHEME,
                    "at {at} in {block:X}"
                );
            }
        }
    }

    #[test]
    fn hostile_han_and_kana_runs_stay_linear_and_on_cluster_boundaries() {
        for hostile in [
            "漢".repeat(10_000),
            format!("か{}", "\u{3099}".repeat(10_000)),
            format!("漢{}", "\u{E0100}\u{FE00}".repeat(5_000)),
            "\u{20000}".repeat(10_000),
        ] {
            let mut prev = 0;
            for end in segment::words(&hostile) {
                assert!(hostile.is_char_boundary(end));
                assert!(end >= prev);
                prev = end;
            }
            assert_eq!(prev, hostile.len());
        }
    }
}
