//! Line breaking by dictionary for Thai, Lao, Khmer, and Myanmar, whose
//! words UAX #14 leaves unbroken (class SA): each script's words, from
//! ICU's dictionary sources, as a minimal acyclic automaton that
//! `tools/ucd-gen/` writes (`tables/<script>.dict`, whose layout its
//! `dictionary.rs` states). A run takes the longest dictionary word that a
//! further word follows, trying at most the 3 longest candidates, and text
//! no word starts passes one grapheme cluster at a time until one does.

use super::props::{self, GeneralCategory, LineBreak, Script};
use super::segment;

/// The most candidates tried at one position.
const CANDIDATES: usize = 3;

static THAI: &[u8] = include_bytes!("tables/thai.dict");
static LAO: &[u8] = include_bytes!("tables/lao.dict");
static KHMER: &[u8] = include_bytes!("tables/khmer.dict");
static MYANMAR: &[u8] = include_bytes!("tables/myanmar.dict");

/// One script's word automaton.
#[derive(Clone, Copy)]
struct Dictionary(&'static [u8]);

impl Dictionary {
    /// The dictionary for runs of `script`, if it has one.
    fn of(script: Script) -> Option<Dictionary> {
        match script {
            Script::Thai => Some(Dictionary(THAI)),
            Script::Lao => Some(Dictionary(LAO)),
            Script::Khmer => Some(Dictionary(KHMER)),
            Script::Myanmar => Some(Dictionary(MYANMAR)),
            _ => None,
        }
    }

    /// The `u32` at `index`. O(1).
    fn read(self, index: usize) -> u32 {
        let bytes = &self.0[4 * index..4 * index + 4];
        u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
    }

    /// `c`'s symbol, its index in the alphabet. O(log alphabet).
    fn symbol(self, c: char) -> Option<u32> {
        let letters = self.read(0) as usize;
        let (mut low, mut high) = (0, letters);
        while low < high {
            let middle = (low + high) / 2;
            match self.read(1 + middle).cmp(&(c as u32)) {
                std::cmp::Ordering::Less => low = middle + 1,
                std::cmp::Ordering::Greater => high = middle,
                std::cmp::Ordering::Equal => return Some(middle as u32),
            }
        }
        None
    }

    /// Calls `found` with the end of each word that starts at `start` and
    /// ends by `end`, shortest first, until it returns false. O(w × a) for
    /// words of at most w characters over an alphabet of a.
    fn prefixes(self, text: &str, start: usize, end: usize, mut found: impl FnMut(usize) -> bool) {
        let edges = 1 + self.read(0) as usize;
        let mut list = 1;
        for (offset, c) in text[start..end].char_indices() {
            let Some(symbol) = self.symbol(c) else { return };
            let mut index = list;
            let edge = loop {
                let edge = self.read(edges + index);
                if edge & 0xFF == symbol {
                    break edge;
                }
                if edge >> 9 & 1 == 1 {
                    return;
                }
                index += 1;
            };
            if edge >> 8 & 1 == 1 && !found(start + offset + c.len_utf8()) {
                return;
            }
            list = (edge >> 10) as usize;
            if list == 0 {
                return;
            }
        }
    }

    /// Whether a word starts at `start` and ends by `end`. O(w × a) for
    /// words of at most w characters over an alphabet of a.
    fn starts_word(self, text: &str, start: usize, end: usize) -> bool {
        let mut any = false;
        self.prefixes(text, start, end, |_| {
            any = true;
            false
        });
        any
    }
}

/// Whether a character belongs to a dictionary run of `script`: one of its
/// SA characters, or a mark or joiner, which line breaking attaches to the
/// character before. O(1).
fn in_run(c: char, script: Script) -> bool {
    let properties = props::get(c);
    match properties.line_break {
        LineBreak::SA => properties.script == script,
        LineBreak::CM | LineBreak::ZWJ => true,
        _ => false,
    }
}

/// Adds to `flags`, the [`segment::flags`] of `text`, a line break opportunity
/// at every dictionary word boundary inside each run of Thai, Lao, Khmer, or
/// Myanmar text, never at a run's ends, which UAX #14 decides, and never
/// before a combining mark. O(n × 3) dictionary walks, each O(w × a) for
/// words of at most w characters over an alphabet of a.
pub fn breaks(text: &str, flags: &mut [u8]) {
    let mut chars = text.char_indices().peekable();
    while let Some((start, c)) = chars.next() {
        let properties = props::get(c);
        let dictionary = match properties.line_break {
            LineBreak::SA => Dictionary::of(properties.script),
            _ => None,
        };
        let Some(dictionary) = dictionary else {
            continue;
        };
        let mut end = start + c.len_utf8();
        while let Some(&(at, next)) = chars.peek() {
            if !in_run(next, properties.script) {
                break;
            }
            end = at + next.len_utf8();
            chars.next();
        }
        break_run(dictionary, text, start..end, flags);
    }
}

/// Breaks one run. O(r × 3 × w × a) for r bytes, words of at most w
/// characters, and an alphabet of a.
fn break_run(dictionary: Dictionary, text: &str, run: std::ops::Range<usize>, flags: &mut [u8]) {
    let mark = |offset: usize| {
        text[offset..].chars().next().is_some_and(|c| {
            matches!(
                props::get(c).general_category,
                GeneralCategory::Mn | GeneralCategory::Mc | GeneralCategory::Me
            )
        })
    };
    let mut position = run.start;
    while position < run.end {
        // The first cluster boundary at or after `offset` that is before no
        // combining mark, or the run's end.
        let settle = |mut offset: usize| {
            while offset < run.end && (flags[offset] & segment::GRAPHEME == 0 || mark(offset)) {
                offset += 1;
            }
            offset
        };
        let mut longest = [0usize; CANDIDATES];
        let mut found = 0;
        dictionary.prefixes(text, position, run.end, |end| {
            longest.rotate_left(1);
            longest[CANDIDATES - 1] = end;
            found += 1;
            true
        });
        let next = if found == 0 {
            // No word starts here: pass clusters until one does.
            let mut next = settle(position + 1);
            while next < run.end && !dictionary.starts_word(text, next, run.end) {
                next = settle(next + 1);
            }
            next
        } else {
            let candidates = longest
                .iter()
                .rev()
                .take(found.min(CANDIDATES))
                .map(|&end| settle(end));
            let followed = candidates
                .clone()
                .find(|&end| end >= run.end || dictionary.starts_word(text, end, run.end));
            followed.unwrap_or_else(|| settle(longest[CANDIDATES - 1]))
        };
        if next < run.end {
            flags[next] |= segment::BREAK;
        }
        position = next;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(text: &str) -> Vec<&str> {
        let mut flags = segment::flags(text, false);
        flags.iter_mut().for_each(|flag| *flag &= !segment::BREAK);
        breaks(text, &mut flags);
        let mut pieces = Vec::new();
        let mut start = 0;
        for offset in (0..text.len()).filter(|&at| flags[at] & segment::BREAK != 0) {
            pieces.push(&text[start..offset]);
            start = offset;
        }
        pieces.push(&text[start..]);
        pieces
    }

    fn is_word(script: Script, word: &str) -> bool {
        let dictionary = Dictionary::of(script).unwrap();
        let mut whole = false;
        dictionary.prefixes(word, 0, word.len(), |end| {
            whole |= end == word.len();
            true
        });
        whole
    }

    #[test]
    fn dictionaries_hold_their_words() {
        assert!(is_word(Script::Thai, "กก"));
        assert!(is_word(Script::Thai, "ภาษา"));
        assert!(is_word(Script::Thai, "ไทย"));
        assert!(!is_word(Script::Thai, "กกกกก"));
        assert!(is_word(Script::Lao, "ພາສາ"));
        assert!(is_word(Script::Khmer, "ភាសា"));
        assert!(is_word(Script::Myanmar, "မြန်မာ"));
        assert!(!is_word(Script::Thai, "abc"));
    }

    #[test]
    fn runs_break_into_dictionary_words() {
        assert_eq!(
            split("ภาษาไทยง่ายนิดเดียว"),
            vec!["ภาษา", "ไทย", "ง่าย", "นิด", "เดียว"]
        );
        assert_eq!(split("ฉันกินข้าวที่บ้าน"), vec!["ฉัน", "กิน", "ข้าว", "ที่", "บ้าน"]);
        assert_eq!(split("ພາສາລາວ"), vec!["ພາສາ", "ລາວ"]);
        assert_eq!(split("ភាសាខ្មែរងាយស្រួល"), vec!["ភាសាខ្មែរ", "ងាយស្រួល"]);
        assert_eq!(split("မြန်မာစာ"), vec!["မြန်မာ", "စာ"]);
        let pieces = split("ภาษาไทยง่ายนิดเดียว");
        assert!(pieces.iter().all(|piece| is_word(Script::Thai, piece)));
    }

    #[test]
    fn breaks_stay_inside_runs_and_off_marks() {
        // Latin text and the edges of a run get no dictionary breaks.
        assert_eq!(
            split("hello ภาษาไทย world"),
            vec!["hello ภาษา", "ไทย world"]
        );
        assert_eq!(split("plain"), vec!["plain"]);
        assert_eq!(split(""), vec![""]);
        // A word not in the dictionary stays whole up to the next word,
        // and no break falls before a mark.
        let text = "ฟฟฟภาษา";
        assert_eq!(split(text), vec!["ฟฟฟ", "ภาษา"]);
        let marked = "ภาษา\u{E48}\u{E48}ไทย";
        assert_eq!(split(marked), vec!["ภาษา\u{E48}\u{E48}", "ไทย"]);
    }
}
