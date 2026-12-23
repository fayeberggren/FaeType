//! Line breaking by dictionary for Thai, Lao, Khmer, and Myanmar, whose
//! words UAX #14 leaves unbroken (class SA): each script's words, from
//! ICU's dictionary sources, as a minimal acyclic automaton that
//! `tools/ucd-gen/` writes (`tables/<script>.dict`, whose layout its
//! `dictionary.rs` states). A run takes the longest dictionary word that a
//! further word follows, trying at most the 3 longest candidates, and text
//! no word starts passes one grapheme cluster at a time until one does.

use std::ops::Range;

use super::props::{self, LineBreak, Script};
use super::segment::{BREAK, GRAPHEME, MARK};

/// The most candidates tried at one position.
const CANDIDATES: usize = 3;

/// One script's word automaton: the numbers of its file, little-endian.
#[derive(Clone, Copy)]
struct Dictionary {
    alphabet: &'static [[u8; 4]],
    edges: &'static [[u8; 4]],
}

impl Dictionary {
    /// The dictionary for runs of `script`, if it has one.
    fn of(script: Script) -> Option<Dictionary> {
        let file: &[u8] = match script {
            Script::Thai => include_bytes!("tables/thai.dict"),
            Script::Lao => include_bytes!("tables/lao.dict"),
            Script::Khmer => include_bytes!("tables/khmer.dict"),
            Script::Myanmar => include_bytes!("tables/myanmar.dict"),
            _ => return None,
        };
        let (&letters, numbers) = file.as_chunks().0.split_first()?;
        let (alphabet, edges) = numbers.split_at(u32::from_le_bytes(letters) as usize);
        Some(Dictionary { alphabet, edges })
    }

    /// The ends of the words that start where `range` of `text` does and end
    /// in it, the shortest first. O(w × a) for words of at most w characters
    /// over an alphabet of a.
    fn words(self, text: &str, range: Range<usize>) -> impl Iterator<Item = usize> + '_ {
        let start = range.start;
        let mut list = 1;
        let steps = text[range].char_indices().map_while(move |(offset, c)| {
            if list == 0 {
                return None;
            }
            let letter = |&letter: &[u8; 4]| u32::from_le_bytes(letter);
            let symbol = self.alphabet.binary_search_by_key(&(c as u32), letter);
            let symbol = symbol.ok()? as u32;
            let mut edges = self.edges[list..]
                .iter()
                .map(|&edge| u32::from_le_bytes(edge));
            let edge = edges.find(|edge| edge & 0xFF == symbol || edge >> 9 & 1 == 1)?;
            list = (edge >> 10) as usize;
            let end = (edge >> 8 & 1 == 1).then_some(start + offset + c.len_utf8());
            (edge & 0xFF == symbol).then_some(end)
        });
        steps.flatten()
    }
}

/// Adds to the [`flags`](super::segment::flags) of `text` a line break
/// opportunity at every dictionary word boundary inside each run of Thai, Lao,
/// Khmer, or Myanmar text with the marks on it, never at a run's ends, which
/// UAX #14 decides, and never before a mark. O(n × 3) dictionary walks, each
/// O(w × a) for words of at most w characters over an alphabet of a.
pub fn breaks(text: &str, flags: &mut [u8]) {
    let mut chars = text.char_indices().peekable();
    while let Some((start, c)) = chars.next() {
        let properties = props::get(c);
        let dictionary = match properties.line_break {
            LineBreak::SA if flags[start] & MARK == 0 => Dictionary::of(properties.script),
            _ => None,
        };
        let Some(dictionary) = dictionary else {
            continue;
        };
        let mut end = start + c.len_utf8();
        let in_run = |&(at, next): &(usize, char)| {
            let next = props::get(next);
            flags[at] & MARK != 0
                || next.line_break == LineBreak::SA && next.script == properties.script
        };
        while let Some((at, next)) = chars.next_if(in_run) {
            end = at + next.len_utf8();
        }
        break_run(dictionary, text, start..end, flags);
    }
}

/// Breaks one run. O(r × 3 × w × a) for r bytes, words of at most w
/// characters, and an alphabet of a.
fn break_run(dictionary: Dictionary, text: &str, run: Range<usize>, flags: &mut [u8]) {
    let mut position = run.start;
    while position < run.end {
        // The first cluster boundary at or after `offset` that is before no
        // mark, or the run's end.
        let settle = |mut offset: usize| {
            while offset < run.end && flags[offset] & (GRAPHEME | MARK) != GRAPHEME {
                offset += 1;
            }
            offset
        };
        let followed =
            |&end: &usize| end == run.end || dictionary.words(text, end..run.end).next().is_some();
        let mut longest = [None; CANDIDATES];
        for end in dictionary.words(text, position..run.end) {
            longest.rotate_right(1);
            longest[0] = Some(end);
        }
        let mut candidates = longest.iter().flatten().map(|&end| settle(end));
        let word = candidates.clone().find(followed);
        let word = word.or_else(|| candidates.next());
        let next = word.unwrap_or_else(|| {
            // No word starts here: pass clusters until one does.
            let mut next = settle(position + 1);
            while !followed(&next) {
                next = settle(next + 1);
            }
            next
        });
        if next < run.end {
            flags[next] |= BREAK;
        }
        position = next;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(text: &str) -> Vec<&str> {
        let mut flags = crate::unicode::segment::flags(text, false);
        flags.iter_mut().for_each(|flag| *flag &= !BREAK);
        breaks(text, &mut flags);
        let mut pieces = Vec::new();
        let mut start = 0;
        for offset in (0..text.len()).filter(|&at| flags[at] & BREAK != 0) {
            pieces.push(&text[start..offset]);
            start = offset;
        }
        pieces.push(&text[start..]);
        pieces
    }

    fn is_word(script: Script, word: &str) -> bool {
        let dictionary = Dictionary::of(script).unwrap();
        let mut words = dictionary.words(word, 0..word.len());
        words.any(|end| end == word.len())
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
        // A mark on a Latin letter is no part of the run after it.
        assert_eq!(split("ab\u{E31}ไทย"), vec!["ab\u{E31}ไทย"]);
    }
}
