//! Word boundaries (UAX #29, section 4.1.1).
//!
//! Rule WB4 attaches Extend, Format, and ZWJ characters to the character
//! before them, except after the start of text and after line breaks, so
//! the rules run over units: a character with the ignorables that follow
//! it. Boundaries fall only between units.

use crate::unicode::props::{self, WordBreak};

/// The boundaries of `text`'s words. O(1); iterating is O(n) for n bytes.
pub fn words(text: &str) -> Words<'_> {
    let first = unit(text, 0);
    let second = first.and_then(|first| unit(text, first.end));
    let third = second.and_then(|second| unit(text, second.end));
    Words {
        text,
        before_previous: None,
        previous: first,
        current: second,
        next: third,
        regional_indicators: match first {
            Some(first) if first.class == WordBreak::RegionalIndicator => 1,
            _ => 0,
        },
        started: false,
    }
}

/// A character and the Extend, Format, and ZWJ characters WB4 attaches to it.
#[derive(Clone, Copy)]
struct Unit {
    start: usize,
    end: usize,
    /// The first character's class, which WB4 gives the whole unit.
    class: WordBreak,
    /// Whether the first character is Extended_Pictographic, for WB3c.
    pictographic: bool,
    /// The last character's class, for WB3c and WB3d, which precede WB4.
    last: WordBreak,
}

/// Whether WB4 attaches a character of this class to the one before it.
fn ignorable(class: WordBreak) -> bool {
    matches!(
        class,
        WordBreak::Extend | WordBreak::Format | WordBreak::ZWJ
    )
}

/// The unit that starts at `start`, if any. O(unit length).
fn unit(text: &str, start: usize) -> Option<Unit> {
    let mut chars = text[start..].char_indices();
    let (_, first) = chars.next()?;
    let properties = props::get(first);
    let class = properties.word_break;
    let mut unit = Unit {
        start,
        end: start + first.len_utf8(),
        class,
        pictographic: properties.extended_pictographic,
        last: class,
    };
    if matches!(class, WordBreak::CR | WordBreak::LF | WordBreak::Newline) {
        return Some(unit);
    }
    for (offset, c) in chars {
        let class = props::get(c).word_break;
        if !ignorable(class) {
            break;
        }
        unit.end = start + offset + c.len_utf8();
        unit.last = class;
    }
    Some(unit)
}

/// An iterator over word boundaries.
pub struct Words<'a> {
    text: &'a str,
    before_previous: Option<Unit>,
    previous: Option<Unit>,
    current: Option<Unit>,
    next: Option<Unit>,
    /// Regional indicator units that end the text before `current`.
    regional_indicators: usize,
    started: bool,
}

/// AHLetter: ALetter or Hebrew_Letter.
fn letter(class: WordBreak) -> bool {
    matches!(class, WordBreak::ALetter | WordBreak::HebrewLetter)
}

/// MidNumLetQ: MidNumLet or Single_Quote.
fn mid_num_let(class: WordBreak) -> bool {
    matches!(class, WordBreak::MidNumLet | WordBreak::SingleQuote)
}

/// The class of an optional unit, `Other` at either end of the text.
fn class(unit: Option<Unit>) -> WordBreak {
    unit.map_or(WordBreak::Other, |unit| unit.class)
}

/// Whether there is a boundary between `previous` and `current`, given the
/// units around them and the regional indicators ending at `previous`. O(1).
fn is_boundary(
    before: WordBreak,
    previous: Unit,
    current: Unit,
    after: WordBreak,
    regional_indicators: usize,
) -> bool {
    use WordBreak::*;
    let (p, c) = (previous.class, current.class);
    match (p, c) {
        (CR, LF) => return false,                                       // WB3
        (Newline | CR | LF, _) | (_, Newline | CR | LF) => return true, // WB3a, WB3b
        _ => {}
    }
    if previous.last == ZWJ && current.pictographic {
        return false; // WB3c
    }
    if previous.last == WSegSpace && c == WSegSpace {
        return false; // WB3d
    }
    let no_break = (letter(p) && letter(c)) // WB5
        || (letter(p) && (c == MidLetter || mid_num_let(c)) && letter(after)) // WB6
        || (letter(before) && (p == MidLetter || mid_num_let(p)) && letter(c)) // WB7
        || (p == HebrewLetter && c == SingleQuote) // WB7a
        || (p == HebrewLetter && c == DoubleQuote && after == HebrewLetter) // WB7b
        || (before == HebrewLetter && p == DoubleQuote && c == HebrewLetter) // WB7c
        || (p == Numeric && c == Numeric) // WB8
        || (letter(p) && c == Numeric) // WB9
        || (p == Numeric && letter(c)) // WB10
        || (before == Numeric && (p == MidNum || mid_num_let(p)) && c == Numeric) // WB11
        || (p == Numeric && (c == MidNum || mid_num_let(c)) && after == Numeric) // WB12
        || (p == Katakana && c == Katakana) // WB13
        || ((letter(p) || matches!(p, Numeric | Katakana | ExtendNumLet)) && c == ExtendNumLet) // WB13a
        || (p == ExtendNumLet && (letter(c) || matches!(c, Numeric | Katakana))) // WB13b
        || (p == RegionalIndicator && c == RegionalIndicator && regional_indicators % 2 == 1); // WB15, WB16
    !no_break // WB999
}

impl Iterator for Words<'_> {
    type Item = usize;

    /// O(length of the units passed).
    fn next(&mut self) -> Option<usize> {
        if !self.started {
            self.started = true;
            return (!self.text.is_empty()).then_some(0);
        }
        loop {
            let Some(current) = self.current else {
                let end = self.previous.take()?.end;
                return Some(end);
            };
            let previous = self.previous.expect("a unit before the current one");
            let boundary = is_boundary(
                class(self.before_previous),
                previous,
                current,
                class(self.next),
                self.regional_indicators,
            );
            self.regional_indicators = match current.class {
                WordBreak::RegionalIndicator => self.regional_indicators + 1,
                _ => 0,
            };
            self.before_previous = self.previous;
            self.previous = self.current;
            self.current = self.next;
            self.next = self.next.and_then(|next| unit(self.text, next.end));
            if boundary {
                return Some(current.start);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(text: &str) -> Vec<&str> {
        let bounds: Vec<usize> = words(text).collect();
        bounds
            .windows(2)
            .map(|pair| &text[pair[0]..pair[1]])
            .collect()
    }

    #[test]
    fn letters_digits_and_spaces() {
        assert_eq!(
            split("The quick  fox"),
            vec!["The", " ", "quick", "  ", "fox"]
        ); // WB3d, WB5
        assert_eq!(split("a1 2b"), vec!["a1", " ", "2b"]); // WB9, WB10
        assert_eq!(split(""), Vec::<&str>::new());
    }

    #[test]
    fn punctuation_inside_words_and_numbers() {
        assert_eq!(split("can't e.g."), vec!["can't", " ", "e.g", "."]); // WB6, WB7
        assert_eq!(split("3,456.78"), vec!["3,456.78"]); // WB11, WB12
        assert_eq!(split("a.."), vec!["a", ".", "."]);
        assert_eq!(split("foo_bar"), vec!["foo_bar"]); // WB13a, WB13b
    }

    #[test]
    fn hebrew_quotes() {
        assert_eq!(split("\u{5D0}'"), vec!["\u{5D0}'"]); // WB7a
        assert_eq!(split("\u{5D0}\"\u{5D1}"), vec!["\u{5D0}\"\u{5D1}"]); // WB7b, WB7c
        assert_eq!(split("a\"b"), vec!["a", "\"", "b"]);
    }

    #[test]
    fn ignorables_attach_to_the_unit_before() {
        assert_eq!(split("a\u{301}b"), vec!["a\u{301}b"]); // WB4
        assert_eq!(split("a\u{AD}.\u{AD}b"), vec!["a\u{AD}.\u{AD}b"]); // WB4 with WB6, WB7
        assert_eq!(split("\u{301}a"), vec!["\u{301}", "a"]); // not after sot
        assert_eq!(split("\n\u{301}a"), vec!["\n", "\u{301}", "a"]); // nor after a newline
        assert_eq!(split("\r\n"), vec!["\r\n"]); // WB3
    }

    #[test]
    fn katakana_emoji_and_flags() {
        assert_eq!(split("\u{30A2}\u{30A4}"), vec!["\u{30A2}\u{30A4}"]); // WB13
        assert_eq!(split("a\u{200D}\u{1F6D1}"), vec!["a\u{200D}\u{1F6D1}"]); // WB3c
        assert_eq!(
            split("\u{1F1E6}\u{1F1E7}\u{1F1E8}"),
            vec!["\u{1F1E6}\u{1F1E7}", "\u{1F1E8}"]
        ); // WB15, WB16
    }
}
