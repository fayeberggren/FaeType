//! Full case mapping and case folding (Unicode, section 3.13), with the
//! conditional mappings of `SpecialCasing.txt`: Final_Sigma always, and the
//! Lithuanian, Turkish, and Azeri mappings when the text's language is one
//! of them. Each function takes the language as a BCP 47 tag, empty when
//! unknown, of which only the primary language subtag matters.

#[rustfmt::skip]
#[path = "tables/case.rs"]
mod data;

use data::{CASES, Condition, Mapping, SPECIAL, TURKIC_FOLDS};

use super::{has_language, props, segment};

/// The full lowercase mapping of `text` (Unicode, R2). O(n).
pub fn to_lowercase(text: &str, language: &str) -> String {
    map(text, language, |_, _| Some(Kind::Lower))
}

/// The full uppercase mapping of `text` (Unicode, R1). O(n).
pub fn to_uppercase(text: &str, language: &str) -> String {
    map(text, language, |_, _| Some(Kind::Upper))
}

/// The full titlecase mapping of `text` (Unicode, R3): in each word of UAX
/// #29, the first cased character to titlecase and the rest of the word to
/// lowercase. O(n).
pub fn to_titlecase(text: &str, language: &str) -> String {
    let mut words = segment::words(text).peekable();
    let mut titled = true;
    map(text, language, |at, c| {
        if words.next_if_eq(&at).is_some() {
            titled = false;
        }
        if titled {
            return Some(Kind::Lower);
        }
        // Before its first cased character, a word stays as it is.
        titled = props::get(c).cased;
        titled.then_some(Kind::Title)
    })
}

/// The full case folding of `text` (Unicode, R4), with the Turkic foldings
/// of dotted and dotless I for Turkish and Azeri. O(n).
pub fn fold(text: &str, language: &str) -> String {
    let turkic = has_language(language, &["tr", "az"]);
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        let turkic_fold = TURKIC_FOLDS.iter().find(|&&(from, _)| turkic && from == c);
        match turkic_fold {
            Some(&(_, to)) => out.push(to),
            None => {
                let case = &CASES[usize::from(props::get(c).case)];
                push(&mut out, c, &case[Kind::Fold as usize]);
            }
        }
    }
    out
}

/// A mapping of a case record, by its place there.
#[derive(Clone, Copy)]
enum Kind {
    Lower,
    Upper,
    Title,
    Fold,
}

/// Appends `c` mapped by `mapping`. O(mapping length).
#[inline(always)]
fn push(out: &mut String, c: char, mapping: &Mapping) {
    match *mapping {
        Mapping::Delta(delta) => {
            out.push(char::from_u32((c as i32 + delta) as u32).expect("a mapping to a character"))
        }
        Mapping::Chars(chars) => out.extend(chars),
    }
}

/// The first of `chars` that blocks the dot conditions: Unicode's Table 3-17
/// lets only characters of combining class other than 0 and 230 intervene.
/// O(characters up to it).
fn blocking(mut chars: impl Iterator<Item = char>) -> Option<char> {
    chars.find(|&c| matches!(props::get(c).canonical_combining_class, 0 | 230))
}

/// Whether `chars` start with a cased letter, after any case-ignorable
/// characters. O(characters up to it).
fn cased(chars: impl Iterator<Item = char>) -> bool {
    let first = chars.map(props::get).find(|c| c.cased || !c.case_ignorable);
    first.is_some_and(|c| c.cased)
}

/// Whether `condition` holds for the character at `at`. O(characters read on
/// either side of it): over every character of a text with a condition O(n),
/// as each of them ends what the others read.
fn holds(condition: Condition, text: &str, at: usize) -> bool {
    let before = text[..at].chars().rev();
    let after = text[at..].chars().skip(1);
    match condition {
        Condition::FinalSigma => !cased(after) && cased(before),
        Condition::AfterSoftDotted => blocking(before).is_some_and(|c| props::get(c).soft_dotted),
        Condition::AfterI => blocking(before) == Some('I'),
        Condition::MoreAbove => {
            blocking(after).is_some_and(|c| props::get(c).canonical_combining_class == 230)
        }
        Condition::NotBeforeDot => blocking(after) != Some('\u{307}'),
    }
}

/// Maps each character by what `kind` gives for its offset and itself, or
/// keeps it where that is nothing. O(n) for n characters, plus `kind` for
/// each.
fn map(text: &str, language: &str, mut kind: impl FnMut(usize, char) -> Option<Kind>) -> String {
    let mut out = String::with_capacity(text.len());
    for (at, c) in text.char_indices() {
        let Some(kind) = kind(at, c) else {
            out.push(c);
            continue;
        };
        let special = SPECIAL.iter().find(|special| {
            special.c == c
                && (special.language).is_none_or(|own| has_language(language, &[own]))
                && (special.condition).is_none_or(|condition| holds(condition, text, at))
        });
        let case = special.map_or(props::get(c).case, |special| special.case);
        push(&mut out, c, &CASES[usize::from(case)][kind as usize]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simple_and_full_mappings() {
        assert_eq!(to_lowercase("ÀBC", ""), "àbc");
        assert_eq!(to_uppercase("straße", ""), "STRASSE");
        assert_eq!(to_uppercase("ŉ", ""), "ʼN");
        assert_eq!(to_uppercase("ǆ", ""), "Ǆ");
        assert_eq!(to_titlecase("ǆemal", ""), "ǅemal");
        assert_eq!(to_lowercase("ΑΣ", ""), "ας");
    }

    #[test]
    fn final_sigma_needs_a_cased_letter_before_and_none_after() {
        assert_eq!(to_lowercase("ΟΔΟΣ", ""), "οδος");
        assert_eq!(to_lowercase("ΟΔΟΣ.", ""), "οδος.");
        assert_eq!(to_lowercase("ΣΑ", ""), "σα");
        assert_eq!(to_lowercase("Σ", ""), "σ");
        assert_eq!(to_lowercase("ΑΣ'Α", ""), "ασ'α"); // a case-ignorable between
        assert_eq!(to_lowercase("Α'Σ", ""), "α'ς");
    }

    #[test]
    fn turkic_dotted_and_dotless_i() {
        assert_eq!(to_uppercase("i", "tr"), "İ");
        assert_eq!(to_uppercase("i", "az-Latn"), "İ");
        assert_eq!(to_uppercase("i", "en"), "I");
        assert_eq!(to_lowercase("I", "tr"), "ı");
        assert_eq!(to_lowercase("İ", "tr"), "i");
        assert_eq!(to_lowercase("I\u{307}", "tr"), "i"); // After_I removes the dot
        assert_eq!(to_lowercase("I\u{316}\u{307}", "TR"), "i\u{316}");
        assert_eq!(to_lowercase("İ", ""), "i\u{307}");
        assert_eq!(to_titlecase("istanbul", "tr"), "İstanbul");
        assert_eq!(fold("I", "tr"), "ı");
        assert_eq!(fold("İ", "tr"), "i");
        assert_eq!(fold("I", ""), "i");
        assert_eq!(fold("İ", ""), "i\u{307}");
    }

    #[test]
    fn lithuanian_dots() {
        assert_eq!(to_lowercase("I\u{301}", "lt"), "i\u{307}\u{301}"); // More_Above
        assert_eq!(to_lowercase("I", "lt"), "i");
        assert_eq!(to_lowercase("Ì", "lt"), "i\u{307}\u{300}");
        assert_eq!(to_uppercase("i\u{307}", "lt"), "I"); // After_Soft_Dotted
        assert_eq!(to_uppercase("i\u{316}\u{307}", "lt"), "I\u{316}");
        assert_eq!(to_uppercase("a\u{307}", "lt"), "A\u{307}");
        assert_eq!(to_uppercase("i\u{307}", ""), "I\u{307}");
    }

    #[test]
    fn titlecase_follows_word_boundaries() {
        assert_eq!(to_titlecase("hello wORLD", ""), "Hello World");
        assert_eq!(to_titlecase("'tis o'clock", ""), "'Tis O'clock");
        assert_eq!(to_titlecase("ﬂour", ""), "Flour");
        assert_eq!(to_titlecase("", ""), "");
    }

    #[test]
    fn folding_is_full() {
        assert_eq!(fold("Straße", ""), "strasse");
        assert_eq!(fold("ΜΆΪΟΣ", ""), "μάϊοσ");
        assert_eq!(fold("ᾼ", ""), "αι");
    }
}
