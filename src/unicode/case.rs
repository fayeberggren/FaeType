//! Full case mapping and case folding (Unicode, section 3.13), with the
//! conditional mappings of `SpecialCasing.txt`: Final_Sigma always, and the
//! Lithuanian, Turkish, and Azeri mappings when the text's language is one
//! of them. Each function takes the language as a BCP 47 tag, empty when
//! unknown, of which only the primary language subtag matters.

#[rustfmt::skip]
#[path = "tables/case.rs"]
mod data;

use data::{CASES, Condition, LANGUAGES, Language, Mapping, SPECIAL, TURKIC_FOLDS};

use super::props;
use super::segment;

/// The full lowercase mapping of `text` (Unicode, R2). O(n).
pub fn to_lowercase(text: &str, language: &str) -> String {
    map(text, language, Kind::Lower, None)
}

/// The full uppercase mapping of `text` (Unicode, R1). O(n).
pub fn to_uppercase(text: &str, language: &str) -> String {
    map(text, language, Kind::Upper, None)
}

/// The full titlecase mapping of `text` (Unicode, R3): in each word of UAX
/// #29, the first cased character to titlecase and the rest of the word to
/// lowercase. O(n).
pub fn to_titlecase(text: &str, language: &str) -> String {
    let words: Vec<usize> = segment::words(text).collect();
    map(text, language, Kind::Lower, Some(&words))
}

/// The full case folding of `text` (Unicode, R4), with the Turkic foldings
/// of dotted and dotless I for Turkish and Azeri. O(n).
pub fn fold(text: &str, language: &str) -> String {
    let turkic = matches!(parse(language), Some(Language::Tr | Language::Az));
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        let turkic_fold = TURKIC_FOLDS.iter().find(|&&(from, _)| turkic && from == c);
        match turkic_fold {
            Some(&(_, to)) => out.push(to),
            None => push(&mut out, c, CASES[props::get(c).case as usize].fold),
        }
    }
    out
}

/// Which mapping a pass applies.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Lower,
    Upper,
    Title,
}

/// The `SpecialCasing.txt` language of a BCP 47 tag. O(tag length).
fn parse(tag: &str) -> Option<Language> {
    let primary = tag.split(['-', '_']).next().unwrap_or("");
    LANGUAGES
        .iter()
        .find(|(subtag, _)| subtag.eq_ignore_ascii_case(primary))
        .map(|&(_, language)| language)
}

/// Appends `c` mapped by `mapping`. O(mapping length).
fn push(out: &mut String, c: char, mapping: Mapping) {
    match mapping {
        Mapping::Delta(delta) => {
            out.push(char::from_u32((c as i32 + delta) as u32).expect("a mapping to a character"))
        }
        Mapping::Chars(chars) => out.extend(chars),
    }
}

/// Whether a character passed blocks the dot conditions: Unicode's Table
/// 3-17 lets only characters of combining class other than 0 and 230
/// intervene. O(1).
fn blocks_dot(c: char) -> bool {
    matches!(props::get(c).canonical_combining_class, 0 | 230)
}

/// Whether `condition` holds for the character at `at`, whose context
/// before it is `before`. O(characters scanned after it).
fn holds(condition: Condition, text: &str, at: usize, before: &Before) -> bool {
    let c = text[at..].chars().next().expect("a character at `at`");
    let mut after = text[at + c.len_utf8()..].chars();
    match condition {
        Condition::FinalSigma => {
            // A cased letter and case-ignorables before, and no
            // case-ignorables and a cased letter after.
            let followed = after
                .map(props::get)
                .find(|next| next.cased || !next.case_ignorable)
                .is_some_and(|next| next.cased);
            before.cased && !followed
        }
        Condition::AfterSoftDotted => before
            .dot_base
            .is_some_and(|base| props::get(base).soft_dotted),
        Condition::AfterI => before.dot_base == Some('I'),
        Condition::MoreAbove => after
            .find(|&next| blocks_dot(next))
            .is_some_and(|next| props::get(next).canonical_combining_class == 230),
        Condition::BeforeDot => {
            after.find(|&next| blocks_dot(next) || next == '\u{307}') == Some('\u{307}')
        }
    }
}

/// What the conditions need of the text before a character.
#[derive(Default)]
struct Before {
    /// Whether a cased letter and then only case-ignorables precede.
    cased: bool,
    /// The last character of combining class 0 or 230.
    dot_base: Option<char>,
}

impl Before {
    /// Takes in the character just passed. O(1).
    fn push(&mut self, c: char) {
        let properties = props::get(c);
        self.cased = properties.cased || (properties.case_ignorable && self.cased);
        if blocks_dot(c) {
            self.dot_base = Some(c);
        }
    }
}

/// Maps every character by `kind`; with `words`, the word boundaries,
/// titlecases the first cased character of each word and maps the rest of
/// the word by `kind`. O(n).
fn map(text: &str, tag: &str, kind: Kind, words: Option<&[usize]>) -> String {
    let language = parse(tag);
    let mut out = String::with_capacity(text.len());
    let mut before = Before::default();
    let mut boundaries = words.unwrap_or(&[]).iter().peekable();
    let mut titled = true;
    for (at, c) in text.char_indices() {
        if boundaries.next_if(|&&boundary| boundary == at).is_some() {
            titled = false;
        }
        let properties = props::get(c);
        let kind = match words {
            // Before a word's first cased character, text stays as it is.
            Some(_) if !titled && !properties.cased => {
                out.push(c);
                before.push(c);
                continue;
            }
            Some(_) if !titled => {
                titled = true;
                Kind::Title
            }
            _ => kind,
        };
        let special = SPECIAL.iter().find(|special| {
            special.c == c
                && (special.language.is_none() || special.language == language)
                && special
                    .condition
                    .is_none_or(|condition| holds(condition, text, at, &before) != special.negated)
        });
        match special {
            Some(special) => out.extend(match kind {
                Kind::Lower => special.lower,
                Kind::Upper => special.upper,
                Kind::Title => special.title,
            }),
            None => {
                let case = &CASES[properties.case as usize];
                let mapping = match kind {
                    Kind::Lower => case.lower,
                    Kind::Upper => case.upper,
                    Kind::Title => case.title,
                };
                push(&mut out, c, mapping);
            }
        }
        before.push(c);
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
