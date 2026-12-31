//! Full case mapping and case folding (Unicode, section 3.13), with the
//! conditional mappings of `SpecialCasing.txt`: Final_Sigma always, and the
//! Lithuanian, Turkish, and Azeri mappings when the text's language is one
//! of them. Each function takes the language as a BCP 47 tag, empty when
//! unknown, of which only the primary language subtag matters.
//!
//! ASCII is mapped with the copy of the text, and of the rest only the
//! characters that a mapping changes are looked at (`scan`).

use std::borrow::Cow;
use std::iter;

#[rustfmt::skip]
#[path = "tables/case.rs"]
mod data;

use data::{CONDITIONAL, Condition, MAPPINGS, SEQUENCES, SPECIAL, TURKIC_FOLDS};

use super::props::{self, Place};
use super::scan::{Edit, Found, Places, Scan, is_letter};
use super::{has_language, segment};

/// The full lowercase mapping of `text` (Unicode, R2), the text itself where no
/// character changes. O(n).
pub fn to_lowercase<'a>(text: &'a str, language: &str) -> Cow<'a, str> {
    map(text, language, Kind::Lower, &mut iter::empty())
}

/// The full uppercase mapping of `text` (Unicode, R1), the text itself where no
/// character changes. O(n).
pub fn to_uppercase<'a>(text: &'a str, language: &str) -> Cow<'a, str> {
    map(text, language, Kind::Upper, &mut iter::empty())
}

/// The full titlecase mapping of `text` (Unicode Section 3.13, R3): in each
/// default UAX #29 word, the first cased character to titlecase and the rest of
/// the word to lowercase, the text itself where no character is cased. Uses
/// default UAX #29 word boundaries (skipping complex-script ML segmentation,
/// which can split differently around `U+3005`). O(n).
pub fn to_titlecase<'a>(text: &'a str, language: &str) -> Cow<'a, str> {
    let mut next = 0;
    let mut titles = segment::raw_words(text).filter_map(|end| {
        // A character before the first cased one has no lowercase mapping.
        while next < end {
            let at = next;
            let place;
            (place, next) = Place::read(text.as_bytes(), at)?;
            if place.properties().cased {
                next = end;
                return Some(at);
            }
        }
        None
    });
    map(text, language, Kind::Lower, &mut titles)
}

/// The full case folding of `text` (Unicode, R4), with the Turkic foldings
/// of dotted and dotless I for Turkish and Azeri, the text itself where no
/// character changes. O(n).
pub fn fold<'a>(text: &'a str, language: &str) -> Cow<'a, str> {
    map(text, language, Kind::Fold, &mut iter::empty())
}

/// A mapping, by its place in [`MAPPINGS`].
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Lower,
    Upper,
    Fold,
    Title,
}

impl Kind {
    /// The first of the 26 letters of ASCII that change.
    fn letters(self) -> u8 {
        if self == Kind::Upper { b'a' } else { b'A' }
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

/// What `kind` makes of the character `c` at the byte `at` of `text`, which has the
/// `value` in [`data::set`], in a language as [`own`] gives it: one of the
/// [`MAPPINGS`]. O(1) but for [`holds`].
#[inline]
fn mapping(text: &str, language: &str, kind: Kind, at: usize, c: u32, value: u16) -> i32 {
    // Letters of ASCII have mappings with a condition only in the languages of [`own`].
    if value & CONDITIONAL != 0 && (c >= 0x80 || !language.is_empty()) {
        return conditional(text, language, kind, at, c, value & !CONDITIONAL);
    }
    MAPPINGS[kind as usize][usize::from(value & !CONDITIONAL)]
}

/// [`mapping`] of a character that [`SPECIAL`] or [`TURKIC_FOLDS`] has, whose
/// record otherwise is `record`. O(1) but for [`holds`].
#[inline(never)]
fn conditional(text: &str, language: &str, kind: Kind, at: usize, c: u32, record: u16) -> i32 {
    if kind == Kind::Fold {
        let mut folds = TURKIC_FOLDS.iter();
        if matches!(language, "tr" | "az")
            && let Some(&(_, to)) = folds.find(|(from, _)| u32::from(*from) == c)
        {
            return (to as i32 - c as i32) << 1;
        }
        return MAPPINGS[kind as usize][usize::from(record)];
    }
    let special = SPECIAL.iter().find(|special| {
        u32::from(special.c) == c
            && (special.language).is_none_or(|own| own == language)
            && (special.condition).is_none_or(|condition| holds(condition, text, at))
    });
    let record = special.map_or(record, |special| special.case);
    MAPPINGS[kind as usize][usize::from(record)]
}

/// What `kind` makes of the character of two bytes that `bytes` start with, if
/// that is always another of two bytes. O(1).
#[inline(always)]
fn pair(bytes: &[u8], kind: Kind) -> Option<[u8; 2]> {
    let &[first @ 0xC2..0xE0, second] = bytes.first_chunk()? else {
        return None;
    };
    let c = u32::from(first & 31) << 6 | u32::from(second & 63);
    let value = data::set(kind as usize).value(char::from_u32(c)?);
    // A conditional one is past them.
    let to = *MAPPINGS[kind as usize].get(usize::from(value))?;
    let c = c as i32 + (to >> 1);
    let alike = to & 1 == 0 && to != 0 && (0x80..0x800).contains(&c);
    alike.then_some([0xC0 | (c >> 6) as u8, 0x80 | (c & 63) as u8])
}

/// Has `edit` change the character `c` of its text from the byte `at` to `end`, `to` being
/// its [`mapping`], and the ASCII `letters` before it. O(bytes since the last change).
#[inline(always)]
fn change(edit: &mut Edit, letters: u8, [at, end]: [usize; 2], c: u32, to: i32) {
    edit.copy_cased(at, letters);
    edit.pass(end);
    if to & 1 == 0 {
        edit.push(char::from_u32((c as i32 + (to >> 1)) as u32).expect("a mapping to one"));
    } else {
        let start = (to >> 6) as usize;
        edit.put(SEQUENCES, [start, start + (to >> 1 & 31) as usize]);
    }
}

/// Has `edit` change the letters of two bytes of its `text` that become others of two,
/// from the byte `at` to the first other character, and returns where it ends: in most
/// alphabets they follow one another, with single spaces or signs between the words.
/// Kept apart: within [`map`] it costs Cyrillic text to uppercase 8 % more
/// instructions. O(bytes).
#[inline(never)]
fn change_pairs(edit: &mut Edit, text: &[u8], mut at: usize, kind: Kind) -> usize {
    loop {
        let rest = &text[at..];
        if let Some(to) = pair(rest, kind) {
            at += 2;
            edit.pass(at);
            edit.push_bytes(to);
        } else if let &[sign @ ..0x40, 0xC2..=0xFF, ..] = rest {
            at += 1;
            edit.pass(at);
            edit.push_bytes([sign]);
        } else {
            return at;
        }
    }
}

/// The primary subtag of `language` if it has mappings of its own, else none.
/// O(1).
fn own(language: &str) -> &'static str {
    let mut own = ["tr", "az", "lt"].into_iter();
    let own = own.find(|own| has_language(language, &[own]));
    own.unwrap_or("")
}

/// Maps each character of `text` by `kind`, but those that start at the bytes `titles`, in
/// order, to titlecase. O(n), plus `titles`.
fn map<'a>(
    text: &'a str,
    language: &str,
    kind: Kind,
    titles: &mut dyn Iterator<Item = usize>,
) -> Cow<'a, str> {
    let (language, mut title) = (own(language), titles.next());
    let (letters, bytes, set) = (kind.letters(), text.as_bytes(), kind as usize);
    let mut places = Places::new(text, &data::PAIRS[set]);
    if places.is_empty() && title.is_none() && language.is_empty() {
        return map_ascii(text, kind);
    }
    // The next character from a byte on that may become another than `kind` makes of it,
    // and its kind: a title, or an I or J of ASCII, which the languages have mappings for.
    let mut next = |at: usize| {
        let end = title.unwrap_or(text.len());
        let is_own = |&byte: &u8| byte.wrapping_sub(letters + 8) < 2;
        if !language.is_empty()
            && let Some(own) = bytes[at..end].iter().position(is_own)
        {
            return (at + own, kind);
        }
        title = titles.next();
        (end, Kind::Title)
    };
    let mut scan = Scan::new(places, data::set(set));
    // A language's own mappings may lengthen a text a little.
    let spare = usize::from(!language.is_empty()) * (text.len() / 8 + 4);
    let mut edit = Edit::new(text, spare);
    let (mut at, mut mark) = (0, next(0));
    loop {
        let found = scan.follow(at);
        let start = found.as_ref().map_or(text.len(), |found| found.start);
        while mark.0 <= start
            && let Some(c) = text[mark.0..].chars().next()
        {
            let (from, kind) = mark;
            at = from + c.len_utf8();
            let to = mapping(text, language, kind, from, c.into(), data::set(0).value(c));
            if to != 0 || c.is_ascii() {
                change(&mut edit, letters, [from, at], c.into(), to);
            }
            mark = next(at);
        }
        if at > start {
            continue;
        }
        let Some(Found { c, end, value, .. }) = found else {
            break;
        };
        at = end;
        let to = mapping(text, language, kind, start, c, value);
        if to != 0 {
            change(&mut edit, letters, [start, at], c, to);
            let rest = &bytes[..mark.0];
            if rest.get(at).is_some_and(|&byte| byte >= 0xC2) {
                at = change_pairs(&mut edit, rest, at, kind);
            }
        }
    }
    if !edit.changed() {
        return map_ascii(text, kind);
    }
    edit.copy_cased(text.len(), letters);
    edit.finish()
}

/// Maps the ASCII of `text` by `kind`. O(n).
fn map_ascii(text: &str, kind: Kind) -> Cow<'_, str> {
    let changes = |&byte: &u8| is_letter(byte, kind.letters());
    let (steps, rest) = text.as_bytes().as_chunks::<16>();
    // Whole steps, whose every byte is looked at.
    let step = |step: &[u8; 16]| step.iter().fold(false, |any, byte| any | changes(byte));
    if !steps.iter().any(step) && !rest.iter().any(changes) {
        return Cow::Borrowed(text);
    }
    Cow::Owned(match kind {
        Kind::Upper => text.to_ascii_uppercase(),
        _ => text.to_ascii_lowercase(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `text` mapped as the rules state it: each character on its own, in
    /// titlecase the first cased one of each word to titlecase.
    fn model(text: &str, language: &str, kind: Kind) -> String {
        let words: Vec<usize> = segment::raw_words(text).collect();
        let mut out = String::new();
        let mut titled = true;
        for (at, c) in text.char_indices() {
            titled &= !words.contains(&at);
            let kind = match kind {
                Kind::Title if titled => Kind::Lower,
                Kind::Title if !props::get(c).cased => {
                    out.push(c);
                    continue;
                }
                kind => kind,
            };
            titled |= kind == Kind::Title;
            let to = mapping(
                text,
                own(language),
                kind,
                at,
                c.into(),
                data::set(0).value(c),
            );
            if to & 1 == 0 {
                out.extend(char::from_u32((c as i32 + (to >> 1)) as u32));
            } else {
                out.push_str(&SEQUENCES[(to >> 6) as usize..][..(to >> 1 & 31) as usize]);
            }
        }
        out
    }

    fn check(text: &str) {
        for language in ["", "tr", "lt"] {
            let found = [to_lowercase, to_uppercase, fold, to_titlecase].map(|f| f(text, language));
            for (kind, found) in [Kind::Lower, Kind::Upper, Kind::Fold, Kind::Title]
                .into_iter()
                .zip(found)
            {
                let model = model(text, language, kind);
                assert_eq!(found, model, "{text:?} in {language:?}");
                let changed = matches!(found, Cow::Owned(_));
                assert!(
                    changed == (model != text) || kind == Kind::Title,
                    "{text:?}"
                );
            }
        }
    }

    #[test]
    fn each_mapping_is_what_the_rules_give() {
        let (mut own, mut conditional) = (Vec::new(), Vec::new());
        for c in (0..=0x10_FFFF).filter_map(char::from_u32) {
            let value = data::set(0).value(c);
            if value != 0 {
                check(&format!("{c}"));
                check(&format!("aΑ{c}\u{316}{c} z"));
                own.push(c);
            }
            if value & CONDITIONAL != 0 {
                conditional.push(c);
            }
        }
        // U+100041 has the low bits of A.
        let plain = "aiIjJzZ .'0é中\u{300}\u{307}\u{316}ß\u{100041}";
        let plain: Vec<char> = plain.chars().collect();
        let mut state = 1u64;
        let mut random = |n: usize| {
            state = state.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(1);
            (state >> 33) as usize % n
        };
        for _ in 0..20_000 {
            let text: String = (0..1 + random(9))
                .map(|_| {
                    let of = [&own, &conditional, &plain, &plain][random(4)];
                    let c = of[random(of.len())];
                    // Now and then a stretch of one character.
                    let stretch = random(24).checked_sub(20).map_or(0, |of| 40 * of);
                    c.to_string().repeat(1 + stretch)
                })
                .collect();
            check(&text);
        }
    }

    /// Also where one run is almost the whole text and its first character grows.
    #[test]
    fn a_mapping_has_room_for_little_more_than_itself() {
        for (first, rest) in [("\u{587}", " \u{561}\u{575}\u{56C}"), ("\u{390}", " plain")] {
            let text = first.to_owned() + &rest.repeat(10_000);
            let upper = to_uppercase(&text, "").into_owned();
            let (room, length) = (upper.capacity(), upper.len());
            assert!(room <= length + length / 8, "{room} for {length}");
        }
    }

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
        // Letters of two bytes that follow one another change together, but no title.
        assert_eq!(to_titlecase("ΓΕΙΑ ΣΟΥ ΚΟΣΜΕ", ""), "Γεια Σου Κοσμε");
        assert_eq!(
            to_titlecase("東京都hello wORLD ภาษาไทย", ""),
            "東京都Hello World ภาษาไทย"
        );
        assert_eq!(to_titlecase("", ""), "");
    }

    #[test]
    fn no_complex_script_word_character_is_cased() {
        let mut buf = [0u8; 4];
        for c in '\0'..=char::MAX {
            let s = c.encode_utf8(&mut buf);
            if crate::unicode::complex::is_complex_word_char(c) {
                assert!(
                    !props::get(c).cased,
                    "complex-script word char U+{:04X} ({s:?}) is Cased=Yes",
                    c as u32
                );
            }
        }
    }

    #[test]
    fn folding_is_full() {
        assert_eq!(fold("Straße", ""), "strasse");
        assert_eq!(fold("ΜΆΪΟΣ", ""), "μάϊοσ");
        assert_eq!(fold("ᾼ", ""), "αι");
    }
}
