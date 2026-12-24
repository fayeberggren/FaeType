//! Hangul (`run.md`, Hangul): the letters of a syllable become the one
//! character that the font has, or the character its letters, and a tone mark
//! goes before them.

use crate::shape::letter::{is_mark, is_selector};
use crate::shape::position::advance;
use crate::shape::read::CIRCLE;
use crate::shape::recipe::{ask, plain};
use crate::shape::{Job, Joiners, Part, Reach, Recipe, Record, Rewrite, Shaper, Stage};
use crate::unicode::normalize::{compose, decompose_once};

pub(in crate::shape) static HANGUL: Part = Part {
    stages: &[Stage {
        asks: &[
            ask(&FEATURES, Reach::Picked, Joiners::SteppedOver),
            ask(&[b"calt"], Reach::AllBut, Joiners::SteppedOver),
        ],
        then: None,
    }],
    goes_on: |character| matches!(role(character), Some(VOWEL | TRAILING)),
    rewrite: Some(Rewrite {
        takes: |character| role(character).is_some() || is_tone(character),
        letter: rewrite,
    }),
    ..plain(Shaper::Hangul)
};

/// The roles of a syllable's letters, and the feature of the letter in each.
const LEADING: usize = 0;
const VOWEL: usize = 1;
const TRAILING: usize = 2;
static FEATURES: [&[u8; 4]; 3] = [b"ljmo", b"vjmo", b"tjmo"];

/// The role of a letter in a syllable, `None` for what is no such letter.
fn role(character: char) -> Option<usize> {
    match character {
        // What Hangul text mostly is.
        '\u{1200}'..='\u{A95F}' | '\u{AC00}'..='\u{D7A3}' => None,
        '\u{1100}'..='\u{115F}' | '\u{A960}'..='\u{A97C}' => Some(LEADING),
        '\u{1160}'..='\u{11A7}' | '\u{D7B0}'..='\u{D7C6}' => Some(VOWEL),
        '\u{11A8}'..='\u{11FF}' | '\u{D7CB}'..='\u{D7FB}' => Some(TRAILING),
        _ => None,
    }
}

fn is_tone(character: char) -> bool {
    matches!(character, '\u{302E}' | '\u{302F}')
}

fn is_syllable(character: char) -> bool {
    matches!(character, '\u{AC00}'..='\u{D7A3}')
}

/// How many of a letter's first three characters the table of `run.md` takes
/// in, and what stands for them: one character, or the letters of a syllable.
/// `has` says which the font has.
fn begin(has: impl Fn(char) -> bool, letter: &[Record]) -> (usize, [Option<char>; 3]) {
    let first = letter[0].character;
    let at = |number: usize, wanted: usize| {
        let character = letter.get(number).map(|record| record.character);
        character.filter(|&character| role(character) == Some(wanted))
    };
    let one = |character| [Some(character), None, None];
    let drawn = |parts: &[Option<char>; 3]| parts.iter().flatten().all(|&part| has(part));
    if is_tone(first) {
        return (0, [None; 3]);
    }
    if role(first) == Some(LEADING)
        && let Some(vowel) = at(1, VOWEL)
    {
        let (open, last) = (compose(first, vowel), at(2, TRAILING));
        let whole = last.map_or(open, |last| compose(open?, last));
        let parts = whole.map(one).filter(drawn);
        let letters = [Some(first), Some(vowel), last];
        return (2 + usize::from(last.is_some()), parts.unwrap_or(letters));
    }
    if !is_syllable(first) {
        return (1, one(first));
    }
    let (open, end) = decompose_once(first).unwrap_or((first, None));
    let letters = match decompose_once(open) {
        Some((leading, vowel)) => [Some(leading), vowel, end],
        None => [Some(open), end, None],
    };
    if letters[TRAILING].is_none()
        && let Some(last) = at(1, TRAILING)
    {
        if let Some(whole) = compose(first, last).map(one).filter(drawn) {
            return (2, whole);
        }
        if has(first) && drawn(&letters) {
            return (2, [letters[LEADING], letters[VOWEL], Some(last)]);
        }
    }
    // The last way is that of the general rules, but here its end is a letter.
    let ways = [one(first), letters, [Some(open), end, None]];
    let ways = &ways[..if selects(letter) { 2 } else { 3 }];
    let way = ways.iter().find(|&way| drawn(way));
    (1, *way.unwrap_or(&ways[0]))
}

/// Whether a variation selector is among the marks of a letter's first
/// character. O(marks).
fn selects(letter: &[Record]) -> bool {
    let behind = letter[1..].iter().map(|record| record.character);
    let mut marks = behind.take_while(|&mark| is_mark(mark));
    marks.any(is_selector)
}

/// Puts the syllable that a letter begins with in the form that the font has,
/// and each tone mark in its place. No character that goes on from another
/// begins a syllable. O(characters × log of the font's ranges).
fn rewrite(job: &mut Job, letter: &mut Vec<Record>) {
    let (instance, recipe, count) = (job.instance, job.recipe, letter.len());
    let glyph = |character| instance.face().cmap_glyph(character);
    let has = |character| glyph(character).is_some();
    let mut is_narrow = |tone| {
        let width = |glyph| advance(&instance.advances(), glyph, job.work, job.scratch);
        glyph(tone).map(width) == Some(0)
    };
    let first = letter[0].character;
    let (mut read, parts) = begin(has, letter);
    let spelled = parts[1].and_then(role) == Some(VOWEL);
    let next = letter.get(read).map_or('\0', |record| record.character);
    // Of all syllables only one without a trailing letter composes with one.
    let is_open = compose(first, '\u{11A8}').is_some();
    let outside = read == 1 && is_open && role(next) == Some(TRAILING);
    if outside && !(spelled && compose(first, next).is_none()) {
        job.row.forbid(letter[0].cluster, letter[1].cluster);
    }

    let whole = |one| is_syllable(one) && has(one);
    let takes_tone =
        spelled || first == CIRCLE || parts[1].is_none() && parts[0].is_some_and(whole);
    let owned = is_tone(next) && takes_tone;
    let leads = owned && !is_narrow(next);
    read += usize::from(leads);
    // What the syllable takes in becomes one cluster, with all that shares it.
    let lowest = letter[0].cluster;
    let last = letter[read.max(1) - 1].cluster;
    for (at, record) in letter.iter_mut().enumerate() {
        if at < read || record.cluster == last {
            record.cluster = record.cluster.min(lowest);
        }
    }

    // The new letter stands behind the old one until that leaves.
    if leads {
        letter.push(letter[read - 1]);
    }
    for character in parts.into_iter().flatten() {
        let record = Record {
            character,
            ..letter[0]
        };
        letter.push(switched(recipe, record, spelled));
    }
    for at in read..count {
        let record = letter[at];
        if !is_tone(record.character) || owned && !leads && at == read || !has(CIRCLE) {
            letter.push(switched(recipe, record, false));
        } else {
            let circle = Record {
                character: CIRCLE,
                hidden: 0,
                ..record
            };
            letter.extend(match is_narrow(record.character) {
                true => [circle, record],
                false => [record, circle],
            });
        }
    }
    letter.drain(..count);
}

/// `record` with the switches that a letter has within a syllable or outside.
/// O(log settings).
fn switched(recipe: &Recipe, mut record: Record, within: bool) -> Record {
    let switch = |tag| recipe.setting(tag).map_or(0, |setting| setting.switch);
    if let Some(role) = role(record.character) {
        record.switches &= !switch(b"calt");
        record.switches |= if within { switch(FEATURES[role]) } else { 0 };
    }
    record
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::Setting;
    use crate::shape::read::tests::{Reading, text};
    use crate::tables::Tag;

    const CALT: u32 = 1;
    /// The switches of the letters' features.
    const SHOWN: [(u32, &str); 3] = [(2, "l"), (4, "t"), (8, "v")];

    /// A run in a font of the characters `glyphs`, and of the four features. Its
    /// U+302F has no advance.
    fn font(glyphs: &str) -> Reading {
        let mut reading = Reading::new(Shaper::Hangul, glyphs);
        reading.recipe.part = &HANGUL;
        let settings = [b"calt", b"ljmo", b"tjmo", b"vjmo"].into_iter().zip(0..);
        reading.recipe.settings = settings
            .map(|(tag, bit)| Setting {
                tag: Tag(*tag),
                value: 1,
                switch: 1 << bit,
                entries: 0..1,
            })
            .collect();
        reading.recipe.start = CALT;
        reading
    }

    /// Checks lines of a text and its row: each character, or 0 for glyph 0,
    /// `l`, `v` or `t` for the feature of its role, `!` where a break before it
    /// is unsafe, and the number of the character that its cluster begins at.
    /// `calt` is off for the letters, and for nothing else.
    #[track_caller]
    fn check(reading: &Reading, lines: &str) {
        for line in lines.lines().filter(|line| !line.trim().is_empty()) {
            let (codes, row) = line.split_once(':').expect("a text and a row");
            let text = text(codes);
            let mut flags = Vec::new();
            reading.job(&text, |job| flags = job.row.flags());
            let shown = reading
                .row(&text)
                .into_iter()
                .zip(flags)
                .map(|(record, flag)| {
                    let is_letter = role(record.character).is_some();
                    assert_eq!(record.switches & CALT == 0, is_letter, "of {codes}");
                    let on = |shown: &&(u32, &str)| record.switches & shown.0 != 0;
                    let feature: String = SHOWN.iter().filter(on).map(|shown| shown.1).collect();
                    let code = [u32::from(record.character), 0][usize::from(record.glyph == 0)];
                    let flag = ["", "!"][usize::from(flag)];
                    let cluster = text[..record.cluster as usize].chars().count();
                    format!("{code:X}{feature}{flag}={cluster}")
                });
            let shown: Vec<String> = shown.collect();
            assert_eq!(shown.join(" "), row.trim(), "of {}", codes.trim());
        }
    }

    /// Glyphs for syllables and for their letters, old ones too.
    const WHOLE: &str = "1100 1113 1161 1176 11A8 11C3 AC00 AC01 302E 302F 25CC 301 61 200D";

    #[test]
    fn a_syllable_is_one_character_or_its_letters_with_their_features() {
        let whole = "1100 1161: AC00=0
             1100 1161 11A8: AC01=0
             1113 1161: 1113l=0 1161v=0
             1100 1176 11A8: 1100l=0 1176v=0 11A8t=0
             1100 1161 11C3: 1100l=0 1161v=0 11C3t=0
             AC00 11A8: AC01=0
             AC00 11C3: 1100l=0 1161v=0 11C3t=0
             AC01 11A8: AC01=0 11A8=1
             1100 1161 200D 200D 61: AC00=0 200D=0 200D=0 61=4";
        check(&font(WHOLE), whole);
        let letters = "1100 1161: 1100l=0 1161v=0
             AC00: 1100l=0 1161v=0
             AC01: 1100l=0 1161v=0 11A8t=0
             AC01 11A8: 1100l=0 1161v=0 11A8t=0 11A8=1
             AC02: 0=0";
        check(&font("1100 1161 11A8"), letters);
        // A trailing letter is one of its syllable even without a glyph.
        check(&font("1100 1161 AC00"), "AC00 11C3: 1100l=0 1161v=0 0t=0");
        // The general rules split it, but not with a variation selector.
        let open = "AC01: AC00=0 11A8=0
             AC01 FE00: 0=0 FE00=0";
        check(&font("AC00 11A8 FE00"), open);
    }

    #[test]
    fn a_letter_outside_a_syllable_has_no_feature() {
        let alone = "1100: 1100=0
             1100 1100 1161: 1100=0 AC00=1
             1161 11A8: 1161=0 11A8=1
             61 1161: 61=0 1161=1";
        check(&font(WHOLE), alone);
    }

    #[test]
    fn a_break_before_a_trailing_letter_that_stays_outside_is_unsafe() {
        check(&font("AC00 11A8"), "AC00 11A8: AC00=0 11A8!=1");
        check(&font("AC00"), "AC00 11C3: AC00=0 0!=1");
        // But not behind letters that it can't make a syllable with.
        let letters = "AC00 11A8: 1100l=0 1161v=0 11A8!=1
             AC00 11C3: 1100l=0 1161v=0 11C3=1";
        check(&font("1100 1161 11A8 11C3"), letters);
    }

    #[test]
    fn a_tone_mark_goes_before_its_syllable_or_a_dotted_circle() {
        let tones = "AC00 302E: 302E=0 AC00=0
             1100 1176 302E: 302E=0 1100l=0 1176v=0
             25CC 302E: 302E=0 25CC=0
             AC00 302F: AC00=0 302F=0
             302E: 302E=0 25CC=0
             302F: 25CC=0 302F=0
             61 302E: 61=0 302E=0 25CC=0
             1161 302E: 1161=0 302E=0 25CC=0
             AC04 302E: 0=0 302E=0 25CC=0
             AC01 11A8 302E: AC01=0 11A8=1 302E=1 25CC=1
             AC00 302E 302F 302E: 302E=0 AC00=0 25CC=0 302F=0 302E=0 25CC=0";
        check(&font(WHOLE), tones);
        // It sorts with the marks of its own letter alone.
        let marks = "AC00 301 302E: AC00=0 302E=0 301=0 25CC=0
             61 301 AC00 302E: 61=0 301=0 302E=2 AC00=2";
        check(&font(WHOLE), marks);
        let without_circle = "61 302E: 61=0 302E=0
             302E: 302E=0
             25CC 302E: 302E=0 0=0";
        check(&font("61 302E"), without_circle);
    }

    #[test]
    fn a_run_shaped_against_its_script_keeps_the_syllables_of_the_text() {
        let turned = "AC00 11C3: 1100l=0 1161v=0 11C3t=0
             11C3 AC00: AC00=1 11C3=0
             1100 1161 1113 1161: 1113l=2 1161v=2 AC00=0
             302E AC00: AC00=1 302E=0 25CC=0
             302F AC00: AC00=1 25CC=0 302F=0
             61 AC00 302E: 302E=1 AC00=1 61=0
             61 301 AC00 302E: 302E=2 AC00=2 61=0 301=0
             301 302E 11A8 301 1161: 1161=4 11A8=2 301=2 302E=0 301=0 25CC=0";
        check(&font(WHOLE).turned(), turned);
    }
}
