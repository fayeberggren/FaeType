//! Reading: from the run's text to the row that the first lookup sees
//! (`run.md`, First clusters to Default ignorables). Here a run becomes
//! letters, in the order that it is shaped in; `letter.rs` makes each one.

use super::letter::{Maker, is_mark, rank};
use super::{CONTEXT, Direction, Job, Recipe, Record, Run, Shaper, hidden, history};
use crate::unicode::props::{self, GraphemeBreak};
use vowel_signs::SEQUENCES;

#[rustfmt::skip]
#[path = "tables/vowel_signs.rs"]
mod vowel_signs;

/// The dotted circle, a character like any other here.
pub(super) const CIRCLE: char = '\u{25CC}';
const ZWJ: char = '\u{200D}';
const ZWNJ: char = '\u{200C}';

/// Fills the empty row of `job`. O(characters + marks × log of the longest row
/// of them), times the log of the font's ranges.
pub(super) fn read(job: &mut Job) {
    let (run, recipe) = (job.run, job.recipe);
    let text = run.text.get(run.range.clone()).unwrap_or("");
    let mut characters = characters(text, recipe);
    if run.range.start == 0
        && let Some(&first) = characters.first()
        && is_mark(first.character)
        && job.instance.face().cmap_glyph(CIRCLE).is_some()
    {
        characters.insert(0, circle(first));
    }
    if run.direction != recipe.shaped {
        let clusters = characters.chunk_by(|a, b| a.cluster == b.cluster);
        characters = clusters.rev().flatten().copied().collect();
    }
    if matches!(recipe.part.shaper, Shaper::Indic | Shaper::Universal) {
        characters = part_vowel_signs(&characters);
    }
    if run.direction == Direction::RightToLeft {
        mirror(job, &mut characters);
    }
    letters(job, &mut characters);
}

/// The characters of a run's text with their first clusters, the switches that
/// are on from its start, and what they are hidden as. Until a letter is made,
/// the rank of a record is 1 if it goes on from the letter before it, else 0.
/// O(characters).
fn characters(text: &str, recipe: &Recipe) -> Vec<Record> {
    let mut characters = Vec::with_capacity(text.chars().count());
    let (mut cluster, mut behind_zwj, mut odd) = (0, false, false);
    for (at, character) in text.char_indices() {
        let properties = props::get(character);
        let is_mark = properties.general_category.is_mark();
        let joins = match properties.grapheme_break {
            GraphemeBreak::ZWJ => true,
            GraphemeBreak::Extend => character != ZWNJ,
            GraphemeBreak::RegionalIndicator => odd,
            _ => is_mark || behind_zwj && properties.extended_pictographic,
        };
        if !joins {
            cluster = at as u32;
        }
        behind_zwj = character == ZWJ;
        odd = properties.grapheme_break == GraphemeBreak::RegionalIndicator && !odd;
        characters.push(Record {
            character,
            cluster,
            switches: recipe.start,
            hidden: match properties.default_ignorable {
                true => hidden_as(character),
                false => 0,
            },
            rank: u8::from(is_mark || (recipe.part.goes_on)(character)),
            ..Record::default()
        });
    }
    characters
}

/// Whether the character of `code` isn't drawn: Unicode calls it default
/// ignorable, and it isn't one of the eight that show all the same.
pub fn is_default_ignorable(code: u32) -> bool {
    let hides = |c| props::get(c).default_ignorable && hidden_as(c) != 0;
    char::from_u32(code).is_some_and(hides)
}

/// What a default-ignorable character is hidden as, a bit of [`hidden`], or 0 if
/// it is drawn all the same (`run.md`, Default ignorables).
fn hidden_as(character: char) -> u8 {
    match character {
        '\u{115F}' | '\u{1160}' | '\u{3164}' | '\u{FFA0}' | '\u{1BCA0}'..='\u{1BCA3}' => 0,
        '\u{200D}' => hidden::ZWJ,
        '\u{200C}' => hidden::ZWNJ,
        '\u{180B}'..='\u{180D}' | '\u{180F}' | '\u{E0020}'..='\u{E007F}' => hidden::FIXED,
        _ => hidden::OTHER,
    }
}

/// A dotted circle in the cluster of `record`.
pub(super) fn circle(record: Record) -> Record {
    Record {
        character: CIRCLE,
        hidden: 0,
        rank: 0,
        ..record
    }
}

/// Puts a dotted circle before each vowel sign that would make another letter
/// of what it follows (`clusters-of-letters.md`, Vowel signs that imitate
/// another letter), and flags what the rule takes in. O(characters).
fn part_vowel_signs(characters: &[Record]) -> Vec<Record> {
    let mut parted: Vec<Record> = Vec::with_capacity(characters.len());
    // The last two that aren't hidden, and their places.
    let (mut before, mut places) = (['\0'; 2], [0; 2]);
    // Where a sequence begins whose circle is in, but not all that is hidden
    // behind it.
    let mut open = None;
    for &record in characters {
        if record.hidden == 0 {
            if let Some(start) = open.take() {
                flag(&mut parted[start..]);
            }
            if let Some(first) = imitated(before, record.character) {
                open = Some(places[first]);
                before = ['\0'; 2];
                parted.push(circle(record));
            } else {
                before = [before[1], record.character];
                places = [places[1], parted.len()];
            }
        }
        parted.push(record);
    }
    if let Some(start) = open {
        flag(&mut parted[start..]);
    }
    parted
}

/// Which of the two characters before `last`, 0 where one is missing, begins a
/// sequence with it that looks like another letter. O(log sequences).
fn imitated(before: [char; 2], last: char) -> Option<usize> {
    let ends = |&[_, second, last]: &[char; 3]| [second, last];
    let found = SEQUENCES.binary_search_by_key(&[before[1], last], ends);
    match SEQUENCES[found.ok()?][0] {
        '\0' => Some(1),
        first => (first == before[0]).then_some(0),
    }
}

/// Says that a break among `characters` is unsafe. O(characters).
pub(super) fn flag(characters: &mut [Record]) {
    let lowest = characters.iter().map(|record| record.cluster).min();
    for record in characters {
        if Some(record.cluster) > lowest {
            record.history |= history::UNSAFE;
        }
    }
}

/// Mirrors the characters whose mirrored ones the font has, and leaves the
/// others to its `rtlm` (`run.md`, Mirroring). O(characters × log of the font's
/// ranges).
fn mirror(job: &Job, characters: &mut [Record]) {
    let face = job.instance.face();
    let rtlm = job.recipe.setting(b"rtlm").map_or(0, |rtlm| rtlm.switch);
    for record in characters {
        match props::mirror(record.character) {
            Some(other) if face.cmap_glyph(other).is_some() => record.character = other,
            _ => record.switches |= rtlm,
        }
    }
}

/// Puts `characters` into the row, letter by letter. O(characters + marks × log
/// of the longest row of them), times the log of the font's ranges.
fn letters(job: &mut Job, characters: &mut [Record]) {
    job.row.reserve(characters.len());
    let maker = Maker::new(job);
    let rewrite = job.recipe.part.rewrite.as_ref();
    let (mut fell, mut buffers) = ((u32::MAX, 0), Default::default());
    let mut shared = Vec::new();
    for letter in characters.chunk_by_mut(|_, next| next.rank != 0) {
        // Most characters are a letter and a cluster by themselves, and stay as
        // they are.
        if let [only] = letter
            && only.cluster != fell.0
            && !rewrite.is_some_and(|rewrite| (rewrite.takes)(only.character))
            && maker.alone(only, job.scratch)
        {
            job.row.push(*only);
        } else {
            fell = put(job, &maker, letter, fell, &mut buffers, &mut shared);
        }
    }
    // What shares the cluster of a letter's end falls with it (C1). The last
    // first, as a fall can go on from letter to letter.
    for place in shared.into_iter().rev() {
        job.row.one_cluster(place - 1..place + 1);
    }
}

/// Puts the letter of `characters` into the row. `fell` is the cluster that the
/// end of the one before had, and the one that it has: gives the same for this
/// one, and its place to `shared` if it has a lower cluster than its beginning
/// had before, which the end of the one before still has. O(characters + marks ×
/// log of the longest row of them), times the log of the font's ranges.
#[inline(never)]
fn put(
    job: &mut Job,
    maker: &Maker,
    characters: &[Record],
    fell: (u32, u32),
    [letter, made]: &mut [Vec<Record>; 2],
    shared: &mut Vec<usize>,
) -> (u32, u32) {
    letter.clear();
    letter.extend_from_slice(characters);
    let behind = characters[characters.len() - 1].cluster;
    for record in &mut *letter {
        if record.cluster == fell.0 {
            record.fall(fell.1, 0);
        }
    }
    let before = letter[0].cluster;
    if let Some(rewrite) = &job.recipe.part.rewrite {
        (rewrite.letter)(job, letter);
    }
    maker.make(letter, made, job.scratch);
    let place = job.row.len();
    for &record in &*made {
        job.row.push(record);
    }
    let Some(first) = made.first() else {
        return fell;
    };
    if first.cluster < before && place > 0 && job.row[place - 1].cluster == before {
        shared.push(place);
    }
    // A tone mark that has gone before its syllable sorts with the marks there.
    let (rank_of_first, row) = (rank(first.character), &mut job.row);
    if rank_of_first != 0 {
        let marks = (0..place).rev().map(|at| rank(row[at].character));
        let crossed = marks.take_while(|&rank| rank > rank_of_first).count();
        if crossed > 0 {
            row.rotate(place - crossed..place + 1, crossed);
        }
    }
    (behind, job.row[job.row.len() - 1].cluster)
}

/// The characters before a run that its glyphs can depend on, the nearest
/// first. They stand before the row's first glyph, also where the run is
/// turned round.
pub(super) fn before<'a>(run: &Run<'a>) -> impl Iterator<Item = char> + use<'a> {
    let text = run.text.get(..run.range.start).unwrap_or("");
    text.chars().rev().take(CONTEXT)
}

/// The characters behind a run, as [`before`].
pub(super) fn behind<'a>(run: &Run<'a>) -> impl Iterator<Item = char> + use<'a> {
    let text = run.text.get(run.range.end..).unwrap_or("");
    text.chars().take(CONTEXT)
}

#[cfg(test)]
pub(super) mod tests;
