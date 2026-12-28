//! Reading: from the run's text to the row that the first lookup sees
//! (`run.md`, First clusters to Default ignorables). Here a run becomes
//! letters, in the order that it is shaped in; `letter.rs` makes each one.

use super::letter::{Maker, is_mark};
use super::row::Row;
use super::script::joining::joins;
use super::vertical::stand;
use super::{CONTEXT, Direction, Job, Recipe, Record, Run, Shaper, hidden};
use crate::unicode::props::{self, GeneralCategory, GraphemeBreak, JoiningType, Script};
use crate::unicode::segment::graphemes;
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
    if job.turned() {
        characters = turn(text, run.script, characters);
    }
    if matches!(recipe.part.shaper, Shaper::Indic | Shaper::Universal) {
        characters = part_vowel_signs(&characters, &mut job.row);
    }
    if matches!(
        run.direction,
        Direction::RightToLeft | Direction::BottomToTop
    ) {
        mirror(job, &mut characters);
    }
    stand(job, &mut characters);
    letters(job, &mut characters);
}

/// The characters of a run's text with their first clusters, the switches that
/// are on from its start, and what they are hidden as. Until a letter is made,
/// the rank of a record is 1 if it goes on from the letter before it, else 0.
/// O(characters).
#[inline(always)]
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

/// Makes a cluster of what UAX #29 keeps together, but for a sign that spans a
/// row of characters (`run.md`, Directions). O(characters).
fn join_graphemes(text: &str, characters: &mut [Record]) {
    let mut starts = graphemes(text).peekable();
    let (mut cluster, mut behind_sign) = (0, false);
    for joined in characters.chunk_by_mut(|a, b| a.cluster == b.cluster) {
        let start = joined[0].cluster;
        while starts.next_if(|&at| at < start as usize).is_some() {}
        if behind_sign || starts.peek() == Some(&(start as usize)) {
            cluster = start;
        }
        for record in joined {
            record.cluster = cluster;
            let properties = props::get(record.character);
            behind_sign = properties.grapheme_break == GraphemeBreak::Prepend
                && properties.general_category == GeneralCategory::Cf;
        }
    }
}

/// Turns the graphemes of `text`, a text of `script`, round, whose characters
/// these are: the last one comes first, each as it was inside, but for the
/// joiners that speak of the next one, which go to its front (`run.md`,
/// Directions). O(characters).
#[cold]
fn turn(text: &str, script: Script, mut characters: Vec<Record>) -> Vec<Record> {
    join_graphemes(text, &mut characters);
    let joining = joins(script);
    let is_joiner = |record: &Record| matches!(record.character, ZWJ | ZWNJ);
    let of_letter = |record: &Record| match joining {
        true => {
            let joining_type = props::get(record.character).joining_type;
            !is_joiner(record) && joining_type != JoiningType::T
        }
        false => record.character != ZWNJ,
    };
    let mut turned = Vec::with_capacity(characters.len());
    let graphemes = characters.chunk_by_mut(|a, b| a.cluster == b.cluster);
    for grapheme in graphemes.rev() {
        // It doesn't go on from the one that now stands before it.
        grapheme[0].rank = 0;
        let end = grapheme.iter().rposition(of_letter);
        let (letter, behind) = grapheme.split_at(end.map_or(0, |last| last + 1));
        turned.extend(behind.iter().rev().filter(|record| is_joiner(record)));
        turned.extend(letter);
        turned.extend(behind.iter().filter(|record| !is_joiner(record)));
    }
    turned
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
/// another letter), and flags what the rule takes in. None goes past a cluster
/// in a run that is turned round. O(characters).
fn part_vowel_signs(characters: &[Record], row: &mut Row) -> Vec<Record> {
    // Flags the sequence that is open from its first place on, if one is.
    let close = |open: Option<usize>, parted: &[Record], row: &mut Row| {
        if let Some(start) = open {
            row.forbid(parted[start].cluster, parted[parted.len() - 1].cluster);
        }
    };
    let mut parted: Vec<Record> = Vec::with_capacity(characters.len());
    // The last two that aren't hidden, and their places.
    let (mut before, mut places) = (['\0'; 2], [0; 2]);
    // Where a sequence begins whose circle is in, but not all that is hidden
    // behind it.
    let mut open = None;
    for &record in characters {
        if parted
            .last()
            .is_some_and(|last| record.cluster < last.cluster)
        {
            before = ['\0'; 2];
            close(open.take(), &parted, row);
        }
        if record.hidden == 0 {
            close(open.take(), &parted, row);
            let first = imitated(before[1], record.character);
            // Mostly the last two are beside it, and it needs only the nearer one.
            let farther = places[1] + 1 < parted.len() || first.is_some_and(|its| its != '\0');
            if farther && before[1] != '\0' {
                row.looked_at(parted[places[0]].cluster + 1, record.cluster + 1);
            }
            let place = match first {
                Some('\0') => Some(places[1]),
                Some(first) if first == before[0] => Some(places[0]),
                _ => None,
            };
            if place.is_some() {
                open = place;
                before = ['\0'; 2];
                parted.push(circle(record));
            } else {
                before = [before[1], record.character];
                places = [places[1], parted.len()];
            }
        }
        parted.push(record);
    }
    close(open, &parted, row);
    parted
}

/// What has to stand before `second`, 0 for anything, to make a sequence with it and
/// `last` that looks like another letter, if there is one. O(log sequences).
fn imitated(second: char, last: char) -> Option<char> {
    let ends = |&[_, second, last]: &[char; 3]| [second, last];
    let found = SEQUENCES.binary_search_by_key(&[second, last], ends);
    Some(SEQUENCES[found.ok()?][0])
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
    job.row.reserve(characters.len(), job.run.range.len());
    let maker = Maker::new(job);
    let rewrite = job.recipe.part.rewrite.as_ref();
    let (mut fell, mut buffers) = ((u32::MAX, 0), Default::default());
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
            fell = put(job, &maker, letter, fell, &mut buffers);
        }
    }
}

/// Puts the letter of `characters` into the row. `fell` is the cluster that the
/// end of the one before had, and the one that it has: gives the same for this
/// one. O(characters + marks × log of the longest row of them), times the log of
/// the font's ranges.
#[inline(never)]
fn put(
    job: &mut Job,
    maker: &Maker,
    characters: &[Record],
    fell: (u32, u32),
    [letter, made]: &mut [Vec<Record>; 2],
) -> (u32, u32) {
    letter.clear();
    letter.extend_from_slice(characters);
    let behind = characters[characters.len() - 1].cluster;
    job.row.bind(characters[0].cluster, behind);
    for record in &mut *letter {
        if record.cluster == fell.0 {
            record.cluster = record.cluster.min(fell.1);
        }
    }
    if let Some(rewrite) = &job.recipe.part.rewrite {
        (rewrite.letter)(job, letter);
    }
    maker.make(letter, made, job.scratch);
    for &record in &*made {
        job.row.push(record);
    }
    (behind, made.last().map_or(fell.1, |last| last.cluster))
}

/// The characters before a run that its glyphs can depend on, the nearest
/// first. They stand before the row's first glyph, or behind its last one where
/// the run is [turned](Job::turned) round.
pub(super) fn before<'a>(run: &Run<'a>) -> impl Iterator<Item = char> + use<'a> {
    let text = run.text.get(..run.range.start).unwrap_or("");
    text.chars().rev().take(CONTEXT)
}

/// The characters behind a run, as [`before`], and on the other side of it.
pub(super) fn behind<'a>(run: &Run<'a>) -> impl Iterator<Item = char> + use<'a> {
    let text = run.text.get(run.range.end..).unwrap_or("");
    text.chars().take(CONTEXT)
}

#[cfg(test)]
pub(super) mod tests;
