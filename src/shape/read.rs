//! Reading: from the run's text to the row that the first lookup sees
//! (`run.md`, First clusters to Default ignorables). Here a run becomes
//! letters, in the order that it is shaped in; `letter.rs` makes each one.

use super::letter::{Maker, is_mark};
use super::vertical::stand;
use super::{CONTEXT, Direction, Job, Recipe, Record, Run, Shaper, hidden, history};
use crate::unicode::props::{self, GeneralCategory, GraphemeBreak};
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
    if run.direction != recipe.shaped {
        characters = turn(text, characters);
    }
    if matches!(recipe.part.shaper, Shaper::Indic | Shaper::Universal) {
        characters = part_vowel_signs(&characters);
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

/// Turns the graphemes of `text` round, whose characters these are: the last one
/// comes first, each as it was inside. O(characters).
fn turn(text: &str, mut characters: Vec<Record>) -> Vec<Record> {
    join_graphemes(text, &mut characters);
    // No cluster goes on from the one that now stands before it.
    let clusters = characters.chunk_by_mut(|a, b| a.cluster == b.cluster);
    let clusters = clusters.rev().flat_map(|cluster| {
        cluster[0].rank = 0;
        &*cluster
    });
    clusters.copied().collect()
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
fn part_vowel_signs(characters: &[Record]) -> Vec<Record> {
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
        }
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
    for record in &mut *letter {
        if record.cluster == fell.0 {
            record.fall(fell.1, 0);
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

/// The characters that stand above a run from bottom to top, and those below it,
/// the nearest first: what is [`behind`] and [`before`] it, turned round with it.
/// A grapheme that may go on where the context ends is left out. O(1).
pub(super) fn above_and_below(run: &Run, recipe: &Recipe) -> [Vec<char>; 2] {
    let start = before(run).fold(run.range.start, |at, c| at - c.len_utf8());
    let end = behind(run).fold(run.range.end, |at, c| at + c.len_utf8());
    let turned = |range| {
        let text = run.text.get(range).unwrap_or("");
        turn(text, characters(text, recipe))
    };
    let mut above = turned(run.range.end..end);
    above.reverse();
    [above, turned(start..run.range.start)].map(|near| {
        let cut = near.get(CONTEXT - 1).map(|farthest| farthest.cluster);
        let whole = near.iter().filter(|near| Some(near.cluster) != cut);
        whole.map(|near| near.character).collect()
    })
}

#[cfg(test)]
pub(super) mod tests;
