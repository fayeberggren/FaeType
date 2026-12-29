//! Reading: from the run's text to the row that the first lookup sees
//! (`run.md`, First clusters to Default ignorables). Here a run becomes
//! letters, in the order that it is shaped in; `letter.rs` makes those that
//! aren't what their characters are by themselves.

use std::mem::replace;

use super::letter::{Maker, is_mark, moves, rank};
use super::script::joining::joins;
use super::vertical::upright;
use super::{CONTEXT, Direction, Job, Place, Recipe, Record, Rewrite, Run, Shaper, hidden};
use crate::face::Scratch;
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

/// Fills the empty row of `job`. O(characters), times the log of the font's ranges
/// for each that hasn't come lately, and as [`Maker::make`] for letters that are
/// made.
pub(super) fn read(job: &mut Job) {
    let run = job.run;
    let text = run.text.get(run.range.clone()).unwrap_or("");
    job.row.reserve(text.chars().count(), text.len());
    let mut reader = Reader::new(job);
    let has_circle = || job.instance.face().cmap_glyph(CIRCLE).is_some();
    let sits = run.range.start == 0 && text.starts_with(is_mark) && has_circle();
    let circle = sits.then(|| circle(0));
    if job.turned() {
        let mut characters = Vec::from_iter(circle);
        let read = text.char_indices().map(|its| reader.read(its, job.scratch));
        characters.extend(read);
        for next in turn(text, run.script, characters) {
            reader.take(job, next);
        }
    } else {
        circle.into_iter().for_each(|next| reader.take(job, next));
        for its in text.char_indices() {
            let next = reader.read(its, job.scratch);
            reader.take(job, next);
        }
    }
    reader.end(job);
}

/// A character of the run on its way to the row, with its first cluster.
#[derive(Clone, Copy)]
struct Character {
    character: char,
    cluster: u32,
    /// Whether it goes on from the letter before it.
    goes_on: bool,
}

/// A dotted circle at the start of a letter.
fn circle(cluster: u32) -> Character {
    Character {
        character: CIRCLE,
        cluster,
        goes_on: false,
    }
}

/// Makes a cluster of what UAX #29 keeps together, but for a sign that spans a
/// row of characters (`run.md`, Directions). O(characters).
fn join_graphemes(text: &str, characters: &mut [Character]) {
    let mut starts = graphemes(text).peekable();
    let (mut cluster, mut behind_sign) = (0, false);
    for joined in characters.chunk_by_mut(|a, b| a.cluster == b.cluster) {
        let start = joined[0].cluster;
        while starts.next_if(|&at| at < start as usize).is_some() {}
        if behind_sign || starts.peek() == Some(&(start as usize)) {
            cluster = start;
        }
        for its in joined {
            its.cluster = cluster;
            let properties = props::get(its.character);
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
fn turn(text: &str, script: Script, mut characters: Vec<Character>) -> Vec<Character> {
    join_graphemes(text, &mut characters);
    let joining = joins(script);
    let is_joiner = |its: &Character| matches!(its.character, ZWJ | ZWNJ);
    let of_letter = |its: &Character| match joining {
        true => {
            let joining_type = props::get(its.character).joining_type;
            !is_joiner(its) && joining_type != JoiningType::T
        }
        false => its.character != ZWNJ,
    };
    let mut turned = Vec::with_capacity(characters.len());
    let graphemes = characters.chunk_by_mut(|a, b| a.cluster == b.cluster);
    for grapheme in graphemes.rev() {
        // It doesn't go on from the one that now stands before it.
        grapheme[0].goes_on = false;
        let end = grapheme.iter().rposition(of_letter);
        let (letter, behind) = grapheme.split_at(end.map_or(0, |last| last + 1));
        turned.extend(behind.iter().rev().filter(|its| is_joiner(its)));
        turned.extend(letter);
        turned.extend(behind.iter().filter(|its| !is_joiner(its)));
    }
    turned
}

/// What a character is in whatever letter it stands, a bit each.
mod bits {
    /// It belongs to the cluster before it.
    pub const JOINS: u8 = 1;
    /// So it does behind a ZWJ.
    pub const PICTURE: u8 = 1 << 1;
    pub const REGIONAL: u8 = 1 << 2;
    /// It goes on from the letter before it.
    pub const GOES_ON: u8 = 1 << 3;
    pub const MARK: u8 = 1 << 4;
    /// A letter that has it is made by a [`super::Maker`].
    pub const MADE: u8 = 1 << 5;
    /// So is one that has it and others.
    pub const MADE_AMONG: u8 = 1 << 6;
    /// It looks like another letter with some sign behind it.
    pub const IMITATES: u8 = 1 << 7;
}

/// What is known of a character.
#[derive(Clone, Copy, Default)]
struct Known {
    /// Its number and 1 more, or 0 while it is none.
    of: u32,
    /// Its [`bits`].
    is: u8,
    /// Its [`rank`] among marks.
    order: u8,
    /// Its record in a letter that isn't made, without a cluster.
    record: Record,
}

/// How many characters are known at once: all of ASCII, or two blocks of a script.
const KNOWN: usize = 128;

/// Puts characters into the row, letter by letter.
struct Reader<'a> {
    maker: Maker<'a>,
    recipe: &'a Recipe,
    /// Whether characters give way to their vertical forms.
    stands: bool,
    /// The switches of those that nothing mirrors, where others give way to what does.
    mirrors: Option<u32>,
    /// Each at the last bits of its number.
    known: [Known; KNOWN],
    /// The cluster of the last character read, whether that was a ZWJ, and whether it
    /// was the first of a pair of regional indicators.
    cluster: u32,
    behind_zwj: bool,
    odd: bool,
    /// Where the letter at work begins, and the [`bits`] of its characters.
    start: Place,
    is: u8,
    /// Its last character that isn't sorted, how many are behind it, and the order of
    /// the last one.
    seat: char,
    sorted: usize,
    order: u8,
    /// The cluster that the end of the last letter made had, and the one that it has.
    fell: (u32, u32),
    buffers: [Vec<Record>; 2],
    /// Whether signs are parted from the letters that they would change.
    parts: bool,
    /// The cluster of the last character taken.
    last: u32,
    /// The last two that aren't hidden, with their clusters, whether a hidden character
    /// has come since the nearer one, and whether that [imitates](bits::IMITATES) others.
    before: [(char, u32); 2],
    hidden: bool,
    imitates: bool,
    /// The cluster where a sequence begins that has got a circle, up to the next
    /// character that isn't hidden.
    open: Option<u32>,
}

impl<'a> Reader<'a> {
    fn new(job: &Job<'a>) -> Reader<'a> {
        use Direction::{BottomToTop, RightToLeft};
        let recipe = job.recipe;
        let mirrors = matches!(job.run.direction, RightToLeft | BottomToTop);
        let rtlm = || recipe.setting(b"rtlm").map_or(0, |rtlm| rtlm.switch);
        Reader {
            maker: Maker::new(job),
            recipe,
            stands: recipe.shaped.is_vertical() && recipe.setting(b"vert").is_none(),
            mirrors: mirrors.then(rtlm),
            known: [Known::default(); KNOWN],
            cluster: 0,
            behind_zwj: false,
            odd: false,
            start: 0,
            is: 0,
            seat: '\0',
            sorted: 0,
            order: 0,
            fell: (u32::MAX, 0),
            buffers: Default::default(),
            parts: matches!(recipe.part.shaper, Shaper::Indic | Shaper::Universal),
            last: 0,
            before: Default::default(),
            hidden: false,
            imitates: false,
            open: None,
        }
    }

    /// What is known of `character`. O(1), and as [`Reader::learn`] if it hasn't come
    /// since another with the same last bits.
    #[inline(always)]
    fn known(&mut self, character: char, scratch: &mut Scratch) -> &Known {
        let at = character as usize % KNOWN;
        if self.known[at].of != u32::from(character) + 1 {
            self.known[at] = self.learn(character, scratch);
        }
        &self.known[at]
    }

    /// What `read` is by itself. O(log of the font's ranges).
    #[inline(never)]
    fn learn(&self, read: char, scratch: &mut Scratch) -> Known {
        let (part, properties) = (self.recipe.part, props::get(read));
        let is_mark = properties.general_category.is_mark();
        let mut is = match properties.grapheme_break {
            GraphemeBreak::RegionalIndicator => bits::REGIONAL,
            GraphemeBreak::Extend if read == ZWNJ => 0,
            GraphemeBreak::Extend | GraphemeBreak::ZWJ => bits::JOINS,
            _ if is_mark => bits::JOINS,
            _ if properties.extended_pictographic => bits::PICTURE,
            _ => 0,
        };
        let mut record = Record {
            character: read,
            switches: self.recipe.start,
            hidden: match properties.default_ignorable {
                true => hidden_as(read),
                false => 0,
            },
            ..Record::default()
        };
        let has = |character: &char| self.maker.has(*character);
        if let Some(rtlm) = self.mirrors {
            // The font's `rtlm` gets the others (`run.md`, Mirroring).
            match props::mirror(read).filter(has) {
                Some(other) => record.character = other,
                None => record.switches |= rtlm,
            }
        }
        if self.stands
            && let Some(form) = upright(record.character).filter(has)
        {
            record.character = form;
        }
        let character = record.character;
        let [alone, among] = self.maker.alone(&mut record, scratch);
        let takes = |rewrite: &Rewrite| (rewrite.takes)(character);
        let mut set = |bit, holds| is |= if holds { bit } else { 0 };
        set(
            bits::MADE,
            !alone || part.rewrite.as_ref().is_some_and(takes),
        );
        set(bits::MADE_AMONG, !among);
        set(bits::GOES_ON, (part.goes_on)(read));
        set(bits::IMITATES, self.parts && imitates(read));
        if is_mark {
            set(bits::MARK | bits::GOES_ON, true);
            set(bits::MADE_AMONG, moves(character));
        }
        Known {
            of: u32::from(read) + 1,
            is,
            order: if is_mark { rank(character) } else { 0 },
            record,
        }
    }

    /// Reads the `character` at byte `at` with its first cluster. O(1).
    #[inline(always)]
    fn read(&mut self, (at, character): (usize, char), scratch: &mut Scratch) -> Character {
        let is = self.known(character, scratch).is;
        let regional = is & bits::REGIONAL != 0;
        let joins = is & bits::JOINS != 0
            || is & bits::PICTURE != 0 && self.behind_zwj
            || regional && self.odd;
        if !joins {
            self.cluster = at as u32;
        }
        self.behind_zwj = character == ZWJ;
        self.odd = regional && !self.odd;
        Character {
            character,
            cluster: self.cluster,
            goes_on: is & bits::GOES_ON != 0,
        }
    }

    /// Takes the `next` character. O(1), and as [`Maker::make`] for each letter that is
    /// made.
    #[inline(always)]
    fn take(&mut self, job: &mut Job, next: Character) {
        let known = *self.known(next.character, job.scratch);
        if self.parts && self.changes(job, next, &known) {
            let circle = circle(next.cluster);
            let known = *self.known(circle.character, job.scratch);
            self.add(job, circle, &known);
        }
        self.add(job, next, &known);
    }

    /// Whether `next` is a sign that would make another letter of what it follows, so
    /// that a dotted circle parts them (`clusters-of-letters.md`, Vowel signs that
    /// imitate another letter). Flags what the rule takes in, with all that is hidden
    /// behind it. None goes past a cluster in a run that is turned round. O(1), or
    /// O(log sequences) behind a letter that imitates others.
    #[inline(always)]
    fn changes(&mut self, job: &mut Job, next: Character, known: &Known) -> bool {
        if next.cluster < self.last {
            (self.before, self.hidden, self.imitates, self.open) = Default::default();
        }
        self.last = next.cluster;
        if known.record.hidden != 0 {
            self.hidden = true;
            if let Some(start) = self.open {
                job.row.forbid(start, next.cluster);
            }
            return false;
        }
        let before = self.before;
        let hidden = replace(&mut self.hidden, false);
        let imitates = replace(&mut self.imitates, known.is & bits::IMITATES != 0);
        self.before = [before[1], (next.character, next.cluster)];
        self.open = None;
        let first = imitates
            .then(|| imitated(before[1].0, next.character))
            .flatten();
        // Mostly the last two are beside it, and it needs only the nearer one.
        if (hidden || first.is_some_and(|its| its != '\0')) && before[1].0 != '\0' {
            let from = if before[0].0 != '\0' {
                before[0].1
            } else {
                before[1].1
            };
            job.row.looked_at(from + 1, next.cluster + 1);
        }
        let start = match first {
            Some('\0') => Some(before[1].1),
            Some(first) if first == before[0].0 => Some(before[0].1),
            _ => None,
        };
        let Some(start) = start else {
            return false;
        };
        job.row.forbid(start, next.cluster);
        (self.before, self.imitates, self.open) = (Default::default(), false, Some(start));
        true
    }

    /// Puts `next` into the row, which is as `known`. O(1), and as [`Maker::make`] for
    /// the letter before it.
    #[inline(always)]
    fn add(&mut self, job: &mut Job, next: Character, known: &Known) {
        let character = known.record.character;
        if !next.goes_on {
            self.end(job);
            self.start = job.row.len();
            self.is = if next.cluster == self.fell.0 {
                bits::MADE
            } else {
                0
            };
            (self.seat, self.order, self.sorted) = ('\0', 0, 0);
        } else {
            if job.row.notes.is_some() && self.start < job.row.len() {
                job.row.bind(job.row[self.start].cluster, next.cluster);
            }
            if (self.is | known.is) & bits::MADE_AMONG != 0
                || known.order != 0 && (known.order < self.order || self.sorted == 2)
                || known.is & bits::MARK != 0 && self.maker.joins(self.seat, character)
            {
                // Its marks change places, or join what is before them.
                self.is |= bits::MADE;
            }
        }
        self.is |= known.is;
        self.order = known.order;
        self.sorted += 1;
        if known.order == 0 {
            (self.seat, self.sorted) = (character, 0);
        }
        job.row.push(Record {
            cluster: next.cluster,
            ..known.record
        });
    }

    /// Ends the letter at work. O(1), or as [`Maker::make`].
    #[inline(always)]
    fn end(&mut self, job: &mut Job) {
        if self.is & bits::MADE != 0 {
            self.make(job);
        }
    }

    /// Puts what the [`Maker`] makes of the last letter in its place. O(as for that).
    #[inline(never)]
    fn make(&mut self, job: &mut Job) {
        let [letter, made] = &mut self.buffers;
        letter.clear();
        letter.extend(job.row.take_back(self.start).map(|record| Record {
            character: record.character,
            cluster: record.cluster,
            switches: record.switches,
            hidden: record.hidden,
            ..Record::default()
        }));
        let (had, has) = self.fell;
        let behind = letter.last().map_or(had, |last| last.cluster);
        if let Some(first) = letter.first() {
            job.row.bind(first.cluster, behind);
        }
        let fell = letter.iter_mut().filter(|record| record.cluster == had);
        fell.for_each(|record| record.cluster = had.min(has));
        if let Some(rewrite) = &self.recipe.part.rewrite {
            (rewrite.letter)(job, letter);
        }
        self.maker.make(letter, made, job.scratch);
        made.iter().for_each(|&record| job.row.push(record));
        self.fell = (behind, made.last().map_or(has, |last| last.cluster));
    }
}

/// Whether `character` looks like another letter with some sign behind it.
/// O(log sequences).
fn imitates(character: char) -> bool {
    let at = SEQUENCES.partition_point(|its| its[1] < character);
    SEQUENCES.get(at).is_some_and(|its| its[1] == character)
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

/// What has to stand before `second`, 0 for anything, to make a sequence with it and
/// `last` that looks like another letter, if there is one. O(log sequences).
fn imitated(second: char, last: char) -> Option<char> {
    let ends = |&[_, second, last]: &[char; 3]| [second, last];
    let found = SEQUENCES.binary_search_by_key(&[second, last], ends);
    Some(SEQUENCES[found.ok()?][0])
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
