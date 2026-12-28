//! Scripts whose letters join (`clusters-of-letters.md`, Joining scripts): the
//! parts of Arabic and Syriac, and the forms of letters, which other scripts have
//! too.

use std::mem::take;
use std::ops::Range;

use crate::shape::Joiners::{SteppedOver, ZwjSeen};
use crate::shape::Reach::{Picked, Whole};
use crate::shape::position::advance;
use crate::shape::read::{before, behind};
use crate::shape::recipe::{ask, plain};
use crate::shape::row::Row;
use crate::shape::script::common::stage;
use crate::shape::work::Work;
use crate::shape::{
    Ask, CONTEXT, Direction, Home, Job, Part, Place, Record, Run, ShapedGlyph, Shaper, Stage,
    history,
};
use crate::unicode::props::GeneralCategory::{Lm, Lo, Nd, Nl, No, Sc, Sk, Sm, So};
use crate::unicode::props::{JoiningGroup, JoiningType, Properties, Script, get};

pub(in crate::shape) static ARABIC: Part = joining(&STAGES);
pub(in crate::shape) static SYRIAC: Part = joining(&SYRIAC_STAGES);

const STAGES: [Stage; 12] = [
    Stage {
        asks: &[ask(&[b"stch"], Whole, SteppedOver)],
        then: Some(tell_pieces),
    },
    stage(&[whole(&[b"ccmp", b"locl"])]),
    stage(&[picked(&[b"isol"])]),
    stage(&[picked(&[b"fina"])]),
    stage(&[picked(&[b"fin2"])]),
    stage(&[picked(&[b"fin3"])]),
    stage(&[picked(&[b"medi"])]),
    stage(&[picked(&[b"med2"])]),
    stage(&[picked(&[b"init"])]),
    stage(&[whole(&[b"rlig"])]),
    stage(&[whole(&[b"calt"])]),
    stage(&[whole(&[b"clig", b"liga", b"mset"])]),
];

/// Here `rlig` and `calt` share a stage. The one before it is empty, so that the
/// numbers stay those of Arabic.
const SYRIAC_STAGES: [Stage; 12] = {
    let mut stages = STAGES;
    stages[9] = stage(&[]);
    stages[10] = stage(&[whole(&[b"calt", b"rlig"])]);
    stages
};

const fn joining(stages: &'static [Stage]) -> Part {
    Part {
        stages,
        first: [&[forms], &[]],
        last: Some(stretch),
        ..plain(Shaper::Arabic)
    }
}

const fn whole(tags: &'static [&'static [u8; 4]]) -> Ask {
    ask(tags, Whole, ZwjSeen)
}

const fn picked(tags: &'static [&'static [u8; 4]]) -> Ask {
    ask(tags, Picked, ZwjSeen)
}

/// The features of the forms, in the order of [`LetterForm`].
const FORMS: [&[u8; 4]; 7] = [
    b"isol", b"init", b"fina", b"medi", b"fin2", b"fin3", b"med2",
];

#[derive(Clone, Copy, PartialEq)]
enum LetterForm {
    Isolated,
    Initial,
    Final,
    Medial,
    /// An Alaph's own forms.
    Final2,
    Final3,
    Medial2,
    /// Of a character that never joins.
    None,
}

/// Whether the letters of `script` join: those of the Arabic shaper's scripts, and
/// of some of the Universal shaper's.
pub(in crate::shape) fn joins(script: Script) -> bool {
    use Script::*;
    matches!(
        script,
        Adlam
            | Arabic
            | Chorasmian
            | HanifiRohingya
            | Mandaic
            | Manichaean
            | Mongolian
            | Nko
            | OldUyghur
            | PhagsPa
            | PsalterPahlavi
            | Sogdian
            | Syriac
    )
}

/// Switches on the feature of each letter's form (`clusters-of-letters.md`,
/// Joining forms) and flags where a cut would change one. This is a step for
/// every script whose letters join, to be taken before the caller's ranges are
/// laid over the switches. O(glyphs).
pub(in crate::shape) fn forms(job: &mut Job) {
    let switches = FORMS.map(|tag| job.recipe.setting(tag).map_or(0, |its| its.switch));
    let mut sides = [nearest(before(job.run)), nearest(behind(job.run))];
    if job.turned() {
        sides.reverse();
    }
    let [(passed, first), (_, last)] = sides;
    let mut waiting = Waiting {
        letter: first,
        forms: [LetterForm::None; 2],
        place: 0,
        start: 0,
    };
    let selectors = job.run.script == Script::Mongolian;
    let end = job.row.len();
    let row = &mut job.row;
    for at in 0..end {
        let next = get(row[at].character);
        if next.joining_type != JoiningType::T {
            waiting.meet(next, at, row, &switches, selectors);
        }
    }
    waiting.meet(last, end, row, &switches, selectors);
    row.flag_letters(waiting.start..end);
    // Past a context's length of marks, a line that is cut before the first letter
    // doesn't see the one before the run.
    let marks = (0..end)
        .take_while(|&at| get(row[at].character).joining_type == JoiningType::T)
        .count();
    let joins = first.joining_type != JoiningType::U;
    if joins && (1..end).contains(&marks) && marks + passed >= CONTEXT {
        row.flag(0..marks + 1);
        row.notes.iter().for_each(|notes| notes.strays.set(true));
    }
    if job.turned() {
        flag_pairs(&mut job.row);
    }
}

/// Flags both ends of each grapheme of a turned run that holds two letters, as
/// far as the next letter on each side. That one stands beside the letter that is
/// farther off in the text, but in a line that ends between them beside the nearer
/// one. A joiner is a letter here, but for those that went before their grapheme.
/// O(glyphs).
#[cold]
fn flag_pairs(row: &mut Row) {
    let is_joiner = |record: &&Record| matches!(record.character, '\u{200C}' | '\u{200D}');
    let is_letter = |record: &&Record| get(record.character).joining_type != JoiningType::T;
    let graphemes = row.all().chunk_by(|a, b| a.cluster == b.cluster);
    let letters = graphemes.flat_map(|its| its.iter().skip_while(is_joiner).filter(is_letter));
    let clusters: Vec<u32> = letters.map(|letter| letter.cluster).collect();
    let mut behind = None;
    let mut graphemes = clusters.chunk_by(|a, b| a == b).peekable();
    while let Some(letters) = graphemes.next() {
        if letters.len() > 1 {
            let before = graphemes.peek().map_or(0, |letters| letters[0]);
            row.forbid(before, behind.unwrap_or(letters[0]));
        }
        behind = Some(letters[0]);
    }
}

/// The letter whose form the next one settles, at first that of the context.
struct Waiting {
    letter: &'static Properties,
    /// The form that it has if the next one doesn't join it, and if it does.
    forms: [LetterForm; 2],
    place: Place,
    /// From where on no cut may come.
    start: Place,
}

impl Waiting {
    /// Settles the form, and waits with the letter `next` at `at`. O(1), but for
    /// the selectors between the two.
    #[inline(always)]
    fn meet(
        &mut self,
        next: &'static Properties,
        at: Place,
        row: &mut Row,
        switches: &[u32; 7],
        selectors: bool,
    ) {
        let joins = joins_back(next);
        if let Some(&switch) = switches.get(self.forms[usize::from(joins)] as usize) {
            row.switch(self.place, 0, switch);
            if selectors {
                switch_selectors(row, self.place + 1..at, switch);
            }
        }
        if !joins || self.forms[0] == self.forms[1] {
            if self.place > self.start {
                row.flag_letters(self.start..self.place + 1);
            }
            self.start = at;
        } else if at > self.place + 1 && row.cluster(at - 1) != row.cluster(self.place) {
            // What stands between them doesn't show that they join.
            let ends = [self.place, at - 1].map(|place| row.cluster(place));
            row.bind(ends[0], ends[1]);
        }
        self.forms = forms_behind(self.letter, next);
        (self.letter, self.place) = (next, at);
    }
}

/// Gives the Mongolian selectors directly behind a letter, in its cluster, its
/// form. O(places).
#[inline(never)]
fn switch_selectors(row: &mut Row, places: Range<Place>, switch: u32) {
    for place in places {
        let is_selector = matches!(row[place].character, '\u{180B}'..='\u{180D}' | '\u{180F}');
        if !is_selector || row[place].cluster != row[place - 1].cluster {
            break;
        }
        row.switch(place, 0, switch);
    }
}

/// The first of `context` that joining doesn't pass over, or a character that
/// doesn't join, behind how many. O(1), as a context is short.
#[inline(never)]
fn nearest(context: impl Iterator<Item = char>) -> (usize, &'static Properties) {
    let mut letters = context.map(get).enumerate();
    let found = letters.find(|(_, letter)| letter.joining_type != JoiningType::T);
    found.unwrap_or((0, get('\0')))
}

/// The letters of a run from the byte `at` on, each with its key: from the highest
/// bit on the character, whether it joins the next letter, so that a cut between
/// them is unsafe, and its form. Two letters with one key differ in nothing that [`forms`] does.
pub(in crate::shape) struct Letters<'a> {
    run: &'a Run<'a>,
    at: usize,
    before: &'static Properties,
}

impl<'a> Letters<'a> {
    /// By `work`: O(characters before `at` that joining passes over).
    pub fn new(run: &'a Run<'a>, at: usize, work: &Work) -> Letters<'a> {
        let text = &run.text[run.range.start..][..at];
        let mut own = text.chars().rev().inspect(|_| _ = work.pass(1)).map(get);
        let found = own.find(|letter| letter.joining_type != JoiningType::T);
        Letters {
            run,
            at,
            before: found.unwrap_or_else(|| nearest(before(run)).1),
        }
    }
}

impl Iterator for Letters<'_> {
    type Item = (usize, u32);

    /// O(characters behind it that joining passes over), which is done once for
    /// each letter.
    #[inline]
    fn next(&mut self) -> Option<(usize, u32)> {
        let mut rest = self.run.text[self.run.range.clone()][self.at..].chars();
        let character = rest.next()?;
        let at = self.at;
        self.at += character.len_utf8();
        let letter = get(character);
        if letter.joining_type == JoiningType::T {
            return Some((at, u32::from(character) << 4 | LetterForm::None as u32));
        }
        let next = rest
            .map(get)
            .find(|next| next.joining_type != JoiningType::T);
        let joins = joins_back(next.unwrap_or_else(|| nearest(behind(self.run)).1));
        let forms = forms_behind(self.before, letter);
        self.before = letter;
        let form = forms[usize::from(joins)] as u32;
        let on = u32::from(joins && forms[0] != forms[1]);
        Some((at, u32::from(character) << 4 | on << 3 | form))
    }
}

/// The forms of `letter` behind `before`: without a letter behind it that joins
/// it, and with one.
fn forms_behind(before: &Properties, letter: &Properties) -> [LetterForm; 2] {
    use JoiningType::{R, T, U};
    use LetterForm::{Final, Final2, Final3, Initial, Isolated, Medial, Medial2, None};
    if letter.joining_group == JoiningGroup::Alaph {
        return match before.joining_type {
            U => [Isolated, Isolated],
            R if before.joining_group == JoiningGroup::DalathRish => [Final3, Isolated],
            R => [Final2, Isolated],
            _ => [Final, Medial2],
        };
    }
    let joined = joins_on(before) && joins_back(letter);
    match letter.joining_type {
        U | T => [None, None],
        R if joined => [Final, Final],
        R => [Isolated, Isolated],
        _ if joined => [Final, Medial],
        _ => [Isolated, Initial],
    }
}

/// Whether it joins a letter behind it that joins back.
fn joins_on(letter: &Properties) -> bool {
    use JoiningType::{C, D, L};
    matches!(letter.joining_type, C | D | L)
}

/// Whether it joins a letter before it that joins on.
fn joins_back(letter: &Properties) -> bool {
    use JoiningType::{C, D, R};
    matches!(letter.joining_type, C | D | R)
}

/// The kinds of a stretching mark's pieces.
const ONCE: u8 = 1;
const REPEATED: u8 = 2;

/// Tells the pieces that stand behind the lookups of `stch` how to stretch:
/// every second one of a glyph is repeated. O(glyphs).
fn tell_pieces(job: &mut Job) {
    if job.recipe.setting(b"stch").is_none() {
        return;
    }
    let (mut repeated, mut before) = (false, Home::default());
    for place in 0..job.row.len() {
        let home = job.row[place].home;
        if job.row[place].is(history::PIECE) {
            repeated = match home.ligature {
                0 if home.letter < u8::MAX => home.letter % 2 == 1,
                // From the 255th on they have no number of their own, and those
                // of a ligature none at all.
                0 => !repeated,
                _ => home == before && !repeated,
            };
            let kind = if repeated { REPEATED } else { ONCE };
            job.row.set_kind(place, kind, 0);
            // How far it stretches hangs on all that it is laid over.
            job.row
                .notes
                .iter()
                .for_each(|notes| notes.strays.set(true));
        }
        before = home;
    }
}

/// Lays each stretching mark over its text, once the glyphs are placed.
/// O(glyphs + copies).
fn stretch(job: &mut Job) {
    if job.recipe.setting(b"stch").is_none() {
        return;
    }
    // From here on the mark stands before its text, in both directions, and
    // nobody asks the row again.
    let backwards = job.recipe.shaped == Direction::RightToLeft;
    if backwards {
        job.row.turn();
        job.placed.reverse();
    }
    let mut glyphs = take(&mut job.placed);
    let mut start = 0;
    while start < glyphs.len() {
        let text = end_of(start..glyphs.len(), |place| job.row[place].kind != 0);
        if text == start {
            job.placed.push(glyphs[start]);
            start += 1;
            continue;
        }
        let end = end_of(text..glyphs.len(), |place| is_covered(&job.row[place]));
        lay(job, &mut glyphs, start..text, text..end);
        job.placed.extend_from_slice(&glyphs[text..end]);
        job.row.flag(start..end);
        start = end;
    }
    if backwards {
        job.placed.reverse();
    }
}

/// Where the first of `places` stands that doesn't go on. O(places).
fn end_of(mut places: Range<Place>, goes_on: impl Fn(Place) -> bool) -> Place {
    let end = places.end;
    places.find(|&place| !goes_on(place)).unwrap_or(end)
}

/// Whether a mark before the glyph stretches over it.
fn is_covered(record: &Record) -> bool {
    let category = get(record.character).general_category;
    let letter = matches!(category, Lm | Lo | Nd | Nl | No | Sc | Sk | Sm | So);
    record.kind == 0 && (record.hidden != 0 || letter || category.is_mark())
}

/// Puts the pieces of a mark behind the glyphs placed so far, each as often as
/// it takes to cover the text. O(pieces + text + copies).
fn lay(job: &mut Job, glyphs: &mut [ShapedGlyph], pieces: Range<Place>, text: Range<Place>) {
    let there = job.placed.len() + glyphs.len() - pieces.start;
    let advances = job.advances();
    for piece in &mut glyphs[pieces.clone()] {
        piece.x_advance = advance(&advances, piece.glyph, job.work, job.scratch);
    }
    let row = &job.row;
    let of = |kind| (pieces.clone()).filter(move |&place| row[place].kind == kind);
    let width = |place: Place| i64::from(glyphs[place].x_advance);
    let space = text.map(width).sum::<i64>() - of(ONCE).map(width).sum::<i64>();
    let repeated = of(REPEATED).map(width).sum::<i64>();

    let (mut times, mut overlap, mut shift) = (1, 0, 0);
    if space <= repeated {
        shift = (repeated - space) / 2;
    } else if repeated > 0 {
        let wanted = (space + repeated - 1) / repeated;
        let more = (wanted - 1).saturating_mul(of(REPEATED).count() as i64);
        let count = usize::try_from(more).unwrap_or(usize::MAX);
        // Without room for its copies the work is spent (W3), so the marks
        // behind this one are drawn once too.
        if job.work.allows(there.saturating_add(count)) {
            (times, overlap) = (wanted, (wanted * repeated - space) / more);
        }
    }
    // How far the mark has come from its origin.
    let mut edge = -shift;
    for place in pieces {
        let repeats = job.row[place].kind == REPEATED;
        for copy in 0..if repeats { times } else { 1 } {
            let from = edge - if copy > 0 { overlap } else { 0 };
            edge = from + i64::from(glyphs[place].x_advance);
            let left = match job.recipe.shaped {
                Direction::RightToLeft => -edge,
                _ => from,
            };
            job.placed.push(ShapedGlyph {
                x_advance: 0,
                x_offset: left as i32,
                ..glyphs[place]
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::Setting;
    use crate::shape::read::tests::{Drawn, Reading, text};
    use crate::tables::Tag;

    /// A run in a font with `features`, of which the switch of each is the bit of
    /// its number. The letters have no glyphs.
    fn reading(features: &[&[u8; 4]]) -> Reading {
        let mut reading = Reading::new(Shaper::Arabic, "");
        let setting = |(bit, tag): (u32, &&[u8; 4])| Setting {
            tag: Tag::new(tag),
            value: 1,
            switch: 1 << bit,
            entries: 0..0,
        };
        let recipe = &mut reading.recipe;
        (recipe.part, recipe.start) = (&SYRIAC, 0);
        recipe.settings = (0..).zip(features).map(setting).collect();
        recipe.settings.sort_by_key(|setting| setting.tag);
        reading
    }

    #[test]
    fn a_letter_has_the_form_that_its_neighbours_ask_for() {
        // Isolated, Initial, Final, Medial, 2 and 3 for `fin2` and `fin3`, 5
        // for `med2`, and `!` where a break is unsafe. A mark shares the cluster
        // of its letter, and a soft hyphen (AD) doesn't.
        const NAMES: [char; 7] = ['O', 'I', 'F', 'M', '2', '3', '5'];
        #[rustfmt::skip]
        let cases = [
            (Script::Arabic, "", "628 628 627 628", "", "I M! F! O"),
            (Script::Arabic, "", "628 64E 640 20 628", "", "I . F! . O"),
            // The context joins, but only what stands behind it is tied to it.
            (Script::Arabic, "\u{628}\u{64E}", "64E 628 64E AD", "\u{64E}\u{627}", ". M . .!"),
            (Script::Arabic, "\u{628}", "64E 64E", "\u{628}", ". ."),
            // From the fifth mark on, a line that begins with the letter would lose
            // the one before the run.
            (Script::Arabic, "\u{628}\u{64E}", "64E 64E 64E 628", "", ". . . F"),
            (Script::Arabic, "\u{628}\u{64E}", "64E 64E 64E 64E 628", "", ". . . . F!"),
            (Script::Arabic, "\u{20}\u{64E}", "64E 64E 64E 64E 628", "", ". . . . O"),
            (Script::Arabic, "\u{628}\u{200C}", "628", " \u{628}", "O"),
            // Alaph, behind each kind of letter.
            (Script::Syriac, "", "712 710 20 712 710 712", "", "I F! . I 5! O!"),
            (Script::Syriac, "", "715 710 20 715 710 712", "", "O 3 . O O O!"),
            (Script::Syriac, "", "717 710 20 717 710 712", "", "O 2 . O O O!"),
            (Script::Syriac, "", "710 20 710 712", "", "O . O O"),
            (Script::Syriac, "\u{72A}", "710 730 AD", "\u{712}", "O . .!"),
            // A letter that joins only the next one.
            (Script::PhagsPa, "", "A840 A872 A840", "", "O I F!"),
            // Mongolian selectors have the form of what stands before them.
            (Script::Mongolian, "", "1828 180B 180F 1820", "", "I I I F!"),
            (Script::Mongolian, "", "180B 1828 300 180B 1820", "", ". I . . F!"),
            (Script::Nko, "", "7CA 180B 7CA", "", "I . F!"),
        ];
        let mut reading = reading(&FORMS);
        for (script, before, codes, behind, expected) in cases {
            (reading.script, reading.around) = (script, [before, behind]);
            reading.job(&text(codes), |job| {
                forms(job);
                let one = |(record, flag): (&Record, bool)| {
                    let form = (0..7).find(|bit| record.switches == 1 << bit);
                    let form = form.map_or('.', |form: usize| NAMES[form]);
                    let flag = if flag { "!" } else { "" };
                    format!("{form}{flag}")
                };
                let flags = job.row.flags();
                let shown: Vec<String> = job.row.all().iter().zip(flags).map(one).collect();
                assert_eq!(shown.join(" "), expected, "{before}[{codes}]{behind}");
            });
        }
    }

    /// The measure of a run against its script: its letters look like those of
    /// a text that reads the other way.
    #[test]
    fn letters_join_in_a_turned_run_as_in_the_text_turned_round() {
        let (mut straight, mut turned) = (reading(&FORMS), reading(&FORMS).turned());
        // Texts around the run, and each turned round.
        let around = [
            ["", ""],
            ["\u{628}", "\u{628}"],
            ["\u{627}\u{64E}", "\u{627}\u{64E}"],
            ["\u{628}\u{200C}", "\u{200C}\u{628}"],
            ["\u{200D}\u{20}", "\u{20}\u{200D}"],
        ];
        let forms = |reading: &Reading, text: &str| {
            let mut out = Vec::new();
            reading.job(text, |job| {
                forms(job);
                let records = job.row.all().iter();
                out.extend(records.map(|record| (record.character, record.switches)));
            });
            out
        };
        let mut drawn = Drawn(23);
        for (script, sample) in [
            (Script::Arabic, "628 627 631 640 621 20"),
            (Script::Syriac, "710 712 715 717 20"),
            (Script::Mongolian, "1820 1828 A872 20"),
        ] {
            (straight.script, turned.script) = (script, script);
            let letters: Vec<char> = text(sample).chars().collect();
            for _ in 0..1000 {
                // Letters and joiners, and marks, each with the last letter.
                let (mut read, mut parts) = (String::new(), vec![String::new()]);
                let mut letter = 0;
                for _ in 0..1 + drawn.below(12) {
                    let next = match drawn.below(6) {
                        0 => '\u{200C}',
                        1 => '\u{200D}',
                        2 | 3 if letter > 0 => ['\u{64E}', '\u{180B}'][drawn.below(2)],
                        _ => letters[drawn.below(letters.len())],
                    };
                    read.push(next);
                    match next {
                        '\u{64E}' | '\u{180B}' => parts[letter].push(next),
                        '\u{200C}' | '\u{200D}' => parts.push(next.into()),
                        _ => {
                            letter = parts.len();
                            parts.push(next.into());
                        }
                    }
                }
                parts.reverse();
                let other = parts.concat();
                let [before, behind] = [0; 2].map(|_| around[drawn.below(around.len())]);
                turned.around = [before[0], behind[0]];
                straight.around = [behind[1], before[1]];
                let found = forms(&turned, &read);
                let around = turned.around;
                assert_eq!(found, forms(&straight, &other), "{read:?} in {around:?}");
            }
        }
    }

    #[test]
    fn every_second_piece_of_a_glyph_repeats() {
        let pieces = |features: &[&[u8; 4]], split: &dyn Fn(&mut Job)| {
            let mut kinds = String::new();
            reading(features).job("abc", |job| {
                split(job);
                tell_pieces(job);
                kinds.extend(job.row.all().iter().map(|record| record.kind.to_string()));
            });
            kinds
        };
        let split = |job: &mut Job, place, count| {
            assert!(
                job.row
                    .split(place, (0..count).collect::<Vec<u16>>().into_iter())
            );
        };
        let two = |job: &mut Job| {
            split(job, 1, 3);
            split(job, 0, 2);
        };
        assert_eq!(pieces(&[b"stch"], &two), "121210");
        assert_eq!(pieces(&[], &two), "000000");
        // A piece that is split again.
        let again = |job: &mut Job| {
            split(job, 1, 4);
            split(job, 2, 2);
        };
        assert_eq!(pieces(&[b"stch"], &again), "0112120");
        let long = |job: &mut Job| split(job, 1, 400);
        assert_eq!(pieces(&[b"stch"], &long), format!("0{}0", "12".repeat(200)));
        let ligature = |job: &mut Job| {
            let home = Home {
                ligature: 1,
                letter: 0,
                letters: 2,
            };
            job.row.join(&[0, 1], 9, 0, home);
            split(job, 0, 3);
        };
        assert_eq!(pieces(&[b"stch"], &ligature), "1210");
    }
}
