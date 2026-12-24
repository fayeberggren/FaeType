//! What a subtable of `GSUB` does to the glyph that it begins at, contexts
//! apart.

use std::ops::RangeInclusive;

use super::compare::{Rule, array, listed, number, numbers, table};
use super::row::Row;
use super::work::Work;
use super::{Home, Job, Place, Record, Saw, Tried, history};
use crate::tables::layout::glyph_class;
use crate::tables::word;

/// Tries the subtable `data` of type `kind`, 1 to 3, at the glyph at `place`,
/// which has `index` in the subtable's coverage. `Err` if the next one is to be
/// asked. If the work ends in it, nothing has changed and it hasn't matched.
pub(super) fn substitute(
    job: &mut Job,
    kind: u8,
    data: &[u8],
    index: u16,
    place: Place,
) -> Result<Tried, Saw> {
    let (on, saw) = match kind {
        1 => (single(job, data, index, place), Saw::First),
        2 => (multiple(job, data, index, place), Saw::First),
        // The value of a feature decides, or chance.
        3 => (alternate(job, data, index, place), Saw::More),
        _ => (None, Saw::First),
    };
    let tried = |on| Tried {
        matched: true,
        saw,
        on,
        sum: 0,
    };
    on.map(tried).ok_or(saw)
}

/// Type 1. As all of these, it gives the place where the pass goes on, or
/// `None` if the next subtable is to be tried.
fn single(job: &mut Job, data: &[u8], index: u16, place: Place) -> Option<Place> {
    let glyph = match word(data, 0)? {
        1 => job.row[place].glyph.wrapping_add(word(data, 4)?),
        2 => number(array(data, 4), index.into())?,
        _ => return None,
    };
    job.row.change(place, glyph);
    Some(place + 1)
}

/// Type 2 (R4). O(pieces).
fn multiple(job: &mut Job, data: &[u8], index: u16, place: Place) -> Option<Place> {
    let sequence = match number(array(data, 4), index.into())? {
        0 => &[0; 2],
        offset => table(data, offset),
    };
    let size = 2 * usize::from(word(sequence, 0)?);
    let pieces = numbers(sequence.get(2..2 + size)?);
    let on = place + pieces.len();
    job.row.split(place, pieces).then_some(on)
}

/// Type 3 (R3). O(choices), and for one drawn at random O(glyphs) in a pass.
fn alternate(job: &mut Job, data: &[u8], index: u16, place: Place) -> Option<Place> {
    let entry = &job.recipe.entries[usize::from(job.entry)];
    let choices = &job.recipe.choices[usize::from(entry.choices.start)..entry.choices.end.into()];
    let record = &job.row[place];
    let choice = choices.iter().find(|choice| record.has_on(choice.switch));
    let alternates = array(listed(data, 4, index), 0);
    let at = match choice.map_or(Some(1), |choice| choice.alternate) {
        Some(alternate) => alternate as usize,
        None if alternates.is_empty() => return None,
        None => {
            job.drawn = job.drawn.wrapping_mul(48_271) % 0x7FFF_FFFF;
            job.row.flag(0..job.row.len());
            job.drawn as usize % (alternates.len() / 2) + 1
        }
    };
    let glyph = number(alternates, at.checked_sub(1)?)?;
    job.row.change(place, glyph);
    Some(place + 1)
}

/// Type 4 (R5, L1), by a `rule` that fits. Its glyphs stand in [`Job::taken`] from
/// `start` on. O(glyphs from the first part to the last).
pub(super) fn ligate(job: &mut Job, rule: &Rule, start: usize) -> Option<Place> {
    let glyph = word(rule.then(), 0)?;
    let parts = &job.taken[start..];
    join(&mut job.row, parts, glyph, job.work);
    Some(parts.last()? + 2 - parts.len())
}

/// Makes the glyphs at `parts` one, and says to which letters those between and
/// behind them belong (L2, L6). O(from the first part to the last + glyphs at
/// home behind it).
fn join(row: &mut Row, parts: &[Place], glyph: u16, work: &Work) {
    let &[first, .., last] = parts else {
        // L7.
        return parts.iter().for_each(|&place| row.change(place, glyph));
    };
    let old = row[first];
    let base = u16::from(old.class) == glyph_class::BASE;
    let marks = parts[1..].iter().all(|&place| row[place].is_mark());
    // Behind the last part, those at home in the same ligature or in it. Where only
    // marks are taken all homes stay.
    let home = row[last].home.ligature;
    let behind = (last + 1..row.len()).take_while(|&place| {
        let other = row[place].home;
        !(marks && old.is_mark()) && other.is_home() && other.ligature == home
    });
    let end = last + 1 + behind.count();
    work.ask(end - first);

    if marks && (base || old.is_mark()) {
        (last + 1..end).for_each(|place| row.set_home(place, Home::default()));
        return row.join(parts, glyph, old.class, old.home);
    }
    let ligature = row.number_ligature();
    let mut letters = 0;
    for (at, &part) in parts.iter().enumerate() {
        let own = letters_of(&row[part], at == 0);
        for place in part + 1..parts.get(at + 1).copied().unwrap_or(end) {
            // Its letter in the part, or the part's last one.
            let letter = match usize::from(row[place].home.letter) {
                letter if (1..=own).contains(&letter) => letter,
                _ => own,
            };
            let home = Home {
                ligature,
                letter: (letters + letter).min(255) as u8,
                letters: 0,
            };
            row.set_home(place, home);
        }
        letters += own;
    }
    let home = Home {
        ligature,
        letter: 0,
        letters: letters.min(255) as u8,
    };
    row.join(parts, glyph, glyph_class::LIGATURE as u8, home);
}

/// How many letters a part brings to its ligature (L6).
fn letters_of(part: &Record, first: bool) -> usize {
    let ligature = u16::from(part.class) == glyph_class::LIGATURE;
    match part.home {
        home if home.is_ligature() && ligature => home.letters.into(),
        home if !first && part.is(history::PIECE) && home.letter > 0 => 0,
        _ => 1,
    }
}

/// Type 8 (R6), by a `rule` that fits, which looked at these `places`. O(1).
pub(super) fn replace(
    job: &mut Job,
    rule: &Rule,
    index: u16,
    place: Place,
    places: RangeInclusive<Place>,
) -> Option<Place> {
    let glyph = number(rule.then(), index.into())?;
    job.row.took(*places.start(), *places.end());
    job.row.change(place, glyph);
    Some(place + 1)
}

#[cfg(test)]
pub(super) mod tests {
    use super::substitute;
    use crate::shape::rules::{self, tests::with};
    use crate::shape::*;
    use crate::tables::tests::Bytes;
    use crate::test_fonts::bundled;

    /// Calls `then` with a job whose row has a glyph for each byte of `text`: m
    /// to p are marks, `+` is a ZWJ, and all else is a base. A `|` begins a new
    /// syllable. The entry at work keeps to syllables, steps over a ZWJ and draws
    /// alternates.
    pub fn at_work(text: &str, work: &Work, then: impl FnOnce(&mut Job)) {
        with_tables(None, text, work, then);
    }

    /// As [`at_work`], with `table` as both tables.
    pub fn with_tables(table: Option<&[u8]>, text: &str, work: &Work, then: impl FnOnce(&mut Job)) {
        let instance = FaceInstance::new(bundled()[2].clone(), &[]);
        let run = Run {
            text: "",
            range: 0..0,
            script: Script::Latin,
            language: "",
            direction: Direction::LeftToRight,
            size: 0,
        };
        let entry = Entry {
            input: hidden::ZWJ,
            around: hidden::ZWJ,
            inside: true,
            choices: 0..1,
            ..Entry::default()
        };
        let recipe = Recipe {
            entries: vec![entry.clone(), entry],
            choices: vec![Choice {
                switch: 0,
                alternate: None,
            }],
            ..crate::shape::tests::recipe()
        };
        let (checked, mut scratch) = (Checked::default(), Scratch::default());
        let mut job = Job::new(&instance, &run, &[], &checked, &recipe, work, &mut scratch);
        let layout = |positions| table.map(|data| Layout { data, positions });
        (job.gsub, job.gpos) = (layout(false), layout(true));
        let mut syllable = 0;
        for (at, byte) in text.bytes().enumerate() {
            if byte == b'|' {
                syllable += 1;
                continue;
            }
            job.row.push(Record {
                cluster: at as u32,
                syllable,
                glyph: byte.into(),
                class: match byte {
                    b'm'..=b'p' => glyph_class::MARK as u8,
                    _ => glyph_class::BASE as u8,
                },
                hidden: if byte == b'+' { hidden::ZWJ } else { 0 },
                ..Record::default()
            });
        }
        then(&mut job);
    }

    /// What a lookup with `flags` sees as its input.
    pub fn input<'a>(job: &Job<'a>, flags: u16) -> View<'a> {
        job.input(flags, 0)
    }

    /// As [`rules::tests::try_first`], at `place`.
    fn try_at_place(job: &mut Job, number: u16, place: Place) -> Tried {
        let layout = job.layout().expect("a table");
        let lookup = layout.lookup(number).expect("a lookup of the table");
        let open = job.open(lookup.flags, lookup.mark_set).expect("a table");
        rules::try_at(job, &open, lookup.subtables().flatten(), place, 0)
    }

    /// `numbers` behind their count.
    pub fn array(numbers: &[u16]) -> Vec<u8> {
        let mut out = Bytes::default();
        out.u16(numbers.len() as u16);
        numbers.iter().for_each(|&number| {
            out.u16(number);
        });
        out.0
    }

    /// The offsets of `tables` from the start of a subtable whose own numbers are
    /// `head`, and then the tables.
    pub fn listing(head: &[u16], tables: &[Vec<u8>]) -> Vec<u8> {
        let mut out = Bytes::default();
        head.iter().for_each(|&number| {
            out.u16(number);
        });
        out.u16(tables.len() as u16);
        let mut at = out.len() + 2 * tables.len();
        for table in tables {
            out.u16(at as u16);
            at += table.len();
        }
        tables.iter().for_each(|table| {
            out.bytes(table);
        });
        out.0
    }

    /// The ligatures of one glyph, each with the parts behind the first and a
    /// digit for what it becomes.
    pub fn ligatures(rules: &[(&str, u8)]) -> Vec<u8> {
        let ligature = |&(parts, becomes): &(&str, u8)| {
            let mut out = Bytes::default();
            out.u16(becomes.into()).u16(parts.len() as u16 + 1);
            parts.bytes().for_each(|part| {
                out.u16(part.into());
            });
            out.0
        };
        let rules: Vec<_> = rules.iter().map(ligature).collect();
        listing(&[1, 0], &[listing(&[], &rules)])
    }

    pub fn glyphs(job: &Job) -> String {
        let glyph = |place| char::from(job.row[place].glyph as u8);
        (0..job.row.len()).map(glyph).collect()
    }

    #[test]
    fn a_try_says_how_far_it_looked() {
        let work = Work::of_run(9);
        let set = ligatures(&[("bc", b'1'), ("d", b'2')]);
        let alone = ligatures(&[("", b'1')]);
        for (text, set, flags, expected) in [
            // The next glyph or the end of the row refuses every rule.
            ("ax", &set, 0, (false, Saw::Next)),
            ("a", &set, 0, (false, Saw::Next)),
            // So does that of the syllable, which `|` stands for.
            ("a|b", &set, 0, (false, Saw::Next)),
            // A third glyph, or that there is none; one stepped over; a joiner
            // that a rule may step over.
            ("abx", &set, 0, (false, Saw::More)),
            ("ab", &set, 0, (false, Saw::More)),
            ("amx", &set, flag::IGNORE_MARKS, (false, Saw::More)),
            ("am", &set, flag::IGNORE_MARKS, (false, Saw::More)),
            ("a+x", &set, 0, (false, Saw::More)),
            ("ad", &set, 0, (true, Saw::More)),
            ("ax", &alone, 0, (true, Saw::First)),
        ] {
            with(&[(4, flags, &[("a", set.clone())])], text, &work, |job| {
                let tried = try_at_place(job, 0, 0);
                assert_eq!((tried.matched, tried.saw), expected, "{text}");
            });
        }
    }

    #[test]
    fn the_pass_goes_on_behind_what_was_taken_or_made() {
        let work = Work::of_run(9);
        let set = ligatures(&[("bc", b'1'), ("", b'2')]);
        let pieces = |glyphs: &[u16]| listing(&[1, 0], &[array(glyphs)]);
        for (kind, table, text, becomes, on) in [
            (
                1,
                [1u16, 0, 1].map(u16::to_be_bytes).concat(),
                "aa",
                "ba",
                1,
            ),
            (2, pieces(&[49, 50, 51]), "ab", "123b", 3),
            (2, pieces(&[]), "ab", "b", 0),
            (2, pieces(&[49]), "ab", "1b", 1),
            // The marks stepped over stand behind the ligature.
            (4, set.clone(), "ambncd", "1mnd", 3),
            (4, set.clone(), "ambnd", "2mbnd", 1),
        ] {
            with(
                &[(kind, flag::IGNORE_MARKS, &[("a", table)])],
                text,
                &work,
                |job| {
                    let tried = try_at_place(job, 0, 0);
                    assert!(tried.matched);
                    assert_eq!((glyphs(job).as_str(), tried.on), (becomes, on), "{text}");
                    assert!(job.taken.is_empty());
                },
            );
        }
    }

    #[test]
    fn a_ligature_tells_its_letters_apart_up_to_the_255th() {
        // L8.
        let work = Work::of_run(600);
        let set = ligatures(&[(&"a".repeat(299), b'1')]);
        with(
            &[(4, flag::IGNORE_MARKS, &[("a", set)])],
            &"am".repeat(300),
            &work,
            |job| {
                assert!(try_at_place(job, 0, 0).matched);
                let home = |place: Place| job.row[place].home;
                assert_eq!((home(0).letters, home(0).letter), (255, 0));
                for place in 1..300 {
                    let expected = (home(0).ligature, place.min(255) as u8, 0);
                    let home = home(place);
                    assert_eq!((home.ligature, home.letter, home.letters), expected);
                }
                // The mark behind the last part has none.
                assert_eq!((job.row.len(), home(300)), (301, Home::default()));
            },
        );
    }

    #[test]
    fn a_long_set_costs_one_look_at_each_ligature() {
        let glyphs: Vec<String> = (33..127).map(|byte| char::from(byte).into()).collect();
        let rules: Vec<_> = glyphs
            .iter()
            .flat_map(|part| [(part.as_str(), b'1'); 10])
            .collect();
        let set = ligatures(&rules);
        let work = Work::of_run(2);
        with(&[(4, 0, &[("a", set)])], "a ", &work, |job| {
            let before = work.left();
            assert!(!try_at_place(job, 0, 0).matched);
            // One question a ligature, and what it costs to begin the subtable at all.
            assert_eq!((before - work.left()) / 4, rules.len() as u64 + 5);
        });
    }

    #[test]
    fn a_ligature_is_charged_for_what_is_at_home_behind_it() {
        let set = ligatures(&[("b", b'1')]);
        let work = Work::of_run(9);
        let cost = |marks: usize| {
            let mut cost = 0;
            let text = format!("ab{}", "m".repeat(marks));
            with(
                &[(4, flag::IGNORE_MARKS, &[("a", set.clone())])],
                &text,
                &work,
                |job| {
                    let home = |letter, letters| Home {
                        ligature: 1,
                        letter,
                        letters,
                    };
                    job.row.set_home(1, home(0, 2));
                    (0..marks).for_each(|mark| job.row.set_home(2 + mark, home(1, 0)));
                    let before = work.left();
                    assert!(try_at_place(job, 0, 0).matched);
                    assert_eq!(job.row[marks].home.letter, 2);
                    cost = (before - work.left()) / 4;
                },
            );
            cost
        };
        assert_eq!(cost(1000) - cost(10), 990);
    }

    #[test]
    fn marks_that_become_one_cost_nothing_for_those_behind_them() {
        // Two marks at a time of as many as lie in one ligature.
        let set = ligatures(&[("m", b'1')]);
        let cost = |marks: usize| {
            let work = Work::of_run(marks);
            let mut cost = 0;
            with(
                &[(4, 0, &[("m", set.clone())])],
                &"m".repeat(marks),
                &work,
                |job| {
                    let home = Home {
                        ligature: 1,
                        letter: 1,
                        letters: 0,
                    };
                    (0..marks).for_each(|mark| job.row.set_home(mark, home));
                    let before = work.left();
                    (0..marks / 2).for_each(|place| {
                        assert!(try_at_place(job, 0, place).matched);
                    });
                    assert_eq!(glyphs(job), "1".repeat(marks / 2));
                    assert!((0..marks / 2).all(|place| job.row[place].home == home));
                    cost = before - work.left();
                },
            );
            cost
        };
        assert!(cost(1000) < 11 * cost(100));
    }

    #[test]
    fn a_run_whose_work_is_spent_stays_as_it_is() {
        let set = ligatures(&[("b", b'1')]);
        for left in 0..80 {
            let work = Work::of_run(2);
            work.pass(work.left() - left);
            with(&[(4, 0, &[("a", set.clone())])], "ab", &work, |job| {
                // What the end of the work cuts off counts as a match too.
                assert!(try_at_place(job, 0, 0).matched);
                assert_eq!(glyphs(job), if left > 29 { "1" } else { "ab" });
            });
        }
    }

    #[test]
    fn a_run_draws_its_alternates_in_linear_time() {
        let set = listing(&[1, 0], &[array(&[49, 50, 51])]);
        let work = Work::of_run(10_000);
        at_work(&"a".repeat(10_000), &work, |job| {
            let before = work.left();
            for place in 0..10_000 {
                let tried = substitute(job, 3, &set, 0, place).expect("a match");
                assert!(tried.saw == Saw::More);
                // Each draw flags the whole run.
            }
            assert!((before - work.left()) / 16 < 30_000);
            assert!(glyphs(job).starts_with("211111331"));
            assert!(job.row.flags()[1..].iter().all(|&flag| flag));
        });
    }
}
