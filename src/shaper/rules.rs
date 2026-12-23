//! The subtables of a lookup at one glyph, whatever their type, and the lookups
//! that a context calls.

use std::ops::Range;

use super::around::Line;
use super::compare::Rules;
use super::position::position;
use super::substitute::substitute;
use super::work::LEVELS;
use super::{Form, Job, Open, Place, Saw, Subtable, Tried, View};
use crate::tables::from;
use crate::tables::layout::coverage;

/// Tries the subtables of the lookup `open` at the glyph at `place`, in order and
/// until one applies: those that `only` numbers from the lookup's first on, or
/// else all. The walk calls it at level 0, and a rule one level below its own.
/// O(subtables × log glyphs), and what those that cover the glyph cost.
pub(super) fn try_at(
    job: &mut Job,
    open: &Open,
    place: Place,
    only: Option<&[u16]>,
    level: u8,
) -> Tried {
    let mut tried = nothing(place);
    // S1, but for a lookup that a rule calls (S3).
    if level == 0 && open.view.passes(&job.row[place]) {
        return tried;
    }
    job.lines.iter_mut().for_each(Line::forget);
    for at in 0..only.map_or(open.subtables.len(), <[u16]>::len) {
        if !job.work.ask(1) {
            break;
        }
        let subtable = (open.subtables).get(only.map_or(at, |only| only[at].into()));
        let glyph = job.row[place].glyph;
        let begins = subtable.and_then(|subtable| begins(open.data, subtable, glyph));
        if let Some((data, index)) = begins
            && job.work.charge(1)
        {
            match apply(job, open, data, index, place, level) {
                Ok(applied) => {
                    let saw = tried.saw.max(applied.saw);
                    tried = Tried { saw, ..applied };
                    break;
                }
                Err(saw) => tried.saw = tried.saw.max(saw),
            }
        }
    }
    tried.matched |= job.work.spent();
    tried
}

/// The report of a try at `place` that nothing came of.
fn nothing(place: Place) -> Tried {
    Tried {
        matched: false,
        saw: Saw::First,
        on: place + 1,
        sum: 0,
    }
}

/// The bytes of `subtable` of `table` from its start on, and the index of `glyph`
/// in its coverage. `None` if it doesn't begin there. O(log glyphs), and O(1)
/// for most glyphs that it doesn't begin at.
pub(super) fn begins<'a>(
    table: &'a [u8],
    subtable: &Subtable,
    glyph: u16,
) -> Option<(&'a [u8], u16)> {
    if subtable.glyphs >> (glyph & 63) & 1 == 0 {
        return None;
    }
    let covered = from(table, subtable.coverage?.get() as usize).ok()?;
    let index = coverage(covered, glyph)?;
    Some((from(table, subtable.at as usize).ok()?, index))
}

/// Tries the subtable `data` of the lookup `open`, whose coverage has the glyph
/// at `place` at `index`. `Err` if the next one is to be asked. An adjustment by
/// 0 is no match, but none is asked behind it (P3). A function of its own, as at
/// most glyphs that a lookup is tried at no subtable begins.
#[inline(never)]
fn apply(
    job: &mut Job,
    open: &Open,
    data: &[u8],
    index: u16,
    place: Place,
    level: u8,
) -> Result<Tried, Saw> {
    let (view, kind) = (&open.view, open.lookup.kind);
    let tried = match (job.entry >= job.recipe.placing, kind) {
        (false, 5 | 6) | (true, 7 | 8) => {
            // The chained one is the even one in both tables.
            let chained = kind.is_multiple_of(2);
            let rules = Rules::context(data, chained, index, job.row[place].glyph);
            context(job, view, rules, place, level)
        }
        // N8.
        (false, 8) if level > 0 => nothing(place),
        (false, _) => substitute(job, view, kind, data, index, place),
        (true, _) => return position(job, view, kind, data, index, place),
    };
    if tried.matched {
        Ok(tried)
    } else {
        Err(tried.saw)
    }
}

/// Uses the first of `rules` that fits at `place` (N1). O(rules), and what
/// those left and the lookups called cost.
fn context(job: &mut Job, view: &View, rules: Rules, place: Place, level: u8) -> Tried {
    let start = job.taken.len();
    let (fit, saw) = rules.first_fit(job, view, place);
    let on = fit.filter(|_| !job.work.spent()).map(|(rule, places)| {
        job.row.took(*places.start(), *places.end());
        call(job, rule.then(), start, level)
    });
    job.taken.truncate(start);
    Tried {
        matched: on.is_some(),
        saw,
        on: on.unwrap_or(place + 1),
        ..nothing(place)
    }
}

/// Runs the lookups that `records` name, each at the glyph that has its position
/// then, and gives the end of the input as they leave it (N3 to N7). The places
/// of positions 0, 1, … stand in [`Job::taken`] from `start` on; they ascend and
/// lie in the row. O(records × positions), and what the lookups cost.
fn call(job: &mut Job, records: &[u8], start: usize, level: u8) -> Place {
    let mut end = job.taken.last().map_or(0, |last| last + 1);
    let inside = job.recipe.entries[usize::from(job.entry)].inside;
    let first = job.taken.get(start).filter(|_| inside);
    let own = first.map(|&first| job.row[first].syllable);
    for record in records.chunks_exact(4) {
        // N9.
        if level == LEVELS || !job.work.ask(1) {
            break;
        }
        let [position, lookup] = [0, 2].map(|at| u16::from_be_bytes([record[at], record[at + 1]]));
        let behind = start + usize::from(position) + 1;
        let Some(&place) = job.taken.get(behind - 1) else {
            continue;
        };
        let before = job.row.len();
        if let Some(open) = job.open(lookup) {
            try_at(job, &open, place, None, level + 1);
        }
        let after = job.row.len();
        let taken = &mut job.taken;
        if after > before {
            // N4.
            let more = after - before;
            taken[behind..].iter_mut().for_each(|later| *later += more);
            taken.splice(behind..behind, place + 1..=place + more);
            end += more;
        } else if after < before {
            // N5.
            let fewer = before - after;
            taken.drain(behind..taken.len().min(behind + fewer));
            taken[behind..].iter_mut().for_each(|later| *later -= fewer);
            end = place.max(end.saturating_sub(fewer));
            // The glyph may have been the last one of the row, or of the
            // syllable that the rule keeps to.
            let (row, last) = (&job.row, job.row.stretch().end);
            let leaves = |later| later >= last || own.is_some_and(|own| row[later].syllable != own);
            taken.pop_if(|later| leaves(*later));
        } else {
            continue;
        }
        job.work.pass((job.taken.len() - start) as u64);
    }
    end
}

/// Whether a ligature or a context that `entries` of `GSUB` lead to takes
/// exactly `glyphs`, whatever it then does and whatever the flags are
/// (`clusters-of-letters.md`, Forms that the font gives a letter). O(subtables ×
/// log glyphs covered + rules for the first glyph).
pub(super) fn has_form(job: &Job, entries: Range<u16>, glyphs: &[u16]) -> Form {
    let mut form = Form::None;
    let (Some(layout), Some((&first, others))) = (job.gsub, glyphs.split_first()) else {
        return form;
    };
    for entry in &job.recipe.entries[entries.start.into()..entries.end.into()] {
        let Some(lookup) = layout.lookups.list.get(usize::from(entry.lookup)) else {
            continue;
        };
        for subtable in layout.lookups.subtables_of(lookup) {
            if form == Form::Alone || !job.work.ask(1) {
                return form;
            }
            let Some((data, index)) = begins(layout.data, subtable, first) else {
                continue;
            };
            let rules = match lookup.kind {
                4 => Rules::ligatures(data, index),
                5 | 6 => Rules::context(data, lookup.kind == 6, index, first),
                _ => break,
            };
            form = form.max(rules.form(job.work, others));
        }
    }
    form
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::shaper::compare::tests::{chain, words};
    use crate::shaper::substitute::tests::{array, glyphs, listing, with_tables};
    use crate::shaper::*;
    use crate::tables::layout::tests::coverage1;

    /// Tries the lookup `number` at the first glyph, as the walk does.
    pub fn try_first(job: &mut Job, number: u16, only: Option<&[u16]>) -> Tried {
        let open = job.open(number).expect("a lookup of the table");
        try_at(job, &open, 0, only, 0)
    }

    /// The type and the flags of a lookup, and its subtables, each with the
    /// glyphs that it begins at.
    pub type Written<'a> = (u8, u16, &'a [(&'a str, Vec<u8>)]);

    /// Calls `then` with a job whose two tables both hold `lookups`, as
    /// [`with_tables`].
    pub fn with(lookups: &[Written], text: &str, work: &Work, then: impl FnOnce(&mut Job)) {
        let (mut data, mut found) = (vec![0; 2], Lookups::default());
        for &(kind, flags, subtables) in lookups {
            let first = found.subtables.len() as u32;
            let mut sieve = Sieve::default();
            for (begins, subtable) in subtables {
                let covered: Vec<u16> = begins.bytes().map(u16::from).collect();
                let glyphs = Sieve::of(covered.iter().copied());
                sieve.add_all(&glyphs);
                let coverage = (data.len() as u32).try_into().ok();
                data.extend(coverage1(&covered));
                let at = data.len() as u32;
                data.extend(subtable);
                found.subtables.push(Subtable {
                    at,
                    coverage,
                    glyphs: glyphs.narrow(),
                });
            }
            found.list.push(Lookup {
                kind,
                flags,
                first,
                count: subtables.len() as u16,
                sieve,
                ..Lookup::default()
            });
        }
        let layout = Layout {
            data: &data,
            lookups: &found,
        };
        with_tables(Some(layout), text, work, then);
    }

    /// A context by glyph with these rules for its only first glyph: the glyphs
    /// behind that, and the records.
    pub fn contexts(rules: &[(&str, &[u16])]) -> Vec<u8> {
        let rule = |&(input, records): &(&str, &[u16])| {
            let mut numbers = vec![input.len() as u16 + 1, records.len() as u16 / 2];
            numbers.extend(input.bytes().map(u16::from));
            numbers.extend(records);
            words(&numbers)
        };
        let rules: Vec<_> = rules.iter().map(rule).collect();
        listing(&[1, 0], &[listing(&[], &rules)])
    }

    /// Adds `more` to its glyphs.
    pub fn delta(more: u16) -> Vec<u8> {
        words(&[1, 0, more])
    }

    #[test]
    fn a_try_goes_through_the_subtables_it_is_given() {
        let subtables = [("ab", delta(1)), ("a", delta(2)), ("c", delta(3))];
        let lookups: [Written; 1] = [(1, 0, &subtables)];
        for (only, becomes) in [
            (None, "b"),
            (Some(&[1, 0][..]), "c"),
            // One that doesn't begin there, and one that isn't.
            (Some(&[2, 7]), "a"),
            (Some(&[]), "a"),
        ] {
            let work = Work::of_run(1);
            with(&lookups, "a", &work, |job| {
                let tried = try_first(job, 0, only);
                assert_eq!(glyphs(job), becomes);
                assert_eq!((tried.matched, tried.on), (becomes != "a", 1));
            });
        }
        let work = Work::of_run(1);
        work.charge(usize::MAX);
        with(&lookups, "a", &work, |job| {
            // What the end of the work cuts off is nothing to learn from.
            assert!(try_first(job, 0, None).matched);
            assert_eq!(glyphs(job), "a");
        });
    }

    #[test]
    fn flags_leave_the_first_glyph_alone_in_a_lookup_that_a_rule_calls() {
        let lookups: [Written; 2] = [
            (1, flag::IGNORE_MARKS, &[("am", delta(1))]),
            (5, 0, &[("m", contexts(&[("", &[0, 0])]))]),
        ];
        let work = Work::of_run(9);
        for (lookup, becomes) in [(0, "m"), (1, "n")] {
            with(&lookups, "m", &work, |job| {
                assert_eq!(try_first(job, lookup, None).matched, lookup == 1);
                assert_eq!(glyphs(job), becomes);
            });
        }
    }

    #[test]
    fn a_rule_that_calls_itself_ends_at_the_last_level() {
        // Each level but the last makes one more a, and calls the next one.
        let more = listing(&[1, 0], &[array(&[97, 97])]);
        let lookups: [Written; 2] = [
            (5, 0, &[("a", contexts(&[("", &[0, 1, 0, 0, 0, 7])]))]),
            (2, 0, &[("a", more)]),
        ];
        let work = Work::of_run(9);
        with(&lookups, "a", &work, |job| {
            let tried = try_first(job, 0, None);
            let glyphs = usize::from(LEVELS) + 1;
            assert_eq!((job.row.len(), tried.on), (glyphs, glyphs));
        });
    }

    #[test]
    fn a_record_finds_no_glyph_of_another_syllable() {
        // The first record deletes the last glyph of the input.
        let lookups: [Written; 3] = [
            (5, 0, &[("a", contexts(&[("b", &[1, 1, 1, 2])]))]),
            (2, 0, &[("b", listing(&[1, 0], &[array(&[])]))]),
            (1, 0, &[("c", delta(1))]),
        ];
        let work = Work::of_run(9);
        for (text, becomes) in [("abc", "ad"), ("ab|c", "ac"), ("ab", "a")] {
            with(&lookups, text, &work, |job| {
                assert_eq!(try_first(job, 0, None).on, 1);
                assert_eq!(glyphs(job), becomes);
            });
        }
    }

    #[test]
    fn contexts_call_the_lookups_of_their_own_table() {
        let lookups: [Written; 3] = [
            (7, 0, &[("a", contexts(&[("b", &[1, 2])]))]),
            (8, 0, &[("a", chain("", "b", "c", &[0, 2]))]),
            // Adds 7 to the advance.
            (1, 0, &[("ab", words(&[1, 0, 4, 7]))]),
        ];
        let work = Work::of_run(9);
        for (lookup, advances) in [(0, [0, 7, 0]), (1, [7, 0, 0])] {
            with(&lookups, "abc", &work, |job| {
                job.entry = job.recipe.placing;
                job.placed = vec![ShapedGlyph::default(); 3];
                let tried = try_first(job, lookup, None);
                assert_eq!((tried.matched, tried.on, tried.sum), (true, 2, 0));
                let found = job.placed.iter().map(|glyph| glyph.x_advance);
                assert!(found.eq(advances));
                assert_eq!(glyphs(job), "abc");
            });
        }
    }

    #[test]
    fn a_form_is_a_rule_that_takes_exactly_these_glyphs() {
        let ligature = listing(&[1, 0], &[listing(&[], &[words(&[120, 3, 98, 99])])]);
        // The class of b behind class 0, and the coverages of a and of b.
        let rule = listing(&[], &[words(&[2, 0, 1])]);
        let mut by_class = listing(&[2, 0, 20], &[rule]);
        by_class.extend(words(&[2, 1, 98, 98, 1]));
        let mut by_coverage = words(&[3, 2, 0, 10, 16]);
        by_coverage.extend([97, 98].map(|glyph| coverage1(&[glyph])).concat());
        let work = Work::of_run(9);
        for (kind, table, flags, forms) in [
            (
                4,
                ligature,
                flag::IGNORE_MARKS,
                [Form::None, Form::None, Form::Alone],
            ),
            (
                5,
                contexts(&[("bc", &[]), ("b", &[0, 0])]),
                0,
                [Form::None, Form::Alone, Form::Alone],
            ),
            (5, by_class, 0, [Form::None, Form::Alone, Form::None]),
            (5, by_coverage, 0, [Form::None, Form::Alone, Form::None]),
            (
                6,
                chain("a", "b", "", &[]),
                0,
                [Form::None, Form::Among, Form::None],
            ),
            (
                6,
                chain("", "b", "c", &[0, 0]),
                0,
                [Form::None, Form::Among, Form::None],
            ),
            (
                6,
                chain("", "b", "", &[0, 0]),
                0,
                [Form::None, Form::Alone, Form::None],
            ),
            // Neither a ligature nor a context.
            (1, delta(1), 0, [Form::None; 3]),
        ] {
            with(&[(kind, flags, &[("a", table)])], "", &work, |job| {
                let taken = [&[97][..], &[97, 98], &[97, 98, 99]];
                assert_eq!(taken.map(|glyphs| has_form(job, 0..1, glyphs)), forms);
                assert_eq!(has_form(job, 0..1, &[98, 97]), Form::None);
                assert_eq!(has_form(job, 0..0, &[97, 98]), Form::None);
                assert_eq!(has_form(job, 0..1, &[]), Form::None);
            });
        }
    }
}
