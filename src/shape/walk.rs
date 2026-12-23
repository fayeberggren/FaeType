//! The walk: a run's entries and steps in their order, each entry from one end
//! of the row to the other.

use std::ops::Range;

use super::held::{add_sums, learn, mark};
use super::recipe::settle;
use super::row::{ASK, Row};
use super::rules::try_at;
use super::syllable::cut;
use super::work::SYLLABLE;
use super::{Job, Open, Place, Step};

/// All that happens between reading and placing: the cut into syllables, the
/// steps and settings before every lookup, and the entries of `GSUB` with the
/// steps between them. The steps run even when the work is spent.
pub(super) fn substitutions(job: &mut Job) {
    let recipe = job.recipe;
    if let Some(automaton) = recipe.part.automaton {
        let turned = job.run.direction != recipe.shaped;
        for syllable in cut(&mut job.row, automaton, SYLLABLE, turned) {
            job.row.flag(syllable.start..syllable.end);
        }
    }
    let [before, behind] = recipe.part.first;
    before.iter().for_each(|step| step(job));
    settle(job);
    behind.iter().for_each(|step| step(job));

    let (steps, units) = (&recipe.steps[..], &recipe.units);
    if units.is_empty() {
        return stages(job, 0..recipe.placing, steps);
    }
    let (ahead, steps) = steps.split_at(steps.partition_point(|step| step.0 < units.start));
    let (within, rest) = steps.split_at(steps.partition_point(|step| step.0 <= units.end));
    stages(job, 0..units.start, ahead);
    let mut start = 0;
    while start < job.row.len() {
        job.row.narrow(start..end_of_unit(&job.row, start));
        stages(job, units.clone(), within);
        start = job.row.stretch().end;
    }
    job.row.widen();
    stages(job, units.end..recipe.placing, rest);
}

/// Where the unit that begins at `start` ends: a syllable, with those behind it
/// that share a cluster with it. O(its glyphs).
fn end_of_unit(row: &Row, start: Place) -> Place {
    let begins = |place: &Place| {
        let (before, place) = (place - 1, *place);
        row[before].syllable != row[place].syllable && row.cluster(before) != row.cluster(place)
    };
    (start + 1..row.len()).find(begins).unwrap_or(row.len())
}

/// Walks through `entries` and takes each of `steps` before the entry of its
/// number, the last ones behind them all.
fn stages(job: &mut Job, entries: Range<u16>, steps: &[(u16, Step)]) {
    let mut start = entries.start;
    for &(end, step) in steps {
        walk(job, start..end);
        step(job);
        start = end;
    }
    walk(job, start..entries.end);
}

/// Tries each of `entries` in turn at every glyph of the row's stretch where it
/// may act: from the first to the last, but a reverse chain from the last to the
/// first (S1). Once the work is spent, it does nothing (W3). O(entries), O(glyphs)
/// for every 64 of them and for each that may act somewhere, and what it costs
/// there.
pub(super) fn walk(job: &mut Job, entries: Range<u16>) {
    if job.held.is_none() {
        for number in entries {
            if may_begin(job, number) {
                pass(job, number);
            }
        }
        return;
    }
    let (mut start, end) = (u32::from(entries.start), u32::from(entries.end));
    while start < end && !job.work.spent() {
        let (word, next) = (start / 64, end.min((start / 64 + 1) * 64));
        let mut left = u64::MAX << (start % 64) & u64::MAX >> (63 - (next - 1) % 64);
        let mut marked = mark(job, word as usize);
        if start == u32::from(job.recipe.placing) {
            add_sums(job, job.row.stretch());
        }
        while marked & left != 0 {
            let number = (marked & left).trailing_zeros();
            let entry = (64 * word + number) as u16;
            // All are marked for a glyph of which nothing is known.
            if marked != ASK || may_begin(job, entry) {
                pass(job, entry);
            }
            left &= !1 << number;
            if left != 0 && job.row.has_changed() {
                // A later one may only now have something to do.
                marked = mark(job, word as usize);
            }
        }
        start = next;
    }
}

/// Whether entry `number` may begin at one of the stretch's glyphs, by the sieves
/// alone. O(1), but as [`Row::may_hold`].
fn may_begin(job: &mut Job, number: u16) -> bool {
    job.entry = number;
    let lookup = job.lookup(job.recipe.entries[usize::from(number)].lookup);
    let begins = lookup.is_some_and(|(_, lookup)| job.row.may_hold(&lookup.sieve));
    if !begins {
        job.work.pass(1);
    }
    begins
}

/// Tries entry `number` where the marks say that it may act, or at every glyph
/// if there is no box to mark them by.
#[inline(always)]
fn pass(job: &mut Job, number: u16) {
    job.entry = number;
    let entry = &job.recipe.entries[usize::from(number)];
    let Some(open) = job.open(entry.lookup) else {
        return;
    };
    if !job.work.pass(16 + job.row.stretch().len() as u64) {
        return;
    }
    let (bit, learns) = (1 << (number % 64), job.held.is_some());
    if open.lookup.kind == 8 && number < job.recipe.placing {
        for place in job.row.stretch().rev() {
            if job.row.mark_at(place) & bit != 0 {
                go_on(job, &open, place, learns);
            }
        }
    } else if learns {
        let mut place = job.row.stretch().start;
        while place < job.row.stretch().end {
            place = match job.row.mark_at(place) & bit {
                0 => place + 1,
                _ => go_on(job, &open, place, true),
            };
        }
    } else {
        let mut place = job.row.stretch().start;
        while place < job.row.stretch().end {
            place = go_on(job, &open, place, false);
        }
    }
    job.row.forget_passed();
}

/// Tries the entry at work, which has the lookup `open`, at `place` if it may
/// begin there, and has the box learn from that if it `learns`. Where its pass
/// goes on.
#[inline(always)]
fn go_on(job: &mut Job, open: &Open, place: Place, learns: bool) -> Place {
    let record = &job.row[place];
    if !open.view.is_on(record) || !open.lookup.sieve.may_hold(record.glyph) {
        return place + 1;
    }
    let tried = try_at(job, open, place, None, 0);
    if learns {
        learn(job, open, place, &tried);
    }
    if tried.matched { tried.on } else { place + 1 }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::shape::compare::tests::words;
    use crate::shape::rules::tests::{Written, contexts, delta, with};
    use crate::shape::substitute::tests::{array, glyphs, ligatures, listing};
    use crate::shape::syllable::tables::khmer;
    use crate::shape::work::Work;
    use crate::shape::*;

    /// A recipe with an entry of `GSUB` for each lookup, on by these switches.
    /// The first `inside` keep to syllables.
    fn recipe(switches: &[u32], inside: u16, steps: &[(u16, Step)]) -> Recipe {
        let entries = (0..).zip(switches).map(|(lookup, &switches)| Entry {
            lookup,
            switches,
            input: hidden::ZWJ,
            around: hidden::ZWJ,
            inside: lookup < inside,
            choices: 0..0,
        });
        Recipe {
            entries: entries.collect(),
            placing: switches.len() as u16,
            units: 0..inside,
            steps: steps.to_vec(),
            ..crate::shape::tests::recipe()
        }
    }

    /// A job borrows its recipe for longer than a test can.
    fn keep<T>(thing: T) -> &'static T {
        Box::leak(Box::new(thing))
    }

    fn records(job: &Job) -> Vec<Record> {
        (0..job.row.len()).map(|place| job.row[place]).collect()
    }

    #[test]
    fn an_entry_goes_on_behind_what_it_took_where_it_is_on() {
        let double = listing(&[1, 0], &[array(&[97, 97])]);
        let lookups: [Written; 3] = [
            (4, 0, &[("a", ligatures(&[("a", b'b')]))]),
            (2, 0, &[("a", double)]),
            (1, flag::IGNORE_MARKS, &[("m", delta(1)), ("ab", delta(1))]),
        ];
        let work = Work::of_run(9);
        // With switch 1 the first glyph is left out.
        for (entry, switches, becomes) in [
            (0, 0, "bamb"),
            (0, 1, "abmb"),
            (1, 0, "aaaaaamb"),
            (1, 1, "aaaaamb"),
            (2, 0, "bbbmc"),
            (2, 1, "abbmc"),
        ] {
            with(&lookups, "aaamb", &work, |job| {
                job.recipe = keep(recipe(&[switches; 3], 0, &[]));
                (1..5).for_each(|place| job.row.switch(place, 0, 1));
                walk(job, entry..entry + 1);
                assert_eq!(glyphs(job), becomes);
            });
        }
        // Behind `placing` the lookups are those of `GPOS`. This one adds 7.
        let lookups = [(1, 0, &[("ab", words(&[1, 0, 4, 7]))][..])];
        with(&lookups, "aaamb", &work, |job| {
            job.recipe = keep(Recipe {
                placing: 0,
                ..recipe(&[1], 0, &[])
            });
            (1..5).for_each(|place| job.row.switch(place, 0, 1));
            job.placed = vec![ShapedGlyph::default(); 5];
            walk(job, 0..1);
            let advances = job.placed.iter().map(|glyph| glyph.x_advance);
            assert_eq!(advances.collect::<Vec<_>>(), [0, 7, 7, 0, 7]);
        });
    }

    /// Notes where the row's stretch lies and what its first glyph is.
    fn note(job: &mut Job) {
        let places = job.row.stretch();
        job.placed.push(ShapedGlyph {
            glyph: job.row[places.start].glyph,
            x_advance: places.start as i32,
            y_advance: places.end as i32,
            ..ShapedGlyph::default()
        });
    }

    #[test]
    fn steps_stand_before_the_entry_of_their_number_in_each_unit() {
        let lookups: [Written; 2] = [(1, 0, &[("a", delta(1))]), (1, 0, &[("b", delta(1))])];
        let steps: [(u16, Step); 3] = [(0, note), (1, note), (2, note)];
        let work = Work::of_run(9);
        let units = [
            ('a', 0, 1),
            ('b', 0, 1),
            ('a', 1, 3),
            ('b', 1, 3),
            ('b', 3, 4),
            ('b', 3, 4),
        ];
        let whole = ('c', 0, 4);
        for (inside, share, noted) in [
            (1, false, [&units[..], &[whole]].concat()),
            // Two syllables that share a cluster are one unit.
            (
                1,
                true,
                vec![('a', 0, 3), ('b', 0, 3), units[4], units[5], whole],
            ),
            (0, false, vec![('a', 0, 4), ('b', 0, 4), whole]),
        ] {
            with(&lookups, "a|ab|b", &work, |job| {
                job.recipe = keep(recipe(&[0; 2], inside, &steps));
                if share {
                    job.row.one_cluster(0..2);
                }
                substitutions(job);
                let of =
                    |its: &ShapedGlyph| (its.glyph as u8 as char, its.x_advance, its.y_advance);
                assert_eq!(job.placed.iter().map(of).collect::<Vec<_>>(), noted);
                assert_eq!((glyphs(job).as_str(), job.row.stretch()), ("cccc", 0..4));
            });
        }
    }

    #[test]
    fn a_run_is_cut_before_its_first_steps_and_the_ranges_stand_between_them() {
        fn every(job: &mut Job) {
            assert_eq!(job.row[2].syllable, 1);
            (0..4).for_each(|place| job.row.switch(place, 0, 0b001));
        }
        fn where_on(job: &mut Job) {
            let on = |place: &Place| job.row[*place].switches & 0b001 != 0;
            let on: Vec<Place> = (0..4).filter(on).collect();
            on.iter().for_each(|&place| job.row.switch(place, 0, 0b100));
        }
        static PART: Part = Part {
            automaton: Some(&khmer::AUTOMATON),
            first: [&[every], &[where_on]],
            ..recipe::plain(Shaper::Khmer)
        };
        let work = Work::of_run(4);
        with(&[], "abab", &work, |job| {
            job.recipe = keep(Recipe {
                part: &PART,
                ..recipe(&[], 0, &[])
            });
            // `half` has the switches 1 and 2.
            job.features = keep([Feature {
                range: Some(1..2),
                ..Feature::new(b"half", 0)
            }]);
            for (place, kind) in [khmer::kind::CONSONANT, khmer::kind::RIGHT]
                .iter()
                .cycle()
                .take(4)
                .enumerate()
            {
                job.row.set_kind(place, *kind, 0);
            }
            substitutions(job);
            let shown = |(its, flag): (&Record, bool)| (its.syllable, its.switches, flag);
            let shown = records(job)
                .iter()
                .zip(job.row.flags())
                .map(shown)
                .collect::<Vec<_>>();
            assert_eq!(
                shown,
                [
                    (0, 0b101, false),
                    (0, 0, true),
                    (1, 0b101, false),
                    (1, 0b101, true)
                ]
            );
        });
    }

    #[test]
    fn without_work_left_the_steps_still_run() {
        let lookups: [Written; 1] = [(1, 0, &[("a", delta(1))])];
        let work = Work::of_run(2);
        work.charge(usize::MAX);
        with(&lookups, "a|a", &work, |job| {
            job.recipe = keep(recipe(&[0], 1, &[(0, note), (1, note)]));
            substitutions(job);
            assert_eq!((glyphs(job).as_str(), job.placed.len()), ("aa", 4));
        });
        // A pass is work, also where the entry is off. One look at the row tells
        // that no glyph of it begins the lookup.
        let many = vec![lookups[0]; 1000];
        for (text, cost) in [("a".repeat(999), 999 + 16), ("b".repeat(999), 1)] {
            let work = Work::of_run(0);
            with(&many, &text, &work, |job| {
                job.recipe = keep(recipe(&[1; 1000], 0, &[]));
                let before = work.left();
                walk(job, 0..1000);
                assert_eq!(before.saturating_sub(1000 * cost), work.left());
                assert_eq!(glyphs(job), text);
            });
        }
    }

    /// Turns the glyphs of each syllable round by one place.
    fn turn(job: &mut Job) {
        let places = job.row.stretch();
        let mut start = places.start;
        while start < places.end {
            let own = |place: &Place| job.row[*place].syllable == job.row[start].syllable;
            let end = start + (start..places.end).take_while(own).count();
            job.row.rotate(start..end, 1);
            start = end;
        }
    }

    /// A lookup that begins at one glyph, and can call any of `count`.
    fn any_lookup(
        below: &mut impl FnMut(usize) -> usize,
        count: usize,
    ) -> (u8, u16, [(&'static str, Vec<u8>); 1]) {
        let sequence = [&[][..], &[98], &[97, 98], &[99, 109, 97]][below(4)];
        let parts = ["a", "b", "c", "m", "bb", "ca"][below(6)];
        let records = [2, count, 2, count].map(|end| below(end) as u16);
        let (kind, subtable) = match below(5) {
            0 => (1, delta(1 + below(2) as u16)),
            1 => (2, listing(&[1, 0], &[array(sequence)])),
            2 | 3 => (4, ligatures(&[(parts, b'a' + below(3) as u8)])),
            _ => (5, contexts(&[(parts, &records)])),
        };
        let flags = [0, 0, flag::IGNORE_MARKS][below(3)];
        (kind, flags, [(["a", "b", "c"][below(3)], subtable)])
    }

    #[test]
    fn syllable_by_syllable_a_run_comes_out_as_entry_by_entry() {
        let mut random = 0x9E37_79B9_7F4A_7C15_u64;
        let mut below = |end: usize| {
            random ^= random << 13;
            random ^= random >> 7;
            random ^= random << 17;
            (random % end as u64) as usize
        };
        let mut compared = 0;
        for _ in 0..20_000 {
            let count = 1 + below(5);
            let own: Vec<_> = (0..count).map(|_| any_lookup(&mut below, count)).collect();
            let lookups: Vec<Written> = own.iter().map(|its| (its.0, its.1, &its.2[..])).collect();
            let text: String = (0..1 + below(12))
                .flat_map(|_| [["", "", "|"][below(3)], ["a", "b", "c", "m", "+"][below(5)]])
                .collect();
            let glyphs = text.replace('|', "").len();
            let on: Vec<u32> = (0..glyphs).map(|_| below(4) as u32).collect();
            let start = below(glyphs);
            let joined = start..start + 1 + below(glyphs - start);
            let switches: Vec<u32> = (0..count).map(|_| [0, 0, 1, 2][below(4)]).collect();
            let turns = (0..=count as u16).filter(|_| below(4) == 0);
            let steps: Vec<(u16, Step)> = turns.map(|number| (number, turn as Step)).collect();
            let inside = 1 + below(count) as u16;

            // Unless the work ends, which it does at another place.
            let run = |units| {
                let work = Work::of_run(0);
                let (mut out, mut flags) = (Vec::new(), Vec::new());
                with(&lookups, &text, &work, |job| {
                    job.recipe = keep(Recipe {
                        units,
                        ..recipe(&switches, inside, &steps)
                    });
                    (0..glyphs).for_each(|place| job.row.switch(place, 0, on[place]));
                    job.row.one_cluster(joined.clone());
                    let mut start = 0;
                    for syllable in records(job).chunk_by(|a, b| a.syllable == b.syllable) {
                        job.row.flag(start..start + syllable.len());
                        start += syllable.len();
                    }
                    substitutions(job);
                    out = records(job);
                    flags = job.row.flags();
                });
                // Which number a ligature has doesn't matter.
                let mut numbers = HashMap::from([(0, 0)]);
                for record in &mut out {
                    let next = numbers.len() as u16;
                    let number = numbers.entry(record.home.ligature).or_insert(next);
                    record.home.ligature = *number;
                }
                (!work.spent()).then_some((out, flags))
            };
            if let (Some(whole), Some(units)) = (run(0..0), run(0..inside)) {
                assert_eq!(whole, units, "{text} {lookups:?}");
                compared += 1;
            }
        }
        assert!(compared > 19_000, "{compared}");
    }
}
