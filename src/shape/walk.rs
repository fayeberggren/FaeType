//! The walk: a run's entries and steps in their order, each entry from one end
//! of the row to the other.

use std::ops::Range;

use super::held::{add_sums, learn, mark};
use super::notes::stand;
use super::recipe::settle;
use super::row::ASK;
use super::rules::try_at;
use super::syllable::cut;
use super::work::SYLLABLE;
use super::{Entry, Job, Open, Place, Tried};

/// All that happens between reading and placing: the cut into syllables, the
/// steps and settings before every lookup, and the entries of `GSUB` with the
/// steps between them. The steps run even when the work is spent.
pub(super) fn substitutions(job: &mut Job) {
    let recipe = job.recipe;
    if let Some(automaton) = recipe.part.automaton {
        let turned = job.turned();
        cut(&mut job.row, automaton, SYLLABLE, turned);
    }
    changes(job, 0, |job| {
        let [before, behind] = recipe.part.first;
        before.iter().for_each(|step| step(job));
        settle(job);
        behind.iter().for_each(|step| step(job));
    });

    let mut start = 0;
    for &(end, step) in &recipe.steps {
        walk(job, start..end);
        changes(job, end, step);
        start = end;
    }
    walk(job, start..recipe.placing);
}

/// Takes a `step` before entry `end`, and notes that it changes the glyphs, if the run
/// is learnt from. O(entries) then, but for the step.
fn changes(job: &mut Job, end: u16, step: impl FnOnce(&mut Job)) {
    if job.row.notes.is_some() {
        stand(job, job.recipe.across(end));
    }
    step(job);
    if let Some(notes) = &mut job.row.notes {
        notes.changed = true;
    }
}

/// Tries each of `entries` in turn at every glyph of the row where it may act:
/// from the first to the last, but a reverse chain from the last to the first
/// (S1). Once the work is spent, it does nothing (W3). O(entries), O(glyphs) for
/// every 64 of them and for each that may act somewhere, and what it costs there.
pub(super) fn walk(job: &mut Job, entries: Range<u16>) {
    if job.held.is_none() {
        let mut row_switches: Option<u32> = None;
        for number in entries {
            if may_begin(job, number) {
                let entry_switches = job.recipe.entries[usize::from(number)].switches;
                let switches = if entry_switches != 0 {
                    Some(*row_switches.get_or_insert_with(|| all_switches(job)))
                } else {
                    None
                };
                pass(job, number, switches);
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
            add_sums(job);
        }
        while marked & left != 0 {
            let number = (marked & left).trailing_zeros();
            let entry = (64 * word + number) as u16;
            // All are marked for a glyph of which nothing is known.
            if marked != ASK || may_begin(job, entry) {
                pass(job, entry, None);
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

/// OR of all switches across the row. O(glyphs). Computed at most once per
/// `walk` because lookups never set new switch bits (only script steps do).
fn all_switches(job: &Job) -> u32 {
    let mut switches = 0_u32;
    for place in 0..job.row.len() {
        switches |= job.row[place].switches;
    }
    switches
}

/// Whether entry `number` may begin at one of the row's glyphs, by the sieves
/// alone. O(as for the row's `may_hold`).
#[inline(always)]
fn may_begin(job: &mut Job, number: u16) -> bool {
    let entry = &job.recipe.entries[usize::from(number)];
    let begins = job.row.may_hold(&entry.sieve);
    if !begins {
        job.work.pass(1);
    }
    begins
}

/// Tries entry `number` where the marks say that it may act, or at every glyph
/// if there is no box to mark them by.
#[inline(always)]
fn pass(job: &mut Job, number: u16, row_switches: Option<u32>) {
    job.entry = number;
    let entry = &job.recipe.entries[usize::from(number)];
    let has_table = if number < job.recipe.placing {
        job.gsub.is_some()
    } else {
        job.gpos.is_some()
    };
    if !has_table {
        return;
    }
    if !job.work.pass(16 + job.row.len() as u64) {
        return;
    }
    if let Some(switches) = row_switches
        && entry.switches != 0
        && switches & entry.switches == 0
    {
        return;
    }
    let Some(open) = job.open(entry.flags, entry.mark_set) else {
        return;
    };
    if job.row.notes.is_some() {
        // What stays inside a syllable is nothing to the others before an entry may look
        // across.
        let from = match entry.inside {
            true => job.recipe.across(number + 1),
            false => number + 1,
        };
        stand(job, from);
    }
    let (bit, learns) = (1 << (number % 64), job.held.is_some());
    if entry.backwards() {
        for place in (0..job.row.len()).rev() {
            if !learns || job.row.mark_at(place) & bit != 0 {
                go_on(job, entry, &open, place, learns);
            }
        }
    } else if learns {
        let mut place = job.row.next_marked(0, bit);
        while place < job.row.len() {
            place = go_on(job, entry, &open, place, true);
            place = job.row.next_marked(place, bit);
        }
    } else {
        let mut place = 0;
        while place < job.row.len() {
            place = go_on(job, entry, &open, place, false);
        }
    }
    job.row.forget_passed();
    if job.row.notes.is_some() && !entry.inside {
        stand(job, 0);
    }
}

/// Tries `entry`, the one at work, whose lookup is `open`, at `place` if it may
/// begin there, which marks that are known have asked already, and has the box
/// learn from that if it `learns`. Where its pass goes on.
#[inline(always)]
fn go_on(job: &mut Job, entry: &Entry, open: &Open, place: Place, learns: bool) -> Place {
    let record = &job.row[place];
    let marked = learns && job.row.mark_at(place) != ASK;
    if !marked && !(open.view.is_on(record) && entry.sieve.may_hold(record.glyph)) {
        return place + 1;
    }
    let glyph = record.glyph;
    if glyph < entry.min_glyph || glyph > entry.max_glyph {
        return place + 1;
    }
    if let Some(notes) = &job.row.notes {
        notes.begin(job.row.point(place), entry.inside);
    }
    if job.row.unit_notes.is_some() {
        let own = job.row.cluster(place);
        job.row
            .unit_notes
            .iter_mut()
            .for_each(|notes| notes.begin(own));
    }
    let count = job.row.len();
    let recipe = job.recipe;
    let subtables = recipe.that_may_begin(entry, glyph, job.work);
    let tried = try_at(job, open, subtables, place, 0);
    if let Some(notes) = &mut job.row.unit_notes {
        notes.end(tried.matched, entry.pair(), entry.switches == 0);
    }
    let notes = job.row.notes.as_ref();
    if notes.is_some_and(|notes| tried.matched || notes.has_looked()) {
        note(job, entry, place, count, &tried);
    }
    if learns {
        learn(job, &open.view, place, &tried);
    }
    if tried.matched { tried.on } else { place + 1 }
}

/// Notes what `tried`, a try of `entry` at `place` of a row of `count` glyphs, shows of
/// the rules, in a run that is learnt from: how far it looked, and that no try begins at
/// the others of the glyphs that it took. O(1).
#[inline(never)]
fn note(job: &mut Job, entry: &Entry, place: Place, count: usize, tried: &Tried) {
    if tried.matched && tried.on > place + 1 {
        let ends = [place, tried.on - 1].map(|place| job.row.cluster(place));
        job.row.bind(ends[0], ends[1]);
    }
    let substitutes = job.entry < job.recipe.placing;
    let made = tried.on.saturating_sub(place);
    let taken = (made + count).saturating_sub(job.row.len());
    let several = tried.matched && (made, taken) != (1, 1) && !entry.inside;
    if let Some(notes) = &mut job.row.notes {
        if several {
            notes.take(made, taken);
        }
        notes.end(tried.matched);
        notes.changed |= tried.matched && substitutes || several;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::compare::tests::words;
    use crate::shape::held::Held;
    use crate::shape::rules::tests::{Written, delta, go_by, with};
    use crate::shape::substitute::tests::{array, glyphs, ligatures, listing};
    use crate::shape::syllable::tables::khmer;
    use crate::shape::work::Work;
    use crate::shape::*;

    /// A recipe with an entry of `GSUB` for each lookup, on by these switches.
    fn recipe(switches: &[u32], steps: &[(u16, Step)]) -> Recipe {
        let entries = (0..).zip(switches).map(|(lookup, &switches)| Entry {
            lookup,
            switches,
            input: hidden::ZWJ,
            around: hidden::ZWJ,
            ..Entry::default()
        });
        Recipe {
            entries: entries.collect(),
            placing: switches.len() as u16,
            steps: steps.to_vec(),
            ..crate::shape::tests::recipe()
        }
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
                go_by(job, recipe(&[switches; 3], &[]));
                (1..5).for_each(|place| job.row.switch(place, 0, 1));
                walk(job, entry..entry + 1);
                assert_eq!(glyphs(job), becomes);
            });
        }
        // Behind `placing` the lookups are those of `GPOS`. This one adds 7.
        let lookups = [(1, 0, &[("ab", words(&[1, 0, 4, 7]))][..])];
        with(&lookups, "aaamb", &work, |job| {
            let own = Recipe {
                placing: 0,
                ..recipe(&[1], &[])
            };
            go_by(job, own);
            (1..5).for_each(|place| job.row.switch(place, 0, 1));
            job.placed = vec![ShapedGlyph::default(); 5];
            walk(job, 0..1);
            let advances = job.placed.iter().map(|glyph| glyph.x_advance);
            assert_eq!(advances.collect::<Vec<_>>(), [0, 7, 7, 0, 7]);
        });
    }

    /// Notes what the row's first glyph is.
    fn note(job: &mut Job) {
        job.placed.push(ShapedGlyph {
            glyph: job.row[0].glyph,
            ..ShapedGlyph::default()
        });
    }

    #[test]
    fn steps_stand_before_the_entry_of_their_number() {
        let lookups: [Written; 2] = [(1, 0, &[("a", delta(1))]), (1, 0, &[("b", delta(1))])];
        let work = Work::of_run(9);
        with(&lookups, "aabb", &work, |job| {
            go_by(job, recipe(&[0; 2], &[(0, note), (1, note), (2, note)]));
            substitutions(job);
            let noted: Vec<_> = job.placed.iter().map(|its| its.glyph as u8).collect();
            assert_eq!(
                (noted.as_slice(), glyphs(job).as_str()),
                (&b"abc"[..], "cccc")
            );
        });
    }

    #[test]
    fn a_glyph_meets_every_subtable_that_begins_at_it() {
        // One for each of 64 glyphs in turn, which a sieve tells apart.
        let glyphs: String = ('@'..='\u{7F}').collect();
        let begins = |at: usize| (&glyphs[at..=at], delta(1));
        let subtables: Vec<_> = (0..64).map(begins).collect();
        with(&[(1, 0, &subtables)], "a", &Work::of_run(1), |job| {
            go_by(job, recipe(&[0], &[]));
            for glyph in 64..128 {
                let left = job.work.left();
                let met = (job.recipe).that_may_begin(&job.recipe.entries[0], glyph, job.work);
                assert!(met.map(|its| its.first).eq([glyph]), "{glyph}");
                assert_eq!(left - job.work.left(), 64 / 8);
            }
        });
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
            let own = Recipe {
                part: &PART,
                ..recipe(&[], &[])
            };
            go_by(job, own);
            // `half` has the switches 1 and 2.
            job.features = Box::leak(Box::new([Feature {
                range: Some(1..2),
                ..Feature::new(b"half", 0)
            }]));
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
    fn what_stays_in_a_syllable_is_settled_at_its_end() {
        let lookups: [Written; 1] = [(4, 0, &[("a", ligatures(&[("b", b'x')]))])];
        with(&lookups, "a|bab", &Work::of_run(9), |job| {
            let mut own = recipe(&[0], &[]);
            own.entries[0].inside = true;
            go_by(job, own);
            job.held = Some(Held::new(job.recipe, usize::MAX).into());
            walk(job, 0..1);
            assert_eq!(glyphs(job), "abx");
            // Asked again, the first glyph has nothing to try, though it stands
            // before the other one of the ligature.
            job.row.switch(0, 0, 0);
            assert_eq!(mark(job, 0), 0);
        });
    }

    #[test]
    fn without_work_left_the_steps_still_run() {
        let lookups: [Written; 1] = [(1, 0, &[("a", delta(1))])];
        let work = Work::of_run(2);
        work.charge(usize::MAX);
        with(&lookups, "a|a", &work, |job| {
            go_by(job, recipe(&[0], &[(0, note), (1, note)]));
            substitutions(job);
            assert_eq!((glyphs(job).as_str(), job.placed.len()), ("aa", 2));
        });
        // A pass is work, also where the entry is off. One look at the row tells
        // that no glyph of it begins the lookup.
        let many = vec![lookups[0]; 1000];
        for (text, cost) in [("a".repeat(999), 999 + 16), ("b".repeat(999), 1)] {
            let work = Work::of_run(0);
            with(&many, &text, &work, |job| {
                go_by(job, recipe(&[1; 1000], &[]));
                let before = work.left();
                walk(job, 0..1000);
                assert_eq!(before.saturating_sub(1000 * cost), work.left());
                assert_eq!(glyphs(job), text);
            });
        }
    }
}
