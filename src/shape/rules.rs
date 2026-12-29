//! The subtables of a lookup at one glyph, whatever their type, and the lookups
//! that a context calls.

use std::borrow::Borrow;
use std::ops::Range;

use super::around::Line;
use super::compare::Rules;
use super::lookups::Index;
use super::position::position;
use super::substitute::{ligate, replace, substitute};
use super::work::{LEVELS, Work};
use super::{Form, Job, Layout, Open, Place, Recipe, Saw, Subtable, Tried};

/// Tries the `subtables` of the lookup `open` at the glyph at `place`, in order
/// and until one applies. The walk calls it at level 0, and a rule one level below
/// its own. O(subtables × log glyphs), and as [`try_these`] if one begins there,
/// which at most glyphs none does.
#[inline(always)]
pub(super) fn try_at(
    job: &mut Job,
    open: &Open,
    mut subtables: impl Iterator<Item = impl Borrow<Subtable>>,
    place: Place,
    level: u8,
) -> Tried {
    let mut before = None;
    match next_begun(job, open, &mut subtables, &mut before, place, level, |_| {
        false
    }) {
        Some(first) => try_these(job, open, first, &mut subtables, before, place, level),
        None => Tried {
            matched: job.work.spent(),
            ..nothing(place)
        },
    }
}

/// A subtable that begins at a glyph, its bytes, and the glyph's index in its
/// coverage.
type Begun<'a, S> = (S, &'a [u8], u16);

/// The next of `subtables` that begins at the glyph at `place` and isn't `out`. The
/// coverage asked `before` isn't asked again. O(subtables, and log glyphs for those left).
#[inline(always)]
fn next_begun<'a, S: Borrow<Subtable>>(
    job: &Job,
    open: &Open<'a>,
    subtables: &mut impl Iterator<Item = S>,
    before: &mut Option<Index>,
    place: Place,
    level: u8,
    mut out: impl FnMut(&Subtable) -> bool,
) -> Option<Begun<'a, S>> {
    let glyph = job.row[place].glyph;
    while let Some(subtable) = subtables.next()
        && job.work.ask(1)
    {
        let its = subtable.borrow();
        if !its.spans(glyph) || out(its) {
            continue;
        }
        let Some((data, index)) = its.begins(open.data, glyph, before) else {
            // No sieve spares a lookup that a rule calls the search of a coverage, so
            // one that finds nothing is a question more.
            if level > 0 && its.spans(glyph) {
                job.work.ask(1);
            }
            continue;
        };
        return Some((subtable, data, index));
    }
    None
}

/// Goes on with [`try_at`] where subtables begin, `first` and then `others`. O(1)
/// for each, and what it costs to apply it.
#[inline(never)]
fn try_these<'a, S: Borrow<Subtable>>(
    job: &mut Job,
    open: &Open<'a>,
    first: Begun<'a, S>,
    others: &mut impl Iterator<Item = S>,
    mut before: Option<Index>,
    place: Place,
    level: u8,
) -> Tried {
    let mut tried = nothing(place);
    let places = job.entry >= job.recipe.placing;
    // S1, but for a lookup that a rule calls (S3).
    if level == 0 && open.view.flags != 0 && open.view.passes(&job.row[place]) {
        return tried;
    }
    job.lines.iter_mut().for_each(Line::forget);
    let mut sides = [None; 2];
    let mut beside = |job: &Job, before: bool| {
        let side = &mut sides[usize::from(before)];
        *side.get_or_insert_with(|| job.row.stands_beside(place, before, &open.view))
    };
    let mut next = Some(first);
    while let Some((subtable, data, index)) = next
        && job.work.charge(1)
    {
        let (its, glyph) = (subtable.borrow(), job.row[place].glyph);
        // N8.
        let applies = level == 0 || its.kind != 8 || places;
        let rules = Rules::of(places, its.kind, data, index, glyph).filter(|_| applies);
        let out = rules.and_then(|rules| rules.rule_out(&its.near, |before| beside(job, before)));
        let applied = match (rules, out) {
            (Some(_), Some(looked)) => Err(looked),
            (Some(rules), None) => by_rule(job, open, rules, (its, index), place, level),
            (None, _) if places => position(job, &open.view, its.kind, data, index, place),
            (None, _) => substitute(job, its.kind, data, index, place),
        };
        match applied {
            Ok(applied) => {
                let saw = tried.saw.max(applied.saw);
                tried = Tried { saw, ..applied };
                break;
            }
            Err(looked) => tried.saw = tried.saw.max(looked),
        }
        let mut saw = tried.saw;
        next = next_begun(job, open, others, &mut before, place, level, |its| {
            if job.row.unit_notes.is_some() {
                return false;
            }
            let looked = its.near.rules_out(|before| beside(job, before));
            looked.inspect(|&looked| saw = saw.max(looked)).is_some()
        });
        tried.saw = saw;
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

/// Uses the first of `rules` that fits at `place` (N1), those of a `subtable` whose
/// coverage has the glyph at `index`. `Err` if the next one is to be asked. O(rules),
/// and what those left and the lookups called cost.
#[inline(always)]
fn by_rule(
    job: &mut Job,
    open: &Open,
    rules: Rules,
    (subtable, index): (&Subtable, u16),
    place: Place,
    level: u8,
) -> Result<Tried, Saw> {
    let start = job.taken.len();
    let (fit, saw) = rules.first_fit(job, open, place);
    let Some((rule, places)) = fit.filter(|_| !job.work.spent()) else {
        job.taken.truncate(start);
        return Err(saw);
    };
    let on = match subtable.kind {
        4 => ligate(job, &rule, start),
        8 if job.entry < job.recipe.placing => replace(job, &rule, index, place, places),
        _ => {
            job.row.took(*places.start(), *places.end());
            Some(call(job, rule.then(), start, level))
        }
    };
    job.taken.truncate(start);
    let tried = |on| Tried {
        matched: true,
        saw,
        on,
        sum: 0,
    };
    on.map(tried).ok_or(saw)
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
    let begins = job.taken.get(start).map_or(0, |&at| job.row.cluster(at));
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
        if let Some(lookup) = job.layout().and_then(|layout| layout.lookup(lookup))
            && lookup.len() > 0
            && let Some(open) = job.open(lookup.flags, lookup.mark_set)
        {
            // One that isn't there is a question like the others.
            let work = job.work;
            let asked = |its: &Option<_>| its.is_some() || work.ask(1);
            let subtables = lookup.subtables().take_while(asked).flatten();
            try_at(job, &open, subtables, place, level + 1);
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
            if own.is_none()
                && let Some(&last) = taken.last()
            {
                job.row.moves_up(begins, last);
            }
            // The glyph may have been the last one of the row, or of the
            // syllable that the rule keeps to.
            let (row, last) = (&job.row, job.row.len());
            let leaves = |later| later >= last || own.is_some_and(|own| row[later].syllable != own);
            taken.pop_if(|later| leaves(*later));
        } else {
            continue;
        }
        job.work.pass((job.taken.len() - start) as u64);
    }
    end
}

/// What tells which forms the font gives a letter.
#[derive(Clone, Copy)]
pub(super) struct Forms<'a> {
    recipe: &'a Recipe,
    gsub: Option<Layout<'a>>,
    work: &'a Work,
}

impl<'a> Forms<'a> {
    pub fn of(job: &Job<'a>) -> Forms<'a> {
        Forms {
            recipe: job.recipe,
            gsub: job.gsub,
            work: job.work,
        }
    }

    /// Whether the run's work is spent.
    pub fn spent(&self) -> bool {
        self.work.spent()
    }

    /// Whether a ligature or a context that the entries of the feature `tag` lead to
    /// takes exactly `glyphs`, whatever it then does and whatever the flags are
    /// (`clusters-of-letters.md`, Forms that the font gives a letter). O(log settings +
    /// subtables × log glyphs covered + rules for the first glyph).
    #[cfg(test)]
    pub fn has(&self, tag: &[u8; 4], glyphs: &[u16]) -> Form {
        let Some(setting) = self.recipe.setting(tag) else {
            return Form::None;
        };
        self.has_in(setting.entries.clone(), glyphs, Form::Alone)
    }

    /// Whether `entries` has a rule for `glyphs`, stopping once `least` is met.
    /// O(entries + subtables × log glyphs covered + rules for the first glyph).
    pub fn has_in(&self, entries: Range<u16>, glyphs: &[u16], least: Form) -> Form {
        let mut form = Form::None;
        let (Some(layout), Some((&first, others))) = (self.gsub, glyphs.split_first()) else {
            return form;
        };
        let entries = usize::from(entries.start)..entries.end.into();
        for entry in &self.recipe.entries[entries] {
            if !entry.sieve.may_hold(first) {
                continue;
            }
            let mut before = None;
            for subtable in self.recipe.that_may_begin(entry, first, self.work) {
                if form >= least || !self.work.ask(1) {
                    return form;
                }
                let Some((data, index)) = subtable.begins(layout.data, first, &mut before) else {
                    continue;
                };
                let kind = Some(subtable.kind).filter(|&kind| kind < 8);
                let rules = kind.and_then(|kind| Rules::of(false, kind, data, index, first));
                form = form.max(rules.map_or(Form::None, |its| its.form(self.work, others, least)));
            }
        }
        form
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::shape::compare::tests::{chain, words};
    use crate::shape::notes::Notes;
    use crate::shape::substitute::tests::{array, glyphs, listing, with_tables};
    use crate::shape::*;
    use crate::tables::layout::tests::coverage1;
    use crate::tables::word;

    /// Tries the lookup `number` at the first glyph, as the walk does.
    pub fn try_first(job: &mut Job, number: u16) -> Tried {
        let layout = job.layout().expect("a table");
        let lookup = layout.lookup(number).expect("a lookup of the table");
        let open = job.open(lookup.flags, lookup.mark_set).expect("a table");
        try_at(job, &open, lookup.subtables().flatten(), 0, 0)
    }

    /// Has the job go by `recipe`, whose entries read in their lookups. A job
    /// borrows its recipe for longer than a test can.
    pub fn go_by(job: &mut Job, mut recipe: Recipe) {
        for number in 0..recipe.entries.len() {
            let layout = match number < recipe.placing.into() {
                true => job.gsub,
                false => job.gpos,
            };
            let own = recipe.entries[number].clone();
            let read = layout.and_then(|its| recipe.read_in(its, own.lookup, &mut 1000));
            recipe.entries[number] = Entry {
                switches: own.switches,
                input: own.input,
                around: own.around,
                inside: own.inside,
                choices: own.choices,
                ..read.unwrap_or_default()
            };
        }
        job.recipe = Box::leak(Box::new(recipe));
    }

    /// The type and the flags of a lookup, and its subtables, each with the
    /// glyphs that it begins at, whose coverage it doesn't lead to.
    pub type Written<'a> = (u8, u16, &'a [(&'a str, Vec<u8>)]);

    /// Calls `then` with a job whose two tables both hold `lookups`, as
    /// [`with_tables`].
    pub fn with(lookups: &[Written], text: &str, work: &Work, then: impl FnOnce(&mut Job)) {
        let written = |kind: u8, (begins, subtable): &(&str, Vec<u8>)| {
            let coverage = coverage1(&begins.bytes().map(u16::from).collect::<Vec<_>>());
            let mut out = subtable.clone();
            // Contexts of format 3 lead to that of their input, which stands behind
            // the backtrack in a chained one.
            let at = match (word(subtable, 0), word(subtable, 2)) {
                (Some(3), Some(before)) if kind.is_multiple_of(2) => 6 + 2 * usize::from(before),
                (Some(3), _) => 6,
                _ => 2,
            };
            out[at..at + 2].copy_from_slice(&(subtable.len() as u16).to_be_bytes());
            out.extend(coverage);
            out
        };
        let lookup = |&(kind, flags, subtables): &Written| {
            let subtables: Vec<_> = subtables.iter().map(|its| written(kind, its)).collect();
            listing(&[kind.into(), flags], &subtables)
        };
        let list = listing(&[], &lookups.iter().map(lookup).collect::<Vec<_>>());
        let data = [words(&[1, 0, 0, 0, 10]), list].concat();
        with_tables(Some(&data), text, work, then);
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
    fn a_try_goes_through_the_subtables_until_one_applies() {
        let subtables = [
            ("c", delta(4)),
            // Alternate 1 of none.
            ("a", listing(&[1, 0], &[array(&[])])),
            ("ab", delta(1)),
            ("a", delta(2)),
        ];
        let [other, alternate, one, two] = subtables;
        for (kind, subtables, becomes) in [
            (1, vec![other.clone(), one.clone(), two.clone()], "b"),
            (1, vec![two, one], "c"),
            (1, vec![other], "a"),
            (3, vec![alternate], "a"),
            (1, vec![], "a"),
        ] {
            let lookups: [Written; 1] = [(kind, 0, &subtables)];
            let work = Work::of_run(1);
            with(&lookups, "a", &work, |job| {
                let tried = try_first(job, 0);
                assert_eq!(glyphs(job), becomes);
                assert_eq!((tried.matched, tried.on), (becomes != "a", 1));
            });
        }
        let work = Work::of_run(1);
        work.charge(usize::MAX);
        with(&[(1, 0, &[("a", delta(1))])], "a", &work, |job| {
            // What the end of the work cuts off is nothing to learn from.
            assert!(try_first(job, 0).matched);
            assert_eq!(glyphs(job), "a");
        });
    }

    #[test]
    fn a_position_names_the_next_glyph_once_its_own_is_gone() {
        let lookups: [Written; 3] = [
            (5, 0, &[("a", contexts(&[("", &[0, 1, 0, 2])]))]),
            (2, 0, &[("a", listing(&[1, 0], &[array(&[])]))]),
            (1, 0, &[("b", delta(1))]),
        ];
        let try_at_1 = |job: &mut Job| {
            let layout = job.layout().expect("a table");
            let lookup = layout.lookup(0).expect("a lookup");
            let open = job.open(lookup.flags, lookup.mark_set).expect("a table");
            try_at(job, &open, lookup.subtables().flatten(), 1, 0)
        };
        let across = |job: &mut Job| {
            let mut own = job.recipe.clone();
            own.entries[0].inside = false;
            go_by(job, own);
        };
        with(&lookups, "xab", &Work::of_run(3), |job| {
            across(job);
            job.row.notes = Some(Notes::new(3).into());
            assert!(try_at_1(job).matched);
            assert_eq!(glyphs(job), "xc");
            // So `a` and `b` come out together.
            let notes = job.row.notes.take().expect("the notes");
            assert!(notes.joins.end().before(2));
        });
        with(&lookups, "xa", &Work::of_run(2), |job| {
            across(job);
            job.row.reserve(2, 2);
            job.row.notes = Some(Notes::new(2).into());
            assert!(try_at_1(job).matched);
            let notes = job.row.notes.take().expect("the notes");
            assert_eq!(notes.looks, [[2, 2, 3]]);
        });
        // One that stays inside its syllable stops at the syllable's end.
        with(&lookups, "xa|b", &Work::of_run(3), |job| {
            job.row.notes = Some(Notes::new(3).into());
            assert!(try_at_1(job).matched);
            assert_eq!(glyphs(job), "xb");
            let notes = job.row.notes.take().expect("the notes");
            assert!(!notes.joins.end().before(2) && notes.looks.is_empty());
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
                assert_eq!(try_first(job, lookup).matched, lookup == 1);
                assert_eq!(glyphs(job), becomes);
            });
        }
    }

    #[test]
    fn a_lookup_passes_over_a_glyph_whatever_its_rules_have_learnt() {
        // Two rules by coverage, that each fail at the nearest glyph where a rule calls
        // the lookup.
        let after = |glyph: u8| {
            let rule = words(&[3, 1, 14, 1, 0, 0, 0]);
            ("m", [rule, coverage1(&[glyph.into()])].concat())
        };
        let subtables = [after(b'b'), after(b'c')];
        let lookups: [Written; 1] = [(6, flag::IGNORE_MARKS, &subtables)];
        let work = Work::of_run(9);
        with(&lookups, "am", &work, |job| {
            let layout = job.layout().expect("a table");
            let lookup = layout.lookup(0).expect("a lookup of the table");
            let open = job.open(lookup.flags, lookup.mark_set).expect("a table");
            let subtables: Vec<_> = lookup.subtables().flatten().collect();
            let mut try_at = |level| {
                let before = job.work.left();
                let tried = try_at(job, &open, subtables.iter(), 1, level);
                (tried.matched, tried.saw, before - job.work.left())
            };
            let untaught = try_at(0);
            assert_eq!(untaught, (false, Saw::First, 4));
            // The lookup sees the mark there (S3), and both rules learn.
            let first = try_at(1);
            assert_eq!((first.0, first.1), (false, Saw::More));
            try_at(1);
            assert!(try_at(1).2 < first.2);
            assert_eq!(try_at(0), untaught);
        });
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
            let tried = try_first(job, 0);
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
                assert_eq!(try_first(job, 0).on, 1);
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
                let tried = try_first(job, lookup);
                assert_eq!((tried.matched, tried.on, tried.sum), (true, 2, 0));
                let found = job.placed.iter().map(|glyph| glyph.x_advance);
                assert!(found.eq(advances));
                assert_eq!(glyphs(job), "abc");
            });
        }
    }

    #[test]
    fn a_rule_ruled_out_by_its_neighbour_still_notes_the_look() {
        // Format-3 chained contexts: one asks for `z` behind `a`, one before `a`.
        let mut ahead = words(&[3, 0, 1, 0, 1, 14, 0]);
        ahead.extend(coverage1(&[b'z'.into()]));
        let mut before = words(&[3, 1, 14, 1, 0, 0, 0]);
        before.extend(coverage1(&[b'z'.into()]));
        let lookups: [Written; 2] = [(6, 0, &[("a", ahead)]), (6, 0, &[("a", before)])];
        with(&lookups, "cac", &Work::of_run(9), |job| {
            for (lookup, expected_saw, break_at, expected_own) in
                [(0, Saw::Next, 2, [1, 0]), (1, Saw::More, 1, [0, 1])]
            {
                let layout = job.layout().expect("a table");
                let lkp = layout.lookup(lookup).expect("a lookup");
                let open = job.open(lkp.flags, lkp.mark_set).expect("a table");
                let subtables: Vec<_> = lkp.subtables().flatten().collect();
                // Two failures teach `Near` what can't stand beside `a`.
                for _ in 0..2 {
                    assert!(!try_at(job, &open, subtables.iter(), 1, 0).matched);
                }
                let ruled = subtables[0]
                    .near
                    .rules_out(|before| job.row.stands_beside(1, before, &open.view));
                assert_eq!(ruled, Some(expected_saw));
                // Now `Near` skips the subtable, and `Notes` still sees the look.
                let notes = Notes::new(3);
                notes.begin(job.row.point(1), false);
                job.row.notes = Some(notes.into());
                let tried = try_at(job, &open, subtables.iter(), 1, 0);
                assert!(!tried.matched && tried.saw == expected_saw);
                let mut notes = *job.row.notes.take().expect("the notes");
                assert!(notes.has_looked());
                notes.end(false);
                assert_eq!(notes.across(break_at)[0], expected_own);
            }
        });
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
                go_by(job, crate::shape::tests::recipe());
                let taken = [&[97][..], &[97, 98], &[97, 98, 99]];
                let has = |tag, glyphs: &[u16]| Forms::of(job).has(tag, glyphs);
                assert_eq!(taken.map(|glyphs| has(b"half", glyphs)), forms);
                assert_eq!(has(b"half", &[98, 97]), Form::None);
                assert_eq!(has(b"pref", &[97, 98]), Form::None);
                assert_eq!(has(b"half", &[]), Form::None);
            });
        }
    }
}
