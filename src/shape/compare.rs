//! Rules: what a ligature, a context or a reverse chain asks of the glyphs
//! around the one that it begins at, and whether they are there.

use std::ops::RangeInclusive;

use super::around::{Around, Met, Name};
use super::lookups::{Beside, Near};
use super::passed::Sought;
use super::row::Row;
use super::sets::{Miss, Stands};
use super::work::Work;
use super::{Form, Job, Open, Place, Saw, View};
use crate::tables::layout::class;
use crate::tables::{from, slice, word};

/// Where the glyphs stand that a rule asks for besides its first one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Side {
    Backtrack,
    Input,
    Lookahead,
}

/// What the numbers of a side stand for.
#[derive(Clone, Copy, Debug)]
pub(super) enum By<'a> {
    Glyph,
    /// Classes of this table.
    Class(&'a [u8]),
    /// Offsets of coverages from the start of this subtable.
    Coverage(&'a [u8]),
}

impl<'a> By<'a> {
    /// The table that says whether `number` asks for a glyph, an empty one if none
    /// is needed.
    pub fn table(self, number: u16) -> &'a [u8] {
        match self {
            By::Glyph => &[],
            By::Class(classes) => classes,
            By::Coverage(subtable) => table(subtable, number),
        }
    }

    /// What a search for `number` looks for.
    fn sought(self, number: u16) -> Sought {
        match self {
            By::Glyph => Sought::Glyph(number),
            By::Class(classes) => Sought::Class(classes.as_ptr().addr(), number),
            By::Coverage(_) => Sought::Covered(self.table(number).as_ptr().addr()),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Ligature,
    Context,
    Chained,
    Reverse,
}

/// A rule as the font has it, read where it is asked.
#[derive(Clone, Copy, Debug)]
pub(super) struct Rule<'a> {
    kind: Kind,
    data: &'a [u8],
    /// How many glyphs it takes, the first one counted (N2).
    takes: usize,
    /// Where the numbers of those behind the first one stand.
    input: usize,
}

impl<'a> Rule<'a> {
    /// The rule `data`, with `first` numbers for its first glyph. `None` if it
    /// never matches.
    fn read(kind: Kind, data: &'a [u8], first: usize) -> Option<Rule<'a>> {
        // Where its input is counted, and how far behind that it stands.
        let (counted, behind) = match kind {
            Kind::Ligature => (2, 2),
            Kind::Context => (0, 4),
            Kind::Chained => (2 + 2 * count(data, 0), 2),
            Kind::Reverse => {
                let input = 6 + 2 * count(data, 4);
                return Some(Rule {
                    kind,
                    data,
                    takes: 1,
                    input,
                });
            }
        };
        let takes = count(data, counted);
        (takes > 0 || !matches!(kind, Kind::Ligature)).then_some(Rule {
            kind,
            data,
            takes,
            input: counted + behind + 2 * first,
        })
    }

    /// How many glyphs of its input stand behind the first one.
    fn more(&self) -> usize {
        self.takes.saturating_sub(1)
    }

    /// Where its input ends.
    fn end(&self) -> usize {
        self.input + 2 * self.more()
    }

    /// Whether all that it counts is there (T2). O(1).
    fn is_whole(&self) -> bool {
        let records = |at| at + 2 + 4 * count(self.data, at);
        let end = match self.kind {
            Kind::Ligature => self.end(),
            Kind::Context => self.end() + 4 * count(self.data, 2),
            Kind::Chained => records(self.end() + 2 + 2 * count(self.data, self.end())),
            // As its subtable is.
            Kind::Reverse => 0,
        };
        end <= self.data.len()
    }

    /// The numbers of `side`, from the first glyph outwards.
    fn numbers(&self, side: Side) -> &'a [u8] {
        match (side, self.kind) {
            (Side::Input, _) => part(self.data, self.input, self.more()),
            (Side::Backtrack, Kind::Chained) => array(self.data, 0),
            (Side::Backtrack, Kind::Reverse) => array(self.data, 4),
            (Side::Lookahead, Kind::Chained | Kind::Reverse) => array(self.data, self.end()),
            _ => &[],
        }
    }

    /// What it does: the bytes of a ligature, the substitutes of a reverse chain,
    /// or the records of a context.
    pub fn then(&self) -> &'a [u8] {
        let behind = self.end() + 2 + self.numbers(Side::Lookahead).len();
        match self.kind {
            Kind::Ligature => self.data,
            Kind::Reverse => array(self.data, behind),
            // N2.
            _ if self.takes == 0 => &[],
            Kind::Context => part(self.data, self.end(), 2 * count(self.data, 2)),
            Kind::Chained => part(self.data, behind + 2, 2 * count(self.data, behind)),
        }
    }

    /// The number that it asks of the nearest glyph: behind its first one, or before
    /// that if it asks for none behind. `None` if it asks for no other glyph. O(1).
    #[inline(always)]
    pub fn nearest(&self) -> Option<(Side, u16)> {
        let at = |side, at| Some((side, word(self.data, at)?));
        if self.takes > 1 {
            return at(Side::Input, self.input);
        }
        let before = match self.kind {
            Kind::Chained => 0,
            Kind::Reverse => 4,
            Kind::Ligature | Kind::Context => return None,
        };
        let sides = [(Side::Lookahead, self.input), (Side::Backtrack, before)];
        let (side, counted) = sides.into_iter().find(|its| count(self.data, its.1) > 0)?;
        at(side, counted + 2)
    }
}

/// The rules from which on a set is searched before each is asked what it needs beside its
/// first glyph.
const FEW: usize = 32;

/// What the numbers of a subtable's rules are, as [`By`] says.
#[derive(Clone, Copy, Debug)]
enum Numbers {
    Glyphs,
    Classes,
    Coverages,
}

/// The rules that a subtable has for its first glyph, in the order in which
/// they are tried.
#[derive(Clone, Copy, Debug)]
pub(super) struct Rules<'a> {
    /// Whether they stand in `GPOS`.
    pub places: bool,
    pub kind: Kind,
    numbers: Numbers,
    subtable: &'a [u8],
    /// The set with its offsets of the rules, or the only rule.
    pub data: &'a [u8],
    offsets: Option<&'a [u8]>,
}

/// What a glyph is to the number that a rule asks for there.
enum Answer {
    /// And whether it may be stepped over.
    Fits(Place, bool),
    /// Something else, but one that may be stepped over stands there or nearer.
    MayPass,
    Fails(Stands),
}

/// A rule that fits, and the glyphs from the farthest before to the farthest
/// behind that it takes (C5).
pub(super) type Fit<'a> = (Rule<'a>, RangeInclusive<Place>);

impl<'a> Rules<'a> {
    /// The rules of the subtable `data` of type `kind`, one of `GPOS` if it is of
    /// those that place glyphs, for `glyph`, which has `index` in its coverage.
    /// `None` for a type without rules. O(log classes).
    #[inline(always)]
    pub fn of(places: bool, kind: u8, data: &'a [u8], index: u16, glyph: u16) -> Option<Rules<'a>> {
        let kind = match (places, kind) {
            (false, 4) => Kind::Ligature,
            (false, 5) | (true, 7) => Kind::Context,
            (false, 6) | (true, 8) => Kind::Chained,
            (false, 8) => Kind::Reverse,
            _ => return None,
        };
        let of_set = |numbers, set| Rules {
            places,
            kind,
            numbers,
            subtable: data,
            data: set,
            offsets: Some(array(set, 0)),
        };
        let of_class = |at| {
            let classes = table(data, word(data, at).unwrap_or(0));
            listed(
                data,
                at + 4 - 2 * usize::from(at == 4),
                class(classes, glyph),
            )
        };
        Some(match (kind, count(data, 0)) {
            (Kind::Ligature, _) | (Kind::Context | Kind::Chained, 1) => {
                of_set(Numbers::Glyphs, listed(data, 4, index))
            }
            (Kind::Context, 2) => of_set(Numbers::Classes, of_class(4)),
            (Kind::Chained, 2) => of_set(Numbers::Classes, of_class(6)),
            _ => Rules {
                places,
                kind,
                numbers: Numbers::Coverages,
                subtable: data,
                data: match kind {
                    Kind::Reverse => data,
                    _ => from(data, 2).unwrap_or(&[]),
                },
                offsets: None,
            },
        })
    }

    /// What the numbers of `side` stand for. O(1).
    fn by(&self, side: Side) -> By<'a> {
        match (self.numbers, self.kind) {
            (Numbers::Glyphs, _) => By::Glyph,
            (Numbers::Coverages, _) => By::Coverage(self.subtable),
            (Numbers::Classes, kind) => {
                let at = match kind {
                    Kind::Chained => 4 + 2 * side as usize,
                    _ => 4,
                };
                By::Class(table(self.subtable, word(self.subtable, at).unwrap_or(0)))
            }
        }
    }

    pub fn len(&self) -> usize {
        self.offsets.map_or(1, |offsets| offsets.len() / 2)
    }

    /// Rule `at`, `None` if it never matches. O(1).
    #[inline(always)]
    pub fn get(&self, at: usize) -> Option<Rule<'a>> {
        match self.offsets {
            Some(offsets) => {
                let rule = match number(offsets, at)? {
                    // It counts nothing (N2).
                    0 => &[0; 8],
                    offset => table(self.data, offset),
                };
                Rule::read(self.kind, rule, 0)
            }
            // By coverage, and the first glyph has one too.
            None => Rule::read(self.kind, self.data, 1),
        }
    }

    /// Whether a rule has its first glyph and then exactly `others` as its input,
    /// stopping once `least` is met. O(rules + others × log glyphs of the tables asked).
    pub fn form(&self, work: &Work, others: &[u16], least: Form) -> Form {
        let by = self.by(Side::Input);
        let mut stack = [Name::new(0); 4];
        let mut heap = Vec::new();
        let names = if others.len() <= stack.len() {
            for (slot, &glyph) in stack.iter_mut().zip(others) {
                *slot = Name::new(glyph);
            }
            &mut stack[..others.len()]
        } else {
            heap.extend(others.iter().map(|&glyph| Name::new(glyph)));
            &mut heap[..]
        };
        let limit = usize::try_from(work.left().saturating_sub(1) / 4).unwrap_or(usize::MAX);
        let end = self.len().min(limit);
        let (mut form, mut at) = (Form::None, 0);
        while form < least && at < end {
            let rule = self.get(at).filter(|rule| rule.more() == names.len());
            at += 1;
            let mut fits = |rule: &Rule| {
                let places = (rule.input..).step_by(2);
                (places.zip(&mut *names)).all(|(at, name)| {
                    word(rule.data, at).is_some_and(|its| name.fits(by, its, work))
                })
            };
            if let Some(rule) = rule
                && fits(&rule)
                && rule.is_whole()
            {
                let around = [Side::Backtrack, Side::Lookahead].map(|side| rule.numbers(side));
                form = form.max(match around {
                    [[], []] => Form::Alone,
                    _ => Form::Among,
                });
            }
        }
        work.ask(at + usize::from(form < least && at == limit && at < self.len()));
        form
    }

    /// How far a try looks for which none of the rules fits, if what stands `beside` its
    /// glyph, before it or not, tells that: of [`FEW`] rules by glyph, or of the only one of
    /// a subtable, which `near` then keeps. O(1), so what is paid for the subtable pays
    /// for this too.
    #[inline(always)]
    pub fn rule_out(&self, near: &Near, beside: impl FnOnce(bool) -> Beside) -> Option<Saw> {
        if self.offsets.is_none() {
            near.learn(|| {
                let (side, number) = self.get(0)?.nearest()?;
                Some((side == Side::Backtrack, table(self.subtable, number)))
            });
            return near.rules_out(beside);
        }
        if self.len() == 0 {
            return Some(Saw::First);
        }
        if self.len() >= FEW || !matches!(self.numbers, Numbers::Glyphs) {
            return None;
        }
        if let Some(first) = self.get(0)
            && matches!(first.nearest(), None | Some((Side::Backtrack, _)))
        {
            return None;
        }
        let beside = beside(false);
        let fails = |rule: Rule| match rule.nearest() {
            None | Some((Side::Backtrack, _)) => false,
            Some((_, number)) => beside.0 != number.into(),
        };
        let out =
            beside != Beside::UNKNOWN && (0..self.len()).all(|at| self.get(at).is_none_or(fails));
        out.then_some(Saw::Next)
    }

    /// The first rule that fits around the glyph at `first`, for the lookup
    /// `open`, and the farthest thing asked for. The places of its input
    /// then stand at the end of [`Job::taken`], for the caller to take off. No
    /// rule fits once the work is spent.
    ///
    /// Where a rule fails, most of those behind it fail too, so that place is asked
    /// first: O(rules), and for those left O(numbers), what [`Name::fits`] and the
    /// searches cost that no rule of the try has asked for yet, and all searches where a
    /// glyph may be stepped over.
    #[inline(always)]
    pub fn first_fit(&self, job: &mut Job, open: &Open, first: Place) -> (Option<Fit<'a>>, Saw) {
        let taken = &mut job.taken;
        let start = taken.len();
        let mut around = Around {
            row: &job.row,
            work: job.work,
            views: [&open.outside, &open.view, &open.outside],
            lines: &mut job.lines,
        };
        let ends = &mut job.ends;
        ends.start();
        let works = [job.work, &job.learning];
        let (mut at, mut saw) = (0, Saw::First);
        while at < self.len() && around.work.ask(1) {
            let rule = self.get(at);
            at += 1;
            let Some(rule) = rule else {
                at = ends.behind(at);
                continue;
            };
            if let Some((side, number)) = rule.nearest() {
                let answer = self.ask(&mut around, side, self.by(side), first, 0, number);
                let before = side == Side::Backtrack;
                saw = saw.max(if before { Saw::More } else { around.saw(side) });
                if let Answer::Fails(stands) = answer {
                    let Some(offsets) = self.offsets else {
                        break;
                    };
                    let miss = Miss {
                        side,
                        distance: 0,
                        takes: rule.takes,
                        stands,
                        same: &[],
                    };
                    at = ends.next(self, offsets, at, &miss, works);
                    continue;
                }
                saw = Saw::More;
            }
            let miss = match self.fits(&mut around, &rule, first, taken) {
                // Asked last, as most rules don't fit.
                Ok(places) if rule.is_whole() => return (Some((rule, places)), saw),
                Ok(_) => None,
                Err(miss) => miss,
            };
            at = match (miss, self.offsets) {
                (Some(miss), Some(offsets)) => ends.next(self, offsets, at, &miss, works),
                _ => ends.behind(at),
            };
            taken.truncate(start);
        }
        (None, saw)
    }

    /// Compares `rule` with what stands around `first`, as
    /// [`Rules::first_fit`].
    #[inline(never)]
    fn fits<'r>(
        &self,
        around: &mut Around,
        rule: &Rule<'r>,
        first: Place,
        taken: &mut Vec<Place>,
    ) -> Result<RangeInclusive<Place>, Option<Miss<'r>>> {
        let start = taken.len();
        taken.push(first);
        // Once a side may step over a glyph, the ones after it could begin elsewhere.
        let mut strays = false;
        let last = self.reach(around, rule, Side::Input, first, &mut strays, Some(taken))?;
        let end = self.reach(around, rule, Side::Lookahead, last, &mut strays, None)?;
        let begin = self.reach(around, rule, Side::Backtrack, first, &mut strays, None)?;
        let others = &taken[start + 1..];
        match others.is_empty() || is_at_home(around, !self.places, first, others) {
            true => Ok(begin..=end),
            false => Err(None),
        }
    }

    /// The last glyph that a side of `rule` takes from `from` on, for each number
    /// the nearest that fits, if only skippable ones stand between (S4, S5). All
    /// of them join those `taken`. As [`Rules::first_fit`] for one rule.
    #[inline(always)]
    fn reach<'r>(
        &self,
        around: &mut Around,
        rule: &Rule<'r>,
        side: Side,
        from: Place,
        strays: &mut bool,
        mut taken: Option<&mut Vec<Place>>,
    ) -> Result<Place, Option<Miss<'r>>> {
        let asked = rule.numbers(side);
        if asked.is_empty() {
            return Ok(from);
        }
        let by = self.by(side);
        let (row, work, view) = (around.row, around.work, around.views[side as usize]);
        let (mut place, mut distance, mut stray) = (from, 0, false);
        for number in numbers(asked) {
            match self.ask(around, side, by, from, distance, number) {
                Answer::Fits(next, may_pass) => {
                    place = next;
                    stray |= may_pass;
                }
                Answer::MayPass => {
                    stray = true;
                    break;
                }
                Answer::Fails(stands) => {
                    work.ask(distance + 1);
                    let miss = || Miss {
                        side,
                        distance,
                        takes: rule.takes,
                        stands,
                        same: if stray { &asked[..2 * distance] } else { &[] },
                    };
                    return Err((!*strays).then(miss));
                }
            }
            if let Some(taken) = &mut taken {
                taken.push(place);
            }
            distance += 1;
        }
        work.ask(distance);
        *strays |= stray;
        // One may be stepped over for another, so all from there on search.
        for number in numbers(asked).skip(distance) {
            work.ask(1);
            let behind = side != Side::Backtrack;
            let fits = |glyph| Name::new(glyph).fits(by, number, work);
            let found = row.asked_for(place, view, behind, by.sought(number), fits);
            place = found.ok_or(None)?;
            if let Some(taken) = &mut taken {
                taken.push(place);
            }
        }
        Ok(place)
    }

    /// Whether the glyph on `side` of `from` with `distance` others between fits
    /// `number`, one of those `by` which the rules ask there. What [`Name::fits`]
    /// costs.
    #[inline(always)]
    fn ask(
        &self,
        around: &mut Around,
        side: Side,
        by: By,
        from: Place,
        distance: usize,
        number: u16,
    ) -> Answer {
        let work = around.work;
        match around.met(side, from, distance) {
            Met::One(place, name, may_pass) => match name.fits(by, number, work) {
                true => Answer::Fits(place, may_pass),
                false if may_pass => Answer::MayPass,
                false => Answer::Fails(Stands(Some(name.number(by)))),
            },
            Met::Nothing => Answer::Fails(Stands(None)),
            Met::Off => Answer::MayPass,
        }
    }
}

/// Whether a match may take the glyphs at `others` with the one at `first` (L3, L4).
/// O(others), and as [`skips_ligature`].
fn is_at_home(around: &Around, substitutes: bool, first: Place, others: &[Place]) -> bool {
    let (row, home) = (around.row, around.row[first].home);
    let mut homes = others.iter().map(|&place| row[place].home);
    if home.is_home() {
        let input = around.views[Side::Input as usize];
        homes.all(|other| other == home)
            || substitutes && skips_ligature(row, first, input, around.work)
    } else {
        homes.all(|other| !other.is_home() || home.ligature == other.ligature)
    }
}

/// Whether the flags of a lookup of `GSUB` step over the ligature that the glyph
/// at `place` is at home in (L3). O(glyphs at home there before it).
fn skips_ligature(row: &Row, place: Place, view: &View, work: &Work) -> bool {
    let ligature = row[place].home.ligature;
    (0..place)
        .rev()
        .map(|before| &row[before])
        .take_while(|record| work.pass(1) && record.home.ligature == ligature)
        .find(|record| record.home.is_ligature())
        .is_some_and(|record| view.passes(record))
}

/// The table at `offset` of `data`, an empty one if that is null.
pub(super) fn table(data: &[u8], offset: u16) -> &[u8] {
    match offset {
        0 => &[],
        _ => from(data, offset.into()).unwrap_or(&[]),
    }
}

/// Table `index` of those whose offsets are an [`array()`] at `at` of `data`, an
/// empty one if there are fewer or it is null.
pub(super) fn listed(data: &[u8], at: usize, index: u16) -> &[u8] {
    table(data, number(array(data, at), index.into()).unwrap_or(0))
}

/// The 16-bit numbers whose count stands at `at` of `data`, none where nothing
/// stands.
pub(super) fn array(data: &[u8], at: usize) -> &[u8] {
    part(data, at + 2, count(data, at))
}

pub(super) fn count(data: &[u8], at: usize) -> usize {
    word(data, at).unwrap_or(0).into()
}

/// So many 16-bit numbers at `at` of `data`.
fn part(data: &[u8], at: usize, numbers: usize) -> &[u8] {
    slice(data, at, 2 * numbers).unwrap_or(&[])
}

/// Number `at` of an [`array()`].
pub(super) fn number(array: &[u8], at: usize) -> Option<u16> {
    word(array, 2 * at)
}

/// All numbers of an [`array()`].
pub(super) fn numbers(array: &[u8]) -> impl ExactSizeIterator<Item = u16> {
    array
        .chunks_exact(2)
        .map(|bytes| u16::from_be_bytes([bytes[0], bytes[1]]))
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::shape::substitute::tests::{array, at_work, input, listing};
    use crate::shape::*;
    use crate::tables::layout::flag;
    use crate::tables::layout::tests::coverage1;

    pub fn words(numbers: &[u16]) -> Vec<u8> {
        numbers
            .iter()
            .flat_map(|number| number.to_be_bytes())
            .collect()
    }

    /// A chained context by glyph with one rule for its only first glyph: what
    /// stands before it from there on, the input behind it, what follows that,
    /// and the records.
    pub fn chain(backtrack: &str, input: &str, lookahead: &str, records: &[u16]) -> Vec<u8> {
        chains(&[[backtrack, input, lookahead].map(str::to_owned)], records)
    }

    fn chains(rules: &[[String; 3]], records: &[u16]) -> Vec<u8> {
        let rule = |[backtrack, input, lookahead]: &[String; 3]| {
            let side = |side: &str| array(&side.bytes().map(u16::from).collect::<Vec<_>>());
            let mut rule = side(backtrack);
            // The first glyph is counted, but not written.
            let mut input = side(input);
            input[1] += 1;
            rule.extend(input);
            rule.extend(side(lookahead));
            rule.extend(words(&[records.len() as u16 / 2]));
            rule.extend(words(records));
            rule
        };
        let rules: Vec<_> = rules.iter().map(rule).collect();
        listing(&[1, 0], &[listing(&[], &rules)])
    }

    /// Steps from `place` for each glyph of `asked` as section 4 of `engine.md`
    /// says, one by one, and gives the places taken.
    fn slowly(
        row: &Row,
        mut place: Place,
        asked: &str,
        by: isize,
        flags: u16,
    ) -> Option<Vec<Place>> {
        let syllable = row[place].syllable;
        let mut taken = Vec::new();
        for asked in asked.bytes() {
            loop {
                place = place
                    .checked_add_signed(by)
                    .filter(|&place| place < row.len())?;
                let record = &row[place];
                if record.syllable != syllable {
                    return None;
                }
                if record.is_mark() && flags & flag::IGNORE_MARKS != 0 {
                    continue;
                }
                if record.glyph == asked.into() {
                    taken.push(place);
                    break;
                }
                if record.hidden == 0 {
                    return None;
                }
            }
        }
        Some(taken)
    }

    /// What the first of `rules` that fits at `first` takes, and the input among that,
    /// by [`slowly`].
    fn first_by_steps(
        row: &Row,
        rules: &[[String; 3]],
        first: Place,
        flags: u16,
    ) -> Option<(RangeInclusive<Place>, Vec<Place>)> {
        rules.iter().find_map(|[backtrack, input, lookahead]| {
            let mut taken = vec![first];
            taken.extend(slowly(row, first, input, 1, flags)?);
            let last = taken[taken.len() - 1];
            let ahead = slowly(row, last, lookahead, 1, flags)?;
            let back = slowly(row, first, backtrack, -1, flags)?;
            let start = back.last().copied().unwrap_or(first);
            Some((start..=ahead.last().copied().unwrap_or(last), taken))
        })
    }

    #[test]
    fn a_rule_says_what_it_asks_of_the_nearest_glyph() {
        let rule = |backtrack: &str, input: &str, lookahead: &str| {
            let set = chain(backtrack, input, lookahead, &[]);
            Rules::of(false, 6, &set, 0, 97)
                .expect("rules")
                .get(0)
                .expect("a rule")
                .nearest()
        };
        // The input behind the first glyph, if there is any.
        assert_eq!(rule("de", "bc", "fg"), Some((Side::Input, b'b'.into())));
        // Else what follows it, if anything does.
        assert_eq!(rule("de", "", "fg"), Some((Side::Lookahead, b'f'.into())));
        // Else what stands before it, if anything does: its nearest first, as the font
        // stores a backtrack.
        assert_eq!(rule("de", "", ""), Some((Side::Backtrack, b'd'.into())));
        assert_eq!(rule("", "", ""), None);
    }

    #[test]
    fn the_first_rule_that_fits_is_the_one_found_by_comparing_all() {
        let mut random = 0x9E37_79B9_7F4A_7C15_u64;
        let mut below = |end: u64| {
            random ^= random << 13;
            random ^= random >> 7;
            random ^= random << 17;
            (random % end) as usize
        };
        let mut some = |most: u64, of: &[u8]| -> String {
            let length = below(most + 1);
            (0..length)
                .map(|_| char::from(of[below(of.len() as u64)]))
                .collect()
        };
        let work = Work::of_run(10_000);
        let mut fits = 0;
        for round in 0..2000 {
            let flags = [0, flag::IGNORE_MARKS][round % 2];
            let rules: Vec<[String; 3]> = (0..round % 4)
                .map(|_| [2, 2, 2].map(|most| some(most, b"abm+")))
                .collect();
            let set = chains(&rules, &[]);
            let [before, behind] = [3, 6].map(|most| some(most, b"aabbm+|"));
            let find = |before: &str, behind: &str| {
                let first = before.bytes().filter(|&byte| byte != b'|').count();
                let mut found = None;
                at_work(&format!("{before}a{behind}"), &work, |job| {
                    let listed = Rules::of(false, 6, &set, 0, 97).expect("rules");
                    let input = input(job, flags);
                    let open = Open {
                        data: &set,
                        view: input,
                        outside: input,
                    };
                    let (fit, saw) = listed.first_fit(job, &open, first);
                    let fit = fit.map(|(_, places)| (places, std::mem::take(&mut job.taken)));
                    let expected = first_by_steps(&job.row, &rules, first, flags);
                    assert_eq!(fit, expected, "{rules:?} at {first} of {before}a{behind}");
                    found = Some((fit.is_some(), saw));
                });
                found.expect("a result")
            };
            let (fit, saw) = find(&before, &behind);
            fits += usize::from(fit);
            if saw == Saw::More {
                continue;
            }
            // Then nothing but the next glyph can have mattered.
            let next = behind.find(|character| character != '|').map(|at| at + 1);
            let kept = &behind[..next.unwrap_or(behind.len())];
            let more = next.map_or(String::new(), |_| some(3, b"aabbm+|"));
            assert_eq!(
                find(&some(3, b"aabbm+|"), &format!("{kept}{more}")),
                (fit, saw)
            );
        }
        assert!(fits > 200, "{fits}");
    }

    #[test]
    fn a_long_set_finds_the_same_rule_whatever_the_run_has_met_before() {
        let mut random = 0x9E37_79B9_7F4A_7C15_u64;
        let mut some = |fewest: u64, most: u64, of: &[u8]| -> String {
            let mut below = |end: u64| {
                random ^= random << 13;
                random ^= random >> 7;
                random ^= random << 17;
                random % end
            };
            (0..fewest + below(most + 1 - fewest))
                .map(|_| char::from(of[below(of.len() as u64) as usize]))
                .collect()
        };
        let work = Work::of_run(1_000_000);
        let (mut fits, mut searches) = (0, 0);
        for round in 0..200 {
            let flags = [0, flag::IGNORE_MARKS][round % 2];
            let rules: Vec<[String; 3]> = (0..60)
                .map(|number| {
                    let long = if number % 5 == 4 { 32 } else { 0 };
                    [
                        some(0, 2, b"abm"),
                        some(long, long + 2, b"aaaaaaaaaaab+"),
                        some(0, 3, b"abm+"),
                    ]
                })
                .collect();
            let set = chains(&rules, &[]);
            let text = some(100, 100, b"aaaaaaabbm+|");
            at_work(&text, &work, |job| {
                let input = input(job, flags);
                let open = Open {
                    data: &set,
                    view: input,
                    outside: input,
                };
                let listed = Rules::of(false, 6, &set, 0, 97).expect("rules");
                for first in (0..job.row.len()).chain(0..job.row.len()) {
                    job.lines.iter_mut().for_each(Line::forget);
                    let (fit, _) = listed.first_fit(job, &open, first);
                    let fit = fit.map(|(_, places)| (places, std::mem::take(&mut job.taken)));
                    let expected = first_by_steps(&job.row, &rules, first, flags);
                    assert_eq!(fit, expected, "{rules:?} at {first} of {text}");
                    fits += usize::from(fit.is_some());
                    searches += 1;
                }
            });
        }
        assert!(
            fits > 1000 && searches - fits > 1000,
            "{fits} of {searches}"
        );
    }

    /// Where the first rule that fits stands at each of `tries`, which one run makes
    /// one after the other: the type of the lookup, a subtable with one set for its
    /// first glyph, and the place of this glyph.
    fn in_turn(text: &str, tries: &[(u8, &[u8], Place)]) -> Vec<Option<RangeInclusive<Place>>> {
        let mut found = Vec::new();
        at_work(text, &Work::of_run(9), |job| {
            let input = input(job, 0);
            let open = Open {
                data: &[],
                view: input,
                outside: input,
            };
            for &(kind, set, first) in tries {
                job.lines.iter_mut().for_each(Line::forget);
                let rules = Rules::of(false, kind, set, 0, job.row[first].glyph).expect("rules");
                let (fit, _) = rules.first_fit(job, &open, first);
                job.taken.clear();
                found.push(fit.map(|fit| fit.1));
            }
        });
        found
    }

    #[test]
    fn a_search_leaves_nothing_to_that_of_another_set() {
        let ligatures = |rules: &[[u16; 3]]| {
            let rules: Vec<_> = rules.iter().map(|rule| words(rule)).collect();
            listing(&[1, 0], &[listing(&[], &rules)])
        };
        let [b, c, d, e] = b"bcde".map(u16::from);
        let mut long = vec![[1, 2, b]; 9];
        long.extend([[1, 2, c], [1, 2, d]]);
        // Nine that count no glyph never match, and the next one fails behind a joiner
        // that it may step over.
        let mut other = vec![[1, 0, 0]; 9];
        other.extend([[1, 2, d], [1, 2, e]]);
        // A short set whose first rule counts no glyph either.
        let short = vec![[1, 0, 0], [1, 2, d], [1, 2, e]];
        // A long set whose own list passes through an empty rule and a truncated one.
        let mut mixed = vec![[1, 2, b]; 9];
        mixed.extend([[1, 0, 0], [1, 3, c], [1, 2, c]]);
        let (long, other, short, mixed) = (
            ligatures(&long),
            ligatures(&other),
            ligatures(&short),
            ligatures(&mixed),
        );
        // Four until the long set has its lists.
        let mut tries = vec![(4, &long[..], 0); 4];
        tries.push((4, &other, 2));
        tries.push((4, &long, 0));
        tries.push((4, &short, 2));
        // Four until `mixed` has its lists, then it reaches its last rule past the
        // empty and truncated ones.
        tries.extend([(4, &mixed[..], 0); 5]);
        let found = in_turn("aca+e", &tries);
        assert_eq!(
            found,
            [
                vec![Some(0..=1); 4],
                vec![Some(2..=4), Some(0..=1), Some(2..=4)],
                vec![Some(0..=1); 5],
            ]
            .concat()
        );
    }

    #[test]
    fn a_search_past_a_joiner_leaves_more_than_one_past_its_like() {
        // Classes: a and the joiner are 1, and b, c and d are 2, 3 and 4.
        let ranges = [(b'+', 1), (b'a', 1), (b'b', 2), (b'c', 3), (b'd', 4)];
        let ranges = ranges.map(|(glyph, class)| [glyph.into(), glyph.into(), class]);
        let classes = words(&[&[2, 5], ranges.as_flattened()].concat());
        // Nine ask for 1 and 2 behind an a, and the last one for 3 and 4.
        let mut rules = vec![words(&[3, 0, 1, 2]); 9];
        rules.push(words(&[3, 0, 3, 4]));
        let set = listing(&[], &rules);
        let mut table = words(&[2, 0, 12 + set.len() as u16, 2, 0, 12]);
        table.extend([set, classes].concat());
        // Where an a and a joiner stand before a c, the first nine fail alike. The last
        // one may step over the joiner.
        let mut tries = vec![(5, &table[..], 0); 4];
        tries.push((5, &table, 3));
        let found = in_turn("aaca+cd", &tries);
        assert_eq!(found, [vec![None; 4], vec![Some(3..=6)]].concat());
    }

    /// Chained contexts of one rule each, whose sides ask for these of
    /// `coverages`, and where each begins. The first one has their first glyph.
    fn by_coverage(rules: &[[Vec<usize>; 3]], coverages: &[Vec<u8>]) -> (Vec<u8>, Vec<usize>) {
        let bytes = |rule: &[Vec<usize>; 3]| 12 + 2 * rule.iter().map(Vec::len).sum::<usize>();
        let mut end: usize = rules.iter().map(bytes).sum();
        let mut stands = Vec::new();
        for coverage in coverages {
            stands.push(end);
            end += coverage.len();
        }
        let (mut data, mut starts) = (Vec::new(), Vec::new());
        for [backtrack, input, lookahead] in rules {
            let start = data.len();
            let offset = |&coverage: &usize| (stands[coverage] - start) as u16;
            let mut subtable = vec![3, backtrack.len() as u16];
            subtable.extend(backtrack.iter().map(offset));
            subtable.extend([input.len() as u16 + 1, offset(&0)]);
            subtable.extend(input.iter().map(offset));
            subtable.push(lookahead.len() as u16);
            subtable.extend(lookahead.iter().map(offset));
            subtable.push(0);
            data.extend(words(&subtable));
            starts.push(start);
        }
        data.extend(coverages.concat());
        (data, starts)
    }

    #[test]
    fn a_subtable_finds_what_it_would_without_those_before_it() {
        let mut random = 0x9E37_79B9_7F4A_7C15_u64;
        let mut some = |most: u64, end: u64| -> Vec<usize> {
            let mut below = |end: u64| {
                random ^= random << 13;
                random ^= random >> 7;
                random ^= random << 17;
                (random % end) as usize
            };
            (0..below(most + 1)).map(|_| below(end)).collect()
        };
        let coverages = ["a", "b", "ab", "m", "+bm", "+"].map(|glyphs| {
            let glyphs: Vec<_> = glyphs.bytes().map(u16::from).collect();
            coverage1(&glyphs)
        });
        let work = Work::of_run(100_000);
        let mut fits = 0;
        for round in 0..2000 {
            let rules: Vec<_> = (0..6)
                .map(|_| [4, 2, 3].map(|most| some(most, 6)))
                .collect();
            let (data, starts) = by_coverage(&rules, &coverages);
            let [before, behind] = [7, 7].map(|most| -> String {
                let glyphs = some(most, 7).into_iter();
                glyphs.map(|at| char::from(b"aabmm+|"[at])).collect()
            });
            let first = before.bytes().filter(|&byte| byte != b'|').count();
            at_work(&format!("{before}a{behind}"), &work, |job| {
                let input = input(job, [0, flag::IGNORE_MARKS][round % 2]);
                let mut find = |forget: bool| -> Vec<_> {
                    let find = |&start: &usize| {
                        if forget {
                            job.lines.iter_mut().for_each(Line::forget);
                        }
                        let rules = Rules::of(false, 6, &data[start..], 0, 97).expect("rules");
                        let open = Open {
                            data: &data,
                            view: input,
                            outside: input,
                        };
                        let (fit, saw) = rules.first_fit(job, &open, first);
                        (fit.map(|fit| fit.1), saw, std::mem::take(&mut job.taken))
                    };
                    starts.iter().map(find).collect()
                };
                let alone = find(true);
                fits += alone.iter().filter(|found| found.0.is_some()).count();
                assert_eq!(
                    find(false),
                    alone,
                    "{rules:?} at {first} of {before}a{behind}"
                );
            });
        }
        assert!(fits > 400, "{fits}");
    }

    #[test]
    fn a_rule_asks_what_the_one_before_it_asked_for_the_price_of_a_comparison() {
        let coverages = ["a", "m", "b"].map(|glyph| coverage1(&[glyph.as_bytes()[0].into()]));
        let rule = [vec![1, 1, 1, 2], vec![], vec![2]];
        let (data, starts) = by_coverage(&[rule.clone(), rule], &coverages);
        let work = Work::of_run(1);
        at_work("ammmab", &work, |job| {
            let input = input(job, 0);
            let open = Open {
                data: &data,
                view: input,
                outside: input,
            };
            let costs = [0, 1].map(|at| {
                let rules = Rules::of(false, 6, &data[starts[at]..], 0, 97).expect("rules");
                let before = work.left();
                assert!(rules.first_fit(job, &open, 4).0.is_none());
                before - work.left()
            });
            // The rule, and its five numbers. Before that, a look at each glyph and
            // a question to each coverage too.
            assert_eq!(costs, [4 + 5 + 4 * 5 + 4 * 5, 4 + 4 * 5]);
        });
    }

    #[test]
    fn form_stops_when_work_is_spent() {
        // 400 non-matching ligatures followed by one that matches `a` + `b`.
        let mut set = vec![0u8; 2 + 401 * 2];
        set[0..2].copy_from_slice(&401u16.to_be_bytes());
        let miss = set.len() as u16;
        set.extend(words(&[120, 2, 99]));
        let hit = set.len() as u16;
        set.extend(words(&[120, 2, 98]));
        for at in 0..400 {
            set[2 + 2 * at..4 + 2 * at].copy_from_slice(&miss.to_be_bytes());
        }
        set[2 + 800..4 + 800].copy_from_slice(&hit.to_be_bytes());
        let subtable = listing(&[1, 0], &[set]);
        let rules = Rules::of(false, 4, &subtable, 0, 97).expect("rules");
        let work = Work::of_run(0);
        // Leave room for 10 questions (40 sixteenths + 1): the match at 400 is out of reach.
        work.pass(work.left() - 41);
        assert_eq!(rules.form(&work, &[98], Form::Alone), Form::None);
        assert!(work.spent());
        // With room for all 401 rules, the match is found.
        let plenty = Work::of_run(1);
        assert_eq!(rules.form(&plenty, &[98], Form::Alone), Form::Alone);
        assert!(!plenty.spent());
    }

    #[test]
    fn rule_out_does_not_look_beside_for_empty_or_backtrack_only_sets() {
        let empty = listing(&[1, 0], &[words(&[0])]);
        let rules = Rules::of(false, 4, &empty, 0, 97).expect("empty set");
        let mut looked = false;
        let out = rules.rule_out(&Near::default(), |_| {
            looked = true;
            Beside(98)
        });
        assert_eq!((out, looked), (Some(Saw::First), false));

        // Chained context format 1 with one backtrack-only rule.
        let back = chain("b", "", "", &[]);
        let rules = Rules::of(false, 6, &back, 0, 97).expect("backtrack rule");
        let out = rules.rule_out(&Near::default(), |_| {
            looked = true;
            Beside(99)
        });
        assert_eq!((out, looked), (None, false));
    }
}
