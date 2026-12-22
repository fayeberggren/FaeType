//! Rules: what a ligature, a context or a reverse chain asks of the glyphs
//! around the one that it begins at, and whether they are there.

use std::mem::take;
use std::ops::RangeInclusive;

use super::row::Row;
use super::{Job, Lookup, Place, Saw, Seen, View};
use crate::tables::layout::{class, coverage};
use crate::tables::{from, slice, u16_at};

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

/// A glyph as the numbers of a side name it, looked up once for all rules that
/// ask for it.
#[derive(Clone, Copy, Debug)]
pub(super) enum Name<'a> {
    Number(u16),
    In(&'a [u8], u16),
    /// None names it: it isn't there, or not to be taken.
    Nothing,
    /// It may be stepped over, so it ends no rule.
    Any,
}

impl<'a> By<'a> {
    /// O(log classes).
    pub fn name(self, glyph: u16) -> Name<'a> {
        match self {
            By::Glyph => Name::Number(glyph),
            By::Class(classes) => Name::Number(class(classes, glyph)),
            By::Coverage(subtable) => Name::In(subtable, glyph),
        }
    }
}

impl Name<'_> {
    /// Whether `number` asks for the glyph. O(1), by coverage O(log glyphs).
    pub fn fits(self, number: u16) -> bool {
        match self {
            Name::Number(name) => name == number,
            Name::In(subtable, glyph) => coverage(table(subtable, number), glyph).is_some(),
            Name::Nothing => false,
            Name::Any => true,
        }
    }
}

/// A rule as the font has it.
#[derive(Clone, Copy, Debug)]
pub(super) struct Rule<'a> {
    /// The numbers of each [`Side`], from the first glyph outwards.
    sides: [&'a [u8]; 3],
    /// What it does: the bytes of a ligature, or the substitutes of a reverse
    /// chain.
    pub then: &'a [u8],
}

impl<'a> Rule<'a> {
    fn ligature(data: &'a [u8]) -> Option<Rule<'a>> {
        // One that counts no parts never matches (N2).
        let more = count(data, 2).checked_sub(1)?;
        Some(Rule {
            sides: [&[], part(data, 4, more), &[]],
            then: data,
        })
    }

    fn reverse(data: &'a [u8]) -> Option<Rule<'a>> {
        let backtrack = array(data, 4);
        let behind = 6 + backtrack.len();
        let lookahead = array(data, behind);
        Some(Rule {
            sides: [backtrack, &[], lookahead],
            then: array(data, behind + 2 + lookahead.len()),
        })
    }

    /// What it asks of the glyph `distance` places behind its first one, or
    /// before it if that is negative, as long as nothing is stepped over.
    /// `None` if it asks nothing there. O(1).
    pub fn asks(&self, distance: isize) -> Option<(Side, u16)> {
        let at = distance.unsigned_abs().checked_sub(1)?;
        let input = self.sides[Side::Input as usize].len() / 2;
        let (side, at) = match distance {
            ..0 => (Side::Backtrack, at),
            _ if at < input => (Side::Input, at),
            _ => (Side::Lookahead, at - input),
        };
        Some((side, number(self.sides[side as usize], at)?))
    }
}

/// The rules that a subtable has for its first glyph, in the order in which
/// they are tried.
#[derive(Clone, Copy, Debug)]
pub(super) struct Rules<'a> {
    /// For each [`Side`].
    by: [By<'a>; 3],
    /// The set with its offsets of the rules, or the only rule.
    data: &'a [u8],
    offsets: Option<&'a [u8]>,
    read: fn(&'a [u8]) -> Option<Rule<'a>>,
}

/// A rule that fits, and the glyphs from the farthest before to the farthest
/// behind that it takes (C5).
pub(super) type Fit<'a> = (Rule<'a>, RangeInclusive<Place>);

impl<'a> Rules<'a> {
    /// The ligatures of the subtable `data` for the glyph with `index` in its
    /// coverage.
    pub fn ligatures(data: &'a [u8], index: u16) -> Rules<'a> {
        let set = listed(data, 4, index);
        Rules {
            by: [By::Glyph; 3],
            data: set,
            offsets: Some(array(set, 0)),
            read: Rule::ligature,
        }
    }

    /// The one rule of the reverse chain `data`.
    pub fn reverse(data: &'a [u8]) -> Rules<'a> {
        Rules {
            by: [By::Coverage(data); 3],
            data,
            offsets: None,
            read: Rule::reverse,
        }
    }

    pub fn len(&self) -> usize {
        self.offsets.map_or(1, |offsets| offsets.len() / 2)
    }

    /// Rule `at`, `None` if it never matches. O(1).
    pub fn get(&self, at: usize) -> Option<Rule<'a>> {
        (self.read)(match self.offsets {
            Some(offsets) => table(self.data, number(offsets, at)?),
            None => self.data,
        })
    }

    /// The first rule that fits around the glyph at `first` under `lookup`, and
    /// the farthest thing asked for. The places of its input then stand at the
    /// end of [`Job::taken`], for the caller to take off. No rule fits once the
    /// work is spent.
    ///
    /// The nearest glyph behind is looked up once and ends most rules with one
    /// comparison: O(rules), and for those left O(numbers × log glyphs + glyphs
    /// stepped over).
    pub fn first_fit(
        &self,
        job: &mut Job,
        lookup: &Lookup,
        first: Place,
    ) -> (Option<Fit<'a>>, Saw) {
        let mut taken = take(&mut job.taken);
        let found = self.find(job, lookup, first, &mut taken);
        job.taken = taken;
        found
    }

    fn find(
        &self,
        job: &Job,
        lookup: &Lookup,
        first: Place,
        taken: &mut Vec<Place>,
    ) -> (Option<Fit<'a>>, Saw) {
        let (input, around) = (job.input(lookup), job.around(lookup));
        let views = [&around, &input, &around];
        let (mut nearest, mut saw) = ([None; 3], Saw::First);
        for at in 0..self.len() {
            if !job.work.charge(1) {
                break;
            }
            let Some(rule) = self.get(at) else {
                continue;
            };
            if let Some((side, number)) = rule.asks(1) {
                let (view, by) = (views[side as usize], self.by[side as usize]);
                let (name, seen) = *nearest[side as usize]
                    .get_or_insert_with(|| name_nearest(&job.row, first, view, by));
                saw = saw.max(seen);
                if !name.fits(number) {
                    continue;
                }
            }
            if rule.sides.iter().any(|side| !side.is_empty()) {
                saw = Saw::More;
            }
            if let Some(places) = self.fits(job, views, &rule, first, taken) {
                return (Some((rule, places)), saw);
            }
        }
        (None, saw)
    }

    /// Compares `rule` with what stands around `first`, as
    /// [`Rules::first_fit`].
    fn fits(
        &self,
        job: &Job,
        views: [&View; 3],
        rule: &Rule,
        first: Place,
        taken: &mut Vec<Place>,
    ) -> Option<RangeInclusive<Place>> {
        let start = taken.len();
        taken.push(first);
        let mut skips = None;
        let last = self.reach(job, views, rule, Side::Input, first, |place| {
            taken.push(place);
            let (home, other) = (job.row[first].home, job.row[place].home);
            if home.is_home() {
                // L3.
                home == other || *skips.get_or_insert_with(|| skips_ligature(job, first, views[1]))
            } else {
                // L4.
                !other.is_home() || home.ligature == other.ligature
            }
        });
        let places = last.and_then(|last| {
            let end = self.reach(job, views, rule, Side::Lookahead, last, |_| true)?;
            let start = self.reach(job, views, rule, Side::Backtrack, first, |_| true)?;
            Some(start..=end)
        });
        if places.is_none() {
            taken.truncate(start);
        }
        places
    }

    /// The last glyph that a side of `rule` takes from `place` on, for each
    /// number the nearest that fits, if only skippable ones stand between (S4,
    /// S5). `None` if a number finds none or `take` refuses one.
    /// O(numbers × log glyphs + glyphs stepped over).
    fn reach(
        &self,
        job: &Job,
        views: [&View; 3],
        rule: &Rule,
        side: Side,
        mut place: Place,
        mut take: impl FnMut(Place) -> bool,
    ) -> Option<Place> {
        let (view, by) = (views[side as usize], self.by[side as usize]);
        for number in numbers(rule.sides[side as usize]) {
            loop {
                let seen = match side {
                    Side::Backtrack => job.row.before(place, view),
                    _ => job.row.next(place, view),
                };
                let Seen::At {
                    place: at,
                    may_pass,
                    on,
                } = seen
                else {
                    return None;
                };
                job.work.pass(1);
                place = at;
                if on && by.name(job.row[place].glyph).fits(number) {
                    if !take(place) {
                        return None;
                    }
                    break;
                }
                if !may_pass {
                    return None;
                }
            }
        }
        Some(place)
    }
}

/// The glyph directly behind the one at `place` that the flags leave, as `by`
/// names it, and how far that looked. O(passed over + log classes).
fn name_nearest<'a>(row: &Row, place: Place, view: &View, by: By<'a>) -> (Name<'a>, Saw) {
    let behind = place + 1;
    let seen = row.next(place, view);
    let ends =
        behind >= row.stretch().end || view.inside && row[behind].syllable != row[place].syllable;
    let saw = match seen {
        Seen::End if ends => Saw::Next,
        Seen::At { place, .. } if place == behind => Saw::Next,
        _ => Saw::More,
    };
    let name = match seen {
        Seen::At { may_pass: true, .. } => Name::Any,
        Seen::At {
            place, on: true, ..
        } => by.name(row[place].glyph),
        _ => Name::Nothing,
    };
    (name, saw)
}

/// Whether the flags of a lookup of `GSUB` step over the ligature that the glyph
/// at `place` is at home in (L3). O(glyphs at home there before it).
fn skips_ligature(job: &Job, place: Place, view: &View) -> bool {
    let ligature = job.row[place].home.ligature;
    job.entry < job.recipe.placing
        && (0..place)
            .rev()
            .map(|before| &job.row[before])
            .take_while(|record| job.work.pass(1) && record.home.ligature == ligature)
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

/// Table `index` of those whose offsets are an [`array`] at `at` of `data`, an
/// empty one if there are fewer or it is null.
pub(super) fn listed(data: &[u8], at: usize, index: u16) -> &[u8] {
    table(data, number(array(data, at), index.into()).unwrap_or(0))
}

/// The 16-bit numbers whose count stands at `at` of `data`, none where nothing
/// stands.
pub(super) fn array(data: &[u8], at: usize) -> &[u8] {
    part(data, at + 2, count(data, at))
}

fn count(data: &[u8], at: usize) -> usize {
    u16_at(data, at).unwrap_or(0).into()
}

/// So many 16-bit numbers at `at` of `data`.
fn part(data: &[u8], at: usize, numbers: usize) -> &[u8] {
    slice(data, at, 2 * numbers).unwrap_or(&[])
}

/// Number `at` of an [`array`].
pub(super) fn number(array: &[u8], at: usize) -> Option<u16> {
    u16_at(array, 2 * at).ok()
}

/// All numbers of an [`array`].
pub(super) fn numbers(array: &[u8]) -> impl ExactSizeIterator<Item = u16> {
    array
        .chunks_exact(2)
        .map(|bytes| u16::from_be_bytes([bytes[0], bytes[1]]))
}
