//! Rules: what a ligature, a context or a reverse chain asks of the glyphs
//! around the one that it begins at, and whether they are there.

use std::mem::take;
use std::ops::RangeInclusive;

use super::row::Row;
use super::work::Work;
use super::{Form, Job, Lookup, Place, Saw, Seen, View};
use crate::tables::layout::{class, coverage};
use crate::tables::{from, slice};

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

#[derive(Clone, Copy, Debug)]
enum Kind {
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

    /// What it asks of the glyph `distance` places behind its first one, or
    /// before it if that is negative, as long as nothing is stepped over.
    /// `None` if it asks nothing there. O(1).
    #[inline(always)]
    pub fn asks(&self, distance: isize) -> Option<(Side, u16)> {
        let at = distance.unsigned_abs().checked_sub(1)?;
        let more = self.more();
        let (side, at) = match distance {
            ..0 => (Side::Backtrack, at),
            _ if at < more => return Some((Side::Input, word(self.data, self.input + 2 * at)?)),
            _ => (Side::Lookahead, at - more),
        };
        Some((side, number(self.numbers(side), at)?))
    }
}

/// The rules that a subtable has for its first glyph, in the order in which
/// they are tried.
#[derive(Clone, Copy, Debug)]
pub(super) struct Rules<'a> {
    kind: Kind,
    /// For each [`Side`].
    by: [By<'a>; 3],
    /// The set with its offsets of the rules, or the only rule.
    data: &'a [u8],
    offsets: Option<&'a [u8]>,
}

/// A rule that fits, and the glyphs from the farthest before to the farthest
/// behind that it takes (C5).
pub(super) type Fit<'a> = (Rule<'a>, RangeInclusive<Place>);

impl<'a> Rules<'a> {
    /// The ligatures of the subtable `data` for the glyph with `index` in its
    /// coverage.
    pub fn ligatures(data: &'a [u8], index: u16) -> Rules<'a> {
        let set = listed(data, 4, index);
        Rules::of_set(Kind::Ligature, set, [By::Glyph; 3])
    }

    /// The rules of the context `data`, a `chained` one or not, for `glyph`, which
    /// has `index` in its coverage. O(log classes).
    pub fn context(data: &'a [u8], chained: bool, index: u16, glyph: u16) -> Rules<'a> {
        let kind = match chained {
            true => Kind::Chained,
            false => Kind::Context,
        };
        let classes = |at| table(data, word(data, at).unwrap_or(0));
        match (count(data, 0), chained) {
            (1, _) => Rules::of_set(kind, listed(data, 4, index), [By::Glyph; 3]),
            (2, false) => {
                let set = listed(data, 6, class(classes(4), glyph));
                Rules::of_set(kind, set, [By::Class(classes(4)); 3])
            }
            (2, true) => {
                let set = listed(data, 10, class(classes(6), glyph));
                let by = [4, 6, 8].map(|at| By::Class(classes(at)));
                Rules::of_set(kind, set, by)
            }
            _ => Rules {
                kind,
                by: [By::Coverage(data); 3],
                data: from(data, 2).unwrap_or(&[]),
                offsets: None,
            },
        }
    }

    fn of_set(kind: Kind, set: &'a [u8], by: [By<'a>; 3]) -> Rules<'a> {
        Rules {
            kind,
            by,
            data: set,
            offsets: Some(array(set, 0)),
        }
    }

    /// The one rule of the reverse chain `data`.
    pub fn reverse(data: &'a [u8]) -> Rules<'a> {
        Rules {
            kind: Kind::Reverse,
            by: [By::Coverage(data); 3],
            data,
            offsets: None,
        }
    }

    pub fn len(&self) -> usize {
        self.offsets.map_or(1, |offsets| offsets.len() / 2)
    }

    /// Rule `at`, `None` if it never matches. O(1).
    #[inline(always)]
    pub fn get(&self, at: usize) -> Option<Rule<'a>> {
        match self.offsets {
            Some(offsets) => Rule::read(self.kind, table(self.data, number(offsets, at)?), 0),
            // By coverage, and the first glyph has one too.
            None => Rule::read(self.kind, self.data, 1),
        }
    }

    /// Whether a rule has its first glyph and then exactly `others` as its input.
    /// O(rules + others × log glyphs covered).
    pub fn form(&self, work: &Work, others: &[u16]) -> Form {
        let by = self.by[Side::Input as usize];
        let names: Vec<_> = others.iter().map(|&glyph| by.name(glyph)).collect();
        let mut form = Form::None;
        for at in 0..self.len() {
            if form == Form::Alone || !work.charge(1) {
                break;
            }
            let Some(rule) = self.get(at) else {
                continue;
            };
            let input = numbers(rule.numbers(Side::Input));
            if input.len() == names.len()
                && input.zip(&names).all(|(number, name)| name.fits(number))
            {
                let around = [Side::Backtrack, Side::Lookahead].map(|side| rule.numbers(side));
                form = form.max(match around {
                    [[], []] => Form::Alone,
                    _ => Form::Among,
                });
            }
        }
        form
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
        // The nearest glyph as input, and as what stands behind it.
        let mut nearest = [None, None];
        let (mut at, mut saw) = (0, Saw::First);
        while at < self.len() && job.work.charge(1) {
            let rule = self.get(at);
            at += 1;
            let Some(rule) = rule else {
                continue;
            };
            if let Some((side, number)) = rule.asks(1) {
                let (view, by) = (views[side as usize], self.by[side as usize]);
                let nearest = nearest[usize::from(side == Side::Lookahead)]
                    .get_or_insert_with(|| Nearest::find(&job.row, first, view, by));
                saw = saw.max(nearest.saw);
                if !nearest.name.fits(number) {
                    at = self.pass_over(at, side, nearest.name, job.work);
                    continue;
                }
                saw = Saw::More;
            } else if rule.asks(-1).is_some() {
                saw = Saw::More;
            }
            if let Some(places) = self.fits(job, views, &rule, first, taken) {
                return (Some((rule, places)), saw);
            }
        }
        (None, saw)
    }

    /// The first rule from `at` on that doesn't ask for another nearest glyph on
    /// `side` than `name`. A loop of its own, as most rules of a long list end
    /// here. O(rules passed over), by coverage × log glyphs.
    #[inline(never)]
    fn pass_over(&self, mut at: usize, side: Side, name: Name, work: &Work) -> usize {
        while at < self.len()
            && let Some((asked, number)) = self.get(at).and_then(|rule| rule.asks(1))
            && asked == side
            && !name.fits(number)
            && work.charge(1)
        {
            at += 1;
        }
        at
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
        for number in numbers(rule.numbers(side)) {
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

/// The glyph directly behind the first one that the flags leave.
struct Nearest<'a> {
    name: Name<'a>,
    /// How far the search for it looked.
    saw: Saw,
}

impl Nearest<'_> {
    /// That behind `first`, as `by` names it. O(passed over + log classes).
    fn find<'a>(row: &Row, first: Place, view: &View, by: By<'a>) -> Nearest<'a> {
        let behind = first + 1;
        let ends = behind >= row.stretch().end
            || view.inside && row[behind].syllable != row[first].syllable;
        let seen = row.next(first, view);
        let name = match seen {
            Seen::At { may_pass: true, .. } => Name::Any,
            Seen::At {
                place, on: true, ..
            } => by.name(row[place].glyph),
            _ => Name::Nothing,
        };
        let saw = match seen {
            Seen::End if ends => Saw::Next,
            Seen::At { place, .. } if place == behind => Saw::Next,
            _ => Saw::More,
        };
        Nearest { name, saw }
    }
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

/// The 16-bit number at `at` of `data`.
fn word(data: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_be_bytes(*data.get(at..)?.first_chunk()?))
}

fn count(data: &[u8], at: usize) -> usize {
    word(data, at).unwrap_or(0).into()
}

/// So many 16-bit numbers at `at` of `data`.
fn part(data: &[u8], at: usize, numbers: usize) -> &[u8] {
    slice(data, at, 2 * numbers).unwrap_or(&[])
}

/// Number `at` of an [`array`].
pub(super) fn number(array: &[u8], at: usize) -> Option<u16> {
    word(array, 2 * at)
}

/// All numbers of an [`array`].
pub(super) fn numbers(array: &[u8]) -> impl ExactSizeIterator<Item = u16> {
    array
        .chunks_exact(2)
        .map(|bytes| u16::from_be_bytes([bytes[0], bytes[1]]))
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::substitute::tests::{array, at_work, listing, lookup};
    use super::super::*;
    use super::*;
    use crate::tables::layout::flag;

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

    #[test]
    fn a_rule_says_what_it_asks_at_each_distance() {
        let set = chain("de", "bc", "fg", &[]);
        let rule = Rules::context(&set, true, 0, 97).get(0).expect("a rule");
        let asked = [
            (Side::Backtrack, b'e'),
            (Side::Backtrack, b'd'),
            (Side::Input, b'b'),
            (Side::Input, b'c'),
            (Side::Lookahead, b'f'),
            (Side::Lookahead, b'g'),
        ];
        for (distance, (side, glyph)) in [-2, -1, 1, 2, 3, 4].into_iter().zip(asked) {
            assert_eq!(rule.asks(distance), Some((side, glyph.into())));
        }
        assert_eq!([-3, 0, 5].map(|distance| rule.asks(distance)), [None; 3]);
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
                    let listed = Rules::context(&set, true, 0, 97);
                    let (fit, saw) = listed.first_fit(job, &lookup(6, flags), first);
                    let fit = fit.map(|(_, places)| (places, take(&mut job.taken)));
                    let expected = rules.iter().find_map(|[backtrack, input, lookahead]| {
                        let mut taken = vec![first];
                        taken.extend(slowly(&job.row, first, input, 1, flags)?);
                        let last = taken[taken.len() - 1];
                        let ahead = slowly(&job.row, last, lookahead, 1, flags)?;
                        let back = slowly(&job.row, first, backtrack, -1, flags)?;
                        let start = back.last().copied().unwrap_or(first);
                        Some((start..=ahead.last().copied().unwrap_or(last), taken))
                    });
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
}
