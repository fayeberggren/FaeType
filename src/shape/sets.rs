//! Long sets of rules: which of them a try can pass over once some have failed, and
//! what a run keeps of that, as the same letters mostly stand together again.

use std::mem::replace;

use super::compare::{Kind, Rules, Side, count, number, table};
use super::work::Work;
use crate::tables::word;

/// What stands where a rule fails: a glyph with this number, by coverage with none,
/// or nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Stands(pub Option<u16>);

/// Where a rule of a set fails, and all others that ask for something there but for
/// what stands there.
#[derive(Clone, Copy, Debug)]
pub(super) struct Miss<'a> {
    pub side: Side,
    /// How many glyphs stand nearer on that side.
    pub distance: usize,
    /// How many the rule takes.
    pub takes: usize,
    pub stands: Stands,
    /// The numbers that the rule asks for nearer on that side, if another one could step
    /// over what stands there. Those that ask for the same don't.
    pub same: &'a [u8],
}

impl Miss<'_> {
    /// A number for it, above 0, among the misses of rules that take as many: what stands
    /// where. `None` if it finds no room.
    fn name(&self) -> Option<u32> {
        let stood = self.stands.0.map_or(1 << 16, u32::from);
        let side = (self.side as usize + 1) << 1 | usize::from(!self.same.is_empty());
        let place = side << 12 | self.distance;
        (self.distance < 1 << 12).then_some((place as u32) << 17 | stood)
    }
}

/// What rules out a rule that asks for something at the place of a [`Miss`].
#[derive(Clone, Copy, Debug)]
struct Test<'a> {
    /// Whether it has its glyphs before the first one in front.
    behind: bool,
    /// How many glyphs it takes if it asks for the same place, or 0 if that doesn't
    /// matter.
    takes: usize,
    /// Where it counts what it asks for on that side, how many there are at least, and
    /// where the number for that place stands.
    counted: usize,
    fewest: usize,
    number: usize,
    stands: Stands,
    /// As in the [`Miss`].
    same: &'a [u8],
}

impl<'a> Test<'a> {
    /// For a rule of this `kind`. O(1).
    #[inline(always)]
    fn new(kind: Kind, miss: &Miss<'a>) -> Test<'a> {
        let takes = miss.takes.max(1);
        let ahead = miss.side == Side::Lookahead;
        let (counted, first) = match (miss.side, kind) {
            (Side::Input, Kind::Ligature) => (2, 4),
            (Side::Input, Kind::Context) => (0, 4),
            (Side::Lookahead, _) => (2 * takes, 2 * takes + 2),
            _ => (0, 2),
        };
        Test {
            behind: miss.side != Side::Backtrack && matches!(kind, Kind::Chained),
            takes: if ahead { takes } else { 0 },
            counted,
            // The first glyph of the input is counted and has no number.
            fewest: miss.distance + 1 + usize::from(miss.side == Side::Input),
            number: first + 2 * miss.distance,
            stands: miss.stands,
            same: miss.same,
        }
    }

    /// Whether `rule` fails there too. O(numbers nearer), of which one question covers
    /// many.
    #[inline(always)]
    fn rules_out(&self, rule: &[u8]) -> bool {
        let start = match self.behind {
            true => 2 + 2 * count(rule, 0),
            false => 0,
        };
        let rule = rule.get(start..).unwrap_or(&[]);
        word(rule, self.number).is_some_and(|number| {
            self.stands != Stands(Some(number))
                && count(rule, self.counted) >= self.fewest
                && (self.takes == 0 || count(rule, 0).max(1) == self.takes)
                && (self.same.is_empty()
                    || rule.get(self.number - self.same.len()..self.number) == Some(self.same))
        })
    }

    /// What it costs to ask it one rule. O(1).
    fn questions(&self) -> usize {
        1 + self.same.len() / 64
    }
}

/// The rules from which on a set is long, and those of the longest that [`Ends`] takes
/// in.
const LONG: usize = 8;
const LONGEST: usize = 1 << 12;

/// The places for what is kept at first and at most.
const FIRST: usize = 64;
const MOST: usize = 1 << 10;

/// How many rules are read or listed when [`Ends`] starts anew. A set counts as sixteen.
const FULL: usize = 1 << 14;

/// No rule of a set that is taken in.
const END: u16 = u16::MAX;

/// Stands for a rule that asks for no number on the side at hand, or for this one.
const ANY: u16 = u16::MAX;

/// Stands for a set whose rules haven't been read into [`Ends::nearest`] yet.
const UNREAD: u32 = u32::MAX;

/// A long set of rules that a run has searched.
#[derive(Clone, Copy, Debug)]
struct Set {
    /// Where it stands, and what its rules are.
    is: (usize, Kind),
    /// How many of its rules were passed over one by one.
    passed: u32,
    /// Where in [`Ends::nearest`] its rules begin, or [`UNREAD`].
    first: u32,
}

/// Which rules the searches of a run through long sets have left, each time that one
/// failed. A search comes from its set to the list of those that its first miss leaves,
/// from there to the list of those that the next one leaves too, and so on. As this
/// costs more than one search, a set is taken in once as many of its rules were passed
/// over as it has.
#[derive(Debug, Default)]
pub(super) struct Ends {
    sets: Vec<Set>,
    /// What each rule asks of the nearest glyph on the side on which the first one of its
    /// set asks for that, or [`ANY`].
    nearest: Vec<u16>,
    /// What a search was at, the name of the miss, and the list that it came to, or the
    /// address of a set, its name, and its place in `sets`. Each stands at its
    /// [`Ends::place`], where the latest one stays.
    known: Vec<[u32; 3]>,
    /// How many of those there have been.
    kept: usize,
    /// The lists: rules by their places in their set, and [`END`] behind the last one.
    left: Vec<u16>,
    /// The place in `sets` of the latest one that a search began in.
    set: usize,
    /// What the search at work is at if it is remembered so far: that place, or behind
    /// [`LISTS`] the one of its rule in `left`.
    at: Option<u32>,
}

/// Behind the place of any set.
const LISTS: u32 = 1 << 31;

impl Ends {
    /// Forgets which search was at work, before a set is searched. O(1).
    pub fn start(&mut self) {
        self.at = None;
    }

    /// The first of `rules`, whose offsets in their set are `offsets`, from `at` on that
    /// `miss` doesn't rule out, nor one of those before it in a search that is
    /// remembered, or a number past them. The rule before `at` has failed there.
    /// O(rules left before), or O(1) if the search is known.
    #[inline(always)]
    pub fn next(
        &mut self,
        rules: &Rules,
        offsets: &[u8],
        at: usize,
        miss: &Miss,
        works: [&Work; 2],
    ) -> usize {
        // Most sets have one rule.
        match 2 * at < offsets.len() {
            true => self.pass_over(rules, offsets, at, miss, works),
            false => at,
        }
    }

    /// As [`Ends::next`], where there is a rule at `at`.
    #[inline(never)]
    fn pass_over(
        &mut self,
        rules: &Rules,
        offsets: &[u8],
        at: usize,
        miss: &Miss,
        [work, learning]: [&Work; 2],
    ) -> usize {
        let test = Test::new(rules.kind, miss);
        let long = (LONG..=LONGEST).contains(&(offsets.len() / 2)) && !learning.spent();
        let set = (rules.data.as_ptr().addr(), rules.kind);
        // The first rule of a set begins a search, and any other one goes on with it.
        if long && at == 1 {
            self.begin(rules, set, learning);
        }
        if let (Some(from), Some(name)) = (self.at, miss.name())
            && long
            && self.left.len() < FULL
        {
            return self.search(rules, offsets, from, (miss, name), &test, learning);
        }
        self.at = None;
        let mut next = at;
        if !test.behind && test.takes == 0 && test.same.is_empty() {
            let (counted, fewest, at_num, stands) =
                (test.counted, test.fewest, test.number, test.stands);
            for pair in offsets[2 * at..].chunks_exact(2) {
                let rule = table(rules.data, u16::from_be_bytes([pair[0], pair[1]]));
                let out = word(rule, at_num)
                    .is_some_and(|n| stands != Stands(Some(n)) && count(rule, counted) >= fewest);
                if !out {
                    break;
                }
                next += 1;
            }
        } else {
            while let Some(offset) = number(offsets, next)
                && test.rules_out(table(rules.data, offset))
            {
                next += 1;
            }
        }
        work.ask((next - at) * test.questions());
        if let Some(its) = self.sets.get_mut(self.set)
            && its.is == set
        {
            its.passed = its.passed.saturating_add((next - at) as u32);
        }
        next
    }

    /// As [`Ends::next`], where the rule before `at` has failed for more than what stands
    /// somewhere. O(1).
    #[inline(always)]
    pub fn behind(&mut self, at: usize) -> usize {
        // All but the first of the rules that are left.
        self.at = self.at.filter(|&its| its >= LISTS);
        self.at.as_mut().map_or(at, |its| {
            *its += 1;
            self.left[(*its - LISTS) as usize].into()
        })
    }

    /// Begins a search at the first of `rules`, which is remembered if its `set` is taken
    /// in. O(1), and O(rules) when it is.
    fn begin(&mut self, rules: &Rules, set: (usize, Kind), learning: &Work) {
        let listed = self.left.len().max(16 * self.sets.len());
        if listed.max(self.nearest.len()) >= FULL {
            *self = Ends::default();
        }
        // A miss has a name above any of these (at least 1 << 30).
        let (low, high) = (set.0 as u32, (set.0 as u64 >> 32) as u32);
        let name = ((high << 3) & ((1 << 29) - 1)) | (set.1 as u32 + 1);
        let place = self
            .known(low, name)
            .filter(|&place| {
                self.sets
                    .get(place as usize)
                    .is_some_and(|its| its.is == set)
            })
            .unwrap_or_else(|| {
                self.sets.push(Set {
                    is: set,
                    passed: 0,
                    first: UNREAD,
                });
                self.keep([low, name, self.sets.len() as u32 - 1])
            });
        self.set = place as usize;
        let its = &mut self.sets[self.set];
        if its.first == UNREAD && its.passed as usize >= rules.len() {
            its.first = self.nearest.len() as u32;
            let side = side_of(rules);
            self.nearest.reserve_exact(rules.len());
            self.nearest.extend((0..rules.len()).map(|at| {
                match rules.get(at).and_then(|rule| rule.nearest()) {
                    Some((its, number)) if Some(its) == side => number,
                    _ => ANY,
                }
            }));
            learning.ask(rules.len());
        }
        self.at = (its.first != UNREAD).then_some(place);
    }

    /// As [`Ends::next`] in a set that is taken in. O(rules left), or O(1) if the search
    /// is known.
    fn search(
        &mut self,
        rules: &Rules,
        offsets: &[u8],
        from: u32,
        (miss, name): (&Miss, u32),
        test: &Test,
        learning: &Work,
    ) -> usize {
        let list = self.known(from, name).unwrap_or_else(|| {
            let start = self.left.len();
            let out = |rule: u16| {
                let offset = number(offsets, rule.into()).unwrap_or(0);
                test.rules_out(table(rules.data, offset))
            };
            let mut asked = 0;
            if from < LISTS {
                let first = self.sets[from as usize].first as usize;
                let all = &self.nearest[first..first + rules.len()];
                let sure = miss.same.is_empty();
                let is_nearest = miss.distance == 0 && Some(miss.side) == side_of(rules);
                // If the rule failed farther out, what it asks for stands nearest.
                let stands = match is_nearest {
                    true => miss.stands.0.unwrap_or(ANY),
                    false => all[0],
                };
                let fails = |its: u16| sure & (its != ANY) & (its != stands);
                for (at, eight) in (0..).step_by(8).zip(all.chunks(8)) {
                    if eight.iter().fold(true, |all, its| all & fails(*its)) {
                        continue;
                    }
                    for (rule, &its) in (at..).zip(eight) {
                        if rule > 0 && !fails(its) {
                            asked += 1;
                            if !out(rule) {
                                self.left.push(rule);
                            }
                        }
                    }
                }
                learning.pass(all.len() as u64);
            } else {
                // Behind the rule that has failed.
                let mut place = (from - LISTS) as usize + 1;
                while self.left[place] != END {
                    if !out(self.left[place]) {
                        self.left.push(self.left[place]);
                    }
                    (place, asked) = (place + 1, asked + 1);
                }
            }
            self.left.push(END);
            learning.ask(asked * test.questions());
            self.keep([from, name, LISTS + start as u32])
        });
        self.at = Some(list);
        self.left[(list - LISTS) as usize].into()
    }

    /// Where what is kept for `name` from `at` stands. O(1).
    fn place(&self, at: u32, name: u32) -> usize {
        let key = u64::from(at) << 32 | u64::from(name);
        let last = self.known.len().wrapping_sub(1);
        (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize & last
    }

    /// What is kept for `name` from `at`. O(1).
    fn known(&self, at: u32, name: u32) -> Option<u32> {
        let its = self.known.get(self.place(at, name))?;
        (its[..2] == [at, name]).then_some(its[2])
    }

    /// Keeps `new`, and gives its last number. O(1), and O(places) where they double.
    fn keep(&mut self, new: [u32; 3]) -> u32 {
        if 4 * self.kept >= 3 * self.known.len() && self.known.len() < MOST {
            let more = vec![[0; 3]; (2 * self.known.len()).max(FIRST)];
            // Each has a name above 0.
            for its in replace(&mut self.known, more) {
                if its[1] > 0 {
                    let place = self.place(its[0], its[1]);
                    self.known[place] = its;
                }
            }
        }
        let place = self.place(new[0], new[1]);
        self.known[place] = new;
        self.kept += 1;
        new[2]
    }
}

/// The side on which the first of `rules` asks for the nearest glyph. O(1).
fn side_of(rules: &Rules) -> Option<Side> {
    rules.get(0)?.nearest().map(|its| its.0)
}
