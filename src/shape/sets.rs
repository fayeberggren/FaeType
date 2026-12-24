//! Which rules of a set a try can pass over once one has failed.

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
pub(super) struct Miss {
    pub side: Side,
    /// How many glyphs stand nearer on that side.
    pub distance: usize,
    /// How many the rule takes.
    pub takes: usize,
    pub stands: Stands,
}

/// What rules out a rule that asks for something at the place of a [`Miss`].
#[derive(Clone, Copy, Debug)]
struct Test {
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
}

impl Test {
    /// For a rule of this `kind`. O(1).
    #[inline(always)]
    fn new(kind: Kind, miss: &Miss) -> Test {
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
        }
    }

    /// Whether `rule` fails there too. O(1).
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
        })
    }
}

/// The first of `rules`, whose offsets in their set are `offsets`, from `at` on that
/// `miss` doesn't rule out. O(rules passed over).
#[inline(never)]
pub(super) fn next(rules: &Rules, offsets: &[u8], at: usize, miss: &Miss, work: &Work) -> usize {
    let test = Test::new(rules.kind, miss);
    let mut next = at;
    while let Some(offset) = number(offsets, next)
        && test.rules_out(table(rules.data, offset))
    {
        next += 1;
    }
    work.ask(next - at);
    next
}
