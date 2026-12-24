//! The glyphs around the one that a lookup is tried at, found once for all the
//! rules of its subtables. Each keeps the last answer of a table too, as rules
//! side by side mostly ask for the same.

use super::compare::{By, Side};
use super::row::Row;
use super::work::Work;
use super::{Place, Saw, Seen, View};
use crate::tables::layout::{class, coverage};

/// A glyph as the numbers of rules name it.
#[derive(Clone, Copy, Debug)]
pub(super) struct Name {
    glyph: u16,
    /// What the table asked last says of it: its class, or 1 if a coverage has it
    /// and else 0.
    says: u16,
    /// Where that table stands, and whether it is a coverage.
    asked: (usize, bool),
}

impl Name {
    pub fn new(glyph: u16) -> Name {
        Name {
            glyph,
            says: 0,
            asked: (0, false),
        }
    }

    /// Whether `number`, of a side whose numbers go `by` that, asks for the glyph.
    /// O(1), but O(log glyphs of the table) if another one was asked last.
    #[inline(always)]
    pub fn fits(&mut self, by: By, number: u16, work: &Work) -> bool {
        let (table, covers) = match by {
            By::Glyph => return self.glyph == number,
            By::Class(classes) => (classes, false),
            By::Coverage(_) => (by.table(number), true),
        };
        let asked = (table.as_ptr().addr(), covers);
        if self.asked != asked {
            work.ask(1);
            self.asked = asked;
            self.says = match covers {
                true => coverage(table, self.glyph).is_some().into(),
                false => class(table, self.glyph),
            };
        }
        self.says == if covers { 1 } else { number }
    }

    /// The number that asks for the glyph `by` glyph or class, once one has been
    /// compared.
    pub fn number(&self, by: By) -> u16 {
        match by {
            By::Glyph => self.glyph,
            _ => self.says,
        }
    }
}

/// What a rule's next number is compared with.
pub(super) enum Met<'l> {
    /// The next glyph, and whether it may be stepped over (S5).
    One(Place, &'l mut Name, bool),
    /// None is to be taken: the row or the syllable ends, or the feature is off
    /// there.
    Nothing,
    /// The feature is off there, but the glyph may be stepped over.
    Off,
}

/// What comes behind the glyphs known.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Rest {
    #[default]
    Unknown,
    Nothing,
    Off,
}

/// The glyphs to one side of a place, from the nearest outwards, that a rule takes
/// which steps over none that it needn't, as far as one has asked for them.
#[derive(Debug, Default)]
pub(super) struct Line {
    /// The place, unless nothing is known.
    from: Option<Place>,
    known: Vec<(Place, Name, bool)>,
    rest: Rest,
    /// How far the search for the nearest one looked, if it was behind the place.
    saw: Saw,
}

impl Line {
    /// Forgets the glyphs, as others may stand there since.
    pub fn forget(&mut self) {
        self.from = None;
    }

    /// Finds the next glyph, as [`Row::next`].
    fn look(&mut self, row: &Row, view: &View, side: Side, from: Place) {
        let last = self.known.last().map_or(from, |known| known.0);
        let seen = match side {
            Side::Backtrack => row.before(last, view),
            _ => row.next(last, view),
        };
        if last == from && side != Side::Backtrack {
            self.saw = row.saw(from, view, seen);
        }
        self.rest = match seen {
            Seen::At {
                place,
                may_pass,
                on: true,
            } => {
                (self.known).push((place, Name::new(row[place].glyph), may_pass));
                return;
            }
            Seen::At { may_pass: true, .. } => Rest::Off,
            _ => Rest::Nothing,
        };
    }
}

/// What the rules of a try see.
pub(super) struct Around<'j, 'r> {
    pub row: &'j Row<'r>,
    pub work: &'j Work,
    /// For each [`Side`], as the lines.
    pub views: [&'j View<'j>; 3],
    pub lines: &'j mut [Line; 3],
}

impl Around<'_, '_> {
    /// The glyph `distance` behind the nearest one on `side` of `from`, once all
    /// before it have been taken. O(1), but as [`Row::next`] for the first rule of
    /// the try that asks for it.
    #[inline(always)]
    pub fn met(&mut self, side: Side, from: Place, distance: usize) -> Met<'_> {
        let line = &mut self.lines[side as usize];
        if line.from != Some(from) {
            line.known.clear();
            (line.from, line.rest) = (Some(from), Rest::Unknown);
        }
        if distance >= line.known.len() && line.rest == Rest::Unknown {
            line.look(self.row, self.views[side as usize], side, from);
        }
        match (line.known.get_mut(distance), line.rest) {
            (Some((place, name, may_pass)), _) => Met::One(*place, name, *may_pass),
            (None, Rest::Off) => Met::Off,
            (None, _) => Met::Nothing,
        }
    }

    /// How far the search for the nearest glyph on `side`, behind the place, looked.
    pub fn saw(&self, side: Side) -> Saw {
        self.lines[side as usize].saw
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables::layout::tests::coverage1;

    #[test]
    fn a_table_is_asked_again_once_another_was() {
        // A coverage of glyphs 2 and 5, and as classes 5 for glyph 2.
        let table = coverage1(&[2, 5]);
        let subtable = [vec![0; 2], table, vec![0; 2]].concat();
        let (work, mut name) = (Work::of_run(1), Name::new(2));
        let mut cost = |by: By, number: u16, fits: bool| {
            let before = work.left();
            assert_eq!(name.fits(by, number, &work), fits);
            before - work.left()
        };
        let (glyph, classes) = (By::Glyph, By::Class(&subtable[2..]));
        assert_eq!((cost(glyph, 2, true), cost(glyph, 5, false)), (0, 0));
        assert_eq!((cost(classes, 5, true), cost(classes, 1, false)), (4, 0));
        let covered = By::Coverage(&subtable);
        assert_eq!((cost(covered, 2, true), cost(covered, 2, true)), (4, 0));
        assert_eq!(cost(classes, 1, false), 4);
    }
}
