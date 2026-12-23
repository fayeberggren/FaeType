//! The rows of glyphs that searches have passed over, so that the next one gets
//! past them in one step.
//!
//! What one search passes over another may look for, so rows are kept by the
//! [`Kind`] of the search. An edit cuts out of them only what it touches. A pass
//! of a lookup therefore looks at a glyph once for each kind, however kinds and
//! edits take turns, and how many kinds it has follows from the font alone.

use std::collections::BTreeMap;
use std::ops::Range;

use super::View;

/// Where a record of the row stands, its free ones counted, so that most edits
/// leave the others where they are.
pub(super) type Slot = usize;

/// Shorter rows are gone through again and again: that costs no more than to look
/// them up, and common text keeps none.
pub(super) const SHORT: usize = 16;

/// How many kinds are kept, each about 300 bytes, and how many rows of 16 to 32
/// bytes, or one for each glyph of a longer run, before all are forgotten. More
/// kinds at one place would soon spend the run's work.
const MOST: usize = 1 << 14;

/// What a search looks for among the glyphs that its flags don't pass over. A
/// table is known by where it stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Sought {
    /// Any of them.
    Any,
    /// One that isn't hidden (S5).
    Shown,
    /// One that a number of a rule names: a glyph, a class of a table, or those
    /// of a coverage.
    Glyph(u16),
    Class(usize, u16),
    Covered(usize),
    /// What a mark is put on: a glyph of the coverage, and whether these are
    /// ligatures.
    Seat(usize, bool),
}

/// All that decides whether a search passes over a glyph.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Kind {
    sought: Sought,
    /// Where [`View::marks`] stands.
    marks: usize,
    switches: u32,
    flags: u16,
    pass: u8,
    inside: bool,
}

impl Kind {
    pub fn of(view: &View, sought: Sought) -> Kind {
        let (pass, switches) = match sought {
            Sought::Any => (0, 0),
            Sought::Shown => (view.pass, 0),
            _ => (view.pass, view.switches),
        };
        Kind {
            sought,
            marks: view.marks.map_or(0, |marks| marks.as_ptr().addr()),
            switches,
            flags: view.flags,
            pass,
            inside: view.inside,
        }
    }
}

/// The rows of one kind, which share no slot: where each starts and ends.
#[derive(Debug, Default)]
pub(super) struct Rows(BTreeMap<Slot, Slot>);

impl Rows {
    /// The row that holds `slot`, or else the nearest `behind` it, or before it.
    /// O(log rows).
    pub fn nearest(&self, slot: Slot, behind: bool) -> Option<Range<Slot>> {
        let row = |(&start, &end): (&Slot, &Slot)| start..end;
        let before = self.0.range(..=slot).next_back().map(row);
        match before {
            Some(before) if !behind || before.end > slot => Some(before),
            _ if behind => self.0.range(slot..).next().map(row),
            _ => None,
        }
    }

    /// The last row that shares a slot with `slots`. O(log rows).
    fn last_in(&self, slots: &Range<Slot>) -> Option<Range<Slot>> {
        let last = self.nearest(slots.end.checked_sub(1)?, false);
        last.filter(|row| row.end > slots.start)
    }
}

/// All rows.
#[derive(Debug, Default)]
pub(super) struct Passed {
    kinds: BTreeMap<Kind, Rows>,
    /// How many rows they have.
    rows: usize,
}

impl Passed {
    pub fn is_empty(&self) -> bool {
        self.kinds.is_empty()
    }

    pub fn clear(&mut self) {
        *self = Passed::default();
    }

    pub fn rows(&self, kind: Kind) -> Option<&Rows> {
        self.kinds.get(&kind)
    }

    /// Keeps `row` of a run of `glyphs`, and makes it one with those of its kind
    /// that it overlaps. O(log rows) for each of these.
    pub fn keep(&mut self, kind: Kind, mut row: Range<Slot>, glyphs: usize) {
        if self.kinds.len() >= MOST || self.rows >= glyphs.max(MOST) {
            self.clear();
        }
        let rows = self.kinds.entry(kind).or_default();
        while let Some(known) = rows.last_in(&row) {
            if known.start <= row.start && row.end <= known.end {
                return;
            }
            rows.0.remove(&known.start);
            self.rows -= 1;
            row = row.start.min(known.start)..row.end.max(known.end);
        }
        rows.0.insert(row.start, row.end);
        self.rows += 1;
    }

    /// Cuts `slots` out of all rows, and gives the number of kinds.
    /// O(kinds × log rows).
    pub fn cut(&mut self, slots: Range<Slot>) -> usize {
        for rows in self.kinds.values_mut() {
            while let Some(known) = rows.last_in(&slots) {
                rows.0.remove(&known.start);
                self.rows -= 1;
                for rest in [known.start..slots.start, slots.end..known.end] {
                    if rest.len() >= SHORT {
                        rows.0.insert(rest.start, rest.end);
                        self.rows += 1;
                    }
                }
            }
        }
        self.kinds.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kind(glyph: u16) -> Kind {
        let view = View {
            flags: 0,
            marks: None,
            pass: 0,
            inside: false,
            switches: 0,
        };
        Kind::of(&view, Sought::Glyph(glyph))
    }

    #[test]
    fn rows_that_overlap_are_one_and_cuts_go_through_all_kinds() {
        let mut passed = Passed::default();
        passed.keep(kind(1), 10..30, 100);
        passed.keep(kind(2), 0..100, 100);
        // One beside it stays its own.
        passed.keep(kind(1), 30..40, 100);
        let nearest = |passed: &Passed, glyph, slot, behind| {
            (passed.rows(kind(glyph))).and_then(|rows| rows.nearest(slot, behind))
        };
        assert_eq!(nearest(&passed, 1, 29, true), Some(10..30));
        passed.keep(kind(1), 25..35, 100);
        assert_eq!(nearest(&passed, 1, 5, true), Some(10..40));
        assert_eq!(nearest(&passed, 1, 40, true), None);
        assert_eq!(nearest(&passed, 1, 60, false), Some(10..40));
        assert_eq!(nearest(&passed, 1, 9, false), None);
        assert_eq!(passed.cut(16..20), 2);
        // What is left before it of the first is too short to keep.
        assert_eq!(nearest(&passed, 1, 0, true), Some(20..40));
        assert_eq!(nearest(&passed, 2, 16, false), Some(0..16));
        assert_eq!(nearest(&passed, 2, 16, true), Some(20..100));
        assert_eq!(nearest(&passed, 3, 16, true), None);
        assert_eq!(passed.rows, 3);
    }

    #[test]
    fn a_long_run_keeps_a_row_for_each_glyph_and_any_run_so_many_kinds() {
        for (glyphs, most) in [(1, MOST), (MOST + 9, MOST + 9)] {
            let mut passed = Passed::default();
            for row in 0..most {
                passed.keep(kind(0), 8 * row..8 * row + 8, glyphs);
            }
            assert_eq!(passed.rows, most);
            passed.keep(kind(1), 0..8, glyphs);
            assert_eq!(passed.rows, 1);
        }
        let mut passed = Passed::default();
        (0..=MOST).for_each(|glyph| passed.keep(kind(glyph as u16), 0..8, 9 * MOST));
        assert_eq!(passed.kinds.len(), 1);
    }
}
