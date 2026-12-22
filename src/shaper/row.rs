//! The row: a run's glyphs while its lookups work on them. It lends its
//! records only to be read, so nothing but this file changes a glyph or moves
//! a record; what others may write has a function here.

use std::ops::{Index, Range};

use super::work::Work;
use super::{Place, Record};
use crate::tables::layout::Gdef;

/// A run's glyphs in the order of the lookups.
pub(super) struct Row<'a> {
    records: Vec<Record>,
    /// Gives a replaced glyph its classes (G4).
    gdef: Gdef<'a>,
    /// Each edit is charged.
    work: &'a Work,
}

impl<'a> Row<'a> {
    pub fn new(gdef: Gdef<'a>, work: &'a Work) -> Row<'a> {
        Row {
            records: Vec::new(),
            gdef,
            work,
        }
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// Puts `record` at the end, for reading.
    pub fn push(&mut self, record: Record) {
        self.records.push(record);
    }

    /// Turns the switches `off` off at `place`, and then `on` on.
    pub fn switch(&mut self, place: Place, off: u32, on: u32) {
        let switches = &mut self.records[place].switches;
        *switches = *switches & !off | on;
    }

    /// Gives the glyph at `place` another kind and rank, for a script.
    pub fn set_kind(&mut self, place: Place, kind: u8, rank: u8) {
        let record = &mut self.records[place];
        (record.kind, record.rank) = (kind, rank);
    }

    /// Makes `places` a syllable of a number and a type, for the cut.
    /// O(places).
    pub fn set_syllable(&mut self, places: Range<Place>, number: u8, syllable_type: u8) {
        for record in &mut self.records[places] {
            (record.syllable, record.syllable_type) = (number, syllable_type);
        }
    }
}

impl Index<Place> for Row<'_> {
    type Output = Record;

    fn index(&self, place: Place) -> &Record {
        &self.records[place]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_row_lends_what_was_written() {
        let work = Work::of_run(3);
        let mut row = Row::new(Gdef::default(), &work);
        for character in ['a', 'b', 'c'] {
            row.push(Record {
                character,
                switches: 0b0011,
                ..Record::default()
            });
        }
        row.switch(1, 0b0001, 0b0100);
        row.set_kind(1, 5, 6);
        row.set_syllable(1..3, 255, 2);
        assert_eq!((row.len(), row[1].character), (3, 'b'));
        assert_eq!((row[1].switches, row[2].switches), (0b0110, 0b0011));
        assert_eq!((row[1].kind, row[1].rank, row[2].kind), (5, 6, 0));
        let syllables = [0, 1, 2].map(|i| (row[i].syllable, row[i].syllable_type));
        assert_eq!(syllables, [(0, 0), (255, 2), (255, 2)]);
    }
}
