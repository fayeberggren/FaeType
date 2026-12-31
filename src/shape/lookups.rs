//! The lookups of `GSUB` and `GPOS`, read from the table where a feature or a
//! rule names one. Nothing is read in advance, so a font costs what a run asks
//! of it. What can't be read whole counts as not there (T2).

use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use super::apple::Morx;
use super::compare::{array, count, number, numbers};
use super::position::width;
use super::sieve::Sieve;
use super::{Checked, Layout, Lookup, Saw, Subtable};
use crate::tables::layout::{Table, coverage, coverage_ranges, flag};
use crate::tables::{Font, Tag, from, long, slice, word};

impl Checked {
    /// What `font` has to shape by. O(1), and where `morx` serves it O(bytes) of
    /// that.
    pub fn new(font: &Font) -> Checked {
        let place = |tag| font.place(Tag::new(tag));
        let layout = |tag| {
            let table = font.table(Tag::new(tag))?;
            let counts = Table::parse(table).is_ok() && word(table, 2)? <= 1;
            place(tag).filter(|_| counts)
        };
        let gsub = layout(b"GSUB");
        Checked {
            // `GSUB` goes before it (T2 of `apple.md`).
            morx: gsub.is_none().then(|| Morx::check(font)).flatten(),
            gsub,
            gpos: layout(b"GPOS"),
            gdef: place(b"GDEF"),
            ..Checked::default()
        }
    }
}

impl<'a> Layout<'a> {
    /// How many subtables are read in advance at most, so that lookups which share
    /// their bytes can't cost more than the table has: 1 for 8 bytes, as none is
    /// smaller, and 500 more. Of a large table 32.768, so that what is read of both
    /// tables fits what a face may keep ([`super::run::BYTES`]) and isn't read again
    /// at each run. No font is known to have more than 5.838.
    pub fn room(self) -> usize {
        (self.data.len() / 8 + 500).min(1 << 15)
    }

    /// Where the lookup list stands, and the offsets in it. O(1).
    pub fn list(self) -> Option<(usize, &'a [u8])> {
        let at = usize::from(word(self.data, 8).filter(|&at| at != 0)?);
        Some((at, array(self.data, at)))
    }

    /// Lookup `number`, if the table has it (T6). O(1).
    pub fn lookup(self, number: u16) -> Option<Lookup<'a>> {
        self.lookup_in(self.list()?, number)
    }

    /// Lookup `number` in `list`, as [`Layout::list`] gives it (T6). O(1).
    #[inline(always)]
    pub fn lookup_in(self, (list, offsets): (usize, &'a [u8]), number: u16) -> Option<Lookup<'a>> {
        self.lookup_at(list, self::number(offsets, number.into())?)
    }

    /// How many subtables lookup `number` in `list` names. O(1).
    #[inline(always)]
    pub fn length_in(self, (list, offsets): (usize, &'a [u8]), number: u16) -> usize {
        self::number(offsets, number.into())
            .filter(|&offset| offset != 0)
            .map_or(0, |offset| count(self.data, list + usize::from(offset) + 4))
    }

    fn lookup_at(self, list: usize, offset: u16) -> Option<Lookup<'a>> {
        let at = list + usize::from(offset);
        let data = from(self.data, at).ok().filter(|_| offset != 0)?;
        let (flags, offsets) = (word(data, 2)?, array(data, 4));
        Some(Lookup {
            layout: self,
            at,
            kind: word(data, 0)?,
            flags,
            mark_set: match flags & flag::USE_MARK_FILTERING_SET {
                0 => 0,
                _ => word(data, 6 + offsets.len())?,
            },
            offsets,
        })
    }

    /// Whether a subtable may be of type `kind`. O(lookups + subtables that
    /// extensions lead to), of which [`Layout::room`] are asked.
    pub fn may_have(self, kind: u8) -> bool {
        let Some((list, offsets)) = self.list() else {
            return false;
        };
        let mut left = self.room();
        let lookups = offsets.chunks_exact(2);
        lookups
            .filter_map(|offset| self.lookup_at(list, word(offset, 0)?))
            .any(|lookup| {
                left = left.saturating_sub(lookup.len());
                let extended = lookup.kind == self.extension();
                let has = || lookup.subtables().flatten().any(|its| its.kind == kind);
                left == 0 || lookup.kind == kind.into() || extended && has()
            })
    }

    /// The type whose subtables lead to others.
    fn extension(self) -> u16 {
        if self.positions { 9 } else { 7 }
    }

    /// The type of the subtable at `at` of a lookup of type `kind`, for an extension the
    /// one that it leads to, where that stands, and the offset of its coverage. `None` if
    /// it isn't there whole (T2, T3). O(1).
    #[inline(always)]
    fn subtable(self, mut kind: u16, mut at: usize) -> Option<(u8, u32, u16)> {
        if kind == self.extension() {
            let offset = long(self.data, at + 4).filter(|&offset| offset != 0)?;
            if word(self.data, at)? != 1 {
                return None;
            }
            kind = word(self.data, at + 2)?;
            at = at.checked_add(offset as usize)?;
        }
        let data = self.data.get(at..)?;
        let (names, size) = extent(data, kind, self.positions)?;
        let coverage = word(data, names).filter(|&offset| offset != 0 && size <= data.len())?;
        Some((kind as u8, u32::try_from(at).ok()?, coverage))
    }
}

/// Where a subtable of type `kind` has the offset of the coverage of the glyphs
/// that it begins at, and its size without what its offsets lead to. `None` for a
/// type or format that OpenType 1.9 doesn't define. O(1).
fn extent(data: &[u8], kind: u16, positions: bool) -> Option<(usize, usize)> {
    let count = |at| word(data, at).map(usize::from);
    // Where the three lists that begin at `at` end.
    let lists = |at| {
        let second = at + 2 + 2 * count(at)?;
        let third = second + 2 + 2 * count(second)?;
        Some([second, third, third + 2 + 2 * count(third)?])
    };
    let value = |at| count(at).map(width);
    // Contexts have the types 5 and 6 in `GSUB`, and 7 and 8 in `GPOS`.
    let size = match (positions, kind, count(0)?) {
        (false, 5, 1) | (true, 7, 1) | (false, 6, 1) | (true, 8, 1) => 6 + 2 * count(4)?,
        (false, 5, 2) | (true, 7, 2) => 8 + 2 * count(6)?,
        (false, 5, 3) | (true, 7, 3) => {
            let glyphs = count(2).filter(|&glyphs| glyphs > 0)?;
            return Some((6, 6 + 2 * glyphs + 4 * count(4)?));
        }
        (false, 6, 2) | (true, 8, 2) => 12 + 2 * count(10)?,
        (false, 6, 3) | (true, 8, 3) => {
            let [input, _, records] = lists(2)?;
            count(input).filter(|&glyphs| glyphs > 0)?;
            return Some((input + 2, records + 2 + 4 * count(records)?));
        }
        (false, 1, 1) => 6,
        (false, 1, 2) | (false, 2..=4, 1) => 6 + 2 * count(4)?,
        (false, 8, 1) => lists(4)?[2],
        (true, 1, 1) => 6 + value(4)?,
        (true, 1, 2) => 8 + count(6)? * value(4)?,
        (true, 2, 1) => 10 + 2 * count(8)?,
        (true, 2, 2) => 16 + count(12)? * count(14)? * (value(4)? + value(6)?),
        (true, 3, 1) => 6 + 4 * count(4)?,
        (true, 4..=6, 1) => 12,
        _ => return None,
    };
    Some((2, size))
}

impl<'a> Lookup<'a> {
    /// How many subtables it names.
    pub fn len(&self) -> usize {
        self.offsets.len() / 2
    }

    /// Those in their order, `None` for one that begins at no glyph, to be asked for one
    /// glyph each. O(1) each.
    pub fn subtables(self) -> impl Iterator<Item = Option<Subtable>> + 'a {
        let read = move |offset| {
            let at = (offset != 0).then_some(self.at + usize::from(offset))?;
            let (kind, at, coverage) = self.layout.subtable(self.kind, at)?;
            let covered = self
                .layout
                .data
                .get(at as usize + usize::from(coverage)..)?;
            let (first, last) = coverage_ranges(covered, 0, |_, _| {})?;
            Some(Subtable {
                at,
                coverage,
                first,
                last,
                glyphs: 0,
                kind,
                near: Near::default(),
            })
        };
        numbers(self.offsets).map(read)
    }

    /// The one at `offset`, adding its glyphs into `sieve` (or all between its first and
    /// its last if its coverage lists more than `most`). The one `before` it in the
    /// lookup often has the same coverage, whose glyphs are already in `sieve`. `None`
    /// if it begins at no glyph. O(most).
    #[inline(always)]
    pub fn subtable_into(
        &self,
        offset: u16,
        before: Option<&Subtable>,
        most: u16,
        sieve: &mut Sieve,
    ) -> Option<Subtable> {
        let at = (offset != 0).then_some(self.at + usize::from(offset))?;
        let (kind, at, coverage) = self.layout.subtable(self.kind, at)?;
        let covered = |its: &Subtable| its.at as usize + usize::from(its.coverage);
        let mut its = Subtable {
            at,
            coverage,
            first: 0,
            last: 0,
            glyphs: 0,
            kind,
            near: Near::default(),
        };
        match before.filter(|before| covered(before) == covered(&its)) {
            Some(before) => {
                (its.first, its.last, its.glyphs) = (before.first, before.last, before.glyphs);
            }
            None => {
                let covered = self.layout.data.get(covered(&its)..)?;
                let mut glyphs = 0_u64;
                let (first, last) = coverage_ranges(covered, most, |first, last| {
                    sieve.add_range_into(&mut glyphs, first, last);
                })?;
                (its.first, its.last, its.glyphs) = (first, last, glyphs);
            }
        }
        Some(its)
    }
}

/// What stands beside a place: the number of a glyph, or one of these two.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Beside(pub u32);

impl Beside {
    /// The row or the syllable ends there.
    pub const NOTHING: Beside = Beside(1 << 16);
    /// Something that is passed over or may be stepped over.
    pub const UNKNOWN: Beside = Beside(u32::MAX);
}

/// What the only rule of a subtable asks of the nearest glyph on one side, once a try
/// has read that: which glyphs can't stand there, by the last 5 bits of their numbers
/// but for 31, and in the highest bit whether it is the side before the first glyph.
#[derive(Debug, Default)]
pub(super) struct Near(AtomicU32);

/// Starts over; a copy learns for itself, as its own tries come.
#[cfg(test)]
impl Clone for Near {
    fn clone(&self) -> Near {
        Near::default()
    }
}

impl Near {
    /// Stands for a rule whose glyphs there are too many to tell anything.
    const NOTHING: u32 = 1;
    const BEFORE: u32 = 1 << 31;

    /// Reads what the rule asks for there, unless that is done: `before` its first glyph
    /// or behind it a glyph of a coverage, if it asks for any. O(1).
    #[inline(always)]
    pub fn learn<'a>(&self, nearest: impl FnOnce() -> Option<(bool, &'a [u8])>) {
        if self.0.load(Relaxed) == 0 {
            let learnt = nearest().and_then(|(before, coverage)| {
                let mut may = 0_u32;
                let add = |first: u16, last: u16| {
                    let others = u32::from(last - first).min(31);
                    may |= (u32::MAX >> (31 - others)).rotate_left(first.into());
                };
                coverage_ranges(coverage, 24, add)?;
                let side = if before { Near::BEFORE } else { 0 };
                (may != u32::MAX).then_some(!may & !Near::BEFORE | side)
            });
            self.0
                .store(learnt.unwrap_or(0).max(Near::NOTHING), Relaxed);
        }
    }

    /// How far a rule has looked that does not fit, if what stands `beside` its first
    /// glyph, before it or not, tells that. O(1).
    #[inline(always)]
    pub fn rules_out(&self, beside: impl FnOnce(bool) -> Beside) -> Option<Saw> {
        let near = self.0.load(Relaxed);
        if near <= Near::NOTHING {
            return None;
        }
        let before = near >= Near::BEFORE;
        let out = match beside(before) {
            Beside::UNKNOWN => false,
            Beside::NOTHING => true,
            Beside(glyph) => (near & !Near::BEFORE) >> (glyph & 31) & 1 != 0,
        };
        out.then_some(if before { Saw::More } else { Saw::Next })
    }
}

/// Where a coverage stands in its table, and the index of a glyph in it.
pub(super) type Index = (usize, Option<u16>);

impl Subtable {
    /// Its bytes in `table` from its start on, and the index of `glyph` in its coverage.
    /// `None` if it doesn't begin there. O(log glyphs), and O(1) for a glyph that isn't
    /// between its first and its last one, or if the same coverage was asked for it
    /// `before`.
    #[inline(always)]
    pub fn begins<'a>(
        &self,
        table: &'a [u8],
        glyph: u16,
        before: &mut Option<Index>,
    ) -> Option<(&'a [u8], u16)> {
        if !self.spans(glyph) {
            return None;
        }
        let data = table.get(self.at as usize..)?;
        let covers = self.at as usize + usize::from(self.coverage);
        let index = match before {
            Some((at, index)) if *at == covers => *index,
            _ => {
                let index = coverage(table.get(covers..)?, glyph);
                *before = Some((covers, index));
                index
            }
        };
        Some((data, index?))
    }

    /// Whether `glyph` lies between the first glyph that it begins at and the last.
    #[inline(always)]
    pub fn spans(&self, glyph: u16) -> bool {
        (self.first..=self.last).contains(&glyph)
    }

    /// Whether it is a pair subtable that has values for the second glyph too.
    pub fn has_second(&self, table: &[u8]) -> bool {
        let fields = slice(table, self.at as usize + 6, 2).ok();
        self.kind == 2 && fields.is_some_and(|fields| width(fields[1].into()) != 0)
    }
}

#[cfg(test)]
pub(super) mod tests;
