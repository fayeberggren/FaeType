//! The check of `GSUB`, `GPOS` and `GDEF` (`shaping.md`, Checks; T1 to T6),
//! once for a face. A table that it refuses counts as missing. In one that it
//! passes, every structure that the offsets reach lies within the table, but
//! for what T2 names: device tables, and the anchors of all but the glyph that
//! a mark lookup attaches.
//!
//! A structure is handed on as the table's bytes from its first one on, and
//! what stands at a null offset as `None`. A function that gives `None` for its
//! answer refuses the table.

use std::num::NonZeroU32;
use std::ops::Range;
use std::sync::OnceLock;

use super::apple::Morx;
use super::position::width;
use super::sieve::Sieve;
use super::work::Work;
use super::{Checked, Lookup, Lookups, Subtable};
use crate::tables::layout::{coverage_ranges, device_size, flag};
use crate::tables::{Font, Tag};

/// Checks the tables of `font`. O(lookups + bytes).
pub(super) fn check(font: &Font) -> Checked {
    let table = |tag| Some((font.place(Tag::new(tag))?, font.table(Tag::new(tag))?));
    let layout = |tag, positions| {
        let (place, data) = table(tag)?;
        let lookups = Check::new(data).layout(data, positions)?;
        Some(Lookups { place, ..lookups })
    };
    let gsub = layout(b"GSUB", false);
    Checked {
        // `GSUB` goes before it (T2).
        morx: gsub.is_none().then(|| Morx::check(font)).flatten(),
        gsub,
        gpos: layout(b"GPOS", true),
        gdef: table(b"GDEF").and_then(|(place, data)| {
            let sound = Check::new(data).definitions(data);
            sound.map(|_| place)
        }),
        kern: OnceLock::new(),
    }
}

/// The check of a table at work.
struct Check<'t> {
    table: &'t [u8],
    /// How many bytes more may be checked.
    left: u64,
    /// Whether a pair subtable has a second value format.
    second: bool,
}

/// The number that `bytes` spell.
fn number(bytes: &[u8]) -> usize {
    let digits = bytes.iter();
    digits.fold(0, |number, &byte| number << 8 | usize::from(byte))
}

/// The 16-bit number `at` bytes into `data`.
fn short(data: &[u8], at: usize) -> Option<usize> {
    data.get(at..at + 2).map(number)
}

/// What the offset that `bytes` spell leads to from the start of `data`.
fn behind<'a>(data: &'a [u8], bytes: &[u8]) -> Option<Option<&'a [u8]>> {
    match number(bytes) {
        0 => Some(None),
        offset => data.get(offset..).map(Some),
    }
}

/// What the 16-bit offset `at` bytes into `data` leads to.
fn near(data: &[u8], at: usize) -> Option<Option<&[u8]>> {
    behind(data, data.get(at..at + 2)?)
}

/// What the 32-bit offset `at` bytes into `data` leads to.
fn far(data: &[u8], at: usize) -> Option<Option<&[u8]>> {
    behind(data, data.get(at..at + 4)?)
}

/// Where three lists of 16-bit numbers end that begin `at` bytes into `data`,
/// each behind its count. The second lacks its first `missing` numbers.
fn three_lists(data: &[u8], at: usize, missing: usize) -> Option<[usize; 3]> {
    let second = at + 2 + 2 * short(data, at)?;
    let third = second + 2 + 2 * short(data, second)?.saturating_sub(missing);
    Some([second, third, third + 2 + 2 * short(data, third)?])
}

impl Check<'_> {
    fn new(table: &[u8]) -> Check<'_> {
        Check {
            table,
            left: Work::of_check(table.len()).left() / 16,
            second: false,
        }
    }

    /// The lookups of `GSUB` or, if `positions`, of `GPOS`; `None` if the table
    /// doesn't count. O(lookups + bytes).
    fn layout(&mut self, data: &[u8], positions: bool) -> Option<Lookups> {
        let head = match (short(data, 0)?, short(data, 2)?) {
            (1, 0) => 10,
            (1, 1) => 14,
            _ => return None,
        };
        self.pass(data, head)?;
        if let Some(scripts) = near(data, 4)? {
            self.each::<6, 2>(scripts, 2, |check, script| {
                if let Some(language) = near(script, 0)? {
                    check.list(language, 6, 2)?;
                }
                check.each::<6, 2>(script, 4, |check, language| {
                    check.list(language, 6, 2).map(drop)
                })
            })?;
        }
        if let Some(features) = near(data, 6)? {
            self.features(features)?;
        }
        if head == 14
            && let Some(variations) = far(data, 10)?
        {
            self.variations(variations)?;
        }
        match near(data, 8)? {
            Some(lookups) => self.lookups(lookups, positions),
            None => Some(Lookups::default()),
        }
    }

    /// Passes `GDEF`, or gives `None` if it doesn't count. O(bytes).
    fn definitions(&mut self, data: &[u8]) -> Option<()> {
        let head = match (short(data, 0)?, short(data, 2)?) {
            (1, 0 | 1) => 12,
            (1, 2) => 14,
            (1, _) => 18,
            _ => return None,
        };
        self.pass(data, head)?;
        self.classes(near(data, 4)?)?;
        self.classes(near(data, 10)?)?;
        if let Some(points) = near(data, 6)? {
            self.coverage(near(points, 0)?)?;
            self.each::<2, 2>(points, 4, |check, glyph| check.list(glyph, 2, 2).map(drop))?;
        }
        if let Some(carets) = near(data, 8)? {
            self.coverage(near(carets, 0)?)?;
            self.each::<2, 2>(carets, 4, |check, glyph| {
                check.each::<2, 2>(glyph, 2, |check, caret| match short(caret, 0)? {
                    1 | 2 => check.pass(caret, 4),
                    3 => {
                        check.pass(caret, 6)?;
                        check.device(near(caret, 4)?)
                    }
                    _ => check.pass(caret, 2),
                })
            })?;
        }
        if head >= 14
            && let Some(sets) = near(data, 12)?
        {
            match short(sets, 0)? {
                1 => {
                    self.each::<4, 4>(sets, 4, |check, set| check.coverage(Some(set)).map(drop))?
                }
                _ => self.pass(sets, 2)?,
            }
        }
        if head == 18
            && let Some(store) = far(data, 14)?
        {
            self.store(store)?;
        }
        Some(())
    }

    /// Passes a structure of `size` bytes, and charges them.
    fn pass(&mut self, data: &[u8], size: usize) -> Option<()> {
        self.left = self.left.checked_sub(size as u64)?;
        (size <= data.len()).then_some(())
    }

    /// Passes a structure of `head` bytes and `count` records of `size` behind
    /// them. Gives the records.
    fn take<'a>(
        &mut self,
        data: &'a [u8],
        head: usize,
        count: usize,
        size: usize,
    ) -> Option<&'a [u8]> {
        let end = count.checked_mul(size)?.checked_add(head)?;
        self.pass(data, end)?;
        data.get(head..end)
    }

    /// As [`Check::take`], for a head that ends with the count.
    fn list<'a>(&mut self, data: &'a [u8], head: usize, size: usize) -> Option<&'a [u8]> {
        self.take(data, head, short(data, head - 2)?, size)
    }

    /// Passes a list, each of whose records of `SIZE` bytes ends with an
    /// offset of `WIDTH`, and by `pass` what stands at those that aren't null.
    /// O(records), and what `pass` takes.
    fn each<const SIZE: usize, const WIDTH: usize>(
        &mut self,
        data: &[u8],
        head: usize,
        mut pass: impl FnMut(&mut Self, &[u8]) -> Option<()>,
    ) -> Option<()> {
        for record in self.list(data, head, SIZE)?.chunks_exact(SIZE) {
            if let Some(found) = behind(data, &record[SIZE - WIDTH..])? {
                pass(self, found)?;
            }
        }
        Some(())
    }

    /// Passes the feature list, with the parameters of the features that have
    /// some. O(features).
    fn features(&mut self, data: &[u8]) -> Option<()> {
        for record in self.list(data, 2, 6)?.chunks_exact(6) {
            let Some(feature) = behind(data, &record[4..])? else {
                continue;
            };
            self.list(feature, 4, 2)?;
            match (&record[..4], near(feature, 0)) {
                (b"size", Some(Some(says))) => self.size(says)?,
                (b"size" | [b's', b's', ..] | [b'c', b'v', ..], None) => return None,
                ([b's', b's', ..], Some(Some(says))) => self.pass(says, 4)?,
                ([b'c', b'v', ..], Some(Some(says))) => _ = self.list(says, 14, 3)?,
                _ => {}
            }
        }
        Some(())
    }

    /// Passes the parameters of the feature `size`: a design size, and nothing
    /// else or the name and the range of its group.
    fn size(&mut self, data: &[u8]) -> Option<()> {
        let numbers = self.take(data, 0, 5, 2)?;
        let [design, id, name, low, high] = [0, 2, 4, 6, 8].map(|at| number(&numbers[at..at + 2]));
        let alone = [id, name, low, high] == [0; 4];
        let grouped = (low..=high).contains(&design) && (256..=32_767).contains(&name);
        (design != 0 && (alone || grouped)).then_some(())
    }

    /// Passes `FeatureVariations`. O(records, conditions and substitutions).
    fn variations(&mut self, data: &[u8]) -> Option<()> {
        if short(data, 0)? != 1 {
            return None;
        }
        let count = number(data.get(4..8)?);
        for record in self.take(data, 8, count, 8)?.chunks_exact(8) {
            if let Some(conditions) = behind(data, &record[..4])? {
                self.each::<4, 4>(conditions, 2, |check, condition| {
                    let size = if short(condition, 0)? == 1 { 8 } else { 2 };
                    check.pass(condition, size)
                })?;
            }
            if let Some(features) = behind(data, &record[4..])? {
                if short(features, 0)? != 1 {
                    return None;
                }
                self.each::<6, 4>(features, 6, |check, feature| {
                    check.list(feature, 4, 2).map(drop)
                })?;
            }
        }
        Some(())
    }

    /// Passes a coverage table, and gives its place from the table's start, or
    /// 0 if it covers nothing for want of a known format (T3).
    fn coverage(&mut self, data: Option<&[u8]>) -> Option<usize> {
        let Some(data) = data else {
            return Some(0);
        };
        let size = match short(data, 0)? {
            1 => 2,
            2 => 6,
            _ => return self.pass(data, 2).map(|()| 0),
        };
        self.list(data, 4, size)?;
        Some(self.table.len() - data.len())
    }

    /// Passes a class definition.
    fn classes(&mut self, data: Option<&[u8]>) -> Option<()> {
        let Some(data) = data else {
            return Some(());
        };
        match short(data, 0)? {
            1 => self.list(data, 6, 2).map(drop),
            2 => self.list(data, 4, 6).map(drop),
            _ => self.pass(data, 2),
        }
    }

    /// Passes a variation store. O(regions and data).
    fn store(&mut self, data: &[u8]) -> Option<()> {
        if short(data, 0)? != 1 {
            return None;
        }
        if let Some(regions) = far(data, 2)? {
            let axes = short(regions, 0)?;
            self.take(regions, 4, axes * short(regions, 2)?, 6)?;
        }
        self.each::<4, 4>(data, 8, |check, data| {
            let (items, words, regions) = (short(data, 0)?, short(data, 2)?, short(data, 4)?);
            // The high bit makes every delta twice as long.
            let (words, long) = (words & 0x7FFF, words >> 15);
            if words > regions {
                return None;
            }
            check.take(data, 6 + 2 * regions, items, (regions + words) << long)?;
            Some(())
        })
    }

    /// Passes the lookup list. O(lookups + bytes).
    fn lookups(&mut self, data: &[u8], positions: bool) -> Option<Lookups> {
        let offsets = self.list(data, 2, 2)?;
        let mut list = Vec::with_capacity(offsets.len() / 2);
        let mut subtables = Vec::with_capacity(offsets.len() / 2);
        for offset in offsets.chunks_exact(2) {
            list.push(match behind(data, offset)? {
                Some(lookup) => self.lookup(lookup, positions, &mut subtables)?,
                None => Lookup::default(),
            });
        }
        Some(Lookups {
            has_type_3: list.iter().any(|lookup| lookup.kind == 3),
            list,
            subtables,
            ..Lookups::default()
        })
    }

    /// Passes a lookup, whose subtables it puts behind `subtables`.
    /// O(bytes checked).
    fn lookup(
        &mut self,
        data: &[u8],
        positions: bool,
        subtables: &mut Vec<Subtable>,
    ) -> Option<Lookup> {
        let (mut kind, flags) = (short(data, 0)?, short(data, 2)?);
        let offsets = self.list(data, 6, 2)?;
        let mut mark_set = 0;
        if flags & usize::from(flag::USE_MARK_FILTERING_SET) != 0 {
            let end = 6 + offsets.len();
            self.pass(&data[end..], 2)?;
            mark_set = short(data, end)?;
        }
        let extension = if positions { 9 } else { 7 };
        let extended = kind == extension;
        // What the offsets of an undefined type lead to, nobody knows.
        let defined = extended || (1..=8).contains(&kind);
        let offsets = if defined { offsets } else { &[] };
        let first = subtables.len();
        let mut sieve = Sieve::default();
        self.second = false;
        for (index, offset) in offsets.chunks_exact(2).enumerate() {
            let mut subtable = behind(data, offset)?;
            if extended {
                let (real, leads) = self.extension(subtable)?;
                if real == extension || index > 0 && real != kind {
                    return None;
                }
                (kind, subtable) = (real, leads);
            }
            if let Some(subtable) = subtable {
                let coverage = self.subtable(subtable, kind, positions)?;
                // What stays with the face counts too.
                self.left = self.left.checked_sub(size_of::<Subtable>() as u64)?;
                let mut glyphs = Sieve::default();
                if coverage != 0 {
                    let add = |first, last| glyphs.add_range(first, last);
                    coverage_ranges(&self.table[coverage..], add);
                }
                sieve.add_all(&glyphs);
                subtables.push(Subtable {
                    at: (self.table.len() - subtable.len()) as u32,
                    coverage: NonZeroU32::new(coverage as u32),
                    glyphs: glyphs.narrow(),
                });
            }
        }
        Some(Lookup {
            kind: u8::try_from(kind).unwrap_or(0),
            flags: flags as u16,
            mark_set: mark_set as u16,
            first: first as u32,
            count: (subtables.len() - first) as u16,
            plain: kind == 2 && !self.second,
            sieve,
        })
    }

    /// The type of the subtable that an extension leads to, and the subtable;
    /// type 0 if there is no extension or none of a known format.
    fn extension<'a>(&mut self, data: Option<&'a [u8]>) -> Option<(usize, Option<&'a [u8]>)> {
        let Some(data) = data else {
            return Some((0, None));
        };
        if short(data, 0)? != 1 {
            self.pass(data, 2)?;
            return Some((0, None));
        }
        self.pass(data, 8)?;
        let kind = short(data, 2)?;
        if !(1..=8).contains(&kind) {
            return Some((kind, None));
        }
        // A null offset leads to no subtable of the type that it states.
        Some((kind, Some(far(data, 4)??)))
    }

    /// Passes a subtable of a type from 1 to 8. The place of the coverage of
    /// the glyphs that it begins at, or 0 if it begins at none.
    /// O(bytes checked).
    fn subtable(&mut self, data: &[u8], kind: usize, positions: bool) -> Option<usize> {
        let format = short(data, 0)?;
        match (positions, kind, format) {
            (false, 5, 1..=3) | (true, 7, 1..=3) => return self.context(data, format),
            (false, 6, 1..=3) | (true, 8, 1..=3) => return self.chained(data, format),
            (false, 1, 1) => self.pass(data, 6)?,
            (false, 1, 2) => _ = self.list(data, 6, 2)?,
            (false, 2 | 3, 1) => {
                self.each::<2, 2>(data, 6, |check, glyphs| check.list(glyphs, 2, 2).map(drop))?;
            }
            (false, 4, 1) => self.each::<2, 2>(data, 6, |check, set| {
                check.each::<2, 2>(set, 2, |check, ligature| {
                    let parts = short(ligature, 2)?;
                    check.pass(ligature, 2 + 2 * parts.max(1))
                })
            })?,
            (false, 8, 1) => {
                let [after, glyphs, end] = three_lists(data, 4, 0)?;
                self.pass(data, end)?;
                self.coverages(data, 6..after)?;
                self.coverages(data, after + 2..glyphs)?;
            }
            (true, 1 | 2, 1 | 2) => self.values(data, kind, format)?,
            (true, 3, 1) => _ = self.list(data, 6, 4)?,
            (true, 4..=6, 1) => self.marks(data, kind)?,
            _ => return self.pass(data, 2).map(|()| 0),
        }
        self.coverage(near(data, 2)?)
    }

    /// Passes the coverage tables whose offsets stand at `offsets` of `data`,
    /// and gives the place of the first, as [`Check::coverage`]. O(tables).
    fn coverages(&mut self, data: &[u8], offsets: Range<usize>) -> Option<usize> {
        let mut first = 0;
        for offset in data.get(offsets)?.chunks_exact(2).rev() {
            first = self.coverage(behind(data, offset)?)?;
        }
        Some(first)
    }

    /// As [`Check::subtable`], for contexts of a known format.
    /// O(bytes checked).
    fn context(&mut self, data: &[u8], format: usize) -> Option<usize> {
        if format == 3 {
            let end = 6 + 2 * short(data, 2)?;
            if end == 6 {
                return None;
            }
            self.pass(data, end + 4 * short(data, 4)?)?;
            return self.coverages(data, 6..end);
        }
        if format == 2 {
            self.classes(near(data, 4)?)?;
        }
        self.each::<2, 2>(data, 4 + 2 * format, |check, set| {
            check.each::<2, 2>(set, 2, |check, rule| {
                let (glyphs, records) = (short(rule, 0)?, short(rule, 2)?);
                check.pass(rule, 2 + 2 * glyphs.max(1) + 4 * records)
            })
        })?;
        self.coverage(near(data, 2)?)
    }

    /// As [`Check::subtable`], for chained contexts of a known format.
    /// O(bytes checked).
    fn chained(&mut self, data: &[u8], format: usize) -> Option<usize> {
        if format == 3 {
            let [input, after, records] = three_lists(data, 2, 0)?;
            if input + 2 == after {
                return None;
            }
            self.list(data, records + 2, 4)?;
            self.coverages(data, 4..input)?;
            self.coverages(data, after + 2..records)?;
            return self.coverages(data, input + 2..after);
        }
        if format == 2 {
            for at in [4, 6, 8] {
                self.classes(near(data, at)?)?;
            }
        }
        self.each::<2, 2>(data, if format == 1 { 6 } else { 12 }, |check, set| {
            check.each::<2, 2>(set, 2, |check, rule| {
                let [_, _, records] = three_lists(rule, 0, 1)?;
                check.list(rule, records + 2, 4).map(drop)
            })
        })?;
        self.coverage(near(data, 2)?)
    }

    /// Passes an adjustment or a pair subtable, of format 1 or 2, but for its
    /// coverage. O(bytes checked).
    fn values(&mut self, data: &[u8], kind: usize, format: usize) -> Option<()> {
        let one = width(short(data, 4)?);
        if kind == 1 {
            return match format {
                1 => self.pass(data, 6 + one),
                _ => self.list(data, 8, one).map(drop),
            };
        }
        let two = width(short(data, 6)?);
        self.second |= two != 0;
        if format == 1 {
            return self.each::<2, 2>(data, 10, |check, set| {
                check.list(set, 2, 2 + one + two).map(drop)
            });
        }
        self.classes(near(data, 8)?)?;
        self.classes(near(data, 10)?)?;
        let pairs = short(data, 12)? * short(data, 14)?;
        self.take(data, 16, pairs, one + two).map(drop)
    }

    /// Passes a device table.
    fn device(&mut self, data: Option<&[u8]>) -> Option<()> {
        if let Some(data) = data {
            self.pass(data, device_size(data)?)?;
        }
        Some(())
    }

    /// Passes a mark attachment subtable, but for the coverage of the marks:
    /// their own anchors whole, and of those that they attach to the offsets
    /// (T2). O(bytes checked).
    fn marks(&mut self, data: &[u8], kind: usize) -> Option<()> {
        self.pass(data, 12)?;
        self.coverage(near(data, 4)?)?;
        if let Some(marks) = near(data, 8)? {
            self.each::<4, 2>(marks, 2, |check, anchor| {
                let format = short(anchor, 0)?;
                let known = (1..=3).contains(&format);
                check.pass(anchor, if known { 4 + 2 * format } else { 2 })?;
                if format == 3 {
                    check.device(near(anchor, 6)?)?;
                    check.device(near(anchor, 8)?)?;
                }
                Some(())
            })?;
        }
        let row = 2 * short(data, 6)?;
        match near(data, 10)? {
            Some(ligatures) if kind == 5 => self.each::<2, 2>(ligatures, 2, |check, ligature| {
                check.list(ligature, 2, row).map(drop)
            }),
            Some(seats) => self.list(seats, 2, row).map(drop),
            None => Some(()),
        }
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::tables::Directory;
    use crate::tables::layout::tests::{classes2, coverage1, coverage2};
    use crate::tables::tests::sfnt;
    use crate::test_fonts::bundled;

    /// A part of a structure.
    pub enum Part {
        Bytes(Vec<u8>),
        /// The 16-bit offset of a structure.
        Near(Vec<u8>),
        /// A 32-bit one.
        Far(Vec<u8>),
    }

    impl From<u16> for Part {
        fn from(number: u16) -> Part {
            Part::Bytes(number.to_be_bytes().to_vec())
        }
    }

    impl From<&[u8; 4]> for Part {
        fn from(tag: &[u8; 4]) -> Part {
            Part::Bytes(tag.to_vec())
        }
    }

    impl From<Vec<u8>> for Part {
        fn from(structure: Vec<u8>) -> Part {
            Part::Near(structure)
        }
    }

    /// The structure of `parts`, and behind it in order what its offsets lead
    /// to. O(bytes).
    pub fn join(parts: Vec<Part>) -> Vec<u8> {
        let size = |part: &Part| match part {
            Part::Bytes(bytes) => bytes.len(),
            Part::Near(_) => 2,
            Part::Far(_) => 4,
        };
        let head: usize = parts.iter().map(size).sum();
        let (mut out, mut behind) = (Vec::new(), Vec::new());
        for part in parts {
            let place = (head + behind.len()) as u32;
            match part {
                Part::Bytes(bytes) => out.extend(bytes),
                Part::Near(structure) => {
                    out.extend((place as u16).to_be_bytes());
                    behind.extend(structure);
                }
                Part::Far(structure) => {
                    out.extend(place.to_be_bytes());
                    behind.extend(structure);
                }
            }
        }
        out.extend(behind);
        out
    }

    /// The structure of the parts: numbers of 16 bits, tags, structures for
    /// their offsets, and whatever else is a [`Part`].
    macro_rules! table {
        ($($part:expr),* $(,)?) => { join(vec![$(Part::from($part)),*]) };
    }
    pub(in crate::shaper) use table;

    fn long(number: u32) -> Part {
        Part::Bytes(number.to_be_bytes().to_vec())
    }

    use Part::Far as far;

    /// A `GSUB` or `GPOS` with the lookup list alone.
    fn with(lookups: Vec<u8>) -> Vec<u8> {
        table![1, 0, 0, 0, lookups]
    }

    /// One with a lookup of one subtable.
    fn one(kind: u16, subtable: Vec<u8>) -> Vec<u8> {
        with(table![1, table![kind, 0, 1, subtable]])
    }

    fn gsub(data: &[u8]) -> Option<Lookups> {
        Check::new(data).layout(data, false)
    }

    fn gpos(data: &[u8]) -> Option<Lookups> {
        Check::new(data).layout(data, true)
    }

    fn gdef(data: &[u8]) -> bool {
        Check::new(data).definitions(data).is_some()
    }

    /// The coverage of the glyphs 1 and 2.
    fn two() -> Vec<u8> {
        coverage1(&[1, 2])
    }

    fn ranges() -> Vec<u8> {
        coverage2(&[(1, 2, 0), (4, 4, 2)])
    }

    /// A class definition of format 1.
    fn classes1() -> Vec<u8> {
        table![1, 1, 2, 1, 0]
    }

    /// An anchor of format 3 with a device table for 9 to 12 pixels per em,
    /// and one that names a variation.
    fn anchor3() -> Vec<u8> {
        table![3, 5, 6, table![9, 12, 1, 0], table![0, 1, 0x8000]]
    }

    /// The parameters of the feature `size`.
    fn size(numbers: [u16; 5]) -> Vec<u8> {
        join(numbers.map(Part::from).into())
    }

    /// A context subtable of each format, then a chained one of each.
    fn contexts() -> [Vec<u8>; 6] {
        let rules = table![2, table![3, 2, 4, 5, 0, 0, 0, 0], table![1, 1, 0, 0]];
        let by_class = table![1, table![2, 1, 1, 0, 0]];
        let chained = table![2, table![1, 4, 2, 5, 2, 6, 7, 1, 0, 0], table![0, 1, 0, 0]];
        let chained_by_class = table![1, table![1, 1, 2, 1, 0, 1, 0, 0]];
        let more = || classes2(&[(3, 3, 1)]);
        [
            table![1, two(), 2, rules, 0],
            table![2, two(), more(), 2, 0, by_class],
            table![3, 2, 1, two(), ranges(), 0, 0],
            table![1, two(), 1, chained],
            table![
                2,
                two(),
                classes1(),
                more(),
                classes1(),
                2,
                0,
                chained_by_class
            ],
            table![3, 1, two(), 2, ranges(), two(), 1, two(), 2, 0, 0, 0, 0],
        ]
    }

    /// The marks' part of a mark attachment subtable.
    fn marks(anchors: [Vec<u8>; 2]) -> Vec<u8> {
        let [first, second] = anchors;
        table![2, 0, first, 1, second]
    }

    /// Script list, feature list and lookup list, filled.
    fn lists() -> [Vec<u8>; 3] {
        let languages = table![table![0, 0xFFFF, 2, 0, 1], 0];
        let other = table![0, 1, b"NLD ", table![0, 1, 0]];
        let characters = Part::Bytes(vec![0, 0, 0x41, 0, 0, 0x42]);
        let variant = table![0, 0, 0, 0, 0, 0, 2, characters];
        let parameters = table![
            6,
            b"aalt",
            table![0, 1, 0],
            b"cv01",
            table![variant, 1, 0],
            // Of a feature that has none.
            b"kern",
            table![99, 1, 0],
            b"size",
            table![size([100, 0, 0, 0, 0]), 0],
            b"size",
            table![size([100, 1, 300, 90, 110]), 0],
            b"ss01",
            table![table![0, 256], 2, 0, 0],
        ];
        [
            table![2, b"DFLT", languages, b"latn", other],
            parameters,
            table![1, table![1, 0, 1, table![1, two(), 1]]],
        ]
    }

    /// `FeatureVariations` with an empty record behind a filled one.
    fn variations() -> Vec<u8> {
        let condition = || table![1, 0, 0x1000, 0x4000];
        let conditions = table![2, far(condition()), far(condition())];
        let features = table![1, 0, 1, 0, far(table![0, 1, 0])];
        table![1, 0, 0, 2, far(conditions), far(features), long(0), long(0)]
    }

    /// A `GDEF` of a minor version, with what follows the parts that every
    /// version has.
    fn definitions(minor: u16, more: Vec<Part>) -> Vec<u8> {
        let points = table![two(), 2, table![2, 1, 2], table![0]];
        let carets = table![
            3,
            table![1, 5],
            table![2, 1],
            table![3, 5, table![9, 12, 1, 0]]
        ];
        let varied = table![1, table![3, 5, table![0, 1, 0x8000]]];
        let mut parts = vec![
            Part::from(1),
            Part::from(minor),
            Part::from(classes2(&[(1, 1, 3), (3, 3, 1)])),
            Part::from(points),
            Part::from(table![two(), 2, carets, varied]),
            Part::from(classes1()),
        ];
        parts.extend(more);
        join(parts)
    }

    fn store() -> Vec<u8> {
        let deltas = Part::Bytes(vec![1, 2, 3, 4, 5, 6]);
        table![
            1,
            far(table![1, 2, 1, 2, 3, 4, 5, 6]),
            2,
            far(table![2, 1, 2, 0, 1, deltas]),
            far(table![1, 0x8001, 1, 0, long(1)]),
        ]
    }

    /// Every type and format that OpenType 1.9 defines, each as a table's tag,
    /// the table, and how many of its last bytes belong to what may lie
    /// outside (T2).
    fn formats() -> Vec<(&'static [u8; 4], Vec<u8>, usize)> {
        let mut all = Vec::new();
        for (index, subtable) in contexts().into_iter().enumerate() {
            let kind = 5 + index as u16 / 3;
            all.push((b"GSUB", one(kind, subtable.clone()), 0));
            all.push((b"GPOS", one(2 + kind, subtable), 0));
        }
        let glyphs = table![2, 3, 4];
        let ligatures = table![2, table![5, 3, 1, 2], table![6, 1]];
        let extended = |kind, subtable| table![1, kind, far(subtable)];
        let substitutions = [
            one(1, table![1, two(), 1]),
            one(1, table![2, ranges(), 3, 4, 5, 6]),
            one(2, table![1, two(), 2, glyphs.clone(), table![0]]),
            one(3, table![1, two(), 1, glyphs]),
            one(4, table![1, two(), 2, ligatures, table![0]]),
            one(7, extended(6, contexts()[5].clone())),
            one(8, table![1, two(), 1, two(), 2, ranges(), two(), 2, 5, 6]),
            with(table![1, table![1, 0x10, 1, table![1, two(), 1], 3]]),
        ];
        all.extend(substitutions.map(|data| (b"GSUB", data, 0)));

        let device = |format| table![9, 12, format, 0];
        let varied = || table![0, 1, 0x8000];
        let [anchor1, anchor2] = [|| table![1, 5, 6], || table![2, 5, 6, 1]];
        let seats = || table![2, anchor1(), anchor3(), 0, anchor2()];
        let ligature = || table![2, seats(), table![1, anchor1(), anchor1()]];
        let pairs = table![2, 5, 1, 2, 6, 1, 2];
        let sized_pairs = table![1, 5, 9, device(1), varied()];
        let more = || classes2(&[(3, 3, 1)]);
        let extended_pairs = table![2, two(), 4, 0, classes1(), more(), 1, 1, 1];
        let positions = [
            (
                one(1, table![1, two(), 0x55, 1, 2, device(2), varied()]),
                14,
            ),
            (one(1, table![2, two(), 5, 2, 1, 2, 3, 4]), 0),
            (one(1, table![2, two(), 0x80, 2, device(3), 0]), 8),
            (one(2, table![1, two(), 4, 1, 2, pairs, table![0]]), 0),
            (one(2, table![1, two(), 0x44, 0x10, 1, sized_pairs]), 14),
            (
                one(
                    2,
                    table![2, two(), 4, 0, classes1(), more(), 2, 2, 1, 2, 3, 4],
                ),
                0,
            ),
            (
                one(
                    2,
                    table![2, two(), 0x44, 4, more(), 0, 1, 2, 1, device(1), 2, 3, 0, 4],
                ),
                8,
            ),
            (
                one(3, table![1, two(), 2, anchor1(), anchor2(), 0, anchor3()]),
                38,
            ),
            (
                one(
                    4,
                    table![
                        1,
                        two(),
                        ranges(),
                        2,
                        marks([anchor1(), anchor2()]),
                        seats()
                    ],
                ),
                38,
            ),
            (
                one(
                    5,
                    table![
                        1,
                        two(),
                        two(),
                        2,
                        marks([anchor3(), anchor1()]),
                        ligature()
                    ],
                ),
                12,
            ),
            (
                one(
                    6,
                    table![
                        1,
                        two(),
                        two(),
                        1,
                        marks([anchor1(), anchor3()]),
                        table![1, anchor1()]
                    ],
                ),
                6,
            ),
            (one(9, extended(2, extended_pairs)), 0),
        ];
        all.extend(positions.map(|(data, spare)| (b"GPOS", data, spare)));

        let [scripts, features, lookups] = lists();
        let filled = table![1, 1, scripts, features, lookups, far(variations())];
        all.push((b"GSUB", filled.clone(), 0));
        all.push((b"GPOS", filled, 0));
        let sets = || Part::from(table![1, 2, far(two()), far(ranges())]);
        all.push((b"GDEF", definitions(0, vec![]), 0));
        all.push((b"GDEF", definitions(2, vec![sets()]), 0));
        all.push((b"GDEF", definitions(3, vec![sets(), far(store())]), 0));
        all
    }

    fn counts(tag: &[u8; 4], data: &[u8]) -> bool {
        match tag {
            b"GSUB" => gsub(data).is_some(),
            b"GPOS" => gpos(data).is_some(),
            _ => gdef(data),
        }
    }

    #[test]
    fn every_structure_of_every_format_must_lie_in_the_table() {
        for (index, (tag, data, spare)) in formats().into_iter().enumerate() {
            for end in 0..=data.len() {
                let counts = counts(tag, &data[..end]);
                assert_eq!(counts, end + spare >= data.len(), "{index}, {end} bytes");
            }
        }
    }

    #[test]
    fn a_face_has_the_tables_that_count() {
        let table = |major: u16| table![major, 0, 0, 0, 0];
        let checked = |tables: &[(&[u8; 4], Vec<u8>)]| {
            let data = sfnt(0x0001_0000, tables);
            let directory = Directory::parse(&data, 0).unwrap();
            check(&Font::new(&data, &directory))
        };
        let good = checked(&[
            (b"GDEF", definitions(0, vec![])),
            (b"GPOS", table(1)),
            (b"GSUB", table(1)),
        ]);
        assert!(good.gsub.is_some_and(|gsub| gsub.list.is_empty()));
        assert!(good.gpos.is_some() && good.gdef.is_some());
        let bad = checked(&[(b"GDEF", vec![0; 12]), (b"GPOS", table(2))]);
        assert!(bad.gsub.is_none() && bad.gpos.is_none() && bad.gdef.is_none());
    }

    #[test]
    fn versions_newer_than_opentype_1_9_refuse_but_for_gdef() {
        let layout = |major: u16, minor: u16| table![major, minor, 0, 0, 0, 0, 0, 0];
        for (major, minor, counts) in [(1, 0, true), (1, 1, true), (1, 2, false), (2, 0, false)] {
            assert_eq!(gsub(&layout(major, minor)).is_some(), counts);
            assert_eq!(gpos(&layout(major, minor)).is_some(), counts);
        }
        let varied = |major: u16, features: u16| {
            let features = table![features, 0, 0];
            let variations = table![major, 0, 0, 1, long(0), far(features)];
            gsub(&table![1, 1, 0, 0, 0, far(variations)]).is_some()
        };
        assert!(varied(1, 1) && !varied(2, 1) && !varied(1, 2));

        // Mark glyph sets come with 1.2, the variation store with 1.3. What
        // comes later isn't known, and does no harm.
        let outside = || Part::from(9999);
        assert!(gdef(&definitions(1, vec![outside()])));
        assert!(!gdef(&definitions(2, vec![outside()])));
        assert!(gdef(&definitions(2, vec![Part::from(0), long(9999)])));
        assert!(!gdef(&definitions(3, vec![Part::from(0), long(9999)])));
        assert!(gdef(&definitions(
            4,
            vec![Part::from(0), long(0), long(9999)]
        )));
        assert!(!gdef(&table![2, 0, 0, 0, 0, 0]));
    }

    #[test]
    fn a_null_offset_leads_nowhere() {
        let substitutions = [
            one(1, table![1, 0, 0]),
            one(4, table![1, 0, 1, table![1, 0]]),
            one(5, table![1, 0, 1, table![1, 0]]),
            one(5, table![3, 1, 0, 0]),
            one(6, table![2, 0, 0, 0, 0, 1, 0]),
            one(6, table![3, 1, 0, 1, 0, 1, 0, 0]),
            one(8, table![1, 0, 1, 0, 1, 0, 0]),
            with(table![1, 0]),
            with(table![1, table![1, 0, 1, 0]]),
            table![1, 0, table![1, b"latn", 0], table![1, b"liga", 0], 0],
            table![1, 0, table![1, b"latn", table![0, 1, b"NLD ", 0]], 0, 0],
        ];
        for (index, data) in substitutions.iter().enumerate() {
            assert!(gsub(data).is_some(), "{index}");
        }
        let positions = [
            one(1, table![2, 0, 0, 0]),
            one(2, table![1, 0, 0, 0, 1, 0]),
            one(2, table![2, 0, 1, 0, 0, 0, 1, 1, 5]),
            one(3, table![1, 0, 1, 0, 0]),
            one(4, table![1, 0, 0, 1, 0, 0]),
            one(4, table![1, 0, 0, 1, table![1, 0, 0], table![1, 0]]),
            one(5, table![1, 0, 0, 1, 0, table![1, 0]]),
        ];
        for (index, data) in positions.iter().enumerate() {
            assert!(gpos(data).is_some(), "{index}");
        }
        assert!(gdef(&table![1, 0, 0, 0, 0, 0]));
        let carets = table![0, 1, table![1, 0]];
        assert!(gdef(&table![1, 0, 0, table![0, 1, 0], carets, 0]));
        assert!(gdef(&table![
            1,
            3,
            0,
            0,
            0,
            0,
            0,
            far(table![1, long(0), 1, long(0)])
        ]));
    }

    #[test]
    fn an_unknown_type_or_format_is_read_no_further() {
        // An offset past the end refuses, except where nobody knows that it is
        // one.
        for (kind, counts) in [(0, true), (8, false), (9, true), (300, true)] {
            assert_eq!(
                gsub(&with(table![1, table![kind, 0, 1, 999]])).is_some(),
                counts
            );
        }
        for (kind, counts) in [(0, true), (8, false), (9, false), (10, true)] {
            assert_eq!(
                gpos(&with(table![1, table![kind, 0, 1, 999]])).is_some(),
                counts
            );
        }
        for kind in 1..=8 {
            assert!(gsub(&one(kind, table![4])).is_some());
            assert!(gpos(&one(kind, table![0])).is_some());
        }
        assert!(gsub(&one(5, table![1, table![3, 999, 999], 0])).is_some());
        assert!(gsub(&one(6, table![2, 0, table![7], table![0], table![3], 0])).is_some());
        // Anchors, a list of mark sets, a caret, a variation's condition.
        let subtable = table![1, 0, 0, 1, marks([table![0], table![4]]), 0];
        assert!(gpos(&one(4, subtable)).is_some());
        assert!(gdef(&definitions(2, vec![Part::from(table![2, 999])])));
        assert!(gdef(&table![
            1,
            0,
            0,
            0,
            table![0, 1, table![1, table![4]]],
            0
        ]));
        let varied = |conditions| {
            let variations = table![1, 0, 0, 1, far(conditions), long(0)];
            gsub(&table![1, 1, 0, 0, 0, far(variations)]).is_some()
        };
        assert!(varied(table![1, far(table![2])]) && !varied(table![1, far(table![1])]));
        // But the format itself must lie in the table.
        assert!(gsub(&with(table![1, table![5, 0, 1, 8]])).is_none());
        assert!(!gdef(&table![1, 2, 0, 0, 0, 0, 14]));
        // And a variation store has no other format.
        let store = |format: u16| table![1, 3, 0, 0, 0, 0, 0, far(table![format, long(0), 0])];
        assert!(gdef(&store(1)) && !gdef(&store(2)));
    }

    #[test]
    fn a_context_of_coverages_has_input() {
        assert!(gsub(&one(5, table![3, 1, 0, 0])).is_some());
        assert!(gsub(&one(5, table![3, 0, 0, 0])).is_none());
        assert!(gsub(&one(6, table![3, 0, 1, 0, 0, 0])).is_some());
        assert!(gsub(&one(6, table![3, 1, 0, 0, 1, 0, 0])).is_none());
        // A rule without input has none less than one with the first glyph.
        assert!(gsub(&one(5, table![1, 0, 1, table![1, table![0, 0]]])).is_some());
        assert!(gsub(&one(6, table![1, 0, 1, table![1, table![0, 0, 0, 0]]])).is_some());
        assert!(gsub(&one(4, table![1, 0, 1, table![1, table![7, 0]]])).is_some());
    }

    #[test]
    fn the_extensions_of_a_lookup_lead_to_one_type() {
        let single = || far(table![1, 0, 0]);
        let to = |kind: u16| table![1, kind, single()];
        let lookup = |first, second| gsub(&with(table![1, table![7, 0, 2, first, second]]));
        assert_eq!(lookup(to(1), to(1)).unwrap().list[0].kind, 1);
        assert!(lookup(to(1), to(2)).is_none());
        // One of an unknown format states no type, nor does one that is missing.
        assert!(lookup(table![2], table![3]).is_some());
        assert!(lookup(table![2], to(1)).is_none());
        assert!(gsub(&with(table![1, table![7, 0, 2, to(1), 0]])).is_none());
        // An undefined type leads nobody knows where.
        let nowhere = |kind: u16| table![1, kind, long(999)];
        assert!(lookup(nowhere(0), nowhere(0)).is_some());
        assert!(lookup(nowhere(300), nowhere(300)).is_some());
        assert!(lookup(nowhere(9), nowhere(10)).is_none());
        assert!(lookup(nowhere(1), nowhere(1)).is_none());
        // Nor is there anything of a defined one at a null offset.
        assert!(gsub(&one(7, table![1, 1, long(0)])).is_none());
        // An extension leads to no extension, which is another type in `GPOS`.
        assert!(gsub(&one(7, to(7))).is_none() && gsub(&one(7, to(9))).is_some());
        assert!(gpos(&one(9, to(9))).is_none() && gpos(&one(9, to(7))).is_some());
    }

    #[test]
    fn the_parameters_of_features_are_checked_by_their_tag() {
        let feature = |tag, parameters: u16, more: Vec<u8>| {
            let feature = table![parameters, 0, Part::Bytes(more)];
            gsub(&table![1, 0, 0, table![1, tag, feature], 0]).is_some()
        };
        let size = |numbers| feature(b"size", 4, size(numbers));
        assert!(size([100, 0, 0, 0, 0]));
        assert!(size([100, 7, 256, 100, 100]) && size([100, 0, 32_767, 1, 200]));
        assert!(!size([0, 0, 0, 0, 0]) && !size([0, 1, 256, 0, 10]));
        assert!(!size([100, 7, 0, 0, 0]) && !size([100, 7, 255, 100, 100]));
        assert!(!size([100, 7, 32_768, 100, 100]));
        assert!(!size([100, 7, 256, 101, 200]) && !size([100, 7, 256, 50, 99]));
        for (tag, needed) in [(b"size", 10), (b"ss20", 4), (b"cv99", 14)] {
            let parameters = |bytes: usize| [&[0, 100][..], &[0; 12]].concat()[..bytes].to_vec();
            assert!(feature(tag, 4, parameters(needed)), "{needed}");
            assert!(!feature(tag, 4, parameters(needed - 1)), "{needed}");
            assert!(feature(tag, 0, vec![]) && !feature(tag, 999, vec![]));
        }
        assert!(feature(b"kern", 999, vec![]));
    }

    #[test]
    fn device_tables_and_most_anchors_may_lie_outside() {
        let outside = || table![3, 0, 0, 999, 999];
        for subtable in [table![1, 0, 0x10, 999], table![2, 0, 0x80, 1, 999]] {
            assert!(gpos(&one(1, subtable)).is_some());
        }
        assert!(gpos(&one(2, table![1, 0, 0x10, 0x20, 1, table![1, 7, 999, 999]])).is_some());
        assert!(gpos(&one(3, table![1, 0, 2, 999, outside(), 0, table![3]])).is_some());
        let marks_to = |kind, own, seats| gpos(&one(kind, table![1, 0, 0, 1, own, seats]));
        let own = |anchor: Vec<u8>| table![1, 0, anchor];
        for kind in [4, 6] {
            let good = || own(table![1, 5, 6]);
            assert!(marks_to(kind, good(), table![2, 999, outside()]).is_some());
            // The own anchor of a mark may not.
            assert!(marks_to(kind, table![1, 0, 999], table![0]).is_none());
            assert!(marks_to(kind, own(outside()), table![0]).is_none());
            assert!(marks_to(kind, own(table![1, 5]), table![2, 999, 999]).is_some());
            // Nor may the list of the others.
            assert!(marks_to(kind, good(), table![9, 0]).is_none());
        }
        let ligatures = table![1, table![1, 999]];
        assert!(marks_to(5, own(table![1, 5, 6]), ligatures).is_some());
        assert!(marks_to(5, own(table![1, 5, 6]), table![1, 999]).is_none());
        // A caret's device table is part of `GDEF`, which counts as a whole.
        let caret = |device: u16| table![0, 1, table![1, table![3, 0, device]]];
        assert!(gdef(&table![1, 0, 0, 0, caret(0), 0]));
        assert!(!gdef(&table![1, 0, 0, 0, caret(999), 0]));
    }

    #[test]
    fn the_upper_byte_of_a_value_format_says_nothing() {
        let lookups = |second: u16, pair| {
            let data = one(2, table![1, 0, 4, second, 1, table![1, pair]]);
            gpos(&data).map(|lookups| lookups.list[0].plain)
        };
        assert_eq!(lookups(0xFF00, Part::Bytes(vec![0, 7, 0, 5])), Some(true));
        assert_eq!(
            lookups(0xFF01, Part::Bytes(vec![0, 7, 0, 5, 0, 6])),
            Some(false)
        );
        assert_eq!(lookups(0xFF01, Part::Bytes(vec![0, 7, 0, 5])), None);
    }

    #[test]
    fn a_variation_store_has_no_more_words_than_regions() {
        let store = |words: u16, bytes: usize| {
            let data = table![2, words, 1, 0, Part::Bytes(vec![0; bytes])];
            gdef(&table![
                1,
                3,
                0,
                0,
                0,
                0,
                0,
                far(table![1, long(0), 1, far(data)])
            ])
        };
        assert!(store(0, 2) && !store(0, 1));
        assert!(store(1, 4) && !store(1, 3));
        assert!(store(0x8001, 8) && !store(0x8001, 7));
        assert!(!store(2, 99) && !store(0x8002, 99));
    }

    #[test]
    fn the_lookups_are_noted_as_they_stand() {
        let context = || contexts()[5].clone();
        let data = with(table![
            7,
            0,
            table![
                1,
                0x10,
                3,
                table![1, two(), 1],
                0,
                table![2, table![9], 0],
                42
            ],
            table![
                7,
                8,
                2,
                table![1, 6, far(context())],
                table![1, 6, far(context())]
            ],
            table![300, 0x100, 1, 0],
            table![3, 0, 0],
            table![2, 0, 1, table![1, 0, 0]],
            table![2, 0x10, 0, 0xFFFF],
        ]);
        let found = gsub(&data).unwrap();
        let lookup = |index: usize| {
            let lookup = &found.list[index];
            let of = found.subtables_of(lookup);
            let kinds = (lookup.kind, lookup.flags, lookup.mark_set);
            (kinds, of, lookup.plain)
        };
        assert_eq!(lookup(0), ((0, 0, 0), &[][..], false));
        let (kinds, singles, _) = lookup(1);
        assert_eq!((kinds, singles.len()), ((1, 0x10, 42), 2));
        let at = |place: u32| &data[place as usize..];
        assert!(at(singles[0].at).starts_with(&[0, 1]));
        assert!(at(singles[0].coverage.unwrap().get()).starts_with(&two()));
        assert!(at(singles[1].at).starts_with(&[0, 2]) && singles[1].coverage.is_none());
        let (kinds, chained, plain) = lookup(2);
        assert_eq!((kinds, chained.len(), plain), ((6, 8, 0), 2, false));
        // Of a context of coverages it is the first of the input.
        let input = at(chained[1].at)[8..10].try_into().unwrap();
        let place = chained[1].at + u32::from(u16::from_be_bytes(input));
        assert_eq!(chained[1].coverage.unwrap().get(), place);
        // Bits 1 and 2, and 4 for the ranges.
        let glyphs = [singles[0], singles[1], chained[1]].map(|subtable| subtable.glyphs);
        assert_eq!(glyphs, [0b110, 0, 0b1_0110]);
        assert_eq!(found.list[1].sieve, Sieve::of([1, 2].into_iter()));
        assert_eq!(lookup(3), ((0, 0x100, 0), &[][..], false));
        assert_eq!(lookup(4), ((3, 0, 0), &[][..], false));
        let (kinds, pieces, plain) = lookup(5);
        assert_eq!((kinds, pieces.len(), plain), ((2, 0, 0), 1, true));
        assert_eq!(lookup(6), ((2, 0x10, 0xFFFF), &[][..], true));
        assert!(found.has_type_3);
        assert!(!gsub(&one(1, table![1, 0, 1])).unwrap().has_type_3);
        assert!(
            gpos(&one(9, table![1, 3, far(table![1, 0, 0])]))
                .unwrap()
                .has_type_3
        );
    }

    #[test]
    fn a_table_that_shares_too_much_does_not_count() {
        // A structure of `head` and `times` offsets that lead to one other.
        let sharing = |head: &[u16], times: u16, shared: Vec<u8>| {
            let place = 2 * (head.len() as u16 + 1 + times);
            let numbers = head.iter().copied().chain([times]);
            let offsets = (0..times).map(|_| place);
            let mut parts: Vec<_> = numbers.chain(offsets).map(Part::from).collect();
            parts.push(Part::Bytes(shared));
            join(parts)
        };
        let wide = || table![1, coverage1(&(0..200).collect::<Vec<_>>()), 0];
        let shared = |times| gsub(&with(table![1, sharing(&[1, 0], times, wide())]));
        assert_eq!(shared(80).unwrap().subtables.len(), 80);
        assert!(shared(100).is_none());
        // A subtable that says nothing counts too, as it is kept.
        let shared = |times| gsub(&with(sharing(&[], times, sharing(&[1, 0], 200, table![9]))));
        assert_eq!(shared(5).unwrap().subtables.len(), 1000);
        assert!(shared(20).is_none());
    }

    /// The 16-bit number at `at`, which has to be there.
    fn read(data: &[u8], at: usize) -> usize {
        number(&data[at..at + 2])
    }

    /// The records of `size` bytes behind their count at `at`.
    fn list(data: &[u8], at: usize, size: usize) -> &[u8] {
        &data[at + 2..][..read(data, at) * size]
    }

    /// What `records` of `size` bytes lead to from the start of `data` by the
    /// offsets of `width` bytes at their ends, but for those that are null.
    fn led<'a>(
        data: &'a [u8],
        records: &'a [u8],
        size: usize,
        width: usize,
    ) -> impl Iterator<Item = &'a [u8]> {
        let offsets = records
            .chunks_exact(size)
            .map(move |r| number(&r[size - width..]));
        offsets
            .filter(|&offset| offset != 0)
            .map(|offset| &data[offset..])
    }

    /// As [`led`], for the 16-bit offsets of a list whose count is at `at`.
    fn leads(data: &[u8], at: usize) -> impl Iterator<Item = &[u8]> {
        led(data, list(data, at, 2), 2, 2)
    }

    /// As [`led`], for the 16-bit offset at `at`.
    fn lead(data: &[u8], at: usize) -> impl Iterator<Item = &[u8]> {
        led(data, &data[at..at + 2], 2, 2)
    }

    fn read_coverage(data: &[u8]) {
        match read(data, 0) {
            1 => _ = list(data, 2, 2),
            2 => _ = list(data, 2, 6),
            _ => {}
        }
    }

    fn read_classes(data: &[u8]) {
        match read(data, 0) {
            1 => _ = list(data, 4, 2),
            2 => _ = list(data, 2, 6),
            _ => {}
        }
    }

    /// Reads every array of a table that counts as the parts behind the check
    /// do: by plain indices, which panic past the end. O(bytes read).
    fn read_layout(data: &[u8], found: &Lookups, positions: bool) {
        for scripts in lead(data, 4) {
            for script in led(scripts, list(scripts, 0, 6), 6, 2) {
                let others = led(script, list(script, 2, 6), 6, 2);
                others
                    .chain(lead(script, 0))
                    .for_each(|language| _ = list(language, 4, 2));
            }
        }
        for features in lead(data, 6) {
            for feature in led(features, list(features, 0, 6), 6, 2) {
                list(feature, 2, 2);
            }
        }
        if read(data, 2) == 1 {
            for variations in led(data, &data[10..14], 4, 4) {
                let count = number(&variations[4..8]);
                let records = &variations[8..][..8 * count];
                for features in led(variations, records, 8, 4) {
                    let substitutions = led(features, list(features, 4, 6), 6, 4);
                    substitutions.for_each(|feature| _ = list(feature, 2, 2));
                }
                let sets = records
                    .chunks_exact(8)
                    .flat_map(|r| led(variations, &r[..4], 4, 4));
                for condition in sets.flat_map(|set| led(set, list(set, 0, 4), 4, 4)) {
                    assert!(read(condition, 0) != 1 || condition.len() >= 8);
                }
            }
        }
        for lookup in &found.list {
            for subtable in found.subtables_of(lookup) {
                if let Some(place) = subtable.coverage {
                    let covered = &data[place.get() as usize..];
                    read_coverage(covered);
                    coverage_ranges(covered, |first, last| {
                        for glyph in [first, first.midpoint(last), last] {
                            assert!(lookup.sieve.may_hold(glyph));
                            assert!(subtable.glyphs >> (glyph & 63) & 1 != 0);
                        }
                    });
                }
                read_subtable(&data[subtable.at as usize..], lookup.kind, positions);
            }
        }
    }

    fn read_subtable(data: &[u8], kind: u8, positions: bool) {
        let contexts = if positions { [7, 8] } else { [5, 6] };
        let format = read(data, 0);
        if contexts.contains(&kind) {
            return read_context(data, format, kind == contexts[1]);
        }
        match (positions, kind, format) {
            (false, 1, 1) => _ = read(data, 4),
            (false, 1, 2) => _ = list(data, 4, 2),
            (false, 2 | 3, 1) => leads(data, 4).for_each(|glyphs| _ = list(glyphs, 0, 2)),
            (false, 4, 1) => {
                for ligature in leads(data, 4).flat_map(|set| leads(set, 0)) {
                    let parts = read(ligature, 2).saturating_sub(1);
                    assert!(ligature.len() >= 4 + 2 * parts);
                }
            }
            (false, 8, 1) => {
                let [after, glyphs, end] = lists_of_context(data, 4, 0);
                leads(data, 4)
                    .chain(leads(data, after))
                    .for_each(read_coverage);
                assert!(data.len() >= end && read(data, glyphs) * 2 + glyphs + 2 == end);
            }
            (true, 1, 1) => assert!(data.len() >= 6 + value(data, 4)),
            (true, 1, 2) => _ = list(data, 6, value(data, 4)),
            (true, 2, 1) => {
                let size = 2 + value(data, 4) + value(data, 6);
                leads(data, 8).for_each(|pairs| _ = list(pairs, 0, size));
            }
            (true, 2, 2) => {
                lead(data, 8).chain(lead(data, 10)).for_each(read_classes);
                let size = value(data, 4) + value(data, 6);
                assert!(data.len() >= 16 + read(data, 12) * read(data, 14) * size);
            }
            (true, 3, 1) => _ = list(data, 4, 4),
            (true, 4..=6, 1) => {
                lead(data, 4).for_each(read_coverage);
                for marks in lead(data, 8) {
                    for anchor in led(marks, list(marks, 0, 4), 4, 2) {
                        let format = read(anchor, 0);
                        assert!(!(1..=3).contains(&format) || anchor.len() >= 4 + 2 * format);
                    }
                }
                let row = 2 * read(data, 6);
                for seats in lead(data, 10) {
                    if kind == 5 {
                        leads(seats, 0).for_each(|seats| _ = list(seats, 0, row));
                    } else {
                        list(seats, 0, row);
                    }
                }
            }
            _ => {}
        }
    }

    /// The bytes of a value of the format at `at`.
    fn value(data: &[u8], at: usize) -> usize {
        2 * data[at + 1].count_ones() as usize
    }

    /// Where three lists behind their counts end, the second without `missing`
    /// of its numbers.
    fn lists_of_context(data: &[u8], at: usize, missing: usize) -> [usize; 3] {
        let first = at + 2 + 2 * read(data, at);
        let second = first + 2 + 2 * read(data, first).saturating_sub(missing);
        [first, second, second + 2 + 2 * read(data, second)]
    }

    fn read_context(data: &[u8], format: usize, chained: bool) {
        match (format, chained) {
            (1 | 2, false) => {
                if format == 2 {
                    lead(data, 4).for_each(read_classes);
                }
                for rule in leads(data, 2 + 2 * format).flat_map(|set| leads(set, 0)) {
                    let numbers = read(rule, 0).saturating_sub(1) + 2 * read(rule, 2);
                    assert!(rule.len() >= 4 + 2 * numbers);
                }
            }
            (1 | 2, true) => {
                if format == 2 {
                    let classes = [4, 6, 8].into_iter().flat_map(|at| lead(data, at));
                    classes.for_each(read_classes);
                }
                let sets = if format == 1 { 4 } else { 10 };
                for rule in leads(data, sets).flat_map(|set| leads(set, 0)) {
                    let [_, _, records] = lists_of_context(rule, 0, 1);
                    list(rule, records, 4);
                }
            }
            (3, false) => {
                let end = 6 + 2 * read(data, 2);
                led(data, &data[6..end], 2, 2).for_each(read_coverage);
                assert!(end > 6 && data.len() >= end + 4 * read(data, 4));
            }
            (3, true) => {
                let [input, after, records] = lists_of_context(data, 2, 0);
                for at in [2, input, after] {
                    leads(data, at).for_each(read_coverage);
                }
                assert!(read(data, input) > 0);
                list(data, records, 4);
            }
            _ => {}
        }
    }

    fn read_definitions(data: &[u8]) {
        lead(data, 4).chain(lead(data, 10)).for_each(read_classes);
        if read(data, 2) >= 2 {
            for sets in lead(data, 12).filter(|sets| read(sets, 0) == 1) {
                led(sets, list(sets, 2, 4), 4, 4).for_each(read_coverage);
            }
        }
        if read(data, 2) >= 3 {
            for store in led(data, &data[14..18], 4, 4) {
                assert_eq!(read(store, 0), 1);
                led(store, &store[2..6], 4, 4).for_each(|regions| {
                    list(regions, 2, 6 * read(regions, 0));
                });
                for deltas in led(store, list(store, 6, 4), 4, 4) {
                    let (words, regions) = (read(deltas, 2), read(deltas, 4));
                    let row = (regions + (words & 0x7FFF)) * if words > 0x7FFF { 2 } else { 1 };
                    assert!(deltas.len() >= 6 + 2 * regions + read(deltas, 0) * row);
                }
            }
        }
    }

    /// Checks a table, and reads it if it counts.
    fn check_and_read(tag: &[u8; 4], data: &[u8]) {
        match tag {
            b"GSUB" => _ = gsub(data).map(|found| read_layout(data, &found, false)),
            b"GPOS" => _ = gpos(data).map(|found| read_layout(data, &found, true)),
            _ if gdef(data) => read_definitions(data),
            _ => {}
        }
    }

    /// Checks and reads `data` whole, cut at every length, and with each byte
    /// set to 0 and to 255.
    fn damage(tag: &[u8; 4], mut data: Vec<u8>) {
        assert!(counts(tag, &data));
        for end in 0..=data.len() {
            check_and_read(tag, &data[..end]);
        }
        for at in 0..data.len() {
            let byte = data[at];
            for damaged in [0, 255] {
                data[at] = damaged;
                check_and_read(tag, &data);
            }
            data[at] = byte;
        }
    }

    #[test]
    fn whoever_reads_a_table_that_counts_stays_within_it() {
        for (tag, data, _) in formats() {
            damage(tag, data);
        }
        let [_, mono, neue, _] = bundled();
        for face in [mono, neue] {
            for tag in [b"GSUB", b"GPOS", b"GDEF"] {
                if let Some(data) = face.font().table(Tag::new(tag)) {
                    damage(tag, data.to_vec());
                }
            }
        }
    }
}
