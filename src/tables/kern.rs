//! `kern`, in its Microsoft and Apple headers, with pair subtables of
//! formats 0 (sorted glyph pairs) and 2 (class arrays)
//! (`docs/design.md`, Tables). Other formats, and Apple's
//! variation subtables, are not read.

use super::{Error, Result, i16_at, slice, u16_at, u32_at};

/// A `kern` table.
#[derive(Clone, Copy, Debug)]
pub struct Kern<'a> {
    data: &'a [u8],
    apple: bool,
    count: u32,
}

/// A subtable of `kern`.
#[derive(Clone, Copy, Debug)]
pub struct Subtable<'a> {
    /// The subtable from its header.
    data: &'a [u8],
    header: usize,
    /// The pairs of format 0, sorted by both glyphs, or `None` if the data
    /// don't hold them. Empty for another format.
    pairs: Option<&'a [Pair]>,
    pub format: u8,
    pub horizontal: bool,
    pub cross_stream: bool,
    pub variation: bool,
}

/// A pair of glyphs, left and right, and its value.
type Pair = [u8; 6];

/// The pairs behind the header of a subtable of format 0, whose data are `body`.
fn pairs(body: &[u8]) -> Option<&[Pair]> {
    let count = usize::from(u16_at(body, 0).ok()?);
    Some(slice(body, 8, 6 * count).ok()?.as_chunks().0)
}

/// Both glyphs of `pair`, as the number by which pairs are sorted.
fn glyphs(&[a, b, c, d, ..]: &Pair) -> u32 {
    u32::from_be_bytes([a, b, c, d])
}

impl<'a> Kern<'a> {
    /// The table in `data`: of major version 0 with a 16-bit count of subtables,
    /// or Apple's 1 with a 32-bit one. O(1).
    pub fn open(data: &'a [u8]) -> Result<Kern<'a>> {
        let (apple, count) = match u16_at(data, 0)? {
            0 => (false, u32::from(u16_at(data, 2)?)),
            1 => (true, u32_at(data, 4)?),
            _ => return Err(Error::Unsupported("kern version")),
        };
        Ok(Kern { data, apple, count })
    }

    /// The subtables that are there, in order: those whose data hold what their
    /// format reads. Where a length holds no header or passes the table's end
    /// nothing leads to the next one, and the list ends. A 16-bit length that more than
    /// 64 KiB of pairs overflow is read as theirs, and the last one's data reach to the
    /// table's end whatever its length says. O(1) per subtable.
    pub fn subtables(&self) -> impl Iterator<Item = Subtable<'a>> + Clone + 'a {
        let Kern { data, apple, count } = *self;
        let mut at = if apple { 8 } else { 4 };
        let subtables = (1..=count).map_while(move |number| {
            let rest = data.get(at..)?;
            let (header, length) = if apple {
                (8, u32_at(rest, 0).ok()? as usize)
            } else {
                let length = usize::from(u16_at(rest, 2).ok()?);
                // More than 64 KiB of pairs overflow the field.
                let whole = 14 + 6 * u16_at(rest, 6).map_or(0, usize::from);
                let is_theirs = whole <= rest.len() && rest[4] == 0 && whole & 0xffff == length;
                (6, if is_theirs { whole } else { length })
            };
            let end = if number < count { length } else { rest.len() };
            let data = rest.get(..end).filter(|_| header <= end)?;
            at = at.saturating_add(length);
            // The flags and the format are a byte each, in either order.
            let [high, low] = u16_at(rest, 4).ok()?.to_be_bytes();
            let (flags, format) = if apple { (high, low) } else { (low, high) };
            Some(Subtable {
                data,
                header,
                pairs: match format {
                    0 => pairs(&data[header..]),
                    _ => Some(&[]),
                },
                format,
                horizontal: if apple {
                    flags & 0x80 == 0
                } else {
                    flags & 0x01 != 0
                },
                cross_stream: flags & if apple { 0x40 } else { 0x04 } != 0,
                variation: apple && flags & 0x20 != 0,
            })
        });
        subtables.filter(Subtable::is_whole)
    }

    /// Whether a subtable kerns across the line. O(subtables).
    pub fn has_cross_stream(&self) -> bool {
        self.subtables().any(|s| s.cross_stream)
    }
}

impl<'a> Subtable<'a> {
    /// Whether a pair can begin with `left` by the subtable's
    /// [`Subtable::firsts`]. O(1).
    pub fn begins(&self, firsts: &[u16], left: u16) -> bool {
        let left = usize::from(left);
        firsts.is_empty() || left + 1 < firsts.len() && firsts[left] != firsts[left + 1]
    }

    /// The kerning of the pair `left`, `right` in font units, 0 for none or an
    /// unread format. `firsts` are the subtable's [`Subtable::firsts`], or empty.
    /// O(log pairs of `left`), without `firsts` O(log pairs).
    pub fn kerning(&self, firsts: &[u16], left: u16, right: u16) -> i32 {
        let value = match self.format {
            0 => self.by_pairs(firsts, left, right),
            2 => self.by_classes(left, right),
            _ => None,
        };
        i32::from(value.unwrap_or(0))
    }

    /// Whether its data hold what the format reads. O(1).
    fn is_whole(&self) -> bool {
        match self.format {
            0 => self.pairs.is_some(),
            2 => {
                let array = u16_at(self.data, self.header + 6);
                array.is_ok_and(|at| usize::from(at) <= self.data.len())
                    && [2, 4].iter().all(|&field| self.classes(field).is_ok())
            }
            _ => true,
        }
    }

    /// For each glyph, the number of pairs whose left glyph is a lower one, up
    /// to the glyph behind the last left one. So the pairs of a glyph, or that
    /// it has none, are known without a search. Empty if the pairs are out of
    /// order or take less space than this would, and for another format.
    /// O(pairs).
    pub fn firsts(&self) -> Vec<u16> {
        let pairs = self.pairs.unwrap_or_default();
        let size = pairs
            .last()
            .map_or(0, |last| (glyphs(last) >> 16) as usize + 2);
        if size == 0 || size > 3 * pairs.len() {
            return Vec::new();
        }
        let mut firsts = Vec::with_capacity(size);
        let mut last = None;
        for (number, pair) in pairs.iter().map(glyphs).enumerate() {
            if last.is_some_and(|last| last >= pair) {
                return Vec::new();
            }
            last = Some(pair);
            let left = (pair >> 16) as usize;
            if left >= firsts.len() {
                firsts.resize(left + 1, number as u16);
            }
        }
        firsts.push(pairs.len() as u16);
        firsts
    }

    /// Format 0. O(log pairs), those of `left` alone if `firsts` has them.
    fn by_pairs(&self, firsts: &[u16], left: u16, right: u16) -> Option<i16> {
        let mut pairs = self.pairs?;
        if !firsts.is_empty() {
            let left = usize::from(left);
            let from = usize::from(*firsts.get(left)?);
            pairs = pairs.get(from..usize::from(*firsts.get(left + 1)?))?;
        }
        let wanted = u32::from(left) << 16 | u32::from(right);
        let [.., high, low] = pairs[pairs.binary_search_by_key(&wanted, glyphs).ok()?];
        Some(i16::from_be_bytes([high, low]))
    }

    /// Format 2: the class table that the header names at `field`, its first
    /// glyph and an offset for this one and each behind it.
    fn classes(&self, field: usize) -> Result<(u16, &'a [[u8; 2]])> {
        let at = usize::from(u16_at(self.data, self.header + field)?);
        let count = usize::from(u16_at(self.data, at + 2)?);
        let offsets = slice(self.data, at + 4, 2 * count)?.as_chunks().0;
        Ok((u16_at(self.data, at)?, offsets))
    }

    /// Format 2: the value at the sum of both glyphs' offsets, in bytes from
    /// the subtable's start, or `None` before the array, past the data and for
    /// a glyph that its class table doesn't list. O(1).
    fn by_classes(&self, left: u16, right: u16) -> Option<i16> {
        let offset = |field: usize, glyph: u16| {
            let (first, offsets) = self.classes(field).ok()?;
            let offset = offsets.get(usize::from(glyph.checked_sub(first)?))?;
            Some(usize::from(u16::from_be_bytes(*offset)))
        };
        let array = usize::from(u16_at(self.data, self.header + 6).ok()?);
        let into = (offset(2, left)? + offset(4, right)?).checked_sub(array)?;
        // An odd offset is that of the value whose second byte it names.
        i16_at(self.data, array + into / 2 * 2).ok()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::super::tests::Bytes;
    use super::*;
    use crate::shader::interpret::Random;

    /// A table of `subtables`, each its flags, its format and what follows its
    /// header, under `apple`'s header or Microsoft's.
    pub fn table(apple: bool, subtables: &[(u8, u8, Vec<u8>)]) -> Vec<u8> {
        let mut out = Bytes::default();
        match apple {
            true => out.u32(0x0001_0000).u32(subtables.len() as u32),
            false => out.u16(0).u16(subtables.len() as u16),
        };
        for (flags, format, body) in subtables {
            match apple {
                true => out.u32(8 + body.len() as u32).u8(*flags).u8(*format).u16(0),
                false => (out.u16(0).u16((6 + body.len()) as u16))
                    .u8(*format)
                    .u8(*flags),
            };
            out.bytes(body);
        }
        out.0
    }

    /// What follows the header in format 0.
    pub fn pairs(pairs: &[(u16, u16, i16)]) -> Vec<u8> {
        let mut out = Bytes::default();
        out.u16(pairs.len() as u16).bytes(&[0; 6]);
        for &(left, right, value) in pairs {
            out.u16(left).u16(right).i16(value);
        }
        out.0
    }

    /// Format 2 under Microsoft's header: glyph 1 on the left has the offset
    /// `left`, and glyph 2 on the right has `right`. The array of 50 and 60
    /// begins at 26 and ends the data.
    pub fn classes(left: u16, right: u16) -> Vec<u8> {
        let mut out = Bytes::default();
        out.u16(4).u16(14).u16(20).u16(26);
        out.u16(1).u16(1).u16(left).u16(2).u16(1).u16(right);
        out.i16(50).i16(60);
        out.0
    }

    fn subtable(table: &[u8]) -> Subtable<'_> {
        Kern::open(table).unwrap().subtables().next().unwrap()
    }

    /// The value between glyphs 1 and 2 in each subtable that is there.
    fn values(table: &[u8]) -> Vec<i32> {
        let subtables = Kern::open(table).unwrap().subtables();
        subtables.map(|its| its.kerning(&[], 1, 2)).collect()
    }

    #[test]
    fn the_offsets_of_both_classes_lead_into_the_array() {
        let value = |left, right| {
            let table = table(false, &[(1, 2, classes(left, right))]);
            let subtable = subtable(&table);
            // A glyph that its class table doesn't list has no value.
            for (left, right) in [(0, 2), (1, 1), (1, 3), (2, 2)] {
                assert_eq!(subtable.kerning(&[], left, right), 0);
            }
            subtable.kerning(&[], 1, 2)
        };
        assert_eq!([value(26, 0), value(26, 2), value(20, 8)], [50, 60, 60]);
        assert_eq!([value(27, 0), value(26, 1), value(28, 1)], [50, 50, 60]);
        // Before the array and past the data.
        assert_eq!([value(24, 0), value(0, 0)], [0, 0]);
        assert_eq!([value(30, 0), value(0xffff, 0xffff)], [0, 0]);
    }

    #[test]
    fn a_length_leads_to_the_next_subtable_and_the_last_ones_nowhere() {
        for (apple, header) in [(false, 6), (true, 8)] {
            let one = |value| pairs(&[(1, 2, value)]);
            let good = table(apple, &[(1, 0, one(50)), (1, 0, one(60))]);
            let (whole, end) = (header + one(0).len(), good.len());
            // Where the lengths stand.
            let (first, second) = (header, header + whole);
            let with = |at: usize, length: usize, end: usize| {
                let mut table = good[..end].to_vec();
                let bytes = (length as u32).to_be_bytes();
                let bytes = if apple { &bytes[..] } else { &bytes[2..] };
                table[at..at + bytes.len()].copy_from_slice(bytes);
                values(&table)
            };
            assert_eq!(with(first, whole, end), [50, 60]);
            for length in [0, header - 1, header, whole + 1, 0xffff] {
                assert_eq!(with(second, length, end), [50, 60]);
            }
            // The last pair is cut off.
            assert_eq!(with(second, whole, end - 1), [50]);
            for length in [0, header - 1, 0xffff] {
                assert_eq!(with(first, length, end), []);
            }
            // The first one's pair stands behind its end.
            assert!(!with(first, header, end).contains(&50));
        }
        // More pairs than a 16-bit length can say.
        for count in [10_920, 10_921, 12_000] {
            let all: Vec<_> = (0..count).map(|at| (at / 100, at % 100, 50)).collect();
            let table = table(false, &[(1, 0, pairs(&all)), (1, 0, pairs(&[(1, 2, 60)]))]);
            assert_eq!(values(&table), [50, 60]);
        }
        // Fewer subtables than the count says, and more.
        let mut table = table(false, &[(1, 0, pairs(&[(1, 2, 50)])), (1, 0, pairs(&[]))]);
        for (count, there) in [(1, &[50][..]), (2, &[50, 0]), (3, &[50, 0])] {
            table[3] = count;
            assert_eq!(values(&table), there);
        }
    }

    #[test]
    fn a_subtable_that_is_not_whole_takes_no_other_one_along() {
        let is_there = |field: usize, at: u16| {
            let mut body = classes(26, 0);
            body[field..field + 2].copy_from_slice(&at.to_be_bytes());
            let ends = [1, 2].map(|value| (1, 0, pairs(&[(1, 2, value)])));
            let [first, last] = ends;
            let values = values(&table(false, &[first, (1, 2, body), last]));
            assert_eq!((values[0], values[values.len() - 1]), (1, 2));
            values.len() == 3
        };
        // The class tables are named at 2 and 4, the array at 6.
        assert!(is_there(2, 14) && is_there(4, 20) && is_there(6, 30));
        assert!(!is_there(2, 28) && !is_there(4, 28) && !is_there(6, 31));
        // The count of the left one.
        assert!(is_there(10, 6) && !is_there(10, 7));
        // Of a format that isn't read, nothing is asked.
        assert_eq!(values(&table(false, &[(1, 3, vec![])])), [0]);
    }

    #[test]
    fn the_index_leads_to_every_pair_and_to_no_other() {
        let mut random = Random(1);
        let mut next = |below: u64| random.below(below) as u16;
        for round in 0..200 {
            let count = 1 + next(40);
            let glyphs = 1 + u64::from(next(60));
            let mut list: Vec<_> = (0..count)
                .map(|value| (next(glyphs), next(glyphs), value as i16 + 1))
                .collect();
            if round % 4 != 0 {
                list.sort();
                list.dedup_by_key(|&mut (left, right, _)| (left, right));
            }
            let sorted = list.is_sorted_by(|a, b| (a.0, a.1) < (b.0, b.1));
            let last = usize::from(list[list.len() - 1].0);
            let table = table(false, &[(1, 0, pairs(&list))]);
            let subtable = subtable(&table);
            let firsts = subtable.firsts();
            if !sorted || last + 2 > 3 * list.len() {
                assert!(firsts.is_empty());
            } else {
                assert_eq!(firsts.len(), last + 2);
            }
            for left in 0..64 {
                for right in 0..64 {
                    let value = subtable.kerning(&[], left, right);
                    assert_eq!(subtable.kerning(&firsts, left, right), value);
                    if sorted {
                        let pair = list.iter().find(|pair| (pair.0, pair.1) == (left, right));
                        assert_eq!(value, pair.map_or(0, |pair| i32::from(pair.2)));
                    }
                }
            }
        }
    }

    #[test]
    fn a_damaged_table_is_read_without_a_fault() {
        for apple in [false, true] {
            let list = pairs(&[(1, 2, 50), (1, 3, 60), (4, 0, 70)]);
            let good = table(apple, &[(1, 0, list), (1, 2, classes(26, 0))]);
            for at in 0..good.len() {
                for byte in [0, 1, 0x7f, 0xff] {
                    let mut table = good.clone();
                    table[at] = byte;
                    for end in [at, table.len()] {
                        let Ok(kern) = Kern::open(&table[..end]) else {
                            continue;
                        };
                        for subtable in kern.subtables().take(9) {
                            let firsts = subtable.firsts();
                            for (left, right) in [(0, 0), (1, 2), (4, 0), (0xffff, 0xffff)] {
                                subtable.kerning(&firsts, left, right);
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn reads_pairs_and_classes() {
        // A Microsoft table: a format 0 subtable kerning (3, 5) by -40 and
        // (3, 7) by 25, then a format 2 subtable.
        let mut pairs = Bytes::default();
        pairs.u16(2).u16(12).u16(1).u16(0);
        pairs.u16(3).u16(5).i16(-40).u16(3).u16(7).i16(25);
        let mut table = Bytes::default();
        table.u16(0).u16(2);
        table.u16(0).u16(6 + pairs.len() as u16).u8(0).u8(0x01);
        table.bytes(&pairs.0);
        // Format 2: left glyphs 10..11 at row offsets 0 and 4, right glyph
        // 20 at column 2, values from offset 30.
        let mut classes = Bytes::default();
        classes.u16(0).u16(0).u8(2).u8(0x01);
        classes.u16(4).u16(14).u16(22).u16(28);
        // Left class table at 14: first 10, two glyphs.
        classes.u16(10).u16(2).u16(28).u16(32);
        // Right class table at 22: first 20, one glyph.
        classes.u16(20).u16(1).u16(2);
        // The array at 28: rows [0, 7] and [0, -9].
        classes.i16(0).i16(7).i16(0).i16(-9);
        table.bytes(&classes.0);
        let kern = Kern::open(&table.0).unwrap();
        let subtables: Vec<Subtable> = kern.subtables().collect();
        assert_eq!(subtables.len(), 2);
        assert!(subtables[0].horizontal && !subtables[0].cross_stream);
        assert_eq!(subtables[0].kerning(&[], 3, 5), -40);
        assert_eq!(subtables[0].kerning(&[], 3, 7), 25);
        assert_eq!(subtables[0].kerning(&[], 3, 6), 0);
        assert_eq!(subtables[1].kerning(&[], 10, 20), 7);
        assert_eq!(subtables[1].kerning(&[], 11, 20), -9);
        assert_eq!(subtables[1].kerning(&[], 12, 20), 0);
        assert!(!kern.has_cross_stream());
    }
}
