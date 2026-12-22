//! `kern`, in its Microsoft and Apple headers, with pair subtables of
//! formats 0 (sorted glyph pairs) and 2 (class arrays)
//! (`docs/design.md`, Tables). Other formats, and Apple's
//! variation subtables, are not read.

use super::{Error, Result, i16_at, u16_at, u32_at};

/// The most subtables of a table that is read (`HB_AAT_MAX_SUBTABLES`),
/// each of which passes over the whole run.
const MAX_SUBTABLES: u32 = 1024;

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
    pub format: u8,
    pub horizontal: bool,
    pub cross_stream: bool,
    pub variation: bool,
}

impl<'a> Kern<'a> {
    /// The table in `data`: version 0 with a 16-bit count, or Apple's
    /// version 1.0 with a 32-bit one, of at most `MAX_SUBTABLES`. O(1).
    pub fn parse(data: &'a [u8]) -> Result<Kern<'a>> {
        let (apple, count) = match u16_at(data, 0)? {
            0 => (false, u32::from(u16_at(data, 2)?)),
            1 if u16_at(data, 2)? == 0 => (true, u32_at(data, 4)?),
            _ => return Err(Error::Unsupported("kern version")),
        };
        if count > MAX_SUBTABLES {
            return Err(Error::Limit("kern subtables"));
        }
        Ok(Kern { data, apple, count })
    }

    /// The subtables in order, ending at the first that does not fit; the
    /// last of a Microsoft table runs to the table's end whatever its
    /// 16-bit length says, as HarfBuzz reads tables over 64 KiB. O(1) per
    /// subtable.
    pub fn subtables(&self) -> impl Iterator<Item = Subtable<'a>> + 'a {
        let data = self.data;
        let apple = self.apple;
        let count = self.count;
        let mut at = if apple { 8 } else { 4 };
        let mut index = 0;
        std::iter::from_fn(move || {
            if index >= count {
                return None;
            }
            index += 1;
            let last = index == count;
            let (length, format, coverage, header) = if apple {
                let length = u32_at(data, at).ok()? as usize;
                let coverage = *data.get(at + 4)?;
                let format = *data.get(at + 5)?;
                (length, format, coverage, 8)
            } else {
                let length = usize::from(u16_at(data, at + 2).ok()?);
                let format = *data.get(at + 4)?;
                let coverage = *data.get(at + 5)?;
                (length, format, coverage, 6)
            };
            let end = if last && !apple {
                data.len()
            } else if length < header {
                return None;
            } else {
                at.checked_add(length)?.min(data.len())
            };
            if at + header > end {
                return None;
            }
            let subtable = Subtable {
                data: &data[at..end],
                header,
                format,
                horizontal: if apple {
                    coverage & 0x80 == 0
                } else {
                    coverage & 0x01 != 0
                },
                cross_stream: coverage & if apple { 0x40 } else { 0x04 } != 0,
                variation: apple && coverage & 0x20 != 0,
            };
            at += length;
            Some(subtable)
        })
    }

    /// Whether a subtable kerns across the line. O(subtables).
    pub fn has_cross_stream(&self) -> bool {
        self.subtables().any(|s| s.cross_stream)
    }
}

impl Subtable<'_> {
    /// The kerning of the pair `left`, `right` in font units, 0 for none
    /// or an unread format. O(log pairs).
    pub fn kerning(&self, left: u16, right: u16) -> i32 {
        let value = match self.format {
            0 => self.pairs(left, right),
            2 => self.classes(left, right),
            _ => Ok(0),
        };
        value.unwrap_or(0)
    }

    /// Format 0: a binary search of the sorted pairs. O(log pairs).
    fn pairs(&self, left: u16, right: u16) -> Result<i32> {
        let body = &self.data[self.header..];
        let count = usize::from(u16_at(body, 0)?);
        let key = u32::from(left) << 16 | u32::from(right);
        let (mut low, mut high) = (0, count);
        while low < high {
            let middle = low + (high - low) / 2;
            let at = 8 + 6 * middle;
            let pair = u32_at(body, at)?;
            match pair.cmp(&key) {
                std::cmp::Ordering::Less => low = middle + 1,
                std::cmp::Ordering::Greater => high = middle,
                std::cmp::Ordering::Equal => return Ok(i32::from(i16_at(body, at + 4)?)),
            }
        }
        Ok(0)
    }

    /// Format 2: the class arrays' offsets summed into the value array.
    fn classes(&self, left: u16, right: u16) -> Result<i32> {
        let at = self.header;
        let left_table = usize::from(u16_at(self.data, at + 2)?);
        let right_table = usize::from(u16_at(self.data, at + 4)?);
        let array = usize::from(u16_at(self.data, at + 6)?);
        // A class table: first glyph, count, and each glyph's byte offset.
        let class = |table: usize, glyph: u16| -> Result<usize> {
            let first = u16_at(self.data, table)?;
            let count = u16_at(self.data, table + 2)?;
            match glyph.checked_sub(first) {
                Some(i) if i < count => Ok(usize::from(u16_at(
                    self.data,
                    table + 4 + 2 * usize::from(i),
                )?)),
                _ => Ok(0),
            }
        };
        // The value lies at the sum of the offsets from the subtable's
        // start, which must reach into the array.
        let offset = class(left_table, left)? + class(right_table, right)?;
        if offset < array {
            return Ok(0);
        }
        Ok(i32::from(i16_at(self.data, offset)?))
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::Bytes;
    use super::*;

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
        let kern = Kern::parse(&table.0).unwrap();
        let subtables: Vec<Subtable> = kern.subtables().collect();
        assert_eq!(subtables.len(), 2);
        assert!(subtables[0].horizontal && !subtables[0].cross_stream);
        assert_eq!(subtables[0].kerning(3, 5), -40);
        assert_eq!(subtables[0].kerning(3, 7), 25);
        assert_eq!(subtables[0].kerning(3, 6), 0);
        assert_eq!(subtables[1].kerning(10, 20), 7);
        assert_eq!(subtables[1].kerning(11, 20), -9);
        assert_eq!(subtables[1].kerning(12, 20), 0);
        assert!(!kern.has_cross_stream());
    }

    #[test]
    fn a_table_of_more_subtables_than_harfbuzz_reads_is_refused() {
        let microsoft = |count: u16| {
            let mut table = Bytes::default();
            table.u16(0).u16(count);
            Kern::parse(&table.0).err()
        };
        let apple = |count: u32| {
            let mut table = Bytes::default();
            table.u32(0x0001_0000).u32(count);
            Kern::parse(&table.0).err()
        };
        let limit = Some(Error::Limit("kern subtables"));
        assert_eq!((microsoft(1024), apple(1024)), (None, None));
        assert_eq!((microsoft(1025), apple(1025)), (limit, limit));
    }
}
