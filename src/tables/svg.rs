//! `SVG `: SVG documents describing colour glyphs (OpenType 1.9, SVG).
//!
//! The header gives the offset of the document list, whose records each
//! map an inclusive range of glyph IDs to a document's bytes, offsets from
//! the list's start; records are sorted by their first glyph and their
//! ranges do not overlap, which [`Svg::new`] checks, so a lookup is a
//! binary search. Several records may name one document. A document may be
//! gzip-compressed, which its first three bytes 1F 8B 08 mark.

use super::{Error, Reader, Result, slice};

/// The bytes of one record.
const RECORD: usize = 12;

#[derive(Clone, Copy, Debug)]
pub struct Svg<'a> {
    /// The document list, from its count.
    list: &'a [u8],
    count: u16,
}

/// A document's bytes and where they lie in the document list, which
/// identifies the document among records that share it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Document<'a> {
    pub data: &'a [u8],
    pub offset: u32,
}

impl<'a> Svg<'a> {
    /// The table; one whose list or records lie past its end, whose
    /// records are out of order or overlap, or whose documents lie past
    /// it or are empty is rejected. O(r) for r records.
    pub fn new(data: &'a [u8]) -> Result<Svg<'a>> {
        let mut reader = Reader::new(data);
        let _version = reader.u16()?;
        let list_at = reader.u32()? as usize;
        if list_at == 0 {
            return Err(Error::Malformed("SVG table without a document list"));
        }
        let list = super::from(data, list_at)?;
        let count = Reader::new(list).u16()?;
        slice(list, 2, RECORD * usize::from(count))?;
        let svg = Svg { list, count };
        let mut previous_end = None;
        for index in 0..count {
            let (start, end, offset, length) = svg.record(index)?;
            if start > end || previous_end.is_some_and(|p| start <= p) {
                return Err(Error::Malformed("SVG document records out of order"));
            }
            if length == 0 {
                return Err(Error::Malformed("empty SVG document"));
            }
            slice(list, offset as usize, length as usize)?;
            previous_end = Some(end);
        }
        Ok(svg)
    }

    /// Record `index`: its first and last glyph, its document's offset
    /// and length. O(1).
    fn record(&self, index: u16) -> Result<(u16, u16, u32, u32)> {
        let mut reader = Reader::at(self.list, 2 + RECORD * usize::from(index))?;
        Ok((reader.u16()?, reader.u16()?, reader.u32()?, reader.u32()?))
    }

    /// The document describing `glyph`, `None` when no record's range
    /// holds it. O(log r).
    pub fn document(&self, glyph: u16) -> Option<Document<'a>> {
        let (mut low, mut high) = (0, self.count);
        while low < high {
            let middle = low + (high - low) / 2;
            let (start, end, offset, length) = self.record(middle).ok()?;
            if glyph < start {
                high = middle;
            } else if glyph > end {
                low = middle + 1;
            } else {
                let data = slice(self.list, offset as usize, length as usize).ok()?;
                return Some(Document { data, offset });
            }
        }
        None
    }

    /// The distinct document offsets of the records, sorted. O(r log r).
    pub fn documents(&self) -> Vec<u32> {
        let mut offsets: Vec<u32> = (0..self.count)
            .filter_map(|index| self.record(index).ok().map(|(_, _, offset, _)| offset))
            .collect();
        offsets.sort_unstable();
        offsets.dedup();
        offsets
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::Bytes;
    use super::*;

    /// A table of two records sharing one document and a third with its
    /// own.
    fn table() -> Vec<u8> {
        let mut t = Bytes::default();
        t.u16(0).u32(10).u32(0);
        // The list: three records, then the documents.
        let first = 2 + 3 * RECORD as u32;
        t.u16(3);
        t.u16(2).u16(3).u32(first).u32(4);
        t.u16(5).u16(5).u32(first).u32(4);
        t.u16(7).u16(9).u32(first + 4).u32(2);
        let mut bytes = t.0;
        bytes.extend_from_slice(b"<a/>");
        bytes.extend_from_slice(b"<b");
        bytes
    }

    #[test]
    fn finds_each_glyph_document_by_its_range() {
        let data = table();
        let svg = Svg::new(&data).unwrap();
        let shared = svg.document(2).unwrap();
        assert_eq!(shared.data, b"<a/>");
        assert_eq!(svg.document(3), Some(shared));
        assert_eq!(svg.document(5), Some(shared));
        assert_eq!(svg.document(9).unwrap().data, b"<b");
        for glyph in [0, 1, 4, 6, 10, u16::MAX] {
            assert_eq!(svg.document(glyph), None);
        }
        assert_eq!(svg.documents().len(), 2);
    }

    #[test]
    fn rejects_records_out_of_order_or_past_the_table() {
        let mut data = table();
        // The second record starts before the first ends.
        data[10 + 2 + RECORD] = 0;
        data[10 + 2 + RECORD + 1] = 3;
        assert!(Svg::new(&data).is_err());
        let mut data = table();
        data.truncate(data.len() - 1);
        assert!(Svg::new(&data).is_err());
    }
}
