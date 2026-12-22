//! `sbix`: bitmap strikes by ppem, each glyph's record an origin offset, a
//! graphic type, and its data (OpenType 1.9, sbix chapter). A `dupe`
//! record names the glyph whose record to use instead, and is followed
//! once: a `dupe` that leads to another `dupe` has no image.

use super::{Error, MAX_STRIKES, Reader, Result, TRUNCATED, Tag, u16_at, u32_at};

/// The `dupe` graphic type.
pub const DUPE: Tag = Tag::new(b"dupe");

/// An `sbix` table.
#[derive(Clone, Copy, Debug)]
pub struct Sbix<'a> {
    data: &'a [u8],
    flags: u16,
    strikes: usize,
    glyphs: u16,
}

/// A strike: its ppem and pixel density, and its glyph data offsets.
#[derive(Clone, Copy, Debug)]
pub struct Strike<'a> {
    /// The strike from its header to the table's end.
    data: &'a [u8],
    glyphs: u16,
    pub ppem: u16,
    pub ppi: u16,
}

/// A glyph's record in a strike.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Record<'a> {
    /// The position of the graphic's left and bottom edges from the glyph
    /// design space's origin, in the strike's pixels.
    pub origin: [i16; 2],
    pub kind: Tag,
    pub data: &'a [u8],
}

impl<'a> Sbix<'a> {
    /// The table in `data` for a face of `glyphs` glyphs, `maxp`'s count;
    /// its strike offsets must fit, and strikes past [`MAX_STRIKES`] are
    /// not read. O(1).
    pub fn parse(data: &'a [u8], glyphs: u16) -> Result<Sbix<'a>> {
        let mut reader = Reader::new(data);
        if reader.u16()? != 1 {
            return Err(Error::Unsupported("sbix version"));
        }
        let flags = reader.u16()?;
        let strikes = reader.u32()? as usize;
        if strikes > reader.remaining() / 4 {
            return Err(Error::Malformed("sbix strikes past the table"));
        }
        Ok(Sbix {
            data,
            flags,
            strikes: strikes.min(MAX_STRIKES),
            glyphs,
        })
    }

    /// Flags bit 1: draw the outline over each glyph's bitmap.
    pub fn draw_outlines(&self) -> bool {
        self.flags & 2 != 0
    }

    pub fn strike_count(&self) -> usize {
        self.strikes
    }

    /// Strike `index`, whose glyph data offsets must fit the table. O(1).
    pub fn strike(&self, index: usize) -> Result<Strike<'a>> {
        if index >= self.strikes {
            return Err(Error::Malformed("sbix strike index"));
        }
        let offset = u32_at(self.data, 8 + 4 * index)? as usize;
        let data = self.data.get(offset..).ok_or(TRUNCATED)?;
        if data.len() < 4 + 4 * (usize::from(self.glyphs) + 1) {
            return Err(Error::Malformed("sbix strike past the table"));
        }
        Ok(Strike {
            data,
            glyphs: self.glyphs,
            ppem: u16_at(data, 0)?,
            ppi: u16_at(data, 2)?,
        })
    }
}

impl<'a> Strike<'a> {
    /// `glyph`'s own record, `None` when the strike has no data for it.
    /// O(1).
    pub fn record(&self, glyph: u16) -> Result<Option<Record<'a>>> {
        if glyph >= self.glyphs {
            return Err(Error::Malformed("glyph past maxp's count"));
        }
        let at = 4 + 4 * usize::from(glyph);
        let start = u32_at(self.data, at)? as usize;
        let end = u32_at(self.data, at + 4)? as usize;
        if end < start {
            return Err(Error::Malformed("sbix offsets decrease"));
        }
        if end == start {
            return Ok(None);
        }
        let mut reader = Reader::at(self.data, start)?;
        let origin = [reader.i16()?, reader.i16()?];
        let kind = reader.tag()?;
        let length = (end - start).checked_sub(8).ok_or(TRUNCATED)?;
        Ok(Some(Record {
            origin,
            kind,
            data: reader.bytes(length)?,
        }))
    }

    /// The record whose image `glyph` draws with: its own, or for a
    /// `dupe` the named glyph's, which must not be a `dupe` itself.
    /// `None` when the strike has no data for `glyph`. O(1).
    pub fn image(&self, glyph: u16) -> Result<Option<Record<'a>>> {
        let Some(record) = self.record(glyph)? else {
            return Ok(None);
        };
        if record.kind != DUPE {
            return Ok(Some(record));
        }
        let target = u16_at(record.data, 0)?;
        match self.record(target)? {
            Some(record) if record.kind == DUPE => Err(Error::Malformed("sbix dupe of a dupe")),
            Some(record) => Ok(Some(record)),
            None => Err(Error::Malformed("sbix dupe of an empty glyph")),
        }
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::tables::tests::Bytes;

    /// A glyph's record to build: an origin, a graphic type, and data.
    pub type TestRecord = Option<([i16; 2], [u8; 4], Vec<u8>)>;

    /// An `sbix` table with `flags` for `glyphs` glyphs, one strike per
    /// entry of `strikes`: its ppem and each glyph's record. O(bytes).
    pub fn sbix(flags: u16, glyphs: usize, strikes: &[(u16, Vec<TestRecord>)]) -> Vec<u8> {
        let mut out = Bytes::default();
        out.u16(1).u16(flags).u32(strikes.len() as u32);
        let mut at = 8 + 4 * strikes.len();
        let mut bodies = Vec::new();
        for (ppem, records) in strikes {
            assert_eq!(records.len(), glyphs);
            let mut strike = Bytes::default();
            strike.u16(*ppem).u16(72);
            let mut offset = 4 + 4 * (glyphs + 1);
            let mut data = Bytes::default();
            for record in records {
                strike.u32(offset as u32);
                if let Some((origin, kind, bytes)) = record {
                    data.i16(origin[0]).i16(origin[1]).tag(kind).bytes(bytes);
                    offset += 8 + bytes.len();
                }
            }
            strike.u32(offset as u32).bytes(&data.0);
            out.u32(at as u32);
            at += strike.len();
            bodies.push(strike.0);
        }
        for body in bodies {
            out.bytes(&body);
        }
        out.0
    }

    #[test]
    fn reads_strikes_records_and_dupes_once() {
        let png = Some(([3, -4], *b"png ", vec![1, 2, 3]));
        let table = sbix(
            3,
            5,
            &[
                (20, vec![None, png.clone(), None, None, None]),
                (
                    40,
                    vec![
                        None,
                        png,
                        Some(([0, 0], *b"dupe", vec![0, 1])),
                        Some(([0, 0], *b"dupe", vec![0, 2])),
                        Some(([0, 0], *b"dupe", vec![0, 0])),
                    ],
                ),
            ],
        );
        let sbix = Sbix::parse(&table, 5).unwrap();
        assert!(sbix.draw_outlines());
        assert_eq!(sbix.strike_count(), 2);
        let small = sbix.strike(0).unwrap();
        assert_eq!((small.ppem, small.ppi), (20, 72));
        assert_eq!(small.image(0), Ok(None));
        let record = Record {
            origin: [3, -4],
            kind: Tag::new(b"png "),
            data: &[1, 2, 3],
        };
        assert_eq!(small.image(1), Ok(Some(record)));
        let large = sbix.strike(1).unwrap();
        assert_eq!(large.image(2), Ok(Some(record)));
        assert_eq!(large.image(3), Err(Error::Malformed("sbix dupe of a dupe")));
        assert_eq!(
            large.image(4),
            Err(Error::Malformed("sbix dupe of an empty glyph"))
        );
        assert!(large.image(5).is_err());
        assert!(sbix.strike(2).is_err());
        // The table needs every strike's offsets.
        assert!(Sbix::parse(&table, 500).unwrap().strike(0).is_err());
    }

    #[test]
    fn rejects_malformed_records() {
        let table = sbix(1, 2, &[(9, vec![Some(([0, 0], *b"png ", vec![7])), None])]);
        assert!(!Sbix::parse(&table, 2).unwrap().draw_outlines());
        // A record shorter than its header.
        let mut short = table.clone();
        let first = 8 + 4 + 4;
        let end = u32_at(&short, first + 4).unwrap();
        short[first + 4..first + 8].copy_from_slice(&(end - 6).to_be_bytes());
        short[first + 8..first + 12].copy_from_slice(&(end - 6).to_be_bytes());
        let strike = Sbix::parse(&short, 2).unwrap().strike(0).unwrap();
        assert_eq!(strike.record(0), Err(TRUNCATED));
        // Decreasing offsets.
        let mut decreasing = table.clone();
        decreasing[first + 8..first + 12].copy_from_slice(&0u32.to_be_bytes());
        let strike = Sbix::parse(&decreasing, 2).unwrap().strike(0).unwrap();
        assert!(strike.record(1).is_err());
        // Data past the table.
        let mut past = table.clone();
        past[first + 8..first + 12].copy_from_slice(&1000u32.to_be_bytes());
        let strike = Sbix::parse(&past, 2).unwrap().strike(0).unwrap();
        assert_eq!(strike.record(1), Err(TRUNCATED));
        let mut many = table.clone();
        many[4..8].copy_from_slice(&u32::MAX.to_be_bytes());
        assert!(Sbix::parse(&many, 2).is_err());
        let mut version = table;
        version[1] = 2;
        assert_eq!(
            Sbix::parse(&version, 2).err(),
            Some(Error::Unsupported("sbix version"))
        );
    }
}
