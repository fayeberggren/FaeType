//! `EBLC` and `CBLC`: where each strike's glyph bitmaps lie in `EBDT` or
//! `CBDT`, through IndexSubtable formats 1–5 (OpenType 1.9, EBLC and CBLC
//! chapters), and the glyph metrics both pairs of tables share. `CBLC` is
//! `EBLC` with major version 3, which `ebdt` reads the same way; either
//! table is accepted at major version 2 or 3, as the CBLC chapter calls its
//! structures a downward-compatible extension of EBLC's.

use super::{Error, MAX_STRIKES, Reader, Result, TRUNCATED, u16_at, u32_at};

/// A BitmapSize record is 48 bytes; the header before them 8.
const SIZE_RECORD: usize = 48;
const HEADER: usize = 8;

/// `EBLC` or `CBLC`.
#[derive(Clone, Copy, Debug)]
pub struct Eblc<'a> {
    data: &'a [u8],
    strikes: usize,
}

/// A strike's BitmapSize record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Strike {
    /// The IndexSubtableList's offset from the table's start.
    list: usize,
    /// The IndexSubtableList's records.
    subtables: usize,
    pub ppem_x: u8,
    pub ppem_y: u8,
    /// Bits per pixel: 1, 2, 4, or 8 for monochrome and grey bitmaps, 32
    /// for `CBDT`'s colour ones.
    pub bit_depth: u8,
    /// Whether small glyph metrics hold vertical metrics: flags with
    /// VERTICAL_METRICS (0x02) and without HORIZONTAL_METRICS (0x01).
    pub vertical_small_metrics: bool,
}

/// A glyph's bearings and advance for one layout direction, in pixels:
/// from the origin to the bitmap's left and top edges, the top upward.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Bearing {
    pub x: i8,
    pub y: i8,
    pub advance: u8,
}

/// A glyph's metrics: its bitmap's size, and its bearings for each
/// direction the record defines.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Metrics {
    pub width: u8,
    pub height: u8,
    pub horizontal: Option<Bearing>,
    pub vertical: Option<Bearing>,
}

impl Metrics {
    /// A BigGlyphMetrics record: both directions. O(1).
    pub fn big(reader: &mut Reader) -> Result<Metrics> {
        let height = reader.u8()?;
        let width = reader.u8()?;
        let horizontal = Bearing {
            x: reader.i8()?,
            y: reader.i8()?,
            advance: reader.u8()?,
        };
        let vertical = Bearing {
            x: reader.i8()?,
            y: reader.i8()?,
            advance: reader.u8()?,
        };
        Ok(Metrics {
            width,
            height,
            horizontal: Some(horizontal),
            vertical: Some(vertical),
        })
    }

    /// A SmallGlyphMetrics record: the direction the strike's flags name.
    /// O(1).
    pub fn small(reader: &mut Reader, vertical: bool) -> Result<Metrics> {
        let height = reader.u8()?;
        let width = reader.u8()?;
        let bearing = Bearing {
            x: reader.i8()?,
            y: reader.i8()?,
            advance: reader.u8()?,
        };
        Ok(Metrics {
            width,
            height,
            horizontal: (!vertical).then_some(bearing),
            vertical: vertical.then_some(bearing),
        })
    }
}

/// Where a glyph's data lies in `EBDT` or `CBDT`, its image format, and
/// the metrics of index formats 2 and 5, which store them for all their
/// glyphs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Location {
    pub image_format: u16,
    pub offset: usize,
    pub length: usize,
    pub metrics: Option<Metrics>,
}

impl<'a> Eblc<'a> {
    /// The table in `data`, whose BitmapSize records must fit, and those
    /// past [`MAX_STRIKES`] are not read. O(1).
    pub fn parse(data: &'a [u8]) -> Result<Eblc<'a>> {
        if !matches!(u16_at(data, 0)?, 2 | 3) {
            return Err(Error::Unsupported("EBLC version"));
        }
        let strikes = u32_at(data, 4)? as usize;
        if strikes > (data.len() - HEADER) / SIZE_RECORD {
            return Err(Error::Malformed("EBLC strikes past the table"));
        }
        Ok(Eblc {
            data,
            strikes: strikes.min(MAX_STRIKES),
        })
    }

    pub fn strike_count(&self) -> usize {
        self.strikes
    }

    /// Strike `index`, whose IndexSubtableList must fit the table. O(1).
    pub fn strike(&self, index: usize) -> Result<Strike> {
        if index >= self.strikes {
            return Err(Error::Malformed("EBLC strike index"));
        }
        let at = HEADER + SIZE_RECORD * index;
        let list = u32_at(self.data, at)? as usize;
        let subtables = u32_at(self.data, at + 8)? as usize;
        let need = subtables.checked_mul(8).ok_or(TRUNCATED)?;
        if list
            .checked_add(need)
            .is_none_or(|end| end > self.data.len())
        {
            return Err(Error::Malformed("IndexSubtableList past the table"));
        }
        // Past the offset, size, count, colorRef, and two line metrics.
        let mut reader = Reader::at(self.data, at + 16 + 24 + 4)?;
        let ppem_x = reader.u8()?;
        let ppem_y = reader.u8()?;
        let bit_depth = reader.u8()?;
        let flags = reader.u8()?;
        Ok(Strike {
            list,
            subtables,
            ppem_x,
            ppem_y,
            bit_depth,
            vertical_small_metrics: flags & 0x03 == 0x02,
        })
    }

    /// Where `glyph`'s data lies in `strike`, `None` when the strike has
    /// none: no IndexSubtable covers it, or its data is empty. The
    /// IndexSubtableRecords are sorted by first glyph, as the chapter
    /// requires. O(log r + log n) for r records and n glyphs of an index
    /// format 4 or 5 subtable.
    pub fn locate(&self, strike: &Strike, glyph: u16) -> Result<Option<Location>> {
        let record = |index: usize| -> Result<(u16, u16, usize)> {
            let at = strike.list + 8 * index;
            Ok((
                u16_at(self.data, at)?,
                u16_at(self.data, at + 2)?,
                u32_at(self.data, at + 4)? as usize,
            ))
        };
        // The last record whose first glyph is at most `glyph`.
        let (mut low, mut high) = (0, strike.subtables);
        while low < high {
            let middle = low + (high - low) / 2;
            if record(middle)?.0 <= glyph {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        if low == 0 {
            return Ok(None);
        }
        let (first, last, offset) = record(low - 1)?;
        if glyph > last {
            return Ok(None);
        }
        let subtable = strike.list.checked_add(offset).ok_or(TRUNCATED)?;
        self.subtable(subtable, first, glyph)
    }

    /// The index of `glyph` among the `count` sorted glyph IDs at `at`,
    /// `stride` bytes apart, `None` when it is not there. O(log count).
    fn search(&self, at: usize, count: usize, stride: usize, glyph: u16) -> Result<Option<usize>> {
        let (mut low, mut high) = (0, count);
        while low < high {
            let middle = low + (high - low) / 2;
            match u16_at(self.data, at + stride * middle)?.cmp(&glyph) {
                std::cmp::Ordering::Less => low = middle + 1,
                std::cmp::Ordering::Greater => high = middle,
                std::cmp::Ordering::Equal => return Ok(Some(middle)),
            }
        }
        Ok(None)
    }

    /// `glyph`'s location in the IndexSubtable at `at`, whose range starts
    /// at `first`. Formats 4 and 5 list their glyphs sorted: format 5 says
    /// so, and format 4 stores its data in glyph ID order with each glyph's
    /// length the distance to the next pair's offset. O(1) for formats 1–3
    /// and O(log n) for formats 4 and 5, for n glyphs.
    fn subtable(&self, at: usize, first: u16, glyph: u16) -> Result<Option<Location>> {
        let mut reader = Reader::at(self.data, at)?;
        let index_format = reader.u16()?;
        let image_format = reader.u16()?;
        let base = reader.u32()? as usize;
        let index = usize::from(glyph - first);
        // Offsets from the image data's start, start and end.
        let (start, end, metrics) = match index_format {
            1 | 3 => {
                let read = |i: usize| -> Result<usize> {
                    if index_format == 1 {
                        Ok(u32_at(self.data, at + 8 + 4 * i)? as usize)
                    } else {
                        Ok(usize::from(u16_at(self.data, at + 8 + 2 * i)?))
                    }
                };
                (read(index)?, read(index + 1)?, None)
            }
            2 | 5 => {
                let size = reader.u32()? as usize;
                let metrics = Metrics::big(&mut reader)?;
                let index = if index_format == 2 {
                    index
                } else {
                    let count = reader.u32()? as usize;
                    if count > reader.remaining() / 2 {
                        return Err(TRUNCATED);
                    }
                    match self.search(reader.offset(), count, 2, glyph)? {
                        Some(index) => index,
                        None => return Ok(None),
                    }
                };
                let start = size.checked_mul(index).ok_or(TRUNCATED)?;
                (
                    start,
                    start.checked_add(size).ok_or(TRUNCATED)?,
                    Some(metrics),
                )
            }
            4 => {
                let count = reader.u32()? as usize;
                let pairs = reader.offset();
                if count >= reader.remaining() / 4 {
                    return Err(TRUNCATED);
                }
                let Some(found) = self.search(pairs, count, 4, glyph)? else {
                    return Ok(None);
                };
                let offset = |i: usize| -> Result<usize> {
                    Ok(usize::from(u16_at(self.data, pairs + 4 * i + 2)?))
                };
                (offset(found)?, offset(found + 1)?, None)
            }
            _ => return Err(Error::Unsupported("IndexSubtable format")),
        };
        if end < start {
            return Err(Error::Malformed("IndexSubtable offsets decrease"));
        }
        if end == start {
            return Ok(None);
        }
        Ok(Some(Location {
            image_format,
            offset: base.checked_add(start).ok_or(TRUNCATED)?,
            length: end - start,
            metrics,
        }))
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::tables::tests::Bytes;

    /// A BigGlyphMetrics record.
    pub fn big(out: &mut Bytes, width: u8, height: u8, x: i8, y: i8, advance: u8) {
        out.u8(height)
            .u8(width)
            .u8(x as u8)
            .u8(y as u8)
            .u8(advance)
            .u8(0)
            .u8(0)
            .u8(advance);
    }

    /// A strike to build: its ppem, bit depth, flags, and IndexSubtables,
    /// each a first glyph, a last glyph, and the subtable's bytes.
    pub type TestStrike = (u8, u8, u8, Vec<(u16, u16, Vec<u8>)>);

    /// An `EBLC` (`major` 2) or `CBLC` (3) with one strike per entry of
    /// `strikes`. O(bytes).
    pub fn eblc(major: u16, strikes: &[TestStrike]) -> Vec<u8> {
        let mut lists = Vec::new();
        let mut at = HEADER + SIZE_RECORD * strikes.len();
        let mut out = Bytes::default();
        out.u16(major).u16(0).u32(strikes.len() as u32);
        for (ppem, depth, flags, subtables) in strikes {
            let mut list = Bytes::default();
            let mut offset = 8 * subtables.len();
            for (first, last, data) in subtables {
                list.u16(*first).u16(*last).u32(offset as u32);
                offset += data.len();
            }
            for (_, _, data) in subtables {
                list.bytes(data);
            }
            out.u32(at as u32)
                .u32(list.len() as u32)
                .u32(subtables.len() as u32)
                .u32(0)
                .bytes(&[0; 24])
                .u16(subtables.first().map_or(0, |s| s.0))
                .u16(subtables.last().map_or(0, |s| s.1))
                .u8(*ppem)
                .u8(*ppem)
                .u8(*depth)
                .u8(*flags);
            at += list.len();
            lists.push(list.0);
        }
        for list in lists {
            out.bytes(&list);
        }
        out.0
    }

    /// An IndexSubHeader.
    pub fn header(index_format: u16, image_format: u16, base: u32) -> Bytes {
        let mut out = Bytes::default();
        out.u16(index_format).u16(image_format).u32(base);
        out
    }

    fn located(table: &[u8], glyph: u16) -> Result<Option<Location>> {
        let eblc = Eblc::parse(table)?;
        eblc.locate(&eblc.strike(0)?, glyph)
    }

    fn at(offset: usize, length: usize, metrics: Option<Metrics>) -> Option<Location> {
        Some(Location {
            image_format: 1,
            offset,
            length,
            metrics,
        })
    }

    #[test]
    fn locates_glyphs_through_every_index_format() {
        let mut format1 = header(1, 1, 100);
        format1.u32(0).u32(10).u32(10).u32(25);
        let mut format3 = header(3, 1, 200);
        format3.u16(0).u16(4).u16(9).u16(0);
        let mut format2 = header(2, 1, 300);
        format2.u32(6);
        big(&mut format2, 3, 2, 1, 2, 4);
        let mut format4 = header(4, 1, 400);
        format4.u32(2).u16(30).u16(0).u16(31).u16(5).u16(0).u16(12);
        let mut format5 = header(5, 1, 500);
        format5.u32(8);
        big(&mut format5, 4, 2, 0, 2, 5);
        format5.u32(3).u16(40).u16(42).u16(45).u16(0);
        let table = eblc(
            2,
            &[(
                12,
                1,
                1,
                vec![
                    (1, 3, format1.0),
                    (10, 12, format3.0),
                    (20, 22, format2.0),
                    (30, 31, format4.0),
                    (40, 45, format5.0),
                ],
            )],
        );
        let strike = Eblc::parse(&table).unwrap().strike(0).unwrap();
        assert_eq!(
            (strike.ppem_x, strike.ppem_y, strike.bit_depth),
            (12, 12, 1)
        );
        assert!(!strike.vertical_small_metrics);
        assert_eq!(located(&table, 0), Ok(None));
        assert_eq!(located(&table, 1), Ok(at(100, 10, None)));
        // An offset repeated: no data.
        assert_eq!(located(&table, 2), Ok(None));
        assert_eq!(located(&table, 3), Ok(at(110, 15, None)));
        assert_eq!(located(&table, 4), Ok(None));
        assert_eq!(located(&table, 10), Ok(at(200, 4, None)));
        assert_eq!(located(&table, 11), Ok(at(204, 5, None)));
        // Decreasing offsets.
        assert!(located(&table, 12).is_err());
        let two = Metrics {
            width: 3,
            height: 2,
            horizontal: Some(Bearing {
                x: 1,
                y: 2,
                advance: 4,
            }),
            vertical: Some(Bearing {
                x: 0,
                y: 0,
                advance: 4,
            }),
        };
        assert_eq!(located(&table, 22), Ok(at(312, 6, Some(two))));
        assert_eq!(located(&table, 30), Ok(at(400, 5, None)));
        assert_eq!(located(&table, 31), Ok(at(405, 7, None)));
        let five = Some(Metrics {
            width: 4,
            height: 2,
            horizontal: Some(Bearing {
                x: 0,
                y: 2,
                advance: 5,
            }),
            vertical: Some(Bearing {
                x: 0,
                y: 0,
                advance: 5,
            }),
        });
        assert_eq!(located(&table, 42), Ok(at(508, 8, five)));
        assert_eq!(located(&table, 45), Ok(at(516, 8, five)));
        assert_eq!(located(&table, 43), Ok(None));
        assert_eq!(located(&table, 46), Ok(None));
    }

    #[test]
    fn rejects_records_and_subtables_past_the_table() {
        let mut format1 = header(1, 1, u32::MAX);
        format1.u32(0).u32(4);
        let table = eblc(3, &[(20, 32, 2, vec![(5, 5, format1.0)])]);
        let strike = Eblc::parse(&table).unwrap().strike(0).unwrap();
        assert!(strike.vertical_small_metrics);
        // An image offset past `EBDT`, which its reader checks.
        assert_eq!(located(&table, 5), Ok(at(u32::MAX as usize, 4, None)));
        let mut short = table.clone();
        short.truncate(table.len() - 2);
        assert!(located(&short, 5).is_err());
        let mut many = table.clone();
        many[4..8].copy_from_slice(&1000u32.to_be_bytes());
        assert!(Eblc::parse(&many).is_err());
        let mut subtables = table.clone();
        subtables[HEADER + 8..HEADER + 12].copy_from_slice(&u32::MAX.to_be_bytes());
        assert!(Eblc::parse(&subtables).unwrap().strike(0).is_err());
        let mut version = table;
        version[1] = 4;
        assert_eq!(
            Eblc::parse(&version).err(),
            Some(Error::Unsupported("EBLC version"))
        );
        assert!(Eblc::parse(&[0, 2, 0]).is_err());
        let mut unknown = header(6, 1, 0);
        unknown.u32(0);
        let table = eblc(2, &[(9, 1, 1, vec![(1, 1, unknown.0)])]);
        assert_eq!(
            located(&table, 1),
            Err(Error::Unsupported("IndexSubtable format"))
        );
        let mut huge = header(4, 1, 0);
        huge.u32(u32::MAX);
        let table = eblc(2, &[(9, 1, 1, vec![(1, 1, huge.0)])]);
        assert_eq!(located(&table, 1), Err(TRUNCATED));
    }
}
