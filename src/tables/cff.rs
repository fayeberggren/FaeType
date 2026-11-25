//! The structure of `CFF ` and `CFF2`: INDEXes, DICTs, the Top and Private
//! DICTs' outline fields, FDArray and FDSelect for CID-keyed and CFF2
//! fonts, the charset and Standard Encoding that `seac` composes through,
//! and CFF2's item variation store. The charstring interpreter is
//! `outline::cff`'s.

use super::{Error, Reader, Result, TRUNCATED, from, slice, u16_at, u32_at};

/// An INDEX: `count` objects whose offsets, `size` bytes each, start at
/// `offsets`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Index {
    pub count: u32,
    size: u8,
    offsets: u32,
}

impl Index {
    /// The INDEX at `at` of `data`, with a 32-bit count in CFF2, and where
    /// it ends; one whose last offset passes the data is rejected. O(1).
    pub fn parse(data: &[u8], at: usize, cff2: bool) -> Result<(Index, usize)> {
        let mut reader = Reader::at(data, at)?;
        let count = if cff2 {
            reader.u32()?
        } else {
            u32::from(reader.u16()?)
        };
        if count == 0 {
            return Ok((Index::default(), reader.offset()));
        }
        let size = reader.u8()?;
        if !(1..=4).contains(&size) {
            return Err(Error::Malformed("INDEX offset size"));
        }
        let offsets = reader.offset();
        let table = (count as usize + 1)
            .checked_mul(usize::from(size))
            .ok_or(TRUNCATED)?;
        reader.skip(table)?;
        let index = Index {
            count,
            size,
            offsets: offsets as u32,
        };
        let end = index.data_start() - 1 + index.offset(data, count)?;
        if end > data.len() {
            return Err(TRUNCATED);
        }
        Ok((index, end))
    }

    /// Where the objects start, the base their 1-based offsets count from.
    fn data_start(&self) -> usize {
        self.offsets as usize + (self.count as usize + 1) * usize::from(self.size)
    }

    fn offset(&self, data: &[u8], index: u32) -> Result<usize> {
        let at = self.offsets as usize + index as usize * usize::from(self.size);
        let bytes = slice(data, at, usize::from(self.size))?;
        let value = bytes
            .iter()
            .fold(0usize, |value, &byte| value << 8 | usize::from(byte));
        if value == 0 {
            return Err(Error::Malformed("INDEX offset 0"));
        }
        Ok(value)
    }

    /// Object `index`'s bytes. O(1).
    pub fn get<'a>(&self, data: &'a [u8], index: u32) -> Result<&'a [u8]> {
        if index >= self.count {
            return Err(Error::Malformed("INDEX object past its count"));
        }
        let start = self.offset(data, index)?;
        let end = self.offset(data, index + 1)?;
        if end < start {
            return Err(Error::Malformed("INDEX offsets out of order"));
        }
        slice(data, self.data_start() - 1 + start, end - start)
    }
}

/// DICT operators, escaped ones as 1200 + the second byte.
pub mod op {
    pub const CHARSET: u16 = 15;
    pub const ENCODING: u16 = 16;
    pub const CHAR_STRINGS: u16 = 17;
    pub const PRIVATE: u16 = 18;
    pub const SUBRS: u16 = 19;
    pub const DEFAULT_WIDTH_X: u16 = 20;
    pub const NOMINAL_WIDTH_X: u16 = 21;
    pub const VSINDEX: u16 = 22;
    pub const BLEND: u16 = 23;
    pub const VSTORE: u16 = 24;
    pub const CHARSTRING_TYPE: u16 = 1206;
    pub const ROS: u16 = 1230;
    pub const FD_ARRAY: u16 = 1236;
    pub const FD_SELECT: u16 = 1237;
}

/// The most operands a DICT entry takes: CFF2's operand stack.
const DICT_STACK: usize = 513;

/// A DICT real number from its nibbles at `reader`. O(n) for n nibbles.
fn real(reader: &mut Reader) -> Result<f64> {
    let mut text = String::new();
    loop {
        let byte = reader.u8()?;
        for nibble in [byte >> 4, byte & 0xf] {
            match nibble {
                0..=9 => text.push(char::from(b'0' + nibble)),
                0xa => text.push('.'),
                0xb => text.push('E'),
                0xc => text.push_str("E-"),
                0xe => text.push('-'),
                0xf => return Ok(text.parse().unwrap_or(0.0)),
                _ => return Err(Error::Malformed("DICT real nibble")),
            }
            if text.len() > 64 {
                return Err(Error::Malformed("DICT real too long"));
            }
        }
    }
}

/// Calls `each` with every operator of the DICT `data` and its operands.
/// CFF2's `blend` in a Private DICT keeps each blended value's default and
/// drops its deltas, since outlines read no blended Private field;
/// `regions` gives the regions of an item variation data, `None` where
/// `blend` may not appear. O(n) for n bytes.
pub fn dict(
    data: &[u8],
    regions: &dyn Fn(u16) -> Option<usize>,
    mut each: impl FnMut(u16, &[f64]) -> Result<()>,
) -> Result<()> {
    let mut reader = Reader::new(data);
    let mut operands: Vec<f64> = Vec::new();
    let mut vsindex = 0;
    while reader.remaining() > 0 {
        let b0 = reader.u8()?;
        let value = match b0 {
            28 => f64::from(reader.i16()?),
            29 => f64::from(reader.i32()?),
            30 => real(&mut reader)?,
            32..=246 => f64::from(i32::from(b0) - 139),
            247..=250 => f64::from((i32::from(b0) - 247) * 256 + i32::from(reader.u8()?) + 108),
            251..=254 => f64::from(-(i32::from(b0) - 251) * 256 - i32::from(reader.u8()?) - 108),
            0..=27 => {
                let op = if b0 == 12 {
                    1200 + u16::from(reader.u8()?)
                } else {
                    u16::from(b0)
                };
                if op == op::BLEND {
                    // n values, each with a delta per region, then n.
                    let k = regions(vsindex).ok_or(Error::Malformed("DICT blend"))?;
                    let n = operands.pop().unwrap_or(0.0).max(0.0) as usize;
                    let total = n.checked_mul(k + 1).ok_or(TRUNCATED)?;
                    if total > operands.len() {
                        return Err(Error::Malformed("DICT blend operands"));
                    }
                    let base = operands.len() - total;
                    operands.truncate(base + n);
                    continue;
                }
                if op == op::VSINDEX {
                    vsindex = operands.first().copied().unwrap_or(0.0).clamp(0.0, 65535.0) as u16;
                }
                each(op, &operands)?;
                operands.clear();
                continue;
            }
            _ => return Err(Error::Malformed("DICT byte")),
        };
        if operands.len() == DICT_STACK {
            return Err(Error::Limit("DICT operands"));
        }
        operands.push(value);
    }
    Ok(())
}

/// A DICT where `blend` may not appear.
fn no_blend(_: u16) -> Option<usize> {
    None
}

/// The fields of a Private DICT outlines read.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Private {
    /// The local subroutines, at their offset in the table.
    pub subrs: Option<(Index, u32)>,
    pub default_width: f32,
    pub nominal_width: f32,
    /// CFF2's default item variation data.
    pub vsindex: u16,
}

/// The parsed structure of a `CFF ` or `CFF2` table.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Cff {
    pub cff2: bool,
    pub charstrings: Index,
    pub global_subrs: Index,
    /// The Private DICT of each font: one for a name-keyed CFF, one per
    /// FDArray entry otherwise.
    pub fonts: Vec<Private>,
    /// FDSelect's offset and format, for a CID-keyed CFF or a CFF2 with
    /// several fonts.
    pub fd_select: Option<(u32, u8)>,
    /// The charset's offset, 0 to 2 for the predefined ones.
    pub charset: u32,
    pub cid: bool,
    /// CFF2's item variation store, at its offset in the table.
    pub store: Option<u32>,
}

/// The most Private DICTs a font may have, which FDSelect's byte indices
/// limit in CFF; CFF2's 16-bit ones are capped here too.
const MAX_FONTS: u32 = 256;

impl Cff {
    /// The table's structure, with every INDEX and DICT it names checked.
    /// O(d + f) for d DICT bytes and f fonts.
    pub fn parse(data: &[u8], cff2: bool) -> Result<Cff> {
        let mut reader = Reader::new(data);
        let major = reader.u8()?;
        let _minor = reader.u8()?;
        let header = usize::from(reader.u8()?);
        if major != if cff2 { 2 } else { 1 } {
            return Err(Error::Unsupported("CFF version"));
        }
        let mut cff = Cff {
            cff2,
            ..Cff::default()
        };
        let (top, after_top) = if cff2 {
            let length = usize::from(u16_at(data, 3)?);
            (slice(data, header, length)?, header + length)
        } else {
            let (_names, at) = Index::parse(data, header, false)?;
            let (tops, at) = Index::parse(data, at, false)?;
            let (_strings, at) = Index::parse(data, at, false)?;
            (tops.get(data, 0)?, at)
        };
        let (global, _) = Index::parse(data, after_top, cff2)?;
        cff.global_subrs = global;
        let mut private = None;
        let mut fd_array = None;
        let mut charstring_type = 2.0;
        dict(top, &no_blend, |op, operands| {
            let first = operands.first().copied().unwrap_or(0.0);
            match op {
                op::CHAR_STRINGS => cff.charstrings = Index::parse(data, offset(first)?, cff2)?.0,
                op::PRIVATE if operands.len() >= 2 => {
                    private = Some((offset(operands[0])?, offset(operands[1])?));
                }
                op::CHARSET => cff.charset = offset(first)? as u32,
                op::ROS => cff.cid = true,
                op::FD_ARRAY => fd_array = Some(offset(first)?),
                op::FD_SELECT => cff.fd_select = Some((offset(first)? as u32, 0)),
                op::VSTORE => {
                    let at = u32::try_from(offset(first)? + 2)
                        .map_err(|_| Error::Malformed("DICT offset"))?;
                    cff.store = Some(at);
                }
                op::CHARSTRING_TYPE => charstring_type = first,
                _ => {}
            }
            Ok(())
        })?;
        if charstring_type != 2.0 {
            return Err(Error::Unsupported("charstring type"));
        }
        if cff.charstrings.count == 0 {
            return Err(Error::Malformed("CFF without charstrings"));
        }
        let store = cff.store.and_then(|at| from(data, at as usize).ok());
        let store = store.and_then(|store| super::var::Store::new(store).ok());
        let regions =
            |vsindex: u16| -> Option<usize> { Some(store?.data_regions(vsindex).ok()?.len() / 2) };
        let regions: &dyn Fn(u16) -> Option<usize> = if cff2 { &regions } else { &no_blend };
        let parse_private = |size: usize, at: usize| -> Result<Private> {
            let dict_data = slice(data, at, size)?;
            let mut private = Private::default();
            dict(dict_data, regions, |op, operands| {
                let first = operands.first().copied().unwrap_or(0.0);
                match op {
                    op::SUBRS => {
                        let subrs_at = at + offset(first)?;
                        private.subrs =
                            Some((Index::parse(data, subrs_at, cff2)?.0, subrs_at as u32));
                    }
                    op::DEFAULT_WIDTH_X => private.default_width = first as f32,
                    op::NOMINAL_WIDTH_X => private.nominal_width = first as f32,
                    op::VSINDEX => private.vsindex = first.clamp(0.0, 65535.0) as u16,
                    _ => {}
                }
                Ok(())
            })?;
            Ok(private)
        };
        if cff.cid || cff2 {
            if let Some(at) = fd_array {
                let (fonts, _) = Index::parse(data, at, cff2)?;
                if fonts.count > MAX_FONTS {
                    return Err(Error::Limit("FDArray fonts"));
                }
                for index in 0..fonts.count {
                    let mut font_private = Private::default();
                    let mut found = None;
                    dict(fonts.get(data, index)?, &no_blend, |op, operands| {
                        if op == op::PRIVATE && operands.len() >= 2 {
                            found = Some((offset(operands[0])?, offset(operands[1])?));
                        }
                        Ok(())
                    })?;
                    if let Some((size, at)) = found {
                        font_private = parse_private(size, at)?;
                    }
                    cff.fonts.push(font_private);
                }
            }
            if let Some((at, _)) = cff.fd_select {
                let format = slice(data, at as usize, 1)?[0];
                cff.fd_select = Some((at, format));
            }
        } else if let Some((size, at)) = private {
            cff.fonts.push(parse_private(size, at)?);
        }
        if cff.fonts.is_empty() {
            cff.fonts.push(Private::default());
        }
        Ok(cff)
    }

    /// The font of `glyph`: FDSelect's choice, or the only one. O(log r)
    /// for r ranges.
    pub fn font(&self, data: &[u8], glyph: u16) -> Result<usize> {
        let Some((at, format)) = self.fd_select else {
            return Ok(0);
        };
        let at = at as usize + 1;
        let glyph = u32::from(glyph);
        let font = match format {
            0 => u32::from(slice(data, at + glyph as usize, 1)?[0]),
            3 | 4 => {
                let wide = format == 4;
                let (count, ranges, size) = if wide {
                    (u32_at(data, at)? as usize, at + 4, 6)
                } else {
                    (usize::from(u16_at(data, at)?), at + 2, 3)
                };
                let first_at = |index: usize| -> Result<u32> {
                    if wide {
                        u32_at(data, ranges + size * index)
                    } else {
                        u16_at(data, ranges + size * index).map(u32::from)
                    }
                };
                if count == 0 || glyph < first_at(0)? || glyph >= first_at(count)? {
                    return Err(Error::Malformed("FDSelect does not cover the glyph"));
                }
                // The last range starting at or before the glyph.
                let (mut low, mut high) = (0, count);
                while high - low > 1 {
                    let middle = (low + high) / 2;
                    if first_at(middle)? <= glyph {
                        low = middle;
                    } else {
                        high = middle;
                    }
                }
                let fd_at = ranges + size * low + if wide { 4 } else { 2 };
                if wide {
                    u32::from(u16_at(data, fd_at)?)
                } else {
                    u32::from(slice(data, fd_at, 1)?[0])
                }
            }
            _ => return Err(Error::Malformed("FDSelect format")),
        };
        if font as usize >= self.fonts.len() {
            return Err(Error::Malformed("FDSelect font past FDArray"));
        }
        Ok(font as usize)
    }

    /// The glyph whose charset SID is `sid`, `None` when none has it.
    /// O(g) for g glyphs.
    pub fn glyph_of_sid(&self, data: &[u8], sid: u16) -> Option<u16> {
        let glyphs = self.charstrings.count;
        if sid == 0 {
            return Some(0);
        }
        match self.charset {
            // ISOAdobe: glyph i has SID i.
            0 => (u32::from(sid) < glyphs && sid <= 228).then_some(sid),
            1 | 2 => None,
            at => {
                let at = at as usize;
                let format = *data.get(at)?;
                let mut reader = Reader::at(data, at + 1).ok()?;
                let mut glyph = 1u32;
                while glyph < glyphs {
                    match format {
                        0 => {
                            if reader.u16().ok()? == sid {
                                return Some(glyph as u16);
                            }
                            glyph += 1;
                        }
                        1 | 2 => {
                            let first = reader.u16().ok()?;
                            let left = if format == 1 {
                                u16::from(reader.u8().ok()?)
                            } else {
                                reader.u16().ok()?
                            };
                            if (first..=first.saturating_add(left)).contains(&sid) {
                                return Some((glyph + u32::from(sid - first)) as u16);
                            }
                            glyph += u32::from(left) + 1;
                        }
                        _ => return None,
                    }
                }
                None
            }
        }
    }

    /// The bytes of `glyph`'s charstring. O(1).
    pub fn charstring<'a>(&self, data: &'a [u8], glyph: u16) -> Result<&'a [u8]> {
        self.charstrings.get(data, u32::from(glyph))
    }

    /// CFF2's item variation store. O(1).
    pub fn variation_store<'a>(&self, data: &'a [u8]) -> Option<&'a [u8]> {
        from(data, self.store? as usize).ok()
    }
}

/// A DICT operand as an offset, which must be whole and not negative.
fn offset(value: f64) -> Result<usize> {
    if value < 0.0 || value.fract() != 0.0 || value > f64::from(u32::MAX) {
        return Err(Error::Malformed("DICT offset"));
    }
    Ok(value as usize)
}

/// The SID of Standard Encoding's code `code`, 0 for `.notdef`. O(1).
pub fn standard_sid(code: u8) -> u16 {
    match code {
        32..=126 => u16::from(code) - 31,
        161..=175 => u16::from(code) - 65,
        177..=180 => u16::from(code) - 66,
        182..=189 => u16::from(code) - 67,
        191 => 123,
        193..=200 => u16::from(code) - 69,
        202 | 203 => u16::from(code) - 70,
        205..=208 => u16::from(code) - 71,
        225 => 138,
        227 => 139,
        232..=235 => u16::from(code) - 92,
        241 => 144,
        245 => 145,
        248..=251 => u16::from(code) - 102,
        _ => 0,
    }
}

#[cfg(test)]
pub mod tests {
    use super::super::tests::Bytes;
    use super::*;

    /// A CFF INDEX of `objects` with offsets as small as they fit. O(n).
    pub fn index(objects: &[Vec<u8>]) -> Vec<u8> {
        let mut out = Bytes::default();
        out.u16(objects.len() as u16);
        if objects.is_empty() {
            return out.0;
        }
        let total: usize = objects.iter().map(Vec::len).sum();
        let size = match total + 1 {
            0..256 => 1,
            256..65536 => 2,
            _ => 3,
        };
        out.u8(size);
        let mut offset = 1;
        for object in objects.iter().map(Some).chain([None]) {
            out.bytes(&(offset as u32).to_be_bytes()[4 - usize::from(size)..]);
            offset += object.map_or(0, Vec::len);
        }
        for object in objects {
            out.bytes(object);
        }
        out.0
    }

    /// A DICT integer operand in its 5-byte form.
    pub fn int(value: i32) -> Vec<u8> {
        let mut out = vec![29];
        out.extend(value.to_be_bytes());
        out
    }

    #[test]
    fn reads_index_objects_and_rejects_bad_offsets() {
        let data = index(&[vec![1, 2], vec![], vec![3]]);
        let (parsed, end) = Index::parse(&data, 0, false).unwrap();
        assert_eq!(end, data.len());
        assert_eq!(parsed.get(&data, 0), Ok(&[1u8, 2][..]));
        assert_eq!(parsed.get(&data, 1), Ok(&[][..]));
        assert_eq!(parsed.get(&data, 2), Ok(&[3u8][..]));
        assert!(parsed.get(&data, 3).is_err());
        assert!(Index::parse(&data[..data.len() - 1], 0, false).is_err());
        let mut bad = data.clone();
        bad[3] = 0;
        assert!(
            Index::parse(&bad, 0, false)
                .unwrap()
                .0
                .get(&bad, 0)
                .is_err()
        );
        assert_eq!(Index::parse(&[0, 0], 0, false).unwrap().0.count, 0);
    }

    #[test]
    fn decodes_dict_operands() {
        // 100 (one byte), 1000 (two), −1000, 0x12345 (five), −2.25 (real),
        // then operator 12 7.
        let data = [
            239, 250, 124, 254, 124, 29, 0, 1, 0x23, 0x45, 30, 0xe2, 0xa2, 0x5f, 12, 7,
        ];
        let mut seen = Vec::new();
        dict(&data, &no_blend, |op, operands| {
            seen.push((op, operands.to_vec()));
            Ok(())
        })
        .unwrap();
        assert_eq!(seen, [(1207, vec![100.0, 1000.0, -1000.0, 74565.0, -2.25])]);
        // CFF2's blend keeps the defaults: 2 values, 1 region.
        let blend = [139, 140, 150, 160, 141, 23, 6];
        let mut seen = Vec::new();
        dict(&blend, &|_| Some(1), |op, operands| {
            seen.push((op, operands.to_vec()));
            Ok(())
        })
        .unwrap();
        assert_eq!(seen, [(6, vec![0.0, 1.0])]);
    }

    #[test]
    fn maps_standard_encoding_codes_to_sids() {
        assert_eq!(standard_sid(b'A'), 34);
        assert_eq!(standard_sid(b'~'), 95);
        assert_eq!(standard_sid(161), 96);
        assert_eq!(standard_sid(175), 110);
        assert_eq!(standard_sid(176), 0);
        assert_eq!(standard_sid(180), 114);
        assert_eq!(standard_sid(189), 122);
        assert_eq!(standard_sid(200), 131);
        assert_eq!(standard_sid(203), 133);
        assert_eq!(standard_sid(208), 137);
        assert_eq!(standard_sid(235), 143);
        assert_eq!(standard_sid(251), 149);
        assert_eq!(standard_sid(252), 0);
    }

    #[test]
    fn selects_fonts_through_fd_select_ranges() {
        // Format 3: glyphs 0–4 in font 1, 5–9 in font 0, sentinel 10.
        let mut data = Bytes::default();
        data.u8(3).u16(2).u16(0).u8(1).u16(5).u8(0).u16(10);
        let cff = Cff {
            fonts: vec![Private::default(); 2],
            fd_select: Some((0, 3)),
            ..Cff::default()
        };
        assert_eq!(cff.font(&data.0, 0), Ok(1));
        assert_eq!(cff.font(&data.0, 4), Ok(1));
        assert_eq!(cff.font(&data.0, 9), Ok(0));
        assert!(cff.font(&data.0, 10).is_err());
        // Format 0: a font per glyph.
        let cff = Cff {
            fonts: vec![Private::default(); 2],
            fd_select: Some((0, 0)),
            ..Cff::default()
        };
        assert_eq!(cff.font(&[0, 1, 0, 3], 0), Ok(1));
        assert_eq!(cff.font(&[0, 1, 0, 3], 1), Ok(0));
        assert!(cff.font(&[0, 1, 0, 3], 2).is_err());
    }

    #[test]
    fn finds_glyphs_by_sid_through_charsets() {
        let cff = |charset| Cff {
            charstrings: Index {
                count: 10,
                size: 1,
                offsets: 0,
            },
            charset,
            ..Cff::default()
        };
        assert_eq!(cff(0).glyph_of_sid(&[], 5), Some(5));
        assert_eq!(cff(0).glyph_of_sid(&[], 10), None);
        // Format 1 at offset 3: SIDs 100–102 for glyphs 1–3, then 200–205.
        let data = [0, 0, 0, 1, 0, 100, 2, 0, 200, 5];
        assert_eq!(cff(3).glyph_of_sid(&data, 102), Some(3));
        assert_eq!(cff(3).glyph_of_sid(&data, 201), Some(5));
        assert_eq!(cff(3).glyph_of_sid(&data, 103), None);
        // Format 0 at offset 3: SIDs 7 and 9 for glyphs 1 and 2.
        let data = [0, 0, 0, 0, 0, 7, 0, 9];
        assert_eq!(cff(3).glyph_of_sid(&data, 9), Some(2));
        assert_eq!(cff(3).glyph_of_sid(&data, 8), None);
    }
}
