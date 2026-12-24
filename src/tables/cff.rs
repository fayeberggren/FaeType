//! The structure of `CFF ` and `CFF2`: INDEXes, DICTs, the Top and Private
//! DICTs' outline fields, the Private DICT's alignment zones at an
//! instance for grid fitting, FDArray and FDSelect for CID-keyed and CFF2
//! fonts, CFF2's item variation store, and, by submodule, what gives a
//! CFF's glyphs their names, CIDs and codes. The charstring interpreter is
//! `outline::cff`'s.

mod naming;

use std::collections::HashMap;
use std::collections::hash_map::Entry;

pub use naming::Cids;
use naming::StandardGlyphs;
pub(crate) use naming::{STANDARD_STRINGS, Top};

use super::var::Store;
use super::{Error, Reader, Result, TRUNCATED, from, padded, slice, u16_at, u32_at};

/// An INDEX: `count` objects whose offsets, `size` bytes each, start at
/// `offsets`, and whose 1-based object data starts at `data_base + 1`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Index {
    pub count: u32,
    size: u8,
    offsets: u32,
    data_base: u32,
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
        let last = &reader.bytes(table)?[table - usize::from(size)..];
        let length = last
            .iter()
            .fold(0usize, |value, &byte| value << 8 | usize::from(byte));
        if length == 0 {
            return Err(Error::Malformed("INDEX offset 0"));
        }
        let data_base = offsets + table - 1;
        let index = Index {
            count,
            size,
            offsets: u32::try_from(offsets).map_err(|_| TRUNCATED)?,
            data_base: u32::try_from(data_base).map_err(|_| TRUNCATED)?,
        };
        let end = data_base + length;
        if end > data.len() {
            return Err(TRUNCATED);
        }
        Ok((index, end))
    }

    /// Object `index`'s byte range `(start, end)` within `data`. O(1).
    #[inline(always)]
    pub(crate) fn range(&self, data: &[u8], index: u32) -> Result<(usize, usize)> {
        if index >= self.count {
            return Err(Error::Malformed("INDEX object past its count"));
        }
        // Its offset and the next one, whatever their size, lie within eight
        // bytes, the rest of which are offsets or objects.
        let size = usize::from(self.size);
        let at = self.offsets as usize + index as usize * size;
        let pair = match data.get(at..).and_then(|data| data.first_chunk()) {
            Some(&pair) => pair,
            None => padded(data, at),
        };
        let (pair, unused) = (u64::from_be_bytes(pair), 64 - 8 * size as u32);
        let (start, end) = (pair >> unused, pair << (8 * size as u32) >> unused);
        if start == 0 || end < start {
            return Err(Error::Malformed("INDEX offsets"));
        }
        let base = u64::from(self.data_base);
        if base + end > data.len() as u64 {
            return Err(TRUNCATED);
        }
        Ok(((base + start) as usize, (base + end) as usize))
    }

    /// Object `index`'s bytes. O(1).
    pub fn get<'a>(&self, data: &'a [u8], index: u32) -> Result<&'a [u8]> {
        let (start, end) = self.range(data, index)?;
        Ok(&data[start..end])
    }
}

/// DICT operators, escaped ones as 1200 + the second byte.
pub mod op {
    pub const FONT_BBOX: u16 = 5;
    pub const BLUE_VALUES: u16 = 6;
    pub const OTHER_BLUES: u16 = 7;
    pub const BLUE_SCALE: u16 = 1209;
    pub const BLUE_SHIFT: u16 = 1210;
    pub const BLUE_FUZZ: u16 = 1211;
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
    pub const FONT_MATRIX: u16 = 1207;
    pub const ROS: u16 = 1230;
    pub const CID_COUNT: u16 = 1234;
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
/// CFF2's `blend` in a Private DICT adds to each blended value its deltas,
/// each times its region's scalar; `blend` gives the item variation store
/// and its region scalars at the instance, by region, one past their end
/// being 0, and `None` where `blend` may not appear. The bytes TN 5176
/// reserves are passed over. O(d) for d bytes: a blend reads its regions only
/// beside a delta each.
pub fn dict(
    data: &[u8],
    blend: Option<(Store, &[f32])>,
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
                    let (store, scalars) = blend.ok_or(Error::Malformed("DICT blend"))?;
                    let regions = store
                        .data_regions(vsindex)
                        .map_err(|_| Error::Malformed("DICT blend"))?;
                    let k = regions.len() / 2;
                    let n = operands.pop().unwrap_or(0.0).max(0.0) as usize;
                    let total = n.checked_mul(k + 1).ok_or(TRUNCATED)?;
                    if total > operands.len() {
                        return Err(Error::Malformed("DICT blend operands"));
                    }
                    let base = operands.len() - total;
                    let (values, deltas) = operands[base..].split_at_mut(n);
                    for (value, deltas) in values.iter_mut().zip(deltas.chunks_exact(k.max(1))) {
                        let scalars = regions.chunks_exact(2).map(|region| {
                            let region = u16::from_be_bytes([region[0], region[1]]);
                            scalars.get(usize::from(region)).copied().unwrap_or(0.0)
                        });
                        *value += deltas
                            .iter()
                            .zip(scalars)
                            .map(|(delta, scalar)| delta * f64::from(scalar))
                            .sum::<f64>();
                    }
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
            31 | 255 => continue,
        };
        if operands.len() == DICT_STACK {
            return Err(Error::Limit("DICT operands"));
        }
        operands.push(value);
    }
    Ok(())
}

/// The fields of a Private DICT outlines read.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Private {
    /// The local subroutines, none without an INDEX of them.
    pub subrs: Index,
    pub default_width: f32,
    pub nominal_width: f32,
    /// CFF2's default item variation data.
    pub vsindex: u16,
    /// The DICT's offset and size in the table, which
    /// [`Cff::hint_values`] reads again at an instance.
    pub dict: Option<(u32, u32)>,
}

/// The most values of `BlueValues` and of `OtherBlues` kept: 7 and 5
/// pairs (Adobe Type 1 Font Format, sections 5.3 and 5.4, to which TN
/// 5176's Private DICT refers).
pub const MAX_BLUE_VALUES: usize = 14;
pub const MAX_OTHER_BLUES: usize = 10;

/// The alignment-zone fields of a Private DICT (TN 5176, table 23) at an
/// instance, as stored: the delta-encoded arrays decoded into absolute
/// values, at most [`MAX_BLUE_VALUES`] and [`MAX_OTHER_BLUES`] of them,
/// and the numbers when present. Grid fitting validates them.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HintValues {
    pub blue_values: Vec<f32>,
    pub other_blues: Vec<f32>,
    pub blue_scale: Option<f32>,
    pub blue_shift: Option<f32>,
    pub blue_fuzz: Option<f32>,
}

/// The absolute values of the delta array `operands`, at most `limit`.
/// O(limit).
fn deltas(operands: &[f64], limit: usize) -> Vec<f32> {
    let mut value = 0.0;
    operands
        .iter()
        .take(limit)
        .map(|delta| {
            value += delta;
            value as f32
        })
        .collect()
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
    standard: StandardGlyphs,
}

/// The most Private DICTs a font may have, which FDSelect's byte indices
/// limit in CFF; CFF2's 16-bit ones are capped here too.
const MAX_FONTS: u32 = 256;

impl Cff {
    /// The table's structure, with every INDEX and DICT it names checked.
    /// Fonts may share a Private DICT, which is read once; one whose
    /// different Private DICTs hold more bytes than the table, and so
    /// overlap, is rejected. O(d + f) for the d ≤ 3 × n bytes of its DICTs in
    /// a table of n bytes, and f fonts.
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
            let (top, _strings, at) = first_font(data)?;
            (top, at)
        };
        let (global, _) = Index::parse(data, after_top, cff2)?;
        cff.global_subrs = global;
        let mut private = None;
        let mut fd_array = None;
        let mut charstring_type = 2.0;
        dict(top, None, |op, operands| {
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
        let store = cff
            .variation_store(data)
            .and_then(|store| Store::new(store).ok());
        // At the default location each region's scalar is 0.
        let blend = store.filter(|_| cff2).map(|store| (store, &[][..]));
        let parse_private = |size: usize, at: usize| -> Result<Private> {
            let dict_data = slice(data, at, size)?;
            let range = |value: usize| u32::try_from(value).map_err(|_| TRUNCATED);
            let mut private = Private {
                dict: Some((range(at)?, range(size)?)),
                ..Private::default()
            };
            dict(dict_data, blend, |op, operands| {
                let first = operands.first().copied().unwrap_or(0.0);
                match op {
                    op::SUBRS => {
                        let subrs_at = at + offset(first)?;
                        private.subrs = Index::parse(data, subrs_at, cff2)?.0;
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
                let mut privates = HashMap::new();
                let mut unread = data.len();
                cff.fonts.reserve_exact(fonts.count as usize);
                for index in 0..fonts.count {
                    let mut font_private = Private::default();
                    let mut found = None;
                    dict(fonts.get(data, index)?, None, |op, operands| {
                        if op == op::PRIVATE && operands.len() >= 2 {
                            found = Some((offset(operands[0])?, offset(operands[1])?));
                        }
                        Ok(())
                    })?;
                    if let Some((size, at)) = found {
                        font_private = match privates.entry((size, at)) {
                            Entry::Occupied(private) => *private.get(),
                            Entry::Vacant(private) => {
                                unread = unread
                                    .checked_sub(size)
                                    .ok_or(Error::Limit("Private DICT bytes"))?;
                                *private.insert(parse_private(size, at)?)
                            }
                        };
                    }
                    cff.fonts.push(font_private);
                }
            }
            if let Some((at, _)) = cff.fd_select {
                let format = slice(data, at as usize, 1)?[0];
                cff.fd_select = Some((at, format));
            }
        } else if let Some((size, at)) = private {
            cff.fonts = vec![parse_private(size, at)?];
        }
        if cff.fonts.is_empty() {
            cff.fonts = vec![Private::default()];
        }
        Ok(cff)
    }

    /// The font of `glyph`: FDSelect's choice, the last font where that is
    /// past it, or the only one. A glyph outside FDSelect's ranges is in the
    /// nearest. O(log r) for r ranges.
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
                if count == 0 {
                    return Err(Error::Malformed("FDSelect without ranges"));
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
        Ok((font as usize).min(self.fonts.len() - 1))
    }

    /// The alignment-zone fields of font `font`'s Private DICT, with CFF2's
    /// blends evaluated at the region scalars `scalars` of the table's item
    /// variation store, indexed by region; empty for a font without a
    /// Private DICT. O(d) for its d bytes.
    pub fn hint_values(&self, data: &[u8], font: usize, scalars: &[f32]) -> Result<HintValues> {
        let private = self
            .fonts
            .get(font)
            .ok_or(Error::Malformed("font past FDArray"))?;
        let mut values = HintValues::default();
        let Some((at, size)) = private.dict else {
            return Ok(values);
        };
        let store = self
            .variation_store(data)
            .and_then(|store| Store::new(store).ok());
        let blend = store.filter(|_| self.cff2).map(|store| (store, scalars));
        dict(
            slice(data, at as usize, size as usize)?,
            blend,
            |op, operands| {
                let first = operands.first().map(|&value| value as f32);
                match op {
                    op::BLUE_VALUES => values.blue_values = deltas(operands, MAX_BLUE_VALUES),
                    op::OTHER_BLUES => values.other_blues = deltas(operands, MAX_OTHER_BLUES),
                    op::BLUE_SCALE => values.blue_scale = first,
                    op::BLUE_SHIFT => values.blue_shift = first,
                    op::BLUE_FUZZ => values.blue_fuzz = first,
                    _ => {}
                }
                Ok(())
            },
        )?;
        Ok(values)
    }

    /// The bytes of `glyph`'s charstring. O(1).
    pub fn charstring<'a>(&self, data: &'a [u8], glyph: u16) -> Result<&'a [u8]> {
        self.charstrings.get(data, u32::from(glyph))
    }

    /// The byte range `(start, end)` of `glyph`'s charstring in `data`. O(1).
    pub(crate) fn charstring_range(&self, data: &[u8], glyph: u16) -> Result<(usize, usize)> {
        self.charstrings.range(data, u32::from(glyph))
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

/// The Top DICT of the first font in the `CFF ` table `data`, the strings of
/// the table, and where its global subroutines follow them (TN 5176, section
/// 2). O(1).
fn first_font(data: &[u8]) -> Result<(&[u8], Index, usize)> {
    let header = usize::from(Reader::at(data, 2)?.u8()?);
    let (_names, at) = Index::parse(data, header, false)?;
    let (tops, at) = Index::parse(data, at, false)?;
    let (strings, at) = Index::parse(data, at, false)?;
    Ok((tops.get(data, 0)?, strings, at))
}

#[cfg(test)]
pub mod tests {
    use super::super::tests::Bytes;
    use super::super::var::tests::store;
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

    /// What a `CFF ` table is written from.
    #[derive(Clone, Default)]
    pub struct Parts {
        pub charstrings: Vec<Vec<u8>>,
        /// The strings from SID 391 on.
        pub strings: Vec<Vec<u8>>,
        /// The Top DICT's entries but for the offsets of what follows, each
        /// of which has none while it is empty.
        pub top: Vec<u8>,
        pub charset: Vec<u8>,
        pub encoding: Vec<u8>,
        pub fd_select: Vec<u8>,
        /// Each Font DICT's entries and those of its Private DICT, one of
        /// them for the Top DICT itself in a name-keyed font.
        pub fonts: Vec<(Vec<u8>, Vec<u8>)>,
        pub cid: bool,
    }

    impl Parts {
        /// The table. O(n).
        pub fn write(&self) -> Vec<u8> {
            let charstrings = index(&self.charstrings);
            let write = |base: usize| {
                let (mut top, mut data) = (self.top.clone(), charstrings.clone());
                top.extend([int(base as i32), vec![17]].concat());
                for (part, op) in [
                    (&self.charset, &[15][..]),
                    (&self.encoding, &[16]),
                    (&self.fd_select, &[12, 37]),
                ] {
                    if !part.is_empty() {
                        top.extend([&int((base + data.len()) as i32), op].concat());
                        data.extend(part);
                    }
                }
                let mut fonts = Vec::new();
                for (font, private) in &self.fonts {
                    let place = [int(private.len() as i32), int((base + data.len()) as i32)];
                    fonts.push([&font[..], &place.concat(), &[18]].concat());
                    data.extend(private);
                }
                if self.cid {
                    top.extend([int((base + data.len()) as i32), vec![12, 36]].concat());
                    data.extend(index(&fonts));
                } else {
                    top.extend(fonts.concat());
                }
                let head = [
                    vec![1, 0, 4, 1],
                    index(&[b"T".to_vec()]),
                    index(&[top]),
                    index(&self.strings),
                    index(&[]),
                ];
                (head.concat(), data)
            };
            // Offsets take five bytes each, whatever they are.
            let (head, data) = write(write(0).0.len());
            [head, data].concat()
        }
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
    fn finds_objects_by_offsets_of_every_size() {
        for size in 1..=4usize {
            let index = |offsets: [u32; 4]| {
                let mut data = vec![0, 3, size as u8];
                for offset in offsets {
                    data.extend(&offset.to_be_bytes()[4 - size..]);
                }
                data.extend([7, 8, 9]);
                (Index::parse(&data, 0, false).map(|(index, _)| index), data)
            };
            let (parsed, data) = index([1, 3, 3, 4]);
            let objects = [0, 1, 2].map(|i| parsed.unwrap().get(&data, i));
            assert_eq!(objects, [Ok(&[7, 8][..]), Ok(&[]), Ok(&[9])], "{size}");
            // Offsets of 0, out of order, and past the data.
            for (offsets, object) in [([0, 3, 3, 4], 0), ([1, 3, 2, 4], 1), ([1, 5, 5, 4], 0)] {
                let (parsed, data) = index(offsets);
                assert!(parsed.unwrap().get(&data, object).is_err(), "{size}");
            }
            assert!(index([1, 3, 3, 0]).0.is_err());
            assert!(index([1, 3, 3, 5]).0.is_err());
        }
    }

    #[test]
    fn decodes_dict_operands() {
        // 100 (one byte), between reserved bytes; 1.000 (two); −1.000;
        // 0x12345 (five); −2,25 (real); then operator 12 7.
        let data = [
            31, 239, 255, 250, 124, 254, 124, 29, 0, 1, 0x23, 0x45, 30, 0xe2, 0xa2, 0x5f, 12, 7,
        ];
        let mut seen = Vec::new();
        dict(&data, None, |op, operands| {
            seen.push((op, operands.to_vec()));
            Ok(())
        })
        .unwrap();
        assert_eq!(seen, [(1207, vec![100.0, 1000.0, -1000.0, 74565.0, -2.25])]);
        // CFF2's blend keeps the defaults: 2 values, 1 region.
        let store = store(1, &[vec![(0, 16384, 16384)]], &[], false);
        let store = Store::new(&store).unwrap();
        let blend = [139, 140, 150, 160, 141, 23, 6];
        let blended = |scalars: &[f32]| {
            let mut seen = Vec::new();
            dict(&blend, Some((store, scalars)), |op, operands| {
                seen.push((op, operands.to_vec()));
                Ok(())
            })
            .unwrap();
            seen
        };
        assert_eq!(blended(&[]), [(6, vec![0.0, 1.0])]);
        // At an instance, each value adds its delta times the scalar.
        assert_eq!(blended(&[0.5]), [(6, vec![5.5, 11.5])]);
    }

    /// A CFF2 whose `fonts` name their Private DICTs by offset into and
    /// length of `private`, with the item variation store `variation`.
    /// O(n).
    fn cff2_fonts(fonts: &[(usize, usize)], private: &[u8], variation: &[u8]) -> Vec<u8> {
        let index2 = |objects: &[Vec<u8>]| {
            [&(objects.len() as u32).to_be_bytes(), &index(objects)[2..]].concat()
        };
        let charstrings = index2(&[vec![]]);
        let at_store = 5 + 19 + 4 + charstrings.len();
        let at_private = at_store + 2 + variation.len();
        let fonts: Vec<Vec<u8>> = fonts
            .iter()
            .map(|&(at, size)| [int(size as i32), int((at_private + at) as i32), vec![18]].concat())
            .collect();
        let top = [
            [int(5 + 19 + 4), vec![17]].concat(),
            [int((at_private + private.len()) as i32), vec![12, 36]].concat(),
            [int(at_store as i32), vec![24]].concat(),
        ]
        .concat();
        [
            &[2, 0, 5, 0, 19],
            &top[..],
            &[0; 4],
            &charstrings,
            &(variation.len() as u16).to_be_bytes(),
            variation,
            private,
            &index2(&fonts),
        ]
        .concat()
    }

    #[test]
    fn reads_each_private_dict_once_and_no_more_bytes_than_the_table_has() {
        let variation = store(1, &[vec![(0, 16384, 16384)]], &[], false);
        // A DICT of 9.999 entries `0 vsindex` and then nominalWidthX 7,
        // which 256 fonts share.
        let private = [[139, 22].repeat(9_999), vec![146, 21]].concat();
        let table = cff2_fonts(&[(0, 20_000); 256], &private, &variation);
        assert!(20_000 * 256 > table.len());
        let cff = Cff::parse(&table, true).unwrap();
        assert_eq!(cff.fonts.len(), 256);
        assert!(cff.fonts.iter().all(|font| font.nominal_width == 7.0));
        // Two that overlap, together as long as the table, and longer.
        let overlapping = |size: usize| {
            let fonts = [(0, 20_000), (20_000 - size, size)];
            Cff::parse(&cff2_fonts(&fonts, &private, &variation), true).map(|_| ())
        };
        let length = cff2_fonts(&[(0, 0); 2], &private, &variation).len();
        let room = (length - 20_000) / 2 * 2;
        assert_eq!(overlapping(room), Ok(()));
        assert_eq!(
            overlapping(room + 2),
            Err(Error::Limit("Private DICT bytes"))
        );
    }

    #[test]
    fn reads_regions_only_beside_their_deltas_in_a_dict() {
        // 65.535 regions: 200.000 blends of no values pass over them, and
        // one of a value fails without its deltas.
        let variation = store(1, &vec![vec![(0, 16384, 16384)]; 65_535], &[], false);
        let store = Store::new(&variation).unwrap();
        let read = |data: &[u8]| dict(data, Some((store, &[])), |_, _| Ok(()));
        assert_eq!(read(&[139, 23].repeat(200_000)), Ok(()));
        assert_eq!(
            read(&[139, 140, 23]),
            Err(Error::Malformed("DICT blend operands"))
        );
        // Item variation data the store does not have fails either way.
        assert_eq!(
            read(&[140, 22, 139, 23]),
            Err(Error::Malformed("DICT blend"))
        );
    }

    #[test]
    fn reads_the_private_dict_alignment_zones() {
        use crate::outline::cff::tests::cff1_private;
        // BlueValues −15 0 500 510 as deltas, 8 OtherBlues values of which
        // the 10-value limit keeps all, BlueScale 0,5, BlueShift 3, and
        // BlueFuzz 0.
        let mut fields = [int(-15), int(15), int(500), int(10), vec![6]].concat();
        fields.extend([(1..=8).flat_map(int).collect(), vec![7]].concat());
        fields.extend([vec![30, 0x0a, 0x5f], vec![12, 9]].concat());
        fields.extend([int(3), vec![12, 10], int(0), vec![12, 11]].concat());
        let table = cff1_private(&[vec![14]], &[], &[], &fields);
        let cff = Cff::parse(&table, false).unwrap();
        let values = cff.hint_values(&table, 0, &[]).unwrap();
        assert_eq!(values.blue_values, [-15.0, 0.0, 500.0, 510.0]);
        assert_eq!(
            values.other_blues,
            [1.0, 3.0, 6.0, 10.0, 15.0, 21.0, 28.0, 36.0]
        );
        assert_eq!(
            (values.blue_scale, values.blue_shift, values.blue_fuzz),
            (Some(0.5), Some(3.0), Some(0.0))
        );
        // More than 7 pairs keeps the first 14 values.
        let fields = [(0..20).flat_map(int).collect(), vec![6]].concat();
        let table = cff1_private(&[vec![14]], &[], &[], &fields);
        let cff = Cff::parse(&table, false).unwrap();
        let values = cff.hint_values(&table, 0, &[]).unwrap();
        assert_eq!(values.blue_values.len(), MAX_BLUE_VALUES);
        assert_eq!(values.blue_scale, None);
    }

    #[test]
    fn selects_fonts_through_fd_select_ranges() {
        // Format 3: glyphs 1–4 in font 1, 5–9 in font 0, sentinel 10.
        let mut data = Bytes::default();
        data.u8(3).u16(2).u16(1).u8(1).u16(5).u8(0).u16(10);
        let cff = Cff {
            fonts: vec![Private::default(); 2],
            fd_select: Some((0, 3)),
            ..Cff::default()
        };
        assert_eq!(cff.font(&data.0, 0), Ok(1));
        assert_eq!(cff.font(&data.0, 4), Ok(1));
        assert_eq!(cff.font(&data.0, 9), Ok(0));
        assert_eq!(cff.font(&data.0, 10), Ok(0));
        // Format 0: a font per glyph.
        let cff = Cff {
            fonts: vec![Private::default(); 2],
            fd_select: Some((0, 0)),
            ..Cff::default()
        };
        assert_eq!(cff.font(&[0, 1, 0, 3], 0), Ok(1));
        assert_eq!(cff.font(&[0, 1, 0, 3], 1), Ok(0));
        assert_eq!(cff.font(&[0, 1, 0, 3], 2), Ok(1));
    }
}
