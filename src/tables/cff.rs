//! The structure of `CFF ` and `CFF2`: INDEXes, DICTs, the Top and Private
//! DICTs' outline fields, the Private DICT's alignment zones at an
//! instance for grid fitting, FDArray and FDSelect for CID-keyed and CFF2
//! fonts, the charset and Standard Encoding that `seac` composes through,
//! and CFF2's item variation store. The charstring interpreter is
//! `outline::cff`'s.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::sync::OnceLock;

use super::var::Store;
use super::{Error, Reader, Result, TRUNCATED, from, slice, u16_at, u32_at};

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
        reader.skip(table)?;
        let data_base = offsets + table - 1;
        let index = Index {
            count,
            size,
            offsets: u32::try_from(offsets).map_err(|_| TRUNCATED)?,
            data_base: u32::try_from(data_base).map_err(|_| TRUNCATED)?,
        };
        let end = data_base + index.offset(data, count)?;
        if end > data.len() {
            return Err(TRUNCATED);
        }
        Ok((index, end))
    }

    /// Two-byte offset table slice (`(count + 1) * 2` bytes), 1-based data
    /// base offset in `data`, and object count when `size == 2 && count > 0`
    /// and the table fits in `data`; empty slice and zeros otherwise. O(1).
    #[inline(always)]
    pub(crate) fn offsets_2<'a>(&self, data: &'a [u8]) -> (&'a [u8], usize, u32) {
        if self.size == 2 && self.count > 0 {
            let table_len = (self.count as usize + 1) * 2;
            let offsets = self.offsets as usize;
            let base = self.data_base as usize;
            if base <= data.len() {
                if let Some(pairs) = data.get(offsets..offsets + table_len) {
                    return (pairs, base, self.count);
                }
            }
        }
        (&[], 0, 0)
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

    /// Object `index`'s byte range `(start, end)` within `data`. Its two
    /// offsets are read in one bounds check, by their size. O(1).
    pub(crate) fn range(&self, data: &[u8], index: u32) -> Result<(usize, usize)> {
        if index >= self.count {
            return Err(Error::Malformed("INDEX object past its count"));
        }
        let size = usize::from(self.size);
        let at = self.offsets as usize + index as usize * size;
        let pair = slice(data, at, 2 * size)?;
        let (start, end) = match *pair {
            [a, b] => (usize::from(a), usize::from(b)),
            [a, b, c, d] => (
                usize::from(u16::from_be_bytes([a, b])),
                usize::from(u16::from_be_bytes([c, d])),
            ),
            [a, b, c, d, e, f] => (
                u32::from_be_bytes([0, a, b, c]) as usize,
                u32::from_be_bytes([0, d, e, f]) as usize,
            ),
            [a, b, c, d, e, f, g, h] => (
                u32::from_be_bytes([a, b, c, d]) as usize,
                u32::from_be_bytes([e, f, g, h]) as usize,
            ),
            _ => return Err(Error::Malformed("INDEX offset size")),
        };
        if start == 0 || end == 0 {
            return Err(Error::Malformed("INDEX offset 0"));
        }
        if end < start {
            return Err(Error::Malformed("INDEX offsets out of order"));
        }
        let base = self.data_base as usize;
        let abs_start = base.checked_add(start).ok_or(TRUNCATED)?;
        let abs_end = base.checked_add(end).ok_or(TRUNCATED)?;
        if abs_end > data.len() {
            return Err(TRUNCATED);
        }
        Ok((abs_start, abs_end))
    }

    /// Object `index`'s bytes. Its two offsets are read in one bounds
    /// check, by their size. O(1).
    pub fn get<'a>(&self, data: &'a [u8], index: u32) -> Result<&'a [u8]> {
        let (start, end) = self.range(data, index)?;
        Ok(&data[start..end])
    }
}

/// DICT operators, escaped ones as 1200 + the second byte.
pub mod op {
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
/// CFF2's `blend` in a Private DICT adds to each blended value its deltas,
/// each times its region's scalar; `blend` gives the item variation store
/// and its region scalars at the instance, by region, one past their end
/// being 0, and `None` where `blend` may not appear. O(d) for d bytes: a
/// blend reads its regions only beside a delta each.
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
            _ => return Err(Error::Malformed("DICT byte")),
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
    /// The local subroutines, at their offset in the table.
    pub subrs: Option<(Index, u32)>,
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

/// The glyph of each SID that Standard Encoding uses, 1 to 149, and 0 for
/// one no glyph has: [`Cff::standard_glyphs`], kept from the first `seac`
/// on. Any two are equal, as the table decides what they hold.
#[derive(Clone, Debug, Default)]
struct StandardGlyphs(OnceLock<Box<[u16; 150]>>);

impl PartialEq for StandardGlyphs {
    fn eq(&self, _: &StandardGlyphs) -> bool {
        true
    }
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
                let mut privates = HashMap::new();
                let mut unread = data.len();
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

    /// The glyph of Standard Encoding's code `code`, `None` when no glyph
    /// has it. O(g) for g glyphs the first time, O(1) from then on.
    pub fn standard_glyph(&self, data: &[u8], code: u8) -> Option<u16> {
        let glyphs = self.standard.0.get_or_init(|| self.standard_glyphs(data));
        let glyph = glyphs[usize::from(standard_sid(code))];
        (glyph != 0).then_some(glyph)
    }

    /// The first glyph of each of Standard Encoding's SIDs in the charset,
    /// whose glyphs count up to its end where it is truncated. O(g) for g
    /// glyphs.
    fn standard_glyphs(&self, data: &[u8]) -> Box<[u16; 150]> {
        let mut glyphs = Box::new([0; 150]);
        // `count` glyphs from `glyph` on have the SIDs from `first` on.
        let mut run = |first: u16, glyph: u32, count: u32| {
            for (sid, glyph) in (usize::from(first)..150).zip(glyph..glyph + count) {
                if sid != 0 && glyphs[sid] == 0 && glyph < self.charstrings.count {
                    glyphs[sid] = glyph as u16;
                }
            }
        };
        match self.charset {
            // ISOAdobe: glyph i has SID i.
            0 => run(1, 1, 149),
            1 | 2 => {}
            at => {
                let _ = self.charset_runs(data, at as usize, run);
            }
        }
        glyphs
    }

    /// Calls `run` with each run of the charset at `at`: its first SID, its
    /// first glyph, and its length. O(g) for g glyphs, without `run`'s cost.
    fn charset_runs(
        &self,
        data: &[u8],
        at: usize,
        mut run: impl FnMut(u16, u32, u32),
    ) -> Result<()> {
        let mut reader = Reader::at(data, at)?;
        let format = reader.u8()?;
        let mut glyph = 1;
        while glyph < self.charstrings.count {
            let first = reader.u16()?;
            let count = match format {
                0 => 1,
                1 => u32::from(reader.u8()?) + 1,
                2 => u32::from(reader.u16()?) + 1,
                _ => return Err(Error::Malformed("charset format")),
            };
            run(first, glyph, count);
            glyph += count;
        }
        Ok(())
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
        // 100 (one byte); 1.000 (two); −1.000; 0x12345 (five);
        // −2,25 (real); then operator 12 7.
        let data = [
            239, 250, 124, 254, 124, 29, 0, 1, 0x23, 0x45, 30, 0xe2, 0xa2, 0x5f, 12, 7,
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
    fn finds_standard_encodings_glyphs_through_charsets() {
        let cff = |charset| Cff {
            charstrings: Index {
                count: 10,
                size: 1,
                offsets: 0,
                data_base: 10,
            },
            charset,
            ..Cff::default()
        };
        let glyphs = |charset: u32, data: &[u8], codes: &[u8]| -> Vec<Option<u16>> {
            let cff = cff(charset);
            codes.iter().map(|&c| cff.standard_glyph(data, c)).collect()
        };
        // Codes 32 to 126 have SIDs 1 to 95, and 176 none. ISOAdobe has
        // glyph i of SID i, of 10 glyphs, and the Expert charsets none.
        assert_eq!(
            glyphs(0, &[], &[32, 40, 41, 176]),
            [Some(1), Some(9), None, None]
        );
        assert_eq!(glyphs(1, &[], &[32]), [None]);
        // Format 1 at offset 3: SIDs 40–42 for glyphs 1–3, then 41–46 for
        // glyphs 4–9; the first glyph of a SID counts.
        let data = [0, 0, 0, 1, 0, 40, 2, 0, 41, 5];
        assert_eq!(
            glyphs(3, &data, &[70, 71, 73, 74, 77, 78]),
            [None, Some(1), Some(3), Some(6), Some(9), None]
        );
        // Format 2: a run past the last glyph.
        let data = [0, 0, 0, 2, 0, 40, 1, 0];
        assert_eq!(glyphs(3, &data, &[71, 79, 80]), [Some(1), Some(9), None]);
        // Format 0, truncated: SIDs 0, 7, and 9 for glyphs 1 to 3.
        let data = [0, 0, 0, 0, 0, 0, 0, 7, 0, 9];
        assert_eq!(
            glyphs(3, &data, &[31, 38, 39, 40]),
            [None, Some(2), None, Some(3)]
        );
        // What a lookup keeps makes no table differ from itself.
        let looked_up = cff(0);
        looked_up.standard_glyph(&[], 32);
        assert_eq!(looked_up, cff(0));
    }
}
