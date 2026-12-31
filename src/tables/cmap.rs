//! `cmap`: characters to glyphs, through formats 0, 2, 4, 6, 10, 12, and 13,
//! and variation sequences through format 14.
//!
//! The subtable is chosen once per face in HarfBuzz's order: 3/0 Symbol,
//! which Wingdings-style faces use, then 3/10, 0/6, 0/4, 3/1, 0/3, 0/2, 0/1,
//! 0/0, 1/0 Mac OS Roman, and any other 1/*. Of several of these last, the
//! first in the table serves, which is FæType's own choice. A Symbol subtable
//! maps a code point directly and otherwise, for U+0000–U+00FF, through
//! U+F000 plus the code point; or, in a face `OS/2` gives a Windows 3.1 font
//! page, through the private-use code a Simplified or Traditional Arabic one
//! keeps the character at, and with another page not at all. A 1/0 subtable
//! is looked up through the character's Mac OS Roman byte, or its Mac OS
//! Turkish one when the subtable's language field says Turkish, as OpenType's
//! `cmap` chapter has it where HarfBuzz ignores the field, and any other 1/*
//! for ASCII only. A subtable whose counts do not fit it is passed over.

mod arabic;

use super::name::{TURKISH, from_mac_roman, from_mac_turkish, to_mac_roman, to_mac_turkish};
use super::{Error, Reader, Result, TRUNCATED, partition_point, slice, u16_at, u32_at};

/// How a character reaches the chosen subtable's codes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoding {
    Unicode,
    Symbol,
    SimplifiedArabic,
    TraditionalArabic,
    MacRoman,
    MacTurkish,
    MacAscii,
}

/// The subtables chosen for a face: offsets from the table's start.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Choice {
    /// The mapping subtable, its format, and its encoding.
    pub subtable: Option<(u32, u16, Encoding)>,
    /// The format 14 subtable.
    pub variations: Option<u32>,
}

/// What format 14 says of a base character and a variation selector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    /// The sequence is not listed.
    NotFound,
    /// The sequence takes the base character's default glyph.
    Default,
    Glyph(u16),
}

/// The characters an Arabic font page keeps at private-use codes, sorted,
/// each with its code; none for another encoding.
fn private_codes(how: Encoding) -> &'static [(u16, u16)] {
    match how {
        Encoding::SimplifiedArabic => &arabic::SIMPLIFIED,
        Encoding::TraditionalArabic => &arabic::TRADITIONAL,
        _ => &[],
    }
}

/// The preference of a platform and encoding, lower first, and how characters
/// reach its codes in a face of `OS/2`'s `font_page`; `None` for ones FæType
/// does not map through. O(1).
fn rank(platform: u16, encoding: u16, font_page: u16) -> Option<(u8, Encoding)> {
    Some(match (platform, encoding) {
        (3, 0) => {
            let how = match font_page {
                0 => Encoding::Symbol,
                0xb200 => Encoding::SimplifiedArabic,
                0xb300 => Encoding::TraditionalArabic,
                _ => Encoding::Unicode,
            };
            (0, how)
        }
        (3, 10) => (1, Encoding::Unicode),
        (0, 6) => (2, Encoding::Unicode),
        (0, 4) => (3, Encoding::Unicode),
        (3, 1) => (4, Encoding::Unicode),
        (0, 0..=3) => (8 - encoding as u8, Encoding::Unicode),
        (1, 0) => (9, Encoding::MacRoman),
        (1, _) => (10, Encoding::MacAscii),
        _ => return None,
    })
}

/// Checks that the subtable at `offset` is of a format this module reads
/// and that its counts fit the table; returns its format. O(1).
fn check(data: &[u8], offset: usize) -> Result<u16> {
    let format = u16_at(data, offset)?;
    let (header, record, count) = match format {
        0 => (6, 1, 256),
        // The key of each byte, and the first subheader.
        2 => (518, 8, 1),
        4 => (16, 8, u32::from(u16_at(data, offset + 6)? / 2)),
        6 => (10, 2, u16_at(data, offset + 8)?.into()),
        10 => (20, 2, u32_at(data, offset + 16)?),
        12 | 13 => (16, 12, u32_at(data, offset + 12)?),
        14 => (10, 11, u32_at(data, offset + 6)?),
        _ => return Err(Error::Unsupported("cmap format")),
    };
    let records = (count as usize).saturating_mul(record);
    slice(data, offset, records.saturating_add(header))?;
    Ok(format)
}

/// The language field of the subtable at `offset`, which [`check`] found
/// of `format`. O(1).
fn language(data: &[u8], offset: usize, format: u16) -> Result<u32> {
    match format {
        0 | 2 | 4 | 6 => u16_at(data, offset + 4).map(u32::from),
        _ => u32_at(data, offset + 8),
    }
}

/// Chooses the subtables of a face of `OS/2`'s `font_page`
/// ([`Os2::font_page`](super::metrics::Os2::font_page)). O(r) for r
/// encoding records.
pub fn choose(data: &[u8], font_page: u16) -> Result<Choice> {
    let mut reader = Reader::new(data);
    let _version = reader.u16()?;
    let count = reader.u16()?;
    let mut choice = Choice::default();
    let mut best = u8::MAX;
    for _ in 0..count {
        let platform = reader.u16()?;
        let encoding = reader.u16()?;
        let offset = reader.u32()?;
        if (platform, encoding) == (0, 5) {
            if choice.variations.is_none() && check(data, offset as usize) == Ok(14) {
                choice.variations = Some(offset);
            }
            continue;
        }
        let Some((rank, how)) = rank(platform, encoding, font_page) else {
            continue;
        };
        if rank < best
            && let Ok(format) = check(data, offset as usize)
            && format != 14
        {
            // The language field is the Macintosh language ID plus one.
            let turkish = how == Encoding::MacRoman
                && language(data, offset as usize, format) == Ok(u32::from(TURKISH) + 1);
            let how = if turkish { Encoding::MacTurkish } else { how };
            best = rank;
            choice.subtable = Some((offset, format, how));
        }
    }
    Ok(choice)
}

/// The glyph of `c` in the chosen subtable, `None` for glyph 0 or none.
/// O(log s) for s segments or groups.
#[inline]
pub fn glyph(data: &[u8], choice: &Choice, c: u32) -> Option<u16> {
    let (offset, format, how) = choice.subtable?;
    let at = |code| {
        let glyph = lookup(data, offset as usize, format, code).ok()?;
        (glyph != 0).then_some(glyph)
    };
    match how {
        Encoding::Unicode => at(c),
        Encoding::Symbol => at(c).or_else(|| if c <= 0xff { at(0xf000 + c) } else { None }),
        Encoding::SimplifiedArabic | Encoding::TraditionalArabic => at(c).or_else(|| {
            let codes = private_codes(how);
            let index = codes
                .binary_search_by_key(&c, |&(c, _)| u32::from(c))
                .ok()?;
            at(u32::from(codes[index].1))
        }),
        Encoding::MacRoman => at(to_mac_roman(char::from_u32(c)?)?.into()),
        Encoding::MacTurkish => at(to_mac_turkish(char::from_u32(c)?)?.into()),
        Encoding::MacAscii if c < 0x80 => at(c),
        Encoding::MacAscii => None,
    }
}

/// A subtable read by its own codes, whatever its platform and encoding
/// say of them.
#[derive(Clone, Copy, Debug)]
pub struct Subtable<'a> {
    data: &'a [u8],
    offset: u32,
    format: u16,
    glyph_count: u16,
}

impl<'a> Subtable<'a> {
    /// The first subtable of `platform` and `encoding` in the `cmap` table
    /// `data` of a font of `glyph_count` glyphs that maps codes to glyphs and
    /// whose counts fit it, `None` without one. O(r) for r encoding records.
    pub fn find(
        data: &[u8],
        platform: u16,
        encoding: u16,
        glyph_count: u16,
    ) -> Option<Subtable<'_>> {
        let records = Reader::at(data, 2).ok()?.u16().ok()?;
        (0..usize::from(records)).find_map(|index| {
            let mut record = Reader::at(data, 4 + 8 * index).ok()?;
            if (record.u16().ok()?, record.u16().ok()?) != (platform, encoding) {
                return None;
            }
            let offset = record.u32().ok()?;
            let format = check(data, offset as usize)
                .ok()
                .filter(|&format| format != 14)?;
            Some(Subtable {
                data,
                offset,
                format,
                glyph_count,
            })
        })
    }

    /// The glyph of `code`, `None` for one that the subtable maps to glyph 0,
    /// to a glyph that the font lacks, or not at all. O(log s) for s segments
    /// or groups.
    pub fn glyph(&self, code: u32) -> Option<u16> {
        let glyph = lookup(self.data, self.offset as usize, self.format, code).ok()?;
        (glyph != 0 && glyph < self.glyph_count).then_some(glyph)
    }
}

/// The last code of segment `index` of the format 4 subtable at `offset`.
/// O(1).
#[inline(always)]
fn segment_end(data: &[u8], offset: usize, index: usize) -> Result<u16> {
    u16_at(data, offset + 14 + 2 * index)
}

/// Where the first code of segment `index` of the `count` of the format 4
/// subtable at `offset` lies. O(1).
#[inline(always)]
fn segment_start_at(offset: usize, count: usize, index: usize) -> usize {
    offset + 16 + 2 * count + 2 * index
}

/// A format 4 segment, or the low bytes of a format 2 subheader. A code from
/// `start` on maps to its own value plus `delta` modulo 65.536, or with a
/// glyph array, at `glyphs` in the table, to its entry there plus `delta`,
/// and to 0 where that is 0.
struct Segment {
    start: u16,
    delta: u16,
    glyphs: Option<usize>,
}

impl Segment {
    /// Segment `index` of the `count` of the subtable at `offset`. O(1).
    #[inline(always)]
    fn read(data: &[u8], offset: usize, count: usize, index: usize) -> Result<Segment> {
        // Four arrays of a word per segment: the ends, a word of padding,
        // the starts, the deltas, and the range offsets, each of which
        // counts from its own place unless it is 0.
        let start_at = segment_start_at(offset, count, index);
        let range_at = start_at + 4 * count;
        let range = usize::from(u16_at(data, range_at)?);
        Ok(Segment {
            start: u16_at(data, start_at)?,
            delta: u16_at(data, start_at + 2 * count)?,
            glyphs: (range != 0).then_some(range_at + range),
        })
    }

    /// The glyph `code`, at least `start`, maps to, 0 for none. O(1).
    #[inline(always)]
    fn glyph(&self, data: &[u8], code: u16) -> Result<u16> {
        let entry = match self.glyphs {
            None => code,
            Some(glyphs) => match u16_at(data, glyphs + 2 * usize::from(code - self.start))? {
                0 => return Ok(0),
                entry => entry,
            },
        };
        Ok(entry.wrapping_add(self.delta))
    }
}

/// Which subheader of the format 2 subtable at `offset` `byte` has: 0 when
/// it is a code of its own, another when it is the high byte of codes of
/// two bytes. O(1).
fn subheader(data: &[u8], offset: usize, byte: usize) -> Result<usize> {
    Ok(usize::from(u16_at(data, offset + 6 + 2 * byte)? / 8))
}

/// The glyph `code`, of one byte up to 0xff and of two past it, maps to in
/// the format 2 subtable at `offset`, 0 for none. O(1).
fn mixed(data: &[u8], offset: usize, code: u16) -> Result<u16> {
    let [high, low] = code.to_be_bytes();
    let single = high == 0;
    let byte = if single { low } else { high };
    let index = subheader(data, offset, byte.into())?;
    if single != (index == 0) {
        return Ok(0);
    }
    let (row, count) = low_bytes(data, offset, index)?;
    let low = u16::from(low);
    if low < row.start || low - row.start >= count {
        return Ok(0);
    }
    row.glyph(data, low)
}

/// The low bytes that subheader `index` of the format 2 subtable at `offset`
/// maps, from the segment's start on, and how many. O(1).
fn low_bytes(data: &[u8], offset: usize, index: usize) -> Result<(Segment, u16)> {
    let at = offset + 518 + 8 * index;
    let range = u16_at(data, at + 6)?;
    let row = Segment {
        start: u16_at(data, at)?,
        delta: u16_at(data, at + 4)?,
        glyphs: Some(at + 6 + usize::from(range)),
    };
    // The range offset counts from its own place, so 0 leads to no glyphs.
    let count = if range == 0 { 0 } else { u16_at(data, at + 2)? };
    Ok((row, count))
}

/// The first code of the array of format 6 or 10 at `offset`, how many it
/// maps, and where in the table their glyphs lie. O(1).
fn array(data: &[u8], offset: usize, format: u16) -> Result<(u32, u32, usize)> {
    Ok(if format == 6 {
        let count = u16_at(data, offset + 8)?.into();
        (u16_at(data, offset + 6)?.into(), count, offset + 10)
    } else {
        let count = u32_at(data, offset + 16)?;
        (u32_at(data, offset + 12)?, count, offset + 20)
    })
}

/// The glyph of code `c` in the subtable at `offset` of `format`, checked
/// already, or 0. O(log s) for s segments or groups.
#[inline]
fn lookup(data: &[u8], offset: usize, format: u16, c: u32) -> Result<u16> {
    match format {
        0 if c <= 0xff => Ok(data[offset + 6 + c as usize].into()),
        2 if c <= 0xffff => mixed(data, offset, c as u16),
        4 if c <= 0xffff => {
            let c = c as u16;
            let segments = usize::from(u16_at(data, offset + 6)? / 2);
            let ends_before = |index| segment_end(data, offset, index).is_ok_and(|end| end < c);
            let index = partition_point(segments, ends_before);
            // Most characters a face lacks are told by the start alone.
            if index == segments || u16_at(data, segment_start_at(offset, segments, index))? > c {
                return Ok(0);
            }
            Segment::read(data, offset, segments, index)?.glyph(data, c)
        }
        6 | 10 => {
            let (first, count, glyphs) = array(data, offset, format)?;
            if c < first || c - first >= count {
                return Ok(0);
            }
            u16_at(data, glyphs + 2 * (c - first) as usize)
        }
        12 | 13 => {
            let groups = u32_at(data, offset + 12)? as usize;
            let table = slice(data, offset + 16, 12 * groups)?;
            let chunks = table.as_chunks::<12>().0;
            let index = partition_point(chunks.len(), |i| {
                let g = chunks[i];
                u32::from_be_bytes([g[4], g[5], g[6], g[7]]) < c
            });
            let Some(&g) = chunks.get(index) else {
                return Ok(0);
            };
            let start = u32::from_be_bytes([g[0], g[1], g[2], g[3]]);
            if start > c {
                return Ok(0);
            }
            let first = u32::from_be_bytes([g[8], g[9], g[10], g[11]]);
            let past = if format == 12 { c - start } else { 0 };
            Ok(u16::try_from(first.saturating_add(past)).unwrap_or(0))
        }
        _ => Ok(0),
    }
}

/// Calls `cover` with ranges of characters, first and last inclusive, that
/// together are exactly those [`glyph`] maps to a glyph below
/// `glyph_count`: through U+F000 or an Arabic font page's codes too for a
/// Symbol subtable, through Mac OS Roman or Turkish for a 1/0 one, and for
/// ASCII only for another 1/*. Ranges come in no order and may overlap;
/// codes the subtable lists one after another come as one range, but
/// characters mapped through a Mac OS encoding or a font page one by one. A
/// format 4 segment or format 12 or 13 group starting at or below the end
/// of an earlier one is read only past that end, as [`glyph`]'s binary
/// search would rarely reach it, so a malformed subtable cannot make the
/// walk repeat code points. O(s + n) for s segments or groups and n code
/// points of formats 0, 2, 6, and 10 and of format 4 segments with glyph
/// arrays; format 4 segments without one, and format 12 and 13 groups, take
/// O(1) each, and each of a font page's at most 253 characters O(log s).
pub fn coverage(data: &[u8], choice: &Choice, glyph_count: u16, cover: impl FnMut(u32, u32)) {
    write_coverage(data, choice, glyph_count, cover);
}

/// Monomorphic coverage writer (no `&mut dyn FnMut` dispatch) for
/// `cmap::coverage` and discovery's coverage index builder.
/// O(s + n) for s segments or groups and n code points in formats 0, 2, 6, 10,
/// and format 4 segments with glyph arrays; format 4 delta segments and format
/// 12/13 groups take O(1) each.
pub(crate) fn write_coverage(
    data: &[u8],
    choice: &Choice,
    glyph_count: u16,
    mut cover: impl FnMut(u32, u32),
) {
    let Some((offset, format, how)) = choice.subtable else {
        return;
    };
    let codes = |first: u32, last: u32| match how {
        Encoding::Unicode | Encoding::SimplifiedArabic | Encoding::TraditionalArabic => {
            cover(first, last);
        }
        Encoding::Symbol => {
            cover(first, last);
            let (low, high) = (first.max(0xf000), last.min(0xf0ff));
            if low <= high {
                cover(low - 0xf000, high - 0xf000);
            }
        }
        Encoding::MacRoman => {
            for code in first..=last.min(0xff) {
                let c = u32::from(from_mac_roman(code as u8));
                cover(c, c);
            }
        }
        Encoding::MacTurkish => {
            for code in first..=last.min(0xff) {
                if let Some(c) = from_mac_turkish(code as u8) {
                    cover(c.into(), c.into());
                }
            }
        }
        Encoding::MacAscii => {
            if first < 0x80 {
                cover(first, last.min(0x7f));
            }
        }
    };
    let mut runs = Runs {
        cover: codes,
        run: None,
        glyph_count,
    };
    // A malformed subtable stops the walk at its first bad read.
    let _ = codes_in(data, offset as usize, format, &mut runs);
    runs.finish();
    for &(c, _) in private_codes(how) {
        let c = u32::from(c);
        if glyph(data, choice, c).is_some_and(|glyph| glyph < glyph_count) {
            (runs.cover)(c, c);
        }
    }
}

/// Single-pass enumeration of every valid Unicode scalar `(char, glyph_id)`
/// pair that [`glyph`] maps to a non-zero glyph below `glyph_count`. Splits
/// format 4/12 ranges around the surrogate block `0xD800..=0xDFFF` once per
/// range so LLVM eliminates per-code-point surrogate checks. O(s + n) for s
/// segments/groups and n covered code points.
#[inline]
pub(crate) fn characters(
    data: &[u8],
    choice: &Choice,
    glyph_count: u16,
    mut visit: impl FnMut(char, u16),
) {
    let Some((offset, format, how)) = choice.subtable else {
        return;
    };
    let offset = offset as usize;
    match how {
        Encoding::Unicode => {
            let _ = each_in_unicode(data, offset, format, glyph_count, &mut visit);
        }
        Encoding::Symbol => {
            let mut emit = |code: u32, gid: u16| {
                if let Some(ch) = char::from_u32(code) {
                    visit(ch, gid);
                }
                if (0xf000..=0xf0ff).contains(&code) {
                    let mapped = code - 0xf000;
                    if lookup(data, offset, format, mapped).unwrap_or(0) == 0
                        && let Some(ch) = char::from_u32(mapped)
                    {
                        visit(ch, gid);
                    }
                }
            };
            let _ = each_in(data, offset, format, glyph_count, &mut emit);
        }
        Encoding::SimplifiedArabic | Encoding::TraditionalArabic => {
            let _ = each_in_unicode(data, offset, format, glyph_count, &mut visit);
            for &(c, _) in private_codes(how) {
                let c = u32::from(c);
                if let Some(gid) = glyph(data, choice, c).filter(|&g| g < glyph_count)
                    && let Some(ch) = char::from_u32(c)
                {
                    visit(ch, gid);
                }
            }
        }
        Encoding::MacRoman => {
            let mut emit = |code: u32, gid: u16| {
                if code <= 0xff {
                    visit(from_mac_roman(code as u8), gid);
                }
            };
            let _ = each_in(data, offset, format, glyph_count, &mut emit);
        }
        Encoding::MacTurkish => {
            let mut emit = |code: u32, gid: u16| {
                if code <= 0xff
                    && let Some(c) = from_mac_turkish(code as u8)
                {
                    visit(c, gid);
                }
            };
            let _ = each_in(data, offset, format, glyph_count, &mut emit);
        }
        Encoding::MacAscii => {
            let mut emit = |code: u32, gid: u16| {
                if code < 0x80
                    && let Some(ch) = char::from_u32(code)
                {
                    visit(ch, gid);
                }
            };
            let _ = each_in(data, offset, format, glyph_count, &mut emit);
        }
    }
}

/// Calls `visit(ch, gid)` for every contiguous non-surrogate subrange of
/// `low..=high` (with `gid` incrementing by `step`), splitting once around
/// `0xD800..=0xDFFF`. O(high - low + 1).
#[inline(always)]
fn emit_unicode_range(
    low: u32,
    high: u32,
    first_gid: u16,
    step: u16,
    visit: &mut impl FnMut(char, u16),
) {
    if low > high {
        return;
    }
    if high < 0xd800 {
        let mut gid = first_gid;
        for code in low..=high {
            if let Some(ch) = char::from_u32(code) {
                visit(ch, gid);
            }
            gid = gid.wrapping_add(step);
        }
    } else if low >= 0xe000 {
        let mut gid = first_gid;
        for code in low..=high.min(0x10_ffff) {
            if let Some(ch) = char::from_u32(code) {
                visit(ch, gid);
            }
            gid = gid.wrapping_add(step);
        }
    } else {
        if low < 0xd800 {
            let mut gid = first_gid;
            for code in low..=0xd7ff {
                if let Some(ch) = char::from_u32(code) {
                    visit(ch, gid);
                }
                gid = gid.wrapping_add(step);
            }
        }
        if high >= 0xe000 {
            let skip = (0xe000 - low) as u16;
            let mut gid = first_gid.wrapping_add(skip.wrapping_mul(step));
            for code in 0xe000..=high.min(0x10_ffff) {
                if let Some(ch) = char::from_u32(code) {
                    visit(ch, gid);
                }
                gid = gid.wrapping_add(step);
            }
        }
    }
}

/// Unicode-direct walk splitting format 4/12/13 ranges around surrogates.
/// O(s + n) for s segments/groups and n mapped code points.
#[inline]
fn each_in_unicode(
    data: &[u8],
    offset: usize,
    format: u16,
    glyph_count: u16,
    visit: &mut impl FnMut(char, u16),
) -> Result<()> {
    match format {
        4 => {
            let segments = usize::from(u16_at(data, offset + 6)? / 2);
            let mut next = 0u32;
            for index in 0..segments {
                let segment = Segment::read(data, offset, segments, index)?;
                let end = u32::from(segment_end(data, offset, index)?);
                let start = u32::from(segment.start).max(next);
                if start <= end {
                    let delta = segment.delta;
                    match segment.glyphs {
                        None => {
                            let (first, last) = (i64::from(start), i64::from(end));
                            let (d, count) = (i64::from(delta), i64::from(glyph_count));
                            for (shift, lo, hi) in [
                                (d, first, last.min(0xffff - d)),
                                (d - 0x1_0000, first.max(0x1_0000 - d), last),
                            ] {
                                let (lo, hi) = (lo.max(1 - shift), hi.min(count - 1 - shift));
                                if lo <= hi {
                                    let lo = lo as u32;
                                    let gid = (lo as u16).wrapping_add(delta);
                                    emit_unicode_range(lo, hi as u32, gid, 1, visit);
                                }
                            }
                        }
                        Some(glyphs_at) => {
                            let count = (end - start + 1) as usize;
                            let base = glyphs_at + 2 * usize::from(start as u16 - segment.start);
                            let raw = slice(data, base, 2 * count)?;
                            for (i, &pair) in raw.as_chunks::<2>().0.iter().enumerate() {
                                let entry = u16::from_be_bytes(pair);
                                if entry != 0 {
                                    let gid = entry.wrapping_add(delta);
                                    if gid != 0
                                        && gid < glyph_count
                                        && let Some(ch) = char::from_u32(start + i as u32)
                                    {
                                        visit(ch, gid);
                                    }
                                }
                            }
                        }
                    }
                }
                next = next.max(end + 1);
            }
            Ok(())
        }
        12 | 13 => {
            let groups = u32_at(data, offset + 12)? as usize;
            let groups = slice(data, offset + 16, 12 * groups)?;
            let count = u64::from(glyph_count);
            let mut next = 0u64;
            for group in groups.as_chunks::<12>().0 {
                let words = group.as_chunks::<4>().0;
                let [start, end, first] =
                    [0, 1, 2].map(|at| u64::from(u32::from_be_bytes(words[at])));
                let end = end.min(0x10_ffff);
                let low = start.max(next);
                next = next.max(end + 1);
                if format == 12 {
                    let from = start + 1u64.saturating_sub(first);
                    let Some(to) = count.checked_sub(1 + first).map(|room| start + room) else {
                        continue;
                    };
                    let (low, high) = (low.max(from), end.min(to));
                    if low <= high {
                        let gid = (first + (low - start)) as u16;
                        emit_unicode_range(low as u32, high as u32, gid, 1, visit);
                    }
                } else if first != 0 && first < count && low <= end {
                    emit_unicode_range(low as u32, end as u32, first as u16, 0, visit);
                }
            }
            Ok(())
        }
        _ => each_in(data, offset, format, glyph_count, &mut |code, gid| {
            if let Some(ch) = char::from_u32(code) {
                visit(ch, gid);
            }
        }),
    }
}

/// Walks the subtable at `offset` of `format`, calling `visit(code, glyph)` for
/// every code mapped to `1..glyph_count`. O(s + n) for s segments/groups and n
/// mapped code points.
#[inline]
fn each_in(
    data: &[u8],
    offset: usize,
    format: u16,
    glyph_count: u16,
    visit: &mut impl FnMut(u32, u16),
) -> Result<()> {
    match format {
        0 => {
            for (code, &gid) in (0u32..).zip(slice(data, offset + 6, 256)?) {
                let gid = u16::from(gid);
                if gid != 0 && gid < glyph_count {
                    visit(code, gid);
                }
            }
        }
        2 => {
            for high in 0..=0xff {
                let index = if high == 0 {
                    0
                } else {
                    subheader(data, offset, high)?
                };
                if index == 0 && high != 0 {
                    continue;
                }
                let (row, count) = low_bytes(data, offset, index)?;
                for low in row.start..row.start.saturating_add(count).min(0x100) {
                    let code = (high as u16) << 8 | low;
                    let gid = mixed(data, offset, code)?;
                    if gid != 0 && gid < glyph_count {
                        visit(code.into(), gid);
                    }
                }
            }
        }
        4 => {
            let segments = usize::from(u16_at(data, offset + 6)? / 2);
            let mut next = 0u32;
            for index in 0..segments {
                let segment = Segment::read(data, offset, segments, index)?;
                let end = u32::from(segment_end(data, offset, index)?);
                let start = u32::from(segment.start).max(next);
                if start <= end {
                    match segment.glyphs {
                        None => {
                            let delta = segment.delta;
                            for code in start..=end {
                                let gid = (code as u16).wrapping_add(delta);
                                if gid != 0 && gid < glyph_count {
                                    visit(code, gid);
                                }
                            }
                        }
                        Some(glyphs_at) => {
                            let count = (end - start + 1) as usize;
                            let base = glyphs_at + 2 * usize::from(start as u16 - segment.start);
                            let raw = slice(data, base, 2 * count)?;
                            let delta = segment.delta;
                            for (i, &pair) in raw.as_chunks::<2>().0.iter().enumerate() {
                                let entry = u16::from_be_bytes(pair);
                                if entry != 0 {
                                    let gid = entry.wrapping_add(delta);
                                    if gid != 0 && gid < glyph_count {
                                        visit(start + i as u32, gid);
                                    }
                                }
                            }
                        }
                    }
                }
                next = next.max(end + 1);
            }
        }
        6 | 10 => {
            let (first, count, glyphs_at) = array(data, offset, format)?;
            let raw = slice(data, glyphs_at, 2 * count as usize)?;
            for (i, &pair) in raw.as_chunks::<2>().0.iter().enumerate() {
                let Some(code) = first.checked_add(i as u32).filter(|&c| c <= 0x10_ffff) else {
                    break;
                };
                let gid = u16::from_be_bytes(pair);
                if gid != 0 && gid < glyph_count {
                    visit(code, gid);
                }
            }
        }
        12 | 13 => {
            let groups = u32_at(data, offset + 12)? as usize;
            let groups = slice(data, offset + 16, 12 * groups)?;
            let count = u64::from(glyph_count);
            let mut next = 0u64;
            for group in groups.as_chunks::<12>().0 {
                let words = group.as_chunks::<4>().0;
                let [start, end, first] =
                    [0, 1, 2].map(|at| u64::from(u32::from_be_bytes(words[at])));
                let end = end.min(0x10_ffff);
                let low = start.max(next);
                next = next.max(end + 1);
                if format == 12 {
                    let from = start + 1u64.saturating_sub(first);
                    let Some(to) = count.checked_sub(1 + first).map(|room| start + room) else {
                        continue;
                    };
                    let (low, high) = (low.max(from), end.min(to));
                    if low <= high {
                        let mut gid = (first + (low - start)) as u16;
                        for code in (low as u32)..=(high as u32) {
                            visit(code, gid);
                            gid = gid.wrapping_add(1);
                        }
                    }
                } else if first != 0 && first < count && low <= end {
                    let gid = first as u16;
                    for code in (low as u32)..=(end as u32) {
                        visit(code, gid);
                    }
                }
            }
        }
        _ => return Err(TRUNCATED),
    }
    Ok(())
}

/// Ranges of codes being reported, those that map to a glyph below
/// `glyph_count`, each joined to the one before when they are adjacent, and
/// passed on when the next is not.
struct Runs<F> {
    cover: F,
    run: Option<(u32, u32)>,
    glyph_count: u16,
}

impl<F: FnMut(u32, u32)> Runs<F> {
    /// Covers `first` to `last` inclusive. O(1).
    #[inline]
    fn range(&mut self, first: u32, last: u32) {
        match &mut self.run {
            Some((_, end)) if end.checked_add(1) == Some(first) => *end = last,
            run => {
                if let Some((from, to)) = run.replace((first, last)) {
                    (self.cover)(from, to);
                }
            }
        }
    }

    /// Covers `code` when `glyph` is below the glyph count and not 0. O(1).
    #[inline]
    fn code(&mut self, code: u32, glyph: u16) {
        if glyph != 0 && glyph < self.glyph_count {
            self.range(code, code);
        }
    }

    /// Passes on the last range. O(1).
    #[inline]
    fn finish(&mut self) {
        if let Some((from, to)) = self.run.take() {
            (self.cover)(from, to);
        }
    }
}

/// [`coverage`] in the subtable's own codes. O(as for [`coverage`]).
fn codes_in<F: FnMut(u32, u32)>(
    data: &[u8],
    offset: usize,
    format: u16,
    runs: &mut Runs<F>,
) -> Result<()> {
    match format {
        0 => {
            for (code, &glyph) in (0..).zip(slice(data, offset + 6, 256)?) {
                runs.code(code, glyph.into());
            }
        }
        2 => {
            // Under a high byte of 0 the codes of one byte, by subheader 0.
            for high in 0..=0xff {
                let index = if high == 0 {
                    0
                } else {
                    subheader(data, offset, high)?
                };
                if index == 0 && high != 0 {
                    continue;
                }
                let (row, count) = low_bytes(data, offset, index)?;
                for low in row.start..row.start.saturating_add(count).min(0x100) {
                    let code = (high as u16) << 8 | low;
                    runs.code(code.into(), mixed(data, offset, code)?);
                }
            }
        }
        4 => {
            let segments = usize::from(u16_at(data, offset + 6)? / 2);
            // The first code no earlier segment has reached.
            let mut next = 0u32;
            for index in 0..segments {
                let segment = Segment::read(data, offset, segments, index)?;
                let end = u32::from(segment_end(data, offset, index)?);
                let start = u32::from(segment.start).max(next);
                if segment.glyphs.is_none() {
                    delta_codes(start, end, segment.delta, runs);
                } else {
                    for code in start..=end {
                        runs.code(code, segment.glyph(data, code as u16)?);
                    }
                }
                next = next.max(end + 1);
            }
        }
        6 | 10 => {
            let (first, count, glyphs) = array(data, offset, format)?;
            for index in 0..count {
                let Some(code) = first.checked_add(index).filter(|&c| c <= 0x10_ffff) else {
                    break;
                };
                runs.code(code, u16_at(data, glyphs + 2 * index as usize)?);
            }
        }
        12 | 13 => {
            let groups = u32_at(data, offset + 12)? as usize;
            let groups = slice(data, offset + 16, 12 * groups)?;
            let mut next = 0u64;
            for group in groups.as_chunks::<12>().0 {
                let words = group.as_chunks::<4>().0;
                let [start, end, first] =
                    [0, 1, 2].map(|at| u64::from(u32::from_be_bytes(words[at])));
                let end = end.min(0x10_ffff);
                let low = start.max(next);
                next = next.max(end + 1);
                let count = u64::from(runs.glyph_count);
                let (low, high) = if format == 12 {
                    // Code c maps to first + (c - start), valid from 1 to
                    // count - 1.
                    let from = start + 1u64.saturating_sub(first);
                    match (count.checked_sub(1 + first)).map(|room| start + room) {
                        Some(to) => (low.max(from), end.min(to)),
                        None => continue,
                    }
                } else if first != 0 && first < count {
                    (low, end)
                } else {
                    continue;
                };
                if low <= high {
                    runs.range(low as u32, high as u32);
                }
            }
        }
        _ => return Err(TRUNCATED),
    }
    Ok(())
}

/// Covers the codes `first` to `last` of a format 4 segment without a
/// glyph array, whose glyph is the code plus `delta` modulo 65.536, that
/// map below `glyph_count` and not to 0: at most two ranges, the codes
/// before the glyph wraps past 65.535 and those after. O(1).
fn delta_codes<F: FnMut(u32, u32)>(first: u32, last: u32, delta: u16, runs: &mut Runs<F>) {
    let (first, last) = (i64::from(first), i64::from(last));
    let (delta, count) = (i64::from(delta), i64::from(runs.glyph_count));
    // Code c maps to c + shift, from c = low to c = high.
    for (shift, low, high) in [
        (delta, first, last.min(0xffff - delta)),
        (delta - 0x1_0000, first.max(0x1_0000 - delta), last),
    ] {
        let (low, high) = (low.max(1 - shift), high.min(count - 1 - shift));
        if low <= high {
            runs.range(low as u32, high as u32);
        }
    }
}

/// What format 14 maps `c` followed by `selector` to. O(log v + log m)
/// for v selector records and m ranges or mappings of the selector.
pub fn variant(data: &[u8], choice: &Choice, c: u32, selector: u32) -> Variant {
    let Some(offset) = choice.variations else {
        return Variant::NotFound;
    };
    variant_in(data, offset as usize, c, selector).unwrap_or(Variant::NotFound)
}

/// The 24-bit number at `at`. O(1).
fn u24_at(data: &[u8], at: usize) -> Result<u32> {
    Reader::at(data, at)?.u24()
}

/// Where the record of `key` lies among `count` of `size` bytes from
/// `start`, sorted by the 24-bit keys they start with. O(log count).
fn record(data: &[u8], start: usize, count: usize, size: usize, key: u32) -> Result<Option<usize>> {
    let key_at = |index| u24_at(data, start + size * index);
    let index = partition_point(count, |index| key_at(index).is_ok_and(|found| found < key));
    let at = start + size * index;
    Ok((index < count && u24_at(data, at)? == key).then_some(at))
}

/// [`variant`] in the format 14 subtable at `offset`.
fn variant_in(data: &[u8], offset: usize, c: u32, selector: u32) -> Result<Variant> {
    let records = u32_at(data, offset + 6)? as usize;
    let Some(record_at) = record(data, offset + 10, records, 11, selector)? else {
        return Ok(Variant::NotFound);
    };
    let defaults = u32_at(data, record_at + 3)? as usize;
    let mappings = u32_at(data, record_at + 7)? as usize;
    if defaults != 0 {
        // Ranges of a start and, in a byte, how many more code points; the
        // last range starting at or before c.
        let ranges = offset + defaults + 4;
        let count = u32_at(data, offset + defaults)? as usize;
        let start_at = |index| u24_at(data, ranges + 4 * index);
        let past = partition_point(count, |index| start_at(index).is_ok_and(|start| start <= c));
        if past > 0 {
            let range = u32_at(data, ranges + 4 * (past - 1))?;
            if c <= (range >> 8) + (range & 0xff) {
                return Ok(Variant::Default);
            }
        }
    }
    if mappings != 0 {
        let count = u32_at(data, offset + mappings)? as usize;
        if let Some(mapping) = record(data, offset + mappings + 4, count, 5, c)? {
            return Ok(Variant::Glyph(u16_at(data, mapping + 3)?));
        }
    }
    Ok(Variant::NotFound)
}

#[cfg(test)]
mod tests {
    use super::super::tests::Bytes;
    use super::*;

    /// A `cmap` of the subtables given with their platform and encoding,
    /// in that order. O(n).
    fn cmap(subtables: &[(u16, u16, Vec<u8>)]) -> Vec<u8> {
        let mut out = Bytes::default();
        out.u16(0).u16(subtables.len() as u16);
        let mut offset = 4 + 8 * subtables.len();
        for (platform, encoding, data) in subtables {
            out.u16(*platform).u16(*encoding).u32(offset as u32);
            offset += data.len();
        }
        for (.., data) in subtables {
            out.bytes(data);
        }
        out.0
    }

    #[test]
    fn finds_subtables_by_platform_and_encoding_and_reads_their_own_codes() {
        // A Symbol subtable of U+F041 to glyph 3, a Mac one of code 0x8e to
        // glyph 5, and a Unicode one whose counts pass the table.
        let mut mac = vec![0, 0, 1, 6, 0, 0];
        mac.extend([0; 256]);
        mac[6 + 0x8e] = 5;
        let mut cut = format4(&[(65, 65, 0, &[])]);
        cut[6] = 0xff;
        let symbol = format4(&[(0xf041, 0xf041, 3 - 0xf041u16 as i16, &[])]);
        let table = cmap(&[(3, 0, symbol.clone()), (3, 1, cut), (1, 0, mac)]);
        let glyph = |platform, encoding, code| {
            Subtable::find(&table, platform, encoding, 6).map(|map| map.glyph(code))
        };
        assert_eq!(glyph(3, 0, 0xf041), Some(Some(3)));
        assert_eq!(glyph(3, 0, 0x41), Some(None));
        assert_eq!(glyph(1, 0, 0x8e), Some(Some(5)));
        assert_eq!(glyph(1, 0, 0xe9), Some(None));
        assert_eq!(glyph(1, 0, 0x1_0000), Some(None));
        assert_eq!((glyph(3, 1, 65), glyph(0, 3, 65)), (None, None));
        // A glyph past the font's, and the second of two records.
        let map = Subtable::find(&table, 1, 0, 5).unwrap();
        assert_eq!(map.glyph(0x8e), None);
        let table = cmap(&[(3, 1, vec![0, 9]), (3, 1, symbol)]);
        assert_eq!(
            Subtable::find(&table, 3, 1, 9).unwrap().glyph(0xf041),
            Some(3)
        );
        assert!(Subtable::find(&table[..11], 3, 1, 9).is_none());
    }

    /// Format 4 of segments (start, end, delta, glyphs), each mapped by
    /// its delta when it has no glyphs, else through them. O(n).
    fn format4(segments: &[(u16, u16, i16, &[u16])]) -> Vec<u8> {
        let count = segments.len() + 1;
        let mut out = Bytes::default();
        out.u16(4)
            .u16(0)
            .u16(0)
            .u16(2 * count as u16)
            .u16(0)
            .u16(0)
            .u16(0);
        for &(_, end, ..) in segments {
            out.u16(end);
        }
        out.u16(0xffff).u16(0);
        for &(start, ..) in segments {
            out.u16(start);
        }
        out.u16(0xffff);
        for &(_, _, delta, _) in segments {
            out.i16(delta);
        }
        out.i16(1);
        // Range offsets: from each entry to its glyphs after the array.
        let mut glyphs_at = 2 * count;
        for (index, &(.., glyphs)) in segments.iter().enumerate() {
            if glyphs.is_empty() {
                out.u16(0);
            } else {
                out.u16((glyphs_at - 2 * index) as u16);
                glyphs_at += 2 * glyphs.len();
            }
        }
        out.u16(0);
        for &(.., glyphs) in segments {
            for &glyph in glyphs {
                out.u16(glyph);
            }
        }
        let length = out.len() as u16;
        out.0[2..4].copy_from_slice(&length.to_be_bytes());
        out.0
    }

    /// Format 2 whose bytes `highs` have the subheaders given with them, of
    /// `rows` (first low byte, delta, glyphs), and the others row 0. O(n).
    fn format2(highs: &[(u8, u16)], rows: &[(u16, i16, &[u16])]) -> Vec<u8> {
        let mut keys = [0; 256];
        for &(high, row) in highs {
            keys[usize::from(high)] = 8 * row;
        }
        let glyphs: usize = rows.iter().map(|(.., glyphs)| glyphs.len()).sum();
        let mut out = Bytes::default();
        out.u16(2)
            .u16((518 + 8 * rows.len() + 2 * glyphs) as u16)
            .u16(0);
        for key in keys {
            out.u16(key);
        }
        // Range offsets: from each to its row's glyphs after the subheaders.
        let mut glyphs_at = 8 * rows.len();
        for (index, &(first, delta, glyphs)) in rows.iter().enumerate() {
            out.u16(first).u16(glyphs.len() as u16).i16(delta);
            out.u16((glyphs_at - 8 * index - 6) as u16);
            glyphs_at += 2 * glyphs.len();
        }
        for &(.., glyphs) in rows {
            for &glyph in glyphs {
                out.u16(glyph);
            }
        }
        out.0
    }

    /// Format 2 of the bytes 0x41 to 0x43, of the low bytes 0x40 to 0x42 of
    /// 0x81, and of 0xfe and 0xff of 0x82 and 0x9f.
    fn shift_jis() -> Vec<u8> {
        let rows: [(u16, i16, &[u16]); 3] = [
            (0x41, 0, &[1, 0, 3]),
            (0x40, -2, &[6, 1, 0]),
            (0xfe, 5, &[1, 2]),
        ];
        format2(&[(0x81, 1), (0x82, 2), (0x9f, 2)], &rows)
    }

    #[test]
    fn maps_codes_of_one_and_two_bytes_through_format_2() {
        let data = cmap(&[(3, 1, shift_jis()), (1, 0, shift_jis())]);
        let choice = choose(&data, 0).unwrap();
        assert_eq!(choice.subtable.map(|s| s.1), Some(2));
        let map = Subtable::find(&data, 1, 0, u16::MAX).unwrap();
        for (code, expected) in [
            (0x40, None),
            (0x41, Some(1)),
            (0x42, None),
            (0x43, Some(3)),
            (0x44, None),
            // A high byte alone, and a low byte after one of one byte.
            (0x81, None),
            (0x4141, None),
            (0x813f, None),
            (0x8140, Some(4)),
            // The glyph wraps past 0, and one of 0 takes no delta.
            (0x8141, Some(0xffff)),
            (0x8142, None),
            (0x8143, None),
            (0x82fe, Some(6)),
            (0x9fff, Some(7)),
            (0x1_8140, None),
        ] {
            assert_eq!(glyph(&data, &choice, code), expected, "{code:#x}");
            let expected = expected.filter(|&glyph| glyph != u16::MAX);
            assert_eq!(map.glyph(code), expected, "{code:#x}");
        }
        // One byte short of the first subheader's end.
        let mut short = cmap(&[(3, 1, format2(&[], &[(0, 0, &[])]))]);
        assert!(Subtable::find(&short, 3, 1, 9).is_some());
        short.pop();
        assert!(Subtable::find(&short, 3, 1, 9).is_none());
    }

    #[test]
    fn a_malformed_format_2_subtable_maps_within_the_table() {
        let whole = cmap(&[(3, 1, shift_jis())]);
        let read = |data: &[u8]| {
            let choice = choose(data, 0).unwrap();
            let mut codes = 0;
            coverage(data, &choice, u16::MAX, |first, last| {
                assert!(first <= last && last <= 0xffff);
                codes += last - first + 1;
            });
            for high in [0, 0x41, 0x81, 0x82, 0x9f, 0xff] {
                for low in 0..=0xff {
                    let _ = glyph(data, &choice, high << 8 | low);
                }
            }
            codes
        };
        // 0x41, 0x43, 0x8140, and two of 0x82 and of 0x9f, but not 0x8141,
        // whose glyph is past the count.
        assert_eq!(read(&whole), 7);
        // Without the range offset of 0x41 to 0x43.
        let mut data = whole.clone();
        data[12 + 518 + 6..][..2].fill(0);
        assert_eq!(read(&data), 5);
        for end in 12..whole.len() {
            assert!(read(&whole[..end]) <= 7, "cut at {end}");
        }
        for at in (12..whole.len() - 1).step_by(2) {
            for value in [0u16, 1, 8, 0x7fff, 0x8000, 0xfff8, 0xffff] {
                let mut data = whole.clone();
                data[at..at + 2].copy_from_slice(&value.to_be_bytes());
                read(&data);
            }
        }
    }

    fn format12(groups: &[(u32, u32, u32)], format: u16) -> Vec<u8> {
        let mut out = Bytes::default();
        out.u16(format)
            .u16(0)
            .u32(16 + 12 * groups.len() as u32)
            .u32(0);
        out.u32(groups.len() as u32);
        for &(start, end, glyph) in groups {
            out.u32(start).u32(end).u32(glyph);
        }
        out.0
    }

    #[test]
    fn maps_through_format_4_deltas_and_glyph_arrays() {
        let data = cmap(&[(
            3,
            1,
            format4(&[(0x20, 0x7e, -29, &[]), (0xe0, 0xe2, 0, &[7, 0, 9])]),
        )]);
        let choice = choose(&data, 0).unwrap();
        assert_eq!(choice.subtable.map(|s| s.1), Some(4));
        assert_eq!(glyph(&data, &choice, 0x41), Some(0x41 - 29));
        assert_eq!(glyph(&data, &choice, 0xe0), Some(7));
        assert_eq!(glyph(&data, &choice, 0xe1), None);
        assert_eq!(glyph(&data, &choice, 0xe2), Some(9));
        assert_eq!(glyph(&data, &choice, 0x1f), None);
        assert_eq!(glyph(&data, &choice, 0x10000), None);
    }

    #[test]
    fn prefers_subtables_in_harfbuzz_s_order() {
        let low = format4(&[(0x41, 0x41, 1, &[])]);
        let full = format12(&[(0x41, 0x41, 5), (0x1f600, 0x1f602, 100)], 12);
        let data = cmap(&[
            (3, 1, low.clone()),
            (3, 10, full.clone()),
            (1, 0, low.clone()),
        ]);
        let choice = choose(&data, 0).unwrap();
        assert_eq!(glyph(&data, &choice, 0x41), Some(5));
        assert_eq!(glyph(&data, &choice, 0x1f601), Some(101));
        assert_eq!(glyph(&data, &choice, 0x1f603), None);
        // A malformed better subtable is passed over.
        let mut broken = full.clone();
        broken[12..16].copy_from_slice(&1000u32.to_be_bytes());
        let data = cmap(&[(3, 1, low.clone()), (3, 10, broken)]);
        assert_eq!(glyph(&data, &choose(&data, 0).unwrap(), 0x41), Some(0x42));
        // Each of these wins over the next, whichever comes first.
        let order = [(3, 0), (3, 10), (0, 6), (0, 4), (3, 1), (0, 3), (0, 2)];
        let order = [&order[..], &[(0, 1), (0, 0), (1, 0), (1, 1)]].concat();
        for pair in order.windows(2) {
            let [(p, e), (q, f)] = [pair[0], pair[1]];
            let best = (p, e, low.clone());
            let next = (q, f, format4(&[(0x41, 0x41, 2, &[])]));
            for records in [[best.clone(), next.clone()], [next, best]] {
                let data = cmap(&records);
                assert_eq!(glyph(&data, &choose(&data, 0).unwrap(), 0x41), Some(0x42));
            }
        }
        // ISO and custom encodings, and Windows ones of other scripts, map
        // nothing.
        for (platform, encoding) in [(2, 1), (3, 2), (4, 0)] {
            let data = cmap(&[(platform, encoding, low.clone())]);
            assert_eq!(choose(&data, 0).unwrap().subtable, None);
        }
        // Format 13 maps every code of a group to one glyph.
        let data = cmap(&[(0, 4, format12(&[(0x100, 0x1ff, 3)], 13))]);
        assert_eq!(glyph(&data, &choose(&data, 0).unwrap(), 0x150), Some(3));
    }

    #[test]
    fn remaps_symbol_and_mac_roman_codes() {
        let symbol = format4(&[(0xf041, 0xf041, 0x10, &[])]);
        let data = cmap(&[(3, 0, symbol), (3, 1, format4(&[(0x42, 0x42, 1, &[])]))]);
        let choice = choose(&data, 0).unwrap();
        assert_eq!(choice.subtable.map(|s| s.2), Some(Encoding::Symbol));
        assert_eq!(glyph(&data, &choice, 0x41), Some(0xf051));
        assert_eq!(glyph(&data, &choice, 0x42), None);
        let mut format0 = Bytes::default();
        format0.u16(0).u16(262).u16(0);
        let mut glyphs = [0u8; 256];
        glyphs[0x41] = 3;
        glyphs[0x8e] = 4;
        format0.bytes(&glyphs);
        let data = cmap(&[(1, 0, format0.0.clone())]);
        let choice = choose(&data, 0).unwrap();
        assert_eq!(glyph(&data, &choice, 'é' as u32), Some(4));
        assert_eq!(glyph(&data, &choice, 0x41), Some(3));
        // Other Macintosh encodings map ASCII only.
        let data = cmap(&[(1, 1, format0.0)]);
        let choice = choose(&data, 0).unwrap();
        assert_eq!(glyph(&data, &choice, 0x41), Some(3));
        assert_eq!(glyph(&data, &choice, 0x8e), None);
    }

    #[test]
    fn maps_a_turkish_mac_roman_subtable_through_mac_turkish() {
        // Every byte from 0x80 maps to its own glyph.
        let glyphs: Vec<u8> = (0..=255).map(|b| if b < 0x80 { 0 } else { b }).collect();
        for (language, mapped) in [
            (0, [('⁄', 0xda), ('ﬂ', 0xdf), ('ı', 0xf5), ('é', 0x8e)]),
            (18, [('Ğ', 0xda), ('ş', 0xdf), ('ı', 0xdd), ('é', 0x8e)]),
        ] {
            let mut format0 = Bytes::default();
            format0.u16(0).u16(262).u16(language).bytes(&glyphs);
            let data = cmap(&[(1, 0, format0.0)]);
            let choice = choose(&data, 0).unwrap();
            for (c, code) in mapped {
                assert_eq!(glyph(&data, &choice, c.into()), Some(code), "{c}");
            }
            // Each has the letters of one, and none of the other's.
            let other = if language == 0 { 'Ğ' } else { '⁄' };
            assert_eq!(glyph(&data, &choice, other.into()), None);
            assert_coverage_agrees(&data, 0, u16::MAX);
        }
    }

    #[test]
    fn maps_symbol_codes_by_the_arabic_font_pages() {
        // Glyphs 1 and 2 at the codes the Simplified page keeps the space
        // and alef at, 3 and 4 at the Traditional page's, and 5 at a
        // space's in the Symbol encoding.
        let data = cmap(&[(
            3,
            0,
            format4(&[
                (0xf020, 0xf020, 0, &[5]),
                (0xf120, 0xf120, 0, &[1]),
                (0xf141, 0xf141, 0, &[2]),
                (0xf220, 0xf220, 0, &[3]),
                (0xf241, 0xf241, 0, &[4]),
            ]),
        )]);
        for (page, space, alef) in [
            (0, Some(5), None),
            (0xb200, Some(1), Some(2)),
            (0xb300, Some(3), Some(4)),
            // Another page's codes are not known.
            (0xb100, None, None),
        ] {
            let choice = choose(&data, page).unwrap();
            assert!(private_codes(choice.subtable.unwrap().2).is_sorted());
            assert_eq!(glyph(&data, &choice, 0x20), space, "{page:x}");
            assert_eq!(glyph(&data, &choice, 0x627), alef, "{page:x}");
            // A code itself maps under each.
            assert_eq!(glyph(&data, &choice, 0xf141), Some(2), "{page:x}");
            assert_coverage_agrees(&data, page, 4);
        }
        // The page is that of a 3/0 subtable only.
        let data = cmap(&[(3, 1, format4(&[(0xf120, 0xf120, 0, &[1])]))]);
        assert_eq!(glyph(&data, &choose(&data, 0xb200).unwrap(), 0x20), None);
    }

    #[test]
    fn maps_trimmed_formats() {
        let mut format6 = Bytes::default();
        format6
            .u16(6)
            .u16(16)
            .u16(0)
            .u16(0x30)
            .u16(3)
            .u16(5)
            .u16(6)
            .u16(7);
        let mut format10 = Bytes::default();
        format10
            .u16(10)
            .u16(0)
            .u32(26)
            .u32(0)
            .u32(0x10000)
            .u32(2)
            .u16(8)
            .u16(9);
        let data = cmap(&[(0, 3, format6.0), (0, 4, format10.0)]);
        let six = Choice {
            subtable: Some((20, 6, Encoding::Unicode)),
            variations: None,
        };
        assert_eq!(glyph(&data, &six, 0x31), Some(6));
        assert_eq!(glyph(&data, &six, 0x33), None);
        let choice = choose(&data, 0).unwrap();
        assert_eq!(choice.subtable.map(|s| s.1), Some(10));
        assert_eq!(glyph(&data, &choice, 0x10001), Some(9));
        assert_eq!(glyph(&data, &choice, 0x10002), None);
    }

    /// Checks that [`coverage`] reports exactly the characters [`glyph`]
    /// maps below `glyph_count`. O(0x110000 × log s).
    fn assert_coverage_agrees(data: &[u8], font_page: u16, glyph_count: u16) {
        let choice = choose(data, font_page).unwrap();
        let mut covered = vec![false; 0x11_0000];
        coverage(data, &choice, glyph_count, |first, last| {
            assert!(first <= last && last <= 0x10_ffff);
            covered[first as usize..=last as usize].fill(true);
        });
        for c in 0..0x11_0000u32 {
            let mapped = glyph(data, &choice, c).is_some_and(|g| g < glyph_count);
            assert_eq!(covered[c as usize], mapped, "U+{c:04X}");
        }
    }

    #[test]
    fn coverage_lists_what_glyph_maps() {
        let segments = format4(&[(0x20, 0x7e, -29, &[]), (0xe0, 0xe2, 0, &[7, 0, 9])]);
        assert_coverage_agrees(&cmap(&[(3, 1, segments.clone())]), 0, 0x60);
        // Consecutive codes come as one range.
        let data = cmap(&[(3, 1, segments.clone())]);
        let mut ranges = Vec::new();
        coverage(&data, &choose(&data, 0).unwrap(), 0x60, |first, last| {
            ranges.push((first, last));
        });
        assert_eq!(ranges, [(0x20, 0x7c), (0xe0, 0xe0), (0xe2, 0xe2)]);
        // A glyph array cut short ends the walk at its first missing entry.
        let mut data = cmap(&[(3, 1, format4(&[(0x41, 0x44, 0, &[5, 6, 7, 8])]))]);
        data.truncate(data.len() - 3);
        let mut ranges = Vec::new();
        coverage(&data, &choose(&data, 0).unwrap(), 9, |first, last| {
            ranges.push((first, last));
        });
        assert_eq!(ranges, [(0x41, 0x42)]);
        // A glyph count of 9 drops glyph 9 and those of 0x5d–0x7e.
        assert_coverage_agrees(&cmap(&[(3, 1, segments)]), 0, 9);
        let groups = format12(&[(0, 5, 0), (0x41, 0x43, 5), (0x1f600, 0x1f6ff, 100)], 12);
        assert_coverage_agrees(&cmap(&[(3, 10, groups.clone())]), 0, 200);
        assert_coverage_agrees(&cmap(&[(3, 10, groups)]), 0, 7);
        let constant = format12(&[(0x100, 0x1ff, 3), (0x300, 0x301, 0)], 13);
        assert_coverage_agrees(&cmap(&[(0, 4, constant)]), 0, 4);
        // A segment whose glyphs wrap past 65.535 to 0 and on.
        let wrapping = format4(&[(0x10, 0x30, -0x20, &[]), (0x31, 0x40, 0x20, &[])]);
        assert_coverage_agrees(&cmap(&[(3, 1, wrapping.clone())]), 0, u16::MAX);
        assert_coverage_agrees(&cmap(&[(3, 1, wrapping)]), 0, 0x18);
        let symbol = format4(&[(0x2000, 0x2000, 1, &[]), (0xf041, 0xf043, 0x10, &[])]);
        assert_coverage_agrees(&cmap(&[(3, 0, symbol)]), 0, u16::MAX);
        let mut format0 = Bytes::default();
        format0.u16(0).u16(262).u16(0);
        let mut glyphs = [0u8; 256];
        glyphs[0x41] = 3;
        glyphs[0x8e] = 4;
        format0.bytes(&glyphs);
        assert_coverage_agrees(&cmap(&[(1, 0, format0.0.clone())]), 0, 5);
        assert_coverage_agrees(&cmap(&[(1, 1, format0.0)]), 0, 5);
        for (platform, encoding) in [(3, 1), (3, 0), (1, 0), (1, 1)] {
            let data = cmap(&[(platform, encoding, shift_jis())]);
            assert_coverage_agrees(&data, 0, 7);
        }
        // Overlapping groups are walked once each past the earlier end.
        let overlapping = format12(&[(0, 0x10_ffff, 1), (0, 0x10_ffff, 1)], 13);
        let data = cmap(&[(3, 10, overlapping)]);
        let mut total = 0u64;
        coverage(&data, &choose(&data, 0).unwrap(), 2, |first, last| {
            total += u64::from(last - first + 1);
        });
        assert_eq!(total, 0x11_0000);
    }

    #[test]
    fn finds_variation_sequences() {
        let mut format14 = Bytes::default();
        // Two selectors: FE0E with a default range, FE0F with a mapping.
        format14.u16(14).u32(0).u32(2);
        format14.u24(0xfe0e).u32(32).u32(0);
        format14.u24(0xfe0f).u32(0).u32(40);
        format14.u32(1).u24(0x2600).u8(4);
        format14.u32(2).u24(0x2603).u16(77).u24(0x2605).u16(78);
        let data = cmap(&[
            (3, 1, format4(&[(0x2600, 0x2605, 0, &[])])),
            (0, 5, format14.0),
        ]);
        let choice = choose(&data, 0).unwrap();
        assert_eq!(variant(&data, &choice, 0x2604, 0xfe0e), Variant::Default);
        assert_eq!(variant(&data, &choice, 0x2605, 0xfe0e), Variant::NotFound);
        assert_eq!(variant(&data, &choice, 0x2605, 0xfe0f), Variant::Glyph(78));
        assert_eq!(variant(&data, &choice, 0x2604, 0xfe0f), Variant::NotFound);
        assert_eq!(variant(&data, &choice, 0x2603, 0xfe00), Variant::NotFound);
    }
}
