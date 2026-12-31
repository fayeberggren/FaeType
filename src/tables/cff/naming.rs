//! What a `CFF ` table says of its glyphs beside their outlines (Adobe TN
//! 5176, sections 9 to 13 and 18): the charset, by which each glyph has a
//! name, or a CID in a CID-keyed font; the built-in encoding, by which codes
//! reach glyphs; and the Top DICT's matrices and bounding box, which give a
//! font without a wrapper its metrics. Each is read when it is asked for, and
//! nothing of it is kept but the glyphs that `seac` composes from.
//!
//! What a broken font cuts short is read as far as it goes: the glyphs past
//! the end of a charset have no name and no CID, and the codes past the end
//! of an encoding no glyph.

use std::sync::OnceLock;

use super::super::{Error, Reader, Result, u16_at};
use super::{Cff, Index, entries, first, first_font, leading, offset, op};
use crate::geometry::{Affine, multiply};
use crate::tables::glyph_names::{MAX_NAME, find_static, sort_indices};

/// The glyph of each SID that Standard Encoding uses, 0 to 149, and 0 for
/// one no glyph has, kept from the first `seac` on. Any two are equal, as
/// the table decides what they hold.
#[derive(Clone, Debug, Default)]
pub(super) struct StandardGlyphs(OnceLock<Box<[u16]>>);

impl PartialEq for StandardGlyphs {
    fn eq(&self, _: &StandardGlyphs) -> bool {
        true
    }
}

/// The Top DICT's fields that outlines do not need.
#[derive(Default)]
pub(crate) struct Top {
    strings: Index,
    /// A CID-keyed font's registry and ordering, as SIDs, and its supplement.
    collection: Option<[f64; 3]>,
    /// The encoding's offset, 0 and 1 for the predefined ones.
    encoding: usize,
    pub bounds: Option<[f64; 4]>,
    matrix: Option<Affine>,
    /// The offset of the Font DICTs of a CID-keyed font.
    fd_array: Option<usize>,
}

impl Top {
    /// The FontMatrix of a font that gives none.
    pub const MATRIX: Affine = [0.001, 0.0, 0.0, 0.001, 0.0, 0.0];

    /// The fields in the `CFF ` table `data`. O(d) for the d bytes of its
    /// Top DICT.
    pub fn read(data: &[u8]) -> Result<Top> {
        let (fields, strings, _) = first_font(data)?;
        let mut top = Top {
            strings,
            ..Top::default()
        };
        for (op, operands) in entries(fields) {
            match op {
                op::ROS => top.collection = leading(operands),
                op::ENCODING => top.encoding = offset(first(operands)).unwrap_or_default(),
                op::FONT_BBOX => top.bounds = leading(operands),
                op::FONT_MATRIX => top.matrix = leading(operands),
                op::FD_ARRAY => top.fd_array = Some(offset(first(operands))?),
                _ => {}
            }
        }
        Ok(top)
    }

    /// The matrix from the charstrings of each of the table's fonts, one for
    /// each, to a text space of 1 em: a CID-keyed font's own and
    /// then the Top DICT's, either alone where the other is not given, and
    /// 0,001 where neither is. O(d) for the d bytes of the Font DICTs.
    pub fn matrices(&self, data: &[u8]) -> Vec<Affine> {
        let mut own = vec![None];
        if let Some(at) = self.fd_array
            && let Ok((fonts, _)) = Index::parse(data, at, false)
            && fonts.count > 0
        {
            own = (0..fonts.count)
                .map(|font| {
                    let mut fields = entries(fonts.get(data, font).ok()?);
                    leading(fields.find(|&(op, _)| op == op::FONT_MATRIX)?.1)
                })
                .collect();
        }
        own.into_iter()
            .map(|own| match (self.matrix, own) {
                (Some(top), Some(own)) => multiply(&top, &own),
                (top, own) => top.or(own).unwrap_or(Top::MATRIX),
            })
            .collect()
    }

    /// The table's strings, by SID, empty for one it lacks or that is over
    /// [`MAX_NAME`]. O(1).
    fn strings<'a>(&self, data: &'a [u8]) -> impl Fn(u16) -> &'a [u8] + use<'a> {
        let own = self.strings;
        move |sid| string_by_sid(data, own, sid)
    }

    /// Reads the FontMatrix entries of a bare CFF table without allocating
    /// when all fonts share the default upright matrix (0,001). O(d) for the
    /// d bytes of the Font DICTs.
    pub(crate) fn bare_matrices(&self, data: &[u8]) -> Option<Vec<Affine>> {
        if let Some(at) = self.fd_array
            && let Ok((fonts, _)) = Index::parse(data, at, false)
            && fonts.count > 0
        {
            let mut any_custom = self.matrix.is_some();
            if !any_custom {
                for font in 0..fonts.count {
                    if let Ok(dict) = fonts.get(data, font)
                        && entries(dict).any(|(op, _)| op == op::FONT_MATRIX)
                    {
                        any_custom = true;
                        break;
                    }
                }
            }
            if !any_custom {
                return None;
            }
            return Some(self.matrices(data));
        }
        self.matrix.map(|m| vec![m])
    }
}

/// The string for `sid` from `STANDARD_NAMES` or the `strings` INDEX of `data`,
/// empty when absent or longer than [`MAX_NAME`]. O(1).
#[inline]
pub(crate) fn string_by_sid(data: &[u8], strings: Index, sid: u16) -> &[u8] {
    if let Some(&standard) = STANDARD_NAMES.get(usize::from(sid)) {
        return standard;
    }
    let index = u32::from(sid) - STANDARD_NAMES.len() as u32;
    let string = strings.get(data, index).unwrap_or_default();
    if string.len() <= MAX_NAME {
        string
    } else {
        &[]
    }
}

/// Binary searches [`STANDARD_NAMES`] via [`STANDARD_SORTED`] for `name`.
/// O(log 391).
#[inline]
pub(crate) fn find_standard_sid(name: &[u8]) -> Option<u16> {
    find_static(&STANDARD_NAMES, &STANDARD_SORTED, name)
}

/// Zero-allocation header + Top DICT scan returning `(glyph_count, charset,
/// strings)` for a name-keyed `CFF ` table. `None` for CID-keyed, CFF2, or
/// malformed tables. O(d) for the Top DICT bytes.
pub(crate) fn naming_header(data: &[u8]) -> Option<(u16, u32, Index)> {
    let &[1, _, ..] = data else {
        return None;
    };
    let (top, strings, _) = first_font(data).ok()?;
    let (mut charstrings_at, mut charset, mut cid) = (None, 0u32, false);
    for (op, operands) in entries(top) {
        match op {
            op::CHAR_STRINGS => charstrings_at = Some(offset(first(operands)).ok()?),
            op::CHARSET => charset = offset(first(operands)).ok()? as u32,
            op::ROS => cid = true,
            op::CHARSTRING_TYPE if first(operands) != 2.0 => return None,
            _ => {}
        }
    }
    if cid {
        return None;
    }
    let (charstrings, _) = Index::parse(data, charstrings_at?, false).ok()?;
    if charstrings.count == 0 {
        return None;
    }
    Some((charstrings.count as u16, charset, strings))
}

/// Zero-allocation built-in encoding lookup for a `CFF ` table. Returns `None`
/// for CID-keyed, CFF2, or malformed tables. Uses a stack `[u16; 391]` for
/// predefined encodings and a stack `[(u8, u16); 255]` for supplements.
/// O(g) for g glyphs (O(1) for custom encodings without supplements).
pub(crate) fn encoding_of(data: &[u8]) -> Option<[u16; 256]> {
    let &[1, _, ..] = data else {
        return None;
    };
    let (top, _, _) = first_font(data).ok()?;
    let (mut charstrings_at, mut charset, mut encoding, mut cid) = (None, 0u32, 0usize, false);
    for (op, operands) in entries(top) {
        match op {
            op::CHAR_STRINGS => charstrings_at = Some(offset(first(operands)).ok()?),
            op::CHARSET => charset = offset(first(operands)).ok()? as u32,
            op::ENCODING => encoding = offset(first(operands)).unwrap_or_default(),
            op::ROS => cid = true,
            op::CHARSTRING_TYPE if first(operands) != 2.0 => return None,
            _ => {}
        }
    }
    if cid {
        return None;
    }
    let (charstrings, _) = Index::parse(data, charstrings_at?, false).ok()?;
    if charstrings.count == 0 {
        return None;
    }
    Some(read_encoding_for(
        data,
        charstrings.count as u16,
        charset,
        encoding,
    ))
}

/// Zero-allocation header + Top DICT scan for [`Cff::cids`]. O(g) for g glyphs.
pub(crate) fn cids_of(data: &[u8]) -> Option<Cids> {
    let &[1, _, ..] = data else {
        return None;
    };
    let (top, strings, _) = first_font(data).ok()?;
    let (mut charstrings_at, mut charset, mut collection) = (None, 0u32, None);
    for (op, operands) in entries(top) {
        match op {
            op::CHAR_STRINGS => charstrings_at = Some(offset(first(operands)).ok()?),
            op::CHARSET => charset = offset(first(operands)).ok()? as u32,
            op::ROS => collection = leading(operands),
            op::CHARSTRING_TYPE if first(operands) != 2.0 => return None,
            _ => {}
        }
    }
    let collection: [f64; 3] = collection?;
    let (charstrings, _) = Index::parse(data, charstrings_at?, false).ok()?;
    if charstrings.count == 0 {
        return None;
    }
    let string = |sid| string_by_sid(data, strings, sid);
    let [registry, ordering, supplement] = collection;
    Some(Cids {
        registry: string(registry as u16).to_vec(),
        ordering: string(ordering as u16).to_vec(),
        supplement: supplement as u32,
        map: CidMap::parse(data, charstrings.count as u16, charset),
    })
}

/// Computes the 256-entry built-in encoding without heap allocations.
/// Predefined encodings only touch SIDs `0..=378` (`< 391`).
fn read_encoding_for(data: &[u8], count: u16, charset: u32, encoding: usize) -> [u16; 256] {
    let mut codes = [0u16; 256];
    let predefined = match encoding {
        0 => STANDARD_ENCODING,
        1 => EXPERT_ENCODING,
        at => {
            let _ = read_encoding_stack(data, at, count, charset, false, &mut codes);
            return codes;
        }
    };
    let mut first_glyphs = [0u16; 391];
    fill_standard_sids(data, count, charset, &mut first_glyphs);
    for (code, slot) in (0..=u8::MAX).zip(&mut codes) {
        *slot = first_glyphs[usize::from(encoded_sid(predefined, code))];
    }
    codes
}

/// Fills `first_glyphs[sid]` (for `1 <= sid < 391`) with the first glyph ID
/// carrying that SID, skipping entire format 1/2/predefined ranges whose SIDs
/// start at or above `first_glyphs.len()`. O(r + min(g, 391)) for r ranges.
fn fill_standard_sids(data: &[u8], count: u16, charset: u32, first_glyphs: &mut [u16; 391]) {
    if count <= 1 {
        return;
    }
    let total = usize::from(count);
    let mut glyph = 1usize;
    let predefined: &[(u16, u16)] = match charset {
        0 => ISO_ADOBE,
        1 => EXPERT,
        2 => EXPERT_SUBSET,
        at => {
            let Ok(mut reader) = Reader::at(data, at as usize) else {
                return;
            };
            let Ok(format) = reader.u8() else {
                return;
            };
            while glyph < total {
                let Ok(first) = reader.u16() else {
                    return;
                };
                let left = match format {
                    0 => 0usize,
                    1 => match reader.u8() {
                        Ok(n) => usize::from(n),
                        Err(_) => return,
                    },
                    2 => match reader.u16() {
                        Ok(n) => usize::from(n),
                        Err(_) => return,
                    },
                    _ => return,
                };
                let range_len = left + 1;
                let end = glyph.saturating_add(range_len).min(total);
                let first_u = usize::from(first);
                if first_u < first_glyphs.len() {
                    let take = (first_glyphs.len() - first_u).min(end - glyph);
                    let start_offset = if first_u == 0 { 1 } else { 0 };
                    for k in start_offset..take {
                        let slot = &mut first_glyphs[first_u + k];
                        if *slot == 0 {
                            *slot = (glyph + k) as u16;
                        }
                    }
                }
                glyph = end;
            }
            return;
        }
    };
    for &(first, last) in predefined {
        if glyph >= total {
            break;
        }
        let range_len = usize::from(last - first) + 1;
        let end = glyph.saturating_add(range_len).min(total);
        let first_u = usize::from(first);
        if first_u < first_glyphs.len() {
            let take = (first_glyphs.len() - first_u).min(end - glyph);
            let start_offset = if first_u == 0 { 1 } else { 0 };
            for k in start_offset..take {
                let slot = &mut first_glyphs[first_u + k];
                if *slot == 0 {
                    *slot = (glyph + k) as u16;
                }
            }
        }
        glyph = end;
    }
}

/// Reads a custom encoding (format 0/1 with optional supplement) into `codes`
/// using only stack memory. O(1) without a supplement, else O(g) for g glyphs.
fn read_encoding_stack(
    data: &[u8],
    at: usize,
    count: u16,
    charset: u32,
    cid: bool,
    codes: &mut [u16; 256],
) -> Result<()> {
    let mut reader = Reader::at(data, at)?;
    let format = reader.u8()?;
    let mut glyphs = 1..u32::from(count);
    for _ in 0..reader.u8()? {
        let first = usize::from(reader.u8()?);
        let left = match format & 0x7f {
            0 => 0,
            1 => reader.u8()?.into(),
            _ => return Err(Error::Malformed("encoding format")),
        };
        for (code, glyph) in (first..=first + left).zip(&mut glyphs) {
            if let Some(slot) = codes.get_mut(code) {
                *slot = glyph as u16;
            }
        }
    }
    if format & 0x80 == 0 {
        return Ok(());
    }
    let sup_count = usize::from(reader.u8()?);
    let mut sup = [(0u8, 0u16); 255];
    let mut read_count = 0usize;
    for slot in &mut sup[..sup_count] {
        let (Ok(code), Ok(sid)) = (reader.u8(), reader.u16()) else {
            break;
        };
        *slot = (code, sid);
        read_count += 1;
    }
    let sup = &sup[..read_count];
    if sup.is_empty() {
        return Ok(());
    }
    let mut resolved = [0u16; 255];
    let mut left = sup.iter().filter(|&&(_, sid)| sid != 0).count();
    if left > 0 {
        for_each_charset_cid(data, count, charset, cid, |glyph, sid| {
            if glyph == 0 {
                return true;
            }
            for (i, &(_, want)) in sup.iter().enumerate() {
                if want == sid && resolved[i] == 0 {
                    resolved[i] = glyph;
                    left -= 1;
                }
            }
            left > 0
        });
    }
    for (i, &(code, _)) in sup.iter().enumerate() {
        codes[usize::from(code)] = resolved[i];
    }
    Ok(())
}

/// Calls `f(glyph, id)` for every glyph in the charset, stopping early when
/// `f` returns `false`. O(g) worst case, O(1) heap.
pub(crate) fn for_each_charset(
    data: &[u8],
    count: u16,
    charset: u32,
    f: impl FnMut(u16, u16) -> bool,
) {
    for_each_charset_cid(data, count, charset, false, f);
}

/// Calls `f(glyph, id)` for every glyph in the charset (handling CID-keyed
/// predefined fallback where glyph index == CID). O(g) worst case, 0 heap.
fn for_each_charset_cid(
    data: &[u8],
    count: u16,
    charset: u32,
    cid: bool,
    mut f: impl FnMut(u16, u16) -> bool,
) {
    if count == 0 || !f(0, 0) {
        return;
    }
    let total = usize::from(count);
    let mut glyph = 1usize;
    let predefined: &[(u16, u16)] = match charset {
        0..=2 if cid => &[(1, u16::MAX)],
        0 => ISO_ADOBE,
        1 => EXPERT,
        2 => EXPERT_SUBSET,
        at => {
            let Ok(mut reader) = Reader::at(data, at as usize) else {
                return;
            };
            let Ok(format) = reader.u8() else {
                return;
            };
            while glyph < total {
                let Ok(first) = reader.u16() else {
                    return;
                };
                let left = match format {
                    0 => 0usize,
                    1 => match reader.u8() {
                        Ok(n) => usize::from(n),
                        Err(_) => return,
                    },
                    2 => match reader.u16() {
                        Ok(n) => usize::from(n),
                        Err(_) => return,
                    },
                    _ => return,
                };
                let end = glyph.saturating_add(left + 1).min(total);
                let mut id = first;
                while glyph < end {
                    if !f(glyph as u16, id) {
                        return;
                    }
                    glyph += 1;
                    id = id.saturating_add(1);
                }
            }
            return;
        }
    };
    for &(first, last) in predefined {
        if glyph >= total {
            break;
        }
        let len = usize::from(last - first) + 1;
        let end = glyph.saturating_add(len).min(total);
        let mut id = first;
        while glyph < end {
            if !f(glyph as u16, id) {
                return;
            }
            glyph += 1;
            id = id.saturating_add(1);
        }
    }
}

/// Zero-allocation lookup of the SID for `glyph` in a name-keyed charset.
/// O(1) for format 0 and predefined charsets; O(r) for r ranges in format 1/2.
pub(crate) fn charset_id_at(data: &[u8], count: u16, charset: u32, target: u16) -> Option<u16> {
    if target >= count {
        return None;
    }
    if target == 0 {
        return Some(0);
    }
    let predefined: &[(u16, u16)] = match charset {
        0 => ISO_ADOBE,
        1 => EXPERT,
        2 => EXPERT_SUBSET,
        at => {
            let at = at as usize;
            let format = *data.get(at)?;
            match format {
                0 => return u16_at(data, at + 1 + 2 * usize::from(target - 1)).ok(),
                1 | 2 => {
                    let stride = if format == 1 { 3 } else { 4 };
                    let mut pos = at + 1;
                    let mut glyph = 1usize;
                    let tgt = usize::from(target);
                    while glyph < usize::from(count) {
                        let first = u16_at(data, pos).ok()?;
                        let left = if format == 1 {
                            usize::from(*data.get(pos + 2)?)
                        } else {
                            usize::from(u16_at(data, pos + 2).ok()?)
                        };
                        let end = glyph.saturating_add(left + 1);
                        if tgt < end {
                            return Some(first.saturating_add((tgt - glyph) as u16));
                        }
                        glyph = end;
                        pos += stride;
                    }
                    return None;
                }
                _ => return None,
            }
        }
    };
    let mut glyph = 1usize;
    let tgt = usize::from(target);
    for &(first, last) in predefined {
        let len = usize::from(last - first) + 1;
        if tgt < glyph + len {
            return Some(first + (tgt - glyph) as u16);
        }
        glyph += len;
    }
    None
}

/// Zero-allocation lookup of the first glyph having SID `target`. O(g) worst
/// case, O(r) for format 1/2/predefined.
pub(crate) fn charset_glyph_of(data: &[u8], count: u16, charset: u32, target: u16) -> Option<u16> {
    if count == 0 {
        return None;
    }
    if target == 0 {
        return Some(0);
    }
    let total = usize::from(count);
    let predefined: &[(u16, u16)] = match charset {
        0 => ISO_ADOBE,
        1 => EXPERT,
        2 => EXPERT_SUBSET,
        at => {
            let at = at as usize;
            let format = *data.get(at)?;
            match format {
                0 => {
                    let max_bytes = 2 * (total - 1);
                    let bytes = data.get(at + 1..)?;
                    let bytes = &bytes[..bytes.len().min(max_bytes)];
                    let needle = target.to_be_bytes();
                    return bytes
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .position(|&p| p == needle)
                        .map(|i| (i + 1) as u16);
                }
                1 | 2 => {
                    let stride = if format == 1 { 3 } else { 4 };
                    let mut pos = at + 1;
                    let mut glyph = 1usize;
                    while glyph < total {
                        let first = u16_at(data, pos).ok()?;
                        let left = if format == 1 {
                            usize::from(*data.get(pos + 2)?)
                        } else {
                            usize::from(u16_at(data, pos + 2).ok()?)
                        };
                        let end = first.saturating_add(left as u16);
                        if target >= first && target <= end {
                            let found = glyph.saturating_add(usize::from(target - first));
                            return (found < total).then_some(found as u16);
                        }
                        glyph = glyph.saturating_add(left + 1);
                        pos += stride;
                    }
                    return None;
                }
                _ => return None,
            }
        }
    };
    let mut glyph = 1usize;
    for &(first, last) in predefined {
        if glyph >= total {
            break;
        }
        if target >= first && target <= last {
            let found = glyph + usize::from(target - first);
            return (found < total).then_some(found as u16);
        }
        glyph += usize::from(last - first) + 1;
    }
    None
}

/// Compact parsed representation of a CFF charset for O(log r) `id_of` lookups
/// without expanding 65.535-glyph ranges into a dense `Vec<u16>`.
#[derive(Clone, Debug)]
pub(crate) struct CharsetRuns {
    /// Logical number of glyphs covered by the charset (including glyph 0).
    covered: u16,
    /// Either a flat format-0 array of SIDs (starting at glyph 1) or
    /// prefix-summed `(first_glyph, first_id, count)` runs.
    kind: CharsetKind,
}

#[derive(Clone, Debug)]
enum CharsetKind {
    List(Box<[u16]>),
    Runs(Box<[(u16, u16, u16)]>),
}

impl CharsetRuns {
    /// Parses the charset at `charset` into a compact range list. O(r) for r
    /// ranges in format 1/2/predefined, or O(g) for format 0.
    pub(crate) fn parse(data: &[u8], count: u16, charset: u32) -> CharsetRuns {
        Self::parse_cid(data, count, charset, false)
    }

    fn parse_cid(data: &[u8], count: u16, charset: u32, cid: bool) -> CharsetRuns {
        if count == 0 {
            return CharsetRuns {
                covered: 0,
                kind: CharsetKind::Runs(Box::new([])),
            };
        }
        let total = usize::from(count);
        let predefined: &[(u16, u16)] = match charset {
            0..=2 if cid => &[(1, u16::MAX)],
            0 => ISO_ADOBE,
            1 => EXPERT,
            2 => EXPERT_SUBSET,
            at => {
                let Ok(mut reader) = Reader::at(data, at as usize) else {
                    return CharsetRuns {
                        covered: 1,
                        kind: CharsetKind::Runs(Box::new([])),
                    };
                };
                let Ok(format) = reader.u8() else {
                    return CharsetRuns {
                        covered: 1,
                        kind: CharsetKind::Runs(Box::new([])),
                    };
                };
                if format == 0 {
                    let mut list = Vec::new();
                    let need = total - 1;
                    while list.len() < need {
                        let Ok(id) = reader.u16() else {
                            break;
                        };
                        list.push(id);
                    }
                    let covered = (list.len() + 1) as u16;
                    return CharsetRuns {
                        covered,
                        kind: CharsetKind::List(list.into_boxed_slice()),
                    };
                }
                if format != 1 && format != 2 {
                    return CharsetRuns {
                        covered: 1,
                        kind: CharsetKind::Runs(Box::new([])),
                    };
                }
                let mut runs = Vec::new();
                let mut glyph = 1usize;
                while glyph < total {
                    let Ok(first) = reader.u16() else {
                        break;
                    };
                    let left = match format {
                        1 => match reader.u8() {
                            Ok(n) => usize::from(n),
                            Err(_) => break,
                        },
                        _ => match reader.u16() {
                            Ok(n) => usize::from(n),
                            Err(_) => break,
                        },
                    };
                    let take = (left + 1).min(total - glyph);
                    // Handle saturating_add at u16::MAX by splitting off the tail.
                    let room = usize::from(u16::MAX - first) + 1;
                    if take <= room {
                        runs.push((glyph as u16, first, take as u16));
                    } else {
                        runs.push((glyph as u16, first, room as u16));
                        runs.push(((glyph + room) as u16, u16::MAX, (take - room) as u16));
                    }
                    glyph += take;
                }
                return CharsetRuns {
                    covered: glyph as u16,
                    kind: CharsetKind::Runs(runs.into_boxed_slice()),
                };
            }
        };
        let mut runs = Vec::new();
        let mut glyph = 1usize;
        for &(first, last) in predefined {
            if glyph >= total {
                break;
            }
            let len = (usize::from(last - first) + 1).min(total - glyph);
            runs.push((glyph as u16, first, len as u16));
            glyph += len;
        }
        CharsetRuns {
            covered: glyph as u16,
            kind: CharsetKind::Runs(runs.into_boxed_slice()),
        }
    }

    /// The SID/CID of `glyph`, `None` past the charset's end. O(log r) for
    /// format 1/2/predefined, O(1) for format 0.
    #[inline]
    pub(crate) fn id_of(&self, glyph: u16) -> Option<u16> {
        if glyph >= self.covered {
            return None;
        }
        if glyph == 0 {
            return Some(0);
        }
        match &self.kind {
            CharsetKind::List(ids) => ids.get(usize::from(glyph - 1)).copied(),
            CharsetKind::Runs(runs) => {
                let idx = runs.partition_point(|&(first_g, _, _)| first_g <= glyph);
                let (first_g, first_id, _) = *runs.get(idx.checked_sub(1)?)?;
                Some(first_id.saturating_add(glyph - first_g))
            }
        }
    }

    /// The first glyph having SID/CID `target`. O(r) for format 1/2/predefined,
    /// O(g) for format 0.
    #[inline]
    pub(crate) fn glyph_of(&self, target: u16) -> Option<u16> {
        if self.covered == 0 {
            return None;
        }
        if target == 0 {
            return Some(0);
        }
        match &self.kind {
            CharsetKind::List(ids) => ids
                .iter()
                .position(|&id| id == target)
                .map(|i| (i + 1) as u16),
            CharsetKind::Runs(runs) => runs.iter().find_map(|&(first_g, first_id, count)| {
                let last_id = first_id.saturating_add(count - 1);
                if target >= first_id && target <= last_id {
                    let g = first_g + (target - first_id);
                    (g < self.covered).then_some(g)
                } else {
                    None
                }
            }),
        }
    }
}

/// Compact CID <-> glyph mapping stored as sorted/prefix-summed runs rather
/// than two 128 KiB arrays.
#[derive(Clone, Debug)]
struct CidMap {
    runs: CharsetRuns,
    /// Sorted by `(first_cid, first_glyph)` for O(log r) `glyph(cid)` lookup.
    by_cid: Box<[(u16, u16, u16)]>,
    /// Whether any two runs in `by_cid` overlap in CID space.
    overlapping: bool,
}

impl CidMap {
    fn parse(data: &[u8], count: u16, charset: u32) -> CidMap {
        let runs = CharsetRuns::parse_cid(data, count, charset, true);
        let mut by_cid: Vec<(u16, u16, u16)> = match &runs.kind {
            CharsetKind::Runs(r) => r.iter().map(|&(fg, fc, c)| (fc, fg, c)).collect(),
            CharsetKind::List(ids) => {
                // Compress contiguous ascending runs for fast binary search.
                let mut out: Vec<(u16, u16, u16)> = Vec::new();
                for (i, &id) in ids.iter().enumerate() {
                    let g = (i + 1) as u16;
                    if let Some((fc, fg, c)) = out.last_mut()
                        && *fg + *c == g
                        && fc.checked_add(*c) == Some(id)
                    {
                        *c += 1;
                    } else {
                        out.push((id, g, 1));
                    }
                }
                out
            }
        };
        by_cid.sort_unstable_by_key(|&(fc, fg, _)| (fc, fg));
        let mut overlapping = false;
        let mut prev_end: Option<u16> = None;
        for &(fc, _, count) in &by_cid {
            if let Some(pe) = prev_end
                && fc <= pe
            {
                overlapping = true;
            }
            let last = fc.saturating_add(count - 1);
            prev_end = Some(prev_end.map_or(last, |pe| pe.max(last)));
        }
        CidMap {
            runs,
            by_cid: by_cid.into_boxed_slice(),
            overlapping,
        }
    }

    #[inline]
    fn cid(&self, glyph: u16) -> Option<u16> {
        self.runs.id_of(glyph)
    }

    fn glyph(&self, cid: u16) -> Option<u16> {
        if self.runs.covered == 0 {
            return None;
        }
        if cid == 0 {
            return Some(0);
        }
        // Only runs with first_cid <= cid can contain `cid`.
        let end = self.by_cid.partition_point(|&(fc, _, _)| fc <= cid);
        if end == 0 {
            return None;
        }
        if !self.overlapping {
            let (fc, fg, count) = self.by_cid[end - 1];
            let last = fc.saturating_add(count - 1);
            return (cid <= last).then_some(fg + (cid - fc));
        }
        let mut best: Option<u16> = None;
        for &(fc, fg, count) in &self.by_cid[..end] {
            let last = fc.saturating_add(count - 1);
            if cid <= last {
                let g = fg + (cid - fc);
                best = Some(best.map_or(g, |b| b.min(g)));
            }
        }
        best
    }
}

impl PartialEq for CidMap {
    fn eq(&self, other: &Self) -> bool {
        if self.runs.covered != other.runs.covered {
            return false;
        }
        match (&self.runs.kind, &other.runs.kind) {
            (CharsetKind::List(a), CharsetKind::List(b)) => a == b,
            (CharsetKind::Runs(a), CharsetKind::Runs(b)) if a == b => true,
            _ => (0..self.runs.covered).all(|g| self.cid(g) == other.cid(g)),
        }
    }
}

impl Eq for CidMap {}

/// The glyphs of a CID-keyed font by CID, the numbers that a character
/// collection such as Adobe-Japan1 gives its characters.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cids {
    /// Who the collection is from, such as `Adobe`.
    pub registry: Vec<u8>,
    /// Its name there, such as `Japan1`, or `Identity` for none.
    pub ordering: Vec<u8>,
    /// How far the collection had grown.
    pub supplement: u32,
    map: CidMap,
}

impl Cids {
    /// The glyph of `cid`, the first of several, `None` for a CID that the
    /// font does not have. O(log r) for disjoint charset runs, else O(r).
    pub fn glyph(&self, cid: u16) -> Option<u16> {
        self.map.glyph(cid)
    }

    /// The CID of `glyph`, `None` for a glyph past the charset's end. O(log r)
    /// for r charset runs, O(1) for format 0.
    pub fn cid(&self, glyph: u16) -> Option<u16> {
        self.map.cid(glyph)
    }
}

impl Cff {
    /// The SID of each glyph, or its CID in a CID-keyed font, from glyph 0
    /// on, as far as the charset goes. A CID-keyed font with a predefined
    /// charset, which TN 5176 does not allow, has each glyph's number as its
    /// CID, as a complete one does. O(g) for g glyphs.
    fn charset(&self, data: &[u8]) -> Vec<u16> {
        let count = self.charstrings.count as usize;
        let mut ids = Vec::with_capacity(count);
        for_each_charset_cid(
            data,
            self.charstrings.count as u16,
            self.charset,
            self.cid,
            |_, id| {
                ids.push(id);
                true
            },
        );
        ids
    }

    /// Parses a bare `CFF ` table and its Top DICT fields in a single pass
    /// over the header, INDEXes, and Top DICT (zero heap allocations).
    /// O(d) for the d bytes of the Top DICT.
    pub(crate) fn parse_bare(data: &[u8]) -> Result<(Cff, Top)> {
        let &[1, _minor, ..] = data else {
            return if data.len() < 4 {
                Err(super::super::TRUNCATED)
            } else {
                Err(Error::Unsupported("CFF version"))
            };
        };
        let (top_bytes, strings, after_top) = first_font(data)?;
        let mut cff = Cff {
            cff2: false,
            global_subrs: Index::parse(data, after_top, false)?.0,
            ..Cff::default()
        };
        let mut top = Top {
            strings,
            ..Top::default()
        };
        let mut fd_array = None;
        for (op, operands) in entries(top_bytes) {
            match op {
                op::CHAR_STRINGS => {
                    cff.charstrings = Index::parse(data, offset(first(operands))?, false)?.0;
                }
                op::PRIVATE => cff.private = leading(operands),
                op::CHARSET => cff.charset = offset(first(operands))? as u32,
                op::ENCODING => top.encoding = offset(first(operands)).unwrap_or_default(),
                op::FONT_BBOX => top.bounds = leading(operands),
                op::FONT_MATRIX => top.matrix = leading(operands),
                op::ROS => {
                    cff.cid = true;
                    top.collection = leading(operands);
                }
                op::FD_ARRAY => {
                    let at = offset(first(operands))?;
                    fd_array = Some(at);
                    top.fd_array = Some(at);
                }
                op::FD_SELECT => cff.fd_select = Some((offset(first(operands))? as u32, 0)),
                op::CHARSTRING_TYPE if first(operands) != 2.0 => {
                    return Err(Error::Unsupported("charstring type"));
                }
                _ => {}
            }
        }
        if cff.charstrings.count == 0 {
            return Err(Error::Malformed("CFF without charstrings"));
        }
        if cff.cid {
            if let Some(at) = fd_array {
                cff.fd_array = Index::parse(data, at, false)?.0;
            }
            if cff.fd_array.count > super::MAX_FONTS {
                return Err(Error::Limit("FDArray fonts"));
            }
            if let Some((at, format)) = &mut cff.fd_select {
                *format = super::super::slice(data, *at as usize, 1)?[0];
            }
        }
        cff.font_count = cff.fd_array.count.max(1) as u16;
        Ok((cff, top))
    }

    /// The name of each glyph, from glyph 0 on, as far as the charset goes,
    /// empty for one without. `None` for a CID-keyed font, whose
    /// glyphs have [CIDs](Cff::cids) instead, and for CFF2, which names none.
    /// O(g) for g glyphs.
    pub(crate) fn glyph_names<'a>(&self, data: &'a [u8]) -> Option<Vec<&'a [u8]>> {
        if self.cid || self.cff2 {
            return None;
        }
        let string = Top::read(data).ok()?.strings(data);
        Some(self.charset(data).into_iter().map(string).collect())
    }

    /// The glyphs of a CID-keyed font by CID, `None` for any other. O(r log r)
    /// for r charset runs (or O(g log g) for format 0).
    pub fn cids(&self, data: &[u8]) -> Option<Cids> {
        if !self.cid {
            return None;
        }
        let top = Top::read(data).ok()?;
        let string = top.strings(data);
        let (registry, ordering, supplement) = match top.collection {
            Some([registry, ordering, supplement]) => (
                string(registry as u16),
                string(ordering as u16),
                supplement as u32,
            ),
            None => Default::default(),
        };
        Some(Cids {
            registry: registry.to_vec(),
            ordering: ordering.to_vec(),
            supplement,
            map: CidMap::parse(data, self.charstrings.count as u16, self.charset),
        })
    }

    /// The glyph of each code of the built-in encoding, 0 for a code without
    /// one. `None` for a CID-keyed font and for CFF2, which have none. O(g)
    /// for g glyphs (0 heap bytes).
    pub fn encoding(&self, data: &[u8]) -> Option<[u16; 256]> {
        if self.cid || self.cff2 {
            return None;
        }
        let encoding = Top::read(data).ok()?.encoding;
        Some(read_encoding_for(
            data,
            self.charstrings.count as u16,
            self.charset,
            encoding,
        ))
    }

    /// The glyph of Standard Encoding's code `code`, `None` when no glyph
    /// has it. O(g) for g glyphs the first time, O(1) from then on.
    pub fn standard_glyph(&self, data: &[u8], code: u8) -> Option<u16> {
        let glyphs = self.standard.0.get_or_init(|| {
            let mut glyphs = [0u16; 150];
            for_each_charset_cid(
                data,
                self.charstrings.count as u16,
                self.charset,
                self.cid,
                |glyph, id| {
                    if glyph != 0
                        && id != 0
                        && let Some(slot) = glyphs.get_mut(usize::from(id))
                        && *slot == 0
                    {
                        *slot = glyph;
                    }
                    true
                },
            );
            Box::new(glyphs)
        });
        let glyph = glyphs[usize::from(encoded_sid(STANDARD_ENCODING, code))];
        (glyph != 0).then_some(glyph)
    }
}

/// A run of codes whose SIDs count up with them: its first and last code,
/// and the first one's SID.
type Codes = (u8, u8, u16);

/// The SID of `code` in the predefined encoding `runs`, 0 for `.notdef`.
/// O(1), a predefined encoding having at most 31 runs.
fn encoded_sid(runs: &[Codes], code: u8) -> u16 {
    let run = runs
        .iter()
        .find(|(first, last, _)| (*first..=*last).contains(&code));
    run.map_or(0, |&(first, _, sid)| sid + u16::from(code - first))
}

/// Standard Encoding (TN 5176, appendix B).
const STANDARD_ENCODING: &[Codes] = &[
    (32, 126, 1),
    (161, 175, 96),
    (177, 180, 111),
    (182, 189, 115),
    (191, 191, 123),
    (193, 200, 124),
    (202, 203, 132),
    (205, 208, 134),
    (225, 225, 138),
    (227, 227, 139),
    (232, 235, 140),
    (241, 241, 144),
    (245, 245, 145),
    (248, 251, 146),
];

/// Expert Encoding (TN 5176, appendix B).
const EXPERT_ENCODING: &[Codes] = &[
    (32, 32, 1),
    (33, 34, 229),
    (36, 43, 231),
    (44, 46, 13),
    (47, 47, 99),
    (48, 57, 239),
    (58, 59, 27),
    (60, 63, 249),
    (65, 69, 253),
    (73, 73, 258),
    (76, 79, 259),
    (82, 84, 263),
    (86, 86, 266),
    (87, 88, 109),
    (89, 91, 267),
    (93, 126, 270),
    (161, 163, 304),
    (166, 170, 307),
    (172, 172, 312),
    (175, 175, 313),
    (178, 179, 314),
    (182, 184, 316),
    (188, 188, 158),
    (189, 189, 155),
    (190, 190, 163),
    (191, 197, 319),
    (200, 200, 326),
    (201, 201, 150),
    (202, 202, 164),
    (203, 203, 169),
    (204, 255, 327),
];

/// The predefined charsets (TN 5176, appendix C): the first and last SID of
/// each run, glyph 1 having the first run's first.
const ISO_ADOBE: &[(u16, u16)] = &[(1, 228)];

/// As [`ISO_ADOBE`].
const EXPERT: &[(u16, u16)] = &[
    (1, 1),
    (229, 238),
    (13, 15),
    (99, 99),
    (239, 248),
    (27, 28),
    (249, 266),
    (109, 110),
    (267, 318),
    (158, 158),
    (155, 155),
    (163, 163),
    (319, 326),
    (150, 150),
    (164, 164),
    (169, 169),
    (327, 378),
];

/// As [`ISO_ADOBE`].
const EXPERT_SUBSET: &[(u16, u16)] = &[
    (1, 1),
    (231, 232),
    (235, 238),
    (13, 15),
    (99, 99),
    (239, 248),
    (27, 28),
    (249, 251),
    (253, 266),
    (109, 110),
    (267, 270),
    (272, 272),
    (300, 302),
    (305, 305),
    (314, 315),
    (158, 158),
    (155, 155),
    (163, 163),
    (320, 326),
    (150, 150),
    (164, 164),
    (169, 169),
    (327, 346),
];

/// The 391 standard CFF strings of SIDs 0 to 390 (TN 5176, appendix A) as a
/// compile-time byte-slice table.
pub(crate) const STANDARD_NAMES: [&[u8]; 391] = [
    b".notdef",
    b"space",
    b"exclam",
    b"quotedbl",
    b"numbersign",
    b"dollar",
    b"percent",
    b"ampersand",
    b"quoteright",
    b"parenleft",
    b"parenright",
    b"asterisk",
    b"plus",
    b"comma",
    b"hyphen",
    b"period",
    b"slash",
    b"zero",
    b"one",
    b"two",
    b"three",
    b"four",
    b"five",
    b"six",
    b"seven",
    b"eight",
    b"nine",
    b"colon",
    b"semicolon",
    b"less",
    b"equal",
    b"greater",
    b"question",
    b"at",
    b"A",
    b"B",
    b"C",
    b"D",
    b"E",
    b"F",
    b"G",
    b"H",
    b"I",
    b"J",
    b"K",
    b"L",
    b"M",
    b"N",
    b"O",
    b"P",
    b"Q",
    b"R",
    b"S",
    b"T",
    b"U",
    b"V",
    b"W",
    b"X",
    b"Y",
    b"Z",
    b"bracketleft",
    b"backslash",
    b"bracketright",
    b"asciicircum",
    b"underscore",
    b"quoteleft",
    b"a",
    b"b",
    b"c",
    b"d",
    b"e",
    b"f",
    b"g",
    b"h",
    b"i",
    b"j",
    b"k",
    b"l",
    b"m",
    b"n",
    b"o",
    b"p",
    b"q",
    b"r",
    b"s",
    b"t",
    b"u",
    b"v",
    b"w",
    b"x",
    b"y",
    b"z",
    b"braceleft",
    b"bar",
    b"braceright",
    b"asciitilde",
    b"exclamdown",
    b"cent",
    b"sterling",
    b"fraction",
    b"yen",
    b"florin",
    b"section",
    b"currency",
    b"quotesingle",
    b"quotedblleft",
    b"guillemotleft",
    b"guilsinglleft",
    b"guilsinglright",
    b"fi",
    b"fl",
    b"endash",
    b"dagger",
    b"daggerdbl",
    b"periodcentered",
    b"paragraph",
    b"bullet",
    b"quotesinglbase",
    b"quotedblbase",
    b"quotedblright",
    b"guillemotright",
    b"ellipsis",
    b"perthousand",
    b"questiondown",
    b"grave",
    b"acute",
    b"circumflex",
    b"tilde",
    b"macron",
    b"breve",
    b"dotaccent",
    b"dieresis",
    b"ring",
    b"cedilla",
    b"hungarumlaut",
    b"ogonek",
    b"caron",
    b"emdash",
    b"AE",
    b"ordfeminine",
    b"Lslash",
    b"Oslash",
    b"OE",
    b"ordmasculine",
    b"ae",
    b"dotlessi",
    b"lslash",
    b"oslash",
    b"oe",
    b"germandbls",
    b"onesuperior",
    b"logicalnot",
    b"mu",
    b"trademark",
    b"Eth",
    b"onehalf",
    b"plusminus",
    b"Thorn",
    b"onequarter",
    b"divide",
    b"brokenbar",
    b"degree",
    b"thorn",
    b"threequarters",
    b"twosuperior",
    b"registered",
    b"minus",
    b"eth",
    b"multiply",
    b"threesuperior",
    b"copyright",
    b"Aacute",
    b"Acircumflex",
    b"Adieresis",
    b"Agrave",
    b"Aring",
    b"Atilde",
    b"Ccedilla",
    b"Eacute",
    b"Ecircumflex",
    b"Edieresis",
    b"Egrave",
    b"Iacute",
    b"Icircumflex",
    b"Idieresis",
    b"Igrave",
    b"Ntilde",
    b"Oacute",
    b"Ocircumflex",
    b"Odieresis",
    b"Ograve",
    b"Otilde",
    b"Scaron",
    b"Uacute",
    b"Ucircumflex",
    b"Udieresis",
    b"Ugrave",
    b"Yacute",
    b"Ydieresis",
    b"Zcaron",
    b"aacute",
    b"acircumflex",
    b"adieresis",
    b"agrave",
    b"aring",
    b"atilde",
    b"ccedilla",
    b"eacute",
    b"ecircumflex",
    b"edieresis",
    b"egrave",
    b"iacute",
    b"icircumflex",
    b"idieresis",
    b"igrave",
    b"ntilde",
    b"oacute",
    b"ocircumflex",
    b"odieresis",
    b"ograve",
    b"otilde",
    b"scaron",
    b"uacute",
    b"ucircumflex",
    b"udieresis",
    b"ugrave",
    b"yacute",
    b"ydieresis",
    b"zcaron",
    b"exclamsmall",
    b"Hungarumlautsmall",
    b"dollaroldstyle",
    b"dollarsuperior",
    b"ampersandsmall",
    b"Acutesmall",
    b"parenleftsuperior",
    b"parenrightsuperior",
    b"twodotenleader",
    b"onedotenleader",
    b"zerooldstyle",
    b"oneoldstyle",
    b"twooldstyle",
    b"threeoldstyle",
    b"fouroldstyle",
    b"fiveoldstyle",
    b"sixoldstyle",
    b"sevenoldstyle",
    b"eightoldstyle",
    b"nineoldstyle",
    b"commasuperior",
    b"threequartersemdash",
    b"periodsuperior",
    b"questionsmall",
    b"asuperior",
    b"bsuperior",
    b"centsuperior",
    b"dsuperior",
    b"esuperior",
    b"isuperior",
    b"lsuperior",
    b"msuperior",
    b"nsuperior",
    b"osuperior",
    b"rsuperior",
    b"ssuperior",
    b"tsuperior",
    b"ff",
    b"ffi",
    b"ffl",
    b"parenleftinferior",
    b"parenrightinferior",
    b"Circumflexsmall",
    b"hyphensuperior",
    b"Gravesmall",
    b"Asmall",
    b"Bsmall",
    b"Csmall",
    b"Dsmall",
    b"Esmall",
    b"Fsmall",
    b"Gsmall",
    b"Hsmall",
    b"Ismall",
    b"Jsmall",
    b"Ksmall",
    b"Lsmall",
    b"Msmall",
    b"Nsmall",
    b"Osmall",
    b"Psmall",
    b"Qsmall",
    b"Rsmall",
    b"Ssmall",
    b"Tsmall",
    b"Usmall",
    b"Vsmall",
    b"Wsmall",
    b"Xsmall",
    b"Ysmall",
    b"Zsmall",
    b"colonmonetary",
    b"onefitted",
    b"rupiah",
    b"Tildesmall",
    b"exclamdownsmall",
    b"centoldstyle",
    b"Lslashsmall",
    b"Scaronsmall",
    b"Zcaronsmall",
    b"Dieresissmall",
    b"Brevesmall",
    b"Caronsmall",
    b"Dotaccentsmall",
    b"Macronsmall",
    b"figuredash",
    b"hypheninferior",
    b"Ogoneksmall",
    b"Ringsmall",
    b"Cedillasmall",
    b"questiondownsmall",
    b"oneeighth",
    b"threeeighths",
    b"fiveeighths",
    b"seveneighths",
    b"onethird",
    b"twothirds",
    b"zerosuperior",
    b"foursuperior",
    b"fivesuperior",
    b"sixsuperior",
    b"sevensuperior",
    b"eightsuperior",
    b"ninesuperior",
    b"zeroinferior",
    b"oneinferior",
    b"twoinferior",
    b"threeinferior",
    b"fourinferior",
    b"fiveinferior",
    b"sixinferior",
    b"seveninferior",
    b"eightinferior",
    b"nineinferior",
    b"centinferior",
    b"dollarinferior",
    b"periodinferior",
    b"commainferior",
    b"Agravesmall",
    b"Aacutesmall",
    b"Acircumflexsmall",
    b"Atildesmall",
    b"Adieresissmall",
    b"Aringsmall",
    b"AEsmall",
    b"Ccedillasmall",
    b"Egravesmall",
    b"Eacutesmall",
    b"Ecircumflexsmall",
    b"Edieresissmall",
    b"Igravesmall",
    b"Iacutesmall",
    b"Icircumflexsmall",
    b"Idieresissmall",
    b"Ethsmall",
    b"Ntildesmall",
    b"Ogravesmall",
    b"Oacutesmall",
    b"Ocircumflexsmall",
    b"Otildesmall",
    b"Odieresissmall",
    b"OEsmall",
    b"Oslashsmall",
    b"Ugravesmall",
    b"Uacutesmall",
    b"Ucircumflexsmall",
    b"Udieresissmall",
    b"Yacutesmall",
    b"Thornsmall",
    b"Ydieresissmall",
    b"001.000",
    b"001.001",
    b"001.002",
    b"001.003",
    b"Black",
    b"Bold",
    b"Book",
    b"Light",
    b"Medium",
    b"Regular",
    b"Roman",
    b"Semibold",
];

/// Indices into [`STANDARD_NAMES`] sorted lexicographically at compile time.
pub(crate) const STANDARD_SORTED: [u16; 391] = sort_indices(&STANDARD_NAMES);

/// The strings of SIDs 0 to 390 (TN 5176, appendix A).
pub(crate) const STANDARD_STRINGS: &str = "\
    .notdef space exclam quotedbl numbersign dollar percent ampersand \
    quoteright parenleft parenright asterisk plus comma hyphen period slash \
    zero one two three four five six seven eight nine colon semicolon less \
    equal greater question at A B C D E F G H I J K L M N O P Q R S T U V W X \
    Y Z bracketleft backslash bracketright asciicircum underscore quoteleft a \
    b c d e f g h i j k l m n o p q r s t u v w x y z braceleft bar braceright \
    asciitilde exclamdown cent sterling fraction yen florin section currency \
    quotesingle quotedblleft guillemotleft guilsinglleft guilsinglright fi fl \
    endash dagger daggerdbl periodcentered paragraph bullet quotesinglbase \
    quotedblbase quotedblright guillemotright ellipsis perthousand \
    questiondown grave acute circumflex tilde macron breve dotaccent dieresis \
    ring cedilla hungarumlaut ogonek caron emdash AE ordfeminine Lslash Oslash \
    OE ordmasculine ae dotlessi lslash oslash oe germandbls onesuperior \
    logicalnot mu trademark Eth onehalf plusminus Thorn onequarter divide \
    brokenbar degree thorn threequarters twosuperior registered minus eth \
    multiply threesuperior copyright Aacute Acircumflex Adieresis Agrave Aring \
    Atilde Ccedilla Eacute Ecircumflex Edieresis Egrave Iacute Icircumflex \
    Idieresis Igrave Ntilde Oacute Ocircumflex Odieresis Ograve Otilde Scaron \
    Uacute Ucircumflex Udieresis Ugrave Yacute Ydieresis Zcaron aacute \
    acircumflex adieresis agrave aring atilde ccedilla eacute ecircumflex \
    edieresis egrave iacute icircumflex idieresis igrave ntilde oacute \
    ocircumflex odieresis ograve otilde scaron uacute ucircumflex udieresis \
    ugrave yacute ydieresis zcaron exclamsmall Hungarumlautsmall \
    dollaroldstyle dollarsuperior ampersandsmall Acutesmall parenleftsuperior \
    parenrightsuperior twodotenleader onedotenleader zerooldstyle oneoldstyle \
    twooldstyle threeoldstyle fouroldstyle fiveoldstyle sixoldstyle \
    sevenoldstyle eightoldstyle nineoldstyle commasuperior threequartersemdash \
    periodsuperior questionsmall asuperior bsuperior centsuperior dsuperior \
    esuperior isuperior lsuperior msuperior nsuperior osuperior rsuperior \
    ssuperior tsuperior ff ffi ffl parenleftinferior parenrightinferior \
    Circumflexsmall hyphensuperior Gravesmall Asmall Bsmall Csmall Dsmall \
    Esmall Fsmall Gsmall Hsmall Ismall Jsmall Ksmall Lsmall Msmall Nsmall \
    Osmall Psmall Qsmall Rsmall Ssmall Tsmall Usmall Vsmall Wsmall Xsmall \
    Ysmall Zsmall colonmonetary onefitted rupiah Tildesmall exclamdownsmall \
    centoldstyle Lslashsmall Scaronsmall Zcaronsmall Dieresissmall Brevesmall \
    Caronsmall Dotaccentsmall Macronsmall figuredash hypheninferior \
    Ogoneksmall Ringsmall Cedillasmall questiondownsmall oneeighth \
    threeeighths fiveeighths seveneighths onethird twothirds zerosuperior \
    foursuperior fivesuperior sixsuperior sevensuperior eightsuperior \
    ninesuperior zeroinferior oneinferior twoinferior threeinferior \
    fourinferior fiveinferior sixinferior seveninferior eightinferior \
    nineinferior centinferior dollarinferior periodinferior commainferior \
    Agravesmall Aacutesmall Acircumflexsmall Atildesmall Adieresissmall \
    Aringsmall AEsmall Ccedillasmall Egravesmall Eacutesmall Ecircumflexsmall \
    Edieresissmall Igravesmall Iacutesmall Icircumflexsmall Idieresissmall \
    Ethsmall Ntildesmall Ogravesmall Oacutesmall Ocircumflexsmall Otildesmall \
    Odieresissmall OEsmall Oslashsmall Ugravesmall Uacutesmall \
    Ucircumflexsmall Udieresissmall Yacutesmall Thornsmall Ydieresissmall \
    001.000 001.001 001.002 001.003 Black Bold Book Light Medium Regular Roman \
    Semibold";

#[cfg(test)]
mod tests {
    use super::super::tests::{Parts, int};
    use super::*;

    /// A name-keyed font of `count` empty glyphs, with the strings `A.x`,
    /// `B.x`, and one of 256 bytes.
    fn named(count: usize, charset: &[u8], encoding: &[u8]) -> (Cff, Vec<u8>) {
        let table = Parts {
            charstrings: vec![vec![14]; count],
            strings: vec![b"A.x".to_vec(), b"B.x".to_vec(), vec![b'l'; 256]],
            charset: charset.to_vec(),
            encoding: encoding.to_vec(),
            ..Parts::default()
        };
        let table = table.write();
        (Cff::parse(&table, false).unwrap(), table)
    }

    /// The entry `value op` of a Top DICT.
    fn entry(value: i32, op: u8) -> Vec<u8> {
        [int(value), vec![op]].concat()
    }

    /// The names of a font with the Top DICT entries `top`, as text.
    fn names(count: usize, charset: &[u8]) -> Vec<String> {
        let (cff, table) = named(count, charset, &[]);
        let names = cff.glyph_names(&table).unwrap();
        let text = |name: &&[u8]| String::from_utf8(name.to_vec()).unwrap();
        names.iter().map(text).collect()
    }

    /// A font of `count` empty glyphs with the predefined charset or
    /// encoding `value` of `op`.
    fn predefined(count: usize, value: i32, op: u8) -> (Cff, Vec<u8>) {
        let table = Parts {
            charstrings: vec![vec![14]; count],
            top: entry(value, op),
            ..Parts::default()
        };
        let table = table.write();
        (Cff::parse(&table, false).unwrap(), table)
    }

    #[test]
    fn names_glyphs_by_charsets_of_every_format() {
        // SIDs 34 (A), 391 and 392, and 35 (B), in formats 0, 1, and 2.
        let expected = [".notdef", "A", "A.x", "B.x", "B"];
        assert_eq!(names(5, &[0, 0, 34, 1, 135, 1, 136, 0, 35]), expected);
        assert_eq!(names(5, &[1, 0, 34, 0, 1, 135, 1, 0, 35, 0]), expected);
        assert_eq!(
            names(5, &[2, 0, 34, 0, 0, 1, 135, 0, 1, 0, 35, 0, 0]),
            expected
        );
        // Cut short, past the last glyph, of no format, and outside the
        // table.
        assert_eq!(names(5, &[0, 0, 34, 1]), [".notdef", "A"]);
        assert_eq!(names(3, &[2, 0, 34, 255, 255]), [".notdef", "A", "B"]);
        assert_eq!(names(3, &[3, 0, 34, 0, 35]), [".notdef"]);
        let (cff, table) = predefined(3, 1 << 20, 15);
        assert_eq!(cff.glyph_names(&table).unwrap(), [b".notdef"]);
        // A string over 255 bytes, and one that is not there.
        let expected = [".notdef", "", "", "A"];
        assert_eq!(names(4, &[0, 1, 137, 1, 138, 0, 34]), expected);
    }

    #[test]
    fn names_glyphs_by_the_predefined_charsets() {
        let ends = |charset: i32| {
            let (cff, table) = predefined(400, charset, 15);
            let names = cff.glyph_names(&table).unwrap();
            let last = names.last().unwrap().to_vec();
            (names.len(), names[2].to_vec(), String::from_utf8(last))
        };
        // .notdef, and the 228, 165, and 86 names of appendix C.
        let end = |name: &str| Ok(name.to_string());
        assert_eq!(ends(0), (229, b"exclam".to_vec(), end("zcaron")));
        assert_eq!(
            ends(1),
            (166, b"exclamsmall".to_vec(), end("Ydieresissmall"))
        );
        assert_eq!(
            ends(2),
            (87, b"dollaroldstyle".to_vec(), end("commainferior"))
        );
        // A font without a charset has ISOAdobe.
        let (cff, table) = named(3, &[], &[]);
        let names = cff.glyph_names(&table).unwrap();
        assert_eq!(names, [&b".notdef"[..], b"space", b"exclam"]);
    }

    #[test]
    fn encodes_glyphs_by_formats_supplements_and_predefined_encodings() {
        // Glyphs 1 to 4: A, B, C, D.
        let charset = [2, 0, 34, 0, 3];
        let codes = |encoding: &[u8]| {
            let (cff, table) = named(5, &charset, encoding);
            let codes = cff.encoding(&table).unwrap();
            let used = (0..).zip(codes).filter(|&(_, glyph)| glyph != 0);
            used.collect::<Vec<(usize, u16)>>()
        };
        assert_eq!(codes(&[0, 2, 70, 9]), [(9, 2), (70, 1)]);
        assert_eq!(
            codes(&[1, 2, 70, 1, 9, 1]),
            [(9, 3), (10, 4), (70, 1), (71, 2)]
        );
        // A supplement gives C a second code, B's code to A, and one to a
        // SID that no glyph has.
        assert_eq!(
            codes(&[0x80, 2, 70, 9, 3, 20, 0, 36, 9, 0, 34, 21, 0, 99]),
            [(9, 1), (20, 3), (70, 1)]
        );
        // More codes than glyphs, a range past code 255, and cut short.
        assert_eq!(
            codes(&[0, 6, 1, 2, 3, 4, 5, 6]),
            [(1, 1), (2, 2), (3, 3), (4, 4)]
        );
        assert_eq!(codes(&[1, 2, 254, 3, 7, 0]), [(254, 1), (255, 2)]);
        assert_eq!(codes(&[2, 1, 70, 0]), []);
        // Without an encoding, the standard one.
        assert_eq!(codes(&[]), [(65, 1), (66, 2), (67, 3), (68, 4)]);
        let (cff, table) = predefined(3, 1 << 20, 16);
        assert_eq!(cff.encoding(&table), Some([0; 256]));
    }

    #[test]
    fn encodes_the_expert_charset_by_the_expert_encoding() {
        let table = Parts {
            charstrings: vec![vec![14]; 166],
            top: [entry(1, 15), entry(1, 16)].concat(),
            ..Parts::default()
        };
        let table = table.write();
        let cff = Cff::parse(&table, false).unwrap();
        let names = cff.glyph_names(&table).unwrap();
        let codes = cff.encoding(&table).unwrap();
        // Every glyph of the charset has one code.
        let mut glyphs: Vec<u16> = codes.into_iter().filter(|&glyph| glyph != 0).collect();
        glyphs.sort_unstable();
        assert!(glyphs.into_iter().eq(1..=165));
        for (code, name) in [
            (0x21, "exclamsmall"),
            (0x30, "zerooldstyle"),
            (0x59, "ffi"),
            (0xbc, "onequarter"),
            (0xc9, "onesuperior"),
            (0xff, "Ydieresissmall"),
        ] {
            assert_eq!(names[usize::from(codes[code])], name.as_bytes());
        }
    }

    /// The CID-keyed font of 4 glyphs with `charset` and the ROS operands
    /// `collection`.
    fn cid_keyed(charset: &[u8], collection: &[i32]) -> Option<Cids> {
        let ros: Vec<u8> = collection.iter().copied().flat_map(int).collect();
        let table = Parts {
            charstrings: vec![vec![14]; 4],
            strings: vec![b"Adobe".to_vec(), b"Japan1".to_vec()],
            top: [ros, vec![12, 30]].concat(),
            charset: charset.to_vec(),
            fonts: vec![(vec![], vec![])],
            cid: true,
            ..Parts::default()
        };
        let table = table.write();
        let mut cff = Cff::parse(&table, false).unwrap();
        assert_eq!(cff.glyph_names(&table), None);
        assert_eq!(cff.encoding(&table), None);
        let cids = cff.cids(&table);
        // A predefined charset, of names, stands for none.
        for predefined in 0..=2 {
            cff.charset = predefined;
            let cids = cff.cids(&table).unwrap();
            assert_eq!((cids.glyph(3), cids.glyph(4)), (Some(3), None));
        }
        cids
    }

    #[test]
    fn finds_glyphs_and_cids_of_cid_keyed_fonts() {
        // CIDs 700, 9, and 700 again.
        let cids = cid_keyed(&[0, 2, 188, 0, 9, 2, 188], &[391, 392, 6]).unwrap();
        assert_eq!(
            (&cids.registry[..], &cids.ordering[..]),
            (&b"Adobe"[..], &b"Japan1"[..])
        );
        assert_eq!(cids.supplement, 6);
        let glyphs = [0, 1, 9, 700, 701].map(|cid| cids.glyph(cid));
        assert_eq!(glyphs, [Some(0), None, Some(2), Some(1), None]);
        let of_glyphs = [0, 1, 2, 3, 4].map(|glyph| cids.cid(glyph));
        assert_eq!(of_glyphs, [Some(0), Some(700), Some(9), Some(700), None]);
        // Without a charset, each glyph's number; without a collection's
        // strings, none.
        let cids = cid_keyed(&[], &[391, 500, 0]).unwrap();
        assert_eq!((cids.glyph(3), cids.glyph(4)), (Some(3), None));
        assert_eq!(
            (&cids.registry[..], &cids.ordering[..]),
            (&b"Adobe"[..], &b""[..])
        );
        assert_eq!(cid_keyed(&[], &[]).unwrap().registry, b"");
        // A name-keyed font has none.
        let (cff, table) = named(3, &[], &[]);
        assert_eq!(cff.cids(&table), None);
    }

    #[test]
    fn standard_names_and_sorted_indices_match_spec_table() {
        let split: Vec<&[u8]> = STANDARD_STRINGS.split(' ').map(str::as_bytes).collect();
        assert_eq!(split.as_slice(), STANDARD_NAMES.as_slice());
        for pair in STANDARD_SORTED.windows(2) {
            let a = STANDARD_NAMES[usize::from(pair[0])];
            let b = STANDARD_NAMES[usize::from(pair[1])];
            assert!(a < b, "unsorted: {a:?} >= {b:?}");
        }
        for (sid, &name) in STANDARD_NAMES.iter().enumerate() {
            assert_eq!(find_standard_sid(name), Some(sid as u16));
        }
        assert_eq!(find_standard_sid(b"no.such.glyph"), None);
    }

    #[test]
    fn maps_standard_encoding_codes_to_sids() {
        let standard_sid = |code| encoded_sid(STANDARD_ENCODING, code);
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
        // glyph i of SID i, of 10 glyphs, and Expert the space alone.
        assert_eq!(
            glyphs(0, &[], &[32, 40, 41, 176]),
            [Some(1), Some(9), None, None]
        );
        assert_eq!(glyphs(1, &[], &[32, 33]), [Some(1), None]);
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
