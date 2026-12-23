//! TrueType faces without their instructions.

/// The tables that only instructions read.
const TABLES: [&[u8]; 4] = [b"fpgm", b"prep", b"cvt ", b"cvar"];

/// The flags of a composite glyph's component that its layout depends on.
const ARGS_ARE_WORDS: u16 = 0x0001;
const HAS_SCALE: u16 = 0x0008;
const MORE_COMPONENTS: u16 = 0x0020;
const HAS_TWO_SCALES: u16 = 0x0040;
const HAS_MATRIX: u16 = 0x0080;
const HAS_INSTRUCTIONS: u16 = 0x0100;

/// O(1).
fn u16_at(data: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_be_bytes(
        data.get(at..at + 2)?.try_into().unwrap(),
    ))
}

/// O(1).
fn u32_at(data: &[u8], at: usize) -> Option<usize> {
    Some(u32::from_be_bytes(data.get(at..at + 4)?.try_into().unwrap()) as usize)
}

/// Face `index` of the `glyf` font file `data` as a font of its own without
/// [`TABLES`] and its glyphs' instructions; `None` when it has none, or a
/// table is not whole. O(b) for b bytes.
pub fn strip(data: &[u8], index: u32) -> Option<Vec<u8>> {
    let start = match data.get(..4)? {
        b"ttcf" => u32_at(data, 12 + 4 * index as usize)?,
        _ => 0,
    };
    let mut tables = Vec::new();
    let mut instructed = false;
    for record in 0..usize::from(u16_at(data, start + 4)?) {
        let record = start + 12 + 16 * record;
        let tag = data.get(record..record + 4)?;
        let (offset, length) = (u32_at(data, record + 8)?, u32_at(data, record + 12)?);
        if TABLES.contains(&tag) {
            instructed = true;
        } else {
            tables.push((tag, data.get(offset..offset.checked_add(length)?)?.to_vec()));
        }
    }
    let find = |tag: &[u8]| tables.iter().position(|(own, _)| *own == tag);
    let (head, loca, glyf) = (find(b"head")?, find(b"loca")?, find(b"glyf")?);
    let long = u16_at(&tables[head].1, 50)? != 0;
    let old = &tables[loca].1;
    let count = old.len() / if long { 4 } else { 2 };
    let at = |glyph: usize| match long {
        true => u32_at(old, 4 * glyph),
        false => Some(2 * usize::from(u16_at(old, 2 * glyph)?)),
    };
    let (mut offsets, mut glyphs) = (vec![0; 4], Vec::new());
    for glyph in 0..count.checked_sub(1)? {
        let own = tables[glyf].1.get(at(glyph)?..at(glyph + 1)?)?;
        if !own.is_empty() {
            instructed |= bare(own, &mut glyphs)?;
            glyphs.resize(glyphs.len().next_multiple_of(4), 0);
        }
        offsets.extend((glyphs.len() as u32).to_be_bytes());
    }
    tables[head].1.get_mut(50..52)?.copy_from_slice(&[0, 1]);
    (tables[loca].1, tables[glyf].1) = (offsets, glyphs);
    instructed.then(|| font(data[start..start + 4].try_into().unwrap(), &tables))
}

/// Appends the glyph `own` without its instructions to `out`; whether it had
/// any. O(b) for b bytes.
fn bare(own: &[u8], out: &mut Vec<u8>) -> Option<bool> {
    let contours = u16_at(own, 0)?;
    if contours < 0x8000 {
        let at = 10 + 2 * usize::from(contours);
        let length = usize::from(u16_at(own, at)?);
        out.extend(own.get(..at)?);
        out.extend([0, 0]);
        out.extend(own.get(at + 2 + length..)?);
        return Some(length > 0);
    }
    let (mut at, mut instructed) = (10, false);
    out.extend(own.get(..at)?);
    loop {
        let flags = u16_at(own, at)?;
        let arguments = if flags & ARGS_ARE_WORDS != 0 { 4 } else { 2 };
        let matrix = match flags {
            _ if flags & HAS_SCALE != 0 => 2,
            _ if flags & HAS_TWO_SCALES != 0 => 4,
            _ if flags & HAS_MATRIX != 0 => 8,
            _ => 0,
        };
        let end = at + 4 + arguments + matrix;
        instructed |= flags & HAS_INSTRUCTIONS != 0;
        out.extend((flags & !HAS_INSTRUCTIONS).to_be_bytes());
        out.extend(own.get(at + 2..end)?);
        at = end;
        if flags & MORE_COMPONENTS == 0 {
            return Some(instructed);
        }
    }
}

/// A font file of `tables`, each a tag and its bytes, in their order. O(b)
/// for b bytes.
fn font(version: [u8; 4], tables: &[(&[u8], Vec<u8>)]) -> Vec<u8> {
    let mut out = version.to_vec();
    out.extend((tables.len() as u16).to_be_bytes());
    out.extend([0; 6]);
    let mut at = 12 + 16 * tables.len();
    for (tag, table) in tables {
        out.extend(*tag);
        out.extend([0; 4]);
        out.extend((at as u32).to_be_bytes());
        out.extend((table.len() as u32).to_be_bytes());
        at += table.len().next_multiple_of(4);
    }
    for (_, table) in tables {
        out.extend(table);
        out.resize(out.len().next_multiple_of(4), 0);
    }
    out
}
