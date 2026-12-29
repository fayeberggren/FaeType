//! Writing WOFF 1.0 files, and font files of them (W3C WOFF).

use super::super::tables::{Directory, Record, Result, Tag, slice, u32_at};
use super::write::{checksum, directory, write_in_order};
use super::{Sfnt, WoffHeader, failed, open as open_font, parse_woff, unpackable};
use crate::compress::{Inflate, to_zlib};

const HEAD: Tag = Tag::new(b"head");

/// The lengths of a WOFF file's header and of a record of its directory.
const HEADER: usize = 44;
const RECORD: usize = 20;

/// Face `index` of the font file `data` as a WOFF file, a format that holds
/// one face only. [`unpack`](super::unpack) gives back the same bytes for a
/// font whose tables lie one after another with right checksums and zeros
/// between, and one like it for any other. The metadata and private data of
/// a WOFF or WOFF2 file are left out. A font that shrinks so far that
/// [`Limits::font`](crate::compress::Limits::font) refuses the file is
/// rejected. O(n) for n bytes of the face, by [`to_zlib`]'s work for each.
pub fn to_woff(data: &[u8], index: u32) -> Result<Vec<u8>> {
    let opened = open_font(data, index)?;
    let directory = Directory::parse(&opened.data, opened.offset)?;
    let face = Sfnt::read(&opened.data, opened.offset)?;
    let order = by_offset(&directory, &opened.data);
    let tables = order
        .iter()
        .map(|(_, record)| (record.tag, &*face.tables[&record.tag]));
    let font = write_in_order(std::slice::from_ref(&face), tables)?;
    let directory = Directory::parse(&font, 0)?;
    let places = by_offset(&directory, &font);
    let count = places.len();
    let mut records = vec![[0; RECORD]; count];
    let mut stored = Vec::new();
    for (place, record) in places {
        let table = slice(&font, record.offset as usize, record.length as usize)?;
        let compressed = to_zlib(table);
        let shorter = if compressed.len() < table.len() {
            &compressed
        } else {
            table
        };
        let fields = [
            u32::from_be_bytes(record.tag.0),
            (HEADER + RECORD * count + stored.len()) as u32,
            shorter.len() as u32,
            record.length,
            // Its checksum in the font's directory.
            u32_at(&font, 12 + 16 * place + 4)?,
        ];
        records[place].copy_from_slice(fields.map(u32::to_be_bytes).as_flattened());
        stored.extend(shorter);
        stored.resize(stored.len().next_multiple_of(4), 0);
    }
    let length = HEADER + RECORD * count + stored.len();
    let mut out = Vec::with_capacity(length);
    out.extend(b"wOFF");
    out.extend(face.version.to_be_bytes());
    out.extend((length as u32).to_be_bytes());
    out.extend([count as u16, 0].map(u16::to_be_bytes).as_flattened());
    out.extend((font.len() as u32).to_be_bytes());
    // Version 0.0, and no metadata or private data.
    out.resize(HEADER, 0);
    out.extend(records.as_flattened());
    out.extend(stored);
    unpackable(out)
}

/// The records of `directory` as their tables lie in the file `data`, each with
/// its place in the order of their tags. O(t log t) for t tables.
fn by_offset(directory: &Directory, data: &[u8]) -> Vec<(usize, Record)> {
    let mut records: Vec<_> = directory.records(data).into_iter().enumerate().collect();
    records.sort_by_key(|(_, record)| record.offset);
    records
}

/// Decodes a WOFF file directly into one sfnt buffer without per-table
/// allocations, with zero checksums and tables in tag order. O(t log t + n)
/// for t tables and n output bytes.
pub(super) fn open(data: &[u8]) -> Result<Vec<u8>> {
    let WoffHeader {
        flavor,
        entries,
        mut limits,
    } = parse_woff(data)?;
    let count = entries.len();
    let dir_end = 12 + 16 * count;
    let total = dir_end
        + entries
            .iter()
            .map(|e| (e.original as usize).next_multiple_of(4))
            .sum::<usize>();
    let mut out = vec![0u8; total];
    let mut header = Vec::with_capacity(dir_end);
    let mut offset = dir_end as u32;
    let records = entries.iter().map(|entry| {
        let fields = [0, offset, entry.original];
        offset += entry.original.next_multiple_of(4);
        (entry.tag, fields)
    });
    directory(&mut header, flavor, records);
    out[..dir_end].copy_from_slice(&header);
    let mut inflate = Inflate::zlib(&[], 0);
    let mut dest = dir_end;
    for entry in &entries {
        let orig = entry.original as usize;
        let stored = &data[entry.offset..entry.offset + entry.compressed];
        if stored.len() == orig {
            out[dest..dest + orig].copy_from_slice(stored);
        } else {
            inflate.reset_zlib(stored, limits.work);
            let end = inflate
                .decompress(&mut out[dest..dest + orig], 0)
                .map_err(|error| failed(error, "WOFF table stream"))?;
            limits.work = inflate.work_left();
            if !inflate.done() || end != orig {
                return Err(super::super::tables::Error::Malformed("WOFF table length"));
            }
        }
        dest += orig.next_multiple_of(4);
    }
    Ok(out)
}

/// The WOFF file `data` as an sfnt, its tables inflated directly into the
/// output buffer in the order that they have in the file, with checksums and
/// `head`'s `checkSumAdjustment` set. O(t log t + n) for t tables and n bytes
/// of the sfnt.
pub fn unpack(data: &[u8]) -> Result<Vec<u8>> {
    let WoffHeader {
        flavor,
        entries,
        mut limits,
    } = parse_woff(data)?;
    let count = entries.len();
    let dir_end = 12 + 16 * count;
    let mut order: Vec<usize> = (0..count).collect();
    order.sort_by_key(|&idx| entries[idx].offset);
    let mut offsets = vec![0u32; count];
    let mut cursor = dir_end;
    for &idx in &order {
        offsets[idx] = cursor as u32;
        cursor += (entries[idx].original as usize).next_multiple_of(4);
    }
    let mut out = vec![0u8; cursor];
    // Write SFNT directory header (tags in sorted order, checksums patched below).
    let mut dir = Vec::with_capacity(dir_end);
    let records = entries
        .iter()
        .enumerate()
        .map(|(idx, entry)| (entry.tag, [0, offsets[idx], entry.original]));
    directory(&mut dir, flavor, records);
    out[..dir_end].copy_from_slice(&dir);

    let mut inflate = Inflate::zlib(&[], 0);
    let mut sum = 0u32;
    let mut head_at: Option<(usize, usize)> = None;
    for &idx in &order {
        let entry = &entries[idx];
        let dest = offsets[idx] as usize;
        let orig = entry.original as usize;
        let stored = &data[entry.offset..entry.offset + entry.compressed];
        if stored.len() == orig {
            out[dest..dest + orig].copy_from_slice(stored);
        } else {
            inflate.reset_zlib(stored, limits.work);
            let end = inflate
                .decompress(&mut out[dest..dest + orig], 0)
                .map_err(|error| failed(error, "WOFF table stream"))?;
            limits.work = inflate.work_left();
            if !inflate.done() || end != orig {
                return Err(super::super::tables::Error::Malformed("WOFF table length"));
            }
        }
        let table = &out[dest..dest + orig];
        let mut own = checksum(table);
        if entry.tag == HEAD {
            own = own.wrapping_sub(u32_at(table, 8).unwrap_or(0));
            head_at = Some((dest, orig));
        }
        sum = sum.wrapping_add(own);
        let record_checksum = 12 + 16 * idx + 4;
        out[record_checksum..record_checksum + 4].copy_from_slice(&own.to_be_bytes());
    }
    if let Some((dest, orig)) = head_at
        && orig >= 12
    {
        let adjustment = 0xb1b0_afba_u32.wrapping_sub(sum.wrapping_add(checksum(&out[..dir_end])));
        out[dest + 8..dest + 12].copy_from_slice(&adjustment.to_be_bytes());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;

    use super::super::{unpack, write};
    use super::*;

    #[test]
    fn gives_back_a_well_formed_font_bit_for_bit() {
        let tables = [
            (b"head", vec![0; 54]),
            (
                b"loca",
                (0..200).flat_map(|i: u16| (i * 7).to_be_bytes()).collect(),
            ),
            (b"post", vec![1, 2, 3]),
        ];
        let tables = tables.map(|(tag, table)| (Tag::new(tag), table.into()));
        let face = Sfnt {
            version: 0x0001_0000,
            tables: tables.into(),
        };
        // Stored in another order than the directory's.
        let order = face
            .tables
            .iter()
            .rev()
            .map(|(&tag, table)| (tag, &**table));
        let font = write_in_order(std::slice::from_ref(&face), order).unwrap();
        let file = to_woff(&font, 0).unwrap();
        assert_eq!(unpack(&file).unwrap(), font);
        assert_eq!(u32_at(&file, 8), Ok(file.len() as u32));
        assert_eq!(u32_at(&file, 16), Ok(font.len() as u32));
        // The last table of the directory is stored first, and as it is.
        let post = HEADER + 2 * RECORD;
        let field = |at| u32_at(&file, post + at).unwrap() as usize;
        assert_eq!([4, 8, 12].map(field), [HEADER + 3 * RECORD, 3, 3]);
        assert_eq!(file[HEADER + 3 * RECORD..][..4], [1, 2, 3, 0]);
        // A face of a collection alone.
        let mut other = face.clone();
        other.tables.remove(&Tag::new(b"post"));
        let collection = write(&[face, other.clone()]).unwrap();
        let file = to_woff(&collection, 1).unwrap();
        assert_eq!(unpack(&file).unwrap(), write(&[other]).unwrap());
        assert!(to_woff(&collection, 2).is_err());
        // A font file that is not compressed is as it is.
        assert!(matches!(unpack(&font), Ok(Cow::Borrowed(same)) if same == font));
    }
}
