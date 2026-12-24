//! Writing WOFF 1.0 files, and font files of them (W3C WOFF).

use super::super::tables::{Directory, Reader, Record, Result, Tag, slice, u16_at, u32_at};
use super::write::write_in_order;
use super::{Sfnt, open, unpackable, woff};
use crate::compress::to_zlib;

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
    let opened = open(data, index)?;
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

/// The WOFF file `data` as an sfnt, its tables in the order that they have
/// in the file. O(t log t + n) for t tables and n bytes of the sfnt.
pub fn unpack(data: &[u8]) -> Result<Vec<u8>> {
    let decoded = woff(data, None)?;
    let tables = decoded.tables.into_iter();
    let face = Sfnt {
        version: decoded.flavor,
        tables: tables
            .map(|table| (table.tag, table.data.expect("every table decoded")))
            .collect(),
    };
    let mut reader = Reader::at(data, HEADER)?;
    let mut order = Vec::with_capacity(face.tables.len());
    for _ in 0..u16_at(data, 12)? {
        let tag = reader.tag()?;
        order.push((reader.u32()?, tag));
        reader.skip(RECORD - 8)?;
    }
    order.sort_by_key(|&(offset, _)| offset);
    let tables = order
        .iter()
        .map(|(_, tag): &(u32, Tag)| (*tag, &*face.tables[tag]));
    write_in_order(std::slice::from_ref(&face), tables)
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
