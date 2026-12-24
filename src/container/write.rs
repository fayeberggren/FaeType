//! Writing font files (OpenType 1.9, "OpenType Font File"): the table
//! directory in tag order, each table on four bytes with zeros after it,
//! the checksums, and `head`'s `checkSumAdjustment`.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};

use super::super::tables::{Directory, Error, Result, Tag, slice, u32_at};
use crate::compress::Limits;

const HEAD: Tag = Tag::new(b"head");

/// Where `checkSumAdjustment` lies in `head`.
const ADJUSTMENT: usize = 8;

/// A face of a font file, taken apart: its sfnt version and its tables.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Sfnt<'a> {
    pub version: u32,
    pub tables: BTreeMap<Tag, Cow<'a, [u8]>>,
}

impl<'a> Sfnt<'a> {
    /// The face of `data` whose table directory starts at `offset`, as
    /// [`open`](super::open) gives it, its tables borrowed. O(t log t) for
    /// t tables.
    pub fn read(data: &'a [u8], offset: usize) -> Result<Sfnt<'a>> {
        let directory = Directory::parse(data, offset)?;
        let tables = directory.records(data).into_iter().map(|record| {
            let table = slice(data, record.offset as usize, record.length as usize)?;
            Ok((record.tag, Cow::Borrowed(table)))
        });
        Ok(Sfnt {
            version: directory.version,
            tables: tables.collect::<Result<_>>()?,
        })
    }
}

/// A table's checksum: the sum of its big-endian 32-bit words, zeros after
/// its last byte. `head`'s is that of its `checkSumAdjustment` 0, so take
/// that field, at byte 8, from this sum. O(n) for n bytes.
pub fn checksum(table: &[u8]) -> u32 {
    let (words, rest) = table.as_chunks();
    let mut last = [0; 4];
    last[..rest.len()].copy_from_slice(rest);
    (words.iter().chain([&last])).fold(0, |sum, &word| sum.wrapping_add(u32::from_be_bytes(word)))
}

/// Appends a table directory of `version` to `out`, its records in the
/// order given: each a tag, a checksum, an offset in the file, and a
/// length. O(t) for t tables.
pub(super) fn directory(
    out: &mut Vec<u8>,
    version: u32,
    records: impl ExactSizeIterator<Item = (Tag, [u32; 3])>,
) {
    let count = records.len();
    // The search fields, wrapping as 16-bit fields do for 4.096 tables or
    // more; readers ignore them.
    let power = count.checked_ilog2().unwrap_or(0) as usize;
    let search = 16 << power;
    out.extend(version.to_be_bytes());
    for field in [count, search, power, (16 * count).wrapping_sub(search)] {
        out.extend((field as u16).to_be_bytes());
    }
    for (tag, fields) in records {
        out.extend(tag.0);
        out.extend(fields.map(u32::to_be_bytes).as_flattened());
    }
}

/// The font file of `faces`: an sfnt for one, a collection for any other
/// number, in which equal tables of one tag lie once. `head`'s
/// `checkSumAdjustment` is set in an sfnt and 0 in a collection, whose
/// readers ignore it. A file past [`Limits::MAX_FONT`] is not made, counting
/// tables from different places before they prove equal: tables that
/// overlap in the file they were read from can ask for any size. O(t + n)
/// for t tables and the n bytes they lie in, those in one place once.
pub fn write(faces: &[Sfnt]) -> Result<Vec<u8>> {
    let tables = faces.iter().flat_map(|face| &face.tables);
    write_in_order(faces, tables.map(|(&tag, table)| (tag, &**table)))
}

/// [`write()`] with the tables of `faces` stored as `tables` lists them all.
pub(super) fn write_in_order<'a>(
    faces: &[Sfnt],
    tables: impl Iterator<Item = (Tag, &'a [u8])>,
) -> Result<Vec<u8>> {
    let header = if faces.len() == 1 {
        0
    } else {
        12 + 4 * faces.len()
    };
    let sizes = faces.iter().map(|face| 12 + 16 * face.tables.len());
    let mut end = header + sizes.clone().sum::<usize>();
    let mut read = end;
    let mut sum = 0u32;
    let mut stored = Vec::new();
    // Each table's checksum and offset, by its place in memory, which finds
    // those a collection's faces share without reading them, and by its
    // bytes.
    let (mut places, mut contents) = (HashMap::new(), HashMap::new());
    for (tag, table) in tables {
        places.entry((tag, &raw const *table)).or_insert_with(|| {
            read += table.len();
            *contents.entry((tag, table)).or_insert_with(|| {
                let mut own = checksum(table);
                if tag == HEAD {
                    own = own.wrapping_sub(u32_at(table, ADJUSTMENT).unwrap_or(0));
                }
                sum = sum.wrapping_add(own);
                stored.push((tag, table));
                let offset = end as u32;
                end += table.len().next_multiple_of(4);
                [own, offset]
            })
        });
        if read.max(end) as u64 > Limits::MAX_FONT {
            return Err(Error::Limit("font file size"));
        }
    }
    let mut out = Vec::with_capacity(end);
    if faces.len() != 1 {
        out.extend(b"ttcf\0\x01\0\0");
        out.extend((faces.len() as u32).to_be_bytes());
        let mut at = header as u32;
        for size in sizes {
            out.extend(at.to_be_bytes());
            at += size as u32;
        }
    }
    for face in faces {
        let records = face.tables.iter().map(|(&tag, table)| {
            let [sum, offset] = places[&(tag, &raw const **table)];
            (tag, [sum, offset, table.len() as u32])
        });
        directory(&mut out, face.version, records);
    }
    let adjustment = match faces {
        [_] => 0xb1b0_afba_u32.wrapping_sub(sum.wrapping_add(checksum(&out))),
        _ => 0,
    };
    for (tag, table) in stored {
        let at = out.len();
        out.extend(table);
        if tag == HEAD {
            if let Some(field) = out[at..].get_mut(ADJUSTMENT..ADJUSTMENT + 4) {
                field.copy_from_slice(&adjustment.to_be_bytes());
            }
        }
        out.resize(out.len().next_multiple_of(4), 0);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::super::{Format, faces, format, open};
    use super::*;

    const TRUETYPE: u32 = 0x0001_0000;

    fn face<'a>(tables: &[(&[u8; 4], &'a [u8])]) -> Sfnt<'a> {
        let tables = tables.iter();
        Sfnt {
            version: TRUETYPE,
            tables: tables
                .map(|&(tag, table)| (Tag::new(tag), Cow::Borrowed(table)))
                .collect(),
        }
    }

    #[test]
    fn sums_words_and_a_last_part_of_one() {
        assert_eq!(checksum(&[]), 0);
        assert_eq!(checksum(&[0, 0, 0, 1, 0xff, 0xff, 0xff, 0xff]), 0);
        assert_eq!(checksum(&[0, 0, 0, 1, 2]), 0x0200_0001);
    }

    #[test]
    fn writes_sorted_padded_tables_with_their_checksums() {
        let head = [[7; 12], [0; 12]].concat();
        let file = write(&[face(&[(b"maxp", &[1, 2, 3, 4, 5]), (b"head", &head)])]).unwrap();
        let mut expected = vec![0, 1, 0, 0, 0, 2, 0, 32, 0, 1, 0, 0];
        // The sum of `head` leaves out its third word.
        expected.extend([
            b'h', b'e', b'a', b'd', 14, 14, 14, 14, 0, 0, 0, 44, 0, 0, 0, 24,
        ]);
        expected.extend([b'm', b'a', b'x', b'p', 6, 2, 3, 4, 0, 0, 0, 68, 0, 0, 0, 5]);
        assert_eq!(file[..44], expected);
        assert_eq!(file[44..52], [7; 8]);
        assert_eq!(
            file[56..],
            [&[0; 12][..], &[1, 2, 3, 4, 5, 0, 0, 0]].concat()
        );
        // The whole file, `checkSumAdjustment` in it, sums to the constant
        // of the `head` chapter.
        assert_eq!(checksum(&file), 0xb1b0_afba);
        let read = Sfnt::read(&file, 0).unwrap();
        assert_eq!(write(&[read]).unwrap(), file);
        // A `head` too short for the field, and a face of no tables.
        assert_eq!(
            write(&[face(&[(b"head", &[1; 11])])]).unwrap()[28..],
            *b"\x01\x01\x01\x01\x01\x01\x01\x01\x01\x01\x01\0"
        );
        assert_eq!(write(&[face(&[])]).unwrap().len(), 12);
    }

    #[test]
    fn writes_equal_tables_of_a_collection_once() {
        let (glyf, copy, other, head) = ([1; 8], [1; 8], [2; 8], [9; 12]);
        let faces_of = [
            face(&[(b"glyf", &glyf), (b"head", &head)]),
            face(&[(b"glyf", &glyf), (b"loca", &glyf)]),
            face(&[(b"glyf", &copy), (b"loca", &other)]),
        ];
        let file = write(&faces_of).unwrap();
        assert_eq!(format(&file), Ok(Format::Collection));
        assert_eq!(faces(&file), Ok(3));
        // One `glyf`, a `loca` of its bytes and another, and `head`.
        assert_eq!(file.len(), 12 + 3 * 4 + 3 * 12 + 6 * 16 + 3 * 8 + 12);
        let read = |index| {
            let opened = open(&file, index).unwrap();
            Sfnt::read(&file, opened.offset).unwrap()
        };
        assert_eq!([read(1), read(2)], faces_of[1..]);
        assert_eq!(
            read(0).tables[&Tag::new(b"glyf")],
            faces_of[0].tables[&Tag::new(b"glyf")]
        );
        // `checkSumAdjustment` is 0.
        assert_eq!(
            read(0).tables[&HEAD][..],
            [9, 9, 9, 9, 9, 9, 9, 9, 0, 0, 0, 0]
        );
        assert_eq!(write(&[]).unwrap().len(), 12);
    }

    #[test]
    fn makes_no_file_past_the_limit() {
        // 257 tables that are the same MiB of the file they come from.
        let mib = vec![0; 1 << 20];
        let tables = (0..257u32).map(|i| (Tag(i.to_be_bytes()), Cow::Borrowed(&mib[..])));
        let tables = tables.collect();
        let large = Sfnt {
            version: TRUETYPE,
            tables,
        };
        assert_eq!(write(&[large]), Err(Error::Limit("font file size")));
    }
}
