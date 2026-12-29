//! Font containers (`docs/design.md`, Containers): sfnt, TTC/OTC
//! collections, WOFF, WOFF2, and a `CFF ` table alone, for which an sfnt
//! that holds it is made. `cff` writes the tables such a font lacks.
//!
//! An sfnt or a collection's face is read in place, its table directory
//! at an offset of the file, checksums ignored. WOFF and WOFF2 decode into
//! a reconstructed sfnt, the first table a face lists of each tag, through
//! `src/compress/`, whose total size is bounded before anything is
//! allocated: from each table's `origLength` for WOFF, and for WOFF2 from
//! each table's length in the Brotli stream and, for a transformed `glyf`,
//! from its glyph count and its streams' sizes. What decoding may take in
//! all follows from the file's size ([`Limits::font`]). WOFF2's
//! `totalSfntSize` is only a reference, as W3C WOFF2 requires, so a
//! correctly decoded font never fails on it.
//!
//! [`tables`] decodes only the tables a caller names of the faces of a WOFF
//! or WOFF2 file, listing the others with their lengths: WOFF inflates only
//! those, and WOFF2 runs its Brotli stream once for all the faces, only as
//! far as the last table read for them ends, and rebuilds a transformed
//! `glyf` and `loca` only for those tables or a transformed `hmtx`. The
//! directory's checks, and those of what is decoded, are made as for the
//! whole face, but for WOFF2's limit on the size of the sfnt the whole face
//! makes, which only [`open`] builds.
//!
//! [`write()`] makes a font file of the tables of one or several faces, with
//! the checksums other programs ask for. [`to_woff`] and [`to_woff2`]
//! compress a font file, and [`unpack`] makes one that every program reads
//! of a compressed one:
//!
//! ```no_run
//! use faetype::container;
//!
//! let font = std::fs::read("Font.ttf")?;
//! std::fs::write("Font.woff2", container::to_woff2(&font)?)?;
//! let web = std::fs::read("Other.woff")?;
//! std::fs::write("Other.ttf", container::unpack(&web)?)?;
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! A WOFF2 `head` beside a transformed `glyf` always gives the offset size
//! of the `loca` listed with it: the rebuilt one's, whose offsets take four
//! bytes when two do not reach the end of `glyf`, or, when it is not
//! rebuilt, the one the transform states. Asking for `head` thus runs the
//! stream to that `glyf`'s end.

pub(crate) mod cff;
mod woff;
mod woff2;
mod write;

use std::borrow::Cow;
use std::ops::Range;

use super::tables::{Error, Reader, Result, Tag, slice};
use crate::compress::{self, Inflate, Limits};

pub use woff::to_woff;
pub use woff2::to_woff2;
pub use write::{Sfnt, checksum, write};

/// What a font file is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Sfnt,
    Collection,
    Woff,
    Woff2,
    /// A bare `CFF ` table, as PDF files embed fonts.
    Cff,
}

/// The format of `data` by its first four bytes. O(1).
pub fn format(data: &[u8]) -> Result<Format> {
    Ok(match &slice(data, 0, 4)?.try_into().expect("4 bytes") {
        b"ttcf" => Format::Collection,
        b"wOFF" => Format::Woff,
        b"wOF2" => Format::Woff2,
        b"OTTO" | b"true" | [0, 1, 0, 0] => Format::Sfnt,
        // Version 1.0, and the size of a header, which holds these bytes.
        [1, 0, 4..=255, _] => Format::Cff,
        _ => return Err(Error::Malformed("not a font file")),
    })
}

/// The faces in `data`. O(1).
pub fn faces(data: &[u8]) -> Result<u32> {
    match format(data)? {
        Format::Sfnt | Format::Woff | Format::Cff => Ok(1),
        Format::Collection => Reader::at(data, 8)?.u32(),
        Format::Woff2 => woff2::faces(data),
    }
}

/// A face's sfnt bytes, borrowed from the file or made, and where its table
/// directory starts in them.
#[derive(Debug)]
pub struct Opened<'a> {
    pub data: Cow<'a, [u8]>,
    pub offset: usize,
}

/// Face `index` of `data`. O(1) for an sfnt or a collection, O(output
/// bytes) for WOFF, WOFF2, and a bare CFF, of whose sfnt `CFF ` is the one
/// table.
pub fn open(data: &[u8], index: u32) -> Result<Opened<'_>> {
    let past = Error::Malformed("face index past the file");
    match format(data)? {
        Format::Sfnt if index == 0 => Ok(Opened {
            data: Cow::Borrowed(data),
            offset: 0,
        }),
        Format::Collection => {
            let mut reader = Reader::at(data, 8)?;
            let count = reader.u32()?;
            if index >= count {
                return Err(Error::Malformed("face index past the collection"));
            }
            let offset = Reader::at(data, 12 + 4 * index as usize)?.u32()? as usize;
            Ok(Opened {
                data: Cow::Borrowed(data),
                offset,
            })
        }
        Format::Woff if index == 0 => Ok(Opened {
            data: Cow::Owned(woff::open(data)?),
            offset: 0,
        }),
        Format::Woff2 => Ok(Opened {
            data: Cow::Owned(woff2::open(data, index)?),
            offset: 0,
        }),
        Format::Cff if index == 0 => {
            let tables = vec![Table {
                tag: cff::CFF,
                // A longer one is past what [`sfnt`] makes.
                length: u32::try_from(data.len()).unwrap_or(u32::MAX),
                data: Some(Cow::Borrowed(data)),
            }];
            Ok(Opened {
                data: Cow::Owned(sfnt(&Decoded {
                    flavor: cff::OTTO,
                    tables,
                })?),
                offset: 0,
            })
        }
        _ => Err(past),
    }
}

/// The font file in `data` as every program reads one: an sfnt or a
/// collection as it is, a WOFF or WOFF2 file decompressed, with the
/// checksums that its tables have and without the metadata and private data
/// that such a file may hold. A bare `CFF ` table comes in an sfnt that holds
/// it alone, though most programs need other tables too. O(1) for the first
/// two, O(output bytes) for the others.
pub fn unpack(data: &[u8]) -> Result<Cow<'_, [u8]>> {
    Ok(match format(data)? {
        Format::Sfnt | Format::Collection => Cow::Borrowed(data),
        Format::Woff => Cow::Owned(woff::unpack(data)?),
        Format::Woff2 => Cow::Owned(woff2::unpack(data)?),
        Format::Cff => {
            let tables = [(cff::CFF, Cow::Borrowed(data))].into();
            let version = cff::OTTO;
            Cow::Owned(write(&[Sfnt { version, tables }])?)
        }
    })
}

/// The WOFF or WOFF2 file `file` that an encoder made, once it unpacks: a font
/// that shrank so far that [`Limits::font`] refuses the file is an error.
/// O(n) for n bytes of the font.
fn unpackable(file: Vec<u8>) -> Result<Vec<u8>> {
    match unpack(&file).map(drop) {
        Err(Error::Limit(_)) => Err(Error::Limit("what readers decode of so small a file")),
        unpacked => unpacked.map(|()| file),
    }
}

/// A table of a decoded WOFF or WOFF2 face: its tag, its length, and its
/// data when it was decoded.
#[derive(Debug)]
pub struct Table<'a> {
    pub tag: Tag,
    /// Its length in the face's sfnt: its data's when decoded, or a
    /// transformed `glyf`'s or `loca`'s when rebuilt for another table,
    /// else the `origLength` its directory gives: for WOFF2's transformed
    /// `glyf`, its length in the font before compression, which the rebuilt
    /// table may differ from (W3C WOFF2, 5.1), as may a `loca` rebuilt with
    /// longer offsets, and a `head` of more than 54 bytes that states another
    /// offset size.
    pub length: u32,
    pub data: Option<Cow<'a, [u8]>>,
}

/// A face decoded from a WOFF or WOFF2 file: its sfnt flavor and its
/// tables in tag order, the first the face lists of each tag.
#[derive(Debug)]
pub struct Decoded<'a> {
    pub flavor: u32,
    pub tables: Vec<Table<'a>>,
}

/// Those of the faces `faces` that the WOFF or WOFF2 file `data` has, each
/// with only the tables `wanted` names decoded and the others listed by tag
/// and length.
/// `stream` takes what a WOFF2 file's faces share, from which they borrow
/// their tables. That stream runs once for all of them, here; the rest is
/// done as you take each face. A file whose stream fails gives no face.
/// O(f + t × w + t log t) for f faces that list t tables and w wanted, plus the
/// decoded bytes: WOFF's wanted tables, and WOFF2's stream up to the end of
/// the last table read for them, a transformed `glyf` for `head` among those,
/// with `glyf` and `loca` rebuilt for each face of which one of them or a
/// transformed `hmtx` is wanted.
pub fn tables<'a>(
    data: &'a [u8],
    faces: Range<u32>,
    wanted: &'a [Tag],
    stream: &'a mut Vec<u8>,
) -> Result<Box<dyn Iterator<Item = Result<Decoded<'a>>> + 'a>> {
    let wanted = Some(wanted);
    match format(data)? {
        Format::Woff => {
            let faces = faces.start..faces.end.min(1);
            Ok(Box::new(faces.map(move |_| woff(data, wanted))))
        }
        Format::Woff2 => Ok(Box::new(woff2::decode(data, faces, wanted, stream)?)),
        _ => Err(Error::Malformed("not a WOFF or WOFF2 file")),
    }
}

/// Whether the tables `wanted`, all of them for `None`, hold `tag`. O(w) for
/// w tables wanted.
fn wants(wanted: Option<&[Tag]>, tag: Tag) -> bool {
    wanted.is_none_or(|wanted| wanted.contains(&tag))
}

/// The sfnt of `face`, whose every table is decoded, each 4-byte aligned,
/// with zero checksums; one past [`Limits::MAX_FONT`] is not made. O(n) for
/// n output bytes.
fn sfnt(face: &Decoded) -> Result<Vec<u8>> {
    let tables = &face.tables;
    let count = tables.len();
    let size = 12
        + 16 * count as u64
        + tables
            .iter()
            .map(|t| u64::from(t.length).next_multiple_of(4))
            .sum::<u64>();
    if size > Limits::MAX_FONT {
        return Err(Error::Limit("decoded font size"));
    }
    let mut out = Vec::with_capacity(size as usize);
    let mut offset = 12 + 16 * count as u32;
    let records = tables.iter().map(|table| {
        let fields = [0, offset, table.length];
        offset += table.length.next_multiple_of(4);
        (table.tag, fields)
    });
    write::directory(&mut out, face.flavor, records);
    for table in tables {
        out.extend(table.data.as_deref().expect("every table decoded"));
        out.resize(out.len().next_multiple_of(4), 0);
    }
    Ok(out)
}

/// A parsed WOFF 1.0 directory entry.
pub(super) struct WoffEntry {
    pub(super) tag: Tag,
    pub(super) offset: usize,
    pub(super) compressed: usize,
    pub(super) original: u32,
}

/// A parsed and validated WOFF 1.0 header and deduplicated table list.
pub(super) struct WoffHeader {
    pub(super) flavor: u32,
    pub(super) entries: Vec<WoffEntry>,
    pub(super) limits: Limits,
}

/// Parses and validates a WOFF 1.0 header and directory: rejects tables longer
/// compressed than uncompressed, overlapping stored ranges, and total decoded
/// size past [`Limits::font`], and keeps the first of duplicate tags sorted by
/// tag. O(t log t) for t tables.
pub(super) fn parse_woff(data: &[u8]) -> Result<WoffHeader> {
    let mut reader = Reader::at(data, 4)?;
    let flavor = reader.u32()?;
    let _length = reader.u32()?;
    let count = usize::from(reader.u16()?);
    reader.skip(2 + 4 + 4 + 12 + 8)?;
    let mut entries = Vec::with_capacity(count.min(data.len() / 20));
    let limits = Limits::font(data.len());
    let mut total = 12 + 16 * count as u64;
    for _ in 0..count {
        let tag = reader.tag()?;
        let offset = reader.u32()? as usize;
        let compressed = reader.u32()? as usize;
        let original = reader.u32()?;
        let _checksum = reader.u32()?;
        if compressed > original as usize {
            return Err(Error::Malformed("WOFF table longer compressed"));
        }
        total += u64::from(original).next_multiple_of(4);
        if total > limits.output {
            return Err(Error::Limit("decoded font size"));
        }
        slice(data, offset, compressed)?;
        entries.push(WoffEntry {
            tag,
            offset,
            compressed,
            original,
        });
    }
    // W3C WOFF 1.0, section 5, rejects tables that overlap: each would
    // inflate the bytes they share again.
    let mut stored: Vec<_> = entries
        .iter()
        .filter(|entry| entry.compressed > 0)
        .map(|entry| entry.offset..entry.offset + entry.compressed)
        .collect();
    stored.sort_unstable_by_key(|range| range.start);
    if stored.windows(2).any(|pair| pair[0].end > pair[1].start) {
        return Err(Error::Malformed("WOFF tables overlap"));
    }
    // A stable sort keeps the first of two tables with one tag first.
    entries.sort_by_key(|entry| entry.tag);
    entries.dedup_by_key(|entry| entry.tag);
    Ok(WoffHeader {
        flavor,
        entries,
        limits,
    })
}

/// A WOFF file's face, only the tables `wanted` names decoded, all of them
/// for `None`, the first of each tag: inflated as zlib when its compressed
/// length is below its original one, else stored. O(t log t + t × w) for t
/// tables and w wanted, plus the decoded tables' bytes.
fn woff<'a>(data: &'a [u8], wanted: Option<&[Tag]>) -> Result<Decoded<'a>> {
    let WoffHeader {
        flavor,
        entries,
        mut limits,
    } = parse_woff(data)?;
    let mut tables = Vec::with_capacity(entries.len());
    let mut inflate = Inflate::zlib(&[], 0);
    for entry in entries {
        let stored = &data[entry.offset..entry.offset + entry.compressed];
        let table = if !wants(wanted, entry.tag) {
            None
        } else if stored.len() == entry.original as usize {
            Some(Cow::Borrowed(stored))
        } else {
            let mut out = vec![0; entry.original as usize];
            inflate.reset_zlib(stored, limits.work);
            let end = inflate
                .decompress(&mut out, 0)
                .map_err(|error| failed(error, "WOFF table stream"))?;
            limits.work = inflate.work_left();
            if !inflate.done() || end != out.len() {
                return Err(Error::Malformed("WOFF table length"));
            }
            Some(Cow::Owned(out))
        };
        tables.push(Table {
            tag: entry.tag,
            length: entry.original,
            data: table,
        });
    }
    Ok(Decoded { flavor, tables })
}

/// The error of a face whose stream ended with `error`, `corrupt` when it
/// breaks its format.
fn failed(error: compress::Error, corrupt: &'static str) -> Error {
    match error {
        compress::Error::Corrupt(_) => Error::Malformed(corrupt),
        compress::Error::LimitExceeded => Error::Limit("work of decoding a font"),
    }
}

#[cfg(test)]
pub mod tests {
    use super::super::tables::tests::{Bytes, sfnt as build_sfnt};
    use super::super::tables::{Directory, Font};
    use super::*;

    /// The first face of the WOFF or WOFF2 file `data`, the tables `wanted`
    /// decoded.
    pub fn first_face(data: &[u8], wanted: &[Tag]) -> Result<Decoded<'static>> {
        let mut stream = Vec::new();
        let face = tables(data, 0..1, wanted, &mut stream)?.next().unwrap()?;
        let tables = face.tables.into_iter().map(|table| Table {
            data: table.data.map(|data| Cow::Owned(data.into_owned())),
            ..table
        });
        Ok(Decoded {
            flavor: face.flavor,
            tables: tables.collect(),
        })
    }

    #[test]
    fn unpacks_a_bare_cff_into_an_sfnt() {
        let cff = [1, 0, 4, 1, 0];
        let font = unpack(&cff).unwrap();
        let face = Sfnt::read(&font, 0).unwrap();
        assert_eq!(face.version, cff::OTTO);
        assert_eq!(face.tables, [(cff::CFF, Cow::Borrowed(&cff[..]))].into());
        for file in [to_woff(&cff, 0), to_woff2(&cff)] {
            assert_eq!(unpack(&file.unwrap()), Ok(Cow::Borrowed(&*font)));
        }
    }

    #[test]
    fn makes_no_file_that_it_would_refuse_to_open() {
        // 20 MB of zeros make a few bytes, which may decode to 16 MiB.
        let font = build_sfnt(0x0001_0000, &[(b"cvt ", vec![0; 20_000_000])]);
        let past = Err(Error::Limit("what readers decode of so small a file"));
        assert_eq!(to_woff(&font, 0), past);
        assert_eq!(to_woff2(&font), past);
        let font = build_sfnt(0x0001_0000, &[(b"cvt ", vec![0; 16_000_000])]);
        assert!(to_woff(&font, 0).is_ok() && to_woff2(&font).is_ok());
    }

    #[test]
    fn opens_sfnts_and_collection_faces() {
        let a = build_sfnt(0x0001_0000, &[(b"head", vec![1; 4])]);
        let b = build_sfnt(u32::from_be_bytes(*b"OTTO"), &[(b"CFF ", vec![2; 8])]);
        assert_eq!(format(&a), Ok(Format::Sfnt));
        assert_eq!(faces(&a), Ok(1));
        assert!(open(&a, 1).is_err());
        // A collection of both, each directory moved past the header.
        let header = 12 + 8;
        let mut collection = Bytes::default();
        collection.tag(b"ttcf").u16(2).u16(0).u32(2);
        collection.u32(header as u32).u32((header + a.len()) as u32);
        let mut moved = |font: &[u8], at: usize| {
            let mut font = font.to_vec();
            // Table offsets count from the file's start.
            let count = u16::from_be_bytes([font[4], font[5]]) as usize;
            for record in 0..count {
                let field = 12 + 16 * record + 8;
                let offset =
                    u32::from_be_bytes(font[field..field + 4].try_into().unwrap()) + at as u32;
                font[field..field + 4].copy_from_slice(&offset.to_be_bytes());
            }
            collection.bytes(&font);
        };
        moved(&a, header);
        moved(&b, header + a.len());
        let file = collection.0;
        assert_eq!(faces(&file), Ok(2));
        let face = open(&file, 1).unwrap();
        let directory = Directory::parse(&face.data, face.offset).unwrap();
        assert_eq!(
            Font::new(&face.data, &directory).table(Tag::new(b"CFF ")),
            Some(&[2u8; 8][..])
        );
        assert!(open(&file, 2).is_err());
    }

    #[test]
    fn keeps_the_first_of_two_woff_tables_with_one_tag() {
        let mut woff = Bytes::default();
        woff.tag(b"wOFF").u32(0x0001_0000).u32(0).u16(3);
        woff.bytes(&[0; 30]);
        let first = 44 + 3 * 20;
        for (tag, at) in [(b"name", 0), (b"head", 4), (b"name", 8)] {
            woff.tag(tag).u32(first + at).u32(4).u32(4).u32(0);
        }
        woff.bytes(&[1; 4]).bytes(&[2; 4]).bytes(&[3; 4]);
        let [head, name] = [Tag::new(b"head"), Tag::new(b"name")];
        let face = first_face(&woff.0, &[head, name]).unwrap();
        let held = face.tables.iter().map(|t| (t.tag, t.data.as_deref()));
        assert!(held.eq([(head, Some(&[2; 4][..])), (name, Some(&[1; 4][..]))]));
        // The first outside the file rejects the face.
        woff.0[44 + 4..44 + 8].copy_from_slice(&1000u32.to_be_bytes());
        assert!(first_face(&woff.0, &[head]).is_err());
    }

    /// A WOFF whose tables, of the tags given, have the data between two
    /// offsets past the directory and its length decoded.
    fn woff_of(tables: &[(&[u8; 4], [usize; 2], u32)], data: &[u8]) -> Vec<u8> {
        let mut woff = Bytes::default();
        woff.tag(b"wOFF").u32(0x0001_0000).u32(0);
        woff.u16(tables.len() as u16).bytes(&[0; 30]);
        let first = 44 + 20 * tables.len();
        for (tag, [start, end], length) in tables {
            woff.tag(tag).u32((first + start) as u32);
            woff.u32((end - start) as u32).u32(*length).u32(0);
        }
        woff.bytes(data);
        woff.0
    }

    #[test]
    fn rejects_woff_tables_that_overlap() {
        let open = |tables: &[_]| open(&woff_of(tables, &[7; 8]), 0).map(|_| ());
        let overlap = Err(Error::Malformed("WOFF tables overlap"));
        assert_eq!(open(&[(b"abcd", [4, 8], 4), (b"name", [0, 4], 4)]), Ok(()));
        assert_eq!(open(&[(b"abcd", [3, 8], 5), (b"name", [0, 4], 4)]), overlap);
        assert_eq!(open(&[(b"abcd", [0, 4], 4), (b"name", [0, 4], 4)]), overlap);
        // An empty one shares no byte.
        assert_eq!(open(&[(b"abcd", [2, 2], 0), (b"name", [0, 4], 4)]), Ok(()));
    }

    /// The zlib stream of 517 zeros after `blocks` empty blocks, all of the
    /// fixed code.
    fn zeros_after(blocks: usize) -> Vec<u8> {
        // A block's header and its end; the last holds a zero and two
        // matches of 258 at distance 1.
        let last = [
            "110",
            "00110000",
            "1100010100000",
            "1100010100000",
            "0000000",
        ];
        let bits = ["010", "0000000"].concat().repeat(blocks) + &last.concat();
        let byte = |bits: &[u8]| {
            (bits.iter().rev()).fold(0, |byte, &bit| byte << 1 | u8::from(bit == b'1'))
        };
        let mut stream = vec![0x78, 0x01];
        stream.extend(bits.as_bytes().chunks(8).map(byte));
        stream.extend([2, 5, 0, 1]);
        stream
    }

    #[test]
    fn limits_the_work_of_a_woffs_tables_together() {
        let open = |first, second| {
            let [mut data, second] = [first, second].map(zeros_after);
            let middle = data.len();
            data.extend(second);
            let tables = [
                (b"abcd", [0, middle], 517),
                (b"name", [middle, data.len()], 517),
            ];
            let woff = woff_of(&tables, &data);
            open(&woff, 0).map(|face| face.data.len())
        };
        // 512 blocks, and one for each 256 bytes of the file.
        let size = 12 + 2 * 16 + 2 * 520;
        assert_eq!(open(400, 0), Ok(size));
        assert_eq!(open(0, 400), Ok(size));
        assert_eq!(open(400, 400), Err(Error::Limit("work of decoding a font")));
    }

    #[test]
    fn limits_a_woffs_decoded_size_by_its_file() {
        let data = zeros_after(0);
        let open = |length| {
            let woff = woff_of(&[(b"abcd", [0, data.len()], length)], &data);
            open(&woff, 0).map(|_| ())
        };
        let file = 44 + 20 + data.len() as u32;
        let most = (16 << 20) + 64 * file - 12 - 16;
        let size = Err(Error::Limit("decoded font size"));
        assert_eq!(open(most + 1), size);
        let stream = Err(Error::Malformed("WOFF table length"));
        assert_eq!(open(most), stream);
    }

    #[test]
    fn decodes_woff_tables_stored_and_compressed() {
        let mut woff = Bytes::default();
        woff.tag(b"wOFF")
            .u32(0x0001_0000)
            .u32(0)
            .u16(2)
            .u16(0)
            .u32(0)
            .u16(1)
            .u16(0);
        woff.u32(0).u32(0).u32(0).u32(0).u32(0);
        let first = 44 + 2 * 20;
        // A stored table, and one of 32 zero bytes as zlib writes it.
        let zeros = [0u8; 32];
        let deflated = [
            0x78, 0xda, 0x63, 0x60, 0xc0, 0x0f, 0x00, 0x00, 0x20, 0x00, 0x01,
        ];
        woff.tag(b"head").u32(first as u32).u32(4).u32(4).u32(0);
        woff.tag(b"maxp")
            .u32(first as u32 + 4)
            .u32(deflated.len() as u32)
            .u32(32)
            .u32(0);
        woff.bytes(&[9, 8, 7, 6]).bytes(&deflated);
        let face = open(&woff.0, 0).unwrap();
        let directory = Directory::parse(&face.data, 0).unwrap();
        let font = Font::new(&face.data, &directory);
        assert_eq!(font.table(Tag::new(b"head")), Some(&[9u8, 8, 7, 6][..]));
        assert_eq!(font.table(Tag::new(b"maxp")), Some(&zeros[..]));
        // Unpacked, it holds them too, each with its checksum.
        let font = unpack(&woff.0).unwrap();
        let directory = Directory::parse(&font, 0).unwrap();
        let font = Font::new(&font, &directory);
        assert_eq!(font.table(Tag::new(b"head")), Some(&[9u8, 8, 7, 6][..]));
        assert_eq!(font.table(Tag::new(b"maxp")), Some(&zeros[..]));
        // A compressed length past the original one is malformed.
        let mut bad = woff.0.clone();
        bad[44 + 20 + 8..44 + 20 + 12].copy_from_slice(&40u32.to_be_bytes());
        assert!(open(&bad, 0).is_err());
        assert!(first_face(&bad, &[Tag::new(b"head")]).is_err());
        // A table not asked for is listed with its length, its stream not
        // inflated: one that fails only fails the tables that ask for it.
        let mut corrupt = woff.0.clone();
        corrupt[first + 4] = 0x79;
        assert!(open(&corrupt, 0).is_err());
        assert!(first_face(&corrupt, &[Tag::new(b"maxp")]).is_err());
        let face = first_face(&corrupt, &[Tag::new(b"head")]).unwrap();
        assert_eq!(face.flavor, 0x0001_0000);
        let listed: Vec<_> = (face.tables.iter())
            .map(|t| (t.tag, t.length, t.data.as_deref()))
            .collect();
        assert_eq!(
            listed,
            [
                (Tag::new(b"head"), 4, Some(&[9u8, 8, 7, 6][..])),
                (Tag::new(b"maxp"), 32, None),
            ]
        );
        assert!(first_face(&build_sfnt(0x0001_0000, &[]), &[]).is_err());
    }
}
