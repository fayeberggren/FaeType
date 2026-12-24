//! Zero-copy, bounds-checked readers over font bytes (`docs/design.md`,
//! Tables).
//!
//! [`Font`] borrows a face's sfnt bytes and finds a table by its tag in the
//! [`Directory`] among them. Each table is a view over its bytes whose
//! accessors check every offset against the table's length and return a
//! [`Result`], so a malformed font fails at its first bad read; nothing here
//! is `unsafe`. [`layout`] reads the common structures of `GSUB` and `GPOS`
//! and `GDEF`; the other layout tables and the color and bitmap tables are
//! found through [`Font::table`] by the parts that read them.

pub mod base;
pub mod cff;
pub mod cmap;
pub mod colr;
pub mod cpal;
pub mod ebdt;
pub mod eblc;
pub mod glyf;
pub mod glyph_names;
pub mod gvar;
pub mod kern;
pub mod layout;
pub mod math;
pub mod metrics;
pub mod name;
pub mod sbix;
pub mod svg;
pub mod var;

use std::fmt;
use std::ops::Range;

/// The strikes of a bitmap table that are read, its first 1.024, since a
/// glyph that no strike draws looks for itself in every one: `EBLC` and
/// `CBLC` hold one for every size from 1 to 255 px at each of four bit
/// depths within it, and no real font measured has more than 9.
pub const MAX_STRIKES: usize = 1 << 10;

/// A table or axis tag: four bytes, usually ASCII.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Tag(pub [u8; 4]);

impl Tag {
    pub const fn new(bytes: &[u8; 4]) -> Tag {
        Tag(*bytes)
    }
}

impl fmt::Debug for Tag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "'{}'", String::from_utf8_lossy(&self.0))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The data breaks its format, for the stated reason.
    Malformed(&'static str),
    /// The data uses a feature FæType does not read.
    Unsupported(&'static str),
    /// The data passes one of FæType's untrusted-input limits, which it
    /// names.
    Limit(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Malformed(reason) => write!(f, "malformed font: {reason}"),
            Error::Unsupported(feature) => write!(f, "unsupported font: {feature}"),
            Error::Limit(limit) => write!(f, "font over a limit: {limit}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// The error of a read past the end of its data.
pub const TRUNCATED: Error = Error::Malformed("truncated");

/// A cursor over font bytes whose reads check the length.
#[derive(Clone, Copy, Debug)]
pub struct Reader<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    pub fn new(data: &'a [u8]) -> Reader<'a> {
        Reader { data, at: 0 }
    }

    /// A reader at `offset` of `data`, which may be its end.
    pub fn at(data: &'a [u8], offset: usize) -> Result<Reader<'a>> {
        if offset > data.len() {
            return Err(TRUNCATED);
        }
        Ok(Reader { data, at: offset })
    }

    pub fn offset(&self) -> usize {
        self.at
    }

    pub fn remaining(&self) -> usize {
        self.data.len() - self.at
    }

    pub fn skip(&mut self, count: usize) -> Result<()> {
        self.bytes(count).map(|_| ())
    }

    pub fn bytes(&mut self, count: usize) -> Result<&'a [u8]> {
        let end = self.at.checked_add(count).ok_or(TRUNCATED)?;
        let bytes = self.data.get(self.at..end).ok_or(TRUNCATED)?;
        self.at = end;
        Ok(bytes)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let bytes = self.bytes(N)?;
        Ok(bytes.try_into().expect("N bytes"))
    }

    pub fn u8(&mut self) -> Result<u8> {
        Ok(self.array::<1>()?[0])
    }

    pub fn i8(&mut self) -> Result<i8> {
        Ok(self.u8()? as i8)
    }

    pub fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_be_bytes(self.array()?))
    }

    pub fn i16(&mut self) -> Result<i16> {
        Ok(i16::from_be_bytes(self.array()?))
    }

    pub fn u24(&mut self) -> Result<u32> {
        let [a, b, c] = self.array()?;
        Ok(u32::from_be_bytes([0, a, b, c]))
    }

    pub fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_be_bytes(self.array()?))
    }

    pub fn i32(&mut self) -> Result<i32> {
        Ok(i32::from_be_bytes(self.array()?))
    }

    pub fn tag(&mut self) -> Result<Tag> {
        Ok(Tag(self.array()?))
    }

    /// A 16.16 fixed-point value.
    pub fn fixed(&mut self) -> Result<f32> {
        Ok(self.i32()? as f32 / 65536.0)
    }

    /// A 2.14 fixed-point value, as its raw `i16`.
    pub fn f2dot14(&mut self) -> Result<i16> {
        self.i16()
    }
}

/// `x` rounded to the nearest whole number, halves upward, as HarfBuzz and
/// fontTools round font values: −4,5 rounds to −4.
pub fn round(x: f32) -> f32 {
    (f64::from(x) + 0.5).floor() as f32
}

/// `length` bytes of `data` from `offset`.
pub fn slice(data: &[u8], offset: usize, length: usize) -> Result<&[u8]> {
    let end = offset.checked_add(length).ok_or(TRUNCATED)?;
    data.get(offset..end).ok_or(TRUNCATED)
}

/// The data from `offset` to the end.
pub fn from(data: &[u8], offset: usize) -> Result<&[u8]> {
    data.get(offset..).ok_or(TRUNCATED)
}

/// The `N` bytes at `offset` of `data`, zeros past its end, for a read of a
/// whole word where one may end sooner. O(N).
#[cold]
#[inline(never)]
pub fn padded<const N: usize>(data: &[u8], offset: usize) -> [u8; N] {
    let mut bytes = [0; N];
    for (to, from) in bytes.iter_mut().zip(data.iter().skip(offset)) {
        *to = *from;
    }
    bytes
}

pub fn u16_at(data: &[u8], offset: usize) -> Result<u16> {
    Reader::at(data, offset)?.u16()
}

pub fn i16_at(data: &[u8], offset: usize) -> Result<i16> {
    Reader::at(data, offset)?.i16()
}

pub fn u32_at(data: &[u8], offset: usize) -> Result<u32> {
    Reader::at(data, offset)?.u32()
}

/// The 16-bit number at `at` of `data`, `None` past its end: the lookups'
/// read, which, unlike [`u16_at`], builds no error to discard. O(1).
#[inline]
pub fn word(data: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_be_bytes(*data.get(at..)?.first_chunk()?))
}

/// As [`word`], of 32 bits.
#[inline]
pub fn long(data: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_be_bytes(*data.get(at..)?.first_chunk()?))
}

/// How many of the first `count` numbers `comes_before` holds for, which are
/// those from 0 up to some one: a slice's `partition_point` for records of any
/// size. O(log count).
#[inline]
pub fn partition_point(count: usize, comes_before: impl Fn(usize) -> bool) -> usize {
    let (mut low, mut high) = (0, count);
    while low < high {
        let middle = low.midpoint(high);
        if comes_before(middle) {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    low
}

/// A table's place in the font's bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Record {
    pub tag: Tag,
    pub offset: u32,
    pub length: u32,
}

impl Record {
    /// The one that a directory has as `bytes`, whose second word is a checksum.
    fn read(bytes: &[u8; 16]) -> Record {
        let word =
            |at| u32::from_be_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
        Record {
            tag: Tag([bytes[0], bytes[1], bytes[2], bytes[3]]),
            offset: word(8),
            length: word(12),
        }
    }

    /// Where the table lies, if that is within `size` bytes.
    fn place(&self, size: usize) -> Option<Range<usize>> {
        let end = u64::from(self.offset) + u64::from(self.length);
        (end <= size as u64).then_some(self.offset as usize..end as usize)
    }
}

/// A face's table directory, which is read where a table is asked for: where its
/// records lie in the font's bytes. A table that lies outside those counts as not
/// there, and of two with one tag the first counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Directory {
    /// The sfnt version: 0x00010000 or `true` for TrueType outlines,
    /// `OTTO` for CFF.
    pub version: u32,
    count: u16,
    start: usize,
}

/// The records of a directory that are read, its first ones. No font measured has
/// more than 28.
pub const MAX_TABLES: u16 = 256;

/// The sfnt versions a face may start with.
const SFNT_VERSIONS: [u32; 3] = [
    0x0001_0000,
    u32::from_be_bytes(*b"OTTO"),
    u32::from_be_bytes(*b"true"),
];

impl Directory {
    /// The directory at `offset` of `data`. O(1).
    pub fn parse(data: &[u8], offset: usize) -> Result<Directory> {
        let mut reader = Reader::at(data, offset)?;
        let version = reader.u32()?;
        if !SFNT_VERSIONS.contains(&version) {
            return Err(Error::Malformed("not an sfnt"));
        }
        let count = reader.u16()?;
        reader.skip(6)?;
        let start = reader.offset();
        reader.skip(16 * usize::from(count))?;
        Ok(Directory {
            version,
            count: count.min(MAX_TABLES),
            start,
        })
    }

    /// The records in `data`, the bytes that it was read from.
    fn listed<'a>(&self, data: &'a [u8]) -> &'a [[u8; 16]] {
        let end = self.start + 16 * usize::from(self.count);
        let records = data.get(self.start..end).unwrap_or(&[]);
        records.as_chunks().0
    }

    /// Those that count in `data`, sorted by tag. O(n log n) for n tables.
    pub fn records(&self, data: &[u8]) -> Vec<Record> {
        let records = self.listed(data).iter().map(Record::read);
        let mut records: Vec<_> = records
            .filter(|record| record.place(data.len()).is_some())
            .collect();
        // A stable sort keeps the first of two records with one tag first.
        records.sort_by_key(|record| record.tag);
        records.dedup_by_key(|record| record.tag);
        records
    }
}

/// A face's bytes and its directory.
#[derive(Clone, Copy, Debug)]
pub struct Font<'a> {
    data: &'a [u8],
    directory: Directory,
}

impl<'a> Font<'a> {
    pub fn new(data: &'a [u8], directory: &Directory) -> Font<'a> {
        Font {
            data,
            directory: *directory,
        }
    }

    pub fn data(&self) -> &'a [u8] {
        self.data
    }

    /// The bytes of table `tag`, `None` when the face has none. O(n) for n
    /// tables, at most [`MAX_TABLES`].
    pub fn table(&self, tag: Tag) -> Option<&'a [u8]> {
        self.data.get(self.place(tag)?)
    }

    /// Where those bytes lie in the font's. O(as for it).
    pub fn place(&self, tag: Tag) -> Option<Range<usize>> {
        let records = self.directory.listed(self.data).iter();
        records
            .filter(|record| record[..4] == tag.0)
            .find_map(|record| Record::read(record).place(self.data.len()))
    }

    /// As [`Font::place`], where the table passes `check`.
    pub(crate) fn valid(
        &self,
        tag: Tag,
        check: impl FnOnce(&[u8]) -> bool,
    ) -> Option<Range<usize>> {
        let place = self.place(tag)?;
        check(&self.data[place.clone()]).then_some(place)
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// Big-endian bytes, written field by field.
    #[derive(Default)]
    pub struct Bytes(pub Vec<u8>);

    impl Bytes {
        pub fn u8(&mut self, value: u8) -> &mut Self {
            self.0.push(value);
            self
        }

        pub fn u16(&mut self, value: u16) -> &mut Self {
            self.0.extend(value.to_be_bytes());
            self
        }

        pub fn i16(&mut self, value: i16) -> &mut Self {
            self.0.extend(value.to_be_bytes());
            self
        }

        pub fn u24(&mut self, value: u32) -> &mut Self {
            self.0.extend(&value.to_be_bytes()[1..]);
            self
        }

        pub fn u32(&mut self, value: u32) -> &mut Self {
            self.0.extend(value.to_be_bytes());
            self
        }

        pub fn i32(&mut self, value: i32) -> &mut Self {
            self.0.extend(value.to_be_bytes());
            self
        }

        pub fn tag(&mut self, tag: &[u8; 4]) -> &mut Self {
            self.0.extend(tag);
            self
        }

        pub fn bytes(&mut self, bytes: &[u8]) -> &mut Self {
            self.0.extend(bytes);
            self
        }

        pub fn len(&self) -> usize {
            self.0.len()
        }

        pub fn is_empty(&self) -> bool {
            self.0.is_empty()
        }
    }

    /// An sfnt of `version` holding `tables`, each 4-byte aligned, in the
    /// order given. O(n) for n bytes.
    pub fn sfnt(version: u32, tables: &[(&[u8; 4], Vec<u8>)]) -> Vec<u8> {
        let mut out = Bytes::default();
        out.u32(version)
            .u16(tables.len() as u16)
            .u16(0)
            .u16(0)
            .u16(0);
        let mut offset = 12 + 16 * tables.len();
        for (tag, data) in tables {
            out.tag(tag)
                .u32(0)
                .u32(offset as u32)
                .u32(data.len() as u32);
            offset += data.len().next_multiple_of(4);
        }
        for (_, data) in tables {
            out.bytes(data);
            while out.len() % 4 != 0 {
                out.u8(0);
            }
        }
        out.0
    }

    #[test]
    fn finds_tables_by_tag_and_drops_those_outside_the_data() {
        let mut data = sfnt(
            0x0001_0000,
            &[
                (b"maxp", vec![1, 2, 3]),
                (b"head", vec![4; 8]),
                (b"cmap", vec![5]),
            ],
        );
        let directory = Directory::parse(&data, 0).unwrap();
        let font = Font::new(&data, &directory);
        assert_eq!(font.table(Tag::new(b"maxp")), Some(&[1u8, 2, 3][..]));
        assert_eq!(font.table(Tag::new(b"head")), Some(&[4u8; 8][..]));
        assert_eq!(font.table(Tag::new(b"cmap")), Some(&[5u8][..]));
        assert_eq!(font.table(Tag::new(b"glyf")), None);
        let tags: Vec<Tag> = directory.records(&data).iter().map(|r| r.tag).collect();
        assert_eq!(
            tags,
            [Tag::new(b"cmap"), Tag::new(b"head"), Tag::new(b"maxp")]
        );
        // A table running past the end reads as absent, and does not stand
        // before a later one of its tag, of which the first counts.
        let length_of_maxp = 12 + 12;
        data[length_of_maxp..length_of_maxp + 4].copy_from_slice(&1000u32.to_be_bytes());
        let directory = Directory::parse(&data, 0).unwrap();
        assert_eq!(Font::new(&data, &directory).table(Tag::new(b"maxp")), None);
        for tag in [12 + 16, 12 + 32] {
            data[tag..tag + 4].copy_from_slice(b"maxp");
        }
        let directory = Directory::parse(&data, 0).unwrap();
        let maxp = Font::new(&data, &directory).table(Tag::new(b"maxp"));
        assert_eq!(maxp, Some(&[4u8; 8][..]));
        assert_eq!(
            Directory::parse(b"wOFF\0\0\0\0\0\0\0\0", 0),
            Err(Error::Malformed("not an sfnt"))
        );
        assert_eq!(Directory::parse(&data[..20], 0), Err(TRUNCATED));
    }

    #[test]
    fn rounds_halves_up() {
        assert_eq!(round(-4.5), -4.0);
        assert_eq!(round(4.5), 5.0);
        assert_eq!(round(-4.51), -5.0);
        assert_eq!(round(2.49), 2.0);
    }

    #[test]
    fn reads_fields_big_endian_and_stops_at_the_end() {
        let data = [0x12, 0x34, 0x56, 0x78, 0xff, 0xfe, 0x40, 0x00];
        let mut reader = Reader::new(&data);
        assert_eq!(reader.u16(), Ok(0x1234));
        assert_eq!(reader.u24(), Ok(0x56_78ff));
        assert_eq!(reader.i8(), Ok(-2));
        assert_eq!(reader.f2dot14(), Ok(0x4000));
        assert_eq!(reader.u8(), Err(TRUNCATED));
        assert_eq!(
            Reader::new(&data).fixed(),
            Ok(0x1234 as f32 + 0x5678 as f32 / 65536.0)
        );
        assert!(Reader::at(&data, 9).is_err());
        assert_eq!(slice(&data, 6, 3), Err(TRUNCATED));
        assert_eq!(i16_at(&data, 4), Ok(-2));
    }
}
