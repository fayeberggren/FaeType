//! Face records (`docs/design.md`, Discovery, Face record): what discovery
//! keeps of each face so matching and fallback rank faces without opening
//! them.
//!
//! A font file is read in place for an sfnt or a collection: its header,
//! each face's table directory, and only the tables a record needs
//! (`head`, `maxp`, `name`, `OS/2`, `post`'s angle, `fvar`, `cmap`, `COLR`'s
//! version, and the script lists of `GSUB` and `GPOS`), each a positioned
//! read checked against the file's length. WOFF and WOFF2 files are read
//! whole and decoded per face, at most [`MAX_DECODED_FACES`] of them, since
//! each decodes the whole file again. A file past [`MAX_FILE`] is not read,
//! as [`Face::parse`](crate::face::Face::parse) could not be given it
//! whole. A face without `head`, `hhea`, `hmtx`, or `maxp`, or whose `head`,
//! `hhea`, `maxp`, long `hmtx` metrics, or `loca` length are malformed, is
//! not recorded, as `Face::parse` would reject it.
//!
//! A record's size is bounded whatever the font says: at most
//! [`MAX_NAMES`] family names and [`MAX_INSTANCES`] named instances, names
//! of at most [`MAX_NAME_BYTES`], at most [`MAX_SCRIPTS`] script tags, and
//! the reads of one file's faces together at most four times its size plus
//! 16 MiB, so a collection whose faces share one large table cannot make
//! the scan read it a thousand times.

use std::borrow::Cow;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use crate::compress::Limits;
use crate::container::{self, Format};
use crate::tables::metrics::{self, Head, Header, Os2, Post};
use crate::tables::name::{self, Names};
use crate::tables::var::Fvar;
use crate::tables::{Tag, cmap, u16_at, u32_at};

/// The largest font file discovery reads: WOFF and WOFF2 decoding's
/// output limit, 256 MiB, above the largest system fonts.
pub const MAX_FILE: u64 = Limits::FONT.output;

/// The most faces discovery records of one collection.
pub const MAX_FACES: u32 = 1024;

/// The most faces discovery decodes of one WOFF or WOFF2 file.
pub const MAX_DECODED_FACES: u32 = 16;

/// The most family names, named instances, and script tags of a record,
/// and the longest name string in bytes; real fonts stay far below.
pub const MAX_NAMES: usize = 16;
pub const MAX_INSTANCES: usize = 256;
pub const MAX_SCRIPTS: usize = 512;
pub const MAX_NAME_BYTES: usize = 256;

/// A closed interval of a style value: one value for a static face, an
/// axis's range for a variable one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Interval {
    pub min: f32,
    pub max: f32,
}

impl Interval {
    pub fn point(value: f32) -> Interval {
        Interval {
            min: value,
            max: value,
        }
    }

    pub fn contains(&self, value: f32) -> bool {
        self.min <= value && value <= self.max
    }
}

/// The colour glyph formats a face carries, as bits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ColorFormats(pub u8);

impl ColorFormats {
    pub const COLR_V0: u8 = 1;
    pub const COLR_V1: u8 = 2;
    pub const SVG: u8 = 4;
    pub const CBDT: u8 = 8;
    pub const SBIX: u8 = 16;

    pub fn any(&self) -> bool {
        self.0 != 0
    }
}

/// The variation axes matching sets, as bits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Axes(pub u8);

impl Axes {
    pub const WGHT: u8 = 1;
    pub const WDTH: u8 = 2;
    pub const SLNT: u8 = 4;
    pub const ITAL: u8 = 8;

    pub fn has(&self, axis: u8) -> bool {
        self.0 & axis != 0
    }
}

/// An `fvar` named instance's style.
#[derive(Clone, Debug, PartialEq)]
pub struct NamedStyle {
    /// Its subfamily name, from the name ID the instance gives.
    pub name: Option<String>,
    pub weight: f32,
    pub width: f32,
    /// Its `ital` value, or the face's italic value at the default.
    pub italic: f32,
    /// Its oblique angle in degrees, clockwise positive as in CSS: the
    /// negated `slnt` value.
    pub oblique: f32,
}

/// What discovery keeps of a face.
#[derive(Clone, Debug, PartialEq)]
pub struct FaceRecord {
    pub path: PathBuf,
    /// The face's index in its file.
    pub index: u32,
    /// The file's size in bytes and modification time in nanoseconds since
    /// the Unix epoch, when the record was made.
    pub size: u64,
    pub mtime: i64,
    /// Name IDs 1, 2, 16, 17, 21, and 22 in the record [`name::name`]
    /// prefers.
    pub family: Option<String>,
    pub subfamily: Option<String>,
    pub typographic_family: Option<String>,
    pub typographic_subfamily: Option<String>,
    pub wws_family: Option<String>,
    pub wws_subfamily: Option<String>,
    /// Every distinct string of name IDs 16, 21, and 1 in any language,
    /// in that order: the names the family index finds the face by.
    pub family_names: Vec<String>,
    /// The CSS weight (1–1000) and width (a percentage) the face supports.
    pub weight: Interval,
    pub width: Interval,
    /// The italic values (0 upright, 1 italic) and oblique angles in
    /// degrees, clockwise positive, the face supports; `None` for an
    /// oblique face's italic values and an italic face's angles.
    pub italic: Option<Interval>,
    pub oblique: Option<Interval>,
    /// `OS/2`'s `fsSelection` BOLD bit, else `head`'s `macStyle` bold bit:
    /// the tie-break between faces of one weight, for fonts whose weight
    /// class does not tell their bold face apart.
    pub bold: bool,
    /// The `wght`, `wdth`, `slnt`, and `ital` axes it has.
    pub axes: Axes,
    pub named_instances: Vec<NamedStyle>,
    pub color: ColorFormats,
    /// The script tags `GSUB` and `GPOS` list, sorted and distinct.
    pub scripts: Vec<Tag>,
    /// The face has `morx` and neither `GSUB` nor `GPOS`.
    pub morx_only: bool,
    /// The face has `glyf`, `CFF `, or `CFF2` outlines.
    pub outlines: bool,
    pub coverage: Coverage,
}

/// Pages of 256 code points in the Unicode code space.
const PAGES: usize = 0x11_0000 / 256;

/// 64-bit words of the page presence bitset.
const WORDS: usize = PAGES / 64;

/// Code point coverage as 256-code-point page bitsets: a bitset of which
/// pages hold any covered code point, the count of present pages before
/// each of its words, and one 256-bit set per present page in page order,
/// so a test takes a fixed number of steps.
#[derive(Clone, PartialEq, Eq)]
pub struct Coverage {
    present: [u64; WORDS],
    ranks: [u16; WORDS],
    pages: Vec<[u64; 4]>,
}

impl std::fmt::Debug for Coverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Coverage")
            .field("pages", &self.pages.len())
            .field("code_points", &self.len())
            .finish()
    }
}

impl Default for Coverage {
    fn default() -> Coverage {
        Coverage {
            present: [0; WORDS],
            ranks: [0; WORDS],
            pages: Vec::new(),
        }
    }
}

impl Coverage {
    /// Whether `c` is covered. O(1).
    pub fn contains(&self, c: char) -> bool {
        let c = c as usize;
        let page = c >> 8;
        let (word, bit) = (page / 64, page % 64);
        if self.present[word] >> bit & 1 == 0 {
            return false;
        }
        let rank = usize::from(self.ranks[word])
            + (self.present[word] & ((1u64 << bit) - 1)).count_ones() as usize;
        self.pages[rank][(c & 0xff) >> 6] >> (c & 63) & 1 != 0
    }

    /// The number of covered code points. O(p) for p present pages.
    pub fn len(&self) -> usize {
        self.pages
            .iter()
            .flatten()
            .map(|word| word.count_ones() as usize)
            .sum()
    }

    pub fn is_empty(&self) -> bool {
        self.pages.is_empty()
    }

    /// The number of pages with a covered code point.
    pub fn page_count(&self) -> usize {
        self.pages.len()
    }

    /// The present pages' numbers and bitsets, in page order. O(W + p) for
    /// the presence bitset's W = 68 words and p present pages.
    pub(crate) fn pages(&self) -> impl Iterator<Item = (u16, &[u64; 4])> + '_ {
        self.present
            .iter()
            .enumerate()
            .flat_map(|(word, &bits)| {
                let mut rest = bits;
                std::iter::from_fn(move || {
                    if rest == 0 {
                        return None;
                    }
                    let bit = rest.trailing_zeros();
                    rest &= rest - 1;
                    Some((64 * word as u32 + bit) as u16)
                })
            })
            .zip(&self.pages)
    }

    /// Coverage of `pages`, given by page number in ascending order, each
    /// with a non-empty bitset; `None` for pages out of order or past the
    /// code space. O(p).
    pub(crate) fn from_pages(pages: Vec<(u16, [u64; 4])>) -> Option<Coverage> {
        let mut coverage = Coverage::default();
        let mut last = None;
        for (page, bits) in pages {
            let index = usize::from(page);
            if index >= PAGES || last.is_some_and(|last| last >= page) || bits == [0; 4] {
                return None;
            }
            last = Some(page);
            coverage.present[index / 64] |= 1 << (index % 64);
            coverage.pages.push(bits);
        }
        coverage.rank();
        Some(coverage)
    }

    /// Fills `ranks` from `present`. O(WORDS).
    fn rank(&mut self) {
        let mut total = 0u16;
        for (rank, word) in self.ranks.iter_mut().zip(self.present) {
            *rank = total;
            total += word.count_ones() as u16;
        }
    }
}

/// A dense coverage bitset reused between faces, which [`Builder::finish`]
/// packs into a [`Coverage`].
pub(crate) struct Builder {
    pages: Vec<[u64; 4]>,
    touched: Vec<u16>,
}

impl Default for Builder {
    fn default() -> Builder {
        Builder {
            pages: vec![[0; 4]; PAGES],
            touched: Vec::new(),
        }
    }
}

impl Builder {
    /// Covers `first` to `last` inclusive, clamped to the code space.
    /// O(pages spanned).
    pub fn add(&mut self, first: u32, last: u32) {
        let last = last.min(0x10_ffff);
        if first > last {
            return;
        }
        for page in first >> 8..=last >> 8 {
            let bits = &mut self.pages[page as usize];
            if *bits == [0; 4] {
                self.touched.push(page as u16);
            }
            let low = first.max(page << 8) & 0xff;
            let high = last.min(page << 8 | 0xff) & 0xff;
            for (word, bits) in bits.iter_mut().enumerate() {
                let (start, end) = (word as u32 * 64, word as u32 * 64 + 63);
                if high < start || low > end {
                    continue;
                }
                let (from, to) = (low.max(start) - start, high.min(end) - start);
                let ones = if to - from == 63 {
                    u64::MAX
                } else {
                    ((1u64 << (to - from + 1)) - 1) << from
                };
                *bits |= ones;
            }
        }
    }

    /// The coverage so far, and the builder emptied. O(t log t) for t
    /// pages touched.
    pub fn finish(&mut self) -> Coverage {
        self.touched.sort_unstable();
        let mut pages = Vec::with_capacity(self.touched.len());
        for &page in &self.touched {
            let bits = std::mem::take(&mut self.pages[usize::from(page)]);
            pages.push((page, bits));
        }
        self.touched.clear();
        Coverage::from_pages(pages).expect("pages sorted, distinct, and non-empty")
    }
}

/// Why a file yields no records.
#[derive(Debug)]
pub enum FileError {
    Io,
    /// Not a font file by its first bytes.
    NotFont,
    /// A file past [`MAX_FILE`].
    TooLarge,
}

impl From<io::Error> for FileError {
    fn from(_: io::Error) -> FileError {
        FileError::Io
    }
}

/// A file's records and how many of its faces were not recorded.
#[derive(Debug, Default)]
pub struct FileFaces {
    pub faces: Vec<FaceRecord>,
    pub failed: usize,
}

/// Where a face's bytes come from: the file, read in place within a budget
/// of bytes, or a decoded sfnt.
enum Source {
    File {
        file: File,
        length: u64,
        budget: u64,
        exhausted: bool,
    },
    Memory(Vec<u8>),
}

impl Source {
    /// `length` bytes at `offset`, `None` past the end; an error past the
    /// budget, which [`Source::exhausted`] then reports. O(length).
    fn read(&mut self, offset: u64, length: usize) -> io::Result<Option<Cow<'_, [u8]>>> {
        match self {
            Source::File {
                file,
                length: size,
                budget,
                exhausted,
            } => {
                if offset
                    .checked_add(length as u64)
                    .is_none_or(|end| end > *size)
                {
                    return Ok(None);
                }
                if length as u64 > *budget {
                    *exhausted = true;
                    return Err(io::Error::other("the file's read budget is spent"));
                }
                *budget -= length as u64;
                file.seek(SeekFrom::Start(offset))?;
                let mut out = vec![0; length];
                file.read_exact(&mut out)?;
                Ok(Some(Cow::Owned(out)))
            }
            Source::Memory(data) => {
                let start = usize::try_from(offset).ok();
                Ok(start
                    .and_then(|start| data.get(start..start.checked_add(length)?))
                    .map(Cow::Borrowed))
            }
        }
    }

    fn exhausted(&self) -> bool {
        matches!(
            self,
            Source::File {
                exhausted: true,
                ..
            }
        )
    }
}

/// The records of the font file at `path`, of `size` bytes and modified at
/// `mtime`, its coverage built in `builder`.
/// O(f × (t log t + r log r) + B + s + n) for f faces of t tables and r
/// name records, B bytes read or decoded, bounded by the read budget and
/// [`MAX_DECODED_FACES`], and the `cmap` walks' s segments and n code
/// points, bounded by B.
pub(crate) fn read_file(
    path: &Path,
    size: u64,
    mtime: i64,
    builder: &mut Builder,
) -> Result<FileFaces, FileError> {
    if size > MAX_FILE {
        return Err(FileError::TooLarge);
    }
    let file = File::open(path)?;
    let mut source = Source::File {
        file,
        length: size,
        budget: 4 * size + (16 << 20),
        exhausted: false,
    };
    let header = source.read(0, 12)?.ok_or(FileError::NotFont)?.into_owned();
    let format = container::format(&header).map_err(|_| FileError::NotFont)?;
    let mut out = FileFaces::default();
    // Records a face; `false` once the budget is spent, which ends the
    // file's faces.
    let mut record = |source: &mut Source, offset: u64, index: u32, out: &mut FileFaces| {
        match face(source, offset, path, index, size, mtime, builder) {
            Ok(Some(face)) => out.faces.push(face),
            Ok(None) => out.failed += 1,
            Err(_) if source.exhausted() => {
                out.failed += 1;
                return Ok(false);
            }
            Err(error) => return Err(error),
        }
        Ok(true)
    };
    match format {
        Format::Sfnt => {
            record(&mut source, 0, 0, &mut out)?;
        }
        Format::Collection => {
            let declared = u32_at(&header, 8).unwrap_or(0);
            let count = declared.min(MAX_FACES);
            out.failed += (declared - count) as usize;
            let offsets = source.read(12, 4 * count as usize)?.map(Cow::into_owned);
            let Some(offsets) = offsets else {
                return Ok(FileFaces {
                    faces: Vec::new(),
                    failed: 1,
                });
            };
            for index in 0..count {
                let offset = u32_at(&offsets, 4 * index as usize).expect("read with the count");
                if !record(&mut source, u64::from(offset), index, &mut out)? {
                    out.failed += (count - index - 1) as usize;
                    break;
                }
            }
        }
        Format::Woff | Format::Woff2 => {
            let data = source
                .read(0, size as usize)?
                .ok_or(FileError::NotFont)?
                .into_owned();
            let declared = container::faces(&data).unwrap_or(0);
            let count = declared.min(MAX_DECODED_FACES);
            out.failed += (declared - count) as usize;
            if declared == 0 {
                out.failed += 1;
            }
            for index in 0..count {
                match container::open(&data, index) {
                    Ok(opened) => {
                        let offset = opened.offset as u64;
                        let mut decoded = Source::Memory(opened.data.into_owned());
                        record(&mut decoded, offset, index, &mut out)?;
                    }
                    Err(_) => out.failed += 1,
                }
            }
        }
    }
    Ok(out)
}

/// A face's table directory: its records sorted by tag, those outside the
/// source dropped and of two with one tag the first kept, as
/// [`Directory::parse`](crate::tables::Directory::parse) resolves them.
struct Tables<'s> {
    source: &'s mut Source,
    records: Vec<(Tag, u64, u32)>,
}

impl Tables<'_> {
    fn has(&self, tag: &[u8; 4]) -> bool {
        self.find(tag).is_some()
    }

    /// Where table `tag` lies, by binary search. O(log t) for t tables.
    fn find(&self, tag: &[u8; 4]) -> Option<(u64, u32)> {
        self.records
            .binary_search_by_key(&Tag::new(tag), |record| record.0)
            .ok()
            .map(|index| (self.records[index].1, self.records[index].2))
    }

    /// Table `tag` whole. O(its length).
    fn table(&mut self, tag: &[u8; 4]) -> io::Result<Option<Vec<u8>>> {
        match self.find(tag) {
            Some((offset, length)) => Ok(self
                .source
                .read(offset, length as usize)?
                .map(Cow::into_owned)),
            None => Ok(None),
        }
    }

    /// `length` bytes from `start` of table `tag`, `None` past its end.
    /// O(length).
    fn part(&mut self, tag: &[u8; 4], start: u64, length: usize) -> io::Result<Option<Vec<u8>>> {
        let Some((offset, table)) = self.find(tag) else {
            return Ok(None);
        };
        if start + length as u64 > u64::from(table) {
            return Ok(None);
        }
        Ok(self
            .source
            .read(offset + start, length)?
            .map(Cow::into_owned))
    }
}

/// The record of the face whose directory is at `offset`, `None` when it
/// lacks a required table, when its directory, `head`, `hhea`, `hmtx`,
/// `maxp`, or `loca` is malformed, or when the source's budget runs out.
/// O(t log t + r log r + b + s + n).
fn face(
    source: &mut Source,
    offset: u64,
    path: &Path,
    index: u32,
    size: u64,
    mtime: i64,
    builder: &mut Builder,
) -> Result<Option<FaceRecord>, FileError> {
    let end = match source {
        Source::File { length, .. } => *length,
        Source::Memory(data) => data.len() as u64,
    };
    let Some(header) = source.read(offset, 12)?.map(Cow::into_owned) else {
        return Ok(None);
    };
    let version = u32_at(&header, 0).expect("12 bytes");
    if ![
        0x0001_0000,
        u32::from_be_bytes(*b"OTTO"),
        u32::from_be_bytes(*b"true"),
    ]
    .contains(&version)
    {
        return Ok(None);
    }
    let count = usize::from(u16_at(&header, 4).expect("12 bytes"));
    let Some(directory) = source.read(offset + 12, 16 * count)?.map(Cow::into_owned) else {
        return Ok(None);
    };
    let mut records = Vec::with_capacity(count);
    for entry in directory.chunks_exact(16) {
        let tag = Tag(entry[..4].try_into().expect("16 bytes"));
        let at = u64::from(u32_at(entry, 8).expect("16 bytes"));
        let length = u32_at(entry, 12).expect("16 bytes");
        if at + u64::from(length) <= end {
            records.push((tag, at, length));
        }
    }
    records.sort_by_key(|record| record.0);
    records.dedup_by_key(|record| record.0);
    let mut tables = Tables { source, records };
    let Some(hhea) = tables.table(b"hhea")?.and_then(|t| Header::parse(&t).ok()) else {
        return Ok(None);
    };
    let long_metrics = 4 * u64::from(hhea.metrics);
    if hhea.metrics == 0
        || tables
            .find(b"hmtx")
            .is_none_or(|(_, length)| u64::from(length) < long_metrics)
    {
        return Ok(None);
    }
    let Some(head) = tables.table(b"head")?.and_then(|t| Head::parse(&t).ok()) else {
        return Ok(None);
    };
    let Some(glyph_count) = tables
        .table(b"maxp")?
        .and_then(|t| metrics::glyph_count(&t).ok())
    else {
        return Ok(None);
    };
    // `glyf` outlines need a `loca` entry per glyph and one more.
    let loca_entry = if head.long_loca { 4 } else { 2 };
    let loca_short = tables
        .find(b"loca")
        .is_some_and(|(_, length)| u64::from(length) < loca_entry * (u64::from(glyph_count) + 1));
    if tables.has(b"glyf") && loca_short {
        return Ok(None);
    }
    let name_table = tables.table(b"name")?;
    let name_records = name_table
        .as_deref()
        .and_then(|table| Names::parse(table).ok());
    let names = |id: u16| {
        name_records
            .as_ref()
            .and_then(|records| records.name(id))
            .filter(|name| name.len() <= MAX_NAME_BYTES)
    };
    let mut family_names = Vec::new();
    for id in [name::TYPOGRAPHIC_FAMILY, name::WWS_FAMILY, name::FAMILY] {
        // A record over twice the limit decodes to over the limit: UTF-16
        // takes at most 2 bytes per UTF-8 byte, Mac OS Roman 1.
        let all = name_records
            .as_ref()
            .map(|records| records.all(id, MAX_NAMES, 2 * MAX_NAME_BYTES))
            .unwrap_or_default();
        for string in all {
            if string.len() <= MAX_NAME_BYTES
                && family_names.len() < MAX_NAMES
                && !family_names.contains(&string)
            {
                family_names.push(string);
            }
        }
    }
    let os2 = tables.table(b"OS/2")?.and_then(|t| Os2::parse(&t).ok());
    let italic_angle = tables
        .table(b"post")?
        .and_then(|t| Post::parse(&t).ok())
        .map_or(0.0, |post| post.italic_angle);
    let fvar = tables
        .table(b"fvar")?
        .and_then(|t| Fvar::parse(&t).ok())
        .unwrap_or_default();
    let coverage = match tables.table(b"cmap")? {
        Some(table) => {
            let choice = cmap::choose(&table).unwrap_or_default();
            cmap::coverage(&table, &choice, glyph_count, |first, last| {
                builder.add(first, last)
            });
            builder.finish()
        }
        None => Coverage::default(),
    };
    let mut scripts = Vec::new();
    for tag in [b"GSUB", b"GPOS"] {
        script_tags(&mut tables, tag, &mut scripts)?;
    }
    scripts.sort_unstable();
    scripts.dedup();
    scripts.truncate(MAX_SCRIPTS);
    let mut color = ColorFormats::default();
    if let Some(version) = tables.part(b"COLR", 0, 2)? {
        color.0 |= match u16_at(&version, 0).expect("2 bytes") {
            0 => ColorFormats::COLR_V0,
            _ => ColorFormats::COLR_V1,
        };
    }
    if tables.has(b"SVG ") {
        color.0 |= ColorFormats::SVG;
    }
    if tables.has(b"CBDT") && tables.has(b"CBLC") {
        color.0 |= ColorFormats::CBDT;
    }
    if tables.has(b"sbix") {
        color.0 |= ColorFormats::SBIX;
    }
    let style = Style::new(os2.as_ref(), head.mac_style, italic_angle, &fvar);
    let named_instances = fvar
        .instances
        .iter()
        .take(MAX_INSTANCES)
        .map(|instance| {
            let at = |tag: &[u8; 4]| {
                fvar.axes
                    .iter()
                    .position(|axis| axis.tag == Tag::new(tag))
                    .and_then(|axis| instance.coordinates.get(axis).copied())
            };
            NamedStyle {
                name: names(instance.name),
                weight: at(b"wght").unwrap_or(style.weight.min),
                width: at(b"wdth").unwrap_or(style.width.min),
                italic: at(b"ital").unwrap_or(style.italic.map_or(0.0, |i| i.min)),
                oblique: at(b"slnt").map_or(style.oblique.map_or(0.0, |o| o.min), |s| -s),
            }
        })
        .collect();
    Ok(Some(FaceRecord {
        path: path.to_owned(),
        index,
        size,
        mtime,
        family: names(name::FAMILY),
        subfamily: names(name::SUBFAMILY),
        typographic_family: names(name::TYPOGRAPHIC_FAMILY),
        typographic_subfamily: names(name::TYPOGRAPHIC_SUBFAMILY),
        wws_family: names(name::WWS_FAMILY),
        wws_subfamily: names(name::WWS_SUBFAMILY),
        family_names,
        weight: style.weight,
        width: style.width,
        italic: style.italic,
        oblique: style.oblique,
        axes: style.axes,
        bold: style.bold,
        named_instances,
        color,
        morx_only: tables.has(b"morx") && !tables.has(b"GSUB") && !tables.has(b"GPOS"),
        outlines: tables.has(b"glyf") || tables.has(b"CFF ") || tables.has(b"CFF2"),
        scripts,
        coverage,
    }))
}

/// Adds the script tags of layout table `tag`'s script list to `out`; a
/// table of another major version or whose list does not fit adds none.
/// O(s) for s scripts.
fn script_tags(tables: &mut Tables, tag: &[u8; 4], out: &mut Vec<Tag>) -> io::Result<()> {
    let Some(header) = tables.part(tag, 0, 6)? else {
        return Ok(());
    };
    let list = u64::from(u16_at(&header, 4).expect("6 bytes"));
    if u16_at(&header, 0) != Ok(1) || list == 0 {
        return Ok(());
    }
    let Some(count) = tables.part(tag, list, 2)? else {
        return Ok(());
    };
    let count = usize::from(u16_at(&count, 0).expect("2 bytes"));
    if let Some(records) = tables.part(tag, list + 2, 6 * count)? {
        out.extend(
            records
                .chunks_exact(6)
                .map(|record| Tag(record[..4].try_into().expect("6 bytes"))),
        );
    }
    Ok(())
}

/// The CSS width of `OS/2`'s `usWidthClass` 1–9, `None` for others.
fn width_class(class: u16) -> Option<f32> {
    const WIDTHS: [f32; 9] = [50.0, 62.5, 75.0, 87.5, 100.0, 112.5, 125.0, 150.0, 200.0];
    WIDTHS.get(usize::from(class).checked_sub(1)?).copied()
}

/// A face's weight, width, and slope.
struct Style {
    weight: Interval,
    width: Interval,
    italic: Option<Interval>,
    oblique: Option<Interval>,
    bold: bool,
    axes: Axes,
}

impl Style {
    /// From `OS/2`'s weight and width classes and `fsSelection`, else
    /// `head`'s `macStyle`, then `fvar`'s `wght`, `wdth`, `slnt`, and
    /// `ital` axes, whose ranges replace them. An oblique face (`OBLIQUE`
    /// bit) leans by `post`'s negated italic angle, else 14°, CSS's
    /// `oblique`. O(a) for a axes.
    fn new(os2: Option<&Os2>, mac_style: u16, italic_angle: f32, fvar: &Fvar) -> Style {
        let weight = os2
            .map(|os2| os2.weight)
            .filter(|weight| (1..=1000).contains(weight))
            .map_or(if mac_style & 1 != 0 { 700.0 } else { 400.0 }, f32::from);
        let width = os2.and_then(|os2| width_class(os2.width)).unwrap_or(100.0);
        let (italic, oblique, bold) = match os2 {
            Some(os2) => (
                os2.selection & Os2::ITALIC != 0,
                os2.selection & (1 << 9) != 0,
                os2.selection & Os2::BOLD != 0,
            ),
            None => (mac_style & 2 != 0, false, mac_style & 1 != 0),
        };
        let angle = if italic_angle != 0.0 {
            (-italic_angle).clamp(-90.0, 90.0)
        } else {
            14.0
        };
        let mut style = Style {
            weight: Interval::point(weight),
            width: Interval::point(width),
            italic: match (oblique, italic) {
                (true, _) => None,
                (false, true) => Some(Interval::point(1.0)),
                (false, false) => Some(Interval::point(0.0)),
            },
            oblique: match (oblique, italic) {
                (true, _) => Some(Interval::point(angle)),
                (false, true) => None,
                (false, false) => Some(Interval::point(0.0)),
            },
            bold,
            axes: Axes::default(),
        };
        for axis in &fvar.axes {
            let (min, max) = (axis.min.min(axis.max), axis.max.max(axis.min));
            match &axis.tag.0 {
                b"wght" => {
                    style.weight = Interval {
                        min: min.clamp(1.0, 1000.0),
                        max: max.clamp(1.0, 1000.0),
                    };
                    style.axes.0 |= Axes::WGHT;
                }
                b"wdth" => {
                    style.width = Interval {
                        min: min.max(0.0),
                        max: max.max(0.0),
                    };
                    style.axes.0 |= Axes::WDTH;
                }
                b"slnt" => {
                    style.oblique = Some(Interval {
                        min: (-max).clamp(-90.0, 90.0),
                        max: (-min).clamp(-90.0, 90.0),
                    });
                    style.axes.0 |= Axes::SLNT;
                }
                b"ital" => {
                    style.italic = Some(Interval {
                        min: min.clamp(0.0, 1.0),
                        max: max.clamp(0.0, 1.0),
                    });
                    style.axes.0 |= Axes::ITAL;
                }
                _ => {}
            }
        }
        style
    }
}
