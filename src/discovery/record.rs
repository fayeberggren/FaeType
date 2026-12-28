//! Face records (`docs/design.md`, Discovery, Face record): what discovery
//! keeps of each face so matching and fallback rank faces without opening
//! them.
//!
//! A font file is read in place for an sfnt or a collection: its header,
//! each face's table directory, and only the tables a record needs
//! (`head`, `hhea`, `maxp`, `name`, `OS/2`, `post`'s angle, `fvar`, `cmap`,
//! `COLR`'s version, and the script lists of `GSUB` and `GPOS`), each a
//! positioned read checked against the file's length. WOFF and WOFF2 files
//! are read whole and decoded once for all their faces, only those tables
//! ([`container::tables`]). A file past [`MAX_FILE`] is not read, as
//! [`Face::parse`](crate::face::Face::parse) could not be given it whole. A
//! face without `head`, `hhea`, `hmtx`, or `maxp`, or whose `head`,
//! `hhea`, `maxp`, long `hmtx` metrics, or `loca` length are malformed, is
//! not recorded, as `Face::parse` would reject it. Neither is a Chinese face
//! whose glyphs make sense only once their bytecode has run
//! ([`Face::needs_bytecode`](crate::face::Face::needs_bytecode)), which a few
//! of its glyphs tell, read in place: another font draws its text better.
//!
//! A record's size is bounded whatever the font says: at most
//! [`MAX_NAMES`] family names and [`MAX_INSTANCES`] named instances, names
//! of at most [`MAX_NAME_BYTES`], and at most [`MAX_SCRIPTS`] script tags. The
//! faces of one file together read at most four times its size plus 16 MiB,
//! from the file or from what it decodes to, a name again each time one is
//! looked up. So neither faces that share a large table nor instances that
//! share a long name can make the scan read it a thousand times.
//!
//! A record keeps its fixed-size fields itself and its strings, lists, and
//! coverage in [`Records`] that the records of its font file share, or
//! those of the index cache file it was loaded from, where its methods
//! read them in place: decoding the cache makes no allocation per face or
//! file.

use std::ffi::OsStr;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::sync::Arc;

use super::store;
use crate::compress::Limits;
use crate::container::{self, Format};
use crate::outline::glyf;
use crate::tables::glyf::Loca;
use crate::tables::metrics::{self, Head, Header, Os2, Post};
use crate::tables::name::{self, Names};
use crate::tables::var::Fvar;
use crate::tables::{MAX_TABLES, Tag, cmap, u16_at, u32_at};

/// The largest font file discovery reads: as large as a decoded one.
pub const MAX_FILE: u64 = Limits::MAX_FONT;

/// The most faces discovery records of one collection.
pub const MAX_FACES: u32 = 1024;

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

    /// `value` clamped into the interval. O(1).
    pub fn clamp(&self, value: f32) -> f32 {
        value.clamp(self.min, self.max)
    }
}

/// The largest magnitude of an `fvar` value, a 16.16 fixed-point number,
/// as an `f32`: the bound of a named instance's values.
pub const FIXED_MAX: f32 = 32768.0;

/// The values a face's intervals keep to: CSS weights, widths as
/// percentages, italic values, and oblique angles in degrees.
pub const WEIGHT_RANGE: Interval = Interval {
    min: 1.0,
    max: 1000.0,
};
pub const WIDTH_RANGE: Interval = Interval {
    min: 0.0,
    max: FIXED_MAX,
};
pub const ITALIC_RANGE: Interval = Interval { min: 0.0, max: 1.0 };
pub const OBLIQUE_RANGE: Interval = Interval {
    min: -90.0,
    max: 90.0,
};

/// The colour glyph formats a face carries, as bits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ColorFormats(pub u8);

impl ColorFormats {
    pub const COLR_V0: u8 = 1;
    pub const COLR_V1: u8 = 2;
    pub const SVG: u8 = 4;
    pub const CBDT: u8 = 8;
    pub const SBIX: u8 = 16;
    /// Every format's bit.
    pub const ALL: u8 = Self::COLR_V0 | Self::COLR_V1 | Self::SVG | Self::CBDT | Self::SBIX;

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
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NamedStyle<'a> {
    /// Its subfamily name, from the name ID the instance gives.
    pub name: Option<&'a str>,
    pub weight: f32,
    pub width: f32,
    /// Its `ital` value, or the face's italic value at the default.
    pub italic: f32,
    /// Its oblique angle in degrees, clockwise positive as in CSS: the
    /// negated `slnt` value.
    pub oblique: f32,
}

/// Where a string lies in its [`Records`]' text: its start and length in
/// bytes, a length of `u16::MAX` for no string.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Str {
    pub start: u32,
    pub len: u16,
}

impl Str {
    pub const NONE: Str = Str {
        start: 0,
        len: u16::MAX,
    };
}

/// Where a run of bytes lies in its [`Records`]' data.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Span {
    pub start: u32,
    pub len: u32,
}

impl Span {
    pub fn range(self) -> std::ops::Range<usize> {
        self.start as usize..self.start as usize + self.len as usize
    }
}

/// The bytes of a family name list entry (a string's start and length), of
/// a named instance entry (its name's start and length, then its weight,
/// width, italic value, and oblique angle as `f32`s), and of a script tag;
/// all little-endian.
pub(crate) const NAME_ENTRY: usize = 4 + 2;
pub(crate) const INSTANCE_ENTRY: usize = 4 + 2 + 4 * 4;
pub(crate) const TAG_ENTRY: usize = 4;

/// The strings and variable-length parts of face records, which the
/// records of one font file, or of one index cache file, share: their
/// strings one after another in `text`, and in `data` their files' paths,
/// family name and named instance lists, script tags, and [`Coverage`]
/// blocks.
#[derive(Clone, Debug, Default)]
pub(crate) struct Records {
    pub text: String,
    pub data: Vec<u8>,
}

impl Records {
    /// Appends `string`, of at most [`MAX_NAME_BYTES`]. O(its length).
    pub fn push_str(&mut self, string: &str) -> Str {
        let start = self.text.len() as u32;
        self.text.push_str(string);
        Str {
            start,
            len: string.len() as u16,
        }
    }

    /// Appends `bytes`. O(their length).
    pub fn push_bytes(&mut self, bytes: &[u8]) -> Span {
        let start = self.data.len() as u32;
        self.data.extend_from_slice(bytes);
        Span {
            start,
            len: bytes.len() as u32,
        }
    }

    /// The string `at`, `None` for none or one past the text. O(1).
    pub fn str(&self, at: Str) -> Option<&str> {
        if at.len == u16::MAX {
            return None;
        }
        let start = at.start as usize;
        self.text.get(start..start + usize::from(at.len))
    }

    /// The bytes `at`, none past the data. O(1).
    pub fn bytes(&self, at: Span) -> &[u8] {
        self.data.get(at.range()).unwrap_or_default()
    }
}

/// Where a face record's variable-length parts lie in its [`Records`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Parts {
    /// Its file's path.
    pub path: Span,
    /// Name IDs 1, 2, 16, 17, 21, and 22.
    pub names: [Str; 6],
    /// [`NAME_ENTRY`]s.
    pub family_names: Span,
    /// [`INSTANCE_ENTRY`]s.
    pub instances: Span,
    /// [`TAG_ENTRY`]s, sorted and distinct.
    pub scripts: Span,
    /// A [`Coverage`] block.
    pub coverage: Span,
}

/// What discovery keeps of a face: its fixed-size fields, and where the
/// rest lies in the `Records` it shares with the other records of its
/// font file or index cache file, which its methods read in place.
#[derive(Clone)]
pub struct FaceRecord {
    /// The face's index in its file.
    pub index: u32,
    /// The file's size in bytes and modification time in nanoseconds since
    /// the Unix epoch, when the record was made.
    pub size: u64,
    pub mtime: i64,
    /// The CSS weight (1–1.000) and width (a percentage) the face supports.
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
    pub color: ColorFormats,
    /// The face has `morx` and neither `GSUB` nor `GPOS`.
    pub morx_only: bool,
    /// The face has `glyf`, `CFF `, or `CFF2` outlines.
    pub outlines: bool,
    pub(crate) records: Arc<Records>,
    pub(crate) parts: Parts,
}

impl FaceRecord {
    pub fn path(&self) -> &Path {
        Path::new(OsStr::from_bytes(self.records.bytes(self.parts.path)))
    }

    /// Name IDs 1, 2, 16, 17, 21, and 22 in the record [`name::name`]
    /// prefers.
    pub fn family(&self) -> Option<&str> {
        self.records.str(self.parts.names[0])
    }

    pub fn subfamily(&self) -> Option<&str> {
        self.records.str(self.parts.names[1])
    }

    pub fn typographic_family(&self) -> Option<&str> {
        self.records.str(self.parts.names[2])
    }

    pub fn typographic_subfamily(&self) -> Option<&str> {
        self.records.str(self.parts.names[3])
    }

    pub fn wws_family(&self) -> Option<&str> {
        self.records.str(self.parts.names[4])
    }

    pub fn wws_subfamily(&self) -> Option<&str> {
        self.records.str(self.parts.names[5])
    }

    /// Every distinct string of name IDs 16, 21, and 1 in any language,
    /// in that order: the names the family index finds the face by.
    pub fn family_names(&self) -> impl ExactSizeIterator<Item = &str> + Clone {
        let records = &*self.records;
        records
            .bytes(self.parts.family_names)
            .chunks_exact(NAME_ENTRY)
            .map(|entry| records.str(name_entry(entry)).unwrap_or_default())
    }

    /// Its `fvar` named instances' styles.
    pub fn named_instances(&self) -> impl ExactSizeIterator<Item = NamedStyle<'_>> + Clone {
        let records = &*self.records;
        records
            .bytes(self.parts.instances)
            .chunks_exact(INSTANCE_ENTRY)
            .map(|entry| {
                let value = |at: usize| f32::from_le_bytes(array(&entry[at..]));
                NamedStyle {
                    name: records.str(name_entry(entry)),
                    weight: value(6),
                    width: value(10),
                    italic: value(14),
                    oblique: value(18),
                }
            })
    }

    /// The script tags `GSUB` and `GPOS` list, sorted and distinct.
    pub fn scripts(&self) -> impl ExactSizeIterator<Item = Tag> + Clone {
        self.records
            .bytes(self.parts.scripts)
            .chunks_exact(TAG_ENTRY)
            .map(|tag| Tag(array(tag)))
    }

    /// Whether `GSUB` or `GPOS` lists script `tag`. O(log s) for s tags.
    pub fn has_script(&self, tag: Tag) -> bool {
        let tags = self.records.bytes(self.parts.scripts);
        let (mut low, mut high) = (0, tags.len() / TAG_ENTRY);
        while low < high {
            let middle = (low + high) / 2;
            match Tag(array(&tags[TAG_ENTRY * middle..])).cmp(&tag) {
                std::cmp::Ordering::Less => low = middle + 1,
                std::cmp::Ordering::Greater => high = middle,
                std::cmp::Ordering::Equal => return true,
            }
        }
        false
    }

    pub fn coverage(&self) -> Coverage<'_> {
        Coverage {
            block: self.records.bytes(self.parts.coverage),
        }
    }
}

/// The string a [`NAME_ENTRY`] or [`INSTANCE_ENTRY`] starts with. O(1).
pub(crate) fn name_entry(entry: &[u8]) -> Str {
    Str {
        start: u32::from_le_bytes(array(entry)),
        len: u16::from_le_bytes(array(&entry[4..])),
    }
}

/// The first `N` bytes of `bytes`, zeros when it is shorter. O(N).
fn array<const N: usize>(bytes: &[u8]) -> [u8; N] {
    bytes
        .get(..N)
        .and_then(|bytes| bytes.try_into().ok())
        .unwrap_or([0; N])
}

/// Records are equal by what they hold, wherever it lies. O(b) for the b
/// bytes of their parts.
impl PartialEq for FaceRecord {
    fn eq(&self, other: &FaceRecord) -> bool {
        self.index == other.index
            && self.size == other.size
            && self.mtime == other.mtime
            && self.weight == other.weight
            && self.width == other.width
            && self.italic == other.italic
            && self.oblique == other.oblique
            && self.bold == other.bold
            && self.axes == other.axes
            && self.color == other.color
            && self.morx_only == other.morx_only
            && self.outlines == other.outlines
            && self.path() == other.path()
            && (0..6).all(|i| {
                self.records.str(self.parts.names[i]) == other.records.str(other.parts.names[i])
            })
            && self.family_names().eq(other.family_names())
            && self.named_instances().eq(other.named_instances())
            && self.scripts().eq(other.scripts())
            && self.coverage() == other.coverage()
    }
}

impl std::fmt::Debug for FaceRecord {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FaceRecord")
            .field("path", &self.path())
            .field("index", &self.index)
            .field("size", &self.size)
            .field("mtime", &self.mtime)
            .field("family", &self.family())
            .field("subfamily", &self.subfamily())
            .field("typographic_family", &self.typographic_family())
            .field("typographic_subfamily", &self.typographic_subfamily())
            .field("wws_family", &self.wws_family())
            .field("wws_subfamily", &self.wws_subfamily())
            .field("family_names", &self.family_names().collect::<Vec<_>>())
            .field("weight", &self.weight)
            .field("width", &self.width)
            .field("italic", &self.italic)
            .field("oblique", &self.oblique)
            .field("bold", &self.bold)
            .field("axes", &self.axes)
            .field(
                "named_instances",
                &self.named_instances().collect::<Vec<_>>(),
            )
            .field("color", &self.color)
            .field("scripts", &self.scripts().collect::<Vec<_>>())
            .field("morx_only", &self.morx_only)
            .field("outlines", &self.outlines)
            .field("coverage", &self.coverage())
            .finish()
    }
}

/// Pages of 256 code points in the Unicode code space.
const PAGES: usize = 0x11_0000 / 256;

/// 64-bit words of the page presence bitset.
const WORDS: usize = PAGES / 64;

/// Code point coverage as 256-code-point pages, read in place from a block
/// of little-endian fields: the count W of the words of the page presence
/// bitset up to its last non-empty one (a byte), the count P of present
/// pages (16 bits), the W words, W words marking the present pages that
/// hold every code point, the count of the other present pages before
/// each word (16 bits each), and the 256 bits of each of those other pages
/// in page order. No coverage is an empty block. A test reads a fixed
/// number of fields.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct Coverage<'a> {
    block: &'a [u8],
}

impl std::fmt::Debug for Coverage<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Coverage")
            .field("pages", &self.page_count())
            .field("code_points", &self.len())
            .finish()
    }
}

impl<'a> Coverage<'a> {
    fn u16(&self, at: usize) -> u16 {
        u16::from_le_bytes(array(self.block.get(at..).unwrap_or_default()))
    }

    fn u64(&self, at: usize) -> u64 {
        u64::from_le_bytes(array(self.block.get(at..).unwrap_or_default()))
    }

    fn words(&self) -> usize {
        usize::from(self.block.first().copied().unwrap_or(0))
    }

    /// Whether `c` is covered. O(1).
    pub fn contains(&self, c: char) -> bool {
        let c = c as usize;
        let (page, word) = (c >> 8, c >> 14);
        let words = self.words();
        if word >= words {
            return false;
        }
        let bit = page % 64;
        let present = self.u64(3 + 8 * word);
        let full = self.u64(3 + 8 * words + 8 * word);
        if present >> bit & 1 == 0 {
            return false;
        }
        if full >> bit & 1 != 0 {
            return true;
        }
        let before = (present & !full & ((1u64 << bit) - 1)).count_ones() as usize;
        let rank = usize::from(self.u16(3 + 16 * words + 2 * word)) + before;
        let at = 3 + 18 * words + 32 * rank + 8 * ((c & 0xff) >> 6);
        self.u64(at) >> (c & 63) & 1 != 0
    }

    /// The number of covered code points. O(w + b) for w presence words
    /// and b pages that do not hold every code point.
    pub fn len(&self) -> usize {
        let words = self.words();
        let full: usize = (0..words)
            .map(|word| self.u64(3 + 8 * words + 8 * word).count_ones() as usize)
            .sum();
        let bits = self.block.get(3 + 18 * words..).unwrap_or_default();
        256 * full
            + bits
                .chunks_exact(8)
                .map(|word| u64::from_le_bytes(array(word)).count_ones() as usize)
                .sum::<usize>()
    }

    pub fn is_empty(&self) -> bool {
        self.page_count() == 0
    }

    /// The number of pages with a covered code point.
    pub fn page_count(&self) -> usize {
        usize::from(self.u16(1))
    }

    /// The pages with a covered code point, in ascending order. O(w + p)
    /// for w presence words and p pages.
    pub(crate) fn pages(&self) -> impl Iterator<Item = usize> + use<'a> {
        let coverage = *self;
        (0..self.words()).flat_map(move |word| {
            let mut present = coverage.u64(3 + 8 * word);
            std::iter::from_fn(move || {
                let bit = present.trailing_zeros() as usize;
                present &= present.checked_sub(1)?;
                Some(64 * word + bit)
            })
        })
    }

    /// The block's bytes.
    pub(crate) fn block(&self) -> &'a [u8] {
        self.block
    }

    /// Whether `block` is a coverage block as [`Builder::finish`] writes
    /// it. O(W + B) for its W words and B pages of bits.
    pub(crate) fn valid(block: &[u8]) -> bool {
        let [words, low, high, rest @ ..] = block else {
            return block.is_empty();
        };
        let (words, pages) = (
            usize::from(*words),
            usize::from(u16::from_le_bytes([*low, *high])),
        );
        if words == 0 || words > WORDS || rest.len() < 18 * words {
            return false;
        }
        let (presence, rest) = rest.split_at(8 * words);
        let (fulls, rest) = rest.split_at(8 * words);
        let (ranks, bits) = rest.split_at(2 * words);
        let word = |bytes: &[u8]| u64::from_le_bytes(bytes.try_into().expect("8 bytes"));
        let (mut total, mut partial, mut last) = (0, 0, 0);
        for ((present, full), rank) in presence
            .chunks_exact(8)
            .zip(fulls.chunks_exact(8))
            .zip(ranks.chunks_exact(2))
        {
            let (present, full) = (word(present), word(full));
            if full & !present != 0
                || usize::from(u16::from_le_bytes([rank[0], rank[1]])) != partial
            {
                return false;
            }
            total += present.count_ones() as usize;
            partial += (present & !full).count_ones() as usize;
            last = present;
        }
        last != 0
            && total == pages
            && bits.len() == 32 * partial
            && bits.chunks_exact(32).all(|page| {
                let (a, b) = (word(&page[..8]), word(&page[8..16]));
                let (c, d) = (word(&page[16..24]), word(&page[24..]));
                a | b | c | d != 0 && a & b & c & d != u64::MAX
            })
    }
}

/// A dense coverage bitset reused between faces, which [`Builder::finish`]
/// writes out as a [`Coverage`] block.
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

    /// Writes the coverage so far to `data` as a [`Coverage`] block, and
    /// empties the builder. O(t log t) for t pages touched.
    pub fn finish(&mut self, data: &mut Vec<u8>) -> Span {
        let start = data.len();
        self.touched.sort_unstable();
        if let Some(&last) = self.touched.last() {
            let words = usize::from(last) / 64 + 1;
            let (mut present, mut full) = ([0u64; WORDS], [0u64; WORDS]);
            for &page in &self.touched {
                let (word, bit) = (usize::from(page) / 64, page % 64);
                present[word] |= 1 << bit;
                if self.pages[usize::from(page)] == [u64::MAX; 4] {
                    full[word] |= 1 << bit;
                }
            }
            data.push(words as u8);
            data.extend_from_slice(&(self.touched.len() as u16).to_le_bytes());
            for word in present[..words].iter().chain(&full[..words]) {
                data.extend_from_slice(&word.to_le_bytes());
            }
            let mut before = 0u16;
            for (present, full) in present[..words].iter().zip(&full[..words]) {
                data.extend_from_slice(&before.to_le_bytes());
                before += (present & !full).count_ones() as u16;
            }
            for &page in &self.touched {
                let bits = std::mem::take(&mut self.pages[usize::from(page)]);
                if bits != [u64::MAX; 4] {
                    for word in bits {
                        data.extend_from_slice(&word.to_le_bytes());
                    }
                }
            }
            self.touched.clear();
        }
        Span {
            start: start as u32,
            len: (data.len() - start) as u32,
        }
    }
}

/// Why a file yields no records.
#[derive(Debug)]
pub enum FileError {
    /// Opening or reading it was refused for want of permission, which
    /// lasts until its permissions, owner, or contents change.
    Denied,
    /// Opening or reading it failed otherwise: an I/O error, or the
    /// process's or the system's limits, which a later walk may not meet.
    Io,
    /// Not a font file by its first bytes.
    NotFont,
    /// A file past [`MAX_FILE`].
    TooLarge,
}

impl From<io::Error> for FileError {
    fn from(error: io::Error) -> FileError {
        match error.kind() {
            io::ErrorKind::PermissionDenied => FileError::Denied,
            _ => FileError::Io,
        }
    }
}

/// A file's records and how many of its faces were not recorded.
#[derive(Debug, Default)]
pub struct FileFaces {
    pub faces: Vec<FaceRecord>,
    pub failed: usize,
}

impl FileFaces {
    /// The faces with `records`, where their parts lie, shared. O(f) for
    /// f faces.
    pub(crate) fn share(mut self, records: Arc<Records>) -> FileFaces {
        for face in &mut self.faces {
            face.records = Arc::clone(&records);
        }
        self
    }
}

/// A font file read in place, within a budget of bytes.
struct Source {
    file: File,
    length: u64,
    /// The bytes still to be read, `None` once a read has asked for more.
    budget: Option<u64>,
}

impl Source {
    /// Takes `length` bytes from the budget, an error past it, as every read
    /// after that is. O(1).
    fn spend(&mut self, length: u64) -> io::Result<()> {
        let budget = self.budget.and_then(|left| left.checked_sub(length));
        self.budget = budget;
        let spent = || io::Error::other("the file's read budget is spent");
        budget.map(drop).ok_or_else(spent)
    }

    /// `length` bytes at `offset`, `None` past the end; an error past the
    /// budget. O(length).
    fn read(&mut self, offset: u64, length: usize) -> io::Result<Option<Vec<u8>>> {
        if offset
            .checked_add(length as u64)
            .is_none_or(|end| end > self.length)
        {
            return Ok(None);
        }
        self.spend(length as u64)?;
        self.file.seek(SeekFrom::Start(offset))?;
        let mut out = vec![0; length];
        self.file.read_exact(&mut out)?;
        Ok(Some(out))
    }
}

/// The tables a face record reads of a WOFF or WOFF2 face, which decodes only
/// these; of the others it needs only whether they are present and their
/// lengths. None takes a `glyf` rebuilt, which every face of a WOFF2 file would
/// do anew and the file's budget does not count.
const READ: [Tag; 11] = [
    Tag::new(b"COLR"),
    Tag::new(b"GPOS"),
    Tag::new(b"GSUB"),
    Tag::new(b"OS/2"),
    Tag::new(b"cmap"),
    Tag::new(b"fvar"),
    Tag::new(b"head"),
    Tag::new(b"hhea"),
    Tag::new(b"maxp"),
    Tag::new(b"name"),
    Tag::new(b"post"),
];

/// The records of the font file at `path`, of `size` bytes and modified at
/// `mtime`, its coverage built in `builder`, their parts written to
/// `records`, whose data holds the path at `path_at`; the records read
/// them once [`FileFaces::share`] gives them `records`.
/// O(f × (t log t + r log r) + B + s + n) for f faces of t tables and r
/// name records, B bytes read, bounded by the read budget, or decoded, once
/// for all faces, and the `cmap` walks' s segments and n code points, bounded
/// by B.
pub(crate) fn read_file(
    path: &Path,
    size: u64,
    mtime: i64,
    records: &mut Records,
    path_at: Span,
    builder: &mut Builder,
) -> Result<FileFaces, FileError> {
    if size > MAX_FILE {
        return Err(FileError::TooLarge);
    }
    let (file, _) = store::open_regular(path)?;
    let mut source = Source {
        file,
        length: size,
        budget: Some(4 * size + (16 << 20)),
    };
    let header = source.read(0, 12)?.ok_or(FileError::NotFont)?;
    let format = container::format(&header).map_err(|_| FileError::NotFont)?;
    let mut out = FileFaces::default();
    let file = (path_at, size, mtime);
    // Adds the record of the face that has the tables of `list`. Once the
    // budget is spent, each face that asks for more fails.
    let mut record = |source: &mut Source,
                      index: u32,
                      list: Result<Option<List>, FileError>,
                      out: &mut FileFaces| {
        let read = list.and_then(|list| match list {
            Some(list) => face(&mut Tables { source, list }, file, index, records, builder),
            None => Ok(None),
        });
        match read {
            Err(error) if source.budget.is_some() => return Err(error),
            Ok(Some(face)) => out.faces.push(face),
            _ => out.failed += 1,
        }
        Ok(())
    };
    match format {
        Format::Sfnt => {
            let list = directory(&mut source, 0);
            record(&mut source, 0, list, &mut out)?;
        }
        Format::Collection => {
            let declared = u32_at(&header, 8).unwrap_or(0);
            let count = declared.min(MAX_FACES);
            out.failed += (declared - count) as usize;
            let Some(offsets) = source.read(12, 4 * count as usize)? else {
                return Ok(FileFaces {
                    faces: Vec::new(),
                    failed: 1,
                });
            };
            for index in 0..count {
                let offset = u32_at(&offsets, 4 * index as usize).expect("read with the count");
                let list = directory(&mut source, u64::from(offset));
                record(&mut source, index, list, &mut out)?;
            }
        }
        // A part of another file, without a name or a character map.
        Format::Cff => return Err(FileError::NotFont),
        Format::Woff | Format::Woff2 => {
            let data = source.read(0, size as usize)?.ok_or(FileError::NotFont)?;
            let declared = container::faces(&data).unwrap_or(0);
            let count = declared.min(MAX_FACES);
            out.failed += (declared - count) as usize;
            if declared == 0 {
                out.failed += 1;
            }
            let mut stream = Vec::new();
            let Ok(faces) = container::tables(&data, 0..count, &READ, &mut stream) else {
                out.failed += count as usize;
                return Ok(out);
            };
            for (index, face) in (0..count).zip(faces) {
                let face = face.ok().filter(|face| known_version(face.flavor));
                let list = face.map(|face| List::Decoded(face.tables));
                record(&mut source, index, Ok(list), &mut out)?;
            }
        }
    }
    Ok(out)
}

/// Whether `version` is an sfnt's: TrueType's 1.0 or `true`, or `OTTO`.
fn known_version(version: u32) -> bool {
    [
        0x0001_0000,
        u32::from_be_bytes(*b"OTTO"),
        u32::from_be_bytes(*b"true"),
    ]
    .contains(&version)
}

/// A face's tables, sorted by tag, of two with one tag the first kept, as
/// [`Font::table`](crate::tables::Font::table) finds them.
enum List<'s> {
    /// Its directory's records, to be read in place, those outside the file
    /// dropped.
    File(Vec<(Tag, u64, u32)>),
    /// Decoded from a WOFF or WOFF2 file, only the tables of [`READ`] with
    /// their data.
    Decoded(Vec<container::Table<'s>>),
}

/// The tables of a face, read within the budget of its file.
struct Tables<'s> {
    source: &'s mut Source,
    list: List<'s>,
}

impl Tables<'_> {
    /// Where table `tag` is in the list, by binary search. O(log t) for t
    /// tables.
    fn find(&self, tag: &[u8; 4]) -> Option<usize> {
        let tag = Tag::new(tag);
        match &self.list {
            List::File(records) => records.binary_search_by_key(&tag, |r| r.0).ok(),
            List::Decoded(tables) => tables.binary_search_by_key(&tag, |t| t.tag).ok(),
        }
    }

    fn has(&self, tag: &[u8; 4]) -> bool {
        self.find(tag).is_some()
    }

    /// Table `tag`'s length. O(log t).
    fn length(&self, tag: &[u8; 4]) -> Option<u32> {
        let at = self.find(tag)?;
        Some(match &self.list {
            List::File(records) => records[at].2,
            List::Decoded(tables) => tables[at].length,
        })
    }

    /// Table `tag` whole. O(log t + its length).
    fn table(&mut self, tag: &[u8; 4]) -> io::Result<Option<Vec<u8>>> {
        let Some(at) = self.find(tag) else {
            return Ok(None);
        };
        let length = match &self.list {
            List::File(records) => records[at].2,
            List::Decoded(tables) => tables[at].length,
        };
        self.read(at, tag, 0, length as usize)
    }

    /// `length` bytes from `start` of table `tag`, `None` past its end.
    /// O(log t + length).
    fn part(&mut self, tag: &[u8; 4], start: u64, length: usize) -> io::Result<Option<Vec<u8>>> {
        match self.find(tag) {
            Some(at) => self.read(at, tag, start, length),
            None => Ok(None),
        }
    }

    /// `length` bytes from `start` of the table at `at` in the list, `tag`,
    /// which is one of [`READ`] where the tables are decoded; `None` past its
    /// end. O(length).
    fn read(
        &mut self,
        at: usize,
        tag: &[u8; 4],
        start: u64,
        length: usize,
    ) -> io::Result<Option<Vec<u8>>> {
        match &self.list {
            List::File(records) => {
                let (_, offset, table) = records[at];
                if start + length as u64 > u64::from(table) {
                    return Ok(None);
                }
                self.source.read(offset + start, length)
            }
            List::Decoded(tables) => {
                debug_assert!(READ.contains(&Tag::new(tag)), "a table decoded");
                let data = tables[at].data.as_deref().unwrap_or_default();
                let start = usize::try_from(start).ok();
                let Some(part) = start.and_then(|start| data.get(start..)?.get(..length)) else {
                    return Ok(None);
                };
                self.source.spend(length as u64)?;
                Ok(Some(part.to_vec()))
            }
        }
    }
}

/// The tables of the face whose directory is at `offset` of `source`;
/// `None` when it is not an sfnt's or does not fit the file. O(t log t)
/// for t tables.
fn directory(source: &mut Source, offset: u64) -> Result<Option<List<'static>>, FileError> {
    let Some(header) = source.read(offset, 12)? else {
        return Ok(None);
    };
    if !known_version(u32_at(&header, 0).expect("12 bytes")) {
        return Ok(None);
    }
    let count = usize::from(u16_at(&header, 4).expect("12 bytes"));
    let Some(directory) = source.read(offset + 12, 16 * count)? else {
        return Ok(None);
    };
    let count = count.min(MAX_TABLES.into());
    let mut entries = Vec::with_capacity(count);
    for entry in directory.chunks_exact(16).take(count) {
        let tag = Tag(entry[..4].try_into().expect("16 bytes"));
        let at = u64::from(u32_at(entry, 8).expect("16 bytes"));
        let length = u32_at(entry, 12).expect("16 bytes");
        if at + u64::from(length) <= source.length {
            entries.push((tag, at, length));
        }
    }
    entries.sort_by_key(|entry| entry.0);
    entries.dedup_by_key(|entry| entry.0);
    Ok(Some(List::File(entries)))
}

/// The record of the face of `tables`, of a `file` (its path's place in
/// `records`, size, and time), its parts written to `records`; `None`
/// when it lacks a required table, when its `head`, `hhea`, `hmtx`,
/// `maxp`, or `loca` is malformed, or when it needs its bytecode.
/// O(log t + r log r + b + s + n).
fn face(
    tables: &mut Tables,
    file: (Span, u64, i64),
    index: u32,
    records: &mut Records,
    builder: &mut Builder,
) -> Result<Option<FaceRecord>, FileError> {
    let Some(hhea) = tables.table(b"hhea")?.and_then(|t| Header::parse(&t).ok()) else {
        return Ok(None);
    };
    let long_metrics = 4 * u64::from(hhea.metrics);
    if hhea.metrics == 0
        || tables
            .length(b"hmtx")
            .is_none_or(|length| u64::from(length) < long_metrics)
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
        .length(b"loca")
        .is_some_and(|length| u64::from(length) < loca_entry * (u64::from(glyph_count) + 1));
    if tables.has(b"glyf") && loca_short {
        return Ok(None);
    }
    let name_table = tables.table(b"name")?;
    let name_records = name_table
        .as_deref()
        .and_then(|table| Names::parse(table).ok());
    let names = |source: &mut Source, id: u16| -> io::Result<Option<String>> {
        let Some(records) = &name_records else {
            return Ok(None);
        };
        source.spend(records.size(id))?;
        let name = records.name(id);
        Ok(name.filter(|name| name.len() <= MAX_NAME_BYTES))
    };
    let mut family_names = Vec::new();
    for id in [name::TYPOGRAPHIC_FAMILY, name::WWS_FAMILY, name::FAMILY] {
        let Some(records) = &name_records else {
            break;
        };
        tables.source.spend(records.size(id))?;
        // A record over twice the limit decodes to over the limit: UTF-16
        // takes at most 2 bytes per UTF-8 byte, Mac OS Roman 1.
        for string in records.all(id, MAX_NAMES, 2 * MAX_NAME_BYTES) {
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
    let variations = tables.table(b"fvar")?.unwrap_or_default();
    let fvar = Fvar::parse(&variations).unwrap_or_default();
    let coverage = match tables.table(b"cmap")? {
        Some(table) => {
            let font_page = os2.map_or(0, |os2| os2.font_page);
            let choice = cmap::choose(&table, font_page).unwrap_or_default();
            // Only Chinese faces are known to need their bytecode.
            if tables.has(b"fpgm")
                && cmap::glyph(&table, &choice, '一'.into()).is_some()
                && needs_bytecode(tables, &head, glyph_count)?
            {
                return Ok(None);
            }
            cmap::coverage(&table, &choice, glyph_count, |first, last| {
                builder.add(first, last)
            });
            builder.finish(&mut records.data)
        }
        None => Span::default(),
    };
    let mut scripts = Vec::new();
    for tag in [b"GSUB", b"GPOS"] {
        script_tags(tables, tag, &mut scripts)?;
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
    // The names, and each family name as the name of the same string.
    let mut names_at = [Str::NONE; 6];
    let ids = [
        name::FAMILY,
        name::SUBFAMILY,
        name::TYPOGRAPHIC_FAMILY,
        name::TYPOGRAPHIC_SUBFAMILY,
        name::WWS_FAMILY,
        name::WWS_SUBFAMILY,
    ];
    for (at, id) in names_at.iter_mut().zip(ids) {
        if let Some(name) = names(tables.source, id)? {
            *at = records.push_str(&name);
        }
    }
    let subfamily = [names_at[3], names_at[5], names_at[1]]
        .into_iter()
        .filter_map(|at| records.str(at))
        .find(|name| !name.is_empty());
    let style = Style::new(os2.as_ref(), head.mac_style, italic_angle, subfamily, &fvar);
    let mut list = Vec::with_capacity(NAME_ENTRY * family_names.len());
    for name in &family_names {
        let same = names_at
            .iter()
            .find(|&&at| records.str(at) == Some(name.as_str()));
        let at = match same {
            Some(&at) => at,
            None => records.push_str(name),
        };
        list.extend_from_slice(&at.start.to_le_bytes());
        list.extend_from_slice(&at.len.to_le_bytes());
    }
    let family_names = records.push_bytes(&list);
    list.clear();
    for instance in fvar.instances(&variations).take(MAX_INSTANCES) {
        let at = |tag: &[u8; 4]| {
            fvar.axes
                .iter()
                .position(|axis| axis.tag == Tag::new(tag))
                .and_then(|axis| instance.coordinates.get(axis).copied())
        };
        let name = names(tables.source, instance.name)?;
        let name = name.map_or(Str::NONE, |name| records.push_str(&name));
        list.extend_from_slice(&name.start.to_le_bytes());
        list.extend_from_slice(&name.len.to_le_bytes());
        for value in [
            at(b"wght").unwrap_or(style.weight.min),
            at(b"wdth").unwrap_or(style.width.min),
            at(b"ital").unwrap_or(style.italic.map_or(0.0, |i| i.min)),
            at(b"slnt").map_or(style.oblique.map_or(0.0, |o| o.min), |s| -s),
        ] {
            list.extend_from_slice(&value.to_le_bytes());
        }
    }
    let instances = records.push_bytes(&list);
    let scripts: Vec<u8> = scripts.iter().flat_map(|tag| tag.0).collect();
    let scripts = records.push_bytes(&scripts);
    let (path, size, mtime) = file;
    Ok(Some(FaceRecord {
        index,
        size,
        mtime,
        weight: style.weight,
        width: style.width,
        italic: style.italic,
        oblique: style.oblique,
        axes: style.axes,
        bold: style.bold,
        color,
        morx_only: tables.has(b"morx") && !tables.has(b"GSUB") && !tables.has(b"GPOS"),
        outlines: tables.has(b"glyf") || tables.has(b"CFF ") || tables.has(b"CFF2"),
        records: Arc::default(),
        parts: Parts {
            path,
            names: names_at,
            family_names,
            instances,
            scripts,
            coverage,
        },
    }))
}

/// The most glyphs of a face that [`needs_bytecode`] asks.
const ASKED: u16 = 64;

/// Whether the glyphs of the face make sense only once their bytecode has run
/// ([`glyf::needs_bytecode`]), told by [`ASKED`] glyphs spread evenly over it,
/// as most in such a face are composites. `false` for a WOFF or WOFF2 file,
/// whose glyphs are not decoded. O(log t + g) for t tables and g glyphs.
fn needs_bytecode(tables: &mut Tables, head: &Head, glyph_count: u16) -> io::Result<bool> {
    if matches!(tables.list, List::Decoded(_)) {
        return Ok(false);
    }
    let entry = if head.long_loca { 4 } else { 2 };
    let length = entry * (usize::from(glyph_count) + 1);
    let Some(loca) = tables.part(b"loca", 0, length)? else {
        return Ok(false);
    };
    let loca = Loca::checked(&loca, head.long_loca, glyph_count);
    let glyphs = (0..glyph_count).step_by(usize::from(glyph_count / ASKED) + 1);
    glyf::needs_bytecode(head.units_per_em, glyphs, |glyph| {
        let Ok(range) = loca.range(glyph) else {
            return Ok(None);
        };
        let length = range.len().min(glyf::ASKED_BYTES);
        tables.part(b"glyf", range.start as u64, length)
    })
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

/// Whether a subfamily name describes an italic or oblique face, by its words,
/// split at non-letters and ASCII camelCase boundaries. A word preceded by a
/// negation (`non`, `not`, `no`, `un`) is skipped. O(length).
fn style_name_slope(name: &str) -> (bool, bool) {
    let (mut italic, mut oblique, mut negated) = (false, false, false);
    let mut chars = name.char_indices().peekable();
    while let Some((start, first)) = chars.next() {
        if !first.is_alphabetic() {
            if !matches!(first, '-' | '_' | ' ') {
                negated = false;
            }
            continue;
        }
        let mut prev = first;
        let mut end = start + first.len_utf8();
        while let Some(&(at, c)) = chars.peek() {
            if !c.is_alphabetic() {
                break;
            }
            let next_lower = name[at + c.len_utf8()..]
                .chars()
                .next()
                .is_some_and(|next| next.is_ascii_lowercase());
            if c.is_ascii_uppercase() && (prev.is_ascii_lowercase() || next_lower) {
                break;
            }
            chars.next();
            prev = c;
            end = at + c.len_utf8();
        }
        let word = &name[start..end];
        if ["non", "not", "no", "un"]
            .iter()
            .any(|other| word.eq_ignore_ascii_case(other))
        {
            negated = true;
            continue;
        }
        if !negated {
            if ["oblique", "slanted", "slant", "inclined", "incline"]
                .iter()
                .any(|other| word.eq_ignore_ascii_case(other))
            {
                oblique = true;
            } else if ["italic", "italics", "italique", "kursiv", "corsivo"]
                .iter()
                .any(|other| word.eq_ignore_ascii_case(other))
            {
                italic = true;
            }
        }
        negated = false;
    }
    (italic, oblique)
}

impl Style {
    /// From `OS/2`'s weight and width classes and `fsSelection`, else
    /// `head`'s `macStyle`, then `subfamily` (name ID 17, else 22, else 2)
    /// when both leave a face upright, then `fvar`'s `wght`, `wdth`, `slnt`,
    /// and `ital` axes, whose ranges replace them. An oblique face leans by
    /// `post`'s negated italic angle, else 14°, CSS's `oblique`. O(a + l)
    /// for a axes and a subfamily name of l bytes.
    fn new(
        os2: Option<&Os2>,
        mac_style: u16,
        italic_angle: f32,
        subfamily: Option<&str>,
        fvar: &Fvar,
    ) -> Style {
        let weight = os2
            .map(|os2| os2.weight)
            .filter(|&weight| WEIGHT_RANGE.contains(f32::from(weight)))
            .map_or(if mac_style & 1 != 0 { 700.0 } else { 400.0 }, f32::from);
        let width = os2.and_then(|os2| width_class(os2.width)).unwrap_or(100.0);
        let (mut italic, mut oblique, bold) = match os2 {
            Some(os2) => (
                os2.selection & Os2::ITALIC != 0,
                os2.selection & (1 << 9) != 0,
                os2.selection & Os2::BOLD != 0,
            ),
            None => (mac_style & 2 != 0, false, mac_style & 1 != 0),
        };
        if !italic && !oblique {
            italic = mac_style & 2 != 0;
            if !italic {
                if let Some(name) = subfamily {
                    (italic, oblique) = style_name_slope(name);
                }
            }
        }
        let angle = if italic_angle != 0.0 {
            OBLIQUE_RANGE.clamp(-italic_angle)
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
                        min: WEIGHT_RANGE.clamp(min),
                        max: WEIGHT_RANGE.clamp(max),
                    };
                    style.axes.0 |= Axes::WGHT;
                }
                b"wdth" => {
                    style.width = Interval {
                        min: WIDTH_RANGE.clamp(min),
                        max: WIDTH_RANGE.clamp(max),
                    };
                    style.axes.0 |= Axes::WDTH;
                }
                b"slnt" => {
                    style.oblique = Some(Interval {
                        min: OBLIQUE_RANGE.clamp(-max),
                        max: OBLIQUE_RANGE.clamp(-min),
                    });
                    style.axes.0 |= Axes::SLNT;
                }
                b"ital" => {
                    style.italic = Some(Interval {
                        min: ITALIC_RANGE.clamp(min),
                        max: ITALIC_RANGE.clamp(max),
                    });
                    style.axes.0 |= Axes::ITAL;
                }
                _ => {}
            }
        }
        style
    }
}
