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
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::Arc;

use crate::compress::Limits;
use crate::container::{self, Format};
use crate::outline::glyf;
use crate::tables::glyf::Loca;
use crate::tables::metrics::{self, Head, Header, Os2, Post};
use crate::tables::name;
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
    #[inline]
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
/// records of one font file, one walk, or one index cache file share: their
/// strings one after another in `text`, and in `data` (at `data_base..data_base + data_len`)
/// their files' paths, family name and named instance lists, script tags, and
/// [`Coverage`] blocks.
#[derive(Clone, Debug, Default)]
pub(crate) struct Records {
    pub text: String,
    pub data: Vec<u8>,
    /// Start offset of logical data inside `self.data` (0 for freshly scanned
    /// records; non-zero when `self.data` reuses a `Stored` buffer zero-copy).
    data_base: usize,
    data_len: usize,
}

impl Records {
    /// Builds `Records` reusing a raw cache file buffer `raw` whose logical
    /// `data` bytes occupy `data_base..data_base + data_len`. O(1).
    pub fn from_backed(text: String, raw: Vec<u8>, data_base: usize, data_len: usize) -> Records {
        Records {
            text,
            data: raw,
            data_base,
            data_len,
        }
    }

    /// Logical data bytes slice. O(1).
    #[inline]
    pub fn data_slice(&self) -> &[u8] {
        &self.data[self.data_base..self.data_base + self.data_len]
    }

    /// Appends `string`, of at most [`MAX_NAME_BYTES`]. O(its length).
    pub fn push_str(&mut self, string: &str) -> Str {
        let start = self.text.len() as u32;
        self.text.push_str(string);
        Str {
            start,
            len: string.len() as u16,
        }
    }

    /// Appends `bytes`. O(their length), or O(existing data + their length)
    /// when detaching from a shared cache backing buffer.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> Span {
        if self.data_base != 0 || self.data_len != self.data.len() {
            let mut owned = Vec::with_capacity(self.data_len + bytes.len());
            owned.extend_from_slice(&self.data[self.data_base..self.data_base + self.data_len]);
            self.data = owned;
            self.data_base = 0;
        }
        let start = self.data.len() as u32;
        self.data.extend_from_slice(bytes);
        self.data_len = self.data.len();
        Span {
            start,
            len: bytes.len() as u32,
        }
    }

    /// Updates `data_len` after direct mutation of `self.data` (e.g. coverage
    /// finish). O(1).
    #[inline]
    pub fn sync_data_len(&mut self) {
        debug_assert_eq!(self.data_base, 0);
        self.data_len = self.data.len();
    }

    /// The string `at`, `None` for none or one past the text. O(1).
    #[inline]
    pub fn str(&self, at: Str) -> Option<&str> {
        if at.len == u16::MAX {
            return None;
        }
        let start = at.start as usize;
        self.text.get(start..start + usize::from(at.len))
    }

    /// The bytes `at`, none past the data. O(1).
    #[inline]
    pub fn bytes(&self, at: Span) -> &[u8] {
        self.data_slice().get(at.range()).unwrap_or_default()
    }
}

/// Where a face record's variable-length parts lie in its [`Records`].
///
/// The four per-face byte runs (`family_names`, `instances`, `scripts`, and
/// `coverage`) sit contiguously in `Records::data` starting at `data_start` in
/// that exact order, so one `u32` offset plus packed lengths replaces four
/// `Span`s. Name starts sit in `[u32; 6]` and the six 10-bit lengths
/// (`0..=1022`, `0x3ff` for none) pack into `[u32; 2]`. Total size: 52 B,
/// keeping `FaceRecord` at 128 B.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Parts {
    /// Start offsets in `Records::text` for name IDs 1, 2, 16, 17, 21, and 22.
    name_starts: [u32; 6],
    /// Six 10-bit byte lengths in `Records::text` (names 0..3 in word 0,
    /// names 3..6 in word 1; `NAME_LEN_NONE` = `0x3ff` for none).
    name_lens: [u32; 2],
    /// Start offset of the file's path in `Records::data`.
    path_start: u32,
    /// Start offset of `[family_names, instances, scripts, coverage]` in `Records::data`.
    data_start: u32,
    /// Length in bytes of the coverage block.
    coverage_len: u32,
    /// Packed byte lengths: `family_names` (bits 0..7, max 127), `instances`
    /// (bits 7..20, max 8191), and `scripts` (bits 20..32, max 4095).
    lens_packed: u32,
    /// Length in bytes of the file's path.
    path_len: u16,
}

const NAME_LEN_NONE: u32 = 0x3ff;
const FAM_MASK: u32 = (1 << 7) - 1;
const INST_SHIFT: u32 = 7;
const INST_MASK: u32 = (1 << 13) - 1;
const SCRIPT_SHIFT: u32 = 20;

#[inline]
fn encode_name_len(len: u16) -> u32 {
    if len == u16::MAX {
        NAME_LEN_NONE
    } else {
        debug_assert!(u32::from(len) < NAME_LEN_NONE);
        u32::from(len).min(NAME_LEN_NONE - 1)
    }
}

#[inline]
fn decode_name_len(bits: u32) -> u16 {
    if bits == NAME_LEN_NONE {
        u16::MAX
    } else {
        bits as u16
    }
}

impl Parts {
    /// Packs the six names, path span, and four contiguous per-face data spans.
    /// O(1).
    #[inline]
    pub fn from_spans(
        path: Span,
        names: [Str; 6],
        family_names_len: u32,
        instances_len: u32,
        scripts_len: u32,
        coverage: Span,
        data_start: u32,
    ) -> Parts {
        debug_assert!(family_names_len <= FAM_MASK);
        debug_assert!(instances_len <= INST_MASK);
        debug_assert!(scripts_len < (1 << 12));
        debug_assert!(path.len <= u32::from(u16::MAX));
        let w0 = encode_name_len(names[0].len)
            | (encode_name_len(names[1].len) << 10)
            | (encode_name_len(names[2].len) << 20);
        let w1 = encode_name_len(names[3].len)
            | (encode_name_len(names[4].len) << 10)
            | (encode_name_len(names[5].len) << 20);
        Parts {
            name_starts: names.map(|s| s.start),
            name_lens: [w0, w1],
            path_start: path.start,
            data_start,
            coverage_len: coverage.len,
            lens_packed: family_names_len
                | (instances_len << INST_SHIFT)
                | (scripts_len << SCRIPT_SHIFT),
            path_len: path.len as u16,
        }
    }

    #[inline]
    pub fn name(&self, i: usize) -> Str {
        let word = self.name_lens[i / 3];
        let shift = (i % 3) * 10;
        Str {
            start: self.name_starts[i],
            len: decode_name_len((word >> shift) & NAME_LEN_NONE),
        }
    }

    #[inline]
    pub fn path_span(&self) -> Span {
        Span {
            start: self.path_start,
            len: u32::from(self.path_len),
        }
    }

    #[inline]
    pub fn family_names_len(&self) -> u32 {
        self.lens_packed & FAM_MASK
    }

    #[inline]
    pub fn instances_len(&self) -> u32 {
        (self.lens_packed >> INST_SHIFT) & INST_MASK
    }

    #[inline]
    pub fn scripts_len(&self) -> u32 {
        self.lens_packed >> SCRIPT_SHIFT
    }

    #[inline]
    pub fn family_names_span(&self) -> Span {
        Span {
            start: self.data_start,
            len: self.family_names_len(),
        }
    }

    #[inline]
    pub fn instances_span(&self) -> Span {
        Span {
            start: self.data_start + self.family_names_len(),
            len: self.instances_len(),
        }
    }

    #[inline]
    pub fn scripts_span(&self) -> Span {
        Span {
            start: self.data_start + self.family_names_len() + self.instances_len(),
            len: self.scripts_len(),
        }
    }

    #[inline]
    pub fn coverage_span(&self) -> Span {
        Span {
            start: self.data_start
                + self.family_names_len()
                + self.instances_len()
                + self.scripts_len(),
            len: self.coverage_len,
        }
    }

    /// End offset of the face's contiguous data run in `Records::data`. O(1).
    #[inline]
    pub fn data_end(&self) -> u32 {
        self.data_start
            + self.family_names_len()
            + self.instances_len()
            + self.scripts_len()
            + self.coverage_len
    }

    /// Test helper: replaces one name slot. O(1).
    #[cfg(test)]
    pub fn set_name(&mut self, i: usize, at: Str) {
        self.name_starts[i] = at.start;
        let word = &mut self.name_lens[i / 3];
        let shift = (i % 3) * 10;
        *word = (*word & !(NAME_LEN_NONE << shift)) | (encode_name_len(at.len) << shift);
    }

    /// Test helper: replaces one of the four contiguous data runs by
    /// re-appending all four runs to `records`. O(data bytes).
    #[cfg(test)]
    pub fn replace_runs(
        &mut self,
        records: &mut Records,
        family_names: Option<&[u8]>,
        instances: Option<&[u8]>,
        scripts: Option<&[u8]>,
        coverage: Option<&[u8]>,
    ) {
        let fam = family_names
            .map(<[u8]>::to_vec)
            .unwrap_or_else(|| records.bytes(self.family_names_span()).to_vec());
        let inst = instances
            .map(<[u8]>::to_vec)
            .unwrap_or_else(|| records.bytes(self.instances_span()).to_vec());
        let scr = scripts
            .map(<[u8]>::to_vec)
            .unwrap_or_else(|| records.bytes(self.scripts_span()).to_vec());
        let cov = coverage
            .map(<[u8]>::to_vec)
            .unwrap_or_else(|| records.bytes(self.coverage_span()).to_vec());
        let start = records.push_bytes(&fam).start;
        let _ = records.push_bytes(&inst);
        let _ = records.push_bytes(&scr);
        let _ = records.push_bytes(&cov);
        self.data_start = start;
        self.coverage_len = cov.len() as u32;
        self.lens_packed = (fam.len() as u32)
            | ((inst.len() as u32) << INST_SHIFT)
            | ((scr.len() as u32) << SCRIPT_SHIFT);
    }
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
    #[inline]
    pub fn path(&self) -> &Path {
        Path::new(OsStr::from_bytes(
            self.records.bytes(self.parts.path_span()),
        ))
    }

    /// Name IDs 1, 2, 16, 17, 21, and 22 in the record [`name::name`]
    /// prefers.
    #[inline]
    pub fn family(&self) -> Option<&str> {
        self.records.str(self.parts.name(0))
    }

    #[inline]
    pub fn subfamily(&self) -> Option<&str> {
        self.records.str(self.parts.name(1))
    }

    #[inline]
    pub fn typographic_family(&self) -> Option<&str> {
        self.records.str(self.parts.name(2))
    }

    #[inline]
    pub fn typographic_subfamily(&self) -> Option<&str> {
        self.records.str(self.parts.name(3))
    }

    #[inline]
    pub fn wws_family(&self) -> Option<&str> {
        self.records.str(self.parts.name(4))
    }

    #[inline]
    pub fn wws_subfamily(&self) -> Option<&str> {
        self.records.str(self.parts.name(5))
    }

    /// Every distinct string of name IDs 16, 21, and 1 in any language,
    /// in that order: the names the family index finds the face by.
    #[inline]
    pub fn family_names(&self) -> impl ExactSizeIterator<Item = &str> + Clone {
        let records = &*self.records;
        records
            .bytes(self.parts.family_names_span())
            .chunks_exact(NAME_ENTRY)
            .map(|entry| records.str(name_entry(entry)).unwrap_or_default())
    }

    /// Its `fvar` named instances' styles.
    pub fn named_instances(&self) -> impl ExactSizeIterator<Item = NamedStyle<'_>> + Clone {
        let records = &*self.records;
        records
            .bytes(self.parts.instances_span())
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
            .bytes(self.parts.scripts_span())
            .chunks_exact(TAG_ENTRY)
            .map(|tag| Tag(array(tag)))
    }

    /// Whether `GSUB` or `GPOS` lists script `tag`. O(log s) for s tags.
    pub fn has_script(&self, tag: Tag) -> bool {
        let tags = self.records.bytes(self.parts.scripts_span());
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

    #[inline]
    pub fn coverage(&self) -> Coverage<'_> {
        Coverage {
            block: self.records.bytes(self.parts.coverage_span()),
        }
    }
}

/// The string a [`NAME_ENTRY`] or [`INSTANCE_ENTRY`] starts with. O(1).
#[inline]
pub(crate) fn name_entry(entry: &[u8]) -> Str {
    Str {
        start: u32::from_le_bytes(array(entry)),
        len: u16::from_le_bytes(array(&entry[4..])),
    }
}

/// The first `N` bytes of `bytes`, zeros when it is shorter. O(N).
#[inline]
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
                self.records.str(self.parts.name(i)) == other.records.str(other.parts.name(i))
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

/// Counts set bits across `bytes` using 64-bit `POPCNT`. O(bytes.len()).
#[inline]
fn popcnt_bytes(bytes: &[u8]) -> usize {
    let mut total = 0usize;
    let mut chunks = bytes.chunks_exact(8);
    for chunk in &mut chunks {
        total += u64::from_le_bytes(chunk.try_into().expect("8 bytes")).count_ones() as usize;
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut last = [0u8; 8];
        last[..rem.len()].copy_from_slice(rem);
        total += u64::from_le_bytes(last).count_ones() as usize;
    }
    total
}

/// Code point coverage as 256-code-point pages with two-tier 32-cp sub-block
/// compression, read in place from a block of little-endian fields:
///
/// - `words: u8` (`W`, `1..=68`), `pages: u16` (`P`, `1..=4352`)
/// - `presence: [u64; W]` — pages with ≥ 1 covered code point
/// - `full: [u64; W]` — pages holding all 256 code points (0 B payload)
/// - `sparse: [u64; W]` — partial pages with `1..=7` non-zero `u32` sub-blocks
/// - `dense_ranks: [u16; W]` — dense partial pages before each word
/// - `sparse_ranks: [u16; W]` — sparse partial pages before each word
/// - `sparse_u32_ranks: [u16; W]` — non-zero `u32` sub-blocks in sparse pages
///   before each word
/// - `masks: [u8; sparse_total]` — 8-bit sub-block presence mask per sparse
///   page (`0 < mask < 0xff`)
/// - `sparse_words: [u32; total_sparse_u32s]` — non-zero sub-block words in
///   page and sub-block order
/// - `dense_bits: [[u32; 8]; dense_total]` — raw 32 B pages for dense partial
///   pages (all 8 sub-blocks non-zero, not all `u32::MAX`)
///
/// No coverage is an empty block. Sparse pages take `5..=29` B instead of 32 B
/// with O(1) lookup (at most 8 `POPCNT` instructions over ≤ 63 mask bytes).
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
    #[inline]
    fn u16(&self, at: usize) -> u16 {
        u16::from_le_bytes(array(self.block.get(at..).unwrap_or_default()))
    }

    #[inline]
    fn u32(&self, at: usize) -> u32 {
        u32::from_le_bytes(array(self.block.get(at..).unwrap_or_default()))
    }

    #[inline]
    fn u64(&self, at: usize) -> u64 {
        u64::from_le_bytes(array(self.block.get(at..).unwrap_or_default()))
    }

    #[inline]
    fn words(&self) -> usize {
        usize::from(self.block.first().copied().unwrap_or(0))
    }

    /// Total number of sparse partial pages in a valid block. O(1).
    #[inline]
    fn sparse_total(&self, words: usize) -> usize {
        let last = words - 1;
        let sparse = self.u64(3 + 16 * words + 8 * last);
        usize::from(self.u16(3 + 26 * words + 2 * last)) + sparse.count_ones() as usize
    }

    /// Total number of dense partial pages in a valid block. O(1).
    #[inline]
    fn dense_total(&self, words: usize) -> usize {
        let last = words - 1;
        let present = self.u64(3 + 8 * last);
        let full = self.u64(3 + 8 * words + 8 * last);
        let sparse = self.u64(3 + 16 * words + 8 * last);
        usize::from(self.u16(3 + 24 * words + 2 * last))
            + (present & !full & !sparse).count_ones() as usize
    }

    /// Whether `c` is covered. O(1).
    pub fn contains(&self, c: char) -> bool {
        let c = c as usize;
        let (page, word) = (c >> 8, c >> 14);
        let words = self.words();
        if word >= words {
            return false;
        }
        let bit = page & 63;
        let present = self.u64(3 + 8 * word);
        if present >> bit & 1 == 0 {
            return false;
        }
        let full = self.u64(3 + 8 * words + 8 * word);
        if full >> bit & 1 != 0 {
            return true;
        }
        let below = (1u64 << bit) - 1;
        let sparse = self.u64(3 + 16 * words + 8 * word);
        let masks_base = 3 + 30 * words;
        if sparse >> bit & 1 != 0 {
            let local_rank = (sparse & below).count_ones() as usize;
            let mask_start = masks_base + usize::from(self.u16(3 + 26 * words + 2 * word));
            let Some(&my_mask) = self.block.get(mask_start + local_rank) else {
                return false;
            };
            let sub = (c & 0xff) >> 5;
            if (my_mask >> sub) & 1 == 0 {
                return false;
            }
            let prev_masks = self
                .block
                .get(mask_start..mask_start + local_rank)
                .unwrap_or_default();
            let u32_index = usize::from(self.u16(3 + 28 * words + 2 * word))
                + popcnt_bytes(prev_masks)
                + (my_mask & ((1u8 << sub) - 1)).count_ones() as usize;
            let words_base = masks_base + self.sparse_total(words);
            return (self.u32(words_base + 4 * u32_index) >> (c & 31)) & 1 != 0;
        }
        let dense_rank = usize::from(self.u16(3 + 24 * words + 2 * word))
            + (present & !full & !sparse & below).count_ones() as usize;
        let Some(dense_base) = self.block.len().checked_sub(32 * self.dense_total(words)) else {
            return false;
        };
        let at = dense_base + 32 * dense_rank + 8 * ((c & 0xff) >> 6);
        self.u64(at) >> (c & 63) & 1 != 0
    }

    /// The number of covered code points. O(w + b) for w presence words
    /// and b payload bytes.
    pub fn len(&self) -> usize {
        let words = self.words();
        if words == 0 {
            return 0;
        }
        let full: usize = (0..words)
            .map(|word| self.u64(3 + 8 * words + 8 * word).count_ones() as usize)
            .sum();
        let payload = self
            .block
            .get(3 + 30 * words + self.sparse_total(words)..)
            .unwrap_or_default();
        256 * full + popcnt_bytes(payload)
    }

    pub fn is_empty(&self) -> bool {
        self.page_count() == 0
    }

    /// The number of pages with a covered code point.
    #[inline]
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
    #[inline]
    pub(crate) fn block(&self) -> &'a [u8] {
        self.block
    }

    /// Whether `block` is a valid coverage block as [`CoverageBuilder::finish`]
    /// writes it. O(W + B) for its W words and B payload bytes.
    pub(crate) fn valid(block: &[u8]) -> bool {
        let [words, low, high, rest @ ..] = block else {
            return block.is_empty();
        };
        let (words, pages) = (
            usize::from(*words),
            usize::from(u16::from_le_bytes([*low, *high])),
        );
        if words == 0 || words > WORDS || pages == 0 || pages > PAGES || rest.len() < 30 * words {
            return false;
        }
        let (presence, rest) = rest.split_at(8 * words);
        let (fulls, rest) = rest.split_at(8 * words);
        let (sparses, rest) = rest.split_at(8 * words);
        let (dense_ranks, rest) = rest.split_at(2 * words);
        let (sparse_ranks, rest) = rest.split_at(2 * words);
        let (sparse_u32_ranks, rest) = rest.split_at(2 * words);
        let u64_at = |bytes: &[u8]| u64::from_le_bytes(bytes.try_into().expect("8 bytes"));
        let u32_at_le = |bytes: &[u8]| u32::from_le_bytes(bytes.try_into().expect("4 bytes"));
        let u16_at_le = |bytes: &[u8]| u16::from_le_bytes(bytes.try_into().expect("2 bytes"));
        let last_off = words - 1;
        let sparse_total_est = usize::from(u16_at_le(&sparse_ranks[2 * last_off..]))
            + u64_at(&sparses[8 * last_off..]).count_ones() as usize;
        if rest.len() < sparse_total_est {
            return false;
        }
        let (masks, payload) = rest.split_at(sparse_total_est);
        let mut total = 0usize;
        let mut dense_total = 0usize;
        let mut sparse_total = 0usize;
        let mut running_u32s = 0usize;
        let mut last = 0u64;
        let mut bad_mask = false;
        const LO: u64 = 0x0101_0101_0101_0101;
        const HI: u64 = 0x8080_8080_8080_8080;
        let iter = presence
            .chunks_exact(8)
            .zip(fulls.chunks_exact(8))
            .zip(sparses.chunks_exact(8))
            .zip(dense_ranks.chunks_exact(2))
            .zip(sparse_ranks.chunks_exact(2))
            .zip(sparse_u32_ranks.chunks_exact(2));
        for (((((present, full), sparse), dr), sr), sur) in iter {
            let (present, full, sparse) = (u64_at(present), u64_at(full), u64_at(sparse));
            let dr = usize::from(u16_at_le(dr));
            let sr = usize::from(u16_at_le(sr));
            let sur = usize::from(u16_at_le(sur));
            if (full | sparse) & !present != 0
                || full & sparse != 0
                || dr != dense_total
                || sr != sparse_total
                || sur != running_u32s
            {
                return false;
            }
            let sparse_cnt = sparse.count_ones() as usize;
            let end = sparse_total + sparse_cnt;
            let Some(slice) = masks.get(sparse_total..end) else {
                return false;
            };
            let mut mchunks = slice.chunks_exact(8);
            for chunk in &mut mchunks {
                let v = u64_at(chunk);
                let nv = !v;
                bad_mask |= ((v.wrapping_sub(LO) & nv) | (nv.wrapping_sub(LO) & v)) & HI != 0;
                running_u32s += v.count_ones() as usize;
            }
            for &m in mchunks.remainder() {
                bad_mask |= m == 0 || m == 0xff;
                running_u32s += m.count_ones() as usize;
            }
            total += present.count_ones() as usize;
            dense_total += (present & !full & !sparse).count_ones() as usize;
            sparse_total = end;
            last = present;
        }
        if bad_mask || last == 0 || total != pages || sparse_total != sparse_total_est {
            return false;
        }
        let Some(sparse_bytes) = running_u32s.checked_mul(4) else {
            return false;
        };
        let Some(dense_bytes) = dense_total.checked_mul(32) else {
            return false;
        };
        let Some(expected_payload) = sparse_bytes.checked_add(dense_bytes) else {
            return false;
        };
        if payload.len() != expected_payload {
            return false;
        }
        let (sparse_words, dense_bits) = payload.split_at(sparse_bytes);
        let has_zero_u32 =
            |w: u64| (w.wrapping_sub(0x0000_0001_0000_0001) & !w & 0x8000_0000_8000_0000) != 0;
        let mut bad_word = false;
        let mut sw = sparse_words.chunks_exact(8);
        for chunk in &mut sw {
            bad_word |= has_zero_u32(u64_at(chunk));
        }
        if let Some(rem) = sw.remainder().get(..4) {
            bad_word |= u32_at_le(rem) == 0;
        }
        if bad_word {
            return false;
        }
        let mut bad_dense = false;
        for page in dense_bits.chunks_exact(32) {
            let a = u64_at(&page[..8]);
            let b = u64_at(&page[8..16]);
            let c = u64_at(&page[16..24]);
            let d = u64_at(&page[24..]);
            bad_dense |= (a & b & c & d == u64::MAX)
                | has_zero_u32(a)
                | has_zero_u32(b)
                | has_zero_u32(c)
                | has_zero_u32(d);
        }
        !bad_dense
    }
}

/// Sparse coverage bitset (8.7 KiB index + touched pages), separated from
/// `Builder`'s scratch buffers so coverage building borrows disjoint fields.
struct CoverageBuilder {
    index: Box<[u16; PAGES]>,
    pages: Vec<(u16, [u64; 4])>,
    /// Cached per-page 32-cp sub-block masks during [`Self::finish`].
    masks: Vec<u8>,
    /// Reusable per-word header scratch (only `..words` cleared per face).
    present: [u64; WORDS],
    full: [u64; WORDS],
    sparse: [u64; WORDS],
    sparse_u32_per_word: [u16; WORDS],
}

impl Default for CoverageBuilder {
    fn default() -> CoverageBuilder {
        CoverageBuilder {
            index: vec![u16::MAX; PAGES]
                .into_boxed_slice()
                .try_into()
                .expect("PAGES"),
            pages: Vec::with_capacity(64),
            masks: Vec::with_capacity(64),
            present: [0u64; WORDS],
            full: [0u64; WORDS],
            sparse: [0u64; WORDS],
            sparse_u32_per_word: [0u16; WORDS],
        }
    }
}

impl CoverageBuilder {
    #[inline]
    fn page_mut(&mut self, page: usize) -> &mut [u64; 4] {
        let idx = self.index[page];
        if idx == u16::MAX {
            let n = self.pages.len() as u16;
            self.index[page] = n;
            self.pages.push((page as u16, [0; 4]));
            &mut self.pages[n as usize].1
        } else {
            &mut self.pages[idx as usize].1
        }
    }

    /// Sets bits `[low, high]` (inclusive, both in `0..256`) within `bits`.
    /// O(1).
    #[inline]
    fn set_in_page(bits: &mut [u64; 4], low: u32, high: u32) {
        let w0 = (low >> 6) as usize;
        let w1 = (high >> 6) as usize;
        let lo_bit = low & 63;
        let hi_bit = high & 63;
        if w0 == w1 {
            let count = hi_bit - lo_bit + 1;
            let mask = if count == 64 {
                u64::MAX
            } else {
                ((1u64 << count) - 1) << lo_bit
            };
            bits[w0] |= mask;
        } else {
            bits[w0] |= u64::MAX << lo_bit;
            for b in &mut bits[w0 + 1..w1] {
                *b = u64::MAX;
            }
            bits[w1] |= u64::MAX >> (63 - hi_bit);
        }
    }

    /// Marks every code point in `[first, last]` (clamped to `0x10_ffff`).
    /// O((last - first) / 256 + 1) amortised.
    #[inline]
    fn add(&mut self, first: u32, last: u32) {
        let last = last.min(0x10_ffff);
        if first > last {
            return;
        }
        if first == last {
            let bits = self.page_mut((first >> 8) as usize);
            bits[((first & 0xff) >> 6) as usize] |= 1u64 << (first & 63);
            return;
        }
        let first_page = first >> 8;
        let last_page = last >> 8;
        if first_page == last_page {
            let bits = self.page_mut(first_page as usize);
            Self::set_in_page(bits, first & 0xff, last & 0xff);
            return;
        }
        let bits = self.page_mut(first_page as usize);
        Self::set_in_page(bits, first & 0xff, 255);
        for page in first_page + 1..last_page {
            *self.page_mut(page as usize) = [u64::MAX; 4];
        }
        let bits = self.page_mut(last_page as usize);
        Self::set_in_page(bits, 0, last & 0xff);
    }

    /// Returns the 8-bit non-zero `u32` sub-block mask for a 256-bit page. O(1).
    #[inline]
    fn sub_mask(bits: [u64; 4]) -> u8 {
        let mut mask = 0u8;
        for (i, w) in bits.into_iter().enumerate() {
            if w as u32 != 0 {
                mask |= 1u8 << (2 * i);
            }
            if (w >> 32) as u32 != 0 {
                mask |= 1u8 << (2 * i + 1);
            }
        }
        mask
    }

    /// Encodes the accumulated pages into `data` with two-tier 32-cp sub-block
    /// compression and clears the builder. O(p log p) for p touched pages.
    fn finish(&mut self, data: &mut Vec<u8>) -> Span {
        let start = data.len();
        if !self.pages.is_empty() {
            self.pages.sort_unstable_by_key(|&(page, _)| page);
            let last = self.pages.last().expect("non-empty").0;
            let words = usize::from(last) / 64 + 1;
            self.present[..words].fill(0);
            self.full[..words].fill(0);
            self.sparse[..words].fill(0);
            self.sparse_u32_per_word[..words].fill(0);
            let mut sparse_total = 0usize;
            let mut sparse_u32_total = 0usize;
            let mut dense_total = 0usize;
            self.masks.clear();
            self.masks.reserve(self.pages.len());
            for &(page, bits) in &self.pages {
                let (word, bit) = (usize::from(page) / 64, page % 64);
                self.present[word] |= 1 << bit;
                if bits == [u64::MAX; 4] {
                    self.full[word] |= 1 << bit;
                    self.masks.push(0);
                } else {
                    let mask = Self::sub_mask(bits);
                    self.masks.push(mask);
                    if mask == 0xff {
                        dense_total += 1;
                    } else {
                        self.sparse[word] |= 1 << bit;
                        sparse_total += 1;
                        let count = mask.count_ones() as u16;
                        self.sparse_u32_per_word[word] += count;
                        sparse_u32_total += usize::from(count);
                    }
                }
            }
            data.reserve(3 + 30 * words + sparse_total + 4 * sparse_u32_total + 32 * dense_total);
            data.push(words as u8);
            data.extend_from_slice(&(self.pages.len() as u16).to_le_bytes());
            for word in self.present[..words]
                .iter()
                .chain(&self.full[..words])
                .chain(&self.sparse[..words])
            {
                data.extend_from_slice(&word.to_le_bytes());
            }
            let mut dr = 0u16;
            for w in 0..words {
                data.extend_from_slice(&dr.to_le_bytes());
                dr += (self.present[w] & !self.full[w] & !self.sparse[w]).count_ones() as u16;
            }
            let mut sr = 0u16;
            for &word in &self.sparse[..words] {
                data.extend_from_slice(&sr.to_le_bytes());
                sr += word.count_ones() as u16;
            }
            let mut su = 0u16;
            for &count in &self.sparse_u32_per_word[..words] {
                data.extend_from_slice(&su.to_le_bytes());
                su += count;
            }
            // Write sparse masks (`0` marks full, `0xff` marks dense).
            for &mask in &self.masks {
                if mask != 0 && mask != 0xff {
                    data.push(mask);
                }
            }
            // Write sparse non-zero u32 sub-block words.
            for (&(_, bits), &mask) in self.pages.iter().zip(&self.masks) {
                if mask != 0 && mask != 0xff {
                    for w in bits {
                        let lo = w as u32;
                        let hi = (w >> 32) as u32;
                        if lo != 0 {
                            data.extend_from_slice(&lo.to_le_bytes());
                        }
                        if hi != 0 {
                            data.extend_from_slice(&hi.to_le_bytes());
                        }
                    }
                }
            }
            // Write dense partial pages (all 8 sub-blocks non-zero, not full) and clear index.
            for (&(page, bits), &mask) in self.pages.iter().zip(&self.masks) {
                self.index[usize::from(page)] = u16::MAX;
                if mask == 0xff {
                    for w in bits {
                        data.extend_from_slice(&w.to_le_bytes());
                    }
                }
            }
            self.pages.clear();
        }
        Span {
            start: start as u32,
            len: (data.len() - start) as u32,
        }
    }
}

/// A sparse coverage bitset and reusable file-reading scratch buffers shared
/// across faces of a walk, whose coverage [`CoverageBuilder::finish`] writes out as a
/// [`Coverage`] block.
pub(crate) struct Builder {
    cov: CoverageBuilder,
    /// Reusable 512 B initial `pread` buffer (avoids per-file stack zeroing).
    head: Vec<u8>,
    /// Reusable coalesced read window for sfnt/TTC metadata tables.
    window: Vec<u8>,
    /// Reusable table read buffers (avoid per-table heap allocations).
    name_buf: Vec<u8>,
    cmap_buf: Vec<u8>,
    fvar_buf: Vec<u8>,
    scratch: Vec<u8>,
    /// Reusable decoded name string scratch.
    name_str: String,
    /// Reusable per-face list entry scratch buffers (kept disjoint so the four
    /// per-face data runs are written contiguously into `Records::data`).
    family_buf: Vec<u8>,
    inst_buf: Vec<u8>,
    scripts_buf: Vec<u8>,
    tags_buf: Vec<Tag>,
    /// Reusable single-pass `fvar` instance name lookup scratch.
    inst_ids: Vec<u16>,
    inst_best: Vec<Option<BestName>>,
    inst_sizes: Vec<u64>,
}

impl Default for Builder {
    fn default() -> Builder {
        Builder {
            cov: CoverageBuilder::default(),
            head: vec![0u8; HEAD_SIZE],
            window: Vec::new(),
            name_buf: Vec::new(),
            cmap_buf: Vec::new(),
            fvar_buf: Vec::new(),
            scratch: Vec::new(),
            name_str: String::new(),
            family_buf: Vec::new(),
            inst_buf: Vec::new(),
            scripts_buf: Vec::new(),
            tags_buf: Vec::new(),
            inst_ids: Vec::new(),
            inst_best: Vec::new(),
            inst_sizes: Vec::new(),
        }
    }
}

/// Initial `pread` size per font file: 512 B covers the sfnt header and typical
/// table directory without reading unneeded bytes on large fonts.
const HEAD_SIZE: usize = 512;
/// Maximum number of coalesced read windows per face.
const MAX_WINDOWS: usize = 4;
/// Coalescing gap and chunk ceiling for metadata table prefetching.
const COALESCE_GAP: u64 = 4 << 10;
const COALESCE_MAX: u64 = 64 << 10;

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

#[cfg(test)]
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

/// Reads `buf.len()` bytes at `offset` from `file` via positioned `pread`,
/// avoiding `lseek` syscalls. O(length).
fn read_at_exact(file: &File, mut offset: u64, mut buf: &mut [u8]) -> io::Result<()> {
    while !buf.is_empty() {
        match file.read_at(buf, offset) {
            Ok(0) => return Err(io::Error::from(io::ErrorKind::UnexpectedEof)),
            Ok(n) => {
                offset += n as u64;
                buf = &mut buf[n..];
            }
            Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
            Err(err) => return Err(err),
        }
    }
    Ok(())
}

/// A font file read in place, within a budget of bytes.
struct Source {
    file: File,
    length: u64,
    /// The bytes still to be read, `None` once a read has asked for more.
    budget: Option<u64>,
    /// Length of valid initial bytes inside `Builder::head` (up to `HEAD_SIZE`).
    head_len: usize,
    /// Cached coalesced read windows inside `Builder::window`: `(file_start, buf_start, len)`.
    windows: [(u64, usize, usize); MAX_WINDOWS],
    window_count: usize,
}

impl Source {
    /// Takes `length` bytes from the budget, an error past it, as every read
    /// after that is. O(1).
    #[inline]
    fn spend(&mut self, length: u64) -> io::Result<()> {
        let budget = self.budget.and_then(|left| left.checked_sub(length));
        self.budget = budget;
        let spent = || io::Error::other("the file's read budget is spent");
        budget.map(drop).ok_or_else(spent)
    }

    /// Whether `[offset, offset + len)` is already cached in `head` or a
    /// prefetched window. O(window_count).
    #[inline]
    fn is_cached(&self, offset: u64, len: u64) -> bool {
        let Some(end) = offset.checked_add(len) else {
            return false;
        };
        if end <= self.head_len as u64 {
            return true;
        }
        self.windows[..self.window_count]
            .iter()
            .any(|&(w_start, _, w_len)| offset >= w_start && end <= w_start + w_len as u64)
    }

    /// Reads `length` bytes at `offset` into `out`, using cached head/window
    /// bytes when covered, else a single `pread`. O(length).
    fn read_into(
        &mut self,
        offset: u64,
        out: &mut [u8],
        head: &[u8],
        window: &[u8],
    ) -> io::Result<bool> {
        let length = out.len();
        let Some(end) = offset.checked_add(length as u64) else {
            return Ok(false);
        };
        if end > self.length {
            return Ok(false);
        }
        self.spend(length as u64)?;
        if end <= self.head_len as u64 {
            out.copy_from_slice(&head[offset as usize..end as usize]);
            return Ok(true);
        }
        for &(w_start, b_start, w_len) in &self.windows[..self.window_count] {
            if offset >= w_start && end <= w_start + w_len as u64 {
                let rel = (offset - w_start) as usize;
                out.copy_from_slice(&window[b_start + rel..b_start + rel + length]);
                return Ok(true);
            }
        }
        read_at_exact(&self.file, offset, out)?;
        Ok(true)
    }

    /// Returns a slice of `length` bytes at `offset` (from `head`, `window`, or
    /// freshly read into `scratch`). O(length).
    fn read_slice<'b>(
        &mut self,
        offset: u64,
        length: usize,
        head: &'b [u8],
        window: &'b [u8],
        scratch: &'b mut Vec<u8>,
    ) -> io::Result<Option<&'b [u8]>> {
        let Some(end) = offset.checked_add(length as u64) else {
            return Ok(None);
        };
        if end > self.length {
            return Ok(None);
        }
        self.spend(length as u64)?;
        if end <= self.head_len as u64 {
            return Ok(Some(&head[offset as usize..end as usize]));
        }
        for &(w_start, b_start, w_len) in &self.windows[..self.window_count] {
            if offset >= w_start && end <= w_start + w_len as u64 {
                let rel = (offset - w_start) as usize;
                return Ok(Some(&window[b_start + rel..b_start + rel + length]));
            }
        }
        scratch.resize(length, 0);
        read_at_exact(&self.file, offset, scratch)?;
        Ok(Some(scratch.as_slice()))
    }

    /// Checks that `[offset, offset + length)` lies within the file and fits
    /// the remaining read budget (marking it spent if not) without taking from
    /// the budget yet. O(1).
    #[inline]
    fn check_bounds(&mut self, offset: u64, length: u64) -> io::Result<bool> {
        let Some(end) = offset.checked_add(length) else {
            return Ok(false);
        };
        if end > self.length {
            return Ok(false);
        }
        if self.budget.is_none_or(|left| left < length) {
            self.budget = None;
            return Err(io::Error::other("the file's read budget is spent"));
        }
        Ok(true)
    }

    /// Reads `length` bytes at `offset` into an owned `Vec<u8>`. O(length).
    fn read_vec(
        &mut self,
        offset: u64,
        length: usize,
        head: &[u8],
        window: &[u8],
    ) -> io::Result<Option<Vec<u8>>> {
        if !self.check_bounds(offset, length as u64)? {
            return Ok(None);
        }
        let mut out = vec![0u8; length];
        match self.read_into(offset, &mut out, head, window)? {
            true => Ok(Some(out)),
            false => Ok(None),
        }
    }

    /// Prefetches up to [`MAX_WINDOWS`] coalesced byte windows covering `spans`
    /// (ignoring spans already in `head` or past [`COALESCE_MAX`]) into
    /// `window_buf` so table reads hit memory with minimal syscalls.
    /// O(s^2 + bytes read) (s <= 11).
    fn prefetch(&mut self, spans: &mut [(u64, u32)], count: usize, window_buf: &mut Vec<u8>) {
        // Keep existing windows when every requested span is already covered
        // (common for TTC faces sharing `cmap`/`name`).
        if self.window_count > 0
            && spans[..count].iter().all(|&(start, len)| {
                len == 0 || u64::from(len) > COALESCE_MAX || self.is_cached(start, u64::from(len))
            })
        {
            return;
        }
        self.window_count = 0;
        window_buf.clear();
        let spans = &mut spans[..count];
        // Insertion sort on <= 11 entries.
        for i in 1..spans.len() {
            let mut j = i;
            while j > 0 && spans[j - 1].0 > spans[j].0 {
                spans.swap(j - 1, j);
                j -= 1;
            }
        }
        // Merge nearby spans (gap <= COALESCE_GAP, chunk <= COALESCE_MAX).
        let mut merged = [(0u64, 0u64); MAX_WINDOWS];
        let mut mcount = 0usize;
        for &(start, len) in spans.iter() {
            let end = start + u64::from(len);
            if len == 0
                || end <= self.head_len as u64
                || end > self.length
                || u64::from(len) > COALESCE_MAX
            {
                continue;
            }
            if mcount > 0 {
                let last = &mut merged[mcount - 1];
                if start <= last.1 + COALESCE_GAP && end.max(last.1) - last.0 <= COALESCE_MAX {
                    last.1 = last.1.max(end);
                    continue;
                }
            }
            if mcount < merged.len() {
                merged[mcount] = (start, end);
                mcount += 1;
            }
        }
        let total: usize = merged[..mcount]
            .iter()
            .map(|&(s, e)| (e - s) as usize)
            .sum();
        if total == 0 {
            return;
        }
        window_buf.resize(total, 0);
        let mut pos = 0usize;
        for &(start, end) in &merged[..mcount] {
            let len = (end - start) as usize;
            if read_at_exact(&self.file, start, &mut window_buf[pos..pos + len]).is_ok() {
                self.windows[self.window_count] = (start, pos, len);
                self.window_count += 1;
                pos += len;
            }
        }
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

/// Indices into [`KnownTables`] for the 22 OpenType tags discovery inspects.
const T_HHEA: usize = 0;
const T_HMTX: usize = 1;
const T_HEAD: usize = 2;
const T_MAXP: usize = 3;
const T_LOCA: usize = 4;
const T_GLYF: usize = 5;
const T_NAME: usize = 6;
const T_OS2: usize = 7;
const T_POST: usize = 8;
const T_FVAR: usize = 9;
const T_CMAP: usize = 10;
const T_FPGM: usize = 11;
const T_GSUB: usize = 12;
const T_GPOS: usize = 13;
const T_COLR: usize = 14;
const T_SVG: usize = 15;
const T_CBDT: usize = 16;
const T_CBLC: usize = 17;
const T_SBIX: usize = 18;
const T_MORX: usize = 19;
const T_CFF: usize = 20;
const T_CFF2: usize = 21;
const KNOWN_COUNT: usize = 22;

#[inline]
fn known_slot(tag: [u8; 4]) -> Option<usize> {
    Some(match &tag {
        b"hhea" => T_HHEA,
        b"hmtx" => T_HMTX,
        b"head" => T_HEAD,
        b"maxp" => T_MAXP,
        b"loca" => T_LOCA,
        b"glyf" => T_GLYF,
        b"name" => T_NAME,
        b"OS/2" => T_OS2,
        b"post" => T_POST,
        b"fvar" => T_FVAR,
        b"cmap" => T_CMAP,
        b"fpgm" => T_FPGM,
        b"GSUB" => T_GSUB,
        b"GPOS" => T_GPOS,
        b"COLR" => T_COLR,
        b"SVG " => T_SVG,
        b"CBDT" => T_CBDT,
        b"CBLC" => T_CBLC,
        b"sbix" => T_SBIX,
        b"morx" => T_MORX,
        b"CFF " => T_CFF,
        b"CFF2" => T_CFF2,
        _ => return None,
    })
}

/// Fixed-slot table directory for an sfnt face, built in one pass with zero
/// heap allocations or sorting. Offsets and lengths fit in `u32` (`MAX_FILE`
/// is 256 MiB); `present` bitmask marks valid entries.
#[derive(Clone, Copy, Default)]
struct KnownTables {
    present: u32,
    slots: [(u32, u32); KNOWN_COUNT],
}

impl KnownTables {
    #[inline]
    fn get(&self, slot: usize) -> Option<(u64, u32)> {
        ((self.present >> slot) & 1 != 0).then(|| {
            let (off, len) = self.slots[slot];
            (u64::from(off), len)
        })
    }

    #[inline]
    fn set(&mut self, slot: usize, offset: u32, length: u32) {
        self.present |= 1u32 << slot;
        self.slots[slot] = (offset, length);
    }
}

type CmapKey = (u64, u32, u16, u16);
type ScriptsKey = (Option<(u64, u32)>, Option<(u64, u32)>);

/// Cached shared-table results across faces of one TrueType/OpenType collection
/// (such as Noto CJK TTCs), avoiding re-parsing identical `cmap` or script
/// tables while still accounting for the file's read budget.
#[derive(Default)]
struct TtcCache {
    cmaps: Vec<(CmapKey, Span, bool)>,
    scripts: Vec<(ScriptsKey, Span, u64)>,
}

/// The records of the font file at `path`, of `size` bytes and modified at
/// `mtime`, its coverage built in `builder`, their parts written to
/// `records`, whose data holds the path at `path_at`; the records read
/// them once shared with `records`.
/// O(f × (t + r) + B + s + n) for f faces of t tables and r name records,
/// B bytes read, bounded by the read budget, or decoded, once for all faces,
/// and the `cmap` walks' s segments and n code points, bounded by B.
#[cfg(any(
    test,
    not(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))
))]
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
    let (file, _) = super::store::open_regular(path)?;
    read_opened(file, size, mtime, records, path_at, builder)
}

/// Records the faces of an already-opened regular `file` whose `size` and `mtime`
/// came from its own `fstat`, avoiding a second `openat` and `fstat`.
/// O(f × (t + r) + B + s + n) for f faces of t tables and r name records,
/// B bytes read (bounded by the read budget), and the `cmap` walks' s segments
/// and n code points.
pub(crate) fn read_opened(
    file: File,
    size: u64,
    mtime: i64,
    records: &mut Records,
    path_at: Span,
    builder: &mut Builder,
) -> Result<FileFaces, FileError> {
    if size > MAX_FILE {
        return Err(FileError::TooLarge);
    }
    let head_len = size.min(HEAD_SIZE as u64) as usize;
    if head_len < 12 {
        return Err(FileError::NotFont);
    }
    if builder.head.len() < head_len {
        builder.head.resize(HEAD_SIZE, 0);
    }
    read_at_exact(&file, 0, &mut builder.head[..head_len])?;
    let mut source = Source {
        file,
        length: size,
        budget: Some(4 * size + (16 << 20)),
        head_len,
        windows: [(0, 0, 0); MAX_WINDOWS],
        window_count: 0,
    };
    source.spend(12)?;
    let format = container::format(&builder.head[..12]).map_err(|_| FileError::NotFont)?;
    let mut out = FileFaces::default();
    let file_info = (path_at, size, mtime);
    let mut ttc = TtcCache::default();
    let mut record = |source: &mut Source,
                      index: u32,
                      list: Result<Option<List>, FileError>,
                      out: &mut FileFaces,
                      builder: &mut Builder,
                      ttc: Option<&mut TtcCache>| {
        let read = list.and_then(|list| match list {
            Some(list) => face(
                &mut Tables { source, list },
                file_info,
                index,
                records,
                builder,
                ttc,
            ),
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
            let list = directory(&mut source, 0, builder, true);
            record(&mut source, 0, list, &mut out, builder, None)?;
        }
        Format::Collection => {
            let declared = u32_at(&builder.head[..12], 8).unwrap_or(0);
            let count = declared.min(MAX_FACES);
            out.failed += (declared - count) as usize;
            let Some(offsets) = source.read_vec(12, 4 * count as usize, &builder.head, &[])? else {
                return Ok(FileFaces {
                    faces: Vec::new(),
                    failed: 1,
                });
            };
            for index in 0..count {
                let offset = u32_at(&offsets, 4 * index as usize).expect("read with the count");
                let list = directory(&mut source, u64::from(offset), builder, false);
                record(&mut source, index, list, &mut out, builder, Some(&mut ttc))?;
            }
        }
        // A part of another file, without a name or a character map.
        Format::Cff => return Err(FileError::NotFont),
        Format::Woff | Format::Woff2 => {
            let data = source
                .read_vec(0, size as usize, &builder.head, &[])?
                .ok_or(FileError::NotFont)?;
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
            for (index, decoded) in (0..count).zip(faces) {
                let decoded = decoded.ok().filter(|face| known_version(face.flavor));
                let list = decoded.map(|face| List::Decoded(face.tables));
                record(&mut source, index, Ok(list), &mut out, builder, None)?;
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

/// A face's tables: fixed known slots for an sfnt file, or decoded WOFF/WOFF2
/// tables sorted by tag.
enum List<'s> {
    File(KnownTables),
    Decoded(Vec<container::Table<'s>>),
}

/// The tables of a face, read within the budget of its file.
struct Tables<'s> {
    source: &'s mut Source,
    list: List<'s>,
}

impl Tables<'_> {
    fn find_decoded(&self, tag: &[u8; 4]) -> Option<usize> {
        let tag = Tag::new(tag);
        match &self.list {
            List::Decoded(tables) => tables.binary_search_by_key(&tag, |t| t.tag).ok(),
            List::File(_) => None,
        }
    }

    /// Whether table `(slot, tag)` is present. O(1) for sfnt, O(t) for decoded
    /// tables.
    #[inline]
    fn has(&self, slot: usize, tag: &[u8; 4]) -> bool {
        match &self.list {
            List::File(known) => (known.present >> slot) & 1 != 0,
            List::Decoded(_) => self.find_decoded(tag).is_some(),
        }
    }

    /// Returns `(offset, length)` for sfnt table `slot`, or `None` when absent
    /// or decoded. O(1).
    #[inline]
    fn slot_info(&self, slot: usize) -> Option<(u64, u32)> {
        match &self.list {
            List::File(known) => known.get(slot),
            List::Decoded(_) => None,
        }
    }

    /// Returns the length of table `(slot, tag)` if present. O(1) for sfnt,
    /// O(t) for decoded tables.
    #[inline]
    fn length(&self, slot: usize, tag: &[u8; 4]) -> Option<u32> {
        match &self.list {
            List::File(known) => known.get(slot).map(|(_, len)| len),
            List::Decoded(tables) => Some(tables[self.find_decoded(tag)?].length),
        }
    }

    /// Reads up to `buf.len()` bytes starting at `start` of table `(slot, tag)`,
    /// returning the exact slice read, or `None` if absent or past its end.
    /// O(length).
    #[allow(clippy::too_many_arguments)]
    fn read_fixed<'a>(
        &mut self,
        slot: usize,
        tag: &[u8; 4],
        start: u64,
        len: usize,
        buf: &'a mut [u8],
        head: &[u8],
        window: &[u8],
    ) -> io::Result<Option<&'a [u8]>> {
        match &self.list {
            List::File(known) => {
                let Some((offset, table_len)) = known.get(slot) else {
                    return Ok(None);
                };
                if start + len as u64 > u64::from(table_len) {
                    return Ok(None);
                }
                match self
                    .source
                    .read_into(offset + start, &mut buf[..len], head, window)?
                {
                    true => Ok(Some(&buf[..len])),
                    false => Ok(None),
                }
            }
            List::Decoded(tables) => {
                debug_assert!(READ.contains(&Tag::new(tag)), "a table decoded");
                let Some(at) = self.find_decoded(tag) else {
                    return Ok(None);
                };
                let data = tables[at].data.as_deref().unwrap_or_default();
                let start = usize::try_from(start).ok();
                let Some(part) = start.and_then(|s| data.get(s..)?.get(..len)) else {
                    return Ok(None);
                };
                self.source.spend(len as u64)?;
                buf[..len].copy_from_slice(part);
                Ok(Some(&buf[..len]))
            }
        }
    }

    /// Reads the entire table `(slot, tag)` into `dst`, returning whether it
    /// was present and readable. O(length).
    fn read_table_into(
        &mut self,
        slot: usize,
        tag: &[u8; 4],
        head: &[u8],
        window: &[u8],
        dst: &mut Vec<u8>,
    ) -> io::Result<bool> {
        dst.clear();
        match &self.list {
            List::File(known) => {
                let Some((offset, length)) = known.get(slot) else {
                    return Ok(false);
                };
                if !self.source.check_bounds(offset, u64::from(length))? {
                    return Ok(false);
                }
                dst.resize(length as usize, 0);
                self.source.read_into(offset, dst, head, window)
            }
            List::Decoded(tables) => {
                debug_assert!(READ.contains(&Tag::new(tag)), "a table decoded");
                let Some(at) = self.find_decoded(tag) else {
                    return Ok(false);
                };
                let length = tables[at].length as usize;
                let data = tables[at].data.as_deref().unwrap_or_default();
                let Some(part) = data.get(..length) else {
                    return Ok(false);
                };
                self.source.spend(length as u64)?;
                dst.extend_from_slice(part);
                Ok(true)
            }
        }
    }

    /// Reads the entire table `(slot, tag)` into `scratch` or returns a slice
    /// directly from `head`, `window`, or decoded bytes. O(length).
    fn table_slice<'b>(
        &'b mut self,
        slot: usize,
        tag: &[u8; 4],
        head: &'b [u8],
        window: &'b [u8],
        scratch: &'b mut Vec<u8>,
    ) -> io::Result<Option<&'b [u8]>> {
        match &self.list {
            List::File(known) => {
                let Some((offset, length)) = known.get(slot) else {
                    return Ok(None);
                };
                self.source
                    .read_slice(offset, length as usize, head, window, scratch)
            }
            List::Decoded(tables) => {
                debug_assert!(READ.contains(&Tag::new(tag)), "a table decoded");
                let Some(at) = self.find_decoded(tag) else {
                    return Ok(None);
                };
                let length = tables[at].length as usize;
                let data = tables[at].data.as_deref().unwrap_or_default();
                let Some(part) = data.get(..length) else {
                    return Ok(None);
                };
                self.source.spend(length as u64)?;
                Ok(Some(part))
            }
        }
    }

    /// Reads `length` bytes from `start` of table `(slot, tag)` into an owned
    /// `Vec<u8>`. O(length).
    fn part_vec(
        &mut self,
        slot: usize,
        tag: &[u8; 4],
        start: u64,
        length: usize,
        head: &[u8],
        window: &[u8],
    ) -> io::Result<Option<Vec<u8>>> {
        match &self.list {
            List::File(known) => {
                let Some((offset, table_len)) = known.get(slot) else {
                    return Ok(None);
                };
                if start + length as u64 > u64::from(table_len) {
                    return Ok(None);
                }
                self.source.read_vec(offset + start, length, head, window)
            }
            List::Decoded(tables) => {
                debug_assert!(READ.contains(&Tag::new(tag)), "a table decoded");
                let Some(at) = self.find_decoded(tag) else {
                    return Ok(None);
                };
                let data = tables[at].data.as_deref().unwrap_or_default();
                let start = usize::try_from(start).ok();
                let Some(part) = start.and_then(|s| data.get(s..)?.get(..length)) else {
                    return Ok(None);
                };
                self.source.spend(length as u64)?;
                Ok(Some(part.to_vec()))
            }
        }
    }
}

/// The known tables of the face whose directory is at `offset` of `source`;
/// `None` when it is not an sfnt's or does not fit the file. Coalesces nearby
/// metadata table reads into `builder.window` for both single sfnts and TTCs.
/// O(t) for t tables.
fn directory(
    source: &mut Source,
    offset: u64,
    builder: &mut Builder,
    prefetch: bool,
) -> Result<Option<List<'static>>, FileError> {
    let mut header = [0u8; 12];
    if !source.read_into(offset, &mut header, &builder.head, &[])? {
        return Ok(None);
    }
    if !known_version(u32_at(&header, 0).expect("12 bytes")) {
        return Ok(None);
    }
    let count = usize::from(u16_at(&header, 4).expect("12 bytes"));
    let dir_bytes = 16 * count;
    let dir_end = offset.checked_add(12 + dir_bytes as u64);
    let mut known = KnownTables::default();
    let cap = count.min(MAX_TABLES.into());
    if dir_end.is_some_and(|end| end <= source.head_len as u64) {
        source.spend(dir_bytes as u64)?;
        let dir = &builder.head[(offset + 12) as usize..(offset + 12) as usize + dir_bytes];
        for entry in dir.chunks_exact(16).take(cap) {
            let tag: [u8; 4] = entry[..4].try_into().expect("16 bytes");
            if let Some(slot) = known_slot(tag)
                && known.get(slot).is_none()
            {
                let at = u32_at(entry, 8).expect("16 bytes");
                let length = u32_at(entry, 12).expect("16 bytes");
                if u64::from(at) + u64::from(length) <= source.length {
                    known.set(slot, at, length);
                }
            }
        }
    } else {
        let Some(dir) = source.read_slice(
            offset + 12,
            dir_bytes,
            &builder.head,
            &[],
            &mut builder.scratch,
        )?
        else {
            return Ok(None);
        };
        for entry in dir.chunks_exact(16).take(cap) {
            let tag: [u8; 4] = entry[..4].try_into().expect("16 bytes");
            if let Some(slot) = known_slot(tag)
                && known.get(slot).is_none()
            {
                let at = u32_at(entry, 8).expect("16 bytes");
                let length = u32_at(entry, 12).expect("16 bytes");
                if u64::from(at) + u64::from(length) <= source.length {
                    known.set(slot, at, length);
                }
            }
        }
    }
    if prefetch {
        let mut spans = [(0u64, 0u32); 11];
        let mut sc = 0usize;
        let wanted = [
            (T_HHEA, 36u32),
            (T_HEAD, 54),
            (T_MAXP, 6),
            (T_OS2, 96),
            (T_POST, 16),
            (T_COLR, 2),
            (T_GSUB, 128),
            (T_GPOS, 128),
            (T_NAME, u32::MAX),
            (T_CMAP, u32::MAX),
            (T_FVAR, u32::MAX),
        ];
        for (slot, cap) in wanted {
            if let Some((at, len)) = known.get(slot) {
                spans[sc] = (at, len.min(cap));
                sc += 1;
            }
        }
        source.prefetch(&mut spans, sc, &mut builder.window);
    } else {
        source.window_count = 0;
    }
    Ok(Some(List::File(known)))
}

/// Preference rank of a `name` record, matching [`name::name`]. O(1).
#[inline]
fn name_rank(platform: u16, encoding: u16, language: u16) -> Option<u8> {
    match (platform, encoding, language) {
        (3, 1 | 10, 0x409) => Some(0),
        (3, 1 | 10, _) => Some(1),
        (0, _, _) => Some(2),
        (1, 0, 0) => Some(3),
        _ => None,
    }
}

/// Whether a `name` record is readable, matching [`name::Names`]. O(1).
#[inline]
fn name_readable(platform: u16, encoding: u16) -> bool {
    matches!((platform, encoding), (3, 1 | 10) | (0, _) | (1, 0))
}

/// Decodes a `name` record's bytes into `out` (clearing `out` first), matching
/// `tables::name::decode`. O(bytes).
fn decode_name_into(platform: u16, language: u16, bytes: &[u8], out: &mut String) {
    out.clear();
    match (platform, language) {
        (1, name::TURKISH) => {
            out.reserve(bytes.len());
            for &byte in bytes {
                out.push(name::from_mac_turkish(byte).unwrap_or(char::REPLACEMENT_CHARACTER));
            }
        }
        (1, _) => {
            out.reserve(bytes.len());
            for &byte in bytes {
                out.push(name::from_mac_roman(byte));
            }
        }
        _ => {
            // Fast path for ASCII UTF-16BE (99% of font family/subfamily names).
            let pairs = bytes.chunks_exact(2);
            out.reserve(pairs.len());
            let mut ascii = true;
            for pair in pairs.clone() {
                if pair[0] != 0 || pair[1] >= 0x80 {
                    ascii = false;
                    break;
                }
                out.push(pair[1] as char);
            }
            if !ascii {
                out.clear();
                let units = pairs.map(|pair| u16::from_be_bytes([pair[0], pair[1]]));
                for c in char::decode_utf16(units) {
                    out.push(c.unwrap_or(char::REPLACEMENT_CHARACTER));
                }
            }
        }
    }
}

/// Best matching `name` record metadata: `(rank, platform, language, start, len)`.
type BestName = (u8, u16, u16, usize, usize);

/// Single-pass `name` table extractor for the 6 fixed name IDs and the 3
/// family-name IDs, avoiding full-table `Vec<Record>` allocation and sorting.
struct FixedNames {
    /// Best record for IDs `[1, 2, 16, 17, 21, 22]`.
    best: [Option<BestName>; 6],
    /// Total budget bytes of readable records for each of the 6 fixed IDs.
    sizes: [u64; 6],
    /// Readable records `(platform, language, start, len)` for `[16, 21, 1]`.
    family: [Vec<(u16, u16, usize, usize)>; 3],
    truncated: bool,
}

impl FixedNames {
    /// Scans `table` in one pass. O(r) for r name records.
    fn parse(table: &[u8]) -> Option<FixedNames> {
        if table.len() < 6 {
            return None;
        }
        let count = usize::from(u16_at(table, 2).ok()?);
        let storage = usize::from(u16_at(table, 4).ok()?);
        let mut out = FixedNames {
            best: [None; 6],
            sizes: [0; 6],
            family: [Vec::new(), Vec::new(), Vec::new()],
            truncated: false,
        };
        let max_records = (table.len() - 6) / 12;
        let scan = count.min(max_records);
        if scan < count {
            out.truncated = true;
        }
        let mut at = 6usize;
        for _ in 0..scan {
            let platform = u16::from_be_bytes([table[at], table[at + 1]]);
            let encoding = u16::from_be_bytes([table[at + 2], table[at + 3]]);
            let language = u16::from_be_bytes([table[at + 4], table[at + 5]]);
            let id = u16::from_be_bytes([table[at + 6], table[at + 7]]);
            let length = usize::from(u16::from_be_bytes([table[at + 8], table[at + 9]]));
            let offset = usize::from(u16::from_be_bytes([table[at + 10], table[at + 11]]));
            at += 12;
            let fixed_slot = match id {
                name::FAMILY => 0,
                name::SUBFAMILY => 1,
                name::TYPOGRAPHIC_FAMILY => 2,
                name::TYPOGRAPHIC_SUBFAMILY => 3,
                name::WWS_FAMILY => 4,
                name::WWS_SUBFAMILY => 5,
                _ => continue,
            };
            if !name_readable(platform, encoding) {
                continue;
            }
            let start = storage + offset;
            out.sizes[fixed_slot] += 12 + length as u64;
            if let Some(rank) = name_rank(platform, encoding, language)
                && out.best[fixed_slot].is_none_or(|b| rank < b.0)
            {
                out.best[fixed_slot] = Some((rank, platform, language, start, length));
            }
            let fam_slot = match fixed_slot {
                2 => Some(0), // TYPOGRAPHIC_FAMILY
                4 => Some(1), // WWS_FAMILY
                0 => Some(2), // FAMILY
                _ => None,
            };
            if let Some(fs) = fam_slot
                && length <= 2 * MAX_NAME_BYTES
            {
                out.family[fs].push((platform, language, start, length));
            }
        }
        Some(out)
    }
}

/// Looks up all requested `fvar` instance name IDs in `table` in a single
/// pass over its records, accounting for each instance's readable records'
/// bytes in `source` in exact order. O(r + i * r_unique) worst case, and
/// O(r + i) for typical fonts where `ids` is small.
fn lookup_instance_names(
    table: &[u8],
    ids: &[u16],
    best: &mut Vec<Option<BestName>>,
    sizes: &mut Vec<u64>,
) -> bool {
    best.clear();
    sizes.clear();
    best.resize(ids.len(), None);
    sizes.resize(ids.len(), 0);
    if table.len() < 6 || ids.is_empty() {
        return false;
    }
    let count = usize::from(u16_at(table, 2).expect("6 bytes"));
    let storage = usize::from(u16_at(table, 4).expect("6 bytes"));
    let max_records = (table.len() - 6) / 12;
    let truncated = max_records < count;
    let scan = count.min(max_records);
    let mut min_id = u16::MAX;
    let mut max_id = 0u16;
    for &id in ids {
        min_id = min_id.min(id);
        max_id = max_id.max(id);
    }
    let mut at = 6usize;
    for _ in 0..scan {
        let rec_id = u16::from_be_bytes([table[at + 6], table[at + 7]]);
        if rec_id >= min_id && rec_id <= max_id && ids.contains(&rec_id) {
            let platform = u16::from_be_bytes([table[at], table[at + 1]]);
            let encoding = u16::from_be_bytes([table[at + 2], table[at + 3]]);
            if name_readable(platform, encoding) {
                let language = u16::from_be_bytes([table[at + 4], table[at + 5]]);
                let length = usize::from(u16::from_be_bytes([table[at + 8], table[at + 9]]));
                let offset = usize::from(u16::from_be_bytes([table[at + 10], table[at + 11]]));
                let rank = name_rank(platform, encoding, language);
                for (slot, &wanted) in ids.iter().enumerate() {
                    if wanted == rec_id {
                        sizes[slot] += 12 + length as u64;
                        if let Some(r) = rank
                            && best[slot].is_none_or(|b| r < b.0)
                        {
                            best[slot] = Some((r, platform, language, storage + offset, length));
                        }
                    }
                }
            }
        }
        at += 12;
    }
    !truncated
}

/// The record of the face of `tables`, of a `file` (its path's place in
/// `records`, size, and time), its parts written to `records`; `None`
/// when it lacks a required table, when its `head`, `hhea`, `hmtx`,
/// `maxp`, or `loca` is malformed, or when it needs its bytecode.
/// O(r × MAX_NAMES + b + s + n + g + t log t) for r name records, b bytes
/// read, s cmap segments, n code points, g sampled glyphs, and t script tags.
fn face(
    tables: &mut Tables,
    file: (Span, u64, i64),
    index: u32,
    records: &mut Records,
    builder: &mut Builder,
    mut ttc: Option<&mut TtcCache>,
) -> Result<Option<FaceRecord>, FileError> {
    let mut fixed = [0u8; 128];
    let Some(hhea_len) = tables.length(T_HHEA, b"hhea") else {
        return Ok(None);
    };
    let Some(hhea_bytes) = tables.read_fixed(
        T_HHEA,
        b"hhea",
        0,
        (hhea_len as usize).min(36),
        &mut fixed,
        &builder.head,
        &builder.window,
    )?
    else {
        return Ok(None);
    };
    let Ok(hhea) = Header::parse(hhea_bytes) else {
        return Ok(None);
    };
    let long_metrics = 4 * u64::from(hhea.metrics);
    if hhea.metrics == 0
        || tables
            .length(T_HMTX, b"hmtx")
            .is_none_or(|length| u64::from(length) < long_metrics)
    {
        return Ok(None);
    }
    let Some(head_len) = tables.length(T_HEAD, b"head") else {
        return Ok(None);
    };
    let Some(head_bytes) = tables.read_fixed(
        T_HEAD,
        b"head",
        0,
        (head_len as usize).min(54),
        &mut fixed,
        &builder.head,
        &builder.window,
    )?
    else {
        return Ok(None);
    };
    let Ok(head) = Head::parse(head_bytes) else {
        return Ok(None);
    };
    let Some(maxp_len) = tables.length(T_MAXP, b"maxp") else {
        return Ok(None);
    };
    let Some(maxp_bytes) = tables.read_fixed(
        T_MAXP,
        b"maxp",
        0,
        (maxp_len as usize).min(6),
        &mut fixed,
        &builder.head,
        &builder.window,
    )?
    else {
        return Ok(None);
    };
    let Ok(glyph_count) = metrics::glyph_count(maxp_bytes) else {
        return Ok(None);
    };
    // `glyf` outlines need a `loca` entry per glyph and one more.
    let loca_entry = if head.long_loca { 4 } else { 2 };
    let loca_short = tables
        .length(T_LOCA, b"loca")
        .is_some_and(|length| u64::from(length) < loca_entry * (u64::from(glyph_count) + 1));
    if tables.has(T_GLYF, b"glyf") && loca_short {
        return Ok(None);
    }

    let os2 = match tables.length(T_OS2, b"OS/2") {
        Some(len) => tables
            .read_fixed(
                T_OS2,
                b"OS/2",
                0,
                (len as usize).min(96),
                &mut fixed,
                &builder.head,
                &builder.window,
            )?
            .and_then(|t| Os2::parse(t).ok()),
        None => None,
    };
    let italic_angle = match tables.length(T_POST, b"post") {
        Some(len) => tables
            .read_fixed(
                T_POST,
                b"post",
                0,
                (len as usize).min(16),
                &mut fixed,
                &builder.head,
                &builder.window,
            )?
            .and_then(|t| Post::parse(t).ok())
            .map_or(0.0, |post| post.italic_angle),
        None => 0.0,
    };

    // Read `name` table once into `builder.name_buf`.
    let name_parsed = if tables.read_table_into(
        T_NAME,
        b"name",
        &builder.head,
        &builder.window,
        &mut builder.name_buf,
    )? {
        FixedNames::parse(&builder.name_buf)
    } else {
        None
    };

    let fvar = if tables.read_table_into(
        T_FVAR,
        b"fvar",
        &builder.head,
        &builder.window,
        &mut builder.fvar_buf,
    )? {
        Fvar::parse(&builder.fvar_buf).unwrap_or_default()
    } else {
        Fvar::default()
    };

    // Prepare coverage check (reusing cached TTC coverage span when the exact same cmap is shared).
    let font_page = os2.map_or(0, |os2| os2.font_page);
    let has_fpgm = tables.has(T_FPGM, b"fpgm");
    let cmap_key = tables
        .slot_info(T_CMAP)
        .map(|(off, len)| (off, len, font_page, glyph_count));
    let mut cached_cov: Option<Span> = None;
    let mut cmap_choice: Option<(cmap::Choice, bool)> = None;
    if let (Some(key), Some(cache)) = (cmap_key, ttc.as_deref())
        && let Some(&(_, span, has_yi)) = cache.cmaps.iter().find(|(k, _, _)| *k == key)
    {
        tables.source.spend(u64::from(key.1))?;
        if has_fpgm
            && has_yi
            && needs_bytecode(tables, &head, glyph_count, &builder.head, &builder.window)?
        {
            return Ok(None);
        }
        cached_cov = Some(span);
    } else if let Some(cmap_bytes) = tables.table_slice(
        T_CMAP,
        b"cmap",
        &builder.head,
        &builder.window,
        &mut builder.cmap_buf,
    )? {
        let choice = cmap::choose(cmap_bytes, font_page).unwrap_or_default();
        let has_yi = cmap::glyph(cmap_bytes, &choice, '一'.into()).is_some();
        if has_fpgm
            && has_yi
            && needs_bytecode(tables, &head, glyph_count, &builder.head, &builder.window)?
        {
            return Ok(None);
        }
        cmap_choice = Some((choice, has_yi));
    }

    // Prepare GSUB & GPOS script tags (reusing cached TTC scripts when shared).
    let scripts_key = match &tables.list {
        List::File(known) => Some((known.get(T_GSUB), known.get(T_GPOS))),
        List::Decoded(_) => None,
    };
    let mut cached_scripts: Option<Span> = None;
    let mut scripts_spent = 0u64;
    builder.scripts_buf.clear();
    if let (Some(key), Some(cache)) = (scripts_key, ttc.as_deref())
        && let Some(&(_, span, spent)) = cache.scripts.iter().find(|(k, _, _)| *k == key)
    {
        tables.source.spend(spent)?;
        cached_scripts = Some(span);
    } else {
        let budget_before = tables.source.budget;
        builder.tags_buf.clear();
        script_tags(
            tables,
            T_GSUB,
            b"GSUB",
            &builder.head,
            &builder.window,
            &mut builder.tags_buf,
        )?;
        script_tags(
            tables,
            T_GPOS,
            b"GPOS",
            &builder.head,
            &builder.window,
            &mut builder.tags_buf,
        )?;
        scripts_spent = budget_before
            .zip(tables.source.budget)
            .map_or(0, |(before, after)| before.saturating_sub(after));
        builder.tags_buf.sort_unstable();
        builder.tags_buf.dedup();
        builder.tags_buf.truncate(MAX_SCRIPTS);
        builder.scripts_buf.reserve(builder.tags_buf.len() * 4);
        for tag in &builder.tags_buf {
            builder.scripts_buf.extend_from_slice(&tag.0);
        }
    }

    let mut color = ColorFormats::default();
    if let Some(version) = tables.read_fixed(
        T_COLR,
        b"COLR",
        0,
        2,
        &mut fixed,
        &builder.head,
        &builder.window,
    )? {
        color.0 |= match u16_at(version, 0).expect("2 bytes") {
            0 => ColorFormats::COLR_V0,
            _ => ColorFormats::COLR_V1,
        };
    }
    if tables.has(T_SVG, b"SVG ") {
        color.0 |= ColorFormats::SVG;
    }
    if tables.has(T_CBDT, b"CBDT") && tables.has(T_CBLC, b"CBLC") {
        color.0 |= ColorFormats::CBDT;
    }
    if tables.has(T_SBIX, b"sbix") {
        color.0 |= ColorFormats::SBIX;
    }

    // Account for family-name reads and collect family names into `records.text`.
    let mut names_at = [Str::NONE; 6];
    let mut family_spans = [Str::NONE; MAX_NAMES];
    let mut family_count = 0usize;
    if let Some(ref parsed) = name_parsed {
        let table = &builder.name_buf;
        // Budget for [16, 21, 1] family scans, then [1, 2, 16, 17, 21, 22] single lookups.
        for slot in [2, 4, 0] {
            tables.source.spend(parsed.sizes[slot])?;
        }
        for slot in 0..6 {
            tables.source.spend(parsed.sizes[slot])?;
            if !parsed.truncated
                && let Some((_, platform, language, start, length)) = parsed.best[slot]
                && let Some(bytes) = table.get(start..start + length)
            {
                decode_name_into(platform, language, bytes, &mut builder.name_str);
                if builder.name_str.len() <= MAX_NAME_BYTES {
                    names_at[slot] = records.push_str(&builder.name_str);
                }
            }
        }
        // Collect up to MAX_NAMES distinct family names across [16, 21, 1].
        for fs in 0..3 {
            let saved_count = family_count;
            let mut per_id_count = 0usize;
            let mut per_id: [Str; MAX_NAMES] = [Str::NONE; MAX_NAMES];
            let mut over_seen: Vec<String> = Vec::new();
            for &(platform, language, start, length) in &parsed.family[fs] {
                if let Some(bytes) = table.get(start..start + length) {
                    decode_name_into(platform, language, bytes, &mut builder.name_str);
                    // Deduplicate up to MAX_NAMES distinct strings (up to
                    // 2 * MAX_NAME_BYTES each) per ID, stopping early at MAX_NAMES.
                    let over = builder.name_str.len() > MAX_NAME_BYTES;
                    let seen_in_id = if over {
                        over_seen.iter().any(|s| s == &builder.name_str)
                    } else {
                        (0..per_id_count)
                            .any(|i| records.str(per_id[i]) == Some(builder.name_str.as_str()))
                    };
                    if seen_in_id {
                        continue;
                    }
                    // Check if already stored in `names_at` or `family_spans`.
                    if !over && family_count < MAX_NAMES {
                        let dup = (0..family_count).any(|i| {
                            records.str(family_spans[i]) == Some(builder.name_str.as_str())
                        });
                        let at = if dup {
                            (0..family_count)
                                .find(|&i| {
                                    records.str(family_spans[i]) == Some(builder.name_str.as_str())
                                })
                                .map(|i| family_spans[i])
                                .unwrap_or(Str::NONE)
                        } else {
                            let same = names_at
                                .iter()
                                .find(|&&at| records.str(at) == Some(builder.name_str.as_str()));
                            let at = match same {
                                Some(&at) => at,
                                None => records.push_str(&builder.name_str),
                            };
                            family_spans[family_count] = at;
                            family_count += 1;
                            at
                        };
                        per_id[per_id_count] = at;
                    } else if over {
                        over_seen.push(builder.name_str.clone());
                    }
                    per_id_count += 1;
                    if per_id_count >= MAX_NAMES {
                        break;
                    }
                }
            }
            if parsed.truncated && per_id_count < MAX_NAMES {
                family_count = saved_count;
            }
        }
    }

    let subfamily = [names_at[3], names_at[5], names_at[1]]
        .into_iter()
        .filter_map(|at| records.str(at))
        .find(|name| !name.is_empty());
    let style = Style::new(os2.as_ref(), head.mac_style, italic_angle, subfamily, &fvar);

    builder.family_buf.clear();
    for &at in &family_spans[..family_count] {
        builder
            .family_buf
            .extend_from_slice(&at.start.to_le_bytes());
        builder.family_buf.extend_from_slice(&at.len.to_le_bytes());
    }

    builder.inst_buf.clear();
    if !fvar.axes.is_empty() {
        builder.inst_ids.clear();
        if name_parsed.is_some() {
            for instance in fvar.instances(&builder.fvar_buf).take(MAX_INSTANCES) {
                builder.inst_ids.push(instance.name);
            }
        }
        let not_truncated = name_parsed.is_some()
            && lookup_instance_names(
                &builder.name_buf,
                &builder.inst_ids,
                &mut builder.inst_best,
                &mut builder.inst_sizes,
            );
        for (idx, instance) in fvar
            .instances(&builder.fvar_buf)
            .take(MAX_INSTANCES)
            .enumerate()
        {
            let at = |tag: &[u8; 4]| {
                fvar.axes
                    .iter()
                    .position(|axis| axis.tag == Tag::new(tag))
                    .and_then(|axis| instance.coordinates.get(axis).copied())
            };
            let name_at = if name_parsed.is_some() {
                tables.source.spend(builder.inst_sizes[idx])?;
                if not_truncated
                    && let Some((_, platform, language, start, length)) = builder.inst_best[idx]
                    && let Some(bytes) = builder.name_buf.get(start..start + length)
                {
                    decode_name_into(platform, language, bytes, &mut builder.name_str);
                    if builder.name_str.len() <= MAX_NAME_BYTES {
                        records.push_str(&builder.name_str)
                    } else {
                        Str::NONE
                    }
                } else {
                    Str::NONE
                }
            } else {
                Str::NONE
            };
            builder
                .inst_buf
                .extend_from_slice(&name_at.start.to_le_bytes());
            builder
                .inst_buf
                .extend_from_slice(&name_at.len.to_le_bytes());
            for value in [
                at(b"wght").unwrap_or(style.weight.min),
                at(b"wdth").unwrap_or(style.width.min),
                at(b"ital").unwrap_or(style.italic.map_or(0.0, |i| i.min)),
                at(b"slnt").map_or(style.oblique.map_or(0.0, |o| o.min), |s| -s),
            ] {
                builder.inst_buf.extend_from_slice(&value.to_le_bytes());
            }
        }
    }

    // Write the four per-face byte runs contiguously into `records.data` in
    // canonical order: `[family_names, instances, scripts, coverage]`.
    let family_names_span = records.push_bytes(&builder.family_buf);
    let data_start = family_names_span.start;
    let inst_span = records.push_bytes(&builder.inst_buf);
    let scripts_span = if let Some(span) = cached_scripts {
        let start = records.data.len();
        records.data.extend_from_within(span.range());
        records.sync_data_len();
        Span {
            start: start as u32,
            len: span.len,
        }
    } else {
        let span = records.push_bytes(&builder.scripts_buf);
        if let (Some(key), Some(cache)) = (scripts_key, ttc.as_deref_mut()) {
            cache.scripts.push((key, span, scripts_spent));
        }
        span
    };
    let coverage_span = if let Some(span) = cached_cov {
        let start = records.data.len();
        records.data.extend_from_within(span.range());
        records.sync_data_len();
        Span {
            start: start as u32,
            len: span.len,
        }
    } else if let Some((choice, has_yi)) = cmap_choice {
        let cmap_slice: &[u8] = match &tables.list {
            List::Decoded(d) => {
                let table = &d[tables.find_decoded(b"cmap").expect("cmap")];
                let length = table.length as usize;
                let data = table.data.as_deref().unwrap_or_default();
                data.get(..length).unwrap_or_default()
            }
            List::File(known) => {
                let (off, len) = known.get(T_CMAP).expect("cmap");
                let end = off + u64::from(len);
                if end <= tables.source.head_len as u64 {
                    &builder.head[off as usize..end as usize]
                } else {
                    let mut found = None;
                    for &(w_start, b_start, w_len) in
                        &tables.source.windows[..tables.source.window_count]
                    {
                        if off >= w_start && end <= w_start + w_len as u64 {
                            let rel = (off - w_start) as usize;
                            found =
                                Some(&builder.window[b_start + rel..b_start + rel + len as usize]);
                            break;
                        }
                    }
                    found.unwrap_or(builder.cmap_buf.as_slice())
                }
            }
        };
        cmap::write_coverage(cmap_slice, &choice, glyph_count, |first, last| {
            builder.cov.add(first, last)
        });
        let span = builder.cov.finish(&mut records.data);
        records.sync_data_len();
        if let (Some(key), Some(cache)) = (cmap_key, ttc) {
            cache.cmaps.push((key, span, has_yi));
        }
        span
    } else {
        Span {
            start: records.data.len() as u32,
            len: 0,
        }
    };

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
        morx_only: tables.has(T_MORX, b"morx")
            && !tables.has(T_GSUB, b"GSUB")
            && !tables.has(T_GPOS, b"GPOS"),
        outlines: tables.has(T_GLYF, b"glyf")
            || tables.has(T_CFF, b"CFF ")
            || tables.has(T_CFF2, b"CFF2"),
        records: Arc::default(),
        parts: Parts::from_spans(
            path,
            names_at,
            family_names_span.len,
            inst_span.len,
            scripts_span.len,
            coverage_span,
            data_start,
        ),
    }))
}

/// The most glyphs of a face that [`needs_bytecode`] asks.
const ASKED: u16 = 64;

/// Whether the glyphs of the face make sense only once their bytecode has run
/// ([`glyf::needs_bytecode`]), told by [`ASKED`] glyphs spread evenly over it,
/// as most in such a face are composites. `false` for a WOFF or WOFF2 file,
/// whose glyphs are not decoded. O(g) for g glyphs.
fn needs_bytecode(
    tables: &mut Tables,
    head: &Head,
    glyph_count: u16,
    head_buf: &[u8],
    window: &[u8],
) -> io::Result<bool> {
    if matches!(tables.list, List::Decoded(_)) {
        return Ok(false);
    }
    let entry = if head.long_loca { 4 } else { 2 };
    let length = entry * (usize::from(glyph_count) + 1);
    let Some(loca) = tables.part_vec(T_LOCA, b"loca", 0, length, head_buf, window)? else {
        return Ok(false);
    };
    let loca = Loca::checked(&loca, head.long_loca, glyph_count);
    let glyphs = (0..glyph_count).step_by(usize::from(glyph_count / ASKED) + 1);
    glyf::needs_bytecode(head.units_per_em, glyphs, |glyph| {
        let Ok(range) = loca.range(glyph) else {
            return Ok(None);
        };
        let length = range.len().min(glyf::ASKED_BYTES);
        tables.part_vec(
            T_GLYF,
            b"glyf",
            range.start as u64,
            length,
            head_buf,
            window,
        )
    })
}

/// Adds the script tags of layout table `(slot, tag)`'s script list to `out`
/// using a single 128-byte stack read for typical tables, falling back to
/// positioned reads when the script list lies past byte 128. O(s) for s scripts.
fn script_tags(
    tables: &mut Tables,
    slot: usize,
    tag: &[u8; 4],
    head_buf: &[u8],
    window: &[u8],
    out: &mut Vec<Tag>,
) -> io::Result<()> {
    let Some(table_len) = tables.length(slot, tag) else {
        return Ok(());
    };
    if table_len < 6 {
        return Ok(());
    }
    let mut head = [0u8; 128];
    let probe = (table_len as usize).min(head.len());
    let Some(buf) = tables.read_fixed(slot, tag, 0, probe, &mut head, head_buf, window)? else {
        return Ok(());
    };
    let list = usize::from(u16_at(buf, 4).expect("6 bytes"));
    if u16_at(buf, 0) != Ok(1) || list == 0 {
        return Ok(());
    }
    if list + 2 <= buf.len() {
        let count = usize::from(u16_at(buf, list).expect("2 bytes"));
        let end = list + 2 + 6 * count;
        if end <= buf.len() {
            out.extend(
                buf[list + 2..end]
                    .chunks_exact(6)
                    .map(|record| Tag(record[..4].try_into().expect("6 bytes"))),
            );
            return Ok(());
        }
        if let Some(records) =
            tables.part_vec(slot, tag, (list + 2) as u64, 6 * count, head_buf, window)?
        {
            out.extend(
                records
                    .chunks_exact(6)
                    .map(|record| Tag(record[..4].try_into().expect("6 bytes"))),
            );
        }
        return Ok(());
    }
    let mut cnt_buf = [0u8; 2];
    let Some(count_bytes) =
        tables.read_fixed(slot, tag, list as u64, 2, &mut cnt_buf, head_buf, window)?
    else {
        return Ok(());
    };
    let count = usize::from(u16_at(count_bytes, 0).expect("2 bytes"));
    if let Some(records) =
        tables.part_vec(slot, tag, (list + 2) as u64, 6 * count, head_buf, window)?
    {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn face_record_size_is_slimmed_to_128_bytes() {
        assert_eq!(std::mem::size_of::<FaceRecord>(), 128);
    }

    #[test]
    fn compressed_coverage_round_trips_sparse_dense_full_and_empty() {
        // Empty.
        let mut cov = CoverageBuilder::default();
        let mut data = Vec::new();
        let span = cov.finish(&mut data);
        assert_eq!(span.len, 0);
        assert!(Coverage::valid(&data));
        let empty = Coverage { block: &data };
        assert!(empty.is_empty());
        assert_eq!(empty.len(), 0);
        assert!(!empty.contains('A'));

        // Mix: sparse single-cp pages, full page (0x0100..=0x01ff), dense partial page
        // (0x0200..=0x02fe — all 8 u32 sub-blocks non-zero, not full), high-plane sparse page.
        let mut data = Vec::new();
        cov.add(0x0041, 0x005a); // sparse page 0
        cov.add(0x0100, 0x01ff); // full page 1
        cov.add(0x0200, 0x02fe); // dense partial page 2
        cov.add(0x02ff, 0x02ff); // now full page 2!
        cov.add(0x0300, 0x03fd); // dense partial page 3 (missing 0x03fe, 0x03ff)
        cov.add(0x1f600, 0x1f603); // sparse page in word 7
        cov.add(0x10_fffd, 0x10_ffff); // highest Unicode page (word 67)
        let span = cov.finish(&mut data);
        let block = &data[span.range()];
        assert!(Coverage::valid(block));
        let c = Coverage { block };
        assert_eq!(c.page_count(), 6);
        assert_eq!(c.len(), 26 + 256 + 256 + 254 + 4 + 3);
        assert!(c.contains('A'));
        assert!(c.contains('Z'));
        assert!(!c.contains('a'));
        assert!(c.contains('\u{0100}'));
        assert!(c.contains('\u{01ff}'));
        assert!(c.contains('\u{02ff}'));
        assert!(c.contains('\u{0300}'));
        assert!(c.contains('\u{03fd}'));
        assert!(!c.contains('\u{03fe}'));
        assert!(c.contains('\u{1f602}'));
        assert!(!c.contains('\u{1f604}'));
        assert!(c.contains('\u{10ffff}'));
        assert!(!c.contains('\u{10fffc}'));
        assert_eq!(
            c.pages().collect::<Vec<_>>(),
            vec![0, 1, 2, 3, 0x1f6, 0x10ff]
        );

        // Every strict truncation is invalid.
        for end in 1..block.len() {
            assert!(!Coverage::valid(&block[..end]), "truncated at {end}");
        }
        // Trailing byte is invalid.
        let mut extra = block.to_vec();
        extra.push(0);
        assert!(!Coverage::valid(&extra));
        // Mutating page count is invalid.
        let mut bad = block.to_vec();
        bad[1] ^= 1;
        assert!(!Coverage::valid(&bad));
        // Mutating words count is invalid.
        let mut bad = block.to_vec();
        bad[0] = (WORDS + 1) as u8;
        assert!(!Coverage::valid(&bad));
        let mut bad = block.to_vec();
        bad[0] = 0;
        assert!(!Coverage::valid(&bad));
        // Overlapping full & sparse bits is invalid.
        let words = usize::from(block[0]);
        let mut bad = block.to_vec();
        bad[3 + 16 * words] |= bad[3 + 8 * words];
        assert!(!Coverage::valid(&bad));
        // Wrong dense_ranks / sparse_ranks / sparse_u32_ranks.
        for off in [3 + 24 * words, 3 + 26 * words, 3 + 28 * words] {
            let mut bad = block.to_vec();
            bad[off] ^= 1;
            assert!(!Coverage::valid(&bad), "rank off {off}");
        }
        // Sparse mask == 0 or 0xff is invalid.
        let masks_base = 3 + 30 * words;
        for invalid_mask in [0u8, 0xff] {
            let mut bad = block.to_vec();
            bad[masks_base] = invalid_mask;
            assert!(!Coverage::valid(&bad), "mask {invalid_mask:#x}");
        }
    }

    #[test]
    fn compressed_coverage_rejects_zero_sparse_word_and_bad_dense_page() {
        let mut cov = CoverageBuilder::default();
        cov.add(0x0000, 0x0000); // sparse page 0 (1 sub-block)
        cov.add(0x0100, 0x01fe); // dense partial page 1 (all 8 sub-blocks non-zero)
        let mut data = Vec::new();
        cov.finish(&mut data);
        assert!(Coverage::valid(&data));
        let words = usize::from(data[0]);
        // Zero sparse word at masks_base + 1 (1 sparse page -> 1 mask byte).
        let mut bad = data.clone();
        bad[3 + 30 * words + 1..3 + 30 * words + 5].copy_from_slice(&0u32.to_le_bytes());
        assert!(!Coverage::valid(&bad));
        // Zero one sub-block in dense page.
        let dense_base = data.len() - 32;
        let mut bad = data.clone();
        bad[dense_base..dense_base + 4].copy_from_slice(&0u32.to_le_bytes());
        assert!(!Coverage::valid(&bad));
        // Make dense page all u32::MAX (should have been marked full).
        let mut bad = data;
        bad[dense_base..].fill(0xff);
        assert!(!Coverage::valid(&bad));

        // Validate 16 sparse pages in one word (rejecting 0x00 and 0xff masks).
        let mut cov = CoverageBuilder::default();
        for i in 0..16u32 {
            cov.add(i * 256, i * 256);
        }
        let mut buf = Vec::new();
        cov.finish(&mut buf);
        assert!(Coverage::valid(&buf));
        let w = usize::from(buf[0]);
        let mb = 3 + 30 * w;
        for pos in 0..16 {
            for invalid in [0u8, 0xff] {
                let mut bad = buf.clone();
                bad[mb + pos] = invalid;
                assert!(!Coverage::valid(&bad), "pos={pos} invalid={invalid:#x}");
            }
        }
    }
}
