//! Faces and their instances (`docs/design.md`, API and Failure
//! modes).
//!
//! A [`Face`] owns a font's bytes, borrows static ones, or shares bytes
//! another owner keeps alive and unchanged, such as a file mapping; it
//! resolves its
//! table directory once, and checks its required tables when it opens: a
//! malformed `head`, `hhea`, `hmtx`, `maxp`, or outline table rejects the
//! face, while a malformed optional table (`OS/2`, `post`, `vhea`, `vmtx`,
//! `VORG`, `cmap`, and the variation tables) is ignored for it, as is a
//! malformed `MATH` or `BASE` table, checked on the face's first read of
//! it. A [`FaceInstance`] is the face at normalized variation coordinates,
//! with the region scalars of its item variation stores computed once: its
//! metrics, its character coverage through `cmap`, its outlines, its
//! `MATH` and `BASE` tables and its baselines at a size, and the flattened
//! 24.8 lines the atlas fills from, which decide whether the entry is
//! supersampled ([overlap test](super::overlap)).

use std::borrow::Cow;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::mem::take;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, Weak};

use super::container::{self, Format};
use super::fit::{self, Globals, Mode, blues::Blues};
use super::flatten::{self, Polygons};
use super::outline::{
    self, Command, FlattenMap, Hints, IDENTITY, MAX_WORK, Pen, Point, Setting, Transform, Work,
    apply, cff, glyf, variation,
};
use super::overlap::Sweep;
use super::paint::{Affine, multiply};
use super::raster::{self, FillRule, Line, Raster, SUPERSAMPLE, UNIT};
use super::shape::{Kept, script_tags};
use super::strips::{self, Tiling};
use super::tables::base::{self, BaseTable, Baseline, Baselines};
use super::tables::cff::{Cff, Cids};
use super::tables::cmap::{self, Choice, Subtable, Variant};
use super::tables::glyf::Loca;
use super::tables::glyph_names::{self, GlyphNames};
use super::tables::gvar::Gvar;
use super::tables::layout::Gdef;
use super::tables::math::{self, MathTable};
use super::tables::metrics::{self, Head, Header, Metrics, Os2, Post, Vorg};
use super::tables::name;
use super::tables::var::{self, Avar, Axis, Fvar, Mvar, NamedInstance, Stat, Store};
use super::tables::{Directory, Error, Font, Result, Tag, round};
use super::unicode::props::Script;

mod vertical;

/// How a face's glyphs are stored.
#[derive(Clone, Debug, PartialEq)]
enum Outlines {
    Glyf {
        glyf: Range<usize>,
        loca: Range<usize>,
        long_loca: bool,
    },
    Cff(Cff),
    Cff2(Cff),
    /// None: a bitmap-only face, whose glyphs draw nothing here.
    None,
}

/// A face's bytes.
enum Bytes {
    Cow(Cow<'static, [u8]>),
    Shared(Arc<dyn AsRef<[u8]> + Send + Sync>),
}

impl std::ops::Deref for Bytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Bytes::Cow(data) => data,
            Bytes::Shared(data) => (**data).as_ref(),
        }
    }
}

/// A parsed font face.
pub struct Face {
    data: Bytes,
    directory: Directory,
    /// Its number, for the keys of the atlas and the shaping cache: counted
    /// up from 1 over the process, so no other face takes it, even once this
    /// one is dropped.
    id: u64,
    pub head: Head,
    pub glyph_count: u16,
    pub hhea: Header,
    pub vhea: Option<Header>,
    pub os2: Option<Os2>,
    pub post: Option<Post>,
    pub fvar: Fvar,
    cmap: Choice,
    outlines: Outlines,
    /// What takes the charstrings of each font of a CFF table without a
    /// `head` to font units, none where all are in font units.
    matrices: Vec<Affine>,
    tables: Ranges,
    /// Whether an outline failure has been logged.
    logged: AtomicBool,
    /// What the shaper keeps for the face, from its first run on.
    shaping: OnceLock<Kept>,
    /// Where a valid `MATH` table lies, found on the first math read.
    math: OnceLock<Option<Range<usize>>>,
    /// Where a valid `BASE` table lies, found on its first read.
    base: OnceLock<Option<Range<usize>>>,
    /// The `SVG ` table's documents, each parsed on first use.
    svg: crate::color::svg::Documents,
    /// The forms its glyphs take besides outlines, found on the first
    /// glyph drawn through the atlas.
    formats: OnceLock<crate::atlas::Formats>,
    /// Its colour bitmap strikes by size, ordered on the first colour
    /// bitmap drawn.
    strikes: OnceLock<crate::bitmap::Strikes>,
    /// Its glyphs' scripts, found on the first outline that grid fitting
    /// analyses.
    scripts: OnceLock<fit::Scripts>,
}

/// Where the tables outlines and metrics read lie in the face's bytes.
#[derive(Clone, Debug, Default)]
struct Ranges {
    cmap: Option<Range<usize>>,
    hmtx: Range<usize>,
    vmtx: Option<Range<usize>>,
    vorg: Option<Range<usize>>,
    cff: Option<Range<usize>>,
    gvar: Option<Range<usize>>,
    avar: Option<Range<usize>>,
    hvar: Option<Range<usize>>,
    vvar: Option<Range<usize>>,
    mvar: Option<Range<usize>>,
    stat: Option<Range<usize>>,
    name: Option<Range<usize>>,
    gasp: Option<Range<usize>>,
}

impl fmt::Debug for Face {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Face")
            .field("id", &self.id)
            .field("glyph_count", &self.glyph_count)
            .field("units_per_em", &self.head.units_per_em)
            .finish_non_exhaustive()
    }
}

/// Tags of the tables a face reads.
mod tag {
    use super::Tag;
    pub const HEAD: Tag = Tag::new(b"head");
    pub const HHEA: Tag = Tag::new(b"hhea");
    pub const HMTX: Tag = Tag::new(b"hmtx");
    pub const MAXP: Tag = Tag::new(b"maxp");
    pub const OS2: Tag = Tag::new(b"OS/2");
    pub const POST: Tag = Tag::new(b"post");
    pub const VHEA: Tag = Tag::new(b"vhea");
    pub const VMTX: Tag = Tag::new(b"vmtx");
    pub const VORG: Tag = Tag::new(b"VORG");
    pub const CMAP: Tag = Tag::new(b"cmap");
    pub const GLYF: Tag = Tag::new(b"glyf");
    pub const LOCA: Tag = Tag::new(b"loca");
    pub const CFF: Tag = Tag::new(b"CFF ");
    pub const CFF2: Tag = Tag::new(b"CFF2");
    pub const FVAR: Tag = Tag::new(b"fvar");
    pub const AVAR: Tag = Tag::new(b"avar");
    pub const GVAR: Tag = Tag::new(b"gvar");
    pub const HVAR: Tag = Tag::new(b"HVAR");
    pub const VVAR: Tag = Tag::new(b"VVAR");
    pub const MVAR: Tag = Tag::new(b"MVAR");
    pub const STAT: Tag = Tag::new(b"STAT");
    pub const NAME: Tag = Tag::new(b"name");
    pub const GASP: Tag = Tag::new(b"gasp");
    pub const MATH: Tag = Tag::new(b"MATH");
    pub const GDEF: Tag = Tag::new(b"GDEF");
    pub const BASE: Tag = Tag::new(b"BASE");
}

impl Face {
    /// Face `index` of the font file `data`: an sfnt, a collection, WOFF,
    /// WOFF2, or a bare `CFF ` table. O(t log t + d + r + a + s) for t
    /// tables, d bytes decoded, r `cmap` encoding records, a axes, and s bytes
    /// of `STAT`, plus the CFF DICTs read.
    ///
    /// Fonts embedded in PDF files open too. A CFF font that lacks `head`,
    /// `hhea`, `hmtx`, or `maxp` is given what it lacks from its FontMatrix,
    /// its FontBBox, and its charstrings' count and widths, in O(d + min(o,
    /// [`MAX_WORK`])) for the o operators and operands before those widths.
    /// A face without a `cmap` maps no character.
    pub fn parse(data: Cow<'static, [u8]>, index: u32) -> Result<Face> {
        Face::open(Bytes::Cow(data), index)
    }

    /// Face `index` of the font file whose bytes `data` holds, which must
    /// not change while the face lives; a WOFF or WOFF2 face is decoded
    /// into bytes of its own. O(as for [`Face::parse`]).
    pub fn parse_shared(data: Arc<dyn AsRef<[u8]> + Send + Sync>, index: u32) -> Result<Face> {
        Face::open(Bytes::Shared(data), index)
    }

    /// O(as for [`Face::parse`]).
    fn open(data: Bytes, index: u32) -> Result<Face> {
        let (mut data, offset) = match container::format(&data)? {
            Format::Woff | Format::Woff2 | Format::Cff => (
                Bytes::Cow(Cow::Owned(container::open(&data, index)?.data.into_owned())),
                0,
            ),
            Format::Sfnt | Format::Collection => {
                let offset = container::open(&data, index)?.offset;
                (data, offset)
            }
        };
        let mut directory = Directory::parse(&data, offset)?;
        let mut matrices = Vec::new();
        if let Some(completed) = container::cff::complete(&data, &directory)? {
            data = Bytes::Cow(Cow::Owned(completed.data));
            directory = completed.directory;
            matrices = completed.matrices;
        }
        let mut face = Face::check(data, directory)?;
        face.matrices = matrices;
        static NEXT: AtomicU64 = AtomicU64::new(1);
        face.id = NEXT.fetch_add(1, Ordering::Relaxed);
        Ok(face)
    }

    /// The bytes it was given to share, unless it was decoded from them. O(1).
    #[cfg(target_os = "linux")]
    pub(crate) fn shared(&self) -> Option<Arc<dyn AsRef<[u8]> + Send + Sync>> {
        match &self.data {
            Bytes::Shared(data) => Some(data.clone()),
            Bytes::Cow(_) => None,
        }
    }

    /// Reads and checks the tables. O(log t + r + a + s + c + f) for t tables,
    /// r `cmap` encoding records, a axes, s bytes of `STAT`, and c DICT bytes
    /// and f fonts of a CFF table.
    fn check(data: Bytes, directory: Directory) -> Result<Face> {
        let range = |tag: Tag| {
            directory.find(tag).map(|record| {
                let start = record.offset as usize;
                start..start + record.length as usize
            })
        };
        let required = |tag: Tag| range(tag).ok_or(Error::Malformed("a required table is missing"));
        let font = Font::new(&data, &directory);
        let get = |tag: Tag| font.table(tag);
        let head = Head::parse(&data[required(tag::HEAD)?])?;
        let mut glyph_count = metrics::glyph_count(&data[required(tag::MAXP)?])?;
        let hhea = Header::parse(&data[required(tag::HHEA)?])?;
        let hmtx = required(tag::HMTX)?;
        Metrics::new(&data[hmtx.clone()], hhea.metrics)?;
        let optional = |tag: Tag, check: &dyn Fn(&[u8]) -> bool| {
            range(tag).filter(|r| check(&data[r.clone()]))
        };
        let vhea = get(tag::VHEA).and_then(|table| Header::parse(table).ok());
        let vmtx = match vhea {
            Some(vhea) => optional(tag::VMTX, &|t| Metrics::new(t, vhea.metrics).is_ok()),
            None => None,
        };
        let os2 = get(tag::OS2).and_then(|table| Os2::parse(table).ok());
        let post = get(tag::POST).and_then(|table| Post::parse(table).ok());
        let cmap_range = range(tag::CMAP);
        let cmap = cmap_range
            .clone()
            .and_then(|r| cmap::choose(&data[r], os2.map_or(0, |os2| os2.font_page)).ok())
            .unwrap_or_default();
        let fvar = get(tag::FVAR)
            .and_then(|table| Fvar::parse(table).ok())
            .unwrap_or_default();
        let axes = fvar.axes.len();
        let mut tables = Ranges {
            cmap: cmap_range,
            hmtx,
            vmtx,
            vorg: optional(tag::VORG, &|t| Vorg::new(t).is_ok()),
            name: range(tag::NAME),
            gasp: range(tag::GASP),
            stat: optional(tag::STAT, &|t| Stat::parse(t).is_ok()),
            ..Ranges::default()
        };
        if axes > 0 {
            tables.avar = optional(tag::AVAR, &|t| Avar::new(t, axes).is_ok());
            tables.gvar = optional(tag::GVAR, &|t| Gvar::new(t, axes).is_ok());
            tables.hvar = optional(tag::HVAR, &|t| var::Metrics::new(t).is_ok());
            tables.vvar = optional(tag::VVAR, &|t| var::Metrics::new(t).is_ok());
            tables.mvar = optional(tag::MVAR, &|t| Mvar::new(t).is_ok());
        }
        let outlines = if let (Some(glyf), Some(loca)) = (range(tag::GLYF), range(tag::LOCA)) {
            // A subset may count glyphs that its `loca` has no place for.
            let room = Loca::room(loca.len(), head.long_loca);
            glyph_count = glyph_count.min(room.try_into().unwrap_or(u16::MAX));
            Loca::new(&data[loca.clone()], head.long_loca, glyph_count)?;
            Outlines::Glyf {
                glyf,
                loca,
                long_loca: head.long_loca,
            }
        } else if let Some(cff) = range(tag::CFF2) {
            let parsed = Cff::parse(&data[cff.clone()], true)?;
            tables.cff = Some(cff);
            Outlines::Cff2(parsed)
        } else if let Some(cff) = range(tag::CFF) {
            let parsed = Cff::parse(&data[cff.clone()], false)?;
            tables.cff = Some(cff);
            Outlines::Cff(parsed)
        } else {
            Outlines::None
        };
        Ok(Face {
            data,
            directory,
            id: 0,
            head,
            glyph_count,
            hhea,
            vhea,
            os2,
            post,
            fvar,
            cmap,
            outlines,
            matrices: Vec::new(),
            tables,
            logged: AtomicBool::new(false),
            shaping: OnceLock::new(),
            math: OnceLock::new(),
            base: OnceLock::new(),
            svg: Default::default(),
            formats: OnceLock::new(),
            strikes: OnceLock::new(),
            scripts: OnceLock::new(),
        })
    }

    /// The face's tables, for the parts that read the layout and color
    /// tables.
    pub fn font(&self) -> Font<'_> {
        Font::new(&self.data, &self.directory)
    }

    pub fn units_per_em(&self) -> u16 {
        self.head.units_per_em
    }

    /// What the shaper keeps for the face, with its tables checked on the first
    /// call. O(lookups + bytes of the tables) once.
    pub(crate) fn shaping(&self) -> &Kept {
        self.shaping.get_or_init(|| Kept::new(&self.font()))
    }

    /// The face's SVG-in-OpenType documents, each parsed on the first
    /// glyph that needs it. O(1).
    pub(crate) fn svg_documents(&self) -> &crate::color::svg::Documents {
        &self.svg
    }

    /// The forms the face's glyphs take besides their outlines, found on
    /// the first call. O(as for [`crate::atlas::Formats`]'s reading) once.
    pub(crate) fn formats(&self) -> &crate::atlas::Formats {
        self.formats.get_or_init(|| crate::atlas::Formats::of(self))
    }

    /// The face's colour bitmap strikes, ordered by size on the first
    /// call. O(s log s) once for s strikes.
    pub(crate) fn color_strikes(&self) -> &crate::bitmap::Strikes {
        self.strikes
            .get_or_init(|| crate::bitmap::Strikes::of(self))
    }

    /// Its number among the faces of the process, which its log lines
    /// name. O(1).
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    pub fn axes(&self) -> &[Axis] {
        &self.fvar.axes
    }

    /// The named instances, each read as it is asked for: O(log t) for t
    /// tables, and O(a) for each instance of a axes.
    pub fn named_instances(&self) -> impl Iterator<Item = NamedInstance> + '_ {
        let table = self.font().table(tag::FVAR).unwrap_or_default();
        self.fvar.instances(table)
    }

    fn bytes(&self, range: &Option<Range<usize>>) -> Option<&[u8]> {
        range.clone().map(|range| &self.data[range])
    }

    /// The glyph of `c`, `None` when the face does not cover it. O(log s)
    /// for s `cmap` segments.
    pub fn glyph(&self, c: char) -> Option<u16> {
        let table = self.bytes(&self.tables.cmap)?;
        cmap::glyph(table, &self.cmap, u32::from(c)).filter(|&glyph| glyph < self.glyph_count)
    }

    /// The glyph `cmap` maps `c` to, also when it lies past `maxp`'s
    /// count, as shaping maps characters, like HarfBuzz; such a glyph
    /// draws `.notdef`. O(log s).
    pub fn cmap_glyph(&self, c: char) -> Option<u16> {
        let table = self.bytes(&self.tables.cmap)?;
        cmap::glyph(table, &self.cmap, u32::from(c))
    }

    /// What `cmap` format 14 maps `c` followed by `selector` to. O(log v +
    /// log m).
    pub fn variant(&self, c: char, selector: char) -> Variant {
        match self.bytes(&self.tables.cmap) {
            Some(table) => cmap::variant(table, &self.cmap, u32::from(c), u32::from(selector)),
            None => Variant::NotFound,
        }
    }

    /// The string of name ID `id`. O(r + l).
    pub fn name(&self, id: u16) -> Option<String> {
        name::name(self.bytes(&self.tables.name)?, id)
            .ok()
            .flatten()
    }

    /// The `cmap` subtable of `platform` and `encoding`, read by its own
    /// codes, `None` without one: where [`Face::glyph`] maps a character
    /// through the subtable that serves it best, this gives the one asked
    /// for, as PDF does to find a TrueType font's glyphs. O(r) for r encoding
    /// records.
    pub fn cmap_subtable(&self, platform: u16, encoding: u16) -> Option<Subtable<'_>> {
        let table = self.bytes(&self.tables.cmap)?;
        Subtable::find(table, platform, encoding, self.glyph_count)
    }

    /// Calls `visit` with each character that the face maps and its glyph,
    /// as [`Face::glyph`] gives it, in no order and some maybe twice. O(s +
    /// c log s) for s segments or groups of `cmap` and the c codes they span.
    pub fn characters(&self, mut visit: impl FnMut(char, u16)) {
        let Some(table) = self.bytes(&self.tables.cmap) else {
            return;
        };
        cmap::coverage(table, &self.cmap, self.glyph_count, |first, last| {
            for c in (first..=last).filter_map(char::from_u32) {
                if let Some(glyph) = self.glyph(c) {
                    visit(c, glyph);
                }
            }
        });
    }

    /// The scripts that grid fitting analyses its glyphs by, found on the
    /// first call: each character `cmap` covers is looked up once, except in
    /// a 3/0 subtable of the Symbol encoding, which has no Windows 3.1 font
    /// page and whose dingbat faces' glyphs are of no script. O(s + c log s +
    /// g) once for s segments or groups, the c codes they span, and g glyphs
    /// ([`fit::Scripts::new`]).
    pub fn fit_scripts(&self) -> &fit::Scripts {
        self.scripts.get_or_init(|| {
            fit::Scripts::new(self.glyph_count, |visit| {
                let symbol = matches!(self.cmap.subtable, Some((_, _, cmap::Encoding::Symbol)));
                if !symbol {
                    self.characters(|c, glyph| visit(u32::from(c), glyph));
                }
            })
        })
    }

    /// The names of the glyphs, `None` for a face without any: those of a
    /// name-keyed CFF font's charset, else those of `post`. They are read at
    /// each call. O(g + b) for g glyphs and names of b bytes together.
    pub fn glyph_names(&self) -> Option<GlyphNames<'_>> {
        let names = self
            .cff()
            .and_then(|(cff, table)| cff.glyph_names(table))
            .or_else(|| glyph_names::post(self.font().table(tag::POST)?, self.glyph_count))?;
        Some(GlyphNames::new(names))
    }

    /// The built-in encoding of a name-keyed CFF font: the glyph of each
    /// code, 0 for a code without one. `None` for any other face. It is read
    /// at each call. O(g) for g glyphs.
    pub fn encoding(&self) -> Option<[u16; 256]> {
        let (cff, table) = self.cff()?;
        cff.encoding(table)
    }

    /// The glyphs of a CID-keyed CFF font by CID, `None` for any other face,
    /// which tells the two kinds of CFF font apart. They are read at each
    /// call. O(g + m) for g glyphs and the largest CID, m.
    pub fn cids(&self) -> Option<Cids> {
        let (cff, table) = self.cff()?;
        cff.cids(table)
    }

    /// The structure of `CFF ` and its bytes, `None` for a face without
    /// CFF outlines. O(1).
    fn cff(&self) -> Option<(&Cff, &[u8])> {
        match &self.outlines {
            Outlines::Cff(cff) => Some((cff, self.bytes(&self.tables.cff)?)),
            _ => None,
        }
    }

    /// `STAT`, when the face has a valid one. O(a + v).
    pub fn stat(&self) -> Option<Stat> {
        Stat::parse(self.bytes(&self.tables.stat)?).ok()
    }

    /// Whether the face's glyphs make sense only once their bytecode has run,
    /// which FæType never does: it draws them with their strokes strewn about.
    /// Some Chinese fonts of the 1990s are such. Discovery leaves one out
    /// where it finds it, so that another font draws the text. O(g + c) for g
    /// glyphs of c component records.
    pub fn needs_bytecode(&self) -> bool {
        let Outlines::Glyf {
            glyf,
            loca,
            long_loca,
        } = &self.outlines
        else {
            return false;
        };
        let loca = Loca::checked(&self.data[loca.clone()], *long_loca, self.glyph_count);
        let glyf = &self.data[glyf.clone()];
        glyf::face_needs_bytecode(self.head.units_per_em, glyf, &loca, self.glyph_count)
    }

    /// `gasp`'s behavior at `ppem` pixels per em, 0 without the table.
    /// O(r).
    pub fn gasp(&self, ppem: u16) -> u16 {
        self.bytes(&self.tables.gasp)
            .and_then(|table| metrics::gasp(table, ppem).ok())
            .unwrap_or(0)
    }

    /// The `MATH` table, `None` when the face has none or a malformed one,
    /// which is ignored for the face. O(n) on the first call to check its n
    /// bytes ([`math::check`]), O(1) after.
    fn math(&self) -> Option<&[u8]> {
        let range = self.math.get_or_init(|| {
            let record = self.directory.find(tag::MATH)?;
            let start = record.offset as usize;
            let range = start..start + record.length as usize;
            math::check(&self.data[range.clone()]).ok()?;
            Some(range)
        });
        self.bytes(range)
    }

    /// The `BASE` table, `None` when the face has none or a malformed one,
    /// which is ignored for the face. O(n) on the first call to check its n
    /// bytes ([`base::check`]), O(1) after.
    fn base(&self) -> Option<&[u8]> {
        let range = self.base.get_or_init(|| {
            let record = self.directory.find(tag::BASE)?;
            let start = record.offset as usize;
            let range = start..start + record.length as usize;
            base::check(&self.data[range.clone()]).ok()?;
            Some(range)
        });
        self.bytes(range)
    }

    /// Whether the face is a CJK face, as OpenType's baseline tag registry
    /// asks for its ideographic em box: one whose `OS/2` code page ranges
    /// name a Japanese, Chinese, or Korean code page (bits 17 to 21:
    /// 932, 936, 949, 950, and 1361). O(1).
    fn cjk(&self) -> bool {
        self.os2
            .and_then(|os2| os2.code_pages)
            .is_some_and(|pages| pages & (0x1f << 17) != 0)
    }

    /// `GDEF`, `None` without one that parses. O(1).
    pub(crate) fn gdef(&self) -> Option<Gdef<'_>> {
        Gdef::parse(self.font().table(tag::GDEF)?).ok()
    }

    /// The item variation store of `GDEF`, which the VariationIndex tables
    /// of the layout tables and `MATH` index, `None` without a valid one.
    /// O(1).
    fn gdef_store(&self) -> Option<Store<'_>> {
        Store::new(self.gdef()?.store?).ok()
    }

    /// `hmtx`, checked when the face opened. O(1).
    fn hmtx(&self) -> Metrics<'_> {
        Metrics::checked(&self.data[self.tables.hmtx.clone()], self.hhea.metrics)
    }

    /// `HVAR`, checked when the face opened, which keeps it only when it
    /// passed. O(1).
    fn hvar(&self) -> Option<var::Metrics<'_>> {
        self.bytes(&self.tables.hvar).map(var::Metrics::checked)
    }

    /// `gvar`, `None` without a valid one. O(1).
    #[inline(always)]
    fn gvar(&self) -> Option<Gvar<'_>> {
        Gvar::new(self.bytes(&self.tables.gvar)?, self.fvar.axes.len()).ok()
    }

    /// `vmtx`, as [`Face::hvar`]. O(1).
    fn vmtx(&self) -> Option<Metrics<'_>> {
        let table = self.bytes(&self.tables.vmtx)?;
        Some(Metrics::checked(table, self.vhea?.metrics))
    }

    /// `VVAR`, as [`Face::hvar`]. O(1).
    fn vvar(&self) -> Option<var::Metrics<'_>> {
        self.bytes(&self.tables.vvar).map(var::Metrics::checked)
    }

    /// The matrix that takes `glyph`'s charstring to font units, `None` for
    /// one in font units. O(log r) for r FDSelect ranges.
    #[cold]
    fn matrix(&self, glyph: u16) -> Option<&Affine> {
        let (cff, table) = self.cff()?;
        self.matrices.get(cff.font(table, glyph).unwrap_or(0))
    }

    /// Puts before `transform` what takes `glyph`'s charstring to font
    /// units. O(1), and in a face with [matrices](Face::matrices) O(log r)
    /// for r FDSelect ranges.
    #[inline(always)]
    fn place(&self, glyph: u16, transform: &mut Transform) {
        if !self.matrices.is_empty()
            && let Some(matrix) = self.matrix(glyph)
        {
            *transform = multiply(&transform.map(f64::from), matrix).map(|value| value as f32);
        }
    }

    /// Logs an outline failure once per face.
    fn log_once(&self, glyph: u16, error: Error) {
        if !self.logged.swap(true, Ordering::Relaxed) {
            crate::log::line(format_args!(
                "glyph {glyph} of face {} draws .notdef: {error}",
                self.id
            ));
        }
    }
}

/// A face's metrics at an instance, in font units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FaceMetrics {
    pub units_per_em: u16,
    pub ascender: f32,
    pub descender: f32,
    pub line_gap: f32,
    pub x_height: Option<f32>,
    pub cap_height: Option<f32>,
}

/// The extents of a glyph's outline in font units: its left side and top
/// from the pen, its width, and its height, negative downward.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Extents {
    pub x_bearing: i32,
    pub y_bearing: i32,
    pub width: i32,
    pub height: i32,
}

/// A face at variation coordinates.
#[derive(Clone)]
pub struct FaceInstance(Arc<Instance>);

struct Instance {
    face: Arc<Face>,
    /// Its number, for the shaping cache's keys: counted up from 1 over the
    /// process, as its face's is.
    id: u64,
    /// Normalized 2.14 coordinates, one per axis.
    coords: Vec<i32>,
    /// Whether any coordinate is off the default.
    varied: bool,
    hash: u64,
    /// Region scalars of `HVAR`, `MVAR`, and CFF2's stores, and those of
    /// `gvar`'s shared tuples.
    hvar: Vec<f32>,
    mvar: Vec<f32>,
    cff2: Vec<f32>,
    gvar: Vec<f32>,
    /// Region scalars of `GDEF`'s store, for the layout tables' and
    /// `MATH`'s deltas, on first use.
    layout: OnceLock<Vec<f32>>,
    /// The records of `GSUB`'s and `GPOS`'s feature variations that hold
    /// at the instance, on the first shaping call.
    variations: OnceLock<[Option<u32>; 2]>,
    /// The deltas of the advances read, on the first one.
    deltas: OnceLock<Deltas>,
    /// Region scalars of `BASE`'s own store, on first use.
    base: OnceLock<Vec<f32>>,
    /// Region scalars of `VVAR`'s store, on first use.
    vvar: OnceLock<Vec<f32>>,
    /// The height of a vertical line without `vmtx` and its ascender, on first
    /// use.
    line: OnceLock<[f32; 2]>,
    /// Grid fitting's per-face metrics, on the first fitted glyph.
    fit: OnceLock<Globals>,
}

/// The entries of [`Deltas`].
const DELTAS: usize = 512;

/// The rounded deltas of glyphs' advances at an instance, `HVAR`'s or those
/// the phantom points give, kept between calls, each in the entry its glyph
/// ID gives, in place of the one before it. An entry is one atomic word, so
/// threads share them without locks: the entry's mark of being filled in
/// bit 48, the glyph in bits 32 to 47, and the delta's bits.
#[derive(Debug)]
struct Deltas(Box<[AtomicU64]>);

impl Deltas {
    /// The delta of `glyph`, or else what `find` gives, which is kept. O(1)
    /// besides `find`.
    fn get(&self, glyph: u16, find: impl FnOnce() -> f32) -> f32 {
        let key = 1 << 16 | u64::from(glyph);
        let entry = &self.0[usize::from(glyph) % DELTAS];
        let kept = entry.load(Ordering::Relaxed);
        if kept >> 32 == key {
            return f32::from_bits(kept as u32);
        }
        let delta = find();
        entry.store(key << 32 | u64::from(delta.to_bits()), Ordering::Relaxed);
        delta
    }
}

impl Default for Deltas {
    fn default() -> Deltas {
        Deltas((0..DELTAS).map(|_| AtomicU64::new(0)).collect())
    }
}

/// What reading an instance's advances along a line needs: its face's `hmtx`,
/// or `vmtx` down a vertical one, checked when the face opened, and glyph
/// count, whether that table alone gives them, and what does so off the default
/// location: its face's `HVAR`, also checked then, or the outlines.
#[derive(Clone, Copy)]
pub(crate) struct Advances<'a> {
    instance: &'a FaceInstance,
    table: Metrics<'a>,
    glyph_count: u16,
    plain: bool,
    vertical: bool,
    hvar: Option<var::Metrics<'a>>,
    /// Whether an advance is read from the glyph's outline, which takes
    /// [`Scratch::work`], unless the instance keeps it.
    pub(crate) by_outlines: bool,
}

impl Advances<'_> {
    /// The advance of `glyph`, as [`FaceInstance::advance`] gives it, or
    /// [`FaceInstance::vertical_advance`] in a vertical line. O(1) at the
    /// default location, else as those.
    #[inline]
    pub(crate) fn get(&self, glyph: u16, scratch: &mut Scratch) -> f32 {
        // A glyph past `maxp`'s count, which `cmap` or a substitution may
        // name, advances nothing, as in HarfBuzz.
        if glyph >= self.glyph_count {
            return 0.0;
        }
        let base = f32::from(self.table.advance(glyph));
        if self.plain {
            return base;
        }
        self.moved(glyph, base, scratch)
    }

    /// That of a glyph with the advance `base` in the table, which alone doesn't
    /// give it. Out of line, so that [`Advances::get`] stays small enough to be
    /// inlined. O(as for it).
    #[inline(never)]
    fn moved(&self, glyph: u16, base: f32, scratch: &mut Scratch) -> f32 {
        match self.vertical {
            true => self.instance.vertical_advance(glyph, scratch),
            false => self
                .instance
                .varied_advance(glyph, base, self.hvar.as_ref(), scratch),
        }
    }

    /// The advances at the default location.
    pub(crate) fn unvaried(self) -> Self {
        Advances {
            plain: true,
            ..self
        }
    }
}

/// What an outline load reuses.
#[derive(Debug, Default)]
pub struct Scratch {
    glyf: glyf::Scratch,
    cff: cff::Scratch,
    hints: Hints,
    commands: Vec<Command>,
    polygons: Polygons,
    fit: fit::Scratch,
    /// The fitting metrics of the instance, size, in bits of device pixels
    /// per em, and script last fitted with it.
    scaled: Option<(Weak<Instance>, u32, Option<usize>, fit::ScaledStyle)>,
    /// The last outline load's decoder work.
    work: u64,
    pub(crate) sweep: Sweep,
    /// The strips of the last raster larger than an atlas entry.
    tiling: Tiling,
}

impl Scratch {
    /// The decoder work of the last [`FaceInstance::outline`],
    /// [`FaceInstance::outline_within`], or [`FaceInstance::extents`] with
    /// it, or of the last [`FaceInstance::vertical_advance`] or
    /// [`FaceInstance::vertical_origin`], or horizontal advance off the
    /// default location, whether it succeeded or failed, as [`Work`] counts
    /// it, each part charged before the decoder does it, a failed load's
    /// including the charge that passed its limit; 0 for a glyph past `maxp`'s
    /// count and for what is given without the glyph's outline.
    pub fn work(&self) -> u64 {
        self.work
    }

    /// The stem hints of the last CFF outline loaded with it, at their
    /// fitted positions after a fitted load.
    pub fn hints(&self) -> &Hints {
        &self.hints
    }

    /// The strips of the last [`FaceInstance::raster`] with it, which
    /// counted its fill work: the strip path's for a raster larger than an
    /// atlas entry, and empty for one that fits an entry or draws nothing;
    /// or those the atlas built since, for a glyph it had no room for
    /// ([`crate::atlas::Drawn::Strips`]).
    pub fn strips(&self) -> &Tiling {
        &self.tiling
    }

    /// [`Scratch::strips`], to build. O(1).
    pub(crate) fn strips_mut(&mut self) -> &mut Tiling {
        &mut self.tiling
    }

    /// The stems the last fitted load placed, each its lower and upper
    /// edge in font units.
    pub fn fitted_stems(&self) -> &[[f32; 2]] {
        self.fit.stems()
    }
}

/// The largest side of a glyph's raster, as an `i32`.
const MAX_RASTER: i32 = raster::MAX_RASTER as i32;

/// The most decoder work one read of phantom points may take, for a varied
/// advance without `HVAR` or `VVAR` or a vertical origin without `VORG`: 2¹⁶
/// units. The heaviest read of the real fonts measured, of glyph 380 of Geist
/// Pixel, had it no `HVAR`, takes 8.281.
const MAX_PHANTOM_WORK: u64 = 1 << 16;

/// The most decoder work ([`Scratch::work`]) one script's reference
/// characters may take at an instance ([`FaceInstance::fit_style`]): 2²⁶
/// units. The heaviest found, Handjet's Armenian inside its design space,
/// take 31.143.119, 2,2 times less.
pub const MAX_REFERENCE_WORK: u64 = 1 << 26;

/// The most points one glyph's flattening may sample, kept or dropped:
/// 2²¹, 16 MiB of 24.8 points, sized from the raster limit. A curve's
/// samples grow with the square root of its size, and the heaviest glyph
/// of the test data's real fonts, a flag of color-fonts' noto_flags CFF
/// build (glyph 1042), samples 65.101 points at 4.096 px per em and
/// 970.705 at 2²⁰, where its raster spans 648.561 px, within
/// `MAX_RASTER`, beyond which a glyph draws nothing anyway.
pub const MAX_FLATTENED: usize = 1 << 21;

/// The fill work an outline raster at `size` px per em may take
/// ([`FaceInstance::raster`]): [`raster::max_work`], and past
/// [`crate::paint::MAX_SIDE`] px per em, where that stops growing, as
/// many times it as the size is, since an outline's strips grow with
/// its length. Its walks alone may take [`raster::max_work`] at any
/// size, which bounds the memory of its tiling. O(1).
pub fn max_fill(size: f32) -> u64 {
    let past = f64::from(size.abs()) / f64::from(crate::paint::MAX_SIDE);
    (raster::max_work(size) as f64 * past.max(1.0)) as u64
}

/// The most points an outline raster's flattening at `size` px per em
/// may sample ([`FaceInstance::raster`]): a 16th of
/// [`raster::max_work`], and at most [`MAX_FLATTENED`]. O(1).
pub fn max_flattened(size: f32) -> usize {
    MAX_FLATTENED.min((raster::max_work(size) / 16) as usize)
}

/// A glyph's coverage raster at a size and phase: the whole pixels it
/// takes from the pen's whole pixel, and whether its entry supersamples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GlyphRaster {
    pub raster: Raster,
    pub overlap: bool,
}

/// The baseline `script`'s glyphs align by where `BASE` names none, as
/// the `BASE` chapter's examples make the hanging baseline Devanagari's
/// default, the ideographic one Han's, and the roman one Latin's, and
/// the baseline tag registry's hanging baseline is that of Tibetan and
/// similar scripts (CSS Inline 3 sets no dominant baseline per script):
/// hanging for Devanagari, Bengali, Gurmukhi, and Tibetan, whose hanging
/// baseline CSS Inline 3 (A.2) measures; the ideographic em box's bottom
/// for CSS Text 3's block scripts (Bopomofo, Han, Hangul, Hiragana,
/// Katakana, Yi); alphabetic for the rest. O(1).
pub fn dominant_baseline(script: Script) -> Baseline {
    match script {
        Script::Devanagari | Script::Bengali | Script::Gurmukhi | Script::Tibetan => {
            Baseline::Hanging
        }
        Script::Bopomofo
        | Script::Han
        | Script::Hangul
        | Script::Hiragana
        | Script::Katakana
        | Script::Yi => Baseline::IdeographicUnder,
        _ => Baseline::Alphabetic,
    }
}

impl FaceInstance {
    /// `face` at the user coordinates `settings`, unset axes at their
    /// defaults. O(a × s + r × a) for a axes, s settings, and r regions of
    /// the face's stores and `gvar`'s shared tuples.
    pub fn new(face: Arc<Face>, settings: &[Setting]) -> FaceInstance {
        let avar = face
            .bytes(&face.tables.avar)
            .and_then(|t| Avar::new(t, face.fvar.axes.len()).ok());
        let coords = variation::normalize(&face.fvar.axes, avar.as_ref(), settings);
        let varied = coords.iter().any(|&coord| coord != 0);
        let scalars = |store: Option<Store>| -> Vec<f32> {
            match store {
                Some(store) if varied => store.scalars(&coords),
                _ => Vec::new(),
            }
        };
        let hvar = scalars(face.hvar().map(|m| m.store));
        let mvar = scalars(
            face.bytes(&face.tables.mvar)
                .and_then(|t| Mvar::new(t).ok())
                .map(|m| m.store),
        );
        let cff2 = match &face.outlines {
            Outlines::Cff2(cff) => {
                let table = face
                    .bytes(&face.tables.cff)
                    .expect("a CFF2 face has its table");
                scalars(
                    cff.variation_store(table)
                        .and_then(|store| Store::new(store).ok()),
                )
            }
            _ => Vec::new(),
        };
        let gvar = match face.gvar() {
            Some(gvar) if varied => gvar.scalars(&coords),
            _ => Vec::new(),
        };
        // FNV-1a over the face's identity and the coordinates.
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for word in std::iter::once(face.id).chain(coords.iter().map(|&c| c as u32 as u64)) {
            for byte in word.to_le_bytes() {
                hash = (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
            }
        }
        static NEXT: AtomicU64 = AtomicU64::new(1);
        FaceInstance(Arc::new(Instance {
            face,
            id: NEXT.fetch_add(1, Ordering::Relaxed),
            coords,
            varied,
            hash,
            hvar,
            mvar,
            cff2,
            gvar,
            layout: OnceLock::new(),
            variations: OnceLock::new(),
            deltas: OnceLock::new(),
            base: OnceLock::new(),
            vvar: OnceLock::new(),
            line: OnceLock::new(),
            fit: OnceLock::new(),
        }))
    }

    /// The most bytes its data ever holds, with all it fills on first use.
    /// O(1), after the face's `BASE` table is checked ([`Face::base`]).
    #[cfg(target_os = "linux")]
    pub(crate) fn most_bytes(&self) -> usize {
        let Instance {
            face,
            coords,
            hvar,
            mvar,
            cff2,
            gvar,
            ..
        } = &*self.0;
        let mut words = coords.len() + hvar.len() + mvar.len() + cff2.len() + gvar.len();
        if self.varied() {
            let base = face.base().and_then(base::variation_store);
            let vvar = face.vvar().map(|vvar| vvar.store);
            let stores = [face.gdef_store(), base, vvar].into_iter().flatten();
            words += 2 * DELTAS + stores.map(|store| store.region_count()).sum::<usize>();
        }
        let fonts = match &face.outlines {
            Outlines::Cff(cff) | Outlines::Cff2(cff) => cff.fonts.len(),
            _ => 0,
        };
        size_of::<Instance>() + 4 * words + Globals::most_bytes(fonts)
    }

    /// The region scalars of `GDEF`'s variation store at the instance,
    /// empty at the default location or without one. O(r × a) once.
    pub fn layout_scalars(&self) -> &[f32] {
        self.0
            .layout
            .get_or_init(|| match self.0.face.gdef_store() {
                Some(store) if self.varied() => store.scalars(&self.0.coords),
                _ => Vec::new(),
            })
    }

    /// The records of `GSUB`'s and `GPOS`'s feature variations that hold at
    /// the instance, which `find` finds on the first call. O(1) after.
    pub(crate) fn feature_variations(
        &self,
        find: impl FnOnce() -> [Option<u32>; 2],
    ) -> [Option<u32>; 2] {
        *self.0.variations.get_or_init(find)
    }

    pub fn face(&self) -> &Arc<Face> {
        &self.0.face
    }

    /// The fixed-seed hash of the face's identity and the coordinates,
    /// which the instance's `Hash` writes, for the caches to fold into
    /// their seeded hashes.
    pub(crate) fn hash(&self) -> u64 {
        self.0.hash
    }

    /// The number that this instance and its clones share, and no other of
    /// the process ever takes. O(1).
    pub(crate) fn id(&self) -> u64 {
        self.0.id
    }

    /// The address of the data this instance and its clones share, which
    /// tells it from any other instance while both live. O(1).
    pub(crate) fn address(&self) -> usize {
        Arc::as_ptr(&self.0).addr()
    }

    /// The face's `MATH` table at the instance and `size` device pixels
    /// per em ([`MathTable`]), `None` when the face has none or a
    /// malformed one. O(n) on the face's first call, which checks the
    /// table's n bytes, and at a varied instance O(r × a) on its first
    /// call for the region scalars of `GDEF`'s store
    /// ([`FaceInstance::layout_scalars`]); O(1) after.
    pub fn math(&self, size: f32) -> Option<MathTable<'_>> {
        let face = &self.0.face;
        let data = face.math()?;
        let scalars = self.layout_scalars();
        let store = match scalars {
            [] => None,
            _ => face.gdef_store(),
        };
        Some(MathTable::new(
            data,
            face.head.units_per_em,
            size,
            store,
            scalars,
        ))
    }

    /// The face's `BASE` table at the instance and `size` device pixels
    /// per em ([`BaseTable`]), `None` when the face has none or a
    /// malformed one. O(n) on the face's first call, which checks the
    /// table's n bytes, and at a varied instance O(r × a) on its first
    /// call for the region scalars of the table's own item variation
    /// store; O(1) after.
    pub fn base(&self, size: f32) -> Option<BaseTable<'_>> {
        let face = &self.0.face;
        let data = face.base()?;
        let scalars = self
            .0
            .base
            .get_or_init(|| match base::variation_store(data) {
                Some(store) if self.varied() => store.scalars(&self.0.coords),
                _ => Vec::new(),
            });
        let store = match scalars.as_slice() {
            [] => None,
            _ => base::variation_store(data),
        };
        Some(BaseTable::new(
            data,
            face.head.units_per_em,
            size,
            store,
            scalars,
        ))
    }

    /// The face's baselines for horizontal text in `script` at the
    /// instance and `size` device pixels per em ([`Baselines`]): from the
    /// `HorizAxis` record of the first of the script's OpenType tags that
    /// `BASE` lists, else from its `DFLT` record. The dominant baseline is
    /// that record's default baseline, and without one the script's
    /// ([`dominant_baseline`]).
    /// A CJK face's ideographic em box defaults to its `OS/2` typographic
    /// descender and ascender, moved by `MVAR`. O(as for
    /// [`FaceInstance::base`]) plus O(log s + log t + r) per baseline for
    /// s scripts, t baseline tags, and a delta set's r regions.
    pub fn baselines(&self, script: Script, size: f32) -> Baselines {
        let face = &self.0.face;
        let axis = self
            .base(size)
            .and_then(|table| table.axis(base::Axis::Horizontal));
        let own = axis.and_then(|axis| {
            script_tags(script)
                .into_iter()
                .find_map(|tag| axis.script(tag))
        });
        let default_script = axis.and_then(|axis| axis.script(base::DFLT));
        let scale = size / f32::from(face.head.units_per_em);
        let em_box = face.os2.filter(|_| face.cjk()).and_then(|os2| {
            let bottom = self.descender(os2.typo_descender?);
            let top = self.ascender(os2.typo_ascender?);
            Some((bottom * scale, top * scale))
        });
        Baselines::new(own, default_script, dominant_baseline(script), size, em_box)
    }

    /// The normalized 2.14 coordinates.
    pub fn coords(&self) -> &[i32] {
        &self.0.coords
    }

    fn varied(&self) -> bool {
        self.0.varied
    }

    /// The glyph of `c`. O(log s).
    pub fn glyph(&self, c: char) -> Option<u16> {
        self.0.face.glyph(c)
    }

    /// The horizontal advance of `glyph` in font units: `hmtx`'s, plus
    /// `HVAR`'s delta, or else, in a face with `gvar`, the phantom points'
    /// at the instance, rounded halves up, and clamped to 0, as HarfBuzz
    /// rounds and clamps it, and to 65.535 units, or 16 em where that is
    /// more; 0 for a glyph past `maxp`'s count. Phantom points that cannot be
    /// read, or not within 2¹⁶ units of decoder work, give half an em, as
    /// malformed ones do in HarfBuzz. O(1) at the default location and for a
    /// glyph whose delta is kept, else O(r) with `HVAR` for a delta set's r
    /// regions, and O(as for [`glyf::phantoms`]) without it.
    pub fn advance(&self, glyph: u16, scratch: &mut Scratch) -> f32 {
        // As [`Advances::get`] reads it, without building the reader whole
        // for one glyph.
        let face = &self.0.face;
        if glyph >= face.glyph_count {
            return 0.0;
        }
        let base = f32::from(face.hmtx().advance(glyph));
        if !self.varied() {
            return base;
        }
        self.varied_advance(glyph, base, face.hvar().as_ref(), scratch)
    }

    /// What reading the instance's advances needs, found once for a caller
    /// that reads many, such as shaping. O(1).
    pub(crate) fn advances(&self) -> Advances<'_> {
        let face = &self.0.face;
        let varied = self.varied();
        let hvar = if varied { face.hvar() } else { None };
        Advances {
            instance: self,
            table: face.hmtx(),
            glyph_count: face.glyph_count,
            plain: !varied,
            vertical: false,
            by_outlines: varied && hvar.is_none() && face.tables.gvar.is_some(),
            hvar,
        }
    }

    /// [`FaceInstance::advance`] of `glyph` away from the default
    /// location, from its `hmtx` advance `base` and its face's `HVAR`.
    /// O(as for it).
    #[inline]
    fn varied_advance(
        &self,
        glyph: u16,
        base: f32,
        hvar: Option<&var::Metrics>,
        scratch: &mut Scratch,
    ) -> f32 {
        scratch.work = 0;
        let face = &self.0.face;
        if hvar.is_none() && face.tables.gvar.is_none() {
            return base;
        }
        let deltas = self.0.deltas.get_or_init(Deltas::default);
        let delta = deltas.get(glyph, || match hvar {
            Some(hvar) => round(hvar.advance(glyph, &self.0.hvar)),
            None => match self.phantoms(glyph, scratch) {
                Some(Ok([left, right, ..])) => round(right[0] - left[0]) - base,
                // Half an em, as in HarfBuzz.
                Some(Err(_)) => f32::from(face.head.units_per_em / 2) - base,
                None => 0.0,
            },
        });
        (base + delta).clamp(0.0, self.limit())
    }

    /// The phantom points of `glyph` at the instance: its left, right,
    /// top, and bottom, read within [`MAX_PHANTOM_WORK`]; `None` for a face
    /// without `glyf`. O(as for [`glyf::phantoms`]).
    fn phantoms(&self, glyph: u16, scratch: &mut Scratch) -> Option<Result<[Point; 4]>> {
        let source = self.glyf_source()?;
        let mut work = Work::new(MAX_PHANTOM_WORK);
        let coords = &self.0.coords;
        let phantoms = glyf::phantoms(&source, glyph, coords, &mut scratch.glyf, &mut work);
        scratch.work = work.spent;
        Some(phantoms)
    }

    /// The largest metric magnitude after variations.
    fn limit(&self) -> f32 {
        outline::limit(self.0.face.head.units_per_em)
    }

    /// The metrics at the instance: ascender, descender, and line gap from
    /// `hhea`, or `OS/2`'s typographic ones under `USE_TYPO_METRICS`, and
    /// x-height and cap height from `OS/2`, each moved by `MVAR`'s delta
    /// and clamped to ±65.535 units, or ±16 em where that is more. Where the
    /// ascender and descender are both 0, `OS/2`'s typographic ones count, or
    /// where those are 0 too its Windows ones, which have no gap. The
    /// ascender is never negative and the descender never positive, whatever
    /// sign the font gives them, as in HarfBuzz. O(log n + r) per metric.
    pub fn metrics(&self) -> FaceMetrics {
        let face = &self.0.face;
        let vary = |value: i16, tag: &[u8; 4]| self.vary(value, tag);
        let hhea = (face.hhea.ascender, face.hhea.descender, face.hhea.line_gap);
        let typo = face
            .os2
            .and_then(|os2| Some((os2.typo_ascender?, os2.typo_descender?, os2.typo_line_gap?)));
        let windows = face
            .os2
            .and_then(|os2| Some((os2.win_ascent? as i16, os2.win_descent? as i16, 0)));
        let prefers_typo = |os2: Os2| os2.selection & Os2::USE_TYPO_METRICS != 0;
        let chosen = typo
            .filter(|_| face.os2.is_some_and(prefers_typo))
            .unwrap_or(hhea);
        let (ascender, descender, line_gap) = [Some(chosen), typo, windows]
            .into_iter()
            .flatten()
            .find(|&(ascender, descender, _)| (ascender, descender) != (0, 0))
            .unwrap_or(chosen);
        FaceMetrics {
            units_per_em: face.head.units_per_em,
            ascender: self.ascender(ascender),
            descender: self.descender(descender),
            line_gap: vary(line_gap, b"hlgp"),
            x_height: face
                .os2
                .and_then(|os2| os2.x_height)
                .map(|h| vary(h, b"xhgt")),
            cap_height: face
                .os2
                .and_then(|os2| os2.cap_height)
                .map(|h| vary(h, b"cpht")),
        }
    }

    /// The ascender the font gives as `value` at the instance: its
    /// magnitude, as HarfBuzz takes it. O(as [`FaceInstance::vary`]).
    fn ascender(&self, value: i16) -> f32 {
        self.vary(value, b"hasc").abs()
    }

    /// The descender the font gives as `value` at the instance: below the
    /// baseline by its magnitude, as HarfBuzz takes it, since some fonts
    /// give it as a depth. O(as [`FaceInstance::vary`]).
    fn descender(&self, value: i16) -> f32 {
        -self.vary(value, b"hdsc").abs()
    }

    /// The font-wide metric `value`, in font units, moved by `MVAR`'s
    /// delta for `tag` at the instance and clamped to ±[`Self::limit`].
    /// O(log n + r) for n `MVAR` records and r regions.
    fn vary(&self, value: i16, tag: &[u8; 4]) -> f32 {
        let face = &self.0.face;
        let mvar = match self.varied() {
            true => face
                .bytes(&face.tables.mvar)
                .and_then(|t| Mvar::new(t).ok()),
            false => None,
        };
        let delta = mvar.map_or(0.0, |mvar| mvar.delta(Tag::new(tag), &self.0.mvar));
        let limit = self.limit();
        (f32::from(value) + delta).clamp(-limit, limit)
    }

    #[inline(always)]
    fn glyf_source(&self) -> Option<glyf::Source<'_>> {
        let face = &self.0.face;
        let Outlines::Glyf {
            glyf,
            loca,
            long_loca,
        } = &face.outlines
        else {
            return None;
        };
        // The face's bytes once: each reach through `Bytes` matches its
        // kind and may call through `dyn AsRef`.
        let data: &[u8] = &face.data;
        let table = |range: &Option<Range<usize>>| range.clone().map(|range| &data[range]);
        let vmtx = face
            .vhea
            .and_then(|vhea| Some(Metrics::checked(table(&face.tables.vmtx)?, vhea.metrics)));
        let gvar = if self.varied() {
            face.gvar().map(|gvar| gvar.at(&self.0.gvar))
        } else {
            None
        };
        Some(glyf::Source {
            glyf: &data[glyf.clone()],
            loca: Loca::checked(&data[loca.clone()], *long_loca, face.glyph_count),
            hmtx: Metrics::checked(&data[face.tables.hmtx.clone()], face.hhea.metrics),
            vmtx,
            vertical: (face.hhea.ascender, face.hhea.descender),
            gvar,
        })
    }

    /// Draws `glyph` under `transform`, from font units, into `out`, its
    /// CFF stem hints into `hints`, within [`MAX_WORK`] of decoder work.
    /// O(min(w, [`MAX_WORK`])) for the w work units its load would spend.
    #[inline]
    pub fn outline(
        &self,
        glyph: u16,
        transform: Transform,
        scratch: &mut Scratch,
        out: &mut Vec<Command>,
    ) -> Result<()> {
        self.outline_within(glyph, transform, scratch, out, MAX_WORK)
    }

    /// [`FaceInstance::outline`], failing once its decoder work
    /// ([`Scratch::work`]) passes `limit`, for a caller bounding the sum
    /// of many loads, as a colour glyph does. O(min(w, `limit`)).
    pub fn outline_within(
        &self,
        glyph: u16,
        mut transform: Transform,
        scratch: &mut Scratch,
        out: &mut Vec<Command>,
        limit: u64,
    ) -> Result<()> {
        let face = &self.0.face;
        scratch.work = 0;
        if glyph >= face.glyph_count {
            return Err(Error::Malformed("glyph past maxp's count"));
        }
        face.place(glyph, &mut transform);
        let mut pen = Pen::new(out, transform, face.head.units_per_em);
        let mut work = Work::new(limit);
        let drawn = match &face.outlines {
            Outlines::Glyf { .. } => {
                let source = self.glyf_source().expect("glyf face has glyf tables");
                glyf::outline(
                    &source,
                    glyph,
                    &self.0.coords,
                    &mut scratch.glyf,
                    &mut pen,
                    &mut work,
                )
            }
            Outlines::Cff(cff) | Outlines::Cff2(cff) => {
                let data = face
                    .bytes(&face.tables.cff)
                    .expect("a CFF face has its table");
                let store = cff
                    .variation_store(data)
                    .and_then(|store| Store::new(store).ok());
                let source = cff::Source {
                    data,
                    cff,
                    store,
                    scalars: &self.0.cff2,
                };
                cff::outline_into(
                    &source,
                    glyph,
                    &mut scratch.hints,
                    &mut scratch.cff,
                    &mut pen,
                    &mut work,
                )
            }
            Outlines::None => Ok(()),
        };
        scratch.work = work.spent;
        drawn
    }

    /// Grid fitting's metrics of the instance, set up on the first call.
    /// O(b) once for the b bytes of its CFF Private DICTs' alignment zones.
    pub fn fit_globals(&self) -> &Globals {
        self.0.fit.get_or_init(|| {
            let face = &self.0.face;
            let limit = self.limit();
            let blues = match &face.outlines {
                Outlines::Cff(cff) | Outlines::Cff2(cff) => {
                    let table = face
                        .bytes(&face.tables.cff)
                        .expect("a CFF face has its table");
                    (0..cff.fonts.len())
                        .map(|font| {
                            cff.hint_values(table, font, &self.0.cff2)
                                .map(|values| Blues::new(&values, limit))
                                .unwrap_or_default()
                        })
                        .collect()
                }
                _ => Vec::new(),
            };
            Globals::new(face.head.units_per_em, blues)
        })
    }

    /// Grid fitting's zones and standard stem height for `glyph`'s script,
    /// measured when a glyph of it first asks. A reference character past
    /// [`MAX_REFERENCE_WORK`] counts as one the face lacks. O(1) after
    /// [`FaceInstance::fit_globals`] and [`Face::fit_scripts`], and once a
    /// script its reference characters' loads ([`Globals::style`]).
    pub fn fit_style(&self, glyph: u16) -> &fit::Style {
        let (scratch, out) = (&mut Scratch::default(), &mut Vec::new());
        self.fit_style_within(glyph, MAX_REFERENCE_WORK, scratch, out)
    }

    /// [`FaceInstance::fit_style`] with the reference characters loaded
    /// within `left` units of decoder work, each at the end of `out` for as
    /// long as it is read. What `scratch` tells of its last load stays.
    /// O(as for it).
    fn fit_style_within(
        &self,
        glyph: u16,
        mut left: u64,
        scratch: &mut Scratch,
        out: &mut Vec<Command>,
    ) -> &fit::Style {
        let (face, globals, start) = (&self.0.face, self.fit_globals(), out.len());
        let (scripts, work) = (face.fit_scripts(), scratch.work);
        let (hints, mut fit) = (take(&mut scratch.hints), take(&mut scratch.fit));
        let style = globals.style(scripts, scripts.of(glyph), &mut fit, &mut |c, points| {
            let Some(glyph) = face.glyph(c) else {
                return false;
            };
            let limit = left.min(MAX_WORK);
            let loaded = self.outline_within(glyph, IDENTITY, scratch, out, limit);
            left = left.saturating_sub(scratch.work);
            points.load(&out[start..]);
            out.truncate(start);
            loaded.is_ok()
        });
        (scratch.hints, scratch.fit, scratch.work) = (hints, fit, work);
        style
    }

    /// Draws `glyph` in font units into `out` as [`FaceInstance::outline`]
    /// does, grid-fitted under `mode` for `size` device pixels per em:
    /// only y coordinates move, each by at most a pixel at that size. O(p
    /// log s + s log s) for p points and s segments or stems beyond the load,
    /// O(s) more for each `hintmask`, plus what fitting measures of the
    /// instance and its face on the first fitted glyphs
    /// ([`FaceInstance::fit_globals`], [`FaceInstance::fit_style`]).
    pub fn fitted_outline(
        &self,
        glyph: u16,
        size: f32,
        mode: Mode,
        scratch: &mut Scratch,
        out: &mut Vec<Command>,
    ) -> Result<()> {
        let start = out.len();
        self.outline(glyph, IDENTITY, scratch, out)?;
        if mode == Mode::None {
            return Ok(());
        }
        let (face, globals) = (&self.0.face, self.fit_globals());
        let scale = size / globals.units_per_em();
        if out.len() == start {
            scratch.fit.clear();
            return Ok(());
        }
        // Stem hints are in the units of their charstring.
        if let Outlines::Cff(cff) | Outlines::Cff2(cff) = &face.outlines
            && face.matrices.is_empty()
        {
            let table = face
                .bytes(&face.tables.cff)
                .expect("a CFF face has its table");
            let blues = globals.blues(cff.font(table, glyph).unwrap_or(0));
            let (commands, hints) = (&mut out[start..], &mut scratch.hints);
            // The masks count commands from the start of `out`, the fit from
            // `start`.
            let shift = |hints: &mut Hints, by: isize| {
                for (at, _) in &mut hints.masks {
                    *at = at.saturating_add_signed(by);
                }
            };
            shift(hints, -(start as isize));
            let fitted = fit::by_hints(commands, hints, blues, scale, &mut scratch.fit);
            shift(hints, start as isize);
            if fitted {
                return Ok(());
            }
        }
        let (key, script) = (size.to_bits(), face.fit_scripts().of(glyph));
        let instance = Arc::as_ptr(&self.0);
        let kept = scratch.scaled.as_ref().is_some_and(|(of, size, last, _)| {
            std::ptr::eq(of.as_ptr(), instance) && *size == key && *last == script
        });
        if !kept {
            let style = self.fit_style_within(glyph, MAX_REFERENCE_WORK, scratch, out);
            let style = style.scaled(scale);
            scratch.scaled = Some((Arc::downgrade(&self.0), key, script, style));
        }
        let (_, _, _, style) = scratch.scaled.as_ref().expect("set above");
        let (commands, units) = (&mut out[start..], globals.units_per_em());
        fit::by_outline(commands, units, style, scale, &mut scratch.fit);
        Ok(())
    }

    /// Draws `glyph` under `transform` as [`FaceInstance::outline`] does,
    /// grid-fitted under `mode` at `size` device pixels per em before the
    /// transform, which is then that size's. O(as for
    /// [`FaceInstance::fitted_outline`]).
    fn draw(
        &self,
        glyph: u16,
        size: f32,
        mode: Mode,
        transform: Transform,
        scratch: &mut Scratch,
        out: &mut Vec<Command>,
    ) -> Result<()> {
        if mode == Mode::None {
            return self.outline(glyph, transform, scratch, out);
        }
        let start = out.len();
        self.fitted_outline(glyph, size, mode, scratch, out)?;
        let map = |p: Point| apply(&transform, p);
        for command in &mut out[start..] {
            *command = match *command {
                Command::Move(p) => Command::Move(map(p)),
                Command::Line(p) => Command::Line(map(p)),
                Command::Quad(c, p) => Command::Quad(map(c), map(p)),
                Command::Cubic(c0, c1, p) => Command::Cubic(map(c0), map(c1), map(p)),
                Command::Close => Command::Close,
            };
        }
        Ok(())
    }

    /// The extents of the outline of `glyph` in font units, as HarfBuzz
    /// gives them for a glyph it draws from its outline: for a `glyf` glyph
    /// at the default location, its header's bounds with `hmtx`'s left side
    /// bearing; otherwise the bounds of its outline's points but the start
    /// of a contour that draws nothing, rounded outward. A glyph flat in one
    /// axis, as a line is, has a bearing and size of zero there, and a varied
    /// `glyf` glyph then in the other too; an empty glyph has zero in both.
    /// A flat part of an accented CFF glyph counts, where HarfBuzz leaves
    /// it out. A bitmap or colour picture that the glyph draws as does not
    /// count, where HarfBuzz gives its bounds. `None` when the face has no
    /// outlines or the outline fails. O(the outline's points).
    pub fn extents(&self, glyph: u16, scratch: &mut Scratch) -> Option<Extents> {
        scratch.work = 0;
        let face = &self.0.face;
        if glyph >= face.glyph_count || matches!(face.outlines, Outlines::None) {
            return None;
        }
        let glyf = matches!(face.outlines, Outlines::Glyf { .. });
        if glyf && !self.varied() {
            let source = self.glyf_source()?;
            return match crate::tables::glyf::glyph(source.glyf, &source.loca, glyph).ok()? {
                None => Some(Extents::default()),
                Some(header) => {
                    let [x0, y0, x1, y1] = header.bounds.map(i32::from);
                    Some(Extents {
                        x_bearing: i32::from(face.hmtx().bearing(glyph)),
                        y_bearing: y0.max(y1),
                        width: x0.max(x1) - x0.min(x1),
                        height: y0.min(y1) - y0.max(y1),
                    })
                }
            };
        }
        let mut commands = take(&mut scratch.commands);
        commands.clear();
        let loaded = self
            .outline(glyph, IDENTITY, scratch, &mut commands)
            .is_ok();
        let mut bounds = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
        // The start of a contour nothing is drawn from yet.
        let mut start = None;
        for command in &commands {
            let points: &[[f32; 2]] = match command {
                Command::Move(p) => {
                    start = Some(*p);
                    continue;
                }
                Command::Line(p) => std::slice::from_ref(p),
                Command::Quad(a, b) => &[*a, *b],
                Command::Cubic(a, b, c) => &[*a, *b, *c],
                Command::Close => continue,
            };
            for &[x, y] in start.take().iter().chain(points) {
                bounds = [
                    bounds[0].min(x),
                    bounds[1].min(y),
                    bounds[2].max(x),
                    bounds[3].max(y),
                ];
            }
        }
        scratch.commands = commands;
        if !loaded {
            return None;
        }
        let [x0, y0, x1, y1] = bounds;
        let (wide, high) = (x0 < x1, y0 < y1);
        if glyf && !(wide && high) {
            return Some(Extents::default());
        }
        let mut extents = Extents::default();
        if wide {
            extents.x_bearing = x0.floor() as i32;
            extents.width = (x1.ceil() as i32).saturating_sub(extents.x_bearing);
        }
        if high {
            extents.y_bearing = y1.ceil() as i32;
            extents.height = (y0.floor() as i32).saturating_sub(extents.y_bearing);
        }
        Some(extents)
    }

    /// Flattens `glyph` under `transform`, from font units to device
    /// pixels, into `polygons` ([flattening](super::flatten)), failing
    /// with `polygons` as it was when the flattening would sample more
    /// than [`MAX_FLATTENED`] points. O(p + min(s, [`MAX_FLATTENED`])) for
    /// p outline points and s points sampled.
    pub fn polygons(
        &self,
        glyph: u16,
        transform: Transform,
        scratch: &mut Scratch,
        polygons: &mut Polygons,
    ) -> Result<()> {
        let flattened = MAX_FLATTENED;
        self.fitted_polygons(
            glyph,
            0.0,
            Mode::None,
            transform,
            flattened,
            scratch,
            polygons,
        )
    }

    /// [`FaceInstance::polygons`] grid-fitted under `mode` at `size` device
    /// pixels per em before `transform`, which is then that size's, failing
    /// past `limit` points instead. O(p + min(s, `limit`)), plus the
    /// fitting's O(p log p) under [`Mode::Light`].
    #[allow(clippy::too_many_arguments)]
    fn fitted_polygons(
        &self,
        glyph: u16,
        size: f32,
        mode: Mode,
        transform: Transform,
        limit: usize,
        scratch: &mut Scratch,
        polygons: &mut Polygons,
    ) -> Result<()> {
        // An outline past the flattener's coordinate limit is cut from its
        // commands.
        if mode == Mode::None {
            let (face, mut placed) = (&self.0.face, transform);
            face.place(glyph, &mut placed);
            if let Some(map) = FlattenMap::new(placed, face.head.units_per_em) {
                return self.outline_flatten(glyph, map, limit, scratch, polygons);
            }
        }
        let mut commands = take(&mut scratch.commands);
        commands.clear();
        let mut drawn = self.draw(glyph, size, mode, transform, scratch, &mut commands);
        let (points, ends) = (polygons.points.len(), polygons.ends.len());
        if drawn.is_ok() && flatten::flatten_within(&commands, polygons, limit).is_none() {
            polygons.points.truncate(points);
            polygons.ends.truncate(ends);
            drawn = Err(Error::Limit("flattened points"));
        }
        scratch.commands = commands;
        drawn
    }

    /// Streams `glyph`'s unfitted outline under `map` directly into
    /// `polygons` within [`MAX_WORK`] and `limit` flattened points, skipping
    /// the intermediate [`Command`] buffer. O(p + min(s, `limit`)) for p
    /// outline points and s points sampled.
    fn outline_flatten(
        &self,
        glyph: u16,
        map: FlattenMap,
        limit: usize,
        scratch: &mut Scratch,
        polygons: &mut Polygons,
    ) -> Result<()> {
        let face = &self.0.face;
        scratch.work = 0;
        if glyph >= face.glyph_count {
            return Err(Error::Malformed("glyph past maxp's count"));
        }
        let (points, ends) = (polygons.points.len(), polygons.ends.len());
        let mut work = Work::new(MAX_WORK);
        let (drawn, finished) = match &face.outlines {
            Outlines::Glyf { .. } => {
                let source = self.glyf_source().expect("glyf face has glyf tables");
                glyf::outline_flatten(
                    &source,
                    glyph,
                    &self.0.coords,
                    &mut scratch.glyf,
                    map,
                    polygons,
                    limit,
                    &mut work,
                )
            }
            Outlines::Cff(cff) | Outlines::Cff2(cff) => {
                let data = face
                    .bytes(&face.tables.cff)
                    .expect("a CFF face has its table");
                let store = cff
                    .variation_store(data)
                    .and_then(|store| Store::new(store).ok());
                let source = cff::Source {
                    data,
                    cff,
                    store,
                    scalars: &self.0.cff2,
                };
                cff::outline_flatten(
                    &source,
                    glyph,
                    &mut scratch.hints,
                    &mut scratch.cff,
                    map,
                    polygons,
                    limit,
                    &mut work,
                )
            }
            Outlines::None => (Ok(()), Some(0)),
        };
        scratch.work = work.spent;
        let drawn = drawn.and_then(|()| {
            let within = finished.ok_or(Error::Limit("flattened points"));
            within.map(|_| ())
        });
        if drawn.is_err() {
            polygons.points.truncate(points);
            polygons.ends.truncate(ends);
        }
        drawn
    }

    /// The coverage lines of `glyph` at `size` device pixels per em, its
    /// pen at `phase` device pixels right of and below a whole pixel,
    /// appended to `lines`, relative to its raster's corner and four times
    /// as large when the entry supersamples, grid-fitted under `mode`
    /// before the phase offset, so a vertical phase other than 0, as text
    /// at a fractional vertical position takes, moves the fitted edges off
    /// the grid by it; `None` when it covers no pixel or its raster passes
    /// 2²⁰ px a side. A glyph whose outline fails, whose flattening passes
    /// [`max_flattened`] points at `size`, or whose fill would pass
    /// [`max_fill`] at `size` ([`strips::fill_work`], counted before any of
    /// its jobs runs) draws the face's `.notdef`, the failure logged once
    /// per face, and nothing when `.notdef` fails too. O(p log p + s + k log
    /// k + min(f, l)) for p outline points, s ≤ [`max_flattened`] points
    /// sampled, k of them extrema of their contours, the fill's f units of
    /// work, and its limit l.
    pub fn raster(
        &self,
        glyph: u16,
        size: f32,
        phase: [f32; 2],
        mode: Mode,
        scratch: &mut Scratch,
        lines: &mut Vec<Line>,
    ) -> Option<GlyphRaster> {
        let transform = self.placed(size, phase, false);
        self.raster_under(glyph, size, transform, mode, scratch, lines)
    }

    /// [`FaceInstance::raster`] of the glyph turned a quarter clockwise about
    /// its pen, as a Latin word in a vertical line is: what lies above the
    /// pen lies right of it. O(as for it).
    pub fn turned_raster(
        &self,
        glyph: u16,
        size: f32,
        phase: [f32; 2],
        mode: Mode,
        scratch: &mut Scratch,
        lines: &mut Vec<Line>,
    ) -> Option<GlyphRaster> {
        let transform = self.placed(size, phase, true);
        self.raster_under(glyph, size, transform, mode, scratch, lines)
    }

    /// The transform from font units to device pixels at `size` pixels per
    /// em, the pen at (`x`, `y`), where `turned` a quarter clockwise about it.
    /// O(1).
    pub(crate) fn placed(&self, size: f32, [x, y]: [f32; 2], turned: bool) -> Transform {
        let scale = size / f32::from(self.0.face.head.units_per_em);
        match turned {
            true => [0.0, scale, scale, 0.0, x, y],
            false => [scale, 0.0, 0.0, -scale, x, y],
        }
    }

    /// [`FaceInstance::raster`] under `transform`, from font units to device
    /// pixels at `size` ([`FaceInstance::placed`]). O(as for it).
    fn raster_under(
        &self,
        glyph: u16,
        size: f32,
        transform: Transform,
        mode: Mode,
        scratch: &mut Scratch,
        lines: &mut Vec<Line>,
    ) -> Option<GlyphRaster> {
        match self.raster_lines(glyph, size, transform, mode, scratch, lines) {
            Err(_) if glyph != 0 => self
                .raster_lines(0, size, transform, mode, scratch, lines)
                .unwrap_or(None),
            drawn => drawn.unwrap_or(None),
        }
    }

    /// [`FaceInstance::raster_under`] of `glyph` alone: an error, logged once
    /// per face, with `lines` as it was, where that draws `.notdef` in its
    /// place. O(as for [`FaceInstance::raster`]).
    pub(crate) fn raster_lines(
        &self,
        glyph: u16,
        size: f32,
        transform: Transform,
        mode: Mode,
        scratch: &mut Scratch,
        lines: &mut Vec<Line>,
    ) -> Result<Option<GlyphRaster>> {
        let start = lines.len();
        scratch.tiling.clear();
        let mut polygons = take(&mut scratch.polygons);
        polygons.clear();
        let flattened = max_flattened(size);
        let drawn = self.fitted_polygons(
            glyph,
            size,
            mode,
            transform,
            flattened,
            scratch,
            &mut polygons,
        );
        let drawn = drawn.and_then(|()| Self::fill(&polygons, size, scratch, lines));
        scratch.polygons = polygons;
        drawn.inspect_err(|&error| {
            lines.truncate(start);
            self.0.face.log_once(glyph, error);
        })
    }

    /// The coverage lines and raster of `polygons`, the flattening of an
    /// outline at `size` px per em, the lines appended to `lines`; an error
    /// when filling them would pass [`max_fill`], or walking them
    /// [`raster::max_work`], which `scratch` counts for a raster larger than
    /// an atlas entry. O(s + k log k + min(f, l)) for s points, k of them
    /// extrema of their contours, the fill's f units of work, and the limit
    /// l.
    fn fill(
        polygons: &Polygons,
        size: f32,
        scratch: &mut Scratch,
        lines: &mut Vec<Line>,
    ) -> Result<Option<GlyphRaster>> {
        let Some([x0, y0, x1, y1]) = polygons.bounds() else {
            return Ok(None);
        };
        let (left, top) = (x0.div_euclid(UNIT), y0.div_euclid(UNIT));
        let (right, bottom) = (-(-x1).div_euclid(UNIT), -(-y1).div_euclid(UNIT));
        // A raster past 2²⁰ px a side draws nothing; within it,
        // supersampled lines stay within 32 bits.
        if right <= left || bottom <= top || right - left > MAX_RASTER || bottom - top > MAX_RASTER
        {
            return Ok(None);
        }
        let raster = Raster {
            x: left,
            y: top,
            width: (right - left) as u32,
            height: (bottom - top) as u32,
        };
        let (overlap, _) = scratch.sweep.overlaps(polygons, u64::MAX);
        let factor = if overlap { SUPERSAMPLE as i32 } else { 1 };
        let start = lines.len();
        let over = Error::Limit("fill work");
        let walks = raster::max_work(size);
        let walked = polygons
            .lines_within([left * UNIT, top * UNIT], factor, lines, walks)
            .ok_or(over)?;
        let filled = strips::fill_work(
            &lines[start..],
            raster.width,
            raster.height,
            overlap,
            FillRule::NonZero,
            &mut scratch.tiling,
        );
        if walked + filled > max_fill(size) {
            scratch.tiling = Tiling::default();
            return Err(over);
        }
        Ok(Some(GlyphRaster { raster, overlap }))
    }
}

impl PartialEq for FaceInstance {
    fn eq(&self, other: &FaceInstance) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
            || (self.0.face.id == other.0.face.id && self.0.coords == other.0.coords)
    }
}

impl Eq for FaceInstance {}

impl Hash for FaceInstance {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.0.hash);
    }
}

impl fmt::Debug for FaceInstance {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FaceInstance")
            .field("face", &self.0.face.id)
            .field("coords", &self.0.coords)
            .finish()
    }
}

#[cfg(test)]
pub mod tests {
    use super::super::outline::glyf::tests::{composite, simple_glyph, tables};
    use super::super::tables::tests::{Bytes, sfnt};
    use super::*;

    /// A face of upem 1.000: an empty `.notdef`, a square, a composite of
    /// two overlapping squares, and one of two squares apart, mapped from
    /// 'A', 'B', and 'C'.
    fn font() -> Vec<u8> {
        let xy = 0x0002;
        font_of(&[
            vec![],
            square(),
            composite(&[(1, xy, [0, 0], vec![]), (1, xy, [500, 500], vec![])]),
            composite(&[(1, xy, [0, 0], vec![]), (1, xy, [2000, 0], vec![])]),
        ])
    }

    /// A square from (0, 0) to (1.000, 1.000).
    pub(super) fn square() -> Vec<u8> {
        simple_glyph(
            &[vec![
                (0, 0, true),
                (0, 1000, true),
                (1000, 1000, true),
                (1000, 0, true),
            ]],
            false,
        )
    }

    /// A face of upem 1.000 holding `glyphs`, glyphs 1 to 3 mapped from
    /// 'A', 'B', and 'C'.
    fn font_of(glyphs: &[Vec<u8>]) -> Vec<u8> {
        font_with(glyphs, Vec::new())
    }

    /// [`font_of`], with the tables `extra` besides or in place of its own.
    pub(super) fn font_with(glyphs: &[Vec<u8>], extra: Vec<(&[u8; 4], Vec<u8>)>) -> Vec<u8> {
        let count = glyphs.len() as u16;
        let (glyf, loca, hmtx) = tables(glyphs);
        let mut head = Bytes::default();
        head.u32(0x0001_0000)
            .u32(0)
            .u32(0)
            .u32(0x5f0f_3cf5)
            .u16(0)
            .u16(1000);
        head.bytes(&[0; 16])
            .i16(0)
            .i16(0)
            .i16(1000)
            .i16(1000)
            .u16(0)
            .u16(8)
            .i16(2)
            .i16(0)
            .i16(0);
        let mut hhea = Bytes::default();
        hhea.u32(0x0001_0000)
            .i16(800)
            .i16(-200)
            .i16(90)
            .bytes(&[0; 24])
            .u16(count);
        let mut maxp = Bytes::default();
        maxp.u32(0x0000_5000).u16(count);
        let mut cmap = Bytes::default();
        cmap.u16(0).u16(1).u16(3).u16(1).u32(12);
        cmap.u16(6)
            .u16(16)
            .u16(0)
            .u16(0x41)
            .u16(3)
            .u16(1)
            .u16(2)
            .u16(3);
        let mut tables = vec![
            (b"cmap", cmap.0),
            (b"glyf", glyf),
            (b"head", head.0),
            (b"hhea", hhea.0),
            (b"hmtx", hmtx),
            (b"loca", loca),
            (b"maxp", maxp.0),
        ];
        tables.retain(|(tag, _)| extra.iter().all(|(other, _)| tag != other));
        tables.extend(extra);
        tables.sort_by_key(|&(tag, _)| *tag);
        sfnt(0x0001_0000, &tables)
    }

    /// An `fvar` of one axis, wght, from 100 to 900 at 400.
    pub fn wght_fvar() -> Vec<u8> {
        let mut fvar = Bytes::default();
        fvar.u32(0x0001_0000)
            .u16(16)
            .u16(2)
            .u16(1)
            .u16(20)
            .u16(0)
            .u16(8);
        fvar.tag(b"wght")
            .i32(100 << 16)
            .i32(400 << 16)
            .i32(900 << 16);
        fvar.u16(0).u16(256);
        fvar.0
    }

    /// A `gvar` for [`wght_fvar`], a `.notdef`, and a square, which it moves
    /// as [`moving`] does.
    fn gvar_moving(by: [i16; 8], vertical: bool) -> Vec<u8> {
        gvar(&[vec![], moving(by, vertical)])
    }

    /// A glyph's `gvar` data of one tuple, peak 1 on the axis, which moves
    /// its points and 4 phantom points, N in all, by `by` along x, or y when
    /// `vertical`.
    pub fn moving<const N: usize>(by: [i16; N], vertical: bool) -> Vec<u8> {
        let run = N as u8 - 1;
        // Deltas as words on one axis, zero on the other.
        let mut deltas = Bytes::default();
        deltas
            .u16(1)
            .u16(10)
            .u16(2 + 2 * N as u16)
            .u16(0x8000)
            .i16(0x4000);
        if vertical {
            deltas.u8(0x80 | run);
        }
        deltas.u8(0x40 | run);
        for delta in by {
            deltas.i16(delta);
        }
        if !vertical {
            deltas.u8(0x80 | run);
        }
        deltas.0
    }

    /// A `gvar` of one axis, each glyph's data in turn, each of an even
    /// length.
    pub fn gvar(glyphs: &[Vec<u8>]) -> Vec<u8> {
        let array_at = 22 + 2 * glyphs.len() as u32;
        let mut gvar = Bytes::default();
        gvar.u16(1).u16(0).u16(1).u16(0).u32(array_at);
        gvar.u16(glyphs.len() as u16).u16(0).u32(array_at);
        let mut end = 0;
        gvar.u16(0);
        for glyph in glyphs {
            end += glyph.len();
            gvar.u16((end / 2) as u16);
        }
        gvar.bytes(&glyphs.concat());
        gvar.0
    }

    /// A face of the square glyph 1 with a wght axis from 100 to 900 at
    /// 400, whose `gvar` moves the square's 4 points and 4 phantom points
    /// by `x` at 900.
    fn varied_square(x: [i16; 8]) -> Arc<Face> {
        let tables = vec![(b"fvar", wght_fvar()), (b"gvar", gvar_moving(x, false))];
        let data = font_with(&[vec![], square()], tables);
        Arc::new(Face::parse(Cow::Owned(data), 0).unwrap())
    }

    #[test]
    fn varied_extents_are_rounded_outward() {
        // The square half a unit further right.
        let face = varied_square([1, 1, 1, 1, 0, 0, 0, 0]);
        let instance = FaceInstance::new(face, &[(Tag::new(b"wght"), 650.0)]);
        let extents = instance.extents(1, &mut Scratch::default()).unwrap();
        let whole = Extents {
            x_bearing: 0,
            y_bearing: 1000,
            width: 1001,
            height: -1000,
        };
        assert_eq!(extents, whole);
    }

    #[test]
    fn varied_advances_stop_at_zero() {
        // The square's right phantom point moves 1.000 units left at 900:
        // its 500 advance goes to −500, which HarfBuzz gives as 0.
        let face = varied_square([0, 0, 0, 0, 0, -1000, 0, 0]);
        let at = |weight: f32| {
            FaceInstance::new(face.clone(), &[(Tag::new(b"wght"), weight)])
                .advance(1, &mut Scratch::default())
        };
        assert_eq!(at(400.0), 500.0);
        assert_eq!(at(525.0), 250.0);
        assert_eq!(at(650.0), 0.0);
        assert_eq!(at(900.0), 0.0);
    }

    #[test]
    fn a_glyph_wider_than_16_em_advances_and_draws_whole() {
        // Glyph 1 is 50 hyphens joined, from 50 to 23.500 units of its
        // advance of 23.550, both 100 units longer at 900.
        let hyphens = [(50, 300), (50, 400), (23_500, 400), (23_500, 300)];
        let hyphens = simple_glyph(&[hyphens.map(|(x, y)| (x, y, true)).to_vec()], false);
        let mut hmtx = Bytes::default();
        hmtx.u16(500).i16(0).u16(23_550).i16(50);
        let tables = vec![
            (b"fvar", wght_fvar()),
            (b"gvar", gvar_moving([0, 0, 100, 100, 0, 100, 0, 0], false)),
            (b"hmtx", hmtx.0),
        ];
        let data = font_with(&[vec![], hyphens], tables);
        let face = Arc::new(Face::parse(Cow::Owned(data), 0).unwrap());
        for (weight, longer) in [(400.0, 0.0), (900.0, 100.0)] {
            let instance = FaceInstance::new(face.clone(), &[(Tag::new(b"wght"), weight)]);
            let (mut scratch, mut drawn) = (Scratch::default(), Vec::new());
            assert_eq!(instance.advance(1, &mut scratch), 23_550.0 + longer);
            instance
                .outline(1, IDENTITY, &mut scratch, &mut drawn)
                .unwrap();
            assert!(drawn.contains(&Command::Line([23_500.0 + longer, 300.0])));
        }
    }

    #[test]
    fn varied_advances_without_hvar_and_gvar_are_hmtx_s() {
        // A square, one without its contours' ends, and a composite that
        // names the first for its metrics. HarfBuzz 15.2.0 gives the same.
        let mut hmtx = Bytes::default();
        for advance in [600, 610, 620, 630] {
            hmtx.u16(advance).i16(0);
        }
        let glyphs = [
            vec![],
            square(),
            square()[..10].to_vec(),
            composite(&[(1, 0x0202, [0, 0], vec![])]),
        ];
        let tables = vec![(b"fvar", wght_fvar()), (b"hmtx", hmtx.0)];
        let face = Face::parse(Cow::Owned(font_with(&glyphs, tables)), 0).unwrap();
        let instance = FaceInstance::new(Arc::new(face), &[(Tag::new(b"wght"), 900.0)]);
        let mut scratch = Scratch::default();
        let advances = [0, 1, 2, 3].map(|glyph| instance.advance(glyph, &mut scratch));
        assert_eq!(advances, [600.0, 610.0, 620.0, 630.0]);
    }

    #[test]
    fn varied_advances_of_malformed_glyphs_are_harfbuzz_s() {
        // Each glyph advances 600 units, and glyph 1's right phantom point
        // moves 40 at 900.
        let whole = square();
        let part = |glyph: u16, flags: u16| composite(&[(glyph, flags, [0, 0], vec![])]);
        let mut cut_deltas = moving([0, 0, 0, 0, 0, 40, 0, 0], false);
        cut_deltas[5] = 17;
        let glyphs = [
            vec![],
            // Without its points' flags.
            whole[..14].to_vec(),
            // Its metrics glyph 1's, then a glyph past `maxp`'s count.
            composite(&[(1, 0x0202, [0, 0], vec![]), (99, 0x0002, [0, 0], vec![])]),
            // Glyph 1's metrics, then a record that is not there.
            part(1, 0x0222),
            // The metrics of a glyph past `maxp`'s count.
            part(99, 0x0202),
            // Without its contours' ends.
            whole[..10].to_vec(),
            // Shorter than its header.
            whole[..6].to_vec(),
            // Whole, its tuple's y deltas cut off.
            whole.clone(),
            // Whole, its shared point numbers cut off.
            whole.clone(),
            // Past the end of `glyf`.
            whole.clone(),
        ];
        let (mut glyf, ..) = tables(&glyphs);
        glyf.truncate(glyf.len() - 2);
        let mut hmtx = Bytes::default();
        for _ in &glyphs {
            hmtx.u16(600).i16(0);
        }
        let mut deltas = vec![vec![]; glyphs.len()];
        deltas[1] = moving([0, 0, 0, 0, 0, 40, 0, 0], false);
        deltas[7] = cut_deltas;
        deltas[8] = vec![0x80, 1, 0, 4];
        let data = font_with(
            &glyphs,
            vec![
                (b"fvar", wght_fvar()),
                (b"glyf", glyf),
                (b"gvar", gvar(&deltas)),
                (b"hmtx", hmtx.0),
            ],
        );
        let face = Arc::new(Face::parse(Cow::Owned(data), 0).unwrap());
        let mut scratch = Scratch::default();
        let varied = FaceInstance::new(face.clone(), &[(Tag::new(b"wght"), 900.0)]);
        // Only the glyph without its shared point numbers draws, unmoved.
        let still = varied.extents(8, &mut scratch).unwrap();
        assert_eq!((still.x_bearing, still.width), (0, 1000));
        for glyph in (1..glyphs.len() as u16).filter(|&glyph| glyph != 8) {
            assert_eq!(varied.extents(glyph, &mut scratch), None, "glyph {glyph}");
        }
        // As HarfBuzz 15.2.0 gives them.
        let mut advances = |instance: &FaceInstance| -> Vec<f32> {
            (0..glyphs.len() as u16)
                .map(|glyph| instance.advance(glyph, &mut scratch))
                .collect()
        };
        assert_eq!(
            advances(&varied),
            [
                600.0, 640.0, 640.0, 640.0, 0.0, 500.0, 600.0, 500.0, 600.0, 0.0
            ]
        );
        let default = FaceInstance::new(face, &[]);
        assert_eq!(advances(&default), [600.0; 10]);
    }

    /// The advance at 900 of glyph 1, a square of 600 units whose data in
    /// `gvar` is `deltas`, and whether it has extents.
    fn advances_and_draws(deltas: Vec<u8>) -> (f32, bool) {
        let mut hmtx = Bytes::default();
        hmtx.u16(600).i16(0).u16(600).i16(0);
        let tables = vec![
            (b"fvar", wght_fvar()),
            (b"gvar", gvar(&[vec![], deltas])),
            (b"hmtx", hmtx.0),
        ];
        let face = Face::parse(Cow::Owned(font_with(&[vec![], square()], tables)), 0).unwrap();
        let instance = FaceInstance::new(Arc::new(face), &[(Tag::new(b"wght"), 900.0)]);
        let mut scratch = Scratch::default();
        let extents = instance.extents(1, &mut scratch).is_some();
        (instance.advance(1, &mut scratch), extents)
    }

    #[test]
    fn variations_keep_the_tuples_before_one_that_is_not_there() {
        // The first tuple moves the right phantom point by 40.
        let first = moving([0, 0, 0, 0, 0, 40, 0, 0], false);
        let claiming = |count: u16| [&count.to_be_bytes(), &first[2..]].concat();
        // A second header, its data `size` bytes past the first's, of
        // which there are none, its peak at `peak` on the axis or the
        // shared tuple 5 of none.
        let with = |size: u16, flags: u16, peak: i16| {
            let mut data = Bytes::default();
            data.u16(2).u16(16).bytes(&first[4..10]);
            data.u16(size).u16(flags).i16(peak).bytes(&first[10..]);
            data.0
        };
        // As HarfBuzz 15.2.0 gives them. Past the first header lie its
        // deltas, which name a shared tuple where there is none, and then
        // nothing.
        assert_eq!(advances_and_draws(claiming(2)), (640.0, true));
        assert_eq!(advances_and_draws(claiming(4095)), (640.0, true));
        assert_eq!(advances_and_draws(with(18, 5, 0)), (640.0, true));
        // A tuple that does not apply is not read, and one that does fails.
        assert_eq!(advances_and_draws(with(18, 0x8000, -0x4000)), (640.0, true));
        assert_eq!(advances_and_draws(with(18, 0x8000, 0x4000)), (500.0, false));
    }

    #[test]
    fn metrics_composites_need_their_own_variations() {
        // Glyphs 2 to 4 take glyph 1's metrics, 40 units wider at 900.
        // Their own tuple moves nothing; glyph 3's y deltas are cut off,
        // and glyph 4 claims shared point numbers and has none.
        let composite = composite(&[(1, 0x0202, [0, 0], vec![])]);
        let glyphs = [
            vec![],
            square(),
            composite.clone(),
            composite.clone(),
            composite,
        ];
        let own = |size: u16| {
            let mut data = Bytes::default();
            data.u16(1).u16(10).u16(size).u16(0x8000).i16(0x4000);
            data.u8(0x84).u8(0x84);
            data.0
        };
        let deltas = [
            vec![],
            moving([0, 0, 0, 0, 0, 40, 0, 0], false),
            own(2),
            own(1),
            vec![0x80, 1, 0, 4],
        ];
        let tables = vec![(b"fvar", wght_fvar()), (b"gvar", gvar(&deltas))];
        let face = Face::parse(Cow::Owned(font_with(&glyphs, tables)), 0).unwrap();
        let instance = FaceInstance::new(Arc::new(face), &[(Tag::new(b"wght"), 900.0)]);
        let mut scratch = Scratch::default();
        // As HarfBuzz 15.2.0 gives them, half an em for glyph 3.
        let advances = [1, 2, 3, 4].map(|glyph| instance.advance(glyph, &mut scratch));
        assert_eq!(advances, [540.0, 540.0, 500.0, 540.0]);
    }

    #[test]
    fn a_face_without_an_ascender_and_a_descender_takes_those_of_os2() {
        let metrics = |own: [i16; 3], typo: [i16; 3], windows: [u16; 2], selection: u16| {
            let mut hhea = Bytes::default();
            hhea.u32(0x0001_0000);
            for value in own {
                hhea.i16(value);
            }
            hhea.bytes(&[0; 24]).u16(2);
            let mut os2 = Bytes::default();
            os2.u16(0).i16(500).u16(400).u16(5).bytes(&[0; 54]);
            os2.u16(selection).u16(0).u16(0);
            for value in typo {
                os2.i16(value);
            }
            for value in windows {
                os2.u16(value);
            }
            let tables = vec![(b"hhea", hhea.0), (b"OS/2", os2.0)];
            let metrics = instance(font_with(&[vec![], square()], tables)).metrics();
            (metrics.ascender, metrics.descender, metrics.line_gap)
        };
        let (own, typo, windows) = ([700, -300, 10], [800, -200, 20], [900, 100]);
        let (none, flag) = ([0, 0, 30], Os2::USE_TYPO_METRICS);
        assert_eq!(metrics(own, typo, windows, 0), (700.0, -300.0, 10.0));
        assert_eq!(metrics(none, typo, windows, 0), (800.0, -200.0, 20.0));
        assert_eq!(metrics(none, none, windows, 0), (900.0, -100.0, 0.0));
        assert_eq!(metrics(own, none, windows, flag), (900.0, -100.0, 0.0));
        // One of the two alone counts, and without any the gap stays.
        assert_eq!(metrics([0, -1, 0], typo, windows, 0), (0.0, -1.0, 0.0));
        assert_eq!(metrics(none, none, [0, 0], 0), (0.0, 0.0, 30.0));
    }

    #[test]
    fn ascenders_rise_and_descenders_fall_whatever_their_sign() {
        // An ascender of −800, a descender of 200, and OS/2's typographic
        // 880 and 120 in a Japanese face. HarfBuzz 15.2.0 gives an
        // ascender's magnitude, and the negative of a descender's.
        let mut hhea = Bytes::default();
        hhea.u32(0x0001_0000)
            .i16(-800)
            .i16(200)
            .i16(-90)
            .bytes(&[0; 24])
            .u16(2);
        let os2 = |selection: u16| {
            let mut os2 = Bytes::default();
            os2.u16(1).i16(500).u16(400).u16(5).bytes(&[0; 54]);
            os2.u16(selection).u16(0).u16(0);
            os2.i16(880).i16(120).i16(0).u16(880).u16(120);
            os2.u32(1 << 17).u32(0);
            os2.0
        };
        let face = |selection: u16| {
            let tables = vec![(b"hhea", hhea.0.clone()), (b"OS/2", os2(selection))];
            instance(font_with(&[vec![], square()], tables))
        };
        let metrics = |selection: u16| {
            let metrics = face(selection).metrics();
            (metrics.ascender, metrics.descender, metrics.line_gap)
        };
        assert_eq!(metrics(0), (800.0, -200.0, -90.0));
        assert_eq!(metrics(Os2::USE_TYPO_METRICS), (880.0, -120.0, 0.0));
        // The ideographic em box takes the same descender.
        let baselines = face(0).baselines(Script::Han, 1000.0);
        assert_eq!(baselines.get(Baseline::IdeographicUnder), Some(-120.0));
    }

    #[test]
    fn a_scripts_reference_characters_load_once_each_within_their_limit() {
        // Every character from '0' to 'z' maps to one glyph. Latin's 32
        // reference characters load in order: '0', which no zone has, 10
        // capitals, the first in both zones of theirs, 'b' for the
        // ascenders, 'c' for both zones of small letters, and at the 17th
        // 'g' for the descenders.
        let mut cmap = Bytes::default();
        cmap.u16(0).u16(1).u16(3).u16(1).u32(12);
        let count = u16::from(b'z' - b'0') + 1;
        cmap.u16(6).u16(10 + 2 * count).u16(0);
        cmap.u16(u16::from(b'0')).u16(count);
        for _ in 0..count {
            cmap.u16(1);
        }
        let face = instance(font_with(&[vec![], square()], vec![(b"cmap", cmap.0)]));
        let mut scratch = Scratch::default();
        face.outline(1, IDENTITY, &mut scratch, &mut Vec::new())
            .unwrap();
        let load = scratch.work();
        assert_eq!(face.fit_style(1).zones.len(), 6);
        for (loads, zones) in [(17, 6), (16, 5), (13, 5), (12, 3), (11, 2), (2, 2), (1, 0)] {
            let face = FaceInstance::new(face.face().clone(), &[]);
            let style = face.fit_style_within(1, loads * load, &mut scratch, &mut Vec::new());
            assert_eq!(style.zones.len(), zones, "{loads} loads");
        }
    }

    #[test]
    fn phantom_points_past_their_limit_give_half_an_em_read_once() {
        // Glyph 1 a contour of 40.000 points, and glyphs 2 to 16 each the
        // glyph before as a component, so loading glyph 16 moves each
        // point 15 times. Glyphs 17 and 18 claim as many points, and 50 and
        // 56 tuples list them all, unmoved.
        let points: Vec<(i16, i16, bool)> = (0..40_000)
            .map(|i| ((i % 1000) as i16, (i / 1000) as i16, true))
            .collect();
        let mut glyphs = vec![vec![], simple_glyph(&[points], false)];
        for glyph in 1..16 {
            glyphs.push(composite(&[(glyph, 0x0002, [0, 0], vec![])]));
        }
        let mut claims = Bytes::default();
        claims.i16(1).bytes(&[0; 8]).u16(39_999).u16(0);
        glyphs.extend([claims.0.clone(), claims.0]);
        let (runs, last) = (40_004 / 64, 40_004 % 64);
        let mut zeros = vec![0xbf; runs];
        zeros.push(0x80 | (last - 1) as u8);
        let listing = |count: u16| {
            let mut tuples = Bytes::default();
            tuples.u16(count).u16(4 + count * 6);
            for _ in 0..count {
                tuples.u16(2 * zeros.len() as u16).u16(0x8000).i16(0x4000);
            }
            for _ in 0..2 * count {
                tuples.bytes(&zeros);
            }
            tuples.0
        };
        let mut deltas = vec![vec![]; 17];
        deltas.extend([listing(50), listing(56)]);
        // Reading them takes a visit, and of each tuple an axis, the 8 units
        // of applying one, its 4 phantom points, and the runs.
        let read = |count: u64| 1 + count * (1 + 8 + 4 + 2 * zeros.len() as u64);
        assert!(read(50) <= MAX_PHANTOM_WORK && read(56) > MAX_PHANTOM_WORK);
        let tables = vec![(b"fvar", wght_fvar()), (b"gvar", gvar(&deltas))];
        let face = Arc::new(Face::parse(Cow::Owned(font_with(&glyphs, tables)), 0).unwrap());
        let instance = FaceInstance::new(face.clone(), &[(Tag::new(b"wght"), 900.0)]);
        let mut scratch = Scratch::default();
        // An outline load past that limit does not keep a glyph from its
        // advance, which reads its phantom points alone.
        assert!(instance.extents(16, &mut scratch).is_some());
        assert!(scratch.work() > MAX_PHANTOM_WORK);
        let advance = f32::from(face.hmtx().advance(16));
        let advances = [16, 17, 18].map(|glyph| instance.advance(glyph, &mut scratch));
        assert_eq!(advances, [advance, advance, 500.0]);
        // Each is kept, so that the next call reads nothing.
        let kept = instance.0.deltas.get().unwrap();
        for (glyph, given) in [16, 17, 18].into_iter().zip(advances) {
            assert_eq!(advance + kept.get(glyph, || unreachable!()), given);
        }
    }

    #[test]
    fn a_load_as_heavy_as_a_real_one_draws() {
        // Glyph 1 a contour of 65.000 points, glyphs 2 to 15 each the glyph
        // before as a component, and glyph 16 three of the last, so loading
        // it moves each of its 195.000 points 15 times.
        let points: Vec<(i16, i16, bool)> = (0..65_000)
            .map(|i| ((i % 1000) as i16, (i / 1000) as i16, true))
            .collect();
        let part = |glyph, y| (glyph, 0x0002, [0, y], vec![]);
        let mut glyphs = vec![vec![], simple_glyph(&[points], false)];
        for glyph in 1..15 {
            glyphs.push(composite(&[part(glyph, 0)]));
        }
        glyphs.push(composite(&[part(15, 0), part(15, 100), part(15, 200)]));
        let instance = instance(font_of(&glyphs));
        let (mut scratch, mut lines) = (Scratch::default(), Vec::new());
        let drawn = instance.raster(16, 64.0, [0.0; 2], Mode::None, &mut scratch, &mut lines);
        // Not .notdef, which is empty.
        assert!(drawn.is_some());
        // More than Handjet's glyph 1554 takes at `wght` 100, `ELGR` 1,35,
        // and `ELSH` 15,5.
        assert!(scratch.work() > 3_083_041);
    }

    fn instance(data: Vec<u8>) -> FaceInstance {
        FaceInstance::new(Arc::new(Face::parse(Cow::Owned(data), 0).unwrap()), &[])
    }

    /// The bearings, width, and height of `glyph`'s extents.
    fn extents(face: &FaceInstance, glyph: u16) -> [i32; 4] {
        let extents = face.extents(glyph, &mut Scratch::default()).unwrap();
        [
            extents.x_bearing,
            extents.y_bearing,
            extents.width,
            extents.height,
        ]
    }

    #[test]
    fn a_truetype_subset_opens_without_the_tables_pdf_leaves_out() {
        let mut data = font();
        let face = Face::parse(data.clone().into(), 0).unwrap();
        let mut found = Vec::new();
        face.characters(|c, glyph| found.push((c, glyph)));
        assert_eq!(found, [('A', 1), ('B', 2), ('C', 3)]);
        let map = face.cmap_subtable(3, 1).unwrap();
        assert_eq!((map.glyph(0x42), map.glyph(0x44)), (Some(2), None));
        assert!(face.cmap_subtable(1, 0).is_none());
        // No `cmap`, and none of `name`, `OS/2`, and `post`.
        let at = data.windows(4).position(|tag| tag == b"cmap").unwrap();
        data[at..at + 4].copy_from_slice(b"none");
        let face = Face::parse(data.into(), 0).unwrap();
        assert_eq!((face.glyph('A'), face.name(1)), (None, None));
        assert!(face.cmap_subtable(3, 1).is_none() && face.glyph_names().is_none());
        assert!(face.encoding().is_none() && face.cids().is_none());
        face.characters(|c, _| panic!("{c}"));
        let square = extents(&FaceInstance::new(Arc::new(face), &[]), 1);
        assert_eq!(square, [0, 1000, 1000, -1000]);
    }

    #[test]
    fn a_face_has_no_more_glyphs_than_its_loca_has_room_for() {
        let glyphs = [vec![], square(), square(), square()];
        let short = |length: usize| {
            let (_, mut loca, _) = tables(&glyphs);
            loca.truncate(length);
            Face::parse(font_with(&glyphs, vec![(b"loca", loca)]).into(), 0)
        };
        let face = short(7).unwrap();
        assert_eq!(face.glyph_count, 2);
        assert_eq!((face.glyph('A'), face.glyph('B')), (Some(1), None));
        assert!(short(1).is_err());
    }

    #[test]
    fn a_face_without_outlines_gives_no_extents() {
        // A CFF font whose table directory names no `CFF `.
        let mut data = cff_font(&[vec![14], vec![14]]);
        data[12..16].copy_from_slice(b"CFFX");
        let face = instance(data);
        assert_eq!(face.extents(1, &mut Scratch::default()), None);
    }

    #[test]
    fn extents_leave_out_a_move_that_nothing_is_drawn_from() {
        let n = |v: i32| (v + 139) as u8;
        // A line from (10, 20) to (40, 60), and a move by (100, 100).
        let line = [n(10), n(20), 21, n(30), n(40), 5];
        let away = [n(100), n(100), 21];
        let face = instance(cff_font(&[
            vec![14],
            [&line[..], &away, &[14]].concat(),
            [&away[..], &line, &[14]].concat(),
            [&away[..], &[14]].concat(),
        ]));
        assert_eq!(extents(&face, 1), [10, 60, 30, -40]);
        assert_eq!(extents(&face, 2), [110, 160, 30, -40]);
        assert_eq!(extents(&face, 3), [0; 4]);
    }

    #[test]
    fn extents_of_a_flat_glyph_keep_its_other_axis_but_in_varied_glyf() {
        let n = |v: i32| (v + 139) as u8;
        // From (10, 20), lines right by 100 and up by 100.
        let face = instance(cff_font(&[
            vec![14],
            vec![n(10), n(20), 21, n(100), n(0), 5, 14],
            vec![n(10), n(20), 21, n(0), n(100), 5, 14],
        ]));
        assert_eq!(extents(&face, 1), [10, 0, 100, 0]);
        assert_eq!(extents(&face, 2), [0, 120, 0, -100]);
        let line = simple_glyph(&[vec![(10, 20, true), (110, 20, true)]], false);
        let data = font_with(&[vec![], line], vec![(b"fvar", wght_fvar())]);
        let face = Arc::new(Face::parse(Cow::Owned(data), 0).unwrap());
        let face = FaceInstance::new(face, &[(Tag::new(b"wght"), 900.0)]);
        assert_eq!(extents(&face, 1), [0; 4]);
    }

    #[test]
    fn rasters_glyphs_at_a_size_and_phase_and_tests_them_for_overlap() {
        let face = instance(font());
        assert_eq!(face.glyph('A'), Some(1));
        assert_eq!(face.glyph('D'), None);
        let mut scratch = Scratch::default();
        assert_eq!(face.advance(1, &mut scratch), 500.0);
        let metrics = face.metrics();
        assert_eq!(
            (metrics.ascender, metrics.descender, metrics.line_gap),
            (800.0, -200.0, 90.0)
        );
        let mut lines = Vec::new();
        // 10 px per em a quarter pixel right: x from 0,25 to 10,25 px, y
        // from −10 to 0.
        let square = face
            .raster(1, 10.0, [0.25, 0.0], Mode::None, &mut scratch, &mut lines)
            .unwrap();
        assert_eq!(
            square,
            GlyphRaster {
                raster: Raster {
                    x: 0,
                    y: -10,
                    width: 11,
                    height: 10
                },
                overlap: false,
            }
        );
        assert_eq!(lines.len(), 4);
        assert!(
            lines
                .iter()
                .all(|line| line.x0.min(line.x1) == 64 || line.x0.max(line.x1) == 2624)
        );
        lines.clear();
        assert!(
            face.raster(2, 10.0, [0.0, 0.0], Mode::None, &mut scratch, &mut lines)
                .unwrap()
                .overlap
        );
        // Supersampled lines are four times as large.
        assert!(
            lines
                .iter()
                .any(|line| line.x0 == 4 * 15 * 256 || line.x1 == 4 * 15 * 256)
        );
        lines.clear();
        assert!(
            !face
                .raster(3, 10.0, [0.0, 0.0], Mode::None, &mut scratch, &mut lines)
                .unwrap()
                .overlap
        );
        // The empty .notdef covers nothing.
        assert_eq!(
            face.raster(0, 10.0, [0.0, 0.0], Mode::None, &mut scratch, &mut lines),
            None
        );
    }

    #[test]
    fn tests_every_outline_for_overlap_whatever_its_table_and_flags() {
        let apart = square();
        let across = |flag| {
            let at = |v: i16| vec![(v, v, true), (v, v + 100, true), (v + 100, v, true)];
            simple_glyph(&[at(0), at(20)], flag)
        };
        let flagged = simple_glyph(&[vec![(0, 0, true), (0, 100, true), (100, 0, true)]], true);
        let glyf = instance(font_of(&[apart, flagged, across(false), across(true)]));
        // Charstrings of one square, and of two that overlap.
        let n = |v: i32| (v + 139) as u8;
        let square = |x, y| {
            let sides = [n(100), n(0), n(0), n(100), n(-100), n(0), 5];
            [[n(x), n(y), 21].as_slice(), &sides].concat()
        };
        let one = [square(0, 0), vec![14]].concat();
        let two = [square(0, 0), square(50, -50), vec![14]].concat();
        let cff = instance(cff_font(&[vec![14], one, two]));
        let mut scratch = Scratch::default();
        for (face, glyph, overlap) in [
            (&glyf, 0, false),
            (&glyf, 1, false),
            (&glyf, 2, true),
            (&glyf, 3, true),
            (&cff, 1, false),
            (&cff, 2, true),
        ] {
            let drawn = face
                .raster(
                    glyph,
                    50.0,
                    [0.0; 2],
                    Mode::None,
                    &mut scratch,
                    &mut Vec::new(),
                )
                .unwrap();
            assert_eq!(drawn.overlap, overlap, "glyph {glyph}");
        }
    }

    #[test]
    fn rasters_glyphs_grid_fitted_under_light_fitting() {
        // At 10,25 px per em the square spans 10,25 rows unfitted; fitted,
        // its top lands on row 10 and it covers 10 rows.
        let face = instance(font());
        let mut scratch = Scratch::default();
        let mut lines = Vec::new();
        let unfitted = face
            .raster(1, 10.25, [0.0, 0.0], Mode::None, &mut scratch, &mut lines)
            .unwrap();
        assert_eq!((unfitted.raster.y, unfitted.raster.height), (-11, 11));
        lines.clear();
        let fitted = face
            .raster(1, 10.25, [0.0, 0.0], Mode::Light, &mut scratch, &mut lines)
            .unwrap();
        assert_eq!((fitted.raster.y, fitted.raster.height), (-10, 10));
        assert!(
            lines
                .iter()
                .all(|line| line.y0 % UNIT == 0 && line.y1 % UNIT == 0)
        );
    }

    #[test]
    fn draws_notdef_for_a_glyph_that_fails_and_rejects_bad_required_tables() {
        let mut data = font();
        let face = instance(data.clone());
        let mut scratch = Scratch::default();
        let mut lines = Vec::new();
        // Past the glyph count, glyph 5 draws the empty .notdef.
        assert_eq!(
            face.raster(5, 10.0, [0.0, 0.0], Mode::None, &mut scratch, &mut lines),
            None
        );
        // unitsPerEm 15 rejects the face.
        let directory = Directory::parse(&data, 0).unwrap();
        let head = directory.find(Tag::new(b"head")).unwrap().offset as usize;
        data[head + 18..head + 20].copy_from_slice(&15u16.to_be_bytes());
        assert!(Face::parse(Cow::Owned(data), 0).is_err());
    }

    #[test]
    fn reports_each_loads_work_afresh_and_stops_at_its_limit() {
        let face = instance(font());
        let mut scratch = Scratch::default();
        let mut out = Vec::new();
        // The composite: 3 visits, 2 records of 6 units, and each square's
        // contour end and 4 points, read and then moved into place.
        face.outline(2, IDENTITY, &mut scratch, &mut out).unwrap();
        assert_eq!(scratch.work(), 3 + 2 * 6 + 2 * (1 + 4 + 4));
        // A glyph past maxp's count costs nothing, whatever came before.
        assert!(face.outline(9, IDENTITY, &mut scratch, &mut out).is_err());
        assert_eq!(scratch.work(), 0);
        // Within 20, the load fails on moving the first square, its work
        // 1 + 2 × 6 + 1 + 1 + 4 + 4 by then.
        assert_eq!(
            face.outline_within(2, IDENTITY, &mut scratch, &mut out, 20),
            Err(Error::Limit("outline work"))
        );
        assert_eq!(scratch.work(), 23);
        assert!(
            face.outline_within(2, IDENTITY, &mut scratch, &mut out, 33)
                .is_ok()
        );
    }

    #[test]
    fn a_flattening_past_its_point_limit_draws_notdef() {
        // Glyph 1: 2.000 arches, each a quadratic curve 1.000 units wide,
        // which at 2¹⁸ px per em flattens into some 1.260 points; .notdef
        // a square.
        let arches = vec![vec![(0, 0, true), (500, 1000, false), (1000, 0, true)]; 2000];
        let face = instance(font_of(&[square(), simple_glyph(&arches, false)]));
        let mut scratch = Scratch::default();
        let mut polygons = Polygons::default();
        let at = |size: f32| [size / 1000.0, 0.0, 0.0, -size / 1000.0, 0.0, 0.0];
        assert!(
            face.polygons(1, at(20.0), &mut scratch, &mut polygons)
                .is_ok()
        );
        let kept = polygons.clone();
        assert!(!kept.points.is_empty());
        assert_eq!(
            face.polygons(1, at(262_144.0), &mut scratch, &mut polygons),
            Err(Error::Limit("flattened points"))
        );
        // The failed flattening leaves what was there, and stopped within
        // the limit's memory.
        assert_eq!(polygons, kept);
        assert!(polygons.points.capacity() <= 2 * MAX_FLATTENED);
        // The raster falls back to .notdef, the square.
        let mut lines = Vec::new();
        let drawn = face
            .raster(
                1,
                262_144.0,
                [0.0, 0.0],
                Mode::None,
                &mut scratch,
                &mut lines,
            )
            .unwrap();
        assert_eq!(drawn.raster.width, 262_144);
        assert_eq!(drawn.raster.height, 262_144);
    }

    #[test]
    fn a_flattening_past_its_size_s_point_cap_draws_notdef() {
        // Glyph 2: ten copies of glyph 1's 2.000 arches, each a quadratic
        // curve 1.000 units wide and 4.000 high, whose flattening at 16 px
        // per em stays within MAX_FLATTENED but passes the cap there;
        // .notdef a square.
        let arches = vec![vec![(0, 0, true), (500, 4000, false), (1000, 0, true)]; 2000];
        let xy = 0x0002;
        let ten = composite(&vec![(1, xy, [0, 0], vec![]); 10]);
        let face = instance(font_of(&[square(), simple_glyph(&arches, false), ten]));
        let mut scratch = Scratch::default();
        let at = [0.016, 0.0, 0.0, -0.016, 0.0, 0.0];
        let mut polygons = Polygons::default();
        assert!(face.polygons(2, at, &mut scratch, &mut polygons).is_ok());
        let mut lines = Vec::new();
        let placed = face.placed(16.0, [0.0, 0.0], false);
        assert_eq!(
            face.raster_lines(2, 16.0, placed, Mode::None, &mut scratch, &mut lines),
            Err(Error::Limit("flattened points"))
        );
        // The raster draws .notdef's square in its place.
        let drawn = face
            .raster(2, 16.0, [0.0, 0.0], Mode::None, &mut scratch, &mut lines)
            .unwrap();
        assert_eq!([drawn.raster.width, drawn.raster.height], [16, 16]);
    }

    #[test]
    fn a_fill_whose_strips_pass_the_size_limit_draws_notdef() {
        // Glyph 1: 2.560 squares of 10 units, 250 apart, one of them twice,
        // so the glyph overlaps and is supersampled: at 64 px per em each
        // place takes a 16 px tile of its own, and their 2.560 tiles
        // resolve 4.096 cells each, past the limit there, though walking
        // their lines takes far less; .notdef a square.
        let squares: Vec<Vec<(i16, i16, bool)>> = (0..64i16)
            .flat_map(|i| (0..40i16).map(move |j| (100 + 250 * i, -15_900 + 250 * j)))
            .chain([(100, -15_900)])
            .map(|(x, y)| {
                vec![
                    (x, y, true),
                    (x, y + 10, true),
                    (x + 10, y + 10, true),
                    (x + 10, y, true),
                ]
            })
            .collect();
        let face = instance(font_of(&[square(), simple_glyph(&squares, false)]));
        let mut scratch = Scratch::default();
        let mut polygons = Polygons::default();
        let at = [0.064, 0.0, 0.0, -0.064, 0.0, 0.0];
        face.polygons(1, at, &mut scratch, &mut polygons).unwrap();
        let [x0, y0, x1, y1] = polygons.bounds().unwrap();
        let corner = [x0.div_euclid(UNIT) * UNIT, y0.div_euclid(UNIT) * UNIT];
        let (width, height) = (
            (-(-x1).div_euclid(UNIT) - corner[0] / UNIT) as u32,
            (-(-y1).div_euclid(UNIT) - corner[1] / UNIT) as u32,
        );
        let mut lines = Vec::new();
        let walked = polygons
            .lines_within(corner, SUPERSAMPLE as i32, &mut lines, u64::MAX)
            .unwrap();
        let mut tiling = Tiling::default();
        let filled = strips::fill_work(&lines, width, height, true, FillRule::NonZero, &mut tiling);
        assert_eq!(
            tiling.strips.iter().map(|strip| strip.tiles).sum::<u32>(),
            2560
        );
        let limit = raster::max_work(64.0);
        assert!(
            walked < limit / 16 && walked + filled > limit,
            "{walked} {filled}"
        );
        lines.clear();
        let drawn = face
            .raster(1, 64.0, [0.0, 0.0], Mode::None, &mut scratch, &mut lines)
            .unwrap();
        // The .notdef square, 64 px a side, fits an atlas entry.
        assert_eq!((drawn.raster.width, drawn.raster.height), (64, 64));
        assert!(scratch.strips().strips.is_empty());
        // At 256 px per em the limit is 3,75 times as large, and the
        // squares draw, their strips left for the strip path.
        lines.clear();
        let drawn = face
            .raster(1, 256.0, [0.0, 0.0], Mode::None, &mut scratch, &mut lines)
            .unwrap();
        assert!(drawn.overlap && drawn.raster.width > 256);
        assert!(!scratch.strips().strips.is_empty());
    }

    #[test]
    fn a_fill_past_its_size_limit_draws_notdef_within_its_limit() {
        // Glyph 1: a zigzag of 20.000 lines 15 em wide, between 16 em
        // below the baseline and 16 em above it, which crosses itself, so
        // it is supersampled: at 16 px per em each line crosses 2.048 raster rows
        // in two pieces, 16.416 units, 3,3 × 10⁸ in all, 104 times the
        // limit there; glyph 2 the first 100 of those lines; .notdef a
        // square.
        let zigzag = |n: i32| -> Vec<(i16, i16, bool)> {
            (0..n)
                .map(|i| {
                    (
                        (i * 3 / 4) as i16,
                        if i % 2 == 0 { -16_000 } else { 16_000 },
                        true,
                    )
                })
                .collect()
        };
        let face = instance(font_of(&[
            square(),
            simple_glyph(&[zigzag(20_000)], false),
            simple_glyph(&[zigzag(100)], false),
        ]));
        let mut scratch = Scratch::default();
        let mut polygons = Polygons::default();
        let at = [0.016, 0.0, 0.0, -0.016, 0.0, 0.0];
        face.polygons(1, at, &mut scratch, &mut polygons).unwrap();
        let [x0, y0, ..] = polygons.bounds().unwrap();
        let corner = [x0.div_euclid(UNIT) * UNIT, y0.div_euclid(UNIT) * UNIT];
        let limit = raster::max_work(16.0);
        let edge = 2 * raster::CROSSING * (1 + 1 + 1024);
        let mut all = Vec::new();
        let walked = polygons
            .lines_within(corner, SUPERSAMPLE as i32, &mut all, u64::MAX)
            .unwrap();
        assert!(walked > 100 * limit, "{walked}");
        // Within the limit the walk stops one edge past it, at 3,1 × 10⁶
        // units, before any accumulation: the whole refusal, the load and
        // flattening of the 20.000 points and the .notdef square included,
        // retires some 6,3 × 10⁶ instructions.
        let mut some = Vec::new();
        assert_eq!(
            polygons.lines_within(corner, SUPERSAMPLE as i32, &mut some, limit),
            None
        );
        let spent: u64 = some.iter().map(raster::line_work).sum();
        assert!(spent > limit && spent <= limit + edge, "{spent}");
        assert!(some.len() < all.len() / 50);
        // So the raster draws the .notdef square, keeping the caller's
        // lines.
        let sentinel = Line {
            x0: 1,
            y0: 2,
            x1: 3,
            y1: 4,
        };
        let mut lines = vec![sentinel];
        let drawn = face
            .raster(1, 16.0, [0.0, 0.0], Mode::None, &mut scratch, &mut lines)
            .unwrap();
        assert_eq!((drawn.raster.width, drawn.raster.height), (16, 16));
        assert_eq!(lines[0], sentinel);
        assert_eq!(lines.len(), 1 + 4);
        // 100 of its lines fill at 16 px.
        lines.clear();
        let small = face
            .raster(2, 16.0, [0.0, 0.0], Mode::None, &mut scratch, &mut lines)
            .unwrap();
        assert_eq!(small.raster.height, 512);
        assert!(small.overlap);
    }

    #[test]
    fn an_outline_s_fill_limit_grows_with_it_past_4_096_px() {
        // Lines across an em that share no tile, supersampled.
        let comb = |n: i16| {
            let points = (0..n).map(|k| ([0, 1000][k as usize % 2], 16 * k, true));
            simple_glyph(&[points.collect()], true)
        };
        let instance = instance(font_of(&[square(), comb(60), comb(800), comb(400)]));
        let draws = |glyph, size| {
            let (mut scratch, mut lines) = (Scratch::default(), Vec::new());
            let drawn = instance.raster_lines(
                glyph,
                size,
                instance.placed(size, [0.0, 0.0], false),
                Mode::None,
                &mut scratch,
                &mut lines,
            );
            drawn.map(|drawn| drawn.is_some())
        };
        // At 65.536 px 60 take more than the limit at 4.096 px, and draw.
        assert_eq!(draws(1, 65536.0), Ok(true));
        // Walking 400 there passes the walks' limit, a 16th of the fill's,
        // and at 6.000 px 800 pass the fill's.
        let refused = Err(Error::Limit("fill work"));
        assert_eq!([draws(3, 65536.0), draws(2, 6000.0)], [refused; 2]);
        assert_eq!(max_fill(4096.0), raster::max_work(4096.0));
        assert_eq!(max_fill(-8192.0), 2 * raster::max_work(4096.0));
        assert_eq!(max_fill(f32::INFINITY), u64::MAX);
        assert_eq!(max_flattened(16.0), raster::max_work(16.0) as usize / 16);
        assert_eq!(max_flattened(4096.0), MAX_FLATTENED);
    }

    #[test]
    fn opens_a_face_over_shared_bytes() {
        let data: Arc<dyn AsRef<[u8]> + Send + Sync> = Arc::new(font());
        let face = Face::parse_shared(data.clone(), 0).unwrap();
        assert_eq!((face.glyph('B'), face.glyph('D')), (Some(2), None));
        assert_eq!(Arc::strong_count(&data), 2);
        drop(face);
        assert_eq!(Arc::strong_count(&data), 1);
        assert!(Face::parse_shared(Arc::new(vec![0u8; 12]), 0).is_err());
    }

    #[test]
    fn opens_the_same_face_from_woff() {
        let data = font();
        let directory = Directory::parse(&data, 0).unwrap();
        let mut woff = Bytes::default();
        let count = directory.records().len();
        woff.tag(b"wOFF")
            .u32(0x0001_0000)
            .u32(0)
            .u16(count as u16)
            .u16(0)
            .u32(0);
        woff.u16(1).u16(0).u32(0).u32(0).u32(0).u32(0).u32(0);
        let mut offset = 44 + 20 * count;
        for record in directory.records() {
            woff.tag(&record.tag.0)
                .u32(offset as u32)
                .u32(record.length)
                .u32(record.length)
                .u32(0);
            offset += record.length as usize;
        }
        for record in directory.records() {
            woff.bytes(&data[record.offset as usize..(record.offset + record.length) as usize]);
        }
        let from_woff = instance(woff.0);
        let from_sfnt = instance(data);
        let mut scratch = Scratch::default();
        let (mut a, mut b) = (Vec::new(), Vec::new());
        from_woff
            .outline(2, IDENTITY, &mut scratch, &mut a)
            .unwrap();
        from_sfnt
            .outline(2, IDENTITY, &mut scratch, &mut b)
            .unwrap();
        assert_eq!(a, b);
        assert_ne!(from_woff, from_sfnt);
    }

    #[test]
    fn direct_flattening_matches_buffered_outline_plus_flatten_bit_for_bit() {
        let check_face = |inst: &FaceInstance, glyphs: &[u16], transforms: &[Transform]| {
            let mut scratch_a = Scratch::default();
            let mut scratch_b = Scratch::default();
            let mut commands = Vec::new();
            let (mut direct, mut buffered) = (Polygons::default(), Polygons::default());
            for &t in transforms {
                for &glyph in glyphs {
                    direct.clear();
                    buffered.clear();
                    commands.clear();
                    let res_direct = inst.fitted_polygons(
                        glyph,
                        0.0,
                        Mode::None,
                        t,
                        MAX_FLATTENED,
                        &mut scratch_a,
                        &mut direct,
                    );
                    let work_direct = scratch_a.work();
                    let res_buf = inst.outline(glyph, t, &mut scratch_b, &mut commands);
                    let work_buf = scratch_b.work();
                    let res_buf = res_buf.and_then(|()| {
                        match flatten::flatten_within(&commands, &mut buffered, MAX_FLATTENED) {
                            Some(_) => Ok(()),
                            None => {
                                buffered.clear();
                                Err(Error::Limit("flattened points"))
                            }
                        }
                    });
                    assert_eq!(res_direct, res_buf, "glyph {glyph} transform {t:?}");
                    assert_eq!(work_direct, work_buf, "glyph {glyph} transform {t:?}");
                    assert_eq!(
                        scratch_a.hints(),
                        scratch_b.hints(),
                        "glyph {glyph} transform {t:?}"
                    );
                    assert_eq!(direct, buffered, "glyph {glyph} transform {t:?}");
                }
            }
        };
        // Synthetic font with simple, composite, and overflow-scale transforms.
        let synthetic = instance(font());
        check_face(
            &synthetic,
            &[0, 1, 2, 3, 99],
            &[
                [0.016, 0.0, 0.0, -0.016, 0.25, 0.0],
                [0.016, 0.004, -0.004, -0.016, 0.5, -0.25],
                IDENTITY,
                [1e-30, 0.0, 0.0, -1e-30, 0.0, 0.0],
                [1e6, 0.0, 0.0, -1e6, 0.0, 0.0],
            ],
        );
        // Real glyf, CFF1, CFF2 (varied), and varied glyf faces when test data is present.
        let data_root = std::path::Path::new("target/data");
        for (rel, coords, max_g) in [
            ("harfbuzz/test/api/fonts/OpenSans-Regular.ttf", &[][..], 200),
            (
                "harfbuzz/test/api/fonts/SourceSansPro-Regular.otf",
                &[][..],
                200,
            ),
            (
                "harfbuzz/test/api/fonts/AdobeVFPrototype.abc.otf",
                &[(Tag::new(b"wght"), 700.0)][..],
                50,
            ),
            (
                "harfbuzz/test/shape/data/text-rendering-tests/fonts/Selawik-variable.ttf",
                &[(Tag::new(b"wght"), 700.0)][..],
                100,
            ),
        ] {
            let path = data_root.join(rel);
            let Ok(bytes) = std::fs::read(&path) else {
                crate::test_data::not_run("direct flattening of a font", rel);
                continue;
            };
            let face = Arc::new(Face::parse(Cow::Owned(bytes), 0).unwrap());
            let inst = FaceInstance::new(face.clone(), coords);
            let scale16 = 16.0 / f32::from(face.head.units_per_em);
            let scale512 = 512.0 / f32::from(face.head.units_per_em);
            let glyphs: Vec<u16> = (0..face.glyph_count.min(max_g)).collect();
            check_face(
                &inst,
                &glyphs,
                &[
                    [scale16, 0.0, 0.0, -scale16, 0.25, 0.0],
                    [scale16, scale16 * 0.2, -scale16 * 0.2, -scale16, 0.5, 0.75],
                    [scale512, 0.0, 0.0, -scale512, 0.0, 0.0],
                ],
            );
        }
    }

    /// A CFF font of `glyphs`, charstrings of 1.000 units per em, each 500
    /// wide, glyph 1 that of A. O(n).
    fn cff_font(glyphs: &[Vec<u8>]) -> Vec<u8> {
        cff_font_with(glyphs, vec![])
    }

    /// [`cff_font`] with further tables. O(n).
    pub fn cff_font_with(glyphs: &[Vec<u8>], extra: Vec<(&[u8; 4], Vec<u8>)>) -> Vec<u8> {
        use super::super::outline::cff::tests::cff1;
        let mut head = Bytes::default();
        head.u32(0x0001_0000)
            .u32(0)
            .u32(0)
            .u32(0x5f0f_3cf5)
            .u16(0)
            .u16(1000)
            .bytes(&[0; 16])
            .i16(0)
            .i16(0)
            .i16(1000)
            .i16(1000)
            .u16(0)
            .u16(8)
            .i16(2)
            .i16(0)
            .i16(0);
        let mut hhea = Bytes::default();
        hhea.u32(0x0001_0000)
            .i16(800)
            .i16(-200)
            .i16(90)
            .bytes(&[0; 24])
            .u16(glyphs.len() as u16);
        let mut hmtx = Bytes::default();
        for _ in glyphs {
            hmtx.u16(500).i16(0);
        }
        let mut maxp = Bytes::default();
        maxp.u32(0x0000_5000).u16(glyphs.len() as u16);
        let mut cmap = Bytes::default();
        cmap.u16(0).u16(1).u16(3).u16(1).u32(12);
        cmap.u16(6).u16(12).u16(0).u16(0x41).u16(1).u16(1);
        let mut tables = vec![
            (b"CFF ", cff1(glyphs, &[], &[])),
            (b"cmap", cmap.0),
            (b"head", head.0),
            (b"hhea", hhea.0),
            (b"hmtx", hmtx.0),
            (b"maxp", maxp.0),
        ];
        tables.retain(|(tag, _)| extra.iter().all(|(other, _)| tag != other));
        tables.extend(extra);
        tables.sort_by_key(|&(tag, _)| *tag);
        sfnt(0x4f54_544f, &tables)
    }

    #[test]
    fn a_load_that_measures_its_script_gives_what_one_after_it_does() {
        // Glyph 1, that of H, has a horizontal stem, and glyph 2, of no
        // character and so of Latin too, a vertical one under a mask.
        let n = |v: i32| (v + 139) as u8;
        let square = [n(100), n(100), n(-100), 6, 14];
        let of_h = [&[n(0), n(100), 1, n(10), n(0), 21], &square[..]].concat();
        let asking = [&[n(10), n(50), 3, 19, 0x80, n(10), n(20), 21], &square[..]].concat();
        let mut cmap = Bytes::default();
        cmap.u16(0).u16(1).u16(3).u16(1).u32(12);
        cmap.u16(6)
            .u16(12)
            .u16(0)
            .u16(u16::from(b'H'))
            .u16(1)
            .u16(1);
        let glyphs = [vec![14], of_h, asking];
        let face = instance(cff_font_with(&glyphs, vec![(b"cmap", cmap.0)]));
        let mut scratch = Scratch::default();
        let mut fit = || {
            // Past what the reference characters reach.
            let mut out = vec![Command::Move([0.0, 900.0]), Command::Close];
            face.fitted_outline(2, 16.0, Mode::Light, &mut scratch, &mut out)
                .unwrap();
            let stems = scratch.fitted_stems().to_vec();
            (out, scratch.hints().clone(), scratch.work(), stems)
        };
        let first = fit();
        assert_eq!((first.1.stems.len(), first.1.masks[0].0), (1, 2));
        assert_eq!((first.3.len(), &first), (1, &fit()));
        let zones = |face: &FaceInstance| face.fit_style(2).zones.clone();
        let alone = FaceInstance::new(face.face().clone(), &[]);
        assert_eq!(zones(&alone).len(), 2);
        assert_eq!(zones(&face), zones(&alone));
        // Glyph 0 draws nothing, and so has no stems.
        face.fitted_outline(0, 16.0, Mode::Light, &mut scratch, &mut Vec::new())
            .unwrap();
        assert!(scratch.fitted_stems().is_empty());
    }

    #[test]
    fn mode_none_draw_polygons_and_raster_collect_cff_hints() {
        // Glyph 1: hstem (0..50), vstem (10..60), hintmask, square contour, hintmask.
        let n = |v: i32| (v + 139) as u8;
        let glyph = vec![
            n(0),
            n(50),
            1, // hstem
            n(10),
            n(50),
            3, // vstem
            19,
            0b1100_0000, // hintmask at command 0
            n(0),
            n(0),
            21, // rmoveto (command 0)
            n(100),
            n(0),
            5, // rlineto (command 1)
            19,
            0b1000_0000, // hintmask at command 2
            n(0),
            n(100),
            5, // rlineto (command 2)
            n(-100),
            n(0),
            5,  // rlineto (command 3)
            14, // endchar
        ];
        let inst = instance(cff_font(&[vec![14], glyph]));

        let mut s_outline = Scratch::default();
        let mut cmds = Vec::new();
        inst.outline(1, IDENTITY, &mut s_outline, &mut cmds)
            .unwrap();
        assert_eq!(s_outline.hints().stems.len(), 2);
        assert_eq!(s_outline.hints().masks.len(), 2);
        assert_eq!(s_outline.hints().masks[0].0, 0);
        assert_eq!(s_outline.hints().masks[1].0, 2);

        let mut s_draw = Scratch::default();
        cmds.clear();
        inst.draw(1, 16.0, Mode::None, IDENTITY, &mut s_draw, &mut cmds)
            .unwrap();
        assert_eq!(s_draw.hints(), s_outline.hints());

        let mut s_poly = Scratch::default();
        let mut poly = Polygons::default();
        inst.polygons(
            1,
            [0.016, 0.0, 0.0, -0.016, 0.0, 0.0],
            &mut s_poly,
            &mut poly,
        )
        .unwrap();
        assert_eq!(s_poly.hints(), s_outline.hints());

        let mut s_raster = Scratch::default();
        let mut lines = Vec::new();
        inst.raster(1, 16.0, [0.0, 0.0], Mode::None, &mut s_raster, &mut lines)
            .unwrap();
        assert_eq!(s_raster.hints(), s_outline.hints());
    }
}
