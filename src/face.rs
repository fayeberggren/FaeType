//! Faces and their instances (`docs/design.md`, API and Failure
//! modes).
//!
//! A [`Face`] owns a font's bytes, borrows static ones, or shares bytes
//! another owner keeps alive and unchanged, such as a file mapping. It opens
//! by what every text needs: a malformed `head`, `hhea`, `hmtx`, `maxp`, or
//! `loca` rejects the face. Each other table is checked on its first use, and
//! a malformed one is ignored for the face, which is without outlines if that
//! is `CFF ` or `CFF2`. A [`FaceInstance`] is the face at normalized variation
//! coordinates, with the region scalars of its item variation stores computed
//! once: its metrics, its character coverage through `cmap`, its outlines, its
//! `MATH` and `BASE` tables and its baselines at a size, and the traced
//! outlines the atlas fills from.

use std::borrow::Cow;
use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::hash::{Hash, Hasher};
use std::mem::take;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, RwLock, Weak};

use super::container::{self, Format};
use super::fit::{self, Globals, Mode, Reference, blues::Blues};
use super::outline::{
    self, At, Command, Hints, IDENTITY, MAX_WORK, Outlines, Point, Setting, Transform, Work, apply,
    variation,
};
use super::paint::{Affine, multiply};
use super::raster::edges::planar::{PlanarGlyph, PlanarScratch, planarise};
use super::raster::{self, Drawer, Figure, FillRule, Raster};
use super::shape::{Kept, script_tags};
use super::tables::base::{self, BaseTable, Baseline, Baselines};
use super::tables::cff::{self, Cff, Cids};
use super::tables::cmap::{self, Choice, Subtable, Variant};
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

/// An opened font face: what every text needs is read, and where each other
/// table lies is found when something asks for it.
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
    cmap: Option<Range<usize>>,
    /// The subtables of `cmap` that it maps characters by.
    choice: Choice,
    hmtx: Range<usize>,
    outlines: Outlines,
    /// Parsed `CFF ` table for a bare CFF file (zero-copy, no synthetic SFNT).
    bare_cff: Option<Cff>,
    /// What takes the charstrings of each font of a CFF table without a
    /// `head` to font units, none where all are in font units.
    matrices: Vec<Affine>,
    name_range: OnceLock<Option<(Range<usize>, bool)>>,
    os2: OnceLock<Option<Os2>>,
    vertical: OnceLock<Option<Box<Vertical>>>,
    /// Parsed `fvar` and its byte range, loaded lazily without validating the
    /// other variation tables.
    fvar: OnceLock<Option<(Fvar, Range<usize>)>>,
    avar: OnceLock<Option<Range<usize>>>,
    gvar: OnceLock<Option<Range<usize>>>,
    hvar: OnceLock<Option<Range<usize>>>,
    vvar: OnceLock<Option<Range<usize>>>,
    mvar: OnceLock<Option<Range<usize>>>,
    variations: OnceLock<Option<Box<Variations>>>,
    /// Whether an outline failure has been logged.
    logged: AtomicBool,
    /// What the shaper keeps for the face, from its first run on.
    shaping: OnceLock<Kept>,
    /// What paragraph layout keeps for the face, from its first layout on.
    layout: OnceLock<Arc<Mutex<crate::layout::Machine>>>,
    /// Where a valid `MATH` table lies, found on the first math read.
    math: OnceLock<Option<Range<usize>>>,
    /// Where a valid `BASE` table lies, found on its first read.
    base: OnceLock<Option<Range<usize>>>,
    /// The `SVG ` table's documents, each parsed on first use.
    svg: crate::color::svg::Documents,
    /// The forms its glyphs take besides outlines, found on the first
    /// glyph drawn through the atlas.
    formats: OnceLock<Box<crate::atlas::Formats>>,
    /// Its colour bitmap strikes by size, ordered on the first colour
    /// bitmap drawn.
    strikes: OnceLock<Box<crate::bitmap::Strikes>>,
    /// Per-glyph 2-bit outline state (`Unknown`, `Clean`, `Planar`, `Fallback`)
    /// at the default location (allocated lazily).
    states: OnceLock<GlyphStates>,
    /// Bounded FIFO cache of planarised overlapping outlines at the default
    /// location (allocated lazily on first overlapping glyph).
    planar: OnceLock<RwLock<PlanarCache>>,
}

/// Lock-free 2-bit-per-glyph state table (32 glyphs per `AtomicU64` word):
/// - `0` (`UNKNOWN`): not yet classified
/// - `1` (`CLEAN`): verified overlap-free (`number = false` fast path)
/// - `2` (`PLANAR`): planarised and eligible for `PlanarCache`
/// - `3` (`FALLBACK`): planarisation declined; use numbered `trace`
const STATE_UNKNOWN: u8 = 0;
const STATE_CLEAN: u8 = 1;
const STATE_PLANAR: u8 = 2;
const STATE_FALLBACK: u8 = 3;

/// Per-instance cap on cached planarised font-unit glyphs (8 MiB).
const PLANAR_CACHE_BYTES: usize = 8 * 1024 * 1024;

struct GlyphStates(Box<[AtomicU64]>);

impl GlyphStates {
    /// Allocates a cleared 2-bit state table for `glyph_count` glyphs. O(g).
    fn new(glyph_count: u16) -> Self {
        let words = usize::from(glyph_count).div_ceil(32);
        GlyphStates((0..words).map(|_| AtomicU64::new(0)).collect())
    }

    /// Reads `glyph`'s current 2-bit state. O(1).
    #[inline(always)]
    fn get(&self, glyph: u16) -> u8 {
        let idx = usize::from(glyph) >> 5;
        let shift = u32::from(glyph & 31) * 2;
        self.0.get(idx).map_or(STATE_UNKNOWN, |word| {
            ((word.load(Ordering::Relaxed) >> shift) as u8) & 3
        })
    }

    /// Monotonically transitions `glyph` to `next` via CAS (`UNKNOWN -> any`,
    /// `PLANAR -> FALLBACK` only). Never downgrades settled states. O(1).
    #[inline(always)]
    fn set(&self, glyph: u16, next: u8) {
        let idx = usize::from(glyph) >> 5;
        let Some(word) = self.0.get(idx) else {
            return;
        };
        let shift = u32::from(glyph & 31) * 2;
        let mask = 3u64 << shift;
        let next_bits = u64::from(next & 3) << shift;
        let mut cur = word.load(Ordering::Relaxed);
        loop {
            let cur_state = ((cur >> shift) as u8) & 3;
            let allowed =
                cur_state == STATE_UNKNOWN || (cur_state == STATE_PLANAR && next == STATE_FALLBACK);
            if !allowed {
                return;
            }
            let updated = (cur & !mask) | next_bits;
            match word.compare_exchange_weak(cur, updated, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => return,
                Err(actual) => cur = actual,
            }
        }
    }
}

/// Bounded FIFO cache of planarised font-unit glyph outlines.
struct PlanarCache {
    map: HashMap<u16, Arc<PlanarGlyph>>,
    order: VecDeque<(u16, usize)>,
    bytes: usize,
    max_bytes: usize,
}

impl PlanarCache {
    fn new(max_bytes: usize) -> Self {
        Self {
            map: HashMap::new(),
            order: VecDeque::new(),
            bytes: 0,
            max_bytes,
        }
    }

    /// Looks up `glyph` in O(1) expected time.
    fn get(&self, glyph: u16) -> Option<Arc<PlanarGlyph>> {
        self.map.get(&glyph).cloned()
    }

    /// Inserts `glyph` if absent, evicting oldest entries in FIFO order to stay
    /// within `max_bytes`. Amortised O(1).
    fn insert(&mut self, glyph: u16, pg: Arc<PlanarGlyph>) {
        if self.map.contains_key(&glyph) {
            return;
        }
        let sz = pg.bytes();
        if sz > self.max_bytes {
            return;
        }
        while self.bytes + sz > self.max_bytes {
            let Some((old_gid, old_sz)) = self.order.pop_front() else {
                break;
            };
            if self.map.remove(&old_gid).is_some() {
                self.bytes = self.bytes.saturating_sub(old_sz);
            }
        }
        self.map.insert(glyph, pg);
        self.order.push_back((glyph, sz));
        self.bytes += sz;
    }
}

/// Where the valid ones of a face's vertical tables lie.
struct Vertical {
    /// `vmtx`, and the long metrics that `vhea` gives it.
    vmtx: Option<(Range<usize>, u16)>,
    vorg: Option<Range<usize>>,
}

/// What a face with `fvar` has for vertical origin variations (used by
/// `face/vertical.rs`).
struct Variations {
    vvar: Option<Range<usize>>,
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
    pub const CFF: Tag = Tag::new(b"CFF ");
    pub const POST: Tag = Tag::new(b"post");
    pub const VHEA: Tag = Tag::new(b"vhea");
    pub const VMTX: Tag = Tag::new(b"vmtx");
    pub const VORG: Tag = Tag::new(b"VORG");
    pub const CMAP: Tag = Tag::new(b"cmap");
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

/// Single-pass core table ranges scanned directly from an sfnt directory.
#[derive(Default)]
struct CoreTables {
    head: Option<Range<usize>>,
    maxp: Option<Range<usize>>,
    hhea: Option<Range<usize>>,
    hmtx: Option<Range<usize>>,
    cmap: Option<Range<usize>>,
    os2: Option<Range<usize>>,
}

/// Scans `head`, `maxp`, `hhea`, `hmtx`, `cmap`, and `OS/2` in a single pass
/// over the sfnt table directory at `offset`, keeping the first in-bounds
/// record of each tag. O(t) for t tables (at most `MAX_TABLES`).
fn scan_core(data: &[u8], offset: usize) -> CoreTables {
    let mut core = CoreTables::default();
    let Some(header) = data.get(offset..offset + 12) else {
        return core;
    };
    let count = u16::from_be_bytes([header[4], header[5]]).min(super::tables::MAX_TABLES);
    let start = offset + 12;
    let Some(table_bytes) = data.get(start..start + 16 * usize::from(count)) else {
        return core;
    };
    let size = data.len() as u64;
    for rec in table_bytes.as_chunks::<16>().0 {
        let slot = match &rec[..4] {
            b"head" => &mut core.head,
            b"maxp" => &mut core.maxp,
            b"hhea" => &mut core.hhea,
            b"hmtx" => &mut core.hmtx,
            b"cmap" => &mut core.cmap,
            b"OS/2" => &mut core.os2,
            _ => continue,
        };
        if slot.is_some() {
            continue;
        }
        let off = u32::from_be_bytes([rec[8], rec[9], rec[10], rec[11]]);
        let len = u32::from_be_bytes([rec[12], rec[13], rec[14], rec[15]]);
        let end = u64::from(off) + u64::from(len);
        if end <= size {
            *slot = Some(off as usize..end as usize);
        }
    }
    core
}

/// A charstring sink that captures only the optional width operand.
struct BareWidth(Option<f32>);

impl crate::outline::Sink for BareWidth {
    fn move_to(&mut self, _: f32, _: f32) {}
    fn line_to(&mut self, _: f32, _: f32) {}
    fn quad_to(&mut self, _: f32, _: f32, _: f32, _: f32) {}
    fn cubic_to(&mut self, _: f32, _: f32, _: f32, _: f32, _: f32, _: f32) {}
    fn close(&mut self) {}
}

impl crate::outline::CffSink for BareWidth {
    const WIDTH: bool = true;
    #[inline(always)]
    fn width(&mut self, operand: f32) {
        self.0 = Some(operand);
    }
    fn set_offset(&mut self, _: Point) {}
    fn len(&self) -> usize {
        0
    }
}

/// Computes the rounded horizontal advance of `glyph` in a bare CFF table
/// without synthesising `hmtx`. O(min(o, MAX_WORK)) for o ops up to width.
fn bare_advance(
    data: &[u8],
    cff: &Cff,
    matrices: &[Affine],
    glyph: u16,
    scratch: &mut Scratch,
) -> f32 {
    let Ok(font) = cff.font(data, glyph) else {
        scratch.work = 0;
        return 0.0;
    };
    let Ok(private) = cff.private(data, font) else {
        scratch.work = 0;
        return 0.0;
    };
    let source = crate::outline::cff::Source {
        data,
        cff,
        store: None,
        scalars: &[],
    };
    let mut width = BareWidth(None);
    let mut work = Work::new(MAX_WORK);
    let _ = crate::outline::cff::outline_with(
        &source,
        glyph,
        &mut scratch.outline.hints,
        &mut scratch.cff,
        &mut width,
        &mut work,
    );
    scratch.work = work.spent;
    let raw = match width.0 {
        Some(operand) => private.nominal_width + operand,
        None => private.default_width,
    };
    let matrix = matrices.get(font);
    let advance = f64::from(raw) * matrix.map_or(1.0, |matrix| matrix[0]);
    (advance.round() as u16) as f32
}

/// Clamping trace wrapper for bare CFF outlines (mirrors `outline::ClampedTrace`).
struct BareTrace<'a> {
    pen: crate::raster::edges::trace::Pen<'a>,
    limit: f32,
    limit_bits: u32,
    offset: Point,
    has_offset: bool,
}

impl<'a> BareTrace<'a> {
    #[inline(always)]
    fn new(pen: crate::raster::edges::trace::Pen<'a>, units_per_em: u16) -> Self {
        let limit = outline::limit(units_per_em);
        BareTrace {
            pen,
            limit,
            limit_bits: limit.to_bits(),
            offset: [0.0, 0.0],
            has_offset: false,
        }
    }

    #[cold]
    #[inline(never)]
    fn clamp_slow(&self, v: f32, off: f32) -> f32 {
        let v = v + off;
        let limit = self.limit;
        let v = if v < -limit { -limit } else { v };
        let v = if v > limit { limit } else { v };
        (if v.is_nan() { 0.0 } else { v }) + 0.0
    }

    #[inline(always)]
    fn map_point(&self, x: f32, y: f32) -> Point {
        let max_bits = (x.to_bits() & 0x7fff_ffff).max(y.to_bits() & 0x7fff_ffff);
        if !self.has_offset && max_bits <= self.limit_bits {
            [x + 0.0, y + 0.0]
        } else {
            [
                self.clamp_slow(x, self.offset[0]),
                self.clamp_slow(y, self.offset[1]),
            ]
        }
    }
}

impl crate::outline::Sink for BareTrace<'_> {
    #[inline(always)]
    fn move_to(&mut self, x: f32, y: f32) {
        let [x, y] = self.map_point(x, y);
        self.pen.move_to(x, y);
    }
    #[inline(always)]
    fn line_to(&mut self, x: f32, y: f32) {
        let [x, y] = self.map_point(x, y);
        self.pen.line_to(x, y);
    }
    #[inline(always)]
    fn quad_to(&mut self, bx: f32, by: f32, x: f32, y: f32) {
        let max_bits = (bx.to_bits() & 0x7fff_ffff)
            .max(by.to_bits() & 0x7fff_ffff)
            .max(x.to_bits() & 0x7fff_ffff)
            .max(y.to_bits() & 0x7fff_ffff);
        if !self.has_offset && max_bits <= self.limit_bits {
            self.pen.quad_to(bx + 0.0, by + 0.0, x + 0.0, y + 0.0);
        } else {
            let [bx, by] = self.map_point(bx, by);
            let [x, y] = self.map_point(x, y);
            self.pen.quad_to(bx, by, x, y);
        }
    }
    #[inline(always)]
    fn cubic_to(&mut self, bx: f32, by: f32, cx: f32, cy: f32, x: f32, y: f32) {
        let max_bits = (bx.to_bits() & 0x7fff_ffff)
            .max(by.to_bits() & 0x7fff_ffff)
            .max(cx.to_bits() & 0x7fff_ffff)
            .max(cy.to_bits() & 0x7fff_ffff)
            .max(x.to_bits() & 0x7fff_ffff)
            .max(y.to_bits() & 0x7fff_ffff);
        if !self.has_offset && max_bits <= self.limit_bits {
            self.pen
                .cubic_to(bx + 0.0, by + 0.0, cx + 0.0, cy + 0.0, x + 0.0, y + 0.0);
        } else {
            let [bx, by] = self.map_point(bx, by);
            let [cx, cy] = self.map_point(cx, cy);
            let [x, y] = self.map_point(x, y);
            self.pen.cubic_to(bx, by, cx, cy, x, y);
        }
    }
    #[inline(always)]
    fn close(&mut self) {
        self.pen.close();
    }
}

impl crate::outline::CffSink for BareTrace<'_> {
    #[inline(always)]
    fn set_offset(&mut self, offset: Point) {
        self.offset = offset;
        self.has_offset = offset != [0.0, 0.0];
    }
    #[inline(always)]
    fn len(&self) -> usize {
        self.pen.len()
    }
}

/// `OS/2` of `font`, `None` without a valid one. O(t) for t tables.
fn os2(font: &Font) -> Option<Os2> {
    Os2::parse(font.table(tag::OS2)?).ok()
}

impl Face {
    /// Face `index` of the font file `data`: an sfnt, a collection, WOFF,
    /// WOFF2, or a bare `CFF ` table. O(t + d + r) for t tables, d bytes
    /// decoded, and r `cmap` encoding records. Tables that not every text needs
    /// are checked on their first use, and a malformed one counts as not there.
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
            Format::Cff => {
                if index != 0 {
                    return Err(Error::Malformed("face index past the file"));
                }
                return Face::open_bare_cff(data);
            }
            Format::Woff | Format::Woff2 => (
                Bytes::Cow(Cow::Owned(container::open(&data, index)?.data.into_owned())),
                0,
            ),
            Format::Sfnt | Format::Collection => {
                let offset = container::open(&data, index)?.offset;
                (data, offset)
            }
        };
        let missing = Error::Malformed("a required table is missing");
        let mut directory = Directory::parse(&data, offset)?;
        let mut matrices = Vec::new();
        let mut core = scan_core(&data, offset);
        let mut places = match (&core.head, &core.maxp, &core.hhea, &core.hmtx) {
            (Some(head), Some(maxp), Some(hhea), Some(hmtx)) => {
                Some([head.clone(), maxp.clone(), hhea.clone(), hmtx.clone()])
            }
            _ => None,
        };
        if places.is_none() {
            let completed = container::cff::complete(&data, &directory)?.ok_or(missing)?;
            data = Bytes::Cow(Cow::Owned(completed.data));
            directory = completed.directory;
            matrices = completed.matrices;
            let font = Font::new(&data, &directory);
            core = CoreTables {
                head: font.place(tag::HEAD),
                maxp: font.place(tag::MAXP),
                hhea: font.place(tag::HHEA),
                hmtx: font.place(tag::HMTX),
                cmap: font.place(tag::CMAP),
                os2: font.place(tag::OS2),
            };
            places = match (&core.head, &core.maxp, &core.hhea, &core.hmtx) {
                (Some(head), Some(maxp), Some(hhea), Some(hmtx)) => {
                    Some([head.clone(), maxp.clone(), hhea.clone(), hmtx.clone()])
                }
                _ => None,
            };
        }
        Face::read(
            data,
            directory,
            places.ok_or(missing)?,
            core.cmap,
            core.os2,
            matrices,
        )
    }

    /// Opens a bare `CFF ` table zero-copy without copying the file or
    /// running the charstring interpreter eagerly. O(d) for the Top DICT and
    /// Font DICT headers.
    fn open_bare_cff(data: Bytes) -> Result<Face> {
        let bytes: &[u8] = &data;
        let (cff, top) = Cff::parse_bare(bytes)?;
        let bounds = top
            .bounds
            .filter(|[_, low, _, high]| low < high)
            .map(|[x0, y0, x1, y1]| [x0.floor(), y0.floor(), x1.ceil(), y1.ceil()]);
        let (units_per_em, matrices) = match top.bare_matrices(bytes) {
            Some(list) => container::cff::font_units(list),
            None => (1000, Vec::new()),
        };
        let em = f64::from(units_per_em);
        let [_, low, _, high] = bounds.unwrap_or([0.0, -0.2 * em, 0.0, 0.8 * em]);
        let head = Head {
            units_per_em,
            bounds: bounds.unwrap_or_default().map(|v| v as i16),
            mac_style: 0,
            long_loca: false,
        };
        let mut glyph_count = cff.charstrings.count as u16;
        let hhea = Header {
            ascender: high.max(0.0) as i16,
            descender: low.min(0.0) as i16,
            line_gap: 0,
            caret_slope_rise: 1,
            caret_slope_run: 0,
            caret_offset: 0,
            metrics: glyph_count,
        };
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let directory = Directory::default();
        let font = Font::new(bytes, &directory);
        let outlines = Outlines::open(&font, id, &head, &hhea, 0..0, &mut glyph_count)?;
        Ok(Face {
            directory,
            id,
            head,
            glyph_count,
            hhea,
            cmap: None,
            choice: Choice::default(),
            hmtx: 0..0,
            outlines,
            bare_cff: Some(cff),
            matrices,
            name_range: OnceLock::new(),
            os2: OnceLock::new(),
            vertical: OnceLock::new(),
            fvar: OnceLock::new(),
            avar: OnceLock::new(),
            gvar: OnceLock::new(),
            hvar: OnceLock::new(),
            vvar: OnceLock::new(),
            mvar: OnceLock::new(),
            variations: OnceLock::new(),
            logged: AtomicBool::new(false),
            shaping: OnceLock::new(),
            layout: OnceLock::new(),
            math: OnceLock::new(),
            base: OnceLock::new(),
            svg: Default::default(),
            formats: OnceLock::new(),
            strikes: OnceLock::new(),
            states: OnceLock::new(),
            planar: OnceLock::new(),
            data,
        })
    }

    /// The bytes it was given to share, unless it was decoded from them. O(1).
    #[cfg(target_os = "linux")]
    pub(crate) fn shared(&self) -> Option<Arc<dyn AsRef<[u8]> + Send + Sync>> {
        match &self.data {
            Bytes::Shared(data) => Some(data.clone()),
            Bytes::Cow(_) => None,
        }
    }

    /// Reads and checks what every text needs, of which `places` are the
    /// required tables (`head`, `maxp`, `hhea`, `hmtx`). O(t + r) for t tables
    /// and r `cmap` encoding records.
    fn read(
        data: Bytes,
        directory: Directory,
        places: [Range<usize>; 4],
        cmap: Option<Range<usize>>,
        os2_range: Option<Range<usize>>,
        matrices: Vec<Affine>,
    ) -> Result<Face> {
        // Once: each reach through `Bytes` may call through `dyn AsRef`.
        let bytes: &[u8] = &data;
        let font = Font::new(bytes, &directory);
        let [head, maxp, hhea, hmtx] = places;
        let head = Head::parse(&bytes[head])?;
        let mut glyph_count = metrics::glyph_count(&bytes[maxp])?;
        let hhea = Header::parse(&bytes[hhea])?;
        Metrics::new(&bytes[hmtx.clone()], hhea.metrics)?;
        let choose = |page| cmap::choose(&bytes[cmap.clone()?], page).ok();
        let mut choice = choose(0).unwrap_or_default();
        let os2_lock = OnceLock::new();
        // Only a face of symbols may have a font page.
        if let Some((_, _, cmap::Encoding::Symbol)) = choice.subtable
            && let Some(range) = os2_range
            && let Ok(parsed) = Os2::parse(&bytes[range])
        {
            if parsed.font_page != 0 {
                choice = choose(parsed.font_page).unwrap_or_default();
            }
            let _ = os2_lock.set(Some(parsed));
        }
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let outlines = Outlines::open(&font, id, &head, &hhea, hmtx.clone(), &mut glyph_count)?;
        Ok(Face {
            directory,
            id,
            head,
            glyph_count,
            hhea,
            cmap,
            choice,
            hmtx,
            outlines,
            bare_cff: None,
            matrices,
            name_range: OnceLock::new(),
            os2: os2_lock,
            vertical: OnceLock::new(),
            fvar: OnceLock::new(),
            avar: OnceLock::new(),
            gvar: OnceLock::new(),
            hvar: OnceLock::new(),
            vvar: OnceLock::new(),
            mvar: OnceLock::new(),
            variations: OnceLock::new(),
            logged: AtomicBool::new(false),
            shaping: OnceLock::new(),
            layout: OnceLock::new(),
            math: OnceLock::new(),
            base: OnceLock::new(),
            svg: Default::default(),
            formats: OnceLock::new(),
            strikes: OnceLock::new(),
            states: OnceLock::new(),
            planar: OnceLock::new(),
            data,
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

    /// What the shaper keeps for the face, with `morx` checked on the first call if
    /// that serves it. O(1), and once O(bytes of `morx`).
    pub(crate) fn shaping(&self) -> &Kept {
        self.shaping.get_or_init(|| Kept::new(&self.font()))
    }

    /// What paragraph layout keeps for the face, created on the first layout that uses it. O(1).
    pub(crate) fn layout_machine(&self) -> &Arc<Mutex<crate::layout::Machine>> {
        self.layout
            .get_or_init(|| Arc::new(Mutex::new(crate::layout::Machine::new())))
    }

    /// The face's SVG-in-OpenType documents, each parsed on the first
    /// glyph that needs it. O(1).
    pub(crate) fn svg_documents(&self) -> &crate::color::svg::Documents {
        &self.svg
    }

    /// The forms the face's glyphs take besides their outlines, found on
    /// the first call. O(as for [`crate::atlas::Formats`]'s reading) once.
    pub(crate) fn formats(&self) -> &crate::atlas::Formats {
        self.formats
            .get_or_init(|| Box::new(crate::atlas::Formats::of(self)))
    }

    /// The face's colour bitmap strikes, ordered by size on the first
    /// call. O(s log s) once for s strikes.
    pub(crate) fn color_strikes(&self) -> &crate::bitmap::Strikes {
        self.strikes
            .get_or_init(|| Box::new(crate::bitmap::Strikes::of(self)))
    }

    /// Its number among the faces of the process, which its log lines
    /// name. O(1).
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    pub fn axes(&self) -> &[Axis] {
        self.fvar().map_or(&[], |(fvar, _)| &fvar.axes)
    }

    /// The named instances, each read as it is asked for: O(t) once for t
    /// tables, and O(a) for each instance of a axes.
    pub fn named_instances(&self) -> impl Iterator<Item = NamedInstance> + '_ {
        let fvar = self.fvar();
        let table = fvar.map_or(&[][..], |(_, range)| &self.data[range.clone()]);
        fvar.into_iter().flat_map(|(fvar, _)| fvar.instances(table))
    }

    fn bytes(&self, range: &Option<Range<usize>>) -> Option<&[u8]> {
        range.clone().map(|range| &self.data[range])
    }

    /// The glyph of `c`, `None` when the face does not cover it. O(log s)
    /// for s `cmap` segments.
    pub fn glyph(&self, c: char) -> Option<u16> {
        let table = self.bytes(&self.cmap)?;
        cmap::glyph(table, &self.choice, u32::from(c)).filter(|&glyph| glyph < self.glyph_count)
    }

    /// The glyph `cmap` maps `c` to, also when it lies past `maxp`'s
    /// count, as shaping maps characters, like HarfBuzz; such a glyph
    /// draws `.notdef`. O(log s).
    pub fn cmap_glyph(&self, c: char) -> Option<u16> {
        let table = self.bytes(&self.cmap)?;
        cmap::glyph(table, &self.choice, u32::from(c))
    }

    /// What `cmap` format 14 maps `c` followed by `selector` to. O(log v +
    /// log m).
    pub fn variant(&self, c: char, selector: char) -> Variant {
        match self.bytes(&self.cmap) {
            Some(table) => cmap::variant(table, &self.choice, u32::from(c), u32::from(selector)),
            None => Variant::NotFound,
        }
    }

    /// The string of name ID `id`. O(t + r) once for t tables and r records
    /// to check sort order, then O(log r + l) for Windows English hits on
    /// spec-sorted tables, else O(r + l).
    pub fn name(&self, id: u16) -> Option<String> {
        let (range, sorted) = self
            .name_range
            .get_or_init(|| {
                let range = self.font().place(tag::NAME)?;
                let sorted = name::is_sorted(&self.data[range.clone()]);
                Some((range, sorted))
            })
            .as_ref()?;
        name::name_sorted(&self.data[range.clone()], id, *sorted)
            .ok()
            .flatten()
    }

    /// The `cmap` subtable of `platform` and `encoding`, read by its own
    /// codes, `None` without one: where [`Face::glyph`] maps a character
    /// through the subtable that serves it best, this gives the one asked
    /// for, as PDF does to find a TrueType font's glyphs. O(r) for r encoding
    /// records.
    pub fn cmap_subtable(&self, platform: u16, encoding: u16) -> Option<Subtable<'_>> {
        let table = self.bytes(&self.cmap)?;
        Subtable::find(table, platform, encoding, self.glyph_count)
    }

    /// Calls `visit` with each character that the face maps and its glyph,
    /// as [`Face::glyph`] gives it, in no order and some maybe twice. O(s + n)
    /// for s segments or groups of `cmap` and n covered code points.
    pub fn characters(&self, visit: impl FnMut(char, u16)) {
        let Some(table) = self.bytes(&self.cmap) else {
            return;
        };
        cmap::characters(table, &self.choice, self.glyph_count, visit);
    }

    /// The names of the glyphs, `None` for a face without any: those of a
    /// name-keyed CFF font's charset, else those of `post`. Returned lazily
    /// with zero heap allocations on creation. O(1) for `post`, O(d) for the
    /// CFF Top DICT.
    pub fn glyph_names(&self) -> Option<GlyphNames<'_>> {
        if let Some(cff_data) = self.cff1_bytes()
            && let Some((count, charset, strings)) = cff::naming_header(cff_data)
        {
            return Some(GlyphNames::from_cff(cff_data, count, charset, strings));
        }
        glyph_names::GlyphNames::from_post(self.font().table(tag::POST)?, self.glyph_count)
    }

    /// The raw bytes of a bare or SFNT `CFF ` table (not `CFF2`, and only when
    /// the face draws from `CFF ` rather than `glyf` or `CFF2`). O(1) for bare
    /// CFF, O(t) for t tables.
    fn cff1_bytes(&self) -> Option<&[u8]> {
        if self.bare_cff.is_some() {
            return Some(&self.data);
        }
        if self.outlines.is_glyf() {
            return None;
        }
        let font = self.font();
        if font.place(Tag::new(b"CFF2")).is_some() {
            return None;
        }
        font.table(tag::CFF)
    }

    /// The built-in encoding of a name-keyed CFF font: the glyph of each
    /// code, 0 for a code without one. `None` for any other face. It is read
    /// at each call with zero heap allocations. O(g) for g glyphs.
    pub fn encoding(&self) -> Option<[u16; 256]> {
        if let Some(cff) = &self.bare_cff {
            return cff.encoding(&self.data);
        }
        cff::encoding_of(self.cff1_bytes()?)
    }

    /// The glyphs of a CID-keyed CFF font by CID, `None` for any other face,
    /// which tells the two kinds of CFF font apart. Stored compactly as runs.
    /// O(r log r) for r charset runs.
    pub fn cids(&self) -> Option<Cids> {
        if let Some(cff) = &self.bare_cff {
            return cff.cids(&self.data);
        }
        cff::cids_of(self.cff1_bytes()?)
    }

    /// `STAT`, when the face has a valid one. O(a + v).
    pub fn stat(&self) -> Option<Stat> {
        Stat::parse(self.font().table(tag::STAT)?).ok()
    }

    /// Whether the face's glyphs make sense only once their bytecode has run,
    /// which FæType never does: it draws them with their strokes strewn about.
    /// Some Chinese fonts of the 1990s are such. Discovery leaves one out
    /// where it finds it, so that another font draws the text. O(g + c) for g
    /// glyphs of c component records.
    pub fn needs_bytecode(&self) -> bool {
        self.outlines.needs_bytecode(&self.data)
    }

    /// `gasp`'s behavior at `ppem` pixels per em, 0 without the table.
    /// O(t + r) for t tables and r ranges.
    pub fn gasp(&self, ppem: u16) -> u16 {
        self.font()
            .table(tag::GASP)
            .and_then(|table| metrics::gasp(table, ppem).ok())
            .unwrap_or(0)
    }

    /// The `MATH` table, `None` when the face has none or its header is
    /// malformed. Subtables are validated lazily on read. O(1) to check the
    /// header ([`math::check_header`]).
    fn math(&self) -> Option<&[u8]> {
        let range = self.math.get_or_init(|| {
            self.font()
                .valid(tag::MATH, |table| math::check_header(table).is_ok())
        });
        self.bytes(range)
    }

    /// The `BASE` table, `None` when the face has none or a malformed one,
    /// which is ignored for the face. O(n) on the first call to check its n
    /// bytes ([`base::check`]), O(1) after.
    fn base(&self) -> Option<&[u8]> {
        let range = self.base.get_or_init(|| {
            self.font()
                .valid(tag::BASE, |table| base::check(table).is_ok())
        });
        self.bytes(range)
    }

    /// Whether the face is a CJK face, as OpenType's baseline tag registry
    /// asks for its ideographic em box: one whose `OS/2` code page ranges
    /// name a Japanese, Chinese, or Korean code page (bits 17 to 21:
    /// 932, 936, 949, 950, and 1361). O(1).
    fn cjk(&self) -> bool {
        self.os2()
            .and_then(|os2| os2.code_pages)
            .is_some_and(|pages| pages & (0x1f << 17) != 0)
    }

    /// `GDEF`, `None` without one that parses. O(t) for t tables.
    pub(crate) fn gdef(&self) -> Option<Gdef<'_>> {
        Gdef::parse(self.font().table(tag::GDEF)?).ok()
    }

    /// The item variation store of `GDEF`, which the VariationIndex tables
    /// of the layout tables and `MATH` index, `None` without a valid one.
    /// O(as for [`Face::gdef`]).
    fn gdef_store(&self) -> Option<Store<'_>> {
        Store::new(self.gdef()?.store?).ok()
    }

    /// `hmtx`, checked when the face opened. O(1).
    fn hmtx(&self) -> Metrics<'_> {
        Metrics::checked(&self.data[self.hmtx.clone()], self.hhea.metrics)
    }

    /// Parsed `fvar` and its byte range, `None` without a valid `fvar`.
    /// O(t + a) once for t tables and a axes, then O(1).
    fn fvar(&self) -> Option<(&Fvar, &Range<usize>)> {
        self.fvar
            .get_or_init(|| {
                let font = self.font();
                let range = font.place(tag::FVAR)?;
                let fvar = Fvar::parse(&self.data[range.clone()]).ok()?;
                Some((fvar, range))
            })
            .as_ref()
            .map(|(fvar, range)| (fvar, range))
    }

    /// `avar` byte range, validated lazily. O(t + a) once, then O(1).
    fn avar_range(&self) -> Option<&Range<usize>> {
        self.avar
            .get_or_init(|| {
                let (fvar, _) = self.fvar()?;
                let axes = fvar.axes.len();
                (axes > 0).then_some(())?;
                self.font().valid(tag::AVAR, |t| Avar::new(t, axes).is_ok())
            })
            .as_ref()
    }

    /// `variations()` shim kept solely for `face/vertical.rs`. O(t) once, then O(1).
    fn variations(&self) -> Option<&Variations> {
        self.variations
            .get_or_init(|| {
                self.fvar()?;
                Some(Box::new(Variations {
                    vvar: self.vvar_range().cloned(),
                }))
            })
            .as_deref()
    }

    /// `HVAR` byte range, validated lazily. O(t) once, then O(1).
    fn hvar_range(&self) -> Option<&Range<usize>> {
        self.hvar
            .get_or_init(|| {
                let (fvar, _) = self.fvar()?;
                (!fvar.axes.is_empty()).then_some(())?;
                self.font()
                    .valid(tag::HVAR, |t| var::Metrics::new(t).is_ok())
            })
            .as_ref()
    }

    /// `VVAR` byte range, validated lazily. O(t) once, then O(1).
    fn vvar_range(&self) -> Option<&Range<usize>> {
        self.vvar
            .get_or_init(|| {
                let (fvar, _) = self.fvar()?;
                (!fvar.axes.is_empty()).then_some(())?;
                self.font()
                    .valid(tag::VVAR, |t| var::Metrics::new(t).is_ok())
            })
            .as_ref()
    }

    /// `HVAR`, `None` without a valid one. O(1) after first call.
    fn hvar(&self) -> Option<var::Metrics<'_>> {
        let range = self.hvar_range()?;
        Some(var::Metrics::checked(&self.data[range.clone()]))
    }

    /// `gvar`, as [`Face::hvar`].
    fn gvar(&self) -> Option<Gvar<'_>> {
        self.gvar_in(&self.data)
    }

    #[inline(always)]
    fn gvar_in<'a>(&self, data: &'a [u8]) -> Option<Gvar<'a>> {
        let (fvar, _) = self.fvar()?;
        let axes = fvar.axes.len();
        let range = self
            .gvar
            .get_or_init(|| {
                (axes > 0).then_some(())?;
                self.font().valid(tag::GVAR, |t| Gvar::new(t, axes).is_ok())
            })
            .as_ref()?;
        Gvar::new(&data[range.clone()], axes).ok()
    }

    /// `VVAR`, as [`Face::hvar`].
    fn vvar(&self) -> Option<var::Metrics<'_>> {
        let range = self.vvar_range()?;
        Some(var::Metrics::checked(&self.data[range.clone()]))
    }

    /// `MVAR`, as [`Face::hvar`].
    fn mvar(&self) -> Option<Mvar<'_>> {
        let range = self
            .mvar
            .get_or_init(|| {
                let (fvar, _) = self.fvar()?;
                (!fvar.axes.is_empty()).then_some(())?;
                self.font().valid(tag::MVAR, |t| Mvar::new(t).is_ok())
            })
            .as_ref()?;
        Mvar::new(&self.data[range.clone()]).ok()
    }

    /// Where the vertical tables lie, `None` without any. O(t) for t tables on
    /// the first call, then O(1).
    fn vertical(&self) -> Option<&Vertical> {
        let read = || {
            let font = self.font();
            let vhea = font.table(tag::VHEA);
            let long = vhea.and_then(|table| Some(Header::parse(table).ok()?.metrics));
            let vmtx = long.and_then(|long| {
                let valid = |table: &[u8]| Metrics::new(table, long).is_ok();
                Some((font.valid(tag::VMTX, valid)?, long))
            });
            let vorg = font.valid(tag::VORG, |table| Vorg::new(table).is_ok());
            (vmtx.is_some() || vorg.is_some()).then(|| Box::new(Vertical { vmtx, vorg }))
        };
        self.vertical.get_or_init(read).as_deref()
    }

    /// `vmtx`, `None` without a valid one. O(1) after [`Face::vertical`].
    fn vmtx(&self) -> Option<Metrics<'_>> {
        self.vmtx_in(&self.data)
    }

    #[inline(always)]
    fn vmtx_in<'a>(&self, data: &'a [u8]) -> Option<Metrics<'a>> {
        let (place, long) = self.vertical()?.vmtx.clone()?;
        Some(Metrics::checked(&data[place], long))
    }

    /// `VORG`, as [`Face::vmtx`].
    fn vorg(&self) -> Option<Vorg<'_>> {
        Vorg::new(self.bytes(&self.vertical()?.vorg)?).ok()
    }

    /// `OS/2`, `None` without a valid one. O(t) for t tables once, then O(1).
    pub fn os2(&self) -> Option<&Os2> {
        self.os2.get_or_init(|| os2(&self.font())).as_ref()
    }

    /// `post`, `None` without a valid one. O(t) for t tables.
    pub fn post(&self) -> Option<Post> {
        Post::parse(self.font().table(tag::POST)?).ok()
    }

    /// Whether it has something to draw: outlines, the strikes of a bitmap font, or
    /// colour pictures. [`Face::parse`] also accepts a face with none of them, and one
    /// with a CFF table of which no glyph can be read, as it leaves that table to the
    /// first glyph. Such a face draws nothing. So ask this of a font that someone else
    /// chose, such as a file that is dropped on your window, before you use it.
    /// Discovery never gives you such a face.
    ///
    /// O(1) with `glyf`. A CFF table takes O(b) for the b bytes of its directories on the
    /// first call, and then O(f) for the f fonts within it up to the first that can be
    /// read. Without outlines, O(t + r + s) for t tables, r `SVG ` records and s strikes.
    pub fn can_draw(&self) -> bool {
        let bare_ok = self
            .bare_cff
            .as_ref()
            .is_some_and(|cff| (0..cff.fonts()).any(|font| cff.private(&self.data, font).is_ok()));
        bare_ok
            || self.outlines.can_draw(&self.data)
            || crate::color::has_pictures(self)
            || crate::bitmap::coverage_sizes(self).contains(&true)
    }

    /// The CFF font index of `glyph`, restricted to `CFF ` (not `CFF2`) when
    /// `cff1` is set. O(log r) for r FDSelect ranges.
    fn cff_font(&self, glyph: u16, cff1: bool) -> Option<usize> {
        if let Some(cff) = &self.bare_cff {
            return Some(cff.font(&self.data, glyph).unwrap_or(0));
        }
        self.outlines.font(&self.data, glyph, cff1)
    }

    /// The matrix that takes `glyph`'s charstring to font units, `None` for
    /// one in font units. O(log r) for r FDSelect ranges.
    #[cold]
    fn matrix(&self, glyph: u16) -> Option<&Affine> {
        self.matrices.get(self.cff_font(glyph, true)?)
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
    hash: u64,
    /// What it has away from the default location.
    varied: Option<Box<Varied>>,
    /// The records of `GSUB`'s and `GPOS`'s feature variations that hold
    /// at the instance, on the first shaping call.
    variations: OnceLock<[Option<u32>; 2]>,
    /// The height of a vertical line without `vmtx` and its ascender, on first
    /// use.
    line: OnceLock<[f32; 2]>,
    /// Grid fitting's per-face metrics, on the first fitted glyph.
    fit: OnceLock<Globals>,
}

/// A location other than the default one, and what the face's tables say there,
/// each on its first use.
#[derive(Default)]
struct Varied {
    /// Normalised 2.14 coordinates and the scalars of `gvar` and `CFF2`.
    outlines: At,
    /// Region scalars of the stores of these tables, `GDEF`'s for the layout
    /// tables and `MATH`.
    hvar: Scalars,
    mvar: Scalars,
    gdef: Scalars,
    base: Scalars,
    vvar: Scalars,
    /// The deltas of the advances read, on the first one.
    deltas: OnceLock<Deltas>,
    /// Per-glyph 2-bit outline states at these coordinates.
    states: OnceLock<GlyphStates>,
    /// Bounded FIFO cache of planarised overlapping outlines at these
    /// coordinates.
    planar: OnceLock<RwLock<PlanarCache>>,
}

type Scalars = OnceLock<Vec<f32>>;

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
/// or `vmtx` down a vertical one, and glyph count, whether that table alone
/// gives them, and what does so off the default location: its face's `HVAR` or
/// the outlines.
#[derive(Clone, Copy)]
pub(crate) struct Advances<'a> {
    instance: &'a FaceInstance,
    table: Metrics<'a>,
    glyph_count: u16,
    plain: bool,
    vertical: bool,
    bare_cff: bool,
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
        if self.bare_cff && !self.vertical {
            return self.instance.advance(glyph, scratch);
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
    outline: outline::Scratch,
    cff: outline::cff::Scratch,
    commands: Vec<Command>,
    fit: fit::Scratch,
    /// The fitting metrics of the instance, size, in bits of device pixels
    /// per em, and reference last fitted with it.
    scaled: Option<(Weak<Instance>, u32, Reference, fit::ScaledStyle)>,
    /// The last outline load's decoder work.
    work: u64,
    figure: Figure,
    drawer: Drawer,
    arena: crate::raster::edges::trace::TraceArena,
    paint: crate::paint::PaintScratch,
    planar: PlanarScratch,
    /// Last planarised glyph drawn by this scratch, keyed by `(Instance::id, glyph)`.
    last_planar: Option<(u64, u16, Arc<PlanarGlyph>)>,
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
        &self.outline.hints
    }

    /// What fills the glyph of the last [`FaceInstance::raster`] with it;
    /// empty for one that draws nothing.
    pub fn figure(&self) -> &Figure {
        &self.figure
    }

    /// Draws the coverage of [`Scratch::figure`] to `out`, rows `stride` bytes
    /// apart ([`Figure::draw`]).
    ///
    /// # Panics
    ///
    /// When `out` is too short for its raster.
    pub fn fill(&mut self, out: &mut [u8], stride: usize) {
        self.figure.draw(&mut self.drawer, out, stride);
    }

    /// The stems the last fitted load placed, each its lower and upper
    /// edge in font units.
    pub fn fitted_stems(&self) -> &[[f32; 2]] {
        self.fit.stems()
    }

    /// Takes its reusable [`crate::raster::edges::trace::Trace`], outline
    /// command buffer, and [`crate::raster::edges::trace::TraceArena`] out of
    /// the scratch for a picture compilation. O(1).
    pub(crate) fn take_picture_buffers(
        &mut self,
    ) -> (
        crate::raster::edges::trace::Trace,
        Vec<Command>,
        crate::raster::edges::trace::TraceArena,
    ) {
        let trace = self.figure.take_trace();
        let mut commands = take(&mut self.commands);
        commands.clear();
        let mut arena = take(&mut self.arena);
        arena.clear();
        (trace, commands, arena)
    }

    /// Restores buffers taken with [`Scratch::take_picture_buffers`], dropping
    /// oversized temporary allocations so one huge colour glyph does not pin
    /// peak memory across subsequent calls. O(1).
    pub(crate) fn put_picture_buffers(
        &mut self,
        mut trace: crate::raster::edges::trace::Trace,
        mut commands: Vec<Command>,
        mut arena: crate::raster::edges::trace::TraceArena,
    ) {
        if commands.capacity() > 512 {
            commands = Vec::new();
        }
        if trace.bytes_kept() > 16 * 1024 {
            trace = crate::raster::edges::trace::Trace::default();
        }
        if arena.bytes_kept() > 16 * 1024 {
            arena = crate::raster::edges::trace::TraceArena::default();
        }
        self.figure.put_trace(trace);
        self.commands = commands;
        self.arena = arena;
    }

    /// Its reusable [`Drawer`] and [`crate::paint::PaintScratch`], shrinking
    /// oversized temporary allocations after use if needed. O(1).
    pub(crate) fn paint_mut(&mut self) -> (&mut Drawer, &mut crate::paint::PaintScratch) {
        (&mut self.drawer, &mut self.paint)
    }

    /// Takes the reusable [`Drawer`] and [`crate::paint::PaintScratch`] out of
    /// `self` so outline loading and streaming painting can borrow disjointly.
    /// O(1).
    pub(crate) fn take_paint_buffers(&mut self) -> (Drawer, crate::paint::PaintScratch) {
        (take(&mut self.drawer), take(&mut self.paint))
    }

    /// Restores buffers taken with [`Self::take_paint_buffers`] and trims
    /// oversized allocations. O(1).
    pub(crate) fn put_paint_buffers(&mut self, drawer: Drawer, paint: crate::paint::PaintScratch) {
        self.drawer = drawer;
        self.paint = paint;
        self.trim_drawer();
    }

    /// Releases oversized buffers held by [`Scratch::drawer`],
    /// [`Scratch::paint`], and [`Scratch::planar`] after a large picture draw.
    /// O(1).
    pub(crate) fn trim_drawer(&mut self) {
        self.drawer.trim(16 * 1024);
        self.paint.trim(8, 16 * 1024);
        if self.planar.bytes_kept() > 256 * 1024 {
            self.planar = PlanarScratch::default();
        }
    }
}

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
        let place = || {
            let (fvar, _) = face.fvar()?;
            let axes = &fvar.axes;
            let avar = face.avar_range().map(|range| &face.data[range.clone()]);
            let avar = avar.and_then(|table| Avar::new(table, axes.len()).ok());
            let coords = variation::normalize(axes, avar.as_ref(), settings);
            let varied = coords.iter().any(|&coord| coord != 0);
            varied.then(|| {
                Box::new(Varied {
                    outlines: At::new(coords),
                    ..Varied::default()
                })
            })
        };
        // Without a setting every axis is at its default.
        let varied = if settings.is_empty() { None } else { place() };
        let coords = varied.iter().flat_map(|its| &its.outlines.coords);
        // FNV-1a over the face's identity and the coordinates.
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for word in std::iter::once(face.id).chain(coords.map(|&c| c as u32 as u64)) {
            for byte in word.to_le_bytes() {
                hash = (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
            }
        }
        static NEXT: AtomicU64 = AtomicU64::new(1);
        FaceInstance(Arc::new(Instance {
            face,
            id: NEXT.fetch_add(1, Ordering::Relaxed),
            hash,
            varied,
            variations: OnceLock::new(),
            line: OnceLock::new(),
            fit: OnceLock::new(),
        }))
    }

    /// The region scalars at the instance of the store that `find` finds, kept
    /// where `kept` says; none at the default location. O(r × a) once for r
    /// regions and a axes.
    fn scalars<'a>(
        &'a self,
        kept: impl FnOnce(&Varied) -> &Scalars,
        find: impl FnOnce(&'a Face) -> Option<Store<'a>>,
    ) -> &'a [f32] {
        let Some(varied) = &self.0.varied else {
            return &[];
        };
        let scalars = || find(&self.0.face).map(|store| store.scalars(&varied.outlines.coords));
        kept(varied).get_or_init(|| scalars().unwrap_or_default())
    }

    /// The region scalars of `GDEF`'s variation store at the instance,
    /// empty at the default location or without one. O(r × a) once.
    pub fn layout_scalars(&self) -> &[f32] {
        self.scalars(|its| &its.gdef, Face::gdef_store)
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
    /// per em ([`MathTable`]), `None` when the face has none or its header
    /// is malformed. Subtables are validated lazily on read. O(1) on the
    /// face's first call to check the 10-byte header, and at a varied
    /// instance O(r × a) on its first call for the region scalars of
    /// `GDEF`'s store ([`FaceInstance::layout_scalars`]); O(1) after.
    pub fn math(&self, size: f32) -> Option<MathTable<'_>> {
        let face = &self.0.face;
        let data = face.math()?;
        let (store, scalars) = match &self.0.varied {
            None => (None, &[][..]),
            Some(varied) => {
                let mut store = None;
                let scalars = varied
                    .gdef
                    .get_or_init(|| {
                        store = face.gdef_store();
                        store
                            .as_ref()
                            .map(|s| s.scalars(&varied.outlines.coords))
                            .unwrap_or_default()
                    })
                    .as_slice();
                let store = match scalars {
                    [] => None,
                    _ => store.or_else(|| face.gdef_store()),
                };
                (store, scalars)
            }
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
        let scalars = self.scalars(|its| &its.base, |_| base::variation_store(data));
        let store = match scalars {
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
        let em_box = face.os2().filter(|_| face.cjk()).and_then(|os2| {
            let bottom = self.descender(os2.typo_descender?);
            let top = self.ascender(os2.typo_ascender?);
            Some((bottom * scale, top * scale))
        });
        Baselines::new(own, default_script, dominant_baseline(script), size, em_box)
    }

    /// The normalized 2.14 coordinates, one per axis, and none at the default
    /// location.
    pub fn coords(&self) -> &[i32] {
        self.0
            .varied
            .as_ref()
            .map_or(&[], |its| &its.outlines.coords)
    }

    fn varied(&self) -> bool {
        self.0.varied.is_some()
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
    /// regions, and O(as for [`outline::glyf::phantoms`]) without it.
    pub fn advance(&self, glyph: u16, scratch: &mut Scratch) -> f32 {
        // As [`Advances::get`] reads it, without building the reader whole
        // for one glyph.
        let face = &self.0.face;
        if glyph >= face.glyph_count {
            return 0.0;
        }
        if let Some(cff) = &face.bare_cff {
            return bare_advance(&face.data, cff, &face.matrices, glyph, scratch);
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
        static EMPTY_HMTX: [u8; 4] = [0; 4];
        let face = &self.0.face;
        let varied = self.varied();
        let bare_cff = face.bare_cff.is_some();
        let hvar = if varied { face.hvar() } else { None };
        Advances {
            instance: self,
            table: if bare_cff {
                Metrics::checked(&EMPTY_HMTX, 1)
            } else {
                face.hmtx()
            },
            glyph_count: face.glyph_count,
            plain: !varied && !bare_cff,
            vertical: false,
            bare_cff,
            by_outlines: varied && hvar.is_none() && face.gvar().is_some(),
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
        let Some(varied) = &self.0.varied else {
            return base;
        };
        if hvar.is_none() && face.gvar().is_none() {
            return base;
        }
        let deltas = varied.deltas.get_or_init(Deltas::default);
        let delta = deltas.get(glyph, || match hvar {
            Some(hvar) => round(hvar.advance(glyph, self.hvar_scalars())),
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
    /// without `glyf`. O(as for [`outline::glyf::phantoms`]).
    fn phantoms(&self, glyph: u16, scratch: &mut Scratch) -> Option<Result<[Point; 4]>> {
        let face = &self.0.face;
        let mut work = Work::new(MAX_PHANTOM_WORK);
        let phantoms = face.outlines.phantoms(
            &face.data,
            self.at(),
            |d| face.vmtx_in(d),
            |d| face.gvar_in(d),
            glyph,
            &mut scratch.outline,
            &mut work,
        )?;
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
        let limit = self.limit();
        let mvar = if self.varied() {
            face.mvar()
                .map(|mvar| (mvar, self.scalars(|its| &its.mvar, |_| Some(mvar.store))))
        } else {
            None
        };
        let vary = |value: i16, tag: &[u8; 4]| {
            let delta = mvar
                .as_ref()
                .map_or(0.0, |(mvar, scalars)| mvar.delta(Tag::new(tag), scalars));
            (f32::from(value) + delta).clamp(-limit, limit)
        };
        let hhea = (face.hhea.ascender, face.hhea.descender, face.hhea.line_gap);
        let os2 = face.os2();
        let typo =
            os2.and_then(|os2| Some((os2.typo_ascender?, os2.typo_descender?, os2.typo_line_gap?)));
        let windows =
            os2.and_then(|os2| Some((os2.win_ascent? as i16, os2.win_descent? as i16, 0)));
        let prefers_typo = |os2: &Os2| os2.selection & Os2::USE_TYPO_METRICS != 0;
        let chosen = typo
            .filter(|_| os2.is_some_and(prefers_typo))
            .unwrap_or(hhea);
        let (ascender, descender, line_gap) = [Some(chosen), typo, windows]
            .into_iter()
            .flatten()
            .find(|&(ascender, descender, _)| (ascender, descender) != (0, 0))
            .unwrap_or(chosen);
        FaceMetrics {
            units_per_em: face.head.units_per_em,
            ascender: vary(ascender, b"hasc").abs(),
            descender: -vary(descender, b"hdsc").abs(),
            line_gap: vary(line_gap, b"hlgp"),
            x_height: os2.and_then(|os2| os2.x_height).map(|h| vary(h, b"xhgt")),
            cap_height: os2.and_then(|os2| os2.cap_height).map(|h| vary(h, b"cpht")),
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
        let mvar = if self.varied() {
            self.0.face.mvar()
        } else {
            None
        };
        let delta = mvar.map_or(0.0, |mvar| {
            let scalars = self.scalars(|its| &its.mvar, |face| Some(face.mvar()?.store));
            mvar.delta(Tag::new(tag), scalars)
        });
        let limit = self.limit();
        (f32::from(value) + delta).clamp(-limit, limit)
    }

    #[inline(always)]
    fn at(&self) -> Option<&At> {
        self.0.varied.as_deref().map(|its| &its.outlines)
    }

    /// The region scalars of `HVAR`'s store. O(as [`FaceInstance::scalars`]).
    fn hvar_scalars(&self) -> &[f32] {
        self.scalars(|its| &its.hvar, |face| Some(face.hvar()?.store))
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
        let mut work = Work::new(limit);
        let drawn = if let Some(cff) = &face.bare_cff {
            let source = crate::outline::cff::Source {
                data: &face.data,
                cff,
                store: None,
                scalars: &[],
            };
            let mut pen = crate::outline::Pen::new(out, transform, face.head.units_per_em);
            crate::outline::cff::outline_into(
                &source,
                glyph,
                &mut scratch.outline.hints,
                &mut scratch.cff,
                &mut pen,
                &mut work,
            )
        } else {
            face.outlines.commands(
                &face.data,
                self.at(),
                |d| face.vmtx_in(d),
                |d| face.gvar_in(d),
                glyph,
                transform,
                &mut scratch.outline,
                &mut work,
                out,
            )
        };
        scratch.work = work.spent;
        drawn
    }

    /// Grid fitting's metrics of the instance, set up on the first call.
    /// O(b) once for the b bytes of its CFF Private DICTs' alignment zones.
    pub fn fit_globals(&self) -> &Globals {
        self.0.fit.get_or_init(|| {
            let (face, limit) = (&self.0.face, self.limit());
            let blues = if let Some(cff) = &face.bare_cff {
                (0..cff.fonts())
                    .map(|font| {
                        cff.hint_values(&face.data, font, &[])
                            .ok()
                            .as_ref()
                            .map_or_else(Blues::default, |values| Blues::new(values, limit))
                    })
                    .collect()
            } else {
                face.outlines.hint_values(&face.data, self.at(), |values| {
                    values.map_or_else(Blues::default, |values| Blues::new(values, limit))
                })
            };
            Globals::new(face.head.units_per_em, blues)
        })
    }

    /// Grid fitting's zones and standard stem height by `reference`, measured
    /// when first asked for. A reference character past
    /// [`MAX_REFERENCE_WORK`] counts as one the face lacks, and so does each
    /// of a face whose `cmap` is a 3/0 subtable of the Symbol encoding without
    /// a Windows 3.1 font page, whose characters are pictures. O(1) after
    /// [`FaceInstance::fit_globals`], and once for each reference its
    /// characters' loads ([`Globals::style`]).
    pub fn fit_style(&self, reference: Reference) -> &fit::Style {
        let (scratch, out) = (&mut Scratch::default(), &mut Vec::new());
        self.fit_style_within(reference, MAX_REFERENCE_WORK, scratch, out)
    }

    /// [`FaceInstance::fit_style`] with the reference characters loaded
    /// within `left` units of decoder work, each at the end of `out` for as
    /// long as it is read. What `scratch` tells of its last load stays.
    /// O(as for it).
    fn fit_style_within(
        &self,
        reference: Reference,
        mut left: u64,
        scratch: &mut Scratch,
        out: &mut Vec<Command>,
    ) -> &fit::Style {
        let (face, globals, start) = (&self.0.face, self.fit_globals(), out.len());
        let pictures = matches!(face.choice.subtable, Some((_, _, cmap::Encoding::Symbol)));
        let (hints, mut fit) = (take(&mut scratch.outline.hints), take(&mut scratch.fit));
        let work = scratch.work;
        let style = globals.style(reference, &mut fit, &mut |c, points| {
            let Some(glyph) = face.glyph(c).filter(|_| !pictures) else {
                return false;
            };
            let limit = left.min(MAX_WORK);
            let loaded = self.outline_within(glyph, IDENTITY, scratch, out, limit);
            left = left.saturating_sub(scratch.work);
            points.load(&out[start..]);
            out.truncate(start);
            loaded.is_ok()
        });
        (scratch.outline.hints, scratch.fit, scratch.work) = (hints, fit, work);
        style
    }

    /// Draws `glyph` in font units into `out` as [`FaceInstance::outline`]
    /// does, grid-fitted under `mode` for `size` device pixels per em:
    /// only y coordinates move, each by at most a pixel at that size, and the
    /// commands stay as many and what they are. The pen lies on the grid, so
    /// that the outline at another phase is this one moved. O(p log s + s log
    /// s) for p points and s segments or stems beyond the load, O(s) more for
    /// each `hintmask`, plus what fitting measures of the instance for the
    /// first glyph fitted by each reference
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
        let Mode::Light(reference) = mode else {
            return Ok(());
        };
        let (face, globals) = (&self.0.face, self.fit_globals());
        let scale = size / globals.units_per_em();
        if out.len() == start {
            scratch.fit.clear();
            return Ok(());
        }
        // Stem hints are in the units of their charstring.
        if face.matrices.is_empty()
            && let Some(font) = face.cff_font(glyph, false)
        {
            let blues = globals.blues(font);
            let (commands, hints) = (&mut out[start..], &mut scratch.outline.hints);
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
        let (key, instance) = (size.to_bits(), Arc::as_ptr(&self.0));
        let kept = scratch.scaled.as_ref().is_some_and(|(of, size, last, _)| {
            std::ptr::eq(of.as_ptr(), instance) && *size == key && *last == reference
        });
        if !kept {
            let style = self.fit_style_within(reference, MAX_REFERENCE_WORK, scratch, out);
            let style = style.scaled(scale);
            scratch.scaled = Some((Arc::downgrade(&self.0), key, reference, style));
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
        if glyph >= face.glyph_count
            || (face.bare_cff.is_none() && !face.outlines.present(&face.data))
        {
            return None;
        }
        if !self.varied()
            && let Some(header) = face.outlines.header_bounds(&face.data, glyph)
        {
            return match header.ok()? {
                None => Some(Extents::default()),
                Some(bounds) => {
                    let [x0, y0, x1, y1] = bounds.map(i32::from);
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
        if face.outlines.is_glyf() && !(wide && high) {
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

    /// What fills `glyph` at `size` device pixels per em, its pen at
    /// `phase` device pixels right of and below a whole pixel, as
    /// `scratch`'s figure ([`Scratch::figure`]): all that its contours cover
    /// together. It is grid-fitted under `mode` before the phase
    /// offset, so a vertical phase other than 0, as text at a fractional
    /// vertical position takes, moves the fitted edges off the grid by it.
    /// Gives the pixels it takes, or `None`, the figure empty, when it covers
    /// no pixel. A glyph whose outline fails, reaches farther than
    /// [`raster::REACH`] pixels from its origin, or would take more than
    /// [`raster::max_fill`] at `size` to draw draws the face's `.notdef`, the
    /// failure logged once per face, and nothing when `.notdef` fails too.
    /// O(p log p + c² + n) for p outline points, the c of at most 512 curves
    /// that are compared, and the n pieces that they become.
    pub fn raster(
        &self,
        glyph: u16,
        size: f32,
        phase: [f32; 2],
        mode: Mode,
        scratch: &mut Scratch,
    ) -> Option<Raster> {
        self.raster_under(glyph, size, self.placed(size, phase, false), mode, scratch)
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
    ) -> Option<Raster> {
        self.raster_under(glyph, size, self.placed(size, phase, true), mode, scratch)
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
    ) -> Option<Raster> {
        match self.set_figure(glyph, size, transform, mode, scratch) {
            Err(_) if glyph != 0 => self
                .set_figure(0, size, transform, mode, scratch)
                .unwrap_or(None),
            drawn => drawn.unwrap_or(None),
        }
    }

    /// [`FaceInstance::raster_under`] of `glyph` alone: an error, logged once
    /// per face, with the figure empty, where that draws `.notdef` in its
    /// place. O(as for [`FaceInstance::raster`]).
    pub(crate) fn set_figure(
        &self,
        glyph: u16,
        size: f32,
        mut to: Transform,
        mode: Mode,
        scratch: &mut Scratch,
    ) -> Result<Option<Raster>> {
        let traced = if mode == Mode::None {
            self.0.face.place(glyph, &mut to);
            self.trace(glyph, scratch)
        } else {
            let mut commands = take(&mut scratch.commands);
            commands.clear();
            let drawn = self.draw(glyph, size, mode, to, scratch, &mut commands);
            scratch.figure.trace().set(commands.iter().copied());
            to = IDENTITY;
            scratch.commands = commands;
            drawn
        };
        let drawn = traced.and_then(|()| {
            let most = raster::max_fill(size);
            let drawn = scratch.figure.finish(&to, FillRule::NonZero, most);
            drawn.map_err(|_| Error::Limit("fill work"))
        });
        drawn.inspect_err(|&error| self.0.face.log_once(glyph, error))
    }

    /// Traces `glyph`'s unfitted outline in the units of its glyph data, within
    /// [`MAX_WORK`]. Uses the lock-free `CLEAN` fast path when certified,
    /// planarises overlapping outlines eagerly on first draw (`Draw #1 == Draw #N`),
    /// and falls back to numbered `trace` when planarisation declines.
    /// O(p) for clean glyphs; O(n² / 32 + m log m) on first overlapping draw.
    fn trace(&self, glyph: u16, scratch: &mut Scratch) -> Result<()> {
        let face = &self.0.face;
        scratch.work = 0;
        if glyph >= face.glyph_count {
            return Err(Error::Malformed("glyph past maxp's count"));
        }
        let states = self.glyph_states();
        match states.get(glyph) {
            STATE_CLEAN => self.trace_raw(glyph, scratch, false),
            STATE_FALLBACK => self.trace_raw(glyph, scratch, true),
            STATE_PLANAR => {
                let is_cff = self.is_cff();
                if let Some((inst_id, cached_gid, pg)) = &scratch.last_planar
                    && *inst_id == self.0.id
                    && *cached_gid == glyph
                {
                    let pg = Arc::clone(pg);
                    scratch.work = pg.work;
                    if is_cff {
                        scratch.outline.hints.clone_from(&pg.hints);
                    }
                    scratch.figure.set_planar(&pg);
                    return Ok(());
                }
                let cache = self.planar_cache();
                if let Some(pg) = cache
                    .read()
                    .unwrap_or_else(PoisonError::into_inner)
                    .get(glyph)
                {
                    scratch.work = pg.work;
                    if is_cff {
                        scratch.outline.hints.clone_from(&pg.hints);
                    }
                    scratch.figure.set_planar(&pg);
                    scratch.last_planar = Some((self.0.id, glyph, pg));
                    return Ok(());
                }
                // Evicted miss: deterministically re-planarise so Draw #N == Draw #1.
                if let Some(pg) = self.planarise_glyph(glyph, scratch, None) {
                    cache
                        .write()
                        .unwrap_or_else(PoisonError::into_inner)
                        .insert(glyph, Arc::clone(&pg));
                    scratch.work = pg.work;
                    scratch.figure.set_planar(&pg);
                    scratch.last_planar = Some((self.0.id, glyph, pg));
                    return Ok(());
                }
                states.set(glyph, STATE_FALLBACK);
                self.trace_raw(glyph, scratch, true)
            }
            _ => {
                self.trace_raw(glyph, scratch, true)?;
                if !scratch.figure.trace_numbered() {
                    states.set(glyph, STATE_CLEAN);
                    return Ok(());
                }
                let orig_work = scratch.work;
                if let Some(pg) = self.planarise_glyph(glyph, scratch, Some(orig_work)) {
                    self.planar_cache()
                        .write()
                        .unwrap_or_else(PoisonError::into_inner)
                        .insert(glyph, Arc::clone(&pg));
                    states.set(glyph, STATE_PLANAR);
                    scratch.figure.set_planar(&pg);
                    scratch.last_planar = Some((self.0.id, glyph, pg));
                } else {
                    states.set(glyph, STATE_FALLBACK);
                }
                Ok(())
            }
        }
    }

    /// Streams `glyph`'s unfitted font-unit outline into `scratch.figure.trace()`.
    /// O(p) for `p` outline points.
    fn trace_raw(&self, glyph: u16, scratch: &mut Scratch, number: bool) -> Result<()> {
        let face = &self.0.face;
        let trace = scratch.figure.trace();
        let mut work = Work::new(MAX_WORK);
        let drawn = if let Some(cff) = &face.bare_cff {
            let source = crate::outline::cff::Source {
                data: &face.data,
                cff,
                store: None,
                scalars: &[],
            };
            let mut pen = BareTrace::new(trace.pen(), face.head.units_per_em);
            crate::outline::cff::outline_with(
                &source,
                glyph,
                &mut scratch.outline.hints,
                &mut scratch.cff,
                &mut pen,
                &mut work,
            )
            .map(|()| {
                if number {
                    pen.pen.finish();
                } else {
                    pen.pen.finish_unnumbered();
                }
            })
        } else {
            face.outlines.trace(
                &face.data,
                self.at(),
                |d| face.vmtx_in(d),
                |d| face.gvar_in(d),
                glyph,
                &mut scratch.outline,
                &mut work,
                trace,
                number,
            )
        };
        scratch.work = work.spent;
        drawn
    }

    /// Extracts raw font-unit commands (without `face.place`) into a scratch
    /// buffer and planarises them without touching `scratch.figure.trace()`.
    /// When `fallback_work` is `Some`, restores that work value if command
    /// extraction fails. O(n² / 32 + m log m) for `n` curves and `m` split arcs.
    fn planarise_glyph(
        &self,
        glyph: u16,
        scratch: &mut Scratch,
        fallback_work: Option<u64>,
    ) -> Option<Arc<PlanarGlyph>> {
        let face = &self.0.face;
        let mut commands = take(&mut scratch.commands);
        commands.clear();
        let mut work = Work::new(MAX_WORK);
        let loaded = if let Some(cff) = &face.bare_cff {
            let source = crate::outline::cff::Source {
                data: &face.data,
                cff,
                store: None,
                scalars: &[],
            };
            let mut pen = crate::outline::Pen::new(&mut commands, IDENTITY, face.head.units_per_em);
            crate::outline::cff::outline_into(
                &source,
                glyph,
                &mut scratch.outline.hints,
                &mut scratch.cff,
                &mut pen,
                &mut work,
            )
        } else {
            face.outlines.commands(
                &face.data,
                self.at(),
                |d| face.vmtx_in(d),
                |d| face.gvar_in(d),
                glyph,
                IDENTITY,
                &mut scratch.outline,
                &mut work,
                &mut commands,
            )
        };
        scratch.work = work.spent;
        let is_cff = self.is_cff();
        let result = if loaded.is_ok() {
            let hints = if is_cff {
                scratch.outline.hints.clone()
            } else {
                Hints::default()
            };
            planarise(
                &commands,
                FillRule::NonZero,
                scratch.work,
                hints,
                &mut scratch.planar,
            )
            .map(Arc::new)
        } else {
            if let Some(orig) = fallback_work {
                scratch.work = orig;
            }
            None
        };
        if commands.capacity() > 4096 {
            commands = Vec::new();
        }
        if scratch.planar.bytes_kept() > 256 * 1024 {
            scratch.planar = PlanarScratch::default();
        }
        scratch.commands = commands;
        result
    }

    /// Whether this face stores CFF/CFF2/bare-CFF outlines that collect stem
    /// hints (as opposed to `glyf` outlines, which leave `scratch.outline.hints`
    /// untouched). O(1).
    #[inline(always)]
    fn is_cff(&self) -> bool {
        self.0.face.bare_cff.is_some() || !self.0.face.outlines.is_glyf()
    }

    /// The 2-bit outline state table for this instance's coordinates.
    /// O(1) after first allocation.
    #[inline(always)]
    fn glyph_states(&self) -> &GlyphStates {
        let slot = match &self.0.varied {
            Some(varied) => &varied.states,
            None => &self.0.face.states,
        };
        match slot.get() {
            Some(states) => states,
            None => slot.get_or_init(|| GlyphStates::new(self.0.face.glyph_count)),
        }
    }

    /// The bounded FIFO cache of planarised outlines for this instance's
    /// coordinates. O(1) after first allocation.
    #[inline(always)]
    fn planar_cache(&self) -> &RwLock<PlanarCache> {
        let slot = match &self.0.varied {
            Some(varied) => &varied.planar,
            None => &self.0.face.planar,
        };
        slot.get_or_init(|| RwLock::new(PlanarCache::new(PLANAR_CACHE_BYTES)))
    }

    /// Whether this face carries custom per-subfont CFF matrices (bare CFF
    /// without `head`). O(1).
    pub(crate) fn has_matrices(&self) -> bool {
        !self.0.face.matrices.is_empty()
    }

    /// Traces `glyph`'s unfitted outline in font units directly into `trace`,
    /// spending at most `limit` decoder work units. O(min(w, limit)) for w
    /// outline work units.
    pub(crate) fn trace_within(
        &self,
        glyph: u16,
        scratch: &mut Scratch,
        trace: &mut crate::raster::edges::trace::Trace,
        limit: u64,
    ) -> Result<()> {
        let face = &self.0.face;
        scratch.work = 0;
        if glyph >= face.glyph_count {
            return Err(Error::Malformed("glyph past maxp's count"));
        }
        let mut work = Work::new(limit);
        let drawn = if let Some(cff) = &face.bare_cff {
            let source = crate::outline::cff::Source {
                data: &face.data,
                cff,
                store: None,
                scalars: &[],
            };
            let mut pen = BareTrace::new(trace.pen(), face.head.units_per_em);
            crate::outline::cff::outline_with(
                &source,
                glyph,
                &mut scratch.outline.hints,
                &mut scratch.cff,
                &mut pen,
                &mut work,
            )
            .map(|()| pen.pen.finish())
        } else {
            face.outlines.trace(
                &face.data,
                self.at(),
                |d| face.vmtx_in(d),
                |d| face.gvar_in(d),
                glyph,
                &mut scratch.outline,
                &mut work,
                trace,
                true,
            )
        };
        scratch.work = work.spent;
        drawn
    }
}

impl PartialEq for FaceInstance {
    fn eq(&self, other: &FaceInstance) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
            || (self.0.face.id == other.0.face.id && self.coords() == other.coords())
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
            .field("coords", &self.coords())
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
    fn bare_cff_advances_readers_work_in_debug_builds() {
        let table = crate::container::cff::tests::boxes(vec![]).write();
        let face = Arc::new(Face::parse(Cow::Owned(table), 0).unwrap());
        let instance = FaceInstance::new(face, &[]);
        let mut scratch = Scratch::default();
        let across = instance.advances();
        assert_eq!(across.get(0, &mut scratch), 600.0);
        assert_eq!(across.get(1, &mut scratch), 600.0);
        assert_eq!(across.get(2, &mut scratch), 450.0);
        assert_eq!(across.get(3, &mut scratch), 0.0);
        let down = instance.vertical_advances();
        assert_eq!(down.get(0, &mut scratch), 1000.0);
        assert_eq!(down.get(3, &mut scratch), 0.0);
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
        let face = |encoding| {
            let mut cmap = Bytes::default();
            cmap.u16(0).u16(1).u16(3).u16(encoding).u32(12);
            let count = u16::from(b'z' - b'0') + 1;
            cmap.u16(6).u16(10 + 2 * count).u16(0);
            cmap.u16(u16::from(b'0')).u16(count);
            for _ in 0..count {
                cmap.u16(1);
            }
            instance(font_with(&[vec![], square()], vec![(b"cmap", cmap.0)]))
        };
        // The Symbol encoding's are pictures.
        assert!(face(0).fit_style(Reference::LATIN).zones.is_empty());
        let face = face(1);
        let mut scratch = Scratch::default();
        face.outline(1, IDENTITY, &mut scratch, &mut Vec::new())
            .unwrap();
        let load = scratch.work();
        assert_eq!(face.fit_style(Reference::LATIN).zones.len(), 6);
        for (loads, zones) in [(17, 6), (16, 5), (13, 5), (12, 3), (11, 2), (2, 2), (1, 0)] {
            let face = FaceInstance::new(face.face().clone(), &[]);
            let (latin, left) = (Reference::LATIN, loads * load);
            let style = face.fit_style_within(latin, left, &mut scratch, &mut Vec::new());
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
        let varied = instance.0.varied.as_ref().unwrap();
        let kept = varied.deltas.get().unwrap();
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
        let mut scratch = Scratch::default();
        let drawn = instance.raster(16, 64.0, [0.0; 2], Mode::None, &mut scratch);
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
    fn rasters_glyphs_at_a_size_and_phase_and_composites_as_their_union() {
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
        // 10 px per em a quarter pixel right: x from 0,25 to 10,25 px, y
        // from −10 to 0.
        let square = Raster {
            x: 0,
            y: -10,
            width: 11,
            height: 10,
        };
        let drawn = face.raster(1, 10.0, [0.25, 0.0], Mode::None, &mut scratch);
        assert_eq!(drawn, Some(square));
        assert_eq!(scratch.figure().raster(), square);
        // A row's bytes beside the raster stay as they are.
        let mut pixels = [0; 10 * 12];
        scratch.fill(&mut pixels, 12);
        for row in pixels.chunks(12) {
            assert_eq!(row[..2], [191, 255]);
            assert_eq!(row[9..], [255, 64, 0]);
        }
        // The two squares share 5 × 5 px, which count once.
        assert_eq!(covered(&face, 2, 10.0, &mut scratch), Some(175.0));
        assert_eq!(covered(&face, 3, 10.0, &mut scratch), Some(200.0));
        // The empty .notdef covers nothing.
        assert_eq!(covered(&face, 0, 10.0, &mut scratch), None);
        assert_eq!(scratch.figure().raster(), Raster::default());
    }

    /// How many pixels a glyph covers at `size` px per em. O(as for
    /// [`FaceInstance::raster`], and its pixels).
    fn covered(face: &FaceInstance, glyph: u16, size: f32, scratch: &mut Scratch) -> Option<f64> {
        let drawn = face.raster(glyph, size, [0.0; 2], Mode::None, scratch)?;
        let mut pixels = vec![0; (drawn.width * drawn.height) as usize];
        scratch.fill(&mut pixels, drawn.width as usize);
        Some(pixels.iter().map(|&v| f64::from(v)).sum::<f64>() / 255.0)
    }

    #[test]
    fn unites_contours_that_overlap_whatever_the_table_and_flags() {
        let across = |flag| {
            let at = |v: i16| vec![(v, v, true), (v, v + 100, true), (v + 100, v, true)];
            simple_glyph(&[at(0), at(20)], flag)
        };
        let glyf = instance(font_of(&[square(), across(false), across(true)]));
        // A charstring of two squares that overlap.
        let n = |v: i32| (v + 139) as u8;
        let square = |x, y| {
            let sides = [n(100), n(0), n(0), n(100), n(-100), n(0), 5];
            [[n(x), n(y), 21].as_slice(), &sides].concat()
        };
        let two = [square(0, 0), square(50, -50), vec![14]].concat();
        let cff = instance(cff_font(&[vec![14], two]));
        let mut scratch = Scratch::default();
        // Two triangles of 5.000 square units share one of 60 × 60 / 2, two
        // squares of 10.000 a quarter of each.
        for (face, glyph, area) in [(&glyf, 1, 8200.0), (&glyf, 2, 8200.0), (&cff, 1, 17500.0)] {
            let filled = covered(face, glyph, 500.0, &mut scratch).unwrap() * 4.0;
            assert!(
                (filled - area).abs() < 0.01 * area,
                "glyph {glyph}: {filled}"
            );
        }
    }

    #[test]
    fn rasters_glyphs_grid_fitted_under_light_fitting() {
        // At 10,25 px per em the square spans 10,25 rows unfitted; fitted,
        // its top lands on row 10 and it covers 10 rows.
        let face = instance(font());
        let mut scratch = Scratch::default();
        let unfitted = face
            .raster(1, 10.25, [0.0, 0.0], Mode::None, &mut scratch)
            .unwrap();
        assert_eq!((unfitted.y, unfitted.height), (-11, 11));
        let fitted = face
            .raster(
                1,
                10.25,
                [0.0, 0.0],
                Mode::Light(Reference::LATIN),
                &mut scratch,
            )
            .unwrap();
        assert_eq!((fitted.y, fitted.height), (-10, 10));
        let mut pixels = [0; 11 * 10];
        scratch.fill(&mut pixels, 11);
        assert!(pixels.chunks(11).all(|row| row[..10] == [255; 10]));
    }

    #[test]
    fn draws_notdef_for_a_glyph_that_fails_and_rejects_bad_required_tables() {
        let mut data = font();
        let face = instance(data.clone());
        let mut scratch = Scratch::default();
        // Past the glyph count, glyph 5 draws the empty .notdef.
        assert_eq!(
            face.raster(5, 10.0, [0.0, 0.0], Mode::None, &mut scratch),
            None
        );
        // unitsPerEm 15 rejects the face.
        let directory = Directory::parse(&data, 0).unwrap();
        let head = Font::new(&data, &directory).place(tag::HEAD).unwrap().start;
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
    fn a_fill_past_its_size_limit_draws_notdef() {
        // Glyph 1: a zigzag of 20.000 lines 15 em wide, between 16 em
        // below the baseline and 16 em above it: at 16 px per em each line
        // crosses 512 rows, 20.480 units, 4,1 × 10⁸ in all, 130 times the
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
        let placed = face.placed(16.0, [0.0, 0.0], false);
        assert_eq!(
            face.set_figure(1, 16.0, placed, Mode::None, &mut scratch),
            Err(Error::Limit("fill work"))
        );
        let drawn = face
            .raster(1, 16.0, [0.0, 0.0], Mode::None, &mut scratch)
            .unwrap();
        assert_eq!((drawn.width, drawn.height), (16, 16));
        let mut pixels = [0; 16 * 16];
        scratch.fill(&mut pixels, 16);
        assert_eq!(pixels, [255; 16 * 16]);
        // 100 of its lines fill at 16 px.
        let small = face
            .raster(2, 16.0, [0.0, 0.0], Mode::None, &mut scratch)
            .unwrap();
        assert_eq!(small.height, 512);
    }

    #[test]
    fn an_outline_s_fill_limit_grows_with_it_past_4_096_px() {
        // Lines across an em that share no tile.
        let comb = |n: i16| {
            let points = (0..n).map(|k| ([0, 1000][k as usize % 2], 4 * k, true));
            simple_glyph(&[points.collect()], true)
        };
        let instance = instance(font_of(&[square(), comb(300), comb(4000), comb(1600)]));
        let draws = |glyph, size| {
            let (mut scratch, placed) =
                (Scratch::default(), instance.placed(size, [0.0; 2], false));
            let drawn = instance.set_figure(glyph, size, placed, Mode::None, &mut scratch);
            drawn.map(|drawn| drawn.is_some())
        };
        // At 60.000 px 300 take more than the limit at 4.096 px, and draw.
        assert_eq!(draws(1, 60000.0), Ok(true));
        // 1.600 have more pieces there than an outline may, and at 6.000 px 4.000 pass
        // the limit.
        let refused = Err(Error::Limit("fill work"));
        assert_eq!([draws(3, 60000.0), draws(2, 6000.0)], [refused; 2]);
        assert_eq!(raster::max_fill(4096.0), raster::max_work(4096.0));
        assert_eq!(raster::max_fill(-8192.0), 2 * raster::max_work(4096.0));
        assert_eq!(raster::max_fill(f32::INFINITY), u64::MAX);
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
        let records = directory.records(&data);
        let count = records.len();
        woff.tag(b"wOFF")
            .u32(0x0001_0000)
            .u32(0)
            .u16(count as u16)
            .u16(0)
            .u32(0);
        woff.u16(1).u16(0).u32(0).u32(0).u32(0).u32(0).u32(0);
        let mut offset = 44 + 20 * count;
        for record in &records {
            woff.tag(&record.tag.0)
                .u32(offset as u32)
                .u32(record.length)
                .u32(record.length)
                .u32(0);
            offset += record.length as usize;
        }
        for record in &records {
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
    fn draws_a_glyph_as_its_commands() {
        let check_face = |inst: &FaceInstance, glyphs: &[u16], transforms: &[Transform]| {
            let [mut traced, mut outlined] = [(); 2].map(|_| Scratch::default());
            let (mut drawer, mut commands) = (Drawer::default(), Vec::new());
            let [mut direct, mut buffered] = [const { Vec::new() }; 2];
            for &to in transforms {
                for &glyph in glyphs {
                    let of = || format!("glyph {glyph} transform {to:?}");
                    let drawn = inst.set_figure(glyph, 512.0, to, Mode::None, &mut traced);
                    commands.clear();
                    let loaded = inst.outline(glyph, IDENTITY, &mut outlined, &mut commands);
                    assert_eq!(traced.work(), outlined.work(), "{}", of());
                    assert_eq!(traced.hints(), outlined.hints(), "{}", of());
                    let mut figure = Figure::default();
                    figure.trace().set(commands.iter().copied());
                    let most = raster::max_fill(512.0);
                    let expected = loaded.and_then(|()| {
                        let drawn = figure.finish(&to, FillRule::NonZero, most);
                        drawn.map_err(|_| Error::Limit("fill work"))
                    });
                    assert_eq!(drawn, expected, "{}", of());
                    let Ok(Some(Raster { width, height, .. })) = drawn else {
                        continue;
                    };
                    for pixels in [&mut direct, &mut buffered] {
                        pixels.clear();
                        pixels.resize((width * height) as usize, 0);
                    }
                    traced.fill(&mut direct, width as usize);
                    figure.draw(&mut drawer, &mut buffered, width as usize);
                    if inst.glyph_states().get(glyph) == STATE_PLANAR {
                        assert!(!traced.figure().trace_numbered(), "{}", of());
                        let max_diff = direct
                            .iter()
                            .zip(&buffered)
                            .map(|(&a, &b)| a.abs_diff(b))
                            .max()
                            .unwrap_or(0);
                        assert!(max_diff <= 16, "{}: max_diff {max_diff}", of());
                    } else {
                        assert!(direct == buffered, "{}", of());
                    }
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
                crate::test_data::not_run("drawing a font", rel);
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
        // Focused accuracy check on OpenSans-Regular.ttf gid 135 (skewed overlapping ring+apex):
        // confirm the planarised `direct` output tracks exact f64 winding within <= 8/255.
        let opensans_path = data_root.join("harfbuzz/test/api/fonts/OpenSans-Regular.ttf");
        if let Ok(bytes) = std::fs::read(&opensans_path) {
            let face = Arc::new(Face::parse(Cow::Owned(bytes), 0).unwrap());
            let inst = FaceInstance::new(face.clone(), &[]);
            let to = [0.0078125f32, 0.0015625, -0.0015625, -0.0078125, 0.5, 0.75];
            let mut traced = Scratch::default();
            let drawn = inst
                .set_figure(135, 512.0, to, Mode::None, &mut traced)
                .unwrap()
                .unwrap();
            assert_eq!(inst.glyph_states().get(135), STATE_PLANAR);
            let mut direct = vec![0u8; (drawn.width * drawn.height) as usize];
            traced.fill(&mut direct, drawn.width as usize);
            let mut cmds = Vec::new();
            inst.outline(135, to, &mut Scratch::default(), &mut cmds)
                .unwrap();
            let mut segs: Vec<([f64; 2], [f64; 2])> = Vec::new();
            let (mut start, mut pen, mut open) = ([0.0f64; 2], [0.0f64; 2], false);
            for &cmd in &cmds {
                match cmd {
                    Command::Move([x, y]) => {
                        if open && pen != start {
                            segs.push((pen, start));
                        }
                        start = [f64::from(x), f64::from(y)];
                        pen = start;
                        open = true;
                    }
                    Command::Line([x, y]) => {
                        let p = [f64::from(x), f64::from(y)];
                        if p != pen {
                            segs.push((pen, p));
                            pen = p;
                        }
                    }
                    Command::Quad([bx, by], [ex, ey]) => {
                        let (a, b, e) = (
                            pen,
                            [f64::from(bx), f64::from(by)],
                            [f64::from(ex), f64::from(ey)],
                        );
                        let mut prev = a;
                        for k in 1..=16 {
                            let t = k as f64 / 16.0;
                            let mt = 1.0 - t;
                            let p = [
                                mt * mt * a[0] + 2.0 * mt * t * b[0] + t * t * e[0],
                                mt * mt * a[1] + 2.0 * mt * t * b[1] + t * t * e[1],
                            ];
                            segs.push((prev, p));
                            prev = p;
                        }
                        pen = e;
                    }
                    Command::Cubic([bx, by], [cx, cy], [ex, ey]) => {
                        let (a, b, c, e) = (
                            pen,
                            [f64::from(bx), f64::from(by)],
                            [f64::from(cx), f64::from(cy)],
                            [f64::from(ex), f64::from(ey)],
                        );
                        let mut prev = a;
                        for k in 1..=16 {
                            let t = k as f64 / 16.0;
                            let mt = 1.0 - t;
                            let p = [
                                mt * mt * mt * a[0]
                                    + 3.0 * mt * mt * t * b[0]
                                    + 3.0 * mt * t * t * c[0]
                                    + t * t * t * e[0],
                                mt * mt * mt * a[1]
                                    + 3.0 * mt * mt * t * b[1]
                                    + 3.0 * mt * t * t * c[1]
                                    + t * t * t * e[1],
                            ];
                            segs.push((prev, p));
                            prev = p;
                        }
                        pen = e;
                    }
                    Command::Close => {
                        if open && pen != start {
                            segs.push((pen, start));
                        }
                        pen = start;
                        open = false;
                    }
                }
            }
            if open && pen != start {
                segs.push((pen, start));
            }
            let mut max_vs_exact = 0.0f64;
            for py in 0..drawn.height as usize {
                for px in 0..drawn.width as usize {
                    let mut inside = 0usize;
                    for sy in 0..16 {
                        let y = f64::from(drawn.y) + py as f64 + (sy as f64 + 0.5) / 16.0;
                        for sx in 0..16 {
                            let x = f64::from(drawn.x) + px as f64 + (sx as f64 + 0.5) / 16.0;
                            let mut w = 0i32;
                            for &(p0, p1) in &segs {
                                if (p0[1] <= y && p1[1] > y) || (p1[1] <= y && p0[1] > y) {
                                    let ix =
                                        p0[0] + (y - p0[1]) * (p1[0] - p0[0]) / (p1[1] - p0[1]);
                                    if ix > x {
                                        w += if p1[1] > p0[1] { 1 } else { -1 };
                                    }
                                }
                            }
                            if w != 0 {
                                inside += 1;
                            }
                        }
                    }
                    let exact = (inside as f64 / 256.0) * 255.0;
                    let diff = (f64::from(direct[py * drawn.width as usize + px]) - exact).abs();
                    max_vs_exact = max_vs_exact.max(diff);
                }
            }
            assert!(
                max_vs_exact <= 8.0,
                "OpenSans gid 135 planar vs exact f64: {max_vs_exact}"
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
        let (light, mut scratch) = (Mode::Light(Reference::LATIN), Scratch::default());
        let mut fit = || {
            // Past what the reference characters reach.
            let mut out = vec![Command::Move([0.0, 900.0]), Command::Close];
            face.fitted_outline(2, 16.0, light, &mut scratch, &mut out)
                .unwrap();
            let stems = scratch.fitted_stems().to_vec();
            (out, scratch.hints().clone(), scratch.work(), stems)
        };
        let first = fit();
        assert_eq!((first.1.stems.len(), first.1.masks[0].0), (1, 2));
        assert_eq!((first.3.len(), &first), (1, &fit()));
        let zones = |face: &FaceInstance| face.fit_style(Reference::LATIN).zones.clone();
        let alone = FaceInstance::new(face.face().clone(), &[]);
        assert_eq!(zones(&alone).len(), 2);
        assert_eq!(zones(&face), zones(&alone));
        // Glyph 0 draws nothing, and so has no stems.
        face.fitted_outline(0, 16.0, light, &mut scratch, &mut Vec::new())
            .unwrap();
        assert!(scratch.fitted_stems().is_empty());
    }

    #[test]
    fn unfitted_outlines_and_rasters_collect_cff_hints() {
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

        let mut s_raster = Scratch::default();
        inst.raster(1, 16.0, [0.0, 0.0], Mode::None, &mut s_raster)
            .unwrap();
        assert_eq!(s_raster.hints(), s_outline.hints());
    }

    #[test]
    fn planar_draw_is_bit_exact_across_first_repeat_and_eviction() {
        let data_root = std::path::Path::new("target/data");
        for (rel, coords, max_g) in [
            (
                "harfbuzz/test/shape/data/text-rendering-tests/fonts/Selawik-variable.ttf",
                &[][..],
                200,
            ),
            (
                "source-han-sans/Variable/OTF/Subset/SourceHanSansJP-VF.otf",
                &[(Tag::new(b"wght"), 500.0)][..],
                1200,
            ),
        ] {
            let path = data_root.join(rel);
            let Ok(bytes) = std::fs::read(&path) else {
                crate::test_data::not_run("planar determinism", rel);
                continue;
            };
            let face = Arc::new(Face::parse(Cow::Owned(bytes), 0).unwrap());
            let inst = FaceInstance::new(face.clone(), coords);
            let mut tested = 0usize;
            for gid in 0..face.glyph_count.min(max_g) {
                let mut s1 = Scratch::default();
                let Some(r1) = inst.raster(gid, 32.0, [0.25, 0.0], Mode::None, &mut s1) else {
                    continue;
                };
                if inst.glyph_states().get(gid) != STATE_PLANAR {
                    continue;
                }
                let mut p1 = vec![0u8; (r1.width * r1.height) as usize];
                s1.fill(&mut p1, r1.width as usize);

                // Draw #2: warm `last_planar` hit.
                let r2 = inst
                    .raster(gid, 32.0, [0.25, 0.0], Mode::None, &mut s1)
                    .unwrap();
                assert_eq!(r1, r2);
                let mut p2 = vec![0u8; (r2.width * r2.height) as usize];
                s1.fill(&mut p2, r2.width as usize);
                assert_eq!(p1, p2, "{rel} gid {gid}: Draw #1 != Draw #2");

                // Draw #3: shared cache hit with fresh Scratch.
                let mut s3 = Scratch::default();
                let r3 = inst
                    .raster(gid, 32.0, [0.25, 0.0], Mode::None, &mut s3)
                    .unwrap();
                assert_eq!(r1, r3);
                let mut p3 = vec![0u8; (r3.width * r3.height) as usize];
                s3.fill(&mut p3, r3.width as usize);
                assert_eq!(p1, p3, "{rel} gid {gid}: Draw #1 != Draw #3 (cache hit)");

                // Draw #4: force eviction and confirm deterministic re-planarisation.
                {
                    let mut cache = inst
                        .planar_cache()
                        .write()
                        .unwrap_or_else(PoisonError::into_inner);
                    cache.map.remove(&gid);
                }
                let mut s4 = Scratch::default();
                let r4 = inst
                    .raster(gid, 32.0, [0.25, 0.0], Mode::None, &mut s4)
                    .unwrap();
                assert_eq!(r1, r4);
                let mut p4 = vec![0u8; (r4.width * r4.height) as usize];
                s4.fill(&mut p4, r4.width as usize);
                assert_eq!(p1, p4, "{rel} gid {gid}: Draw #1 != Draw #4 (evicted)");

                tested += 1;
                if tested >= 16 {
                    break;
                }
            }
            assert!(tested > 0, "{rel}: expected at least one planarised glyph");
        }
    }

    #[test]
    fn planar_cache_evicts_fifo_within_byte_budget() {
        let cmds = [
            Command::Move([0.0, 0.0]),
            Command::Line([100.0, 0.0]),
            Command::Line([100.0, 100.0]),
            Command::Line([0.0, 100.0]),
            Command::Close,
        ];
        let mut sc = PlanarScratch::default();
        let g1 =
            Arc::new(planarise(&cmds, FillRule::NonZero, 1, Hints::default(), &mut sc).unwrap());
        let g2 =
            Arc::new(planarise(&cmds, FillRule::NonZero, 2, Hints::default(), &mut sc).unwrap());
        let g3 =
            Arc::new(planarise(&cmds, FillRule::NonZero, 3, Hints::default(), &mut sc).unwrap());
        let entry_bytes = g1.bytes();
        let mut cache = PlanarCache::new(entry_bytes * 2);
        cache.insert(1, g1);
        cache.insert(2, g2);
        assert!(cache.get(1).is_some() && cache.get(2).is_some());
        cache.insert(3, g3);
        assert!(cache.get(1).is_none(), "FIFO should evict glyph 1");
        assert!(cache.get(2).is_some() && cache.get(3).is_some());
        assert!(cache.bytes <= cache.max_bytes);
    }

    #[test]
    fn mode_light_is_unaffected_by_planar_cache() {
        let rel = "harfbuzz/test/shape/data/text-rendering-tests/fonts/Selawik-variable.ttf";
        let Ok(bytes) = std::fs::read(std::path::Path::new("target/data").join(rel)) else {
            crate::test_data::not_run("mode light unaffected", rel);
            return;
        };
        let face = Arc::new(Face::parse(Cow::Owned(bytes), 0).unwrap());
        let inst = FaceInstance::new(face.clone(), &[]);
        let mode = Mode::Light(Reference::LATIN);
        for gid in 0..face.glyph_count.min(200) {
            let mut s_before = Scratch::default();
            let Some(rb) = inst.raster(gid, 20.0, [0.0, 0.0], mode, &mut s_before) else {
                continue;
            };
            let mut pb = vec![0u8; (rb.width * rb.height) as usize];
            s_before.fill(&mut pb, rb.width as usize);

            let mut s_none = Scratch::default();
            let _ = inst.raster(gid, 20.0, [0.0, 0.0], Mode::None, &mut s_none);
            if inst.glyph_states().get(gid) != STATE_PLANAR {
                continue;
            }
            let mut s_after = Scratch::default();
            let ra = inst
                .raster(gid, 20.0, [0.0, 0.0], mode, &mut s_after)
                .unwrap();
            let mut pa = vec![0u8; (ra.width * ra.height) as usize];
            s_after.fill(&mut pa, ra.width as usize);
            assert_eq!((rb, pb), (ra, pa), "Mode::Light changed for gid {gid}");
            return;
        }
        panic!("expected at least one planarised glyph in {rel}");
    }

    #[test]
    fn over_cap_overlapping_glyph_falls_back_and_still_draws() {
        // Two overlapping rectangles whose top edges are subdivided into > 512 segments.
        let n = |v: i32| (v + 139) as u8;
        let mut cs = Vec::new();
        for (x0, y0) in [(0, 0), (50, -50)] {
            cs.extend_from_slice(&[n(x0), n(y0), 21]); // rmoveto
            for _ in 0..260 {
                cs.extend_from_slice(&[n(1), n(0), 5]); // rlineto dx=1
            }
            cs.extend_from_slice(&[n(0), n(100), 5]);
            cs.extend_from_slice(&[n(-100), n(0), 5]);
            cs.extend_from_slice(&[n(-100), n(0), 5]);
            cs.extend_from_slice(&[n(-60), n(0), 5]);
        }
        cs.push(14); // endchar
        let inst = instance(cff_font(&[vec![14], cs]));
        let mut s = Scratch::default();
        let r = inst
            .raster(1, 64.0, [0.0, 0.0], Mode::None, &mut s)
            .expect("fallback glyph should still rasterise");
        assert_eq!(inst.glyph_states().get(1), STATE_FALLBACK);
        let mut px = vec![0u8; (r.width * r.height) as usize];
        s.fill(&mut px, r.width as usize);
        assert!(px.iter().any(|&v| v > 0));
    }

    #[test]
    fn glyf_planar_cache_does_not_capture_stale_cff_hints() {
        let rel = "harfbuzz/test/shape/data/text-rendering-tests/fonts/Selawik-variable.ttf";
        let Ok(bytes) = std::fs::read(std::path::Path::new("target/data").join(rel)) else {
            crate::test_data::not_run("glyf planar hints isolation", rel);
            return;
        };
        let n = |v: i32| (v + 139) as u8;
        let cff_glyph = vec![
            n(0),
            n(50),
            1, // hstem
            n(0),
            n(0),
            21, // rmoveto
            n(100),
            n(0),
            5, // rlineto
            n(0),
            n(100),
            5, // rlineto
            n(-100),
            n(0),
            5,  // rlineto
            14, // endchar
        ];
        let cff_inst = instance(cff_font(&[vec![14], cff_glyph]));
        let glyf_face = Arc::new(Face::parse(Cow::Owned(bytes), 0).unwrap());
        let glyf_inst = FaceInstance::new(glyf_face.clone(), &[]);

        // Pollute `scratch.outline.hints` with a CFF draw first.
        let mut polluted = Scratch::default();
        cff_inst
            .raster(1, 16.0, [0.0, 0.0], Mode::None, &mut polluted)
            .unwrap();
        assert!(!polluted.hints().stems.is_empty());

        // Now draw an overlapping `glyf` glyph on the same polluted `Scratch`.
        for gid in 0..glyf_face.glyph_count.min(200) {
            let Some(_) = glyf_inst.raster(gid, 20.0, [0.0, 0.0], Mode::None, &mut polluted) else {
                continue;
            };
            if glyf_inst.glyph_states().get(gid) != STATE_PLANAR {
                continue;
            }
            // Drawing that cached `glyf` glyph on a fresh `Scratch` must leave hints empty.
            let mut fresh = Scratch::default();
            glyf_inst
                .raster(gid, 20.0, [0.0, 0.0], Mode::None, &mut fresh)
                .unwrap();
            assert!(
                fresh.hints().stems.is_empty() && fresh.hints().masks.is_empty(),
                "glyf PlanarGlyph captured stale CFF hints for gid {gid}"
            );
            return;
        }
        panic!("expected at least one planarised glyph in {rel}");
    }
}
