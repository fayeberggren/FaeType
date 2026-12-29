//! The atlas's keys, packing, and eviction (`docs/design.md`,
//! Atlas); the caller owns the GPU pages, whose indices are this
//! cache's, and the passes that fill them.
//!
//! An entry is found by its key, which holds what drew it, so a hash
//! collision is a miss: a path's points, a stroke's centre line and style,
//! a glyph's face instance, glyph, size, and subpixel phase, a colour
//! glyph's palette and the text colour its picture reads, an SVG
//! document's identity, size, and scale, or a picture's image. A key is
//! hashed with the cache's random seed and found in a flat Robin Hood
//! table of 4-byte buckets that compares a bounded number of keys per
//! lookup (`crate::lookup::PROBES`), so keys that collide cost misses,
//! their own and those of keys of nearby homes, never longer lookups.
//! Entries live in a compact dense array (32 bytes each, two per cache
//! line) storing the exact 128-bit identity `(key_lo, addr)` inline so
//! lookups compare two words with zero owner-table indirection, while
//! shared owners (`Path`, `Stroked`, `FaceInstance`, `Document`) are
//! refcounted once per distinct live allocation in `owners` instead of
//! per entry. Page fill generations and last-used timestamps sit in fixed
//! flat arrays beside `pages` for direct indexed access on hits. Each
//! page packs entries in shelves per height class, multiples of 4 px, left
//! to right, with an empty pixel around each, so bilinear sampling under a
//! rotation never reads a neighbor. A page of a kind is added only when no
//! page of that kind has room, up to the kind's budget and the caller's
//! memory ([`Hold`]); past it, the least recently used page that the frame
//! being built has not used is cleared whole. Its entries are found no
//! longer from then on, and each later insertion removes two of them from
//! the table via the intrusive index list, so clearing a page costs no
//! frame a pass over them. Compaction drops dead entries before growing,
//! keeping memory tight under eviction.
//! A caller holds a key, whose entry is filled again when it was dropped,
//! or what it made of the slots of a whole line under a [`Lease`], which
//! lapses when one of their pages is cleared; so nothing is drawn stale. On
//! Linux, a glyph's entry can be filled from the shared cache
//! (`crate::shared`), which takes the same key, unless its `EBDT` strike
//! replaces outlines.
//!
//! [`GlyphCache::glyph`] draws a glyph through the atlas in its face's
//! order of preference, its colour presentation or its coverage, and
//! reports what the caller fills, uploads, or draws without an entry
//! ([`Drawn`]). Pictures and `EBDT` bitmaps that take no entry are kept
//! beside the pages as images of their own, by the same keys, within
//! [`IMAGE_BUDGET`] ([`GlyphCache::find_image`],
//! [`GlyphCache::insert_image`]).

mod glyph;
mod images;

use std::collections::HashMap;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use super::face::FaceInstance;
use super::fit::Mode;
use super::lookup::{PROBES, Seed, Table};
use super::raster::{FillRule, Path};
use super::stroke::Stroked;
use super::svg::SvgDocument;
pub(crate) use glyph::Formats;
pub use glyph::{Drawn, GlyphStyle, Outline};
pub use images::{IMAGE_BUDGET, IMAGE_OVERHEAD, Image};

/// A page's sides in pixels: as many rows as Vulkan promises an image, and
/// so few columns that a shelf with few entries takes little.
/// An insertion asks through [`Hold`] for the rows that you need to hold.
pub const PAGE_WIDTH: u32 = 1024;
pub const PAGE_HEIGHT: u32 = 4096;

/// The largest entry side: larger paths draw through sparse strips, and
/// larger pictures from their own texture.
pub const MAX_ENTRY: u32 = 256;

/// The R8 coverage pages and RGBA8 color pages the atlas may hold, 96 MiB.
pub const COVERAGE_PAGES: usize = 8;
pub const COLOR_PAGES: usize = 4;

/// Power-of-two capacity of the flat page-metadata arrays (`page_used` and the
/// live half of `page_fills`), allowing bounds-check-free indexing.
const MAX_PAGES: usize = 16;

/// Size of `page_fills`: slots `0..16` hold real page fill generations (or
/// `u16::MAX` when unused); slots `16..32` stay `u16::MAX` permanently so a
/// single `page_fills[entry.page] != entry.fill` check catches both stale
/// entries and spilled origins (`SPILL_PAGE`).
const FILL_SLOTS: usize = MAX_PAGES * 2;

/// Bit 4 of [`Entry::page`] indicating `origin` indexes `origins`.
const SPILL_PAGE: u8 = MAX_PAGES as u8;
const PAGE_MASK: u8 = (MAX_PAGES - 1) as u8;

/// Shelf heights are multiples of this, in pixels.
const CLASS: u32 = 4;

/// The empty pixels around each entry, on every side.
const GUTTER: u32 = 1;

/// The height classes: an entry with its gutter is at most 258 px.
const CLASSES: usize = ((MAX_ENTRY + 2 * GUTTER).div_ceil(CLASS)) as usize;

/// Sentinel for an empty intrusive entry-list link.
const NONE: u32 = u32::MAX;

/// Variant tags packed into the top 3 bits of [`Entry::key_lo`] (bits `61..64`),
/// making `(key_lo, addr)` a complete 128-bit identity checked in two compares.
const TAG_SHIFT: u32 = 61;
const TAG_MASK: u64 = 7 << TAG_SHIFT;
const TAG_GLYPH: u64 = 0 << TAG_SHIFT;
const TAG_STROKE: u64 = 1 << TAG_SHIFT;
const TAG_PATH: u64 = 2 << TAG_SHIFT;
const TAG_COLOR: u64 = 3 << TAG_SHIFT;
const TAG_PICTURE: u64 = 4 << TAG_SHIFT;
const TAG_SVG: u64 = 5 << TAG_SHIFT;
const TAG_EXTRA: u64 = 6 << TAG_SHIFT;
const TAG_DEAD: u64 = 7 << TAG_SHIFT;

const _: () = assert!(COVERAGE_PAGES + COLOR_PAGES <= MAX_PAGES);
const _: () = assert!(MAX_PAGES.is_power_of_two());
const _: () = assert!(PAGE_WIDTH <= u16::MAX as u32);
const _: () = assert!(PAGE_HEIGHT <= u16::MAX as u32);
const _: () = assert!(MAX_ENTRY <= u16::MAX as u32);
const _: () = assert!(PROBES == 16);
const _: () = assert!(size_of::<Entry>() == 32);

/// Bit layout of each 4-byte hash bucket (`0` means empty, indexing the
/// `TAG_DEAD` sentinel at `entries[0]`):
/// - bits  0..5  (5):  probe sequence length (distance from home, `0..15`)
/// - bits  5..32 (27): `entry_idx` (`1..134.217.727`), so `b & !PSL_MASK`
///   yields the 32-byte [`Entry`] offset directly in one instruction.
const PSL_MASK: u32 = 0x1F;
const IDX_SHIFT: u32 = 5;

// Even 0×0 entries with 1 px gutter take 2×4 px² = 8 px² each.
const _: () = assert!(
    (COVERAGE_PAGES + COLOR_PAGES) * (PAGE_WIDTH as usize / 2) * (PAGE_HEIGHT as usize / 4)
        < (1 << 27)
);

/// Maximum `size` field packed inline in a `TAG_COLOR` entry (24 bits).
const COLOR_INLINE_SIZE_LIMIT: u32 = 1 << 24;

/// Maximum side packed inline in a `TAG_SVG` entry (14 bits).
const SVG_INLINE_SIDE_LIMIT: u32 = 1 << 14;

/// Owner-list length up to which linear scan replaces the lazily allocated map.
const OWNER_SCAN_LIMIT: usize = 16;

/// What a page holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    /// R8 coverage, which the path renderer fills, or of a finished picture
    /// in one colour.
    Coverage,
    /// RGBA8 color, premultiplied in linear light and sRGB-encoded, from
    /// finished pictures.
    Color,
}

impl Kind {
    fn budget(self) -> usize {
        match self {
            Kind::Coverage => COVERAGE_PAGES,
            Kind::Color => COLOR_PAGES,
        }
    }
}

/// What an entry holds, by which a frame finds it again. Its variant is a
/// byte of its own, which a lookup reads in one load rather than through
/// the niche of a field.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Key {
    /// A path's coverage under a fill rule at a device scale, as the bits
    /// of the `f32` device pixels per path unit.
    Path {
        path: Path,
        rule: FillRule,
        scale: u32,
    },
    /// A centre-line path's coverage stroked in its style at a device
    /// scale, as the bits of the `f32` device pixels per path unit: the
    /// outline [`crate::stroke::stroke`] makes of it under that scale.
    Stroke { stroke: Stroked, scale: u32 },
    /// Coverage glyph `glyph` of `instance` at `size` quarter device
    /// pixels per em, its pen `phase` quarter pixels right of (bits 0
    /// and 1) and below (bits 2 and 3) a whole pixel, turned a quarter
    /// clockwise about it (bit 4) or not, grid-fitted under
    /// `fit`; `embedded` when the face's `EBDT` strike of exactly that
    /// size replaces outlines ([`crate::bitmap::EmbeddedBitmap`]), so the
    /// coverage is the strike's bitmap where the strike holds the glyph.
    Glyph {
        instance: FaceInstance,
        glyph: u16,
        size: u32,
        phase: u8,
        fit: Mode,
        embedded: bool,
    },
    /// Colour glyph `glyph` of `instance` at `size` quarter device pixels
    /// per em, its pen `phase` as a coverage glyph's, in CPAL `palette`,
    /// with the bits of the text colour when its picture reads it
    /// ([`crate::color::ColorPicture::reads_foreground`]).
    Color {
        instance: FaceInstance,
        glyph: u16,
        size: u32,
        phase: u8,
        palette: u16,
        foreground: Option<[u32; 4]>,
    },
    /// The picture `document` draws into `size` device pixels from its
    /// origin, its CSS pixels scaled by `scale`, the bits of the `f32`
    /// device pixels per CSS pixel: [`SvgDocument::image`] of that uniform
    /// scale into the area from (0, 0) of that size, coverage in a page of
    /// that kind where it comes to one colour, which its caller keeps beside
    /// the key.
    Svg {
        document: Document,
        size: [u32; 2],
        scale: u32,
    },
    /// A finished color picture, by its image's ID.
    Picture(u64),
}

/// An SVG document as a key holds it: by identity, the document its clones
/// share, so comparing keys never walks a document's tree, and two parses
/// of one file are two documents.
#[derive(Clone)]
pub struct Document(pub Arc<SvgDocument>);

impl Document {
    /// The address of the document, which tells it from any other while
    /// both live. O(1).
    fn address(&self) -> usize {
        Arc::as_ptr(&self.0).addr()
    }
}

impl PartialEq for Document {
    fn eq(&self, other: &Document) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for Document {}

impl Hash for Document {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_usize(self.address());
    }
}

impl fmt::Debug for Document {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Document({:#x})", self.address())
    }
}

/// Hashes `own` and `fields` under `seed`. O(1).
#[inline(always)]
fn hash_pair(seed: &Seed, own: u64, fields: u64) -> u64 {
    let mut mix = seed.mix();
    mix.pair(own, fields);
    mix.finish()
}

/// Packs `glyph`'s tagged `key_lo` when `phase < 32` (60 bits + 3-bit tag). O(1).
#[inline(always)]
fn pack_glyph(glyph: u16, size: u32, phase: u8, fit: Mode, embedded: bool) -> u64 {
    TAG_GLYPH
        | u64::from(glyph)
        | u64::from(size) << 16
        | u64::from(phase) << 48
        | u64::from(fit.number()) << 53
        | u64::from(embedded) << 59
}

/// Packs a foreground-less colour glyph's tagged `key_lo` when `phase < 32` and
/// `size < COLOR_INLINE_SIZE_LIMIT` (61 bits + 3-bit tag). O(1).
#[inline(always)]
fn pack_color(glyph: u16, size: u32, phase: u8, palette: u16) -> u64 {
    TAG_COLOR
        | u64::from(glyph)
        | u64::from(size) << 16
        | u64::from(phase) << 40
        | u64::from(palette) << 45
}

/// Builds a non-empty bucket word from `idx` and `psl`. O(1).
#[inline(always)]
fn make_bucket(idx: u32, psl: u32) -> u32 {
    (idx << IDX_SHIFT) | psl
}

impl Key {
    /// The key's hash under `seed`, for the side tables (`images`, `fallbacks`)
    /// that hash any [`Key`] directly. O(1).
    #[inline(always)]
    fn lookup_hash(&self, seed: &Seed) -> u64 {
        classify(self, seed).hash
    }

    /// The hash under `seed` of a key stored out of line (`TAG_EXTRA`). O(1).
    #[inline(never)]
    fn extra_hash(&self, seed: &Seed) -> u64 {
        let mut mix = seed.mix();
        match self {
            Key::Color {
                instance,
                glyph,
                size,
                phase,
                palette,
                foreground,
            } => {
                let [r, g, b, a] = foreground.unwrap_or_default();
                mix.pair(
                    u64::from(r) | u64::from(g) << 32,
                    u64::from(b) | u64::from(a) << 32,
                );
                mix.pair(
                    u64::from(*size),
                    u64::from(*palette) | u64::from(foreground.is_some()) << 16,
                );
                mix.pair(instance.hash(), u64::from(*phase) << 48 | u64::from(*glyph));
            }
            Key::Glyph {
                instance,
                glyph,
                size,
                phase,
                fit,
                embedded,
            } => {
                mix.pair(
                    u64::from(*size),
                    u64::from(*glyph) | u64::from(*phase) << 16,
                );
                mix.pair(
                    instance.hash(),
                    u64::from(fit.number()) | u64::from(*embedded) << 8 | 1 << 63,
                );
            }
            Key::Svg {
                document,
                size,
                scale,
            } => {
                mix.pair(
                    document.address() as u64 ^ u64::from(*scale) << 32,
                    u64::from(size[0]) | u64::from(size[1]) << 32,
                );
            }
            _ => unreachable!("key stored inline"),
        }
        mix.finish()
    }
}

/// Where an entry lies: its page, its pixels there without the gutter,
/// and where those pixels start from the point the entry is drawn at, for
/// a glyph its pen's whole pixel. An entry of 256 × 256 px has 2¹⁶ of them,
/// so widen its sides before you multiply them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Slot {
    pub page: u16,
    pub x: u16,
    pub y: u16,
    pub width: u16,
    pub height: u16,
    pub origin: [i32; 2],
}

/// A shared key component kept alive while any entry references it.
#[derive(Clone, Debug)]
enum Owner {
    Path(Path),
    Stroke(Stroked),
    Instance(FaceInstance),
    Document(Document),
}

impl Owner {
    /// Value equality against `key`. O(k) for comparing path points, stroke
    /// commands, or face coordinates; O(1) for SVG documents.
    fn value_eq(&self, key: &Key) -> bool {
        match (self, key) {
            (Owner::Path(held), Key::Path { path, .. }) => held == path,
            (Owner::Stroke(held), Key::Stroke { stroke, .. }) => held == stroke,
            (Owner::Instance(held), Key::Glyph { instance, .. })
            | (Owner::Instance(held), Key::Color { instance, .. }) => held == instance,
            (Owner::Document(held), Key::Svg { document, .. }) => held == document,
            _ => false,
        }
    }
}

#[derive(Debug)]
struct OwnerSlot {
    owner: Owner,
    hash: u64,
    addr: u64,
    refs: u32,
}

/// Keeps shared `Arc`-backed key owners alive once per distinct live
/// allocation, never touched on fast cache hits. Uses linear scan up to
/// [`OWNER_SCAN_LIMIT`] and switches to a lazily allocated map beyond it.
#[derive(Debug, Default)]
struct Owners {
    slots: Vec<OwnerSlot>,
    index: Option<HashMap<u64, usize, Seed>>,
    last: usize,
}

impl Owners {
    /// Index of the owner slot for `addr`. O(1) for a single owner or once the
    /// map is built; O(min(m, OWNER_SCAN_LIMIT)) otherwise for m owners.
    fn pos(&self, addr: u64) -> Option<usize> {
        if self.slots.len() == 1 {
            return (self.slots[0].addr == addr).then_some(0);
        }
        match &self.index {
            Some(map) => map.get(&addr).copied(),
            None => self.slots.iter().position(|s| s.addr == addr),
        }
    }

    /// Increments the reference count for `addr`, storing `owner` if absent.
    /// O(1) on MRU hit or with the map (amortised when building it);
    /// O(min(m, OWNER_SCAN_LIMIT)) otherwise for m owners.
    fn acquire(&mut self, owner: Owner, addr: u64, hash: u64, seed: &Seed) {
        if self.last < self.slots.len() && self.slots[self.last].addr == addr {
            self.slots[self.last].refs += 1;
            return;
        }
        if let Some(pos) = self.pos(addr) {
            self.slots[pos].refs += 1;
            self.last = pos;
            return;
        }
        let pos = self.slots.len();
        self.slots.push(OwnerSlot {
            owner,
            hash,
            addr,
            refs: 1,
        });
        self.last = pos;
        if let Some(map) = &mut self.index {
            map.insert(addr, pos);
        } else if self.slots.len() > OWNER_SCAN_LIMIT {
            let mut map = HashMap::with_capacity_and_hasher(self.slots.len() * 2, *seed);
            for (i, s) in self.slots.iter().enumerate() {
                map.insert(s.addr, i);
            }
            self.index = Some(map);
        }
    }

    /// Decrements the reference count for `addr`, removing it at zero.
    /// O(1) with the map; O(min(m, OWNER_SCAN_LIMIT)) otherwise for m owners.
    fn release(&mut self, addr: u64) {
        let Some(pos) = self.pos(addr) else {
            debug_assert!(false, "releasing unknown owner");
            return;
        };
        let slot = &mut self.slots[pos];
        debug_assert!(slot.refs > 0);
        slot.refs -= 1;
        if slot.refs == 0 {
            let last = self.slots.len() - 1;
            self.slots.swap_remove(pos);
            if let Some(map) = &mut self.index {
                map.remove(&addr);
                if pos < last {
                    let moved_addr = self.slots[pos].addr;
                    map.insert(moved_addr, pos);
                }
            }
            if self.last == last || self.last == pos {
                self.last = 0;
            }
        }
    }

    /// Stored hash of the live owner at `addr`. O(1) with the map;
    /// O(min(m, OWNER_SCAN_LIMIT)) otherwise for m owners.
    fn own_hash(&self, addr: u64) -> u64 {
        let pos = self.pos(addr).expect("live owner");
        self.slots[pos].hash
    }

    /// Value equality between the live owner at `addr` and `key`. O(k) for
    /// comparing owner contents plus `pos(addr)`.
    fn value_eq(&self, addr: u64, key: &Key) -> bool {
        self.pos(addr)
            .is_some_and(|pos| self.slots[pos].owner.value_eq(key))
    }
}

/// A compact 32-byte entry (two per cache line) holding its full 128-bit
/// `(key_lo, addr)` identity and shift-free slot coordinates inline for
/// minimal cache-hit instructions.
#[derive(Clone, Copy, Debug)]
struct Entry {
    /// Tagged variant-specific packed fields (`TAG_*` in bits `61..64`).
    key_lo: u64,
    /// Owner allocation address, `Picture` ID, or `extras` index.
    addr: u64,
    /// `[x, y, width, height]`, copied straight into [`Slot`].
    xywh: [u16; 4],
    /// Inline `[i16; 2]` origin, or `[lo, hi]` index in `origins` when
    /// [`SPILL_PAGE`] is set on `page`.
    origin: [i16; 2],
    /// Page fill generation when this entry was placed.
    fill: u16,
    /// Page index in bits `0..4`, [`SPILL_PAGE`] in bit `4`.
    page: u8,
    _pad: u8,
}

impl Entry {
    /// Dead sentinel stored at `entries[0]`, pointed to by empty buckets.
    const DEAD: Entry = Entry {
        key_lo: TAG_DEAD,
        addr: 0,
        xywh: [0; 4],
        origin: [0; 2],
        fill: 0,
        page: 0,
        _pad: 0,
    };

    /// Creates a new entry, spilling origins outside `i16` into `origins`
    /// (reusing `free_origins`). O(1) amortised.
    fn new(
        key_lo: u64,
        addr: u64,
        slot: Slot,
        fill: u16,
        origins: &mut Vec<[i32; 2]>,
        free_origins: &mut Vec<u32>,
    ) -> Entry {
        let (origin, spill) = match (i16::try_from(slot.origin[0]), i16::try_from(slot.origin[1])) {
            (Ok(x), Ok(y)) => ([x, y], 0),
            _ => {
                let at = match free_origins.pop() {
                    Some(idx) => {
                        origins[idx as usize] = slot.origin;
                        idx
                    }
                    None => {
                        let idx = origins.len() as u32;
                        origins.push(slot.origin);
                        idx
                    }
                };
                ([at as u16 as i16, (at >> 16) as u16 as i16], SPILL_PAGE)
            }
        };
        Entry {
            key_lo,
            addr,
            xywh: [slot.x, slot.y, slot.width, slot.height],
            origin,
            fill,
            page: (slot.page as u8) | spill,
            _pad: 0,
        }
    }

    #[inline(always)]
    fn tag(&self) -> u64 {
        self.key_lo & TAG_MASK
    }

    #[inline(always)]
    fn page(&self) -> usize {
        usize::from(self.page & PAGE_MASK)
    }

    #[inline(always)]
    fn is_spilled(&self) -> bool {
        self.page & SPILL_PAGE != 0
    }

    #[inline(always)]
    fn spill_index(&self) -> usize {
        (u32::from(self.origin[0] as u16) | u32::from(self.origin[1] as u16) << 16) as usize
    }

    /// Recomputes this entry's hash under `seed`, reusing `last_owner` across
    /// consecutive entries from the same allocation. O(1) on MRU hit; else
    /// `Owners::own_hash`.
    fn hash(
        &self,
        owners: &Owners,
        extras: &[Option<Key>],
        seed: &Seed,
        last_owner: &mut Option<(u64, u64)>,
    ) -> u64 {
        match self.tag() {
            TAG_PATH | TAG_STROKE | TAG_GLYPH | TAG_COLOR | TAG_SVG => {
                let own_hash = match *last_owner {
                    Some((addr, hash)) if addr == self.addr => hash,
                    _ => {
                        let hash = owners.own_hash(self.addr);
                        *last_owner = Some((self.addr, hash));
                        hash
                    }
                };
                hash_pair(seed, own_hash, self.key_lo)
            }
            TAG_PICTURE => hash_pair(seed, self.addr, TAG_PICTURE),
            TAG_EXTRA => extras[self.addr as usize]
                .as_ref()
                .expect("live extra key")
                .extra_hash(seed),
            _ => unreachable!("hash of dead entry"),
        }
    }

    /// Value equality against `key` when direct identity comparison missed.
    /// O(k) for comparing path points, stroke commands, or face coordinates.
    fn value_eq(&self, key_lo: u64, key: &Key, owners: &Owners, extras: &[Option<Key>]) -> bool {
        if self.key_lo != key_lo {
            return false;
        }
        match key_lo & TAG_MASK {
            TAG_PICTURE => matches!(key, Key::Picture(id) if self.addr == *id),
            TAG_EXTRA => extras[self.addr as usize].as_ref() == Some(key),
            _ => owners.value_eq(self.addr, key),
        }
    }
}

/// Extracted inline descriptor for a [`Key`].
#[derive(Clone, Copy)]
struct Classified {
    /// Tagged `key_lo` (`TAG_*` in bits `61..64`).
    key_lo: u64,
    /// Owner address, picture ID, or `0` for `TAG_EXTRA`.
    addr: u64,
    /// Hash under the cache's seed.
    hash: u64,
    /// Owner hash for `TAG_PATH..=TAG_SVG` (unused for `Picture`/`Extra`).
    own_hash: u64,
}

/// Classifies `key` and computes its hash under `seed`. O(1).
#[inline(always)]
fn classify(key: &Key, seed: &Seed) -> Classified {
    match key {
        Key::Glyph {
            instance,
            glyph,
            size,
            phase,
            fit,
            embedded,
        } if *phase < 32 => {
            let key_lo = pack_glyph(*glyph, *size, *phase, *fit, *embedded);
            let own_hash = instance.hash();
            Classified {
                key_lo,
                addr: instance.address() as u64,
                hash: hash_pair(seed, own_hash, key_lo),
                own_hash,
            }
        }
        Key::Color {
            instance,
            glyph,
            size,
            phase,
            palette,
            foreground: None,
        } if *phase < 32 && *size < COLOR_INLINE_SIZE_LIMIT => {
            let key_lo = pack_color(*glyph, *size, *phase, *palette);
            let own_hash = instance.hash();
            Classified {
                key_lo,
                addr: instance.address() as u64,
                hash: hash_pair(seed, own_hash, key_lo),
                own_hash,
            }
        }
        Key::Path { path, rule, scale } => {
            let key_lo = TAG_PATH | u64::from(*scale) | (*rule as u64) << 32;
            let own_hash = path.hash();
            Classified {
                key_lo,
                addr: path.address() as u64,
                hash: hash_pair(seed, own_hash, key_lo),
                own_hash,
            }
        }
        Key::Stroke { stroke, scale } => {
            let key_lo = TAG_STROKE | u64::from(*scale);
            let own_hash = stroke.hash();
            Classified {
                key_lo,
                addr: stroke.address() as u64,
                hash: hash_pair(seed, own_hash, key_lo),
                own_hash,
            }
        }
        Key::Svg {
            document,
            size,
            scale,
        } if size[0] < SVG_INLINE_SIDE_LIMIT && size[1] < SVG_INLINE_SIDE_LIMIT => {
            let key_lo =
                TAG_SVG | u64::from(*scale) | u64::from(size[0]) << 32 | u64::from(size[1]) << 46;
            let own_hash = document.address() as u64;
            Classified {
                key_lo,
                addr: own_hash,
                hash: hash_pair(seed, own_hash, key_lo),
                own_hash,
            }
        }
        Key::Picture(id) => Classified {
            key_lo: TAG_PICTURE,
            addr: *id,
            hash: hash_pair(seed, *id, TAG_PICTURE),
            own_hash: *id,
        },
        _ => Classified {
            key_lo: TAG_EXTRA,
            addr: 0,
            hash: key.extra_hash(seed),
            own_hash: 0,
        },
    }
}

fn take_owner(key: Key) -> Owner {
    match key {
        Key::Path { path, .. } => Owner::Path(path),
        Key::Stroke { stroke, .. } => Owner::Stroke(stroke),
        Key::Glyph { instance, .. } | Key::Color { instance, .. } => Owner::Instance(instance),
        Key::Svg { document, .. } => Owner::Document(document),
        Key::Picture(_) => unreachable!("picture has no owner"),
    }
}

/// Where in a frame a line, a button, or a window begins, of which
/// [`GlyphCache::lease`] makes a [`Lease`].
#[derive(Clone, Copy, Debug)]
pub struct Mark {
    cache: Id,
    at: u64,
}

/// The right to draw again what was drawn between a [`Mark`] and
/// [`GlyphCache::lease`] from the same slots, without looking its entries up:
/// in each frame in which [`GlyphCache::renew`] says so. It is as good as the
/// slots and no better: what else the caller's rectangles rest on, such as
/// the size, the pens' subpixel phases, or a text colour that a colour
/// glyph's picture reads, is the caller's to watch.
#[derive(Clone, Copy, Debug)]
pub struct Lease {
    cache: Id,
    /// The pages that hold the slots, a bit for each.
    pages: u16,
    /// When it was made: a page cleared later lost the slots.
    at: u64,
}

const _: () = assert!(COVERAGE_PAGES + COLOR_PAGES <= u16::BITS as usize);

/// Which cache of the process a mark or lease is of, so that one of another,
/// such as the one before the graphics device was lost, gives no right.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Id(u32);

impl Default for Id {
    fn default() -> Id {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        Id(NEXT.fetch_add(1, Ordering::Relaxed))
    }
}

/// A row of a page for entries of one height class, filled left to right.
#[derive(Clone, Copy, Debug)]
struct Shelf {
    y: u16,
    /// The first free column.
    x: u16,
}

#[derive(Debug)]
struct Page {
    kind: Kind,
    /// The shelf each height class fills, its newest: full where the class
    /// has none yet.
    shelves: [Shelf; CLASSES],
    /// The first row no shelf takes.
    top: u16,
    /// When it was added or last cleared, by [`GlyphCache`]'s count, which
    /// differs each time, as a page used in a frame is not cleared in it.
    cleared: u64,
    /// Head and tail of this page's intrusive entry list (`GlyphCache::links`).
    head: u32,
    tail: u32,
}

impl Page {
    fn new(kind: Kind, now: u64) -> Page {
        Page {
            kind,
            shelves: [Shelf {
                y: 0,
                x: PAGE_WIDTH as u16,
            }; CLASSES],
            top: 0,
            cleared: now,
            head: NONE,
            tail: NONE,
        }
    }

    /// The corner of room for `width` × `height` pixels with their gutter:
    /// on the shelf their class fills, else on a new one below the others,
    /// which leaves the old one's end empty, less than the entry's width, if
    /// `hold` has the rows down to its end. O(1).
    fn allocate(
        &mut self,
        width: u32,
        height: u32,
        hold: impl FnOnce(u32) -> bool,
    ) -> Option<[u16; 2]> {
        let wide = width + 2 * GUTTER;
        let class = (height + 2 * GUTTER).div_ceil(CLASS);
        let shelf = &mut self.shelves[class as usize - 1];
        if u32::from(shelf.x) + wide > PAGE_WIDTH {
            let rows = u32::from(self.top) + class * CLASS;
            if rows > PAGE_HEIGHT || !hold(rows) {
                return None;
            }
            *shelf = Shelf { y: self.top, x: 0 };
            self.top = rows as u16;
        }
        let corner = [shelf.x, shelf.y].map(|at| at + GUTTER as u16);
        shelf.x += wide as u16;
        Some(corner)
    }
}

/// How an insertion asks you for memory: whether the page of this index and
/// kind holds this many rows from its top, for an entry that is placed there if
/// you say yes. The page after the last ([`GlyphCache::pages`]) is a new one.
///
/// You may add the rows as you are asked, in a texture twice as high, say, or
/// make a page of all [`PAGE_HEIGHT`] at once. Until the page is cleared, a
/// question asks for more of its rows than you have said yes to, and no entry
/// moves. Every texel of a new row is zero, as those of a cleared page are: you
/// fill an entry's pixels, never its gutter. The insertion that asks may also
/// clear the page, which [`GlyphCache::cleared`] says afterwards.
///
/// Say no where you have no memory for them, or no layer in a texture array.
/// Another page then takes the entry, or none, and you draw it by itself. The
/// next entry that needs the rows asks again.
pub type Hold<'a> = dyn FnMut(usize, Kind, u32) -> bool + 'a;

/// Atlas management: the entries, the pages they lie in, and the pages the
/// frame being built clears before it writes into them.
#[derive(Debug)]
pub struct GlyphCache {
    id: Id,
    pages: Vec<Page>,
    /// Flat per-page fill generations (`0..16`, `u16::MAX` when unused);
    /// slots `16..32` stay `u16::MAX` so spilled origins take the cold path.
    page_fills: [u16; FILL_SLOTS],
    /// Flat per-page last-used timestamps.
    page_used: [u64; MAX_PAGES],
    /// Compact 4-byte Robin Hood hash buckets (`0` empty, else `(idx << 5) | psl`).
    buckets: Vec<u32>,
    /// Number of occupied buckets in `buckets` (live + unswept stale).
    bucket_len: usize,
    /// Dense pool of 32-byte entries with shift-free slot coordinates;
    /// `entries[0]` holds `Entry::DEAD` whenever `buckets` is non-empty.
    entries: Vec<Entry>,
    /// Cold intrusive next-index links parallel to `entries`.
    links: Vec<u32>,
    /// Head of entries belonging to cleared pages awaiting [`GlyphCache::sweep`].
    stale_head: u32,
    /// Head of free slots in `entries` ready for reuse.
    free_head: u32,
    /// Shared key owners kept alive once per distinct live allocation.
    owners: Owners,
    /// Out-of-line keys (`TAG_EXTRA`), lazily populated.
    extras: Vec<Option<Key>>,
    free_extras: Vec<u32>,
    /// Out-of-range `[i32; 2]` origins that did not fit in `[i16; 2]`.
    origins: Vec<[i32; 2]>,
    free_origins: Vec<u32>,
    /// What colour glyphs drew instead of their pictures, by their
    /// coverage keys' hashes under `seed`.
    fallbacks: Table<glyph::Fallback>,
    /// Pictures and bitmaps kept beside the pages, by their keys' hashes
    /// under `seed`.
    images: images::Images,
    seed: Seed,
    /// The frames begun and marks made so far, by which uses and clears are
    /// timed.
    now: u64,
    /// When the frame being built began.
    frame: u64,
    /// When something was last drawn that lies in no page.
    outside: u64,
    /// By kind, how many entries the frame has found no room for.
    without: [u64; 2],
    /// By kind, how many frames in a row, up to the last, lacked room for the
    /// same number of entries, and that number.
    lacked: [(u64, u64); 2],
    /// The pages that the frame clears before it writes into them.
    cleared: Vec<usize>,
}

impl Default for GlyphCache {
    fn default() -> GlyphCache {
        GlyphCache {
            id: Id::default(),
            pages: Vec::new(),
            page_fills: [u16::MAX; FILL_SLOTS],
            page_used: [0; MAX_PAGES],
            buckets: Vec::new(),
            bucket_len: 0,
            entries: Vec::new(),
            links: Vec::new(),
            stale_head: NONE,
            free_head: NONE,
            owners: Owners::default(),
            extras: Vec::new(),
            free_extras: Vec::new(),
            origins: Vec::new(),
            free_origins: Vec::new(),
            fallbacks: Table::default(),
            images: images::Images::default(),
            seed: Seed::default(),
            now: 0,
            frame: 0,
            outside: 0,
            without: [0; 2],
            lacked: [(0, 0); 2],
            cleared: Vec::new(),
        }
    }
}

impl GlyphCache {
    pub fn new() -> GlyphCache {
        GlyphCache::default()
    }

    /// Starts a frame, whose uses protect their pages from eviction. After a
    /// frame that used every page of a kind and lacked room, it clears one of
    /// them first: what a screen shows takes far less than the budget, so the
    /// pages hold mostly what it no longer does. They take turns, so that a
    /// letter that stays in each keeps none of them from being cleared. Where
    /// that makes too little room, it waits for twice as many frames before
    /// each next one, so that a still screen that needs more than the pages
    /// hold is not drawn anew all the time. It starts anew once a frame had
    /// room, or lacked it for another number of entries, as what is shown has
    /// changed. O(p) for the p pages.
    pub fn begin_frame(&mut self) {
        self.now += 1;
        self.frame = self.now;
        let pages = &self.pages;
        self.cleared.retain(|&page| pages[page].top == 0);
        // After the first frame without room, the third, the seventh, …
        let clears = |frames: u64| (frames + 1).is_power_of_two();
        for kind in [Kind::Coverage, Kind::Color] {
            let without = std::mem::take(&mut self.without[kind as usize]);
            let (frames, before) = &mut self.lacked[kind as usize];
            // A frame that began with a clear may find another number though it
            // shows the same.
            if without == 0 || without != *before && !clears(*frames) {
                *frames = 0;
            }
            *before = without;
            if without > 0 {
                *frames += 1;
                if clears(*frames)
                    && let Some(index) = self.oldest(kind, |_, page| page.cleared)
                {
                    self.start(index, Page::new(kind, self.now));
                }
            }
        }
    }

    /// Where something begins that is to be drawn again in later frames: a
    /// line of text, or all of a window. Marks may nest. O(1).
    ///
    /// ```
    /// use faetype::atlas::{GlyphCache, Key, Kind, Lease, Slot};
    ///
    /// /// A line of small pictures, with what your renderer makes of them.
    /// #[derive(Default)]
    /// struct Line {
    ///     pictures: Vec<u64>,
    ///     drawn: Vec<Slot>,
    ///     lease: Option<Lease>,
    /// }
    ///
    /// /// Fills `drawn` of the lines that have to be made anew; how many had to.
    /// fn draw(cache: &mut GlyphCache, lines: &mut [Line]) -> usize {
    ///     cache.begin_frame();
    ///     // First what stays, so that nothing new takes a page of it.
    ///     for line in &mut *lines {
    ///         line.lease = line.lease.filter(|&lease| cache.renew(lease));
    ///     }
    ///     let mut anew = 0;
    ///     for line in lines.iter_mut().filter(|line| line.lease.is_none()) {
    ///         line.drawn.clear();
    ///         let mark = cache.mark();
    ///         for &id in &line.pictures {
    ///             let key = Key::Picture(id);
    ///             // Here you also have a new slot's pixels uploaded, and draw a
    ///             // picture that got none by itself.
    ///             let slot = cache.find(&key).or_else(|| {
    ///                 cache.insert(key, Kind::Color, 16, 16, [0, 0], &mut |_, _, _| true)
    ///             });
    ///             line.drawn.extend(slot);
    ///         }
    ///         line.lease = cache.lease(mark);
    ///         anew += 1;
    ///     }
    ///     anew
    /// }
    ///
    /// let line = |pictures| Line { pictures, ..Line::default() };
    /// let mut lines = [line(vec![1, 2, 1]), line(vec![2, 3])];
    /// let mut cache = GlyphCache::new();
    /// assert_eq!(draw(&mut cache, &mut lines), 2);
    /// // The lines moved or changed their colour, but their pictures did not.
    /// assert_eq!(draw(&mut cache, &mut lines), 0);
    /// ```
    pub fn mark(&mut self) -> Mark {
        self.now += 1;
        Mark {
            cache: self.id,
            at: self.now,
        }
    }

    /// The lease of all that was drawn since `mark`, of this frame: the
    /// entries found and inserted, and what was drawn under leases renewed.
    /// `None` when part of it lies in no page, as strips and images do, or
    /// found no room in one: ask for that anew in each frame. What you draw
    /// without this cache it does not cover. O(p) for the p pages.
    pub fn lease(&self, mark: Mark) -> Option<Lease> {
        let whole = mark.cache == self.id && mark.at > self.frame && self.outside < mark.at;
        let used = (0..self.pages.len()).filter(|&index| self.page_used[index] >= mark.at);
        whole.then(|| Lease {
            cache: self.id,
            pages: used.map(|index| 1 << index).sum(),
            at: self.now,
        })
    }

    /// Whether what `lease` covers still lies in its slots, whose pages this
    /// frame then uses, so that it clears none of them. When it does not,
    /// draw it anew, and make a new lease. Renew the leases of all that a
    /// frame shows again before it draws what is new, which could otherwise
    /// clear a page of theirs. Nothing is drawn wrong then, but what lay in
    /// that page is drawn anew. O(p) for the p pages of the lease, mostly one
    /// or two.
    #[must_use]
    pub fn renew(&mut self, lease: Lease) -> bool {
        if lease.cache != self.id {
            return false;
        }
        let mut pages = lease.pages;
        while pages != 0 {
            let index = pages.trailing_zeros() as usize;
            if self.pages[index].cleared > lease.at {
                return false;
            }
            self.page_used[index] = self.now;
            pages &= pages - 1;
        }
        true
    }

    /// The pages the frame clears before it writes into them: those it
    /// added and those it evicted, in order. A page evicted as a frame begins
    /// stays among them until a frame writes into it, so one that writes into
    /// no page need clear none.
    pub fn cleared(&self) -> &[usize] {
        &self.cleared
    }

    pub fn kind(&self, page: usize) -> Kind {
        self.pages[page].kind
    }

    pub fn pages(&self) -> usize {
        self.pages.len()
    }

    /// The slot of `key`'s entry, its page marked used by this frame;
    /// `None` without one, or once its page was cleared of it. O(k) for
    /// comparing the key with each of the boundedly many entries of its
    /// hash, which for a path or a stroke compares its points or commands
    /// unless both share them.
    pub fn find(&mut self, key: &Key) -> Option<Slot> {
        let len = self.buckets.len();
        if len == 0 {
            return None;
        }
        let (key_lo, addr, hash) = match key {
            Key::Glyph {
                instance,
                glyph,
                size,
                phase,
                fit,
                embedded,
            } if *phase < 32 => {
                let key_lo = pack_glyph(*glyph, *size, *phase, *fit, *embedded);
                let hash = hash_pair(&self.seed, instance.hash(), key_lo);
                (key_lo, instance.address() as u64, hash)
            }
            Key::Color {
                instance,
                glyph,
                size,
                phase,
                palette,
                foreground: None,
            } if *phase < 32 && *size < COLOR_INLINE_SIZE_LIMIT => {
                let key_lo = pack_color(*glyph, *size, *phase, *palette);
                let hash = hash_pair(&self.seed, instance.hash(), key_lo);
                (key_lo, instance.address() as u64, hash)
            }
            _ => return self.find_other(key),
        };
        let mask = len - 1;
        let mut at = (hash as usize) & mask;
        let mut saw_key_lo = false;
        for _ in 0..PROBES {
            debug_assert!(at < self.buckets.len());
            // SAFETY: `self.buckets.len()` is a power of two and `mask = len - 1`.
            let b = *unsafe { self.buckets.get_unchecked(at) };
            let idx = (b >> IDX_SHIFT) as usize;
            debug_assert!(idx < self.entries.len());
            // SAFETY: While `self.buckets` is non-empty, `self.entries[0]` is
            // `Entry::DEAD`, every non-empty bucket holds a valid entry index,
            // and `self.entries` only shrinks inside `compact_or_grow()`
            // alongside a full bucket rebuild.
            let entry = unsafe { self.entries.get_unchecked(idx) };
            if entry.key_lo == key_lo {
                if entry.addr == addr {
                    let page = usize::from(entry.page);
                    debug_assert!(page < FILL_SLOTS);
                    // SAFETY: `Entry::new` sets `page` to `(slot.page as u8) |
                    // spill` where `slot.page < MAX_PAGES` and `spill ∈ {0,
                    // MAX_PAGES}`, so `page < FILL_SLOTS`. Slots `MAX_PAGES..`
                    // stay `u16::MAX` while live `entry.fill <= u16::MAX - 1`,
                    // so equality guarantees `page < MAX_PAGES`.
                    if unsafe { *self.page_fills.get_unchecked(page) } == entry.fill {
                        // SAFETY: Equality above guarantees `page < MAX_PAGES`
                        // because `page_fills[MAX_PAGES..]` stays `u16::MAX`
                        // while live `entry.fill <= u16::MAX - 1`.
                        unsafe { *self.page_used.get_unchecked_mut(page) = self.now };
                        return Some(Slot {
                            page: page as u16,
                            x: entry.xywh[0],
                            y: entry.xywh[1],
                            width: entry.xywh[2],
                            height: entry.xywh[3],
                            origin: [i32::from(entry.origin[0]), i32::from(entry.origin[1])],
                        });
                    }
                    return self.hit_slow(idx);
                }
                saw_key_lo = true;
            } else if b == 0 {
                return if saw_key_lo {
                    self.find_equal(hash, key_lo, key)
                } else {
                    None
                };
            }
            at = (at + 1) & mask;
        }
        if saw_key_lo {
            self.find_equal(hash, key_lo, key)
        } else {
            None
        }
    }

    /// Marks `self.entries[idx]`'s page used and returns its [`Slot`],
    /// deferring stale entries and spilled origins to [`GlyphCache::hit_slow`].
    /// O(1).
    #[inline(always)]
    fn hit(&mut self, idx: usize) -> Option<Slot> {
        let entry = &self.entries[idx];
        let page = usize::from(entry.page);
        debug_assert!(page < FILL_SLOTS);
        // SAFETY: Same `page < FILL_SLOTS` and `page < MAX_PAGES` invariant as
        // in [`GlyphCache::find`].
        if unsafe { *self.page_fills.get_unchecked(page) } == entry.fill {
            // SAFETY: Equality above guarantees `page < MAX_PAGES`.
            unsafe { *self.page_used.get_unchecked_mut(page) = self.now };
            return Some(Slot {
                page: page as u16,
                x: entry.xywh[0],
                y: entry.xywh[1],
                width: entry.xywh[2],
                height: entry.xywh[3],
                origin: [i32::from(entry.origin[0]), i32::from(entry.origin[1])],
            });
        }
        self.hit_slow(idx)
    }

    /// Handles a hit whose page may be cleared or whose origin spilled out of
    /// `[i16; 2]`. O(1).
    #[cold]
    #[inline(never)]
    fn hit_slow(&mut self, idx: usize) -> Option<Slot> {
        let entry = self.entries[idx];
        let page = entry.page();
        if self.page_fills[page] != entry.fill {
            return None;
        }
        self.page_used[page] = self.now;
        let origin = if entry.is_spilled() {
            self.origins[entry.spill_index()]
        } else {
            [i32::from(entry.origin[0]), i32::from(entry.origin[1])]
        };
        Some(Slot {
            page: page as u16,
            x: entry.xywh[0],
            y: entry.xywh[1],
            width: entry.xywh[2],
            height: entry.xywh[3],
            origin,
        })
    }

    /// Lookup for non-glyph/non-inline-colour keys (`Path`, `Stroke`, `Svg`,
    /// `Picture`, `TAG_EXTRA`). O(k).
    #[inline(never)]
    fn find_other(&mut self, key: &Key) -> Option<Slot> {
        let c = classify(key, &self.seed);
        if c.key_lo == TAG_EXTRA {
            return self.find_equal(c.hash, c.key_lo, key);
        }
        let tag = c.key_lo & TAG_MASK;
        let ptr_identity = tag == TAG_PICTURE || tag == TAG_SVG;
        let mask = self.buckets.len() - 1;
        let mut at = (c.hash as usize) & mask;
        let mut saw_key_lo = false;
        for _ in 0..PROBES {
            let b = self.buckets[at];
            if b == 0 {
                break;
            }
            let idx = (b >> IDX_SHIFT) as usize;
            let entry = &self.entries[idx];
            if entry.key_lo == c.key_lo {
                if entry.addr == c.addr {
                    return self.hit(idx);
                }
                if !ptr_identity {
                    saw_key_lo = true;
                }
            }
            at = (at + 1) & mask;
        }
        if saw_key_lo {
            self.find_equal(c.hash, c.key_lo, key)
        } else {
            None
        }
    }

    /// Slow lookup for a key whose owner is not shared by address or that is
    /// stored out of line (`TAG_EXTRA`). O(k) for comparing the key with each
    /// of the boundedly many entries of its hash.
    #[cold]
    #[inline(never)]
    fn find_equal(&mut self, hash: u64, key_lo: u64, key: &Key) -> Option<Slot> {
        let mask = self.buckets.len() - 1;
        let mut at = (hash as usize) & mask;
        for _ in 0..PROBES {
            let b = self.buckets[at];
            if b == 0 {
                return None;
            }
            let idx = (b >> IDX_SHIFT) as usize;
            let entry = &self.entries[idx];
            if entry.value_eq(key_lo, key, &self.owners, &self.extras) {
                return self.hit_slow(idx);
            }
            at = (at + 1) & mask;
        }
        None
    }

    /// The image kept beside the pages for `key`, marked used by this
    /// frame, so that the budget drops no image this frame uses; a key
    /// whose home in the lookup table is crowded may still make the table
    /// forget one (`crate::lookup`). O(k + log n) for comparing the key
    /// with each of the boundedly many images of its hash, and n images
    /// kept.
    pub fn find_image(&mut self, key: &Key) -> Option<Arc<Image>> {
        let hash = key.lookup_hash(&self.seed);
        let image = self.images.find(hash, key, self.frame)?;
        self.outside = self.now;
        Some(image)
    }

    /// `image`, kept beside the pages as `key`'s and used by this frame, in
    /// place of any image kept for it: within [`IMAGE_BUDGET`] bytes, each
    /// image charged its pixels and [`IMAGE_OVERHEAD`], after dropping the
    /// least recently used images this frame has not used until it fits;
    /// not kept when it has no pixels, does not fit beside the images this
    /// frame used, or passes the budget alone. A caller keeps here the
    /// pictures it draws for keys of its own, such as [`Key::Svg`]'s past
    /// [`MAX_ENTRY`] a side, and finds them with
    /// [`GlyphCache::find_image`]; only [`GlyphCache::glyph`] moves a kept
    /// image into an entry. O(k + (d + 1) log n) amortised for comparing
    /// keys as for [`GlyphCache::find_image`], d images dropped, and n
    /// kept.
    pub fn insert_image(&mut self, key: Key, image: Image) -> Arc<Image> {
        self.outside = self.now;
        let hash = key.lookup_hash(&self.seed);
        self.images.insert(hash, key, image, self.frame)
    }

    /// A slot of `width` × `height` pixels, at most [`MAX_ENTRY`] a side,
    /// starting `origin` pixels from where it is drawn, for `key`'s new
    /// entry in a page of `kind`: in a page with room, else in a new page
    /// while the kind is within its budget, else in the least recently used
    /// page of the kind the frame has not used, cleared, each only if `hold`
    /// has the rows that it takes; `None` for larger sides, or when none of
    /// them has room. An entry of `key` already held is replaced. An entry
    /// that the lookup table drops for another of its home (`crate::lookup`)
    /// is a miss from then on, its pixels unused until its page is cleared.
    /// O(p + k) for the p pages, at most [`COVERAGE_PAGES`] and
    /// [`COLOR_PAGES`], and for comparing the key with each of the
    /// boundedly many entries of its hash, amortised over the doubling of
    /// the table and the growth of the entry pool: clearing a page adds
    /// nothing.
    pub fn insert(
        &mut self,
        key: Key,
        kind: Kind,
        width: u32,
        height: u32,
        origin: [i32; 2],
        hold: &mut Hold<'_>,
    ) -> Option<Slot> {
        let now = self.now;
        if width.max(height) > MAX_ENTRY {
            self.outside = now;
            return None;
        }
        let placed = self
            .pages
            .iter_mut()
            .enumerate()
            .filter(|(_, page)| page.kind == kind)
            .find_map(|(index, page)| {
                let corner = page.allocate(width, height, |rows| hold(index, kind, rows))?;
                Some((index, corner))
            });
        let placed = placed.or_else(|| {
            let mut page = Page::new(kind, now);
            let mut place = |index| {
                let corner = page.allocate(width, height, |rows| hold(index, kind, rows))?;
                Some((index, corner))
            };
            let count = self.pages.iter().filter(|page| page.kind == kind).count();
            let new = (count < kind.budget()).then_some(self.pages.len());
            let placed = new
                .and_then(&mut place)
                .or_else(|| place(self.oldest(kind, |index, _| self.page_used[index])?))?;
            self.start(placed.0, page);
            Some(placed)
        });
        let Some((page, [x, y])) = placed else {
            self.outside = now;
            self.without[kind as usize] += 1;
            return None;
        };
        let slot = Slot {
            page: page as u16,
            x,
            y,
            width: width as u16,
            height: height as u16,
            origin,
        };
        if self.stale_head != NONE {
            self.sweep();
        }
        self.page_used[page] = now;
        let fill = self.page_fills[page];
        if self.buckets.is_empty() || (self.bucket_len + 1) * 2 > self.buckets.len() {
            self.compact_or_grow();
        }
        let c = classify(&key, &self.seed);
        self.upsert(c, key, slot, fill);
        Some(slot)
    }

    /// Finds an equal entry and replaces it, or inserts a new entry by Robin
    /// Hood probing in a single pass. O(PROBES + c) amortised for the c
    /// entries in its cluster.
    fn upsert(&mut self, c: Classified, key: Key, slot: Slot, fill: u16) {
        let mask = self.buckets.len() - 1;
        let mut at = (c.hash as usize) & mask;
        let mut distance = 0u32;
        while distance < PROBES as u32 {
            let b = self.buckets[at];
            if b == 0 {
                let addr = self.acquire_addr(c, key);
                let idx = self.alloc_entry(c.key_lo, addr, slot, fill);
                self.buckets[at] = make_bucket(idx, distance);
                self.bucket_len += 1;
                return;
            }
            let idx = (b >> IDX_SHIFT) as usize;
            let entry = &self.entries[idx];
            if entry.key_lo == c.key_lo
                && ((c.key_lo != TAG_EXTRA && entry.addr == c.addr)
                    || entry.value_eq(c.key_lo, &key, &self.owners, &self.extras))
            {
                self.replace_entry(at, idx, c, key, slot, fill);
                return;
            }
            if (b & PSL_MASK) < distance {
                break;
            }
            at = (at + 1) & mask;
            distance += 1;
        }
        let addr = self.acquire_addr(c, key);
        let idx = self.alloc_entry(c.key_lo, addr, slot, fill);
        let mut carried = idx << IDX_SHIFT;
        while distance < PROBES as u32 {
            let occupant = self.buckets[at];
            if occupant == 0 {
                self.buckets[at] = (carried & !PSL_MASK) | distance;
                self.bucket_len += 1;
                return;
            }
            let theirs = occupant & PSL_MASK;
            if theirs < distance {
                self.buckets[at] = (carried & !PSL_MASK) | distance;
                carried = occupant;
                distance = theirs;
            }
            at = (at + 1) & mask;
            distance += 1;
        }
        let last = at.wrapping_sub(1) & mask;
        let dropped = std::mem::replace(
            &mut self.buckets[last],
            (carried & !PSL_MASK) | (PROBES as u32 - 1),
        );
        self.kill_entry(dropped >> IDX_SHIFT);
    }

    fn replace_entry(
        &mut self,
        bucket_at: usize,
        old_idx: usize,
        c: Classified,
        key: Key,
        slot: Slot,
        fill: u16,
    ) {
        let old = self.entries[old_idx];
        let old_page = old.page();
        let old_fill = old.fill;
        let new_addr = self.acquire_addr(c, key);
        self.release_entry_resources(old);
        if old_page == usize::from(slot.page) && old_fill == fill {
            self.entries[old_idx] = Entry::new(
                c.key_lo,
                new_addr,
                slot,
                fill,
                &mut self.origins,
                &mut self.free_origins,
            );
            return;
        }
        self.entries[old_idx].key_lo = TAG_DEAD;
        let new_idx = self.alloc_entry(c.key_lo, new_addr, slot, fill);
        let psl = self.buckets[bucket_at] & PSL_MASK;
        self.buckets[bucket_at] = make_bucket(new_idx, psl);
    }

    fn acquire_addr(&mut self, c: Classified, key: Key) -> u64 {
        match c.key_lo & TAG_MASK {
            TAG_PICTURE => c.addr,
            TAG_EXTRA => match self.free_extras.pop() {
                Some(idx) => {
                    self.extras[idx as usize] = Some(key);
                    u64::from(idx)
                }
                None => {
                    let idx = self.extras.len() as u64;
                    self.extras.push(Some(key));
                    idx
                }
            },
            _ => {
                self.owners
                    .acquire(take_owner(key), c.addr, c.own_hash, &self.seed);
                c.addr
            }
        }
    }

    fn release_entry_resources(&mut self, entry: Entry) {
        if entry.is_spilled() {
            self.free_origins.push(entry.spill_index() as u32);
        }
        match entry.tag() {
            TAG_PATH | TAG_STROKE | TAG_GLYPH | TAG_COLOR | TAG_SVG => {
                self.owners.release(entry.addr);
            }
            TAG_EXTRA => {
                let idx = entry.addr as usize;
                self.extras[idx] = None;
                self.free_extras.push(entry.addr as u32);
            }
            _ => {}
        }
    }

    fn kill_entry(&mut self, idx: u32) {
        let entry = self.entries[idx as usize];
        if entry.tag() != TAG_DEAD {
            self.release_entry_resources(entry);
            self.entries[idx as usize].key_lo = TAG_DEAD;
        }
    }

    /// Allocates an entry slot (reusing `free_head` or growing the pool by 2×
    /// up to 256, then 1,5×) and prepends it to its page's intrusive list.
    /// O(1) amortised.
    fn alloc_entry(&mut self, key_lo: u64, addr: u64, slot: Slot, fill: u16) -> u32 {
        let page = &mut self.pages[usize::from(slot.page)];
        let entry = Entry::new(
            key_lo,
            addr,
            slot,
            fill,
            &mut self.origins,
            &mut self.free_origins,
        );
        let idx = if self.free_head != NONE {
            let idx = self.free_head;
            self.free_head = self.links[idx as usize];
            self.entries[idx as usize] = entry;
            idx
        } else {
            if self.entries.len() == self.entries.capacity() {
                let cap = self.entries.capacity();
                let new_cap = if cap < 256 {
                    (cap * 2).max(16)
                } else {
                    cap + cap / 2
                };
                let more = new_cap - cap;
                self.entries.reserve_exact(more);
                self.links.reserve_exact(more);
            }
            let idx = self.entries.len() as u32;
            self.entries.push(entry);
            self.links.push(NONE);
            idx
        };
        self.links[idx as usize] = page.head;
        page.head = idx;
        if page.tail == NONE {
            page.tail = idx;
        }
        idx
    }

    /// Grows `buckets` without copying `entries` when no dead or stale entries
    /// exist; otherwise compacts dead/stale entries densely and rebuilds
    /// `buckets` in place or doubled. O(b + n) for b buckets and n entries.
    fn compact_or_grow(&mut self) {
        if self.buckets.is_empty() {
            self.buckets = vec![0; PROBES];
            self.entries.push(Entry::DEAD);
            self.links.push(NONE);
            return;
        }
        let mut live = 0usize;
        let fills = &self.page_fills;
        for &b in &self.buckets {
            if b == 0 {
                continue;
            }
            let entry = &self.entries[(b >> IDX_SHIFT) as usize];
            if entry.tag() != TAG_DEAD && entry.fill == fills[entry.page()] {
                live += 1;
            }
        }
        let mut size = self.buckets.len();
        if (live + 1) * 2 > size {
            size = (size * 2).max(PROBES);
        }
        if live + 1 == self.entries.len() {
            if size == self.buckets.len() {
                return;
            }
            let old_buckets = std::mem::replace(&mut self.buckets, vec![0; size]);
            self.bucket_len = 0;
            let mut last_owner = None;
            for b in old_buckets {
                if b == 0 {
                    continue;
                }
                let idx = b >> IDX_SHIFT;
                let hash = self.entries[idx as usize].hash(
                    &self.owners,
                    &self.extras,
                    &self.seed,
                    &mut last_owner,
                );
                self.place_rehash(hash, idx);
            }
            return;
        }
        let mut new_origins = Vec::new();
        let mut new_entries = Vec::with_capacity((live + 2).max(16));
        let mut new_links = Vec::with_capacity((live + 2).max(16));
        new_entries.push(Entry::DEAD);
        new_links.push(NONE);
        for page in &mut self.pages {
            page.head = NONE;
            page.tail = NONE;
        }
        let mut old_buckets = std::mem::take(&mut self.buckets);
        if size == old_buckets.len() {
            old_buckets.fill(0);
            self.buckets = old_buckets;
        } else {
            self.buckets = vec![0; size];
        }
        self.bucket_len = 0;
        let mut old_entries = std::mem::take(&mut self.entries);
        let old_origins = std::mem::take(&mut self.origins);
        for entry in &old_entries[1..] {
            if entry.tag() != TAG_DEAD && entry.fill != self.page_fills[entry.page()] {
                self.release_entry_resources(*entry);
            }
        }
        self.free_origins.clear();
        let mut last_owner = None;
        for mut kept in old_entries.drain(1..) {
            if kept.tag() == TAG_DEAD || kept.fill != self.page_fills[kept.page()] {
                continue;
            }
            if kept.is_spilled() {
                let new_at = new_origins.len() as u32;
                new_origins.push(old_origins[kept.spill_index()]);
                kept.origin = [new_at as u16 as i16, (new_at >> 16) as u16 as i16];
            }
            let page = &mut self.pages[kept.page()];
            let new_idx = new_entries.len() as u32;
            new_links.push(page.head);
            page.head = new_idx;
            if page.tail == NONE {
                page.tail = new_idx;
            }
            let hash = kept.hash(&self.owners, &self.extras, &self.seed, &mut last_owner);
            new_entries.push(kept);
            self.place_rehash(hash, new_idx);
        }
        self.entries = new_entries;
        self.links = new_links;
        self.origins = new_origins;
        self.stale_head = NONE;
        self.free_head = NONE;
    }

    /// Compacts all dead entries and resets every page's fill generation to 0
    /// before `u16::MAX - 1` can wrap into the unused sentinel. O(b + n).
    fn reset_fills(&mut self) {
        self.compact_or_grow();
        for index in 0..self.pages.len() {
            self.page_fills[index] = 0;
        }
        if self.entries.len() > 1 {
            for entry in &mut self.entries[1..] {
                entry.fill = 0;
            }
        }
    }

    /// Inserts `idx` (known absent) into `self.buckets` during compaction/grow.
    /// O(c) for cluster length c.
    fn place_rehash(&mut self, hash: u64, idx: u32) {
        let mask = self.buckets.len() - 1;
        let mut carried = make_bucket(idx, 0);
        let mut at = (hash as usize) & mask;
        let mut distance = 0u32;
        loop {
            let occupant = self.buckets[at];
            if occupant == 0 {
                self.buckets[at] = (carried & !PSL_MASK) | distance;
                self.bucket_len += 1;
                return;
            }
            let theirs = occupant & PSL_MASK;
            if theirs < distance {
                self.buckets[at] = (carried & !PSL_MASK) | distance;
                carried = occupant;
                distance = theirs;
            }
            at = (at + 1) & mask;
            distance += 1;
            debug_assert!(
                distance < PROBES as u32,
                "compacting/doubling drops no entry"
            );
        }
    }

    /// Removes the bucket pointing to `idx`, shifting back following entries
    /// that lie past their home. O(PROBES + c) for cluster length c.
    fn remove_bucket(&mut self, hash: u64, idx: u32) -> bool {
        if self.buckets.is_empty() {
            return false;
        }
        let mask = self.buckets.len() - 1;
        let mut at = (hash as usize) & mask;
        let target = idx << IDX_SHIFT;
        for _ in 0..PROBES {
            let b = self.buckets[at];
            if b == 0 {
                return false;
            }
            if (b & !PSL_MASK) == target {
                loop {
                    let next = (at + 1) & mask;
                    let nb = self.buckets[next];
                    if nb != 0 && (nb & PSL_MASK) > 0 {
                        self.buckets[at] = nb - 1;
                        at = next;
                    } else {
                        self.buckets[at] = 0;
                        self.bucket_len -= 1;
                        return true;
                    }
                }
            }
            at = (at + 1) & mask;
        }
        false
    }

    /// The page of `kind` whose `last` is the earliest among those that have
    /// allocated rows, none used by the frame. O(p) for the p pages.
    fn oldest(&self, kind: Kind, last: impl Fn(usize, &Page) -> u64) -> Option<usize> {
        let pages = self.pages.iter().enumerate().filter(|(index, page)| {
            page.kind == kind && self.page_used[*index] < self.frame && page.top > 0
        });
        let (index, _) = pages.min_by_key(|(index, page)| last(*index, page))?;
        Some(index)
    }

    /// Puts `page`, which the frame clears, after the last, or in place of page
    /// `index`. The entries of that one stay in the table, not found, until
    /// [`GlyphCache::sweep`] removes them. O(1), amortised.
    fn start(&mut self, index: usize, page: Page) {
        if index < self.pages.len() {
            // Reserve `u16::MAX` as the unused-page sentinel.
            if self.page_fills[index] == u16::MAX - 1 {
                self.reset_fills();
            }
            let old = std::mem::replace(&mut self.pages[index], page);
            self.page_fills[index] = self.page_fills[index].wrapping_add(1);
            self.page_used[index] = self.now;
            if old.head != NONE {
                self.links[old.tail as usize] = self.stale_head;
                self.stale_head = old.head;
            }
        } else {
            self.page_fills[index] = 0;
            self.page_used[index] = self.now;
            self.pages.push(page);
        }
        self.cleared.push(index);
    }

    /// Takes two entries from cleared pages, if any are left, removes them
    /// from the table, releases their resources, and returns their slots to
    /// `free_head`. Each insertion runs it and adds one entry, so neither
    /// stale entries nor table occupancy ever pass the most entries placed
    /// in the pages at once, and all of a cleared page's entries are gone
    /// after at most as many insertions as it held. O(PROBES + c) for cluster
    /// length c.
    fn sweep(&mut self) {
        let mut last_owner = None;
        for _ in 0..2 {
            let idx = self.stale_head;
            if idx == NONE {
                return;
            }
            let entry = self.entries[idx as usize];
            self.stale_head = self.links[idx as usize];
            if entry.tag() != TAG_DEAD {
                let hash = entry.hash(&self.owners, &self.extras, &self.seed, &mut last_owner);
                self.remove_bucket(hash, idx);
                self.release_entry_resources(entry);
                self.entries[idx as usize].key_lo = TAG_DEAD;
            }
            self.links[idx as usize] = self.free_head;
            self.free_head = idx;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fit::Reference;
    use crate::unicode::props::Script;
    use std::collections::HashMap;

    /// The entries of 256 px a side that a page holds: with their gutters
    /// 258 × 260, 3 on each of 15 shelves.
    const LARGE: u64 = 45;

    fn picture(id: u64) -> Key {
        Key::Picture(id)
    }

    /// Inserts `key` of `width` × `height`, adding pages freely.
    fn insert(
        cache: &mut GlyphCache,
        key: Key,
        kind: Kind,
        width: u32,
        height: u32,
    ) -> Option<Slot> {
        cache.insert(key, kind, width, height, [0, 0], &mut |_, _, _| true)
    }

    #[test]
    fn packs_shelves_per_height_class_with_a_gutter() {
        let mut cache = GlyphCache::new();
        cache.begin_frame();
        // 10 px tall with its gutter is 12, class 3; 9 px is 11, also 12.
        let a = insert(&mut cache, picture(1), Kind::Color, 20, 10).unwrap();
        let b = insert(&mut cache, picture(2), Kind::Color, 30, 9).unwrap();
        assert_eq!((a.page, a.x, a.y), (0, 1, 1));
        assert_eq!((b.x, b.y), (23, 1));
        // 11 px with its gutter is 13: the next class, on a new shelf below.
        let c = insert(&mut cache, picture(3), Kind::Color, 5, 11).unwrap();
        assert_eq!((c.x, c.y), (1, 13));
        // A shelf full to its last column starts another of its class.
        for id in 10..13 {
            insert(&mut cache, picture(id), Kind::Color, MAX_ENTRY, 10).unwrap();
        }
        let last = insert(
            &mut cache,
            picture(4),
            Kind::Color,
            PAGE_WIDTH - 828 - 2,
            10,
        )
        .unwrap();
        assert_eq!((last.x, last.y), (829, 1));
        let next = insert(&mut cache, picture(5), Kind::Color, 1, 10).unwrap();
        assert_eq!((next.x, next.y), (1, 29));
        assert_eq!(cache.pages[0].top, 40);
        // So does one that would pass the last column by one.
        for id in 20..23 {
            insert(&mut cache, picture(id), Kind::Color, MAX_ENTRY, 20).unwrap();
        }
        let wide = PAGE_WIDTH - 774 - 1;
        let over = insert(&mut cache, picture(23), Kind::Color, wide, 20).unwrap();
        assert_eq!((over.x, over.y, cache.pages[0].top), (1, 65, 88));
        assert_eq!(cache.find(&picture(2)), Some(b));
        assert_eq!(cache.cleared(), [0]);
    }

    /// An entry past [`MAX_ENTRY`] a side gets no slot and adds no page, also
    /// one whose side would fit once cut to 16 bits, and no lease covers it.
    #[test]
    fn gives_no_slot_past_the_largest_entry() {
        let mut cache = GlyphCache::new();
        cache.begin_frame();
        for side in [MAX_ENTRY + 1, PAGE_WIDTH, (1 << 16) + 8, u32::MAX] {
            for [width, height] in [[side, 8], [8, side]] {
                let mark = cache.mark();
                let slot = insert(&mut cache, picture(1), Kind::Color, width, height);
                assert_eq!((slot, cache.pages()), (None, 0), "{width} × {height}");
                assert!(cache.lease(mark).is_none());
            }
        }
        assert!(insert(&mut cache, picture(1), Kind::Color, MAX_ENTRY, MAX_ENTRY).is_some());
    }

    #[test]
    fn adds_a_page_only_when_every_page_of_its_kind_is_full() {
        let mut cache = GlyphCache::new();
        cache.begin_frame();
        for id in 0..LARGE {
            assert_eq!(
                insert(&mut cache, picture(id), Kind::Color, 256, 256)
                    .unwrap()
                    .page,
                0
            );
        }
        let coverage = insert(&mut cache, picture(99), Kind::Coverage, 4, 4).unwrap();
        assert_eq!(coverage.page, 1);
        assert_eq!(
            insert(&mut cache, picture(LARGE), Kind::Color, 256, 256)
                .unwrap()
                .page,
            2
        );
        // A small entry still fits the first page's last shelf row.
        assert_eq!(
            insert(&mut cache, picture(50), Kind::Color, 16, 16)
                .unwrap()
                .page,
            0
        );
        assert_eq!(cache.kind(1), Kind::Coverage);
        assert_eq!(cache.cleared(), [0, 1, 2]);
    }

    #[test]
    fn evicts_the_least_recently_used_page_the_frame_has_not_used() {
        let mut cache = GlyphCache::new();
        // Four color pages, filled in frames 1 to 4.
        for frame in 0..4u64 {
            cache.begin_frame();
            for id in 0..LARGE {
                insert(&mut cache, picture(frame * 100 + id), Kind::Color, 256, 256).unwrap();
            }
        }
        assert_eq!(cache.pages(), 4);
        // Frame 5 uses pages 0 and 2: a new entry clears page 1, the least
        // recently used of the others, and drops its entries.
        cache.begin_frame();
        cache.find(&picture(0)).unwrap();
        cache.find(&picture(200)).unwrap();
        let slot = insert(&mut cache, picture(999), Kind::Color, 256, 256).unwrap();
        assert_eq!((slot.page, slot.x, slot.y), (1, 1, 1));
        assert_eq!(cache.cleared(), [1]);
        assert!(cache.find(&picture(100)).is_none());
        assert!(cache.find(&picture(100 + LARGE - 1)).is_none());
        assert!(cache.find(&picture(300)).is_some());
        // Now frame 5 uses pages 0 to 3: a page-sized entry that fits none
        // of them finds nothing to evict.
        for id in 1..LARGE {
            insert(&mut cache, picture(1000 + id), Kind::Color, 256, 256).unwrap();
        }
        assert!(insert(&mut cache, picture(2000), Kind::Color, 256, 256).is_none());
        // The next frame clears the page that was cleared the longest ago.
        cache.begin_frame();
        assert_eq!(cache.cleared(), [0]);
        assert_eq!(
            insert(&mut cache, picture(2000), Kind::Color, 256, 256)
                .unwrap()
                .page,
            0
        );
    }

    #[test]
    fn evicts_when_the_device_refuses_a_new_page() {
        let mut cache = GlyphCache::new();
        cache.begin_frame();
        for id in 0..LARGE {
            insert(&mut cache, picture(id), Kind::Coverage, 256, 256).unwrap();
        }
        // Within the budget, but the device refuses the page: the full
        // page is used this frame, so nothing fits.
        let refuse = &mut |page, _, _| page == 0;
        assert!(
            cache
                .insert(picture(LARGE), Kind::Coverage, 256, 256, [0, 0], refuse)
                .is_none()
        );
        cache.begin_frame();
        let slot = cache
            .insert(picture(LARGE), Kind::Coverage, 256, 256, [0, 0], refuse)
            .unwrap();
        assert_eq!(slot.page, 0);
        assert!(cache.find(&picture(0)).is_none());
    }

    /// Keys that all share one hash, as an adversary's would: each find
    /// returns the key's own slot or a miss, the table holds a bounded
    /// number of them, and eviction clears only the entries in its page.
    #[test]
    fn colliding_keys_find_their_own_slots_or_miss() {
        let mut cache = GlyphCache::new();
        // A picture key's hash multiplies by the seed's second word xored
        // with the picture variant's tag; with that word the tag, every
        // picture's hash is 0.
        cache.seed = Seed::fixed([7, TAG_PICTURE]);
        assert_eq!(hash_pair(&cache.seed, 1, TAG_PICTURE), 0);
        assert_eq!(hash_pair(&cache.seed, 2, TAG_PICTURE), 0);
        cache.begin_frame();
        let mut slots = Vec::new();
        for id in 0..200 {
            let key = picture(id);
            let slot = insert(&mut cache, key.clone(), Kind::Color, 16, 16).unwrap();
            assert_eq!(cache.find(&key), Some(slot));
            slots.push((key, slot));
        }
        assert_eq!(cache.pages(), 1);
        assert!(cache.bucket_len <= PROBES);
        let mut found = 0;
        for (key, slot) in &slots {
            if let Some(at) = cache.find(key) {
                assert_eq!(at, *slot);
                found += 1;
            }
        }
        assert_eq!(found, cache.bucket_len);
        // A key dropped from page 0 and inserted again into another page
        // keeps its new entry when page 0 is cleared.
        let (dropped, _) = slots[100].clone();
        assert!(cache.find(&dropped).is_none());
        let again = insert(&mut cache, dropped.clone(), Kind::Coverage, 16, 16).unwrap();
        assert_eq!(again.page, 1);
        cache.begin_frame();
        assert_eq!(
            cache.oldest(Kind::Color, |index, _| cache.page_used[index]),
            Some(0)
        );
        cache.start(0, Page::new(Kind::Color, cache.now));
        while cache.stale_head != NONE {
            cache.sweep();
        }
        assert_eq!(cache.find(&dropped), Some(again));
        assert_eq!(cache.bucket_len, 1);
    }

    /// Keys that share a hash are told apart by all that an entry holds of its
    /// key: the path, stroke, or face instance, the other fields, or the whole
    /// key.
    #[test]
    fn a_key_finds_no_entry_of_another_with_its_hash() {
        use crate::outline::Command;
        use crate::stroke::StrokeStyle;
        let misses = |seed, held: &Key, other: &Key| {
            let mut cache = GlyphCache::new();
            cache.seed = Seed::fixed(seed);
            assert_eq!(
                held.lookup_hash(&cache.seed),
                other.lookup_hash(&cache.seed)
            );
            cache.begin_frame();
            assert!(insert(&mut cache, held.clone(), Kind::Coverage, 8, 8).is_some());
            assert!(cache.find(other).is_none(), "{other:?}");
        };
        // Each is made anew, so that none is found by a shared address.
        let faces = crate::test_fonts::bundled();
        let instance = |face: usize| FaceInstance::new(faces[face].clone(), &[]);
        let path = |x| Path::new(&[vec![[0.0, 0.0], [x, 0.0], [x, 4.0]]]);
        let stroke = |x| {
            let line = vec![Command::Move([0.0, 0.0]), Command::Quad([x, 0.0], [x, 4.0])];
            Stroked::new(line, StrokeStyle::default())
        };
        let glyph = |face, size| Key::Glyph {
            instance: instance(face),
            glyph: 3,
            size,
            phase: 0,
            fit: Mode::None,
            embedded: false,
        };
        let filled = |x, scale| Key::Path {
            path: path(x),
            rule: FillRule::NonZero,
            scale,
        };
        let stroked = |x, scale| Key::Stroke {
            stroke: stroke(x),
            scale,
        };
        // A hash is a product of the shared part's hash and the other fields,
        // each xored with a word of the seed, which makes it 0 if it equals one.
        for (own, [held, fields, shared], key_lo) in [
            (
                instance(0).hash(),
                [glyph(0, 64), glyph(0, 68), glyph(1, 64)],
                pack_glyph(3, 64, 0, Mode::None, false),
            ),
            (
                path(4.0).hash(),
                [filled(4.0, 1), filled(4.0, 2), filled(5.0, 1)],
                TAG_PATH | 1u64,
            ),
            (
                stroke(4.0).hash(),
                [stroked(4.0, 1), stroked(4.0, 2), stroked(5.0, 1)],
                TAG_STROKE | 1u64,
            ),
        ] {
            misses([own, 0], &held, &fields);
            misses([0, key_lo], &held, &shared);
        }
        // A colour glyph with foreground (extra key) ends with its phase and glyph.
        let color = |size| Key::Color {
            instance: instance(0),
            glyph: 3,
            size,
            phase: 0,
            palette: 0,
            foreground: Some([0; 4]),
        };
        misses([0, 3], &color(64), &color(68));
    }

    /// A page cleared for a new entry gives none of its entries any more,
    /// though the insertion takes only two of them out of the table and
    /// each later one two more, so that the table never holds more than the
    /// page did, and all are gone after as many insertions as the page held
    /// entries, however often it is cleared meanwhile; a key among them
    /// inserted again is found in its new slot, before and after its old
    /// entry's turn.
    #[test]
    fn a_cleared_page_s_entries_are_not_found_and_leave_two_an_insertion() {
        let mut cache = GlyphCache::new();
        // One page, of 32 × 128 entries of 30 px or LARGE of 256 px.
        let insert = |cache: &mut GlyphCache, id, side| {
            let one = &mut |page, _, _| page == 0;
            cache.insert(picture(id), Kind::Color, side, side, [0, 0], one)
        };
        cache.begin_frame();
        for id in 0..4096 {
            insert(&mut cache, id, 30).unwrap();
        }
        assert!(insert(&mut cache, 4096, 30).is_none());
        // The table may have dropped entries of crowded homes.
        let full = cache.bucket_len;
        assert!(full > 4000);
        cache.begin_frame();
        let again = insert(&mut cache, 7, 30).unwrap();
        assert_eq!((cache.cleared(), again.x, again.y), (&[0][..], 1, 1));
        assert!(cache.bucket_len + 2 >= full);
        for id in 0..4096 {
            let slot = cache.find(&picture(id));
            assert_eq!(slot, (id == 7).then_some(again), "{id}");
        }
        for id in 5000..5000 + 4095 {
            insert(&mut cache, id, 30).unwrap();
            assert!(cache.bucket_len <= 4096);
        }
        assert_eq!(cache.stale_head, NONE);
        assert_eq!(cache.find(&picture(7)), Some(again));
        // Cleared after every LARGE entries of 256 px, the page still leaves none of
        // its small ones in the end.
        for id in 10_000..20_000 {
            cache.begin_frame();
            insert(&mut cache, id, 256).unwrap();
            let most = if id < 14_096 { 4096 } else { LARGE as usize };
            assert!(cache.bucket_len <= most, "{id}");
        }
        assert!((5000..9095).all(|id| cache.find(&picture(id)).is_none()));
    }

    /// Random insertions and finds of entries of random sizes over pages
    /// cleared many times: a key is found in the slot its last insertion
    /// gave it or not at all, and not at all once its page was cleared; and
    /// no two entries of a page overlap, gutters included.
    #[test]
    fn finds_only_entries_whose_pixels_are_theirs() {
        let mut state = 5u64;
        let mut below = |n: u64| {
            state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
            (state >> 33) % n
        };
        let mut cache = GlyphCache::new();
        let mut held: HashMap<u64, Slot> = HashMap::new();
        // Whose each 2 × 2 px of each page's rows are.
        let mut owners: Vec<Vec<u64>> = Vec::new();
        let (mut clears, mut lost, mut refused) = (0, 0, 0);
        for _ in 0..1500 {
            cache.begin_frame();
            for &page in cache.cleared() {
                held.retain(|_, slot| usize::from(slot.page) != page);
                owners[page].fill(u64::MAX);
                clears += 1;
            }
            for _ in 0..8 {
                let id = below(3000);
                if let Some(slot) = cache.find(&picture(id)) {
                    assert_eq!(held.get(&id), Some(&slot));
                    continue;
                }
                lost += usize::from(held.remove(&id).is_some());
                let sides = [below(128) as u32 * 2, below(128) as u32 * 2];
                let before = cache.cleared().len();
                let slot = cache.insert(
                    picture(id),
                    Kind::Color,
                    sides[0],
                    sides[1],
                    [0, 0],
                    &mut |page, _, rows| {
                        owners.resize_with(owners.len().max(page + 1), Vec::new);
                        owners[page].resize((PAGE_WIDTH * rows / 4) as usize, u64::MAX);
                        true
                    },
                );
                let Some(slot) = slot else {
                    assert!((0..cache.pages.len()).all(|p| cache.page_used[p] >= cache.frame));
                    refused += 1;
                    continue;
                };
                if let Some(&page) = cache.cleared().get(before) {
                    held.retain(|_, slot| usize::from(slot.page) != page);
                    owners[page].fill(u64::MAX);
                    clears += 1;
                }
                let owners = &mut owners[usize::from(slot.page)];
                for y in (slot.y - 1..slot.y + slot.height + 1).step_by(2) {
                    for x in (slot.x - 1..slot.x + slot.width + 1).step_by(2) {
                        let at = usize::from(y / 2) * PAGE_WIDTH as usize / 2 + usize::from(x / 2);
                        let owner = std::mem::replace(&mut owners[at], id);
                        assert_eq!(owner, u64::MAX, "{id} overlaps");
                    }
                }
                held.insert(id, slot);
            }
        }
        assert!(clears > 20, "{clears}");
        assert!(refused < 100, "{refused}");
        assert_eq!(lost, 0, "entries the table dropped");
        for id in 0..3000 {
            assert_eq!(cache.find(&picture(id)).as_ref(), held.get(&id));
        }
    }

    /// A glyph key whose instance equals the inserted key's without being
    /// shared with it, made anew from the same face, finds the entry; one
    /// of another glyph, size, phase, face, or fit does not.
    #[test]
    fn finds_a_glyph_by_an_equal_instance_not_shared() {
        let faces = crate::test_fonts::bundled();
        let key = |instance: &FaceInstance, glyph, size, phase| Key::Glyph {
            instance: instance.clone(),
            glyph,
            size,
            phase,
            fit: Mode::None,
            embedded: false,
        };
        let one = FaceInstance::new(faces[0].clone(), &[]);
        let other = FaceInstance::new(faces[0].clone(), &[]);
        let another_face = FaceInstance::new(faces[1].clone(), &[]);
        let mut cache = GlyphCache::new();
        cache.begin_frame();
        let slot = insert(&mut cache, key(&one, 3, 64, 1), Kind::Coverage, 8, 8);
        assert!(slot.is_some());
        assert_eq!(cache.find(&key(&one, 3, 64, 1)), slot);
        assert_eq!(cache.find(&key(&other, 3, 64, 1)), slot);
        assert!(cache.find(&key(&other, 4, 64, 1)).is_none());
        assert!(cache.find(&key(&other, 3, 68, 1)).is_none());
        assert!(cache.find(&key(&other, 3, 64, 2)).is_none());
        assert!(cache.find(&key(&another_face, 3, 64, 1)).is_none());
        let refit = |fit, embedded| Key::Glyph {
            instance: other.clone(),
            glyph: 3,
            size: 64,
            phase: 1,
            fit,
            embedded,
        };
        let (greek, latin) = (Reference::of(Script::Greek, 'α'), Reference::LATIN);
        let [greek, latin] = [greek, latin].map(|by| refit(Mode::Light(by), false));
        assert!(cache.find(&latin).is_none());
        assert!(cache.find(&refit(Mode::None, true)).is_none());
        // Each reference fits another picture.
        let fitted = insert(&mut cache, latin.clone(), Kind::Coverage, 8, 8);
        assert!(fitted.is_some() && fitted != slot);
        assert_eq!(cache.find(&latin), fitted);
        assert!(cache.find(&greek).is_none());
    }

    /// A colour glyph's key finds the entry of an equal one, its instance
    /// shared or not, and is told apart from another of a different size,
    /// phase, palette, or text colour, or with a text colour from one
    /// without, and from the glyph's coverage key.
    #[test]
    fn finds_a_colour_glyph_by_its_palette_and_text_colour() {
        let faces = crate::test_fonts::bundled();
        let shared = FaceInstance::new(faces[0].clone(), &[]);
        let key = |size, phase, palette, foreground: Option<[f32; 4]>| Key::Color {
            instance: shared.clone(),
            glyph: 3,
            size,
            phase,
            palette,
            foreground: foreground.map(|c| c.map(f32::to_bits)),
        };
        let red = Some([1.0, 0.0, 0.0, 1.0]);
        let mut cache = GlyphCache::new();
        cache.begin_frame();
        let tinted = insert(&mut cache, key(64, 1, 0, red), Kind::Color, 8, 8);
        let plain = insert(&mut cache, key(64, 1, 0, None), Kind::Color, 8, 8);
        assert!(tinted.is_some() && plain.is_some() && tinted != plain);
        assert_eq!(cache.find(&key(64, 1, 0, red)), tinted);
        assert_eq!(cache.find(&key(64, 1, 0, None)), plain);
        let apart = Key::Color {
            instance: FaceInstance::new(faces[0].clone(), &[]),
            glyph: 3,
            size: 64,
            phase: 1,
            palette: 0,
            foreground: None,
        };
        assert_eq!(cache.find(&apart), plain);
        for other in [
            key(68, 1, 0, red),
            key(64, 2, 0, red),
            key(64, 1, 1, red),
            key(64, 1, 0, Some([1.0, 0.0, 0.0, 0.5])),
            key(64, 1, 0, Some([0.0; 4])),
            Key::Glyph {
                instance: FaceInstance::new(faces[0].clone(), &[]),
                glyph: 3,
                size: 64,
                phase: 1,
                fit: Mode::None,
                embedded: false,
            },
        ] {
            assert!(cache.find(&other).is_none(), "{other:?}");
        }
    }

    /// A stroke key finds the entry of a stroke of equal commands and
    /// style at the same scale, shared or not; one of another command,
    /// width, dash pattern, cap, or scale does not.
    #[test]
    fn finds_a_stroke_by_its_centre_line_style_and_scale() {
        use crate::outline::Command;
        use crate::stroke::{Cap, StrokeStyle};
        let line = || {
            vec![
                Command::Move([0.0, 0.0]),
                Command::Quad([4.0, 8.0], [8.0, 0.0]),
            ]
        };
        let style = |width: f32, dashes: Vec<f32>| StrokeStyle {
            width,
            dashes,
            ..StrokeStyle::default()
        };
        let key = |stroke: Stroked, scale: f32| Key::Stroke {
            stroke,
            scale: scale.to_bits(),
        };
        let stroke = Stroked::new(line(), style(1.5, vec![2.0, 1.0]));
        let mut cache = GlyphCache::new();
        cache.begin_frame();
        let slot = insert(&mut cache, key(stroke.clone(), 2.0), Kind::Coverage, 9, 9);
        assert!(slot.is_some());
        assert_eq!(cache.find(&key(stroke, 2.0)), slot);
        let equal = Stroked::new(line(), style(1.5, vec![2.0, 1.0]));
        assert_eq!(cache.find(&key(equal.clone(), 2.0)), slot);
        assert!(cache.find(&key(equal, 3.0)).is_none());
        let mut other = line();
        other[1] = Command::Quad([4.0, 8.5], [8.0, 0.0]);
        for stroke in [
            Stroked::new(other, style(1.5, vec![2.0, 1.0])),
            Stroked::new(line(), style(1.25, vec![2.0, 1.0])),
            Stroked::new(line(), style(1.5, vec![2.0, 1.0, 2.0])),
            Stroked::new(
                line(),
                StrokeStyle {
                    cap: Cap::Round,
                    ..style(1.5, vec![2.0, 1.0])
                },
            ),
        ] {
            assert!(cache.find(&key(stroke, 2.0)).is_none());
        }
    }

    /// An SVG picture's key finds the entry of its document, size, and
    /// scale, and not that of another parse of the same document, or
    /// another size or scale.
    #[test]
    fn finds_an_svg_picture_by_its_document_size_and_scale() {
        use crate::svg::Limits;
        let bytes = br#"<svg xmlns="http://www.w3.org/2000/svg" width="8" height="8"/>"#;
        let parse = || {
            Document(Arc::new(
                SvgDocument::parse(bytes, &Limits::DEFAULT).unwrap(),
            ))
        };
        let document = parse();
        let key = |document: &Document, size, scale: f32| Key::Svg {
            document: document.clone(),
            size,
            scale: scale.to_bits(),
        };
        let mut cache = GlyphCache::new();
        cache.begin_frame();
        let slot = insert(
            &mut cache,
            key(&document, [12, 12], 1.5),
            Kind::Color,
            12,
            12,
        );
        assert!(slot.is_some());
        assert_eq!(cache.find(&key(&document, [12, 12], 1.5)), slot);
        for other in [
            key(&parse(), [12, 12], 1.5),
            key(&document, [12, 13], 1.5),
            key(&document, [12, 12], 2.0),
        ] {
            assert!(cache.find(&other).is_none(), "{other:?}");
        }
    }

    /// A caller keeps its own picture, an SVG document's larger than an
    /// entry, beside the pages by its key, and finds the very image in a
    /// later frame, but not under another size.
    #[test]
    fn keeps_a_callers_picture_beside_the_pages_by_its_key() {
        use crate::raster::Raster;
        use crate::svg::Limits;
        let bytes = br#"<svg xmlns="http://www.w3.org/2000/svg" width="300" height="300">
            <rect width="300" height="300" fill="red"/></svg>"#;
        let document = Document(Arc::new(
            SvgDocument::parse(bytes, &Limits::DEFAULT).unwrap(),
        ));
        let key = |side| Key::Svg {
            document: document.clone(),
            size: [side, side],
            scale: 1f32.to_bits(),
        };
        let area = Raster {
            x: 0,
            y: 0,
            width: 300,
            height: 300,
        };
        let (image, color) = document.0.image(&crate::paint::IDENTITY, area).unwrap();
        assert_eq!(
            (image.kind, color),
            (Kind::Coverage, Some([1.0, 0.0, 0.0, 1.0]))
        );
        let mut cache = GlyphCache::new();
        cache.begin_frame();
        assert!(cache.find_image(&key(300)).is_none());
        let kept = cache.insert_image(key(300), image);
        cache.begin_frame();
        assert!(Arc::ptr_eq(&cache.find_image(&key(300)).unwrap(), &kept));
        assert!(cache.find_image(&key(301)).is_none());
        assert_eq!(cache.pages(), 0);
    }

    #[test]
    fn finds_a_path_by_its_points_rule_and_scale() {
        let square = || Path::new(&[vec![[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]]]);
        let key = |path: Path, rule, scale: f32| Key::Path {
            path,
            rule,
            scale: scale.to_bits(),
        };
        let mut cache = GlyphCache::new();
        cache.begin_frame();
        let slot = insert(
            &mut cache,
            key(square(), FillRule::NonZero, 1.5),
            Kind::Coverage,
            6,
            6,
        );
        // Another path with the same points finds the entry; another rule or
        // scale does not.
        assert_eq!(cache.find(&key(square(), FillRule::NonZero, 1.5)), slot);
        assert!(cache.find(&key(square(), FillRule::EvenOdd, 1.5)).is_none());
        assert!(cache.find(&key(square(), FillRule::NonZero, 2.0)).is_none());
        let other = Path::new(&[vec![[0.0, 0.0], [4.0, 0.0], [4.0, 4.5], [0.0, 4.0]]]);
        assert!(cache.find(&key(other, FillRule::NonZero, 1.5)).is_none());
    }

    /// Out-of-range origins and out-of-line keys (`TAG_EXTRA`) round-trip
    /// accurately across compaction and eviction.
    #[test]
    fn preserves_spilled_origins_and_extra_keys() {
        let mut cache = GlyphCache::new();
        cache.begin_frame();
        let big_origin = [i32::MIN, i32::MAX];
        let s1 = cache
            .insert(picture(1), Kind::Color, 8, 8, big_origin, &mut |_, _, _| {
                true
            })
            .unwrap();
        assert_eq!(s1.origin, big_origin);
        let faces = crate::test_fonts::bundled();
        let inst = FaceInstance::new(faces[0].clone(), &[]);
        let high_phase = Key::Glyph {
            instance: inst.clone(),
            glyph: 5,
            size: 64,
            phase: 200,
            fit: Mode::None,
            embedded: false,
        };
        let s2 = insert(&mut cache, high_phase.clone(), Kind::Coverage, 8, 8).unwrap();
        let huge_color = Key::Color {
            instance: inst,
            glyph: 6,
            size: COLOR_INLINE_SIZE_LIMIT,
            phase: 0,
            palette: 1,
            foreground: None,
        };
        let s3 = insert(&mut cache, huge_color.clone(), Kind::Color, 8, 8).unwrap();
        // Force compaction/growth.
        for id in 10..60 {
            insert(&mut cache, picture(id), Kind::Color, 8, 8).unwrap();
        }
        assert_eq!(cache.find(&picture(1)), Some(s1));
        assert_eq!(cache.find(&high_phase), Some(s2));
        assert_eq!(cache.find(&huge_color), Some(s3));
    }

    /// A page whose entries were all replaced onto another page and cleared
    /// from its intrusive list by `compact_or_grow()` remains evictable and
    /// reusable because `oldest()` and `begin_frame()` check `page.top`.
    #[test]
    fn evicts_page_emptied_by_compaction() {
        let mut cache = GlyphCache::new();
        let allow_page = |allowed: usize| move |page: usize, _: Kind, _: u32| page == allowed;
        cache.begin_frame();
        let mut ids = Vec::new();
        for id in 0..LARGE {
            let slot = cache
                .insert(
                    picture(id),
                    Kind::Color,
                    256,
                    256,
                    [0, 0],
                    &mut allow_page(0),
                )
                .unwrap();
            assert_eq!(slot.page, 0);
            ids.push(id);
        }
        assert!(cache.pages[0].top > 0);
        // Replace every entry from page 0 onto page 1 (same key, new page)
        // without triggering Frame 2's automatic clear on a lacked insert.
        cache.begin_frame();
        for &id in &ids {
            let slot = cache
                .insert(
                    picture(id),
                    Kind::Color,
                    256,
                    256,
                    [0, 0],
                    &mut allow_page(1),
                )
                .unwrap();
            assert_eq!(slot.page, 1);
        }
        // Trigger compact_or_grow(), which empties page 0's intrusive list
        // while keeping page 0's `top > 0`.
        cache.compact_or_grow();
        assert_eq!(cache.pages[0].head, NONE);
        assert!(cache.pages[0].top > 0);
        // With only pages 0 and 1 allowed, page 0 must be evicted and reused.
        cache.begin_frame();
        let slot = cache
            .insert(
                picture(2000),
                Kind::Color,
                256,
                256,
                [0, 0],
                &mut |page, _, _| page < 2,
            )
            .unwrap();
        assert_eq!(slot.page, 0);
        assert_eq!(cache.cleared(), &[0]);
    }

    /// Replacing or evicting entries with spilled origins reuses `origins`
    /// slots via `free_origins`, keeping `origins.len()` bounded.
    #[test]
    fn reuses_freed_spilled_origins() {
        let mut cache = GlyphCache::new();
        let big = [40_000, 0];
        cache.begin_frame();
        for i in 0..200 {
            let slot = cache
                .insert(
                    picture(1),
                    Kind::Color,
                    8,
                    8,
                    [big[0] + i, 0],
                    &mut |_, _, _| true,
                )
                .unwrap();
            assert_eq!(slot.origin, [big[0] + i, 0]);
        }
        assert!(
            cache.origins.len() <= 2,
            "origins leaked: {}",
            cache.origins.len()
        );
        // Also verify cross-page replacement and eviction release old slots.
        for i in 0..50 {
            cache.begin_frame();
            let target = (i % 2) as usize;
            cache
                .insert(
                    picture(2),
                    Kind::Color,
                    8,
                    8,
                    [40_000 + i, 0],
                    &mut |page, _, _| page == target,
                )
                .unwrap();
            assert!(
                cache.origins.len() <= 3,
                "origins leaked: {}",
                cache.origins.len()
            );
        }
        // Evict page 0 repeatedly with a fresh spilled key each frame.
        for i in 0..200 {
            cache.begin_frame();
            cache
                .insert(
                    picture(100 + i),
                    Kind::Color,
                    256,
                    256,
                    [40_000 + i as i32, 0],
                    &mut |page, _, _| page == 0,
                )
                .unwrap();
        }
        while cache.stale_head != NONE {
            cache.sweep();
        }
        assert!(
            cache.origins.len() <= LARGE as usize * 2 + 4,
            "origins leaked across eviction: {}",
            cache.origins.len()
        );
        assert!(
            !cache.free_origins.is_empty(),
            "expected freed origin slots after sweep"
        );
    }

    /// A cache beside a plain model of its caller's textures.
    #[derive(Default)]
    struct Modelled {
        cache: GlyphCache,
        frame: u64,
        /// What lies at each corner of an entry, by page, column, and row.
        texels: HashMap<[u16; 3], u64>,
        /// How often each page was cleared.
        clears: [u32; COVERAGE_PAGES + COLOR_PAGES],
        /// How many of the pages that the frame clears it has cleared.
        wiped: usize,
        /// The rows that each page was last given, and the most that one gets.
        rows: [u32; COVERAGE_PAGES + COLOR_PAGES],
        most: u32,
        /// What the frame drew: an entry's picture and slot, or `None` for what
        /// lies in no page.
        drawn: Vec<Option<(u64, Slot)>>,
    }

    impl Modelled {
        fn holds(&self, &(id, slot): &(u64, Slot)) -> bool {
            self.texels.get(&[slot.page, slot.x, slot.y]) == Some(&id)
        }

        /// Clears what the cache says, none of which this frame drew.
        fn wipe(&mut self) {
            for &page in &self.cache.cleared()[self.wiped..] {
                let mut drawn = self.drawn.iter().flatten();
                assert!(drawn.all(|(_, slot)| usize::from(slot.page) != page));
                self.texels.retain(|at, _| usize::from(at[0]) != page);
                self.clears[page] += 1;
            }
            self.wiped = self.cache.cleared().len();
        }

        fn draw(&mut self, id: u64) {
            let kind = [Kind::Coverage, Kind::Color][usize::from(id.is_multiple_of(3))];
            let count = self.cache.pages();
            let pages = (0..count).filter(|&page| self.cache.kind(page) == kind);
            let room = pages.count() < 2;
            let slot = self.cache.find(&picture(id)).or_else(|| {
                let hold = &mut |page: usize, _, rows| {
                    let yes = (page < count || room) && rows <= self.most;
                    if yes {
                        self.rows[page] = rows;
                    }
                    yes
                };
                let slot = (self.cache).insert(picture(id), kind, 256, 256, [0, 0], hold);
                self.wipe();
                let slot = slot?;
                let end = u32::from(slot.y + slot.height) + GUTTER;
                assert!(end <= self.rows[usize::from(slot.page)]);
                let before = self.texels.insert([slot.page, slot.x, slot.y], id);
                assert_eq!(before, None);
                Some(slot)
            });
            self.drawn.push(slot.map(|slot| (id, slot)));
            assert!(
                self.drawn
                    .last()
                    .unwrap()
                    .iter()
                    .all(|drawn| self.holds(drawn))
            );
        }
    }

    /// Frames, marks that nest and overlap, leases, renewals, and drawing in any
    /// order over two caches: `lease` gives one exactly when all drawn since a
    /// mark of the frame has a slot, and `renew` says yes exactly until one of
    /// the lease's pages is cleared. Each slot under it then holds what was drawn
    /// there, and no frame clears a page that it used. In each frame pages may
    /// grow to another number of rows, and slots lie in those they were given.
    #[test]
    fn a_lease_lasts_until_a_page_of_its_slots_is_cleared() {
        let mut state = 7u64;
        let mut below = |n: usize| {
            state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
            (state >> 33) as usize % n
        };
        let mut both = [Modelled::default(), Modelled::default()];
        let mut marks = Vec::new();
        let mut leases = Vec::new();
        let (mut renewed, mut lapsed, mut refused, mut without) = (0, 0, 0, 0);
        for _ in 0..200_000 {
            let k = usize::from(below(8) == 0);
            let one = &mut both[k];
            match below(16) {
                0 => {
                    one.cache.begin_frame();
                    one.frame += 1;
                    one.drawn.clear();
                    one.wiped = 0;
                    one.most = below(PAGE_HEIGHT as usize) as u32;
                    one.wipe();
                }
                1 | 2 => {
                    let mark = (k, one.cache.mark(), one.frame, one.drawn.len());
                    marks.push(mark);
                }
                3 | 4 if !marks.is_empty() => {
                    let (of, mark, frame, from) = marks.swap_remove(below(marks.len()));
                    let drawn = (of == k && frame == one.frame).then(|| &one.drawn[from..]);
                    let drawn: Option<Vec<_>> =
                        drawn.and_then(|drawn| drawn.iter().copied().collect());
                    let lease = one.cache.lease(mark);
                    assert_eq!(lease.is_some(), drawn.is_some());
                    match lease.zip(drawn) {
                        Some((lease, drawn)) => leases.push((k, lease, drawn, one.clears)),
                        None => without += 1,
                    }
                }
                5..=8 if !leases.is_empty() => {
                    let at = below(leases.len());
                    let (of, lease, drawn, clears) = &leases[at];
                    let mut pages = (0..clears.len()).filter(|page| lease.pages >> page & 1 != 0);
                    let holds = *of == k && pages.all(|page| one.clears[page] == clears[page]);
                    assert_eq!(one.cache.renew(*lease), holds);
                    if holds {
                        assert!(drawn.iter().all(|drawn| one.holds(drawn)));
                        one.drawn.extend(drawn.iter().copied().map(Some));
                        renewed += 1;
                    } else if *of == k {
                        leases.swap_remove(at);
                        lapsed += 1;
                    }
                }
                9 if below(8) == 0 => {
                    let image = Image {
                        kind: Kind::Color,
                        width: 1,
                        height: 1,
                        origin: [0, 0],
                        pixels: vec![0; 4],
                    };
                    one.cache.insert_image(picture(1000), image);
                    one.drawn.push(None);
                }
                _ => {
                    one.draw(below(600) as u64);
                    refused += usize::from(one.drawn.last() == Some(&None));
                }
            }
        }
        assert!(renewed > 10_000 && lapsed > 100, "{renewed} {lapsed}");
        assert!(refused > 100 && without > 1000, "{refused} {without}");
    }

    /// Where lines that stay use every page, a letter without room waits a
    /// frame for one.
    #[test]
    fn a_frame_without_room_makes_the_next_clear_a_page() {
        // LARGE entries fill the one page that the device gives.
        let mut cache = GlyphCache::new();
        let draw = |cache: &mut GlyphCache, id: u64| {
            let mut one = |index, _, _| index == 0;
            cache
                .find(&picture(id))
                .or_else(|| cache.insert(picture(id), Kind::Color, 256, 256, [0, 0], &mut one))
        };
        cache.begin_frame();
        assert!((0..LARGE).all(|id| draw(&mut cache, id).is_some()));
        let mark = cache.mark();
        draw(&mut cache, 7).unwrap();
        let line = cache.lease(mark).unwrap();
        cache.begin_frame();
        assert!(cache.renew(line) && draw(&mut cache, 50).is_none());
        // Each frame names the page until one draws into it.
        for _ in 0..2 {
            cache.begin_frame();
            assert_eq!(cache.cleared(), [0]);
        }
        assert!(!cache.renew(line));
        assert!(draw(&mut cache, 7).is_some() && draw(&mut cache, 50).is_some());
        cache.begin_frame();
        assert!(cache.cleared().is_empty());
    }

    /// 46 letters that stay where 45 have room are drawn anew nine times in
    /// 1.000 frames. A list that scrolls after them, below a letter that stays,
    /// has room again in the frame after each one without. One of 60 letters
    /// clears the page in every second frame.
    #[test]
    fn a_page_is_cleared_ever_more_rarely_where_that_makes_no_room() {
        let mut cache = GlyphCache::new();
        // Each frame draws its letters, how many of them into new slots and how
        // many without one.
        let mut frame = |ids: &mut dyn Iterator<Item = u64>| {
            cache.begin_frame();
            let (mut new, mut without) = (0, 0);
            for id in ids {
                if cache.find(&picture(id)).is_none() {
                    let one = &mut |index, _, _| index == 0;
                    match cache.insert(picture(id), Kind::Color, 256, 256, [0, 0], one) {
                        Some(_) => new += 1,
                        None => without += 1,
                    }
                }
            }
            (new, without)
        };
        let drawn = (0..1000).map(|_| frame(&mut (0..LARGE + 1)));
        assert_eq!(drawn.map(|(new, _)| new).sum::<u32>(), LARGE as u32 * 10);
        let list = (100..1100).map(|first| frame(&mut (0..1).chain(first..first + 12)));
        let without: Vec<u32> = list.map(|(_, without)| without).collect();
        assert!(without.iter().sum::<u32>() > 10);
        assert!(without.windows(2).all(|pair| pair[0] == 0 || pair[1] == 0));
        let long = (2000..2100).map(|first| frame(&mut (first..first + 60)));
        assert!(long.map(|(new, _)| new).sum::<u32>() <= LARGE as u32 * 51);
    }

    /// Rows are asked for in the pages there are, in a new one, and in the one
    /// used least recently, which is cleared only if it gets them. A page
    /// without entries isn't cleared again.
    #[test]
    fn clears_no_page_that_gets_too_few_rows() {
        let mut cache = GlyphCache::new();
        let mut asked = Vec::new();
        let mut draw = |cache: &mut GlyphCache, id, height| {
            cache.begin_frame();
            let hold = &mut |page, _, rows| {
                asked.push((page, rows));
                page == 0 && rows <= 100
            };
            let slot = cache.insert(picture(id), Kind::Color, 8, height, [0, 0], hold);
            (slot.is_some(), cache.cleared().to_vec())
        };
        assert_eq!(draw(&mut cache, 1, 58), (true, vec![0]));
        assert_eq!(draw(&mut cache, 2, 118), (false, vec![]));
        assert!(cache.find(&picture(1)).is_some());
        for _ in 0..3 {
            assert_eq!(draw(&mut cache, 2, 118), (false, vec![0]));
        }
        assert_eq!(draw(&mut cache, 3, 98), (true, vec![0]));
        let new = [(0, 120), (1, 120)];
        let mut all = vec![(0, 60), (0, 180), (1, 120), (0, 120)];
        all.extend([new, new, new].concat());
        all.push((0, 100));
        assert_eq!(asked, all);
    }

    /// A frame that lacks room for a letter asks for a page of the letter's
    /// kind, though it adds one of the other.
    #[test]
    fn a_page_of_one_kind_makes_no_room_for_the_other() {
        let mut cache = GlyphCache::new();
        let letter = |cache: &mut GlyphCache, id: u64| {
            let mut one = |index, _, _| index == 0;
            cache.insert(picture(id), Kind::Coverage, 256, 256, [0, 0], &mut one)
        };
        cache.begin_frame();
        assert!((0..LARGE).all(|id| letter(&mut cache, id).is_some()));
        cache.begin_frame();
        cache.find(&picture(0)).unwrap();
        insert(&mut cache, picture(100), Kind::Color, 16, 16).unwrap();
        assert!(letter(&mut cache, LARGE).is_none());
        cache.begin_frame();
        assert_eq!(cache.cleared(), [0]);
        assert!(letter(&mut cache, LARGE).is_some());
    }

    /// Text that scrolls above a bar that stays, whose two letters lie in two
    /// of the four pages, gets those pages too, though the bar is always asked
    /// for last: the pages are cleared in turn, few times.
    #[test]
    fn frames_without_room_clear_the_pages_in_turn() {
        let mut cache = GlyphCache::new();
        let draw = |cache: &mut GlyphCache, id| {
            insert(cache, picture(id), Kind::Color, 256, 256).is_some()
        };
        cache.begin_frame();
        assert!((0..4 * LARGE).all(|id| draw(&mut cache, id)));
        let mut clears = 0;
        for frame in 0..1000 {
            cache.begin_frame();
            clears += cache.cleared().len();
            let mut new: Vec<u64> = (1000 + frame..1128 + frame).collect();
            new.retain(|&id| cache.find(&picture(id)).is_none());
            cache.mark();
            new.extend(
                [2 * LARGE, 3 * LARGE]
                    .iter()
                    .filter(|&&id| cache.find(&picture(id)).is_none()),
            );
            for id in new {
                draw(&mut cache, id);
            }
        }
        assert!(clears < 30, "{clears}");
    }

    /// Nothing leases what lies in no page, what a frame before drew, or the
    /// entries of another cache.
    #[test]
    fn a_lease_takes_entries_of_its_frame_and_cache() {
        let mut cache = GlyphCache::new();
        cache.begin_frame();
        let early = cache.mark();
        insert(&mut cache, picture(1), Kind::Color, 8, 8).unwrap();
        let empty = cache.mark();
        let lease = cache.lease(early).unwrap();
        assert!(cache.renew(cache.lease(empty).unwrap()));
        assert!(cache.renew(lease));
        // An image kept beside the pages, new and found again; a mark after it
        // is of what follows.
        let image = Image {
            kind: Kind::Color,
            width: 300,
            height: 1,
            origin: [0, 0],
            pixels: vec![0; 1200],
        };
        let mark = cache.mark();
        cache.insert_image(picture(2), image);
        assert!(cache.lease(mark).is_none());
        let mark = cache.mark();
        cache.find_image(&picture(3));
        assert!(cache.lease(mark).is_some());
        cache.find_image(&picture(2)).unwrap();
        assert!(cache.lease(mark).is_none());
        let mark = cache.mark();
        cache.find(&picture(1)).unwrap();
        assert!(cache.lease(mark).is_some());
        // A frame later a window's lease covers the lines renewed in it.
        cache.begin_frame();
        assert!(cache.lease(mark).is_none());
        let window = cache.mark();
        assert!(cache.renew(lease));
        let window = cache.lease(window).unwrap();
        assert_eq!(window.pages, 1);
        // The cache that takes this one's place has the same pages and more
        // frames behind it, and none of the pixels.
        let mut other = GlyphCache::new();
        for _ in 0..3 {
            other.begin_frame();
        }
        insert(&mut other, picture(1), Kind::Color, 8, 8).unwrap();
        assert!(!other.renew(window));
        assert!(other.lease(mark).is_none());
        assert!(cache.renew(window));
    }
}
