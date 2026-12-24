//! The atlas's keys, packing, and eviction (`docs/design.md`,
//! Atlas); the caller owns the GPU pages, whose indices are this
//! cache's, and the passes that fill them.
//!
//! An entry is found by its key, which holds what drew it, so a hash
//! collision is a miss: a path's points, a stroke's centre line and style,
//! a glyph's face instance, glyph, size, and subpixel phase, a colour
//! glyph's palette and the text colour its picture reads, an SVG
//! document's identity, size, and scale, or a picture's image. A key is
//! hashed with the cache's random seed and found in a table that compares a
//! bounded number of keys per lookup (`crate::lookup`), so keys that collide
//! cost misses, their own and those of keys of nearby homes, never longer
//! lookups. Each page packs entries in shelves per height class, multiples
//! of 4 px, left to right, with an empty pixel around each, so bilinear
//! sampling under a rotation never reads a neighbor.
//! A page of a kind is added only when no page of that kind has room, up
//! to the kind's budget and the caller's memory ([`Hold`]); past it, the
//! least recently used page that the frame being built has not used is
//! cleared whole. Its entries are found no longer from then on, and each
//! later insertion removes two of them from the table, so clearing a page
//! costs no frame a pass over them.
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

use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use super::face::FaceInstance;
use super::fit::Mode;
use super::lookup::{Seed, Table};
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

/// Shelf heights are multiples of this, in pixels.
const CLASS: u32 = 4;

/// The empty pixels around each entry, on every side.
const GUTTER: u32 = 1;

/// The height classes: an entry with its gutter is at most 258 px.
const CLASSES: usize = ((MAX_ENTRY + 2 * GUTTER).div_ceil(CLASS)) as usize;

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

/// The identity a lookup of a key whose fields fit no word takes, and the
/// one an entry of such a key holds, which differ, so the lookup compares
/// the key whole: their first word is no other key's.
const COMPARED: [u64; 2] = [u64::MAX, 0];
const COMPARED_ENTRY: [u64; 2] = [u64::MAX, 1];

impl Key {
    /// The key's hash under `seed`, and its identity: its fields and
    /// variant packed in a word, and its path's, stroke's, or face
    /// instance's address, or its picture's ID; or for a colour glyph or an
    /// SVG picture, whose fields fit no word, [`COMPARED`], which no entry
    /// holds. Keys of one identity other than that are equal while both
    /// live; equal keys that do not share their path, stroke, or instance
    /// differ in it. The hash folds the fields' word with the path's,
    /// stroke's, or instance's own hash or the picture's ID, so keys of two
    /// variants may share it, which costs a comparison. O(1).
    #[inline(always)]
    fn lookup(&self, seed: &Seed) -> (u64, [u64; 2]) {
        let (own, fields, shared) = match self {
            Key::Path { path, rule, scale } => (
                path.hash(),
                u64::from(*scale) | (*rule as u64) << 32,
                path.address() as u64,
            ),
            Key::Stroke { stroke, scale } => (
                stroke.hash(),
                3 << 62 | u64::from(*scale),
                stroke.address() as u64,
            ),
            Key::Glyph {
                instance,
                glyph,
                size,
                phase,
                fit,
                embedded,
            } => (
                instance.hash(),
                1 << 62
                    | u64::from(*embedded) << 61
                    | u64::from(fit.number()) << 55
                    | u64::from(*phase) << 48
                    | u64::from(*size) << 16
                    | u64::from(*glyph),
                instance.address() as u64,
            ),
            Key::Picture(id) => (*id, 2 << 62, *id),
            Key::Color { .. } | Key::Svg { .. } => return (self.compared_hash(seed), COMPARED),
        };
        let mut mix = seed.mix();
        mix.pair(own, fields);
        (mix.finish(), [fields, shared])
    }

    /// The hash under `seed` of a key compared whole: its fields and its
    /// face instance's own hash or its document's address. O(1).
    #[inline(never)]
    fn compared_hash(&self, seed: &Seed) -> u64 {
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
            Key::Svg {
                document,
                size,
                scale,
            } => mix.pair(
                document.address() as u64 ^ u64::from(*scale) << 32,
                u64::from(size[0]) | u64::from(size[1]) << 32,
            ),
            _ => unreachable!("a key with an identity"),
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

/// What an entry holds of its key beside its identity.
enum Shared {
    /// What the key shares, so that no other's address is the same.
    Path(Path),
    Stroke(Stroked),
    Instance(FaceInstance),
    /// Nothing: a picture's identity is its whole key.
    Picture,
    /// A key that is compared whole.
    Key(Box<Key>),
}

impl From<Key> for Shared {
    fn from(key: Key) -> Shared {
        match key {
            Key::Path { path, .. } => Shared::Path(path),
            Key::Stroke { stroke, .. } => Shared::Stroke(stroke),
            Key::Glyph { instance, .. } => Shared::Instance(instance),
            Key::Picture(_) => Shared::Picture,
            Key::Color { .. } | Key::Svg { .. } => Shared::Key(Box::new(key)),
        }
    }
}

/// An entry of the lookup table: its key's identity ([`Key::lookup`]) and
/// what else it holds of it, its slot, and the page's [`Page::fills`] when it
/// was placed there: once they differ, the page was cleared of it and it is
/// no longer found. It is small, 56 bytes, because the table has two to four
/// buckets for each entry.
struct Entry {
    identity: [u64; 2],
    shared: Shared,
    slot: Slot,
    fill: u32,
}

impl Entry {
    /// Whether it is `key`'s, whose identity begins with `fields`: equal,
    /// though it may share nothing with the key inserted. O(k) for comparing
    /// a path's or a stroke's points or commands, a face instance's
    /// coordinates, or a key that is compared whole, unless both share them.
    fn is_of(&self, key: &Key, fields: u64) -> bool {
        self.identity[0] == fields
            && match (&self.shared, key) {
                (Shared::Path(held), Key::Path { path, .. }) => held == path,
                (Shared::Stroke(held), Key::Stroke { stroke, .. }) => held == stroke,
                (Shared::Instance(held), Key::Glyph { instance, .. }) => held == instance,
                (Shared::Picture, Key::Picture(id)) => self.identity[1] == *id,
                (Shared::Key(held), key) => **held == *key,
                _ => false,
            }
    }

    /// Its slot, its page among `pages` marked used `now`; `None` once the
    /// page was cleared of it. O(1).
    #[inline(always)]
    fn used(&self, pages: &mut [Page], now: u64) -> Option<Slot> {
        let page = &mut pages[usize::from(self.slot.page)];
        if page.fills != self.fill {
            return None;
        }
        page.used = now;
        Some(self.slot)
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
    /// When one of its entries was last used, by [`GlyphCache`]'s count.
    used: u64,
    /// When it was added or last cleared, by the same count, which differs
    /// each time, as a page used in a frame is not cleared in it.
    cleared: u64,
    /// How many times it was cleared, each time of entries: it wraps no sooner
    /// than all of them have left the table ([`GlyphCache::sweep`]).
    fills: u32,
    /// The hash of each entry placed since it was last cleared.
    hashes: Vec<u64>,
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
            used: now,
            cleared: now,
            fills: 0,
            hashes: Vec::new(),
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
#[derive(Debug, Default)]
pub struct GlyphCache {
    id: Id,
    pages: Vec<Page>,
    /// The entries, by their keys' hashes under `seed`, at most one of
    /// equal keys, with those of cleared pages that `stale` still names.
    entries: Table<Entry>,
    /// The hashes of the entries of each cleared page, no list empty, until
    /// [`GlyphCache::sweep`] takes them.
    stale: Vec<Vec<u64>>,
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
        self.cleared.retain(|&page| pages[page].hashes.is_empty());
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
                    && let Some(index) = self.oldest(kind, |page| page.cleared)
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
        let pages = self.pages.iter().enumerate();
        let used = pages.filter(|(_, page)| page.used >= mark.at);
        whole.then(|| Lease {
            cache: self.id,
            pages: used.map(|(index, _)| 1 << index).sum(),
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
            let page = &mut self.pages[pages.trailing_zeros() as usize];
            if page.cleared > lease.at {
                return false;
            }
            page.used = self.now;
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
        let (hash, identity) = key.lookup(&self.seed);
        match self.entries.find(hash, |entry| entry.identity == identity) {
            Some(entry) => entry.used(&mut self.pages, self.now),
            None => self.find_equal(hash, key, identity[0]),
        }
    }

    /// [`GlyphCache::find`] of a key of `hash` that no entry holds with its
    /// path, stroke, or face instance shared, or that is compared whole: an
    /// equal one, or a miss. O(k) for comparing the key with each of the
    /// boundedly many entries of its hash.
    #[cold]
    #[inline(never)]
    fn find_equal(&mut self, hash: u64, key: &Key, fields: u64) -> Option<Slot> {
        let entry = self.entries.find(hash, |entry| entry.is_of(key, fields))?;
        entry.used(&mut self.pages, self.now)
    }

    /// The image kept beside the pages for `key`, marked used by this
    /// frame, so that the budget drops no image this frame uses; a key
    /// whose home in the lookup table is crowded may still make the table
    /// forget one (`crate::lookup`). O(k + log n) for comparing the key
    /// with each of the boundedly many images of its hash, and n images
    /// kept.
    pub fn find_image(&mut self, key: &Key) -> Option<Arc<Image>> {
        let (hash, _) = key.lookup(&self.seed);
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
        let (hash, _) = key.lookup(&self.seed);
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
    /// the table and of the page's list of hashes alone: clearing a page
    /// adds nothing.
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
                .or_else(|| place(self.oldest(kind, |page| page.used)?))?;
            self.start(placed.0, page);
            Some(placed)
        });
        let Some((page, [x, y])) = placed else {
            self.outside = now;
            self.without[kind as usize] += 1;
            return None;
        };
        // A page's sides, and the pages, are far fewer than 2¹⁶.
        let slot = Slot {
            page: page as u16,
            x,
            y,
            width: width as u16,
            height: height as u16,
            origin,
        };
        self.sweep();
        let (hash, identity) = key.lookup(&self.seed);
        let page = &mut self.pages[page];
        page.used = now;
        page.hashes.push(hash);
        let held = self
            .entries
            .find_mut(hash, |held| held.is_of(&key, identity[0]));
        let entry = Entry {
            identity: if identity == COMPARED {
                COMPARED_ENTRY
            } else {
                identity
            },
            shared: key.into(),
            slot,
            fill: page.fills,
        };
        match held {
            Some(held) => *held = entry,
            None => {
                self.entries.insert(hash, entry);
            }
        }
        Some(slot)
    }

    /// The page of `kind` whose `last` is the earliest among those that have
    /// entries, none used by the frame. O(p) for the p pages.
    fn oldest(&self, kind: Kind, last: fn(&Page) -> u64) -> Option<usize> {
        let pages = self.pages.iter().enumerate().filter(|(_, page)| {
            page.kind == kind && page.used < self.frame && !page.hashes.is_empty()
        });
        let (index, _) = pages.min_by_key(|(_, page)| last(page))?;
        Some(index)
    }

    /// Puts `page`, which the frame clears, after the last, or in place of page
    /// `index`. The entries of that one stay in the table, not found, until
    /// [`GlyphCache::sweep`] removes them. O(1), amortised.
    fn start(&mut self, index: usize, mut page: Page) {
        if let Some(old) = self.pages.get_mut(index) {
            page.fills = old.fills.wrapping_add(1);
            self.stale.push(std::mem::replace(old, page).hashes);
        } else {
            self.pages.push(page);
        }
        self.cleared.push(index);
    }

    /// Takes two hashes of cleared pages' entries, if any are left, and
    /// removes their entries from the table. Each insertion runs it and
    /// adds one hash, so there is one fewer after it while a cleared page's
    /// are left. So neither they nor the table's entries, each of which has
    /// its hash, ever pass the most entries placed in the pages at once, and
    /// of n hashes held when a page is cleared, none of that page's is left n
    /// insertions later, nor any of its keys. O(1).
    fn sweep(&mut self) {
        for _ in 0..2 {
            let Some(hashes) = self.stale.last_mut() else {
                return;
            };
            if let Some(hash) = hashes.pop() {
                // Of the entries of one hash any may go that its page was
                // cleared of, as `stale` holds the hash of each. None is left
                // where the table dropped the entry or its key was inserted
                // again.
                let pages = &self.pages;
                self.entries.remove(hash, |entry| {
                    entry.fill != pages[usize::from(entry.slot.page)].fills
                });
            }
            if hashes.is_empty() {
                self.stale.pop();
            }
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
        use crate::lookup::PROBES;
        let mut cache = GlyphCache::new();
        // A picture key's hash multiplies by the seed's second word xored
        // with the picture variant's tag; with that word the tag, every
        // picture's hash is 0.
        cache.seed = Seed::fixed([7, 2 << 62]);
        assert_eq!(picture(1).lookup(&cache.seed).0, 0);
        assert_eq!(picture(2).lookup(&cache.seed).0, 0);
        cache.begin_frame();
        let mut slots = Vec::new();
        for id in 0..200 {
            let key = picture(id);
            let slot = insert(&mut cache, key.clone(), Kind::Color, 16, 16).unwrap();
            assert_eq!(cache.find(&key), Some(slot));
            slots.push((key, slot));
        }
        assert_eq!(cache.pages(), 1);
        assert!(cache.entries.len() <= PROBES);
        let mut found = 0;
        for (key, slot) in &slots {
            if let Some(at) = cache.find(key) {
                assert_eq!(at, *slot);
                found += 1;
            }
        }
        assert_eq!(found, cache.entries.len());
        // A key dropped from page 0 and inserted again into another page
        // keeps its new entry when page 0 is cleared.
        let (dropped, _) = slots[100].clone();
        assert!(cache.find(&dropped).is_none());
        let again = insert(&mut cache, dropped.clone(), Kind::Coverage, 16, 16).unwrap();
        assert_eq!(again.page, 1);
        cache.begin_frame();
        assert_eq!(cache.oldest(Kind::Color, |page| page.used), Some(0));
        cache.start(0, Page::new(Kind::Color, cache.now));
        while !cache.stale.is_empty() {
            cache.sweep();
        }
        assert_eq!(cache.find(&dropped), Some(again));
        assert_eq!(cache.entries.len(), 1);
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
            assert_eq!(held.lookup(&cache.seed).0, other.lookup(&cache.seed).0);
            cache.begin_frame();
            assert!(insert(&mut cache, held.clone(), Kind::Coverage, 8, 8).is_some());
            assert!(cache.find(other).is_none(), "{other:?}");
        };
        // Each is made anew, so that none is found by a shared address.
        let faces = crate::test_fonts::bundled();
        let instance = |face: usize| FaceInstance::new(faces[face].clone(), &[]);
        let path = |x| Path::new(&[vec![[0.0, 0.0], [x, 0.0], [x, 4.0]]], false);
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
        for (own, [held, fields, shared]) in [
            (
                instance(0).hash(),
                [glyph(0, 64), glyph(0, 68), glyph(1, 64)],
            ),
            (
                path(4.0).hash(),
                [filled(4.0, 1), filled(4.0, 2), filled(5.0, 1)],
            ),
            (
                stroke(4.0).hash(),
                [stroked(4.0, 1), stroked(4.0, 2), stroked(5.0, 1)],
            ),
        ] {
            misses([own, 0], &held, &fields);
            let (_, [same, _]) = held.lookup(&Seed::fixed([0, 0]));
            misses([0, same], &held, &shared);
        }
        // A colour glyph's ends with its phase and glyph.
        let color = |size| Key::Color {
            instance: instance(0),
            glyph: 3,
            size,
            phase: 0,
            palette: 0,
            foreground: None,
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
        let full = cache.entries.len();
        assert!(full > 4000);
        cache.begin_frame();
        let again = insert(&mut cache, 7, 30).unwrap();
        assert_eq!((cache.cleared(), again.x, again.y), (&[0][..], 1, 1));
        assert!(cache.entries.len() + 2 >= full);
        for id in 0..4096 {
            let slot = cache.find(&picture(id));
            assert_eq!(slot, (id == 7).then_some(again), "{id}");
        }
        for id in 5000..5000 + 4095 {
            insert(&mut cache, id, 30).unwrap();
            assert!(cache.entries.len() <= 4096);
        }
        assert!(cache.stale.is_empty());
        assert_eq!(cache.find(&picture(7)), Some(again));
        // Cleared after every LARGE entries of 256 px, the page still leaves none of
        // its small ones in the end.
        for id in 10_000..20_000 {
            cache.begin_frame();
            insert(&mut cache, id, 256).unwrap();
            let most = if id < 14_096 { 4096 } else { LARGE as usize };
            assert!(cache.entries.len() <= most, "{id}");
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
                    assert!(cache.pages.iter().all(|page| page.used >= cache.frame));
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
        let square = || {
            Path::new(
                &[vec![[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]]],
                false,
            )
        };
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
        let other = Path::new(
            &[vec![[0.0, 0.0], [4.0, 0.0], [4.0, 4.5], [0.0, 4.0]]],
            false,
        );
        assert!(cache.find(&key(other, FillRule::NonZero, 1.5)).is_none());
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
