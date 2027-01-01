//! A text laid out, as its caller has it: lines from the top, the runs of glyphs on them,
//! clicks and carets. It keeps the text, its marks and where its lines begin, and has a line's
//! glyphs put together when they are asked for.

use std::fmt;
use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use super::draw::{Drawn, Part, WideTable, WideYOff, y_off_of};
use super::faces::{Faces, StyleFaces, Styled};
use super::itemize::Presentation;
use super::marks::{Flow, Kind, Lay, Mark, Prose, held, units};
use super::row::{
    Cell, HitRow, Row, ascii_gdef_carets, ligature_ends_from_carets, ligature_equal_end,
};
use super::rules::{Node, own_script, way};
use super::shaped::{
    Frame, Kind as Class, Orientation, ScriptMetrics, about, is_break, is_space, length, on_grid,
    pixels,
};
use super::tabs::TabStops;
use super::units::{
    ANY, MID, State, UNIT_ASCII, UNIT_NEGATIVE_ADVANCE, UNIT_SINGLE_GRAPHEME, UNIT_SINGLE_SCRIPT,
    Units, unit_end,
};
use super::walk::{ATOM_UNSAFE, Break, Machine, Road, SoaAtoms, Then, UNIT, Unmarked};
use super::{
    Affinity, Align, Caret, CaretRect, Cursor, InlineBox, ParagraphStyle, Style, StyleSpan,
    WritingMode,
};
use crate::face::FaceInstance;
use crate::lookup::{Seed, Table, same_bytes};
use crate::shape::{
    Direction, Feature, ShapeCache, ShapedGlyph, Tail, is_default_ignorable, joins,
};
use crate::tables::base::Baselines;
use crate::unicode::props::{Place, Script};
use crate::unicode::segment::{self, GRAPHEMES};

/// A glyph placed in the layout.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Glyph {
    pub id: u16,
    /// Its origin in pixels from the layout's top left, y downward.
    pub x: f32,
    pub y: f32,
    /// Its advance in pixels, without letter spacing and justification.
    pub advance: f32,
    /// The byte offset in the text of the first character it draws.
    pub cluster: usize,
}

/// Compact per-paragraph metadata for the lazily built Structure-of-Arrays [`RebreakCache`].
struct ParaAtoms {
    start: u32,
    end: u32,
    /// `None` when this paragraph cannot use the fast atom table (mixed lays, spacing, overflow).
    atoms: Option<Range<usize>>,
    /// Starting index into [`RebreakCache::kern`] when this paragraph has any non-zero kerning.
    kern_start: Option<usize>,
    start_state: Node,
    scale: i64,
    indent: i64,
    line_height: f64,
    then: Then,
    plain_hang: bool,
    monotone: bool,
    has_hang: bool,
    total_content_fu: i32,
}

/// Structure-of-Arrays prefix-sum atom table shared across all paragraphs of a layout, built
/// lazily on the first [`ParagraphLayout::rebreak`] at a new width.
struct RebreakCache {
    end: Vec<u32>,
    px: Vec<i32>,
    hang: Vec<u16>,
    /// Packed inter-atom kerning adjustments only for paragraphs with `kern_start.is_some()`.
    kern: Vec<i16>,
    node: Vec<Node>,
    paras: Vec<ParaAtoms>,
}

struct HitEntry {
    nr: usize,
    row: HitRow,
    edge: f64,
    baseline: f32,
    ascent: f32,
    descent: f32,
}

/// Direct-mapped per-layout hit/caret cache (up to 128 lines), allocated lazily on first query.
struct HitCache {
    slots: Box<[Option<HitEntry>]>,
}

impl HitCache {
    fn new(line_count: usize) -> HitCache {
        let cap = line_count.max(1).next_power_of_two().min(128);
        HitCache {
            slots: (0..cap).map(|_| None).collect(),
        }
    }

    #[inline(always)]
    fn slot(&self, nr: usize) -> usize {
        nr & (self.slots.len() - 1)
    }
}

/// Maximum text byte length eligible for [`LayoutCache`].
pub(super) const MAX_CACHED_TEXT: usize = 64 * 1024;

/// Maximum line count eligible for [`LayoutCache`].
pub(super) const MAX_CACHED_LINES: usize = 1024;

/// Maximum per-layout heap budget for lazily populated [`LineBodies`].
const MAX_LINE_BODIES_BUDGET: usize = 512 << 10;

/// Sentinel marking the end of [`LayoutCache`]'s intrusive free list.
const NO_FREE: u32 = u32::MAX;

/// Canonicalises `-0.0` to `+0.0` bits for non-`NaN` floats so hashing and equality match `f32::eq`.
#[inline(always)]
fn canon_bits(v: f32) -> u32 {
    if v == 0.0 {
        0.0_f32.to_bits()
    } else {
        v.to_bits()
    }
}

/// Normalised paragraph-level style matching [`ParagraphLayout::new`]'s exact clamping and `NaN` rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct NormParagraphStyle {
    writing_mode: WritingMode,
    direction: Option<Direction>,
    max_width: u32,
    max_lines: Option<usize>,
    align: Align,
    line_height: Option<u32>,
    indent: u32,
}

impl NormParagraphStyle {
    /// Normalises `style` identically to [`ParagraphLayout::new`]. O(1).
    fn from_style(style: &ParagraphStyle) -> NormParagraphStyle {
        let max_width = if style.max_width.is_nan() {
            f32::INFINITY
        } else {
            style.max_width.max(0.0)
        };
        let line_height = style.line_height.map(|h| canon_bits(length(h).max(0.0)));
        let indent = canon_bits(length(style.indent));
        NormParagraphStyle {
            writing_mode: style.writing_mode,
            direction: style.direction,
            max_width: canon_bits(max_width),
            max_lines: style.max_lines.map(NonZeroUsize::get),
            align: style.align,
            line_height,
            indent,
        }
    }
}

/// Returns `true` if any float in `spans` is `NaN` so caching is skipped cleanly.
/// O(spans + families + variations).
fn spans_have_nan(spans: &[StyleSpan]) -> bool {
    spans.iter().any(|span| {
        let s = &span.style;
        let faces_nan = match &s.faces {
            Faces::Chain(_) => false,
            #[cfg(target_os = "linux")]
            Faces::Families(fam) => {
                fam.query.weight.is_nan()
                    || fam.query.width.is_nan()
                    || fam.query.size.is_some_and(f32::is_nan)
                    || matches!(fam.query.slope, crate::discovery::Slope::Oblique(a) if a.is_nan())
                    || fam.variations.iter().any(|&(_, v)| v.is_nan())
            }
        };
        faces_nan
            || s.size.is_nan()
            || s.letter_spacing.is_nan()
            || s.color.iter().any(|c| c.is_nan())
            || s.inline_box
                .is_some_and(|b| b.width.is_nan() || b.ascent.is_nan() || b.descent.is_nan())
    })
}

#[cfg(target_os = "linux")]
fn same_slope(a: crate::discovery::Slope, b: crate::discovery::Slope) -> bool {
    use crate::discovery::Slope;
    match (a, b) {
        (Slope::Normal, Slope::Normal) | (Slope::Italic, Slope::Italic) => true,
        (Slope::Oblique(a), Slope::Oblique(b)) => canon_bits(a) == canon_bits(b),
        _ => false,
    }
}

/// Exact face comparison using monotonic `FontCollection::id()` instead of `Arc::ptr_eq`.
/// O(faces + families + variations).
fn same_faces_exact(a: &Faces, b: &Faces) -> bool {
    match (a, b) {
        (Faces::Chain(a), Faces::Chain(b)) => a == b,
        #[cfg(target_os = "linux")]
        (Faces::Families(a), Faces::Families(b)) => {
            a.collection.id() == b.collection.id()
                && a.query.families == b.query.families
                && canon_bits(a.query.weight) == canon_bits(b.query.weight)
                && canon_bits(a.query.width) == canon_bits(b.query.width)
                && same_slope(a.query.slope, b.query.slope)
                && a.query.size.map(canon_bits) == b.query.size.map(canon_bits)
                && a.variations.len() == b.variations.len()
                && a.variations
                    .iter()
                    .zip(&b.variations)
                    .all(|((ta, va), (tb, vb))| ta == tb && canon_bits(*va) == canon_bits(*vb))
        }
        #[cfg(target_os = "linux")]
        _ => false,
    }
}

/// Exact field-by-field [`Style`] comparison for non-`NaN` styles (unlike `Style::shapes_like`).
/// O(faces + families + variations + features + language).
fn same_style_exact(a: &Style, b: &Style) -> bool {
    same_faces_exact(&a.faces, &b.faces)
        && canon_bits(a.size) == canon_bits(b.size)
        && canon_bits(a.letter_spacing) == canon_bits(b.letter_spacing)
        && a.features == b.features
        && same_bytes(a.language.as_bytes(), b.language.as_bytes())
        && [0, 1, 2, 3]
            .iter()
            .all(|&i| canon_bits(a.color[i]) == canon_bits(b.color[i]))
        && a.decoration == b.decoration
        && match (a.inline_box, b.inline_box) {
            (None, None) => true,
            (Some(a), Some(b)) => {
                canon_bits(a.width) == canon_bits(b.width)
                    && canon_bits(a.ascent) == canon_bits(b.ascent)
                    && canon_bits(a.descent) == canon_bits(b.descent)
            }
            _ => false,
        }
}

/// Whether `prose.spans` corresponds 1-to-1 to the validated input `spans`.
/// O(spans × style size).
fn prose_matches_input(prose: &Prose, spans: &[StyleSpan]) -> bool {
    prose.spans.len() == spans.len()
        && prose
            .spans
            .iter()
            .zip(spans)
            .all(|((end, styled, _), input)| {
                *end == input.range.end && same_style_exact(&styled.style, &input.style)
            })
}

/// Hashes every field a cached [`ParagraphLayout`] depends on.
/// O(text bytes + spans + faces + families + variations + features + language).
fn hash_layout(seed: &Seed, text: &str, spans: &[StyleSpan], style: &NormParagraphStyle) -> u64 {
    let pair = |high: u32, low: u32| u64::from(high) << 32 | u64::from(low);
    let mut mix = seed.mix();
    let mode_dir_align = (style.writing_mode as u32)
        | (style.direction.map_or(4, |d| d as u32) << 4)
        | ((style.align as u32) << 8);
    mix.pair(
        pair(mode_dir_align, style.max_width),
        pair(style.line_height.unwrap_or(u32::MAX), style.indent),
    );
    mix.pair(
        style.max_lines.unwrap_or(usize::MAX) as u64,
        pair(text.len() as u32, spans.len() as u32),
    );
    mix.bytes(text.as_bytes());
    for span in spans {
        let s = &span.style;
        mix.pair(
            pair(span.range.start as u32, span.range.end as u32),
            pair(canon_bits(s.size), canon_bits(s.letter_spacing)),
        );
        match &s.faces {
            Faces::Chain(chain) => {
                mix.pair(0, chain.len() as u64);
                for face in chain {
                    mix.pair(face.hash(), 0);
                }
            }
            #[cfg(target_os = "linux")]
            Faces::Families(fam) => {
                let slope_tag = match fam.query.slope {
                    crate::discovery::Slope::Normal => (0_u32, 0_u32),
                    crate::discovery::Slope::Italic => (1_u32, 0_u32),
                    crate::discovery::Slope::Oblique(a) => (2_u32, canon_bits(a)),
                };
                mix.pair(1, fam.collection.id());
                mix.pair(
                    pair(canon_bits(fam.query.weight), canon_bits(fam.query.width)),
                    pair(slope_tag.0, slope_tag.1),
                );
                mix.pair(
                    u64::from(fam.query.size.map_or(u32::MAX, canon_bits)),
                    pair(fam.query.families.len() as u32, fam.variations.len() as u32),
                );
                for family in &fam.query.families {
                    mix.bytes(family.as_bytes());
                }
                for &(tag, val) in &fam.variations {
                    mix.pair(
                        u64::from(u32::from_be_bytes(tag.0)),
                        u64::from(canon_bits(val)),
                    );
                }
            }
        }
        mix.pair(
            s.features.len() as u64,
            u64::from(s.decoration.underline)
                | (u64::from(s.decoration.overline) << 1)
                | (u64::from(s.decoration.line_through) << 2),
        );
        for feature in &s.features {
            let range = feature
                .range
                .as_ref()
                .map_or(u64::MAX, |r| pair(r.start, r.end));
            mix.pair(
                pair(u32::from_be_bytes(feature.tag.0), feature.value),
                range,
            );
        }
        mix.bytes(s.language.as_bytes());
        mix.pair(
            pair(canon_bits(s.color[0]), canon_bits(s.color[1])),
            pair(canon_bits(s.color[2]), canon_bits(s.color[3])),
        );
        match s.inline_box {
            None => mix.pair(0, 0),
            Some(b) => mix.pair(
                pair(1, canon_bits(b.width)),
                pair(canon_bits(b.ascent), canon_bits(b.descent)),
            ),
        }
    }
    mix.finish()
}

/// Heap bytes owned by `style`. O(families).
fn style_heap_bytes(style: &Style) -> usize {
    let faces = match &style.faces {
        Faces::Chain(chain) => chain.capacity() * size_of::<FaceInstance>(),
        #[cfg(target_os = "linux")]
        Faces::Families(fam) => {
            fam.query.families.capacity() * size_of::<String>()
                + fam
                    .query
                    .families
                    .iter()
                    .map(String::capacity)
                    .sum::<usize>()
                + fam.variations.capacity() * size_of::<crate::outline::Setting>()
        }
    };
    faces + style.features.capacity() * size_of::<Feature>() + style.language.capacity()
}

/// Number of 64-bit words in the 2 KiB Bloom doorkeeper (`16.384` bits).
const DOORKEEPER_WORDS: usize = 256;

/// Bitmask for indexing the `16.384`-bit Bloom doorkeeper.
const DOORKEEPER_MASK: usize = DOORKEEPER_WORDS * 64 - 1;

/// Maximum distinct markings before resetting the doorkeeper.
const DOORKEEPER_RESET_AT: u16 = 2048;

/// Zero-allocation empty [`Prose`] placeholder used when promoting [`CowArc::Owned`] to `Shared`.
fn empty_prose() -> Prose {
    Prose {
        text: String::new(),
        spans: Vec::new(),
        lays: Vec::new(),
        flow: Flow::default(),
        tabs: TabStops::default(),
        has_tabs: false,
        mixed: false,
        no_paint_splits: true,
        marks: Vec::new(),
        frames: Vec::new(),
        rest: None,
    }
}

/// Copy-on-write wrapper that keeps one-shot layout data inline (zero `Arc` allocation)
/// until cloned or admitted to [`LayoutCache`].
enum CowArc<T> {
    Owned(T),
    Shared(Arc<T>),
}

impl<T> std::ops::Deref for CowArc<T> {
    type Target = T;

    #[inline(always)]
    fn deref(&self) -> &T {
        match self {
            CowArc::Owned(v) => v,
            CowArc::Shared(arc) => arc,
        }
    }
}

impl<T: Clone> Clone for CowArc<T> {
    #[inline]
    fn clone(&self) -> CowArc<T> {
        match self {
            CowArc::Owned(v) => CowArc::Owned(v.clone()),
            CowArc::Shared(arc) => CowArc::Shared(Arc::clone(arc)),
        }
    }
}

impl<T> CowArc<T> {
    /// Returns a mutable reference to the inner value, cloning only if shared. O(1) when unique.
    #[inline(always)]
    fn make_mut(&mut self) -> &mut T
    where
        T: Clone,
    {
        match self {
            CowArc::Owned(v) => v,
            CowArc::Shared(arc) => Arc::make_mut(arc),
        }
    }

    /// Promotes `Owned(v)` into `Shared(Arc::new(v))` without cloning `v`, or clones the
    /// existing `Arc`. O(1).
    fn share(&mut self, empty: T) -> Arc<T> {
        match self {
            CowArc::Shared(arc) => Arc::clone(arc),
            CowArc::Owned(_) => {
                let CowArc::Owned(value) = std::mem::replace(self, CowArc::Owned(empty)) else {
                    unreachable!()
                };
                let arc = Arc::new(value);
                *self = CowArc::Shared(Arc::clone(&arc));
                arc
            }
        }
    }
}

/// Fixed byte cost of a [`LayoutEntry`] excluding its [`LineBodies`] payload budget.
/// O(spans).
fn layout_base_bytes(
    prose: &Prose,
    lines: &Vec<Break>,
    extra_spans: Option<&[StyleSpan]>,
    line_count: usize,
) -> usize {
    let arc_hdr = 2 * size_of::<usize>();
    let prose_bytes = arc_hdr
        + size_of::<Prose>()
        + prose.text.capacity()
        + prose.spans.capacity() * size_of::<(usize, Arc<Styled>, u16)>()
        + prose
            .spans
            .iter()
            .map(|(_, styled, _)| {
                arc_hdr
                    + size_of::<Styled>()
                    + arc_hdr
                    + size_of::<StyleFaces>()
                    + style_heap_bytes(&styled.style)
            })
            .sum::<usize>()
        + prose.lays.capacity() * size_of::<Lay>()
        + prose.marks.capacity() * size_of::<Mark>()
        + prose.frames.capacity() * size_of::<(usize, Frame)>()
        + prose
            .rest
            .as_ref()
            .map_or(0, |r| r.glyphs.capacity() * size_of::<ShapedGlyph>());
    let lines_bytes = arc_hdr + size_of::<Vec<Break>>() + lines.capacity() * size_of::<Break>();
    let extra_bytes = extra_spans.map_or(0, |extra| {
        size_of_val(extra)
            + extra
                .iter()
                .map(|s| style_heap_bytes(&s.style))
                .sum::<usize>()
    });
    let bodies_hdr =
        arc_hdr + size_of::<LineBodies>() + line_count * size_of::<OnceLock<CachedLineBody>>();
    size_of::<LayoutEntry>() + prose_bytes + lines_bytes + extra_bytes + bodies_hdr
}

/// Cached geometry and placed glyphs of one line inside [`LineBodies`].
struct CachedLineBody {
    indent_u: i64,
    width_u: i64,
    hang_u: i64,
    body: LineBody,
}

/// Budget-capped, lock-free per-line body cache shared across hits of a cached layout.
pub(crate) struct LineBodies {
    cells: Box<[OnceLock<CachedLineBody>]>,
    first_baselines: OnceLock<(Script, Baselines)>,
    used: AtomicUsize,
    limit: usize,
}

impl LineBodies {
    /// Allocates empty cells with precomputed byte cap `limit`. O(lines).
    fn new(line_count: usize, limit: usize) -> LineBodies {
        LineBodies {
            cells: (0..line_count).map(|_| OnceLock::new()).collect(),
            first_baselines: OnceLock::new(),
            used: AtomicUsize::new(0),
            limit,
        }
    }

    /// Reserves budget and stores `entry` at `nr`. Returns `Ok(())` when `cells[nr]` is
    /// populated on return, or `Err(entry)` if storing would exceed `self.limit`. O(1) uncontended.
    fn try_store(&self, nr: usize, entry: CachedLineBody) -> Result<(), CachedLineBody> {
        let Some(cell) = self.cells.get(nr) else {
            return Err(entry);
        };
        if cell.get().is_some() {
            return Ok(());
        }
        let cost = entry.body.heap_bytes();
        let mut cur = self.used.load(Ordering::Relaxed);
        loop {
            let next = match cur.checked_add(cost) {
                Some(n) if n <= self.limit => n,
                _ => {
                    return if cell.get().is_some() {
                        Ok(())
                    } else {
                        Err(entry)
                    };
                }
            };
            match self
                .used
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Relaxed)
            {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
        if cell.set(entry).is_err() {
            self.used.fetch_sub(cost, Ordering::AcqRel);
        }
        Ok(())
    }
}

/// A cached paragraph layout entry stored inside [`LayoutCache`].
pub(crate) struct LayoutEntry {
    hash: u64,
    /// Constant accounted byte cost (`base_bytes + line_bodies.limit`).
    accounted_bytes: usize,
    style: NormParagraphStyle,
    prose: Arc<Prose>,
    /// Populated only when `prose.spans` does not match the caller's input spans 1-to-1
    /// (empty spans dropped or adjacent equal styles coalesced).
    extra_spans: Option<Box<[StyleSpan]>>,
    lines: Arc<Vec<Break>>,
    machine: Arc<Mutex<Machine>>,
    line_bodies: Arc<LineBodies>,
    max_width: f32,
    content_width: f32,
    mode: WritingMode,
    align: Align,
}

impl LayoutEntry {
    /// Exact match against validated `(text, spans, style)`.
    /// O(text bytes + spans × style size).
    fn matches(&self, text: &str, spans: &[StyleSpan], style: &NormParagraphStyle) -> bool {
        if self.style != *style || !same_bytes(self.prose.text.as_bytes(), text.as_bytes()) {
            return false;
        }
        match &self.extra_spans {
            None => prose_matches_input(&self.prose, spans),
            Some(extra) => {
                extra.len() == spans.len()
                    && extra
                        .iter()
                        .zip(spans)
                        .all(|(a, b)| a.range == b.range && same_style_exact(&a.style, &b.style))
            }
        }
    }

    /// Builds a CoW [`ParagraphLayout`] sharing this entry's immutable `Arc`s. O(1).
    fn to_layout(&self) -> ParagraphLayout {
        ParagraphLayout {
            prose: CowArc::Shared(Arc::clone(&self.prose)),
            lines: CowArc::Shared(Arc::clone(&self.lines)),
            mode: self.mode,
            align: self.align,
            max_width: self.max_width,
            content_width: self.content_width,
            machine: Arc::clone(&self.machine),
            rebreak_cache: None,
            hit_cache: OnceLock::new(),
            first_baselines: OnceLock::new(),
            line_bodies: Some(Arc::clone(&self.line_bodies)),
        }
    }
}

struct LayoutSlot {
    /// When occupied: `0` (untouched) or `1` (touched since last sweep).
    /// When vacant: index of next vacant slot, or [`NO_FREE`].
    meta: u32,
    entry: Option<LayoutEntry>,
}

/// Bounded CLOCK cache of [`ParagraphLayout`] results living inside [`ShapeCache`],
/// gated by a 2 KiB 2-hash Bloom doorkeeper so one-shot layouts are not admitted.
pub(crate) struct LayoutCache {
    doorkeeper: [u64; DOORKEEPER_WORDS],
    doorkeeper_marks: u16,
    places: Table<u32>,
    slots: Vec<LayoutSlot>,
    free: u32,
    hand: usize,
    /// Sum of `LayoutEntry::accounted_bytes` for all occupied slots.
    held: usize,
}

impl LayoutCache {
    pub(crate) fn new() -> LayoutCache {
        LayoutCache {
            doorkeeper: [0; DOORKEEPER_WORDS],
            doorkeeper_marks: 0,
            places: Table::default(),
            slots: Vec::new(),
            free: NO_FREE,
            hand: 0,
            held: 0,
        }
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.places.len() == 0
    }

    /// Tests whether both Bloom bits of non-zero `hash` are set, marking them and resetting
    /// the filter once `doorkeeper_marks` reaches [`DOORKEEPER_RESET_AT`]. O(1).
    #[inline]
    pub(crate) fn doorkeeper_seen_and_mark(&mut self, hash: u64) -> bool {
        let b0 = (hash as usize) & DOORKEEPER_MASK;
        let b1 = ((hash >> 14) as usize) & DOORKEEPER_MASK;
        let (w0, m0) = (b0 >> 6, 1u64 << (b0 & 63));
        let (w1, m1) = (b1 >> 6, 1u64 << (b1 & 63));
        let seen = (self.doorkeeper[w0] & m0) != 0 && (self.doorkeeper[w1] & m1) != 0;
        if !seen {
            if self.doorkeeper_marks >= DOORKEEPER_RESET_AT {
                self.doorkeeper.fill(0);
                self.doorkeeper_marks = 0;
            }
            self.doorkeeper[w0] |= m0;
            self.doorkeeper[w1] |= m1;
            self.doorkeeper_marks += 1;
        }
        seen
    }

    /// Marks non-zero `hash` in the Bloom doorkeeper without testing admission, resetting
    /// the filter once `doorkeeper_marks` reaches [`DOORKEEPER_RESET_AT`]. O(1).
    #[inline]
    pub(crate) fn doorkeeper_mark_only(&mut self, hash: u64) {
        let b0 = (hash as usize) & DOORKEEPER_MASK;
        let b1 = ((hash >> 14) as usize) & DOORKEEPER_MASK;
        let (w0, m0) = (b0 >> 6, 1u64 << (b0 & 63));
        let (w1, m1) = (b1 >> 6, 1u64 << (b1 & 63));
        if (self.doorkeeper[w0] & m0) == 0 || (self.doorkeeper[w1] & m1) == 0 {
            if self.doorkeeper_marks >= DOORKEEPER_RESET_AT {
                self.doorkeeper.fill(0);
                self.doorkeeper_marks = 0;
            }
            self.doorkeeper[w0] |= m0;
            self.doorkeeper[w1] |= m1;
            self.doorkeeper_marks += 1;
        }
    }

    /// Minimum total bytes of a freshly allocated [`LayoutCache`] with room for `more` entries. O(1).
    pub(crate) fn overhead_for(more: usize) -> usize {
        size_of::<LayoutCache>()
            + Table::<u32>::default().bytes(more)
            + usize::from(more > 0) * 16 * size_of::<LayoutSlot>()
    }

    /// Bytes of `places` and `slots` with room for `more` entries (0 or 1). O(1).
    fn frame(&self, more: usize) -> usize {
        self.places.bytes(more) + self.room(more) * size_of::<LayoutSlot>()
    }

    /// Slot capacity with room for `more` entries (0 or 1). O(1).
    fn room(&self, more: usize) -> usize {
        let room = self.slots.capacity();
        let grows = self.free == NO_FREE && self.slots.len() + more > room;
        if grows { 2 * room.max(8) } else { room }
    }

    /// Total accounted bytes held by this cache. O(1).
    #[inline]
    pub(crate) fn bytes(&self) -> usize {
        size_of::<LayoutCache>() + self.held + self.frame(0)
    }

    /// Projected accounted bytes with room for `more` entries (0 or 1). O(1).
    #[inline]
    pub(crate) fn projected_bytes(&self, more: usize) -> usize {
        size_of::<LayoutCache>() + self.held + self.frame(more)
    }

    /// Looks up `(text, spans, style)` by precomputed `hash`, marking its CLOCK bit on hit.
    /// O(PROBES × (text bytes + spans × style size)).
    fn get(
        &mut self,
        hash: u64,
        text: &str,
        spans: &[StyleSpan],
        style: &NormParagraphStyle,
    ) -> Option<ParagraphLayout> {
        let place = *self.places.find(hash, |&place| {
            self.slots[place as usize]
                .entry
                .as_ref()
                .is_some_and(|e| e.matches(text, spans, style))
        })?;
        let slot = &mut self.slots[place as usize];
        if slot.meta == 0 {
            slot.meta = 1;
        }
        slot.entry.as_ref().map(LayoutEntry::to_layout)
    }

    /// Inserts `entry` (caller enforces budget beforehand). O(PROBES + cluster) amortised.
    pub(crate) fn insert(&mut self, hash: u64, entry_bytes: usize, entry: LayoutEntry) {
        debug_assert_eq!(entry.accounted_bytes, entry_bytes);
        self.slots.reserve_exact(self.room(1) - self.slots.len());
        let place = if self.free == NO_FREE {
            let place = self.slots.len() as u32;
            self.slots.push(LayoutSlot {
                meta: 0,
                entry: Some(entry),
            });
            place
        } else {
            let place = self.free;
            let slot = &mut self.slots[place as usize];
            self.free = slot.meta;
            slot.meta = 0;
            slot.entry = Some(entry);
            place
        };
        self.held += entry_bytes;
        if let Some(crowded) = self.places.insert(hash, place) {
            self.release(crowded);
        }
    }

    /// Evicts one untouched entry by CLOCK, returning `true` if evicted. O(slots) worst-case.
    pub(crate) fn evict_one(&mut self) -> bool {
        let len = self.slots.len();
        if self.places.len() == 0 || len == 0 {
            return false;
        }
        let oldest = loop {
            if self.hand >= len {
                self.hand = 0;
            }
            let place = self.hand;
            self.hand += 1;
            let slot = &mut self.slots[place];
            if slot.entry.is_none() {
                continue;
            }
            if slot.meta != 0 {
                slot.meta = 0;
                continue;
            }
            break place as u32;
        };
        let Some(entry) = &self.slots[oldest as usize].entry else {
            return false;
        };
        let hash = entry.hash;
        self.places.remove(hash, |&place| place == oldest);
        self.release(oldest);
        true
    }

    /// Releases the entry at `place` (already removed from `places`). O(1).
    fn release(&mut self, place: u32) {
        let slot = &mut self.slots[place as usize];
        slot.meta = std::mem::replace(&mut self.free, place);
        if let Some(entry) = slot.entry.take() {
            self.held -= entry.accounted_bytes;
        }
    }
}

/// A laid out text of one or more paragraphs: its lines from the top, in
/// pixels from its top left, y downward. [`ParagraphLayout::edit`] changes
/// its text, and [`ParagraphLayout::rebreak`] its lines. Two layouts are
/// equal when they place the same lines, clusters, and glyphs.
pub struct ParagraphLayout {
    prose: CowArc<Prose>,
    lines: CowArc<Vec<Break>>,
    pub(super) mode: WritingMode,
    align: Align,
    /// Not negative, or infinite.
    max_width: f32,
    /// Cached widest line content width for `O(1)` [`Self::width`] when `max_width` is infinite.
    content_width: f32,
    /// Shared per-face unit cache used to break and draw lines on demand.
    machine: Arc<Mutex<Machine>>,
    /// Lazily built compact atom table for fast repeated [`ParagraphLayout::rebreak`].
    rebreak_cache: Option<Arc<RebreakCache>>,
    /// Lazily built direct-mapped line geometry cache for [`Self::hit_test`] and [`Self::caret`].
    hit_cache: OnceLock<Mutex<HitCache>>,
    /// Lazily cached baselines for single-span unmarked layouts.
    first_baselines: OnceLock<(Script, Baselines)>,
    /// Shared lazily populated line bodies for cached layouts.
    line_bodies: Option<Arc<LineBodies>>,
}

impl Clone for ParagraphLayout {
    fn clone(&self) -> ParagraphLayout {
        ParagraphLayout {
            prose: self.prose.clone(),
            lines: self.lines.clone(),
            mode: self.mode,
            align: self.align,
            max_width: self.max_width,
            content_width: self.content_width,
            machine: Arc::clone(&self.machine),
            rebreak_cache: self.rebreak_cache.clone(),
            hit_cache: OnceLock::new(),
            first_baselines: OnceLock::new(),
            line_bodies: self.line_bodies.clone(),
        }
    }
}

/// Placed glyphs and parts of a plain line in a single shared allocation.
struct FastLine {
    glyphs: Vec<Drawn>,
    wide: WideTable,
    parts: Vec<Part>,
    until: u32,
    hang: i64,
}

/// Placed glyphs of a line: either direct visual parts without cluster construction
/// (non-justified, non-spaced, non-cut text lines without paint-only span splits), or a full [`Row`].
#[derive(Clone)]
enum LineBody {
    Fast(Arc<FastLine>),
    Full(Arc<Row>),
}

impl LineBody {
    /// Approximate heap bytes owned by this body (including `Arc` counts and `Vec` capacities). O(1).
    fn heap_bytes(&self) -> usize {
        let arc_hdr = 2 * size_of::<usize>();
        let wide_bytes = |wide: &WideTable| {
            wide.as_deref().map_or(0, |w| {
                size_of::<Vec<WideYOff>>() + w.capacity() * size_of::<WideYOff>()
            })
        };
        match self {
            LineBody::Fast(fast) => {
                arc_hdr
                    + size_of::<FastLine>()
                    + fast.glyphs.capacity() * size_of::<Drawn>()
                    + wide_bytes(&fast.wide)
                    + fast.parts.capacity() * size_of::<Part>()
            }
            LineBody::Full(row) => {
                arc_hdr
                    + size_of::<Row>()
                    + row.glyphs.capacity() * size_of::<Drawn>()
                    + wide_bytes(&row.wide)
                    + row.cells.capacity() * size_of::<Cell>()
                    + row.parts.capacity() * size_of::<Part>()
            }
        }
    }
}

/// A line with its glyphs, in pixels from the layout's top left.
pub struct Line<'a> {
    pub range: Range<usize>,
    pub level: u8,
    pub top: f32,
    pub baseline: f32,
    pub ascent: f32,
    pub descent: f32,
    pub line_gap: f32,
    pub baselines: Baselines,
    pub x: f32,
    pub width: f32,
    pub hard_break: bool,
    bottom: f32,
    content: f32,
    /// The edge that its places count from.
    edge: f64,
    prose: &'a Prose,
    break_line: Break,
    machine: &'a Arc<Mutex<Machine>>,
    fill: Option<i64>,
    shared: Option<(&'a LineBodies, usize)>,
    body: OnceLock<LineBody>,
}

impl Clone for Line<'_> {
    fn clone(&self) -> Self {
        let body = OnceLock::new();
        if let Some(b) = self.body.get() {
            let _ = body.set(b.clone());
        }
        Line {
            range: self.range.clone(),
            level: self.level,
            top: self.top,
            baseline: self.baseline,
            ascent: self.ascent,
            descent: self.descent,
            line_gap: self.line_gap,
            baselines: self.baselines,
            x: self.x,
            width: self.width,
            hard_break: self.hard_break,
            bottom: self.bottom,
            content: self.content,
            edge: self.edge,
            prose: self.prose,
            break_line: self.break_line,
            machine: self.machine,
            fill: self.fill,
            shared: self.shared,
            body,
        }
    }
}

/// A cluster of a line: its bytes in the text, and its edges in pixels.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Visual {
    pub range: Range<usize>,
    pub kind: Class,
    pub left: f32,
    pub right: f32,
    pub rtl: bool,
}

#[derive(Clone)]
enum RunSource {
    Fast(Part),
    Full(Range<usize>),
}

/// Glyphs of one face, size, presentation, style, script and level from left to right, or a tab.
#[derive(Clone)]
pub struct GlyphRun<'a> {
    pub face: &'a FaceInstance,
    pub size: f32,
    pub presentation: Presentation,
    pub script: Script,
    pub style: &'a Style,
    pub level: u8,
    pub turned: bool,
    source: RunSource,
    edge: f64,
    baseline: f32,
    start: usize,
    body: LineBody,
}

/// A box on a line.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlacedBox<'a> {
    pub x: f32,
    pub y: f32,
    pub size: InlineBox,
    pub cluster: usize,
    pub style: &'a Style,
}

/// Returns the shared layout machine of the first face in `spans` (reusing any resolved first
/// `Styled` for `Faces::Families`), or a fresh machine if faceless. O(spans).
fn machine_for(spans: &[StyleSpan]) -> (Option<Arc<Styled>>, Arc<Mutex<Machine>>) {
    for (idx, span) in spans.iter().enumerate() {
        match &span.style.faces {
            Faces::Chain(chain) => {
                if let Some(face) = chain.first() {
                    return (None, face.face().layout_machine().clone());
                }
            }
            #[cfg(target_os = "linux")]
            Faces::Families(_) => {
                let styled = Styled::new(&span.style, None);
                if let Some(ref face) = styled.faces.first {
                    let machine = face.face().layout_machine().clone();
                    return ((idx == 0).then_some(styled), machine);
                }
            }
        }
    }
    (None, Arc::new(Mutex::new(Machine::new())))
}

/// Checks that `spans` partition `text` in order on character boundaries.
/// Empty `Faces::Chain` is permitted for faceless inline-box spans. O(spans).
fn check_spans(text: &str, spans: &[StyleSpan]) {
    let mut at = 0;
    for span in spans {
        assert!(
            span.range.start == at && span.range.start <= span.range.end,
            "style spans must partition the text in order"
        );
        assert!(
            text.is_char_boundary(span.range.end),
            "a style span must end on a character boundary"
        );
        at = span.range.end;
    }
    assert!(at == text.len(), "style spans must cover the text");
}

impl ParagraphLayout {
    /// Lays out `text` in `spans` according to `style`. O(bytes), and shaping cost for new units.
    pub fn new(
        cache: &mut ShapeCache,
        text: &str,
        spans: &[StyleSpan],
        style: &ParagraphStyle,
    ) -> ParagraphLayout {
        assert!(
            text.len() < i32::MAX as usize,
            "layout text length must be less than i32::MAX"
        );
        check_spans(text, spans);
        let norm = NormParagraphStyle::from_style(style);
        let cacheable_input = text.len() <= MAX_CACHED_TEXT && !spans_have_nan(spans);
        let (hash, admit) = if cacheable_input {
            match cache.probe_layout(
                |seed| hash_layout(seed, text, spans, &norm),
                |layouts, hash| layouts.get(hash, text, spans, &norm),
            ) {
                Ok(hit) => return hit,
                Err((hash, admit)) => (hash, admit),
            }
        } else {
            (0, false)
        };
        let (first_styled, machine) = machine_for(spans);
        let flow = Flow {
            level: style
                .direction
                .map(|its| u8::from(its == Direction::RightToLeft)),
            vertical: style.writing_mode != WritingMode::Horizontal,
            line_height: style.line_height.map(|height| length(height).max(0.0)),
            indent: length(style.indent),
            most: style.max_lines.map(|most| most.get()),
        };
        let mut layout = ParagraphLayout {
            prose: CowArc::Owned(Prose::new(flow)),
            lines: CowArc::Owned(Vec::new()),
            mode: style.writing_mode,
            align: style.align,
            max_width: 0.0,
            content_width: 0.0,
            machine,
            rebreak_cache: None,
            hit_cache: OnceLock::new(),
            first_baselines: OnceLock::new(),
            line_bodies: None,
        };
        layout.fit(style.max_width);
        {
            let machine = Arc::clone(&layout.machine);
            let mut m = machine.lock().unwrap_or_else(|e| e.into_inner());
            m.units.renew();
            layout
                .prose
                .make_mut()
                .init(&mut m, cache, text, spans, first_styled);
            layout.again(&mut m, cache);
        }
        if admit && layout.lines.len() <= MAX_CACHED_LINES {
            layout.admit_layout(cache, hash, text, spans, norm);
        }
        layout
    }

    /// Admits `self` into `cache`'s [`LayoutCache`], outlined so admission setup never bloats
    /// one-shot callers. O(spans) plus [`ShapeCache::insert_layout`].
    #[cold]
    #[inline(never)]
    fn admit_layout(
        &mut self,
        cache: &mut ShapeCache,
        hash: u64,
        text: &str,
        spans: &[StyleSpan],
        norm: NormParagraphStyle,
    ) {
        let line_count = self.lines.len();
        let bodies_limit = (text.len().saturating_mul(48) + line_count.saturating_mul(384))
            .min(MAX_LINE_BODIES_BUDGET);
        let extra_spans = (!prose_matches_input(&self.prose, spans)).then(|| spans.into());
        let entry_bytes =
            layout_base_bytes(&self.prose, &self.lines, extra_spans.as_deref(), line_count)
                .saturating_add(bodies_limit);
        let max_width = self.max_width;
        let content_width = self.content_width;
        let mode = self.mode;
        let align = self.align;
        let mut created_bodies = None;
        let inserted = cache.insert_layout(hash, entry_bytes, || {
            let line_bodies = Arc::new(LineBodies::new(line_count, bodies_limit));
            created_bodies = Some(Arc::clone(&line_bodies));
            LayoutEntry {
                hash,
                accounted_bytes: entry_bytes,
                style: norm,
                prose: self.prose.share(empty_prose()),
                extra_spans,
                lines: self.lines.share(Vec::new()),
                machine: Arc::clone(&self.machine),
                line_bodies,
                max_width,
                content_width,
                mode,
                align,
            }
        });
        if inserted {
            self.line_bodies = created_bodies;
        }
    }

    fn fit(&mut self, max_width: f32) {
        self.max_width = if max_width.is_nan() {
            f32::INFINITY
        } else {
            max_width.max(0.0)
        };
    }

    /// Replaces the bytes `range` of the text, and gives the heights to draw again. O(bytes of the
    /// paragraphs that it is in), and what stands behind them moves on.
    pub fn edit(
        &mut self,
        cache: &mut ShapeCache,
        range: Range<usize>,
        text: &str,
        spans: &[StyleSpan],
    ) -> Range<f32> {
        let machine = Arc::clone(&self.machine);
        let mut m = machine.lock().unwrap_or_else(|e| e.into_inner());
        let damaged = self.edit_with(&mut m, cache, range, text, spans);
        m.units.rest();
        damaged
    }

    fn edit_with(
        &mut self,
        machine: &mut Machine,
        cache: &mut ShapeCache,
        range: Range<usize>,
        text: &str,
        spans: &[StyleSpan],
    ) -> Range<f32> {
        let (len, width, tabs, mixed) = (
            self.prose.text.len(),
            self.width(),
            self.prose.tabs,
            self.prose.mixed,
        );
        assert!(
            range.start <= range.end && range.end <= len,
            "an edit's range must lie in the text"
        );
        assert!(
            self.prose.text.is_char_boundary(range.start)
                && self.prose.text.is_char_boundary(range.end),
            "an edit's range must lie on character boundaries"
        );
        assert!(
            (len - range.len())
                .checked_add(text.len())
                .is_some_and(|total| total < i32::MAX as usize),
            "layout text length must be less than i32::MAX"
        );
        check_spans(text, spans);
        self.line_bodies = None;
        self.rebreak_cache = None;
        self.hit_cache = OnceLock::new();
        self.first_baselines = OnceLock::new();
        // The lines of the paragraphs from the one of the character before it to that of the one behind it.
        let before = self.prose.text[..range.start]
            .char_indices()
            .next_back()
            .map_or(0, |its| its.0);
        let of = |at: usize| {
            self.lines
                .partition_point(|line| line.start as usize <= at)
                .max(1)
                - 1
        };
        let ends = |line: &Break| line.then == Then::Paragraph;
        let first = if self.lines.is_empty() {
            0
        } else {
            let p_start = self.lines[of(before).min(self.lines.len() - 1)].para_start;
            self.lines.partition_point(|line| line.start < p_start)
        };
        let more = self
            .lines
            .iter()
            .skip(of(range.end))
            .position(|line| ends(line) && (line.end as usize) < len);
        let last = more.map_or(self.lines.len(), |more| of(range.end) + more + 1);
        let start = self.lines.get(first).map_or(0, |line| line.start as usize);
        let end = if last < self.lines.len() {
            self.lines[last].start as usize
        } else {
            len
        };
        let delta = text.len() as i64 - range.len() as i64;
        self.prose
            .make_mut()
            .edit(machine, cache, start..end, range, text, spans);
        let elsewhere = || {
            self.prose.has_tabs
                && (self.prose.text[..start].contains('\t')
                    || self.prose.text[(end as i64 + delta) as usize..].contains('\t'))
        };
        if self.prose.flow.most.is_some()
            || self.prose.mixed != mixed
            || self.prose.tabs != tabs && elsewhere()
        {
            self.again(machine, cache);
            return 0.0..self.height();
        }
        let top = first
            .checked_sub(1)
            .map_or(0.0, |idx| self.lines[idx].bottom);
        let old = last
            .checked_sub(1)
            .map_or(0.0, |idx| self.lines[idx].bottom);
        let end = (end as i64 + delta) as usize;
        let mut fresh = Vec::with_capacity((last - first).max(1));
        let mut cur_bottom = top;
        let mut next = Some(start);
        while let Some(at) = next.filter(|&at| at < end || end == self.prose.text.len()) {
            next = self.paragraph_into(machine, cache, at, &mut cur_bottom, &mut fresh);
        }
        let bottom = cur_bottom;
        let dy = bottom - old;
        let lines = self.lines.make_mut();
        for line in &mut lines[last..] {
            line.start = (i64::from(line.start) + delta) as u32;
            line.end = (i64::from(line.end) + delta) as u32;
            line.para_start = (i64::from(line.para_start) + delta) as u32;
            line.bottom += dy;
        }
        if fresh.len() == last - first {
            lines[first..last].copy_from_slice(&fresh);
        } else {
            lines.splice(first..last, fresh);
        }
        self.update_content_width();
        if self.width() != width {
            return 0.0..self.height();
        }
        match self.mode {
            WritingMode::VerticalLr => {
                (self.bottom() - bottom) as f32..(self.bottom() - top) as f32
            }
            _ => top as f32..bottom as f32,
        }
    }

    /// Re-breaks lines to fit `max_width` and `max_lines` with alignment `align`. O(1) if only
    /// `align` changes, O(lines × log(atoms/line)) with a warm monotone SoA rebreak table,
    /// O(atoms) for non-monotone paragraphs, else O(bytes).
    pub fn rebreak(
        &mut self,
        cache: &mut ShapeCache,
        max_width: f32,
        max_lines: Option<NonZeroUsize>,
        align: Align,
    ) {
        let old_width = self.max_width;
        let old_most = self.prose.flow.most;
        let old_align = self.align;
        self.fit(max_width);
        let new_most = max_lines.map(NonZeroUsize::get);
        self.align = align;
        if new_most != old_most {
            self.prose.make_mut().flow.most = new_most;
        }
        if self.align != old_align || self.max_width != old_width || new_most != old_most {
            self.hit_cache = OnceLock::new();
            self.line_bodies = None;
        }
        if self.max_width == old_width && new_most == old_most {
            return;
        }
        if new_most.is_none() && !self.prose.flow.vertical {
            if self.rebreak_cache.is_none() {
                let machine = Arc::clone(&self.machine);
                let mut m = machine.lock().unwrap_or_else(|e| e.into_inner());
                self.rebreak_cache = self.build_rebreak_cache(&mut m, cache);
            }
            if let Some(rc) = self.rebreak_cache.clone() {
                self.rebreak_from_cache(&rc, cache);
                return;
            }
        }
        let machine = Arc::clone(&self.machine);
        let mut m = machine.lock().unwrap_or_else(|e| e.into_inner());
        self.again(&mut m, cache);
    }

    /// Builds a lazy Structure-of-Arrays prefix-sum atom table from the current paragraph
    /// boundaries, keeping per-paragraph `px` 0-based to prevent cross-paragraph `i32` overflow.
    /// O(bytes).
    fn build_rebreak_cache(
        &mut self,
        machine: &mut Machine,
        cache: &mut ShapeCache,
    ) -> Option<Arc<RebreakCache>> {
        if self.prose.text.is_empty() || self.lines.last().is_none_or(|l| l.then != Then::Nothing) {
            return None;
        }
        // Extract paragraph byte ranges from existing lines.
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        let mut p_start = 0usize;
        for line in &*self.lines {
            if line.then == Then::Paragraph || line.then == Then::Nothing {
                ranges.push((p_start, line.end as usize));
                p_start = line.end as usize;
            }
        }
        if ranges.is_empty() {
            return None;
        }
        let mut scratch = SoaAtoms::new();
        let mut end_all = Vec::new();
        let mut px_all = Vec::new();
        let mut hang_all = Vec::new();
        let mut kern_all = Vec::new();
        let mut node_all = Vec::new();
        let mut paras = Vec::with_capacity(ranges.len());
        let mut any_fast = false;
        for (start, end) in ranges {
            let built = loop {
                scratch.clear();
                let road = self.prose.road();
                match machine.atoms_soa_of(&road, start, end, &mut scratch) {
                    Ok(Some((scale, then, plain_hang))) => {
                        let base = end_all.len();
                        let len = scratch.len();
                        let kern_start = if scratch.has_kern {
                            let ks = kern_all.len();
                            kern_all.extend_from_slice(&scratch.kern);
                            Some(ks)
                        } else {
                            None
                        };
                        end_all.extend_from_slice(&scratch.end);
                        px_all.extend_from_slice(&scratch.px);
                        hang_all.extend_from_slice(&scratch.hang);
                        node_all.extend_from_slice(&scratch.node);
                        any_fast = true;
                        break Some((
                            base..base + len,
                            kern_start,
                            scale,
                            then,
                            road.indent(start),
                            plain_hang,
                            scratch.monotone,
                            scratch.has_hang,
                            scratch.total_content_fu,
                        ));
                    }
                    Ok(None) => {
                        break None;
                    }
                    Err(Unmarked) => {
                        self.prose.make_mut().mark(machine, cache, start);
                    }
                }
            };
            let line_height = if start < end {
                let dummy = Break {
                    width: 0,
                    hang: i64::MIN,
                    start: start as u32,
                    end: end as u32,
                    para_start: start as u32,
                    state: Node::first(&self.prose.text[start..]),
                    then: Then::Nothing,
                    bottom: 0.0,
                };
                f64::from(height(self.prose.metrics(&dummy)))
            } else {
                0.0
            };
            match built {
                Some((
                    range,
                    kern_start,
                    scale,
                    then,
                    indent,
                    plain_hang,
                    monotone,
                    has_hang,
                    total_content_fu,
                )) => paras.push(ParaAtoms {
                    start: start as u32,
                    end: end as u32,
                    atoms: Some(range),
                    kern_start,
                    start_state: Node::first(&self.prose.text[start..]),
                    scale,
                    indent,
                    line_height,
                    then,
                    plain_hang,
                    monotone,
                    has_hang,
                    total_content_fu,
                }),
                None => paras.push(ParaAtoms {
                    start: start as u32,
                    end: end as u32,
                    atoms: None,
                    kern_start: None,
                    start_state: Node::first(&self.prose.text[start..]),
                    scale: 0,
                    indent: 0,
                    line_height,
                    then: Then::Nothing,
                    plain_hang: false,
                    monotone: false,
                    has_hang: false,
                    total_content_fu: 0,
                }),
            }
        }
        any_fast.then(|| {
            Arc::new(RebreakCache {
                end: end_all,
                px: px_all,
                hang: hang_all,
                kern: kern_all,
                node: node_all,
                paras,
            })
        })
    }

    /// Replaces `self.lines` with an empty reusable buffer without cloning a shared `Arc`. O(1).
    fn take_empty_lines(&mut self) -> Vec<Break> {
        match &mut self.lines {
            CowArc::Owned(v) => {
                v.clear();
                std::mem::take(v)
            }
            CowArc::Shared(arc) => match Arc::get_mut(arc) {
                Some(v) => {
                    v.clear();
                    std::mem::take(v)
                }
                None => Vec::new(),
            },
        }
    }

    /// Stores `lines` back into `self.lines`, reusing unique storage without allocating a new `Arc`. O(1).
    fn store_lines(&mut self, lines: Vec<Break>) {
        match &mut self.lines {
            CowArc::Owned(slot) => *slot = lines,
            CowArc::Shared(arc) => match Arc::get_mut(arc) {
                Some(slot) => *slot = lines,
                None => self.lines = CowArc::Owned(lines),
            },
        }
    }

    /// Re-breaks all paragraphs using the precomputed SoA atom table, falling back to `paragraph()`
    /// for any ineligible, unsafe-cut, or single-atom-overflowing paragraph. O(lines × log(atoms/line))
    /// when monotone, else O(atoms).
    fn rebreak_from_cache(&mut self, rc: &RebreakCache, cache: &mut ShapeCache) {
        let mut lines = self.take_empty_lines();
        let limit = if self.max_width.is_finite() {
            units(self.max_width.into())
        } else {
            i64::MAX
        };
        let machine_arc = Arc::clone(&self.machine);
        let mut machine_guard: Option<std::sync::MutexGuard<'_, Machine>> = None;
        for para in &rc.paras {
            let saved = lines.len();
            if let Some(range) = para.atoms.clone()
                && Self::rebreak_para_soa(para, rc, range, limit, &mut lines)
            {
                continue;
            }
            lines.truncate(saved);
            let m = machine_guard
                .get_or_insert_with(|| machine_arc.lock().unwrap_or_else(|e| e.into_inner()));
            let mut bottom = lines.last().map_or(0.0, |line| line.bottom);
            self.paragraph_into(m, cache, para.start as usize, &mut bottom, &mut lines);
        }
        self.store_lines(lines);
        self.update_content_width();
    }

    /// Re-breaks one eligible paragraph from its SoA prefix-sum atom slices. Uses exponential
    /// galloping over `px` when `para.monotone` on longer tails (and after measuring line length
    /// for hanging paragraphs: `n - s > 64 && prev_len > 8`), falling back to tight linear scans
    /// on short lines/paragraphs and non-monotone advances. Returns `false` if a single atom
    /// overflows an empty line or a soft break hits an `ATOM_UNSAFE` cut.
    /// O(lines × log(atoms/line)) for monotone paragraphs, else O(atoms in paragraph).
    fn rebreak_para_soa(
        para: &ParaAtoms,
        rc: &RebreakCache,
        range: Range<usize>,
        limit: i64,
        out: &mut Vec<Break>,
    ) -> bool {
        let end = &rc.end[range.clone()];
        let px = &rc.px[range.clone()];
        let hang = &rc.hang[range.clone()];
        let node = &rc.node[range.clone()];
        let kern = para.kern_start.map(|ks| &rc.kern[ks..ks + range.len()]);
        let n = px.len();
        let scale = para.scale;
        let mut bottom = out.last().map_or(0.0, |line| line.bottom);
        let mut line_start = para.start;
        let mut line_state = para.start_state;
        let mut line_indent = para.indent;
        let cont_limit_fu = if limit == i64::MAX {
            i64::MAX
        } else {
            limit.div_euclid(scale)
        };
        let mut limit_fu = if limit == i64::MAX {
            i64::MAX
        } else if line_indent == 0 {
            cont_limit_fu
        } else {
            (limit.max(line_indent) - line_indent).div_euclid(scale)
        };
        if n == 0 {
            bottom += para.line_height;
            let width = line_indent.max(0);
            out.push(Break {
                width,
                hang: if para.plain_hang { 0 } else { i64::MIN },
                start: para.start,
                end: para.end,
                para_start: para.start,
                state: para.start_state,
                then: para.then,
                bottom,
            });
            return true;
        }
        // O(1) single-line fast skip when the whole paragraph fits (including any trailing hang).
        if (limit == i64::MAX && kern.is_none_or(|k| k[0] == 0))
            || (para.monotone && kern.is_none() && i64::from(px[n - 1]) <= limit_fu)
        {
            let x_fu = i64::from(px[n - 1]);
            let content_fu = if para.has_hang {
                i64::from(para.total_content_fu)
            } else {
                x_fu
            };
            bottom += para.line_height;
            let width = (line_indent + content_fu * scale).max(0);
            let full = line_indent + x_fu * scale;
            let line_hang = if para.plain_hang && full >= width {
                full - width
            } else {
                i64::MIN
            };
            out.push(Break {
                width,
                hang: line_hang,
                start: line_start,
                end: para.end,
                para_start: para.start,
                state: line_state,
                then: para.then,
                bottom,
            });
            return true;
        }
        if para.monotone && !para.has_hang {
            let mut s = 0usize;
            let mut prev_len = 0usize;
            loop {
                let px_before = if s == 0 { 0 } else { i64::from(px[s - 1]) };
                let kern_s = kern.map_or(0, |k| i64::from(k[s]));
                let base_px = px_before + kern_s;
                let goal = base_px.saturating_add(limit_fu);
                let j = if n - s <= 12 || (prev_len > 0 && prev_len <= 6) {
                    let mut p = s;
                    while p < n && i64::from(px[p]) <= goal {
                        p += 1;
                    }
                    p
                } else {
                    first_over_hint(px, s, goal, prev_len)
                };
                if j == n {
                    let x_fu = i64::from(px[n - 1]) - base_px;
                    bottom += para.line_height;
                    let width = (line_indent + x_fu * scale).max(0);
                    let line_hang = if para.plain_hang { 0 } else { i64::MIN };
                    out.push(Break {
                        width,
                        hang: line_hang,
                        start: line_start,
                        end: para.end,
                        para_start: para.start,
                        state: line_state,
                        then: para.then,
                        bottom,
                    });
                    return true;
                }
                if j == s {
                    return false;
                }
                let k = j - 1;
                let end_k = end[k];
                if end_k & ATOM_UNSAFE != 0 {
                    return false;
                }
                let x_fu = i64::from(px[k]) - base_px;
                bottom += para.line_height;
                let width = (line_indent + x_fu * scale).max(0);
                let line_hang = if para.plain_hang { 0 } else { i64::MIN };
                let prev_end = end_k & !ATOM_UNSAFE;
                out.push(Break {
                    width,
                    hang: line_hang,
                    start: line_start,
                    end: prev_end,
                    para_start: para.start,
                    state: line_state,
                    then: Then::Soft,
                    bottom,
                });
                prev_len = j - s;
                s = j;
                line_start = prev_end;
                line_state = node[k];
                line_indent = 0;
                limit_fu = cont_limit_fu;
            }
        }
        if para.monotone {
            let mut s = 0usize;
            let mut prev_len = 0usize;
            loop {
                let px_before = if s == 0 { 0 } else { i64::from(px[s - 1]) };
                let kern_s = kern.map_or(0, |k| i64::from(k[s]));
                let base_px = px_before + kern_s;
                let limit_px = base_px.saturating_add(limit_fu);
                let (mut j, mut content_px) = if n - s > 64 && prev_len > 8 {
                    let m = first_over_hint(px, s, limit_px, prev_len);
                    let c = if m > s {
                        if hang[m - 1] != u16::MAX {
                            i64::from(px[m - 1]) - i64::from(hang[m - 1])
                        } else {
                            (s..m - 1)
                                .rev()
                                .find(|&idx| hang[idx] != u16::MAX)
                                .map_or(base_px, |idx| i64::from(px[idx]) - i64::from(hang[idx]))
                        }
                    } else {
                        base_px
                    };
                    (m, c)
                } else {
                    (s, base_px)
                };
                while j < n {
                    let h = hang[j];
                    if h != u16::MAX {
                        let c = i64::from(px[j]) - i64::from(h);
                        if c > limit_px {
                            if j == s {
                                return false;
                            }
                            break;
                        }
                        content_px = c;
                    }
                    j += 1;
                }
                let content_fu = content_px - base_px;
                if j == n {
                    let x_fu = i64::from(px[n - 1]) - base_px;
                    bottom += para.line_height;
                    let width = (line_indent + content_fu * scale).max(0);
                    let full = line_indent + x_fu * scale;
                    let line_hang = if para.plain_hang && full >= width {
                        full - width
                    } else {
                        i64::MIN
                    };
                    out.push(Break {
                        width,
                        hang: line_hang,
                        start: line_start,
                        end: para.end,
                        para_start: para.start,
                        state: line_state,
                        then: para.then,
                        bottom,
                    });
                    return true;
                }
                let k = j - 1;
                let end_k = end[k];
                if end_k & ATOM_UNSAFE != 0 {
                    return false;
                }
                let x_fu = i64::from(px[k]) - base_px;
                bottom += para.line_height;
                let width = (line_indent + content_fu * scale).max(0);
                let full = line_indent + x_fu * scale;
                let line_hang = if para.plain_hang && full >= width {
                    full - width
                } else {
                    i64::MIN
                };
                let prev_end = end_k & !ATOM_UNSAFE;
                out.push(Break {
                    width,
                    hang: line_hang,
                    start: line_start,
                    end: prev_end,
                    para_start: para.start,
                    state: line_state,
                    then: Then::Soft,
                    bottom,
                });
                prev_len = j - s;
                s = j;
                line_start = prev_end;
                line_state = node[k];
                line_indent = 0;
                limit_fu = cont_limit_fu;
            }
        }
        // Exact linear fallback for non-monotone paragraphs (negative atom advances).
        let mut x_fu: i64 = 0;
        let mut content_fu: i64 = 0;
        let mut has_any = false;
        let mut prev_end = para.start;
        let mut prev_unsafe = false;
        let mut prev_state = para.start_state;
        let mut i = 0;
        while i < n {
            let prev_px = if i == 0 { 0 } else { i64::from(px[i - 1]) };
            let raw_adv = i64::from(px[i]) - prev_px;
            let k_val = if has_any {
                0
            } else {
                kern.map_or(0, |k| i64::from(k[i]))
            };
            let adv = raw_adv - k_val;
            let h = hang[i];
            let all_hang = h == u16::MAX;
            let content_add = if all_hang { 0 } else { adv - i64::from(h) };
            if has_any && !all_hang && x_fu + content_add > limit_fu {
                if prev_unsafe {
                    return false;
                }
                bottom += para.line_height;
                let width = (line_indent + content_fu * scale).max(0);
                let full = line_indent + x_fu * scale;
                let line_hang = if para.plain_hang && full >= width {
                    full - width
                } else {
                    i64::MIN
                };
                out.push(Break {
                    width,
                    hang: line_hang,
                    start: line_start,
                    end: prev_end,
                    para_start: para.start,
                    state: line_state,
                    then: Then::Soft,
                    bottom,
                });
                line_start = prev_end;
                line_state = prev_state;
                line_indent = 0;
                limit_fu = cont_limit_fu;
                x_fu = 0;
                content_fu = 0;
                has_any = false;
                continue;
            }
            if !has_any && !all_hang && content_add > limit_fu {
                return false;
            }
            if !all_hang {
                content_fu = x_fu + content_add;
            }
            x_fu += adv;
            let end_i = end[i];
            prev_end = end_i & !ATOM_UNSAFE;
            prev_unsafe = end_i & ATOM_UNSAFE != 0;
            prev_state = node[i];
            has_any = true;
            i += 1;
        }
        bottom += para.line_height;
        let width = (line_indent + content_fu * scale).max(0);
        let full = line_indent + x_fu * scale;
        let line_hang = if para.plain_hang && full >= width {
            full - width
        } else {
            i64::MIN
        };
        out.push(Break {
            width,
            hang: line_hang,
            start: line_start,
            end: para.end,
            para_start: para.start,
            state: line_state,
            then: para.then,
            bottom,
        });
        true
    }

    /// Recomputes cached widest line width across all lines. O(lines).
    fn update_content_width(&mut self) {
        self.content_width = self
            .lines
            .iter()
            .map(|line| needed(line.width))
            .fold(0.0, f32::max);
    }

    /// Breaks the whole text into lines. O(bytes).
    fn again(&mut self, machine: &mut Machine, cache: &mut ShapeCache) {
        let mut lines = self.take_empty_lines();
        let mut bottom = 0.0;
        let mut start = Some(0);
        while let Some(at) = start {
            start = self.paragraph_into(machine, cache, at, &mut bottom, &mut lines);
        }
        self.store_lines(lines);
        self.update_content_width();
        machine.units.rest();
    }

    /// Lays out the paragraph at `start` into `out`, advancing `bottom`. O(its bytes).
    fn paragraph_into(
        &mut self,
        machine: &mut Machine,
        cache: &mut ShapeCache,
        start: usize,
        bottom: &mut f64,
        out: &mut Vec<Break>,
    ) -> Option<usize> {
        let count = out.len();
        let saved_bottom = *bottom;
        let limit = if self.max_width.is_finite() {
            units(self.max_width.into())
        } else {
            i64::MAX
        };
        let mut state = Node::first(&self.prose.text[start..]);
        let mut at = start;
        let para_start = start as u32;
        loop {
            let is_last = self
                .prose
                .flow
                .most
                .is_some_and(|most| out.len() + 1 >= most);
            let mut found = machine.line(&self.prose.road(), para_start, at, state, limit);
            if is_last && found.is_ok_and(|found| (found.0.end as usize) < self.prose.text.len()) {
                self.prose.make_mut().cut(machine, start, at);
                found = match self.prose.turns_later(start) {
                    true => Err(Unmarked),
                    false => machine
                        .last_line(&self.prose.road(), para_start, at, state, limit)
                        .map(|line| (line, state)),
                };
            }
            let Ok((mut line, next)) = found else {
                // With its marks it begins anew.
                self.prose.make_mut().mark(machine, cache, start);
                out.truncate(count);
                *bottom = saved_bottom;
                (state, at) = (Node::first(&self.prose.text[start..]), start);
                continue;
            };
            if !self.max_width.is_finite() && self.prose.road().is_spaced(start) {
                // Beside each other on the line stand others than in the text.
                let row = machine.row(&self.prose.road(), &line, None).expect(MARKED);
                line.width = line.width.max(row.width - row.hang);
            }
            *bottom += f64::from(height(self.prose.metrics(&line)));
            line.bottom = *bottom;
            out.push(line);
            (at, state) = (line.end as usize, next);
            match line.then {
                Then::Nothing | Then::Cut => return None,
                _ if is_last => return None,
                Then::Paragraph => return Some(at),
                Then::Soft | Then::Hard => {}
            }
        }
    }

    pub fn truncated(&self) -> bool {
        self.lines.last().is_some_and(|line| line.then == Then::Cut)
    }

    pub fn line_count(&self) -> usize {
        self.lines.len()
    }

    fn bottom(&self) -> f64 {
        self.lines.last().map_or(0.0, |line| line.bottom)
    }

    pub fn height(&self) -> f32 {
        self.bottom() as f32
    }

    /// The width that lines are aligned in. O(1).
    pub fn width(&self) -> f32 {
        match self.max_width.is_finite() {
            true => self.max_width,
            false => self.content_width,
        }
    }

    /// All lines of the layout, in visual top-to-bottom order. O(1) to start; O(bytes) per line.
    pub fn lines(&self) -> impl Iterator<Item = Line<'_>> {
        let width = self.width();
        (0..self.lines.len()).map(move |nr| self.line_at_index(nr, width))
    }

    /// The lines from the one at the height `y` on. O(log lines), and O(bytes) for each.
    pub fn lines_from(&self, y: f32) -> impl Iterator<Item = Line<'_>> {
        let width = self.width();
        let lines: &[Break] = &self.lines;
        let first = line_at_slice(lines, self.mode, y);
        (first..lines.len()).map(move |nr| self.line_at_index(nr, width))
    }

    /// The line at the height `y`, or the nearest one, which for no number is the last. O(log lines).
    fn line_at(&self, y: f32) -> usize {
        line_at_slice(&self.lines, self.mode, y)
    }

    /// Whether the line `nr` is to be as wide as the layout.
    fn fill(&self, nr: usize) -> Option<i64> {
        let fills = self.align == Align::Justify
            && self.max_width.is_finite()
            && self.lines[nr].then == Then::Soft;
        fills.then(|| units(self.max_width.into()))
    }

    /// The line `nr`. Plain lines with known hang defer glyph construction until [`Line::runs`]
    /// or another glyph-reading method is called. O(1) when deferred, else O(bytes).
    fn line_at_index(&self, nr: usize, layout_width: f32) -> Line<'_> {
        let (line, prose) = (&self.lines[nr], &*self.prose);
        let fill = self.fill(nr);
        let road = prose.road();
        let base = road.base(line.start as usize);
        let back = base % 2 == 1;
        let spaced = road.is_spaced(line.start as usize);
        let plain_spans = prose.spans.len() == 1 && prose.spans[0].1.style.inline_box.is_none()
            || prose.no_paint_splits && prose.frames.is_empty();
        let can_fast = fill.is_none()
            && line.then != Then::Cut
            && plain_spans
            && (!spaced || prose.spans.len() == 1 && !back);
        let (indent_u, width_u, hang_u, shared, body) =
            if can_fast && !spaced && line.hang != i64::MIN {
                let indent_u = road.indent(line.start as usize);
                let hang_u = line.hang;
                let width_u = line.width + hang_u;
                (
                    indent_u,
                    width_u,
                    hang_u,
                    self.line_bodies.as_deref().map(|b| (b, nr)),
                    OnceLock::new(),
                )
            } else if let Some(bodies) = self.line_bodies.as_deref()
                && let Some(cached) = bodies.cells.get(nr).and_then(OnceLock::get)
            {
                (
                    cached.indent_u,
                    cached.width_u,
                    cached.hang_u,
                    Some((bodies, nr)),
                    OnceLock::new(),
                )
            } else {
                let mut machine = self.machine.lock().unwrap_or_else(|e| e.into_inner());
                let (indent_u, width_u, hang_u, built) = build_line_body(
                    &mut machine,
                    prose,
                    &road,
                    line,
                    fill,
                    base,
                    can_fast,
                    spaced,
                );
                drop(machine);
                match self.line_bodies.as_deref() {
                    Some(bodies) => match bodies.try_store(
                        nr,
                        CachedLineBody {
                            indent_u,
                            width_u,
                            hang_u,
                            body: built,
                        },
                    ) {
                        Ok(()) => (
                            indent_u,
                            width_u,
                            hang_u,
                            Some((bodies, nr)),
                            OnceLock::new(),
                        ),
                        Err(entry) => {
                            let cell = OnceLock::new();
                            let _ = cell.set(entry.body);
                            (indent_u, width_u, hang_u, None, cell)
                        }
                    },
                    None => {
                        let cell = OnceLock::new();
                        let _ = cell.set(built);
                        (indent_u, width_u, hang_u, None, cell)
                    }
                }
            };
        let [ascent, descent, line_gap] = prose.metrics(line);
        let above = nr
            .checked_sub(1)
            .map_or(0.0, |last| self.lines[last].bottom);
        let top = if self.mode == WritingMode::VerticalLr {
            self.bottom() - line.bottom
        } else {
            above
        };
        let range = line.start as usize..if line.then == Then::Cut {
            prose.text.len()
        } else {
            line.end as usize
        };
        let px = |its: i64| (its as f64 / UNIT) as f32;
        let (indent, width, hang) = (px(indent_u), px(width_u - indent_u), px(hang_u));
        let x = aligned(self.align, back, layout_width - indent, width - hang, hang)
            + if back { 0.0 } else { indent };
        let edge = if back {
            f64::from(x) + (width_u as f64) / UNIT
        } else {
            f64::from(x) - indent_u as f64 / UNIT
        };
        Line {
            level: base,
            top: top as f32,
            baseline: (top + f64::from(line_gap) / 2.0 + f64::from(ascent)) as f32,
            ascent,
            descent,
            line_gap,
            baselines: if range.is_empty() {
                prose.after().baselines
            } else {
                self.baselines(line.para_start as usize)
            },
            x,
            width,
            hard_break: line.then != Then::Soft,
            bottom: (top + f64::from(height([ascent, descent, line_gap]))) as f32,
            content: fill.map_or(needed(line.width), |_| {
                needed(line.width.max(width_u - hang_u))
            }),
            range,
            edge,
            prose,
            break_line: *line,
            machine: &self.machine,
            fill,
            shared,
            body,
        }
    }

    /// Cached baselines for paragraph starting at `start`. O(1) on single-span unmarked layouts.
    fn baselines(&self, start: usize) -> Baselines {
        let prose = &*self.prose;
        if let Ok(nr) = prose.frames.binary_search_by_key(&start, |its| its.0) {
            return prose.frames[nr].1.baselines;
        }
        let script = Node::first(&prose.text[start..]).script;
        if prose.spans.len() == 1 {
            let slot = self
                .line_bodies
                .as_deref()
                .map_or(&self.first_baselines, |b| &b.first_baselines);
            let &(cached_script, baselines) = slot.get_or_init(|| {
                let styled = &prose.spans[0].1;
                (
                    script,
                    ScriptMetrics::new(styled.faces.first.as_ref(), script, styled).baselines,
                )
            });
            if cached_script == script {
                return baselines;
            }
        }
        let styled = &prose.spans[prose.span_at(start)].1;
        ScriptMetrics::new(styled.faces.first.as_ref(), script, styled).baselines
    }

    /// Builds a [`HitEntry`] for line `nr`, using the direct ASCII fast path when eligible. O(bytes).
    fn build_hit_entry(&self, nr: usize) -> HitEntry {
        let mut machine = self.machine.lock().unwrap_or_else(|e| e.into_inner());
        let (line, prose) = (&self.lines[nr], &self.prose);
        let fill = self.fill(nr);
        let road = prose.road();
        let base = road.base(line.start as usize);
        let [ascent, descent, line_gap] = prose.metrics(line);
        let above = nr
            .checked_sub(1)
            .map_or(0.0, |last| self.lines[last].bottom);
        let top = if self.mode == WritingMode::VerticalLr {
            self.bottom() - line.bottom
        } else {
            above
        };
        let baseline = (top + f64::from(line_gap) / 2.0 + f64::from(ascent)) as f32;
        let px = |its: i64| (its as f64 / UNIT) as f32;
        if fill.is_none()
            && !road.is_spaced(line.start as usize)
            && line.then != Then::Cut
            && base == 0
            && prose.spans.len() == 1
            && prose.spans[0].1.style.inline_box.is_none()
            && prose.text.as_bytes()[line.start as usize..line.end as usize]
                .iter()
                .all(|&b| (0x20..=0x7e).contains(&b) || b == b'\n' || b == b'\r')
        {
            let mut glyphs = Vec::new();
            let set = machine
                .steady(|m| {
                    glyphs.clear();
                    m.put(&road, line, false, &mut glyphs)
                })
                .expect(MARKED);
            if set.ascii_only {
                let bytes = (line.end - line.start).max(set.until);
                if let Some(hit_row) = HitRow::from_ascii_fast(
                    &glyphs, &set.parts, &road, bytes, set.until, set.indent, set.width,
                ) {
                    let text =
                        &prose.text[line.start as usize..line.start as usize + set.until as usize];
                    let tail = text.trim_end_matches(' ').len() as u32;
                    let mut hang_u = 0i64;
                    if tail < set.until {
                        let scale = road.lays[usize::from(set.parts[0].lay)].scale;
                        for g in glyphs.iter().rev() {
                            if g.cluster >= tail {
                                hang_u += i64::from(g.advance) * scale;
                            } else {
                                break;
                            }
                        }
                    }
                    hang_u = hang_u.min(set.width);
                    let (indent, width, hang) =
                        (px(set.indent), px(set.width - set.indent), px(hang_u));
                    let x = aligned(self.align, false, self.width() - indent, width - hang, hang)
                        + indent;
                    let edge = f64::from(x) - set.indent as f64 / UNIT;
                    return HitEntry {
                        nr,
                        row: hit_row,
                        edge,
                        baseline,
                        ascent,
                        descent,
                    };
                }
            }
        }
        let row = machine.row(&road, line, fill).expect(MARKED);
        let (indent, width, hang) = (px(row.indent), px(row.width - row.indent), px(row.hang));
        let x = aligned(
            self.align,
            row.back,
            self.width() - indent,
            width - hang,
            hang,
        ) + if row.back { 0.0 } else { indent };
        let edge = if row.back {
            f64::from(x) + (row.width as f64) / UNIT
        } else {
            f64::from(x) - row.indent as f64 / UNIT
        };
        HitEntry {
            nr,
            row: HitRow::from_row(&row),
            edge,
            baseline,
            ascent,
            descent,
        }
    }

    /// Zero-allocation check returning `(indent_u, edge, lay)` when `nr` is eligible for
    /// streaming single-leg LTR hit/caret queries. O(log marks).
    fn stream_setup(&self, nr: usize) -> Option<(i64, f64, &Lay)> {
        let line = &self.lines[nr];
        if self.fill(nr).is_some() || line.hang == i64::MIN || line.then == Then::Cut {
            return None;
        }
        let prose = &self.prose;
        if prose.spans.len() != 1 || prose.spans[0].1.style.inline_box.is_some() {
            return None;
        }
        let start = line.start as usize;
        let end = line.end as usize;
        let road = prose.road();
        let leg = road.leg(start);
        let mark = road.marks[leg.mark - 1];
        if mark.base != 0 || mark.level != 0 || leg.until < end || leg.kind != Kind::Text {
            return None;
        }
        let lay = &prose.lays[usize::from(leg.lay)];
        if lay.back
            || lay.scale <= 0
            || lay.way & (way::SPACED | way::MUTE) != 0
            || lay.way & (way::MARKED | way::MIXED) == way::MIXED
        {
            return None;
        }
        let indent_u = road.indent(start);
        let hang_u = line.hang;
        let width_u = line.width.saturating_add(hang_u);
        let px = |its: i64| (its as f64 / UNIT) as f32;
        let (indent, width, hang) = (
            px(indent_u),
            px(width_u.saturating_sub(indent_u)),
            px(hang_u),
        );
        let x = aligned(self.align, false, self.width() - indent, width - hang, hang) + indent;
        let edge = f64::from(x) - indent_u as f64 / UNIT;
        Some((indent_u, edge, lay))
    }

    /// Streams cached units of line `nr` without allocating to answer `hit_test` at layout-x `x`.
    /// Returns `None` if any unit is uncached, complex, or non-single-grapheme. O(units to `x`).
    #[inline(never)]
    fn stream_hit_line(&self, nr: usize, x: f32) -> Option<u32> {
        let (indent_u, edge, lay) = self.stream_setup(nr)?;
        let line = &self.lines[nr];
        let target = units(f64::from(x) - edge);
        let mut machine = self.machine.lock().unwrap_or_else(|e| e.into_inner());
        stream_hit_units(
            &mut machine.units,
            &self.prose.text,
            line,
            lay,
            indent_u,
            target,
        )
    }

    /// Streams cached units of line `nr` without allocating to answer `caret` at relative byte `rel`.
    /// Returns `None` if any unit is uncached, complex, or non-single-grapheme. O(units to `rel`).
    #[inline(never)]
    fn stream_caret_line(&self, nr: usize, rel: u32) -> Option<Caret> {
        let (indent_u, edge, lay) = self.stream_setup(nr)?;
        let line = &self.lines[nr];
        let (x, rtl) = if rel == 0 {
            (indent_u, false)
        } else {
            let mut machine = self.machine.lock().unwrap_or_else(|e| e.into_inner());
            stream_caret_units(
                &mut machine.units,
                &self.prose.text,
                line,
                lay,
                indent_u,
                rel,
            )?
        };
        let [ascent, descent, line_gap] = self.prose.metrics(line);
        let above = nr
            .checked_sub(1)
            .map_or(0.0, |last| self.lines[last].bottom);
        let top = if self.mode == WritingMode::VerticalLr {
            self.bottom() - line.bottom
        } else {
            above
        };
        let baseline = (top + f64::from(line_gap) / 2.0 + f64::from(ascent)) as f32;
        Some(Caret {
            primary: CaretRect {
                x: (edge + x as f64 / UNIT) as f32,
                top: baseline - ascent,
                height: ascent + descent,
                rtl,
            },
            secondary: None,
        })
    }

    /// Runs `f` on the cached [`HitEntry`] for line `nr`, populating the lazy cache on miss.
    fn with_hit_entry<R>(&self, nr: usize, f: impl FnOnce(&HitEntry) -> R) -> R {
        let cache_mutex = self
            .hit_cache
            .get_or_init(|| Mutex::new(HitCache::new(self.lines.len())));
        {
            let cache = cache_mutex.lock().unwrap_or_else(|e| e.into_inner());
            let slot = cache.slot(nr);
            if let Some(entry) = &cache.slots[slot]
                && entry.nr == nr
            {
                return f(entry);
            }
        }
        let built = self.build_hit_entry(nr);
        let out = f(&built);
        let mut cache = cache_mutex.lock().unwrap_or_else(|e| e.into_inner());
        let slot = cache.slot(nr);
        cache.slots[slot] = Some(built);
        out
    }

    /// The place between clusters that is nearest to a point. O(log lines + log clusters) cached,
    /// zero-alloc streaming O(log lines + units) on large layouts.
    pub fn hit_test(&self, x: f32, y: f32) -> Cursor {
        let nr = self.line_at(y);
        let line = &self.lines[nr];
        let hard_break = line.then != Then::Soft;
        let end = if line.then == Then::Cut {
            self.prose.text.len()
        } else {
            line.end as usize
        };
        let rel = if self.lines.len() > 128 {
            self.stream_hit_line(nr, x)
        } else {
            None
        };
        let offset = line.start as usize
            + rel.unwrap_or_else(|| {
                self.with_hit_entry(nr, |entry| entry.row.hit(units(f64::from(x) - entry.edge)))
            }) as usize;
        let up = offset == end && !hard_break;
        Cursor {
            offset,
            affinity: if up {
                Affinity::Upstream
            } else {
                Affinity::Downstream
            },
        }
    }

    /// The caret(s) for `cursor`. O(log lines + log clusters) cached, O(log lines) at LTR line starts,
    /// zero-alloc streaming O(log lines + units) on large layouts.
    pub fn caret(&self, cursor: Cursor) -> Caret {
        let at = cursor.offset.min(self.prose.text.len());
        let mut nr = self.lines.partition_point(|line| line.start as usize <= at) - 1;
        let before = nr.checked_sub(1).map(|last| self.lines[last].then);
        if cursor.affinity == Affinity::Upstream
            && self.lines[nr].start as usize == at
            && before == Some(Then::Soft)
        {
            nr -= 1;
        }
        let line = &self.lines[nr];
        // Zero-allocation fast path for line-start queries on plain start-aligned LTR lines (e.g. viewport anchors).
        if at == line.start as usize
            && line.hang != i64::MIN
            && self.fill(nr).is_none()
            && !self.prose.flow.vertical
            && self.prose.flow.indent == 0.0
            && matches!(self.align, Align::Start | Align::Justify | Align::Left)
        {
            let road = self.prose.road();
            if !road.is_spaced(at) && road.base(at) == 0 {
                let leg = road.leg(at);
                if leg.until >= line.end as usize
                    && road.level_of(&leg) == 0
                    && !road.lay(&leg).back
                {
                    let [ascent, descent, line_gap] = self.prose.metrics(line);
                    let above = nr
                        .checked_sub(1)
                        .map_or(0.0, |last| self.lines[last].bottom);
                    let baseline = (above + f64::from(line_gap) / 2.0 + f64::from(ascent)) as f32;
                    return Caret {
                        primary: CaretRect {
                            x: 0.0,
                            top: baseline - ascent,
                            height: ascent + descent,
                            rtl: false,
                        },
                        secondary: None,
                    };
                }
            }
        }
        let rel = (at - line.start as usize) as u32;
        if self.lines.len() > 128
            && let Some(caret) = self.stream_caret_line(nr, rel)
        {
            return caret;
        }
        self.with_hit_entry(nr, |entry| {
            let rect = |(x, rtl): (i64, bool)| CaretRect {
                x: (entry.edge + x as f64 / UNIT) as f32,
                top: entry.baseline - entry.ascent,
                height: entry.ascent + entry.descent,
                rtl,
            };
            let (first, other) = entry.row.caret(rel);
            let p = rect(first);
            Caret {
                primary: p,
                secondary: other.map(rect).filter(|o| (o.x - p.x).abs() > 1e-3),
            }
        })
    }

    pub fn to_page(&self, [x, y]: [f32; 2]) -> [f32; 2] {
        if self.mode == WritingMode::Horizontal {
            [x, y]
        } else {
            [self.height() - y, x]
        }
    }

    pub fn from_page(&self, [x, y]: [f32; 2]) -> [f32; 2] {
        if self.mode == WritingMode::Horizontal {
            [x, y]
        } else {
            [y, self.height() - x]
        }
    }

    #[cfg(test)]
    pub(super) fn lays_len(&self) -> usize {
        self.prose.lays.len()
    }

    #[cfg(test)]
    pub(super) fn frame_offsets(&self) -> Vec<usize> {
        self.prose.frames.iter().map(|&(at, _)| at).collect()
    }

    #[cfg(test)]
    pub(super) fn hit_entry_rows(&self, nr: usize) -> (HitRow, HitRow, f64) {
        let entry = self.build_hit_entry(nr);
        let line = &self.lines[nr];
        let mut machine = self.machine.lock().unwrap_or_else(|e| e.into_inner());
        let row = machine
            .row(&self.prose.road(), line, self.fill(nr))
            .expect(MARKED);
        let full = HitRow::from_row(&row);
        (entry.row, full, entry.edge)
    }

    #[cfg(test)]
    pub(super) fn line_by_index(&self, nr: usize) -> Line<'_> {
        self.line_at_index(nr, self.width())
    }

    #[cfg(test)]
    pub(super) fn stream_overflow_probe(&self, nr: usize) {
        let (indent_u, _edge, lay) = self
            .stream_setup(nr)
            .expect("overflow probe line must be stream-eligible");
        let line = &self.lines[nr];
        let mut machine = self.machine.lock().unwrap_or_else(|e| e.into_inner());
        let saved: Vec<_> = machine
            .units
            .units
            .iter()
            .map(|u| (u.advance, u.tail))
            .collect();
        for u in &mut machine.units.units {
            u.advance = i32::MAX;
        }
        let _ = stream_hit_units(
            &mut machine.units,
            &self.prose.text,
            line,
            lay,
            indent_u,
            i64::MAX / 2,
        );
        let _ = stream_caret_units(
            &mut machine.units,
            &self.prose.text,
            line,
            lay,
            indent_u,
            (line.end - line.start).saturating_sub(1),
        );
        for (u, (adv, tail)) in machine.units.units.iter_mut().zip(saved) {
            u.advance = adv;
            u.tail = tail;
        }
    }

    /// Probes that `stream_hit_units` and `stream_caret_units` reject a cached unit carrying
    /// [`UNIT_NEGATIVE_ADVANCE`], even when its total advance is non-negative.
    #[cfg(test)]
    pub(super) fn stream_negative_advance_probe(&self, nr: usize) -> (bool, bool) {
        let (indent_u, _edge, lay) = self
            .stream_setup(nr)
            .expect("negative-advance probe line must be stream-eligible");
        let line = &self.lines[nr];
        let mut machine = self.machine.lock().unwrap_or_else(|e| e.into_inner());
        let saved: Vec<u8> = machine.units.units.iter().map(|u| u.flags).collect();
        for u in &mut machine.units.units {
            u.flags |= UNIT_NEGATIVE_ADVANCE;
        }
        let hit_res = stream_hit_units(
            &mut machine.units,
            &self.prose.text,
            line,
            lay,
            indent_u,
            indent_u,
        );
        let caret_res = stream_caret_units(
            &mut machine.units,
            &self.prose.text,
            line,
            lay,
            indent_u,
            1.min(line.end - line.start),
        );
        for (u, flags) in machine.units.units.iter_mut().zip(saved) {
            u.flags = flags;
        }
        (hit_res.is_none(), caret_res.is_none())
    }

    #[cfg(test)]
    pub(super) fn is_shared(&self) -> bool {
        matches!(self.prose, CowArc::Shared(_))
    }

    #[cfg(test)]
    pub(super) fn shared_ptrs(&self) -> (Option<usize>, Option<usize>, Option<usize>) {
        fn addr<T>(c: &CowArc<T>) -> Option<usize> {
            match c {
                CowArc::Owned(_) => None,
                CowArc::Shared(arc) => Some(Arc::as_ptr(arc).addr()),
            }
        }
        (
            addr(&self.prose),
            addr(&self.lines),
            self.line_bodies.as_ref().map(|b| Arc::as_ptr(b).addr()),
        )
    }

    #[cfg(test)]
    pub(super) fn line_bodies_usage(&self) -> Option<(usize, usize)> {
        self.line_bodies
            .as_deref()
            .map(|b| (b.used.load(Ordering::Acquire), b.limit))
    }

    #[cfg(test)]
    pub(super) fn line_body_cached(&self, nr: usize) -> bool {
        self.line_bodies
            .as_deref()
            .is_some_and(|b| b.cells.get(nr).and_then(OnceLock::get).is_some())
    }

    /// Probes `LineBodies::try_store` budget enforcement directly with a tiny limit.
    #[cfg(test)]
    pub(super) fn line_bodies_budget_probe(&self) -> (usize, usize, bool, bool) {
        let line = self.line_by_index(0);
        let first_body = line.body().clone();
        let cost = first_body.heap_bytes();
        let bodies = LineBodies {
            cells: (0..2).map(|_| OnceLock::new()).collect(),
            first_baselines: OnceLock::new(),
            used: AtomicUsize::new(0),
            limit: cost,
        };
        let stored_first = bodies
            .try_store(
                0,
                CachedLineBody {
                    indent_u: 0,
                    width_u: 0,
                    hang_u: 0,
                    body: first_body.clone(),
                },
            )
            .is_ok();
        let stored_second = bodies
            .try_store(
                1,
                CachedLineBody {
                    indent_u: 0,
                    width_u: 0,
                    hang_u: 0,
                    body: first_body,
                },
            )
            .is_ok();
        (
            bodies.used.load(Ordering::Acquire),
            bodies.limit,
            stored_first,
            stored_second,
        )
    }

    /// Verifies `rebreak_para_soa`'s non-monotone fallback against linear breaking on a synthetic
    /// paragraph containing a negative atom advance.
    #[cfg(test)]
    pub(super) fn rebreak_non_monotone_probe(&mut self, limit: i64) -> Vec<(u32, u32, i64)> {
        let para = ParaAtoms {
            start: 0,
            end: 6,
            atoms: Some(0..4),
            kern_start: Some(0),
            start_state: Node::first("a b c "),
            scale: 1,
            indent: 0,
            line_height: 10.0,
            then: Then::Nothing,
            plain_hang: true,
            monotone: false,
            has_hang: true,
            total_content_fu: 5,
        };
        let rc = RebreakCache {
            end: vec![2, 4, 5, 6],
            px: vec![10, 5, 11, 16],
            hang: vec![2, 0, 0, 1],
            kern: vec![0, 0, 1, 0],
            node: vec![
                Node::first("b c "),
                Node::first("c "),
                Node::first(" "),
                Node::first(""),
            ],
            paras: Vec::new(),
        };
        let mut lines = Vec::new();
        assert!(Self::rebreak_para_soa(&para, &rc, 0..4, limit, &mut lines));
        let out = lines.iter().map(|l| (l.start, l.end, l.width)).collect();
        self.lines = CowArc::Owned(lines);
        out
    }
}

impl fmt::Debug for ParagraphLayout {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.debug_struct("ParagraphLayout")
            .field("lines", &self.lines.len())
            .field("width", &self.width())
            .field("height", &self.height())
            .field("truncated", &self.truncated())
            .finish()
    }
}

impl PartialEq for ParagraphLayout {
    fn eq(&self, other: &ParagraphLayout) -> bool {
        self.mode == other.mode
            && self.lines().eq(other.lines())
            && self.width() == other.width()
            && self.height() == other.height()
            && self.truncated() == other.truncated()
    }
}

const MARKED: &str = "a paragraph that was laid out has the marks that it needs";

fn height([ascent, descent, line_gap]: [f32; 3]) -> f32 {
    on_grid(ascent + descent + line_gap)
}

/// The line index in `lines` at height `y`, or the last line for non-finite/past-end `y`.
/// O(log lines).
fn line_at_slice(lines: &[Break], mode: WritingMode, y: f32) -> usize {
    use std::cmp::Ordering;
    let bottom = lines.last().map_or(0.0, |line| line.bottom);
    let above = |line: &Break| match mode {
        WritingMode::VerticalLr => !matches!(
            ((bottom - line.bottom) as f32).partial_cmp(&y),
            Some(Ordering::Less | Ordering::Equal)
        ),
        _ => !matches!(
            (line.bottom as f32).partial_cmp(&y),
            Some(Ordering::Greater)
        ),
    };
    lines.partition_point(above).min(lines.len() - 1)
}

/// Returns the first index `m` in `start..px.len()` with `px[m] > goal`, or `px.len()` if none,
/// assuming `px[start..]` is monotonically non-decreasing. Uses `hint` for exponential galloping.
/// O(log(m - start)).
#[inline]
pub(super) fn first_over_hint(px: &[i32], start: usize, goal: i64, hint: usize) -> usize {
    let n = px.len();
    if start >= n {
        return n;
    }
    if i64::from(px[start]) > goal {
        return start;
    }
    if i64::from(px[n - 1]) <= goal {
        return n;
    }
    let (mut lo, mut hi) = if hint > 0 {
        let probe = start.saturating_add(hint).min(n - 1);
        if i64::from(px[probe]) <= goal {
            let mut l = probe;
            let mut step = 1usize;
            let mut h = l.saturating_add(step).min(n - 1);
            while i64::from(px[h]) <= goal {
                l = h;
                if h == n - 1 {
                    return n;
                }
                step = step.saturating_mul(2);
                h = l.saturating_add(step).min(n - 1);
            }
            (l, h)
        } else {
            let mut h = probe;
            let mut step = 1usize;
            let mut l = h.saturating_sub(step).max(start);
            while i64::from(px[l]) > goal {
                h = l;
                step = step.saturating_mul(2);
                l = h.saturating_sub(step).max(start);
            }
            (l, h)
        }
    } else {
        let mut l = start;
        let mut step = 1usize;
        let mut h = l.saturating_add(step).min(n - 1);
        while i64::from(px[h]) <= goal {
            l = h;
            step = step.saturating_mul(2);
            h = l.saturating_add(step).min(n - 1);
        }
        (l, h)
    };
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        if i64::from(px[mid]) <= goal {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    hi
}

/// What a line needs that is as wide: no less.
fn needed(width: i64) -> f32 {
    let (exact, near) = (width as f64 / UNIT, (width as f64 / UNIT) as f32);
    if f64::from(near) < exact {
        near.next_up()
    } else {
        near
    }
}

/// Where a line begins from the left that has `content` in it, and `hang` at the end of its direction.
fn aligned(align: Align, back: bool, width: f32, content: f32, hang: f32) -> f32 {
    let left = if back { hang } else { 0.0 };
    let (to_left, to_right) = (-left, width - content - left);
    let [start, end] = if back {
        [to_right, to_left]
    } else {
        [to_left, to_right]
    };
    match align {
        _ if content > width => start,
        Align::Start | Align::Justify => start,
        Align::End => end,
        Align::Left => to_left,
        Align::Right => to_right,
        Align::Center => (width - content) / 2.0 - left,
    }
}

/// Fetches the next cached standalone LTR unit starting at `at` within `line_end`.
/// Returns `None` at a break character, script switch, whole-run voice, cache miss, or complex unit.
/// O(bytes in unit).
#[inline]
#[allow(clippy::too_many_arguments)]
fn next_stream_unit(
    units: &mut Units,
    text: &str,
    line_end: usize,
    at: usize,
    script: Script,
    voice: u16,
    prev: Option<u32>,
) -> Option<(u32, usize, [i32; 2])> {
    let bytes = text.as_bytes();
    let b0 = bytes[at];
    let unit_script = if b0 < 0x80 {
        if matches!(b0, b'\n' | b'\r' | 0x0b | 0x0c | 0x1c..=0x1e) {
            return None;
        }
        if b0.is_ascii_alphabetic() {
            Script::Latin
        } else {
            script
        }
    } else {
        let (place, _) = Place::read(bytes, at)?;
        if is_break(place) {
            return None;
        }
        own_script(place).unwrap_or(script)
    };
    if unit_script != script {
        return None;
    }
    let v = voice;
    if units.is_whole(v) {
        return None;
    }
    let u_end = if (0x21..=0x7E).contains(&b0) {
        let mut p = at + 1;
        while p < line_end {
            let b = bytes[p];
            if !(0x21..=0x7E).contains(&b) {
                break;
            }
            p += 1;
        }
        if p < line_end
            && bytes[p] == b' '
            && (p + 1 == line_end || (0x21..=0x7E).contains(&bytes[p + 1]))
        {
            p + 1
        } else {
            unit_end(text, at, line_end)?
        }
    } else {
        unit_end(text, at, line_end)?
    };
    let left = if prev.is_some() {
        MID
    } else {
        units.left(v, text, at)
    };
    let right = if u_end == line_end {
        units.right(v, text, u_end, true)
    } else if joins(script) {
        return None;
    } else {
        ANY
    };
    let nr = units.find(v, [left, right], &text[at..u_end])?;
    let unit = &units.units[nr as usize];
    if unit.state != State::Shaped
        || unit.flags & (UNIT_SINGLE_SCRIPT | UNIT_SINGLE_GRAPHEME | UNIT_NEGATIVE_ADVANCE)
            != (UNIT_SINGLE_SCRIPT | UNIT_SINGLE_GRAPHEME)
    {
        return None;
    }
    let sums = match prev {
        Some(p) if units.units[p as usize].tail != Tail::None => units.sum(p, nr)?,
        _ => [0, 0],
    };
    Some((nr, u_end, sums))
}

/// Counts visible single-char grapheme clusters in `s` (for non-ASCII ligature splitting). O(bytes).
#[inline]
fn count_chars(s: &str, ascii: bool) -> u32 {
    if ascii {
        s.len() as u32
    } else {
        s.chars().count() as u32
    }
}

/// Byte offset of the `k`-th character (`0..chars`) in `s`. O(k).
#[inline]
fn char_offset(s: &str, ascii: bool, k: u32) -> usize {
    if ascii {
        k as usize
    } else {
        s.char_indices().nth(k as usize).map_or(s.len(), |(i, _)| i)
    }
}

/// Returns GDEF ligature carets for cluster `c` occupying `glyphs[start_gi..end_gi]` within an LTR
/// unit whose first glyph has extra advance `head_next`. Uses saturating `i64` arithmetic.
/// O(glyphs in cluster).
#[allow(clippy::too_many_arguments)]
fn unit_gdef_carets(
    units: &Units,
    glyphs: &[super::units::Glyph],
    lay: &Lay,
    start_gi: usize,
    end_gi: usize,
    span: u32,
    first_gid: u16,
    first_x_rel: i64,
    head_next: i32,
    scale: i64,
    w: i64,
) -> Option<(i64, Vec<f32>)> {
    if start_gi == 0 && end_gi == 1 {
        ascii_gdef_carets(
            lay,
            (span - 1) as usize,
            std::iter::once((first_gid, first_x_rel)),
            0,
            w,
        )
    } else {
        let mut local_pen = if start_gi == 0 {
            i64::from(head_next).saturating_mul(scale)
        } else {
            0
        };
        let iter = glyphs[start_gi..end_gi].iter().map(|&g| {
            let (id, _, a, xo, _) = units.unpack_glyph(g);
            let gx = local_pen.saturating_add(i64::from(xo).saturating_mul(scale));
            local_pen = local_pen.saturating_add(i64::from(a).saturating_mul(scale));
            (id, gx)
        });
        ascii_gdef_carets(lay, (span - 1) as usize, iter, 0, w)
    }
}

/// Returns `true` when `prev` is `None` or its final glyph cluster has strictly positive advance.
/// O(glyphs in final cluster).
fn final_cluster_positive(units: &Units, prev: Option<u32>, prev_head_next: i32) -> bool {
    let Some(p) = prev else {
        return true;
    };
    let u = &units.units[p as usize];
    let gs = &units.glyphs[u.glyphs[0] as usize..u.glyphs[1] as usize];
    let Some(&last_g) = gs.last() else {
        return false;
    };
    let last_c = units.glyph_cluster(last_g);
    let mut adv = 0i64;
    for (idx, &g) in gs.iter().enumerate().rev() {
        if units.glyph_cluster(g) != last_c {
            break;
        }
        adv = adv.saturating_add(i64::from(units.glyph_advance(g)));
        if idx == 0 {
            adv = adv.saturating_add(i64::from(prev_head_next));
        }
    }
    adv > 0
}

/// Finds the nearest cluster boundary to `target` inside a single cached LTR unit whose clusters
/// start at `pen_start` with `head_next` and `tail_own` kerning adjustments. O(glyphs in unit).
#[allow(clippy::too_many_arguments)]
fn unit_hit(
    units: &Units,
    text: &str,
    lay: &Lay,
    line_start: usize,
    unit_at: usize,
    unit_end: usize,
    unit_nr: u32,
    pen_start: i64,
    head_next: i32,
    tail_own: i32,
    target: i64,
) -> Option<u32> {
    let unit = &units.units[unit_nr as usize];
    let ascii = unit.flags & UNIT_ASCII != 0;
    let slice = &text[unit_at..unit_end];
    let u_len = (unit_end - unit_at) as u32;
    let rel_base = (unit_at - line_start) as u32;
    let scale = lay.scale;
    let range = unit.glyphs[0] as usize..unit.glyphs[1] as usize;
    let glyphs = &units.glyphs[range];
    let mut i = 0;
    let mut expected = 0u32;
    let mut pen = pen_start;
    let mut last_rel = rel_base;
    while i < glyphs.len() {
        let (gid, c, adv0, x_off0, _) = units.unpack_glyph(glyphs[i]);
        if c != expected {
            return None;
        }
        let head = if i == 0 { i64::from(head_next) } else { 0 };
        let mut adv = i64::from(adv0).saturating_add(head);
        let first_x_rel = pen
            .saturating_sub(pen_start)
            .saturating_add(head.saturating_add(i64::from(x_off0)).saturating_mul(scale));
        let first_gid = gid;
        let start_gi = i;
        i += 1;
        while i < glyphs.len() {
            let (_, nc, nadv, _, _) = units.unpack_glyph(glyphs[i]);
            if nc != c {
                break;
            }
            adv = adv.saturating_add(i64::from(nadv));
            i += 1;
        }
        let next_c = if i < glyphs.len() {
            units.glyph_cluster(glyphs[i]) as u32
        } else {
            adv = adv.saturating_add(i64::from(tail_own));
            u_len
        };
        if next_c > u_len || next_c <= c {
            return None;
        }
        let w = adv.saturating_mul(scale);
        if w < 0 {
            return None;
        }
        let end_x = pen.saturating_add(w);
        if end_x > target {
            let part = &slice[c as usize..next_c as usize];
            let span = count_chars(part, ascii);
            if span == 1 {
                let right = end_x.abs_diff(target) < target.abs_diff(pen);
                return Some(rel_base + if right { next_c } else { c });
            }
            // Ligature cluster: match `parted`'s exact GDEF carets or equal division.
            let gdef = unit_gdef_carets(
                units,
                glyphs,
                lay,
                start_gi,
                i,
                span,
                first_gid,
                first_x_rel,
                head_next,
                scale,
                w,
            );
            let mut cur_x = pen;
            let mut buf = Vec::new();
            let has_gdef = gdef.is_some();
            if has_gdef {
                ligature_ends_from_carets(gdef, scale, w, span, &mut buf);
            }
            for k in 0..span {
                let next_x = if k + 1 >= span {
                    end_x
                } else if has_gdef {
                    pen.saturating_add(buf[k as usize])
                } else {
                    pen.saturating_add(ligature_equal_end(w, span, k + 1))
                };
                if next_x > target || k + 1 == span {
                    let right = next_x.abs_diff(target) < target.abs_diff(cur_x);
                    let ch_idx = k + u32::from(right);
                    return Some(rel_base + c + char_offset(part, ascii, ch_idx) as u32);
                }
                cur_x = next_x;
            }
        }
        pen = end_x;
        expected = next_c;
        last_rel = rel_base + next_c;
    }
    (expected == u_len).then_some(last_rel)
}

/// Computes `(x, rtl)` for `rel` inside a single cached LTR unit whose clusters start at
/// `pen_start` with `head_next` and `tail_own` kerning adjustments. O(glyphs in unit).
#[allow(clippy::too_many_arguments)]
fn unit_caret(
    units: &Units,
    text: &str,
    lay: &Lay,
    unit_at: usize,
    unit_end: usize,
    unit_nr: u32,
    pen_start: i64,
    head_next: i32,
    tail_own: i32,
    rel_in_unit: u32,
) -> Option<(i64, bool)> {
    let unit = &units.units[unit_nr as usize];
    let ascii = unit.flags & UNIT_ASCII != 0;
    let slice = &text[unit_at..unit_end];
    let u_len = (unit_end - unit_at) as u32;
    let scale = lay.scale;
    let range = unit.glyphs[0] as usize..unit.glyphs[1] as usize;
    let glyphs = &units.glyphs[range];
    let mut i = 0;
    let mut expected = 0u32;
    let mut pen = pen_start;
    while i < glyphs.len() {
        let (gid, c, adv0, x_off0, _) = units.unpack_glyph(glyphs[i]);
        if c != expected {
            return None;
        }
        let head = if i == 0 { i64::from(head_next) } else { 0 };
        let mut adv = i64::from(adv0).saturating_add(head);
        let first_x_rel = pen
            .saturating_sub(pen_start)
            .saturating_add(head.saturating_add(i64::from(x_off0)).saturating_mul(scale));
        let first_gid = gid;
        let start_gi = i;
        i += 1;
        while i < glyphs.len() {
            let (_, nc, nadv, _, _) = units.unpack_glyph(glyphs[i]);
            if nc != c {
                break;
            }
            adv = adv.saturating_add(i64::from(nadv));
            i += 1;
        }
        let next_c = if i < glyphs.len() {
            units.glyph_cluster(glyphs[i]) as u32
        } else {
            adv = adv.saturating_add(i64::from(tail_own));
            u_len
        };
        if next_c > u_len || next_c <= c {
            return None;
        }
        let w = adv.saturating_mul(scale);
        if w < 0 {
            return None;
        }
        if rel_in_unit == c {
            return Some((pen, false));
        }
        if rel_in_unit < next_c {
            let part = &slice[c as usize..next_c as usize];
            let span = count_chars(part, ascii);
            if span == 1 {
                // Mid-character offset snaps to cluster start `c`.
                return Some((pen, false));
            }
            // Find which character inside the ligature holds `rel_in_unit - c`.
            let target_rel = (rel_in_unit - c) as usize;
            let k = if ascii {
                target_rel as u32
            } else {
                let mut idx = 0u32;
                for (byte_pos, _) in part.char_indices() {
                    if byte_pos > target_rel {
                        break;
                    }
                    idx += 1;
                }
                idx.saturating_sub(1)
            };
            if k == 0 {
                return Some((pen, false));
            }
            let gdef = unit_gdef_carets(
                units,
                glyphs,
                lay,
                start_gi,
                i,
                span,
                first_gid,
                first_x_rel,
                head_next,
                scale,
                w,
            );
            let off = if gdef.is_some() {
                let mut buf = Vec::with_capacity(span as usize);
                ligature_ends_from_carets(gdef, scale, w, span, &mut buf);
                buf[k as usize - 1]
            } else {
                ligature_equal_end(w, span, k)
            };
            return Some((pen.saturating_add(off), false));
        }
        pen = pen.saturating_add(w);
        expected = next_c;
    }
    (expected == u_len && rel_in_unit == u_len).then_some((pen, false))
}

/// Zero-alloc unit-level hit-test walk for a plain single-leg LTR line. O(units to `target`).
fn stream_hit_units(
    units: &mut Units,
    text: &str,
    line: &Break,
    lay: &Lay,
    indent_u: i64,
    target: i64,
) -> Option<u32> {
    let start = line.start as usize;
    let end = line.end as usize;
    if start >= end {
        return Some(0);
    }
    let script = line.state.script;
    let voice = units.voice(lay, script);
    let scale = lay.scale;
    let mut at = start;
    let mut pen = indent_u;
    let mut prev: Option<u32> = None;
    let mut prev_head_next = 0i32;
    let mut cached_next: Option<(u32, usize, [i32; 2])> = None;
    while at < end {
        let (nr, u_end, sums) = match cached_next.take() {
            Some(it) => it,
            None => match next_stream_unit(units, text, end, at, script, voice, prev) {
                Some(it) => it,
                None => {
                    // Only valid if we reached the trailing line break cleanly and the final cluster has >0 width.
                    let (place, _) = Place::read(text.as_bytes(), at)?;
                    if !is_break(place) || !final_cluster_positive(units, prev, prev_head_next) {
                        return None;
                    }
                    return Some((at - start) as u32);
                }
            },
        };
        let unit = &units.units[nr as usize];
        let adv = unit.advance;
        let has_tail = unit.tail != Tail::None;
        let pen_start = pen.saturating_add(i64::from(sums[0]).saturating_mul(scale));
        let unit_end_x =
            pen_start.saturating_add((i64::from(sums[1]) + i64::from(adv)).saturating_mul(scale));
        if adv < 0 || sums[0] < 0 || sums[1] < 0 {
            return None;
        }
        let mut tail_own = 0i32;
        let mut next_it = None;
        if has_tail && u_end < end {
            next_it = next_stream_unit(units, text, end, u_end, script, voice, Some(nr));
            if let Some(it) = next_it {
                tail_own = it.2[0];
            } else {
                let (place, _) = Place::read(text.as_bytes(), u_end)?;
                if !is_break(place) {
                    return None;
                }
            }
        }
        let effective_end_x = unit_end_x.saturating_add(i64::from(tail_own).saturating_mul(scale));
        if target < effective_end_x {
            return unit_hit(
                units, text, lay, start, at, u_end, nr, pen_start, sums[1], tail_own, target,
            );
        }
        cached_next = next_it;
        pen = unit_end_x;
        prev = Some(nr);
        prev_head_next = sums[1];
        at = u_end;
    }
    if !final_cluster_positive(units, prev, prev_head_next) {
        return None;
    }
    Some((end - start) as u32)
}

/// Zero-alloc unit-level caret walk for a plain single-leg LTR line. O(units to `rel`).
fn stream_caret_units(
    units: &mut Units,
    text: &str,
    line: &Break,
    lay: &Lay,
    indent_u: i64,
    rel: u32,
) -> Option<(i64, bool)> {
    let start = line.start as usize;
    let end = line.end as usize;
    if start >= end {
        return Some((indent_u, false));
    }
    let script = line.state.script;
    let voice = units.voice(lay, script);
    let scale = lay.scale;
    let mut at = start;
    let mut pen = indent_u;
    let mut prev: Option<u32> = None;
    let target_at = start + rel as usize;
    while at < end {
        let Some((nr, u_end, sums)) = next_stream_unit(units, text, end, at, script, voice, prev)
        else {
            let (place, _) = Place::read(text.as_bytes(), at)?;
            return is_break(place).then_some((pen, false));
        };
        let unit = &units.units[nr as usize];
        let adv = unit.advance;
        let has_tail = unit.tail != Tail::None;
        let pen_start = pen.saturating_add(i64::from(sums[0]).saturating_mul(scale));
        if target_at == at {
            return Some((pen_start, false));
        }
        if target_at < u_end {
            let mut tail_own = 0i32;
            if has_tail && u_end < end {
                if let Some(it) = next_stream_unit(units, text, end, u_end, script, voice, Some(nr))
                {
                    tail_own = it.2[0];
                } else {
                    let (place, _) = Place::read(text.as_bytes(), u_end)?;
                    if !is_break(place) {
                        return None;
                    }
                }
            }
            return unit_caret(
                units,
                text,
                lay,
                at,
                u_end,
                nr,
                pen_start,
                sums[1],
                tail_own,
                (target_at - at) as u32,
            );
        }
        pen = pen_start.saturating_add((i64::from(sums[1]) + i64::from(adv)).saturating_mul(scale));
        prev = Some(nr);
        at = u_end;
    }
    Some((pen, false))
}

/// Builds the [`LineBody`] of `line`, returning `(indent, width, hang, body)`. O(bytes of line).
#[allow(clippy::too_many_arguments)]
fn build_line_body(
    machine: &mut Machine,
    prose: &Prose,
    road: &Road,
    line: &Break,
    fill: Option<i64>,
    base: u8,
    can_fast: bool,
    spaced: bool,
) -> (i64, i64, i64, LineBody) {
    if can_fast {
        let mut glyphs = Vec::new();
        let mut set = machine
            .steady(|m| {
                glyphs.clear();
                m.put(road, line, false, &mut glyphs)
            })
            .expect(MARKED);
        if spaced {
            let text = &prose.text[line.start as usize..line.start as usize + set.until as usize];
            if set.ascii_only
                && set.parts.len() == 1
                && set.parts[0].kind == Kind::Text
                && !set.parts[0].back
                && set.parts[0].level == 0
                && glyphs.len() == text.len()
                && glyphs
                    .iter()
                    .enumerate()
                    .all(|(i, g)| g.cluster == i as u32)
            {
                let lay = &road.lays[usize::from(set.parts[0].lay)];
                let (scale, half) = (lay.scale, lay.half);
                let tail_at = text.trim_end_matches(' ').len();
                let n = glyphs.len();
                let mut pen = set.indent;
                let mut hang = 0i64;
                let wide = set.wide.as_deref().map(Vec::as_slice);
                for (i, g) in glyphs.iter_mut().enumerate() {
                    let left = if i > 0 { half } else { 0 };
                    let right = if i + 1 < n && i + 1 != tail_at {
                        half
                    } else {
                        0
                    };
                    let adv = i64::from(g.advance) * scale;
                    let off = i64::from(y_off_of(g, i, wide).1) * scale;
                    g.x = pen + left + off;
                    let cell_w = adv + left + right;
                    pen += cell_w;
                    if i >= tail_at {
                        hang += cell_w;
                    }
                }
                let width = pen;
                let hang = hang.min(width);
                set.parts[0].x = set.indent;
                set.parts[0].width = width - set.indent;
                return (
                    set.indent,
                    width,
                    hang,
                    LineBody::Fast(Arc::new(FastLine {
                        glyphs,
                        wide: set.wide,
                        parts: set.parts,
                        until: set.until,
                        hang,
                    })),
                );
            }
            let row = machine.row(road, line, fill).expect(MARKED);
            return (row.indent, row.width, row.hang, LineBody::Full(row.into()));
        }
        let fast_hang = if set.parts.iter().all(|p| p.kind == Kind::Text) {
            let text = &prose.text[line.start as usize..line.start as usize + set.until as usize];
            let all_base = set.parts.iter().all(|p| p.level == base);
            let tail_at = if set.single_graphemes && all_base {
                Some(
                    text.trim_end_matches(|c: char| {
                        c == ' ' || (!c.is_ascii() && is_space(c, Place::of(c).properties()))
                    })
                    .len(),
                )
            } else if all_base {
                // Snap every glyph's cluster to its grapheme cluster start within its part
                // and find where trailing hanging clusters begin, in one allocation-free pass.
                let mut last_content_end = 0usize;
                let mut ok = true;
                for part in &set.parts {
                    let p_start = part.at as usize;
                    let p_end = (part.until as usize).min(text.len());
                    let mut state = GRAPHEMES.start;
                    let mut g_start = part.at;
                    let mut gi = part.first;
                    let mut prev_cluster = part.at;
                    let mut cluster_hangs = true;
                    let mut seen_at_g_start = false;
                    for (rel, c) in text[p_start..p_end].char_indices() {
                        let at = p_start + rel;
                        let place = Place::of(c);
                        state = GRAPHEMES.step(state, Some(place.class()));
                        if rel > 0 && state.answers() & segment::BREAK != 0 {
                            if !cluster_hangs {
                                last_content_end = at;
                            }
                            g_start = at as u32;
                            cluster_hangs = true;
                            seen_at_g_start = false;
                        }
                        let props = place.properties();
                        if props.default_ignorable && is_default_ignorable(u32::from(c)) {
                            ok = false;
                            break;
                        }
                        cluster_hangs &= is_space(c, props) || is_break(place);
                        let next_at = (at + c.len_utf8()) as u32;
                        while gi < part.end {
                            let c_at = glyphs[gi].cluster;
                            if c_at < prev_cluster {
                                ok = false;
                                break;
                            }
                            if c_at >= next_at {
                                break;
                            }
                            if c_at == g_start {
                                seen_at_g_start = true;
                            } else if !seen_at_g_start {
                                ok = false;
                                break;
                            }
                            prev_cluster = c_at;
                            glyphs[gi].cluster = g_start;
                            gi += 1;
                        }
                        if !ok {
                            break;
                        }
                    }
                    if !cluster_hangs {
                        last_content_end = p_end;
                    }
                    if !ok || gi != part.end {
                        ok = false;
                        break;
                    }
                }
                ok.then_some(last_content_end)
            } else {
                None
            };
            match tail_at {
                None => None,
                Some(t) if t == text.len() => Some(0i64.min(set.width)),
                Some(t) => {
                    let tail = t as u32;
                    let tail_has_visible = text[t..].chars().any(|c| {
                        let props = Place::of(c).properties();
                        !(props.default_ignorable && is_default_ignorable(u32::from(c)))
                    });
                    if tail_has_visible && glyphs.last().is_some_and(|g| g.cluster < tail) {
                        None
                    } else {
                        let mut h = 0i64;
                        for g in glyphs.iter().rev() {
                            if g.cluster >= tail {
                                h += i64::from(g.advance) * road.lays[usize::from(g.lay)].scale;
                            } else {
                                break;
                            }
                        }
                        Some(h.min(set.width))
                    }
                }
            }
        } else {
            None
        };
        if let Some(hang) = fast_hang {
            set.arrange(road, base, &mut glyphs);
            return (
                set.indent,
                set.width,
                hang,
                LineBody::Fast(Arc::new(FastLine {
                    glyphs,
                    wide: set.wide,
                    parts: set.parts,
                    until: set.until,
                    hang,
                })),
            );
        }
    }
    let row = machine.row(road, line, fill).expect(MARKED);
    (row.indent, row.width, row.hang, LineBody::Full(row.into()))
}

impl<'a> Line<'a> {
    pub fn bottom(&self) -> f32 {
        self.bottom
    }

    pub fn height(&self) -> f32 {
        height([self.ascent, self.descent, self.line_gap])
    }

    pub fn content_width(&self) -> f32 {
        self.content
    }

    /// Materializes the placed glyphs of this line on first access. O(bytes) on first call, O(1) after.
    fn body(&self) -> &LineBody {
        if let Some((bodies, nr)) = self.shared
            && let Some(cached) = bodies.cells.get(nr).and_then(OnceLock::get)
        {
            return &cached.body;
        }
        if let Some(body) = self.body.get() {
            return body;
        }
        let mut machine = self.machine.lock().unwrap_or_else(|e| e.into_inner());
        let road = self.prose.road();
        let (indent_u, width_u, hang_u, built) = build_line_body(
            &mut machine,
            self.prose,
            &road,
            &self.break_line,
            self.fill,
            self.level,
            true,
            false,
        );
        drop(machine);
        debug_assert_eq!(
            hang_u,
            self.break_line.hang,
            "lazy hang mismatch on {:?} text={:?} then={:?}",
            self.range,
            &self.prose.text[self.range.clone()],
            self.break_line.then,
        );
        debug_assert_eq!(
            width_u,
            self.break_line.width + self.break_line.hang,
            "lazy width mismatch on {:?}",
            self.range
        );
        match self.shared {
            Some((bodies, nr)) => match bodies.try_store(
                nr,
                CachedLineBody {
                    indent_u,
                    width_u,
                    hang_u,
                    body: built,
                },
            ) {
                Ok(()) => &bodies.cells[nr].get().expect("just populated").body,
                Err(entry) => self.body.get_or_init(|| entry.body),
            },
            None => self.body.get_or_init(|| built),
        }
    }

    /// Where the separators begin that end it.
    #[cfg(test)]
    pub(super) fn content_end(&self) -> usize {
        let until = match self.body() {
            LineBody::Fast(fast) => fast.until,
            LineBody::Full(row) => row.until,
        };
        self.range.start + until as usize
    }

    /// Builds the full cluster row on demand when this line used the fast glyph path.
    fn row(&self) -> Arc<Row> {
        match self.body() {
            LineBody::Full(row) => row.clone(),
            LineBody::Fast(_) => {
                let mut machine = self.machine.lock().unwrap_or_else(|e| e.into_inner());
                machine
                    .row(&self.prose.road(), &self.break_line, self.fill)
                    .expect(MARKED)
                    .into()
            }
        }
    }

    /// Its clusters from left to right.
    pub(super) fn clusters(&self) -> impl Iterator<Item = Visual> + use<> {
        let (row, edge, start) = (self.row(), self.edge, self.range.start);
        let place = move |x: i64| (edge + x as f64 / UNIT) as f32;
        (0..row.cells.len()).map(move |nr| {
            let cell = &row.cells[nr];
            Visual {
                range: start + cell.at as usize..start + cell.end as usize,
                kind: cell.class,
                left: place(cell.x),
                right: place(cell.x + cell.width),
                rtl: cell.back,
            }
        })
    }

    /// The style of the cluster `nr`: that of its first character, or of the ligature's that it is a part of.
    fn style_of(&self, row: &Row, nr: usize) -> usize {
        let cells = &row.cells;
        let mut own = nr;
        while cells[own].inner {
            own = if cells[nr].back { own + 1 } else { own - 1 };
        }
        // An ellipsis has that of its line's start.
        let at = if cells[own].class == Class::Ellipsis {
            0
        } else {
            cells[own].at as usize
        };
        self.prose.span_at(self.range.start + at)
    }

    /// Its runs from left to right. O(parts) on plain lines, O(clusters × log spans) otherwise.
    pub fn runs(&self) -> impl Iterator<Item = GlyphRun<'a>> + use<'a> {
        match self.body() {
            LineBody::Fast(fast) => Runs::Fast {
                prose: self.prose,
                edge: self.edge,
                baseline: self.baseline,
                start: self.range.start,
                fast: fast.clone(),
                at: 0,
            },
            LineBody::Full(row) => {
                let mut runs: Vec<(Range<usize>, (u16, usize))> = Vec::new();
                for nr in 0..row.cells.len() {
                    let key = (row.cells[nr].part, self.style_of(row, nr));
                    match runs.last_mut() {
                        Some(last) if last.1 == key => last.0.end = nr + 1,
                        _ => runs.push((nr..nr + 1, key)),
                    }
                }
                Runs::Full {
                    prose: self.prose,
                    edge: self.edge,
                    baseline: self.baseline,
                    start: self.range.start,
                    row: row.clone(),
                    runs: runs.into_iter(),
                }
            }
        }
    }

    /// Its boxes from left to right. O(1) on boxless lines, O(clusters) otherwise.
    pub fn boxes(&self) -> impl Iterator<Item = PlacedBox<'a>> + use<'a> {
        let row = match self.body() {
            LineBody::Fast(_) => None,
            LineBody::Full(row) => Some(row.clone()),
        };
        let count = row.as_ref().map_or(0, |r| r.cells.len());
        let line = self.clone();
        (0..count).filter_map(move |nr| {
            let row = row.as_ref()?;
            let cell = &row.cells[nr];
            let part = &row.parts[usize::from(cell.part)];
            let style = &line.prose.spans[line.style_of(row, nr)].1.style;
            let boxed = part.kind == Kind::Box && cell.class != Class::Ellipsis;
            Some(PlacedBox {
                x: (line.edge + (cell.x + cell.lead) as f64 / UNIT) as f32,
                y: line.baseline - line.prose.lays[usize::from(part.lay)].shift,
                size: held(style).filter(|_| boxed)?,
                cluster: line.range.start + cell.at as usize,
                style,
            })
        })
    }
}

enum Runs<'a> {
    Fast {
        prose: &'a Prose,
        edge: f64,
        baseline: f32,
        start: usize,
        fast: Arc<FastLine>,
        at: usize,
    },
    Full {
        prose: &'a Prose,
        edge: f64,
        baseline: f32,
        start: usize,
        row: Arc<Row>,
        runs: std::vec::IntoIter<(Range<usize>, (u16, usize))>,
    },
}

impl<'a> Iterator for Runs<'a> {
    type Item = GlyphRun<'a>;

    fn next(&mut self) -> Option<GlyphRun<'a>> {
        match self {
            Runs::Fast {
                prose,
                edge,
                baseline,
                start,
                fast,
                at,
            } => {
                let single_span = prose.spans.len() == 1;
                while *at < fast.parts.len() {
                    let part = fast.parts[*at];
                    *at += 1;
                    if part.first >= part.end {
                        continue;
                    }
                    let lay = &prose.lays[usize::from(part.lay)];
                    let Some(face) = lay.instance.as_ref() else {
                        continue;
                    };
                    let span = if single_span {
                        0
                    } else {
                        prose.span_at(*start + part.at as usize)
                    };
                    let style = &prose.spans[span].1.style;
                    return Some(GlyphRun {
                        face,
                        size: pixels(style),
                        presentation: lay.presentation,
                        script: part.script,
                        style,
                        level: part.level,
                        turned: prose.flow.vertical && !lay.up,
                        source: RunSource::Fast(part),
                        edge: *edge,
                        baseline: *baseline - lay.shift,
                        start: *start,
                        body: LineBody::Fast(fast.clone()),
                    });
                }
                None
            }
            Runs::Full {
                prose,
                edge,
                baseline,
                start,
                row,
                runs,
            } => {
                for (cells, (part, span)) in runs.by_ref() {
                    let part = &row.parts[usize::from(part)];
                    let lay = &prose.lays[usize::from(part.lay)];
                    let draws = part.kind == Kind::Tab
                        || row.cells[cells.clone()]
                            .iter()
                            .any(|cell| cell.glyphs[0] < cell.glyphs[1]);
                    let style = &prose.spans[span].1.style;
                    let Some(face) = lay.instance.as_ref().filter(|_| draws) else {
                        continue;
                    };
                    return Some(GlyphRun {
                        face,
                        size: pixels(style),
                        presentation: lay.presentation,
                        script: part.script,
                        style,
                        level: part.level,
                        turned: prose.flow.vertical && !lay.up,
                        source: RunSource::Full(cells),
                        edge: *edge,
                        baseline: *baseline - lay.shift,
                        start: *start,
                        body: LineBody::Full(row.clone()),
                    });
                }
                None
            }
        }
    }
}

enum Glyphs {
    Fast {
        fast: Arc<FastLine>,
        at: usize,
        end: usize,
        back: bool,
        edge: f64,
        baseline: f32,
        scale: f32,
        start: usize,
    },
    Full {
        row: Arc<Row>,
        cells: Range<usize>,
        glyph_at: u32,
        glyph_end: u32,
        back: bool,
        cell_at: usize,
        edge: f64,
        baseline: f32,
        scale: f32,
        start: usize,
    },
}

impl Iterator for Glyphs {
    type Item = Glyph;

    #[inline]
    fn next(&mut self) -> Option<Glyph> {
        match self {
            Glyphs::Fast {
                fast,
                at,
                end,
                back,
                edge,
                baseline,
                scale,
                start,
            } => {
                if *at >= *end {
                    return None;
                }
                let idx = if *back {
                    *end -= 1;
                    *end
                } else {
                    let i = *at;
                    *at += 1;
                    i
                };
                let glyph = &fast.glyphs[idx];
                let y = y_off_of(glyph, idx, fast.wide.as_deref().map(Vec::as_slice)).0;
                Some(Glyph {
                    id: glyph.glyph,
                    x: (*edge + glyph.x as f64 / UNIT) as f32,
                    y: *baseline - y as f32 * *scale,
                    advance: glyph.advance as f32 * *scale,
                    cluster: *start + glyph.cluster as usize,
                })
            }
            Glyphs::Full {
                row,
                cells,
                glyph_at,
                glyph_end,
                back,
                cell_at,
                edge,
                baseline,
                scale,
                start,
            } => {
                while *glyph_at >= *glyph_end {
                    let nr = cells.next()?;
                    let cell = &row.cells[nr];
                    [*glyph_at, *glyph_end] = cell.glyphs;
                    *back = cell.back;
                    *cell_at = *start + cell.at as usize;
                }
                let idx = if *back {
                    *glyph_end -= 1;
                    *glyph_end as usize
                } else {
                    let i = *glyph_at as usize;
                    *glyph_at += 1;
                    i
                };
                let glyph = &row.glyphs[idx];
                let y = y_off_of(glyph, idx, row.wide.as_deref().map(Vec::as_slice)).0;
                Some(Glyph {
                    id: glyph.glyph,
                    x: (*edge + glyph.x as f64 / UNIT) as f32,
                    y: *baseline - y as f32 * *scale,
                    advance: glyph.advance as f32 * *scale,
                    cluster: *cell_at,
                })
            }
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        match self {
            Glyphs::Fast { at, end, .. } => {
                let n = end.saturating_sub(*at);
                (n, Some(n))
            }
            Glyphs::Full {
                glyph_at,
                glyph_end,
                ..
            } => ((*glyph_end - *glyph_at) as usize, None),
        }
    }
}

impl<'a> GlyphRun<'a> {
    pub fn x(&self) -> f32 {
        let x = match (&self.source, &self.body) {
            (RunSource::Fast(part), _) => part.x,
            (RunSource::Full(cells), LineBody::Full(row)) => row.cells[cells.start].x,
            _ => unreachable!(),
        };
        (self.edge + x as f64 / UNIT) as f32
    }

    pub fn width(&self) -> f32 {
        let width: i64 = match (&self.source, &self.body) {
            (RunSource::Fast(part), _) => part.width,
            (RunSource::Full(cells), LineBody::Full(row)) => {
                row.cells[cells.clone()].iter().map(|cell| cell.width).sum()
            }
            _ => unreachable!(),
        };
        (width as f64 / UNIT) as f32
    }

    /// Its glyphs from left to right. O(glyphs).
    pub fn glyphs(&self) -> impl Iterator<Item = Glyph> + use<'a> {
        let baseline = self.baseline;
        let scale = self.size / f32::from(self.face.face().units_per_em().max(1));
        match (&self.source, &self.body) {
            (RunSource::Fast(part), LineBody::Fast(fast)) => Glyphs::Fast {
                fast: fast.clone(),
                at: part.first,
                end: part.end,
                back: part.back,
                edge: self.edge,
                baseline,
                scale,
                start: self.start,
            },
            (RunSource::Full(cells), LineBody::Full(row)) => Glyphs::Full {
                row: row.clone(),
                cells: cells.clone(),
                glyph_at: 0,
                glyph_end: 0,
                back: false,
                cell_at: 0,
                edge: self.edge,
                baseline,
                scale,
                start: self.start,
            },
            _ => unreachable!(),
        }
    }

    pub fn len(&self) -> usize {
        match (&self.source, &self.body) {
            (RunSource::Fast(part), _) => part.end - part.first,
            (RunSource::Full(cells), LineBody::Full(row)) => row.cells[cells.clone()]
                .iter()
                .map(|cell| (cell.glyphs[1] - cell.glyphs[0]) as usize)
                .sum(),
            _ => unreachable!(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl fmt::Debug for GlyphRun<'_> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let mut its = f.debug_struct("GlyphRun");
        its.field("face", self.face)
            .field("size", &self.size)
            .field("script", &self.script)
            .field("level", &self.level);
        its.field("x", &self.x())
            .field("width", &self.width())
            .field("glyphs", &self.glyphs().collect::<Vec<_>>())
            .finish_non_exhaustive()
    }
}

impl fmt::Debug for Line<'_> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let mut its = f.debug_struct("Line");
        its.field("range", &self.range)
            .field("level", &self.level)
            .field("top", &self.top)
            .field("baseline", &self.baseline);
        its.field("x", &self.x)
            .field("width", &self.width)
            .field("runs", &self.runs().collect::<Vec<_>>())
            .finish_non_exhaustive()
    }
}

impl PartialEq for GlyphRun<'_> {
    fn eq(&self, other: &GlyphRun) -> bool {
        let what = |its: &GlyphRun| {
            (
                its.size,
                its.presentation,
                its.script,
                its.level,
                its.turned,
                its.x(),
                its.width(),
            )
        };
        what(self) == what(other)
            && self.face == other.face
            && self.style == other.style
            && self.glyphs().eq(other.glyphs())
    }
}

impl PartialEq for Line<'_> {
    fn eq(&self, other: &Line) -> bool {
        let meta = |its: &Line| match its.body() {
            LineBody::Fast(fast) => (fast.until, fast.hang),
            LineBody::Full(row) => (row.until, row.hang),
        };
        let edges = |its: &Line| {
            (
                [
                    its.top,
                    its.baseline,
                    its.ascent,
                    its.descent,
                    its.line_gap,
                    its.x,
                    its.width,
                    its.content,
                ],
                meta(its).1,
            )
        };
        let what = |its: &Line| (its.range.clone(), its.level, its.hard_break, meta(its).0);
        what(self) == what(other)
            && edges(self) == edges(other)
            && self.baselines == other.baselines
            && self.clusters().eq(other.clusters())
            && self.runs().eq(other.runs())
            && self.boxes().eq(other.boxes())
    }
}

impl Prose {
    /// The text as a walk reads it.
    pub(super) fn road(&self) -> Road<'_> {
        Road {
            text: &self.text,
            marks: &self.marks,
            lays: &self.lays,
            tabs: &self.tabs,
            indent: units(self.flow.indent.into()),
            rest: self.rest.as_ref(),
        }
    }

    /// How far a line reaches above its baseline and below it, and its gap: the most of all that
    /// is in it. O(marks in it).
    pub(super) fn metrics(&self, line: &Break) -> [f32; 3] {
        let lay = |lay: u16| self.lays[usize::from(lay)].metrics;
        let rest = self
            .rest
            .as_ref()
            .filter(|_| line.then == Then::Cut)
            .map(|rest| lay(rest.lay));
        if line.start == line.end {
            return rest.unwrap_or_else(|| self.empty());
        }
        let road = self.road();
        let mut leg = road.leg(line.start as usize);
        let most = |one: [f32; 3], other: [f32; 3]| [0, 1, 2].map(|at| one[at].max(other[at]));
        let mut own = lay(leg.lay);
        while leg.until < line.end as usize {
            road.pass(&mut leg);
            own = most(own, lay(leg.lay));
        }
        rest.map_or(own, |rest| most(own, rest))
    }

    /// The style of the byte `at`, by its number. O(log spans).
    pub fn span_at(&self, at: usize) -> usize {
        self.spans
            .partition_point(|its| its.0 <= at)
            .min(self.spans.len() - 1)
    }

    /// What the first face of the last style gives.
    fn after(&self) -> ScriptMetrics {
        self.spans
            .last()
            .map_or_else(ScriptMetrics::default, |its| ScriptMetrics::first(&its.1))
    }

    /// The metrics of the empty line that ends the text.
    fn empty(&self) -> [f32; 3] {
        let own = self.after();
        let orientation = if self.flow.vertical {
            Orientation::Turned
        } else {
            Orientation::Level
        };
        let metrics = own.on(&Frame::new(&own, None), orientation).metrics;
        self.flow
            .line_height
            .map_or(metrics, |height| about(metrics, height))
    }
}
