//! What shaping prepares once per face (`docs/design.md`, Shaping):
//! `GDEF`, the lookups of `GSUB` and `GPOS` with their subtables resolved
//! through extensions, each subtable and lookup with a coverage digest,
//! the `kern` and `morx` tables, and the plans built for the face, so a
//! shaping call reads them without parsing; and what shaping calls have
//! found in the face's tables, kept for later calls ([`Found`]). A
//! malformed `GSUB`, `GPOS`, or `GDEF` header leaves that table out for
//! the face, as does a `GSUB` or `GPOS` past what preparing it may read
//! ([`Budget`]); a malformed lookup has no subtables.

use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::tables::layout::{self, Gdef, Table, flag};
use crate::tables::{Font, Tag};

use super::plan::{Plan, PlanKey};

/// A set of glyph IDs that may have false positives: three 64-bit masks
/// of the IDs shifted by 0, 4, and 9 bits, as HarfBuzz's set digests
/// keep them, so a glyph or lookup that cannot match is skipped in O(1).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Digest {
    masks: [u64; 3],
}

const SHIFTS: [u32; 3] = [0, 4, 9];

impl Digest {
    pub const FULL: Digest = Digest {
        masks: [u64::MAX; 3],
    };

    pub fn add(&mut self, glyph: u16) {
        for (mask, shift) in self.masks.iter_mut().zip(SHIFTS) {
            *mask |= 1 << ((u32::from(glyph) >> shift) & 63);
        }
    }

    /// Adds the glyphs `first..=last`. O(1).
    pub fn add_range(&mut self, first: u16, last: u16) {
        for (mask, shift) in self.masks.iter_mut().zip(SHIFTS) {
            let (a, b) = (u32::from(first) >> shift, u32::from(last) >> shift);
            if b - a >= 63 {
                *mask = u64::MAX;
            } else {
                let (a, b) = (a & 63, b & 63);
                // Bits a..=b, wrapping past bit 63.
                let high = u64::MAX << a;
                let low = u64::MAX >> (63 - b);
                *mask |= if a <= b { high & low } else { high | low };
            }
        }
    }

    #[inline]
    pub fn may_have(&self, glyph: u16) -> bool {
        self.masks
            .iter()
            .zip(SHIFTS)
            .all(|(mask, shift)| mask & (1 << ((u32::from(glyph) >> shift) & 63)) != 0)
    }

    pub fn may_intersect(&self, other: &Digest) -> bool {
        self.masks.iter().zip(&other.masks).all(|(a, b)| a & b != 0)
    }

    /// Adds the glyphs of `other`. O(1).
    pub fn add_digest(&mut self, other: &Digest) {
        for (mask, other) in self.masks.iter_mut().zip(other.masks) {
            *mask |= other;
        }
    }
}

/// The widest span of glyph IDs a [`GlyphSet`] holds, 1 KiB of bits, and
/// the most coverage ranges a lookup gathers for one.
const SET_SPAN: usize = 8192;

/// The most bytes of [`GlyphSet`]s a prepared `GSUB` or `GPOS` keeps;
/// later lookups go without.
const SET_BYTES: usize = 64 * 1024;

/// What preparing a `GSUB` or `GPOS` may read, as HarfBuzz's sanitizer
/// bounds checking a table (`hb-sanitize.hh` at `6aa278829ef3`): fewer
/// than 16.384 subtables over all its lookups, a lookup listed twice
/// counted twice (`HB_SANITIZE_MAX_SUBTABLES`), and fewer bytes than 64
/// per byte of the table, at least 16.384 and at most 2³⁰ − 1
/// (`HB_SANITIZE_MAX_OPS_FACTOR`, `_MIN`, and `_MAX`), where HarfBuzz
/// counts the bytes of every array it checks, each subtable's coverages
/// among them, and this the bytes of the coverage arrays it reads. A
/// table past either is ignored for the face, as HarfBuzz rejects it, so
/// preparing one takes O(lookups + table bytes) time and at most 16.383
/// subtables' memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Budget {
    /// Subtables left to prepare.
    subtables: usize,
    /// Coverage bytes left to read.
    coverage: usize,
}

impl Budget {
    /// The budget of a table of `len` bytes.
    fn new(len: usize) -> Budget {
        Budget {
            subtables: 0x4000 - 1,
            coverage: len.saturating_mul(64).clamp(0x4000, 0x3FFF_FFFF),
        }
    }
}

/// A set of glyph IDs, a bit per glyph from the first.
#[derive(Clone, Debug, Default)]
pub struct GlyphSet {
    first: u16,
    bits: Box<[u64]>,
}

impl GlyphSet {
    /// The set of the glyphs of `ranges`, each first and last, which it
    /// sorts; `None` when they span more than [`SET_SPAN`] glyphs. O(r
    /// log r + span / 64) for r ranges.
    fn new(ranges: &mut [(u16, u16)]) -> Option<GlyphSet> {
        let (Some(first), Some(last)) = (
            ranges.iter().map(|&(first, _)| first).min(),
            ranges.iter().map(|&(_, last)| last).max(),
        ) else {
            return Some(GlyphSet::default());
        };
        let span = usize::from(last - first) + 1;
        if span > SET_SPAN {
            return None;
        }
        let mut bits = vec![0u64; span.div_ceil(64)].into_boxed_slice();
        // Sorted, overlapping ranges merge into runs, each filled a word
        // at a time.
        ranges.sort_unstable();
        let mut fill = |start: usize, end: usize| {
            for word in start >> 6..=end >> 6 {
                let low = if word == start >> 6 { start & 63 } else { 0 };
                let high = if word == end >> 6 { end & 63 } else { 63 };
                bits[word] |= (u64::MAX >> (63 - high)) & (u64::MAX << low);
            }
        };
        let mut run: Option<(usize, usize)> = None;
        for &(start, end) in ranges.iter() {
            let (start, end) = (usize::from(start - first), usize::from(end - first));
            run = match run {
                Some((from, to)) if start <= to + 1 => Some((from, to.max(end))),
                _ => {
                    if let Some((from, to)) = run {
                        fill(from, to);
                    }
                    Some((start, end))
                }
            };
        }
        if let Some((from, to)) = run {
            fill(from, to);
        }
        Some(GlyphSet { first, bits })
    }

    /// The bytes the set's bits take.
    fn size(&self) -> usize {
        8 * self.bits.len()
    }

    /// Whether the set holds `glyph`. O(1).
    #[inline]
    pub fn contains(&self, glyph: u16) -> bool {
        let at = usize::from(glyph.wrapping_sub(self.first));
        self.bits
            .get(at >> 6)
            .is_some_and(|word| word >> (at & 63) & 1 != 0)
    }
}

/// A lookup's subtable: its offset in its table, and the glyphs it may
/// start at.
#[derive(Clone, Copy, Debug)]
pub struct Subtable {
    pub offset: u32,
    pub digest: Digest,
}

/// A lookup, ready to apply.
#[derive(Clone, Debug)]
pub struct LookupInfo {
    /// The subtables' lookup type, after extensions.
    pub kind: u16,
    /// The lookup flags with the mark filtering set in the high 16 bits,
    /// the set dropped when `GDEF` has no such set.
    pub props: u32,
    pub subtables: Vec<Subtable>,
    /// The glyphs any subtable may start at.
    pub digest: Digest,
    /// Exactly those glyphs, where their span is narrow enough.
    pub glyphs: Option<GlyphSet>,
}

impl LookupInfo {
    /// Whether a subtable may start at `glyph`: exactly by the lookup's
    /// set of glyphs, else by its digest. O(1).
    #[inline]
    pub fn may_have(&self, glyph: u16) -> bool {
        match &self.glyphs {
            Some(glyphs) => glyphs.contains(glyph),
            None => self.digest.may_have(glyph),
        }
    }
}

/// `GSUB` or `GPOS`, prepared.
#[derive(Debug)]
pub struct LookupTable {
    pub range: Range<usize>,
    pub lookups: Vec<LookupInfo>,
}

/// The most plans a face keeps.
const PLAN_CACHE: usize = 32;

/// What shaping keeps for a face.
#[derive(Debug)]
pub struct Layout {
    pub gdef: Option<Range<usize>>,
    /// `GSUB`, then `GPOS`.
    pub tables: [Option<LookupTable>; 2],
    pub kern: Option<Range<usize>>,
    pub morx: Option<Range<usize>>,
    pub found: Found,
    plans: Mutex<Vec<Arc<Plan>>>,
}

pub const GSUB: usize = 0;
pub const GPOS: usize = 1;
/// The table [`Found`] keys `GDEF`'s searches by, after `GSUB` and
/// `GPOS`.
pub const GDEF: usize = 2;

/// What a search in a table finds for a glyph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Search {
    /// A coverage table's index of the glyph, if it covers it.
    Coverage,
    /// A class definition's class of the glyph.
    Class,
    /// The glyph's `GDEF` properties, keyed at offset 0.
    Props,
    /// Which subtable of a pair adjustment lookup applies to a pair of
    /// glyphs, keyed by the lookup and both glyphs ([`Found::pair`]).
    Pair,
}

/// The entries of [`Found`]'s caches, as powers of two.
const GLYPH_BITS: u32 = 9;
const SEARCH_BITS: u32 = 12;
/// The longest table offset a search entry holds, in bits.
const OFFSET_BITS: u32 = 26;
/// An entry's mark of holding a key, so the zeroed entry holds none.
const FULL: u64 = 1 << 63;

/// Direct-mapped caches of what shaping finds in a face's tables, kept
/// between calls: characters' glyphs in `cmap`, and glyphs' coverage
/// indices and classes in `GSUB`, `GPOS`, and `GDEF`. Each entry is one
/// atomic word holding its key with its value, so threads shaping with
/// the face share the caches without locks; a key that collides replaces
/// the entry before it, and a race at worst repeats a search.
pub struct Found {
    /// The full mark, the character in bits 17 to 37, whether it has a
    /// glyph in bit 16, and the glyph.
    glyphs: Box<[AtomicU64; 1 << GLYPH_BITS]>,
    /// The full mark, the table in bits 61 and 62, the search in bits 59
    /// and 60, the offset of the searched data in its table in bits 33 to
    /// 58, the glyph in bits 17 to 32, and the 17-bit result.
    searches: Box<[AtomicU64; 1 << SEARCH_BITS]>,
}

impl std::fmt::Debug for Found {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Found").finish_non_exhaustive()
    }
}

impl Default for Found {
    fn default() -> Found {
        fn entries<const N: usize>() -> Box<[AtomicU64; N]> {
            let entries: Box<[AtomicU64]> = (0..N).map(|_| AtomicU64::new(0)).collect();
            entries.try_into().expect("N entries")
        }
        Found {
            glyphs: entries(),
            searches: entries(),
        }
    }
}

/// The entry a key with its value cleared takes in a cache of `bits` bits,
/// by Fibonacci hashing. O(1).
fn slot(key: u64, bits: u32) -> usize {
    (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - bits)) as usize
}

impl Found {
    /// The glyph of `c`, from the cache or else from `find`, which it
    /// keeps. O(1) besides `find`.
    pub fn glyph(&self, c: char, find: impl FnOnce() -> Option<u16>) -> Option<u16> {
        let key = FULL | u64::from(c) << 17;
        let entry = &self.glyphs[slot(key, GLYPH_BITS)];
        let held = entry.load(Ordering::Relaxed);
        if held & !0x1_FFFF == key {
            return (held & 0x1_0000 != 0).then_some(held as u16);
        }
        let glyph = find();
        let value = glyph.map_or(0, |glyph| 0x1_0000 | u64::from(glyph));
        entry.store(key | value, Ordering::Relaxed);
        glyph
    }

    /// The 17-bit result of `search` for `glyph` in the data at `offset`
    /// of `table` that reaches the table's end, from the cache or else
    /// from `find`, which it keeps; `find`'s alone for an offset past
    /// [`OFFSET_BITS`]. O(1) besides `find`.
    pub fn search(
        &self,
        table: usize,
        search: Search,
        offset: usize,
        glyph: u16,
        find: impl FnOnce() -> u32,
    ) -> u32 {
        if offset >> OFFSET_BITS != 0 {
            return find();
        }
        let key = FULL
            | (table as u64) << 61
            | (search as u64) << 59
            | (offset as u64) << 33
            | u64::from(glyph) << 17;
        self.kept(key, find)
    }

    /// The 17 bits of what applying pair adjustment lookup `lookup` of
    /// `GPOS` to `first` followed by `second` found, from the cache or
    /// else from `find`, which it keeps; `find`'s alone for a lookup past
    /// 1023. O(1) besides `find`.
    pub fn pair(&self, lookup: u16, first: u16, second: u16, find: impl FnOnce() -> u32) -> u32 {
        if lookup >> 10 != 0 {
            return find();
        }
        let key = FULL
            | (GPOS as u64) << 61
            | (Search::Pair as u64) << 59
            | u64::from(lookup) << 49
            | u64::from(first) << 33
            | u64::from(second) << 17;
        self.kept(key, find)
    }

    /// The 17-bit value of search entry `key`, from the cache or else from
    /// `find`, which it keeps. O(1) besides `find`.
    fn kept(&self, key: u64, find: impl FnOnce() -> u32) -> u32 {
        let entry = &self.searches[slot(key, SEARCH_BITS)];
        let held = entry.load(Ordering::Relaxed);
        if held & !0x1_FFFF == key {
            return (held & 0x1_FFFF) as u32;
        }
        let value = find() & 0x1_FFFF;
        entry.store(key | u64::from(value), Ordering::Relaxed);
        value
    }
}

/// The range of `table` in `font`'s bytes.
fn range_of(font: &Font, table: &[u8]) -> Range<usize> {
    let start = table.as_ptr() as usize - font.data().as_ptr() as usize;
    start..start + table.len()
}

impl Layout {
    /// The layout data of `font`. O(L + n) for L lookups and n bytes of
    /// `GSUB` and `GPOS`, within their [`Budget`]s.
    pub fn new(font: &Font) -> Layout {
        let gdef_bytes = font
            .table(Tag::new(b"GDEF"))
            .filter(|t| Gdef::parse(t).is_ok());
        let gdef = gdef_bytes.map(|t| Gdef::parse(t).expect("checked"));
        let mark_sets = gdef.map_or(0, |gdef| gdef.mark_set_count());
        let prepare = |tag: &[u8; 4], which: usize| {
            let data = font.table(Tag::new(tag))?;
            let lookups = lookups(data, which, mark_sets, &mut Budget::new(data.len()))?;
            Some(LookupTable {
                range: range_of(font, data),
                lookups,
            })
        };
        Layout {
            gdef: gdef_bytes.map(|t| range_of(font, t)),
            tables: [prepare(b"GSUB", GSUB), prepare(b"GPOS", GPOS)],
            kern: font.table(Tag::new(b"kern")).map(|t| range_of(font, t)),
            morx: font.table(Tag::new(b"morx")).map(|t| range_of(font, t)),
            found: Found::default(),
            plans: Mutex::new(Vec::new()),
        }
    }

    /// The plan for `key`, built by `build` on a miss and kept, the oldest
    /// of more than 32 dropped. O(plans × key) plus the build.
    pub fn plan(&self, key: &PlanKey, build: impl FnOnce() -> Plan) -> Arc<Plan> {
        if let Some(plan) = self
            .plans
            .lock()
            .expect("plans")
            .iter()
            .find(|plan| plan.key == *key)
        {
            return plan.clone();
        }
        let plan = Arc::new(build());
        let mut plans = self.plans.lock().expect("plans");
        if plans.len() >= PLAN_CACHE {
            plans.remove(0);
        }
        plans.push(plan.clone());
        plan
    }
}

/// The lookups of `GSUB` or `GPOS` (`which`) `data`, resolved; `None`
/// when its header is malformed or preparing it passes `budget`, which it
/// draws on. O(L + S + C log C) for L lookups, S subtables, and C
/// coverage entries, S and C within the budget.
fn lookups(
    data: &[u8],
    which: usize,
    mark_sets: u16,
    budget: &mut Budget,
) -> Option<Vec<LookupInfo>> {
    let table = Table::parse(data).ok()?;
    // As HarfBuzz's sanitizer, every lookup's subtables count before any
    // is read.
    for i in 0..table.lookup_count() {
        let count = table.lookup(i).map_or(0, |lookup| lookup.subtable_count());
        budget.subtables = budget.subtables.checked_sub(usize::from(count))?;
    }
    let mut sets = SET_BYTES;
    let mut lookups = Vec::with_capacity(usize::from(table.lookup_count()));
    for i in 0..table.lookup_count() {
        lookups.push(lookup_info(
            data,
            &table,
            i,
            which,
            mark_sets,
            &mut sets,
            &mut budget.coverage,
        )?);
    }
    Some(lookups)
}

/// Lookup `index` of `table`, resolved; `None` when reading its
/// subtables' coverages would use up the `coverage_left` bytes, which it
/// draws on. O(s + c + r log r) for s subtables, c coverage entries, and
/// the r ≤ 8.193 ranges its set of glyphs gathers.
fn lookup_info(
    data: &[u8],
    table: &Table,
    index: u16,
    which: usize,
    mark_sets: u16,
    sets: &mut usize,
    coverage_left: &mut usize,
) -> Option<LookupInfo> {
    let mut info = LookupInfo {
        kind: 0,
        props: 0,
        subtables: Vec::new(),
        digest: Digest::default(),
        glyphs: None,
    };
    let Ok(lookup) = table.lookup(index) else {
        return Some(info);
    };
    let mut props = u32::from(lookup.flag);
    if lookup.flag & flag::USE_MARK_FILTERING_SET != 0 {
        if lookup.mark_set < mark_sets {
            props |= u32::from(lookup.mark_set) << 16;
        } else {
            props &= !u32::from(flag::USE_MARK_FILTERING_SET);
        }
    }
    info.props = props;
    info.kind = lookup.kind;
    info.subtables
        .reserve_exact(usize::from(lookup.subtable_count()));
    let extension = if which == GSUB { 7 } else { 9 };
    // The ranges of the glyphs the subtables start at, while every
    // subtable's coverage can be read and they are at most SET_SPAN.
    let mut ranges = Some(Vec::new());
    for i in 0..lookup.subtable_count() {
        let Ok(Some(mut subtable)) = lookup.subtable(i) else {
            continue;
        };
        let mut kind = lookup.kind;
        if kind == extension {
            let Ok((inner, resolved)) = layout::extension(subtable) else {
                continue;
            };
            kind = inner;
            subtable = resolved;
        }
        // Every subtable of a lookup has one type; a lookup whose
        // subtables differ applies nothing.
        if info.subtables.is_empty() {
            info.kind = kind;
        } else if kind != info.kind {
            // HarfBuzz's sanitizer drops a lookup of mixed types whole.
            info.subtables.clear();
            info.digest = Digest::default();
            return Some(info);
        }
        let offset = subtable.as_ptr() as usize - data.as_ptr() as usize;
        let mut digest = Digest::default();
        add_coverage(
            &mut digest,
            &mut ranges,
            coverage_left,
            subtable,
            which,
            kind,
        )?;
        info.digest.add_digest(&digest);
        info.subtables.push(Subtable {
            offset: offset as u32,
            digest,
        });
    }
    info.glyphs = ranges
        .and_then(|mut ranges| GlyphSet::new(&mut ranges))
        .filter(|set| set.size() <= *sets);
    if let Some(set) = &info.glyphs {
        *sets -= set.size();
    }
    Some(info)
}

/// Adds the glyphs `subtable` may start at to `digest`, all glyphs when
/// its coverage cannot be read and none for a type or format that
/// applies nothing, and their ranges to `ranges`, which becomes `None`
/// for all glyphs or past [`SET_SPAN`] ranges; `None`, reading nothing,
/// when the coverage's array would use up the `left` bytes of coverage,
/// which it draws on. O(coverage entries).
fn add_coverage(
    digest: &mut Digest,
    ranges: &mut Option<Vec<(u16, u16)>>,
    left: &mut usize,
    subtable: &[u8],
    which: usize,
    kind: u16,
) -> Option<()> {
    let u16_at = |at: usize| crate::tables::u16_at(subtable, at).ok();
    let format = u16_at(0);
    // The offset of the coverage that a subtable's first glyph must be in.
    let coverage_at = match (which, kind, format) {
        // Context format 3 and chained context format 3 keep their
        // coverages after the counts.
        (GSUB, 5, Some(3)) | (GPOS, 7, Some(3)) => Some(6),
        (GSUB, 6, Some(3)) | (GPOS, 8, Some(3)) => {
            u16_at(2).map(|backtrack| 4 + 2 * usize::from(backtrack) + 2)
        }
        (GSUB, 1 | 5 | 6, Some(1 | 2))
        | (GSUB, 2 | 3 | 4 | 8, Some(1))
        | (GPOS, 1 | 2 | 7 | 8, Some(1 | 2))
        | (GPOS, 3..=6, Some(1)) => Some(2),
        // Any other type or format applies nothing, so it starts at no
        // glyph, and HarfBuzz reads nothing of it.
        (_, _, Some(_)) => return Some(()),
        _ => None,
    };
    let coverage = coverage_at
        .and_then(u16_at)
        .and_then(|offset| subtable.get(usize::from(offset)..));
    let coverage_format = coverage.and_then(|coverage| crate::tables::u16_at(coverage, 0).ok());
    match (coverage, coverage_format) {
        (Some(coverage), Some(coverage_format @ (1 | 2))) => {
            // The bytes HarfBuzz counts: the array of the glyphs or ranges
            // the coverage counts.
            let count = usize::from(crate::tables::u16_at(coverage, 2).unwrap_or(0));
            let entry = if coverage_format == 1 { 2 } else { 6 };
            let bytes = entry * count;
            *left = left.checked_sub(bytes).filter(|&left| left > 0)?;
            layout::coverage_ranges(coverage, |first, last| {
                digest.add_range(first, last);
                if let Some(list) = ranges {
                    list.push((first, last));
                    if list.len() > SET_SPAN {
                        *ranges = None;
                    }
                }
            });
        }
        _ => {
            *digest = Digest::FULL;
            *ranges = None;
        }
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::tests::{face, glyphs, run};
    use crate::tables::tests::Bytes;

    #[test]
    fn digests_have_no_false_negatives() {
        let mut digest = Digest::default();
        digest.add(5);
        digest.add_range(1000, 1100);
        digest.add_range(60, 70);
        for glyph in [5, 1000, 1050, 1100, 60, 63, 64, 70] {
            assert!(digest.may_have(glyph), "{glyph}");
        }
        assert!(!digest.may_have(300));
        assert!(Digest::FULL.may_have(12345));
        let mut other = Digest::default();
        other.add(5);
        assert!(digest.may_intersect(&other));
        let mut none = Digest::default();
        none.add(7);
        assert!(!other.may_intersect(&none));
        // A lookup's digest holds its subtables' glyphs.
        let mut lookup = Digest::default();
        lookup.add_digest(&other);
        lookup.add_digest(&none);
        assert!(lookup.may_have(5) && lookup.may_have(7));
        assert!(!lookup.may_have(300));
    }

    #[test]
    fn glyph_sets_hold_exactly_their_ranges() {
        // Ranges in any order, overlapping, and across words.
        let mut ranges = [(130, 200), (100, 100), (90, 95), (135, 140), (199, 260)];
        let set = GlyphSet::new(&mut ranges).expect("a narrow span");
        for glyph in [90, 95, 100, 130, 135, 191, 192, 255, 256, 260] {
            assert!(set.contains(glyph), "{glyph}");
        }
        for glyph in [0, 89, 96, 99, 101, 129, 261, 1000, u16::MAX] {
            assert!(!set.contains(glyph), "{glyph}");
        }
        // No glyphs, none held; too wide a span, no set.
        assert!(!GlyphSet::new(&mut []).expect("empty").contains(0));
        assert!(GlyphSet::new(&mut [(0, 10), (9000, 9001)]).is_none());
        let full = GlyphSet::new(&mut [(1, 8192)]).expect("8192 glyphs");
        assert!(full.contains(1) && full.contains(8192) && !full.contains(0));
        assert_eq!(full.size(), 1024);
        // A lookup tests its set where it has one, else its digest.
        let mut lookup = LookupInfo {
            kind: 1,
            props: 0,
            subtables: Vec::new(),
            digest: Digest::FULL,
            glyphs: GlyphSet::new(&mut [(100, 100)]),
        };
        assert!(lookup.may_have(100) && !lookup.may_have(101));
        lookup.glyphs = None;
        assert!(lookup.may_have(101));
    }

    /// A `GSUB` without scripts or features whose lookup list names one
    /// lookup `lookups` times, which names one single substitution of
    /// `format` `subtables` times, whose coverage holds the glyphs below
    /// `glyphs`. O(lookups + subtables + glyphs).
    fn shared_gsub(lookups: u16, subtables: u16, format: u16, glyphs: u16) -> Vec<u8> {
        let offset = |at: u32| u16::try_from(at).expect("a 16-bit offset");
        let mut out = Bytes::default();
        out.u16(1).u16(0).u16(0).u16(0).u16(10);
        // The lookup list, then the lookup, then the subtable.
        out.u16(lookups);
        for _ in 0..lookups {
            out.u16(offset(2 + 2 * u32::from(lookups)));
        }
        out.u16(1).u16(0).u16(subtables);
        for _ in 0..subtables {
            out.u16(offset(6 + 2 * u32::from(subtables)));
        }
        out.u16(format).u16(6).i16(0).u16(1).u16(glyphs);
        for glyph in 0..glyphs {
            out.u16(glyph);
        }
        out.0
    }

    #[test]
    fn preparing_a_table_stays_within_its_budget() {
        let entry = std::mem::size_of::<Subtable>();
        // The lookups `gsub` prepares to, and the budget they leave.
        let prepare = |gsub: &[u8]| {
            let mut budget = Budget::new(gsub.len());
            (lookups(gsub, GSUB, 0, &mut budget), budget)
        };
        // 128 KiB whose lookup list names one lookup 32.766 times, which
        // names one subtable 32.764 times: 1,07 × 10⁹ subtables, 32 GiB of
        // them, each a coverage to read.
        let gsub = shared_gsub(32766, 32764, 1, 1);
        assert!(gsub.len() < 129 * 1024);
        let table = Table::parse(&gsub).expect("the GSUB parses");
        let listed: usize = (0..table.lookup_count())
            .map(|i| usize::from(table.lookup(i).expect("a lookup").subtable_count()))
            .sum();
        assert_eq!(listed, 32766 * 32764);
        assert!(listed * entry > 31 << 30);
        // Ignored at the first lookup's count, before any coverage is read.
        let (prepared, left) = prepare(&gsub);
        assert!(prepared.is_none());
        assert_eq!(left, Budget::new(gsub.len()));
        // The face leaves it out and shapes without it.
        let instance = face(&[(b"GSUB", gsub)]);
        assert!(instance.face().layout().tables[GSUB].is_none());
        assert_eq!(glyphs(&run(&instance, "ab", &[])), [1, 2]);

        // 160 KiB of one lookup that names one subtable 16.383 times,
        // within the subtable limit, whose coverage lists 65.535 glyphs:
        // 2,1 × 10⁹ coverage bytes to read.
        let gsub = shared_gsub(1, 16383, 1, 65535);
        assert!(gsub.len() < 161 * 1024);
        let coverage = 2 * 65535;
        assert!(16383 * coverage > 2_100_000_000);
        // Ignored where the next coverage would reach 64 bytes per byte of
        // the table.
        let full = Budget::new(gsub.len());
        assert_eq!(full.coverage, 64 * gsub.len());
        let (prepared, left) = prepare(&gsub);
        assert!(prepared.is_none());
        assert_eq!(
            full.coverage - left.coverage,
            (full.coverage - 1) / coverage * coverage
        );

        // At HarfBuzz's limit, 16.383 subtables in all, 512 KiB of them,
        // are prepared, and 16.384 are not; a lookup listed twice counts
        // twice.
        let (prepared, left) = prepare(&shared_gsub(3, 5461, 1, 1));
        let prepared = prepared.expect("16.383 subtables");
        let held: usize = prepared.iter().map(|lookup| lookup.subtables.len()).sum();
        let kept: usize = prepared
            .iter()
            .map(|lookup| lookup.subtables.capacity())
            .sum();
        assert_eq!((held, kept), (16383, 16383));
        assert!(kept * entry <= 512 * 1024);
        assert_eq!(left.subtables, 0);
        assert!(prepare(&shared_gsub(2, 8192, 1, 1)).0.is_none());
        // Single substitution format 3, which does not exist, applies
        // nothing: HarfBuzz reads nothing of it, and it starts at no glyph.
        let gsub = shared_gsub(1, 16383, 3, 65535);
        let (prepared, left) = prepare(&gsub);
        let prepared = prepared.expect("a format that applies nothing");
        assert_eq!(left.coverage, Budget::new(gsub.len()).coverage);
        assert_eq!(prepared[0].digest, Digest::default());
        assert!(!prepared[0].may_have(0));
        // The coverage budget's least and most.
        assert_eq!(Budget::new(10).coverage, 0x4000);
        assert_eq!(Budget::new(usize::MAX).coverage, 0x3FFF_FFFF);
    }

    #[test]
    fn found_keeps_each_key_apart() {
        let found = Found::default();
        let searches = std::cell::Cell::new(0);
        let search = |table, search, offset, glyph, value| {
            found.search(table, search, offset, glyph, || {
                searches.set(searches.get() + 1);
                value
            })
        };
        assert_eq!(search(GSUB, Search::Coverage, 10, 5, 0x1_0003), 0x1_0003);
        assert_eq!(search(GSUB, Search::Coverage, 10, 5, 0), 0x1_0003);
        assert_eq!(searches.get(), 1);
        // Another table, search, offset, or glyph is another key.
        assert_eq!(search(GPOS, Search::Coverage, 10, 5, 7), 7);
        assert_eq!(search(GSUB, Search::Class, 10, 5, 8), 8);
        assert_eq!(search(GSUB, Search::Coverage, 12, 5, 9), 9);
        assert_eq!(search(GSUB, Search::Coverage, 10, 6, 0x1_FFFF), 0x1_FFFF);
        assert_eq!(search(GDEF, Search::Props, 0, 5, 0x0A), 0x0A);
        assert_eq!(searches.get(), 6);
        // An offset past what an entry holds is searched every time.
        let far = 1 << OFFSET_BITS;
        assert_eq!(search(GSUB, Search::Coverage, far, 5, 1), 1);
        assert_eq!(search(GSUB, Search::Coverage, far, 5, 2), 2);
        assert_eq!(searches.get(), 8);
        // Pairs of glyphs keep what applying their lookup found, but for a
        // lookup past 1023.
        let pairs = std::cell::Cell::new(0);
        let pair = |lookup, first, second, value| {
            found.pair(lookup, first, second, || {
                pairs.set(pairs.get() + 1);
                value
            })
        };
        assert_eq!(pair(3, 5, 6, 0x1_0102), 0x1_0102);
        assert_eq!(pair(3, 5, 6, 0), 0x1_0102);
        assert_eq!(pair(3, 6, 5, 7), 7);
        assert_eq!(pair(4, 5, 6, 8), 8);
        assert_eq!(pair(1024, 5, 6, 9), 9);
        assert_eq!(pair(1024, 5, 6, 10), 10);
        assert_eq!(pairs.get(), 5);
        // Characters keep their glyph or its absence.
        assert_eq!(found.glyph('a', || Some(0)), Some(0));
        assert_eq!(found.glyph('a', || None), Some(0));
        assert_eq!(found.glyph('\u{10FFFF}', || None), None);
        assert_eq!(found.glyph('\u{10FFFF}', || Some(4)), None);
    }
}
