//! The OpenType Layout common tables (`docs/design.md`, Tables): the
//! `GSUB` and `GPOS` header with its script and feature lists and
//! `FeatureVariations`, coverage tables, class definitions, device and
//! variation index tables, and `GDEF` with its ligature caret list. The
//! shaper reads the lookups.
//!
//! Each reader checks its offsets against its table's length. Lists and
//! records are found the way HarfBuzz finds them: scripts and language
//! systems, coverage and class ranges by binary search.

use super::var::Store;
use super::{Error, Reader, Result, TRUNCATED, Tag, from, i16_at, u16_at, u32_at, word};

/// A `GSUB` or `GPOS` table: its lists of scripts and features, found once.
#[derive(Clone, Copy, Debug)]
pub struct Table<'a> {
    scripts: &'a [u8],
    features: &'a [u8],
    variations: Option<FeatureVariations<'a>>,
}

/// The list of entries of `size` bytes at the 16-bit offset at `at` of `data`, an
/// empty one if that is null. O(1).
fn list_at(data: &[u8], at: usize, size: usize) -> Result<&[u8]> {
    let list = offset16(data, at)?.unwrap_or(&[0, 0]);
    super::slice(list, 2, size * usize::from(u16_at(list, 0)?))?;
    Ok(list)
}

/// The data at the 16-bit offset `offset` of `base`, `None` for a null
/// offset. O(1).
pub fn offset16(base: &[u8], at: usize) -> Result<Option<&[u8]>> {
    match u16_at(base, at)? {
        0 => Ok(None),
        offset => Ok(Some(from(base, usize::from(offset))?)),
    }
}

impl<'a> Table<'a> {
    /// The table in `data`, of major version 1, if its header and its lists of
    /// scripts, features and lookups are there whole. O(1).
    pub fn parse(data: &'a [u8]) -> Result<Table<'a>> {
        let major = u16_at(data, 0)?;
        let minor = u16_at(data, 2)?;
        if major != 1 {
            return Err(Error::Unsupported("layout table version"));
        }
        let (scripts, features) = (list_at(data, 4, 6)?, list_at(data, 6, 6)?);
        list_at(data, 8, 2)?;
        let variations = match minor {
            0 => None,
            _ => FeatureVariations::new(data, u32_at(data, 10)? as usize),
        };
        Ok(Table {
            scripts,
            features,
            variations,
        })
    }

    /// The index of script `tag`, by binary search. O(log s).
    pub fn find_script(&self, tag: Tag) -> Option<u16> {
        find_record(self.scripts, tag)
    }

    /// Script `index`, one without language systems if it isn't there whole. O(1).
    pub fn script(&self, index: u16) -> Result<Script<'a>> {
        let data = record_data(self.scripts, index)?;
        let size = 4 + 6 * usize::from(word(data, 2).unwrap_or(u16::MAX));
        let data = data.get(..size).map_or(&[0; 4][..], |_| data);
        Ok(Script { data })
    }

    pub fn feature_count(&self) -> u16 {
        u16_at(self.features, 0).unwrap_or(0)
    }

    /// The tag of feature `index`. O(1).
    pub fn feature_tag(&self, index: u16) -> Result<Tag> {
        record_tag(self.features, index)
    }

    /// Feature `index`'s table. O(1).
    pub fn feature(&self, index: u16) -> Result<Feature<'a>> {
        record_data(self.features, index).and_then(Feature::new)
    }

    /// The first feature with `tag`, of any script. O(f).
    pub fn find_feature(&self, tag: Tag) -> Option<u16> {
        (0..self.feature_count()).find(|&index| self.feature_tag(index) == Ok(tag))
    }

    /// The `FeatureVariations` table, if any.
    pub fn feature_variations(&self) -> Option<FeatureVariations<'a>> {
        self.variations
    }
}

/// The index of the record of `tag` in a tag-and-offset record list, by
/// binary search, as HarfBuzz does. O(log n).
fn find_record(list: &[u8], tag: Tag) -> Option<u16> {
    let count = u16_at(list, 0).ok()?;
    let (mut low, mut high) = (0u16, count);
    while low < high {
        let middle = low + (high - low) / 2;
        let found = record_tag(list, middle).ok()?;
        match found.cmp(&tag) {
            std::cmp::Ordering::Less => low = middle + 1,
            std::cmp::Ordering::Greater => high = middle,
            std::cmp::Ordering::Equal => return Some(middle),
        }
    }
    None
}

fn record_tag(list: &[u8], index: u16) -> Result<Tag> {
    Reader::at(list, 2 + 6 * usize::from(index))?.tag()
}

/// The table of record `index` of a tag-and-offset record list; for an
/// offset that is null or leads outside, zeros: a script without
/// language systems or a feature without lookups. O(1).
fn record_data(list: &[u8], index: u16) -> Result<&[u8]> {
    if index >= u16_at(list, 0)? {
        return Err(Error::Malformed("record index past the list"));
    }
    let table = offset16(list, 2 + 6 * usize::from(index) + 4);
    Ok(table.ok().flatten().unwrap_or(&[0; 4]))
}

/// A script table.
#[derive(Clone, Copy, Debug)]
pub struct Script<'a> {
    data: &'a [u8],
}

impl<'a> Script<'a> {
    /// The index of language system `tag`, by binary search. O(log l).
    pub fn find_language(&self, tag: Tag) -> Option<u16> {
        find_record(from(self.data, 2).ok()?, tag)
    }

    /// Language system `index`, or the default one for `None`; a null
    /// offset is an empty language system. O(1).
    pub fn language(&self, index: Option<u16>) -> Result<LangSys<'a>> {
        // Language system offsets are from the script table.
        let at = match index {
            Some(index) => {
                if index >= u16_at(self.data, 2)? {
                    return Err(Error::Malformed("language system past the list"));
                }
                4 + 6 * usize::from(index) + 4
            }
            None => 0,
        };
        let Some(data) = offset16(self.data, at)? else {
            return Ok(LangSys::EMPTY);
        };
        let required = u16_at(data, 2)?;
        let count = usize::from(u16_at(data, 4)?);
        let features = super::slice(data, 6, 2 * count)?;
        Ok(LangSys { required, features })
    }
}

/// A language system: its required feature and feature indices.
#[derive(Clone, Copy, Debug)]
pub struct LangSys<'a> {
    /// 0xFFFF for none.
    pub required: u16,
    features: &'a [u8],
}

impl<'a> LangSys<'a> {
    pub const EMPTY: LangSys<'static> = LangSys {
        required: 0xFFFF,
        features: &[],
    };

    /// The feature indices, in order. O(1) per index.
    pub fn features(&self) -> impl Iterator<Item = u16> + 'a {
        self.features
            .chunks_exact(2)
            .map(|pair| u16::from_be_bytes([pair[0], pair[1]]))
    }
}

/// A feature table: its lookup indices.
#[derive(Clone, Copy, Debug)]
pub struct Feature<'a> {
    lookups: &'a [u8],
}

impl<'a> Feature<'a> {
    fn new(data: &'a [u8]) -> Result<Feature<'a>> {
        let count = usize::from(u16_at(data, 2)?);
        Ok(Feature {
            lookups: super::slice(data, 4, 2 * count)?,
        })
    }

    /// The lookup indices, in order. O(1) per index.
    pub fn lookups(&self) -> impl Iterator<Item = u16> + 'a {
        self.lookups
            .chunks_exact(2)
            .map(|pair| u16::from_be_bytes([pair[0], pair[1]]))
    }
}

/// Lookup flags.
pub mod flag {
    pub const RIGHT_TO_LEFT: u16 = 0x0001;
    pub const IGNORE_BASE_GLYPHS: u16 = 0x0002;
    pub const IGNORE_LIGATURES: u16 = 0x0004;
    pub const IGNORE_MARKS: u16 = 0x0008;
    /// The three before: bases, ligatures and marks, whichever they are.
    pub const WHOLE_CLASSES: u16 = 0x000E;
    pub const USE_MARK_FILTERING_SET: u16 = 0x0010;
}

/// The format of a coverage or class table, its next number, and what
/// follows them.
fn header(data: &[u8]) -> Option<(u16, u16, &[u8])> {
    let (&[a, b, c, d], rest) = data.split_first_chunk()?;
    Some((u16::from_be_bytes([a, b]), u16::from_be_bytes([c, d]), rest))
}

/// The coverage index of `glyph`, `None` when it is not covered or the
/// table is malformed. O(log n).
pub fn coverage(data: &[u8], glyph: u16) -> Option<u16> {
    match header(data)? {
        (1, count, glyphs) => {
            let glyphs = records::<2>(glyphs, count)?;
            let index = glyphs.partition_point(|&found| u16::from_be_bytes(found) < glyph);
            (word(glyphs.get(index)?, 0) == Some(glyph)).then_some(index as u16)
        }
        (2, count, ranges) => {
            let (first, index) = range(ranges, count, glyph)?;
            // An index past 16 bits matches nothing, as in HarfBuzz.
            index.checked_add(glyph - first)
        }
        _ => None,
    }
}

/// The first `count` records of `N` bytes, if they are all there. O(1).
fn records<const N: usize>(data: &[u8], count: u16) -> Option<&[[u8; N]]> {
    Some(data.get(..N * usize::from(count))?.as_chunks().0)
}

/// The first glyph and the value of the one of the first `count` ranges of a
/// coverage or class table that holds `glyph`. O(log n).
fn range(ranges: &[u8], count: u16, glyph: u16) -> Option<(u16, u16)> {
    let ranges = records::<6>(ranges, count)?;
    // Each begins behind the one before it, at least a glyph on.
    let most = glyph.checked_sub(word(ranges.first()?, 0)?)?;
    let mut left = ranges.get(..=usize::from(most)).unwrap_or(ranges);
    // The last one that begins at the glyph or before it.
    while left.len() > 1 {
        let (before, behind) = left.split_at(left.len() / 2);
        left = match word(&behind[0], 0) {
            Some(first) if first <= glyph => behind,
            _ => before,
        };
    }
    let &[a, b, c, d, e, f] = left.first()?;
    let [first, last, value] = [[a, b], [c, d], [e, f]].map(u16::from_be_bytes);
    (glyph <= last).then_some((first, value))
}

/// The first glyph that a coverage table covers and the last one. `None` if it
/// covers none, or the table is malformed. O(1).
pub fn coverage_span(data: &[u8]) -> Option<(u16, u16)> {
    let (first, last) = match header(data)? {
        (1, count, glyphs) => {
            let glyphs = records::<2>(glyphs, count)?;
            (word(glyphs.first()?, 0)?, word(glyphs.last()?, 0)?)
        }
        (2, count, ranges) => {
            let ranges = records::<6>(ranges, count)?;
            // One that runs backwards covers nothing, but those before it do.
            let last = ranges.last()?;
            let last = word(last, 0)?.max(word(last, 2)?);
            (word(ranges.first()?, 0)?, last)
        }
        _ => return None,
    };
    (first <= last).then_some((first, last))
}

/// Calls `add` with the first glyph and the last of each range that a coverage
/// table covers, if it lists no more than `most` ranges or glyphs. Whether it does.
/// O(most).
pub fn coverage_ranges(data: &[u8], most: u16, mut add: impl FnMut(u16, u16)) -> bool {
    match header(data) {
        Some((1, count, glyphs)) if count <= most => {
            for &glyph in records(glyphs, count).unwrap_or(&[]) {
                add(u16::from_be_bytes(glyph), u16::from_be_bytes(glyph));
            }
        }
        Some((2, count, ranges)) if count <= most => {
            for &[a, b, c, d, ..] in records::<6>(ranges, count).unwrap_or(&[]) {
                let [first, last] = [[a, b], [c, d]].map(u16::from_be_bytes);
                if first <= last {
                    add(first, last);
                }
            }
        }
        _ => return false,
    }
    true
}

/// The class of `glyph` in a class definition table, 0 when it has none
/// or the table is malformed. O(log n).
pub fn class(data: &[u8], glyph: u16) -> u16 {
    let class = match header(data) {
        Some((1, first, classes)) => glyph.checked_sub(first).and_then(|index| {
            let classes = records::<2>(classes.get(2..)?, word(classes, 0)?)?;
            word(classes.get(usize::from(index))?, 0)
        }),
        Some((2, count, ranges)) => range(ranges, count, glyph).map(|(_, class)| class),
        _ => None,
    };
    class.unwrap_or(0)
}

/// Whether all that a class definition table counts is there, or it is of an
/// unknown format, which gives every glyph class 0. O(1).
fn is_whole(classes: &[u8]) -> bool {
    let count = |at| word(classes, at).map(usize::from);
    let size = match count(0) {
        Some(1) => count(4).map(|glyphs| 6 + 2 * glyphs),
        Some(2) => count(2).map(|ranges| 4 + 6 * ranges),
        format => format.map(|_| 2),
    };
    size.is_some_and(|size| size <= classes.len())
}

/// A device or variation index table's adjustment, in font units, for
/// `upem` units per em: a hinting delta at `ppem` pixels per em, 0 when
/// `ppem` is 0 or outside the table's sizes, or the variation delta of
/// `store` under `scalars`. Unrounded; positions round it. O(r) for the
/// delta set's r regions.
pub fn device(data: &[u8], ppem: u16, upem: u16, store: Option<&Store>, scalars: &[f32]) -> f32 {
    device_delta(data, ppem, upem, store, scalars).map_or(0.0, |(delta, _)| delta)
}

/// The format of a variation index table (OpenType, Common table formats,
/// Device and VariationIndex tables).
const VARIATION_INDEX: u16 = 0x8000;

/// The bytes of the device or variation index table at the start of `data`:
/// its header, and for the sizes of a hinting table, 2, 4, or 8 bits each,
/// whole words; `None` when its header does not fit. O(1).
pub fn device_size(data: &[u8]) -> Option<usize> {
    let (first, last, format) = (word(data, 0)?, word(data, 2)?, word(data, 4)?);
    let words = match format {
        1..=3 if first <= last => usize::from(last - first) / (16 >> format) + 1,
        _ => 0,
    };
    Some(6 + 2 * words)
}

/// What a device table or a variation index table at the start of `data` adds,
/// in font units, and how many regions were summed for it; fails if the table
/// isn't there whole. A hinting table's pixels turn into font units truncated
/// towards 0; a size it does not cover, size 0, and a format OpenType does not
/// define add 0. O(r) for the delta set's r regions.
pub fn device_delta(
    data: &[u8],
    ppem: u16,
    upem: u16,
    store: Option<&Store>,
    scalars: &[f32],
) -> Result<(f32, usize)> {
    if device_size(data).is_none_or(|size| size > data.len()) {
        return Err(TRUNCATED);
    }
    let (first, last, format) = (u16_at(data, 0)?, u16_at(data, 2)?, u16_at(data, 4)?);
    match format {
        1..=3 if ppem != 0 && (first..=last).contains(&ppem) => {
            // The deltas follow each other from the header on, each a signed
            // number of 2^format bits, the byte's highest bits first.
            let bit = usize::from(ppem - first) << format;
            let byte = data.get(6 + bit / 8).ok_or(TRUNCATED)?;
            let pixels = (byte << (bit % 8)) as i8 >> (8 - (1 << format));
            let units = i32::from(pixels) * i32::from(upem) / i32::from(ppem);
            Ok((units as f32, 0))
        }
        VARIATION_INDEX => {
            let index = u32::from(first) << 16 | u32::from(last);
            Ok(store.map_or((0.0, 0), |store| store.bounded_delta(index, scalars)))
        }
        _ => Ok((0.0, 0)),
    }
}

/// `FeatureVariations`: alternate feature tables under conditions on the
/// instance's coordinates.
#[derive(Clone, Copy, Debug)]
pub struct FeatureVariations<'a> {
    data: &'a [u8],
}

impl<'a> FeatureVariations<'a> {
    /// The one at `offset` of `table`, `None` for a null offset, one of another
    /// major version than 1, or a list of records that isn't there whole. O(1).
    fn new(table: &'a [u8], offset: usize) -> Option<FeatureVariations<'a>> {
        let data = table.get(offset..).filter(|_| offset != 0)?;
        let count = u32_at(data, 4).ok()? as usize;
        let whole = data.len() / 8 > count;
        (whole && word(data, 0) == Some(1)).then_some(FeatureVariations { data })
    }

    /// The index of the first record whose conditions all hold at the
    /// normalized `coords`. One whose set of conditions isn't there whole
    /// doesn't hold. O(conditions), of which it asks 1 for 2 bytes of the table and
    /// 500 more, as records can share them.
    pub fn find(&self, coords: &[i32]) -> Option<u32> {
        let count = u32_at(self.data, 4).ok()?;
        let mut left = self.data.len() / 2 + 500;
        (0..count).find(|&i| self.matches(i, coords, &mut left).unwrap_or(false))
    }

    /// Whether record `record`'s conditions hold, of which `left` more may be
    /// asked. O(c).
    fn matches(&self, record: u32, coords: &[i32], left: &mut usize) -> Result<bool> {
        let at = 8 + 8 * record as usize;
        let set = match u32_at(self.data, at)? {
            0 => return Ok(true),
            offset => from(self.data, offset as usize)?,
        };
        let count = usize::from(u16_at(set, 0)?);
        let conditions = super::slice(set, 2, 4 * count)?;
        *left = left.checked_sub(count).ok_or(TRUNCATED)?;
        for i in 0..count {
            // A null condition holds, as in HarfBuzz.
            let condition = match u32_at(conditions, 4 * i)? {
                0 => continue,
                offset => from(set, offset as usize)?,
            };
            // Only format 1, an axis range; any other format, which
            // OpenType 1.9 does not define, fails.
            if u16_at(condition, 0)? != 1 {
                return Ok(false);
            }
            let axis = usize::from(u16_at(condition, 2)?);
            let min = i32::from(super::i16_at(condition, 4)?);
            let max = i32::from(super::i16_at(condition, 6)?);
            let coord = coords.get(axis).copied().unwrap_or(0);
            if coord < min || coord > max {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// The features that record `record` replaces, in its order, each with
    /// its alternate table; `None` for one that doesn't fit. A null offset
    /// stands for a feature without lookups. O(1) per substitution.
    pub fn substitutions(
        &self,
        record: u32,
    ) -> impl Iterator<Item = (u16, Option<Feature<'a>>)> + use<'a> {
        let at = 8 + 8 * record as usize + 4;
        let table = match u32_at(self.data, at) {
            Ok(offset) if offset != 0 => from(self.data, offset as usize).unwrap_or(&[]),
            _ => &[],
        };
        let count = u16_at(table, 4).unwrap_or(0);
        let records = match (word(table, 0), table.get(6..)) {
            (Some(1), Some(data)) => records::<6>(data, count),
            _ => None,
        };
        records.unwrap_or(&[]).iter().map(|record| {
            let &[a, b, offset @ ..] = record;
            let alternate = match u32::from_be_bytes(offset) {
                0 => Some(Feature { lookups: &[] }),
                offset => from(table, offset as usize).and_then(Feature::new).ok(),
            };
            (u16::from_be_bytes([a, b]), alternate)
        })
    }
}

/// `GDEF`: glyph classes, ligature carets, mark attachment classes, mark
/// glyph sets, and the variation store of the layout tables' variation
/// indices.
#[derive(Clone, Copy, Debug, Default)]
pub struct Gdef<'a> {
    classes: Option<&'a [u8]>,
    lig_carets: Option<&'a [u8]>,
    mark_classes: Option<&'a [u8]>,
    mark_sets: Option<&'a [u8]>,
    pub store: Option<&'a [u8]>,
}

/// Glyph classes of `GDEF`.
pub mod glyph_class {
    pub const BASE: u16 = 1;
    pub const LIGATURE: u16 = 2;
    pub const MARK: u16 = 3;
}

impl<'a> Gdef<'a> {
    /// The table in `data`, versions 1.0 to 1.3. A part of it that isn't there
    /// whole is as one with a null offset (T4). O(1).
    pub fn parse(data: &'a [u8]) -> Result<Gdef<'a>> {
        let (major, minor) = (u16_at(data, 0)?, u16_at(data, 2)?);
        if major != 1 {
            return Err(Error::Unsupported("GDEF version"));
        }
        let part = |at| offset16(data, at).ok().flatten();
        let store = u32_at(data, 14).ok().filter(|&at| minor >= 3 && at != 0);
        Ok(Gdef {
            classes: part(4).filter(|classes| is_whole(classes)),
            lig_carets: part(8).filter(|list| {
                word(list, 2).is_some_and(|count| 4 + 2 * usize::from(count) <= list.len())
            }),
            mark_classes: part(10),
            mark_sets: part(12).filter(|sets| {
                let size = |count| 4 + 4 * usize::from(count);
                minor >= 2 && word(sets, 2).is_some_and(|count| size(count) <= sets.len())
            }),
            store: store.and_then(|at| from(data, at as usize).ok()),
        })
    }

    pub fn has_glyph_classes(&self) -> bool {
        self.classes.is_some()
    }

    /// The glyph class of `glyph`, 0 when unclassified. O(log n).
    pub fn glyph_class(&self, glyph: u16) -> u16 {
        self.classes.map_or(0, |data| class(data, glyph))
    }

    /// The mark attachment class of `glyph`. O(log n).
    pub fn mark_class(&self, glyph: u16) -> u16 {
        self.mark_classes.map_or(0, |data| class(data, glyph))
    }

    /// The caret positions inside ligature `glyph` from `LigCaretList`, in
    /// font units from the glyph's origin along the baseline, in the
    /// table's increasing coordinate order: one fewer than its components.
    /// A format 3 caret adds its device or variation delta at `ppem`
    /// (see [`device`]); `None` when the glyph has no carets or more than
    /// `most`, the list is malformed, or a caret is format 2, whose contour
    /// point FæType does not read, as it reads no anchor's (`docs/design.md`,
    /// Shaping). O(log g + c × r) for g covered glyphs, c carets, up to
    /// `most`, and r regions of a variation delta set.
    pub fn lig_carets(
        &self,
        glyph: u16,
        most: usize,
        ppem: u16,
        upem: u16,
        scalars: &[f32],
    ) -> Option<Vec<f32>> {
        let list = self.lig_carets?;
        let index = coverage(offset16(list, 0).ok()??, glyph)?;
        if index >= u16_at(list, 2).ok()? {
            return None;
        }
        let ligature = offset16(list, 4 + 2 * usize::from(index)).ok()??;
        let count = usize::from(u16_at(ligature, 0).ok()?);
        if count == 0 || count > most || ligature.len() < 2 + 2 * count {
            return None;
        }
        let store = self.store.and_then(|store| Store::new(store).ok());
        let mut carets = Vec::with_capacity(count);
        for i in 0..count {
            let value = offset16(ligature, 2 + 2 * i).ok()??;
            let coordinate = f32::from(i16_at(value, 2).ok()?);
            carets.push(match u16_at(value, 0).ok()? {
                1 => coordinate,
                3 => match offset16(value, 4).ok()? {
                    Some(table) => coordinate + device(table, ppem, upem, store.as_ref(), scalars),
                    None => coordinate,
                },
                _ => return None,
            });
        }
        Some(carets)
    }

    /// The number of mark glyph sets.
    pub fn mark_set_count(&self) -> u16 {
        self.mark_sets
            .filter(|data| u16_at(data, 0) == Ok(1))
            .and_then(|data| u16_at(data, 2).ok())
            .unwrap_or(0)
    }

    /// The coverage table of mark glyph set `set`, an empty one for an offset
    /// that is null or past the table; `None` past the last set. O(1).
    pub fn mark_set(&self, set: u16) -> Option<&'a [u8]> {
        let data = self.mark_sets.filter(|_| set < self.mark_set_count())?;
        let table = match u32_at(data, 4 + 4 * usize::from(set)) {
            Ok(0) | Err(_) => None,
            Ok(offset) => from(data, offset as usize).ok(),
        };
        Some(table.unwrap_or(&[]))
    }
}

#[cfg(test)]
pub mod tests {
    use super::super::tests::Bytes;
    use super::*;

    /// A coverage table of format 1 over sorted `glyphs`. O(n).
    pub fn coverage1(glyphs: &[u16]) -> Vec<u8> {
        let mut out = Bytes::default();
        out.u16(1).u16(glyphs.len() as u16);
        for &glyph in glyphs {
            out.u16(glyph);
        }
        out.0
    }

    /// A coverage table of format 2 over `(start, end, start index)`
    /// ranges. O(n).
    pub fn coverage2(ranges: &[(u16, u16, u16)]) -> Vec<u8> {
        let mut out = Bytes::default();
        out.u16(2).u16(ranges.len() as u16);
        for &(start, end, index) in ranges {
            out.u16(start).u16(end).u16(index);
        }
        out.0
    }

    /// A class definition of format 2 over `(start, end, class)` ranges.
    /// O(n).
    pub fn classes2(ranges: &[(u16, u16, u16)]) -> Vec<u8> {
        let mut out = coverage2(ranges);
        out[1] = 2;
        out
    }

    #[test]
    fn null_offsets_read_as_empty_records() {
        // A GSUB 1.1 whose every record list has a null offset.
        let mut gsub = Bytes::default();
        gsub.u16(1).u16(1).u16(14).u16(38).u16(0).u32(46);
        // Scripts at 14: DFLT null, latn at 28, whose one language system
        // is null.
        gsub.u16(2).tag(b"DFLT").u16(0).tag(b"latn").u16(14);
        gsub.u16(0).u16(1).tag(b"ENG ").u16(0);
        // Features at 38: liga null.
        gsub.u16(1).tag(b"liga").u16(0);
        // FeatureVariations at 46: one record, its condition set at 62
        // holding a null condition, its substitutions at 68 replacing
        // feature 0 by a null feature.
        gsub.u16(1).u16(0).u32(1).u32(16).u32(22);
        gsub.u16(1).u32(0);
        gsub.u16(1).u16(0).u16(1).u16(0).u32(0);
        let table = Table::parse(&gsub.0).unwrap();
        let language = table.script(0).unwrap().language(None).unwrap();
        assert_eq!(language.required, 0xFFFF);
        assert_eq!(language.features().count(), 0);
        let latin = table.script(table.find_script(Tag::new(b"latn")).unwrap());
        let english = latin.unwrap().language(Some(0)).unwrap();
        assert_eq!((english.required, english.features().count()), (0xFFFF, 0));
        assert_eq!(table.feature(0).unwrap().lookups().count(), 0);
        let variations = table.feature_variations().unwrap();
        assert_eq!(variations.find(&[]), Some(0));
        let (feature, substitute) = variations.substitutions(0).next().unwrap();
        assert_eq!((feature, substitute.unwrap().lookups().count()), (0, 0));
    }

    #[test]
    fn a_record_gives_its_substitutions_in_its_order() {
        // One record without conditions, its substitutions at 16 replacing
        // features 3, 1, and 4 by the ones at 40, 46, and 52.
        let mut data = Bytes::default();
        data.u16(1).u16(0).u32(1).u32(0).u32(16);
        data.u16(1).u16(0).u16(3);
        data.u16(3).u32(24).u16(1).u32(30).u16(4).u32(36);
        for lookup in [7, 8, 9] {
            data.u16(0).u16(1).u16(lookup);
        }
        let variations = FeatureVariations { data: &data.0 };
        let found: Vec<(u16, Vec<u16>)> = variations
            .substitutions(0)
            .map(|(feature, substitute)| (feature, substitute.unwrap().lookups().collect()))
            .collect();
        assert_eq!(found, [(3, vec![7]), (1, vec![8]), (4, vec![9])]);
    }

    #[test]
    fn coverage_finds_indices_in_both_formats() {
        let one = coverage1(&[3, 7, 9, 200]);
        assert_eq!(coverage(&one, 7), Some(1));
        assert_eq!(coverage(&one, 200), Some(3));
        assert_eq!(coverage(&one, 8), None);
        let two = coverage2(&[(10, 12, 0), (20, 29, 3)]);
        assert_eq!(coverage(&two, 11), Some(1));
        assert_eq!(coverage(&two, 25), Some(8));
        assert_eq!(coverage(&two, 13), None);
        assert_eq!(coverage(&[0, 3], 1), None);
    }

    #[test]
    fn a_span_goes_from_the_first_glyph_covered_to_the_last() {
        assert_eq!(coverage_span(&coverage1(&[3, 7, 200])), Some((3, 200)));
        assert_eq!(coverage_span(&coverage1(&[3])), Some((3, 3)));
        let ranges = |ranges| coverage_span(&coverage2(ranges));
        assert_eq!(ranges(&[(10, 12, 0), (20, 29, 3)]), Some((10, 29)));
        // The last one runs backwards.
        assert_eq!(ranges(&[(10, 12, 0), (20, 9, 3)]), Some((10, 20)));
        // Out of order, or without any glyph, or of an unknown format.
        assert_eq!(ranges(&[(10, 12, 0), (1, 2, 3)]), None);
        assert_eq!(ranges(&[]), None);
        let listed = |table: &[u8], most| {
            let mut ranges = vec![];
            let all = coverage_ranges(table, most, |first, last| ranges.push((first, last)));
            all.then_some(ranges)
        };
        let table = coverage2(&[(10, 12, 0), (20, 9, 3), (20, 29, 3)]);
        assert_eq!(listed(&table, 3), Some(vec![(10, 12), (20, 29)]));
        assert_eq!(listed(&table, 2), None);
        let table = coverage1(&[3, 7]);
        assert_eq!(listed(&table, 2), Some(vec![(3, 3), (7, 7)]));
        assert_eq!(listed(&table, 1), None);
        assert_eq!(listed(&[0, 3, 0, 0], 1), None);
        assert_eq!(coverage_span(&coverage1(&[])), None);
        assert_eq!(coverage_span(&[0, 3, 0, 1, 0, 1]), None);
    }

    #[test]
    fn searches_find_what_a_look_at_each_record_finds() {
        // Every choice of the glyphs from 5 to 14, and of ranges of two or
        // three from 5 to 34, some of them joined.
        for chosen in 0..1 << 10 {
            let places = (0..10).filter(|place| chosen >> place & 1 != 0);
            let glyphs: Vec<u16> = places.clone().map(|place| 5 + place).collect();
            let ranges: Vec<_> = places
                .map(|place| (5 + 3 * place, 6 + 3 * place + place % 2, 40 * place))
                .collect();
            let (listed, covered) = (coverage1(&glyphs), coverage2(&ranges));
            for glyph in 0..40 {
                let index = glyphs.iter().position(|&found| found == glyph);
                assert_eq!(coverage(&listed, glyph).map(usize::from), index);
                let range = ranges
                    .iter()
                    .find(|range| (range.0..=range.1).contains(&glyph));
                let index = range.map(|&(first, _, index)| index + glyph - first);
                assert_eq!(coverage(&covered, glyph), index);
                assert_eq!(class(&covered, glyph), range.map_or(0, |range| range.2));
            }
        }
    }

    #[test]
    fn classes_default_to_zero() {
        let mut one = Bytes::default();
        one.u16(1).u16(5).u16(3).u16(1).u16(2).u16(0);
        assert_eq!(class(&one.0, 5), 1);
        assert_eq!(class(&one.0, 6), 2);
        assert_eq!(class(&one.0, 8), 0);
        assert_eq!(class(&one.0, 4), 0);
        let two = classes2(&[(1, 4, 7), (9, 9, 2)]);
        assert_eq!(class(&two, 3), 7);
        assert_eq!(class(&two, 9), 2);
        assert_eq!(class(&two, 5), 0);
    }

    #[test]
    fn tables_that_are_not_there_whole_have_nothing() {
        let ranges = [(1, 4, 7), (9, 9, 2), (20, 30, 5)];
        let mut classes1 = Bytes::default();
        // As a coverage it would count 9 glyphs.
        classes1.u16(1).u16(9).u16(3).u16(7).u16(2).u16(5);
        for whole in [
            coverage1(&[3, 7, 9]),
            coverage2(&ranges),
            classes1.0,
            classes2(&ranges),
        ] {
            for end in 0..whole.len() {
                let cut = &whole[..end];
                assert_eq!(coverage_span(cut), None, "{whole:?} {end}");
                for glyph in 0..31 {
                    assert_eq!(coverage(cut, glyph), None, "{whole:?} {end}");
                    assert_eq!(class(cut, glyph), 0, "{whole:?} {end}");
                }
            }
        }
    }

    #[test]
    fn ligature_carets_read_formats_1_and_3() {
        // GDEF 1.0 with only a LigCaretList at 12: glyph 9 has carets 300
        // (format 1) and 600 + 1 px at 10 ppem (format 3); glyph 11 has a
        // format 2 caret.
        let mut gdef = Bytes::default();
        gdef.u16(1).u16(0).u16(0).u16(0).u16(12).u16(0);
        // LigCaretList: coverage at 8, two ligatures at 16 and 40.
        gdef.u16(8).u16(2).u16(16).u16(40);
        gdef.u16(1).u16(2).u16(9).u16(11);
        // LigGlyph of 9: two carets at 6 and 10.
        gdef.u16(2).u16(6).u16(10);
        gdef.u16(1).i16(300);
        gdef.u16(3).i16(600).u16(6);
        // Its device table: 10 to 10 ppem, 2-bit deltas, +1.
        gdef.u16(10).u16(10).u16(1).u16(0x4000);
        // LigGlyph of 11: a format 2 caret.
        gdef.u16(1).u16(4).u16(2).u16(5);
        let gdef = Gdef::parse(&gdef.0).unwrap();
        assert_eq!(
            gdef.lig_carets(9, 2, 0, 1000, &[]),
            Some(vec![300.0, 600.0])
        );
        assert_eq!(
            gdef.lig_carets(9, 2, 10, 1000, &[]),
            Some(vec![300.0, 700.0])
        );
        // More carets than asked for are none.
        assert_eq!(gdef.lig_carets(9, 1, 0, 1000, &[]), None);
        assert_eq!(gdef.lig_carets(11, 2, 0, 1000, &[]), None);
        assert_eq!(gdef.lig_carets(10, 2, 0, 1000, &[]), None);
        // A GDEF without the list has no carets.
        assert_eq!(Gdef::default().lig_carets(9, 2, 0, 1000, &[]), None);
    }

    #[test]
    fn malformed_ligature_caret_lists_drop_alone() {
        // A caret list offset past the table leaves the glyph classes.
        let mut gdef = Bytes::default();
        gdef.u16(1).u16(0).u16(12).u16(0).u16(0xFFFF).u16(0);
        gdef.0.extend(classes2(&[(9, 11, 2)]));
        let parsed = Gdef::parse(&gdef.0).unwrap();
        assert_eq!(parsed.glyph_class(10), 2);
        assert_eq!(parsed.lig_carets(10, 2, 0, 1000, &[]), None);
        // A list whose coverage outruns its count, and a ligature whose
        // five carets have one offset's room.
        let mut gdef = Bytes::default();
        gdef.u16(1).u16(0).u16(0).u16(0).u16(12).u16(0);
        gdef.u16(8).u16(1).u16(16).u16(0);
        gdef.u16(1).u16(2).u16(9).u16(11);
        gdef.u16(5).u16(4).u16(1).i16(100);
        let parsed = Gdef::parse(&gdef.0).unwrap();
        assert_eq!(parsed.lig_carets(9, 5, 0, 1000, &[]), None);
        assert_eq!(parsed.lig_carets(11, 5, 0, 1000, &[]), None);
        // A list that counts more ligatures than it has room for, of which the
        // first has a caret.
        let mut gdef = Bytes::default();
        gdef.u16(1).u16(0).u16(0).u16(0).u16(12).u16(0);
        gdef.u16(6).u16(1).u16(12).u16(1).u16(1).u16(9);
        gdef.u16(1).u16(4).u16(1).i16(100);
        let carets = |gdef: &[u8]| Gdef::parse(gdef).unwrap().lig_carets(9, 1, 0, 1000, &[]);
        assert_eq!(carets(&gdef.0), Some(vec![100.0]));
        gdef.0[15] = 9;
        assert_eq!(carets(&gdef.0), None);
        // A ligature without carets.
        let mut gdef = Bytes::default();
        gdef.u16(1).u16(0).u16(0).u16(0).u16(12).u16(0);
        gdef.u16(6).u16(1).u16(12).u16(1).u16(1).u16(9).u16(0);
        assert_eq!(
            Gdef::parse(&gdef.0).unwrap().lig_carets(9, 2, 0, 1000, &[]),
            None
        );
    }

    #[test]
    fn device_tables_give_hinting_and_variation_deltas() {
        // Sizes 12 to 15 in 4-bit deltas: +1, -1, +7, -8.
        let mut device_table = Bytes::default();
        device_table.u16(12).u16(15).u16(2).u16(0x1F78);
        let data = device_table.0;
        // Pixels scale to font units by upem / ppem, truncated.
        assert_eq!(device(&data, 12, 1000, None, &[]), 83.0);
        assert_eq!(device(&data, 13, 1000, None, &[]), -76.0);
        assert_eq!(device(&data, 14, 1000, None, &[]), 500.0);
        assert_eq!(device(&data, 15, 1000, None, &[]), -533.0);
        assert_eq!(device(&data, 16, 1000, None, &[]), 0.0);
        assert_eq!(device(&data, 0, 1000, None, &[]), 0.0);
    }

    #[test]
    fn device_tables_take_whole_words_of_their_format_s_deltas() {
        let table = |sizes: [u16; 2], format: u16, deltas: &[u8]| {
            let mut out = Bytes::default();
            out.u16(sizes[0]).u16(sizes[1]).u16(format).bytes(deltas);
            out.0
        };
        // Sizes 0 to 8: +1, 0, -1, -2, +1, 0, -1, -2, and +1 in a word of
        // its own.
        let bits2 = table([0, 8], 1, &[0x4e, 0x4e, 0x40, 0]);
        assert_eq!(device_size(&bits2), Some(10));
        let deltas = [0.0, 0.0, -8.0, -10.0, 4.0, 0.0, -2.0, -4.0, 2.0];
        for (ppem, delta) in (0..).zip(deltas) {
            assert_eq!(device(&bits2, ppem, 16, None, &[]), delta);
        }
        let bits8 = table([10, 12], 3, &[127, 0x80, 0xff, 0]);
        assert_eq!(device_size(&bits8), Some(10));
        assert_eq!(device(&bits8, 10, 10, None, &[]), 127.0);
        assert_eq!(device(&bits8, 11, 11, None, &[]), -128.0);
        assert_eq!(device(&bits8, 12, 24, None, &[]), -2.0);
        // One that isn't there whole adds nothing, for no size.
        assert_eq!(device(&bits8[..8], 10, 10, None, &[]), 0.0);
        assert_eq!(device(&bits8[..8], 12, 24, None, &[]), 0.0);
        // Sizes out of order and other formats have a header alone.
        for (sizes, format) in [
            ([12, 10], 3),
            ([10, 12], 0),
            ([10, 12], 4),
            ([0, 0], 0x8000),
        ] {
            let header = table(sizes, format, &[]);
            assert_eq!(device_size(&header), Some(6));
            assert_eq!(device(&header, 11, 11, None, &[]), 0.0);
            assert_eq!(device_size(&header[..5]), None);
        }
    }
}
