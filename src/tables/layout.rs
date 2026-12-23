//! The OpenType Layout common tables (`docs/design.md`, Tables): the
//! `GSUB` and `GPOS` header with its script, feature, and lookup lists and
//! `FeatureVariations`, coverage tables, class definitions, device and
//! variation index tables, and `GDEF` with its ligature caret list.
//!
//! Each reader checks its offsets against its table's length. Lists and
//! records are found the way HarfBuzz finds them: scripts and language
//! systems by binary search on their tags, a feature anywhere in the list
//! by linear search, coverage and class ranges by binary search.

use super::var::Store;
use super::{Error, Reader, Result, TRUNCATED, Tag, from, i16_at, u16_at, u32_at, word};

/// A `GSUB` or `GPOS` table: its lists, found once.
#[derive(Clone, Copy, Debug)]
pub struct Table<'a> {
    pub data: &'a [u8],
    scripts: &'a [u8],
    features: &'a [u8],
    lookups: &'a [u8],
    variations: Option<&'a [u8]>,
}

/// The list at the 16-bit offset at `at` of `data`. O(1).
/// A null offset is an empty list, as HarfBuzz reads it.
fn list_at(data: &[u8], at: usize) -> Result<&[u8]> {
    match u16_at(data, at)? {
        0 => Ok(&[0, 0]),
        offset => from(data, usize::from(offset)),
    }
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
    /// The table in `data`, versions 1.0 and 1.1; one whose lists do not
    /// fit is rejected. O(1).
    pub fn parse(data: &'a [u8]) -> Result<Table<'a>> {
        let major = u16_at(data, 0)?;
        let minor = u16_at(data, 2)?;
        if major != 1 {
            return Err(Error::Unsupported("layout table version"));
        }
        let scripts = list_at(data, 4)?;
        let features = list_at(data, 6)?;
        let lookups = list_at(data, 8)?;
        let variations = match minor {
            0 => None,
            _ => match u32_at(data, 10)? {
                0 => None,
                offset => Some(from(data, offset as usize)?),
            },
        };
        // The counts must fit their lists.
        for (list, record) in [(scripts, 6), (features, 6), (lookups, 2)] {
            let count = usize::from(u16_at(list, 0)?);
            if list.len() < 2 + record * count {
                return Err(TRUNCATED);
            }
        }
        Ok(Table {
            data,
            scripts,
            features,
            lookups,
            variations,
        })
    }

    /// The index of script `tag`, by binary search. O(log s).
    pub fn find_script(&self, tag: Tag) -> Option<u16> {
        find_record(self.scripts, tag)
    }

    /// Script `index`. O(1).
    pub fn script(&self, index: u16) -> Result<Script<'a>> {
        record_data(self.scripts, index).map(|data| Script { data })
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

    /// The first feature of the whole list with `tag`, as HarfBuzz's
    /// global feature search finds it. O(f).
    pub fn find_feature(&self, tag: Tag) -> Option<u16> {
        (0..self.feature_count()).find(|&i| self.feature_tag(i) == Ok(tag))
    }

    pub fn lookup_count(&self) -> u16 {
        u16_at(self.lookups, 0).unwrap_or(0)
    }

    /// Lookup `index`; a null offset is a lookup without subtables, as
    /// HarfBuzz reads it. O(1).
    pub fn lookup(&self, index: u16) -> Result<Lookup<'a>> {
        if index >= self.lookup_count() {
            return Err(Error::Malformed("lookup index past the list"));
        }
        match offset16(self.lookups, 2 + 2 * usize::from(index))? {
            Some(data) => Lookup::parse(data),
            None => Ok(Lookup::EMPTY),
        }
    }

    /// The `FeatureVariations` table, if any.
    pub fn feature_variations(&self) -> Option<FeatureVariations<'a>> {
        self.variations.map(|data| FeatureVariations { data })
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

/// The table of record `index` of a tag-and-offset record list; for a
/// null offset, the zeros HarfBuzz reads one as: a script without
/// language systems or a feature without lookups. O(1).
fn record_data(list: &[u8], index: u16) -> Result<&[u8]> {
    if index >= u16_at(list, 0)? {
        return Err(Error::Malformed("record index past the list"));
    }
    Ok(offset16(list, 2 + 6 * usize::from(index) + 4)?.unwrap_or(&[0; 4]))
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

/// A lookup table's header.
#[derive(Clone, Copy, Debug)]
pub struct Lookup<'a> {
    data: &'a [u8],
    pub kind: u16,
    pub flag: u16,
    /// The mark filtering set, under `USE_MARK_FILTERING_SET`.
    pub mark_set: u16,
    count: u16,
}

/// Lookup flags.
pub mod flag {
    pub const RIGHT_TO_LEFT: u16 = 0x0001;
    pub const IGNORE_BASE_GLYPHS: u16 = 0x0002;
    pub const IGNORE_LIGATURES: u16 = 0x0004;
    pub const IGNORE_MARKS: u16 = 0x0008;
    /// The three before: bases, ligatures and marks, whichever they are.
    pub const WHOLE_CLASSES: u16 = 0x000E;
    /// Its name in `src/shape`, with which it goes.
    pub const IGNORE_FLAGS: u16 = WHOLE_CLASSES;
    pub const USE_MARK_FILTERING_SET: u16 = 0x0010;
    pub const MARK_ATTACHMENT_TYPE: u16 = 0xFF00;
}

impl<'a> Lookup<'a> {
    /// A lookup without subtables.
    pub const EMPTY: Lookup<'static> = Lookup {
        data: &[],
        kind: 0,
        flag: 0,
        mark_set: 0,
        count: 0,
    };

    fn parse(data: &'a [u8]) -> Result<Lookup<'a>> {
        let kind = u16_at(data, 0)?;
        let flag = u16_at(data, 2)?;
        let count = u16_at(data, 4)?;
        let mark_set = if flag & flag::USE_MARK_FILTERING_SET != 0 {
            u16_at(data, 6 + 2 * usize::from(count))?
        } else {
            0
        };
        super::slice(data, 6, 2 * usize::from(count))?;
        Ok(Lookup {
            data,
            kind,
            flag,
            mark_set,
            count,
        })
    }

    pub fn subtable_count(&self) -> u16 {
        self.count
    }

    /// Subtable `index`, `None` for a null offset, which applies nothing.
    /// O(1).
    pub fn subtable(&self, index: u16) -> Result<Option<&'a [u8]>> {
        offset16(self.data, 6 + 2 * usize::from(index))
    }
}

/// The subtable an extension subtable (`GSUB` type 7, `GPOS` type 9)
/// points to, and its type. O(1).
pub fn extension(data: &[u8]) -> Result<(u16, &[u8])> {
    if u16_at(data, 0)? != 1 {
        return Err(Error::Malformed("extension format"));
    }
    let kind = u16_at(data, 2)?;
    let offset = u32_at(data, 4)? as usize;
    Ok((kind, from(data, offset)?))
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
            let glyphs = records::<2>(glyphs, count);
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

/// The first `count` records of `N` bytes, or those that are there. O(1).
fn records<const N: usize>(data: &[u8], count: u16) -> &[[u8; N]] {
    let records = data.as_chunks().0;
    records.get(..count.into()).unwrap_or(records)
}

/// The first glyph and the value of the one of the first `count` ranges of a
/// coverage or class table that holds `glyph`. O(log n).
fn range(ranges: &[u8], count: u16, glyph: u16) -> Option<(u16, u16)> {
    let ranges = records::<6>(ranges, count);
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

/// Calls `add` with each range of glyphs a coverage table covers, first
/// and last; nothing for a malformed table. O(n).
pub fn coverage_ranges(data: &[u8], mut add: impl FnMut(u16, u16)) {
    match u16_at(data, 0) {
        Ok(1) => {
            let count = u16_at(data, 2).unwrap_or(0);
            for i in 0..usize::from(count) {
                let Ok(glyph) = u16_at(data, 4 + 2 * i) else {
                    return;
                };
                add(glyph, glyph);
            }
        }
        Ok(2) => {
            let count = u16_at(data, 2).unwrap_or(0);
            for i in 0..usize::from(count) {
                let at = 4 + 6 * i;
                let (Ok(start), Ok(end)) = (u16_at(data, at), u16_at(data, at + 2)) else {
                    return;
                };
                if start <= end {
                    add(start, end);
                }
            }
        }
        _ => {}
    }
}

/// The class of `glyph` in a class definition table, 0 when it has none
/// or the table is malformed. O(log n).
pub fn class(data: &[u8], glyph: u16) -> u16 {
    let class = match header(data) {
        Some((1, first, classes)) => glyph
            .checked_sub(first)
            .filter(|&index| Some(index) < word(classes, 0))
            .and_then(|index| word(classes, 2 + 2 * usize::from(index))),
        Some((2, count, ranges)) => range(ranges, count, glyph).map(|(_, class)| class),
        _ => None,
    };
    class.unwrap_or(0)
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
/// in font units, and how many regions were summed for it; fails on a read past
/// the table. A hinting table's pixels turn into font units truncated towards
/// 0; a size it does not cover, size 0, and a format OpenType does not define
/// add 0. O(r) for the delta set's r regions.
pub fn device_delta(
    data: &[u8],
    ppem: u16,
    upem: u16,
    store: Option<&Store>,
    scalars: &[f32],
) -> Result<(f32, usize)> {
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
    /// The index of the first record whose conditions all hold at the
    /// normalized `coords`. O(r × c) for r records of c conditions.
    pub fn find(&self, coords: &[i32]) -> Option<u32> {
        let count = u32_at(self.data, 4).ok()?;
        (0..count).find(|&i| self.matches(i, coords).unwrap_or(false))
    }

    /// Whether record `record`'s conditions hold. O(c).
    fn matches(&self, record: u32, coords: &[i32]) -> Result<bool> {
        let at = 8 + 8 * record as usize;
        let set = match u32_at(self.data, at)? {
            0 => return Ok(true),
            offset => from(self.data, offset as usize)?,
        };
        let count = usize::from(u16_at(set, 0)?);
        for i in 0..count {
            // A null condition holds, as in HarfBuzz.
            let condition = match u32_at(set, 2 + 4 * i)? {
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

    /// The alternate table of feature `feature` under record `record`, the
    /// first the record lists for it, in whatever order. O(s) for s
    /// substitutions.
    pub fn substitute(&self, record: u32, feature: u16) -> Option<Feature<'a>> {
        self.substitutions(record)
            .find(|&(index, _)| index == feature)?
            .1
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
        let count = usize::from(u16_at(table, 4).unwrap_or(0));
        (0..count).map_while(move |i| {
            let at = 6 + 6 * i;
            let alternate = match u32_at(table, at + 2).ok()? {
                0 => Some(Feature { lookups: &[] }),
                offset => from(table, offset as usize).and_then(Feature::new).ok(),
            };
            Some((u16_at(table, at).ok()?, alternate))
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
    /// The table in `data`, versions 1.0 to 1.3. O(1).
    pub fn parse(data: &'a [u8]) -> Result<Gdef<'a>> {
        let major = u16_at(data, 0)?;
        let minor = u16_at(data, 2)?;
        if major != 1 {
            return Err(Error::Unsupported("GDEF version"));
        }
        let classes = offset16(data, 4)?;
        // A caret list past the table drops alone, not the table.
        let lig_carets = offset16(data, 8).ok().flatten();
        let mark_classes = offset16(data, 10)?;
        let mark_sets = if minor >= 2 {
            offset16(data, 12)?
        } else {
            None
        };
        let store = if minor >= 3 {
            match u32_at(data, 14)? {
                0 => None,
                offset => Some(from(data, offset as usize)?),
            }
        } else {
            None
        };
        Ok(Gdef {
            classes,
            lig_carets,
            mark_classes,
            mark_sets,
            store,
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

    /// Whether mark glyph set `set` covers `glyph`. O(log n).
    pub fn mark_set_covers(&self, set: u16, glyph: u16) -> bool {
        self.mark_set(set)
            .is_some_and(|table| coverage(table, glyph).is_some())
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
        gsub.u16(1).u16(1).u16(14).u16(38).u16(46).u32(60);
        // Scripts at 14: DFLT null, latn at 28, whose one language system
        // is null.
        gsub.u16(2).tag(b"DFLT").u16(0).tag(b"latn").u16(14);
        gsub.u16(0).u16(1).tag(b"ENG ").u16(0);
        // Features at 38: liga null.
        gsub.u16(1).tag(b"liga").u16(0);
        // Lookups at 46: the first null, the second at 52 with a null
        // subtable.
        gsub.u16(2).u16(0).u16(6);
        gsub.u16(1).u16(0).u16(1).u16(0);
        // FeatureVariations at 60: one record, its condition set at 76
        // holding a null condition, its substitutions at 82 replacing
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
        let empty = table.lookup(0).unwrap();
        assert_eq!((empty.kind, empty.subtable_count()), (0, 0));
        assert_eq!(table.lookup(1).unwrap().subtable(0), Ok(None));
        let variations = table.feature_variations().unwrap();
        assert_eq!(variations.find(&[]), Some(0));
        let substitute = variations.substitute(0, 0).unwrap();
        assert_eq!(substitute.lookups().count(), 0);
    }

    #[test]
    fn substitutions_are_found_in_any_order() {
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
        let lookups = |feature| {
            let substitute = variations.substitute(0, feature)?;
            Some(substitute.lookups().collect::<Vec<u16>>())
        };
        assert_eq!(lookups(3), Some(vec![7]));
        assert_eq!(lookups(1), Some(vec![8]));
        assert_eq!(lookups(4), Some(vec![9]));
        assert_eq!(lookups(2), None);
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
        let mut ranges = Vec::new();
        coverage_ranges(&two, |a, b| ranges.push((a, b)));
        assert_eq!(ranges, [(10, 12), (20, 29)]);
    }

    #[test]
    fn a_glyph_that_a_coverage_in_any_order_finds_lies_in_its_ranges() {
        // The shaper asks a subtable about no glyph outside of them.
        for number in 0..5usize.pow(6) {
            let digits: Vec<u16> = (0..6)
                .map(|place| (number / 5usize.pow(place) % 5) as u16)
                .collect();
            let ranges: Vec<_> = digits.chunks(2).map(|ends| (ends[0], ends[1], 0)).collect();
            for table in [coverage1(&digits), coverage2(&ranges)] {
                let mut covered = 0u8;
                coverage_ranges(&table, |first, last| {
                    (first..=last).for_each(|glyph| covered |= 1 << glyph);
                });
                let found = (0..5).filter(|&glyph| coverage(&table, glyph).is_some());
                let found = found.fold(0, |all, glyph| all | 1u8 << glyph);
                assert_eq!(found & !covered, 0, "{table:?}");
            }
        }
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
    fn truncated_tables_give_what_they_have() {
        // Five glyphs counted, four present.
        let mut one = coverage1(&[3, 7, 9, 200, 300]);
        one.truncate(one.len() - 2);
        assert_eq!(coverage(&one, 3), Some(0));
        assert_eq!(coverage(&one, 9), Some(2));
        assert_eq!(coverage(&one, 200), Some(3));
        assert_eq!(coverage(&one, 300), None);
        // The last range lacks its value.
        let mut two = classes2(&[(1, 4, 7), (9, 9, 2), (20, 30, 5)]);
        two.truncate(two.len() - 2);
        assert_eq!(class(&two, 2), 7);
        assert_eq!(class(&two, 25), 0);
        let mut cut = coverage2(&[(1, 4, 0), (9, 9, 4), (20, 30, 5)]);
        cut.truncate(cut.len() - 3);
        assert_eq!(coverage(&cut, 9), Some(4));
        assert_eq!(coverage(&cut, 25), None);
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
        // Past the table's end, nothing.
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
