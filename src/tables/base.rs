//! `BASE`, the baseline table (`docs/design.md`, Tables and Paragraph
//! layout): for horizontal and vertical text, the baseline tags, and per
//! script its default baseline, its baselines' coordinates, and its
//! min/max extents, which a language system and a feature may override.
//!
//! [`check`] validates a table once per face; a face ignores a malformed
//! one. A [`BaseTable`] reads a face's table at a size and variation
//! instance: every coordinate is its `BaseCoord` value in font units plus,
//! in format 3, its device table's delta, scaled to the size by size /
//! units per em, unrounded. A hinting device table applies at the size
//! rounded to whole pixels per em, its pixels converted to font units as
//! `GPOS`'s are ([`layout::device`]); a VariationIndex table takes its
//! delta from the table's own item variation store (`BASE` 1.1) at the
//! instance. Format 2's contour point is not read, since no outline is
//! hinted, so its coordinate applies, as for `GPOS` anchors.
//!
//! [`Baselines`] are a face's baselines for one script at one size, with
//! the ones OpenType's baseline tag registry and CSS Inline 3 derive from
//! others where the table gives none.

use super::layout::{self, offset16};
use super::var::Store;
use super::{Error, Result, Tag, from, slice, u16_at, u32_at};

/// The default script's tag, whose record serves a script the table does
/// not list.
pub const DFLT: Tag = Tag(*b"DFLT");

/// The units of work [`check`] may spend per byte of the table, each
/// unit a table or record it reads: a table that shares no subtable
/// costs at most one unit per 2 bytes, so 64 leaves room for subtables
/// many records share, while bounding the check by the table's length.
const WORK_PER_BYTE: usize = 64;

/// The least work [`check`] may spend, for small tables.
const MIN_WORK: usize = 1 << 16;

/// A layout direction, whose axis table gives the baselines and extents
/// of text written in it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Axis {
    /// `HorizAxis`: y coordinates, for horizontal text.
    Horizontal,
    /// `VertAxis`: x coordinates, for vertical text.
    Vertical,
}

/// The big-endian 16-bit word at `at` of `data`, `None` past its end.
/// O(1).
fn word(data: &[u8], at: usize) -> Option<u16> {
    let pair = data.get(at..at.checked_add(2)?)?;
    Some(u16::from_be_bytes([pair[0], pair[1]]))
}

/// The tag at `at` of `data`, `None` past its end. O(1).
fn tag_at(data: &[u8], at: usize) -> Option<Tag> {
    let bytes = data.get(at..at.checked_add(4)?)?;
    Some(Tag([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

/// The data at the 16-bit offset at `at` of `base`, `None` for a null
/// offset or one past the end. O(1).
fn subtable(base: &[u8], at: usize) -> Option<&[u8]> {
    match word(base, at)? {
        0 => None,
        offset => base.get(usize::from(offset)..),
    }
}

/// The index of `tag` among the first `count` records of `size` bytes
/// from `at` of `data`, each starting with its tag, by binary search, as
/// HarfBuzz's `bfind` finds a record in a list sorted by tag. O(log n)
/// for n records.
fn find(data: &[u8], at: usize, count: u16, size: usize, tag: Tag) -> Option<usize> {
    let (mut low, mut high) = (0, usize::from(count));
    while low < high {
        let middle = low + (high - low) / 2;
        let found = tag_at(data, at + size * middle)?;
        match found.cmp(&tag) {
            std::cmp::Ordering::Less => low = middle + 1,
            std::cmp::Ordering::Greater => high = middle,
            std::cmp::Ordering::Equal => return Some(middle),
        }
    }
    None
}

/// What turns `BaseCoord` values into lengths at a size.
#[derive(Clone, Copy, Debug)]
struct Scale<'a> {
    /// The size over units per em.
    factor: f32,
    /// Hinting device tables' pixels per em, 0 for none.
    ppem: u16,
    upem: u16,
    store: Option<Store<'a>>,
    scalars: &'a [f32],
}

impl Scale<'_> {
    /// The coordinate of the `BaseCoord` table `data`, scaled; `None` in
    /// a format other than 1 to 3 or past the data. O(r) for its delta
    /// set's r regions.
    fn coordinate(&self, data: &[u8]) -> Option<f32> {
        let value = f32::from(word(data, 2)? as i16);
        let delta = match word(data, 0)? {
            1 | 2 => 0.0,
            3 => subtable(data, 4).map_or(0.0, |device| {
                layout::device(
                    device,
                    self.ppem,
                    self.upem,
                    self.store.as_ref(),
                    self.scalars,
                )
            }),
            _ => return None,
        };
        Some((value + delta) * self.factor)
    }
}

/// A `BASE` table at a size and variation instance, read through the
/// [`BaseAxis`] of each layout direction.
#[derive(Clone, Copy, Debug)]
pub struct BaseTable<'a> {
    horizontal: Option<&'a [u8]>,
    vertical: Option<&'a [u8]>,
    scale: Scale<'a>,
}

impl<'a> BaseTable<'a> {
    /// The table `data`, which [`check`] accepted, of a face of `upem`
    /// units per em at `size` device pixels per em, its VariationIndex
    /// deltas from `store`, its own ([`variation_store`]), under the
    /// instance's region `scalars`. O(1).
    pub fn new(
        data: &'a [u8],
        upem: u16,
        size: f32,
        store: Option<Store<'a>>,
        scalars: &'a [f32],
    ) -> BaseTable<'a> {
        let ppem = if size >= 0.5 {
            super::round(size).min(f32::from(u16::MAX)) as u16
        } else {
            0
        };
        BaseTable {
            horizontal: subtable(data, 4),
            vertical: subtable(data, 6),
            scale: Scale {
                factor: size / f32::from(upem.max(1)),
                ppem,
                upem,
                store,
                scalars,
            },
        }
    }

    /// The axis table of `axis`, `None` when the table has none. O(1).
    pub fn axis(&self, axis: Axis) -> Option<BaseAxis<'a>> {
        let data = match axis {
            Axis::Horizontal => self.horizontal,
            Axis::Vertical => self.vertical,
        }?;
        Some(BaseAxis {
            tags: subtable(data, 0).unwrap_or(&[]),
            scripts: subtable(data, 2).unwrap_or(&[]),
            scale: self.scale,
        })
    }
}

/// The item variation store of the `BASE` table `data`, that of version
/// 1.1, `None` in version 1.0, without one, or with one that does not
/// parse. O(1).
pub fn variation_store(data: &[u8]) -> Option<Store<'_>> {
    if word(data, 2)? == 0 {
        return None;
    }
    match u32_at(data, 8).ok()? {
        0 => None,
        offset => Store::new(data.get(offset as usize..)?).ok(),
    }
}

/// An axis table: its `BaseTagList` and `BaseScriptList`.
#[derive(Clone, Copy, Debug)]
pub struct BaseAxis<'a> {
    /// The tag list, empty when null.
    tags: &'a [u8],
    /// The script list, empty when null.
    scripts: &'a [u8],
    scale: Scale<'a>,
}

impl<'a> BaseAxis<'a> {
    /// The baseline tags of its `BaseTagList`, in order. O(1) per tag.
    pub fn baseline_tags(&self) -> impl Iterator<Item = Tag> + 'a {
        let tags = self.tags;
        let count = word(tags, 0).unwrap_or(0);
        (0..usize::from(count)).map_while(move |index| tag_at(tags, 2 + 4 * index))
    }

    /// The script tags of its `BaseScriptList`, in order. O(1) per tag.
    pub fn script_tags(&self) -> impl Iterator<Item = Tag> + 'a {
        let scripts = self.scripts;
        let count = word(scripts, 0).unwrap_or(0);
        (0..usize::from(count)).map_while(move |index| tag_at(scripts, 2 + 6 * index))
    }

    /// The `BaseScript` table of script `tag`, `None` when the list has
    /// no record of it, or its record's offset is null. O(log s) for s
    /// scripts.
    pub fn script(&self, tag: Tag) -> Option<BaseScript<'a>> {
        let index = find(self.scripts, 2, word(self.scripts, 0)?, 6, tag)?;
        Some(BaseScript {
            data: subtable(self.scripts, 2 + 6 * index + 4)?,
            tags: self.tags,
            scale: self.scale,
        })
    }
}

/// Min/max extents: the lowest and highest coordinates of a script's
/// glyphs, each `None` where the table gives none.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MinMax {
    pub min: Option<f32>,
    pub max: Option<f32>,
}

/// A script's `BaseScript` table: its `BaseValues`, its default `MinMax`,
/// and its language systems' `MinMax` tables.
#[derive(Clone, Copy, Debug)]
pub struct BaseScript<'a> {
    data: &'a [u8],
    /// Its axis's tag list, which its baseline coordinates follow.
    tags: &'a [u8],
    scale: Scale<'a>,
}

impl<'a> BaseScript<'a> {
    /// The tag of its default baseline, which its glyphs align by: the
    /// tag list's entry at `BaseValues`' `defaultBaselineIndex`, `None`
    /// without `BaseValues` or with an index past the list. O(1).
    pub fn default_baseline(&self) -> Option<Tag> {
        let index = usize::from(word(subtable(self.data, 0)?, 0)?);
        if index >= usize::from(word(self.tags, 0)?) {
            return None;
        }
        tag_at(self.tags, 2 + 4 * index)
    }

    /// The coordinate of baseline `tag`: the `BaseCoord` of `BaseValues`
    /// at the tag's index in the tag list, found by binary search; `None`
    /// without `BaseValues`, for a tag the list lacks, past
    /// `baseCoordCount`, or for a null offset. O(log t + r) for t tags
    /// and the delta set's r regions.
    pub fn baseline(&self, tag: Tag) -> Option<f32> {
        let values = subtable(self.data, 0)?;
        let index = find(self.tags, 2, word(self.tags, 0)?, 4, tag)?;
        if index >= usize::from(word(values, 2)?) {
            return None;
        }
        self.scale.coordinate(subtable(values, 4 + 2 * index)?)
    }

    /// The `MinMax` table of language system `tag`, by binary search.
    /// O(log l) for l language systems.
    fn language(&self, tag: Tag) -> Option<&'a [u8]> {
        let index = find(self.data, 6, word(self.data, 4)?, 6, tag)?;
        subtable(self.data, 6 + 6 * index + 4)
    }

    /// The extents for `language` with `feature` on: each of min and max
    /// from the first that gives it of the language system's
    /// `FeatMinMax` record of the feature, its `MinMax`, the default
    /// `MinMax`'s record of the feature, and the default `MinMax`, a null
    /// offset giving none: the `BASE` chapter's procedure puts a language
    /// system's values before the script's and matches its null
    /// coordinate to the script's default, and leaves the default's
    /// feature record against the language system's own values open. O(log l + log f + r) for l language systems, f features,
    /// and the delta set's r regions.
    pub fn min_max(&self, language: Option<Tag>, feature: Option<Tag>) -> MinMax {
        let tables = [
            language.and_then(|tag| self.language(tag)),
            subtable(self.data, 2),
        ];
        let mut out = MinMax::default();
        for table in tables.into_iter().flatten() {
            let record = feature.and_then(|tag| {
                let index = find(table, 6, word(table, 4)?, 8, tag)?;
                Some(6 + 8 * index)
            });
            // The feature's coordinates, then the table's own, whose
            // offsets all count from the table.
            for at in record.map(|at| at + 4).into_iter().chain([0]) {
                let coordinate =
                    |at: usize| subtable(table, at).and_then(|coord| self.scale.coordinate(coord));
                out.min = out.min.or_else(|| coordinate(at));
                out.max = out.max.or_else(|| coordinate(at + 2));
            }
        }
        out
    }
}

/// A baseline, by CSS Inline 3's name, with its OpenType baseline tag.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Baseline {
    /// `romn`: the baseline of alphabetic scripts such as Latin,
    /// Cyrillic, and Greek.
    Alphabetic,
    /// `hang`: the line syllables hang from in Tibetan, Devanagari, and
    /// similar scripts.
    Hanging,
    /// `ideo`: the ideographic em box's bottom.
    IdeographicUnder,
    /// `idtp`: the ideographic em box's top.
    IdeographicOver,
    /// `icfb`: the ideographic character face's bottom.
    IdeographicInkUnder,
    /// `icft`: the ideographic character face's top.
    IdeographicInkOver,
    /// `math`: the line mathematical formulas centre on.
    Math,
}

impl Baseline {
    /// Every baseline, in the order of [`Baseline`].
    pub const ALL: [Baseline; 7] = [
        Baseline::Alphabetic,
        Baseline::Hanging,
        Baseline::IdeographicUnder,
        Baseline::IdeographicOver,
        Baseline::IdeographicInkUnder,
        Baseline::IdeographicInkOver,
        Baseline::Math,
    ];

    /// Its tag in OpenType's baseline tag registry. O(1).
    pub fn tag(self) -> Tag {
        Tag(*match self {
            Baseline::Alphabetic => b"romn",
            Baseline::Hanging => b"hang",
            Baseline::IdeographicUnder => b"ideo",
            Baseline::IdeographicOver => b"idtp",
            Baseline::IdeographicInkUnder => b"icfb",
            Baseline::IdeographicInkOver => b"icft",
            Baseline::Math => b"math",
        })
    }

    /// The baseline of registered tag `tag`, `None` for another. O(1).
    pub fn from_tag(tag: Tag) -> Option<Baseline> {
        Baseline::ALL
            .into_iter()
            .find(|baseline| baseline.tag() == tag)
    }
}

/// A face's baselines for horizontal text in one script at one size:
/// each baseline's height in pixels above the glyphs' origin, `None`
/// where the font does not give it, and the baseline the script's glyphs
/// align by.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Baselines {
    /// The baseline the script's glyphs align by.
    pub dominant: Baseline,
    /// The height of each baseline, in the order of [`Baseline::ALL`].
    heights: [Option<f32>; 7],
}

impl Default for Baselines {
    /// The baselines of a face without `BASE` in an alphabetic script:
    /// the alphabetic baseline at the origin, the others unknown.
    fn default() -> Baselines {
        let mut heights = [None; 7];
        heights[Baseline::Alphabetic as usize] = Some(0.0);
        Baselines {
            dominant: Baseline::Alphabetic,
            heights,
        }
    }
}

impl Baselines {
    /// The baselines of a script from its own `BaseScript` record `own`,
    /// else the default script's, `default_script`, at `em` pixels per em,
    /// where `em_box` is the bottom and top, in pixels, of a CJK face's
    /// ideographic em box from its `OS/2` typographic descender and
    /// ascender. Each baseline is the record's coordinate, and where it
    /// gives none: the alphabetic baseline at the origin (OpenType's
    /// font-wide layout for a script `BASE` does not list, CSS Inline 3's
    /// alphabetic baseline at zero); an ideographic em box edge 1 em from
    /// the other (CSS Inline 3, A.2), else `em_box`'s, as OpenType's
    /// baseline tag registry derives it for a CJK face; the character
    /// face's top as far below the em box's top as its bottom lies above
    /// the em box's bottom (the registry). The dominant baseline is the
    /// record's default baseline, so for a script the table does not list
    /// the default script's, as OpenType lays such a script out by the
    /// font-wide information; else `dominant`. O(log t + r) per baseline
    /// for t baseline tags and the delta set's r regions.
    pub fn new(
        own: Option<BaseScript>,
        default_script: Option<BaseScript>,
        dominant: Baseline,
        em: f32,
        em_box: Option<(f32, f32)>,
    ) -> Baselines {
        let record = own.or(default_script);
        let mut heights = [None; 7];
        for baseline in Baseline::ALL {
            heights[baseline as usize] = record.and_then(|r| r.baseline(baseline.tag()));
        }
        let [alphabetic, _, under, over, ink_under, ink_over, _] = &mut heights;
        alphabetic.get_or_insert(0.0);
        match (*under, *over, em_box) {
            (Some(bottom), None, _) => *over = Some(bottom + em),
            (None, Some(top), _) => *under = Some(top - em),
            (None, None, Some((bottom, top))) => (*under, *over) = (Some(bottom), Some(top)),
            _ => {}
        }
        if let (Some(face_bottom), None, Some(bottom), Some(top)) =
            (*ink_under, *ink_over, *under, *over)
        {
            *ink_over = Some(top - (face_bottom - bottom));
        }
        let dominant = record
            .and_then(|r| r.default_baseline())
            .and_then(Baseline::from_tag)
            .unwrap_or(dominant);
        Baselines { dominant, heights }
    }

    /// The height of `baseline` above the origin, `None` where the face
    /// does not give it. O(1).
    pub fn get(&self, baseline: Baseline) -> Option<f32> {
        self.heights[baseline as usize]
    }

    /// The height of the alphabetic baseline, which every face gives.
    /// O(1).
    pub fn alphabetic(&self) -> f32 {
        self.heights[Baseline::Alphabetic as usize].unwrap_or(0.0)
    }
}

/// Spends `units` of [`check`]'s work, failing once it is spent. O(1).
fn charge(work: &mut usize, units: usize) -> Result<()> {
    *work = work
        .checked_sub(units)
        .ok_or(Error::Limit("BASE check work"))?;
    Ok(())
}

/// Checks that every axis table, tag list, script list, `BaseScript`,
/// `BaseValues`, `MinMax`, `BaseCoord`, and device table of the `BASE`
/// table `data`, and its item variation store's header and region list,
/// lie within it, that its major version is 1, and that every `BaseCoord`
/// is in format 1, 2, or 3. Values and the order of tags are not checked:
/// a list out of order finds fewer records by binary search. A table
/// whose check would spend more than [`WORK_PER_BYTE`] units of work per
/// byte, or [`MIN_WORK`], each unit a table or record read, fails over a
/// limit, which bounds the work of subtables that many records share.
/// O(n) for the table's n bytes.
pub fn check(data: &[u8]) -> Result<()> {
    if u16_at(data, 0)? != 1 {
        return Err(Error::Unsupported("BASE version"));
    }
    let minor = u16_at(data, 2)?;
    let mut work = data.len().saturating_mul(WORK_PER_BYTE).max(MIN_WORK);
    for at in [4, 6] {
        if let Some(axis) = offset16(data, at)? {
            check_axis(axis, &mut work)?;
        }
    }
    if minor >= 1 {
        let offset = u32_at(data, 8)?;
        if offset != 0 {
            Store::new(from(data, offset as usize)?)?;
        }
    }
    Ok(())
}

/// Checks an axis table, its tag list, and its scripts. O(its work).
fn check_axis(axis: &[u8], work: &mut usize) -> Result<()> {
    charge(work, 1)?;
    slice(axis, 0, 4)?;
    if let Some(tags) = offset16(axis, 0)? {
        slice(tags, 2, 4 * usize::from(u16_at(tags, 0)?))?;
    }
    let Some(scripts) = offset16(axis, 2)? else {
        return Ok(());
    };
    let count = usize::from(u16_at(scripts, 0)?);
    slice(scripts, 2, 6 * count)?;
    for index in 0..count {
        charge(work, 1)?;
        if let Some(script) = offset16(scripts, 2 + 6 * index + 4)? {
            check_script(script, work)?;
        }
    }
    Ok(())
}

/// Checks a `BaseScript` table and what it points to. O(its work).
fn check_script(script: &[u8], work: &mut usize) -> Result<()> {
    charge(work, 1)?;
    slice(script, 0, 6)?;
    if let Some(values) = offset16(script, 0)? {
        charge(work, 1)?;
        let count = usize::from(u16_at(values, 2)?);
        slice(values, 4, 2 * count)?;
        for index in 0..count {
            check_coordinate(values, 4 + 2 * index, work)?;
        }
    }
    if let Some(table) = offset16(script, 2)? {
        check_min_max(table, work)?;
    }
    let languages = usize::from(u16_at(script, 4)?);
    slice(script, 6, 6 * languages)?;
    for index in 0..languages {
        charge(work, 1)?;
        if let Some(table) = offset16(script, 6 + 6 * index + 4)? {
            check_min_max(table, work)?;
        }
    }
    Ok(())
}

/// Checks a `MinMax` table and its feature records. O(its work).
fn check_min_max(table: &[u8], work: &mut usize) -> Result<()> {
    charge(work, 1)?;
    let features = usize::from(u16_at(table, 4)?);
    slice(table, 6, 8 * features)?;
    for at in [0, 2] {
        check_coordinate(table, at, work)?;
    }
    for index in 0..features {
        for at in [4, 6] {
            check_coordinate(table, 6 + 8 * index + at, work)?;
        }
    }
    Ok(())
}

/// Checks the `BaseCoord` table at the 16-bit offset at `at` of `base`,
/// if not null, and its device table. O(1).
fn check_coordinate(base: &[u8], at: usize, work: &mut usize) -> Result<()> {
    charge(work, 1)?;
    let Some(coordinate) = offset16(base, at)? else {
        return Ok(());
    };
    match u16_at(coordinate, 0)? {
        1 => slice(coordinate, 0, 4).map(|_| ()),
        2 => slice(coordinate, 0, 8).map(|_| ()),
        3 => {
            slice(coordinate, 0, 6)?;
            let Some(device) = offset16(coordinate, 4)? else {
                return Ok(());
            };
            let start = u16_at(device, 0)?;
            let end = u16_at(device, 2)?;
            if let format @ 1..=3 = u16_at(device, 4)? {
                if start <= end {
                    let bits = (usize::from(end - start) + 1) << format;
                    slice(device, 6, 2 * bits.div_ceil(16))?;
                }
            }
            Ok(())
        }
        _ => Err(Error::Malformed("BaseCoord format")),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::tables::TRUNCATED;
    use crate::tables::tests::Bytes;
    use crate::tables::var::tests::store;

    /// `head` with its 16-bit offset fields at the positions given pointed
    /// at the child tables, appended in order. O(n) for n bytes.
    pub(crate) fn parent(mut head: Vec<u8>, children: Vec<(usize, Vec<u8>)>) -> Vec<u8> {
        for (at, child) in children {
            let offset = u16::try_from(head.len()).expect("a 16-bit offset");
            head[at..at + 2].copy_from_slice(&offset.to_be_bytes());
            head.extend(child);
        }
        head
    }

    /// A `BaseCoord` table of format 1. O(1).
    pub(crate) fn coord1(value: i16) -> Vec<u8> {
        let mut out = Bytes::default();
        out.u16(1).i16(value);
        out.0
    }

    /// A `BaseCoord` table of format 2, on contour point `point` of
    /// `glyph`. O(1).
    fn coord2(value: i16, glyph: u16, point: u16) -> Vec<u8> {
        let mut out = Bytes::default();
        out.u16(2).i16(value).u16(glyph).u16(point);
        out.0
    }

    /// A `BaseCoord` table of format 3 with `device`. O(n).
    pub(crate) fn coord3(value: i16, device: Option<Vec<u8>>) -> Vec<u8> {
        let mut out = Bytes::default();
        out.u16(3).i16(value).u16(0);
        parent(out.0, device.map(|d| vec![(4, d)]).unwrap_or_default())
    }

    /// A format 1 device table from size `start` of 2-bit `deltas`. O(n).
    fn device1(start: u16, deltas: &[i8]) -> Vec<u8> {
        let mut out = Bytes::default();
        out.u16(start).u16(start + deltas.len() as u16 - 1).u16(1);
        for chunk in deltas.chunks(8) {
            let mut word = 0u16;
            for (i, &delta) in chunk.iter().enumerate() {
                word |= (delta as u16 & 3) << (14 - 2 * i);
            }
            out.u16(word);
        }
        out.0
    }

    /// A VariationIndex table of `outer`, `inner`. O(1).
    pub(crate) fn variation_index(outer: u16, inner: u16) -> Vec<u8> {
        let mut out = Bytes::default();
        out.u16(outer).u16(inner).u16(0x8000);
        out.0
    }

    /// A `BaseValues` table of default baseline index `default` and the
    /// coordinates given, `None` for a null offset. O(n).
    pub(crate) fn values(default: u16, coords: Vec<Option<Vec<u8>>>) -> Vec<u8> {
        let mut head = Bytes::default();
        head.u16(default).u16(coords.len() as u16);
        for _ in &coords {
            head.u16(0);
        }
        let children = coords
            .into_iter()
            .enumerate()
            .filter_map(|(i, coord)| Some((4 + 2 * i, coord?)))
            .collect();
        parent(head.0, children)
    }

    /// A feature's min/max record: its tag and coordinates.
    type Feature = (&'static [u8; 4], Option<Vec<u8>>, Option<Vec<u8>>);

    /// A `MinMax` table. O(n).
    fn min_max(min: Option<Vec<u8>>, max: Option<Vec<u8>>, features: Vec<Feature>) -> Vec<u8> {
        let mut head = Bytes::default();
        head.u16(0).u16(0).u16(features.len() as u16);
        let mut children = vec![(0, min), (2, max)];
        for (i, (tag, min, max)) in features.into_iter().enumerate() {
            head.tag(tag).u16(0).u16(0);
            children.push((6 + 8 * i + 4, min));
            children.push((6 + 8 * i + 6, max));
        }
        let children = children
            .into_iter()
            .filter_map(|(at, child)| Some((at, child?)))
            .collect();
        parent(head.0, children)
    }

    /// A `BaseScript` table with its language systems' `MinMax` tables.
    /// O(n).
    pub(crate) fn script(
        values: Option<Vec<u8>>,
        default: Option<Vec<u8>>,
        languages: Vec<(&[u8; 4], Vec<u8>)>,
    ) -> Vec<u8> {
        let mut head = Bytes::default();
        head.u16(0).u16(0).u16(languages.len() as u16);
        let mut children = vec![(0, values), (2, default)];
        for (i, (tag, table)) in languages.into_iter().enumerate() {
            head.tag(tag).u16(0);
            children.push((6 + 6 * i + 4, Some(table)));
        }
        let children = children
            .into_iter()
            .filter_map(|(at, child)| Some((at, child?)))
            .collect();
        parent(head.0, children)
    }

    /// An axis table of baseline `tags`, a null tag list for `None`, and
    /// `scripts`. O(n).
    pub(crate) fn axis(tags: Option<&[&[u8; 4]]>, scripts: Vec<(&[u8; 4], Vec<u8>)>) -> Vec<u8> {
        let mut list = Bytes::default();
        list.u16(scripts.len() as u16);
        for (tag, _) in &scripts {
            list.tag(tag).u16(0);
        }
        let records = scripts
            .into_iter()
            .enumerate()
            .map(|(i, (_, table))| (2 + 6 * i + 4, table))
            .collect();
        let list = parent(list.0, records);
        let mut children = Vec::new();
        if let Some(tags) = tags {
            let mut tag_list = Bytes::default();
            tag_list.u16(tags.len() as u16);
            for tag in tags {
                tag_list.tag(tag);
            }
            children.push((0, tag_list.0));
        }
        children.push((2, list));
        parent(vec![0; 4], children)
    }

    /// A `BASE` table of the axes, version 1.1 with `store`, else 1.0.
    /// O(n).
    pub(crate) fn base(
        horizontal: Option<Vec<u8>>,
        vertical: Option<Vec<u8>>,
        store: Option<Vec<u8>>,
    ) -> Vec<u8> {
        let mut head = Bytes::default();
        head.u16(1).u16(u16::from(store.is_some())).u16(0).u16(0);
        if store.is_some() {
            head.u32(0);
        }
        let children = [(4, horizontal), (6, vertical)]
            .into_iter()
            .filter_map(|(at, child)| Some((at, child?)))
            .collect();
        let mut out = parent(head.0, children);
        if let Some(store) = store {
            let at = out.len() as u32;
            out[8..12].copy_from_slice(&at.to_be_bytes());
            out.extend(store);
        }
        out
    }

    const TAGS: [&[u8; 4]; 3] = [b"hang", b"ideo", b"romn"];

    /// The table of the `BASE` chapter's Examples 1 to 4 (2048 units per
    /// em): Cyrillic, Devanagari, Han, and Latin horizontally, the
    /// Russian language system and its `titl` feature; Han vertically.
    fn example() -> Vec<u8> {
        let all = |default: u16, coords: [i16; 3]| {
            Some(values(
                default,
                coords.into_iter().map(|c| Some(coord1(c))).collect(),
            ))
        };
        let cyrillic = script(
            all(2, [1500, -288, 0]),
            Some(min_max(Some(coord1(-200)), Some(coord1(1800)), vec![])),
            vec![(
                b"RUS ",
                min_max(
                    Some(coord1(-248)),
                    None,
                    vec![(b"titl", Some(coord1(-296)), Some(coord1(2100)))],
                ),
            )],
        );
        let horizontal = axis(
            Some(&TAGS),
            vec![
                (b"cyrl", cyrillic),
                (b"devn", script(all(0, [1500, -288, 0]), None, vec![])),
                (b"hani", script(all(1, [1500, -288, 0]), None, vec![])),
                (b"latn", script(all(2, [1500, -288, 0]), None, vec![])),
            ],
        );
        let vertical = axis(
            Some(&[b"ideo"]),
            vec![(b"hani", script(all(0, [0, 0, 0]), None, vec![]))],
        );
        base(Some(horizontal), Some(vertical), None)
    }

    fn table(data: &[u8], size: f32) -> BaseTable<'_> {
        BaseTable::new(data, 2048, size, None, &[])
    }

    #[test]
    fn reads_the_chapters_examples() {
        let data = example();
        check(&data).unwrap();
        let base = table(&data, 2048.0);
        let horizontal = base.axis(Axis::Horizontal).unwrap();
        let tags: Vec<Tag> = horizontal.baseline_tags().collect();
        assert_eq!(tags, TAGS.map(|t| Tag(*t)));
        let scripts: Vec<Tag> = horizontal.script_tags().collect();
        assert_eq!(scripts.len(), 4);
        let cyrillic = horizontal.script(Tag(*b"cyrl")).unwrap();
        assert_eq!(cyrillic.default_baseline(), Some(Tag(*b"romn")));
        assert_eq!(cyrillic.baseline(Tag(*b"hang")), Some(1500.0));
        assert_eq!(cyrillic.baseline(Tag(*b"ideo")), Some(-288.0));
        assert_eq!(cyrillic.baseline(Tag(*b"romn")), Some(0.0));
        // A tag the list lacks has no coordinate.
        assert_eq!(cyrillic.baseline(Tag(*b"math")), None);
        let han = horizontal.script(Tag(*b"hani")).unwrap();
        assert_eq!(han.default_baseline(), Some(Tag(*b"ideo")));
        assert!(horizontal.script(Tag(*b"grek")).is_none());
        // Coordinates scale with the size.
        let half = table(&data, 1024.0);
        let cyrillic_half = half.axis(Axis::Horizontal).unwrap();
        let cyrillic_half = cyrillic_half.script(Tag(*b"cyrl")).unwrap();
        assert_eq!(cyrillic_half.baseline(Tag(*b"ideo")), Some(-144.0));
        let vertical = base.axis(Axis::Vertical).unwrap();
        let han = vertical.script(Tag(*b"hani")).unwrap();
        assert_eq!(han.default_baseline(), Some(Tag(*b"ideo")));
        assert!(vertical.script(Tag(*b"latn")).is_none());
    }

    #[test]
    fn min_max_falls_from_feature_to_language_to_the_default() {
        let data = example();
        let base = table(&data, 2048.0);
        let cyrillic = base
            .axis(Axis::Horizontal)
            .unwrap()
            .script(Tag(*b"cyrl"))
            .unwrap();
        let extents = |language: Option<&[u8; 4]>, feature: Option<&[u8; 4]>| {
            cyrillic.min_max(language.map(|t| Tag(*t)), feature.map(|t| Tag(*t)))
        };
        let both = |min: f32, max: f32| MinMax {
            min: Some(min),
            max: Some(max),
        };
        assert_eq!(extents(None, None), both(-200.0, 1800.0));
        // Russian's own minimum; its null maximum is the script's.
        assert_eq!(extents(Some(b"RUS "), None), both(-248.0, 1800.0));
        assert_eq!(extents(Some(b"RUS "), Some(b"titl")), both(-296.0, 2100.0));
        // A feature or language without a record has the next table's.
        assert_eq!(extents(Some(b"RUS "), Some(b"smcp")), both(-248.0, 1800.0));
        assert_eq!(extents(Some(b"SRB "), Some(b"titl")), both(-200.0, 1800.0));
        assert_eq!(extents(None, Some(b"titl")), both(-200.0, 1800.0));
        // A script without MinMax tables has no extents.
        let latin = base
            .axis(Axis::Horizontal)
            .unwrap()
            .script(Tag(*b"latn"))
            .unwrap();
        assert_eq!(latin.min_max(None, None), MinMax::default());
    }

    #[test]
    fn a_default_feature_record_serves_every_language() {
        let default = min_max(
            Some(coord1(-100)),
            Some(coord1(900)),
            vec![(b"sups", None, Some(coord1(1200)))],
        );
        let urdu = min_max(Some(coord1(-150)), None, vec![]);
        let data = base(
            Some(axis(
                Some(&TAGS),
                vec![(b"arab", script(None, Some(default), vec![(b"URD ", urdu)]))],
            )),
            None,
            None,
        );
        check(&data).unwrap();
        let base = table(&data, 2048.0);
        let arabic = base
            .axis(Axis::Horizontal)
            .unwrap()
            .script(Tag(*b"arab"))
            .unwrap();
        let urdu_sups = arabic.min_max(Some(Tag(*b"URD ")), Some(Tag(*b"sups")));
        // Urdu's minimum, then the script-wide feature's maximum.
        assert_eq!(urdu_sups.min, Some(-150.0));
        assert_eq!(urdu_sups.max, Some(1200.0));
        // No values without BaseValues.
        assert_eq!(arabic.default_baseline(), None);
        assert_eq!(arabic.baseline(Tag(*b"romn")), None);
    }

    #[test]
    fn reads_every_coordinate_format() {
        // Sizes 12 to 15 add 1, -1, 1, and 0 pixels.
        let device = device1(12, &[1, -1, 1, 0]);
        let coords = vec![
            Some(coord2(1500, 3, 7)),
            Some(coord3(-288, Some(device))),
            Some(coord3(10, None)),
        ];
        let data = base(
            Some(axis(
                Some(&TAGS),
                vec![(b"latn", script(Some(values(2, coords)), None, vec![]))],
            )),
            None,
            None,
        );
        check(&data).unwrap();
        let at = |size: f32, tag: &[u8; 4]| {
            BaseTable::new(&data, 1000, size, None, &[])
                .axis(Axis::Horizontal)
                .unwrap()
                .script(Tag(*b"latn"))
                .unwrap()
                .baseline(Tag(*tag))
        };
        let near = |found: Option<f32>, expected: f32| {
            found.is_some_and(|found| (found - expected).abs() < 1e-4)
        };
        // Format 2's contour point is not read.
        assert_eq!(at(1000.0, b"hang"), Some(1500.0));
        assert_eq!(at(1000.0, b"romn"), Some(10.0));
        // The device table's pixels, at the size rounded to whole pixels
        // per em, become font units as GPOS's do: 1000 / 12 truncated.
        assert!(near(at(12.0, b"ideo"), (-288.0 + 83.0) * 0.012));
        assert!(near(at(13.0, b"ideo"), (-288.0 - 76.0) * 0.013));
        assert!(near(at(14.4, b"ideo"), (-288.0 + 71.0) * 0.0144));
        assert!(near(at(15.0, b"ideo"), -288.0 * 0.015));
        assert!(near(at(16.0, b"ideo"), -288.0 * 0.016));
        assert_eq!(at(0.0, b"ideo"), Some(0.0));
    }

    #[test]
    fn variation_indexes_take_deltas_from_the_tables_own_store() {
        // Row 0 is a decoy; row 1 moves by 40 units at the region's peak.
        let variation = store(1, &[vec![(0, 16384, 16384)]], &[vec![999], vec![40]], true);
        let coords = vec![
            Some(coord3(-120, Some(variation_index(0, 1)))),
            Some(coord3(880, Some(variation_index(0, 7)))),
            Some(coord3(0, Some(variation_index(0xffff, 0xffff)))),
        ];
        let data = base(
            Some(axis(
                Some(&TAGS),
                vec![(b"hani", script(Some(values(1, coords)), None, vec![]))],
            )),
            None,
            Some(variation),
        );
        check(&data).unwrap();
        let store = variation_store(&data).unwrap();
        let at = |scalars: &[f32], tag: &[u8; 4]| {
            BaseTable::new(&data, 1000, 1000.0, Some(store), scalars)
                .axis(Axis::Horizontal)
                .unwrap()
                .script(Tag(*b"hani"))
                .unwrap()
                .baseline(Tag(*tag))
        };
        assert_eq!(at(&[], b"hang"), Some(-120.0));
        assert_eq!(at(&[0.5], b"hang"), Some(-100.0));
        assert_eq!(at(&[1.0], b"hang"), Some(-80.0));
        // A row past the data, and the index of no variation, move
        // nothing.
        assert_eq!(at(&[1.0], b"ideo"), Some(880.0));
        assert_eq!(at(&[1.0], b"romn"), Some(0.0));
        // Version 1.0 has no store.
        let old = base(Some(axis(Some(&TAGS), vec![])), None, None);
        assert!(variation_store(&old).is_none());
    }

    #[test]
    fn coordinates_past_the_tags_or_the_count_are_absent() {
        let coords = vec![Some(coord1(1)), None];
        let data = base(
            Some(axis(
                Some(&TAGS),
                vec![
                    (b"latn", script(Some(values(3, coords)), None, vec![])),
                    (b"zzzz", Vec::new()),
                ],
            )),
            None,
            None,
        );
        // The empty BaseScript sits where the list ends: its record is
        // checked as a table that does not fit.
        assert_eq!(check(&data), Err(TRUNCATED));
        let base = table(&data, 2048.0);
        let latin = base
            .axis(Axis::Horizontal)
            .unwrap()
            .script(Tag(*b"latn"))
            .unwrap();
        assert_eq!(latin.baseline(Tag(*b"hang")), Some(1.0));
        // A null offset, and an index past baseCoordCount, give none.
        assert_eq!(latin.baseline(Tag(*b"ideo")), None);
        assert_eq!(latin.baseline(Tag(*b"romn")), None);
        // A default index past the tag list names no baseline.
        assert_eq!(latin.default_baseline(), None);
        // Reads past the data give nothing rather than failing.
        assert_eq!(
            base.axis(Axis::Horizontal)
                .unwrap()
                .script(Tag(*b"zzzz"))
                .and_then(|s| s.default_baseline()),
            None
        );
        // A null tag list leaves no baselines.
        let data = super::tests::base(
            Some(axis(
                None,
                vec![(
                    b"latn",
                    script(Some(values(0, vec![Some(coord1(5))])), None, vec![]),
                )],
            )),
            None,
            None,
        );
        check(&data).unwrap();
        let base = table(&data, 2048.0);
        let axis = base.axis(Axis::Horizontal).unwrap();
        assert_eq!(axis.baseline_tags().count(), 0);
        let latin = axis.script(Tag(*b"latn")).unwrap();
        assert_eq!(latin.default_baseline(), None);
        assert_eq!(latin.baseline(Tag(*b"hang")), None);
    }

    #[test]
    fn rejects_malformed_tables() {
        let good = example();
        check(&good).unwrap();
        // Every cut short of the whole table is malformed.
        for length in 0..good.len() {
            assert!(check(&good[..length]).is_err(), "cut at {length}");
        }
        let mut version = good.clone();
        version[1] = 2;
        assert_eq!(check(&version), Err(Error::Unsupported("BASE version")));
        // Offsets past the end, from the header and from an axis.
        let mut header = good.clone();
        header[4..6].copy_from_slice(&0xfff0u16.to_be_bytes());
        assert_eq!(check(&header), Err(TRUNCATED));
        let unknown = base(
            Some(axis(
                Some(&TAGS),
                vec![(
                    b"latn",
                    script(Some(values(0, vec![Some(vec![0, 4, 0, 0])])), None, vec![]),
                )],
            )),
            None,
            None,
        );
        assert_eq!(check(&unknown), Err(Error::Malformed("BaseCoord format")));
        // A format 2 coordinate without its contour point.
        let short = base(
            Some(axis(
                Some(&TAGS),
                vec![(
                    b"latn",
                    script(
                        Some(values(0, vec![Some(vec![0, 2, 0, 0, 0, 1])])),
                        None,
                        vec![],
                    ),
                )],
            )),
            None,
            None,
        );
        assert_eq!(check(&short), Err(TRUNCATED));
        // A device table whose deltas do not fit.
        let mut device = device1(12, &[1, 1, 1, 1, 1, 1, 1, 1, 1]);
        device.truncate(8);
        let long = base(
            Some(axis(
                Some(&TAGS),
                vec![(
                    b"latn",
                    script(
                        Some(values(0, vec![Some(coord3(0, Some(device)))])),
                        None,
                        vec![],
                    ),
                )],
            )),
            None,
            None,
        );
        assert_eq!(check(&long), Err(TRUNCATED));
        // A store past the end, and one that does not parse.
        let mut far = base(Some(axis(Some(&TAGS), vec![])), None, Some(vec![0, 1]));
        assert_eq!(check(&far), Err(TRUNCATED));
        far.truncate(12);
        far[8..12].copy_from_slice(&100u32.to_be_bytes());
        assert_eq!(check(&far), Err(TRUNCATED));
        // An unknown coordinate format reads as absent.
        let unknown_table = table(&unknown, 2048.0);
        let latin = unknown_table
            .axis(Axis::Horizontal)
            .unwrap()
            .script(Tag(*b"latn"))
            .unwrap();
        assert_eq!(latin.baseline(Tag(*b"hang")), None);
    }

    #[test]
    fn reads_garbage_without_failing() {
        // Whatever a table holds, reading it gives values or none.
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        for _ in 0..2000 {
            let mut data = example();
            for _ in 0..4 {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let at = (seed % data.len() as u64) as usize;
                data[at] = (seed >> 32) as u8;
            }
            let _ = check(&data);
            let base = table(&data, 12.0);
            for axis in [Axis::Horizontal, Axis::Vertical] {
                let Some(axis) = base.axis(axis) else {
                    continue;
                };
                let _ = axis.baseline_tags().count();
                for tag in axis.script_tags().collect::<Vec<_>>() {
                    if let Some(script) = axis.script(tag) {
                        let _ = script.default_baseline();
                        for baseline in Baseline::ALL {
                            let _ = script.baseline(baseline.tag());
                        }
                        let _ = script.min_max(Some(Tag(*b"RUS ")), Some(Tag(*b"titl")));
                    }
                }
            }
        }
    }

    /// A table whose `count` scripts share one `BaseScript` of `count`
    /// language systems that share one `MinMax` of `count` features that
    /// share one coordinate. O(count).
    fn shared(count: u16) -> Vec<u8> {
        let n = usize::from(count);
        let mut coordinate = Bytes::default();
        coordinate.u16(1).i16(7);
        let mut table = Bytes::default();
        table.u16(0).u16(0).u16(count);
        let coordinate_at = 6 + 8 * n;
        for _ in 0..n {
            table
                .tag(b"zzzz")
                .u16(coordinate_at as u16)
                .u16(coordinate_at as u16);
        }
        table.bytes(&coordinate.0);
        let mut script = Bytes::default();
        script.u16(0).u16(0).u16(count);
        let table_at = 6 + 6 * n;
        for _ in 0..n {
            script.tag(b"zzzz").u16(table_at as u16);
        }
        script.bytes(&table.0);
        let mut list = Bytes::default();
        list.u16(count);
        let script_at = 2 + 6 * n;
        for _ in 0..n {
            list.tag(b"zzzz").u16(script_at as u16);
        }
        list.bytes(&script.0);
        base(Some(parent(vec![0; 4], vec![(2, list.0)])), None, None)
    }

    #[test]
    fn bounds_the_work_of_shared_subtables() {
        // 20 × 20 × 20 shares, 17,640 units of work, stay within the
        // least bound; 300 × 300 × 300, about 54 million, pass the bound
        // of 64 units per byte, about 386,000 for 6,030 bytes.
        check(&shared(20)).unwrap();
        let large = shared(300);
        assert_eq!(large.len(), 6030);
        assert_eq!(check(&large), Err(Error::Limit("BASE check work")));
    }

    #[test]
    fn derives_baselines_the_table_lacks() {
        let coords = |values: [Option<i16>; 3]| {
            values
                .into_iter()
                .map(|v| v.map(coord1))
                .collect::<Vec<_>>()
        };
        let tags: [&[u8; 4]; 3] = [b"icfb", b"ideo", b"romn"];
        let data = base(
            Some(axis(
                Some(&tags),
                vec![
                    (
                        b"DFLT",
                        script(
                            Some(values(1, coords([Some(-74), Some(-120), Some(0)]))),
                            None,
                            vec![],
                        ),
                    ),
                    (
                        b"hani",
                        script(
                            Some(values(1, coords([None, Some(-120), None]))),
                            None,
                            vec![],
                        ),
                    ),
                    (
                        b"latn",
                        script(
                            Some(values(9, coords([None, None, Some(30)]))),
                            None,
                            vec![],
                        ),
                    ),
                ],
            )),
            None,
            None,
        );
        check(&data).unwrap();
        let base = BaseTable::new(&data, 1000, 1000.0, None, &[]);
        let horizontal = base.axis(Axis::Horizontal).unwrap();
        let get = |tag: &[u8; 4]| horizontal.script(Tag(*tag));
        let dflt = get(b"DFLT");
        // The em box's top is 1 em above its bottom, and the character
        // face's top as far below it as its bottom lies above the box's.
        let han = Baselines::new(get(b"hani"), dflt, Baseline::Alphabetic, 1000.0, None);
        assert_eq!(han.dominant, Baseline::IdeographicUnder);
        assert_eq!(han.get(Baseline::IdeographicUnder), Some(-120.0));
        assert_eq!(han.get(Baseline::IdeographicOver), Some(880.0));
        assert_eq!(han.alphabetic(), 0.0);
        assert_eq!(han.get(Baseline::IdeographicInkUnder), None);
        let dflt_only = Baselines::new(None, dflt, Baseline::Hanging, 1000.0, None);
        // The default script's record gives a script it serves both its
        // coordinates and its dominant baseline.
        assert_eq!(dflt_only.dominant, Baseline::IdeographicUnder);
        assert_eq!(dflt_only.get(Baseline::IdeographicInkUnder), Some(-74.0));
        assert_eq!(dflt_only.get(Baseline::IdeographicInkOver), Some(834.0));
        assert_eq!(dflt_only.get(Baseline::Hanging), None);
        // An index past the tag list leaves the script's dominant baseline.
        let latin = Baselines::new(
            get(b"latn"),
            dflt,
            Baseline::Alphabetic,
            1000.0,
            Some((-100.0, 900.0)),
        );
        assert_eq!(latin.dominant, Baseline::Alphabetic);
        assert_eq!(latin.alphabetic(), 30.0);
        // Without em box values in the record, a CJK face's own.
        assert_eq!(latin.get(Baseline::IdeographicUnder), Some(-100.0));
        assert_eq!(latin.get(Baseline::IdeographicOver), Some(900.0));
        let none = Baselines::new(None, None, Baseline::Alphabetic, 16.0, None);
        assert_eq!(none, Baselines::default());
        assert_eq!(none.get(Baseline::Math), None);
        assert_eq!(
            Baseline::from_tag(Tag(*b"idtp")),
            Some(Baseline::IdeographicOver)
        );
        assert_eq!(Baseline::from_tag(Tag(*b"zzzz")), None);
    }

    /// An `OS/2` table of `version` with the typographic ascender and
    /// descender and code page ranges given. O(1).
    pub(crate) fn os2(version: u16, ascender: i16, descender: i16, code_pages: u32) -> Vec<u8> {
        let mut out = Bytes::default();
        out.u16(version).bytes(&[0; 66]);
        out.i16(ascender).i16(descender).i16(0).u16(0).u16(0);
        out.u32(code_pages).u32(0).bytes(&[0; 10]);
        out.0
    }

    #[test]
    fn faces_give_baselines_per_script_and_ignore_a_malformed_table() {
        use crate::face::dominant_baseline;
        use crate::unicode::props::Script;
        let deva = script(
            Some(values(0, vec![Some(coord1(600)), None, Some(coord1(0))])),
            None,
            vec![],
        );
        let dflt = script(
            Some(values(1, vec![None, Some(coord1(-120)), Some(coord1(0))])),
            None,
            vec![],
        );
        let table = base(
            Some(axis(Some(&TAGS), vec![(b"DFLT", dflt), (b"dev2", deva)])),
            None,
            None,
        );
        let instance = crate::color::tests::face(&[(b"BASE", table.clone())]);
        // Devanagari's `dev2` record, found among its tags.
        let devanagari = instance.baselines(Script::Devanagari, 1000.0);
        assert_eq!(devanagari.dominant, Baseline::Hanging);
        assert_eq!(devanagari.get(Baseline::Hanging), Some(600.0));
        assert_eq!(devanagari.get(Baseline::IdeographicUnder), None);
        // Cyrillic, which the table does not list, reads `DFLT`'s
        // coordinates, at half size, and its dominant baseline.
        let cyrillic = instance.baselines(Script::Cyrillic, 500.0);
        assert_eq!(cyrillic.dominant, Baseline::IdeographicUnder);
        assert_eq!(cyrillic.get(Baseline::IdeographicUnder), Some(-60.0));
        assert_eq!(cyrillic.get(Baseline::IdeographicOver), Some(440.0));
        assert_eq!(
            instance.baselines(Script::Han, 10.0).dominant,
            Baseline::IdeographicUnder
        );
        let axis = instance
            .base(1000.0)
            .unwrap()
            .axis(Axis::Horizontal)
            .unwrap();
        assert!(axis.script(Tag(*b"dev2")).is_some());
        // A malformed table is ignored: no table, the default baselines.
        let mut broken = table;
        broken[1] = 9;
        let instance = crate::color::tests::face(&[(b"BASE", broken)]);
        assert!(instance.base(16.0).is_none());
        let latin = instance.baselines(Script::Latin, 16.0);
        assert_eq!(latin, Baselines::default());
        let han = instance.baselines(Script::Han, 16.0);
        assert_eq!(han.dominant, Baseline::IdeographicUnder);
        assert_eq!(han.get(Baseline::IdeographicUnder), None);
        assert_eq!(dominant_baseline(Script::Tibetan), Baseline::Hanging);
        assert_eq!(
            dominant_baseline(Script::Hiragana),
            Baseline::IdeographicUnder
        );
        assert_eq!(dominant_baseline(Script::Arabic), Baseline::Alphabetic);
    }

    #[test]
    fn a_cjk_faces_em_box_defaults_to_its_typographic_metrics() {
        use crate::unicode::props::Script;
        // Code page 932, JIS: a CJK face; 1252 alone is not.
        let cjk = crate::color::tests::face(&[(b"OS/2", os2(4, 880, -120, 1 << 17 | 1))]);
        let han = cjk.baselines(Script::Han, 500.0);
        assert_eq!(han.get(Baseline::IdeographicUnder), Some(-60.0));
        assert_eq!(han.get(Baseline::IdeographicOver), Some(440.0));
        assert_eq!(han.alphabetic(), 0.0);
        let latin = crate::color::tests::face(&[(b"OS/2", os2(4, 880, -120, 1))]);
        assert_eq!(
            latin
                .baselines(Script::Han, 20.0)
                .get(Baseline::IdeographicUnder),
            None
        );
        // Version 0 has no code page ranges.
        let old = crate::color::tests::face(&[(b"OS/2", os2(0, 880, -120, 1 << 17))]);
        assert_eq!(
            old.baselines(Script::Han, 20.0)
                .get(Baseline::IdeographicUnder),
            None
        );
        // A table's em box comes before the face's.
        let table = base(
            Some(axis(
                Some(&TAGS),
                vec![(
                    b"hani",
                    script(
                        Some(values(1, vec![None, Some(coord1(-100)), None])),
                        None,
                        vec![],
                    ),
                )],
            )),
            None,
            None,
        );
        let both =
            crate::color::tests::face(&[(b"OS/2", os2(4, 880, -120, 1 << 18)), (b"BASE", table)]);
        let han = both.baselines(Script::Han, 1000.0);
        assert_eq!(han.get(Baseline::IdeographicUnder), Some(-100.0));
        assert_eq!(han.get(Baseline::IdeographicOver), Some(900.0));
    }

    #[test]
    fn variable_faces_move_baselines_by_the_tables_own_store() {
        use crate::face::FaceInstance;
        use crate::unicode::props::Script;
        let mut fvar = Bytes::default();
        fvar.u32(0x0001_0000)
            .u16(16)
            .u16(2)
            .u16(1)
            .u16(20)
            .u16(0)
            .u16(8);
        fvar.tag(b"wght").i32(0).i32(0).i32(1 << 16).u16(0).u16(256);
        let variation = store(1, &[vec![(0, 16384, 16384)]], &[vec![999], vec![40]], true);
        let coords = vec![None, Some(coord3(-120, Some(variation_index(0, 1)))), None];
        let table = base(
            Some(axis(
                Some(&TAGS),
                vec![(b"hani", script(Some(values(1, coords)), None, vec![]))],
            )),
            None,
            Some(variation),
        );
        let face = crate::color::tests::face(&[(b"BASE", table), (b"fvar", fvar.0)]);
        let at = |weight: f32| {
            FaceInstance::new(face.face().clone(), &[(Tag(*b"wght"), weight)])
                .baselines(Script::Han, 1000.0)
                .get(Baseline::IdeographicUnder)
        };
        assert_eq!(at(0.0), Some(-120.0));
        assert_eq!(at(0.5), Some(-100.0));
        assert_eq!(at(1.0), Some(-80.0));
    }
}
