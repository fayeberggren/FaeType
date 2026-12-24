//! The variation tables but `gvar`: `fvar`'s axes and named instances,
//! `avar` versions 1 and 2, item variation stores with their delta-set
//! index maps, `HVAR`, `VVAR`, `MVAR`, and `STAT`.
//!
//! Normalized coordinates are 2.14 integers, reached through 16.16 ones
//! as OpenType's "Coordinate scales and normalization" has it and
//! HarfBuzz computes it: a user value is normalized against its axis and
//! rounded to 1/65.536, `avar`'s segment maps interpolate between those
//! integers, version 2 then adds the rounded deltas of its item variation
//! store, evaluated at the mapped coordinates in 2.14, and clamps to
//! [−1, 1], the order of `avar2.md`, and [`to_2_14`] rounds the result for
//! every other table. The segment maps' own result stays as it is, as
//! HarfBuzz and FreeType leave it, where OpenType clamps it to [−1, 1].

use super::{Reader, Result, TRUNCATED, Tag, from, slice, u16_at, u32_at};

/// One in 2.14.
pub const ONE: i32 = 1 << 14;

/// One in 16.16.
const ONE_16_16: i32 = 1 << 16;

/// The most a delta of `avar` version 2 moves a coordinate either way, as
/// in HarfBuzz: from one end of [−1, 1] to the other.
const MOST_DELTA: f32 = 2.0 * ONE_16_16 as f32;

/// A 16.16 coordinate in 2.14, half rounded up. O(1).
pub fn to_2_14(coord: i32) -> i32 {
    (coord + 2) >> 2
}

/// A variation axis of `fvar`, its range widened to take in its default.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Axis {
    pub tag: Tag,
    pub min: f32,
    pub default: f32,
    pub max: f32,
    pub hidden: bool,
    pub name: u16,
}

impl Axis {
    /// `value` normalized to 16.16: clamped to the range, then scaled into
    /// [−1, 0] or [0, 1] from the default, rounded. O(1).
    pub fn normalize(&self, value: f32) -> i32 {
        let value = value.clamp(self.min, self.max);
        let scaled = if value < self.default {
            (value - self.default) / (self.default - self.min)
        } else if value > self.default {
            (value - self.default) / (self.max - self.default)
        } else {
            0.0
        };
        super::round(scaled * ONE_16_16 as f32) as i32
    }
}

/// A named instance of `fvar`.
#[derive(Clone, Debug, PartialEq)]
pub struct NamedInstance {
    pub name: u16,
    pub postscript: Option<u16>,
    /// User coordinates, one per axis.
    pub coordinates: Vec<f32>,
}

/// `fvar`: its axes, and where the records of its named instances lie.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Fvar {
    pub axes: Vec<Axis>,
    instances_at: usize,
    instance_count: u16,
    instance_size: u16,
}

impl Fvar {
    /// O(a) for a axes.
    pub fn parse(data: &[u8]) -> Result<Fvar> {
        let mut reader = Reader::new(data);
        let _version = reader.u32()?;
        let axes_at = usize::from(reader.u16()?);
        let _reserved = reader.u16()?;
        let axis_count = usize::from(reader.u16()?);
        let axis_size = usize::from(reader.u16()?);
        let (instance_count, instance_size) = (reader.u16()?, reader.u16()?);
        let least = 4 + 4 * axis_count;
        if axis_size < 20 || usize::from(instance_size) < least {
            return Err(super::Error::Malformed("fvar record sizes"));
        }
        let mut axes = Vec::with_capacity(axis_count.min(data.len() / 20));
        for index in 0..axis_count {
            let mut axis = Reader::at(data, axes_at + index * axis_size)?;
            let tag = axis.tag()?;
            let (min, default, max) = (axis.fixed()?, axis.fixed()?, axis.fixed()?);
            let flags = axis.u16()?;
            let name = axis.u16()?;
            axes.push(Axis {
                tag,
                min: min.min(default),
                default,
                max: max.max(default),
                hidden: flags & 1 != 0,
                name,
            });
        }
        let instances_at = axes_at + axis_count * axis_size;
        if let Some(last) = usize::from(instance_count).checked_sub(1) {
            let size = usize::from(instance_size);
            // A record is read up to its PostScript name, if it has one.
            let read = if size < least + 2 { least } else { least + 2 };
            slice(data, instances_at + last * size, read)?;
        }
        Ok(Fvar {
            axes,
            instances_at,
            instance_count,
            instance_size,
        })
    }

    /// The named instances in `data`, the table that [`Fvar::parse`] read,
    /// each as it is asked for. O(a) for one of a axes.
    pub fn instances<'a>(&self, data: &'a [u8]) -> impl Iterator<Item = NamedInstance> + use<'a> {
        let (at, size) = (self.instances_at, usize::from(self.instance_size));
        let axes = self.axes.len();
        (0..usize::from(self.instance_count)).filter_map(move |index| {
            let mut record = Reader::at(data, at + index * size).ok()?;
            let name = record.u16().ok()?;
            let _flags = record.u16().ok()?;
            let coordinates = (0..axes)
                .map(|_| record.fixed().ok())
                .collect::<Option<_>>()?;
            let postscript = (size >= 6 + 4 * axes).then(|| record.u16().ok()).flatten();
            Some(NamedInstance {
                name,
                postscript,
                coordinates,
            })
        })
    }
}

/// `avar`: a segment map per axis, and for version 2 an item variation
/// store and its index map.
#[derive(Clone, Copy, Debug)]
pub struct Avar<'a> {
    data: &'a [u8],
    axes: usize,
    /// Version 2's index map and store, offsets from the table's start.
    v2: Option<(u32, u32)>,
}

impl<'a> Avar<'a> {
    /// The table for `axes` axes; one whose segment maps do not fit it is
    /// rejected. O(a) for a axes.
    pub fn new(data: &'a [u8], axes: usize) -> Result<Avar<'a>> {
        let mut reader = Reader::new(data);
        let major = reader.u16()?;
        reader.skip(4)?;
        if usize::from(reader.u16()?) != axes || !(1..=2).contains(&major) {
            return Err(super::Error::Malformed("avar axis count"));
        }
        for _ in 0..axes {
            let count = usize::from(reader.u16()?);
            reader.skip(4 * count)?;
        }
        let v2 = if major == 2 {
            Some((reader.u32()?, reader.u32()?))
        } else {
            None
        };
        Ok(Avar { data, axes, v2 })
    }

    /// Maps the 16.16 `coords` in place through the segment maps, then
    /// version 2's deltas. O(a × (log m + r + k)) for a axes, m mappings
    /// per axis, r regions of version 2's store, and k of a delta set.
    pub fn map(&self, coords: &mut [i32]) {
        let mut at = 8;
        for coord in coords.iter_mut().take(self.axes) {
            let count = usize::from(u16_at(self.data, at).unwrap_or(0));
            *coord = segment_map(&self.data[at + 2..at + 2 + 4 * count], *coord);
            at += 2 + 4 * count;
        }
        let Some((map_at, store_at)) = self.v2 else {
            return;
        };
        let part = |at: u32| {
            (at != 0)
                .then(|| from(self.data, at as usize).ok())
                .flatten()
        };
        let map = part(map_at);
        let store = part(store_at).and_then(|data| Store::new(data).ok());
        let rounded: Vec<i32> = coords.iter().copied().map(to_2_14).collect();
        let scalars = store.map_or(Vec::new(), |store| store.scalars(&rounded));
        for (axis, coord) in (0..).zip(coords) {
            let index = map.map_or(axis, |map| map_index(map, axis));
            let delta = 4.0 * store.map_or(0.0, |store| store.delta(index, &scalars));
            let delta = super::round(delta.clamp(-MOST_DELTA, MOST_DELTA)) as i32;
            *coord = (*coord + delta).clamp(-ONE_16_16, ONE_16_16);
        }
    }
}

/// The 16.16 `value` through a segment map of 2.14 `from`, `to` pairs that
/// ascend by `from` (OpenType, `avar`, Segment maps record): linear between
/// two mappings, half rounded up.
///
/// Two rules are HarfBuzz's, not OpenType's, which leaves an axis unmapped
/// where −1, 0, or 1 has no mapping, and lets one that does not ascend be
/// ignored. Past the first or last mapping, a value moves as far as that one
/// moves its own coordinate. Where mappings repeat a coordinate, the segment
/// on either side runs to the nearest of them, and at the coordinate itself
/// the middle one of three holds; of any other number, the first above 0,
/// the last below 0, and at 0 the one of these two that moves it less, the
/// last if they tie. A mapping of −1 to −1 that is the first among them, or
/// of 1 to 1 that is the last, gives way to the others. O(log m) for m
/// mappings.
fn segment_map(map: &[u8], value: i32) -> i32 {
    let from = |&[a, b, ..]: &[u8; 4]| 4 * i32::from(i16::from_be_bytes([a, b]));
    let to = |&[.., c, d]: &[u8; 4]| 4 * i32::from(i16::from_be_bytes([c, d]));
    let mappings = map.as_chunks::<4>().0;
    let (below, rest) = mappings.split_at(mappings.partition_point(|m| from(m) < value));
    let (here, above) = rest.split_at(rest.partition_point(|m| from(m) == value));
    // −1 to −1 first, or 1 to 1 last.
    let here = match here {
        [[0xc0, 0, 0xc0, 0], others @ ..] | [others @ .., [0x40, 0, 0x40, 0]]
            if !others.is_empty() =>
        {
            others
        }
        _ => here,
    };
    match (here, below.last(), above.first()) {
        ([one], ..) | ([_, one, _], ..) => to(one),
        ([first, .., last], ..) => {
            let nearer = value == 0 && to(first).abs() < to(last).abs();
            to(if value > 0 || nearer { first } else { last })
        }
        ([], Some(a), Some(b)) => {
            let (run, rise) = (from(b) - from(a), to(b) - to(a));
            let risen = rise as f32 * (value - from(a)) as f32 / run as f32;
            super::round(to(a) as f32 + risen) as i32
        }
        ([], Some(end), None) | ([], None, Some(end)) => value + to(end) - from(end),
        ([], None, None) => value,
    }
}

/// The delta-set index of `index` in a delta-set index map, as
/// `IndexMap::get` gives it. O(1).
pub fn map_index(map: &[u8], index: u32) -> u32 {
    IndexMap::new(map).get(index)
}

/// A delta-set index map with its header read once, for the many lookups
/// of a varied face's advances.
#[derive(Clone, Copy, Debug)]
pub(crate) struct IndexMap<'a> {
    map: &'a [u8],
    /// Where the entries start, each entry's bytes, its inner index's
    /// bits, and the entry count; 0 entries for a header that does not
    /// fit, which maps every index to itself as an empty map does.
    entries: usize,
    size: usize,
    inner_bits: u32,
    count: u32,
}

impl<'a> IndexMap<'a> {
    /// The map at the start of `map`. O(1).
    pub(crate) fn new(map: &'a [u8]) -> IndexMap<'a> {
        let header = || -> Result<(usize, u8, u32)> {
            let mut reader = Reader::new(map);
            let format = reader.u8()?;
            let entry_format = reader.u8()?;
            let count = if format == 0 {
                u32::from(reader.u16()?)
            } else {
                reader.u32()?
            };
            Ok((reader.offset(), entry_format, count))
        };
        let (entries, entry_format, count) = header().unwrap_or((0, 0, 0));
        IndexMap {
            map,
            entries,
            size: usize::from((entry_format >> 4) & 3) + 1,
            inner_bits: u32::from(entry_format & 0xf) + 1,
            count,
        }
    }

    /// The delta-set index of `index`: its entry, or the last entry past
    /// the end, or `index` itself in an empty map or past the map's bytes,
    /// as outer index × 2¹⁶ + inner index. O(1).
    pub(crate) fn get(&self, index: u32) -> u32 {
        if self.count == 0 {
            return index;
        }
        let at = self.entries + self.size * index.min(self.count - 1) as usize;
        let Ok(bytes) = super::slice(self.map, at, self.size) else {
            return index;
        };
        let entry = bytes
            .iter()
            .fold(0u32, |value, &byte| value << 8 | u32::from(byte));
        (entry >> self.inner_bits) << 16 | (entry & ((1 << self.inner_bits) - 1))
    }
}

/// The most regions of a delta set that [`Store::bounded_delta`] reads. The
/// fonts of the tests and those installed here have up to 84.
const MAX_REGIONS: usize = 1024;

/// An item variation store: its region list and its delta sets.
#[derive(Clone, Copy, Debug)]
pub struct Store<'a> {
    data: &'a [u8],
    regions: usize,
    region_axes: usize,
    datas: usize,
}

impl<'a> Store<'a> {
    /// The store at the start of `data`; one whose region list or data
    /// offsets do not fit is rejected. O(1).
    pub fn new(data: &'a [u8]) -> Result<Store<'a>> {
        let mut reader = Reader::new(data);
        if reader.u16()? != 1 {
            return Err(super::Error::Malformed("item variation store format"));
        }
        let regions_at = reader.u32()? as usize;
        let datas = usize::from(reader.u16()?);
        reader.skip(4 * datas)?;
        let mut regions = Reader::at(data, regions_at)?;
        let region_axes = usize::from(regions.u16()?);
        let region_count = usize::from(regions.u16()?);
        regions.skip(6 * region_axes * region_count)?;
        Ok(Store {
            data,
            regions: region_count,
            region_axes,
            datas,
        })
    }

    /// The store at the start of `data`, which [`Store::new`] accepted
    /// before, as a face that checked it when it opened reads it: without
    /// checking it again. O(1).
    pub(crate) fn checked(data: &'a [u8]) -> Store<'a> {
        debug_assert!(Store::new(data).is_ok());
        let regions_at = u32_at(data, 2).unwrap_or(0) as usize;
        Store {
            data,
            regions: usize::from(u16_at(data, regions_at + 2).unwrap_or(0)),
            region_axes: usize::from(u16_at(data, regions_at).unwrap_or(0)),
            datas: usize::from(u16_at(data, 6).unwrap_or(0)),
        }
    }

    /// The number of its regions. O(1).
    pub fn region_count(&self) -> usize {
        self.regions
    }

    /// The scalar of every region at `coords`; a region past the store's
    /// bytes, which a store [`Store::new`] accepts has none of, scales by
    /// 0. O(r × a) for r regions and a axes.
    pub fn scalars(&self, coords: &[i32]) -> Vec<f32> {
        (0..self.regions)
            .map(|region| (self.region(region)).map_or(0.0, |region| region_scalar(region, coords)))
            .collect()
    }

    /// Region `index` as its bytes, a (start, peak, end) for each axis,
    /// `None` past the store's bytes. O(1).
    pub(crate) fn region(&self, index: usize) -> Option<&'a [u8]> {
        let size = 6 * self.region_axes;
        let start = u32_at(self.data, 2).ok()? as usize + 4 + size * index;
        self.data.get(start..start + size)
    }

    /// The delta of `index`, outer index × 2¹⁶ + inner index, under the
    /// region `scalars`; 0 for an index past the store, or 0xFFFFFFFF, the
    /// index of no variation. O(r) for the delta set's r regions.
    pub fn delta(&self, index: u32, scalars: &[f32]) -> f32 {
        self.delta_set(index, scalars, usize::MAX)
            .map_or(0.0, |(delta, _)| delta)
    }

    /// [`Store::delta`] for what is read again and again, advances and the
    /// values of device tables: 0 for a delta set of more than
    /// `MAX_REGIONS`. With it, the regions summed. O(r) for the delta set's
    /// r regions, at most `MAX_REGIONS`.
    pub fn bounded_delta(&self, index: u32, scalars: &[f32]) -> (f32, usize) {
        self.delta_set(index, scalars, MAX_REGIONS)
            .unwrap_or((0.0, 0))
    }

    /// [`Store::delta`] and the regions summed for it, an error where the
    /// delta set does not fit or has more than `most` regions. O(r) for its
    /// r regions.
    #[inline(always)]
    fn delta_set(&self, index: u32, scalars: &[f32], most: usize) -> Result<(f32, usize)> {
        let mut sum = 0.0;
        let regions = self.each_delta(index, most, |region, delta| {
            sum += delta * scalars.get(region).copied().unwrap_or(0.0);
        })?;
        Ok((sum, regions))
    }

    /// The parts of [`Store::bounded_delta`]: each region of the delta set,
    /// by its number, with its delta. O(r) for its r regions.
    fn deltas(&self, index: u32) -> Vec<(usize, f32)> {
        let mut deltas = Vec::new();
        let read = self.each_delta(index, MAX_REGIONS, |region, delta| {
            deltas.push((region, delta))
        });
        if read.is_err() {
            deltas.clear();
        }
        deltas
    }

    /// Where delta set data `outer` lies, `None` where its offset is null: it
    /// has no regions and no deltas. O(1).
    fn data_at(&self, outer: usize) -> Result<Option<usize>> {
        let at = u32_at(self.data, 8 + 4 * outer)? as usize;
        Ok((at != 0).then_some(at))
    }

    /// Calls `each` with every region of the delta set `index` and its delta,
    /// and returns how many there are, or an error where the set does not fit
    /// or has more than `most`. O(r) for its r regions.
    #[inline(always)]
    fn each_delta(
        &self,
        index: u32,
        most: usize,
        mut each: impl FnMut(usize, f32),
    ) -> Result<usize> {
        let outer = (index >> 16) as usize;
        if index == u32::MAX || outer >= self.datas {
            return Ok(0);
        }
        let Some(data_at) = self.data_at(outer)? else {
            return Ok(0);
        };
        let mut reader = Reader::at(self.data, data_at)?;
        let items = u32::from(reader.u16()?);
        let word_delta_count = reader.u16()?;
        let region_count = usize::from(reader.u16()?);
        if region_count > most {
            return Err(super::Error::Limit("regions of a delta set"));
        }
        let region_indices = reader.bytes(2 * region_count)?;
        let inner = index & 0xffff;
        if inner >= items {
            return Ok(0);
        }
        let long = word_delta_count & 0x8000 != 0;
        let words = usize::from(word_delta_count & 0x7fff).min(region_count);
        let (big, small) = if long { (4, 2) } else { (2, 1) };
        let row = words * big + (region_count - words) * small;
        let mut deltas = Reader::at(self.data, reader.offset() + row * inner as usize)?;
        for region in 0..region_count {
            let delta = match (region < words, long) {
                (true, true) => deltas.i32()? as f32,
                (true, false) | (false, true) => f32::from(deltas.i16()?),
                (false, false) => f32::from(deltas.i8()?),
            };
            each(usize::from(u16_at(region_indices, 2 * region)?), delta);
        }
        Ok(region_count)
    }

    /// The most regions any of its delta sets sums, the cost of one
    /// [`Store::delta`]; a data whose header lies past the store, which
    /// no delta reads, is skipped. O(d) for d item variation data.
    pub fn max_regions(&self) -> usize {
        (0..self.datas)
            .filter_map(|outer| {
                let at = self.data_at(outer).ok()??;
                u16_at(self.data, at + 4).ok()
            })
            .map(usize::from)
            .max()
            .unwrap_or(0)
    }

    /// The regions of delta set data `outer`, for CFF2's `blend`, and
    /// their count. O(1).
    pub fn data_regions(&self, outer: u16) -> Result<&'a [u8]> {
        if usize::from(outer) >= self.datas {
            return Err(super::Error::Malformed("vsindex past the store"));
        }
        let Some(data_at) = self.data_at(usize::from(outer))? else {
            return Ok(&[]);
        };
        let mut reader = Reader::at(self.data, data_at)?;
        reader.skip(4)?;
        let count = usize::from(reader.u16()?);
        reader.bytes(2 * count)
    }
}

/// The scalar of a region of (start, peak, end) per axis at `coords`
/// (OpenType, Font Variations Overview, Algorithm for Interpolation of
/// Instance Values): the product of its axes' ([`axis_scalar`]), an axis
/// past `coords` at 0. O(a) for a axes.
pub fn region_scalar(region: &[u8], coords: &[i32]) -> f32 {
    let mut scalar = 1.0;
    let coords = coords.iter().copied().chain(std::iter::repeat(0));
    for (&[a, b, c, d, e, f], coord) in region.as_chunks().0.iter().zip(coords) {
        let [start, peak, end] = [[a, b], [c, d], [e, f]].map(|at| i16::from_be_bytes(at).into());
        scalar *= axis_scalar(start, peak, end, coord);
        if scalar == 0.0 {
            break;
        }
    }
    scalar
}

/// One axis's factor of a region or tuple scalar: 1 at `peak`, falling
/// linearly to 0 at `start` and `end`. An axis whose peak is 0 or whose three
/// values are out of order or on both sides of 0 does not restrict, but at
/// coordinate 0 any peak other than 0 gives 0. O(1).
pub fn axis_scalar(start: i32, peak: i32, end: i32, coord: i32) -> f32 {
    let ordered = || start <= peak && peak <= end && (start >= 0 || end <= 0);
    if peak == 0 || coord == peak || (coord != 0 && !ordered()) {
        1.0
    } else if coord == 0 || coord <= start || coord >= end {
        0.0
    } else {
        let edge = if coord < peak { start } else { end };
        (coord - edge) as f32 / (peak - edge) as f32
    }
}

/// `HVAR`: advance deltas through the store, by a map or by glyph.
#[derive(Clone, Copy, Debug)]
pub struct Metrics<'a> {
    pub store: Store<'a>,
    advance_map: Option<IndexMap<'a>>,
}

impl<'a> Metrics<'a> {
    /// O(1).
    pub fn new(data: &'a [u8]) -> Result<Metrics<'a>> {
        let store = Store::new(from(data, u32_at(data, 4)? as usize)?)?;
        let map_at = u32_at(data, 8)? as usize;
        let advance_map = if map_at == 0 {
            None
        } else {
            Some(IndexMap::new(from(data, map_at)?))
        };
        Ok(Metrics { store, advance_map })
    }

    /// The table in `data`, which [`Metrics::new`] accepted before, as a
    /// face that checked it when it opened reads it: without checking it
    /// again. O(1).
    pub(crate) fn checked(data: &'a [u8]) -> Metrics<'a> {
        debug_assert!(Metrics::new(data).is_ok());
        let offset = |field: usize| u32_at(data, field).unwrap_or(0) as usize;
        let part = |at: usize| data.get(at..).unwrap_or_default();
        Metrics {
            store: Store::checked(part(offset(4))),
            advance_map: match offset(8) {
                0 => None,
                map => Some(IndexMap::new(part(map))),
            },
        }
    }

    /// The `VVAR` table in `data`, which [`Metrics::new`] accepted, with the y
    /// of each glyph's vertical origin in place of its advance; `None` if the
    /// table has no deltas for origins. O(1).
    pub(crate) fn origins(data: &'a [u8]) -> Option<Metrics<'a>> {
        let map = match u32_at(data, 20) {
            Ok(at @ 1..) => data.get(at as usize..)?,
            _ => return None,
        };
        Some(Metrics {
            advance_map: Some(IndexMap::new(map)),
            ..Metrics::checked(data)
        })
    }

    /// The advance delta of `glyph` under the store's region `scalars`
    /// ([`Store::bounded_delta`]). O(r) for r regions.
    pub fn advance(&self, glyph: u16, scalars: &[f32]) -> f32 {
        self.store.bounded_delta(self.index(glyph), scalars).0
    }

    /// The parts of [`Metrics::advance`]: each region, by its number in the
    /// store, and how far it moves the advance. O(r) for r regions.
    pub(crate) fn deltas(&self, glyph: u16) -> Vec<(usize, f32)> {
        self.store.deltas(self.index(glyph))
    }

    /// The delta set of `glyph`'s advance. O(1).
    fn index(&self, glyph: u16) -> u32 {
        match &self.advance_map {
            Some(map) => map.get(u32::from(glyph)),
            None => u32::from(glyph),
        }
    }
}

/// The delta of the y of `glyph`'s vertical origin in the `VVAR` table `data`,
/// which [`Metrics::new`] accepted, under the region `scalars` of its store, 0
/// if it has none for origins. O(r) for r regions.
pub(crate) fn origin_delta(data: &[u8], glyph: u16, scalars: &[f32]) -> f32 {
    Metrics::origins(data).map_or(0.0, |origins| origins.advance(glyph, scalars))
}

/// `MVAR`: font-wide metric deltas by tag.
#[derive(Clone, Copy, Debug)]
pub struct Mvar<'a> {
    pub store: Store<'a>,
    records: &'a [u8],
    size: usize,
}

impl<'a> Mvar<'a> {
    /// O(1).
    pub fn new(data: &'a [u8]) -> Result<Mvar<'a>> {
        let mut reader = Reader::new(data);
        reader.skip(6)?;
        let size = usize::from(reader.u16()?);
        let count = usize::from(reader.u16()?);
        let store_at = usize::from(reader.u16()?);
        if size < 8 {
            return Err(super::Error::Malformed("MVAR record size"));
        }
        let records = reader.bytes(size * count)?;
        Ok(Mvar {
            store: Store::new(from(data, store_at)?)?,
            records,
            size,
        })
    }

    /// The delta of the metric `tag` under the region `scalars`, 0 when it
    /// has no record. O(log n + r) for n records and r regions.
    pub fn delta(&self, tag: Tag, scalars: &[f32]) -> f32 {
        let count = self.records.len() / self.size;
        let (mut low, mut high) = (0, count);
        while low < high {
            let middle = (low + high) / 2;
            let at = middle * self.size;
            let found = Tag(self.records[at..at + 4].try_into().expect("4 bytes"));
            match found.cmp(&tag) {
                std::cmp::Ordering::Less => low = middle + 1,
                std::cmp::Ordering::Greater => high = middle,
                std::cmp::Ordering::Equal => {
                    let outer = u32::from(u16_at(self.records, at + 4).unwrap_or(0));
                    let inner = u32::from(u16_at(self.records, at + 6).unwrap_or(0));
                    return self.store.delta(outer << 16 | inner, scalars);
                }
            }
        }
        0.0
    }
}

/// An axis value of `STAT`.
#[derive(Clone, Debug, PartialEq)]
pub enum AxisValue {
    /// Formats 1 to 3: a value on one axis, with its range for format 2
    /// and its linked value for format 3.
    Single {
        axis: u16,
        flags: u16,
        name: u16,
        value: f32,
        range: Option<(f32, f32)>,
        linked: Option<f32>,
    },
    /// Format 4: a combination of values on several axes.
    Combination {
        flags: u16,
        name: u16,
        values: Vec<(u16, f32)>,
    },
}

/// `STAT`: the design axes, their values, and the elided fallback name.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Stat {
    /// Each axis's tag, name, and ordering.
    pub axes: Vec<(Tag, u16, u16)>,
    pub values: Vec<AxisValue>,
    pub elided_fallback: Option<u16>,
}

impl Stat {
    /// Axis values of unknown formats are skipped. Format 4 values may share
    /// their bytes, so their entries together may take at most the table's
    /// length in 6-byte entries. O(a + v + e) for a axes, v values, and e
    /// format 4 entries, e at most the table's length.
    pub fn parse(data: &[u8]) -> Result<Stat> {
        let mut reader = Reader::new(data);
        let _major = reader.u16()?;
        let minor = reader.u16()?;
        let axis_size = usize::from(reader.u16()?);
        let axis_count = usize::from(reader.u16()?);
        let axes_at = reader.u32()? as usize;
        let value_count = usize::from(reader.u16()?);
        let values_at = reader.u32()? as usize;
        let elided_fallback = if minor >= 1 {
            Some(reader.u16()?)
        } else {
            None
        };
        if axis_count > 0 && axis_size < 8 {
            return Err(super::Error::Malformed("STAT axis size"));
        }
        let mut axes = Vec::with_capacity(axis_count.min(data.len() / 8));
        for index in 0..axis_count {
            let mut axis = Reader::at(data, axes_at + index * axis_size)?;
            axes.push((axis.tag()?, axis.u16()?, axis.u16()?));
        }
        let mut entries = 0usize;
        let mut values = Vec::new();
        for index in 0..value_count {
            let offset = usize::from(u16_at(data, values_at + 2 * index)?);
            let mut value = Reader::at(data, values_at + offset)?;
            let format = value.u16()?;
            values.push(match format {
                1..=3 => {
                    let axis = value.u16()?;
                    let flags = value.u16()?;
                    let name = value.u16()?;
                    let nominal = value.fixed()?;
                    let range = if format == 2 {
                        Some((value.fixed()?, value.fixed()?))
                    } else {
                        None
                    };
                    let linked = if format == 3 {
                        Some(value.fixed()?)
                    } else {
                        None
                    };
                    AxisValue::Single {
                        axis,
                        flags,
                        name,
                        value: nominal,
                        range,
                        linked,
                    }
                }
                4 => {
                    let count = value.u16()?;
                    entries += usize::from(count);
                    if 6 * entries > data.len() {
                        return Err(super::Error::Malformed("STAT combination entries"));
                    }
                    let flags = value.u16()?;
                    let name = value.u16()?;
                    let values = (0..count)
                        .map(|_| Ok((value.u16()?, value.fixed()?)))
                        .collect::<Result<Vec<_>>>()?;
                    AxisValue::Combination {
                        flags,
                        name,
                        values,
                    }
                }
                _ => continue,
            });
        }
        if values_at > data.len() {
            return Err(TRUNCATED);
        }
        Ok(Stat {
            axes,
            values,
            elided_fallback,
        })
    }
}

#[cfg(test)]
pub mod tests {
    use super::super::tests::Bytes;
    use super::*;

    /// An item variation store over `axes` axes with the regions given as
    /// (start, peak, end) per axis, and one delta set data of `rows`, each a
    /// delta per region, all regions in order, 16-bit when `words`. O(n).
    pub fn store(
        axes: u16,
        regions: &[Vec<(i16, i16, i16)>],
        rows: &[Vec<i32>],
        words: bool,
    ) -> Vec<u8> {
        let mut out = Bytes::default();
        let region_count = regions.len();
        let data_at = 12;
        let header = 6 + 2 * region_count;
        let row = if words { 2 } else { 1 } * region_count;
        let regions_at = data_at + header + row * rows.len();
        out.u16(1).u32(regions_at as u32).u16(1).u32(data_at as u32);
        out.u16(rows.len() as u16);
        out.u16(if words { region_count as u16 } else { 0 });
        out.u16(region_count as u16);
        for index in 0..region_count {
            out.u16(index as u16);
        }
        for row in rows {
            for &delta in row {
                if words {
                    out.i16(delta as i16);
                } else {
                    out.u8(delta as i8 as u8);
                }
            }
        }
        out.u16(axes).u16(region_count as u16);
        for region in regions {
            for &(start, peak, end) in region {
                out.i16(start).i16(peak).i16(end);
            }
        }
        out.0
    }

    #[test]
    fn a_count_of_delta_sets_past_the_end_leaves_those_that_are_there() {
        let regions = [vec![(0, 0x4000, 0x4000)], vec![(-0x4000, 0, 0x4000)]];
        let made = store(1, &regions, &[vec![10, 1], vec![20, 2], vec![30, 3]], false);
        // The regions first, so that the delta sets end the store: 9 by their count,
        // of which two are there whole and half a third.
        let (sets, regions) = made[12..made.len() - 1].split_at(6 + 2 * 2 + 3 * 2);
        let mut out = Bytes::default();
        out.u16(1).u32(12).u16(1).u32(12 + 1 + regions.len() as u32);
        out.bytes(&made[12 + sets.len()..]).u16(9);
        out.bytes(&sets[2..sets.len() - 1]);
        let store = Store::new(&out.0).expect("a store");
        let deltas = [0, 1, 2, 3, 8].map(|index| store.delta(index, &[1.0, 1.0]));
        assert_eq!(deltas, [11.0, 22.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn normalizes_user_values_against_the_axis() {
        let axis = Axis {
            tag: Tag::new(b"wght"),
            min: 100.0,
            default: 400.0,
            max: 900.0,
            hidden: false,
            name: 256,
        };
        assert_eq!(axis.normalize(400.0), 0);
        assert_eq!(axis.normalize(100.0), -ONE_16_16);
        assert_eq!(axis.normalize(50.0), -ONE_16_16);
        assert_eq!(axis.normalize(650.0), ONE_16_16 / 2);
        assert_eq!(axis.normalize(700.0), 39322);
    }

    #[test]
    fn maps_through_avar_segments_as_harfbuzz_does() {
        let pairs = |pairs: &[(i16, i16)]| -> Vec<u8> {
            pairs
                .iter()
                .flat_map(|&(a, b)| [a.to_be_bytes(), b.to_be_bytes()].concat())
                .collect()
        };
        let map = pairs(&[(-16384, -16384), (0, 0), (8192, 12288), (16384, 16384)]);
        assert_eq!(segment_map(&map, 0), 0);
        assert_eq!(segment_map(&map, 4 * 8192), 4 * 12288);
        assert_eq!(segment_map(&map, 4 * 4096), 4 * 6144);
        assert_eq!(segment_map(&map, 4 * 12288), 4 * 14336);
        assert_eq!(segment_map(&map, 4 * -8192), 4 * -8192);
        // Between two 2.14 values: 1,5 × 6 on the first slope.
        assert_eq!(segment_map(&map, 6), 9);
        assert_eq!(segment_map(&[], 77), 77);
        assert_eq!(segment_map(&pairs(&[(0, 100)]), 50), 450);
        // Halves round up, on either side of 0.
        let map = pairs(&[(-8192, -12288), (0, 0), (8192, 12288)]);
        assert_eq!(segment_map(&map, 1), 2);
        assert_eq!(segment_map(&map, -1), -1);
    }

    #[test]
    fn maps_through_repeated_avar_mappings_as_harfbuzz_does() {
        let map = |pairs: &[[f32; 2]], value: f32| {
            let map: Vec<u8> = pairs
                .iter()
                .flatten()
                .flat_map(|pair| ((pair * 16384.0) as i16).to_be_bytes())
                .collect();
            segment_map(&map, (value * 65536.0) as i32) as f32 / 65536.0
        };
        let (start, end) = ([-1.0, -1.0], [1.0, 1.0]);
        // Of three mappings of one coordinate the middle one holds there,
        // and the segment on either side runs to the nearest.
        let three = [
            start,
            [0.0, 0.0],
            [0.5, 0.25],
            [0.5, 0.375],
            [0.5, 0.75],
            end,
        ];
        assert_eq!(map(&three, 0.5), 0.375);
        assert_eq!(map(&three, 0.25), 0.125);
        assert_eq!(map(&three, 0.75), 0.875);
        // Of two, the one towards the default.
        let two = [
            start,
            [-0.5, -0.75],
            [-0.5, -0.25],
            [0.0, 0.0],
            [0.5, 0.25],
            [0.5, 0.75],
            end,
        ];
        assert_eq!(map(&two, -0.5), -0.25);
        assert_eq!(map(&two, 0.5), 0.25);
        // Of more, the last below the default and the first above it, and the
        // segments run to the outer two.
        let four = |at: f32| {
            let [a, b, c, d] = [0.0, 0.125, 0.25, 0.375].map(|to| [at, to]);
            [start, a, b, c, d, end]
        };
        assert_eq!(map(&four(-0.5), -0.5), 0.375);
        assert_eq!(map(&four(0.5), 0.5), 0.0);
        assert_eq!(map(&four(0.0), -0.5), -0.5);
        assert_eq!(map(&four(0.0), 0.5), 0.6875);
        // At the default, the one that moves it least.
        assert_eq!(map(&[start, [0.0, -0.25], [0.0, 0.125], end], 0.0), 0.125);
        assert_eq!(map(&[start, [0.0, -0.125], [0.0, 0.25], end], 0.0), -0.125);
        assert_eq!(map(&[start, [0.0, -0.25], [0.0, 0.25], end], 0.0), 0.25);
        // A second mapping of −1 or 1 replaces the identity at its end.
        let ends = [start, [-1.0, -0.5], [0.0, 0.0], [1.0, 0.5], end];
        assert_eq!(map(&ends, -1.0), -0.5);
        assert_eq!(map(&ends, 1.0), 0.5);
        assert_eq!(map(&ends, 0.5), 0.25);
        let ends = [start, [-1.0, -0.5], [-1.0, -0.25], [0.0, 0.0]];
        assert_eq!(map(&ends, -1.0), -0.25);
        let ends = [[0.0, 0.0], [1.0, 0.25], [1.0, 0.5], end];
        assert_eq!(map(&ends, 1.0), 0.25);
    }

    #[test]
    fn evaluates_regions_and_delta_sets() {
        // Two axes; region 0 peaks at (1; 0), region 1 at (0,5; 1) between
        // 0 and 1 on each.
        let regions = vec![
            vec![(0, 16384, 16384), (0, 0, 0)],
            vec![(0, 8192, 16384), (0, 16384, 16384)],
        ];
        let data = store(2, &regions, &[vec![10, -20], vec![100, 50]], false);
        let store = Store::new(&data).unwrap();
        let scalars = store.scalars(&[12288, 8192]);
        assert_eq!(scalars, [0.75, 0.5 * 0.5]);
        assert_eq!(store.delta(0, &scalars), 10.0 * 0.75 - 20.0 * 0.25);
        assert_eq!(store.delta(1, &scalars), 100.0 * 0.75 + 50.0 * 0.25);
        assert_eq!(store.delta(2, &scalars), 0.0);
        assert_eq!(store.delta(1 << 16, &scalars), 0.0);
        let words = super::tests::store(2, &regions, &[vec![1000, -2000]], true);
        let store = Store::new(&words).unwrap();
        assert_eq!(store.delta(0, &[1.0, 0.5]), 1000.0 - 1000.0);
        // An axis at coordinate 0, or past the coordinates, gives 0, even
        // with a triple that crosses 0, unless its peak is 0.
        assert_eq!(region_scalar(&[0xc0, 0, 0x20, 0, 0x40, 0], &[0]), 0.0);
        assert_eq!(region_scalar(&[0xc0, 0, 0x20, 0, 0x40, 0], &[]), 0.0);
        assert_eq!(region_scalar(&[0xc0, 0, 0x20, 0, 0x40, 0], &[100]), 1.0);
        assert_eq!(axis_scalar(100, 50, 200, 0), 0.0);
        assert_eq!(axis_scalar(-100, 0, 200, 0), 1.0);
        // Out-of-order and zero-crossing triples do not restrict.
        assert_eq!(axis_scalar(100, 50, 200, 7), 1.0);
        assert_eq!(axis_scalar(100, 300, 200, 7), 1.0);
        assert_eq!(axis_scalar(-100, 50, 200, 7), 1.0);
        assert_eq!(axis_scalar(0, 50, 200, 200), 0.0);
        assert_eq!(axis_scalar(0, 50, 200, 125), 0.5);
    }

    #[test]
    fn a_null_offset_names_no_deltas() {
        let mut data = store(1, &[vec![(0, 0x4000, 0x4000)]], &[vec![40]], true);
        let read = |data: &[u8]| {
            let store = Store::new(data).unwrap();
            let regions = store.data_regions(0).unwrap().len() / 2;
            (store.delta(0, &[1.0]), store.max_regions(), regions)
        };
        assert_eq!(read(&data), (40.0, 1, 1));
        // The store's own header, read as a data, has a delta.
        data[8..12].fill(0);
        assert_eq!(read(&data), (0.0, 0, 0));
    }

    #[test]
    fn a_bounded_delta_reads_no_more_than_1024_regions() {
        let delta = |regions: usize| {
            let data = store(
                1,
                &vec![vec![(0, 16384, 16384)]; regions],
                &[vec![1; regions]],
                false,
            );
            let store = Store::new(&data).unwrap();
            let scalars = vec![1.0; regions];
            (store.bounded_delta(0, &scalars), store.delta(0, &scalars))
        };
        assert_eq!(delta(MAX_REGIONS), ((1024.0, 1024), 1024.0));
        assert_eq!(delta(MAX_REGIONS + 1), ((0.0, 0), 1025.0));
    }

    #[test]
    fn maps_delta_set_indices_and_clamps_past_the_end() {
        // Format 0, entries of 2 bytes with 4 inner bits.
        let map = [0u8, 0x13, 0, 2, 0x00, 0x25, 0x01, 0x3f];
        assert_eq!(map_index(&map, 0), 2 << 16 | 5);
        assert_eq!(map_index(&map, 1), 0x13 << 16 | 0xf);
        assert_eq!(map_index(&map, 9), 0x13 << 16 | 0xf);
        assert_eq!(map_index(&[1, 0, 0, 0, 0, 0], 7), 7);
        // An entry or a header past the map's bytes maps an index to
        // itself.
        assert_eq!(map_index(&map[..6], 1), 1);
        assert_eq!(map_index(&map[..6], 0), 2 << 16 | 5);
        assert_eq!(map_index(&map[..3], 0), 0);
        let read = IndexMap::new(&map);
        assert_eq!((read.get(0), read.get(5)), (2 << 16 | 5, 0x13 << 16 | 0xf));
    }

    #[test]
    fn reads_fvar_axes_and_instances() {
        let mut fvar = Bytes::default();
        fvar.u32(0x0001_0000)
            .u16(16)
            .u16(2)
            .u16(1)
            .u16(20)
            .u16(1)
            .u16(10);
        fvar.tag(b"wght")
            .i32(100 << 16)
            .i32(400 << 16)
            .i32(900 << 16)
            .u16(1)
            .u16(256);
        fvar.u16(257).u16(0).i32(700 << 16).u16(300);
        let parsed = Fvar::parse(&fvar.0).unwrap();
        assert_eq!(parsed.axes.len(), 1);
        assert_eq!(parsed.axes[0].tag, Tag::new(b"wght"));
        assert!(parsed.axes[0].hidden);
        let bold = |postscript| NamedInstance {
            name: 257,
            postscript,
            coordinates: vec![700.0],
        };
        assert!(parsed.instances(&fvar.0).eq([bold(Some(300))]));
        let cut = &fvar.0[..fvar.len() - 1];
        assert_eq!(Fvar::parse(cut), Err(TRUNCATED));
        // Records without a PostScript name, whose size is the header's last
        // field.
        fvar.0[15] = 8;
        fvar.0.truncate(fvar.len() - 2);
        let parsed = Fvar::parse(&fvar.0).unwrap();
        assert!(parsed.instances(&fvar.0).eq([bold(None)]));
        // One too small for a PostScript name need not be there whole.
        fvar.0[15] = 9;
        let parsed = Fvar::parse(&fvar.0).unwrap();
        assert!(parsed.instances(&fvar.0).eq([bold(None)]));
    }

    #[test]
    fn applies_avar_2_deltas_after_the_segment_maps() {
        // One axis, an identity segment map, and a store whose one region
        // peaks at 1 with a delta of −4.096: at 1 the axis maps to 0,75.
        let data = store(1, &[vec![(0, 16384, 16384)]], &[vec![-4096]], true);
        let mut avar = Bytes::default();
        avar.u16(2).u16(0).u16(0).u16(1).u16(0);
        let store_at = avar.len() + 8;
        avar.u32(0).u32(store_at as u32).bytes(&data);
        let avar = Avar::new(&avar.0, 1).unwrap();
        let mut coords = [ONE_16_16];
        avar.map(&mut coords);
        assert_eq!(coords, [ONE_16_16 * 3 / 4]);
        let mut coords = [ONE_16_16 / 2];
        avar.map(&mut coords);
        assert_eq!(coords, [ONE_16_16 * 3 / 8]);
    }

    #[test]
    fn clamps_an_avar_2_coordinate_without_a_store() {
        // One axis whose segment map shifts 1 to 1,5, and no store.
        let mut avar = Bytes::default();
        avar.u16(2).u16(0).u16(0).u16(1).u16(1).i16(0).i16(8192);
        avar.u32(0).u32(0);
        let avar = Avar::new(&avar.0, 1).unwrap();
        let mut coords = [ONE_16_16];
        avar.map(&mut coords);
        assert_eq!(coords, [ONE_16_16]);
    }

    #[test]
    fn limits_an_avar_2_delta_to_2_either_way() {
        // One axis whose segment map takes 1 to `to`, and whose one region
        // holds everywhere, with the largest or the smallest 32-bit delta.
        for (delta, to, mapped) in [
            (i32::MAX, 16384, ONE_16_16),
            (i32::MIN, 16384, -ONE_16_16),
            (i32::MIN, 28672, -ONE_16_16 / 4),
        ] {
            let mut avar = Bytes::default();
            avar.u16(2).u16(0).u16(0).u16(1).u16(2);
            avar.i16(0).i16(0).i16(16384).i16(to);
            avar.u32(0).u32(26);
            // The store: its region list 12 bytes on, its one data 22.
            avar.u16(1).u32(12).u16(1).u32(22);
            avar.u16(1).u16(1).i16(0).i16(0).i16(0);
            avar.u16(1).u16(0x8001).u16(1).u16(0).i32(delta);
            let avar = Avar::new(&avar.0, 1).unwrap();
            let mut coords = [ONE_16_16];
            avar.map(&mut coords);
            assert_eq!(coords, [mapped]);
        }
    }
}
