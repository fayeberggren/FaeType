//! The regions of a converted font's variations, and the tables that hold
//! deltas by region: item variation stores, `HVAR`, and `VVAR` (OpenType
//! 1.9, "OpenType Font Variations Common Table Formats").

use std::collections::BTreeSet;
use std::collections::hash_map::{Entry, HashMap};

use crate::tables::var::axis_scalar;
use crate::tables::{Error, Result};

/// A region of the variation space: each axis's start, peak, and end, in
/// 2.14, all 0 for an axis that restricts nothing.
pub type Region = Box<[[i16; 3]]>;

/// An axis of a region, 0 whole where its peak is, as it then restricts
/// nothing. O(1).
pub fn axis([start, peak, end]: [i16; 3]) -> [i16; 3] {
    if peak == 0 {
        [0; 3]
    } else {
        [start, peak, end]
    }
}

/// The regions a font's variations use, each once.
#[derive(Debug, Default)]
pub struct Regions {
    list: Vec<Region>,
    ids: HashMap<Region, u16>,
}

impl Regions {
    /// The number of `region`. O(a) for a axes.
    pub fn id(&mut self, region: Region) -> Result<u16> {
        Ok(match self.ids.entry(region) {
            Entry::Occupied(known) => *known.get(),
            Entry::Vacant(new) => {
                let id = u16::try_from(self.list.len());
                let id = id.map_err(|_| Error::Limit("variation regions"))?;
                self.list.push(new.key().clone());
                *new.insert(id)
            }
        })
    }

    /// Region `id`. O(1).
    pub fn get(&self, id: u16) -> &Region {
        &self.list[usize::from(id)]
    }

    /// How far region `id` applies at the peak of region `at`. O(a) for a
    /// axes.
    pub fn share(&self, id: u16, at: u16) -> f32 {
        let axes = self.get(id).iter().zip(&**self.get(at));
        let scalars = axes.map(|(axis, at)| {
            let [start, peak, end] = axis.map(i32::from);
            axis_scalar(start, peak, end, at[1].into())
        });
        scalars.product()
    }
}

/// An item variation store in the making: its item variation data, each the
/// regions it has and rows of a delta for each.
#[derive(Debug, Default)]
pub struct Store {
    data: Vec<Data>,
    ids: HashMap<Vec<u16>, u16>,
}

#[derive(Debug, Default)]
struct Data {
    regions: Vec<u16>,
    rows: Vec<Vec<i32>>,
    ids: HashMap<Vec<i32>, u16>,
}

impl Store {
    /// The number of the data for `regions`. O(r) for r regions.
    pub fn data(&mut self, regions: &[u16]) -> Result<u16> {
        if let Some(&id) = self.ids.get(regions) {
            return Ok(id);
        }
        let id = u16::try_from(self.data.len()).map_err(|_| Error::Limit("variation data"))?;
        self.ids.insert(regions.to_vec(), id);
        self.data.push(Data {
            regions: regions.to_vec(),
            ..Data::default()
        });
        Ok(id)
    }

    /// The delta-set index of a row with `deltas`, each with its region.
    /// O(d) for d deltas.
    pub fn row(&mut self, deltas: &[(u16, i32)]) -> Result<u32> {
        let varied = deltas.iter().filter(|(_, delta)| *delta != 0);
        let (regions, row): (Vec<u16>, Vec<i32>) = varied.copied().unzip();
        let outer = self.data(&regions)?;
        let data = &mut self.data[usize::from(outer)];
        let next = data.rows.len();
        let inner = match data.ids.get(&row) {
            Some(&inner) => inner,
            None => {
                // A row a glyph at most, so that no row is number 65.535.
                let inner = u16::try_from(next).map_err(|_| Error::Limit("variation rows"))?;
                data.rows.push(row.clone());
                data.ids.insert(row, inner);
                inner
            }
        };
        Ok(u32::from(outer) << 16 | u32::from(inner))
    }

    /// The store's bytes, over `axes` axes. O(b) for its b bytes, and
    /// O(r log r) for r region indices.
    pub fn write(&self, regions: &Regions, axes: usize) -> Vec<u8> {
        let used: BTreeSet<u16> = (self.data.iter())
            .flat_map(|data| data.regions.iter().copied())
            .collect();
        let used: Vec<u16> = used.into_iter().collect();
        let mut data = Vec::new();
        let mut offsets = Vec::new();
        for Data { regions, rows, .. } in &self.data {
            offsets.push(data.len());
            let widest = rows.iter().flatten().map(|delta| delta.unsigned_abs());
            // One size for every delta of the data: a byte, two, or four.
            let (size, words) = match widest.max().unwrap_or(0) {
                ..0x80 => (1, 0),
                0x80..0x8000 => (2, regions.len()),
                _ => (4, regions.len() | 0x8000),
            };
            for count in [rows.len(), words, regions.len()] {
                data.extend((count as u16).to_be_bytes());
            }
            for region in regions {
                let place = used.binary_search(region).expect("a region used");
                data.extend((place as u16).to_be_bytes());
            }
            for delta in rows.iter().flatten() {
                data.extend(&delta.to_be_bytes()[4 - size..]);
            }
        }
        let list_at = 8 + 4 * self.data.len();
        let data_at = list_at + 4 + 6 * axes * used.len();
        let mut out = vec![0, 1];
        out.extend((list_at as u32).to_be_bytes());
        out.extend((self.data.len() as u16).to_be_bytes());
        for offset in offsets {
            out.extend(((data_at + offset) as u32).to_be_bytes());
        }
        for count in [axes, used.len()] {
            out.extend((count as u16).to_be_bytes());
        }
        for &region in &used {
            for value in regions.get(region).as_flattened() {
                out.extend(value.to_be_bytes());
            }
        }
        out.extend(data);
        out
    }

    /// `HVAR`, whose advances, or `VVAR`, whose advances and vertical
    /// origins, vary by the rows that `maps` number for each glyph. O(b) for
    /// its b bytes.
    pub fn metrics<const N: usize>(
        &self,
        maps: [Vec<u32>; N],
        regions: &Regions,
        axes: usize,
    ) -> Vec<u8> {
        // The offsets are those of the store, then of the maps for the
        // advances, two bearings, and in VVAR the origins.
        let header = if N == 1 { 20 } else { 24 };
        let store = self.write(regions, axes);
        let mut offsets = [0; 5];
        offsets[0] = header;
        let mut end = header + store.len();
        let maps = maps.map(|map| index_map(&map));
        for (place, map) in [1, 4].into_iter().zip(&maps) {
            offsets[place] = end;
            end += map.len();
        }
        let mut out = vec![0, 1, 0, 0];
        for offset in &offsets[..header / 4 - 1] {
            out.extend((*offset as u32).to_be_bytes());
        }
        out.extend(store);
        out.extend(maps.concat());
        out
    }
}

/// A delta-set index map of `indices`, its entries of the fewest bytes that
/// hold them. O(n) for n indices.
fn index_map(indices: &[u32]) -> Vec<u8> {
    let all = |shift: u32| (indices.iter()).fold(0, |all, index| all | index >> shift & 0xffff);
    let (outer, inner) = (all(16), all(0));
    let inner_bits = (32 - inner.leading_zeros()).max(1);
    let bits = inner_bits + 32 - outer.leading_zeros();
    let size = bits.div_ceil(8) as usize;
    let mut out = vec![0, ((size - 1) << 4) as u8 | (inner_bits - 1) as u8];
    out.extend((indices.len() as u16).to_be_bytes());
    for index in indices {
        let entry = index >> 16 << inner_bits | index & 0xffff;
        out.extend(&entry.to_be_bytes()[4 - size..]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables::var;

    const HALF: i16 = 0x2000;
    const ONE: i16 = 0x4000;

    #[test]
    fn a_store_gives_back_its_deltas() {
        let mut regions = Regions::default();
        let bold: Region = [[0, ONE, ONE], [0; 3]].into();
        let wide: Region = [[0; 3], [0, HALF, ONE]].into();
        let unused = regions.id([[-ONE, -ONE, 0], [0; 3]].into()).unwrap();
        let [bold, wide] = [bold, wide].map(|region| regions.id(region).unwrap());
        assert_eq!([unused, bold, wide], [0, 1, 2]);
        let mut store = Store::default();
        let rows = [
            vec![(bold, 5), (wide, -7)],
            vec![(bold, 5), (wide, 0)],
            vec![],
            vec![(bold, 300), (wide, 1)],
            vec![(bold, -70_000)],
            vec![(bold, 5), (wide, -7)],
        ];
        let indices: Vec<u32> = rows.iter().map(|row| store.row(row).unwrap()).collect();
        assert_eq!(indices[0], indices[5], "a row is kept once");
        let table = store.write(&regions, 2);
        let read = var::Store::new(&table).unwrap();
        // Only the regions used are listed.
        assert_eq!(read.region_count(), 2);
        let scalars = read.scalars(&[0x4000, 0x1000]);
        assert_eq!(scalars, [1.0, 0.5]);
        for (row, index) in rows.iter().zip(indices) {
            let value = |of: u16, scalar: f32| {
                let delta = row.iter().find(|(region, _)| *region == of);
                delta.map_or(0.0, |(_, delta)| *delta as f32 * scalar)
            };
            let expected = value(bold, 1.0) + value(wide, 0.5);
            assert_eq!(read.delta(index, &scalars), expected, "{row:?}");
        }
    }

    #[test]
    fn metrics_vary_by_their_maps() {
        let mut regions = Regions::default();
        let bold = regions.id([[0, ONE, ONE]].into()).unwrap();
        let mut store = Store::default();
        let row = |store: &mut Store, delta| store.row(&[(bold, delta)]).unwrap();
        let heights: Vec<u32> = (0..300).map(|glyph| row(&mut store, glyph)).collect();
        let origins: Vec<u32> = (0..300).map(|glyph| row(&mut store, -glyph)).collect();
        let table = store.metrics([heights, origins], &regions, 1);
        let metrics = var::Metrics::new(&table).unwrap();
        let moved = var::Metrics::origins(&table).unwrap();
        for glyph in 0..300 {
            assert_eq!(metrics.advance(glyph, &[1.0]), f32::from(glyph));
            assert_eq!(moved.advance(glyph, &[1.0]), -f32::from(glyph));
        }
    }
}
