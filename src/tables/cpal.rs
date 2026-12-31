//! `CPAL`: colour palettes, versions 0 and 1 (OpenType 1.9, CPAL).
//!
//! Every palette has the same number of entries, each a straight sRGB
//! colour stored as BGRA bytes; palette p's entry e is colour record
//! `colorRecordIndices[p] + e`. Version 1 adds each palette's type flags
//! and `name` IDs labelling palettes and entries.

use super::{Error, Reader, Result, slice};

/// Palette type flag: appropriate on a light background.
pub const USABLE_WITH_LIGHT_BACKGROUND: u32 = 0x0001;
/// Palette type flag: appropriate on a dark background.
pub const USABLE_WITH_DARK_BACKGROUND: u32 = 0x0002;

#[derive(Clone, Copy, Debug)]
pub struct Cpal<'a> {
    data: &'a [u8],
    entries: u16,
    palettes: u16,
    records: u16,
    records_at: usize,
    /// Version 1's palette types, palette labels, and entry labels
    /// arrays, offsets from the table's start, 0 for none.
    types_at: usize,
    labels_at: usize,
    entry_labels_at: usize,
}

impl<'a> Cpal<'a> {
    /// The table; one without a palette or an entry, or whose colour
    /// records or version 1 arrays lie past its end, is rejected. O(1).
    #[inline]
    pub fn new(data: &'a [u8]) -> Result<Cpal<'a>> {
        let mut reader = Reader::new(data);
        let version = reader.u16()?;
        let entries = reader.u16()?;
        let palettes = reader.u16()?;
        let records = reader.u16()?;
        let records_at = reader.u32()? as usize;
        if palettes == 0 || entries == 0 {
            return Err(Error::Malformed("empty CPAL"));
        }
        let len = data.len();
        let idx_end = 12usize
            .checked_add(2 * usize::from(palettes))
            .filter(|&end| end <= len)
            .ok_or(super::TRUNCATED)?;
        if records_at
            .checked_add(4 * usize::from(records))
            .is_none_or(|end| end > len)
        {
            return Err(super::TRUNCATED);
        }
        let (mut types_at, mut labels_at, mut entry_labels_at) = (0, 0, 0);
        if version >= 1 {
            let v1 = slice(data, idx_end, 12)?;
            types_at = u32::from_be_bytes([v1[0], v1[1], v1[2], v1[3]]) as usize;
            labels_at = u32::from_be_bytes([v1[4], v1[5], v1[6], v1[7]]) as usize;
            entry_labels_at = u32::from_be_bytes([v1[8], v1[9], v1[10], v1[11]]) as usize;
            let fits = |at: usize, size: usize| {
                at == 0 || at.checked_add(size).is_some_and(|end| end <= len)
            };
            if !fits(types_at, 4 * usize::from(palettes))
                || !fits(labels_at, 2 * usize::from(palettes))
                || !fits(entry_labels_at, 2 * usize::from(entries))
            {
                return Err(super::TRUNCATED);
            }
        }
        Ok(Cpal {
            data,
            entries,
            palettes,
            records,
            records_at,
            types_at,
            labels_at,
            entry_labels_at,
        })
    }

    #[inline]
    pub fn palettes(&self) -> u16 {
        self.palettes
    }

    /// The entries of each palette.
    #[inline]
    pub fn entries(&self) -> u16 {
        self.entries
    }

    /// Entry `entry` of `palette` as RGBA bytes, straight sRGB-encoded;
    /// `None` for a palette or entry past the table's counts or a colour
    /// record past its records. O(1).
    #[inline]
    pub fn color(&self, palette: u16, entry: u16) -> Option<[u8; 4]> {
        if palette >= self.palettes || entry >= self.entries {
            return None;
        }
        let idx_at = 12 + 2 * usize::from(palette);
        let &[hi, lo] = self.data.get(idx_at..)?.first_chunk::<2>()?;
        let record = u32::from(u16::from_be_bytes([hi, lo])) + u32::from(entry);
        if record >= u32::from(self.records) {
            return None;
        }
        let at = self.records_at + 4 * record as usize;
        let &[b, g, r, a] = self.data.get(at..)?.first_chunk::<4>()?;
        Some([r, g, b, a])
    }

    /// The type flags of `palette`, 0 without version 1's array. O(1).
    #[inline]
    pub fn palette_type(&self, palette: u16) -> u32 {
        if self.types_at == 0 || palette >= self.palettes {
            return 0;
        }
        let at = self.types_at + 4 * usize::from(palette);
        self.data
            .get(at..)
            .and_then(|s| s.first_chunk::<4>())
            .map_or(0, |&b| u32::from_be_bytes(b))
    }

    /// The `name` ID labelling `palette`, `None` without one. O(1).
    #[inline]
    pub fn palette_label(&self, palette: u16) -> Option<u16> {
        label(self.data, self.labels_at, palette, self.palettes)
    }

    /// The `name` ID labelling entry `entry` in every palette, `None`
    /// without one. O(1).
    #[inline]
    pub fn entry_label(&self, entry: u16) -> Option<u16> {
        label(self.data, self.entry_labels_at, entry, self.entries)
    }
}

/// Item `index` of a labels array at `at`, of `count` items, where 0xFFFF
/// is no label. O(1).
#[inline]
fn label(data: &[u8], at: usize, index: u16, count: u16) -> Option<u16> {
    if at == 0 || index >= count {
        return None;
    }
    let at = at + 2 * usize::from(index);
    let &[hi, lo] = data.get(at..)?.first_chunk::<2>()?;
    let id = u16::from_be_bytes([hi, lo]);
    (id != 0xFFFF).then_some(id)
}

#[cfg(test)]
mod tests {
    use super::super::tests::Bytes;
    use super::*;

    /// Two palettes of two entries, the second sharing a record with the
    /// first, at `version`.
    fn table(version: u16) -> Vec<u8> {
        let mut t = Bytes::default();
        let header = 12 + 4 + if version >= 1 { 12 } else { 0 };
        t.u16(version).u16(2).u16(2).u16(3).u32(header as u32);
        t.u16(0).u16(1);
        if version >= 1 {
            let types = header + 12;
            t.u32(types as u32)
                .u32(types as u32 + 8)
                .u32(types as u32 + 12);
        }
        // Records: BGRA.
        t.bytes(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
        if version >= 1 {
            t.u32(USABLE_WITH_DARK_BACKGROUND).u32(3);
            t.u16(300).u16(0xFFFF);
            t.u16(0xFFFF).u16(301);
        }
        t.0
    }

    #[test]
    fn reads_palettes_by_record_index() {
        for version in [0, 1] {
            let data = table(version);
            let cpal = Cpal::new(&data).unwrap();
            assert_eq!((cpal.palettes(), cpal.entries()), (2, 2));
            assert_eq!(cpal.color(0, 0), Some([3, 2, 1, 4]));
            assert_eq!(cpal.color(0, 1), Some([7, 6, 5, 8]));
            assert_eq!(cpal.color(1, 0), Some([7, 6, 5, 8]));
            assert_eq!(cpal.color(1, 1), Some([11, 10, 9, 12]));
            assert_eq!(cpal.color(2, 0), None);
            assert_eq!(cpal.color(0, 2), None);
            assert_eq!(cpal.color(0, 0xFFFF), None);
        }
        let data = table(1);
        let cpal = Cpal::new(&data).unwrap();
        assert_eq!(cpal.palette_type(0), USABLE_WITH_DARK_BACKGROUND);
        assert_eq!(cpal.palette_type(1), 3);
        assert_eq!(cpal.palette_label(0), Some(300));
        assert_eq!(cpal.palette_label(1), None);
        assert_eq!(cpal.entry_label(0), None);
        assert_eq!(cpal.entry_label(1), Some(301));
        let data = table(0);
        let cpal = Cpal::new(&data).unwrap();
        assert_eq!(cpal.palette_type(0), 0);
        assert_eq!(cpal.palette_label(0), None);
    }

    #[test]
    fn rejects_empty_and_truncated_tables() {
        let mut data = table(1);
        data[4..6].copy_from_slice(&0u16.to_be_bytes());
        assert!(Cpal::new(&data).is_err());
        let data = table(1);
        assert!(Cpal::new(&data[..data.len() - 1]).is_err());
        let data = table(0);
        assert!(Cpal::new(&data[..data.len() - 1]).is_err());
        // A palette whose records run past the count reads no colour.
        let mut data = table(0);
        data[14..16].copy_from_slice(&2u16.to_be_bytes());
        let cpal = Cpal::new(&data).unwrap();
        assert_eq!(cpal.color(1, 0), Some([11, 10, 9, 12]));
        assert_eq!(cpal.color(1, 1), None);
    }
}
