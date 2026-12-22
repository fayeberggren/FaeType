//! `morx`, Apple's extended glyph metamorphosis table, and `ltag`
//! (`docs/design.md`, Tables): chains of subtables with their
//! feature flags, the extended state tables that drive them, and AAT
//! lookup tables of formats 0, 2, 4, 6, and 8.

use super::{Error, Result, from, slice, u16_at, u32_at};

/// The glyph ID that marks a deleted glyph.
pub const DELETED_GLYPH: u16 = 0xFFFF;

/// The predefined state table classes.
pub mod class {
    pub const END_OF_TEXT: u16 = 0;
    pub const OUT_OF_BOUNDS: u16 = 1;
    pub const DELETED_GLYPH: u16 = 2;
}

/// The value of `glyph` in the AAT lookup table `data` of 16-bit values,
/// `None` when the table has none for it or is malformed. Format 0
/// covers the face's `glyph_count` glyphs. O(log n).
pub fn lookup(data: &[u8], glyph: u16, glyph_count: u16) -> Option<u16> {
    match u16_at(data, 0).ok()? {
        0 => (glyph < glyph_count)
            .then(|| u16_at(data, 2 + 2 * usize::from(glyph)).ok())
            .flatten(),
        2 => {
            let unit = binary_search(data, 2, glyph, true)?;
            u16_at(unit, 4).ok()
        }
        4 => {
            let unit = binary_search(data, 2, glyph, true)?;
            let first = u16_at(unit, 2).ok()?;
            let values = usize::from(u16_at(unit, 4).ok()?);
            u16_at(data, values + 2 * usize::from(glyph - first)).ok()
        }
        6 => {
            let unit = binary_search(data, 1, glyph, false)?;
            u16_at(unit, 2).ok()
        }
        8 => {
            let first = u16_at(data, 2).ok()?;
            let count = u16_at(data, 4).ok()?;
            let index = glyph.checked_sub(first).filter(|&i| i < count)?;
            u16_at(data, 6 + 2 * usize::from(index)).ok()
        }
        _ => None,
    }
}

/// The unit of a binary search table after a lookup's format that holds
/// `glyph`: a segment (last, first) when `segments`, else a single glyph;
/// a final unit of 0xFFFF words is a terminator and not searched.
/// `words` is the terminator's length in words. O(log n).
fn binary_search(data: &[u8], words: usize, glyph: u16, segments: bool) -> Option<&[u8]> {
    let size = usize::from(u16_at(data, 2).ok()?);
    let mut count = usize::from(u16_at(data, 4).ok()?);
    let units = 12;
    if size < 2 * words + 2 {
        return None;
    }
    if count > 0 {
        let last = slice(data, units + (count - 1) * size, 2 * words).ok()?;
        if last.iter().all(|&b| b == 0xFF) {
            count -= 1;
        }
    }
    let (mut low, mut high) = (0, count);
    while low < high {
        let middle = low + (high - low) / 2;
        let unit = slice(data, units + middle * size, size).ok()?;
        let last = u16_at(unit, 0).ok()?;
        let first = if segments {
            u16_at(unit, 2).ok()?
        } else {
            last
        };
        if glyph < first {
            high = middle;
        } else if glyph > last {
            low = middle + 1;
        } else {
            return Some(unit);
        }
    }
    None
}

/// A `morx` table: its chains. The length a chain or a subtable claims
/// must fit the table and leads to the next one, but does not bound what
/// it holds, as in HarfBuzz: some fonts claim too few bytes.
#[derive(Clone, Copy, Debug)]
pub struct Morx<'a> {
    data: &'a [u8],
    count: u32,
}

/// A chain: its default flags, its feature records, and its subtables.
#[derive(Clone, Copy, Debug)]
pub struct Chain<'a> {
    pub default_flags: u32,
    features: &'a [u8],
    subtables: &'a [u8],
    /// The subtables it claims to hold.
    pub subtable_count: u32,
}

/// A feature record of a chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChainFeature {
    pub kind: u16,
    pub setting: u16,
    pub enable: u32,
    pub disable: u32,
}

/// A chain's subtable.
#[derive(Clone, Copy, Debug)]
pub struct Subtable<'a> {
    /// The coverage flags, the high byte of the coverage word.
    pub coverage: u8,
    /// 0 rearrangement, 1 contextual, 2 ligature, 4 noncontextual, 5
    /// insertion.
    pub kind: u8,
    pub flags: u32,
    /// The table from the end of the subtable's 12-byte header on.
    pub body: &'a [u8],
}

/// Subtable coverage flags.
pub mod coverage {
    pub const VERTICAL: u8 = 0x80;
    pub const BACKWARDS: u8 = 0x40;
    pub const ALL_DIRECTIONS: u8 = 0x20;
    pub const LOGICAL: u8 = 0x10;
}

impl<'a> Morx<'a> {
    /// The table in `data`, versions 2 and 3. O(1).
    pub fn parse(data: &'a [u8]) -> Result<Morx<'a>> {
        let version = u16_at(data, 0)?;
        if version < 2 {
            return Err(Error::Unsupported("morx version"));
        }
        Ok(Morx {
            data,
            count: u32_at(data, 4)?,
        })
    }

    /// The table's size in bytes.
    pub fn size(&self) -> usize {
        self.data.len()
    }

    /// The chains in order, ending at the first that does not fit. O(1)
    /// per chain.
    pub fn chains(&self) -> impl Iterator<Item = Chain<'a>> + 'a {
        let data = self.data;
        let mut at = 8usize;
        let mut left = self.count;
        std::iter::from_fn(move || {
            if left == 0 {
                return None;
            }
            left -= 1;
            let default_flags = u32_at(data, at).ok()?;
            let length = u32_at(data, at + 4).ok()? as usize;
            let features = u32_at(data, at + 8).ok()? as usize;
            let subtable_count = u32_at(data, at + 12).ok()?;
            if length < 16 {
                return None;
            }
            slice(data, at, length).ok()?;
            let features = slice(data, at + 16, features.checked_mul(12)?).ok()?;
            let subtables = from(data, at + 16 + features.len()).ok()?;
            at += length;
            Some(Chain {
                default_flags,
                features,
                subtables,
                subtable_count,
            })
        })
    }
}

impl<'a> Chain<'a> {
    pub fn features(&self) -> impl ExactSizeIterator<Item = ChainFeature> + 'a {
        self.features.chunks_exact(12).map(|record| ChainFeature {
            kind: u16::from_be_bytes([record[0], record[1]]),
            setting: u16::from_be_bytes([record[2], record[3]]),
            enable: u32::from_be_bytes([record[4], record[5], record[6], record[7]]),
            disable: u32::from_be_bytes([record[8], record[9], record[10], record[11]]),
        })
    }

    /// The subtables in order, ending at the first that does not fit.
    /// O(1) per subtable.
    pub fn subtables(&self) -> impl Iterator<Item = Subtable<'a>> + use<'a> {
        let data = self.subtables;
        let mut at = 0usize;
        let mut left = self.subtable_count;
        std::iter::from_fn(move || {
            if left == 0 {
                return None;
            }
            left -= 1;
            let length = u32_at(data, at).ok()? as usize;
            let coverage = u32_at(data, at + 4).ok()?;
            let flags = u32_at(data, at + 8).ok()?;
            if length < 12 {
                return None;
            }
            slice(data, at, length).ok()?;
            let body = &data[at + 12..];
            at += length;
            Some(Subtable {
                coverage: (coverage >> 24) as u8,
                kind: coverage as u8,
                flags,
                body,
            })
        })
    }
}

/// An extended state table: its class lookup, state array, and entries,
/// each entry a new state, flags, and `extra` bytes of the subtable's.
#[derive(Clone, Copy, Debug)]
pub struct StateTable<'a> {
    classes: u32,
    class_table: &'a [u8],
    states: &'a [u8],
    entries: &'a [u8],
    extra: usize,
}

/// A state table entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry<'a> {
    pub new_state: u16,
    pub flags: u16,
    pub data: &'a [u8],
}

impl<'a> StateTable<'a> {
    /// The state table at the start of `body`, its entries carrying
    /// `extra` bytes. O(1).
    pub fn parse(body: &'a [u8], extra: usize) -> Result<StateTable<'a>> {
        let classes = u32_at(body, 0)?;
        if classes < 4 {
            return Err(Error::Malformed("a state table of fewer than 4 classes"));
        }
        Ok(StateTable {
            classes,
            class_table: from(body, u32_at(body, 4)? as usize)?,
            states: from(body, u32_at(body, 8)? as usize)?,
            entries: from(body, u32_at(body, 12)? as usize)?,
            extra,
        })
    }

    /// The number of classes.
    pub fn class_count(&self) -> u32 {
        self.classes
    }

    /// The number of states whose row of entries the table holds.
    pub fn state_count(&self) -> usize {
        self.states.len() / (2 * self.classes as usize)
    }

    /// The class of `glyph`: deleted, its lookup's, or out of bounds.
    /// O(log n).
    pub fn class(&self, glyph: u16, glyph_count: u16) -> u16 {
        self.listed_class(glyph, glyph_count)
            .unwrap_or(class::OUT_OF_BOUNDS)
    }

    /// The class of `glyph` when it is deleted or the lookup gives it one
    /// of the table's classes. O(log n).
    pub fn listed_class(&self, glyph: u16, glyph_count: u16) -> Option<u16> {
        if glyph == DELETED_GLYPH {
            return Some(class::DELETED_GLYPH);
        }
        lookup(self.class_table, glyph, glyph_count)
            .filter(|&class| u32::from(class) < self.classes)
    }

    /// The entry of `state` at `class`, one of the table's. O(1).
    pub fn entry(&self, state: u16, class: u16) -> Result<Entry<'a>> {
        let cell = (u64::from(state) * u64::from(self.classes) + u64::from(class)) as usize;
        let index = usize::from(u16_at(self.states, 2 * cell)?);
        let size = 4 + self.extra;
        let entry = slice(self.entries, index * size, size)?;
        Ok(Entry {
            new_state: u16_at(entry, 0)?,
            flags: u16_at(entry, 2)?,
            data: &entry[4..],
        })
    }
}

/// Whether `ltag` tag `index` matches `language`, a lowercase BCP 47 tag:
/// the font's tag equals it or a prefix of it ending a subtag, compared
/// as HarfBuzz compares languages. O(tag length).
pub fn ltag_matches(ltag: &[u8], index: u32, language: &str) -> bool {
    let read = || -> Result<&[u8]> {
        let count = u32_at(ltag, 8)?;
        if index >= count {
            return Err(Error::Malformed("ltag index past the list"));
        }
        let at = 12 + 4 * index as usize;
        let offset = usize::from(u16_at(ltag, at)?);
        let length = usize::from(u16_at(ltag, at + 2)?);
        slice(ltag, offset, length)
    };
    let Ok(tag) = read() else {
        return false;
    };
    if tag.is_empty() || tag[0] == 0 {
        return language.is_empty();
    }
    if language.is_empty() {
        return false;
    }
    let specific = language.as_bytes();
    let mut l = 0;
    for &b in tag.iter().take(63) {
        let canonical = match b {
            b'A'..=b'Z' => b + 32,
            b'a'..=b'z' | b'0'..=b'9' | b'-' => b,
            b'_' => b'-',
            _ => break,
        };
        if specific.get(l) != Some(&canonical) {
            return false;
        }
        l += 1;
    }
    matches!(specific.get(l), None | Some(b'-'))
}

#[cfg(test)]
mod tests {
    use super::super::tests::Bytes;
    use super::*;

    #[test]
    fn lookups_of_every_format() {
        // Format 0 over 3 glyphs.
        let mut zero = Bytes::default();
        zero.u16(0).u16(7).u16(8).u16(9);
        assert_eq!(lookup(&zero.0, 1, 3), Some(8));
        assert_eq!(lookup(&zero.0, 3, 3), None);
        // Format 2: segments 10–12 → 1 and 20–20 → 2, with a terminator.
        let mut two = Bytes::default();
        two.u16(2).u16(6).u16(3).u16(0).u16(0).u16(0);
        two.u16(12).u16(10).u16(1);
        two.u16(20).u16(20).u16(2);
        two.u16(0xFFFF).u16(0xFFFF).u16(0);
        assert_eq!(lookup(&two.0, 11, 100), Some(1));
        assert_eq!(lookup(&two.0, 20, 100), Some(2));
        assert_eq!(lookup(&two.0, 13, 100), None);
        // Format 4: segment 5–6 with values at offset 18.
        let mut four = Bytes::default();
        four.u16(4).u16(6).u16(1).u16(0).u16(0).u16(0);
        four.u16(6).u16(5).u16(18);
        four.u16(40).u16(41);
        assert_eq!(lookup(&four.0, 6, 100), Some(41));
        // Format 6: single glyphs.
        let mut six = Bytes::default();
        six.u16(6).u16(4).u16(2).u16(0).u16(0).u16(0);
        six.u16(3).u16(30).u16(9).u16(90);
        assert_eq!(lookup(&six.0, 9, 100), Some(90));
        assert_eq!(lookup(&six.0, 4, 100), None);
        // Format 8: a trimmed array.
        let mut eight = Bytes::default();
        eight.u16(8).u16(4).u16(2).u16(44).u16(45);
        assert_eq!(lookup(&eight.0, 5, 100), Some(45));
        assert_eq!(lookup(&eight.0, 6, 100), None);
    }

    #[test]
    fn language_tags_match_prefixes_of_whole_subtags() {
        let mut ltag = Bytes::default();
        ltag.u32(1).u32(0).u32(1).u16(16).u16(2).bytes(b"sr");
        assert!(ltag_matches(&ltag.0, 0, "sr"));
        assert!(ltag_matches(&ltag.0, 0, "sr-latn-rs"));
        assert!(!ltag_matches(&ltag.0, 0, "srb"));
        assert!(!ltag_matches(&ltag.0, 0, ""));
        assert!(!ltag_matches(&ltag.0, 1, "sr"));
    }
}
