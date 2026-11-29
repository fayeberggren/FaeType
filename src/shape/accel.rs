//! What shaping prepares once per face (`docs/design.md`, Shaping):
//! `GDEF`, the lookups of `GSUB` and `GPOS` with their subtables resolved
//! through extensions, each subtable and lookup with a coverage digest,
//! the `kern` and `morx`
//! tables, and the plans built for the face, so a shaping call reads them
//! without parsing. A malformed `GSUB`, `GPOS`, or `GDEF` header leaves
//! that table out for the face; a malformed lookup has no subtables.

use std::ops::Range;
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
    plans: Mutex<Vec<Arc<Plan>>>,
}

pub const GSUB: usize = 0;
pub const GPOS: usize = 1;

/// The range of `table` in `font`'s bytes.
fn range_of(font: &Font, table: &[u8]) -> Range<usize> {
    let start = table.as_ptr() as usize - font.data().as_ptr() as usize;
    start..start + table.len()
}

impl Layout {
    /// The layout data of `font`. O(L + C) for L lookups and C coverage
    /// entries of their first subtables' coverage.
    pub fn new(font: &Font) -> Layout {
        let gdef_bytes = font
            .table(Tag::new(b"GDEF"))
            .filter(|t| Gdef::parse(t).is_ok());
        let gdef = gdef_bytes.map(|t| Gdef::parse(t).expect("checked"));
        let mark_sets = gdef.map_or(0, |gdef| gdef.mark_set_count());
        let prepare = |tag: &[u8; 4], kind: usize| {
            let data = font.table(Tag::new(tag))?;
            let table = Table::parse(data).ok()?;
            let lookups = (0..table.lookup_count())
                .map(|i| lookup_info(data, &table, i, kind, mark_sets))
                .collect();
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

/// Lookup `index` of `table`, resolved. O(subtables + coverage entries).
fn lookup_info(data: &[u8], table: &Table, index: u16, which: usize, mark_sets: u16) -> LookupInfo {
    let mut info = LookupInfo {
        kind: 0,
        props: 0,
        subtables: Vec::new(),
        digest: Digest::default(),
    };
    let Ok(lookup) = table.lookup(index) else {
        return info;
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
    let extension = if which == GSUB { 7 } else { 9 };
    for i in 0..lookup.subtable_count() {
        let Ok(mut subtable) = lookup.subtable(i) else {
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
            return info;
        }
        let offset = subtable.as_ptr() as usize - data.as_ptr() as usize;
        let mut digest = Digest::default();
        add_coverage(&mut digest, subtable, which, kind);
        info.digest.add_digest(&digest);
        info.subtables.push(Subtable {
            offset: offset as u32,
            digest,
        });
    }
    info
}

/// Adds the glyphs `subtable` may start at to `digest`, all glyphs when
/// its coverage cannot be read. O(coverage entries).
fn add_coverage(digest: &mut Digest, subtable: &[u8], which: usize, kind: u16) {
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
        (_, _, Some(_)) => Some(2),
        _ => None,
    };
    let coverage = coverage_at
        .and_then(u16_at)
        .and_then(|offset| subtable.get(usize::from(offset)..))
        .filter(|_| matches!(format, Some(1..=3)));
    match coverage {
        Some(coverage) if crate::tables::u16_at(coverage, 0).is_ok_and(|f| f == 1 || f == 2) => {
            layout::coverage_ranges(coverage, |first, last| digest.add_range(first, last));
        }
        _ => *digest = Digest::FULL,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
