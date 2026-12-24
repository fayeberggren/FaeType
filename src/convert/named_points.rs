//! Tables that give a place by the number of a point on a glyph's contours,
//! which other outlines number otherwise.
//!
//! The anchors of `GPOS` and the coordinates of `BASE` in format 2 (OpenType
//! 1.9, the chapters of those names) have the point beside the place, for
//! programs that move the one with the other as they fit it to the pixels.
//! Their format 1 is the same place without a point. Where there is the number
//! alone, the place is lost: the carets of `GDEF` in format 2, and in Apple's
//! tables (TrueType Reference Manual) the baselines, ligature carets, and
//! optical bounds of the formats that say so, and the attachments of `kerx`,
//! whose kerning may also vary with the tuples of `gvar`, by their numbers.

use std::borrow::Cow;
use std::collections::BTreeSet;

use super::shape::charge;
use crate::container::Sfnt;
use crate::tables::{Result, TRUNCATED, Tag, u16_at, u32_at};

/// The most offsets and counts read of a table, several times those of the
/// largest `GPOS` of real fonts.
const MAX_STEPS: usize = 1 << 24;

/// The offsets and counts read, and the bytes copied, that a unit of the
/// decoders' work ([`crate::outline::Work`]) stands for, measured.
const STEPS: u64 = 2;
const COPIED: u64 = 64;

/// Where `GDEF` has the offsets of its list of the points that anchors use,
/// and of its list of ligature carets.
const ATTACHMENTS: usize = 6;
const CARETS: usize = 8;

/// Apple's tables with a format that gives places by points, each with the
/// first of them.
const APPLE: [(&[u8; 4], u16); 3] = [(b"bsln", 2), (b"lcar", 1), (b"opbd", 1)];

/// Takes the points out of `face`'s tables, and says whether a place is lost
/// with them, or kerning. Each anchor and coordinate of format 2 becomes one of
/// format 1, which has the same fields before the point, in its place. The other
/// tables that give a place by a point alone go. Of `GDEF` its lists of ligature
/// carets and of the points that anchors use go, of which the latter gives no
/// place, and of `kerx` its subtables that name points or tuples. It takes from
/// `work` for the offsets it follows. O(b + n) for the b bytes of its tables and
/// the n offsets, at most [`MAX_STEPS`] a table.
pub fn forget(face: &mut Sfnt, work: &mut u64) -> Result<bool> {
    let mut lost = false;
    for (tag, first) in APPLE {
        let tag = Tag::new(tag);
        let table = face.tables.get(&tag);
        if table.is_some_and(|table| u16_at(table, 4).is_ok_and(|format| format >= first)) {
            face.tables.remove(&tag);
            lost = true;
        }
    }
    let kerx = Tag::new(b"kerx");
    if let Some(table) = face.tables.get(&kerx) {
        charge(work, table.len() as u64 / COPIED)?;
        if let Ok(Some(rest)) = without_outlines(table) {
            face.tables.insert(kerx, rest.into());
            lost = true;
        }
    }
    let [gpos, gdef] = [Tag::new(b"GPOS"), Tag::new(b"GDEF")];
    if let Some(table) = face.tables.get_mut(&gdef)
        && u16_at(table, ATTACHMENTS).is_ok_and(|list| list != 0)
    {
        Cow::to_mut(table)[ATTACHMENTS..ATTACHMENTS + 2].fill(0);
    }
    for tag in [gpos, Tag::new(b"BASE"), gdef] {
        let Some(table) = face.tables.get_mut(&tag) else {
            continue;
        };
        let mut walk = Walk {
            table,
            left: MAX_STEPS,
            found: BTreeSet::new(),
        };
        let _ = match tag {
            _ if tag == gpos => walk.anchors(),
            _ if tag == gdef => walk.carets(),
            _ => walk.coordinates(),
        };
        let (found, steps) = (walk.found, MAX_STEPS - walk.left);
        charge(work, steps as u64 / STEPS)?;
        if found.is_empty() {
            continue;
        }
        let table = Cow::to_mut(table);
        if tag == gdef {
            table[CARETS..CARETS + 2].fill(0);
            lost = true;
        } else {
            for at in found {
                table[at..at + 2].copy_from_slice(&[0, 1]);
            }
        }
    }
    Ok(lost)
}

/// `kerx` without the subtables that name points or tuples of the outlines: of
/// format 4, those whose flags have action type 0, and from version 4 on those
/// with a count of tuples. `None` where it has none of them. O(b) for its b
/// bytes.
fn without_outlines(kerx: &[u8]) -> Result<Option<Vec<u8>>> {
    let [version, count] = [u16_at(kerx, 0)?.into(), u32_at(kerx, 4)?];
    let (mut rest, mut kept, mut at) = (kerx[..8].to_vec(), 0, 8);
    for _ in 0..count {
        let size = (u32_at(kerx, at)? as usize).max(12);
        // The flags follow the subtable's header and that of its state table.
        let attaches = u32_at(kerx, at + 4)? & 0xff == 4 && u32_at(kerx, at + 28)? >> 30 == 0;
        if !attaches && (version < 4 || u32_at(kerx, at + 8)? == 0) {
            rest.extend(kerx.get(at..at + size).ok_or(TRUNCATED)?);
            kept += 1u32;
        }
        at += size;
    }
    rest[4..8].copy_from_slice(&kept.to_be_bytes());
    if version >= 3 {
        // No list, for any subtable, of the glyphs that it is for.
        rest.resize(rest.len() + 4 * kept as usize, 0xff);
    }
    Ok((kept < count).then_some(rest))
}

/// A walk through a table by its offsets, which ends where they lead past it.
struct Walk<'a> {
    table: &'a [u8],
    left: usize,
    /// Where the places of format 2 are.
    found: BTreeSet<usize>,
}

impl Walk<'_> {
    fn u16(&mut self, at: usize) -> Option<usize> {
        self.left = self.left.checked_sub(1)?;
        u16_at(self.table, at).ok().map(usize::from)
    }

    /// What the 16-bit offset at `at` leads to from `base`, `None` for 0.
    fn follow(&mut self, base: usize, at: usize) -> Option<usize> {
        match self.u16(at)? {
            0 => None,
            offset => Some(base + offset),
        }
    }

    /// Calls `each` with what each of the `count` offsets from `at` on, every
    /// `stride` bytes, leads to from `base`. A place that does not hold what
    /// it should ends its own part of the walk alone. O(count).
    fn each(
        &mut self,
        base: usize,
        at: usize,
        count: usize,
        stride: usize,
        mut each: impl FnMut(&mut Self, usize) -> Option<()>,
    ) -> Option<()> {
        for index in 0..count {
            if self.left == 0 {
                return None;
            }
            if let Some(to) = self.follow(base, at + stride * index) {
                let _ = each(self, to);
            }
        }
        Some(())
    }

    /// Notes the anchor, coordinate, or caret at `at` where it is of format 2.
    fn place(&mut self, at: usize) -> Option<()> {
        if self.u16(at)? == 2 {
            self.found.insert(at);
        }
        Some(())
    }

    /// Finds the anchors of `GPOS`: those of cursive attachment (lookup type
    /// 3), and of marks to bases, ligatures, and marks (4 to 6), also through
    /// an extension (9). O(n) for n offsets.
    fn anchors(&mut self) -> Option<()> {
        let lookups = self.follow(0, 8)?;
        let count = self.u16(lookups)?;
        self.each(lookups, lookups + 2, count, 2, |walk, lookup| {
            let kind = walk.u16(lookup)?;
            let count = walk.u16(lookup + 4)?;
            walk.each(lookup, lookup + 6, count, 2, |walk, at| {
                if kind != 9 {
                    return walk.attachment(kind, at);
                }
                let kind = walk.u16(at + 2)?;
                let offset = u32_at(walk.table, at + 4).ok()? as usize;
                walk.attachment(kind, at + offset)
            })
        })
    }

    /// Finds the anchors of the subtable at `at` of a lookup of type `kind`.
    /// O(n) for n offsets.
    fn attachment(&mut self, kind: usize, at: usize) -> Option<()> {
        match kind {
            3 => {
                let count = self.u16(at + 4)?;
                self.each(at, at + 6, 2 * count, 2, Self::place)
            }
            4..=6 => {
                let classes = self.u16(at + 6)?;
                if let Some(marks) = self.follow(at, at + 8) {
                    let count = self.u16(marks)?;
                    self.each(marks, marks + 4, count, 4, Self::place);
                }
                let bases = self.follow(at, at + 10)?;
                let count = self.u16(bases)?;
                if kind != 5 {
                    return self.each(bases, bases + 2, classes * count, 2, Self::place);
                }
                self.each(bases, bases + 2, count, 2, |walk, ligature| {
                    let count = walk.u16(ligature)?;
                    walk.each(ligature, ligature + 2, classes * count, 2, Self::place)
                })
            }
            _ => Some(()),
        }
    }

    /// Finds the carets of `GDEF`'s ligatures. O(n) for n offsets.
    fn carets(&mut self) -> Option<()> {
        let list = self.follow(0, CARETS)?;
        let count = self.u16(list + 2)?;
        self.each(list, list + 4, count, 2, |walk, ligature| {
            let count = walk.u16(ligature)?;
            walk.each(ligature, ligature + 2, count, 2, Self::place)
        })
    }

    /// Finds the coordinates of `BASE`: each axis's, by script, of the
    /// baselines and of the extents, those of the script and those of its
    /// languages. O(n) for n offsets.
    fn coordinates(&mut self) -> Option<()> {
        self.each(0, 4, 2, 2, |walk, axis| {
            let scripts = walk.follow(axis, axis + 2)?;
            let count = walk.u16(scripts)?;
            walk.each(scripts, scripts + 6, count, 6, |walk, script| {
                if let Some(values) = walk.follow(script, script) {
                    let count = walk.u16(values + 2)?;
                    walk.each(values, values + 4, count, 2, Self::place);
                }
                walk.each(script, script + 2, 1, 2, Self::extents);
                let languages = walk.u16(script + 4)?;
                walk.each(script, script + 10, languages, 6, Self::extents)
            })
        })
    }

    /// Finds the coordinates of the extents at `at`, and of the features'
    /// after them. O(n) for n offsets.
    fn extents(&mut self, at: usize) -> Option<()> {
        self.each(at, at, 2, 2, Self::place);
        let count = self.u16(at + 4)?;
        self.each(at, at + 10, count, 8, Self::place);
        self.each(at, at + 12, count, 8, Self::place)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables::base::tests::parent;

    /// Big-endian 16-bit words.
    fn words(words: &[u16]) -> Vec<u8> {
        words.iter().flat_map(|word| word.to_be_bytes()).collect()
    }

    /// An anchor of `format` at `x` and `y`, with a point after them.
    fn anchor(format: u16, x: u16, y: u16) -> Vec<u8> {
        words(&[format, x, y, 9])
    }

    /// `table` at `tag` after [`forget`], empty where it went, and whether a
    /// place was lost.
    fn forgotten(tag: &[u8; 4], table: Vec<u8>) -> (Vec<u8>, bool) {
        let tag = Tag::new(tag);
        let mut face = Sfnt {
            version: 0,
            tables: [(tag, Cow::Owned(table))].into(),
        };
        let lost = forget(&mut face, &mut { u64::MAX }).unwrap();
        (
            face.tables.remove(&tag).unwrap_or_default().into_owned(),
            lost,
        )
    }

    /// A `GPOS` with a mark, a ligature, and a cursive lookup, the last
    /// through an extension, whose anchors have `format`.
    fn gpos(format: u16) -> Vec<u8> {
        let of = |x| anchor(format, x, 500);
        let marks = |x| parent(words(&[1, 0, 0]), vec![(4, of(x))]);
        let bases = parent(words(&[2, 0, 0]), vec![(2, of(20)), (4, of(30))]);
        let to_base = vec![(8, marks(10)), (10, bases)];
        let to_base = parent(words(&[1, 0, 0, 1, 0, 0]), to_base);
        let ligature = parent(words(&[2, 0, 0]), vec![(2, of(50)), (4, of(60))]);
        let ligatures = parent(words(&[1, 0]), vec![(2, ligature)]);
        let to_ligature = vec![(8, marks(40)), (10, ligatures)];
        let to_ligature = parent(words(&[1, 0, 0, 1, 0, 0]), to_ligature);
        let cursive = parent(words(&[1, 0, 1, 0, 0]), vec![(6, of(70)), (8, of(80))]);
        let extension = [words(&[1, 3, 0, 8]), cursive].concat();
        let lookup = |kind, at| parent(words(&[kind, 0, 1, 0]), vec![(6, at)]);
        let lookups = vec![
            (2, lookup(4, to_base)),
            (4, lookup(5, to_ligature)),
            (6, lookup(9, extension)),
        ];
        let list = parent(words(&[3, 0, 0, 0]), lookups);
        parent(words(&[1, 0, 0, 0, 0]), vec![(8, list)])
    }

    #[test]
    fn anchors_keep_their_places_without_their_points() {
        assert_eq!(forgotten(b"GPOS", gpos(2)), (gpos(1), false));
        assert_eq!(forgotten(b"GPOS", gpos(3)), (gpos(3), false));
    }

    #[test]
    fn a_walk_takes_work_for_what_it_reads() {
        let tables = [(Tag::new(b"GPOS"), Cow::Owned(gpos(2)))].into();
        let (mut face, mut work) = (Sfnt { version: 0, tables }, 1000);
        forget(&mut face, &mut work).unwrap();
        assert!((950..990).contains(&work), "{work}");
    }

    #[test]
    fn a_table_cut_short_is_walked_as_far_as_it_goes() {
        let whole = gpos(2);
        for end in 0..whole.len() {
            let (table, _) = forgotten(b"GPOS", whole[..end].to_vec());
            assert_eq!(table.len(), end);
        }
    }

    #[test]
    fn coordinates_keep_their_places_without_their_points() {
        let base = |format| {
            let of = |y| words(&[format, y, 7, 9]);
            let values = parent(words(&[0, 1, 0]), vec![(4, of(1))]);
            let extents = |y| {
                let records = [words(&[0, 0, 1]), b"kern".to_vec(), words(&[0, 0])].concat();
                parent(
                    records,
                    vec![(0, of(y)), (2, of(y + 1)), (10, of(y + 2)), (12, of(y + 3))],
                )
            };
            let script = [words(&[0, 0, 1]), b"DEU ".to_vec(), words(&[0])].concat();
            let parts = vec![(0, values), (2, extents(10)), (10, extents(20))];
            let script = parent(script, parts);
            let scripts = [words(&[1]), b"latn".to_vec(), words(&[0])].concat();
            let axis = parent(
                words(&[0, 0]),
                vec![(2, parent(scripts, vec![(6, script)]))],
            );
            parent(words(&[1, 0, 0, 0]), vec![(4, axis.clone()), (6, axis)])
        };
        assert_eq!(forgotten(b"BASE", base(2)), (base(1), false));
    }

    #[test]
    fn apples_tables_by_points_go() {
        let table = |format| words(&[1, 0, format, 0]);
        for (tag, first) in APPLE {
            let kept = table(first - 1);
            assert_eq!(forgotten(tag, kept.clone()), (kept, false));
            assert_eq!(forgotten(tag, table(first)), (Vec::new(), true));
        }
    }

    #[test]
    fn kerning_by_points_or_tuples_goes_from_among_the_rest() {
        // The header of a subtable of format 4 and of its state table, then the
        // flags, whose action type is 1 for anchors.
        let subtable = |tuples: u16, action: u16| {
            let header = [0, 32, 0, 4, 0, tuples];
            [&header[..], &[0; 8], &[action << 14, 0]].concat()
        };
        let kerx = |version: u16, subtables: &[Vec<u16>]| {
            let header = vec![version, 0, 0, subtables.len() as u16];
            // From version 3 on, no list of glyphs for each.
            let lists = vec![0xffff; if version > 2 { 2 * subtables.len() } else { 0 }];
            words(&[header, subtables.concat(), lists].concat())
        };
        let [points, anchors, tuples] = [(0, 0), (0, 1), (3, 1)].map(|(a, b)| subtable(a, b));
        let all = [points.clone(), anchors.clone(), tuples.clone()];
        let without = |version, subtables: &[_]| forgotten(b"kerx", kerx(version, subtables));
        assert_eq!(
            without(4, &all),
            (kerx(4, std::slice::from_ref(&anchors)), true)
        );
        assert_eq!(
            without(2, &all),
            (kerx(2, &[anchors.clone(), tuples]), true)
        );
        assert_eq!(without(4, &[points]), (kerx(4, &[]), true));
        let kept = kerx(4, &[anchors]);
        assert_eq!(forgotten(b"kerx", kept.clone()), (kept, false));
    }

    #[test]
    fn carets_by_points_go_with_their_list() {
        let gdef = |formats: [u16; 2]| {
            let [first, second] = formats.map(|format| words(&[format, 300]));
            let ligature = parent(words(&[2, 0, 0]), vec![(2, first), (4, second)]);
            let list = parent(words(&[0, 1, 0]), vec![(4, ligature)]);
            parent(words(&[1, 0, 0, 0, 0, 0]), vec![(CARETS, list)])
        };
        assert_eq!(forgotten(b"GDEF", gdef([1, 1])), (gdef([1, 1]), false));
        let (table, lost) = forgotten(b"GDEF", gdef([1, 2]));
        assert!(lost);
        assert_eq!(table[CARETS..CARETS + 2], [0, 0]);
    }

    #[test]
    fn the_points_that_anchors_use_go() {
        let gdef = |list| words(&[1, 0, 0, list, 0, 0]);
        assert_eq!(forgotten(b"GDEF", gdef(12)), (gdef(0), false));
    }
}
