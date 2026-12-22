//! The checks HarfBuzz's sanitizer makes of a `GSUB` or `GPOS` before it
//! uses the table (`docs/design.md`, Shaping), as HarfBuzz 15.2.0 makes
//! them, found by running it on tables malformed one way at a time. A
//! table that fails any of them is ignored for the face, as HarfBuzz
//! ignores it.
//!
//! Every structure the table reaches from its header must lie within it:
//! the script, feature, and lookup lists and what they hold; each lookup
//! with its mark filtering set; each subtable of a type and format
//! OpenType 1.9 defines, with its coverages, class definitions, rule sets
//! and rules, sequences, alternate sets, ligatures, value records, pair
//! sets, mark arrays and their anchors with those anchors' device tables,
//! and anchor matrices; the parameters of `size`, `ss…`, and `cv…`
//! features; and `FeatureVariations` with its condition sets, axis-range
//! conditions, and substitutions, an alternate feature's parameters
//! checked by the tag of the feature it replaces. A null offset is an
//! empty structure, but for an extension's offset to a subtable of a known
//! type. The table also fails for a minor version past 1, a context or
//! chained context subtable of format 3 without input glyphs, an extension
//! that names the extension type, an extension lookup whose subtables
//! differ in type, `size` parameters without a design size or with more
//! than it but not a range that holds it and a name ID from 256 to 32767,
//! and a `FeatureVariations` or substitution table of a major version
//! other than 1.
//!
//! What HarfBuzz checks only as it reads it is left to shaping: the
//! anchors of cursive attachments and of anchor matrices, which attach
//! nothing where they do not fit ([`gpos`](super::gpos)), and value
//! records' device tables, which then add nothing. A lookup type or a
//! format OpenType 1.9 does not define applies nothing and is read no
//! further than its format, which HarfBuzz does too, except for the
//! formats it reads beyond OpenType 1.9, such as the 24-bit ones of
//! ISO/IEC 14496-22, which FæType neither applies nor checks.
//!
//! Each check returns `None` where HarfBuzz rejects the table, and draws
//! on the table's `Budget`.

use crate::tables::layout::{Table, device_size, flag};

use super::accel::{GPOS, GSUB};

/// What checking a `GSUB` or `GPOS` may read, as HarfBuzz's sanitizer
/// bounds checking a table (`hb-sanitize.hh` at `6aa278829ef3`): fewer
/// than 16.384 subtables over all its lookups, a lookup listed twice
/// counted twice (`HB_SANITIZE_MAX_SUBTABLES`), and fewer bytes than 64
/// per byte of the table, at least 16.384 and at most 2³⁰ − 1
/// (`HB_SANITIZE_MAX_OPS_FACTOR`, `_MIN`, and `_MAX`), counted, as
/// HarfBuzz counts them, over every array checked, a lookup's subtable
/// offsets twice. A table past either fails, so checking one takes
/// O(lookups + table bytes) time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Budget {
    /// Subtables left to check.
    subtables: usize,
    /// Array bytes left to check.
    bytes: usize,
}

impl Budget {
    /// The budget of a table of `len` bytes.
    fn new(len: usize) -> Budget {
        Budget {
            subtables: 0x4000 - 1,
            bytes: byte_limit(len),
        }
    }
}

/// The bytes that checking a table of `len` bytes must read fewer than
/// (`Budget`). O(1).
pub(super) fn byte_limit(len: usize) -> usize {
    len.saturating_mul(64).clamp(0x4000, 0x3FFF_FFFF)
}

/// Whether `GSUB` or `GPOS` (`which`) `data` passes HarfBuzz's checks
/// within its `Budget`. O(L + n) for L lookups and the n array bytes
/// the checks read, at most 64 per byte of the table.
pub fn check(data: &[u8], which: usize) -> bool {
    run(data, which).0
}

/// [`check`], with the budget it leaves. O(as for [`check`]).
fn run(data: &[u8], which: usize) -> (bool, Budget) {
    let mut checker = Checker {
        data,
        which,
        budget: Budget::new(data.len()),
    };
    (checker.table().is_some(), checker.budget)
}

/// A table's bytes, which of `GSUB` and `GPOS` it is, and the budget its
/// checks draw on. Places are byte offsets from the table's start.
struct Checker<'a> {
    data: &'a [u8],
    which: usize,
    budget: Budget,
}

/// The size of a value record of `format`, whose low 8 bits each give a
/// 16-bit value. O(1).
fn value_size(format: u16) -> usize {
    2 * (format & 0xFF).count_ones() as usize
}

impl Checker<'_> {
    fn u16(&self, at: usize) -> Option<u16> {
        let bytes = self.data.get(at..at.checked_add(2)?)?;
        Some(u16::from_be_bytes([bytes[0], bytes[1]]))
    }

    fn u32(&self, at: usize) -> Option<u32> {
        let bytes = self.data.get(at..at.checked_add(4)?)?;
        Some(u32::from_be_bytes(bytes.try_into().expect("4 bytes")))
    }

    /// Whether `len` bytes at `at` lie within the table. O(1).
    fn fits(&self, at: usize, len: usize) -> Option<()> {
        (at.checked_add(len)? <= self.data.len()).then_some(())
    }

    /// Checks an array of `count` records of `size` bytes at `at`,
    /// drawing its bytes from the budget. O(1).
    fn array(&mut self, at: usize, count: usize, size: usize) -> Option<()> {
        let bytes = count.checked_mul(size)?;
        self.fits(at, bytes)?;
        self.charge(bytes)
    }

    /// Draws `bytes` from the budget, failing where none would be left.
    /// O(1).
    fn charge(&mut self, bytes: usize) -> Option<()> {
        self.budget.bytes = (self.budget.bytes.checked_sub(bytes)).filter(|&left| left > 0)?;
        Some(())
    }

    /// The place the 16-bit offset at `at` gives from `base`:
    /// `Some(None)` for a null offset, and `None` when it cannot be read.
    /// O(1).
    fn offset16(&self, base: usize, at: usize) -> Option<Option<usize>> {
        match self.u16(at)? {
            0 => Some(None),
            offset => Some(Some(base + usize::from(offset))),
        }
    }

    /// The place the 32-bit offset at `at` gives from `base`:
    /// `Some(None)` for a null offset, and `None` when it cannot be read.
    /// O(1).
    fn offset32(&self, base: usize, at: usize) -> Option<Option<usize>> {
        match self.u32(at)? {
            0 => Some(None),
            offset => Some(Some(base.checked_add(usize::try_from(offset).ok()?)?)),
        }
    }

    /// Checks with `check` what the 16-bit offset at `at` from `base`
    /// points to, unless it is null. O(1) plus `check`.
    fn optional(
        &mut self,
        base: usize,
        at: usize,
        check: impl FnOnce(&mut Self, usize) -> Option<()>,
    ) -> Option<()> {
        match self.offset16(base, at)? {
            Some(target) => check(self, target),
            None => Some(()),
        }
    }

    /// Checks an array of `count` 16-bit offsets at `at` from `base`, and
    /// with `check` what each that is not null points to. O(count) plus
    /// the checks.
    fn offsets(
        &mut self,
        base: usize,
        at: usize,
        count: u16,
        mut check: impl FnMut(&mut Self, usize) -> Option<()>,
    ) -> Option<()> {
        self.array(at, usize::from(count), 2)?;
        for i in 0..usize::from(count) {
            if let Some(target) = self.offset16(base, at + 2 * i)? {
                check(self, target)?;
            }
        }
        Some(())
    }

    /// The table: its header, then its lists, lookups, and feature
    /// variations, every lookup's subtables counted first, as HarfBuzz
    /// counts them. O(as for [`check`]).
    fn table(&mut self) -> Option<()> {
        let table = Table::parse(self.data).ok()?;
        let minor = self.u16(2)?;
        if minor > 1 {
            return None;
        }
        for i in 0..table.lookup_count() {
            let count = table.lookup(i).map_or(0, |lookup| lookup.subtable_count());
            self.budget.subtables = self.budget.subtables.checked_sub(usize::from(count))?;
        }
        self.optional(0, 4, Self::script_list)?;
        let features = self.offset16(0, 6)?;
        if let Some(at) = features {
            self.feature_list(at)?;
        }
        self.optional(0, 8, Self::lookup_list)?;
        if minor == 1 {
            if let Some(at) = self.offset32(0, 10)? {
                self.feature_variations(at, features)?;
            }
        }
        Some(())
    }

    /// A script list: each script, its default language system, and its
    /// other language systems. O(s + l) for s scripts and l language
    /// systems.
    fn script_list(&mut self, at: usize) -> Option<()> {
        let count = usize::from(self.u16(at)?);
        self.array(at + 2, count, 6)?;
        for i in 0..count {
            self.optional(at, at + 2 + 6 * i + 4, Self::script)?;
        }
        Some(())
    }

    /// A script: its language systems. O(l) for l language systems.
    fn script(&mut self, at: usize) -> Option<()> {
        self.optional(at, at, Self::language_system)?;
        let count = usize::from(self.u16(at + 2)?);
        self.array(at + 4, count, 6)?;
        for i in 0..count {
            self.optional(at, at + 4 + 6 * i + 4, Self::language_system)?;
        }
        Some(())
    }

    /// A language system: its feature indices. O(1).
    fn language_system(&mut self, at: usize) -> Option<()> {
        let count = self.u16(at + 4)?;
        self.array(at + 6, usize::from(count), 2)
    }

    /// A feature list: each feature with its parameters. O(f) for f
    /// features.
    fn feature_list(&mut self, at: usize) -> Option<()> {
        let count = usize::from(self.u16(at)?);
        self.array(at + 2, count, 6)?;
        for i in 0..count {
            let tag = self.tag(at + 2 + 6 * i);
            self.optional(at, at + 2 + 6 * i + 4, |c, feature| c.feature(feature, tag))?;
        }
        Some(())
    }

    /// The tag at `at`. O(1).
    fn tag(&self, at: usize) -> Option<[u8; 4]> {
        self.data.get(at..at.checked_add(4)?)?.try_into().ok()
    }

    /// A feature table, its parameters read by `tag`, the tag of the
    /// feature it is or replaces, if any. O(1).
    fn feature(&mut self, at: usize, tag: Option<[u8; 4]>) -> Option<()> {
        let params = self.offset16(at, at)?;
        let count = self.u16(at + 2)?;
        self.array(at + 4, usize::from(count), 2)?;
        match (params, tag) {
            (Some(params), Some(tag)) => self.feature_params(params, tag),
            _ => Some(()),
        }
    }

    /// The parameters of a feature of `tag`: those of `size`, whose values
    /// HarfBuzz constrains, of the stylistic sets `ss…`, and of the
    /// character variants `cv…`; any other feature's are not read. O(1).
    fn feature_params(&mut self, at: usize, tag: [u8; 4]) -> Option<()> {
        match &tag {
            b"size" => {
                self.fits(at, 10)?;
                let design = self.u16(at)?;
                let subfamily = self.u16(at + 2)?;
                let name = self.u16(at + 4)?;
                let (start, end) = (self.u16(at + 6)?, self.u16(at + 8)?);
                let design_only = subfamily == 0 && name == 0 && start == 0 && end == 0;
                let ranged = (start..=end).contains(&design) && (256..=32767).contains(&name);
                (design != 0 && (design_only || ranged)).then_some(())
            }
            [b's', b's', ..] => self.fits(at, 4),
            [b'c', b'v', ..] => {
                let count = self.u16(at + 12)?;
                self.array(at + 14, usize::from(count), 3)
            }
            _ => Some(()),
        }
    }

    /// A lookup list: each lookup. O(L + S) for L lookups and S
    /// subtables, plus the subtables' checks.
    fn lookup_list(&mut self, at: usize) -> Option<()> {
        let count = self.u16(at)?;
        self.offsets(at, at + 2, count, Self::lookup)
    }

    /// The lookup type of extensions in this table.
    fn extension_kind(&self) -> u16 {
        if self.which == GSUB { 7 } else { 9 }
    }

    /// Whether lookup type `kind` is one OpenType 1.9 defines in this
    /// table, the extension type aside.
    fn known(&self, kind: u16) -> bool {
        match self.which {
            GSUB => matches!(kind, 1..=6 | 8),
            _ => matches!(kind, 1..=8),
        }
    }

    /// A lookup: its subtables, and its mark filtering set when its flags
    /// name one; an extension lookup's subtables, a null one of type 0,
    /// all of one type. O(s) for s subtables, plus their checks.
    fn lookup(&mut self, at: usize) -> Option<()> {
        let kind = self.u16(at)?;
        let flags = self.u16(at + 2)?;
        let count = self.u16(at + 4)?;
        self.array(at + 6, usize::from(count), 2)?;
        // HarfBuzz counts a lookup's subtable offsets twice.
        self.charge(2 * usize::from(count))?;
        if flags & flag::USE_MARK_FILTERING_SET != 0 {
            self.fits(at + 6 + 2 * usize::from(count), 2)?;
        }
        let mut kinds = None;
        for i in 0..usize::from(count) {
            let subtable = self.offset16(at, at + 6 + 2 * i)?;
            if kind == self.extension_kind() {
                let inner = match subtable {
                    Some(subtable) => self.extension(subtable)?,
                    None => 0,
                };
                if *kinds.get_or_insert(inner) != inner {
                    return None;
                }
            } else if let Some(subtable) = subtable {
                self.subtable(kind, subtable)?;
            }
        }
        Some(())
    }

    /// An extension subtable, giving the type it names: 0 for a format
    /// other than 1, which is not read further. A known type's offset must
    /// not be null. O(1) plus the subtable's check.
    fn extension(&mut self, at: usize) -> Option<u16> {
        if self.u16(at)? != 1 {
            return Some(0);
        }
        let kind = self.u16(at + 2)?;
        let offset = self.offset32(at, at + 4)?;
        if kind == self.extension_kind() {
            return None;
        }
        if self.known(kind) {
            self.subtable(kind, offset?)?;
        }
        Some(kind)
    }

    /// A subtable of lookup type `kind`; one of an unknown type is not
    /// read. O(as for its type).
    fn subtable(&mut self, kind: u16, at: usize) -> Option<()> {
        match (self.which, kind) {
            (GSUB, 1) => self.single_substitution(at),
            (GSUB, 2 | 3) => self.sequences(at),
            (GSUB, 4) => self.ligatures(at),
            (GSUB, 5) | (GPOS, 7) => self.context(at),
            (GSUB, 6) | (GPOS, 8) => self.chain_context(at),
            (GSUB, 8) => self.reverse_chain(at),
            (GPOS, 1) => self.single_positioning(at),
            (GPOS, 2) => self.pair(at),
            (GPOS, 3) => self.cursive(at),
            (GPOS, 4 | 6) => self.marks(at, false),
            (GPOS, 5) => self.marks(at, true),
            _ => Some(()),
        }
    }

    /// A coverage table of format 1 or 2; another format is not read.
    /// O(1).
    fn coverage(&mut self, at: usize) -> Option<()> {
        match self.u16(at)? {
            1 => {
                let count = self.u16(at + 2)?;
                self.array(at + 4, usize::from(count), 2)
            }
            2 => {
                let count = self.u16(at + 2)?;
                self.array(at + 4, usize::from(count), 6)
            }
            _ => Some(()),
        }
    }

    /// The coverage the offset at `at` from `base` points to, if any.
    /// O(1).
    fn coverage_at(&mut self, base: usize, at: usize) -> Option<()> {
        self.optional(base, at, Self::coverage)
    }

    /// A class definition of format 1 or 2, if the offset at `at` from
    /// `base` is not null; another format is not read. O(1).
    fn classes_at(&mut self, base: usize, at: usize) -> Option<()> {
        self.optional(base, at, |c, at| match c.u16(at)? {
            1 => {
                let count = c.u16(at + 4)?;
                c.array(at + 6, usize::from(count), 2)
            }
            2 => {
                let count = c.u16(at + 2)?;
                c.array(at + 4, usize::from(count), 6)
            }
            _ => Some(()),
        })
    }

    /// A device or variation index table: its header, and a hinting
    /// table's deltas. O(1).
    fn device(&mut self, at: usize) -> Option<()> {
        let size = device_size(self.data.get(at..)?)?;
        self.array(at + 6, size - 6, 1)
    }

    /// An anchor of format 1, 2, or 3, the last with its device tables;
    /// another format is not read. O(1).
    fn anchor(&mut self, at: usize) -> Option<()> {
        match self.u16(at)? {
            1 => self.fits(at, 6),
            2 => self.fits(at, 8),
            3 => {
                self.fits(at, 10)?;
                self.optional(at, at + 6, Self::device)?;
                self.optional(at, at + 8, Self::device)
            }
            _ => Some(()),
        }
    }

    /// `GSUB` type 1. O(1).
    fn single_substitution(&mut self, at: usize) -> Option<()> {
        match self.u16(at)? {
            1 => self.fits(at, 6)?,
            2 => {
                let count = self.u16(at + 4)?;
                self.array(at + 6, usize::from(count), 2)?;
            }
            _ => return Some(()),
        }
        self.coverage_at(at, at + 2)
    }

    /// `GSUB` types 2 and 3: sequences or alternate sets, each a glyph
    /// array. O(n) for n of them.
    fn sequences(&mut self, at: usize) -> Option<()> {
        if self.u16(at)? != 1 {
            return Some(());
        }
        self.coverage_at(at, at + 2)?;
        let count = self.u16(at + 4)?;
        self.offsets(at, at + 6, count, |c, sequence| {
            let glyphs = c.u16(sequence)?;
            c.array(sequence + 2, usize::from(glyphs), 2)
        })
    }

    /// `GSUB` type 4: ligature sets, each of ligatures of a component
    /// count and the components after the first. O(s + l) for s sets of l
    /// ligatures in all.
    fn ligatures(&mut self, at: usize) -> Option<()> {
        if self.u16(at)? != 1 {
            return Some(());
        }
        self.coverage_at(at, at + 2)?;
        let count = self.u16(at + 4)?;
        self.offsets(at, at + 6, count, |c, set| {
            let count = c.u16(set)?;
            c.offsets(set, set + 2, count, |c, ligature| {
                let components = c.u16(ligature + 2)?;
                c.array(ligature + 4, usize::from(components.saturating_sub(1)), 2)
            })
        })
    }

    /// `GSUB` type 5 and `GPOS` type 7: rule sets by glyph or class, or
    /// one rule of coverages, at least one. O(s + r + c) for s rule sets
    /// of r rules in all, or c coverages.
    fn context(&mut self, at: usize) -> Option<()> {
        match self.u16(at)? {
            1 => {
                self.coverage_at(at, at + 2)?;
                let count = self.u16(at + 4)?;
                self.offsets(at, at + 6, count, Self::rule_set)
            }
            2 => {
                self.coverage_at(at, at + 2)?;
                self.classes_at(at, at + 4)?;
                let count = self.u16(at + 6)?;
                self.offsets(at, at + 8, count, Self::rule_set)
            }
            3 => {
                let glyphs = self.u16(at + 2)?;
                let records = self.u16(at + 4)?;
                if glyphs == 0 {
                    return None;
                }
                self.offsets(at, at + 6, glyphs, Self::coverage)?;
                self.array(at + 6 + 2 * usize::from(glyphs), usize::from(records), 4)
            }
            _ => Some(()),
        }
    }

    /// A rule set of context rules: each its input after the first glyph
    /// and its lookup records. O(r) for r rules.
    fn rule_set(&mut self, at: usize) -> Option<()> {
        let count = self.u16(at)?;
        self.offsets(at, at + 2, count, |c, rule| {
            let input = usize::from(c.u16(rule)?.saturating_sub(1));
            let records = c.u16(rule + 2)?;
            c.array(rule + 4, input, 2)?;
            c.array(rule + 4 + 2 * input, usize::from(records), 4)
        })
    }

    /// `GSUB` type 6 and `GPOS` type 8: chained rule sets by glyph or
    /// class, or one rule of coverages, at least one of input. O(s + r +
    /// c) for s rule sets of r rules in all, or c coverages.
    fn chain_context(&mut self, at: usize) -> Option<()> {
        match self.u16(at)? {
            1 => {
                self.coverage_at(at, at + 2)?;
                let count = self.u16(at + 4)?;
                self.offsets(at, at + 6, count, Self::chain_rule_set)
            }
            2 => {
                self.coverage_at(at, at + 2)?;
                for classes in [at + 4, at + 6, at + 8] {
                    self.classes_at(at, classes)?;
                }
                let count = self.u16(at + 10)?;
                self.offsets(at, at + 12, count, Self::chain_rule_set)
            }
            3 => {
                let backtrack = self.u16(at + 2)?;
                self.offsets(at, at + 4, backtrack, Self::coverage)?;
                let input_at = at + 4 + 2 * usize::from(backtrack);
                let input = self.u16(input_at)?;
                if input == 0 {
                    return None;
                }
                self.offsets(at, input_at + 2, input, Self::coverage)?;
                let ahead_at = input_at + 2 + 2 * usize::from(input);
                let ahead = self.u16(ahead_at)?;
                self.offsets(at, ahead_at + 2, ahead, Self::coverage)?;
                let records_at = ahead_at + 2 + 2 * usize::from(ahead);
                let records = self.u16(records_at)?;
                self.array(records_at + 2, usize::from(records), 4)
            }
            _ => Some(()),
        }
    }

    /// A rule set of chained context rules: each its backtrack, its input
    /// after the first glyph, its lookahead, and its lookup records. O(r)
    /// for r rules.
    fn chain_rule_set(&mut self, at: usize) -> Option<()> {
        let count = self.u16(at)?;
        self.offsets(at, at + 2, count, |c, rule| {
            let backtrack = usize::from(c.u16(rule)?);
            c.array(rule + 2, backtrack, 2)?;
            let input_at = rule + 2 + 2 * backtrack;
            let input = usize::from(c.u16(input_at)?.saturating_sub(1));
            c.array(input_at + 2, input, 2)?;
            let ahead_at = input_at + 2 + 2 * input;
            let ahead = usize::from(c.u16(ahead_at)?);
            c.array(ahead_at + 2, ahead, 2)?;
            let records_at = ahead_at + 2 + 2 * ahead;
            let records = c.u16(records_at)?;
            c.array(records_at + 2, usize::from(records), 4)
        })
    }

    /// `GSUB` type 8: the coverages before and after, and a substitute
    /// per covered glyph. O(c) for c coverages.
    fn reverse_chain(&mut self, at: usize) -> Option<()> {
        if self.u16(at)? != 1 {
            return Some(());
        }
        self.coverage_at(at, at + 2)?;
        let backtrack = self.u16(at + 4)?;
        self.offsets(at, at + 6, backtrack, Self::coverage)?;
        let ahead_at = at + 6 + 2 * usize::from(backtrack);
        let ahead = self.u16(ahead_at)?;
        self.offsets(at, ahead_at + 2, ahead, Self::coverage)?;
        let substitutes_at = ahead_at + 2 + 2 * usize::from(ahead);
        let substitutes = self.u16(substitutes_at)?;
        self.array(substitutes_at + 2, usize::from(substitutes), 2)
    }

    /// `GPOS` type 1: one value record, or one per covered glyph. O(1).
    fn single_positioning(&mut self, at: usize) -> Option<()> {
        match self.u16(at)? {
            1 => {
                let format = self.u16(at + 4)?;
                self.fits(at + 6, value_size(format))?;
            }
            2 => {
                let format = self.u16(at + 4)?;
                let count = self.u16(at + 6)?;
                self.array(at + 8, usize::from(count), value_size(format))?;
            }
            _ => return Some(()),
        }
        self.coverage_at(at, at + 2)
    }

    /// `GPOS` type 2: pair sets by first glyph, or a record per pair of
    /// classes. O(s) for s pair sets.
    fn pair(&mut self, at: usize) -> Option<()> {
        let format = self.u16(at)?;
        if !matches!(format, 1 | 2) {
            return Some(());
        }
        self.coverage_at(at, at + 2)?;
        let values = value_size(self.u16(at + 4)?) + value_size(self.u16(at + 6)?);
        if format == 1 {
            let count = self.u16(at + 8)?;
            return self.offsets(at, at + 10, count, |c, set| {
                let pairs = c.u16(set)?;
                c.array(set + 2, usize::from(pairs), 2 + values)
            });
        }
        self.classes_at(at, at + 8)?;
        self.classes_at(at, at + 10)?;
        let first = usize::from(self.u16(at + 12)?);
        let second = usize::from(self.u16(at + 14)?);
        self.array(at + 16, first * second, values)
    }

    /// `GPOS` type 3: an entry and exit anchor offset per covered glyph,
    /// the anchors left to shaping. O(1).
    fn cursive(&mut self, at: usize) -> Option<()> {
        if self.u16(at)? != 1 {
            return Some(());
        }
        self.coverage_at(at, at + 2)?;
        let count = self.u16(at + 4)?;
        self.array(at + 6, usize::from(count), 4)
    }

    /// `GPOS` types 4 and 6, and with `ligature` type 5: the mark array
    /// with its anchors, and the anchor matrix of the bases, of each
    /// ligature, or of the marks before, its anchors left to shaping. O(m
    /// + l) for m marks and l ligatures.
    fn marks(&mut self, at: usize, ligature: bool) -> Option<()> {
        if self.u16(at)? != 1 {
            return Some(());
        }
        self.coverage_at(at, at + 2)?;
        self.coverage_at(at, at + 4)?;
        let classes = usize::from(self.u16(at + 6)?);
        self.optional(at, at + 8, |c, marks| {
            let count = usize::from(c.u16(marks)?);
            c.array(marks + 2, count, 4)?;
            for i in 0..count {
                c.optional(marks, marks + 2 + 4 * i + 2, Self::anchor)?;
            }
            Some(())
        })?;
        let matrix = |c: &mut Self, matrix: usize| {
            let rows = usize::from(c.u16(matrix)?);
            c.array(matrix + 2, rows * classes, 2)
        };
        self.optional(at, at + 10, |c, list| {
            if !ligature {
                return matrix(c, list);
            }
            let count = c.u16(list)?;
            c.offsets(list, list + 2, count, matrix)
        })
    }

    /// `FeatureVariations` of major version 1: its records' condition
    /// sets and substitutions, an alternate feature's parameters read by
    /// the tag of the feature at its index in the list at `features`. O(r
    /// + c + s) for r records of c conditions and s substitutions in all.
    fn feature_variations(&mut self, at: usize, features: Option<usize>) -> Option<()> {
        if self.u16(at)? != 1 {
            return None;
        }
        let count = usize::try_from(self.u32(at + 4)?).ok()?;
        self.array(at + 8, count, 8)?;
        for i in 0..count {
            let record = at + 8 + 8 * i;
            if let Some(set) = self.offset32(at, record)? {
                self.condition_set(set)?;
            }
            if let Some(substitutions) = self.offset32(at, record + 4)? {
                self.substitutions(substitutions, features)?;
            }
        }
        Some(())
    }

    /// A condition set: each condition, an axis range for format 1;
    /// another format is not read. O(c) for c conditions.
    fn condition_set(&mut self, at: usize) -> Option<()> {
        let count = usize::from(self.u16(at)?);
        self.array(at + 2, count, 4)?;
        for i in 0..count {
            if let Some(condition) = self.offset32(at, at + 2 + 4 * i)? {
                if self.u16(condition)? == 1 {
                    self.fits(condition, 8)?;
                }
            }
        }
        Some(())
    }

    /// A feature table substitution of major version 1: each alternate
    /// feature. O(s) for s substitutions.
    fn substitutions(&mut self, at: usize, features: Option<usize>) -> Option<()> {
        if self.u16(at)? != 1 {
            return None;
        }
        let count = usize::from(self.u16(at + 4)?);
        self.array(at + 6, count, 6)?;
        for i in 0..count {
            let record = at + 6 + 6 * i;
            let index = usize::from(self.u16(record)?);
            // The tag of the feature it replaces, if the list has it.
            let tag = features
                .filter(|&list| index < usize::from(self.u16(list).unwrap_or(0)))
                .and_then(|list| self.tag(list + 2 + 6 * index));
            if let Some(feature) = self.offset32(at, record + 2)? {
                self.feature(feature, tag)?;
            }
        }
        Some(())
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::shape::tests::{Lookup, anchor, face, glyphs, layout_table, lookup, run as shape};
    use crate::tables::tests::Bytes;

    /// A `GSUB` without scripts or features whose lookup list names one
    /// lookup `lookups` times, which names one single substitution of
    /// `format` `subtables` times, whose coverage holds the glyphs below
    /// `glyphs`. O(lookups + subtables + glyphs).
    pub(in crate::shape) fn shared_gsub(
        lookups: u16,
        subtables: u16,
        format: u16,
        glyphs: u16,
    ) -> Vec<u8> {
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
    fn checking_a_table_stays_within_its_budget() {
        // 128 KiB whose lookup list names one lookup 32.766 times, which
        // names one subtable 32.764 times: 1,07 × 10⁹ subtables, each a
        // coverage to read, failed at the first lookup's count, before
        // any array is read.
        let gsub = shared_gsub(32766, 32764, 1, 1);
        assert!(gsub.len() < 129 * 1024);
        assert_eq!(run(&gsub, GSUB), (false, Budget::new(gsub.len())));
        // The face leaves it out and shapes without it.
        let instance = face(&[(b"GSUB", gsub)]);
        assert!(instance.face().layout().tables[GSUB].is_none());
        assert_eq!(glyphs(&shape(&instance, "ab", &[])), [1, 2]);

        // 160 KiB of one lookup that names one subtable 16.383 times,
        // within the subtable limit, whose coverage lists 65.535 glyphs:
        // 2,1 × 10⁹ bytes to read, failed where the next coverage would
        // reach 64 bytes per byte of the table, after the lookup list's
        // offset and the lookup's 16.383, counted twice.
        let gsub = shared_gsub(1, 16383, 1, 65535);
        assert!(gsub.len() < 161 * 1024);
        let coverage = 2 * 65535;
        assert!(16383 * coverage > 2_100_000_000);
        let full = Budget::new(gsub.len());
        assert_eq!(full.bytes, 64 * gsub.len());
        let (passed, left) = run(&gsub, GSUB);
        assert!(!passed);
        let offsets = 2 + 4 * 16383;
        assert_eq!(
            full.bytes - left.bytes,
            offsets + (full.bytes - offsets - 1) / coverage * coverage
        );

        // HarfBuzz 15.2.0 keeps 16.383 subtables of a coverage of 62
        // glyphs and drops them with 63.
        assert!(check(&shared_gsub(1, 16383, 1, 62), GSUB));
        assert!(!check(&shared_gsub(1, 16383, 1, 63), GSUB));
        // At HarfBuzz's limit, 16.383 subtables in all pass, and 16.384
        // fail; a lookup listed twice counts twice.
        assert!(check(&shared_gsub(3, 5461, 1, 1), GSUB));
        assert!(!check(&shared_gsub(2, 8192, 1, 1), GSUB));
        // A format OpenType does not define is not read past its format.
        let gsub = shared_gsub(1, 16383, 5, 65535);
        let (passed, left) = run(&gsub, GSUB);
        assert!(passed);
        assert_eq!(Budget::new(gsub.len()).bytes - left.bytes, offsets);
        // The budget's least and most.
        assert_eq!(Budget::new(10).bytes, 0x4000);
        assert_eq!(Budget::new(usize::MAX).bytes, 0x3FFF_FFFF);
    }

    /// The bytes of the 16-bit `words`. O(n).
    fn words(words: &[u16]) -> Vec<u8> {
        words.iter().flat_map(|word| word.to_be_bytes()).collect()
    }

    /// Whether a `GSUB` or `GPOS` (`which`) of `lookups`, which no
    /// feature names, passes. O(table bytes).
    fn passes(which: usize, lookups: Vec<Lookup>) -> bool {
        check(&layout_table(&[], &[], &lookups), which)
    }

    /// A single substitution of format 1 adding 3 to glyph 2.
    fn single() -> Vec<u8> {
        words(&[1, 6, 3, 1, 1, 2])
    }

    /// An extension subtable of `format` to a subtable of `kind`, at
    /// `offset`, or after it at 8 when `None`.
    fn extension(format: u16, kind: u16, offset: Option<u32>, subtable: &[u8]) -> Vec<u8> {
        let mut out = Bytes::default();
        out.u16(format)
            .u16(kind)
            .u32(offset.unwrap_or(8))
            .bytes(subtable);
        out.0
    }

    #[test]
    fn substitutions_fail_where_harfbuzz_rejects_them() {
        let fails = |lookups: Vec<Lookup>| !passes(GSUB, lookups);
        assert!(passes(GSUB, vec![lookup(1, vec![single()])]));
        // A subtable's coverage past the table, in a lookup no feature
        // names, fails the whole table, so the face shapes without the
        // lookup a feature names; a null coverage is empty.
        let past = words(&[1, 0xFFF0, 3]);
        assert!(fails(vec![
            lookup(1, vec![single()]),
            lookup(1, vec![past.clone()])
        ]));
        let shaped = |lookups: &[Lookup]| {
            let gsub = layout_table(&[(b"ccmp", &[0])], &[], lookups);
            glyphs(&shape(&face(&[(b"GSUB", gsub)]), "ab", &[]))
        };
        assert_eq!(shaped(&[lookup(1, vec![single()])]), [1, 5]);
        assert_eq!(
            shaped(&[lookup(1, vec![single()]), lookup(1, vec![past])]),
            [1, 2]
        );
        assert!(passes(GSUB, vec![lookup(1, vec![words(&[1, 0, 3])])]));
        // An unknown lookup type or format is not read.
        assert!(passes(GSUB, vec![lookup(9, vec![words(&[1, 0xFFF0])])]));
        assert!(passes(GSUB, vec![lookup(1, vec![words(&[5, 0xFFF0])])]));
        // A ligature whose components reach past the table.
        assert!(fails(vec![lookup(
            4,
            vec![words(&[1, 0, 1, 8, 1, 4, 7, 9])]
        )]));
        assert!(passes(
            GSUB,
            vec![lookup(4, vec![words(&[1, 0, 1, 8, 1, 4, 7, 1])])]
        ));
        // A context rule of coverages needs one; a chained one, one of
        // input.
        assert!(fails(vec![lookup(5, vec![words(&[3, 0, 0])])]));
        assert!(passes(GSUB, vec![lookup(5, vec![words(&[3, 1, 0, 0])])]));
        assert!(fails(vec![lookup(6, vec![words(&[3, 0, 0, 0, 0])])]));
        assert!(passes(
            GSUB,
            vec![lookup(6, vec![words(&[3, 0, 1, 0, 0, 0])])]
        ));
        // A mark filtering set past the table.
        let mut filtered = lookup(1, vec![]);
        filtered.flag = flag::USE_MARK_FILTERING_SET;
        assert!(fails(vec![filtered]));
        // Extensions: of one known type each, and none of the extension
        // type; a null offset to an unknown type, or an extension of
        // another format, is not read further.
        let to_single = extension(1, 1, None, &single());
        assert!(passes(
            GSUB,
            vec![lookup(7, vec![to_single.clone(), to_single.clone()])]
        ));
        assert!(fails(vec![lookup(
            7,
            vec![extension(1, 7, None, &to_single)]
        )]));
        assert!(fails(vec![lookup(7, vec![extension(1, 1, Some(0), &[])])]));
        assert!(passes(
            GSUB,
            vec![lookup(7, vec![extension(1, 9, Some(0), &[])])]
        ));
        assert!(passes(
            GSUB,
            vec![lookup(7, vec![extension(2, 1, Some(0xFFFF), &[])])]
        ));
        let to_ligature = extension(1, 4, None, &words(&[1, 0, 0]));
        assert!(fails(vec![lookup(7, vec![to_single.clone(), to_ligature])]));
        // An extension of another format has type 0.
        let unknown = extension(2, 1, None, &single());
        assert!(fails(vec![lookup(7, vec![unknown, to_single])]));
        // A minor version past 1.
        let mut gsub = layout_table(&[], &[], &[lookup(1, vec![single()])]);
        assert!(check(&gsub, GSUB));
        gsub[3] = 2;
        assert!(!check(&gsub, GSUB));
    }

    #[test]
    fn positionings_fail_where_harfbuzz_rejects_them() {
        let fails = |lookups: Vec<Lookup>| !passes(GPOS, lookups);
        // Pair records past the table; a value record's device is left to
        // shaping.
        assert!(fails(vec![lookup(
            2,
            vec![words(&[2, 0, 4, 0, 0, 0, 200, 200])]
        )]));
        assert!(passes(
            GPOS,
            vec![lookup(1, vec![words(&[1, 0, 0x14, 10, 0xFFF0])])]
        ));
        // A mark array's anchors and their devices must fit; a base
        // array's anchors and cursive anchors are left to shaping.
        // A mark-to-base subtable whose mark array's one anchor ends the
        // table, after its base array of one anchor offset if any.
        let mark_base = |mark_anchor: &[u8], base_anchor: Option<u16>| {
            let mut out = Bytes::default();
            let marks = if base_anchor.is_some() { 16 } else { 12 };
            out.u16(1).u16(0).u16(0).u16(1).u16(marks);
            out.u16(if base_anchor.is_some() { 12 } else { 0 });
            if let Some(offset) = base_anchor {
                out.u16(1).u16(offset);
            }
            out.u16(1).u16(0).u16(6).bytes(mark_anchor);
            lookup(4, vec![out.0])
        };
        assert!(passes(GPOS, vec![mark_base(&anchor(0, 0), Some(0))]));
        assert!(passes(GPOS, vec![mark_base(&anchor(0, 0), Some(0xFFF0))]));
        assert!(fails(vec![mark_base(&words(&[3, 0, 0, 0xFFF0, 0]), None)]));
        assert!(fails(vec![mark_base(&words(&[1, 0]), None)]));
        let device = words(&[3, 0, 0, 10, 0, 10, 17, 1, 0]);
        assert!(passes(GPOS, vec![mark_base(&device, None)]));
        assert!(fails(vec![mark_base(&device[..device.len() - 2], None)]));
        assert!(passes(
            GPOS,
            vec![lookup(3, vec![words(&[1, 0, 1, 0xFFF0, 0])])]
        ));
        // A chained context rule of coverages without input.
        assert!(fails(vec![lookup(8, vec![words(&[3, 0, 0, 0, 0])])]));
    }

    /// A `GSUB` of one feature, `tag`, its parameters `params`.
    fn with_params(tag: &[u8; 4], params: &[u8]) -> Vec<u8> {
        let mut out = Bytes::default();
        out.u16(1).u16(0).u16(0).u16(10).u16(0);
        out.u16(1).tag(tag).u16(8);
        out.u16(4).u16(0).bytes(params);
        out.0
    }

    #[test]
    fn feature_parameters_fail_as_harfbuzz_reads_them() {
        let passes = |tag: &[u8; 4], params: &[u16]| check(&with_params(tag, &words(params)), GSUB);
        // `size`: a design size, and a range around it with a name or
        // nothing else.
        assert!(passes(b"size", &[100, 0, 0, 0, 0]));
        assert!(passes(b"size", &[100, 1, 256, 50, 150]));
        assert!(!passes(b"size", &[0, 0, 0, 0, 0]));
        assert!(!passes(b"size", &[100, 1, 255, 50, 150]));
        assert!(!passes(b"size", &[100, 1, 256, 150, 200]));
        assert!(!passes(b"size", &[100, 0, 0, 50, 150]));
        assert!(!passes(b"size", &[100, 0, 0, 0]));
        // Stylistic sets and character variants.
        assert!(passes(b"ss01", &[0, 256]));
        assert!(!passes(b"ssxx", &[0]));
        assert!(passes(b"cv01", &[0, 256, 0, 0, 0, 0, 1, 0, 0x4100]));
        assert!(!passes(b"cv99", &[0, 256, 0, 0, 0, 0, 2, 0, 0x4100]));
        // Any other feature's are not read.
        assert!(passes(b"liga", &[]));
    }

    #[test]
    fn feature_variations_fail_as_harfbuzz_reads_them() {
        // A GSUB 1.1 of no lists, its FeatureVariations at 14 of one
        // record, its substitutions next and its condition set of one
        // condition last.
        let table = |major: u16, condition: &[u16], substitutions: &[u16]| {
            let mut out = Bytes::default();
            out.u16(1).u16(1).u16(0).u16(0).u16(0).u32(14);
            let set = 16 + 2 * substitutions.len() as u32;
            out.u16(major).u16(0).u32(1).u32(set).u32(16);
            out.bytes(&words(substitutions));
            out.u16(1).u32(6).bytes(&words(condition));
            check(&out.0, GSUB)
        };
        assert!(table(1, &[1, 0, 0, 0x4000], &[1, 0, 0]));
        assert!(!table(2, &[1, 0, 0, 0x4000], &[1, 0, 0]));
        assert!(!table(1, &[1, 0], &[1, 0, 0]));
        assert!(table(1, &[9], &[1, 0, 0]));
        assert!(!table(1, &[1, 0, 0, 0x4000], &[2, 0, 0]));
        assert!(!table(1, &[1, 0, 0, 0x4000], &[1, 0, 1, 0, 0, 0xFFFF]));
    }
}
