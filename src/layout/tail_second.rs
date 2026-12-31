//! Per-face second-glyph bitset for skipping `Units::sum` and `Units::learn` on unseen
//! `Tail::Cluster` pairs in non-joining, non-RTL, non-vertical scripts.
//!
//! Scans `GPOS`, `GSUB`, `GDEF` (when referenced by `lookupFlag`), and legacy `kern` format-0
//! subtables under a step budget proportional to table size (matching `Layout::room`). Any
//! unsupported table (`morx`, `kerx`, `GPOS` type 3 cursive, `GSUB` type 8 reverse chaining,
//! `IGNORE_BASE_GLYPHS`, non-zero class-0 context/PairPos, `PairPos` Format 2 with
//! `valueFormat2 != 0`), malformed/null required offset, non-converging closure, or exhausted
//! step budget conservatively returns `None` so callers fall back to `Units::sum`.

use crate::face::Face;
use crate::tables::layout::{Gdef, Table, flag, glyph_class, offset16};
use crate::tables::{Tag, u16_at, u32_at};

/// Upper bound on total step-budget ticks charged while scanning one face's layout tables.
const MAX_TAIL_BUDGET: usize = 1 << 20;
/// Maximum number of GSUB type 1/2/3/4 output-closure passes before conservatively bailing.
const MAX_CLOSURE_PASSES: usize = 4;

/// Dynamic glyph bitset growing on demand up to 65.536 glyphs (8 KiB max), guarded by a step
/// budget proportional to the face's layout table bytes.
pub(super) struct GlyphBits {
    words: Vec<u64>,
    ops: usize,
    budget: usize,
}

impl GlyphBits {
    /// Creates an empty bitset allowing at most `budget` work ticks. O(1).
    fn new(budget: usize) -> GlyphBits {
        GlyphBits {
            words: Vec::new(),
            ops: 0,
            budget,
        }
    }

    /// Charges `n` ticks against the step budget, returning `false` when exhausted. O(1).
    #[inline(always)]
    fn tick(&mut self, n: usize) -> bool {
        self.ops = self.ops.saturating_add(n);
        self.ops <= self.budget
    }

    /// Sets the bit for `glyph`. O(1) amortised.
    #[inline(always)]
    fn mark(&mut self, glyph: u16) -> bool {
        if !self.tick(1) {
            return false;
        }
        let word = (glyph as usize) >> 6;
        if word >= self.words.len() {
            self.words.resize(word + 1, 0);
        }
        self.words[word] |= 1u64 << (glyph & 63);
        true
    }

    /// Sets every bit in the inclusive range `first..=last`. O((last - first) / 64 + 1).
    #[inline(always)]
    fn mark_range(&mut self, first: u16, last: u16) -> bool {
        if first > last {
            return true;
        }
        let start_word = (first as usize) >> 6;
        let end_word = (last as usize) >> 6;
        if !self.tick(end_word - start_word + 1) {
            return false;
        }
        if end_word >= self.words.len() {
            self.words.resize(end_word + 1, 0);
        }
        let mut cur = first as usize;
        let end = last as usize;
        while cur <= end {
            let w = cur >> 6;
            let lo = cur & 63;
            let hi = (end - (w << 6)).min(63);
            let mask = if lo == 0 && hi == 63 {
                u64::MAX
            } else {
                ((1u64 << (hi - lo + 1)) - 1) << lo
            };
            self.words[w] |= mask;
            cur = (w + 1) << 6;
        }
        true
    }

    /// Whether `glyph`'s bit is set. O(1).
    #[inline(always)]
    fn has(&self, glyph: u16) -> bool {
        self.words
            .get((glyph as usize) >> 6)
            .is_some_and(|&w| (w >> (glyph & 63)) & 1 != 0)
    }

    /// Trims trailing zero words and returns a compact boxed slice. O(words).
    fn into_boxed(mut self) -> Box<[u64]> {
        while self.words.last() == Some(&0) {
            self.words.pop();
        }
        self.words.into_boxed_slice()
    }
}

/// Returns `data` starting at the non-zero 16-bit offset stored at `base + at`. O(1).
#[inline(always)]
fn req_off16(base: &[u8], at: usize) -> Option<&[u8]> {
    let off = usize::from(u16_at(base, at).ok()?);
    if off == 0 {
        return None;
    }
    base.get(off..)
}

/// Calls `f(glyph, coverage_index)` for each covered glyph in an OpenType Coverage table at
/// `data`, computing `coverage_index` from `startCoverageIndex + (glyph - first)` for format 2.
/// Returns `false` if malformed, overflowing, budget exhausted, or `f` returns `false`.
/// O(covered glyphs).
fn for_each_coverage(
    data: &[u8],
    bits: &mut GlyphBits,
    mut f: impl FnMut(&mut GlyphBits, u16, u16) -> bool,
) -> bool {
    let (Ok(fmt), Ok(count)) = (u16_at(data, 0), u16_at(data, 2)) else {
        return false;
    };
    match fmt {
        1 => {
            for i in 0..usize::from(count) {
                if !bits.tick(1) {
                    return false;
                }
                let Ok(g) = u16_at(data, 4 + i * 2) else {
                    return false;
                };
                if !f(bits, g, i as u16) {
                    return false;
                }
            }
            true
        }
        2 => {
            for i in 0..usize::from(count) {
                if !bits.tick(1) {
                    return false;
                }
                let at = 4 + i * 6;
                let (Ok(first), Ok(last), Ok(start_idx)) =
                    (u16_at(data, at), u16_at(data, at + 2), u16_at(data, at + 4))
                else {
                    return false;
                };
                if first > last {
                    return false;
                }
                let mut g = first;
                loop {
                    if !bits.tick(1) {
                        return false;
                    }
                    let Some(cov_idx) = start_idx.checked_add(g - first) else {
                        return false;
                    };
                    if !f(bits, g, cov_idx) {
                        return false;
                    }
                    if g == last {
                        break;
                    }
                    g += 1;
                }
            }
            true
        }
        _ => false,
    }
}

/// Marks every covered glyph of an OpenType Coverage table at `data`. O(entries or ranges).
fn mark_coverage(data: &[u8], bits: &mut GlyphBits) -> bool {
    let (Ok(fmt), Ok(count)) = (u16_at(data, 0), u16_at(data, 2)) else {
        return false;
    };
    match fmt {
        1 => {
            for i in 0..usize::from(count) {
                let Ok(g) = u16_at(data, 4 + i * 2) else {
                    return false;
                };
                if !bits.mark(g) {
                    return false;
                }
            }
            true
        }
        2 => {
            for i in 0..usize::from(count) {
                let at = 4 + i * 6;
                let (Ok(first), Ok(last)) = (u16_at(data, at), u16_at(data, at + 2)) else {
                    return false;
                };
                if first > last || !bits.mark_range(first, last) {
                    return false;
                }
            }
            true
        }
        _ => false,
    }
}

/// Marks every glyph mapped to a class where `pred(class)` holds. Returns `false` if malformed or
/// budget exhausted. O(entries or ranges).
fn mark_class_def(data: &[u8], bits: &mut GlyphBits, mut pred: impl FnMut(u16) -> bool) -> bool {
    let Ok(fmt) = u16_at(data, 0) else {
        return false;
    };
    match fmt {
        1 => {
            let (Ok(start), Ok(count)) = (u16_at(data, 2), u16_at(data, 4)) else {
                return false;
            };
            for i in 0..usize::from(count) {
                if !bits.tick(1) {
                    return false;
                }
                let Ok(cls) = u16_at(data, 6 + i * 2) else {
                    return false;
                };
                if pred(cls) {
                    let Some(g) = start.checked_add(i as u16) else {
                        return false;
                    };
                    if !bits.mark(g) {
                        return false;
                    }
                }
            }
            true
        }
        2 => {
            let Ok(count) = u16_at(data, 2) else {
                return false;
            };
            for i in 0..usize::from(count) {
                if !bits.tick(1) {
                    return false;
                }
                let at = 4 + i * 6;
                let (Ok(first), Ok(last), Ok(cls)) =
                    (u16_at(data, at), u16_at(data, at + 2), u16_at(data, at + 4))
                else {
                    return false;
                };
                if first > last {
                    return false;
                }
                if pred(cls) && !bits.mark_range(first, last) {
                    return false;
                }
            }
            true
        }
        _ => false,
    }
}

/// Lazily marks all glyphs of a `GDEF` glyph class (`LIGATURE` or `MARK`) at most once.
/// Returns `false` if `GDEF` is present but malformed or budget is exhausted. O(classDef entries).
fn mark_gdef_class(gdef: Option<&[u8]>, target: u16, bits: &mut GlyphBits) -> bool {
    let Some(data) = gdef else {
        return true;
    };
    if Gdef::parse(data).is_err() {
        return false;
    }
    let classes = match offset16(data, 4) {
        Ok(Some(cd)) => cd,
        Ok(None) => return true,
        Err(_) => return false,
    };
    mark_class_def(classes, bits, |c| c == target)
}

/// Tracks which `GDEF` classes have already been marked during a single table scan.
struct SkipClasses<'a> {
    gdef: Option<&'a [u8]>,
    ligatures_marked: bool,
    marks_marked: bool,
}

impl<'a> SkipClasses<'a> {
    fn new(gdef: Option<&'a [u8]>) -> SkipClasses<'a> {
        SkipClasses {
            gdef,
            ligatures_marked: false,
            marks_marked: false,
        }
    }

    /// Handles `lookupFlag` skipping bits for a multi-glyph lookup: bails on
    /// `IGNORE_BASE_GLYPHS`, marks `GDEF` ligatures on `IGNORE_LIGATURES`, and marks `GDEF`
    /// marks on `IGNORE_MARKS`, `USE_MARK_FILTERING_SET`, or a mark-attachment-type filter.
    /// O(1) after the first lookup needing each class, else O(GDEF classDef).
    fn check(&mut self, lookup_flag: u16, bits: &mut GlyphBits) -> bool {
        if lookup_flag & flag::IGNORE_BASE_GLYPHS != 0 {
            return false;
        }
        if lookup_flag & flag::IGNORE_LIGATURES != 0 && !self.ligatures_marked {
            self.ligatures_marked = true;
            if !mark_gdef_class(self.gdef, glyph_class::LIGATURE, bits) {
                return false;
            }
        }
        if (lookup_flag & (flag::IGNORE_MARKS | flag::USE_MARK_FILTERING_SET) != 0
            || lookup_flag >> 8 != 0)
            && !self.marks_marked
        {
            self.marks_marked = true;
            if !mark_gdef_class(self.gdef, glyph_class::MARK, bits) {
                return false;
            }
        }
        true
    }
}

/// Scans a `Context` / `ContextPos` subtable (OpenType types GSUB 5 / GPOS 7) and marks glyphs
/// appearing in `input[1..]`. Returns `false` if malformed, class 0 is referenced, or budget is
/// exhausted. O(rules + classDef).
fn mark_context_subtable(sub: &[u8], bits: &mut GlyphBits) -> bool {
    let Ok(fmt) = u16_at(sub, 0) else {
        return false;
    };
    match fmt {
        1 => {
            let Ok(rs_count) = u16_at(sub, 4) else {
                return false;
            };
            for i in 0..usize::from(rs_count) {
                if !bits.tick(1) {
                    return false;
                }
                let Ok(rs_off) = u16_at(sub, 6 + i * 2) else {
                    return false;
                };
                if rs_off == 0 {
                    continue;
                }
                let Some(rs) = sub.get(usize::from(rs_off)..) else {
                    return false;
                };
                let Ok(r_count) = u16_at(rs, 0) else {
                    return false;
                };
                for j in 0..usize::from(r_count) {
                    if !bits.tick(1) {
                        return false;
                    }
                    let Some(rule) = req_off16(rs, 2 + j * 2) else {
                        return false;
                    };
                    let Ok(g_count) = u16_at(rule, 0) else {
                        return false;
                    };
                    for k in 1..usize::from(g_count) {
                        let Ok(g) = u16_at(rule, 4 + (k - 1) * 2) else {
                            return false;
                        };
                        if !bits.mark(g) {
                            return false;
                        }
                    }
                }
            }
            true
        }
        2 => {
            let (Some(cd), Ok(cs_count)) = (req_off16(sub, 4), u16_at(sub, 6)) else {
                return false;
            };
            let mut classes = Vec::new();
            for i in 0..usize::from(cs_count) {
                if !bits.tick(1) {
                    return false;
                }
                let Ok(cs_off) = u16_at(sub, 8 + i * 2) else {
                    return false;
                };
                if cs_off == 0 {
                    continue;
                }
                let Some(cs) = sub.get(usize::from(cs_off)..) else {
                    return false;
                };
                let Ok(r_count) = u16_at(cs, 0) else {
                    return false;
                };
                for j in 0..usize::from(r_count) {
                    if !bits.tick(1) {
                        return false;
                    }
                    let Some(rule) = req_off16(cs, 2 + j * 2) else {
                        return false;
                    };
                    let Ok(g_count) = u16_at(rule, 0) else {
                        return false;
                    };
                    for k in 1..usize::from(g_count) {
                        if !bits.tick(1) {
                            return false;
                        }
                        let Ok(c) = u16_at(rule, 4 + (k - 1) * 2) else {
                            return false;
                        };
                        if c == 0 {
                            return false;
                        }
                        classes.push(c);
                    }
                }
            }
            if classes.is_empty() {
                true
            } else {
                classes.sort_unstable();
                classes.dedup();
                mark_class_def(cd, bits, |c| classes.binary_search(&c).is_ok())
            }
        }
        3 => {
            let Ok(g_count) = u16_at(sub, 2) else {
                return false;
            };
            for k in 1..usize::from(g_count) {
                if !bits.tick(1) {
                    return false;
                }
                let Some(cov) = req_off16(sub, 6 + k * 2) else {
                    return false;
                };
                if !mark_coverage(cov, bits) {
                    return false;
                }
            }
            true
        }
        _ => false,
    }
}

/// Scans a `ChainedContext` / `ChainedContextPos` subtable (OpenType types GSUB 6 / GPOS 8) and
/// marks glyphs appearing in `input[1..]` and `lookahead`. Returns `false` if malformed, class 0
/// is referenced, or budget is exhausted. O(rules + classDef).
fn mark_chained_context_subtable(sub: &[u8], bits: &mut GlyphBits) -> bool {
    let Ok(fmt) = u16_at(sub, 0) else {
        return false;
    };
    match fmt {
        1 => {
            let Ok(rs_count) = u16_at(sub, 4) else {
                return false;
            };
            for i in 0..usize::from(rs_count) {
                if !bits.tick(1) {
                    return false;
                }
                let Ok(rs_off) = u16_at(sub, 6 + i * 2) else {
                    return false;
                };
                if rs_off == 0 {
                    continue;
                }
                let Some(rs) = sub.get(usize::from(rs_off)..) else {
                    return false;
                };
                let Ok(r_count) = u16_at(rs, 0) else {
                    return false;
                };
                for j in 0..usize::from(r_count) {
                    if !bits.tick(1) {
                        return false;
                    }
                    let Some(rule) = req_off16(rs, 2 + j * 2) else {
                        return false;
                    };
                    let Ok(bt_count) = u16_at(rule, 0) else {
                        return false;
                    };
                    let mut pos = 2 + usize::from(bt_count) * 2;
                    let Ok(in_count) = u16_at(rule, pos) else {
                        return false;
                    };
                    pos += 2;
                    for k in 1..usize::from(in_count) {
                        let Ok(g) = u16_at(rule, pos + (k - 1) * 2) else {
                            return false;
                        };
                        if !bits.mark(g) {
                            return false;
                        }
                    }
                    pos += usize::from(in_count.saturating_sub(1)) * 2;
                    let Ok(la_count) = u16_at(rule, pos) else {
                        return false;
                    };
                    pos += 2;
                    for k in 0..usize::from(la_count) {
                        let Ok(g) = u16_at(rule, pos + k * 2) else {
                            return false;
                        };
                        if !bits.mark(g) {
                            return false;
                        }
                    }
                }
            }
            true
        }
        2 => {
            let Ok(cs_count) = u16_at(sub, 10) else {
                return false;
            };
            let mut in_classes = Vec::new();
            let mut la_classes = Vec::new();
            for i in 0..usize::from(cs_count) {
                if !bits.tick(1) {
                    return false;
                }
                let Ok(cs_off) = u16_at(sub, 12 + i * 2) else {
                    return false;
                };
                if cs_off == 0 {
                    continue;
                }
                let Some(cs) = sub.get(usize::from(cs_off)..) else {
                    return false;
                };
                let Ok(r_count) = u16_at(cs, 0) else {
                    return false;
                };
                for j in 0..usize::from(r_count) {
                    if !bits.tick(1) {
                        return false;
                    }
                    let Some(rule) = req_off16(cs, 2 + j * 2) else {
                        return false;
                    };
                    let Ok(bt_count) = u16_at(rule, 0) else {
                        return false;
                    };
                    let mut pos = 2 + usize::from(bt_count) * 2;
                    let Ok(in_count) = u16_at(rule, pos) else {
                        return false;
                    };
                    pos += 2;
                    for k in 1..usize::from(in_count) {
                        if !bits.tick(1) {
                            return false;
                        }
                        let Ok(c) = u16_at(rule, pos + (k - 1) * 2) else {
                            return false;
                        };
                        if c == 0 {
                            return false;
                        }
                        in_classes.push(c);
                    }
                    pos += usize::from(in_count.saturating_sub(1)) * 2;
                    let Ok(la_count) = u16_at(rule, pos) else {
                        return false;
                    };
                    pos += 2;
                    for k in 0..usize::from(la_count) {
                        if !bits.tick(1) {
                            return false;
                        }
                        let Ok(c) = u16_at(rule, pos + k * 2) else {
                            return false;
                        };
                        if c == 0 {
                            return false;
                        }
                        la_classes.push(c);
                    }
                }
            }
            if !in_classes.is_empty() {
                let Some(cd) = req_off16(sub, 6) else {
                    return false;
                };
                in_classes.sort_unstable();
                in_classes.dedup();
                if !mark_class_def(cd, bits, |c| in_classes.binary_search(&c).is_ok()) {
                    return false;
                }
            }
            if !la_classes.is_empty() {
                let Some(cd) = req_off16(sub, 8) else {
                    return false;
                };
                la_classes.sort_unstable();
                la_classes.dedup();
                if !mark_class_def(cd, bits, |c| la_classes.binary_search(&c).is_ok()) {
                    return false;
                }
            }
            true
        }
        3 => {
            let Ok(bt_count) = u16_at(sub, 2) else {
                return false;
            };
            let mut pos = 4 + usize::from(bt_count) * 2;
            let Ok(in_count) = u16_at(sub, pos) else {
                return false;
            };
            pos += 2;
            for k in 1..usize::from(in_count) {
                if !bits.tick(1) {
                    return false;
                }
                let Some(cov) = req_off16(sub, pos + k * 2) else {
                    return false;
                };
                if !mark_coverage(cov, bits) {
                    return false;
                }
            }
            pos += usize::from(in_count) * 2;
            let Ok(la_count) = u16_at(sub, pos) else {
                return false;
            };
            pos += 2;
            for k in 0..usize::from(la_count) {
                if !bits.tick(1) {
                    return false;
                }
                let Some(cov) = req_off16(sub, pos + k * 2) else {
                    return false;
                };
                if !mark_coverage(cov, bits) {
                    return false;
                }
            }
            true
        }
        _ => false,
    }
}

/// Calls `f(inner_type, subtable)` for every subtable in a `GSUB`/`GPOS` lookup, unwrapping one
/// level of extension subtable (`ext_type`). Returns `false` on null, malformed, or nested
/// extensions, or when `bits` exhausts its budget. O(subtables).
fn for_each_subtable<'a>(
    lookup: &'a [u8],
    ext_type: u16,
    bits: &mut GlyphBits,
    mut f: impl FnMut(&mut GlyphBits, u16, &'a [u8]) -> bool,
) -> bool {
    let (Ok(ltype), Ok(sub_count)) = (u16_at(lookup, 0), u16_at(lookup, 4)) else {
        return false;
    };
    for s in 0..usize::from(sub_count) {
        if !bits.tick(1) {
            return false;
        }
        let Some(sub) = req_off16(lookup, 6 + s * 2) else {
            return false;
        };
        if ltype == ext_type {
            let (Ok(fmt), Ok(inner_type), Ok(ext_off)) =
                (u16_at(sub, 0), u16_at(sub, 2), u32_at(sub, 4))
            else {
                return false;
            };
            if fmt != 1 || inner_type == ext_type || ext_off == 0 {
                return false;
            }
            let Some(inner) = sub.get(ext_off as usize..) else {
                return false;
            };
            if !f(bits, inner_type, inner) {
                return false;
            }
        } else if !f(bits, ltype, sub) {
            return false;
        }
    }
    true
}

/// Scans `GPOS` for second/mark/lookahead glyphs and applies `lookupFlag` / `GDEF` skipping.
/// Returns `false` on unsupported lookup types, malformed tables, or budget exhaustion.
/// O(GPOS subtable entries).
fn scan_gpos(gpos: &[u8], skips: &mut SkipClasses<'_>, bits: &mut GlyphBits) -> bool {
    if Table::parse(gpos).is_err() {
        return false;
    }
    let Some(ll) = req_off16(gpos, 8) else {
        return false;
    };
    let Ok(l_count) = u16_at(ll, 0) else {
        return false;
    };
    for i in 0..usize::from(l_count) {
        if !bits.tick(1) {
            return false;
        }
        let Some(lookup) = req_off16(ll, 2 + i * 2) else {
            return false;
        };
        let Ok(lookup_flag) = u16_at(lookup, 2) else {
            return false;
        };
        let mut checked_flag = false;
        let ok = for_each_subtable(lookup, 9, bits, |bits, ltype, sub| {
            if ltype != 1 && !checked_flag {
                checked_flag = true;
                if !skips.check(lookup_flag, bits) {
                    return false;
                }
            }
            match ltype {
                1 => true,
                2 => {
                    let Ok(fmt) = u16_at(sub, 0) else {
                        return false;
                    };
                    match fmt {
                        1 => {
                            let (Ok(vf1), Ok(vf2), Ok(ps_count)) =
                                (u16_at(sub, 4), u16_at(sub, 6), u16_at(sub, 8))
                            else {
                                return false;
                            };
                            let has_vf2 = vf2 & 0xFF != 0;
                            let val_size = ((vf1 & 0xFF).count_ones() + (vf2 & 0xFF).count_ones())
                                as usize
                                * 2;
                            let rec_size = 2 + val_size;
                            for p in 0..usize::from(ps_count) {
                                if !bits.tick(1) {
                                    return false;
                                }
                                let Some(ps) = req_off16(sub, 10 + p * 2) else {
                                    return false;
                                };
                                let Ok(pair_count) = u16_at(ps, 0) else {
                                    return false;
                                };
                                let end = match usize::from(pair_count)
                                    .checked_mul(rec_size)
                                    .and_then(|n| n.checked_add(2))
                                {
                                    Some(n) if n <= ps.len() => n,
                                    _ => return false,
                                };
                                let _ = end;
                                for r in 0..usize::from(pair_count) {
                                    if !bits.tick(1) {
                                        return false;
                                    }
                                    let rec_at = 2 + r * rec_size;
                                    let Ok(sec) = u16_at(ps, rec_at) else {
                                        return false;
                                    };
                                    let val_slice = &ps[rec_at + 2..rec_at + rec_size];
                                    // `valueFormat2 != 0` sets `both = true` in `position::pair`,
                                    // which still consumes `second` even when all deltas are zero.
                                    if (has_vf2 || val_slice.iter().any(|&b| b != 0))
                                        && !bits.mark(sec)
                                    {
                                        return false;
                                    }
                                }
                            }
                            true
                        }
                        2 => {
                            let (Ok(vf1), Ok(vf2), Ok(n1), Ok(n2)) = (
                                u16_at(sub, 4),
                                u16_at(sub, 6),
                                u16_at(sub, 12),
                                u16_at(sub, 14),
                            ) else {
                                return false;
                            };
                            let (n1, n2) = (usize::from(n1), usize::from(n2));
                            // `valueFormat2 != 0` consumes `second` for every pair, including class 0.
                            if vf2 & 0xFF != 0 && n1 > 0 && n2 > 0 {
                                return false;
                            }
                            let val_size = ((vf1 & 0xFF).count_ones() + (vf2 & 0xFF).count_ones())
                                as usize
                                * 2;
                            let matrix_len = match n1
                                .checked_mul(n2)
                                .and_then(|n| n.checked_mul(val_size))
                                .and_then(|n| n.checked_add(16))
                            {
                                Some(n) if n <= sub.len() => n,
                                _ => return false,
                            };
                            let matrix = &sub[16..matrix_len];
                            if n2 == 0 || val_size == 0 {
                                return true;
                            }
                            let mut nz_cols = vec![false; n2];
                            let row_stride = n2 * val_size;
                            for r in 0..n1 {
                                if !bits.tick(n2) {
                                    return false;
                                }
                                let row = &matrix[r * row_stride..(r + 1) * row_stride];
                                // Class 0 covers all unmapped glyphs; bail if it can be non-zero.
                                if row[..val_size].iter().any(|&b| b != 0) {
                                    return false;
                                }
                                for c in 1..n2 {
                                    if !nz_cols[c]
                                        && row[c * val_size..(c + 1) * val_size]
                                            .iter()
                                            .any(|&b| b != 0)
                                    {
                                        nz_cols[c] = true;
                                    }
                                }
                            }
                            let Some(cd2) = req_off16(sub, 10) else {
                                return false;
                            };
                            mark_class_def(cd2, bits, |c| {
                                let ci = usize::from(c);
                                ci > 0 && ci < n2 && nz_cols[ci]
                            })
                        }
                        _ => false,
                    }
                }
                3 => false,
                4..=6 => {
                    if u16_at(sub, 0) != Ok(1) {
                        return false;
                    }
                    let Some(m_cov) = req_off16(sub, 2) else {
                        return false;
                    };
                    mark_coverage(m_cov, bits)
                }
                7 => mark_context_subtable(sub, bits),
                8 => mark_chained_context_subtable(sub, bits),
                _ => false,
            }
        });
        if !ok {
            return false;
        }
    }
    true
}

/// Scans `GSUB` for ligature components and contextual input[1..]/lookahead glyphs, applies
/// `lookupFlag` / `GDEF` skipping, and runs bounded output closure across types 1–4.
/// Returns `false` if unsupported, malformed, non-converging, or budget exhausted.
/// O(GSUB subtable entries × closure passes).
fn scan_gsub(gsub: &[u8], skips: &mut SkipClasses<'_>, bits: &mut GlyphBits) -> bool {
    if Table::parse(gsub).is_err() {
        return false;
    }
    let Some(ll) = req_off16(gsub, 8) else {
        return false;
    };
    let Ok(l_count) = u16_at(ll, 0) else {
        return false;
    };
    let mut has_ctx = false;
    let mut has_simple = false;
    let mut has_lig = false;
    for i in 0..usize::from(l_count) {
        if !bits.tick(1) {
            return false;
        }
        let Some(lookup) = req_off16(ll, 2 + i * 2) else {
            return false;
        };
        let Ok(lookup_flag) = u16_at(lookup, 2) else {
            return false;
        };
        let mut checked_flag = false;
        let ok = for_each_subtable(lookup, 7, bits, |bits, ltype, sub| {
            if matches!(ltype, 4..=6) && !checked_flag {
                checked_flag = true;
                if !skips.check(lookup_flag, bits) {
                    return false;
                }
            }
            match ltype {
                1..=3 => {
                    has_simple = true;
                    true
                }
                4 => {
                    has_ctx = true;
                    has_lig = true;
                    let Ok(ls_count) = u16_at(sub, 4) else {
                        return false;
                    };
                    for p in 0..usize::from(ls_count) {
                        if !bits.tick(1) {
                            return false;
                        }
                        let Some(ls) = req_off16(sub, 6 + p * 2) else {
                            return false;
                        };
                        let Ok(lig_count) = u16_at(ls, 0) else {
                            return false;
                        };
                        for q in 0..usize::from(lig_count) {
                            if !bits.tick(1) {
                                return false;
                            }
                            let Some(lig) = req_off16(ls, 2 + q * 2) else {
                                return false;
                            };
                            let Ok(comp_count) = u16_at(lig, 2) else {
                                return false;
                            };
                            for c in 1..usize::from(comp_count) {
                                let Ok(g) = u16_at(lig, 4 + (c - 1) * 2) else {
                                    return false;
                                };
                                if !bits.mark(g) {
                                    return false;
                                }
                            }
                        }
                    }
                    true
                }
                5 => {
                    has_ctx = true;
                    mark_context_subtable(sub, bits)
                }
                6 => {
                    has_ctx = true;
                    mark_chained_context_subtable(sub, bits)
                }
                // ReverseChainingContextSingleSubst looks ahead at the next glyph.
                8 => false,
                _ => false,
            }
        });
        if !ok {
            return false;
        }
    }
    if !((has_ctx || skips.ligatures_marked || skips.marks_marked) && (has_simple || has_lig)) {
        return true;
    }
    // Close over GSUB type 1/2/3/4 outputs whose inputs are already marked.
    // Bails if the closure has not converged after MAX_CLOSURE_PASSES.
    for _pass in 0..MAX_CLOSURE_PASSES {
        let mut changed = false;
        for i in 0..usize::from(l_count) {
            if !bits.tick(1) {
                return false;
            }
            let Some(lookup) = req_off16(ll, 2 + i * 2) else {
                return false;
            };
            let ok = for_each_subtable(lookup, 7, bits, |bits, ltype, sub| match ltype {
                1 => {
                    let (Ok(fmt), Some(cov)) = (u16_at(sub, 0), req_off16(sub, 2)) else {
                        return false;
                    };
                    match fmt {
                        1 => {
                            let Ok(delta) = u16_at(sub, 4) else {
                                return false;
                            };
                            for_each_coverage(cov, bits, |bits, g, _| {
                                if bits.has(g) {
                                    let out = g.wrapping_add(delta);
                                    if !bits.has(out) {
                                        changed = true;
                                        return bits.mark(out);
                                    }
                                }
                                true
                            })
                        }
                        2 => {
                            let Ok(count) = u16_at(sub, 4) else {
                                return false;
                            };
                            for_each_coverage(cov, bits, |bits, g, cov_idx| {
                                if cov_idx >= count {
                                    return false;
                                }
                                if bits.has(g) {
                                    let Ok(out) = u16_at(sub, 6 + usize::from(cov_idx) * 2) else {
                                        return false;
                                    };
                                    if !bits.has(out) {
                                        changed = true;
                                        return bits.mark(out);
                                    }
                                }
                                true
                            })
                        }
                        _ => false,
                    }
                }
                2 => {
                    let (Some(cov), Ok(seq_count)) = (req_off16(sub, 2), u16_at(sub, 4)) else {
                        return false;
                    };
                    for_each_coverage(cov, bits, |bits, g, cov_idx| {
                        if cov_idx >= seq_count {
                            return false;
                        }
                        if bits.has(g) {
                            let Some(seq) = req_off16(sub, 6 + usize::from(cov_idx) * 2) else {
                                return false;
                            };
                            let Ok(sc) = u16_at(seq, 0) else {
                                return false;
                            };
                            for k in 0..usize::from(sc) {
                                if !bits.tick(1) {
                                    return false;
                                }
                                let Ok(out) = u16_at(seq, 2 + k * 2) else {
                                    return false;
                                };
                                if !bits.has(out) {
                                    changed = true;
                                    if !bits.mark(out) {
                                        return false;
                                    }
                                }
                            }
                        }
                        true
                    })
                }
                3 => {
                    let (Some(cov), Ok(set_count)) = (req_off16(sub, 2), u16_at(sub, 4)) else {
                        return false;
                    };
                    for_each_coverage(cov, bits, |bits, g, cov_idx| {
                        if cov_idx >= set_count {
                            return false;
                        }
                        if bits.has(g) {
                            let Some(set) = req_off16(sub, 6 + usize::from(cov_idx) * 2) else {
                                return false;
                            };
                            let Ok(ac) = u16_at(set, 0) else {
                                return false;
                            };
                            for k in 0..usize::from(ac) {
                                if !bits.tick(1) {
                                    return false;
                                }
                                let Ok(out) = u16_at(set, 2 + k * 2) else {
                                    return false;
                                };
                                if !bits.has(out) {
                                    changed = true;
                                    if !bits.mark(out) {
                                        return false;
                                    }
                                }
                            }
                        }
                        true
                    })
                }
                4 => {
                    let (Some(cov), Ok(ls_count)) = (req_off16(sub, 2), u16_at(sub, 4)) else {
                        return false;
                    };
                    for_each_coverage(cov, bits, |bits, first, cov_idx| {
                        if cov_idx >= ls_count {
                            return false;
                        }
                        let Some(ls) = req_off16(sub, 6 + usize::from(cov_idx) * 2) else {
                            return false;
                        };
                        let Ok(lig_count) = u16_at(ls, 0) else {
                            return false;
                        };
                        for q in 0..usize::from(lig_count) {
                            if !bits.tick(1) {
                                return false;
                            }
                            let Some(lig) = req_off16(ls, 2 + q * 2) else {
                                return false;
                            };
                            let (Ok(lig_glyph), Ok(comp_count)) = (u16_at(lig, 0), u16_at(lig, 2))
                            else {
                                return false;
                            };
                            let mut any_marked = bits.has(first);
                            if !any_marked {
                                for c in 1..usize::from(comp_count) {
                                    if !bits.tick(1) {
                                        return false;
                                    }
                                    let Ok(comp) = u16_at(lig, 4 + (c - 1) * 2) else {
                                        return false;
                                    };
                                    if bits.has(comp) {
                                        any_marked = true;
                                        break;
                                    }
                                }
                            }
                            if any_marked && !bits.has(lig_glyph) {
                                changed = true;
                                if !bits.mark(lig_glyph) {
                                    return false;
                                }
                            }
                        }
                        true
                    })
                }
                _ => true,
            });
            if !ok {
                return false;
            }
        }
        if !changed {
            return true;
        }
    }
    // Closure did not converge within MAX_CLOSURE_PASSES: conservatively bail.
    false
}

/// Scans a legacy version-0 `kern` table's format-0 subtables, marking `right` glyphs (and `left`
/// glyphs too only when needed; callers gate `tail_second` off for RTL scripts). Returns `false`
/// on non-v0 / non-format-0 / malformed tables or budget exhaustion. O(kern pairs).
fn scan_kern(kern: &[u8], bits: &mut GlyphBits) -> bool {
    let (Ok(ver), Ok(n_tables)) = (u16_at(kern, 0), u16_at(kern, 2)) else {
        return false;
    };
    if ver != 0 {
        return false;
    }
    let mut at = 4usize;
    for _ in 0..usize::from(n_tables) {
        if !bits.tick(1) {
            return false;
        }
        let (Ok(len), Ok(cov)) = (u16_at(kern, at + 2), u16_at(kern, at + 4)) else {
            return false;
        };
        let len = usize::from(len);
        let Some(end) = at.checked_add(len) else {
            return false;
        };
        if len < 6 || end > kern.len() {
            return false;
        }
        if cov >> 8 != 0 {
            return false;
        }
        let body = &kern[at + 6..end];
        let Ok(n_pairs) = u16_at(body, 0) else {
            return false;
        };
        for p in 0..usize::from(n_pairs) {
            if !bits.tick(1) {
                return false;
            }
            let p_at = 8 + p * 6;
            let (Ok(right), Ok(val)) = (u16_at(body, p_at + 2), u16_at(body, p_at + 4)) else {
                return false;
            };
            if val != 0 && !bits.mark(right) {
                return false;
            }
        }
        at = end;
    }
    true
}

/// Builds the sound per-face bitset of glyphs that may be inspected as a second or lookahead glyph
/// by any `GPOS`, `GSUB`, or `kern` lookup. Returns `None` if the face uses tables we decline to
/// analyse (`morx`, `kerx`, `GPOS` type 3 cursive, `GSUB` type 8 reverse chaining,
/// `IGNORE_BASE_GLYPHS`, non-zero class-0 context/PairPos, `PairPos` Format 2 with
/// `valueFormat2 != 0`), encounters malformed/null required offsets, fails to converge within
/// [`MAX_CLOSURE_PASSES`], or exhausts its proportional step budget.
/// O(min(lookup entries × closure passes, 4 × table_bytes + 4096)).
pub(super) fn build_tail_second(face: &Face) -> Option<Box<[u64]>> {
    let font = face.font();
    if font.table(Tag::new(b"morx")).is_some() || font.table(Tag::new(b"kerx")).is_some() {
        return None;
    }
    let gpos = font.table(Tag::new(b"GPOS"));
    let gsub = font.table(Tag::new(b"GSUB"));
    let gdef = font.table(Tag::new(b"GDEF"));
    let kern = font.table(Tag::new(b"kern"));
    let total_bytes = [gpos, gsub, gdef, kern]
        .into_iter()
        .flatten()
        .map(<[u8]>::len)
        .sum::<usize>();
    let budget = total_bytes
        .saturating_mul(4)
        .saturating_add(4096)
        .min(MAX_TAIL_BUDGET);
    let mut bits = GlyphBits::new(budget);
    let mut skips = SkipClasses::new(gdef);
    if let Some(gpos) = gpos
        && !scan_gpos(gpos, &mut skips, &mut bits)
    {
        return None;
    }
    if let Some(gsub) = gsub
        && !scan_gsub(gsub, &mut skips, &mut bits)
    {
        return None;
    }
    if let Some(kern) = kern
        && !scan_kern(kern, &mut bits)
    {
        return None;
    }
    Some(bits.into_boxed())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::face::Face;
    use std::borrow::Cow;

    #[derive(Default)]
    struct Bytes(Vec<u8>);

    impl Bytes {
        fn u16(&mut self, v: u16) -> &mut Self {
            self.0.extend_from_slice(&v.to_be_bytes());
            self
        }
        fn u32(&mut self, v: u32) -> &mut Self {
            self.0.extend_from_slice(&v.to_be_bytes());
            self
        }
        fn i16(&mut self, v: i16) -> &mut Self {
            self.0.extend_from_slice(&v.to_be_bytes());
            self
        }
        fn bytes(&mut self, b: &[u8]) -> &mut Self {
            self.0.extend_from_slice(b);
            self
        }
    }

    /// Packs raw OpenType tables into a minimal valid SFNT face for unit testing.
    fn make_face(extra: &[(&[u8; 4], Vec<u8>)]) -> Face {
        let mut head = Bytes::default();
        head.u32(0x0001_0000).u32(0).u32(0).u32(0x5F0F_3CF5);
        head.u16(0).u16(1000).u32(0).u32(0).u32(0).u32(0);
        head.i16(0).i16(0).i16(1000).i16(1000);
        head.u16(0).u16(8).i16(2).i16(0).i16(0);

        let mut maxp = Bytes::default();
        maxp.u32(0x0000_5000).u16(100);

        let mut hhea = Bytes::default();
        hhea.u32(0x0001_0000).i16(800).i16(-200).i16(0).u16(1000);
        for _ in 0..11 {
            hhea.i16(0);
        }
        hhea.u16(1);

        let mut hmtx = Bytes::default();
        hmtx.u16(500).i16(0);
        for _ in 1..100 {
            hmtx.i16(0);
        }

        let mut cmap = Bytes::default();
        cmap.u16(0).u16(1).u16(0).u16(3).u32(12);
        cmap.u16(4).u16(24).u16(0).u16(2).u16(2).u16(1).u16(0);
        cmap.u16(0xFFFF).u16(0).u16(0xFFFF).i16(0).u16(0);

        let mut tables: Vec<([u8; 4], Vec<u8>)> = vec![
            (*b"cmap", cmap.0),
            (*b"head", head.0),
            (*b"hhea", hhea.0),
            (*b"hmtx", hmtx.0),
            (*b"maxp", maxp.0),
        ];
        for (tag, data) in extra {
            tables.push((**tag, data.clone()));
        }
        tables.sort_by_key(|(tag, _)| *tag);

        let n = tables.len() as u16;
        let mut out = Bytes::default();
        out.u32(0x0001_0000).u16(n).u16(0).u16(0).u16(0);
        let mut offset = 12 + usize::from(n) * 16;
        for (tag, data) in &tables {
            out.bytes(tag)
                .u32(0)
                .u32(offset as u32)
                .u32(data.len() as u32);
            offset += (data.len() + 3) & !3;
        }
        for (_, data) in &tables {
            out.bytes(data);
            while out.0.len() % 4 != 0 {
                out.0.push(0);
            }
        }
        Face::parse(Cow::Owned(out.0), 0).expect("valid synthetic face")
    }

    /// Wraps raw lookup records in a minimal OpenType v1.0 GPOS/GSUB header.
    fn layout_table(lookups: &[Vec<u8>]) -> Vec<u8> {
        let mut out = Bytes::default();
        out.u16(1).u16(0).u16(10).u16(12).u16(14);
        // Empty ScriptList (2 bytes at 10) and empty FeatureList (2 bytes at 12).
        out.u16(0).u16(0);
        // LookupList at 14.
        let mut off = 2 + lookups.len() * 2;
        out.u16(lookups.len() as u16);
        for lk in lookups {
            out.u16(off as u16);
            off += lk.len();
        }
        for lk in lookups {
            out.bytes(lk);
        }
        out.0
    }

    fn lookup(ltype: u16, lflag: u16, subtables: &[Vec<u8>]) -> Vec<u8> {
        let mut out = Bytes::default();
        out.u16(ltype).u16(lflag).u16(subtables.len() as u16);
        let mut off = 6 + subtables.len() * 2;
        for sub in subtables {
            out.u16(off as u16);
            off += sub.len();
        }
        for sub in subtables {
            out.bytes(sub);
        }
        out.0
    }

    fn cov1(glyphs: &[u16]) -> Vec<u8> {
        let mut out = Bytes::default();
        out.u16(1).u16(glyphs.len() as u16);
        for &g in glyphs {
            out.u16(g);
        }
        out.0
    }

    fn cov2(ranges: &[(u16, u16, u16)]) -> Vec<u8> {
        let mut out = Bytes::default();
        out.u16(2).u16(ranges.len() as u16);
        for &(a, b, idx) in ranges {
            out.u16(a).u16(b).u16(idx);
        }
        out.0
    }

    fn gdef_classes(pairs: &[(u16, u16, u16)]) -> Vec<u8> {
        let mut out = Bytes::default();
        out.u16(1).u16(0).u16(12).u16(0).u16(0).u16(0);
        out.u16(2).u16(pairs.len() as u16);
        for &(a, b, c) in pairs {
            out.u16(a).u16(b).u16(c);
        }
        out.0
    }

    fn has(bits: &[u64], glyph: u16) -> bool {
        bits.get((glyph as usize) >> 6)
            .is_some_and(|&w| (w >> (glyph & 63)) & 1 != 0)
    }

    #[test]
    fn lookup_flag_ignore_base_bails_and_ignore_lig_mark_marks_gdef() {
        let empty_pair = {
            // PairPos fmt 1 with 0 pairSets.
            let mut s = Bytes::default();
            s.u16(1).u16(10).u16(4).u16(0).u16(0).bytes(&cov1(&[]));
            s.0
        };
        // IGNORE_BASE_GLYPHS must bail cleanly.
        let face_base = make_face(&[(
            b"GPOS",
            layout_table(&[lookup(
                2,
                flag::IGNORE_BASE_GLYPHS,
                std::slice::from_ref(&empty_pair),
            )]),
        )]);
        assert!(build_tail_second(&face_base).is_none());

        // IGNORE_LIGATURES and IGNORE_MARKS mark GDEF class 2 and 3 glyphs.
        let gdef = gdef_classes(&[(10, 11, glyph_class::LIGATURE), (20, 22, glyph_class::MARK)]);
        let face_lig = make_face(&[
            (b"GDEF", gdef.clone()),
            (
                b"GPOS",
                layout_table(&[lookup(
                    2,
                    flag::IGNORE_LIGATURES,
                    std::slice::from_ref(&empty_pair),
                )]),
            ),
        ]);
        let bits = build_tail_second(&face_lig).expect("valid");
        assert!(has(&bits, 10) && has(&bits, 11) && !has(&bits, 20));

        let face_mark = make_face(&[
            (b"GDEF", gdef.clone()),
            (
                b"GPOS",
                layout_table(&[lookup(
                    2,
                    flag::IGNORE_MARKS,
                    std::slice::from_ref(&empty_pair),
                )]),
            ),
        ]);
        let bits = build_tail_second(&face_mark).expect("valid");
        assert!(!has(&bits, 10) && has(&bits, 20) && has(&bits, 22));

        // USE_MARK_FILTERING_SET also marks GDEF class 3 glyphs.
        let face_mfs = make_face(&[
            (b"GDEF", gdef),
            (
                b"GPOS",
                layout_table(&[lookup(2, flag::USE_MARK_FILTERING_SET, &[empty_pair])]),
            ),
        ]);
        let bits = build_tail_second(&face_mfs).expect("valid");
        assert!(has(&bits, 20) && has(&bits, 22));
    }

    #[test]
    fn pair_pos_vf2_marks_all_zero_fmt1_and_bails_on_fmt2() {
        // Format 1 with valueFormat1 = 0, valueFormat2 = 4 (XAdvance), delta = 0.
        let mut sub1 = Bytes::default();
        let cov = cov1(&[5]);
        sub1.u16(1).u16(12).u16(0).u16(4).u16(1).u16(18);
        sub1.bytes(&cov); // 12..18 (6 bytes)
        // PairSet at 18: 1 pair, second = 42, value2 = 0.
        sub1.u16(1).u16(42).i16(0);
        let face1 = make_face(&[(b"GPOS", layout_table(&[lookup(2, 0, &[sub1.0])]))]);
        let bits = build_tail_second(&face1).expect("fmt1 valid");
        assert!(has(&bits, 42));

        // Format 2 with valueFormat2 = 4 and n1 = 1, n2 = 1 must bail.
        let mut sub2 = Bytes::default();
        sub2.u16(2)
            .u16(16)
            .u16(0)
            .u16(4)
            .u16(22)
            .u16(28)
            .u16(1)
            .u16(1);
        sub2.i16(0); // matrix
        let face2 = make_face(&[(b"GPOS", layout_table(&[lookup(2, 0, &[sub2.0])]))]);
        assert!(build_tail_second(&face2).is_none());
    }

    #[test]
    fn gsub_closure_uses_coverage_fmt2_start_index_closes_ligature_and_bails_on_5_pass() {
        // Seed glyph 50 via GPOS PairPos fmt 1 (second = 50, delta = -10).
        let mut pair = Bytes::default();
        pair.u16(1).u16(12).u16(4).u16(0).u16(1).u16(18);
        pair.bytes(&cov1(&[1])).u16(1).u16(50).i16(-10);

        // SingleSubst fmt 2 using Coverage fmt 2 with startCoverageIndex = 1 (entry 0 is dummy).
        // Glyph 50 has cov_idx = 1 -> maps to subst[1] = 60 (NOT subst[0] = 99!).
        let mut ss_cov2 = Bytes::default();
        ss_cov2.u16(2).u16(10).u16(2).u16(99).u16(60);
        ss_cov2.bytes(&cov2(&[(50, 50, 1)]));

        // LigatureSubst (type 4) with first = 60, comp = [70] -> ligGlyph = 65.
        let mut lig_sub = Bytes::default();
        lig_sub.u16(1).u16(8).u16(1).u16(14);
        lig_sub.bytes(&cov1(&[60])); // 8..14
        lig_sub.u16(1).u16(4); // LigSet at 14
        lig_sub.u16(65).u16(2).u16(70); // Ligature: lig=65, comp_count=2, comp=[70]

        let face = make_face(&[
            (
                b"GPOS",
                layout_table(&[lookup(2, 0, std::slice::from_ref(&pair.0))]),
            ),
            (
                b"GSUB",
                layout_table(&[lookup(1, 0, &[ss_cov2.0]), lookup(4, 0, &[lig_sub.0])]),
            ),
        ]);
        let bits = build_tail_second(&face).expect("valid");
        assert!(has(&bits, 50));
        assert!(has(&bits, 60));
        assert!(has(&bits, 65));
        assert!(has(&bits, 70));
        assert!(!has(&bits, 99));

        // 5-pass reverse-ordered chain: 50 -> 51 -> 52 -> 53 -> 54 -> 55 (needs 5 passes > 4).
        let ss1 = |from: u16, to: u16| {
            let mut s = Bytes::default();
            s.u16(1)
                .u16(6)
                .i16(to as i16 - from as i16)
                .bytes(&cov1(&[from]));
            s.0
        };
        let empty_lig = {
            let mut l = Bytes::default();
            l.u16(1).u16(6).u16(0).bytes(&cov1(&[]));
            l.0
        };
        let face_chain = make_face(&[
            (b"GPOS", layout_table(&[lookup(2, 0, &[pair.0])])),
            (
                b"GSUB",
                layout_table(&[
                    lookup(4, 0, &[empty_lig]),
                    lookup(1, 0, &[ss1(54, 55)]),
                    lookup(1, 0, &[ss1(53, 54)]),
                    lookup(1, 0, &[ss1(52, 53)]),
                    lookup(1, 0, &[ss1(51, 52)]),
                    lookup(1, 0, &[ss1(50, 51)]),
                ]),
            ),
        ]);
        assert!(build_tail_second(&face_chain).is_none());
    }

    #[test]
    fn hostile_shared_offset_dos_bails_under_budget() {
        // One small PairSet with 100 pairs shared by 100 PairPos lookups (10.000 pair visits on
        // a tiny ~700-byte table whose budget is ~675 ticks).
        let mut sub = Bytes::default();
        sub.u16(1).u16(10 + 100 * 2).u16(4).u16(0).u16(100);
        let ps_off = (10 + 100 * 2 + 4 + 100 * 2) as u16;
        for _ in 0..100 {
            sub.u16(ps_off);
        }
        let glyphs: Vec<u16> = (0..100).collect();
        sub.bytes(&cov1(&glyphs));
        sub.u16(100);
        for g in 0..100u16 {
            sub.u16(g).i16(1);
        }
        // LookupList with 100 lookups all pointing at the same offset (10.000 pair visits >
        // ~7.600 tick budget on a ~900-byte table).
        let mut gpos = Bytes::default();
        gpos.u16(1).u16(0).u16(10).u16(12).u16(14);
        gpos.u16(0).u16(0);
        let lk_off = (2 + 100 * 2) as u16;
        gpos.u16(100);
        for _ in 0..100 {
            gpos.u16(lk_off);
        }
        gpos.bytes(&lookup(2, 0, &[sub.0]));
        let face = make_face(&[(b"GPOS", gpos.0)]);
        assert!(build_tail_second(&face).is_none());
    }

    #[test]
    fn coverage_fmt2_full_range_hits_budget_fast() {
        let cov = cov2(&[(0, u16::MAX, 0)]);
        let mut bits = GlyphBits::new(100);
        let mut visited = 0usize;
        let ok = for_each_coverage(&cov, &mut bits, |_bits, _g, _idx| {
            visited += 1;
            true
        });
        assert!(!ok);
        assert!(visited < 100);
    }

    #[test]
    fn gsub_closure_runs_for_lig_only_and_ignore_marks_with_single_subst() {
        // Case A: GSUB has ONLY a type 4 lookup (no types 1–3) with a 1-glyph ligature 50 -> 55.
        let mut pair = Bytes::default();
        pair.u16(1).u16(12).u16(4).u16(0).u16(1).u16(18);
        pair.bytes(&cov1(&[1])).u16(1).u16(50).i16(-10);
        let mut lig_only = Bytes::default();
        lig_only.u16(1).u16(8).u16(1).u16(14);
        lig_only.bytes(&cov1(&[50])); // 8..14
        lig_only.u16(1).u16(4); // LigSet at 14
        lig_only.u16(55).u16(1); // Ligature: lig=55, comp_count=1
        let face_a = make_face(&[
            (b"GPOS", layout_table(&[lookup(2, 0, &[pair.0])])),
            (b"GSUB", layout_table(&[lookup(4, 0, &[lig_only.0])])),
        ]);
        let bits_a = build_tail_second(&face_a).expect("lig-only valid");
        assert!(has(&bits_a, 50) && has(&bits_a, 55));

        // Case B: GPOS lookup has IGNORE_MARKS (marks GDEF class 3 glyph 20), GSUB has ONLY
        // type 1 SingleSubst (20 -> 21) and NO types 4–6. Closure must still mark 21.
        let gdef = gdef_classes(&[(20, 20, glyph_class::MARK)]);
        let empty_pair = {
            let mut s = Bytes::default();
            s.u16(1).u16(10).u16(4).u16(0).u16(0).bytes(&cov1(&[]));
            s.0
        };
        let mut ss1 = Bytes::default();
        ss1.u16(1).u16(6).i16(1).bytes(&cov1(&[20]));
        let face_b = make_face(&[
            (b"GDEF", gdef),
            (
                b"GPOS",
                layout_table(&[lookup(2, flag::IGNORE_MARKS, &[empty_pair])]),
            ),
            (b"GSUB", layout_table(&[lookup(1, 0, &[ss1.0])])),
        ]);
        let bits_b = build_tail_second(&face_b).expect("ignore-marks + type 1 valid");
        assert!(has(&bits_b, 20) && has(&bits_b, 21));
    }
}
