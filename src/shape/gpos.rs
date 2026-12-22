//! `GPOS` subtables (`docs/design.md`, Shaping): single and pair
//! adjustment with class kerning, cursive attachment with the
//! `RIGHT_TO_LEFT` flag, mark-to-base, mark-to-ligature, and mark-to-mark
//! attachment, context and chained context positioning, with device and
//! variation deltas; and the pass after the last lookup that resolves
//! attachment chains, so marks follow the bases they hang on. Positions
//! are in font units; an anchor's contour point (format 2) is not read,
//! as no outline is hinted, so its coordinates apply.

use crate::tables::layout::{device_size, flag, offset16};
use crate::tables::{Result, from, i16_at, round, slice, u16_at};

use super::accel::{GPOS, LookupInfo};
use super::apply::{self, Context, Matcher, Step, Tables};
use super::buffer::{
    ATTACH_CURSIVE, ATTACH_MARK, Buffer, Direction, GlyphInfo, Position, SKIPPED_PER_OPERATION,
    scratch,
};

/// Applies subtable `data` of lookup type `kind` at the current glyph;
/// whether it applied. Pair adjustment applies by lookup
/// ([`pair_lookup`]). O(the subtable's work).
pub fn apply(context: &mut Context, kind: u16, data: &[u8]) -> Result<bool> {
    match kind {
        1 => single(context, data),
        3 => cursive(context, data),
        4 => mark_base(context, data),
        5 => mark_ligature(context, data),
        6 => mark_mark(context, data),
        7 => context.context(data),
        8 => context.chain_context(data),
        _ => Ok(false),
    }
}

/// The bytes of a value record of `format`.
fn value_len(format: u16) -> usize {
    2 * (format & 0xFF).count_ones() as usize
}

/// Adds the value record `values` of `format`, its device offsets from
/// `base`, to `pos`; whether any value was not zero. Only horizontal
/// values apply. O(1) plus the device deltas, whose regions are charged.
fn apply_value(
    context: &mut Context,
    base: &[u8],
    format: u16,
    values: &[u8],
    pos: &mut Position,
) -> bool {
    let mut nonzero = false;
    let mut at = 0;
    let mut next = |nonzero: &mut bool| {
        let value = i16_at(values, at).unwrap_or(0);
        at += 2;
        *nonzero |= value != 0;
        value
    };
    if format & 0x0001 != 0 {
        pos.x_offset = pos.x_offset.saturating_add(i32::from(next(&mut nonzero)));
    }
    if format & 0x0002 != 0 {
        pos.y_offset = pos.y_offset.saturating_add(i32::from(next(&mut nonzero)));
    }
    if format & 0x0004 != 0 {
        pos.x_advance = pos.x_advance.saturating_add(i32::from(next(&mut nonzero)));
    }
    if format & 0x0008 != 0 {
        // Vertical advances do not apply to horizontal text, nor count as
        // applied.
        at += 2;
    }
    if format & 0x00F0 == 0 || !context.t.use_devices() {
        return nonzero;
    }
    let mut device = |nonzero: &mut bool| {
        let offset = u16_at(values, at).unwrap_or(0);
        at += 2;
        *nonzero |= offset != 0;
        let (delta, regions) = context.t.device(base, offset);
        context.buffer.charge(regions);
        round(delta) as i32
    };
    if format & 0x0010 != 0 {
        pos.x_offset = pos.x_offset.saturating_add(device(&mut nonzero));
    }
    if format & 0x0020 != 0 {
        pos.y_offset = pos.y_offset.saturating_add(device(&mut nonzero));
    }
    if format & 0x0040 != 0 {
        pos.x_advance = pos.x_advance.saturating_add(device(&mut nonzero));
    }
    nonzero
}

/// The coverage index of the current glyph in the coverage at offset 2.
/// O(log n).
fn covered(context: &Context, data: &[u8]) -> Result<Option<u16>> {
    let coverage = offset16(data, 2)?.unwrap_or(&[]);
    Ok(context.t.coverage(coverage, context.buffer.cur().glyph))
}

/// Moves the glyph at `at` to `pos`, of the same attachment, and forgets
/// the offsets kept through it when it moves across the line. O(1), but
/// for the offsets forgotten.
fn set_position(context: &mut Context, at: usize, pos: Position) {
    if pos.y_offset != context.buffer.pos[at].y_offset {
        context.s.cross_offsets.moved(at);
    }
    context.buffer.pos[at] = pos;
}

/// Type 1. O(1).
fn single(context: &mut Context, data: &[u8]) -> Result<bool> {
    let Some(index) = covered(context, data)? else {
        return Ok(false);
    };
    let format = u16_at(data, 4)?;
    let values = match u16_at(data, 0)? {
        1 => from(data, 6)?,
        2 => {
            if index >= u16_at(data, 6)? {
                return Ok(false);
            }
            from(data, 8 + usize::from(index) * value_len(format))?
        }
        _ => return Ok(false),
    };
    let idx = context.buffer.idx;
    let mut pos = context.buffer.pos[idx];
    apply_value(context, data, format, values, &mut pos);
    set_position(context, idx, pos);
    context.buffer.idx += 1;
    Ok(true)
}

/// A pair's value records in a pair adjustment subtable: the first
/// glyph's and the second's, of their formats, with the data their device
/// offsets count from.
struct PairValues<'a> {
    base: &'a [u8],
    values: &'a [u8],
    format1: u16,
    format2: u16,
}

/// The values pair adjustment subtable `data` (formats 1, glyph pairs, and
/// 2, class pairs) holds for `first`, at `index` of its coverage, followed
/// by `second`; `None` when it holds no such pair. O(log pairs).
fn pair_values<'a>(
    t: &Tables,
    data: &'a [u8],
    index: u16,
    first: u16,
    second: u16,
) -> Result<Option<PairValues<'a>>> {
    let format1 = u16_at(data, 4)?;
    let format2 = u16_at(data, 6)?;
    let (len1, len2) = (value_len(format1), value_len(format2));
    let (base, values) = match u16_at(data, 0)? {
        1 => {
            if index >= u16_at(data, 8)? {
                return Ok(None);
            }
            let Some(set) = offset16(data, 10 + 2 * usize::from(index))? else {
                return Ok(None);
            };
            let count = usize::from(u16_at(set, 0)?);
            let record = 2 + len1 + len2;
            let (mut low, mut high) = (0, count);
            let mut found = None;
            while low < high {
                let middle = low + (high - low) / 2;
                let at = 2 + middle * record;
                let glyph = u16_at(set, at)?;
                match glyph.cmp(&second) {
                    std::cmp::Ordering::Less => low = middle + 1,
                    std::cmp::Ordering::Greater => high = middle,
                    std::cmp::Ordering::Equal => {
                        found = Some(slice(set, at + 2, len1 + len2)?);
                        break;
                    }
                }
            }
            match found {
                Some(values) => (set, values),
                None => return Ok(None),
            }
        }
        2 => {
            let first_classes = offset16(data, 8)?.unwrap_or(&[]);
            let second_classes = offset16(data, 10)?.unwrap_or(&[]);
            let class1_count = u16_at(data, 12)?;
            let class2_count = u16_at(data, 14)?;
            let class1 = t.class(first_classes, first);
            let class2 = t.class(second_classes, second);
            if class1 >= class1_count || class2 >= class2_count {
                return Ok(None);
            }
            let record = len1 + len2;
            let at = 16
                + record * (usize::from(class1) * usize::from(class2_count) + usize::from(class2));
            (data, slice(data, at, record)?)
        }
        _ => return Ok(None),
    };
    Ok(Some(PairValues {
        base,
        values,
        format1,
        format2,
    }))
}

/// The coverage index of `glyph` in subtable `data`'s coverage at offset
/// 2. O(log n).
fn covers(t: &Tables, data: &[u8], glyph: u16) -> Result<Option<u16>> {
    let coverage = offset16(data, 2)?.unwrap_or(&[]);
    Ok(t.coverage(coverage, glyph))
}

/// What a pair adjustment lookup does to a pair of glyphs, as the face's
/// cache keeps it in 17 bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PairOutcome {
    /// A subtable applies that adds this to the first glyph's advance and
    /// nothing else, in font units.
    Advance(i16),
    /// The subtable that applies, by position from 1, 0 for none, and the
    /// subtables up to it that cover the first glyph.
    Subtable { applied: usize, covering: usize },
}

impl PairOutcome {
    /// The outcome's 17 bits: the advance with bit 16 set, or the
    /// subtable and covering count, each below 256, without it.
    fn encode(self) -> u32 {
        match self {
            PairOutcome::Advance(advance) => 0x1_0000 | u32::from(advance as u16),
            PairOutcome::Subtable { applied, covering } => (applied << 8 | covering) as u32,
        }
    }

    fn decode(bits: u32) -> PairOutcome {
        if bits & 0x1_0000 != 0 {
            PairOutcome::Advance(bits as u16 as i16)
        } else {
            PairOutcome::Subtable {
                applied: (bits >> 8 & 0xFF) as usize,
                covering: (bits & 0xFF) as usize,
            }
        }
    }
}

/// Type 2, applied as a lookup: the first subtable that covers the
/// current glyph and holds a pair of it and the next glyph the lookup
/// does not skip, which then moves past the pair. Which subtable that is,
/// and how many before it cover the current glyph, or the advance it
/// adds when that is all it does, the face's cache keeps per pair of
/// glyphs; the glyphs skipped to the second are charged for each covering
/// subtable, as matching per subtable charges them. Whether it applied.
/// O(skipped glyphs), and besides O(subtables × log n), O(log n) for a pair
/// the cache holds, or O(1) for one it holds the advance of with no glyph
/// between.
pub fn pair_lookup(context: &mut Context, index: u16, lookup: &LookupInfo) -> bool {
    let idx = context.buffer.idx;
    let first = context.buffer.info[idx].glyph;
    let matcher = Matcher::new(context, false);
    let end = context.buffer.len();
    let (second, skipped) = apply::peek_next(&context.t, context.buffer, &matcher, idx, end, None);
    let t = &context.t;
    let data = t.data;
    // What the lookup does to `first` followed by `second`, or to `first`
    // alone, which no subtable pairs, when nothing follows; and the
    // subtables up to the one that applies that cover `first`.
    let outcome = |second: Option<u16>| {
        let mut covering = 0;
        for (k, subtable) in lookup.subtables.iter().enumerate() {
            if !subtable.digest.may_have(first) {
                continue;
            }
            let data = &data[subtable.offset as usize..];
            let Ok(Some(index)) = covers(t, data, first) else {
                continue;
            };
            covering += 1;
            let found = second.map(|second| pair_values(t, data, index, first, second));
            if let Some(Ok(Some(pair))) = found {
                let outcome = match (pair.format1, pair.format2, pair.values) {
                    (0x0004, 0, &[high, low, ..]) => {
                        PairOutcome::Advance(i16::from_be_bytes([high, low]))
                    }
                    _ => PairOutcome::Subtable {
                        applied: k + 1,
                        covering,
                    },
                };
                return (outcome, covering);
            }
        }
        let outcome = PairOutcome::Subtable {
            applied: 0,
            covering,
        };
        (outcome, covering)
    };
    let (found, covering) = match second {
        Ok(at) if lookup.subtables.len() < 256 => {
            let second = context.buffer.info[at].glyph;
            let kept = t.found.pair(GPOS, index, first, second, || {
                outcome(Some(second)).0.encode()
            });
            match PairOutcome::decode(kept) {
                PairOutcome::Subtable { applied, covering } => {
                    (PairOutcome::Subtable { applied, covering }, covering)
                }
                // The cache keeps the advance in place of the count of
                // covering subtables, which only a skipped glyph's charge
                // needs.
                found if skipped > 0 => (found, outcome(Some(second)).1),
                found => (found, 0),
            }
        }
        Ok(at) => outcome(Some(context.buffer.info[at].glyph)),
        Err(_) => outcome(None),
    };
    let cost = skipped / SKIPPED_PER_OPERATION;
    if cost > 0 && covering > 0 {
        // Each subtable that covers `first` searches past the skipped
        // glyphs, and none follows the one the budget ends in.
        context.buffer.charge((covering - 1) * cost);
        if !context.buffer.successful {
            return false;
        }
        context.buffer.charge(cost);
    }
    let Ok(second) = second else {
        return false;
    };
    match found {
        PairOutcome::Advance(advance) => {
            // As `apply_pair` applies an advance of the first glyph alone.
            let pos = &mut context.buffer.pos[idx];
            pos.x_advance = pos.x_advance.saturating_add(i32::from(advance));
            if advance != 0 {
                context.buffer.unsafe_to_break(idx, second + 1);
            }
            context.buffer.idx = second;
            true
        }
        PairOutcome::Subtable { applied, .. } => {
            let Some(subtable) = applied.checked_sub(1) else {
                return false;
            };
            let data = &data[lookup.subtables[subtable].offset as usize..];
            let second_glyph = context.buffer.info[second].glyph;
            let Ok(Some(index)) = covers(&context.t, data, first) else {
                return false;
            };
            let Ok(Some(pair)) = pair_values(&context.t, data, index, first, second_glyph) else {
                return false;
            };
            apply_pair(context, pair, second);
            true
        }
    }
}

/// Adds `pair`'s values to the current glyph and the one at `second`,
/// marks the pair unsafe to break where a value changed them, and moves
/// onto the second glyph, or past it when it has values of its own. O(1)
/// plus the device deltas.
fn apply_pair(context: &mut Context, pair: PairValues, second: usize) {
    let idx = context.buffer.idx;
    let (len1, len2) = (value_len(pair.format1), value_len(pair.format2));
    let mut first_pos = context.buffer.pos[idx];
    let mut second_pos = context.buffer.pos[second];
    let applied_first = len1 > 0
        && apply_value(
            context,
            pair.base,
            pair.format1,
            pair.values,
            &mut first_pos,
        );
    let applied_second = len2 > 0
        && apply_value(
            context,
            pair.base,
            pair.format2,
            &pair.values[len1..],
            &mut second_pos,
        );
    set_position(context, idx, first_pos);
    set_position(context, second, second_pos);
    if applied_first || applied_second {
        context.buffer.unsafe_to_break(idx, second + 1);
    }
    let mut next = second;
    if len2 > 0 {
        next += 1;
        context.buffer.unsafe_to_break(idx, next + 1);
    }
    context.buffer.idx = next;
}

/// The anchor at `data`, in font units: its coordinates, with format 3's
/// device deltas, and the origin for a format OpenType does not define;
/// `None`, so that nothing attaches, when it or a device table of it
/// does not fit its data, which HarfBuzz checks as it reads it. O(1) plus
/// the deltas, whose regions are charged.
fn anchor(context: &mut Context, data: &[u8]) -> Option<(f32, f32)> {
    let size = match u16_at(data, 0).ok()? {
        1 => 6,
        2 => 8,
        3 => 10,
        _ => return Some((0.0, 0.0)),
    };
    data.get(..size)?;
    let x = f32::from(i16_at(data, 2).ok()?);
    let y = f32::from(i16_at(data, 4).ok()?);
    if size < 10 {
        return Some((x, y));
    }
    let mut device = |at: usize| -> Option<f32> {
        let offset = u16_at(data, at).ok()?;
        if offset != 0 {
            let table = data.get(usize::from(offset)..)?;
            table.get(..device_size(table)?)?;
        }
        if !context.t.use_devices() {
            return Some(0.0);
        }
        let (delta, regions) = context.t.device(data, offset);
        context.buffer.charge(regions);
        Some(delta)
    };
    Some((x + device(6)?, y + device(8)?))
}

/// Type 3: joins the exit anchor of the glyph before to the current
/// glyph's entry anchor. O(chain length).
fn cursive(context: &mut Context, data: &[u8]) -> Result<bool> {
    if u16_at(data, 0)? != 1 {
        return Ok(false);
    }
    let coverage = offset16(data, 2)?.unwrap_or(&[]);
    let count = u16_at(data, 4)?;
    let record = |glyph: u16| -> Result<Option<(u16, u16)>> {
        match context.t.coverage(coverage, glyph) {
            Some(index) if index < count => {
                let at = 6 + 4 * usize::from(index);
                Ok(Some((u16_at(data, at)?, u16_at(data, at + 2)?)))
            }
            _ => Ok(None),
        }
    };
    let Some((entry, _)) = record(context.buffer.cur().glyph)? else {
        return Ok(false);
    };
    if entry == 0 {
        return Ok(false);
    }
    let matcher = Matcher::new(context, false);
    let idx = context.buffer.idx;
    let Ok(i) = apply::prev(&context.t, context.buffer, &matcher, idx, None) else {
        return Ok(false);
    };
    let Some((_, exit)) = record(context.buffer.info[i].glyph)? else {
        return Ok(false);
    };
    if exit == 0 {
        return Ok(false);
    }
    let mut at = |offset: u16| {
        data.get(usize::from(offset)..)
            .and_then(|at| anchor(context, at))
    };
    let (Some((exit_x, exit_y)), Some((entry_x, entry_y))) = (at(exit), at(entry)) else {
        return Ok(false);
    };
    let j = idx;
    context.buffer.unsafe_to_break(i, j + 1);
    let direction = context.buffer.direction;
    let pos = &mut context.buffer.pos;
    match direction {
        Direction::LeftToRight => {
            pos[i].x_advance = (round(exit_x) as i32).saturating_add(pos[i].x_offset);
            let d = (round(entry_x) as i32).saturating_add(pos[j].x_offset);
            pos[j].x_advance = pos[j].x_advance.saturating_sub(d);
            pos[j].x_offset = pos[j].x_offset.saturating_sub(d);
        }
        Direction::RightToLeft => {
            let d = (round(exit_x) as i32).saturating_add(pos[i].x_offset);
            pos[i].x_advance = pos[i].x_advance.saturating_sub(d);
            pos[i].x_offset = pos[i].x_offset.saturating_sub(d);
            pos[j].x_advance = (round(entry_x) as i32).saturating_add(pos[j].x_offset);
        }
    }
    let (mut child, mut parent) = (i, j);
    let mut y_offset = round(entry_y - exit_y) as i32;
    if context.s.lookup_props & u32::from(flag::RIGHT_TO_LEFT) == 0 {
        std::mem::swap(&mut child, &mut parent);
        y_offset = y_offset.saturating_neg();
    }
    context.s.cross_offsets.forget();
    reverse_cursive_minor_offset(pos, child, parent, 0);
    let chain = parent as i64 - child as i64;
    if let Ok(chain) = i16::try_from(chain) {
        pos[child].attach_chain = chain;
        pos[child].attach_type = ATTACH_CURSIVE;
        context.buffer.scratch |= scratch::HAS_GPOS_ATTACHMENT;
        let pos = &mut context.buffer.pos;
        pos[child].y_offset = y_offset;
        // A parent attached to its child is separated.
        if i32::from(pos[parent].attach_chain) == -i32::from(pos[child].attach_chain) {
            pos[parent].attach_chain = 0;
            pos[parent].y_offset = 0;
        }
    } else {
        pos[child].attach_chain = 0;
    }
    context.buffer.idx += 1;
    Ok(true)
}

/// Reverses the cursive chain from `i`, so the tree `i` was attached to
/// attaches to `new_parent` through it. O(chain length).
fn reverse_cursive_minor_offset(pos: &mut [Position], i: usize, new_parent: usize, depth: u32) {
    if depth > apply::MAX_NESTING {
        return;
    }
    let (chain, kind) = (pos[i].attach_chain, pos[i].attach_type);
    if chain == 0 || kind & ATTACH_CURSIVE == 0 {
        return;
    }
    pos[i].attach_chain = 0;
    let j = i as i64 + i64::from(chain);
    if j < 0 || j as usize >= pos.len() {
        return;
    }
    let j = j as usize;
    if j == new_parent {
        return;
    }
    let Some(reversed) = chain.checked_neg() else {
        return;
    };
    reverse_cursive_minor_offset(pos, j, new_parent, depth + 1);
    pos[j].y_offset = pos[i].y_offset.saturating_neg();
    pos[j].attach_chain = reversed;
    pos[j].attach_type = kind;
}

/// The glyph the one at `at` joins by a cursive attachment. O(1).
fn joined_to(pos: &[Position], at: usize) -> Option<usize> {
    let chain = pos[at].attach_chain;
    if chain == 0 || pos[at].attach_type & ATTACH_CURSIVE == 0 {
        return None;
    }
    at.checked_add_signed(isize::from(chain))
        .filter(|&parent| parent < pos.len())
}

/// How far glyphs of cursive chains lie across the line, each the sum of
/// its own offset and those of the glyphs its chain leads to: kept from
/// one mark to the next, so that the marks of a joined word walk its chain
/// once between them.
#[derive(Clone, Debug, Default)]
pub struct CrossOffsets {
    /// The offset of each glyph in `kept`; none before the first chain.
    offsets: Vec<Option<i32>>,
    /// The glyphs whose offsets are kept. Every glyph the chain of one of
    /// them leads to is one of them.
    kept: Vec<usize>,
}

impl CrossOffsets {
    /// The offset of the glyph at `at`, and how many glyphs of its chain
    /// were read for it, 0 when it joins none. O(the glyphs of the chain
    /// not kept yet), and O(n) for the first chain of a run of n glyphs.
    fn find(&mut self, pos: &[Position], at: usize) -> (i32, usize) {
        if joined_to(pos, at).is_none() {
            return (pos[at].y_offset, 0);
        }
        self.offsets.resize(pos.len(), None);
        let first = self.kept.len();
        let mut glyph = at;
        let mut circle = false;
        let mut offset = loop {
            if let Some(offset) = self.offsets[glyph] {
                break offset;
            }
            self.kept.push(glyph);
            let Some(parent) = joined_to(pos, glyph) else {
                break 0;
            };
            // As many glyphs as the run has, when the chain runs in a
            // circle, as in HarfBuzz.
            if self.kept.len() - first == pos.len() {
                circle = true;
                break 0;
            }
            glyph = parent;
        };
        let read = self.kept.len() - first;
        for &glyph in self.kept[first..].iter().rev() {
            offset = pos[glyph].y_offset.saturating_add(offset);
            if !circle {
                self.offsets[glyph] = Some(offset);
            }
        }
        if circle {
            self.kept.truncate(first);
        }
        (offset, read)
    }

    /// Forgets the offsets when the glyph at `at`, which moves across the
    /// line or attaches anew, is part of one. O(1), or O(offsets kept).
    fn moved(&mut self, at: usize) {
        if self.offsets.get(at).is_some_and(Option::is_some) {
            self.forget();
        }
    }

    /// Forgets every offset. O(offsets kept).
    fn forget(&mut self) {
        for glyph in self.kept.drain(..) {
            self.offsets[glyph] = None;
        }
    }
}

/// Attaches the current mark to the glyph at `base` by the mark anchor
/// at `mark_anchor` and the base anchor at `base_anchor`; false, changing
/// nothing, when either does not fit. The glyphs of the base's cursive
/// chain read for it are charged. O(the glyphs of that chain whose offsets
/// are not kept).
fn attach_mark(context: &mut Context, mark_anchor: &[u8], base_anchor: &[u8], base: usize) -> bool {
    let (Some((mark_x, mark_y)), Some((base_x, base_y))) =
        (anchor(context, mark_anchor), anchor(context, base_anchor))
    else {
        return false;
    };
    let idx = context.buffer.idx;
    context.buffer.unsafe_to_break(base, idx + 1);
    let (offset, read) = context.s.cross_offsets.find(&context.buffer.pos, base);
    context.buffer.charge(read);
    context.s.cross_offsets.moved(idx);
    let chain = base as i64 - idx as i64;
    let pos = &mut context.buffer.pos[idx];
    if let Ok(chain) = i16::try_from(chain) {
        pos.attach_chain = chain;
        pos.attach_type = ATTACH_MARK;
        pos.x_offset = round(base_x - mark_x) as i32;
        pos.y_offset = (round(base_y - mark_y) as i32).saturating_add(offset);
        context.buffer.scratch |= scratch::HAS_GPOS_ATTACHMENT;
    } else {
        pos.attach_chain = 0;
    }
    context.buffer.idx += 1;
    true
}

/// An anchor matrix: rows of one anchor offset per mark class.
#[derive(Clone, Copy)]
struct Matrix<'a> {
    data: &'a [u8],
    rows: u16,
    classes: u16,
}

/// Attaches the current mark, of index `mark_index` in the mark array at
/// `marks`, to `base` by its class's anchor in row `row` of `anchors`;
/// false when the base has no such anchor. O(1) besides [`attach_mark`].
fn mark_array(
    context: &mut Context,
    marks: &[u8],
    mark_index: u16,
    anchors: Matrix,
    row: u16,
    base: usize,
) -> Result<bool> {
    if mark_index >= u16_at(marks, 0)? {
        return Ok(false);
    }
    let at = 2 + 4 * usize::from(mark_index);
    let class = u16_at(marks, at)?;
    // A null anchor offset is HarfBuzz's null anchor, at the origin.
    let mark_anchor = match u16_at(marks, at + 2)? {
        0 => &[0; 6][..],
        offset => from(marks, usize::from(offset))?,
    };
    if row >= anchors.rows || class >= anchors.classes {
        return Ok(false);
    }
    let cell = 2 + 2 * (usize::from(row) * usize::from(anchors.classes) + usize::from(class));
    let Some(base_anchor) = offset16(anchors.data, cell)? else {
        return Ok(false);
    };
    Ok(attach_mark(context, mark_anchor, base_anchor, base))
}

/// Whether the glyph at `idx` may take marks of a mark-to-base lookup:
/// not a later piece of a multiple substitution right after the piece
/// before it, nor right after a mark of another ligature ID, such as one
/// of the ligature that took the sequence's first piece, so a mark after
/// the later piece reaches that ligature; after a mark of its own sequence
/// (its ligature ID), or after a glyph that is not the piece before it,
/// such as the ligature itself, it may. O(1).
fn accept_base(info: &[GlyphInfo], idx: usize) -> bool {
    let this = &info[idx];
    if !this.multiplied() || this.lig_comp() == 0 || idx == 0 {
        return true;
    }
    let previous = &info[idx - 1];
    if previous.is_mark() {
        return previous.lig_id() == this.lig_id();
    }
    !previous.multiplied()
        || this.lig_id() != previous.lig_id()
        || this.lig_comp() != previous.lig_comp() + 1
}

/// Whether the glyph at `idx` may take marks of a mark-to-ligature lookup:
/// not a later piece of a multiple substitution, whatever precedes it, so
/// a mark after the pieces reaches the glyph before them, such as the
/// ligature that took the first piece, as HarfBuzz 15.2.0 does as a black
/// box. O(1).
fn accept_ligature(info: &[GlyphInfo], idx: usize) -> bool {
    !info[idx].multiplied() || info[idx].lig_comp() == 0
}

/// The base glyph before the current mark, skipping marks and the glyphs
/// `accept` refuses that `coverage` does not cover; none when the lookup's
/// mask is off at the first other glyph. Until the lookup ends, what was
/// found serves each later mark that no other candidate precedes, in
/// nested lookups too, whichever attachment type found it, as HarfBuzz
/// keeps it. O(glyphs searched).
fn find_base(
    context: &mut Context,
    coverage: &[u8],
    accept: fn(&[GlyphInfo], usize) -> bool,
) -> Option<usize> {
    let mut matcher = Matcher::new(context, false);
    matcher.lookup_props = u32::from(flag::IGNORE_MARKS);
    let idx = context.buffer.idx;
    if context.s.last_base_until > idx {
        context.s.last_base_until = 0;
        context.s.last_base = None;
    }
    let mut j = idx;
    while j > context.s.last_base_until {
        let info = &context.buffer.info[j - 1];
        let mut step = matcher.step(&context.t, info, None);
        if step == Step::Match
            && !accept(&context.buffer.info, j - 1)
            && context.t.coverage(coverage, info.glyph).is_none()
        {
            step = Step::Skip;
        }
        if step != Step::Skip {
            context.s.last_base = (step == Step::Match).then_some(j - 1);
            break;
        }
        j -= 1;
    }
    context.buffer.charge(idx - j);
    context.s.last_base_until = idx;
    if !context.buffer.successful {
        return None;
    }
    context.s.last_base
}

/// Type 4. O(base search) besides [`attach_mark`].
fn mark_base(context: &mut Context, data: &[u8]) -> Result<bool> {
    if u16_at(data, 0)? != 1 {
        return Ok(false);
    }
    let Some(mark_index) = covered(context, data)? else {
        return Ok(false);
    };
    let base_coverage = offset16(data, 4)?.unwrap_or(&[]);
    let Some(base) = find_base(context, base_coverage, accept_base) else {
        return Ok(false);
    };
    let Some(base_index) = context
        .t
        .coverage(base_coverage, context.buffer.info[base].glyph)
    else {
        return Ok(false);
    };
    let classes = u16_at(data, 6)?;
    let marks = offset16(data, 8)?.unwrap_or(&[]);
    let bases = offset16(data, 10)?.unwrap_or(&[]);
    let rows = u16_at(bases, 0)?;
    let anchors = Matrix {
        data: bases,
        rows,
        classes,
    };
    mark_array(context, marks, mark_index, anchors, base_index, base)
}

/// Type 5: the mark attaches to its own component of the ligature, or
/// the last. O(base search) besides [`attach_mark`].
fn mark_ligature(context: &mut Context, data: &[u8]) -> Result<bool> {
    if u16_at(data, 0)? != 1 {
        return Ok(false);
    }
    let Some(mark_index) = covered(context, data)? else {
        return Ok(false);
    };
    let ligature_coverage = offset16(data, 4)?.unwrap_or(&[]);
    let Some(base) = find_base(context, ligature_coverage, accept_ligature) else {
        return Ok(false);
    };
    let base_info = context.buffer.info[base];
    let Some(lig_index) = context.t.coverage(ligature_coverage, base_info.glyph) else {
        return Ok(false);
    };
    let classes = u16_at(data, 6)?;
    let marks = offset16(data, 8)?.unwrap_or(&[]);
    let ligatures = offset16(data, 10)?.unwrap_or(&[]);
    if lig_index >= u16_at(ligatures, 0)? {
        return Ok(false);
    }
    let Some(attach) = offset16(ligatures, 2 + 2 * usize::from(lig_index))? else {
        return Ok(false);
    };
    let components = u16_at(attach, 0)?;
    if components == 0 {
        return Ok(false);
    }
    let cur = *context.buffer.cur();
    let (lig_id, mark_id, mark_comp) = (base_info.lig_id(), cur.lig_id(), cur.lig_comp());
    let component = if lig_id != 0 && lig_id == mark_id && mark_comp > 0 {
        components.min(u16::from(mark_comp)) - 1
    } else {
        components - 1
    };
    let anchors = Matrix {
        data: attach,
        rows: components,
        classes,
    };
    mark_array(context, marks, mark_index, anchors, component, base)
}

/// Type 6: the mark attaches to the mark before it of the same base or
/// ligature component. O(skipped glyphs) besides [`attach_mark`].
fn mark_mark(context: &mut Context, data: &[u8]) -> Result<bool> {
    if u16_at(data, 0)? != 1 {
        return Ok(false);
    }
    let Some(mark1_index) = covered(context, data)? else {
        return Ok(false);
    };
    let mut matcher = Matcher::new(context, false);
    matcher.lookup_props = context.s.lookup_props & !u32::from(flag::IGNORE_FLAGS);
    let idx = context.buffer.idx;
    let Ok(j) = apply::prev(&context.t, context.buffer, &matcher, idx, None) else {
        return Ok(false);
    };
    let previous = context.buffer.info[j];
    if !previous.is_mark() {
        return Ok(false);
    }
    let cur = *context.buffer.cur();
    let (id1, id2) = (cur.lig_id(), previous.lig_id());
    let (comp1, comp2) = (cur.lig_comp(), previous.lig_comp());
    let good = if id1 == id2 {
        id1 == 0 || comp1 == comp2
    } else {
        (id1 > 0 && comp1 == 0) || (id2 > 0 && comp2 == 0)
    };
    if !good {
        return Ok(false);
    }
    let mark2_coverage = offset16(data, 4)?.unwrap_or(&[]);
    let Some(mark2_index) = context.t.coverage(mark2_coverage, previous.glyph) else {
        return Ok(false);
    };
    let classes = u16_at(data, 6)?;
    let marks = offset16(data, 8)?.unwrap_or(&[]);
    let marks2 = offset16(data, 10)?.unwrap_or(&[]);
    let rows = u16_at(marks2, 0)?;
    let anchors = Matrix {
        data: marks2,
        rows,
        classes,
    };
    mark_array(context, marks, mark1_index, anchors, mark2_index, j)
}

/// Clears attachments before `GPOS`. O(n).
pub fn position_start(buffer: &mut Buffer) {
    for pos in &mut buffer.pos {
        pos.attach_chain = 0;
        pos.attach_type = 0;
    }
}

/// Adds to each attached glyph's offset the offset of the glyph it
/// attaches to, and for a mark the way back from its own pen position to
/// that glyph's. Each mark is charged its distance to that glyph, as
/// HarfBuzz charges the walk between them. O(n).
pub fn position_finish_offsets(buffer: &mut Buffer) {
    if buffer.scratch & scratch::HAS_GPOS_ATTACHMENT == 0 {
        return;
    }
    let forward = !buffer.direction.is_backward();
    // Where the pen stands at each glyph, from the run's left end when it
    // goes forward and from its right end otherwise: a backward run lies
    // to the left of where it starts. The advances do not change here.
    let mut at = 0i64;
    let pen: Vec<i64> = (buffer.pos.iter())
        .map(|pos| {
            let advance = i64::from(pos.x_advance);
            let before = at;
            at += if forward { advance } else { -advance };
            if forward { before } else { at }
        })
        .collect();
    let len = buffer.len();
    for k in 0..len {
        if !buffer.successful {
            break;
        }
        let i = if forward { k } else { len - 1 - k };
        if buffer.pos[i].attach_chain != 0 {
            propagate(buffer, i, &pen, apply::MAX_NESTING);
        }
    }
}

/// Resolves the attachment of glyph `i`, its parent first, with the pen's
/// position at each glyph in `pen`. O(chain not resolved yet).
fn propagate(buffer: &mut Buffer, i: usize, pen: &[i64], depth: u32) {
    let (chain, kind) = (buffer.pos[i].attach_chain, buffer.pos[i].attach_type);
    buffer.pos[i].attach_chain = 0;
    let j = i as i64 + i64::from(chain);
    if j < 0 || j as usize >= buffer.len() || depth == 0 {
        return;
    }
    let j = j as usize;
    if buffer.pos[j].attach_chain != 0 {
        propagate(buffer, j, pen, depth - 1);
    }
    if kind & ATTACH_CURSIVE != 0 {
        buffer.pos[i].y_offset = buffer.pos[i]
            .y_offset
            .saturating_add(buffer.pos[j].y_offset);
        return;
    }
    buffer.pos[i].x_offset = buffer.pos[i]
        .x_offset
        .saturating_add(buffer.pos[j].x_offset);
    buffer.charge(i.abs_diff(j));
    if !buffer.successful {
        return;
    }
    let offset = i64::from(buffer.pos[i].x_offset) + pen[j] - pen[i];
    buffer.pos[i].x_offset = offset.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::buffer::gprops;

    fn glyph(props: u16, lig_props: u8) -> GlyphInfo {
        let mut info = GlyphInfo::new(0x41, 0);
        info.glyph_props = props;
        info.lig_props = lig_props;
        info
    }

    #[test]
    fn later_pieces_of_a_multiple_substitution_take_no_marks() {
        let piece = |component: u8| glyph(gprops::MULTIPLIED, component);
        let mark = |lig_props: u8| glyph(gprops::MARK, lig_props);
        // The second piece after the first does not take marks; after a
        // mark of its own sequence it does.
        assert!(accept_base(&[piece(0), piece(1)], 0));
        assert!(!accept_base(&[piece(0), piece(1)], 1));
        assert!(accept_base(&[piece(0), mark(0), piece(1)], 2));
        // A mark of ligature 1, which took the first piece, leaves the
        // second piece to be skipped; right after the ligature the piece
        // takes the marks.
        let ligature = glyph(gprops::LIGATURE | gprops::LIGATED, 1 << 5 | 0x10 | 2);
        assert!(!accept_base(&[ligature, mark(1 << 5 | 1), piece(1)], 2));
        assert!(accept_base(&[ligature, piece(1)], 1));
        // Mark-to-ligature skips every later piece, and only those.
        assert!(accept_ligature(&[piece(0), piece(1)], 0));
        assert!(!accept_ligature(&[piece(0), piece(1)], 1));
        assert!(!accept_ligature(&[piece(0), mark(0), piece(1)], 2));
        assert!(!accept_ligature(&[ligature, piece(1)], 1));
        assert!(accept_ligature(&[ligature], 0));
    }
}
