//! Positioning without `GPOS` (`docs/design.md`, Shaping, step 5),
//! as HarfBuzz's `hb-ot-shape-fallback.cc` and `hb-kern.hh` do it: the
//! `kern` table's pairs, marks placed around their base by glyph extents
//! and combining classes, and the widths of space characters the font
//! draws with its space glyph.

use std::collections::HashMap;

use crate::face::{Advances, Extents, FaceInstance, Scratch};
use crate::tables::kern::Kern;
use crate::tables::layout::flag;
use crate::unicode::props::GeneralCategory;

use super::accel::APPLE;
use super::apply::{self, Matcher, State, Tables};
use super::buffer::{ATTACH_CURSIVE, Buffer, Direction, GlyphInfo, scratch};
use super::normalize::nominal;
use super::unicode;

/// Canonical combining classes the placement reads.
mod ccc {
    pub const ATTACHED_BELOW_LEFT: u8 = 200;
    pub const ATTACHED_BELOW: u8 = 202;
    pub const ATTACHED_ABOVE: u8 = 214;
    pub const ATTACHED_ABOVE_RIGHT: u8 = 216;
    pub const BELOW_LEFT: u8 = 218;
    pub const BELOW: u8 = 220;
    pub const BELOW_RIGHT: u8 = 222;
    pub const ABOVE_LEFT: u8 = 228;
    pub const ABOVE: u8 = 230;
    pub const ABOVE_RIGHT: u8 = 232;
    pub const DOUBLE_BELOW: u8 = 233;
    pub const DOUBLE_ABOVE: u8 = 234;
}

/// The placement class of a mark: its modified class, with Thai, Lao,
/// Hebrew, Arabic, Syriac, and Tibetan classes moved to where they draw.
fn recategorize(u: u32, class: u8) -> u8 {
    if class >= 200 {
        return class;
    }
    let mut class = class;
    if u & !0xFF == 0x0E00 {
        if class == 0 {
            class = match u {
                0x0E31 | 0x0E34..=0x0E37 | 0x0E47 | 0x0E4C..=0x0E4E => ccc::ABOVE_RIGHT,
                0x0EB1 | 0x0EB4..=0x0EB7 | 0x0EBB | 0x0ECC | 0x0ECD => ccc::ABOVE,
                0x0EBC => ccc::BELOW,
                _ => class,
            };
        } else if u == 0x0E3A {
            class = ccc::BELOW_RIGHT;
        }
    }
    match class {
        15..=25 => ccc::BELOW,
        13 => ccc::ATTACHED_ABOVE,
        10 => ccc::ABOVE_RIGHT,
        11 | 14 => ccc::ABOVE_LEFT,
        26 => ccc::ABOVE,
        12 => class,
        28 | 29 | 31 | 32 | 27 | 34 | 35 | 36 => ccc::ABOVE,
        30 | 33 => ccc::BELOW,
        3 => ccc::BELOW_RIGHT,
        107 => ccc::ABOVE_RIGHT,
        118 => ccc::BELOW,
        122 => ccc::ABOVE,
        129 => ccc::BELOW,
        132 => ccc::ABOVE,
        131 => ccc::BELOW,
        _ => class,
    }
}

/// Moves the classes of nonspacing marks to their placement classes,
/// before glyphs are mapped. O(n).
pub fn recategorize_marks(buffer: &mut Buffer) {
    for info in &mut buffer.info {
        if info.category == GeneralCategory::Mn {
            info.combining = recategorize(info.codepoint, info.combining_class());
        }
    }
}

/// Zeroes the advances of the nonspacing marks of `start..end`. O(range).
fn zero_mark_advances(buffer: &mut Buffer, start: usize, end: usize, adjust: bool) {
    for i in start..end {
        if buffer.info[i].category == GeneralCategory::Mn {
            let pos = &mut buffer.pos[i];
            if adjust {
                pos.x_offset = pos.x_offset.saturating_sub(pos.x_advance);
                pos.y_offset = pos.y_offset.saturating_sub(pos.y_advance);
            }
            pos.x_advance = 0;
            pos.y_advance = 0;
        }
    }
}

/// `value` as a position, the nearest one where it is out of range. O(1).
fn position(value: i64) -> i32 {
    value.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
}

/// Places mark `i` of class `class` against `base`, which grows by it.
/// O(1).
fn position_mark(
    buffer: &mut Buffer,
    base: &mut Extents,
    i: usize,
    class: u8,
    mark: Extents,
    upem: i32,
) {
    let y_gap = upem / 16;
    let direction = buffer.direction;
    let pos = &mut buffer.pos[i];
    pos.y_offset = 0;
    // Where the mark's box starts: at the base's left, over it, or at its
    // right.
    let (left, width) = (i64::from(base.x_bearing), i64::from(base.width));
    let mark_width = i64::from(mark.width);
    let x = match class {
        ccc::DOUBLE_BELOW | ccc::DOUBLE_ABOVE => match direction {
            Direction::LeftToRight => left + width - mark_width / 2,
            Direction::RightToLeft => left - mark_width / 2,
        },
        ccc::ATTACHED_BELOW_LEFT | ccc::BELOW_LEFT | ccc::ABOVE_LEFT => left,
        ccc::ATTACHED_ABOVE_RIGHT | ccc::BELOW_RIGHT | ccc::ABOVE_RIGHT => {
            left + width - mark_width
        }
        _ => left + (width - mark_width) / 2,
    };
    pos.x_offset = position(x - i64::from(mark.x_bearing));
    match class {
        ccc::DOUBLE_BELOW
        | ccc::BELOW_LEFT
        | ccc::BELOW
        | ccc::BELOW_RIGHT
        | ccc::ATTACHED_BELOW_LEFT
        | ccc::ATTACHED_BELOW => {
            if !matches!(class, ccc::ATTACHED_BELOW_LEFT | ccc::ATTACHED_BELOW) {
                base.height = base.height.saturating_sub(y_gap);
            }
            let bottom = i64::from(base.y_bearing) + i64::from(base.height);
            pos.y_offset = position(bottom - i64::from(mark.y_bearing));
            // Never shift up below marks.
            if (y_gap > 0) == (pos.y_offset > 0) {
                base.height = base.height.saturating_sub(pos.y_offset);
                pos.y_offset = 0;
            }
            base.height = base.height.saturating_add(mark.height);
        }
        ccc::DOUBLE_ABOVE
        | ccc::ABOVE_LEFT
        | ccc::ABOVE
        | ccc::ABOVE_RIGHT
        | ccc::ATTACHED_ABOVE
        | ccc::ATTACHED_ABOVE_RIGHT => {
            if !matches!(class, ccc::ATTACHED_ABOVE | ccc::ATTACHED_ABOVE_RIGHT) {
                base.y_bearing = base.y_bearing.saturating_add(y_gap);
                base.height = base.height.saturating_sub(y_gap);
            }
            let mark_bottom = i64::from(mark.y_bearing) + i64::from(mark.height);
            pos.y_offset = position(i64::from(base.y_bearing) - mark_bottom);
            // Don't shift down above marks too much.
            if (y_gap > 0) != (pos.y_offset > 0) {
                let correction = -(pos.y_offset / 2);
                base.y_bearing = base.y_bearing.saturating_add(correction);
                base.height = base.height.saturating_sub(correction);
                pos.y_offset = pos.y_offset.saturating_add(correction);
            }
            base.y_bearing = base.y_bearing.saturating_sub(mark.height);
            base.height = base.height.saturating_add(mark.height);
        }
        _ => {}
    }
}

/// The extents of the glyphs placed so far in a run, so that each glyph's
/// outline is measured once.
type GlyphExtents = HashMap<u16, Option<Extents>>;

/// Places the marks `base + 1..end` around `base`. O(range), and the
/// outline of each glyph `extents` does not hold.
fn position_around_base(
    font: &mut ShapeFont,
    extents: &mut GlyphExtents,
    buffer: &mut Buffer,
    base: usize,
    end: usize,
    adjust: bool,
) {
    buffer.unsafe_to_break(base, end);
    let base_glyph = buffer.info[base].glyph;
    let mut extents = |font: &mut ShapeFont, glyph: u16| {
        *(extents.entry(glyph)).or_insert_with(|| font.extents(glyph))
    };
    let Some(mut base_extents) = extents(font, base_glyph) else {
        zero_mark_advances(buffer, base + 1, end, adjust);
        return;
    };
    base_extents.y_bearing = (base_extents.y_bearing).saturating_add(buffer.pos[base].y_offset);
    // The advance from the base's own offset, not the ink, places marks
    // horizontally.
    base_extents.x_bearing = buffer.pos[base].x_offset;
    base_extents.width = font.advance(base_glyph);
    let lig_id = buffer.info[base].lig_id();
    let components = i32::from(buffer.info[base].lig_num_comps());
    let forward = !buffer.direction.is_backward();
    let (mut x_offset, mut y_offset) = if forward {
        (
            buffer.pos[base].x_advance.saturating_neg(),
            buffer.pos[base].y_advance.saturating_neg(),
        )
    } else {
        (0, 0)
    };
    let mut component_extents = base_extents;
    let mut last_component = -1;
    let mut last_class = 255u8;
    let mut cluster_extents = base_extents;
    for i in base + 1..end {
        let class = buffer.info[i].combining_class();
        if class != 0 {
            if components > 1 {
                let this_id = buffer.info[i].lig_id();
                let mut this_component = i32::from(buffer.info[i].lig_comp()) - 1;
                if lig_id == 0 || lig_id != this_id || this_component >= components {
                    this_component = components - 1;
                }
                if last_component != this_component {
                    last_component = this_component;
                    last_class = 255;
                    component_extents = base_extents;
                    // By the direction the run asked for, as HarfBuzz
                    // takes its plan's.
                    let slot = match font.direction {
                        Direction::LeftToRight => this_component,
                        Direction::RightToLeft => components - 1 - this_component,
                    };
                    component_extents.x_bearing = position(
                        i64::from(component_extents.x_bearing)
                            + i64::from(slot) * i64::from(component_extents.width)
                                / i64::from(components),
                    );
                    component_extents.width /= components;
                }
            }
            if last_class != class {
                last_class = class;
                cluster_extents = component_extents;
            }
            if let Some(mark) = extents(font, buffer.info[i].glyph) {
                position_mark(buffer, &mut cluster_extents, i, class, mark, font.upem);
            }
            let pos = &mut buffer.pos[i];
            pos.x_advance = 0;
            pos.y_advance = 0;
            pos.x_offset = pos.x_offset.saturating_add(x_offset);
            pos.y_offset = pos.y_offset.saturating_add(y_offset);
        } else if forward {
            x_offset = x_offset.saturating_sub(buffer.pos[i].x_advance);
            y_offset = y_offset.saturating_sub(buffer.pos[i].y_advance);
        } else {
            x_offset = x_offset.saturating_add(buffer.pos[i].x_advance);
            y_offset = y_offset.saturating_add(buffer.pos[i].y_advance);
        }
    }
}

/// Whether a glyph is a mark's own: a mark, or hidden or ignorable.
fn joins_cluster(info: &GlyphInfo) -> bool {
    info.is_mark_category() || info.is_hidden() || info.is_default_ignorable()
}

/// Places the marks of the cluster `start..end` around their bases.
/// O(range), and the outline of each glyph `extents` does not hold.
fn position_cluster(
    font: &mut ShapeFont,
    extents: &mut GlyphExtents,
    buffer: &mut Buffer,
    start: usize,
    end: usize,
    adjust: bool,
) {
    if end - start < 2 {
        return;
    }
    let mut i = start;
    while i < end {
        if !buffer.info[i].is_mark_category() {
            let mut j = i + 1;
            while j < end {
                let info = &buffer.info[j];
                if info.is_hidden() || info.is_default_ignorable() {
                    j += 1;
                    continue;
                }
                if !info.is_mark_category() {
                    break;
                }
                j += 1;
            }
            position_around_base(font, extents, buffer, i, j, adjust);
            i = j;
        } else {
            i += 1;
        }
    }
}

/// Places marks by glyph extents and combining classes, for a face
/// without `GPOS`. O(n + the outlines of its distinct glyphs).
pub fn mark_position(font: &mut ShapeFont, buffer: &mut Buffer, adjust: bool) {
    let mut extents = GlyphExtents::new();
    let count = buffer.len();
    let mut start = 0;
    for i in 1..count {
        if !joins_cluster(&buffer.info[i]) {
            position_cluster(font, &mut extents, buffer, start, i, adjust);
            start = i;
        }
    }
    position_cluster(font, &mut extents, buffer, start, count, adjust);
}

/// Sets the widths of space characters drawn with the space glyph.
/// O(n).
pub fn spaces(font: &mut ShapeFont, buffer: &mut Buffer) {
    let upem = font.upem;
    for i in 0..buffer.len() {
        let info = buffer.info[i];
        if info.category != GeneralCategory::Zs || info.ligated() {
            continue;
        }
        let kind = info.combining;
        let advance = match kind {
            1..=6 | 16 => Some((upem + i32::from(kind) / 2) / i32::from(kind)),
            unicode::EM_4_18 => Some(upem * 4 / 18),
            unicode::FIGURE => ('0'..='9')
                .find_map(|digit| nominal(font.instance.face(), digit as u32))
                .map(|glyph| font.advance(glyph)),
            unicode::PUNCTUATION => nominal(font.instance.face(), '.' as u32)
                .or_else(|| nominal(font.instance.face(), ',' as u32))
                .map(|glyph| font.advance(glyph)),
            unicode::NARROW => Some(buffer.pos[i].x_advance / 2),
            _ => None,
        };
        if let Some(advance) = advance {
            buffer.pos[i].x_advance = advance;
        }
    }
}

/// The cross-stream value that puts the second glyph of a pair and those
/// after it back on the line (Apple's `kern`, the coverage flags).
const CROSS_STREAM_RESET: i32 = -0x8000;

/// Applies the `kern` table's horizontal pair subtables to the glyphs
/// with `mask`, half of each pair's kerning on each side; cross-stream
/// subtables, left out for a run `GPOS` positions too, offset the second
/// glyph and those after it across the line, up to one the table resets.
/// O(subtables × (n + pairs of glyphs the face's cache does not hold × log
/// pairs)), for at most 1.024 subtables ([`Kern::parse`]).
pub fn kern(t: &Tables, kern: &Kern, buffer: &mut Buffer, mask: u32, beside_gpos: bool) {
    if mask == 0 {
        return;
    }
    let reverse = buffer.direction.is_backward();
    let mut seen_cross_stream = false;
    let mut reversed = false;
    // Nothing of the matcher changes from one glyph or subtable to the next.
    let matcher = {
        let state = State {
            lookup_mask: mask,
            lookup_props: u32::from(flag::IGNORE_MARKS),
            ..State::default()
        };
        let context = apply::Context {
            t: Tables { ..*t },
            s: state,
            buffer,
        };
        Matcher::new(&context, false)
    };
    for (index, subtable) in (0..).zip(kern.subtables()) {
        if subtable.variation || !subtable.horizontal || !matches!(subtable.format, 0 | 2) {
            continue;
        }
        if subtable.cross_stream && beside_gpos {
            continue;
        }
        if !seen_cross_stream && subtable.cross_stream {
            seen_cross_stream = true;
            // Chain every glyph to the one before, so offsets carry.
            let backward = buffer.direction.is_backward();
            for pos in &mut buffer.pos {
                pos.attach_type = ATTACH_CURSIVE;
                pos.attach_chain = if backward { 1 } else { -1 };
            }
        }
        if reverse != reversed {
            buffer.reverse();
            reversed = reverse;
        }
        let mut idx = 0;
        while idx < buffer.len() {
            if buffer.info[idx].mask & mask == 0 {
                idx += 1;
                continue;
            }
            let end = buffer.len();
            let j = match apply::next(t, buffer, &matcher, idx, end, None) {
                Ok(j) => j,
                Err(unsafe_to) => {
                    idx = unsafe_to;
                    continue;
                }
            };
            let (left, right) = (buffer.info[idx].glyph, buffer.info[j].glyph);
            let kerning = || u32::from(subtable.kerning(left, right) as u16);
            let value = t.found.pair(APPLE, index, left, right, kerning);
            let value = i32::from(value as u16 as i16);
            if value != 0 {
                if subtable.cross_stream && value == CROSS_STREAM_RESET {
                    let pos = &mut buffer.pos[j];
                    pos.attach_type = 0;
                    pos.attach_chain = 0;
                    pos.y_offset = 0;
                } else if subtable.cross_stream {
                    buffer.pos[j].y_offset = value;
                    buffer.scratch |= scratch::HAS_GPOS_ATTACHMENT;
                } else {
                    let first = value >> 1;
                    let second = value - first;
                    buffer.pos[idx].x_advance = buffer.pos[idx].x_advance.saturating_add(first);
                    buffer.pos[j].x_advance = buffer.pos[j].x_advance.saturating_add(second);
                    buffer.pos[j].x_offset = buffer.pos[j].x_offset.saturating_add(second);
                }
                buffer.unsafe_to_break(idx, j + 1);
            }
            idx = j;
        }
        if !buffer.successful {
            break;
        }
    }
    if reversed {
        buffer.reverse();
    }
    if seen_cross_stream && buffer.scratch & scratch::HAS_GPOS_ATTACHMENT != 0 {
        // An offset carries past its pair, to any glyph after it.
        buffer.all_unsafe_to_break();
    }
}

/// The face's metrics shaping reads, with the scratch they load
/// outlines in.
pub struct ShapeFont<'a> {
    pub instance: &'a FaceInstance,
    /// The instance's advances, found once for the run.
    pub(crate) advances: Advances<'a>,
    /// The direction the run asked for, before any native reversal.
    pub direction: Direction,
    pub scratch: Scratch,
    pub upem: i32,
}

impl ShapeFont<'_> {
    /// The advance of `glyph` in font units. O(as the instance's
    /// advance).
    pub fn advance(&mut self, glyph: u16) -> i32 {
        self.advances.get(glyph, &mut self.scratch) as i32
    }

    /// The extents of `glyph`. O(the outline's points).
    pub fn extents(&mut self, glyph: u16) -> Option<Extents> {
        self.instance.extents(glyph, &mut self.scratch)
    }
}
