//! The Arabic shaper (`docs/design.md`, Shaping), for Arabic and Syriac:
//! each character's joining form ([`joining`]) enables
//! its `isol`, `init`, `medi`, `fina`, `med2`, `fin2`, or `fin3` feature,
//! which the plan applies in the stages Microsoft's Arabic and Syriac
//! specifications order, as HarfBuzz's `hb-ot-shaper-arabic.cc` does;
//! modifier combining marks move to the front of their mark sequences;
//! and the glyphs `stch` decomposes a stretching mark into, such as the
//! Syriac Abbreviation Mark's, repeat over the text they enclose.

use std::ops::Range;

use crate::unicode::props::GeneralCategory;

use super::buffer::{Buffer, GlyphInfo, scratch};
use super::fallback::ShapeFont;
use super::joining::{self, Class};
use super::plan::Plan;

/// The `shaper` values of the glyphs `stch` decomposed into, after the
/// joining forms: the odd-numbered glyphs of the decomposition, fixed
/// points, and the even-numbered ones, which repeat.
const STCH_FIXED: u8 = 8;
const STCH_REPEATING: u8 = 9;

/// Sets each glyph's joining form, with `before` and `after` the joining
/// neighbours beyond the run, and enables the form's feature. O(n).
pub fn setup_masks(plan: &Plan, buffer: &mut Buffer, before: Option<Class>, after: Option<Class>) {
    joining::assign(buffer, before, after);
    for info in &mut buffer.info {
        info.mask |= plan.form_masks[usize::from(info.shaper)];
    }
}

/// The modifier combining marks (`PropList.txt`'s
/// `Modifier_Combining_Mark`, Unicode 18), which modify the letter they
/// follow and so draw nearest to it (UTR #53).
const MODIFIER_COMBINING_MARKS: [u32; 17] = [
    0x0654, 0x0655, 0x0658, 0x06DC, 0x06E3, 0x06E7, 0x06E8, 0x08CA, 0x08CB, 0x08CD, 0x08CE, 0x08CF,
    0x08D3, 0x08F3, 0x10EF4, 0x10EF6, 0x10EF9,
];

/// The combining classes moved modifier combining marks take, so the
/// marks stay sorted: the modified classes of Hebrew's classes 22 and 26,
/// which sort before every Arabic class and which fallback positioning
/// places below and above.
const MOVED_BELOW: u8 = 25;
const MOVED_ABOVE: u8 = 26;

/// Reorders the marks `start..end`, already sorted by combining class,
/// as UTR #53's AMTRA does: the modifier combining marks that begin the
/// marks of class 220, then those that begin the marks of class 230, move
/// to the front of the sequence, merging the clusters they cross. Shadda
/// already sorts first among the other Arabic marks by its modified
/// class. O(end − start).
pub fn reorder_marks(buffer: &mut Buffer, start: usize, end: usize) {
    let mut front = start;
    let mut i = start;
    for (class, moved) in [(220, MOVED_BELOW), (230, MOVED_ABOVE)] {
        while i < end && buffer.info[i].combining_class() < class {
            i += 1;
        }
        if i == end || buffer.info[i].combining_class() != class {
            continue;
        }
        let mut j = i;
        while j < end
            && buffer.info[j].combining_class() == class
            && MODIFIER_COMBINING_MARKS.contains(&buffer.info[j].codepoint)
        {
            j += 1;
        }
        if j == i {
            continue;
        }
        buffer.merge_clusters(front, j);
        buffer.info[front..j].rotate_right(j - i);
        for info in &mut buffer.info[front..front + (j - i)] {
            info.combining = moved;
        }
        front += j - i;
        i = j;
    }
}

/// Records the glyphs that multiple substitutions made up to `stch`'s
/// stage, `stch`'s decompositions among them: the first of each
/// decomposition and every other one after it are fixed, the others
/// repeat (the OpenType feature registry's `stch`). O(n).
pub fn record_stch(buffer: &mut Buffer) {
    for info in &mut buffer.info {
        if info.multiplied() {
            info.shaper = if info.lig_comp() % 2 == 1 {
                STCH_REPEATING
            } else {
                STCH_FIXED
            };
            buffer.scratch |= scratch::HAS_STCH;
        }
    }
}

fn is_tile(info: &GlyphInfo) -> bool {
    matches!(info.shaper, STCH_FIXED | STCH_REPEATING)
}

/// Whether a stretching mark encloses a glyph: a letter other than those
/// with case, which are of other scripts, a mark, number, or symbol,
/// unassigned or private use, or a default-ignorable, as HarfBuzz takes
/// the characters of a word.
fn is_enclosed(info: &GlyphInfo) -> bool {
    use GeneralCategory::*;
    info.is_default_ignorable()
        || matches!(
            info.category,
            Cn | Co | Lm | Lo | Mc | Me | Mn | Nd | Nl | No | Sc | Sk | Sm | So
        )
}

/// The most glyphs one decomposition stretches to, its own among them,
/// as HarfBuzz's `STCH_MAX_GLYPHS`.
const MAX_STRETCH: usize = 256;

/// How one decomposition stretches.
struct Stretch {
    /// The decomposition's glyphs, and the end of the text it encloses.
    tiles: Range<usize>,
    enclosed_end: usize,
    /// The repeating glyphs, and how they fit, from [`fit`].
    repeating: i64,
    copies: i64,
    overlap: i64,
    lead: i64,
}

/// How a decomposition fits `total` units of enclosed text, with fixed
/// glyphs `fixed_width` wide and `repeating` repeating glyphs
/// `repeating_width` wide together, as HarfBuzz fits it: the copies each
/// repeating glyph gets beyond its own, as many as fill the text less the
/// fixed glyphs, and one more when that leaves a gap; how far each copy
/// after a glyph's first overlaps the one before, to close the gap's
/// excess; and the lead, whose half the first glyph starts before the
/// text, centring the glyphs over it: how much wider than the text they
/// are, or, where none can fill it, the text less the fixed glyphs. O(1).
fn fit(total: i64, fixed_width: i64, repeating_width: i64, repeating: i64) -> (i64, i64, i64) {
    let remaining = total - fixed_width;
    let mut copies = 0;
    if remaining > repeating_width && repeating_width > 0 {
        copies = remaining / repeating_width - 1;
    }
    let shortfall = remaining - repeating_width * (copies + 1);
    if shortfall <= 0 {
        return (copies, 0, -shortfall);
    }
    if repeating > 0 {
        copies += 1;
        let excess = (copies + 1) * repeating_width - remaining;
        if excess > 0 {
            return (copies, excess / (copies * repeating), 0);
        }
    }
    (copies, 0, remaining)
}

/// Measures the decomposition at `tiles` against the glyphs after it
/// that it encloses, and [`fit`]s it to them, within [`MAX_STRETCH`]
/// glyphs. O(tiles + enclosed glyphs).
fn measure(font: &mut ShapeFont, buffer: &Buffer, tiles: Range<usize>) -> Stretch {
    let (mut fixed_width, mut repeating_width, mut repeating) = (0i64, 0i64, 0i64);
    for info in &buffer.info[tiles.clone()] {
        let width = i64::from(font.advance(info.glyph));
        if info.shaper == STCH_FIXED {
            fixed_width += width;
        } else {
            repeating_width += width;
            repeating += 1;
        }
    }
    let mut enclosed_end = tiles.end;
    let mut total = 0i64;
    while enclosed_end < buffer.len()
        && !is_tile(&buffer.info[enclosed_end])
        && is_enclosed(&buffer.info[enclosed_end])
    {
        total += i64::from(buffer.pos[enclosed_end].x_advance);
        enclosed_end += 1;
    }
    let (copies, overlap, lead) = fit(total, fixed_width, repeating_width, repeating);
    let spare = MAX_STRETCH.saturating_sub(tiles.len()) as i64;
    let copies = copies.min(spare / repeating.max(1));
    Stretch {
        tiles,
        enclosed_end,
        repeating,
        copies,
        overlap,
        lead,
    }
}

/// Stretches each decomposition `stch` made over the glyphs after it in
/// logical order that it encloses: its glyphs keep their place, without
/// advances, offset across the enclosed text, each repeating glyph
/// repeated to fill it, as HarfBuzz positions them, rather than moving
/// the last glyph after the text as the feature registry describes. A
/// run that would outgrow the buffer's glyph limit is left as it is.
/// O(n + glyphs added).
pub fn stretch(font: &mut ShapeFont, buffer: &mut Buffer) {
    if buffer.scratch & scratch::HAS_STCH == 0 {
        return;
    }
    let mut stretches = Vec::new();
    let mut added = 0i64;
    let mut i = 0;
    while i < buffer.len() {
        if !is_tile(&buffer.info[i]) {
            i += 1;
            continue;
        }
        let start = i;
        while i < buffer.len() && is_tile(&buffer.info[i]) {
            i += 1;
        }
        let stretch = measure(font, buffer, start..i);
        added = added.saturating_add(stretch.copies.saturating_mul(stretch.repeating));
        stretches.push(stretch);
    }
    let len = buffer.len() as i64;
    if len.saturating_add(added) > buffer.max_len as i64 {
        return;
    }
    for stretch in &stretches {
        buffer.unsafe_to_break(stretch.tiles.start, stretch.enclosed_end);
    }
    let backward = buffer.direction.is_backward();
    let capacity = (len + added) as usize;
    let (mut info, mut pos) = (Vec::with_capacity(capacity), Vec::with_capacity(capacity));
    let mut next = 0;
    for stretch in &stretches {
        info.extend_from_slice(&buffer.info[next..stretch.tiles.start]);
        pos.extend_from_slice(&buffer.pos[next..stretch.tiles.start]);
        let mut x_offset = if backward {
            stretch.lead / 2
        } else {
            -(stretch.lead / 2)
        };
        for k in stretch.tiles.clone() {
            let width = i64::from(font.advance(buffer.info[k].glyph));
            let repeat = if buffer.info[k].shaper == STCH_REPEATING {
                1 + stretch.copies
            } else {
                1
            };
            let mut tile = buffer.pos[k];
            tile.x_advance = 0;
            for n in 0..repeat {
                if backward {
                    x_offset -= width;
                    if n > 0 {
                        x_offset += stretch.overlap;
                    }
                }
                tile.x_offset = x_offset.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
                info.push(buffer.info[k]);
                pos.push(tile);
                if !backward {
                    x_offset += width;
                    if n > 0 {
                        x_offset -= stretch.overlap;
                    }
                }
            }
        }
        next = stretch.tiles.end;
    }
    info.extend_from_slice(&buffer.info[next..]);
    pos.extend_from_slice(&buffer.pos[next..]);
    buffer.info = info;
    buffer.pos = pos;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::buffer::{Direction, GlyphInfo};
    use crate::shape::unicode::set_props;
    use crate::test_data::not_run;

    fn marks(text: &[u32]) -> Buffer {
        let mut buffer = Buffer::new(text.len(), Direction::RightToLeft);
        let mut flags = 0;
        buffer.info = text
            .iter()
            .enumerate()
            .map(|(i, &c)| {
                let mut info = GlyphInfo::new(c, i as u32);
                set_props(&mut info, &mut flags);
                info
            })
            .collect();
        buffer
    }

    #[test]
    fn decompositions_fit_the_enclosed_text() {
        // The Syriac test font's decomposition: fixed glyphs 3 × 128,
        // repeating ones 2 × 79.
        // 1.004 units: 3 copies each, overlapping by 2 units.
        assert_eq!(fit(1004, 384, 158, 2), (3, 2, 0));
        // 858 units fit 2 copies each exactly.
        assert_eq!(fit(858, 384, 158, 2), (2, 0, 0));
        // Glyphs 542 units wide pass a text of 300 by 242, half of it on
        // each side.
        assert_eq!(fit(300, 384, 158, 2), (0, 0, 242));
        // Without repeating glyphs nothing repeats.
        assert_eq!(fit(1000, 384, 0, 0), (0, 0, 616));
    }

    #[test]
    fn a_stretching_mark_encloses_a_word() {
        // Beth, a mark, a number, ZWNJ, and a plus sign; no space, full
        // stop, or Latin letter.
        for (u, enclosed) in [
            (0x0712, true),
            (0x0732, true),
            (0x0661, true),
            (0x200C, true),
            (0x002B, true),
            (0x0020, false),
            (0x0701, false),
            (0x0041, false),
            (0x0061, false),
        ] {
            assert_eq!(is_enclosed(&marks(&[u]).info[0]), enclosed, "U+{u:04X}");
        }
    }

    #[test]
    fn the_modifier_combining_marks_are_the_ucds() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/target/data/ucd/PropList.txt");
        // The UCD is test data that `tools/fetch-data.sh` fetches.
        let Ok(text) = std::fs::read_to_string(path) else {
            not_run("modifier combining marks", "ucd/PropList.txt");
            return;
        };
        let mut marks = Vec::new();
        for line in text.lines() {
            let Some((range, property)) = line.split('#').next().and_then(|l| l.split_once(';'))
            else {
                continue;
            };
            if property.trim() != "Modifier_Combining_Mark" {
                continue;
            }
            let range = range.trim();
            let (first, last) = range.split_once("..").unwrap_or((range, range));
            let (first, last) = (
                u32::from_str_radix(first, 16).unwrap(),
                u32::from_str_radix(last, 16).unwrap(),
            );
            marks.extend(first..=last);
        }
        assert_eq!(marks, MODIFIER_COMBINING_MARKS);
    }

    #[test]
    fn modifier_combining_marks_move_to_the_front() {
        // Alef maksura, kasra (class 32), and the modifiers hamza below
        // (220), small high seen, and hamza above (both 230).
        let mut buffer = marks(&[0x649, 0x650, 0x655, 0x6DC, 0x654]);
        buffer.sort(1, 5, GlyphInfo::combining_class);
        reorder_marks(&mut buffer, 1, 5);
        let order: Vec<(u32, u8)> = buffer.info[1..]
            .iter()
            .map(|info| (info.codepoint, info.combining_class()))
            .collect();
        assert_eq!(order, [(0x655, 25), (0x6DC, 26), (0x654, 26), (0x650, 33)]);
        // The moves cross the marks' clusters, which merge.
        assert!(buffer.info[1..].iter().all(|info| info.cluster == 1));
    }
}
