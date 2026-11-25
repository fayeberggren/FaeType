//! The Arabic shaper (`docs/design.md`, Shaping), for Arabic and Syriac:
//! each character's joining form ([`joining`](super::joining)) enables
//! its `isol`, `init`, `medi`, `fina`, `med2`, `fin2`, or `fin3` feature,
//! which the plan applies in the stages Microsoft's Arabic and Syriac
//! specifications order, as HarfBuzz's `hb-ot-shaper-arabic.cc` does.

use super::buffer::Buffer;
use super::joining::{self, Class};
use super::plan::Plan;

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::buffer::{Direction, GlyphInfo};
    use crate::shape::unicode::set_props;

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
