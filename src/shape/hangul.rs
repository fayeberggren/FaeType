//! The Hangul shaper (`docs/design.md`, Shaping): jamo composition
//! and decomposition by font coverage, tone marks moved before their
//! syllable, and the `ljmo`, `vjmo`, and `tjmo` features on the jamo of
//! syllables the font cannot compose, as HarfBuzz's
//! `hb-ot-shaper-hangul.cc` does.

use crate::face::{FaceInstance, Scratch};

use super::buffer::Buffer;
use super::normalize::nominal;
use super::plan::Plan;
use super::unicode;

const L_BASE: u32 = 0x1100;
const V_BASE: u32 = 0x1161;
const T_BASE: u32 = 0x11A7;
const L_COUNT: u32 = 19;
const V_COUNT: u32 = 21;
const T_COUNT: u32 = 28;
const S_BASE: u32 = 0xAC00;
const N_COUNT: u32 = V_COUNT * T_COUNT;
const S_COUNT: u32 = L_COUNT * N_COUNT;

const DOTTED_CIRCLE: u32 = 0x25CC;

/// The jamo feature kinds a glyph's `shaper` field holds.
pub const LJMO: u8 = 1;
pub const VJMO: u8 = 2;
pub const TJMO: u8 = 3;

fn is_combining_l(u: u32) -> bool {
    (L_BASE..L_BASE + L_COUNT).contains(&u)
}

fn is_combining_v(u: u32) -> bool {
    (V_BASE..V_BASE + V_COUNT).contains(&u)
}

fn is_combining_t(u: u32) -> bool {
    (T_BASE + 1..T_BASE + T_COUNT).contains(&u)
}

fn is_combined_s(u: u32) -> bool {
    (S_BASE..S_BASE + S_COUNT).contains(&u)
}

fn is_l(u: u32) -> bool {
    (0x1100..=0x115F).contains(&u) || (0xA960..=0xA97C).contains(&u)
}

fn is_v(u: u32) -> bool {
    (0x1160..=0x11A7).contains(&u) || (0xD7B0..=0xD7C6).contains(&u)
}

fn is_t(u: u32) -> bool {
    (0x11A8..=0x11FF).contains(&u) || (0xD7CB..=0xD7FB).contains(&u)
}

fn is_tone(u: u32) -> bool {
    (0x302E..=0x302F).contains(&u)
}

/// Composes and decomposes the run's syllables by what the font covers,
/// before normalization, and gives a tone mark after neither a syllable
/// nor a dotted circle a dotted circle of its own. O(n).
pub fn preprocess(instance: &FaceInstance, scratch: &mut Scratch, buffer: &mut Buffer) {
    let face = instance.face();
    let has = |u: u32| nominal(face, u).is_some();
    let zero_width = |scratch: &mut Scratch, u: u32| {
        nominal(face, u).is_some_and(|glyph| instance.advance(glyph, scratch) == 0.0)
    };
    buffer.clear_output();
    // The extent of the syllable last output, in the output.
    let (mut start, mut end) = (0usize, 0usize);
    let count = buffer.len();
    buffer.idx = 0;
    while buffer.idx < count && buffer.successful {
        let u = buffer.cur().codepoint;
        if is_tone(u) {
            if start < end && end == buffer.out_len {
                // A tone mark after a syllable moves before it.
                buffer.unsafe_to_break_from_outbuffer(start, buffer.idx);
                buffer.next_glyph();
                if !zero_width(scratch, u) {
                    buffer.merge_out_clusters(start, end + 1);
                    let out = buffer.out_info_mut();
                    out[start..=end].rotate_right(1);
                }
            } else if has(DOTTED_CIRCLE) {
                let (chars, after) = if zero_width(scratch, u) {
                    ([DOTTED_CIRCLE, u], 2)
                } else {
                    ([u, DOTTED_CIRCLE], 1)
                };
                buffer.replace_chars(1, &chars);
                if !buffer.successful {
                    break;
                }
                // The circle copied the mark's properties.
                let mut flags = buffer.scratch;
                let circle = buffer.out_len - after;
                unicode::set_props(&mut buffer.out_info_mut()[circle], &mut flags);
                buffer.scratch = flags;
            } else {
                buffer.next_glyph();
            }
            start = buffer.out_len;
            end = buffer.out_len;
            continue;
        }
        start = buffer.out_len;
        if is_l(u) && buffer.idx + 1 < count {
            let l = u;
            let v = buffer.info[buffer.idx + 1].codepoint;
            if is_v(v) {
                let mut t = 0;
                let mut tindex = 0;
                if buffer.idx + 2 < count {
                    t = buffer.info[buffer.idx + 2].codepoint;
                    if is_t(t) {
                        tindex = t - T_BASE;
                    } else {
                        t = 0;
                    }
                }
                let length = if t != 0 { 3 } else { 2 };
                buffer.unsafe_to_break(buffer.idx, buffer.idx + length);
                if is_combining_l(l) && is_combining_v(v) && (t == 0 || is_combining_t(t)) {
                    let s = S_BASE + (l - L_BASE) * N_COUNT + (v - V_BASE) * T_COUNT + tindex;
                    if has(s) {
                        buffer.replace_chars(length, &[s]);
                        end = start + 1;
                        continue;
                    }
                }
                buffer.cur_mut().shaper = LJMO;
                buffer.next_glyph();
                buffer.cur_mut().shaper = VJMO;
                buffer.next_glyph();
                if t != 0 {
                    buffer.cur_mut().shaper = TJMO;
                    buffer.next_glyph();
                    end = start + 3;
                } else {
                    end = start + 2;
                }
                if !buffer.successful {
                    break;
                }
                buffer.merge_out_clusters(start, end);
                continue;
            }
        } else if is_combined_s(u) {
            let s = u;
            let has_glyph = has(s);
            let lindex = (s - S_BASE) / N_COUNT;
            let nindex = (s - S_BASE) % N_COUNT;
            let vindex = nindex / T_COUNT;
            let tindex = nindex % T_COUNT;
            let next = (buffer.idx + 1 < count).then(|| buffer.info[buffer.idx + 1].codepoint);
            if tindex == 0 && next.is_some_and(is_combining_t) {
                let new_s = s + next.expect("checked") - T_BASE;
                if has(new_s) {
                    buffer.replace_chars(2, &[new_s]);
                    end = start + 1;
                    continue;
                }
                buffer.unsafe_to_break(buffer.idx, buffer.idx + 2);
            }
            if !has_glyph || (tindex == 0 && next.is_some_and(is_t)) {
                let decomposed = [L_BASE + lindex, V_BASE + vindex, T_BASE + tindex];
                if has(decomposed[0]) && has(decomposed[1]) && (tindex == 0 || has(decomposed[2])) {
                    let mut length = if tindex != 0 { 3 } else { 2 };
                    buffer.replace_chars(1, &decomposed[..length]);
                    if has_glyph && tindex == 0 {
                        buffer.next_glyph();
                        length += 1;
                    }
                    if !buffer.successful {
                        break;
                    }
                    end = start + length;
                    let out = buffer.out_info_mut();
                    out[start].shaper = LJMO;
                    out[start + 1].shaper = VJMO;
                    if start + 2 < end {
                        out[start + 2].shaper = TJMO;
                    }
                    buffer.merge_out_clusters(start, end);
                    continue;
                } else if tindex == 0 && next.is_some_and(is_t) {
                    buffer.unsafe_to_break(buffer.idx, buffer.idx + 2);
                }
            }
            if has_glyph {
                end = start + 1;
            }
        } else if u == DOTTED_CIRCLE {
            // Already a base for a tone mark.
            end = start + 1;
        }
        buffer.next_glyph();
    }
    buffer.sync();
}

/// Enables each jamo's feature, and disables `calt` on jamo. O(n).
pub fn setup_masks(plan: &Plan, buffer: &mut Buffer) {
    for info in &mut buffer.info {
        info.mask |= plan.jamo_masks[usize::from(info.shaper)];
        let u = info.codepoint;
        if is_l(u) || is_v(u) || is_t(u) {
            info.mask &= !plan.calt_mask;
        }
        info.shaper = 0;
    }
}
