//! Shaping's normalization (`docs/design.md`, Shaping, step 1), as
//! HarfBuzz's `hb-ot-shape-normalize.cc` does it: decompose each
//! character to the shortest form the font covers, reorder marks by
//! modified combining class (and, for the Arabic shaper, modifier
//! combining marks to the front; for the Hebrew shaper, a meteg or below
//! mark between a patah or qamats and the sheva or hiriq after it), and
//! recompose a mark with its starter where
//! the font has the composite (for the Hebrew shaper without `mark`
//! positioning, also into presentation forms); then map each character to its glyph, a
//! variation sequence through `cmap` format 14. Spaces the font lacks take
//! the space glyph with a width fallback, and U+2011 takes U+2010's
//! glyph. The Indic shaper decomposes fully wherever the font has the
//! parts, keeps a few letters whole, and never recomposes a split vowel
//! sign; the Universal Shaping Engine decomposes and recomposes so too,
//! keeping no letter whole.

use crate::face::Face;
use crate::tables::cmap::Variant;
use crate::unicode::normalize;

use super::arabic;
use super::buffer::{Buffer, GlyphInfo, scratch, uflag};
use super::hebrew;
use super::indic;
use super::khmer;
use super::plan::{Normalization, Plan, Shaper};
use super::unicode;
use super::universal;

/// The longest run of marks that is reordered, as HarfBuzz's
/// `HB_OT_SHAPE_MAX_COMBINING_MARKS`.
const MAX_COMBINING_MARKS: usize = 32;

/// The nominal glyph of `codepoint`, kept in the face's cache. O(log s),
/// O(1) when the cache holds it.
pub fn nominal(face: &Face, codepoint: u32) -> Option<u16> {
    let c = char::from_u32(codepoint)?;
    face.layout().found.glyph(c, || face.cmap_glyph(c))
}

/// The glyph of `codepoint` followed by variation selector `selector`.
/// O(log s).
fn variation(face: &Face, codepoint: u32, selector: u32) -> Option<u16> {
    let (c, s) = (char::from_u32(codepoint)?, char::from_u32(selector)?);
    match face.variant(c, s) {
        Variant::Glyph(glyph) => Some(glyph),
        Variant::Default => face.cmap_glyph(c),
        Variant::NotFound => None,
    }
}

/// Outputs `codepoint` with `glyph`, a copy of the current glyph with
/// fresh Unicode properties.
fn output_char(buffer: &mut Buffer, codepoint: u32, glyph: u16) {
    let mut info = *buffer.cur();
    info.codepoint = codepoint;
    info.glyph = glyph;
    unicode::set_props(&mut info, &mut buffer.scratch);
    buffer.output_info(info);
}

fn next_char(buffer: &mut Buffer, glyph: u16) {
    buffer.cur_mut().glyph = glyph;
    buffer.next_glyph();
}

/// Decomposes `ab` one step at a time, outputting the shortest (when
/// `shortest`) or the fullest decomposition the font covers; the number
/// of characters output, 0 when none is. The Indic shaper keeps the
/// letters [`indic::keeps_whole`] names whole, and the Khmer shaper
/// splits the vowels [`khmer::decompose`] names. O(decomposition depth).
fn decompose(face: &Face, buffer: &mut Buffer, shaper: Shaper, shortest: bool, ab: u32) -> usize {
    if shaper == Shaper::Indic && indic::keeps_whole(ab) {
        return 0;
    }
    let split = match shaper {
        Shaper::Khmer => khmer::decompose(ab),
        _ => None,
    };
    let Some((a, b)) = split.or_else(|| {
        let (a, b) = char::from_u32(ab).and_then(normalize::decompose_once)?;
        Some((a as u32, b.map(|b| b as u32)))
    }) else {
        return 0;
    };
    let b_glyph = match b {
        Some(b) => match nominal(face, b) {
            Some(glyph) => Some(glyph),
            None => return 0,
        },
        None => None,
    };
    let a_glyph = nominal(face, a);
    let output_pair = |buffer: &mut Buffer, a_glyph: u16| {
        output_char(buffer, a, a_glyph);
        match (b, b_glyph) {
            (Some(b), Some(glyph)) => {
                output_char(buffer, b, glyph);
                2
            }
            _ => 1,
        }
    };
    if shortest {
        if let Some(glyph) = a_glyph {
            return output_pair(buffer, glyph);
        }
    }
    let inner = decompose(face, buffer, shaper, shortest, a);
    if inner > 0 {
        if let (Some(b), Some(glyph)) = (b, b_glyph) {
            output_char(buffer, b, glyph);
            return inner + 1;
        }
        return inner;
    }
    match a_glyph {
        Some(glyph) => output_pair(buffer, glyph),
        None => 0,
    }
}

/// Decomposes the current character, or maps it as it is. O(depth).
fn decompose_current(face: &Face, buffer: &mut Buffer, shaper: Shaper, shortest: bool) {
    let u = buffer.cur().codepoint;
    let glyph = nominal(face, u);
    if shortest {
        if let Some(glyph) = glyph {
            next_char(buffer, glyph);
            return;
        }
    }
    if decompose(face, buffer, shaper, shortest, u) > 0 {
        buffer.skip_glyph();
        return;
    }
    if let Some(glyph) = glyph {
        next_char(buffer, glyph);
        return;
    }
    if buffer.cur().category == crate::unicode::props::GeneralCategory::Zs {
        let kind = unicode::space_fallback(u);
        if kind != 0 {
            if let Some(space) = nominal(face, 0x20) {
                buffer.cur_mut().combining = kind;
                next_char(buffer, space);
                buffer.scratch |= scratch::HAS_SPACE_FALLBACK;
                return;
            }
        }
    }
    if u == 0x2011 {
        if let Some(hyphen) = nominal(face, 0x2010) {
            next_char(buffer, hyphen);
            return;
        }
    }
    next_char(buffer, 0);
}

/// Maps a cluster with a variation selector without normalizing it: a
/// base and selector the font maps together become the variant's glyph,
/// otherwise both pass on to `GSUB`. O(cluster).
fn variation_selector_cluster(face: &Face, buffer: &mut Buffer, end: usize) {
    let set = |buffer: &mut Buffer| {
        let glyph = nominal(face, buffer.cur().codepoint).unwrap_or(0);
        buffer.cur_mut().glyph = glyph;
    };
    while buffer.idx + 1 < end && buffer.successful {
        let next = buffer.info[buffer.idx + 1].codepoint;
        if unicode::is_variation_selector(next) {
            let base = buffer.cur().codepoint;
            if let Some(glyph) = variation(face, base, next) {
                // The pair becomes the base, with the variant's glyph.
                buffer.cur_mut().glyph = glyph;
                buffer.replace_chars(2, &[base]);
            } else {
                set(buffer);
                buffer.next_glyph();
                buffer.scratch |= scratch::HAS_VARIATION_SELECTOR_FALLBACK;
                let cur = buffer.cur_mut();
                cur.category = crate::unicode::props::GeneralCategory::Cf;
                cur.uflags |= uflag::VARIATION_SELECTOR;
                set(buffer);
                buffer.next_glyph();
            }
            while buffer.idx < end
                && buffer.successful
                && unicode::is_variation_selector(buffer.cur().codepoint)
            {
                set(buffer);
                buffer.next_glyph();
            }
        } else {
            set(buffer);
            buffer.next_glyph();
        }
    }
    if buffer.idx < end {
        set(buffer);
        buffer.next_glyph();
    }
}

/// Normalizes the run and maps its characters to glyphs, as `plan`'s
/// shaper asks: in its mode, with its mark reordering. O(n + Σ mark runs²),
/// each run at most 32 long, and O(log s) for the s segments of `cmap` for
/// each character whose glyph the face's cache does not hold.
pub fn normalize(face: &Face, buffer: &mut Buffer, plan: &Plan) {
    if buffer.is_empty() {
        return;
    }
    let mode = plan.shaper.normalization();
    let always_short_circuit = mode == Normalization::None;
    let might_short_circuit = mode != Normalization::ComposedDiacriticsNoShortCircuit;

    // Decompose.
    let mut all_simple = true;
    buffer.clear_output();
    let count = buffer.len();
    buffer.idx = 0;
    loop {
        let mut end = buffer.idx + 1;
        while end < count && !buffer.info[end].is_mark_category() {
            end += 1;
        }
        if end < count {
            // Leave one base for the marks to cluster with.
            end -= 1;
        }
        if might_short_circuit {
            while buffer.idx < end {
                match nominal(face, buffer.cur().codepoint) {
                    Some(glyph) => next_char(buffer, glyph),
                    None => break,
                }
            }
        }
        while buffer.idx < end && buffer.successful {
            decompose_current(face, buffer, plan.shaper, might_short_circuit);
        }
        if buffer.idx == count || !buffer.successful {
            break;
        }
        all_simple = false;
        let mut end = buffer.idx + 1;
        while end < count && buffer.info[end].is_mark_category() {
            end += 1;
        }
        if (buffer.idx..end).any(|i| unicode::is_variation_selector(buffer.info[i].codepoint)) {
            variation_selector_cluster(face, buffer, end);
        } else {
            while buffer.idx < end && buffer.successful {
                decompose_current(face, buffer, plan.shaper, always_short_circuit);
            }
        }
        if buffer.idx >= count || !buffer.successful {
            break;
        }
    }
    if buffer.successful && buffer.out_len != count {
        // A letter's decomposition may hold marks where the text has none.
        all_simple = false;
    }
    buffer.sync();

    // Reorder marks.
    if !all_simple {
        let count = buffer.len();
        let mut i = 0;
        while i < count {
            if buffer.info[i].combining_class() == 0 {
                i += 1;
                continue;
            }
            let mut end = i + 1;
            while end < count && buffer.info[end].combining_class() != 0 {
                end += 1;
            }
            if end - i <= MAX_COMBINING_MARKS {
                buffer.sort(i, end, GlyphInfo::combining_class);
                match plan.shaper {
                    Shaper::Arabic => arabic::reorder_marks(buffer, i, end),
                    Shaper::Hebrew => hebrew::reorder_marks(buffer, i, end),
                    _ => {}
                }
            }
            i = end;
        }
    }
    if buffer.scratch & scratch::HAS_CGJ != 0 {
        // A CGJ that blocked no reordering becomes skippable.
        let count = buffer.len();
        for i in 1..count.saturating_sub(1) {
            let info = &buffer.info;
            if info[i].codepoint == 0x034F
                && (info[i + 1].combining_class() == 0
                    || info[i - 1].combining_class() <= info[i + 1].combining_class())
            {
                buffer.info[i].uflags &= !uflag::HIDDEN;
            }
        }
    }

    // Recompose.
    if all_simple || !buffer.successful || mode == Normalization::None {
        return;
    }
    buffer.clear_output();
    let count = buffer.len();
    let mut starter = 0;
    buffer.next_glyph();
    while buffer.idx < count {
        let cur = *buffer.cur();
        if cur.is_mark_category() {
            let out_len = buffer.out_len;
            let blocked = !(starter == out_len - 1
                || buffer
                    .prev()
                    .is_some_and(|p| p.combining_class() < cur.combining_class()));
            let starter_info = buffer.out_info()[starter];
            let starter_char = starter_info.codepoint;
            let composed = (!blocked)
                .then(|| {
                    match plan.shaper {
                        Shaper::Indic => return indic::compose(&starter_info, cur.codepoint),
                        Shaper::Universal => {
                            return universal::compose(&starter_info, cur.codepoint);
                        }
                        _ => {}
                    }
                    let (a, b) = (
                        char::from_u32(starter_char)?,
                        char::from_u32(cur.codepoint)?,
                    );
                    normalize::compose(a, b).map(|c| c as u32).or_else(|| {
                        (plan.shaper == Shaper::Hebrew && !plan.has_gpos_mark)
                            .then(|| hebrew::compose(starter_char, cur.codepoint))
                            .flatten()
                    })
                })
                .flatten();
            if let Some(composed) = composed {
                if let Some(glyph) = nominal(face, composed) {
                    buffer.next_glyph();
                    let out_len = buffer.out_len;
                    buffer.merge_out_clusters(starter, out_len);
                    buffer.out_len -= 1;
                    let mut scratch_flags = buffer.scratch;
                    let first = &mut buffer.out_info_mut()[starter];
                    first.codepoint = composed;
                    first.glyph = glyph;
                    unicode::set_props(first, &mut scratch_flags);
                    buffer.scratch = scratch_flags;
                    continue;
                }
            }
        }
        buffer.next_glyph();
        if buffer.prev().is_some_and(|p| p.combining_class() == 0) {
            starter = buffer.out_len - 1;
        }
    }
    buffer.sync();
}
