//! `GSUB` subtables (`docs/design.md`, Shaping): single, multiple,
//! alternate, ligature, context, chained context, and reverse chained
//! single substitution, each applied at the buffer's current glyph as
//! HarfBuzz applies them. Extensions are resolved when the face's lookups
//! are prepared.

use crate::tables::layout::offset16;
use crate::tables::{Result, slice, u16_at};

use super::apply::{Context, MAX_CONTEXT, MAX_NESTING, Sequence, Tables, Values};
use super::buffer::{Buffer, gprops};
use super::plan::MAX_VALUE;

/// Applies subtable `data` of lookup type `kind` at the current glyph;
/// whether it applied. O(the subtable's work).
pub fn apply(context: &mut Context, kind: u16, data: &[u8]) -> Result<bool> {
    match kind {
        1 => single(context, data),
        2 => multiple(context, data),
        3 => alternate(context, data),
        4 => ligature(context, data),
        5 => context.context(data),
        6 => context.chain_context(data),
        8 => reverse_chain(context, data),
        _ => Ok(false),
    }
}

/// The coverage index of the current glyph in the coverage at offset 2.
/// O(log n).
fn covered(context: &Context, data: &[u8]) -> Result<Option<u16>> {
    let coverage = offset16(data, 2)?.unwrap_or(&[]);
    Ok(context.t.coverage(coverage, context.buffer.cur().glyph))
}

/// Type 1. O(log n).
fn single(context: &mut Context, data: &[u8]) -> Result<bool> {
    let Some(index) = covered(context, data)? else {
        return Ok(false);
    };
    let glyph = context.buffer.cur().glyph;
    let substitute = match u16_at(data, 0)? {
        1 => glyph.wrapping_add(u16_at(data, 4)?),
        2 => {
            if index >= u16_at(data, 4)? {
                return Ok(false);
            }
            u16_at(data, 6 + 2 * usize::from(index))?
        }
        _ => return Ok(false),
    };
    context.replace_glyph(substitute);
    Ok(true)
}

/// The array of 16-bit values at offset 2 of the subtable at offset
/// `2 + 2 × index` past `count_at` of `data`. O(1).
fn indexed_array(data: &[u8], count_at: usize, index: u16) -> Result<Option<&[u8]>> {
    if index >= u16_at(data, count_at)? {
        return Ok(None);
    }
    let Some(table) = offset16(data, count_at + 2 + 2 * usize::from(index))? else {
        return Ok(None);
    };
    let count = usize::from(u16_at(table, 0)?);
    slice(table, 2, 2 * count).map(Some)
}

/// Type 2: one glyph becomes its sequence, each piece a component of the
/// original; an empty sequence deletes the glyph, as Uniscribe allows.
/// O(sequence).
fn multiple(context: &mut Context, data: &[u8]) -> Result<bool> {
    if u16_at(data, 0)? != 1 {
        return Ok(false);
    }
    let Some(index) = covered(context, data)? else {
        return Ok(false);
    };
    let Some(sequence) = indexed_array(data, 4, index)? else {
        return Ok(false);
    };
    let glyphs: Vec<u16> = sequence
        .chunks_exact(2)
        .map(|pair| u16::from_be_bytes([pair[0], pair[1]]))
        .collect();
    match glyphs.len() {
        1 => context.replace_glyph(glyphs[0]),
        0 => context.buffer.delete_glyph(),
        _ => {
            let class = if context.buffer.cur().is_ligature() {
                gprops::BASE_GLYPH
            } else {
                0
            };
            let lig_id = context.buffer.cur().lig_id();
            for (i, &glyph) in glyphs.iter().enumerate() {
                // A glyph attached to a ligature keeps its component.
                if lig_id == 0 {
                    context.buffer.cur_mut().set_lig_props_for_mark(0, i as u8);
                }
                context.output_glyph_for_component(glyph, class);
            }
            context.buffer.skip_glyph();
        }
    }
    Ok(true)
}

/// Type 3: the alternate the feature's value names, or a random one
/// under `rand` at its largest value. O(1), or O(min(n, 255)) under `rand`
/// for a run of n glyphs, which it marks unsafe to break.
fn alternate(context: &mut Context, data: &[u8]) -> Result<bool> {
    if u16_at(data, 0)? != 1 {
        return Ok(false);
    }
    let Some(index) = covered(context, data)? else {
        return Ok(false);
    };
    let Some(alternates) = indexed_array(data, 4, index)? else {
        return Ok(false);
    };
    let count = (alternates.len() / 2) as u32;
    if count == 0 {
        return Ok(false);
    }
    let lookup_mask = context.s.lookup_mask;
    let shift = lookup_mask.trailing_zeros();
    let mut alt = (lookup_mask & context.buffer.cur().mask) >> shift;
    if alt == MAX_VALUE && context.s.random {
        let len = context.buffer.len();
        context.buffer.unsafe_to_break(0, len);
        alt = context.random_number() % count + 1;
    }
    if alt > count || alt == 0 {
        return Ok(false);
    }
    let glyph = u16_at(alternates, 2 * (alt as usize - 1))?;
    context.replace_glyph(glyph);
    Ok(true)
}

/// Type 4: the first ligature of the current glyph's set whose components
/// follow. The set is charged as one of rules is ([`Context::context`]).
/// O(ligatures × (components + skipped glyphs)).
fn ligature(context: &mut Context, data: &[u8]) -> Result<bool> {
    if u16_at(data, 0)? != 1 {
        return Ok(false);
    }
    let Some(index) = covered(context, data)? else {
        return Ok(false);
    };
    if index >= u16_at(data, 4)? {
        return Ok(false);
    }
    let Some(set) = offset16(data, 6 + 2 * usize::from(index))? else {
        return Ok(false);
    };
    // Where each ligature's second component is tested, found once: a
    // ligature whose second component is not there fails there, charged
    // for the glyphs its match skips before it.
    let mut ahead = None;
    let ligatures = usize::from(u16_at(set, 0)?);
    context.buffer.charge(ligatures);
    if !context.buffer.successful {
        return Ok(false);
    }
    for i in 0..ligatures {
        let Some(ligature) = offset16(set, 2 + 2 * i)? else {
            continue;
        };
        let glyph = u16_at(ligature, 0)?;
        let count = usize::from(u16_at(ligature, 2)?);
        if count == 0 || count > MAX_CONTEXT {
            continue;
        }
        let components = slice(ligature, 4, 2 * (count - 1))?;
        if count > 1 {
            if let Some((glyph, skipped)) = *ahead.get_or_insert_with(|| context.first_input()) {
                if glyph != Some(u16_at(components, 0)?) {
                    context.buffer.charge_skipped(skipped);
                    continue;
                }
            }
            context.buffer.charge(count - 1);
        }
        if !context.buffer.successful {
            return Ok(false);
        }
        if count == 1 {
            context.replace_glyph(glyph);
            return Ok(true);
        }
        let input = Sequence {
            kind: Values::Glyphs,
            values: components,
        };
        if let Ok((end, total)) = context.match_input(count, &input) {
            context.ligate_input(count, end, glyph, total);
            return Ok(true);
        }
    }
    Ok(false)
}

/// Type 8: replaces the current glyph in place when its backtrack and
/// lookahead coverages match; never from a context lookup. O(context).
fn reverse_chain(context: &mut Context, data: &[u8]) -> Result<bool> {
    if u16_at(data, 0)? != 1 {
        return Ok(false);
    }
    let Some(index) = covered(context, data)? else {
        return Ok(false);
    };
    if context.s.nesting_left != MAX_NESTING {
        return Ok(false);
    }
    let mut at = 4;
    let array = |at: &mut usize| -> Result<&[u8]> {
        let count = usize::from(u16_at(data, *at)?);
        let values = slice(data, *at + 2, 2 * count)?;
        *at += 2 + 2 * count;
        Ok(values)
    };
    let back = array(&mut at)?;
    let ahead = array(&mut at)?;
    let substitutes = array(&mut at)?;
    if usize::from(index) >= substitutes.len() / 2 {
        return Ok(false);
    }
    context
        .buffer
        .charge_lone_rule((back.len() + ahead.len()) / 2);
    let kind = Values::Coverages(data);
    let Ok(start) = context.match_backtrack(&Sequence { kind, values: back }) else {
        return Ok(false);
    };
    let idx = context.buffer.idx;
    let Ok(end) = context.match_lookahead(
        &Sequence {
            kind,
            values: ahead,
        },
        idx + 1,
    ) else {
        return Ok(false);
    };
    context.buffer.unsafe_to_break_from_outbuffer(start, end);
    let glyph = u16_at(substitutes, 2 * usize::from(index))?;
    context.replace_glyph_inplace(glyph);
    Ok(true)
}

/// Whether lookup `index` of `t` would substitute `glyphs` as they stand,
/// with nothing before or after them, as shapers test which forms a font
/// has: a single, multiple, alternate, or reverse chained substitution of
/// one covered glyph, a ligature of exactly these glyphs, or a context
/// rule whose input is exactly them, without backtrack or lookahead when
/// `zero_context`. Lookup flags do not apply. As in HarfBuzz, the lookup is
/// charged one operation and one for each subtable, and a set of rules one
/// for each, all before they are read, and past the budget nothing would
/// apply. O(subtables + rules × glyphs), within the operation budget.
pub fn would_apply(
    t: &Tables,
    buffer: &mut Buffer,
    index: u16,
    glyphs: &[u16],
    zero_context: bool,
) -> bool {
    let Some(lookup) = t.lookups.get(usize::from(index)) else {
        return false;
    };
    let Some(&first) = glyphs.first() else {
        return false;
    };
    // By the digest alone, whatever the lookup's set of glyphs, since the
    // charge follows it.
    if !lookup.digest.may_have(first) {
        return false;
    }
    buffer.charge(1 + lookup.subtables.len());
    if !buffer.successful {
        return false;
    }
    lookup.subtables.iter().any(|subtable| {
        let Some(data) = t.data.get(subtable.offset as usize..) else {
            return false;
        };
        would_apply_subtable(t, buffer, lookup.kind, data, glyphs, zero_context).unwrap_or(false)
    })
}

/// [`would_apply`] for one subtable of type `kind`. O(rules × glyphs).
fn would_apply_subtable(
    t: &Tables,
    buffer: &mut Buffer,
    kind: u16,
    data: &[u8],
    glyphs: &[u16],
    zero_context: bool,
) -> Result<bool> {
    let format = u16_at(data, 0)?;
    let coverage_index = |data: &[u8], at: usize| -> Result<Option<u16>> {
        let coverage = offset16(data, at)?.unwrap_or(&[]);
        Ok(t.coverage(coverage, glyphs[0]))
    };
    match (kind, format) {
        (1, 1 | 2) | (2 | 3 | 8, 1) => Ok(glyphs.len() == 1 && coverage_index(data, 2)?.is_some()),
        (4, 1) => {
            let Some(index) = coverage_index(data, 2)? else {
                return Ok(false);
            };
            if index >= u16_at(data, 4)? {
                return Ok(false);
            }
            let Some(set) = offset16(data, 6 + 2 * usize::from(index))? else {
                return Ok(false);
            };
            let ligatures = usize::from(u16_at(set, 0)?);
            buffer.charge(ligatures);
            if !buffer.successful {
                return Ok(false);
            }
            for i in 0..ligatures {
                let Some(ligature) = offset16(set, 2 + 2 * i)? else {
                    continue;
                };
                if usize::from(u16_at(ligature, 2)?) != glyphs.len() {
                    continue;
                }
                let input = Sequence {
                    kind: Values::Glyphs,
                    values: slice(ligature, 4, 2 * (glyphs.len() - 1))?,
                };
                if matches_rest(t, &input, glyphs) {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        (5, 1 | 2) | (6, 1 | 2) => {
            let chained = kind == 6;
            let Some(covered) = coverage_index(data, 2)? else {
                return Ok(false);
            };
            // Format 2 matches the input by its class definition: the
            // context's, or the chained input's after the backtrack's.
            let (set_index, input_kind, sets_at) = if format == 1 {
                (covered, Values::Glyphs, 4)
            } else {
                let classes = offset16(data, if chained { 6 } else { 4 })?.unwrap_or(&[]);
                let sets_at = if chained { 10 } else { 6 };
                (
                    t.class(classes, glyphs[0]),
                    Values::Classes(classes),
                    sets_at,
                )
            };
            if set_index >= u16_at(data, sets_at)? {
                return Ok(false);
            }
            let Some(set) = offset16(data, sets_at + 2 + 2 * usize::from(set_index))? else {
                return Ok(false);
            };
            let rules = usize::from(u16_at(set, 0)?);
            buffer.charge(rules);
            if !buffer.successful {
                return Ok(false);
            }
            for r in 0..rules {
                let Some(rule) = offset16(set, 2 + 2 * r)? else {
                    continue;
                };
                let mut at = 0;
                let mut context_count = 0;
                if chained {
                    context_count += usize::from(u16_at(rule, at)?);
                    at += 2 + 2 * usize::from(u16_at(rule, at)?);
                }
                let count = usize::from(u16_at(rule, at)?);
                if count != glyphs.len() {
                    continue;
                }
                // A context rule's input count is followed by its lookup
                // record count.
                let values_at = if chained { at + 2 } else { at + 4 };
                let values = slice(rule, values_at, 2 * (count - 1))?;
                if chained {
                    let ahead_at = values_at + 2 * (count - 1);
                    context_count += usize::from(u16_at(rule, ahead_at)?);
                }
                if zero_context && context_count > 0 {
                    continue;
                }
                let input = Sequence {
                    kind: input_kind,
                    values,
                };
                if matches_rest(t, &input, glyphs) {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        (5, 3) => {
            let count = usize::from(u16_at(data, 2)?);
            if count != glyphs.len() {
                return Ok(false);
            }
            let coverages = slice(data, 6, 2 * count)?;
            let input = Sequence {
                kind: Values::Coverages(data),
                values: coverages,
            };
            Ok(glyphs
                .iter()
                .enumerate()
                .all(|(k, &glyph)| input.matches_glyph(t, k, glyph)))
        }
        (6, 3) => {
            let back = usize::from(u16_at(data, 2)?);
            let input_at = 4 + 2 * back;
            let count = usize::from(u16_at(data, input_at)?);
            if count != glyphs.len() {
                return Ok(false);
            }
            let ahead = usize::from(u16_at(data, input_at + 2 + 2 * count)?);
            if zero_context && back + ahead > 0 {
                return Ok(false);
            }
            let input = Sequence {
                kind: Values::Coverages(data),
                values: slice(data, input_at + 2, 2 * count)?,
            };
            Ok(glyphs
                .iter()
                .enumerate()
                .all(|(k, &glyph)| input.matches_glyph(t, k, glyph)))
        }
        _ => Ok(false),
    }
}

/// Whether `glyphs` after the first match `input`'s values. O(glyphs).
fn matches_rest(t: &Tables, input: &Sequence, glyphs: &[u16]) -> bool {
    glyphs[1..]
        .iter()
        .enumerate()
        .all(|(k, &glyph)| input.matches_glyph(t, k, glyph))
}
