//! `GSUB` subtables (`docs/design.md`, Shaping): single, multiple,
//! alternate, ligature, context, chained context, and reverse chained
//! single substitution, each applied at the buffer's current glyph as
//! HarfBuzz applies them. Extensions are resolved when the face's lookups
//! are prepared.

use crate::tables::layout::{self, offset16};
use crate::tables::{Result, slice, u16_at};

use super::apply::{Context, MAX_CONTEXT, MAX_NESTING, Sequence, Values};
use super::buffer::gprops;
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
    Ok(layout::coverage(coverage, context.buffer.cur().glyph))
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
/// under `rand` at its largest value. O(1).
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
/// follow. O(ligatures × components).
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
    for i in 0..usize::from(u16_at(set, 0)?) {
        let Some(ligature) = offset16(set, 2 + 2 * i)? else {
            continue;
        };
        if !context.buffer.successful {
            return Ok(false);
        }
        let glyph = u16_at(ligature, 0)?;
        let count = usize::from(u16_at(ligature, 2)?);
        if count == 0 {
            continue;
        }
        if count == 1 {
            context.replace_glyph(glyph);
            return Ok(true);
        }
        if count > MAX_CONTEXT {
            continue;
        }
        let components = slice(ligature, 4, 2 * (count - 1))?;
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
