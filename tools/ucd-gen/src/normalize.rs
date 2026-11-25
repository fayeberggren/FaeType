//! `src/unicode/tables/normalize.rs`: each code point's full canonical and
//! compatibility decompositions, its canonical mapping of one step, and the
//! primary composites it starts, from
//! `UnicodeData.txt` and the Full_Composition_Exclusion of
//! `DerivedNormalizationProps.txt`. Hangul syllables are algorithmic and
//! have no entries.

use std::collections::{BTreeMap, HashMap};

use crate::trie;
use crate::ucd::{self, CODE_POINTS, Ucd};

/// The recursive expansion of `point`'s decomposition mappings, the
/// compatibility ones too when `compatibility`. O(output × depth).
fn expand(
    point: u32,
    mappings: &HashMap<u32, (bool, Vec<u32>)>,
    compatibility: bool,
    out: &mut Vec<u32>,
) {
    match mappings.get(&point) {
        Some((compat, parts)) if compatibility || !compat => {
            for &part in parts {
                expand(part, mappings, compatibility, out);
            }
        }
        _ => out.push(point),
    }
}

/// Generates `tables/normalize.rs`. O(code points + UnicodeData.txt).
pub fn generate(ucd: &Ucd, header: &str) -> Result<String, String> {
    let data = ucd.read("UnicodeData.txt")?;
    let mut mappings: HashMap<u32, (bool, Vec<u32>)> = HashMap::new();
    for datum in ucd::unicode_data(&data)? {
        let field = datum.decomposition;
        if field.is_empty() {
            continue;
        }
        let (compat, parts) = match field.strip_prefix('<') {
            Some(rest) => (
                true,
                rest.split_once('>')
                    .ok_or("an unclosed decomposition tag")?
                    .1,
            ),
            None => (false, field),
        };
        mappings.insert(datum.first, (compat, ucd::sequence(parts)?));
    }
    let excluded = ucd.binary(
        "DerivedNormalizationProps.txt",
        "Full_Composition_Exclusion",
    )?;

    // The primary composites, by their first character and then second.
    let mut compositions: BTreeMap<u32, BTreeMap<u32, u32>> = BTreeMap::new();
    for (&composite, (compat, parts)) in &mappings {
        if let ([first, second], false) = (parts.as_slice(), *compat) {
            if !excluded[composite as usize] {
                compositions
                    .entry(*first)
                    .or_default()
                    .insert(*second, composite);
            }
        }
    }

    let mut pool: Vec<u32> = vec![0];
    let mut offsets = vec![0u16; CODE_POINTS];
    for point in 0..CODE_POINTS as u32 {
        let decomposes = mappings.contains_key(&point);
        let composes = compositions.get(&point);
        if !decomposes && composes.is_none() {
            continue;
        }
        let mut canonical = Vec::new();
        let mut compatibility = Vec::new();
        let mut once: &[u32] = &[];
        if decomposes {
            expand(point, &mappings, false, &mut canonical);
            expand(point, &mappings, true, &mut compatibility);
            if let Some((false, parts)) = mappings.get(&point) {
                once = parts;
            }
        }
        let pairs = composes.map_or(0, BTreeMap::len);
        if canonical.len() > 0xFF || compatibility.len() > 0xFF || once.len() > 3 || pairs > 0x3FFF
        {
            return Err(format!(
                "U+{point:04X}'s decompositions or composites overflow a header"
            ));
        }
        let offset = u16::try_from(pool.len()).map_err(|_| "the pool passed 65,535 entries")?;
        offsets[point as usize] = offset;
        pool.push(
            canonical.len() as u32
                | (compatibility.len() as u32) << 8
                | (once.len() as u32) << 16
                | (pairs as u32) << 18,
        );
        pool.extend(&canonical);
        pool.extend(&compatibility);
        pool.extend(once);
        for (&second, &composite) in composes.into_iter().flatten() {
            pool.push(second);
            pool.push(composite);
        }
    }

    let mut out = String::from(header);
    out.push_str(
        "/// Each entry: a header, `canonical | compatibility << 8 | once << 16 |\n\
         /// composites << 18`, giving the lengths of what follows: the full\n\
         /// canonical decomposition, the full compatibility decomposition, the\n\
         /// canonical mapping of one step from `UnicodeData.txt`, and the (second,\n\
         /// composite) pairs of the primary composites the code point starts,\n\
         /// sorted by second. Entry 0 is empty.\n",
    );
    trie::array(
        &mut out,
        "POOL",
        "u32",
        &pool
            .iter()
            .map(|value| format!("{value:#X}"))
            .collect::<Vec<_>>(),
    );
    trie::build(&offsets).write(&mut out, "the pool offsets");
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expansion_recurses_through_canonical_mappings_only_unless_asked() {
        let mappings = HashMap::from([
            (0x1E9B, (false, vec![0x17F, 0x307])),
            (0x17F, (true, vec![0x73])),
            (0x1E14, (false, vec![0x112, 0x300])),
            (0x112, (false, vec![0x45, 0x304])),
        ]);
        let mut out = Vec::new();
        expand(0x1E9B, &mappings, false, &mut out);
        assert_eq!(out, vec![0x17F, 0x307]);
        out.clear();
        expand(0x1E9B, &mappings, true, &mut out);
        assert_eq!(out, vec![0x73, 0x307]);
        out.clear();
        expand(0x1E14, &mappings, false, &mut out);
        assert_eq!(out, vec![0x45, 0x304, 0x300]);
    }
}
