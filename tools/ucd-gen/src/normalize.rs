//! `src/unicode/tables/normalize.rs`: what the normalization forms do with
//! each code point, and the primary composites, from `UnicodeData.txt` and
//! `DerivedNormalizationProps.txt`. Hangul syllables are algorithmic and have
//! one value.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write;

use crate::trie;
use crate::ucd::{self, CODE_POINTS, Ucd};

/// The decomposition mappings by code point: whether each is a compatibility
/// one, and its characters.
type Mappings = HashMap<u32, (bool, Vec<u32>)>;

/// The bits of an entry, from its lowest: where its characters start among
/// the `PARTS`, how many bytes they take, the rank of the last, and the flags.
const LENGTH: u32 = 14;
const TAIL: u32 = LENGTH + 6;
const FLAGS: [(&str, &str); 5] = [
    ("CANONICAL", "Its decomposition is canonical."),
    (
        "DIFFERS",
        "NFKD decomposes the characters of its canonical decomposition further.",
    ),
    ("SINGLE", "It maps to one character, which may map further."),
    (
        "WHOLE",
        "Its characters are in NFC, none is a mark, and the last starts no composite\n/// unless it is the only one.",
    ),
    (
        "JOINS",
        "Its first character is a mark or the second of a composite.",
    ),
];
/// The value of a character that is a mark holds its class's rank; this one
/// says that it is the second of a composite.
const SECOND: u16 = 64;
const HANGUL: u16 = 128;
const ENTRIES: u16 = HANGUL + 1;

/// The recursive expansion of `point`'s decomposition mappings, the
/// compatibility ones too when `compatibility`. O(output × depth).
fn expand(point: u32, mappings: &Mappings, compatibility: bool, out: &mut Vec<u32>) {
    match mappings.get(&point) {
        Some((compat, parts)) if compatibility || !compat => {
            for &part in parts {
                expand(part, mappings, compatibility, out);
            }
        }
        _ => out.push(point),
    }
}

/// The character that `parts` compose to, taken from the first on.
/// O(parts).
fn compose(parts: &[u32], composites: &BTreeMap<u32, BTreeMap<u32, u32>>) -> Option<u32> {
    let (first, rest) = parts.split_first()?;
    rest.iter().try_fold(*first, |whole, part| {
        composites.get(&whole)?.get(part).copied()
    })
}

/// Generates `tables/normalize.rs`. O(code points + UnicodeData.txt +
/// d × bytes of the parts) for d decompositions.
pub fn generate(ucd: &Ucd, header: &str) -> Result<String, String> {
    let data = ucd.read("UnicodeData.txt")?;
    let mut mappings = Mappings::new();
    let mut classes = vec![0; CODE_POINTS];
    for datum in ucd::unicode_data(&data)? {
        classes[datum.first as usize] = datum.combining_class;
        let field = datum.decomposition;
        if field.is_empty() {
            continue;
        }
        let (compat, parts) = match field.strip_prefix('<') {
            Some(rest) => {
                let (_, parts) = rest
                    .split_once('>')
                    .ok_or("an unclosed decomposition tag")?;
                (true, parts)
            }
            None => (false, field),
        };
        mappings.insert(datum.first, (compat, ucd::sequence(parts)?));
    }
    let ranks: BTreeSet<_> = classes.iter().copied().collect();
    let rank = |point: u32| {
        let class = classes[point as usize];
        ranks.iter().position(|&of| of == class).expect("a rank") as u32
    };
    if ranks.len() > usize::from(SECOND) {
        return Err("more combining classes than a rank holds".into());
    }
    let excluded = ucd.binary(
        "DerivedNormalizationProps.txt",
        "Full_Composition_Exclusion",
    )?;
    // The primary composites, by their first character and then second.
    let mut composites: BTreeMap<u32, BTreeMap<u32, u32>> = BTreeMap::new();
    for (&composite, (compat, parts)) in &mappings {
        if let ([first, second], false, false) = (&parts[..], *compat, excluded[composite as usize])
        {
            let of_first = composites.entry(*first).or_default();
            of_first.insert(*second, composite);
        }
    }
    // The second jamo of a syllable and its third are second characters too.
    let seconds: BTreeSet<u32> = composites
        .values()
        .flat_map(|pairs| pairs.keys().copied())
        .chain(0x1161..0x1161 + 21)
        .chain(0x11A8..0x11A8 + 27)
        .collect();

    let string = |points: &[u32]| -> String {
        let chars = points.iter().copied().map(char::from_u32);
        chars.map(|c| c.expect("a scalar value")).collect()
    };
    let full = |point: u32, compatibility: bool| {
        let mut parts = Vec::new();
        expand(point, &mappings, compatibility, &mut parts);
        parts
    };
    let canonical = |point: u32| matches!(mappings.get(&point), Some((false, _)));
    let own = |point: u32| full(point, !canonical(point));
    // The parts of all, the longest first, those that lie in others left out.
    let mut strings: Vec<String> = mappings.keys().map(|&point| string(&own(point))).collect();
    strings.sort_by_key(|parts| (std::cmp::Reverse(parts.len()), parts.clone()));
    let mut pool = String::new();
    for parts in &strings {
        if !pool.contains(parts) {
            pool += parts;
        }
    }

    // The characters that start composites have the first entries.
    let others = mappings
        .keys()
        .filter(|point| !composites.contains_key(point));
    let others: BTreeSet<u32> = others.copied().collect();
    let mut values = vec![0u16; CODE_POINTS];
    for point in 0..CODE_POINTS as u32 {
        let second = u16::from(seconds.contains(&point)) * SECOND;
        values[point as usize] = rank(point) as u16 | second;
    }
    values[0xAC00..0xAC00 + 19 * 21 * 28].fill(HANGUL);
    let (mut entries, mut firsts) = (Vec::new(), Vec::new());
    // Which of the entries NFC keeps, being primary composites.
    let mut stay = Vec::new();
    for &point in composites.keys().chain(&others) {
        let mut entry = 0;
        let mut joins = seconds.contains(&point);
        if let Some((_, once)) = mappings.get(&point) {
            let parts = own(point);
            let string = string(&parts);
            let start = pool.find(&string).expect("the pool holds all parts") as u32;
            if start >> LENGTH != 0 || string.len() >> (TAIL - LENGTH) != 0 {
                return Err(format!("U+{point:04X}'s parts overflow an entry"));
            }
            joins |= rank(parts[0]) != 0 || seconds.contains(&parts[0]);
            let further: Vec<u32> = parts.iter().flat_map(|&part| full(part, true)).collect();
            if further != full(point, true) {
                return Err(format!("U+{point:04X}'s NFKD is not that of its NFD"));
            }
            // `decompose_once` finds the mapping from the whole decomposition.
            let (last, before) = parts.split_last().expect("a mapping");
            let (rest, found) = match &once[..] {
                [_] => (&[][..], compose(&parts, &composites)),
                _ => (&[*last][..], compose(before, &composites)),
            };
            if canonical(point) {
                if once[1..] != *rest || found.is_some_and(|first| first != once[0]) {
                    return Err(format!("U+{point:04X}'s mapping is not that of its NFD"));
                }
                if found.is_none() {
                    firsts.push(format!("('\\u{{{point:X}}}', '\\u{{{:X}}}')", once[0]));
                }
            }
            let whole = parts.iter().all(|&part| {
                rank(part) == 0 && !seconds.contains(&part) && !mappings.contains_key(&part)
            }) && (parts.len() == 1 || !composites.contains_key(last));
            let flags = [
                canonical(point),
                further != parts,
                once.len() == 1,
                whole,
                joins,
            ];
            entry = start | (string.len() as u32) << LENGTH | rank(*last) << TAIL;
            for (bit, flag) in flags.into_iter().enumerate() {
                entry |= u32::from(flag) << (TAIL + 6 + bit as u32);
            }
        } else if joins {
            entry = 1 << (TAIL + 6 + 4);
        }
        if composites.contains_key(&point) && rank(point) != 0 {
            return Err(format!("U+{point:04X}, a mark, starts a composite"));
        }
        values[point as usize] = u16::try_from(usize::from(ENTRIES) + entries.len())
            .map_err(|_| "the entries pass 16 bits")?;
        entries.push(entry);
        stay.push(canonical(point) && !excluded[point as usize]);
    }

    let mut out = String::from(header);
    for (name, value, doc) in [
        (
            "SECOND",
            SECOND,
            "In the value of a mark or other character without an entry, beside its\n/// rank: it is the second of a composite.",
        ),
        ("HANGUL", HANGUL, "The value of a Hangul syllable."),
        (
            "ENTRY",
            ENTRIES,
            "The value of the first entry's character.",
        ),
    ] {
        writeln!(out, "/// {doc}\npub(super) const {name}: u16 = {value};").unwrap();
    }
    writeln!(out, "/// Where in an entry the bytes of its parts are counted, and the rank of the\n/// last of them stands.\npub(super) const LENGTH: u32 = {LENGTH};\npub(super) const TAIL: u32 = {TAIL};").unwrap();
    for (bit, (name, doc)) in FLAGS.iter().enumerate() {
        let flag = 1u32 << (TAIL + 6 + bit as u32);
        writeln!(out, "/// {doc}\npub(super) const {name}: u32 = {flag:#X};").unwrap();
    }
    out.push_str(
        "\n/// What the forms do with the characters that decompose or start a composite,\n\
         /// those that start one first: where the characters it decomposes to start in\n\
         /// `PARTS`, and `LENGTH`, `TAIL`, and the flags.\n",
    );
    let hexadecimal: Vec<String> = entries.iter().map(|entry| format!("{entry:#X}")).collect();
    trie::array(&mut out, "ENTRIES", "u32", &hexadecimal);
    out.push_str("/// The characters that others decompose to.\n");
    writeln!(out, "pub(super) static PARTS: &str = \"\\").unwrap();
    let escaped: Vec<String> = pool
        .chars()
        .map(|c| format!("\\u{{{:X}}}", c as u32))
        .collect();
    for line in escaped.chunks(12) {
        writeln!(out, "{}\\", line.concat()).unwrap();
    }
    out.push_str("\";\n\n");
    let mut ends = vec![0];
    for pairs in composites.values() {
        ends.push(ends[ends.len() - 1] + pairs.len());
    }
    out.push_str(
        "/// Where the `COMPOSITES` of each of the first entries start, and the last end.\n",
    );
    trie::array(&mut out, "STARTS", "u16", &ends);
    out.push_str(
        "/// The second character and the composite of each pair, by the first\n\
         /// character's entry, sorted.\n",
    );
    let pairs: Vec<String> = composites
        .values()
        .flatten()
        .map(|(second, composite)| format!("('\\u{{{second:X}}}', '\\u{{{composite:X}}}')"))
        .collect();
    trie::array(&mut out, "COMPOSITES", "(char, char)", &pairs);

    out.push_str(
        "/// The first character of the mapping of those characters where that is no\n\
         /// primary composite.\n",
    );
    trie::array(&mut out, "FIRSTS", "(char, char)", &firsts);

    // The characters each form may change or join with those before them.
    let acts = |value: u16, composed: bool, compatibility: bool| match value {
        0 => false,
        HANGUL => !composed,
        ENTRIES.. => {
            let at = usize::from(value - ENTRIES);
            let flag = |bit: u32| entries[at] >> (TAIL + 6 + bit) & 1 != 0;
            let (canonical, further, joins) = (flag(0), flag(1), flag(4));
            let parts = entries[at] >> LENGTH & 63 != 0;
            let decomposes = parts && (canonical || compatibility);
            let stays = composed && stay[at] && !(compatibility && further);
            decomposes && !stays || composed && joins && (decomposes || !parts)
        }
        mark => composed || mark & (SECOND - 1) != 0,
    };
    let trie = trie::build(&values, 6);
    let forms = [(true, false), (false, false), (true, true), (false, true)];
    let sets = forms.map(|(composed, compatibility)| {
        trie::set(&trie, &values, |value| acts(value, composed, compatibility))
    });
    let what = "For NFC, NFD, NFKC, and NFKD, the characters that the form changes or\n\
        /// that may join the one before them";
    trie::sets(&mut out, what, &sets);
    trie.write(&mut out, "what the forms do");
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

    #[test]
    fn parts_compose_from_the_first_on() {
        let pairs = |second, whole| BTreeMap::from([(second, whole)]);
        let composites =
            BTreeMap::from([(0x45, pairs(0x304, 0x112)), (0x112, pairs(0x300, 0x1E14))]);
        assert_eq!(compose(&[0x45, 0x304, 0x300], &composites), Some(0x1E14));
        assert_eq!(compose(&[0x45], &composites), Some(0x45));
        assert_eq!(compose(&[0x45, 0x300], &composites), None);
    }
}
