//! Tries over all code points, and the Rust source that tables are written as.

use std::collections::HashMap;
use std::fmt::{Display, Write};

/// Cuts `values` into blocks of 64 and stores equal ones once: where the
/// copy of each starts, and the copies in the order they first appear.
/// O(values).
pub fn cut(values: &[u16]) -> (Vec<u16>, Vec<u16>) {
    let mut seen: HashMap<&[u16], u16> = HashMap::new();
    let mut copies = Vec::new();
    let mut start = |block| {
        *seen.entry(block).or_insert_with(|| {
            copies.extend_from_slice(block);
            u16::try_from(copies.len() - 64).expect("fewer than 65.536 values")
        })
    };
    let starts = values.chunks(64).map(&mut start).collect();
    (starts, copies)
}

/// The first bytes in UTF-8 of the characters past ASCII that a set `holds`, as
/// `simd::pairs::Pairs` has them. O(code points).
pub fn pairs(holds: impl Fn(u32) -> bool) -> [u8; 176] {
    let mut pairs = [0; 176];
    pairs[64..80].fill(0xFF);
    for c in ('\u{80}'..=char::MAX).filter(|&c| holds(c.into())) {
        let mut bytes = [0; 4];
        c.encode_utf8(&mut bytes);
        let [first, second, third, _] = bytes.map(usize::from);
        pairs[first - 0xC0] |= 1 << (second >> 3 & 7);
        if let 0xE0..0xF0 = first {
            pairs[64 + first - 0xE0] &= !(1 << (third >> 3 & 7));
        }
        if let 0xE0 | 0xE1 = first {
            pairs[48 + ((first & 1) << 6 | second & 63)] |= 1 << (third >> 3 & 7);
        }
    }
    pairs
}

/// Writes a `scan::Set` for each of `sets`, those of the characters whose value it holds,
/// which `what` describes: the first bytes of each in `PAIRS`, and the rest by `set`,
/// with the trie of the `values`, up to the last block that has anything but 0.
/// O(code points × sets).
pub fn sets<const N: usize>(
    out: &mut String,
    what: &str,
    values: &[u16],
    sets: [impl Fn(u16) -> bool; N],
) {
    let last = values.iter().rposition(|&value| value != 0).unwrap_or(0);
    let (starts, blocks) = cut(&values[..(last | 63) + 1]);
    let index: Vec<u16> = starts.iter().map(|start| start >> 6).collect();
    let (mut firsts, mut words) = (Vec::new(), Vec::new());
    for holds in sets {
        let bit = |(at, &value): (usize, &u16)| u64::from(holds(value)) << at;
        let word = |block: &[u16]| block.iter().enumerate().map(bit).sum();
        let of: Vec<u64> = blocks.chunks(64).map(word).collect();
        words.push(format!("{of:?}"));
        firsts.push(format!("{:?}", pairs(|c| holds(values[c as usize]))));
    }
    out.push_str("use crate::simd::pairs::Pairs;\nuse crate::unicode::scan::Set;\n\n");
    let set = "#[inline]\npub(super) fn set(at: usize) -> Set {
    Set { index: &INDEX, words: &WORDS[at], values: &VALUES }\n}";
    item(out, what, set);
    let element = format!("[u64; {}]", blocks.len() / 64);
    array(out, "The first bytes of each.", "PAIRS", "Pairs", &firsts);
    let doc = "The block of each 64 code points.";
    array(out, doc, "INDEX", "u16", &index);
    let doc = "For each set and block the characters of the block that it holds, a bit each.";
    array(out, doc, "WORDS", &element, &words);
    let doc = "The distinct blocks of values.";
    array(out, doc, "VALUES", "u16", &blocks);
}

/// Writes `item` with the lines of `doc` before it. O(length).
pub fn item(out: &mut String, doc: &str, item: &str) {
    for line in doc.lines() {
        writeln!(out, "/// {line}").unwrap();
    }
    writeln!(out, "{item}\n").unwrap();
}

/// Writes the array `name` of `values` with the values wrapped into lines.
/// O(values).
pub fn array<T: Display>(out: &mut String, doc: &str, name: &str, element: &str, values: &[T]) {
    let mut array = format!(
        "pub(crate) static {name}: [{element}; {}] = [\n",
        values.len()
    );
    list(&mut array, values.iter());
    item(out, doc, &(array + "];"));
}

/// Writes comma-separated items wrapped at 100 columns. O(items).
pub fn list<T: Display>(out: &mut String, items: impl Iterator<Item = T>) {
    let mut line = String::new();
    for item in items {
        let text = format!("{item},");
        if !line.is_empty() && line.len() + 1 + text.len() > 100 {
            out.push_str(&line);
            out.push('\n');
            line.clear();
        }
        if !line.is_empty() {
            line.push(' ');
        }
        line.push_str(&text);
    }
    if !line.is_empty() {
        out.push_str(&line);
        out.push('\n');
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ucd::CODE_POINTS;

    #[test]
    fn equal_blocks_are_stored_once() {
        let mut values = [0; 5 * 64];
        (values[64], values[3 * 64], values[4 * 64 + 63]) = (7, 7, 9);
        let (starts, copies) = cut(&values);
        assert_eq!(starts, [0, 64, 0, 64, 128]);
        assert_eq!(copies, [&values[..128], &values[256..]].concat());
    }

    #[test]
    fn pairs_have_the_first_bytes_of_each_character() {
        // U+00BF is C2 BF, and U+4E2D is E4 B8 AD.
        let of = pairs(|c| matches!(c, 0x40 | 0xBF | 0x4E2D));
        assert_eq!((of[0x02], of[0x03]), (1 << 7, 0));
        assert_eq!((of[0x24], of[64 + 0x04]), (1 << 7, !(1 << 5)));
        assert_eq!((of[0x23], of[64 + 0x03]), (0, 0xFF));
        // U+0E3A is E0 B8 BA, and U+1039 is E1 80 B9.
        let of = pairs(|c| matches!(c, 0xE3A | 0x1039));
        assert_eq!((of[48 + 0x38], of[48 + 64]), (1 << 7, 1 << 7));
        assert_eq!(of[80..].iter().filter(|&&bits| bits != 0).count(), 2);
    }

    #[test]
    fn sets_end_with_the_last_value() {
        let mut values = vec![0; CODE_POINTS];
        (values[0x40], values[0xBF]) = (7, 8);
        let mut out = String::new();
        sets(&mut out, "What", &values, [|value| value == 8]);
        assert!(out.contains("INDEX: [u16; 3] = [\n0, 1, 2,\n]"), "{out}");
        let words = format!("WORDS: [[u64; 3]; 1] = [\n[0, 0, {}],\n]", 1u64 << 63);
        assert!(out.contains(&words), "{out}");
    }

    #[test]
    fn lists_wrap_at_100_columns() {
        let mut out = String::new();
        list(&mut out, (0..40).map(|n| n * 1000));
        assert!(out.lines().all(|line| line.len() <= 100));
        assert_eq!(out.matches(',').count(), 40);
    }
}
