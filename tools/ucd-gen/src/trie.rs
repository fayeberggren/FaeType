//! Two-level tries over all code points, and the Rust source they are
//! written as.
//!
//! A trie maps a code point `c` to a 16-bit value through
//! `BLOCKS[INDEX[c >> b] << b | c & ((1 << b) - 1)]`: the code points are cut
//! into blocks of 1 << b, equal blocks are stored once, and the index names each
//! block's copy, up to the last block that holds anything but 0.

use std::collections::HashMap;
use std::fmt::{Display, UpperHex, Write};

use crate::ucd::CODE_POINTS;

/// A built trie.
pub struct Trie {
    /// The bits of a code point that select a value within its block.
    bits: u32,
    /// The block of each 1 << `bits` code points.
    pub index: Vec<u16>,
    /// The distinct blocks, concatenated, numbered by first appearance.
    pub blocks: Vec<u16>,
}

/// Cuts `values` into blocks of `size` and stores equal ones once: where the
/// copy of each starts, and the copies in the order they first appear.
/// O(values).
pub fn cut(values: &[u16], size: usize) -> (Vec<u16>, Vec<u16>) {
    let mut seen: HashMap<&[u16], u16> = HashMap::new();
    let mut copies = Vec::new();
    let mut start = |block| {
        *seen.entry(block).or_insert_with(|| {
            copies.extend_from_slice(block);
            u16::try_from(copies.len() - size).expect("fewer than 65.536 values")
        })
    };
    let starts = values.chunks(size).map(&mut start).collect();
    (starts, copies)
}

/// Builds a trie of one value per code point, in blocks of 1 << `bits`.
/// O(code points).
pub fn build(values: &[u16], bits: u32) -> Trie {
    assert_eq!(values.len(), CODE_POINTS);
    let last = values.iter().rposition(|&value| value != 0).unwrap_or(0);
    let used = ((last >> bits) + 1) << bits;
    let (starts, blocks) = cut(&values[..used], 1 << bits);
    Trie {
        bits,
        index: starts.iter().map(|start| start >> bits).collect(),
        blocks,
    }
}

impl Trie {
    /// The value of code point `c`. O(1).
    #[cfg(test)]
    pub fn get(&self, c: u32) -> u16 {
        let place = c as usize & ((1 << self.bits) - 1);
        let block = self.index.get((c >> self.bits) as usize);
        block.map_or(0, |&block| {
            self.blocks[usize::from(block) << self.bits | place]
        })
    }

    /// Writes the trie as `INDEX` and `BLOCKS` statics, with the index in
    /// bytes when there are at most 256 blocks. O(index + blocks).
    pub fn write(&self, out: &mut String, what: &str) {
        let block = 1 << self.bits;
        let index_type = if self.blocks.len() / block <= 256 {
            "u8"
        } else {
            "u16"
        };
        writeln!(
            out,
            "/// The block of each {block} code points, for {what}."
        )
        .unwrap();
        array(out, "INDEX", index_type, &self.index);
        writeln!(
            out,
            "/// The distinct blocks of {what}, {block} values each."
        )
        .unwrap();
        array(out, "BLOCKS", "u16", &self.blocks);
    }
}

/// A set of characters past ASCII, for `scan::Set`: the first bytes as
/// `simd::pairs::Pairs` has them, and a word of bits for each block of 64 of a trie.
pub struct Set {
    pairs: [u8; 176],
    words: Vec<u64>,
}

/// The first bytes in UTF-8 of the characters past ASCII that a set `holds`, as
/// `simd::pairs::Pairs` has them. O(code points).
pub fn pairs(holds: impl Fn(u32) -> bool) -> [u8; 176] {
    let mut pairs = [0; 176];
    pairs[64..80].fill(0xFF);
    for c in (0x80..CODE_POINTS as u32).filter_map(char::from_u32) {
        if holds(c as u32) {
            let mut bytes = [0; 4];
            c.encode_utf8(&mut bytes);
            pairs[usize::from(bytes[0] - 0xC0)] |= 1 << (bytes[1] >> 3 & 7);
            if let 0xE0..0xF0 = bytes[0] {
                pairs[64 + usize::from(bytes[0] - 0xE0)] &= !(1 << (bytes[2] >> 3 & 7));
            }
            if let 0xE0 | 0xE1 = bytes[0] {
                let script = usize::from(bytes[0] & 1) << 6 | usize::from(bytes[1] & 63);
                pairs[48 + script] |= 1 << (bytes[2] >> 3 & 7);
            }
        }
    }
    pairs
}

/// The set of the characters whose value `holds`, `values` being those of
/// `trie`, whose blocks are of 64. O(code points).
pub fn set(trie: &Trie, values: &[u16], holds: impl Fn(u16) -> bool) -> Set {
    let word = |block: &[u16]| {
        let bits = block.iter().enumerate();
        bits.fold(0, |word, (at, &value)| word | u64::from(holds(value)) << at)
    };
    Set {
        pairs: pairs(|c| holds(values[c as usize])),
        words: trie.blocks.chunks(64).map(word).collect(),
    }
}

/// Writes `sets` of `what` as `PAIRS` and `WORDS`, an array of each. O(sets).
pub fn sets(out: &mut String, what: &str, sets: &[Set]) {
    let bytes: Vec<String> = sets.iter().map(|set| hexadecimal(&set.pairs)).collect();
    writeln!(out, "/// {what}: the first bytes in UTF-8.").unwrap();
    array(out, "PAIRS", "[u8; 176]", &bytes);
    let words: Vec<String> = sets.iter().map(|set| hexadecimal(&set.words)).collect();
    writeln!(out, "/// {what}: a word for each of the `BLOCKS`.").unwrap();
    let element = format!("[u64; {}]", sets[0].words.len());
    array(out, "WORDS", &element, &words);
}

/// An array of `values` as Rust source. O(values).
pub fn hexadecimal<T: UpperHex>(values: &[T]) -> String {
    let mut out = String::from("[\n");
    list(&mut out, values.iter().map(|value| format!("{value:#X}")));
    out + "]"
}

/// Writes `pub(super) static NAME: [TYPE; N]` with the values wrapped into
/// lines. O(values).
pub fn array<T: Display>(out: &mut String, name: &str, element: &str, values: &[T]) {
    writeln!(
        out,
        "pub(super) static {name}: [{element}; {}] = [",
        values.len()
    )
    .unwrap();
    list(out, values.iter());
    out.push_str("];\n\n");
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

    #[test]
    fn equal_blocks_are_stored_once() {
        let mut values = vec![0u16; CODE_POINTS];
        values[0x41] = 7;
        values[0x1_0041] = 7;
        values[0x10_FFFF] = 9;
        let trie = build(&values, 8);
        assert_eq!(trie.blocks.len(), 3 * 256);
        assert_eq!(trie.index[0], trie.index[0x100]);
        for c in [0, 0x41, 0x42, 0x1_0041, 0x10_FFFE, 0x10_FFFF] {
            assert_eq!(trie.get(c), values[c as usize], "U+{c:04X}");
        }
    }

    #[test]
    fn the_index_ends_with_the_last_value() {
        let mut values = vec![0u16; CODE_POINTS];
        values[0x100] = 7;
        let trie = build(&values, 6);
        assert_eq!((trie.index.len(), trie.blocks.len()), (5, 2 * 64));
        let found = [0xFF, 0x100, 0x101, 0x10_FFFF].map(|c| trie.get(c));
        assert_eq!(found, [0, 7, 0, 0]);
    }

    #[test]
    fn sets_have_a_bit_for_each_character() {
        let mut values = vec![0u16; CODE_POINTS];
        (values[0x40], values[0xBF], values[0x4E2D]) = (7, 8, 7);
        let trie = build(&values, 6);
        let of = set(&trie, &values, |value| value == 7);
        assert_eq!(of.words, [0, 1, 0, 1 << 0x2D]);
        // U+4E2D is E4 B8 AD.
        assert_eq!((of.pairs[0x24], of.pairs[64 + 0x04]), (1 << 7, !(1 << 5)));
        assert_eq!((of.pairs[0x23], of.pairs[64 + 0x03]), (0, 0xFF));
        let of = set(&trie, &values, |value| value == 8);
        assert_eq!(of.words, [0, 0, 1 << 63, 0]);
        // U+00BF is C2 BF.
        assert_eq!((of.pairs[0x02], of.pairs[0x24]), (1 << 7, 0));
        // U+0E3A is E0 B8 BA, and U+1039 is E1 80 B9.
        let of = pairs(|c| matches!(c, 0xE3A | 0x1039));
        assert_eq!((of[48 + 0x38], of[48 + 64]), (1 << 7, 1 << 7));
        assert_eq!(of[80..].iter().filter(|&&bits| bits != 0).count(), 2);
    }

    #[test]
    fn lists_wrap_at_100_columns() {
        let mut out = String::new();
        list(&mut out, (0..40).map(|n| n * 1000));
        assert!(out.lines().all(|line| line.len() <= 100));
        assert_eq!(out.matches(',').count(), 40);
    }
}
