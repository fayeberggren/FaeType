//! Two-level tries over all code points, and the Rust source they are
//! written as.
//!
//! A trie maps a code point `c` to a 16-bit value through
//! `BLOCKS[INDEX[c >> 8] * 256 + (c & 0xFF)]`: the code points are cut into
//! 256-entry blocks, equal blocks are stored once, and the index names each
//! block's copy.

use std::collections::HashMap;
use std::fmt::{Display, Write};

use crate::ucd::CODE_POINTS;

/// The bits of a code point that select a value within its block.
pub const BLOCK_BITS: u32 = 8;
const BLOCK: usize = 1 << BLOCK_BITS;

/// A built trie.
pub struct Trie {
    /// The block of each 256 code points.
    pub index: Vec<u16>,
    /// The distinct blocks, concatenated, numbered by first appearance.
    pub blocks: Vec<u16>,
}

/// Builds a trie of one value per code point. O(code points).
pub fn build(values: &[u16]) -> Trie {
    assert_eq!(values.len(), CODE_POINTS);
    let mut seen: HashMap<&[u16], u16> = HashMap::new();
    let mut index = Vec::with_capacity(CODE_POINTS / BLOCK);
    let mut blocks = Vec::new();
    for block in values.chunks(BLOCK) {
        let next = seen.len() as u16;
        let number = *seen.entry(block).or_insert_with(|| {
            blocks.extend_from_slice(block);
            next
        });
        index.push(number);
    }
    Trie { index, blocks }
}

impl Trie {
    /// The value of code point `c`. O(1).
    #[cfg(test)]
    pub fn get(&self, c: u32) -> u16 {
        let block = self.index[(c >> BLOCK_BITS) as usize] as usize;
        self.blocks[block * BLOCK + (c as usize & (BLOCK - 1))]
    }

    /// Writes the trie as `INDEX` and `BLOCKS` statics, with the index in
    /// bytes when there are at most 256 blocks. O(index + blocks).
    pub fn write(&self, out: &mut String, what: &str) {
        let index_type = if self.blocks.len() / BLOCK <= 256 {
            "u8"
        } else {
            "u16"
        };
        writeln!(out, "/// The block of each 256 code points, for {what}.").unwrap();
        array(out, "INDEX", index_type, &self.index);
        writeln!(out, "/// The distinct blocks of {what}, 256 values each.").unwrap();
        array(out, "BLOCKS", "u16", &self.blocks);
    }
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
        let trie = build(&values);
        assert_eq!(trie.blocks.len(), 3 * BLOCK);
        assert_eq!(trie.index[0], trie.index[0x100]);
        for c in [0, 0x41, 0x42, 0x1_0041, 0x10_FFFE, 0x10_FFFF] {
            assert_eq!(trie.get(c), values[c as usize], "U+{c:04X}");
        }
    }

    #[test]
    fn lists_wrap_at_100_columns() {
        let mut out = String::new();
        list(&mut out, (0..40).map(|n| n * 1000));
        assert!(out.lines().all(|line| line.len() <= 100));
        assert_eq!(out.matches(',').count(), 40);
    }
}
