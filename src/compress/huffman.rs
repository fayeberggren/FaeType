//! Canonical prefix code tables for DEFLATE and Brotli, whose codes are
//! read least significant bit first.
//!
//! A table has a primary level indexed by its first `root` bits, at most
//! the caller's root limit and the longest code, and a secondary table for
//! each primary entry whose codes are longer. An entry holds a symbol and
//! the code's total length, or a link to a secondary table and its index
//! width; entries no code reaches are invalid, with the length of the bits
//! that select them, so a decoder knows them only once it holds those bits.

use super::bits::Reader;

/// The longest code either format allows.
pub(super) const MAX_LENGTH: usize = 15;

const LINK: u32 = 1 << 24;
const INVALID: u32 = 1 << 25;

pub(super) struct Table {
    entries: Vec<u32>,
    root: u32,
}

/// How a set of code lengths fills the code space.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Fill {
    Complete,
    /// Some bit sequences decode to nothing; `max` is the longest length.
    Incomplete {
        max: u32,
    },
}

/// The code lengths ask for more codes than lengths of up to 15 bits hold.
#[derive(Debug)]
pub(super) struct Oversubscribed;

impl Table {
    pub(super) fn new() -> Self {
        Table {
            entries: vec![INVALID],
            root: 0,
        }
    }

    /// Rebuilds the table from one code length per symbol, 0 for an unused
    /// symbol, with a primary level of at most `root_limit` bits.
    /// O(s + 2^r + 2^w (1 + n / w)) for s symbols, a primary level of r bits,
    /// and n codes longer than it, by w bits at most: a secondary table of
    /// 2^w entries takes more than w codes, but for the last of an incomplete
    /// code.
    pub(super) fn build(
        &mut self,
        lengths: &[u8],
        root_limit: u32,
    ) -> Result<Fill, Oversubscribed> {
        let mut count = [0u16; MAX_LENGTH + 1];
        for &length in lengths {
            count[length as usize] += 1;
        }
        count[0] = 0;
        let max = (1..=MAX_LENGTH)
            .rev()
            .find(|&length| count[length] > 0)
            .unwrap_or(0);
        let mut left: i32 = 1;
        for &n in &count[1..] {
            left = 2 * left - i32::from(n);
            if left < 0 {
                return Err(Oversubscribed);
            }
        }
        let root = root_limit.min(max as u32);
        self.root = root;
        self.entries.clear();
        self.entries.resize(1 << root, INVALID | root << 16);

        // Symbols in canonical order: by length, then by value.
        let mut offset = [0u16; MAX_LENGTH + 2];
        for length in 1..=MAX_LENGTH {
            offset[length + 1] = offset[length] + count[length];
        }
        let mut sorted = [0u16; 704];
        for (symbol, &length) in lengths.iter().enumerate() {
            if length != 0 {
                sorted[offset[length as usize] as usize] = symbol as u16;
                offset[length as usize] += 1;
            }
        }

        let mut remaining = count;
        let mut code: u32 = 0;
        let mut next = 0;
        let mut prefix = u32::MAX;
        let (mut base, mut width) = (0, 0);
        for length in 1..=max as u32 {
            for _ in 0..count[length as usize] {
                let symbol = u32::from(sorted[next]);
                next += 1;
                let reversed = reverse(code, length);
                let entry = symbol | length << 16;
                if length <= root {
                    let mut index = reversed;
                    while index < 1 << root {
                        self.entries[index as usize] = entry;
                        index += 1 << length;
                    }
                } else {
                    let low = reversed & ((1 << root) - 1);
                    if low != prefix {
                        // A new secondary table, wide enough for every code
                        // left that shares this prefix, as zlib sizes them.
                        prefix = low;
                        width = length - root;
                        let mut space: i32 = 1 << width;
                        while width + root < max as u32 {
                            space -= i32::from(remaining[(width + root) as usize]);
                            if space <= 0 {
                                break;
                            }
                            width += 1;
                            space <<= 1;
                        }
                        base = self.entries.len() as u32;
                        self.entries.resize(
                            self.entries.len() + (1 << width),
                            INVALID | (root + width) << 16,
                        );
                        self.entries[low as usize] = LINK | width << 16 | base;
                    }
                    let mut index = reversed >> root;
                    while index < 1 << width {
                        self.entries[(base + index) as usize] = entry;
                        index += 1 << (length - root);
                    }
                }
                remaining[length as usize] -= 1;
                code += 1;
            }
            code <<= 1;
        }
        Ok(if left == 0 {
            Fill::Complete
        } else {
            Fill::Incomplete { max: max as u32 }
        })
    }

    /// Rebuilds the table as a code of one symbol that reads no bits, as
    /// Brotli's single-symbol codes are. O(1).
    pub(super) fn single(&mut self, symbol: u16) {
        self.root = 0;
        self.entries.clear();
        self.entries.push(u32::from(symbol));
    }

    /// The entry the bits select: symbol or `None` when no code matches,
    /// and the code's length.
    #[inline]
    fn lookup(&self, bits: u64) -> (Option<u16>, u32) {
        let mut entry = self.entries[(bits as u32 & ((1 << self.root) - 1)) as usize];
        if entry & LINK != 0 {
            let width = entry >> 16 & 0x1f;
            let index = (bits >> self.root) as u32 & ((1 << width) - 1);
            entry = self.entries[((entry & 0xffff) + index) as usize];
        }
        let symbol = if entry & INVALID == 0 {
            Some(entry as u16)
        } else {
            None
        };
        (symbol, entry >> 16 & 0x1f)
    }

    /// Decodes the symbol whose code starts `at` bits into the reader's
    /// buffer, pulling input as needed, without consuming it: `None` when
    /// the input ends first, else the symbol, or `None` for bits no code
    /// matches, and the code's length.
    #[inline]
    pub(super) fn decode_at(&self, reader: &mut Reader, at: u32) -> Option<(Option<u16>, u32)> {
        reader.fill(at + MAX_LENGTH as u32);
        loop {
            let (symbol, length) = self.lookup(reader.peek(at));
            if at + length <= reader.count() {
                return Some((symbol, length));
            }
            // The input ended: pull what is needed, byte by byte.
            if !reader.fill(reader.count() + 1) {
                return None;
            }
        }
    }
}

/// The low `length` bits of `code` in reverse order.
#[inline]
fn reverse(code: u32, length: u32) -> u32 {
    (code as u16).reverse_bits() as u32 >> (16 - length)
}

#[cfg(test)]
mod tests {
    use super::super::bits::{Bits, Reader};
    use super::*;

    /// Decodes `input` with `table` until it runs out. O(n) for n bits.
    fn decode_all(table: &Table, input: &[u8]) -> Vec<Option<u16>> {
        let mut reader = Reader::new(Bits::default(), input);
        let mut symbols = Vec::new();
        while let Some((symbol, length)) = table.decode_at(&mut reader, 0) {
            symbols.push(symbol);
            reader.consume(length);
            if symbol.is_none() {
                break;
            }
        }
        symbols
    }

    /// Packs codes, given most significant bit first as text, into bytes
    /// least significant bit first. O(n) for n bits.
    fn pack(codes: &[&str]) -> Vec<u8> {
        let mut bytes = Vec::new();
        let mut at = 0;
        for code in codes {
            for bit in code.bytes() {
                if at % 8 == 0 {
                    bytes.push(0);
                }
                bytes[at / 8] |= (bit - b'0') << (at % 8);
                at += 1;
            }
        }
        bytes
    }

    #[test]
    fn assigns_canonical_codes_as_rfc_1951_example() {
        // RFC 1951 section 3.2.2: lengths (3, 3, 3, 3, 3, 2, 4, 4) give
        // A 010, B 011, C 100, D 101, E 110, F 00, G 1110, H 1111.
        let mut table = Table::new();
        assert_eq!(
            table.build(&[3, 3, 3, 3, 3, 2, 4, 4], 10).unwrap(),
            Fill::Complete
        );
        let input = pack(&["1111", "00", "010", "1110", "110", "011", "100", "101"]);
        let symbols: Vec<_> = decode_all(&table, &input).into_iter().take(8).collect();
        assert_eq!(symbols, [7, 5, 0, 6, 4, 1, 2, 3].map(Some));
    }

    #[test]
    fn links_secondary_tables_for_codes_past_the_root() {
        // A 0, B 10, C 110, D 1110, E 11110, F 11111 with a 2-bit root.
        let mut table = Table::new();
        assert_eq!(table.build(&[1, 2, 3, 4, 5, 5], 2).unwrap(), Fill::Complete);
        assert_eq!(table.root, 2);
        // One root entry links to a 3-bit secondary table holding C to F.
        assert_eq!(table.entries.len(), 4 + 8);
        let input = pack(&["11111", "110", "0", "11110", "10", "1110"]);
        let symbols: Vec<_> = decode_all(&table, &input).into_iter().take(6).collect();
        assert_eq!(symbols, [5, 2, 0, 4, 1, 3].map(Some));
    }

    #[test]
    fn sizes_each_secondary_table_by_the_codes_sharing_its_prefix() {
        // Every code but 0 shares the prefix 1 past a 1-bit root, in one
        // secondary table as wide as the longest of them.
        let lengths = [1, 3, 3, 3, 4, 4];
        let mut table = Table::new();
        assert_eq!(table.build(&lengths, 1).unwrap(), Fill::Complete);
        let input = pack(&["0", "100", "101", "110", "1110", "1111"]);
        let symbols: Vec<_> = decode_all(&table, &input).into_iter().take(6).collect();
        assert_eq!(symbols, [0, 1, 2, 3, 4, 5].map(Some));
    }

    #[test]
    fn reports_incomplete_and_rejects_oversubscribed_lengths() {
        let mut table = Table::new();
        assert_eq!(
            table.build(&[1, 0, 0], 10).unwrap(),
            Fill::Incomplete { max: 1 }
        );
        // The unused code 1 decodes to nothing.
        assert_eq!(decode_all(&table, &pack(&["0", "1"])), [Some(0), None]);
        assert!(table.build(&[1, 1, 1], 10).is_err());
        assert!(table.build(&[2, 2, 2, 2, 3], 10).is_err());
        assert_eq!(
            table.build(&[0, 0], 10).unwrap(),
            Fill::Incomplete { max: 0 }
        );
    }

    #[test]
    fn decodes_a_single_symbol_from_no_bits() {
        let mut table = Table::new();
        table.single(42);
        let mut reader = Reader::new(Bits::default(), &[]);
        assert_eq!(table.decode_at(&mut reader, 0), Some((Some(42), 0)));
    }

    #[test]
    fn waits_for_the_bits_a_code_needs_at_the_end_of_input() {
        let mut table = Table::new();
        table.build(&[1, 2, 3, 3], 10).unwrap();
        // 111 needs three bits; two arrive.
        let mut reader = Reader::new(Bits::default(), &[]);
        assert_eq!(table.decode_at(&mut reader, 0), None);
        let mut reader = Reader::new(Bits::default(), &[0b1100_0110]);
        assert_eq!(table.decode_at(&mut reader, 0), Some((Some(0), 1)));
        assert_eq!(table.decode_at(&mut reader, 1), Some((Some(2), 3)));
        assert_eq!(table.decode_at(&mut reader, 6), None);
    }
}
