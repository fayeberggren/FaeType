//! Canonical prefix code tables for DEFLATE and Brotli, whose codes are
//! read least significant bit first.
//!
//! A table has a primary level indexed by its first `root` bits, at most
//! the caller's root limit and the longest code, and a secondary table for
//! each primary entry whose codes are longer. An entry holds a symbol and
//! the code's total length, or a link to a secondary table and its index
//! width; entries no code reaches are invalid, with the length of the bits
//! that select them, so a decoder knows them only once it holds those bits.

use super::bits::{Reader, Writer};

/// The longest code either format allows.
pub(super) const MAX_LENGTH: usize = 15;

/// The most symbols a code has: Brotli's insert-and-copy lengths.
const MAX_SYMBOLS: usize = 704;

/// Ends a list of symbols.
const END: u16 = u16::MAX;

const SECONDARY: u32 = 1 << 24;
const INVALID: u32 = 1 << 25;

#[derive(Clone)]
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
    /// symbol, with a primary level of at most `root_limit` bits. The codes
    /// are RFC 1951's (3.2.2): in the order of their lengths, and of their
    /// symbols within a length, each the one before it plus one, with zeros
    /// appended to reach its length.
    ///
    /// A table starts as one entry and doubles for each bit of its index: a
    /// copy of itself answers for that bit set, which no shorter code reads.
    /// So each code is written once. O(s + e) for s symbols and e entries.
    pub(super) fn build(
        &mut self,
        lengths: &[u8],
        root_limit: u32,
    ) -> Result<Fill, Oversubscribed> {
        // A list of the symbols of each length, ascending.
        let mut first = [END; MAX_LENGTH + 1];
        let mut next = [END; MAX_SYMBOLS];
        for (symbol, &length) in lengths.iter().enumerate().rev() {
            next[symbol] = first[usize::from(length)];
            first[usize::from(length)] = symbol as u16;
        }
        let max = (1..=MAX_LENGTH).rfind(|&length| first[length] != END);
        let max = max.unwrap_or(0) as u32;
        let root = root_limit.min(max);
        self.root = root;
        self.entries.clear();
        self.entries.push(INVALID | root << 16);
        // The secondary table being filled, and the code bits it tells apart
        // with the root's.
        let (mut start, mut depth) = (0, 0);
        let mut code = Some(0);
        for length in 1..=max {
            if length <= root {
                self.entries.extend_from_within(..);
            }
            let mut symbol = first[length as usize];
            while symbol != END {
                let bits = code.ok_or(Oversubscribed)?;
                let mut at = bits as usize;
                if length > root {
                    // Codes that share their root bits follow each other,
                    // the first with zeros after them.
                    let index = at >> root;
                    if index == 0 {
                        (start, depth) = (self.entries.len(), root);
                        self.entries.push(INVALID | max << 16);
                    }
                    if depth < length {
                        while depth < length {
                            self.entries.extend_from_within(start..);
                            depth += 1;
                        }
                        self.entries[at & ((1 << root) - 1)] =
                            SECONDARY | (depth - root) << 16 | start as u32;
                    }
                    at = start + index;
                }
                self.entries[at] = length << 16 | u32::from(symbol);
                code = successor(bits, length);
                symbol = next[usize::from(symbol)];
            }
        }
        Ok(match code {
            None => Fill::Complete,
            Some(_) => Fill::Incomplete { max },
        })
    }

    /// Rebuilds the table as a code of one symbol that reads no bits, as
    /// Brotli's single-symbol codes are. O(1).
    pub(super) fn single(&mut self, symbol: u16) {
        self.root = 0;
        self.entries.clear();
        self.entries.push(u32::from(symbol));
    }

    /// The symbol of a code that has no other. O(1).
    pub(super) fn only(&self) -> Option<u16> {
        (self.root == 0).then(|| self.entries[0] as u16)
    }

    /// The entry the bits select: symbol or `None` when no code matches,
    /// and the code's length.
    #[inline]
    fn lookup(&self, bits: u64) -> (Option<u16>, u32) {
        let mut entry = self.entries[(bits as u32 & ((1 << self.root) - 1)) as usize];
        if entry & SECONDARY != 0 {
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
    /// matches, and the code's length. Inlined, it makes inflating cost 37 %
    /// fewer instructions.
    #[inline(always)]
    pub(super) fn decode_at(&self, reader: &mut Reader, at: u32) -> Option<(Option<u16>, u32)> {
        reader.fill(at + MAX_LENGTH as u32);
        let (symbol, length) = self.lookup(reader.peek(at));
        (at + length <= reader.count()).then_some((symbol, length))
    }
}

/// The symbols of a code by its lengths, those of a length in ascending
/// order: `N` is 16 more than the symbols there may be.
pub(super) struct Lists<const N: usize> {
    /// The symbol after each one of the same length, and from `N − 16` on the
    /// first of each length; [`END`] for a symbol without a code.
    next: [u16; N],
    /// The last symbol of each length, or its place in `next` without one.
    last: [u16; MAX_LENGTH + 1],
}

/// The bit of a table entry that reads as no symbol with a value, its sign:
/// a [`LINK`], bits that no code has, or what the format marks with it.
pub(super) const SPECIAL: u32 = 1 << 31;

/// The bits of an entry that leads to the entries of longer codes: how many
/// bits after the root's tell those apart, from bit 8, and where they start,
/// from bit 16.
const LINK: u32 = SPECIAL | 1 << 30;

/// The numbers below 2¹¹ with their bits in reverse.
static REVERSED: [u16; 1 << 11] = {
    let mut reversed = [0; 1 << 11];
    let mut i = 0;
    while i < reversed.len() {
        reversed[i] = (i as u16).reverse_bits() >> 5;
        i += 1;
    }
    reversed
};

impl<const N: usize> Lists<N> {
    pub(super) fn new() -> Self {
        Lists {
            next: [END; N],
            last: std::array::from_fn(|length| (N - 16 + length) as u16),
        }
    }

    /// Adds `symbol`, above those there of the same `length`, 1 to 15. O(1).
    #[inline(always)]
    pub(super) fn push(&mut self, symbol: usize, length: usize) {
        let last = std::mem::replace(&mut self.last[length & 15], symbol as u16);
        self.next[usize::from(last)] = symbol as u16;
    }

    /// Whether `symbol` has a code. O(1).
    pub(super) fn has(&self, symbol: u16) -> bool {
        self.next[usize::from(symbol)] != END || self.last.contains(&symbol)
    }

    /// Fills `table` for [`find`] with a root of `root` bits, 4 to 11. Codes
    /// are RFC 1951's (3.2.2): in the order of their lengths, and of their
    /// symbols within a length, each the one before it plus one, with zeros
    /// appended to reach its length. An entry is `entry` of its symbol, plus
    /// its code's length in the lowest byte and again in the second. The
    /// entries for longer codes follow the 2^`root` of the root, up to
    /// 2^(15 − `root`) for each 16 − `root` symbols; the table has room for
    /// them. Bits that no code has find [`SPECIAL`], unless the code is
    /// incomplete with codes longer than the root.
    ///
    /// The root starts as two entries and doubles for each further bit of its
    /// index: a copy of itself answers for that bit set, which no shorter
    /// code reads. So each code is written once. O(s + e) for s symbols and e
    /// entries.
    #[inline(always)]
    pub(super) fn build(
        &self,
        table: &mut [u32],
        root: usize,
        entry: impl Fn(usize) -> u32,
    ) -> Result<Fill, Oversubscribed> {
        // The next code with zeros up to 15 bits, and what no code reaches.
        let mut code = 0;
        const FULL: usize = 1 << MAX_LENGTH;
        let mut max = 0;
        let mut size = 1;
        table[0] = SPECIAL;
        for length in 1..=root {
            if code > 0 {
                table.copy_within(..size, size);
            } else {
                table[size..2 * size].fill(SPECIAL);
            }
            size *= 2;
            for symbol in self.symbols(length) {
                let at = REVERSED[code >> 4 & 0x7ff];
                table[usize::from(at)] = entry(symbol) + length as u32 * 0x101;
                code += FULL >> length;
                max = length;
            }
            if code > FULL {
                return Err(Oversubscribed);
            }
        }
        // The entries being filled for the codes that share their first bits,
        // and how many bits tell them apart.
        let (mut start, mut end, mut width) = (0, size, 0);
        for length in root + 1..=MAX_LENGTH {
            for symbol in self.symbols(length) {
                if code >= FULL {
                    return Err(Oversubscribed);
                }
                let after = (code & ((FULL >> root) - 1)) << (root - 4);
                if after == 0 {
                    (start, end, width) = (end, end + 1, 0);
                }
                if width < length - root {
                    while width < length - root {
                        table.copy_within(start..end, end);
                        end += end - start;
                        width += 1;
                    }
                    let first = usize::from(REVERSED[code >> 4]) & (size - 1);
                    table[first] = LINK | (start << 16 | width << 8) as u32;
                }
                let at = start + usize::from(REVERSED[after]);
                table[at] = entry(symbol) + length as u32 * 0x101;
                code += FULL >> length;
                max = length;
            }
        }
        Ok(if code == FULL {
            Fill::Complete
        } else {
            Fill::Incomplete { max: max as u32 }
        })
    }

    /// The symbols of `length`, ascending. O(1), and O(1) for each.
    #[inline(always)]
    fn symbols(&self, length: usize) -> impl Iterator<Item = usize> {
        let last = self.last[length & 15];
        let mut at = (N - 16 + length) as u16;
        std::iter::from_fn(move || {
            (at != last).then(|| {
                at = self.next[usize::from(at)];
                at.into()
            })
        })
    }
}

/// The entry of the code `bits` start with, in a table that [`Lists::build`]
/// filled with a root of `root` bits. O(1).
#[inline(always)]
pub(super) fn find(table: &[u32], root: usize, bits: u64) -> u32 {
    let entry = table[bits as usize & ((1 << root) - 1)];
    if entry & LINK != LINK {
        return entry;
    }
    let after = (bits >> root) as u32 & ((1 << (entry >> 8 & 15)) - 1);
    table[((entry >> 16 & 0x3fff) + after) as usize]
}

/// Lengths of at most `limit` bits for the codes of symbols that occur
/// `counts` times, 0 for those that do not, such that all symbols together
/// take the fewest bits: the package-merge algorithm (L. Larmore and
/// D. Hirschberg, "A fast algorithm for optimal length-limited Huffman
/// codes", 1990). A single symbol gets the length 1. `limit` bits must
/// tell the symbols that occur apart. O(s log s + s × limit) for s symbols.
pub(super) fn code_lengths(counts: &[u32], limit: usize) -> Vec<u8> {
    let mut lengths = vec![0; counts.len()];
    let mut symbols: Vec<usize> = (0..counts.len()).filter(|&s| counts[s] > 0).collect();
    symbols.sort_by_key(|&symbol| counts[symbol]);
    if let [only] = symbols[..] {
        lengths[only] = 1;
        return lengths;
    }
    debug_assert!(symbols.len() <= 1 << limit);
    // The items of each length, lightest first, as whether each is a symbol:
    // the symbols merged with the pairs of the length after it.
    let mut levels: Vec<Vec<bool>> = Vec::with_capacity(limit);
    let mut pairs: Vec<u64> = Vec::new();
    for _ in 0..limit {
        let mut weights = Vec::with_capacity(symbols.len() + pairs.len());
        let mut level = Vec::with_capacity(symbols.len() + pairs.len());
        let mut leaves = symbols.iter().map(|&s| u64::from(counts[s])).peekable();
        let mut packages = pairs.iter().copied().peekable();
        loop {
            let leaf = match (leaves.peek(), packages.peek()) {
                (Some(leaf), Some(package)) => leaf <= package,
                (Some(_), None) => true,
                (None, Some(_)) => false,
                (None, None) => break,
            };
            level.push(leaf);
            weights.extend(if leaf { leaves.next() } else { packages.next() });
        }
        pairs = weights.chunks_exact(2).map(|w| w[0] + w[1]).collect();
        levels.push(level);
    }
    // The 2 s − 2 lightest items of length 1; each pair among them takes two
    // items of the next length, and each symbol among them one bit more.
    let mut taken = (2 * symbols.len()).saturating_sub(2);
    for level in levels.iter().rev() {
        let leaves = level[..taken].iter().filter(|&&leaf| leaf).count();
        for &symbol in &symbols[..leaves] {
            lengths[symbol] += 1;
        }
        taken = 2 * (taken - leaves);
    }
    lengths
}

/// A prefix code to write with: each symbol's code, its most significant
/// bit lowest, and length.
#[derive(Debug)]
pub(super) struct Code {
    pub(super) lengths: Vec<u8>,
    codes: Vec<u16>,
}

impl Code {
    /// The code of these lengths, RFC 1951's canonical one ([`Table::build`]).
    /// O(s) for s symbols.
    pub(super) fn new(lengths: Vec<u8>) -> Self {
        let mut codes = vec![0; lengths.len()];
        let mut next = Some(0);
        for length in 1..=MAX_LENGTH as u8 {
            for (code, _) in codes
                .iter_mut()
                .zip(&lengths)
                .filter(|(_, l)| **l == length)
            {
                let bits = next.expect("the lengths fit");
                *code = bits as u16;
                next = successor(bits, u32::from(length));
            }
        }
        Code { lengths, codes }
    }

    /// Writes `symbol`. O(1).
    #[inline]
    pub(super) fn write(&self, out: &mut Writer, symbol: usize) {
        out.bits(self.codes[symbol].into(), self.lengths[symbol].into());
    }
}

/// The code of `length` bits that counts one up from `code`, both with their
/// most significant bit lowest, or `None` after the last, all ones. O(1).
#[inline]
fn successor(code: u32, length: u32) -> Option<u32> {
    let zeros = !code & ((1 << length) - 1);
    let last = 1 << zeros.checked_ilog2()?;
    Some(code & (last - 1) | last)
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

    /// The bits that symbols occurring `counts` times take with `lengths`.
    fn bits(counts: &[u32], lengths: &[u8]) -> u32 {
        let each = counts.iter().zip(lengths);
        each.map(|(&count, &length)| count * u32::from(length))
            .sum()
    }

    /// The fewest bits that codes of up to `limit` bits take, by trying each
    /// length of each symbol. O(limit^s) for s symbols.
    fn fewest(counts: &[u32], limit: usize, lengths: &mut Vec<u8>) -> u32 {
        if lengths.len() == counts.len() {
            let space = lengths
                .iter()
                .map(|&length| 1u32 << (limit as u32 - u32::from(length)));
            let fits = space.sum::<u32>() <= 1 << limit;
            return if fits {
                bits(counts, lengths)
            } else {
                u32::MAX
            };
        }
        let tried = (1..=limit as u8).map(|length| {
            lengths.push(length);
            let bits = fewest(counts, limit, lengths);
            lengths.pop();
            bits
        });
        tried.min().unwrap()
    }

    #[test]
    fn gives_the_lengths_that_take_the_fewest_bits() {
        for counts in [
            [1, 1, 1, 1, 1],
            [1, 2, 4, 8, 16],
            [100, 1, 1, 50, 3],
            [5, 5, 5, 5, 1000],
        ] {
            for limit in 3..=5 {
                let lengths = code_lengths(&counts, limit);
                let expected = fewest(&counts, limit, &mut Vec::new());
                assert_eq!(bits(&counts, &lengths), expected, "{counts:?} {limit}");
                assert_eq!(Table::new().build(&lengths, 5).unwrap(), Fill::Complete);
            }
        }
        // Fibonacci counts would take 17 bits.
        let mut counts = vec![0, 1, 1];
        for i in 1..18 {
            counts.push(counts[i] + counts[i + 1]);
        }
        let lengths = code_lengths(&counts, 15);
        assert_eq!(lengths.iter().max(), Some(&15));
        assert_eq!(Table::new().build(&lengths, 10).unwrap(), Fill::Complete);
        assert_eq!(code_lengths(&[0, 0, 9], 15), [0, 0, 1]);
        assert_eq!(code_lengths(&[0, 0], 15), [0, 0]);
    }

    #[test]
    fn writes_the_codes_that_a_table_reads() {
        let lengths = vec![3, 3, 3, 3, 3, 2, 4, 4];
        let mut table = Table::new();
        table.build(&lengths, 10).unwrap();
        let code = Code::new(lengths);
        let mut out = Writer::default();
        for symbol in [7, 5, 0, 6, 1, 2, 3, 4] {
            code.write(&mut out, symbol);
        }
        let symbols = decode_all(&table, out.align());
        assert_eq!(symbols[..8], [7, 5, 0, 6, 1, 2, 3, 4].map(Some));
    }
}
