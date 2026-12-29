//! Canonical prefix codes for DEFLATE and Brotli, whose codes are read least
//! significant bit first: the tables that decode them, and the codes to write
//! with.
//!
//! A table has a root indexed by the next bits of a stream, and after it, for
//! each entry of the root whose codes are longer, a table indexed by the bits
//! after those. What the entries hold is up to each decoder ([`Entry`]).

use super::bits::Writer;

/// The longest code either format allows.
pub(super) const MAX_LENGTH: usize = 15;

/// Ends a list of symbols.
const END: u16 = u16::MAX;

/// How a set of code lengths fills the code space.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Fill {
    Complete,
    /// Some bit sequences decode to nothing; `max` is the longest length.
    Incomplete {
        max: usize,
    },
}

/// The code lengths ask for more codes than lengths of up to 15 bits hold.
#[derive(Debug)]
pub(super) struct Oversubscribed;

/// The most entries that a table of `symbols` takes with a root of `root` bits.
/// The codes of one length that share their first `root` bits are as many as
/// their entries. Only where a length starts are there more, up to 2^w entries
/// for each width w up to 15 − `root`, and where an incomplete code ends.
pub(super) const fn room(symbols: usize, root: usize) -> usize {
    (1 << root) + symbols + (3 << (MAX_LENGTH - root))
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

/// What the entries of a table say, in the form its decoder reads best.
pub(super) trait Entry: Copy {
    /// Of bits that no code starts with.
    const NONE: Self;

    /// Of bits that longer codes start with: `width` bits more tell those
    /// apart, whose entries follow `start` others after the root's.
    fn link(start: usize, width: usize) -> Self;
}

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
        let next = [END; N];
        let last = std::array::from_fn(|length| (N - 16 + length) as u16);
        Lists { next, last }
    }

    /// Takes all symbols out, before others below `most`. O(most).
    pub(super) fn clear(&mut self, most: usize) {
        self.next[..most].fill(END);
        self.last = std::array::from_fn(|length| (N - 16 + length) as u16);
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

    /// Fills `table`, whose root the next `root` bits index, 4 to 11, and
    /// returns how much of it. Codes are RFC 1951's (3.2.2): in the order of
    /// their lengths, and of their symbols within a length, each the one
    /// before it plus one, with zeros appended to reach its length. The entry
    /// of one is `entry` of its symbol and length. Those of codes longer than
    /// the root's bits follow the 2^`root` of the root, where an
    /// [`Entry::link`] leads to them; the table has [`room`] for all. Bits
    /// that no code starts with find [`Entry::NONE`], unless the code is
    /// incomplete with codes longer than the root.
    ///
    /// The root starts as two entries and doubles for each further bit of its
    /// index: a copy of itself answers for that bit set, which no shorter
    /// code reads. So each code is written once. O(s + e) for s symbols and e
    /// entries.
    #[inline(always)]
    pub(super) fn build<E: Entry>(
        &self,
        table: &mut [E],
        root: usize,
        entry: impl Fn(usize, usize) -> E,
    ) -> Result<(Fill, usize), Oversubscribed> {
        // The next code with zeros up to 15 bits, and what no code reaches.
        let mut code = 0;
        const FULL: usize = 1 << MAX_LENGTH;
        let mut max = 0;
        let mut size = 1;
        table[0] = E::NONE;
        for length in 1..=root {
            if code > 0 {
                table.copy_within(..size, size);
            } else {
                table[size..2 * size].fill(E::NONE);
            }
            size *= 2;
            for symbol in self.symbols(length) {
                let at = REVERSED[code >> 4 & 0x7ff];
                table[usize::from(at)] = entry(symbol, length);
                code += FULL >> length;
                max = length;
            }
            if code > FULL {
                return Err(Oversubscribed);
            }
        }
        // The entries for the codes that share their first bits with the last
        // one, and how many bits tell them apart: as many as the first of
        // these codes needs, and more once a longer one follows.
        let (mut start, mut end, mut width) = (0, size, 0);
        for length in root + 1..=MAX_LENGTH {
            for symbol in self.symbols(length) {
                if code >= FULL {
                    return Err(Oversubscribed);
                }
                let first = usize::from(REVERSED[code >> 4]) & (size - 1);
                let after = (code & ((FULL >> root) - 1)) << (root - 4);
                if after == 0 {
                    width = length - root;
                    (start, end) = (end, end + (1 << width));
                    table[first] = E::link(start - size, width);
                } else if width < length - root {
                    while width < length - root {
                        table.copy_within(start..end, end);
                        end += end - start;
                        width += 1;
                    }
                    table[first] = E::link(start - size, width);
                }
                let at = start + usize::from(REVERSED[after]);
                table[at] = entry(symbol, length);
                code += FULL >> length;
                max = length;
            }
        }
        let fill = if code == FULL {
            Fill::Complete
        } else {
            Fill::Incomplete { max }
        };
        Ok((fill, end))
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

/// Largest alphabet supported by [`fast_code_lengths`]: Brotli's 704 commands.
pub(super) const MAX_ALPHABET: usize = 704;

/// Stack-allocated length-limited Huffman code lengths (≤ `limit` bits) for
/// `counts` (at most [`MAX_ALPHABET`] symbols), written into `out` (`out.len()
/// == counts.len()`). Builds the exact Huffman tree in O(s) via two sorted
/// queues and clamps depths exceeding `limit` while restoring an exact Kraft
/// sum of 2^`limit`. O(s log s) for s symbols, zero heap allocations.
pub(super) fn fast_code_lengths(counts: &[u32], limit: usize, out: &mut [u8]) {
    debug_assert_eq!(counts.len(), out.len());
    debug_assert!(counts.len() <= MAX_ALPHABET);
    debug_assert!(limit <= MAX_LENGTH);
    out.fill(0);
    let mut leaves = [(0u32, 0u16); MAX_ALPHABET];
    let mut n = 0usize;
    for (sym, &count) in counts.iter().enumerate() {
        if count > 0 {
            leaves[n] = (count, sym as u16);
            n += 1;
        }
    }
    if n == 0 {
        return;
    }
    if n == 1 {
        out[usize::from(leaves[0].1)] = 1;
        return;
    }
    if n == 2 {
        out[usize::from(leaves[0].1)] = 1;
        out[usize::from(leaves[1].1)] = 1;
        return;
    }
    leaves[..n].sort_unstable_by_key(|&(count, _)| count);
    // Two-queue Huffman tree construction (van Leeuwen): internal nodes are
    // produced in non-decreasing weight order.
    let mut node_weight = [0u64; MAX_ALPHABET];
    let mut node_parent = [0u16; MAX_ALPHABET];
    let mut leaf_parent = [0u16; MAX_ALPHABET];
    let mut leaf_i = 0usize;
    let mut node_head = 0usize;
    for node_i in 0..(n - 1) {
        let mut combined = 0u64;
        for _ in 0..2 {
            let take_leaf = leaf_i < n
                && (node_head == node_i || u64::from(leaves[leaf_i].0) <= node_weight[node_head]);
            if take_leaf {
                combined += u64::from(leaves[leaf_i].0);
                leaf_parent[leaf_i] = node_i as u16;
                leaf_i += 1;
            } else {
                combined += node_weight[node_head];
                node_parent[node_head] = node_i as u16;
                node_head += 1;
            }
        }
        node_weight[node_i] = combined;
    }
    let mut node_depth = [0u16; MAX_ALPHABET];
    for node_i in (0..(n - 2)).rev() {
        node_depth[node_i] = node_depth[usize::from(node_parent[node_i])] + 1;
    }
    let mut bl_count = [0u32; MAX_LENGTH + 1];
    let mut max_depth = 0usize;
    for &parent in &leaf_parent[..n] {
        let depth = usize::from(node_depth[usize::from(parent)]) + 1;
        if depth > max_depth {
            max_depth = depth;
        }
        bl_count[depth.min(limit)] += 1;
    }
    if max_depth > limit {
        // Restore exact Kraft sum == 1 << limit after clamping depths > limit.
        let full = 1u64 << limit;
        let mut kraft = 0u64;
        for d in 1..=limit {
            kraft += u64::from(bl_count[d]) << (limit - d);
        }
        while kraft > full {
            let mut d = limit - 1;
            while bl_count[d] == 0 {
                d -= 1;
            }
            bl_count[d] -= 1;
            bl_count[d + 1] += 1;
            kraft -= 1u64 << (limit - 1 - d);
        }
        while kraft < full {
            let rem = full - kraft;
            let mut d = limit;
            while d >= 2 && (bl_count[d] == 0 || (1u64 << (limit - d)) > rem) {
                d -= 1;
            }
            bl_count[d] -= 1;
            bl_count[d - 1] += 1;
            kraft += 1u64 << (limit - d);
        }
    }
    // Assign shorter lengths to higher-frequency symbols.
    let mut idx = n;
    for len in 1..=limit {
        let count = bl_count[len] as usize;
        for _ in 0..count {
            idx -= 1;
            out[usize::from(leaves[idx].1)] = len as u8;
        }
    }
}

/// Builds bit-reversed canonical RFC 1951 prefix codes into `codes` for
/// `lengths`. O(s) for s symbols, zero heap allocations.
pub(super) fn canonical_codes(lengths: &[u8], codes: &mut [u16]) {
    debug_assert_eq!(lengths.len(), codes.len());
    let mut bl_count = [0u32; MAX_LENGTH + 1];
    for &len in lengths {
        bl_count[usize::from(len)] += 1;
    }
    bl_count[0] = 0;
    let mut next_code = [0u32; MAX_LENGTH + 1];
    let mut code = 0u32;
    for bits in 1..=MAX_LENGTH {
        code = (code + bl_count[bits - 1]) << 1;
        next_code[bits] = code;
    }
    for (out, &len) in codes.iter_mut().zip(lengths) {
        if len > 0 {
            let c = next_code[usize::from(len)];
            next_code[usize::from(len)] = c + 1;
            *out = (c as u16).reverse_bits() >> (16 - len);
        } else {
            *out = 0;
        }
    }
}

/// A prefix code to write with: each symbol's code, its most significant
/// bit lowest, and length.
#[derive(Debug)]
pub(super) struct Code {
    pub(super) lengths: Vec<u8>,
    codes: Vec<u16>,
}

impl Code {
    /// The code of these lengths, RFC 1951's canonical one ([`Lists::build`]).
    /// O(s) for s symbols.
    pub(super) fn new(lengths: Vec<u8>) -> Self {
        let mut codes = vec![0; lengths.len()];
        canonical_codes(&lengths, &mut codes);
        Code { lengths, codes }
    }

    /// Writes `symbol`. O(1).
    #[inline]
    pub(super) fn write(&self, out: &mut Writer, symbol: usize) {
        out.bits(self.codes[symbol].into(), self.lengths[symbol].into());
    }
}

#[cfg(test)]
mod tests {
    use super::super::matches::tests::random;
    use super::*;

    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Read {
        Nothing,
        Symbol(usize, usize),
        Link(usize, usize),
    }

    impl Entry for Read {
        const NONE: Read = Read::Nothing;

        fn link(start: usize, width: usize) -> Read {
            Read::Link(start, width)
        }
    }

    /// The table with a root of `root` bits for the code of these lengths. O(as
    /// for [`Lists::build`]).
    fn table(lengths: &[u8], root: usize) -> Result<(Fill, Vec<Read>), Oversubscribed> {
        let mut lists = Lists::<{ 704 + 16 }>::new();
        for (symbol, &length) in lengths.iter().enumerate() {
            if length > 0 {
                lists.push(symbol, length.into());
            }
        }
        let mut table = vec![Read::Nothing; room(lengths.len(), root)];
        let (fill, end) = lists.build(&mut table, root, Read::Symbol)?;
        table.truncate(end);
        Ok((fill, table))
    }

    /// Decodes `count` symbols, or up to bits that no code starts with, from
    /// `bits`. O(count).
    fn decode(table: &[Read], root: usize, mut bits: u64, count: usize) -> Vec<Option<usize>> {
        let mut symbols = Vec::new();
        while symbols.len() < count && symbols.last() != Some(&None) {
            let mut read = table[bits as usize % (1 << root)];
            if let Read::Link(start, width) = read {
                let after = (bits >> root) as usize % (1 << width);
                read = table[(1 << root) + start + after];
            }
            symbols.push(match read {
                Read::Symbol(symbol, length) => {
                    bits >>= length;
                    Some(symbol)
                }
                Read::Nothing => None,
                Read::Link(..) => panic!("a link leads to a link"),
            });
        }
        symbols
    }

    /// Packs codes, given most significant bit first as text, least
    /// significant bit first. O(n) for n bits.
    fn pack(codes: &[&str]) -> u64 {
        let bits = codes.concat();
        let bits = bits.bytes().rev();
        bits.fold(0, |packed, bit| packed << 1 | u64::from(bit - b'0'))
    }

    #[test]
    fn assigns_canonical_codes_as_rfc_1951_example() {
        // RFC 1951 section 3.2.2: lengths (3, 3, 3, 3, 3, 2, 4, 4) give
        // A 010, B 011, C 100, D 101, E 110, F 00, G 1110, H 1111.
        let (fill, table) = table(&[3, 3, 3, 3, 3, 2, 4, 4], 10).unwrap();
        assert_eq!(fill, Fill::Complete);
        let input = pack(&["1111", "00", "010", "1110", "110", "011", "100", "101"]);
        assert_eq!(
            decode(&table, 10, input, 8),
            [7, 5, 0, 6, 4, 1, 2, 3].map(Some)
        );
    }

    #[test]
    fn links_the_entries_of_codes_longer_than_the_root() {
        // A 0, B 10, C 110, D 1110, E 11110, F 111110, and G 111111: of the
        // last three, all behind 1111, two bits more tell which it is.
        let (fill, table) = table(&[1, 2, 3, 4, 5, 6, 6], 4).unwrap();
        assert_eq!((fill, table.len()), (Fill::Complete, 16 + 4));
        assert_eq!(table[0b1111], Read::Link(0, 2));
        let input = pack(&["111111", "110", "0", "11110", "10", "111110", "1110"]);
        assert_eq!(decode(&table, 4, input, 7), [6, 2, 0, 4, 1, 5, 3].map(Some));
    }

    #[test]
    fn reads_the_codes_that_it_writes_for_any_lengths() {
        for seed in 1..=300 {
            // Codes split in two until they are as many as there are symbols,
            // and then up to two of them left out.
            let mut random = random(seed, 256, 4 * 704).into_iter().map(usize::from);
            let mut byte = || random.next().unwrap();
            let mut next = |below: usize| (byte() << 8 | byte()) % below;
            let symbols = [2, 5, 30, 286, 520, 704][seed as usize % 6];
            let mut lengths = vec![1, 1];
            while lengths.len() < symbols {
                // The latest are the longest.
                let at = lengths.len() - 1 - next(lengths.len().min(1 + seed as usize));
                if lengths[at] < MAX_LENGTH as u8 {
                    lengths[at] += 1;
                    lengths.push(lengths[at]);
                } else {
                    let shortest = (0..lengths.len()).min_by_key(|&at| lengths[at]).unwrap();
                    lengths[shortest] += 1;
                    lengths.push(lengths[shortest]);
                }
            }
            let left_out = seed as usize % 3;
            for _ in 0..left_out {
                let at = next(symbols);
                lengths[at] = 0;
            }
            let code = Code::new(lengths.clone());
            for root in 4..=11 {
                let (fill, table) = table(&lengths, root).unwrap();
                assert_eq!(fill == Fill::Complete, left_out == 0);
                for (symbol, &length) in lengths.iter().enumerate().filter(|(_, l)| **l > 0) {
                    let mut out = Writer::default();
                    code.write(&mut out, symbol);
                    let bits = out.align().iter().rev();
                    let bits = bits.fold(0, |bits, &byte| bits << 8 | u64::from(byte));
                    for after in [0, u64::MAX] {
                        let bits = bits | after << length;
                        assert_eq!(decode(&table, root, bits, 1), [Some(symbol)]);
                    }
                }
            }
        }
    }

    #[test]
    fn reports_incomplete_and_rejects_oversubscribed_lengths() {
        let (fill, incomplete) = table(&[1, 0, 0], 10).unwrap();
        assert_eq!(fill, Fill::Incomplete { max: 1 });
        // The unused code 1 decodes to nothing.
        assert_eq!(decode(&incomplete, 10, 0b10, 9), [Some(0), None]);
        assert!(table(&[1, 1, 1], 10).is_err());
        assert!(table(&[2, 2, 2, 2, 3], 10).is_err());
        assert!(table(&[1, 1, 12], 10).is_err());
        let (fill, _) = table(&[0, 0], 10).unwrap();
        assert_eq!(fill, Fill::Incomplete { max: 0 });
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
                assert_eq!(table(&lengths, 5).unwrap().0, Fill::Complete);
            }
        }
        // Fibonacci counts would take 17 bits.
        let mut counts = vec![0, 1, 1];
        for i in 1..18 {
            counts.push(counts[i] + counts[i + 1]);
        }
        let lengths = code_lengths(&counts, 15);
        assert_eq!(lengths.iter().max(), Some(&15));
        assert_eq!(table(&lengths, 10).unwrap().0, Fill::Complete);
        assert_eq!(code_lengths(&[0, 0, 9], 15), [0, 0, 1]);
        assert_eq!(code_lengths(&[0, 0], 15), [0, 0]);
        // `fast_code_lengths` produces complete, valid codes within `limit`.
        let mut fast = vec![0u8; counts.len()];
        fast_code_lengths(&counts, 15, &mut fast);
        assert!(fast.iter().all(|&l| l <= 15));
        assert_eq!(table(&fast, 10).unwrap().0, Fill::Complete);
        let mut single = [0u8; 3];
        fast_code_lengths(&[0, 0, 9], 15, &mut single);
        assert_eq!(single, [0, 0, 1]);
        let mut empty = [9u8; 2];
        fast_code_lengths(&[0, 0], 15, &mut empty);
        assert_eq!(empty, [0, 0]);
    }
}
