//! Synthetic test corpora for the DEFLATE, Brotli, and Huffman unit tests.

#[cfg(test)]
pub(super) mod tests {
    /// `length` bytes below `bound` from a xorshift generator seeded by
    /// `seed`. O(n).
    pub fn random(seed: u32, bound: u32, length: usize) -> Vec<u8> {
        let mut state = seed;
        let next = |_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state % bound) as u8
        };
        (0..length).map(next).collect()
    }

    /// Data that takes an encoder through its cases: nothing, single bytes,
    /// matches of every length about where they are cut, blocks of unlike
    /// bytes, and copies that cross where the input is cut.
    pub fn samples() -> Vec<Vec<u8>> {
        let mut samples = vec![
            vec![],
            vec![7],
            vec![1, 2],
            (0..=255).collect(),
            random(1, 256, 300),
            random(2, 256, 70_000),
            random(3, 3, 5000),
            vec![0; (1 << 20) + 1],
            random(4, 256, 1000).repeat(1200),
        ];
        // Runs a byte apart, about the longest copies and matches.
        for length in (1..20).chain(250..270).chain(510..525) {
            samples.push([vec![9; length], random(length as u32, 256, 9)].concat());
        }
        // A long match that starts within a copy from elsewhere.
        let (before, long) = (random(7, 256, 60), random(8, 256, 3000));
        let parts = [&before, &long[..100], &random(9, 256, 50), &long];
        samples.push([&parts.concat(), &random(10, 256, 50)[..], &before, &long].concat());
        // Up to 100 stretches of bytes of their own.
        let stretch = |i: u32| {
            random(i + 1, 2 + i % 40, 700)
                .into_iter()
                .map(move |b| b + i as u8)
        };
        samples.push((0..100).flat_map(stretch).collect());
        samples
    }
}
