//! Finding earlier occurrences of the bytes at a position, for the DEFLATE
//! and Brotli encoders.

use std::ops::Range;

/// The deepest a search goes into a tree.
const MAX_DEPTH: u32 = 32;

/// The longest match looked for; one as long is taken as far as it goes.
pub(super) const LONG: usize = 256;

/// No position.
const NONE: u32 = u32::MAX;

/// A copy an encoder can make: `length` bytes from `distance` bytes back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Match {
    pub(super) length: u32,
    pub(super) distance: u32,
}

/// The positions passed so far, in one binary tree for each two bytes that
/// start there. A tree is ordered by the bytes from its positions on, those
/// before a position to its left, and each position lies below every later
/// one. So the way down to where new bytes belong meets the nearest
/// position that shares two of them, then the nearest that shares more, and
/// so on.
struct Finder<'a> {
    data: &'a [u8],
    /// The furthest a match reaches back.
    window: usize,
    roots: Vec<u32>,
    /// The left and right child of each position of the last window.
    children: Vec<[u32; 2]>,
}

impl<'a> Finder<'a> {
    fn new(data: &'a [u8], window: usize) -> Self {
        Finder {
            data,
            window,
            roots: vec![NONE; 1 << 16],
            children: vec![[NONE; 2]; window.min(data.len()) + 1],
        }
    }

    /// Adds the position `at` after all before it, and appends to `found`
    /// its matches: for each length from 2 up that the bytes from `at` on
    /// share with an earlier position, the nearest such position, listed
    /// once with the longest length it holds for. O(1): at most
    /// [`MAX_DEPTH`] positions are compared, over up to [`LONG`] bytes.
    fn add(&mut self, at: usize, found: &mut Vec<Match>) {
        let ahead = &self.data[at..self.data.len().min(at + LONG)];
        let &[first, second, ..] = ahead else {
            return;
        };
        let root = &mut self.roots[usize::from(first) << 8 | usize::from(second)];
        let mut next = std::mem::replace(root, at as u32);
        let size = self.children.len();
        // Where the subtrees before and after the new bytes hang, and how
        // many bytes every position below them shares with the new.
        let mut open = [(at % size, 0), (at % size, 1)];
        let mut shared = [0; 2];
        let mut best = 1;
        for _ in 0..MAX_DEPTH {
            let position = next as usize;
            if next == NONE || at - position > self.window {
                break;
            }
            let from = shared[0].min(shared[1]);
            let length = from + common(&self.data[position + from..], &ahead[from..]);
            if length > best {
                best = length;
                found.push(Match {
                    length: length as u32,
                    distance: (at - position) as u32,
                });
            }
            let children = self.children[position % size];
            if length == ahead.len() {
                // As far as is looked they are the same: the new position
                // takes the old one's place.
                for ((slot, side), child) in open.into_iter().zip(children) {
                    self.children[slot][side] = child;
                }
                return;
            }
            let side = usize::from(self.data[position + length] > ahead[length]);
            let (slot, hangs) = open[side];
            self.children[slot][hangs] = next;
            open[side] = (position % size, 1 - side);
            shared[side] = length;
            next = children[1 - side];
        }
        for (slot, side) in open {
            self.children[slot][side] = NONE;
        }
    }
}

/// The matches at each position of a stretch of the input.
pub(super) struct Matches<'a> {
    finder: Finder<'a>,
    /// Where the stretch starts.
    start: usize,
    found: Vec<Match>,
    /// Where each position's matches end in `found`.
    ends: Vec<u32>,
}

impl<'a> Matches<'a> {
    /// Matches in `data` that reach up to `window` back.
    pub(super) fn new(data: &'a [u8], window: usize) -> Self {
        Matches {
            finder: Finder::new(data, window),
            start: 0,
            found: Vec::new(),
            ends: Vec::new(),
        }
    }

    /// Finds the matches at each position of `range`, none that goes past
    /// its end, once every range before it was gone through. The positions
    /// within a match of [`LONG`] or more get none, nor are they found by
    /// later ones. O(n) for n positions, each up to [`MAX_DEPTH`] of
    /// [`LONG`] bytes compared.
    pub(super) fn find(&mut self, range: Range<usize>) {
        self.start = range.start;
        self.found.clear();
        self.ends.clear();
        let data = self.finder.data;
        let mut at = range.start;
        while at < range.end {
            let first = self.found.len();
            self.finder.add(at, &mut self.found);
            let found = &mut self.found[first..];
            let mut passed = 1;
            if let Some(last) = found.last_mut().filter(|last| last.length as usize == LONG) {
                let from = at - last.distance as usize;
                // Only as far as the range, or each would run to the data's end.
                let rest = &data[at + LONG..range.end.max(at + LONG)];
                last.length += common(&data[from + LONG..], rest) as u32;
                passed = (last.length as usize).min(range.end - at);
            }
            for found in found {
                found.length = found.length.min((range.end - at) as u32);
            }
            at += passed;
            self.ends.resize(at - range.start, self.found.len() as u32);
        }
    }

    /// The matches at position `at` of the range, ascending. O(1).
    pub(super) fn at(&self, at: usize) -> &[Match] {
        let at = at - self.start;
        let start = if at == 0 { 0 } else { self.ends[at - 1] };
        &self.found[start as usize..self.ends[at] as usize]
    }
}

/// How many bytes `a` and `b` start with alike. O(n) for n such bytes.
#[inline]
pub(super) fn common(a: &[u8], b: &[u8]) -> usize {
    let words = a.chunks_exact(8).zip(b.chunks_exact(8));
    let mut length = 0;
    for (x, y) in words {
        let word = |bytes: &[u8]| u64::from_le_bytes(bytes.try_into().expect("8 bytes"));
        let differ = word(x) ^ word(y);
        if differ != 0 {
            return length + (differ.trailing_zeros() / 8) as usize;
        }
        length += 8;
    }
    let rest = a[length..].iter().zip(&b[length..]);
    length + rest.take_while(|(x, y)| x == y).count()
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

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

    #[test]
    fn finds_the_nearest_match_of_each_length() {
        let data = random(5, 3, 400);
        for window in [100, 1000] {
            let mut matches = Matches::new(&data, window);
            for range in [0..150, 150..400] {
                matches.find(range.clone());
                for at in range.clone() {
                    // The nearest first, each longer than those before.
                    let mut expected: Vec<Match> = Vec::new();
                    for distance in 1..=at.min(window) {
                        let length = common(&data[at - distance..], &data[at..]);
                        let longest = expected.last().map_or(1, |last| last.length as usize);
                        if length > longest {
                            expected.push(Match {
                                length: length as u32,
                                distance: distance as u32,
                            });
                        }
                    }
                    for found in &mut expected {
                        found.length = found.length.min((range.end - at) as u32);
                    }
                    let found = matches.at(at);
                    // A tree deeper than is searched hides the furthest.
                    assert!(
                        expected.starts_with(found),
                        "at {at}: {found:?} {expected:?}"
                    );
                    assert!(found.len() == expected.len() || at > 100);
                }
            }
        }
    }

    #[test]
    fn takes_a_long_match_whole() {
        let data = [random(6, 256, 1000), random(6, 256, 1000)].concat();
        let mut matches = Matches::new(&data, 4096);
        matches.find(0..2000);
        let whole = Match {
            length: 1000,
            distance: 1000,
        };
        assert_eq!(matches.at(1000).last(), Some(&whole));
        assert!((1001..2000).all(|at| matches.at(at).is_empty()));
    }
}
