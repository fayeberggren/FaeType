//! Glyphs kept in a few bits, to rule out most of the questions about them.

/// Some glyphs, by the last 8 bits of their numbers: it may hold others too.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Sieve([u64; 4]);

impl Sieve {
    pub const ALL: Sieve = Sieve([u64::MAX; 4]);

    /// O(glyphs).
    pub fn of(glyphs: impl Iterator<Item = u16>) -> Sieve {
        let mut sieve = Sieve::default();
        glyphs.for_each(|glyph| sieve.add(glyph, true));
        sieve
    }

    /// Adds `glyph` if it `counts`.
    pub fn add(&mut self, glyph: u16, counts: bool) {
        self.0[usize::from(glyph >> 6 & 3)] |= u64::from(counts) << (glyph & 63);
    }

    /// Adds the glyphs from `first` to `last` (which isn't before it) to `self`, and
    /// their last 6 bits to `narrow`. O(1).
    #[inline(always)]
    pub fn add_range_into(&mut self, narrow: &mut u64, mut first: u16, last: u16) {
        if first == last {
            let bit = 1_u64 << (first & 63);
            self.0[usize::from(first >> 6 & 3)] |= bit;
            *narrow |= bit;
            return;
        }
        // Behind 256 glyphs come the same bits again.
        let last = last.min(first.saturating_add(255));
        loop {
            let end = last.min(first | 63);
            let mask = u64::MAX >> (63 - (end - first)) << (first & 63);
            self.0[usize::from(first >> 6 & 3)] |= mask;
            *narrow |= mask;
            if end == last {
                return;
            }
            first = end + 1;
        }
    }

    #[cfg(test)]
    pub fn add_all(&mut self, other: &Sieve) {
        (self.0.iter_mut().zip(other.0)).for_each(|(own, more)| *own |= more);
    }

    pub fn may_hold(&self, glyph: u16) -> bool {
        self.0[usize::from(glyph >> 6 & 3)] >> (glyph & 63) & 1 != 0
    }

    pub fn may_meet(&self, other: &Sieve) -> bool {
        self.0.iter().zip(other.0).any(|(a, b)| a & b != 0)
    }

    /// The same by the last 6 bits alone: bit `glyph & 63` for each.
    #[cfg(test)]
    pub fn narrow(&self) -> u64 {
        self.0.iter().fold(0, |all, word| all | word)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_range_adds_what_its_glyphs_add_one_by_one() {
        let ends = [
            0, 1, 62, 63, 64, 65, 127, 128, 254, 255, 256, 319, 320, 700, 65_535,
        ];
        for first in ends {
            for last in ends.into_iter().filter(|&last| last >= first) {
                let mut sieve = Sieve::default();
                let mut narrow = 0;
                sieve.add_range_into(&mut narrow, first, last);
                assert_eq!(sieve, Sieve::of(first..=last), "{first} to {last}");
                assert_eq!(narrow, sieve.narrow(), "{first} to {last}");
            }
        }
    }

    #[test]
    fn a_sieve_holds_its_glyphs_and_those_with_the_same_last_bits() {
        let mut sieve = Sieve::of([7, 0x1C5].into_iter());
        let held = |sieve: &Sieve| -> Vec<u16> {
            (0..256).filter(|&glyph| sieve.may_hold(glyph)).collect()
        };
        assert_eq!(held(&sieve), [7, 0xC5]);
        assert!(sieve.may_hold(0xFF07));
        assert_eq!(sieve.narrow(), 1 << 7 | 1 << 5);

        let other = Sieve::of([8].into_iter());
        assert!(!sieve.may_meet(&other) && sieve.may_meet(&Sieve::ALL));
        sieve.add_all(&other);
        sieve.add(9, false);
        assert_eq!(held(&sieve), [7, 8, 0xC5]);
        assert!(sieve.may_meet(&other));
    }
}
