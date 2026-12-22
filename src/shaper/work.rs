//! What a run may do and what a check may read, counted as they go. The
//! limits are first values, to be measured before they are fixed.

use std::cell::Cell;

/// The levels of lookups that a rule may call one inside another (N9).
pub(super) const LEVELS: u8 = 32;

/// The characters of a syllable at most.
pub(super) const SYLLABLE: usize = 128;

/// The work and the glyphs that a run has left, or the bytes that the check
/// of a table has. One run shares it by reference.
#[derive(Debug)]
pub(super) struct Work {
    /// In sixteenths, and one more, so that the whole amount can be spent.
    left: Cell<u64>,
    /// The most glyphs of the run.
    glyphs: usize,
}

impl Work {
    /// For a run of `characters`, the context not counted.
    pub fn of_run(characters: usize) -> Work {
        Work::new(characters, 30_000, 500_000)
    }

    /// For the check of a table of `bytes`, each structure and array charged
    /// its bytes whenever the check reaches it.
    pub fn of_check(bytes: usize) -> Work {
        Work::new(bytes, 20, 10_000)
    }

    fn new(size: usize, each: u64, more: u64) -> Work {
        let amount = (size as u64).saturating_mul(each).saturating_add(more);
        Work {
            left: Cell::new(amount.saturating_mul(16).saturating_add(1)),
            glyphs: size.saturating_mul(400).saturating_add(10_000),
        }
    }

    /// Counts `amount` as done; false once the work is spent, and from then
    /// on. Ask before an edit, never within one.
    pub fn charge(&self, amount: usize) -> bool {
        self.pass((amount as u64).saturating_mul(16))
    }

    /// Counts `things` that cost a sixteenth each: values compared, glyphs
    /// stepped over, links followed. As [`Work::charge`].
    pub fn pass(&self, things: u64) -> bool {
        self.left.set(self.left.get().saturating_sub(things));
        !self.spent()
    }

    /// Whether the run may come to hold `glyphs`; if not, its work is spent.
    pub fn allows(&self, glyphs: usize) -> bool {
        if glyphs > self.glyphs {
            self.left.set(0);
        }
        !self.spent()
    }

    /// Whether nothing may be done any more, nor kept for a later run.
    pub fn spent(&self) -> bool {
        self.left.get() == 0
    }

    /// The sixteenths left, for tests of what a pass costs.
    #[cfg(test)]
    pub fn left(&self) -> u64 {
        self.left.get()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_charge_past_the_amount_spends_it_for_good() {
        // 500.000 and 30.000 for each of two characters.
        let work = Work::of_run(2);
        assert!(work.charge(559_999));
        assert!(work.pass(16));
        assert!(!work.spent());
        assert!(!work.pass(1));
        assert!(work.spent());
        assert!(!work.charge(0));
        assert!(!work.allows(1));
        assert!(!Work::of_run(2).charge(usize::MAX));
        assert!(Work::of_run(usize::MAX).charge(1 << 40));
    }

    #[test]
    fn a_glyph_past_the_limit_spends_the_work() {
        let work = Work::of_run(3);
        assert!(work.allows(11_200));
        assert!(!work.allows(11_201));
        assert!(work.spent());
        assert!(!work.allows(1));
    }

    #[test]
    fn a_check_may_read_twenty_times_its_table() {
        let work = Work::of_check(100);
        assert!(work.charge(12_000));
        assert!(!work.charge(1));
    }
}
