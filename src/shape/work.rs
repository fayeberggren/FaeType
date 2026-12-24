//! What a run may do and what a check may read, counted as they go.
//!
//! What a run does is weighed by the instructions that it takes, so that a font
//! gets as far with one kind of work as with another: a unit is about 400,
//! counted with fonts made to repeat one kind each.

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
    /// For a run of `characters`, the context not counted: 65.000 for each of the
    /// first 5.000, which may all be the dearest letters of a font, and 2.200 for
    /// each of the rest. No letters are known to need more in any font but those
    /// for Duployan (`docs/design.md`, Work and its limits).
    pub fn of_run(characters: usize) -> Work {
        let first = characters.min(5_000) as u64;
        let rest = characters as u64 - first;
        let rest = rest.saturating_mul(2_200);
        Work::new(characters, rest.saturating_add(65_000 * first))
    }

    /// For the check of a table of `bytes`, each structure and array charged
    /// its bytes whenever the check reaches it.
    pub fn of_check(bytes: usize) -> Work {
        Work::new(bytes, (bytes as u64).saturating_mul(44))
    }

    /// With `amount` to do, and 10.000 more.
    fn new(size: usize, amount: u64) -> Work {
        let amount = amount.saturating_add(10_000);
        Work {
            left: Cell::new(amount.saturating_mul(16).saturating_add(1)),
            glyphs: size.saturating_mul(400).saturating_add(10_000),
        }
    }

    /// A sixteenth of what is left, counted apart, for what a run can do without.
    pub fn share(&self) -> Work {
        Work {
            left: Cell::new(self.left.get() / 16),
            ..*self
        }
    }

    /// Counts `amount` as done: the bytes that a check reads, or what subtables
    /// do at a glyph where they begin. False once the work is spent, and from
    /// then on. Ask before an edit, never within one.
    pub fn charge(&self, amount: usize) -> bool {
        self.pass((amount as u64).saturating_mul(16))
    }

    /// Counts `questions` that cost a quarter each: what a glyph is to a
    /// subtable, a rule or `GDEF`, and which lookup a rule names. As
    /// [`Work::charge`].
    pub fn ask(&self, questions: usize) -> bool {
        self.pass((questions as u64).saturating_mul(4))
    }

    /// Counts `things` that cost a sixteenth each: values compared, links
    /// followed, glyphs that a pass goes by, a search looks at or an edit moves.
    /// As [`Work::charge`].
    pub fn pass(&self, things: u64) -> bool {
        self.left.set(self.left.get().saturating_sub(things));
        !self.spent()
    }

    /// Counts what a load of an outline took in `units` of the decoder's, of about
    /// 120 instructions each. As [`Work::charge`].
    pub fn load(&self, units: u64) -> bool {
        self.pass(5 * units)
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

    /// The sixteenths left.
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
        // 10.000, and 65.000 for each of two characters.
        let work = Work::of_run(2);
        assert!(work.charge(139_999));
        assert!(work.ask(3) && work.pass(4));
        assert!(!work.spent());
        assert!(!work.pass(1));
        assert!(work.spent());
        assert!(!work.charge(0));
        assert!(!work.allows(1));
        assert!(!Work::of_run(2).charge(usize::MAX));
        assert!(Work::of_run(usize::MAX).charge(1 << 40));
    }

    #[test]
    fn a_long_run_may_do_less_for_each_further_character() {
        let units = |characters| Work::of_run(characters).left() / 16;
        assert_eq!(units(4_999), 324_945_000);
        assert_eq!(units(5_000), 325_010_000);
        assert_eq!(units(5_001), 325_012_200);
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
    fn a_check_may_read_forty_four_times_its_table() {
        let work = Work::of_check(100);
        assert!(work.charge(14_400));
        assert!(!work.charge(1));
    }
}
