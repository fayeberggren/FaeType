//! The Indic syllable machine (`docs/design.md`, Shaping): it splits a
//! run's categories into consonant syllables, vowel syllables, standalone
//! clusters (on NBSP, a placeholder, or a dotted circle), symbol
//! clusters, broken clusters (marks without a base), and single
//! characters outside syllables, taking at each position the longest
//! match, the earlier kind first on a tie. Microsoft's specifications
//! give the consonant, vowel, and standalone grammars ("Find next
//! syllable in the input"); this grammar extends them as the conformance
//! data requires: any number of half or subjoined consonants, up to four
//! matras, ZWJ or ZWNJ before a syllable modifier, and symbols and broken
//! clusters, which take marks without forming syllables.
//!
//! The grammar, over [`Category`]:
//!
//! ```text
//! c         = C | Ra
//! z         = ZWJ | ZWNJ
//! nukta     = (ZWNJ? RS)? (N N?)?
//! reph      = Ra H | Repha
//! consonant = c ZWJ? nukta
//! halant    = z? H (ZWJ N?)?
//! matra     = z* (M | SM? MPst) N? H?
//! modifiers = (z? SM SM? ZWNJ?)? A*
//! rest      = (halant consonant)* CM? (halant | H ZWNJ | matra{0,4}) modifiers
//!
//! consonant syllable = (Repha | CS)? consonant rest
//! vowel syllable     = reph? V nukta (ZWJ | rest)
//! standalone cluster = ((Repha | CS)? Placeholder | reph? DottedCircle) nukta rest
//! symbol cluster     = Symbol N? modifiers
//! broken cluster     = reph? nukta rest
//! ```
//!
//! Matching keeps the set of positions each part may end at. Every
//! repetition consumes one character of a class its optional parts never
//! contain (a halant and a consonant, a matra, a Vedic sign), so the
//! sets of successive repetitions are disjoint and increasing and stay a
//! few positions wide; the joiners before a matra are skipped in one
//! step. A scan from a position so reads its match and a bounded
//! lookahead.

use super::category::Category;

/// The kinds of syllable, in the machine's order of preference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Kind {
    Consonant,
    Vowel,
    Standalone,
    Symbol,
    Broken,
    NonIndic,
}

impl Kind {
    const ALL: [Kind; 6] = [
        Kind::Consonant,
        Kind::Vowel,
        Kind::Standalone,
        Kind::Symbol,
        Kind::Broken,
        Kind::NonIndic,
    ];

    /// The kind stored as `value`, NonIndic for a value of none. O(1).
    pub fn from_u8(value: u8) -> Kind {
        Kind::ALL
            .get(usize::from(value))
            .copied()
            .unwrap_or(Kind::NonIndic)
    }
}

/// Positions a part of the grammar may end at, sorted and distinct.
type Set = Vec<usize>;

/// Adds the sorted set `new` to `all`, merging it into the elements of
/// `all` from `new`'s first on: the repetitions' sets follow each other,
/// so those are few. O(log |all| + the merged elements).
fn extend_sorted(all: &mut Set, new: &[usize]) {
    let Some(&first) = new.first() else {
        return;
    };
    let split = all.partition_point(|&p| p < first);
    let tail = all.split_off(split);
    all.extend(union(&tail, new));
}

/// The union of sorted sets `a` and `b`. O(|a| + |b|).
fn union(a: &[usize], b: &[usize]) -> Set {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    while i < a.len() || j < b.len() {
        let next = match (a.get(i), b.get(j)) {
            (Some(&x), Some(&y)) if x < y => {
                i += 1;
                x
            }
            (Some(&x), Some(&y)) if y < x => {
                j += 1;
                y
            }
            (Some(&x), Some(_)) => {
                i += 1;
                j += 1;
                x
            }
            (Some(&x), None) => {
                i += 1;
                x
            }
            (None, Some(&y)) => {
                j += 1;
                y
            }
            (None, None) => unreachable!("the loop condition"),
        };
        out.push(next);
    }
    out
}

struct Machine<'a> {
    categories: &'a [Category],
    /// The first position at or after each one that is not a joiner.
    after_joiners: Vec<usize>,
}

use Category::*;

impl Machine<'_> {
    /// The positions after one character `accept` takes at a position of
    /// `set`. O(|set|).
    fn one(&self, set: &[usize], accept: impl Fn(Category) -> bool) -> Set {
        set.iter()
            .filter(|&&p| self.categories.get(p).is_some_and(|&c| accept(c)))
            .map(|&p| p + 1)
            .collect()
    }

    /// `set` with the positions after an optional character. O(|set|).
    fn maybe(&self, set: &[usize], accept: impl Fn(Category) -> bool) -> Set {
        union(set, &self.one(set, accept))
    }

    /// `nukta = (ZWNJ? RS)? (N N?)?`. O(|set|).
    fn nukta(&self, set: &[usize]) -> Set {
        let shifter = self.one(&self.maybe(set, |c| c == Zwnj), |c| c == RegisterShifter);
        let set = union(set, &shifter);
        let one = self.one(&set, |c| c == N);
        let two = self.one(&one, |c| c == N);
        union(&set, &union(&one, &two))
    }

    /// `consonant = c ZWJ? nukta`. O(|set|).
    fn consonant(&self, set: &[usize]) -> Set {
        let consonant = self.one(set, |c| matches!(c, C | Ra));
        self.nukta(&self.maybe(&consonant, |c| c == Zwj))
    }

    /// `halant = z? H (ZWJ N?)?`. O(|set|).
    fn halant(&self, set: &[usize]) -> Set {
        let halant = self.one(&self.maybe(set, Category::is_joiner), |c| c == H);
        let joined = self.maybe(&self.one(&halant, |c| c == Zwj), |c| c == N);
        union(&halant, &joined)
    }

    /// `matra = z* (M | SM? MPst) N? H?`, the joiners skipped in one
    /// step, since only the position after them can take a matra.
    /// O(|set|).
    fn matra(&self, set: &[usize]) -> Set {
        let mut start: Set = set.iter().map(|&p| self.after_joiners[p]).collect();
        start.dedup();
        let post = self.one(&self.maybe(&start, |c| c == Sm), |c| c == MPst);
        let matra = union(&self.one(&start, |c| c == M), &post);
        let matra = self.maybe(&matra, |c| c == N);
        self.maybe(&matra, |c| c == H)
    }

    /// `modifiers = (z? SM SM? ZWNJ?)? A*`. O(|set| + the Vedic signs
    /// read).
    fn modifiers(&self, set: &[usize]) -> Set {
        let modifier = self.one(&self.maybe(set, Category::is_joiner), |c| c == Sm);
        let modifier = self.maybe(&self.maybe(&modifier, |c| c == Sm), |c| c == Zwnj);
        let set = union(set, &modifier);
        // Each repetition reads one Vedic sign, so the repetitions'
        // positions follow each other.
        let mut all = set.clone();
        let mut frontier = set;
        loop {
            frontier = self.one(&frontier, |c| c == A);
            if frontier.is_empty() {
                break;
            }
            extend_sorted(&mut all, &frontier);
        }
        all
    }

    /// `rest = (halant consonant)* CM? (halant | H ZWNJ | matra{0,4})
    /// modifiers`. O(|set| + the characters read).
    fn rest(&self, set: &[usize]) -> Set {
        // Each repetition reads one halant and one consonant, so its
        // positions follow the earlier ones'.
        let mut chain = set.to_vec();
        let mut frontier = set.to_vec();
        loop {
            frontier = self.consonant(&self.halant(&frontier));
            if frontier.is_empty() {
                break;
            }
            extend_sorted(&mut chain, &frontier);
        }
        let medial = self.maybe(&chain, |c| c == Cm);
        let final_halant = union(
            &self.halant(&medial),
            &self.one(&self.one(&medial, |c| c == H), |c| c == Zwnj),
        );
        let mut matras = medial.clone();
        let mut frontier = medial;
        for _ in 0..4 {
            frontier = self.matra(&frontier);
            extend_sorted(&mut matras, &frontier);
        }
        self.modifiers(&union(&final_halant, &matras))
    }

    /// `reph = Ra H | Repha`, as an optional prefix. O(|set|).
    fn maybe_reph(&self, set: &[usize]) -> Set {
        let ra_halant = self.one(&self.one(set, |c| c == Ra), |c| c == H);
        union(set, &union(&ra_halant, &self.one(set, |c| c == Repha)))
    }

    /// The end of the longest syllable of `kind` from `at`, if any is
    /// longer than nothing. O(the characters read).
    fn longest(&self, kind: Kind, at: usize) -> Option<usize> {
        let start = vec![at];
        let ends = match kind {
            Kind::Consonant => {
                let set = self.maybe(&start, |c| matches!(c, Repha | Cs));
                self.rest(&self.consonant(&set))
            }
            Kind::Vowel => {
                let vowel = self.nukta(&self.one(&self.maybe_reph(&start), |c| c == V));
                union(&self.one(&vowel, |c| c == Zwj), &self.rest(&vowel))
            }
            Kind::Standalone => {
                let prefixed = self.maybe(&start, |c| matches!(c, Repha | Cs));
                let placeholder = self.one(&prefixed, |c| c == Placeholder);
                let circle = self.one(&self.maybe_reph(&start), |c| c == DottedCircle);
                self.rest(&self.nukta(&union(&placeholder, &circle)))
            }
            Kind::Symbol => {
                let symbol = self.maybe(&self.one(&start, |c| c == Symbol), |c| c == N);
                self.modifiers(&symbol)
            }
            Kind::Broken => self.rest(&self.nukta(&self.maybe_reph(&start))),
            Kind::NonIndic => return None,
        };
        ends.last().copied().filter(|&end| end > at)
    }
}

/// The syllables of `categories`: each one's end and kind, in order,
/// covering every position. O(n).
pub fn syllables(categories: &[Category]) -> Vec<(usize, Kind)> {
    let count = categories.len();
    let mut after_joiners = vec![count; count + 1];
    for p in (0..count).rev() {
        after_joiners[p] = if categories[p].is_joiner() {
            after_joiners[p + 1]
        } else {
            p
        };
    }
    let machine = Machine {
        categories,
        after_joiners,
    };
    let mut out = Vec::new();
    let mut at = 0;
    while at < count {
        let mut best = (at + 1, Kind::NonIndic);
        for kind in [
            Kind::Consonant,
            Kind::Vowel,
            Kind::Standalone,
            Kind::Symbol,
            Kind::Broken,
        ] {
            if let Some(end) = machine.longest(kind, at) {
                if end > best.0 || (end == best.0 && best.1 == Kind::NonIndic) {
                    best = (end, kind);
                }
            }
        }
        out.push(best);
        at = best.0;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kinds(categories: &[Category]) -> Vec<(usize, Kind)> {
        syllables(categories)
    }

    #[test]
    fn consonants_join_through_halants() {
        // KA H SSA I: one consonant syllable.
        assert_eq!(kinds(&[C, H, C, M]), [(4, Kind::Consonant)]);
        // RA H KA: reph and base.
        assert_eq!(kinds(&[Ra, H, C]), [(3, Kind::Consonant)]);
        // A halant and ZWNJ end a syllable; the next starts after.
        assert_eq!(
            kinds(&[C, H, Zwnj, C, M]),
            [(3, Kind::Consonant), (5, Kind::Consonant)]
        );
        // Any number of consonants form one syllable.
        let mut long = [C, H].repeat(33);
        long.extend([C, M]);
        assert_eq!(kinds(&long), [(68, Kind::Consonant)]);
    }

    #[test]
    fn marks_without_a_base_are_broken_clusters() {
        assert_eq!(kinds(&[M]), [(1, Kind::Broken)]);
        assert_eq!(
            kinds(&[C, M, M, M, M, M]),
            [(5, Kind::Consonant), (6, Kind::Broken)]
        );
        assert_eq!(kinds(&[Sm, Sm]), [(2, Kind::Broken)]);
        // A reph without a base takes its marks as a broken cluster.
        assert_eq!(kinds(&[Ra, H, M]), [(3, Kind::Broken)]);
        // Joiners alone are no syllable.
        assert_eq!(
            kinds(&[Zwj, Zwj]),
            [(1, Kind::NonIndic), (2, Kind::NonIndic)]
        );
    }

    #[test]
    fn vowels_placeholders_and_symbols() {
        // O ZWJ candrabindu: the joiner before the syllable modifier.
        assert_eq!(kinds(&[V, Zwj, Sm]), [(3, Kind::Vowel)]);
        assert_eq!(kinds(&[V, Zwj]), [(2, Kind::Vowel)]);
        assert_eq!(kinds(&[Placeholder, M]), [(2, Kind::Standalone)]);
        assert_eq!(kinds(&[Ra, H, DottedCircle]), [(3, Kind::Standalone)]);
        assert_eq!(kinds(&[Symbol, Sm, A]), [(3, Kind::Symbol)]);
        assert_eq!(kinds(&[X, C]), [(1, Kind::NonIndic), (2, Kind::Consonant)]);
        // A syllable modifier may come before Gurmukhi II.
        assert_eq!(kinds(&[C, Sm, MPst]), [(3, Kind::Consonant)]);
    }

    #[test]
    fn long_joiner_runs_scan_in_linear_time() {
        // From each joiner the scan skips the run in one step and finds
        // no matra.
        let mut run = vec![Zwj; 100_000];
        run.push(C);
        let found = kinds(&run);
        assert_eq!(found.len(), 100_001);
        assert_eq!(found.last(), Some(&(100_001, Kind::Consonant)));
        // With a matra after them, the joiners and the matra are one
        // broken cluster.
        let mut run = vec![Zwj; 100_000];
        run.push(M);
        assert_eq!(kinds(&run), [(100_001, Kind::Broken)]);
    }
}
