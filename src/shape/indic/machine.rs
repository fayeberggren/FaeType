//! The Indic syllable machine (`docs/design.md`, Shaping): it splits a
//! run's categories into consonant syllables, vowel syllables, standalone
//! clusters (on NBSP, a placeholder, or a dotted circle), symbol
//! clusters, broken clusters (marks without a base), and single
//! characters outside syllables, taking at each position the longest
//! match, the earlier kind first on a tie. Microsoft's specifications
//! give the consonant, vowel, and standalone grammars ("Find next
//! syllable in the input"); this grammar extends them as the conformance
//! data requires: any number of half or subjoined consonants and of
//! matras, ZWJ or ZWNJ before a syllable modifier, and symbols and broken
//! clusters, which take marks without forming syllables. A spacing
//! syllable modifier (SmPst) alone is no broken cluster but a character
//! outside syllables, so it takes no dotted circle.
//!
//! The grammar, over [`Category`]:
//!
//! ```text
//! c         = C | Ra
//! z         = ZWJ | ZWNJ
//! sm        = SM | SmPst
//! nukta     = (ZWNJ? RS)? (N N?)?
//! reph      = Ra H | Repha
//! consonant = c ZWJ? nukta
//! halant    = z? H (ZWJ N?)?
//! matra     = z* (M | sm? MPst) N? H?
//! modifiers = (z? sm sm? ZWNJ?)? A*
//! rest      = (halant consonant)* CM? (halant | H ZWNJ | matra*) modifiers
//!
//! consonant syllable = (Repha | CS)? consonant rest
//! vowel syllable     = reph? V nukta (ZWJ | rest)
//! standalone cluster = ((Repha | CS)? Placeholder | reph? DottedCircle) nukta rest
//! symbol cluster     = Symbol N? modifiers
//! broken cluster     = reph? nukta rest
//! ```
//!
//! `grammar.rs` compiles it into the machine that finds the syllables,
//! with the joiners, which `z*` repeats, as its loops.

use std::sync::OnceLock;

use super::super::grammar::{Grammar, Machine, alt, opt, seq, star};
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

use Category::*;

/// The set of `categories`, as bits by their values. O(categories).
fn set(categories: &[Category]) -> u64 {
    categories
        .iter()
        .fold(0, |set, &category| set | 1 << category as u8)
}

fn one(categories: &[Category]) -> Grammar {
    Grammar::One(set(categories))
}

fn z() -> Grammar {
    one(&[Zwj, Zwnj])
}

fn sm() -> Grammar {
    one(&[Sm, SmPst])
}

fn nukta() -> Grammar {
    seq([
        opt(seq([opt(one(&[Zwnj])), one(&[RegisterShifter])])),
        opt(seq([one(&[N]), opt(one(&[N]))])),
    ])
}

fn reph() -> Grammar {
    alt([seq([one(&[Ra]), one(&[H])]), one(&[Repha])])
}

fn consonant() -> Grammar {
    seq([one(&[C, Ra]), opt(one(&[Zwj])), nukta()])
}

fn halant() -> Grammar {
    seq([opt(z()), one(&[H]), opt(seq([one(&[Zwj]), opt(one(&[N]))]))])
}

fn matra() -> Grammar {
    seq([
        star(z()),
        alt([one(&[M]), seq([opt(sm()), one(&[MPst])])]),
        opt(one(&[N])),
        opt(one(&[H])),
    ])
}

fn modifiers() -> Grammar {
    seq([
        opt(seq([opt(z()), sm(), opt(sm()), opt(one(&[Zwnj]))])),
        star(one(&[A])),
    ])
}

fn rest() -> Grammar {
    seq([
        star(seq([halant(), consonant()])),
        opt(one(&[Cm])),
        alt([halant(), seq([one(&[H]), one(&[Zwnj])]), star(matra())]),
        modifiers(),
    ])
}

/// The machine of the kinds of syllable, compiled on first use.
fn machine() -> &'static Machine {
    static MACHINE: OnceLock<Machine> = OnceLock::new();
    MACHINE.get_or_init(|| {
        let standalone = alt([
            seq([opt(one(&[Repha, Cs])), one(&[Placeholder])]),
            seq([opt(reph()), one(&[DottedCircle])]),
        ]);
        let kinds = [
            (
                Kind::Consonant,
                seq([opt(one(&[Repha, Cs])), consonant(), rest()]),
            ),
            (
                Kind::Vowel,
                seq([opt(reph()), one(&[V]), nukta(), alt([one(&[Zwj]), rest()])]),
            ),
            (Kind::Standalone, seq([standalone, nukta(), rest()])),
            (
                Kind::Symbol,
                seq([one(&[Symbol]), opt(one(&[N])), modifiers()]),
            ),
            (Kind::NonIndic, one(&[SmPst])),
            (Kind::Broken, seq([opt(reph()), nukta(), rest()])),
        ];
        Machine::new(
            &kinds.map(|(kind, grammar)| (kind as u8, grammar)),
            Kind::NonIndic as u8,
            set(&[Zwj, Zwnj]),
        )
    })
}

/// The syllables of `categories`, values of [`Category`]: each one's end
/// and [`Kind`], in order, covering every position. O(n).
pub fn syllables(categories: &[u8]) -> Vec<(usize, u8)> {
    machine().syllables(categories)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kinds(categories: &[Category]) -> Vec<(usize, Kind)> {
        let values: Vec<u8> = categories.iter().map(|&category| category as u8).collect();
        let found = syllables(&values).into_iter();
        found
            .map(|(end, kind)| (end, Kind::from_u8(kind)))
            .collect()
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
        // Any number of matras belong to it.
        assert_eq!(kinds(&[C, M, M, M, M, M]), [(6, Kind::Consonant)]);
    }

    #[test]
    fn marks_without_a_base_are_broken_clusters() {
        assert_eq!(kinds(&[M]), [(1, Kind::Broken)]);
        assert_eq!(kinds(&[Sm, Sm]), [(2, Kind::Broken)]);
        // A spacing modifier needs no base, but may have one.
        assert_eq!(kinds(&[SmPst]), [(1, Kind::NonIndic)]);
        assert_eq!(kinds(&[C, M, SmPst]), [(3, Kind::Consonant)]);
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
