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
//! Each kind's grammar is compiled once into its position automaton
//! (Glushkov's construction): a state for each place in the grammar that
//! takes one character, at most 64, so the states a match may be in are
//! one 64-bit set, and reading a character takes the states that may
//! follow those and that accept it. A scan from a position runs each
//! kind's automaton until no state is left, keeping the last position
//! where an accepting state was. Every repetition but `z*` passes an
//! accepting state each time it repeats; at a joiner that leaves the set
//! as it is under either joiner, the scan skips to the end of the
//! joiners, so a scan reads its match and a bounded lookahead.

use std::sync::OnceLock;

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

/// A grammar over categories, as the module's grammar writes it.
enum Grammar {
    /// One character of these categories.
    One(&'static [Category]),
    Seq(Vec<Grammar>),
    Alt(Vec<Grammar>),
    Opt(Box<Grammar>),
    Star(Box<Grammar>),
}

fn one(categories: &'static [Category]) -> Grammar {
    Grammar::One(categories)
}

fn seq<const N: usize>(parts: [Grammar; N]) -> Grammar {
    Grammar::Seq(parts.into())
}

fn alt<const N: usize>(parts: [Grammar; N]) -> Grammar {
    Grammar::Alt(parts.into())
}

fn opt(part: Grammar) -> Grammar {
    Grammar::Opt(Box::new(part))
}

fn star(part: Grammar) -> Grammar {
    Grammar::Star(Box::new(part))
}

fn z() -> Grammar {
    one(&[Zwj, Zwnj])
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
        alt([one(&[M]), seq([opt(one(&[Sm])), one(&[MPst])])]),
        opt(one(&[N])),
        opt(one(&[H])),
    ])
}

fn modifiers() -> Grammar {
    seq([
        opt(seq([
            opt(z()),
            one(&[Sm]),
            opt(one(&[Sm])),
            opt(one(&[Zwnj])),
        ])),
        star(one(&[A])),
    ])
}

fn rest() -> Grammar {
    seq([
        star(seq([halant(), consonant()])),
        opt(one(&[Cm])),
        alt([
            halant(),
            seq([one(&[H]), one(&[Zwnj])]),
            seq([opt(matra()), opt(matra()), opt(matra()), opt(matra())]),
        ]),
        modifiers(),
    ])
}

/// The grammar of a kind of syllable; NonIndic has none.
fn grammar(kind: Kind) -> Option<Grammar> {
    Some(match kind {
        Kind::Consonant => seq([opt(one(&[Repha, Cs])), consonant(), rest()]),
        Kind::Vowel => seq([opt(reph()), one(&[V]), nukta(), alt([one(&[Zwj]), rest()])]),
        Kind::Standalone => seq([
            alt([
                seq([opt(one(&[Repha, Cs])), one(&[Placeholder])]),
                seq([opt(reph()), one(&[DottedCircle])]),
            ]),
            nukta(),
            rest(),
        ]),
        Kind::Symbol => seq([one(&[Symbol]), opt(one(&[N])), modifiers()]),
        Kind::Broken => seq([opt(reph()), nukta(), rest()]),
        Kind::NonIndic => return None,
    })
}

/// The states a part of a grammar may start and end in, and whether it
/// matches nothing.
#[derive(Clone, Copy)]
struct Fragment {
    first: u64,
    last: u64,
    nullable: bool,
}

/// A kind's position automaton: a state for each place in its grammar
/// that takes one character, as a bit of a 64-bit set.
struct Automaton {
    /// The states a match may start in, and those it may end in.
    first: u64,
    last: u64,
    /// The states that may follow each state.
    follow: [u64; 64],
    /// The states each category may take, by its value.
    takes: [u64; Category::ALL.len()],
    /// The states made so far.
    states: u32,
}

impl Automaton {
    /// The automaton of `grammar`. O(s × g) for s states and a grammar of
    /// g parts.
    fn new(grammar: &Grammar) -> Automaton {
        let mut automaton = Automaton {
            first: 0,
            last: 0,
            follow: [0; 64],
            takes: [0; Category::ALL.len()],
            states: 0,
        };
        let whole = automaton.add(grammar);
        automaton.first = whole.first;
        automaton.last = whole.last;
        automaton
    }

    /// Makes the states of `grammar` and links them; its fragment. O(s ×
    /// g).
    fn add(&mut self, grammar: &Grammar) -> Fragment {
        match grammar {
            Grammar::One(categories) => {
                assert!(self.states < 64, "a syllable grammar has at most 64 states");
                let state = 1 << self.states;
                self.states += 1;
                for &category in *categories {
                    self.takes[category as usize] |= state;
                }
                Fragment {
                    first: state,
                    last: state,
                    nullable: false,
                }
            }
            Grammar::Seq(parts) => {
                let mut whole = Fragment {
                    first: 0,
                    last: 0,
                    nullable: true,
                };
                for part in parts {
                    let part = self.add(part);
                    self.link(whole.last, part.first);
                    whole = Fragment {
                        first: whole.first | if whole.nullable { part.first } else { 0 },
                        last: part.last | if part.nullable { whole.last } else { 0 },
                        nullable: whole.nullable && part.nullable,
                    };
                }
                whole
            }
            Grammar::Alt(parts) => {
                let mut whole = Fragment {
                    first: 0,
                    last: 0,
                    nullable: false,
                };
                for part in parts {
                    let part = self.add(part);
                    whole = Fragment {
                        first: whole.first | part.first,
                        last: whole.last | part.last,
                        nullable: whole.nullable || part.nullable,
                    };
                }
                whole
            }
            Grammar::Opt(part) => Fragment {
                nullable: true,
                ..self.add(part)
            },
            Grammar::Star(part) => {
                let part = self.add(part);
                self.link(part.last, part.first);
                Fragment {
                    nullable: true,
                    ..part
                }
            }
        }
    }

    /// Lets each state of `from` be followed by each of `to`. O(s).
    fn link(&mut self, from: u64, to: u64) {
        let mut from = from;
        while from != 0 {
            self.follow[from.trailing_zeros() as usize] |= to;
            from &= from - 1;
        }
    }

    /// The states that may follow those of `states`. O(|states|).
    fn follows(&self, mut states: u64) -> u64 {
        let mut next = 0;
        while states != 0 {
            next |= self.follow[states.trailing_zeros() as usize];
            states &= states - 1;
        }
        next
    }

    /// The end of the longest match from `at`, if any is longer than
    /// nothing; `after_joiners` holds the first position at or after each
    /// one that is not a joiner. O(the characters read × s), joiner runs
    /// skipped.
    fn longest(
        &self,
        categories: &[Category],
        after_joiners: &[usize],
        at: usize,
    ) -> Option<usize> {
        let mut end = None;
        let mut next = self.first;
        let mut p = at;
        while let Some(&category) = categories.get(p) {
            let states = next & self.takes[category as usize];
            if states == 0 {
                break;
            }
            p += 1;
            next = self.follows(states);
            if category.is_joiner()
                && next & self.takes[Zwj as usize] == states
                && next & self.takes[Zwnj as usize] == states
            {
                // The joiners up to the next character leave the states
                // as they are.
                p = after_joiners[p];
            }
            if states & self.last != 0 {
                end = Some(p);
            }
        }
        end
    }
}

/// The kinds of syllable with their automata, in order of preference.
fn automata() -> &'static [(Kind, Automaton)] {
    static AUTOMATA: OnceLock<Vec<(Kind, Automaton)>> = OnceLock::new();
    AUTOMATA.get_or_init(|| {
        Kind::ALL
            .iter()
            .filter_map(|&kind| Some((kind, Automaton::new(&grammar(kind)?))))
            .collect()
    })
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
    let mut out = Vec::new();
    let mut at = 0;
    while at < count {
        let mut best = (at + 1, Kind::NonIndic);
        for (kind, automaton) in automata() {
            if let Some(end) = automaton.longest(categories, &after_joiners, at) {
                if end > best.0 || (end == best.0 && best.1 == Kind::NonIndic) {
                    best = (end, *kind);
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
