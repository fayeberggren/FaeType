//! Syllable grammars (`docs/design.md`, Shaping): a shaper's grammar for
//! each kind of syllable, over the categories of its characters, compiled
//! into a machine that splits a run into syllables, taking at each
//! position the longest match, the earlier kind first on a tie.
//!
//! Each kind's grammar is compiled once into its position automaton
//! (Glushkov's construction): a state for each place in the grammar that
//! takes one character, at most 64, so the states a match may be in are
//! one 64-bit set, and reading a character takes the states that may
//! follow those and that accept it. A scan from a position runs each
//! kind's automaton until no state is left, keeping the last position
//! where an accepting state was. Where a repetition passes an accepting
//! state each time it repeats, a scan reads its match and a bounded
//! lookahead. The categories a grammar repeats without that, its `loops`,
//! are skipped to the end of their run once the set stays as it is under
//! each of them.

/// A grammar over categories.
pub enum Grammar {
    /// One character of a set of categories, as bits by their values.
    One(u64),
    Seq(Vec<Grammar>),
    Alt(Vec<Grammar>),
    Opt(Box<Grammar>),
    Star(Box<Grammar>),
}

pub fn seq<const N: usize>(parts: [Grammar; N]) -> Grammar {
    Grammar::Seq(parts.into())
}

pub fn alt<const N: usize>(parts: [Grammar; N]) -> Grammar {
    Grammar::Alt(parts.into())
}

pub fn opt(part: Grammar) -> Grammar {
    Grammar::Opt(Box::new(part))
}

pub fn star(part: Grammar) -> Grammar {
    Grammar::Star(Box::new(part))
}

/// The states a part of a grammar may start and end in, and whether it
/// matches nothing.
#[derive(Clone, Copy)]
struct Fragment {
    first: u64,
    last: u64,
    nullable: bool,
}

/// A grammar's position automaton: a state for each place in it that
/// takes one character, as a bit of a 64-bit set.
struct Automaton {
    /// The states a match may start in, and those it may end in.
    first: u64,
    last: u64,
    /// The states that may follow each state.
    follow: [u64; 64],
    /// The states each category may take, by its value.
    takes: [u64; 64],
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
            takes: [0; 64],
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
                for (category, takes) in self.takes.iter_mut().enumerate() {
                    if categories >> category & 1 != 0 {
                        *takes |= state;
                    }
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

    /// Whether every category of `loops` keeps a match in `states`, of
    /// which `next` may follow. O(|loops|).
    fn stays(&self, states: u64, next: u64, mut loops: u64) -> bool {
        while loops != 0 {
            if next & self.takes[loops.trailing_zeros() as usize] != states {
                return false;
            }
            loops &= loops - 1;
        }
        true
    }

    /// The end of the longest match from `at`, if any is longer than
    /// nothing; `after_loops` holds the first position at or after each
    /// one that is not of `loops`. O(the characters read × s), runs of
    /// `loops` skipped.
    fn longest(
        &self,
        categories: &[u8],
        loops: u64,
        after_loops: &[usize],
        at: usize,
    ) -> Option<usize> {
        let mut end = None;
        let mut next = self.first;
        let mut p = at;
        while let Some(&category) = categories.get(p) {
            let states = next & self.takes[usize::from(category)];
            if states == 0 {
                break;
            }
            p += 1;
            next = self.follows(states);
            if loops >> category & 1 != 0 && self.stays(states, next, loops) {
                p = after_loops[p];
            }
            if states & self.last != 0 {
                end = Some(p);
            }
        }
        end
    }
}

/// The automata of a shaper's kinds of syllable, at most 32.
pub struct Machine {
    /// Each kind's value and automaton, in order of preference.
    kinds: Vec<(u8, Automaton)>,
    /// The kinds a syllable starting with each category may be of, by the
    /// category's value: a bit for each, by its place in `kinds`.
    starts: [u32; 64],
    /// The kind of a character no grammar matches.
    other: u8,
    loops: u64,
}

impl Machine {
    /// The machine of `kinds`, in order of preference, with `other` the
    /// kind of a character that none matches. O(Σ s × g) for grammars of
    /// s states and g parts.
    pub fn new(kinds: &[(u8, Grammar)], other: u8, loops: u64) -> Machine {
        let kinds: Vec<(u8, Automaton)> = kinds
            .iter()
            .map(|(kind, grammar)| (*kind, Automaton::new(grammar)))
            .collect();
        let mut starts = [0; 64];
        for (category, starts) in starts.iter_mut().enumerate() {
            for (place, (_, automaton)) in kinds.iter().enumerate() {
                if automaton.first & automaton.takes[category] != 0 {
                    *starts |= 1 << place;
                }
            }
        }
        Machine {
            kinds,
            starts,
            other,
            loops,
        }
    }

    /// The syllables of `categories`, values below 64: each one's end and
    /// kind, in order, covering every position. O(n × kinds).
    pub fn syllables(&self, categories: &[u8]) -> Vec<(usize, u8)> {
        let count = categories.len();
        let mut after_loops = vec![count; count + 1];
        for p in (0..count).rev() {
            after_loops[p] = if self.loops >> categories[p] & 1 != 0 {
                after_loops[p + 1]
            } else {
                p
            };
        }
        let mut out = Vec::with_capacity(count);
        let mut at = 0;
        while at < count {
            let mut best = None;
            let mut starts = self.starts[usize::from(categories[at])];
            while starts != 0 {
                let (kind, automaton) = &self.kinds[starts.trailing_zeros() as usize];
                let end = automaton.longest(categories, self.loops, &after_loops, at);
                if end > best.map(|(end, _)| end) {
                    best = end.map(|end| (end, *kind));
                }
                starts &= starts - 1;
            }
            let (end, kind) = best.unwrap_or((at + 1, self.other));
            out.push((end, kind));
            at = end;
        }
        out
    }
}
