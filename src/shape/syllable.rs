//! The cut of a run into syllables (`clusters-of-letters.md`, Cutting the run
//! into syllables), and what the scripts that have them take each character
//! for.

#[rustfmt::skip]
#[path = "tables/syllables.rs"]
pub(super) mod tables;

use super::row::Row;
use super::{Automaton, Place, Syllable};
use crate::unicode::props;

/// What the Indic, the Khmer, the Myanmar and the Universal shaper take
/// `character` for, in this order. O(1).
pub(super) fn kinds(character: char) -> [u8; 4] {
    tables::KINDS[usize::from(props::syllable_class(character))]
}

/// Cuts the row, `turned` round or not, into syllables of `limit` characters at
/// most: at each place the longest one, and of equally long ones the first of the
/// table. Numbers them in the row. O(glyphs), and O(glyphs × limit) where long
/// starts of syllables come to nothing.
pub(super) fn cut(
    row: &mut Row,
    automaton: &Automaton,
    limit: usize,
    turned: bool,
) -> Vec<Syllable> {
    let mut syllables = Vec::new();
    let mut start = 0;
    while start < row.len() {
        let limit = match turned && is_end(row, automaton, start) {
            true => 0,
            false => limit,
        };
        let (syllable, seen, state) = longest(row, automaton, start, limit);
        if seen > syllable.end || limit > 0 && seen == start + limit {
            row.looked(start, seen);
        }
        let cluster = row.cluster(start);
        if let Some(notes) = &mut row.notes {
            notes.cuts.push((cluster, state));
        }
        let number = syllables.len() as u8;
        row.set_syllable(start..syllable.end, number, syllable.syllable_type);
        start = syllable.end;
        syllables.push(syllable);
    }
    syllables
}

/// The longest syllable at `start`. A single character always is one. In a run
/// that is turned round none goes past its cluster, as what stands behind that
/// comes before it in the text. With it the farthest place that it was found by, and
/// the state in front of that. O(limit).
fn longest(row: &Row, automaton: &Automaton, start: Place, limit: usize) -> (Syllable, Place, u8) {
    let mut syllable = Syllable {
        start,
        end: start + 1,
        syllable_type: 0,
    };
    let (mut state, mut seen) = (0, start);
    for place in start..row.len().min(start + limit) {
        seen = seen.max(place + 1);
        let kind = match (row[place].kind, automaton.unseen) {
            (kind, Some([zwnj, cgj])) if kind == zwnj => {
                let next = behind(row, place, cgj);
                seen = seen.max(next);
                if is_mark(row, place, next) { cgj } else { kind }
            }
            (kind, _) => kind,
        };
        let next = usize::from(automaton.next[state * automaton.kinds + usize::from(kind)]);
        if next == 0 || row[place].cluster < row[start].cluster {
            seen -= usize::from(seen == place + 1);
            break;
        }
        state = next;
        if automaton.ends[state] != 0 {
            syllable.end = place + 1;
            syllable.syllable_type = automaton.ends[state];
        }
    }
    (syllable, seen, state as u8)
}

/// The next character behind `place` that isn't of the kind `cgj`, or the row's
/// end. O(characters of that kind).
fn behind(row: &Row, place: Place, cgj: u8) -> Place {
    let next = (place + 1..row.len()).find(|&next| row[next].kind != cgj);
    next.unwrap_or(row.len())
}

/// Whether the row has a mark at `next` that goes with the character at `place`:
/// in a run that is turned round it has to be of its cluster. O(1).
fn is_mark(row: &Row, place: Place, next: Place) -> bool {
    next < row.len()
        && row[next].cluster >= row[place].cluster
        && props::get(row[next].character).general_category.is_mark()
}

/// Whether the character at `place` of a turned run is a ZWNJ before what it
/// ends, which is no sign that lacks a base. O(CGJs behind it).
#[cold]
fn is_end(row: &Row, automaton: &Automaton, place: Place) -> bool {
    let ends = |[zwnj, cgj]: [u8; 2]| {
        row[place].kind == zwnj && !is_mark(row, place, behind(row, place, cgj))
    };
    automaton.unseen.is_some_and(ends)
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::collections::HashSet;
    use std::ops::BitOr;

    use super::tables::{indic, khmer, myanmar, universal};
    use super::*;
    use crate::shape::Record;
    use crate::shape::work::{SYLLABLE, Work};
    use crate::tables::layout::Gdef;

    /// Nodes of a [`Table`], a bit each.
    #[derive(Clone, Copy, PartialEq, Eq, Hash)]
    struct Nodes([u128; 2]);

    const NONE: Nodes = Nodes([0, 0]);

    /// The node before the first character.
    const START: Nodes = Nodes([1, 0]);

    impl Nodes {
        fn at(place: usize) -> Nodes {
            let mut node = NONE;
            node.0[place / 128] = 1 << (place % 128);
            node
        }

        fn meet(self, other: Nodes) -> bool {
            self.0[0] & other.0[0] | self.0[1] & other.0[1] != 0
        }
    }

    impl BitOr for Nodes {
        type Output = Nodes;

        fn bitor(self, other: Nodes) -> Nodes {
            Nodes([self.0[0] | other.0[0], self.0[1] | other.0[1]])
        }
    }

    /// A table of slots as a graph. A node is a character that a slot asks
    /// for: the nodes that it may follow, and the kinds that it may have, a
    /// bit each.
    struct Table(RefCell<Vec<(Nodes, u64)>>);

    impl Table {
        /// One character of any kind.
        fn any(&self, from: Nodes) -> Nodes {
            self.node(from, u64::MAX)
        }

        /// One character of `kinds`.
        fn one(&self, from: Nodes, kinds: &[u8]) -> Nodes {
            self.node(from, kinds.iter().fold(0, |set, kind| set | 1 << kind))
        }

        fn node(&self, from: Nodes, kinds: u64) -> Nodes {
            let mut nodes = self.0.borrow_mut();
            nodes.push((from, kinds));
            Nodes::at(nodes.len() - 1)
        }

        fn maybe(&self, from: Nodes, kinds: &[u8]) -> Nodes {
            from | self.one(from, kinds)
        }

        fn many(&self, from: Nodes, kinds: &[u8]) -> Nodes {
            self.repeat(from, |from| self.one(from, kinds))
        }

        /// At most one of each.
        fn each(&self, from: Nodes, kinds: &[u8]) -> Nodes {
            kinds
                .iter()
                .fold(from, |from, &kind| self.maybe(from, &[kind]))
        }

        /// Any number of each.
        fn row(&self, from: Nodes, kinds: &[u8]) -> Nodes {
            kinds
                .iter()
                .fold(from, |from, &kind| self.many(from, &[kind]))
        }

        /// Any number of what `step` adds.
        fn repeat(&self, from: Nodes, step: impl Fn(Nodes) -> Nodes) -> Nodes {
            let first = self.0.borrow().len();
            let last = step(from);
            // What begins a step may follow the end of another.
            for (before, _) in &mut self.0.borrow_mut()[first..] {
                if before.meet(from) {
                    *before = *before | last;
                }
            }
            from | last
        }

        /// The nodes that a character of each kind leads to from `nodes`.
        fn behind(&self, nodes: Nodes) -> [Nodes; 64] {
            let mut behind = [NONE; 64];
            for (at, &(before, mut kinds)) in self.0.borrow().iter().enumerate() {
                while before.meet(nodes) && kinds != 0 {
                    let behind = &mut behind[kinds.trailing_zeros() as usize];
                    *behind = *behind | Nodes::at(at);
                    kinds &= kinds - 1;
                }
            }
            behind
        }
    }

    /// The types of a script in the order of its table, each with the nodes
    /// where such a syllable may end.
    type Types = fn(&Table) -> Vec<(u8, Nodes)>;

    fn indic_types(t: &Table) -> Vec<(u8, Nodes)> {
        use indic::kind::*;
        use indic::syllable;
        let (joiner, sign) = (&[ZWJ, ZWNJ], &[SIGN, LOOSE_SIGN]);
        let nuktas = |at| t.each(at, &[NUKTA, NUKTA]);
        let full = |at| nuktas(t.maybe(t.one(at, &[CONSONANT, RA]), &[ZWJ]));
        let link = |at| {
            let halant = t.one(t.maybe(at, joiner), &[HALANT]);
            halant | t.maybe(t.one(halant, &[ZWJ]), &[NUKTA])
        };
        let vowel_sign = |at| {
            let at = t.many(at, joiner);
            let matra = t.one(at, &[MATRA]) | t.one(t.maybe(at, sign), &[LATE_MATRA]);
            t.each(matra, &[NUKTA, HALANT])
        };
        let signs = |at| {
            let signs = t.maybe(t.one(t.maybe(at, joiner), sign), sign);
            t.many(at | t.maybe(signs, &[ZWNJ]), &[TONE])
        };
        let slots = |at| {
            let at = t.maybe(t.repeat(at, |at| full(link(at))), &[MEDIAL]);
            let zwnj = t.one(t.one(at, &[HALANT]), &[ZWNJ]);
            signs(link(at) | zwnj | t.repeat(at, vowel_sign))
        };
        let behind_reph = START | t.one(t.one(START, &[RA]), &[HALANT]) | t.one(START, &[REPHA]);
        let behind_repha = t.maybe(START, &[REPHA, STACKER]);
        let vowel = nuktas(t.one(behind_reph, &[VOWEL]));
        let standalone = t.one(behind_repha, &[PLACEHOLDER]) | t.one(behind_reph, &[CIRCLE]);
        vec![
            (syllable::LETTER, slots(full(behind_repha))),
            (syllable::LETTER, slots(vowel) | t.one(vowel, &[ZWJ])),
            (syllable::LETTER, slots(nuktas(standalone))),
            (
                syllable::FOREIGN,
                signs(t.maybe(t.one(START, &[SYMBOL]), &[NUKTA])),
            ),
            (syllable::FOREIGN, t.one(START, &[LOOSE_SIGN])),
            (syllable::BROKEN, slots(nuktas(behind_reph))),
            (syllable::FOREIGN, t.any(START)),
        ]
    }

    fn khmer_types(t: &Table) -> Vec<(u8, Nodes)> {
        use khmer::kind::*;
        use khmer::syllable;
        let (joiner, base) = (&[ZWJ, ZWNJ], &[CONSONANT, RA]);
        let full = |at| {
            let base = t.one(at, base);
            base | t.one(t.maybe(base, joiner), &[SHIFTER])
        };
        let overs = |at| t.repeat(at, |at| t.one(t.many(at, joiner), &[OVER]));
        let slots = |at| {
            let at = t.repeat(t.maybe(at, &[SHIFTER]), |at| full(t.one(at, &[HALANT])));
            let left = overs(t.maybe(overs(at), &[LEFT]));
            let below = overs(t.maybe(left, &[BELOW]));
            let above = overs(below | t.one(t.maybe(below, joiner), &[ABOVE]));
            let right = overs(t.maybe(above, &[RIGHT]));
            let last = right | t.one(t.one(right, &[HALANT]), base);
            t.one(at, &[HALANT]) | t.many(last, &[END])
        };
        let head = full(START) | t.one(START, &[PLACEHOLDER]);
        vec![
            (syllable::LETTER, slots(head)),
            (syllable::BROKEN, slots(START)),
            (syllable::FOREIGN, t.any(START)),
        ]
    }

    fn myanmar_types(t: &Table) -> Vec<(u8, Nodes)> {
        use myanmar::kind::*;
        use myanmar::syllable;
        let base = &[CONSONANT, RA];
        let dots = |at| at | t.maybe(t.one(at, &[DOT]), &[ASAT]);
        let medials = |at| {
            let at = t.each(at, &[MEDIAL_YA, ASAT, MEDIAL_RA]);
            let wa = t.each(t.one(at, &[MEDIAL_WA]), &[MEDIAL_HA, MEDIAL_LA]);
            let ha = t.each(t.one(at, &[MEDIAL_HA]), &[MEDIAL_LA]);
            at | t.maybe(wa | ha | t.one(at, &[MEDIAL_LA]), &[ASAT])
        };
        let right = |at| {
            let right = t.each(t.one(at, &[RIGHT]), &[MEDIAL_HA, MEDIAL_LA]);
            dots(t.row(right, &[ASAT, ABOVE, ANUSVARA]))
        };
        let sign = |at| {
            let pwo = t.many(t.one(at, &[PWO]), &[ANUSVARA]);
            t.one(at, &[SIGN, LOOSE_SIGN]) | t.each(pwo, &[DOT, ASAT])
        };
        let slots = |at| {
            let at = t.repeat(at, |at| {
                t.maybe(t.one(t.one(at, &[HALANT]), base), &[SELECTOR])
            });
            let medials = medials(t.many(at, &[ASAT]));
            let lefts = t.repeat(medials, |at| t.maybe(t.one(at, &[LEFT]), &[SELECTOR]));
            let others = dots(t.row(lefts, &[ABOVE, BELOW, ANUSVARA]));
            let signs = t.repeat(t.repeat(others, right), sign);
            t.one(at, &[HALANT]) | t.maybe(signs, &[ZWJ, ZWNJ])
        };
        let kinzi = t.one(t.one(t.one(START, &[RA]), &[ASAT]), &[HALANT]);
        let before = START | kinzi;
        let head = t.one(before, base) | t.one(before, &[PLACEHOLDER]);
        vec![
            (syllable::LETTER, slots(t.maybe(head, &[SELECTOR]))),
            (syllable::FOREIGN, t.one(START, &[ZWJ, ZWNJ, LOOSE_SIGN])),
            (syllable::BROKEN, slots(t.maybe(before, &[SELECTOR]))),
            (syllable::FOREIGN, t.any(START)),
        ]
    }

    fn universal_types(t: &Table) -> Vec<(u8, Nodes)> {
        use universal::kind::*;
        use universal::syllable;
        let marks = |at| t.row(at, &[CMABV, CMBLW]);
        let slots = |at| {
            let at = t.repeat(marks(at), |at| {
                let letter = t.one(t.one(at, &[H, AL, ST, TT]), &[B]);
                marks(letter | t.one(at, &[SUB]))
            });
            let medials = t.each(at, &[MPRE, MABV, MBLW, MPST]);
            let vowels = t.row(medials, &[VPRE, VABV, VBLW, VPST]) | t.one(medials, &[H]);
            let modifiers = t.maybe(vowels, &[AL]);
            let modifiers = t.row(modifiers, &[VMPRE, VMABV, VMBLW, VMPST]);
            let pairs = t.repeat(modifiers, |at| t.one(t.one(at, &[TT]), &[B]));
            let finals = t.row(pairs, &[FABV, FBLW, FPST]);
            let last = t.row(finals, &[FXABV, FXBLW]) | t.one(finals, &[FXPST]);
            t.one(at, &[ST, RK]) | t.one(pairs, &[TT]) | last
        };
        let symbols = |at| {
            let above = t.many(t.one(at, &[SYABV]), &[SYABV]);
            t.many(above | t.one(at, &[SYBLW]), &[SYBLW])
        };
        let digits = |at| t.maybe(t.repeat(at, |at| t.one(t.one(at, &[HN]), &[N])), &[HN]);
        let quadrat = |at| t.many(t.each(t.one(at, &[G]), &[HR, HM]), &[SE]);
        let behind_repha = t.maybe(START, &[R, CS]);
        let symbol = t.one(START, &[O, GB, SB]);
        let hieroglyph = t.repeat(quadrat(t.many(START, &[SB])), |at| {
            let more = t.many(t.one(at, &[J]), &[SB]);
            more | quadrat(more)
        });
        let broken = t.maybe(START, &[R]);
        let zwnj = |at| t.maybe(at, &[ZWNJ]);
        vec![
            (syllable::LETTER, zwnj(slots(t.one(behind_repha, &[B])))),
            (syllable::NUMBER, zwnj(digits(t.one(START, &[N])))),
            (syllable::SYMBOL, zwnj(slots(t.one(behind_repha, &[GB])))),
            (syllable::SYMBOL, zwnj(slots(symbol) | symbols(symbol))),
            (syllable::FOREIGN, zwnj(hieroglyph)),
            (syllable::FOREIGN, t.one(START, &[FXPST])),
            (
                syllable::BROKEN,
                zwnj(slots(broken) | symbols(broken) | digits(broken)),
            ),
            (syllable::FOREIGN, t.any(START)),
        ]
    }

    const SCRIPTS: [(&Automaton, Types); 4] = [
        (&indic::AUTOMATON, indic_types),
        (&khmer::AUTOMATON, khmer_types),
        (&myanmar::AUTOMATON, myanmar_types),
        (&universal::AUTOMATON, universal_types),
    ];

    /// The table and the automaton say the same of every text if they do in
    /// each pair of the nodes and the state that a text leads to.
    #[test]
    fn the_automata_take_what_the_slots_hold() {
        for (automaton, types) in SCRIPTS {
            let table = Table(RefCell::new(vec![(NONE, 0)]));
            let types = types(&table);
            let mut met = HashSet::new();
            let mut open = vec![(START, 0, Vec::new())];
            while let Some((nodes, state, text)) = open.pop() {
                let behind = table.behind(nodes);
                // CGJ has a test of its own.
                let cgj = automaton.unseen.map(|[_, cgj]| usize::from(cgj));
                for kind in (0..automaton.kinds).filter(|&kind| Some(kind) != cgj) {
                    let text = [&text[..], &[kind]].concat();
                    let nodes = behind[kind];
                    let state = usize::from(automaton.next[state * automaton.kinds + kind]);
                    assert_eq!(state != 0, nodes != NONE, "{text:?}");
                    let ended = types.iter().find(|(_, last)| last.meet(nodes));
                    let ended = ended.map_or(0, |&(syllable_type, _)| syllable_type);
                    assert_eq!(automaton.ends[state], ended, "{text:?}");
                    if state != 0 && met.insert((nodes, state)) {
                        open.push((nodes, state, text));
                    }
                }
            }
        }
    }

    #[test]
    fn a_cgj_does_not_show_within_a_syllable() {
        let automaton = &universal::AUTOMATON;
        let cgj = usize::from(universal::kind::CGJ);
        let behind = |state: usize| usize::from(automaton.next[state * automaton.kinds + cgj]);
        assert!((1..automaton.ends.len()).all(|state| behind(state) == state));
        // At the start of the run only others follow it.
        let start = behind(0);
        assert_eq!(automaton.ends[start], universal::syllable::LETTER);
        let row = &automaton.next[start * automaton.kinds..][..automaton.kinds];
        assert_eq!(row.iter().filter(|&&next| next != 0).count(), 1);
    }

    #[test]
    fn the_tables_are_sound_and_least() {
        for (automaton, _) in SCRIPTS {
            let (kinds, states) = (automaton.kinds, automaton.ends.len());
            let next = |state: usize| &automaton.next[state * kinds..][..kinds];
            assert_eq!(automaton.next.len(), states * kinds);
            assert!(
                automaton
                    .next
                    .iter()
                    .all(|&next| usize::from(next) < states)
            );
            // Any single character is a syllable, and none is empty.
            assert_eq!(automaton.ends[0], 0);
            let single = |&state: &u8| automaton.ends[usize::from(state)] != 0;
            assert!(next(0).iter().all(single));
            let mut reached = vec![0];
            for at in 0..states {
                let from = *reached.get(at).expect("a state that no text leads to");
                for &state in next(from) {
                    if state != 0 && !reached.contains(&state.into()) {
                        reached.push(state.into());
                    }
                }
            }
            // Tell states apart by their ends, then by those that they lead
            // to, until no more are told apart: it has to be all of them, and
            // each from the one, here the last, where no syllable goes on.
            let mut names: Vec<usize> = automaton.ends.iter().map(|&end| end.into()).collect();
            names.push(0);
            loop {
                let name = |&state: &u8| match state {
                    0 => names[states],
                    _ => names[usize::from(state)],
                };
                let row = |at| match at == states {
                    true => vec![names[states]; kinds],
                    false => next(at).iter().map(name).collect(),
                };
                let rows: Vec<_> = (0..=states).map(|at| (names[at], row(at))).collect();
                let place = |row| rows.iter().position(|other| other == row);
                let more: Vec<usize> = rows.iter().filter_map(place).collect();
                if more == names {
                    break;
                }
                names = more;
            }
            assert!(names.into_iter().eq(0..=states));
        }
    }

    /// Cuts characters, each a kind and whether it is a mark, as the text of
    /// the specification says it: the ends and types. What a syllable is, it
    /// has from the automaton.
    fn cut_slowly(
        automaton: &Automaton,
        characters: &[(u8, bool)],
        limit: usize,
    ) -> Vec<(usize, u8)> {
        let mut kinds: Vec<u8> = characters.iter().map(|&(kind, _)| kind).collect();
        let [zwnj, cgj] = automaton.unseen.unwrap_or([u8::MAX; 2]);
        for at in 0..kinds.len() {
            let mut next = characters[at + 1..].iter().filter(|(kind, _)| *kind != cgj);
            if kinds[at] == zwnj && next.next().is_some_and(|&(_, mark)| mark) {
                kinds[at] = cgj;
            }
        }
        let type_of = |stretch: &[u8]| {
            let mut state = 0;
            for &kind in stretch {
                state = usize::from(automaton.next[state * automaton.kinds + usize::from(kind)]);
                if state == 0 {
                    break;
                }
            }
            automaton.ends[state]
        };
        let (mut start, mut cuts) = (0, Vec::new());
        while start < kinds.len() {
            let mut ends = (start + 1..=kinds.len().min(start + limit)).rev();
            let syllable = ends.find_map(|end| match type_of(&kinds[start..end]) {
                0 => None,
                syllable_type => Some((end, syllable_type)),
            });
            let syllable = syllable.expect("a single character is a syllable");
            start = syllable.0;
            cuts.push(syllable);
        }
        cuts
    }

    /// The ends and types that `cut` finds, checked against what it wrote.
    fn cuts(automaton: &Automaton, characters: &[(u8, bool)], limit: usize) -> Vec<(usize, u8)> {
        cuts_of(automaton, characters, limit, false)
    }

    fn cuts_of(
        automaton: &Automaton,
        characters: &[(u8, bool)],
        limit: usize,
        turned: bool,
    ) -> Vec<(usize, u8)> {
        let work = Work::of_run(characters.len());
        let mut row = Row::new(Gdef::default(), &work);
        for &(kind, mark) in characters {
            row.push(Record {
                character: if mark { '\u{300}' } else { 'a' },
                kind,
                ..Record::default()
            });
        }
        let syllables = cut(&mut row, automaton, limit, turned);
        let mut start = 0;
        for (number, syllable) in syllables.iter().enumerate() {
            assert_eq!(syllable.start, start);
            for place in start..syllable.end {
                let written = (row[place].syllable, row[place].syllable_type);
                assert_eq!(written, (number as u8, syllable.syllable_type));
            }
            start = syllable.end;
        }
        assert_eq!(start, characters.len());
        let cuts = syllables.iter();
        cuts.map(|syllable| (syllable.end, syllable.syllable_type))
            .collect()
    }

    #[test]
    fn random_texts_are_cut_as_the_tables_say() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut random = |below: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 32) as usize % below
        };
        for (automaton, _) in SCRIPTS {
            for _ in 0..500 {
                // Few different kinds, so that long syllables come about, and
                // those that `cut` itself asks for.
                let mut kinds: Vec<u8> = (0..1 + random(8))
                    .map(|_| random(automaton.kinds) as u8)
                    .collect();
                kinds.extend(automaton.unseen.into_iter().flatten());
                let characters: Vec<(u8, bool)> = (0..random(24))
                    .map(|_| (kinds[random(kinds.len())], random(2) == 0))
                    .collect();
                let limit = [SYLLABLE, 1 + random(12)][random(2)];
                assert_eq!(
                    cuts(automaton, &characters, limit),
                    cut_slowly(automaton, &characters, limit),
                    "{characters:?}, at most {limit}"
                );
            }
        }
    }

    #[test]
    fn a_zwnj_asks_no_other_grapheme_of_a_turned_run_for_a_mark() {
        use universal::kind::{VABV, ZWNJ};
        use universal::syllable::{BROKEN, LETTER};
        let ends = |clusters: [u32; 2]| {
            let work = Work::of_run(2);
            let mut row = Row::new(Gdef::default(), &work);
            for (cluster, kind) in clusters.into_iter().zip([ZWNJ, VABV]) {
                row.push(Record {
                    character: if kind == VABV { '\u{300}' } else { 'a' },
                    kind,
                    cluster,
                    ..Record::default()
                });
            }
            let cuts = cut(&mut row, &universal::AUTOMATON, SYLLABLE, true);
            let ends = cuts.iter().map(|its| (its.end, its.syllable_type));
            ends.collect::<Vec<_>>()
        };
        assert_eq!(ends([0, 0]), [(1, LETTER), (2, BROKEN)]);
        assert_eq!(ends([1, 0]), [(1, 0), (2, BROKEN)]);
    }

    #[test]
    fn a_zwnj_before_what_it_ends_is_no_broken_syllable() {
        use universal::kind::{B, CGJ, VABV, ZWNJ};
        use universal::syllable::{BROKEN, LETTER};
        let cuts = |kinds: &[u8], turned| {
            let characters: Vec<(u8, bool)> =
                kinds.iter().map(|&kind| (kind, kind == VABV)).collect();
            cuts_of(&universal::AUTOMATON, &characters, SYLLABLE, turned)
        };
        assert_eq!(cuts(&[ZWNJ, B], false), [(1, BROKEN), (2, LETTER)]);
        assert_eq!(cuts(&[ZWNJ, B], true), [(1, 0), (2, LETTER)]);
        assert_eq!(cuts(&[ZWNJ, ZWNJ, B], true), [(1, 0), (2, 0), (3, LETTER)]);
        // Before a mark it is one of the characters that the cut doesn't see.
        for turned in [false, true] {
            assert_eq!(cuts(&[B, ZWNJ, CGJ, VABV], turned), [(4, LETTER)]);
        }
        assert_eq!(cuts(&[ZWNJ, VABV], true), cuts(&[ZWNJ, VABV], false));
    }

    #[test]
    fn a_syllable_ends_at_the_limit() {
        use indic::kind::{CONSONANT, MATRA, TONE, ZWJ, ZWNJ};
        use indic::syllable::{BROKEN, FOREIGN, LETTER};
        let text = |parts: &[(u8, usize)]| -> Vec<(u8, bool)> {
            let parts = parts.iter();
            parts
                .flat_map(|&(kind, count)| vec![(kind, false); count])
                .collect()
        };
        let cuts = |parts: &[(u8, usize)]| cuts(&indic::AUTOMATON, &text(parts), SYLLABLE);
        assert_eq!(cuts(&[]), []);
        assert_eq!(cuts(&[(CONSONANT, 1), (TONE, 127)]), [(128, LETTER)]);
        assert_eq!(
            cuts(&[(CONSONANT, 1), (TONE, 128)]),
            [(128, LETTER), (129, BROKEN)]
        );
        // The matra is the last that the syllable has room for, and then the
        // first that it hasn't: so the joiners before it are in none.
        let joined = |joiners| cuts(&[(CONSONANT, 1), (ZWNJ, joiners), (MATRA, 1)]);
        assert_eq!(joined(126), [(128, LETTER)]);
        assert_eq!(joined(127), [(1, LETTER), (129, BROKEN)]);
        assert_eq!(joined(128), [(1, LETTER), (2, FOREIGN), (130, BROKEN)]);
        // Numbers begin anew after 255, which `cuts` compares.
        assert_eq!(cuts(&[(ZWJ, 600)]).len(), 600);
    }

    #[test]
    fn characters_have_the_kinds_of_the_specification() {
        use indic::kind as i;
        use khmer::kind as k;
        use myanmar::kind as m;
        use universal::kind as u;
        for (character, expected) in [
            ('\u{0905}', [i::VOWEL, 0, 0, u::B]),
            ('\u{0915}', [i::CONSONANT, 0, 0, u::B]),
            ('\u{0930}', [i::RA, 0, 0, u::B]),
            ('\u{0940}', [i::MATRA, 0, 0, u::VPST]),
            ('\u{0A40}', [i::LATE_MATRA, 0, 0, u::VPST]),
            ('\u{094D}', [i::HALANT, 0, 0, u::H]),
            ('\u{0A51}', [i::MATRA, 0, 0, u::VMBLW]),
            ('\u{0A75}', [i::MEDIAL, 0, 0, u::MBLW]),
            ('\u{A8F2}', [i::SYMBOL, 0, 0, u::B]),
            // Of Grantha and Tamil, and of Grantha alone.
            ('\u{11301}', [i::SIGN, 0, 0, u::VMABV]),
            ('\u{11302}', [0, 0, 0, u::VMABV]),
            ('\u{11303}', [i::SIGN, 0, 0, u::VMABV]),
            ('\u{1133C}', [i::NUKTA, 0, 0, u::CMBLW]),
            // Of no script.
            ('\u{0951}', [i::TONE, 0, 0, u::VMABV]),
            ('\u{1CE2}', [i::TONE, 0, 0, u::VMBLW]),
            ('\u{1CED}', [i::TONE, 0, 0, u::VMBLW]),
            ('\u{1133B}', [i::NUKTA, 0, 0, u::CMBLW]),
            ('\u{1CF5}', [i::STACKER, 0, 0, u::CS]),
            ('\u{1DFB}', [i::SIGN, 0, m::SIGN, u::FXABV]),
            ('\u{20F0}', [i::TONE, 0, 0, u::VMABV]),
            ('\u{200C}', [i::ZWNJ, k::ZWNJ, m::ZWNJ, u::ZWNJ]),
            ('\u{200D}', [i::ZWJ, k::ZWJ, m::ZWJ, u::CGJ]),
            ('\u{FE00}', [0, 0, m::SELECTOR, u::CGJ]),
            (
                '\u{25CC}',
                [i::CIRCLE, k::PLACEHOLDER, m::PLACEHOLDER, u::B],
            ),
            (
                '\u{00A0}',
                [i::PLACEHOLDER, k::PLACEHOLDER, m::PLACEHOLDER, u::GB],
            ),
            (
                '\u{2022}',
                [i::PLACEHOLDER, k::PLACEHOLDER, m::PLACEHOLDER, u::O],
            ),
            ('0', [i::PLACEHOLDER, k::PLACEHOLDER, m::PLACEHOLDER, u::B]),
            ('[', [0, 0, 0, u::SB]),
            (' ', [0; 4]),
            ('\u{2060}', [0; 4]),
            // Of other scripts.
            ('a', [0, 0, 0, u::O]),
            ('\u{0E01}', [0, 0, 0, u::O]),
            ('\u{115F}', [0, 0, 0, u::O]),
            ('\u{17B6}', [0, k::RIGHT, 0, u::VPST]),
            ('\u{17D2}', [0, k::HALANT, 0, u::ST]),
            ('\u{17D9}', [0, k::PLACEHOLDER, 0, u::O]),
            ('\u{1031}', [0, 0, m::LEFT, u::VPRE]),
            ('\u{103C}', [0, 0, m::MEDIAL_RA, u::MPRE]),
            ('\u{0DCA}', [0, 0, 0, u::AL]),
            ('\u{0F18}', [0, 0, 0, u::VBLW]),
            ('\u{1A60}', [0, 0, 0, u::TT]),
            ('\u{1B6C}', [0, 0, 0, u::SYABV]),
            ('\u{1C36}', [0, 0, 0, u::FXABV]),
            ('\u{13000}', [0, 0, 0, u::G]),
        ] {
            assert_eq!(kinds(character), expected, "{character:?}");
        }
    }
}
