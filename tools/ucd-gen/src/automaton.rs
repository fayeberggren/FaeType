//! A notation for sequences of characters, the least automaton of what is
//! written in it, and with them the boundary rules of UAX #14 and UAX #29.
//!
//! A sequence is made of sets of characters, each a name, `Any`, `[^A B]`,
//! `[A & B]`, or `[A - B]`. `(A | B)` is one sequence or another, `A?` one or
//! nothing, and `A*` any number of one. A line `NAME = A` names a sequence.
//!
//! A rule is a line of its name, what stands before the boundary, an
//! operator (`×` for no boundary, `÷` for one, `!` for a mandatory one), and
//! what stands after it, with `sot` and `eot` for the text's start and end.
//! The first rule that fits decides; where none does, there is no boundary.
//! The rules after `X M* →` don't see the characters of set M that follow one
//! of set X, before which no boundary falls.

use std::collections::{BTreeSet, HashMap};
use std::hash::Hash;

/// The answers in a cell, below the next state. There is a boundary before
/// the character.
pub const BREAK: u16 = 1;
/// It is mandatory.
pub const MANDATORY: u16 = 2;
/// Whether there is one depends on what follows.
pub const HOLD: u16 = 8;
/// There is one where [`HOLD`] was last answered.
pub const HELD: u16 = 16;
/// The character is a mark on the one before, which `X M* →` hides.
pub const MARK: u16 = 32;
/// The bits of the answers, of which `segment::GRAPHEME` has the one between.
pub const ANSWERS: u32 = 6;

/// A set of up to 256 symbols, a bit for each. The symbols are kinds of
/// character, then the text's end and its start.
#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Set(pub [u128; 2]);

impl Set {
    pub const BITS: usize = 256;

    /// The singleton set `{bit}`. O(1).
    pub fn bit(bit: usize) -> Set {
        let mut words = [0; 2];
        words[bit / 128] = 1u128 << (bit % 128);
        Set(words)
    }

    /// Every symbol below `count`. O(1).
    pub fn below(count: usize) -> Set {
        let lo = if count >= 128 {
            u128::MAX
        } else {
            (1 << count) - 1
        };
        let hi = match count.saturating_sub(128) {
            0 => 0,
            128 => u128::MAX,
            n => (1 << n) - 1,
        };
        Set([lo, hi])
    }

    /// Whether `self` holds `bit`. O(1).
    pub fn contains(self, bit: usize) -> bool {
        self.0[bit / 128] >> (bit % 128) & 1 != 0
    }

    /// Whether `self` and `other` share a symbol. O(1).
    pub fn meets(self, other: Set) -> bool {
        (self.0[0] & other.0[0]) | (self.0[1] & other.0[1]) != 0
    }

    /// Adds every symbol of `other`. O(1).
    pub fn insert(&mut self, other: Set) {
        self.0[0] |= other.0[0];
        self.0[1] |= other.0[1];
    }

    /// Keeps only the symbols in `other` (or outside it when `without`). O(1).
    pub fn intersect(&mut self, other: Set, without: bool) {
        let mask = |word: u128| if without { !word } else { word };
        self.0[0] &= mask(other.0[0]);
        self.0[1] &= mask(other.0[1]);
    }
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Item {
    One(Set),
    Either(Vec<Sequence>),
    Repeated(Sequence),
}

pub type Sequence = Vec<Item>;

struct Rule {
    before: Sequence,
    operator: char,
    after: Sequence,
}

const OPERATORS: [char; 4] = ['×', '÷', '!', '→'];

/// Each line of `rules` as its name and the names and signs after it.
/// O(length).
pub fn lines(rules: &str) -> impl Iterator<Item = (&str, Vec<&str>)> {
    let sign = |c: char| "()[]|*?^&-".contains(c);
    rules.lines().filter_map(move |line| {
        let mut words = line.split_whitespace();
        let name = words.next()?;
        let tokens = words
            .flat_map(|word| word.split_inclusive(sign))
            .flat_map(|part| {
                let word = part.trim_end_matches(sign);
                [word, &part[word.len()..]]
            })
            .filter(|token| !token.is_empty())
            .collect();
        Some((name, tokens))
    })
}

/// The names that `rules` reads and doesn't give itself, which stand for sets,
/// each once and each with a bit in a [`Set`]. O(length × names).
pub fn names(rules: &str) -> Result<Vec<&str>, String> {
    let mut known = vec!["sot", "eot", "Any"];
    known.extend(
        lines(rules)
            .filter(|(_, tokens)| tokens[0] == "=")
            .map(|(name, _)| name),
    );
    let mut names = Vec::new();
    for token in lines(rules).flat_map(|(_, tokens)| tokens) {
        let name = token.starts_with(|c: char| c.is_ascii_alphabetic() || c == '\'');
        if name && !known.contains(&token) {
            known.push(token);
            names.push(token);
        }
    }
    if names.len() > Set::BITS {
        return Err(format!("{} names", names.len()));
    }
    Ok(names)
}

/// What each name stands for.
pub type Names<'a> = HashMap<&'a str, Sequence>;

/// A reader of one line's tokens.
struct Parser<'a, 'b> {
    tokens: std::iter::Peekable<std::vec::IntoIter<&'a str>>,
    names: &'b Names<'a>,
}

/// The sequence that `tokens` write. O(tokens).
pub fn sequence<'a>(tokens: Vec<&'a str>, names: &Names<'a>) -> Result<Sequence, String> {
    let tokens = tokens.into_iter().peekable();
    let mut parser = Parser { tokens, names };
    let sequence = parser.alternatives()?;
    parser.end()?;
    Ok(sequence)
}

impl Parser<'_, '_> {
    /// Refuses tokens that are left. O(1).
    fn end(&mut self) -> Result<(), String> {
        let rest = self.tokens.next();
        rest.map_or(Ok(()), |token| Err(format!("{token} after the line's end")))
    }

    /// O(tokens).
    fn rule(&mut self) -> Result<Rule, String> {
        let before = self.sequence()?;
        let operator = self.tokens.next().and_then(|token| token.chars().next());
        let operator = operator.filter(|operator| OPERATORS.contains(operator));
        let rule = Rule {
            before,
            operator: operator.ok_or("no operator")?,
            after: self.sequence()?,
        };
        self.end()?;
        Ok(rule)
    }

    /// The items up to an operator, `|`, `)`, or the end. O(tokens).
    fn sequence(&mut self) -> Result<Sequence, String> {
        let ends = |token: &&str| *token == "|" || *token == ")" || token.starts_with(OPERATORS);
        let mut items = Vec::new();
        while let Some(token) = self.tokens.next_if(|token| !ends(token)) {
            let part = match token {
                "(" => {
                    let group = self.alternatives()?;
                    self.tokens.next_if_eq(&")").ok_or("no )")?;
                    group
                }
                "[" => vec![Item::One(self.bracket()?)],
                name => self.named(name)?.clone(),
            };
            match self.tokens.next_if(|token| ["*", "?"].contains(token)) {
                Some("*") => items.push(Item::Repeated(part)),
                Some(_) => items.push(Item::Either(vec![part, Vec::new()])),
                None => items.extend(part),
            }
        }
        Ok(items)
    }

    /// `A | B`, which is one set if both are, or a single sequence.
    /// O(tokens).
    fn alternatives(&mut self) -> Result<Sequence, String> {
        let mut ways = vec![self.sequence()?];
        while self.tokens.next_if_eq(&"|").is_some() {
            let way = self.sequence()?;
            match (ways.last_mut().map(|last| &mut last[..]), &way[..]) {
                (Some([Item::One(set)]), [Item::One(other)]) => set.insert(*other),
                _ => ways.push(way),
            }
        }
        let only = (ways.len() == 1).then(|| ways.swap_remove(0));
        Ok(only.unwrap_or_else(|| vec![Item::Either(ways)]))
    }

    /// `[^A B]`, `[A & B]`, or `[A - B]`. O(tokens).
    fn bracket(&mut self) -> Result<Set, String> {
        let mut set = self.set("Any")?;
        let mut without = false;
        while let Some(token) = self.tokens.next() {
            match token {
                "]" => return Ok(set),
                "^" | "-" => without = true,
                "&" => without = false,
                name => {
                    let named = self.set(name)?;
                    set.intersect(named, without);
                }
            }
        }
        Err("no ]".into())
    }

    fn named(&self, name: &str) -> Result<&Sequence, String> {
        let named = self.names.get(name);
        named.ok_or_else(|| format!("no name {name}"))
    }

    fn set(&self, name: &str) -> Result<Set, String> {
        match self.named(name)?[..] {
            [Item::One(set)] => Ok(set),
            _ => Err(format!("{name} is not one set")),
        }
    }
}

/// Whether `sequence` may end here. O(items).
pub fn done(sequence: &[Item]) -> bool {
    sequence.iter().all(|item| match item {
        Item::One(_) => false,
        Item::Either(ways) => ways.iter().any(|way| done(way)),
        Item::Repeated(_) => true,
    })
}

/// Adds each way `sequence` may go on after `symbol` to `ways`. O(items²).
pub fn follow(sequence: &[Item], symbol: Set, ways: &mut BTreeSet<Sequence>) {
    let [first, rest @ ..] = sequence else {
        return;
    };
    let (parts, then) = match first {
        Item::One(set) => {
            if set.meets(symbol) {
                ways.insert(rest.to_vec());
            }
            return;
        }
        Item::Either(parts) => (&parts[..], rest),
        Item::Repeated(part) => (std::slice::from_ref(part), sequence),
    };
    for part in parts {
        let mut rests = BTreeSet::new();
        follow(part, symbol, &mut rests);
        ways.extend(rests.iter().map(|part| [part, then].concat()));
    }
    if done(&sequence[..1]) {
        follow(rest, symbol, ways);
    }
}

/// Sequences that have begun, each as the number of its rule and the rest of
/// it.
pub type Open = BTreeSet<(usize, Sequence)>;

/// What the text so far leaves to know.
#[derive(Clone, Default, PartialEq, Eq, Hash)]
struct State {
    /// The sides before a boundary, those yet to begin too.
    before: Open,
    /// The sides after the boundary held that may decide it, up to the first
    /// that has ended.
    held: Open,
}

struct Rules {
    rules: Vec<Rule>,
    /// The number of `X M* →`, with M.
    marks: (usize, Set),
    end: Set,
}

impl Rules {
    /// Reads `text`, whose names are `names` and those that it gives itself.
    /// `end` is the text's end. O(length).
    fn parse<'a>(text: &'a str, mut names: Names<'a>, end: Set) -> Result<Rules, String> {
        let mut parsed = Rules {
            rules: Vec::new(),
            marks: (usize::MAX, Set::default()),
            end,
        };
        for (name, tokens) in lines(text) {
            let error = |error| format!("{name}: {error}");
            if tokens[0] == "=" {
                let named = sequence(tokens[1..].to_vec(), &names).map_err(error)?;
                names.insert(name, named);
                continue;
            }
            let mut parser = Parser {
                tokens: tokens.into_iter().peekable(),
                names: &names,
            };
            let rule = parser.rule().map_err(error)?;
            if rule.operator == '→' {
                let ([_, Item::Repeated(marks)], []) = (&rule.before[..], &rule.after[..]) else {
                    return Err(format!("{name}: not X M* →"));
                };
                let [Item::One(marks)] = marks[..] else {
                    return Err(format!("{name}: M is not one set"));
                };
                parsed.marks = (parsed.rules.len(), marks);
            }
            parsed.rules.push(rule);
        }
        // Where no rule fits there is no boundary.
        parsed.rules.push(Rule {
            before: Vec::new(),
            operator: '×',
            after: Vec::new(),
        });
        Ok(parsed)
    }

    /// The sides before a boundary of all the rules, yet to begin. O(rules).
    fn sides(&self) -> impl Iterator<Item = (usize, Sequence)> + '_ {
        let sides = self.rules.iter().map(|rule| rule.before.clone());
        sides.enumerate()
    }

    /// The operator of the first of `sides`, after a boundary, that ends, if
    /// it is certain; else those that may still decide. O(sides).
    fn decide(&self, sides: Open, symbol: Set) -> Result<char, Open> {
        let mut open = Open::new();
        for (rule, rest) in sides {
            let ended = done(&rest);
            if ended || symbol != self.end {
                open.insert((rule, rest));
            }
            if ended {
                break;
            }
        }
        let mut operators = open.iter().map(|&(rule, _)| self.rules[rule].operator);
        let first = operators.next().expect("the last rule always fits");
        if operators.all(|operator| operator == first) {
            Ok(first)
        } else {
            Err(open)
        }
    }

    /// The state after `state` and `symbol`, and the answers. O(open sides
    /// + rules).
    fn step(&self, state: &State, symbol: Set) -> Result<(State, u16), String> {
        let (at, marks) = self.marks;
        let ended = state.before.iter().filter(|(_, side)| done(side));
        let mut ended: BTreeSet<usize> = ended.map(|&(rule, _)| rule).collect();
        let unseen = symbol.meets(marks) && ended.contains(&at);
        if !unseen {
            ended.remove(&at);
        }
        // Each side after `symbol`; one that has ended stays if it is to be
        // `kept`, as does one of a rule that doesn't see it.
        let advance = |sides: &Open, kept: bool| {
            let mut next = Open::new();
            for (rule, side) in sides {
                let mut ways = BTreeSet::new();
                if unseen && *rule > at || kept && done(side) {
                    ways.insert(side.clone());
                } else {
                    follow(side, symbol, &mut ways);
                }
                next.extend(ways.into_iter().map(|way| (*rule, way)));
            }
            next
        };
        let after = ended
            .into_iter()
            .map(|rule| (rule, self.rules[rule].after.clone()));
        let here = advance(&after.collect(), true);
        let held = advance(&state.held, true);
        let mut next = State {
            before: advance(&state.before, false),
            held: Open::new(),
        };
        next.before.extend(self.sides());
        let mut answers = if unseen { MARK } else { 0 };
        if !held.is_empty() {
            match self.decide(held, symbol) {
                Ok('÷') => answers |= HELD,
                Ok('!') => return Err("a held boundary is mandatory".into()),
                Ok(_) => {}
                Err(open) => next.held = open,
            }
        }
        let waits = !next.held.is_empty();
        match self.decide(here, symbol) {
            Ok('×' | '→') => return Ok((next, answers)),
            _ if waits => return Err("a boundary may follow while one is held".into()),
            Ok('÷') => answers |= BREAK,
            Ok(_) => answers |= BREAK | MANDATORY,
            Err(open) => {
                next.held = open;
                answers |= HOLD;
            }
        }
        Ok((next, answers))
    }
}

/// The least automaton of `rules` over `kinds` of character, each the set of
/// the rules' [`names`] that it is in: a row for each state, the first at the
/// text's start, with a cell for each kind and one for the text's end. A cell
/// is the next state above the [`ANSWERS`]. O(s × k × rules + s² × k) for s
/// states before equal ones are merged and k kinds.
pub fn compile(rules: &str, kinds: &[Set]) -> Result<Vec<Vec<u16>>, String> {
    let symbols = kinds.len();
    if symbols + 2 > Set::BITS {
        return Err(format!("{symbols} kinds of character"));
    }
    let mut sets = Names::new();
    for (bit, name) in names(rules)?.into_iter().enumerate() {
        let mut set = Set::default();
        for (kind, names) in kinds.iter().enumerate() {
            if names.contains(bit) {
                set.insert(Set::bit(kind));
            }
        }
        sets.insert(name, vec![Item::One(set)]);
    }
    let end = Set::bit(symbols);
    let ends = [
        ("Any", Set::below(symbols)),
        ("eot", end),
        ("sot", Set::bit(symbols + 1)),
    ];
    sets.extend(ends.map(|(name, set)| (name, vec![Item::One(set)])));
    let rules = Rules::parse(rules, sets, end)?;
    let mut start = State::default();
    start.before.extend(rules.sides());
    let (start, _) = rules.step(&start, Set::bit(symbols + 1))?;
    least(start, symbols, |state, symbol| {
        rules.step(state, Set::bit(symbol))
    })
}

/// The least automaton that begins in `start`, where `step` gives the state
/// after a state and a symbol, and the answers: a row for each state, with a
/// cell for each of `symbols` and one for the text's end, symbol number
/// `symbols`. A cell is the next state, 0 behind the end, above the
/// [`ANSWERS`]. O(s × k) steps and O(s² × k) for s states before equal ones
/// are merged and k symbols.
pub fn least<S: Clone + Eq + Hash>(
    start: S,
    symbols: usize,
    step: impl Fn(&S, usize) -> Result<(S, u16), String>,
) -> Result<Vec<Vec<u16>>, String> {
    let mut numbers = HashMap::from([(start.clone(), 0)]);
    let mut states = vec![start];
    let mut rows: Vec<Vec<(usize, u16)>> = Vec::new();
    while let Some(state) = states.get(rows.len()).cloned() {
        let mut row = Vec::new();
        for symbol in 0..symbols {
            let (next, answers) = step(&state, symbol)?;
            let number = *numbers.entry(next).or_insert_with_key(|next| {
                states.push(next.clone());
                states.len() - 1
            });
            row.push((number, answers));
        }
        row.push((0, step(&state, symbols)?.1));
        rows.push(row);
    }
    merge(&rows)
}

/// The rows with states merged that no text tells apart: those apart by
/// their answers are, and those whose next states are. O(s² × k) for s
/// states of k cells, at most 147 and 121 over the generator's rules, where
/// Hopcroft's algorithm takes O(s × k × log s).
fn merge(rows: &[Vec<(usize, u16)>]) -> Result<Vec<Vec<u16>>, String> {
    let (mut names, mut count) = (vec![0; rows.len()], 1);
    loop {
        let name = |&(state, answers): &(usize, u16)| (names[state] << ANSWERS, answers);
        let named = |row: &Vec<_>| row.iter().map(name).collect::<Vec<_>>();
        let (renamed, kept) = number(rows.iter().map(named).collect());
        // As many as before are the same ones, so the cells name them.
        if kept.len() == count {
            let cell = |(state, answers)| Ok(u16::try_from(state)? | answers);
            let cells = |row: Vec<_>| row.into_iter().map(cell).collect();
            let rows: Result<_, std::num::TryFromIntError> = kept.into_iter().map(cells).collect();
            return rows.map_err(|_| format!("{count} states"));
        }
        (names, count) = (renamed, kept.len());
    }
}

/// Numbers equal values alike, by first appearance: the number of each, and
/// the distinct ones. O(values).
pub fn number<T: Clone + Eq + Hash>(values: Vec<T>) -> (Vec<usize>, Vec<T>) {
    let mut numbers = HashMap::new();
    let mut distinct = Vec::new();
    let number = |value: T| {
        *numbers.entry(value).or_insert_with_key(|value| {
            distinct.push(value.clone());
            distinct.len() - 1
        })
    };
    (values.into_iter().map(number).collect(), distinct)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The boundaries `rules` give `text`, whose characters are sets of one
    /// kind each.
    fn boundaries(rules: &str, text: &str) -> Result<Vec<usize>, String> {
        let names = names(rules)?;
        let bit = |kind| names.iter().position(|&name| name == kind);
        let kinds = ["A", "B", "C", "M"].map(|kind| bit(kind).map_or(Set::default(), Set::bit));
        let rows = compile(rules, &kinds)?;
        let symbols = text.chars().map(|c| "ABCM".find(c).unwrap());
        let (mut state, mut held, mut found) = (0, 0, Vec::new());
        for (offset, symbol) in symbols.chain([kinds.len()]).enumerate() {
            let cell = rows[state][symbol];
            if cell & HELD != 0 {
                found.push(held);
            }
            if cell & HOLD != 0 {
                held = offset;
            }
            if cell & BREAK != 0 {
                found.push(offset);
            }
            state = usize::from(cell >> ANSWERS);
        }
        Ok(found)
    }

    #[test]
    fn the_first_rule_that_fits_decides() {
        let rules = "1 A × B\n2 [^A] ÷ (A | B)";
        assert_eq!(boundaries(rules, "ABBA"), Ok(vec![2, 3]));
        assert_eq!(boundaries(rules, ""), Ok(vec![]));
        assert_eq!(boundaries("1 sot × eot\n2 ÷", ""), Ok(vec![]));
    }

    #[test]
    fn what_follows_decides_a_boundary() {
        let rules = "1 A × B C\n2 Any ÷ Any";
        assert_eq!(boundaries(rules, "ABC"), Ok(vec![2]));
        assert_eq!(boundaries(rules, "ABA"), Ok(vec![1, 2]));
        assert_eq!(boundaries(rules, "AB"), Ok(vec![1]));
        assert!(boundaries("1 A × B C\n2 Any ! Any", "").is_err());
    }

    #[test]
    fn sequences_repeat() {
        let rules = "1 sot (A A)* A × A\n2 Any ÷ Any";
        assert_eq!(boundaries(rules, "AAAAA"), Ok(vec![2, 4]));
    }

    #[test]
    fn a_sequence_is_one_of_several_or_nothing() {
        let rules = "PAIR = A (B | C)\n1 sot (PAIR | C C | M)? × A\n2 Any ÷ Any";
        for (text, found) in [
            ("ABA", vec![1]),
            ("ACA", vec![1]),
            ("CCA", vec![1]),
            ("MA", vec![]),
            ("CA", vec![1]),
        ] {
            assert_eq!(boundaries(rules, text), Ok(found), "{text}");
        }
        assert!(boundaries("PAIR = A B\n1 [^PAIR] × A", "").is_err());
    }

    #[test]
    fn rules_do_not_see_the_marks_on_a_character() {
        let rules = "1 A M* →\n2 A × B\n3 Any ÷ Any";
        assert_eq!(boundaries(rules, "AMMB"), Ok(vec![]));
        assert_eq!(boundaries(rules, "CMB"), Ok(vec![1, 2]));
    }

    #[test]
    fn a_rule_that_does_not_parse_is_an_error() {
        for rules in [
            "1 A",
            "1 (A × B",
            "1 [A × B",
            "1 A × 9",
            "1 A × B )",
            "1 A B →",
        ] {
            assert!(boundaries(rules, "").is_err(), "{rules}");
        }
    }

    #[test]
    fn the_start_and_the_end_have_a_bit_beside_the_kinds() {
        let rows = compile("1 sot ÷ Any", &[Set::default(); 254]).unwrap();
        assert_eq!(rows[0][0] & BREAK, BREAK);
        assert!(compile("1 sot ÷ Any", &[Set::default(); 255]).is_err());
        let names: String = (0..257).map(|name| format!("N{name} ")).collect();
        assert!(compile(&format!("1 {names} ×"), &[Set::default()]).is_err());
    }
}
