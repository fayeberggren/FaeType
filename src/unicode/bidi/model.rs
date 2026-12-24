//! UAX #9 as it is written, for the tests: every rule in turn over every
//! character.

use super::*;

/// A bracket's identity for BD16: its opening bracket's code point under
/// canonical equivalence, so U+2329 pairs with U+3009 too.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Bracket {
    None,
    Open(char),
    Close(char),
}

/// A bracket's canonical equivalent: U+3008 and U+3009 for U+2329 and
/// U+232A, the only brackets that decompose. O(1).
fn canonical(c: char) -> char {
    normalize::decompose_once(c).map_or(c, |(equivalent, _)| equivalent)
}

/// The strong direction a type counts as in N0 and N1 after the weak rules:
/// R for numbers too. O(1).
fn strong(class: BidiClass) -> Option<BidiClass> {
    use BidiClass::*;
    match class {
        L => Some(L),
        R | EN | AN => Some(R),
        _ => None,
    }
}

/// Whether X9 removes a character of this class.
fn removed(class: BidiClass) -> bool {
    use BidiClass::*;
    matches!(class, RLE | LRE | RLO | LRO | PDF | BN)
}

fn isolate_initiator(class: BidiClass) -> bool {
    matches!(class, BidiClass::LRI | BidiClass::RLI | BidiClass::FSI)
}

/// The level of the first strong character of `classes[range]`, skipping
/// isolates, by P2 and P3: 1 for R or AL, else 0. O(range length).
fn first_strong_level(classes: &[BidiClass], range: Range<usize>, matching: &[usize]) -> u8 {
    use BidiClass::*;
    let mut index = range.start;
    while index < range.end {
        match classes[index] {
            L => return 0,
            R | AL => return 1,
            LRI | RLI | FSI => index = matching[index],
            _ => {}
        }
        index += 1;
    }
    0
}

/// A text's paragraph level, and each character's class and level.
pub(super) struct Model {
    pub level: u8,
    pub levels: Vec<u8>,
    classes: Vec<BidiClass>,
}

impl Model {
    pub fn new(text: &str, level: Option<u8>) -> Model {
        let bracket = |c| match props::Place::of(c).class().bracket() {
            BracketType::None => Bracket::None,
            BracketType::Open => Bracket::Open(canonical(c)),
            BracketType::Close => Bracket::Close(canonical(
                props::mirror(c).expect("a closing bracket's pair"),
            )),
        };
        let brackets: Vec<Bracket> = text.chars().map(bracket).collect();
        let classes = text.chars().map(|c| props::get(c).bidi_class);
        Model::resolve(classes.collect(), &brackets, level)
    }

    /// The rules up to I2. O(n).
    fn resolve(original: Vec<BidiClass>, brackets: &[Bracket], level: Option<u8>) -> Model {
        let n = original.len();
        // BD9: each isolate initiator's matching PDI and each PDI's matching
        // initiator, or n.
        let mut matching = vec![n; n];
        let mut open = Vec::new();
        for (index, &class) in original.iter().enumerate() {
            if isolate_initiator(class) {
                open.push(index);
            } else if class == BidiClass::PDI {
                if let Some(initiator) = open.pop() {
                    matching[initiator] = index;
                    matching[index] = initiator;
                }
            } else if class == BidiClass::B {
                open.clear();
            }
        }
        let paragraph_level =
            level.unwrap_or_else(|| first_strong_level(&original, 0..n, &matching));

        let (classes, embedding) = explicit(&original, &matching, paragraph_level);
        let context = Context {
            original: &original,
            classes: &classes,
            embedding: &embedding,
            brackets,
            matching: &matching,
            paragraph_level,
        };
        let mut levels = embedding.clone();
        // The embedding level of the last character X9 keeps.
        let mut before = None;
        let mut sequence = Vec::with_capacity(n);
        for index in 0..n {
            if removed(original[index]) {
                let previous = index.checked_sub(1).map(|previous| levels[previous]);
                levels[index] = previous.unwrap_or(paragraph_level);
                continue;
            }
            // X10: an isolating run sequence starts with each level run but
            // those a PDI joins to its initiator's.
            let joined = original[index] == BidiClass::PDI && matching[index] < n;
            if before != Some(embedding[index]) && !joined {
                let before = before.unwrap_or(paragraph_level);
                resolve_sequence(&context, index, before, &mut sequence, &mut levels);
            }
            before = Some(embedding[index]);
        }
        Model {
            level: paragraph_level,
            levels,
            classes: original,
        }
    }

    /// The levels of the characters in `line`, by character index, after
    /// L1 resets separators and the whitespace before them and at the line's
    /// end to the paragraph level. O(line length).
    pub fn line_levels(&self, line: Range<usize>) -> Vec<u8> {
        let mut levels = self.levels[line.clone()].to_vec();
        // Whether all up to the next separator or the line's end reset.
        let mut trailing = true;
        for (level, &class) in levels.iter_mut().zip(&self.classes[line]).rev() {
            let separator = matches!(class, BidiClass::S | BidiClass::B);
            trailing = separator || trailing && resets_at_line_end(class);
            if trailing {
                *level = self.level;
            }
        }
        levels
    }
}

/// X1–X8: each character's class, an override's under one, and its level,
/// both without meaning for the characters X9 removes. O(n).
fn explicit(
    original: &[BidiClass],
    matching: &[usize],
    paragraph_level: u8,
) -> (Vec<BidiClass>, Vec<u8>) {
    use BidiClass::*;
    let n = original.len();
    let (mut classes, mut levels) = (original.to_vec(), vec![paragraph_level; n]);
    let paragraph = Status {
        level: paragraph_level,
        override_class: None,
        isolate: false,
    };
    // The innermost embedding or isolate, or the paragraph, and those around
    // it.
    let (mut inner, mut around) = (paragraph, Vec::new());
    let (mut overflow_isolates, mut overflow_embeddings) = (0usize, 0usize);
    for (index, &class) in original.iter().enumerate() {
        // What ends an embedding or isolate lies outside it.
        match class {
            PDI if overflow_isolates > 0 => overflow_isolates -= 1,
            PDI if matching[index] < n => {
                overflow_embeddings = 0;
                let mut ended = false;
                while !ended {
                    ended = inner.isolate;
                    inner = around.pop().expect("what is around the isolate");
                }
            }
            PDF if overflow_isolates > 0 => {}
            PDF if overflow_embeddings > 0 => overflow_embeddings -= 1,
            PDF if !inner.isolate => inner = around.pop().unwrap_or(inner),
            // X8: a paragraph separator ends them all.
            B => {
                (inner, overflow_isolates, overflow_embeddings) = (paragraph, 0, 0);
                around.clear();
            }
            _ => {}
        }
        levels[index] = inner.level;
        if let Some(class) = inner.override_class {
            classes[index] = class;
        }
        // What starts one lies outside it too.
        let (side, override_class) = match class {
            LRE | LRI => (L, None),
            RLE | RLI => (R, None),
            LRO => (L, Some(L)),
            RLO => (R, Some(R)),
            FSI => {
                let inside = index + 1..matching[index];
                (
                    direction(first_strong_level(original, inside, matching)),
                    None,
                )
            }
            _ => continue,
        };
        // The least level above that is of its side.
        let level = match side {
            R => (inner.level + 1) | 1,
            _ => (inner.level + 2) & !1,
        };
        let isolate = isolate_initiator(class);
        if level <= MAX_DEPTH && overflow_isolates == 0 && overflow_embeddings == 0 {
            around.push(inner);
            inner = Status {
                level,
                override_class,
                isolate,
            };
        } else if isolate {
            overflow_isolates += 1;
        } else if overflow_isolates == 0 {
            overflow_embeddings += 1;
        }
    }
    (classes, levels)
}

/// What every isolating run sequence of a paragraph reads.
struct Context<'a> {
    /// The characters' classes before the X rules.
    original: &'a [BidiClass],
    /// The classes and levels X1–X8 give.
    classes: &'a [BidiClass],
    embedding: &'a [u8],
    brackets: &'a [Bracket],
    /// Each isolate initiator's matching PDI and each PDI's matching
    /// initiator, or the paragraph's length.
    matching: &'a [usize],
    paragraph_level: u8,
}

/// X10–I2 for the isolating run sequence from `first` on, the level `before`
/// it. O(length of the sequence and of the gaps X9 leaves after its
/// characters).
fn resolve_sequence(
    context: &Context,
    first: usize,
    before: u8,
    sequence: &mut Vec<usize>,
    levels: &mut [u8],
) {
    use BidiClass::*;
    let Context {
        original,
        classes,
        embedding,
        brackets,
        matching,
        paragraph_level,
    } = *context;
    let n = classes.len();
    let level = embedding[first];
    // BD13: it goes on with the next character of its level, else from an
    // isolate initiator to its PDI. The level after it is the paragraph's at
    // the end of the text and where no PDI matches.
    sequence.clear();
    sequence.push(first);
    let mut last = first;
    let after = loop {
        let next = (last + 1..n).find(|&next| !removed(original[next]));
        let initiator = isolate_initiator(original[last]);
        last = match next {
            Some(next) if embedding[next] == level => next,
            _ if initiator && matching[last] < n => matching[last],
            Some(next) if !initiator => break embedding[next],
            _ => break paragraph_level,
        };
        sequence.push(last);
    };
    let (sos, eos) = (direction(level.max(before)), direction(level.max(after)));
    let mut types: Vec<BidiClass> = sequence.iter().map(|&index| classes[index]).collect();

    // W1: marks take the type before them, or ON after an isolate formatter.
    // W2, W3: European numbers after Arabic letters are Arabic; AL is R.
    let (mut previous, mut last_strong) = (sos, sos);
    for class in &mut types {
        if *class == NSM {
            let formatter = isolate_initiator(previous) || previous == PDI;
            *class = if formatter { ON } else { previous };
        }
        previous = *class;
        match *class {
            L | R => last_strong = *class,
            AL => (last_strong, *class) = (AL, R),
            EN if last_strong == AL => *class = AN,
            _ => {}
        }
    }
    // W4: one separator between numbers of a kind joins them.
    for i in 1..types.len().saturating_sub(1) {
        let (previous, next) = (types[i - 1], types[i + 1]);
        types[i] = match (previous, types[i], next) {
            (EN, ES | CS, EN) => EN,
            (AN, CS, AN) => AN,
            (_, class, _) => class,
        };
    }
    // W5: terminators beside European numbers become them.
    let terminator = |class| class == ET;
    fill_between(&mut types, (sos, eos), terminator, |before, after| {
        if before == EN || after == EN { EN } else { ET }
    });
    // W6, W7: remaining separators and terminators are neutral; European
    // numbers after L are L.
    let mut last_strong = sos;
    for class in &mut types {
        match *class {
            ES | ET | CS => *class = ON,
            L | R => last_strong = *class,
            EN if last_strong == L => *class = L,
            _ => {}
        }
    }

    pair_brackets(sequence, &mut types, original, brackets, level, sos);

    // N1, N2: neutrals between strong types of one direction take it, and
    // others the embedding direction.
    let neutral = |class| strong(class).is_none();
    fill_between(&mut types, (sos, eos), neutral, |before, after| {
        let before = strong(before);
        let agree = before.filter(|_| before == strong(after));
        agree.unwrap_or(direction(level))
    });

    // I1, I2.
    for (&index, &class) in sequence.iter().zip(&types) {
        levels[index] += match (level % 2, class) {
            (0, R) => 1,
            (0, AN | EN) => 2,
            (1, L | EN | AN) => 1,
            _ => 0,
        };
    }
}

/// Gives each longest stretch of `types` that are `inside` the type `fill`
/// gives for the types before and after it, `ends` beside the first and the
/// last. O(types).
fn fill_between(
    types: &mut [BidiClass],
    ends: (BidiClass, BidiClass),
    inside: impl Fn(BidiClass) -> bool,
    fill: impl Fn(BidiClass, BidiClass) -> BidiClass,
) {
    let mut end = 0;
    while let Some(skipped) = types[end..].iter().position(|&class| inside(class)) {
        let start = end + skipped;
        let stretch = types[start..].iter().take_while(|&&class| inside(class));
        end = start + stretch.count();
        let before = start.checked_sub(1).map_or(ends.0, |last| types[last]);
        let after = types.get(end).copied().unwrap_or(ends.1);
        types[start..end].fill(fill(before, after));
    }
}

/// N0: pairs brackets (BD16) and resolves each pair in order of its
/// opening bracket. O(length), a closing bracket searching the at most 63
/// open ones.
fn pair_brackets(
    sequence: &[usize],
    types: &mut [BidiClass],
    original: &[BidiClass],
    brackets: &[Bracket],
    level: u8,
    sos: BidiClass,
) {
    /// An opening bracket, by position, and what closes it.
    struct Pair {
        open: usize,
        /// Its closing bracket, once found with a strong type between them.
        close: Option<usize>,
        /// Whether one between them is of the embedding direction.
        embeds: bool,
    }
    let embedding = direction(level);
    // In order of their opening brackets. Pairs nest, and N0 rewrites only a
    // pair's brackets and the marks after them, so the inside of a pair is as
    // W7 left it when the pair resolves.
    let mut pairs: Vec<Pair> = Vec::new();
    // The brackets still open, each with its place in `pairs`.
    let mut stack: Vec<(char, usize)> = Vec::new();
    // The last position of a strong type, and of one of the embedding
    // direction.
    let (mut last_strong, mut last_embedding) = (0, 0);
    for (position, &index) in sequence.iter().enumerate() {
        match strong(types[position]) {
            Some(class) if class == embedding => {
                (last_strong, last_embedding) = (position, position)
            }
            Some(_) => last_strong = position,
            None => {}
        }
        if types[position] != BidiClass::ON {
            continue;
        }
        match brackets[index] {
            Bracket::Open(_) if stack.len() == BRACKET_STACK => break,
            Bracket::Open(key) => {
                stack.push((key, pairs.len()));
                pairs.push(Pair {
                    open: position,
                    close: None,
                    embeds: false,
                });
            }
            Bracket::Close(key) => {
                if let Some(depth) = stack.iter().rposition(|&(open, _)| open == key) {
                    let pair = &mut pairs[stack[depth].1];
                    pair.close = (last_strong > pair.open).then_some(position);
                    pair.embeds = last_embedding > pair.open;
                    stack.truncate(depth);
                }
            }
            Bracket::None => {}
        }
    }

    // The strong type before each opening bracket, found by one cursor:
    // N0 rewrites only positions at or after the latest opening bracket.
    let (mut before, mut cursor) = (sos, 0);
    for pair in pairs {
        let Some(close) = pair.close else { continue };
        for &class in &types[cursor..pair.open] {
            before = strong(class).unwrap_or(before);
        }
        cursor = pair.open;
        let class = if pair.embeds { embedding } else { before };
        for bracket in [pair.open, close] {
            // Marks that followed the bracket before W1 follow its type.
            let after = sequence[bracket + 1..].iter();
            let marks = after.take_while(|&&index| original[index] == BidiClass::NSM);
            let end = bracket + 1 + marks.count();
            types[bracket..end].fill(class);
        }
    }
}
