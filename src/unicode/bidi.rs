//! The Unicode Bidirectional Algorithm (UAX #9): paragraphs (P1), their
//! levels (P2, P3), explicit embeddings, overrides, and isolates (X1–X10),
//! weak and neutral types with bracket pairs (W1–W7, N0–N2), implicit
//! levels (I1, I2), and line reordering (L1, L2).
//!
//! Lines reorder as runs of one level, which keeps each run's marks after
//! their bases, so L3 needs no step; L4's mirrored glyphs come from
//! [`props::mirror`] for characters at odd levels.

use std::ops::Range;

use super::normalize;
use super::props::{self, BidiClass, BracketType};

/// The deepest embedding level (BD2).
pub const MAX_DEPTH: u8 = 125;

/// The deepest stack of brackets BD16 tracks.
const BRACKET_STACK: usize = 63;

/// The byte ranges of `text`'s paragraphs (P1): each ends after a
/// paragraph separator, CR LF counting as one. O(n).
pub fn paragraphs(text: &str) -> impl Iterator<Item = Range<usize>> + '_ {
    let mut start = 0;
    std::iter::from_fn(move || {
        if start >= text.len() {
            return None;
        }
        let mut end = text.len();
        let mut chars = text[start..].char_indices().peekable();
        while let Some((offset, c)) = chars.next() {
            if props::get(c).bidi_class == BidiClass::B {
                end = start + offset + c.len_utf8();
                if c == '\r' && chars.peek().is_some_and(|&(_, next)| next == '\n') {
                    end += 1;
                }
                break;
            }
        }
        let range = start..end;
        start = end;
        Some(range)
    })
}

/// A bracket's identity for BD16: its opening bracket's code point under
/// canonical equivalence, so U+2329 pairs with U+3009 too.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Bracket {
    None,
    Open(char),
    Close(char),
}

/// The first character of a bracket's canonical decomposition, which for
/// a bracket is its whole decomposition: U+2329 and U+232A decompose to
/// U+3008 and U+3009. O(1).
fn canonical(c: char) -> char {
    let mut first = None;
    normalize::decompose(c, false, |part| {
        first.get_or_insert(part);
    });
    first.unwrap_or(c)
}

/// One paragraph's resolved levels.
#[derive(Clone, Debug)]
pub struct Paragraph {
    /// The paragraph embedding level.
    pub level: u8,
    /// Each character's level. A character X9 removes (an embedding,
    /// override, pop, or BN) takes the level of the character before it,
    /// or the paragraph level at the start.
    pub levels: Vec<u8>,
    /// Each character's original class, for L1.
    classes: Vec<BidiClass>,
}

/// The strong direction a class counts as in P2, X5c, N0, and N1: L, or R
/// for R, AL, EN, and AN when `numbers` count. O(1).
fn strong(class: BidiClass, numbers: bool) -> Option<BidiClass> {
    use BidiClass::*;
    match class {
        L => Some(L),
        R | AL => Some(R),
        EN | AN if numbers => Some(R),
        _ => None,
    }
}

/// Whether L1 resets a character of this class to the paragraph level at
/// the end of a line, with those after it up to the end: whitespace,
/// isolate formatters, the characters X9 removes (UAX #9, section 5.2),
/// and segment and paragraph separators. O(1).
pub fn resets_at_line_end(class: BidiClass) -> bool {
    use BidiClass::*;
    matches!(class, WS | FSI | LRI | RLI | PDI | S | B) || removed(class)
}

/// Whether X9 removes a character of this class.
fn removed(class: BidiClass) -> bool {
    use BidiClass::*;
    matches!(class, RLE | LRE | RLO | LRO | PDF | BN)
}

/// Whether a character of this class can put one of a paragraph at level 0
/// on a higher level: those written right to left, Arabic numbers (I1), and
/// what opens an embedding, override, or isolate (X2–X5c). Without them W7
/// makes every European number L, and all characters stay at level 0. O(1).
fn raises(class: BidiClass) -> bool {
    use BidiClass::*;
    matches!(class, R | AL | AN | LRE | RLE | LRO | RLO) || isolate_initiator(class)
}

fn isolate_initiator(class: BidiClass) -> bool {
    matches!(class, BidiClass::LRI | BidiClass::RLI | BidiClass::FSI)
}

/// The direction of a level: L when even, R when odd.
fn direction(level: u8) -> BidiClass {
    if level.is_multiple_of(2) {
        BidiClass::L
    } else {
        BidiClass::R
    }
}

/// The level of the first strong character of `classes[range]`, skipping
/// isolates, by P2 and P3: 1 for R or AL, else 0. O(range length).
fn first_strong_level(classes: &[BidiClass], range: Range<usize>, matching: &[usize]) -> u8 {
    let mut index = range.start;
    while index < range.end {
        let class = classes[index];
        match strong(class, false) {
            Some(BidiClass::L) => return 0,
            Some(_) => return 1,
            None if isolate_initiator(class) => index = matching[index],
            None => {}
        }
        index += 1;
    }
    0
}

/// An entry of the directional status stack (X1).
#[derive(Clone, Copy)]
struct Status {
    level: u8,
    override_class: Option<BidiClass>,
    isolate: bool,
}

impl Paragraph {
    /// Resolves `text` as one paragraph at `level` (0 or 1), or at the
    /// level P2 and P3 find when `None`. O(n).
    pub fn new(text: &str, level: Option<u8>) -> Paragraph {
        let mut classes = Vec::with_capacity(text.len());
        classes.extend(text.chars().map(|c| props::get(c).bidi_class));
        if level != Some(1) && !classes.iter().any(|&class| raises(class)) {
            return Paragraph {
                level: 0,
                levels: vec![0; classes.len()],
                classes,
            };
        }
        let bracket = |c| match props::get(c).bracket_type {
            BracketType::None => Bracket::None,
            BracketType::Open => Bracket::Open(canonical(c)),
            BracketType::Close => Bracket::Close(canonical(
                props::paired_bracket(c).expect("a closing bracket's pair"),
            )),
        };
        let brackets: Vec<Bracket> = text.chars().map(bracket).collect();
        Paragraph::resolve(classes, &brackets, level)
    }

    /// Resolves a paragraph given only its characters' classes, with no
    /// brackets to pair, as `BidiTest.txt` states its cases. O(n).
    pub fn from_classes(classes: &[BidiClass], level: Option<u8>) -> Paragraph {
        Paragraph::resolve(classes.to_vec(), &vec![Bracket::None; classes.len()], level)
    }

    /// The rules up to I2. O(n).
    fn resolve(original: Vec<BidiClass>, brackets: &[Bracket], level: Option<u8>) -> Paragraph {
        let n = original.len();
        // BD9: each isolate initiator's matching PDI, or n.
        let mut matching = vec![n; n];
        let mut matched_pdi = vec![false; n];
        let mut open = Vec::new();
        for (index, &class) in original.iter().enumerate() {
            if isolate_initiator(class) {
                open.push(index);
            } else if class == BidiClass::PDI {
                if let Some(initiator) = open.pop() {
                    matching[initiator] = index;
                    matched_pdi[index] = true;
                }
            } else if class == BidiClass::B {
                open.clear();
            }
        }
        let paragraph_level =
            level.unwrap_or_else(|| first_strong_level(&original, 0..n, &matching));

        let mut classes = original.clone();
        let mut embedding = vec![paragraph_level; n];
        explicit(
            &mut classes,
            &mut embedding,
            &original,
            &matching,
            paragraph_level,
        );
        let mut levels = embedding.clone();

        // X10: the level runs of the characters X9 keeps, linked across
        // isolates into isolating run sequences.
        let kept: Vec<usize> = (0..n).filter(|&index| !removed(original[index])).collect();
        let mut runs: Vec<Range<usize>> = Vec::new();
        let mut run_of = vec![usize::MAX; n];
        for (position, &index) in kept.iter().enumerate() {
            match runs.last_mut() {
                Some(run) if embedding[kept[run.end - 1]] == embedding[index] => {
                    run.end = position + 1
                }
                _ => runs.push(position..position + 1),
            }
            run_of[index] = runs.len() - 1;
        }
        let mut sequence = Vec::new();
        for run in &runs {
            let first = kept[run.start];
            if original[first] == BidiClass::PDI && matched_pdi[first] {
                continue;
            }
            sequence.clear();
            let mut run = run.clone();
            loop {
                sequence.extend(kept[run.clone()].iter().copied());
                let last = kept[run.end - 1];
                if !isolate_initiator(original[last]) || matching[last] >= n {
                    break;
                }
                run = runs[run_of[matching[last]]].clone();
            }
            let context = Context {
                original: &original,
                embedding: &embedding,
                brackets,
                matching: &matching,
                paragraph_level,
            };
            resolve_sequence(&sequence, &mut classes, &mut levels, &context);
        }

        // The characters X9 removed take the level of the one before.
        let mut previous = paragraph_level;
        for index in 0..n {
            if removed(original[index]) {
                levels[index] = previous;
            }
            previous = levels[index];
        }
        Paragraph {
            level: paragraph_level,
            levels,
            classes: original,
        }
    }

    /// The levels of the characters in `line`, by character index, after
    /// L1 resets separators and the whitespace before them and at the line's
    /// end to the paragraph level. O(line length).
    pub fn line_levels(&self, line: Range<usize>) -> Vec<u8> {
        use BidiClass::*;
        let mut levels = self.levels[line.clone()].to_vec();
        let classes = &self.classes[line];
        // Whitespace, isolate formatters, and the characters X9 removed,
        // which count as whitespace here (UAX #9, section 5.2).
        let space =
            |class: BidiClass| matches!(class, WS | FSI | LRI | RLI | PDI) || removed(class);
        let mut trailing = levels.len();
        for index in (0..levels.len()).rev() {
            let class = classes[index];
            if matches!(class, S | B) {
                levels[index] = self.level;
                trailing = index;
            } else if space(class) {
                if trailing == index + 1 {
                    levels[index] = self.level;
                    trailing = index;
                }
            } else {
                trailing = usize::MAX;
            }
        }
        levels
    }

    /// The runs of one level in `line`, as character ranges with their
    /// levels, in visual order from left to right (L1, L2). O(line length).
    pub fn visual_runs(&self, line: Range<usize>) -> Vec<(Range<usize>, u8)> {
        let start = line.start;
        let levels = self.line_levels(line);
        let mut runs: Vec<(Range<usize>, u8)> = Vec::new();
        for (offset, &level) in levels.iter().enumerate() {
            match runs.last_mut() {
                Some((run, run_level)) if *run_level == level => run.end = start + offset + 1,
                _ => runs.push((start + offset..start + offset + 1, level)),
            }
        }
        reorder(&mut runs, |run| run.1);
        runs
    }
}

/// Reorders `items`, in logical order with the levels `level` gives, into
/// visual order from left to right (L2), in place: the units paragraph
/// layout reorders, runs of one level each, take L2 whole. O(items).
pub fn reorder<T>(items: &mut [T], level: impl Fn(&T) -> u8) {
    let Some(first) = items.first().map(&level) else {
        return;
    };
    if items.iter().all(|item| level(item) == first) {
        if first % 2 == 1 {
            items.reverse();
        }
        return;
    }
    let levels: Vec<u8> = items.iter().map(level).collect();
    let mut order = visual_order(&levels);
    // Each cycle of the order moves its items one place on, and each place
    // that has its item names itself.
    for start in 0..items.len() {
        let mut at = start;
        loop {
            let from = std::mem::replace(&mut order[at], at);
            if from == start {
                break;
            }
            items.swap(at, from);
            at = from;
        }
    }
}

/// The visual order of characters at `levels`, as indices from left to
/// right (L2). O(n): a sequence at or above one level joins the one around
/// it whole, on its left where that one's level is odd and on its right
/// where it is even, which is what L2's reversals of it come to.
pub fn visual_order(levels: &[u8]) -> Vec<usize> {
    /// A sequence of characters at or above `level`, in visual order from
    /// `first` to `last`.
    struct Sequence {
        level: u8,
        first: usize,
        last: usize,
    }
    /// Joins `inner`, which follows `outer`, to it. O(1).
    fn join(outer: &mut Sequence, inner: &Sequence, next: &mut [usize]) {
        if outer.level % 2 == 1 {
            next[inner.last] = outer.first;
            outer.first = inner.first;
        } else {
            next[outer.last] = inner.first;
            outer.last = inner.last;
        }
    }
    // The character right of each, and the sequences not yet ended, each
    // inside the one before it, of a lower level.
    let mut next = vec![usize::MAX; levels.len()];
    let mut open: Vec<Sequence> = Vec::new();
    for (index, &level) in levels.iter().enumerate() {
        while let Some(inner) = open.pop_if(|inner| inner.level > level) {
            match open.last_mut() {
                Some(outer) if outer.level >= level => join(outer, &inner, &mut next),
                // It starts a sequence of this level.
                _ => open.push(Sequence { level, ..inner }),
            }
        }
        let this = Sequence {
            level,
            first: index,
            last: index,
        };
        match open.last_mut() {
            Some(outer) if outer.level == level => join(outer, &this, &mut next),
            _ => open.push(this),
        }
    }
    while let Some(inner) = open.pop() {
        match open.last_mut() {
            Some(outer) => join(outer, &inner, &mut next),
            None => {
                let first = Some(inner.first);
                let right = |&at: &usize| Some(next[at]).filter(|&at| at != usize::MAX);
                return std::iter::successors(first, right).collect();
            }
        }
    }
    Vec::new()
}

/// X1–X9: explicit levels and overrides, leaving the classes X9 removes in
/// place for the caller to skip. O(n).
fn explicit(
    classes: &mut [BidiClass],
    levels: &mut [u8],
    original: &[BidiClass],
    matching: &[usize],
    paragraph_level: u8,
) {
    use BidiClass::*;
    let initial = Status {
        level: paragraph_level,
        override_class: None,
        isolate: false,
    };
    let mut stack = vec![initial];
    let mut overflow_isolates = 0usize;
    let mut overflow_embeddings = 0usize;
    let mut valid_isolates = 0usize;
    for index in 0..classes.len() {
        let top = *stack.last().expect("the stack keeps its first entry");
        let class = original[index];
        match class {
            RLE | LRE | RLO | LRO => {
                let level = if matches!(class, RLE | RLO) {
                    (top.level + 1) | 1
                } else {
                    (top.level + 2) & !1
                };
                levels[index] = top.level;
                if level <= MAX_DEPTH && overflow_isolates == 0 && overflow_embeddings == 0 {
                    stack.push(Status {
                        level,
                        override_class: match class {
                            RLO => Some(R),
                            LRO => Some(L),
                            _ => None,
                        },
                        isolate: false,
                    });
                } else if overflow_isolates == 0 {
                    overflow_embeddings += 1;
                }
            }
            RLI | LRI | FSI => {
                levels[index] = top.level;
                if let Some(class) = top.override_class {
                    classes[index] = class;
                }
                let rtl = match class {
                    RLI => true,
                    LRI => false,
                    _ => first_strong_level(original, index + 1..matching[index], matching) == 1,
                };
                let level = if rtl {
                    (top.level + 1) | 1
                } else {
                    (top.level + 2) & !1
                };
                if level <= MAX_DEPTH && overflow_isolates == 0 && overflow_embeddings == 0 {
                    valid_isolates += 1;
                    stack.push(Status {
                        level,
                        override_class: None,
                        isolate: true,
                    });
                } else {
                    overflow_isolates += 1;
                }
            }
            PDI => {
                if overflow_isolates > 0 {
                    overflow_isolates -= 1;
                } else if valid_isolates > 0 {
                    overflow_embeddings = 0;
                    while !stack.last().expect("an isolate entry").isolate {
                        stack.pop();
                    }
                    stack.pop();
                    valid_isolates -= 1;
                }
                let top = *stack.last().expect("the stack keeps its first entry");
                levels[index] = top.level;
                if let Some(class) = top.override_class {
                    classes[index] = class;
                }
            }
            PDF => {
                levels[index] = top.level;
                if overflow_isolates == 0 {
                    if overflow_embeddings > 0 {
                        overflow_embeddings -= 1;
                    } else if !top.isolate && stack.len() >= 2 {
                        stack.pop();
                    }
                }
            }
            B => {
                // X8: a paragraph separator ends every embedding.
                levels[index] = paragraph_level;
                stack.truncate(1);
                overflow_isolates = 0;
                overflow_embeddings = 0;
                valid_isolates = 0;
            }
            BN => levels[index] = top.level,
            _ => {
                levels[index] = top.level;
                if let Some(class) = top.override_class {
                    classes[index] = class;
                }
            }
        }
    }
}

/// What every isolating run sequence of a paragraph reads.
struct Context<'a> {
    /// The characters' classes before the X rules.
    original: &'a [BidiClass],
    /// The embedding levels X1–X8 give.
    embedding: &'a [u8],
    brackets: &'a [Bracket],
    /// Each isolate initiator's matching PDI, or the paragraph's length.
    matching: &'a [usize],
    paragraph_level: u8,
}

/// W1–I2 for one isolating run sequence, the indices `sequence`. O(length
/// of the sequence).
fn resolve_sequence(
    sequence: &[usize],
    classes: &mut [BidiClass],
    levels: &mut [u8],
    context: &Context,
) {
    use BidiClass::*;
    let Context {
        original,
        embedding,
        brackets,
        matching,
        paragraph_level,
    } = *context;
    let n = classes.len();
    let first = sequence[0];
    let level = embedding[first];
    let last = *sequence.last().expect("a sequence has a character");
    // X10: sos and eos from the levels beside the sequence, skipping the
    // characters X9 removed.
    let before = (0..first).rev().find(|&index| !removed(original[index]));
    let after = (last + 1..n).find(|&index| !removed(original[index]));
    let sos = direction(level.max(before.map_or(paragraph_level, |index| embedding[index])));
    let unmatched_initiator = isolate_initiator(original[last]) && matching[last] >= n;
    let eos_level = match after {
        Some(index) if !unmatched_initiator => embedding[index],
        _ => paragraph_level,
    };
    let eos = direction(level.max(eos_level));
    let mut types: Vec<BidiClass> = sequence.iter().map(|&index| classes[index]).collect();
    let count = types.len();

    // W1: marks take the type before them, or ON after an isolate formatter.
    for i in 0..count {
        if types[i] == NSM {
            types[i] = match i.checked_sub(1).map(|i| types[i]) {
                None => sos,
                Some(previous) if isolate_initiator(previous) || previous == PDI => ON,
                Some(previous) => previous,
            };
        }
    }
    // W2, W3: European numbers after Arabic letters are Arabic; AL is R.
    let mut last_strong = sos;
    for class in types.iter_mut() {
        match *class {
            L | R | AL => last_strong = *class,
            EN if last_strong == AL => *class = AN,
            _ => {}
        }
    }
    for class in types.iter_mut() {
        if *class == AL {
            *class = R;
        }
    }
    // W4: one separator between numbers of a kind joins them.
    for i in 1..count.saturating_sub(1) {
        let (previous, next) = (types[i - 1], types[i + 1]);
        types[i] = match (previous, types[i], next) {
            (EN, ES | CS, EN) => EN,
            (AN, CS, AN) => AN,
            (_, class, _) => class,
        };
    }
    // W5: terminators beside European numbers become them.
    let mut i = 0;
    while i < count {
        if types[i] != ET {
            i += 1;
            continue;
        }
        let end = i + types[i..].iter().take_while(|&&class| class == ET).count();
        let beside = (i > 0 && types[i - 1] == EN) || (end < count && types[end] == EN);
        if beside {
            types[i..end].fill(EN);
        }
        i = end;
    }
    // W6, W7: remaining separators and terminators are neutral; European
    // numbers after L are L.
    let mut last_strong = sos;
    for class in types.iter_mut() {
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
    let neutral = |class: BidiClass| matches!(class, B | S | WS | ON | LRI | RLI | FSI | PDI);
    let embedding = direction(level);
    let mut i = 0;
    while i < count {
        if !neutral(types[i]) {
            i += 1;
            continue;
        }
        let end = i + types[i..]
            .iter()
            .take_while(|&&class| neutral(class))
            .count();
        let before = if i == 0 {
            sos
        } else {
            strong(types[i - 1], true).unwrap_or(embedding)
        };
        let after = if end == count {
            eos
        } else {
            strong(types[end], true).unwrap_or(embedding)
        };
        types[i..end].fill(if before == after { before } else { embedding });
        i = end;
    }

    // I1, I2.
    for (&index, &class) in sequence.iter().zip(&types) {
        levels[index] += match (level % 2, class) {
            (0, R) => 1,
            (0, AN | EN) => 2,
            (1, L | EN | AN) => 1,
            _ => 0,
        };
        classes[index] = class;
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
    use BidiClass::*;
    let count = types.len();
    let mut stack: Vec<(char, usize)> = Vec::with_capacity(BRACKET_STACK);
    // The closing bracket paired with each opening one, by position.
    let mut close_of: Vec<Option<usize>> = vec![None; count];
    let mut any = false;
    for (position, &index) in sequence.iter().enumerate() {
        if types[position] != ON {
            continue;
        }
        match brackets[index] {
            Bracket::Open(key) => {
                if stack.len() == BRACKET_STACK {
                    break;
                }
                stack.push((key, position));
            }
            Bracket::Close(key) => {
                if let Some(depth) = stack.iter().rposition(|&(open, _)| open == key) {
                    close_of[stack[depth].1] = Some(position);
                    stack.truncate(depth);
                    any = true;
                }
            }
            Bracket::None => {}
        }
    }
    if !any {
        return;
    }

    let embedding = direction(level);
    let opposite = if embedding == L { R } else { L };
    // Strong types of each direction before each position. Pairs nest, and
    // N0 rewrites only a pair's brackets and the marks after them, so the
    // inside of a pair is as W7 left it when the pair resolves.
    let mut matching_before = vec![0usize; count + 1];
    let mut opposite_before = vec![0usize; count + 1];
    for (position, &class) in types.iter().enumerate() {
        let strong = strong(class, true);
        matching_before[position + 1] =
            matching_before[position] + usize::from(strong == Some(embedding));
        opposite_before[position + 1] =
            opposite_before[position] + usize::from(strong == Some(opposite));
    }
    // The strong type before each opening bracket, found by one cursor:
    // N0 rewrites only positions at or after the latest opening bracket.
    let mut cursor = 0;
    let mut context = sos;
    for open in 0..count {
        let Some(close) = close_of[open] else {
            continue;
        };
        while cursor < open {
            if let Some(class) = strong(types[cursor], true) {
                context = class;
            }
            cursor += 1;
        }
        let inside = |before: &[usize]| before[close] - before[open + 1] > 0;
        let class = if inside(&matching_before) {
            embedding
        } else if inside(&opposite_before) {
            if context == opposite {
                opposite
            } else {
                embedding
            }
        } else {
            continue;
        };
        for bracket in [open, close] {
            types[bracket] = class;
            // Marks that followed the bracket before W1 follow its type.
            for position in bracket + 1..count {
                if original[sequence[position]] != NSM {
                    break;
                }
                types[position] = class;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use BidiClass::*;

    fn levels(classes: &[BidiClass], level: Option<u8>) -> (u8, Vec<u8>) {
        let paragraph = Paragraph::from_classes(classes, level);
        let line = paragraph.line_levels(0..classes.len());
        (paragraph.level, line)
    }

    #[test]
    fn paragraph_level_follows_the_first_strong_character() {
        assert_eq!(levels(&[ON, R, L], None).0, 1);
        assert_eq!(levels(&[ON, AL], None).0, 1);
        assert_eq!(levels(&[EN, L, R], None).0, 0);
        assert_eq!(levels(&[ON], None).0, 0);
        // P2 skips isolates.
        assert_eq!(levels(&[RLI, R, PDI, L], None).0, 0);
        assert_eq!(levels(&[R, L], Some(0)).0, 0);
    }

    #[test]
    fn classes_that_raise_no_level_leave_every_character_at_0() {
        let flat = [L, EN, ES, ET, CS, NSM, BN, B, S, WS, ON, PDF, PDI];
        assert!(!flat.into_iter().any(raises));
        // Every text of up to four such classes.
        let mut texts: Vec<Vec<BidiClass>> = vec![Vec::new()];
        for from in [0, 1, 14, 183] {
            let last = texts[from..].iter();
            let longer: Vec<_> = last
                .flat_map(|text| flat.map(|class| [&text[..], &[class]].concat()))
                .collect();
            texts.extend(longer);
        }
        assert_eq!(texts.len(), 30_941);
        for text in texts {
            for level in [None, Some(0)] {
                let paragraph = Paragraph::from_classes(&text, level);
                assert_eq!(paragraph.level, 0, "{text:?}");
                assert!(paragraph.levels.iter().all(|&level| level == 0), "{text:?}");
            }
        }
    }

    #[test]
    fn weak_types() {
        // W2: AL EN → AL AN; W1: R NSM → R R.
        assert_eq!(levels(&[AL, EN], Some(0)).1, vec![1, 2]);
        assert_eq!(levels(&[R, NSM], Some(0)).1, vec![1, 1]);
        // W4: EN CS EN stays one number; W5: ET EN → EN EN.
        assert_eq!(levels(&[R, EN, CS, EN], Some(0)).1, vec![1, 2, 2, 2]);
        assert_eq!(levels(&[R, ET, EN], Some(0)).1, vec![1, 2, 2]);
        // W7: EN after L is L.
        assert_eq!(levels(&[L, EN], Some(1)).1, vec![2, 2]);
    }

    #[test]
    fn neutrals_and_trailing_whitespace() {
        // N1: a neutral between R and R is R; N2: between L and R it takes
        // the embedding direction.
        assert_eq!(levels(&[R, ON, R], Some(0)).1, vec![1, 1, 1]);
        assert_eq!(levels(&[L, ON, R], Some(0)).1, vec![0, 0, 1]);
        // L1: trailing whitespace returns to the paragraph level.
        assert_eq!(levels(&[R, WS], Some(0)).1, vec![1, 0]);
        assert_eq!(levels(&[L, WS, S, L], Some(1)).1, vec![2, 1, 1, 2]);
    }

    #[test]
    fn explicit_embeddings_overrides_and_isolates() {
        assert_eq!(levels(&[RLE, L, PDF], Some(0)).1[1], 2);
        assert_eq!(levels(&[RLO, L, PDF], Some(0)).1[1], 1);
        assert_eq!(levels(&[LRI, R, PDI, R], Some(1)).1, vec![1, 3, 1, 1]);
        // FSI takes the direction of its first strong character.
        assert_eq!(levels(&[FSI, R, PDI], Some(0)).1, vec![0, 1, 0]);
        // Overflow: embeddings past level 125 are ignored.
        let mut deep = vec![LRE; 70];
        deep.push(L);
        let resolved = levels(&deep, Some(0));
        assert_eq!(*resolved.1.last().unwrap(), 124);
    }

    #[test]
    fn brackets_pair_by_n0() {
        // From UAX #9's N0 examples: AB(CD[&ef]!)gh in an RTL paragraph.
        let text = "\u{5D0}\u{5D1}(\u{5D2}\u{5D3}[&ef]!)gh";
        let paragraph = Paragraph::new(text, Some(1));
        assert_eq!(
            paragraph.line_levels(0..text.chars().count()),
            vec![1, 1, 1, 1, 1, 1, 1, 2, 2, 1, 1, 1, 2, 2]
        );
        // Canonically equivalent brackets pair and take the L inside them;
        // brackets that do not pair are neutrals between L and R.
        let paired = Paragraph::new("a\u{2329}b\u{3009}\u{5D0}", Some(1));
        assert_eq!(paired.line_levels(0..5), vec![2, 2, 2, 2, 1]);
        let unpaired = Paragraph::new("a[b)\u{5D0}", Some(1));
        assert_eq!(unpaired.line_levels(0..5), vec![2, 2, 2, 1, 1]);
    }

    #[test]
    fn reordering() {
        assert_eq!(visual_order(&[0, 0, 1, 1, 0]), vec![0, 1, 3, 2, 4]);
        assert_eq!(visual_order(&[1, 2, 2, 1]), vec![3, 1, 2, 0]);
        let paragraph = Paragraph::new("ab \u{5D0}\u{5D1} c", Some(0));
        let runs = paragraph.visual_runs(0..7);
        assert_eq!(runs, vec![(0..3, 0), (3..5, 1), (5..7, 0)]);
        let paragraph = Paragraph::new("\u{5D0} ab", Some(1));
        assert_eq!(paragraph.visual_runs(0..4), vec![(2..4, 2), (0..2, 1)]);
    }

    #[test]
    fn the_visual_order_is_what_the_reversals_of_l2_give() {
        let mut state = 1u32;
        let mut random = |n: u32| {
            state = state.wrapping_mul(1_103_515_245).wrapping_add(12345);
            (state >> 16) % n
        };
        for _ in 0..5000 {
            let (count, lowest, depth) = (random(12), random(4), 1 + random(6));
            let levels: Vec<u8> = (0..count).map(|_| (lowest + random(depth)) as u8).collect();
            // L2 as the rule states it.
            let mut order: Vec<usize> = (0..levels.len()).collect();
            for reversed in (1..=9).rev() {
                for run in
                    order.chunk_by_mut(|&a, &b| (levels[a] >= reversed) == (levels[b] >= reversed))
                {
                    if levels[run[0]] >= reversed {
                        run.reverse();
                    }
                }
            }
            assert_eq!(visual_order(&levels), order, "{levels:?}");
            let mut items: Vec<(usize, u8)> = levels.iter().copied().enumerate().collect();
            reorder(&mut items, |item| item.1);
            assert!(items.iter().map(|item| item.0).eq(order), "{levels:?}");
        }
    }

    #[test]
    fn paragraphs_split_after_separators() {
        let text = "a\r\nb\u{2029}c";
        let found: Vec<&str> = paragraphs(text).map(|range| &text[range]).collect();
        assert_eq!(found, vec!["a\r\n", "b\u{2029}", "c"]);
        assert_eq!(paragraphs("").count(), 0);
    }
}
