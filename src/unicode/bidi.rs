//! The Unicode Bidirectional Algorithm (UAX #9): paragraphs (P1), their
//! levels (P2, P3), explicit embeddings, overrides, and isolates (X1–X10),
//! weak and neutral types with bracket pairs (W1–W7, N0–N2), implicit
//! levels (I1, I2), and line reordering (L1, L2).
//!
//! One pass over the text gives its runs of one level. A `Sequence` is what
//! the text so far says to the rest of its isolating run sequence: the last few
//! types, and where the characters start whose level waits for what follows.
//!
//! Lines reorder as runs of one level, which keeps each run's marks after
//! their bases, so L3 needs no step; L4's mirrored glyphs come from
//! [`props::mirror`] for characters at odd levels.

use std::borrow::Cow;
use std::collections::HashMap;
use std::ops::Range;

use super::props::{self, BidiClass, BracketType, Class, Place};
use super::scan;
use crate::simd::pairs::STEP;
use BidiClass::*;

/// The deepest embedding level (BD2).
pub const MAX_DEPTH: u8 = 125;

/// The deepest stack of brackets BD16 tracks.
const BRACKET_STACK: usize = 63;

/// The byte ranges of `text`'s paragraphs (P1): each ends after a
/// paragraph separator, CR LF counting as one. O(n).
pub fn paragraphs(text: &str) -> impl Iterator<Item = Range<usize>> + '_ {
    let mut start = 0;
    std::iter::from_fn(move || {
        let rest = text
            .as_bytes()
            .get(start..)
            .filter(|rest| !rest.is_empty())?;
        let end = start + separator_end(rest);
        Some(std::mem::replace(&mut start, end)..end)
    })
}

/// Where the first paragraph separator of the UTF-8 `text` ends, or the text.
/// O(bytes up to there).
fn separator_end(text: &[u8]) -> usize {
    const WIDTH: usize = 32;
    // The controls of ASCII but the tab, U+0085, and U+2029.
    let may_start = |first: u8, second: u8, third: u8| {
        (first < 0x20) & (first != b'\t')
            | (first == 0xC2) & (second == 0x85)
            | (first == 0xE2) & (second == 0x80) & (third == 0xA9)
    };
    let mut at = 0;
    while at < text.len() {
        let mut last = [0xFF; WIDTH + 2];
        let window = text[at..].first_chunk().unwrap_or_else(|| {
            last[..text.len() - at].copy_from_slice(&text[at..]);
            &last
        });
        let places = || window.iter().zip(&window[1..]).zip(&window[2..]);
        if places().fold(false, |any, ((&a, &b), &c)| any | may_start(a, b, c)) {
            for (place, ((&first, &second), &third)) in places().enumerate() {
                let length = match first {
                    b'\r' if second == b'\n' => 2,
                    b'\n' | b'\r' | 0x1C..=0x1E => 1,
                    0xC2 if second == 0x85 => 2,
                    0xE2 if may_start(first, second, third) => 3,
                    _ => continue,
                };
                return at + place + length;
            }
        }
        at += WIDTH;
    }
    text.len()
}

/// One paragraph's resolved levels.
#[derive(Clone, Debug)]
pub struct Paragraph {
    /// The paragraph embedding level.
    pub level: u8,
    /// Its runs of characters of one level, each by the byte where it ends; none
    /// where all characters are at the paragraph's. A character X9 removes (an
    /// embedding, override, pop, or BN) has the level of the character before it,
    /// or the paragraph's at the start.
    pub runs: Vec<(usize, u8)>,
    /// Where its segment and paragraph separators end, for L1, if it has runs.
    separators: Vec<usize>,
}

/// Whether L1 resets a character of this class to the paragraph level at
/// the end of a line, with those after it up to the end: whitespace,
/// isolate formatters, the characters X9 removes (UAX #9, section 5.2),
/// and segment and paragraph separators. O(1).
pub fn resets_at_line_end(class: BidiClass) -> bool {
    matches!(
        class,
        WS | FSI | LRI | RLI | PDI | S | B | RLE | LRE | RLO | LRO | PDF | BN
    )
}

/// Whether a character of `text` can put one of a paragraph at level 0 on a higher
/// level: one written right to left, an Arabic number (I1), or what opens an
/// embedding, override, or isolate (X2–X5c). Without them W7 makes every European
/// number L, and all characters stay at level 0. O(n).
fn raises(text: &str) -> bool {
    let text = text.as_bytes();
    let mut from = 0;
    while let Some((end, found)) = scan::places(text, from, &props::RAISING) {
        let starts = (0..STEP).filter(|at| found >> at & 1 != 0);
        let mut places = starts.filter_map(|at| Place::read(text, end - STEP + at));
        let raises = |class| matches!(class, R | AL | AN | LRE | RLE | LRO | RLO | LRI | RLI | FSI);
        if places.any(|(place, _)| raises(place.class().bidi())) {
            return true;
        }
        from = end;
    }
    false
}

/// The direction of a level: L when even, R when odd. O(1).
fn direction(level: u8) -> BidiClass {
    if level.is_multiple_of(2) { L } else { R }
}

/// The level of the first strong character of `text` outside isolates, by P2 and P3:
/// 1 for R or AL, else 0. O(bytes up to it).
fn first_strong_level(text: &str) -> u8 {
    let (mut at, mut isolates) = (0, 0);
    while let Some((place, next)) = Place::read(text.as_bytes(), at) {
        match place.class().bidi() {
            B => return 0,
            LRI | RLI | FSI => isolates += 1,
            PDI if isolates > 0 => isolates -= 1,
            L if isolates == 0 => return 0,
            R | AL if isolates == 0 => return 1,
            _ => {}
        }
        at = next;
    }
    0
}

impl Paragraph {
    /// Resolves `text` as one paragraph at `level` (0 or 1), or at the
    /// level P2 and P3 find when `None`. O(n) for n bytes.
    pub fn new(text: &str, level: Option<u8>) -> Paragraph {
        if level != Some(1) && !raises(text) {
            return Paragraph {
                level: 0,
                runs: Vec::new(),
                separators: Vec::new(),
            };
        }
        let level = level.unwrap_or_else(|| first_strong_level(text));
        let mut resolver = Resolver {
            ahead: Ahead {
                text,
                isolates: HashMap::new(),
                stack: Vec::new(),
            },
            level,
            explicit: Explicit::new(level),
            sequence: Sequence::new(level, direction(level)),
            suspended: Vec::new(),
            starts: None,
            runs: Runs::new(level),
            separators: Vec::new(),
        };
        // The type of the character before, if one more of it changes nothing, and a
        // space behind a letter: another letter of its type puts both at its level.
        let (mut before, mut space) = (None, None);
        let mut at = 0;
        while let Some((place, next)) = Place::read(text.as_bytes(), at) {
            let (class, own) = (place.class(), place.class().bidi());
            if before == Some(own) {
                space = None;
            } else if own == WS && matches!(before, Some(L | R | AL)) {
                space = space.or(Some((class, at, next)));
            } else {
                if let Some((class, at, next)) = space.take() {
                    resolver.take(class, at, next);
                }
                resolver.take(class, at, next);
                before =
                    Some(own).filter(|own| matches!(own, L | R | AL | EN | AN | NSM | WS | BN));
            }
            at = next;
        }
        if let Some((class, at, next)) = space {
            resolver.take(class, at, next);
        }
        resolver.end_all();
        Paragraph {
            level,
            runs: resolver.runs.finish(text.len(), level),
            separators: resolver.separators,
        }
    }

    /// The runs of one level of the bytes `line` of `text`, the paragraph, each by
    /// its end, after L1 resets separators and the whitespace before them and at the
    /// line's end to the paragraph level. O(bytes of what is reset, and runs, in the
    /// line, + log of those in the paragraph).
    pub fn line_runs(&self, text: &str, line: Range<usize>) -> Vec<(usize, u8)> {
        if self.runs.is_empty() {
            let whole = (!line.is_empty()).then_some((line.end, self.level));
            return whole.into_iter().collect();
        }
        let mut found: Vec<(usize, u8)> = Vec::new();
        let mut put = |end: usize, level: u8| match found.last_mut() {
            Some(run) if run.1 == level => run.0 = end,
            _ => found.push((end, level)),
        };
        let first = |ends: &[usize]| ends.partition_point(|&end| end <= line.start);
        let separators = &self.separators[first(&self.separators)..];
        let separators = separators.iter().copied().take_while(|&end| end < line.end);
        let mut at = line.start;
        let after = self.runs.partition_point(|run| run.0 <= at);
        let mut runs = self.runs[after..].iter().copied().peekable();
        for end in separators.chain([line.end]) {
            let resets = |c| resets_at_line_end(Place::of(c).class().bidi());
            let reset = at + text[at..end].trim_end_matches(resets).len();
            while at < reset {
                let (own, level) = runs.peek().copied().unwrap_or((reset, self.level));
                at = own.min(reset);
                put(at, level);
                runs.next_if(|run| run.0 <= at);
            }
            if at < end {
                put(end, self.level);
                at = end;
                while runs.next_if(|run| run.0 <= at).is_some() {}
            }
        }
        found
    }

    /// The runs of one level in the bytes `line` of `text`, the paragraph, with their
    /// levels, in visual order from left to right (L1, L2). O(line length).
    pub fn visual_runs(&self, text: &str, line: Range<usize>) -> Vec<(Range<usize>, u8)> {
        let mut start = line.start;
        let runs = self.line_runs(text, line).into_iter();
        let mut runs: Vec<_> = runs
            .map(|(end, level)| (std::mem::replace(&mut start, end)..end, level))
            .collect();
        reorder(&mut runs, |run| run.1);
        runs
    }
}

/// A paragraph's text, and the isolates that have been read ahead of the pass over it.
struct Ahead<'a> {
    text: &'a str,
    /// The first strong character of each, outside those in it (P2), and where it ends:
    /// at the PDI that matches it (BD9), else with the paragraph; by where its content
    /// starts.
    isolates: HashMap<usize, (Option<BidiClass>, usize)>,
    /// What [`pairs`] uses.
    stack: Vec<(char, usize)>,
}

impl Ahead<'_> {
    /// The isolate whose content starts at `start`. O(1), but O(bytes in it) for the
    /// outermost one that is asked for, which finds those in it too.
    fn isolate(&mut self, start: usize) -> (Option<BidiClass>, usize) {
        if let Some(&found) = self.isolates.get(&start) {
            return found;
        }
        let (mut at, mut open) = (start, vec![(start, None)]);
        while let Some((start, strong)) = open.last_mut()
            && let Some((place, next)) = Place::read(self.text.as_bytes(), at)
        {
            match place.class().bidi() {
                class @ (L | R | AL) => *strong = strong.or(Some(class)),
                LRI | RLI | FSI => open.push((next, None)),
                PDI => {
                    self.isolates.insert(*start, (*strong, at));
                    open.pop();
                }
                B => break,
                _ => {}
            }
            at = next;
        }
        let rest = open
            .into_iter()
            .map(|(start, strong)| (start, (strong, at)));
        self.isolates.extend(rest);
        self.isolates[&start]
    }
}

/// The pass over a paragraph at `level`, as far as it has read its text.
struct Resolver<'a> {
    ahead: Ahead<'a>,
    level: u8,
    explicit: Explicit,
    /// The isolating run sequence of the last character, and those that go on behind an
    /// isolate, each with the number of embeddings around it.
    sequence: Sequence,
    suspended: Vec<(usize, Sequence)>,
    /// That number, if the last character starts an isolate.
    starts: Option<usize>,
    runs: Runs,
    separators: Vec<usize>,
}

impl Resolver<'_> {
    /// Takes in the character of `class` from the byte `at` to `next`. O(1), but for
    /// an FSI as [`Ahead::isolate`], for a bracket as [`Sequence::open`], and for the
    /// sequences and runs that wait, each ended once.
    #[inline(never)]
    fn take(&mut self, class: Class, at: usize, next: usize) {
        let own = class.bidi();
        if let S | B = own {
            self.separators.push(next);
        }
        if own == B {
            // X8: it ends them all.
            self.end_all();
        }
        let outside = self.explicit.around.len();
        let Some((level, taken)) = self.explicit.take(own, &mut self.ahead, next) else {
            return;
        };
        let inside = self.explicit.around.len();
        // X10: a level's run ends the sequence, unless an isolate starts there, behind
        // which the sequence goes on.
        if own == PDI
            && let Some((_, outer)) = self.suspended.pop_if(|outer| outer.0 == inside)
        {
            std::mem::replace(&mut self.sequence, outer).end(level, &mut self.runs);
        } else if level != self.sequence.level {
            let start = direction(level.max(self.sequence.level));
            let mut outer = std::mem::replace(&mut self.sequence, Sequence::new(level, start));
            if let Some(around) = self.starts {
                outer.suspend(&mut self.runs);
                self.suspended.push((around, outer));
            } else {
                outer.end(level, &mut self.runs);
            }
        }
        self.starts = (inside > outside).then_some(outside);
        let bracket = match taken {
            ON => class.bracket(),
            _ => BracketType::None,
        };
        let (sequence, runs) = (&mut self.sequence, &mut self.runs);
        match bracket {
            BracketType::None => sequence.take(taken, at, runs),
            BracketType::Open => sequence.open(&mut self.ahead, at, &self.explicit, runs),
            BracketType::Close => sequence.close(at, runs),
        }
    }

    /// The paragraph ends, and another may start. O(sequences that go on behind an isolate).
    fn end_all(&mut self) {
        let new = Sequence::new(self.level, direction(self.level));
        let last = std::mem::replace(&mut self.sequence, new);
        last.end(self.level, &mut self.runs);
        for (_, sequence) in self.suspended.drain(..) {
            sequence.end(self.level, &mut self.runs);
        }
    }
}

/// The runs of one level of a text's start, each by its end.
struct Runs {
    ended: Vec<(usize, u8)>,
    /// Where the last one starts, and its level.
    start: usize,
    level: u8,
}

/// The level of a run whose sequence goes on behind an isolate, which decides it.
const OPEN: u8 = u8::MAX;

impl Runs {
    fn new(level: u8) -> Runs {
        Runs {
            ended: Vec::new(),
            start: 0,
            level,
        }
    }

    /// The characters from `at` on are at `level`. O(1).
    #[inline]
    fn mark(&mut self, at: usize, level: u8) {
        if level != self.level {
            self.start_run(at, level);
        }
    }

    /// O(1).
    fn start_run(&mut self, at: usize, level: u8) {
        if at > self.start {
            self.ended.push((at, self.level));
        }
        (self.start, self.level) = (at, level);
    }

    /// The runs of a text that ends at `end`, none where all are at `level`.
    /// O(runs).
    fn finish(mut self, end: usize, level: u8) -> Vec<(usize, u8)> {
        if self.ended.is_empty() && self.level == level {
            return self.ended;
        }
        self.start_run(end, level);
        // Those that were open may be as the ones beside them.
        self.ended.dedup_by(|next, run| {
            let same = next.1 == run.1;
            if same {
                run.0 = next.0;
            }
            same
        });
        self.ended
    }
}

/// An entry of the directional status stack (X1).
#[derive(Clone, Copy)]
struct Status {
    level: u8,
    override_class: Option<BidiClass>,
    isolate: bool,
}

impl Status {
    /// The level and class of a character of `class` that lies in it. O(1).
    #[inline(always)]
    fn of(&self, class: BidiClass) -> (u8, BidiClass) {
        (self.level, self.override_class.unwrap_or(class))
    }
}

/// X1–X8, as far as the text has been read.
#[derive(Clone)]
struct Explicit {
    /// The innermost embedding or isolate, or the paragraph, and those around it.
    inner: Status,
    around: Vec<Status>,
    /// How many of them are isolates, and how many isolates and embeddings inside are
    /// too deep to be among them.
    isolates: usize,
    deep_isolates: usize,
    deep_embeddings: usize,
}

impl Explicit {
    fn new(level: u8) -> Explicit {
        Explicit {
            inner: Status {
                level,
                override_class: None,
                isolate: false,
            },
            around: Vec::new(),
            isolates: 0,
            deep_isolates: 0,
            deep_embeddings: 0,
        }
    }

    /// Takes in a character of `class`, behind which the text goes on at `next`: its
    /// level and its class, an override's under one; `None` if X9 removes it. O(1),
    /// but for an FSI as [`Ahead::isolate`].
    #[inline(always)]
    fn take(
        &mut self,
        class: BidiClass,
        ahead: &mut Ahead,
        next: usize,
    ) -> Option<(u8, BidiClass)> {
        self.own(class)
            .or_else(|| self.take_format(class, ahead, next))
    }

    /// The level and class of a character of `class` that starts and ends nothing. O(1).
    #[inline(always)]
    fn own(&self, class: BidiClass) -> Option<(u8, BidiClass)> {
        let plain = matches!(
            class,
            L | R | AL | EN | ES | ET | AN | CS | NSM | S | WS | ON
        );
        plain.then(|| self.inner.of(class))
    }

    /// [`Explicit::take`], for the classes that end or start one, and BN.
    fn take_format(
        &mut self,
        class: BidiClass,
        ahead: &mut Ahead,
        next: usize,
    ) -> Option<(u8, BidiClass)> {
        // What ends an embedding or isolate lies outside it.
        match class {
            PDI if self.deep_isolates > 0 => self.deep_isolates -= 1,
            PDI if self.isolates > 0 => {
                (self.isolates, self.deep_embeddings) = (self.isolates - 1, 0);
                while let Some(outer) = self.around.pop() {
                    if std::mem::replace(&mut self.inner, outer).isolate {
                        break;
                    }
                }
            }
            PDF if self.deep_isolates > 0 => {}
            PDF if self.deep_embeddings > 0 => self.deep_embeddings -= 1,
            PDF if !self.inner.isolate => self.inner = self.around.pop().unwrap_or(self.inner),
            // X8: a paragraph separator ends them all.
            B => *self = Explicit::new(self.around.first().unwrap_or(&self.inner).level),
            _ => {}
        }
        let own = self.inner.of(class);
        let level = own.0;
        // What starts one lies outside it too.
        let (side, override_class) = match class {
            LRE | LRI => (L, None),
            RLE | RLI => (R, None),
            LRO => (L, Some(L)),
            RLO => (R, Some(R)),
            FSI => match ahead.isolate(next).0 {
                Some(R | AL) => (R, None),
                _ => (L, None),
            },
            PDF | BN => return None,
            _ => return Some(own),
        };
        // The least level above that is of its side.
        let level = match side {
            R => (level + 1) | 1,
            _ => (level + 2) & !1,
        };
        let isolate = matches!(class, LRI | RLI | FSI);
        if level <= MAX_DEPTH && self.deep_isolates == 0 && self.deep_embeddings == 0 {
            self.around.push(self.inner);
            self.isolates += usize::from(isolate);
            self.inner = Status {
                level,
                override_class,
                isolate,
            };
        } else if isolate {
            self.deep_isolates += 1;
        } else if self.deep_isolates == 0 {
            self.deep_embeddings += 1;
        }
        isolate.then_some(own)
    }
}

/// An isolating run sequence (BD13), as far as the text has been read.
struct Sequence {
    level: u8,
    /// The last L, R, or AL, which numbers go by (W2, W7).
    strong: BidiClass,
    /// The type of the last character, which marks take (W1); BN for a bracket that N0
    /// gave a direction, which they follow.
    last: BidiClass,
    /// The direction before the characters that wait (N1), and where those start.
    before: BidiClass,
    waiting: Option<usize>,
    /// Where the last of them start that a number after them takes, and its type:
    /// terminators (W5), or one separator behind a number (W4).
    tail: Option<(usize, BidiClass)>,
    /// The runs of those that wait since before an isolate.
    open_runs: Vec<usize>,
    /// The bracket pairs [`pairs`] found last, how many of them it is behind, and up to
    /// where those are all.
    pairs: Vec<Pair>,
    passed: usize,
    known: usize,
    /// The closing brackets whose opening ones N0 gave a direction, and that.
    closing: Vec<(usize, BidiClass)>,
}

impl Sequence {
    /// One at `level` behind a character of the direction `start` (sos).
    fn new(level: u8, start: BidiClass) -> Sequence {
        Sequence {
            level,
            strong: start,
            last: start,
            before: start,
            waiting: None,
            tail: None,
            open_runs: Vec::new(),
            pairs: Vec::new(),
            passed: 0,
            known: 0,
            closing: Vec::new(),
        }
    }

    /// The level of a character of `direction` (I1, I2). O(1).
    fn level_of(&self, side: BidiClass) -> u8 {
        self.level + u8::from(direction(self.level) != side)
    }

    /// Takes in the character at `at`, of `class`, by W1–W7 and N1–I2. O(1), but for
    /// the runs left open, each closed once.
    #[inline]
    fn take(&mut self, class: BidiClass, at: usize, runs: &mut Runs) {
        let class = match class {
            NSM => self.last,
            EN if self.strong == AL => AN,
            class => class,
        };
        let previous = std::mem::replace(&mut self.last, class);
        match class {
            BN => {}
            L | R | AL => {
                self.strong = class;
                self.direct(if class == L { L } else { R }, at, runs);
            }
            EN | AN => {
                let tail = self.tail.filter(|&(_, number)| number == class);
                let from = tail.map_or(at, |(from, _)| from);
                if class == EN && self.strong == L {
                    self.direct(L, from, runs);
                } else {
                    self.settle(R, from, runs);
                    runs.mark(from, (self.level + 2) & !1);
                }
            }
            ET if matches!(previous, EN | ET) => {}
            ET => self.wait(at, Some((at, EN))),
            ES | CS if previous == EN => self.wait(at, Some((at, EN))),
            CS if previous == AN => self.wait(at, Some((at, AN))),
            _ => {
                self.last = ON;
                self.wait(at, None);
            }
        }
    }

    /// The character at `at` waits for what follows, as a `tail` or as a neutral. O(1).
    fn wait(&mut self, at: usize, tail: Option<(usize, BidiClass)>) {
        self.waiting.get_or_insert(at);
        self.tail = tail;
    }

    /// From `at` on there are characters of the direction `side`. O(1), as above.
    #[inline]
    fn direct(&mut self, side: BidiClass, at: usize, runs: &mut Runs) {
        self.settle(side, at, runs);
        runs.mark(at, self.level_of(side));
    }

    /// The neutrals that wait before `at`, where `side` follows, take it if it is
    /// before them too, else the embedding direction (N1, N2). O(1), as above.
    #[inline]
    fn settle(&mut self, side: BidiClass, at: usize, runs: &mut Runs) {
        let level = match self.before == side {
            true => self.level_of(side),
            false => self.level,
        };
        if let Some(from) = self.waiting.take()
            && from < at
        {
            runs.mark(from, level);
        }
        while let Some(run) = self.open_runs.pop() {
            runs.ended[run].1 = level;
        }
        (self.before, self.tail) = (side, None);
    }

    /// It ends where `after` is the level of what follows (eos). O(1), as above.
    fn end(mut self, after: u8, runs: &mut Runs) {
        self.settle(direction(self.level.max(after)), usize::MAX, runs);
    }

    /// An isolate's content starts, behind which it goes on. O(1).
    fn suspend(&mut self, runs: &mut Runs) {
        if let Some(from) = self.waiting.take() {
            runs.start_run(from, OPEN);
            self.open_runs.push(runs.ended.len());
        }
    }

    /// Takes in the opening bracket at `at` (N0), where `explicit` holds. O(1), but for
    /// [`pairs`].
    fn open(&mut self, ahead: &mut Ahead, at: usize, explicit: &Explicit, runs: &mut Runs) {
        if at >= self.known {
            (self.passed, self.known) =
                (0, pairs(ahead, at, explicit, self.strong, &mut self.pairs));
        }
        let pair = self.pairs.get(self.passed);
        let closed = pair.and_then(|pair| Some((pair.close?, pair.embeds)));
        self.passed += 1;
        let Some((close, embeds)) = closed else {
            return self.take(ON, at, runs);
        };
        let side = match embeds {
            true => direction(self.level),
            false => self.before,
        };
        self.closing.push((close, side));
        self.last = BN;
        self.direct(side, at, runs);
    }

    /// Takes in the closing bracket at `at` (N0). O(1), as above.
    fn close(&mut self, at: usize, runs: &mut Runs) {
        match self.closing.pop_if(|(close, _)| *close == at) {
            Some((_, side)) => {
                self.last = BN;
                self.direct(side, at, runs);
            }
            None => self.take(ON, at, runs),
        }
    }
}

/// An opening bracket and the one that closes it, if a strong type lies between
/// them, one of the embedding direction if it `embeds`.
struct Pair {
    open: usize,
    close: Option<usize>,
    embeds: bool,
}

/// The canonical equivalent of a bracket (BD16): U+2329 and U+232A are the only ones that
/// have another. O(1).
fn canonical(bracket: char) -> char {
    match bracket {
        '\u{2329}' => '\u{3008}',
        '\u{232A}' => '\u{3009}',
        other => other,
    }
}

/// Finds the bracket `pairs` (BD16) from the opening bracket at `at`, where `explicit`
/// holds and `strong` is the last L, R, or AL, to the one that closes it, else to the end
/// of its isolating run sequence, by their opening brackets; gives up to where those are
/// all. O(bytes up to there) without those in isolates, which cost [`Ahead::isolate`], a
/// closing bracket searching the at most 63 open ones.
fn pairs(
    ahead: &mut Ahead,
    mut at: usize,
    explicit: &Explicit,
    mut strong: BidiClass,
    pairs: &mut Vec<Pair>,
) -> usize {
    let mut explicit = Cow::Borrowed(explicit);
    let level = explicit.inner.level;
    pairs.clear();
    // The brackets still open, each with its place in `pairs`.
    let mut stack = std::mem::take(&mut ahead.stack);
    stack.clear();
    let mut known = usize::MAX;
    // Where the last strong type is, and the last of the embedding direction.
    let (mut last_strong, mut last_embedding) = (0, 0);
    while let Some((place, next)) = Place::read(ahead.text.as_bytes(), at) {
        let start = std::mem::replace(&mut at, next);
        let class = place.class().bidi();
        if class == B {
            // X8: it ends every sequence.
            break;
        }
        let outside = explicit.around.len();
        let taken = match explicit.own(class) {
            Some(own) => Some(own),
            None => explicit.to_mut().take_format(class, ahead, next),
        };
        let Some((own, class)) = taken else {
            continue;
        };
        if own != level {
            break;
        }
        if explicit.around.len() > outside {
            // Behind an isolate that starts here the sequence goes on.
            at = ahead.isolate(next).1;
        }
        let side = match class {
            L | R | AL => {
                strong = class;
                if class == L { L } else { R }
            }
            EN if strong == L => L,
            EN | AN => R,
            ON => {
                let bracket = || ahead.text[start..].chars().next().unwrap_or_default();
                match place.class().bracket() {
                    BracketType::Open if stack.len() == BRACKET_STACK => break,
                    BracketType::Open => {
                        stack.push((canonical(bracket()), pairs.len()));
                        pairs.push(Pair {
                            open: start,
                            close: None,
                            embeds: false,
                        });
                    }
                    BracketType::Close => {
                        let opening = props::mirror(bracket()).map(canonical);
                        let depth = stack.iter().rposition(|&(open, _)| Some(open) == opening);
                        if let Some(depth) = depth {
                            let pair = &mut pairs[stack[depth].1];
                            pair.close = (last_strong > pair.open).then_some(start);
                            pair.embeds = last_embedding > pair.open;
                            stack.truncate(depth);
                            if depth == 0 {
                                known = next;
                                break;
                            }
                        }
                    }
                    BracketType::None => {}
                }
                continue;
            }
            _ => continue,
        };
        last_strong = start;
        if side == direction(level) {
            last_embedding = start;
        }
    }
    ahead.stack = stack;
    known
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

#[cfg(test)]
mod tests;
