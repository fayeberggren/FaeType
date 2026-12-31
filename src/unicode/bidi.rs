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

use std::ops::Range;

use super::props::{self, BidiClass, BracketType, Class, Place};
use super::scan::Places;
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
    let places = Places::new(text, &props::RAISING);
    let mut places = places.filter_map(|at| Place::read(text.as_bytes(), at));
    places.any(|(place, _)| {
        let class = place.class().bidi();
        matches!(class, R | AL | AN | LRE | RLE | LRO | RLO | LRI | RLI | FSI)
    })
}

/// The direction of a level: L when even, R when odd. O(1).
fn direction(level: u8) -> BidiClass {
    if level.is_multiple_of(2) { L } else { R }
}

/// The level of the first strong character of `text` outside isolates, by P2 and P3:
/// 1 for R or AL, else 0. O(bytes up to it).
pub(crate) fn first_strong_level(text: &str) -> u8 {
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
                isolates: Vec::new(),
                open: Vec::new(),
                explicit_scratch: Explicit::new(level),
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
    /// levels, in visual order from left to right (L1, L2). O(line length), and
    /// [`reorder`] of the runs.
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
    /// at the PDI that matches it (BD9), else with the paragraph; sorted strictly by
    /// where its content starts.
    isolates: Vec<(usize, Option<BidiClass>, usize)>,
    /// Reusable index stack for [`Ahead::isolate`].
    open: Vec<usize>,
    /// Reusable explicit-status scratch for [`pairs`].
    explicit_scratch: Explicit,
    /// What [`pairs`] uses.
    stack: Vec<(char, usize)>,
}

impl Ahead<'_> {
    /// The isolate whose content starts at `start`. O(log k) on cache hit for
    /// k cached isolates; O(bytes in it) for the outermost uncached one, which
    /// populates all nested isolates in strictly ascending byte order.
    fn isolate(&mut self, start: usize) -> (Option<BidiClass>, usize) {
        if let Ok(idx) = self.isolates.binary_search_by_key(&start, |entry| entry.0) {
            let (_, strong, end) = self.isolates[idx];
            return (strong, end);
        }
        debug_assert!(self.isolates.last().is_none_or(|entry| start > entry.0));
        let first_slot = self.isolates.len();
        self.isolates.push((start, None, 0));
        let mut open = std::mem::take(&mut self.open);
        open.clear();
        open.push(first_slot);
        let mut at = start;
        while let Some(&slot) = open.last()
            && let Some((place, next)) = Place::read(self.text.as_bytes(), at)
        {
            match place.class().bidi() {
                class @ (L | R | AL) => {
                    if self.isolates[slot].1.is_none() {
                        self.isolates[slot].1 = Some(class);
                    }
                }
                LRI | RLI | FSI => {
                    let child = self.isolates.len();
                    self.isolates.push((next, None, 0));
                    open.push(child);
                }
                PDI => {
                    self.isolates[slot].2 = at;
                    open.pop();
                }
                B => break,
                _ => {}
            }
            at = next;
        }
        for slot in open.drain(..) {
            self.isolates[slot].2 = at;
        }
        self.open = open;
        let (_, strong, end) = self.isolates[first_slot];
        (strong, end)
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

    /// Overwrites `self` with `other` while reusing `self.around`'s allocation.
    /// O(other.around.len()).
    fn copy_from(&mut self, other: &Explicit) {
        self.inner = other.inner;
        self.around.clear();
        self.around.extend_from_slice(&other.around);
        self.isolates = other.isolates;
        self.deep_isolates = other.deep_isolates;
        self.deep_embeddings = other.deep_embeddings;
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
        match class {
            L | R | AL | EN | ES | ET | AN | CS | NSM | S | WS | ON => Some(self.own(class)),
            _ => self.take_format(class, ahead, next),
        }
    }

    /// The level and class of a character of `class` that lies in the innermost one.
    /// O(1).
    #[inline(always)]
    fn own(&self, class: BidiClass) -> (u8, BidiClass) {
        let status = &self.inner;
        (status.level, status.override_class.unwrap_or(class))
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
        let own = self.own(class);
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

/// The canonical equivalent of an opening bracket (BD16): U+2329 is the only one that has
/// another. O(1).
fn canonical(opening: char) -> char {
    match opening {
        '\u{2329}' => '\u{3008}',
        other => other,
    }
}

/// Finds the bracket `pairs` (BD16) from the opening bracket at `at`, where `base_explicit`
/// holds and `strong` is the last L, R, or AL, to the one that closes it, else to the end
/// of its isolating run sequence, by their opening brackets; gives up to where those are
/// all. O(bytes up to there) without those in isolates, which cost [`Ahead::isolate`], a
/// closing bracket searching the at most 63 open ones.
fn pairs(
    ahead: &mut Ahead,
    mut at: usize,
    base_explicit: &Explicit,
    mut strong: BidiClass,
    pairs: &mut Vec<Pair>,
) -> usize {
    let mut explicit = std::mem::replace(&mut ahead.explicit_scratch, Explicit::new(0));
    explicit.copy_from(base_explicit);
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
        let Some((own, class)) = explicit.take(class, ahead, next) else {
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
    ahead.explicit_scratch = explicit;
    known
}

/// Items at or below this count use stack scratch buffers in the `O(n)` L2
/// reorderer so hostile nested lines allocate zero heap memory.
const REORDER_STACK_ITEMS: usize = 1024;

/// Reorders `items`, in logical order with the levels `level` gives, into visual order
/// from left to right (L2). Uses in-place per-level reversal when `highest <= 4`
/// (fastest for ordinary mixed lines) and a linear-time XOR-linked-list L2 pass
/// when `5 <= highest <= MAX_DEPTH`, avoiding `O(n × depth)` blowup on hostile
/// deeply nested lines while using zero heap allocation up to 1.024 items.
pub fn reorder<T>(items: &mut [T], level: impl Fn(&T) -> u8) {
    let highest = items.iter().map(&level).max().unwrap_or(0);
    if highest <= 4 || highest > MAX_DEPTH || items.len() >= u32::MAX as usize {
        for least in (1..=highest).rev() {
            let reverses = |item: &T| level(item) >= least;
            for run in items.chunk_by_mut(|one, two| reverses(one) == reverses(two)) {
                if reverses(&run[0]) {
                    run.reverse();
                }
            }
        }
        return;
    }
    let n = items.len();
    if n <= REORDER_STACK_ITEMS {
        let mut xor = [0u32; REORDER_STACK_ITEMS + 1];
        let mut perm = [0u32; REORDER_STACK_ITEMS];
        reorder_linear_into(items, level, &mut xor[..=n], &mut perm[..n]);
    } else {
        let mut xor = vec![0u32; n + 1];
        let mut perm = vec![0u32; n];
        reorder_linear_into(items, level, &mut xor, &mut perm);
    }
}

/// Collapses stack frames strictly above `target_lv`, reversing any frame whose
/// level drops by an odd count via an `O(1)` endpoint swap and joining equal
/// frames via `O(1)` XOR links. Amortized `O(1)` per pushed frame.
#[inline]
fn collapse(stack: &mut [(u32, u32, u8)], top: &mut usize, target_lv: u8, xor: &mut [u32]) {
    while *top > 0 && stack[*top - 1].2 > target_lv {
        let (mut h, mut t, lv) = stack[*top - 1];
        let merge_lv = if *top >= 2 {
            stack[*top - 2].2.max(target_lv)
        } else {
            target_lv
        };
        if (lv - merge_lv) & 1 != 0 {
            std::mem::swap(&mut h, &mut t);
        }
        if *top >= 2 && stack[*top - 2].2 == merge_lv {
            let (ph, pt, plv) = stack[*top - 2];
            xor[pt as usize] ^= h;
            xor[h as usize] ^= pt;
            stack[*top - 2] = (ph, t, plv);
            *top -= 1;
        } else {
            stack[*top - 1] = (h, t, merge_lv);
            break;
        }
    }
}

/// Linear-time L2 reorderer over pre-allocated `xor` (length `n + 1`, zeroed)
/// and `perm` (length `n`) scratch slices. O(n) for `n = items.len()`,
/// independent of nesting depth up to `MAX_DEPTH`.
fn reorder_linear_into<T>(
    items: &mut [T],
    level: impl Fn(&T) -> u8,
    xor: &mut [u32],
    perm: &mut [u32],
) {
    let n = items.len();
    let mut stack = [(0u32, 0u32, 0u8); MAX_DEPTH as usize + 1];
    let mut top = 0usize;
    for (i, item) in items.iter().enumerate() {
        let id = (i + 1) as u32;
        let lv = level(item);
        collapse(&mut stack, &mut top, lv, xor);
        if top > 0 && stack[top - 1].2 == lv {
            let (ph, pt, plv) = stack[top - 1];
            xor[pt as usize] ^= id;
            xor[id as usize] ^= pt;
            stack[top - 1] = (ph, id, plv);
        } else {
            stack[top] = (id, id, lv);
            top += 1;
        }
    }
    collapse(&mut stack, &mut top, 0, xor);
    debug_assert_eq!(top, 1);
    let mut prev = 0u32;
    let mut cur = stack[0].0;
    for slot in &mut perm[..n] {
        *slot = cur - 1;
        let next = xor[cur as usize] ^ prev;
        prev = cur;
        cur = next;
    }
    for i in 0..n {
        if perm[i] == i as u32 || perm[i] == u32::MAX {
            continue;
        }
        let mut cur = i;
        loop {
            let src = perm[cur];
            perm[cur] = u32::MAX;
            if src as usize == i || src == u32::MAX {
                break;
            }
            items.swap(cur, src as usize);
            cur = src as usize;
        }
    }
}

#[cfg(test)]
mod tests;
