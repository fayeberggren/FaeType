//! Sentence boundaries (UAX #29, section 5.1.1).
//!
//! Rule SB5 attaches Extend and Format characters to the character before
//! them, except after the start of text and after paragraph separators,
//! so the rules run over units: a character with the ignorables that follow
//! it.

use crate::unicode::props::{self, SentenceBreak};

/// The boundaries of `text`'s sentences. O(1); iterating is O(n) for n
/// bytes, since each SB8 lookahead stops at the next terminator, where the
/// next lookahead can begin at the earliest.
pub fn sentences(text: &str) -> Sentences<'_> {
    Sentences {
        text,
        position: 0,
        before_previous: SentenceBreak::Other,
        previous: None,
        context: Context::None,
        started: false,
    }
}

/// A character and the Extend and Format characters SB5 attaches to it.
#[derive(Clone, Copy)]
struct Unit {
    start: usize,
    end: usize,
    class: SentenceBreak,
}

/// ParaSep: Sep, CR, or LF.
fn separator(class: SentenceBreak) -> bool {
    matches!(
        class,
        SentenceBreak::Sep | SentenceBreak::CR | SentenceBreak::LF
    )
}

/// SATerm: STerm or ATerm.
fn terminator(class: SentenceBreak) -> bool {
    matches!(class, SentenceBreak::STerm | SentenceBreak::ATerm)
}

/// The unit that starts at `start`, if any. O(unit length).
fn unit(text: &str, start: usize) -> Option<Unit> {
    let mut chars = text[start..].char_indices();
    let (_, first) = chars.next()?;
    let class = props::get(first).sentence_break;
    let mut unit = Unit {
        start,
        end: start + first.len_utf8(),
        class,
    };
    if separator(class) {
        return Some(unit);
    }
    for (offset, c) in chars {
        if !matches!(
            props::get(c).sentence_break,
            SentenceBreak::Extend | SentenceBreak::Format
        ) {
            break;
        }
        unit.end = start + offset + c.len_utf8();
    }
    Some(unit)
}

/// The end of the text so far, as SB8–SB11 see it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Context {
    None,
    /// `SATerm Close*`, the terminator an ATerm or not.
    Close {
        aterm: bool,
    },
    /// `SATerm Close* Sp+`.
    Space {
        aterm: bool,
    },
}

impl Context {
    /// The context after a unit of class `class`. O(1).
    fn push(self, class: SentenceBreak) -> Context {
        match (self, class) {
            (_, SentenceBreak::ATerm) => Context::Close { aterm: true },
            (_, SentenceBreak::STerm) => Context::Close { aterm: false },
            (Context::Close { aterm }, SentenceBreak::Close) => Context::Close { aterm },
            (Context::Close { aterm } | Context::Space { aterm }, SentenceBreak::Sp) => {
                Context::Space { aterm }
            }
            _ => Context::None,
        }
    }
}

/// An iterator over sentence boundaries.
pub struct Sentences<'a> {
    text: &'a str,
    /// Where the next unit starts.
    position: usize,
    before_previous: SentenceBreak,
    previous: Option<Unit>,
    /// The context ending at `previous`.
    context: Context,
    started: bool,
}

impl Sentences<'_> {
    /// SB8's lookahead: whether a Lower follows at `start` after units of
    /// any class but OLetter, Upper, Lower, ParaSep, and SATerm. O(units
    /// scanned).
    fn lower_follows(&self, start: usize) -> bool {
        let mut position = start;
        while let Some(unit) = unit(self.text, position) {
            match unit.class {
                SentenceBreak::Lower => return true,
                SentenceBreak::OLetter | SentenceBreak::Upper => return false,
                class if separator(class) || terminator(class) => return false,
                _ => position = unit.end,
            }
        }
        false
    }

    /// Whether there is a boundary before `current`. O(1), or the SB8
    /// lookahead's cost.
    fn is_boundary(&self, previous: Unit, current: Unit) -> bool {
        use SentenceBreak::*;
        let (p, c) = (previous.class, current.class);
        if p == CR && c == LF {
            return false; // SB3
        }
        if separator(p) {
            return true; // SB4
        }
        if p == ATerm && c == Numeric {
            return false; // SB6
        }
        if matches!(self.before_previous, Upper | Lower) && p == ATerm && c == Upper {
            return false; // SB7
        }
        let (aterm, close) = match self.context {
            Context::None => return false, // SB998
            Context::Close { aterm } => (aterm, true),
            Context::Space { aterm } => (aterm, false),
        };
        // SB8a, SB9, and SB10 keep these together whatever SB8 finds, so
        // the lookahead runs only where it decides.
        let kept =
            c == SContinue || terminator(c) || c == Sp || separator(c) || (close && c == Close);
        if kept {
            return false; // SB8a, SB9, SB10
        }
        if aterm && self.lower_follows(current.start) {
            return false; // SB8
        }
        true // SB11
    }
}

impl Iterator for Sentences<'_> {
    type Item = usize;

    /// O(length of the units passed, and of any SB8 lookahead).
    fn next(&mut self) -> Option<usize> {
        if !self.started {
            self.started = true;
            if self.text.is_empty() {
                return None;
            }
            let first = unit(self.text, 0).expect("a first unit");
            self.position = first.end;
            self.context = Context::None.push(first.class);
            self.previous = Some(first);
            return Some(0);
        }
        loop {
            let previous = self.previous?;
            let Some(current) = unit(self.text, self.position) else {
                self.previous = None;
                return Some(previous.end);
            };
            let boundary = self.is_boundary(previous, current);
            self.before_previous = previous.class;
            self.context = self.context.push(current.class);
            self.previous = Some(current);
            self.position = current.end;
            if boundary {
                return Some(current.start);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(text: &str) -> Vec<&str> {
        let bounds: Vec<usize> = sentences(text).collect();
        bounds
            .windows(2)
            .map(|pair| &text[pair[0]..pair[1]])
            .collect()
    }

    #[test]
    fn terminators_end_sentences_with_closers_and_spaces() {
        assert_eq!(split("Hi. Bye."), vec!["Hi. ", "Bye."]); // SB11
        assert_eq!(split("Go!\" He left."), vec!["Go!\" ", "He left."]); // SB9, SB10
        assert_eq!(split("Stop.\nNext"), vec!["Stop.\n", "Next"]); // SB10, SB4
        assert_eq!(split("a\r\nb"), vec!["a\r\n", "b"]); // SB3, SB4
        assert_eq!(split(""), Vec::<&str>::new());
    }

    #[test]
    fn full_stops_inside_sentences() {
        assert_eq!(split("3.4 apples"), vec!["3.4 apples"]); // SB6
        assert_eq!(split("U.S.A. is"), vec!["U.S.A. is"]); // SB7, SB8
        assert_eq!(split("etc.) (and more"), vec!["etc.) (and more"]); // SB8
        assert_eq!(split("etc. And"), vec!["etc. ", "And"]); // SB11
        assert_eq!(split("Hi., there"), vec!["Hi., there"]); // SB8a
        assert_eq!(split("Wow!? Ok"), vec!["Wow!? ", "Ok"]); // SB8a then SB11
    }

    #[test]
    fn ignorables_attach_to_the_unit_before() {
        assert_eq!(split("Hi.\u{301} Bye"), vec!["Hi.\u{301} ", "Bye"]); // SB5
        assert_eq!(split("\n\u{301}a"), vec!["\n", "\u{301}a"]);
    }
}
