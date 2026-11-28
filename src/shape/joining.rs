//! Cursive joining (`docs/design.md`, Shaping, step 3): the contextual
//! form each character of a joining script takes, from the Unicode
//! `Joining_Type` and `Joining_Group` properties (`ArabicShaping.txt`), as
//! the Unicode Standard (sections 9.2.1, Arabic cursive joining, and
//! 9.3.1, Syriac shaping) and Microsoft's Arabic and Syriac script
//! specifications define them, with the Syriac Alaph forms `fin2`,
//! `fin3`, and `med2`. A form is kept
//! in each glyph's `shaper` field; the Arabic shaper turns it into a
//! feature mask, as the Universal Shaping Engine's joining scripts do.

use crate::unicode::props::{self, JoiningGroup, JoiningType};

use super::buffer::Buffer;

/// The forms a glyph's `shaper` field holds: none, for characters that
/// do not join or are transparent, then one per form feature, in the
/// order of [`FEATURES`].
pub const NONE: u8 = 0;
pub const ISOL: u8 = 1;
pub const FINA: u8 = 2;
pub const FIN2: u8 = 3;
pub const FIN3: u8 = 4;
pub const MEDI: u8 = 5;
pub const MED2: u8 = 6;
pub const INIT: u8 = 7;

/// The feature of each form from [`ISOL`] on.
pub const FEATURES: [&[u8; 4]; 7] = [
    b"isol", b"fina", b"fin2", b"fin3", b"medi", b"med2", b"init",
];

/// How a character that is not transparent joins.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    /// `Joining_Type` U: joins neither neighbour.
    NonJoining,
    /// L: joins the character after it only.
    Left,
    /// R: joins the character before it only.
    Right,
    /// D and the join-causing C (tatweel, ZWJ): joins both.
    Dual,
    /// The Syriac Alaph (group ALAPH), right-joining with forms of its
    /// own.
    Alaph,
    /// Syriac Dalath and Rish (group DALATH RISH), right-joining, before
    /// which an Alaph takes `fin3`.
    DalathRish,
}

impl Class {
    /// Whether the character connects to the one after it, if that one
    /// connects back.
    fn joins_next(self) -> bool {
        matches!(self, Class::Left | Class::Dual)
    }

    /// Whether the character connects to the one before it, if that one
    /// connects forward.
    fn joins_previous(self) -> bool {
        matches!(
            self,
            Class::Right | Class::Dual | Class::Alaph | Class::DalathRish
        )
    }
}

/// The joining class of `codepoint`, `None` for a transparent one
/// (`Joining_Type` T: nonspacing and enclosing marks and format
/// characters unless listed otherwise). O(1).
pub fn class(codepoint: u32) -> Option<Class> {
    let Some(c) = char::from_u32(codepoint) else {
        return Some(Class::NonJoining);
    };
    let properties = props::get(c);
    match properties.joining_group {
        JoiningGroup::Alaph => return Some(Class::Alaph),
        JoiningGroup::DalathRish => return Some(Class::DalathRish),
        _ => {}
    }
    Some(match properties.joining_type {
        JoiningType::T => return None,
        JoiningType::U => Class::NonJoining,
        JoiningType::L => Class::Left,
        JoiningType::R => Class::Right,
        JoiningType::D | JoiningType::C => Class::Dual,
    })
}

/// The first character of `context` that is not transparent, as a
/// class: the joining neighbour beyond the run's edge. O(context).
pub fn context_class(context: impl Iterator<Item = char>) -> Option<Class> {
    context.filter_map(|c| class(c as u32)).next()
}

/// The form a character of `class` takes after a neighbour of
/// `previous` (`None` at the start of the text), as if it ended its word.
/// O(1).
fn form(previous: Option<Class>, class: Class) -> u8 {
    let connected = previous.is_some_and(Class::joins_next) && class.joins_previous();
    match class {
        Class::NonJoining => NONE,
        _ if connected => FINA,
        // An unconnected Alaph that ends a word after another character
        // takes `fin3` after Dalath and Rish and `fin2` after the others,
        // spaces and other non-joining characters too (Unicode's rules
        // S2 and S3); at the start of the text it is isolated.
        Class::Alaph => match previous {
            None => ISOL,
            Some(Class::DalathRish) => FIN3,
            Some(_) => FIN2,
        },
        _ => ISOL,
    }
}

/// The form of a character of `class` in `form` once a character of
/// `next` follows it. O(1).
fn revised(form: u8, class: Class, next: Class) -> u8 {
    if next == Class::NonJoining {
        return form;
    }
    if class.joins_next() && next.joins_previous() {
        return match form {
            ISOL => INIT,
            FINA => MEDI,
            other => other,
        };
    }
    // An Alaph that does not end its word: `med2` when it connects to
    // the letter before it, else isolated.
    match (class, form) {
        (Class::Alaph, FINA) => MED2,
        (Class::Alaph, FIN2 | FIN3) => ISOL,
        _ => form,
    }
}

/// Sets each glyph's form in `buffer`'s `shaper` field, in logical
/// order, with `before` and `after` the joining neighbours beyond the
/// run (from [`context_class`]); a glyph whose form its successor
/// changes is unsafe to break from there. O(n).
pub fn assign(buffer: &mut Buffer, before: Option<Class>, after: Option<Class>) {
    // The last glyph that is not transparent, and the class before the
    // glyph at hand.
    let mut last: Option<(usize, Class)> = None;
    let mut previous = before;
    for i in 0..buffer.len() {
        let Some(class) = class(buffer.info[i].codepoint) else {
            buffer.info[i].shaper = NONE;
            continue;
        };
        buffer.info[i].shaper = form(previous, class);
        if let Some((at, last_class)) = last {
            revise(buffer, at, last_class, class, i + 1);
        }
        last = Some((i, class));
        previous = Some(class);
    }
    if let (Some((at, last_class)), Some(after)) = (last, after) {
        let len = buffer.len();
        revise(buffer, at, last_class, after, len);
    }
}

/// Revises the form of glyph `at` of `class` for a following `next`,
/// marking `at..end` unsafe to break when it changes. O(end − at).
fn revise(buffer: &mut Buffer, at: usize, class: Class, next: Class, end: usize) {
    let old = buffer.info[at].shaper;
    let new = revised(old, class, next);
    if new != old {
        buffer.info[at].shaper = new;
        buffer.unsafe_to_break(at, end);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::buffer::{Direction, GlyphInfo};

    fn assigned(text: &[u32], before: Option<Class>, after: Option<Class>) -> Buffer {
        let mut buffer = Buffer::new(text.len(), Direction::RightToLeft);
        buffer.info = text
            .iter()
            .enumerate()
            .map(|(i, &c)| GlyphInfo::new(c, i as u32))
            .collect();
        assign(&mut buffer, before, after);
        buffer
    }

    fn forms(text: &[u32], before: Option<Class>, after: Option<Class>) -> Vec<u8> {
        let buffer = assigned(text, before, after);
        buffer.info.iter().map(|info| info.shaper).collect()
    }

    #[test]
    fn a_revised_form_is_unsafe_to_break_after() {
        use crate::shape::buffer::UNSAFE_TO_BREAK;
        let unsafe_glyphs = |text: &[u32], after: Option<Class>| -> Vec<bool> {
            let buffer = assigned(text, None, after);
            buffer
                .info
                .iter()
                .map(|info| info.mask & UNSAFE_TO_BREAK != 0)
                .collect()
        };
        // The second beh turns the first initial, so a break before the
        // second is unsafe; a beh after alef revises nothing.
        assert_eq!(unsafe_glyphs(&[0x628, 0x628], None), [false, true]);
        assert_eq!(unsafe_glyphs(&[0x627, 0x628], None), [false, false]);
        // A joining neighbour after the run revises the run's last glyph,
        // which no break inside the run separates from it.
        assert_eq!(
            unsafe_glyphs(&[0x627, 0x628], Some(Class::Dual)),
            [false, false]
        );
        assert_eq!(unsafe_glyphs(&[0x628], Some(Class::Dual)), [false]);
        assert_eq!(
            unsafe_glyphs(&[0x628, 0x628], Some(Class::Dual)),
            [false, true]
        );
    }

    #[test]
    fn arabic_letters_join_by_their_types() {
        // beh beh beh: init medi fina; alef (R) ends a joined pair.
        assert_eq!(
            forms(&[0x628, 0x628, 0x628], None, None),
            [INIT, MEDI, FINA]
        );
        assert_eq!(
            forms(&[0x628, 0x627, 0x628], None, None),
            [INIT, FINA, ISOL]
        );
        // A fatha is transparent; ZWNJ breaks the join, ZWJ and tatweel
        // cause it.
        assert_eq!(
            forms(&[0x628, 0x64E, 0x628], None, None),
            [INIT, NONE, FINA]
        );
        assert_eq!(
            forms(&[0x628, 0x200C, 0x628], None, None),
            [ISOL, NONE, ISOL]
        );
        assert_eq!(forms(&[0x628, 0x200D], None, None), [INIT, FINA]);
        assert_eq!(forms(&[0x640, 0x628], None, None), [INIT, FINA]);
        // Context beyond the run joins too.
        assert_eq!(
            forms(&[0x628], Some(Class::Dual), Some(Class::Dual)),
            [MEDI]
        );
        assert_eq!(
            forms(&[0x628], context_class("\u{64E}\u{628}".chars()), None),
            [FINA]
        );
    }

    #[test]
    fn syriac_alaph_takes_its_own_forms() {
        let (alaph, beth, dalath, waw) = (0x710, 0x712, 0x715, 0x718);
        let space = 0x20;
        assert_eq!(forms(&[alaph], None, None), [ISOL]);
        assert_eq!(forms(&[space, alaph], None, None), [NONE, FIN2]);
        assert_eq!(forms(&[space, alaph, beth], None, None), [NONE, ISOL, ISOL]);
        assert_eq!(forms(&[beth, alaph], None, None), [INIT, FINA]);
        assert_eq!(forms(&[beth, alaph, beth], None, None), [INIT, MED2, ISOL]);
        assert_eq!(forms(&[waw, alaph], None, None), [ISOL, FIN2]);
        assert_eq!(forms(&[dalath, alaph], None, None), [ISOL, FIN3]);
        assert_eq!(
            forms(&[dalath, alaph, beth], None, None),
            [ISOL, ISOL, ISOL]
        );
        assert_eq!(forms(&[alaph, alaph], None, None), [ISOL, FIN2]);
    }
}
