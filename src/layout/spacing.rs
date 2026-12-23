//! Letter spacing (`docs/design.md`, Paragraph layout, step 2), as CSS Text 4
//! has it (8.2): half of a style's spacing goes on each side of a cluster, so
//! two clusters stand apart by the mean of theirs, tabs too. The letters of a
//! cursive script keep together, and a character that shaping hides counts as
//! absent. The outer halves at a line's ends are dropped where the line is
//! measured ([`super::breaking`]) and placed ([`super::line`]).

use std::ops::Range;

use crate::shape::is_default_ignorable;
use crate::unicode::props::{self, GeneralCategory, JoiningType, Script};

use super::Style;
use super::shaped::{BOX, length, on_grid};

/// Half the letter spacing of `style` in pixels, on the grid ([`on_grid`]).
/// O(1).
pub(super) fn half(style: &Style) -> f32 {
    on_grid(length(style.letter_spacing) / 2.0)
}

/// The space that letter spacing gives a cluster, in pixels on the grid.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Space {
    /// Before and after it, in logical order.
    pub lead: f32,
    pub tail: f32,
    /// Before its last glyph.
    pub inside: f32,
}

impl Space {
    /// What `half` a style's spacing gives the cluster `range` of `text`,
    /// which holds a character that shaping does not hide and is drawn by
    /// `glyphs` glyphs. Where it ends in a Thai or Lao sara am, whose last
    /// glyph is a letter of its own, that one stands apart too (CSS Text 4,
    /// 1.3.1). O(range), and for a cursive letter O(h) for the h characters
    /// beside it that show no letter.
    pub fn about(text: &str, range: Range<usize>, half: f32, glyphs: usize) -> Space {
        let cluster = &text[range.clone()];
        let (before, after) = (&text[..range.start], &text[range.end..]);
        let sara_am = cluster.ends_with(['\u{e33}', '\u{eb3}']) && glyphs > 1;
        let side = |joined: bool| if joined { 0.0 } else { half };
        Space {
            lead: side(joined(cluster.chars(), before.chars().rev())),
            tail: side(joined(cluster.chars().rev(), after.chars())),
            inside: if sara_am { 2.0 * half } else { 0.0 },
        }
    }

    /// All of it. O(1).
    pub fn sum(&self) -> f64 {
        f64::from(self.lead) + f64::from(self.tail) + f64::from(self.inside)
    }
}

/// Whether no space goes between a cluster and what stands beside it, whose
/// characters are `own` and `beside`, from their boundary on: whether the first
/// of each that is neither hidden nor a mark is a letter that joins, or stands
/// for a box, as a run of boxes counts as one character (CSS Text 4, 8.2). O(1)
/// for each up to those, and of `beside` only where that of `own` may join.
fn joined(mut own: impl Iterator<Item = char>, mut beside: impl Iterator<Item = char>) -> bool {
    let shows = |&c: &char| {
        props::get(c).joining_type != JoiningType::T && !is_default_ignorable(u32::from(c))
    };
    match own.find(shows) {
        Some(BOX) => beside.find(shows) == Some(BOX),
        Some(c) => joins(c) && beside.find(shows).is_some_and(joins),
        None => false,
    }
}

/// Whether `c` is a letter or number of a cursive script, or joins as one.
/// O(1).
fn joins(c: char) -> bool {
    use GeneralCategory::{Ll, Lm, Lo, Lt, Lu, Nd, Nl, No};
    let properties = props::get(c);
    let category = properties.general_category;
    properties.joining_type != JoiningType::U
        || is_cursive(properties.script)
            && matches!(category, Ll | Lm | Lo | Lt | Lu | Nd | Nl | No)
}

/// Whether the letters of `script` join, so that no space goes between them:
/// the scripts CSS Text 4 lists (Appendix D), which it asks to keep up with
/// Unicode, and the others whose letters have joining types. O(1).
pub(super) fn is_cursive(script: Script) -> bool {
    matches!(
        script,
        Script::Adlam
            | Script::Arabic
            | Script::Chorasmian
            | Script::HanifiRohingya
            | Script::Mandaic
            | Script::Manichaean
            | Script::Mongolian
            | Script::Nko
            | Script::OldUyghur
            | Script::PhagsPa
            | Script::PsalterPahlavi
            | Script::Sogdian
            | Script::Syriac
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_scripts_whose_letters_join_are_cursive() {
        for c in '\0'..=char::MAX {
            let properties = props::get(c);
            if matches!(
                properties.joining_type,
                JoiningType::D | JoiningType::L | JoiningType::R
            ) {
                assert!(is_cursive(properties.script), "{c:?}");
            }
        }
    }
}
