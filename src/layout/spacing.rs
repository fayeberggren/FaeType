//! Letter spacing (`docs/design.md`, Paragraph layout), as CSS Text 4
//! has it (8.2): half of a style's spacing goes on each side of a cluster, so
//! two clusters stand apart by the mean of theirs, tabs too. The letters of a
//! cursive script keep together, and a character that shaping hides counts as
//! absent. The outer halves at a line's ends are dropped where the line is
//! measured and placed.

use crate::unicode::props::{self, JoiningType, Script};

use super::Style;
use super::shaped::{is_alphanumeric, length, on_grid};

/// Half the letter spacing of `style` in pixels, on the grid ([`on_grid`]).
/// O(1).
pub(super) fn half(style: &Style) -> f32 {
    on_grid(length(style.letter_spacing) / 2.0)
}

/// Whether `c` is a letter or number of a cursive script, or joins as one.
/// O(1).
pub(super) fn joins(c: char) -> bool {
    let properties = props::get(c);
    properties.joining_type != JoiningType::U || is_cursive(properties.script) && is_alphanumeric(c)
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
