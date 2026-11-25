//! Extended grapheme cluster boundaries (UAX #29, section 3.1.1, the
//! extended rules GB9a, GB9b, and GB9c included).

use crate::unicode::props::{self, GraphemeBreak, IndicConjunctBreak, Properties};

/// The boundaries of `text`'s extended grapheme clusters. O(1); iterating
/// is O(n) for n bytes.
pub fn graphemes(text: &str) -> Graphemes<'_> {
    Graphemes {
        text,
        position: 0,
        started: false,
    }
}

/// An iterator over grapheme cluster boundaries.
pub struct Graphemes<'a> {
    text: &'a str,
    position: usize,
    started: bool,
}

impl Iterator for Graphemes<'_> {
    type Item = usize;

    /// O(length of the next cluster).
    fn next(&mut self) -> Option<usize> {
        if !self.started {
            self.started = true;
            return (!self.text.is_empty()).then_some(0);
        }
        if self.position >= self.text.len() {
            return None;
        }
        self.position = next_grapheme_boundary(self.text, self.position);
        Some(self.position)
    }
}

/// What the rules need to know of the characters since the cluster began.
#[derive(Default)]
struct State {
    /// Regional indicators that end the text so far, for GB12 and GB13.
    regional_indicators: usize,
    /// An Extended_Pictographic followed by Extend characters, for GB11.
    pictographic: bool,
    /// The above followed by ZWJ, for GB11.
    pictographic_zwj: bool,
    /// An InCB=Linker followed by InCB=Extend characters, for GB9c.
    linker: bool,
}

impl State {
    /// Takes in the character just passed. O(1).
    fn push(&mut self, c: &Properties) {
        self.regional_indicators = match c.grapheme_break {
            GraphemeBreak::RegionalIndicator => self.regional_indicators + 1,
            _ => 0,
        };
        let pictographic = self.pictographic;
        self.pictographic =
            c.extended_pictographic || (pictographic && c.grapheme_break == GraphemeBreak::Extend);
        self.pictographic_zwj = pictographic && c.grapheme_break == GraphemeBreak::ZWJ;
        self.linker = match c.indic_conjunct_break {
            IndicConjunctBreak::Linker => true,
            IndicConjunctBreak::Extend => self.linker,
            _ => false,
        };
    }
}

/// Whether there is a boundary between a character of class `before` and
/// `after`, given the state up to `before`. O(1).
fn is_boundary(before: GraphemeBreak, after: &Properties, state: &State) -> bool {
    use GraphemeBreak::*;
    match (before, after.grapheme_break) {
        (CR, LF) => false,                                               // GB3
        (Control | CR | LF, _) | (_, Control | CR | LF) => true,         // GB4, GB5
        (L, L | V | LV | LVT) | (LV | V, V | T) | (LVT | T, T) => false, // GB6–GB8
        (_, Extend | ZWJ | SpacingMark) | (Prepend, _) => false,         // GB9, GB9a, GB9b
        _ if state.linker && after.indic_conjunct_break == IndicConjunctBreak::Consonant => {
            false // GB9c
        }
        _ if state.pictographic_zwj && after.extended_pictographic => false, // GB11
        (RegionalIndicator, RegionalIndicator) => state.regional_indicators % 2 == 0, // GB12, GB13
        _ => true,                                                           // GB999
    }
}

/// The end of the extended grapheme cluster that starts at `start`, which
/// must be a boundary below the text's length. O(cluster length).
pub fn next_grapheme_boundary(text: &str, start: usize) -> usize {
    let mut chars = text[start..].char_indices();
    let Some((_, first)) = chars.next() else {
        return text.len();
    };
    let mut before = props::get(first);
    let mut state = State::default();
    state.push(before);
    for (offset, c) in chars {
        let after = props::get(c);
        if is_boundary(before.grapheme_break, after, &state) {
            return start + offset;
        }
        state.push(after);
        before = after;
    }
    text.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(text: &str) -> Vec<&str> {
        let bounds: Vec<usize> = graphemes(text).collect();
        bounds
            .windows(2)
            .map(|pair| &text[pair[0]..pair[1]])
            .collect()
    }

    #[test]
    fn empty_text_has_no_boundaries() {
        assert_eq!(graphemes("").count(), 0);
        assert_eq!(graphemes("a").collect::<Vec<_>>(), vec![0, 1]);
    }

    #[test]
    fn controls_and_crlf() {
        assert_eq!(split("a\r\nb"), vec!["a", "\r\n", "b"]); // GB3–GB5
        assert_eq!(split("\n\u{301}"), vec!["\n", "\u{301}"]); // GB4 before GB9
    }

    #[test]
    fn hangul_syllables() {
        assert_eq!(
            split("\u{1100}\u{1161}\u{11A8}\u{1100}"),
            vec!["\u{1100}\u{1161}\u{11A8}", "\u{1100}"]
        );
        assert_eq!(
            split("\u{AC00}\u{11A8}\u{AC01}"),
            vec!["\u{AC00}\u{11A8}", "\u{AC01}"]
        );
    }

    #[test]
    fn extending_marks_prepend_and_spacing_marks() {
        assert_eq!(split("e\u{301}\u{200D}x"), vec!["e\u{301}\u{200D}", "x"]); // GB9
        assert_eq!(split("\u{915}\u{93F}"), vec!["\u{915}\u{93F}"]); // GB9a
        assert_eq!(split("\u{600}1"), vec!["\u{600}1"]); // GB9b
    }

    #[test]
    fn conjuncts_join_through_a_linker() {
        // GB9c: क + ् + ष, and the same with a nukta between.
        assert_eq!(
            split("\u{915}\u{94D}\u{937}"),
            vec!["\u{915}\u{94D}\u{937}"]
        );
        assert_eq!(
            split("\u{915}\u{94D}\u{93C}\u{937}"),
            vec!["\u{915}\u{94D}\u{93C}\u{937}"]
        );
        // Without the linker the consonants are separate clusters.
        assert_eq!(split("\u{915}\u{937}"), vec!["\u{915}", "\u{937}"]);
    }

    #[test]
    fn emoji_zwj_sequences_and_flags() {
        let family = "\u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467}";
        assert_eq!(split(family), vec![family]); // GB11
        assert_eq!(split("a\u{200D}\u{1F469}"), vec!["a\u{200D}", "\u{1F469}"]);
        let flags = "\u{1F1FA}\u{1F1F8}\u{1F1EB}\u{1F1F7}\u{1F1E9}";
        assert_eq!(
            split(flags),
            vec!["\u{1F1FA}\u{1F1F8}", "\u{1F1EB}\u{1F1F7}", "\u{1F1E9}"]
        );
    }

    #[test]
    fn next_boundary_starts_anywhere_on_a_boundary() {
        let text = "ab\u{1F1FA}\u{1F1F8}";
        assert_eq!(next_grapheme_boundary(text, 1), 2);
        assert_eq!(next_grapheme_boundary(text, 2), text.len());
    }
}
