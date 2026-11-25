//! Line break opportunities (UAX #14, section 6) under CSS Text 3's
//! `line-break: normal`, which differs from UAX #14's default rules in
//! three places: class CJ resolves to NS, as UAX #14's default does; no
//! line breaks before a suffix (PO) or after a prefix (PR) of
//! East_Asian_Width A, F, or W, which only `loose` allows; and in Chinese or
//! Japanese text U+301C WAVE DASH and U+30A0 KATAKANA-HIRAGANA DOUBLE HYPHEN
//! resolve to ID, so a line may break before them.
//!
//! Rule LB9 attaches combining marks and ZWJ to the character before them
//! unless it is a space or a line or zero-width break, so the rules run over
//! units: a character with the marks that follow it. Breaks fall only
//! between units.

use crate::unicode::props::{self, EastAsianWidth, GeneralCategory, LineBreak};

/// A line break opportunity before the character at `offset`, or at the
/// end of the text; `mandatory` for one after a hard line break and at the
/// end of the text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Break {
    pub offset: usize,
    pub mandatory: bool,
}

/// The line break opportunities of `text`, after its start and up to its
/// end; `chinese_or_japanese` when the text's writing system is either.
/// O(1); iterating is O(n) for n bytes.
pub fn line_breaks(text: &str, chinese_or_japanese: bool) -> LineBreaks<'_> {
    let mut breaks = LineBreaks {
        text,
        chinese_or_japanese,
        window: [None; 4],
        before: None,
        state: State::default(),
    };
    let mut position = 0;
    for slot in 0..breaks.window.len() {
        breaks.window[slot] = breaks.unit(position);
        if let Some(unit) = breaks.window[slot] {
            position = unit.end;
        }
    }
    if let Some(first) = breaks.window[0] {
        breaks.state = State::default().push(None, &first);
    }
    breaks
}

/// A character with the combining marks and ZWJ that LB9 attaches to it.
#[derive(Clone, Copy)]
struct Unit {
    start: usize,
    end: usize,
    /// The class of the first character after LB1, or AL by LB10 for a
    /// mark with no character to attach to.
    class: LineBreak,
    general_category: GeneralCategory,
    /// East_Asian_Width F, W, or H: `$EastAsian`.
    east_asian: bool,
    /// East_Asian_Width A, F, or W, for CSS's prefixes and suffixes.
    ambiguous_or_wide: bool,
    /// Extended_Pictographic and unassigned, for LB30b.
    unassigned_pictographic: bool,
    /// U+25CC DOTTED CIRCLE, for LB28a.
    dotted_circle: bool,
    /// Whether the last character is ZWJ, for LB8a, which precedes LB9.
    ends_zwj: bool,
}

/// The context at the end of the units passed, for the rules that look
/// past spaces or across numbers.
#[derive(Clone, Copy, Default)]
struct State {
    /// `ZW SP*`, for LB8.
    zero_width: bool,
    /// `OP SP*`, for LB14.
    open: bool,
    /// `(sot | BK | CR | LF | NL | OP | QU | GL | SP | ZW) [\p{Pi}&QU] SP*`,
    /// for LB15a.
    initial_quote: bool,
    /// `(CL | CP) SP*`, for LB16.
    close: bool,
    /// `B2 SP*`, for LB17.
    b2: bool,
    /// `NU (SY | IS)*`, for LB25.
    number: bool,
    /// `NU (SY | IS)* (CL | CP)`, for LB25.
    closed_number: bool,
    /// Regional indicators that end the text, for LB30a.
    regional_indicators: usize,
}

impl State {
    /// The state after `unit`, which follows `before`. O(1).
    fn push(self, before: Option<&Unit>, unit: &Unit) -> State {
        use LineBreak::*;
        let class = unit.class;
        let space = class == SP;
        let quote_context = before.is_none_or(|before| {
            matches!(before.class, BK | CR | LF | NL | OP | QU | GL | SP | ZW)
        });
        State {
            zero_width: class == ZW || (space && self.zero_width),
            open: class == OP || (space && self.open),
            initial_quote: (class == QU
                && unit.general_category == GeneralCategory::Pi
                && quote_context)
                || (space && self.initial_quote),
            close: matches!(class, CL | CP) || (space && self.close),
            b2: class == B2 || (space && self.b2),
            number: class == NU || (matches!(class, SY | IS) && self.number),
            closed_number: matches!(class, CL | CP) && self.number,
            regional_indicators: if class == RI {
                self.regional_indicators + 1
            } else {
                0
            },
        }
    }
}

/// An iterator over line break opportunities.
pub struct LineBreaks<'a> {
    text: &'a str,
    chinese_or_japanese: bool,
    /// The unit before the next opportunity and the three after it.
    window: [Option<Unit>; 4],
    /// The unit before `window[0]`.
    before: Option<Unit>,
    /// The state at the end of `window[0]`.
    state: State,
}

/// The class of a character after LB1 and the CSS `normal` tailoring.
/// O(1).
fn resolve(c: char, class: LineBreak, category: GeneralCategory, cj: bool) -> LineBreak {
    use LineBreak::*;
    match class {
        AI | SG | XX => AL,
        SA if matches!(category, GeneralCategory::Mn | GeneralCategory::Mc) => CM,
        SA => AL,
        CJ => NS,
        NS if cj && matches!(c, '\u{301C}' | '\u{30A0}') => ID,
        other => other,
    }
}

impl LineBreaks<'_> {
    /// The unit that starts at `start`, if any. O(unit length).
    fn unit(&self, start: usize) -> Option<Unit> {
        use LineBreak::*;
        let mut chars = self.text[start..].char_indices();
        let (_, first) = chars.next()?;
        let properties = props::get(first);
        let class = resolve(
            first,
            properties.line_break,
            properties.general_category,
            self.chinese_or_japanese,
        );
        let mut unit = Unit {
            start,
            end: start + first.len_utf8(),
            class,
            general_category: properties.general_category,
            east_asian: matches!(
                properties.east_asian_width,
                EastAsianWidth::F | EastAsianWidth::W | EastAsianWidth::H
            ),
            ambiguous_or_wide: matches!(
                properties.east_asian_width,
                EastAsianWidth::A | EastAsianWidth::F | EastAsianWidth::W
            ),
            unassigned_pictographic: properties.extended_pictographic
                && properties.general_category == GeneralCategory::Cn,
            dotted_circle: first == '\u{25CC}',
            ends_zwj: first == '\u{200D}',
        };
        if matches!(class, CM | ZWJ) {
            // LB10: as U+0041, Line_Break AL, General_Category Lu,
            // East_Asian_Width Na, and not Extended_Pictographic.
            unit.class = AL;
            unit.general_category = GeneralCategory::Lu;
            unit.east_asian = false;
            unit.ambiguous_or_wide = false;
            unit.unassigned_pictographic = false;
        }
        if matches!(class, BK | CR | LF | NL | SP | ZW) {
            return Some(unit);
        }
        for (offset, c) in chars {
            let properties = props::get(c);
            let class = resolve(c, properties.line_break, properties.general_category, false);
            if !matches!(class, CM | ZWJ) {
                break;
            }
            unit.end = start + offset + c.len_utf8();
            unit.ends_zwj = c == '\u{200D}';
        }
        Some(unit)
    }
}

/// What the rules decide between two units.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Decision {
    Mandatory,
    Allowed,
    Prohibited,
}

/// Decides the opportunity between `a` and `b`, given the unit before `a`,
/// the state ending at `a`, and the two units after `b`. O(1).
fn decide(
    before: Option<&Unit>,
    a: &Unit,
    b: &Unit,
    after: Option<&Unit>,
    after_next: Option<&Unit>,
    state: &State,
) -> Decision {
    use Decision::*;
    use LineBreak::*;
    let (x, y) = (a.class, b.class);
    let class = |unit: Option<&Unit>| unit.map(|unit| unit.class);
    let aksara = |unit: &Unit| matches!(unit.class, AK | AS) || unit.dotted_circle;

    if x == BK {
        return Mandatory; // LB4
    }
    if x == CR && y == LF {
        return Prohibited; // LB5
    }
    if matches!(x, CR | LF | NL) {
        return Mandatory; // LB5
    }
    if matches!(y, BK | CR | LF | NL | SP | ZW) {
        return Prohibited; // LB6, LB7
    }
    if state.zero_width {
        return Allowed; // LB8
    }
    if a.ends_zwj {
        return Prohibited; // LB8a
    }
    if x == WJ || y == WJ || x == GL {
        return Prohibited; // LB11, LB12
    }
    if y == GL && !matches!(x, SP | HY | HH) {
        return Prohibited; // LB12a
    }
    if matches!(y, CL | CP | EX | SY) || state.open || state.initial_quote {
        return Prohibited; // LB13, LB14, LB15a
    }
    let final_quote_context = after.is_none_or(|after| {
        matches!(
            after.class,
            SP | GL | WJ | CL | QU | CP | EX | IS | SY | BK | CR | LF | NL | ZW
        )
    });
    if y == QU && b.general_category == GeneralCategory::Pf && final_quote_context {
        return Prohibited; // LB15b
    }
    if x == SP && y == IS && class(after) == Some(NU) {
        return Allowed; // LB15c
    }
    if y == IS {
        return Prohibited; // LB15d
    }
    if (state.close && y == NS) || (state.b2 && y == B2) {
        return Prohibited; // LB16, LB17
    }
    if x == SP {
        return Allowed; // LB18
    }
    if (y == QU && b.general_category != GeneralCategory::Pi)
        || (x == QU && a.general_category != GeneralCategory::Pf)
    {
        return Prohibited; // LB19
    }
    let east_asian = |unit: Option<&Unit>| unit.is_some_and(|unit| unit.east_asian);
    if (y == QU && (!a.east_asian || !east_asian(after)))
        || (x == QU && (!b.east_asian || !east_asian(before)))
    {
        return Prohibited; // LB19a
    }
    if x == CB || y == CB {
        return Allowed; // LB20
    }
    let word_start =
        before.is_none_or(|before| matches!(before.class, BK | CR | LF | NL | SP | ZW | CB | GL));
    if matches!(x, HY | HH) && matches!(y, AL | HL) && word_start {
        return Prohibited; // LB20a
    }
    if (y == PO && b.ambiguous_or_wide) || (x == PR && a.ambiguous_or_wide) {
        return Prohibited; // CSS `normal`, before LB21's like prohibitions
    }
    if matches!(y, BA | HH | HY | NS) || x == BB {
        return Prohibited; // LB21
    }
    if matches!(x, HY | HH) && class(before) == Some(HL) && y != HL {
        return Prohibited; // LB21a
    }
    if (x == SY && y == HL) || y == IN {
        return Prohibited; // LB21b, LB22
    }
    let letter = |class: LineBreak| matches!(class, AL | HL);
    let prohibited = (letter(x) && y == NU) || (x == NU && letter(y)) // LB23
        || (x == PR && matches!(y, ID | EB | EM)) || (matches!(x, ID | EB | EM) && y == PO) // LB23a
        || (matches!(x, PR | PO) && letter(y)) || (letter(x) && matches!(y, PR | PO)) // LB24
        || ((state.number || state.closed_number) && matches!(y, PO | PR)) // LB25
        || (matches!(x, PO | PR)
            && y == OP
            && (class(after) == Some(NU)
                || (class(after) == Some(IS) && class(after_next) == Some(NU))))
        || (matches!(x, PO | PR | HY | IS) && y == NU)
        || (state.number && y == NU)
        || (x == JL && matches!(y, JL | JV | H2 | H3)) // LB26
        || (matches!(x, JV | H2) && matches!(y, JV | JT))
        || (matches!(x, JT | H3) && y == JT)
        || (matches!(x, JL | JV | JT | H2 | H3) && y == PO) // LB27
        || (x == PR && matches!(y, JL | JV | JT | H2 | H3))
        || (letter(x) && letter(y)) // LB28
        || (x == AP && aksara(b)) // LB28a
        || (aksara(a) && matches!(y, VF | VI))
        || (x == VI && before.is_some_and(aksara) && (y == AK || b.dotted_circle))
        || (aksara(a) && aksara(b) && class(after) == Some(VF))
        || (x == IS && letter(y)) // LB29
        || (matches!(x, AL | HL | NU) && y == OP && !b.east_asian) // LB30
        || (x == CP && !a.east_asian && matches!(y, AL | HL | NU))
        || (x == RI && y == RI && state.regional_indicators % 2 == 1) // LB30a
        || (x == EB && y == EM) // LB30b
        || (a.unassigned_pictographic && y == EM);
    if prohibited { Prohibited } else { Allowed } // LB31
}

impl Iterator for LineBreaks<'_> {
    type Item = Break;

    /// O(length of the units passed).
    fn next(&mut self) -> Option<Break> {
        loop {
            let a = self.window[0]?;
            let Some(b) = self.window[1] else {
                // LB3: always break at the end of the text.
                self.window[0] = None;
                return Some(Break {
                    offset: a.end,
                    mandatory: true,
                });
            };
            let decision = decide(
                self.before.as_ref(),
                &a,
                &b,
                self.window[2].as_ref(),
                self.window[3].as_ref(),
                &self.state,
            );
            self.state = self.state.push(Some(&a), &b);
            self.before = Some(a);
            self.window.rotate_left(1);
            let last = self.window[2].map(|unit| unit.end);
            self.window[3] = last.and_then(|end| self.unit(end));
            match decision {
                Decision::Prohibited => continue,
                Decision::Allowed | Decision::Mandatory => {
                    return Some(Break {
                        offset: b.start,
                        mandatory: decision == Decision::Mandatory,
                    });
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The pieces between opportunities, a mandatory break marked `!`.
    fn split(text: &str, cj: bool) -> Vec<String> {
        let mut pieces = Vec::new();
        let mut start = 0;
        for found in line_breaks(text, cj) {
            let mark = if found.mandatory && found.offset < text.len() {
                "!"
            } else {
                ""
            };
            pieces.push(format!("{}{mark}", &text[start..found.offset]));
            start = found.offset;
        }
        pieces
    }

    fn pieces(list: &[&str]) -> Vec<String> {
        list.iter().map(|piece| piece.to_string()).collect()
    }

    #[test]
    fn spaces_hard_breaks_and_the_end() {
        assert_eq!(split("", false), Vec::<String>::new());
        assert_eq!(split("ab cd", false), pieces(&["ab ", "cd"])); // LB18
        assert_eq!(split("ab  cd", false), pieces(&["ab  ", "cd"])); // LB7
        assert_eq!(split("a\nb\r\nc", false), pieces(&["a\n!", "b\r\n!", "c"])); // LB4–LB6
        assert_eq!(
            line_breaks("a", false).collect::<Vec<_>>(),
            vec![Break {
                offset: 1,
                mandatory: true
            }]
        ); // LB3
    }

    #[test]
    fn glue_zero_width_and_joiners() {
        assert_eq!(split("a\u{200B}b", false), pieces(&["a\u{200B}", "b"])); // LB8
        assert_eq!(split("a\u{A0}b", false), pieces(&["a\u{A0}b"])); // LB12, LB12a
        assert_eq!(split("a \u{A0}b", false), pieces(&["a ", "\u{A0}b"])); // LB12a after SP
        assert_eq!(split("a\u{2060}b", false), pieces(&["a\u{2060}b"])); // LB11
        assert_eq!(
            split("\u{4E00}\u{200D}\u{4E00}", false),
            pieces(&["\u{4E00}\u{200D}\u{4E00}"])
        ); // LB8a
        assert_eq!(split(" \u{301}a", false), pieces(&[" ", "\u{301}a"])); // LB10
    }

    #[test]
    fn punctuation() {
        assert_eq!(split("(a) b!", false), pieces(&["(a) ", "b!"])); // LB13, LB30
        assert_eq!(split("( a", false), pieces(&["( a"])); // LB14
        assert_eq!(split("subtract .5", false), pieces(&["subtract ", ".5"])); // LB15c
        assert_eq!(split("a , b", false), pieces(&["a , ", "b"])); // LB15d
        assert_eq!(
            split("\u{FF09} \u{3005}", false),
            pieces(&["\u{FF09} \u{3005}"])
        ); // LB16
        assert_eq!(
            split("\u{2014}\u{2014}", false),
            pieces(&["\u{2014}\u{2014}"])
        ); // LB17
        assert_eq!(split("a\u{2026}", false), pieces(&["a\u{2026}"])); // LB22
    }

    #[test]
    fn quotation_marks() {
        // LB15a and LB15b: initial and final quotes keep spaces inside.
        assert_eq!(
            split("say \u{201C} hi \u{201D} now", false),
            pieces(&["say ", "\u{201C} hi \u{201D} ", "now"])
        );
        // LB19: no break before a quote that may close, nor after one that
        // may open.
        assert_eq!(
            split("\u{4E00}\"\u{4E00}", false),
            pieces(&["\u{4E00}\"\u{4E00}"])
        );
        // LB19a: an initial quote between East Asian characters may follow
        // a break, and a final one may precede one.
        assert_eq!(
            split("\u{4E00}\u{201C}\u{4E00}", false),
            pieces(&["\u{4E00}", "\u{201C}\u{4E00}"])
        );
        assert_eq!(
            split("\u{4E00}\u{201D}\u{4E00}", false),
            pieces(&["\u{4E00}\u{201D}", "\u{4E00}"])
        );
        assert_eq!(split("a\u{201C}b", false), pieces(&["a\u{201C}b"]));
    }

    #[test]
    fn hyphens_and_numbers() {
        assert_eq!(split("well-known", false), pieces(&["well-", "known"])); // LB21
        assert_eq!(split("-word", false), pieces(&["-word"])); // LB20a
        assert_eq!(
            split("$(12.35) 2,1234", false),
            pieces(&["$(12.35) ", "2,1234"])
        ); // LB25
        assert_eq!(split("12%", false), pieces(&["12%"]));
        assert_eq!(split("-1/12", false), pieces(&["-1/12"]));
        assert_eq!(split("a1", false), pieces(&["a1"])); // LB23
    }

    #[test]
    fn east_asian_and_brahmic() {
        assert_eq!(
            split("\u{4E00}\u{4E01}", false),
            pieces(&["\u{4E00}", "\u{4E01}"])
        ); // LB31
        assert_eq!(
            split("\u{AC00}\u{11A8}", false),
            pieces(&["\u{AC00}\u{11A8}"])
        ); // LB26
        assert_eq!(
            split("\u{3042}\u{3041}", false),
            pieces(&["\u{3042}\u{3041}"])
        ); // CJ as NS
        // Balinese: akara, adeg adeg (VI), and another letter join (LB28a).
        assert_eq!(
            split("\u{1B13}\u{1B44}\u{1B13}", false),
            pieces(&["\u{1B13}\u{1B44}\u{1B13}"])
        );
        assert_eq!(
            split("\u{1B13}\u{1B13}", false),
            pieces(&["\u{1B13}", "\u{1B13}"])
        );
    }

    #[test]
    fn emoji_and_flags() {
        assert_eq!(
            split("\u{1F44D}\u{1F3FB}", false),
            pieces(&["\u{1F44D}\u{1F3FB}"])
        ); // LB30b
        assert_eq!(
            split("\u{1F1E6}\u{1F1E7}\u{1F1E8}\u{1F1E9}", false),
            pieces(&["\u{1F1E6}\u{1F1E7}", "\u{1F1E8}\u{1F1E9}"])
        ); // LB30a
    }

    #[test]
    fn wide_and_ambiguous_affixes_hold_on() {
        // UAX #14 alone breaks before these suffixes and after these
        // prefixes; CSS's `normal` does not.
        assert_eq!(
            split("\u{FF09}\u{FF05}", false),
            pieces(&["\u{FF09}\u{FF05}"])
        );
        assert_eq!(split("(a)\u{B0}", false), pieces(&["(a)\u{B0}"]));
        assert_eq!(
            split("\u{FFE5}\u{FF08}\u{3042}", false),
            pieces(&["\u{FFE5}\u{FF08}\u{3042}"])
        );
        assert_eq!(split("\u{B1}(a", false), pieces(&["\u{B1}(a"]));
        // Narrow ones keep UAX #14's breaks, and a space still allows one.
        assert_eq!(split("(a)%", false), pieces(&["(a)", "%"]));
        assert_eq!(split("a \u{B0}", false), pieces(&["a ", "\u{B0}"]));
    }

    #[test]
    fn chinese_and_japanese_break_before_wave_dash() {
        assert_eq!(
            split("\u{3042}\u{301C}", false),
            pieces(&["\u{3042}\u{301C}"])
        );
        assert_eq!(
            split("\u{3042}\u{301C}", true),
            pieces(&["\u{3042}", "\u{301C}"])
        );
        assert_eq!(
            split("\u{3042}\u{30A0}", true),
            pieces(&["\u{3042}", "\u{30A0}"])
        );
        assert_eq!(
            split("\u{3042}\u{3041}", true),
            pieces(&["\u{3042}\u{3041}"])
        );
    }
}
