//! Unit tests of segmentation, one module for each set of rules.

use super::*;
use crate::unicode::complex;

mod grapheme {
    use crate::unicode::segment::*;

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

mod word {
    use crate::unicode::segment::*;

    fn split(text: &str) -> Vec<&str> {
        let bounds: Vec<usize> = words(text).collect();
        bounds
            .windows(2)
            .map(|pair| &text[pair[0]..pair[1]])
            .collect()
    }

    #[test]
    fn letters_digits_and_spaces() {
        assert_eq!(
            split("The quick  fox"),
            vec!["The", " ", "quick", "  ", "fox"]
        ); // WB3d, WB5
        assert_eq!(split("a1 2b"), vec!["a1", " ", "2b"]); // WB9, WB10
        assert_eq!(split(""), Vec::<&str>::new());
    }

    #[test]
    fn punctuation_inside_words_and_numbers() {
        assert_eq!(split("can't e.g."), vec!["can't", " ", "e.g", "."]); // WB6, WB7
        assert_eq!(split("3,456.78"), vec!["3,456.78"]); // WB11, WB12
        assert_eq!(split("a.."), vec!["a", ".", "."]);
        assert_eq!(split("foo_bar"), vec!["foo_bar"]); // WB13a, WB13b
    }

    #[test]
    fn hebrew_quotes() {
        assert_eq!(split("\u{5D0}'"), vec!["\u{5D0}'"]); // WB7a
        assert_eq!(split("\u{5D0}\"\u{5D1}"), vec!["\u{5D0}\"\u{5D1}"]); // WB7b, WB7c
        assert_eq!(split("a\"b"), vec!["a", "\"", "b"]);
    }

    #[test]
    fn ignorables_attach_to_the_unit_before() {
        assert_eq!(split("a\u{301}b"), vec!["a\u{301}b"]); // WB4
        assert_eq!(split("a\u{AD}.\u{AD}b"), vec!["a\u{AD}.\u{AD}b"]); // WB4 with WB6, WB7
        assert_eq!(split("\u{301}a"), vec!["\u{301}", "a"]); // not after sot
        assert_eq!(split("\n\u{301}a"), vec!["\n", "\u{301}", "a"]); // nor after a newline
        assert_eq!(split("\r\n"), vec!["\r\n"]); // WB3
    }

    #[test]
    fn katakana_emoji_and_flags() {
        assert_eq!(split("\u{30A2}\u{30A4}"), vec!["\u{30A2}\u{30A4}"]); // WB13
        assert_eq!(split("a\u{200D}\u{1F6D1}"), vec!["a\u{200D}\u{1F6D1}"]); // WB3c
        assert_eq!(
            split("\u{1F1E6}\u{1F1E7}\u{1F1E8}"),
            vec!["\u{1F1E6}\u{1F1E7}", "\u{1F1E8}"]
        ); // WB15, WB16
    }
}

mod sentence {
    use crate::unicode::segment::*;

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

mod line {
    use crate::unicode::segment::*;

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
        // LB10: a wide mark on nothing is as a narrow letter.
        assert_eq!(
            split("\u{3035}\u{BB}\u{1100}", false),
            pieces(&["\u{3035}\u{BB}\u{1100}"])
        );
    }

    #[test]
    fn hyphens_and_numbers() {
        assert_eq!(split("well-known", false), pieces(&["well-", "known"])); // LB21
        assert_eq!(split("-word", false), pieces(&["-word"])); // LB20a
        assert_eq!(split("\u{A0}-#", false), pieces(&["\u{A0}-#"]));
        assert_eq!(
            split("$(12.35) 2,1234", false),
            pieces(&["$(12.35) ", "2,1234"])
        ); // LB25
        assert_eq!(split("$(,0", false), pieces(&["$(,0"]));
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

    #[test]
    fn thai_and_lao_repetition_signs_stay_with_their_word_across_spaces() {
        // Thai maiyamok (U+0E46) and Lao ko la (U+0EC6) after a letter and
        // spaces do not start a line, including after combining marks or
        // another repetition sign.
        assert_eq!(split("ต่าง ๆ", false), pieces(&["ต่าง ๆ"]));
        assert_eq!(split("ต่าง  ๆ", false), pieces(&["ต่าง  ๆ"]));
        assert_eq!(split("ที่ ๆ", false), pieces(&["ที่ ๆ"]));
        assert_eq!(split("ต่าง ๆ ๆ", false), pieces(&["ต่าง ๆ ๆ"]));
        assert_eq!(split("ต่าง ๆ ค่ะ", false), pieces(&["ต่าง ๆ ", "ค่ะ"]));
        assert_eq!(split("ต่า\u{200B} ๆ", false), pieces(&["ต่า\u{200B} ", "ๆ"]));
        assert_eq!(split("ຕ່າງ ໆ", false), pieces(&["ຕ່າງ ໆ"]));
        assert_eq!(split("ຕ່າງ  ໆ", false), pieces(&["ຕ່າງ  ໆ"]));
        assert_eq!(split("ທີ່ ໆ", false), pieces(&["ທີ່ ໆ"]));
        // Without a Thai or Lao letter before the space, a break still falls.
        assert_eq!(split("a ๆ", false), pieces(&["a ", "ๆ"]));
        assert_eq!(split(" ๆ", false), pieces(&[" ", "ๆ"]));
        assert_eq!(split("๑ ๆ", false), pieces(&["๑ ", "ๆ"]));
        assert_eq!(split("a ໆ", false), pieces(&["a ", "ໆ"]));
    }
}

#[test]
fn flags_hold_clusters_and_line_breaks() {
    let all = GRAPHEME | BREAK | MANDATORY;
    assert_eq!(flags("", false), [all]);
    assert_eq!(
        flags("e\u{301} a\n", false),
        [GRAPHEME, MARK, 0, GRAPHEME, GRAPHEME | BREAK, GRAPHEME, all]
    );
    // A mark after a space stands alone, and a Thai one is a mark too.
    assert_eq!(flags(" \u{301}", false)[1] & MARK, 0);
    assert_eq!(flags("a\u{e31}", false)[1] & MARK, MARK);
}

#[test]
fn words_are_found_where_no_space_parts_them() {
    let split = |text: &str| -> Vec<String> {
        let ends: Vec<usize> = words(text).collect();
        ends.windows(2)
            .map(|word| text[word[0]..word[1]].to_owned())
            .collect()
    };
    assert_eq!(
        split("ภาษาไทย 5 abc"),
        ["ภาษา", "ไทย", " ", "5", " ", "abc"]
    );
    // A run ends at its last letter: digits, letters of another script, and
    // marks alone are words as ever.
    assert_eq!(split("ภาษาພາສາลาว5"), ["ภาษา", "ພາສາ", "ลาว", "5"]);
    assert_eq!(split("a\u{E31}ไทย"), ["a\u{E31}", "ไทย"]);
    assert_eq!(split("ខ្មែរ។"), ["ខ្មែរ", "។"]);
    // Chinese and Japanese words are split by learnt weights, while
    // punctuation, spaces, Latin, and digits still break by UAX #29.
    assert_eq!(
        split("我喜欢自然语言处理。"),
        ["我", "喜欢", "自然", "语言", "处理", "。"]
    );
    assert_eq!(
        split("東京都に住んでいます。"),
        ["東京", "都", "に", "住ん", "で", "い", "ます", "。"]
    );
    // Combining kana voiced marks and variation selectors stay attached to
    // their base character, and 4-byte CJK Extension B characters work cleanly.
    assert!(!words("か\u{3099}き").any(|at| at == 3));
    assert!(!words("漢\u{E0100}字").any(|at| at == 3));
    assert_eq!(
        split("漢\u{E0100}字\u{20000}").concat(),
        "漢\u{E0100}字\u{20000}"
    );
    // Line breaking does not suppress UAX #14 breaks inside Chinese/Japanese
    // words.
    assert_eq!(
        line_breaks("東京都", true)
            .map(|b| b.offset)
            .collect::<Vec<_>>(),
        vec![3, 6, 9]
    );
}

/// The rules skip a run of letters whose words are found otherwise, but give what
/// they do when they read it, whatever stands around it.
#[test]
fn runs_are_skipped_as_if_read() {
    let characters: Vec<char> = "กขาัเ่ๆກາကာခမកា\u{200C}\u{200D}\u{200D}\u{301}\u{2060}\"«»'/-.,:%$()19aא\u{1B05}👩🇳 \n中あー々カ\u{3099}\u{20000}_"
        .chars()
        .collect();
    let mut random = 1u32;
    for _ in 0..20_000 {
        let text = std::iter::repeat_with(|| {
            random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            characters[(random >> 16) as usize % characters.len()]
        });
        let text: String = text.take(12).collect();

        let flags = flags(&text, false);
        let mut expected: Vec<usize> = complex::breaks(&text).collect();
        expected.extend((1..flags.len()).filter(|&at| flags[at] & BREAK != 0));
        expected.sort_unstable();
        let found = line_breaks(&text, false).map(|found| found.offset);
        assert_eq!(found.collect::<Vec<_>>(), expected, "{text:?}");

        let mut expected: Vec<usize> = WORDS
            .boundaries::<true>(&text)
            .map(|found| found.offset)
            .collect();
        let mut next = Run::first(&text, Purpose::Words);
        while let Some(mut run) = next {
            let start = run.at;
            let words: Vec<usize> = run.by_ref().collect();
            expected.retain(|at| !(start + 1..run.at).contains(at));
            expected.extend(words);
            next = Run::after(&text, run.at, Purpose::Words);
        }
        expected.sort_unstable();
        assert_eq!(words(&text).collect::<Vec<_>>(), expected, "{text:?}");
    }
}

/// Every Unicode scalar value that starts a complex-script run sets `COMPLEX`
/// in the fused word/line tables, and normal Indic letters do not.
#[test]
fn fused_complex_bit_covers_all_run_starts() {
    let mut buf = [0u8; 4];
    for c in '\0'..=char::MAX {
        let s = c.encode_utf8(&mut buf);
        let class = Place::of(c).class();
        let word_cell = WORDS_FUSED.step(WORDS_FUSED.start, Some(class));
        let line_cell = lines_fused(false).step(lines_fused(false).start, Some(class));
        let line_cj_cell = lines_fused(true).step(lines_fused(true).start, Some(class));

        if Run::starting_at(s.as_bytes(), 0, Purpose::Words).is_some() {
            assert_ne!(
                word_cell.raw_answers() & data::COMPLEX,
                0,
                "WORD_FUSED missing COMPLEX for U+{:04X}",
                c as u32
            );
        }
        if Run::starting_at(s.as_bytes(), 0, Purpose::Lines).is_some() {
            assert_ne!(
                line_cell.raw_answers() & data::COMPLEX,
                0,
                "LINE_FUSED missing COMPLEX for U+{:04X}",
                c as u32
            );
            assert_ne!(
                line_cj_cell.raw_answers() & data::COMPLEX,
                0,
                "LINE_CJ_FUSED missing COMPLEX for U+{:04X}",
                c as u32
            );
        }
        // Public `answers()` must never expose internal `COMPLEX` (which shares
        // bit 2 with `segment::GRAPHEME`).
        assert_eq!(word_cell.answers() & data::COMPLEX, 0);
        assert_eq!(line_cell.answers() & data::COMPLEX, 0);
        assert_eq!(line_cj_cell.answers() & data::COMPLEX, 0);
        // Normal Devanagari letters/marks (U+0900..=U+0963) must never trigger COMPLEX.
        if ('\u{0900}'..='\u{0963}').contains(&c) {
            assert_eq!(
                word_cell.raw_answers() & data::COMPLEX,
                0,
                "WORD_FUSED false positive on Indic U+{:04X}",
                c as u32
            );
            assert_eq!(
                line_cell.raw_answers() & data::COMPLEX,
                0,
                "LINE_FUSED false positive on Indic U+{:04X}",
                c as u32
            );
        }
    }
}
