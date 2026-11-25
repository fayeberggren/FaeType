//! Paragraph layout with the bundled Comic Mono, whose glyphs all
//! advance 1116 of 2048 units, 69.75 px at 128 px, and Comic Neue, which
//! kerns.

use super::*;
use crate::test_fonts;

/// A size and Comic Mono's advance at it.
const MONO: f32 = 128.0;
const ADVANCE: f32 = 69.75;

fn faces() -> [FaceInstance; 4] {
    test_fonts::bundled().map(|face| FaceInstance::new(face, &[]))
}

fn style(faces: &[&FaceInstance], size: f32) -> Style {
    Style {
        faces: faces.iter().map(|&face| face.clone()).collect(),
        size,
        features: Vec::new(),
        language: String::new(),
    }
}

/// `text` in Comic Mono, in lines `chars` advances wide.
fn mono(text: &str, chars: f32) -> ParagraphLayout {
    directed(text, chars, None)
}

/// [`mono`] in paragraphs of `direction`.
fn directed(text: &str, chars: f32, direction: Option<Direction>) -> ParagraphLayout {
    aligned(text, chars, direction, Align::Start)
}

/// [`directed`] with lines aligned by `align`.
fn aligned(text: &str, chars: f32, direction: Option<Direction>, align: Align) -> ParagraphLayout {
    let [mono, ..] = faces();
    let spans = [StyleSpan {
        range: 0..text.len(),
        style: style(&[&mono], MONO),
    }];
    ParagraphLayout::new(text, &spans, chars * ADVANCE, direction, align)
}

/// The left edge of each glyph of each line, in advances.
fn lefts(layout: &ParagraphLayout) -> Vec<Vec<f32>> {
    let lefts = |line: &Line| {
        let glyphs = line.runs.iter().flat_map(|run| &run.glyphs);
        glyphs.map(|glyph| glyph.x / ADVANCE).collect()
    };
    layout.lines().iter().map(lefts).collect()
}

/// The text of each line's glyphs from left to right, a character per
/// glyph's cluster: Comic Mono draws Hebrew as `.notdef`, one glyph per
/// character.
fn visual(layout: &ParagraphLayout, text: &str) -> Vec<String> {
    let cluster = |at: usize| text[at..].chars().next().expect("a cluster");
    layout
        .lines()
        .iter()
        .map(|line| {
            let glyphs = line.runs.iter().flat_map(|run| &run.glyphs);
            glyphs.map(|glyph| cluster(glyph.cluster)).collect()
        })
        .collect()
}

fn texts<'a>(layout: &ParagraphLayout, text: &'a str) -> Vec<&'a str> {
    layout
        .lines()
        .iter()
        .map(|line| &text[line.range.clone()])
        .collect()
}

#[test]
fn lines_break_greedily_with_hanging_spaces() {
    let text = "aaa bbb ccc";
    assert_eq!(texts(&mono(text, 7.5), text), ["aaa bbb ", "ccc"]);
    // The space after "bbb" hangs, so "aaa bbb" fits 7 advances exactly.
    assert_eq!(texts(&mono(text, 7.0001), text), ["aaa bbb ", "ccc"]);
    assert_eq!(texts(&mono(text, 6.9), text), ["aaa ", "bbb ", "ccc"]);
    assert_eq!(texts(&mono(text, f32::INFINITY), text), [text]);
    assert_eq!(texts(&mono(text, f32::NAN), text), [text]);
    // UAX #14: no break before the closing parenthesis or after the
    // opening one.
    let text = "aa (bb) cc";
    assert_eq!(texts(&mono(text, 4.5), text), ["aa ", "(bb) ", "cc"]);
    assert_eq!(texts(&mono(text, 3.5), text), ["aa ", "(bb", ") ", "cc"]);
}

#[test]
fn mandatory_breaks_end_lines() {
    let text = "ab\ncd\r\nef\u{2029}g";
    let layout = mono(text, f32::INFINITY);
    assert_eq!(texts(&layout, text), ["ab\n", "cd\r\n", "ef\u{2029}", "g"]);
    assert!(layout.lines().iter().all(|line| line.hard_break));
    // A separator advances nothing.
    assert_eq!(layout.lines()[0].width, 2.0 * ADVANCE);
    let text = "ab\n";
    assert_eq!(texts(&mono(text, 10.0), text), ["ab\n", ""]);
    assert_eq!(texts(&mono("", 10.0), ""), [""]);
    let layout = mono("ab cd", 2.5);
    assert_eq!(
        layout
            .lines()
            .iter()
            .map(|l| l.hard_break)
            .collect::<Vec<_>>(),
        [false, true]
    );
}

#[test]
fn words_wider_than_the_line_break_at_graphemes() {
    let text = "abcdefgh";
    assert_eq!(texts(&mono(text, 3.5), text), ["abc", "def", "gh"]);
    // An opportunity that fits comes first.
    let text = "ab cdefgh";
    assert_eq!(texts(&mono(text, 4.5), text), ["ab ", "cdef", "gh"]);
    // At least one cluster per line, with the spaces after it.
    let text = "W  x";
    assert_eq!(texts(&mono(text, 0.5), text), ["W  ", "x"]);
    // A cluster stays whole: e with two combining marks.
    let text = "e\u{301}\u{302}e";
    assert_eq!(texts(&mono(text, 0.5), text), ["e\u{301}\u{302}", "e"]);
}

#[test]
fn lines_partition_the_text() {
    let text = "Lorem ipsum dolor sit amet,\nconsectetur adipiscing\u{a0}elit.";
    for chars in [0.0, 1.0, 3.5, 8.0, 12.5, 30.0, f32::INFINITY] {
        let layout = mono(text, chars);
        let mut at = 0;
        for line in layout.lines() {
            assert_eq!(line.range.start, at);
            assert!(!line.range.is_empty());
            at = line.range.end;
        }
        assert_eq!(at, text.len());
    }
    // The no-break space joins its words.
    let layout = mono(text, 17.0);
    assert!(texts(&layout, text).contains(&"adipiscing\u{a0}elit."));
}

#[test]
fn glyphs_sit_on_their_lines_baselines() {
    let text = "ab cd";
    let layout = mono(text, 2.5);
    let [first, second] = layout.lines() else {
        panic!("two lines");
    };
    // Comic Mono: ascender 1630, descender −650, no line gap.
    let scale = MONO / 2048.0;
    assert_eq!(first.ascent, 1630.0 * scale);
    assert_eq!(first.descent, 650.0 * scale);
    assert_eq!(first.line_gap, 0.0);
    assert_eq!(first.top, 0.0);
    assert_eq!(first.baseline, first.ascent);
    assert_eq!(second.top, first.height());
    assert_eq!(layout.height(), first.height() + second.height());
    let glyphs: Vec<(f32, f32, usize)> = first.runs[0]
        .glyphs
        .iter()
        .map(|g| (g.x, g.y, g.cluster))
        .collect();
    let b = first.baseline;
    let a = ADVANCE;
    assert_eq!(glyphs, [(0.0, b, 0), (a, b, 1), (2.0 * a, b, 2)]);
    assert_eq!(first.width, 3.0 * a);
    assert_eq!(second.runs[0].glyphs[0].y, second.baseline);
}

#[test]
fn thai_breaks_between_dictionary_words() {
    let first = "\u{e2a}\u{e27}\u{e31}\u{e2a}\u{e14}\u{e35}";
    let text = format!("{first}\u{e04}\u{e23}\u{e31}\u{e1a}");
    let width = mono(first, f32::INFINITY).lines()[0].width / ADVANCE;
    assert_eq!(
        texts(&mono(&text, width + 0.1), &text),
        [first, &text[first.len()..]]
    );
}

#[test]
fn clusters_fall_back_through_the_chain() {
    let [mono, _, neue, _] = faces();
    let text = "caf\u{e9} ok";
    let spans = [StyleSpan {
        range: 0..text.len(),
        style: style(&[&mono, &neue], 20.0),
    }];
    let layout = ParagraphLayout::new(text, &spans, f32::INFINITY, None, Align::Start);
    let runs = &layout.lines()[0].runs;
    let faces: Vec<(bool, Vec<usize>)> = runs
        .iter()
        .map(|run| {
            (
                run.face == neue,
                run.glyphs.iter().map(|g| g.cluster).collect(),
            )
        })
        .collect();
    assert_eq!(
        faces,
        [
            (false, vec![0, 1, 2]),
            (true, vec![3]),
            (false, vec![5, 6, 7])
        ]
    );
    // Runs follow one another without gaps.
    let ends: Vec<f32> = runs
        .iter()
        .map(|run| run.glyphs.iter().map(|g| g.advance).sum::<f32>())
        .collect();
    assert!((ends.iter().sum::<f32>() - layout.lines()[0].width).abs() < 1e-3);
}

/// `text` in Comic Neue at 1000 px, a pixel per unit, in lines `width`
/// pixels wide.
fn neue(text: &str, width: f32) -> ParagraphLayout {
    let [_, _, neue, _] = faces();
    let spans = [StyleSpan {
        range: 0..text.len(),
        style: style(&[&neue], 1000.0),
    }];
    ParagraphLayout::new(text, &spans, width, None, Align::Start)
}

#[test]
fn unsafe_breaks_reshape_both_pieces() {
    // Comic Neue kerns "-T": the hyphen advances 342 before T and 402
    // alone, so a break after it is unsafe and reshapes both pieces.
    let text = "x aa-Taa";
    let whole = neue(text, f32::INFINITY);
    let glyphs = &whole.lines()[0].runs[0].glyphs;
    assert_eq!(glyphs[4].advance, 342.0);
    let before: f32 = glyphs[..4].iter().map(|g| g.advance).sum();
    let advances = |layout: &ParagraphLayout| -> Vec<Vec<f32>> {
        let advances = |line: &Line| line.runs[0].glyphs.iter().map(|g| g.advance).collect();
        layout.lines().iter().map(advances).collect()
    };
    // "x aa-" fits kerned but not reshaped, so the line takes the break
    // before it; then "aa-" fits reshaped.
    let layout = neue(text, before + 372.0);
    assert_eq!(texts(&layout, text), ["x ", "aa-", "Taa"]);
    assert_eq!(advances(&layout)[1].last(), Some(&402.0));
    let layout = neue(text, before + 403.0);
    assert_eq!(texts(&layout, text), ["x aa-", "Taa"]);
    let lines = advances(&layout);
    assert_eq!(lines[0][4], 402.0);
    assert_eq!(lines[1], advances(&neue("Taa", f32::INFINITY))[0]);
    // An emergency break between T and o reshapes too: T advances 429
    // before o and 522 alone, wider than the line, which still takes it.
    let layout = neue("To", 450.0);
    assert_eq!(advances(&layout), [vec![522.0], vec![529.0]]);
}

#[test]
fn lines_reorder_by_bidi_level() {
    let ltr = Some(Direction::LeftToRight);
    let rtl = Some(Direction::RightToLeft);
    let check = |text: &str, direction, chars: f32, expected: &[&str]| {
        let layout = directed(text, chars, direction);
        assert_eq!(visual(&layout, text), expected, "{text:?}");
        for line in layout.lines() {
            let xs: Vec<f32> = line
                .runs
                .iter()
                .flat_map(|r| &r.glyphs)
                .map(|g| g.x)
                .collect();
            assert!(xs.windows(2).all(|w| w[0] < w[1]), "{text:?}: {xs:?}");
        }
        layout
    };
    let inf = f32::INFINITY;
    check(
        "ab \u{5d0}\u{5d1}\u{5d2} cd",
        None,
        inf,
        &["ab \u{5d2}\u{5d1}\u{5d0} cd"],
    );
    // The first strong character makes the paragraph right to left; the
    // Latin word inside it stays left to right.
    let layout = check(
        "\u{5d0}\u{5d1}\u{5d2} abc",
        None,
        inf,
        &["abc \u{5d2}\u{5d1}\u{5d0}"],
    );
    assert_eq!(layout.lines()[0].level, 1);
    let layout = check("abc", rtl, inf, &["abc"]);
    assert_eq!(layout.lines()[0].level, 1);
    // European digits in right-to-left text read left to right.
    check("\u{5d0} 12", None, inf, &["12 \u{5d0}"]);
    // Each line reorders alone, and L1 puts the space at the end of the
    // first back at the paragraph's level, on the right.
    check(
        "\u{5d0}\u{5d1}\u{5d2} \u{5d3}\u{5d4}\u{5d5}",
        ltr,
        4.5,
        &["\u{5d2}\u{5d1}\u{5d0} ", "\u{5d5}\u{5d4}\u{5d3}"],
    );
    // Each bidi paragraph finds its own level.
    let layout = check("\u{5d0}\u{5d1}\nab", None, inf, &["\u{5d1}\u{5d0}", "ab"]);
    let levels: Vec<u8> = layout.lines().iter().map(|l| l.level).collect();
    assert_eq!(levels, [1, 0]);
}

#[test]
fn right_to_left_runs_mirror_their_brackets() {
    let [mono, ..] = faces();
    let text = "\u{5d0}(\u{5d1})";
    let layout = directed(text, f32::INFINITY, None);
    let glyphs: Vec<u16> = layout.lines()[0].runs[0]
        .glyphs
        .iter()
        .map(|g| g.id)
        .collect();
    let paren = |c| mono.glyph(c).expect("Comic Mono has parentheses");
    // Visually ")", ב, "(", א, each parenthesis drawn as its mirror.
    assert_eq!(glyphs, [paren('('), 0, paren(')'), 0]);
    assert_eq!(layout.lines()[0].runs[0].level, 1);
}

#[test]
fn lines_align_without_their_hanging_spaces() {
    let ltr = Some(Direction::LeftToRight);
    let first = |align| lefts(&aligned("ab cd", 4.5, ltr, align))[0].clone();
    // "ab " over "cd": the space hangs past the right edge.
    assert_eq!(first(Align::Left), [0.0, 1.0, 2.0]);
    assert_eq!(first(Align::Start), [0.0, 1.0, 2.0]);
    assert_eq!(first(Align::Right), [2.5, 3.5, 4.5]);
    assert_eq!(first(Align::End), [2.5, 3.5, 4.5]);
    assert_eq!(first(Align::Center), [1.25, 2.25, 3.25]);
    // Right to left, the space hangs on the left and start is right.
    let text = "\u{5d0}\u{5d1} \u{5d2}\u{5d3}";
    let first = |align| lefts(&aligned(text, 4.5, None, align))[0].clone();
    assert_eq!(first(Align::Start), [1.5, 2.5, 3.5]);
    assert_eq!(first(Align::Right), [1.5, 2.5, 3.5]);
    assert_eq!(first(Align::Left), [-1.0, 0.0, 1.0]);
    assert_eq!(first(Align::End), [-1.0, 0.0, 1.0]);
    // Without a width, lines align in the widest.
    let layout = aligned("a\nbbb", f32::INFINITY, ltr, Align::Right);
    assert_eq!(layout.width(), 3.0 * ADVANCE);
    assert_eq!(lefts(&layout)[0], [2.0]);
    // A line wider than the width aligns to the start.
    assert_eq!(
        lefts(&aligned("ab", 0.5, ltr, Align::Right)),
        [[0.0], [0.0]]
    );
}

#[test]
fn soft_broken_lines_justify() {
    let ltr = Some(Direction::LeftToRight);
    // Inter-word: the half advance left goes to the two spaces.
    let layout = aligned("aa bb cc dd", 8.5, ltr, Align::Justify);
    let lines = lefts(&layout);
    assert_eq!(lines[0], [0.0, 1.0, 2.0, 3.25, 4.25, 5.25, 6.5, 7.5, 8.5]);
    assert_eq!(layout.lines()[0].content_width(), 8.5 * ADVANCE);
    // The last line aligns to the start.
    assert_eq!(lines[1], [0.0, 1.0]);
    // Inter-character between ideographs, drawn as Comic Mono's .notdef.
    let layout = aligned(
        "\u{4e00}\u{4e8c}\u{4e09}\u{56db}\u{4e94}",
        3.5,
        ltr,
        Align::Justify,
    );
    assert_eq!(lefts(&layout), [vec![0.0, 1.25, 2.5], vec![0.0, 1.0]]);
    // A word without opportunities stays at the start.
    let layout = aligned("abcd ef", 4.5, ltr, Align::Justify);
    assert_eq!(lefts(&layout)[0], [0.0, 1.0, 2.0, 3.0, 4.0]);
    // Right to left, the content fills the width with the space hanging
    // on the left.
    let text = "\u{5d0}\u{5d0} \u{5d1}\u{5d1} \u{5d2}\u{5d2}";
    let layout = aligned(text, 5.5, None, Align::Justify);
    assert_eq!(lefts(&layout)[0], [-1.0, 0.0, 1.0, 2.5, 3.5, 4.5]);
}
