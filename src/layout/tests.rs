//! Paragraph layout with the bundled Comic Mono, whose glyphs all
//! advance 1.116 of 2.048 units, 69,75 px at 128 px, and Comic Neue, which
//! kerns.

use super::*;
use crate::face::FaceInstance;
use crate::shape::ShapedRun;
use crate::tables::base::Baseline;
use crate::test_fonts;

/// A size and Comic Mono's advance at it.
const MONO: f32 = 128.0;
const ADVANCE: f32 = 69.75;

fn faces() -> [FaceInstance; 4] {
    test_fonts::bundled().map(|face| FaceInstance::new(face, &[]))
}

fn style(faces: &[&FaceInstance], size: f32) -> Style {
    Style {
        faces: Faces::Chain(faces.iter().map(|&face| face.clone()).collect()),
        size,
        features: Vec::new(),
        language: String::new(),
        color: [0.0, 0.0, 0.0, 1.0],
        decoration: Decoration::default(),
    }
}

/// A face that maps the characters of each of `groups`, from its first to
/// its last, ascending, to the glyphs from its own on, of
/// [`crate::color::tests::face`], whose glyphs advance half an em.
pub(super) fn mapping(groups: &[(char, char, u32)]) -> FaceInstance {
    crate::color::tests::face(&[(b"cmap", cmap(groups))])
}

/// The `cmap` table of [`mapping`], of format 12. O(groups).
fn cmap(groups: &[(char, char, u32)]) -> Vec<u8> {
    let count = groups.len() as u32;
    // Version 0 and one subtable, of platform 3 and encoding 10, at 12.
    let mut words = vec![1, 3 << 16 | 10, 12, 12 << 16, 16 + 12 * count, 0, count];
    for &(first, last, glyph) in groups {
        words.extend([u32::from(first), u32::from(last), glyph]);
    }
    words.into_iter().flat_map(u32::to_be_bytes).collect()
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
    limited(text, chars, direction, align, None)
}

/// [`aligned`] in at most `max_lines` lines.
fn limited(
    text: &str,
    chars: f32,
    direction: Option<Direction>,
    align: Align,
    max_lines: Option<usize>,
) -> ParagraphLayout {
    let [mono, ..] = faces();
    let spans = [StyleSpan {
        range: 0..text.len(),
        style: style(&[&mono], MONO),
    }];
    let max_lines = max_lines.and_then(NonZeroUsize::new);
    ParagraphLayout::new(
        &mut ShapeCache::new(),
        text,
        &spans,
        chars * ADVANCE,
        direction,
        max_lines,
        align,
    )
}

/// The left edge of each glyph of each line, in advances. O(glyphs).
fn lefts(layout: &ParagraphLayout) -> Vec<Vec<f32>> {
    let lefts = |line: &Line| {
        let glyphs = layout.runs(line).iter().flat_map(|run| run.glyphs());
        glyphs.map(|glyph| glyph.x / ADVANCE).collect()
    };
    layout.lines().iter().map(lefts).collect()
}

/// The text of each line's glyphs from left to right, a character per
/// glyph's cluster: Comic Mono draws Hebrew as `.notdef`, one glyph per
/// character. O(glyphs).
fn visual(layout: &ParagraphLayout, text: &str) -> Vec<String> {
    let cluster = |at: usize| text[at..].chars().next().expect("a cluster");
    layout
        .lines()
        .iter()
        .map(|line| {
            let glyphs = layout.runs(line).iter().flat_map(|run| run.glyphs());
            glyphs.map(|glyph| cluster(glyph.cluster)).collect()
        })
        .collect()
}

/// The text of each line. O(lines).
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
    // A mark after a line tabulation, which UAX #14 breaks after, starts
    // the next line rather than joining its cluster.
    let text = "a\u{b}\u{308}b";
    assert_eq!(texts(&mono(text, 10.0), text), ["a\u{b}", "\u{308}b"]);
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
    // A negative width, −∞ too, counts as 0.
    for chars in [-3.0, f32::NEG_INFINITY] {
        let layout = mono("ab", chars);
        assert_eq!(texts(&layout, "ab"), ["a", "b"]);
        assert_eq!(layout.width(), 0.0);
    }
}

#[test]
fn no_word_breaks_at_a_soft_hyphen() {
    let text = "ab cd\u{ad}ef gh\u{ad}\u{301}ij\u{ad} kl\u{ad}";
    // The words that hold them move to the next line whole, but where wider
    // than it, and the hyphens draw nothing.
    let lines = ["ab ", "cd\u{ad}ef ", "gh\u{ad}\u{301}ij\u{ad} ", "kl\u{ad}"];
    let layout = mono(text, 6.0);
    assert_eq!(texts(&layout, text), lines);
    assert_eq!(layout.lines()[1].content_width(), 4.0 * ADVANCE);
    let text = "ab\u{ad}cd";
    assert_eq!(texts(&mono(text, 3.0), text), ["ab\u{ad}c", "d"]);
    // A Thai vowel sign on the hyphen is a mark like any other.
    let text = "ab\u{ad}\u{e31}cd";
    assert_eq!(texts(&mono(text, 4.0), text), ["ab\u{ad}\u{e31}c", "d"]);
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
    // Comic Mono: ascender 1.630, descender −650, no line gap.
    let scale = MONO / 2048.0;
    assert_eq!(first.ascent, 1630.0 * scale);
    assert_eq!(first.descent, 650.0 * scale);
    assert_eq!(first.line_gap, 0.0);
    assert_eq!(first.top, 0.0);
    assert_eq!(first.baseline, first.ascent);
    assert_eq!(second.top, first.height());
    assert_eq!(layout.height(), first.height() + second.height());
    let glyphs: Vec<(f32, f32, usize)> = layout.runs(first)[0]
        .glyphs()
        .map(|g| (g.x, g.y, g.cluster))
        .collect();
    let b = first.baseline;
    let a = ADVANCE;
    assert_eq!(glyphs, [(0.0, b, 0), (a, b, 1), (2.0 * a, b, 2)]);
    assert_eq!(first.width, 3.0 * a);
    let second_glyph = layout.runs(second)[0].glyphs().next().unwrap();
    assert_eq!(second_glyph.y, second.baseline);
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
    let layout = ParagraphLayout::new(
        &mut ShapeCache::new(),
        text,
        &spans,
        f32::INFINITY,
        None,
        None,
        Align::Start,
    );
    let runs = layout.runs(&layout.lines()[0]);
    let faces: Vec<(bool, Vec<usize>)> = runs
        .iter()
        .map(|run| (run.face == neue, run.glyphs().map(|g| g.cluster).collect()))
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
        .map(|run| run.glyphs().map(|g| g.advance).sum::<f32>())
        .collect();
    assert!((ends.iter().sum::<f32>() - layout.lines()[0].width).abs() < 1e-3);
}

#[test]
fn spans_of_two_sizes_share_a_line_and_baseline() {
    let [mono, ..] = faces();
    let text = "abcd ef";
    let span = |range: Range<usize>, size| StyleSpan {
        range,
        style: style(&[&mono], size),
    };
    // An empty span, and a size change inside a word, which does not
    // break it.
    let spans = [span(0..0, MONO), span(0..2, MONO), span(2..7, 2.0 * MONO)];
    let layout = ParagraphLayout::new(
        &mut ShapeCache::new(),
        text,
        &spans,
        6.5 * ADVANCE,
        None,
        None,
        Align::Start,
    );
    assert_eq!(texts(&layout, text), ["abcd ", "ef"]);
    let first = &layout.lines()[0];
    assert_eq!(first.ascent, 2.0 * 1630.0 * MONO / 2048.0);
    let runs = layout.runs(first);
    let sizes: Vec<(f32, usize)> = runs.iter().map(|r| (r.size, r.span)).collect();
    assert_eq!(sizes, [(MONO, 1), (2.0 * MONO, 2)]);
    assert_eq!(lefts(&layout)[0], [0.0, 1.0, 2.0, 4.0, 6.0]);
    let mut glyphs = runs.iter().flat_map(|run| run.glyphs());
    assert!(glyphs.all(|g| g.y == first.baseline));
}

/// A face of 1.000 units per em, 800 above the baseline and 200 below,
/// whose `BASE` gives script `script` a hanging baseline at `hang` units,
/// its dominant one when `dominant`, and the alphabetic baseline at 0;
/// or no `BASE` without `hang`. It maps no character, so its runs draw
/// `.notdef`.
fn hanging_face(script: &[u8; 4], hang: Option<i16>, dominant: bool) -> FaceInstance {
    use crate::tables::base::tests::{axis, base, coord1, values};
    let Some(hang) = hang else {
        return crate::color::tests::face(&[]);
    };
    let coords = vec![Some(coord1(hang)), Some(coord1(0))];
    let record = crate::tables::base::tests::script(
        Some(values(u16::from(!dominant), coords)),
        None,
        vec![],
    );
    let table = base(
        Some(axis(Some(&[b"hang", b"romn"]), vec![(script, record)])),
        None,
        None,
    );
    crate::color::tests::face(&[(b"BASE", table)])
}

/// The y of each glyph of `layout`'s first line, and that line. O(glyphs).
fn glyph_ys(layout: &ParagraphLayout) -> (Vec<f32>, &Line) {
    let line = &layout.lines()[0];
    let runs = layout.runs(line);
    (
        runs.iter().flat_map(|r| r.glyphs()).map(|g| g.y).collect(),
        line,
    )
}

#[test]
fn runs_align_by_their_dominant_baselines_where_both_faces_give_them() {
    // Latin at 100 px, its hanging baseline 70 px up; Devanagari at 50
    // px, its own 30 px up, moves 40 px up to meet it.
    let latin = hanging_face(b"latn", Some(700), false);
    let devanagari = hanging_face(b"dev2", Some(600), true);
    let text = "ab \u{915}\u{916}";
    let spans = |first: &FaceInstance, second: &FaceInstance| {
        [
            StyleSpan {
                range: 0..3,
                style: style(&[first], 100.0),
            },
            StyleSpan {
                range: 3..text.len(),
                style: style(&[second], 50.0),
            },
        ]
    };
    let layout = ParagraphLayout::new(
        &mut ShapeCache::new(),
        text,
        &spans(&latin, &devanagari),
        f32::INFINITY,
        None,
        None,
        Align::Start,
    );
    let (ys, line) = glyph_ys(&layout);
    let b = line.baseline;
    assert_eq!(ys, [b, b, b, b - 40.0, b - 40.0]);
    assert_eq!(line.baselines.dominant, Baseline::Alphabetic);
    assert_eq!(line.baselines.get(Baseline::Hanging), Some(70.0));
    // Devanagari's 40 px of ascent move up to Latin's 80; its 10 of
    // descent rise above the baseline.
    assert_eq!(
        (line.ascent, line.descent, line.line_gap),
        (80.0, 20.0, 9.0)
    );
    // Without a hanging baseline in the Latin face, Devanagari keeps to
    // the alphabetic one.
    let plain = hanging_face(b"latn", None, false);
    let layout = ParagraphLayout::new(
        &mut ShapeCache::new(),
        text,
        &spans(&plain, &devanagari),
        f32::INFINITY,
        None,
        None,
        Align::Start,
    );
    let (ys, line) = glyph_ys(&layout);
    assert!(ys.iter().all(|&y| y == line.baseline));
    assert_eq!(line.baselines, Baselines::default());
    // Devanagari first: its hanging table, by which Latin, aligning by
    // its alphabetic baseline, does not move.
    let text = "\u{915}\u{916} ab";
    let first_devanagari = [
        StyleSpan {
            range: 0..7,
            style: style(&[&devanagari], 50.0),
        },
        StyleSpan {
            range: 7..text.len(),
            style: style(&[&latin], 100.0),
        },
    ];
    let layout = ParagraphLayout::new(
        &mut ShapeCache::new(),
        text,
        &first_devanagari,
        f32::INFINITY,
        None,
        None,
        Align::Start,
    );
    let (ys, line) = glyph_ys(&layout);
    assert!(ys.iter().all(|&y| y == line.baseline));
    assert_eq!(line.baselines.dominant, Baseline::Hanging);
    assert_eq!(line.baselines.get(Baseline::Hanging), Some(30.0));
}

/// `text` in Comic Neue at 1.000 px, a pixel per unit, in lines `width`
/// pixels wide.
fn neue(text: &str, width: f32) -> ParagraphLayout {
    let [_, _, neue, _] = faces();
    let spans = [StyleSpan {
        range: 0..text.len(),
        style: style(&[&neue], 1000.0),
    }];
    ParagraphLayout::new(
        &mut ShapeCache::new(),
        text,
        &spans,
        width,
        None,
        None,
        Align::Start,
    )
}

#[test]
fn unsafe_breaks_reshape_both_pieces() {
    // Comic Neue kerns "-T": the hyphen advances 342 before T and 402
    // alone, so a break after it is unsafe and reshapes both pieces.
    let text = "x aa-Taa";
    let whole = neue(text, f32::INFINITY);
    let glyphs: Vec<Glyph> = whole.runs(&whole.lines()[0])[0].glyphs().collect();
    assert_eq!(glyphs[4].advance, 342.0);
    let before: f32 = glyphs[..4].iter().map(|g| g.advance).sum();
    let advances = |layout: &ParagraphLayout| -> Vec<Vec<f32>> {
        let advances = |line: &Line| layout.runs(line)[0].glyphs().map(|g| g.advance).collect();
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

/// A face whose glyphs, from `.notdef` on, are those of `characters` in
/// order and a ligature of the glyphs `whole`, each advancing half an em;
/// with `caret` font units from the left as the ligature's caret in `GDEF`.
fn ligature_face(characters: &[char], whole: &[u16], caret: Option<u16>) -> FaceInstance {
    let count = characters.len() as u16;
    let mut groups: Vec<(char, char, u32)> =
        (1..).zip(characters).map(|(g, &c)| (c, c, g)).collect();
    groups.sort();
    let bytes = |fields: &[u16]| {
        fields
            .iter()
            .flat_map(|field| field.to_be_bytes())
            .collect()
    };
    let tag = |tag: &[u8; 4]| [[tag[0], tag[1]], [tag[2], tag[3]]].map(u16::from_be_bytes);
    let ([d, f], [l, i]) = (tag(b"DFLT"), tag(b"liga"));
    let length = whole.len() as u16;
    let mut gsub = vec![1, 0, 10, 30, 44];
    // The script list: one script, whose default language has feature 0.
    gsub.extend([1, d, f, 8, 4, 0, 0, 0xffff, 1, 0]);
    // The feature list: `liga` of lookup 0.
    gsub.extend([1, l, i, 8, 0, 1, 0]);
    // The lookup list: a ligature lookup of one subtable, its coverage of
    // the first glyph after its one ligature set of one ligature.
    gsub.extend([1, 4, 4, 0, 1, 8]);
    gsub.extend([1, 14 + 2 * length, 1, 8, 1, 4, count + 1, length]);
    gsub.extend(&whole[1..]);
    gsub.extend([1, 1, whole[0]]);
    let mut tables = vec![(b"cmap", cmap(&groups)), (b"GSUB", bytes(&gsub))];
    if let Some(caret) = caret {
        // The header, the ligature caret list with one ligature of one
        // caret, and the coverage.
        let gdef = [
            &[1, 0, 0, 0, 12, 0][..],
            &[14, 1, 6, 1, 4, 1, caret],
            &[1, 1, count + 1],
        ];
        tables.push((b"GDEF", bytes(&gdef.concat())));
    }
    crate::color::tests::face_of(&vec![Vec::new(); usize::from(count) + 2], &tables)
}

/// `text` in `face` at 10 px, where [`ligature_face`]'s glyphs advance 5.
fn small(text: &str, face: &FaceInstance, width: f32, max_lines: Option<usize>) -> ParagraphLayout {
    let spans = [StyleSpan {
        range: 0..text.len(),
        style: style(&[face], 10.0),
    }];
    let (cache, max_lines) = (
        &mut ShapeCache::new(),
        max_lines.and_then(NonZeroUsize::new),
    );
    ParagraphLayout::new(cache, text, &spans, width, None, max_lines, Align::Start)
}

/// Each line's glyphs, with their left edges. O(glyphs).
fn placed(layout: &ParagraphLayout) -> Vec<Vec<(u16, f32)>> {
    let line = |line: &Line| {
        let glyphs = layout.runs(line).iter().flat_map(|run| run.glyphs());
        glyphs.map(|glyph| (glyph.id, glyph.x)).collect()
    };
    layout.lines().iter().map(line).collect()
}

#[test]
fn a_break_inside_a_ligature_draws_its_characters() {
    // "-->" is one glyph, 4, as wide as each of its characters.
    let face = ligature_face(&['a', '-', '>'], &[2, 2, 3], None);
    let glyphs = |text: &str, width: f32, max_lines| -> Vec<Vec<u16>> {
        let lines = placed(&small(text, &face, width, max_lines)).into_iter();
        lines
            .map(|line| line.into_iter().map(|(id, _)| id).collect())
            .collect()
    };
    let text = "a-->aaa";
    assert_eq!(glyphs(text, 25.0, None), [[1, 4, 1, 1, 1]]);
    // UAX #14 breaks after the hyphens: there, or where that does not fit
    // as it is drawn, after the ligature.
    assert_eq!(glyphs(text, 24.0, None), [vec![1, 2, 2], vec![3, 1, 1, 1]]);
    assert_eq!(glyphs(text, 14.0, None), [vec![1, 4], vec![1, 1], vec![1]]);
    // A line narrower than the ligature's characters takes some of them.
    assert_eq!(glyphs("-->", 5.0, None), [[4]]);
    assert_eq!(glyphs("-->", 4.0, None), [[2], [2], [3]]);
    // The last line of a line limit measures them as it draws them too,
    // beside the ellipsis, here `.notdef`.
    assert_eq!(glyphs(text, 15.0, Some(1)), [[1, 4, 0]]);
    assert_eq!(glyphs(text, 14.9, Some(1)), [[1, 0]]);
}

#[test]
fn a_line_that_overflows_once_the_work_is_spent_says_so() {
    // Sixty letters draw as one as wide as each, so a line of a few of them
    // that ends inside another has room by its own advance alone, and takes
    // most of the work to find that out.
    let face = ligature_face(&['a'], &[1; 60], None);
    let layout = small(&"a".repeat(2400), &face, 39.0, None);
    assert!(layout.lines().iter().any(|line| line.width > 39.0));
    for line in layout.lines() {
        assert!(line.content_width() >= line.width);
    }
}

#[test]
fn a_ligature_right_to_left_stands_over_its_parts() {
    let text = "\u{5d0}\u{5dc}\u{5d1}";
    let letters = ['\u{5d0}', '\u{5dc}', '\u{5d1}'];
    for (caret, inside) in [(None, 7.5), (Some(100), 6.0)] {
        let face = ligature_face(&letters, &[1, 2], caret);
        let layout = small(text, &face, f32::INFINITY, None);
        assert_eq!(placed(&layout), [[(3, 0.0), (4, 5.0)]]);
        let carets = [0, 2, 4, 6].map(|offset| {
            let affinity = Affinity::Downstream;
            layout.caret(Cursor { offset, affinity }).primary.x
        });
        assert_eq!(carets, [10.0, inside, 5.0, 0.0]);
        assert_eq!(layout.hit_test(inside + 0.4, 0.0).offset, 2);
        // In two spans, its first character's draws it.
        let mut spans = [0..2, 2..6].map(|range| StyleSpan {
            range,
            style: style(&[&face], 10.0),
        });
        spans[1].style.color = [1.0; 4];
        let cache = &mut ShapeCache::new();
        let parted = ParagraphLayout::new(cache, text, &spans, 99.0, None, None, Align::Left);
        assert_eq!(placed(&parted), placed(&layout));
        let runs = parted.runs(&parted.lines()[0]).iter();
        let runs: Vec<(usize, f32, f32)> = runs.map(|r| (r.span, r.x(), r.width())).collect();
        assert_eq!(runs, [(1, 0.0, 5.0), (0, 5.0, 5.0)]);
    }
}

#[test]
fn hidden_characters_take_no_part_of_a_ligature() {
    // Comic Neue's `frac` draws "1/2" as one glyph, over a soft hyphen too.
    let [_, _, neue, _] = faces();
    let lay = |text: &str| {
        let mut style = style(&[&neue], 100.0);
        style.features = vec![Feature::new(b"frac", 1)];
        let spans = [StyleSpan {
            range: 0..text.len(),
            style,
        }];
        let cache = &mut ShapeCache::new();
        ParagraphLayout::new(cache, text, &spans, f32::INFINITY, None, None, Align::Start)
    };
    let whole = lay("1/\u{ad}2");
    let caret = |offset| {
        let affinity = Affinity::Downstream;
        whole.caret(Cursor { offset, affinity }).primary.x
    };
    let thirds = [0, 1, 2, 4, 5].map(|at| (caret(at) / caret(5) * 3e3).round() / 1e3);
    assert_eq!(thirds, [0.0, 1.0, 2.0, 2.0, 3.0]);
    assert_eq!(whole.width(), lay("1/2").width());
}

/// An item over `range` at `level` without a face.
fn faceless_item(range: Range<usize>, level: u8) -> Arc<Item> {
    Arc::new(Item {
        range,
        face: None,
        script: Script::Common,
        presentation: Presentation::Text,
        span: 0,
        level,
        shift: 0.0,
    })
}

/// The lines, `width` wide, of `text`, whose clusters are its characters,
/// each advancing what `advance` gives, and how many clusters were measured
/// one by one to break them.
fn broken_by(text: &str, width: f32, advance: impl Fn(char) -> f32) -> (Vec<&str>, usize) {
    use super::shaped::{Cluster, Kind, Shaped};
    let cluster = |(at, c): (usize, char)| {
        let kind = match c {
            ' ' => Kind::Space,
            '\u{2028}' => Kind::Break,
            _ => Kind::Content,
        };
        Cluster {
            advance: advance(c),
            ..Cluster::blank(at..at + c.len_utf8(), kind)
        }
    };
    let clusters = text.char_indices().map(cluster).collect();
    let item = faceless_item(0..text.len(), 0);
    let shaped = [Arc::new(Shaped::new(&item, None, clusters, 0.0))];
    let mut cache = ShapeCache::new();
    let order = breaking::order(&shaped, 0);
    let flags = breaking::flags(text, false);
    let reach = breaking::Reach::new(&shaped, &order, &flags, 0);
    let source = Source {
        text,
        spans: &[],
        paragraph: 0..text.len(),
        level: 0,
        flags: &flags,
    };
    let mut breaker = Breaker::new(
        &mut cache,
        source,
        &shaped,
        (&order, &reach),
        TabStops::default(),
        width,
    );
    let work = breaker.work;
    let (mut lines, mut first) = (Vec::new(), 0);
    while first < order.len() {
        let (next, broken) = breaker.line(first, &mut Vec::new());
        lines.push(&text[broken.range]);
        first = next;
    }
    (lines, work - breaker.work)
}

#[test]
fn a_negative_advance_leaves_later_lines_their_own_width() {
    // A advances 3 and B -10, so the content reached before the second
    // line lies 10 past its start, beyond the width of 4; its own
    // content still ends it after "cd ", not inside "efg".
    let advance = |c| match c {
        'A' => 3.0,
        'B' => -10.0,
        '\u{2028}' => 0.0,
        _ => 1.0,
    };
    let (lines, _) = broken_by("AB\u{2028}cd efg", 4.0, advance);
    assert_eq!(lines, ["AB\u{2028}", "cd ", "efg"]);
}

#[test]
fn a_line_sums_no_cluster_past_the_farthest_end_tried() {
    // Each line overflows by its letter, and what follows it never reaches
    // farther, as each space goes back over two letters.
    let text = "a ".repeat(1000);
    let advance = |c| if c == ' ' { -20.0 } else { 10.0 };
    let (lines, measured) = broken_by(&text, 0.0, advance);
    assert_eq!(lines, ["a "; 1000]);
    assert!(measured <= 3 * text.len(), "{measured}");
}

#[test]
fn rebreaking_equals_a_new_layout() {
    let [mono, _, neue, _] = faces();
    // Comic Neue kerns "-T", so a break after the hyphen reshapes both
    // pieces; the rest in Comic Mono, bidi and with a separator.
    let texts = [
        (&neue, 1000.0, "x aa-Taa aa-Taa", 300.0),
        (&mono, MONO, "ab \u{5d0}\u{5d1} cd\nef gh", ADVANCE),
    ];
    for (face, size, text, unit) in texts {
        let spans = [StyleSpan {
            range: 0..text.len(),
            style: style(&[face], size),
        }];
        let mut layout = ParagraphLayout::new(
            &mut ShapeCache::new(),
            text,
            &spans,
            f32::INFINITY,
            None,
            None,
            Align::Start,
        );
        let mut cache = ShapeCache::new();
        for step in (0..40).rev() {
            let width = step as f32 * unit / 4.0;
            for (max_lines, align) in [
                (None, Align::Start),
                (NonZeroUsize::new(2), Align::Justify),
                (NonZeroUsize::new(1), Align::End),
            ] {
                layout.rebreak(&mut cache, width, max_lines, align);
                let fresh = ParagraphLayout::new(
                    &mut ShapeCache::new(),
                    text,
                    &spans,
                    width,
                    None,
                    max_lines,
                    align,
                );
                assert!(layout == fresh, "{text:?} at {width}");
            }
        }
    }
}

#[test]
fn colour_and_decoration_split_only_glyph_runs() {
    let [_, _, neue, _] = faces();
    // Comic Neue kerns "-T": the hyphen advances 342 before T.
    let text = "aa-Taa";
    let span = |range: Range<usize>, color, underline| {
        let mut style = style(&[&neue], 1000.0);
        style.color = color;
        style.decoration.underline = underline;
        StyleSpan { range, style }
    };
    let (black, red) = ([0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]);
    let layout = |spans: &[StyleSpan]| {
        ParagraphLayout::new(
            &mut ShapeCache::new(),
            text,
            spans,
            f32::INFINITY,
            None,
            None,
            Align::Start,
        )
    };
    let whole = layout(&[span(0..6, black, false)]);
    let glyphs = |layout: &ParagraphLayout| -> Vec<(u16, f32, usize)> {
        let runs = layout.runs(&layout.lines()[0]);
        let glyphs = runs.iter().flat_map(|run| run.glyphs());
        glyphs.map(|g| (g.id, g.advance, g.cluster)).collect()
    };
    assert_eq!(glyphs(&whole)[2].1, 342.0);
    // A colour change between the kerned pair, and an underline after
    // it, keep the kerning, and cut the glyph runs at their spans.
    let split = layout(&[
        span(0..3, black, false),
        span(3..4, red, false),
        span(4..6, red, true),
    ]);
    assert_eq!(glyphs(&split), glyphs(&whole));
    let runs: Vec<(usize, usize)> = split
        .runs(&split.lines()[0])
        .iter()
        .map(|run| (run.span, run.len()))
        .collect();
    assert_eq!(runs, [(0, 3), (1, 1), (2, 2)]);
    // A size change still shapes apart: the hyphen loses its kerning.
    let mut larger = span(3..6, black, false);
    larger.style.size = 1000.5;
    let sized = layout(&[span(0..3, black, false), larger]);
    assert_eq!(glyphs(&sized)[2].1, 402.0);
    // Re-breaking keeps the cut, and the ellipsis of a line limit paints
    // in the span the line starts in, though the text it follows is red.
    let spans = [span(0..2, black, false), span(2..6, red, false)];
    let mut truncated = layout(&spans);
    for (width, lines) in [
        (1500.0, None),
        (1300.0, NonZeroUsize::new(1)),
        (900.0, None),
    ] {
        truncated.rebreak(&mut ShapeCache::new(), width, lines, Align::Start);
        let fresh = ParagraphLayout::new(
            &mut ShapeCache::new(),
            text,
            &spans,
            width,
            None,
            lines,
            Align::Start,
        );
        assert!(truncated == fresh);
    }
    truncated.rebreak(
        &mut ShapeCache::new(),
        2200.0,
        NonZeroUsize::new(1),
        Align::Start,
    );
    assert!(truncated.truncated());
    let runs = truncated.runs(&truncated.lines()[0]);
    let painted: Vec<usize> = runs.iter().map(|run| run.span).collect();
    assert_eq!(painted, [0, 1, 0]);
    // A right-to-left segment cut by a colour change reads its runs from
    // the last span: ג and ב in red, then א.
    let [mono, ..] = faces();
    let text = "\u{5d0}\u{5d1}\u{5d2}";
    let mono_span = |range: Range<usize>, color| {
        let mut style = style(&[&mono], MONO);
        style.color = color;
        StyleSpan { range, style }
    };
    let spans = [mono_span(0..2, black), mono_span(2..6, red)];
    let hebrew = ParagraphLayout::new(
        &mut ShapeCache::new(),
        text,
        &spans,
        f32::INFINITY,
        None,
        None,
        Align::Start,
    );
    let runs: Vec<(usize, Vec<usize>)> = hebrew
        .runs(&hebrew.lines()[0])
        .iter()
        .map(|run| (run.span, run.glyphs().map(|g| g.cluster).collect()))
        .collect();
    assert_eq!(runs, [(1, vec![4, 2]), (0, vec![0])]);
}

#[test]
fn a_reshaped_piece_keeps_the_levels_after_it() {
    use super::breaking::Piece;
    use super::shaped::{Cluster, Kind};
    // "fix " reshaped as "fi", "x", " ", a cluster fewer than its own
    // shaping's four, then Hebrew: the Hebrew segment still takes level 1,
    // each cluster taking the level of its first byte.
    let text = "fix \u{5d0}\u{5d1}";
    let levels = byte_levels(text, &Paragraph::new(text, Some(0)));
    // A shaping of an item without glyphs, a cluster per range, each
    // advancing 1.
    let shaped = |item: Arc<Item>, ranges: &[Range<usize>]| {
        let clusters: Vec<Cluster> = ranges
            .iter()
            .map(|range| {
                let kind = match &text[range.clone()] {
                    " " => Kind::Space,
                    _ => Kind::Content,
                };
                Cluster {
                    advance: 1.0,
                    ..Cluster::blank(range.clone(), kind)
                }
            })
            .collect();
        Piece::whole(Shaped::new(&item, None, clusters, 0.0))
    };
    let pieces = [
        shaped(faceless_item(0..4, 0), &[0..2, 2..3, 3..4]),
        shaped(faceless_item(4..8, 1), &[4..6, 6..8]),
    ];
    let spans = [StyleSpan {
        range: 0..text.len(),
        style: style(&[], MONO),
    }];
    let context = line::Context {
        text,
        levels: &levels,
        start: 0,
        spans: &spans,
        level: 0,
        uniform: false,
        empty: [0.0; 3],
        baselines: Default::default(),
        justify: None,
    };
    let broken = Broken {
        range: 0..text.len(),
        room: 5.0,
        hard: true,
    };
    let (mut segments, mut runs) = (Vec::new(), Vec::new());
    let line = line::place(&context, broken, &pieces, 0.0, (&mut segments, &mut runs));
    let placed: Vec<(u8, Range<usize>)> = segments[line.segments.clone()]
        .iter()
        .map(|segment| {
            let clusters = &segment.shaped.clusters[segment.clusters.clone()];
            let first = clusters.first().expect("a segment holds a cluster");
            let last = clusters.last().expect("a segment holds a cluster");
            (segment.level, first.range.start..last.range.end)
        })
        .collect();
    assert_eq!(placed, [(0, 0..4), (1, 4..8)]);
}

#[test]
fn justification_spaces_words_across_pieces() {
    // Comic Neue draws é for Comic Mono, so the first line holds three
    // pieces; its two inner word boundaries widen alike to fill the line.
    let [mono, _, neue, _] = faces();
    let text = "ab \u{e9} cd ef";
    let spans = [StyleSpan {
        range: 0..text.len(),
        style: style(&[&mono, &neue], MONO),
    }];
    let width = 9.0 * ADVANCE;
    let layout = ParagraphLayout::new(
        &mut ShapeCache::new(),
        text,
        &spans,
        width,
        None,
        None,
        Align::Justify,
    );
    assert_eq!(texts(&layout, text), ["ab \u{e9} cd ", "ef"]);
    let line = &layout.lines()[0];
    assert_eq!(layout.runs(line).len(), 3);
    let glyphs: Vec<Glyph> = layout
        .runs(line)
        .iter()
        .flat_map(|run| run.glyphs())
        .collect();
    // a b ␣ é ␣ c d ␣: the gaps after each space are equal, and d ends
    // the line.
    let gap = |i: usize| glyphs[i + 1].x - glyphs[i].x;
    assert!(gap(2) > ADVANCE + 1.0 && (gap(2) - gap(4)).abs() < 1e-3);
    let end = glyphs[6].x + glyphs[6].advance;
    assert!((end - width).abs() < 1e-3, "{end} {width}");
}

#[test]
fn line_ends_take_their_levels_from_l1_for_the_line() {
    // White space before a zero width space, isolates, a tab, and
    // embeddings X9 removes, at line ends of every width: each glyph's run
    // takes the level the bidi algorithm's own L1 gives its first
    // character for the line alone.
    let texts = [
        "\u{5d0} \u{200b}\u{5d1}\u{5d2} \u{200b}\u{5d3}",
        "ab \u{2067}\u{5d0} \u{5d1}\u{2069} cd \u{5d2}",
        "\u{5d0}\u{5d1} \u{2066}ab cd\u{2069} \u{5d2}\u{5d3}",
        "\u{5d0}\t\u{5d1} \u{202b}cd ef\u{202c} gh",
    ];
    let directions = [
        None,
        Some(Direction::LeftToRight),
        Some(Direction::RightToLeft),
    ];
    let mut checked = 0;
    for text in texts {
        for direction in directions {
            let base = direction.map(|d| u8::from(d == Direction::RightToLeft));
            let bidi = Paragraph::new(text, base);
            let index = |at: usize| text[..at].chars().count();
            for step in 3..24 {
                let layout = directed(text, step as f32 / 2.0, direction);
                for line in layout.lines() {
                    let first = index(line.range.start);
                    let levels = bidi.line_levels(first..index(line.range.end));
                    for run in layout.runs(line) {
                        for glyph in run.glyphs() {
                            let want = levels[index(glyph.cluster) - first];
                            assert_eq!(run.level, want, "{text:?} {direction:?} {step}");
                            checked += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(checked > 1000, "{checked}");
}

#[test]
fn lines_reorder_by_bidi_level() {
    let ltr = Some(Direction::LeftToRight);
    let rtl = Some(Direction::RightToLeft);
    let check = |text: &str, direction, chars: f32, expected: &[&str]| {
        let layout = directed(text, chars, direction);
        assert_eq!(visual(&layout, text), expected, "{text:?}");
        for line in layout.lines() {
            let xs: Vec<f32> = layout
                .runs(line)
                .iter()
                .flat_map(|r| r.glyphs())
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
    let run = &layout.runs(&layout.lines()[0])[0];
    let glyphs: Vec<u16> = run.glyphs().map(|g| g.id).collect();
    let paren = |c| mono.glyph(c).expect("Comic Mono has parentheses");
    // Visually ")", ב, "(", א, each parenthesis drawn as its mirror.
    assert_eq!(glyphs, [paren('('), 0, paren(')'), 0]);
    assert_eq!(run.level, 1);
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
    // Other space separators hang too, U+202F NARROW NO-BREAK SPACE among
    // them, before a separator.
    let narrow = lefts(&aligned("ab\u{202f}\n", 4.5, ltr, Align::Right));
    assert_eq!(narrow[0][..2], [2.5, 3.5]);
    // A line wider than the width aligns to the start.
    assert_eq!(
        lefts(&aligned("ab", 0.5, ltr, Align::Right)),
        [[0.0], [0.0]]
    );
}

#[test]
fn a_narrow_no_break_space_hangs_only_at_the_paragraph_level() {
    let ltr = Some(Direction::LeftToRight);
    // U+202F, of class CS and half an advance wide in Comic Mono, keeps
    // the level of the Hebrew around it, so after reordering it stands
    // left of א, not at the line's end: it does not hang, and the line's
    // glyphs lie inside its width.
    let text = "\u{5d0}\u{202f}\u{5d1}\u{5d2}";
    let layout = aligned(text, 1.5, ltr, Align::Right);
    assert_eq!(
        texts(&layout, text),
        ["\u{5d0}\u{202f}", "\u{5d1}", "\u{5d2}"]
    );
    assert_eq!(lefts(&layout)[0], [0.0, 0.5]);
    for line in layout.lines() {
        for glyph in layout.runs(line).iter().flat_map(|run| run.glyphs()) {
            let (left, right) = (glyph.x, glyph.x + glyph.advance);
            assert!(left >= 0.0 && right <= 1.5 * ADVANCE, "{left} {right}");
        }
    }
    // Content or not, it is white space, which the text a line limit
    // keeps does not end with before the ellipsis: "ab אב" and the
    // ellipsis, which stands for the text from U+202F, at byte 7.
    let text = "ab \u{5d0}\u{5d1}\u{202f}\u{5d2}\u{5d3}";
    let layout = limited(text, 7.0, ltr, Align::Start, Some(1));
    let line = &layout.lines()[0];
    let glyphs: Vec<Glyph> = layout
        .runs(line)
        .iter()
        .flat_map(|run| run.glyphs())
        .collect();
    assert!(layout.truncated());
    assert_eq!(glyphs.len(), 6);
    assert_eq!(glyphs.last().map(|glyph| glyph.cluster), Some(7));
    // After Latin it takes the paragraph's level, ends the line after
    // reordering, and hangs past the right edge.
    let text = "ab\u{202f}cd";
    let layout = aligned(text, 2.5, ltr, Align::Right);
    assert_eq!(texts(&layout, text), ["ab\u{202f}", "cd"]);
    assert_eq!(lefts(&layout)[0], [0.5, 1.5, 2.5]);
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

/// A text laid out in Comic Mono: its width in advances, base direction,
/// alignment, and line limit.
type Case = (&'static str, f32, Option<Direction>, Align, Option<usize>);

/// Layouts that hit-testing must invert: wrapped, bidi, justified,
/// centred, truncated, with separators and an empty last line. O(their
/// layouts).
fn hit_cases() -> Vec<(String, ParagraphLayout)> {
    let ltr = Some(Direction::LeftToRight);
    let cases: [Case; 10] = [
        ("ab cd ef", 3.5, ltr, Align::Start, None),
        (
            "ab \u{5d0}\u{5d1} cd",
            f32::INFINITY,
            None,
            Align::Start,
            None,
        ),
        (
            "\u{5d0}\u{5d1} ab 12 \u{5d2}",
            4.5,
            None,
            Align::Right,
            None,
        ),
        ("aa bb cc dd", 8.5, ltr, Align::Justify, None),
        ("e\u{301}x\ny\r\n", 10.0, ltr, Align::Center, None),
        ("", 5.0, None, Align::Start, None),
        (
            "abcdef",
            2.5,
            Some(Direction::RightToLeft),
            Align::End,
            None,
        ),
        ("aaa bbb ccc ddd eee", 8.0, ltr, Align::Center, Some(2)),
        (
            "\u{5d0}\u{5d1}\u{5d2} \u{5d3}\u{5d4}\u{5d5}",
            4.5,
            None,
            Align::Start,
            Some(1),
        ),
        ("ab \u{5d0}\u{5d1} cd ef", 6.5, ltr, Align::Justify, Some(1)),
    ];
    cases
        .into_iter()
        .map(|(text, chars, direction, align, max_lines)| {
            let layout = limited(text, chars, direction, align, max_lines);
            (text.to_string(), layout)
        })
        .collect()
}

/// The cursors of a line: its grapheme boundaries up to its separators,
/// its end upstream when a soft break ends it. O(n) for the text.
fn cursors(text: &str, line: &Line) -> Vec<Cursor> {
    let mut cursors: Vec<Cursor> = crate::unicode::segment::graphemes(text)
        .chain([text.len()])
        .filter(|&at| line.range.start <= at && at <= line.content_end)
        .filter(|&at| line.hard_break || at < line.range.end || line.range.is_empty())
        .map(|offset| Cursor {
            offset,
            affinity: Affinity::Downstream,
        })
        .collect();
    cursors.dedup();
    if !line.hard_break {
        cursors.push(Cursor {
            offset: line.range.end,
            affinity: Affinity::Upstream,
        });
    }
    cursors
}

#[test]
fn every_cluster_appears_once() {
    for (text, layout) in hit_cases() {
        let mut ranges: Vec<Range<usize>> = Vec::new();
        for line in layout.lines() {
            let starts: Vec<usize> = layout.clusters(line).map(|c| c.range().start).collect();
            for glyph in layout.runs(line).iter().flat_map(|run| run.glyphs()) {
                assert!(starts.contains(&glyph.cluster), "{text:?}");
            }
            ranges.extend(layout.clusters(line).map(|c| c.range()));
            // Clusters tile the line from left to right.
            let mut x = line.x;
            for cluster in layout.clusters(line) {
                assert!((cluster.placed.x - x).abs() < 1e-3, "{text:?}");
                x += cluster.placed.width;
            }
        }
        ranges.sort_by_key(|range| range.start);
        let mut at = 0;
        for range in ranges {
            assert_eq!(range.start, at, "{text:?}");
            at = range.end;
        }
        assert_eq!(at, text.len(), "{text:?}");
    }
}

#[test]
fn cursors_round_trip_through_carets() {
    for (text, layout) in hit_cases() {
        let unidirectional =
            !layout.truncated() && !text.chars().any(|c| ('\u{5d0}'..='\u{5ea}').contains(&c));
        for line in layout.lines() {
            for cursor in cursors(&text, line) {
                let caret = layout.caret(cursor);
                let p = caret.primary;
                assert!((line.top..=line.top + line.height()).contains(&p.top));
                let hit = layout.hit_test(p.x, p.top + p.height / 2.0);
                let again = layout.caret(hit);
                let xs = [Some(again.primary), again.secondary];
                assert!(
                    xs.iter().flatten().any(|c| (c.x - p.x).abs() < 1e-3),
                    "{text:?}: {cursor:?} at {} hits {hit:?} at {:?}",
                    p.x,
                    again
                );
                if unidirectional && line.level == 0 && layout.width() >= line.content_width() {
                    assert_eq!(hit, cursor, "{text:?}");
                }
            }
        }
    }
}

#[test]
fn points_hit_the_nearest_caret() {
    for (text, layout) in hit_cases() {
        for line in layout.lines() {
            let y = line.top + line.height() / 2.0;
            let stops: Vec<f32> = cursors(&text, line)
                .into_iter()
                .flat_map(|cursor| {
                    let caret = layout.caret(cursor);
                    [Some(caret.primary), caret.secondary]
                })
                .flatten()
                .map(|caret| caret.x)
                .collect();
            for step in 0..=40 {
                let x = line.x - ADVANCE + (line.width + 2.0 * ADVANCE) * step as f32 / 40.0;
                let caret = layout.caret(layout.hit_test(x, y));
                let found = [Some(caret.primary), caret.secondary]
                    .into_iter()
                    .flatten()
                    .map(|c| (c.x - x).abs())
                    .fold(f32::INFINITY, f32::min);
                let nearest = stops
                    .iter()
                    .map(|s| (s - x).abs())
                    .fold(f32::INFINITY, f32::min);
                assert!(
                    found <= nearest + 1e-3,
                    "{text:?} at {x}: {found} > {nearest}"
                );
            }
        }
    }
}

#[test]
fn carets_split_at_bidi_boundaries() {
    let text = "ab \u{5d0}\u{5d1}";
    let layout = directed(text, f32::INFINITY, None);
    let caret = |offset| {
        let caret = layout.caret(Cursor {
            offset,
            affinity: Affinity::Downstream,
        });
        let x = |c: CaretRect| (c.x / ADVANCE, c.rtl);
        (x(caret.primary), caret.secondary.map(x))
    };
    // Visually a, b, space, ב, א.
    assert_eq!(caret(0), ((0.0, false), None));
    assert_eq!(caret(3), ((3.0, false), Some((5.0, true))));
    assert_eq!(caret(5), ((4.0, true), None));
    assert_eq!(caret(7), ((5.0, false), Some((3.0, true))));
    // Hitting the right end lands before א, whose other caret is there.
    assert_eq!(layout.hit_test(5.0 * ADVANCE, 1.0).offset, 3);
}

#[test]
fn affinity_picks_the_line_at_a_soft_break() {
    let layout = mono("ab cd", 2.5);
    let at = |affinity| {
        let caret = layout.caret(Cursor {
            offset: 3,
            affinity,
        });
        (caret.primary.x / ADVANCE, caret.primary.top)
    };
    assert_eq!(at(Affinity::Downstream), (0.0, layout.lines()[1].top));
    assert_eq!(at(Affinity::Upstream), (3.0, 0.0));
    let past = layout.hit_test(10.0 * ADVANCE, 1.0);
    assert_eq!(
        past,
        Cursor {
            offset: 3,
            affinity: Affinity::Upstream
        }
    );
    // After a separator the cursor stays before it.
    let layout = mono("ab\ncd", f32::INFINITY);
    assert_eq!(layout.hit_test(10.0 * ADVANCE, 1.0).offset, 2);
    // Below the last line, the last line.
    assert_eq!(layout.hit_test(0.0, 1e6).offset, 3);
}

#[test]
fn a_line_limit_ends_the_last_line_with_an_ellipsis() {
    let [mono, ..] = faces();
    let ellipsis = mono.glyph('\u{2026}').unwrap_or(0);
    let ltr = Some(Direction::LeftToRight);
    // Each line's glyphs as (cluster, glyph), and the lines' ranges.
    let glyphs = |layout: &ParagraphLayout| -> Vec<Vec<(usize, u16)>> {
        let line = |line: &Line| {
            let glyphs = layout.runs(line).iter().flat_map(|run| run.glyphs());
            glyphs.map(|g| (g.cluster, g.id)).collect()
        };
        layout.lines().iter().map(line).collect()
    };
    let ranges = |layout: &ParagraphLayout| -> Vec<(usize, usize)> {
        layout
            .lines()
            .iter()
            .map(|l| (l.range.start, l.range.end))
            .collect()
    };
    let a = mono.glyph('a').unwrap();
    // "aaa bbb " over "ccc ddd": the ellipsis takes the space's place,
    // standing for the rest of the text.
    let text = "aaa bbb ccc ddd";
    let layout = limited(text, 8.0, ltr, Align::Start, Some(1));
    assert!(layout.truncated());
    assert_eq!(ranges(&layout), [(0, text.len())]);
    let line = &glyphs(&layout)[0];
    assert_eq!(line.len(), 8);
    assert_eq!(line[0], (0, a));
    assert_eq!(line[7], (7, ellipsis));
    // Later lines past the limit go; the last kept line takes what fits
    // with the ellipsis, even past its own break.
    let layout = limited("aa bbbbbb", 6.5, ltr, Align::Start, Some(1));
    assert_eq!(glyphs(&layout)[0].last(), Some(&(5, ellipsis)));
    let layout = limited(text, 8.0, ltr, Align::Start, Some(2));
    assert_eq!(ranges(&layout), [(0, 8), (8, text.len())]);
    assert!(!layout.truncated());
    // A grapheme boundary inside a word, when the word does not fit.
    let layout = limited("abcdef", 3.0, ltr, Align::Start, Some(1));
    assert_eq!(glyphs(&layout)[0].len(), 3);
    assert_eq!(glyphs(&layout)[0][2], (2, ellipsis));
    // A separator ends the visible text.
    let layout = limited("ab\ncd", f32::INFINITY, ltr, Align::Start, Some(1));
    assert_eq!(ranges(&layout), [(0, 5)]);
    assert_eq!(glyphs(&layout)[0][2], (2, ellipsis));
    // Nothing hidden, nothing to mark: the text fits, or only the empty
    // line after a final separator goes.
    assert!(!limited("abc", 10.0, ltr, Align::Start, Some(1)).truncated());
    let layout = limited("ab\n", 10.0, ltr, Align::Start, Some(1));
    assert!(!layout.truncated());
    assert_eq!(ranges(&layout), [(0, 3)]);
    // Without room for any cluster, the ellipsis alone.
    let layout = limited("abc", 0.5, ltr, Align::Start, Some(1));
    assert_eq!(glyphs(&layout), [vec![(0, ellipsis)]]);
    // Right to left, the ellipsis ends the line on the left.
    let text = "\u{5d0}\u{5d1}\u{5d2} \u{5d3}\u{5d4}\u{5d5}";
    let layout = limited(text, 4.5, None, Align::Start, Some(1));
    let clusters: Vec<usize> = glyphs(&layout)[0].iter().map(|g| g.0).collect();
    assert_eq!(clusters, [6, 4, 2, 0]);
    assert_eq!(glyphs(&layout)[0][0].1, ellipsis);
    assert_eq!(lefts(&layout)[0], [1.5, 2.5, 3.5, 4.5].map(|x| x - 1.0));
    // The ellipsis comes from the first face of the chain that has it.
    let [mono, _, neue, _] = faces();
    let text = "abc def";
    let spans = [StyleSpan {
        range: 0..text.len(),
        style: style(&[&mono, &neue], MONO),
    }];
    let one = NonZeroUsize::new(1);
    let layout = ParagraphLayout::new(
        &mut ShapeCache::new(),
        text,
        &spans,
        5.0 * ADVANCE,
        ltr,
        one,
        Align::Start,
    );
    let last = layout
        .runs(&layout.lines()[0])
        .last()
        .expect("an ellipsis run");
    assert!(last.face == neue && neue.glyph('\u{2026}').is_some());
    assert_eq!(
        last.glyphs().next().unwrap().id,
        neue.glyph('\u{2026}').unwrap()
    );
}

/// The grapheme boundaries of `text` (UAX #29), its end among them. O(n)
/// for its n bytes.
fn boundaries(text: &str) -> Vec<usize> {
    let ends = crate::unicode::segment::graphemes(text);
    ends.chain([text.len()]).collect()
}

#[test]
fn grapheme_clusters_stay_whole() {
    // Comic Mono draws a glyph per character, and the shaper parts the
    // conjunct of "ते" from its "स्"; Thai followed by a skin tone, which
    // UAX #14 allows a line to end between; a number sign that prepends to
    // the Latin letter after it, of another bidi level; and a mark whose
    // span is larger than its base's.
    let texts = [
        "\u{928}\u{92e}\u{938}\u{94d}\u{924}\u{947} \u{928}\u{92e}\u{938}\u{94d}\u{924}\u{947}",
        "\u{e01}\u{1f3fb}\u{e01}\u{1f3fb}",
        "\u{5d0}\u{600}a\u{5d1} \u{600}b",
        "ae\u{301}\u{302}e\u{301}",
    ];
    let [mono, _, neue, _] = faces();
    let mut checked = 0;
    for text in texts {
        let bounds = boundaries(text);
        // Odd spans take another size, so a span ends after each character.
        let spans: Vec<StyleSpan> = (text.char_indices().enumerate())
            .map(|(index, (at, c))| StyleSpan {
                range: at..at + c.len_utf8(),
                style: style(&[&mono, &neue], if index % 2 == 0 { 16.0 } else { 24.0 }),
            })
            .collect();
        let whole = StyleSpan {
            range: 0..text.len(),
            style: style(&[&mono, &neue], 16.0),
        };
        for spans in [&spans[..], std::slice::from_ref(&whole)] {
            for step in 0..60 {
                let width = step as f32 * 2.5;
                for max_lines in [None, NonZeroUsize::new(1), NonZeroUsize::new(2)] {
                    let layout = ParagraphLayout::new(
                        &mut ShapeCache::new(),
                        text,
                        spans,
                        width,
                        None,
                        max_lines,
                        Align::Start,
                    );
                    for line in layout.lines() {
                        assert!(
                            bounds.contains(&line.range.end),
                            "{text:?} {:?}",
                            line.range
                        );
                        for cluster in layout.clusters(line) {
                            let range = cluster.range();
                            assert!(bounds.contains(&range.start), "{text:?} {range:?}");
                            assert!(bounds.contains(&range.end), "{text:?} {range:?}");
                        }
                        for step in 0..=80 {
                            let hit = layout.hit_test(step as f32 * 2.0, line.baseline);
                            assert!(bounds.contains(&hit.offset), "{text:?} {hit:?}");
                            checked += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(checked > 10_000, "{checked}");
}

#[test]
fn every_size_gives_finite_positions() {
    let [mono, ..] = faces();
    let text = "ab \u{5d0}\u{5d1} cd ef\ngh";
    let sizes = [1e4, 65_535.0, 1e6, 1e30, 1e37, f32::MAX];
    let widths = [0.0, 1e6, f32::MAX, f32::INFINITY];
    let aligns = [Align::Start, Align::Center, Align::End, Align::Justify];
    for size in sizes {
        let spans = [StyleSpan {
            range: 0..text.len(),
            style: style(&[&mono], size),
        }];
        for width in widths {
            for align in aligns {
                for max_lines in [None, NonZeroUsize::new(2)] {
                    let layout = ParagraphLayout::new(
                        &mut ShapeCache::new(),
                        text,
                        &spans,
                        width,
                        None,
                        max_lines,
                        align,
                    );
                    let mut values = vec![layout.width(), layout.height()];
                    for line in layout.lines() {
                        values.extend([line.x, line.width, line.content_width()]);
                        values.extend([line.top, line.baseline, line.height()]);
                        for run in layout.runs(line) {
                            assert!(run.size <= 65_535.0);
                            values.extend(run.glyphs().flat_map(|g| [g.x, g.y, g.advance]));
                        }
                    }
                    for offset in 0..=text.len() {
                        let affinity = Affinity::Downstream;
                        values.push(layout.caret(Cursor { offset, affinity }).primary.x);
                    }
                    assert!(
                        values.iter().all(|value| value.is_finite()),
                        "{size} {width} {align:?}: {values:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn a_second_layout_takes_its_shaped_runs_from_the_cache() {
    // Two faces, two sizes, and two directions; Comic Neue kerns "-T", so
    // some lines cut a piece that is shaped again.
    let [mono, _, neue, _] = faces();
    let text = "x aa-Taa aa-Taa \u{5d0}\u{5d1} caf\u{e9}\nTo be-Together";
    let mut kerned = style(&[&neue], 40.0);
    kerned.features = vec![Feature::new(b"liga", 0)];
    kerned.language = "de".into();
    let spans = [
        StyleSpan {
            range: 0..9,
            style: kerned,
        },
        StyleSpan {
            range: 9..text.len(),
            style: style(&[&mono, &neue], 24.0),
        },
    ];
    let one = NonZeroUsize::new(1);
    // The glyphs of a layout's items and of its lines' pieces.
    fn runs(layout: &ParagraphLayout) -> Vec<&Arc<ShapedRun>> {
        let pieces = layout.segments.iter().map(|segment| &segment.shaped);
        let shaped = layout.shaped.iter().chain(pieces);
        shaped.filter_map(|shaped| shaped.run.as_ref()).collect()
    }
    let mut cache = ShapeCache::new();
    let mut reshaped = 0;
    for step in 1..60 {
        let width = step as f32 * 7.5;
        for (max_lines, align) in [(None, Align::Start), (one, Align::Justify)] {
            let layout = |cache: &mut ShapeCache| {
                ParagraphLayout::new(cache, text, &spans, width, None, max_lines, align)
            };
            let first = layout(&mut cache);
            let bytes = cache.bytes();
            let again = layout(&mut cache);
            assert_eq!(cache.bytes(), bytes, "{width}");
            assert!(!runs(&first).is_empty());
            assert_eq!(runs(&first).len(), runs(&again).len());
            for (a, b) in runs(&first).into_iter().zip(runs(&again)) {
                assert!(Arc::ptr_eq(a, b), "{width}: {a:?}");
            }
            // As a layout that shapes every run itself.
            let uncached = layout(&mut ShapeCache::new());
            assert!(again == uncached, "{width}");
            assert_eq!(runs(&again), runs(&uncached));
            let items = again.shaped.iter().filter_map(|shaped| shaped.run.as_ref());
            let items: Vec<*const ShapedRun> = items.map(Arc::as_ptr).collect();
            let runs = runs(&again).into_iter().map(Arc::as_ptr);
            reshaped += runs.filter(|run| !items.contains(run)).count();
        }
    }
    assert!(reshaped > 60, "{reshaped}");
}

/// A line: its range and the clusters of its glyphs.
type Drawn = (Range<usize>, Vec<usize>);

/// Each line of `layout`, and whether a line limit cut it. O(glyphs).
fn broken(layout: &ParagraphLayout) -> (Vec<Drawn>, bool) {
    let line = |line: &Line| {
        let glyphs = layout.runs(line).iter().flat_map(|run| run.glyphs());
        (line.range.clone(), glyphs.map(|g| g.cluster).collect())
    };
    (
        layout.lines().iter().map(line).collect(),
        layout.truncated(),
    )
}

#[test]
fn a_layout_keeps_its_lines_in_its_own_width() {
    // Comic Neue kerns "To", "AV", and "-T", so some lines cut pieces that
    // are shaped again, narrower or wider; and Hebrew in Comic Mono.
    let [mono, _, neue, _] = faces();
    let texts = [
        "Save file",
        "Hello world  ",
        "To be AV-To WAVE-Ta, To-day AVA",
        "ab \u{5d0}\u{5d1} cd \u{5d2}\u{5d3}\nef  gh",
        "To\tWAVE-To\t\u{5d0}\tab ",
        "To\u{ad}VA\u{ad}Ta hy\u{ad}phen\u{ad}ation \u{5d0}\u{5d1}\u{ad}\u{5d2} A\u{ad}",
    ];
    let mut cache = ShapeCache::new();
    let mut wrapped = 0;
    for text in texts {
        for step in 0..=24 {
            let size = 10.0 + step as f32 * 0.85;
            let spans = [StyleSpan {
                range: 0..text.len(),
                style: style(&[&neue, &mono], size),
            }];
            let widths = [f32::INFINITY, 1.0, 2.0, 3.1, 4.7, 7.3, 11.9];
            for width in widths.map(|ems| ems * size) {
                for max_lines in [None, NonZeroUsize::new(1), NonZeroUsize::new(2)] {
                    for align in [Align::Start, Align::Justify] {
                        let mut lay = |width| {
                            ParagraphLayout::new(
                                &mut cache, text, &spans, width, None, max_lines, align,
                            )
                        };
                        let mut layout = lay(width);
                        let contents = layout.lines().iter().map(Line::content_width);
                        let widest = contents.fold(0.0, f32::max);
                        if width.is_infinite() {
                            assert_eq!(layout.width(), widest);
                        }
                        // A cluster wider than the width overflows it.
                        if widest > width {
                            continue;
                        }
                        let again = lay(widest);
                        assert_eq!(
                            broken(&again),
                            broken(&layout),
                            "{text:?} at {size} in {width}, then {widest}"
                        );
                        wrapped += usize::from(again.lines().len() > 2);
                        layout.rebreak(&mut cache, widest, max_lines, align);
                        assert!(layout == again);
                    }
                }
            }
        }
    }
    assert!(wrapped > 100, "{wrapped}");
}

#[test]
fn tabs_advance_to_the_next_stop() {
    let ltr = Some(Direction::LeftToRight);
    // Each glyph's cluster and left edge in advances: a tab draws none.
    let glyphs = |layout: &ParagraphLayout| -> Vec<Vec<(usize, f32)>> {
        let line = |line: &Line| {
            let glyphs = layout.runs(line).iter().flat_map(|run| run.glyphs());
            glyphs.map(|g| (g.cluster, g.x / ADVANCE)).collect()
        };
        layout.lines().iter().map(line).collect()
    };
    let one = |text: &str| glyphs(&mono(text, f32::INFINITY)).remove(0);
    // The stops lie eight spaces apart.
    assert_eq!(one("a\tb"), [(0, 0.0), (2, 8.0)]);
    assert_eq!(one("\ta\tb"), [(1, 8.0), (3, 16.0)]);
    assert_eq!(one("\t\ta"), [(2, 16.0)]);
    assert_eq!(one("abcdefg\th")[7], (8, 8.0));
    assert_eq!(one("abcdefgh\ti")[8], (9, 16.0));
    // A stop less than half a "0" away is passed over: after 7,75
    // advances the next is the second.
    let [mono_face, ..] = faces();
    let text = "abcdefgh\ti";
    let span = |range, size| StyleSpan {
        range,
        style: style(&[&mono_face], size),
    };
    let spans = [span(0..7, MONO), span(7..8, 0.75 * MONO), span(8..10, MONO)];
    let layout = |width: f32, max_lines, align| {
        let mut cache = ShapeCache::new();
        ParagraphLayout::new(&mut cache, text, &spans, width, ltr, max_lines, align)
    };
    let whole = layout(f32::INFINITY, None, Align::Start);
    assert_eq!(glyphs(&whole)[0][8], (9, 16.0));
    // The first span that holds text gives them, between empty ones.
    let spans = [span(0..0, 1.0), span(0..2, MONO), span(2..2, 1.0)];
    let cache = &mut ShapeCache::new();
    let among = ParagraphLayout::new(cache, "\ta", &spans, f32::INFINITY, ltr, None, Align::Start);
    assert_eq!(glyphs(&among), [[(1, 8.0)]]);
    // A line wraps after a tab, which hangs, and a new line counts from its
    // own start.
    let text = "a\tb\tc";
    let wrapped = mono(text, 8.9);
    assert_eq!(texts(&wrapped, text), ["a\t", "b\t", "c"]);
    assert_eq!(wrapped.lines()[0].content_width(), ADVANCE);
    assert_eq!(texts(&mono(text, 9.0), text), ["a\tb\t", "c"]);
    assert_eq!(texts(&mono(text, 17.0), text), [text]);
    assert_eq!(
        texts(&mono("ab\tcdefg", 9.5), "ab\tcdefg"),
        ["ab\t", "cdefg"]
    );
    // No opportunity: the tab's advance counts in the emergency break.
    let text = "\u{a0}\tbcde";
    assert_eq!(texts(&mono(text, 3.0), text), ["\u{a0}\t", "bcd", "e"]);
    // Right to left the stops count from the right.
    let text = "\u{5d0}\t\u{5d1}";
    let layout = aligned(text, 20.0, None, Align::Start);
    assert_eq!(glyphs(&layout), [[(3, 11.0), (0, 19.0)]]);
    // The ellipsis follows a tab at its stop.
    let text = "a\tbcdef";
    let layout = limited(text, 11.0, ltr, Align::Start, Some(1));
    assert!(layout.truncated());
    let clusters = [(0, 0.0), (2, 8.0), (3, 9.0), (4, 10.0)];
    assert_eq!(glyphs(&layout), [clusters]);
    let layout = limited(text, 8.5, ltr, Align::Start, Some(1));
    assert_eq!(glyphs(&layout), [[(0, 0.0), (1, 1.0)]]);
    // Justification widens only what follows the last tab.
    let text = "a b\tc d e";
    let layout = aligned(text, 12.0, ltr, Align::Justify);
    assert_eq!(texts(&layout, text), ["a b\tc d ", "e"]);
    let justified = [(0, 0.0), (1, 1.0), (2, 2.0), (4, 8.0), (5, 9.0), (6, 11.0)];
    assert_eq!(glyphs(&layout)[0][..6], justified);
    // A tab has a run without glyphs, in its span, over its advance, so a
    // decoration runs on over it.
    let runs = |text: &str, span: Range<usize>| -> Vec<(usize, usize, f32, f32)> {
        let spans = [0..span.start, span.clone(), span.end..text.len()];
        let spans = spans.map(|range| StyleSpan {
            range,
            style: style(&[&mono_face], MONO),
        });
        let cache = &mut ShapeCache::new();
        let layout = ParagraphLayout::new(cache, text, &spans, 1e4, None, None, Align::Start);
        let runs = layout.runs(&layout.lines()[0]).iter();
        runs.map(|run| {
            let [x, width] = [run.x(), run.width()].map(|px| px / ADVANCE);
            (run.span, run.len(), x, width)
        })
        .collect()
    };
    let expected = [(0, 1, 0.0, 1.0), (1, 0, 1.0, 7.0), (2, 2, 8.0, 2.0)];
    assert_eq!(runs("a\tbc", 1..2), expected);
    let left = 1e4 / ADVANCE;
    let expected = [
        (2, 2, left - 10.0, 2.0),
        (1, 0, left - 8.0, 7.0),
        (0, 1, left - 1.0, 1.0),
    ];
    let hebrew = runs("\u{5d0}\t\u{5d1}\u{5d2}", 2..3);
    for (run, expected) in hebrew.iter().zip(expected) {
        assert_eq!((run.0, run.1), (expected.0, expected.1));
        assert!((run.2 - expected.2).abs() < 1e-3 && (run.3 - expected.3).abs() < 1e-3);
    }
    assert_eq!(hebrew.len(), 3);
    // Carets stand on either side of a tab, and points inside it hit the
    // nearer.
    let layout = mono("a\tb", f32::INFINITY);
    let caret = |offset| {
        let affinity = Affinity::Downstream;
        layout.caret(Cursor { offset, affinity }).primary.x / ADVANCE
    };
    assert_eq!([caret(1), caret(2)], [1.0, 8.0]);
    assert_eq!(layout.hit_test(4.4 * ADVANCE, 1.0).offset, 1);
    assert_eq!(layout.hit_test(4.6 * ADVANCE, 1.0).offset, 2);
}
