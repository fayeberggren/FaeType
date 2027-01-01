//! Paragraph layout with the bundled Comic Mono, whose glyphs all
//! advance 1.116 of 2.048 units, 69,75 px at 128 px, and Comic Neue, which
//! kerns.

use std::fmt::Debug;

use super::shaped::is_break;
use super::*;
use crate::face::FaceInstance;
use crate::shape::{ShapeCache, is_default_ignorable};
use crate::tables::base::{Baseline, Baselines};
use crate::test_fonts;
use crate::unicode::bidi::{self, Paragraph as Bidi};
use crate::unicode::props::{self, Script};

mod vertical;

use vertical::MODES;

/// A size and Comic Mono's advance at it.
const MONO: f32 = 128.0;
const ADVANCE: f32 = 69.75;

fn faces() -> [FaceInstance; 4] {
    test_fonts::bundled().map(|face| FaceInstance::new(face, &[]))
}

fn style(faces: &[&FaceInstance], size: f32) -> Style {
    let faces = faces.iter().map(|&face| face.clone()).collect();
    Style::new(Faces::Chain(faces), size)
}

/// The lines of `layout`, its first, and that one's glyph runs.
fn lines(layout: &ParagraphLayout) -> Vec<Line<'_>> {
    layout.lines().collect()
}

fn first(layout: &ParagraphLayout) -> Line<'_> {
    layout.lines().next().expect("a line")
}

fn first_runs(layout: &ParagraphLayout) -> Vec<GlyphRun<'_>> {
    first(layout).runs().collect()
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

/// Lines at most `max_width` pixels wide.
fn wide(max_width: f32) -> ParagraphStyle {
    ParagraphStyle {
        max_width,
        ..ParagraphStyle::default()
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
    let how = ParagraphStyle {
        direction,
        max_width: chars * ADVANCE,
        max_lines: max_lines.and_then(NonZeroUsize::new),
        align,
        ..ParagraphStyle::default()
    };
    in_mono(text, &how)
}

/// `text` in Comic Mono, laid out by `how`.
fn in_mono(text: &str, how: &ParagraphStyle) -> ParagraphLayout {
    let [mono, ..] = faces();
    let spans = [StyleSpan {
        range: 0..text.len(),
        style: style(&[&mono], MONO),
    }];
    ParagraphLayout::new(&mut ShapeCache::new(), text, &spans, how)
}

/// The left edge of each glyph of each line, in advances. O(glyphs).
fn lefts(layout: &ParagraphLayout) -> Vec<Vec<f32>> {
    let lefts = |line: Line| {
        let glyphs = line.runs().flat_map(|run| run.glyphs());
        glyphs.map(|glyph| glyph.x / ADVANCE).collect()
    };
    layout.lines().map(lefts).collect()
}

/// The text of each line's glyphs from left to right, a character per
/// glyph's cluster: Comic Mono draws Hebrew as `.notdef`, one glyph per
/// character. O(glyphs).
fn visual(layout: &ParagraphLayout, text: &str) -> Vec<String> {
    let cluster = |at: usize| text[at..].chars().next().expect("a cluster");
    layout
        .lines()
        .map(|line| {
            let glyphs = line.runs().flat_map(|run| run.glyphs());
            glyphs.map(|glyph| cluster(glyph.cluster)).collect()
        })
        .collect()
}

/// The text of each line. O(lines).
fn texts<'a>(layout: &ParagraphLayout, text: &'a str) -> Vec<&'a str> {
    layout
        .lines()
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
    assert!(layout.lines().all(|line| line.hard_break));
    // A separator advances nothing.
    assert_eq!(first(&layout).width, 2.0 * ADVANCE);
    let text = "ab\n";
    assert_eq!(texts(&mono(text, 10.0), text), ["ab\n", ""]);
    assert_eq!(texts(&mono("", 10.0), ""), [""]);
    // A mark after a line tabulation, which UAX #14 breaks after, starts
    // the next line rather than joining its cluster.
    let text = "a\u{b}\u{308}b";
    assert_eq!(texts(&mono(text, 10.0), text), ["a\u{b}", "\u{308}b"]);
    let layout = mono("ab cd", 2.5);
    assert_eq!(
        layout.lines().map(|l| l.hard_break).collect::<Vec<_>>(),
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
    let expected = ["ab ", "cd\u{ad}ef ", "gh\u{ad}\u{301}ij\u{ad} ", "kl\u{ad}"];
    let layout = mono(text, 6.0);
    assert_eq!(texts(&layout, text), expected);
    assert_eq!(lines(&layout)[1].content_width(), 4.0 * ADVANCE);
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
    let [first, second] = &lines(&layout)[..] else {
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
    let glyphs: Vec<(f32, f32, usize)> = first_runs(&layout)[0]
        .glyphs()
        .map(|g| (g.x, g.y, g.cluster))
        .collect();
    let b = first.baseline;
    let a = ADVANCE;
    assert_eq!(glyphs, [(0.0, b, 0), (a, b, 1), (2.0 * a, b, 2)]);
    assert_eq!(first.width, 3.0 * a);
    let second_glyph = second.runs().next().unwrap().glyphs().next().unwrap();
    assert_eq!(second_glyph.y, second.baseline);
}

#[test]
fn thai_breaks_between_words() {
    let word = "\u{e2a}\u{e27}\u{e31}\u{e2a}\u{e14}\u{e35}";
    let text = format!("{word}\u{e04}\u{e23}\u{e31}\u{e1a}");
    let width = first(&mono(word, f32::INFINITY)).width / ADVANCE;
    assert_eq!(
        texts(&mono(&text, width + 0.1), &text),
        [word, &text[word.len()..]]
    );
}

#[test]
fn thai_and_lao_repetition_signs_do_not_start_a_line() {
    for (before, repeated) in [("ก ", "ต่าง ๆ"), ("ກ ", "ຕ່າງ ໆ")] {
        let text = format!("{before}{repeated}");
        // Wide enough for the first word and the repeated word without its
        // repetition sign, so breaking at the space before the sign would
        // put the sign at the start of line 2.
        let prefix = &text[..text.len() - 4];
        let width = first(&mono(prefix, f32::INFINITY)).width / ADVANCE;
        let lines = texts(&mono(&text, width + 0.1), &text);
        assert_eq!(lines, [before, repeated], "{text:?}");
    }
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
        &ParagraphStyle::default(),
    );
    let runs = first_runs(&layout);
    let faces: Vec<(bool, Vec<usize>)> = runs
        .iter()
        .map(|run| (*run.face == neue, run.glyphs().map(|g| g.cluster).collect()))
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
    assert!((ends.iter().sum::<f32>() - first(&layout).width).abs() < 1e-3);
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
    let layout = ParagraphLayout::new(&mut ShapeCache::new(), text, &spans, &wide(6.5 * ADVANCE));
    assert_eq!(texts(&layout, text), ["abcd ", "ef"]);
    let first = &first(&layout);
    assert_eq!(first.ascent, 2.0 * 1630.0 * MONO / 2048.0);
    let runs: Vec<GlyphRun> = first.runs().collect();
    let sizes: Vec<(f32, f32)> = runs.iter().map(|r| (r.size, r.style.size)).collect();
    assert_eq!(sizes, [(MONO, MONO), (2.0 * MONO, 2.0 * MONO)]);
    assert_eq!(lefts(&layout)[0], [0.0, 1.0, 2.0, 4.0, 6.0]);
    let mut glyphs = runs.iter().flat_map(|run| run.glyphs());
    assert!(glyphs.all(|g| g.y == first.baseline));
}

#[test]
fn a_run_tells_the_script_of_its_text() {
    let mono = faces()[0].clone();
    let text = "ab 1, αβ 2 \u{e000}";
    let span = StyleSpan {
        range: 0..text.len(),
        style: style(&[&mono], MONO),
    };
    let cache = &mut ShapeCache::new();
    let layout = ParagraphLayout::new(cache, text, &[span], &ParagraphStyle::default());
    let scripts: Vec<_> = first(&layout).runs().map(|run| run.script).collect();
    // What all scripts use takes that of the letters before it.
    assert_eq!(scripts, [Script::Latin, Script::Greek]);
}

#[test]
fn a_cluster_of_thousands_of_glyphs_is_as_wide_as_they_are() {
    // Leading Hangul consonants are one grapheme cluster, however many.
    let text = "\u{1100}".repeat(10_000);
    let span = StyleSpan {
        range: 0..text.len(),
        style: style(&[&faces()[0]], 9.7),
    };
    let cache = &mut ShapeCache::new();
    let layout = ParagraphLayout::new(cache, &text, &[span], &ParagraphStyle::default());
    let line = first(&layout);
    let glyphs: Vec<Glyph> = line.runs().flat_map(|run| run.glyphs()).collect();
    assert_eq!(glyphs.len(), 10_000);
    let sum: f64 = glyphs.iter().map(|glyph| f64::from(glyph.advance)).sum();
    assert!((f64::from(line.width) - sum).abs() < 0.01, "{sum}");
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
fn glyph_ys(layout: &ParagraphLayout) -> (Vec<f32>, Line<'_>) {
    let runs = first_runs(layout);
    let ys = runs.iter().flat_map(|r| r.glyphs()).map(|g| g.y).collect();
    (ys, first(layout))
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
        &ParagraphStyle::default(),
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
        &ParagraphStyle::default(),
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
        &ParagraphStyle::default(),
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
    ParagraphLayout::new(&mut ShapeCache::new(), text, &spans, &wide(width))
}

#[test]
fn unsafe_breaks_reshape_both_pieces() {
    // Comic Neue kerns "-T": the hyphen advances 342 before T and 402
    // alone, so a break after it is unsafe and reshapes both pieces.
    let text = "x aa-Taa";
    let whole = neue(text, f32::INFINITY);
    let glyphs: Vec<Glyph> = first_runs(&whole)[0].glyphs().collect();
    assert_eq!(glyphs[4].advance, 342.0);
    let before: f32 = glyphs[..4].iter().map(|g| g.advance).sum();
    let advances = |layout: &ParagraphLayout| -> Vec<Vec<f32>> {
        let advances = |line: Line| {
            let run = line.runs().next().expect("a run");
            run.glyphs().map(|g| g.advance).collect()
        };
        layout.lines().map(advances).collect()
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
    ligature_face_of(500, characters, whole, caret)
}

/// The same with a ligature that advances `advance` thousandths of an em.
fn ligature_face_of(
    advance: u16,
    characters: &[char],
    whole: &[u16],
    caret: Option<u16>,
) -> FaceInstance {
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
    let mut hmtx = [500, 0].repeat(characters.len() + 1);
    hmtx.extend([advance, 0]);
    let mut tables = vec![
        (b"cmap", cmap(&groups)),
        (b"GSUB", bytes(&gsub)),
        (b"hmtx", bytes(&hmtx)),
    ];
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
    ParagraphLayout::new(
        cache,
        text,
        &spans,
        &ParagraphStyle {
            max_width: width,
            max_lines,
            ..ParagraphStyle::default()
        },
    )
}

/// Each line's glyphs, with their left edges. O(glyphs).
fn placed(layout: &ParagraphLayout) -> Vec<Vec<(u16, f32)>> {
    let line = |line: Line| {
        let glyphs = line.runs().flat_map(|run| run.glyphs());
        glyphs.map(|glyph| (glyph.id, glyph.x)).collect()
    };
    layout.lines().map(line).collect()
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
fn a_separator_behind_a_hidden_character_draws_nothing() {
    // The face has no space to hide a character with, so shaping deletes it, and
    // right to left the separator's glyph takes its cluster.
    let face = ligature_face(&['\u{5d0}'], &[1; 60], None);
    for hidden in ["", "\u{200f}", "\u{200f}\u{ad}"] {
        let text = format!("\u{5d0}{hidden}\n\u{5d0}");
        let layout = small(&text, &face, 100.0, None);
        let ids = placed(&layout).concat().into_iter().map(|(id, _)| id);
        assert!(ids.eq([1, 1]), "{text:?}");
        assert!(layout.lines().all(|line| line.width == 5.0));
    }
}

#[test]
fn a_space_behind_a_hidden_character_hangs_and_widens() {
    let face = ligature_face(&['\u{5d0}'], &[1; 60], None);
    for hidden in ["", "\u{200f}", "\u{200f}\u{ad}"] {
        let text = format!("\u{5d0}{hidden} \u{5d0} \u{5d0}");
        let widths = |max_width, align| -> Vec<f32> {
            let spans = [StyleSpan {
                range: 0..text.len(),
                style: style(&[&face], 10.0),
            }];
            let flow = ParagraphStyle {
                max_width,
                align,
                ..ParagraphStyle::default()
            };
            let layout = ParagraphLayout::new(&mut ShapeCache::new(), &text, &spans, &flow);
            layout.lines().map(|line| line.content_width()).collect()
        };
        assert_eq!(widths(5.0, Align::Start), [5.0; 3], "{text:?}");
        assert_eq!(widths(17.0, Align::Justify), [17.0, 5.0], "{text:?}");
    }
}

#[test]
fn a_long_ligature_run_breaks_within_its_width() {
    // Sixty letters draw as one as wide as each; breaking every line keeps
    // every line within the given width without overflowing.
    let face = ligature_face(&['a'], &[1; 60], None);
    let layout = small(&"a".repeat(2400), &face, 39.0, None);
    assert!(layout.line_count() > 1);
    for line in layout.lines() {
        assert!(line.width <= 39.0, "{}", line.width);
        assert!(line.content_width() >= line.width);
    }
}

#[test]
fn an_ellipsis_stands_for_text() {
    // Fifty letters draw as one as wide as eight, capped at two lines of 40 px:
    // the second line fits what remains with an ellipsis and marks truncation.
    let face = ligature_face_of(4100, &['a'], &[1; 50], None);
    let layout = small(&"a".repeat(50), &face, 40.0, Some(2));
    assert_eq!(layout.line_count(), 2);
    assert!(layout.truncated());
    for line in layout.lines() {
        assert!(line.width <= 40.0, "{}", line.width);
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
        let parted = ParagraphLayout::new(
            cache,
            text,
            &spans,
            &ParagraphStyle {
                max_width: 99.0,
                align: Align::Left,
                ..ParagraphStyle::default()
            },
        );
        assert_eq!(placed(&parted), placed(&layout));
        let second = |run: &GlyphRun| run.style.color == [1.0; 4];
        let runs = first(&parted).runs();
        let runs: Vec<(bool, f32, f32)> = runs.map(|r| (second(&r), r.x(), r.width())).collect();
        assert_eq!(runs, [(true, 0.0, 5.0), (false, 5.0, 5.0)]);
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
        ParagraphLayout::new(cache, text, &spans, &ParagraphStyle::default())
    };
    let whole = lay("1/\u{ad}2");
    let caret = |offset| {
        let affinity = Affinity::Downstream;
        whole.caret(Cursor { offset, affinity }).primary.x
    };
    let thirds = [0, 1, 2, 4, 5].map(|at| (caret(at) / caret(5) * 3e3).round() / 1e3);
    assert_eq!(thirds, [0.0, 1.0, 2.0, 2.0, 3.0]);
    assert_eq!(whole.width(), lay("1/2").width());
    // Where not even one character fits, a hidden one stays with it.
    let mut narrow = whole.clone();
    narrow.rebreak(&mut ShapeCache::new(), 0.0, None, Align::Start);
    assert_eq!(texts(&narrow, "1/\u{ad}2"), ["1", "/\u{ad}", "2"]);
}

#[test]
fn a_ligature_begins_at_its_first_character_that_shows() {
    // One glyph, 5, for a mark that shaping hides and an ideograph, after
    // another.
    let face = ligature_face(&['\u{2069}', '\u{4e00}', '\u{4e8c}', 'b'], &[1, 3], None);
    let text = "\u{4e00}\u{2069}\u{4e8c} bbbb";
    let lay = |letter_spacing, align| {
        let mut style = style(&[&face], 10.0);
        style.letter_spacing = letter_spacing;
        style.features = vec![Feature::new(b"liga", 1)];
        let spans = [StyleSpan {
            range: 0..text.len(),
            style,
        }];
        let how = ParagraphStyle {
            align,
            ..wide(18.0)
        };
        ParagraphLayout::new(&mut ShapeCache::new(), text, &spans, &how)
    };
    // Letter spacing and justification go before it.
    for (layout, at) in [
        (lay(2.0, Align::Left), 7.0),
        (lay(0.0, Align::Justify), 13.0),
    ] {
        let glyphs = first(&layout).runs().flat_map(|run| run.glyphs());
        let glyphs: Vec<_> = glyphs.map(|its| (its.id, its.cluster, its.x)).collect();
        assert_eq!(glyphs[..2], [(2, 0, 0.0), (5, 6, at)]);
    }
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
            &ParagraphStyle::default(),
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
                    &ParagraphStyle {
                        max_width: width,
                        max_lines,
                        align,
                        ..ParagraphStyle::default()
                    },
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
            &ParagraphStyle::default(),
        )
    };
    let whole = layout(&[span(0..6, black, false)]);
    let glyphs = |layout: &ParagraphLayout| -> Vec<(u16, f32, usize)> {
        let runs = first_runs(layout);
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
    let looks = |run: &GlyphRun| (run.style.color, run.style.decoration.underline);
    let split = first_runs(&split);
    let runs: Vec<_> = split.iter().map(|run| (looks(run), run.len())).collect();
    let looks = [((black, false), 3), ((red, false), 1), ((red, true), 2)];
    assert_eq!(runs, looks);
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
            &ParagraphStyle {
                max_width: width,
                max_lines: lines,
                ..ParagraphStyle::default()
            },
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
    let runs = first_runs(&truncated);
    let painted: Vec<Color> = runs.iter().map(|run| run.style.color).collect();
    assert_eq!(painted, [black, red, black]);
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
        &ParagraphStyle::default(),
    );
    let clusters = |run: &GlyphRun| run.glyphs().map(|g| g.cluster).collect();
    let runs: Vec<(Color, Vec<usize>)> = first_runs(&hebrew)
        .iter()
        .map(|run| (run.style.color, clusters(run)))
        .collect();
    assert_eq!(runs, [(red, vec![4, 2]), (black, vec![0])]);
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
        &ParagraphStyle {
            max_width: width,
            align: Align::Justify,
            ..ParagraphStyle::default()
        },
    );
    assert_eq!(texts(&layout, text), ["ab \u{e9} cd ", "ef"]);
    let line = &first(&layout);
    assert_eq!(line.runs().count(), 3);
    let glyphs: Vec<Glyph> = line.runs().flat_map(|run| run.glyphs()).collect();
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
            let bidi = Bidi::new(text, base);
            for step in 3..24 {
                let layout = directed(text, step as f32 / 2.0, direction);
                for line in layout.lines() {
                    let levels = bidi.line_runs(text, line.range.clone());
                    for run in line.runs() {
                        for glyph in run.glyphs() {
                            let want = levels.iter().find(|run| glyph.cluster < run.0);
                            let level = want.map(|run| run.1);
                            assert_eq!(Some(run.level), level, "{text:?} {direction:?} {step}");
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
            let xs: Vec<f32> = line.runs().flat_map(|r| r.glyphs()).map(|g| g.x).collect();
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
    assert_eq!(first(&layout).level, 1);
    let layout = check("abc", rtl, inf, &["abc"]);
    assert_eq!(first(&layout).level, 1);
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
    let levels: Vec<u8> = layout.lines().map(|l| l.level).collect();
    assert_eq!(levels, [1, 0]);
}

#[test]
fn right_to_left_runs_mirror_their_brackets() {
    let [mono, ..] = faces();
    let text = "\u{5d0}(\u{5d1})";
    let layout = directed(text, f32::INFINITY, None);
    let run = &first_runs(&layout)[0];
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
        for glyph in line.runs().flat_map(|run| run.glyphs()) {
            let (left, right) = (glyph.x, glyph.x + glyph.advance);
            assert!(left >= 0.0 && right <= 1.5 * ADVANCE, "{left} {right}");
        }
    }
    // Content or not, it is white space, which the text a line limit
    // keeps does not end with before the ellipsis: "ab אב" and the
    // ellipsis, which stands for the text from U+202F, at byte 7.
    let text = "ab \u{5d0}\u{5d1}\u{202f}\u{5d2}\u{5d3}";
    let layout = limited(text, 7.0, ltr, Align::Start, Some(1));
    let line = &first(&layout);
    let glyphs: Vec<Glyph> = line.runs().flat_map(|run| run.glyphs()).collect();
    assert!(layout.truncated());
    assert_eq!(glyphs.len(), 6);
    assert_eq!(glyphs.last().map(|glyph| glyph.cluster), Some(7));
    // After Latin it takes the paragraph's level, ends the line after
    // reordering, and hangs past the right edge.
    let text = "ab\u{202f}cd";
    let layout = aligned(text, 2.5, ltr, Align::Right);
    assert_eq!(texts(&layout, text), ["ab\u{202f}", "cd"]);
    assert_eq!(lefts(&layout)[0], [0.5, 1.5, 2.5]);
    // Under LRO, U+202F is off the paragraph's base level and does not hang.
    let text = "\u{202d}ab\u{202f}cd";
    for align in [Align::Justify, Align::Start] {
        let layout = aligned(text, 2.0, ltr, align);
        for line in layout.lines() {
            assert!(
                line.content_width() <= 2.0 * ADVANCE,
                "{align:?}: {} > {}",
                line.content_width(),
                2.0 * ADVANCE
            );
        }
    }
}

#[test]
fn soft_broken_lines_justify() {
    let ltr = Some(Direction::LeftToRight);
    // Inter-word: the half advance left goes to the two spaces.
    let layout = aligned("aa bb cc dd", 8.5, ltr, Align::Justify);
    let lines = lefts(&layout);
    assert_eq!(lines[0], [0.0, 1.0, 2.0, 3.25, 4.25, 5.25, 6.5, 7.5, 8.5]);
    assert_eq!(first(&layout).content_width(), 8.5 * ADVANCE);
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

/// `text` in Comic Mono, laid out by `how`, in two colours that meet at `cut`.
fn coloured(text: &str, cut: usize, how: &ParagraphStyle) -> ParagraphLayout {
    let [mono, ..] = faces();
    let mut other = style(&[&mono], MONO);
    other.color = [1.0; 4];
    let styles = [(0..cut, style(&[&mono], MONO)), (cut..text.len(), other)];
    let spans = styles.map(|(range, style)| StyleSpan { range, style });
    ParagraphLayout::new(&mut ShapeCache::new(), text, &spans, how)
}

/// The places from left to right of the letters and spaces of `text`, justified
/// in lines 4,5 advances wide, in two colours that meet at `cut`.
fn justified_places(text: &str, cut: usize, direction: Direction) -> Vec<(f32, f32)> {
    let is_hidden = |c: char| is_default_ignorable(u32::from(c));
    let flow = ParagraphStyle {
        direction: Some(direction),
        align: Align::Justify,
        ..wide(4.5 * ADVANCE)
    };
    let layout = coloured(text, cut, &flow);
    let shows = |glyph: &Glyph| !text[glyph.cluster..].starts_with(is_hidden);
    let glyphs = layout.lines().flat_map(|line| line.runs());
    let shown = glyphs.flat_map(|run| run.glyphs()).filter(shows);
    shown.map(|glyph| (glyph.x, glyph.y)).collect()
}

#[test]
fn justification_passes_over_hidden_characters() {
    let places = |text: &str, cut| justified_places(text, cut, Direction::LeftToRight);
    let near = |(a, b): (&(f32, f32), &(f32, f32))| (a.0 - b.0).abs() < 1e-3 && a.1 == b.1;
    let han = "\u{4e00}\u{4e8c}\u{4e09}\u{56db}\u{4e94}\u{516d}\u{4e03}\u{516b}\u{4e5d}";
    let spaced = "\u{4e00}\u{4e8c}\u{4e09}\u{56db} \u{4e94}\u{516d}\u{4e03}\u{516b}\u{4e5d}";
    let hidden = ["\u{200e}", "\u{200b}", "\u{2067}", "\u{200e}\u{200b}"];
    // The isolate turns a space around, and beside Latin letters U+200B gives
    // breaks of its own.
    let (mark, unturned) = (&hidden[..1], [hidden[0], hidden[1], hidden[3]]);
    for (text, hidden) in [
        (han, &hidden[..]),
        (spaced, &unturned),
        ("a b c d e f", mark),
        ("a b  c d  e f", mark),
    ] {
        let plain = places(text, 0);
        assert!(plain[2].0 > 2.1 * ADVANCE, "{plain:?}");
        let check = |at: usize, hidden: &str| {
            let text = [&text[..at], hidden, &text[at..]].concat();
            for (cut, _) in text.char_indices() {
                let found = places(&text, cut);
                let same = found.len() == plain.len() && found.iter().zip(&plain).all(near);
                assert!(same, "{text:?} cut at {cut}: {found:?}, not {plain:?}");
            }
        };
        for hidden in hidden {
            text.char_indices().for_each(|(at, _)| check(at, hidden));
            check(text.len(), hidden);
        }
    }
}

#[test]
fn justification_passes_over_hidden_characters_where_the_direction_changes() {
    let (ltr, rtl) = (Direction::LeftToRight, Direction::RightToLeft);
    // The mark has the direction of what follows it.
    for (direction, before, mark, after) in [
        (
            rtl,
            "\u{5d0}\u{4e00}\u{4e8c}",
            "\u{200f}",
            "\u{5d1}\u{4e09}",
        ),
        (
            ltr,
            "\u{4e00}\u{5d0}\u{5d1}",
            "\u{200e}",
            "\u{4e8c}\u{4e09}",
        ),
    ] {
        let plain = justified_places(&[before, after].concat(), 0, direction);
        for mark in [mark.to_owned(), mark.repeat(2)] {
            let text = [before, &mark, after].concat();
            for (cut, _) in text.char_indices() {
                let found = justified_places(&text, cut, direction);
                assert_eq!(found, plain, "{text:?} cut at {cut}");
            }
        }
    }
}

/// How far justification moves each letter and ideograph of `line` from left to
/// right, laid out by `how` in two colours that meet at `cut`, where a word that
/// needs the next line leaves it `room`.
fn moved(line: &str, cut: usize, room: f32, how: &ParagraphStyle) -> Vec<f32> {
    let blank = |c: char| c.is_whitespace() || is_default_ignorable(u32::from(c));
    let text = [line, " ", &"m".repeat(40)].concat();
    let max_width = first(&coloured(line, 0, how)).content_width() + room;
    let [plain, justified] = [Align::Left, Align::Justify].map(|align| {
        let layout = coloured(
            &text,
            cut,
            &ParagraphStyle {
                max_width,
                align,
                ..*how
            },
        );
        let laid = first(&layout);
        assert_eq!(laid.range.end, line.len() + 1, "{line:?}");
        // The clusters lie side by side, each around its glyphs.
        let clusters: Vec<_> = laid.clusters().collect();
        let mut pairs = clusters.windows(2);
        assert!(pairs.all(|pair| (pair[0].right - pair[1].left).abs() < 1e-3));
        let glyphs: Vec<Glyph> = laid.runs().flat_map(|run| run.glyphs()).collect();
        let drawn = glyphs.iter().filter(|glyph| {
            let after = line.get(glyph.cluster..).unwrap_or_default();
            !after.is_empty() && !after.starts_with(blank)
        });
        let places = drawn.map(|glyph| {
            let own = |its: &&paragraph::Visual| its.range.start == glyph.cluster;
            let own = clusters.iter().find(own).expect("its cluster");
            // Of a syllable of two glyphs that shaping keeps whole, the first part
            // has both, and ends where the second starts.
            let within = own.left - 1e-3..own.right + 1e-3;
            assert!(within.contains(&glyph.x), "{line:?}");
            glyph.x
        });
        places.collect::<Vec<f32>>()
    });
    justified.iter().zip(&plain).map(|(a, b)| a - b).collect()
}

#[test]
fn justification_parts_neighbours_on_the_page() {
    let (ltr, rtl) = (Direction::LeftToRight, Direction::RightToLeft);
    // How many opportunities lie between each two letters or ideographs.
    for (direction, line, opportunities) in [
        // A word of the other direction beside ideographs.
        (rtl, "\u{5d0}\u{4e00}\u{4e8c}\u{5d1}", &[1, 1, 1][..]),
        (ltr, "\u{4e00}\u{5d0}\u{5d1}\u{4e8c}", &[1, 0, 1]),
        // Three levels: a number in a Hebrew word, words and ideographs in an
        // isolate.
        (ltr, "\u{4e00}\u{5d0}12\u{5d1}\u{4e8c}", &[1, 0, 0, 0, 1]),
        (
            ltr,
            "a \u{2067}\u{5d0} b\u{4e00}c \u{5d1}\u{2069} d",
            &[1; 6],
        ),
        (
            rtl,
            "\u{5d0}\u{4e00}\u{2066}\u{4e8c}\u{4e09}\u{2069}\u{5d1}",
            &[1; 4],
        ),
        // Ideographs overridden to run from right to left, between others.
        (
            ltr,
            "\u{4e00}\u{202e}\u{4e8c}\u{4e09}\u{202c}\u{56db}",
            &[1; 3],
        ),
        // Words between spaces.
        (ltr, "a \u{5d0}\u{5d1} b", &[1, 0, 1]),
        (ltr, "a \u{5d0}\u{5d1} 12 c", &[1, 0, 1, 0, 1]),
        (
            rtl,
            "\u{5d0}\u{5d1} ab cd \u{5d2}\u{5d3}",
            &[0, 1, 0, 1, 0, 1, 0],
        ),
        // On both sides of the first space, and between the second and the
        // ideograph.
        (ltr, "\u{4e00} \u{5d0} \u{4e8c}", &[2, 1]),
        // One for each of two spaces that meet.
        (ltr, "a \u{2067}\u{5d0} \u{2069}b c", &[2, 0, 1]),
        (ltr, "a\u{2067} \u{5d0}\u{2069} b c", &[0, 2, 1]),
        // None for a space with the end of the line after it.
        (ltr, "\u{2067}\u{5d0}\u{5d1} \u{2069}cd e", &[0, 0, 0, 1]),
        // What follows a tab stays at its stop, if anything does.
        (ltr, "\u{4e00}\u{5d0}\t", &[1]),
        (
            ltr,
            "\u{4e00}\t\u{5d0}\u{5d1}\u{4e8c}\u{4e09}",
            &[0, 0, 1, 1],
        ),
        // The clustered scripts: Thai, Lao, Khmer, New Tai Lue, Tai Le, Tai Tham,
        // Tai Viet, and Myanmar.
        (ltr, "\u{e01}\u{e02}\u{e32}\u{e04}", &[1; 3]),
        (ltr, "\u{e81}\u{e82}\u{e84}", &[1; 2]),
        (ltr, "\u{1780}\u{1781}\u{1782}", &[1; 2]),
        (ltr, "\u{1980}\u{1981}\u{1982}", &[1; 2]),
        (ltr, "\u{1950}\u{1951}\u{1952}", &[1; 2]),
        (ltr, "\u{1a20}\u{1a21}\u{1a22}", &[1; 2]),
        (ltr, "\u{aa80}\u{aa81}\u{aa82}", &[1; 2]),
        (ltr, "\u{1000}\u{1001}\u{1002}", &[1; 2]),
        // Beside other characters, those that hide none of their own, and between
        // directions.
        (ltr, "ab\u{e01}12\u{e02}", &[0, 1, 1, 0, 1]),
        (ltr, "\u{e01}\u{200b}\u{e02}\u{2060}a", &[1; 2]),
        (rtl, "\u{5d0}\u{5d1}\u{e01}\u{e02}\u{5d2}", &[1, 1, 1, 0]),
        // None where a space or an ideograph has one, but past the last tab.
        (ltr, "\u{e01}\u{e02} \u{e04}\u{e05}", &[0, 1, 0]),
        (ltr, "\u{e01}\u{e02}\u{4e00}", &[0, 1]),
        (ltr, "a \u{4e00}\t\u{e01}\u{e02}", &[0, 0, 1]),
        // A mark, a stack, and what an asat closes stay in their syllable.
        (ltr, "\u{e01}\u{e48}\u{e02}", &[0, 1]),
        (ltr, "\u{1000}\u{1038}\u{1000}", &[0, 1]),
        (
            ltr,
            "\u{1000}\u{102c}\u{1004}\u{103a}\u{1000}",
            &[0, 0, 0, 1],
        ),
        (
            ltr,
            "\u{1019}\u{1014}\u{1039}\u{1010}\u{1000}",
            &[0, 0, 0, 1],
        ),
        (
            ltr,
            "\u{1780}\u{1781}\u{17d2}\u{1782}\u{1783}",
            &[1, 0, 0, 1],
        ),
        (ltr, "\u{1a20}\u{1a60}\u{1a36}\u{1a20}", &[0, 0, 1]),
        // Across direction boundaries: a syllable coda widens after itself even
        // where both segments end at the boundary, and never before itself.
        (ltr, "a\u{202e}\u{1000}\u{1004}\u{103a}\u{202c}", &[1, 0, 0]),
        (
            ltr,
            "\u{1000}\u{1004}\u{103a}\u{202e}\u{1000}\u{1004}\u{103a}\u{202c}",
            &[0, 0, 1, 0, 0],
        ),
        (ltr, "\u{202e}\u{1004}\u{103a}\u{202c}a\u{1000}", &[0, 0, 1]),
        (ltr, "\u{202e}a\u{1000}\u{202c}\u{1004}\u{103a}", &[1, 0, 0]),
    ] {
        let count: u8 = opportunities.iter().sum();
        let mut expected = vec![0.0];
        for &its in opportunities {
            expected.push(expected[expected.len() - 1] + f32::from(its) * ADVANCE);
        }
        let near = |(a, b): (&f32, &f32)| (a - b).abs() < 1e-3;
        for writing_mode in [WritingMode::Horizontal, WritingMode::VerticalRl] {
            let how = ParagraphStyle {
                direction: Some(direction),
                writing_mode,
                ..wide(f32::INFINITY)
            };
            for (cut, _) in line.char_indices() {
                let found = moved(line, cut, f32::from(count) * ADVANCE, &how);
                let same = found.len() == expected.len() && found.iter().zip(&expected).all(near);
                assert!(same, "{line:?} cut at {cut}: {found:?}, not {expected:?}");
            }
        }
    }
}

#[test]
fn justification_keeps_a_syllable_of_two_sizes_whole() {
    let [mono, ..] = faces();
    // A consonant, its vowel sign, the consonant that an asat closes it with, and
    // the next syllable; then a word that needs the next line.
    let line = "\u{1000}\u{102c}\u{1004}\u{103a}\u{1000}";
    let text = [line, " ", &"m".repeat(40)].concat();
    for cut in [3, 6] {
        let spans = [(0..cut, MONO), (cut..text.len(), MONO / 2.0)].map(|(range, size)| {
            let style = style(&[&mono], size);
            StyleSpan { range, style }
        });
        let lay = |max_width, align| {
            let how = ParagraphStyle {
                max_width,
                align,
                ..ParagraphStyle::default()
            };
            ParagraphLayout::new(&mut ShapeCache::new(), &text, &spans, &how)
        };
        let width = 5.5 * ADVANCE;
        let [plain, justified] = [Align::Left, Align::Justify].map(|align| {
            let layout = lay(width, align);
            let glyphs = first(&layout).runs().flat_map(|run| run.glyphs());
            let places: Vec<f32> = glyphs.map(|glyph| glyph.x).collect();
            (places, first(&layout).content_width())
        });
        let moved = justified.0.iter().zip(&plain.0).map(|(a, b)| a - b);
        let room = width - plain.1;
        let near = |(a, b): (f32, f32)| (a - b).abs() < 1e-3;
        assert_eq!((plain.0.len(), justified.1), (6, width), "cut at {cut}");
        assert!(
            moved.zip([0.0, 0.0, 0.0, 0.0, room]).all(near),
            "cut at {cut}"
        );
    }
}

#[test]
fn white_space_hangs_before_hidden_characters() {
    let ltr = Some(Direction::LeftToRight);
    let end = |text: &str, chars| {
        let layout = aligned(text, chars, ltr, Align::End);
        let line = first(&layout);
        let content = line.content_width() / ADVANCE;
        (line.range.end, content, lefts(&layout).remove(0))
    };
    // U+200B stays with the space before it (UAX #14, LB7).
    let line = vec![0.5, 1.5, 2.5, 3.5, 4.5, 4.5 + 1.0];
    for hidden in ["\u{200b}", "\u{200b}\u{200b}"] {
        let text = ["a bb ", hidden, "cc"].concat();
        let (range, content, mut found) = end(&text, 4.5);
        found.dedup();
        assert_eq!((range, content), (text.len() - 2, 4.0), "{text:?}");
        assert_eq!(found, line, "{text:?}");
    }
    // At the text's end none starts a line of its own, and among white space
    // none starts one with the rest of it.
    for mark in ["\u{200e}", "\u{200f}", "\u{200b}", "\u{2060}"] {
        for (text, rest) in [("a bb ", ""), ("a bb ", " "), ("a bb ", "  cc")] {
            let text = [text, mark, rest].concat();
            let (range, content, _) = end(&text, 4.5);
            let shown = text.trim_end_matches('c').len();
            assert_eq!((range, content), (shown, 4.0), "{text:?}");
        }
    }
    // The space between a Hebrew word and its mark hangs at the line's end.
    let text = "ab \u{5d0}\u{5d1} \u{200f}";
    let layout = aligned(text, 5.5, ltr, Align::End);
    let clusters = first(&layout).clusters();
    let places: Vec<(usize, f32)> = clusters
        .map(|cluster| (cluster.range.start, cluster.left / ADVANCE))
        .collect();
    let shown = [(0, 0.5), (1, 1.5), (2, 2.5), (5, 3.5), (3, 4.5), (7, 5.5)];
    assert_eq!(places, [&shown[..], &[(8, 6.5)]].concat());
    // An ellipsis follows the letters.
    let layout = limited("a bb \u{200b}cc", 5.5, ltr, Align::Start, Some(1));
    assert!(layout.truncated());
    assert_eq!(lefts(&layout), [[0.0, 1.0, 2.0, 3.0, 4.0]]);
    // A justified line fills its width with letters.
    let layout = aligned("a b c \u{200b}dd", 6.0, ltr, Align::Justify);
    assert_eq!(lefts(&layout)[0][..6], [0.0, 1.0, 2.5, 3.5, 5.0, 6.0]);
}

/// A text laid out in Comic Mono: its width in advances, base direction,
/// alignment, and line limit.
type Case = (&'static str, f32, Option<Direction>, Align, Option<usize>);

/// Layouts that hit-testing must invert: wrapped, bidi, justified,
/// centred, truncated, with separators and an empty last line, in lines of
/// `writing_mode`, each plain, and with letter spacing and boxes. O(their
/// layouts).
fn hit_cases(writing_mode: WritingMode) -> Vec<(String, ParagraphLayout)> {
    let ltr = Some(Direction::LeftToRight);
    let cases: [Case; 11] = [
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
        (
            "ab\u{fffc} \u{5d0}\u{fffc} cd",
            5.5,
            None,
            Align::Start,
            None,
        ),
    ];
    cases
        .into_iter()
        .flat_map(|(text, chars, direction, align, max_lines)| {
            let how = ParagraphStyle {
                writing_mode,
                direction,
                max_width: chars * ADVANCE,
                max_lines: max_lines.and_then(NonZeroUsize::new),
                align,
                ..ParagraphStyle::default()
            };
            let layout = in_mono(text, &how);
            let mut apart = layout.clone();
            let mut style = style(&[&faces()[0]], MONO);
            (style.letter_spacing, style.inline_box) = (ADVANCE / 4.0, Some(low(1.5)));
            let span = StyleSpan {
                range: 0..text.len(),
                style,
            };
            apart.edit(&mut ShapeCache::new(), 0..text.len(), text, &[span]);
            [layout, apart].map(|layout| (text.to_string(), layout))
        })
        .collect()
}

/// The cursors of a line: its grapheme boundaries up to its separators,
/// its end upstream when a soft break ends it. O(n) for the text.
fn cursors(text: &str, line: &Line) -> Vec<Cursor> {
    let mut cursors: Vec<Cursor> = crate::unicode::segment::graphemes(text)
        .chain([text.len()])
        .filter(|&at| line.range.start <= at && at <= line.content_end())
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
    for (text, layout) in MODES.into_iter().flat_map(hit_cases) {
        let mut ranges: Vec<Range<usize>> = Vec::new();
        for line in layout.lines() {
            let starts: Vec<usize> = line.clusters().map(|c| c.range.start).collect();
            for glyph in line.runs().flat_map(|run| run.glyphs()) {
                assert!(starts.contains(&glyph.cluster), "{text:?}");
            }
            ranges.extend(line.clusters().map(|c| c.range));
            // Clusters tile the line from left to right.
            let mut x = line.x;
            for cluster in line.clusters() {
                assert!((cluster.left - x).abs() < 1e-3, "{text:?}");
                x += cluster.right - cluster.left;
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
    for (text, layout) in MODES.into_iter().flat_map(hit_cases) {
        let unidirectional =
            !layout.truncated() && !text.chars().any(|c| ('\u{5d0}'..='\u{5ea}').contains(&c));
        for line in layout.lines() {
            for cursor in cursors(&text, &line) {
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
    for (text, layout) in MODES.into_iter().flat_map(hit_cases) {
        for line in layout.lines() {
            let y = line.top + line.height() / 2.0;
            let stops: Vec<f32> = cursors(&text, &line)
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
fn ascii_ligatures_and_streaming_hit_caret_match_row() {
    // 1. ASCII ligature with and without GDEF carets (and at line end) matches Row bit-for-bit.
    for caret in [None, Some(220)] {
        let face = ligature_face(&['f', 'i', 'a', 'b', ' '], &[1, 2], caret);
        let text = "afi fib fi";
        let layout = small(text, &face, f32::INFINITY, None);
        let (fast, full, _) = layout.hit_entry_rows(0);
        for at in 0..=text.len() as u32 {
            assert_eq!(
                fast.caret(at),
                full.caret(at),
                "caret mismatch at {at} (gdef={caret:?})"
            );
        }
        let max_x = crate::layout::marks::units((layout.width() + 2.0).into());
        for step in -20..=200 {
            let x = max_x * step / 200;
            assert_eq!(
                fast.hit(x),
                full.hit(x),
                "hit mismatch at x={x} (gdef={caret:?})"
            );
        }
    }

    // 2. Large (>128 lines) layout exercises streaming hit_test and caret against full Row.
    let face = ligature_face(&['f', 'i', 'a', 'b', ' '], &[1, 2], Some(220));
    let mut text = String::new();
    for i in 0..160 {
        if i % 3 == 0 {
            text.push_str("afi fi bfi fi \n");
        } else {
            text.push_str("ab fi ba fib fi\n");
        }
    }
    let layout = small(&text, &face, 400.0, None);
    assert!(layout.line_count() > 128);
    for nr in [0, 1, 17, 129, 159] {
        let line = layout.line_by_index(nr);
        let (_, full, edge) = layout.hit_entry_rows(nr);
        let y = line.top + line.height() / 2.0;
        let content_len = line.content_end() - line.range.start;
        for rel in 0..=content_len {
            let cursor = Cursor {
                offset: line.range.start + rel,
                affinity: Affinity::Downstream,
            };
            let got = layout.caret(cursor);
            let (first, other) = full.caret(rel as u32);
            let want_x = (edge + first.0 as f64 / crate::layout::walk::UNIT) as f32;
            assert!(
                (got.primary.x - want_x).abs() < 1e-4 && got.primary.rtl == first.1,
                "streaming caret mismatch line {nr} rel {rel}: got {:?} want ({want_x}, {})",
                got.primary,
                first.1
            );
            assert!(
                other.is_none(),
                "unexpected secondary caret on plain LTR line {nr} rel {rel}"
            );
        }
        for step in -10..=120 {
            let x = line.x - 10.0 + (line.width + 20.0) * step as f32 / 120.0;
            let got = layout.hit_test(x, y);
            let want_rel = full.hit(crate::layout::marks::units(f64::from(x) - edge)) as usize;
            assert_eq!(
                got.offset,
                line.range.start + want_rel,
                "streaming hit mismatch line {nr} x={x}"
            );
        }
    }

    // 3. Positive inter-unit kerning (`tail_own = 800 > base advance 500`) on >128 lines.
    {
        use crate::tables::kern::tests::{pairs, table};
        let mut rows = vec![(1u16, 3u16, 800i16)];
        rows.sort();
        let kern = table(false, &[(1, 0, pairs(&rows))]);
        let face = synthetic_sfnt(&[(' ', 1), ('a', 2), ('b', 3)], None, None, Some(kern));
        let mut text = String::new();
        for _ in 0..140 {
            text.push_str("a ba\n");
        }
        let mut cache = ShapeCache::new();
        let spans = [StyleSpan {
            range: 0..text.len(),
            style: style(&[&face], 100.0),
        }];
        let flow = ParagraphStyle {
            max_width: f32::INFINITY,
            line_height: Some(20.0),
            ..ParagraphStyle::default()
        };
        let layout = ParagraphLayout::new(&mut cache, &text, &spans, &flow);
        assert!(layout.line_count() > 128);
        let line = layout.line_by_index(10);
        let (_, full, edge) = layout.hit_entry_rows(10);
        let y = line.top + line.height() / 2.0;
        for step in -10..=200 {
            let x = line.x - 10.0 + (line.width + 20.0) * step as f32 / 200.0;
            let got = layout.hit_test(x, y);
            let want_rel = full.hit(crate::layout::marks::units(f64::from(x) - edge)) as usize;
            assert_eq!(
                got.offset,
                line.range.start + want_rel,
                "positive kern streaming hit mismatch x={x}"
            );
        }
        layout.stream_overflow_probe(10);
    }

    // 4. `style.size == 0.0` and zero-advance final cluster on >128 lines match full Row.
    {
        let mut text = String::new();
        for _ in 0..140 {
            text.push_str("ab\n");
        }
        let mut cache = ShapeCache::new();
        let face = synthetic_sfnt(&[(' ', 1), ('a', 2), ('b', 3)], None, None, None);
        let spans = [StyleSpan {
            range: 0..text.len(),
            style: style(&[&face], 0.0),
        }];
        let flow = ParagraphStyle {
            max_width: f32::INFINITY,
            line_height: Some(20.0),
            ..ParagraphStyle::default()
        };
        let layout = ParagraphLayout::new(&mut cache, &text, &spans, &flow);
        assert!(layout.line_count() > 128);
        let line = layout.line_by_index(5);
        let (_, full, edge) = layout.hit_entry_rows(5);
        let y = line.top + line.height() / 2.0;
        for step in -2..=20 {
            let x = step as f32;
            let got = layout.hit_test(x, y);
            let want_rel = full.hit(crate::layout::marks::units(f64::from(x) - edge)) as usize;
            assert_eq!(
                got.offset,
                line.range.start + want_rel,
                "size=0 hit mismatch x={x}"
            );
        }
    }
    {
        // GPOS SinglePos format 1: gid=3 ('b') gets x_advance delta -500 -> final cluster width 0.
        use crate::tables::tests::Bytes;
        let mut sp = Bytes::default();
        sp.u16(1).u16(8).u16(4).u16((-500i16) as u16);
        sp.u16(1).u16(1).u16(3);
        let gpos = ot_table(b"kern", &[(1, sp.0)]);
        let face = synthetic_sfnt(&[(' ', 1), ('a', 2), ('b', 3)], None, Some(gpos), None);
        let mut text = String::new();
        for _ in 0..140 {
            text.push_str("ab\n");
        }
        let mut cache = ShapeCache::new();
        let spans = [StyleSpan {
            range: 0..text.len(),
            style: style(&[&face], 100.0),
        }];
        let flow = ParagraphStyle {
            max_width: f32::INFINITY,
            line_height: Some(20.0),
            ..ParagraphStyle::default()
        };
        let layout = ParagraphLayout::new(&mut cache, &text, &spans, &flow);
        assert!(layout.line_count() > 128);
        let line = layout.line_by_index(5);
        let (_, full, edge) = layout.hit_entry_rows(5);
        let y = line.top + line.height() / 2.0;
        for step in -10..=120 {
            let x = line.x - 10.0 + (line.width + 20.0) * step as f32 / 120.0;
            let got = layout.hit_test(x, y);
            let want_rel = full.hit(crate::layout::marks::units(f64::from(x) - edge)) as usize;
            assert_eq!(
                got.offset,
                line.range.start + want_rel,
                "zero-width final cluster hit mismatch x={x}"
            );
        }
    }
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
    assert_eq!(at(Affinity::Downstream), (0.0, lines(&layout)[1].top));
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
        let line = |line: Line| {
            let glyphs = line.runs().flat_map(|run| run.glyphs());
            glyphs.map(|g| (g.cluster, g.id)).collect()
        };
        layout.lines().map(line).collect()
    };
    let ranges = |layout: &ParagraphLayout| -> Vec<(usize, usize)> {
        layout
            .lines()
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
        &ParagraphStyle {
            direction: ltr,
            max_width: 5.0 * ADVANCE,
            max_lines: one,
            ..ParagraphStyle::default()
        },
    );
    let last = first(&layout).runs().last().expect("an ellipsis run");
    assert!(*last.face == neue && neue.glyph('\u{2026}').is_some());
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
                        &ParagraphStyle {
                            max_width: width,
                            max_lines,
                            ..ParagraphStyle::default()
                        },
                    );
                    for line in layout.lines() {
                        assert!(
                            bounds.contains(&line.range.end),
                            "{text:?} {:?}",
                            line.range
                        );
                        for cluster in line.clusters() {
                            let range = cluster.range;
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
                        &ParagraphStyle {
                            max_width: width,
                            max_lines,
                            align,
                            ..ParagraphStyle::default()
                        },
                    );
                    let mut values = vec![layout.width(), layout.height()];
                    for line in layout.lines() {
                        values.extend([line.x, line.width, line.content_width()]);
                        values.extend([line.top, line.baseline, line.height()]);
                        for run in line.runs() {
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
    let mut cache = ShapeCache::new();
    for step in 1..60 {
        let width = step as f32 * 7.5;
        for (max_lines, align) in [(None, Align::Start), (one, Align::Justify)] {
            let layout = |cache: &mut ShapeCache| {
                ParagraphLayout::new(
                    cache,
                    text,
                    &spans,
                    &ParagraphStyle {
                        max_width: width,
                        max_lines,
                        align,
                        ..ParagraphStyle::default()
                    },
                )
            };
            let first = layout(&mut cache);
            let again = layout(&mut cache);
            assert!(first == again, "{width}");
        }
    }
}

/// A line: its range and the clusters of its glyphs.
type Drawn = (Range<usize>, Vec<usize>);

/// Each line of `layout`, and whether a line limit cut it. O(glyphs).
fn broken(layout: &ParagraphLayout) -> (Vec<Drawn>, bool) {
    let line = |line: Line| {
        let glyphs = line.runs().flat_map(|run| run.glyphs());
        (line.range.clone(), glyphs.map(|g| g.cluster).collect())
    };
    (layout.lines().map(line).collect(), layout.truncated())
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
                                &mut cache,
                                text,
                                &spans,
                                &ParagraphStyle {
                                    max_width: width,
                                    max_lines,
                                    align,
                                    indent: [0.0, 17.3, -9.1][step % 3],
                                    ..ParagraphStyle::default()
                                },
                            )
                        };
                        let mut layout = lay(width);
                        let contents = layout.lines().map(|line| line.content_width());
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
                        wrapped += usize::from(again.line_count() > 2);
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
        let line = |line: Line| {
            let glyphs = line.runs().flat_map(|run| run.glyphs());
            glyphs.map(|g| (g.cluster, g.x / ADVANCE)).collect()
        };
        layout.lines().map(line).collect()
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
        ParagraphLayout::new(
            &mut cache,
            text,
            &spans,
            &ParagraphStyle {
                direction: ltr,
                max_width: width,
                max_lines,
                align,
                ..ParagraphStyle::default()
            },
        )
    };
    let whole = layout(f32::INFINITY, None, Align::Start);
    assert_eq!(glyphs(&whole)[0][8], (9, 16.0));
    // The first span that holds text gives them, between empty ones.
    let spans = [span(0..0, 1.0), span(0..2, MONO), span(2..2, 1.0)];
    let cache = &mut ShapeCache::new();
    let among = ParagraphLayout::new(
        cache,
        "\ta",
        &spans,
        &ParagraphStyle {
            direction: ltr,
            ..ParagraphStyle::default()
        },
    );
    assert_eq!(glyphs(&among), [[(1, 8.0)]]);
    // A line wraps after a tab, which hangs, and a new line counts from its
    // own start.
    let text = "a\tb\tc";
    let wrapped = mono(text, 8.9);
    assert_eq!(texts(&wrapped, text), ["a\t", "b\t", "c"]);
    assert_eq!(first(&wrapped).content_width(), ADVANCE);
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
    // A tab has a run without glyphs, in its style, over its advance, so a
    // decoration runs on over it.
    let runs = |text: &str, span: Range<usize>| -> Vec<(usize, usize, f32, f32)> {
        let ranges = [0..span.start, span.clone(), span.end..text.len()];
        // Each span has its index as its red.
        let mut red = 0.0;
        let spans = ranges.map(|range| {
            let mut style = style(&[&mono_face], MONO);
            style.color[0] = red;
            red += 1.0;
            StyleSpan { range, style }
        });
        let cache = &mut ShapeCache::new();
        let layout = ParagraphLayout::new(cache, text, &spans, &wide(1e4));
        let run = |run: GlyphRun| {
            let [x, width] = [run.x(), run.width()].map(|px| px / ADVANCE);
            (run.style.color[0] as usize, run.len(), x, width)
        };
        first(&layout).runs().map(run).collect()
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

/// A xorshift generator.
struct Random(u64);

impl Random {
    /// A number below `n`.
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }

    /// One of `values`.
    fn of<T: Copy>(&mut self, values: &[T]) -> T {
        values[self.below(values.len())]
    }
}

/// Pieces of texts that join, part, reorder, or break beside one another:
/// separators, which U+000D and U+000A are together too, words that kern,
/// tabs, bidi letters, numbers, brackets, embeddings and isolates, marks and
/// emoji sequences, scripts whose clusters or words span several letters, a
/// dash that Japanese parts from what it follows, and what stands for a box.
const PIECES: [&str; 42] = [
    "a",
    "To",
    "AV-",
    " ",
    "  ",
    "x y",
    "\n",
    "\r",
    "\r\n",
    "\u{2029}",
    "\u{2028}",
    "\u{b}",
    "\t",
    "\u{5d0}",
    "\u{5d1}\u{5d2} ",
    "\u{627}\u{644}",
    "12",
    "(",
    ")",
    "\u{202b}",
    "\u{202c}",
    "\u{2067}",
    "\u{2069}",
    "\u{301}",
    "\u{200d}",
    "\u{fe0f}",
    "\u{1f1f3}",
    "\u{1f1f4}",
    "\u{1f469}",
    "\u{1f3fb}",
    "\u{2764}",
    "\u{e01}\u{e33}",
    "\u{e2a}\u{e27}\u{e31}\u{e2a}\u{e14}\u{e35}",
    "\u{1100}",
    "\u{1161}",
    "\u{938}\u{94d}",
    "\u{924}\u{947}",
    "\u{ad}",
    "\u{4e00}\u{3001}",
    "\u{202f}",
    "\u{30a2}\u{30a2}\u{301c}",
    "\u{fffc}",
];

/// A text by its characters, each with its style's index, and the style of
/// the empty line after it.
#[derive(Clone, Default)]
struct Styles(Vec<(char, usize)>, usize);

impl Styles {
    fn text(&self) -> String {
        self.0.iter().map(|&(c, _)| c).collect()
    }

    /// The text's spans, one for each run of one style, and an empty one for
    /// what follows it.
    fn spans(&self, styles: &[Style]) -> Vec<StyleSpan> {
        let (mut spans, mut at) = (Vec::<StyleSpan>::new(), 0);
        let mut last = None;
        for &(c, index) in &self.0 {
            let end = at + c.len_utf8();
            match spans.last_mut() {
                Some(span) if last == Some(index) => span.range.end = end,
                _ => spans.push(StyleSpan {
                    range: at..end,
                    style: styles[index].clone(),
                }),
            }
            (at, last) = (end, Some(index));
        }
        spans.push(StyleSpan {
            range: at..at,
            style: styles[self.1].clone(),
        });
        spans
    }
}

/// What `line` draws and where from the left, but not how far down, nor where
/// in the text. O(as for [`GlyphRun::glyphs`]).
fn drawn(line: &Line) -> impl PartialEq + Debug + use<> {
    let glyphs = line.runs().flat_map(|run| {
        let color = run.style.color;
        run.glyphs().map(move |glyph| (glyph.id, glyph.x, color))
    });
    let glyphs: Vec<_> = glyphs.collect();
    (line.level, line.x, line.width, line.height(), glyphs)
}

/// The lines of `layout` from the top down, which in a
/// [`WritingMode::VerticalLr`] one is from the last. O(lines).
fn downwards(layout: &ParagraphLayout) -> Vec<Line<'_>> {
    let mut lines = lines(layout);
    if layout.mode == WritingMode::VerticalLr {
        lines.reverse();
    }
    lines
}

/// Styles that shape apart, or differ only in what they paint, or only in
/// their language, in faces, sizes, features, and letter spacing that lines
/// measure.
fn edited_styles() -> Vec<Style> {
    let [mono, _, neue, _] = faces();
    let mut styles = vec![style(&[&neue, &mono], 40.0); 9];
    styles[1].color = [1.0, 0.0, 0.0, 1.0];
    styles[2] = style(&[&mono, &neue], 24.0);
    styles[3].language = "ja".into();
    styles[4].features = vec![Feature::new(b"kern", 0)];
    styles[4].decoration.underline = true;
    styles[5].letter_spacing = 7.3;
    styles[6].letter_spacing = -3.0;
    let size = |width, ascent, descent| InlineBox {
        width,
        ascent,
        descent,
    };
    styles[7].inline_box = Some(size(30.0, 90.0, 4.5));
    styles[8].inline_box = Some(size(200.0, -10.0, 60.0));
    styles
}

#[test]
fn edits_give_the_layout_of_the_text_they_leave() {
    let styles = edited_styles();
    let mut random = Random(0x2545_f491_4f6c_dd1d);
    let widths = [f32::INFINITY, 0.0, 60.0, 150.0, 151.5, 400.0];
    let limits = [None, None, None, NonZeroUsize::new(1), NonZeroUsize::new(3)];
    let aligns = [Align::Start, Align::Justify, Align::Center, Align::End];
    let directions = [
        None,
        None,
        Some(Direction::LeftToRight),
        Some(Direction::RightToLeft),
    ];
    let mut cache = ShapeCache::new();
    let (mut edits, mut paragraphs, mut kept) = (0, 0, 0);
    for round in 0..120 {
        // Every other text is horizontal.
        let writing_mode = MODES[round % 4 % MODES.len()];
        let direction = random.of(&directions);
        let indent = random.of(&[0.0, 0.0, 33.3, -20.0]);
        let line_height = random.of(&[None, None, Some(50.5)]);
        let (mut width, mut limit, mut align) = (random.of(&widths), None, Align::Start);
        // Characters of every style, or of the Japanese one alone.
        let written = random.of(&[&[0, 1, 2, 3, 4][..], &[0, 1, 5, 6, 7, 8], &[3]]);
        let mut model = Styles::default();
        let spans = model.spans(&styles);
        let mut layout = ParagraphLayout::new(
            &mut cache,
            "",
            &spans,
            &ParagraphStyle {
                writing_mode,
                direction,
                max_width: width,
                max_lines: limit,
                align,
                line_height,
                indent,
            },
        );
        for _ in 0..60 {
            let len = model.0.len();
            // Mostly a few characters, as typing gives, some of them the
            // same in other styles.
            let start = random.below(len + 1);
            let end = (start + random.of(&[0, 0, 0, 1, 1, 2, 5, 30])).min(len);
            let mut new = Styles::default();
            let restyled = random.below(6) == 0;
            for _ in 0..random.of(&[0, 1, 1, 1, 2, 8]) {
                let style = random.of(written);
                new.0.extend(random.of(&PIECES).chars().map(|c| (c, style)));
            }
            if restyled {
                let style = random.of(written);
                new.0 = model.0[start..end]
                    .iter()
                    .map(|&(c, _)| (c, style))
                    .collect();
            }
            new.1 = match new.0.last() {
                Some(&(_, last)) => last,
                None => random.below(styles.len()),
            };
            let mut spans = new.spans(&styles);
            // An empty span after the text may be given or not.
            if random.below(2) == 0 {
                spans.pop();
            }
            if end == len && !spans.is_empty() {
                model.1 = new.1;
            }
            let at = |count: usize| model.0[..count].iter().map(|(c, _)| c.len_utf8()).sum();
            let range: Range<usize> = at(start)..at(end);
            let old = layout.clone();
            let heights = layout.edit(&mut cache, range.clone(), &new.text(), &spans);
            // The lines above those heights are as they were, and those below
            // have moved together.
            let (lines, old_lines) = (downwards(&layout), downwards(&old));
            let over = |height: f32| move |line: &Line| line.top < height;
            let same = lines.partition_point(over(heights.start));
            assert_eq!(same, old_lines.partition_point(over(heights.start)));
            for (line, old_line) in lines[..same].iter().zip(&old_lines) {
                assert_eq!((line.top, drawn(line)), (old_line.top, drawn(old_line)));
            }
            let below = &lines[lines.partition_point(over(heights.end))..];
            let passed = old_lines.len() - below.len();
            for (line, old_line) in below.iter().zip(&old_lines[passed..]) {
                assert_eq!(drawn(line), drawn(old_line));
                let moved = (line.top - old_line.top) - (layout.height() - old.height());
                assert!(moved.abs() < 1e-2, "{moved} px");
            }
            kept += same + below.len();
            model.0.splice(start..end, new.0.iter().copied());
            if random.below(8) == 0 {
                (width, limit, align) =
                    (random.of(&widths), random.of(&limits), random.of(&aligns));
                layout.rebreak(&mut cache, width, limit, align);
            }
            let (text, mut spans) = (model.text(), model.spans(&styles));
            // A text that goes on to its end gives its empty span nothing to
            // style, so none, or another, gives the same layout.
            let last = text.chars().next_back();
            if last.is_some_and(|c| !is_break(props::Place::of(c))) {
                let last = spans.pop().expect("the empty span");
                if random.below(2) == 0 {
                    spans.push(StyleSpan {
                        style: styles[random.below(styles.len())].clone(),
                        ..last
                    });
                }
            }
            let fresh = ParagraphLayout::new(
                &mut ShapeCache::new(),
                &text,
                &spans,
                &ParagraphStyle {
                    writing_mode,
                    direction,
                    max_width: width,
                    max_lines: limit,
                    align,
                    line_height,
                    indent,
                },
            );
            let what = format!("{text:?} after {range:?} in {width}, {limit:?}, {align:?}");
            assert!(layout == fresh, "{what}");
            let cursor = Cursor {
                offset: random.below(text.len() + 1),
                affinity: random.of(&[Affinity::Downstream, Affinity::Upstream]),
            };
            assert_eq!(layout.caret(cursor), fresh.caret(cursor), "{what}");
            let (x, y) = (random.below(500) as f32, random.below(600) as f32 - 10.0);
            assert_eq!(layout.hit_test(x, y), fresh.hit_test(x, y), "{what}");
            assert!(layout.lines_from(y).eq(fresh.lines_from(y)), "{what}");
            edits += 1;
            paragraphs += bidi::paragraphs(&text).count();
        }
    }
    // Most texts have several paragraphs, so many edits leave some alone.
    assert!(paragraphs > 2 * edits, "{paragraphs} in {edits}");
    assert!(kept > edits, "{kept} lines in {edits}");
}

#[test]
fn an_edit_gives_the_heights_to_draw_again() {
    let [mono, ..] = faces();
    let styles = [MONO, 2.0 * MONO].map(|size| style(&[&mono], size));
    let span = |len: usize, index: usize| StyleSpan {
        range: 0..len,
        style: styles[index].clone(),
    };
    let cache = &mut ShapeCache::new();
    let mut new = |width: f32, limit: Option<usize>| {
        let limit = limit.and_then(NonZeroUsize::new);
        let spans = [span(5, 0)];
        ParagraphLayout::new(
            cache,
            "a\nb\nc",
            &spans,
            &ParagraphStyle {
                max_width: width,
                max_lines: limit,
                align: Align::Center,
                ..ParagraphStyle::default()
            },
        )
    };
    let (mut layout, mut limited, mut infinite) =
        (new(1e4, None), new(1e4, Some(9)), new(f32::INFINITY, None));
    let line = first(&layout).height();
    let cache = &mut ShapeCache::new();
    // The second paragraph's, the first tab typed and the last one deleted
    // too, and a third line in it.
    assert_eq!(
        layout.edit(cache, 3..3, "\t", &[span(1, 0)]),
        line..2.0 * line
    );
    assert_eq!(layout.edit(cache, 3..4, "", &[]), line..2.0 * line);
    let typed = layout.edit(cache, 3..3, "\u{2028}b\t", &[span(5, 0)]);
    assert_eq!(typed, line..3.0 * line);
    assert_eq!(layout.line_count(), 4);
    // All of them where the first character's style moves the tab stops.
    let all = layout.edit(cache, 0..1, "a", &[span(1, 1)]);
    assert_eq!(all, 0.0..layout.height());
    assert_eq!(layout.height(), 5.0 * line);
    // All of them under a line limit, or where the widest line widens, in
    // which the others are centred.
    assert_eq!(limited.edit(cache, 3..3, "", &[]), 0.0..3.0 * line);
    let widened = infinite.edit(cache, 3..3, "b", &[span(1, 0)]);
    assert_eq!(widened, 0.0..3.0 * line);
    assert_eq!(infinite.edit(cache, 0..0, "a", &[span(1, 0)]), 0.0..line);
}

#[test]
fn the_empty_last_line_takes_the_style_typed_there_or_keeps_its_own() {
    let [mono, ..] = faces();
    let styles = [16.0, 32.0, 64.0].map(|size| style(&[&mono], size));
    let span = |range: Range<usize>, index: usize| StyleSpan {
        range,
        style: styles[index].clone(),
    };
    let line = |index: usize| (1630.0 + 650.0) / 2048.0 * styles[index].size;
    let cache = &mut ShapeCache::new();
    let new = |cache: &mut ShapeCache, text: &str, spans: &[StyleSpan]| {
        ParagraphLayout::new(cache, text, spans, &wide(1e4))
    };
    let mut layout = new(cache, "a\n", &[span(0..2, 0)]);
    assert_eq!(layout.height(), 2.0 * line(0));
    // A letter typed there, then deleted: the line keeps its height.
    layout.edit(cache, 2..2, "b", &[span(0..1, 1)]);
    assert_eq!(layout.height(), line(0) + line(1));
    layout.edit(cache, 2..3, "", &[]);
    assert_eq!(layout.height(), line(0) + line(1));
    // An empty span styles it, and an edit elsewhere leaves it.
    layout.edit(cache, 2..2, "", &[span(0..0, 2)]);
    assert_eq!(layout.height(), line(0) + line(2));
    layout.edit(cache, 0..1, "", &[]);
    assert_eq!(layout.height(), line(0) + line(2));
    layout.edit(cache, 0..1, "", &[]);
    assert_eq!(layout.height(), line(2));
    // Text without a span has no style, and its line no height.
    assert_eq!(new(cache, "", &[]).height(), 0.0);
}

#[test]
fn an_empty_span_decides_no_break_of_the_text_before_it() {
    let [mono, ..] = faces();
    let mut styles = vec![style(&[&mono], MONO); 2];
    styles[0].language = "ja".into();
    let span = |range: Range<usize>, index: usize| StyleSpan {
        range,
        style: styles[index].clone(),
    };
    // Japanese lets a line end between the letter and the wave dash.
    let text = "\u{30a2}\u{30a2}\u{301c}".repeat(3);
    let end = text.len();
    let cache = &mut ShapeCache::new();
    let mut new =
        |spans: &[StyleSpan]| ParagraphLayout::new(cache, &text, spans, &wide(2.5 * ADVANCE));
    let fresh = new(&[span(0..end, 0)]);
    assert!(fresh != new(&[span(0..end, 1)]));
    assert!(fresh == new(&[span(0..end, 0), span(end..end, 1)]));
    // A letter of the other language typed at the end, then deleted.
    let mut layout = fresh.clone();
    layout.edit(cache, end..end, "x", &[span(0..1, 1)]);
    layout.edit(cache, end..end + 1, "", &[]);
    assert!(layout == fresh);
}

#[test]
fn a_line_is_found_at_its_own_top() {
    let [_, _, neue, _] = faces();
    // Heights whose sums `f32` rounds, over paragraphs and over the lines of
    // one.
    for (size, end) in [(13.0, "\n"), (14.5, "\n"), (16.0, "\n"), (14.5, "\u{2028}")] {
        let text = format!("a{end}").repeat(2000);
        let spans = [StyleSpan {
            range: 0..text.len(),
            style: style(&[&neue], size),
        }];
        let cache = &mut ShapeCache::new();
        for writing_mode in MODES {
            let how = ParagraphStyle {
                writing_mode,
                ..wide(1e4)
            };
            let layout = ParagraphLayout::new(cache, &text, &spans, &how);
            assert_eq!(layout.line_count(), 2001);
            let mut bottom = 0.0;
            for line in downwards(&layout) {
                assert_eq!(line.top, bottom);
                let found = layout.lines_from(line.top).next().expect("a line");
                assert_eq!(found.range, line.range);
                assert_eq!(layout.hit_test(0.0, line.top).offset, line.range.start);
                bottom = line.bottom();
            }
            assert_eq!(layout.height(), bottom);
        }
    }
}

#[test]
fn lines_start_at_the_one_that_holds_a_height() {
    let text = "a b\nc\n\nd e f\n";
    let layout = mono(text, 1.0);
    let lines = lines(&layout);
    let height = lines[0].height();
    assert_eq!(lines.len(), 8);
    for (index, line) in lines.iter().enumerate() {
        for y in [line.top, line.top + height / 2.0] {
            assert!(layout.lines_from(y).eq(lines[index..].iter().cloned()));
        }
    }
    assert!(layout.lines_from(-1.0).eq(layout.lines()));
    for y in [layout.height(), 1e9, f32::INFINITY, f32::NAN] {
        assert!(layout.lines_from(y).eq(lines[7..].iter().cloned()), "{y}");
    }
}

#[test]
#[should_panic(expected = "an edit's range must lie in the text")]
fn an_edit_past_the_text_panics() {
    mono("ab", 9.0).edit(&mut ShapeCache::new(), 1..3, "", &[]);
}

/// `text` in Comic Mono, `width` wide, in spans of a letter spacing each, up
/// to the byte offset beside it; both in Comic Mono's advances.
fn apart(text: &str, spacings: &[(usize, f32)], width: f32) -> ParagraphLayout {
    let [mono, ..] = faces();
    let mut start = 0;
    let spans = spacings.iter().map(|&(end, spacing)| {
        let mut style = style(&[&mono], MONO);
        style.letter_spacing = spacing * ADVANCE;
        let range = std::mem::replace(&mut start, end)..end;
        StyleSpan { range, style }
    });
    let spans: Vec<StyleSpan> = spans.collect();
    let cache = &mut ShapeCache::new();
    ParagraphLayout::new(cache, text, &spans, &wide(width * ADVANCE))
}

#[test]
fn letters_stand_apart_but_not_from_the_ends_of_a_line() {
    // The examples of CSS Text 4, 8.2, its ems advances here.
    let one = |text: &str, spacings: &[(usize, f32)]| {
        let layout = apart(text, spacings, f32::INFINITY);
        let width = first(&layout).width / ADVANCE;
        (lefts(&layout).remove(0), width)
    };
    assert_eq!(one("abc", &[(3, 1.0)]), (vec![0.0, 2.0, 4.0], 5.0));
    assert_eq!(one("abc", &[(3, -0.5)]), (vec![0.0, 0.5, 1.0], 2.0));
    // Between two styles stands the mean of theirs.
    let (found, width) = one("aabbcc", &[(2, 1.0), (4, 2.0), (6, 1.0)]);
    assert_eq!(found, [0.0, 2.0, 4.5, 7.5, 10.0, 12.0]);
    assert_eq!(width, 13.0);
    // The space is there after bidi reordering: the alef, the second of the
    // letters further apart, ends the line.
    let (found, width) = one("abc\u{5d0}\u{5d1}\u{5d2}", &[(2, 1.0), (5, 2.0), (9, 1.0)]);
    assert_eq!(found, [0.0, 2.0, 4.5, 7.0, 9.0, 11.5]);
    assert_eq!(width, 12.5);
    // The layout is as wide, also where the last letter of the text is the
    // further apart.
    let layout = apart(
        "abc\u{5d0}\u{5d1}\u{5d2}",
        &[(2, 2.0), (5, 1.0), (9, 2.0)],
        f32::INFINITY,
    );
    assert_eq!(first(&layout).width, 14.5 * ADVANCE);
    assert_eq!(layout.width(), 14.5 * ADVANCE);
    // A character that shows nothing takes no part, whatever its span's
    // spacing, at the ends of a line too.
    let joined = one("ab", &[(2, 1.0)]);
    for (text, at) in [("a\u{200b}b", [1, 4, 5]), ("a\u{ad}b", [1, 3, 4])] {
        for spacing in [0.0, 1.0, 3.0] {
            let spans = [(at[0], 1.0), (at[1], spacing), (at[2], 1.0)];
            let (found, width) = one(text, &spans);
            assert_eq!([found[0], found[2]], *joined.0, "{text:?}");
            assert_eq!(width, joined.1);
        }
    }
    let (found, width) = one("\u{2060}ab\u{2060}", &[(8, 1.0)]);
    assert_eq!((&found[1..3], width), (&joined.0[..], joined.1));
    // Each line is as wide as its letters and the spaces between them.
    let text = "aaa bbb";
    let layout = apart(text, &[(7, 1.0)], 5.0);
    assert_eq!(texts(&layout, text), ["aaa ", "bbb"]);
    assert!(
        lefts(&layout)
            .iter()
            .all(|line| line[..3] == [0.0, 2.0, 4.0])
    );
    assert!(
        layout
            .lines()
            .all(|line| line.content_width() == 5.0 * ADVANCE)
    );
    assert_eq!(apart(text, &[(7, 1.0)], 13.0).line_count(), 1);
    assert_eq!(apart(text, &[(7, 1.0)], 12.9).line_count(), 2);
    // A caret stands in the middle of the space between two letters.
    let layout = apart("abc", &[(3, 1.0)], f32::INFINITY);
    let carets = [0, 1, 2, 3].map(|offset| {
        let affinity = Affinity::Downstream;
        layout.caret(Cursor { offset, affinity }).primary.x / ADVANCE
    });
    assert_eq!(carets, [0.0, 1.5, 3.5, 5.0]);
    // An ellipsis takes the place of some text, however close it stands.
    let mut layout = apart("abcd", &[(1, -3.0), (4, 0.0)], f32::INFINITY);
    let (cache, one_line) = (&mut ShapeCache::new(), NonZeroUsize::new(1));
    layout.rebreak(cache, 2.0 * ADVANCE, one_line, Align::Start);
    let glyphs = first(&layout).runs().flat_map(|run| run.glyphs());
    let clusters: Vec<usize> = glyphs.map(|glyph| glyph.cluster).collect();
    assert_eq!(clusters, [0, 1, 2, 3]);
    // What follows a tab starts on its stop, eight spaces and their spacing
    // along, whatever its own.
    let layout = apart("a\tb", &[(2, 1.0), (3, 0.5)], f32::INFINITY);
    assert_eq!(lefts(&layout), [[0.0, 16.0]]);
}

/// Those of [`PIECES`] whose characters each have one glyph wherever they
/// stand, and which Comic Mono draws at its one width.
fn plain_pieces() -> Vec<&'static str> {
    let plain = |c: char| {
        use props::GraphemeBreak::{CR, Control, LF, Other};
        let properties = props::get(c);
        let alone = matches!(properties.grapheme_break, Other | CR | LF | Control);
        let other = matches!(c, '\u{202f}' | '\u{fffc}');
        alone && !other && !super::spacing::is_cursive(properties.script)
    };
    let pieces = PIECES.iter().copied();
    let plain: Vec<&str> = pieces.filter(|piece| piece.chars().all(plain)).collect();
    assert!(plain.len() > 20);
    plain
}

#[test]
fn spaced_letters_lie_like_wider_ones() {
    // Where each letter has one glyph, letters apart lie where wider ones
    // do in a line wider by one space.
    let pieces = plain_pieces();
    let [mono, ..] = faces();
    let space = mono.face().glyph(' ').unwrap();
    let mut random = Random(0xd1b5_4a32_d192_ed03);
    let limits = [None, None, NonZeroUsize::new(1), NonZeroUsize::new(2)];
    let aligns = [Align::Start, Align::Justify, Align::Center, Align::End];
    let cache = &mut ShapeCache::new();
    let mut lines = 0;
    for _ in 0..600 {
        let count = 1 + random.below(24);
        let text: String = (0..count).map(|_| random.of(&pieces)).collect();
        // A letter as wide as one of another size, less or more a space.
        let (spacing, size) = random.of(&[(ADVANCE, 2.0 * MONO), (-ADVANCE / 2.0, MONO / 2.0)]);
        let width = random.of(&[f32::INFINITY, 1.0, 1.5, 3.0, 4.5, 8.0, 16.0]) * ADVANCE;
        let (limit, align) = (random.of(&limits), random.of(&aligns));
        let direction = random.of(&[None, Some(Direction::RightToLeft)]);
        let mut lay = |letter_spacing, size, width| {
            let mut style = style(&[&mono], size);
            style.letter_spacing = letter_spacing;
            let range = 0..text.len();
            let spans = [StyleSpan { range, style }];
            let flow = ParagraphStyle {
                direction,
                max_width: width,
                max_lines: limit,
                align,
                ..ParagraphStyle::default()
            };
            ParagraphLayout::new(cache, &text, &spans, &flow)
        };
        let apart = lay(spacing, MONO, width);
        let wider = lay(0.0, size, width + spacing);
        let what = format!("{text:?} {spacing} px apart in {width}, {limit:?}, {align:?}");
        assert_eq!(apart.line_count(), wider.line_count(), "{what}");
        assert_eq!(apart.truncated(), wider.truncated(), "{what}");
        for (apart, wider) in apart.lines().zip(wider.lines()) {
            // What draws nothing may lie elsewhere: white space at a line's
            // end hangs half a space nearer.
            let shown = |line: &Line| -> Vec<Glyph> {
                let glyphs = line.runs().flat_map(|run| run.glyphs());
                let shows = |glyph: &Glyph| glyph.advance > 0.0 && glyph.id != space;
                glyphs.filter(shows).collect()
            };
            let (a, b) = (shown(&apart), shown(&wider));
            assert_eq!((&apart.range, a.len()), (&wider.range, b.len()), "{what}");
            let alone = a.len() == 1;
            for (a, b) in a.iter().zip(&b) {
                // An ellipsis alone may stand for what draws nothing or
                // after it.
                let place = |glyph: &Glyph| (glyph.id, if alone { 0 } else { glyph.cluster });
                assert_eq!(place(a), place(b), "{what}");
                assert!((a.x - b.x).abs() < 1e-2, "{what}: {a:?}, {b:?}");
            }
            if !a.is_empty() {
                let content = apart.content_width() + spacing;
                assert!((content - wider.content_width()).abs() < 1e-2, "{what}");
                lines += 1;
            }
        }
    }
    assert!(lines > 1000, "{lines}");
}

/// [`small`] unwrapped, 2 px apart, with `features`.
fn small_apart(text: &str, face: &FaceInstance, features: Vec<Feature>) -> ParagraphLayout {
    let mut style = style(&[face], 10.0);
    (style.letter_spacing, style.features) = (2.0, features);
    let range = 0..text.len();
    let spans = [StyleSpan { range, style }];
    let (cache, flow) = (&mut ShapeCache::new(), ParagraphStyle::default());
    ParagraphLayout::new(cache, text, &spans, &flow)
}

#[test]
fn letters_apart_form_no_ligature_unless_asked() {
    let face = ligature_face(&['f', 'i', 'l'], &[1, 2], None);
    let layout = small_apart("fil", &face, Vec::new());
    assert_eq!(placed(&layout), [[(1, 0.0), (2, 7.0), (3, 14.0)]]);
    let layout = small_apart("fil", &face, vec![Feature::new(b"liga", 1)]);
    assert_eq!(placed(&layout), [[(4, 0.0), (3, 7.0)]]);
    // Its letters divide it alone, not the space beside it.
    let affinity = Affinity::Downstream;
    let carets = [0, 1, 2, 3].map(|offset| layout.caret(Cursor { offset, affinity }).primary.x);
    assert_eq!(carets, [0.0, 2.5, 6.0, 12.0]);
}

#[test]
fn cursive_words_stay_joined() {
    // Lam and meem, as one glyph too; the marks and joiners between them and
    // the numbers of their script part nothing.
    let (lam, meem) = ('\u{644}', '\u{645}');
    let face = ligature_face(&[lam, meem, ' ', '\u{6f1}', 'a'], &[1, 1], None);
    let width = |text: &str| small_apart(text, &face, Vec::new()).width();
    let word = format!("{lam}{meem}");
    assert_eq!(width(&word), 10.0);
    assert_eq!(width(&format!("{word} {word}")), 25.0 + 4.0);
    assert_eq!(width(&format!("{lam}\u{200c}{meem}")), 10.0);
    assert_eq!(width(&format!("{word}a{word}")), 25.0 + 4.0);
    // Visual letter spacing adds no gap where cursive letters and Arabic-Indic
    // digits meet across a bidi boundary.
    assert_eq!(width("\u{6f1}\u{6f1}"), 10.0);
    assert_eq!(width(&format!("{word}\u{6f1}")), 15.0);
    let layout = small_apart(&format!("{lam}{lam}"), &face, Vec::new());
    assert_eq!(placed(&layout), [[(6, 0.0)]]);
}

#[test]
fn a_sara_am_stands_apart_in_its_cluster() {
    // It draws a nikhahit over the letter before it and a sara aa after.
    let thai = ['\u{e01}', '\u{e4d}', '\u{e32}', '\u{e33}'];
    let face = ligature_face(&thai, &[1, 1], None);
    let layout = small_apart("\u{e01}\u{e33}\u{e01}", &face, Vec::new());
    assert_eq!(placed(&layout), [[(1, 0.0), (2, 0.0), (3, 7.0), (1, 14.0)]]);
    assert_eq!(layout.width(), 19.0);
}

#[test]
fn letter_spacing_shapes_nothing_again() {
    let text = "Letters apart \u{5d0}\u{5d1}\u{5d2}";
    let [mono, _, neue, _] = faces();
    let cache = &mut ShapeCache::new();
    let mut bytes = Vec::new();
    for spacing in [1.0, 2.5, -1.0] {
        let mut style = style(&[&neue, &mono], 20.0);
        style.letter_spacing = spacing;
        let range = 0..text.len();
        let spans = [StyleSpan { range, style }];
        ParagraphLayout::new(cache, text, &spans, &ParagraphStyle::default());
        bytes.push(cache.bytes() - cache.layout_bytes());
    }
    assert_eq!(bytes, [bytes[0]; 3]);
}

#[test]
fn every_letter_spacing_gives_finite_positions() {
    let text = "ab\tc \u{5d0}\u{5d1} cd ef\u{ad}\ngh \u{627}\u{644}";
    let lines = |spacing: f32, width: f32| {
        let layout = apart(text, &[(4, spacing), (text.len(), -spacing)], width);
        let lines = layout.lines().map(|line| {
            let glyphs = line.runs().flat_map(|run| run.glyphs());
            let mut values = vec![line.x, line.width, line.content_width()];
            values.extend(glyphs.flat_map(|glyph| [glyph.x, glyph.advance]));
            values
        });
        let lines: Vec<f32> = lines.flatten().collect();
        assert!(lines.iter().all(|value| value.is_finite()), "{spacing}");
        lines
    };
    for width in [0.0, 3.0, 1e3, f32::INFINITY] {
        let none = lines(0.0, width);
        for spacing in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(lines(spacing, width), none);
        }
        assert_eq!(lines(1e30, width), lines(65_535.0 / ADVANCE, width));
        lines(-1.0, width);
        lines(f32::MIN_POSITIVE, width);
    }
}

/// `text` in Comic Mono, whose every U+FFFC is a box `size`, laid out by
/// `flow`.
fn boxed(text: &str, size: InlineBox, flow: &ParagraphStyle) -> ParagraphLayout {
    let [mono, ..] = faces();
    let mut style = style(&[&mono], MONO);
    style.inline_box = Some(size);
    let range = 0..text.len();
    let spans = [StyleSpan { range, style }];
    ParagraphLayout::new(&mut ShapeCache::new(), text, &spans, flow)
}

/// A box as low as Comic Mono's letters, `chars` of their advances wide.
fn low(chars: f32) -> InlineBox {
    InlineBox {
        width: chars * ADVANCE,
        ascent: 1.0,
        descent: 0.0,
    }
}

/// Each line's boxes: the byte offset, left edge in advances, and width in
/// advances of each. O(segments).
fn boxes(layout: &ParagraphLayout) -> Vec<Vec<(usize, f32, f32)>> {
    let line = |line: Line| {
        let boxes = line.boxes();
        let place = |b: PlacedBox| (b.cluster, b.x / ADVANCE, b.size.width / ADVANCE);
        boxes.map(place).collect()
    };
    layout.lines().map(line).collect()
}

#[test]
fn a_box_stands_in_its_line_as_a_character() {
    let unwrapped = ParagraphStyle::default();
    let high = InlineBox {
        width: 2.0 * ADVANCE,
        ascent: 300.0,
        descent: 200.0,
    };
    let text = "a\u{fffc}b";
    let layout = boxed(text, high, &unwrapped);
    assert_eq!(lefts(&layout), [[0.0, 3.0]]);
    let line = first(&layout);
    let placed: Vec<PlacedBox> = line.boxes().collect();
    let [only] = placed[..] else {
        panic!("{placed:?}")
    };
    assert_eq!((only.x, only.y), (ADVANCE, line.baseline));
    assert_eq!((only.size, only.cluster), (high, 1));
    assert_eq!(only.style.inline_box, Some(high));
    assert_eq!((line.width, line.runs().count()), (4.0 * ADVANCE, 2));
    // The line is as high as the box and the text need.
    assert_eq!((line.ascent, line.descent), (300.0, 200.0));
    let plain = mono("a", 9.0);
    let plain = first(&plain);
    let raised = InlineBox {
        ascent: 300.0,
        descent: -100.0,
        ..high
    };
    for text in [text, "\u{fffc}"] {
        for (size, ascent) in [(low(1.0), plain.ascent), (raised, 300.0)] {
            let layout = boxed(text, size, &unwrapped);
            let line = first(&layout);
            assert_eq!((line.ascent, line.descent), (ascent, plain.descent));
            assert_eq!(line.line_gap, plain.line_gap);
        }
    }
    // A line gap, here 9 px, is the text's: a higher box fills its line.
    let gapped = crate::color::tests::face_of(&[Vec::new()], &[]);
    for (size, height, above) in [(high, 500.0, 300.0), (low(1.0), 109.0, 84.5)] {
        let mut style = style(&[&gapped], 100.0);
        style.inline_box = Some(size);
        let range = 0..text.len();
        let spans = [StyleSpan { range, style }];
        let layout = ParagraphLayout::new(&mut ShapeCache::new(), text, &spans, &unwrapped);
        let line = first(&layout);
        assert_eq!((layout.height(), line.baseline - line.top), (height, above));
    }
    // Cursors stand on either side of it.
    let layout = boxed(text, high, &unwrapped);
    let affinity = Affinity::Downstream;
    let carets = [0, 1, 4, 5].map(|offset| {
        let caret = layout.caret(Cursor { offset, affinity });
        assert_eq!(caret.primary.height, 500.0);
        caret.primary.x / ADVANCE
    });
    assert_eq!(carets, [0.0, 1.0, 3.0, 4.0]);
    assert_eq!(layout.hit_test(1.9 * ADVANCE, 0.0).offset, 1);
    assert_eq!(layout.hit_test(2.1 * ADVANCE, 0.0).offset, 4);
    // U+FFFC is a character where its style has no box.
    assert_eq!(boxes(&mono(text, 9.0)), [[]]);
    assert_eq!(lefts(&mono(text, 9.0)), [[0.0, 1.0, 2.0]]);
}

#[test]
fn a_box_breaks_reorders_and_widens_as_unicode_and_css_say() {
    let lines = |text: &'static str, width: f32, chars: f32| {
        texts(&boxed(text, low(width), &wide(chars * ADVANCE)), text)
    };
    // A line may break on either side of a box, but where punctuation or a
    // word joiner keeps it (UAX #14, LB20 after the rules before it).
    assert_eq!(lines("aa\u{fffc}bb", 1.0, 3.0), ["aa\u{fffc}", "bb"]);
    assert_eq!(lines("aa\u{fffc}bb", 1.0, 2.0), ["aa", "\u{fffc}", "bb"]);
    assert_eq!(
        lines("aa (\u{fffc}), b", 1.0, 6.0),
        ["aa ", "(\u{fffc}), b"]
    );
    assert_eq!(lines("c a\u{fffc}b", 1.0, 3.5), ["c a", "\u{fffc}b"]);
    let joined = "c a\u{2060}\u{fffc}\u{2060}b";
    assert_eq!(
        lines(joined, 1.0, 3.5),
        ["c ", "a\u{2060}\u{fffc}\u{2060}b"]
    );
    // One wider than the line overflows it, alone.
    assert_eq!(lines("ab\u{fffc}cd", 5.0, 3.0), ["ab", "\u{fffc}", "cd"]);
    // It is neutral: it goes with the letters around it, else the paragraph.
    let unwrapped = ParagraphStyle::default();
    let layout = |text: &str| boxed(text, low(2.0), &unwrapped);
    let hebrew = layout("\u{5d0}\u{fffc}\u{5d1}");
    assert_eq!(
        (boxes(&hebrew), lefts(&hebrew)),
        (vec![vec![(2, 1.0, 2.0)]], vec![vec![0.0, 3.0]])
    );
    // An Arabic number sign, which joins the character after it (UAX #29,
    // GB9b), leaves it alone.
    assert_eq!(boxes(&layout("\u{600}\u{fffc}")), [[(2, 1.0, 2.0)]]);
    let within = layout("a \u{5d0}\u{fffc}\u{5d1}");
    assert_eq!(
        visual(&within, "a \u{5d0}\u{fffc}\u{5d1}"),
        ["a \u{5d1}\u{5d0}"]
    );
    assert_eq!(boxes(&within), [[(4, 3.0, 2.0)]]);
    assert_eq!(boxes(&layout("a \u{5d0}\u{fffc} b")), [[(4, 3.0, 2.0)]]);
    // Justification widens the spaces beside it, not the box.
    let justified = ParagraphStyle {
        align: Align::Justify,
        ..wide(8.0 * ADVANCE)
    };
    let layout = boxed("a \u{fffc} b cccc", low(2.0), &justified);
    assert_eq!(boxes(&layout), [vec![(2, 3.0, 2.0)], vec![]]);
    assert_eq!(lefts(&layout)[0][..4], [0.0, 1.0, 5.0, 7.0]);
    // One overridden to run from right to left stands between them too.
    let between = "\u{4e00}\u{202e}\u{fffc}\u{202c}\u{4e8c} cccccc";
    let layout = boxed(between, low(2.0), &justified);
    assert_eq!(boxes(&layout), [vec![(6, 3.0, 2.0)], vec![]]);
    // An ellipsis hides it whole.
    let limited = ParagraphStyle {
        max_lines: NonZeroUsize::new(1),
        ..wide(4.9 * ADVANCE)
    };
    let layout = boxed("a\u{fffc}\u{fffc}\u{fffc}", low(2.0), &limited);
    assert_eq!(boxes(&layout), [[(1, 1.0, 2.0)]]);
    assert_eq!(lefts(&layout), [[0.0, 3.0]]);
}

#[test]
fn a_box_stands_only_in_a_span_whose_style_has_one() {
    // The second span's U+FFFC is a character, which another face draws.
    let faces = ['a', '\u{fffc}'].map(|c| mapping(&[(c, c, 1)]));
    let plain = style(&[&faces[0], &faces[1]], 100.0);
    let mut held = plain.clone();
    held.inline_box = Some(low(3.0));
    let spans = [(0..1, held), (1..4, plain)].map(|(range, style)| StyleSpan { range, style });
    let (cache, flow) = (&mut ShapeCache::new(), ParagraphStyle::default());
    let layout = ParagraphLayout::new(cache, "a\u{fffc}", &spans, &flow);
    assert_eq!(boxes(&layout), [[]]);
    assert_eq!(placed(&layout), [[(1, 0.0), (1, 50.0)]]);
}

#[test]
fn boxes_in_a_row_take_letter_spacing_as_one_character() {
    let [mono, ..] = faces();
    let mut style = style(&[&mono], MONO);
    (style.inline_box, style.letter_spacing) = (Some(low(1.0)), ADVANCE);
    let text = "a\u{fffc}\u{2060}\u{fffc}b";
    let range = 0..text.len();
    let spans = [StyleSpan { range, style }];
    let (cache, flow) = (&mut ShapeCache::new(), ParagraphStyle::default());
    let layout = ParagraphLayout::new(cache, text, &spans, &flow);
    assert_eq!(boxes(&layout), [[(1, 2.0, 1.0), (7, 3.0, 1.0)]]);
    assert_eq!(first(&layout).width, 6.0 * ADVANCE);
}

#[test]
fn a_box_needs_no_face_and_no_shaping() {
    let mut styles = [style(&[], MONO), style(&[], MONO)];
    styles[1].inline_box = Some(low(2.0));
    let text = "ab\u{fffc}";
    let spans = [
        StyleSpan {
            range: 0..2,
            style: styles[0].clone(),
        },
        StyleSpan {
            range: 2..5,
            style: styles[1].clone(),
        },
    ];
    let layout = ParagraphLayout::new(&mut ShapeCache::new(), text, &spans, &wide(f32::INFINITY));
    assert_eq!(first(&layout).width, 2.0 * ADVANCE);
    styles[1].letter_spacing = ADVANCE;
    let spans = [
        StyleSpan {
            range: 0..2,
            style: styles[0].clone(),
        },
        StyleSpan {
            range: 2..5,
            style: styles[1].clone(),
        },
    ];
    let layout = ParagraphLayout::new(&mut ShapeCache::new(), text, &spans, &wide(f32::INFINITY));
    assert_eq!(first(&layout).width, 2.5 * ADVANCE);
    // A box before a text in its own style decides no baselines.
    let [mono, _, neue, _] = faces();
    let mut before = style(&[&neue], 2.0 * MONO);
    before.inline_box = Some(low(2.0));
    let spans = [
        StyleSpan {
            range: 0..3,
            style: before,
        },
        StyleSpan {
            range: 3..4,
            style: style(&[&mono], MONO),
        },
    ];
    let layout = ParagraphLayout::new(
        &mut ShapeCache::new(),
        "\u{fffc}x",
        &spans,
        &wide(f32::INFINITY),
    );
    assert_eq!(
        first(&layout).baselines,
        mono.baselines(Script::Latin, MONO)
    );
}

#[test]
fn every_box_and_indent_give_finite_positions() {
    let text = "a\u{fffc}b \u{5d0}\u{fffc}\n\u{fffc}";
    let odd = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        1e30,
        -1e30,
        -3.0,
    ];
    for width in odd {
        for height in odd {
            let size = InlineBox {
                width,
                ascent: height,
                descent: height,
            };
            for (max_width, align) in [(100.0, Align::Center), (f32::INFINITY, Align::End)] {
                let layout = boxed(
                    text,
                    size,
                    &ParagraphStyle {
                        align,
                        indent: height,
                        ..wide(max_width)
                    },
                );
                let mut values = vec![layout.width(), layout.height()];
                for line in layout.lines() {
                    values.extend([line.x, line.width, line.content_width(), line.baseline]);
                    values.extend(line.boxes().flat_map(|b| [b.x, b.y, b.size.width]));
                    assert!(line.boxes().all(|b| b.size.width >= 0.0));
                }
                assert!(values.iter().all(|value| value.is_finite()), "{values:?}");
            }
        }
    }
}

/// An `OS/2` table whose own `ascender`, `descender`, and `line_gap` count.
fn os2(ascender: i16, descender: i16, line_gap: i16) -> Vec<u8> {
    let mut table = vec![0; 96];
    (table[1], table[63]) = (4, 0x80);
    for (at, value) in [(68, ascender), (70, descender), (72, line_gap)] {
        table[at..at + 2].copy_from_slice(&value.to_be_bytes());
    }
    table
}

#[test]
fn a_negative_line_gap_counts_as_none() {
    let face = crate::color::tests::face_of(&[Vec::new()], &[(b"OS/2", os2(800, -200, -90))]);
    assert_eq!(face.metrics().line_gap, -90.0);
    // A line of text, one with a box that fits it, and the empty last one.
    let mut held = style(&[&face], 100.0);
    held.inline_box = Some(InlineBox {
        width: 1.0,
        ascent: 80.0,
        descent: 20.0,
    });
    let spans = [(0..2, style(&[&face], 100.0)), (2..6, held)];
    let spans = spans.map(|(range, style)| StyleSpan { range, style });
    let flow = ParagraphStyle::default();
    let layout = ParagraphLayout::new(&mut ShapeCache::new(), "a\n\u{fffc}\n", &spans, &flow);
    for (n, line) in layout.lines().enumerate() {
        let top = 100.0 * n as f32;
        assert_eq!(
            (line.top, line.baseline, line.height()),
            (top, top + 80.0, 100.0)
        );
    }
    assert_eq!(layout.line_count(), 3);
}

/// `text` in `faces` over spans of the lengths and sizes that `parts` gives, in
/// lines `line_height` high.
fn leaded(
    text: &str,
    faces: &[&FaceInstance],
    parts: &[(usize, f32)],
    line_height: Option<f32>,
    max_width: f32,
) -> ParagraphLayout {
    let mut at = 0;
    let spans: Vec<StyleSpan> = parts
        .iter()
        .map(|&(len, size)| {
            let range = at..at + len;
            at = range.end;
            let style = style(faces, size);
            StyleSpan { range, style }
        })
        .collect();
    let flow = ParagraphStyle {
        line_height,
        ..wide(max_width)
    };
    ParagraphLayout::new(&mut ShapeCache::new(), text, &spans, &flow)
}

/// The ascent and descent of Comic Mono at 1 px.
const ASCENT: f32 = 1630.0 / 2048.0;
const DESCENT: f32 = 650.0 / 2048.0;

#[test]
fn a_line_height_lies_about_the_text() {
    let [mono, ..] = faces();
    // Comic Mono at 64 px reaches 50,9375 px up and 20,3125 px down, 71,25 px.
    let ascent = 64.0 * ASCENT;
    let text = "ab cd\n";
    for (height, above) in [
        (80.0, ascent + 4.375),
        (71.25, ascent),
        (64.0, ascent - 3.625),
        (0.0, ascent - 35.625),
    ] {
        let layout = leaded(text, &[&mono], &[(6, 64.0)], Some(height), 100.0);
        // Two lines, and the empty one after them.
        assert_eq!(texts(&layout, text), ["ab ", "cd\n", ""]);
        for (n, line) in layout.lines().enumerate() {
            assert_eq!((line.top, line.height()), (n as f32 * height, height));
            assert_eq!(line.baseline, line.top + above);
            assert_eq!((line.ascent, line.descent), (above, height - above));
            assert_eq!(line.line_gap, 0.0);
        }
        assert_eq!(layout.height(), 3.0 * height);
        // A caret is as high as its line.
        let affinity = Affinity::Downstream;
        let caret = layout.caret(Cursor {
            offset: 1,
            affinity,
        });
        assert_eq!((caret.primary.top, caret.primary.height), (0.0, height));
        // Breaking it again keeps the height.
        let mut again = layout.clone();
        again.rebreak(&mut ShapeCache::new(), 1e4, None, Align::Start);
        assert_eq!(again.height(), 2.0 * height);
    }
}

#[test]
fn lines_of_a_set_height_lie_alike_whatever_they_mix() {
    let [mono, _, neue, _] = faces();
    // The first text is 20 px high. Comic Neue draws the "é".
    let text = "ab 1. caf\u{e9} de fg hi jk";
    let parts = [(3, 20.0), (9, 9.0), (3, 48.0), (3, 12.0), (5, 20.0)];
    let faces = [&mono, &neue];
    let above = 20.0 * ASCENT + (30.0 - 20.0 * (ASCENT + DESCENT)) / 2.0;
    for width in [30.0, 60.0, 90.0, 1e4] {
        let own = leaded(text, &faces, &parts, None, width);
        let set = leaded(text, &faces, &parts, Some(30.0), width);
        assert_eq!(set.height(), 30.0 * set.line_count() as f32);
        for (line, own) in set.lines().zip(own.lines()) {
            assert_eq!(line.height(), 30.0);
            assert!((line.baseline - line.top - above).abs() < 1e-3);
            // Only heights differ.
            assert_eq!(line.range, own.range);
            assert!(line.clusters().eq(own.clusters()));
        }
        assert_eq!(set.line_count(), own.line_count());
    }
}

/// A face that has only `chars`, ascending, and reaches `ascent` up and
/// `descent` down at 1.000 px.
fn reaching(chars: &str, ascent: i16, descent: i16) -> FaceInstance {
    let groups: Vec<_> = chars.chars().map(|c| (c, c, 1)).collect();
    let cmap = cmap(&groups);
    crate::color::tests::face(&[(b"cmap", cmap), (b"OS/2", os2(ascent, -descent, 0))])
}

#[test]
fn a_fallback_face_raises_its_line_by_what_the_height_lacks() {
    // At 100 px the first face reaches 80 px up and 20 down, so lines 120 px
    // high reach 90 up and 30 down.
    let first_face = reaching(" a", 800, 200);
    let line = |text: &str, faces: &[&FaceInstance]| {
        let layout = leaded(text, faces, &[(text.len(), 100.0)], Some(120.0), 1e4);
        let line = first(&layout);
        assert_eq!((line.line_gap, layout.height()), (0.0, line.height()));
        [line.ascent, line.descent]
    };
    for (ascent, descent, raised) in [
        // It fits: in the line, in sum alone, and exactly.
        (850, 250, [90.0, 30.0]),
        (1000, 150, [90.0, 30.0]),
        (600, 600, [90.0, 30.0]),
        // It lacks 5 px above, 10 px below, and 10 and 20 px on both sides.
        (1000, 250, [95.0, 30.0]),
        (800, 500, [90.0, 40.0]),
        (1000, 500, [100.0, 50.0]),
    ] {
        let face = reaching("b", ascent, descent);
        for text in ["ab a", "ba"] {
            assert_eq!(
                line(text, &[&first_face, &face]),
                raised,
                "{ascent} {descent}"
            );
        }
        // Not where it draws nothing, nor as the first face.
        assert_eq!(line("a", &[&first_face, &face]), [90.0, 30.0]);
        let [above, below] = line("b", &[&face]);
        assert_eq!(above + below, 120.0);
    }
}

#[test]
fn edits_and_breaks_move_a_fallback_face_between_lines() {
    let first_face = reaching(" a", 800, 200);
    let tall = reaching("b", 1000, 500);
    let ellipsis = reaching("\u{2026}", 800, 500);
    let faces = [&first_face, &tall, &ellipsis];
    let laid = |text: &str, width| leaded(text, &faces, &[(text.len(), 100.0)], Some(120.0), width);
    let heights = |layout: &ParagraphLayout| -> Vec<f32> {
        layout.lines().map(|line| line.height()).collect()
    };
    let cache = &mut ShapeCache::new();
    // A letter is 50 px wide.
    let mut layout = laid("a b a", 60.0);
    assert_eq!(heights(&layout), [120.0, 150.0, 120.0]);
    layout.rebreak(cache, 160.0, None, Align::Start);
    assert_eq!(heights(&layout), [150.0, 120.0]);
    // The ellipsis hides the tall face, and lacks 10 px in its own.
    layout.rebreak(cache, 110.0, NonZeroUsize::new(1), Align::Start);
    assert!(layout.truncated());
    assert_eq!(heights(&layout), [130.0]);
    layout.rebreak(cache, 60.0, None, Align::Start);
    assert_eq!(heights(&layout), [120.0, 150.0, 120.0]);
    let span = StyleSpan {
        range: 0..1,
        style: style(&faces, 100.0),
    };
    for (new, text, height) in [("a", "a a a", 120.0), ("b", "a b a", 150.0)] {
        layout.edit(cache, 2..3, new, std::slice::from_ref(&span));
        assert_eq!(heights(&layout), [120.0, height, 120.0]);
        assert_eq!(heights(&layout), heights(&laid(text, 60.0)));
        assert_eq!(layout.height(), 240.0 + height);
    }
}

#[test]
fn a_box_raises_its_line_above_a_set_height() {
    let flow = ParagraphStyle {
        line_height: Some(150.0),
        ..ParagraphStyle::default()
    };
    let line = |size: InlineBox| {
        let layout = boxed("a\u{fffc}", size, &flow);
        let line = first(&layout);
        (line.baseline, line.height())
    };
    let (above, height) = line(low(1.0));
    assert_eq!(height, 150.0);
    let high = |ascent, descent| InlineBox {
        width: ADVANCE,
        ascent,
        descent,
    };
    // It fits in the room that the height leaves above and below the text.
    assert_eq!(line(high(above, 150.0 - above)), (above, 150.0));
    assert_eq!(line(high(300.0, 0.0)), (300.0, 450.0 - above));
    assert_eq!(line(high(0.0, 300.0)), (above, above + 300.0));
    // The height lies about the first text, not about a box before it.
    let [mono, ..] = faces();
    let mut small = style(&[&mono], 5.0);
    small.inline_box = Some(low(1.0));
    let spans = [(0..3, small), (3..4, style(&[&mono], MONO))];
    let spans = spans.map(|(range, style)| StyleSpan { range, style });
    let layout = ParagraphLayout::new(&mut ShapeCache::new(), "\u{fffc}a", &spans, &flow);
    assert_eq!(first(&layout).baseline, above);
    // An ellipsis that hides a box leaves the line as high as is set.
    let flow = ParagraphStyle {
        max_lines: NonZeroUsize::new(1),
        max_width: 2.5 * ADVANCE,
        ..flow
    };
    let layout = boxed("a\u{fffc} bcd", high(300.0, 0.0), &flow);
    assert!(layout.truncated());
    assert_eq!((boxes(&layout), layout.height()), (vec![vec![]], 150.0));
}

#[test]
fn every_line_height_gives_finite_positions() {
    let [mono, ..] = faces();
    let height = |set: f32, size: f32| {
        let layout = leaded("ab\ncd", &[&mono], &[(5, size)], Some(set), f32::INFINITY);
        let line = layout.lines().last().expect("a line");
        assert!(line.baseline.is_finite() && line.line_gap.is_finite());
        // The last line is found below them all.
        assert!(layout.hit_test(0.0, f32::MAX).offset >= 3);
        layout.height()
    };
    for size in [0.0, 16.0, 1e9] {
        for set in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -5.0, 0.0] {
            assert_eq!(height(set, size), 0.0);
        }
        assert_eq!(height(1e30, size), 2.0 * 65_535.0);
        assert_eq!(height(f32::MIN_POSITIVE, size), 0.0);
        assert_eq!(height(20.5, size), 41.0);
    }
    // The line of an empty text without a style is as high as is set.
    let layout = leaded("", &[&mono], &[], Some(20.0), 1e4);
    assert_eq!((layout.height(), first(&layout).baseline), (20.0, 10.0));
}

/// [`mono`] by `flow`, its first lines `indent` advances in.
fn indented(text: &str, indent: f32, flow: ParagraphStyle) -> ParagraphLayout {
    let indent = indent * ADVANCE;
    boxed(text, low(0.0), &ParagraphStyle { indent, ..flow })
}

#[test]
fn an_indent_moves_the_first_line_of_each_paragraph() {
    let chars = |chars: f32| wide(chars * ADVANCE);
    let text = "aaa bbb ccc";
    let layout = indented(text, 2.0, chars(7.0));
    assert_eq!(texts(&layout, text), ["aaa ", "bbb ccc"]);
    assert_eq!(lefts(&layout)[0][..3], [2.0, 3.0, 4.0]);
    assert_eq!(lefts(&layout)[1][0], 0.0);
    let widths: Vec<f32> = layout.lines().map(|line| line.content_width()).collect();
    assert_eq!(widths, [5.0 * ADVANCE, 7.0 * ADVANCE]);
    // It counts in the width of an unwrapped layout, and may be negative.
    let unwrapped = ParagraphStyle::default();
    assert_eq!(indented(text, 2.0, unwrapped).width(), 13.0 * ADVANCE);
    assert_eq!(indented(text, -2.0, unwrapped).width(), 9.0 * ADVANCE);
    let layout = indented(text, -2.0, chars(5.0));
    assert_eq!(texts(&layout, text), ["aaa bbb ", "ccc"]);
    assert_eq!([lefts(&layout)[0][0], lefts(&layout)[1][0]], [-2.0, 0.0]);
    // Another width keeps it.
    let mut again = layout.clone();
    again.rebreak(&mut ShapeCache::new(), 7.0 * ADVANCE, None, Align::Start);
    let new = indented(text, -2.0, chars(7.0));
    assert_eq!(
        (texts(&again, text), lefts(&again)),
        (texts(&new, text), lefts(&new))
    );
    // A line separator starts no paragraph.
    let first_lefts = |text: &str| -> Vec<f32> {
        let lines = lefts(&indented(text, 2.0, chars(9.0))).into_iter();
        lines.map(|line| line[0]).collect()
    };
    assert_eq!(first_lefts("a\nb\u{2028}c\u{2029}d"), [2.0, 2.0, 0.0, 2.0]);
    // Empty lines, which draw nothing, have carets there.
    for (text, x) in [("", 2.0), ("a\n", 2.0), ("a\u{2028}", 0.0)] {
        let layout = indented(text, 2.0, chars(9.0));
        let caret = layout.caret(Cursor {
            offset: text.len(),
            affinity: Affinity::Downstream,
        });
        assert_eq!(caret.primary.x, x * ADVANCE, "{text:?}");
    }
    // Lines align and justify beside it, right to left on the right.
    let aligned = |text: &str, align, indent| {
        let flow = ParagraphStyle {
            align,
            ..chars(7.0)
        };
        lefts(&indented(text, indent, flow)).remove(0)
    };
    assert_eq!(aligned("aaa", Align::End, 2.0), [4.0, 5.0, 6.0]);
    assert_eq!(aligned("aaa", Align::Center, 2.0), [3.0, 4.0, 5.0]);
    assert_eq!(
        aligned("aa aa aa", Align::Justify, 1.0)[..5],
        [1.0, 2.0, 3.0, 5.0, 6.0]
    );
    assert_eq!(aligned("\u{5d0}\u{5d1}", Align::Start, 2.0), [3.0, 4.0]);
    assert_eq!(aligned("\u{5d0}\u{5d1}", Align::End, 2.0), [0.0, 1.0]);
    // A tab goes to the stops of the other lines, so the text after the label
    // of a hanging item to their start.
    assert_eq!(aligned("a\tb", Align::Start, 2.0)[0], 2.0);
    let one = |text, indent| lefts(&indented(text, indent, unwrapped)).remove(0);
    assert_eq!(one("a\tb", 2.0), [2.0, 8.0]);
    assert_eq!(one("1.\tab", -4.0), [-4.0, -3.0, 0.0, 1.0]);
    // It takes room from an ellipsis too, and all of the line's.
    let limited = ParagraphStyle {
        max_lines: NonZeroUsize::new(1),
        ..chars(7.0)
    };
    assert_eq!(lefts(&indented(text, 2.0, limited)), [[2.0, 3.0, 4.0, 5.0]]);
    let layout = indented("ab", 3.0, chars(1.0));
    assert_eq!(lefts(&layout), [[3.0], [0.0]]);
    assert_eq!(first(&layout).content_width(), 4.0 * ADVANCE);
}

#[test]
fn an_indent_lies_as_a_box_before_the_text() {
    let pieces = plain_pieces();
    let mut random = Random(0x6a09_e667_f3bc_c909);
    let limits = [None, None, NonZeroUsize::new(1), NonZeroUsize::new(2)];
    let aligns = [Align::Start, Align::Center, Align::End];
    let mut lines = 0;
    for _ in 0..400 {
        let count = 1 + random.below(24);
        let mut text: String = (0..count).map(|_| random.of(&pieces)).collect();
        text.push('x');
        // A word joiner keeps each box with the letter that follows it.
        let after = |before: &str| -> String {
            let paragraphs = bidi::paragraphs(&text);
            paragraphs
                .flat_map(|range| [before, &text[range]])
                .collect()
        };
        let [text, boxed_text] = ["x", "\u{fffc}\u{2060}x"].map(after);
        let chars = random.of(&[0.0, 0.5, 2.0, 7.0]);
        let flow = ParagraphStyle {
            direction: random.of(&[None, Some(Direction::RightToLeft)]),
            max_lines: random.of(&limits),
            align: random.of(&aligns),
            ..wide(random.of(&[f32::INFINITY, 8.0, 9.5, 12.0, 20.0]) * ADVANCE)
        };
        let ours = indented(&text, chars, flow);
        let theirs = boxed(&boxed_text, low(chars), &flow);
        let drawn = |line: Line| -> (Vec<(u16, f32)>, f32) {
            let glyphs = line.runs().flat_map(|run| run.glyphs());
            let shown = glyphs.filter(|glyph| glyph.advance > 0.0);
            let glyphs = shown.map(|glyph| (glyph.id, glyph.x)).collect();
            (glyphs, line.content_width())
        };
        let (a, b): (Vec<_>, Vec<_>) = (
            ours.lines().map(drawn).collect(),
            theirs.lines().map(drawn).collect(),
        );
        assert_eq!(a, b, "{text:?} {chars} in, {flow:?}");
        lines += a.len();
    }
    assert!(lines > 700, "{lines}");
}

/// Builds a minimal SFNT font (em = 1000) with custom character->glyph mappings (advance 500 each)
/// plus optional GSUB and GPOS tables.
fn synthetic_sfnt(
    chars: &[(char, u16)],
    gsub: Option<Vec<u8>>,
    gpos: Option<Vec<u8>>,
    kern: Option<Vec<u8>>,
) -> FaceInstance {
    use crate::outline::glyf;
    use crate::tables::tests::{Bytes, sfnt};
    let count = chars.iter().map(|&(_, g)| g).max().unwrap_or(0) + 1;
    let mut hmtx = Bytes::default();
    hmtx.u16(500).i16(0);
    let mut glyphs = vec![vec![]];
    let contour = [(0, 0, true), (500, 0, true), (0, 500, true)].to_vec();
    for _ in 1..count {
        hmtx.u16(500).i16(0);
        glyphs.push(glyf::tests::simple_glyph(
            std::slice::from_ref(&contour),
            false,
        ));
    }
    let (glyf, loca, _) = glyf::tests::tables(&glyphs);
    let mut groups: Vec<_> = chars.to_vec();
    groups.sort_by_key(|&(c, _)| c);
    let mut cmap = Bytes::default();
    cmap.u16(0).u16(1).u16(3).u16(10).u32(12);
    cmap.u16(12)
        .u16(0)
        .u32(16 + 12 * groups.len() as u32)
        .u32(0)
        .u32(groups.len() as u32);
    for (c, g) in groups {
        cmap.u32(u32::from(c)).u32(u32::from(c)).u32(u32::from(g));
    }
    let mut head = Bytes::default();
    head.u32(0x0001_0000).bytes(&[0; 8]).u32(0x5f0f_3cf5);
    head.u16(0).u16(1000).bytes(&[0; 34]);
    let mut hhea = Bytes::default();
    hhea.u32(0x0001_0000).bytes(&[0; 30]).u16(count);
    let mut maxp = Bytes::default();
    maxp.u32(0x0000_5000).u16(count);
    let mut tables: Vec<(&[u8; 4], Vec<u8>)> = vec![
        (b"cmap", cmap.0),
        (b"glyf", glyf),
        (b"head", head.0),
        (b"hhea", hhea.0),
        (b"hmtx", hmtx.0),
        (b"loca", loca),
        (b"maxp", maxp.0),
    ];
    if let Some(t) = gsub {
        tables.push((b"GSUB", t));
    }
    if let Some(t) = gpos {
        tables.push((b"GPOS", t));
    }
    if let Some(t) = kern {
        tables.push((b"kern", t));
    }
    tables.sort_by_key(|&(tag, _)| tag);
    let face = crate::face::Face::parse(std::borrow::Cow::Owned(sfnt(0x0001_0000, &tables)), 0)
        .expect("valid synthetic sfnt");
    FaceInstance::new(std::sync::Arc::new(face), &[])
}

/// Wraps OpenType layout lookup subtables in a ScriptList (`DFLT`/`dflt`) + FeatureList (`tag`)
/// + LookupList header.
fn ot_table(tag: &[u8; 4], lookups: &[(u16, Vec<u8>)]) -> Vec<u8> {
    use crate::tables::tests::Bytes;
    // Header: major(2), minor(2), scriptList(2), featureList(2), lookupList(2) = 10
    let mut script_list = Bytes::default();
    script_list.u16(1).bytes(b"DFLT").u16(8);
    // Script table: defaultLangSys=4, langSysCount=0
    script_list.u16(4).u16(0);
    // LangSys: lookupOrder=0, reqFeatureIndex=0xFFFF, featureCount=1, featureIndex=0
    script_list.u16(0).u16(0xFFFF).u16(1).u16(0);

    let mut feature_list = Bytes::default();
    feature_list.u16(1).bytes(tag).u16(8);
    // Feature table: params=0, lookupCount=1, lookupListIndex=0
    feature_list.u16(0).u16(1).u16(0);

    let mut lookup_list = Bytes::default();
    let header_len = 2 + 2 * lookups.len();
    lookup_list.u16(lookups.len() as u16);
    let mut bodies = Vec::with_capacity(lookups.len());
    let mut off = header_len;
    for &(kind, ref subtable) in lookups {
        lookup_list.u16(off as u16);
        let mut lk = Bytes::default();
        // Lookup: type, flag=0, subTableCount=1, offset=8
        lk.u16(kind).u16(0).u16(1).u16(8);
        lk.bytes(subtable);
        off += lk.0.len();
        bodies.push(lk.0);
    }
    for b in bodies {
        lookup_list.bytes(&b);
    }

    let script_off = 10usize;
    let feat_off = script_off + script_list.0.len();
    let lk_off = feat_off + feature_list.0.len();
    let mut out = Bytes::default();
    out.u16(1)
        .u16(0)
        .u16(script_off as u16)
        .u16(feat_off as u16)
        .u16(lk_off as u16);
    out.bytes(&script_list.0)
        .bytes(&feature_list.0)
        .bytes(&lookup_list.0);
    out.0
}

#[test]
fn singles_table_evicts_entry_when_learn_opens_it() {
    use crate::tables::tests::Bytes;
    // Ligature: U+4E00 (1) + U+4E01 (2) -> glyph 3.
    let mut sub = Bytes::default();
    // LigatureSubstFormat1: fmt=1, covOff=8, ligSetCount=1, ligSetOff=14
    sub.u16(1).u16(8).u16(1).u16(14);
    // CoverageFormat1 at 8 (len 6): fmt=1, count=1, gid=1
    sub.u16(1).u16(1).u16(1);
    // LigatureSet at 14 (len 4): count=1, ligOff=4
    sub.u16(1).u16(4);
    // Ligature at 18: ligGlyph=3, compCount=2, comp=[2]
    sub.u16(3).u16(2).u16(2);
    let gsub = ot_table(b"liga", &[(4, sub.0)]);
    let face = synthetic_sfnt(
        &[('\u{4e00}', 1), ('\u{4e01}', 2), ('\u{4e02}', 3)],
        Some(gsub),
        None,
        None,
    );
    let mut cache = ShapeCache::new();
    let s = style(&[&face], 100.0);
    let flow = wide(f32::INFINITY);

    // Step 1: cache U+4E00 as a standalone single-char unit in SinglesTable.
    let single = "\u{4e00}";
    let _ = ParagraphLayout::new(
        &mut cache,
        single,
        &[StyleSpan {
            range: 0..single.len(),
            style: s.clone(),
        }],
        &flow,
    );

    // Step 2: lay out U+4E00 U+4E01 so `learn` transitions U+4E00 to State::Open and evicts it.
    let pair = "\u{4e00}\u{4e01}";
    let layout = ParagraphLayout::new(
        &mut cache,
        pair,
        &[StyleSpan {
            range: 0..pair.len(),
            style: s.clone(),
        }],
        &flow,
    );
    let ids: Vec<u16> = first(&layout)
        .runs()
        .flat_map(|r| r.glyphs())
        .map(|g| g.id)
        .collect();
    assert_eq!(ids, [3]);

    // Step 3: lay out again to confirm no stale SinglesTable entry causes an infinite loop or wrong glyph.
    let again = ParagraphLayout::new(
        &mut cache,
        pair,
        &[StyleSpan {
            range: 0..pair.len(),
            style: s,
        }],
        &flow,
    );
    let ids2: Vec<u16> = first(&again)
        .runs()
        .flat_map(|r| r.glyphs())
        .map(|g| g.id)
        .collect();
    assert_eq!(ids2, [3]);
}

#[test]
fn rebreak_after_mid_dependent_unit_matches_fresh_layout() {
    use crate::tables::tests::Bytes;
    // ' ' = 1, 'a' = 2, 'b' = 3.
    // Lookup 0: ChainContextPosFormat3 (backtrack=[' '], input=['b']) -> applies lookup 1 at seq 0.
    // Lookup 1: SinglePosFormat1 (gid=3, valueFormat=XAdvance(4), xAdvance=+300).
    let mut single_pos = Bytes::default();
    single_pos.u16(1).u16(8).u16(4).i16(300);
    // CoverageFormat1 at 8: gid=3
    single_pos.u16(1).u16(1).u16(3);

    let mut ctx = Bytes::default();
    // Format 3: fmt=3, backCount=1, backCov=18, inCount=1, inCov=24, laCount=0, posCount=1, seq=0, lkIdx=1
    ctx.u16(3)
        .u16(1)
        .u16(18)
        .u16(1)
        .u16(24)
        .u16(0)
        .u16(1)
        .u16(0)
        .u16(1);
    // Backtrack coverage at 18: gid=1 (' ')
    ctx.u16(1).u16(1).u16(1);
    // Input coverage at 24: gid=3 ('b')
    ctx.u16(1).u16(1).u16(3);

    let gpos = ot_table(b"kern", &[(8, ctx.0), (1, single_pos.0)]);
    let face = synthetic_sfnt(&[(' ', 1), ('a', 2), ('b', 3)], None, Some(gpos), None);
    let mut cache = ShapeCache::new();
    let s = style(&[&face], 100.0);
    let text = "aa bb";
    let spans = [StyleSpan {
        range: 0..text.len(),
        style: s,
    }];

    // First lay out unwrapped so "bb" is shaped right after ' ' (`edge.back == true`, `left == MID`).
    let mut rebroken = ParagraphLayout::new(&mut cache, text, &spans, &wide(f32::INFINITY));
    let unwrapped_w = first(&rebroken).content_width();
    // At 100px / 1000 upm: 'a'=50, ' '=50, 'b'=50 (+30 after ' ').
    // Unwrapped = 50+50+50+80+50 = 280.
    assert_eq!(unwrapped_w, 280.0);

    // Rebreak to 160px so "bb" wraps to line 2 (no longer preceded by ' ' -> 'b' is 50, "bb" is 100).
    rebroken.rebreak(&mut cache, 160.0, None, Align::Start);
    let fresh = ParagraphLayout::new(&mut cache, text, &spans, &wide(160.0));
    assert_eq!(rebroken.line_count(), 2);
    assert_eq!(rebroken.line_count(), fresh.line_count());
    for (a, b) in rebroken.lines().zip(fresh.lines()) {
        assert_eq!(a.range, b.range);
        assert_eq!(a.content_width(), b.content_width());
        let ga: Vec<_> = a.runs().flat_map(|r| r.glyphs()).collect();
        let gb: Vec<_> = b.runs().flat_map(|r| r.glyphs()).collect();
        assert_eq!(ga, gb);
    }
    assert_eq!(lines(&rebroken)[1].content_width(), 100.0);
}

#[test]
fn rtl_cross_unit_kerning_matches_whole_run_shaping() {
    use crate::tables::kern::tests::{pairs, table};
    // Cross-unit RTL kerning: unit 1 is "\u{10900} ", unit 2 is "\u{10901}".
    // Kern pair (' ', '\u{10901}', 120) sits right across the unit boundary.
    let mut rows = vec![(1u16, 3u16, 120i16), (2u16, 1u16, 80i16)];
    rows.sort();
    let kern = table(false, &[(1, 0, pairs(&rows))]);
    let face = synthetic_sfnt(
        &[(' ', 1), ('\u{10900}', 2), ('\u{10901}', 3)],
        None,
        None,
        Some(kern),
    );
    let mut cache = ShapeCache::new();
    let text = "\u{10900} \u{10901}";
    let size = 100.0;
    let flow = ParagraphStyle {
        direction: Some(Direction::RightToLeft),
        max_width: f32::INFINITY,
        ..ParagraphStyle::default()
    };
    let layout = ParagraphLayout::new(
        &mut cache,
        text,
        &[StyleSpan {
            range: 0..text.len(),
            style: style(&[&face], size),
        }],
        &flow,
    );
    let line = first(&layout);
    let laid: Vec<_> = line.runs().flat_map(|r| r.glyphs()).collect();

    // Whole-run reference shaping.
    let shaped = cache.shape(
        &face,
        &crate::shape::Run {
            text,
            range: 0..text.len(),
            script: Script::Phoenician,
            language: "",
            direction: Direction::RightToLeft,
            size: size.round() as u16,
        },
        &[],
    );
    let scale = size / f32::from(shaped.units_per_em);
    let mut pen = 0.0f32;
    let expected: Vec<_> = shaped
        .glyphs
        .iter()
        .map(|g| {
            let x = pen + g.x_offset as f32 * scale;
            pen += g.x_advance as f32 * scale;
            (g.glyph, g.cluster as usize, x, g.x_advance as f32 * scale)
        })
        .collect();
    let actual: Vec<_> = laid
        .iter()
        .map(|g| (g.id, g.cluster, g.x, g.advance))
        .collect();
    assert_eq!(actual.len(), expected.len());
    for (a, e) in actual.iter().zip(expected.iter()) {
        assert_eq!((a.0, a.1), (e.0, e.1));
        assert!((a.2 - e.2).abs() < 1e-3, "x mismatch: {a:?} vs {e:?}");
        assert!((a.3 - e.3).abs() < 1e-3, "adv mismatch: {a:?} vs {e:?}");
    }
    // Also confirm `Drawn::left()` / cluster edges agree via `line.clusters()`.
    let clusters: Vec<_> = line.clusters().collect();
    assert_eq!(clusters.len(), 3);
    assert!(
        clusters
            .windows(2)
            .all(|w| (w[0].right - w[1].left).abs() < 1e-3)
    );
}

#[test]
fn singles_fast_path_breaks_when_first_char_triggers_break() {
    let face = synthetic_sfnt(&[('a', 1), ('\u{4e00}', 2)], None, None, None);
    let mut cache = ShapeCache::new();
    let s = style(&[&face], 100.0);
    // Warm SinglesTable with U+4E00 (adv = 50px at 100px / 1000 upm).
    let warm = "\u{4e00}";
    let _ = ParagraphLayout::new(
        &mut cache,
        warm,
        &[StyleSpan {
            range: 0..warm.len(),
            style: s.clone(),
        }],
        &wide(f32::INFINITY),
    );
    // Width 60px fits 'a' (50px) but not 'a' + U+4E00 (100px).
    // Walking "a\u{4e00}\u{4e00}" enters the singles fast path at U+4E00 where break fires on the very first char.
    let text = "a\u{4e00}\u{4e00}";
    let layout = ParagraphLayout::new(
        &mut cache,
        text,
        &[StyleSpan {
            range: 0..text.len(),
            style: s,
        }],
        &wide(60.0),
    );
    assert_eq!(texts(&layout, text), ["a", "\u{4e00}", "\u{4e00}"]);
}

#[test]
fn hit_test_handles_infinities_and_negative_cluster_widths() {
    // Fast ASCII HitRow.
    let ascii = mono("hello world", f32::INFINITY);
    assert_eq!(ascii.hit_test(f32::NEG_INFINITY, 0.0).offset, 0);
    assert_eq!(ascii.hit_test(-1e20, 0.0).offset, 0);
    assert_eq!(ascii.hit_test(f32::INFINITY, 0.0).offset, 11);
    assert_eq!(ascii.hit_test(1e20, 0.0).offset, 11);

    // Full Row -> HitRow (RTL).
    let rtl = directed("\u{5d0}\u{5d1}\u{5d2}", f32::INFINITY, None);
    let _ = rtl.hit_test(f32::NEG_INFINITY, 0.0);
    let _ = rtl.hit_test(f32::INFINITY, 0.0);
    let _ = rtl.hit_test(-1e20, 0.0);
    let _ = rtl.hit_test(1e20, 0.0);

    // Negative letter spacing producing negative cluster widths (non-monotonic right edges).
    let neg = apart("abcd", &[(4, -2.0)], f32::INFINITY);
    for x in [
        f32::NEG_INFINITY,
        -1e20,
        -10.0 * ADVANCE,
        -ADVANCE,
        0.0,
        ADVANCE,
        10.0 * ADVANCE,
        1e20,
        f32::INFINITY,
    ] {
        let hit = neg.hit_test(x, 0.0);
        assert!(hit.offset <= 4);
    }
}

#[test]
#[should_panic(expected = "style spans must cover the text")]
fn new_with_empty_spans_on_non_empty_text_panics() {
    let _ = ParagraphLayout::new(&mut ShapeCache::new(), "abc", &[], &wide(f32::INFINITY));
}

#[test]
#[should_panic(expected = "style spans must partition the text in order")]
fn new_with_non_contiguous_spans_panics() {
    let [mono, ..] = faces();
    let s = style(&[&mono], MONO);
    let spans = [
        StyleSpan {
            range: 0..1,
            style: s.clone(),
        },
        StyleSpan {
            range: 2..3,
            style: s,
        },
    ];
    let _ = ParagraphLayout::new(&mut ShapeCache::new(), "abc", &spans, &wide(f32::INFINITY));
}

#[test]
#[should_panic(expected = "style spans must cover the text")]
fn new_with_out_of_bounds_span_panics() {
    let [mono, ..] = faces();
    let spans = [StyleSpan {
        range: 0..2,
        style: style(&[&mono], MONO),
    }];
    let _ = ParagraphLayout::new(&mut ShapeCache::new(), "abc", &spans, &wide(f32::INFINITY));
}

#[test]
#[should_panic(expected = "a style span must end on a character boundary")]
fn new_with_non_char_boundary_span_panics() {
    let [mono, ..] = faces();
    let spans = [StyleSpan {
        range: 0..1,
        style: style(&[&mono], MONO),
    }];
    let _ = ParagraphLayout::new(&mut ShapeCache::new(), "é", &spans, &wide(f32::INFINITY));
}

#[test]
#[should_panic(expected = "an edit's range must lie on character boundaries")]
fn edit_with_non_char_boundary_range_panics() {
    let mut layout = mono("é", f32::INFINITY);
    layout.edit(&mut ShapeCache::new(), 0..1, "", &[]);
}

#[test]
fn units_bytes_counts_metadata_and_prose_compacts_lays() {
    let mut u = super::units::Units::default();
    let empty_bytes = u.bytes();
    let [mono, ..] = faces();
    let _ = u.look(&mono, 100, "en", &[]);
    assert!(u.bytes() > empty_bytes);

    let mut cache = ShapeCache::new();
    let mut text = "a".to_string();
    let mut layout = ParagraphLayout::new(
        &mut cache,
        &text,
        &[StyleSpan {
            range: 0..1,
            style: style(&[&mono], 10.0),
        }],
        &wide(f32::INFINITY),
    );
    for i in 1..=270u16 {
        let size = 10.0 + f32::from(i);
        let next = "a".to_string();
        layout.edit(
            &mut cache,
            0..text.len(),
            &next,
            &[StyleSpan {
                range: 0..next.len(),
                style: style(&[&mono], size),
            }],
        );
        text = next;
    }
    assert!(
        layout.lays_len() <= 256,
        "lays grew to {}",
        layout.lays_len()
    );
}

#[test]
fn steady_flips_offending_voice_to_whole_after_restart_cap() {
    let [mono, ..] = faces();
    let mut machine = super::walk::Machine::new();
    let look = machine.units.look(&mono, 100, "en", &[]);
    let lay = super::marks::Lay {
        instance: Some(mono),
        look: Some(look),
        ..super::marks::Lay::default()
    };
    let voice = machine.units.voice(&lay, Script::Latin);
    let mut rounds = 0u32;
    let res = machine.steady(|m| {
        if m.units.is_whole(voice) {
            return Ok(());
        }
        rounds += 1;
        Err(super::walk::Hard::Astray(voice))
    });
    assert!(res.is_ok());
    assert!(machine.units.is_whole(voice));
    assert_eq!(rounds, 32);
}

#[test]
fn empty_within_edit_drops_stale_frame_at_zero() {
    let [mono, ..] = faces();
    let flow = ParagraphStyle {
        line_height: Some(32.0),
        max_width: f32::INFINITY,
        ..ParagraphStyle::default()
    };
    let mut cache = ShapeCache::new();
    let mut layout = ParagraphLayout::new(&mut cache, "", &[], &flow);
    let inserted = "hello";
    layout.edit(
        &mut cache,
        0..0,
        inserted,
        &[StyleSpan {
            range: 0..inserted.len(),
            style: style(&[&mono], MONO),
        }],
    );
    assert!(!layout.frame_offsets().contains(&inserted.len()));
    let fresh = ParagraphLayout::new(
        &mut cache,
        inserted,
        &[StyleSpan {
            range: 0..inserted.len(),
            style: style(&[&mono], MONO),
        }],
        &flow,
    );
    assert_eq!(layout.height(), fresh.height());
    assert_eq!(
        first(&layout).content_width(),
        first(&fresh).content_width()
    );
}

#[test]
fn build_rebreak_cache_computes_line_height_after_marking() {
    let [mono, _, neue, _] = faces();
    let text = "abc \u{5d0}\u{5d1} def";
    let mut cache = ShapeCache::new();
    let flow = ParagraphStyle {
        max_width: f32::INFINITY,
        ..ParagraphStyle::default()
    };
    let spans = [StyleSpan {
        range: 0..text.len(),
        style: style(&[&mono, &neue], MONO),
    }];
    let mut rebroken = ParagraphLayout::new(&mut cache, text, &spans, &flow);
    rebroken.rebreak(&mut cache, 2.0 * ADVANCE, None, Align::Start);
    let fresh = ParagraphLayout::new(&mut cache, text, &spans, &wide(2.0 * ADVANCE));
    assert_eq!(rebroken.height(), fresh.height());
    assert_eq!(rebroken.line_count(), fresh.line_count());
}

#[test]
fn first_over_hint_matches_linear_scan() {
    use super::paragraph::first_over_hint;
    let arrays: [&[i32]; 4] = [
        &[],
        &[10],
        &[0, 5, 5, 10, 10, 10, 20, 30],
        &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
    ];
    for px in arrays {
        for start in 0..=px.len().saturating_add(2) {
            for goal in [-5i64, 0, 4, 5, 6, 9, 10, 11, 20, 30, 100] {
                let expected = if start >= px.len() {
                    px.len()
                } else {
                    px[start..]
                        .iter()
                        .position(|&p| i64::from(p) > goal)
                        .map_or(px.len(), |off| start + off)
                };
                for hint in [0, 1, 2, 3, 5, 8, 12, 100] {
                    assert_eq!(
                        first_over_hint(px, start, goal, hint),
                        expected,
                        "px={px:?} start={start} goal={goal} hint={hint}"
                    );
                }
            }
        }
    }
}

#[test]
fn drawn_compacts_to_24_bytes_with_lossless_wide_spill() {
    use super::draw::{Drawn, WIDE_Y, WideTable, add_off, pack_drawn, y_off_of};
    assert_eq!(std::mem::size_of::<Drawn>(), 24);
    let mut wide: WideTable = None;
    let mut glyphs = Vec::new();
    // Normal glyph stays inline with zero heap spill.
    glyphs.push(pack_drawn(100, 0, 1, 0, 500, 120, -45, 0, &mut wide));
    assert!(wide.is_none());
    assert_eq!(y_off_of(&glyphs[0], 0, None), (120, -45));
    // `y == i16::MIN` spills losslessly.
    glyphs.push(pack_drawn(
        200,
        1,
        2,
        0,
        500,
        i32::from(WIDE_Y),
        7,
        1,
        &mut wide,
    ));
    assert_eq!(
        y_off_of(&glyphs[1], 1, wide.as_deref().map(Vec::as_slice)),
        (i32::from(WIDE_Y), 7)
    );
    // Out-of-range `y` and `off` spill losslessly.
    glyphs.push(pack_drawn(300, 2, 3, 0, 500, 40_000, -40_000, 2, &mut wide));
    assert_eq!(
        y_off_of(&glyphs[2], 2, wide.as_deref().map(Vec::as_slice)),
        (40_000, -40_000)
    );
    // `add_off` crossing `i16::MAX` spills inline glyph 0 preserving its `y`.
    add_off(&mut glyphs[0], &mut wide, 0, 35_000);
    assert_eq!(
        y_off_of(&glyphs[0], 0, wide.as_deref().map(Vec::as_slice)),
        (120, 34_955)
    );
    // Updating an already-spilled entry preserves `y` and updates `off`.
    add_off(&mut glyphs[2], &mut wide, 2, -500);
    assert_eq!(
        y_off_of(&glyphs[2], 2, wide.as_deref().map(Vec::as_slice)),
        (40_000, -40_500)
    );
    // Verify exact inline/spill boundaries of the branchless range check in `pack_drawn`.
    let mut b_wide: WideTable = None;
    for (idx, (y, off, should_spill)) in [
        (i32::from(i16::MIN), 0, true),
        (i32::from(i16::MIN) + 1, i32::from(i16::MIN), false),
        (i32::from(i16::MAX), i32::from(i16::MAX), false),
        (i32::from(i16::MAX) + 1, 0, true),
        (0, i32::from(i16::MIN) - 1, true),
        (0, i32::from(i16::MAX) + 1, true),
    ]
    .into_iter()
    .enumerate()
    {
        let g = pack_drawn(0, 0, 1, 0, 0, y, off, idx, &mut b_wide);
        assert_eq!(g.y == WIDE_Y, should_spill, "y={y} off={off}");
        assert_eq!(
            y_off_of(&g, idx, b_wide.as_deref().map(Vec::as_slice)),
            (y, off),
            "y={y} off={off}"
        );
    }
}

#[test]
fn row_from_set_reads_spilled_wide_offsets_in_cells_of() {
    use super::draw::{Part, Set, WIDE_Y, pack_drawn, y_off_of};
    use super::marks::{Kind, Lay, Mark};
    use super::row::Row;
    use super::tabs::TabStops;
    use super::walk::Road;
    let scale = 1_000i64;
    let lays = [Lay {
        scale,
        ..Lay::default()
    }];
    let marks = [Mark {
        at: 0,
        lay: 0,
        within: false,
        open: false,
        level: 0,
        base: 0,
        kind: Kind::Text,
    }];
    let tabs = TabStops::default();
    let road = Road {
        text: "ab",
        marks: &marks,
        lays: &lays,
        tabs: &tabs,
        indent: 0,
        rest: None,
    };
    let mut wide = None;
    let g0 = pack_drawn(0, 0, 1, 0, 1_000, 0, 0, 0, &mut wide);
    let g1 = pack_drawn(
        (1_000 + 40_000) * scale,
        1,
        2,
        0,
        1_000,
        40_000,
        40_000,
        1,
        &mut wide,
    );
    assert_eq!(g1.y, WIDE_Y);
    assert_eq!(
        wide.as_deref().map(Vec::as_slice).map(|w| w[0].idx),
        Some(1)
    );
    let set = Set {
        parts: vec![Part {
            first: 0,
            end: 2,
            at: 0,
            until: 2,
            x: 0,
            width: 2_000 * scale,
            level: 0,
            back: false,
            lay: 0,
            script: Script::Latin,
            kind: Kind::Text,
        }],
        wide,
        start: 0,
        until: 2,
        indent: 0,
        width: 2_000 * scale,
        cut: false,
        single_graphemes: true,
        ascii_only: true,
    };
    let row = Row::from_set(&road, 0, 2, 0, None, vec![g0, g1], set);
    assert_eq!(row.cells.len(), 2);
    // If `row.wide` were unset during `cells_of`, `g1.left_at` would drop `off = 40_000` to `0`.
    assert_eq!(row.cells[0].width, 1_000 * scale);
    assert_eq!(row.cells[1].x, 1_000 * scale);
    assert_eq!(row.cells[1].width, 1_000 * scale);
    assert_eq!(
        y_off_of(&row.glyphs[1], 1, row.wide.as_deref().map(Vec::as_slice)),
        (40_000, 40_000)
    );
}

#[test]
fn row_from_set_preserves_spilled_wide_offsets_across_bidi_order_and_turn() {
    use super::draw::{Part, Set, WIDE_Y, pack_drawn, y_off_of};
    use super::marks::{Kind, Lay, Mark};
    use super::row::Row;
    use super::tabs::TabStops;
    use super::walk::Road;
    let scale = 1_000i64;
    let lays = [Lay {
        scale,
        back: true,
        ..Lay::default()
    }];
    let marks = [Mark {
        at: 0,
        lay: 0,
        within: false,
        open: false,
        level: 1,
        base: 0,
        kind: Kind::Text,
    }];
    let tabs = TabStops::default();
    // RTL run (`level = 1`, `back = true`) inside LTR paragraph (`base = 0`), with trailing space.
    // `Set::order` splits before the space (reading `set.wide`) and calls `Part::turn` (reading `set.wide`).
    let text = "\u{5d0} ";
    let space_at = "\u{5d0}".len() as u32;
    let total = text.len() as u32;
    let road = Road {
        text,
        marks: &marks,
        lays: &lays,
        tabs: &tabs,
        indent: 0,
        rest: None,
    };
    let mut wide = None;
    let g0_off = 40_000i32;
    let g1_off = 35_000i32;
    // In RTL order before `arrange`: g0 ends at 1000*scale (`left = -1000*scale`), g1 ends at 1500*scale (`left = -1500*scale`).
    let g0 = pack_drawn(
        (-1_000 + i64::from(g0_off)) * scale,
        0,
        1,
        0,
        1_000,
        40_000,
        g0_off,
        0,
        &mut wide,
    );
    let g1 = pack_drawn(
        (-1_500 + i64::from(g1_off)) * scale,
        space_at,
        2,
        0,
        500,
        41_000,
        g1_off,
        1,
        &mut wide,
    );
    assert_eq!(g0.y, WIDE_Y);
    assert_eq!(g1.y, WIDE_Y);
    let set = Set {
        parts: vec![Part {
            first: 0,
            end: 2,
            at: 0,
            until: total,
            x: 0,
            width: 1_500 * scale,
            level: 1,
            back: true,
            lay: 0,
            script: Script::Hebrew,
            kind: Kind::Text,
        }],
        wide,
        start: 0,
        until: total,
        indent: 0,
        width: 1_500 * scale,
        cut: false,
        single_graphemes: true,
        ascii_only: false,
    };
    let row = Row::from_set(&road, 0, total, 0, None, vec![g0, g1], set);
    assert_eq!(row.parts.len(), 2);
    // Split width at `space_at` uses `-g0.left_at(...)` = 1000 * scale (would be -39_000*scale if `set.wide` were empty).
    assert_eq!(row.parts[0].width, 1_000 * scale);
    assert_eq!(row.parts[1].width, 500 * scale);
    assert!(!row.parts[1].back);
    // Turned trailing space glyph must preserve its spilled `(y, off)` and sit at `left = 1000 * scale`.
    assert_eq!(
        y_off_of(&row.glyphs[1], 1, row.wide.as_deref().map(Vec::as_slice)),
        (41_000, g1_off)
    );
    assert_eq!(
        row.glyphs[1].left_at(&road, 1, row.wide.as_deref().map(Vec::as_slice)),
        1_000 * scale
    );
}

#[test]
fn mark_ascii_plain_handles_cached_fallback_and_over_eight_runs() {
    let [mono, ..] = faces();
    let a_only = synthetic_sfnt(&[('a', 1)], None, None, None);
    let mut cache = ShapeCache::new();
    // Long ASCII text (> 32 B) exercising the `[u16; 128]` byte->face cache across 2 runs.
    let long_text = format!("{}{}", "a".repeat(20), "b".repeat(24));
    let long_spans = [StyleSpan {
        range: 0..long_text.len(),
        style: style(&[&a_only, &mono], 16.0),
    }];
    let long_layout = ParagraphLayout::new(&mut cache, &long_text, &long_spans, &wide(800.0));
    let long_runs = first_runs(&long_layout);
    assert_eq!(long_runs.len(), 2);
    assert_eq!(long_runs[0].face, &a_only);
    assert_eq!(long_runs[0].len(), 20);
    assert_eq!(long_runs[1].face, &mono);
    assert_eq!(long_runs[1].len(), 24);
    // Alternating text producing 20 runs (> MAX_RUNS = 8), falling back cleanly to `mark_all`.
    let many_text = "ab".repeat(10);
    let many_spans = [StyleSpan {
        range: 0..many_text.len(),
        style: style(&[&a_only, &mono], 16.0),
    }];
    let many_layout = ParagraphLayout::new(&mut cache, &many_text, &many_spans, &wide(800.0));
    let many_runs = first_runs(&many_layout);
    assert_eq!(many_runs.len(), 20);
    for (idx, run) in many_runs.iter().enumerate() {
        assert_eq!(run.face, if idx % 2 == 0 { &a_only } else { &mono });
        assert_eq!(run.len(), 1);
    }
}

#[test]
fn unit_negative_advance_disables_streaming_hit_and_caret() {
    let [mono, ..] = faces();
    let text = "alpha beta gamma delta epsilon";
    let mut cache = ShapeCache::new();
    let spans = [StyleSpan {
        range: 0..text.len(),
        style: style(&[&mono], MONO),
    }];
    let layout = ParagraphLayout::new(&mut cache, text, &spans, &wide(400.0));
    assert_eq!(layout.stream_negative_advance_probe(0), (true, true));
}

#[test]
fn soa_rebreak_matches_fresh_across_edge_cases() {
    let [mono, _, neue, _] = faces();
    let cases: [(&str, &[&FaceInstance], f32); 6] = [
        (
            "one two three four five six   seven\neight nine ten",
            &[&mono],
            0.0,
        ),
        (
            "first line   \n\nsecond\twith\ttab\n   trailing   ",
            &[&mono],
            12.0,
        ),
        (
            "plain ascii paragraph\nwith \u{5d0}\u{5d1}\u{5d2} bidi inside",
            &[&mono, &neue],
            0.0,
        ),
        (
            "日本語のテキストを折り返すテスト文章です。",
            &[&mono, &neue],
            0.0,
        ),
        ("unspaced\n\n\nlines", &[&mono], 0.0),
        ("Open file", &[&mono], 0.0),
    ];
    let widths = [
        f32::INFINITY,
        300.0,
        90.0,
        40.0,
        0.0,
        -10.0,
        f32::NAN,
        150.0,
    ];
    let mut cache = ShapeCache::new();
    for (text, chain, indent) in cases {
        let spans = [StyleSpan {
            range: 0..text.len(),
            style: style(chain, MONO),
        }];
        let base_flow = ParagraphStyle {
            max_width: f32::INFINITY,
            indent,
            ..ParagraphStyle::default()
        };
        let mut rebroken = ParagraphLayout::new(&mut cache, text, &spans, &base_flow);
        for w in widths {
            rebroken.rebreak(&mut cache, w, None, Align::Start);
            let fresh = ParagraphLayout::new(
                &mut cache,
                text,
                &spans,
                &ParagraphStyle {
                    max_width: w,
                    indent,
                    ..ParagraphStyle::default()
                },
            );
            assert_eq!(
                rebroken.line_count(),
                fresh.line_count(),
                "text={text:?} w={w}"
            );
            for (got, want) in rebroken.lines().zip(fresh.lines()) {
                assert_eq!(got.range, want.range, "text={text:?} w={w}");
                assert_eq!(got.width, want.width, "text={text:?} w={w}");
                assert_eq!(
                    got.content_width(),
                    want.content_width(),
                    "text={text:?} w={w}"
                );
                assert_eq!(got.hard_break, want.hard_break, "text={text:?} w={w}");
            }
        }
    }
    // Exercise non-monotone fallback path explicitly.
    let spans = [StyleSpan {
        range: 0.."a b c ".len(),
        style: style(&[&mono], MONO),
    }];
    let mut probe = ParagraphLayout::new(&mut cache, "a b c ", &spans, &wide(100.0));
    assert_eq!(
        probe.rebreak_non_monotone_probe(12),
        vec![(0, 5, 11), (5, 6, 4)]
    );
    assert_eq!(
        probe.rebreak_non_monotone_probe(9),
        vec![(0, 4, 5), (4, 6, 9)]
    );
}

#[test]
fn layout_cache_hit_shares_arcs_and_cow_isolates_mutations() {
    let [_, _, mono, _] = faces();
    let mut cache = ShapeCache::new();
    let text = "hello world one two three four five";
    let spans = [StyleSpan {
        range: 0..text.len(),
        style: style(&[&mono], MONO),
    }];
    let pstyle = wide(400.0);
    // 1st call records in the inline filter without allocating LayoutCache or Arcs.
    let cold = ParagraphLayout::new(&mut cache, text, &spans, &pstyle);
    assert!(!cold.is_shared());
    assert_eq!(cold.shared_ptrs(), (None, None, None));
    assert_eq!(cache.layout_bytes(), 0);
    // 2nd call admits into LayoutCache; 3rd call hits the exact shared Arcs.
    let first = ParagraphLayout::new(&mut cache, text, &spans, &pstyle);
    let second = ParagraphLayout::new(&mut cache, text, &spans, &pstyle);
    assert_eq!(cold, first);
    assert_eq!(first, second);
    assert!(first.is_shared());
    let ptrs = first.shared_ptrs();
    assert!(
        ptrs.0.is_some() && ptrs.1.is_some() && ptrs.2.is_some(),
        "cached layout must share Prose, lines, and LineBodies"
    );
    assert_eq!(ptrs, second.shared_ptrs());

    // Materialising line bodies via `first` is visible through `second`.
    let _ = first.lines().flat_map(|l| l.runs()).count();
    assert!(second.line_body_cached(0));
    let (used, limit) = second.line_bodies_usage().expect("shared LineBodies");
    assert!(used > 0 && used <= limit, "used={used} limit={limit}");

    // Width-only rebreak must NOT deep-clone `Prose`, and must detach `lines` to Owned (no Arc::new) and clear `line_bodies`.
    let mut width_rebroken = first.clone();
    width_rebroken.rebreak(&mut cache, 250.0, None, Align::Start);
    let w_ptrs = width_rebroken.shared_ptrs();
    assert_eq!(
        w_ptrs.0, ptrs.0,
        "width-only rebreak must keep shared Prose"
    );
    assert!(
        w_ptrs.1.is_none(),
        "width-only rebreak must move lines to Owned without allocating a new Arc"
    );
    assert!(
        w_ptrs.2.is_none(),
        "width-only rebreak must clear line_bodies"
    );
    assert_eq!(first.shared_ptrs(), ptrs);
    assert_eq!(
        ParagraphLayout::new(&mut cache, text, &spans, &pstyle).shared_ptrs(),
        ptrs
    );

    // Align-only rebreak clears line_bodies and keeps shared Prose and lines.
    let mut align_rebroken = first.clone();
    align_rebroken.rebreak(&mut cache, 400.0, None, Align::Center);
    assert_eq!(align_rebroken.shared_ptrs().0, ptrs.0);
    assert_eq!(align_rebroken.shared_ptrs().1, ptrs.1);
    assert!(align_rebroken.shared_ptrs().2.is_none());
    assert_eq!(first.shared_ptrs(), ptrs);

    // max_lines change clones Prose via CoW without touching cached entry.
    let mut clamped = first.clone();
    clamped.rebreak(&mut cache, 400.0, NonZeroUsize::new(1), Align::Start);
    assert_ne!(clamped.shared_ptrs().0, ptrs.0);
    assert_ne!(clamped.shared_ptrs().1, ptrs.1);
    assert!(clamped.shared_ptrs().2.is_none());
    assert!(clamped.truncated());
    assert!(!first.truncated());
    assert_eq!(
        ParagraphLayout::new(&mut cache, text, &spans, &pstyle).shared_ptrs(),
        ptrs
    );

    // edit clones Prose & lines via CoW without touching cached entry.
    let mut edited = first.clone();
    let replacement = "REPLACED";
    let rep_spans = [StyleSpan {
        range: 0..replacement.len(),
        style: style(&[&mono], MONO),
    }];
    edited.edit(&mut cache, 0..5, replacement, &rep_spans);
    assert_ne!(edited.shared_ptrs().0, ptrs.0);
    assert_ne!(edited.shared_ptrs().1, ptrs.1);
    assert!(edited.shared_ptrs().2.is_none());
    assert_eq!(
        ParagraphLayout::new(&mut cache, text, &spans, &pstyle).shared_ptrs(),
        ptrs
    );
    assert_eq!(
        first,
        ParagraphLayout::new(&mut cache, text, &spans, &pstyle)
    );

    // Invalid edit panics before mutating `first` or invalidating its shared state.
    let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut target = first.clone();
        let bad = [StyleSpan {
            range: 0..1,
            style: style(&[&mono], MONO),
        }];
        let _ = target.edit(&mut cache, 0..5, "ab", &bad);
    }));
    assert!(panic_res.is_err());
    assert_eq!(first.shared_ptrs(), ptrs);
}

#[test]
fn layout_cache_misses_on_every_field_change() {
    let [_, _, mono, neue] = faces();
    let mut cache = ShapeCache::new();
    let text = "hello world";
    let base_style = style(&[&mono], MONO);
    let base_spans = [StyleSpan {
        range: 0..text.len(),
        style: base_style.clone(),
    }];
    let base_pstyle = ParagraphStyle {
        writing_mode: WritingMode::Horizontal,
        direction: None,
        max_width: 400.0,
        max_lines: None,
        align: Align::Start,
        line_height: None,
        indent: 0.0,
    };
    let cache_twice = |cache: &mut ShapeCache, t: &str, sp: &[StyleSpan], ps: &ParagraphStyle| {
        let _ = ParagraphLayout::new(cache, t, sp, ps);
        ParagraphLayout::new(cache, t, sp, ps)
    };
    let base = cache_twice(&mut cache, text, &base_spans, &base_pstyle);
    let base_ptrs = base.shared_ptrs();
    assert!(base_ptrs.0.is_some() && base_ptrs.2.is_some());

    let assert_miss = |cache: &mut ShapeCache, t: &str, sp: &[StyleSpan], ps: &ParagraphStyle| {
        let other = ParagraphLayout::new(cache, t, sp, ps);
        assert_ne!(
            other.shared_ptrs().0,
            base_ptrs.0,
            "expected cache miss for text={t:?} ps={ps:?}"
        );
    };

    // Text change.
    assert_miss(&mut cache, "hello worl!", &base_spans, &base_pstyle);

    // Every ParagraphStyle field.
    for ps in [
        ParagraphStyle {
            writing_mode: WritingMode::VerticalRl,
            ..base_pstyle
        },
        ParagraphStyle {
            writing_mode: WritingMode::VerticalLr,
            ..base_pstyle
        },
        ParagraphStyle {
            direction: Some(Direction::LeftToRight),
            ..base_pstyle
        },
        ParagraphStyle {
            direction: Some(Direction::RightToLeft),
            ..base_pstyle
        },
        ParagraphStyle {
            max_width: 401.0,
            ..base_pstyle
        },
        ParagraphStyle {
            max_lines: NonZeroUsize::new(2),
            ..base_pstyle
        },
        ParagraphStyle {
            align: Align::Center,
            ..base_pstyle
        },
        ParagraphStyle {
            line_height: Some(20.0),
            ..base_pstyle
        },
        ParagraphStyle {
            line_height: Some(0.0),
            ..base_pstyle
        },
        ParagraphStyle {
            indent: 8.0,
            ..base_pstyle
        },
    ] {
        assert_miss(&mut cache, text, &base_spans, &ps);
    }

    // Span range split (even with identical styles, coalesced into `extra_spans`).
    let split = [
        StyleSpan {
            range: 0..5,
            style: base_style.clone(),
        },
        StyleSpan {
            range: 5..text.len(),
            style: base_style.clone(),
        },
    ];
    let split_first = cache_twice(&mut cache, text, &split, &base_pstyle);
    assert_ne!(split_first.shared_ptrs().0, base_ptrs.0);
    let split_second = ParagraphLayout::new(&mut cache, text, &split, &base_pstyle);
    assert_eq!(split_first.shared_ptrs(), split_second.shared_ptrs());

    // Empty leading span is stored in `extra_spans` and hits only when matched exactly.
    let with_empty = [
        StyleSpan {
            range: 0..0,
            style: style(&[&neue], MONO),
        },
        StyleSpan {
            range: 0..text.len(),
            style: base_style.clone(),
        },
    ];
    let empty_first = cache_twice(&mut cache, text, &with_empty, &base_pstyle);
    assert_ne!(empty_first.shared_ptrs().0, base_ptrs.0);
    assert_eq!(
        empty_first.shared_ptrs(),
        ParagraphLayout::new(&mut cache, text, &with_empty, &base_pstyle).shared_ptrs()
    );

    // Every Style field.
    let mut style_variants = vec![
        {
            let mut s = base_style.clone();
            s.faces = Faces::Chain(vec![neue.clone()]);
            s
        },
        {
            let mut s = base_style.clone();
            s.size = MONO + 1.0;
            s
        },
        {
            let mut s = base_style.clone();
            s.letter_spacing = 1.5;
            s
        },
        {
            let mut s = base_style.clone();
            s.features = vec![crate::shape::Feature::new(b"kern", 0)];
            s
        },
        {
            let mut s = base_style.clone();
            s.features = vec![crate::shape::Feature::new(b"liga", 0)];
            s
        },
        {
            let mut s = base_style.clone();
            s.features = vec![crate::shape::Feature {
                tag: crate::tables::Tag::new(b"kern"),
                value: 0,
                range: Some(0..3),
            }];
            s
        },
        {
            let mut s = base_style.clone();
            s.language = "en".into();
            s
        },
        {
            let mut s = base_style.clone();
            s.color = [1.0, 0.0, 0.0, 1.0];
            s
        },
        {
            let mut s = base_style.clone();
            s.decoration.underline = true;
            s
        },
        {
            let mut s = base_style.clone();
            s.decoration.overline = true;
            s
        },
        {
            let mut s = base_style.clone();
            s.decoration.line_through = true;
            s
        },
        {
            let mut s = base_style.clone();
            s.inline_box = Some(InlineBox {
                width: 10.0,
                ascent: 8.0,
                descent: 2.0,
            });
            s
        },
    ];
    // Different variation coords on the same variable face must miss.
    let var_data = include_bytes!("../../tests/data/shaping/engine/fonts/round-advance.ttf");
    let var_face = std::sync::Arc::new(
        crate::face::Face::parse(var_data.as_slice().into(), 0).expect("variable font parses"),
    );
    let wght = crate::tables::Tag::new(b"wght");
    let var_light = FaceInstance::new(var_face.clone(), &[(wght, 0.0)]);
    let var_bold = FaceInstance::new(var_face, &[(wght, 1.0)]);
    let light_spans = [StyleSpan {
        range: 0..text.len(),
        style: style(&[&var_light], MONO),
    }];
    let bold_spans = [StyleSpan {
        range: 0..text.len(),
        style: style(&[&var_bold], MONO),
    }];
    let light_layout = cache_twice(&mut cache, text, &light_spans, &base_pstyle);
    let bold_layout = cache_twice(&mut cache, text, &bold_spans, &base_pstyle);
    assert!(light_layout.is_shared() && bold_layout.is_shared());
    assert_ne!(light_layout.shared_ptrs().0, bold_layout.shared_ptrs().0);

    for s in style_variants.drain(..) {
        let sp = [StyleSpan {
            range: 0..text.len(),
            style: s,
        }];
        assert_miss(&mut cache, text, &sp, &base_pstyle);
    }

    // check_spans must still panic even when `text` is already cached.
    let bad = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let bad_spans = [StyleSpan {
            range: 0..3,
            style: base_style.clone(),
        }];
        let _ = ParagraphLayout::new(&mut cache, text, &bad_spans, &base_pstyle);
    }));
    assert!(bad.is_err());

    // Original cached entry is still intact and matches `base_ptrs`.
    assert_eq!(
        ParagraphLayout::new(&mut cache, text, &base_spans, &base_pstyle).shared_ptrs(),
        base_ptrs
    );
}

#[cfg(target_os = "linux")]
#[test]
fn layout_cache_misses_on_every_families_field() {
    use crate::discovery::{Environment, FontCollection, Options, Query, Slope};
    use crate::tables::Tag;

    let empty_opts = || Options {
        environment: Environment::default(),
        config: None,
        cache: None,
        language: String::new(),
        map_installed: true,
    };
    let col_a = std::sync::Arc::new(FontCollection::scan(empty_opts()));
    let col_b = std::sync::Arc::new(FontCollection::scan(empty_opts()));
    let mut cache = ShapeCache::new();
    let text = "abc";
    let base_fam = Families {
        collection: col_a.clone(),
        query: Query {
            families: vec!["sans".into()],
            weight: 400.0,
            width: 100.0,
            slope: Slope::Normal,
            size: Some(12.0),
        },
        variations: vec![(Tag::new(b"wght"), 400.0)],
    };
    let make = |fam: Families| {
        [StyleSpan {
            range: 0..text.len(),
            style: Style::new(Faces::Families(fam), 16.0),
        }]
    };
    let ps = ParagraphStyle::default();
    let base_sp = make(base_fam.clone());
    let _ = ParagraphLayout::new(&mut cache, text, &base_sp, &ps);
    let base = ParagraphLayout::new(&mut cache, text, &base_sp, &ps);
    let base_ptrs = base.shared_ptrs();
    assert!(base_ptrs.0.is_some());
    assert_eq!(
        ParagraphLayout::new(&mut cache, text, &base_sp, &ps).shared_ptrs(),
        base_ptrs
    );

    let variants = [
        Families {
            collection: col_b,
            ..base_fam.clone()
        },
        Families {
            query: Query {
                families: vec!["serif".into()],
                ..base_fam.query.clone()
            },
            ..base_fam.clone()
        },
        Families {
            query: Query {
                weight: 700.0,
                ..base_fam.query.clone()
            },
            ..base_fam.clone()
        },
        Families {
            query: Query {
                width: 125.0,
                ..base_fam.query.clone()
            },
            ..base_fam.clone()
        },
        Families {
            query: Query {
                slope: Slope::Italic,
                ..base_fam.query.clone()
            },
            ..base_fam.clone()
        },
        Families {
            query: Query {
                slope: Slope::Oblique(10.0),
                ..base_fam.query.clone()
            },
            ..base_fam.clone()
        },
        Families {
            query: Query {
                size: Some(14.0),
                ..base_fam.query.clone()
            },
            ..base_fam.clone()
        },
        Families {
            query: Query {
                size: None,
                ..base_fam.query.clone()
            },
            ..base_fam.clone()
        },
        Families {
            variations: vec![(Tag::new(b"wght"), 600.0)],
            ..base_fam.clone()
        },
    ];
    for fam in variants {
        let sp = make(fam);
        let other = ParagraphLayout::new(&mut cache, text, &sp, &ps);
        assert_ne!(other.shared_ptrs().0, base_ptrs.0);
    }

    // NaN inside any Families float skips caching.
    let nan_variants = [
        Families {
            query: Query {
                weight: f32::NAN,
                ..base_fam.query.clone()
            },
            ..base_fam.clone()
        },
        Families {
            query: Query {
                width: f32::NAN,
                ..base_fam.query.clone()
            },
            ..base_fam.clone()
        },
        Families {
            query: Query {
                size: Some(f32::NAN),
                ..base_fam.query.clone()
            },
            ..base_fam.clone()
        },
        Families {
            query: Query {
                slope: Slope::Oblique(f32::NAN),
                ..base_fam.query.clone()
            },
            ..base_fam.clone()
        },
        Families {
            variations: vec![(Tag::new(b"wght"), f32::NAN)],
            ..base_fam
        },
    ];
    for fam in nan_variants {
        let sp = make(fam);
        let a = ParagraphLayout::new(&mut cache, text, &sp, &ps);
        let b = ParagraphLayout::new(&mut cache, text, &sp, &ps);
        assert!(a.line_bodies_usage().is_none());
        assert!(!a.is_shared() && !b.is_shared());
    }
}

#[test]
fn layout_cache_nan_and_signed_zero_handling() {
    let [_, _, mono, _] = faces();
    let mut cache = ShapeCache::new();
    let text = "normalise";
    let base_style = style(&[&mono], MONO);
    let spans = [StyleSpan {
        range: 0..text.len(),
        style: base_style.clone(),
    }];

    // ParagraphStyle NaN matches INFINITY; -0.0 matches +0.0.
    let _ = ParagraphLayout::new(&mut cache, text, &spans, &wide(f32::INFINITY));
    let inf = ParagraphLayout::new(&mut cache, text, &spans, &wide(f32::INFINITY));
    assert!(inf.is_shared());
    let nan = ParagraphLayout::new(&mut cache, text, &spans, &wide(f32::NAN));
    assert_eq!(inf.shared_ptrs(), nan.shared_ptrs());

    let p_pos = ParagraphStyle {
        max_width: 0.0,
        line_height: Some(0.0),
        indent: 0.0,
        ..ParagraphStyle::default()
    };
    let p_neg = ParagraphStyle {
        max_width: -0.0,
        line_height: Some(f32::NAN),
        indent: f32::NAN,
        ..ParagraphStyle::default()
    };
    let _ = ParagraphLayout::new(&mut cache, text, &spans, &p_pos);
    let pos = ParagraphLayout::new(&mut cache, text, &spans, &p_pos);
    assert!(pos.is_shared());
    let neg = ParagraphLayout::new(&mut cache, text, &spans, &p_neg);
    assert_eq!(pos.shared_ptrs(), neg.shared_ptrs());

    // NaN inside any Style float skips caching and never causes a false hit.
    let nan_styles = [
        {
            let mut s = base_style.clone();
            s.size = f32::NAN;
            s
        },
        {
            let mut s = base_style.clone();
            s.letter_spacing = f32::NAN;
            s
        },
        {
            let mut s = base_style.clone();
            s.color[2] = f32::NAN;
            s
        },
        {
            let mut s = base_style.clone();
            s.inline_box = Some(InlineBox {
                width: f32::NAN,
                ascent: 1.0,
                descent: 1.0,
            });
            s
        },
        {
            let mut s = base_style.clone();
            s.inline_box = Some(InlineBox {
                width: 1.0,
                ascent: f32::NAN,
                descent: 1.0,
            });
            s
        },
        {
            let mut s = base_style.clone();
            s.inline_box = Some(InlineBox {
                width: 1.0,
                ascent: 1.0,
                descent: f32::NAN,
            });
            s
        },
    ];
    for ns in nan_styles {
        let sp = [StyleSpan {
            range: 0..text.len(),
            style: ns,
        }];
        let a = ParagraphLayout::new(&mut cache, text, &sp, &p_pos);
        let b = ParagraphLayout::new(&mut cache, text, &sp, &p_pos);
        assert!(a.line_bodies_usage().is_none());
        assert!(!a.is_shared() && !b.is_shared());
    }
}

#[test]
fn layout_cache_skips_oversize_and_respects_global_and_line_body_budgets() {
    let [_, _, mono, _] = faces();
    let mut cache = ShapeCache::new();
    let base_style = style(&[&mono], MONO);

    // Oversize text (> MAX_CACHED_TEXT) is not cached.
    let long_text = "a".repeat(super::paragraph::MAX_CACHED_TEXT + 1);
    let long_spans = [StyleSpan {
        range: 0..long_text.len(),
        style: base_style.clone(),
    }];
    let long_layout =
        ParagraphLayout::new(&mut cache, &long_text, &long_spans, &wide(f32::INFINITY));
    let long_layout_2 =
        ParagraphLayout::new(&mut cache, &long_text, &long_spans, &wide(f32::INFINITY));
    assert!(long_layout.line_bodies_usage().is_none() && !long_layout_2.is_shared());

    // Too many lines (> MAX_CACHED_LINES) is not cached.
    let many_lines = "a\n".repeat(super::paragraph::MAX_CACHED_LINES + 1);
    let many_spans = [StyleSpan {
        range: 0..many_lines.len(),
        style: base_style.clone(),
    }];
    let many_layout =
        ParagraphLayout::new(&mut cache, &many_lines, &many_spans, &wide(f32::INFINITY));
    let many_layout_2 =
        ParagraphLayout::new(&mut cache, &many_lines, &many_spans, &wide(f32::INFINITY));
    assert!(many_layout.line_bodies_usage().is_none() && !many_layout_2.is_shared());

    // Eager non-fast path (Justify + multi-line) also populates and reuses LineBodies.
    let para_text = "alpha beta gamma delta epsilon zeta eta theta";
    let para_spans = [StyleSpan {
        range: 0..para_text.len(),
        style: base_style.clone(),
    }];
    let jstyle = ParagraphStyle {
        max_width: 600.0,
        align: Align::Justify,
        ..ParagraphStyle::default()
    };
    let _ = ParagraphLayout::new(&mut cache, para_text, &para_spans, &jstyle);
    let j1 = ParagraphLayout::new(&mut cache, para_text, &para_spans, &jstyle);
    assert!(j1.is_shared());
    assert!(!j1.line_body_cached(0));
    let _ = j1.lines().next();
    assert!(j1.line_body_cached(0));
    let j2 = ParagraphLayout::new(&mut cache, para_text, &para_spans, &jstyle);
    assert_eq!(j1.shared_ptrs(), j2.shared_ptrs());

    // LineBodies budget probe: first store succeeds, second over limit returns Err cleanly.
    let (used, limit, first_ok, second_ok) = j1.line_bodies_budget_probe();
    assert!(first_ok && !second_ok);
    assert!(used <= limit);

    // Mixed run + repeated & unique layout churn strictly respects ShapeCache::bytes() <= BUDGET.
    let mut churn = ShapeCache::new();
    let run_word = "two ".repeat(350);
    for i in 0..1600usize {
        let text = format!(
            "label number {:04} with several words to fill cache",
            i % 900
        );
        let spans = [StyleSpan {
            range: 0..text.len(),
            style: base_style.clone(),
        }];
        let layout = ParagraphLayout::new(&mut churn, &text, &spans, &wide(500.0));
        let _ = layout.lines().flat_map(|l| l.runs()).count();
        assert!(
            churn.bytes() <= crate::shape::BUDGET,
            "budget exceeded at layout {i}: {}",
            churn.bytes()
        );
        if i % 8 == 0 {
            let rtext = format!("{run_word}{i}");
            let r = crate::shape::Run {
                text: &rtext,
                range: 0..rtext.len(),
                script: Script::Latin,
                language: "en",
                direction: Direction::LeftToRight,
                size: 16,
            };
            churn.shape(&mono, &r, &[]);
            assert!(
                churn.bytes() <= crate::shape::BUDGET,
                "budget exceeded after run {i}: {}",
                churn.bytes()
            );
        }
    }
}

#[test]
fn layout_cache_two_hit_filter_blocks_one_shot_streams() {
    let [_, _, mono, _] = faces();
    let base_style = style(&[&mono], MONO);

    // 1st layout on a fresh ShapeCache keeps layout_bytes() == 0 and stays Owned.
    let mut single = ShapeCache::new();
    let open = "Open file";
    let open_spans = [StyleSpan {
        range: 0..open.len(),
        style: base_style.clone(),
    }];
    let l1 = ParagraphLayout::new(&mut single, open, &open_spans, &wide(f32::INFINITY));
    assert!(!l1.is_shared());
    assert_eq!(single.layout_bytes(), 0);
    // 2nd sighting admits; 3rd hits with shared Arcs.
    let l2 = ParagraphLayout::new(&mut single, open, &open_spans, &wide(f32::INFINITY));
    assert!(l2.is_shared());
    assert!(single.layout_bytes() > 0);
    let l3 = ParagraphLayout::new(&mut single, open, &open_spans, &wide(f32::INFINITY));
    assert_eq!(l2.shared_ptrs(), l3.shared_ptrs());

    // Stream of 500 unique one-shot layouts does not fill LayoutCache.
    let mut stream = ShapeCache::new();
    for i in 0..500usize {
        let text = format!("unique streaming row {i:04} with distinct text");
        let spans = [StyleSpan {
            range: 0..text.len(),
            style: base_style.clone(),
        }];
        let _ = ParagraphLayout::new(&mut stream, &text, &spans, &wide(600.0));
        assert!(stream.bytes() <= crate::shape::BUDGET);
    }
    assert!(
        stream.layout_bytes() < 64 * 1024,
        "one-shot stream should stay near 2 KiB doorkeeper, got {} bytes",
        stream.layout_bytes()
    );

    // 20 distinct items × 3 passes: pass 1 admits at most 1 Bloom false positive,
    // pass 2 ensures all 20 are admitted, pass 3 hits all 20 with shared Arcs.
    let mut menu = ShapeCache::new();
    let items: Vec<String> = (0..20).map(|i| format!("Menu item {i:02}")).collect();
    let mut pass_1_shared = 0usize;
    for text in &items {
        let spans = [StyleSpan {
            range: 0..text.len(),
            style: base_style.clone(),
        }];
        let l = ParagraphLayout::new(&mut menu, text, &spans, &wide(400.0));
        if l.is_shared() {
            pass_1_shared += 1;
        }
    }
    assert!(
        pass_1_shared <= 1,
        "expected at most 1 Bloom false positive on pass 1, got {pass_1_shared}"
    );
    let admitted: Vec<_> = items
        .iter()
        .map(|text| {
            let spans = [StyleSpan {
                range: 0..text.len(),
                style: base_style.clone(),
            }];
            let l = ParagraphLayout::new(&mut menu, text, &spans, &wide(400.0));
            assert!(l.is_shared(), "pass 2 should admit {text:?}");
            let _ = l.lines().flat_map(|line| line.runs()).count();
            l.shared_ptrs()
        })
        .collect();
    for (text, want) in items.iter().zip(&admitted) {
        let spans = [StyleSpan {
            range: 0..text.len(),
            style: base_style.clone(),
        }];
        let l = ParagraphLayout::new(&mut menu, text, &spans, &wide(400.0));
        assert_eq!(&l.shared_ptrs(), want, "pass 3 should hit {text:?}");
        assert!(l.line_body_cached(0));
    }
}
