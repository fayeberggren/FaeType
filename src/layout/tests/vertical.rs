//! Vertical layouts (`docs/design.md`, Vertical text): horizontal ones, turned
//! a quarter clockwise, whose upright characters stand on the central baseline.

use super::*;

/// The horizontal writing mode and the vertical ones.
pub(super) const MODES: [WritingMode; 3] = [
    WritingMode::Horizontal,
    WritingMode::VerticalRl,
    WritingMode::VerticalLr,
];

/// A face of 1.000 units per em, 800 above the baseline and 200 below, of a,
/// あ, 「 and ー as glyphs 1 to 4, each a box half an em wide and 600 units high
/// on the baseline; with 5 and 6 as the vertical forms of the last two where it
/// is `vertical`; and with the tables `extra`.
fn kana(vertical: bool, extra: &[(&[u8; 4], Vec<u8>)]) -> FaceInstance {
    let characters = ['a', '\u{3042}', '\u{300c}', '\u{30fc}'];
    let mut groups: Vec<_> = (1..).zip(characters).map(|(g, c)| (c, c, g)).collect();
    groups.sort();
    let tag = |tag: &[u8; 4]| [[tag[0], tag[1]], [tag[2], tag[3]]].map(u16::from_be_bytes);
    let ([d, f], [v, t]) = (tag(b"DFLT"), tag(b"vert"));
    let gsub = [
        &[1, 0, 10, 30, 44][..],
        // One script, whose default language has feature 0.
        &[1, d, f, 8, 4, 0, 0, 0xffff, 1, 0],
        // `vert` of lookup 0.
        &[1, v, t, 8, 0, 1, 0],
        // A single substitution, which adds 2 to the glyphs 3 and 4.
        &[1, 4, 1, 0, 1, 8],
        &[1, 6, 2, 1, 2, 3, 4],
    ];
    let gsub = gsub.concat().into_iter().flat_map(u16::to_be_bytes);
    let mut tables = vec![(b"cmap", cmap(&groups))];
    if vertical {
        tables.push((b"GSUB", gsub.collect()));
    }
    tables.extend_from_slice(extra);
    let ink = [(0, 0), (0, 600), (500, 600), (500, 0)].map(|(x, y)| (x, y, true));
    let glyph = crate::outline::glyf::tests::simple_glyph(&[ink.to_vec()], false);
    crate::color::tests::face_of(&vec![glyph; 7], &tables)
}

/// The `BASE` table of a face whose ideographic em box reaches from 100 units
/// below the baseline to 900 above, in every script.
fn em_box() -> Vec<u8> {
    use crate::tables::base::tests::{axis, base, coord1, script, values};
    let edges = vec![Some(coord1(-100)), Some(coord1(900))];
    let record = script(Some(values(0, edges)), None, vec![]);
    let scripts = vec![(b"DFLT", record)];
    base(Some(axis(Some(&[b"ideo", b"idtp"]), scripts)), None, None)
}

/// `text` in `faces` at 100 px, laid out by `how`.
fn laid(text: &str, faces: &[&FaceInstance], how: &ParagraphStyle) -> ParagraphLayout {
    let spans = [StyleSpan {
        range: 0..text.len(),
        style: style(faces, 100.0),
    }];
    ParagraphLayout::new(&mut ShapeCache::new(), text, &spans, how)
}

/// Lines of `writing_mode` at most `max_width` pixels long.
fn long(writing_mode: WritingMode, max_width: f32) -> ParagraphStyle {
    ParagraphStyle {
        writing_mode,
        ..wide(max_width)
    }
}

/// The glyphs of `layout`, each with its place on the page and whether it is
/// turned. O(glyphs).
fn on_page(layout: &ParagraphLayout) -> Vec<(u16, [f32; 2], bool)> {
    let runs = layout.lines().flat_map(|line| line.runs());
    let glyphs = runs.flat_map(|run| run.glyphs().map(move |glyph| (glyph, run.turned)));
    let placed = |(glyph, turned): (Glyph, bool)| {
        let place = layout.to_page([glyph.x, glyph.y]);
        (glyph.id, place, turned)
    };
    glyphs.map(placed).collect()
}

#[test]
fn text_without_upright_characters_is_the_horizontal_layout_turned() {
    let flat = hit_cases(WritingMode::Horizontal);
    let turned = hit_cases(WritingMode::VerticalRl);
    for ((text, flat), (_, turned)) in flat.iter().zip(&turned) {
        // U+FFFC is an upright character where it stands for no box.
        let boxed = flat.lines().any(|line| line.boxes().count() > 0);
        if text.contains('\u{fffc}') && !boxed {
            continue;
        }
        assert_eq!(flat.line_count(), turned.line_count());
        for (a, b) in flat.lines().zip(turned.lines()) {
            assert_eq!((&a.range, a.top), (&b.range, b.top), "{text:?}");
            assert_eq!((drawn(&a), a.baseline), (drawn(&b), b.baseline));
            assert!(a.runs().all(|run| !run.turned), "{text:?}");
            assert!(b.runs().all(|run| run.turned), "{text:?}");
            for cursor in cursors(text, &a) {
                assert_eq!(flat.caret(cursor), turned.caret(cursor), "{text:?}");
            }
        }
        for (x, y) in [(0.0, 0.0), (100.0, 40.0), (250.0, 200.0), (900.0, 900.0)] {
            assert_eq!(flat.hit_test(x, y), turned.hit_test(x, y), "{text:?}");
            assert_eq!(flat.to_page([x, y]), [x, y]);
            let page = turned.to_page([x, y]);
            assert_eq!(page, [turned.height() - y, x]);
            let [again, across] = turned.from_page(page);
            assert!(again == x && (across - y).abs() < 1e-3, "{text:?}");
        }
    }
}

#[test]
fn lines_from_left_to_right_are_those_from_right_to_left_in_turn() {
    let (rl, lr) = (WritingMode::VerticalRl, WritingMode::VerticalLr);
    for ((text, rl), (_, lr)) in hit_cases(rl).iter().zip(&hit_cases(lr)) {
        assert_eq!((rl.width(), rl.height()), (lr.width(), lr.height()));
        // On the page the first line is the leftmost.
        let mut left = 0.0;
        for (a, b) in rl.lines().zip(lr.lines()) {
            assert_eq!((&a.range, drawn(&a)), (&b.range, drawn(&b)), "{text:?}");
            assert!((lr.to_page([0.0, b.bottom()])[0] - left).abs() < 1e-3);
            left += b.height();
            // The over side of both is the right one.
            let above = [a.baseline - a.top, b.baseline - b.top];
            assert!((above[0] - above[1]).abs() < 1e-3, "{text:?}");
            let [x, y] = [a.x + 100.0, a.height() / 2.0];
            let hits = [rl.hit_test(x, a.top + y), lr.hit_test(x, b.top + y)];
            assert_eq!(hits[0], hits[1], "{text:?}");
        }
        assert!((left - lr.height()).abs() < 1e-3);
    }
}

#[test]
fn upright_glyphs_stand_on_the_central_baseline() {
    let face = kana(true, &[]);
    let text = "\u{3042}a\u{300c}\u{30fc}";
    for mode in &MODES[1..] {
        let layout = laid(text, &[&face], &long(*mode, f32::INFINITY));
        // A line as high as a horizontal one: 80 + 20 + 9 of line gap. Its
        // centre is 4,5 + 80 − 30 from its right edge, where the em's middle
        // lies, 30 px above the baseline.
        assert_eq!(layout.height(), 109.0);
        let centre = 109.0 - 54.5;
        // An upright glyph, which is 50 px wide, starts 25 px left of the
        // centre. Each goes an em down, in whose middle its 60 px of ink stand
        // on its origin. The turned letter's baseline is 30 px left of the
        // centre.
        assert_eq!(
            on_page(&layout),
            [
                (2, [centre - 25.0, 80.0], false),
                (1, [centre - 30.0, 100.0], true),
                (5, [centre - 25.0, 230.0], false),
                (6, [centre - 25.0, 330.0], false),
            ]
        );
        assert_eq!(layout.width(), 350.0);
        // A caret between them is a line across, from ascent to descent.
        let caret = layout.caret(Cursor {
            offset: 4,
            affinity: Affinity::Downstream,
        });
        assert_eq!(caret.primary.x, 150.0);
        assert_eq!((caret.primary.top, caret.primary.height), (4.5, 100.0));
        assert_eq!(layout.hit_test(160.0, 50.0).offset, 4);
    }
}

#[test]
fn a_box_stands_on_the_central_baseline() {
    let face = kana(true, &[]);
    let mut style = style(&[&face], 100.0);
    style.inline_box = Some(InlineBox {
        width: 40.0,
        ascent: 90.0,
        descent: 90.0,
    });
    let text = "\u{3042}\u{fffc}a";
    let spans = [StyleSpan {
        range: 0..text.len(),
        style,
    }];
    for mode in &MODES[1..] {
        let how = long(*mode, f32::INFINITY);
        let layout = ParagraphLayout::new(&mut ShapeCache::new(), text, &spans, &how);
        // The box is higher than the text and its line gap, and fills the line.
        assert_eq!(layout.height(), 180.0);
        let boxes = layout.lines().flat_map(|line| line.boxes());
        let places: Vec<_> = boxes.map(|b| layout.to_page([b.x, b.y])).collect();
        assert_eq!(places, [[90.0, 100.0]]);
        // The letter after it.
        assert_eq!(on_page(&layout)[1], (1, [60.0, 140.0], true));
    }
}

#[test]
fn the_ideographic_em_box_stands_in_the_middle_of_its_line() {
    let face = kana(true, &[(b"BASE", em_box())]);
    let mut how = long(WritingMode::VerticalRl, f32::INFINITY);
    let layout = laid("\u{3042}a", &[&face], &how);
    // Its centre is 40 px above the baseline, not 30 as the ascender's and the
    // descender's, and the line reaches 50 px, and 4,5 of gap, to either side.
    let line = first(&layout);
    assert_eq!((line.ascent, line.descent, line.top), (90.0, 10.0, 0.0));
    assert_eq!(
        on_page(&layout),
        [
            (2, [54.5 - 25.0, 80.0], false),
            (1, [54.5 - 40.0, 100.0], true)
        ]
    );
    // As in an empty line.
    let layout = laid("a\n", &[&face], &how);
    for line in layout.lines() {
        assert_eq!((line.ascent, line.descent), (90.0, 10.0));
    }
    // As it does in a line of a set height.
    how.line_height = Some(150.0);
    let layout = laid("\u{3042}a", &[&face], &how);
    assert_eq!(layout.height(), 150.0);
    let places = on_page(&layout);
    assert_eq!([places[0].1[0], places[1].1[0]], [75.0 - 25.0, 75.0 - 40.0]);
}

#[test]
fn a_face_without_vertical_forms_lies_its_brackets_down() {
    let face = kana(false, &[]);
    let layout = laid(
        "\u{3042}\u{300c}\u{30fc}",
        &[&face],
        &long(WritingMode::VerticalRl, f32::INFINITY),
    );
    // Their horizontal glyphs, turned: a bracket opens downwards, and the long
    // vowel mark runs down the line.
    assert_eq!(
        on_page(&layout),
        [
            (2, [29.5, 80.0], false),
            (3, [24.5, 100.0], true),
            (4, [24.5, 150.0], true),
        ]
    );
}

#[test]
fn sizes_and_faces_share_the_central_baseline() {
    // 100 px of a face whose centre is 30 px up, and 200 px of Comic Mono,
    // whose centre is between its ascender and descender.
    let [mono, ..] = faces();
    let face = kana(true, &[]);
    let text = "\u{3042}ab";
    let spans = [
        StyleSpan {
            range: 0..3,
            style: style(&[&face], 100.0),
        },
        StyleSpan {
            range: 3..5,
            style: style(&[&mono], 200.0),
        },
    ];
    let how = long(WritingMode::VerticalRl, f32::INFINITY);
    let layout = ParagraphLayout::new(&mut ShapeCache::new(), text, &spans, &how);
    let line = first(&layout);
    let metrics = mono.metrics();
    let em = |units: f32| units * 200.0 / 2048.0;
    let up = 30.0 - em(metrics.ascender + metrics.descender) / 2.0;
    let glyphs: Vec<Glyph> = line.runs().flat_map(|run| run.glyphs()).collect();
    assert_eq!(glyphs[0].y, line.baseline - 5.0);
    assert!((glyphs[1].y - (line.baseline - up)).abs() < 1e-3);
    // The line is as high as the larger face, about the centre they share.
    assert!((line.ascent - (em(metrics.ascender) + up)).abs() < 1e-3);
    assert!((line.descent - (em(-metrics.descender) - up)).abs() < 1e-3);
}

/// How far below the centre of the first line of `layout`, on which its first
/// glyph stands upright, 100 px of [`kana`], each turned glyph has its origin.
/// O(glyphs).
fn below_centre(layout: &ParagraphLayout) -> Vec<f32> {
    let line = first(layout);
    let glyphs = line.runs().flat_map(|run| {
        let turned = run.turned;
        run.glyphs().map(move |glyph| (turned, glyph.y))
    });
    let (turned, upright): (Vec<_>, Vec<_>) = glyphs.partition(|&(turned, _)| turned);
    // It is 50 px wide.
    let centre = upright[0].1 - 25.0;
    turned.into_iter().map(|(_, y)| y - centre).collect()
}

#[test]
fn turned_text_of_all_faces_is_level_and_its_first_word_centred() {
    // `kana` has its middle 30 px above the baseline, and Comic Mono, which
    // draws the b, elsewhere.
    let [mono, ..] = faces();
    let metrics = mono.metrics();
    let middle = (metrics.ascender + metrics.descender) / 2.0 * 100.0 / 2048.0;
    assert!((middle - 30.0).abs() > 1.0);
    let how = long(WritingMode::VerticalRl, f32::INFINITY);
    let near = |text: &str, face: &FaceInstance, expected: &[f32]| {
        let layout = laid(text, &[face, &mono], &how);
        let found = below_centre(&layout);
        assert_eq!(found.len(), expected.len(), "{text}");
        let mut pairs = found.iter().zip(expected);
        assert!(
            pairs.all(|(a, b)| (a - b).abs() < 1e-3),
            "{text}: {found:?}, not {expected:?}"
        );
    };
    let face = kana(true, &[]);
    near("\u{3042}ab", &face, &[30.0, 30.0]);
    near("\u{3042}ba", &face, &[middle, middle]);
    // The bracket of a face without vertical forms is turned, but no word.
    near("\u{3042}\u{300c}ba", &kana(false, &[]), &[middle; 3]);
    near("\u{3042}\u{300c}", &kana(false, &[]), &[30.0]);
}

#[test]
fn a_new_first_word_moves_the_turned_text_of_later_lines() {
    let [mono, ..] = faces();
    let face = kana(true, &[]);
    let chain = [&face, &mono];
    let how = long(WritingMode::VerticalRl, 200.0);
    let mut layout = laid("\u{3042}\u{3042}\u{3042}b", &chain, &how);
    // How far below the pen of the kana before it the b stands.
    let last = |layout: &ParagraphLayout| {
        let line = layout.lines().last().unwrap();
        let glyphs: Vec<Glyph> = line.runs().flat_map(|run| run.glyphs()).collect();
        glyphs[1].y - glyphs[0].y
    };
    let before = last(&layout);
    let text = "a\u{3042}";
    let spans = [StyleSpan {
        range: 0..text.len(),
        style: style(&chain, 100.0),
    }];
    let changed = layout.edit(&mut ShapeCache::new(), 0..0, text, &spans);
    let whole = "a\u{3042}\u{3042}\u{3042}\u{3042}b";
    assert!(layout == laid(whole, &chain, &how));
    assert_eq!((changed, layout.line_count()), (0.0..layout.height(), 3));
    assert!((last(&layout) - before).abs() > 1.0);
}

#[test]
fn turned_text_keeps_a_middle_per_em() {
    // 100 and 50 px of a face whose middle is 0,3 em up, and 50 px of Comic Mono.
    let [mono, ..] = faces();
    let face = kana(true, &[]);
    let text = "\u{3042}aab";
    let spans = [(0..4, 100.0), (4..6, 50.0)].map(|(range, size)| StyleSpan {
        range,
        style: style(&[&face, &mono], size),
    });
    let how = long(WritingMode::VerticalRl, f32::INFINITY);
    let layout = ParagraphLayout::new(&mut ShapeCache::new(), text, &spans, &how);
    let found = below_centre(&layout);
    let mut pairs = found.iter().zip([30.0, 15.0, 15.0]);
    assert!(pairs.all(|(a, b)| (a - b).abs() < 1e-3), "{found:?}");
}

#[test]
fn a_line_of_small_text_is_as_high_as_that_text() {
    let face = kana(true, &[]);
    let text = "\u{3042}\u{3042}";
    let spans = [(0..3, 100.0), (3..6, 20.0)].map(|(range, size)| StyleSpan {
        range,
        style: style(&[&face], size),
    });
    // In no width, each character has a line of its own.
    for mode in MODES {
        let how = long(mode, 0.0);
        let layout = ParagraphLayout::new(&mut ShapeCache::new(), text, &spans, &how);
        let heights: Vec<f32> = layout.lines().map(|line| line.height()).collect();
        assert_eq!(heights.len(), 2);
        assert!((heights[0] - 109.0).abs() < 1e-3, "{mode:?}");
        assert!((heights[1] - 21.8).abs() < 1e-3, "{mode:?}: {heights:?}");
    }
    // In a vertical line it is centred 30 px above the first text's baseline,
    // so all of it lies above that.
    let how = long(WritingMode::VerticalRl, 0.0);
    let layout = ParagraphLayout::new(&mut ShapeCache::new(), text, &spans, &how);
    let line = layout.lines().last().unwrap();
    assert!((line.ascent - 40.0).abs() < 1e-3 && (line.descent + 20.0).abs() < 1e-3);
    // The upright glyph, 10 px wide, starts 5 px left of the line's centre.
    let glyph = line.runs().next().unwrap().glyphs().next().unwrap();
    assert!((glyph.y - line.top - 10.9 - 5.0).abs() < 1e-3);
}

#[test]
fn vertical_lines_break_justify_and_end_with_an_ellipsis() {
    let face = kana(true, &[]);
    let text = "\u{3042}".repeat(5);
    let how = ParagraphStyle {
        align: Align::Justify,
        max_lines: NonZeroUsize::new(2),
        ..long(WritingMode::VerticalLr, 250.0)
    };
    let layout = laid(&text, &[&face], &how);
    // Two characters to a line, parted by the half em that is left; then the
    // ellipsis, a turned character (UAX #50), which this face draws as
    // `.notdef` half an em long.
    let lines = lines(&layout);
    assert_eq!(texts(&layout, &text), [&text[..6], &text[6..]]);
    let glyphs = |line: &Line| -> Vec<_> {
        let runs = line.runs();
        let glyphs = runs.flat_map(|run| run.glyphs().map(move |g| (g.id, g.x, run.turned)));
        glyphs.collect()
    };
    assert_eq!(glyphs(&lines[0]), [(2, 80.0, false), (2, 230.0, false)]);
    let last = glyphs(&lines[1]);
    assert_eq!(last[..2], [(2, 80.0, false), (2, 180.0, false)]);
    assert_eq!(last.last(), Some(&(0, 200.0, true)));
    assert!(layout.truncated());
}

#[test]
fn right_to_left_upright_text_runs_up_the_line() {
    let face = kana(true, &[]);
    // An override gives the kana a right-to-left level.
    let text = "\u{202e}\u{3042}\u{300c}";
    let how = ParagraphStyle {
        direction: Some(Direction::RightToLeft),
        ..long(WritingMode::VerticalRl, 300.0)
    };
    let layout = laid(text, &[&face], &how);
    let line = first(&layout);
    // They end at the line's bottom, the first character the lowest.
    let glyphs: Vec<Glyph> = line.runs().flat_map(|run| run.glyphs()).collect();
    let drawn: Vec<_> = glyphs.iter().filter(|g| g.advance > 0.0).collect();
    assert_eq!(drawn.len(), 2);
    assert_eq!((drawn[0].x, drawn[0].cluster), (180.0, 6));
    assert_eq!((drawn[1].x, drawn[1].cluster), (280.0, 3));
    assert_eq!(drawn[1].id, 2);
}

#[test]
fn lines_start_at_the_one_that_holds_a_place_across_them() {
    let how = long(WritingMode::VerticalLr, ADVANCE);
    let layout = in_mono("a b\nc\n\nd e f\n", &how);
    let lines = lines(&layout);
    assert_eq!(lines.len(), 8);
    for (index, line) in lines.iter().enumerate() {
        for y in [line.top, line.top + line.height() / 2.0] {
            assert!(layout.lines_from(y).eq(lines[index..].iter().cloned()));
        }
    }
    for y in [layout.height(), 1e9, f32::INFINITY] {
        assert!(layout.lines_from(y).eq(layout.lines()), "{y}");
    }
    for y in [-1.0, f32::NEG_INFINITY, f32::NAN] {
        assert!(layout.lines_from(y).eq(lines[7..].iter().cloned()), "{y}");
    }
}
