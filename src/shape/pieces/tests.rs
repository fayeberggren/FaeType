//! Random small fonts, shaped from pieces and by all lookups.

use super::*;
use crate::shape::boxes::glyph;
use crate::shape::held::tests::{Maker, run};
use crate::shape::lookups::tests::{Part, join, table};
use crate::shape::read::read;
use crate::shape::run::{BYTES, Learnt, close, lookups};
use crate::shape::*;
use crate::tables::kern::tests::{pairs, table as kern_table};
use crate::tables::layout::tests::coverage1;

/// The glyphs of `run` put together from pieces, which may come to `most` bytes, if they
/// can be, and what all lookups give.
fn both(
    font: &FaceInstance,
    run: &Run,
    features: &[Feature],
    most: usize,
    learnt: &mut Learnt,
) -> (Option<Vec<ShapedGlyph>>, Vec<ShapedGlyph>) {
    let work = Work::of_run(run.text.len());
    (font.face().shaping()).with_job(font, run, features, &work, |job| {
        let (instance, checked, recipe) = (font, job.checked, job.recipe);
        let asked = &Asked {
            instance,
            run,
            checked,
            recipe,
        };
        let new = || Pieces::new(most).into();
        learnt.pieces.get_or_insert_with(new);
        let own = put_together(asked, features, &work.share(), learnt);
        read(job);
        lookups(job);
        (own, close(job))
    })
}

/// Shapes texts in font `number`, whose pieces become known on the way, and compares what
/// is put together from them with what all lookups give. How many were.
fn compare(number: u64) -> usize {
    let mut make = Maker::new(number);
    let font = make.font();
    let direction = make.one_of(&[Direction::LeftToRight, Direction::RightToLeft]);
    let features = [b"ss01", b"ss02", b"aalt"].map(|tag| Feature::new(tag, make.below(3) as u32));
    let size = make.one_of(&[0, 0, 0, 10]);
    let mut learnt = Learnt::default();
    let mut count = 0;
    for text in 0..TEXTS {
        let letters: Vec<String> = (0..=make.below(4)).map(|_| make.text()).collect();
        let letters = letters.concat();
        let run = run(&letters, size, direction);
        if let (Some(own), all) = both(&font, &run, &features, BYTES, &mut learnt) {
            assert_eq!(own, all, "font {number}, text {text}: {letters:?}");
            count += 1;
        }
    }
    count
}

const TEXTS: usize = 60;

/// What a letter does can hang on others than those beside it, and a hidden one that a
/// run begins with leaves in a font without a space. The first text shows the letters
/// where nothing of that happens.
#[test]
fn letters_give_way_to_what_stands_farther_off() {
    let mut without = boxes::tables(&[]);
    let cmap = without.iter_mut().find(|table| table.0 == b"cmap");
    let space = [[0, 0, 0, b' ']; 2].concat();
    let cmap = &mut cmap.expect("a cmap").1;
    let at = cmap.windows(8).position(|bytes| bytes == space);
    cmap[at.expect("a space")..][..8].copy_from_slice(&[0, 0, 0, 1, 0, 0, 0, 1]);
    let fonts = [boxes::font(boxes::tables(&[])), boxes::font(without)];
    assert_eq!(fonts[1].face().cmap_glyph(' '), None);
    for (first, others) in [
        ("a🇩b", ["🇩🇩🇩", "a🇩🇩🇩🇩b"]),
        ("a👩b👩", ["👩\u{200D}👩", "a👩\u{200D}👩b"]),
        ("a\u{200C}b", ["\u{200C}ab", "\u{200C}\u{200C}b"]),
        ("a\u{34F}\u{301}b", ["\u{34F}\u{301}b", "\u{200C}\u{301}b"]),
        (
            "\u{10900}\u{200C}\u{10901}",
            ["\u{200C}\u{10901}", "\u{10901}\u{200C}\u{10900}"],
        ),
    ] {
        for (number, font) in fonts.iter().enumerate() {
            let direction = match first.starts_with('\u{10900}') {
                true => Direction::RightToLeft,
                false => Direction::LeftToRight,
            };
            let mut learnt = Learnt::default();
            for text in [first, others[0], others[1], first] {
                let (own, all) = both(font, &run(text, 0, direction), &[], BYTES, &mut learnt);
                assert!(own.is_none_or(|own| own == all), "font {number}, {text:?}");
            }
        }
    }
}

/// From right to left a mark at the end begins a pair of the table `kern`, and only
/// there. `a` has another one, unless it becomes `c` with the `b` behind it.
#[test]
fn the_last_piece_of_a_run_is_known_by_its_end() {
    let [a, b, c, d, mark] = ['a', 'b', 'c', 'd', '\u{301}'].map(glyph);
    let ligatures = table![1, table![1, table![c, 2, b]]];
    let ligatures = table![4, 0, 1, table![1, coverage1(&[a]), ligatures]];
    let feature = table![1, b"ccmp", table![0, 1, 0]];
    let script = table![1, b"DFLT", table![table![0, 0xFFFF, 1, 0], 0]];
    let gsub = table![1, 0, script, feature, table![1, ligatures]];
    let mut list = [(a, d, 50), (mark, a, 30)];
    list.sort();
    let mut tables = boxes::tables(&[]);
    tables.push((b"GSUB", gsub));
    tables.push((b"kern", kern_table(false, &[(1, 0, pairs(&list))])));
    let font = boxes::font(tables);
    let mut learnt = Learnt::default();
    for text in ["da\u{301}d", "da\u{301}", "dab\u{301}", "da\u{301}"] {
        let run = run(text, 0, Direction::RightToLeft);
        let (own, all) = both(&font, &run, &[], BYTES, &mut learnt);
        assert_eq!(own, Some(all), "{text:?}");
    }
}

/// Runs with ever new letters, and one long run with ever new pairs of the same ones.
#[test]
fn pieces_keep_to_their_room() {
    let mut make = Maker::new(0);
    let font = make.font();
    let mut learnt = Learnt::default();
    let (most, mut full) = (1 << 16, 0);
    for (runs, letters, length) in [(60, 20_000, 100), (3, 100, 20_000)] {
        for _ in 0..runs {
            let letter = |_| char::from_u32(0x4E00 + make.below(letters) as u32);
            let text: String = (0..length).filter_map(letter).collect();
            let run = run(&text, 0, Direction::LeftToRight);
            let (own, all) = both(&font, &run, &[], most, &mut learnt);
            full += usize::from(own.is_none());
            assert!(own.is_none_or(|own| own == all));
            let bytes = learnt.pieces.as_ref().expect("the pieces").bytes();
            // The last thing that finds room may double a table.
            assert!(bytes < 2 * most, "{bytes} bytes");
        }
    }
    assert!(full > 1, "full {full} times");
}

#[test]
fn pieces_give_what_the_lookups_do() {
    let number = |name, other| {
        std::env::var(name).map_or(other, |number: String| number.parse().expect("a number"))
    };
    let first = number("FAETYPE_TEST_FIRST", 0);
    let fonts = number("FAETYPE_TEST_FONTS", 200);
    let count: usize = (first..first + fonts).map(compare).sum();
    let all = fonts as usize * TEXTS;
    assert!(count > all / 3, "{count} of {all} are from pieces");
}
