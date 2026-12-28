//! Random small fonts, shaped from pieces and by all lookups.

use super::*;
use crate::face::Face;
use crate::outline::glyf;
use crate::shape::boxes::glyph;
use crate::shape::compare::tests::words;
use crate::shape::held::tests::{Maker, run};
use crate::shape::lookups::tests::{Part, join, table};
use crate::shape::read::read;
use crate::shape::run::{BYTES, Learnt, close, lookups};
use crate::shape::*;
use crate::tables::kern::tests::{pairs, table as kern_table};
use crate::tables::layout::tests::coverage1;
use crate::tables::tests::{Bytes, sfnt};
use std::borrow::Cow;
use std::sync::Arc;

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

/// A minimal font with glyph `1 + i` for `chars[i]` and extra `tables`.
fn font_of(chars: &[char], mut extra: Vec<(&'static [u8; 4], Vec<u8>)>) -> FaceInstance {
    let mut hmtx = Bytes::default();
    hmtx.u16(500).i16(0);
    let mut glyphs = vec![vec![]];
    let mut groups: Vec<[u32; 3]> = vec![];
    for (at, &ch) in chars.iter().enumerate() {
        hmtx.u16(500).i16(0);
        let contour = [(0, 0), (500, 0), (0, 500)]
            .map(|(x, y)| (x, y, true))
            .to_vec();
        glyphs.push(glyf::tests::simple_glyph(&[contour], false));
        groups.push([ch.into(), ch.into(), 1 + at as u32]);
    }
    let count = glyphs.len() as u16;
    let (glyf, loca, _) = glyf::tests::tables(&glyphs);
    groups.sort();
    let mut cmap = Bytes::default();
    cmap.u16(0).u16(1).u16(3).u16(10).u32(12);
    cmap.u16(12).u16(0).u32(16 + 12 * u32::from(count - 1));
    cmap.u32(0).u32(u32::from(count - 1));
    for n in groups.into_iter().flatten() {
        cmap.u32(n);
    }
    let mut head = Bytes::default();
    head.u32(0x0001_0000).bytes(&[0; 8]).u32(0x5f0f_3cf5);
    head.u16(0).u16(1000).bytes(&[0; 34]);
    let mut hhea = Bytes::default();
    hhea.u32(0x0001_0000).bytes(&[0; 30]).u16(count);
    let mut maxp = Bytes::default();
    maxp.u32(0x0000_5000).u16(count);
    extra.extend([
        (b"cmap", cmap.0),
        (b"glyf", glyf),
        (b"head", head.0),
        (b"hhea", hhea.0),
        (b"hmtx", hmtx.0),
        (b"loca", loca),
        (b"maxp", maxp.0),
    ]);
    extra.sort();
    let face = Face::parse(Cow::Owned(sfnt(0x0001_0000, &extra)), 0).unwrap();
    FaceInstance::new(Arc::new(face), &[])
}

/// In a non-joining USE script with `init`/`fina`, a syllable containing a ZWNJ
/// ends its word while an otherwise identical syllable without one joins the next.
#[test]
fn use_word_forms_match_lookups() {
    let chars = [
        ' ', '\u{200C}', '\u{A98F}', '\u{A9BA}', '\u{A9B6}', 'a', 'b',
    ];
    let ka = 3u16;
    let single = |delta: u16| table![1, 0, 1, table![1, coverage1(&[ka]), delta]];
    let features = table![2, b"init", table![0, 1, 0], b"fina", table![0, 1, 1]];
    let script = table![1, b"java", table![table![0, 0xFFFF, 2, 0, 1], 0]];
    let gsub = table![1, 0, script, features, table![2, single(3), single(4)]];
    let font = font_of(&chars, vec![(b"GSUB", gsub)]);
    let mut learnt = Learnt::default();
    let p1 = "\u{A98F}\u{200C}\u{A9BA}\u{A9B6}";
    let p2 = "\u{A98F}\u{A9BA}\u{A9B6}";
    let q = "\u{A98F}\u{A9BA}";
    for text in [format!("{p1}{q}"), format!("{p2} "), format!("{p2}{q}")] {
        let r = Run {
            script: Script::Javanese,
            ..run(&text, 0, Direction::LeftToRight)
        };
        let (own, all) = both(&font, &r, &[], BYTES, &mut learnt);
        assert!(own.is_none_or(|own| own == all), "{text:?}");
    }
}

/// A syllable truncated at the 128-glyph limit must not share its right side with
/// a shorter syllable ending in the same automaton state.
#[test]
fn a_syllable_at_the_limit_does_not_part_shorter_ones() {
    let chars = [' ', '\u{915}', '\u{916}', '\u{94D}', '\u{93F}', 'x'];
    let [ka, halant, below] = [2u16, 4, 6];
    // `blwf` gives `ka` a below-base form so `base` stays at 0 and `arrange`
    // merges the whole syllable to cluster 0 in old Indic (`deva`).
    let lig_set = table![1, table![below, 2, ka]];
    let blwf = table![4, 0, 1, table![1, coverage1(&[halant]), 1, lig_set]];
    let features = table![1, b"blwf", table![0, 1, 0]];
    let script = table![1, b"deva", table![table![0, 0xFFFF, 1, 0], 0]];
    let gsub = table![1, 0, script, features, table![1, blwf]];
    let font = font_of(&chars, vec![(b"GSUB", gsub)]);
    let mut learnt = Learnt::default();
    // 128 glyphs: hits `SYLLABLE` limit at the trailing halant.
    let p = "\u{915}\u{94D}".repeat(64);
    let q = "\u{916}\u{94D}\u{915}\u{94D}";
    let x = "\u{915}\u{93F}";
    for text in [format!("{p}{x}"), format!("{q} "), format!("{q}{x}")] {
        let r = Run {
            script: Script::Devanagari,
            ..run(&text, 0, Direction::LeftToRight)
        };
        let (own, all) = both(&font, &r, &[], BYTES, &mut learnt);
        assert!(own.is_none_or(|own| own == all), "{text:?}");
    }
}

/// A lesson that starts at a mark must not store a dotted-circle piece under that
/// mark's letter number.
#[test]
fn a_lesson_starting_at_a_mark_does_not_keep_a_dotted_circle() {
    let chars = ['a', '\u{301}', '\u{25CC}'];
    let font = font_of(&chars, vec![]);
    let text = "\u{301}a";
    let run = run(text, 0, Direction::LeftToRight);
    let work = Work::of_run(text.chars().count());
    let mut learnt = Learnt::default();
    learnt.pieces = Some(Pieces::new(BYTES).into());
    (font.face().shaping()).with_job(&font, &run, &[], &work, |job| {
        let asked = Asked {
            instance: &font,
            run: &run,
            checked: job.checked,
            recipe: job.recipe,
        };
        let whole = 0..text.len();
        assert!(lesson::learn(
            &asked,
            std::slice::from_ref(&whole),
            &work,
            &mut learnt
        ));
    });
    let pieces = learnt.pieces.as_ref().unwrap();
    let mark = pieces.letters.get(u32::from('\u{301}')) & !SHUT;
    let letter = pieces.letters.get(u32::from('a')) & !SHUT;
    assert!(!pieces.list[usize::from(mark)].is_known());
    assert!(pieces.list[usize::from(letter)].is_known());
}

/// Two shut letters that a later backtrack context joins must stop acting as shut
/// so subsequent runs put the joined piece together without falling back.
#[test]
fn shut_letters_that_later_join_are_found_as_pieces() {
    let [a, b, c] = ['a', 'b', 'c'].map(glyph);
    let sub = table![1, 0, 1, table![1, coverage1(&[c]), 1]];
    // Chained context format 1 at `c`: backtrack `[b, a]`, input `[c]`, calls lookup 1.
    let rule = words(&[2, b, a, 1, 0, 1, 0, 1]);
    let set = table![1, rule];
    let ctx = table![6, 0, 1, table![1, coverage1(&[c]), 1, set]];
    let feature = table![1, b"ccmp", table![0, 1, 0]];
    let script = table![1, b"DFLT", table![table![0, 0xFFFF, 1, 0], 0]];
    let gsub = table![1, 0, script, feature, table![2, ctx, sub]];
    let mut tables = boxes::tables(&[]);
    tables.push((b"GSUB", gsub));
    let font = boxes::font(tables);
    let mut learnt = Learnt::default();
    for text in ["xay", "xby", "abc", "abc"] {
        let (own, all) = both(
            &font,
            &run(text, 0, Direction::LeftToRight),
            &[],
            BYTES,
            &mut learnt,
        );
        assert_eq!(own, Some(all), "{text:?}");
    }
    assert!(learnt.quiet > 0, "second abc should reuse learnt piece");
}
