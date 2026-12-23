//! Texts chosen to be slow: a character of a long one takes no more work than
//! one of a short one, nor one in a font that asks for more than a run may do.

use std::borrow::Cow;
use std::sync::Arc;

use faetype::face::Face;

use super::*;

/// Marks that no lookup places stand beside their letter, one above another.
#[test]
fn marks_beside_a_letter() {
    let letters = include_bytes!("../data/shaping/more/fonts/letters.ttf");
    let face = Face::parse(Cow::Borrowed(letters), 0).expect("the font parses");
    let font = FaceInstance::new(Arc::new(face), &[]);
    let glyphs = steady([2_000, 16_000], |marks| {
        Case::new(font.clone(), format!("a{}", "\u{301}".repeat(marks)))
    });
    let heights: Vec<_> = glyphs[1..].iter().map(|glyph| glyph.y_offset).collect();
    assert!(heights.len() == 16_000 && heights.is_sorted_by(|one, next| one < next));
}

/// Every glyph once, each of which 40 lookups may begin at.
#[test]
fn glyphs_met_for_the_first_time() {
    let context = || lookup(5, 0, vec![subtable(1, 0x20FF, [Is(1), Is(0)])]);
    let font = font(&[gsub(40, (0..40).map(|_| context()).collect())]);
    let glyphs = steady([2_000, 8_000], |count| {
        Case::new(font.clone(), ('!'..).take(count).collect::<String>())
    });
    assert!(glyphs.len() > 7_900);
}

/// Letters that each split into a dot and a base, as those of Noto Nastaliq
/// Urdu do, with a lookup that puts marks on either of two ligatures.
#[test]
fn letters_of_a_dot_and_a_base() {
    let split = subtable(A, A, [Is(1), At(vec![2, MARK, B])]);
    // For type 5 in place of a base's anchor the anchors of a ligature's parts.
    let ligature = |glyph| attach(glyph, table([Is(1), At(anchor(0, 0))]));
    let font = font(&[
        (b"GDEF", gdef(None)),
        gsub(1, vec![lookup(2, 0, vec![split])]),
        gpos(1, vec![lookup(5, 0, vec![ligature(C), ligature(C + 1)])]),
    ]);
    let glyphs = steady([500, 2_000], |letters| {
        Case::new(font.clone(), "a".repeat(letters))
    });
    assert_eq!(glyphs.len(), 4_000);
}

/// Hidden characters, at each of which a rule looks for the letter behind them
/// all and calls a lookup that looks for one before them all. As the font has
/// no space to show in their place, they leave at the end.
#[test]
fn hidden_characters_seen_in_two_ways() {
    const JOINER: u16 = 0x2060;
    let one = |glyph| At(coverage(glyph, glyph));
    let rule = [
        Is(3),
        Is(0),
        Is(1),
        one(JOINER),
        Is(1),
        one(B),
        Is(1),
        Is(0),
        Is(1),
    ];
    let marks = At(table([Is(1), Is(0), At(anchor(0, 0))]));
    let bases = At(table([Is(1), At(anchor(0, 0))]));
    let seat = subtable(JOINER, JOINER, [one(C), Is(1), marks, bases]);
    let lookups = vec![lookup(8, 0, vec![table(rule)]), lookup(4, 0, vec![seat])];
    let font = font(&[(b"GDEF", gdef(None)), gpos(1, lookups)]);
    let glyphs = steady([500, 2_000], |count| {
        Case::new(font.clone(), format!("a{}b", "\u{2060}".repeat(count)))
    });
    assert_eq!(glyphs.len(), 2);
}

/// Lookups that begin at every letter, but only with the last of their
/// subtables: to find that out takes more work than a run has for it, and what
/// it couldn't find out it doesn't look for again.
#[test]
fn letters_of_which_a_run_cannot_learn_enough() {
    let context = |first, last| subtable(first, last, [Is(1), Is(0)]);
    let glyphs = steady([4_000, 8_000], |lookups| {
        let mut subtables = vec![context(1, 1); 99];
        subtables.push(context(1, 0x20FF));
        let mut all = vec![lookup(5, 0, subtables); lookups];
        all[0] = lookup(1, 0, vec![substitute(A, B)]);
        Case::new(font(&[gsub(lookups, all)]), "abcdefghij")
    });
    // The font is taken as it is, and only the first lookup does something.
    assert_eq!(ids(&glyphs), plain("bbcdefghij"));
}
