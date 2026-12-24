//! Random texts, features, and styles.

use faetype::face::FaceInstance;
use faetype::layout::{Decoration, Faces, InlineBox, Style};
use faetype::shape::Feature;
use faetype::tables::Tag;

use crate::fonts::{Font, Fonts};
use crate::random::Random;

/// Characters that act on those beside them, and sequences that are one: spaces
/// and separators; joiners and other hidden characters; bidi controls; variation
/// selectors; marks on their own; brackets, digits, and punctuation; flags,
/// emoji, and syllables of several characters; places of boxes; and what no font
/// has.
#[rustfmt::skip]
const PIECES: [&str; 91] = [
    " ", "  ", "\t", "\n", "\r", "\r\n", "\u{b}", "\u{85}", "\u{2028}", "\u{2029}",
    "\u{a0}", "\u{202f}", "\u{3000}", "\u{1680}", "\u{200b}",
    "\u{200c}", "\u{200d}", "\u{200d}\u{200d}", "\u{2060}", "\u{34f}", "\u{ad}", "\u{feff}",
    "\u{180e}", "\u{115f}", "\u{1bca0}",
    "\u{200e}", "\u{200f}", "\u{61c}", "\u{202a}", "\u{202b}", "\u{202c}", "\u{202d}", "\u{202e}",
    "\u{2066}", "\u{2067}", "\u{2068}", "\u{2069}",
    "\u{fe00}", "\u{fe0e}", "\u{fe0f}", "\u{e0100}", "\u{180b}",
    "\u{301}", "\u{323}", "\u{308}\u{301}", "\u{338}", "\u{20e3}", "\u{64e}\u{651}", "\u{5b8}",
    "\u{93c}", "\u{94d}", "\u{e33}", "\u{e48}", "\u{1037}", "\u{17d2}", "\u{3099}",
    "(", ")", "[", "]", "«", "1", "23", "1\u{2044}2", "\u{663}", "-", "/", ".", ", ", "…", "\u{640}",
    "\u{5d0}", "\u{628}", "\u{4e00}\u{3001}", "To",
    "\u{1f1f3}\u{1f1f4}", "\u{1f1f3}", "\u{1f469}\u{200d}\u{1f4bb}", "\u{1f44b}\u{1f3fd}",
    "1\u{fe0f}\u{20e3}", "\u{2764}\u{fe0f}\u{200d}\u{1f525}",
    "\u{1f3f4}\u{e0067}\u{e0062}\u{e0065}\u{e006e}\u{e0067}\u{e007f}",
    "\u{1100}\u{1161}\u{11a8}", "\u{ac00}\u{11a8}", "\u{25cc}", "\u{fffc}", " \u{fffc}, ", "\u{fffc}\u{fffc}", "\u{600}\u{fffc}", "\0", "\u{10ffff}",
];

const LANGUAGES: [&str; 14] = [
    "",
    "",
    "",
    "en",
    "tr",
    "sr-Cyrl",
    "ar",
    "ur-PK",
    "zh-Hant-HK",
    "ja",
    "mr",
    "x-hbot41424344",
    "-",
    "\u{e9}\u{0}",
];

/// Features that shapers or layout ask for, beside those of the font.
const FEATURES: [&[u8; 4]; 12] = [
    b"kern", b"liga", b"calt", b"ccmp", b"mark", b"init", b"rand", b"frac", b"half", b"locl",
    b"aalt", b"none",
];

pub fn one<T: Clone>(random: &mut Random, things: &[T]) -> T {
    things[random.below(things.len())].clone()
}

/// A text of up to `pieces` pieces: texts set in one of `fonts` by test data,
/// letters of one of its scripts or of any other, and [`PIECES`]; then with a
/// few of its characters left out, doubled, or exchanged. Of one piece at most
/// where a font is endless, as such texts would take most of the suite's time.
/// O(pieces).
pub fn text(random: &mut Random, all: &Fonts, fonts: &[&Font], pieces: usize) -> String {
    let endless = fonts.iter().any(|font| font.is_endless());
    let pieces = if endless { pieces.min(1) } else { pieces };
    let mut text = Vec::new();
    for _ in 0..random.below(pieces + 1) {
        let font = one(random, fonts);
        let own = font.characters(&all.characters);
        match random.below(8) {
            0..2 if !font.texts.is_empty() => {
                text.extend(font.texts[random.below(font.texts.len())].chars().take(40));
            }
            0..4 if !own.is_empty() => {
                let (_, letters) = &own[random.below(own.len())];
                text.extend((0..1 + random.below(6)).map(|_| one(random, letters)));
            }
            4 => {
                let (_, letters) = &all.characters[random.below(all.characters.len())];
                text.extend((0..1 + random.below(4)).map(|_| one(random, letters)));
            }
            _ => text.extend(one(random, &PIECES).chars()),
        }
    }
    for _ in 0..random.below(4) {
        if text.is_empty() {
            break;
        }
        let (at, other) = (random.below(text.len()), random.below(text.len()));
        match random.below(3) {
            0 => {
                text.remove(at);
            }
            1 => text.insert(other, text[at]),
            _ => text.swap(at, other),
        }
    }
    text.into_iter().collect()
}

pub fn language(random: &mut Random) -> &'static str {
    one(random, &LANGUAGES)
}

/// Up to three features, half of them for a range of a text of `bytes` bytes.
/// O(1).
pub fn features(random: &mut Random, font: &Font, bytes: usize) -> Vec<Feature> {
    let any = |random: &mut Random| {
        let tag = match font.features.len() {
            0 => Tag::new(one(random, &FEATURES)),
            _ if random.below(4) == 0 => Tag::new(one(random, &FEATURES)),
            count => font.features[random.below(count)],
        };
        let ends = [0; 2].map(|_| random.below(bytes + 2) as u32);
        Feature {
            tag,
            value: one(random, &[0, 1, 1, 1, 2, 3, u32::MAX]),
            range: (random.below(2) == 0).then_some(ends[0]..ends[1]),
        }
    };
    (0..[0, 0, 1, 2, 3][random.below(5)])
        .map(|_| any(random))
        .collect()
}

/// A style in `faces`, with features of `font`. O(faces).
pub fn style(random: &mut Random, faces: &[FaceInstance], font: &Font) -> Style {
    let mut faces = faces.to_vec();
    let first = random.below(faces.len());
    faces.swap(0, first);
    let inline_box = InlineBox {
        width: one(random, &[30.0, 7.3, 0.0, -1.0, f32::INFINITY]),
        ascent: one(random, &[20.0, 200.0, 0.0, -3.0]),
        descent: one(random, &[5.0, 60.0, 0.0, -8.0]),
    };
    let spacings = [0.0, 0.0, 0.0, 0.0, 0.0, 2.5, -1.5, -40.0, f32::INFINITY];
    Style {
        faces: Faces::Chain(faces),
        size: one(random, &[16.0, 16.0, 9.5, 40.0, 100.3, 1.0, 0.0]),
        letter_spacing: one(random, &spacings),
        features: features(random, font, 0),
        language: language(random).into(),
        color: [1.0, 0.0, 0.0, 1.0],
        decoration: Decoration::default(),
        inline_box: (random.below(2) == 0).then_some(inline_box),
    }
}
