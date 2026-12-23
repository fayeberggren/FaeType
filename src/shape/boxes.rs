//! For tests of what comes behind the lookups: a font of boxes, and its runs
//! printed as `hb-shape` prints them.

use std::borrow::Cow;
use std::sync::Arc;

use super::read::read;
use super::run::{close, lookups};
use super::*;
use crate::face::Face;
use crate::outline::glyf;
use crate::tables::tests::{Bytes, sfnt};

/// The characters of the font, glyph 1 the first.
const LETTERS: &str = "abcdefghijklmnopqrstuvwxyz0123456789";
const NAMED: [(char, &str); 16] = [
    ('\u{301}', "acute"),
    ('\u{300}', "grave"),
    ('\u{323}', "below"),
    ('\u{20DD}', "circle"),
    ('\u{1D165}', "stem"),
    (' ', "space"),
    ('\u{200D}', "zwj"),
    ('\u{200C}', "zwnj"),
    ('\u{34F}', "cgj"),
    ('\u{10900}', "alf"),
    ('\u{10901}', "bet"),
    ('\u{10902}', "gaml"),
    ('\u{10903}', "delt"),
    ('\u{10904}', "he"),
    ('\u{10905}', "wau"),
    ('\u{360}', "double"),
];

fn characters() -> impl Iterator<Item = char> {
    LETTERS.chars().chain(NAMED.map(|(character, _)| character))
}

pub fn glyph(character: char) -> u16 {
    1 + characters().position(|c| c == character).unwrap() as u16
}

fn name(glyph: u16) -> String {
    let character = characters().nth(usize::from(glyph) - 1).unwrap();
    let named = NAMED.iter().find(|named| named.0 == character);
    named.map_or(character.into(), |named| named.1.into())
}

/// Tables of a font with their tags.
pub type Tables = Vec<(&'static [u8; 4], Vec<u8>)>;

/// The tables of a font of em 1.000. A glyph is as wide as its ink, 500 and 10
/// for its number, and 500 high from the baseline. If `boxes` has it, it has
/// that advance and that ink, from left and bottom to right and top.
pub fn tables(boxes: &[(char, u16, [i16; 4])]) -> Tables {
    let mut hmtx = Bytes::default();
    hmtx.u16(500).i16(0);
    let mut glyphs = vec![vec![]];
    let mut groups: Vec<[u32; 3]> = vec![];
    for (at, character) in characters().enumerate() {
        let width = 510 + 10 * at as i16;
        let own = boxes.iter().find(|own| own.0 == character);
        let (advance, ink) = own.map_or((width as u16, [0, 0, width, 500]), |own| (own.1, own.2));
        let [left, bottom, right, top] = ink;
        hmtx.u16(advance).i16(left);
        let corners = [(left, bottom), (right, bottom), (left, top)];
        let contour = corners.map(|(x, y)| (x, y, true)).to_vec();
        glyphs.push(glyf::tests::simple_glyph(&[contour], false));
        groups.push([character.into(), character.into(), 1 + at as u32]);
    }
    let count = glyphs.len() as u16;
    let (glyf, loca, _) = glyf::tests::tables(&glyphs);
    // Format 12, for platform 3 and encoding 10.
    groups.sort();
    let mut cmap = Bytes::default();
    cmap.u16(0).u16(1).u16(3).u16(10).u32(12);
    cmap.u16(12).u16(0).u32(16 + 12 * u32::from(count - 1));
    cmap.u32(0).u32(u32::from(count - 1));
    for number in groups.into_iter().flatten() {
        cmap.u32(number);
    }
    let mut head = Bytes::default();
    head.u32(0x0001_0000).bytes(&[0; 8]).u32(0x5f0f_3cf5);
    head.u16(0).u16(1000).bytes(&[0; 34]);
    let mut hhea = Bytes::default();
    hhea.u32(0x0001_0000).bytes(&[0; 30]).u16(count);
    let mut maxp = Bytes::default();
    maxp.u32(0x0000_5000).u16(count);
    vec![
        (b"cmap", cmap.0),
        (b"glyf", glyf),
        (b"head", head.0),
        (b"hhea", hhea.0),
        (b"hmtx", hmtx.0),
        (b"loca", loca),
        (b"maxp", maxp.0),
    ]
}

/// A table `GDEF` with a class for each of `glyphs`.
pub fn classes(glyphs: &[(char, u16)]) -> (&'static [u8; 4], Vec<u8>) {
    let mut glyphs: Vec<_> = glyphs.iter().map(|&(c, class)| (glyph(c), class)).collect();
    glyphs.sort();
    let mut gdef = Bytes::default();
    gdef.u32(0x0001_0000).u16(12).bytes(&[0; 6]);
    gdef.u16(2).u16(glyphs.len() as u16);
    for (glyph, class) in glyphs {
        gdef.u16(glyph).u16(glyph).u16(class);
    }
    (b"GDEF", gdef.0)
}

/// A table `GPOS` without any lookup.
pub fn positions() -> (&'static [u8; 4], Vec<u8>) {
    (b"GPOS", [0, 1].into_iter().chain([0; 8]).collect())
}

pub fn font(mut tables: Tables) -> FaceInstance {
    tables.sort();
    let face = Face::parse(Cow::Owned(sfnt(0x0001_0000, &tables)), 0).unwrap();
    FaceInstance::new(Arc::new(face), &[])
}

/// The glyphs of `text` from left to right. It is asked for in the direction
/// of its script.
pub fn shaped(font: &FaceInstance, text: &str, features: &[Feature]) -> String {
    let work = Work::of_run(text.len());
    shaped_within(font, text, features, &work, |_| ())
}

/// The sixteenths left of `left` once `text` is shaped, and its glyphs as
/// [`shaped`] prints them.
pub fn shaped_with(font: &FaceInstance, text: &str, left: u64) -> (u64, String) {
    let work = Work::of_run(1);
    work.pass(work.left() - left);
    let glyphs = shaped_within(font, text, &[], &work, |_| ());
    (work.left(), glyphs)
}

/// [`shaped`] with `change` made to the row that is read, before any lookup.
pub fn shaped_within(
    font: &FaceInstance,
    text: &str,
    features: &[Feature],
    work: &Work,
    change: impl Fn(&mut Row),
) -> String {
    let phoenician = |c| ('\u{10900}'..='\u{1091F}').contains(&c);
    let (script, direction) = match text.contains(phoenician) {
        true => (Script::Phoenician, Direction::RightToLeft),
        false => (Script::Latin, Direction::LeftToRight),
    };
    let run = Run {
        text,
        range: 0..text.len(),
        script,
        language: "",
        direction,
        size: 0,
    };
    let glyphs = (font.face().shaping()).with_job(font, &run, features, work, |job| {
        read(job);
        change(&mut job.row);
        lookups(job);
        close(job)
    });
    let shown = glyphs.iter().map(|glyph| {
        let cluster = text[..glyph.cluster as usize].chars().count();
        let offset = match (glyph.x_offset, glyph.y_offset) {
            (0, 0) => String::new(),
            (x, y) => format!("@{x},{y}"),
        };
        let flag = if glyph.unsafe_to_break { "#1" } else { "" };
        let (name, advance) = (name(glyph.glyph), glyph.x_advance);
        format!("{name}={cluster}{offset}+{advance}{flag}")
    });
    shown.collect::<Vec<_>>().join("|")
}
