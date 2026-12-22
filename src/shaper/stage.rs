//! For tests of what comes behind the lookups: a font of boxes, and a run that
//! is read and ended as simply as they allow. It prints the glyphs as the cases
//! of `engine` have them.

use std::borrow::Cow;
use std::sync::Arc;

use super::*;
use crate::face::Face;
use crate::outline::glyf;
use crate::tables::tests::{Bytes, sfnt};
use crate::unicode::props::{GeneralCategory, get};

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

fn name(character: char) -> String {
    let named = NAMED.iter().find(|named| named.0 == character);
    named.map_or(character.into(), |named| named.1.into())
}

pub struct Stage {
    instance: FaceInstance,
    checked: Checked,
    /// The characters whose glyphs `GDEF` has as marks, or none for no `GDEF`.
    pub marks: &'static str,
    /// Whether a `GPOS` positions the run.
    pub gpos: bool,
}

/// The tables of a font of em 1.000. A glyph is as wide as its ink, 500 and 10
/// for its number, and 500 high from the baseline. If `boxes` has it, it has
/// that advance and that ink, from left and bottom to right and top.
pub fn tables(boxes: &[(char, u16, [i16; 4])]) -> Vec<(&'static [u8; 4], Vec<u8>)> {
    let mut hmtx = Bytes::default();
    hmtx.u16(500).i16(0);
    let mut glyphs = vec![vec![]];
    for (at, character) in characters().enumerate() {
        let width = 510 + 10 * at as i16;
        let own = boxes.iter().find(|own| own.0 == character);
        let (advance, ink) = own.map_or((width as u16, [0, 0, width, 500]), |own| (own.1, own.2));
        let [left, bottom, right, top] = ink;
        hmtx.u16(advance).i16(left);
        let corners = [(left, bottom), (right, bottom), (left, top)];
        let contour = corners.map(|(x, y)| (x, y, true)).to_vec();
        glyphs.push(glyf::tests::simple_glyph(&[contour], false));
    }
    let count = glyphs.len() as u16;
    let (glyf, loca, _) = glyf::tests::tables(&glyphs);
    let mut head = Bytes::default();
    head.u32(0x0001_0000).bytes(&[0; 8]).u32(0x5f0f_3cf5);
    head.u16(0).u16(1000).bytes(&[0; 34]);
    let mut hhea = Bytes::default();
    hhea.u32(0x0001_0000).bytes(&[0; 30]).u16(count);
    let mut maxp = Bytes::default();
    maxp.u32(0x0000_5000).u16(count);
    vec![
        (b"glyf", glyf),
        (b"head", head.0),
        (b"hhea", hhea.0),
        (b"hmtx", hmtx.0),
        (b"loca", loca),
        (b"maxp", maxp.0),
    ]
}

impl Stage {
    /// The font of [`tables`] with the table `kern`.
    pub fn kerned(kern: Vec<u8>) -> Stage {
        let mut tables = tables(&[]);
        tables.push((b"kern", kern));
        Stage::new(tables)
    }

    pub fn new(mut tables: Vec<(&'static [u8; 4], Vec<u8>)>) -> Stage {
        tables.sort();
        let face = Face::parse(Cow::Owned(sfnt(0x0001_0000, &tables)), 0).unwrap();
        Stage {
            instance: FaceInstance::new(Arc::new(face), &[]),
            checked: Checked::default(),
            marks: "",
            gpos: false,
        }
    }

    /// The glyphs of `text` from left to right, kerned and with their marks
    /// placed. It runs to the left if it is Phoenician.
    pub fn shape(&self, text: &str) -> String {
        self.shape_with(text, "", |_| ())
    }

    /// [`Stage::shape`] with the feature `kern` on for each character that has
    /// a 1 in `kern`, or for all if that is empty, and with `change` made to
    /// the row before.
    pub fn shape_with(&self, text: &str, kern: &str, change: impl Fn(&mut Row)) -> String {
        let work = Work::of_run(text.len());
        self.shape_within(text, kern, change, &work)
    }

    pub fn shape_within(
        &self,
        text: &str,
        kern: &str,
        change: impl Fn(&mut Row),
        work: &Work,
    ) -> String {
        let shaped = match text.contains(|c| ('\u{10900}'..='\u{1091F}').contains(&c)) {
            true => Direction::RightToLeft,
            false => Direction::LeftToRight,
        };
        let run = Run {
            text,
            range: 0..text.len(),
            script: Script::Common,
            language: "",
            direction: shaped,
            size: 0,
        };
        let kerning = self.checked.kern(&self.instance.face().font());
        let across = kerning.is_some_and(|kerning| kerning.across);
        let recipe = Recipe {
            shaped,
            entries: vec![],
            placing: 0,
            units: 0..0,
            settings: vec![Setting {
                tag: Tag::new(b"kern"),
                value: 1,
                switch: u32::from(!kern.is_empty()),
                entries: 0..0,
            }],
            gpos: self.gpos,
            kern: kerning.is_some(),
            beside: !self.gpos && !across,
            ..super::tests::recipe()
        };
        let mut scratch = Scratch::default();
        let mut job = Job::new(
            &self.instance,
            &run,
            &[],
            &self.checked,
            &recipe,
            work,
            &mut scratch,
        );
        self.read(&mut job, text, kern);
        change(&mut job.row);
        for place in 0..job.row.len() {
            let glyph = job.row[place].glyph;
            job.placed.push(ShapedGlyph {
                x_advance: self.instance.advance(glyph, job.scratch) as i32,
                ..ShapedGlyph::default()
            });
        }
        if recipe.kern {
            super::kern::kern(&mut job);
        }
        for place in 0..job.row.len() {
            let placed = &mut job.placed[place];
            if job.row[place].is_mark() {
                if recipe.beside && shaped == Direction::LeftToRight {
                    placed.x_offset -= placed.x_advance;
                }
                placed.x_advance = 0;
            }
            if job.row[place].hidden != 0 {
                (placed.x_advance, placed.x_offset) = (0, 0);
            }
        }
        if recipe.beside {
            beside::beside(&mut job);
        }
        print(&job)
    }

    fn read(&self, job: &mut Job, text: &str, kern: &str) {
        use GeneralCategory::{Mc, Me, Mn};
        let mut cluster = 0;
        for (at, character) in text.chars().enumerate() {
            let category = get(character).general_category;
            if !matches!(category, Mn | Mc | Me) && character != '\u{200D}' {
                cluster = at as u32;
            }
            let hidden = match character {
                '\u{200D}' => hidden::ZWJ,
                '\u{200C}' => hidden::ZWNJ,
                '\u{34F}' => hidden::OTHER,
                _ => 0,
            };
            let is_mark = match self.marks {
                "" => category == Mn && hidden == 0,
                marks => marks.contains(character),
            };
            job.row.push(Record {
                character,
                cluster,
                glyph: glyph(character),
                class: if is_mark { glyph_class::MARK as u8 } else { 0 },
                hidden,
                switches: u32::from(kern.as_bytes().get(at) == Some(&b'1')),
                ..Record::default()
            });
        }
    }
}

fn print(job: &Job) -> String {
    let flagged: Vec<u32> = (0..job.row.len())
        .filter(|&place| job.row[place].is(history::UNSAFE))
        .map(|place| job.row[place].cluster)
        .collect();
    let mut glyphs: Vec<String> = (0..job.row.len())
        .map(|place| {
            let (record, placed) = (&job.row[place], &job.placed[place]);
            let name = match record.hidden {
                0 => name(record.character),
                _ => "space".into(),
            };
            let offset = match (placed.x_offset, placed.y_offset) {
                (0, 0) => String::new(),
                (x, y) => format!("@{x},{y}"),
            };
            let flag = if flagged.contains(&record.cluster) {
                "#1"
            } else {
                ""
            };
            format!(
                "{name}={}{offset}+{}{flag}",
                record.cluster, placed.x_advance
            )
        })
        .collect();
    if job.recipe.shaped == Direction::RightToLeft {
        glyphs.reverse();
    }
    glyphs.join("|")
}
