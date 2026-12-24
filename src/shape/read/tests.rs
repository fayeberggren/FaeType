//! Tests of reading, `read.rs` with `letter.rs`. Texts and rows are written as
//! code points: a row as the character of each glyph, 0 for glyph 0, with the
//! number of the character that its cluster begins at.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, OnceLock};

use super::*;
use crate::face::{Face, FaceInstance, Scratch};
use crate::shape::work::Work;
use crate::shape::{Checked, Part, Recipe, Rewrite, Setting, hidden, history, script};
use crate::tables::Tag;
use crate::tables::tests::{Bytes, sfnt};
use crate::unicode::normalize::{Form, normalize};
use crate::unicode::props::Script;

/// Characters of single code points and of rows `XXXX..YYYY`.
pub fn text(codes: &str) -> String {
    let code = |code: &str| u32::from_str_radix(code, 16).expect("a hexadecimal number");
    let row = |codes: &str| match codes.split_once("..") {
        Some((first, last)) => code(first)..=code(last),
        None => code(codes)..=code(codes),
    };
    let codes = codes.split_whitespace().flat_map(row);
    codes.filter_map(char::from_u32).collect()
}

/// A font and what a run asks of it.
pub struct Reading {
    face: FaceInstance,
    /// The character of each glyph from 1 on.
    glyphs: Vec<char>,
    pub recipe: Recipe,
    /// Whether `GDEF` counts.
    gdef: bool,
    direction: Direction,
    pub script: Script,
    /// The text before and behind the run.
    pub around: [&'static str; 2],
}

/// A font of `em` units whose glyphs advance ten times their number, but that of
/// U+302F by nothing. `forms` are lines of a character, a selector and the
/// character whose glyph they have, or none for a default one. `marks` have the
/// class of a mark in `GDEF`, and all others none; without `marks` there is no
/// `GDEF`.
fn font(em: u16, glyphs: &BTreeMap<char, u16>, forms: &str, marks: &str) -> Vec<u8> {
    let glyph = |character: char| glyphs[&character];
    let mut head = Bytes::default();
    head.u32(0x10000)
        .u32(0)
        .u32(0)
        .u32(0x5F0F_3CF5)
        .u16(0)
        .u16(em);
    head.bytes(&[0; 34]);
    let count = glyphs.values().max().map_or(1, |last| last + 1);
    let (mut hhea, mut hmtx, mut maxp) = (Bytes::default(), Bytes::default(), Bytes::default());
    hhea.u32(0x10000).bytes(&[0; 30]).u16(count);
    maxp.u32(0x5000).u16(count);
    for number in 0..count {
        let is_narrow = glyphs.get(&'\u{302F}') == Some(&number);
        hmtx.u16(if is_narrow { 0 } else { 10 * number }).u16(0);
    }

    let (mut groups, count) = (Bytes::default(), glyphs.len() as u32);
    groups.u16(12).u16(0).u32(16 + 12 * count).u32(0).u32(count);
    for (&character, &glyph) in glyphs {
        let code = u32::from(character);
        groups.u32(code).u32(code).u32(u32::from(glyph));
    }
    let forms: Vec<String> = forms.lines().map(text).collect();
    let selectors: BTreeSet<char> = forms
        .iter()
        .filter_map(|form| form.chars().nth(1))
        .collect();
    let (mut rows, mut lists) = (Bytes::default(), Bytes::default());
    let start = 10 + 11 * selectors.len();
    for selector in &selectors {
        let mut of: Vec<Vec<char>> = forms.iter().map(|form| form.chars().collect()).collect();
        of.retain(|form| form[1] == *selector);
        of.sort_unstable();
        let (default, own): (Vec<_>, Vec<_>) = of.iter().partition(|form| form.len() == 2);
        rows.u24(u32::from(*selector));
        rows.u32((start + lists.len()) as u32);
        lists.u32(default.len() as u32);
        for form in default {
            lists.u24(u32::from(form[0])).u8(0);
        }
        rows.u32((start + lists.len()) as u32);
        lists.u32(own.len() as u32);
        for form in own {
            lists.u24(u32::from(form[0])).u16(glyph(form[2]));
        }
    }
    let mut cmap = Bytes::default();
    cmap.u16(0).u16(2).u16(0).u16(5).u32(20);
    cmap.u16(3).u16(10).u32((20 + start + lists.len()) as u32);
    cmap.u16(14).u32((start + lists.len()) as u32);
    cmap.u32(selectors.len() as u32)
        .bytes(&rows.0)
        .bytes(&lists.0);
    cmap.bytes(&groups.0);

    let mut tables = vec![
        (b"cmap", cmap.0),
        (b"head", head.0),
        (b"hhea", hhea.0),
        (b"hmtx", hmtx.0),
        (b"maxp", maxp.0),
    ];
    if !marks.is_empty() {
        let mut marks: Vec<u16> = text(marks).chars().map(glyph).collect();
        marks.sort_unstable();
        // Class 3, and the same marks with an attachment class of 7.
        let mut gdef = Bytes::default();
        let size = 4 + 6 * marks.len() as u16;
        gdef.u16(1).u16(0).u16(12).u16(0).u16(0).u16(12 + size);
        for class in [3, 7] {
            gdef.u16(2).u16(marks.len() as u16);
            for &mark in &marks {
                gdef.u16(mark).u16(mark).u16(class);
            }
        }
        tables.insert(0, (b"GDEF", gdef.0));
    }
    sfnt(0x10000, &tables)
}

fn part(shaper: Shaper) -> Part {
    Part {
        shaper,
        stages: &[],
        fixed: &[],
        kind: |character| [character as u8, 9],
        goes_on: |_| false,
        rewrite: None,
        automaton: None,
        first: [&[]; 2],
        last: None,
    }
}

impl Reading {
    fn with(font: Vec<u8>, shaper: Shaper) -> Reading {
        let face = Face::parse(Cow::Owned(font), 0).expect("a sound font");
        let direction = match shaper {
            Shaper::Arabic | Shaper::Hebrew => Direction::RightToLeft,
            _ => Direction::LeftToRight,
        };
        Reading {
            face: FaceInstance::new(Arc::new(face), &[]),
            glyphs: Vec::new(),
            recipe: Recipe {
                part: Box::leak(Box::new(part(shaper))),
                shaper,
                tag: None,
                shaped: direction,
                entries: vec![],
                subtables: vec![],
                placing: 0,
                steps: vec![],
                choices: vec![],
                settings: vec![],
                start: 0b100,
                morx: false,
                gpos: false,
                mark: true,
                kern: false,
                beside: false,
                indic: OnceLock::new(),
            },
            gdef: true,
            direction,
            script: Script::Latin,
            around: ["x", ""],
        }
    }

    /// A run of `shaper` in a font of the characters `glyphs`.
    pub fn new(shaper: Shaper, glyphs: &str) -> Reading {
        Reading::of(shaper, 1000, glyphs, "", "")
    }

    /// The same in a [`font`].
    fn of(shaper: Shaper, em: u16, glyphs: &str, forms: &str, marks: &str) -> Reading {
        let glyphs: Vec<char> = text(glyphs).chars().collect();
        let map = glyphs.iter().copied().zip(1..).collect();
        let mut reading = Reading::with(font(em, &map, forms, marks), shaper);
        reading.glyphs = glyphs;
        reading
    }

    /// The run asked for against its script.
    pub fn turned(mut self) -> Reading {
        self.direction = match self.recipe.shaped {
            Direction::LeftToRight => Direction::RightToLeft,
            Direction::RightToLeft => Direction::LeftToRight,
            _ => Direction::BottomToTop,
        };
        self
    }

    fn part(mut self, change: impl FnOnce(&mut Part)) -> Reading {
        let mut part = part(self.recipe.part.shaper);
        change(&mut part);
        self.recipe.part = Box::leak(Box::new(part));
        self
    }

    /// The row of a text.
    pub fn row(&self, text: &str) -> Vec<Record> {
        let mut row = Vec::new();
        self.job(text, |job| row.extend_from_slice(job.row.all()));
        row
    }

    /// Calls `then` with a job that has read a text.
    pub fn job(&self, text: &str, then: impl FnOnce(&mut Job)) {
        let [before, behind] = self.around;
        let run = Run {
            text: &[before, text, behind].concat(),
            range: before.len()..before.len() + text.len(),
            script: self.script,
            language: "",
            direction: self.direction,
            size: 0,
        };
        let checked = Checked {
            gdef: match self.gdef {
                true => self.face.face().font().place(Tag::new(b"GDEF")),
                false => None,
            },
            ..Checked::default()
        };
        let work = Work::of_run(text.chars().count());
        let mut scratch = Scratch::default();
        let mut job = Job::new(
            &self.face,
            &run,
            &[],
            &checked,
            &self.recipe,
            &work,
            &mut scratch,
        );
        read(&mut job);
        then(&mut job);
    }

    /// The row of a text of code points, as the module says.
    pub fn read(&self, codes: &str) -> String {
        let text = text(codes);
        let shown = self.row(&text).into_iter().map(|record| {
            let glyph = match record.glyph {
                0 => 0,
                glyph => u32::from(self.glyphs[usize::from(glyph) - 1]),
            };
            let cluster = text[..record.cluster as usize].chars().count();
            format!("{glyph:X}={cluster}")
        });
        shown.collect::<Vec<_>>().join(" ")
    }

    /// Checks lines of a text and its row.
    #[track_caller]
    pub fn check(&self, lines: &str) {
        for line in lines.lines().filter(|line| !line.trim().is_empty()) {
            let (text, row) = line.split_once(':').expect("a text and a row");
            assert_eq!(self.read(text), row.trim(), "of {}", text.trim());
        }
    }
}

/// Every character that Unicode names a mark or a letter of these tests.
const LATIN: &str = "20 61..63 E1 E2 E4 E7 1EA1 1EA5 1EAD 1E09 1FA 212B 300..304 308 316 323 327 338 344 \
                     34F 41 C5 25CC";

/// What `reader` reads a text as, from its start.
fn characters(reader: &mut Reader, scratch: &mut Scratch, text: &str) -> Vec<Character> {
    (reader.cluster, reader.behind_zwj, reader.odd) = Default::default();
    let characters = text.char_indices();
    characters.map(|its| reader.read(its, scratch)).collect()
}

#[test]
fn the_first_clusters_are_those_of_the_table() {
    Reading::new(Shaper::Default, "61").job("", |job| {
        let mut reader = Reader::new(job);
        first_clusters(|text| characters(&mut reader, job.scratch, text));
    });
}

fn first_clusters(mut characters: impl FnMut(&str) -> Vec<Character>) {
    let listed = text("200D 1F3FB..1F3FF FF9E FF9F E0020..E007F");
    for character in (0..=0x10_FFFF).filter_map(char::from_u32) {
        let mut joins = |before: &str| {
            let read = characters(&format!("{before}{character}"));
            let read = read.last().expect("a character");
            read.cluster as usize != before.len()
        };
        let properties = props::get(character);
        let always = properties.general_category.is_mark() || listed.contains(character);
        let pictograph = always || properties.extended_pictographic;
        assert_eq!(joins("a"), always, "{character:?}");
        assert_eq!(joins("a\u{200D}"), pictograph, "{character:?}");
        assert!(!joins(""), "{character:?}");
    }
    let mut clusters = |codes: &str| -> Vec<u32> {
        let text = text(codes);
        let starts: Vec<u32> = text.char_indices().map(|(at, _)| at as u32).collect();
        let number =
            |its: &Character| starts.binary_search(&its.cluster).expect("a character") as u32;
        characters(&text).iter().map(number).collect()
    };
    // Regional indicators in pairs, counted anew behind any other character.
    assert_eq!(clusters("1F1E6 1F1E7 1F1E8 1F1E9 1F1EA"), [0, 0, 2, 2, 4]);
    assert_eq!(clusters("1F1E6 301 1F1E7 1F1E8"), [0, 0, 2, 2]);
    // A pictograph only directly behind a ZWJ, whatever stands before that.
    assert_eq!(clusters("61 200D 2764 200D 301 2764"), [0, 0, 0, 0, 0, 5]);
}

#[test]
fn a_character_splits_as_far_as_the_font_and_the_shaper_have_it() {
    let latin = Reading::new(Shaper::Default, LATIN);
    latin.check(
        "1EA5: 1EA5=0
         212B: 212B=0
         344: 344=0
         212B 301: 1FA=0
         61 302 301: 1EA5=0
         61 301 302: E1=0 302=0
         E1 302: E1=0 302=0
         1EA5 323: 1EAD=0 301=0
         61 344: E4=0 301=0
         61 308 62: E4=0 62=2
         301 301: 301=0 301=0",
    );
    // The first step that the font has, for a character alone, and glyph 0.
    Reading::new(Shaper::Default, "61 E2 301 302").check(
        "1EA5: E2=0 301=0
         E1: 61=0 301=0
         1EAD: 0=0",
    );
    Reading::new(Shaper::Default, "61 301 302").check("1EA5: 61=0 302=0 301=0");
    Reading::new(Shaper::Default, "61 E2 302").check("1EA5: 0=0");
    // Hangul keeps what the font has and joins nothing.
    Reading::new(Shaper::Hangul, LATIN).check(
        "1EA5 323: 1EA5=0 323=0
         61 301 327: 61=0 327=0 301=0",
    );
    Reading::new(Shaper::Hangul, "61 E2 301 302 323").check("1EA5 323: E2=0 323=0 301=0");
}

#[test]
fn the_shapers_with_syllables_split_all_and_join_no_marks() {
    let indic = "915 928 929 930 931 93C 958 9A1 9AF 9BC 9BE 9C7 9CB 9DC 9DF B92 BD7 B94";
    Reading::new(Shaper::Indic, indic).check(
        "958: 915=0 93C=0
         929: 929=0
         928 93C: 929=0
         931: 931=0
         931 93C: 931=0 93C=0
         9DC: 9DC=0
         B94: B94=0
         9AF 9BC: 9DF=0
         9DF: 9DF=0
         9CB: 9C7=0 9BE=0",
    );
    // What stays whole stays so without a glyph too.
    Reading::new(Shaper::Indic, "930 93C").check("931: 0=0");
    Reading::new(Shaper::Khmer, "17C1 17BE 17C4 17C5").check(
        "17BE: 17C1=0 17BE=0
         17C4 17C5: 17C1=0 17C4=0 17C1=0 17C5=0
         17BF: 0=0",
    );
    Reading::new(Shaper::Myanmar, "1025 1026 102E").check("1026: 1026=0\n1025 102E: 1026=0");
    let universal = "1B05 1B06 1B35 DD9 DDC DCF DCA DDD";
    Reading::new(Shaper::Universal, universal).check(
        "1B05 1B35: 1B06=0
         DDD: DD9=0 DCF=0 DCA=0",
    );
}

#[test]
fn marks_stand_in_the_order_of_the_table() {
    // One mark of each class, in the order of the table.
    let classes: [(u8, u32); 57] = [
        (1, 0x334),
        (6, 0x16FF0),
        (84, 0xC55),
        (91, 0xC56),
        (103, 0xE38),
        (7, 0x93C),
        (8, 0x3099),
        (9, 0x94D),
        (24, 0x5C1),
        (25, 0x5C2),
        (21, 0x5BC),
        (23, 0x5BF),
        (19, 0x5B9),
        (11, 0x5B1),
        (12, 0x5B2),
        (13, 0x5B3),
        (15, 0x5B5),
        (16, 0x5B6),
        (17, 0x5B7),
        (18, 0x5B8),
        (10, 0x5B0),
        (14, 0x5B4),
        (20, 0x5BB),
        (22, 0x5BD),
        (26, 0xFB1E),
        (33, 0x651),
        (27, 0x64B),
        (28, 0x64C),
        (29, 0x64D),
        (30, 0x64E),
        (31, 0x64F),
        (32, 0x650),
        (34, 0x652),
        (35, 0x670),
        (36, 0x711),
        (107, 0xE48),
        (118, 0xEB8),
        (122, 0xEC8),
        (216, 0xF39),
        (129, 0xF71),
        (132, 0xF74),
        (130, 0xF72),
        (202, 0x321),
        (214, 0x1DCE),
        (216, 0x31B),
        (218, 0x302A),
        (220, 0x316),
        (222, 0x59A),
        (224, 0x302E),
        (226, 0x1D16D),
        (228, 0x5AE),
        (230, 0x301),
        (232, 0x315),
        (233, 0x35C),
        (234, 0x35D),
        (240, 0x345),
        (220, 0xFC6),
    ];
    let row: Vec<char> = classes
        .iter()
        .filter_map(|&(_, code)| char::from_u32(code))
        .collect();
    for (&(class, _), &mark) in classes.iter().zip(&row) {
        assert_eq!(
            props::get(mark).canonical_combining_class,
            class,
            "{mark:?}"
        );
    }
    let glyphs: String = row
        .iter()
        .map(|mark| format!("{:X} ", u32::from(*mark)))
        .collect();
    let reading = Reading::new(Shaper::Default, &glyphs);
    let text: String = "a".chars().chain(row.iter().rev().copied()).collect();
    let marks: Vec<char> = reading.row(&text)[1..]
        .iter()
        .map(|mark| mark.character)
        .collect();
    assert_eq!(marks, row);
    // The table has every class that Unicode has, and 1A60 is the last too.
    let classes: BTreeSet<u8> = classes.iter().map(|&(class, _)| class).collect();
    for character in (0..=0x10_FFFF).filter_map(char::from_u32) {
        let properties = props::get(character);
        let class = properties.canonical_combining_class;
        assert!(class == 0 || classes.contains(&class) && properties.general_category.is_mark());
    }
    Reading::new(Shaper::Universal, "1A20 1A60 301 F71 F39").check(
        "1A20 1A60 301: 1A20=0 301=0 1A60=0
         1A20 F71 F39: 1A20=0 F39=0 F71=0",
    );
}

#[test]
fn the_order_of_marks_is_that_of_the_normalization_test() {
    let path = "ucd/NormalizationTest.txt";
    let root = env!("CARGO_MANIFEST_DIR");
    let Ok(file) = std::fs::read_to_string(format!("{root}/target/data/{path}")) else {
        return crate::test_data::not_run("the_order_of_marks", path);
    };
    let lines = file
        .lines()
        .map(|line| line.split('#').next().unwrap_or(""));
    let lines = lines.filter(|line| line.contains(';'));
    let columns: Vec<Vec<String>> = lines
        .map(|line| line.split(';').map(text).collect())
        .collect();
    let all: BTreeSet<char> = columns
        .iter()
        .flatten()
        .flat_map(|text| text.chars())
        .collect();
    // A font of all the characters, and one of those that don't split.
    let whole: Vec<char> = all.into_iter().collect();
    let is_split =
        |character: &char| normalize(&character.to_string(), Form::Nfd) != character.to_string();
    let (_, parts): (Vec<char>, Vec<char>) =
        whole.iter().partition(|&character| is_split(character));
    let [whole, parts] = [whole, parts].map(|glyphs| {
        let map = glyphs.into_iter().map(|character| (character, 1)).collect();
        Reading::with(font(1000, &map, "", ""), Shaper::Default)
    });
    let classes = |record: &Record| props::get(record.character).canonical_combining_class;
    for line in &columns {
        let nfd = &line[2];
        let read = |reading: &Reading, text: &str| {
            let row = reading.row(text).into_iter();
            row.map(|record| record.character).collect::<String>()
        };
        let row = read(&parts, nfd);
        let mut sorted = parts.row(nfd);
        for marks in sorted.chunk_by_mut(|a, b| (classes(a) == 0) == (classes(b) == 0)) {
            marks.sort_by_key(classes);
        }
        let sorted: String = sorted.iter().map(|record| record.character).collect();
        // Equal marks of one class keep their order but for the four that sort
        // beside their class.
        let odd = |c: char| matches!(c, '\u{F39}' | '\u{FC6}' | '\u{1A60}');
        if !nfd.contains(odd) {
            assert_eq!(&sorted, nfd, "of {nfd:?}");
        }
        for text in &line[..2] {
            // Whatever the text is written with, the row is the same, and says
            // the same as the text.
            assert_eq!(read(&parts, text), row, "of {text:?}");
            let joined = read(&whole, text);
            if !nfd.contains(odd) {
                assert_eq!(normalize(&joined, Form::Nfd), nfd.as_str(), "of {text:?}");
            }
        }
    }
}

#[test]
fn a_character_with_a_selector_has_the_form_that_the_font_names() {
    let forms = "61 FE00 62\nE9 FE00\n4E00 E0100\n4E01 E0100 4E00\n2A FE00\n301 FE00 300";
    let glyphs = "20 61 62 65 E1 E9 300 301 4E00 4E01 FE00 FE01";
    let reading = Reading::of(Shaper::Default, 1000, glyphs, forms, "");
    reading.check(
        "61 FE00: 62=0
         E9 FE00: E9=0
         4E00 E0100: 4E00=0
         4E01 E0100: 4E00=0
         4E01 FE00: 4E01=0 FE00=0
         61 FE00 FE01: 62=0 FE01=0
         61 FE01 FE00: 61=0 FE01=0 FE00=0
         2A FE00: 0=0 FE00=0
         61 301 FE01: E1=0 FE01=0
         61 FE01 301: 61=0 FE01=0 301=0
         61 FE00 301: E1=0
         61 301 FE00: E1=0
         62 301 FE00: 62=0 300=0",
    );
    // Nothing splits beside one, and nothing stands in for a missing glyph.
    let reading = Reading::new(Shaper::Default, "20 61 2010 300 301 FE00");
    reading.check(
        "E1 300: 61=0 301=0 300=0
         E1 FE00: 0=0 FE00=0
         E1 300 FE00: 0=0 300=0 FE00=0
         2011: 2010=0
         2011 FE00: 0=0 FE00=0
         2003 FE00: 0=0 FE00=0",
    );
}

#[test]
fn a_missing_space_keeps_its_width_and_no_glyph_is_missed_twice() {
    // The glyph of 0020 is 1, and advances 10.
    let widths = |em: u16, glyphs: &str, spaces: &str| -> Vec<i32> {
        let reading = Reading::of(Shaper::Default, em, glyphs, "", "");
        let width = |space| {
            let row = reading.row(&String::from(space));
            assert!(row[0].is(history::SPACE | history::AS_READ));
            assert_eq!((row[0].glyph, row[0].character), (1, space));
            row[0].advance
        };
        text(spaces).chars().map(width).collect()
    };
    let spaces = "A0 2000..2006 2009 200A 202F 205F 3000";
    assert_eq!(
        widths(1000, "20", spaces),
        [
            10, 500, 1000, 500, 1000, 333, 250, 167, 200, 63, 5, 222, 1000
        ]
    );
    // Halves go up: 1.001 / 2, 1.002 / 4, 1.003 / 6 and 1.000 / 16 have them.
    assert_eq!(widths(1001, "20", "2002 2004"), [501, 334]);
    assert_eq!(widths(1002, "20", "2005"), [251]);
    assert_eq!(widths(1003, "20", "2004 2006"), [334, 167]);
    // A digit, and a stop or a comma, that the font has: glyphs 2 to 4.
    assert_eq!(widths(1000, "20 37 35 2C", "2007 2008"), [30, 40]);
    assert_eq!(widths(1000, "20 2C 2E", "2007 2008"), [10, 30]);
    assert_eq!(widths(1000, "20", "2007 2008"), [10, 10]);

    let reading = Reading::new(Shaper::Default, "20 2002");
    reading.check("2000: 2002=0\n2002: 2002=0\n1680: 0=0\n2011: 0=0\n41: 0=0");
    assert_eq!(reading.row("\u{2000}")[0].history, history::AS_READ);
    Reading::new(Shaper::Default, "61").check("A0: 0=0\n2003: 0=0");
}

#[test]
fn a_record_has_the_rest_that_its_glyph_and_character_say() {
    let glyphs = "61 62 301 34F 20DD 903 200B";
    let of = |marks| Reading::of(Shaper::Default, 1000, glyphs, "", marks);
    // `GDEF` decides alone, if it has classes and counts.
    let row = of("62 301").row("ab\u{301}\u{20DD}");
    let classes: Vec<_> = row
        .iter()
        .map(|record| (record.class, record.attachment))
        .collect();
    assert_eq!(classes, [(0, 0), (3, 7), (3, 7), (0, 0)]);
    let mut refused = of("62 301");
    refused.gdef = false;
    for reading in [of(""), refused] {
        // Else a mark is an Mn that isn't hidden.
        let row = reading.row("ab\u{301}\u{34F}\u{20DD}\u{903}\u{200B}");
        let classes: String = row.iter().map(|record| record.class.to_string()).collect();
        assert_eq!(classes, "1131111");
        assert!(row.iter().all(|record| record.attachment == 0));
    }
    let row = of("").row("ab");
    let expected = Record {
        character: 'b',
        cluster: 1,
        switches: 0b100,
        advance: 20,
        glyph: 2,
        class: 1,
        kind: b'b',
        rank: 9,
        history: history::AS_READ,
        ..Record::default()
    };
    assert_eq!(row[1], expected);
}

#[test]
fn hidden_characters_say_what_they_are_hidden_as() {
    let reading = Reading::new(Shaper::Default, "61");
    let mut hides = Vec::new();
    reading.job("", |job| {
        let reader = Reader::new(job);
        let characters = (0..=0x10_FFFF).filter_map(char::from_u32);
        let hidden = |its| (its, reader.learn(its, job.scratch).record.hidden);
        hides = characters.map(hidden).collect();
    });
    for (character, hidden) in hides {
        let expected = match character {
            '\u{200D}' => hidden::ZWJ,
            '\u{200C}' => hidden::ZWNJ,
            '\u{180B}'..='\u{180D}' | '\u{180F}' | '\u{E0020}'..='\u{E007F}' => hidden::FIXED,
            '\u{115F}' | '\u{1160}' | '\u{3164}' | '\u{FFA0}' | '\u{1BCA0}'..='\u{1BCA3}' => 0,
            _ if props::get(character).default_ignorable => hidden::OTHER,
            _ => 0,
        };
        assert_eq!(hidden, expected, "{character:?}");
    }
    let row = reading.row("a\u{200D}\u{200C}\u{E0041}\u{AD}\u{1160}");
    let hidden: Vec<u8> = row.iter().map(|record| record.hidden).collect();
    assert_eq!(hidden, [0, 1, 2, 4, 8, 0]);
}

/// Whether each U+034F of a text's row holds the marks around it apart.
fn blocks(reading: &Reading, codes: &str) -> Vec<bool> {
    let row = reading.row(&text(codes)).into_iter();
    let joiners = row.filter(|record| record.character == '\u{34F}');
    joiners
        .map(|record| {
            let fixed = record.hidden == hidden::FIXED;
            assert!(fixed || record.hidden == hidden::OTHER);
            assert_eq!(record.is(history::AS_READ), !fixed);
            fixed
        })
        .collect()
}

#[test]
fn a_grapheme_joiner_blocks_marks_that_would_change_places() {
    let reading = Reading::new(Shaper::Default, LATIN);
    for (text, expected) in [
        ("61 301 34F 323", &[true][..]),
        ("61 323 34F 301", &[false]),
        ("61 301 34F 301", &[false]),
        ("61 34F 323", &[false]),
        ("61 301 34F 62", &[false]),
        ("61 301 34F", &[false]),
        ("34F 301", &[false]),
        ("61 301 34F 34F 323", &[false, false]),
        ("61 323 301 34F 327 301 34F 316", &[true, true]),
        // By the classes that sort, not Unicode's: 18 is before 14.
        ("61 5B8 34F 5B4", &[false]),
        ("61 5B4 34F 5B8", &[true]),
    ] {
        assert_eq!(blocks(&reading, text), expected, "{text}");
    }
    // A joiner's marks are asked before one composes away.
    reading.check("61 301 34F 323: E1=0 34F=0 323=0");
    // An Arabic mark that comes first is lower than all others, and one of
    // class 220 than one of class 230.
    let arabic = Reading::new(Shaper::Arabic, "628");
    assert_eq!(blocks(&arabic, "628 64E 34F 654"), [true]);
    assert_eq!(blocks(&arabic, "628 654 34F 655"), [true]);
    assert_eq!(blocks(&arabic, "628 655 34F 654"), [false]);
}

#[test]
fn arabic_marks_that_modify_a_letter_come_first() {
    let reading = Reading::new(Shaper::Arabic, "622 623 627 628 64B..658 670 6DC 6E3 34F");
    reading.check(
        "628 64E 654: 628=0 654=0 64E=0
         628 64E 655: 628=0 655=0 64E=0
         628 651 654 655: 628=0 655=0 654=0 651=0
         628 6E3 6DC 650: 628=0 6E3=0 6DC=0 650=0
         627 64E 653: 622=0 64E=0
         627 6DC 653: 622=0 6DC=0
         627 654 655: 623=0 655=0",
    );
    // Only those that lead their class.
    reading.check(
        "628 653 654 64E: 628=0 64E=0 653=0 654=0
         628 654 653 654 64E: 628=0 654=0 64E=0 653=0 654=0
         628 64E 34F 654: 628=0 64E=0 34F=0 654=0",
    );
    // In no other shaper.
    let default = Reading::new(Shaper::Default, "628 64E 654");
    default.check("628 654 64E: 628=0 64E=0 654=0");
}

#[test]
fn hebrew_swaps_one_pair_and_joins_points_without_a_mark_feature() {
    let glyphs =
        "5D0..5EA 5B0..5C2 5C4 591 316 FB1D FB1F FB2A..FB36 FB38..FB3C FB3E FB49 FB4B..FB4E";
    let mut reading = Reading::new(Shaper::Hebrew, glyphs);
    reading.check(
        "5D0 5B7 5B0 5BD: 5D0=0 5B7=0 5BD=0 5B0=0
         5D0 5BD 5B4 5B8: 5D0=0 5B8=0 5BD=0 5B4=0
         5D0 5B7 5B4 591: 5D0=0 5B7=0 591=0 5B4=0
         5D0 5B7 5BD: 5D0=0 5B7=0 5BD=0
         5D0 5B7 5B0 5B4 5BD: 5D0=0 5B7=0 5B0=0 5B4=0 5BD=0
         5D0 5B7 5B8 5B0 5BD 591: 5D0=0 5B7=0 5B8=0 5BD=0 5B0=0 591=0
         5E9 5BC 5C1: 5E9=0 5C1=0 5BC=0",
    );
    reading.recipe.mark = false;
    reading.check(
        "5D0 5B7: FB2E=0
         5D9 5B4: FB1D=0
         5E9 5BC 5C1: FB2C=0
         5E9 5C2 5BC: FB2D=0
         5E9 5C1: FB2A=0
         5D0 5BC 5B7: FB30=0 5B7=0
         FB2E: FB2E=0",
    );
    let default = Reading::new(Shaper::Default, glyphs);
    default.check("5D0 5B7: 5D0=0 5B7=0\nFB2E 5BC: 5D0=0 5BC=0 5B7=0");
}

#[test]
fn a_run_shaped_against_its_script_turns_its_graphemes_round() {
    let reading = Reading::new(Shaper::Default, LATIN).turned();
    // All that UAX #29 keeps together does, unchanged and in one cluster: a
    // line end, a prefix, a conjunct, and a syllable of letters. But a sign over
    // a row of digits doesn't join the first of them, and a ZWNJ goes to the
    // letter's other side.
    reading.check(
        "61 301 62: 62=2 E1=0
         61 200D 301 62 327: 62=3 327=3 61=0 0=0 301=0
         62: 62=0
         61 200C 62: 62=2 0=0 61=0
         61 D A 62: 62=3 0=1 0=1 61=0
         D4E 61 62: 62=2 0=0 61=0
         6DD 61 62: 62=2 61=1 0=0
         61 915 94D 937 62: 62=4 0=1 0=1 0=1 61=0
         61 1100 1161 11A8 62: 62=4 0=1 0=1 0=1 61=0",
    );
    // Marks that begin the run don't go on from the letter that comes before
    // them now, whose own marks they neither sort nor compose with.
    reading.check(
        "316 62 327: 62=1 327=1 316=0
         327 62 316: 62=1 316=1 327=0
         301 61: 61=1 301=0
         301 327 61: 61=2 327=0 301=0
         344 62: 62=1 344=0",
    );
}

/// A joiner stands between the same two characters in a turned run, if it says
/// how these two join, and not how its own letter looks.
#[test]
fn a_joiner_goes_round_with_the_letters_that_it_stands_between() {
    let reading = Reading::new(Shaper::Default, "61");
    let turned = |script, codes: &str| {
        let (text, mut read) = (text(codes), Vec::new());
        reading.job(&text, |job| {
            let mut reader = Reader::new(job);
            let characters = text.char_indices();
            read = characters
                .map(|its| reader.read(its, job.scratch))
                .collect();
        });
        let turned = turn(&text, script, read);
        let codes = turned.iter().map(|its| u32::from(its.character));
        codes.map(|code| format!("{code:X}")).collect::<Vec<_>>()
    };
    #[rustfmt::skip]
    let cases = [
        // Between letters that join, with marks before it and behind.
        (Script::Arabic, "628 200C 627", "627 200C 628"),
        (Script::Arabic, "628 200D 20", "20 200D 628"),
        (Script::Arabic, "20 200D 628", "628 200D 20"),
        (Script::Arabic, "628 200D 200C 627", "627 200C 200D 628"),
        (Script::Arabic, "628 64E 200C 627", "627 200C 628 64E"),
        (Script::Arabic, "628 64E 200C 651 200D 627", "627 200D 200C 628 64E 651"),
        (Script::Arabic, "628 200D", "200D 628"),
        (Script::Arabic, "200C 64E 628", "628 200C 64E"),
        (Script::Arabic, "628 200D 1F4BB 627", "627 628 200D 1F4BB"),
        (Script::Syriac, "712 200C 710", "710 200C 712"),
        (Script::Mongolian, "1820 180B 200D 1828", "1828 200D 1820 180B"),
        (Script::Nko, "7CA 7EB 200C 7CB", "7CB 200C 7CA 7EB"),
        // Half forms and conjuncts, also of a script whose halants join nothing.
        (Script::Devanagari, "915 94D 200D 20", "20 915 94D 200D"),
        (Script::Devanagari, "915 94D 200D 937 20", "20 915 94D 200D 937"),
        (Script::Devanagari, "915 94D 200C 937", "937 200C 915 94D"),
        (Script::Devanagari, "915 94D 200D 200C 937", "937 200C 915 94D 200D"),
        (Script::Sinhala, "DBB DCA 200D DBA", "DBA DBB DCA 200D"),
        // Before marks, whose place it tells.
        (Script::Khmer, "1780 200C 17CA 17B7 1781", "1781 1780 200C 17CA 17B7"),
        (Script::Hebrew, "5D0 5B7 200C 5BD 5D1", "5D1 5D0 5B7 200C 5BD"),
        // Between letters that could make a ligature, and in an emoji.
        (Script::Latin, "66 200C 200C 69", "69 200C 200C 66"),
        (Script::Latin, "66 200D 69", "69 66 200D"),
        (Script::Latin, "1F469 200D 1F4BB 61", "61 1F469 200D 1F4BB"),
    ];
    for (script, codes, expected) in cases {
        assert_eq!(turned(script, codes).join(" "), expected, "of {codes}");
    }
}

#[test]
fn a_run_asked_for_from_right_to_left_is_mirrored() {
    let glyphs = "28 29 61 338 3C 3E 226E 226F 2264";
    let setting = |tag, switch| Setting {
        tag: Tag::new(tag),
        value: 1,
        switch,
        entries: 0..1,
    };
    let mut reading = Reading::new(Shaper::Default, glyphs).turned();
    reading.recipe.settings = vec![setting(b"rtla", 1), setting(b"rtlm", 2)];
    // 2265 is not in the font, and 61 has no mirror.
    reading.check("28 61: 61=1 29=0\n2264: 2264=0\n3C 338: 226F=0\n226E: 226F=0");
    let switches = |reading: &Reading, text: &str| -> Vec<u32> {
        reading
            .row(text)
            .iter()
            .map(|record| record.switches)
            .collect()
    };
    assert_eq!(
        switches(&reading, "(a\u{2264}\u{338}"),
        [0b110, 0b110, 0b110, 0b100]
    );
    // What asks is the direction that the caller names.
    reading.recipe.shaped = Direction::RightToLeft;
    reading.check("28 61: 29=0 61=1");
    reading.direction = Direction::LeftToRight;
    reading.check("28 61: 61=1 28=0");
    assert_eq!(switches(&reading, "a("), [0b100, 0b100]);
}

#[test]
fn a_mark_that_begins_the_text_sits_on_a_dotted_circle() {
    let mut reading = Reading::new(Shaper::Default, LATIN);
    reading.around = ["", "x"];
    reading.check(
        "301 61: 25CC=0 301=0 61=1
         34F: 25CC=0 34F=0
         488: 25CC=0 0=0
         200D 301: 0=0 301=0
         61 301: E1=0",
    );
    assert!(!reading.row("\u{301}")[0].is(history::CIRCLE));
    assert_eq!(reading.row("\u{34F}")[0].hidden, 0);
    let turned = Reading {
        around: ["", ""],
        ..Reading::new(Shaper::Default, LATIN).turned()
    };
    turned.check("301 327 61 302: E2=2 25CC=0 327=0 301=0");
    let without = Reading {
        around: ["", ""],
        ..Reading::new(Shaper::Default, "61 301")
    };
    without.check("301 61: 301=0 61=1");
    Reading::new(Shaper::Default, LATIN).check("301 61: 301=0 61=1");
}

#[test]
fn a_vowel_sign_that_imitates_a_letter_gets_a_dotted_circle() {
    let glyphs = "905 907 930 93C 93E 946 94D A85 ABE AC5 25CC 200B 200D 61";
    let reading = Reading::new(Shaper::Indic, glyphs);
    reading.check(
        "905 946: 905=0 25CC=0 946=0
         905 200D 946: 905=0 200D=0 25CC=0 946=0
         61 93E 946: 61=0 93E=0 946=0
         905 93C 946: 905=0 93C=0 946=0
         930 94D 907: 930=0 94D=0 25CC=2 907=2
         930 94D 930 94D 907: 930=0 94D=0 930=2 94D=2 25CC=4 907=4
         94D 907: 94D=0 907=1
         A85 ABE AC5: A85=0 25CC=0 ABE=0 AC5=0
         905 946 946: 905=0 25CC=0 946=0 946=0",
    );
    Reading::new(Shaper::Universal, "905 946").check("905 946: 905=0 0=0 946=0");
    Reading::new(Shaper::Default, glyphs).check("905 946: 905=0 946=0");
    let flags = |reading: &Reading, codes: &str| -> String {
        let mut flags = Vec::new();
        reading.job(&text(codes), |job| flags = job.row.flags());
        (flags.into_iter().map(|flag| if flag { '!' } else { '.' })).collect()
    };
    // From its first character through what is hidden behind the last.
    assert_eq!(flags(&reading, "61 930 94D 907 200B 200B 61"), "...!!!!.");
    assert_eq!(flags(&reading, "930 94D 200B 907 61 200B"), "..!!!..");
    assert_eq!(flags(&reading, "905 946 200B"), "...!");
    // No sequence goes from one grapheme to another that is turned round.
    Reading::new(Shaper::Indic, glyphs).turned().check(
        "905 946 61: 61=2 905=0 25CC=0 946=0
         930 94D 907: 907=2 930=0 94D=0
         907 930 94D: 930=1 94D=1 907=0
         946 905: 905=1 946=0",
    );
}

#[test]
fn the_context_is_five_characters_on_each_side() {
    let text = "abcd\u{301}\u{200D}efg\u{301}\u{200D}h ij";
    let run = |range| Run {
        text,
        range,
        script: Script::Latin,
        language: "",
        direction: Direction::LeftToRight,
        size: 0,
    };
    let sides = |range| {
        let run = run(range);
        [before(&run).collect::<String>(), behind(&run).collect()]
    };
    let end = text.len();
    assert_eq!(sides(9..10), ["\u{200D}\u{301}dcb", "fg\u{301}\u{200D}h"]);
    assert_eq!(sides(0..end), ["", ""]);
    assert_eq!(sides(2..end - 2), ["ba", "ij"]);
}

/// A script that makes one cluster of a letter and puts U+0062 first in it.
fn rewrite(_: &mut Job, letter: &mut Vec<Record>) {
    let cluster = letter[0].cluster.min(letter[letter.len() - 1].cluster);
    let first = Record {
        character: 'b',
        ..letter[0]
    };
    letter.insert(0, first);
    letter
        .iter_mut()
        .for_each(|record| record.cluster = cluster);
}

#[test]
fn a_script_puts_other_characters_in_the_place_of_a_letters() {
    let rewriting = || {
        Reading::new(Shaper::Thai, "61 62 63 E1 301 200D").part(|part| {
            part.goes_on = |character| character == 'c';
            part.rewrite = Some(Rewrite {
                takes: |_| true,
                letter: rewrite,
            });
        })
    };
    // The general rules take what it puts there, and characters that share a
    // cluster with an end of the letter stay with it.
    rewriting().check(
        "61: 62=0 61=0
         61 301: 62=0 E1=0
         61 63: 62=0 61=0 63=0
         61 63 200D 200D 61: 62=0 61=0 63=0 62=0 200D=0 62=0 200D=0 62=4 61=4",
    );
    rewriting()
        .turned()
        .check("63 61 200D 61: 62=3 61=3 62=1 61=1 62=1 200D=1 62=0 63=0");
    // No letter of the Default part has these.
    let plain = Reading::new(Shaper::Thai, "61 63 200D");
    plain.check("61 63 200D: 61=0 63=1 200D=1");
}

/// Numbers that look drawn, the same in each run.
pub struct Drawn(pub u64);

impl Drawn {
    pub fn below(&mut self, end: usize) -> usize {
        // xorshift64.
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % end as u64) as usize
    }

    fn text(&mut self, from: &[char], longest: usize) -> String {
        let count = 1 + self.below(longest);
        (0..count).map(|_| from[self.below(from.len())]).collect()
    }
}

const SHAPERS: [Shaper; 9] = [
    Shaper::Default,
    Shaper::Arabic,
    Shaper::Hangul,
    Shaper::Hebrew,
    Shaper::Indic,
    Shaper::Khmer,
    Shaper::Myanmar,
    Shaper::Thai,
    Shaper::Universal,
];

/// Characters with a rule of their own somewhere, and some without.
const ODD: &str = "20 28 41 61 62 C5 E1 E2 A0 1EA5 212B 226E 300..304 308 316 323 327 338 344 345 34F \
                   34F 5B0 5B4 5B7 5B8 5BC 5BD 5C1 5D0 5E9 622 623 627 628 64E 651 653..655 6DC 8D3 \
                   915 928 929 930 931 93C 94D 958 9AF 9BC 9DC B94 F39 F71..F75 FC6 1025 1026 102E \
                   1780 17BE 17C4 1A60 1B05 1B06 1B35 2000 2003 2011 200B 200C 200D 2764 1F3FB 1F1E6 \
                   1F1E7 AC00 AC01 1160 180B E0041 E0100 FE00 FE00 FB2A FB2E FFA0 1D15E 1D165 1100 1161 \
                   11A8 302E 302F E33 E38 E48";

#[test]
fn a_text_reads_as_its_letters_read_alone() {
    let odd: Vec<char> = text(ODD).chars().collect();
    let mut drawn = Drawn(13);
    for shaper in SHAPERS {
        for lacked in 0..4 {
            // Each font lacks some, a quarter of them for each part.
            let glyphs = ODD.split_whitespace().filter(|_| drawn.below(8) >= lacked);
            let glyphs: Vec<&str> = glyphs.collect();
            let forms = "61 FE00 62\n62 FE00\n301 E0100 300\n915 FE00 928";
            let named = [&glyphs.join(" "), " 61 62 300 301 915 928"].concat();
            let unique: BTreeSet<char> = text(&named).chars().collect();
            let unique: String = unique
                .iter()
                .map(|c| format!("{:X} ", u32::from(*c)))
                .collect();
            let mut reading = Reading::of(shaper, 1000, &unique, forms, "");
            reading.recipe.mark = lacked % 2 == 0;
            for _ in 0..300 {
                let text = drawn.text(&odd, 12);
                let whole = reading.row(&text);
                let mut letters: Vec<Record> = Vec::new();
                let mut start = 0;
                for (at, character) in text.char_indices().skip(1).chain([(text.len(), 'x')]) {
                    if props::get(character).general_category.is_mark() {
                        continue;
                    }
                    // Its cluster is the only thing that a letter doesn't know.
                    let cluster = whole.get(letters.len()).map_or(0, |first| first.cluster);
                    letters.extend(reading.row(&text[start..at]).into_iter().map(|record| {
                        assert_eq!(record.cluster, 0);
                        Record { cluster, ..record }
                    }));
                    start = at;
                }
                assert_eq!(whole, letters, "of {text:?} by {shaper:?}");
            }
        }
    }
}

/// Gives a reading the part of its shaper, if that rewrites letters.
fn rewrites(reading: &mut Reading) {
    match reading.recipe.shaper {
        Shaper::Hangul => reading.recipe.part = &script::hangul::HANGUL,
        Shaper::Thai => reading.recipe.part = &script::thai::THAI,
        _ => (),
    }
}

#[test]
fn a_text_turned_round_reads_as_its_graphemes_read_alone() {
    let odd: Vec<char> = text(ODD).chars().collect();
    let mut drawn = Drawn(19);
    for shaper in SHAPERS {
        let mut reading = Reading::new(shaper, "61 301 915 93C 25CC AC00 1100 1161 302E").turned();
        rewrites(&mut reading);
        for _ in 0..1000 {
            let text = drawn.text(&odd, 12);
            let whole = reading.row(&text);
            let starts: BTreeSet<u32> = whole.iter().map(|record| record.cluster).collect();
            let (mut graphemes, mut end) = (Vec::new(), text.len());
            for &cluster in starts.iter().rev() {
                let alone = reading.row(&text[cluster as usize..end]).into_iter();
                graphemes.extend(alone.map(|record| {
                    assert_eq!(record.cluster, 0);
                    Record { cluster, ..record }
                }));
                end = cluster as usize;
            }
            assert_eq!(whole, graphemes, "of {text:?} by {shaper:?}");
        }
    }
}

#[test]
fn any_text_gives_a_sound_row() {
    let odd: Vec<char> = text(ODD).chars().collect();
    let mut drawn = Drawn(17);
    for shaper in SHAPERS {
        let mut readings = [
            Reading::new(shaper, "61 301 915 93C 25CC AC00 1100 1161 302E"),
            Reading::new(shaper, ""),
        ];
        readings.iter_mut().for_each(rewrites);
        for turned in [false, true] {
            for round in 0..1000 {
                let any = |drawn: &mut Drawn| char::from_u32(drawn.below(0x11_0000) as u32);
                let mut text = drawn.text(&odd, 30);
                text.extend(any(&mut drawn));
                let reading = &mut readings[round % 2];
                reading.around[0] = ["", "x"][round / 2 % 2];
                let row = reading.row(&text);
                let falls = reading.direction != reading.recipe.shaped;
                assert_eq!(falls, turned);
                let in_order = |a: &Record, b: &Record| match turned {
                    true => a.cluster >= b.cluster,
                    false => a.cluster <= b.cluster,
                };
                assert!(row.is_sorted_by(in_order), "of {text:?} by {shaper:?}");
                assert!(!row.is_empty() && row.len() <= 6 * text.chars().count());
                assert!(
                    row.iter()
                        .all(|record| text.is_char_boundary(record.cluster as usize))
                );
                for record in row.iter().filter(|record| record.is(history::AS_READ)) {
                    // As its character reads alone, unless that splits.
                    let alone = reading.row(&String::from(record.character));
                    let alone = alone
                        .iter()
                        .find(|alone| alone.character == record.character);
                    let Some(alone) = alone else { continue };
                    let (cluster, switches) = (record.cluster, record.switches);
                    let alone = Record {
                        cluster,
                        switches,
                        ..*alone
                    };
                    assert_eq!(*record, alone, "of {text:?} by {shaper:?}");
                }
            }
            readings = readings.map(Reading::turned);
        }
    }
    for shaper in SHAPERS {
        assert!(Reading::new(shaper, "61").row("").is_empty());
    }
}
