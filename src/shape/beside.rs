//! Places for marks beside their bases by the bounds of the outlines, for a
//! font without `GPOS` (`run.md`, Fallback positions of marks).

use std::ops::Range;

use super::position::advance;
use super::row::Row;
use super::{Direction, Home, Job, Place, Record, Work, native_direction};
use crate::face::{Extents, FaceInstance, Scratch};
use crate::tables::layout::glyph_class;
use crate::unicode::props::{self, GeneralCategory, IndicPositionalCategory, Script};

/// Places the marks of the run, whose page is turned back. O(glyphs), and an
/// outline to load for each mark and for each base of one, by [`ink`].
pub(super) fn beside(job: &mut Job) {
    let count = job.row.len();
    // Before the first base a hidden glyph is one too.
    let first = (0..count).find(|&place| !is_mark(&job.row[place], place));
    let mut base = first.unwrap_or(count);
    while let Some(mark) = (base + 1..count).find(|&place| !is_base(&job.row, place)) {
        base = (mark + 1..count)
            .find(|&place| is_base(&job.row, place))
            .unwrap_or(count);
        place_group(job, mark - 1..base);
    }
}

fn is_base(row: &Row, place: Place) -> bool {
    row[place].hidden == 0 && !is_mark(&row[place], place)
}

/// Whether the glyph at `place` is no base, hidden or not. Of the characters of
/// category Mn, one that began a ligature is a base (L9), and so may a variation
/// selector be that has a character before it.
fn is_mark(record: &Record, place: Place) -> bool {
    if record.character < FIRST_MARK {
        return false;
    }
    match (category(record), record.character) {
        (GeneralCategory::Mn, '\u{FE00}'..='\u{FE0F}' | '\u{E0100}'..='\u{E01EF}') => place == 0,
        (GeneralCategory::Mn, _) => !record.home.is_ligature(),
        (category, _) => matches!(category, GeneralCategory::Mc | GeneralCategory::Me),
    }
}

/// The first character of a category of marks.
const FIRST_MARK: char = '\u{300}';

fn category(record: &Record) -> GeneralCategory {
    props::get(record.character).general_category
}

/// Places the marks of `group`, whose first glyph is their base. O(group).
fn place_group(job: &mut Job, group: Range<Place>) {
    job.row.flag(group.clone());
    let base = group.start;
    // Only what is of the class of ligatures is cut.
    let letters = match u16::from(job.row[base].class) {
        glyph_class::LIGATURE => job.row[base].home,
        _ => Home::default(),
    };
    let whole = bounds(job, base);
    let gap = i64::from(job.instance.face().units_per_em() / 16);
    let shaped = job.recipe.shaped;
    // From which side a ligature has its letters.
    let side = match job.run.direction {
        asked if asked.is_vertical() => native_direction(job.run.script),
        asked => Some(asked),
    };
    // How far the pen is from the base's origin where the next glyph begins.
    let its = &job.placed[base];
    let mut pen = [-i64::from(its.x_offset), -i64::from(its.y_offset)];
    if shaped != Direction::RightToLeft {
        pen[0] += i64::from(its.x_advance);
        pen[1] += i64::from(its.y_advance);
    }
    // What the last mark was put on, and what it left for one like it.
    let mut last = None;
    for place in base + 1..group.end {
        let record = &job.row[place];
        let placed = &mut job.placed[place];
        match (whole, spot(record.character)) {
            (Some(whole), Some(spot)) => {
                let slice = slice(letters, record.home, side);
                let mut bounds = match last {
                    Some((like, bounds)) if like == (spot, slice) => bounds,
                    _ => whole.slice(slice),
                };
                let ink = ink(job.instance, record.glyph, job.work, job.scratch);
                let [x, y] = ink.map_or([0; 2], |ink| bounds.put(spot, ink, gap, shaped));
                last = Some(((spot, slice), bounds));
                (placed.x_advance, placed.y_advance) = (0, 0);
                placed.x_offset = narrow(x - pen[0]);
                placed.y_offset = narrow(y - pen[1]);
            }
            (None, _) if category(record) == GeneralCategory::Mn => {
                if shaped != Direction::RightToLeft {
                    placed.x_offset = placed.x_offset.saturating_sub(placed.x_advance);
                    placed.y_offset = placed.y_offset.saturating_sub(placed.y_advance);
                }
                (placed.x_advance, placed.y_advance) = (0, 0);
            }
            _ => {}
        }
        match shaped {
            Direction::RightToLeft => pen[0] -= i64::from(placed.x_advance),
            _ => {
                pen[0] += i64::from(placed.x_advance);
                pen[1] += i64::from(placed.y_advance);
            }
        }
    }
}

/// The ink of `glyph`, whose outline counts towards the `work` of the run. Once
/// that is spent there is none, as without an outline.
fn ink(instance: &FaceInstance, glyph: u16, work: &Work, scratch: &mut Scratch) -> Option<Extents> {
    if work.spent() {
        return None;
    }
    let ink = instance.extents(glyph, scratch);
    work.load(scratch.work());
    ink
}

fn narrow(units: i64) -> i32 {
    units.clamp(i32::MIN.into(), i32::MAX.into()) as i32
}

/// The number, from the left, of the slice that a mark goes to, and how many
/// there are: one for each letter of a ligature, and one of any other base.
fn slice(base: Home, mark: Home, side: Option<Direction>) -> [i64; 2] {
    let count = base.letters.max(1);
    let letter = match mark.is_home() && mark.ligature == base.ligature {
        true => mark.letter.clamp(1, count),
        false => count,
    };
    let number = match side {
        Some(Direction::RightToLeft) => count - letter,
        _ => letter - 1,
    };
    [number, count].map(i64::from)
}

/// A line of the table in `run.md`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Spot {
    height: Height,
    across: Across,
    /// Whether the mark touches the box, without a gap.
    touches: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Height {
    Below,
    /// Where the outline has it.
    Own,
    Above,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Across {
    Left,
    Centre,
    Right,
    /// Over the edge to the next base, but in a vertical run in the centre.
    Double,
}

/// Where a mark goes, or `None` if it stays where it is.
fn spot(mark: char) -> Option<Spot> {
    use {Across::*, Height::*};
    let mark = props::get(mark);
    // Most Thai and Lao marks have no class that tells their side.
    let side = match mark.indic_positional_category {
        IndicPositionalCategory::Bottom => Below,
        _ => Above,
    };
    let (height, across, touches) = match (mark.script, mark.canonical_combining_class) {
        (Script::Thai, _) => (side, Right, false),
        (Script::Lao, _) => (side, Centre, false),
        (_, 0) => return None,
        (_, 10..=18 | 20 | 22 | 29 | 32 | 129 | 132 | 220) => (Below, Centre, false),
        (_, 222) => (Below, Right, false),
        (_, 218) => (Below, Left, false),
        (_, 202) => (Below, Centre, true),
        (_, 200) => (Below, Left, true),
        (_, 233) => (Below, Double, false),
        (_, 26..=28 | 30 | 31 | 33..=36 | 130 | 230) => (Above, Centre, false),
        (_, 24 | 232) => (Above, Right, false),
        (_, 19 | 25 | 228) => (Above, Left, false),
        (_, 23 | 214) => (Above, Centre, true),
        (_, 216) => (Above, Right, true),
        (_, 234) => (Above, Double, false),
        _ => (Own, Centre, false),
    };
    Some(Spot {
        height,
        across,
        touches,
    })
}

/// The box that marks are put on, from its base's origin, y upwards.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Bounds {
    left: i64,
    right: i64,
    bottom: i64,
    top: i64,
}

/// The box of the base at `place`: as wide as its advance in the font and as high
/// as its ink. `None` without an outline.
fn bounds(job: &mut Job, place: Place) -> Option<Bounds> {
    let glyph = job.row[place].glyph;
    let ink = ink(job.instance, glyph, job.work, job.scratch)?;
    let width = advance(&job.instance.advances(false), glyph, job.work, job.scratch);
    let top = i64::from(ink.y_bearing);
    Some(Bounds {
        left: 0,
        right: i64::from(width),
        bottom: top + i64::from(ink.height),
        top,
    })
}

impl Bounds {
    fn slice(self, [number, count]: [i64; 2]) -> Bounds {
        let width = self.right - self.left;
        let left = self.left + width * number / count;
        Bounds {
            left,
            right: left + width / count,
            ..self
        }
    }

    /// Where the origin of a mark with this `ink` goes. Its edge becomes that
    /// of the box, for the next mark.
    fn put(&mut self, spot: Spot, ink: Extents, gap: i64, shaped: Direction) -> [i64; 2] {
        let width = i64::from(ink.width);
        let left = match (spot.across, shaped) {
            (Across::Left, _) => self.left,
            (Across::Right, _) => self.right - width,
            (Across::Double, Direction::LeftToRight) => self.right - width / 2,
            (Across::Double, Direction::RightToLeft) => self.left - width / 2,
            _ => self.left + (self.right - self.left - width) / 2,
        };
        let top = i64::from(ink.y_bearing);
        let bottom = top + i64::from(ink.height);
        let gap = if spot.touches { 0 } else { gap };
        let up = match spot.height {
            Height::Below => {
                let up = (self.bottom - gap - top).min(0);
                self.bottom = bottom + up;
                up
            }
            Height::Own => 0,
            Height::Above => {
                let whole = self.top + gap - bottom;
                let up = if whole > 0 { whole } else { whole - whole / 2 };
                self.top = top + up;
                up
            }
        };
        [left - i64::from(ink.x_bearing), up]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::face::tests::wght_fvar;
    use crate::shape::boxes::{classes, font, glyph, shaped, shaped_with, shaped_within, tables};
    use crate::tables::Tag;

    /// Each text and what comes of it, as `hb-shape` prints it for this font.
    fn check(font: &FaceInstance, cases: &[(&str, &str)]) {
        for (text, glyphs) in cases {
            assert_eq!(
                shaped(font, text, &[]),
                *glyphs,
                "{}",
                text.escape_unicode()
            );
        }
    }

    #[test]
    fn marks_stack_away_from_the_base_on_their_side_of_it() {
        let cases = [
            ("a\u{301}", "a=0+510|acute=0@-690,562+0"),
            (
                "a\u{301}\u{300}",
                "a=0+510|acute=0@-690,562+0|grave=0@-695,1124+0",
            ),
            (
                "a\u{323}\u{323}",
                "a=0+510|below=0@-700,-562+0|below=0@-700,-1124+0",
            ),
            (
                "a\u{323}\u{301}\u{300}",
                "a=0+510|below=0@-700,-562+0|acute=0@-690,562+0|grave=0@-695,1124+0",
            ),
            // To the right, beside its advance, whichever way the run goes.
            ("a\u{1D165}", "a=0+510|stem=0@-910,500+0"),
            (
                "\u{10900}\u{1D165}\u{301}",
                "acute=0@45,562+0|stem=0@50,500+0|alf=0+960",
            ),
            // The circle has no class. It stays, and the pen passes it.
            (
                "a\u{301}\u{20DD}\u{300}",
                "a=0+510|acute=0@-690,562+0|circle=0+900|grave=0@-1595,1124+0",
            ),
        ];
        check(&font(tables(&[])), &cases);
    }

    #[test]
    fn thai_and_lao_marks_go_by_script_and_side_whatever_their_class() {
        let is_mark = |&c: &char| props::get(c).general_category == GeneralCategory::Mn;
        let mut below = String::new();
        for mark in ('\u{E00}'..='\u{EFF}').filter(is_mark) {
            let spot = spot(mark).unwrap();
            let across = match mark {
                ..'\u{E80}' => Across::Right,
                _ => Across::Centre,
            };
            assert_eq!((spot.across, spot.touches), (across, false));
            match spot.height {
                Height::Below => below.push(mark),
                height => assert_eq!(height, Height::Above),
            }
        }
        assert_eq!(below, "\u{E38}\u{E39}\u{E3A}\u{EB8}\u{EB9}\u{EBA}\u{EBC}");
    }

    #[test]
    fn a_mark_that_is_clear_of_the_box_moves_half_as_far_or_not() {
        let boxes = [
            ('a', 500, [0, 0, 500, 301]),
            ('\u{301}', 0, [0, 700, 100, 800]),
            ('\u{323}', 0, [0, -900, 100, -701]),
            ('b', 500, [0, 0, 500, 500]),
            ('\u{360}', 0, [-7, 600, 404, 700]),
            ('\u{10900}', 500, [0, 0, 500, 500]),
        ];
        let cases = [
            (
                "a\u{301}\u{301}\u{301}",
                "a=0+500|acute=0@-300,-169+0|acute=0@-300,-4+0|acute=0@-300,158+0",
            ),
            (
                "a\u{323}\u{323}",
                "a=0+500|below=0@-300,0+0|below=0@-300,-261+0",
            ),
            (
                "b\u{360}\u{360}",
                "b=0+500|double=0@-198,-19+0|double=0@-198,143+0",
            ),
            ("\u{10900}\u{360}", "double=0@-198,-19+0|alf=0+500"),
        ];
        check(&font(tables(&boxes)), &cases);
    }

    #[test]
    fn a_double_mark_stays_over_its_base_in_a_vertical_run() {
        let ink = Extents {
            x_bearing: 0,
            y_bearing: 700,
            width: 400,
            height: -100,
        };
        let left = |shaped| {
            let mut bounds = Bounds {
                left: 0,
                right: 500,
                bottom: 0,
                top: 500,
            };
            bounds.put(spot('\u{360}').unwrap(), ink, 0, shaped)[0]
        };
        let [right, down] = [Direction::RightToLeft, Direction::TopToBottom].map(left);
        assert_eq!((left(Direction::LeftToRight), right, down), (300, -200, 50));
    }

    #[test]
    fn the_first_glyph_is_a_base_only_if_it_is_no_mark() {
        let cases = [
            ("\u{301}a", "acute=0@-870,0+0|a=1+510"),
            // A hidden one has the width and height of its own glyph.
            ("\u{200D}\u{301}a", "space=0+0|acute=0@30,562+0|a=2+510"),
            ("\u{34F}\u{301}", "space=0+0|acute=0@-870,0+0"),
            ("\u{20DD}\u{301}", "circle=0+900|acute=0@-870,0+0"),
        ];
        check(&font(tables(&[])), &cases);
    }

    #[test]
    fn a_group_is_flagged() {
        let cases = [(
            "a\u{200C}\u{301}b",
            "a=0+510|space=1+0#1|acute=1@-690,562+0#1|b=3+520",
        )];
        check(&font(tables(&[])), &cases);
    }

    #[test]
    fn without_an_outline_for_the_base_the_marks_only_lose_their_advance() {
        let mut tables = tables(&[]);
        tables.retain(|(tag, _)| *tag != b"loca");
        let cases = [
            ("a\u{301}b", "a=0+510|acute=0@-870,0+0|b=2+520"),
            ("\u{10900}\u{301}", "acute=0+0|alf=0+960"),
        ];
        check(&font(tables.clone()), &cases);
        // Those too that `GDEF` has as no marks.
        tables.push(classes(&[('m', 3)]));
        check(&font(tables), &cases);
    }

    #[test]
    fn a_mark_goes_to_its_letter_of_a_ligature() {
        let boxes = [
            ('a', 599, [0, 0, 599, 500]),
            ('\u{10900}', 599, [0, 0, 599, 500]),
            ('\u{301}', 0, [0, 0, 870, 500]),
        ];
        let mut tables = tables(&boxes);
        tables.push(classes(&[('a', 2), ('\u{10900}', 2), ('b', 1)]));
        let font = font(tables);
        let shape = |base: char, letters: &[u8]| {
            let text = format!("{base}{}", "\u{301}".repeat(letters.len()));
            let work = Work::of_run(text.len());
            shaped_within(&font, &text, &[], &work, |row| {
                let home = |letter, letters| Home {
                    ligature: 1,
                    letter,
                    letters,
                };
                row.set_home(0, home(0, 3));
                for (at, &letter) in letters.iter().enumerate() {
                    row.set_home(1 + at, home(letter, 0));
                }
            })
        };
        assert_eq!(
            shape('a', &[1, 2, 3]),
            "a=0+599|acute=0@-934,562+0|acute=0@-735,562+0|acute=0@-535,562+0"
        );
        assert_eq!(
            shape('\u{10900}', &[1, 2, 3]),
            "acute=0@-335,562+0|acute=0@-136,562+0|acute=0@64,562+0|alf=0+599"
        );
        // They stack over one letter. A letter past the last is the last one.
        assert_eq!(
            shape('a', &[2, 2, 9]),
            "a=0+599|acute=0@-735,562+0|acute=0@-735,1124+0|acute=0@-535,562+0"
        );
        // What `GDEF` calls no ligature stays whole.
        assert_eq!(
            shape('b', &[1, 2]),
            "b=0+520|acute=0@-695,562+0|acute=0@-695,1124+0"
        );
    }

    #[test]
    fn a_nonspacing_mark_is_a_base_as_a_ligature_or_as_a_later_selector() {
        let is_mark = |character: char, letters: u8, place: Place| {
            let home = Home {
                ligature: 1,
                letter: 0,
                letters,
            };
            let record = Record {
                character,
                home,
                ..Record::default()
            };
            is_mark(&record, place)
        };
        assert!(is_mark('\u{301}', 0, 1) && !is_mark('\u{301}', 2, 1));
        assert!(is_mark('\u{903}', 2, 1) && is_mark('\u{20DD}', 2, 1));
        assert!(is_mark('\u{FE00}', 0, 0) && !is_mark('\u{FE00}', 0, 1));
        assert!(!is_mark('a', 0, 1));
    }

    #[test]
    fn no_character_before_the_first_mark_is_one() {
        let is_mark = |character| {
            let category = props::get(character).general_category;
            matches!(
                category,
                GeneralCategory::Mn | GeneralCategory::Mc | GeneralCategory::Me
            )
        };
        assert_eq!(
            ('\0'..='\u{10FFFF}').find(|&c| is_mark(c)),
            Some(FIRST_MARK)
        );
    }

    #[test]
    fn a_tower_of_marks_ends_at_the_lowest_offset() {
        let boxes = [
            ('a', 65_535, [0, -16_384, 1, -16_383]),
            ('\u{323}', 65_535, [-16_383, -16_383, 16_383, 16_383]),
        ];
        let text = format!("a{}", "\u{323}".repeat(70_000));
        let glyphs = shaped(&font(tables(&boxes)), &text, &[]);
        assert!(glyphs.ends_with(",-2147483648+0"));
    }
    #[test]
    fn outlines_count_towards_the_work_of_the_run() {
        let mut tables = tables(&[]);
        tables.push((b"fvar", wght_fvar()));
        let font = font(tables);
        let bold = FaceInstance::new(font.face().clone(), &[(Tag::new(b"wght"), 900.0)]);
        let text = "a\u{301}\u{300}";
        let shape = |font, left| shaped_with(font, text, left);
        let placed = "a=0+510|acute=0@-690,562+0|grave=0@-695,1124+0";
        let mut scratch = Scratch::default();
        let [a, acute, grave] = ['a', '\u{301}', '\u{300}'].map(|character| {
            bold.extents(glyph(character), &mut scratch).unwrap();
            5 * scratch.work()
        });
        assert!(a.min(acute).min(grave) > 0);
        // Headers give the default instance its extents.
        let (rest, glyphs) = shape(&font, 1_000_000);
        assert_eq!(glyphs, placed);
        assert_eq!(
            shape(&bold, 1_000_000),
            (rest - a - acute - grave, placed.into())
        );
        // One that the work before it leaves nothing for is not loaded.
        let used = 1_000_000 - rest;
        assert_eq!(
            shape(&bold, used + a + acute),
            (0, "a=0+510|acute=0@-690,562+0|grave=0@-510,0+0".into())
        );
    }
}
