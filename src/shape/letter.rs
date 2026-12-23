//! From the characters of a letter to its records (`run.md`, Characters to
//! glyphs): the font's own forms with variation selectors, splitting, the order
//! of marks, joining again, spaces that the font lacks, and what is hidden. A
//! letter is a character with the marks behind it, and more where its script
//! says so. Its records depend on nothing but its own.

use super::{Job, Recipe, Record, Shaper, hidden, history};
use crate::face::{Advances, Face, Scratch};
use crate::tables::cmap::Variant;
use crate::tables::layout::{Gdef, glyph_class};
use crate::unicode::normalize::{compose, decompose_once};
use crate::unicode::props::{self, GeneralCategory};

const CGJ: char = '\u{34F}';

/// Makes letters with one font for one script.
pub(super) struct Maker<'a> {
    face: &'a Face,
    advances: Advances<'a>,
    gdef: Gdef<'a>,
    kind: fn(char) -> [u8; 2],
    rules: Rules,
}

/// What the shapers have each in their own way (`run.md`, Characters to glyphs).
struct Rules {
    /// Whether a character that the font has stays whole: one without marks,
    /// and one of a letter with marks.
    whole: [bool; 2],
    /// One step of a character's splitting: the first part and the last.
    split: fn(char) -> Option<(char, Option<char>)>,
    /// The character that a glyph of class 0 and a mark behind it become.
    join: fn(char, char) -> Option<char>,
    /// Puts a sorted row of marks in the order of the script.
    order: fn(&mut [Record]),
}

const GENERAL: Rules = Rules {
    whole: [true, false],
    split: decompose_once,
    join: compose,
    order: |_| (),
};

const SYLLABIC: Rules = Rules {
    whole: [false, false],
    join: |first, mark| compose(first, mark).filter(|_| !is_mark(first)),
    ..GENERAL
};

impl Rules {
    fn of(recipe: &Recipe) -> Rules {
        match recipe.part.shaper {
            Shaper::Default | Shaper::Thai => GENERAL,
            Shaper::Arabic => Rules {
                order: order_arabic,
                ..GENERAL
            },
            Shaper::Hebrew => Rules {
                join: if recipe.mark { compose } else { join_hebrew },
                order: order_hebrew,
                ..GENERAL
            },
            Shaper::Hangul => Rules {
                whole: [true, true],
                join: |_, _| None,
                ..GENERAL
            },
            Shaper::Indic => Rules {
                split: |character| match character {
                    '\u{931}' | '\u{9DC}' | '\u{9DD}' | '\u{B94}' => None,
                    _ => decompose_once(character),
                },
                join: |first, mark| match (first, mark) {
                    ('\u{9AF}', '\u{9BC}') => Some('\u{9DF}'),
                    _ => (SYLLABIC.join)(first, mark),
                },
                ..SYLLABIC
            },
            Shaper::Khmer => Rules {
                split: |character| match character {
                    '\u{17BE}' | '\u{17BF}' | '\u{17C0}' | '\u{17C4}' | '\u{17C5}' => {
                        Some(('\u{17C1}', Some(character)))
                    }
                    _ => decompose_once(character),
                },
                ..SYLLABIC
            },
            Shaper::Myanmar => Rules {
                join: compose,
                ..SYLLABIC
            },
            Shaper::Universal => SYLLABIC,
        }
    }
}

/// `Modifier_Combining_Mark` of Unicode's `PropList.txt`.
const MODIFIERS: &str = "\u{654}\u{655}\u{658}\u{6DC}\u{6E3}\u{6E7}\u{6E8}\u{8CA}\u{8CB}\
    \u{8CD}\u{8CE}\u{8CF}\u{8D3}\u{8F3}\u{10EF4}\u{10EF6}\u{10EF9}";

/// Ranks the modifier marks of UAX #53 that lead those of class 220 before all
/// others, and behind them those that lead those of class 230.
/// O(marks × log marks).
fn order_arabic(marks: &mut [Record]) {
    for (class, front) in [(220, BELOW), (230, ABOVE)] {
        marks
            .iter_mut()
            .filter(|mark| mark.rank == RANKS[class])
            .take_while(|mark| MODIFIERS.contains(mark.character))
            .for_each(|mark| mark.rank = front);
    }
    marks.sort_by_key(|mark| mark.rank);
}

/// Swaps the last two of the first patah or qamats, sheva or hiriq, and meteg
/// or mark of class 220 that stand side by side. O(marks).
fn order_hebrew(marks: &mut [Record]) {
    let [patah, qamats, sheva, hiriq, meteg, below] =
        [17, 18, 10, 14, 22, 220].map(|class: usize| RANKS[class]);
    let found = marks.windows(3).position(|three| {
        (three[0].rank == patah || three[0].rank == qamats)
            && (three[1].rank == sheva || three[1].rank == hiriq)
            && (three[2].rank == meteg || three[2].rank == below)
    });
    if let Some(at) = found {
        marks.swap(at + 1, at + 2);
    }
}

/// [`compose`], and the forms from FB1D to FB4E that Unicode leaves out
/// (`run.md`, Hebrew). O(1).
fn join_hebrew(first: char, mark: char) -> Option<char> {
    compose(first, mark).or_else(|| match (first, mark) {
        ('\u{FB2A}', '\u{5BC}') => Some('\u{FB2C}'),
        ('\u{FB2B}', '\u{5BC}') => Some('\u{FB2D}'),
        _ => ('\u{FB1D}'..='\u{FB4E}')
            .find(|&form| decompose_once(form) == Some((first, Some(mark)))),
    })
}

/// The numbers that marks sort by, for their class in Unicode (`run.md`, Order
/// of marks). 0 is no class.
const RANKS: [u8; 256] = {
    let mut ranks = [0; 256];
    let mut at = 0;
    while at < ORDER.len() {
        ranks[ORDER[at] as usize] = ABOVE + 1 + at as u8;
        at += 1;
    }
    ranks
};

/// The ranks of the Arabic marks that [`order_arabic`] puts first.
const BELOW: u8 = 1;
const ABOVE: u8 = 2;

/// Classes that Unicode has not, for marks that it sorts elsewhere.
const FIRST_OF_TIBETAN: u8 = 128;
const LAST: u8 = 255;

#[rustfmt::skip]
const ORDER: &[u8] = &[
    1, 6, 84, 91, 103, 7, 8, 9,
    // Hebrew, then Arabic and Syriac.
    24, 25, 21, 23, 19, 11, 12, 13, 15, 16, 17, 18, 10, 14, 20, 22, 26,
    33, 27, 28, 29, 30, 31, 32, 34, 35, 36,
    107, 118, 122, FIRST_OF_TIBETAN, 129, 132, 130,
    202, 214, 216, 218, 220, 222, 224, 226, 228, 230, 232, 233, 234, 240, LAST,
];

pub(super) fn rank(character: char) -> u8 {
    let class = match character {
        '\u{F39}' => FIRST_OF_TIBETAN,
        '\u{FC6}' | '\u{1A60}' => LAST,
        _ => props::get(character).canonical_combining_class,
    };
    RANKS[usize::from(class)]
}

impl<'a> Maker<'a> {
    pub fn new(job: &Job<'a>) -> Maker<'a> {
        Maker {
            face: job.instance.face(),
            advances: job.instance.advances(),
            gdef: job.gdef,
            kind: job.recipe.part.kind,
            rules: Rules::of(job.recipe),
        }
    }

    /// Makes a letter of `record` and nothing else, unless its character
    /// doesn't stay as it is. O(log of the font's ranges).
    #[inline(always)]
    pub fn alone(&self, record: &mut Record, scratch: &mut Scratch) -> bool {
        let whole = self.rules.whole[0] || (self.rules.split)(record.character).is_none();
        match self.face.cmap_glyph(record.character) {
            Some(glyph) if whole => record.glyph = glyph,
            _ => return false,
        }
        record.history |= history::AS_READ;
        self.finish(record, scratch);
        true
    }

    /// Gives a record with a character and a glyph the rest that these say.
    /// O(log classes).
    #[inline(always)]
    fn finish(&self, record: &mut Record, scratch: &mut Scratch) {
        let is_mark = !self.gdef.has_glyph_classes()
            && record.hidden == 0
            && props::get(record.character).general_category == GeneralCategory::Mn;
        let class = if is_mark {
            glyph_class::MARK
        } else {
            glyph_class::BASE
        };
        record.classify(&self.gdef, class as u8);
        if !record.is(history::SPACE) {
            record.advance = self.advance(record.glyph, scratch);
        }
        [record.kind, record.rank] = (self.kind)(record.character);
    }

    /// Makes `letter` from `characters`, records with all but what a glyph
    /// says. O(m + k log k) for m characters and k marks side by side, times the
    /// log of the font's ranges.
    pub fn make(&self, characters: &[Record], letter: &mut Vec<Record>, scratch: &mut Scratch) {
        letter.clear();
        if let [mut only] = *characters
            && self.alone(&mut only, scratch)
        {
            return letter.push(only);
        }
        // Whether a rule takes marks of two clusters together, as can happen
        // where the run is turned round. Then the letter becomes one.
        let mut joins = false;
        for group in characters.chunk_by(|_, next| is_mark(next.character)) {
            if group.iter().any(|record| is_selector(record.character)) {
                joins |= self.select(group, letter);
            } else {
                for record in group {
                    self.split(record, group.len() > 1, letter, scratch);
                }
            }
        }
        for record in &mut *letter {
            record.rank = rank(record.character);
        }
        for marks in letter.chunk_by_mut(|a, b| (a.rank == 0) == (b.rank == 0)) {
            if marks[0].rank != 0 {
                marks.sort_by_key(|mark| mark.rank);
                (self.rules.order)(marks);
                // Along a turned run clusters fall, unless they are mixed.
                joins |= !marks.is_sorted_by(|a, b| a.cluster >= b.cluster);
            }
        }
        for at in 1..letter.len().saturating_sub(1) {
            // Without it, the marks beside it would change places (S5).
            let (before, behind) = (letter[at - 1].rank, letter[at + 1].rank);
            if letter[at].character == CGJ && behind != 0 && behind < before {
                letter[at].hidden = hidden::FIXED;
                letter[at].history &= !history::AS_READ;
            }
        }
        joins |= self.join(letter);
        if joins {
            // The marks that begin the text have the lowest cluster, and the
            // characters that they stand behind the last of the others.
            let lowest = characters.iter().map(|record| record.cluster).min();
            let lowest = lowest.unwrap_or(0);
            let others = characters.iter().map(|record| record.cluster);
            if let Some(last) = others.rev().find(|&cluster| cluster != lowest) {
                let joined = letter.iter_mut().filter(|record| record.cluster == last);
                joined.for_each(|record| record.fall(lowest, 0));
            }
        }
        for record in letter {
            self.finish(record, scratch);
        }
    }

    /// The characters of a group with a variation selector: none splits, and
    /// nothing stands in for a missing one (`run.md`, Variation selectors).
    /// True if one glyph takes two clusters. O(characters × log of the font's
    /// ranges).
    fn select(&self, group: &[Record], letter: &mut Vec<Record>) -> bool {
        let (mut rest, mut joins) = (group, false);
        while let [record, behind @ ..] = rest {
            rest = behind;
            let own = self.face.cmap_glyph(record.character);
            let mut glyph = own;
            if let [selector, behind @ ..] = behind
                && is_selector(selector.character)
            {
                let form = match self.face.variant(record.character, selector.character) {
                    Variant::NotFound | Variant::Glyph(0) => None,
                    Variant::Default => own,
                    Variant::Glyph(form) => Some(form),
                };
                if form.is_some() {
                    (glyph, rest) = (form, behind);
                    joins |= selector.cluster != record.cluster;
                }
            }
            let mut record = read_as(record, record.character, glyph.unwrap_or(0));
            if glyph.is_none() || glyph != own {
                record.history &= !history::AS_READ;
            }
            letter.push(record);
        }
        joins
    }

    /// Splits a character as far as the font and the shaper have it
    /// (`run.md`, Splitting). O(parts × log of the font's ranges).
    fn split(
        &self,
        record: &Record,
        marked: bool,
        letter: &mut Vec<Record>,
        scratch: &mut Scratch,
    ) {
        let whole = self.rules.whole[usize::from(marked)];
        let found = |character| {
            let glyph = self.face.cmap_glyph(character)?;
            Some(read_as(record, character, glyph))
        };
        // The last parts from here on, the outermost first.
        let start = letter.len();
        let mut first = record.character;
        let mut usable = found(first).map(|own| (own, start));
        while !(whole && usable.is_some())
            && let Some((next, last)) = (self.rules.split)(first)
        {
            if let Some(last) = last {
                let Some(last) = found(last) else {
                    break;
                };
                letter.push(last);
            }
            first = next;
            if let Some(first) = found(first) {
                usable = Some((first, letter.len()));
            }
        }
        let (first, end) = usable.unwrap_or_else(|| (self.stand_in(record, scratch), start));
        letter.truncate(end);
        letter.push(first);
        letter[start..].reverse();
    }

    /// What stands in for a character that the font lacks (`run.md`, Spaces and
    /// the hyphen), or glyph 0. O(log of the font's ranges).
    fn stand_in(&self, record: &Record, scratch: &mut Scratch) -> Record {
        if record.character == '\u{2011}' {
            let hyphen = self.face.cmap_glyph('\u{2010}');
            return read_as(record, record.character, hyphen.unwrap_or(0));
        }
        let mut missing = read_as(record, record.character, 0);
        if let Some(space) = self.face.cmap_glyph(' ')
            && let Some(width) = self.width(record.character, space, scratch)
        {
            (missing.glyph, missing.advance) = (space, width);
            missing.history |= history::SPACE;
        }
        missing
    }

    /// The width of a space that the font lacks, but not its glyph `own` for
    /// the common one. O(log of the font's ranges).
    fn width(&self, space: char, own: u16, scratch: &mut Scratch) -> Option<i32> {
        let em = i32::from(self.face.units_per_em());
        let part = |parts: i32| (em + parts / 2) / parts;
        let first_of = |characters: &str| {
            let glyph = characters.chars().find_map(|one| self.face.cmap_glyph(one));
            glyph.unwrap_or(own)
        };
        Some(match space {
            '\u{A0}' => self.advance(own, scratch),
            '\u{2000}' | '\u{2002}' => part(2),
            '\u{2001}' | '\u{2003}' | '\u{3000}' => em,
            '\u{2004}' => part(3),
            '\u{2005}' => part(4),
            '\u{2006}' => part(6),
            '\u{2007}' => self.advance(first_of("0123456789"), scratch),
            '\u{2008}' => self.advance(first_of(".,"), scratch),
            '\u{2009}' => part(5),
            '\u{200A}' => part(16),
            '\u{202F}' => self.advance(own, scratch) / 2,
            '\u{205F}' => 4 * em / 18,
            _ => return None,
        })
    }

    fn advance(&self, glyph: u16, scratch: &mut Scratch) -> i32 {
        self.advances.get(glyph, scratch) as i32
    }

    /// Joins marks with the last glyph of class 0 before them (`run.md`,
    /// Joining again). True if that joins two clusters. O(records × log of the
    /// font's ranges).
    fn join(&self, letter: &mut Vec<Record>) -> bool {
        let (mut seat, mut kept, mut joins) = (None::<usize>, 0, false);
        for at in 0..letter.len() {
            let mark = letter[at];
            if let Some(seat) = seat
                && (seat + 1 == kept || letter[kept - 1].rank < mark.rank)
                && is_mark(mark.character)
                && let Some(character) = (self.rules.join)(letter[seat].character, mark.character)
                && let Some(glyph) = self.face.cmap_glyph(character)
            {
                joins |= letter[seat].cluster != mark.cluster;
                letter[seat] = read_as(&letter[seat], character, glyph);
                continue;
            }
            if mark.rank == 0 {
                seat = Some(kept);
            }
            letter[kept] = mark;
            kept += 1;
        }
        letter.truncate(kept);
        joins
    }
}

/// `record` with a character and the glyph that this has by itself.
fn read_as(record: &Record, character: char, glyph: u16) -> Record {
    Record {
        character,
        glyph,
        history: record.history | history::AS_READ,
        ..*record
    }
}

pub(super) fn is_mark(character: char) -> bool {
    props::get(character).general_category.is_mark()
}

/// A variation selector, but for the Mongolian ones.
pub(super) fn is_selector(character: char) -> bool {
    matches!(character, '\u{FE00}'..='\u{FE0F}' | '\u{E0100}'..='\u{E01EF}')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_modifiers_are_those_of_the_property_list() {
        let path = "ucd/PropList.txt";
        let root = env!("CARGO_MANIFEST_DIR");
        let Ok(file) = std::fs::read_to_string(format!("{root}/target/data/{path}")) else {
            return crate::test_data::not_run("the_modifiers", path);
        };
        let lines = file
            .lines()
            .filter(|line| line.contains("; Modifier_Combining_Mark"));
        let mut listed = Vec::new();
        for line in lines {
            let codes = line.split(';').next().unwrap_or("").trim();
            let (first, last) = codes.split_once("..").unwrap_or((codes, codes));
            let [first, last] = [first, last].map(|code| u32::from_str_radix(code, 16).unwrap());
            listed.extend((first..=last).filter_map(char::from_u32));
        }
        assert!(!listed.is_empty());
        for character in (0..=0x10_FFFF).filter_map(char::from_u32) {
            assert_eq!(
                MODIFIERS.contains(character),
                listed.contains(&character),
                "{character:?}"
            );
        }
    }
}
