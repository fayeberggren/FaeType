//! Thai and Lao (`run.md`, Thai and Lao): SARA AM is written as its two parts,
//! and the first of them goes under the marks above the letter.

use crate::shape::recipe::plain;
use crate::shape::{Job, Part, Record, Rewrite, Shaper};

pub(in crate::shape) static THAI: Part = Part {
    goes_on: |character| parts(character).is_some(),
    rewrite: Some(Rewrite {
        takes: |character| parts(character).is_some(),
        letter: part_sara_am,
    }),
    ..plain(Shaper::Thai)
};

/// The NIKHAHIT and the SARA AA that a SARA AM consists of.
fn parts(character: char) -> Option<[char; 2]> {
    match character {
        '\u{E33}' => Some(['\u{E4D}', '\u{E32}']),
        '\u{EB3}' => Some(['\u{ECD}', '\u{EB2}']),
        _ => None,
    }
}

/// Whether it is a mark above the letter.
fn is_above(character: char) -> bool {
    matches!(character, '\u{E31}' | '\u{E34}'..='\u{E37}' | '\u{E47}'..='\u{E4E}')
        || matches!(character, '\u{EB1}' | '\u{EB4}'..='\u{EB7}' | '\u{EBB}' | '\u{EC8}'..='\u{ECE}')
}

/// Parts each SARA AM of a letter, which becomes one cluster if it has any.
/// O(characters).
fn part_sara_am(_: &mut Job, letter: &mut Vec<Record>) {
    if !letter
        .iter()
        .any(|record| parts(record.character).is_some())
    {
        return;
    }
    let lowest = letter[0].cluster;
    // The new letter stands behind the old one until that leaves.
    let (count, mut above) = (letter.len(), 0);
    for at in 0..count {
        let mut record = letter[at];
        record.cluster = record.cluster.min(lowest);
        if let Some([nikhahit, sara_aa]) = parts(record.character) {
            record.character = nikhahit;
            letter.insert(letter.len() - above, record);
            record.character = sara_aa;
        }
        above = if is_above(record.character) {
            above + 1
        } else {
            0
        };
        letter.push(record);
    }
    letter.drain(..count);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::read::tests::Reading;

    const GLYPHS: &str = "E01 E32 E33 E38 E48 E4D E81 EB2 EB3 EC8 ECD 61 200D";

    fn font(glyphs: &str) -> Reading {
        let mut reading = Reading::new(Shaper::Thai, glyphs);
        reading.recipe.part = &THAI;
        reading
    }

    #[test]
    fn sara_am_becomes_two_and_its_nikhahit_goes_under_the_marks_above() {
        font(GLYPHS).check(
            "E01 E33: E01=0 E4D=0 E32=0
             E01 E48 E33: E01=0 E4D=0 E48=0 E32=0
             E01 E38 E48 E33: E01=0 E38=0 E4D=0 E48=0 E32=0
             E81 EC8 EB3: E81=0 ECD=0 EC8=0 EB2=0
             E01 EC8 E33: E01=0 E4D=0 EC8=0 E32=0
             E33: E4D=0 E32=0
             61 E01 E33: 61=0 E01=1 E4D=1 E32=1
             E01 E33 E48 E33: E01=0 E4D=0 E32=0 E4D=0 E48=0 E32=0
             E01 E33 200D 200D 61: E01=0 E4D=0 E32=0 200D=0 200D=0 61=4",
        );
        // Even where the font has the whole one and lacks its parts.
        font("E01 E33").check("E01 E33: E01=0 0=0 0=0");
        // In a run of another script it stays as it is.
        Reading::new(Shaper::Default, GLYPHS).check("E01 E33: E01=0 E33=1");
    }

    #[test]
    fn a_sara_am_stays_with_its_letter_in_a_run_shaped_against_its_script() {
        font(GLYPHS).turned().check(
            "E01 E33 61: 61=2 E01=0 E4D=0 E32=0
             E01 E48 E33 61: 61=3 E01=0 E4D=0 E48=0 E32=0
             61 E01 E33: E01=1 E4D=1 E32=1 61=0
             E33 E01: E01=1 E4D=0 E32=0",
        );
    }

    #[test]
    fn so_does_that_of_lao() {
        font(GLYPHS).turned().check(
            "E81 EB3 61: 61=2 E81=0 ECD=0 EB2=0
             E81 EC8 EB3 61: 61=3 E81=0 ECD=0 EC8=0 EB2=0",
        );
    }
}
