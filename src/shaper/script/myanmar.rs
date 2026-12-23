//! Myanmar (`clusters-of-letters.md`, Myanmar).

use std::ops::Range;

use super::common::{FRONT, circles, inside, is_plain, order, stage, syllables};
use crate::shaper::recipe::{ask, plain};
use crate::shaper::row::Row;
use crate::shaper::syllable::kinds;
use crate::shaper::syllable::tables::myanmar::kind::{
    ANUSVARA, ASAT, BELOW, CIRCLE, CONSONANT, HALANT, LEFT, MEDIAL_RA, PLACEHOLDER, RA, SELECTOR,
    VOWEL,
};
use crate::shaper::syllable::tables::myanmar::{AUTOMATON, syllable};
use crate::shaper::{Ask, Job, Joiners, Part, Place, Reach, Shaper, Stage};

pub(in crate::shaper) static MYANMAR: Part = Part {
    stages: &[
        stage(&[]),
        Stage {
            asks: &[inside(
                &[b"locl", b"ccmp"],
                Reach::Whole,
                Joiners::SteppedOver,
            )],
            then: Some(arrange),
        },
        stage(&[form(&[b"rphf"])]),
        stage(&[form(&[b"pref"])]),
        stage(&[form(&[b"blwf"])]),
        stage(&[form(&[b"pstf"])]),
        stage(&[ask(LAST, Reach::Whole, Joiners::ZwjSeen)]),
    ],
    kind: |character| [kinds(character)[2], 0],
    automaton: Some(&AUTOMATON),
    ..plain(Shaper::Myanmar)
};

const LAST: &[&[u8; 4]] = &[b"pres", b"abvs", b"blws", b"psts"];

const fn form(tag: &'static [&'static [u8; 4]]) -> Ask {
    inside(tag, Reach::Whole, Joiners::ZwjSeen)
}

/// What can be the base.
const LETTERS: &[u8] = &[CONSONANT, RA, VOWEL, PLACEHOLDER, CIRCLE];

/// The ranks behind [`FRONT`], where the left matras go.
mod rank {
    pub const BEFORE_BASE: u8 = 1;
    pub const MEDIAL_RA: u8 = 2;
    pub const BASE: u8 = 3;
    pub const KINZI: u8 = 4;
    pub const BEHIND_BASE: u8 = 5;
    pub const ANUSVARA: u8 = 6;
    pub const BELOW: u8 = 7;
    pub const REST: u8 = 8;
}

/// Puts circles into the broken syllables and sorts each syllable.
/// O(glyphs × log glyphs of a syllable), but O(glyphs²) in a run against the
/// script's direction if each syllable spans two clusters.
fn arrange(job: &mut Job) {
    circles(job, syllable::BROKEN, CIRCLE, None);
    syllables(job, &[syllable::LETTER, syllable::BROKEN], |job, places| {
        set_ranks(&mut job.row, places.clone());
        order(&mut job.row, places, |record| record.kind == LEFT);
    });
}

/// Gives the glyphs of a syllable their ranks. O(places).
fn set_ranks(row: &mut Row, places: Range<Place>) {
    let first = |from: Place, stop: &dyn Fn(Place) -> bool| {
        (from..places.end)
            .find(|&place| stop(place))
            .unwrap_or(places.end)
    };
    let mut kinzi = places.clone().zip([RA, ASAT, HALANT]);
    let has_kinzi = places.len() > 2 && kinzi.all(|(place, kind)| row[place].kind == kind);
    let start = places.start + if has_kinzi { 3 } else { 0 };
    let base = match first(start, &|place| is_plain(&row[place], LETTERS)) {
        end if end == places.end => start,
        letter => letter,
    };
    // The row in which the anusvaras go to the front.
    let below = first(base + 1, &|place| row[place].kind == BELOW);
    let rest = first(below, &|place| !matches!(row[place].kind, BELOW | ANUSVARA));

    for place in places {
        let record = &row[place];
        let rank = if place < start {
            rank::KINZI
        } else if record.kind == SELECTOR && place > start {
            row[place - 1].rank
        } else if record.kind == LEFT {
            FRONT
        } else if place == base {
            rank::BASE
        } else if record.kind == MEDIAL_RA {
            rank::MEDIAL_RA
        } else if place < base {
            rank::BEFORE_BASE
        } else if place < below {
            rank::BEHIND_BASE
        } else if place >= rest {
            rank::REST
        } else if record.kind == ANUSVARA {
            rank::ANUSVARA
        } else {
            rank::BELOW
        };
        row.set_rank(place, rank);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shaper::Home;
    use crate::shaper::read::tests::{Reading, text};
    use crate::shaper::script::common::tests::check;

    const FONT: &str = "1000..109F FE00";

    #[test]
    fn each_part_of_a_syllable_has_its_place() {
        check(
            &MYANMAR,
            &[FONT, " 25CC"].concat(),
            &[],
            "1004 103A 1039 1000 103B 103C 1031 102F 1036 1038: 1031 103C 1000 1004 103A 1039 103B 1036 102F 1038\n\
             1000 1031 FE00 1084: 1084 1031 FE00 1000\n\
             1000 FE00 103C: 103C 1000 FE00\n\
             1000 1039 1001 102D 1036: 1000 1039 | 1001 102D 1036\n\
             1039 1000 103C: 103C 25CC 1039 1000\n\
             102F 1032 1036: 25CC 1032 1036 102F",
        );
    }

    #[test]
    fn without_a_circle_the_base_is_the_first_letter_or_glyph_behind_a_kinzi() {
        check(
            &MYANMAR,
            FONT,
            &[],
            "1004 103A 1039 FE00 1039 1000 103C: FE00 1039 103C 1000 1004 103A 1039\n\
             1004 103A 1039 103B 103C: 103C 103B 1004 103A 1039\n\
             1004 103A 1039: 1004 103A 1039\n\
             1039 1000 103C: 1039 | 103C 1000\n\
             102F 102F 1036: 102F 1036 102F",
        );
    }

    #[test]
    fn a_ligature_is_no_letter_but_stays_a_matra() {
        let reading = Reading::new(Shaper::Myanmar, FONT);
        reading.job(&text("1000 102F 1001 1031 FE00"), |job| {
            for (place, kind) in [CONSONANT, BELOW, CONSONANT, LEFT, SELECTOR]
                .into_iter()
                .enumerate()
            {
                job.row.set_kind(place, kind, 0);
            }
            job.row.set_syllable(0..5, 0, syllable::LETTER);
            job.row.join(&[3, 4], 1, 0, Home::default());
            job.row.join(&[0, 1], 1, 0, Home::default());
            arrange(job);
            let row: String = job
                .row
                .all()
                .iter()
                .map(|record| record.character)
                .collect();
            assert_eq!(row, text("1031 1000 1001"));
        });
    }
}
