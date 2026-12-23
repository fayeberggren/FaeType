//! Khmer (`clusters-of-letters.md`, Khmer).

use std::ops::Range;

use super::common::{FRONT, circles, inside, order, stage, switches, syllables};
use crate::shaper::recipe::{ask, plain};
use crate::shaper::row::Row;
use crate::shaper::syllable::kinds;
use crate::shaper::syllable::tables::khmer::kind::{CIRCLE, HALANT, LEFT, RA};
use crate::shaper::syllable::tables::khmer::{AUTOMATON, syllable};
use crate::shaper::{Job, Joiners, Part, Place, Reach, Shaper, Stage};

pub(in crate::shaper) static KHMER: Part = Part {
    stages: &[
        Stage {
            asks: &[],
            then: Some(arrange),
        },
        stage(&[
            inside(&[b"locl", b"ccmp"], Reach::Whole, Joiners::SteppedOver),
            inside(PICKED, Reach::Picked, Joiners::Seen),
        ]),
        stage(&[ask(LAST, Reach::Whole, Joiners::Seen)]),
    ],
    fixed: &[(b"clig", true), (b"liga", false)],
    kind: |character| [kinds(character)[1], 0],
    automaton: Some(&AUTOMATON),
    ..plain(Shaper::Khmer)
};

const PICKED: &[&[u8; 4]] = &[b"pref", b"blwf", b"abvf", b"pstf", b"cfar"];
const LAST: &[&[u8; 4]] = &[b"pres", b"abvs", b"blws", b"psts"];

/// Puts circles into the broken syllables, switches the features on where they
/// belong, and brings a subscript ra and the left matras to the front of each
/// syllable. O(glyphs × log glyphs of a syllable), but O(glyphs²) in a run against
/// the script's direction if each syllable spans two clusters.
fn arrange(job: &mut Job) {
    circles(job, syllable::BROKEN, CIRCLE, None);
    let pref = switches(job, &[b"pref"]);
    let cfar = switches(job, &[b"cfar"]);
    let others = switches(job, &[b"blwf", b"abvf", b"pstf"]);
    syllables(job, &[syllable::LETTER, syllable::BROKEN], |job, places| {
        let row = &mut job.row;
        let subscript = subscript_ra(row, places.clone());
        for place in places.clone() {
            let its = subscript.contains(&place);
            let goes = its || row[place].kind == LEFT;
            row.set_rank(place, if goes { FRONT } else { FRONT + 1 });
            let mut on = if place > places.start { others } else { 0 };
            if its {
                on |= pref;
            } else if place >= subscript.end {
                on |= cfar;
            }
            row.switch(place, 0, on);
        }
        order(row, places, |record| record.kind != RA);
    });
}

/// The halant and the ra of the first subscript ra, or nothing at the end. Of
/// the halants behind the first glyph only the first two count that have a glyph
/// behind them. O(places).
fn subscript_ra(row: &Row, places: Range<Place>) -> Range<Place> {
    let is = |place: Place, kind| row[place].kind == kind;
    let mut halants = (places.start + 1..places.end - 1)
        .filter(|&place| is(place, HALANT))
        .take(2);
    let ra = halants.find(|&halant| is(halant + 1, RA));
    ra.map_or(places.end..places.end, |halant| halant..halant + 2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shaper::script::common::tests::check;

    const PICKED: &[(&[u8; 4], char)] = &[(b"blwf", 'b'), (b"cfar", 'c'), (b"pref", 'p')];

    #[test]
    fn a_subscript_ra_and_left_matras_go_to_the_front() {
        check(
            &KHMER,
            "1780..17DD 25CC",
            PICKED,
            "1780 17D2 179A 17C4 17C7: 17C1bc 17D2bp 179Abp 1780 17C4bc 17C7bc\n\
             1780 17C1 17D2 179A: 17D2bp 179Abp 17C1b 1780\n\
             1780 17D2 1781 17D2 179A 17D2 179A: 17D2bp 179Abp 1780 17D2b 1781b 17D2bc | 179Abc\n\
             1780 17D2 1781 17D2 1781 17D2 179A: 1780 17D2b | 1781b 17D2b | 1781b 17D2b | 179Ab\n\
             1780 17D2: 1780 17D2b\n\
             17D2 179A: 17D2bp 179Abp 25CC",
        );
    }

    #[test]
    fn without_a_circle_the_first_glyph_is_that_of_the_text() {
        check(
            &KHMER,
            "1780..17DD",
            PICKED,
            "17D2 179A: 17D2 | 179Ab\n\
             17BB 17D2 179A: 17D2bp 179Abp 17BB\n\
             17C1 17D2 179A: 17D2bp 179Abp 17C1",
        );
    }
}
