//! The part of the scripts that the Universal Shaping Engine serves
//! (`clusters-of-letters.md`, Universal Shaping Engine).

use super::common::{FRONT, circles, inside, is_plain, order, shift, stage, switches, syllables};
use super::joining::forms;
use crate::shaper::recipe::{ask, plain};
use crate::shaper::row::Row;
use crate::shaper::syllable::kinds;
use crate::shaper::syllable::tables::universal::{AUTOMATON, kind, syllable};
use crate::shaper::{Job, Joiners, Part, Place, Reach, Record, Shaper, Stage, history};
use crate::tables::Tag;
use crate::unicode::props::Script;

pub(in crate::shaper) static UNIVERSAL: Part = Part {
    stages: &[
        // Of the direction, fractions and `rand`.
        stage(&[]),
        Stage {
            asks: &[
                inside(
                    &[b"locl", b"ccmp", b"nukt"],
                    Reach::Whole,
                    Joiners::SteppedOver,
                ),
                inside(&[b"akhn"], Reach::Whole, Joiners::ZwjSeen),
            ],
            then: Some(forget),
        },
        Stage {
            asks: &[inside(&[b"rphf"], Reach::Picked, Joiners::ZwjSeen)],
            then: Some(find_repha),
        },
        Stage {
            asks: &[inside(&[b"pref"], Reach::Whole, Joiners::ZwjSeen)],
            then: Some(find_vowel),
        },
        Stage {
            asks: &[inside(
                &[
                    b"rkrf", b"abvf", b"blwf", b"half", b"pstf", b"vatu", b"cjct",
                ],
                Reach::Whole,
                Joiners::ZwjSeen,
            )],
            then: Some(arrange),
        },
        stage(&[ask(&FORMS, Reach::Picked, Joiners::SteppedOver)]),
        stage(&[ask(
            &[b"abvs", b"blws", b"haln", b"pres", b"psts"],
            Reach::Whole,
            Joiners::ZwjSeen,
        )]),
    ],
    kind: |character| [kinds(character)[3], 0],
    automaton: Some(&AUTOMATON),
    // A circle joins nothing, so it would part the letters beside it.
    first: [&[joining_forms, circle], &[reach, word_forms]],
    ..plain(Shaper::Universal)
};

const FORMS: [&[u8; 4]; 4] = [b"isol", b"init", b"medi", b"fina"];

const ALL: [u8; 6] = [
    syllable::LETTER,
    syllable::NUMBER,
    syllable::SYMBOL,
    syllable::HIEROGLYPH,
    syllable::FOREIGN,
    syllable::BROKEN,
];

/// The scripts whose letters join.
fn joins(script: Script) -> bool {
    use Script::*;
    matches!(
        script,
        Adlam
            | Chorasmian
            | HanifiRohingya
            | Mandaic
            | Manichaean
            | Mongolian
            | Nko
            | OldUyghur
            | PhagsPa
            | PsalterPahlavi
            | Sogdian
    )
}

fn joining_forms(job: &mut Job) {
    if joins(job.run.script) {
        forms(job);
    }
}

fn circle(job: &mut Job) {
    circles(job, syllable::BROKEN, kind::GB, Some(kind::R));
}

/// Switches `rphf` on at the glyphs that can become a repha. O(glyphs).
fn reach(job: &mut Job) {
    let rphf = switches(job, &[b"rphf"]);
    if rphf == 0 {
        return;
    }
    syllables(job, &ALL, |job, places| {
        let most = if job.row[places.start].kind == kind::R {
            1
        } else {
            3
        };
        (places.take(most)).for_each(|place| job.row.switch(place, 0, rphf));
    });
}

/// Gives each syllable of a word the form of its place there (Word forms in
/// scripts that do not join). O(glyphs).
fn word_forms(job: &mut Job) {
    if joins(job.run.script) {
        return;
    }
    let settings = FORMS.map(|tag| job.recipe.settings_of(Tag::new(tag)));
    let all = (settings.iter().flat_map(|its| its.iter())).fold(0, |all, its| all | its.switch);
    if all == 0 {
        return;
    }
    let [isol, init, medi, fina] = FORMS.map(|tag| switches(job, &[tag]));
    // The word's last syllable so far, and its form if another one follows.
    let (mut last, mut before) = (0..0, init);
    let of_words = [syllable::LETTER, syllable::NUMBER, syllable::BROKEN];
    syllables(job, &of_words, |job, places| {
        let row = &mut job.row;
        let first = &row[places.start];
        let base = places.start + usize::from(matches!(first.kind, kind::R | kind::CS));
        if first.syllable_type == syllable::LETTER && row[base].kind == kind::GB {
            return;
        }
        let mut form = isol;
        if !last.is_empty() && last.end == places.start {
            (last.clone()).for_each(|place| row.switch(place, all, before));
            row.flag(last.start..places.end);
            (form, before) = (fina, medi);
        } else {
            before = init;
        }
        (places.clone()).for_each(|place| row.switch(place, all, form));
        // A ZWNJ ends the word.
        let ends = (places.clone()).any(|place| row[place].kind == kind::ZWNJ);
        last = if ends { 0..0 } else { places };
    });
}

/// Before `rphf`. O(glyphs).
fn forget(job: &mut Job) {
    job.row.forget_replaced(job.row.stretch());
}

/// Behind `rphf`: the first glyph that it replaced is a repha. O(glyphs).
fn find_repha(job: &mut Job) {
    let rphf = switches(job, &[b"rphf"]);
    find(job, rphf, kind::R);
    forget(job);
}

/// Behind `pref`: the first glyph that it replaced is a vowel sign before the
/// base. O(glyphs).
fn find_vowel(job: &mut Job) {
    find(job, 0, kind::VPRE);
}

/// Gives the first glyph of each syllable that the last stage replaced the kind
/// `becomes`, if the switches `on` are on at all glyphs up to it. O(glyphs).
fn find(job: &mut Job, on: u32, becomes: u8) {
    let replaced = |row: &Row, place: Place| row[place].is(history::REPLACED);
    if !(job.row.stretch()).any(|place| replaced(&job.row, place)) {
        return;
    }
    syllables(job, &ALL, |job, places| {
        let row = &mut job.row;
        let found = places
            .take_while(|&place| row[place].switches & on == on)
            .find(|&place| replaced(row, place));
        if let Some(place) = found {
            row.set_kind(place, becomes, 0);
        }
    });
}

/// Puts the glyphs of each syllable in the order of the script (Moves of USE).
/// O(glyphs × log glyphs of a syllable).
fn arrange(job: &mut Job) {
    let types = [syllable::LETTER, syllable::SYMBOL, syllable::BROKEN];
    syllables(job, &types, |job, places| {
        let row = &mut job.row;
        if row[places.start].kind == kind::R {
            let behind = |place: &Place| is_stop(&row[*place]) || follows_base(&row[*place]);
            let to = (places.clone()).skip(1).find(behind);
            shift(
                row,
                places.start..places.start + 1,
                to.unwrap_or(places.end),
            );
        }
        if !(places.clone()).any(|place| goes_before(&row[place])) {
            return;
        }
        let mut start = places.start;
        for place in places.clone() {
            let goes = goes_before(&row[place]);
            row.set_rank(place, if goes { FRONT } else { FRONT + 1 });
            if is_stop(&row[place]) || place + 1 == places.end {
                order(row, start..place + 1, |_| true);
                start = place + 1;
            }
        }
    });
}

/// Whether nothing moves across it.
fn is_stop(record: &Record) -> bool {
    is_plain(record, &[kind::H, kind::AL, kind::ST])
}

/// Whether a repha at the start goes before it, beside the stops.
fn follows_base(record: &Record) -> bool {
    matches!(record.kind, kind::MPRE..=kind::FXPST)
}

/// Whether it goes to the front: a vowel sign or a modifier before the base,
/// or the first piece of one, but none at home in a ligature.
fn goes_before(record: &Record) -> bool {
    matches!(record.kind, kind::VPRE | kind::VMPRE) && record.home.letter == 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shaper::rules::tests::with;
    use crate::shaper::substitute::tests::glyphs;
    use crate::shaper::work::Work;
    use crate::shaper::{Home, Record};

    /// Calls `then` with a letter syllable of glyphs of these kinds, `a` the
    /// first.
    fn syllable_of(kinds: &[u8], work: &Work, then: impl FnOnce(&mut Job)) {
        let letters = ('a'..='z').cycle().take(kinds.len());
        with(&[], &letters.collect::<String>(), work, |job| {
            for (place, &kind) in kinds.iter().enumerate() {
                job.row.set_kind(place, kind, 0);
            }
            job.row.set_syllable(0..kinds.len(), 0, syllable::LETTER);
            then(job);
        });
    }

    #[test]
    fn a_repha_goes_before_the_signs_of_the_syllable() {
        use kind::*;
        let before = [
            H, AL, ST, MPRE, MABV, MBLW, MPST, VPRE, VABV, VBLW, VPST, VMPRE, VMABV, VMBLW, VMPST,
            FABV, FBLW, FPST, FXABV, FXBLW, FXPST,
        ];
        for kind in 0..=J {
            let goes = |its| its == VPRE || its == VMPRE;
            let expected = match before.contains(&kind) {
                true if goes(kind) => "cba",
                true => "bac",
                false => "bca",
            };
            syllable_of(&[R, B, kind], &Work::of_run(3), |job| {
                arrange(job);
                assert_eq!(glyphs(job), expected, "{kind}");
            });
        }
    }

    #[test]
    fn signs_go_to_the_front_one_after_the_other() {
        let work = Work::of_run(100_000);
        // Two of the last three become one glyph, or one of them two.
        let kinds = [kind::B, kind::VBLW, kind::H, kind::VPRE, kind::VMPRE];
        for number in 0..5_usize.pow(5) {
            let kinds: Vec<u8> = (0..5)
                .map(|at| kinds[number / 5_usize.pow(at) % 5])
                .collect();
            let [slow, fast] = [false, true].map(|fast| {
                let mut out = Vec::new();
                syllable_of(&kinds, &work, |job| {
                    match number % 3 {
                        0 => job.row.join(&[3, 4], 0x7A, 0, Home::default()),
                        1 => assert!(job.row.split(4, [0x79, 0x7A].into_iter())),
                        _ => (),
                    }
                    if fast {
                        arrange(job);
                    } else {
                        for place in 0..job.row.len() {
                            if goes_before(&job.row[place]) {
                                let stop = (0..place).rfind(|&place| is_stop(&job.row[place]));
                                let to = stop.map_or(0, |stop| stop + 1);
                                shift(&mut job.row, place..place + 1, to);
                            }
                        }
                    }
                    let shown = |record: &Record| (record.glyph, record.cluster);
                    out = job.row.all().iter().map(shown).collect();
                });
                out
            });
            assert_eq!(fast, slow, "{kinds:?}");
        }
    }

    #[test]
    fn a_syllable_is_arranged_in_linear_time() {
        let work = Work::of_run(20_000);
        let before = work.left();
        syllable_of(&[kind::VPRE; 20_000], &work, arrange);
        syllable_of(&[kind::B, kind::VPRE].repeat(10_000), &work, arrange);
        syllable_of(&[kind::H, kind::VPRE].repeat(10_000), &work, arrange);
        assert!((before - work.left()) / 16 < 10 * 60_000);
    }

    #[test]
    fn a_run_against_the_script_is_arranged_in_linear_time() {
        let work = Work::of_run(20_000);
        syllable_of(&[kind::B; 20_000], &work, |job| {
            // Each syllable begins in the cluster that the one before it ends in.
            for place in (1..19_999).step_by(2) {
                job.row.one_cluster(place..place + 2);
            }
            job.row.turn();
            for place in (0..20_000).step_by(2) {
                let number = (place / 2) as u8;
                job.row.set_kind(place + 1, kind::VPRE, 0);
                job.row
                    .set_syllable(place..place + 2, number, syllable::LETTER);
            }
            let before = work.left();
            arrange(job);
            assert!(job.row.all().iter().all(|record| record.cluster == 0));
            assert!((before - work.left()) / 16 < 10 * 20_000);
        });
    }
}
