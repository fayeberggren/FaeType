//! What the scripts whose letters form syllables share
//! (`clusters-of-letters.md`, What all four syllable shapers share).

use std::ops::Range;

use super::super::recipe::ask;
use super::super::row::Row;
use super::super::{Ask, Job, Joiners, Place, Reach, Record, Stage, history};

/// The rank of what [`order`] puts at the front, the last one first.
pub const FRONT: u8 = 0;

/// Matches of these features stay inside a syllable.
pub const fn inside(tags: &'static [&'static [u8; 4]], reach: Reach, joiners: Joiners) -> Ask {
    Ask {
        inside: true,
        ..ask(tags, reach, joiners)
    }
}

/// A stage that no step follows.
pub const fn stage(asks: &'static [Ask]) -> Stage {
    Stage { asks, then: None }
}

/// Hands each syllable of one of `types` that the row's stretch holds to `act`,
/// which may put glyphs in and take them out, until the work is spent (W3).
/// O(glyphs).
pub fn syllables(job: &mut Job, types: &[u8], mut act: impl FnMut(&mut Job, Range<Place>)) {
    let mut start = job.row.stretch().start;
    while start < job.row.stretch().end && !job.work.spent() {
        let first = &job.row[start];
        let has_type = types.contains(&first.syllable_type);
        let own = |place: &Place| job.row[*place].syllable == first.syllable;
        let end = start + (start..job.row.stretch().end).take_while(own).count();
        let behind = job.row.len() - end;
        job.work.pass((end - start) as u64);
        if has_type {
            act(job, start..end);
        }
        start = job.row.len() - behind;
    }
}

/// Puts a dotted circle, a glyph of the kind `circle`, into each syllable of the
/// type `broken`, if the font has one: before the first glyph, or behind it if
/// that is of the kind `repha`. O(glyphs).
pub fn circles(job: &mut Job, broken: u8, circle: u8, repha: Option<u8>) {
    let Some(glyph) = job.instance.face().cmap_glyph('\u{25CC}') else {
        return;
    };
    syllables(job, &[broken], |job, places| {
        let first = places.start;
        let place = first + usize::from(Some(job.row[first].kind) == repha);
        if job.row.insert_circle(place, first, glyph) {
            job.row.set_kind(place, circle, 0);
        }
    });
}

/// The switches that turn the features `tags` on where the script picks their
/// glyphs. It lays them over the caller's, so a range that the caller turns off
/// has no effect. A feature that the font lacks, or that the caller has on or off
/// everywhere, adds none. O(log settings) for each.
pub fn switches(job: &Job, tags: &[&[u8; 4]]) -> u32 {
    let settings = tags.iter().filter_map(|tag| job.recipe.setting(tag));
    settings.fold(0, |all, setting| all | setting.switch)
}

/// Whether the glyph is of one of `kinds` and plain: no ligature, nor a piece of
/// one.
pub fn is_plain(record: &Record, kinds: &[u8]) -> bool {
    kinds.contains(&record.kind) && !record.is(history::FROM_LIGATURE)
}

/// Moves `places` before the glyph at `to`, or to the end of the row if that is
/// `to`. They join with all that they cross. O(glyphs from there to here).
pub fn shift(row: &mut Row, places: Range<Place>, to: Place) {
    if to <= places.start {
        row.rotate(to..places.end, places.start - to);
    } else {
        row.rotate(places.start..to, places.len());
    }
}

/// Sorts `places` by rank, equal ones as they stand, and joins what this moves
/// with all that it crosses. Then those of the rank [`FRONT`] go by
/// [`last_first`]. O(p log p) for p places, and O(p) if they are sorted.
pub fn order(row: &mut Row, places: Range<Place>, leads: impl Fn(&Record) -> bool) {
    if !places.clone().is_sorted_by_key(|place| row[place].rank) {
        for crossed in crossed(row, places.clone()) {
            row.one_cluster(crossed);
        }
        row.arrange(places.clone());
    }
    let front = |place: &Place| row[*place].rank == FRONT;
    let end = places.start + places.clone().take_while(front).count();
    last_first(row, places.start..end, leads);
}

/// The stretches of `places` within which a sort by rank moves glyphs: none
/// crosses their ends. O(places).
pub fn crossed(row: &Row, places: Range<Place>) -> Vec<Range<Place>> {
    // Each with its highest rank, which no glyph behind it is below.
    let mut parts: Vec<(Range<Place>, u8)> = Vec::new();
    for place in places {
        let rank = row[place].rank;
        let (mut start, mut highest) = (place, rank);
        while let Some((part, high)) = parts.pop_if(|(_, high)| *high > rank) {
            (start, highest) = (part.start, highest.max(high));
        }
        parts.push((start..place + 1, highest));
    }
    let parts = parts.into_iter().map(|(part, _)| part);
    parts.filter(|part| part.len() > 1).collect()
}

/// Turns the order of the glyphs in `places` that lead round, each with those
/// behind it that don't. The first glyph has to lead. If several do, all join.
/// O(places).
pub fn last_first(row: &mut Row, places: Range<Place>, leads: impl Fn(&Record) -> bool) {
    if places.clone().filter(|&place| leads(&row[place])).count() < 2 {
        return;
    }
    row.one_cluster(places.clone());
    row.reverse(places.clone());
    let mut start = places.start;
    for place in places {
        if leads(&row[place]) {
            row.reverse(start..place + 1);
            start = place + 1;
        }
    }
}

#[cfg(test)]
pub mod tests {
    use super::super::super::read::tests::{Reading, text};
    use super::super::super::rules::tests::with;
    use super::super::super::substitute::tests::glyphs;
    use super::super::super::walk::substitutions;
    use super::super::super::work::Work;
    use super::super::super::{Part, Recipe, Setting, Shaper};
    use super::*;
    use crate::tables::Tag;

    /// Lines of a text and its row behind the arrangement of `part`, in a font of
    /// the characters `font` without lookups. A `|` stands between clusters, and
    /// behind a character the letters of the features that are on there, of which
    /// `picked` has a letter each, sorted by tag.
    #[track_caller]
    pub fn check(part: &'static Part, font: &str, picked: &[(&[u8; 4], char)], lines: &str) {
        let mut reading = Reading::new(part.shaper, font);
        let bits = (0..).map(|bit| 1 << bit);
        let settings = picked
            .iter()
            .zip(bits.clone())
            .map(|(its, switch)| Setting {
                tag: Tag::new(its.0),
                value: 1,
                switch,
                entries: 0..0,
            });
        let steps = part.stages.iter().filter_map(|stage| stage.then);
        reading.recipe = Recipe {
            part,
            settings: settings.collect(),
            steps: steps.map(|step| (0, step)).collect(),
            start: 0,
            ..reading.recipe
        };
        for line in lines.lines() {
            let (codes, expected) = line.split_once(": ").expect("a text and a row");
            let mut row = String::new();
            reading.job(&text(codes), |job| {
                substitutions(job);
                for cluster in job.row.all().chunk_by(|a, b| a.cluster == b.cluster) {
                    row += if row.is_empty() { "" } else { " |" };
                    for record in cluster {
                        row += &format!(" {:X}", u32::from(record.character));
                        let on = picked.iter().zip(bits.clone());
                        let on = on.filter(|its| record.switches & its.1 != 0);
                        row.extend(on.map(|its| its.0.1));
                    }
                }
            });
            assert_eq!(row.trim(), expected, "of {codes}");
        }
    }

    /// Glyphs with their clusters.
    fn shown(job: &Job) -> String {
        let one = |place: Place| {
            let record = &job.row[place];
            format!("{}{}", char::from(record.glyph as u8), record.cluster)
        };
        (0..job.row.len()).map(one).collect::<Vec<_>>().join(" ")
    }

    #[test]
    fn a_syllable_can_grow_and_shrink_while_all_are_gone_through() {
        let work = Work::of_run(9);
        with(&[], "ab|c|de|f", &work, |job| {
            for (places, syllable, has_type) in [(0..2, 0, 1), (2..3, 1, 2), (3..5, 2, 3)] {
                job.row.set_syllable(places, syllable, has_type);
            }
            let mut seen = Vec::new();
            syllables(job, &[1, 3], |job, places| {
                seen.push(places.clone());
                match places.start {
                    0 => assert!(job.row.split(0, [98, 98, 98].into_iter())),
                    _ => job.row.delete(places),
                }
            });
            assert_eq!((seen, glyphs(job).as_str()), (vec![0..2, 5..7], "bbbbcf"));
            // In a unit only its own.
            job.row.narrow(4..6);
            syllables(job, &[1, 2, 3], |_, places| assert_eq!(places, 4..5));
        });
    }

    #[test]
    fn no_syllable_is_gone_to_once_the_work_is_spent() {
        with(&[], "abc", &Work::of_run(3), |job| {
            for place in 0..3 {
                job.row.set_syllable(place..place + 1, place as u8, 1);
            }
            let mut seen = Vec::new();
            syllables(job, &[1], |job, places| {
                seen.push(places.start);
                if places.start == 1 {
                    job.work.charge(usize::MAX);
                }
            });
            assert_eq!(seen, [0, 1]);
        });
    }

    #[test]
    fn a_broken_syllable_gets_a_circle_before_it_or_behind_its_repha() {
        for (font, circled) in [
            ("61 62", "61 62 61 62 61"),
            ("61 62 25CC", "25CC 61 62 61 62 61 25CC"),
        ] {
            Reading::new(Shaper::Universal, font).job(&text("61 62 61 62 61"), |job| {
                job.row.set_syllable(0..2, 0, 6);
                job.row.set_syllable(2..4, 1, 5);
                job.row.set_syllable(4..5, 2, 6);
                job.row.set_kind(4, 9, 0);
                job.row.switch(4, 0, 0b1000);
                circles(job, 6, 7, Some(9));
                let row = job.row.all();
                let characters: String = row.iter().map(|record| record.character).collect();
                assert_eq!(characters, text(circled));
                if let [circle, first, .., repha, last] = row
                    && font.ends_with("CC")
                {
                    assert_eq!([circle.kind, last.kind], [7, 7]);
                    assert_eq!(
                        [circle.cluster, last.cluster],
                        [first.cluster, repha.cluster]
                    );
                    assert_eq!([circle.switches, last.switches], [0b100, 0b1100]);
                }
            });
        }
    }

    #[test]
    fn a_feature_has_the_switch_of_its_first_setting() {
        with(&[], "a", &Work::of_run(1), |job| {
            assert_eq!(switches(job, &[b"pref", b"half"]), 0b1);
            assert_eq!(switches(job, &[b"pref"]), 0);
        });
    }

    #[test]
    fn what_is_moved_joins_with_what_it_crosses() {
        let work = Work::of_run(9);
        for (places, to, becomes) in [
            (1..2, 4, "a0 c1 d1 b1 e4"),
            (1..3, 5, "a0 d1 e1 b1 c1"),
            (3..5, 1, "a0 d1 e1 b1 c1"),
            (3..4, 0, "d0 a0 b0 c0 e4"),
            (2..3, 2, "a0 b1 c2 d3 e4"),
            (2..3, 3, "a0 b1 c2 d3 e4"),
        ] {
            with(&[], "abcde", &work, |job| {
                shift(&mut job.row, places, to);
                assert_eq!(shown(job), becomes);
            });
        }
    }

    /// Moves each item of the front there, in the order of the text, and then
    /// each other glyph before those of higher ranks. O(p²).
    fn order_one_by_one(row: &mut Row, places: Range<Place>, leads: impl Fn(&Record) -> bool) {
        let front = |row: &Row, place: Place| row[place].rank == FRONT;
        let (mut place, mut end) = (places.start, places.start);
        while place < places.end {
            let start = place;
            place += 1;
            if front(row, start) {
                while place < places.end && front(row, place) && !leads(&row[place]) {
                    place += 1;
                }
                shift(row, start..place, places.start);
                end += place - start;
            }
        }
        for place in end..places.end {
            let lower = (end..place).find(|&before| row[before].rank > row[place].rank);
            shift(row, place..place + 1, lower.unwrap_or(place));
        }
    }

    /// A row of up to five glyphs between two others after a sort by rank. Each
    /// is a digit of `number` in base 5: 0 leads at the front, 1 goes there with
    /// the glyph before it, and the others have the ranks 1 to 3. `share` glyphs
    /// have a cluster.
    fn sorted(length: u32, number: usize, share: usize, one_by_one: bool) -> String {
        let mut out = String::new();
        let text = &"abcdefg"[..length as usize + 2];
        with(&[], text, &Work::of_run(99), |job| {
            let row = &mut job.row;
            let end = row.len() - 1;
            for place in 1..end {
                let digit = number / 5_usize.pow(place as u32 - 1) % 5;
                let alone = place == 1 || row[place - 1].rank != FRONT;
                let leads = digit == 0 || alone;
                row.set_kind(place, leads.into(), digit.saturating_sub(1) as u8);
            }
            for start in (0..=end).step_by(share) {
                row.one_cluster(start..(end + 1).min(start + share));
            }
            let leads = |record: &Record| record.kind == 1;
            match one_by_one {
                true => order_one_by_one(row, 1..end, leads),
                false => order(row, 1..end, leads),
            }
            out = shown(job);
        });
        out
    }

    #[test]
    fn a_sort_by_rank_joins_as_one_move_after_the_other() {
        for length in 0..=5 {
            for number in 0..5_usize.pow(length) {
                for share in [1, 2] {
                    let [fast, slow] =
                        [false, true].map(|slow| sorted(length, number, share, slow));
                    assert_eq!(fast, slow, "{number} of {length}, {share}");
                }
            }
        }
    }
}
