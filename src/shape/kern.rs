//! Kerning by the table `kern`, for a run that `GPOS` doesn't kern
//! (`engine.md`, section 11).

use super::recipe::kerning as kerning_of;
use super::{Checked, Direction, Job, Place, Record, hidden};
use crate::tables::kern::{Kern, Subtable};
use crate::tables::{Font, Tag};

/// The value that returns a glyph to the baseline (Q8).
const TO_BASELINE: i32 = -0x8000;

/// What stays with the face of a table that counts.
#[derive(Debug)]
pub(super) struct Kerning {
    /// The index of each subtable's pairs, in the order of the subtables.
    firsts: Vec<Vec<u16>>,
    /// Whether a subtable moves glyphs across the line. Marks then have no
    /// places by their outlines, even if it moves none here.
    pub across: bool,
}

/// The table of `font`.
fn table<'a>(font: &Font<'a>) -> Option<Kern<'a>> {
    Kern::open(font.table(Tag::new(b"kern"))?).ok()
}

impl Checked {
    /// The table `kern` of the face's `font`, if it has one that counts (Q7).
    /// It is indexed when the first run asks, as most fonts kern in `GPOS`.
    /// O(subtables + pairs) once.
    pub(super) fn kern(&self, font: &Font) -> Option<&Kerning> {
        let index = || {
            let table = table(font)?;
            Some(Kerning {
                firsts: table
                    .subtables()
                    .map(|subtable| subtable.firsts())
                    .collect(),
                across: table.has_cross_stream(),
            })
        };
        self.kern.get_or_init(index).as_ref()
    }
}

/// How pairs are looked for (Q3): in steps from the left end of the line to the
/// right.
struct Line {
    count: usize,
    shaped: Direction,
    /// The switches of the feature, or 0 if it is on at every glyph.
    switches: u32,
}

/// A glyph that `morx` deleted still stands here, as what its character was
/// (D2 of `apple.md`).
fn is_stepped_over(record: &Record) -> bool {
    record.is_mark() || record.hidden & !hidden::DELETED != 0
}

impl Line {
    fn place(&self, step: usize) -> Place {
        match self.shaped {
            Direction::RightToLeft => self.count - 1 - step,
            _ => step,
        }
    }

    /// The steps of the next pair in `records` for whose glyphs `find` finds
    /// something, and what it found. The first glyph is at `from` or behind it,
    /// and `begins` holds for it. O(glyphs) for all pairs of a run together.
    fn next_pair<T>(
        &self,
        records: &[Record],
        from: usize,
        begins: impl Fn(u16) -> bool,
        find: impl Fn([u16; 2]) -> Option<T>,
    ) -> Option<([usize; 2], T)> {
        let at = |step| (step, &records[self.place(step)]);
        let mut steps = (from..self.count).map(at);
        while let Some((step, first)) = steps.find(|(_, record)| begins(record.glyph)) {
            if !first.has_on(self.switches)
                || is_stepped_over(first) && !self.begins_anew(records, step)
            {
                continue;
            }
            let mut behind = (step + 1..self.count).map(at);
            let (next, second) = behind.find(|(_, record)| !is_stepped_over(record))?;
            if !second.has_on(self.switches) {
                continue;
            }
            if let Some(found) = find([first.glyph, second.glyph]) {
                return Some(([step, next], found));
            }
        }
        None
    }

    /// Whether the search for pairs begins at `step`, where even a mark is the
    /// first glyph of one: at the left end or behind a glyph that has the
    /// feature off. O(steps back to a glyph that has it on).
    fn begins_anew(&self, records: &[Record], step: usize) -> bool {
        let mut before = (0..step).rev().map(|step| &records[self.place(step)]);
        let last = before.find(|record| record.has_on(self.switches) || !is_stepped_over(record));
        last.is_none_or(|record| !record.has_on(self.switches))
    }
}

/// Kerns the run by each subtable. O(glyphs × subtables × log pairs of one
/// left glyph).
pub(super) fn kern(job: &mut Job) {
    let font = job.instance.face().font();
    let (Some(table), Some(kerning)) = (table(&font), job.checked.kern(&font)) else {
        return;
    };
    let count = job.row.len();
    if !(job.work).charge(kerning.firsts.len().saturating_mul(1 + count)) {
        return;
    }
    let shaped = job.recipe.shaped;
    let settings = job.recipe.settings_of(Tag::new(kerning_of(shaped))).iter();
    let line = Line {
        count,
        shaped,
        switches: settings.fold(0, |switches, setting| switches | setting.switch),
    };
    if job.row.notes.is_some() {
        note(job);
    }
    let subtables = (table.subtables().zip(&kerning.firsts))
        .filter(|(subtable, _)| subtable.horizontal != shaped.is_vertical() && !subtable.variation);
    for (subtable, firsts) in subtables.clone() {
        if !subtable.cross_stream {
            kern_along(job, &line, &subtable, firsts);
        }
    }
    if kerning.across && !job.recipe.gpos {
        let across: Vec<_> = subtables
            .filter(|(subtable, _)| subtable.cross_stream)
            .collect();
        kern_across(job, &line, &across);
    }
}

/// Notes that the glyphs of a pair look at each other, and that what stands between
/// them decides which these are ([`Line::begins_anew`]), in a run that is learnt
/// from. O(glyphs).
fn note(job: &mut Job) {
    let leftwards = job.recipe.shaped == Direction::RightToLeft;
    let row = &mut job.row;
    let left = match leftwards {
        true => row.all().last(),
        false => row.all().first(),
    };
    if left.is_some_and(is_stepped_over)
        && let Some(notes) = &mut row.notes
    {
        // Only at the left end a mark begins a pair.
        notes.ends[usize::from(leftwards)] = true;
    }
    // Where the last such glyph stands, and its cluster as looks count.
    let (mut before, mut from) = (None, 0);
    for place in 0..=row.len() {
        if place < row.len() && is_stepped_over(&row[place]) {
            continue;
        }
        let to = row.look(place);
        if place > before.map_or(0, |before| before + 1) {
            row.looked_at(from, to);
        } else if let Some(notes) = &mut row.notes {
            notes.cross(from, to, [1; 2]);
        }
        (before, from) = (Some(place), to);
    }
}

/// Moves the glyphs of each pair apart by its value (Q4).
/// O(glyphs × log pairs of one left glyph).
fn kern_along(job: &mut Job, line: &Line, subtable: &Subtable, firsts: &[u16]) {
    let begins = |glyph| subtable.begins(firsts, glyph);
    let find = |[left, right]: [u16; 2]| {
        let value = subtable.kerning(firsts, left, right);
        (value != 0).then_some(value)
    };
    if job.row.unit_notes.is_some() {
        let mut last = None;
        for place in 0..=job.row.len() {
            let stepped = place < job.row.len() && is_stepped_over(&job.row[place]);
            if place == job.row.len() || !stepped || place == 0 {
                let may = |last: &Place| {
                    line.shaped == Direction::RightToLeft || begins(job.row[*last].glyph)
                };
                if let Some(last) = last.replace(place).filter(may) {
                    if is_stepped_over(&job.row[last]) {
                        job.row.bind_unit(last, place.min(job.row.len() - 1));
                    } else {
                        job.row.pair_unit(last, place, [0; 2]);
                    }
                }
            }
        }
    }
    let mut from = 0;
    while let Some((steps, value)) = line.next_pair(job.row.all(), from, begins, find) {
        from = steps[0] + 1;
        let [left, right] = steps.map(|step| line.place(step));
        // The left glyph takes the half that is rounded down.
        let half = value >> 1;
        let advance = &mut job.placed[left].x_advance;
        *advance = advance.wrapping_add(half);
        let placed = &mut job.placed[right];
        placed.x_advance = placed.x_advance.wrapping_add(value - half);
        placed.x_offset = placed.x_offset.wrapping_add(value - half);
        job.row.took(left.min(right), left.max(right));
        if is_stepped_over(&job.row[left]) || is_stepped_over(&job.row[right]) {
            job.row.bind_unit(left.min(right), left.max(right));
        } else {
            match left < right {
                true => job.row.pair_unit(left, right, [half, value - half]),
                false => job.row.pair_unit(right, left, [value - half, half]),
            }
        }
    }
}

/// Moves glyphs up by the values of their pairs, or right in a vertical run,
/// each from the height of the glyph before it (Q8). Of a pair's values the last
/// one counts (Q9). O(glyphs × subtables × log pairs of one left glyph).
fn kern_across(job: &mut Job, line: &Line, subtables: &[(Subtable, &Vec<u16>)]) {
    let mut height = 0i32;
    let mut raised = false;
    // Where the next pair may begin, and the first glyph not moved yet.
    let (mut from, mut still) = (0, 0);
    loop {
        let pair = line.next_pair(job.row.all(), from, |_| true, Some);
        let until = pair.map_or(line.count, |(steps, _)| steps[1]);
        for step in still..until {
            let offset = &mut job.placed[line.place(step)].y_offset;
            *offset = offset.wrapping_add(height);
        }
        let Some((steps, [left, right])) = pair else {
            break;
        };
        (from, still) = (steps[0] + 1, until);
        let (mut up, mut kerned) = (0, false);
        for (subtable, firsts) in subtables {
            match subtable.kerning(firsts, left, right) {
                0 => continue,
                TO_BASELINE => (height, up) = (0, 0),
                value => (up, raised) = (value, true),
            }
            kerned = true;
        }
        height = height.wrapping_add(up);
        if kerned {
            let [left, right] = steps.map(|step| line.place(step));
            job.row.took(left.min(right), left.max(right));
        }
    }
    if raised {
        job.row.flag(0..line.count);
    }
}

#[cfg(test)]
mod tests {
    use std::iter::from_fn;

    use super::*;
    use crate::face::FaceInstance;
    use crate::shape::Feature;
    use crate::shape::Work;
    use crate::shape::boxes::{self, Tables, classes, glyph, positions, shaped, shaped_within};
    use crate::tables::kern::tests::{classes as by_class, pairs, table};
    use crate::tables::layout::glyph_class;

    const HORIZONTAL: u8 = 1;
    const ACROSS: u8 = 5;

    /// What follows the header in format 0 for `rows`, sorted.
    fn rows(rows: &[(char, char, i16)]) -> Vec<u8> {
        let mut list: Vec<_> = rows
            .iter()
            .map(|&(l, r, v)| (glyph(l), glyph(r), v))
            .collect();
        list.sort();
        pairs(&list)
    }

    fn plain() -> Vec<u8> {
        rows(&[
            ('a', 'b', 100),
            ('b', 'a', 25),
            ('m', 'b', 40),
            ('b', 'c', -5),
            ('\u{200D}', 'c', 9),
            ('\u{10900}', '\u{10901}', 100),
            ('\u{10901}', '\u{10900}', 25),
        ])
    }

    /// The font of boxes with the table `kern`.
    fn kerned(kern: Vec<u8>) -> FaceInstance {
        with(kern, vec![])
    }

    fn with(kern: Vec<u8>, more: Tables) -> FaceInstance {
        let mut tables = boxes::tables(&[]);
        tables.push((b"kern", kern));
        tables.extend(more);
        boxes::font(tables)
    }

    /// The table with these subtables in format 0 under Microsoft's header.
    fn listed(subtables: &[(u8, Vec<u8>)]) -> Vec<u8> {
        let list: Vec<_> = subtables
            .iter()
            .map(|(flags, body)| (*flags, 0, body.clone()))
            .collect();
        table(false, &list)
    }

    fn font(subtables: &[(u8, Vec<u8>)]) -> FaceInstance {
        kerned(listed(subtables))
    }

    /// Each text, a 0 for each of its characters that the feature is off at,
    /// and what comes of it, as `hb-shape` prints it for this font.
    fn check(font: &FaceInstance, cases: &[(&str, &str, &str)]) {
        for (text, on, glyphs) in cases {
            let off = text
                .char_indices()
                .zip(on.chars())
                .filter(|its| its.1 == '0');
            let off = off.map(|((at, _), _)| Feature {
                range: Some(at as u32..at as u32 + 1),
                ..Feature::new(b"kern", 0)
            });
            let shaped = shaped(font, text, &off.collect::<Vec<_>>());
            assert_eq!(shaped, *glyphs, "{} {on}", text.escape_unicode());
        }
    }

    #[test]
    fn a_value_is_halved_between_both_glyphs_of_the_pair_on_the_page() {
        let marks = classes(&['m', 'n', 'o', 'p'].map(|c| (c, 3)));
        let font = with(listed(&[(HORIZONTAL, plain())]), vec![marks]);
        let cases = [
            ("abc", "", "a=0+560|b=1@50,0+567#1|c=2@-2,0+528#1"),
            ("\u{10900}\u{10901}", "", "bet=1+982#1|alf=0@13,0+973"),
            ("ba", "01", "b=0+520|a=1+510"),
            // Marks and hidden glyphs are stepped over, but can be the first.
            ("mb", "", "m=0@-650,0+0|b=1@20,0+540#1"),
            ("amb", "", "a=0+560|m=1@-630,0+0#1|b=2@50,0+570#1"),
            ("a\u{200D}b", "", "a=0+560|space=0+0|b=2@50,0+570#1"),
            ("mzmb", "", "m=0@-630,0+0|z=1+760|m=2@-630,0+0|b=3+520"),
            ("b\u{200D}c", "", "b=0+517|space=0+0|c=2@-2,0+528#1"),
            // The second glyph without the feature ends the pair.
            ("abab", "1011", "a=0+510|b=1+520|a=2+560|b=3@50,0+570#1"),
            ("abab", "1100", "a=0+560|b=1@50,0+570#1|a=2+510|b=3+520"),
            ("amb", "011", "a=0+510|m=1@-650,0+0|b=2@20,0+540#1"),
        ];
        check(&font, &cases);
    }

    #[test]
    fn a_deleted_glyph_stands_between_its_neighbours() {
        let font = with(listed(&[(HORIZONTAL, plain())]), vec![positions()]);
        let cases = [
            ("acb", "a=0+510|space=1+0|b=2+520"),
            ("a\u{200D}b", "a=0+560|space=0+0|b=2@50,0+570#1"),
        ];
        for (text, glyphs) in cases {
            let work = Work::of_run(text.len());
            let shaped = shaped_within(&font, text, &[], &work, |row| row.mark_deleted(1..2));
            assert_eq!(shaped, glyphs);
        }
    }

    /// The steps of the pairs in all rows of five glyphs, drawn, marks or
    /// hidden, with the feature on or off, against Q3 read glyph by glyph.
    #[test]
    fn a_mark_is_first_only_at_the_left_end_and_behind_a_glyph_without_the_feature() {
        for number in 0..6usize.pow(5) {
            let records: Vec<Record> = (0..5)
                .map(|at| number / 6usize.pow(at) % 6)
                .map(|kind| Record {
                    class: [0, glyph_class::MARK as u8, 0][kind % 3],
                    hidden: [0, 0, hidden::ZWJ][kind % 3],
                    switches: kind as u32 / 3,
                    glyph: kind as u16,
                    ..Record::default()
                })
                .collect();
            for shaped in [Direction::LeftToRight, Direction::RightToLeft] {
                let line = Line {
                    count: 5,
                    shaped,
                    switches: 1,
                };
                let mut pairs = vec![];
                let mut first = None;
                for step in 0..5 {
                    let record = records[line.place(step)];
                    if first.is_none() || !is_stepped_over(&record) {
                        let on = record.switches == 1;
                        pairs.extend(first.filter(|_| on).map(|first| [first, step]));
                        first = on.then_some(step);
                    }
                }
                let found = |begins: fn(u16) -> bool| {
                    let mut from = 0;
                    let next = from_fn(|| {
                        let (steps, _) = line.next_pair(&records, from, begins, Some)?;
                        from = steps[0] + 1;
                        Some(steps)
                    });
                    next.collect::<Vec<_>>()
                };
                assert_eq!(found(|_| true), pairs);
                // Those that begin with a mark, without the others.
                pairs.retain(|pair| records[line.place(pair[0])].is_mark());
                assert_eq!(found(|glyph| glyph % 3 == 1), pairs);
            }
        }
    }

    #[test]
    fn pairs_are_counted_from_the_left_end_in_text_to_the_left_too() {
        let [alf, bet, gaml, he] = ['\u{10900}', '\u{10901}', '\u{10902}', '\u{10904}'];
        let list = rows(&[
            (bet, alf, 25),
            (alf, gaml, 60),
            (he, alf, 40),
            (gaml, bet, -5),
        ]);
        let font = with(listed(&[(HORIZONTAL, list)]), vec![classes(&[(he, 3)])]);
        let three = "\u{10900}\u{10901}\u{10902}";
        let cases = [
            (three, "", "gaml=2+977#1|bet=1@-2,0+980#1|alf=0@13,0+973"),
            ("\u{10900}\u{10904}", "", "he=1+0#1|alf=0@20,0+980"),
            ("\u{10904}\u{10900}", "", "alf=1+960|he=0+0"),
            (
                "\u{10900}\u{10904}\u{10901}",
                "",
                "bet=2+982#1|he=1+0#1|alf=0@13,0+973",
            ),
            ("\u{10902}\u{10900}", "", "alf=1+990#1|gaml=0@30,0+1010"),
            (three, "101", "gaml=2+980|bet=1+970|alf=0+960"),
        ];
        check(&font, &cases);
    }

    #[test]
    fn subtables_add_up_but_for_those_that_do_not_apply() {
        let ab = |value| rows(&[('a', 'b', value)]);
        let stage = font(&[
            (HORIZONTAL, plain()),
            (HORIZONTAL, ab(1)),
            (3, ab(7)),
            (9, ab(31)),
            (0, ab(1000)),
        ]);
        check(&stage, &[("ab", "", "a=0+578|b=1@71,0+591#1")]);
        // The bits of Apple's header for variations and for vertical text.
        let subtables = [(0, 0, plain()), (0x20, 0, ab(1000)), (0x80, 0, ab(7))];
        check(
            &kerned(table(true, &subtables)),
            &[("ab", "", "a=0+560|b=1@50,0+570#1")],
        );
        // Format 2, between glyphs 1 and 2.
        let stage = kerned(table(false, &[(HORIZONTAL, 2, by_class(26, 0))]));
        let cases = [
            ("ab", "", "a=0+535|b=1@25,0+545#1"),
            ("aa", "", "a=0+510|a=1+510"),
        ];
        check(&stage, &cases);
        // Marks beside a kerned base keep to the width that the font gives it.
        let cases = [("a\u{301}b", "", "a=0+535|acute=0@-715,562+0|b=2@25,0+545#1")];
        check(&stage, &cases);
    }

    #[test]
    fn a_shift_across_the_line_carries_on() {
        let both = listed(&[(HORIZONTAL, plain()), (ACROSS, rows(&[('a', 'b', 33)]))]);
        check(
            &kerned(both.clone()),
            &[("abc", "", "a=0+560|b=1@50,33+567#1|c=2@-2,33+528#1")],
        );
        // With `GPOS` it doesn't apply.
        check(
            &with(both, vec![positions()]),
            &[("abc", "", "a=0+560|b=1@50,0+567#1|c=2@-2,0+528#1")],
        );

        let first = rows(&[('a', 'b', 100), ('b', 'c', 30), ('c', 'd', -0x8000)]);
        let cases = [
            (
                "abecde",
                "",
                "a=0+510|b=1@0,100+520#1|e=2@0,100+550#1|c=3@0,100+530#1|d=4+540#1|e=5+550#1",
            ),
            ("eacb", "", "e=0+550|a=1+510|c=2+530|b=3+520"),
            // A return alone flags only its pair, and marks keep their advance.
            ("cd\u{301}", "", "c=0+530|d=1+540#1|acute=1+0#1"),
        ];
        check(&font(&[(ACROSS, first.clone())]), &cases);
        let list = rows(&[
            ('\u{10901}', '\u{10900}', 100),
            ('\u{10902}', '\u{10901}', 30),
        ]);
        let cases = [(
            "\u{10900}\u{10901}\u{10902}",
            "",
            "gaml=2+980#1|bet=1@0,30+970#1|alf=0@0,130+960",
        )];
        check(&font(&[(ACROSS, list)]), &cases);

        // A later subtable has the last word on a pair.
        let second = rows(&[('a', 'b', 50), ('c', 'd', 20)]);
        let cases = [
            ("abc", "", "a=0+510|b=1@0,50+520#1|c=2@0,80+530#1"),
            (
                "abcde",
                "",
                "a=0+510|b=1@0,50+520#1|c=2@0,80+530#1|d=3@0,20+540#1|e=4@0,20+550#1",
            ),
        ];
        check(&font(&[(ACROSS, first), (ACROSS, second)]), &cases);
        // Along the line it is a value as others are.
        let stage = font(&[(HORIZONTAL, rows(&[('a', 'b', -0x8000)]))]);
        check(&stage, &[("ab", "", "a=0+-15874|b=1@-16384,0+-15864#1")]);
    }

    #[test]
    fn a_subtable_with_a_fault_leaves_the_others() {
        let mut faulty = plain();
        // The number of its pairs.
        faulty[1] = 200;
        let list = [plain(), faulty.clone(), plain()].map(|rows| (HORIZONTAL, rows));
        check(&font(&list), &[("ab", "", "a=0+610|b=1@100,0+620#1")]);
        // One across the line doesn't count either: the mark has a place.
        let list = [(HORIZONTAL, plain()), (ACROSS, faulty)];
        let cases = [("a\u{301}b", "", "a=0+560|acute=0@-740,562+0|b=2@50,0+570#1")];
        check(&font(&list), &cases);
    }

    #[test]
    fn many_subtables_spend_the_work() {
        let stage = font(&vec![(HORIZONTAL, rows(&[('a', 'b', 2)])); 3000]);
        assert_eq!(shaped(&stage, "ab", &[]), "a=0+3510|b=1@3000,0+3520#1");
        let work = Work::of_run(2);
        work.pass(work.left() - 16 * 8_999 - 1);
        assert_eq!(
            shaped_within(&stage, "ab", &[], &work, |_| ()),
            "a=0+510|b=1+520"
        );
        assert!(work.spent());
    }
}
