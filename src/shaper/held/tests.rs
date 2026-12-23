//! Random small fonts, shaped with and without what a box holds.

use super::*;
use crate::face::FaceInstance;
use crate::shader::interpret::Random;
use crate::shaper::boxes::{font, glyph, tables};
use crate::shaper::check::tests::{Part, join, table};
use crate::shaper::read::read;
use crate::shaper::run::{BYTES, close, lookups};
use crate::shaper::work::Work;
use crate::shaper::*;
use crate::tables::layout::tests::{classes2, coverage1, coverage2};

/// What the rules of a font are about: letters, marks, and a character that is
/// hidden.
const USED: [char; 8] = ['a', 'b', 'c', 'd', 'e', '\u{301}', '\u{323}', '\u{200D}'];

/// Makes the parts of a font by chance.
struct Maker {
    random: Random,
    /// How many lookups each table has.
    lookups: usize,
    /// Whether some of `GPOS` join glyphs. None of its sums are added then.
    joins: bool,
    /// Of how many characters one is hidden, about.
    hidden: usize,
}

impl Maker {
    /// For font `number`.
    fn new(number: u64) -> Maker {
        let random = Random((number + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut make = Maker {
            random,
            lookups: 0,
            joins: false,
            hidden: 0,
        };
        make.joins = make.one_in(3);
        make.hidden = make.one_of(&[2, 4, 8]);
        // With many, the entries take more than one word.
        make.lookups = if make.one_in(8) {
            40
        } else {
            3 + make.below(6)
        };
        make
    }

    fn below(&mut self, end: usize) -> usize {
        self.random.below(end as u64) as usize
    }

    fn one_in(&mut self, times: usize) -> bool {
        self.below(times) == 0
    }

    fn one_of<T: Clone>(&mut self, things: &[T]) -> T {
        things[self.below(things.len())].clone()
    }

    fn glyph(&mut self) -> u16 {
        if self.one_in(24) {
            return self.one_of(&[END, UNSEEN]);
        }
        if self.one_in(3 * self.hidden) {
            return glyph('\u{200D}');
        }
        // Most often a letter.
        let most = self.one_of(&[3, 5, 5, 8]);
        glyph(USED[self.below(most)])
    }

    fn glyphs(&mut self, most: usize) -> Vec<u16> {
        (0..self.below(most + 1)).map(|_| self.glyph()).collect()
    }

    /// One or more different ones in order.
    fn different(&mut self) -> Vec<u16> {
        let mut glyphs = self.glyphs(4);
        glyphs.push(self.glyph());
        glyphs.sort();
        glyphs.dedup();
        glyphs
    }

    fn coverage(&mut self, glyphs: &[u16]) -> Vec<u8> {
        let ranges = (0..).zip(glyphs).map(|(index, &its)| (its, its, index));
        match self.one_in(2) {
            true => coverage1(glyphs),
            false => coverage2(&ranges.collect::<Vec<_>>()),
        }
    }

    fn any_coverage(&mut self) -> Vec<u8> {
        let glyphs = self.different();
        self.coverage(&glyphs)
    }

    /// Classes up to 2.
    fn classes(&mut self) -> Vec<u8> {
        let mut used = USED.map(glyph);
        used.sort();
        classes2(&used.map(|its| (its, its, self.below(3) as u16)))
    }

    /// The numbers of a rule: how many there are first, less `less`.
    fn counted(&self, numbers: &[u16]) -> Vec<Part> {
        let count = Part::from(numbers.len() as u16);
        let numbers = numbers.iter().map(|&number| Part::from(number));
        [count].into_iter().chain(numbers).collect()
    }

    /// The records of a context.
    fn records(&mut self) -> Vec<[u16; 2]> {
        let one = |make: &mut Maker| [make.below(3) as u16, make.below(make.lookups) as u16];
        (0..self.below(3)).map(|_| one(self)).collect()
    }

    /// A rule of format 1 or 2, by glyphs or by classes.
    fn rule(&mut self, chained: bool, by_class: bool) -> Vec<u8> {
        let side = |make: &mut Maker, most| match by_class {
            false => make.glyphs(most),
            true => (0..make.below(most + 1))
                .map(|_| make.below(3) as u16)
                .collect(),
        };
        let (input, records) = (side(self, 2), self.records());
        let count = Part::from(records.len() as u16);
        let mut parts = Vec::new();
        if chained {
            let around = [side(self, 1), side(self, 1)];
            parts.extend(self.counted(&around[0]));
            parts.push(Part::from(input.len() as u16 + 1));
            parts.extend(input.into_iter().map(Part::from));
            parts.extend(self.counted(&around[1]));
            parts.push(count);
        } else {
            parts.extend([Part::from(input.len() as u16 + 1), count]);
            parts.extend(input.into_iter().map(Part::from));
        }
        parts.extend(records.into_iter().flatten().map(Part::from));
        join(parts)
    }

    fn list(&mut self, count: usize, mut one: impl FnMut(&mut Maker) -> Part) -> Vec<Part> {
        let count_part = Part::from(count as u16);
        let parts = (0..count).map(|_| one(self));
        [count_part]
            .into_iter()
            .chain(parts.collect::<Vec<_>>())
            .collect()
    }

    fn context(&mut self, chained: bool) -> Vec<u8> {
        let glyphs = self.different();
        let covered = Part::from(self.coverage(&glyphs));
        let format = 1 + self.below(3) as u16;
        let mut parts = vec![Part::from(format)];
        if format == 3 {
            let coverages = |make: &mut Maker, most: usize, least: usize| {
                let count = least + make.below(most);
                make.list(count, |make| Part::from(make.any_coverage()))
            };
            let mut input = coverages(self, 3, 0);
            input[0] = Part::from(input.len() as u16);
            input.insert(1, covered);
            let records = self.records();
            let count = Part::from(records.len() as u16);
            if chained {
                parts.extend(coverages(self, 2, 0));
                parts.extend(input);
                parts.extend(coverages(self, 2, 0));
                parts.push(count);
            } else {
                input.insert(1, count);
                parts.extend(input);
            }
            parts.extend(records.into_iter().flatten().map(Part::from));
            return join(parts);
        }
        let by_class = format == 2;
        let sets = if by_class { 3 } else { glyphs.len() };
        parts.push(covered);
        for _ in 0..if by_class {
            1 + 2 * usize::from(chained)
        } else {
            0
        } {
            parts.push(Part::from(self.classes()));
        }
        parts.extend(self.list(sets, |make| {
            let count = make.below(3);
            Part::from(join(
                make.list(count, |make| Part::from(make.rule(chained, by_class))),
            ))
        }));
        join(parts)
    }

    /// A subtable of `GSUB`.
    fn substitution(&mut self, kind: u16) -> Vec<u8> {
        if kind == 5 || kind == 6 {
            return self.context(kind == 6);
        }
        let glyphs = self.different();
        let covered = self.coverage(&glyphs);
        let mut parts = vec![Part::from(1), Part::from(covered)];
        match kind {
            1 if self.one_in(2) => parts.push(Part::from(self.one_of(&[0, 1, 2]))),
            1 => {
                parts[0] = Part::from(2);
                parts.extend(self.list(glyphs.len(), |make| Part::from(make.glyph())));
            }
            8 => {
                for _ in 0..2 {
                    let count = self.below(3);
                    parts.extend(self.list(count, |make| Part::from(make.any_coverage())));
                }
                parts.extend(self.list(glyphs.len(), |make| Part::from(make.glyph())));
            }
            _ => parts.extend(self.list(glyphs.len(), |make| {
                let count = make.below(if kind == 2 { 4 } else { 3 });
                Part::from(join(make.list(count, |make| match kind {
                    2 | 3 => Part::from(make.glyph()),
                    _ => {
                        let (becomes, others) = (make.glyph(), make.glyphs(2));
                        let mut parts = vec![Part::from(becomes)];
                        parts.push(Part::from(others.len() as u16 + 1));
                        parts.extend(others.into_iter().map(Part::from));
                        Part::from(join(parts))
                    }
                })))
            })),
        }
        join(parts)
    }

    /// A value with these fields. A device table asks for a size.
    fn value(&mut self, fields: u16) -> Vec<Part> {
        let field = |bit: u16| match fields >> bit & 1 {
            0 => None,
            _ if bit == 6 && self.one_in(2) => Some(Part::from(table![9, 12, 1, 0x5555])),
            _ if bit == 6 => Some(Part::from(0)),
            _ => Some(Part::from(self.one_of(&[0, 0, 10, 65_526, 300, 32_000]))),
        };
        (0..8).filter_map(field).collect()
    }

    fn anchor(&mut self) -> Part {
        match self.one_in(5) {
            true => Part::from(0),
            false => Part::from(table![1, self.below(300) as u16, self.below(300) as u16]),
        }
    }

    /// A subtable of `GPOS`.
    fn position(&mut self, kind: u16) -> Vec<u8> {
        if kind >= 7 {
            return self.context(kind == 8);
        }
        let glyphs = self.different();
        let covered = Part::from(self.coverage(&glyphs));
        let mut parts = vec![Part::from(1), covered];
        let fields = self.one_of(&[4, 4, 4, 5, 0x44, 0]);
        match kind {
            1 => {
                parts.push(Part::from(fields));
                if self.one_in(2) {
                    parts.extend(self.value(fields));
                } else {
                    parts[0] = Part::from(2);
                    parts.push(Part::from(glyphs.len() as u16));
                    glyphs.iter().for_each(|_| parts.extend(self.value(fields)));
                }
            }
            2 => {
                let second = self.one_of(&[0, 0, 0, 4]);
                parts.extend([fields, second].map(Part::from));
                if self.one_in(2) {
                    parts.extend(self.list(glyphs.len(), |make| {
                        let seconds = make.different();
                        let mut pairs = vec![Part::from(seconds.len() as u16)];
                        for glyph in seconds {
                            pairs.push(Part::from(glyph));
                            pairs.extend(make.value(fields));
                            pairs.extend(make.value(second));
                        }
                        Part::from(join(pairs))
                    }));
                } else {
                    parts[0] = Part::from(2);
                    let classes = [self.classes(), self.classes()];
                    parts.extend(classes.map(Part::from));
                    parts.extend([3, 3].map(Part::from));
                    for _ in 0..9 {
                        parts.extend(self.value(fields));
                        parts.extend(self.value(second));
                    }
                }
            }
            3 => {
                parts.push(Part::from(glyphs.len() as u16));
                (0..2 * glyphs.len()).for_each(|_| parts.push(self.anchor()));
            }
            _ => {
                let seats = self.different();
                parts.push(Part::from(self.coverage(&seats)));
                parts.push(Part::from(2));
                let marks = self.list(glyphs.len(), |make| Part::from(make.below(2) as u16));
                let mut with_anchors = Vec::new();
                for (number, part) in marks.into_iter().enumerate() {
                    with_anchors.push(part);
                    if number > 0 {
                        with_anchors.push(self.anchor());
                    }
                }
                parts.push(Part::from(join(with_anchors)));
                let row = |make: &mut Maker| [make.anchor(), make.anchor()];
                let mut on = vec![Part::from(seats.len() as u16)];
                for _ in seats {
                    if kind == 5 {
                        let mut letters = vec![Part::from(2)];
                        letters.extend((0..2).flat_map(|_| row(self)));
                        on.push(Part::from(join(letters)));
                    } else {
                        on.extend(row(self));
                    }
                }
                parts.push(Part::from(join(on)));
            }
        }
        join(parts)
    }

    /// `GSUB` or `GPOS`, each lookup in one or two of the features `tags`, which
    /// stand in order.
    fn layout(&mut self, positions: bool, tags: &[&[u8; 4]]) -> Vec<u8> {
        let lookups = self.list(self.lookups, |make| {
            let kind = match positions {
                false => make.one_of(&[1, 2, 3, 4, 4, 5, 6, 6, 8]),
                true if make.joins => make.one_of(&[1, 2, 3, 3, 4, 5, 6, 7, 8]),
                true => make.one_of(&[1, 2, 2, 2, 4, 5, 6, 7, 8]),
            };
            let flags = [0, 0, 0, 0, 1, 2, 4, 8, 8, 0x100, 0x200, 0x10, 0x18];
            let extended = make.one_in(6);
            let own = if extended {
                7 + 2 * u16::from(positions)
            } else {
                kind
            };
            let mut parts = vec![Part::from(own), Part::from(make.one_of(&flags))];
            let count = 1 + make.below(2);
            parts.extend(make.list(count, |make| {
                let subtable = match positions {
                    false => make.substitution(kind),
                    true => make.position(kind),
                };
                Part::from(match extended {
                    true => table![1, kind, Part::Far(subtable)],
                    false => subtable,
                })
            }));
            // The number of a mark set, which stands there with any flags.
            parts.push(Part::from(make.below(2) as u16));
            Part::from(join(parts))
        });
        let mut named = vec![Vec::new(); tags.len()];
        for lookup in 0..self.lookups as u16 {
            for _ in 0..1 + self.below(2) {
                named[self.below(tags.len())].push(lookup);
            }
        }
        let mut features = vec![Part::from(tags.len() as u16)];
        for (tag, mut lookups) in tags.iter().zip(named) {
            lookups.dedup();
            let mut feature = vec![Part::from(0)];
            feature.extend(self.counted(&lookups));
            features.extend([Part::from(*tag), Part::from(join(feature))]);
        }
        let all: Vec<u16> = (0..tags.len() as u16).collect();
        let mut system = vec![Part::from(0), Part::from(0xFFFF)];
        system.extend(self.counted(&all));
        let script = table![join(system), 0];
        table![
            1,
            0,
            table![1, b"DFLT", script],
            join(features),
            join(lookups)
        ]
    }

    /// `GDEF`, with classes of glyphs or without.
    fn definitions(&mut self) -> Vec<u8> {
        let by_class = USED.map(|its| (glyph(its), 1 + u16::from(its as u32 > 0x7F) * 2));
        let mut classes = by_class.to_vec();
        // Some are ligatures, a hidden character none of all, and few a mark
        // where nobody looks for one.
        classes[3].1 = 2;
        classes[7].1 = self.below(4) as u16;
        if self.one_in(4) {
            classes[1].1 = 3;
        }
        classes.sort();
        let classes: Vec<_> = classes.iter().map(|its| (its.0, its.0, its.1)).collect();
        let classes = match self.one_in(4) {
            true => Part::from(0),
            false => Part::from(classes2(&classes)),
        };
        let sets = [self.any_coverage(), self.any_coverage()].map(Part::Far);
        let [first, second] = sets;
        table![
            1,
            2,
            classes,
            0,
            0,
            self.classes(),
            table![1, 2, first, second]
        ]
    }

    fn font(&mut self) -> FaceInstance {
        let mut all = tables(&[]);
        all.push((
            b"GSUB",
            self.layout(false, &[b"aalt", b"calt", b"ccmp", b"ss01"]),
        ));
        all.push((b"GPOS", self.layout(true, &[b"kern", b"mark", b"ss02"])));
        if !self.one_in(4) {
            all.push((b"GDEF", self.definitions()));
        }
        font(all)
    }

    fn text(&mut self) -> String {
        let length = 1 + self.below(12);
        let mut one = || match self.one_in(self.hidden) {
            true => self.one_of(&['\u{200C}', '\u{34F}', '\u{200D}', '\u{200D}']),
            false => {
                let most = self.one_of(&[2, 3, 5, 7]);
                USED[self.below(most)]
            }
        };
        (0..length).map(|_| one()).collect()
    }
}

/// Puts the first glyph of each syllable of the stretch behind the others, and
/// a dotted circle before a syllable that then begins with a mark.
fn rearrange(job: &mut Job) {
    let mut start = job.row.stretch().start;
    while start < job.row.stretch().end {
        let own = |place: &Place| job.row[*place].syllable == job.row[start].syllable;
        let mut end = start + (start..job.row.stretch().end).take_while(own).count();
        job.row.rotate(start..end, 1);
        if job.row[start].is_mark() && job.row.insert_circle(start, start, glyph('b')) {
            end += 1;
        }
        start = end;
    }
}

/// Turns a switch on at every glyph `a` and off at others.
fn switch(job: &mut Job) {
    for place in job.row.stretch() {
        let on = job.row[place].glyph == glyph('a');
        job.row.switch(place, LAST, if on { LAST } else { 0 });
    }
}

/// The switch that no caller's feature gets here.
const LAST: u32 = 1 << 31;

/// Gives `recipe` what those of scripts with syllables have. The first `some`
/// entries stay as they are.
fn with_syllables(make: &mut Maker, recipe: &mut Recipe) {
    let first = make.below(usize::from(recipe.placing) + 1);
    let end = first + make.below(usize::from(recipe.placing) - first + 1);
    for entry in &mut recipe.entries[first..end] {
        entry.inside = true;
        entry.switches |= make.one_of(&[0, LAST]);
    }
    if make.one_in(2) {
        recipe.units = first as u16..end as u16;
    }
    for number in 0..=recipe.placing {
        if make.one_in(3) {
            recipe
                .steps
                .push((number, make.one_of(&[rearrange as Step, switch])));
        }
    }
}

/// What most runs of these texts don't come near.
const ENOUGH: usize = 30_000;

/// The glyphs of a run and the work that it leaves, or `None` if it spends the
/// `work` that it has.
fn shaped(
    font: &FaceInstance,
    recipe: &'static Recipe,
    (text, size): &(String, u16),
    features: &[Feature],
    held: &mut Option<Box<Held>>,
    work: usize,
) -> Option<(Vec<ShapedGlyph>, u64)> {
    let run = run(text, *size, recipe.shaped);
    let left = work;
    let work = Work::of_run(text.len());
    work.charge(work.left() as usize / 16 - left);
    let glyphs = font
        .face()
        .shaping()
        .with_job(font, &run, features, &work, |job| {
            (job.recipe, job.held) = (recipe, held.take());
            read(job);
            for start in (0..job.row.len()).step_by(3) {
                let end = job.row.len().min(start + 3);
                job.row.set_syllable(start..end, (start / 3) as u8, 1);
            }
            lookups(job);
            *held = job.held.take();
            close(job)
        });
    (!work.spent()).then(|| (glyphs, work.left()))
}

fn run(text: &str, size: u16, direction: Direction) -> Run<'_> {
    let script = match direction {
        Direction::LeftToRight => Script::Latin,
        Direction::RightToLeft => Script::Phoenician,
    };
    let range = 0..text.len();
    Run {
        text,
        range,
        script,
        language: "",
        direction,
        size,
    }
}

/// Shapes texts in font `number` with a box in each state that one can be in,
/// and compares with what comes out without any, and with what that spends. How
/// many came out.
fn compare(number: u64) -> usize {
    let mut make = Maker::new(number);
    let font = make.font();
    let direction = make.one_of(&[Direction::LeftToRight, Direction::RightToLeft]);
    let mut features = vec![Feature {
        range: make.one_of(&[None, None, Some(1..5)]),
        ..Feature::new(b"ss02", 1)
    }];
    features.push(Feature {
        range: make.one_of(&[None, Some(1..4)]),
        ..Feature::new(b"ss01", 1)
    });
    features.push(Feature {
        range: make.one_of(&[None, Some(2..9)]),
        ..Feature::new(b"aalt", 2)
    });
    let mut recipe = None;
    let work = Work::of_run(1);
    font.face()
        .shaping()
        .with_job(&font, &run("a", 0, direction), &features, &work, |job| {
            recipe = Some(job.recipe.clone());
        });
    let mut recipe = recipe.expect("a recipe");
    if make.one_in(2) {
        with_syllables(&mut make, &mut recipe);
    }
    // A job borrows its recipe for longer than a test can.
    let recipe: &'static Recipe = Box::leak(Box::new(recipe));
    let texts: Vec<_> = (0..TEXTS)
        .map(|_| (make.text(), make.one_of(&[0, 0, 10])))
        .collect();
    let expected = texts
        .iter()
        .map(|text| shaped(&font, recipe, text, &features, &mut None, ENOUGH));
    let expected: Vec<_> = expected.collect();
    let fresh = |most| Some(Held::new(recipe, most).into());
    let mut used = fresh(usize::MAX);
    let mut forgetful = fresh(usize::MAX);
    let mut crowded = fresh(make.below(3000));
    let forward = 0..texts.len();
    for (round, at) in forward.clone().chain(forward.rev()).enumerate() {
        for (state, held) in [
            ("fresh", &mut fresh(usize::MAX)),
            ("full", &mut fresh(0)),
            ("used", &mut used),
            ("crowded", &mut crowded),
            ("forgetful", &mut forgetful),
        ] {
            let found = shaped(&font, recipe, &texts[at], &features, held, ENOUGH);
            if let Some((glyphs, left)) = &expected[at] {
                let case = format!(
                    "font {number}, text {at} {:?}, round {round}, {state}",
                    texts[at]
                );
                let (found, more) = found.expect(&case);
                assert_eq!(&found, glyphs, "{case}");
                assert!(more >= *left, "{case}: {left} left without, {more} with it");
            }
        }
        let held = forgetful.as_mut().expect("a box");
        held.pairs.forget(|| make.one_in(2));
        held.idle
            .iter_mut()
            .for_each(|bits| *bits &= make.random.next());
        // What fails for want of work teaches nothing.
        let work = make.below(500);
        shaped(
            &font,
            recipe,
            &make.one_of(&texts),
            &features,
            &mut used,
            work,
        );
    }
    expected.iter().flatten().count()
}

const TEXTS: usize = 8;

#[test]
fn what_a_box_holds_changes_nothing() {
    let fonts =
        std::env::var("FAETYPE_TEST_FONTS").map_or(100, |fonts| fonts.parse().expect("a number"));
    let came_out: usize = (0..fonts).map(compare).sum();
    assert!(
        came_out > fonts as usize * TEXTS * 9 / 10,
        "too many runs spend their work: {came_out}"
    );
}

#[test]
fn a_sum_that_would_hide_what_was_added_is_not_kept() {
    let pair = |sum| Pair { set: 1, sum };
    for (sum, more, both) in [
        (0, 0, Some(0)),
        (0, 10, Some(10)),
        (10, 0, Some(10)),
        (10, -20, Some(-10)),
        (10, -10, None),
        (i16::MAX, 1, None),
    ] {
        assert_eq!(pair(sum).plus(more), both, "{sum} and {more}");
    }
}

#[test]
fn threads_that_open_a_face_together_get_the_same() {
    for number in 0..10 {
        let mut make = Maker::new(number);
        let texts: Vec<String> = (0..30).map(|_| make.text()).collect();
        let shaped = |font: &FaceInstance, at: usize| {
            shape(font, &run(&texts[at], 0, Direction::LeftToRight), &[])
        };
        let [alone, shared] = [(); 2].map(|()| Maker::new(number).font());
        let expected: Vec<_> = (0..texts.len()).map(|at| shaped(&alone, at)).collect();
        std::thread::scope(|scope| {
            for start in 0..4 {
                let (shared, expected, shaped) = (&shared, &expected, &shaped);
                scope.spawn(move || {
                    for at in (start * 7..).take(2 * expected.len()) {
                        let at = at % expected.len();
                        assert_eq!(shaped(shared, at), expected[at], "font {number}, text {at}");
                    }
                });
            }
        });
    }
}

#[test]
fn a_face_lets_go_of_what_was_longest_unused() {
    let font = Maker::new(0).font();
    let kept = font.face().shaping();
    // Puts at least so many bytes into the box of a request, and says how many
    // were there.
    let fill = |request: u32, bytes: usize| {
        let (features, work) = ([Feature::new(b"ss01", request)], Work::of_run(1));
        let run = run("a", 0, Direction::LeftToRight);
        kept.with_job(&font, &run, &features, &work, |job| {
            let new = || Held::new(job.recipe, BYTES).into();
            let held = job.held.get_or_insert_with(new);
            let before = held.bytes();
            let mut keys = 1..;
            while held.bytes() < bytes {
                held.pairs.put(keys.next().expect("a key"), 0);
            }
            before
        })
    };
    for request in 1..=12 {
        assert!(fill(request, BYTES / 5) < 1000);
        assert!((BYTES / 5..=BYTES).contains(&kept.bytes()));
    }
    assert!(fill(12, 0) >= BYTES / 5);
    assert!(fill(1, 0) < 1000);
}
