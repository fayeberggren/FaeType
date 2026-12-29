use std::borrow::Cow;
use std::fs;
use std::sync::Arc;

use super::*;
use crate::face::tests::{gvar, moving, wght_fvar};
use crate::face::{Face, FaceInstance, Scratch};
use crate::shader::interpret::Random;
use crate::shape::boxes::{font, glyph, shaped_with, tables};
use crate::shape::read::read;
use crate::shape::rules::tests::try_first;
use crate::shape::tests::recipe;
use crate::shape::{Checked, Feature, Recipe, Record, Run, hidden, shape};
use crate::tables::Tag;
use crate::tables::layout::glyph_class;
use crate::test_data::not_run;
use crate::test_fonts::bundled;
use crate::unicode::props::{Script, get};

/// At home in a ligature, at a letter.
fn at_letter(ligature: u16, letter: u8) -> Home {
    Home {
        ligature,
        letter,
        letters: 0,
    }
}

/// Ligature 1, of four letters.
const LIGATURE: Home = Home {
    ligature: 1,
    letter: 0,
    letters: 4,
};

#[test]
fn a_mark_takes_the_row_of_its_letter_or_the_last_one() {
    let none = Home::default();
    for (rows, mark, seat, row) in [
        (3, at_letter(1, 1), LIGATURE, Some(0)),
        (3, at_letter(1, 2), LIGATURE, Some(1)),
        (3, at_letter(1, 4), LIGATURE, Some(2)),
        (3, at_letter(2, 1), LIGATURE, Some(2)),
        (3, none, LIGATURE, Some(2)),
        (3, none, none, Some(2)),
        // A seat that is itself at home, beside the mark or not.
        (3, at_letter(1, 1), at_letter(1, 2), Some(0)),
        (3, at_letter(1, 1), at_letter(2, 2), Some(2)),
        (0, at_letter(1, 1), LIGATURE, None),
    ] {
        assert_eq!(letter_row(rows, [mark, seat]), row, "{mark:?} {seat:?}");
    }
}

#[test]
fn a_mark_goes_on_one_that_belongs_with_it() {
    let none = Home::default();
    let (first, second) = (at_letter(1, 1), at_letter(1, 2));
    for (a, b, together) in [
        (none, none, true),
        (first, first, true),
        (first, second, false),
        (first, at_letter(2, 1), false),
        (first, none, false),
        // Pieces of one glyph.
        (at_letter(0, 1), at_letter(0, 2), true),
        // One of them is itself a ligature.
        (LIGATURE, none, true),
        (LIGATURE, second, false),
        (LIGATURE, at_letter(2, 1), true),
    ] {
        for (a, b) in [(a, b), (b, a)] {
            assert_eq!(belong_together(a, b), together, "{a:?} {b:?}");
        }
    }
}

#[test]
fn a_try_reports_what_it_saw_and_added() {
    use Saw::{First, More, Next};
    let folder = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/shaping/engine/");
    // The first lookup of the feature at the first glyph; ' ' is a ZWNJ.
    for (file, feature, size, text, tried, sized) in [
        ("adjust", "ss03", 0, "a", (true, First, 1, 60), false),
        // It moves the glyph too.
        ("adjust", "ss01", 0, "a", (true, First, 1, 0), false),
        // No value for the glyph, and no coverage.
        ("adjust", "ss05", 0, "b", (false, First, 1, 0), false),
        ("adjust", "ss05", 0, "z", (false, First, 1, 0), false),
        // A device table marks the job as asking for a size, so that what the
        // run learns is kept for that size alone.
        ("adjust", "ss02", 0, "a", (true, First, 1, 100), true),
        ("adjust", "ss02", 10, "a", (true, First, 1, 200), true),
        ("adjust", "ss02", 40, "a", (true, First, 1, 100), true),
        ("device-from-0", "ss01", 0, "a", (false, First, 1, 0), true),
        ("device-from-0", "ss01", 3, "a", (true, First, 1, 333), true),
        ("device-from-0", "ss02", 0, "ab", (false, Next, 1, 0), true),
        ("device-from-0", "ss02", 3, "ab", (true, Next, 1, 333), true),
        // One of variations holds for all sizes.
        ("round-advance", "calt", 9, "a", (true, First, 1, 1), false),
        ("pair-stop", "ss01", 0, "ac", (true, Next, 1, 60), false),
        ("pair-stop", "ss01", 0, "ab", (false, Next, 1, 0), false),
        ("pair-stop", "ss01", 0, "az", (false, Next, 1, 0), false),
        ("pair-stop", "ss01", 0, "a", (false, Next, 1, 0), false),
        ("pair-stop", "ss01", 0, "z", (false, First, 1, 0), false),
        // Nothing begins a pair that was stepped over.
        (
            "pair-hidden-first",
            "ss01",
            0,
            "a b",
            (true, More, 2, 0),
            false,
        ),
        (
            "pair-hidden-first",
            "ss01",
            0,
            "a ",
            (false, More, 1, 0),
            false,
        ),
        // With a second value.
        ("pair-second", "ss02", 0, "aa", (true, Next, 2, 0), false),
    ] {
        let data = fs::read(format!("{folder}fonts/{file}.ttf")).expect("the font of a case");
        let instance = instance(data, 0.5);
        let text = text.replace(' ', "\u{200C}");
        let run = Run {
            size,
            ..run(&text, Direction::LeftToRight)
        };
        let features = [Feature::new(feature.as_bytes().try_into().unwrap(), 1)];
        let (kept, work) = (instance.face().shaping(), Work::of_run(2));
        let (found, asked_size) = kept.with_job(&instance, &run, &features, &work, |job| {
            read(job);
            place(job);
            job.entry = job.recipe.placing;
            let lookup = job.recipe.entries[usize::from(job.entry)].lookup;
            (try_first(job, lookup), job.sized.get())
        });
        let found = (found.matched, found.saw, found.on, found.sum);
        assert_eq!(
            (found, asked_size),
            (tried, sized),
            "{file} {feature} {size} {text:?}"
        );
    }
}

/// The advance and the offset along the line of a base, a mark and a hidden
/// mark, whose advances are 510, 630 and 630 and grow by 7 in between.
fn placed(recipe: &Recipe) -> Vec<(i32, i32)> {
    let instance = FaceInstance::new(bundled()[2].clone(), &[]);
    let run = Run {
        text: "",
        range: 0..0,
        script: Script::Latin,
        language: "",
        direction: recipe.shaped,
        size: 0,
    };
    let (checked, work, mut scratch) = (Checked::default(), Work::of_run(3), Scratch::default());
    let mut job = Job::new(&instance, &run, &[], &checked, recipe, &work, &mut scratch);
    let (base, mark) = (glyph_class::BASE as u8, glyph_class::MARK as u8);
    for (class, advance, hidden) in [(base, 510, 0), (mark, 630, 0), (mark, 630, hidden::OTHER)] {
        job.row.push(Record {
            class,
            advance,
            hidden,
            ..Record::default()
        });
    }
    place(&mut job);
    for glyph in &mut job.placed {
        glyph.x_advance += 7;
    }
    settle(&mut job);
    let one = |glyph: &ShapedGlyph| (glyph.x_advance, glyph.x_offset);
    job.placed.iter().map(one).collect()
}

#[test]
fn marks_lose_their_advances_when_the_shaper_says() {
    use Direction::{LeftToRight as Ltr, RightToLeft as Rtl};
    use Shaper::*;
    let (gpos, kern, beside, morx) = (0, 1, 2, 3);
    for (shaper, by, shaped, mark) in [
        (Default, gpos, Ltr, (0, 0)),
        (Default, kern, Ltr, (0, 0)),
        (Default, beside, Ltr, (0, -637)),
        (Default, beside, Rtl, (0, 0)),
        (Default, morx, Ltr, (0, 0)),
        (Arabic, gpos, Rtl, (0, 0)),
        (Arabic, beside, Rtl, (0, 0)),
        (Arabic, morx, Rtl, (637, 0)),
        (Hebrew, gpos, Rtl, (0, 0)),
        (Hebrew, morx, Rtl, (637, 0)),
        (Thai, gpos, Ltr, (0, 0)),
        (Thai, kern, Ltr, (0, -637)),
        (Thai, morx, Ltr, (637, 0)),
        (Myanmar, gpos, Ltr, (7, 0)),
        (Myanmar, kern, Ltr, (7, -630)),
        (Universal, gpos, Ltr, (7, 0)),
        (Universal, beside, Ltr, (7, -630)),
        (Universal, beside, Rtl, (7, 0)),
        (Universal, morx, Ltr, (637, 0)),
        (Hangul, gpos, Ltr, (637, 0)),
        (Indic, gpos, Ltr, (637, 0)),
        (Khmer, kern, Ltr, (637, 0)),
    ] {
        let found = placed(&Recipe {
            shaper,
            shaped,
            gpos: by == gpos,
            kern: by == kern,
            beside: by == beside,
            morx: by == morx,
            ..recipe()
        });
        let expected = [(517, 0), mark, (0, 0)];
        assert_eq!(found, expected, "{shaper:?} {by} {shaped:?}");
    }
}

/// [`Links`] as the specification says it, with each link followed afresh.
#[derive(Clone)]
struct Slow {
    placed: Vec<ShapedGlyph>,
    on: Vec<On>,
    /// How often a glyph let go of its own.
    let_go: u32,
}

impl Slow {
    fn new(placed: &[ShapedGlyph]) -> Slow {
        Slow {
            placed: placed.to_vec(),
            on: vec![On::NOTHING; placed.len()],
            let_go: 0,
        }
    }

    /// The glyphs that `place` hangs on, the nearest first.
    fn chain(&self, place: Place) -> Vec<Place> {
        let mut chain = vec![];
        let mut at = place;
        while let Some(next) = self.on[at].hung_on() {
            chain.push(next);
            assert!(chain.len() < self.on.len(), "a ring at {place}");
            at = next;
        }
        chain
    }

    fn above(&self, place: Place) -> i32 {
        let chain = self.chain(place).into_iter();
        chain.map(|on| self.placed[on].y_offset).sum()
    }

    fn hang(&mut self, hung: Place, on: Place, above: i32) {
        let old = self.clone();
        let mut last = hung;
        for turned in old.chain(hung).into_iter().take_while(|&place| place != on) {
            self.on[turned] = On::hangs(last);
            self.placed[turned].y_offset = -old.placed[last].y_offset;
            last = turned;
        }
        self.on[hung] = On::NOTHING;
        if self.chain(on).contains(&hung) || self.on[on] == On::sits(hung) {
            (self.on[on], self.placed[on].y_offset) = (On::NOTHING, 0);
            self.let_go += 1;
        }
        (self.on[hung], self.placed[hung].y_offset) = (On::hangs(on), above);
    }

    fn sit(&mut self, mark: Place, seat: Place, from: [i32; 2]) {
        let there = self.placed[seat].y_offset + self.above(seat);
        let glyph = &mut self.placed[mark];
        (glyph.x_offset, glyph.y_offset) = (from[0], from[1] + there);
        self.on[mark] = On::sits(seat);
    }

    /// Where the pen stands for the glyph.
    fn pen(&self, place: Place, shaped: Direction) -> i32 {
        let sum = |places: &[ShapedGlyph]| places.iter().map(|glyph| glyph.x_advance).sum::<i32>();
        match shaped {
            Direction::RightToLeft => -sum(&self.placed[..=place]),
            _ => sum(&self.placed[..place]),
        }
    }

    /// Where the glyph begins along the line.
    fn begin(&self, place: Place, shaped: Direction) -> i32 {
        let from = match self.on[place].seat() {
            Some(seat) => self.begin(seat, shaped),
            None => self.pen(place, shaped),
        };
        self.placed[place].x_offset + from
    }

    fn settled(&self, shaped: Direction) -> Vec<ShapedGlyph> {
        let one = |place: Place| ShapedGlyph {
            x_offset: self.begin(place, shaped) - self.pen(place, shaped),
            y_offset: self.placed[place].y_offset + self.above(place),
            ..self.placed[place]
        };
        (0..self.placed.len()).map(one).collect()
    }
}

#[test]
fn random_links_settle_as_when_each_is_followed_afresh() {
    let mut random = Random(0x9E37_79B9_7F4A_7C15);
    let mut let_go = 0;
    for _ in 0..20_000 {
        let glyphs = 2 + random.below(9);
        let mut number = |most: u64| random.below(2 * most + 1) as i32 - most as i32;
        let new = |_| ShapedGlyph {
            x_advance: number(9),
            ..ShapedGlyph::default()
        };
        let mut placed: Vec<ShapedGlyph> = (0..glyphs).map(new).collect();
        let work = Work::of_run(placed.len());
        let (mut links, mut slow) = (Links::new(&work), Slow::new(&placed));
        for _ in 0..random.below(30) {
            let a = random.below(glyphs) as Place;
            let b = random.below(glyphs) as Place;
            let [x, y] = [0; 2].map(|_: i32| random.below(199) as i32 - 99);
            match random.below(9) {
                0..5 if a != b => {
                    links.hang(&mut placed, a, b, y);
                    slow.hang(a, b, y);
                }
                5..7 if a != b => {
                    links.sit(&mut placed, a.max(b), a.min(b), [x, y]);
                    slow.sit(a.max(b), a.min(b), [x, y]);
                }
                _ => {
                    placed[a].x_offset += x;
                    placed[a].y_offset += y;
                    links.moved(a);
                    slow.placed[a].x_offset += x;
                    slow.placed[a].y_offset += y;
                }
            }
        }
        let shaped = match random.below(2) {
            0 => Direction::LeftToRight,
            _ => Direction::RightToLeft,
        };
        links.settle(&mut placed, shaped);
        assert_eq!(placed, slow.settled(shaped));
        let_go += slow.let_go;
    }
    assert!(let_go > 10_000, "{let_go} let go");
}

#[test]
fn long_words_follow_each_link_a_few_times() {
    // Letters with a mark behind each: letter `i` hangs on the one before it, or
    // the other way round.
    type Act = fn(&mut dyn FnMut(Place, Option<Place>), usize);
    let forwards: Act = |act, letters| (1..letters).for_each(|i| act(2 * i, Some(2 * i - 2)));
    let backwards: Act = |act, letters| (1..letters).for_each(|i| act(2 * i - 2, Some(2 * i)));
    // Words of three letters, whose letters hang on the next one, and which then
    // hang on the word before.
    let words: Act = |act, letters| {
        let (firsts, others): (Vec<_>, Vec<_>) = (1..letters).partition(|i| i % 3 == 0);
        others.iter().for_each(|i| act(2 * i - 2, Some(2 * i)));
        firsts.iter().for_each(|i| act(2 * i, Some(2 * i - 2)));
    };
    let marks: Act = |act, letters| (0..letters).for_each(|i| act(2 * i + 1, None));
    let each_with_its_mark: Act = |act, letters| {
        (1..letters).for_each(|i| {
            act(2 * i, Some(2 * i - 2));
            act(2 * i + 1, None);
        })
    };
    for acts in [
        &[forwards, marks][..],
        &[backwards, marks],
        &[each_with_its_mark],
        &[forwards, backwards, marks],
        &[backwards, forwards, marks],
        &[marks, backwards, marks, forwards],
        &[words, marks],
    ] {
        let run = |letters: usize, compare: bool| {
            let glyph = ShapedGlyph {
                x_advance: 5,
                ..ShapedGlyph::default()
            };
            let mut placed = vec![glyph; 2 * letters];
            let work = Work::of_run(placed.len());
            let (mut links, mut slow) = (Links::new(&work), Slow::new(&placed));
            let before = work.left();
            for act in acts {
                act(
                    &mut |place, on| {
                        let above = place as i32 % 7 - 3;
                        match on {
                            Some(on) => links.hang(&mut placed, place, on, above),
                            None => links.sit(&mut placed, place, place - 1, [-3, above]),
                        }
                        match on {
                            _ if !compare => {}
                            Some(on) => slow.hang(place, on, above),
                            None => slow.sit(place, place - 1, [-3, above]),
                        }
                    },
                    letters,
                );
            }
            links.settle(&mut placed, Direction::LeftToRight);
            if compare {
                assert_eq!(placed, slow.settled(Direction::LeftToRight));
            }
            before - work.left()
        };
        run(60, true);
        let (short, long) = (run(1_000, false), run(50_000, false));
        assert!(long <= 51 * short && short <= 8_000, "{short}, {long}");
    }
}

#[test]
fn an_anchor_that_moves_along_one_axis_asks_for_no_size() {
    let face = font(tables(&[]));
    // Behind the anchor a table of variations, and at 16 one for the size 9.
    for (offsets, sized) in [
        ([0; 2], false),
        ([10, 0], false),
        ([0, 10], false),
        ([0, 16], true),
    ] {
        let [x, y] = offsets;
        let parent = [2, 3, 5, 7, x, y, 0, 0, 0x8000, 9, 9, 1, 0].map(u16::to_be_bytes);
        let (run, work) = (run("a", Direction::LeftToRight), Work::of_run(1));
        face.face()
            .shaping()
            .with_job(&face, &run, &[], &work, |job| {
                assert_eq!(anchor(job, &parent.concat(), 0), Some([5.0, 7.0]));
                assert_eq!(job.sized.get(), sized, "{offsets:?}");
            });
    }
}

fn instance(data: Vec<u8>, weight: f32) -> FaceInstance {
    let face = Face::parse(Cow::Owned(data), 0).expect("a sound font");
    FaceInstance::new(Arc::new(face), &[(Tag::new(b"wght"), weight)])
}

fn run(text: &str, direction: Direction) -> Run<'_> {
    let first = text.chars().next().expect("a character");
    Run {
        text,
        range: 0..text.len(),
        script: get(first).script,
        language: "",
        direction,
        size: 0,
    }
}

/// The numbers are those of `hb-shape` 15.2.0.
#[test]
fn values_and_anchors_vary_with_the_weight() {
    let folder = "harfbuzz/test/api/fonts";
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/target/data/");
    let read = |file| fs::read(format!("{root}{folder}/{file}"));
    let (Ok(mada), Ok(estedad)) = (read("Mada-VF.ttf"), read("Estedad-VF.ttf")) else {
        return not_run("positions at three weights", folder);
    };
    for (weight, pairs, marks) in [
        (200, [776, 520, 488, 532, 200, 467, 538], [-822, -608]),
        (550, [797, 540, 517, 555, 200, 474, 548], [-790, -576]),
        (900, [818, 559, 544, 578, 200, 482, 557], [-759, -545]),
    ] {
        let shaped = |data: &[u8], run: Run| -> Vec<[i32; 3]> {
            let instance = instance(data.to_vec(), weight as f32);
            let off = [b"ccmp", b"liga", b"rlig"].map(|tag| Feature::new(tag, 0));
            let shaped = shape(&instance, &run, &off);
            let one = |glyph: &ShapedGlyph| [glyph.x_advance, glyph.x_offset, glyph.y_offset];
            shaped.glyphs.iter().map(one).collect()
        };
        let found = shaped(&mada, run("WAVA To", Direction::LeftToRight));
        assert_eq!(found, pairs.map(|advance| [advance, 0, 0]), "{weight}");
        // A shadda on the letter, and a fatha on that.
        let text = "\u{628}\u{651}\u{64E}";
        let found = shaped(&estedad, run(text, Direction::RightToLeft));
        let [shadda, fatha] = marks.map(|y| [0, 892, y]);
        assert_eq!(found, [fatha, shadda, [1782, 0, 0]], "{weight}");
    }
}

#[test]
fn an_advance_read_from_an_outline_counts_towards_the_work_of_the_run() {
    // The right phantom point of a's triangle moves by 40 at weight 900.
    let mut deltas = vec![vec![]; usize::from(glyph('\u{360}')) + 1];
    deltas[usize::from(glyph('a'))] = moving([0, 0, 0, 0, 40, 0, 0], false);
    let mut tables = tables(&[]);
    tables.extend([(b"fvar", wght_fvar()), (b"gvar", gvar(&deltas))]);
    let regular = font(tables);
    let bold = || FaceInstance::new(regular.face().clone(), &[(Tag::new(b"wght"), 900.0)]);
    let mut scratch = Scratch::default();
    assert_eq!(bold().advance(glyph('a'), &mut scratch), 550.0);
    let read = 5 * scratch.work();
    assert!(read > 0);
    let (rest, glyphs) = shaped_with(&regular, "a", 100_000);
    assert_eq!(glyphs, "a=0+510");
    assert_eq!(
        shaped_with(&bold(), "a", 100_000),
        (rest - read, "a=0+550".into())
    );
    // Once the work is spent none is read.
    assert_eq!(shaped_with(&bold(), "a", 0), (0, "a=0+510".into()));
}

#[test]
fn what_a_vertical_run_reads_from_outlines_counts_towards_its_work() {
    // As above, with `vmtx`'s advance of 900 and bearing of 0 above each box.
    let mut deltas = vec![vec![]; usize::from(glyph('\u{360}')) + 1];
    deltas[usize::from(glyph('a'))] = moving([0, 0, 0, 0, 40, 0, 0], false);
    let mut tables = tables(&[]);
    let vhea = [vec![0, 1, 0x10, 0], vec![0; 30], vec![0, 1]].concat();
    let vmtx = [vec![0x3, 0x84], vec![0; 2 * deltas.len()]].concat();
    tables.extend([(b"fvar", wght_fvar()), (b"gvar", gvar(&deltas))]);
    tables.extend([(b"vhea", vhea), (b"vmtx", vmtx)]);
    let regular = font(tables);
    let bold = || FaceInstance::new(regular.face().clone(), &[(Tag::new(b"wght"), 900.0)]);
    let mut scratch = Scratch::default();
    assert_eq!(bold().vertical_advance(glyph('a'), &mut scratch), 900.0);
    let one = 5 * scratch.work();
    assert!(one > 0);
    let shaped = |font: &FaceInstance, left: u64| {
        let work = Work::of_run(1);
        work.pass(work.left() - left);
        let run = run("a", Direction::TopToBottom);
        let placed = (font.face().shaping()).with_job(font, &run, &[], &work, |job| {
            read(job);
            place(job);
            settle(job);
            job.placed[0]
        });
        let offset = [placed.x_offset, placed.y_offset];
        (work.left(), offset, placed.y_advance)
    };
    // The origin at the default location takes a look at the glyph's header.
    let (rest, offset, advance) = shaped(&regular, 100_000);
    assert_eq!((offset, advance), ([-255, -500], -900));
    let header = 5;
    // The two advances and the origin.
    let bold_ones = shaped(&bold(), 100_000);
    assert_eq!(bold_ones, (rest + header - 3 * one, [-275, -500], -900));
    // Once the work is spent none is read, and the ascender is the origin.
    assert_eq!(shaped(&bold(), 0), (0, [-255, 0], -900));
}
