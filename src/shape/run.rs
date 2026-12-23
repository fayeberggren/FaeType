//! A run from its text to the glyphs of the page (`shaping.md`, The steps), and
//! what a face keeps for the next one.

use std::mem::take;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use super::apple::leave;
use super::beside::beside;
use super::check::check;
use super::held::Held;
use super::kern::kern;
use super::position::{place, settle};
use super::read::read;
use super::recipe::{DEFAULT, HEBREW, Question, records, shaped};
use super::script::hangul::HANGUL;
use super::script::indic::INDIC;
use super::script::joining::{ARABIC, SYRIAC};
use super::script::khmer::KHMER;
use super::script::myanmar::MYANMAR;
use super::script::thai::THAI;
use super::script::universal::UNIVERSAL;
use super::walk::{substitutions, walk};
use super::work::Work;
use super::{Checked, Direction, Feature, Job, Part, Recipe, Run, ShapedGlyph, Shaper, history};
use crate::face::{FaceInstance, Scratch};
use crate::tables::Font;
use crate::unicode::props::Script;

/// The glyphs of a run in the order of the page.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ShapedRun {
    /// Their clusters rise if the run was asked for from left to right or top to
    /// bottom, and fall if it was from right to left or bottom to top.
    pub glyphs: Vec<ShapedGlyph>,
    /// The font units that an em has.
    pub units_per_em: u16,
}

/// Shapes `run` with the caller's `features`. O(characters × lookups that can
/// begin at them), but for what the rules of the font cost, which
/// the run's budget bounds (`engine.md`, 13).
pub fn shape(instance: &FaceInstance, run: &Run, features: &[Feature]) -> ShapedRun {
    shape_by(instance, run, features, from_text_to_page)
}

/// As [`shape`], but keeping at most `most` bytes of what the run learns of the
/// font, and only for itself.
#[doc(hidden)]
pub fn shape_holding(
    most: usize,
    instance: &FaceInstance,
    run: &Run,
    features: &[Feature],
) -> ShapedRun {
    shape_by(instance, run, features, |job| {
        let held = job.held.replace(Held::new(job.recipe, most).into());
        let glyphs = from_text_to_page(job);
        job.held = held;
        glyphs
    })
}

fn shape_by(
    instance: &FaceInstance,
    run: &Run,
    features: &[Feature],
    shape: impl FnOnce(&mut Job) -> Vec<ShapedGlyph>,
) -> ShapedRun {
    let face = instance.face();
    let characters = run.text.get(run.range.clone()).unwrap_or("").chars();
    let work = Work::of_run(characters.clone().count());
    ShapedRun {
        glyphs: match characters.as_str() {
            "" => Vec::new(),
            _ => (face.shaping()).with_job(instance, run, features, &work, shape),
        },
        units_per_em: face.units_per_em(),
    }
}

fn from_text_to_page(job: &mut Job) -> Vec<ShapedGlyph> {
    read(job);
    lookups(job);
    close(job)
}

/// Changes the glyphs and places them. O(glyphs) but for the lookups.
pub(super) fn lookups(job: &mut Job) {
    let recipe = job.recipe;
    // With `morx` this only settles the caller's ranges, as `kern` has some.
    substitutions(job);
    if let Some(morx) = job.checked.morx.as_ref().filter(|_| recipe.morx) {
        let (font, language) = (job.instance.face().font(), job.run.language);
        morx.substitute(&font, language, recipe.shaped, &mut job.row, job.work);
        if recipe.gpos {
            leave(&mut job.row, &mut job.placed, false);
        }
    }
    place(job);
    walk(job, recipe.placing..recipe.entries.len() as u16);
    if recipe.kern {
        kern(job);
    }
    if recipe.morx {
        // In the order of the page.
        let backwards = recipe.shaped == Direction::RightToLeft;
        leave(&mut job.row, &mut job.placed, backwards);
    }
    settle(job);
    if recipe.beside {
        beside(job);
    }
}

/// Puts the glyphs in the order of the page and ends the run (`shaping.md`, The
/// end, from row 6 on). O(glyphs).
pub(super) fn close(job: &mut Job) -> Vec<ShapedGlyph> {
    if job.recipe.shaped == Direction::RightToLeft {
        job.row.turn();
        job.placed.reverse();
    }
    // The glyph of the space, asked for at the first hidden one.
    let mut space = None;
    for place in 0..job.row.len() {
        if job.row[place].hidden != 0 {
            match *space.get_or_insert_with(|| job.instance.face().cmap_glyph(' ')) {
                Some(space) => job.placed[place].glyph = space,
                None => job.row.mark_deleted(place..place + 1),
            }
        }
    }
    if space == Some(None) {
        leave(&mut job.row, &mut job.placed, false);
    }
    for (glyph, record) in job.placed.iter_mut().zip(job.row.all()) {
        glyph.cluster = record.cluster;
        glyph.unsafe_to_break = record.is(history::UNSAFE);
    }
    if let Some(last) = job.recipe.part.last {
        last(job);
    }
    let mut glyphs = take(&mut job.placed);
    for cluster in glyphs.chunk_by_mut(|one, next| one.cluster == next.cluster) {
        if cluster.iter().any(|glyph| glyph.unsafe_to_break) {
            (cluster.iter_mut()).for_each(|glyph| glyph.unsafe_to_break = true);
        }
    }
    glyphs
}

/// The part of `shaper` for `script`.
fn part_of(shaper: Shaper, script: Script) -> &'static Part {
    match shaper {
        Shaper::Default => &DEFAULT,
        Shaper::Arabic if script == Script::Syriac => &SYRIAC,
        Shaper::Arabic => &ARABIC,
        Shaper::Hangul => &HANGUL,
        Shaper::Hebrew => &HEBREW,
        Shaper::Indic => &INDIC,
        Shaper::Khmer => &KHMER,
        Shaper::Myanmar => &MYANMAR,
        Shaper::Thai => &THAI,
        Shaper::Universal => &UNIVERSAL,
    }
}

/// What a face keeps for shaping from its first run on.
pub(crate) struct Kept {
    checked: Checked,
    /// The last requests, each once and the latest first. Those at the end leave
    /// when all recipes and what they hold come to more than [`BYTES`].
    requests: Mutex<Vec<Request>>,
}

/// The requests that a face keeps at most, and the boxes at rest of each.
const REQUESTS: usize = 16;

/// What runs ask for in their callers' words, and what that comes to.
struct Request {
    script: Script,
    /// The one asked for and the one that the lookups run in.
    directions: [Direction; 2],
    language: String,
    records: [Option<u32>; 2],
    features: Vec<Feature>,
    answer: Arc<Answer>,
}

/// What requests that ask the same share.
struct Answer {
    question: Question,
    recipe: Recipe,
    boxes: Mutex<Boxes>,
}

/// What the runs of a recipe hold. Each takes its own along, so that nobody waits
/// for it.
#[derive(Default)]
struct Boxes {
    /// The latest last.
    at_rest: Vec<AtRest>,
    /// The bytes of what runs have along, as it was when they took it. One that
    /// panics leaves its own here, and then the recipe leaves the sooner.
    out: usize,
}

struct AtRest {
    coords: Box<[i32]>,
    /// What runs with these coordinates hold. The first of them holds nothing, as
    /// many a face shapes one short text and no more.
    held: Option<Box<Held>>,
    /// Of both.
    bytes: usize,
}

/// The bytes of all recipes of a face and what their runs hold, but for what runs
/// at work add to that.
pub(super) const BYTES: usize = 2 << 20;

/// What a thread that panicked leaves is whole: it only pushes and takes.
fn lock<T>(shared: &Mutex<T>) -> MutexGuard<'_, T> {
    shared.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Answer {
    /// What a run with `coords` has at hand.
    fn take(&self, coords: &[i32]) -> AtRest {
        let mut boxes = lock(&self.boxes);
        let same = |its: &AtRest| *its.coords == *coords;
        let Some(place) = boxes.at_rest.iter().rposition(same) else {
            return AtRest {
                coords: coords.into(),
                held: None,
                bytes: 0,
            };
        };
        let mut its = boxes.at_rest.remove(place);
        boxes.out += its.bytes;
        let new = || Held::new(&self.recipe, BYTES).into();
        its.held.get_or_insert_with(new);
        its
    }

    /// Puts back what a run has taken. Whether there is more of it now.
    fn put(&self, mut its: AtRest) -> bool {
        let before = its.bytes;
        its.bytes = size_of_val(&*its.coords) + its.held.as_deref().map_or(0, Held::bytes);
        let more = before == 0 || its.bytes > before;
        let mut boxes = lock(&self.boxes);
        boxes.out -= before;
        if boxes.at_rest.len() == REQUESTS {
            boxes.at_rest.remove(0);
        }
        boxes.at_rest.reserve_exact(1);
        boxes.at_rest.push(its);
        more
    }

    /// Lets go of the boxes at rest that were longest unused until the recipe and
    /// the others have `most` bytes or fewer, if they can. What they then have.
    /// O(boxes at rest).
    fn fit(&self, most: usize) -> usize {
        let mut boxes = lock(&self.boxes);
        let at_rest: usize = boxes.at_rest.iter().map(|its| its.bytes).sum();
        let mut bytes = self.recipe.bytes() + boxes.out + at_rest;
        while bytes > most && !boxes.at_rest.is_empty() {
            bytes -= boxes.at_rest.remove(0).bytes;
        }
        bytes
    }
}

impl Kept {
    /// Checks the tables of `font`. O(lookups + bytes).
    pub fn new(font: &Font) -> Kept {
        Kept {
            checked: check(font),
            requests: Mutex::default(),
        }
    }

    /// Calls `then` with a job for `run`, whose text has characters.
    pub(super) fn with_job<T>(
        &self,
        instance: &FaceInstance,
        run: &Run,
        features: &[Feature],
        work: &Work,
        then: impl FnOnce(&mut Job) -> T,
    ) -> T {
        let answer = self.answer(instance, run, features);
        let mut scratch = Scratch::default();
        let mut job = Job::new(
            instance,
            run,
            features,
            &self.checked,
            &answer.recipe,
            work,
            &mut scratch,
        );
        let mut its = answer.take(instance.coords());
        job.held = its.held.take();
        let result = then(&mut job);
        its.held = job.held;
        if answer.put(its) {
            self.let_go();
        }
        result
    }

    /// The recipe for `run`, with its question. Different requests that come to
    /// one question share it. O(length of the language and features) for a
    /// request that is kept.
    fn answer(&self, instance: &FaceInstance, run: &Run, features: &[Feature]) -> Arc<Answer> {
        let (directions, records) = ([run.direction, shaped(run)], records(instance));
        let mut requests = lock(&self.requests);
        let known = requests.iter().position(|request| {
            (request.script, request.directions) == (run.script, directions)
                && request.records == records
                && request.language == run.language
                && request.features == features
        });
        if let Some(place) = known {
            requests[..=place].rotate_right(1);
            return requests[0].answer.clone();
        }
        let checked = &self.checked;
        let question = Question::new(instance, checked, checked.morx.is_some(), run, features);
        let same = requests
            .iter()
            .find(|request| request.answer.question == question);
        let answer = match same {
            Some(request) => request.answer.clone(),
            None => {
                let part = match checked.morx {
                    Some(_) => &DEFAULT,
                    None => part_of(question.shaper, question.script),
                };
                let recipe = Recipe::new(instance, checked, &question, part);
                Arc::new(Answer {
                    question,
                    recipe,
                    boxes: Mutex::default(),
                })
            }
        };
        requests.truncate(REQUESTS - 1);
        let request = Request {
            script: run.script,
            directions,
            language: run.language.into(),
            records,
            features: features.into(),
            answer: answer.clone(),
        };
        requests.insert(0, request);
        answer
    }

    /// The bytes of all recipes and what they hold.
    #[cfg(test)]
    pub(super) fn bytes(&self) -> usize {
        let requests = lock(&self.requests);
        let bytes = |request: &Request| request.answer.fit(usize::MAX);
        requests.iter().map(bytes).sum()
    }

    /// Lets go of the boxes and requests that were longest unused until the others
    /// fit. A box past the bound leaves too, as a run would add nothing to it.
    /// O(requests + boxes at rest).
    fn let_go(&self) {
        let mut left = BYTES;
        let mut requests = lock(&self.requests);
        for request in take(&mut *requests) {
            let same = |its: &Request| Arc::ptr_eq(&its.answer, &request.answer);
            if !requests.iter().any(same) {
                let bytes = request.answer.fit(left);
                if bytes > left {
                    break;
                }
                left -= bytes;
            }
            requests.push(request);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;
    use std::ops::Range;
    use std::path::Path;
    use std::{fs, thread};

    use super::*;
    use crate::face::Face;
    use crate::shader::interpret::Random;
    use crate::shape::Run;
    use crate::tables::Tag;
    use crate::test_fonts::bundled;

    fn run(text: &str) -> Run<'_> {
        Run {
            text,
            range: 0..text.len(),
            script: Script::Latin,
            language: "",
            direction: Direction::LeftToRight,
            size: 16,
        }
    }

    #[test]
    fn a_face_keeps_the_recipes_of_its_last_requests() {
        let font = FaceInstance::new(bundled()[2].clone(), &[]);
        let kept = Kept::new(&font.face().font());
        let answer = |language, value| {
            let run = Run {
                language,
                ..run("text")
            };
            kept.answer(&font, &run, &[Feature::new(b"kern", value)])
        };
        let first = answer("en", 0);
        assert!(Arc::ptr_eq(&first, &answer("en", 0)));
        assert!(!Arc::ptr_eq(&first, &answer("en", 1)));
        // Another request, but the font has nothing of its own for French.
        assert!(Arc::ptr_eq(&first, &answer("fr", 0)));
        assert_eq!(kept.requests.lock().unwrap().len(), 3);
        for others in [REQUESTS - 1, REQUESTS] {
            let first = answer("de", 0);
            for value in 2..2 + others as u32 {
                answer("de", value);
            }
            let again = Arc::ptr_eq(&first, &answer("de", 0));
            assert_eq!(again, others < REQUESTS);
            assert_eq!(kept.requests.lock().unwrap().len(), REQUESTS);
        }
    }

    #[test]
    fn a_recipe_has_boxes_for_the_last_coordinates() {
        let font = FaceInstance::new(bundled()[2].clone(), &[]);
        let kept = Kept::new(&font.face().font());
        let answer = kept.answer(&font, &run("a"), &[]);
        for coordinate in 0..=REQUESTS as i32 {
            let first = answer.take(&[coordinate]);
            assert!(first.held.is_none());
            answer.put(first);
        }
        assert!(answer.take(&[0]).held.is_none());
        assert!(answer.take(&[REQUESTS as i32]).held.is_some());
    }

    #[test]
    fn threads_that_begin_with_a_face_together_give_the_same() {
        let shape_all = |font: &FaceInstance| {
            let texts = ["AVATAR", "office", "To. We", "\u{E9}\u{301}\u{323}"];
            let features = |value| [Feature::new(b"kern", value)];
            (0..32)
                .map(|at| shape(font, &run(texts[at % 4]), &features(at as u32 / 8)))
                .collect::<Vec<_>>()
        };
        let expected = shape_all(&FaceInstance::new(bundled()[2].clone(), &[]));
        let font = &FaceInstance::new(bundled()[2].clone(), &[]);
        thread::scope(|scope| {
            let threads = [0; 4].map(|_| scope.spawn(|| shape_all(font)));
            for thread in threads {
                assert_eq!(thread.join().unwrap(), expected);
            }
        });
    }

    /// Characters that the fonts of the cases have, and what hides, joins,
    /// stacks or goes from right to left.
    const POOL: &str = "aabbccddefghijklmnopqrstuvwxyzABC0123456789 /\u{2044}(\u{301}\u{302}\
        \u{323}\u{34F}\u{200C}\u{200D}\u{200E}\u{2028}\u{FE0F}\u{5D0}\u{5D1}\u{5B7}\u{5BC}\u{628}\
        \u{627}\u{64E}\u{654}\u{E01}\u{E33}\u{E38}\u{915}\u{94D}\u{93F}\u{1100}\u{1161}\u{AC00}\
        \u{1780}\u{17D2}\u{1000}\u{A98F}\u{10900}\u{10901}\u{1F468}";

    /// Where the table `tag` lies in the font `data`.
    fn place_of(data: &[u8], tag: &[u8; 4]) -> Option<Range<usize>> {
        let number = |at: usize| u32::from_be_bytes(data[at..at + 4].try_into().unwrap()) as usize;
        let records = data[12..].chunks(16).take(number(4) >> 16);
        let at = records
            .map(|record| &record[..4])
            .position(|its| its == tag)?;
        let start = number(12 + 16 * at + 8);
        Some(start..start + number(12 + 16 * at + 12))
    }

    const DIRECTIONS: [Direction; 4] = [
        Direction::LeftToRight,
        Direction::RightToLeft,
        Direction::TopToBottom,
        Direction::BottomToTop,
    ];

    fn any_run<'a>(random: &mut Random, text: &'a str) -> Run<'a> {
        let mut below = |end: usize| random.below(end as u64) as usize;
        // Most of them are ranges of the text.
        let mut ends = [0; 2].map(|_| below(text.len() + 2));
        if below(16) > 0 {
            let starts = |&at: &usize| text.is_char_boundary(at);
            ends = ends.map(|end| (0..=end).rev().find(starts).unwrap());
            ends.sort();
        }
        let scripts = [
            Script::Latin,
            Script::Latin,
            Script::Common,
            Script::Hebrew,
            Script::Arabic,
            Script::Phoenician,
            Script::Devanagari,
            Script::Thai,
            Script::Hangul,
            Script::Khmer,
            Script::Myanmar,
            Script::Javanese,
        ];
        Run {
            text,
            range: ends[0]..ends[1],
            script: scripts[below(scripts.len())],
            language: ["", "en", "tr", "sr-Cyrl", "x-hbot-41424344"][below(5)],
            direction: DIRECTIONS[below(4)],
            size: [0, 12, 65_535][below(3)],
        }
    }

    fn any_feature(random: &mut Random) -> Feature {
        let tags = [
            b"kern", b"liga", b"half", b"calt", b"rand", b"frac", b"mark", b"test", b"vert",
            b"vkrn",
        ];
        let mut below = |end: u64| random.below(end) as u32;
        Feature {
            range: [None, Some(below(40)..below(40)), Some(0..u32::MAX)][below(3) as usize].clone(),
            ..Feature::new(
                tags[below(10) as usize],
                [0, 1, 2, u32::MAX][below(4) as usize],
            )
        }
    }

    #[test]
    fn any_font_and_any_text_give_a_sound_run() {
        let mut random = Random(0x9E37_79B9_7F4A_7C15);
        let cases = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/shaping");
        let mut fonts = Vec::new();
        for folder in [
            "engine", "rules", "run", "letters", "more", "apple", "vertical",
        ] {
            for font in fs::read_dir(cases.join(folder).join("fonts")).unwrap() {
                fonts.push(font.unwrap().path());
            }
        }
        // The order of a folder is the file system's.
        fonts.sort();
        assert!(fonts.len() > 500);
        let characters: Vec<char> = POOL.chars().collect();
        let open = |data: &[u8]| {
            let face = Face::parse(Cow::Owned(data.to_vec()), 0).unwrap();
            let weight = (Tag::new(b"wght"), 650.0);
            FaceInstance::new(Arc::new(face), &[weight])
        };
        for path in fonts {
            let sound = fs::read(&path).unwrap();
            let kept = Kept::new(&open(&sound).face().font());
            for _ in 0..8 {
                let mut data = sound.clone();
                // The lookups bound by themselves what they read, so that their
                // tables can also be damaged behind the check.
                let behind = random.below(2) == 0;
                let tags = [b"GSUB", b"GPOS", b"GDEF", b"kern", b"morx"];
                for tag in &tags[..if behind { 3 } else { 5 }] {
                    let Some(place) = place_of(&data, tag).filter(|place| !place.is_empty()) else {
                        continue;
                    };
                    for _ in 0..random.below(5) {
                        let at = place.start + random.below(place.len() as u64) as usize;
                        data[at] = [0, 1, 2, 0x7F, 0xFF][random.below(5) as usize];
                    }
                }
                let instance = open(&data);
                let picked = |_| characters[random.below(characters.len() as u64) as usize];
                let text: String = (0..40).map(picked).collect();
                let run = any_run(&mut random, &text);
                let is_run = text
                    .get(run.range.clone())
                    .is_some_and(|text| !text.is_empty());
                let features = [0; 3].map(|_| any_feature(&mut random));
                let features = &features[..random.below(4) as usize];
                let glyphs = if behind && is_run {
                    let work = Work::of_run(run.range.len());
                    kept.with_job(&instance, &run, features, &work, |job| {
                        read(job);
                        lookups(job);
                        close(job)
                    })
                } else {
                    shape(&instance, &run, features).glyphs
                };
                let sound = |glyph: &ShapedGlyph| {
                    let at = run.range.start + glyph.cluster as usize;
                    run.range.contains(&at) && text.is_char_boundary(at)
                };
                assert!(is_run || glyphs.is_empty(), "{path:?} {run:?}");
                assert!(glyphs.iter().all(sound), "{path:?} {run:?}");
                let ordered = glyphs.is_sorted_by(|one, next| match run.direction {
                    Direction::LeftToRight | Direction::TopToBottom => one.cluster <= next.cluster,
                    Direction::RightToLeft | Direction::BottomToTop => one.cluster >= next.cluster,
                });
                assert!(ordered, "{path:?} {run:?} {glyphs:?}");
            }
        }
    }
}
