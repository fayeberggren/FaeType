//! A run from its text to the glyphs of the page (`shaping.md`, The steps), and
//! what a face keeps for the next one.

use std::mem::take;
use std::sync::{Arc, Mutex, PoisonError};

use super::apple::leave;
use super::beside::beside;
use super::check::check;
use super::kern::kern;
use super::position::{place, settle};
use super::read::read;
use super::recipe::{DEFAULT, HEBREW, Question, records, shaped};
use super::walk::{substitutions, walk};
use super::work::Work;
use super::{Checked, Direction, Feature, Job, Part, Recipe, Run, ShapedGlyph, Shaper, history};
use crate::face::{FaceInstance, Scratch};
use crate::tables::Font;
use crate::unicode::props::Script;

/// The glyphs of a run in the order of the page.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShapedRun {
    /// Their clusters rise if the run was asked for from left to right, and fall
    /// if it was from right to left.
    pub glyphs: Vec<ShapedGlyph>,
    /// The font units that an em has.
    pub units_per_em: u16,
}

/// Shapes `run` with the caller's `features`. O(characters × lookups that can
/// begin at them), but for what the rules of the font cost, which
/// [`Work`] bounds.
pub fn shape(instance: &FaceInstance, run: &Run, features: &[Feature]) -> ShapedRun {
    let face = instance.face();
    let characters = run.text.get(run.range.clone()).unwrap_or("").chars();
    let work = Work::of_run(characters.clone().count());
    let shape = |job: &mut Job| {
        read(job);
        lookups(job);
        close(job)
    };
    ShapedRun {
        glyphs: match characters.as_str() {
            "" => Vec::new(),
            _ => (face.shaping()).with_job(instance, run, features, &work, shape),
        },
        units_per_em: face.units_per_em(),
    }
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
    for (place, glyph) in job.placed.iter_mut().enumerate() {
        let record = &job.row[place];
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

/// The part of `shaper`, or the default one where the script has none yet.
fn part_of(shaper: Shaper) -> &'static Part {
    match shaper {
        Shaper::Default => &DEFAULT,
        Shaper::Arabic => &DEFAULT,
        Shaper::Hangul => &DEFAULT,
        Shaper::Hebrew => &HEBREW,
        Shaper::Indic => &DEFAULT,
        Shaper::Khmer => &DEFAULT,
        Shaper::Myanmar => &DEFAULT,
        Shaper::Thai => &DEFAULT,
        Shaper::Universal => &DEFAULT,
    }
}

/// What a face keeps for shaping from its first run on.
pub(crate) struct Kept {
    checked: Checked,
    /// The last requests, each once and the latest first.
    requests: Mutex<Vec<Request>>,
}

/// The requests that a face keeps at most.
const REQUESTS: usize = 16;

/// What runs ask for in their callers' words, and what that comes to.
struct Request {
    script: Script,
    /// The one asked for and the one that the lookups run in.
    directions: [Direction; 2],
    language: String,
    records: [Option<u32>; 2],
    features: Vec<Feature>,
    answer: Arc<(Question, Recipe)>,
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
        let (checked, recipe) = (&self.checked, &self.answer(instance, run, features).1);
        let mut scratch = Scratch::default();
        then(&mut Job::new(
            instance,
            run,
            features,
            checked,
            recipe,
            work,
            &mut scratch,
        ))
    }

    /// The recipe for `run`, with its question. Different requests that come to
    /// one question share it. O(length of the language and features) for a
    /// request that is kept.
    fn answer(
        &self,
        instance: &FaceInstance,
        run: &Run,
        features: &[Feature],
    ) -> Arc<(Question, Recipe)> {
        let (directions, records) = ([run.direction, shaped(run)], records(instance));
        let mut requests = self.requests.lock().unwrap_or_else(PoisonError::into_inner);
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
        let same = requests.iter().find(|request| request.answer.0 == question);
        let answer = match same {
            Some(request) => request.answer.clone(),
            None => {
                let part = match checked.morx {
                    Some(_) => &DEFAULT,
                    None => part_of(question.shaper),
                };
                let recipe = Recipe::new(instance, checked, &question, part);
                Arc::new((question, recipe))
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
}
