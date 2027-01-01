//! A run from its text to the glyphs of the page (`shaping.md`, The steps), and
//! what a face keeps for the next one.

use std::mem::take;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};

use super::apple::leave;
use super::beside::beside;
use super::held::Held;
use super::kern::kern;
use super::pieces::{Pieces, put_together_into, put_together_read_into, recipe_pieceable};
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
use super::unit_notes::{Edge, Notes as UnitNotes};
use super::walk::{substitutions, walk};
use super::work::Work;
use super::{Checked, Direction, Feature, Job, Part, Recipe, Run, ShapedGlyph, Shaper};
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
    let mut glyphs = Vec::new();
    let units_per_em = shape_into(instance, run, features, &mut glyphs);
    ShapedRun {
        glyphs,
        units_per_em,
    }
}

/// Shapes `run` with the caller's `features` into `out`, reusing `out`'s allocation when its
/// capacity suffices.
///
/// Clears `out`, writes the shaped glyphs in visual page order, and returns `units_per_em`.
/// Provides the same guarantees, determinism, and time complexity as [`shape`]:
/// O(characters × lookups that can begin at them), bounded by the run's work budget
/// (`engine.md`, 13).
pub fn shape_into(
    instance: &FaceInstance,
    run: &Run,
    features: &[Feature],
    out: &mut Vec<ShapedGlyph>,
) -> u16 {
    out.clear();
    let text = run.text.get(run.range.clone()).unwrap_or("");
    let face = instance.face();
    if text.is_empty() {
        return face.units_per_em();
    }
    let kept = face.shaping();
    if kept.settled.load(Ordering::Relaxed) {
        if kept.try_read_shape_into(instance, run, features, out) {
            return face.units_per_em();
        }
        kept.settled.store(false, Ordering::Relaxed);
    }
    shape_into_cold(kept, instance, run, features, text, out);
    face.units_per_em()
}

/// Out-of-line cold miss path for [`shape_into`] so the warm settled path avoids multi-page
/// stack probes from [`Kept::shape_into`]'s locals.
#[cold]
#[inline(never)]
fn shape_into_cold(
    kept: &Kept,
    instance: &FaceInstance,
    run: &Run,
    features: &[Feature],
    text: &str,
    out: &mut Vec<ShapedGlyph>,
) {
    let work = Work::of_run(text.chars().count());
    kept.shape_into(instance, run, features, &work, out);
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
    shape_by(instance, run, |work| {
        (instance.face().shaping()).with_job(instance, run, features, work, |job| {
            let held = job.held.replace(Held::new(job.recipe, most).into());
            let glyphs = from_text_to_page(job);
            job.held = held;
            glyphs
        })
    })
}

/// As [`shape`], bypassing the shaper's own piece cache so callers with a unit cache do not
/// duplicate it or evict [`Held`]. Also returns whether the shaped run may be sliced safely at
/// safe-to-break boundaries (false for `morx`, `rand` alternates, or spent work budgets).
/// O(characters × lookups that can begin at them).
pub(crate) fn shape_direct(
    instance: &FaceInstance,
    run: &Run,
    features: &[Feature],
) -> (ShapedRun, bool) {
    let mut sliceable = true;
    let shaped = shape_by(instance, run, |work| {
        (instance.face().shaping()).with_job(instance, run, features, work, |job| {
            let recipe = job.recipe;
            let drawn = recipe
                .choices
                .iter()
                .any(|choice| choice.alternate.is_none());
            if job.held.is_none() && run.range.len() >= 64 {
                job.held = Some(Held::new(recipe, BYTES / 2).into());
            }
            let glyphs = from_text_to_page(job);
            sliceable = !job.work.spent() && !recipe.morx && !drawn;
            glyphs
        })
    });
    (shaped, sliceable)
}

/// As [`shape`], for a run that is put together out of units that end at the bytes `ends` of it.
/// Gives what each of them has to do with those beside it too, unless rules of another kind than
/// lookups go over all of the run, or the run spends its work.
pub(crate) fn shape_units(
    instance: &FaceInstance,
    run: &Run,
    features: &[Feature],
    ends: &[u32],
) -> (ShapedRun, Option<Vec<Edge>>) {
    let mut edges = None;
    let shaped = shape_by(instance, run, |work| {
        (instance.face().shaping()).with_job(instance, run, features, work, |job| {
            let recipe = job.recipe;
            let across = || {
                let kern = job.checked.kern(&job.instance.face().font());
                recipe.kern && kern.is_some_and(|kern| kern.across)
            };
            let drawn = recipe
                .choices
                .iter()
                .any(|choice| choice.alternate.is_none());
            if job.held.is_none() && run.range.len() >= 256 {
                job.held = Some(Held::new(recipe, BYTES / 2).into());
            }
            if !(recipe.morx || job.turned() || across() || drawn) {
                job.row.unit_notes = Some(UnitNotes::new(ends).into());
            }
            let glyphs = from_text_to_page(job);
            edges = job
                .row
                .unit_notes
                .take()
                .filter(|_| !job.work.spent())
                .map(|notes| notes.edges);
            glyphs
        })
    });
    (shaped, edges)
}

/// Has `shape` give the glyphs of `run`, if it has characters, by the work that it
/// may do.
fn shape_by(
    instance: &FaceInstance,
    run: &Run,
    shape: impl FnOnce(&Work) -> Vec<ShapedGlyph>,
) -> ShapedRun {
    let text = run.text.get(run.range.clone()).unwrap_or("");
    ShapedRun {
        glyphs: match text {
            "" => Vec::new(),
            _ => shape(&Work::of_run(text.chars().count())),
        },
        units_per_em: instance.face().units_per_em(),
    }
}

fn from_text_to_page(job: &mut Job) -> Vec<ShapedGlyph> {
    read(job);
    lookups(job);
    close(job)
}

/// Changes the glyphs and places them. O(glyphs) but for the lookups.
pub(super) fn lookups(job: &mut Job) {
    tables(job);
    settle(job);
    if job.recipe.beside {
        beside(job);
    }
}

/// All that the tables of the font do to a run. O(glyphs) but for the lookups.
pub(super) fn tables(job: &mut Job) {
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
    }
    if let Some(last) = job.recipe.part.last {
        last(job);
    }
    let mut glyphs = take(&mut job.placed);
    let breaks = job.row.unsafe_breaks();
    for glyph in &mut glyphs {
        glyph.unsafe_to_break = breaks.before(glyph.cluster);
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
    /// True once at least one cached box has settled (`pieces.is_some() && held.is_none()`),
    /// avoiding a read-lock probe on cold/fresh faces.
    settled: AtomicBool,
    inner: RwLock<KeptInner>,
}

#[derive(Default)]
struct KeptInner {
    /// The last requests, each once and the latest first. Those at the end leave
    /// when all recipes and what they hold come to more than [`BYTES`].
    requests: Vec<Request>,
    /// Shared answers referenced by [`Request::entry`].
    entries: Vec<Entry>,
    /// Flat cache of the most recently settled box so read-lock hits avoid chasing
    /// `requests -> entries -> at_rest -> coords -> pieces`.
    settled: Option<SettledSlot>,
    /// Whether this face's `GSUB`/`GPOS` tables lack `FeatureVariations`, computed once.
    no_feature_variations: Option<bool>,
}

/// Flat snapshot metadata for a settled request, pointing directly to its `entry` and
/// `at_rest` slot inside [`KeptInner`] (kept synchronized across `take`, `put`, `fit`, `compact`).
struct SettledSlot {
    script: Script,
    directions: [Direction; 2],
    lang_len: u8,
    lang_inline: [u8; 16],
    lang_heap: Option<Box<str>>,
    no_feature_variations: bool,
    records: [Option<u32>; 2],
    features_empty: bool,
    features: Box<[Feature]>,
    coords_empty: bool,
    coords: Box<[i32]>,
    size: Option<u16>,
    entry: usize,
    at_rest: usize,
}

impl SettledSlot {
    #[inline(always)]
    fn lang_matches(&self, language: &str) -> bool {
        if let Some(heap) = &self.lang_heap {
            &**heap == language
        } else {
            language.len() == usize::from(self.lang_len)
                && language.as_bytes() == &self.lang_inline[..usize::from(self.lang_len)]
        }
    }
}

/// Whether either `GSUB` or `GPOS` contains a `FeatureVariations` table. O(1).
fn has_feature_variations(checked: &Checked, font: &Font<'_>) -> bool {
    let data = font.data();
    [&checked.gsub, &checked.gpos].into_iter().any(|range| {
        range
            .as_ref()
            .and_then(|r| data.get(r.clone()))
            .and_then(|bytes| crate::tables::layout::Table::parse(bytes).ok())
            .is_some_and(|table| table.feature_variations().is_some())
    })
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
    entry: usize,
}

/// What requests that ask the same share.
struct Entry {
    question: Question,
    recipe: Arc<Recipe>,
    pieceable: bool,
    boxes: Boxes,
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
    /// Of runs with these coordinates.
    learnt: Learnt,
    /// Of both.
    bytes: usize,
}

/// What runs find out for the next ones: nothing before the second of them, or a
/// [`LONG`] one.
#[derive(Default)]
pub(super) struct Learnt {
    /// The text shaped so far.
    pub pieces: Option<Box<Pieces>>,
    /// What the rules do to it.
    pub held: Option<Box<Held>>,
    /// The size that all this is for, if a rule has asked for one.
    size: Option<u16>,
    /// How many runs in a row needed no lesson.
    pub quiet: u8,
}

impl Learnt {
    /// Has a box for `recipe` from now on.
    pub fn hold(&mut self, recipe: &Recipe) {
        let new = || Held::new(recipe, BYTES / 2).into();
        self.held.get_or_insert_with(new);
    }

    fn bytes(&self) -> usize {
        let pieces = self.pieces.as_deref().map_or(0, Pieces::bytes);
        pieces + self.held.as_deref().map_or(0, Held::bytes)
    }
}

/// What a run asks of its face.
#[derive(Clone, Copy)]
pub(super) struct Asked<'a> {
    pub instance: &'a FaceInstance,
    pub run: &'a Run<'a>,
    pub checked: &'a Checked,
    pub recipe: &'a Recipe,
}

impl Asked<'_> {
    /// Calls `then` with a job for the run, which has the box of what is `learnt` along:
    /// always one, if there are pieces.
    pub fn with_job<T>(
        &self,
        features: &[Feature],
        work: &Work,
        learnt: &mut Learnt,
        then: impl FnOnce(&mut Job) -> T,
    ) -> T {
        let Asked {
            instance,
            run,
            checked,
            recipe,
        } = *self;
        let mut scratch = Scratch::default();
        let mut job = Job::new(instance, run, features, checked, recipe, work, &mut scratch);
        if learnt.pieces.is_some() {
            learnt.hold(recipe);
        }
        job.held = learnt.held.take();
        let result = then(&mut job);
        learnt.held = job.held.take();
        if job.sized.get() {
            learnt.size = Some(run.size);
        }
        result
    }
}

/// The bytes of a first run that holds what it learns. Shorter ones hold
/// nothing, as many a face shapes one short text and no more.
const LONG: usize = 64_000;

/// The bytes of all recipes of a face and what their runs hold, but for what runs
/// at work add to that.
pub(super) const BYTES: usize = 2 << 20;

/// What a thread that panicked leaves is whole: it only pushes and takes.
fn read_lock<T>(shared: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    shared.read().unwrap_or_else(PoisonError::into_inner)
}

fn write_lock<T>(shared: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    shared.write().unwrap_or_else(PoisonError::into_inner)
}

impl Entry {
    /// What a run with `coords` and this `size` has at hand, a `long` one or a repeat always
    /// holding pieces (when `with_pieces` is true) or lookup state (when false). O(boxes at rest).
    fn take(&mut self, coords: &[i32], size: u16, long: bool, with_pieces: bool) -> AtRest {
        let boxes = &mut self.boxes;
        let same =
            |its: &AtRest| *its.coords == *coords && its.learnt.size.is_none_or(|its| its == size);
        let place = boxes.at_rest.iter().rposition(same);
        let mut its = match place {
            Some(place) => boxes.at_rest.remove(place),
            None => AtRest {
                coords: coords.into(),
                learnt: Learnt::default(),
                bytes: 0,
            },
        };
        boxes.out += its.bytes;
        if place.is_some() || long {
            if with_pieces {
                let new = || Pieces::new(BYTES / 2).into();
                its.learnt.pieces.get_or_insert_with(new);
            } else {
                its.learnt.hold(&self.recipe);
            }
        }
        its
    }

    /// Puts back what a run has taken. Whether there is more of it now.
    fn put(&mut self, mut its: AtRest) -> bool {
        let before = its.bytes;
        its.bytes = size_of_val(&*its.coords) + its.learnt.bytes();
        let more = before == 0 || its.bytes > before;
        let boxes = &mut self.boxes;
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
    fn fit(&mut self, most: usize) -> usize {
        let boxes = &mut self.boxes;
        let at_rest: usize = boxes.at_rest.iter().map(|its| its.bytes).sum();
        let mut bytes = self.recipe.bytes() + boxes.out + at_rest;
        while bytes > most && !boxes.at_rest.is_empty() {
            bytes -= boxes.at_rest.remove(0).bytes;
        }
        bytes
    }
}

impl KeptInner {
    /// The entry index for `run`, with its question. Different requests that come to
    /// one question share it. O(requests + length of language and features).
    fn answer(
        &mut self,
        checked: &Checked,
        instance: &FaceInstance,
        run: &Run,
        features: &[Feature],
    ) -> usize {
        let (directions, records) = ([run.direction, shaped(run)], records(instance));
        let known = self.requests.iter().position(|request| {
            (request.script, request.directions) == (run.script, directions)
                && request.records == records
                && request.language == run.language
                && request.features == features
        });
        if let Some(place) = known {
            self.requests[..=place].rotate_right(1);
            return self.requests[0].entry;
        }
        let question = Question::new(instance, checked, checked.morx.is_some(), run, features);
        let entry = match self.entries.iter().position(|e| e.question == question) {
            Some(idx) => idx,
            None => {
                let part = match checked.morx {
                    Some(_) => &DEFAULT,
                    None => part_of(question.shaper, question.script),
                };
                let recipe = Arc::new(Recipe::new(instance, checked, &question, part));
                let pieceable = recipe_pieceable(checked, instance, &recipe);
                self.entries.push(Entry {
                    question,
                    recipe,
                    pieceable,
                    boxes: Boxes::default(),
                });
                self.entries.len() - 1
            }
        };
        let evicted = self.requests.len() >= REQUESTS;
        self.requests.truncate(REQUESTS - 1);
        let request = Request {
            script: run.script,
            directions,
            language: run.language.into(),
            records,
            features: features.into(),
            entry,
        };
        self.requests.insert(0, request);
        if evicted {
            self.compact();
        }
        self.requests[0].entry
    }

    /// Lets go of the boxes and requests that were longest unused until the others
    /// fit. O(requests + boxes at rest).
    fn let_go(&mut self) {
        let mut left = BYTES;
        let mut seen = [false; REQUESTS + 1];
        let mut keep = 0;
        let mut shrank = false;
        for req in &self.requests {
            if !seen[req.entry] {
                seen[req.entry] = true;
                let before = self.entries[req.entry].boxes.at_rest.len();
                let bytes = self.entries[req.entry].fit(left);
                if self.entries[req.entry].boxes.at_rest.len() != before {
                    shrank = true;
                }
                if bytes > left {
                    break;
                }
                left -= bytes;
            }
            keep += 1;
        }
        if shrank {
            self.settled = None;
        }
        if keep < self.requests.len() {
            self.requests.truncate(keep);
            self.compact();
        }
    }

    /// Drops entries no longer referenced by any request and updates request indices. O(requests + entries).
    fn compact(&mut self) {
        self.settled = None;
        let mut map = [usize::MAX; REQUESTS + 1];
        let old = take(&mut self.entries);
        for (old_idx, entry) in old.into_iter().enumerate() {
            if self.requests.iter().any(|r| r.entry == old_idx) {
                map[old_idx] = self.entries.len();
                self.entries.push(entry);
            }
        }
        for req in &mut self.requests {
            req.entry = map[req.entry];
        }
    }
}

impl Kept {
    /// As [`Checked::new`].
    pub fn new(font: &Font) -> Kept {
        Kept {
            checked: Checked::new(font),
            settled: AtomicBool::new(false),
            inner: RwLock::default(),
        }
    }

    /// Read-lock fast path for warm settled runs, writing into `out`.
    /// O(characters + glyphs) on hit, O(features + coords + language) on miss.
    fn try_read_shape_into(
        &self,
        instance: &FaceInstance,
        run: &Run,
        features: &[Feature],
        out: &mut Vec<ShapedGlyph>,
    ) -> bool {
        let inner = read_lock(&self.inner);
        let Some(slot) = inner.settled.as_ref() else {
            return false;
        };
        if slot.script != run.script || slot.directions[0] != run.direction {
            return false;
        }
        if slot.features_empty {
            if !features.is_empty() {
                return false;
            }
        } else if !features.iter().all(|f| f.range.is_none()) || *slot.features != *features {
            return false;
        }
        if !slot.lang_matches(run.language) || !slot.size.is_none_or(|s| s == run.size) {
            return false;
        }
        if slot.coords_empty {
            if !instance.coords().is_empty() {
                return false;
            }
        } else if *slot.coords != *instance.coords() {
            return false;
        }
        if slot.directions[1] != shaped(run) {
            return false;
        }
        if !slot.no_feature_variations && slot.records != records(instance) {
            return false;
        }
        let entry = &inner.entries[slot.entry];
        let its = &entry.boxes.at_rest[slot.at_rest];
        let Some(pieces) = its.learnt.pieces.as_deref() else {
            return false;
        };
        let asked = Asked {
            instance,
            run,
            checked: &self.checked,
            recipe: &entry.recipe,
        };
        let work = Work::of_run(run.range.len());
        let probe = work.share();
        put_together_read_into(&asked, &probe, pieces, out)
    }

    /// Writes the glyphs of `run`, whose text has characters, into `out`: put together from what
    /// is learnt of its text, or else from the lookups. O(characters + glyphs) on piece hits,
    /// else O(characters × lookups that can begin at them).
    fn shape_into(
        &self,
        instance: &FaceInstance,
        run: &Run,
        features: &[Feature],
        work: &Work,
        out: &mut Vec<ShapedGlyph>,
    ) {
        let learning = work.share();
        let share = learning.left();
        self.with_learnt(instance, run, features, true, |asked, learnt| {
            if !put_together_into(asked, features, &learning, learnt, out) {
                // What went into learning is part of the run's work.
                work.pass(share - learning.left());
                let glyphs = asked.with_job(features, work, learnt, from_text_to_page);
                if out.capacity() >= glyphs.len() {
                    out.clear();
                    out.extend_from_slice(&glyphs);
                } else {
                    *out = glyphs;
                }
            }
        });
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
        self.with_learnt(instance, run, features, false, |asked, learnt| {
            asked.with_job(features, work, learnt, then)
        })
    }

    /// Calls `then` with the recipe for `run` and what its runs have learnt.
    fn with_learnt<T>(
        &self,
        instance: &FaceInstance,
        run: &Run,
        features: &[Feature],
        with_pieces: bool,
        then: impl FnOnce(&Asked, &mut Learnt) -> T,
    ) -> T {
        let (recipe, mut its) = {
            let mut inner = write_lock(&self.inner);
            let idx = inner.answer(&self.checked, instance, run, features);
            let long = run.range.len() >= LONG;
            let entry = &mut inner.entries[idx];
            let its = entry.take(instance.coords(), run.size, long, with_pieces);
            let recipe = Arc::clone(&entry.recipe);
            if inner.settled.as_ref().is_some_and(|s| s.entry == idx) {
                inner.settled = None;
            }
            (recipe, its)
        };
        let asked = Asked {
            instance,
            run,
            checked: &self.checked,
            recipe: &recipe,
        };
        let result = then(&asked, &mut its.learnt);
        let settled_now = its.learnt.quiet >= 4
            && its.learnt.held.is_none()
            && its.learnt.pieces.as_deref().is_some_and(|p| !p.is_full())
            && features.iter().all(|f| f.range.is_none());
        let mut stored_settled = false;
        {
            let mut inner = write_lock(&self.inner);
            let no_fv = *inner.no_feature_variations.get_or_insert_with(|| {
                !has_feature_variations(&self.checked, &instance.face().font())
            });
            if let Some(entry_idx) = inner
                .entries
                .iter()
                .position(|e| Arc::ptr_eq(&e.recipe, &recipe))
            {
                let pieceable = inner.entries[entry_idx].pieceable;
                let shaped_dir = inner.entries[entry_idx].recipe.shaped;
                let size = its.learnt.size;
                let evicted_front = inner.entries[entry_idx].boxes.at_rest.len() == REQUESTS;
                let grew = inner.entries[entry_idx].put(its);
                if evicted_front && inner.settled.as_ref().is_some_and(|s| s.entry == entry_idx) {
                    inner.settled = None;
                }
                if grew {
                    inner.let_go();
                }
                if settled_now
                    && pieceable
                    && run.direction == shaped_dir
                    && let Some(entry_idx) = inner
                        .entries
                        .iter()
                        .position(|e| Arc::ptr_eq(&e.recipe, &recipe))
                    && let Some(at_rest) =
                        inner.entries[entry_idx].boxes.at_rest.len().checked_sub(1)
                    && inner.entries[entry_idx].boxes.at_rest[at_rest]
                        .learnt
                        .pieces
                        .is_some()
                    && inner.entries[entry_idx].boxes.at_rest[at_rest]
                        .learnt
                        .held
                        .is_none()
                {
                    let (lang_len, lang_inline, lang_heap) = if run.language.len() <= 16 {
                        let mut buf = [0u8; 16];
                        buf[..run.language.len()].copy_from_slice(run.language.as_bytes());
                        (run.language.len() as u8, buf, None)
                    } else {
                        (0, [0u8; 16], Some(run.language.into()))
                    };
                    let coords = instance.coords();
                    let recs = if no_fv {
                        [None, None]
                    } else {
                        records(instance)
                    };
                    inner.settled = Some(SettledSlot {
                        script: run.script,
                        directions: [run.direction, shaped_dir],
                        lang_len,
                        lang_inline,
                        lang_heap,
                        no_feature_variations: no_fv,
                        records: recs,
                        features_empty: features.is_empty(),
                        features: if features.is_empty() {
                            Box::new([])
                        } else {
                            features.into()
                        },
                        coords_empty: coords.is_empty(),
                        coords: if coords.is_empty() {
                            Box::new([])
                        } else {
                            coords.into()
                        },
                        size,
                        entry: entry_idx,
                        at_rest,
                    });
                    stored_settled = true;
                }
            }
        }
        if stored_settled {
            self.settled.store(true, Ordering::Relaxed);
        }
        result
    }

    /// The bytes of all recipes and what they hold.
    #[cfg(test)]
    pub(super) fn bytes(&self) -> usize {
        let mut inner = write_lock(&self.inner);
        inner.entries.iter_mut().map(|e| e.fit(usize::MAX)).sum()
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
    use crate::shape::{Run, native_direction};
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
            let mut inner = kept.inner.write().unwrap();
            let idx = inner.answer(&kept.checked, &font, &run, &[Feature::new(b"kern", value)]);
            Arc::clone(&inner.entries[idx].recipe)
        };
        let first = answer("en", 0);
        assert!(Arc::ptr_eq(&first, &answer("en", 0)));
        assert!(!Arc::ptr_eq(&first, &answer("en", 1)));
        // Another request, but the font has nothing of its own for French.
        assert!(Arc::ptr_eq(&first, &answer("fr", 0)));
        assert_eq!(kept.inner.read().unwrap().requests.len(), 3);
        for others in [REQUESTS - 1, REQUESTS] {
            let first = answer("de", 0);
            for value in 2..2 + others as u32 {
                answer("de", value);
            }
            let again = Arc::ptr_eq(&first, &answer("de", 0));
            assert_eq!(again, others < REQUESTS);
            assert_eq!(kept.inner.read().unwrap().requests.len(), REQUESTS);
        }
    }

    #[test]
    fn a_recipe_has_boxes_for_the_last_coordinates() {
        let font = FaceInstance::new(bundled()[2].clone(), &[]);
        let kept = Kept::new(&font.face().font());
        let mut inner = kept.inner.write().unwrap();
        let idx = inner.answer(&kept.checked, &font, &run("a"), &[]);
        let entry = &mut inner.entries[idx];
        for coordinate in 0..=REQUESTS as i32 {
            let first = entry.take(&[coordinate], 16, false, true);
            assert!(first.learnt.pieces.is_none());
            entry.put(first);
        }
        assert!(entry.take(&[0], 16, false, true).learnt.pieces.is_none());
        let latest = entry.take(&[REQUESTS as i32], 16, false, true);
        assert!(latest.learnt.pieces.is_some());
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
        \u{1780}\u{17D2}\u{1000}\u{A98F}\u{10900}\u{10901}\u{1F468}\u{70F}\u{710}\u{712}";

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

    /// All texts of up to five out of three letters, first the short ones and first the
    /// long ones, in fonts where a letter does something else beside others.
    #[test]
    fn short_texts_hold_beside_each_other() {
        let mut wrongs = Vec::new();
        for (font, script, letters) in [
            // A mark begins a pair only at an end of the run.
            ("engine/fonts/kern-plain.ttf", Script::Latin, "mzb"),
            (
                "engine/fonts/kern-leftwards.ttf",
                Script::Phoenician,
                "\u{10900}\u{10904}\u{10901}",
            ),
            // A mark is laid over the word behind it.
            (
                "letters/fonts/stretch-50-100-50.ttf",
                Script::Syriac,
                "\u{70F}\u{712} ",
            ),
            // What a rule names moves up as another glyph goes.
            ("engine/fonts/shrink-last.ttf", Script::Latin, "abc"),
        ] {
            let mut texts = vec![String::new()];
            let mut from = 0;
            for _ in 0..5 {
                let to = texts.len();
                for text in from..to {
                    for letter in letters.chars() {
                        texts.push(format!("{}{letter}", texts[text]));
                    }
                }
                from = to;
            }
            let path = Path::new(env!("CARGO_MANIFEST_DIR"));
            let data = fs::read(path.join("tests/data/shaping").join(font)).unwrap();
            let face = Arc::new(Face::parse(Cow::Owned(data), 0).unwrap());
            for _ in 0..2 {
                let instance = FaceInstance::new(face.clone(), &[]);
                let is_wrong = |text: &&String| {
                    let run = Run {
                        script,
                        direction: native_direction(script).unwrap(),
                        ..run(text)
                    };
                    let all = shape_holding(0, &instance, &run, &[]);
                    shape(&instance, &run, &[]).glyphs != all.glyphs
                };
                let wrong = texts.iter().filter(is_wrong);
                wrongs.extend(wrong.map(|text| format!("{font} {text}")));
                texts.reverse();
            }
        }
        assert!(wrongs.is_empty(), "{wrongs:?}");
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
        let rounds = std::env::var("FAETYPE_TEST_ROUNDS").map_or(8, |its| its.parse().unwrap());
        let characters: Vec<char> = POOL.chars().collect();
        let open = |data: &[u8]| {
            let face = Face::parse(Cow::Owned(data.to_vec()), 0).unwrap();
            let weight = (Tag::new(b"wght"), 650.0);
            FaceInstance::new(Arc::new(face), &[weight])
        };
        for path in fonts {
            let sound = fs::read(&path).unwrap();
            for _ in 0..rounds {
                let mut data = sound.clone();
                for tag in [b"GSUB", b"GPOS", b"GDEF", b"kern", b"morx"] {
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
                let glyphs = shape(&instance, &run, features).glyphs;
                // The next runs have what those before them learn.
                let ranges = [(); 2].map(|()| any_run(&mut random, &text).range);
                for range in [run.range.clone()].into_iter().chain(ranges) {
                    let run = Run {
                        range,
                        ..run.clone()
                    };
                    let again = shape(&instance, &run, features).glyphs;
                    let all = shape_holding(0, &instance, &run, features).glyphs;
                    assert_eq!(again, all, "{path:?} {run:?}");
                }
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

    fn load_fixture(rel: &str) -> FaceInstance {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/data/shaping")
            .join(rel);
        let data = fs::read(path).unwrap();
        let face = Arc::new(Face::parse(Cow::Owned(data), 0).unwrap());
        FaceInstance::new(face, &[])
    }

    fn sentinel_glyph() -> ShapedGlyph {
        ShapedGlyph {
            glyph: 0xDEAD,
            cluster: 0xBEEF,
            x_advance: -999,
            y_advance: -888,
            x_offset: 777,
            y_offset: 666,
            unsafe_to_break: true,
        }
    }

    fn dirty_out(cap: usize) -> Vec<ShapedGlyph> {
        let mut out = Vec::with_capacity(cap);
        out.resize(cap.min(8), sentinel_glyph());
        out
    }

    #[test]
    fn shape_into_matches_shape_and_clears_dirty_out() {
        let latin = FaceInstance::new(bundled()[2].clone(), &[]);
        let hebrew = load_fixture("apple/fonts/select-hebrew-gpos.ttf");
        let arabic = load_fixture("letters/fonts/forms-arabic.ttf");
        let deva = load_fixture("letters/fonts/indic-deva-new.ttf");
        let vert = load_fixture("vertical/fonts/metrics.ttf");
        let ranged = load_fixture("engine/fonts/ranges.ttf");

        let hebrew_long = "\u{05D0}\u{05D1}".repeat(20);
        assert!(hebrew_long.len() > 64);

        let cases: Vec<(&FaceInstance, Run<'_>, Vec<Feature>)> = vec![
            (&latin, run("AVATAR office To. We"), vec![]),
            (
                &hebrew,
                Run {
                    text: "\u{05D0}\u{05D1}",
                    range: 0..4,
                    script: Script::Hebrew,
                    language: "",
                    direction: Direction::RightToLeft,
                    size: 16,
                },
                vec![],
            ),
            (
                &hebrew,
                Run {
                    text: &hebrew_long,
                    range: 0..hebrew_long.len(),
                    script: Script::Hebrew,
                    language: "",
                    direction: Direction::RightToLeft,
                    size: 16,
                },
                vec![],
            ),
            (
                &arabic,
                Run {
                    text: "\u{0628}\u{0627}\u{0628}\u{0631}\u{0628}",
                    range: 0..10,
                    script: Script::Arabic,
                    language: "",
                    direction: Direction::RightToLeft,
                    size: 16,
                },
                vec![],
            ),
            (
                &deva,
                Run {
                    text: "\u{0930}\u{094D}\u{0915}\u{0941}\u{094D}",
                    range: 0..15,
                    script: Script::Devanagari,
                    language: "",
                    direction: Direction::LeftToRight,
                    size: 16,
                },
                vec![],
            ),
            (
                &latin,
                Run {
                    text: "\u{0E01}\u{0E33}\u{0E01}\u{0E38}",
                    range: 0..12,
                    script: Script::Thai,
                    language: "",
                    direction: Direction::LeftToRight,
                    size: 16,
                },
                vec![],
            ),
            (
                &vert,
                Run {
                    text: "ab",
                    range: 0..2,
                    script: Script::Latin,
                    language: "",
                    direction: Direction::TopToBottom,
                    size: 16,
                },
                vec![],
            ),
            (
                &vert,
                Run {
                    text: "ab",
                    range: 0..2,
                    script: Script::Latin,
                    language: "",
                    direction: Direction::BottomToTop,
                    size: 16,
                },
                vec![],
            ),
            (
                &ranged,
                run("abcd"),
                vec![Feature {
                    tag: Tag::new(b"liga"),
                    value: 1,
                    range: Some(1..3),
                }],
            ),
            // Empty, out-of-bounds, and mid-char UTF-8 boundary ranges.
            (
                &latin,
                Run {
                    range: 2..2,
                    ..run("abcd")
                },
                vec![],
            ),
            (
                &latin,
                Run {
                    range: 0..99,
                    ..run("abcd")
                },
                vec![],
            ),
            (
                &hebrew,
                Run {
                    text: "\u{05D0}\u{05D1}",
                    range: 1..3,
                    script: Script::Hebrew,
                    language: "",
                    direction: Direction::RightToLeft,
                    size: 16,
                },
                vec![],
            ),
        ];

        for (instance, run, features) in &cases {
            let expected = shape(instance, run, features);
            let mut out = dirty_out(32);
            let units_per_em = shape_into(instance, run, features, &mut out);
            assert_eq!(units_per_em, expected.units_per_em, "{run:?}");
            assert_eq!(out, expected.glyphs, "{run:?}");
            assert!(
                !out.iter().any(|g| g.glyph == 0xDEAD),
                "sentinel leaked for {run:?}"
            );
        }

        // Fallback miss from a warmed settled run with dirty `out`.
        for _ in 0..8 {
            let _ = shape(&latin, &run("ababab"), &[]);
        }
        assert!(latin.face().shaping().settled.load(Ordering::Relaxed));
        let ranged_features = [Feature {
            tag: Tag::new(b"kern"),
            value: 0,
            range: Some(0..2),
        }];
        let miss_run = run("ababab");
        let expected = shape(&latin, &miss_run, &ranged_features);
        let mut out = dirty_out(32);
        let units_per_em = shape_into(&latin, &miss_run, &ranged_features, &mut out);
        assert_eq!(units_per_em, expected.units_per_em);
        assert_eq!(out, expected.glyphs);
        assert!(!out.iter().any(|g| g.glyph == 0xDEAD));
    }

    #[test]
    fn shape_into_reuses_buffer_across_settled_paths() {
        // (a) Latin LTR settled fast path.
        let latin = FaceInstance::new(bundled()[2].clone(), &[]);
        for _ in 0..8 {
            let _ = shape(&latin, &run("ababab"), &[]);
        }
        assert!(latin.face().shaping().settled.load(Ordering::Relaxed));
        let mut out = Vec::with_capacity(64);
        let (ptr, cap) = (out.as_ptr(), out.capacity());
        for text in ["ababab", "bbaaba", "bababb", "aaabbb"] {
            let r = run(text);
            let expected = shape(&latin, &r, &[]);
            let upem = shape_into(&latin, &r, &[], &mut out);
            assert_eq!(upem, expected.units_per_em);
            assert_eq!(out, expected.glyphs);
            assert_eq!((out.as_ptr(), out.capacity()), (ptr, cap));
        }

        // (b) Short Hebrew RTL (<= 64 B stack fast path).
        let hebrew_short = load_fixture("apple/fonts/select-hebrew-gpos.ttf");
        fn h_run(text: &str) -> Run<'_> {
            Run {
                text,
                range: 0..text.len(),
                script: Script::Hebrew,
                language: "",
                direction: Direction::RightToLeft,
                size: 16,
            }
        }
        for _ in 0..8 {
            let _ = shape(&hebrew_short, &h_run("\u{05D0}\u{05D1}"), &[]);
        }
        assert!(
            hebrew_short
                .face()
                .shaping()
                .settled
                .load(Ordering::Relaxed)
        );
        let mut out = Vec::with_capacity(64);
        let (ptr, cap) = (out.as_ptr(), out.capacity());
        for text in [
            "\u{05D0}\u{05D1}",
            "\u{05D1}\u{05D0}",
            "\u{05D0}\u{05D1}\u{05D0}\u{05D1}",
            "\u{05D1}\u{05D1}\u{05D0}\u{05D0}",
        ] {
            assert!(text.len() <= 64);
            let r = h_run(text);
            let expected = shape(&hebrew_short, &r, &[]);
            let upem = shape_into(&hebrew_short, &r, &[], &mut out);
            assert_eq!(upem, expected.units_per_em);
            assert_eq!(out, expected.glyphs);
            assert_eq!((out.as_ptr(), out.capacity()), (ptr, cap));
        }

        // (c) Long Hebrew RTL (> 64 B Steps::put fallback).
        let hebrew_long = load_fixture("apple/fonts/select-hebrew-gpos.ttf");
        let long_a = "\u{05D0}\u{05D1}".repeat(20);
        let long_b = "\u{05D1}\u{05D0}".repeat(20);
        let long_c = "\u{05D0}\u{05D1}\u{05D1}\u{05D0}".repeat(10);
        assert!(long_a.len() > 64 && long_b.len() > 64 && long_c.len() > 64);
        for _ in 0..8 {
            let _ = shape(&hebrew_long, &h_run(&long_a), &[]);
        }
        assert!(hebrew_long.face().shaping().settled.load(Ordering::Relaxed));
        let mut out = Vec::with_capacity(128);
        let (ptr, cap) = (out.as_ptr(), out.capacity());
        for text in [long_a.as_str(), long_b.as_str(), long_c.as_str()] {
            let r = h_run(text);
            let expected = shape(&hebrew_long, &r, &[]);
            let upem = shape_into(&hebrew_long, &r, &[], &mut out);
            assert_eq!(upem, expected.units_per_em);
            assert_eq!(out, expected.glyphs);
            assert_eq!((out.as_ptr(), out.capacity()), (ptr, cap));
        }
    }

    #[test]
    fn shape_into_reuses_buffer_on_write_lock_and_learned_whole_paths() {
        let latin = FaceInstance::new(bundled()[2].clone(), &[]);
        let r = run("AVATAR");
        let mut out = Vec::with_capacity(64);
        let (ptr, cap) = (out.as_ptr(), out.capacity());
        // First call: cold write-lock fallback (no pieces yet).
        assert!(!latin.face().shaping().settled.load(Ordering::Relaxed));
        let upem1 = shape_into(&latin, &r, &[], &mut out);
        assert_eq!((out.as_ptr(), out.capacity()), (ptr, cap));
        let first_glyphs = out.clone();
        // Second call: write-lock `put_together_into` -> `Learned::Whole` path.
        assert!(!latin.face().shaping().settled.load(Ordering::Relaxed));
        let upem2 = shape_into(&latin, &r, &[], &mut out);
        assert_eq!(upem1, upem2);
        assert_eq!(out, first_glyphs);
        assert_eq!((out.as_ptr(), out.capacity()), (ptr, cap));
        // Also dirty `out` on a direct `Learned::Whole` check.
        let mut out = dirty_out(64);
        let (ptr, cap) = (out.as_ptr(), out.capacity());
        let fresh = FaceInstance::new(bundled()[2].clone(), &[]);
        let _ = shape_into(&fresh, &r, &[], &mut out);
        assert_eq!((out.as_ptr(), out.capacity()), (ptr, cap));
        assert_eq!(out, first_glyphs);
        let _ = shape_into(&fresh, &r, &[], &mut out);
        assert_eq!((out.as_ptr(), out.capacity()), (ptr, cap));
        assert_eq!(out, first_glyphs);
    }
}
